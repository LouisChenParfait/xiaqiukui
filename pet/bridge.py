"""Haru 桥接层：路线 A（角色卡注入 + 重建会话 + speak_first 主动开口）。

关键设计：
- 事件到来 → 用新 situation 渲染角色卡 → 新建 DuplexSession(speak_first=True) → 播首帧
- 状态机：idle / listening / speaking / reacting
- 一次只跑一个会话，事件进队列，等当前话说完再插
- MockHaru 全程无 torch，便于在没装环境时验证链路
"""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Protocol

from .brain import Brain, Utterance
from .card import build_system_prompt
from .events import Event, EventBus
from .memory import MemoryStore
from .player import SpeechGate


class State(str, Enum):
    IDLE = "idle"
    LISTENING = "listening"
    SPEAKING = "speaking"
    REACTING = "reacting"


@dataclass
class Frame:
    audio: Any = None   # np.ndarray float32 [3200] 24kHz；Mock 为 None
    text: str = ""
    done: bool = False
    token: int | None = None   # Haru 采样 token；pad/eop 表示这一帧没在说话


class VoiceEngine(Protocol):
    def open(self, system_prompt: str, reference: Any = None, *, speak_first: bool = True) -> None: ...
    def first_frame(self) -> Frame: ...
    def step(self, user_audio: Any) -> Frame: ...
    def close(self) -> None: ...


class MockHaru:
    """无模型替身：把要说的话打印出来，模拟 133ms 一帧。"""

    def __init__(self, *, verbose: bool = True):
        self.verbose = verbose
        self._text = ""
        self._frames = 0

    def open(self, system_prompt: str, reference: Any = None, *, speak_first: bool = True) -> None:
        self._frames = 0
        self._text = ""
        if self.verbose:
            situation = system_prompt.split("【情境】")[-1].strip().replace("\n", " ")
            print(f"  [MockHaru] 新会话 speak_first={speak_first} 情境={situation[:60]}")

    def open_session(self, system_prompt: str, *, speak_first: bool = True):
        return None, None

    def first_frame(self) -> Frame:
        self._frames = 1
        return Frame(audio=None, text=self._text, done=False)

    def step(self, user_audio: Any) -> Frame:
        self._frames += 1
        return Frame(audio=None, text="", done=self._frames > 3)

    def say(self, text: str) -> None:
        self._text = text
        if self.verbose:
            print(f"  [MockHaru] 说：「{text}」")

    def close(self) -> None:
        pass


class HaruEngine:
    """真实引擎：延迟导入 torch/haru，避免 Mock 模式被依赖卡住。"""

    def __init__(self, model_repo: str, device: str = "cuda", reference_path: str | None = None,
                 seed: int | None = 42):
        self.model_repo = model_repo
        self.device = device
        self.reference_path = reference_path
        self.seed = seed
        self._session = None
        self._model = None
        self._reference = None
        self._gate = None

    def _ensure(self) -> None:
        if self._model is not None:
            return
        import torch  # noqa: F401
        from haru import DuplexConfig, DuplexSession, HaruModel
        from haru.audio import load_audio, prepare_reference

        self._model = HaruModel.from_pretrained(self.model_repo, device=self.device)
        if self.reference_path:
            audio = load_audio(self.reference_path)
            self._reference = prepare_reference(audio, sample_rate=24000)
        self._DuplexSession = DuplexSession
        self._DuplexConfig = DuplexConfig

    def open(self, system_prompt: str, reference: Any = None, *, speak_first: bool = True) -> None:
        self._ensure()
        # eop_bias 官方默认 0.0；正值会推模型更早开口，在无人说话时放大自言自语。
        cfg = self._DuplexConfig(speak_first=speak_first, eop_bias=0.0,
                                 max_frames=256, seed=self.seed)
        self._session = self._DuplexSession(
            self._model,
            system_prompt=system_prompt,
            reference=self._reference,
            config=cfg,
        )
        # 事件驱动模式也要过滤 Haru 非语音帧的解码噪声
        self._gate = SpeechGate((self._session.pad_id, self._session.eop_id))

    def first_frame(self) -> Frame:
        f = self._session.start()
        return Frame(audio=self._gate.pcm(f), text=f.text, done=f.done, token=f.token)

    def step(self, user_audio: Any) -> Frame:
        f = self._session.step(user_audio)
        return Frame(audio=self._gate.pcm(f), text=f.text, done=f.done, token=f.token)

    def close(self) -> None:
        self._session = None
        self._gate = None

    def open_session(self, system_prompt: str, *, speak_first: bool = True):
        """开一个会话（供 chat / 语音合成「给定文本」使用）。"""
        self._ensure()
        cfg = self._DuplexConfig(speak_first=speak_first, eop_bias=0.0, max_frames=256, seed=self.seed)
        sess = self._DuplexSession(
            self._model,
            system_prompt=system_prompt,
            reference=self._reference,
            config=cfg,
        )
        gate = SpeechGate((sess.pad_id, sess.eop_id))
        return sess, gate


class PetBridge:
    """事件 → Agent → Haru 的完整链路，带状态机。"""

    def __init__(self, engine: VoiceEngine, brain: Brain, bus: EventBus, *, variant: int = 0,
                 memory: MemoryStore | None = None):
        self.engine = engine
        self.brain = brain
        self.bus = bus
        self.variant = variant
        self.memory = memory
        self.state = State.IDLE
        self._queue: queue.Queue[Event] = queue.Queue()
        self._stop = threading.Event()
        self._worker: threading.Thread | None = None
        self.on_utterance = None  # 回调：给 UI 显示气泡
        self.on_frame = None      # 回调：给播放器播放音频帧

    def start(self) -> None:
        self._worker = threading.Thread(target=self._loop, daemon=True, name="pet-bridge")
        self._worker.start()

    def stop(self) -> None:
        self._stop.set()
        if self._worker:
            self._worker.join(timeout=2.0)

    def submit(self, event: Event) -> None:
        self._queue.put(event)

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                event = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue
            self._react(event)

    def _react(self, event: Event) -> None:
        self.state = State.REACTING
        utterance: Utterance = self.brain.decide(event)
        if self.on_utterance:
            self.on_utterance(utterance)

        prompt = build_system_prompt(event.kind, utterance.text, variant=self.variant,
                                    memory=self.memory.summary() if self.memory else "")
        self.variant += 1
        self.engine.open(prompt, speak_first=True)
        frame = self.engine.first_frame()
        if self.on_frame:
            self.on_frame(frame)

        # 播完主动开口的几帧（speak_first 只强制前两个 token，之后交给模型自由发挥）
        self.state = State.SPEAKING
        deadline = time.time() + 8.0  # 最多 8 秒，防止模型一直说
        while time.time() < deadline and not frame.done and not self._stop.is_set():
            time.sleep(0.133)
            frame = self.engine.step(self._silence())
            if self.on_frame:
                self.on_frame(frame)
        self.engine.close()
        self.state = State.IDLE

    @staticmethod
    def _silence():
        try:
            import numpy as np
            return np.zeros(3200, dtype=np.float32)
        except ImportError:
            return None

    def pump_events(self) -> int:
        """从事件源拉事件进队列，返回数量。"""
        events = self.bus.poll()
        for e in events:
            self.submit(e)
        return len(events)
