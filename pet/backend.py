"""Haru 后端抽象：三种跑法，一套接口。

    torch   本机 PyTorch（Haru-4B / 任意 HF checkpoint）—— 现在就能跑
    llama   haru_llama：122B 的语言模型跑在 llama.cpp，专家放内存
                       —— RTX 4090D 上唯一能跑 Haru-122B-A10B 的路
    vllm    vLLM-Omni realtime WebSocket —— 多卡 / Blackwell 大机器

三条路的会话 API 完全一样（Haru 官方保证）：

    model = load_model(...)
    session = DuplexSession(model, system_prompt=card, reference=voice)
    frame = session.start()
    frame = session.step(user_audio)

所以「换模型」= 换一行 load_model 调用，桌宠代码一行都不用动。

选型（按本机硬件）：

    RTX 4090D 24GB + 96GB 内存  ->  llama + Haru-122B-A10B-Preview-GGUF
                                   （官方验证过 RTX 4090 + 64GB 内存）
    RTX 4090D 想先用 4B 试水     ->  torch + Haru-4B
    4×80GB / B300 / B200          ->  vllm + Haru-122B-A10B(-NVFP4)

注意：Haru-122B-A10B-Preview-NVFP4 官方要求 Blackwell（RTX PRO 6000 / B200 /
B300 / DGX Spark），4090 是 Ada，跑不了；4090 要上 122B 只能用 GGUF 那条路
（llama.cpp，专家放主机内存）。
"""

from __future__ import annotations

import base64
import threading
import time
from dataclasses import dataclass
from typing import Any

from .player import SpeechGate


@dataclass
class Frame:
    """统一的一帧。"""

    audio: Any = None      # np.ndarray float32 [3200] 24kHz
    text: str = ""
    done: bool = False
    token: int | None = None


class BaseBackend:
    """后端基类：负责会话生命周期 + 语音门控。"""

    name = "base"

    def __init__(self, reference_path: str | None = None, *, seed: int = 42,
                 max_frames: int = 27000, tail_frames: int = 6,
                 guidance_scale: float = 1.5, temperature: float = 0.7,
                 top_k: int = 25, top_p: float = 1.0, eop_bias: float = 0.0):
        self.reference_path = reference_path
        self.seed = seed
        self.max_frames = max_frames
        self.tail_frames = tail_frames
        # 采样旋钮：eop_bias>0 让模型更早开口（官方注释：makes the model start
        # speaking sooner），temperature/top_k 决定说话的活泼程度。
        self.guidance_scale = guidance_scale
        self.temperature = temperature
        self.top_k = top_k
        self.top_p = top_p
        self.eop_bias = eop_bias
        self._session = None
        self._reference = None
        # 重建会话要用的东西（上下文溢出时换新会话用）
        self._system_prompt = None
        self._reference_arg = None
        self._speak_first = True
        self.gate: SpeechGate | None = None
        self.silent_tokens: frozenset[int] = frozenset()

    # -- 子类实现 -------------------------------------------------------
    def _load_model(self) -> None:
        raise NotImplementedError

    # -- 公共 -----------------------------------------------------------
    def _ensure(self) -> None:
        if self._session is not None or getattr(self, "_loaded", False):
            return
        self._load_model()
        self._loaded = True

    def _prepare_reference(self):
        if self._reference is not None or not self.reference_path:
            return self._reference
        from haru.audio import load_audio, prepare_reference
        audio = load_audio(self.reference_path)
        self._reference = prepare_reference(audio, sample_rate=24000)
        return self._reference

    def open(self, system_prompt: str, reference: Any = None, *,
             speak_first: bool = True) -> None:
        self._ensure()
        # 记下重建会话要用的东西：上下文溢出时靠它换一个新会话
        self._system_prompt = system_prompt
        self._reference_arg = reference
        self._speak_first = bool(speak_first)
        from haru import DuplexConfig, DuplexSession
        cfg = DuplexConfig(speak_first=speak_first, eop_bias=self.eop_bias,
                           max_frames=self.max_frames, seed=self.seed,
                           guidance_scale=self.guidance_scale,
                           temperature=self.temperature,
                           top_k=self.top_k, top_p=self.top_p)
        ref = reference if reference is not None else self._prepare_reference()
        self._session = DuplexSession(self._model, system_prompt=system_prompt,
                                      reference=ref, config=cfg)
        tokens = frozenset((self._session.pad_id, self._session.eop_id))
        self.silent_tokens = tokens
        self.gate = SpeechGate(tokens, tail_frames=self.tail_frames)

    def start(self) -> Frame:
        f = self._session.start()
        return Frame(audio=getattr(f, "audio", None), text=getattr(f, "text", "") or "",
                     done=bool(getattr(f, "done", False)), token=getattr(f, "token", None))

    def step(self, user_audio: Any) -> Frame:
        try:
            f = self._session.step(user_audio)
        except RuntimeError as exc:
            if "longer than the context" not in str(exc):
                raise
            # 真机事故（2026-12-07 04:04）：会话聊过 32k 上下文，
            # haru_llama 直接抛 RuntimeError，一帧就把**整个后端**带崩 ——
            # 后端死了，桌宠还站着但没脑子也没声音。
            # 这里换一个全新会话继续（对话历史清零），不许把后端带走。
            self._reset_after_overflow()
            f = self._session.step(user_audio)
        return Frame(audio=getattr(f, "audio", None), text=getattr(f, "text", "") or "",
                     done=bool(getattr(f, "done", False)), token=getattr(f, "token", None))

    def _reset_after_overflow(self) -> None:
        """上下文溢出后重开一个会话。"""
        prompt = getattr(self, "_system_prompt", None)
        if not prompt:
            raise RuntimeError("上下文溢出，但没有可用来重建的 system prompt")
        print("[backend] 会话超过上下文上限（32k），重开一个新会话继续"
              "（对话历史清零，人设和事实还在）", flush=True)
        self.open(prompt, reference=getattr(self, "_reference_arg", None),
                  speak_first=False)
        # 新会话必须先 start()，否则下一帧 step() 会抛 "call start() first"
        self.start()

    def close(self) -> None:
        self._session = None
        self.gate = None


class TorchBackend(BaseBackend):
    """本机 PyTorch：Haru-4B 或任意 HF checkpoint。"""

    name = "torch"

    def __init__(self, model_repo: str = "higurashi-ai/Haru-4B", device: str = "cuda",
                 reference_path: str | None = None, *, seed: int = 42,
                 max_frames: int = 27000, tail_frames: int = 6,
                 guidance_scale: float = 1.5, temperature: float = 0.7,
                 top_k: int = 25, top_p: float = 1.0, eop_bias: float = 0.0):
        super().__init__(reference_path, seed=seed, max_frames=max_frames,
                         tail_frames=tail_frames, guidance_scale=guidance_scale,
                         temperature=temperature, top_k=top_k, top_p=top_p,
                         eop_bias=eop_bias)
        self.model_repo = model_repo
        self.device = device
        self._model = None

    def _load_model(self) -> None:
        try:
            from haru import HaruModel
        except Exception as exc:
            # import torch 失败（CUDA 依赖缺失 / 版本冲突）在这里给一句人话，
            # 免得后面只看到一个裸 traceback。
            print("[backend] torch / CUDA 装不上：%s" % exc, flush=True)
            print("[backend] 本机 torch 2.8.0+cu128 和 ctranslate2（离线 ASR）各带一套 OpenMP + cuDNN；", flush=True)
            print("[backend] 两套别在同一个进程里同时初始化。", flush=True)
            raise
        self._model = HaruModel.from_pretrained(self.model_repo, device=self.device)


class LlamaBackend(BaseBackend):
    """haru_llama：Haru-122B-A10B-Preview 的语言模型跑在 llama.cpp，专家放内存。

    这是 RTX 4090（24GB）上唯一能跑 122B 的路：
    GGUF 仓库 Haru-122B-A10B-Preview-GGUF，quant 默认 NVFP4（约 20GiB 显存 +
    57GiB 主机内存），内存紧张可以用 IQ2_S-IQ4_XS（约 14GiB + 39.6GiB）。

    依赖：pip install -e vendor/Haru/haru -e vendor/Haru/haru_llama
          python -m haru_llama.build      # 需要 git / cmake / C++ 编译器 / CUDA
    """

    name = "llama"

    def __init__(self, gguf: str | None = None, quant: str = "NVFP4",
                 reference_path: str | None = None, *, threads: int | None = None,
                 context: int = 32768, gpu_expert_layers: int = 3,
                 model_repo: str | None = None, seed: int = 42,
                 max_frames: int = 27000, tail_frames: int = 6,
                 guidance_scale: float = 1.5, temperature: float = 0.7,
                 top_k: int = 25, top_p: float = 1.0, eop_bias: float = 0.0):
        super().__init__(reference_path, seed=seed, max_frames=max_frames,
                         tail_frames=tail_frames, guidance_scale=guidance_scale,
                         temperature=temperature, top_k=top_k, top_p=top_p,
                         eop_bias=eop_bias)
        self.gguf = gguf
        self.quant = quant
        self.threads = threads
        self.context = context
        self.gpu_expert_layers = gpu_expert_layers
        self.model_repo = model_repo
        self._model = None

    def _load_model(self) -> None:
        from haru_llama import load_model
        from haru_llama.model import DEFAULT_GGUF_REPO
        self._model = load_model(
            self.model_repo, self.gguf or DEFAULT_GGUF_REPO, self.quant,
            threads=self.threads, context=self.context,
            gpu_expert_layers=self.gpu_expert_layers)


class VllmBackend(BaseBackend):
    """vLLM-Omni realtime WebSocket：多卡 / Blackwell 上跑 122B。

    协议（见 vendor/Haru/haru_vllm/README.md）：
      ws://host:port/v1/realtime?duplex=1
      发 session.update         -> instructions 是角色卡，ref_audio 是音色 data URI
      发 input_audio_buffer.append -> 一帧 pcm_f32le 24kHz 3200 采样
      收 response.output_audio.delta            -> 一帧 PCM16 24kHz 3200 采样
      收 response.output_audio_transcript.delta -> 这一帧的文字
    """

    name = "vllm"

    def __init__(self, url: str = "ws://127.0.0.1:8000/v1/realtime?duplex=1",
                 reference_path: str | None = None, *, seed: int = 42,
                 guidance_scale: float = 1.5, top_k: int = 25, top_p: float = 1.0,
                 eop_bias: float = 0.0, speak_first: bool = True, dry: bool = True,
                 tail_frames: int = 0):
        super().__init__(reference_path, seed=seed, tail_frames=tail_frames)
        self.url = url
        self.guidance_scale = guidance_scale
        self.top_k = top_k
        self.top_p = top_p
        self.eop_bias = eop_bias
        self.speak_first = speak_first
        self.dry = dry
        self._ws = None
        self._loop = None
        self._thread = None
        self._queue: list[Frame] = []
        self._lock = threading.Lock()
        self._error: str = ""

    # -- 连接 -----------------------------------------------------------
    def _load_model(self) -> None:
        """vllm 后端不需要本地权重，只需要连上服务。"""
        return

    def _connect(self) -> None:
        if self._ws is not None:
            return
        import asyncio
        import websockets

        self._loop = asyncio.new_event_loop()
        ready = threading.Event()

        async def _run():
            try:
                async with websockets.connect(self.url, max_size=None) as ws:
                    self._ws = ws
                    ready.set()
                    async for raw in ws:
                        self._on_message(raw)
            except Exception as exc:      # 连接断了：等上层重建
                self._error = str(exc)
            finally:
                ready.set()

        self._thread = threading.Thread(target=lambda: self._loop.run_until_complete(_run()),
                                        daemon=True, name="haru-vllm")
        self._thread.start()
        if not ready.wait(20):
            raise RuntimeError("vLLM realtime 连接超时：" + (self._error or self.url))

    def _send(self, obj: dict) -> None:
        import asyncio
        if self._ws is None or self._loop is None:
            raise RuntimeError("vLLM realtime 未连接")
        fut = asyncio.run_coroutine_threadsafe(self._ws.send(_json(obj)), self._loop)
        fut.result(timeout=10)

    def _on_message(self, raw) -> None:
        try:
            obj = _json_loads(raw)
        except Exception:
            return
        t = str(obj.get("type") or "")
        if t.endswith("output_audio.delta") or t == "response.audio.delta":
            data = obj.get("delta") or obj.get("audio") or ""
            audio = None
            if data:
                try:
                    import numpy as np
                    raw_pcm = base64.b64decode(data)
                    audio = np.frombuffer(raw_pcm, dtype="<i2").astype(np.float32) / 32768.0
                except Exception:
                    audio = None
            with self._lock:
                self._queue.append(Frame(audio=audio, text=""))
            return
        if t.endswith("output_audio_transcript.delta") or t == "response.audio_transcript.delta":
            text = str(obj.get("delta") or obj.get("text") or "")
            if text:
                with self._lock:
                    if self._queue:
                        self._queue[-1].text += text
                    else:
                        self._queue.append(Frame(audio=None, text=text))
            return

    # -- 会话 -----------------------------------------------------------
    def open(self, system_prompt: str, reference: Any = None, *,
             speak_first: bool = True) -> None:
        self._connect()
        session: dict[str, Any] = {
            "instructions": system_prompt,
            "modalities": ["audio", "text"],
            "input_audio_format": "pcm_f32le",
            "output_audio_format": "pcm16",
            "extra_body": {
                "guidance_scale": self.guidance_scale,
                "top_k": self.top_k,
                "top_p": self.top_p,
                "eop_bias": self.eop_bias,
                "speak_first": speak_first,
                "dry": self.dry,
                "seed": self.seed,
            },
        }
        ref = reference if reference is not None else self._prepare_reference()
        if ref is not None:
            session["ref_audio"] = self._reference_data_uri()
        self._send({"type": "session.update", "session": session})
        with self._lock:
            self._queue.clear()
        self.gate = SpeechGate(frozenset(), tail_frames=0)
        self.silent_tokens = frozenset()

    def _reference_data_uri(self) -> str:
        import wave
        import tempfile
        import os
        if not self.reference_path:
            return ""
        with wave.open(self.reference_path, "rb") as w:
            rate = w.getframerate()
            width = w.getsampwidth()
            channels = w.getnchannels()
            data = w.readframes(w.getnframes())
        if rate != 24000 or width != 2 or channels != 1:
            from haru.audio import load_audio, prepare_reference
            audio = prepare_reference(load_audio(self.reference_path), sample_rate=24000)
            import numpy as np
            pcm = (np.clip(np.round(audio * 32767.0), -32768, 32767).astype("<i2")).tobytes()
        else:
            pcm = data
        return "data:audio/wav;base64," + base64.b64encode(pcm).decode("ascii")

    def start(self) -> Frame:
        self._append(_silence())
        return self._next_frame(timeout=30.0)

    def step(self, user_audio: Any) -> Frame:
        self._append(user_audio)
        return self._next_frame(timeout=30.0)

    def _append(self, pcm) -> None:
        if pcm is None:
            import numpy as np
            pcm = np.zeros(3200, dtype=np.float32)
        raw = base64.b64encode(pcm.astype("<f4").tobytes()).decode("ascii")
        self._send({"type": "input_audio_buffer.append", "audio": raw})

    def _next_frame(self, timeout: float = 30.0) -> Frame:
        deadline = time.time() + timeout
        while time.time() < deadline:
            with self._lock:
                if self._queue:
                    return self._queue.pop(0)
            time.sleep(0.005)
        return Frame(audio=None, text="", done=True)

    def close(self) -> None:
        self._ws = None
        self._session = None


def _silence():
    import numpy as np
    return np.zeros(3200, dtype=np.float32)


def _json(obj) -> str:
    import json
    return json.dumps(obj, ensure_ascii=False)


def _json_loads(raw) -> dict:
    import json
    if isinstance(raw, (bytes, bytearray)):
        raw = raw.decode("utf-8", "ignore")
    return json.loads(raw)


BACKENDS = {
    "torch": TorchBackend,
    "llama": LlamaBackend,
    "vllm": VllmBackend,
}


def build_backend(kind: str = "torch", **kwargs) -> BaseBackend:
    """按名字建后端。"""
    kind = (kind or "torch").lower()
    if kind == "minicpm":
        # 文本大脑（MiniCPM5-1B）：延迟导入，没装 transformers 也不连累别的后端
        from .minicpm_brain import MiniCPMBackend
        return MiniCPMBackend(**kwargs)
    if kind not in BACKENDS:
        raise ValueError(f"未知后端 {kind}，可选：{', '.join(BACKENDS)} / minicpm")
    return BACKENDS[kind](**kwargs)


def describe_backends() -> str:
    """给人看的后端说明。"""
    return (
        "torch : 本机 PyTorch。Haru-4B 现在就能跑，12GB 显存够。\n"
        "llama : haru_llama + Haru-122B-A10B-Preview-GGUF。\n"
        "        4090D(24GB)+96GB 内存可行：NVFP4 约 20GiB 显存 + 57GiB 内存，\n"
        "        内存紧张用 IQ2_S-IQ4_XS（约 14GiB + 39.6GiB）。\n"
        "        前提：pip install -e vendor/Haru/haru -e vendor/Haru/haru_llama\n"
        "              python -m haru_llama.build（需要 cmake + C++ 编译器 + CUDA）\n"
        "vllm  : vLLM-Omni realtime。4×80GB / B300 / B200 才跑得动 122B。\n"
        "        注意 NVFP4 版要 Blackwell，4090 不行。\n"
        "minicpm: MiniCPM5-1B 文本大脑（方案 B 瘦身）。纯文本指令模型，\n"
        "        靠离线 ASR 听、靠 --tts-voice 出声；没有原生双工，权重只要 2GB。"
    )


if __name__ == "__main__":
    print(describe_backends())

class MockBackend(BaseBackend):
    """无模型替身：不加载任何权重，按 133ms 一帧吐假音频和假文字。

    用途：不装环境也能把「麦克风 -> 对话主管 -> 气泡/嘴型 -> 记忆」整条链
    跑通，做联调和自检。
    """

    name = "mock"

    def __init__(self, *, seed: int = 42, tail_frames: int = 6):
        super().__init__(None, seed=seed, tail_frames=tail_frames)
        self._frames = 0
        self._started = False
        self._pending = ""
        self._texts = [
            "唔…老大？",
            "我刚才在发呆呀。",
            "今天好像有点安静呢。",
            "你敲键盘敲得好快。",
        ]
        self._ti = 0

    def _load_model(self) -> None:
        return

    def open(self, system_prompt: str, reference=None, *, speak_first: bool = True) -> None:
        self._frames = 0
        self._ti = 0
        self._started = False
        self.silent_tokens = frozenset()
        self.gate = SpeechGate(frozenset(), tail_frames=0)

    def start(self) -> Frame:
        self._started = True
        return self._next(speak=True)

    def step(self, user_audio) -> Frame:
        # 和真 Haru 一样：没 start() 就 step() 会抛 RuntimeError。
        # v3 的软重建只 open() 不 start()，静置 5 分钟后后端直接崩掉——
        # 这里保持严格，好让自检能抓住这类回归。
        if not getattr(self, "_started", False):
            raise RuntimeError("call start() first")
        return self._next(speak=False)

    def _next(self, *, speak: bool) -> Frame:
        import numpy as np
        self._frames += 1
        text = ""
        # 开场说一句，之后每 10 帧说一句，像真人在有一搭没一搭地聊
        if speak or (self._frames % 10 == 0):
            text = self._texts[self._ti % len(self._texts)]
            self._ti += 1
        audio = np.zeros(3200, dtype=np.float32)
        if text:
            # 有字的帧给一段真声音（220Hz 正弦，rms≈0.021）。
            # 真 Haru 就是「先出文字帧、声音几乎同时出来」，模拟器得还原
            # 这个结构：否则「文字等声音一起出现」这条路径在自检里根本测不到。
            t = np.arange(3200, dtype=np.float32) / 24000.0
            audio = (0.03 * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)
        # 有文字才算说话：token=None 时门控会靠文本判断（Mock 的静音帧）
        return Frame(audio=audio, text=text, done=False,
                     token=1 if text else None)