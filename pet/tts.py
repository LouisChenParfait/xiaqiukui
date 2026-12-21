# -*- coding: utf-8 -*-
"""TTS 嗓子层：Haru 当大脑，TTS 当嗓子。

为什么要有这一层
----------------
老大定的原则：桌宠的本质意义是**双工**，所以不能抛弃 Haru；
但**可以换嗓子** —— 本机 D 盘装了很多款 TTS。

这一层只做一件事：**把她这一轮说的话从文字变成声音**。

- Haru 照常实时跑：一直听麦克风、一直判断该不该开口、被打断立刻让话。
  它输出的**音频帧不再外放**（模型音频头的「句中哑巴」就是这么来的），
  它的**文字照旧**。
- 文字按句交给 TTS 合成，合成好的音频按 3200 采样（133.3ms）切帧推进播放器。

所以双工一点没丢，哑巴从根上没了：**模型自己排的静音有多长，
都不再影响嗓子的连续性**（停顿由 TTS 自己排，天然连贯）。

播放时钟脱钩（这一层最大的收益）
--------------------------------
原来播放器的音频时钟和模型帧率是 1:1 绑死的（一帧 133.3ms = 一次声卡回调），
所以句中空洞只能「填」不能「压」—— 填了是「嗡嗡」，压了会让队列见底更断续。
换成 TTS 之后，声音由 TTS 的采样率决定，模型帧率不再约束播放器：
播放器退化成一条普通的「推 PCM 帧」通道。

线程模型（踩过的坑）
--------------------
两个后台线程：

- **合成线程**：从队列取句子 -> 合成 -> 放进播放队列。
  合成比实时快 2~5 倍（实测 RTF 0.19~0.39），所以它总是跑在前面。
- **播放线程**：从播放队列取音频 -> 切帧 -> 推进播放器（带背压）。

分成两个是因为：合成线程如果同时负责推进播放器，它会被背压卡住
（队列深了就等声卡消费），于是「下一句」的合成被推迟，
声音就会越拖越落后于文字。

**铁律：任何等待都不许在锁里做。**
第一版把播放线程写成「拿不到东西就 while 锁里 Event.wait(50ms)」，
结果播放线程 50ms 一轮地霸着锁，合成线程根本抢不到 ——
实测直接合成只要 312~656ms，走线程层却要 0.7~4.2 秒。
（Windows 上等锁的线程不一定能被立刻唤醒，等待线程会被活着的线程
  反复抢在前面，饿死就是这么来的。）
现在两个线程之间一律用 queue.Queue 交接：等待发生在 Queue.get() 里，
不占任何锁，一 put 立刻醒。

打断
----
用户插话时三件事同时发生：队列里还没合成的句子作废、正在合成的丢弃、
正在播的淡出（沿用现有的 player.fade_out）。双工的手感就靠这个。
"""

from __future__ import annotations

import base64
import json
import os
import queue
import subprocess
import threading
import time
from typing import Any, Callable, Optional

import numpy as np

SAMPLE_RATE = 24000
FRAME_SAMPLES = 3200
FRAME_SEC = FRAME_SAMPLES / SAMPLE_RATE


class TTSEngine:
    """TTS 引擎接口。

    约定：synth() 返回 float32、单声道、24kHz 的波形。
    """

    name = "base"

    def load(self) -> None:
        """加载模型。可能很慢（几秒），放在后台线程里做。"""

    def synth(self, text: str) -> np.ndarray:
        """合成一句话，返回 float32 单声道 24kHz 波形。"""
        raise NotImplementedError

    def close(self) -> None:
        pass

    def describe(self) -> str:
        return self.name


class KokoroEngine(TTSEngine):
    """Kokoro-82M-v1.1-zh（中文，Apache-2.0）。

    实测（CPU，.venv-clean）：
      直接合成「老大，你刚才说什么？」656ms、「我在窗边等你。」609ms、
      「嗯。」344ms（模型加载 + 预热 9.7s）。RTF 约 0.2~0.4。
    跑在 CPU 上，**不抢 Haru 的显存**。
    """

    name = "kokoro"

    def __init__(self, voice: str = "zf_042", speed: float = 1.0,
                 repo_id: str = "hexgrad/Kokoro-82M-v1.1-zh"):
        self.voice = (voice or "zf_042").strip()
        self.speed = float(speed)
        self.repo_id = repo_id
        self._model = None
        self._pipe = None
        self._lock = threading.RLock()

    def load(self) -> None:
        with self._lock:
            if self._pipe is not None:
                return
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            from kokoro import KModel, KPipeline
            self._model = KModel(repo_id=self.repo_id).to("cpu").eval()
            self._pipe = KPipeline(lang_code="z", repo_id=self.repo_id,
                                   model=self._model)
            # 预热：第一次 forward 会把 torch 的算子都走一遍，
            # 不预热的话第一句要多等好几秒（听起来就是「她卡了一下」）。
            self._synth("你好。")

    @staticmethod
    def _trim(a: np.ndarray, thresh: float = 0.006,
              head_ms: int = 10, tail_ms: int = 50) -> np.ndarray:
        """掐掉首尾垫的数字静音。

        实测 Kokoro 一句话 3.47s 里，首 0.4s + 尾 0.8s 是纯静音，
        中间 2.2s 是连续语音（句中零哑巴）。
        首垫拖慢起声、尾垫拖住话轮收尾 —— 都不要。
        """
        if a is None or a.size == 0:
            return a
        idx = np.nonzero(np.abs(a) > thresh)[0]
        if idx.size == 0:
            return a
        sr = float(SAMPLE_RATE)
        lo = max(0, int(idx[0]) - int(sr * head_ms / 1000.0))
        hi = min(len(a), int(idx[-1]) + int(sr * tail_ms / 1000.0))
        return a[lo:hi]

    def _synth(self, text: str) -> np.ndarray:
        pipe = self._pipe
        chunks = []
        for r in pipe(text, voice=self.voice, speed=self.speed):
            a = getattr(r, "audio", None)
            if a is None:
                continue
            arr = (a.detach().cpu().numpy() if hasattr(a, "detach")
                   else np.asarray(a))
            arr = np.asarray(arr, dtype=np.float32).reshape(-1)
            if arr.size:
                chunks.append(arr)
        if not chunks:
            return np.zeros(0, dtype=np.float32)
        out = np.concatenate(chunks)
        out = self._trim(np.clip(out, -1.0, 1.0).astype(np.float32))
        return out

    def synth(self, text: str) -> np.ndarray:
        with self._lock:
            if self._pipe is None:
                self.load()
            return self._synth(text)

    def describe(self) -> str:
        return "kokoro:%s" % self.voice


class CosyVoiceEngine(TTSEngine):
    """CosyVoice2-0.5B 流式嗓子（Apache-2.0，零样本克隆）。

    为什么走 sidecar 进程
    --------------------
    CosyVoice 的依赖装在它自己的 wzf310（Python 3.10）环境里，
    Haru 主进程是 .venv-clean（Python 3.12）—— 两个解释器不通用。
    所以引擎把活交给 pet/cosyvoice_sidecar.py：
      wzf310/python.exe pet/cosyvoice_sidecar.py --root <CosyVoice 根目录>
    主进程只通过 stdin/stdout 的 JSON 行收发命令和 PCM 块。

    音色
    ----
    assets/voices/cosy/<voice>.json：
      {"wav": "qiuku_ref.wav", "text": "参考音里说的那句话"}
    参考音是 VoxCPM2 Voice Design 按描述捏出来的（离线），
    这里拿它做 zero-shot 克隆 —— 2B 的 VoxCPM2 没法跟 27B 大脑共存。
    """

    name = "cosyvoice"
    DEFAULT_ROOT = "D:/AI_TTS/CosyVoice-V50/CosyVoice-V50/CosyVoice-V50"
    MODEL = "pretrained_models/CosyVoice2-0.5B"

    def __init__(self, voice: str = "qiuku", root: Optional[str] = None,
                 voices_dir: Optional[str] = None):
        self.voice = (voice or "qiuku").strip()
        self.root = (root or os.environ.get("HARU_COSY_VOICE_ROOT")
                     or self.DEFAULT_ROOT)
        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.voices_dir = voices_dir or os.path.join(here, "assets",
                                                     "voices", "cosy")
        self._lock = threading.RLock()
        self._send_lock = threading.Lock()
        self._proc = None
        self._log = None
        self._prompt_wav = ""
        self._prompt_text = ""
        self._next_id = 0
        self._current_id = 0

    def load(self) -> None:
        with self._lock:
            if self._proc is not None:
                return
            manifest = os.path.join(self.voices_dir, self.voice + ".json")
            with open(manifest, "r", encoding="utf-8") as f:
                meta = json.load(f)
            wav = meta.get("wav", "")
            if wav and not os.path.isabs(wav):
                wav = os.path.join(self.voices_dir, wav)
            if not os.path.exists(wav):
                raise FileNotFoundError("参考音不存在：%s" % wav)
            self._steps = int(meta.get("steps", 10) or 10)
            self._no_cfg = bool(meta.get("no_cfg", False))
            py = (os.environ.get("HARU_COSY_VOICE_PYTHON")
                  or os.path.join(self.root, "wzf310", "python.exe"))
            sidecar = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                   "cosyvoice_sidecar.py")
            if not os.path.exists(py):
                raise FileNotFoundError("找不到 CosyVoice 的 python：%s" % py)
            env = os.environ.copy()
            env["PYTHONIOENCODING"] = "utf-8"
            env["PYTHONUNBUFFERED"] = "1"
            env.setdefault("HF_HUB_OFFLINE", "1")
            env.setdefault("TRANSFORMERS_OFFLINE", "1")
            here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            log_dir = os.path.join(here, "logs")
            os.makedirs(log_dir, exist_ok=True)
            self._log = open(os.path.join(log_dir, "cosyvoice_sidecar.log"), "ab")
            flags = 0x08000000 if os.name == "nt" else 0   # CREATE_NO_WINDOW
            self._proc = subprocess.Popen(
                [py, sidecar, "--root", self.root, "--model", self.MODEL,
                 "--steps", str(self._steps)]
                + (["--no-cfg"] if self._no_cfg else []),
                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=self._log, env=env, text=True, encoding="utf-8",
                errors="replace", bufsize=1, creationflags=flags)
            line = self._proc.stdout.readline()
            if not line:
                self._proc = None
                raise RuntimeError("CosyVoice sidecar 没起来（看 logs/cosyvoice_sidecar.log）")
            msg = json.loads(line)
            if msg.get("type") != "ready":
                raise RuntimeError("CosyVoice sidecar 启动失败：%s" % (msg,))
            self._prompt_wav = wav
            self._prompt_text = meta.get("text", "")

    def _send(self, obj) -> None:
        proc = self._proc
        if proc is None or proc.stdin is None:
            raise RuntimeError("CosyVoice sidecar 没启动")
        with self._send_lock:
            proc.stdin.write(json.dumps(obj, ensure_ascii=False) + "\n")
            proc.stdin.flush()

    def cancel(self) -> None:
        """让正在合成的那一句闭嘴（sidecar 会把生成器耗完但不往外吐）。"""
        with self._lock:
            sid = self._current_id
        if sid <= 0:
            return
        try:
            self._send({"cmd": "cancel", "id": sid})
        except Exception:
            pass

    def synth_stream(self, text: str):
        """逐块产出 float32 24kHz 波形（一块约 1 秒）。"""
        self.load()
        proc = self._proc
        with self._lock:
            self._next_id += 1
            sid = self._next_id
            self._current_id = sid
        self._send({"cmd": "speak", "id": sid, "text": text,
                    "prompt_wav": self._prompt_wav,
                    "prompt_text": self._prompt_text})
        try:
            while True:
                line = proc.stdout.readline()
                if not line:
                    raise RuntimeError("CosyVoice sidecar 断开")
                msg = json.loads(line)
                if int(msg.get("id", -1)) != sid:
                    continue
                kind = msg.get("type")
                if kind == "chunk":
                    raw = base64.b64decode(msg.get("pcm", ""))
                    a = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                    if a.size:
                        yield a
                elif kind == "end":
                    return
                elif kind == "error":
                    raise RuntimeError("CosyVoice 合成失败：%s" % msg.get("message"))
        finally:
            with self._lock:
                if self._current_id == sid:
                    self._current_id = 0

    def synth(self, text: str) -> np.ndarray:
        pieces = list(self.synth_stream(text))
        if not pieces:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(pieces).astype(np.float32)

    def describe(self) -> str:
        return "cosyvoice:%s" % self.voice

    def close(self) -> None:
        proc = self._proc
        if proc is None:
            return
        try:
            if proc.stdin is not None:
                with self._send_lock:
                    proc.stdin.write(json.dumps({"cmd": "shutdown"}) + "\n")
                    proc.stdin.flush()
        except Exception:
            pass
        self._proc = None
        try:
            proc.stdout.close()
        except Exception:
            pass
        try:
            proc.terminate()
            proc.wait(timeout=3)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        try:
            if self._log is not None:
                self._log.close()
        except Exception:
            pass
        self._log = None


def preload_tts_imports() -> None:
    """主线程先把 TTS 的依赖导进来（起线程之前调）。

    kokoro 依赖 transformers，而主线程随后加载 Haru 模型也要用 transformers。
    transformers 是惰性模块：两个线程同时初始化它就是**半初始化**状态，
    报出来的是「cannot import name 'AlbertModel' from 'transformers'」。

    真机踩过：TTS 嗓子刚起来就加载失败，那一轮一个字都没念。

    所以在主线程、起线程之前把依赖一次性导完 ——
    后面不管哪个线程再 import，都是命中缓存。
    """
    try:
        import transformers
        getattr(transformers, "AlbertModel", None)
    except Exception:
        pass
    try:
        import kokoro  # noqa: F401
    except Exception:
        pass


def build_engine(spec: str, *, speed: float = 1.0) -> Optional[TTSEngine]:
    """按「引擎:参数」造一个引擎。

    spec 形如 kokoro:zf_042（冒号后面是音色 id）。
    空字符串 = 不换嗓子（还是 Haru 自己的声音）。
    """
    spec = (spec or "").strip()
    if not spec:
        return None
    name, _, arg = spec.partition(":")
    name = name.strip().lower()
    arg = arg.strip()
    if name == "kokoro":
        return KokoroEngine(voice=arg or "zf_042", speed=speed)
    if name in ("cosyvoice", "cosy"):
        return CosyVoiceEngine(voice=arg or "qiuku")
    raise ValueError("不认识的 TTS 引擎：%s（现在支持 kokoro:音色id / cosyvoice:音色名）" % spec)


class TTSVoice:
    """把「一句话」变成「播放器里的一串帧」。

    对外只有四个动作：
      speak(text, tag)   投递一句话（不阻塞）
      cancel(tag)        作废某轮还没播出去的声音（用户插话）
      drained(tag)       这一轮的声音是不是已经全部播完了
      stop()             收工
    """

    def __init__(self, engine: TTSEngine, player: Any, *,
                 high_water: int = 6,
                 on_diag: Optional[Callable[[str], None]] = None,
                 on_frame: Optional[Callable[[float], None]] = None):
        self.engine = engine
        self.player = player
        # 播放器队列比这个深就等（背压）。别调太大：深了意味着声音
        # 比文字落后一大截（气泡的字先跑完，嘴还在说上一句）。
        self.high_water = max(1, int(high_water))
        self._on_diag = on_diag
        # 每推一帧回调一次（音量），桌宠的嘴形跟着**真正在响的声音**走
        self._on_frame = on_frame

        self._q: "queue.Queue" = queue.Queue()     # 待合成的句子
        self._pq: "queue.Queue" = queue.Queue()    # 合成好待播的音频
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._gen = 0              # 取消代数：更早的活全作废
        self._cancelled: set = set()
        self._pending: dict = {}   # 轮次 -> 还没合成的句子数
        self._buf_frames: dict = {}  # 轮次 -> 播放队列里还没推的帧数
        self._play_frames: dict = {}  # 轮次 -> 播放线程手里还没推的帧数
        self._pushed: dict = {}    # 轮次 -> 已推进播放器的帧数
        self._inflight: Optional[tuple] = None   # (代数, 轮次)

        self._synth_thread: Optional[threading.Thread] = None
        self._play_thread: Optional[threading.Thread] = None

        # ---- 诊断
        self.sentences = 0
        self.frames_pushed = 0
        self.synth_ms_sum = 0.0
        self.synth_ms_max = 0.0
        self.first_packet_ms = 0.0     # 投递 -> 第一帧推进播放器
        self.errors = 0
        self.ready = False

    # ---------------------------------------------------------- 生命周期
    def start(self) -> None:
        if self._synth_thread is not None:
            return
        self._synth_thread = threading.Thread(
            target=self._synth_loop, name="tts-synth", daemon=True)
        self._play_thread = threading.Thread(
            target=self._play_loop, name="tts-play", daemon=True)
        self._synth_thread.start()
        self._play_thread.start()

    def stop(self) -> None:
        self._stop.set()
        with self._lock:
            self._gen += 1
        try:
            while True:
                self._q.get_nowait()
        except queue.Empty:
            pass
        for t in (self._synth_thread, self._play_thread):
            if t is not None and t.is_alive():
                t.join(timeout=3.0)
        self._synth_thread = None
        self._play_thread = None
        try:
            self.engine.close()
        except Exception:
            pass

    # ---------------------------------------------------------- 投递
    def speak(self, text: str, tag=None) -> bool:
        """投递一句话。返回 False 表示这句话被丢了（空串）。"""
        text = (text or "").strip()
        if not text:
            return False
        with self._lock:
            gen = self._gen
            self._pending[tag] = self._pending.get(tag, 0) + 1
        self._q.put((gen, tag, text, time.monotonic()))
        self.sentences += 1
        return True

    def cancel(self, tag=None) -> None:
        """作废还没播出去的声音。

        tag=None -> 全部作废（新一轮开始 / 后端退出 / 换嗓子）。
        tag=某轮  -> 只作废这一轮（用户插话打断）。
        """
        with self._lock:
            if tag is None:
                self._gen += 1
                self._cancelled.clear()
                self._pending.clear()
                self._buf_frames.clear()
                self._play_frames.clear()
            else:
                self._cancelled.add(tag)
                self._pending.pop(tag, None)
                self._buf_frames.pop(tag, None)
                self._play_frames.pop(tag, None)
        # 队列里排好的（还没合成的）直接丢掉，别等它合成完
        keep = []
        try:
            while True:
                item = self._q.get_nowait()
                if tag is None or item[1] == tag:
                    continue
                keep.append(item)
        except queue.Empty:
            pass
        for item in keep:
            self._q.put(item)
        # 已经合成好、还在播放队列里的，播的时候自己跳过
        # （Queue 不好按条件删除，用代数 + 作废集合在播的那头判）
        # 正在流式合成的也要让引擎知道：CosyVoice 边合成边吐块，
        # 不通知它会把整句跑完（白白占着显卡）。
        with self._lock:
            inflight_tag = self._inflight[1] if self._inflight else None
        if tag is None or inflight_tag == tag:
            cancel_engine = getattr(self.engine, "cancel", None)
            if callable(cancel_engine):
                try:
                    cancel_engine()
                except Exception:
                    pass

    def drained(self, tag=None) -> bool:
        """这一轮的声音是不是已经**全部播完**了。

        四个条件：
        1. 这一轮没有待合成的句子；
        2. 正在合成的不是这一轮；
        3. 播放队列里、播放线程手里都没有这一轮的帧；
        4. 播放器队列空了（推出去的帧都已经被声卡消费掉了）。
        """
        with self._lock:
            if self._pending.get(tag, 0) > 0:
                return False
            if self._inflight is not None and self._inflight[1] == tag:
                return False
            if self._buf_frames.get(tag, 0) > 0:
                return False
            if self._play_frames.get(tag, 0) > 0:
                return False
            pushed = self._pushed.get(tag, 0)
        if pushed <= 0:
            return True          # 这一轮压根没有声音，不用等
        try:
            return int(self.player.qsize()) == 0
        except Exception:
            return True

    # ---------------------------------------------------------- 统计
    def stats(self) -> dict:
        with self._lock:
            pending = sum(self._pending.values())
            buffered = sum(self._buf_frames.values())
        return {
            "sentences": self.sentences,
            "frames": self.frames_pushed,
            "pending": pending,
            "buffered": buffered,
            "synth_avg": round(self.synth_ms_sum / self.sentences, 1)
                         if self.sentences else 0.0,
            "synth_max": round(self.synth_ms_max, 1),
            "first_packet_ms": round(self.first_packet_ms, 1),
            "errors": self.errors,
            "ready": self.ready,
        }

    # ---------------------------------------------------------- 合成线程
    def _synth_loop(self) -> None:
        for attempt in range(3):
            try:
                self.engine.load()
                self.ready = True
                self._diag("TTS 嗓子就绪：%s" % self.engine.describe())
                break
            except Exception as exc:
                self._diag("TTS 模型加载失败（第 %d 次）：%s"
                           % (attempt + 1, exc))
                time.sleep(1.0)
        else:
            self.errors += 1
            return
        while not self._stop.is_set():
            try:
                gen, tag, text, t_enqueue = self._q.get(timeout=0.2)
            except queue.Empty:
                continue
            with self._lock:
                self._inflight = (gen, tag)
                stale = (gen != self._gen) or (tag in self._cancelled)
            if stale:
                self._finish(gen, tag)
                continue
            t0 = time.monotonic()
            stream_fn = getattr(self.engine, "synth_stream", None)
            if callable(stream_fn):
                # 流式引擎（CosyVoice）：边合成边吐块，吐一块就交给播放线程。
                try:
                    for piece in stream_fn(text):
                        piece = np.asarray(piece, dtype=np.float32).reshape(-1)
                        if not piece.size:
                            continue
                        nf = (len(piece) + FRAME_SAMPLES - 1) // FRAME_SAMPLES
                        with self._lock:
                            alive = ((gen == self._gen)
                                     and (tag not in self._cancelled))
                            if alive:
                                self._buf_frames[tag] = (
                                    self._buf_frames.get(tag, 0) + nf)
                        if alive:
                            self._pq.put((gen, tag, piece, t_enqueue))
                        if self._stop.is_set():
                            break
                except Exception as exc:
                    self.errors += 1
                    self._diag("TTS 流式合成失败：%s" % exc)
                dt = (time.monotonic() - t0) * 1000.0
                self.synth_ms_sum += dt
                self.synth_ms_max = max(self.synth_ms_max, dt)
                with self._lock:
                    self._inflight = None
                self._finish(gen, tag)
                continue
            try:
                audio = self.engine.synth(text)
            except Exception as exc:
                self.errors += 1
                self._diag("TTS 合成失败：%s" % exc)
                self._finish(gen, tag)
                continue
            dt = (time.monotonic() - t0) * 1000.0
            self.synth_ms_sum += dt
            self.synth_ms_max = max(self.synth_ms_max, dt)
            nframes = 0
            if audio is not None and len(audio):
                nframes = (len(audio) + FRAME_SAMPLES - 1) // FRAME_SAMPLES
            with self._lock:
                alive = (gen == self._gen) and (tag not in self._cancelled)
                if alive:
                    self._buf_frames[tag] = (self._buf_frames.get(tag, 0)
                                             + nframes)
                self._inflight = None
            self._finish(gen, tag)
            if alive:
                self._pq.put((gen, tag, audio, t_enqueue))

    def _finish(self, gen: int, tag) -> None:
        """一句合成完了（或者作废了）：把「待合成」计数减掉。"""
        with self._lock:
            if gen != self._gen:
                return          # 整批作废了，别乱动新账
            n = self._pending.get(tag, 0) - 1
            if n <= 0:
                self._pending.pop(tag, None)
            else:
                self._pending[tag] = n

    # ---------------------------------------------------------- 播放线程
    def _play_loop(self) -> None:
        while not self._stop.is_set():
            # 等待发生在 Queue.get() 里，**不占锁**（踩过的坑，见文件头）
            try:
                gen, tag, audio, t_enqueue = self._pq.get(timeout=0.2)
            except queue.Empty:
                continue
            if audio is None or not len(audio):
                continue
            nframes = (len(audio) + FRAME_SAMPLES - 1) // FRAME_SAMPLES
            with self._lock:
                self._buf_frames[tag] = max(
                    0, self._buf_frames.get(tag, 0) - nframes)
                self._play_frames[tag] = (self._play_frames.get(tag, 0)
                                          + nframes)
                stale = (gen != self._gen) or (tag in self._cancelled)
            if stale:
                with self._lock:
                    self._play_frames[tag] = max(
                        0, self._play_frames.get(tag, 0) - nframes)
                continue
            off = 0
            total = len(audio)
            while off < total and not self._stop.is_set():
                # 背压：队列深了就等声卡把帧消费掉。
                # 硬塞的话播放器会挤掉最旧的帧（句头就没了）。
                try:
                    depth = int(self.player.qsize())
                except Exception:
                    depth = 0
                if depth >= self.high_water:
                    time.sleep(0.008)
                    continue
                chunk = audio[off:off + FRAME_SAMPLES]
                if len(chunk) < FRAME_SAMPLES:
                    chunk = np.pad(chunk, (0, FRAME_SAMPLES - len(chunk)))
                off += FRAME_SAMPLES
                with self._lock:
                    if gen != self._gen or tag in self._cancelled:
                        break
                try:
                    self.player.push(chunk, tag=tag, fill=False)
                except Exception as exc:
                    self.errors += 1
                    self._diag("推进播放器失败：%s" % exc)
                    break
                self.frames_pushed += 1
                with self._lock:
                    self._pushed[tag] = self._pushed.get(tag, 0) + 1
                if not self.first_packet_ms:
                    self.first_packet_ms = (time.monotonic() - t_enqueue) * 1000.0
                if self._on_frame is not None:
                    try:
                        self._on_frame(float(np.sqrt(np.mean(
                            np.asarray(chunk, dtype=np.float32) ** 2))))
                    except Exception:
                        pass
            with self._lock:
                self._play_frames[tag] = max(
                    0, self._play_frames.get(tag, 0) - nframes)

    # ---------------------------------------------------------- 杂项
    def _diag(self, msg: str) -> None:
        if self._on_diag is not None:
            try:
                self._on_diag(msg)
            except Exception:
                pass
