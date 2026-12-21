# -*- coding: utf-8 -*-
"""离线 ASR：把老大说的话转成文字，喂给记忆系统。

为什么必须有它
--------------
模型是**语音对话模型**：麦克风的音频直接喂给模型，它能听懂老大说什么。
但记忆系统只记她的台词（memory.append("pet", ...)），
老大说了什么**从来没进过 memory.jsonl**。

于是提示词里的事实卡永远是空的 -> 她每轮都像第一次见面。
这就是「秋裤伙没有记忆」的真正原因：**不是记忆模块坏了，是链断在
「音频 -> 文字」这一段**。语音进模型是实时的、可用的，
但没有文字就没法进记忆。

这条链在这里补上：

    麦克风 24kHz
      -> 切出「老大说的一段」（回声闸之后的有声帧）
      -> 重采样 16kHz（whisper 只吃 16k）
      -> faster-whisper 离线转写（CPU int8）
      -> memory.append("user", 文字)
      -> 抽事实卡 + 事实化（pet/factify.py）
      -> 下一轮提示词（pet/card.py 的 facts 块）

为什么用 faster-whisper，而不是让模型自己转写
----------------------------------------------
1. **不占显存**：CT2 走 CPU int8，122B 那块显存一点不碰。
2. **不污染对话**：让模型转写要把「转写指令」混进会话，
   base 模型很容易开始背自己的转写稿（122B 复读的老毛病）。
3. **不阻塞主循环**：转写在后台线程里跑（AsrWorker），
   主循环每帧都要读麦克风，同步转写会卡掉整段语音。

本机条件（已实测）
------------------
- faster-whisper 1.2.1 + ctranslate2 4.8.5 已装
- HF 缓存里现成有 Systran/faster-whisper-{tiny,base,small,medium}
  （local_files_only=True 离线加载 base 实测 1.1 秒）
- 麦克风 24kHz -> 16kHz 用 scipy.signal.resample_poly
  （没 scipy 就退回 numpy 线性插值）
- 实测：6.7 秒中文语音，base/int8/CPU 转写 0.5 秒，
  文本完全正确（「老大你好,我明天要去北京出差,记得提醒我买火车票。」）
"""

from __future__ import annotations

import math
import queue
import re
import threading
import time
import unicodedata
from pathlib import Path
from typing import Any, Callable

DEFAULT_MODEL = "medium"
# 转写风格掰向「简体普通话 + 有标点」。
# base/small 输出繁体且不加标点（实测「你怎么才来呀」-> 「你個操作你什麼才來呀」），
# 记忆里全是这种，事实卡和军师拿到的料也就没法用了。
DEFAULT_INITIAL_PROMPT = "以下是老大说的普通话句子。"
# 注意：whisper 拿这句当前缀，音频里没明确内容时可能把它原样吐回来，
# 当成老大说的话。所以 transcribe() 末尾必须走 strip_prompt_echo() 剔掉。
WHISPER_RATE = 16000
# 本机 HF 缓存里有的 CT2 版模型（离线可用）
OFFLINE_MODELS = ("tiny", "base", "small", "medium")


def _strip_punct(text: str) -> str:
    """去掉标点和空白，只留实义字（用来比对「回声」）。"""
    out = []
    for ch in text:
        if ch.isspace():
            continue
        if unicodedata.category(ch).startswith("P"):
            continue
        out.append(ch)
    return "".join(out)


def strip_prompt_echo(text: str, prompt: str, min_run: int = 5) -> str:
    """把 whisper 复述 initial_prompt 的那一段从转写结果里剔掉。

    为什么需要它
    ------------
    faster-whisper 的 initial_prompt 是当**前缀 token** 喂进去的，
    模型在音频没有明确内容时（清嗓子、极短片段、尾音）很容易
    把这段前缀原样吐回来，当成老大说的话。

    真机事故（2026-12-20 12:23）：initial_prompt 是
    「以下是老大说的普通话句子。」，结果这一句被原样当成老大说的话
    写进 memory.jsonl，还抽成事实卡「老大说的普通话句子」，
    直接污染下一轮提示词——她开始复读这句。

    做法：把 prompt 和转写都去标点，在 prompt 里找**最长的、同时
    出现在转写里的连续片段**（>= min_run 字，默认 5，且占 prompt 至少 30%），
    把它在原转写里的那一段（连同紧邻的标点）删掉。
    min_run 取 5 是为了不误伤「老大说的」这种 4 字巧合。
    把它在原转写里的那一段（连同紧邻的标点）删掉。
    剥完如果什么都不剩，说明这段音频本来就没内容（纯幻觉），返回空串。
    """
    if not text or not prompt:
        return text
    core = _strip_punct(prompt)
    if len(core) < min_run:
        return text

    # 原串 -> 去标点串 的字符索引映射
    idx = []
    for i, ch in enumerate(text):
        if ch.isspace():
            continue
        if unicodedata.category(ch).startswith("P"):
            continue
        idx.append(i)
    if not idx:
        return text
    flat = "".join(text[i] for i in idx)

    need = max(min_run, int(len(core) * 0.3))
    best_len = 0
    best_pos = -1
    for start in range(len(core)):
        for end in range(len(core), start + need - 1, -1):
            pos = flat.find(core[start:end])
            if pos >= 0:
                if (end - start) > best_len:
                    best_len = end - start
                    best_pos = pos
                break
    if best_len < need or best_pos < 0:
        return text

    s = idx[best_pos]
    e = idx[best_pos + best_len - 1] + 1
    rest = text[:s] + text[e:]
    # 删掉回声段后会留下悬空的标点，收拾干净：
    #   连续标点折叠成一个（问号不能被吞掉，它是上一句的句末），
    #   再去掉开头的标点（回声在句首时的残留）。
    rest = re.sub(r"([，。！？、；：,.!?;:])[，。！？、；：,.!?;:]+", r"\1", rest)
    rest = re.sub(r"^[，。！？、；：,.!?;:\s]+", "", rest)
    return rest.strip()


def resample_to_16k(pcm: Any, src_rate: int) -> Any:
    """降采样到 16kHz（whisper 只认 16k）。

    优先 scipy 的多相滤波（质量好），没有就退回 numpy 线性插值。
    """
    import numpy as np
    arr = np.asarray(pcm, dtype=np.float32).reshape(-1)
    if src_rate <= 0 or src_rate == WHISPER_RATE or arr.size == 0:
        return arr
    try:
        from scipy.signal import resample_poly
        g = math.gcd(int(src_rate), WHISPER_RATE)
        out = resample_poly(arr, WHISPER_RATE // g, int(src_rate) // g)
        return out.astype(np.float32)
    except Exception:
        n_out = int(round(arr.size * WHISPER_RATE / float(src_rate)))
        if n_out <= 0:
            return arr[:0]
        x_old = np.linspace(0.0, 1.0, num=arr.size, endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=n_out, endpoint=False)
        return np.interp(x_new, x_old, arr).astype(np.float32)


class AsrEngine:
    """faster-whisper 封装：懒加载 + CPU int8（不碰 GPU 显存）。"""

    def __init__(self, model: str = DEFAULT_MODEL, *, device: str = "cpu",
                 compute_type: str = "int8", language: str = "zh",
                 beam_size: int = 1, local_files_only: bool = True,
                 initial_prompt: str = DEFAULT_INITIAL_PROMPT):
        self.model_name = str(model or DEFAULT_MODEL)
        self.device = device
        self.compute_type = compute_type
        self.language = language
        self.beam_size = int(beam_size)
        self.local_files_only = bool(local_files_only)
        self.initial_prompt = str(initial_prompt or "")
        self._model = None
        self._lock = threading.Lock()
        self.error = ""
        self.load_ms = 0.0
        self.transcribed = 0
        self.last_ms = 0.0

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def _ensure(self) -> bool:
        if self._model is not None:
            return True
        with self._lock:
            if self._model is not None:
                return True
            try:
                from faster_whisper import WhisperModel
                t0 = time.time()
                self._model = WhisperModel(
                    self.model_name, device=self.device,
                    compute_type=self.compute_type,
                    local_files_only=self.local_files_only)
                self.load_ms = (time.time() - t0) * 1000.0
                self.error = ""
            except Exception as exc:
                self._model = None
                self.error = ("%s: %s" % (type(exc).__name__, exc))
            return self._model is not None

    def transcribe(self, pcm: Any, sample_rate: int) -> str:
        """转写一段音频，返回文字（失败返回空串，不抛异常）。"""
        if not self._ensure():
            return ""
        try:
            import numpy as np
        except Exception:
            return ""
        try:
            audio = resample_to_16k(pcm, sample_rate)
            # 太短的片段（<0.25 秒）不值得转，也容易出幻觉
            if audio.size < WHISPER_RATE // 4:
                return ""
            t0 = time.time()
            segments, _info = self._model.transcribe(
                audio, language=self.language, beam_size=self.beam_size,
                vad_filter=False,
                initial_prompt=self.initial_prompt or None,
                # 不许继承上一段的上下文，否则 whisper 容易把上一句
                # 复读一遍（和 122B 复读同一个毛病）
                condition_on_previous_text=False)
            text = "".join(s.text for s in segments).strip()
            # 模型把 initial_prompt 复述回来的那段要剔掉，
            # 否则会被当成老大说的话进记忆（见 strip_prompt_echo）
            text = strip_prompt_echo(text, self.initial_prompt)
            self.last_ms = (time.time() - t0) * 1000.0
            self.transcribed += 1
            return text
        except Exception as exc:
            self.error = ("%s: %s" % (type(exc).__name__, exc))
            return ""


class AsrWorker:
    # 后台线程 + **独立进程**跑 faster-whisper。
    #
    # 为什么必须独立进程：主进程里跑着 torch，它和 faster-whisper 背后的
    # ctranslate2 都带 OpenMP 运行时。同一个进程初始化两套 OpenMP 会把进程
    # 直接打挂——不是 Python 异常，是 C 层 abort，不留任何 traceback
    # （真机事故 2026-12-17：后端停在「加载模型，跑开场预热…」然后整个消失，
    #  只剩一个空 cmd 窗口）。所以 ASR 单独一个进程，见 pet/asr_server.py。

    def __init__(self, model=DEFAULT_MODEL, out=None, *, max_pending=3,
                 autostart=True):
        self.model = str(model or DEFAULT_MODEL)
        self.out = out if out is not None else queue.Queue()
        self.max_pending = max(1, int(max_pending))
        self._q = queue.Queue()
        self._stop = threading.Event()
        self.dropped = 0
        self.done = 0
        self.error = ''
        self.ready = False
        self.proc = None
        self._started = False
        self._autostart = bool(autostart)
        if self._autostart:
            self.start()

    def start(self) -> bool:
        # 起子进程 + 读写线程。返回有没有起来。
        #
        # 为什么要有 autostart=False（真机事故 2026-12-17）：
        #     主进程装模型要 torch -> libiomp5md.dll + cudnn64_9.dll；
        #     ASR 子进程装 ctranslate2 -> 它自己那份 libiomp5md.dll +
        #     cudnn64_9.dll。两套独立的 OpenMP + cuDNN 同时在一个机器上
        #     初始化，会跟 CUDA 驱动抢内部状态，偶发 0xc000001d（非法指令，
        #     C 层崩，不留 traceback -> 后端整个消失，只剩一个空 cmd 窗口）。
        #     实测：不带 ASR 跑两次全过；带 ASR 跑五次崩三次。
        #     所以让主进程先把模型装好，再起 ASR 子进程，两边不要同时
        #     做这套初始化。代价只是第一条语音晚转写一两秒。
        if self._started:
            return True
        self._started = True
        self._start_proc()
        if self.proc is None:
            self._started = False
            return False
        threading.Thread(target=self._read_loop, daemon=True,
                         name='haru-asr-r').start()
        threading.Thread(target=self._write_loop, daemon=True,
                         name='haru-asr-w').start()
        return True

    def _start_proc(self) -> None:
        try:
            import os
            import subprocess
            import sys
            root = Path(__file__).resolve().parent.parent
            env = dict(os.environ)
            env.setdefault('PYTHONIOENCODING', 'utf-8')
            env['NO_PROXY'] = env.get('NO_PROXY', '') + ',127.0.0.1,localhost'
            self.proc = subprocess.Popen(
                [sys.executable, '-m', 'pet.asr_server', self.model],
                cwd=str(root), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL, env=env)
        except Exception as exc:
            self.error = '起 ASR 子进程失败：%s' % exc

    def submit(self, pcm, sample_rate: int = 24000) -> None:
        # 交一段音频（不阻塞）。队列满了丢最老的。
        if self._stop.is_set():
            return
        if not self._started:
            if not self._autostart:
                # 还没 start()（主进程还在装模型）——这段音频先丢，
                # 不在这里偷偷把子进程拉起来（那正是要避开的撞车时机）。
                self.dropped += 1
                return
            self.start()
        if self.proc is None:
            return
        while self._q.qsize() >= self.max_pending:
            try:
                self._q.get_nowait()
                self.dropped += 1
            except queue.Empty:
                break
        self._q.put(pcm)

    def _write_loop(self) -> None:
        import struct
        try:
            import numpy as np
        except Exception:
            return
        while not self._stop.is_set():
            try:
                pcm = self._q.get(timeout=0.3)
            except queue.Empty:
                continue
            if pcm is None:
                break
            try:
                arr = np.asarray(pcm, dtype=np.float32).reshape(-1)
                arr = np.clip(arr, -1.0, 1.0)
                data = (arr * 32767.0).astype('<i2').tobytes()
                stdin = self.proc.stdin
                stdin.write(struct.pack('<I', len(data)))
                stdin.write(data)
                stdin.flush()
            except Exception as exc:
                self.error = '送音频给 ASR 失败：%s' % exc
                break

    def _read_loop(self) -> None:
        import json
        try:
            stdout = self.proc.stdout
        except Exception:
            return
        while not self._stop.is_set():
            try:
                line = stdout.readline()
            except Exception as exc:
                self.error = '读 ASR 结果失败：%s' % exc
                break
            if not line:
                break
            try:
                obj = json.loads(line.decode('utf-8', 'replace'))
            except Exception:
                continue
            if obj.get('ready'):
                self.ready = True
                continue
            if obj.get('error'):
                self.error = str(obj.get('error'))
                continue
            text = str(obj.get('text') or '').strip()
            if text:
                self.done += 1
                self.out.put(text)

    def stop(self) -> None:
        self._stop.set()
        try:
            if self.proc is not None:
                if self.proc.stdin is not None:
                    self.proc.stdin.close()
                self.proc.terminate()
        except Exception:
            pass

    def status(self) -> dict:
        return {'model': self.model, 'ready': self.ready, 'done': self.done,
                'dropped': self.dropped, 'error': self.error}


def build_worker(model: str = DEFAULT_MODEL, **kw: Any) -> AsrWorker | None:
    """建一个后台转写线程。model='off' 表示不启用。"""
    if not model or str(model).lower() in ("off", "none", "0"):
        return None
    # 传**模型名**（不是 AsrEngine 对象）：转写跑在独立进程里，
    # 引擎由那个进程自己建。传对象过去子进程只会收到一串 repr。
    return AsrWorker(model, **kw)


if __name__ == "__main__":
    import numpy as np
    eng = AsrEngine("base")
    sr = 24000
    t = np.linspace(0, 1.0, sr, endpoint=False, dtype=np.float32)
    print("引擎就绪（懒加载，首次转写才载模型）：", eng.status() if hasattr(eng, "status") else eng.model_name)
    print("转写 1 秒正弦波 ->", repr(eng.transcribe(t, sr)))
    print("用时 %.0f ms" % eng.last_ms)
