# -*- coding: utf-8 -*-
"""音色漂移看门狗：她的声音滑向老大（男声）时拉回来。

为什么需要它
------------
Haru 是「语音进、语音出」的双工模型：老大（男声）的话从 user 声道进上下文，
秋裤的回答从 model 声道出。参考音是女声（基频中位约 279Hz），角色卡也写着
「女性」，但 4B 是 base 模型，聊上十来轮之后输出音色会慢慢往上下文的男声上滑 ——
听着就是「她突然变男声」。

软重建（每 12 轮 / 静置 5 分钟）会把会话重建一次，参考音重新进上下文，
音色也就拉回女声 —— 这就是老大听到的「说了几句变男声，说了几句又变回女声」。

这里把「被动等重建」变成「主动发现漂移就修」：
每轮结束后量一下刚播出去的音频的基频，跟参考音的基频比；
掉到明显偏低的档位（滑向男声）就重建会话，把音色拉回参考音。

基频怎么算
----------
归一化自相关（FFT 实现）。每帧 64ms、步进 32ms，在 60~400Hz 里找自相关峰，
取「仍然满足 0.85 倍峰值的最小的 lag」—— 这样不会把女声的 280Hz 判成 140Hz
（降八度是最常见的坑）。
"""

from __future__ import annotations

import wave
from typing import Any

SAMPLE_RATE = 24000
VOICE_MIN_HZ = 60.0
VOICE_MAX_HZ = 400.0
# 判定「滑向别的性别」的阈值：输出基频低于参考音的这个比例就算漂了
DRIFT_RATIO = 0.70
# 至少要有这么多秒的有声音频，才敢下判断
MIN_VOICED_SECONDS = 2.0
# 一帧低于这个 RMS 就当静音（模型安静帧的底噪是 3e-5 量级）
FRAME_MIN_RMS = 0.015


def _frame_f0(x, sr: int, nfft: int, lo: int, hi: int) -> float:
    """一帧的基频（Hz）；判不出来返回 0。"""
    import numpy as np

    n = len(x)
    if n < 64:
        return 0.0
    x = x - float(x.mean())
    energy = float(np.dot(x, x))
    if energy <= 1e-9:
        return 0.0
    spec = np.fft.rfft(x * np.hanning(n), nfft)
    acf = np.fft.irfft((spec * spec.conj()).real, nfft)[:n]
    if acf[0] <= 0:
        return 0.0
    acf = acf / acf[0]
    seg = acf[lo:hi]
    if seg.size < 3:
        return 0.0
    peak = float(seg.max())
    if peak < 0.35:
        return 0.0
    idx = int(np.argmax(seg))
    thr = 0.85 * peak
    while idx > 0 and float(seg[idx - 1]) >= thr:
        idx -= 1
    lag = lo + idx
    if 0 < idx < seg.size - 1:
        a = float(seg[idx - 1])
        b = float(seg[idx])
        c = float(seg[idx + 1])
        den = a - 2.0 * b + c
        if den != 0.0:
            lag = lag + 0.5 * (a - c) / den
    if lag <= 0:
        return 0.0
    return float(sr) / lag


def estimate_f0(audio: Any, sample_rate: int = SAMPLE_RATE, *,
                fmin: float = VOICE_MIN_HZ, fmax: float = VOICE_MAX_HZ,
                win_ms: float = 64.0, hop_ms: float = 32.0,
                min_rms: float = FRAME_MIN_RMS) -> tuple:
    """整段音频的中位基频（Hz）和有声秒数。测不出来返回 (0.0, 0.0)。"""
    import numpy as np

    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    if arr.size < int(sample_rate * 0.1):
        return 0.0, 0.0
    win = int(sample_rate * win_ms / 1000.0)
    hop = max(1, int(sample_rate * hop_ms / 1000.0))
    if arr.size < win:
        return 0.0, 0.0
    nfft = 1 << max(11, (int(win * 2) - 1).bit_length())
    lo = max(2, int(sample_rate / fmax))
    hi = min(win - 2, int(sample_rate / fmin))
    if hi <= lo + 2:
        return 0.0, 0.0
    f0s: list = []
    voiced = 0
    first_i = -1
    last_end = 0
    for i in range(0, arr.size - win + 1, hop):
        x = arr[i:i + win]
        rms = float(np.sqrt(np.mean(x * x)))
        if rms < min_rms:
            continue
        voiced += 1
        if first_i < 0:
            first_i = i
        last_end = i + win
        f = _frame_f0(x, sample_rate, nfft, lo, hi)
        if f > 0.0:
            f0s.append(f)
    # 有声时长 = 从第一个有声帧到最后一个有声帧的覆盖跨度
    #（不是帧数乘步进：最后一帧只覆盖了半个窗口）
    voiced_s = 0.0 if first_i < 0 else (last_end - first_i) / float(sample_rate)
    if len(f0s) < 3:
        return 0.0, voiced_s
    return float(np.median(f0s)), voiced_s


def load_audio(path: Any, sample_rate: int = SAMPLE_RATE):
    """读一个 16bit PCM 的 wav 成 float32 单声道；读不了返回 None。"""
    import numpy as np

    try:
        with wave.open(str(path), "rb") as w:
            ch = w.getnchannels()
            width = w.getsampwidth()
            sr = w.getframerate()
            raw = w.readframes(w.getnframes())
    except Exception:
        return None
    if width != 2 or not raw:
        return None
    arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if ch >= 2:
        arr = arr.reshape(-1, ch).mean(axis=1)
    if sr != sample_rate and arr.size:
        n_out = int(round(arr.size * sample_rate / float(sr)))
        if n_out > 1:
            src = np.linspace(0.0, 1.0, num=arr.size, endpoint=False)
            dst = np.linspace(0.0, 1.0, num=n_out, endpoint=False)
            arr = np.interp(dst, src, arr).astype(np.float32)
    return arr


def reference_f0(path: Any, sample_rate: int = SAMPLE_RATE) -> float:
    """参考音频的基频（Hz）；读不了返回 0。"""
    arr = load_audio(path, sample_rate)
    if arr is None:
        return 0.0
    f0, _ = estimate_f0(arr, sample_rate)
    return f0


def describe_f0(f0: float) -> str:
    """把基频说成人话。"""
    if f0 <= 0:
        return "测不出"
    if f0 < 165.0:
        return "偏低（男声区）"
    if f0 < 230.0:
        return "中低（偏男）"
    if f0 < 300.0:
        return "正常女声区"
    return "偏高（明亮女声）"


class VoiceGuard:
    """判断「她的声音是不是滑到别的性别去了」。

    用法：
        guard = VoiceGuard(ref_f0=279.0)
        res = guard.check(audio)
        if res["drift"]:
            ...  # 重建会话，把音色拉回参考音
    """

    def __init__(self, *, ref_f0: float, ratio: float = DRIFT_RATIO,
                 min_voiced: float = MIN_VOICED_SECONDS):
        self.ref_f0 = float(ref_f0)
        self.ratio = float(ratio)
        self.min_voiced = float(min_voiced)

    @property
    def threshold(self) -> float:
        """低于这个基频就算漂了。"""
        return self.ref_f0 * self.ratio

    def check(self, audio: Any, sample_rate: int = SAMPLE_RATE) -> dict:
        f0, voiced = estimate_f0(audio, sample_rate)
        res = {"f0": f0, "ref": self.ref_f0, "voiced": voiced, "drift": False}
        if f0 <= 0.0 or voiced < self.min_voiced:
            return res
        if f0 < self.threshold:
            res["drift"] = True
        return res
