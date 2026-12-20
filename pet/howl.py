"""声学啸叫看门狗：抓「模型输出崩塌成单频纯音」。

为什么需要它（真机录音 2026-12-07 13:26:08 实测）
--------------------------------------------------
老大录了一段 51 秒的啸叫。分析结果：

    0 - 10.5s   团团的正常说话（转写：「洗手啦，洗手啦，洗手啦……」，已经在复读）
    11.5s - 结束  一段 **9600 Hz 纯音**，持续 39.7 秒

这段纯音在桌宠自己的落盘波形里就有（models/.haru_llama/playback/play_degenerate_0007~0009，
9601.0 Hz、3dB 带宽 0.2~0.3 Hz）——那是**进声卡之前**的模型输出，所以来源只能是模型。

判据（两道都要满足）
--------------------
1. **高频占比**：一帧里 >4kHz 的能量 / 总能量 > 0.8。
   实测团团的说话：中位 0.172、p90 0.566、p99 0.824；啸叫段：中位 0.979。
2. **窄带确认**：连续若干帧拼成一个窗口做一次 FFT，全局谱峰的 3dB 带宽 < 5 Hz，
   且相邻窗口的峰位漂移 < 30 Hz。
   人声的话，窗口里的全局峰在 F0 和谐波之间来回跳；纯音则锁死。

单帧阈值不够——团团的说话里就有单帧冲到 0.902（sibilant「咝」）。
所以必须要求**连续 hold_frames 帧**都可疑（默认 8 帧 ≈ 0.53s）才判定。

和 pet/dialogue.py 里那套「文字判据」是互补的两条路：
  文字判据：靠「有声音但没出字」判断，要等 20 个有声帧（2.7s）才动手；
  声学判据：0.53s 就能按住，而且**不依赖模型有没有吐字**。

实测（10.5s 真实语音 + 39.7s 啸叫 + 桌宠落盘样本）：
    说话段误报 0 次，啸叫段 4 次命中，起点后 1.5s 内触发。
"""

from __future__ import annotations

from collections import deque
from typing import Any

SAMPLE_RATE = 24000
FRAME_SAMPLES = 3200


class HowlDetector:
    """检测「一帧模型输出是不是崩塌成了单频纯音」。

    用法（对话主管里）：

        det = HowlDetector()
        ...
        if det.feed(frame.audio):
            self._cut_runaway("声学啸叫：输出崩塌成单频纯音")

    触发后需要 reset()（新一轮开始时调用）。
    """

    def __init__(self, *, sample_rate: int = SAMPLE_RATE,
                 hf_hz: float = 4000.0,
                 hf_ratio: float = 0.8,
                 hold_frames: int = 8,
                 max_bandwidth_hz: float = 5.0,
                 max_drift_hz: float = 30.0,
                 min_rms: float = 0.002):
        self.sr = int(sample_rate)
        self.hf_hz = float(hf_hz)
        self.hf_ratio = float(hf_ratio)
        self.hold_frames = max(1, int(hold_frames))
        self.max_bandwidth_hz = float(max_bandwidth_hz)
        self.max_drift_hz = float(max_drift_hz)
        self.min_rms = float(min_rms)
        self._win: deque = deque(maxlen=self.hold_frames)
        self._streak = 0
        self._last_peak: float | None = None
        self._fired = False
        self.triggers = 0

    # ------------------------------------------------------------------
    def reset(self) -> None:
        """新一轮开始时调用：清空状态，重新武装。"""
        self._win.clear()
        self._streak = 0
        self._last_peak = None
        self._fired = False

    def feed(self, pcm: Any) -> bool:
        """喂一帧模型输出。返回 True = 判定为啸叫。"""
        if self._fired:
            return True
        a = self._as_array(pcm)
        if a is None or a.size < 64:
            self._streak = 0
            self._win.clear()
            return False

        rms = float((a * a).mean() ** 0.5)
        if rms < self.min_rms:
            # 静音帧：连续计数断掉（纯音之间的缝也会断）
            self._streak = 0
            self._win.clear()
            return False

        spec = self._spec(a)
        total = float(spec.sum())
        if total <= 0.0:
            self._streak = 0
            self._win.clear()
            return False
        freqs = self._freqs(a.size)
        hf = float(spec[freqs > self.hf_hz].sum() / total)
        if hf <= self.hf_ratio:
            self._streak = 0
            self._win.clear()
            return False

        # 单帧通过：进窗口
        self._win.append(a)
        self._streak += 1
        if self._streak < self.hold_frames:
            return False

        # 连续够多了：做窄带确认
        peak, bw = self._narrowband()
        if peak is None:
            return False
        drift = None
        if self._last_peak is not None:
            drift = abs(peak - self._last_peak)
        self._last_peak = peak
        if bw > self.max_bandwidth_hz:
            return False
        if drift is not None and drift > self.max_drift_hz:
            return False

        self._fired = True
        self.triggers += 1
        return True

    # ------------------------------------------------------------------
    @staticmethod
    def _as_array(pcm: Any):
        if pcm is None:
            return None
        try:
            import numpy as np
            a = np.asarray(pcm, dtype=np.float32).ravel()
            return a if a.size else None
        except Exception:
            return None

    def _spec(self, a):
        import numpy as np
        return np.abs(np.fft.rfft(a * np.hanning(a.size))) ** 2

    def _freqs(self, n: int):
        import numpy as np
        return np.fft.rfftfreq(n, 1.0 / self.sr)

    def _narrowband(self):
        """把窗口拼起来算一次谱峰：返回 (峰位 Hz, 3dB 带宽 Hz)。

        **只在高频区里找峰**（>hf_hz）。这一点很关键：跑飞不一定把能量全压在
        那一根纯音上——实测 5.1kHz 那档，5098Hz 只占总能量的 1%，大头在低频。
        要是拿全局峰做窄带确认，那一档就会被判成「宽带」而漏掉。
        高频占比那道闸已经保证「能量大头在 4kHz 以上」，这里再确认
        「这部分高频能量集中在一根窄线上」。
        """
        import numpy as np
        if not self._win:
            return None, None
        w = np.concatenate(list(self._win))
        if w.size < 1024:
            return None, None
        S = np.abs(np.fft.rfft(w * np.hanning(w.size))) ** 2
        if S.sum() <= 0:
            return None, None
        freqs = np.fft.rfftfreq(w.size, 1.0 / self.sr)
        band = np.where(freqs > self.hf_hz)[0]
        if band.size < 4:
            return None, None
        k = int(band[int(np.argmax(S[band]))])
        df = self.sr / float(w.size)
        # 抛物线插值求峰位
        peak = k * df
        if 0 < k < len(S) - 1:
            a0, a1, a2 = float(S[k - 1]), float(S[k]), float(S[k + 1])
            den = a0 - 2.0 * a1 + a2
            if den != 0.0:
                d = 0.5 * (a0 - a2) / den
                if -1.0 < d < 1.0:
                    peak = (k + d) * df
        # 3dB 带宽（线性插值到半高点）
        half = float(S[k]) / 2.0
        lo = k
        while lo > 0 and S[lo] > half:
            lo -= 1
        hi = k
        while hi < len(S) - 1 and S[hi] > half:
            hi += 1
        left = lo * df
        if lo < k and S[k] != S[lo]:
            left = (lo + (half - S[lo]) / (S[k] - S[lo])) * df
        right = hi * df
        if hi > k and S[k] != S[hi]:
            right = (hi - (half - S[hi]) / (S[k] - S[hi])) * df
        return float(peak), float(max(0.0, right - left))

    def stats(self) -> dict:
        return {"streak": self._streak, "fired": self._fired,
                "peak_hz": self._last_peak, "triggers": self.triggers}


__all__ = ["HowlDetector", "SAMPLE_RATE", "FRAME_SAMPLES"]
