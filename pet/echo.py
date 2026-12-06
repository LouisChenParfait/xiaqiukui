"""回声检测：麦克风里是不是只有它自己的声音。

为什么要有这个模块
------------------
本机输出和输入都走 USBAudio2.0，喇叭离麦克风很近：它说话时麦克风会把它自己
的声音收进去。以前只按电平判断（超过阈值×倍数才算插话），可 AGC 会把回声一起
拉到目标电平，电平这招就废了——结果它会把自己打断，正在播的那句被硬切，
正是用户报的现象：「总是到某一个逗号前的字突然说到一半就掐断」。

v3.3：用真实数据重做判据（scripts/probe_echo.py + scripts/analyze_echo.py）
---------------------------------------------------------------------
实测（扬声器播 TTS 语音，USBAudio2.0 收回来，225 帧）：

    纯回声的声学回路只有 -40dB 左右：扬声器 rms 0.10，麦克风 raw 只有 0.0003。
    波形相关系数中位 0.20（p75 0.36），包络相关系数中位 0.50（p75 0.79）。

关键结论：**在这个声学环境里，回声和真人说话在电平上分不开**（回声 raw 0.0003，
真人 raw 0.0004~0.0014，只差 2~13dB），相关性也弱到分不开。把另一段语音按
信噪比混进回声里重算，包络相关中位从 0.50 变成 0.54——**基本没变**。

所以 v3.3 不再指望「精确识别回声」，而是换思路：

  1. 回声判据放宽但保留（包络相关 >= 0.45，或 波形相关 >= 0.35 且残差小）——
     能挡住一部分，别指望它挡住全部；
  2. **真正治抽风的是打断策略**：一次杂音就掐断句子太脆，改成
     「连续 barge_frames 帧都判定为真插话才打断」+「打断用淡出不断音」；
  3. 分块自适应增益的残差（res8）比单一增益（res1）更贴近真相：
     AGC 的增益在一帧内会漂移，单一增益会把「增益变了」误判成「不是回声」。

没有参考（没在放音 / 播放器没开）时返回 echo=False，交给上层按电平判断。
"""

from __future__ import annotations

from typing import Any

SAMPLE_RATE = 24000
FRAME_SAMPLES = 3200
FRAME_SEC = FRAME_SAMPLES / SAMPLE_RATE


def _corr(a, b) -> float:
    """归一化相关系数（各自去均值）。"""
    import numpy as np
    if len(a) < 3 or len(b) < 3:
        return 0.0
    da = a - a.mean()
    db = b - b.mean()
    na = float(np.linalg.norm(da))
    nb = float(np.linalg.norm(db))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(da, db) / (na * nb))


def _envelope(x, win: int = 240, hop: int = 60):
    """短时 RMS 包络。返回 (包络值, 每格中心对应的采样下标)。

    win=240 是 10ms，hop=60 是 2.5ms。包络比波形更抗「重采样/滤波」造成的失真——
    波形相关会被设备链路毁掉，包络相关不会。
    """
    import numpy as np
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    if n < win:
        return np.zeros(0), np.zeros(0, dtype=np.int64)
    sq = np.concatenate([[0.0], np.cumsum(x * x)])
    starts = np.arange(0, n - win + 1, hop)
    vals = np.sqrt((sq[starts + win] - sq[starts]) / win)
    return vals, starts + win // 2


class EchoDetector:
    """判断一段麦克风信号是不是「它自己的声音被收进去了」。"""

    def __init__(self, *, corr_thresh: float = 0.35, env_thresh: float = 0.45,
                 residual_ratio: float = 0.85, max_lag_ms: int = 600,
                 lag_step_ms: int = 10, blocks: int = 8):
        self.corr_thresh = corr_thresh
        self.env_thresh = env_thresh
        self.residual_ratio = residual_ratio
        self.max_lag = int(max_lag_ms * SAMPLE_RATE / 1000)
        self.lag_step = max(1, int(lag_step_ms * SAMPLE_RATE / 1000))
        self.blocks = blocks
        self.last: dict[str, Any] = {"corr": 0.0, "env": 0.0, "residual": 0.0,
                                     "mic": 0.0, "out": 0.0, "echo": False,
                                     "lag_ms": 0}

    # ------------------------------------------------------------ 内部
    def _env_corr(self, mm, t_mic, o, out_t0, base_lag: int):
        """在波形延迟附近 ±40ms 搜包络相关最大的延迟。"""
        import numpy as np
        eo, eo_i = _envelope(o)
        em, ei = _envelope(mm)
        if len(eo) < 3 or len(em) < 3:
            return 0.0, base_lag
        eo_t = out_t0 + eo_i / SAMPLE_RATE
        tm = t_mic - FRAME_SEC + ei / SAMPLE_RATE
        best_c = 0.0
        best_lag = base_lag
        # 独立地在 0~max_lag 全范围搜：真实声学环境里波形相关很弱
        # （122B 真机 corr 只有 0.13~0.30），best_lag 经常落在错的地方，
        # 原来只在它附近 ±40ms 找包络，包络相关跟着一起废掉。
        # 方向也要跟 analyze() 的波形搜索一致：输出比麦克风早 lag。
        for lag in range(0, self.max_lag + 1, self.lag_step):
            target = tm - lag / SAMPLE_RATE
            pos = np.searchsorted(eo_t, target) - 1
            ok = (pos >= 0) & (pos < len(eo))
            if int(ok.sum()) < 3:
                continue
            c = _corr(em[ok], eo[pos[ok]])
            if c > best_c:
                best_c = c
                best_lag = lag
        return best_c, best_lag

    def _residual(self, mm, seg) -> float:
        """分块自适应增益后的残差比（1 = 完全解释不了，0 = 完全解释得了）。"""
        import numpy as np
        nb = self.blocks
        bl = len(mm) // nb
        if bl < 8:
            return 1.0
        resid = 0.0
        energy = 0.0
        for k in range(nb):
            a = mm[k * bl:(k + 1) * bl]
            b = seg[k * bl:(k + 1) * bl]
            d = float(np.dot(b, b))
            beta = float(np.dot(a, b)) / d if d > 1e-12 else 0.0
            resid += float(np.sum((a - beta * b) ** 2))
            energy += float(np.sum(a * a))
        return float(np.sqrt(resid / max(energy, 1e-12)))

    # ------------------------------------------------------------ 对外
    def analyze(self, mic: Any, t_mic: float,
                output: Any = None, out_t0: float = 0.0) -> dict:
        """mic/t_mic：本帧麦克风信号与采集时刻；output/out_t0：播放器最近播出的波形。"""
        import numpy as np

        m = None if mic is None else np.asarray(mic, dtype=np.float32)
        mic_rms = (float(np.sqrt(np.mean(m * m)))
                   if (m is not None and m.size) else 0.0)
        info = {"corr": 0.0, "env": 0.0, "residual": 0.0, "mic": mic_rms,
                "out": 0.0, "echo": False, "lag_ms": 0}
        if m is None or mic_rms < 1e-5 or output is None or len(output) < 1024:
            self.last = info
            return info

        o = np.asarray(output, dtype=np.float32).reshape(-1)
        n = min(len(m), FRAME_SAMPLES)
        mm = m[:n].astype(np.float64)
        idx0 = int(round((t_mic - out_t0) * SAMPLE_RATE))

        best_c = 0.0
        best_lag = 0
        best_seg = None
        for lag in range(0, self.max_lag + 1, self.lag_step):
            s = idx0 - lag
            if s < 0 or s + n > len(o):
                continue
            seg = o[s:s + n].astype(np.float64)
            c = _corr(mm, seg)
            if c > best_c:
                best_c = c
                best_lag = lag
                best_seg = seg
        if best_seg is None:
            self.last = info
            return info

        env_c, env_lag = self._env_corr(mm, t_mic, o, out_t0, best_lag)
        res = self._residual(mm, best_seg)

        echo = bool(env_c >= self.env_thresh
                    or (best_c >= self.corr_thresh and res <= self.residual_ratio))
        info = {"corr": round(best_c, 3), "env": round(env_c, 3),
                "residual": round(res, 4), "mic": round(mic_rms, 6),
                "out": round(float(np.sqrt(np.mean(o * o))), 6),
                "lag_ms": int(env_lag * 1000 / SAMPLE_RATE), "echo": echo}
        self.last = info
        return info


__all__ = ["EchoDetector", "SAMPLE_RATE"]