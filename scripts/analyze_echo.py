"""离线分析回声数据，把「像回声 / 像真人插话」的判据量出来。

输入：logs/echo_probe.npz（probe_echo.py 采的）
  mic / mic_t：麦克风每帧波形 + 采集时刻
  out / out_t：真正播给声卡的每帧波形 + 时刻

算四个指标（每个麦克风帧一组）：
  wave_corr  最佳延迟处的波形相关系数（老判据用）
  env_corr   最佳延迟处的**包络**相关系数（抗重采样/失真）
  res1       单一增益系数下的残差比（老判据用）
  res8       **分 8 块各自算增益**后的残差比（抗 AGC 增益漂移）

再模拟「真人插话」：把另一段语音按不同信噪比混进回声里，
看两个指标能不能把「纯回声」和「回声+人声」分开。

用法：python scripts/analyze_echo.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SAMPLE_RATE = 24000
FRAME_SAMPLES = 3200
FRAME_SEC = FRAME_SAMPLES / SAMPLE_RATE

ENV_WIN = 240        # 10ms
ENV_HOP = 60         # 2.5ms


def envelope(x: np.ndarray, win: int = ENV_WIN, hop: int = ENV_HOP):
    """短时 RMS 包络，返回 (值, 每一格中心时刻的采样点索引)。"""
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    if n < win:
        return np.zeros(0), np.zeros(0, dtype=np.int64)
    sq = np.concatenate([[0.0], np.cumsum(x * x)])
    starts = np.arange(0, n - win + 1, hop)
    vals = np.sqrt((sq[starts + win] - sq[starts]) / win)
    return vals, starts + win // 2


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3:
        return 0.0
    da = a - a.mean()
    db = b - b.mean()
    na = float(np.linalg.norm(da))
    nb = float(np.linalg.norm(db))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(da, db) / (na * nb))


class Analyzer:
    """把 mic / out 对齐，算四个指标。"""

    def __init__(self, out: np.ndarray, out_t: np.ndarray,
                 max_lag_ms: float = 600.0, lag_step_ms: float = 5.0):
        # 参考是「一串连续采样」，原数据是 (帧数, 3200) 的二维表，必须摊平
        self.out = np.asarray(out, dtype=np.float64).reshape(-1)
        self.out_t = float(out_t[0]) if len(out_t) else 0.0
        self.max_lag = int(max_lag_ms * SAMPLE_RATE / 1000)
        self.lag_step = max(1, int(lag_step_ms * SAMPLE_RATE / 1000))
        self.eo, self.eo_i = envelope(self.out)
        self.eo_t = self.out_t + self.eo_i / SAMPLE_RATE

    def _ref_seg(self, t_mic: float, lag: int):
        """取参考波形段：起点按 (t_mic - 133ms - 延迟) 对齐。"""
        idx = int(round((t_mic - self.out_t) * SAMPLE_RATE)) - lag
        if idx < 0 or idx + FRAME_SAMPLES > len(self.out):
            return None
        return self.out[idx:idx + FRAME_SAMPLES]

    def _env_corr(self, t_mic: float, lag: int) -> float:
        """包络相关：mic 包络与参考包络（按延迟对齐）。"""
        em, ei = envelope(self._mic)
        if len(em) < 3:
            return 0.0
        tm = t_mic - FRAME_SEC + ei / SAMPLE_RATE
        target = tm + lag / SAMPLE_RATE
        pos = np.searchsorted(self.eo_t, target) - 1
        ok = (pos >= 0) & (pos < len(self.eo))
        if ok.sum() < 3:
            return 0.0
        ref = self.eo[pos[ok]]
        mic = em[ok]
        return _corr(mic, ref)

    def metrics(self, mic: np.ndarray, t_mic: float) -> dict:
        self._mic = np.asarray(mic, dtype=np.float64)
        mm = self._mic
        mic_rms = float(np.sqrt(np.mean(mm * mm))) if len(mm) else 0.0
        best = None
        for lag in range(0, self.max_lag + 1, self.lag_step):
            seg = self._ref_seg(t_mic, lag)
            if seg is None:
                continue
            c = _corr(mm, seg)
            if best is None or c > best[0]:
                best = (c, lag, seg)
        if best is None:
            return {"wave_corr": 0.0, "env_corr": 0.0, "res1": 1.0, "res8": 1.0,
                    "lag_ms": 0, "mic_rms": mic_rms}
        wave_corr, lag, seg = best
        # 包络相关在波形延迟附近再搜一遍（±40ms）
        env_corr = 0.0
        env_lag = lag
        for d in range(-960, 961, self.lag_step):
            l2 = lag + d
            if l2 < 0:
                continue
            c = self._env_corr(t_mic, l2)
            if c > env_corr:
                env_corr = c
                env_lag = l2
        # 单一增益残差
        den = float(np.dot(seg, seg))
        beta = float(np.dot(mm, seg)) / den if den > 1e-12 else 0.0
        res1 = float(np.sqrt(np.mean((mm - beta * seg) ** 2)) / max(mic_rms, 1e-12))
        # 分块增益残差（抗 AGC 增益漂移）
        nb = 8
        bl = len(mm) // nb
        resid = 0.0
        energy = 0.0
        for k in range(nb):
            a = mm[k * bl:(k + 1) * bl]
            b = seg[k * bl:(k + 1) * bl]
            d = float(np.dot(b, b))
            beta_k = float(np.dot(a, b)) / d if d > 1e-12 else 0.0
            resid += float(np.sum((a - beta_k * b) ** 2))
            energy += float(np.sum(a * a))
        res8 = float(np.sqrt(resid / max(energy, 1e-12)))
        return {"wave_corr": round(wave_corr, 4), "env_corr": round(env_corr, 4),
                "res1": round(res1, 4), "res8": round(res8, 4),
                "lag_ms": round(env_lag * 1000 / SAMPLE_RATE, 1),
                "mic_rms": round(mic_rms, 5)}


def _stats(name: str, vals: list) -> None:
    if not vals:
        print(f"  {name}: 无数据")
        return
    a = np.array(vals)
    q = np.percentile(a, [5, 25, 50, 75, 95])
    print(f"  {name}: 中位 {q[2]:.3f}  [p5 {q[0]:.3f} | p25 {q[1]:.3f} | "
          f"p75 {q[3]:.3f} | p95 {q[4]:.3f}]  最大 {a.max():.3f}")


def main() -> int:
    path = ROOT / "logs" / "echo_probe.npz"
    if not path.exists():
        print("缺少", path, "先跑 scripts/probe_echo.py")
        return 1
    d = np.load(path)
    mic = d["mic"]
    mic_t = d["mic_t"]
    out = d["out"]
    out_t = d["out_t"]
    print(f"数据：mic {mic.shape} out {out.shape}")

    an = Analyzer(out, out_t)

    # ---- 1) 纯音标定段：回路延迟与增益
    tone_n = int(2.0 * SAMPLE_RATE / FRAME_SAMPLES)
    print("\n== 纯音标定（前 2 秒 1kHz）==")
    for i in range(min(tone_n, len(mic))):
        m = an.metrics(mic[i], float(mic_t[i]))
        print(f"  帧{i:>3} 延迟 {m["lag_ms"]:>6}ms  波形相关 {m["wave_corr"]:.3f}"
              f"  包络相关 {m["env_corr"]:.3f}  残差1 {m["res1"]:.3f}"
              f"  残差8 {m["res8"]:.3f}  麦电平 {m["mic_rms"]:.5f}")

    # ---- 2) 语音段：纯回声的指标分布
    rows = []
    for i in range(tone_n, len(mic)):
        rows.append(an.metrics(mic[i], float(mic_t[i])))
    print("\n== 语音段（纯回声，无人说话）指标分布 ==")
    _stats("波形相关", [r["wave_corr"] for r in rows])
    _stats("包络相关", [r["env_corr"] for r in rows])
    _stats("残差比(单增益)", [r["res1"] for r in rows])
    _stats("残差比(分块增益)", [r["res8"] for r in rows])
    loud = [r for r in rows if r["mic_rms"] > 0.002]
    print(f"  （其中 麦电平>0.002 的帧 {len(loud)}/{len(rows)}）")
    if loud:
        _stats("波形相关(响)", [r["wave_corr"] for r in loud])
        _stats("包络相关(响)", [r["env_corr"] for r in loud])
        _stats("残差比(单增益,响)", [r["res1"] for r in loud])
        _stats("残差比(分块,响)", [r["res8"] for r in loud])

    # ---- 3) 模拟真人插话：混一段别人的语音进去
    other = ROOT / "assets" / "voices" / "zh-CN-YunjianNeural.wav"
    if other.exists():
        import librosa
        sp, _ = librosa.load(str(other), sr=SAMPLE_RATE, mono=True)
        sp = np.asarray(sp, dtype=np.float64)
        print("\n== 模拟真人插话（把另一段语音按信噪比混进回声）==")
        for snr_db in (-6.0, -3.0, 0.0, 3.0, 6.0):
            mix_rows = []
            for i in range(tone_n, len(mic)):
                m = mic[i].astype(np.float64)
                o = an.metrics(m, float(mic_t[i]))
                if o["mic_rms"] < 0.002:
                    continue
                start = (i - tone_n) * FRAME_SAMPLES
                seg = sp[start % max(1, len(sp) - FRAME_SAMPLES):
                           start % max(1, len(sp) - FRAME_SAMPLES) + FRAME_SAMPLES]
                if len(seg) < FRAME_SAMPLES:
                    continue
                echo_rms = max(o["mic_rms"], 1e-9)
                user_rms = echo_rms * (10 ** (snr_db / 20.0))
                u = seg - seg.mean()
                u = u * (user_rms / max(float(np.sqrt(np.mean(u * u))), 1e-9))
                mixed = m + u
                mix_rows.append(an.metrics(mixed, float(mic_t[i])))
            if not mix_rows:
                continue
            print(f"  信噪比 {snr_db:+.0f} dB（人声比回声高 {snr_db} dB）")
            _stats("  波形相关", [r["wave_corr"] for r in mix_rows])
            _stats("  包络相关", [r["env_corr"] for r in mix_rows])
            _stats("  残差比(单增益)", [r["res1"] for r in mix_rows])
            _stats("  残差比(分块)", [r["res8"] for r in mix_rows])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())