# Work out how to tell 'her own voice coming back' from 'the user really
# interrupted', using the real frames the backend dumped when it interrupted
# itself.
#
# For every case: find the alignment between the microphone frame and what
# she was playing, then measure how much of the microphone signal that
# explains. If the echo explains almost everything -> she interrupted
# herself (must not happen). If a lot is left over -> the user spoke.
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np

from pet.echo import EchoDetector, SAMPLE_RATE, FRAME_SAMPLES, _corr, _envelope

CASES = ROOT / 'models' / '.haru_llama' / 'echo_cases'


def speech_like(seconds: float, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(seconds * SAMPLE_RATE)
    x = np.zeros(n, dtype=np.float32)
    t = 0.0
    while t < seconds:
        start = int(t * SAMPLE_RATE)
        length = int((0.05 + 0.10 * rng.random()) * SAMPLE_RATE)
        end = min(start + length, n)
        if end > start:
            x[start:end] = rng.normal(0, 0.2, end - start).astype(np.float32)
        t += length / SAMPLE_RATE + 0.03 + 0.08 * rng.random()
    return x


def wide_env_corr(mic, t_mic, out, out_t0, max_lag_ms=800, step_ms=10):
    """Best envelope correlation over the whole lag range, and its lag."""
    eo, eo_i = _envelope(out)
    em, ei = _envelope(mic)
    if len(eo) < 3 or len(em) < 3:
        return 0.0, 0
    eo_t = out_t0 + eo_i / SAMPLE_RATE
    tm = t_mic - FRAME_SAMPLES / SAMPLE_RATE + ei / SAMPLE_RATE
    best_c, best_lag = 0.0, 0
    for lag in range(0, int(max_lag_ms * SAMPLE_RATE / 1000), int(step_ms * SAMPLE_RATE / 1000)):
        target = tm - lag / SAMPLE_RATE
        pos = np.searchsorted(eo_t, target) - 1
        ok = (pos >= 0) & (pos < len(eo))
        if int(ok.sum()) < 3:
            continue
        c = _corr(em[ok], eo[pos[ok]])
        if c > best_c:
            best_c, best_lag = c, lag
    return best_c, best_lag


def wave_corr(mic, t_mic, out, out_t0, max_lag_ms=800, step_ms=10):
    best_c, best_lag, best_seg = 0.0, 0, None
    idx0 = int(round((t_mic - out_t0) * SAMPLE_RATE))
    n = min(len(mic), FRAME_SAMPLES)
    mm = mic[:n].astype(np.float64)
    for lag in range(0, int(max_lag_ms * SAMPLE_RATE / 1000), int(step_ms * SAMPLE_RATE / 1000)):
        s = idx0 - lag
        if s < 0 or s + n > len(out):
            continue
        seg = out[s:s + n].astype(np.float64)
        c = _corr(mm, seg)
        if c > best_c:
            best_c, best_lag, best_seg = c, lag, seg
    return best_c, best_lag, best_seg


def residual(mic, seg, blocks=8):
    if seg is None:
        return 1.0
    n = min(len(mic), len(seg))
    a = mic[:n].astype(np.float64)
    b = seg[:n].astype(np.float64)
    bl = n // blocks
    if bl < 8:
        return 1.0
    resid = 0.0
    energy = 0.0
    for k in range(blocks):
        aa = a[k * bl:(k + 1) * bl]
        bb = b[k * bl:(k + 1) * bl]
        d = float(np.dot(bb, bb))
        beta = float(np.dot(aa, bb)) / d if d > 1e-12 else 0.0
        resid += float(np.sum((aa - beta * bb) ** 2))
        energy += float(np.sum(aa * aa))
    return float(np.sqrt(resid / max(energy, 1e-12)))


def main() -> int:
    files = sorted(CASES.glob('case_*.npz'))
    if not files:
        print('no cases in', CASES)
        return 1
    print('%-14s %7s %7s %7s %7s %7s %7s' % ('case', 'mic_rms', 'out_rms', 'wave', 'env', 'lag', 'resid'))
    for f in files:
        d = np.load(f)
        mic = d['mic']
        out = d['out']
        t_mic = float(d['t_mic'])
        out_t0 = float(d['out_t0'])
        env, env_lag = wide_env_corr(mic, t_mic, out, out_t0)
        wave, wave_lag, seg = wave_corr(mic, t_mic, out, out_t0)
        # 用包络找到的对齐再算残差
        idx0 = int(round((t_mic - out_t0) * SAMPLE_RATE)) - env_lag
        n = min(len(mic), FRAME_SAMPLES)
        seg_env = out[idx0:idx0 + n].astype(np.float64) if idx0 >= 0 and idx0 + n <= len(out) else None
        res = residual(mic, seg_env if seg_env is not None else seg)
        mr = float(np.sqrt(np.mean(mic.astype(np.float64) ** 2)))
        orr = float(np.sqrt(np.mean(out.astype(np.float64) ** 2)))
        print('%-14s %7.4f %7.4f %7.3f %7.3f %7d %7.3f' % (
            f.stem, mr, orr, wave, env, env_lag * 1000 // SAMPLE_RATE, res))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
