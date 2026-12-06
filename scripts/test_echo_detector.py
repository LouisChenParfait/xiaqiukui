# Echo detector on a realistic acoustic path: the speaker is heard through a
# room (reverb) and the USB mic adds noise, so the waveform correlation is
# weak - which is exactly what the 122B backend showed in the wild (corr 0.2).
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np

from pet.echo import EchoDetector, SAMPLE_RATE, FRAME_SAMPLES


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


def room_ir(seconds: float = 0.09, seed: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(seconds * SAMPLE_RATE)
    ir = rng.normal(0, 1, n) * np.exp(-np.linspace(0, 6, n))
    ir[0] = 1.0
    return (ir / np.abs(ir).sum()).astype(np.float32)


def main() -> int:
    rng = np.random.default_rng(11)
    out = speech_like(3.0, seed=1)
    ir = room_ir()
    delay = 2400
    t_mic = 1.5
    idx = int(t_mic * SAMPLE_RATE) - delay
    heard = np.convolve(out[idx:idx + FRAME_SAMPLES + len(ir)], ir, mode='same')
    mic = (heard[:FRAME_SAMPLES] * 0.35).astype(np.float32)
    mic += rng.normal(0, 0.004, len(mic)).astype(np.float32)
    det = EchoDetector()
    info = det.analyze(mic, t_mic, output=out, out_t0=0.0)
    print('room echo :', info)
    return 0 if info.get('echo') else 1


if __name__ == '__main__':
    raise SystemExit(main())
