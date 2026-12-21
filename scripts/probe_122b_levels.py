# Measure the audio level of every frame the Haru-122B backend produces.
#
# The speech gate decides 'is she talking right now' by the energy of the frame
# (0.002) or by a text token. That threshold was measured on the 4B. If the
# 122B is quieter, her real syllables get replaced by digital silence: the
# bubble keeps growing but nothing comes out of the speakers.
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault('HARU_LLAMA_HOME', str(ROOT / 'models' / '.haru_llama'))
os.environ['HF_HUB_OFFLINE'] = '1'

import numpy as np

from pet.backend import LlamaBackend


def main() -> int:
    backend = LlamaBackend(
        gguf=str(ROOT / 'models' / 'Haru-122B-GGUF'),
        quant='IQ2_S-IQ4_XS',
        reference_path=str(ROOT / 'assets' / 'voice.wav'),
        context=8192, gpu_expert_layers=3, max_frames=256,
    )
    backend.open('你是一只可爱的桌面宠物秋裤，会用简短活泼的中文跟主人聊天。',
                 speak_first=True)
    print('silent tokens:', sorted(backend.silent_tokens), flush=True)
    rows = []
    frame = backend.start()
    for i in range(90):
        audio = getattr(frame, 'audio', None)
        rms = 0.0
        if audio is not None:
            rms = float(np.sqrt(np.mean(np.asarray(audio, dtype=np.float32) ** 2)))
        token = getattr(frame, 'token', None)
        text = (getattr(frame, 'text', '') or '').replace('\n', ' ')
        rows.append((i, token, text, rms))
        frame = backend.step(np.zeros(3200, dtype=np.float32))
    backend.close()

    print('\nidx  token   text             rms')
    for i, token, text, rms in rows:
        mark = text[:16] if text else '-'
        print('%3d  %-6s  %-16s  %8.5f' % (i, token, mark, rms), flush=True)

    values = sorted(r for _, _, _, r in rows)
    print('\nrms sorted:', ' '.join('%.4f' % v for v in values))
    for t in (0.0005, 0.001, 0.002, 0.005):
        gated = sum(1 for _, _, _, r in rows if r <= t)
        print('threshold %.4f -> %d/%d frames below (would be silenced)' % (t, gated, len(rows)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
