# Let the Haru-122B backend say something: a full turn with text and audio.
#
# The language model runs in llama.cpp (the local GGUF), the audio head and the
# codec run in torch on the GPU, so this is the whole pipeline end to end.
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault('HARU_LLAMA_HOME', str(ROOT / 'models' / '.haru_llama'))
os.environ['HF_HUB_OFFLINE'] = '1'
for _v in ('NO_PROXY', 'no_proxy'):
    os.environ[_v] = '127.0.0.1,localhost,::1,0.0.0.0'

import numpy as np

from pet.backend import LlamaBackend

PROMPT = '你是一只可爱的桌面宠物秋裤，会用简短活泼的中文跟主人聊天。'


def main() -> int:
    reference = ROOT / 'assets' / 'voice.wav'
    backend = LlamaBackend(
        gguf=str(ROOT / 'models' / 'Haru-122B-GGUF'),
        quant='IQ2_S-IQ4_XS',
        reference_path=str(reference) if reference.is_file() else None,
        context=8192,
        gpu_expert_layers=3,
        max_frames=256,
    )
    t0 = time.time()
    backend.open(PROMPT, speak_first=True)
    print('model ready in %.1fs' % (time.time() - t0), flush=True)

    frame = backend.start()
    steps = 0
    spoken = ''
    audio_frames = 0
    times = []
    while not frame.done and steps < 120:
        if frame.text:
            spoken += frame.text
        if frame.audio is not None:
            audio_frames += 1
        t = time.time()
        frame = backend.step(np.zeros(3200, dtype=np.float32))
        times.append((time.time() - t) * 1000)
        steps += 1
    backend.close()
    avg = sum(times) / max(len(times), 1)
    print('steps %d, audio frames %d, %.0f ms/frame (budget 133)' % (steps, audio_frames, avg), flush=True)
    print('she said: %s' % spoken, flush=True)
    return 0 if spoken else 1


if __name__ == '__main__':
    raise SystemExit(main())
