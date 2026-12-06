# Load the Haru-122B GGUF in llama.cpp and run one forward pass.
#
# This is the check that the 122B backend really works: the model is opened
# (the experts stay in host memory, the rest goes to the GPU) and a few
# positions are pushed through it.
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault('HARU_LLAMA_HOME', str(ROOT / 'models' / '.haru_llama'))

import numpy as np
import torch

from haru_llama.engine import LlamaEngine

GGUF = ROOT / 'models' / 'Haru-122B-GGUF' / 'IQ2_S-IQ4_XS' / 'Haru-122B-A10B-Preview-IQ2_S-IQ4_XS-00001-of-00002.gguf'


def main() -> int:
    if not GGUF.is_file():
        print('missing', GGUF)
        return 1
    print('gguf:', GGUF)
    t0 = time.time()
    engine = LlamaEngine(GGUF, threads=32, context=8192, batch=512, gpu_expert_layers=3)
    print('loaded in %.1fs, hidden size %d' % (time.time() - t0, engine.hidden_size))
    if torch.cuda.is_available():
        print('gpu: %s, %.1f GiB used' % (torch.cuda.get_device_name(0), torch.cuda.memory_allocated() / 2**30))
    sequence = engine.new_sequence()
    positions = 8
    x = torch.zeros(1, positions, engine.hidden_size, dtype=torch.float32)
    t1 = time.time()
    hidden = sequence.forward(x)
    dt = time.time() - t1
    print('forward: %d positions in %.2fs (%.0f ms/position), hidden %s' % (positions, dt, dt * 1000 / positions, tuple(hidden.shape)))
    print('finite:', bool(torch.isfinite(hidden).all()))
    engine.close()
    return 0


if __name__ == '__main__':
    sys.exit(main())
