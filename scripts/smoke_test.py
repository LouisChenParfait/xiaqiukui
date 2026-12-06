r"""真实模式冒烟测试：加载模型 + 跑一帧，验证环境可用。

    .venv-clean\Scripts\python.exe scripts\smoke_test.py
"""

from __future__ import annotations

import os
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

for _v in ("NO_PROXY", "no_proxy"):
    _o = os.environ.get(_v, "")
    os.environ[_v] = f"{_o},127.0.0.1,localhost,::1,0.0.0.0" if _o else "127.0.0.1,localhost,::1,0.0.0.0"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main() -> int:
    t0 = time.time()
    print("1. 检查 torch / CUDA", flush=True)
    import torch
    print(f"   torch {torch.__version__}, cuda={torch.cuda.is_available()}", flush=True)
    if not torch.cuda.is_available():
        print("   CUDA 不可用，退出", flush=True)
        return 1
    print(f"   GPU: {torch.cuda.get_device_name(0)}", flush=True)

    print("2. 导入 haru", flush=True)
    from haru import DuplexConfig, DuplexSession, HaruModel
    print("   ok", flush=True)

    print("3. 加载模型（本地）", flush=True)
    model = HaruModel.from_pretrained(str(ROOT / "models" / "Haru-4B"), device="cuda")
    print(f"   ok, {time.time() - t0:.1f}s", flush=True)

    print("4. 建会话 + speak_first", flush=True)
    from pet.card import build_system_prompt
    prompt = build_system_prompt("gpu_hot", "显卡在喘气")
    cfg = DuplexConfig(speak_first=True, eop_bias=0.5, max_frames=16)
    session = DuplexSession(model, system_prompt=prompt, config=cfg)
    frame = session.start()
    print(f"   frame0: audio={frame.audio.shape}, text={frame.text!r}, {frame.seconds*1000:.1f}ms", flush=True)

    print("5. 再跑两帧", flush=True)
    silence = __import__("numpy").zeros(3200, dtype="float32")
    for _ in range(2):
        frame = session.step(silence)
        print(f"   frame{frame.index}: {frame.seconds*1000:.1f}ms, done={frame.done}", flush=True)

    print(f"全部通过，总耗时 {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
