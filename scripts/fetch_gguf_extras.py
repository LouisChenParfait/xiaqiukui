"""补齐 Haru-122B GGUF 仓库里缺的共用文件。

GGUF 仓库的结构（haru_llama/model.py 认这个）：

    Haru-122B-GGUF/
      config.json / tokenizer.json / tokenizer_config.json / codec.safetensors   <- 两个 build 共用
      IQ2_S-IQ4_XS/  *.gguf + *-audio.safetensors
      NVFP4/         *.gguf + *-audio.safetensors

大文件（*.gguf）要 48~72GB，通常手工下；这里只补几个小的/中等的：
共用文件 + 缺的那个 build 的 audio.safetensors。

用法：
    .venv-clean\Scripts\python.exe scripts\fetch_gguf_extras.py
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO = "higurashi-ai/Haru-122B-A10B-Preview-GGUF"
LOCAL = Path(os.environ.get("HARU_GGUF_DIR", ROOT / "models" / "Haru-122B-GGUF"))

FILES = [
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "codec.safetensors",
    "NVFP4/Haru-122B-A10B-Preview-NVFP4-audio.safetensors",
]


def main() -> int:
    from huggingface_hub import hf_hub_download

    LOCAL.mkdir(parents=True, exist_ok=True)
    print(f"仓库 {REPO}", flush=True)
    print(f"本地 {LOCAL}", flush=True)
    print(f"镜像 {os.environ.get('HF_ENDPOINT', 'huggingface.co')}", flush=True)
    bad = 0
    for name in FILES:
        try:
            p = hf_hub_download(REPO, name, local_dir=str(LOCAL))
            size = Path(p).stat().st_size
            print(f"  [OK] {name}  {size / 1e6:.1f} MB", flush=True)
        except Exception as exc:
            bad += 1
            print(f"  [FAIL] {name}: {exc}", flush=True)
    if bad:
        print(f"\n{bad} 个文件没下下来（网络？镜像？）", flush=True)
        return 1
    print("\n共用文件齐了，可以 --backend llama 起了。", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())