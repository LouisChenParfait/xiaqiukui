r"""v3 真实链路冒烟测试：用本机 Haru-4B 跑通「角色卡 -> 会话 -> 逐帧 -> 断句 -> 记忆」。

    .venv-clean\Scripts\python.exe scripts\smoke_v3.py

不接麦克风：用静音帧喂模型，看它开场的反应、文本管线拼出的完整句、记忆写入是否正常。
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pet.backend import TorchBackend
from pet.card import build_system_prompt
from pet.dialogue import Dialogue, DialogueConfig
from pet.memory import MemoryStore


def main() -> int:
    model = ROOT / "models" / "Haru-4B"
    ref = ROOT / "assets" / "voice.wav"
    if not model.exists():
        print("没有 models/Haru-4B，跳过")
        return 0

    print("加载模型…", flush=True)
    t0 = time.time()
    backend = TorchBackend(model_repo=str(model), device="cuda",
                           reference_path=str(ref) if ref.exists() else None,
                           seed=42)
    import tempfile
    memory = MemoryStore(Path(tempfile.gettempdir()) / "haru_smoke_memory.jsonl")
    sentences = []
    texts = []
    d = Dialogue(backend, memory,
                 config=DialogueConfig(persona="tuan", speak_first=True),
                 on_sentence=lambda s, k: sentences.append(s),
                 on_text=lambda t, k: texts.append(t))
    t0 = time.time()
    d.start()
    print(f"预热完成，用时 {time.time() - t0:.1f}s", flush=True)

    import numpy as np
    silence = np.zeros(3200, dtype=np.float32)
    t1 = time.time()
    n = 0
    for i in range(260):
        # 前几帧模拟「老大刚开口」，把语音门控的窗口打开
        voiced = (i < 8)
        d.feed(silence, voiced, 0.2 if voiced else 0.0)
        n += 1
        # 说完了（连续 30 帧没文字）就收工，检查记忆有没有落盘
        if len(sentences) >= 2 and not d.speaking and i > 40:
            break
    print(f"跑了 {n} 帧，耗时 {time.time() - t1:.1f}s", flush=True)
    print("拼出的完整句：", sentences, flush=True)
    print("最新文本：", texts[-1] if texts else "(无)", flush=True)
    print("记忆条目：", memory.history_block(5), flush=True)
    d.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
