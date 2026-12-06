"""对照实验：122B 胡话到底由哪个变量触发。

一次加载模型，依次跑若干组「提示词 x eop_bias x speak_first」，每组记录：
她说出来的字、帧数、有声帧数、每帧 rms、前 20 帧的 token/rms 结构。

变量表（生产环境 = C 组）：
  A 简单提示词 + eop0.0 + 先开口      <- verify_122b_talk.py 的配置（对照组）
  B 简单提示词 + eop0.8 + 先开口
  C 完整角色卡+记忆 + eop0.8 + 不先开口  <- 生产环境
  D 完整角色卡+记忆 + eop0.0 + 不先开口
  E 只有角色卡(无记忆) + eop0.8 + 不先开口
  F 只有角色卡(无记忆) + eop0.0 + 不先开口
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HARU_LLAMA_HOME", str(ROOT / "models" / ".haru_llama"))
os.environ["HF_HUB_OFFLINE"] = "1"
for _v in ("NO_PROXY", "no_proxy"):
    os.environ[_v] = "127.0.0.1,localhost,::1,0.0.0.0"

import numpy as np

from pet.backend import LlamaBackend
from pet.card import build_system_prompt
from pet.memory import MemoryStore

SIMPLE = "你是一只可爱的桌面宠物团团，会用简短活泼的中文跟主人聊天。"


def card_prompt(with_memory: bool) -> str:
    facts = history = ""
    if with_memory:
        ms = MemoryStore(ROOT / "pet" / "memory.jsonl")
        facts = ms.facts_block()
        history = ms.history_block()
    return build_system_prompt("user_talk", "老大就在旁边，随便聊点什么",
                                persona="tuan", facts=facts, history=history,
                                other_name="老大")


def run(backend, name, prompt, speak_first, eop_bias, frames=140):
    backend.eop_bias = eop_bias
    t0 = time.time()
    backend.open(prompt, speak_first=speak_first)
    f = backend.start()
    texts: list[str] = []
    toks: list[int | None] = []
    rmss: list[float] = []
    while True:
        if f.text:
            texts.append(f.text)
        toks.append(f.token)
        a = f.audio
        if a is not None and len(a):
            r = float(np.sqrt(np.mean(np.square(a.astype(np.float32)))))
        else:
            r = 0.0
        rmss.append(r)
        if len(rmss) >= frames or f.done:
            break
        f = backend.step(np.zeros(3200, dtype=np.float32))
    spoken = "".join(texts)
    voiced = sum(1 for r in rmss if r > 0.005)
    print(f"=== {name} | eop_bias={eop_bias} speak_first={speak_first} | {time.time()-t0:.1f}s", flush=True)
    print(f"    她说: {spoken!r}", flush=True)
    print(f"    帧数={len(rmss)} 有声帧={voiced} max_rms={max(rmss):.4f} avg_rms={sum(rmss)/max(1,len(rmss)):.4f}", flush=True)
    head = " ".join(f"{t}:{r:.3f}" for t, r in list(zip(toks, rmss))[:24])
    print(f"    前24帧 token:rms = {head}", flush=True)
    return spoken


def main() -> int:
    reference = ROOT / "assets" / "voice.wav"
    backend = LlamaBackend(
        gguf=str(ROOT / "models" / "Haru-122B-GGUF"),
        quant="IQ2_S-IQ4_XS",
        reference_path=str(reference) if reference.is_file() else None,
        context=32768,          # 生产环境的 context（排除 context 是不是元凶）
        gpu_expert_layers=3,
        max_frames=27000,
    )
    t0 = time.time()
    backend.open(SIMPLE, speak_first=True)   # 只为触发模型加载
    print(f"model ready in {time.time()-t0:.1f}s", flush=True)
    backend.close()

    results = {}
    results["A"] = run(backend, "A 简单提示词 eop0.0 先开口", SIMPLE, True, 0.0)
    results["B"] = run(backend, "B 简单提示词 eop0.8 先开口", SIMPLE, True, 0.8)
    results["C"] = run(backend, "C 角色卡+记忆 eop0.8 不先开口", card_prompt(True), False, 0.8)
    results["D"] = run(backend, "D 角色卡+记忆 eop0.0 不先开口", card_prompt(True), False, 0.0)
    results["E"] = run(backend, "E 角色卡无记忆 eop0.8 不先开口", card_prompt(False), False, 0.8)
    results["F"] = run(backend, "F 角色卡无记忆 eop0.0 不先开口", card_prompt(False), False, 0.0)

    print("=" * 60, flush=True)
    for k, v in results.items():
        print(f"{k}: {v!r}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
