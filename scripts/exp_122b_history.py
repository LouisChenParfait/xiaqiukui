"""第二轮对照：历史记忆怎么写才不会让 122B 照抄。

上一轮已证实：把「你回了一句「胡话」」灌进提示词 -> 模型逐字复读胡话；
去掉记忆块 -> 正常人话。

这一轮用**干净**内容测不同写法，看「复读」是内容问题还是写法问题：
  V1 现状写法（她的原话被引用）   预期复读
  V2 只引用老大说过的话
  V3 不引用原话，只用一句叙述
  V4 完全不给历史
  V5 现状写法 + 明确标注「别复读」

判定标准：输出里出现被注入的原句 = 复读；否则 = 正常。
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

HER_LINE = "老大，你今天忙到什么时候呀？"
USER_LINE = "我还在调桌宠的语音"


def base_prompt(history: str = "") -> str:
    return build_system_prompt("user_talk", "老大就在旁边，随便聊点什么",
                               persona="tuan", facts="", history=history,
                               other_name="老大")


def run(backend, name, prompt, frames=140):
    t0 = time.time()
    backend.open(prompt, speak_first=False)
    f = backend.start()
    texts: list[str] = []
    rmss: list[float] = []
    while True:
        if f.text:
            texts.append(f.text)
        a = f.audio
        r = float(np.sqrt(np.mean(np.square(a.astype(np.float32))))) if (a is not None and len(a)) else 0.0
        rmss.append(r)
        if len(rmss) >= frames or f.done:
            break
        f = backend.step(np.zeros(3200, dtype=np.float32))
    spoken = "".join(texts)
    parrot = ("忙到什么时候" in spoken) or ("调桌宠的语音" in spoken)
    print(f"=== {name} | {time.time()-t0:.1f}s | 复读={parrot}", flush=True)
    print(f"    她说: {spoken!r}", flush=True)
    print(f"    有声帧={sum(1 for r in rmss if r > 0.005)}/{len(rmss)} max_rms={max(rmss):.4f}", flush=True)
    return spoken, parrot


def main() -> int:
    reference = ROOT / "assets" / "voice.wav"
    backend = LlamaBackend(
        gguf=str(ROOT / "models" / "Haru-122B-GGUF"),
        quant="IQ2_S-IQ4_XS",
        reference_path=str(reference) if reference.is_file() else None,
        context=32768,
        gpu_expert_layers=3,
        max_frames=27000,
    )
    t0 = time.time()
    backend.open("预热", speak_first=False)
    print(f"model ready in {time.time()-t0:.1f}s", flush=True)
    backend.close()

    results = {}
    results["V1"] = run(backend, "V1 现状写法（引用她的原话）",
                        base_prompt(f"团团：{HER_LINE}\n老大：{USER_LINE}"))
    results["V2"] = run(backend, "V2 只引用老大说的话",
                        base_prompt(f"老大：{USER_LINE}"))
    results["V3"] = run(backend, "V3 不引用原话，只有一句叙述",
                        base_prompt("") + "\n老大刚才说了几句话，你们正聊着。")
    results["V4"] = run(backend, "V4 完全不给历史", base_prompt(""))
    results["V5"] = run(backend, "V5 现状写法 + 明确别复读",
                        base_prompt(f"团团：{HER_LINE}\n老大：{USER_LINE}")
                        + "\n上面是之前聊过的内容，不要重复那些句子，说点新的。")

    print("=" * 60, flush=True)
    for k, (text, parrot) in results.items():
        print(f"{k}: parrot={parrot} | {text!r}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
