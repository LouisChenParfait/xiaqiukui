r"""人设写法实验 第二轮：在「描述式人设」基础上加不加约束、记忆块会不会引起复述。

    .venv-cleanScriptspython.exe scriptsexp_prompt2.py

第一轮结论：长篇分条的人设会被 Haru-4B 当成台词念出来（实测逐字复述角色卡）。
这一轮确认描述式写法 + 约束 + 记忆块的最佳组合。
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pet.backend import TorchBackend
from pet.card import PERSONAS, render_card, _memory_block

REL = "你是老大电脑里的小伙伴，和老大很熟，说话不用客气。"
SIT = "老大就在旁边，你们随意聊着。老大说话时认真听着，接一句就好。"


def card(persona, situation=SIT, backchannel="low", extra=""):
    text = render_card({
        "persona": persona,
        "name": "秋裤",
        "gender": "female",
        "backchannel": backchannel,
        "other_name": "老大",
        "relationship": REL,
        "situation": situation,
    })
    return text + extra


B = ("你是「秋裤」，住在老大的电脑里，是老大的小伙伴。你软乎乎、慢半拍、有点小淘气，"
     "但脑子清楚：老大说什么你听得懂，会顺着话头接下去。你说话轻、软、慢，"
     "常常刚想到什么就随口说一句，说完就安静下来等老大接话。")

VARIANTS = {}

VARIANTS["E_B_plus_short_rule"] = card(
    B + "话很少，说完就安静。")

VARIANTS["F_B_pure"] = card(B)

VARIANTS["G_B_plus_memory"] = card(
    B, extra="\n" + _memory_block(
        "- 老大在做一个叫 Haru 的桌宠",
        "老大：今天在调桌宠\n秋裤：我知道呀"))

VARIANTS["H_B_first_person"] = card(
    "你是「秋裤」，住在老大的电脑里，是老大的小伙伴。\n"
    "你软乎乎、慢半拍、有点小淘气，但脑子清楚：老大说什么你听得懂，"
    "会顺着话头接下去。\n"
    "你说话轻、软、慢，常常刚想到什么就随口说一句，说完就安静下来等老大接话。")

VARIANTS["I_B_situation_short"] = card(
    B, situation="老大刚回来，你们随意聊着。")

VARIANTS["J_B_backchannel_mid"] = card(B, backchannel="mid")


def run(backend, name, prompt, frames=45):
    print("=" * 58, flush=True)
    print("变体 " + name, flush=True)
    t0 = time.time()
    backend.open(prompt, speak_first=True)
    f = backend.start()
    import numpy as np
    silence = np.zeros(3200, dtype=np.float32)
    texts = []
    if f.text:
        texts.append(f.text)
    for i in range(frames):
        f = backend.step(silence)
        if f.text:
            texts.append(f.text)
    print("文本流：" + repr("".join(texts)), flush=True)
    print("耗时 %.1fs" % (time.time() - t0), flush=True)


def main() -> int:
    model = ROOT / "models" / "Haru-4B"
    ref = ROOT / "assets" / "voice.wav"
    backend = TorchBackend(model_repo=str(model), device="cuda",
                           reference_path=str(ref) if ref.exists() else None,
                           seed=42)
    for name, prompt in VARIANTS.items():
        try:
            run(backend, name, prompt)
        except Exception as exc:
            print("失败：" + str(exc), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())