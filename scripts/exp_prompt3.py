r"""人设写法实验 第三轮：定稿用的最终配置比选。

    .venv-cleanScriptspython.exe scriptsexp_prompt3.py

前两轮结论：
  - 长篇分条人设会被 base model 逐字念出来（复述角色卡）
  - 纯描述式人设开口就是人话
  - 追加祈使句规则（"话很少，说完就安静。"）会让输出退化
这一轮试「叙述式约束」和「记忆的两种写法」。
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pet.backend import TorchBackend
from pet.card import render_card

REL = "你是老大电脑里的小伙伴，和老大很熟，说话不用客气。"
SIT = "老大就在旁边，你们随意聊着。老大说话时认真听着，接一句就好。"

BASE = ("你是「团团」，住在老大的电脑里，是老大的小伙伴。你软乎乎、慢半拍、有点小淘气，"
        "但脑子清楚：老大说什么你听得懂，会顺着话头接下去。你说话轻、软、慢，"
        "常常刚想到什么就随口说一句，说完就安静下来等老大接话。")

NARR = ("你是「团团」，住在老大的电脑里，是老大的小伙伴。你软乎乎、慢半拍、有点小淘气，"
        "但脑子清楚：老大说什么你听得懂，会顺着话头接下去。"
        "你说话轻、软、慢，像还没完全睡醒，尾音带点鼻音。"
        "你话向来很短，一句两句就没了，话说完就自己待着，不追着人问。"
        "你记性一般，只记得眼前的事，老大刚说过的话你会记得，多的就忘了。")


def card(persona, other="老大", backchannel="low", extra=""):
    return render_card({
        "persona": persona,
        "name": "团团",
        "gender": "female",
        "backchannel": backchannel,
        "other_name": other,
        "relationship": REL,
        "situation": SIT,
    }) + extra


VARIANTS = {}

VARIANTS["K_narrative"] = card(NARR)

VARIANTS["L_narrative_mem_narrative"] = card(
    NARR, extra="\n老大今天一直在弄你。他早上说过一句「今天在调桌宠」，你心里记着这件事。")

VARIANTS["M_narrative_mem_block"] = card(
    NARR, extra="\n【你记得的事】\n- 老大在做一个叫 Haru 的桌宠\n"
                "【最近的对话】\n老大：今天在调桌宠\n团团：我知道呀\n"
                "（以上只是背景，不要念出来。）")

VARIANTS["N_other_dage"] = card(BASE, other="大哥")

VARIANTS["O_base_backchannel_low"] = card(BASE)

VARIANTS["P_narrative_sit_ask"] = card(
    NARR, extra="")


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
        except Exception as three:
            print("失败：" + str(three), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())