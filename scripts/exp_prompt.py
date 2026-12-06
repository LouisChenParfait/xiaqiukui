r"""人设/提示词对比实验：同一模型、同一参考音，看不同写法出来的第一句话像不像人话。

    .venv-cleanScriptspython.exe scriptsexp_prompt.py

背景：Haru-4B 是 base model。人设里写「你一次只说一件事」这种能被引用的短语，
模型会照着复述（实测输出「他只会说一件事」）。这个脚本量化对比几种写法。
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pet.backend import TorchBackend
from pet.card import PERSONAS, build_system_prompt, render_card


def _card(persona, situation=None, backchannel="low", name="团团"):
    return render_card({
        "persona": persona,
        "name": name,
        "gender": "female",
        "backchannel": backchannel,
        "other_name": "老大",
        "relationship": PERSONAS["tuan"]["relationship"],
        "situation": situation or PERSONAS["tuan"]["situation"],
    })


VARIANTS = {}

VARIANTS["A_v3_tuan"] = build_system_prompt(
    "user_talk", "老大就在旁边，随便聊点什么", persona="tuan")

VARIANTS["B_zh_style"] = _card(
    "你是「团团」，住在老大的电脑里，是老大的小伙伴。你软乎乎、慢半拍、有点小淘气，"
    "但脑子清楚：老大说什么你听得懂，会顺着话头接下去。你说话轻、软、慢，"
    "常常刚想到什么就随口说一句，说完就安静下来等老大接话。")

VARIANTS["C_noquotable"] = _card(
    "你是「团团」，住在老大的电脑里，是老大的小伙伴。\n"
    "性格：软乎乎、慢半拍、有点小淘气，但你脑子是清楚的——"
    "你能听懂老大在说什么，会顺着话头接下去。\n"
    "说话方式：简短、干脆，说完就停。对方没接话就安静等着，不自问自答。"
    "先回应对方说的，再补一句你自己的联想。不跑题，不把同一件事翻来覆去讲。"
    "不知道就说不知道。不要解释自己是谁，不要说教，不要总结，不要复述对方的话。"
    "不用「嗯嗯」「对对对」「那个那个」开头。只说中文。")

VARIANTS["D_official"] = render_card({
    "persona": "22岁，大四学生。爱好是跑步。说话语气沉稳。"
                "平时随和好相处，跟朋友在一起也爱开玩笑。说话节奏偏快，"
                "听到感兴趣的地方，会在对方说到一半时就忍不住提问。"
                "求知欲强，思路清晰，反应很快。",
    "name": "Haru",
    "backchannel": "mid",
    "relationship": "Haru和对方是第一次见面。",
    "situation": "两个人初次见面，随意地聊天。没有固定的话题和流程，"
                 "不过会先做个自我介绍再开始。之后互相提问、接话、偶尔吐槽几句。",
})


def run(backend, name, prompt, frames=40):
    print("=" * 60, flush=True)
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
    print("原始文本流：" + repr("".join(texts)), flush=True)
    print("耗时 %.1fs" % (time.time() - t0), flush=True)
    return texts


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