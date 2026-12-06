"""角色卡写法对照实验（一次加载模型，跑多个版本）。

要解决的问题
------------
实机探针（scripts/probe_tokens.py）发现：用户说完一句、安静下来之后，Haru-4B
会把角色卡**逐字背出来**：

    团团， 团团， 老大的小伙伴。 团软乎乎的，慢半拍， 小淘气。
    脑袋很清醒，听得懂。 总是轻软的， 音。

这些全是人设段里的原话（base model 复读 system prompt）。用户听到的就是
「这桌宠在背设定」——也就是最早反馈里的「说话太絮叨 / 不连贯」。

对照实验
--------
一次加载模型，每版卡片开一个新会话，喂 3 秒用户语音再安静 22 秒，
把模型说的话全打出来对比。

跑法：
    .venv-clean\Scripts\python.exe scripts/exp_card.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from pet.card import ZH_TEMPLATE, render_card  # noqa: E402

PERSONA_SHORT = ("你住在老大的电脑里，是老大的小伙伴。你有点迷糊，说话轻轻的，"
                 "慢半拍。")
SIT_SHORT = "老大就在旁边。你们随意聊着，老大说什么你认真听，接一句就好。"
SIT_TALK = "老大刚说了句话，你随口应一句。"

VARIANTS = {
    "V0 现状": {
        "persona": ("你是「团团」，住在老大的电脑里，是老大的小伙伴。你软乎乎、慢半拍、有点小淘气，"
                    "但脑子清楚：老大说什么你听得懂，会顺着话头接下去。你说话轻、软、慢，"
                    "像还没完全睡醒，尾音带点鼻音。你常常刚想到什么就随口说一句，"
                    "说完就安静下来等老大接话。"),
        "situation": "老大就在旁边，你们随意聊着。老大说话时你认真听着，接一句就好。",
        "relationship": "你是老大电脑里的小伙伴，和老大很熟，说话不用客气。",
    },
    "V1 短人设": {
        "persona": PERSONA_SHORT,
        "situation": SIT_SHORT,
        "relationship": "你是老大电脑里的小伙伴，和老大很熟，说话不用客气。",
    },
    "V2 短人设+短情境": {
        "persona": PERSONA_SHORT,
        "situation": SIT_TALK,
        "relationship": "老大电脑里的小伙伴。",
    },
    "V3 第一人称": {
        "persona": ("我是老大的小伙伴，住在老大的电脑里。我说话轻轻的，慢半拍，"
                    "刚想到什么就随口说一句。"),
        "situation": SIT_TALK,
        "relationship": "老大电脑里的小伙伴。",
    },
}


def main() -> int:
    from haru import HaruModel, DuplexConfig, DuplexSession
    from haru.audio import load_audio, prepare_reference

    model_dir = ROOT / "models" / "Haru-4B"
    ref_path = ROOT / "assets" / "voice.wav"
    if not model_dir.exists():
        print("没有 models/Haru-4B，跳过")
        return 0

    print("加载模型…", flush=True)
    t0 = time.time()
    model = HaruModel.from_pretrained(str(model_dir), device="cuda")
    print(f"模型就绪 {time.time() - t0:.1f}s", flush=True)

    ref = None
    if ref_path.exists():
        ref = prepare_reference(load_audio(str(ref_path)), sample_rate=24000)

    user = np.zeros(3200, dtype=np.float32)
    if ref_path.exists():
        a = load_audio(str(ref_path), sample_rate=24000)
        user = np.asarray(a[:3200], dtype=np.float32)

    silence = np.zeros(3200, dtype=np.float32)

    only = __import__("os").environ.get("EXP_ONLY", "").strip()
    for name, over in VARIANTS.items():
        if only and only not in name:
            continue
        card = {
            "persona": over["persona"],
            "name": "团团",
            "gender": "female",
            "backchannel": "low",
            "other_name": "老大",
            "relationship": over["relationship"],
            "situation": over["situation"],
        }
        prompt = render_card(card, ZH_TEMPLATE)
        speak_first = __import__("os").environ.get("EXP_SPEAK_FIRST", "1") == "1"
        cfg = DuplexConfig(speak_first=speak_first, eop_bias=0.0, seed=42)
        sess = DuplexSession(model, system_prompt=prompt, reference=ref, config=cfg)
        frame = sess.start()
        text = frame.text or ""
        # 前 3 秒当用户在说话，之后安静到采样结束
        n = int(__import__("os").environ.get("EXP_FRAMES", "100"))
        for i in range(n):
            u = user if i < 23 else silence
            frame = sess.step(u)
            text += frame.text or ""
        print("", flush=True)
        print(f"---- {name} ----", flush=True)
        print(f"  说了：{text}", flush=True)
        print(f"  卡片：{prompt.replace(chr(10), ' / ')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
