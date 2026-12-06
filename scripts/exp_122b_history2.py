"""第三轮：确认修复方案（改写法 + 清记忆）到底能不能让她说人话。

第二轮结论（scripts/exp_122b_history.py）：
  V1 引用她的原话            -> 复读=True   "老大你今天忙到什么时候呀"
  V2 只引用老大说的话        -> 复读=False  但变成 "老大老大你在吗老大怎么你你你说什么呀老大"
  V3 只加一句叙述            -> 复读=False  但一个字不说、0 有声帧（哑了）
  V4 完全不给历史            -> 复读=False  "老大你在说什么啊 我听着听着我好像有点听不太清啊"
  V5 引用 + 明确说别复读      -> 复读=True   （base 模型不听劝）

所以规则是：**提示词里不能出现带引号的原话**。这一轮测陈述句写法：
  W1 陈述句（两边）           不带引号、不带「你回了一句」
  W2 陈述句（只老大那边）
  W3 基线：完全不给历史
  W4 陈述句 + 事实卡
  W5 陈述句 + 事实卡，但保留角色卡的【情境】行
  W6 反例：把胡话用陈述句喂进去 -> 证明光改写法不够，记忆本身必须干净

判定：出现被注入的原句 = 复读；连续叠字（老大老大…）= 退化。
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
JUNK = "诋毁你好嘿嘿嘿嘿你嗯哈哈哈哈哈哈"


def card() -> str:
    return build_system_prompt("user_talk", "老大就在旁边，随便聊点什么",
                               persona="tuan", facts="", history="",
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
    parrot = any(k in spoken for k in ("忙到什么时候", "调桌宠的语音", "诋毁你好", "哈哈哈哈哈哈"))
    voiced = sum(1 for r in rmss if r > 0.005)
    print("=== %s | %.1fs | 复读=%s | 有声帧=%d" % (name, time.time() - t0, parrot, voiced), flush=True)
    print("    她说: %r" % spoken, flush=True)
    return spoken, parrot, voiced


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
    print("model ready in %.1fs" % (time.time() - t0), flush=True)
    backend.close()

    c = card()
    res = {}
    res["W1"] = run(backend, "W1 陈述句（两边）",
                   c + "\n老大刚才说他在调桌宠的语音。你刚才问老大今天忙到什么时候。")
    res["W2"] = run(backend, "W2 陈述句（只老大那边）",
                   c + "\n老大刚才说他在调桌宠的语音。")
    res["W3"] = run(backend, "W3 基线：不给历史", c)
    res["W4"] = run(backend, "W4 陈述句 + 事实卡",
                   build_system_prompt("user_talk", "老大就在旁边，随便聊点什么", persona="tuan",
                                      facts="- 老大叫老大", history="", other_name="老大")
                   + "\n老大刚才说他在调桌宠的语音。你刚才问老大今天忙到什么时候。")
    res["W5"] = run(backend, "W5 陈述句 + 事实卡 + 保留情境",
                   build_system_prompt("", "", persona="tuan", facts="- 老大叫老大",
                                      history="", other_name="老大")
                   + "\n老大刚才说他在调桌宠的语音。你刚才问老大今天忙到什么时候。")
    res["W6"] = run(backend, "W6 反例：胡话用陈述句喂进去",
                   c + "\n你刚才跟老大说了" + JUNK + "。老大刚才说他在调桌宠的语音。")

    print("=" * 60, flush=True)
    for k, (text, parrot, voiced) in res.items():
        print("%s: parrot=%s voiced=%d | %r" % (k, parrot, voiced, text), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
