"""第四轮：最终方案验证（用真实语音当老大说话）。

前三轮结论：
  提示词里一旦出现她自己的原话（带引号或不带），她就会照抄；
  只给老大那句也一样会复读（V2）；加「别复读」也拦不住（V5）；
  干脆不给历史，她说得最自然（V4 / W3）。

这一轮用**真实语音**喂进去（assets/voice.wav 当老大在说话），
对比三种方案，看哪种既正常又能接话：
  X1 只给事实卡，不给对话历史      <- 打算采用的方案
  X2 现状：带引号引用她的原话       <- 对照组（坏）
  X3 只给事实卡 + 一句概括性叙述

判定：复读=True 表示照抄了注入的原句；退化=True 表示叠字刷屏。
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

JUNK = "诋毁你好嘿嘿嘿嘿你嗯哈哈哈哈哈哈"


def load_user_frames(n: int):
    """拿参考音当「老大在说话」的输入帧（循环播放）。"""
    import wave
    path = ROOT / "assets" / "voice.wav"
    with wave.open(str(path), "rb") as w:
        raw = w.readframes(w.getnframes())
        rate = w.getframerate()
    pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if rate != 24000:
        idx = (np.arange(len(pcm) * 24000 // rate) * rate // 24000).clip(0, len(pcm) - 1)
        pcm = pcm[idx]
    frames = [pcm[i * 3200:(i + 1) * 3200] for i in range(len(pcm) // 3200)]
    return frames[:n]


def run(backend, name, prompt, user_frames, frames=160):
    t0 = time.time()
    backend.open(prompt, speak_first=False)
    f = backend.start()
    texts: list[str] = []
    rmss: list[float] = []
    i = 0
    while True:
        if f.text:
            texts.append(f.text)
        a = f.audio
        r = float(np.sqrt(np.mean(np.square(a.astype(np.float32))))) if (a is not None and len(a)) else 0.0
        rmss.append(r)
        if len(rmss) >= frames or f.done:
            break
        uf = user_frames[i % len(user_frames)] if user_frames else np.zeros(3200, dtype=np.float32)
        i += 1
        f = backend.step(uf)
    spoken = "".join(texts)
    parrot = any(k in spoken for k in ("诋毁你好", "哈哈哈哈哈哈", "忙到什么时候"))
    voiced = sum(1 for r in rmss if r > 0.005)
    print("=== %s | %.1fs | 复读=%s | 有声帧=%d/%d" % (name, time.time() - t0, parrot, voiced, len(rmss)), flush=True)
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

    uf = load_user_frames(160)
    print("user frames: %d" % len(uf), flush=True)

    res = {}
    res["X1"] = run(backend, "X1 只给事实卡，不给历史",
                   build_system_prompt("user_talk", "老大就在旁边，随便聊点什么", persona="tuan",
                                      facts="- 老大叫老大", history="", other_name="老大"), uf)
    res["X2"] = run(backend, "X2 现状：引用她的原话",
                   build_system_prompt("user_talk", "老大就在旁边，随便聊点什么", persona="tuan",
                                      facts="- 老大叫老大",
                                      history="团团：老大你今天忙到什么时候呀", other_name="老大"), uf)
    res["X3"] = run(backend, "X3 事实卡 + 概括叙述",
                   build_system_prompt("user_talk", "老大就在旁边，随便聊点什么", persona="tuan",
                                      facts="- 老大叫老大", history="", other_name="老大")
                   + "\n你们刚才聊了几句，现在老大又开口了。", uf)
    res["X4"] = run(backend, "X4 事实卡 + 历史摘要（无原话）",
                   build_system_prompt("user_talk", "老大就在旁边，随便聊点什么", persona="tuan",
                                      facts="- 老大叫老大", history="", other_name="老大")
                   + "\n老大刚才在跟你说话。", uf)

    print("=" * 60, flush=True)
    for k, (text, parrot, voiced) in res.items():
        print("%s: parrot=%s voiced=%d | %r" % (k, parrot, voiced, text), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
