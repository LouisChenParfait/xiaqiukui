# -*- coding: utf-8 -*-
"""军师端到端探针：真模型（MiniCPM5-1B）+ 真 MCP + 真提示词。

跑法：
    .venv-clean/Scripts/python.exe scripts/probe_strategy.py

它做三件事：
1. 起真的本地模型 server（走 MCP），把最近几轮对话丢进去；
2. 看军师给出什么「抓手」；
3. 把抓手拼进秋裤的系统提示词，打印提示词尾巴 —— 就是她「看到」的东西。
"""
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pet.card import build_system_prompt
from pet.localpaths import find_local_brain_model
from pet.mcp_protocol import MCPClient
from pet.strategy import Strategist

MODEL = find_local_brain_model()

# 一段像样的对话：老大在讲他正在做的项目，而且有点具体的事
TURNS = [
    {"speaker": "user", "text": "老大最近在调桌宠的后端，老是起不来"},
    {"speaker": "pet", "text": "唔……老大又捣鼓什么呀"},
    {"speaker": "user", "text": "一启动就崩，退出码 0xC0000005，看不出哪的问题"},
    {"speaker": "pet", "text": "崩了？那它是不是也慌啦"},
    {"speaker": "user", "text": "嗯，怀疑是 CUDA 那边撞车了"},
]


class Mem:
    def turns(self, n=None):
        return TURNS[-n:] if n else list(TURNS)

    def facts_block(self, *a, **k):
        return "老大在做一个叫 Haru 的桌宠，最近卡在后端起不来"


def main() -> int:
    cmd = [sys.executable, "-m", "pet.local_brain_server",
           "--model", MODEL, "--device", "auto"]
    print("[probe] 起本地模型 server:", MODEL, flush=True)
    client = MCPClient(cmd, cwd=str(ROOT), timeout=180.0)
    lines = []
    st = Strategist(client=client, memory=Mem(), cooldown=0.0,
                    rebuild_interval=0.0,
                    on_line=lambda s: lines.append(s))
    t0 = time.time()
    if not st.request():
        print("[probe] 请求没被受理", flush=True)
        return 1
    for _ in range(120):
        if st.latest:
            break
        time.sleep(0.5)
    print("[probe] 耗时 %.1f 秒" % (time.time() - t0), flush=True)
    if not st.latest:
        print("[probe] 没等到抓手（模型可能没起来）", flush=True)
        client.close()
        return 1
    print("[probe] 抓手：%s" % st.latest, flush=True)
    print("[probe] 统计：%s" % st.stats(), flush=True)
    prompt = build_system_prompt(
        "user_talk", "老大就在旁边，随便聊点什么",
        facts=Mem().facts_block(), history="", strategy=st.latest)
    print("[probe] 提示词尾巴（她看到的东西）：", flush=True)
    print(prompt[-320:], flush=True)
    client.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
