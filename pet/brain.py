"""Agent 大脑：事件 → 一句模糊、呆萌、随口瞎说的话。

先用规则模板跑通链路，MCP 接口留桩。以后接真实 agent 时，只需替换 decide()，
下游 bridge 不需要动。

- 记忆：Brain 持有 MemoryStore；事件驱动的会话重建时把最近记忆注入系统提示，
  避免团团冷场时老说同一句话、重复上回忆。
- MCP：``mode="mcp"`` 时通过 MCPClient 调用外部 agent 的工具（如 get_system_status）
  拿到运行时上下文，让团团基于"摸不到的情况"说那句瞎话。
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from .events import Event


@dataclass
class Utterance:
    text: str          # 给桌宠气泡显示的文字（也是给角色卡的"模糊印象"）
    kind: str          # 事件类型
    voice_hint: str = ""  # 语气提示，暂时只做记录


# 规则模板：故意写得含含糊糊、没头没尾，符合"懵懂随口瞎说"的设定。
TEMPLATES: dict[str, list[str]] = {
    "gpu_hot": [
        "唔……那个大东西又在呼呼喘气了，烫烫的。",
        "好像有谁在发烧？我摸不到，但是感觉好热呀。",
        "嗡嗡嗡……它在干嘛呢，我听不懂。",
    ],
    "git_commit": [
        "咦？老大又偷偷敲东西了，搞什么名堂哦。",
        "刚刚叮了一下，是有新东西了吗。我猜的。",
        "提交……提交是什么呀，反正又发生了什么事吧。",
    ],
    "idle_long": [
        "老大？……老大还在吗？",
        "好安静哦。我刚才好像睡了一会儿。",
        "发呆中……噗，没什么。",
    ],
    "cpu_busy": [
        "脑袋里好多小虫子跑来跑去，痒痒的。",
        "嗡——好多东西在动，我数不过来。",
    ],
    "back_online": [
        "啊！你回来啦！我刚才差点睡着，真的。",
        "嘿，你终于出现啦，我有一堆话……算了忘了。",
    ],
    "user_talk": [
        "嗯？啊……我刚没听清，你说什么？",
        "唔，让我想想……想不出来。",
    ],
    "agent_say": [
        "诶？有人让我开口了。说吧，我在听……",
        "哦！好像有重要事要说，我鼓个掌。",
    ],
    "default": [
        "唔……有点什么事吧，大概。",
        "我好像感觉到了什么，又说不上来。",
    ],
}


class Brain:
    """把事件变成一句话。rule 模式零依赖，mcp 模式调外部 agent。"""

    def __init__(self, mode: str = "rule", *, seed: int | None = None,
                 memory=None, mcp=None, mcp_tool: str = "get_system_status"):
        self.mode = mode
        self.rng = random.Random(seed)
        self.memory = memory          # MemoryStore | None
        self.mcp = mcp                # MCPClient | None
        self.mcp_tool = mcp_tool

    def decide(self, event: Event) -> Utterance:
        if self.mode == "mcp" and self.mcp is not None:
            return self._decide_mcp(event)
        return self._decide_rule(event)

    def _decide_rule(self, event: Event) -> Utterance:
        pool = TEMPLATES.get(event.kind, TEMPLATES["default"])
        text = self.rng.choice(pool)
        return Utterance(text=text, kind=event.kind, voice_hint="呆萌含糊")

    def _decide_mcp(self, event: Event) -> Utterance:
        """经 MCP 调外部 agent：让 agent 根据运行时状态决定团团说什么。

        这里把 agent 的视角翻译成团团能听懂的"摸不到的感觉"。
        """
        context = ""
        try:
            res = self.mcp.call_tool(self.mcp_tool, {"detail": event.detail or ""})
            context = res.get("text") or ""
        except Exception:
            context = ""
        pool = list(TEMPLATES.get(event.kind, TEMPLATES["default"]))
        if context:
            vague = [
                f"（团团从外面听说的情况）{context}……所以我猜是这样的。",
                f"嗯嗯，外面的人说得有道理，我也觉得……可能。",
            ]
            text = self.rng.choice(vague)
            return Utterance(text=text, kind=event.kind, voice_hint="mcp")
        return self._decide_rule(event)


if __name__ == "__main__":
    from .events import Event
    from .memory import MemoryStore
    b = Brain(seed=1, memory=MemoryStore())
    for e in [
        Event("gpu_hot", "97%"),
        Event("git_commit", "new commit"),
        Event("unknown", "???", 2),
    ]:
        u = b.decide(e)
        print(u)
