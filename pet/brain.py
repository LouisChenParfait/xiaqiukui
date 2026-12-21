"""Agent 大脑：事件 → 一句模糊、呆萌、随口瞎说的话。

先用规则模板跑通链路，MCP 接口留桩。以后接真实 agent 时，只需替换 decide()，
下游 bridge 不需要动。

- 记忆：Brain 持有 MemoryStore；事件驱动的会话重建时把最近记忆注入系统提示，
  避免秋裤冷场时老说同一句话、重复上回忆。
- MCP：``mode="mcp"`` 时通过 MCPClient 调用外部 agent 的工具（如 get_system_status）
  拿到运行时上下文，让秋裤基于"摸不到的情况"说那句瞎话。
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


# 标点集合（算有效字数时要去掉）。和 pet/sanitize.py 的 CJK_PUNCT 保持一致。
_PUNCT_SET = set("，。！？；：、,.!?;:~～…—－-（）()「」『』《》〈〉【】"
                 + "\"'.,;:!?-_")


def _line_is_sane(line: str) -> bool:
    """送进「照说这一句」通道前的最后一道关。

    为什么要这道关：外部 agent / 本地模型给的台词是不可信输入。
    照说路径会新开会话重开音频头（pet/dialogue.py 的 say()），
    而 2026-12-07 的事故正是这条路径出的问题（39 帧纯文字零音频）。
    台词本身再是胡话或复读，等于雪上加霜。

    规则（复用 pet/sanitize.py 的现成判据，不另造一套）：
- 太短/太长：一句话至少 2 个字，至多 60 个字。
- 同字连排 >= 4（「哈哈哈哈哈哈」）：这是纯噪音，必须拦。
- 句内复读：sanitize.repeated_fragment。
- 纯语气词：sanitize.is_filler_only（"嗯""唔"没有信息量）。

    **刻意不拦的**：sanitize.is_gibberish 的「叠字」和「无标点长串」两条。
    它们是**记忆**的判据（防胡话进记忆被复读），不是**台词**的判据。
    实测「嗡嗡嗡……它在干嘛呢，我听不懂。」这种正常呆萌台词会被叠字判据拦掉，
    拿记忆的尺子量台词会误杀。台词只要不是同字连排和句内复读就放行。

    拦下来就退回模板池，秋裤伙不会说出难听的话。
    """
    if not line:
        return False
    s = line.strip()
    # 长度按**有效字数**算（去掉标点和空白），不是原始字符数。
    # 否则「嗯。」算 2 个字符能过下限，但它是纯语气词没有信息量；
    # 「哦，没关系。」算 5 个字符里只有 3 个字，又显得太长。
    payload = "".join(ch for ch in s if not ch.isspace() and ch not in _PUNCT_SET)
    if len(payload) < 2 or len(payload) > 40:
        return False
    try:
        from .sanitize import is_filler_only, longest_repeat, repeated_fragment
    except Exception:
        return True          # 净化模块不可用时不要拦死这条路
    try:
        # 只拦明确的噪音形态，不套用记忆那一整套判据（见上面注释）
        if longest_repeat(s) >= 4:
            return False
        if is_filler_only(s):
            return False
        if repeated_fragment(s):
            return False
    except Exception:
        return True
    return True


def _extract_line(text: str) -> str:
    """从 MCP 返回内容里取出「一句能念的中文短句」。

    本地模型 server 返回的是 JSON 字符串：{"ok": true, "text": "哈哈，没事。"}
    外部 agent 返回的多半是纯文本。两种都要能吃下，
    还要挡掉错误串（{"ok": false, "error": ...}）和超长内容。
    """
    if not text:
        return ""
    s = text.strip()
    # 先试 JSON
    if s.startswith("{"):
        try:
            import json
            obj = json.loads(s)
            if isinstance(obj, dict):
                if obj.get("ok") is False:
                    return ""
                s = str(obj.get("text") or obj.get("content") or "").strip()
        except Exception:
            s = text.strip()
    # 太长或像错误信息就不要了
    if not s or len(s) > 120:
        return ""
    if s.startswith("{"):
        return ""
    # 多行只取第一行非空
    for line in s.splitlines():
        line = line.strip()
        if line:
            s = line
            break
    return s.strip()


class Brain:
    """把事件变成一句话。rule 模式零依赖，mcp 模式调外部 agent。"""

    def __init__(self, mode: str = "rule", *, seed: int | None = None,
                 memory=None, mcp=None, mcp_tool: str = "get_system_status",
                 mcp_direct: bool = False):
        self.mode = mode
        self.rng = random.Random(seed)
        self.memory = memory          # MemoryStore | None
        self.mcp = mcp                # MCPClient | None
        self.mcp_tool = mcp_tool
        # True = 直接把 MCP server 给的话当台词（本地模型模式）
        # False = 只拿它当"外部消息"，再从 TEMPLATES 里挑一句（外部 agent 模式）
        self.mcp_direct = bool(mcp_direct)

    def decide(self, event: Event) -> Utterance:
        if self.mode == "mcp" and self.mcp is not None:
            return self._decide_mcp(event)
        return self._decide_rule(event)

    def _decide_rule(self, event: Event) -> Utterance:
        pool = TEMPLATES.get(event.kind, TEMPLATES["default"])
        text = self.rng.choice(pool)
        return Utterance(text=text, kind=event.kind, voice_hint="呆萌含糊")

    def _decide_mcp(self, event: Event) -> Utterance:
        """经 MCP 调外部 agent：让 agent 根据运行时状态决定秋裤说什么。

        这里把 agent 的视角翻译成秋裤能听懂的"摸不到的感觉"。

        两种取词方式（self.mcp_direct）：
- False（默认，历史行为）：只把 agent 的回答当成"外部听说的消息"，
  再从 TEMPLATES 里挑一句裹上去。适合接 Claude Code 这类会反问、会要工具的 agent。
- True（本地模型）：直接用 agent 给的那句话当台词。适合本地小模型
  （MiniCPM5-1B 之类）——它吐出来的本来就是完整中文短句，
  再套模板就成了"（秋裤从外面听说的情况）…所以我猜是这样的"这种废话。
        """
        context = ""
        try:
            res = self.mcp.call_tool(self.mcp_tool, {"detail": event.detail or ""})
            context = res.get("text") or ""
        except Exception:
            context = ""
        # server 报错时返回的是 {"ok": false, "error": ...} 这种 JSON。
        # 它不是「外部听说的消息」，不能塞进台词里——不然秋裤伙会念出
        # 「（秋裤从外面听说的情况）{"ok": false...}……所以我猜是这样的。」
        if context.startswith("{"):
            try:
                import json
                _obj = json.loads(context)
                if isinstance(_obj, dict) and _obj.get("ok") is False:
                    context = ""
                elif isinstance(_obj, dict) and _obj.get("text"):
                    context = str(_obj.get("text") or "")
            except Exception:
                context = ""
        # 本地模型模式：它给的就是完整台词，原样用，不再套模板。
        # 只在内容像一句话时用（防止 server 返回 JSON 错误串）。
        if self.mcp_direct and context:
            line = _extract_line(context)
            if line:
                # 送进「照说这一句」通道前先过一遍净化：
                # 台词是外部模型生成的，照说路径的音频头最容易崩，
                # 喂进去的要是胡话/复读，等于拿音频头去冒险。
                # 净化不通过就退回模板池（下面统一处理）。
                if not _line_is_sane(line):
                    context = ""
                else:
                    return Utterance(text=line, kind=event.kind, voice_hint="local")
        pool = list(TEMPLATES.get(event.kind, TEMPLATES["default"]))
        if context:
            vague = [
                f"（秋裤从外面听说的情况）{context}……所以我猜是这样的。",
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
