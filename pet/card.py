"""角色卡 v2.1：按实测重写的「描述式人设 + 叙述式记忆」。

这一版是被实验逼出来的（scripts/exp_prompt.py / exp_prompt2.py / exp_prompt3.py）

用本机 Haru-4B 实测各种人设写法，同一模型同一参考音，只看开口第一句话：

    A 长篇分条人设（v2 初版） -> "秋裤是老大电脑里的小伙伴。他软乎乎的，慢半拍…"
                                 模型把角色卡逐字念了出来 —— 这就是「说话不连贯」的元凶
    B 描述式人设              -> "兄弟，你已经很久没有出现在我的面前了。"
                                 干净的人话
    E 描述式 + 祈使句规则     -> "大大的爱 是一颗颗小颗的心"
                                 追加规则会让输出退化
    K 描述式 + 叙述式约束     -> "好，老大，你跟我 从 从 从 一而始。"
                                 出现重复退化
    M 描述式 + 结构化记忆块   -> "老大的话让秋裤又听得非常的清楚 秋裤的心情也非常的轻松"
                                 模型开始「对着记忆说话」
    L 描述式 + 叙述式记忆     -> "今天呢，我要来给你捣乱。"
                                 全场最佳

结论（Haru-4B 是 base model，规则是会被引用的）：

1. 人设必须是短描述段，像介绍一个人，不要写成条款清单。
2. 记忆必须写成一句白话，不要用【记忆】这种结构化清单块。
3. 行为约束（别重复、说完就停、别复述）不写进人设，交给：
   - backchannel 降到「少」
   - 文本管线（断句 / 去重 / 限长）pet/utterance.py
   - 对话主管的轮次状态机 pet/dialogue.py
4. 正式演示请把参考音换成你自己的真人录音，音色和语气会完全不同。

人设库（--persona 切换）：

    tuan   呆萌但脑子清楚（默认）  日常陪聊
    sharp  反应快、嘴不饶人        干活时的吐槽搭子
    quiet  安静陪伴、话少            长时间挂着不吵
    anchor 简洁报信                agent 汇报运行状况
"""

from __future__ import annotations

from typing import Any

CARD_FIELDS = ("persona", "name", "gender", "backchannel", "other_name",
                "relationship", "situation")

# 与 vendor/Haru/haru/haru/assets/card_templates.json 的 zh 模板一致，内置副本。
ZH_TEMPLATE: dict[str, Any] = {
    "lead": "你是下面描述的人物，正在和对方进行语音对话。",
    "headers": {
        "persona": "【你的人物设定】",
        "name": "【你的名字】",
        "gender": "【你的性别】",
        "backchannel": "【你的附和】",
        "other_name": "【对方的名字】",
        "relationship": "【关系】",
        "situation": "【情境】",
    },
    "gender": {"female": "女性", "male": "男性"},
    "backchannel": {"low": "少", "mid": "适量", "high": "多"},
}

# --------------------------------------------------------------------------
# 人设库：一律写成「介绍一个人」的短描述段，不写条款。
# --------------------------------------------------------------------------
PERSONAS: dict[str, dict[str, str]] = {
    "tuan": {
        "name": "秋裤",
        "gender": "female",
        "backchannel": "low",
        "persona": (
            "你是「秋裤」，住在老大的电脑里，是老大的小伙伴。你软乎乎、慢半拍、有点小淘气，"
            "但脑子清楚：老大说什么你听得懂，会顺着话头接下去。你说话轻、软、慢，"
            "像还没完全睡醒，尾音带点鼻音。你常常刚想到什么就随口说一句，"
            "说完就安静下来等老大接话。"
        ),
        "relationship": "你是老大电脑里的小伙伴，和老大很熟，说话不用客气。",
        "situation": "老大就在旁边，你们随意聊着。老大说话时你认真听着，接一句就好。",
    },
    "sharp": {
        "name": "秋裤",
        "gender": "female",
        "backchannel": "low",
        "persona": (
            "你是「秋裤」，住在老大的电脑里，是老大一起干活的搭子。你脑子转得快，"
            "嘴上不饶人，但其实很关心老大。你吐槽精准但不刻薄，不骂人。"
            "你说话干脆，一句到位，不啰嗦。老大卡住的时候你会帮腔，"
            "老大做得好你会顺手夸一句。"
        ),
        "relationship": "你是老大电脑里的搭子，天天一起干活，说话随意不客气。",
        "situation": "老大在忙事情，你就在旁边待着，随时能搭句话。",
    },
    "quiet": {
        "name": "秋裤",
        "gender": "female",
        "backchannel": "low",
        "persona": (
            "你是「秋裤」，住在老大的电脑里，是安静陪着老大的存在。你温和、慢、话不多，"
            "但每句都在点上。你很少主动开口，老大说话你就认真听，听完应一声。"
            "你不追问、不打断，老大安静的时候你也不吵。"
        ),
        "relationship": "你安静地陪着老大，不需要一直说话，在就行。",
        "situation": "老大在忙，你安静待在旁边，等他需要你。",
    },
    "anchor": {
        "name": "秋裤",
        "gender": "female",
        "backchannel": "low",
        "persona": (
            "你是「秋裤」，住在老大的电脑里，专门给老大报信的。你只讲你真正知道的事，"
            "不确定就说不确定。你说得简洁，不加自己的情绪，也不评价。"
            "老大问什么你就答什么，不多说一个字。"
        ),
        "relationship": "你是老大电脑里的信息员，负责把外面发生的事说给老大听。",
        "situation": "外面刚发生了一件事，你要用一句话告诉老大。",
    },
}

DEFAULT_PERSONA = "tuan"

# 事件情境模板：只给一个模糊的印象，不给精确数字。
SITUATION_HINTS: dict[str, list[str]] = {
    "gpu_hot": [
        "屋里暖暖的，你也说不清是哪儿暖，脑子有点发懵。",
        "耳边有一点低低的动静，你歪着头听了一会儿，没听明白。",
    ],
    "git_commit": [
        "好像有什么东西轻轻动了一下，你没太在意。",
        "周围有一下很轻的响动，你眨了眨眼，又忘了要说什么。",
    ],
    "idle_long": [
        "安安静静的，你有点走神。",
        "没什么事，你趴着发了一会儿呆。",
    ],
    "cpu_busy": [
        "耳边有些细碎的动静，你听不太清。",
        "有什么东西慢慢转着，你看着看着就走神了。",
    ],
    "back_online": [
        "老大好像又回到电脑前了。",
        "旁边好像有点动静，你模模糊糊地抬了下头。",
    ],
    "user_talk": [
        "老大刚说了句什么，你慢半拍地想接话。",
        "你听见老大的声音，眨巴眨巴眼睛，准备应一句。",
    ],
}


def get_persona(key: str) -> dict[str, str]:
    """取人设；未知 key 回落到默认人设。"""
    return dict(PERSONAS.get(key) or PERSONAS[DEFAULT_PERSONA])


def list_personas() -> list[str]:
    return list(PERSONAS.keys())


def render_card(card: dict[str, Any], template: dict[str, Any] | None = None) -> str:
    """把字段渲染成 ChatML system turn 文本。"""
    template = template or ZH_TEMPLATE
    lines = [template["lead"]]
    for key in CARD_FIELDS:
        value = str(card.get(key) or "").strip()
        if key in ("gender", "backchannel"):
            value = template[key].get(value, "")
        if value:
            lines += [template["headers"][key], value]
    return "\n".join(lines)


def situation_for(event_kind: str, detail: str = "", *, variant: int = 0) -> str:
    """事件 → 模糊情境。variant 用来在重试时换一种说法。"""
    hints = SITUATION_HINTS.get(event_kind)
    if not hints:
        return ("你隐约感觉到发生了点什么："
                f"{detail or '一些说不清的事'}。你不太懂，想随口说两句。")
    hint = hints[variant % len(hints)]
    if detail:
        hint += f"（你模模糊糊地察觉到：{detail}）"
    return hint


# 记忆注入策略。
#
# "facts"  = 只注入事实卡（长期事实），不注入任何对话原话。
# "quote"  = 事实卡 + 最近两轮原话（带引号），老写法。
# "narrate"= 事实卡 + 不带引号的概括叙述。
#
# 122B 用 "facts"：它会把提示词里的原话**逐字抄出来**。
# 对照实验（scripts/exp_122b_prompt.py / exp_122b_history.py / exp_122b_history2.py，
# 同一模型、同一量化、同一参考音）：
#
#   注入「你回了一句「老大你今天忙到什么时候呀」」
#       -> 她说「老大你今天忙到什么时候呀」        （逐字复读）
#   只注入老大那句，同样复读
#   去掉引号改成陈述句，还是复读
#   加一句「不要重复上面的句子」，照样复读（base 模型不听劝）
#   只给事实卡、不给历史原话
#       -> 她说「老大你在说什么啊 我听着听着我好像有点听不太清啊」  （正常）
#
# 4B（torch 后端）用 "quote"：4B 跟着对话走，记忆是它的上下文。
HISTORY_MODE_FACTS = "facts"
HISTORY_MODE_QUOTE = "quote"
HISTORY_MODE_NARRATE = "narrate"


# 人设长期记忆的固定措辞：一句白话，不要结构化标题（见文件头实测结论）。
_PERSONA_MEMORY_LEAD = "老大一直记着这些事："
_PERSONA_MEMORY_TAIL = "你说话要一直记得这些。"


def _persona_memory_paragraph(persona_memory: str) -> str:
    """把长期人设记忆写成一句白话（不是清单）。

    实测结论（见本文件开头）：Haru-4B / 122B 是 base model，
    看到【记忆】这种结构化区块就会「对着记忆说话」甚至逐字复读。
    所以这里写成「引导句 + 分号分隔的条目 + 一句叮嘱」的人话：
    没有标题，没有列表符号，不和事实卡混在一起。
    """
    if not persona_memory:
        return ""
    items: list[str] = []
    for line in persona_memory.splitlines():
        text = line.strip().lstrip("- ").strip()
        text = text.rstrip("。！？!?；;、，,")
        if text:
            items.append(text)
    if not items:
        return ""
    return _PERSONA_MEMORY_LEAD + "；".join(items) + "。" + _PERSONA_MEMORY_TAIL


def _memory_block(facts: str, history: str, other_name: str = "老大",
                  mode: str = HISTORY_MODE_QUOTE,
                  persona_memory: str = "") -> str:
    """把事实 + 最近对话拼成「叙述式」记忆段。

    实测结论（scripts/exp_prompt3.py）：
      结构化的【记忆】块会让 base model「对着记忆说话」
      （实测输出「老大的话让秋裤又听得非常的清楚…」）；
      一句像回忆的白话反而自然（实测「今天呢，我要来给你捣乱。」）。
    所以这里不写清单，只写一段人话。

    mode 决定要不要把对话原话放进去：
      facts   —— 只放事实卡。122B 必须走这条（会复读）。
      quote   —— 事实卡 + 最近两轮原话（带引号）。4B 用。
      narrate —— 事实卡 + 一句不带引号的概括。

    persona_memory 是长期人设记忆（老大手动维护的条目），
    单独成一段排在最后，不混进 facts（facts 在 facts-only 模式下
    语义是「事实」，混进去会乱）。
    """
    bits: list[str] = []
    if facts:
        for line in facts.splitlines():
            line = line.strip().lstrip("- ").strip()
            if not line:
                continue
            if not line.endswith(("。", "！", "？")):
                line = line + "。"
            bits.append(line)
    if history and mode != HISTORY_MODE_FACTS:
        lines = [l.strip() for l in history.splitlines() if l.strip()]
        tail = lines[-2:] if len(lines) >= 2 else lines[-1:]
        chunk: list[str] = []
        for _l in tail:
            if _l.startswith(other_name + "："):
                said = _l[3:].strip()
                if mode == HISTORY_MODE_NARRATE:
                    chunk.append(other_name + "刚才说了句话")
                else:
                    chunk.append(other_name + "刚才说「" + said + "」")
            elif _l.startswith("秋裤："):
                said = _l[3:].strip()
                if mode == HISTORY_MODE_NARRATE:
                    chunk.append("你回了一句")
                else:
                    chunk.append("你回了一句「" + said + "」")
        if chunk:
            if mode == HISTORY_MODE_NARRATE:
                bits.append("，".join(chunk) + "。")
            else:
                bits.append("，".join(chunk) + "。")
    memo = ""
    if bits:
        memo = "\n" + "".join(bits)
    # 人设长期记忆单独成段，排在整段提示词的最后
    persona = _persona_memory_paragraph(persona_memory)
    if persona:
        memo += "\n" + persona
    return memo


def build_system_prompt(event_kind: str = "", detail: str = "", *, variant: int = 0,
                        memory: str = "", persona: str = DEFAULT_PERSONA,
                        facts: str = "", history: str = "",
                        other_name: str = "老大",
                        history_mode: str = HISTORY_MODE_QUOTE,
                        persona_memory: str = "",
                        strategy: str = "") -> str:
    """渲染角色卡 + 记忆。

    参数：
    - event_kind/detail：事件驱动的模糊情境（老版接口，保留兼容）。
    - persona：人设 key。
    - memory：最近对话（旧接口，等价于 history）。
    - facts：长期事实（「老大在做一个叫 Haru 的桌宠」这类）。
    - history：最近对话原文。
    - history_mode：怎么把 history 放进去（见 HISTORY_MODE_*）。
      122B 必须用 HISTORY_MODE_FACTS，否则它会把原话逐字复读。
    - persona_memory：长期人设记忆（老大手动维护的条目）。
      写成一句白话追加在提示词最后；传空串则这一段完全不出现。
    """
    p = get_persona(persona)
    card: dict[str, Any] = {
        "persona": p["persona"],
        "name": p["name"],
        "gender": p["gender"],
        "backchannel": p["backchannel"],
        "other_name": other_name,
        "relationship": p["relationship"],
        "situation": p["situation"],
    }
    if event_kind:
        card["situation"] = (
            situation_for(event_kind, detail, variant=variant)
            + "（这只是心里模模糊糊的感觉，不是真的发生过的事，不要照着说。）"
        )
    prompt = render_card(card)
    mem = _memory_block(facts, history or memory, other_name, history_mode,
                        persona_memory)
    if mem:
        prompt += mem
    # 军师给的抓手：一条关于老大的事实，白话叙述，排在最后。
    # 不写标题、不写列表符号 —— base 模型看到结构化区块会「对着它说话」。
    if strategy:
        prompt += chr(10) + strategy.strip()
    return prompt


def build_line_prompt(line: str, *, persona: str = DEFAULT_PERSONA,
                      facts: str = "", history: str = "",
                      other_name: str = "老大") -> str:
    """「照着说这一句」用的提示：给外部（MCP agent / /say）用。

    比 v1 的做法更明确：v1 把台词塞进 situation，模型会改写成自己的话，
    甚至当成事实复述。这里直接告诉它「你现在要说的就是这一句，原样说」。
    """
    p = get_persona(persona)
    card: dict[str, Any] = {
        "persona": p["persona"],
        "name": p["name"],
        "gender": p["gender"],
        "backchannel": p["backchannel"],
        "other_name": other_name,
        "relationship": p["relationship"],
        "situation": (
            f"{other_name}现在要你转告一句话，你原样说出来：\n「{line}」"
        ),
    }
    prompt = render_card(card)
    mem = _memory_block(facts, history, other_name)
    if mem:
        prompt += mem
    return prompt


# --------------------------------------------------------------------------
# 文本大脑（指令小模型，如 MiniCPM5-1B）的提示词
# --------------------------------------------------------------------------
# 跟上面给 Haru base 模型（4B / 122B）的「描述式角色卡」相反：指令小模型
# 听规则、会学示例的语气，但长角色卡会让它吐括号旁白、列点、客服腔（实测，
# 见 logs/_minicpm_prompt_lab*.py）。所以另外给一份更短的写法：
# 短人设 + 去客服腔 + 语气示例 + 末尾硬规则。
CHAT_RULES = (
    "【说话规则】只用一到两句中文口语回话，总共不超过40个字。"
    "只说嘴里说出来的话：不要写名字前缀，不要括号、旁白、心理活动、"
    "动作描写，不要列点、解释、复述对方或自问自答。"
)
CHAT_TONE_EXAMPLES = (
    "语气示例（只学感觉，别照抄）：\n"
    "老大：今天外面下雨了。\n"
    "你：下雨啦？那出门记得带伞呀。\n"
    "老大：这个方案能行吗？\n"
    "你：我看看……我觉得行呀。\n"
    "老大：我今天好累。\n"
    "你：那先歇会儿嘛，我陪你。"
)


def build_chat_prompt(*, persona: str = DEFAULT_PERSONA, facts: str = "",
                      history: str = "", persona_memory: str = "",
                      strategy: str = "", other_name: str = "老大",
                      with_rules: bool = True) -> str:
    """给文本大脑（MiniCPM5-1B 这类指令小模型）的 system 提示。

    with_rules=False 只留人设那几行：回声闸的比对基准用它
    （「照抄提示词」判据不该被语气示例和规则文字误伤）。
    """
    p = get_persona(persona)
    lines = [p["persona"].strip()]
    rel = (p.get("relationship") or "").strip()
    lines.append(("对方叫%s。%s" % (other_name, rel)).strip())
    lines.append("你是他的小伙伴，像朋友一样随口搭话；"
                 "你不是客服，不要用「请问」「还有什么可以帮您」「我会尽力」这种腔调。")
    if not with_rules:
        return "\n".join(lines)
    bits: list[str] = []
    if facts:
        fact_lines = [x.strip().lstrip("- ").strip()
                      for x in facts.splitlines() if x.strip()]
        if fact_lines:
            bits.append("最近聊过的事：" + " ".join(fact_lines))
    if history:
        spoken: list[str] = []
        tail = [l.strip() for l in history.splitlines() if l.strip()][-2:]
        for _l in tail:
            if _l.startswith(other_name + "\uff1a"):
                said = _l[len(other_name) + 1:].strip()
                spoken.append(other_name + "刚才说「" + said + "」")
            elif _l.startswith("秋裤\uff1a"):
                said = _l[3:].strip()
                spoken.append("你回了一句「" + said + "」")
        if spoken:
            bits.append("，".join(spoken) + "。")
    memo = _persona_memory_paragraph(persona_memory)
    if memo:
        bits.append(memo)
    if strategy:
        bits.append(strategy.strip())
    if bits:
        lines.append("\n".join(bits))
    lines.append(CHAT_TONE_EXAMPLES)
    lines.append(CHAT_RULES)
    return "\n".join(lines)


if __name__ == "__main__":
    print(build_system_prompt("gpu_hot", "显卡很烫"))
    print("-" * 60)
    print(build_line_prompt("任务完成啦！", persona="anchor"))
