"""把老大说的话「事实化」：改写成一句关于老大的陈述。

为什么需要这一步
--------------
122B 复读的根因（见 pet/card.py 的 HISTORY_MODE_* 注释）：提示词里只要出现
某一段**原话**，base 模型就会顺着抄。实验（scripts/exp_122b_history*.py）
证明连「只引用老大那句」它都会复读，所以现在只给它事实卡、不给原话。

复读没了，但**短期记忆也没了**：老大刚说的话，她转头就忘
（facts 模式只带长期事实卡，最近的对话完全不在提示词里）。

折中方案：把老大这一轮说的话**改写成一句第三人称的陈述**，
当成事实卡喂进去。

  老大说「我明天要去北京出差」
    -> 事实卡「老大明天要去北京出差」

三条硬规矩（都是为了不重蹈复读覆辙）：

1. **只改写老大说的话**，永远不把模型自己的输出写回提示词。
   这样「跑飞 -> 写进记忆 -> 复读 -> 再写进记忆」那个闭环从根上就断了
   （2026-12-07 事故当天 memory.jsonl 里 197 条全是胡话）。
2. **改写成陈述句，不带引号**。引用会诱发复读，陈述不会
   （实验里「只给事实卡」是唯一不复读的一组）。
3. **疑问句不事实化**。问句不是事实，硬记下来只会变成复读的素材。

纯规则实现，不依赖 LLM，零延迟。
"""

from __future__ import annotations

import re

# 疑问句识别：问号 + 句尾语气 + 疑问词
_QUESTION_WORDS = re.compile(
    r"什么|怎么|为什么|为啥|咋|哪儿|哪里|哪个|哪些|多少|几点|是不是|好不好|"
    r"行不行|能不能|可不可以|要不要|有没有|有没有|如何"
)
# 开头的语气词（老大说话爱带）
_FILLER_LEAD = re.compile(
    r"^(?:嗯+|啊+|哦+|呃+|唉+|哈+|喂|欸|那个|这个|就是|然后|不过|其实|反正|"
    r"对了|嗯嗯|啊啊|哦哦)[，,、s]*"
)
# 句尾的语气词和标点
_TAIL = re.compile(r"[啊呀呢哦嘛呗哈啦哟噢喔嗯~～!！。.，,、；;：:s]+$")
# 只取第一句
_SENT_SPLIT = re.compile(r"[。！？!?；;" + chr(10) + "]")


def is_question(text: str) -> bool:
    """这句话是不是在问东西（问句不事实化）。"""
    t = (text or "").strip()
    if not t:
        return True
    if any(ch in t for ch in "?？"):
        return True
    if t.endswith(("吗", "呢", "么")):
        return True
    return bool(_QUESTION_WORDS.search(t))


def factify(text: str, user: str = "老大") -> str:
    """把老大的一句话改写成事实卡。抽不出就返回空串。

    例：
        「我明天要去北京出差」-> 「老大明天要去北京出差」
        「今天我有点累」      -> 「老大今天有点累」
        「今天天气怎么样？」  -> 「」（问句，不是事实）
    """
    t = (text or "").strip()
    if not t or len(t) > 120:
        return ""
    # 只取第一句
    t = _SENT_SPLIT.split(t)[0].strip()
    t = _FILLER_LEAD.sub("", t)
    t = _TAIL.sub("", t).strip()
    if len(t) < 3:
        return ""
    if is_question(t):
        return ""
    # 冲着团团说的话不是关于老大的事实
    if "你" in t:
        return ""
    # 第一人称换成称呼：去掉「我」，把称呼放到句首
    t = t.replace("我们", "").replace("我", "")
    t = t.strip("，,、 ")
    if len(t) < 2:
        return ""
    if not t.startswith(user):
        t = user + t
    t = t[:20]
    if len(t) < 4:
        return ""
    return t


__all__ = ["factify", "is_question"]
