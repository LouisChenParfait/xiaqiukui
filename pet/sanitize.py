"""记忆净化：胡话不许进记忆，也不许从记忆里被端出来复读。

为什么需要它（真机事故，2026-12-07）

122B 是 base 模型：把一段胡话用「你回了一句「…」」的形式灌回提示词，
它会**逐字复读**。对照实验（scripts/exp_122b_prompt.py / exp_122b_history.py /
exp_122b_history2.py，同一模型、同一量化、同一参考音）：

    A 简单提示词 + eop0.0 + 先开口   -> "嗨，兄弟，我是你的桌面宠物团团。 你的"   正常
    B 简单提示词 + eop0.8 + 先开口   -> "你猜我是什么？ 猜对了，我给你奖励。"     正常
    C 角色卡+记忆 + eop0.8          -> " 你嗯哈哈哈哈哈哈你好我是你电脑里的小团团…"  复读胡话
    D 角色卡+记忆 + eop0.0          -> 同上，还是复读                              复读胡话
    E 角色卡 无记忆 + eop0.8        -> "老大你在说什么啊 我听着听着我好像有点听不太清啊" 正常
    F 角色卡 无记忆 + eop0.0        -> 同上，正常

结论：**胡话的唯一来源是记忆块**，跟量化（IQ2_S/NVFP4 都一样）、
跟 eop_bias、跟 speak_first 都无关。

闭环是这样的：
    模型跑飞 -> 输出「诋毁你好」「嘿嘿嘿嘿」-> pet/dialogue.py 原样写进 memory.jsonl
    -> 下一轮被读回来当上下文（你回了一句「…」）-> base 模型照抄 -> 更长的胡话
    -> 再写进记忆 -> 越滚越坏（实测 197 条全是胡话）。

本模块负责堵两头：
  1. 写入端（worth_remembering）：跑飞的、复读的、全是语气词的，都不记。
  2. 读取端（is_gibberish）：已经写进去的胡话，也不许再被端出来当上下文。

判定依据（纯规则，可解释，不依赖语义模型）：
  A. 同字连排 >= 4 次（「哈哈哈哈哈哈」「嗯嗯嗯嗯嗯」）
  B. 连续 >= 12 个汉字不打任何标点
  C. 相邻叠字占比 >= 50%（至少 4 个字：「啊我我我」）
  D. 不同汉字种类 / 总字数 < 0.34（满屏同几个字），至少 8 个字才算
  E. 全是语气词/笑声（「嗯」「嗯呵呵」「嘿嘿嘿」）
  F. 和最近说过的话几乎一样（复读）

注意：**不用「太短」当判据**。老大说「我叫张三」「任务完成」都很正常，
按长度一刀切会误杀（自检就是这么抓到的）。
"""

from __future__ import annotations

import string
from difflib import SequenceMatcher

CJK_PUNCT = "，。！？；：、,.!?;:~～…—－-（）()「」『』《》〈〉【】"
PUNCT = set(CJK_PUNCT) | set(string.punctuation) | {"\u3000", "\t", "\r", "\n"}

# 全是这些字 = 没说话（语气词、笑声、叹词）
FILLER_CHARS = set("嗯啊哦唔呃呵嘿嘻哈唉哎呦噢唔嘛呗啦咯哼哼嘿嘻呵呵嗯啊哦")

RUN_LIMIT = 4          # 同字连排上限
MAX_UNPUNCTUATED = 12  # 无标点连串上限
MAX_STUTTER = 0.5      # 叠字占比上限
MIN_STUTTER_CHARS = 4  # 叠字判定至少要有这么多个字
MIN_DIVERSITY = 0.34   # 字种占比下限
MIN_DIVERSITY_CHARS = 8
LOOP_SIMILARITY = 0.8  # 和最近一句的相似度超过这个算复读


def _han(text: str) -> str:
    """去掉标点，只留汉字/字母/数字。"""
    return "".join(ch for ch in text if ch not in PUNCT)


def longest_repeat(text: str) -> int:
    """同一个字符最长连续出现次数。"""
    best = run = 0
    prev = ""
    for ch in text:
        run = run + 1 if ch == prev else 1
        prev = ch
        if run > best:
            best = run
    return best


def longest_wo_punct(text: str) -> int:
    """最长的「纯汉字、无标点」连续片段长度。

    只数汉字：英文字母和数字会把句子断开（"我在做一个叫 Haru 的桌宠项目"
    里 "Haru" 前后各是一段汉字，不能算成 17 字无标点的胡话）。
    """
    best = run = 0
    for ch in text:
        if "\u4e00" <= ch <= "\u9fff":
            run += 1
            if run > best:
                best = run
        else:
            run = 0
    return best


def stutter_ratio(text: str) -> float:
    """相邻重复字占比：「你你你」「诋诋」这种。"""
    han = _han(text)
    if len(han) < MIN_STUTTER_CHARS:
        return 0.0
    dup = sum(1 for i in range(len(han) - 1) if han[i] == han[i + 1])
    return dup / max(1, len(han) - 1)


def is_filler_only(text: str) -> bool:
    """整句都是语气词/笑声 = 没说��。"""
    han = _han(text)
    if not han:
        return False
    return all(ch in FILLER_CHARS for ch in han)


def is_gibberish(text: str) -> bool:
    """这段发言是不是跑飞了（只看这一句的结构）。"""
    text = (text or "").strip()
    if not text:
        return False
    han = _han(text)
    if not han:
        return False
    if longest_repeat(text) >= RUN_LIMIT:
        return True
    if longest_wo_punct(text) >= MAX_UNPUNCTUATED:
        return True
    if stutter_ratio(text) >= MAX_STUTTER:
        return True
    if len(han) >= MIN_DIVERSITY_CHARS and len(set(han)) / len(han) < MIN_DIVERSITY:
        return True
    if is_filler_only(text):
        return True
    return False


def is_loop(text: str, recent: list[str]) -> bool:
    """这句话是不是刚才说过的那句（复读）。"""
    text = (text or "").strip()
    if not text or not recent:
        return False
    for prev in recent:
        if not prev:
            continue
        if text == prev:
            return True
        if SequenceMatcher(None, text, prev).ratio() >= LOOP_SIMILARITY:
            return True
    return False


def worth_remembering(text: str, recent: list[str] | None = None) -> bool:
    """这句话要不要写进记忆。"""
    text = (text or "").strip()
    if not text:
        return False
    if is_gibberish(text):
        return False
    if is_loop(text, recent or []):
        return False
    return True


def explain(text: str) -> str:
    """给日志用：为什么这条不进记忆。"""
    han = _han(text or "")
    if not han:
        return ""
    reasons = []
    r = longest_repeat(text)
    if r >= RUN_LIMIT:
        reasons.append("同字连续%d次" % r)
    p = longest_wo_punct(text)
    if p >= MAX_UNPUNCTUATED:
        reasons.append("连续%d字无标点" % p)
    s = stutter_ratio(text)
    if s >= MAX_STUTTER:
        reasons.append("叠字占比%.0f%%" % (s * 100))
    k = len(set(han))
    if len(han) >= MIN_DIVERSITY_CHARS and k / len(han) < MIN_DIVERSITY:
        reasons.append("字种%d/%d" % (k, len(han)))
    if is_filler_only(text):
        reasons.append("全是语气词")
    return "，".join(reasons)


__all__ = ["is_gibberish", "is_filler_only", "is_loop", "worth_remembering", "explain"]

if __name__ == "__main__":
    samples = [
        ("老大你没事吧", True),
        ("哎，哎，老大，你没事吧？", True),
        ("今天天气不错呢", True),
        ("我在这儿陪着你呢，别累着自己。", True),
        ("我叫张三", True),
        ("你好呀", True),
        ("任务完成", True),
        ("我在做一个叫 Haru 的桌宠项目", True),
        ("嘿嘿嘿嘿", False),
        ("哦呵呵呵呵诋诋诋你诋你嘿嘿嘿嘿诋诋嗯嗯你诋嗯哈哈诋诋哈哈嗯哈哈哈哈哈哈", False),
        ("你诶你好你好啊诋毁你好你好诋毁你好嗯嗯诋毁你好诋毁诋毁啊", False),
        ("啊我我我", False),
        ("嗯呵呵", False),
        ("嗯", False),
    ]
    bad = 0
    for text, want in samples:
        got = worth_remembering(text)
        ok = "OK  " if got == want else "FAIL"
        if got != want:
            bad += 1
        print("%s worth=%s want=%s | %r | %s" % (ok, got, want, text, explain(text)))
    print("")
    loop = worth_remembering("今天天气不错呢", ["今天天气不错呢"])
    print("%s loop detection: %r" % ("OK  " if not loop else "FAIL", loop))
    if loop:
        bad += 1
    print("%d/%d passed" % (len(samples) - bad + 1, len(samples) + 1))
    raise SystemExit(1 if bad else 0)
