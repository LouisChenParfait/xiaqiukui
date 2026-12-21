"""文本管线：把 Haru 逐帧吐出的碎片拼成一句完整的话。

为什么需要它（v2 新增）

Haru 的文本流是「每帧一块」的碎片，常常是半个词。v1 的做法是每帧 emit(text)
直接推给前端，气泡里看到的就是：

    我刚 → 我刚才 → 我刚才想 → 我刚才想问你

这正是「说话不连贯、很絮叨」的观感来源之一——不是模型说得碎，是显示碎。
这里做四件事：

1. 累积：碎片拼成整段。
2. 断句：按中文标点切成完整句，逐句推气泡，而不是逐帧刷。
3. 去重：和最近几句高度相似就丢掉（模型爱复读）。
4. 限长：超过上限就截断（角色卡已压过长度，这里是兜底）。

用法：

    asm = UtteranceAssembler()
    for chunk in frame_texts:
        for s in asm.feed(chunk):      # 已经说完的一句
            show(s)
    tail = asm.finish()               # 收尾：可能还有没标点结尾的半句
"""

from __future__ import annotations

import re
import time
from collections import deque
from dataclasses import dataclass, field
from difflib import SequenceMatcher

# 句末标点。分号也算——它常常是「其实我想说……」的那个停顿点。
SENTENCE_END = "。！？!?；;…～~"
# 句末标点后面可能跟着收尾引号/括号，要把它们并进同一句。
TRAILING = "”’\"'）】》」』"

# 开头的语气词：模型爱用它们起手，显得絮叨。开头的重复尤其难看。
LEADING_FILLERS = ("嗯嗯", "嗯、", "嗯，", "啊嗯", "那个那个", "这个这个", "呃", "唔")


def normalize(text: str) -> str:
    """压掉多余空白，保留标点。"""
    if not text:
        return ""
    text = text.replace("\r", " ").replace("\n", " ")
    return re.sub(r"\s+", " ", text).strip()


def split_sentences(text: str) -> list[str]:
    """按句末标点切句，标点跟着前一句走。

    例：「我刚想说你今天怎么样？没事吧……」 ->
        ["我刚想说你今天怎么样？", "没事吧……"]
    """
    out: list[str] = []
    buf = ""
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        buf += ch
        if ch in SENTENCE_END:
            j = i + 1
            # 连续同类标点并入同一句（中文省略号是「……」两个字符）
            while j < n and text[j] == ch:
                buf += text[j]
                j += 1
            # 收尾引号/括号也并进这一句
            while j < n and text[j] in TRAILING:
                buf += text[j]
                j += 1
            s = buf.strip()
            if s:
                out.append(s)
            buf = ""
            i = j
            continue
        i += 1
    tail = buf.strip()
    if tail:
        out.append(tail)
    return out


def similarity(a: str, b: str) -> float:
    """字符级相似度（0~1）。中文按字比，够用且无依赖。"""
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a, b).ratio()


def strip_leading_filler(text: str) -> str:
    """去掉开头的语气词，只去一次，别把话掏空。"""
    out = text
    for f in LEADING_FILLERS:
        if out.startswith(f):
            out = out[len(f):]
            break
    stripped = out.lstrip("，、。 ")
    return stripped or text


def _has_content(text: str) -> bool:
    """句子里有没有真正的字（模型偶尔单独吐一个标点）。"""
    for ch in text:
        if ch.isalnum() or ("\u4e00" <= ch <= "\u9fff"):
            return True
    return False


def trim_to_length(text: str, max_chars: int) -> str:
    """超长就截断到最近的句号；找不到句号就硬截并加省略号。"""
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    head = text[:max_chars]
    for sep in ("。", "！", "？", "；", "…"):
        idx = head.rfind(sep)
        if idx >= max_chars // 2:
            return head[: idx + 1]
    return head.rstrip("，、 ") + "…"


@dataclass
class Turn:
    """一轮话：模型从开口到收尾的所有文本。"""

    text: str = ""
    sentences: list[str] = field(default_factory=list)
    started_at: float = field(default_factory=time.time)
    ended_at: float | None = None
    interrupted: bool = False       # 被用户插话打断

    @property
    def done(self) -> bool:
        return self.ended_at is not None

    @property
    def duration(self) -> float:
        return (self.ended_at or time.time()) - self.started_at


class UtteranceAssembler:
    """把碎片文本拼成完整的话。

    对外只吐两种东西：
    - feed(chunk) -> 这次新增的完整句列表（已去重、已限长）
    - finish()   -> 收尾时剩下的半句（没有句末标点的尾巴）

    current 是当前累积的全量文本，给「正在说」的实时气泡用。
    """

    def __init__(self, *, max_chars: int = 140, max_sentences: int = 6,
                 dedupe_window: int = 8, dedupe_ratio: float = 0.82):
        self.max_chars = max_chars
        self.max_sentences = max_sentences
        self.dedupe_ratio = dedupe_ratio
        self._recent: deque[str] = deque(maxlen=dedupe_window)
        self._buf = ""
        self._raw = ""          # 本轮原话（气泡显示用），跟 _buf 分开
        self._turn = Turn()

    # ---------------------------------------------------------------- 状态
    @property
    def current(self) -> str:
        """当前这一轮她说的**原话全文**（实时气泡用）。

        v3.7：以前这里返回的是 _buf —— 而 _buf 每次断句就被清空，
        所以 current 其实只剩「最近一次断句之后的那一小段」。
        气泡于是被固定在「老大，请转。」这种碎片上，看着像冻住了
        （老大报的现象：气泡里的文字又被固定了）。
        现在 current 是本轮原话的累积：她说什么，气泡就跟到哪。
        """
        return self._turn.text

    @property
    def pending(self) -> str:
        """还没断句的那一段（自上次句末标点以来）。

        「照抄提示词」的判据要用它：判的是**这一小段**像不像在背卡片，
        不是整轮（整轮长的话更容易跟角色卡撞上 6 个字而误判成背卡片）。
        """
        return self._buf

    @property
    def turn(self) -> Turn:
        return self._turn

    def reset(self) -> None:
        """新一轮开始：清空累积，但去重历史保留（防复读要跨轮）。"""
        self._buf = ""
        self._raw = ""
        self._turn = Turn()

    # ---------------------------------------------------------------- 写入
    def feed(self, chunk: str) -> list[str]:
        """喂进来一块碎片文本，返回新增的完整句列表。"""
        chunk = normalize(chunk or "")
        if not chunk:
            return []
        self._buf += chunk
        self._raw += chunk
        # 气泡显示的是本轮原话（不能用 _buf：_buf 断句就被清空了）
        self._turn.text = self._raw[-self.max_chars:]

        out: list[str] = []
        parts = split_sentences(self._buf)
        # 最后一段若没有以句末标点收尾，说明还没说完，留在缓冲里
        if parts and parts[-1] and parts[-1][-1] in SENTENCE_END:
            self._buf = ""
            for s in parts:
                s = strip_leading_filler(s)
                s = trim_to_length(s, self.max_chars)
                # 纯标点（模型偶尔单独吐一个句号）不算一句话
                if not s or not _has_content(s):
                    continue
                if self._is_duplicate(s):
                    continue
                self._remember(s)
                self._turn.sentences.append(s)
                out.append(s)

        if len(self._turn.sentences) > self.max_sentences:
            # 超额：只留最后几句，早先的丢掉（防长篇大论）
            #
            # v3.7.1：**别再改 _turn.text / _buf / _raw**。
            # 以前这里把显示文本换成「最后 6 句拼起来」，于是气泡文本在一轮中途
            # 被**整段替换** —— 前端判定「不是上一片的延续」，打字机从头重打，
            # 气泡就跳一下（真实 196 轮回放实测：10 次）。
            # 显示文本的唯一来源是 _raw（只增不减）：一轮之内气泡文本永远是
            # 「在末尾追加」，前端一定认成延续，不会重开。
            self._turn.sentences = self._turn.sentences[-self.max_sentences:]
        return out

    def flush_partial(self) -> str:
        """把缓冲里还没断句的那一段交出来（清空缓冲，**不**结束这一轮）。

        TTS 嗓子层用：模型安静下来了（1 秒没动静），这一段大概就是个
        完整的短句了，可以先念出去 —— 不然要等到整轮结束
        （模型静音 3.3 秒）才开口，听感就是「她想了一会儿才说」。
        """
        tail = self._buf.strip()
        self._buf = ""
        if not tail:
            return ""
        tail = strip_leading_filler(tail)
        tail = trim_to_length(tail, self.max_chars)
        if tail and not self._is_duplicate(tail):
            self._remember(tail)
            self._turn.sentences.append(tail)
        return tail

    def finish(self) -> str:
        """收尾：把缓冲里剩下的半句也交出来（如果有）。"""
        tail = self.flush_partial()
        # 收尾后气泡显示本轮原话全文
        self._turn.text = self._raw[-self.max_chars:]
        self._turn.ended_at = time.time()
        return tail

    def interrupt(self) -> str:
        """用户插话：这一轮到此为止，剩余文本作废。"""
        self._turn.interrupted = True
        self._turn.ended_at = time.time()
        self._buf = ""
        return self._turn.text

    # ---------------------------------------------------------------- 去重
    def _is_duplicate(self, text: str) -> bool:
        if not text:
            return True
        for prev in self._recent:
            if text == prev:
                return True
            if text in prev or prev in text:
                return True
            if similarity(text, prev) >= self.dedupe_ratio:
                return True
        return False

    def _remember(self, text: str) -> None:
        self._recent.append(text)


def longest_common_substring(a: str, b: str) -> str:
    """a 和 b 的最长公共子串（用于判断模型是不是在照抄提示词）。"""
    if not a or not b:
        return ""
    prev = [0] * (len(b) + 1)
    best = ""
    for i in range(1, len(a) + 1):
        cur = [0] * (len(b) + 1)
        ai = a[i - 1]
        for j in range(1, len(b) + 1):
            if ai == b[j - 1]:
                cur[j] = prev[j - 1] + 1
                if cur[j] > len(best):
                    best = a[i - cur[j]: i]
        prev = cur
    return best

__all__ = [
    "Turn", "UtteranceAssembler", "normalize", "split_sentences", "similarity",
    "trim_to_length", "strip_leading_filler", "longest_common_substring",
]
