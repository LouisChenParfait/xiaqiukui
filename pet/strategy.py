# -*- coding: utf-8 -*-
"""军师：小 LLM 在后台给「下一轮往哪深聊」的抓手。

为什么需要它
------------
Haru-4B 是 base 模型：问什么答什么，自己不会往深里带，所以老大说的
「聊的内容流于表浅」是模型本身的天花板。而记忆卡（pet/factify.py）是规则抽的，
只有几个关键词，也给不了「料」。

于是加一层军师：一个小 LLM（本机 MiniCPM5-1B，走 MCP）在后台读最近几轮对话，
产出一句白话——老大最近在聊什么、他心里在意什么——把这句塞进秋裤的系统提示词
（跟事实卡一个位置：白话叙述、无标题），她手里就有料了，可以顺着往下问。

为什么不直接让小 LLM 写台词
---------------------------
那样每轮要多等转写 + 推理 + 开口（3~6 秒），而且 4B 就不再实时听老大说话。
当军师只在后台跑，不碰主循环的延迟。

它怎么进提示词
--------------
系统提示词只在**会话重建**时更新，所以军师的话不会立刻生效。
军师每给出一条新话题，就请求一次会话重建（限流：两次至少隔 rebuild_interval 秒），
重建之后那句话就在她手里了。
"""

from __future__ import annotations

import queue
import threading
import time
from typing import Any, Callable

# 军师说的话要像一条事实（老大最近在聊什么），不像台词、不像指令。
STRATEGY_MAX_CHARS = 40
# 一轮里最多取这么多句对话给军师看
STRATEGY_MAX_TURNS = 8


def parse_strategy_line(raw: str, max_chars: int = STRATEGY_MAX_CHARS) -> str:
    """从 MCP 返回里取出「一句能塞进提示词的白话」。

    本地模型 server 返回的是 JSON 字符串（{"ok": true, "text": "..."}），
    外部 agent 返回的多半是纯文本，两种都要吃得下，
    还要挡掉错误串和超长内容。
    """
    s = (raw or "").strip()
    if not s:
        return ""
    if s.startswith("{"):
        try:
            import json
            obj = json.loads(s)
            if isinstance(obj, dict):
                if obj.get("ok") is False:
                    return ""
                s = str(obj.get("text") or "").strip()
        except Exception:
            return ""
    if not s or len(s) > 300:
        return ""
    # 模型爱加的前缀
    for pre in ("话题：", "话题:", "答：", "答:", "建议：", "建议:"):
        if s.startswith(pre):
            s = s[len(pre):].strip()
    # 只取第一句
    for mark in ("。", "！", "？", "!", "?", chr(10)):
        idx = s.find(mark)
        if idx > 0:
            s = s[: idx + 1]
            break
    s = " ".join(s.split())
    s = s.strip(" \"'“”‘’")
    if not s:
        return ""
    # 句子里没有「老大」就补上：这条话要像一条关于老大的事实
    if "老大" not in s:
        s = "老大" + s
    if len(s) > max_chars:
        s = s[:max_chars].rstrip("，,、 ") + "。"
    return s


class Strategist:
    """军师：后台问小 LLM「老大最近在聊什么」，把答案塞进秋裤的提示词。

    用法：
        st = Strategist(client=mcp_client, memory=memory,
                        on_line=lambda s: print("[军师] " + s))
        st.request()            # 不阻塞，后台算
        line = st.latest        # 拿去拼提示词
        if st.consume_rebuild_request():
            ...                 # 料变了，重建会话让它进提示词
    """

    def __init__(self, *, client: Any = None, tool: str = "advise",
                 memory: Any = None, user_name: str = "老大",
                 max_chars: int = STRATEGY_MAX_CHARS,
                 cooldown: float = 25.0, rebuild_interval: float = 90.0,
                 on_line: Callable[[str], None] | None = None,
                 on_error: Callable[[str], None] | None = None):
        self.client = client
        self.tool = tool
        self.memory = memory
        self.user_name = user_name
        self.max_chars = int(max_chars)
        self.cooldown = float(cooldown)
        self.rebuild_interval = float(rebuild_interval)
        self.on_line = on_line
        self.on_error = on_error
        self._lock = threading.Lock()
        self._latest = ""
        self._last_request = 0.0
        self._last_user_text = ""
        self._last_rebuild = 0.0
        self._rebuild_wanted = False
        self._calls = 0
        self._hits = 0
        self._same = 0
        self._errors = 0
        self._last_error = ""
        self._latest_at = 0.0
        self._last_ms = 0.0
        self._q: queue.Queue = queue.Queue(maxsize=1)
        self._stop = threading.Event()
        self._worker: threading.Thread | None = None

    # ---------------------------------------------------------- 对外
    @property
    def latest(self) -> str:
        with self._lock:
            return self._latest

    def available(self) -> bool:
        return self.client is not None

    def request(self, *, force: bool = False) -> bool:
        """请军师算一条抓手。**不阻塞**：在后台线程里算。"""
        if not self.available():
            return False
        now = time.monotonic()
        with self._lock:
            if not force and now - self._last_request < self.cooldown:
                return False
            self._last_request = now
        # 触发条件：老大说了**新**的话。
        # （不能看「最后一条是不是老大说的」——军师是在她说完话之后触发的，
        #  那时最后一条明明是她的。）
        user_text = self._new_user_text()
        if not user_text:
            return False
        with self._lock:
            if not force and user_text == self._last_user_text:
                return False      # 这句已经算过了，不重复算
            self._last_user_text = user_text
        ctx = self._context()
        if not ctx:
            return False
        try:
            self._q.put_nowait(ctx)
        except queue.Full:
            return False
        self._ensure_worker()
        return True

    def consume_rebuild_request(self) -> bool:
        """军师要重建会话吗？（她手里的料变了，得让新料进提示词）"""
        with self._lock:
            want = self._rebuild_wanted
            self._rebuild_wanted = False
            if want:
                self._last_rebuild = time.monotonic()
            return want

    def stats(self) -> dict:
        with self._lock:
            return {"calls": self._calls, "hits": self._hits,
                    "same": self._same,
                    "errors": self._errors,
                    "last_error": self._last_error,
                    "last_ms": round(self._last_ms, 1),
                    "line": self._latest[:40]}

    def stop(self) -> None:
        self._stop.set()

    # ---------------------------------------------------------- 内部
    def _ensure_worker(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            return
        self._worker = threading.Thread(target=self._loop, daemon=True,
                                        name="strategist")
        self._worker.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                ctx = self._q.get(timeout=1.0)
            except queue.Empty:
                continue
            try:
                self._compute(ctx)
            except Exception:
                pass

    def _compute(self, ctx: str) -> None:
        t0 = time.monotonic()
        line = ""
        err = ""
        try:
            res = self.client.call_tool(self.tool, {"history": ctx})
            raw = str((res or {}).get("text") or "")
            line = parse_strategy_line(raw, self.max_chars)
            if not line:
                err = "no usable line from the model"
        except Exception as exc:
            line = ""
            err = "%s: %s" % (type(exc).__name__, exc)
        ms = (time.monotonic() - t0) * 1000.0
        notify = ""
        failed = False
        with self._lock:
            self._calls += 1
            self._last_ms = ms
            if err:
                self._errors += 1
                self._last_error = err
            if not line:
                failed = True
            elif line == self._latest:
                self._same += 1          # 还是老话题，不折腾
            else:
                self._hits += 1
                self._latest = line
                self._latest_at = time.time()
                notify = line
                # 料变了 -> 得重建会话，新料才进得到她的提示词里。
                # 限流：两次重建至少隔 rebuild_interval 秒，别把会话拆得太碎。
                now = time.monotonic()
                if now - self._last_rebuild >= self.rebuild_interval:
                    self._rebuild_wanted = True
        if failed and self.on_error is not None:
            try:
                self.on_error(err)
            except Exception:
                pass
        if notify and self.on_line is not None:
            try:
                self.on_line(notify)
            except Exception:
                pass

    def _new_user_text(self) -> str:
        """最近一条老大说的话（没有就空串）。"""
        try:
            turns = list(self.memory.turns(STRATEGY_MAX_TURNS)) if self.memory else []
        except Exception:
            turns = []
        for t in reversed(turns):
            if str(t.get("speaker") or "") == "user":
                return str(t.get("text") or "").strip()
        return ""

    def _context(self) -> str:
        """给军师看的材料：最近几轮对话 + 她知道的事 + 上一轮的抓手。"""
        lines: list = []
        turns: list = []
        try:
            turns = list(self.memory.turns(STRATEGY_MAX_TURNS)) if self.memory else []
        except Exception:
            turns = []
        for t in turns:
            sp = str(t.get("speaker") or "")
            tx = str(t.get("text") or "").strip()
            if not tx:
                continue
            who = self.user_name if sp == "user" else "秋裤"
            lines.append(who + "：" + tx)
        if not lines:
            return ""
        parts = ["最近几轮对话："] + lines
        try:
            facts = self.memory.facts_block() if self.memory else ""
        except Exception:
            facts = ""
        if facts:
            parts.append("你知道的事：" + str(facts).replace(chr(10), " "))
        with self._lock:
            last = self._latest
        if last:
            parts.append("你上一轮说的：" + last)
        parts.append("老大最近在聊什么、他在意什么？"
                     "用一句不超过30字的中文白话写出来，像一条事实。")
        return chr(10).join(parts)
