# -*- coding: utf-8 -*-
"""军师（小 LLM 当话题参谋）的回归测试。

跑法：
    .venv-clean/Scripts/python.exe scripts/test_strategy.py

测什么
------
1. 小模型返回值的解析（JSON / 纯文本 / 错误串 / 超长 / 没提老大）
2. 军师的节流与重建限流
3. 抓手真的进了系统提示词（白话叙述，排在最后）
4. 没有军师时一切照旧（老行为不受影响）
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pet.card import build_system_prompt
from pet.strategy import Strategist, parse_strategy_line

PASS = 0
FAIL = 0


def check(name, ok, detail=""):
    global PASS, FAIL
    if ok:
        PASS += 1
        print("  ok   %s %s" % (name, detail))
    else:
        FAIL += 1
        print("  FAIL %s %s" % (name, detail))


class FakeClient:
    """假的 MCP client：按次序吐台词。"""

    def __init__(self, lines=None):
        self.lines = list(lines or [])
        self.calls = []

    def call_tool(self, name, arguments=None):
        self.calls.append((name, arguments or {}))
        if not self.lines:
            return {"text": ""}
        line = self.lines.pop(0)
        return {"text": json.dumps({"ok": True, "text": line}, ensure_ascii=False)}


class FakeMemory:
    def __init__(self, turns=None, facts=""):
        self._turns = list(turns or [])
        self._facts = facts

    def turns(self, n=None):
        return self._turns[-n:] if n else list(self._turns)

    def facts_block(self, *a, **k):
        return self._facts

    def history_block(self, *a, **k):
        return ""


print("[1] 解析小模型的输出")
check("JSON 取文本",
      parse_strategy_line(json.dumps({"ok": True, "text": "老大今天在调桌宠"},
                                     ensure_ascii=False)) == "老大今天在调桌宠")
check("错误串不要",
      parse_strategy_line(json.dumps({"ok": False, "error": "boom"})) == "")
check("纯文本也行", parse_strategy_line("老大今天在调桌宠") == "老大今天在调桌宠")
check("空串不要", parse_strategy_line("") == "")
check("超长不要", parse_strategy_line("老" * 400) == "")
check("没提老大就补上",
      parse_strategy_line("今天在调桌宠，老是起不来") == "老大今天在调桌宠，老是起不来")
check("只取第一句",
      parse_strategy_line("老大今天在调桌宠。还有别的。") == "老大今天在调桌宠。")
long_line = "老大" + "很" * 60
got = parse_strategy_line(long_line, max_chars=20)
check("超长截断", len(got) <= 21, "-> %d 字：%s" % (len(got), got))

print("[2] 军师：只算一次、只在老大说话时算")
mem = FakeMemory(turns=[{"speaker": "user", "text": "今天桌宠老是起不来"}])
client = FakeClient(["老大今天在调桌宠，老是起不来"])
st = Strategist(client=client, memory=mem, cooldown=0.0, rebuild_interval=0.0)
check("受理了请求", st.request())
time.sleep(1.2)
check("抓手拿到了", st.latest == "老大今天在调桌宠，老是起不来",
      "-> %r" % st.latest)
check("调的是 advise 工具", client.calls and client.calls[0][0] == "advise",
      "-> %s" % (client.calls[0][0] if client.calls else "-"))
check("要重建会话", st.consume_rebuild_request())
check("重建请求只发一次", not st.consume_rebuild_request())

mem2 = FakeMemory(turns=[{"speaker": "pet", "text": "唔……老大又捣鼓什么呀"}])
st2 = Strategist(client=FakeClient(["老大在发呆"]), memory=mem2)
check("老大没说话就不算", not st2.request())

st3 = Strategist(client=None, memory=mem)
check("没有 client 就返回 False", not st3.request())
check("没有 client 时抓手是空的", st3.latest == "")

print("[3] 抓手进提示词")
line = "老大今天在调桌宠，老是起不来，挺在意的。"
prompt = build_system_prompt("user_talk", "", facts="老大在做桌宠项目",
                             history="", strategy=line)
check("提示词里有抓手", line in prompt)
check("抓手排在最后", prompt.rstrip().endswith(line), "-> ...%s" % prompt[-40:])
check("没有结构化标题", "【" not in prompt.split(line)[-1])
plain = build_system_prompt("user_talk", "", facts="老大在做桌宠项目", history="")
check("没军师时提示词不变（老行为）", line not in plain)

print("[4] 对话主管接线")
from pet.dialogue import Dialogue
from pet.backend import MockBackend

d = Dialogue(MockBackend(), FakeMemory(turns=[{"speaker": "user", "text": "在吗"}]),
             strategist=st)
check("_chat_prompt 里带抓手", st.latest in d._chat_prompt(),
      "-> ...%s" % d._chat_prompt()[-40:])
d2 = Dialogue(MockBackend(), FakeMemory(turns=[{"speaker": "user", "text": "在吗"}]))
check("没有军师时 _strategy_line 是空的", d2._strategy_line() == "")
check("没有军师时 _chat_prompt 不带抓手", st.latest not in d2._chat_prompt())

print("[5] main.py scope guard (UnboundLocalError class)")
# Real-machine bug: MCPClient was imported inside
#   `if args.brain in ("local", "mcp"):` inside main().
# Python treats ANY name bound in a function as local, so MCPClient became
# a local of main() and was never bound when the --strategist branch ran
# without --brain local -> UnboundLocalError, backend died at startup.
#
# Rule we enforce here: a name that is bound ONLY inside a conditional block
# (if / try) must not be read outside that block in the same function.

import ast


def _iter_scope(node):
    """Walk children of node without entering nested function/class scopes."""
    stack = list(ast.iter_child_nodes(node))
    while stack:
        cur = stack.pop()
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef,
                            ast.Lambda, ast.ClassDef)):
            continue
        yield cur
        stack.extend(ast.iter_child_nodes(cur))


def _bound_in(stmts):
    """Names bound by these statements (imports and assignments)."""
    names = set()
    for st in stmts:
        for node in [st] + list(_iter_scope(st)):
            if isinstance(node, ast.Import):
                for a in node.names:
                    names.add((a.asname or a.name).split(".")[0])
            elif isinstance(node, ast.ImportFrom):
                for a in node.names:
                    names.add(a.asname or a.name)
            elif isinstance(node, ast.Assign):
                # only a direct Name target is a binding;
                # os.environ["X"] = 1 binds nothing in this scope
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        names.add(tgt.id)
    return names


def _loads(fn):
    """Name loads inside fn, excluding nested scopes."""
    out = []
    for node in _iter_scope(fn):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            out.append(node)
    return out


def _always_bound(fn):
    """Names bound unconditionally when fn runs (top-level statements)."""
    names = set()
    for st in fn.body:
        if isinstance(st, (ast.If, ast.Try, ast.For, ast.While, ast.With)):
            continue
        names |= _bound_in([st])
    return names


def _risky(fn):
    """(fn_name, name) pairs that may be unbound when read.

    A name bound only inside a conditional block may be missing when the
    read happens outside it. A read is safe when the name is bound at the
    top level of the function, or when the enclosing block binds it on the
    path that leads to the read.
    """
    out = []
    always = _always_bound(fn)
    guards = []
    for node in _iter_scope(fn):
        if isinstance(node, ast.If):
            body_n = _bound_in(node.body)
            else_n = _bound_in(node.orelse)
            risky = {n for n in (body_n | else_n)
                     if not (n in body_n and n in else_n)}
            paths = [({id(x) for x in ast.walk(st)}, body_n)
                     for st in node.body]
            paths += [({id(x) for x in ast.walk(st)}, else_n)
                      for st in node.orelse]
            guards.append((risky, paths))
        elif isinstance(node, ast.Try):
            body_n = _bound_in(node.body)
            handler_all = None
            for h in node.handlers:
                hn = _bound_in(h.body)
                handler_all = hn if handler_all is None else (handler_all & hn)
            risky = {n for n in body_n
                     if not (handler_all and n in handler_all)}
            paths = [({id(x) for x in ast.walk(st)}, body_n)
                     for st in node.body]
            for h in node.handlers:
                hn = _bound_in(h.body)
                for st in h.body:
                    paths.append(({id(x) for x in ast.walk(st)},
                                  body_n | hn))
            guards.append((risky, paths))
    for ld in _loads(fn):
        name = ld.id
        if name in always:
            continue
        risky_here = False
        protected = False
        for risky, paths in guards:
            if name in risky:
                risky_here = True
            for ids, bound in paths:
                if id(ld) in ids and name in bound:
                    protected = True
        if risky_here and not protected:
            out.append((fn.name, name))
    return out


def _all_functions(tree):
    fns = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            fns.append(node)
    return fns


main_src = (ROOT / "main.py").read_text(encoding="utf-8")
main_tree = ast.parse(main_src)
all_risks = []
for fn in _all_functions(main_tree):
    all_risks.extend(_risky(fn))
check("main.py: no name read outside the block that binds it",
      not all_risks, "-> %s" % (all_risks[:5],))

import main as haru_main
check("main.MCPClient is importable at module level",
      getattr(haru_main, "MCPClient", None) is not None)

# the guard itself must not be vacuous: it has to catch the bad shape
BAD = "def f(flag):\n    if flag:\n        from os import path\n    return path\n"
GOOD = "def g(flag):\n    path = None\n    if flag:\n        from os import path\n    return path\n"
bad_fn = ast.parse(BAD).body[0]
good_fn = ast.parse(GOOD).body[0]
check("guard catches the bad shape", _risky(bad_fn) == [("f", "path")],
      "-> %s" % (_risky(bad_fn),))
check("guard does not cry wolf", _risky(good_fn) == [],
      "-> %s" % (_risky(good_fn),))
print("[6] 军师算失败时要留下痕迹")
class BrokenClient:
    def call_tool(self, name, args):
        raise RuntimeError("model is down")


st_b = Strategist(client=BrokenClient(), memory=mem,
                 cooldown=0.0, rebuild_interval=0.0)
st_b.request()
time.sleep(2)
sb = st_b.stats()
check("算失败会记进统计", sb.get("errors", 0) >= 1
      and "model is down" in str(sb.get("last_error", "")),
      "-> %s" % sb)
check("算失败不会留下抓手", st_b.latest == "")

print()
print("passed %d, failed %d" % (PASS, FAIL))
sys.exit(1 if FAIL else 0)
