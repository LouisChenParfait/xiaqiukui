# -*- coding: utf-8 -*-
"""自检：本地模型 MCP 接缝（--brain local）。

不加载真模型也能跑的部分（默认）：
  1. LocalBrainServer 的 MCP 协议闭环（tools/list / tools/call / 错误路径）
  2. clean_line 的清洗规则（去前缀、去 <think>、截句、限长）
  3. Brain 的 mcp_direct 模式（本地模型台词原样用，不套模板）
  4. MCPClient 的 UTF-8 解码修复（中文 server 必须能通）

带真模型的部分（--with-model，需要本地小模型目录，默认找 models/MiniCPM5-1B）：
  5. 真模型出话：中文、短句、不为空

用法：
    python scripts/test_local_brain.py            # 不加载模型
    python scripts/test_local_brain.py --with-model
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pet.brain import Brain, _extract_line          # noqa: E402
from pet.events import Event                        # noqa: E402

from pet.localpaths import find_local_brain_model   # noqa: E402
from pet.local_brain_server import (                # noqa: E402
    LocalBrainServer, clean_line, PERSONA_PROMPT,
)
from pet.mcp_protocol import MCPClient               # noqa: E402


_ok = 0
_fail = 0


def check(name: str, cond: bool, extra: str = "") -> None:
    global _ok, _fail
    if cond:
        _ok += 1
        print("  ok   %s" % name)
    else:
        _fail += 1
        print("  FAIL %s %s" % (name, extra))


def test_protocol() -> None:
    print("[1] MCP 协议闭环")
    srv = LocalBrainServer(find_local_brain_model(), device="cpu")

    init = srv.handle("initialize", {})
    check("initialize 返回协议版本", init.get("protocolVersion") == "2024-11-05", str(init))
    check("initialize 带 serverInfo", "serverInfo" in init)

    ping = srv.handle("ping", {})
    check("ping 返回空对象", ping == {}, str(ping))

    tl = srv.handle("tools/list", {})
    names = [t.get("name") for t in (tl.get("tools") or [])]
    check("tools/list 有 think", "think" in names, str(names))
    check("tools/list 有 chat", "chat" in names, str(names))

    unknown = srv.handle("tools/call", {"name": "nope", "arguments": {}})
    check("未知工具返回 isError", bool(unknown.get("isError")), str(unknown))

    bad = srv.handle("tools/call", {"name": "think", "arguments": {}})
    check("空 situation 报 ok=false",
          "ok" in json.loads(bad["content"][0]["text"]))


def test_clean_line() -> None:
    print("[2] clean_line 清洗规则")
    check("去前缀 秋裤：", clean_line("秋裤：你好呀") == "你好呀",
          repr(clean_line("秋裤：你好呀")))
    check("去前缀 助手：", clean_line("助手：好的") == "好的")
    check("think 块被丢掉", clean_line("<think>思考</think>\n你好呀") == "你好呀",
          repr(clean_line("<think>思考</think>\n你好呀")))
    check("只留未闭合 think 时返回空", clean_line("<think>还在想") == "")
    check("只取第一句", clean_line("第一句。第二句。") == "第一句。",
          repr(clean_line("第一句。第二句。")))
    check("去引号包裹", clean_line("“你好呀”") == "你好呀",
          repr(clean_line("“你好呀”")))
    check("超长截断", len(clean_line("啊" * 100, max_chars=40)) <= 41,
          repr(clean_line("啊" * 100, max_chars=40)))
    check("空输入返回空", clean_line("") == "")
    check("PERSONA_PROMPT 是 str 不是 tuple", isinstance(PERSONA_PROMPT, str),
          type(PERSONA_PROMPT).__name__)


def test_extract_line() -> None:
    print("[3] _extract_line 解包")
    check("JSON 取 text", _extract_line('{"ok": true, "text": "哈哈"}') == "哈哈")
    check("ok=false 返回空", _extract_line('{"ok": false, "error": "x"}') == "")
    check("纯文本直接用", _extract_line("纯文本") == "纯文本")
    check("多行取第一行", _extract_line("第一行\n第二行") == "第一行")
    check("超长丢弃", _extract_line("长" * 200) == "")
    check("空返回空", _extract_line("") == "")


class _FakeClient:
    """假装自己是 MCPClient。"""

    def __init__(self, payload: str):
        self.payload = payload
        self.calls = []

    def call_tool(self, name, arguments=None):
        self.calls.append((name, arguments))
        return {"text": self.payload, "raw": {}}


def test_sanity_guard() -> None:
    print("[4] 台词护栏 _line_is_sane")
    from pet.brain import _line_is_sane
    check("正常句子放行", _line_is_sane("太烫啦！"))
    check("同字连排被拦", not _line_is_sane("哈哈哈哈哈哈"),
          repr("哈哈哈哈哈哈"))
    # 无标点长串 / 叠字是**记忆**的判据，不是台词的判据：不能拿记忆的尺子量台词
    check("呆萌叠字台词放行", _line_is_sane("嗡嗡嗡……它在干嘛呢，我听不懂。"),
          repr("嗡嗡嗡……它在干嘛呢，我听不懂。"))
    check("纯语气词被拦", not _line_is_sane("嗯嗯嗯"))
    check("单个语气词被拦", not _line_is_sane("嗯"))
    check("真实模型台词放行 1", _line_is_sane("哦，没关系。"))
    check("真实模型台词放行 2", _line_is_sane("哈哈，没事。"))
    check("真实模型台词放行 3", _line_is_sane("安静了，没事，继续吧？"))
    check("真实模型台词放行 4", _line_is_sane("哎呀！"))
    check("句内复读被拦", not _line_is_sane("洗手啦洗手啦洗手啦洗手啦"))
    check("太短被拦", not _line_is_sane("嗯"))
    check("太长被拦", not _line_is_sane("啊" * 80))
    check("空被拦", not _line_is_sane(""))


def test_brain_direct() -> None:
    print("[5] Brain mcp_direct 模式")
    ev = Event("gpu_hot", "显卡 97%")

    fake = _FakeClient('{"ok": true, "text": "唔……那个大东西又在呼呼喘气了。"}')
    b = Brain(mode="mcp", mcp=fake, mcp_tool="think", mcp_direct=True)
    u = b.decide(ev)
    check("local 模式原样用模型台词", u.text == "唔……那个大东西又在呼呼喘气了。", u.text)
    check("local 模式调用的是 think 工具", fake.calls[0][0] == "think", str(fake.calls))
    check("local 模式传了 detail", fake.calls[0][1].get("detail") == "显卡 97%", str(fake.calls))

    fake2 = _FakeClient('{"ok": true, "text": "唔……那个大东西又在呼呼喘气了。"}')
    b2 = Brain(mode="mcp", mcp=fake2, mcp_tool="get_system_status", mcp_direct=False)
    u2 = b2.decide(ev)
    check("非 direct 模式仍套模板", u2.text != "唔……那个大东西又在呼呼喘气了。", u2.text)
    check("非 direct 模式带外部消息", "外面" in u2.text or "听说" in u2.text, u2.text)

    fake3 = _FakeClient('{"ok": false, "error": "boom"}')
    b3 = Brain(mode="mcp", mcp=fake3, mcp_tool="think", mcp_direct=True)
    u3 = b3.decide(ev)
    check("模型报错时回退模板", u3.text in __import__("pet.brain", fromlist=["TEMPLATES"]).TEMPLATES["gpu_hot"], u3.text)

    fake4 = _FakeClient("")
    b4 = Brain(mode="mcp", mcp=fake4, mcp_tool="think", mcp_direct=True)
    u4 = b4.decide(ev)
    check("空回复回退模板", u4.text in __import__("pet.brain", fromlist=["TEMPLATES"]).TEMPLATES["gpu_hot"], u4.text)


def test_utf8_client() -> None:
    print("[6] MCPClient UTF-8 修复")
    # 起一个最小 MCP server：tools/list 带中文，看客户端能不能解码
    py = sys.executable
    code = (
        "import json,sys\n"
        "for line in sys.stdin:\n"
        "    line=line.strip()\n"
        "    if not line: continue\n"
        "    m=json.loads(line)\n"
        "    mid=m.get('id')\n"
        "    if mid is None: continue\n"
        "    if m.get('method')=='tools/list':\n"
        "        r={'tools':[{'name':'think','description':'\u79cb\u88e4\u7684\u53e3\u543b'}]}\n"
        "    else:\n"
        "        r={}\n"
        "    sys.stdout.write(json.dumps({'jsonrpc':'2.0','id':mid,'result':r},ensure_ascii=False)+chr(10))\n"
        "    sys.stdout.flush()\n"
    )
    client = MCPClient([py, "-c", code], cwd=str(ROOT), timeout=30.0)
    try:
        tools = client.list_tools()
        check("中文 tools/list 能解码", tools and "秋裤的口吻" in tools[0]["description"], str(tools))
    except Exception as exc:
        check("中文 tools/list 能解码", False, repr(exc))
    finally:
        client.close()


def test_real_model() -> None:
    print("[7] 真模型出话")
    model_dir = Path(find_local_brain_model())
    if not model_dir.is_dir():
        print("  skip 模型目录不存在：%s" % model_dir)
        return
    srv = LocalBrainServer(str(model_dir), device="cuda")
    res = srv.tool_think({"situation": "老大刚刚提交了一个新的commit"})
    check("真模型 ok=true", bool(res.get("ok")), str(res)[:300])
    text = str(res.get("text") or "")
    check("真模型有台词", len(text) > 0, repr(text))
    check("真模型台词是中文", any("\u4e00" <= ch <= "\u9fff" for ch in text), repr(text))
    check("真模型台词够短", len(text) <= 45, repr(text))
    print("  台词：%s" % text)


def main() -> int:
    print("=" * 60)
    print("本地模型 MCP 接缝自检")
    print("=" * 60)
    test_protocol()
    test_clean_line()
    test_extract_line()
    test_sanity_guard()
    test_brain_direct()
    test_utf8_client()
    if "--with-model" in sys.argv:
        test_real_model()
    else:
        print("[7] 真模型出话（跳过，加 --with-model 跑）")
    print("-" * 60)
    print("通过 %d 项，失败 %d 项" % (_ok, _fail))
    return 0 if _fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
