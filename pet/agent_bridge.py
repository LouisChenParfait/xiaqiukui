"""Agent 接入层：KuroCat 式的 HTTP MCP server + 多家 agent 的 hook 解析。

对齐 [KuroCat](https://github.com/qianyiai/KuroCat) 的做法（src-tauri/src/mcp.rs）：

1. **内置 HTTP MCP server**：127.0.0.1:27420/mcp，JSON-RPC over HTTP POST。
   Claude Code / Cursor / Codex / opencode 等都能直接配 URL 接进来。
   同时保留 stdio 版本（pet/mcp_server.py），两种形态共用同一批工具。

2. **hook 摄入**：POST /hook 收各家 agent 的生命周期事件
   （Claude Code / Codex CLI / Cursor / Gemini / WorkBuddy / DeepSeek / ...），
   归一化成 {status, action, tool, source, session, text}，
   再映射成桌宠的反应（表情 + 气泡 + 一句话）。

3. **多 agent 并存**：带 session id，多个 agent 同时跑不会串。

暴露给 agent 的工具：

    get_system_status   查本机运行状态（GPU / git / 空闲 / 桌宠状态）
    get_pet_mood        查桌宠当前状态
    haru_say            让桌宠说一句话（走真实语音合成 + 气泡 + 表情）
    pet_remember        记一条长期事实（下次会话注入角色卡）
"""

from __future__ import annotations

import json
import re
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable

PROTOCOL_VERSION = "2024-11-05"

STATUS_MAP = {
    "working": "working", "coding": "working", "running": "working",
    "busy": "working", "typing": "working", "tool": "working",
    "thinking": "thinking", "planning": "thinking", "reasoning": "thinking",
    "prompt": "thinking",
    "waiting": "waiting", "waiting_approval": "waiting", "permission": "waiting",
    "approval": "waiting", "confirm": "waiting", "input": "waiting",
    "done": "done", "complete": "done", "completed": "done",
    "finished": "done", "success": "done", "stop": "done",
    "error": "error", "failed": "error", "failure": "error", "fail": "error",
    "idle": "idle", "clear": "idle", "off": "idle", "reset": "idle",
    "cancel": "idle", "canceled": "idle", "cancelled": "idle", "aborted": "idle",
}

ACTION_MAP = {
    "happy": "happy", "celebrate": "happy", "cheer": "happy", "smile": "happy",
    "pet": "pet", "purr": "pet", "pat": "pet",
    "angry": "angry", "cross": "angry", "mad": "angry", "grumpy": "angry",
    "boop": "boop", "sneeze": "boop",
    "chin": "chin", "heart": "chin", "hearts": "chin",
    "curious": "curious", "alert": "curious", "look": "curious",
    "sleep": "sleep", "nap": "sleep", "zzz": "sleep",
    "wake": "wake", "wakeup": "wake",
    "tail_pat": "tail_pat", "tail": "tail_pat", "slap": "tail_pat",
}

STATUS_LABEL = {
    "working": "写代码中…",
    "thinking": "思考中…",
    "waiting": "等你确认操作",
    "done": "任务完成！",
    "error": "任务出错了",
    "idle": "",
}

TOOL_LABEL = (
    ("edit", "写代码中…"), ("write", "写代码中…"), ("patch", "写代码中…"),
    ("replace", "写代码中…"), ("notebook", "写代码中…"),
    ("command", "运行命令中…"), ("bash", "运行命令中…"), ("shell", "运行命令中…"),
    ("exec", "运行命令中…"), ("terminal", "运行命令中…"),
    ("browser", "查阅资料中…"), ("web", "查阅资料中…"), ("fetch", "查阅资料中…"),
    ("read", "阅读代码中…"), ("grep", "阅读代码中…"), ("search", "阅读代码中…"),
    ("find", "阅读代码中…"), ("glob", "阅读代码中…"), ("list", "阅读代码中…"),
    ("view", "阅读代码中…"),
    ("subagent", "协作处理中…"), ("agent", "协作处理中…"), ("task", "协作处理中…"),
)


def clean_text(raw: Any, max_chars: int = 72) -> str:
    s = re.sub(r"\s+", " ", str(raw or "")).strip()
    if not s:
        return ""
    if len(s) > max_chars:
        s = s[: max_chars - 1] + "…"
    return s


def normalize_status(raw: Any) -> str:
    return STATUS_MAP.get(str(raw or "").strip().lower(), "")


def normalize_action(raw: Any) -> str:
    return ACTION_MAP.get(str(raw or "").strip().lower(), "")


def label_for_tool(tool_name: str) -> str:
    low = str(tool_name or "").strip().lower()
    if not low:
        return "处理任务中…"
    for needle, label in TOOL_LABEL:
        if needle in low:
            return label
    return "调用工具中…"


def detect_hook_source(raw: dict) -> str:
    """从 hook payload 里认出是哪个 agent。"""
    src = str(raw.get("source") or "").strip()
    if src:
        return src[:28]
    tp = str(raw.get("transcriptPath") or raw.get("transcript_path")
              or raw.get("transcript") or "").lower()
    if "doubao" in tp:
        return "豆包工作版"
    if "workbuddy" in tp or "codebuddy" in tp:
        return "WorkBuddy"
    if "deepseek" in tp or "/.dsh/" in tp or "\\.dsh\\" in tp:
        return "DeepSeek"
    if "codex" in tp:
        return "Codex"
    if "qwen" in tp:
        return "千问"
    if "copilot" in tp:
        return "Copilot"
    if "cursor" in tp:
        return "Cursor"
    if "gemini" in tp:
        return "Gemini"
    if "windsurf" in tp or "codeium" in tp:
        return "Windsurf"
    if "claude" in tp:
        return "Claude Code"
    if raw.get("hookEventName") or raw.get("hook_event_name"):
        return "AI"
    return "AI"


def extract_session(raw: dict) -> str:
    for key in ("session", "sessionName", "session_name", "session_id", "sessionId",
                "thread_id", "threadId", "conversation_id", "conversationId"):
        val = raw.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()[:48]
    return ""


@dataclass
class AgentEvent:
    """归一化后的 agent 事件。"""

    kind: str = "status"          # status | action | bubble
    status: str = ""
    action: str = ""
    source: str = ""
    session: str = ""
    text: str = ""
    tool: str = ""
    ts: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return {
            "kind": self.kind, "status": self.status, "action": self.action,
            "source": self.source, "session": self.session, "text": self.text,
            "tool": self.tool, "ts": self.ts,
        }


def parse_hook_payload(raw: dict, *, source_hint: str = "",
                       event_hint: str = "", text_hint: str = "") -> AgentEvent | None:
    """把各家 agent 的 hook payload 归一化成 AgentEvent。

    支持三种形态：
      1. 直接给 action / status（最简单）
      2. 生命周期事件（hookEventName / hook_event_name / agent_action_name）
      3. 工具调用（tool / tool_name），映射成「写代码中…」这类标签
    """
    if not isinstance(raw, dict):
        return None
    source = source_hint or detect_hook_source(raw)
    session = extract_session(raw)
    text = clean_text(text_hint or raw.get("text") or raw.get("message"))

    act = raw.get("action")
    if act is not None:
        action = normalize_action(act)
        if action:
            return AgentEvent(kind="action", action=action, source=source,
                               session=session, text=text)

    lifecycle = bool(raw.get("hookEventName") or raw.get("hook_event_name")
                     or raw.get("agent_action_name"))
    st = event_hint or (None if lifecycle else raw.get("status"))
    if st is not None:
        status = normalize_status(st)
        if status:
            label = STATUS_LABEL.get(status, "")
            return AgentEvent(kind="status", status=status, source=source,
                               session=session, text=text or label)

    tool = raw.get("tool") or raw.get("tool_name") or raw.get("toolName")
    if tool:
        return AgentEvent(kind="status", status="working", source=source,
                           session=session, text=text or label_for_tool(str(tool)),
                           tool=str(tool))

    if text:
        return AgentEvent(kind="bubble", source=source, session=session, text=text)
    return None


class AgentBridge:
    """HTTP MCP server + hook 摄入。

    on_event(AgentEvent)      -> 桌宠据此换表情/冒气泡
    on_say(text, kind)        -> 让桌宠真的把这句话说出来
    status_provider() -> dict -> get_system_status 工具的返回值
    remember(text)            -> 写入长期记忆
    """

    def __init__(self, host: str = "127.0.0.1", port: int = 27420, *,
                 on_event: Callable[[AgentEvent], None] | None = None,
                 on_say: Callable[[str, str], None] | None = None,
                 status_provider: Callable[[], dict] | None = None,
                 remember: Callable[[str], None] | None = None,
                 mood_provider: Callable[[], str] | None = None):
        self.host = host
        self.port = port
        self.on_event = on_event
        self.on_say = on_say
        self.status_provider = status_provider
        self.remember = remember
        self.mood_provider = mood_provider
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

    # ------------------------------------------------------------ 工具
    def tool_list(self) -> list[dict]:
        return [
            {"name": "get_system_status",
             "description": "查询桌宠正在看的本机运行状态（GPU / git / 空闲 / 桌宠状态）",
             "inputSchema": {"type": "object", "properties": {}}},
            {"name": "get_pet_mood",
             "description": "查询桌宠当前状态（idle / listening / speaking）",
             "inputSchema": {"type": "object", "properties": {}}},
            {"name": "haru_say",
             "description": "让桌宠说一句话（任务完成 / 出错 / 闲聊），会真的出声并冒气泡",
             "inputSchema": {"type": "object",
                             "properties": {"text": {"type": "string",
                                                     "description": "要说的中文句子"},
                                            "kind": {"type": "string",
                                                     "description": "情境类型，如 done / error / agent_say"}}}},
            {"name": "pet_remember",
             "description": "让桌宠记住一条长期事实，下次聊天时会带上",
             "inputSchema": {"type": "object",
                             "properties": {"text": {"type": "string",
                                                     "description": "要记住的事实，如「老大在做一个叫 Haru 的桌宠」"}}}},
        ]

    def call_tool(self, name: str, args: dict) -> dict:
        name = str(name or "")
        args = args or {}
        if name == "get_system_status":
            st = dict(self.status_provider()) if self.status_provider else {}
            st.setdefault("pet_state", "idle")
            return st
        if name == "get_pet_mood":
            return {"mood": self.mood_provider() if self.mood_provider else "idle"}
        if name == "haru_say":
            text = str(args.get("text") or "").strip()
            if not text:
                return {"ok": False, "error": "empty text"}
            kind = str(args.get("kind") or "agent_say")
            if self.on_say:
                self.on_say(text, kind)
            return {"ok": True, "text": text, "kind": kind}
        if name == "pet_remember":
            text = str(args.get("text") or "").strip()
            if not text:
                return {"ok": False, "error": "empty text"}
            if self.remember:
                self.remember(text)
            return {"ok": True, "text": text}
        return {"ok": False, "error": "unknown tool: " + name}

    # ------------------------------------------------------------ HTTP
    def _mcp_response(self, obj: dict) -> dict:
        method = str(obj.get("method") or "")
        mid = obj.get("id")
        params = obj.get("params") or {}
        if mid is None:
            return {}
        try:
            if method == "initialize":
                result = {"protocolVersion": PROTOCOL_VERSION,
                          "capabilities": {"tools": {"listChanged": False}},
                          "serverInfo": {"name": "haru-pet", "version": "3.0.0"}}
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": self.tool_list()}
            elif method == "tools/call":
                res = self.call_tool(str(params.get("name") or ""),
                                     dict(params.get("arguments") or {}))
                result = {"content": [{"type": "text",
                                       "text": json.dumps(res, ensure_ascii=False)}],
                          "isError": False}
            else:
                return {"jsonrpc": "2.0", "id": mid,
                        "error": {"code": -32601, "message": "method not found: " + method}}
        except Exception as exc:
            result = {"content": [{"type": "text",
                                   "text": json.dumps({"ok": False, "error": str(exc)},
                                                      ensure_ascii=False)}],
                      "isError": True}
        return {"jsonrpc": "2.0", "id": mid, "result": result}

    def _dispatch(self, path: str, payload: dict) -> tuple[int, dict]:
        if path.endswith("/mcp"):
            return 200, self._mcp_response(payload)
        if path.endswith("/hook"):
            ev = parse_hook_payload(payload,
                                    source_hint=str(payload.get("source") or ""),
                                    text_hint=str(payload.get("text") or ""))
            if ev is None:
                return 400, {"ok": False, "error": "unrecognized payload"}
            if self.on_event:
                self.on_event(ev)
            return 200, {"ok": True, "event": ev.to_dict()}
        if path.endswith("/say"):
            text = str(payload.get("text") or "").strip()
            if not text:
                return 400, {"ok": False, "error": "empty text"}
            kind = str(payload.get("kind") or "agent_say")
            if self.on_say:
                self.on_say(text, kind)
            return 200, {"ok": True, "text": text, "kind": kind}
        if path.endswith("/remember"):
            text = str(payload.get("text") or "").strip()
            if not text:
                return 400, {"ok": False, "error": "empty text"}
            if self.remember:
                self.remember(text)
            return 200, {"ok": True, "text": text}
        return 404, {"ok": False, "error": "not found"}

    # ------------------------------------------------------------ 生命周期
    def start(self) -> bool:
        bridge = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def _send(self, code: int, obj: dict):
                body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                self.wfile.write(body)

            def _guard(self) -> bool:
                """只接受 loopback 调用（防 DNS rebinding / 跨站）。"""
                host = (self.headers.get("Host") or "").strip().lower()
                if not host:
                    return False
                name = host.split(":")[0].strip("[]")
                return name in ("127.0.0.1", "localhost", "::1")

            def do_GET(self):
                if self.path.rstrip("/").endswith("/health"):
                    self._send(200, {"ok": True, "service": "haru-pet",
                                     "mcp": f"http://{bridge.host}:{bridge.port}/mcp",
                                     "hook": f"http://{bridge.host}:{bridge.port}/hook"})
                    return
                self._send(404, {"ok": False, "error": "not found"})

            def do_POST(self):
                if not self._guard():
                    self._send(403, {"ok": False, "error": "loopback only"})
                    return
                try:
                    length = int(self.headers.get("Content-Length") or 0)
                    raw = self.rfile.read(length) if length > 0 else b"{}"
                    payload = json.loads(raw.decode("utf-8") or "{}")
                except Exception:
                    self._send(400, {"ok": False, "error": "bad json"})
                    return
                if not isinstance(payload, dict):
                    self._send(400, {"ok": False, "error": "bad json"})
                    return
                code, obj = bridge._dispatch(self.path.split("?")[0], payload)
                self._send(code, obj)

        class Server(ThreadingHTTPServer):
            daemon_threads = True
            allow_reuse_address = (os_name() != "nt")

        try:
            self._server = Server((self.host, self.port), Handler)
        except OSError as exc:
            # Windows sometimes keeps a port reserved for a virtual switch; the
            # bridge is local only, so a nearby free port serves just as well.
            for candidate in range(self.port + 1, self.port + 21):
                try:
                    self._server = Server((self.host, candidate), Handler)
                except OSError:
                    continue
                print(f"[agent] 端口 {self.port} 用不了（{exc}），改用 {candidate}", flush=True)
                self.port = candidate
                break
            else:
                print(f"[agent] HTTP MCP 端口 {self.port} 被占用：{exc}", flush=True)
                return False
        self._thread = threading.Thread(target=self._server.serve_forever,
                                        daemon=True, name="agent-bridge")
        self._thread.start()
        print(f"[agent] HTTP MCP 就绪：http://{self.host}:{self.port}/mcp"
              f"（hook：/hook）", flush=True)
        return True

    def stop(self) -> None:
        self._stop.set()
        if self._server is not None:
            try:
                self._server.shutdown()
                self._server.server_close()
            except Exception:
                pass


def os_name() -> str:
    import os
    return os.name


if __name__ == "__main__":
    ev = parse_hook_payload({"hookEventName": "PreToolUse", "tool_name": "Edit",
                              "transcriptPath": "C:/tmp/claude/x.jsonl"})
    print(ev.to_dict() if ev else None)
    ev2 = parse_hook_payload({"status": "done", "session": "abc",
                               "transcriptPath": "C:/tmp/codex/s.jsonl"})
    print(ev2.to_dict() if ev2 else None)