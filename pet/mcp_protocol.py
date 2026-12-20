"""Haru 桌宠的 MCP（Model Context Protocol）最小实现。

覆盖两条链路，与 [KuroCat](https://github.com/qianyiai/KuroCat) 的形态对齐：

1. **Pet → Agent（桌宠调 agent）**：`MCPClient` 作为 stdio MCP client，
   连接外部 agent 暴露的 MCP server（如 Claude Code / DeepSeek bridge / 自研 agent），
   调用工具拿回运行时上下文，再让团团生成那句"瞎话"。

2. **Agent → Pet（agent 推给桌宠）**：`MCPServer` 作为 stdio MCP server，
   暴露 Haru 自己的工具（`get_system_status` / `haru_say` / `get_pet_mood`），
   让接入 MCP 的 agent（KuroCat 上的 AI 助手，或用户自己的 agent）在任务
   / 运行时状态变化时，直接让团团说点什么。

协议细节（均为 MCP stdio 传输的最小闭环，stdlib 零依赖）：
- JSON-RPC 2.0，消息为 **单行 JSON** + `\n` 分隔（MCP stdio 传输规范）。
- 必须响应 `initialize`；忽略 `notifications/*`；支持 `ping` / `tools/list` / `tools/call`。
- 服务端/客户端共用同一套 framing 代码，只是角色相反。

运行方式（agent 侧配置）：

    # Haru 以 MCP server 形态启动（Claude Desktop / Claude Code / Cursor / opencode 等通用）：
    python -m pet.mcp_server

    # Pet 以 MCP client 形态接入外部 agent（--mcp-agent-command 传入 agent server 命令行）：
    python main.py --chat --brain mcp --mcp-agent-command claude --mcp
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from concurrent.futures import Future
from typing import Any, Callable

SUPPORTED_PROTOCOL_VERSION = "2024-11-05"


# --------------------------------------------------------------------------
# 共享工具：单行 JSON <-> 进程 stdio 的读写
# --------------------------------------------------------------------------
def _encode(obj: dict[str, Any]) -> str:
    return json.dumps(obj, ensure_ascii=False) + "\n"


class MCPClient:
    """MCP stdio client：子进程 stdin/stdout JSON-RPC。"""

    def __init__(self, command: list[str], *, cwd: str | None = None, timeout: float = 30.0):
        self.command = list(command)
        self.cwd = cwd
        self.timeout = float(timeout)
        self._proc: subprocess.Popen | None = None
        self._id = 0
        self._pending: dict[int, Future] = {}
        self._lock = threading.Lock()
        self._start_lock = threading.Lock()
        self._reader_thread: threading.Thread | None = None
        self._closed = False
        # 子进程**不在构造时起**（懒启动）：构造就 spawn 的话，军师那个 1B
        # 模型会跟主模型同时加载、同时 JIT 编译同一个 qwen3_5 gated-delta
        # 算子 —— 两个进程抢同一个 Triton 缓存目录，主进程第一次真实推理
        # 就 access violation（2026-12-20 真机崩溃栈）。
        # 等真要调工具时再起，那时主模型早就热身完、算子也编译好了。

    # -- 生命周期 ---------------------------------------------------------
    def _ensure_started(self) -> None:
        """确保子进程起来了（懒启动；多线程下只起一个）。"""
        with self._start_lock:
            if self._proc is None:
                self._start()

    def _start(self) -> None:
        if self._proc is not None:
            return
        self._proc = subprocess.Popen(
            self.command,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            cwd=self.cwd, text=True, bufsize=1,  # bufsize=1 -> line buffered
            # 强制 UTF-8：Windows 上 text=True 默认按 GBK 解码，
            # 任何返回中文的 MCP server（tools/list 的中文描述、本地模型的中文台词）
            # 都会在解码时炸 UnicodeDecodeError。encoding/errors 必须显式指定。
            encoding="utf-8", errors="replace",
        )
        self._reader_thread = threading.Thread(target=self._reader, daemon=True, name="mcp-reader")
        self._reader_thread.start()

    def _reader(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        for line in self._proc.stdout:
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "id" in msg and msg.get("id") is not None:
                fut = self._pending.pop(msg["id"], None)
                if fut is not None and not fut.done():
                    if "error" in msg:
                        fut.set_exception(RuntimeError(str(msg["error"])))
                    else:
                        fut.set_result(msg.get("result") or {})

    def _send(self, method: str, params: dict[str, Any] | None = None) -> int:
        assert self._proc is not None and self._proc.stdin is not None
        mid = self._id
        self._id += 1
        fut: Future = Future()
        with self._lock:
            self._pending[mid] = fut
        self._proc.stdin.write(_encode({"jsonrpc": "2.0", "id": mid, "method": method, "params": params or {}}))
        self._proc.stdin.flush()
        return mid

    def request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self._ensure_started()
        mid = self._send(method, params)
        fut = self._pending.get(mid)
        if fut is None:  # pragma: no cover - 内部状态异常
            raise RuntimeError(f"MCP request {method} lost")
        try:
            return dict(fut.result(timeout=self.timeout) or {})
        except Exception as exc:
            raise RuntimeError(f"MCP request {method} failed: {exc}") from exc

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        res = self.request("tools/call", {"name": name, "arguments": arguments or {}})
        # MCP tools/call 结果形如 {"content": [{"type":"text","text":"..."}], "isError": false}
        content = res.get("content") or []
        text = ""
        for c in content:
            if isinstance(c, dict) and c.get("type") == "text":
                text += str(c.get("text") or "")
        if res.get("isError"):
            raise RuntimeError(f"MCP tool {name} error: {text}")
        return {"text": text, "raw": res}

    def list_tools(self) -> list[dict[str, Any]]:
        res = self.request("tools/list")
        return list(res.get("tools") or [])

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self._proc is not None and self._proc.stdin is not None:
                self._proc.stdin.close()
        except Exception:
            pass
        try:
            self._proc.wait(timeout=5)
        except Exception:
            try:
                self._proc.kill()
            except Exception:
                pass
        if self._reader_thread is not None:
            self._reader_thread.join(timeout=2)


class MCPServer:
    """MCP stdio server：stdin 读 JSON-RPC 行 -> handler 派 -> stdout 写响应。"""

    def __init__(self, handler: Callable[[str, dict[str, Any]], dict[str, Any]], *,
                 name: str = "haru-pet", version: str = "2.0.0"):
        self.handler = handler
        self.name = name
        self.version = version

    def _handle(self, method: str, params: dict[str, Any]) -> dict[str, Any] | None:
        if method == "initialize":
            return {
                "protocolVersion": SUPPORTED_PROTOCOL_VERSION,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": self.name, "version": self.version},
            }
        if method == "ping":
            return {}
        if method == "tools/list":
            return {"tools": [
                {"name": "get_system_status", "description": "查询团团正在看的本机运行状态（GPU / 进程 / 空闲）", "inputSchema": {"type": "object", "properties": {}}},
                {"name": "get_pet_mood", "description": "查询团团当前的心情 / 状态", "inputSchema": {"type": "object", "properties": {}}},
                {"name": "haru_say", "description": "让团团说一句话（例如任务完成、出错了）", "inputSchema": {"type": "object", "properties": {"text": {"type": "string", "description": "要说的中文句子"}, "kind": {"type": "string", "description": "情绪/情境类型，如 idle_long / gpu_hot / agent_say"}}}},
            ]}
        if method == "tools/call":
            name = str((params or {}).get("name") or "")
            args = dict(params or {}).get("arguments") or {}
            try:
                result = self.handler(name, args)
            except Exception as exc:  # handler 崩溃不能带死整个 MCP 连接
                return {"content": [{"type": "text", "text": json.dumps({"ok": False, "error": str(exc)})}], "isError": True}
            if result is None:
                return {"content": [{"type": "text", "text": f"tool {name} 未实现"}], "isError": True}
            return {"content": [{"type": "text", "text": json.dumps(result, ensure_ascii=False)}], "isError": False}
        # 未列出的能力一律安静返回 null -> 对应错误
        return None

    def serve(self) -> int:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            method = str(msg.get("method") or "")
            mid = msg.get("id")
            if mid is None:
                # notification（如 notifications/initialized）直接忽略
                continue
            try:
                result = self._handle(method, msg.get("params") or {})
            except Exception as exc:
                result = {"content": [{"type": "text", "text": json.dumps({"ok": False, "error": str(exc)})}], "isError": True}
            resp = {"jsonrpc": "2.0", "id": mid, "result": result if result is not None else {}}
            sys.stdout.write(_encode(resp))
            sys.stdout.flush()
        return 0


def run_mcp_server(handler: Callable[[str, dict[str, Any]], dict[str, Any]], **kwargs) -> int:
    """脚本入口：``python -m pet.mcp_server``。"""
    srv = MCPServer(handler, **kwargs)
    return srv.serve()
