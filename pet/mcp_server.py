"""Haru 桌宠的 MCP server（stdio）：让接入 MCP 的 agent 直接让秋裤"说点什么"。

运行（agent 侧配置成 stdio server，例如 Claude Desktop / Claude Code / Cursor）：

    python -m pet.mcp_server

对外暴露的工具：
- ``get_system_status``：查询本机运行状态（GPU / git / 空闲），喂给 agent。
- ``get_pet_mood``：查询秋裤当前情绪/状态。
- ``haru_say``：让秋裤说一句话（任务完成 / 出错 / 闲聊），
  文本会 POST 到桌宠后端 ``http://127.0.0.1:8999/say``（由主进程消费并合成语音）。

后端地址默认 ``http://127.0.0.1:8999``，可用环境变量 ``HARU_MCP_BACKEND`` 覆盖。
"""

from __future__ import annotations

import argparse
import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent

BACKEND_URL = os.environ.get("HARU_MCP_BACKEND", "http://127.0.0.1:8999").rstrip("/")


def _backend_get(path: str) -> dict[str, Any]:
    try:
        with urllib.request.urlopen(f"{BACKEND_URL}{path}", timeout=5) as r:
            return json.loads(r.read().decode("utf-8"))
    except Exception:
        return {"error": "backend_unavailable", "hint": f"请先启动桌宠后端（main.py / start_chat.bat）"}


def _backend_post(path: str, payload: dict[str, Any]) -> dict[str, Any]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        f"{BACKEND_URL}{path}", data=data, method="POST",
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=10) as r:
        return json.loads(r.read().decode("utf-8"))


def default_status() -> dict[str, Any]:
    """后端不可达时的兜底状态（比如 MCP server 单独启动、没跑桌宠主程序）。"""
    return {
        "gpu": None, "gpu_detail": "", "git": None, "idle_seconds": None,
        "pet_state": "offline", "backend": "unreachable",
    }


def make_handler() -> Any:
    class Handler:
        def __call__(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
            if name == "get_system_status":
                st = _backend_get("/status")
                st.setdefault("pet_state", "idle")
                return st
            if name == "get_pet_mood":
                return _backend_get("/status").get("pet_state") or "idle"
            if name == "haru_say":
                text = str(args.get("text") or "").strip()
                kind = str(args.get("kind") or "agent_say")
                if not text:
                    return {"ok": False, "error": "empty text"}
                res = _backend_post("/say", {"text": text, "kind": kind})
                return {"ok": True, **res}
            return {"ok": False, "error": f"unknown tool: {name}"}
    return Handler()


def main() -> int:
    ap = argparse.ArgumentParser(description="Haru 桌宠 MCP server（stdio）")
    ap.add_argument("--backend", default=os.environ.get("HARU_MCP_BACKEND", "http://127.0.0.1:8999"),
                    help="桌宠后端地址")
    ap.add_argument("--name", default="haru-pet")
    ap.add_argument("--version", default="2.0.0")
    args = ap.parse_args()

    global BACKEND_URL
    BACKEND_URL = args.backend.rstrip("/")

    from pet.mcp_protocol import MCPServer
    server = MCPServer(make_handler(), name=args.name, version=args.version)
    return server.serve()


if __name__ == "__main__":
    raise SystemExit(main())
