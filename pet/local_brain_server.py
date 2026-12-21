# -*- coding: utf-8 -*-
"""本地模型 MCP server：把 MiniCPM5-1B 暴露成一个 stdio MCP server。

用途（老大要的「接到本地模型上，不走云端 API」）：
    Haru 当 MCP client（MCPClient）spawn 这个进程，调用 tools/call 让本地模型出话。
    全程本地推理，不出网、不占 122B 的显存。

为什么单独一个进程（而不是塞进 main.py）：
1. 显存互斥：122B 起来后 4090D 只剩 ~5GB，本模型再挤进去就是自杀式分配。
2. 崩溃隔离：本地模型炸了只带崩这个子进程，桌宠的 122B 会话不受影响。
3. MCPClient 是同步阻塞的（fut.result(timeout=30)），推理必须离开桌宠主循环。

协议：MCP stdio（单行 JSON + 换行分隔），跟 pet/mcp_protocol.py 的 MCPServer 完全一致。
所以这个 server 可以被任何标准 MCP client 接上，不只是 Haru。

用法：
    python -m pet.local_brain_server --model D:\\hf_models\\MiniCPM5-1B

工具：
    think   给一个情境，让模型用秋裤的口吻说一句中文短句
    chat    自由对话（多轮，带 system 提示）

依赖：transformers（已有 5.26.0）+ torch（已有 2.8.0+cu128）。
MiniCPM5-1B 的 config.json 是 architectures=["LlamaForCausalLM"]，
所以 **不需要 trust_remote_code**，也不需要 llama.cpp 二进制。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from pet.mcp_protocol import SUPPORTED_PROTOCOL_VERSION  # noqa: E402


DEFAULT_MODEL = r"D:\\hf_models\\MiniCPM5-1B"

# 秋裤的口吻提示。刻意短：base 模型会把长提示逐字背出来。
PERSONA_PROMPT = "".join((
    "你是「秋裤」，住在老大电脑里的小伙伴。你软乎乎、慢半拍、有点小淘气，",
    "但脑子清楚。你说话轻、软、慢，像还没完全睡醒。",
    "你常常刚想到什么就随口说一句，说完就安静下来等老大接话。",
    "只说一句中文短话，不要解释，不要复述问题，不要用引号，不要超过40个字。"
))

# 中文引号 + 直引号 + 英文撇号（撇号用 chr(39) 免得在脚本里转义）
QUOTE_CHARS = ("\u201c", "\u201d", "\u2018", "\u2019", chr(34), chr(39))


# 军师提示：产出的是「料」（老大最近在聊什么），不是台词。
# 台词给「照说」通道念，料给提示词读，两者的受众不一样。
ADVISE_PROMPT = "".join((
    "你在给一个桌宠当参谋。桌宠说话很浅，你想帮她把话题往深里带。",
    "看下面的对话，用一句不超过30字的中文白话，说出老大最近在聊什么、他在意什么。",
    "像写一条事实（例如「老大今天在调桌宠，老是起不来，挺在意的」）。",
    "不要写台词、不要写引号、不要写建议、不要写问题、不要超过30个字。"
))


class LocalModel:
    """MiniCPM5-1B 的懒加载包装（加载一次，线程安全复用）。"""

    def __init__(self, model_path: str, *, device: str = "auto",
                 dtype: str = "auto", max_new_tokens: int = 48):
        self.model_path = model_path
        self.device = device
        self.dtype = dtype
        self.max_new_tokens = max_new_tokens
        self._model = None
        self._tokenizer = None
        self._lock = threading.Lock()

    # -- 加载 -------------------------------------------------------------
    def _resolve_device(self) -> str:
        if self.device != "auto":
            return self.device
        try:
            import torch
            if torch.cuda.is_available():
                # 只在显存确实宽裕时用 GPU；否则留在 CPU 上跑，别把 122B 挤死。
                free, total = torch.cuda.mem_get_info()
                need = 3 * 1024 ** 3
                if free >= need:
                    return "cuda"
        except Exception:
            pass
        return "cpu"

    def _resolve_dtype(self, device: str):
        import torch
        if self.dtype != "auto":
            return getattr(torch, self.dtype)
        return torch.bfloat16 if device == "cuda" else torch.float32

    def load(self):
        """加载模型。返回 (model, tokenizer)。线程安全。"""
        with self._lock:
            if self._model is not None:
                return self._model, self._tokenizer
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            device = self._resolve_device()
            dtype = self._resolve_dtype(device)
            print("[local-brain] 加载模型 %s（device=%s dtype=%s）..." % (
                self.model_path, device, dtype), file=sys.stderr, flush=True)

            tok = AutoTokenizer.from_pretrained(self.model_path)
            model = AutoModelForCausalLM.from_pretrained(
                self.model_path,
                dtype=dtype,
                low_cpu_mem_usage=True,
            )
            model = model.to(device)
            model.eval()
            self._model = model
            self._tokenizer = tok
            print("[local-brain] 加载完成", file=sys.stderr, flush=True)
            return model, tok

    # -- 生成 -------------------------------------------------------------
    def generate(self, messages, *, max_new_tokens=None,
                 temperature: float = 0.9, top_p: float = 0.95) -> str:
        import torch

        model, tok = self.load()
        if max_new_tokens is None:
            max_new_tokens = self.max_new_tokens

        # MiniCPM5 默认是 Think 模式：<think> 块会吃掉几十个 token，
        # 台词一句都吐不出来。桌宠要的是「随口一句」，所以显式关掉思考。
        # chat_template.jinja 支持 enable_thinking=False（预填空 <think></think>）。
        try:
            text = tok.apply_chat_template(messages, tokenize=False,
                                           add_generation_prompt=True,
                                           enable_thinking=False)
        except TypeError:
            text = tok.apply_chat_template(messages, tokenize=False,
                                           add_generation_prompt=True)
        inputs = tok(text, return_tensors="pt")
        device = next(model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}

        gen_kwargs = dict(max_new_tokens=max_new_tokens,
                          do_sample=temperature > 0.01,
                          pad_token_id=tok.pad_token_id or tok.eos_token_id)
        if gen_kwargs["do_sample"]:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = top_p

        with torch.no_grad():
            out = model.generate(**inputs, **gen_kwargs)
        new_tokens = out[0][inputs["input_ids"].shape[1]:]
        reply = tok.decode(new_tokens, skip_special_tokens=True)
        return reply.strip()


def clean_line(text: str, *, max_chars: int = 40) -> str:
    """把模型输出收拾成一句能直接念的中文短句。"""
    if not text:
        return ""
    s = text.strip()
    # 去掉常见前缀：「秋裤：」「助手：」等
    for pre in ("\u79cb\u88e4\uff1a", "\u79cb\u88e4:", "\u52a9\u624b\uff1a",
                 "\u52a9\u624b:", "AI\uff1a", "AI:"):
        if s.startswith(pre):
            s = s[len(pre):].strip()
    # <think> 块（Think 模式）整个丢掉
    if "<think>" in s and "</think>" in s:
        s = s.split("</think>", 1)[1].strip()
    elif s.startswith("<think>"):
        return ""
    # 去掉 markdown 残留和引号包裹
    s = s.strip().strip("*").strip()
    if len(s) >= 2 and s[0] in QUOTE_CHARS and s[-1] in QUOTE_CHARS:
        s = s[1:-1].strip()
    # 只取第一句
    for mark in ("\u3002", "\uff01", "\uff1f", "!", "?", "\u2026", "\n"):
        idx = s.find(mark)
        if idx > 0:
            s = s[: idx + 1]
            break
    s = " ".join(s.split())
    if len(s) > max_chars:
        s = s[:max_chars].rstrip("\uff0c,\u3001 ") + "\u3002"
    return s


class LocalBrainServer:
    """MCP stdio server：把本地模型的推理暴露成 MCP 工具。"""

    def __init__(self, model_path: str, *, device: str = "auto",
                 max_new_tokens: int = 48):
        self.model = LocalModel(model_path, device=device,
                                 max_new_tokens=max_new_tokens)

    # -- 工具实现 ---------------------------------------------------------
    def tool_think(self, args: dict) -> dict:
        """给一个情境，让本地模型说一句秋裤风格的中文短句。"""
        situation = str(args.get("situation") or args.get("detail") or "").strip()
        if not situation:
            return {"ok": False, "error": "empty situation"}
        persona = str(args.get("persona") or "").strip()
        sys_prompt = PERSONA_PROMPT + ("\n" + persona if persona else "")
        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": "\u53d1\u751f\u4e86\u8fd9\u4ef6\u4e8b\uff1a%s\n\u4f60\u968f\u53e3\u8bf4\u4e00\u53e5\u3002" % situation},
        ]
        raw = self.model.generate(messages)
        line = clean_line(raw)
        if not line:
            return {"ok": False, "error": "empty generation", "raw": raw[:200]}
        return {"ok": True, "text": line, "raw": raw[:400]}

    def tool_advise(self, args: dict) -> dict:
        """军师：给一段对话，产出一句「老大最近在聊什么」。

        这句话不进嘴（不进音频），只进提示词（当料）。
        """
        history = str(args.get("history") or "").strip()
        if not history:
            return {"ok": False, "error": "empty history"}
        messages = [
            {"role": "system", "content": ADVISE_PROMPT},
            {"role": "user", "content": history},
        ]
        raw = self.model.generate(messages, max_new_tokens=64, temperature=0.6)
        line = clean_line(raw, max_chars=60)
        if not line:
            return {"ok": False, "error": "empty generation", "raw": raw[:200]}
        return {"ok": True, "text": line, "raw": raw[:400]}

    def tool_chat(self, args: dict) -> dict:
        """自由对话（可选多轮 history）。"""
        message = str(args.get("message") or "").strip()
        if not message:
            return {"ok": False, "error": "empty message"}
        messages = [{"role": "system", "content": PERSONA_PROMPT}]
        hist = args.get("history") or []
        if isinstance(hist, list):
            for h in hist:
                if isinstance(h, dict) and h.get("role") in ("user", "assistant"):
                    messages.append({"role": h["role"],
                                    "content": str(h.get("content") or "")})
        messages.append({"role": "user", "content": message})
        raw = self.model.generate(messages,
                                  max_new_tokens=int(args.get("max_tokens") or 96))
        return {"ok": True, "text": clean_line(raw, max_chars=120), "raw": raw[:400]}

    # -- MCP 协议 ---------------------------------------------------------
    def tool_list(self) -> list:
        return [
            {"name": "think",
             "description": "\u7ed9\u4e00\u4e2a\u60c5\u5883\uff0c\u8ba9\u672c\u5730\u6a21\u578b\u4ee5\u79cb\u88e4\u53e3\u543b\u8bf4\u4e00\u53e5\u4e2d\u6587\u77ed\u53e5",
             "inputSchema": {"type": "object", "properties": {
                "situation": {"type": "string", "description": "\u53d1\u751f\u4e86\u4ec0\u4e48"},
                "persona": {"type": "string", "description": "\u53ef\u9009\u7684\u8bed\u6c14\u8865\u5145"},
             }}},
            {"name": "advise",
             "description": "给一段对话，用一句白话说出老大最近在聊什么（给提示词用）",
             "inputSchema": {"type": "object", "properties": {
                "history": {"type": "string", "description": "最近几轮对话"},
             }}},
            {"name": "chat",
             "description": "\u548c\u672c\u5730\u6a21\u578b\u81ea\u7531\u5bf9\u8bdd\uff08\u53ef\u9009 history\uff09",
             "inputSchema": {"type": "object", "properties": {
                "message": {"type": "string", "description": "\u8981\u95ee\u7684\u8bdd"},
                "history": {"type": "array", "items": {"type": "object"}},
                "max_tokens": {"type": "integer"},
             }}},
        ]

    def call_tool(self, name: str, args: dict):
        if name == "think":
            return self.tool_think(args or {})
        if name == "advise":
            return self.tool_advise(args or {})
        if name == "chat":
            return self.tool_chat(args or {})
        return None

    def handle(self, method: str, params: dict):
        if method == "initialize":
            return {"protocolVersion": SUPPORTED_PROTOCOL_VERSION,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": "haru-local-brain", "version": "1.0.0"}}
        if method == "ping":
            return {}
        if method == "tools/list":
            return {"tools": self.tool_list()}
        if method == "tools/call":
            p = params or {}
            try:
                res = self.call_tool(str(p.get("name") or ""),
                                     dict(p.get("arguments") or {}))
            except Exception as exc:
                return {"content": [{"type": "text", "text": json.dumps(
                    {"ok": False, "error": str(exc)}, ensure_ascii=False)}],
                    "isError": True}
            if res is None:
                return {"content": [{"type": "text",
                    "text": "tool %s \u672a\u5b9e\u73b0" % p.get("name")}], "isError": True}
            return {"content": [{"type": "text",
                "text": json.dumps(res, ensure_ascii=False)}], "isError": False}
        return None

    def serve(self) -> int:
        """stdio 主循环：读一行 JSON-RPC -> 处理 -> 写一行 JSON-RPC。"""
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
                continue          # notification，忽略
            try:
                result = self.handle(method, msg.get("params") or {})
            except Exception as exc:
                result = {"content": [{"type": "text", "text": json.dumps(
                    {"ok": False, "error": str(exc)}, ensure_ascii=False)}],
                    "isError": True}
            resp = {"jsonrpc": "2.0", "id": mid,
                    "result": result if result is not None else {}}
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()
        return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Haru 本地模型 MCP server")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="\u6a21\u578b\u76ee\u5f55")
    ap.add_argument("--device", default="auto",
                    choices=["auto", "cpu", "cuda"], help="\u63a8\u7406\u8bbe\u5907")
    ap.add_argument("--max-new-tokens", type=int, default=48)
    args = ap.parse_args(argv)

    if not os.path.isdir(args.model):
        print("[local-brain] \u6a21\u578b\u76ee\u5f55\u4e0d\u5b58\u5728\uff1a%s" % args.model,
              file=sys.stderr, flush=True)
        return 2
    srv = LocalBrainServer(args.model, device=args.device,
                           max_new_tokens=args.max_new_tokens)
    return srv.serve()


if __name__ == "__main__":
    raise SystemExit(main())
