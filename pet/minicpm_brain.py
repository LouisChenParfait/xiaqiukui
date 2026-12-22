# -*- coding: utf-8 -*-
"""文本大脑：用 MiniCPM5-1B（指令小模型）给桌宠当「脑子」。

为什么要有它（方案 B：瘦身）
---------------------------
Haru-4B 是原生双工语音模型：权重 9.8GB，自己的音频编解码器，一帧 133ms
的音频进、文本/音频帧出。MiniCPM5-1B 只要 2.0GB，但它是**纯文本**指令
模型：听不到声音，也不会自己吐语音帧。所以这里补两件事：

  听：Dialogue 的离线 ASR 把老大说的话转成文字，经 hear_user_text() 送进来
  说：在后台线程里生成一两句台词，按句切成几块，由 step() 每帧吐一块
      （音色照旧交给 TTS 嗓子层，CosyVoice）

对 Dialogue 来说它和 Haru 后端长得一样：
  - open(prompt, reference=..., speak_first=...) 记下 system 提示、清空上下文
  - start() 返回一个静音帧；step() 每帧返回 Frame（有字给字、没字给静音）
  - 有台词的帧带 3200 点零音频 + token=1：SpeechGate 按 token 判「在说话」，
    门控/轮次/气泡/TTS 全都照旧。零音频不进喇叭（TTS 模式本来就只念文字），
    每轮最多吐 MAX_CHUNKS(6) 帧文字，撞不上对话主管「只吐字不出声」的判据
    （那个判据要求 ≥8 个出字帧）。
  - 「照说这一句」（/say、MCP haru_say）：open() 的提示里写着
    「原样说出来：\n「台词」」——直接吐那一句，不经过模型。
"""

from __future__ import annotations

import re
import threading
import time
from collections import deque

import numpy as np

from .backend import BaseBackend, Frame
from .player import SpeechGate
from .utterance import split_sentences

FRAME_SAMPLES = 3200     # 133ms @ 24kHz，跟 Dialogue 的一帧对齐
MAX_CHUNKS = 6           # 一轮最多吐几帧文字（上限压在 6，避开 ≥8 帧的「只吐字不出声」判据）
MAX_CHARS = 60           # 清理后最多留多少字（提示规则写 40，放一点余量）
MAX_HISTORY_TURNS = 6    # 带几条历史消息（user + assistant 各算一条）

_FORCED_RE = re.compile(r"原样说出来[:：]\s*\n?\s*「(.+?)」", re.S)
_NAME_PREFIX_RE = re.compile(r"^(?:秋裤|小秋裤|你|assistant|AI|助手)\s*[:：]\s*", re.I)
_PAREN_RE = re.compile(r"[（(][^（()）]*[)）]")
_BULLET_RE = re.compile(r"^\s*(?:[-*•]|\d+[.、)）])\s*")
# 表情符号/杂符号：1B 爱在句尾带个 emoji，TTS 念到容易出怪声，清掉
_EMOJI_RE = re.compile(
    "[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F\u200D\u20E3]")


def clean_line(raw: str, max_chars: int = MAX_CHARS) -> str:
    """模型输出 -> 一句能直接念的中文口语。"""
    if not raw:
        return ""
    s = str(raw).strip()
    # Think 模式：只要 </think> 之后的部分（正常我们在模板里关掉了思考）
    if "</think>" in s:
        s = s.split("</think>")[-1].strip()
    elif "<think>" in s:
        return ""
    # 只取第一行（防列点/多段小作文）
    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    if not lines:
        return ""
    s = lines[0]
    s = _BULLET_RE.sub("", s)
    s = _NAME_PREFIX_RE.sub("", s)
    s = s.replace("**", "").replace("*", "").strip()
    # 整句被引号包着就剥掉
    if len(s) >= 2 and s[0] in "\u201c\u201d\"'" and s[-1] in "\u201c\u201d\"'" and s[0] != s[-1]:
        s = s[1:-1].strip()
    # 括号旁白/动作描写：去掉（整条都是旁白就返回空，不念）
    s = _PAREN_RE.sub("", s).strip()
    s = _EMOJI_RE.sub("", s).strip()
    if not s:
        return ""
    # 最多留两句
    parts = [p.strip() for p in split_sentences(s) if p.strip()]
    if parts:
        s = "".join(parts[:2]).strip()
    s = " ".join(s.split())
    if len(s) > max_chars:
        s = s[:max_chars].rstrip("，、,. \u2026") + "\u3002"
    return s


class MiniCPMBackend(BaseBackend):
    """MiniCPM5-1B 文本大脑后端。"""

    name = "minicpm"
    prompt_style = "chat"   # Dialogue 看到它就用 build_chat_prompt（指令模型版提示）

    def __init__(self, model_path: str = "", device: str = "auto", *,
                 temperature: float = 0.5, top_p: float = 0.9,
                 max_new_tokens: int = 64, seed: int = 42,
                 repetition_penalty: float = 1.1, **_ignored) -> None:
        super().__init__(None, seed=seed, temperature=temperature, top_p=top_p)
        self.model_path = str(model_path or "")
        self.device = str(device or "auto")
        self.top_p = float(top_p)
        self.max_new_tokens = int(max_new_tokens)
        # 1B 带历史时爱原样复读上一句（会被 Dialogue 的去重丢掉，整轮没声音）；
        # 1.1 的重复惩罚实测能把复读压下去，又不至于跑偏（1.25 就开始胡说）
        self.repetition_penalty = float(repetition_penalty)
        self._torch = None
        self._tok = None
        self._model = None
        self._dev = "cpu"
        self._load_lock = threading.Lock()
        self._gen_lock = threading.Lock()
        self._q_lock = threading.Lock()
        self._queue: deque = deque()
        self._sys_prompt = ""
        self._history: list[tuple[str, str]] = []
        self._gen_id = 0
        self._forced = ""
        self._replies = 0

    # -- 加载 ---------------------------------------------------------------
    def _load_model(self) -> None:
        with self._load_lock:
            if self._model is not None:
                return
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            path = self.model_path
            if not path:
                from .localpaths import find_local_brain_model
                path = find_local_brain_model()
            self.model_path = path
            dev = self.device
            if dev in ("", "auto", "None"):
                dev = "cuda" if torch.cuda.is_available() else "cpu"
            if dev.startswith("cuda") and not torch.cuda.is_available():
                dev = "cpu"
            dtype = torch.bfloat16 if dev.startswith("cuda") else torch.float32
            print("[minicpm] 加载大脑：%s（device=%s dtype=%s）" % (path, dev, dtype), flush=True)
            t0 = time.time()
            tok = AutoTokenizer.from_pretrained(path)
            model = AutoModelForCausalLM.from_pretrained(
                path, dtype=dtype, low_cpu_mem_usage=True)
            model = model.to(dev).eval()
            self._torch, self._tok, self._model, self._dev = torch, tok, model, dev
            print("[minicpm] 加载完成（%.1fs）" % (time.time() - t0), flush=True)

    # -- 会话 ---------------------------------------------------------------
    def open(self, system_prompt: str, reference=None, *, speak_first: bool = True) -> None:
        self._ensure()
        self._sys_prompt = system_prompt or ""
        with self._q_lock:
            self._queue.clear()
            self._gen_id += 1
        self._history = []
        m = _FORCED_RE.search(self._sys_prompt)
        self._forced = " ".join(m.group(1).split()) if m else ""
        self.silent_tokens = frozenset()
        self.gate = SpeechGate(frozenset(), tail_frames=0)

    def start(self) -> Frame:
        if self._forced:
            line = self._forced
            self._forced = ""
            print("[minicpm] 照说：%s" % line[:40], flush=True)
            self._enqueue(line)
        return Frame(audio=None, text="", token=None, done=False)

    def step(self, user_audio) -> Frame:
        chunk = ""
        with self._q_lock:
            if self._queue:
                chunk = self._queue.popleft()
        if chunk:
            return Frame(audio=np.zeros(FRAME_SAMPLES, dtype=np.float32),
                         text=chunk, token=1, done=False)
        return Frame(audio=None, text="", token=None, done=False)

    def close(self) -> None:
        self.cancel_pending()
        self._history = []
        self._sys_prompt = ""
        self._forced = ""

    # -- 文本大脑专用 -------------------------------------------------------
    def hear_user_text(self, text: str) -> None:
        """ASR 转写出来的一句老大原话：后台生成回复（不卡主循环）。"""
        text = (text or "").strip()
        if not text or not self._sys_prompt:
            return
        with self._q_lock:
            self._gen_id += 1
            gid = self._gen_id
            self._queue.clear()
        threading.Thread(target=self._generate, args=(gid, text),
                         daemon=True, name="minicpm-gen").start()

    def cancel_pending(self) -> None:
        """打断 / 新一句进来：还没吐出去的字和正在生成的回复全部作废。"""
        with self._q_lock:
            self._gen_id += 1
            self._queue.clear()

    def _enqueue(self, line: str) -> None:
        chunks = [s.strip() for s in split_sentences(line) if s.strip()]
        if not chunks:
            return
        if len(chunks) > MAX_CHUNKS:
            chunks = chunks[:MAX_CHUNKS - 1] + ["".join(chunks[MAX_CHUNKS - 1:])]
        with self._q_lock:
            self._queue.extend(chunks)

    def _generate(self, gid: int, user_text: str) -> None:
        t0 = time.time()
        try:
            raw = self._chat_generate(user_text)
        except Exception as exc:
            print("[minicpm] 生成失败：%s" % exc, flush=True)
            return
        line = clean_line(raw)
        dt = time.time() - t0
        if not line:
            print("[minicpm] 老大「%s」-> 过滤后为空（原样 %r）"
                  % (user_text[:20], raw[:80]), flush=True)
            return
        print("[minicpm] 老大「%s」-> %s（%.2fs）" % (user_text[:20], line, dt), flush=True)
        with self._q_lock:
            if gid != self._gen_id:
                return                       # 已打断 / 新的一句进来了，这条作废
            chunks = [s.strip() for s in split_sentences(line) if s.strip()]
            if not chunks:
                return
            if len(chunks) > MAX_CHUNKS:
                chunks = chunks[:MAX_CHUNKS - 1] + ["".join(chunks[MAX_CHUNKS - 1:])]
            self._queue.extend(chunks)
            self._history.append(("user", user_text))
            self._history.append(("assistant", line))
            if len(self._history) > MAX_HISTORY_TURNS * 2:
                self._history = self._history[-MAX_HISTORY_TURNS * 2:]
            self._replies += 1

    def _chat_generate(self, user_text: str) -> str:
        torch = self._torch
        tok, model = self._tok, self._model
        with self._gen_lock:
            msgs = [{"role": "system", "content": self._sys_prompt}]
            for role, content in list(self._history):
                msgs.append({"role": role, "content": content})
            msgs.append({"role": "user", "content": user_text})
            # MiniCPM5 默认 Think 模式：<think> 会吃掉几十个 token，显式关掉
            try:
                text = tok.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True,
                    enable_thinking=False)
            except TypeError:
                text = tok.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True)
            inputs = tok(text, return_tensors="pt")
            inputs = {k: v.to(self._dev) for k, v in inputs.items()}
            kwargs = dict(max_new_tokens=self.max_new_tokens,
                          do_sample=self.temperature > 0.01,
                          pad_token_id=tok.pad_token_id or tok.eos_token_id)
            if kwargs["do_sample"]:
                kwargs["temperature"] = float(self.temperature)
                kwargs["top_p"] = float(self.top_p)
                if self.repetition_penalty and self.repetition_penalty != 1.0:
                    kwargs["repetition_penalty"] = float(self.repetition_penalty)
            with torch.no_grad():
                out = model.generate(**inputs, **kwargs)
            new = out[0][inputs["input_ids"].shape[1]:]
            return tok.decode(new, skip_special_tokens=True).strip()
