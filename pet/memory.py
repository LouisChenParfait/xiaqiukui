"""记忆系统 v2：短期对话 + 长期事实 + 滚动摘要。

v1 的三个硬伤（用户实测：没有记忆）

1. 存的是碎片。v1 在每个有文本的帧上 memory.append("pet", spoken)，
   于是记忆文件里全是「我刚」「我刚才」「我刚才想」这种半句话。
2. 只存一半。v1 只记团团的发言，老大说了什么从来没存过。
3. 写盘时截断。v1 的 _flush() 只写最近 max_recent（60）条，
   文件永远不超过 60 行——根本没有「长期记忆」这回事。

v2 改成：

- 按轮记：一轮话结束才记一条完整发言（不是每帧一条）。
- 双向记：老大的发言也记（ASR 转写；没有 ASR 时记 VAD 段）。
- 追加写：JSONL 只追加不截断；超过体积上限时丢弃最老的，但永远保留事实卡。
- 事实卡：type="fact" 的记录，长期有效，用来注入角色卡。

存储格式（pet/memory.jsonl，可用 HARU_MEMORY 环境变量覆盖）：

    {"ts": 1730000000.0, "type": "turn", "speaker": "user", "text": "今天在调桌宠"}
    {"ts": 1730000001.0, "type": "fact", "text": "老大叫老大"}
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any

from .sanitize import is_gibberish, worth_remembering

SPEAKER_LABEL = {"pet": "团团", "user": "老大", "agent": "外面的 agent"}
USER_LABEL = "老大"      # 老大想让它换个称呼时改这里（配合 --user-name）

# 常见的事实句式，规则抽取（不依赖 LLM，零延迟）。
_FACT_PATTERNS = (
    re.compile(r"我(?:的名字)?叫(?P<v>[\u4e00-\u9fa5A-Za-z0-9_]{1,12})"),
    re.compile(r"我是(?P<v>[\u4e00-\u9fa5A-Za-z0-9_ ]{2,20}?)(?:[，,。.！!？?]|今天|现在|$)"),
    re.compile(r"我(?:在)?(?:正在)?(?:做|写|搞|开发)(?P<v>[\u4e00-\u9fa5A-Za-z0-9_ ]{2,24}?)(?:[，,。.！!？?]|项目|工具|$)"),
    re.compile(r"我(?:很)?喜欢(?P<v>[\u4e00-\u9fa5A-Za-z0-9_ ]{1,16}?)(?:[，,。.！!？?]|呀|啊|哦|$)"),
    re.compile(r"我(?:住在|在)(?P<v>[\u4e00-\u9fa5A-Za-z0-9_ ]{2,20}?)(?:[，,。.！!？?]|工作|生活|$)"),
)


def default_memory_path() -> Path:
    env = os.environ.get("HARU_MEMORY", "").strip()
    if env:
        return Path(env)
    return Path(__file__).resolve().parent / "memory.jsonl"


def extract_facts(text: str) -> list[str]:
    """从老大说的话里抽事实（规则抽取，抽不到不硬凑）。"""
    text = (text or "").strip()
    if not text or len(text) > 120:
        return []
    out: list[str] = []
    for pat in _FACT_PATTERNS:
        m = pat.search(text)
        if not m:
            continue
        val = (m.group("v") or "").strip()
        if not val or len(val) > 20:
            continue
        fact = "老大" + text[: m.start()] + val
        fact = re.sub(r"\s+", "", fact)
        if 4 <= len(fact) <= 40:
            out.append(fact)
        break
    return out


class MemoryStore:
    """追加式分层记忆。"""

    def __init__(self, path: str | Path | None = None, *, max_recent: int = 12,
                 max_bytes: int = 4 * 1024 * 1024):
        self.path = Path(path) if path is not None else default_memory_path()
        self.max_recent = max(1, int(max_recent))
        self.max_bytes = max_bytes
        self._buffer: list[dict[str, Any]] = []
        self._loaded = False
        self.skipped: list[tuple[str, str]] = []   # 被净化挡下的发言（诊断用）
        self._load()

    # ------------------------------------------------------------- 内部
    def _load(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        try:
            if not self.path.exists():
                return
            with self.path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(rec, dict):
                        self._buffer.append(rec)
        except Exception:
            self._buffer = []

    def _flush(self) -> None:
        """追加写。文件太大时丢最老的记录，但永远保留事实卡。"""
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                for rec in self._buffer:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            self._buffer.clear()
            self._trim_file()
        except Exception:
            # 写盘失败不能阻塞对话
            self._buffer.clear()

    def _trim_file(self) -> None:
        try:
            if not self.path.exists() or self.path.stat().st_size <= self.max_bytes:
                return
            lines = self.path.read_text(encoding="utf-8").splitlines()
            facts = [ln for ln in lines if '"type": "fact"' in ln]
            turns = [ln for ln in lines if '"type": "fact"' not in ln]
            keep = turns[-max(self.max_recent * 8, 200):]
            self.path.write_text("\n".join(facts + keep) + "\n", encoding="utf-8")
        except Exception:
            pass

    # ------------------------------------------------------------- 写
    def append(self, speaker: str, text: str, **meta: Any) -> dict[str, Any]:
        """记一条发言（按轮调用，不是按帧）。

        跑飞的发言不进记忆。原因（真机事故 2026-12-07）：
        模型跑飞时输出「诋毁你好」「嘿嘿嘿嘿」，这里原样写进 memory.jsonl，
        下一轮又被读回提示词（你回了一句「…」），base 模型**逐字复读** ——
        于是「跑飞 -> 写进记忆 -> 复读 -> 再写进记忆」闭环，越滚越坏
        （实测 memory.jsonl 里 197 条全是胡话）。
        净化规则见 pet/sanitize.py。
        """
        text = (text or "").strip()
        if not text:
            return {}
        recent = [str(r.get("text") or "") for r in self.turns(6)
                  if r.get("speaker") == speaker]
        if not worth_remembering(text, recent):
            self.skipped.append((speaker, text))
            return {}
        rec: dict[str, Any] = {
            "ts": time.time(),
            "type": "turn",
            "speaker": speaker,
            "text": text,
        }
        rec.update({k: v for k, v in meta.items() if v is not None})
        self._buffer.append(rec)
        self._flush()
        # 老大说的话顺手抽事实
        if speaker == "user":
            for fact in extract_facts(text):
                self.add_fact(fact)
        return rec

    def add_fact(self, text: str) -> None:
        """加一条长期事实（去重）。"""
        text = (text or "").strip()
        if not text:
            return
        for f in self.facts():
            if f == text or (len(f) > 6 and (f in text or text in f)):
                return
        self._buffer.append({"ts": time.time(), "type": "fact", "text": text})
        self._flush()

    # ------------------------------------------------------------- 读
    def _all(self) -> list[dict[str, Any]]:
        """重新读一遍文件（跨进程也能看到别人写的记忆）。"""
        self._load()
        recs: list[dict[str, Any]] = []
        try:
            if self.path.exists():
                with self.path.open("r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            rec = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if isinstance(rec, dict):
                            recs.append(rec)
        except Exception:
            recs = list(self._buffer)
        self._buffer = []
        return recs

    def facts(self) -> list[str]:
        return [str(r.get("text") or "") for r in self._all()
                if r.get("type") == "fact" and r.get("text")]

    def turns(self, n: int | None = None) -> list[dict[str, Any]]:
        out = [r for r in self._all() if r.get("type") == "turn"]
        if n is not None:
            out = out[-max(0, int(n)):]
        return out

    def recent(self, n: int = 20) -> list[dict[str, Any]]:
        """兼容 v1 接口：返回最近若干条（按轮）。"""
        return self.turns(n)

    def history_block(self, max_turns: int | None = None) -> str:
        """最近对话，转成注入角色卡的文本。

        读出来时再滤一遍跑飞的句子：磁盘上的老文件可能已经存着胡话
        （事故当天有 197 条），光靠写入端拦不住已经落盘的东西。
        """
        n = self.max_recent if max_turns is None else max_turns
        lines: list[str] = []
        for r in self.turns(n):
            speaker = SPEAKER_LABEL.get(str(r.get("speaker")), "小家伙")
            text = str(r.get("text") or "").strip()
            if not text or is_gibberish(text):
                continue
            lines.append(f"{speaker}：{text}")
        return "\n".join(lines)

    def facts_block(self, max_facts: int = 8) -> str:
        facts = self.facts()[-max(0, max_facts):]
        return "\n".join(f"- {f}" for f in facts)

    def summary(self, max_turns: int = 6) -> str:
        """兼容 v1 接口：等价于 history_block。"""
        return self.history_block(max_turns)

    def clear(self) -> None:
        try:
            self.path.unlink(missing_ok=True)
        except Exception:
            pass
        self._buffer = []


if __name__ == "__main__":
    ms = MemoryStore()
    print("memory path:", ms.path)
    print("facts:", ms.facts())
    print("history:", ms.history_block(5))
