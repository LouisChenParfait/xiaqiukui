"""清洗记忆文件：把跑飞的发言从 memory.jsonl 里去掉。

背景（2026-12-07 真机事故）

122B 是 base 模型，提示词里的对话原话会被它**逐字抄出来**。
模型跑飞时输出「诋毁你好」「嘿嘿嘿嘿」，这些原样进了 memory.jsonl，
下一轮又被读回提示词，于是闭环：跑飞 -> 写进记忆 -> 复读 -> 更糟。

事故当天 memory.jsonl 里 197 条发言全是胡话。
本脚本按 pet/sanitize.py 的规则过滤：跑飞的、太短的都丢掉，
事实卡（type=fact）永远保留。

用法：
    python scripts/clean_memory.py --dry-run     # 只看会删多少
    python scripts/clean_memory.py               # 真删（先自动备份）
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pet.sanitize import explain, is_gibberish


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--memory", default=str(ROOT / "pet" / "memory.jsonl"))
    ap.add_argument("--dry-run", action="store_true", help="只看会删多少，不改文件")
    args = ap.parse_args()

    path = Path(args.memory)
    if not path.is_file():
        print("没有记忆文件：%s" % path)
        return 0

    keep: list[str] = []
    drop: list[str] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
            except json.JSONDecodeError:
                drop.append(s)
                continue
            if not isinstance(rec, dict):
                drop.append(s)
                continue
            if rec.get("type") == "fact":
                keep.append(s)
                continue
            text = str(rec.get("text") or "").strip()
            if not text or is_gibberish(text):
                drop.append(s)
                continue
            keep.append(s)

    print("总行数 %d -> 保留 %d，删除 %d" % (len(keep) + len(drop), len(keep), len(drop)))
    for s in drop[:5]:
        try:
            rec = json.loads(s)
            print("  删: %r  (%s)" % (str(rec.get("text") or "")[:40], explain(str(rec.get("text") or ""))))
        except Exception:
            print("  删: %r" % s[:60])
    if len(drop) > 5:
        print("  ... 还有 %d 条" % (len(drop) - 5))

    if args.dry_run:
        print("（--dry-run，没有改文件）")
        return 0

    backup = path.with_name(path.stem + "_backup_20261207.jsonl")
    shutil.copy2(str(path), str(backup))
    print("已备份：%s" % backup)
    with path.open("w", encoding="utf-8") as f:
        for s in keep:
            f.write(s + "\n")
    print("已写回：%s（%d 行）" % (path, len(keep)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
