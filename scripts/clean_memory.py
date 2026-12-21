# -*- coding: utf-8 -*-
"""清洗记忆文件：把**识别错误**产生的胡话从 memory.jsonl 里去掉。

背景
----
老大说的每一句都会走离线 ASR（faster-whisper）转成文字进记忆。
早期用 base 档，转出来的是**繁体 + 音译碎片**：

    「你個操作你什麼才來呀」「老大麻蛋牌」「老大感充裸手裸」

这些碎片会被 factify 变成**事实卡**（type=gist），再和对话原话一起
进提示词 —— 她读到就跟着念（复读）。

2026-12-07 事故后有 pet/sanitize.py 挡「模型跑飞」，
但它挡不住「ASR 识别错误」这一类：那不是复读、不是叠字，
是一堆读不通的音译碎片。

这一版按**类型**分别处理（2026-12-20）：

    type=persona  全部保留（老大手写的人设）
    type=fact     全部保留（已事实化的长期事实）
    type=gist     事实卡：删乱码，留正常的
    type=turn     对话原话：老大的话删识别错误，她的台词全留

判定（只删能确定的，宁可留错也不误杀）：

    A. 含繁体字           —— medium 档只出简体，繁体必是 base 时代产物
    B. ASR 回声           —— whisper 把 initial_prompt 念了回来
    C. 屏幕字幕音         —— 视频外放被麦克风收了进来
    D. 「老大」后没有汉字 —— 「老大3-3-4」「老大1 2 3」
    E. 结构乱码规则       —— pet/sanitize.py 的那套（叠字/复读/长串）
    F. 人工确认的音译碎片 —— 规则判不出来的（逐条看过 151 条事实卡）

用法：
    .venv-clean\Scripts\python.exe scripts\clean_memory.py --dry-run
    .venv-clean\Scripts\python.exe scripts\clean_memory.py
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pet.sanitize import (explain, has_traditional_chars, is_gibberish)

# --- 识别错误的特征 -------------------------------------------------------

# B. whisper 把 initial_prompt 念了回来（源头已在 pet/asr.py 修掉，
#    但旧记录还留在文件里）
ECHO_MARKERS = ("普通话句子",)

# C. 视频/网页的字幕音被麦克风收了进来
SUBTITLE_MARKERS = ("字幕君", "不吝点赞", "请不吝", "转发支持", "订阅转发")

# F. 规则判不出来、但人工确认是音译碎片的（2026-12-20 逐条看过全部事实卡）。
#    拿不准的一律保留 —— 宁可留错，不误杀老大真说过的话。
GIST_JUNK = {
    "老大等待您好",
    "老大麻蛋牌",
    "老大用水料遇煮一碗煎",
    "老大的天",
    "老大但凶食鸡蛋炒饭",
    "老大其轰式",
    "老大再拖开",
    "老大再接到窗",
    "老大都打碎说了",
    "老大多大碎除了",
    "老大这一段会",
    "老大那现在有点皮焰有点重",
    "老大不用去不要",
    "老大感充裸手裸",
    "老大给成硬吧",
    "老大嘅嘅",
    "老大drpc程度善良",
    "老大不懂说不懂他都得说",
    "老大所以他亲权",
    "老大刚测水",
    "老大奔潭那马小谭",
    "老大他秋裤",
    "老大没说啊,骂贫",
}

# 复读产生的垃圾事实卡（人工确认，2026-12-20）
FACT_JUNK = {
    "老大你爸爸",
}

_HAN = re.compile(r"[\u4e00-\u9fff]")


def asr_junk_reason(text: str, *, is_user: bool, is_gist: bool) -> str:
    """这段是不是 ASR 识别错误的产物？返回理由，空串 = 保留。"""
    t = (text or "").strip()
    if not t:
        return "空文本"

    # A. 繁体
    if has_traditional_chars(t):
        return "含繁体字（老 ASR 识别错误）"

    # B. 回声
    for m in ECHO_MARKERS:
        if m in t:
            return "ASR 回声「%s」" % m

    # C. 字幕音
    for m in SUBTITLE_MARKERS:
        if m in t:
            return "屏幕字幕音「%s」" % m

    # D. 「老大」后面没有汉字（事实卡固定是「老大XXX」的形式）
    if is_gist and t.startswith("老大") and not _HAN.search(t[2:]):
        return "只有数字/字母"

    # E. 结构乱码（叠字、复读、无标点长串、语气词堆）
    if is_user and is_gibberish(t, user=True):
        return explain(t, user=True)

    # F. 人工确认的音译碎片
    if is_gist and t in GIST_JUNK:
        return "人工确认的音译碎片"

    return ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--memory", default=str(ROOT / "pet" / "memory.jsonl"))
    ap.add_argument("--dry-run", action="store_true", help="只看会删多少，不改文件")
    ap.add_argument("--show", type=int, default=30, help="列出多少条将被删")
    args = ap.parse_args()

    path = Path(args.memory)
    if not path.is_file():
        print("没有记忆文件：%s" % path)
        return 0

    keep: list[str] = []
    drop: list[tuple[str, str]] = []
    by_reason: dict[str, int] = {}
    by_type: dict[str, int] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
            except json.JSONDecodeError:
                drop.append((s, "坏 JSON"))
                continue
            if not isinstance(rec, dict):
                drop.append((s, "不是对象"))
                continue

            rtype = str(rec.get("type") or "")
            text = str(rec.get("text") or "").strip()

            if rtype == "persona":
                why = ""                      # 人设：老大手写的，全留
            elif rtype == "fact":
                # 事实卡也是从老大的原话抽出来的，原话是识别错误 -> 事实卡也是
                why = asr_junk_reason(text, is_user=True, is_gist=False)
                if not why and text in FACT_JUNK:
                    why = "复读产生的垃圾事实卡"
            elif rtype == "gist":
                why = asr_junk_reason(text, is_user=True, is_gist=True)
            elif rtype == "turn":
                # 她的台词不是 ASR 的锅，全留；老大的话要查识别错误
                why = ""
                if str(rec.get("speaker")) == "user":
                    why = asr_junk_reason(text, is_user=True, is_gist=False)
            else:
                why = ""

            if why:
                drop.append((s, why))
                by_reason[why] = by_reason.get(why, 0) + 1
                by_type[rtype or "?"] = by_type.get(rtype or "?", 0) + 1
            else:
                keep.append(s)

    total = len(keep) + len(drop)
    print("总行数 %d -> 保留 %d，删除 %d" % (total, len(keep), len(drop)))
    if by_type:
        print("  按类型删除：%s" % "、".join(
            "%s %d 条" % (k, v) for k, v in sorted(by_type.items())))
    if by_reason:
        print("  按理由：")
        for why, n in sorted(by_reason.items(), key=lambda kv: -kv[1]):
            print("    %3d 条  %s" % (n, why))

    shown = 0
    for s, why in drop:
        if shown >= args.show:
            print("  ... 还有 %d 条" % (len(drop) - shown))
            break
        try:
            rec = json.loads(s)
            print("  删[%s] %r  (%s)"
                  % (rec.get("type"), str(rec.get("text") or "")[:36], why))
        except Exception:
            print("  删 %r" % s[:60])
        shown += 1

    if args.dry_run:
        print("（--dry-run，没有改文件）")
        return 0

    stamp = time.strftime("%Y%m%d_%H%M%S")
    backup = path.with_name("%s_backup_%s.jsonl" % (path.stem, stamp))
    shutil.copy2(str(path), str(backup))
    print("已备份：%s" % backup)
    with path.open("w", encoding="utf-8") as f:
        for s in keep:
            f.write(s + "\n")
    print("已写回：%s（%d 行）" % (path, len(keep)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
