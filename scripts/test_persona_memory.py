# -*- coding: utf-8 -*-
"""回归：人设长期记忆（条数上限 / 取前 N 条 / 注入形态 / 页面提示）。

    .venv-clean\Scripts\python.exe scripts\test_persona_memory.py
"""
import json
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from pet.card import _persona_memory_paragraph, build_system_prompt
from pet.memory import PERSONA_MAX_ITEMS, MemoryStore

FAILED = []


def check(cond, msg):
    if cond:
        print("  [OK]   %s" % msg)
    else:
        print("  [FAIL] %s" % msg)
        FAILED.append(msg)


def tmp_store():
    d = tempfile.mkdtemp(prefix="haru_persona_")
    p = os.path.join(d, "memory.jsonl")
    with open(p, "w", encoding="utf-8") as f:
        f.write(json.dumps({"ts": 1.0, "type": "fact", "text": "老大在做桌宠"},
                           ensure_ascii=False) + "\n")
        f.write(json.dumps({"ts": 2.0, "type": "turn", "speaker": "user",
                            "text": "你好"}, ensure_ascii=False) + "\n")
    return MemoryStore(p)


print("[1] 上限常量")
check(isinstance(PERSONA_MAX_ITEMS, int) and PERSONA_MAX_ITEMS > 0,
      "PERSONA_MAX_ITEMS 有值：%d" % PERSONA_MAX_ITEMS)

print("[2] 取前 N 条（页面上靠前的优先）")
ms = tmp_store()
items = ["条目%02d" % i for i in range(1, 21)]
n = ms.set_persona_items(items)
check(n == 20, "写入了 20 条（实际 %d）" % n)
got = ms.persona_items()
check(got == items, "存储层原样保留 20 条、顺序不变")
block = ms.persona_block()
lines = block.splitlines()
check(len(lines) == PERSONA_MAX_ITEMS,
      "persona_block 只注入 %d 条（实际 %d）" % (PERSONA_MAX_ITEMS, len(lines)))
check(lines[0] == "条目01", "注入的是**最前面**那条（%s）" % lines[0])
check("条目13" not in block and "条目20" not in block,
      "超出上限的条目不会进提示词")
check(ms.persona_block(max_items=3).splitlines()
      == ["条目01", "条目02", "条目03"], "max_items 可以显式指定")

print("[3] 原子替换：别的记录不丢")
ms2 = tmp_store()
ms2.set_persona_items(["只有一条"])
with open(ms2.path, encoding="utf-8") as f:
    raw = f.read()
check('"type": "fact"' in raw, "事实卡还在")
check('"type": "turn"' in raw, "对话记录还在")
check(raw.count('"type": "persona"') == 1, "旧的 persona 行被替换掉了（只留 1 条）")

print("[4] 注入形态是白话，不是清单")
para = _persona_memory_paragraph("老大是做配音的\n她说话带点俏皮")
check(para.startswith("老大一直记着这些事："), "有引导句：%r" % para[:20])
check("；" in para and "- " not in para, "用分号连接，没有 - 列表符")
check(para.endswith("你说话要一直记得这些。"), "有收尾叮嘱")
check("\n" not in para, "整段是一行白话")

print("[5] 提示词里确实带上、且排在最后")
p = build_system_prompt(history_mode="facts", persona_memory="老大是做配音的")
check("老大一直记着这些事" in p, "提示词里有人设长期记忆段")
check(p.rstrip().endswith("你说话要一直记得这些。"), "这段排在提示词最后")
p0 = build_system_prompt(history_mode="facts")
check("老大一直记着这些事" not in p0, "不传就整段不出现")

print("[6] 页面写明了上限")
with open(os.path.join(ROOT, "ui", "persona-memory.html"), encoding="utf-8") as f:
    html = f.read()
check("max_items" in html, "页面从后端读上限（不写死数字）")
check("不会生效" in html, "超出的条目会标出来")
check("updateCount" in html, "页面有生效条数提示")

print("[7] API 会把上限告诉页面")
with open(os.path.join(ROOT, "ui_server.py"), encoding="utf-8") as f:
    srv = f.read()
check("max_items" in srv, "/persona-memory 的响应里带 max_items")

print("")
if FAILED:
    print("[FAIL] %d 项没过：" % len(FAILED))
    for m in FAILED:
        print("   - %s" % m)
    sys.exit(1)
print("[PASS] 人设长期记忆：全部通过")
