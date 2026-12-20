# -*- coding: utf-8 -*-
"""ASR initial_prompt 回声剥离的回归测试。

跑法：
    .venv-clean/Scripts/python.exe scripts/test_asr_echo.py

测什么
------
1. 模型把 initial_prompt 原样吐回来时，必须剥干净
2. 回声 + 真内容混在一起时，只剥回声、留真内容
3. 正常台词（跟 prompt 无关）一个字都不能动
4. 短重合不能误伤（「普通话」3 个字、「老大说的」4 个字）
5. prompt 为空 / 文本为空的边界
6. 真机事故样本回归：那句污染记忆的话必须进不了记忆
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pet.asr import DEFAULT_INITIAL_PROMPT, strip_prompt_echo

PASS = 0
FAIL = 0


def check(name, ok, detail=""):
    global PASS, FAIL
    if ok:
        PASS += 1
        print("  ok   %s %s" % (name, detail))
    else:
        FAIL += 1
        print("  FAIL %s %s" % (name, detail))


print("[1] 纯回声剥干净")
out = strip_prompt_echo("老大说的普通话句子。", DEFAULT_INITIAL_PROMPT)
check("原样复述被剥空", out == "", "-> %r" % out)
out = strip_prompt_echo("以下是老大说的普通话句子。", DEFAULT_INITIAL_PROMPT)
check("带前缀也剥空", out == "", "-> %r" % out)

print("[2] 回声 + 真内容")
out = strip_prompt_echo("老大说的普通话句子。你刚才说的是啥？", DEFAULT_INITIAL_PROMPT)
check("回声在前只留真内容", out == "你刚才说的是啥？", "-> %r" % out)
out = strip_prompt_echo("你刚才说的是啥？老大说的普通话句子。", DEFAULT_INITIAL_PROMPT)
check("回声在后也剥", out == "你刚才说的是啥？", "-> %r" % out)

print("[3] 正常台词不动")
for txt in ("老大你说什么？", "我准备做饭了",
            "到底是床前明月光还是窗前明月光", "哈哈哈"):
    out = strip_prompt_echo(txt, DEFAULT_INITIAL_PROMPT)
    check("不动 %r" % txt, out == txt, "-> %r" % out)

print("[4] 短重合不误伤")
short = "老大说普通话很标准"
out = strip_prompt_echo(short, DEFAULT_INITIAL_PROMPT)
check("「普通话」3 字不删", out == short, "-> %r" % out)
short4 = "老大说的那件事"
out = strip_prompt_echo(short4, DEFAULT_INITIAL_PROMPT)
check("「老大说的」4 字不删", out == short4, "-> %r" % out)

print("[5] 边界")
out = strip_prompt_echo("老大说的普通话句子。", "")
check("prompt 为空原样返回", out == "老大说的普通话句子。", "-> %r" % out)
out = strip_prompt_echo("", DEFAULT_INITIAL_PROMPT)
check("文本为空返回空", out == "", "-> %r" % out)

print("[6] 真机事故样本")
out = strip_prompt_echo("老大说的普通话句子。", DEFAULT_INITIAL_PROMPT)
check("事故样本进不了记忆", out.strip() == "", "-> %r" % out)

print()
print("passed %d, failed %d" % (PASS, FAIL))
sys.exit(1 if FAIL else 0)
