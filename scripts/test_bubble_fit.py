# -*- coding: utf-8 -*-
"""回归：气泡不能长到把她整个罩住。

老大报的现象：她偶尔说一大段话，气泡能长到 300+px，把人整个盖住。

修法（桥接层）：字号逐级降（13 -> 9px）尽量整句放下，
到最小字号还塞不下才截断加「…」；气泡高度上限 = 视口 40%。

这个测试起一个**独立的** ui_server（8998，不抢运行中的 8999）
和无头 Chrome，真发一条长文本，量气泡高度和她被遮住多少。

    .venv-clean\Scripts\python.exe scripts\test_bubble_fit.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'desktop'))

from ui_server import emit, serve          # noqa: E402
from webgl_pet import ChromePet            # noqa: E402

PORT = 8998
VW, VH = 260, 360
MAX_RATIO = 0.40
MAX_H = int(VH * MAX_RATIO)

_ok = 0
_fail = 0


def check(cond, name, extra=""):
    global _ok, _fail
    if cond:
        _ok += 1
        print("  ok   %s" % name)
    else:
        _fail += 1
        print("  FAIL %s %s" % (name, extra))


BUBBLE_JS = (
    "(function(){var b=document.getElementById('bubble');"
    "var p=window.pet._debug.pet,c=window.pet._debug.camera;"
    "var hw=p.headWorld().project(c);"
    "var headY=(-hw.y*0.5+0.5)*innerHeight;"
    "var top=parseFloat(b.style.top)||0;"
    "return JSON.stringify({h:b.offsetHeight,w:b.offsetWidth,"
    "fs:parseFloat(b.style.fontSize)||0,"
    "txt:(b.textContent||''),top:top,headY:headY,innerH:innerHeight,"
    "bottom:top+14});})()"
)


def shot(pet, path):
    """存一张页面截图当证据。"""
    try:
        r = pet.cdp.call("Page.captureScreenshot", {"format": "png"}, timeout=25)
        d = (r.get("result") or {}).get("data") or r.get("data")
        if d:
            import base64
            Path(path).write_bytes(base64.b64decode(d))
            return path
    except Exception as exc:
        return "ERR %s" % exc
    return "NO DATA"


def bub(pet):
    out = pet.evaluate(BUBBLE_JS)
    try:
        return json.loads(out or "{}")
    except Exception:
        return {}


def wait_bubble(pet, want_chars, timeout=30.0, want_text=None):
    """等气泡把 want_chars 个字打完（或者它自己停了）。"""
    end = time.time() + timeout
    last = {}
    while time.time() < end:
        last = bub(pet)
        n = len(last.get("txt") or "")
        if want_text:
            if want_text in (last.get("txt") or ""):
                break
        elif n >= want_chars:
            break
        if n and last.get("txt", "").endswith("…"):
            break
        time.sleep(0.15)
    return last


def main() -> int:
    print("=" * 62)
    print("气泡高度回归（别把她整个罩住）")
    print("=" * 62)

    print("[0] 起独立的 ui_server（:%d，不抢运行中的 8999）" % PORT)
    try:
        srv = serve(PORT)
    except SystemExit as exc:
        print("  端口 %d 起不来：%s" % (PORT, exc))
        return 1

    url = ("http://127.0.0.1:%d/deskpet3d/deskpet3d.html"
           "?transparent=1&ui=0&nogreet=1&port=%d" % (PORT, PORT))
    pet = ChromePet(url, VW, VH)
    try:
        print("[1] 起无头 Chrome")
        if not pet.start():
            print("  启动失败：%s" % pet.error)
            return 1
        time.sleep(3)

        print("[2] 短句：气泡小、字号 13px")
        emit("你好呀老大。", "user_talk")
        b = wait_bubble(pet, 6, want_text="你好呀老大。")
        print("  h=%s fs=%s txt=%r" % (b.get("h"), b.get("fs"), b.get("txt")))
        check(b.get("h", 999) <= MAX_H, "高度在上限内（%s <= %d）" % (b.get("h"), MAX_H))
        check(abs(float(b.get("fs", 0)) - 13) < 0.01, "字号是 13px（%s）" % b.get("fs"))

        print("[3] 长句（约 150 字，kind 不是闲置闲聊）：要完整放下、但不能超高")
        long_text = ("团团的内心戏。团团长刚刚说了一句什么话，我忘记了。"
                     "团团长说了一句话，团团长就说了一句话。"
                     "团团长就说：团团，你刚才说什么？团团长说：我就在看着你。"
                     "团团长就看着团团。团团就迷迷糊糊的、模模糊糊的、"
                     "半睡半醒之间说了一句：嗯，对。她又想了想，"
                     "觉得今天的风有点凉，又觉得老大的声音还留在耳朵里，"
                     "于是慢慢地、慢慢地又睡过去了。")
        emit(long_text, "user_talk")
        b = wait_bubble(pet, len(long_text))
        print("  h=%s fs=%s bottom=%s headY=%s 显示 %d/%d 字"
              % (b.get("h"), b.get("fs"), b.get("bottom"), b.get("headY"),
                 len(b.get("txt") or ""), len(long_text)))
        check(b.get("h", 999) <= MAX_H, "高度在上限内（%s <= %d）" % (b.get("h"), MAX_H))
        check(float(b.get("bottom", 999)) <= VH * 0.75,
              "没把她整个罩住（气泡底边 %s <= 窗口 75%% = %d）"
              % (b.get("bottom"), int(VH * 0.75)))
        check(len(b.get("txt") or "") == len(long_text),
              "整句都放下了（%d/%d 字，没被截）"
              % (len(b.get("txt") or ""), len(long_text)))
        check(float(b.get("fs", 99)) < 13, "字号自动降了（%spx）" % b.get("fs"))
        check(b.get("w", 0) >= 150,
              "气泡用满了宽度（%s >= 150，不是细长条）" % b.get("w"))
        print("  截图: %s" % shot(pet, "D:/WorkSpaces/MiniMax/Haru/logs/bubble_long.png"))

        print("[4] 超长（900 字，模拟模型跑飞）：必须截断，高度仍然受限")
        huge = ("团团长说了一句话，团团长就说了一句话。" * 60)
        emit(huge, "user_talk")
        b = wait_bubble(pet, len(huge), timeout=60)
        print("  h=%s fs=%s 显示 %d/%d 字"
              % (b.get("h"), b.get("fs"), len(b.get("txt") or ""), len(huge)))
        check(b.get("h", 999) <= MAX_H, "高度仍然在上限内（%s <= %d）" % (b.get("h"), MAX_H))
        check((b.get("txt") or "").endswith("…"), "超长的被截断并加了「…」")
        check(len(b.get("txt") or "") < len(huge), "没有整段塞进去")
        print("  截图: %s" % shot(pet, "D:/WorkSpaces/MiniMax/Haru/logs/bubble_huge.png"))

        print("[5] 源码里的护栏在位")
        bridge = (ROOT / "ui" / "deskpet3d" / "haru-bridge.js").read_text(encoding="utf-8")
        check("BUBBLE_MAX_RATIO" in bridge, "有气泡高度上限")
        check("BUBBLE_FONTS" in bridge, "有字号阶梯")
        check("bubbleFit()" in bridge, "有字号自适应")
    finally:
        try:
            pet.close()
        except Exception:
            pass
        try:
            srv.shutdown()
        except Exception:
            pass

    print("-" * 62)
    print("通过 %d 项，失败 %d 项" % (_ok, _fail))
    return 0 if _fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
