# -*- coding: utf-8 -*-
# 显示器布局 + 整屏截图
from __future__ import annotations
import ctypes
from ctypes import wintypes
from pathlib import Path

user32 = ctypes.WinDLL("user32", use_last_error=True)

vx = user32.GetSystemMetrics(76)
vy = user32.GetSystemMetrics(77)
vw = user32.GetSystemMetrics(78)
vh = user32.GetSystemMetrics(79)
print("virtual screen: x=%d y=%d w=%d h=%d" % (vx, vy, vw, vh))

PROC = ctypes.WINFUNCTYPE(ctypes.c_bool, wintypes.HMONITOR, wintypes.HDC,
                          ctypes.POINTER(wintypes.RECT), ctypes.c_long)


def cb(hmon, hdc, lprc, ldata):
    r = lprc.contents
    print("  monitor: (%d,%d)-(%d,%d)  %dx%d" % (r.left, r.top, r.right, r.bottom,
                                              r.right - r.left, r.bottom - r.top))
    return True


user32.EnumDisplayMonitors(None, None, PROC(cb), 0)

try:
    from PIL import ImageGrab
    im = ImageGrab.grab(all_screens=True, include_layered_windows=True)
    out = Path(__file__).resolve().parent.parent / "logs" / "full_desktop.png"
    out.parent.mkdir(exist_ok=True)
    im.save(out)
    print("full screenshot %s size=%s" % (out, im.size))
except Exception as exc:
    print("grab failed: %s" % exc)
