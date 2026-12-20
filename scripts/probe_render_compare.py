# -*- coding: utf-8 -*-
# 对照实验：同一套截图流程，sprite 渲染器 vs webgl 渲染器。
# 用法：python scripts/probe_render_compare.py

from __future__ import annotations

import ctypes
import subprocess
import sys
import time
from ctypes import wintypes
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ui_server import serve

PY = str(ROOT / ".venv-clean" / "Scripts" / "python.exe")
PORT = 8999
user32 = ctypes.WinDLL("user32", use_last_error=True)


def pet_rect():
    hwnd = user32.FindWindowW("HaruDesktopPet", None)
    if not hwnd:
        return None
    r = wintypes.RECT()
    user32.GetWindowRect(wintypes.HWND(hwnd), ctypes.byref(r))
    return (r.left, r.top, r.right, r.bottom)


def shot(tag):
    from PIL import ImageGrab
    rect = pet_rect()
    if not rect:
        print("  没找到窗口")
        return
    full = ImageGrab.grab(all_screens=True, include_layered_windows=True)
    vw = user32.GetSystemMetrics(78)
    sc = full.size[0] / float(vw or full.size[0])
    box = (int(rect[0] * sc), int(rect[1] * sc), int(rect[2] * sc), int(rect[3] * sc))
    out = ROOT / "logs" / ("cmp_%s.png" % tag)
    crop = full.crop(box)
    crop.save(out)
    px = crop.convert("RGB").getcolors(maxcolors=100000) or []
    print("  %s: rect=%s scale=%.2f -> %s 颜色数=%d" % (tag, rect, sc, out.name, len(px)))


def run(mode):
    print("=== %s ===" % mode)
    args = [PY, str(ROOT / "desktop" / "pet_window.py")]
    args += ["--renderer", mode, "--port", str(PORT)]
    args += ["--no-tray", "--seconds", "14", "--x", "1380", "--y", "480"]
    proc = subprocess.Popen(args, cwd=str(ROOT), stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT, text=True,
                        encoding="utf-8", errors="replace")
    time.sleep(8.0)
    shot(mode)
    time.sleep(1.0)
    shot(mode + "_2")
    try:
        proc.terminate()
        proc.wait(timeout=8)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def main() -> int:
    try:
        srv = serve(PORT)
    except SystemExit as exc:
        print("端口起不来：%s" % exc)
        return 1
    run("sprite")
    run("webgl")
    try:
        srv.shutdown()
    except Exception:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
