# -*- coding: utf-8 -*-
# 端到端：起 ui_server + 3D 桌宠窗口，推事件，截图看桌面上实际长什么样。
# 用法：python scripts/test_deskpet3d_window.py
#
# 注意截图的坑：本机 225% 缩放，GetWindowRect 给的是逻辑坐标（1707x960 那种），
# 而 PIL 的 ImageGrab.grab(all_screens=True) 给的是物理像素（7680x2160），
# 差一个 2.25 倍。不换算就会截错地方（截到旁边的浏览器窗口）。

from __future__ import annotations

import ctypes
import subprocess
import sys
import time
from ctypes import wintypes
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ui_server import emit, emit_speak, serve

PY = str(ROOT / ".venv-clean" / "Scripts" / "python.exe")
PORT = 8999

user32 = ctypes.WinDLL("user32", use_last_error=True)


def find_pet_rect():
    hwnd = user32.FindWindowW("HaruDesktopPet", None)
    if not hwnd:
        return None
    r = wintypes.RECT()
    if not user32.GetWindowRect(wintypes.HWND(hwnd), ctypes.byref(r)):
        return None
    return (r.left, r.top, r.right, r.bottom)


def grab_pet(path):
    """按窗口真实位置截桌面（自动换算 DPI 缩放）。"""
    from PIL import ImageGrab
    rect = find_pet_rect()
    if not rect:
        print("    没找到窗口")
        return None
    # include_layered_windows=True 是必须的：BitBlt 不带 CAPTUREBLT 时
    # WS_EX_LAYERED 的桌宠窗口压根不会被截进来（只会看到后面的浏览器）。
    full = ImageGrab.grab(all_screens=True, include_layered_windows=True)
    vw = user32.GetSystemMetrics(78)   # 虚拟屏宽（逻辑）
    scale = full.size[0] / float(vw or full.size[0])
    box = (int(rect[0] * scale), int(rect[1] * scale),
           int(rect[2] * scale), int(rect[3] * scale))
    print("    窗口 %s 缩放 %.2f -> 物理 %s" % (rect, scale, box))
    shot = full.crop(box)
    out = Path(path)
    out.parent.mkdir(exist_ok=True)
    shot.save(out)
    print("    存 %s" % out)
    return shot


def main() -> int:
    print("[0] 起 ui_server")
    try:
        srv = serve(PORT)
    except SystemExit as exc:
        print("  端口起不来：%s" % exc)
        return 1

    print("[1] 起 3D 桌宠窗口（独立进程）")
    proc = subprocess.Popen([
        PY, str(ROOT / "desktop" / "pet_window.py"),
        "--renderer", "webgl", "--port", str(PORT),
        "--no-tray", "--seconds", "30",
        "--x", "1380", "--y", "480"],
        cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace")
    time.sleep(10.0)

    print("[2] 推台词 + 说话嘴型")
    emit("老大你今天辛苦了呀，我陪着你呢~", "chat")
    time.sleep(0.5)
    emit_speak("start", "", level=0.0)
    for i in range(12):
        emit_speak("frame", "你", level=0.3)
        time.sleep(0.09)

    print("[3] 截图（说话中）")
    grab_pet(ROOT / "logs" / "deskpet3d_desktop.png")

    emit_speak("end", "", level=0.0)
    time.sleep(0.5)
    emit("", "", state="working")
    time.sleep(4.0)

    print("[4] 截图（专注表情）")
    grab_pet(ROOT / "logs" / "deskpet3d_desktop2.png")

    try:
        proc.terminate()
        proc.wait(timeout=10)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
    try:
        out = proc.stdout.read()
        print("[5] 窗口日志：")
        for line in (out or "").splitlines()[-16:]:
            print("  " + line)
    except Exception:
        pass
    try:
        srv.shutdown()
    except Exception:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
