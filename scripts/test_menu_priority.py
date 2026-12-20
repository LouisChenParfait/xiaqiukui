# -*- coding: utf-8 -*-
"""回归：右键点桌宠时，下层窗口自己弹的右键菜单不能盖住桌宠的菜单。

桌宠窗口是鼠标穿透的（WS_EX_TRANSPARENT），右键会**漏给下层窗口**，
那边会弹出它自己的右键菜单；桌宠的菜单是后弹的，会被压在下面（老大报的现象）。

这个测试起一个子进程模拟「下层窗口」（它弹一个菜单），
然后走桌宠真实的处理流程：
    等待 MENU_DELAY 期间反复 cancel_foreign_menus() -> 再弹桌宠自己的菜单
最后验证：下层那个菜单没了，桌宠自己的菜单好好地开着。

用法：python scripts/test_menu_priority.py
"""

import os
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "desktop"))
sys.path.insert(0, str(ROOT))

import pet_window as pw          # noqa: E402
import tray                      # noqa: E402

user32 = tray.user32
_wintypes = __import__("ctypes").wintypes

_ok = 0
_fail = 0


def check(name, cond, extra=""):
    global _ok, _fail
    if cond:
        _ok += 1
        print("  [OK]   %s %s" % (name, extra))
    else:
        _fail += 1
        print("  [FAIL] %s %s" % (name, extra))


def menu_windows():
    """屏幕上所有可见的弹出菜单（类名 #32768）。"""
    out = []
    EnumProc = __import__("ctypes").WINFUNCTYPE(
        _wintypes.BOOL, _wintypes.HWND, _wintypes.LPARAM)

    def cb(hwnd, lparam):
        buf = __import__("ctypes").create_unicode_buffer(64)
        user32.GetClassNameW(hwnd, buf, 64)
        if buf.value == "#32768" and user32.IsWindowVisible(hwnd):
            pid = _wintypes.DWORD()
            user32.GetWindowThreadProcessId(hwnd, __import__("ctypes").byref(pid))
            out.append((hwnd, pid.value))
        return True

    user32.EnumWindows(EnumProc(cb), 0)
    return out


def mode_host():
    """子进程：模拟下层窗口（浏览器/资源管理器），弹一个自己的右键菜单。"""
    items = pw.build_pet_menu(None)
    owner = pw.MenuOwner()
    owner.create()
    print("HOST_POPPING", flush=True)
    tray.show_popup_menu(items, 600, 600, owner.hwnd)
    print("HOST_CLOSED", flush=True)
    owner.close()


def main() -> int:
    mypid = os.getpid()
    p = subprocess.Popen([sys.executable, os.path.abspath(__file__), "host"],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, encoding="utf-8")
    try:
        # 等下层窗口把菜单弹出来
        foreign = []
        t0 = time.time()
        while time.time() - t0 < 8:
            line = p.stdout.readline()
            if line.strip() == "HOST_POPPING":
                break
            if not line:
                break
        while time.time() - t0 < 8:
            foreign = [(h, pid) for h, pid in menu_windows() if pid != mypid]
            if foreign:
                break
            time.sleep(0.05)
        check("下层窗口的右键菜单弹出来了", bool(foreign), foreign[:1])
        if not foreign:
            return 1

        # --- 走桌宠真实的流程 ---
        # 等待 MENU_DELAY 期间，下层菜单一弹出来就关掉
        wait_end = time.time() + pw.MENU_DELAY
        killed = 0
        while time.time() < wait_end:
            killed += tray.cancel_foreign_menus()
            time.sleep(0.03)
        killed += tray.cancel_foreign_menus()

        left = [(h, pid) for h, pid in menu_windows() if pid != mypid]
        check("下层窗口的菜单被关掉了", not left, "killed=%d left=%s" % (killed, left[:1]))

        # 然后弹桌宠自己的菜单（主人窗口必须和菜单同一个线程）
        holder = {}
        ready = threading.Event()

        def ours():
            owner = pw.MenuOwner()
            owner.create()
            holder["owner"] = owner
            ready.set()
            tray.show_popup_menu(pw.build_pet_menu(None), 400, 400, owner.hwnd)
            holder["closed"] = True

        th = threading.Thread(target=ours, daemon=True)
        th.start()
        ready.wait(timeout=5)
        time.sleep(0.6)

        alive = th.is_alive()
        check("桌宠自己的菜单弹出来了（还开着，等选择）", alive)
        mine = [(h, pid) for h, pid in menu_windows() if pid == mypid]
        check("桌宠菜单窗口存在", bool(mine), mine[:1])

        # 清理
        for h, pid in menu_windows():
            user32.PostMessageW(h, 0x0100, 0x1B, 0)   # ESC
        time.sleep(0.5)
        holder.get("owner") and holder["owner"].close()
        try:
            p.wait(timeout=3)
        except Exception:
            p.kill()
    finally:
        try:
            p.kill()
        except Exception:
            pass

    print()
    print("通过 %d 项，失败 %d 项" % (_ok, _fail))
    return 0 if _fail == 0 else 1


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "host":
        mode_host()
    else:
        sys.exit(main())
