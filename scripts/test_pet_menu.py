"""真弹一次右键菜单，确认「弹得出、关得掉」。

自检里已经验了菜单结构和右键检测逻辑，但那只到「菜单句柄建出来」为止。
这个脚本真的调 TrackPopupMenu 把菜单弹出来，再发 WM_CANCELMODE 关掉它，
用来证明「右键点在她身上真的有反应」这条链路是通的。

两个关键点（都是踩过的坑）：
  1. TrackPopupMenu 必须在**拥有菜单主人窗口的那个线程**里调用——
     否则菜单会被系统立刻关掉（表现：右键没反应）。
  2. 菜单主人必须是前台窗口，否则同样秒关。

不会动你的鼠标，也不会点屏幕上的任何东西。
"""

import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "desktop"))
sys.path.insert(0, str(ROOT))

import pet_window as pw          # noqa: E402
import tray                      # noqa: E402
from pet.characters import catalog  # noqa: E402

WM_CANCELMODE = 0x001F


def main() -> int:
    items = pw.build_pet_menu(catalog())
    print("菜单项：", [it[2] for it in items])

    ready = threading.Event()
    holder = {}
    result = {}

    def worker():
        # 窗口和菜单必须在同一个线程里：窗口归谁，谁就是前台线程
        owner = pw.MenuOwner()
        if not owner.create():
            result["err"] = "菜单主人窗口建不出来"
            ready.set()
            return
        holder["owner"] = owner
        ready.set()
        result["cmd"] = tray.show_popup_menu(items, 300, 300, owner.hwnd)
        owner.close()

    th = threading.Thread(target=worker, daemon=True)
    th.start()
    ready.wait(timeout=5)
    if "err" in result:
        print("失败：", result["err"])
        return 1

    time.sleep(0.6)
    alive = th.is_alive()
    print("0.6s 后菜单还开着（说明真的弹出来了、正在等选择）:", alive)

    if alive:
        tray.user32.PostMessageW(holder["owner"].hwnd, WM_CANCELMODE, 0, 0)
    th.join(timeout=5)
    closed = not th.is_alive()
    print("发 WM_CANCELMODE 之后关掉了:", closed)

    if alive and closed:
        print("\n通过：右键菜单链路是通的（弹得出、关得掉）。")
        return 0
    print("\n失败：菜单没真正弹出来（或者弹出来就自己关了）。")
    return 1


if __name__ == "__main__":
    sys.exit(main())