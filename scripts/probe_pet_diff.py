# -*- coding: utf-8 -*-
# 差分定位桌宠：开窗截一张 -> 关窗截一张 -> 差异区域就是她在的位置。
# 关键点：
#   * ImageGrab 必须 include_layered_windows=True，否则 BitBlt 不带 CAPTUREBLT，
#     WS_EX_LAYERED 的桌宠窗口压根不会被截进屏幕截图（只会看到后面的浏览器）。
#   * Win32 调用要显式 argtypes，否则 HWND 按 32 位 int 传会被截断。
# 用法：python scripts/probe_pet_diff.py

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

PY = str(ROOT / '.venv-clean' / 'Scripts' / 'python.exe')
PORT = 8999

user32 = ctypes.windll.user32
try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
except Exception:
    try:
        user32.SetProcessDPIAware()
    except Exception:
        pass

user32.IsWindowVisible.argtypes = [wintypes.HWND]
user32.IsWindowVisible.restype = wintypes.BOOL
user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
user32.GetWindowRect.restype = wintypes.BOOL
user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
user32.GetWindowTextLengthW.restype = ctypes.c_int
user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
user32.GetClassNameW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
user32.GetWindowThreadProcessId.restype = wintypes.DWORD
try:
    _getlong = user32.GetWindowLongPtrW
    _getlong.restype = ctypes.c_longlong
except AttributeError:
    _getlong = user32.GetWindowLongW
    _getlong.restype = ctypes.c_long
_getlong.argtypes = [wintypes.HWND, ctypes.c_int]

WNDENUMPROC = ctypes.WINFUNCTYPE(ctypes.c_bool, wintypes.HWND, wintypes.LPARAM)
GWL_EXSTYLE = -20
WS_EX_TOPMOST = 0x00000008
WS_EX_LAYERED = 0x00080000
WS_EX_TRANSPARENT = 0x00000020
WS_EX_NOACTIVATE = 0x08000000


def enum_windows():
    out = []

    def cb(hwnd, lparam):
        if not user32.IsWindowVisible(hwnd):
            return True
        rect = wintypes.RECT()
        user32.GetWindowRect(hwnd, ctypes.byref(rect))
        n = user32.GetWindowTextLengthW(hwnd)
        buf = ctypes.create_unicode_buffer(n + 1)
        user32.GetWindowTextW(hwnd, buf, n + 1)
        cls = ctypes.create_unicode_buffer(256)
        user32.GetClassNameW(hwnd, cls, 256)
        pid = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        ex = int(_getlong(hwnd, GWL_EXSTYLE))
        out.append({
            'hwnd': int(hwnd),
            'rect': (rect.left, rect.top, rect.right, rect.bottom),
            'title': buf.value,
            'cls': cls.value,
            'ex': ex,
            'pid': int(pid.value),
            'topmost': bool(ex & WS_EX_TOPMOST),
            'layered': bool(ex & WS_EX_LAYERED),
            'transparent': bool(ex & WS_EX_TRANSPARENT),
            'noactivate': bool(ex & WS_EX_NOACTIVATE),
        })
        return True

    user32.EnumWindows(WNDENUMPROC(cb), 0)
    return out


def grab():
    from PIL import ImageGrab
    return ImageGrab.grab(all_screens=True, include_layered_windows=True).convert('RGB')


def overlap(a, b):
    return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])


def main() -> int:
    try:
        srv = serve(PORT)
    except SystemExit as exc:
        print('端口起不来：%s' % exc)
        return 1

    print('[1] 关窗基准图（include_layered_windows=True）')
    base = grab()
    base.save(ROOT / 'logs' / 'diff_base.png')
    print('    整屏 %s' % (base.size,))

    print('[2] 起 3D 桌宠')
    args = [PY, str(ROOT / 'desktop' / 'pet_window.py')]
    args += ['--renderer', 'webgl', '--port', str(PORT)]
    args += ['--no-tray', '--seconds', '45', '--x', '120', '--y', '120']
    proc = subprocess.Popen(args, cwd=str(ROOT), stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True,
                            encoding='utf-8', errors='replace')
    time.sleep(11.0)

    print('[3] 推台词 + 嘴型')
    emit('老大你今天辛苦了呀，我陪着你呢~', 'chat')
    time.sleep(0.6)
    emit_speak('start', '', level=0.0)
    for _ in range(12):
        emit_speak('frame', '你', level=0.3)
        time.sleep(0.09)

    print('[4] 找桌宠窗口')
    wins = enum_windows()
    pet = None
    for w in wins:
        if w['cls'] == 'HaruDesktopPet':
            pet = w
            break
    if pet is None:
        print('    没找到 HaruDesktopPet 窗口！子进程 pid=%d alive=%s'
              % (proc.pid, proc.poll() is None))
        for i, w in enumerate(wins):
            print('      [%d] %s %r %s pid=%d top=%s' % (i, w['cls'], w['title'][:30], w['rect'], w['pid'], w['topmost']))
        proc.kill()
        return 2
    print('    hwnd=0x%x rect=%s pid=%d(子进程 %d) topmost=%s layered=%s transparent=%s'
          % (pet['hwnd'], pet['rect'], pet['pid'], proc.pid,
             pet['topmost'], pet['layered'], pet['transparent']))
    print('    ex-style = 0x%08x' % pet['ex'])

    print('[5] 压在桌宠上面的窗口（z 序从高到低，index 越小越靠上）')
    covers = [(i, w) for i, w in enumerate(wins) if overlap(pet['rect'], w['rect'])]
    for i, w in covers[:12]:
        print('      [%d] %s %r %s topmost=%s' % (i, w['cls'], w['title'][:34], w['rect'], w['topmost']))

    print('[6] 开窗图')
    now = grab()
    now.save(ROOT / 'logs' / 'diff_now.png')

    emit_speak('end', '', level=0.0)

    print('[7] 桌宠区域差分')
    from PIL import ImageChops
    l, t, r, b = pet['rect']
    pad = 30
    box = (max(0, l - pad), max(0, t - pad),
           min(now.size[0], r + pad), min(now.size[1], b + pad))
    print('    裁剪区 %s（屏幕 %s）' % (box, now.size))
    base_c = base.crop(box)
    now_c = now.crop(box)
    diff = ImageChops.difference(base_c, now_c)
    bbox = diff.getbbox()
    print('    差异框 %s' % (bbox,))
    out = ROOT / 'logs' / ('diff_pet.png' if bbox else 'diff_pet_none.png')
    now_c.save(out)
    print('    裁出 %s -> %s' % (box, out))
    if bbox:
        print('    变化像素占比 %.2f%%' % (100.0 * sum(1 for px in diff.convert('L').getdata() if px > 8) / float(diff.size[0] * diff.size[1])))

    try:
        proc.terminate()
        proc.wait(timeout=8)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass

    try:
        srv.shutdown()
    except Exception:
        pass
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
