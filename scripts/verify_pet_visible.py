# -*- coding: utf-8 -*-
# 最终验证：3D 桌宠在真实桌面上是否可见且压在其它窗口上面。
# 用法：python scripts/verify_pet_visible.py
#
# 两个关键点：
#   1) ImageGrab 必须 include_layered_windows=True，否则截不到分层窗口。
#   2) GetWindowRect 是逻辑坐标，ImageGrab 是物理像素，本机差 2.25 倍。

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

user32 = ctypes.WinDLL('user32', use_last_error=True)
user32.FindWindowW.restype = wintypes.HWND
try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
except Exception:
    pass


def pet_hwnd():
    return int(user32.FindWindowW('HaruDesktopPet', None) or 0)


def pet_rect():
    h = pet_hwnd()
    if not h:
        return None
    r = wintypes.RECT()
    user32.GetWindowRect(wintypes.HWND(h), ctypes.byref(r))
    return (r.left, r.top, r.right, r.bottom)


def ex_style():
    h = pet_hwnd()
    if not h:
        return 0
    try:
        return int(user32.GetWindowLongPtrW(wintypes.HWND(h), -20))
    except AttributeError:
        return int(user32.GetWindowLongW(wintypes.HWND(h), -20))


def main() -> int:
    try:
        srv = serve(PORT)
    except SystemExit as exc:
        print('端口起不来：%s' % exc)
        return 1

    print('[1] 起 3D 桌宠')
    _cmd = [PY, str(ROOT / 'desktop' / 'pet_window.py'),
            '--port', str(PORT), '--no-tray', '--seconds', '30']
    if '--default' not in sys.argv:
        _cmd += ['--renderer', 'webgl']
    proc = subprocess.Popen(_cmd,
        cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding='utf-8', errors='replace')
    time.sleep(11.0)

    print('[2] 推台词 + 嘴型')
    emit('老大你今天辛苦了呀，我陪着你呢~', 'chat')
    time.sleep(0.5)
    emit_speak('start', '', level=0.0)
    for _ in range(12):
        emit_speak('frame', '你', level=0.3)
        time.sleep(0.09)

    ex = ex_style()
    topmost = bool(ex & 0x8)
    rect = pet_rect()
    print('[3] 窗口 ex-style=0x%08x  topmost=%s  rect=%s' % (ex, topmost, rect))

    print('[4] 截桌面（含分层窗口）')
    from PIL import ImageGrab
    full = ImageGrab.grab(all_screens=True, include_layered_windows=True).convert('RGB')
    vw = user32.GetSystemMetrics(78)
    scale = full.size[0] / float(vw or full.size[0])
    l, t, r, b = rect
    box = (int(l * scale), int(t * scale), int(r * scale), int(b * scale))
    shot = full.crop(box)
    out = ROOT / 'logs' / 'pet_visible.png'
    shot.save(out)
    print('    窗口 %s -> 物理 %s' % (rect, box))
    print('    存 %s  颜色数=%d' % (out, len(shot.getcolors(200000) or [])))

    emit_speak('end', '', level=0.0)

    try:
        proc.terminate()
        proc.wait(timeout=10)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
    try:
        out_txt = proc.stdout.read() or ''
        print('[5] 窗口日志（末 12 行）：')
        for line in out_txt.splitlines()[-12:]:
            print('  ' + line)
    except Exception:
        pass
    try:
        srv.shutdown()
    except Exception:
        pass
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
