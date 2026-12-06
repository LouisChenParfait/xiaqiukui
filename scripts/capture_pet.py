"""抓桌宠窗口自己的画面。

分层窗口（UpdateLayeredWindow）用 ImageGrab.grab() 截不到，
必须用 PrintWindow(PW_RENDERFULLCONTENT) 让窗口把自己画进我们的 DC。

    python scripts/capture_pet.py out.png            # 抓所有 HaruDesktopPet 窗口
    python scripts/capture_pet.py out.png --class X  # 只抓某个类名
"""
from __future__ import annotations

import ctypes
import sys
from ctypes import wintypes
from pathlib import Path

from PIL import Image

user32 = ctypes.windll.user32
gdi32 = ctypes.windll.gdi32

PW_RENDERFULLCONTENT = 0x00000002
SRCCOPY = 0x00CC0020


class BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [("biSize", wintypes.DWORD), ("biWidth", wintypes.LONG),
                ("biHeight", wintypes.LONG), ("biPlanes", wintypes.WORD),
                ("biBitCount", wintypes.WORD), ("biCompression", wintypes.DWORD),
                ("biSizeImage", wintypes.DWORD),
                ("biXPelsPerMeter", wintypes.LONG),
                ("biYPelsPerMeter", wintypes.LONG),
                ("biClrUsed", wintypes.DWORD), ("biClrImportant", wintypes.DWORD)]


class BITMAPINFO(ctypes.Structure):
    _fields_ = [("bmiHeader", BITMAPINFOHEADER), ("bmiColors", wintypes.DWORD * 3)]


def find_windows(class_name: str):
    out = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def cb(hwnd, _l):
        buf = ctypes.create_unicode_buffer(256)
        user32.GetClassNameW(hwnd, buf, 256)
        if buf.value == class_name:
            out.append(hwnd)
        return True

    user32.EnumWindows(cb, 0)
    return out


def capture(hwnd) -> Image.Image:
    rect = wintypes.RECT()
    user32.GetWindowRect(hwnd, ctypes.byref(rect))
    w = max(1, rect.right - rect.left)
    h = max(1, rect.bottom - rect.top)
    hdc = user32.GetWindowDC(hwnd)
    mdc = gdi32.CreateCompatibleDC(hdc)
    bmp = gdi32.CreateCompatibleBitmap(hdc, w, h)
    old = gdi32.SelectObject(mdc, bmp)
    user32.PrintWindow(hwnd, mdc, PW_RENDERFULLCONTENT)

    bi = BITMAPINFO()
    bi.bmiHeader.biSize = ctypes.sizeof(BITMAPINFOHEADER)
    bi.bmiHeader.biWidth = w
    bi.bmiHeader.biHeight = -h          # 负数 = 自上而下
    bi.bmiHeader.biPlanes = 1
    bi.bmiHeader.biBitCount = 32
    bi.bmiHeader.biCompression = 0
    buf = ctypes.create_string_buffer(w * h * 4)
    gdi32.GetDIBits(mdc, bmp, 0, h, buf, ctypes.byref(bi), 0)
    gdi32.SelectObject(mdc, old)
    gdi32.DeleteObject(bmp)
    gdi32.DeleteDC(mdc)
    user32.ReleaseDC(hwnd, hdc)
    return Image.frombuffer("RGBA", (w, h), buf, "raw", "BGRA", 0, 1)


def main() -> int:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "logs/pet_capture.png")
    cls = "HaruDesktopPet"
    if "--class" in sys.argv:
        cls = sys.argv[sys.argv.index("--class") + 1]
    hw = find_windows(cls)
    if not hw:
        print("没找到窗口：%s" % cls)
        return 1
    imgs = []
    for h in hw:
        img = capture(h)
        imgs.append(img)
        print("抓到 hwnd=%s 尺寸=%s" % (h, img.size))
    out.parent.mkdir(parents=True, exist_ok=True)
    if len(imgs) == 1:
        imgs[0].save(out)
    else:
        w = sum(i.width for i in imgs)
        h = max(i.height for i in imgs)
        sheet = Image.new("RGBA", (w, h), (250, 248, 244, 255))
        x = 0
        for i in imgs:
            sheet.alpha_composite(i, (x, 0))
            x += i.width
        sheet.save(out)
    print("-> %s" % out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
