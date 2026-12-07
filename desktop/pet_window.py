"""小团团 · 原生桌面悬浮宠（Windows 分层窗口原型）。

对标 KuroCat 的形态：不是浏览器标签页，而是一个透明、无边框、置顶、鼠标穿透、
漂浮在桌面上的小正太；键鼠互动驱动表情，SSE 接 Haru 后端驱动嘴型与气泡。

技术选择：Tauri 需要 Rust 工具链、Electron 要拉 100MB 运行时，本机两者都没装。
这里用纯 Win32 API（WS_EX_LAYERED + UpdateLayeredWindow 逐像素 alpha）+
PIL 合成现有分层立绘，零新增依赖，Python 标准库 + numpy/PIL 就够。

2026-12-05 重要修订（修「运行时鼠标飘、不跟手」）：
删掉了 WH_MOUSE_LL / WH_KEYBOARD_LL 全局低级钩子。低级钩子的回调必须跑在
安装线程的消息循环里，而渲染主循环大部分时间在 sleep / PIL 合成，不泵消息；
于是每一个鼠标移动事件都要排队等钩子回调被调度，指针就明显滞后，关掉桌宠
后钩子卸载、鼠标立刻正常。现在改用 GetCursorPos + GetAsyncKeyState 纯轮询：
只读输入状态，绝不拦截任何系统消息，鼠标/键盘手感零影响；眼睛跟随、点它
冒心心、Alt+左键拖动、打字嘴动、Ctrl+Alt+Q 退出这些交互一个不少。
静态时还会自动降到 12FPS，减少 CPU 占用。

单独运行（不开 Haru）也能看到形象 + 键鼠互动：
    .venv-clean\\Scripts\\python.exe desktop\\pet_window.py
配合语音后端：先跑 scripts\\start_chat.bat，再跑本脚本（自动连 8999 的 SSE）。

退出：Ctrl+Alt+Q，或在控制台按 Ctrl+C。按住 Alt 左键拖动可移动。
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import sys
import threading
import time
import urllib.request
import webbrowser
from ctypes import wintypes
from pathlib import Path

# 本地服务绝不能被系统代理劫持（本机 HTTP_PROXY 会把 127.0.0.1 也塞进代理）
for _v in ("NO_PROXY", "no_proxy"):
    _old = os.environ.get(_v, "")
    _extra = "127.0.0.1,localhost,::1,0.0.0.0"
    os.environ[_v] = f"{_old},{_extra}" if _old else _extra

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT))          # 用得到 pet.characters（角色清单）
from tray import (CMD_CHARACTER_BASE, CMD_OPEN_SELECTOR, CMD_PERSONA_BASE,  # noqa: E402
                  CMD_QUIT, CMD_QUIT_RELEASE, CMD_TOGGLE_AUTOSTART,
                  CMD_TOGGLE_CLICKTHROUGH,
                  CMD_TOGGLE_MUTE, CMD_TOGGLE_RENDERER, CMD_TOGGLE_VISIBLE,
                  CMD_VOICE_BASE, TrayIcon,
                  autostart_enabled, load_config, save_config, set_autostart,
                  show_popup_menu)
LAYERS = ROOT / "ui" / "assets" / "boy" / "layers"
SPRITES = ROOT / "ui" / "assets" / "pixelkid"     # 16 位像素萌娃精灵表
STAGE_W, STAGE_H = 340, 450
ART_X, ART_Y, ART_W, ART_H = 20, 28, 300, 422
S = ART_W / 1091.0
FPS = 25          # 有互动 / 说话时的帧率
IDLE_FPS = 12     # 纯待机时降帧，少占 CPU

# ---------------------------------------------------------------- Win32 常量
WS_POPUP = 0x80000000
WS_OVERLAPPED = 0x00000000
WS_EX_LAYERED = 0x00080000
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_NOACTIVATE = 0x08000000
WS_EX_TRANSPARENT = 0x00000020
SW_SHOWNOACTIVATE = 4
HWND_TOPMOST = -1
SWP_NOMOVE, SWP_NOSIZE, SWP_NOACTIVATE = 0x0002, 0x0001, 0x0010
ULW_ALPHA = 0x00000002
AC_SRC_OVER, AC_SRC_ALPHA = 0, 1
BI_RGB, DIB_RGB_COLORS = 0, 0
PM_REMOVE = 0x0001
WM_DESTROY, WM_QUIT = 0x0002, 0x0012
WM_COMMAND = 0x0111
WM_TRAY = 0x8001                 # WM_APP + 1
WM_LBUTTONUP, WM_RBUTTONUP = 0x0202, 0x0205
SW_HIDE = 0
GWL_EXSTYLE = -20

VK_LBUTTON, VK_RBUTTON, VK_CONTROL, VK_MENU, VK_KEY_Q = 0x01, 0x02, 0x11, 0x12, 0x51
# 只轮询「打字键」：数字、字母、退格/回车/空格/Tab/Delete 和常用标点。
# 用 GetAsyncKeyState 读状态，不安装钩子，所以不会给系统输入链路加任何延迟。
TYPE_KEYS = (tuple(range(0x30, 0x3A)) + tuple(range(0x41, 0x5B))
             + (0x08, 0x09, 0x0D, 0x20, 0x2E, 0xBC, 0xBD, 0xBE, 0xBA, 0xDE))

LRESULT = ctypes.c_ssize_t
WPARAM = ctypes.c_size_t
LPARAM = ctypes.c_ssize_t
WNDPROC = ctypes.WINFUNCTYPE(LRESULT, wintypes.HWND, wintypes.UINT, WPARAM, LPARAM)

user32 = ctypes.WinDLL("user32", use_last_error=True)
gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)


class BLENDFUNCTION(ctypes.Structure):
    _fields_ = [("BlendOp", ctypes.c_ubyte), ("BlendFlags", ctypes.c_ubyte),
                ("SourceConstantAlpha", ctypes.c_ubyte), ("AlphaFormat", ctypes.c_ubyte)]


class BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [("biSize", wintypes.DWORD), ("biWidth", wintypes.LONG),
                ("biHeight", wintypes.LONG), ("biPlanes", wintypes.WORD),
                ("biBitCount", wintypes.WORD), ("biCompression", wintypes.DWORD),
                ("biSizeImage", wintypes.DWORD), ("biXPelsPerMeter", wintypes.LONG),
                ("biYPelsPerMeter", wintypes.LONG), ("biClrUsed", wintypes.DWORD),
                ("biClrImportant", wintypes.DWORD)]


class BITMAPINFO(ctypes.Structure):
    _fields_ = [("bmiHeader", BITMAPINFOHEADER), ("bmiColors", wintypes.DWORD * 3)]


class WNDCLASSEXW(ctypes.Structure):
    _fields_ = [("cbSize", wintypes.UINT), ("style", wintypes.UINT),
                ("lpfnWndProc", WNDPROC), ("cbClsExtra", ctypes.c_int),
                ("cbWndExtra", ctypes.c_int), ("hInstance", wintypes.HINSTANCE),
                ("hIcon", wintypes.HICON), ("hCursor", wintypes.HANDLE),
                ("hbrBackground", wintypes.HBRUSH), ("lpszMenuName", wintypes.LPCWSTR),
                ("lpszClassName", wintypes.LPCWSTR), ("hIconSm", wintypes.HICON)]


def _bind():
    user32.RegisterClassExW.argtypes = [ctypes.POINTER(WNDCLASSEXW)]
    user32.RegisterClassExW.restype = ctypes.c_ushort
    user32.CreateWindowExW.argtypes = [
        wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        wintypes.HWND, wintypes.HMENU, wintypes.HINSTANCE, wintypes.LPVOID]
    user32.CreateWindowExW.restype = wintypes.HWND
    user32.DefWindowProcW.argtypes = [wintypes.HWND, wintypes.UINT, WPARAM, LPARAM]
    user32.DefWindowProcW.restype = LRESULT
    user32.GetDC.argtypes = [wintypes.HWND]
    user32.GetDC.restype = wintypes.HDC
    user32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
    user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
    user32.SetWindowPos.argtypes = [wintypes.HWND, wintypes.HWND, ctypes.c_int,
                                    ctypes.c_int, ctypes.c_int, ctypes.c_int, wintypes.UINT]
    user32.DestroyWindow.argtypes = [wintypes.HWND]
    user32.PeekMessageW.argtypes = [ctypes.POINTER(wintypes.MSG), wintypes.HWND,
                                    wintypes.UINT, wintypes.UINT, wintypes.UINT]
    user32.PeekMessageW.restype = wintypes.BOOL
    user32.TranslateMessage.argtypes = [ctypes.POINTER(wintypes.MSG)]
    user32.DispatchMessageW.argtypes = [ctypes.POINTER(wintypes.MSG)]
    user32.DispatchMessageW.restype = LRESULT
    user32.PostQuitMessage.argtypes = [ctypes.c_int]
    user32.UpdateLayeredWindow.argtypes = [
        wintypes.HWND, wintypes.HDC, ctypes.POINTER(wintypes.POINT),
        ctypes.POINTER(wintypes.SIZE), wintypes.HDC, ctypes.POINTER(wintypes.POINT),
        wintypes.DWORD, ctypes.POINTER(BLENDFUNCTION), wintypes.DWORD]
    user32.UpdateLayeredWindow.restype = wintypes.BOOL
    user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
    user32.GetAsyncKeyState.restype = ctypes.c_short
    user32.GetCursorPos.argtypes = [ctypes.POINTER(wintypes.POINT)]
    user32.GetCursorPos.restype = wintypes.BOOL
    user32.GetSystemMetrics.argtypes = [ctypes.c_int]
    user32.GetSystemMetrics.restype = ctypes.c_int
    user32.DestroyWindow.argtypes = [wintypes.HWND]
    # 64 位用 SetWindowLongPtrW，32 位退回 SetWindowLongW
    try:
        user32.SetWindowLongPtrW.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_ssize_t]
        user32.SetWindowLongPtrW.restype = ctypes.c_ssize_t
        user32.GetWindowLongPtrW.argtypes = [wintypes.HWND, ctypes.c_int]
        user32.GetWindowLongPtrW.restype = ctypes.c_ssize_t
    except AttributeError:
        user32.SetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_long]
        user32.SetWindowLongW.restype = ctypes.c_long
        user32.GetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int]
        user32.GetWindowLongW.restype = ctypes.c_long
    gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
    gdi32.CreateCompatibleDC.restype = wintypes.HDC
    gdi32.CreateDIBSection.argtypes = [wintypes.HDC, ctypes.c_void_p, wintypes.UINT,
                                       ctypes.POINTER(ctypes.c_void_p), wintypes.HANDLE,
                                       wintypes.DWORD]
    gdi32.CreateDIBSection.restype = wintypes.HBITMAP
    gdi32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
    gdi32.SelectObject.restype = wintypes.HGDIOBJ
    gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
    gdi32.DeleteDC.argtypes = [wintypes.HDC]
    kernel32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
    kernel32.GetModuleHandleW.restype = wintypes.HINSTANCE


_bind()


# ---------------------------------------------------------------- 共享状态
class State:
    def __init__(self):
        self.quit = False
        self.talking = False
        self.phoneme = ""
        self.level = 0.0        # 后端推来的当前帧音量
        self.level_s = 0.0      # 平滑后的音量（防抖）
        self.level_at = 0.0     # 最后一次收到电平的时刻（判断后端是不是卡住了）
        self.typing_until = 0.0
        self.pet_until = 0.0
        self.shake_until = 0.0
        self.bubble_text = ""
        self.bubble_until = 0.0
        self.mouse = (0, 0)
        self.sprite_id = ""        # 期望的形象（后端 /character 推过来的）
        self.rbtn_down = False     # 右键按下状态（边沿检测）
        self.menu_at = None        # 要弹菜单的位置
        self.gaze = (0.0, 0.0)
        self.dragging = False
        self.drag_offset = (0, 0)
        self.win_pos = [0, 0]
        self.pet_monitor = None       # 她现在待在哪块屏（跨屏跟随用）
        self.lbtn_down = False   # 左键边沿检测，纯轮询用
        self.visible = True      # 托盘菜单可以临时把它藏起来
        self.click_through = True
        self.muted = False
        self.agent_state = ""      # agent 状态（working/done/error…），参数化渲染的情绪输入
        self.agent_state_at = 0.0  # 最后一次收到 agent 状态的时刻
        self.tray = None
        self.on_menu = None      # 托盘菜单命令回调
        self.release_backend = False   # 退出时顺手把后端模型内存也放掉


# ---------------------------------------------------------------- 输入轮询（零钩子）
def poll_input(st: State, key_state=None, cursor=None) -> None:
    """只读全局输入状态，绝不拦截任何系统消息。

    这是「鼠标飘」的根治点：不装 WH_MOUSE_LL / WH_KEYBOARD_LL，
    系统投递鼠标/键盘事件时完全不需要等我们的回调，指针零延迟。

    key_state / cursor 是**自检用的注入口**：传了就用传进来的状态，
    不然读系统真实状态（自检不用真去动你的鼠标）。
    """
    if cursor is None:
        pt = wintypes.POINT()
        if not user32.GetCursorPos(ctypes.byref(pt)):
            return
        mx, my = int(pt.x), int(pt.y)
    else:
        mx, my = int(cursor[0]), int(cursor[1])

    def pressed(vk: int) -> bool:
        if key_state is not None:
            return bool(key_state.get(vk, False))
        return bool(user32.GetAsyncKeyState(vk) & 0x8000)

    st.mouse = (mx, my)
    x, y = st.win_pos
    # 眼睛跟着鼠标看（相对窗口中心，限幅 ±4px）
    st.gaze = (
        max(-4.0, min(4.0, (mx - (x + STAGE_W / 2)) / 45.0)),
        max(-3.0, min(3.0, (my - (y + STAGE_H / 2)) / 70.0)),
    )

    alt = pressed(VK_MENU)
    ctrl = pressed(VK_CONTROL)
    q = pressed(VK_KEY_Q)
    if ctrl and alt and q:
        # 静默退出过一次（没人知道是快捷键按的还是点菜单退的），留个日志
        print("[桌宠] Ctrl+Alt+Q → 退出", flush=True)
        st.quit = True
        return

    lbtn = pressed(VK_LBUTTON)
    inside = (x <= mx <= x + STAGE_W and y <= my <= y + STAGE_H)
    now = time.time()

    # 左键「按下」边沿：避免按住时每帧重复触发摸头
    if lbtn and not st.lbtn_down:
        st.lbtn_down = True
        if inside:
            if alt:
                st.dragging = True
                st.drag_offset = (mx - x, my - y)
            else:
                st.pet_until = now + 1.4
                st.shake_until = now + 0.5
                st.bubble_text = "嘿嘿，别戳我啦~"
                st.bubble_until = now + 2.2
    elif not lbtn and st.lbtn_down:
        st.lbtn_down = False
        st.dragging = False

    if st.dragging:
        dx, dy = st.drag_offset
        st.win_pos = [mx - dx, my - dy]

    # 右键：桌宠默认是「鼠标穿透」的，窗口收不到鼠标消息，
    # 所以同样用 GetAsyncKeyState 轮询（不装钩子）。
    # 指针在她身上按右键 -> 弹菜单（角色 / 性格 / 音色 / 退出）。
    rbtn = pressed(VK_RBUTTON)
    if rbtn and not st.rbtn_down:
        st.rbtn_down = True
        if inside:
            st.menu_at = (mx, my)
    elif not rbtn and st.rbtn_down:
        st.rbtn_down = False

    # 打字嘴动：轮询打字键，替代原来的全局键盘钩子
    for vk in TYPE_KEYS:
        if pressed(vk):
            st.typing_until = now + 0.28
            break


# ---------------------------------------------------------------- 菜单主人窗口
class MenuOwner:
    """一个离屏的 1x1 隐藏窗口，专门当弹出菜单的拥有者。

    桌宠本体带 WS_EX_NOACTIVATE（不让它抢焦点），SetForegroundWindow 对它无效；
    而 TrackPopupMenu 要求拥有者是**前台窗口**，否则菜单刚显示就被系统关掉——
    表现就是「右键点她没反应」「托盘右键也弹不出来、所以根本关不掉」。

    所以另开一个能当前台窗口的小窗口来当菜单主人：放在屏幕外(-32000)，
    用户看不见，但它能拿到前台资格。
    """

    def __init__(self):
        self.hwnd = None
        self._hinst = kernel32.GetModuleHandleW(None)
        self._wndproc = WNDPROC(self._on_message)

    def _on_message(self, hwnd, msg, wparam, lparam):
        return user32.DefWindowProcW(hwnd, msg, wparam, lparam)

    def create(self) -> bool:
        wc = WNDCLASSEXW()
        wc.cbSize = ctypes.sizeof(WNDCLASSEXW)
        wc.lpfnWndProc = self._wndproc
        wc.hInstance = self._hinst
        wc.lpszClassName = "HaruMenuOwner"
        user32.RegisterClassExW(ctypes.byref(wc))   # 重复注册会失败，忽略
        # 注意：这里**不能**加 WS_EX_NOACTIVATE —— 它必须能当前台窗口
        self.hwnd = user32.CreateWindowExW(
            WS_EX_TOOLWINDOW, "HaruMenuOwner", "HaruMenuOwner", WS_OVERLAPPED,
            0, 0, 1, 1, None, None, self._hinst, None)
        if not self.hwnd:
            return False
        # 挪到屏幕外再显示：SetForegroundWindow 对可见窗口最靠谱，
        # 而用户看不见它（1x1，坐标 -32000）。
        user32.SetWindowPos(self.hwnd, wintypes.HWND(HWND_TOPMOST),
                            -32000, -32000, 1, 1, SWP_NOACTIVATE)
        user32.ShowWindow(self.hwnd, SW_SHOWNOACTIVATE)
        return True

    def close(self) -> None:
        if self.hwnd:
            try:
                user32.DestroyWindow(self.hwnd)
            except Exception:
                pass
            self.hwnd = None


# ---------------------------------------------------------------- 分层窗口
class LayeredWindow:
    def __init__(self, x: int, y: int, state: State):
        self.state = state
        self.x, self.y = x, y
        state.win_pos = [x, y]
        self.hwnd = None
        self._hinst = kernel32.GetModuleHandleW(None)
        self._wndproc = WNDPROC(self._on_message)
        self._hdc_screen = None
        self._hdc_mem = None
        self._hbmp = None
        self._bits = None
        self._blend = BLENDFUNCTION(AC_SRC_OVER, 0, 255, AC_SRC_ALPHA)
        self._pt_src = wintypes.POINT(0, 0)

    def _on_message(self, hwnd, msg, wparam, lparam):
        if msg == WM_DESTROY:
            user32.PostQuitMessage(0)
            return 0
        if msg == WM_TRAY:
            mouse = int(lparam) & 0xFFFF
            if mouse == WM_RBUTTONUP:
                if self.state.tray is not None:
                    self.state.tray.show_menu()
            elif mouse == WM_LBUTTONUP:
                if self.state.on_menu is not None:
                    self.state.on_menu(CMD_TOGGLE_VISIBLE)
            return 0
        if msg == WM_COMMAND:
            if self.state.on_menu is not None:
                self.state.on_menu(int(wparam) & 0xFFFF)
            return 0
        return user32.DefWindowProcW(hwnd, msg, wparam, lparam)

    def create(self):
        wc = WNDCLASSEXW()
        wc.cbSize = ctypes.sizeof(WNDCLASSEXW)
        wc.lpfnWndProc = self._wndproc
        wc.hInstance = self._hinst
        wc.lpszClassName = "HaruDesktopPet"
        if not user32.RegisterClassExW(ctypes.byref(wc)):
            raise ctypes.WinError(ctypes.get_last_error())
        # WS_EX_TRANSPARENT 保持：窗口不抢鼠标消息，点击会穿透到桌面。
        # 交互全靠上面的纯轮询，不需要窗口收消息，也就不会影响指针手感。
        ex = WS_EX_LAYERED | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE | WS_EX_TRANSPARENT
        self.hwnd = user32.CreateWindowExW(
            ex, "HaruDesktopPet", "小团团", WS_POPUP,
            self.x, self.y, STAGE_W, STAGE_H, None, None, self._hinst, None)
        if not self.hwnd:
            raise ctypes.WinError(ctypes.get_last_error())
        user32.ShowWindow(self.hwnd, SW_SHOWNOACTIVATE)
        user32.SetWindowPos(self.hwnd, wintypes.HWND(HWND_TOPMOST), 0, 0, 0, 0,
                            SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE)

        self._hdc_screen = user32.GetDC(None)
        self._hdc_mem = gdi32.CreateCompatibleDC(self._hdc_screen)
        bmi = BITMAPINFO()
        bmi.bmiHeader.biSize = ctypes.sizeof(BITMAPINFOHEADER)
        bmi.bmiHeader.biWidth = STAGE_W
        bmi.bmiHeader.biHeight = -STAGE_H      # 负数 = top-down，和 PIL 行序一致
        bmi.bmiHeader.biPlanes = 1
        bmi.bmiHeader.biBitCount = 32
        bmi.bmiHeader.biCompression = BI_RGB
        bits = ctypes.c_void_p()
        self._hbmp = gdi32.CreateDIBSection(
            self._hdc_screen, ctypes.cast(ctypes.byref(bmi), ctypes.c_void_p),
            DIB_RGB_COLORS, ctypes.byref(bits), None, 0)
        if not self._hbmp or not bits.value:
            raise ctypes.WinError(ctypes.get_last_error())
        self._bits = bits.value
        gdi32.SelectObject(self._hdc_mem, self._hbmp)
        return self

    def present(self, img: Image.Image):
        """PIL RGBA → 预乘 alpha 的 BGRA DIB → UpdateLayeredWindow。"""
        arr = np.asarray(img.convert("RGBA"), dtype=np.uint8)
        a = arr[:, :, 3:4].astype(np.float32) / 255.0
        rgb = (arr[:, :, :3].astype(np.float32) * a).astype(np.uint8)
        bgra = np.concatenate([rgb[:, :, ::-1], arr[:, :, 3:4]], axis=2)
        bgra = np.ascontiguousarray(bgra)
        ctypes.memmove(self._bits, bgra.ctypes.data, bgra.nbytes)

        x, y = self.state.win_pos
        pt_dst = wintypes.POINT(int(x), int(y))
        size = wintypes.SIZE(STAGE_W, STAGE_H)
        ok = user32.UpdateLayeredWindow(
            self.hwnd, self._hdc_screen, ctypes.byref(pt_dst), ctypes.byref(size),
            self._hdc_mem, ctypes.byref(self._pt_src), 0,
            ctypes.byref(self._blend), ULW_ALPHA)
        return bool(ok)

    def set_click_through(self, on: bool) -> None:
        """开关鼠标穿透：关掉时点它才有反应（默认开，桌面点不到）。"""
        style = user32.GetWindowLongPtrW(self.hwnd, GWL_EXSTYLE)
        if on:
            style |= WS_EX_TRANSPARENT
        else:
            style &= ~WS_EX_TRANSPARENT
        user32.SetWindowLongPtrW(self.hwnd, GWL_EXSTYLE, style)

    def set_visible(self, visible: bool) -> None:
        user32.ShowWindow(self.hwnd, SW_SHOWNOACTIVATE if visible else SW_HIDE)

    def pump(self):
        """只泵本线程的系统消息；没有钩子回调，这里不会成为输入瓶颈。"""
        msg = wintypes.MSG()
        while user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, PM_REMOVE):
            if msg.message == WM_QUIT:
                self.state.quit = True
                break
            user32.TranslateMessage(ctypes.byref(msg))
            user32.DispatchMessageW(ctypes.byref(msg))

    def close(self):
        if self.hwnd:
            user32.DestroyWindow(self.hwnd)
        if self._hbmp:
            gdi32.DeleteObject(self._hbmp)
        if self._hdc_mem:
            gdi32.DeleteDC(self._hdc_mem)
        if self._hdc_screen:
            user32.ReleaseDC(None, self._hdc_screen)


# ---------------------------------------------------------------- 画面合成
def _font(size: int):
    for path in ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/msyhbd.ttc",
                 "C:/Windows/Fonts/simhei.ttf"):
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    return ImageFont.load_default()


class Renderer:
    def __init__(self, layers_dir=None, sprite_dir=None):
        self.LAYERS = Path(layers_dir) if layers_dir is not None else LAYERS
        self.started = time.time()
        self.meta = {}
        self.base = None
        self.parts = {}
        self.sprite = None
        self.portrait = None
        self.sprite_id = ""

        # 优先用精灵表（16 位像素萌娃）；没有才退回老的分层立绘
        sdir = Path(sprite_dir) if sprite_dir is not None else SPRITES
        if sdir.exists() and (sdir / "meta.json").exists():
            self.sprite_id = sdir.name
            self.sprite = self._load_sprites(sdir)
            pp = sdir / "portrait.png"
            if pp.exists():
                self.portrait = Image.open(pp).convert("RGBA")
            if self.sprite:
                print(f"[桌宠] 精灵表就绪：{'/'.join(self.sprite.keys())}", flush=True)
        if self.sprite is None:
            meta = json.loads((self.LAYERS / "meta.json").read_text(encoding="utf-8"))
            self.meta = meta
            self.base = Image.open(self.LAYERS / "base.png").convert("RGBA")
            self.base = self.base.resize((ART_W, ART_H), Image.LANCZOS)
            for key, m in meta.items():
                p = Image.open(self.LAYERS / f"{key}.png").convert("RGBA")
                w, h = max(1, int(round(m["w"] * S))), max(1, int(round(m["h"] * S)))
                self.parts[key] = (p.resize((w, h), Image.LANCZOS),
                                   m["x"] * S, m["y"] * S, w, h)
        self.bubble_font = _font(14)
        self.bubble_font_big = _font(18)

    def set_sprite(self, sprite_id: str) -> bool:
        """运行时换形象（客户在选择器页面里挑的）。返回是否真的换了。"""
        if not sprite_id or sprite_id == self.sprite_id:
            return False
        sdir = ROOT / "ui" / "assets" / sprite_id
        if not (sdir / "meta.json").exists():
            print(f"[桌宠] 形象 {sprite_id} 的素材还没生成，先不换", flush=True)
            return False
        try:
            sp = self._load_sprites(sdir)
        except Exception as exc:
            print(f"[桌宠] 换形象失败：{exc}", flush=True)
            return False
        if not sp:
            return False
        self.sprite = sp
        self.sprite_id = sprite_id
        pp = sdir / "portrait.png"
        self.portrait = Image.open(pp).convert("RGBA") if pp.exists() else None
        print(f"[桌宠] 换成形象 {sprite_id}：{'/'.join(self.sprite.keys())}", flush=True)
        return True

    @staticmethod
    def _load_sprites(sdir: Path):
        """读 ui/assets/pixelkid/meta.json + 各个动画目录下的帧。"""
        meta = json.loads((sdir / "meta.json").read_text(encoding="utf-8"))
        anims = {}
        for name, spec in (meta.get("anims") or {}).items():
            d = sdir / spec.get("dir", name)
            if not d.exists():
                continue
            files = sorted(d.glob("*.png"),
                           key=lambda q: int(q.stem) if q.stem.isdigit() else 0)
            frames = [Image.open(f).convert("RGBA") for f in files]
            if frames:
                anims[name] = {"frames": frames, "fps": spec.get("fps", 8),
                               "loop": spec.get("loop", True)}
        return anims

    # 待机时间轴（秒）：大部分时间安静待着 -> 偶尔淘气一小段 -> 偶尔抬头看 -> 偶尔挥手
    # 用户反馈：语速慢条斯理，画面却一直蹦蹦跳跳，对不上。所以把「闹」降成点缀。
    IDLE_CYCLE = 30.0
    IDLE_CALM = 20.0
    IDLE_PLAY = 3.5
    IDLE_LOOKUP = 3.0

    def _idle_anim(self, rel: float) -> str:
        anims = self.sprite
        calm = "stand" if "stand" in anims else "lookup"
        p = rel % self.IDLE_CYCLE
        c = int(rel // self.IDLE_CYCLE)
        if p < self.IDLE_CALM:
            return calm                     # 安静待着
        if p < self.IDLE_CALM + self.IDLE_PLAY:
            return "play"                   # 淘气一小段
        if p < self.IDLE_CALM + self.IDLE_PLAY + self.IDLE_LOOKUP:
            return "lookup"                 # 抬头看上方
        if c % 3 == 2:
            return "wave"                   # 每三轮挥一次手
        return calm

    def _sprite_frame(self, t: float, st: State):
        """按状态挑动画，再按时间挑帧。"""
        anims = self.sprite
        rel = t - self.started
        # 后端卡住时（软重建、内存吃紧换页、模型跑飞）电平会停更。
        # 而说话动画是**只按电平**选帧的，电平不变 = 整个 sprite 冻在同一帧，
        # 看起来就是「张着嘴、浑身僵硬一动不动」。
        # 所以：电平超过 0.35s 没更新就改用时间轴走动画，超过 1.5s 直接闭嘴。
        stale = False
        if st.talking and st.level_at:
            gap = t - st.level_at
            if gap > 0.35:
                stale = True
                if gap > 1.5:
                    st.talking = False
        if st.talking:
            name = "talk"                 # 说话 -> 转头对镜头张嘴
        elif t < st.pet_until:
            name = "wave"                 # 被摸头 -> 挥手卖萌
        elif rel < 5.0:
            name = "wave"                 # 刚开机打个招呼
        else:
            name = self._idle_anim(rel)
        spec = anims.get(name) or anims.get("play")
        if not spec:
            spec = next(iter(anims.values()))
        frames = spec["frames"]
        if name == "talk" and len(frames) >= 3 and not stale:
            # 嘴型跟着真实音量走：闭嘴 / 小口 / 大口 / 中口。
            # 后端每帧把播放中的电平推过来，嘴就不再是自顾自地闪。
            lv = st.level_s
            # 档位按真机实测的电平分布分的（抓 SSE 看到过 0.0001~0.2274）：
            # 词与词之间 0.000~0.002 -> 闭嘴；轻声 0.008~0.017 -> 小口；
            # 正常说话 0.04~0.09 -> 小口/大口之间；响 0.09~0.13 -> 大口；更响 -> 中口
            if lv < 0.020:
                idx = 0
            elif lv < 0.070:
                idx = 1
            elif lv < 0.130:
                idx = 2
            else:
                idx = 3
            idx %= len(frames)
        else:
            idx = int(rel * spec["fps"]) % len(frames)
        return frames[idx]

    def _sprite_char(self, t: float, st: State) -> Image.Image:
        """像素萌娃：贴在舞台底部居中，保留 16 位硬像素（NEAREST 缩放）。"""
        # 音量平滑：后端 7.5Hz 推一次，渲染 12~25fps，用指数平滑防抖
        st.level_s = st.level_s * 0.55 + st.level * 0.45
        char = Image.new("RGBA", (STAGE_W, STAGE_H), (0, 0, 0, 0))
        img = self._sprite_frame(t, st)
        max_h = STAGE_H - 110
        if img.height > max_h:
            s = max_h / float(img.height)
            img = img.resize((max(1, int(img.width * s)), max(1, int(img.height * s))),
                             Image.NEAREST)
        bob = int(-1.5 - 1.5 * math.sin((t - self.started) * 2 * math.pi / 3.6))
        x = (STAGE_W - img.width) // 2
        y = STAGE_H - img.height - 16 + bob
        char.alpha_composite(img, (x, y))
        if t < st.shake_until:
            char = char.rotate(4.0 * math.sin(t * 32), resample=Image.BICUBIC, expand=False)
        return char

    @staticmethod
    def _place(canvas: Image.Image, tile: Image.Image, cx: float, cy: float):
        x = int(round(cx - tile.width / 2))
        y = int(round(cy - tile.height / 2))
        canvas.paste(tile, (x, y), tile)

    def _transform(self, img: Image.Image, sx=1.0, sy=1.0, rot=0.0, dx=0.0, dy=0.0):
        if sx != 1.0 or sy != 1.0:
            img = img.resize((max(1, int(img.width * sx)), max(1, int(img.height * sy))),
                             Image.BILINEAR)
        if rot:
            img = img.rotate(rot, resample=Image.BICUBIC, expand=True)
        return img

    def _heart(self, d: ImageDraw.ImageDraw, x, y, size, color, alpha):
        r = size / 2
        d.ellipse((x - r, y - r, x, y), fill=color + (alpha,))
        d.ellipse((x, y - r, x + r, y), fill=color + (alpha,))
        d.polygon([(x - r, y), (x + r, y), (x, y + r * 1.6)], fill=color + (alpha,))

    def render(self, t: float, st: State) -> Image.Image:
        canvas = Image.new("RGBA", (STAGE_W, STAGE_H), (0, 0, 0, 0))
        # 呼吸：整体轻微上下浮动
        breath = -2.0 - 2.0 * math.sin(t * 2 * math.pi / 3.6)
        # 眨眼：每 4.6s 合眼 0.16s
        blink = 0.08 if (t % 4.6) < 0.16 else 1.0
        talking = st.talking or t < st.typing_until
        mouth_sy = (1.0 + 0.32 * math.sin(t * 22)) if talking else 0.62
        mouth_sx = (1.0 + 0.08 * math.cos(t * 19)) if talking else 0.9
        gx, gy = st.gaze

        if self.sprite is not None:
            char = self._sprite_char(t, st)
        else:
            char = Image.new("RGBA", (STAGE_W, STAGE_H), (0, 0, 0, 0))
            char.alpha_composite(self.base, (ART_X, ART_Y + int(breath)))
            for key, (img, ox, oy, w, h) in self.parts.items():
                cx = ART_X + ox + w / 2
                cy = ART_Y + oy + h / 2 + breath
                if key.startswith("eye"):
                    tile = self._transform(img, sy=blink, dx=gx, dy=gy)
                    self._place(char, tile, cx + gx, cy + gy * 0.6)
                elif key.startswith("brow"):
                    lift = -3 if talking else 0
                    rot = (-6 if key.endswith("L") else 6) if (talking or t < st.pet_until) else 0
                    tile = self._transform(img, rot=rot)
                    self._place(char, tile, cx, cy + lift)
                elif key == "mouth":
                    tile = self._transform(img, sx=mouth_sx, sy=mouth_sy,
                                           rot=2.0 * math.sin(t * 18) if talking else 0)
                    self._place(char, tile, cx, cy)
            if t < st.shake_until:
                char = char.rotate(4.0 * math.sin(t * 32), resample=Image.BICUBIC, expand=False)
        canvas.alpha_composite(char)

        d = ImageDraw.Draw(canvas)
        # 摸头/点击：冒小心心
        if t < st.pet_until:
            k = min(1.0, (st.pet_until - t) / 1.4)
            for i in range(3):
                self._heart(d, 150 + i * 26, 120 - int(24 * (1 - k)) - i * 8,
                            13, (0xD4, 0x53, 0x7E), int(220 * k))
        # 长时间没说话也没互动：打瞌睡
        if not talking and t > st.pet_until and t > st.bubble_until and (t % 9) > 6.5:
            d.text((262, 96), "z", font=self.bubble_font_big, fill=(0x6B, 0x62, 0x59, 220))
            d.text((280, 74), "z", font=self.bubble_font, fill=(0x6B, 0x62, 0x59, 180))

        # 气泡（SSE 文本 / 互动台词）
        if t < st.bubble_until and st.bubble_text:
            text = st.bubble_text
            lines, cur = [], ""
            for ch in text:
                cur += ch
                if len(cur) >= 15:
                    lines.append(cur)
                    cur = ""
            if cur:
                lines.append(cur)
            lines = lines[-3:]
            pad, lh = 9, 20
            tw = max([d.textlength(s, font=self.bubble_font) for s in lines] or [40])
            bw, bh = int(tw + pad * 2), len(lines) * lh + pad * 2 + 10
            bx = int(STAGE_W / 2 - bw / 2)
            by = max(2, 2)
            d.rounded_rectangle((bx, by, bx + bw, by + bh), radius=13,
                                fill=(255, 253, 247, 245), outline=(43, 38, 34, 255), width=2)
            d.polygon([(bx + bw / 2 - 8, by + bh), (bx + bw / 2 + 8, by + bh),
                       (bx + bw / 2, by + bh + 10)],
                      fill=(255, 253, 247, 245), outline=(43, 38, 34, 255))
            for i, line in enumerate(lines):
                d.text((bx + pad, by + pad + i * lh), line,
                       font=self.bubble_font, fill=(58, 51, 48, 255))
        return canvas


class ParamPetRenderer:
    """参数化渲染器的窗口侧适配层。

    接口和精灵表 Renderer 完全一样（render(t, st) -> Image），
    所以桌宠窗口可以随时在两版之间切换做对照——原图集 fallback 永远留着。

    渲染内容：PAD 连续情绪 -> SDF 图元实时计算绘制（无贴图）。
    """

    def __init__(self, seed: int = 42):
        from param.renderer import ParamRenderer
        self.impl = ParamRenderer(STAGE_W, STAGE_H, seed=seed)
        self.sprite_id = ""

    def set_sprite(self, sprite_id: str) -> bool:
        """参数化形象不依赖精灵表，换形象请求直接忽略。"""
        return False

    def render(self, t: float, st: State) -> Image.Image:
        return self.impl.render(t, st)


class LayeredPetRenderer:
    """v3 组件化分层渲染器的窗口侧适配层。

    和 ParamPetRenderer 同一个接口（render(t, st) -> Image），三档渲染
    可以随时切着对照：精灵表 -> 参数化 SDF(v2) -> 组件化分层(v3)。

    这里做的是「窗口世界 -> 渲染世界」的翻译：
        st.agent_state  -> PAD 情绪目标（idle/waiting/running/...）
        st.gaze         -> 视线（像素 -> 连续向量，瞳孔跟着鼠标走）
        st.talking      -> 说话（嘴巴张开）
        st.win_pos      -> 拖动窗口时给身体一个惯性冲量（她会被甩一下）
    """

    def __init__(self, seed: int = 42):
        # 必须用 desktop.layered.xxx 整包导入：v3 内部用了 ..param.pad
        # 这种「上一级包」的相对导入，直接 import layered 会炸
        # （attempted relative import beyond top-level package）。
        from desktop.layered.renderer import LayeredRenderer
        self.impl = LayeredRenderer(seed=seed)
        self.sprite_id = ""
        self._last_state = ""
        self._last_t = None
        self._last_pos = None

    def set_sprite(self, sprite_id: str) -> bool:
        """组件化形象不依赖精灵表，换形象请求直接忽略。"""
        return False

    def render(self, t: float, st: State) -> Image.Image:
        now = time.time()
        dt = 0.04 if self._last_t is None else max(0.001, min(0.05,
                                                             now - self._last_t))
        self._last_t = now

        state = str(getattr(st, "agent_state", "") or "")
        if state and state != self._last_state:
            self.impl.set_state(state)
            self._last_state = state
            print(f"[桌宠] 情绪 -> {state}（PAD {self.impl.pad_target}）",
                  flush=True)

        # 视线：窗口给的像素偏移 -> -1..1 的连续向量
        gx, gy = getattr(st, "gaze", (0.0, 0.0))
        gaze = (max(-1.0, min(1.0, float(gx) / 4.0)),
                max(-1.0, min(1.0, float(gy) / 3.0)))

        talking = bool(getattr(st, "talking", False)) or \
            now < float(getattr(st, "typing_until", 0.0) or 0.0)

        # 拖动窗口 -> 身体惯性（她会被甩一下，围巾晚半拍跟上）
        pos = tuple(getattr(st, "win_pos", (0, 0)) or (0, 0))
        if self._last_pos is not None:
            dx = float(pos[0]) - float(self._last_pos[0])
            dy = float(pos[1]) - float(self._last_pos[1])
            if abs(dx) > 0.5 or abs(dy) > 0.5:
                self.impl.impulse(dx * 0.22, dy * 0.22, dtilt=dx * 0.0016)
        self._last_pos = pos

        self.impl.update(dt, None, gaze=gaze, talking=talking)
        return self.impl.render(now, st)


# ---------------------------------------------------------------- SSE 客户端
def _sse_listener(url: str, st: State, on_data, stop: threading.Event):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    while not stop.is_set():
        try:
            req = urllib.request.Request(url, headers={"Accept": "text/event-stream"})
            with opener.open(req, timeout=10) as resp:
                for raw in resp:
                    if stop.is_set():
                        break
                    line = raw.decode("utf-8", "ignore").strip()
                    if not line.startswith("data:"):
                        continue
                    try:
                        on_data(json.loads(line[5:].strip()), st)
                    except Exception:
                        pass
        except Exception:
            time.sleep(1.0)     # 后端还没起来就静默重试，绝不影响窗口显示


def on_speak(obj, st: State):
    s = obj.get("state")
    if s == "start":
        st.talking = True
        st.level = 0.0
        st.level_s = 0.0
        st.level_at = time.time()
    elif s == "frame":
        st.talking = True
        st.phoneme = obj.get("p", "")
        st.level_at = time.time()
        try:
            st.level = float(obj.get("lv", 0.0) or 0.0)
        except (TypeError, ValueError):
            st.level = 0.0
    elif s == "end":
        st.talking = False
        st.level = 0.0
        st.level_s = 0.0
    elif s == "character":
        sp = str(obj.get("sprite") or "")
        if sp:
            st.sprite_id = sp


def on_event(obj, st: State):
    text = (obj.get("text") or "").strip()
    if text:
        st.bubble_text = text
        st.bubble_until = time.time() + 5.0
    # agent 状态：参数化渲染版靠它决定情绪（PAD 目标值）。
    # 只有非空才覆盖，普通聊天消息不会把状态清掉。
    s = str(obj.get("state") or "").strip()
    if s:
        st.agent_state = s
        st.agent_state_at = time.time()


# ---------------------------------------------------------------- 身上右键菜单
def _catalog() -> dict | None:
    """角色清单（形象 / 性格 / 音色）。后端没起也能读。"""
    try:
        from pet.characters import catalog
        return catalog()
    except Exception:
        return None


def build_pet_menu(cat: dict | None) -> list:
    """桌宠身上的右键菜单**结构**（纯函数，好自检）。

    项格式跟 tray.show_popup_menu 一致：
    ("item", 命令号, 文字) / ("sub", 0, 文字, [子项]) / ("sep", 0, None)
    """
    cat = cat or {}
    items: list = []
    chars = cat.get("characters") or []
    if chars:
        items.append(("sub", 0, "选择角色", [
            ("item", CMD_CHARACTER_BASE + i,
             c["name"] + "（" + (c.get("title") or "") + "）")
            for i, c in enumerate(chars)]))
    personas = cat.get("personas") or []
    if personas:
        items.append(("sub", 0, "选择性格", [
            ("item", CMD_PERSONA_BASE + i,
             (pp.get("name") or pp["id"]) + " · " + pp["id"])
            for i, pp in enumerate(personas)]))
    voices = cat.get("voices") or []
    if voices:
        items.append(("sub", 0, "选择音色", [
            ("item", CMD_VOICE_BASE + i,
             vv["name"] + ("（缺文件）" if not vv.get("ready") else ""))
            for i, vv in enumerate(voices)]))
    if cat:
        items.append(("item", CMD_OPEN_SELECTOR, "打开角色选择页…"))
        items.append(("sep", 0, None))
    items.append(("item", CMD_TOGGLE_VISIBLE, "隐藏桌宠"))
    items.append(("item", CMD_TOGGLE_MUTE, "静音"))
    items.append(("sep", 0, None))
    # 顺序有讲究：菜单在屏幕下方放不下会**向上翻转**，此时鼠标抬起的位置
    # 正好落在菜单最后一项上（右键不移动就松开 = 直接选中）。
    # 所以最危险的那项不能放最后，「退出桌宠」保持末位。
    items.append(("item", CMD_QUIT_RELEASE, "退出并释放后端内存"))
    items.append(("item", CMD_QUIT, "退出桌宠"))
    return items


def show_pet_menu(hwnd, x: int, y: int) -> int:
    """桌宠身上的右键菜单。返回选中的命令 id（0 = 没选）。"""
    return show_popup_menu(build_pet_menu(_catalog() or {}), x, y, hwnd)


def resolve_menu_command(cmd: int, cat: dict | None) -> dict | None:
    """菜单命令号 -> 发给后端的 spec。None = 不是换角色（走 on_menu）。

    整套角色连形象一起换；性格 / 音色只带自己那一轴，
    另外两轴后端保持当前值（选择页的规矩）。
    """
    cat = cat or {}
    chars = cat.get("characters") or []
    personas = cat.get("personas") or []
    voices = cat.get("voices") or []
    if CMD_CHARACTER_BASE <= cmd < CMD_PERSONA_BASE:
        idx = cmd - CMD_CHARACTER_BASE
        if idx < len(chars):
            cc = chars[idx]
            return {"character": cc["id"], "sprite": cc["sprite"]}
        return None
    if CMD_PERSONA_BASE <= cmd < CMD_VOICE_BASE:
        idx = cmd - CMD_PERSONA_BASE
        if idx < len(personas):
            return {"persona": personas[idx]["id"]}
        return None
    if CMD_VOICE_BASE <= cmd < CMD_OPEN_SELECTOR:
        idx = cmd - CMD_VOICE_BASE
        if idx < len(voices):
            return {"voice": voices[idx]["id"]}
        return None
    return None


def apply_character(spec: dict, st: State, port: int) -> None:
    """把选择发给后端。

    性格/音色是**会话级**设定，后端要重建会话才生效；
    形象是桌宠侧的事，后端会推 SSE 事件过来重载精灵表。
    """
    st.bubble_text = "换好啦~"
    st.bubble_until = time.time() + 2.0
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/character",
            data=json.dumps(spec, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"})
        with opener.open(req, timeout=8) as resp:
            resp.read()
    except Exception:
        st.bubble_text = "后端没连上，先启动 main.py"
        st.bubble_until = time.time() + 3.0


def release_backend(port: int) -> str:
    """让后端自己收工退出：模型、音频、麦克风全放掉，内存立刻还回系统。

    只关桌宠窗口腾不出内存 —— 122B 的模型还在后端进程里占着几十 GB 内存
    和十几 GB 显存，进程不退，内存就一直挂着。这里打 /shutdown，
    后端主循环收工后进程退出，内存和显存才真的回来。

    返回 'ok' / 'no-backend' / 'error: ...'。
    """
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/shutdown", data=b"{}",
            headers={"Content-Type": "application/json"})
        with opener.open(req, timeout=8) as resp:
            resp.read()
        return "ok"
    except Exception as exc:
        reason = str(exc)
        if "refused" in reason or "10061" in reason:
            return "no-backend"
        return f"error: {reason}"


# ---------------------------------------------------------------- 入口
def _cursor_monitor_rect():
    """鼠标当前所在显示器的矩形（虚拟屏幕逻辑坐标）。取不到就返回 None。

    注意：这里**必须用 wintypes.POINT / wintypes.RECT**。
    本模块在文件头给 user32.GetCursorPos 设过 argtypes = [LP_POINT]，
    如果这里自己定义一个结构不同的 POINT 再传进去，ctypes 会抛
    "expected LP_POINT instance instead of POINT" —— 异常被 except 吞掉，
    函数返回 None，于是「跟随鼠标所在屏幕」这条逻辑**从来没生效过**：
    她一直待在启动时算出来的位置（在左边那块屏上），
    用户在右边那块屏干活时就只看见「后台在跑、没有形象」。
    """
    try:
        import ctypes
        from ctypes import wintypes

        user32.GetCursorPos.argtypes = [ctypes.POINTER(wintypes.POINT)]
        user32.GetCursorPos.restype = wintypes.BOOL
        user32.MonitorFromPoint.argtypes = [wintypes.POINT, wintypes.DWORD]
        user32.MonitorFromPoint.restype = wintypes.HANDLE
        class MONITORINFO(ctypes.Structure):
            _fields_ = [("cbSize", wintypes.DWORD),
                        ("rcMonitor", wintypes.RECT),
                        ("rcWork", wintypes.RECT),
                        ("dwFlags", wintypes.DWORD)]

        user32.GetMonitorInfoW.argtypes = [wintypes.HANDLE,
                                           ctypes.POINTER(MONITORINFO)]
        user32.GetMonitorInfoW.restype = wintypes.BOOL

        pt = wintypes.POINT()
        if not user32.GetCursorPos(ctypes.byref(pt)):
            return None
        hmon = user32.MonitorFromPoint(pt, 2)      # MONITOR_DEFAULTTONEAREST
        if not hmon:
            return None
        mi = MONITORINFO()
        mi.cbSize = ctypes.sizeof(MONITORINFO)
        if not user32.GetMonitorInfoW(hmon, ctypes.byref(mi)):
            return None
        r = mi.rcMonitor
        return (r.left, r.top, r.right, r.bottom)
    except Exception as exc:
        print("[桌宠] 读鼠标所在屏幕失败：%r" % (exc,), flush=True)
    return None


def _monitor_of_point(x: int, y: int):
    """点所在的显示器矩形（虚拟屏幕逻辑坐标）。取不到就返回 None。"""
    try:
        import ctypes
        from ctypes import wintypes

        class MONITORINFO(ctypes.Structure):
            _fields_ = [("cbSize", wintypes.DWORD),
                        ("rcMonitor", wintypes.RECT),
                        ("rcWork", wintypes.RECT),
                        ("dwFlags", wintypes.DWORD)]

        user32.GetCursorPos.argtypes = [ctypes.POINTER(wintypes.POINT)]
        user32.GetCursorPos.restype = wintypes.BOOL
        user32.MonitorFromPoint.argtypes = [wintypes.POINT, wintypes.DWORD]
        user32.MonitorFromPoint.restype = wintypes.HANDLE
        user32.GetMonitorInfoW.argtypes = [wintypes.HANDLE,
                                           ctypes.POINTER(MONITORINFO)]
        user32.GetMonitorInfoW.restype = wintypes.BOOL

        hmon = user32.MonitorFromPoint(wintypes.POINT(int(x), int(y)), 2)
        if not hmon:
            return None
        mi = MONITORINFO()
        mi.cbSize = ctypes.sizeof(MONITORINFO)
        if not user32.GetMonitorInfoW(hmon, ctypes.byref(mi)):
            return None
        r = mi.rcMonitor
        return (r.left, r.top, r.right, r.bottom)
    except Exception:
        pass
    return None


def _follow_cursor_screen(st) -> bool:
    """鼠标换到另一块屏，就把她挪过去。返回 True = 挪了。

    只在启动时摆一次位置是不够的：老大在右边屏干活、她停在左边屏，
    他看到的就是「只是后台在跑、没有形象」——这正是用户报的现象。
    现在改成实时跟随鼠标所在屏（拖动她的时候不跟）。
    """
    if getattr(st, "dragging", False):
        return False
    mon = _cursor_monitor_rect()
    if not mon:
        return False
    cur = getattr(st, "pet_monitor", None)
    if cur is None:
        st.pet_monitor = mon
        return False
    if mon == cur:
        return False
    x, y = st.win_pos
    st.win_pos = [x + (mon[0] - cur[0]), y + (mon[1] - cur[1])]
    st.pet_monitor = mon
    print("[桌宠] 鼠标换屏了，把她挪到新屏幕上：(%d, %d)"
          % (st.win_pos[0], st.win_pos[1]), flush=True)
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description="小团团 · 透明桌面悬浮宠")
    ap.add_argument("--x", type=int, default=None)
    ap.add_argument("--y", type=int, default=None)
    ap.add_argument("--port", type=int, default=8999, help="Haru SSE 后端端口")
    ap.add_argument("--offline", action="store_true", help="不连后端，只跑形象 + 键鼠互动")
    ap.add_argument("--layers", default=None,
                    help="分层立绘目录覆盖，如 --layers ui/assets/pixelcat/layers（默认 ui/assets/boy/layers）")
    ap.add_argument("--sprite", default=None,
                    help="精灵表目录覆盖（默认 ui/assets/pixelkid，16 位像素萌娃）")
    ap.add_argument("--no-sprite", dest="sprite", action="store_false",
                    help="不用精灵表，退回分层立绘")
    ap.add_argument("--renderer", choices=("sprite", "param", "layered"),
                    default="sprite",
                    help="渲染方式：sprite=原图集（默认，托盘可随时切换），"
                         "param=参数化 SDF 渲染（v2），"
                         "layered=组件化分层渲染（v3，推荐）")
    ap.add_argument("--self-test", action="store_true", help="建窗渲染 3 帧后自动退出")
    ap.add_argument("--seconds", type=float, default=0.0, help="运行多少秒后自动退出（0=常驻）")
    ap.add_argument("--no-hooks", action="store_true",
                    help="（兼容保留）已默认零全局钩子，鼠标/键盘零延迟")
    ap.add_argument("--no-tray", action="store_true", help="不建托盘图标")
    args = ap.parse_args()

    sw = user32.GetSystemMetrics(0) or 1920
    sh = user32.GetSystemMetrics(1) or 1080
    x = args.x if args.x is not None else sw - STAGE_W - 60
    y = args.y if args.y is not None else sh - STAGE_H - 80

    cfg = load_config()
    if args.x is None and isinstance(cfg.get("x"), int):
        x = cfg["x"]
    if args.y is None and isinstance(cfg.get("y"), int):
        y = cfg["y"]
    # 多屏：她停在别的屏幕上就没人看得见（用户报「只是后台在跑、没有形象」）。
    # 所以存档位置不在**鼠标当前那块屏**上时，挪到那块屏的右下角。
    if args.x is None and args.y is None:
        mon = _cursor_monitor_rect()
        if mon:
            L, T, R, B = mon
            if not (L <= x < R and T <= y < B):
                x = R - STAGE_W - 30
                y = B - STAGE_H - 20
                print(f"[桌宠] 原来在 ({int(cfg.get('x', -1))}, "
                      f"{int(cfg.get('y', -1))})，不在你现在用的屏幕上，"
                      f"挪到 ({x}, {y})", flush=True)
    print(f"[桌宠] 位置 ({x}, {y})，屏幕 {sw}x{sh}；"
          "Alt+左键拖动可以挪她", flush=True)

    st = State()
    # 记下她现在待在哪块屏（鼠标换屏时按这个差值把她挪过去）
    st.pet_monitor = _monitor_of_point(x + STAGE_W // 2, y + STAGE_H // 2)
    win = LayeredWindow(x, y, st)
    try:
        win.create()
    except Exception as exc:
        print(f"[桌宠] 创建透明窗口失败：{exc}", flush=True)
        return 1
    # 菜单主人：桌宠本体不能当前台窗口，右键菜单得另找一个主人
    owner = MenuOwner()
    if owner.create():
        print("[桌宠] 菜单主人窗口就绪（屏幕外 1x1，用户看不见）。", flush=True)
    else:
        owner = None
    sprite_arg = args.sprite if args.sprite is not False else None
    if sprite_arg:
        _p = Path(sprite_arg)
        if not _p.exists():
            _alt = ROOT / "ui" / "assets" / sprite_arg
            if _alt.exists():
                sprite_arg = str(_alt)
    renderer = Renderer(args.layers, sprite_arg)
    # 三套渲染器共存，随时对照切换；原图集永远留着当 fallback
    rend = {"mode": args.renderer, "param": None, "layered": None}
    if rend["mode"] == "param":
        try:
            rend["param"] = ParamPetRenderer()
            print("[桌宠] 参数化渲染已启用：情绪由 PAD 连续参数实时绘制（无贴图）。",
                  flush=True)
        except Exception as exc:
            print(f"[桌宠] 参数化渲染启动失败，回退精灵表：{exc}", flush=True)
            rend["mode"] = "sprite"
    elif rend["mode"] == "layered":
        try:
            rend["layered"] = LayeredPetRenderer()
            print("[桌宠] 组件化分层渲染已启用（v3）：头/身/围巾/五官分层实时绘制，"
                  "情绪由 PAD 连续参数驱动。", flush=True)
        except Exception as exc:
            print(f"[桌宠] 组件化渲染启动失败，回退精灵表：{exc}", flush=True)
            rend["mode"] = "sprite"

    # ---- 托盘 / 右键菜单 / 开机自启 / 位置持久化
    st.click_through = bool(cfg.get("click_through", True))
    win.set_click_through(st.click_through)

    def on_menu(cmd: int) -> None:
        if cmd == CMD_TOGGLE_VISIBLE:
            st.visible = not st.visible
            win.set_visible(st.visible)
            print(f"[桌宠] {'显示' if st.visible else '隐藏'}", flush=True)
        elif cmd == CMD_TOGGLE_CLICKTHROUGH:
            st.click_through = not st.click_through
            win.set_click_through(st.click_through)
            print(f"[桌宠] 鼠标穿透 {'开' if st.click_through else '关'}", flush=True)
        elif cmd == CMD_TOGGLE_AUTOSTART:
            on = not autostart_enabled()
            set_autostart(on)
            print(f"[桌宠] 开机自启 {'开' if on else '关'}", flush=True)
        elif cmd == CMD_TOGGLE_MUTE:
            st.muted = not st.muted
            try:
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                req = urllib.request.Request(
                    f"http://127.0.0.1:{args.port}/mute",
                    data=json.dumps({"muted": st.muted}).encode("utf-8"),
                    headers={"Content-Type": "application/json"})
                opener.open(req, timeout=3).close()
            except Exception:
                pass
            print(f"[桌宠] 静音 {'开' if st.muted else '关'}", flush=True)
        elif cmd == CMD_TOGGLE_RENDERER:
            order = ["sprite", "param", "layered"]
            names = {"sprite": "精灵表（原图集）",
                     "param": "参数化 SDF（v2）",
                     "layered": "组件化分层（v3）"}
            try:
                idx = order.index(rend["mode"])
            except ValueError:
                idx = 0
            nxt = order[(idx + 1) % len(order)]
            if nxt == "param" and rend["param"] is None:
                try:
                    rend["param"] = ParamPetRenderer()
                except Exception as exc:
                    print(f"[桌宠] 参数化渲染启动失败：{exc}", flush=True)
                    return
            elif nxt == "layered" and rend["layered"] is None:
                try:
                    rend["layered"] = LayeredPetRenderer()
                except Exception as exc:
                    print(f"[桌宠] 组件化渲染启动失败：{exc}", flush=True)
                    return
            rend["mode"] = nxt
            print(f"[桌宠] 渲染方式：{names[nxt]}", flush=True)
        elif cmd == CMD_QUIT:
            st.quit = True
            print("[桌宠] 窗口退出了。后端还在跑（模型占着内存），"
                  "要腾内存请选「退出并释放后端内存」。", flush=True)
        elif cmd == CMD_QUIT_RELEASE:
            # 不在菜单回调里直接发 HTTP：托盘菜单是在窗口过程里调的，
            # 塞个网络请求进去会卡住窗口。置个标记，主循环下一轮再处理。
            st.release_backend = True
            print("[桌宠] 正在关闭后端（释放模型占用的内存/显存）…", flush=True)

    st.on_menu = on_menu
    if not args.no_tray:
        tray = TrayIcon(win.hwnd, on_menu,
                        menu_owner=(owner.hwnd if owner else win.hwnd),
                        state_provider=lambda: {"visible": st.visible,
                                                "click_through": st.click_through,
                                                "muted": st.muted,
                                                "renderer_mode": rend["mode"],
                                                "autostart": autostart_enabled()})
        if tray.create():
            st.tray = tray
            print("[桌宠] 托盘图标就绪：左键显隐，右键菜单（显示/穿透/自启/静音/退出）。", flush=True)
        else:
            print("[桌宠] 托盘图标创建失败（不影响桌宠本体）。", flush=True)

    stop = threading.Event()
    if not args.offline:
        base = f"http://127.0.0.1:{args.port}"
        # 后端可能已经选好角色了，开窗先跟它对齐
        try:
            _op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with _op.open(base + "/characters", timeout=3) as _resp:
                _cat = json.loads(_resp.read().decode("utf-8"))
            _cur = (_cat.get("current") or {}).get("sprite") or ""
            if _cur:
                st.sprite_id = _cur
        except Exception:
            pass
        for url, fn in ((base + "/speak", on_speak), (base + "/events", on_event)):
            threading.Thread(target=_sse_listener, args=(url, st, fn, stop),
                             daemon=True).start()

    print("[桌宠] 小团团已上桌：透明 / 置顶 / 鼠标穿透。", flush=True)
    print("[桌宠] 零全局钩子：鼠标键盘完全不拦截，不会再飘。", flush=True)
    print("[桌宠] 鼠标移动 → 眼睛跟随；点它 → 冒心心；打字 → 嘴巴动；Alt+左键拖动；Ctrl+Alt+Q 退出。", flush=True)
    print(f"[桌宠] SSE 后端 {'关闭' if args.offline else f'http://127.0.0.1:{args.port}'}"
          "（没开后端也能玩，气泡/说话嘴型会自动延后生效）", flush=True)

    frames = 0
    started = time.time()
    try:
        while not st.quit:
            win.pump()
            poll_input(st)
            _follow_cursor_screen(st)
            if st.quit:
                break
            if st.release_backend:
                st.release_backend = False
                _r = release_backend(args.port)
                if _r == "ok":
                    print("[桌宠] 后端已收工，模型内存正在释放…", flush=True)
                elif _r == "no-backend":
                    print("[桌宠] 后端本来就没在跑，没什么要释放的。", flush=True)
                else:
                    print(f"[桌宠] 关后端失败：{_r}", flush=True)
                st.quit = True
                break
            # 客户换了形象 -> 重载精灵表（不用重启窗口）；参数化版不依赖精灵表
            if (rend["mode"] == "sprite" and st.sprite_id
                    and st.sprite_id != renderer.sprite_id):
                renderer.set_sprite(st.sprite_id)
            # agent 的「完成 / 出错」表情显示几秒后回到 idle
            if (st.agent_state in ("done", "error")
                    and time.time() - st.agent_state_at > 8.0):
                st.agent_state = "idle"
            # 在她身上按了右键 -> 弹菜单
            if st.menu_at is not None:
                mmx, mmy = st.menu_at
                st.menu_at = None
                cmd = show_pet_menu(owner.hwnd if owner else win.hwnd, mmx, mmy)
                if cmd:
                    cat = _catalog() or {}
                    spec = resolve_menu_command(cmd, cat)
                    if spec:
                        if spec.get("sprite"):
                            st.sprite_id = spec["sprite"]   # 形象本地立刻换
                        apply_character(spec, st, args.port)
                    elif cmd == CMD_OPEN_SELECTOR:
                        webbrowser.open(f"http://127.0.0.1:{args.port}/character.html")
                    else:
                        on_menu(cmd)
            t0 = time.time()
            if rend["mode"] == "param" and rend["param"] is not None:
                frame = rend["param"].render(t0, st)
            elif rend["mode"] == "layered" and rend["layered"] is not None:
                frame = rend["layered"].render(t0, st)
            else:
                frame = renderer.render(t0, st)
            ok = win.present(frame)
            frames += 1
            if not ok and frames <= 2:
                print(f"[桌宠] UpdateLayeredWindow 失败：{ctypes.get_last_error()}", flush=True)
            if args.self_test and frames >= 3:
                print(f"[桌宠] 自检通过：{frames} 帧渲染成功", flush=True)
                break
            if args.seconds and time.time() - started >= args.seconds:
                print(f"[桌宠] 运行 {args.seconds:.1f}s / {frames} 帧，退出", flush=True)
                break
            now = time.time()
            # 待机时降到 IDLE_FPS，少占 CPU；有互动/说话/拖动时满帧保证跟手
            active = (st.talking or now < st.typing_until or now < st.pet_until
                      or now < st.shake_until or now < st.bubble_until or st.dragging)
            dt = 1.0 / (FPS if active else IDLE_FPS) - (now - t0)
            if dt > 0:
                time.sleep(dt)
    except KeyboardInterrupt:
        print("\n[桌宠] 退出", flush=True)
    finally:
        stop.set()
        try:
            save_config({"x": st.win_pos[0], "y": st.win_pos[1],
                         "click_through": st.click_through})
        except Exception:
            pass
        if st.tray is not None:
            st.tray.destroy()
        if owner is not None:
            owner.close()
        win.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
