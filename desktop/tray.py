r"""桌面壳的 Windows 集成：托盘图标、右键菜单、开机自启、位置持久化。

对标 KuroCat 的 src-tauri/src/tray.rs 与 win_autostart.rs：
本机没有 Rust 工具链，所以这里用纯 ctypes 调 Win32（Shell_NotifyIconW /
CreatePopupMenu / 追写注册表 Run 键），零新增依赖。

托盘菜单：

    显示 / 隐藏      临时把桌宠收起来
    鼠标穿透 开/关   关掉时点它才有反应（默认开，桌面点不到）
    开机自启 开/关   写 HKCU\Software\Microsoft\Windows\CurrentVersion\Run
    静音 开/关
    退出

全部只走 loopback / 本机注册表，不碰任何系统消息，输入链路零干扰。
"""

from __future__ import annotations

import ctypes
import json
import os
import sys
import traceback
from ctypes import wintypes
from pathlib import Path

user32 = ctypes.WinDLL("user32", use_last_error=True)
shell32 = ctypes.WinDLL("shell32", use_last_error=True)
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

# ---- Win32 常量
NIM_ADD, NIM_MODIFY, NIM_DELETE = 0x00000000, 0x00000001, 0x00000002
NIF_MESSAGE, NIF_ICON, NIF_TIP = 0x00000001, 0x00000002, 0x00000004
NIF_INFO = 0x00000010
IMAGE_ICON = 1
LR_LOADFROMFILE, LR_DEFAULTSIZE = 0x00000010, 0x00000040
WM_APP = 0x8000
WM_NULL = 0x0000
WM_TRAY = WM_APP + 1
WM_COMMAND = 0x0111
WM_KEYDOWN, WM_KEYUP = 0x0100, 0x0101
VK_ESCAPE = 0x1B
WM_LBUTTONUP, WM_RBUTTONUP, WM_LBUTTONDBLCLK = 0x0202, 0x0205, 0x0203
MF_STRING, MF_SEPARATOR, MF_CHECKED = 0x0000, 0x0800, 0x0008
MF_POPUP = 0x0010
TPM_RIGHTBUTTON, TPM_RETURNCMD = 0x0002, 0x0100
SW_RESTORE = 9
MF_BYCOMMAND = 0x00000000

CMD_TOGGLE_VISIBLE = 1001
CMD_TOGGLE_CLICKTHROUGH = 1002
CMD_TOGGLE_AUTOSTART = 1003
CMD_TOGGLE_MUTE = 1004
CMD_QUIT = 1005
CMD_TOGGLE_RENDERER = 1006     # 精灵表 <-> 参数化程序渲染
CMD_QUIT_RELEASE = 1007         # 退出并释放后端内存（模型/音频全放掉）

# 桌宠身上右键菜单（形象 / 性格 / 音色 / 选择页）
CMD_CHARACTER_BASE = 2000        # 2000 + 预设序号
CMD_PERSONA_BASE = 2100          # 2100 + 性格序号
CMD_VOICE_BASE = 2200            # 2200 + 音色序号
CMD_OPEN_SELECTOR = 2300         # 打开角色选择页
CMD_OPEN_MEMORY = 2301           # 打开人设长期记忆编辑页

RUN_KEY = r"SoftwareMicrosoftWindowsCurrentVersionRun"
APP_NAME = "HaruDesktopPet"


class NOTIFYICONDATAW(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("hWnd", wintypes.HWND),
        ("uID", wintypes.UINT),
        ("uFlags", wintypes.UINT),
        ("uCallbackMessage", wintypes.UINT),
        ("hIcon", wintypes.HICON),
        ("szTip", wintypes.WCHAR * 128),
        ("dwState", wintypes.DWORD),
        ("dwStateMask", wintypes.DWORD),
        ("szInfo", wintypes.WCHAR * 256),
        ("uTimeoutOrVersion", wintypes.UINT),
        ("szInfoTitle", wintypes.WCHAR * 64),
        ("dwInfoFlags", wintypes.DWORD),
        ("guidItem", ctypes.c_byte * 16),
        ("hBalloonIcon", wintypes.HICON),
    ]


def _bind() -> None:
    shell32.Shell_NotifyIconW.argtypes = [ctypes.c_uint, ctypes.POINTER(NOTIFYICONDATAW)]
    shell32.Shell_NotifyIconW.restype = wintypes.BOOL
    user32.CreatePopupMenu.argtypes = []
    user32.CreatePopupMenu.restype = wintypes.HMENU
    user32.AppendMenuW.argtypes = [wintypes.HMENU, wintypes.UINT, ctypes.c_size_t,
                                   wintypes.LPCWSTR]
    user32.TrackPopupMenu.argtypes = [wintypes.HMENU, wintypes.UINT, ctypes.c_int,
                                      ctypes.c_int, ctypes.c_int, wintypes.HWND, wintypes.LPCVOID]
    user32.TrackPopupMenu.restype = wintypes.UINT
    user32.DestroyMenu.argtypes = [wintypes.HMENU]
    user32.SetForegroundWindow.argtypes = [wintypes.HWND]
    user32.SetForegroundWindow.restype = wintypes.BOOL
    user32.GetForegroundWindow.argtypes = []
    user32.GetForegroundWindow.restype = wintypes.HWND
    user32.IsWindow.argtypes = [wintypes.HWND]
    user32.IsWindow.restype = wintypes.BOOL
    user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND,
                                                 ctypes.POINTER(wintypes.DWORD)]
    user32.GetWindowThreadProcessId.restype = wintypes.DWORD
    user32.AttachThreadInput.argtypes = [wintypes.DWORD, wintypes.DWORD,
                                         wintypes.BOOL]
    user32.AttachThreadInput.restype = wintypes.BOOL
    user32.DestroyWindow.argtypes = [wintypes.HWND]
    kernel32.GetCurrentThreadId.argtypes = []
    kernel32.GetCurrentThreadId.restype = wintypes.DWORD
    user32.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM,
                                    wintypes.LPARAM]
    user32.LoadImageW.argtypes = [wintypes.HINSTANCE, wintypes.LPCWSTR, wintypes.UINT,
                                  ctypes.c_int, ctypes.c_int, wintypes.UINT]
    user32.LoadImageW.restype = wintypes.HANDLE
    user32.DestroyIcon.argtypes = [wintypes.HANDLE]
    user32.GetSystemMetrics.argtypes = [ctypes.c_int]
    user32.GetSystemMetrics.restype = ctypes.c_int
    kernel32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
    kernel32.GetModuleHandleW.restype = wintypes.HINSTANCE


_bind()


def make_icon_file(path: str | Path, size: int = 32) -> str:
    """用 PIL 现画一个橘猫小图标存成 .ico（没有素材也能有托盘图标）。"""
    path = Path(path)
    try:
        from PIL import Image, ImageDraw
        img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        pad = size // 12
        # 耳朵
        d.polygon([(pad, pad + 2), (pad + 2, 0), (pad + 5, pad + 3)],
                  fill=(0xE8, 0x8B, 0x2E, 255))
        d.polygon([(size - pad, pad + 2), (size - pad - 2, 0), (size - pad - 5, pad + 3)],
                  fill=(0xE8, 0x8B, 0x2E, 255))
        # 脸
        d.ellipse((pad, pad + 1, size - pad, size - pad), fill=(0xF2, 0xA9, 0x54, 255))
        # 眼
        d.ellipse((size * 0.28, size * 0.42, size * 0.40, size * 0.60),
                  fill=(0x3A, 0x33, 0x30, 255))
        d.ellipse((size * 0.60, size * 0.42, size * 0.72, size * 0.60),
                  fill=(0x3A, 0x33, 0x30, 255))
        # 鼻
        d.polygon([(size * 0.5 - 2, size * 0.63), (size * 0.5 + 2, size * 0.63),
                   (size * 0.5, size * 0.70)], fill=(0xD4, 0x53, 0x7E, 255))
        # 须
        for y in (0.70, 0.76):
            d.line((size * 0.12, size * y, size * 0.34, size * y + 1),
                   fill=(0x8A, 0x6B, 0x60, 255), width=1)
            d.line((size * 0.88, size * y, size * 0.66, size * y + 1),
                   fill=(0x8A, 0x6B, 0x60, 255), width=1)
        img.save(path, format="ICO", sizes=[(size, size)])
        return str(path)
    except Exception:
        return ""


class TrayIcon:
    """托盘图标 + 右键菜单。"""

    def __init__(self, hwnd, on_command, *, state_provider=None, tooltip="Haru 桌宠",
                 icon_path: str | Path | None = None, menu_owner=None):
        self.hwnd = hwnd
        self.on_command = on_command
        # 菜单主人：得是「能当前台窗口」的隐藏窗口，否则 TrackPopupMenu
        # 会把菜单刚显示就关掉（表现：右键没反应）。
        self.menu_owner = menu_owner or hwnd
        self.state_provider = state_provider or (lambda: {})
        self.tooltip = tooltip
        self.icon_path = Path(icon_path) if icon_path else None
        self._nid = NOTIFYICONDATAW()
        self._added = False

    def create(self) -> bool:
        if self.icon_path is None:
            tmp = Path(os.environ.get("TEMP", ".")) / "haru_pet_tray.ico"
            self.icon_path = tmp
        if not self.icon_path.exists():
            made = make_icon_file(self.icon_path)
            if not made:
                return False
        hinst = kernel32.GetModuleHandleW(None)
        hicon = user32.LoadImageW(hinst, str(self.icon_path), IMAGE_ICON, 0, 0,
                                   LR_LOADFROMFILE | LR_DEFAULTSIZE)
        if not hicon:
            return False
        nid = NOTIFYICONDATAW()
        nid.cbSize = ctypes.sizeof(NOTIFYICONDATAW)
        nid.hWnd = self.hwnd
        nid.uID = 1
        nid.uFlags = NIF_MESSAGE | NIF_ICON | NIF_TIP
        nid.uCallbackMessage = WM_TRAY
        nid.hIcon = hicon
        nid.szTip = self.tooltip[:127]
        self._nid = nid
        self._hicon = hicon
        ok = shell32.Shell_NotifyIconW(NIM_ADD, ctypes.byref(nid))
        self._added = bool(ok)
        return self._added

    def destroy(self) -> None:
        if self._added:
            shell32.Shell_NotifyIconW(NIM_DELETE, ctypes.byref(self._nid))
            self._added = False
        try:
            if getattr(self, "_hicon", None):
                user32.DestroyIcon(self._hicon)
        except Exception:
            pass

    # ---- 菜单 ----------------------------------------------------------
    def show_menu(self) -> None:
        st = self.state_provider() or {}
        menu = user32.CreatePopupMenu()
        try:
            user32.AppendMenuW(menu, MF_STRING, CMD_TOGGLE_VISIBLE,
                               "隐藏桌宠" if st.get("visible", True) else "显示桌宠")
            user32.AppendMenuW(menu, MF_SEPARATOR, 0, None)
            user32.AppendMenuW(menu, MF_STRING | (MF_CHECKED if st.get("click_through", True) else 0),
                               CMD_TOGGLE_CLICKTHROUGH, "鼠标穿透")
            user32.AppendMenuW(menu, MF_STRING | (MF_CHECKED if st.get("autostart", False) else 0),
                               CMD_TOGGLE_AUTOSTART, "开机自启")
            user32.AppendMenuW(menu, MF_STRING | (MF_CHECKED if st.get("muted", False) else 0),
                               CMD_TOGGLE_MUTE, "静音")
            _mode = st.get("renderer_mode", "sprite")
            _names = {"sprite": "精灵表（原图集）",
                      "param": "参数化 SDF（v2）",
                      "layered": "组件化分层（v3）",
                      "webgl": "3D 桌宠（小柚）"}
            user32.AppendMenuW(menu, MF_STRING, CMD_TOGGLE_RENDERER,
                               "渲染方式：%s（点击切换）" % _names.get(_mode, _mode))
            user32.AppendMenuW(menu, MF_STRING, CMD_OPEN_MEMORY,
                               "人设长期记忆…")
            user32.AppendMenuW(menu, MF_SEPARATOR, 0, None)
            # 「退出」留末位：菜单向上翻转时，最后一项正好在鼠标抬起的位置
            user32.AppendMenuW(menu, MF_STRING, CMD_QUIT_RELEASE,
                               "退出并释放后端内存")
            user32.AppendMenuW(menu, MF_STRING, CMD_QUIT, "退出")
            prev = force_foreground(self.menu_owner)
            cmd = user32.TrackPopupMenu(menu, TPM_RIGHTBUTTON | TPM_RETURNCMD,
                                         0, 0, 0, self.menu_owner, None)
            user32.PostMessageW(self.menu_owner, WM_NULL, 0, 0)
            restore_foreground(prev)
            if cmd:
                try:
                    self.on_command(int(cmd))
                except Exception:
                    pass
        finally:
            user32.DestroyMenu(menu)


def build_menu(items) -> tuple:
    """把 items 结构变成真正的 Win32 菜单。返回 (hmenu, [子菜单句柄])。

    items 的格式：
        ("item", id, 文本)         普通项
        ("sep", 0, None)            分隔线
        ("sub", 0, 文本, 子项列表)   子菜单

    两个坑（都踩过）：

    1. 子菜单句柄要当「项 id」传给 AppendMenuW，而 AppendMenuW 的第三个参数
       声明的是 c_size_t，**必须传整数**。传 c_void_p 对象会抛 ArgumentError，
       而旧代码把异常吞了 -> 菜单一个都没建出来 -> 「右键点了没反应」。
    2. 子菜单句柄必须活到菜单销毁，否则弹出来是空的。
    """
    menu = user32.CreatePopupMenu()
    if not menu:
        raise OSError("CreatePopupMenu 失败")
    subs: list = []
    for it in items:
        kind = it[0]
        if kind == "sep":
            user32.AppendMenuW(menu, MF_SEPARATOR, 0, None)
            continue
        if kind == "sub":
            sub = user32.CreatePopupMenu()
            if not sub:
                raise OSError("CreatePopupMenu（子菜单）失败")
            subs.append(sub)
            for sit in it[3]:
                if sit[0] == "sep":
                    user32.AppendMenuW(sub, MF_SEPARATOR, 0, None)
                else:
                    user32.AppendMenuW(sub, MF_STRING, sit[1], sit[2])
            user32.AppendMenuW(menu, MF_POPUP,
                               ctypes.cast(sub, ctypes.c_void_p).value, it[2])
            continue
        user32.AppendMenuW(menu, MF_STRING, it[1], it[2])
    return menu, subs


def force_foreground(hwnd) -> int:
    """尽量把 hwnd 变成前台窗口，返回原来的前台窗口句柄（0 = 没有）。

    TrackPopupMenu 的硬性要求：拥有者必须是前台窗口，否则菜单刚显示就被
    系统关掉——表现就是「右键点了没反应」。

    桌宠本体带 WS_EX_NOACTIVATE（不让它抢焦点），SetForegroundWindow 对它无效，
    所以借 AttachThreadInput 临时接上前台线程再切；菜单关掉后用
    restore_foreground 把焦点还回去。
    """
    prev = 0
    try:
        prev = user32.GetForegroundWindow() or 0
        fg_tid = 0
        if prev:
            pid = wintypes.DWORD()
            fg_tid = user32.GetWindowThreadProcessId(prev, ctypes.byref(pid))
        cur_tid = kernel32.GetCurrentThreadId()
        attached = False
        if fg_tid and fg_tid != cur_tid:
            attached = bool(user32.AttachThreadInput(cur_tid, fg_tid, True))
        user32.SetForegroundWindow(hwnd)
        if attached:
            user32.AttachThreadInput(cur_tid, fg_tid, False)
    except Exception:
        pass
    return int(prev)


def restore_foreground(prev) -> None:
    """菜单关掉后把焦点还给原来的窗口。"""
    try:
        if prev and user32.IsWindow(prev):
            user32.SetForegroundWindow(prev)
    except Exception:
        pass


def cancel_foreign_menus() -> int:
    """关掉**别的程序**弹出来的菜单，返回关掉几个。

    桌宠窗口是鼠标穿透的（WS_EX_TRANSPARENT）：右键点在她身上时，
    这次右键**也会**被送到下层窗口（浏览器 / 资源管理器 / 终端），
    那边会弹出它自己的右键菜单。桌宠的菜单是后弹的，会被压在下面
    ——老大报的现象就是这个。

    关「别的程序的菜单」试过三种：
      * 抢前台 SetForegroundWindow：关不掉（跨进程只影响自己）
      * 给菜单窗口发 WM_CANCELMODE：关不掉
      * 给菜单窗口发 ESC：**能关掉**（菜单窗口收到 ESC 会结束跟踪）
    所以用 ESC。代价：ESC 是键盘事件，正在追踪状态的那个菜单也会收到，
    因此只能在**我们自己的菜单还没弹出来之前**调用
    （自己的菜单在追踪时收到 ESC，会跟着一起关掉）。
    """
    killed = 0

    EnumProc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def cb(hwnd, lparam):
        nonlocal killed
        buf = ctypes.create_unicode_buffer(64)
        user32.GetClassNameW(hwnd, buf, 64)
        # 弹出菜单的窗口类名固定是 #32768
        if buf.value == "#32768" and user32.IsWindowVisible(hwnd):
            user32.PostMessageW(hwnd, WM_KEYDOWN, VK_ESCAPE, 0)
            user32.PostMessageW(hwnd, WM_KEYUP, VK_ESCAPE, 0)
            killed += 1
        return True

    try:
        user32.EnumWindows(EnumProc(cb), 0)
    except Exception:
        pass
    return killed


def show_popup_menu(items, x: int = 0, y: int = 0, hwnd=None) -> int:
    """通用弹出菜单，返回选中的命令 id（没选返回 0）。"""
    try:
        menu, subs = build_menu(items)
    except Exception:
        # 这里**不能**静默吞异常：v3.3 就是这么把「菜单没建起来」
        # 变成了「右键没反应」，查了半天。
        traceback.print_exc()
        return 0
    try:
        prev = force_foreground(hwnd) if hwnd else 0
        cmd = user32.TrackPopupMenu(menu, TPM_RIGHTBUTTON | TPM_RETURNCMD,
                                     int(x), int(y), 0, hwnd, None)
        if hwnd:
            # 不发 WM_NULL 的话，菜单有时会「赖」在屏幕上不消失
            user32.PostMessageW(hwnd, WM_NULL, 0, 0)
            restore_foreground(prev)
        return int(cmd)
    except Exception:
        traceback.print_exc()
        return 0
    finally:
        for s in subs:
            try:
                user32.DestroyMenu(s)
            except Exception:
                pass
        user32.DestroyMenu(menu)


# ---------------------------------------------------------------- 开机自启
def autostart_enabled() -> bool:
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY) as k:
            try:
                val, _ = winreg.QueryValueEx(k, APP_NAME)
                return bool(val)
            except FileNotFoundError:
                return False
    except Exception:
        return False


def set_autostart(enabled: bool, command: str = "") -> bool:
    """写/删 HKCU Run 键。command 留空则用当前 python + 脚本路径拼。"""
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY, 0,
                            winreg.KEY_ALL_ACCESS) as k:
            if enabled:
                if not command:
                    command = default_autostart_command()
                winreg.SetValueEx(k, APP_NAME, 0, winreg.REG_SZ, command)
            else:
                try:
                    winreg.DeleteValue(k, APP_NAME)
                except FileNotFoundError:
                    pass
        return True
    except Exception:
        return False


def default_autostart_command() -> str:
    """开机自启命令行：pythonw + main.py + 桌面壳。"""
    root = Path(__file__).resolve().parent.parent
    pyw = Path(sys.executable).with_name("pythonw.exe")
    if not pyw.exists():
        pyw = Path(sys.executable)
    main_py = root / "main.py"
    pet_py = root / "desktop" / "pet_window.py"
    return (f'"{pyw}" "{main_py}" --chat > NUL 2>&1 & "{pyw}" "{pet_py}"')


# ---------------------------------------------------------------- 配置持久化
def config_path() -> Path:
    return Path(__file__).resolve().parent.parent / "desktop" / "pet_config.json"


def load_config() -> dict:
    try:
        p = config_path()
        if p.exists():
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
    except Exception:
        pass
    return {}


def save_config(cfg: dict) -> None:
    try:
        p = config_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass


if __name__ == "__main__":
    print("autostart enabled:", autostart_enabled())
    print("config:", load_config())