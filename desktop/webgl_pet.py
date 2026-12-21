# -*- coding: utf-8 -*-
# 3D 桌宠宿主：用无头 Chrome 跑 three.js 场景，用 CDP 推送式截帧，
# 合成进桌宠窗口那条 Win32 分层窗口。
#
# 为什么是「无头 Chrome + 截帧」而不是别的：
# - 3D 场景是 WebGL，PIL 画不了；WebView2 SDK 本机没有（只有 Runtime）。
# - 无头 Chrome + --disable-gpu-compositing 时，WebGL 画面能进截图通道，
#   而且用的是真 GPU 渲染（实测 56fps / 260x360）。
# - Page.startScreencast 是推送式的：浏览器渲染好就推一帧过来，
#   不用每帧往返一次（轮询 captureScreenshot 只有 10fps）。
#
# 帧从 CDP 拿，合成用 PIL，最后还是 UpdateLayeredWindow 那条路，
# 所以桌宠窗口的置顶/透明/拖拽/托盘/穿透全都不用改。

from __future__ import annotations

import base64
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from concurrent.futures import Future
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent

# 无头 Chrome 的启动参数。
# --disable-gpu-compositing 是关键：WebGL 照旧用 GPU 渲染，
# 但最终合成走软件路径，这样无头模式下截图才拿得到画面
# （不加上时截出来是一整块平色）。
CHROME_FLAGS = [
    "--headless=new",
    "--disable-gpu-compositing",
    "--use-angle=gl",
    "--enable-unsafe-swiftshader",
    "--force-device-scale-factor=1",
    "--hide-scrollbars",
    "--no-first-run",
    "--no-default-browser-check",
    "--disable-background-timer-throttling",
    "--disable-backgrounding-occluded-windows",
    "--disable-renderer-backgrounding",
    "--mute-audio",
]

CHROME_CANDIDATES = [
    r'C:\Program Files\Google\Chrome\Application\chrome.exe',
    r'C:\Program Files (x86)\Google\Chrome\Application\chrome.exe',
    r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe',
    r'C:\Program Files\Microsoft\Edge\Application\msedge.exe',
]


def find_chrome() -> str | None:
    for p in CHROME_CANDIDATES:
        if Path(p).is_file():
            return p
    return shutil.which('chrome') or shutil.which('msedge')


class CDP:
    """最小 CDP 客户端：一条 WebSocket 收发命令 + 事件。

    读事件和收命令响应都在后台线程里做。
    """

    def __init__(self, ws):
        self.ws = ws
        self._id = 0;
        self._pending: dict[int, Future] = {};
        self._lock = threading.Lock();
        self._send_lock = threading.Lock();
        self.on_event = None
        self._alive = True;
        self._thread = threading.Thread(target=self._reader, daemon=True, name='cdp-reader')
        self._thread.start();

    def _reader(self):
        while self._alive:
            try:
                raw = self.ws.recv()
            except Exception:
                break
            try:
                msg = json.loads(raw)
            except Exception:
                continue
            mid = msg.get('id')
            if mid is not None:
                fut = self._pending.pop(mid, None)
                if fut is not None and not fut.done():
                    if 'error' in msg:
                        fut.set_exception(RuntimeError(str(msg['error'])))
                    else:
                        fut.set_result(msg.get('result') or {})
            elif msg.get('method'):
                if self.on_event is not None:
                    try:
                        self.on_event(msg)
                    except Exception:
                        pass

    def call(self, method: str, params: dict | None = None, timeout: float = 30.0):
        with self._lock:
            self._id += 1;
            mid = self._id
            fut: Future = Future()
            self._pending[mid] = fut
        payload = json.dumps({'id': mid, 'method': method, 'params': params or {}})
        with self._send_lock:
            self.ws.send(payload)
        return fut.result(timeout=timeout)

    def send_only(self, method: str, params: dict | None = None) -> None:
        """只发不等。

        截帧确认（screencastFrameAck）必须用这个：
        等响应的活儿在读线程里，而读线程正等着自己发出去的确认，
        用 call() 等响应会直接死锁。
        """
        with self._lock:
            self._id += 1;
            mid = self._id
        payload = json.dumps({'id': mid, 'method': method, 'params': params or {}})
        with self._send_lock:
            self.ws.send(payload)

    def close(self):
        self._alive = False
        try:
            self.ws.close()
        except Exception:
            pass


class ChromePet:
    """无头 Chrome 里的 3D 桌宠。

    用法：
        pet = ChromePet(url, 260, 360)
        pet.start()
        img = pet.latest()      # PIL RGBA，透明背景
        pet.close()
    """

    def __init__(self, url: str, width: int = 260, height: int = 360, *,
                 chrome_path: str | None = None, ready_timeout: float = 45.0):
        self.url = url;
        self.width = int(width);
        self.height = int(height);
        self.chrome_path = chrome_path;
        self.ready_timeout = ready_timeout
        self.proc: subprocess.Popen | None = None;
        self.cdp: CDP | None = None;
        self._ud: str | None = None;
        self._frame: Image.Image | None = None;
        self._frame_at = 0.0;
        self._frames = 0;
        self._start_at = 0.0;
        self._lock = threading.Lock();
        self.ready = False;
        self.error = '';

    # -- 启动 ---------------------------------------------------------------
    def start(self) -> bool:
        chrome = self.chrome_path or find_chrome()
        if not chrome:
            self.error = '找不到 Chrome/Edge'
            return False
        self._ud = tempfile.mkdtemp(prefix='haru_pet3d_')
        cmd = [chrome, '--remote-debugging-port=0', '--user-data-dir=' + self._ud,
               '--window-size=%d,%d' % (self.width, self.height)]
        cmd += CHROME_FLAGS
        cmd.append(self.url)
        try:
            self.proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL,
                                         stderr=subprocess.DEVNULL)
        except Exception as exc:
            self.error = '起 Chrome 失败：%s' % exc;
            return False

        port = self._wait_port()
        if not port:
            self.error = 'Chrome 没起来（DevTools 端口没出现）'
            self.close()
            return False
        ws_url = self._wait_page(port)
        if not ws_url:
            self.error = '找不到页面 target'
            self.close()
            return False
        try:
            import websocket
        except ImportError:
            self.error = '缺 websocket 库'
            self.close()
            return False
        try:
            ws = websocket.create_connection(ws_url, timeout=40)
        except Exception as exc:
            self.error = '连 CDP 失败：%s' % exc;
            self.close()
            return False
        self.cdp = CDP(ws)
        self.cdp.on_event = self._on_event
        try:
            self.cdp.call('Page.enable', timeout=20)
            self.cdp.call('Runtime.enable', timeout=20)
            self._apply_emulation()
        except Exception as exc:
            self.error = 'CDP 初始化失败：%s' % exc;
            self.close()
            return False

        if not self._wait_ready():
            self.error = self.error or '页面没就绪（window.__petReady）'
            self.close()
            return False

        try:
            self.cdp.call('Page.startScreencast', {
                'format': 'png', 'maxWidth': self.width, 'maxHeight': self.height,
                'everyNthFrame': 1}, timeout=20)
        except Exception as exc:
            self.error = '开截帧失败：%s' % exc;
            self.close()
            return False
        self.ready = True;
        self._start_at = time.time();
        threading.Thread(target=self._emu_watchdog, daemon=True,
                         name='emu-watchdog').start()
        return True

    def _wait_port(self, timeout: float = 30.0) -> int:
        pf = Path(self._ud) / 'DevToolsActivePort'
        t0 = time.time()
        while time.time() - t0 < timeout:
            try:
                if pf.exists():
                    lines = pf.read_text().strip().splitlines()
                    if len(lines) >= 2:
                        return int(lines[0])
            except Exception:
                pass
            time.sleep(0.25)
        return 0

    def _wait_page(self, port: int, timeout: float = 30.0) -> str | None:
        t0 = time.time()
        while time.time() - t0 < timeout:
            try:
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                raw = opener.open('http://127.0.0.1:%d/json/list' % port, timeout=8).read()
                for t in json.loads(raw.decode('utf-8')):
                    if t.get('type') == 'page' and t.get('webSocketDebuggerUrl'):
                        return str(t['webSocketDebuggerUrl'])
            except Exception:
                pass
            time.sleep(0.25)
        return None

    def _wait_ready(self) -> bool:
        t0 = time.time()
        while time.time() - t0 < self.ready_timeout:
            try:
                r = self.cdp.call('Runtime.evaluate', {
                    'expression': '!!window.__petReady', 'returnByValue': True}, timeout=10)
                if (r.get('result') or {}).get('value'):
                    return True
            except Exception:
                pass
            time.sleep(0.3)
        return False

    # -- 帧 -----------------------------------------------------------------
    def _on_event(self, msg: dict) -> None:
        method = msg.get('method') or ''
        if method in ('Page.frameNavigated', 'Page.loadEventFired'):
            # 导航/加载完成会把透明底和视口覆盖清掉 -> 立刻补上。
            # 读线程里不能 call()（会等自己死锁），只能 send_only。
            self._send_emulation()
            return
        if method != 'Page.screencastFrame':
            return;
        p = msg.get('params') or {};
        data = p.get('data')
        if data:
            try:
                img = Image.open(io.BytesIO(base64.b64decode(data))).convert('RGBA')
            except Exception:
                img = None
            if img is not None:
                with self._lock:
                    self._frame = img
                    self._frame_at = time.time()
                    self._frames += 1
        # 必须确认，否则浏览器不再推下一帧
        sid = p.get('sessionId')
        if sid is not None:
            try:
                self.cdp.send_only('Page.screencastFrameAck', {'sessionId': sid})
            except Exception:
                pass

    def latest(self) -> Image.Image | None:
        """最新一帧（没有就返回 None）。"""
        with self._lock:
            return self._frame

    @property
    def fps(self) -> float:
        """从启动到现在平均每秒多少帧。"""
        with self._lock:
            n = self._frames
        if not self._start_at:
            return 0.0;
        return n / max(0.001, time.time() - self._start_at)

    # -- 控制 ---------------------------------------------------------------
    def _apply_emulation(self) -> None:
        """视口=舞台尺寸 + 默认背景透明（截图/推流才带 alpha）。

        这两个 CDP 覆盖会被导航/重载清掉：页面一跳转，桌宠就变成
        一整块白底（老大真机报过「alpha 镂空抠像没有了，成白背景了」）。
        所以启动时设一遍，Page.navigate 之后还要再设一遍。
        """
        # 视口精确等于舞台尺寸：截出来的帧可以直接贴，不用缩放
        self.cdp.call('Emulation.setDeviceMetricsOverride', {
            'width': self.width, 'height': self.height,
            'deviceScaleFactor': 1, 'mobile': False}, timeout=20)
        # 页面背景设为透明，截图才带 alpha（桌面宠要逐像素透明）
        self.cdp.call('Emulation.setDefaultBackgroundColorOverride', {
            'color': {'r': 0, 'g': 0, 'b': 0, 'a': 0}}, timeout=20)

    def _send_emulation(self) -> None:
        """透明底 + 视口覆盖，只发不等（可在读线程里调用）。"""
        cdp = self.cdp
        if cdp is None:
            return
        try:
            cdp.send_only('Emulation.setDeviceMetricsOverride', {
                'width': self.width, 'height': self.height,
                'deviceScaleFactor': 1, 'mobile': False})
            cdp.send_only('Emulation.setDefaultBackgroundColorOverride', {
                'color': {'r': 0, 'g': 0, 'b': 0, 'a': 0}})
        except Exception:
            pass

    def _emu_watchdog(self) -> None:
        """每隔 1.5 秒重发一次透明底覆盖。

        Emulation.setDefaultBackgroundColorOverride 跟着 CDP 会话走，
        页面重载/导航（甚至会话还活着时）都会把它清掉，一掉桌宠就成
        一整块白底（老大真机报过「alpha 镂空抠像没有了，成白背景了」）。
        掉了最多 1.5 秒就补回来。
        """
        while self.ready:
            time.sleep(1.5)
            cdp = self.cdp
            if not self.ready or cdp is None:
                break
            try:
                cdp.call('Emulation.setDefaultBackgroundColorOverride', {
                    'color': {'r': 0, 'g': 0, 'b': 0, 'a': 0}}, timeout=5)
            except Exception:
                pass

    def navigate(self, url: str) -> bool:
        # 让页面跳到另一个地址（不重启 Chrome）。
        # 用它把 3D 桌宠从 file:// 切回 http://127.0.0.1:port/：
        # file:// 页面里的 EventSource 连本机后端会被浏览器按跨域拒掉，
        # 台词、气泡、嘴型就全收不到（表现就是「她不说话」）。
        if self.cdp is None:
            return False
        try:
            self.cdp.call('Page.navigate', {'url': url}, timeout=20)
            # 导航会清掉透明底覆盖 -> 立刻重设，不然变白底
            try:
                self._apply_emulation()
            except Exception:
                pass
            return True
        except Exception as exc:
            self.error = '跳转失败：%s' % exc
            return False

    def evaluate(self, js: str, timeout: float = 10.0):
        '''在页面里执行 JS（用来调 window.pet 的 API）。'''
        if self.cdp is None:
            return None;
        try:
            r = self.cdp.call('Runtime.evaluate', {
                'expression': js, 'returnByValue': True}, timeout=timeout)
            return (r.get('result') or {}).get('value')
        except Exception:
            return None

    def evaluate_async(self, js: str) -> None:
        # 异步执行 JS：发出去就不等，主循环不等它。
        # 眼神追鼠标每 80ms 要推一次方向。用 evaluate() 等响应的话，
        # 渲染线程会被 CDP 往返卡住。send_only 发出去，响应落在读线程里
        # 没人管 —— 反正我们也不需要返回值。
        if self.cdp is None:
            return
        try:
            self.cdp.send_only('Runtime.evaluate', {
                'expression': js, 'returnByValue': True})
        except Exception:
            pass

    def set_emotion(self, emotion: str, intensity: float = 1.0) -> None:
        self.evaluate('window.pet && window.pet.setEmotion(%s)' % json.dumps(
            {'emotion': emotion, 'intensity': intensity}, ensure_ascii=False))

    def play_action(self, action: str) -> None:
        self.evaluate('window.pet && window.pet.playAction(%s)' % json.dumps(action))

    def say(self, text: str) -> None:
        self.evaluate('window.pet && window.pet.say(%s)' % json.dumps(text, ensure_ascii=False))

    def close(self) -> None:
        if self.cdp is not None:
            try:
                self.cdp.call('Page.stopScreencast', timeout=3)
            except Exception:
                pass;
            self.cdp.close()
            self.cdp = None;
        if self.proc is not None:
            try:
                self.proc.kill()
            except Exception:
                pass;
            self.proc = None;
        if self._ud:
            shutil.rmtree(self._ud, ignore_errors=True)
            self._ud = None;
        self.ready = False;


class WebGLPetRenderer:
    """桌宠窗口侧的适配层，接口和别的渲染器一样：render(t, st) -> Image。

    所以桌宠窗口可以随时在「立绘/参数化/分层」和「3D」之间切着对照。
    """

    def __init__(self, url: str, width: int = 260, height: int = 360, *,
                 fallback_img: Image.Image | None = None):
        self.url = url;
        self.width = width;
        self.height = height;
        self.fallback_img = fallback_img;
        self.pet = ChromePet(url, width, height);
        self.ok = False;
        self.error = '';

    def start(self) -> bool:
        self.ok = self.pet.start()
        if not self.ok:
            self.error = self.pet.error
        return self.ok

    def set_sprite(self, sprite_id: str) -> bool:
        '''3D 形象不依赖精灵表，换形象请求直接忽略。'''
        return False

    def navigate(self, url: str) -> bool:
        '''把 3D 页面从 file:// 切回 http://（台词/气泡/嘴型靠它）。

        桌宠壳比后端先起来时，页面只能先走 file://；后端就绪后靠这里
        跳一次。内层 ChromePet 才有 CDP，渲染器这边只做转发。
        '''
        try:
            return self.pet.navigate(url)
        except Exception as exc:
            self.error = '跳转失败：%s' % exc
            return False

    def evaluate_async(self, js: str) -> None:
        # 异步在页面里执行 JS（眼神追鼠标用）：发了就不等，主循环不卡。
        # 内层 ChromePet 才有 CDP，渲染器这边只做转发。
        try:
            self.pet.evaluate_async(js)
        except Exception:
            pass

    def render(self, t: float, st) -> Image.Image:
        img = self.pet.latest()
        if img is None:
            if self.fallback_img is not None:
                return self.fallback_img.copy()
            return Image.new('RGBA', (self.width, self.height), (0, 0, 0, 0))
        if img.size != (self.width, self.height):
            img = img.resize((self.width, self.height), Image.LANCZOS)
        return img

    def close(self) -> None:
        try:
            self.pet.close()
        except Exception:
            pass
