# -*- coding: utf-8 -*-
"""矩阵测试：哪种 Chrome 启动开关 / 截图方式能真正截到 WebGL 画面 + 透明背景。"""
import base64, io, json, shutil, subprocess, sys, tempfile, time, urllib.request
from pathlib import Path

HTML = Path(r"D:\WorkSpaces\MiniMax\desktop-pet\小柚桌宠_精修版1\小柚桌宠_精修版\deskpet.html")
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
W, H = 260, 360
from PIL import Image


class CDP:
    def __init__(self, extra_flags):
        self.ud = tempfile.mkdtemp(prefix="cdp_m_")
        self.proc = subprocess.Popen([
            CHROME, "--headless=new", "--remote-debugging-port=0",
            "--user-data-dir=" + self.ud,
            "--window-size=%d,%d" % (W, H),
            "--force-device-scale-factor=1", "--hide-scrollbars",
            "--no-first-run", "--no-default-browser-check",
            "--disable-features=CalculateNativeWinOcclusion",
        ] + extra_flags + [
            HTML.as_uri() + "?transparent=1&ui=0",
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        pf = Path(self.ud) / "DevToolsActivePort"
        port = 0
        for _ in range(160):
            if pf.exists():
                t = pf.read_text().strip().splitlines()
                if len(t) >= 2:
                    port = int(t[0]); break
            time.sleep(0.25)
        self.port = port
        if not port:
            raise RuntimeError("no devtools port")
        ws_url = None
        for _ in range(80):
            try:
                for t in json.loads(urllib.request.urlopen("http://127.0.0.1:%d/json/list" % port, timeout=10).read().decode()):
                    if t.get("type") == "page":
                        ws_url = t["webSocketDebuggerUrl"]; break
                if ws_url: break
            except Exception:
                pass
            time.sleep(0.25)
        import websocket
        self.ws = websocket.create_connection(ws_url, timeout=40)
        self._id = [0]
        self.cmd("Page.enable")
        self.cmd("Runtime.enable")
        self.cmd("Emulation.setDeviceMetricsOverride", {
            "width": W, "height": H, "deviceScaleFactor": 1, "mobile": False})
        self.cmd("Emulation.setDefaultBackgroundColorOverride", {
            "color": {"r": 0, "g": 0, "b": 0, "a": 0}})

    def cmd(self, method, params=None, timeout=40):
        self._id[0] += 1; mid = self._id[0]
        self.ws.send(json.dumps({"id": mid, "method": method, "params": params or {}}))
        t0 = time.time()
        while True:
            if time.time() - t0 > timeout:
                raise RuntimeError("timeout " + method)
            msg = json.loads(self.ws.recv())
            if msg.get("id") == mid:
                if "error" in msg:
                    raise RuntimeError(str(msg["error"]))
                return msg.get("result", {})

    def ev(self, expr):
        try:
            r = self.cmd("Runtime.evaluate", {"expression": expr, "returnByValue": True})
            res = r.get("result", {})
            if res.get("subtype") == "error":
                return "ERR"
            return res.get("value")
        except Exception as e:
            return "ERR:" + str(e)[:60]

    def shot(self, params):
        r = self.cmd("Page.captureScreenshot", params)
        return base64.b64decode(r.get("data"))

    def close(self):
        try: self.ws.close()
        except Exception: pass
        self.proc.kill()
        shutil.rmtree(self.ud, ignore_errors=True)


def analyze(tag, raw):
    im = Image.open(io.BytesIO(raw)).convert("RGBA")
    a = im.getchannel("A")
    h = a.histogram()
    rgb = im.convert("RGB")
    colors = rgb.getcolors(maxcolors=1000000) or []
    colors = sorted(colors, reverse=True)[:3]
    opaque = h[255]; transp = h[0]
    print("  %-28s size=%s bytes=%d opaque=%d transp=%d distinct_rgb=%d top=%s" % (
        tag, im.size, len(raw), opaque, transp, len(rgb.getcolors(maxcolors=1000000) or []),
        [c[1] for c in colors]))
    return im


CASES = [
    ("A gpu-gl default", ["--use-angle=gl", "--enable-unsafe-swiftshader"]),
    ("B swiftshader", ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"]),
    ("C disable-gpu", ["--disable-gpu", "--enable-unsafe-swiftshader"]),
    ("D in-process-gpu", ["--use-angle=gl", "--in-process-gpu", "--enable-unsafe-swiftshader"]),
]

for tag, flags in CASES:
    print("=== %s ===" % tag)
    try:
        c = CDP(flags)
        time.sleep(5.0)
        print("  tris=%s calls=%s ready=%s" % (c.ev("window.pet?window.pet._debug.renderer.info.render.triangles:'-'"),
              c.ev("window.pet?window.pet._debug.renderer.info.render.calls:'-'"),
              c.ev("!!window.__petReady")))
        try:
            analyze("capture fromSurface=1", c.shot({"format": "png"}))
        except Exception as e:
            print("  capture fromSurface=1 FAILED", e)
        try:
            analyze("capture fromSurface=0", c.shot({"format": "png", "fromSurface": False}))
        except Exception as e:
            print("  capture fromSurface=0 FAILED", e)
        c.close()
    except Exception as e:
        print("  CASE FAILED:", e)
