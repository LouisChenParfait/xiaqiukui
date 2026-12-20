# -*- coding: utf-8 -*-
"""对比：startScreencast 能不能走 GPU 路径；顺便测软件渲染的真实帧率。"""
import base64, io, json, shutil, subprocess, sys, tempfile, threading, time, urllib.request
from pathlib import Path
from PIL import Image

HTML = Path(r"D:\WorkSpaces\MiniMax\desktop-pet\小柚桌宠_精修版1\小柚桌宠_精修版\deskpet.html")
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
W, H = 260, 360
OUT = Path(r"D:\WorkSpaces\MiniMax\Haru\logs")


class CDP:
    def __init__(self, extra_flags):
        self.ud = tempfile.mkdtemp(prefix="cdp_s_")
        self.proc = subprocess.Popen([
            CHROME, "--headless=new", "--remote-debugging-port=0",
            "--user-data-dir=" + self.ud, "--window-size=%d,%d" % (W, H),
            "--force-device-scale-factor=1", "--hide-scrollbars",
            "--no-first-run", "--no-default-browser-check",
        ] + extra_flags + [HTML.as_uri() + "?transparent=1&ui=0"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        pf = Path(self.ud) / "DevToolsActivePort"
        self.port = 0
        for _ in range(160):
            if pf.exists():
                t = pf.read_text().strip().splitlines()
                if len(t) >= 2:
                    self.port = int(t[0]); break
            time.sleep(0.25)
        if not self.port: raise RuntimeError("no port")
        ws_url = None
        for _ in range(80):
            try:
                for t in json.loads(urllib.request.urlopen("http://127.0.0.1:%d/json/list" % self.port, timeout=10).read().decode()):
                    if t.get("type") == "page":
                        ws_url = t["webSocketDebuggerUrl"]; break
                if ws_url: break
            except Exception: pass
            time.sleep(0.25)
        import websocket
        self.ws = websocket.create_connection(ws_url, timeout=40)
        self._id = [0]; self.events = []
        self.cmd("Page.enable"); self.cmd("Runtime.enable")
        self.cmd("Emulation.setDeviceMetricsOverride", {
            "width": W, "height": H, "deviceScaleFactor": 1, "mobile": False})
        self.cmd("Emulation.setDefaultBackgroundColorOverride", {
            "color": {"r": 0, "g": 0, "b": 0, "a": 0}})

    def cmd(self, method, params=None, timeout=40):
        self._id[0] += 1; mid = self._id[0]
        self.ws.send(json.dumps({"id": mid, "method": method, "params": params or {}}))
        t0 = time.time()
        while True:
            if time.time() - t0 > timeout: raise RuntimeError("timeout " + method)
            msg = json.loads(self.ws.recv())
            if msg.get("id") == mid:
                if "error" in msg: raise RuntimeError(str(msg["error"]))
                return msg.get("result", {})

    def poll_events(self):
        self.ws.settimeout(0.05)
        try:
            while True:
                msg = json.loads(self.ws.recv())
                if "method" in msg: self.events.append(msg)
        except Exception:
            pass
        finally:
            self.ws.settimeout(40)

    def close(self):
        try: self.ws.close()
        except Exception: pass
        self.proc.kill(); shutil.rmtree(self.ud, ignore_errors=True)


def stats(tag, raw):
    im = Image.open(io.BytesIO(raw)).convert("RGBA")
    a = im.getchannel("A"); h = a.histogram()
    rgb = im.convert("RGB").getcolors(maxcolors=1000000) or []
    print("  %-22s bytes=%6d opaque=%6d transp=%6d colors=%d" % (
        tag, len(raw), h[255], h[0], len(rgb)))
    return im


print("=== E: GPU flags + startScreencast ===")
c = CDP(["--use-angle=gl", "--enable-unsafe-swiftshader"])
time.sleep(5.0)
frames = []
c.cmd("Page.startScreencast", {"format": "png", "quality": 90,
       "maxWidth": W, "maxHeight": H, "everyNthFrame": 1})
t0 = time.time()
while time.time() - t0 < 6 and len(frames) < 12:
    c.poll_events()
    for e in c.events[:]:
        if e.get("method") == "Page.screencastFrame":
            d = e["params"]["data"]
            frames.append(base64.b64decode(d))
            c.events.remove(e)
            try: c.cmd("Page.screencastFrameAck", {"sessionId": e["params"]["sessionId"]})
            except Exception: pass
    time.sleep(0.05)
print("  screencast frames:", len(frames))
if frames:
    stats("screencast frame", frames[-1])
    (OUT / "cdp_screencast.png").write_bytes(frames[-1])
c.close()

print("=== F: swiftshader + captureScreenshot 测帧率 ===")
c = CDP(["--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
time.sleep(5.0)
times = []
for i in range(10):
    t0 = time.time()
    raw = base64.b64decode(c.cmd("Page.captureScreenshot", {"format": "png"}).get("data"))
    times.append(time.time() - t0)
    time.sleep(0.02)
times.sort()
print("  capture times: min=%.0fms med=%.0fms max=%.0fms" % (
    times[0] * 1000, times[len(times) // 2] * 1000, times[-1] * 1000))
print("  -> 理论上限 %.1f fps（含每次截图往返）" % (1.0 / (times[len(times) // 2] + 0.02)))
im = stats("swiftshader capture", raw)
(OUT / "cdp_swiftshader.png").write_bytes(raw)
c.close()
print("PROBE4_DONE")
