# -*- coding: utf-8 -*-
"""G 方案下：startScreencast 推送式能不能比轮询 captureScreenshot 快。"""
import base64, io, json, shutil, subprocess, tempfile, time, urllib.request
from pathlib import Path
from PIL import Image

HTML = Path(r"D:\WorkSpaces\MiniMax\desktop-pet\小柚桌宠_精修版1\小柚桌宠_精修版\deskpet.html")
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
W, H = 260, 360

ud = tempfile.mkdtemp(prefix="cdp_sc_")
proc = subprocess.Popen([
    CHROME, "--headless=new", "--remote-debugging-port=0",
    "--user-data-dir=" + ud, "--window-size=%d,%d" % (W, H),
    "--force-device-scale-factor=1", "--hide-scrollbars",
    "--no-first-run", "--no-default-browser-check",
    "--disable-background-timer-throttling",
    "--disable-backgrounding-occluded-windows",
    "--disable-renderer-backgrounding",
    "--use-angle=gl", "--enable-unsafe-swiftshader",
    "--disable-gpu-compositing",
    HTML.as_uri() + "?transparent=1&ui=0"],
    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

pf = Path(ud) / "DevToolsActivePort"
port = 0
for _ in range(200):
    if pf.exists():
        t = pf.read_text().strip().splitlines()
        if len(t) >= 2: port = int(t[0]); break
    time.sleep(0.25)

ws_url = None
for _ in range(100):
    try:
        for t in json.loads(urllib.request.urlopen("http://127.0.0.1:%d/json/list" % port, timeout=10).read().decode()):
            if t.get("type") == "page": ws_url = t["webSocketDebuggerUrl"]; break
        if ws_url: break
    except Exception: pass
    time.sleep(0.25)

import websocket
ws = websocket.create_connection(ws_url, timeout=40)
_id = [0]; events = []
def cmd(method, params=None, timeout=40):
    _id[0] += 1; mid = _id[0]
    ws.send(json.dumps({"id": mid, "method": method, "params": params or {}}))
    t0 = time.time()
    while True:
        if time.time() - t0 > timeout: raise RuntimeError("timeout " + method)
        msg = json.loads(ws.recv())
        if msg.get("id") == mid:
            if "error" in msg: raise RuntimeError(str(msg["error"]))
            return msg.get("result", {})
        if "method" in msg: events.append(msg)

cmd("Page.enable"); cmd("Runtime.enable")
cmd("Emulation.setDeviceMetricsOverride", {
    "width": W, "height": H, "deviceScaleFactor": 1, "mobile": False})
cmd("Emulation.setDefaultBackgroundColorOverride", {
    "color": {"r": 0, "g": 0, "b": 0, "a": 0}})
time.sleep(6.0)

print("--- startScreencast ---")
t0 = time.time()
cmd("Page.startScreencast", {"format": "png", "maxWidth": W, "maxHeight": H,
       "everyNthFrame": 1})
frames = []
while time.time() - t0 < 8 and len(frames) < 40:
    ws.settimeout(0.3)
    try:
        msg = json.loads(ws.recv())
        if msg.get("method") == "Page.screencastFrame":
            frames.append((time.time(), base64.b64decode(msg["params"]["data"])))
            try: cmd("Page.screencastFrameAck", {"sessionId": msg["params"]["sessionId"]})
            except Exception: pass
    except Exception:
        pass
    finally:
        ws.settimeout(40)
el = time.time() - t0
print("frames=%d in %.1fs -> %.1f fps" % (len(frames), el, len(frames) / max(el, 0.001)))
if frames:
    im = Image.open(io.BytesIO(frames[-1][1])).convert("RGBA")
    a = im.getchannel("A"); h = a.histogram()
    ncol = len(im.convert("RGB").getcolors(maxcolors=1000000) or [])
    print("  last: colors=%d opaque=%d transp=%d" % (ncol, h[255], h[0]))
    Path(r"D:\WorkSpaces\MiniMax\Haru\logs\cdp_screencast2.png").write_bytes(frames[-1][1])

ws.close(); proc.kill(); shutil.rmtree(ud, ignore_errors=True)
print("PROBE6_DONE")
