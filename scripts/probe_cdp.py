# -*- coding: utf-8 -*-
"""可行性验证：无头 Chrome 能不能渲染 deskpet.html 的 WebGL 场景并截出透明帧。"""
import base64, json, os, shutil, subprocess, sys, tempfile, time, urllib.request
from pathlib import Path

HTML = Path(r"D:\WorkSpaces\MiniMax\desktop-pet\小柚桌宠_精修版1\小柚桌宠_精修版\deskpet.html")
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
W, H = 240, 330

ud = tempfile.mkdtemp(prefix="cdp_probe_")
port = 0
proc = subprocess.Popen([
    CHROME, "--headless=new", "--remote-debugging-port=0",
    "--user-data-dir=" + ud,
    "--window-size=%d,%d" % (W, H),
    "--force-device-scale-factor=1",
    "--hide-scrollbars",
    "--no-first-run", "--no-default-browser-check",
    "--disable-gpu-sandbox",
    "--use-angle=gl",
    "--enable-unsafe-swiftshader",
    "--autoplay-policy=no-user-gesture-required",
    HTML.as_uri() + "?transparent=1&ui=0",
], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

# 等 DevToolsActivePort
pf = Path(ud) / "DevToolsActivePort"
for _ in range(120):
    if pf.exists():
        txt = pf.read_text().strip().splitlines()
        if len(txt) >= 2:
            port = int(txt[0]); break
    time.sleep(0.25)
if not port:
    print("NO_DEVTOOLS_PORT"); proc.kill(); sys.exit(1)
print("devtools port", port)

def http_json(path):
    return json.loads(urllib.request.urlopen("http://127.0.0.1:%d%s" % (port, path), timeout=10).read().decode())

ws_url = None
for _ in range(60):
    try:
        for t in http_json("/json/list"):
            if t.get("type") == "page":
                ws_url = t["webSocketDebuggerUrl"]; break
        if ws_url: break
    except Exception:
        pass
    time.sleep(0.25)
if not ws_url:
    print("NO_PAGE_TARGET"); proc.kill(); sys.exit(1)
print("ws", ws_url[:60])

import websocket
ws = websocket.create_connection(ws_url, timeout=30)
_id = [0]
def cmd(method, params=None):
    _id[0] += 1
    mid = _id[0]
    ws.send(json.dumps({"id": mid, "method": method, "params": params or {}}))
    while True:
        msg = json.loads(ws.recv())
        if msg.get("id") == mid:
            if "error" in msg:
                raise RuntimeError(str(msg["error"]))
            return msg.get("result", {})

print("enable", bool(cmd("Page.enable")))
cmd("Emulation.setDefaultBackgroundColorOverride", {"color": {"r": 0, "g": 0, "b": 0, "a": 0}})
time.sleep(4.0)

ready = cmd("Runtime.evaluate", {"expression": "!!window.__petReady", "returnByValue": True})
print("__petReady =", ready.get("result", {}).get("value"))
st = cmd("Runtime.evaluate", {"expression": "JSON.stringify(window.pet ? window.pet.getState() : {})", "returnByValue": True})
print("state =", (st.get("result", {}).get("value") or "")[:200])

for i in range(3):
    r = cmd("Page.captureScreenshot", {"format": "png", "captureBeyondViewport": False})
    data = r.get("data")
    raw = base64.b64decode(data)
    out = Path(r"D:\WorkSpaces\MiniMax\Haru\logs\cdp_probe_%d.png" % i)
    out.write_bytes(raw)
    print("frame", i, len(raw), "bytes ->", out.name)
    time.sleep(0.6)

# 检查 alpha 通道和内容
from PIL import Image
for i in range(3):
    p = Path(r"D:\WorkSpaces\MiniMax\Haru\logs\cdp_probe_%d.png" % i)
    im = Image.open(p).convert("RGBA")
    a = im.getchannel("A")
    bbox = a.getbbox()
    hist = a.histogram()
    opaque = hist[255]; transparent = hist[0]
    print("frame%d size=%s alpha_bbox=%s opaque=%d transparent=%d" % (i, im.size, bbox, opaque, transparent))

ws.close()
proc.kill()
shutil.rmtree(ud, ignore_errors=True)
print("PROBE_DONE")
