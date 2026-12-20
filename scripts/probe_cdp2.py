# -*- coding: utf-8 -*-
"""诊断：无头 Chrome 里 WebGL 到底渲染了没有、视口多大、query 参数读到了没。"""
import base64, json, shutil, subprocess, sys, tempfile, time, urllib.request
from pathlib import Path

HTML = Path(r"D:\WorkSpaces\MiniMax\desktop-pet\小柚桌宠_精修版1\小柚桌宠_精修版\deskpet.html")
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
W, H = 260, 360

ud = tempfile.mkdtemp(prefix="cdp_probe2_")
proc = subprocess.Popen([
    CHROME, "--headless=new", "--remote-debugging-port=0",
    "--user-data-dir=" + ud,
    "--window-size=%d,%d" % (W, H),
    "--force-device-scale-factor=1",
    "--hide-scrollbars", "--no-first-run", "--no-default-browser-check",
    "--use-angle=gl", "--enable-unsafe-swiftshader",
    "--disable-lcd-text",
    HTML.as_uri() + "?transparent=1&ui=0",
], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

pf = Path(ud) / "DevToolsActivePort"
port = 0
for _ in range(120):
    if pf.exists():
        t = pf.read_text().strip().splitlines()
        if len(t) >= 2:
            port = int(t[0]); break
    time.sleep(0.25)
if not port:
    print("NO_PORT"); proc.kill(); sys.exit(1)

ws_url = None
for _ in range(60):
    try:
        for t in json.loads(urllib.request.urlopen("http://127.0.0.1:%d/json/list" % port, timeout=10).read().decode()):
            if t.get("type") == "page":
                ws_url = t["webSocketDebuggerUrl"]; break
        if ws_url: break
    except Exception:
        pass
    time.sleep(0.25)

import websocket
ws = websocket.create_connection(ws_url, timeout=30)
_id = [0]
def cmd(method, params=None):
    _id[0] += 1; mid = _id[0]
    ws.send(json.dumps({"id": mid, "method": method, "params": params or {}}))
    while True:
        msg = json.loads(ws.recv())
        if msg.get("id") == mid:
            if "error" in msg:
                raise RuntimeError(str(msg["error"]))
            return msg.get("result", {})

cmd("Page.enable")
cmd("Runtime.enable")
cmd("Emulation.setDeviceMetricsOverride", {
    "width": W, "height": H, "deviceScaleFactor": 1, "mobile": False})
cmd("Emulation.setDefaultBackgroundColorOverride", {"color": {"r": 0, "g": 0, "b": 0, "a": 0}})
time.sleep(5.0)

def ev(expr):
    r = cmd("Runtime.evaluate", {"expression": expr, "returnByValue": True})
    res = r.get("result", {})
    if res.get("subtype") == "error":
        return "ERR: " + str(res.get("description"))[:200]
    return res.get("value")

print("search        =", repr(ev("location.search")))
print("innerW/H      =", ev("innerWidth + \"x\" + innerHeight"))
print("dpr           =", ev("devicePixelRatio"))
print("canvas count  =", ev("document.querySelectorAll('canvas').length"))
print("canvas size   =", ev("(function(){var c=document.querySelector('canvas'); return c? c.width+\"x\"+c.height : 'none'})()"))
print("body bg       =", ev("getComputedStyle(document.body).backgroundColor"))
print("petReady      =", ev("!!window.__petReady"))
print("render calls  =", ev("(function(){try{return window.pet._debug.renderer.info.render.calls}catch(e){return 'ERR'}})()"))
print("render tris   =", ev("(function(){try{return window.pet._debug.renderer.info.render.triangles}catch(e){return 'ERR'}})()"))
print("gl ctx        =", ev("(function(){try{var g=window.pet._debug.renderer.getContext(); var d=g.getExtension('WEBGL_debug_renderer_info'); return d? g.getParameter(d.UNMASKED_RENDERER_WEBGL) : g.getParameter(g.RENDERER)}catch(e){return 'ERR'}})()"))
print("scene children=", ev("window.pet._debug.scene.children.length"))
print("cam pos/fov   =", ev("(function(){var c=window.pet._debug.camera; return c.position.toArray().map(function(v){return v.toFixed(2)}).join(',')+' fov='+c.fov.toFixed(1)+' asp='+c.aspect.toFixed(2)})()"))

r = cmd("Page.captureScreenshot", {"format": "png"})
raw = base64.b64decode(r.get("data"))
out = Path(r"D:\WorkSpaces\MiniMax\Haru\logs\cdp2.png")
out.write_bytes(raw)
from PIL import Image
im = Image.open(out).convert("RGBA")
a = im.getchannel("A")
h = a.histogram()
print("shot size     =", im.size, "bytes", len(raw))
print("alpha opaque  =", h[255], " transparent =", h[0], " bbox =", a.getbbox())
print("saved", out)

ws.close(); proc.kill(); shutil.rmtree(ud, ignore_errors=True)
print("PROBE2_DONE")
