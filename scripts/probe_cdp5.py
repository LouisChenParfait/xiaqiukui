# -*- coding: utf-8 -*-
"""找一条既能截到 GPU 画面、又够快的路线。"""
import base64, io, json, shutil, subprocess, sys, tempfile, time, urllib.request
from pathlib import Path
from PIL import Image

HTML = Path(r"D:\WorkSpaces\MiniMax\desktop-pet\小柚桌宠_精修版1\小柚桌宠_精修版\deskpet.html")
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
W, H = 260, 360


def build(flags, headless=True, offscreen=False):
    ud = tempfile.mkdtemp(prefix="cdp_v_")
    base = [CHROME]
    if headless:
        base.append("--headless=new")
    else:
        base.append("--window-position=-32000,-32000")
    base += ["--remote-debugging-port=0", "--user-data-dir=" + ud,
             "--window-size=%d,%d" % (W, H),
             "--force-device-scale-factor=1", "--hide-scrollbars",
             "--no-first-run", "--no-default-browser-check",
             "--disable-background-timer-throttling",
             "--disable-backgrounding-occluded-windows",
             "--disable-renderer-backgrounding"]
    if offscreen:
        base.append("--window-position=-32000,-32000")
    base += flags + [HTML.as_uri() + "?transparent=1&ui=0"]
    proc = subprocess.Popen(base, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    pf = Path(ud) / "DevToolsActivePort"
    port = 0
    for _ in range(200):
        if pf.exists():
            t = pf.read_text().strip().splitlines()
            if len(t) >= 2: port = int(t[0]); break
        time.sleep(0.25)
    if not port: raise RuntimeError("no port")
    ws_url = None
    for _ in range(100):
        try:
            for t in json.loads(urllib.request.urlopen("http://127.0.0.1:%d/json/list" % port, timeout=10).read().decode()):
                if t.get("type") == "page":
                    ws_url = t["webSocketDebuggerUrl"]; break
            if ws_url: break
        except Exception: pass
        time.sleep(0.25)
    import websocket
    ws = websocket.create_connection(ws_url, timeout=40)
    _id = [0]
    def cmd(method, params=None):
        _id[0] += 1; mid = _id[0]
        ws.send(json.dumps({"id": mid, "method": method, "params": params or {}}))
        t0 = time.time()
        while True:
            if time.time() - t0 > 40: raise RuntimeError("timeout")
            msg = json.loads(ws.recv())
            if msg.get("id") == mid:
                if "error" in msg: raise RuntimeError(str(msg["error"]))
                return msg.get("result", {})
    cmd("Page.enable"); cmd("Runtime.enable")
    cmd("Emulation.setDeviceMetricsOverride", {
        "width": W, "height": H, "deviceScaleFactor": 1, "mobile": False})
    cmd("Emulation.setDefaultBackgroundColorOverride", {
        "color": {"r": 0, "g": 0, "b": 0, "a": 0}})
    return proc, ws, cmd, ud


def trial(tag, flags, headless=True, offscreen=False):
    print("=== %s ===" % tag)
    try:
        proc, ws, cmd, ud = build(flags, headless, offscreen)
        time.sleep(6.0)
        raw = base64.b64decode(cmd("Page.captureScreenshot", {"format": "png"}).get("data"))
        im = Image.open(io.BytesIO(raw)).convert("RGBA")
        a = im.getchannel("A"); h = a.histogram()
        ncol = len(im.convert("RGB").getcolors(maxcolors=1000000) or [])
        times = []
        for i in range(8):
            t0 = time.time()
            raw = base64.b64decode(cmd("Page.captureScreenshot", {"format": "png"}).get("data"))
            times.append(time.time() - t0)
            time.sleep(0.02)
        times.sort()
        print("  colors=%d opaque=%d transp=%d  capture med=%.0fms -> %.1f fps" % (
            ncol, h[255], h[0], times[len(times) // 2] * 1000,
            1.0 / (times[len(times) // 2] + 0.02)))
        (Path(r"D:\WorkSpaces\MiniMax\Haru\logs") / ("cdp5_%s.png" % tag)).write_bytes(raw)
        try: ws.close()
        except Exception: pass
        proc.kill(); shutil.rmtree(ud, ignore_errors=True)
    except Exception as e:
        print("  FAILED:", e)


trial("G_gpu_nocomposite", ["--use-angle=gl", "--enable-unsafe-swiftshader", "--disable-gpu-compositing"], True)
trial("H_headful_gpu", ["--use-angle=gl", "--enable-unsafe-swiftshader"], False, True)
trial("I_headful_sw", ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"], False, True)
print("PROBE5_DONE")
