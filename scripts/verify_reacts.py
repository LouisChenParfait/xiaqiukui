"""端到端验证「她对麦克风里的话到底有没有反应」。

做法：
  1) 连上后端的 SSE (/events)，盯着她说出什么；
  2) 同时从音箱放一段人声（assets/voices 里的 TTS）进麦克风；
  3) 等她回话。

这就是用户报的场景：「我说话她没反应」。
注意：这段测试会**真的出声**（放音 + 她回话）。
"""

import json
import queue
import sys
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
B = "http://127.0.0.1:8999"
VOICE = ROOT / "assets" / "voices" / "zh-CN-XiaoyiNeural.wav"
WAIT = 30.0


def listen(said: queue.Queue, stop: threading.Event) -> None:
    try:
        resp = opener.open(B + "/events", timeout=60)
    except Exception as exc:
        print("SSE 连不上：", exc)
        return
    try:
        for raw in resp:
            if stop.is_set():
                return
            line = raw.decode("utf-8", "ignore").strip()
            if not line.startswith("data:"):
                continue
            try:
                obj = json.loads(line[5:].strip())
            except Exception:
                continue
            if obj.get("text"):
                said.put((time.time(), obj["text"]))
    except Exception:
        pass


def play(path: Path) -> None:
    """把这段人声从默认输出设备放出去（= 让麦克风听见一句「人话」）。"""
    import wave
    import numpy as np
    import sounddevice as sd
    with wave.open(str(path), "rb") as w:
        rate = w.getframerate()
        width = w.getsampwidth()
        raw = w.readframes(w.getnframes())
    dtype = {1: np.int8, 2: np.int16, 4: np.int32}.get(width, np.int16)
    data = np.frombuffer(raw, dtype=dtype).astype(np.float32)
    data /= float(np.iinfo(dtype).max)
    if data.ndim > 1:
        data = data[:, 0]
    print(f"  播放 {path.name}（{len(data) / rate:.1f}s）", flush=True)
    sd.play(data, rate)
    sd.wait()


def main() -> int:
    said: queue.Queue = queue.Queue()
    stop = threading.Event()
    th = threading.Thread(target=listen, args=(said, stop), daemon=True)
    th.start()
    time.sleep(0.6)

    print("从音箱放一句人话进麦克风…", flush=True)
    play(VOICE)
    t0 = time.time()
    deadline = t0 + WAIT
    first = None
    while time.time() < deadline:
        try:
            ts, text = said.get(timeout=0.5)
        except queue.Empty:
            continue
        if first is None:
            first = (ts, text)
            print(f"  {ts - t0:.1f}s 后她回话了：{text}", flush=True)
            break
    stop.set()
    if first is None:
        print(f"\n失败：{WAIT:.0f}s 内她一句话都没说（这就是「没反应」）。")
        return 1
    print("\n通过：麦克风里的话她听见了，也回话了。")
    return 0


if __name__ == "__main__":
    sys.exit(main())