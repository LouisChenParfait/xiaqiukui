"""测各输入通路的端到端延迟：放一声「哒」，看它什么时候进到麦克风数据里。

延迟 = 播放的墙钟时刻 -> 麦克风数据里出现这段声音，中间差了多少毫秒。
输出通路固定，所以不同输入设备之间的差值就是输入侧（驱动缓冲）差的那部分。

用法：python scripts/probe_mic_latency.py
"""

from __future__ import annotations

import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

SAMPLE_RATE = 24000
FRAME = 3200


class Out:
    def __init__(self):
        import sounddevice as sd
        self.q = queue.Queue()
        self.s = sd.OutputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                                 blocksize=FRAME, callback=self._cb)
        self.s.start()

    def _cb(self, outdata, frames, t, status):
        try:
            d = self.q.get_nowait()
        except queue.Empty:
            outdata[:] = 0.0
            return
        n = min(len(d), frames)
        outdata[:n, 0] = d[:n]
        if n < frames:
            outdata[n:, 0] = 0.0

    def push(self, d):
        self.q.put(d)

    def stop(self):
        try:
            self.s.stop(); self.s.close()
        except Exception:
            pass


def probe(idx: int, seconds: float = 6.0) -> dict | None:
    import sounddevice as sd
    dev = sd.query_devices(idx)
    frames: list = []
    stamps: list = []
    lock = threading.Lock()
    rate = 24000

    def cb(indata, nf, t, status):
        a = np.asarray(indata[:, 0], dtype=np.float32)
        with lock:
            frames.append(a.copy())
            stamps.append(time.monotonic())

    try:
        st = sd.InputStream(samplerate=rate, channels=1, dtype="float32",
                            device=idx, blocksize=1600, callback=cb)
        st.start()
    except Exception as exc:
        return {"idx": idx, "err": str(exc)}

    out = Out()
    # 1kHz 的短促「哒」，8 帧 = 1 秒
    tone = (0.3 * np.sin(2 * np.pi * 1000 * np.arange(FRAME * 8) / SAMPLE_RATE)).astype(np.float32)
    time.sleep(0.8)
    t_click = time.monotonic()
    for k in range(8):
        out.push(tone[k * FRAME:(k + 1) * FRAME])
        time.sleep(FRAME / SAMPLE_RATE)
    time.sleep(seconds - 1.5)
    out.stop()
    st.stop(); st.close()

    with lock:
        data = np.concatenate(frames) if frames else np.zeros(0, dtype=np.float32)
        ts = list(stamps)
    if len(data) < SAMPLE_RATE:
        return {"idx": idx, "err": "没录到数据"}

    # 在录音里找这段 1kHz：与原始音做互相关
    n = min(len(tone), len(data))
    seg = data[:n]
    ref = tone[:n]
    corr = np.correlate(seg - seg.mean(), ref - ref.mean(), mode="valid")
    pos = int(np.argmax(corr))
    # pos 是这段音频在录音里的起点采样；用回调时刻推算墙钟
    frame_idx = pos // 1600
    if frame_idx >= len(ts):
        frame_idx = len(ts) - 1
    t_capture = ts[frame_idx]
    latency_ms = (t_capture - t_click) * 1000.0
    return {"idx": idx, "name": dev["name"], "api": sd.query_hostapis(dev["hostapi"])["name"],
            "latency_ms": round(latency_ms, 1), "peak": float(np.max(np.abs(data)))}


def main() -> int:
    cands = [6, 23, 46, 78]
    for i in cands:
        try:
            r = probe(i)
        except Exception as exc:
            r = {"idx": i, "err": str(exc)}
        print(r, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())