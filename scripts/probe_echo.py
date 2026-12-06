"""采一段真实的「扬声器 -> 空气 -> 麦克风」回声数据。

背景：本机输出输入都走 USBAudio2.0，喇叭离麦很近，桌宠说话时麦克风会把它自己
的声音收回去。之前 pet/echo.py 用「相关系数 >= 0.35 且残差 <= 0.65×麦克风能量」
判回声——但后者等价于要求相关系数 >= 0.76，而实测回声相关性只有 0.5 左右，
于是回声永远判不出来，桌宠把自己的声音当成人话，自己打断自己（用户说的「抽风」）。

这个脚本采真实数据，好把阈值量出来：
  - 输出：把一段语音循环着播出去（默认 assets/voices/zh-CN-XiaoyiNeural.wav），
    记录每一块真正交给声卡的 PCM 和时刻；
  - 输入：用 pet/mic.py 的 MicInput（同样的 AGC/增益/分帧逻辑）录回来，
    记录每一帧和它的采集时刻；
  - 结果写 logs/echo_probe.npz，离线算各种指标（scripts/analyze_echo.py）。

用法：
    python scripts/probe_echo.py --seconds 30
    python scripts/analyze_echo.py
"""

from __future__ import annotations

import argparse
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

SAMPLE_RATE = 24000
FRAME_SAMPLES = 3200


def _load_speech(path: Path) -> np.ndarray:
    """读一段语音，统一成 24kHz 单声道。"""
    import librosa
    data, _rate = librosa.load(str(path), sr=SAMPLE_RATE, mono=True)
    return np.asarray(data, dtype=np.float32)


class OutRecorder:
    """模拟 pet/player.py 的 AudioPlayer：回调取帧 -> 交给声卡 -> 记下时刻。

    记时刻的时刻是「声卡来取这一帧的那一刻」，和线上完全一致，
    这样离线算对齐误差时不会有系统性偏差。
    """

    def __init__(self, device=None):
        import sounddevice as sd
        self._q: queue.Queue = queue.Queue()
        self.frames: list = []
        self.times: list = []
        self._lock = threading.Lock()
        self._stream = sd.OutputStream(
            samplerate=SAMPLE_RATE, channels=1, dtype="float32",
            device=device, blocksize=FRAME_SAMPLES, callback=self._cb)
        self._stream.start()

    def _cb(self, outdata, frames, time_info, status):
        try:
            data = self._q.get_nowait()
        except queue.Empty:
            outdata[:] = 0.0
            return
        n = min(len(data), frames)
        outdata[:n, 0] = data[:n]
        if n < frames:
            outdata[n:, 0] = 0.0
        with self._lock:
            self.times.append(time.monotonic())
            self.frames.append(np.asarray(data, dtype=np.float32).copy())

    def push(self, data) -> None:
        self._q.put(data)

    def stop(self) -> None:
        try:
            self._stream.stop()
            self._stream.close()
        except Exception:
            pass


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--mic-device", default="USBAudio2.0")
    ap.add_argument("--out-device", default=None)
    ap.add_argument("--speech", default="assets/voices/zh-CN-XiaoyiNeural.wav")
    ap.add_argument("--out", default="logs/echo_probe.npz")
    ap.add_argument("--tone-seconds", type=float, default=2.0)
    a = ap.parse_args()

    from pet.mic import MicInput

    speech = _load_speech(ROOT / a.speech)
    print("[probe] 播报素材", a.speech, speech.shape, "Hz", SAMPLE_RATE, flush=True)

    mic = MicInput(threshold=0.008, device=a.mic_device, verbose=True,
                   gain=2.0, agc=True)
    if not mic.start():
        print("[probe] 麦克风打不开（可能后端还占着设备）", flush=True)
        return 1

    out = OutRecorder(a.out_device)
    mic_frames: list = []
    mic_times: list = []
    total = int(a.seconds * SAMPLE_RATE / FRAME_SAMPLES)
    pos = 0
    try:
        for i in range(total):
            # 先播一小段 1kHz 纯音标定回路延迟和增益，再循环播语音
            if a.tone_seconds > 0 and i * FRAME_SAMPLES < a.tone_seconds * SAMPLE_RATE:
                ts = (i * FRAME_SAMPLES) / SAMPLE_RATE
                ph = 2 * np.pi * 1000.0 * (ts
                     + np.arange(FRAME_SAMPLES) / SAMPLE_RATE)
                frame = (0.2 * np.sin(ph)).astype(np.float32)
            else:
                if pos + FRAME_SAMPLES > len(speech):
                    pos = 0
                frame = speech[pos:pos + FRAME_SAMPLES]
                pos += FRAME_SAMPLES
            out.push(frame)

            item = mic.read(timeout=1.0)
            if item is None:
                continue
            frame_mic = item[0]
            voiced = item[1]
            rms = item[2]
            t_cap = item[3] if len(item) > 3 else time.monotonic()
            mic_frames.append(np.asarray(frame_mic, dtype=np.float32).copy())
            mic_times.append(t_cap)
            if i % 30 == 0:
                print("[probe]", i, "/", total, "mic_rms=", round(rms, 5),
                      "voiced=", voiced, flush=True)
    finally:
        out.stop()
        mic.stop()

    with out._lock:
        of = (np.array(out.frames) if out.frames
              else np.zeros((0, FRAME_SAMPLES), np.float32))
        ot = np.array(out.times) if out.times else np.zeros(0)
    mf = (np.array(mic_frames) if mic_frames
          else np.zeros((0, FRAME_SAMPLES), np.float32))
    mt = np.array(mic_times)
    dst = ROOT / a.out
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.savez(dst, mic=mf, mic_t=mt, out=of, out_t=ot)
    print("[probe] 写入", dst, "mic=", mf.shape, "out=", of.shape, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())