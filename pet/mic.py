"""麦克风采集 + 轻量 VAD。

Haru 每帧吃 3200 采样 @ 24 kHz（133 ms）。sounddevice 回调天然按块给数据，
我们把它转成 24 kHz 单声道 float32 的定长帧，并用能量阈值做发声检测：
- 静音帧仍然要喂给模型（全双工模型靠连续帧推进），但标记 voiced=False
- 上层可以据此决定"只在有人说话时才把真实音频喂进去 / 才播报"

2026-12-05 实测坑（务必保留这段逻辑）：
本机系统默认输入是 `#1 麦克风 (Realtek(R) Audio)` —— 一个没插麦的空插孔，
采样出来是数字静音（peak 0.00003）；真正在用的是 `#6 麦克风 (USBAudio2.0)`
（系统默认输出也是 USBAudio2.0）。如果直接用 sounddevice 默认设备，rms 恒为
0.0000，语音门控会把团团所有输出压成静音，表现就是「完全不说话、对我没反应」。
因此加入「启动 2 秒自检、按实测电平自动挑麦」+ 运行时数字静音告警。
"""

from __future__ import annotations

import queue
import threading
import time
from collections import deque
from time import monotonic
from typing import Any

SAMPLE_RATE = 24000
FRAME_SAMPLES = 3200

# 回环/虚拟设备采到的是系统播放的声音，不是人声。自动挑麦时必须排除，
# 否则桌面放音乐时「立体声混音」会比真麦克风还响，团团就开始跟音乐聊天。
LOOPBACK_HINTS = (
    "立体声混音", "stereo mix", "what u hear", "loopback", "混音",
    "cable output", "cable in", "virtual cable", "虚拟麦克风", "输出",
)
# rms 低于此值基本可判定设备输出的是数字静音（不是安静房间，是设备本身没信号）
DIGITAL_SILENCE = 1e-4


def is_loopback(name: str) -> bool:
    low = name.lower()
    return any(h.lower() in low for h in LOOPBACK_HINTS)


def list_input_devices() -> list[dict]:
    """列出所有带输入通道的设备（含编号、Host API、是否回环）。"""
    import sounddevice as sd

    out = []
    for i, d in enumerate(sd.query_devices()):
        if int(d.get("max_input_channels", 0)) <= 0:
            continue
        try:
            api = sd.query_hostapis(d["hostapi"])["name"]
        except Exception:
            api = "?"
        out.append({
            "index": i,
            "name": d["name"],
            "hostapi": api,
            "channels": int(d["max_input_channels"]),
            "rate": int(d.get("default_samplerate") or SAMPLE_RATE),
            "loopback": is_loopback(d["name"]),
        })
    return out


def print_input_devices() -> None:
    """--list-mics：只列设备，不加载模型、不占麦克风。"""
    import sounddevice as sd

    try:
        default_in = sd.default.device[0]
    except Exception:
        default_in = None
    print("可用输入设备（* = 系统默认，R = 回环/虚拟设备，别当麦克风用）：", flush=True)
    for d in list_input_devices():
        flag = ("*" if d["index"] == default_in else " ") + ("R" if d["loopback"] else " ")
        print(f"  [{flag}] {d['index']:>3}  {d['name']}  "
              f"({d['hostapi']}, {d['channels']}ch, {d['rate']}Hz)", flush=True)
    print("\n指定方式：--mic-device 6  或  --mic-device USBAudio2.0", flush=True)
    print("不指定则启动时做 2 秒声音自检，自动挑电平最高的真实麦克风。", flush=True)


def resolve_device(device: Any) -> int | None:
    """--mic-device 既接受编号也接受名字片段。"""
    if device is None:
        return None
    if isinstance(device, int):
        return device
    s = str(device).strip()
    if s.isdigit():
        return int(s)
    devs = list_input_devices()
    for d in devs:                     # 先挑非回环
        if not d["loopback"] and s.lower() in d["name"].lower():
            return d["index"]
    for d in devs:
        if s.lower() in d["name"].lower():
            return d["index"]
    print(f"[Mic] 找不到名字含 '{s}' 的输入设备，改用系统默认（--list-mics 可查看）")
    return None


def _open_probe_stream(idx: int, holder: dict):
    """按 24 kHz 打开；设备不支持则退回它自己的默认采样率。探测只看电平，不用重采样。"""
    import numpy as np
    import sounddevice as sd

    def cb(indata, frames, t, status, holder=holder):
        try:
            a = np.asarray(indata[:, 0], dtype=np.float32)
            holder["peak"] = max(holder["peak"], float(np.max(np.abs(a))))
            holder["sum"] += float(np.sum(a * a))
            holder["n"] += a.size
        except Exception:
            pass

    info = sd.query_devices(idx)
    rates = [SAMPLE_RATE, int(info.get("default_samplerate") or SAMPLE_RATE)]
    for rate in dict.fromkeys(rates):
        st = None
        try:
            st = sd.InputStream(samplerate=rate, channels=1, dtype="float32",
                                device=idx, blocksize=1024, callback=cb)
            st.start()
            return st
        except Exception:
            if st is not None:
                try:
                    st.close()
                except Exception:
                    pass
    return None


def probe_input_devices(seconds: float = 2.0, *, exclude_loopback: bool = True,
                        max_devices: int = 16) -> list[tuple]:
    """同时打开候选输入设备录 seconds 秒，返回 [(idx, name, peak, rms)] 按 peak 降序。

    同时开而不是逐个开：用户只需在启动时说一句话， whichever 麦克风真的在响
    就会胜出；也避免逐个探测要等十几秒。打开失败（独占/不支持采样率）的设备跳过。
    """
    devs = [d for d in list_input_devices() if not (exclude_loopback and d["loopback"])]
    devs = devs[:max_devices]
    streams: list[tuple] = []
    for d in devs:
        holder = {"peak": 0.0, "sum": 0.0, "n": 0}
        st = _open_probe_stream(d["index"], holder)
        if st is not None:
            streams.append((d, holder, st))
    if not streams:
        return []
    time.sleep(max(0.2, seconds))
    result = []
    for d, holder, st in streams:
        try:
            st.stop()
            st.close()
        except Exception:
            pass
        rms = (holder["sum"] / holder["n"]) ** 0.5 if holder["n"] else 0.0
        result.append((d["index"], d["name"], holder["peak"], rms))
    result.sort(key=lambda x: x[2], reverse=True)
    return result


class MicInput:
    def __init__(self, *, threshold: float = 0.012, device: Any = None,
                 channels: int = 1, verbose: bool = False, gain: float = 1.0,
                 snr_threshold: float = 3.0, min_rms: float = 0.0005,
                 agc: bool = True, target_level: float = 0.05, max_gain: float = 50.0):
        self.threshold = threshold
        self.gain = float(gain or 1.0)
        self.snr_threshold = float(snr_threshold)
        self.min_rms = float(min_rms)
        self.agc = bool(agc)
        self.target_level = float(target_level)
        self.max_gain = float(max_gain)
        self._levels: deque = deque(maxlen=150)      # 最近 ~20s 的电平（算噪声底）
        self._floor = 0.0                            # 噪声底估计
        self._speech_level = 0.0                     # 说话电平（峰值保持）
        self._agc_gain = 1.0                         # 自动增益倍数
        self._last_rms = 0.0
        self._voiced_count = 0
        self._frame_count = 0
        self.device = resolve_device(device)
        self.channels = channels
        self.verbose = verbose
        self.enabled = False
        # 连续若干帧都是「数字静音」(peak < DIGITAL_SILENCE) → 设备选错了
        self.silent_streak = 0
        self._q: queue.Queue = queue.Queue(maxsize=16)
        self._stop = threading.Event()
        self._stream = None
        self._buf = None
        self._raw = None
        self._ratio = 1.0        # SAMPLE_RATE / 设备实际采样率
        self._rate = SAMPLE_RATE
        self._voiced = False

    def level_info(self) -> dict:
        """给控制台看的实时电平诊断（main.py 每秒打一行）。"""
        return {
            "rms": self._last_rms,
            "floor": self._floor,
            "snr": self._last_rms / max(self._floor, 1e-9),
            "gain": self.gain * self._agc_gain,
            "voiced": self._voiced_count,
            "frames": self._frame_count,
            "threshold": self.threshold,
            "silent": self.silent_streak,
        }

    def start(self) -> bool:
        try:
            import numpy as np
            import sounddevice as sd
            self._buf = np.zeros(0, dtype=np.float32)
            self._raw = np.zeros(0, dtype=np.float32)

            # MME/DirectSound 可以在 24kHz 打开（驱动内部重采样），WASAPI 共享模式
            # 只认自己的原生采样率（本机 48kHz）。自动挑麦可能选中 WASAPI 设备，
            # 所以这里 24kHz 打不开就退回原生率，由回调线性重采样到 24kHz。
            rates = [SAMPLE_RATE]
            if self.device is not None:
                rates.append(int(sd.query_devices(self.device).get("default_samplerate")
                                 or SAMPLE_RATE))
            last_exc = None
            self._stream = None
            for rate in dict.fromkeys(rates):
                st = None
                try:
                    st = sd.InputStream(samplerate=rate, channels=self.channels,
                                        dtype="float32", device=self.device,
                                        blocksize=1600, callback=self._callback)
                    st.start()
                    self._stream = st
                    self._rate = rate
                    self._ratio = SAMPLE_RATE / rate
                    break
                except Exception as exc:
                    last_exc = exc
                    if st is not None:
                        try:
                            st.close()
                        except Exception:
                            pass
            if self._stream is None:
                raise last_exc or RuntimeError("no input device")
            self.enabled = True
            if self.verbose:
                idx = int(self._stream.device)
                dev = sd.query_devices(idx)
                try:
                    api = sd.query_hostapis(dev["hostapi"])["name"]
                except Exception:
                    api = "?"
                tail = "" if self._rate == SAMPLE_RATE else f" → 重采样 {SAMPLE_RATE}Hz"
                print(f"[Mic] 设备 #{idx} {dev['name']} @ {self._rate}Hz "
                      f"ch={self.channels} ({api}){tail}", flush=True)
                if is_loopback(dev["name"]):
                    print("[Mic] ⚠ 这是回环/虚拟设备，采到的是系统播放的声音而不是你说话！", flush=True)
        except Exception as exc:
            if self.verbose:
                print(f"[Mic] 不可用：{exc}", flush=True)
            self.enabled = False
            return False
        return True

    def _emit(self, frame, t_captured: float | None = None):
        import numpy as np
        if t_captured is None:
            t_captured = monotonic()
        raw_rms = float(np.sqrt(np.mean(frame * frame)))
        # 1) 噪声底：最近 20s 电平的 10 分位（连续说话时也不会被带偏）
        self._levels.append(raw_rms)
        if len(self._levels) >= 20:
            ordered = sorted(self._levels)
            # WASAPI 会送来真正的数字静音帧，10 分位会被拉到 0，信噪比就没意义了。
            # 给个下限，指标才有参考价值（判定逻辑不受影响）。
            self._floor = max(ordered[int(len(ordered) * 0.1)], 1e-5)
        snr = raw_rms / max(self._floor, 1e-9)
        # 2) 自动增益：把说话声拉到目标电平。
        #    用「与增益无关」的信噪比来识别在不在说话，所以增益不会反过来影响判定；
        #    没有这一步，安静声卡（本机 USBAudio2.0 只有 rms 0.00006）永远够不到阈值。
        if self.agc and snr >= self.snr_threshold and raw_rms > 0.0:
            self._speech_level = max(raw_rms, self._speech_level * 0.995)
            self._agc_gain = min(max(self.target_level / max(self._speech_level, 1e-9),
                                     1.0), self.max_gain)
        # 3) 用户增益 × 自动增益，然后才判电平
        gain = self.gain * self._agc_gain
        if gain != 1.0:
            frame = frame * gain
            rms = float(np.sqrt(np.mean(frame * frame)))
        else:
            rms = raw_rms
        # 4) 发声判定：绝对阈值 OR 信噪比判定（安静麦克风靠后者）
        voiced = (rms >= self.threshold
                  or (rms >= self.min_rms and snr >= self.snr_threshold))
        self._last_rms = rms
        self._frame_count += 1
        if voiced:
            self._voiced_count += 1
        peak = float(np.max(np.abs(frame)))
        self.silent_streak = self.silent_streak + 1 if peak < DIGITAL_SILENCE else 0
        # 第 4 项是采集时刻（time.monotonic），回声检测拿它和已播出的波形对齐
        item = (frame, voiced, rms, t_captured)
        try:
            self._q.put_nowait(item)
        except queue.Full:
            try:
                self._q.get_nowait()
            except queue.Empty:
                pass
            self._q.put_nowait(item)

    def _callback(self, indata, frames, time, status):
        import numpy as np
        t_captured = monotonic()
        chunk = np.asarray(indata[:, 0], dtype=np.float32)
        if self._ratio == 1.0:
            self._buf = np.concatenate([self._buf, chunk])
            while len(self._buf) >= FRAME_SAMPLES:
                frame = self._buf[:FRAME_SAMPLES].copy()
                self._buf = self._buf[FRAME_SAMPLES:]
                self._emit(frame, t_captured)
        else:
            # 原生率 → 24kHz：固定长度线性插值，48000Hz 时 6400 → 3200，
            # 44100Hz 时 5880 → 3200，帧长恒定，Haru 的 133ms 节拍不变。
            self._raw = np.concatenate([self._raw, chunk])
            need = max(1, int(round(FRAME_SAMPLES / self._ratio)))
            while len(self._raw) >= need:
                seg = self._raw[:need]
                self._raw = self._raw[need:]
                frame = np.interp(
                    np.linspace(0, need - 1, FRAME_SAMPLES, dtype=np.float32),
                    np.arange(need, dtype=np.float32), seg,
                ).astype(np.float32)
                self._emit(frame, t_captured)

    def flush(self) -> int:
        """丢掉队列里积压的旧帧，返回丢了几帧。

        模型加载要好几分钟，这期间麦克风一直在录，队列（16 帧 ≈ 2s）
        会塞满：主循环恢复后要按几分钟前的旧声音回答，而且麦克风会一直
        "慢" 1~2 秒（主循环每帧比实时快 3ms，排空要十几分钟）。
        模型就绪后调一次，把这段积压清掉，延迟回到 0。
        """
        n = 0
        while True:
            try:
                self._q.get_nowait()
                n += 1
            except queue.Empty:
                return n

    def read(self, timeout: float = 0.5):
        """返回 (frame[3200] float32, voiced: bool, rms: float, t_captured) 或 None。

        t_captured 是这一帧的采集时刻（time.monotonic），回声检测用。
        """
        try:
            item = self._q.get(timeout=timeout)
        except queue.Empty:
            return None
        self._voiced = item[1]
        return item

    @property
    def voiced(self) -> bool:
        return self._voiced

    def stop(self) -> None:
        self._stop.set()
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
        self.enabled = False


def pick_input_device(name_hint: str = "") -> int | None:
    """按名字挑输入设备；默认让 sounddevice 选系统默认。"""
    return resolve_device(name_hint or None)
