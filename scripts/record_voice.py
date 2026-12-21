"""录一段你自己的参考音，生成 assets/voice.wav。

Haru 没有预置音色，官方要求提供一段 3 秒~3 分钟的干净单人语音作为参考
（只取音色和语言，不取语义）。之前用 Windows SAPI 合成的那份听着像老阿姨，
所以换成你自己录的。

怎么用
------
1. 先把正在跑的后端停掉（它占着麦克风，你一说话它就会搭腔）：
       scripts\\start_chat.bat 那个窗口按 Ctrl+C
   本脚本会自己检查 8999 端口，被占用会直接提醒。
2. 跑：
       .venv-clean\Scripts\python.exe scripts\\record_voice.py
   会倒数 3 秒，然后录 15 秒，边录边显示电平。
3. 录完自动：
   - 裁掉首尾的静音（留 0.2 秒余量）
   - 写成 24 kHz 单声道 16bit 的 assets/voice.wav
   - 旧的参考音备份成 assets/voice_backup.wav

念什么
------
一段自然的中文，像平时说话一样，10~20 秒最好。要点是：
    - 单人、安静的环境、不要有音乐和回声
    - 语调有起伏（不要全程一个音调）
    - 句子里带上逗号和句号，让声音有呼吸
下面这段可以直接念，也可以自己写：

    你好呀，我叫秋裤。今天屋子里安安静静的，我趴在窗边发了一会儿呆。
    你刚才说什么来着，我好像又忘了。唔，算了，随便聊聊吧。

注意
----
录完之后要重启后端才会用上新音色（参考音是在建会话时读进去的）：
    scripts\start_chat.bat
"""

from __future__ import annotations

import shutil
import socket
import sys
import time
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "assets" / "voice.wav"
BACKUP = ROOT / "assets" / "voice_backup.wav"

SAMPLE_RATE = 24000
FRAME = 3200                       # 133ms 一帧，和 Haru 对齐
SCRIPT = (
    "你好呀，我叫秋裤。今天屋子里安安静静的，我趴在窗边发了一会儿呆。"
    "你刚才说什么来着，我好像又忘了。唔，算了，随便聊聊吧。"
)


def port_busy(port: int = 8999) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.6)
        return s.connect_ex(("127.0.0.1", port)) == 0


def pick_mic(device: str | None) -> int | None:
    import sounddevice as sd
    from pet.mic import list_input_devices
    devs = [d for d in list_input_devices() if not d["loopback"]]
    if device:
        for d in devs:
            if device.lower() in d["name"].lower():
                return d["index"]
        print(f"[rec] 找不到含 '{device}' 的设备，用系统默认")
        return None
    # 直接用系统默认输入；本机默认就是 USBAudio2.0
    try:
        return sd.default.device[0]
    except Exception:
        return devs[0]["index"] if devs else None


def record(seconds: float, device: str | None) -> "object":
    import numpy as np
    import sounddevice as sd

    dev = pick_mic(device)
    if dev is not None:
        try:
            info = sd.query_devices(dev)
            print(f"[rec] 麦克风 #{dev} {info['name']}", flush=True)
        except Exception:
            pass

    chunks = []
    frames = int(seconds * SAMPLE_RATE / FRAME)

    def cb(indata, frames, t, status):
        chunks.append(np.asarray(indata[:, 0], dtype=np.float32).copy())

    st = sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                        device=dev, blocksize=FRAME, callback=cb)
    st.start()
    print("[rec] 倒数 3 秒…", flush=True)
    for i in range(3, 0, -1):
        print(f"  {i}", end="\r", flush=True)
        time.sleep(1.0)
    print("  开始说话！", flush=True)

    t0 = time.time()
    peak = 0.0
    while time.time() - t0 < seconds:
        time.sleep(0.1)
        if chunks:
            last = chunks[-1]
            p = float(np.max(np.abs(last)))
            peak = max(peak, p)
            bar = "#" * int(min(40, p * 400))
            print(f"  {time.time() - t0:4.1f}s |{bar:<40}| {p:.3f}", end="\r", flush=True)
    st.stop()
    st.close()
    print(" " * 60, flush=True)
    import numpy as np
    audio = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
    return audio, peak


def trim_silence(audio, thresh_ratio: float = 0.06, margin: float = 0.2):
    """裁掉首尾静音。参考音里前后留着安静会浪费模型的表情预算。"""
    import numpy as np
    if audio.size == 0:
        return audio
    win = FRAME
    n = audio.size // win
    if n == 0:
        return audio
    rms = np.array([float(np.sqrt(np.mean(audio[i * win:(i + 1) * win] ** 2)))
                     for i in range(n)])
    peak = float(rms.max()) if rms.size else 0.0
    if peak <= 1e-6:
        return audio
    thr = max(peak * thresh_ratio, 1e-5)
    voiced = np.where(rms > thr)[0]
    if voiced.size == 0:
        return audio
    m = int(margin * SAMPLE_RATE / win)
    a = max(0, int(voiced[0]) - m)
    b = min(n, int(voiced[-1]) + 1 + m)
    return audio[a * win:b * win]


def stop_backend() -> bool:
    """把监听 8999 的后端进程停掉（录音前必须放掉麦克风）。"""
    import subprocess
    try:
        out = subprocess.run(["netstat", "-ano", "-p", "tcp"], capture_output=True,
                            text=True, timeout=10).stdout
    except Exception:
        return False
    for line in out.splitlines():
        if ":8999" in line and "LISTENING" in line:
            parts = line.split()
            if len(parts) < 2:
                continue
            pid = parts[-1]
            if not pid.isdigit():
                continue
            print(f"[rec] 停掉后端进程 {pid}", flush=True)
            subprocess.run(["taskkill", "/PID", pid, "/T", "/F"],
                           capture_output=True, text=True)
            time.sleep(1.5)
            return True
    return False


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    flags = {a for a in sys.argv[1:] if a.startswith("--")}
    seconds = float(args[0]) if len(args) > 0 else 15.0
    device = args[1] if len(args) > 1 else None

    if port_busy(8999):
        if "--stop-backend" in flags:
            stop_backend()
        if port_busy(8999):
            print("[rec] 8999 端口还在监听，说明后端正在跑。", file=sys.stderr)
            print("      它占着麦克风，你一说话它就会搭腔，而且读不到新参考音。", file=sys.stderr)
            print("      先在跑后端的窗口按 Ctrl+C，或者加 --stop-backend 让我来停。", file=sys.stderr)
            return 1

    print("=" * 56)
    print("录一段参考音（Haru 只取音色，不取内容）")
    print("=" * 56)
    print("建议念这段（也可以自己写，10~20 秒，自然一点）：")
    print("  " + SCRIPT)
    print()
    audio, peak = record(seconds, device)
    if audio.size == 0:
        print("[rec] 没录到音频，检查麦克风是否被占用。", file=sys.stderr)
        return 1

    trimmed = trim_silence(audio)
    dur = trimmed.size / SAMPLE_RATE
    print(f"[rec] 录了 {audio.size / SAMPLE_RATE:.1f}s，裁掉静音后 {dur:.1f}s，峰值 {peak:.3f}")

    if dur < 3.0:
        print("[rec] 有效语音不足 3 秒，Haru 要求 3 秒以上，再录一次。", file=sys.stderr)
        return 1
    if dur > 180.0:
        print("[rec] 超过 3 分钟，截掉多余部分")
        trimmed = trimmed[:int(180.0 * SAMPLE_RATE)]
    if peak < 0.01:
        print("[rec] 峰值很低（离麦太远或增益不够），录出来可能不稳。", file=sys.stderr)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists() and not BACKUP.exists():
        shutil.copy2(OUT, BACKUP)
        print(f"[rec] 旧参考音备份到 {BACKUP.name}")

    import numpy as np
    pcm = np.clip(trimmed, -1.0, 1.0)
    pcm16 = (np.round(pcm * 32767.0)).astype("<i2")
    with wave.open(str(OUT), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(pcm16.tobytes())
    print(f"[rec] 已写入 {OUT}（{SAMPLE_RATE}Hz 单声道，{dur:.1f}s）")
    print("[rec] 重启 scripts\\start_chat.bat 就会用上你的音色")
    return 0


if __name__ == "__main__":
    sys.exit(main())
