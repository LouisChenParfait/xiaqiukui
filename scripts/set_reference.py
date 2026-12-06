"""把任意音频设成 Haru 的参考音（assets/voice.wav）。

Haru 不带音色文件，官方要求提供一段 3 秒~3 分钟的干净单人语音，
在建会话时读进去当音色参考（只取音色和语言，不取语义）。

这个脚本干三件事：
    1. 读入任意格式音频 -> 单声道
    2. 重采样到 24 kHz（Haru 的原生率），裁掉首尾静音
    3. 写成 assets/voice.wav（16bit），并用 Haru 自己的加载函数验一遍

用法：
    .venv-clean\Scripts\python.exe scripts\set_reference.py <音频路径>
    .venv-clean\Scripts\python.exe scripts\set_reference.py --list     # 看候选

改完记得重启后端（参考音是在建会话时读进去的）。
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from scipy import signal  # noqa: E402

OUT = ROOT / "assets" / "voice.wav"
BACKUP = ROOT / "assets" / "voice_backup.wav"
SAMPLE_RATE = 24000
MIN_SECONDS = 3.0
MAX_SECONDS = 180.0


def load_any(path: Path) -> np.ndarray:
    """读任意音频 -> float32 单声道 @ 原采样率。"""
    import soundfile as sf
    data, sr = sf.read(str(path), dtype="float32", always_2d=False)
    data = np.asarray(data, dtype=np.float32)
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != SAMPLE_RATE:
        g = np.gcd(int(sr), SAMPLE_RATE)
        data = signal.resample_poly(data, SAMPLE_RATE // g, int(sr) // g)
    return data.astype(np.float32)


def trim_silence(audio: np.ndarray, ratio: float = 0.06, margin: float = 0.2):
    """裁掉首尾静音（参考音里留着安静会浪费模型的表情预算）。"""
    if audio.size == 0:
        return audio
    win = 3200
    n = audio.size // win
    if n == 0:
        return audio
    rms = np.array([float(np.sqrt(np.mean(audio[i * win:(i + 1) * win] ** 2)))
                    for i in range(n)])
    peak = float(rms.max())
    if peak <= 1e-6:
        return audio
    thr = max(peak * ratio, 1e-5)
    voiced = np.where(rms > thr)[0]
    if voiced.size == 0:
        return audio
    m = int(margin * SAMPLE_RATE / win)
    a = max(0, int(voiced[0]) - m)
    b = min(n, int(voiced[-1]) + 1 + m)
    return audio[a * win:b * win]


def install(src: Path, speed: float = 1.0) -> int:
    audio = load_any(src)
    if audio.size == 0:
        print("读不到音频", file=sys.stderr)
        return 1
    if speed and abs(speed - 1.0) > 1e-3:
        # 只提速、不改音高（time-stretch，不是重采样）。
        # 参考音的节奏会被模型学走：参考音慢条斯理，她说话就也慢条斯理。
        import librosa
        audio = librosa.effects.time_stretch(audio, rate=speed)
        print(f"[ref] 语速调整为 {speed:.2f}x（音高不变）")
    audio = trim_silence(audio)
    dur = audio.size / SAMPLE_RATE
    print(f"[ref] {src.name} -> 单声道 24kHz，裁静音后 {dur:.1f}s，峰值 {float(np.max(np.abs(audio))):.3f}")
    if dur < MIN_SECONDS:
        print(f"[ref] 不足 {MIN_SECONDS:.0f} 秒，Haru 要求至少 3 秒", file=sys.stderr)
        return 1
    if dur > MAX_SECONDS:
        audio = audio[:int(MAX_SECONDS * SAMPLE_RATE)]
        print(f"[ref] 超过 3 分钟，截到 180s")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists() and not BACKUP.exists():
        shutil.copy2(OUT, BACKUP)
        print(f"[ref] 旧参考音备份到 {BACKUP.name}")

    pcm = (np.round(np.clip(audio, -1.0, 1.0) * 32767.0)).astype("<i2")
    import wave
    with wave.open(str(OUT), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(pcm.tobytes())

    # 用 Haru 自己的加载链路验一遍，确认真的能被读成参考音
    try:
        from haru.audio import load_audio, prepare_reference
        raw = load_audio(str(OUT))
        ref = prepare_reference(raw, sample_rate=SAMPLE_RATE)
        arr = np.asarray(ref)
        print(f"[ref] Haru 读取校验通过：{arr.shape} float32，"
              f"{arr.shape[-1] / SAMPLE_RATE:.1f}s，峰值 {float(np.max(np.abs(arr))):.3f}")
    except Exception as exc:
        print(f"[ref] Haru 读取校验失败：{exc}", file=sys.stderr)
        return 1

    print(f"[ref] 已写入 {OUT}")
    print("[ref] 重启 scripts\\start_chat.bat 才会用上新音色")
    return 0


def main() -> int:
    if "--list" in sys.argv:
        for d in (ROOT / "assets", ROOT / "assets" / "voices"):
            if not d.exists():
                continue
            for p in sorted(d.glob("*.wav")):
                print(f"  {p.relative_to(ROOT)}")
        return 0
    if len(sys.argv) < 2:
        print(__doc__)
        return 1
    speed = 1.0
    args = []
    for a in sys.argv[1:]:
        if a.startswith("--speed="):
            speed = float(a.split("=", 1)[1])
        elif not a.startswith("--"):
            args.append(a)
    sys.argv[1:] = args
    src = Path(args[0])
    if not src.is_absolute():
        src = ROOT / src
    if not src.exists():
        print(f"找不到 {src}", file=sys.stderr)
        return 1
    return install(src, speed)


if __name__ == "__main__":
    sys.exit(main())
