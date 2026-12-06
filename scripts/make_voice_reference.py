r"""生成 Haru 参考音色 assets\voice.wav。

为什么不再用 Windows SAPI
------------------------
这台机器上 System.Speech 只有两个音色，中文那个是
「Microsoft Huihui Desktop - Chinese (Simplified)」——听感明显偏年长
（用户原话："她的音色现在听起来像老阿姨"）。改用 Edge TTS（微软官方
神经网络 TTS），可选音色多且都年轻：

    zh-CN-XiaoxiaoNeural   女声，温和自然（默认推荐）
    zh-CN-XiaoyiNeural     女声，活泼年轻
    zh-CN-YunxiaNeural     男声，少年感（最贴近像素萌娃）
    zh-CN-YunxiNeural      男声，活泼
    zh-CN-YunjianNeural    男声，浑厚

用法
----
    python scripts\make_voice_reference.py --list
    python scripts\make_voice_reference.py --all            # 一批候选存 assets\voices\
    python scripts\make_voice_reference.py --voice zh-CN-XiaoyiNeural --set

--set 会覆盖 assets\voice.wav（旧的 SAPI 版自动备份成 voice_sapi_huihui.wav）。
Haru 只从参考音频取音色，不取语义，所以念什么内容都不影响。
"""

from __future__ import annotations

import argparse
import asyncio
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "assets" / "voice.wav"
VOICE_DIR = ROOT / "assets" / "voices"
BACKUP = ROOT / "assets" / "voice_sapi_huihui.wav"

# 连续自然的中文，覆盖陈述/疑问/语气，参考音本身要干净、时长 10~25s
TEXT = (
    "你好呀，我叫团团。今天的天气还不错，我刚刚趴在窗边晒了一会儿太阳，"
    "晒得眼睛都眯起来了。你呢，今天过得怎么样？有没有遇到什么好玩儿的事情呀？"
)

PRESETS = {
    "zh-CN-XiaoxiaoNeural": ("女声 · 温和自然", "+0%", "+0Hz"),
    "zh-CN-XiaoyiNeural": ("女声 · 活泼年轻", "+5%", "+10Hz"),
    "zh-CN-YunxiaNeural": ("男声 · 少年感", "+0%", "+8Hz"),
    "zh-CN-YunxiNeural": ("男声 · 活泼", "+0%", "+0Hz"),
    "zh-CN-YunjianNeural": ("男声 · 浑厚", "-5%", "-4Hz"),
}


async def _synth(voice: str, text: str, out_path: Path,
                 rate: str = "+0%", pitch: str = "+0Hz") -> None:
    import edge_tts
    out_path.parent.mkdir(parents=True, exist_ok=True)
    comm = edge_tts.Communicate(text, voice, rate=rate, pitch=pitch)
    await comm.save(str(out_path))


def _decode_to_wav(src: Path, dst: Path, sr: int = 24000) -> None:
    """mp3 -> 24kHz 单声道 wav（soundfile / audioread / ffmpeg 依次兜底）。"""
    import numpy as np
    data = None
    try:
        import soundfile as sf
        data, _ = sf.read(str(src), dtype="float32", always_2d=False)
    except Exception:
        data = None
    if data is None:
        try:
            import librosa
            data, _ = librosa.load(str(src), sr=sr, mono=True)
        except Exception:
            data = None
    if data is None:
        import subprocess
        tmp = dst.with_suffix(".raw")
        subprocess.run(["ffmpeg", "-y", "-i", str(src), "-ac", "1", "-ar", str(sr),
                        "-f", "f32le", str(tmp)], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        data = np.fromfile(tmp, dtype="<f4")
        tmp.unlink(missing_ok=True)
    data = np.asarray(data, dtype=np.float32)
    if data.ndim > 1:
        data = data.mean(axis=1)
    import soundfile as sf
    sf.write(str(dst), data, sr, subtype="PCM_16")


def _list_voices() -> list[dict]:
    import edge_tts
    try:
        return asyncio.run(edge_tts.list_voices())
    except Exception:
        return []


def make_one(voice: str, rate: str = "+0%", pitch: str = "+0Hz",
             out: Path = OUT) -> Path:
    mp3 = out.with_suffix(".mp3")
    asyncio.run(_synth(voice, TEXT, mp3, rate, pitch))
    _decode_to_wav(mp3, out)
    try:
        mp3.unlink()
    except OSError:
        pass
    return out


def main() -> int:
    global TEXT
    ap = argparse.ArgumentParser(description="生成 Haru 参考音色")
    ap.add_argument("--list", action="store_true", help="列出可用中文音色")
    ap.add_argument("--voice", default="zh-CN-XiaoyiNeural", help="要合成的音色")
    ap.add_argument("--rate", default=None, help="语速，如 +10%%")
    ap.add_argument("--pitch", default=None, help="音高，如 +10Hz")
    ap.add_argument("--all", action="store_true", help="生成全部预设候选")
    ap.add_argument("--set", dest="set_default", action="store_true",
                    help="生成到 assets\\voice.wav（当前使用的那份）")
    ap.add_argument("--text", default=TEXT, help="念的内容（只影响音色演示，不影响克隆）")
    args = ap.parse_args()
    TEXT = args.text

    if args.list:
        try:
            import edge_tts
        except ImportError:
            print("需要 edge-tts：pip install edge-tts", file=sys.stderr)
            return 1
        voices = [v for v in _list_voices() if v.get("Locale", "").startswith("zh-CN")]
        print("可用中文音色（Edge TTS）：")
        for v in voices:
            mark = " *" if v.get("ShortName") in PRESETS else "  "
            print(f" {mark} {v.get('ShortName'):<32} {v.get('Gender',''):<8} "
                  f"{v.get('VoiceTag',{}).get('VoicePersonalities','')}")
        print("\n * = 预设候选")
        return 0

    try:
        import edge_tts  # noqa: F401
    except ImportError:
        print("需要 edge-tts：pip install edge-tts", file=sys.stderr)
        return 1

    if args.all:
        VOICE_DIR.mkdir(parents=True, exist_ok=True)
        for name, (desc, rate, pitch) in PRESETS.items():
            r = args.rate if args.rate is not None else rate
            p = args.pitch if args.pitch is not None else pitch
            dst = VOICE_DIR / f"{name}.wav"
            print(f"[voice] {name}（{desc}）-> {dst.name}", flush=True)
            try:
                make_one(name, r, p, dst)
            except Exception as exc:
                print(f"  失败：{exc}", file=sys.stderr)
        print(f"\n候选都在 {VOICE_DIR}")
        print("试听后挑一个：python scripts\\make_voice_reference.py "
              "--voice <名字> --set")
        return 0

    name = args.voice
    rate = args.rate if args.rate is not None else PRESETS.get(name, ("", "+0%", "+0Hz"))[1]
    pitch = args.pitch if args.pitch is not None else PRESETS.get(name, ("", "+0%", "+0Hz"))[2]
    if OUT.exists() and not BACKUP.exists():
        shutil.copy2(OUT, BACKUP)
        print(f"[voice] 旧参考音已备份到 {BACKUP.name}")
    try:
        make_one(name, rate, pitch, OUT)
    except Exception as exc:
        print(f"合成失败：{exc}", file=sys.stderr)
        return 1
    size = OUT.stat().st_size
    print(f"[voice] 已生成 {OUT}（{name} rate={rate} pitch={pitch}, {size} bytes）")
    print("重启 scripts\\start_chat.bat 即会自动带上新的 --reference")
    return 0


if __name__ == "__main__":
    sys.exit(main())
