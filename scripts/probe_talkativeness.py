"""量「磕磕绊绊 / 抽风」——同一段参考音下改 eop_bias 和参考音本身。

用户反馈：「声音还是有些磕磕绊绊的……目前说话还是有些抽风」。

指标（一次对话里都算）：
    段数        模型一共说了几段
    短段数      短于 5 帧(0.67s) 的段数 = 磕巴次数，越少越顺
    说话占比    有声帧/总帧
    平均间隔    两段之间的平均静默秒数
    最长静默    最长的一段沉默（秒），这是「说完突然没了」的观感来源

跑法：
    .venv-clean\Scripts\python.exe scripts\probe_talkativeness.py
    PROBE_CASES="0.8|ref|assets\voice.wav,1.2|ref|assets\voice.wav,0.8|fast|assets\voices\huihui_fast120.wav"
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

SPEECH_RMS = 0.002
FRAME = 3200
SHORT = 5          # 短于 5 帧算「磕巴」


def analyze(energies):
    runs = []
    cur = 0
    for e in energies:
        if e > SPEECH_RMS:
            cur += 1
        elif cur:
            runs.append(cur)
            cur = 0
    if cur:
        runs.append(cur)
    gaps = []
    pos = 0
    starts = []
    for e in energies:
        if e > SPEECH_RMS:
            if not starts or pos - starts[-1][1] > 1:
                starts.append([pos, pos])
            else:
                starts[-1][1] = pos
        pos += 1
    for i in range(1, len(starts)):
        gaps.append(starts[i][0] - starts[i - 1][1] - 1)
    speech = sum(runs)
    return {
        "bursts": len(runs),
        "short": sum(1 for r in runs if r < SHORT),
        "duty": speech / max(len(energies), 1),
        "avg_gap": (np.mean(gaps) * 0.1333) if gaps else 0.0,
        "max_gap": (max(gaps) * 0.1333) if gaps else 0.0,
        "avg_run": (np.mean(runs) * 0.1333) if runs else 0.0,
    }


def main() -> int:
    from haru import HaruModel, DuplexConfig, DuplexSession
    from haru.audio import load_audio, prepare_reference
    from pet.card import build_system_prompt

    model_dir = ROOT / "models" / "Haru-4B"
    if not model_dir.exists():
        print("没有 models/Haru-4B，跳过")
        return 0

    print("加载模型…", flush=True)
    model = HaruModel.from_pretrained(str(model_dir), device="cuda")
    card = build_system_prompt("user_talk", "老大就在旁边，随便聊点什么",
                               persona="tuan", facts="", history="", other_name="老大")

    default_ref = ROOT / "assets" / "voice.wav"
    ref_audio = load_audio(str(default_ref), sample_rate=24000) if default_ref.exists() else None
    user = np.asarray(ref_audio[:FRAME], dtype=np.float32) if ref_audio is not None else None
    silence = np.zeros(FRAME, dtype=np.float32)

    n = int(os.environ.get("PROBE_FRAMES", "200"))
    cases_raw = os.environ.get(
        "PROBE_CASES",
        "0.8|ref|assets/voice.wav,1.2|ref|assets/voice.wav,"
        "0.8|fast|assets/voices/huihui_fast120.wav,1.2|fast|assets/voices/huihui_fast120.wav")
    cases = []
    for c in cases_raw.split(","):
        bias, tag, rel = c.split("|")
        p = ROOT / rel.replace("/", os.sep)
        if p.exists():
            cases.append((float(bias), tag, p))
        else:
            print(f"[probe] 跳过 {c}（{p} 不存在）", flush=True)

    print("")
    print(f"{'eop_bias':>8} {'参考音':>6} | {'段数':>4} {'磕巴':>4} {'说话占比':>8} "
          f"{'平均间隔':>8} {'最长静默':>8} {'平均每段':>8}")
    print("-" * 74)
    for bias, tag, path in cases:
        ref = prepare_reference(load_audio(str(path), sample_rate=24000), sample_rate=24000)
        cfg = DuplexConfig(speak_first=False, eop_bias=bias, seed=42)
        sess = DuplexSession(model, system_prompt=card, reference=ref, config=cfg)
        sess.start()
        energies = []
        for i in range(n):
            u = user if (i < 23 and user is not None) else silence
            f = sess.step(u)
            a = np.asarray(f.audio, dtype=np.float32)
            energies.append(float(np.sqrt(np.mean(a * a))))
        m = analyze(energies)
        print(f"{bias:>8} {tag:>6} | {m['bursts']:>4} {m['short']:>4} {m['duty'] * 100:>7.1f}% "
              f"{m['avg_gap']:>7.1f}s {m['max_gap']:>7.1f}s {m['avg_run']:>7.2f}s", flush=True)
    print("")
    print("磕巴 = 短于 0.67s 的段数（越少越顺）；平均每段 = 一口气说多长。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
