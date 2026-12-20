# -*- coding: utf-8 -*-
"""音色漂移看门狗的回归测试。

跑法：
    .venv-clean/Scripts/python.exe scripts/test_voice_guard.py

测什么
------
1. 基频估计准不准（合成信号，基频已知）
2. 会不会判降八度（女声带强二次谐波，不能报成一半）
3. 看门狗会不会误报（女声 -> 不漂）、会不会漏报（男声 -> 漂）
4. 真机参考音 assets/voice.wav 的基频在不在女声区
"""
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np

from pet.voice_guard import (DRIFT_RATIO, VoiceGuard, describe_f0,
                             estimate_f0, reference_f0)

SR = 24000
PASS = 0
FAIL = 0


def check(name, ok, detail=""):
    global PASS, FAIL
    if ok:
        PASS += 1
        print("  ok   %s %s" % (name, detail))
    else:
        FAIL += 1
        print("  FAIL %s %s" % (name, detail))


def tone(f0, seconds=2.0, harmonics=(1.0, 0.5, 0.25), sr=SR):
    """带谐波的合成人声（近似）。"""
    t = np.arange(int(seconds * sr), dtype=np.float32) / float(sr)
    out = np.zeros_like(t)
    for k, amp in enumerate(harmonics, start=1):
        out += amp * np.sin(2 * math.pi * f0 * k * t)
    # 一点音高抖动，更像真人
    out *= 1.0 + 0.02 * np.sin(2 * math.pi * 3.1 * t)
    peak = float(np.abs(out).max())
    if peak > 0:
        out = out / peak * 0.3
    return out.astype(np.float32)


print("[1] 基频估计")
for target in (120.0, 180.0, 279.0, 330.0):
    f0, voiced = estimate_f0(tone(target))
    err = abs(f0 - target) / target
    check("基频 %.0f Hz" % target, err < 0.06,
          "-> 实测 %.1f Hz（有声 %.1f 秒）" % (f0, voiced))

print("[2] 不判降八度（强二次谐波）")
f0, _ = estimate_f0(tone(279.0, harmonics=(1.0, 1.0, 0.6)))
check("279 Hz 带强二次谐波", abs(f0 - 279.0) / 279.0 < 0.08,
      "-> 实测 %.1f Hz" % f0)

print("[3] 看门狗判定")
guard = VoiceGuard(ref_f0=279.0)
res_f = guard.check(tone(279.0, seconds=3.0))
res_m = guard.check(tone(120.0, seconds=3.0))
res_mid = guard.check(tone(205.0, seconds=3.0))
check("女声不报漂", not res_f["drift"],
      "-> %.0f Hz vs 阈值 %.0f Hz" % (res_f["f0"], guard.threshold))
check("男声报漂", res_m["drift"],
      "-> %.0f Hz" % res_m["f0"])
check("临界值附近不报漂", not res_mid["drift"],
      "-> %.0f Hz（阈值 %.0f）" % (res_mid["f0"], guard.threshold))

print("[4] 有声太短不判")
short = tone(120.0, seconds=0.3)
res_short = guard.check(short)
check("0.3 秒不判", not res_short["drift"],
      "-> 有声 %.2f 秒，f0 %.0f" % (res_short["voiced"], res_short["f0"]))

print("[5] 真机参考音")
ref = ROOT / "assets" / "voice.wav"
if ref.is_file():
    f0 = reference_f0(str(ref))
    check("voice.wav 基频在女声区", 230.0 <= f0 <= 340.0,
          "-> %.1f Hz（%s）" % (f0, describe_f0(f0)))
    g2 = VoiceGuard(ref_f0=f0)
    check("参考音自身不报漂", not g2.check(tone(f0))["drift"],
          "-> 阈值 %.0f Hz" % g2.threshold)
else:
    check("voice.wav 存在", False, "文件不在")

print("[6] 阈值比例")
check("默认漂移比例 0.70", abs(DRIFT_RATIO - 0.70) < 1e-9,
      "-> %.2f" % DRIFT_RATIO)

print()
print("passed %d, failed %d" % (PASS, FAIL))
sys.exit(1 if FAIL else 0)
