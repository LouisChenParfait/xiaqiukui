# -*- coding: utf-8 -*-
# 记忆链测试：老大说的话 -> 离线 ASR -> 记忆 -> 下一轮提示词。
#
# 测的是整条链，不是单个函数：
#     麦克风帧(voiced) -> 切出「一段话」 -> ASR 转写 -> memory.append("user")
#     -> 事实卡 / 事实化 -> facts_block -> build_system_prompt
#
# 外加两条「不许发生」：
#     * 回声（她自己的声音被转写成老大的话）不许进记忆
#     * 老大的正常口语不许被模型侧的严格规则误杀
#
# 用法：python scripts/test_memory_chain.py
#
# 注意：真 ASR 那项会用 Windows 自带的中文 TTS（Microsoft Huihui）
# 合成一段测试语音，不需要额外依赖；跳过就用 --no-real。

from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np

from pet.asr import AsrEngine, resample_to_16k
from pet.card import build_system_prompt
from pet.dialogue import Dialogue, DialogueConfig
from pet.memory import MemoryStore
from pet.sanitize import is_gibberish, worth_remembering

PASS = 0
FAIL = 0


def check(name: str, ok: bool, detail: str = "") -> None:
    global PASS, FAIL
    if ok:
        PASS += 1
        print("  [OK]   %s" % name)
    else:
        FAIL += 1
        print("  [FAIL] %s %s" % (name, detail))


def frame_audio(frames: int, amp: float = 0.2) -> np.ndarray:
    # 一帧 3200 点 @24kHz = 133ms
    t = np.arange(frames * 3200, dtype=np.float32) / 24000.0
    return (amp * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)


class FakeBackend:
    def step(self, pcm):
        return None

    def start(self, *a, **k):
        return None


class FakeAsr:
    """假 ASR：submit 时把预设文本丢进 out，模拟转写完成。"""

    def __init__(self, texts=None):
        self.out = queue.Queue()
        self.submitted = []
        self._texts = list(texts or [])

    def submit(self, pcm, rate):
        self.submitted.append((np.asarray(pcm, dtype=np.float32), int(rate)))
        if self._texts:
            self.out.put(self._texts.pop(0))

    def stop(self):
        pass


def make_dialogue(tmpdir: Path, asr=None, mem=None):
    ms = mem or MemoryStore(tmpdir / "memory.jsonl")
    d = Dialogue(FakeBackend(), ms, asr=asr, config=DialogueConfig())
    d._session_ready = True
    return d, ms


def feed_voiced(d, frames: int) -> None:
    pcm = frame_audio(frames)
    for i in range(frames):
        d.feed(pcm[i * 3200:(i + 1) * 3200], True, 0.2)


def feed_silence(d, frames: int) -> None:
    pcm = np.zeros(3200, dtype=np.float32)
    for _ in range(frames):
        d.feed(pcm, False, 0.0)


# ---------------------------------------------------------------- 各项测试
def test_cut_segment(tmp: Path) -> None:
    print("[1] 切段：说完一段话就交出去转写")
    asr = FakeAsr()
    d, _ms = make_dialogue(tmp / "cut", asr)
    feed_voiced(d, 20)
    check("说话中还没提交", len(asr.submitted) == 0, str(len(asr.submitted)))
    feed_silence(d, 14)
    check("静音够久就切了一段", len(asr.submitted) == 1, str(len(asr.submitted)))
    if asr.submitted:
        audio, rate = asr.submitted[0]
        sec = len(audio) / float(rate or 24000)
        check("音频长度对（20 帧 ≈ 2.67 秒）", 2.4 < sec < 2.9, "%.2fs" % sec)
        check("采样率是 24000", rate == 24000, str(rate))


def test_short_not_remembered(tmp: Path) -> None:
    print("[2] 太短的片段不算说话")
    asr = FakeAsr()
    d, _ms = make_dialogue(tmp / "short", asr)
    feed_voiced(d, 2)
    feed_silence(d, 14)
    check("2 帧（0.27 秒）不提交", len(asr.submitted) == 0, str(len(asr.submitted)))


def test_text_into_memory(tmp: Path) -> None:
    print("[3] 转写出来的文字进记忆（speaker=user）")
    asr = FakeAsr(["老大你好呀。"])
    d, ms = make_dialogue(tmp / "text", asr)
    feed_voiced(d, 20)
    feed_silence(d, 14)
    feed_silence(d, 1)          # 再喂一帧，让 drain 取到结果
    recs = [r for r in ms.turns(10) if r.get("speaker") == "user"]
    check("记忆里有 user 记录", len(recs) == 1, str(recs))
    if recs:
        check("内容对", "你好呀" in str(recs[0].get("text") or ""),
              str(recs[0].get("text")))


def test_fact_and_prompt(tmp: Path) -> None:
    print("[4] 事实卡 + 下一轮提示词带上")
    asr = FakeAsr(["我明天要去北京出差。"])
    d, ms = make_dialogue(tmp / "fact", asr)
    feed_voiced(d, 20)
    feed_silence(d, 14)
    feed_silence(d, 1)
    gists = ms.gists()
    check("事实化出一条短期事实", any("北京出差" in g for g in gists), str(gists))
    block = ms.facts_block()
    check("facts_block 里有这条", "北京出差" in block, block[:120])
    prompt = build_system_prompt(memory="", facts=block, history="",
                                 history_mode="facts")
    check("系统提示词里带上了", "北京出差" in prompt, prompt[-160:])


def test_pet_echo_dropped(tmp: Path) -> None:
    print("[5] 回声（她自己的声音）不许进记忆")
    asr = FakeAsr(["我在这儿陪着你呢别累着自己"])
    d, ms = make_dialogue(tmp / "echo", asr)
    ms.append("pet", "我在这儿陪着你呢，别累着自己。")
    feed_voiced(d, 20)
    feed_silence(d, 14)
    feed_silence(d, 1)
    users = [r for r in ms.turns(10) if r.get("speaker") == "user"]
    check("回声没进记忆", len(users) == 0, str(users))
    check("记了丢弃次数", d.asr_echo_drops == 1, str(d.asr_echo_drops))


def test_user_lenient_model_strict() -> None:
    print("[6] 用户侧宽松、模型侧仍然严格")
    line = "我明天要去北京出差记得提醒我买火车票"   # 19 字，没标点
    check("老大这句话在模型侧确实会被判胡话", is_gibberish(line))
    check("用户侧放行（不误杀老大）", not is_gibberish(line, user=True))
    check("worth_remembering 用户侧放行",
          worth_remembering(line, user=True))
    check("模型侧仍然拦", not worth_remembering(line))
    # 真胡话两边都要拦
    for bad in ("哈哈哈哈哈哈", "你诶你好你好啊诋毁你好诋毁你好诋毁你好诋毁诋毁啊"):
        check("胡话用户侧也拦：%s" % bad[:8], not worth_remembering(bad, user=True))


def test_real_asr(tmp: Path) -> None:
    print("[7] 真 ASR 端到端（Windows 中文 TTS 合成语音 -> 转写 -> 记忆）")
    wav = tmp / "tts.wav"
    ps = ("Add-Type -AssemblyName System.Speech; "
          "$s=New-Object System.Speech.Synthesis.SpeechSynthesizer; "
          "$s.SelectVoice('Microsoft Huihui Desktop'); "
          "$s.SetOutputToWaveFile('%s'); "
          "$s.Speak('老大你好，我明天要去北京出差，记得提醒我买火车票。'); "
          "$s.SetOutputToNull()" % wav)
    try:
        subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                       timeout=60, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL, check=False)
    except Exception as exc:
        check("合成语音", False, str(exc))
        return
    if not wav.exists():
        check("合成语音（没有中文 TTS，跳过）", True)
        return
    import wave
    w = wave.open(str(wav), "rb")
    rate = w.getframerate()
    raw = w.readframes(w.getnframes())
    w.close()
    audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    audio24 = resample_to_16k(audio, rate)
    # 24k -> 16k 用的是同一个函数，这里要的是 24k，所以反过来重采样
    from pet.asr import resample_to_16k as _r
    try:
        from scipy.signal import resample_poly
        import math as _m
        g = _m.gcd(16000, 24000)
        audio24 = resample_poly(audio24, 24000 // g, 16000 // g).astype(np.float32)
    except Exception:
        pass

    engine = AsrEngine("base")
    t0 = time.time()
    text = engine.transcribe(audio, rate)
    dt = time.time() - t0
    check("真 ASR 转写出文字", bool(text), repr(text))
    check("转写内容对得上（含北京出差）", "北京出差" in text.replace(" ", ""),
          repr(text))
    check("转写够快（%d 秒音频用了 %.2f 秒）" % (len(audio) // rate, dt),
          dt < max(4.0, len(audio) / rate), "%.2fs" % dt)

    # 走完整条链：切帧 -> 喂对话 -> 转写 -> 写记忆
    fake = FakeAsr([text])
    d, ms = make_dialogue(tmp / "real", fake)
    pcm_frames = [audio24[i:i + 3200] for i in range(0, len(audio24) - 3200, 3200)]
    for fr in pcm_frames:
        d.feed(fr, True, 0.2)
    feed_silence(d, 14)
    feed_silence(d, 1)
    users = [r for r in ms.turns(10) if r.get("speaker") == "user"]
    check("整条链走通：记忆里有 user 记录", len(users) >= 1, str(users))
    if users:
        check("记忆内容是转写结果",
              "北京" in str(users[0].get("text") or ""),
              str(users[0].get("text")))




def test_asr_subprocess(tmp: Path) -> None:
    print("[8] 真 ASR 走**独立子进程**（pet/asr_server）")
    # 为什么单独测：主进程里跑着 torch，它和 ctranslate2 都带 OpenMP，
    # 同进程初始化两套会 C 层 abort（真机事故：后端无 traceback 直接消失）。
    # 所以 ASR 必须是独立进程，这条链路必须测到。
    wav = tmp / "tts_sub.wav"
    ps = ("Add-Type -AssemblyName System.Speech; "
          "$s=New-Object System.Speech.Synthesis.SpeechSynthesizer; "
          "$s.SelectVoice('Microsoft Huihui Desktop'); "
          "$s.SetOutputToWaveFile('%s'); "
          "$s.Speak('老大你好，我明天要去北京出差，记得提醒我买火车票。'); "
          "$s.SetOutputToNull()" % wav)
    try:
        subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                       timeout=60, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL, check=False)
    except Exception as exc:
        check("合成语音", False, str(exc))
        return
    if not wav.exists():
        check("合成语音（没有中文 TTS，跳过）", True)
        return
    import wave
    w = wave.open(str(wav), "rb")
    rate = w.getframerate()
    raw = w.readframes(w.getnframes())
    w.close()
    audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    try:
        from scipy.signal import resample_poly
        import math as _m
        g = _m.gcd(rate, 24000)
        audio24 = resample_poly(audio, 24000 // g, rate // g).astype(np.float32)
    except Exception:
        audio24 = audio
    from pet.asr import AsrWorker
    worker = AsrWorker("base")
    try:
        worker.submit(audio24, 24000)
        try:
            text = worker.out.get(timeout=90)
        except queue.Empty:
            text = ""
        check("子进程转写出了文字", bool(text), repr(text))
        check("内容对得上（含北京出差）", "北京出差" in text.replace(" ", ""),
              repr(text))
        check("子进程握手成功", worker.ready, str(worker.status()))
    finally:
        worker.stop()


def main() -> int:
    if "--no-real" in sys.argv:
        print("跳过真 ASR 项")
        global PASS, FAIL
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            test_cut_segment(tmp)
            test_short_not_remembered(tmp)
            test_text_into_memory(tmp)
            test_fact_and_prompt(tmp)
            test_pet_echo_dropped(tmp)
            test_user_lenient_model_strict()
    else:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            test_cut_segment(tmp)
            test_short_not_remembered(tmp)
            test_text_into_memory(tmp)
            test_fact_and_prompt(tmp)
            test_pet_echo_dropped(tmp)
            test_user_lenient_model_strict()
            test_real_asr(tmp)
            test_asr_subprocess(tmp)
    print("")
    print("=" * 56)
    print("通过 %d 项，失败 %d 项" % (PASS, FAIL))
    return 1 if FAIL else 0


if __name__ == "__main__":
    raise SystemExit(main())
