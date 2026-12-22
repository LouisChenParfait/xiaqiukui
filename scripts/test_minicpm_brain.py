# -*- coding: utf-8 -*-
"""回归：MiniCPM5-1B 文本大脑（方案 B 瘦身）—— 真模型 + 真 Dialogue + 真 TTSVoice 管道。

不测的东西：真实麦克风、真实 ASR 模型、真实 CosyVoice。那些靠实机验证。
这里测的是「文本大脑接进 Dialogue 之后整条主循环走得通」：

  ASR 转写 -> _drain_asr -> hear_user_text -> 生成
  -> step() 每帧吐一块字（零音频 + token=1）
  -> 门控/放行/断句/TTS 嗓子/气泡/记忆/收尾 全照旧
  -> /say「照说」直接吐指定台词，不经过模型
  -> 打断 cancel_pending 之后一个字都不漏出来

    python scripts\\test_minicpm_brain.py
"""

from __future__ import annotations

import queue
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np

import pet.dialogue as _dlg
_dlg.ROOT = Path(tempfile.gettempdir()) / "haru_test_dumps"

from pet.backend import Frame
from pet.localpaths import find_local_brain_model
from pet.tts import TTSVoice

FAILURES = []


def check(name, cond, detail=""):
    if cond:
        print("  [OK]   " + name)
    else:
        print("  [FAIL] " + name + " " + str(detail))
        FAILURES.append(name)


def wait_until(fn, timeout=8.0, step=0.02):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if fn():
            return True
        time.sleep(step)
    return fn()


def loud(level=0.05, n=3200):
    return np.full(n, level, dtype=np.float32)


# ==================================================================== 假件
class FakeStreamEngine:
    """假流式 TTS 引擎：模拟 CosyVoice 一块一块吐。"""

    name = "fake-stream"

    def __init__(self, pieces=2, frames_per_piece=3, level=0.2, gap=0.08):
        self.pieces = pieces
        self.frames_per_piece = frames_per_piece
        self.level = level
        self.gap = gap
        self.calls = []

    def load(self):
        pass

    def synth_stream(self, text):
        self.calls.append(text)
        for _ in range(self.pieces):
            time.sleep(self.gap)
            yield np.full(3200 * self.frames_per_piece, self.level,
                          dtype=np.float32)

    def cancel(self):
        pass

    def describe(self):
        return "fake-stream"


class PlayingQueuePlayer:
    """假播放器：一 push 就当作已经播出去了（更新 played_tag / played_out_rms）。

    真 AudioPlayer 是声卡回调里更新这两个字段；这里直接同步更新，
    这样 Dialogue 的「这一轮真出声了(_turn_audible)」判据能被走到。
    """

    enabled = True
    muted = False

    def __init__(self):
        self.q = []
        self.pushed = []
        self.faded = 0
        self.cleared = 0
        self.played_tag = None
        self.played_out_rms = 0.0
        self.played_samples = 0
        self.pushed_samples = 0

    def push(self, pcm, tag=None, fill=True):
        # 推进来就当声卡立刻播完了（不进队列：真播放器会消费，假件别把 drained 卡死）
        self.pushed.append((pcm, tag))
        self.pushed_samples += len(pcm)
        self.played_tag = tag
        self.played_out_rms = float(np.sqrt(np.mean(
            np.asarray(pcm, dtype=np.float32) ** 2)))
        self.played_samples += len(pcm)

    def qsize(self):
        return 0

    def fade_in(self, seconds=0.3):
        pass

    def fade_out(self, seconds=0.4):
        self.faded += 1

    def clear(self):
        self.cleared += 1
        self.played_out_rms = 0.0

    def recent_output(self, t0, t1):
        return None, None


class FakeASR:
    """假 ASR：不转写，测试自己往 out 里塞「老大说的话」。"""

    def __init__(self):
        self.out = queue.Queue()
        self.submitted = 0

    def submit(self, audio, sample_rate=24000):
        self.submitted += 1


# ==================================================================== 模型
_BE = None


def _backend():
    global _BE
    if _BE is None:
        from pet.minicpm_brain import MiniCPMBackend
        path = find_local_brain_model()
        if not Path(path).is_dir():
            raise RuntimeError("找不到 MiniCPM5-1B 模型目录：%s" % path)
        _BE = MiniCPMBackend(model_path=path, device="cuda")
    return _BE


# ==================================================================== 用例
def test_clean_line():
    print("")
    print("== clean_line：模型输出清洗 ==")
    from pet.minicpm_brain import clean_line
    check("去掉「秋裤：」前缀", clean_line("秋裤：今天下雨啦！") == "今天下雨啦！",
          clean_line("秋裤：今天下雨啦！"))
    check("去掉整句括号旁白", clean_line("（小声）你好呀！") == "你好呀！",
          clean_line("（小声）你好呀！"))
    check("纯旁白 -> 空", clean_line("（心里想：好累）") == "",
          repr(clean_line("（心里想：好累）")))
    check("去掉列点", clean_line("- 行啊！") == "行啊！", clean_line("- 行啊！"))
    check("去掉 think 段", clean_line("<think>先想想</think>\n行啊！") == "行啊！",
          clean_line("<think>先想想</think>\n行啊！"))
    check("去掉星号", clean_line("**你好**呀") == "你好呀", clean_line("**你好**呀"))
    check("剥引号", clean_line("“你好呀！”") == "你好呀！", clean_line("“你好呀！”"))
    check("去掉 emoji", clean_line("你好呀！😄") == "你好呀！", clean_line("你好呀！😄"))
    out = clean_line("这是一句非常非常长的话" * 8)
    check("超长截到 60 字以内并以句号收尾", len(out) <= 61 and out.endswith("。"),
          (len(out), out[-8:]))
    check("空输入 -> 空", clean_line("") == "" and clean_line(None) == "",
          repr(clean_line(None)))


def test_backend_frames():
    print("")
    print("== 文本大脑：生成 -> 每帧吐一块字（零音频 + token=1） ==")
    from pet.card import build_chat_prompt
    from pet.player import SpeechGate
    be = _backend()
    prompt = build_chat_prompt(persona="tuan")
    be.open(prompt)
    f0 = be.start()
    check("start() 给一个静音帧（无音频、无字）",
          f0.audio is None and f0.text == "", (f0.audio, f0.text))
    check("门控认「有字 token」为在说话",
          isinstance(be.gate, SpeechGate) and be.gate.is_speech(
              Frame(audio=np.zeros(3200, dtype=np.float32), text="你好。", token=1)))
    silent = be.step(None)
    check("没说话时 step() 给静音帧", silent.audio is None and silent.text == "",
          (silent.audio, silent.text))
    be.hear_user_text("今天好累啊")
    ok = wait_until(lambda: be._replies >= 1, timeout=15.0)
    check("模型在 15s 内给出了回复", ok, be._replies)
    chunks = []
    for _ in range(20):
        f = be.step(None)
        if f.text:
            chunks.append(f)
        else:
            break
    check("吐出来 1~6 块字", 1 <= len(chunks) <= 6, len(chunks))
    check("每块都是零音频 + token=1",
          all(c.audio is not None and len(c.audio) == 3200
              and float(np.max(np.abs(c.audio))) == 0.0 and c.token == 1
              for c in chunks), [(c.token, float(np.max(np.abs(c.audio))) if c.audio is not None else None) for c in chunks])
    reply = "".join(c.text for c in chunks)
    check("拼起来是一句非空中文", bool(reply.strip()), repr(reply))
    check("回复进了历史（user + assistant 两条）", len(be._history) == 2,
          be._history)
    print("       回复：%s" % reply)


def _new_dialogue(be):
    from pet.dialogue import Dialogue, DialogueConfig
    from pet.memory import MemoryStore
    tmp = Path(tempfile.mkdtemp(prefix="haru_minicpm_test_"))
    mem = MemoryStore(path=tmp / "memory.jsonl")
    pl = PlayingQueuePlayer()
    eng = FakeStreamEngine()
    tts = TTSVoice(eng, pl, high_water=6)
    tts.start()
    asr = FakeASR()
    texts, sentences, diags = [], [], []
    mp = tmp / "memory.jsonl"
    cfg = DialogueConfig(persona="tuan", turn_gap_frames=10)
    d = Dialogue(backend=be, memory=mem, player=pl, config=cfg, asr=asr,
                 tts=tts,
                 on_text=lambda t, k=None: texts.append(t),
                 on_sentence=lambda s, k=None: sentences.append(s),
                 on_diag=diags.append)
    d._next_frame_at = time.monotonic()
    d.start()
    d._next_frame_at = time.monotonic()
    return d, pl, tts, asr, eng, texts, sentences, diags, mem


def test_dialogue_two_turns():
    print("")
    print("== 对话主管 + 真实 MiniCPM + TTS 嗓子：老大说两句，她接两句 ==")
    be = _backend()
    be.close()
    d, pl, tts, asr, eng, texts, sentences, diags, mem = _new_dialogue(be)
    try:
        # 第 1 句
        mic = loud(0.05)
        for _ in range(4):
            d.feed(mic, True, 0.05)
        asr.out.put("今天外面下雨了")
        deadline = time.monotonic() + 25.0
        while time.monotonic() < deadline:
            d.feed(None, False, 0.0)
            if d._turns >= 1 and not d.speaking:
                break
        check("第 1 轮走完（说话了又收尾了）", d._turns >= 1 and not d.speaking,
              (d._turns, d.speaking))
        check("转写被收到", d.asr_texts == 1, d.asr_texts)
        check("TTS 念了至少一句", len(eng.calls) >= 1, eng.calls)
        check("气泡收到文字", any(t.strip() for t in texts), texts)
        check("没被判跑飞 / 照抄 / 哑掉",
              d.degenerate_turns == 0 and d.parrot_turns == 0
              and d.silent_turns == 0,
              (d.degenerate_turns, d.parrot_turns, d.silent_turns))
        check("这一轮出声了（_turn_audible）", d._turn_audible, d._turn_audible)
        turns = mem.turns(10)
        sp = [str(r.get("speaker")) for r in turns]
        check("记忆里有 user 和 pet 两条", "user" in sp and "pet" in sp, turns)
        print("       第 1 轮：%s" % " / ".join(eng.calls))

        # 第 2 句（历史累积）
        for _ in range(4):
            d.feed(mic, True, 0.05)
        asr.out.put("我待会儿要出门")
        n_calls = len(eng.calls)
        deadline = time.monotonic() + 25.0
        while time.monotonic() < deadline:
            d.feed(None, False, 0.0)
            if d._turns >= 2 and not d.speaking:
                break
        check("第 2 轮走完", d._turns >= 2 and not d.speaking, (d._turns, d.speaking))
        check("后端带着第 1 轮的历史（4 条）", len(be._history) == 4, be._history)
        reps = [c for r, c in be._history if r == "assistant"]
        repeat = len(reps) >= 2 and reps[-1] == reps[-2]
        if repeat:
            # 1B 偶尔还是照抄上一句：被断句器去重丢掉，是模型波动不算管道故障
            print("       （第 2 轮模型复读了上一句，被去重丢掉）")
            check("复读句没有念出去（去重生效）", len(eng.calls) == n_calls,
                  eng.calls[n_calls:])
        else:
            check("第 2 轮也念了", len(eng.calls) > n_calls, eng.calls[n_calls:])
        check("第 2 轮仍没跑飞/照抄/哑掉",
              d.degenerate_turns == 0 and d.parrot_turns == 0
              and (d.silent_turns == 0 or repeat),
              (d.degenerate_turns, d.parrot_turns, d.silent_turns))
        print("       第 2 轮：%s" % " / ".join(eng.calls[n_calls:]))
    finally:
        try:
            tts.stop()
        except Exception:
            pass
        d.stop()


def test_say_forced_line():
    print("")
    print("== /say 照说：不经模型，原样把指定台词说出来 ==")
    be = _backend()
    be.close()
    d, pl, tts, asr, eng, texts, sentences, diags, mem = _new_dialogue(be)
    line = "老大我在呢，别急。"
    try:
        t0 = time.monotonic()
        d.say(line)
        dt = time.monotonic() - t0
        check("照说在 15s 内走完", dt < 15.0, round(dt, 2))
        check("TTS 念的就是那句原话", eng.calls == [line], eng.calls)
        check("气泡收到的也是那句", any(line in t for t in texts), texts)
        check("照说之后回到聊天会话（历史已清空）", len(be._history) == 0,
              be._history)
        check("照说没被判跑飞/照抄",
              d.degenerate_turns == 0 and d.parrot_turns == 0,
              (d.degenerate_turns, d.parrot_turns))
    finally:
        try:
            tts.stop()
        except Exception:
            pass
        d.stop()


def test_cancel_pending():
    print("")
    print("== 打断：cancel_pending 之后不再漏字 ==")
    from pet.card import build_chat_prompt
    be = _backend()
    be.open(build_chat_prompt(persona="tuan"))
    be.start()
    be.hear_user_text("老大，你能详细讲讲今天都发生了什么事情吗？")
    be.cancel_pending()
    time.sleep(1.5)
    leaked = []
    for _ in range(10):
        f = be.step(None)
        if f.text:
            leaked.append(f.text)
    check("打断之后一块字都没漏出来", not leaked, leaked)
    check("打断后的历史是空的", len(be._history) == 0, be._history)
    be.close()


def main():
    print("=" * 62)
    print("MiniCPM5-1B 文本大脑回归（真模型 + 真 Dialogue + 真 TTSVoice）")
    print("=" * 62)
    test_clean_line()
    try:
        test_backend_frames()
        test_dialogue_two_turns()
        test_say_forced_line()
        test_cancel_pending()
    finally:
        global _BE
        if _BE is not None:
            try:
                _BE.close()
            except Exception:
                pass
    print("")
    if FAILURES:
        print("FAILED %d 项：" % len(FAILURES))
        for f in FAILURES:
            print("   - " + f)
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
