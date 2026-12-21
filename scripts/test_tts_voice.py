# -*- coding: utf-8 -*-
"""回归：TTS 嗓子层（v3.8）—— Haru 当大脑，TTS 当嗓子。

背景（老大定调）
----------------
桌宠的本质意义是**双工**，所以不能抛弃 Haru；但**可以换嗓子**。
于是走「Haru 当大脑 + TTS 当嗓子」：模型照常实时跑、照常听麦克风、
照常决定什么时候开口、被打断立刻让话；只是它吐出来的**音频帧不再外放**
（模型音频头的「句中哑巴」就是从那儿来的），改成把它这一轮说的**文字**
交给 TTS 念。

这一层要保证的事
----------------
1. **双工没丢**：模型照常产帧、照常被麦克风喂、插话照常打断。
2. **哑巴从根上没了**：模型自己排的静音有多长都不影响嗓子的连续性
   （播放器推的是 TTS 的帧，模型的帧率不再约束播放时钟）。
3. **打断要真断**：插话时没念出来的话统统作废。
4. **文字和声音一起出现**：气泡不能先跑完、嘴还在说上一句。
5. **背角色卡的那一轮一个字都不许念出去**。

不需要模型、不需要 GPU、不需要声卡、不需要联网。

    python scripts\test_tts_voice.py
"""

from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np

# 自检别往真机的诊断目录里写
import pet.dialogue as _dlg
_dlg.ROOT = Path(tempfile.gettempdir()) / "haru_test_dumps"

from pet.backend import Frame
from pet.player import AudioPlayer, SpeechGate
from pet.tts import TTSVoice, build_engine
from pet.utterance import UtteranceAssembler

FAILURES = []


def check(name, cond, detail=""):
    if cond:
        print("  [OK]   " + name)
    else:
        print("  [FAIL] " + name + " " + str(detail))
        FAILURES.append(name)


def wait_until(fn, timeout=5.0, step=0.02):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if fn():
            return True
        time.sleep(step)
    return fn()


def loud(level=0.05, n=3200):
    return np.full(n, level, dtype=np.float32)


# ==================================================================== 假件
class FakeEngine:
    """假 TTS 引擎：固定长度、固定电平。"""

    name = "fake"

    def __init__(self, frames=5, level=0.2, delay=0.0):
        self.frames = frames
        self.level = level
        self.delay = delay
        self.calls = []

    def load(self):
        pass

    def synth(self, text):
        self.calls.append(text)
        if self.delay:
            time.sleep(self.delay)
        return np.full(3200 * self.frames, self.level, dtype=np.float32)

    def describe(self):
        return "fake"


class FakeStreamEngine:
    """假流式引擎：一句分几块吐，块与块之间隔一小会儿（模拟 CosyVoice）。"""

    name = "fake-stream"

    def __init__(self, pieces=3, frames_per_piece=2, level=0.2, gap=0.15):
        self.pieces = pieces
        self.frames_per_piece = frames_per_piece
        self.level = level
        self.gap = gap
        self.calls = []
        self.cancel_calls = 0

    def load(self):
        pass

    def synth_stream(self, text):
        self.calls.append(text)
        for _ in range(self.pieces):
            time.sleep(self.gap)
            yield np.full(3200 * self.frames_per_piece, self.level,
                          dtype=np.float32)

    def cancel(self):
        self.cancel_calls += 1

    def describe(self):
        return "fake-stream"


class QueuePlayer:
    """会真的排队（能测背压和 drained）的假播放器。"""

    enabled = True
    muted = False

    def __init__(self):
        self.q = []
        self.pushed = []
        self.filled = []
        self.faded = 0
        self.cleared = 0

    def push(self, pcm, tag=None, fill=True):
        self.pushed.append((pcm, tag))
        self.filled.append(fill)
        self.q.append((pcm, tag))

    def qsize(self):
        return len(self.q)

    def drain(self):
        out = self.q[:]
        self.q.clear()
        return out

    def fade_in(self, seconds=0.3):
        pass

    def fade_out(self, seconds=0.4):
        self.faded += 1

    def clear(self):
        self.cleared += 1
        self.q.clear()

    def recent_output(self, t0, t1):
        return None, None

    def depth_stats(self):
        return {"min": 0, "max": 0, "avg": 0.0, "samples": 0,
                "underruns": 0, "drops": 0}


class FakeTTS:
    """假嗓子层：只记录对话主管跟它说了什么。"""

    def __init__(self):
        self.spoken = []
        self.cancelled = []
        self.drained_flag = True
        self.stopped = False

    def speak(self, text, tag=None):
        self.spoken.append((text, tag))
        return True

    def cancel(self, tag=None):
        self.cancelled.append(tag)

    def drained(self, tag=None):
        return self.drained_flag

    def stop(self):
        self.stopped = True


class ScriptBackend:
    """按剧本吐帧的假后端。"""

    name = "llama"

    def __init__(self, frames):
        self._frames = list(frames)
        self._i = 0
        self.gate = SpeechGate(frozenset(), tail_frames=0)
        self.silent_tokens = frozenset()

    def open(self, system_prompt, reference=None, *, speak_first=True):
        self._i = 0

    def start(self):
        return self._next()

    def step(self, user_audio):
        return self._next()

    def close(self):
        pass

    def _next(self):
        if self._i < len(self._frames):
            f = self._frames[self._i]
            self._i += 1
            return f
        return Frame(audio=None, text="", done=True, token=None)


# ==================================================================== 用例
def test_engine_factory():
    print("")
    print("== 引擎工厂 ==")
    check("空规格 = 不换嗓子", build_engine("") is None)
    check("空规格（None）= 不换嗓子", build_engine(None) is None)
    e = build_engine("kokoro:zf_042")
    check("kokoro:zf_042 能造出来", e is not None and e.voice == "zf_042",
          getattr(e, "voice", None))
    e2 = build_engine("cosyvoice:qiuku")
    check("cosyvoice:qiuku 能造出来（流式引擎）",
          e2 is not None and e2.voice == "qiuku", getattr(e2, "voice", None))
    e3 = build_engine("cosy:qiuku")
    check("cosy:qiuku 是同一个引擎（别名）",
          type(e3).__name__ == "CosyVoiceEngine", type(e3).__name__)
    check("不认识的引擎要报错", _raises(lambda: build_engine("wat:1")))


def _raises(fn):
    try:
        fn()
        return False
    except Exception:
        return True


def test_player_fill_switch():
    print("")
    print("== 播放器：fill=False 不填洞 ==")
    p = AudioPlayer()
    p.enabled = True
    p.push(loud(0.2), tag=1)
    p.push(loud(0.0002), tag=1)          # 空洞帧 -> 默认会被填
    p._q.get_nowait()
    filled = p._q.get_nowait()[0]
    check("默认会填空洞（v3.7 行为还在）",
          float(np.sqrt(np.mean(np.asarray(filled) ** 2))) > 0.01,
          float(np.sqrt(np.mean(np.asarray(filled) ** 2))))

    p2 = AudioPlayer()
    p2.enabled = True
    p2.push(loud(0.2), tag=1)
    p2.push(loud(0.0002), tag=1, fill=False)   # TTS 嗓子：原样推进
    p2._q.get_nowait()
    q = p2._q.get_nowait()[0]
    lvl = float(np.sqrt(np.mean(np.asarray(q) ** 2)))
    check("fill=False 不填（停顿就是停顿）", lvl < 0.01, lvl)
    check("fill=False 不计入填洞统计", p2._holes_fixed == 0, p2._holes_fixed)


def test_flush_partial():
    print("")
    print("== 断句器：flush_partial 提前交出半句 ==")
    a = UtteranceAssembler()
    a.feed("老大，你刚才")
    check("半句留在缓冲里", a.pending == "老大，你刚才", a.pending)
    tail = a.flush_partial()
    check("flush_partial 交出这半句", tail == "老大，你刚才", tail)
    check("交完缓冲就空了", a.pending == "", a.pending)
    check("整轮原话还在（气泡不能掉字）", "老大，你刚才" in a.current, a.current)
    check("这一轮还没结束", a.turn.ended_at is None, a.turn.ended_at)


def test_voice_pipeline():
    print("")
    print("== 嗓子层：投递 -> 合成 -> 推进播放器 ==")
    eng = FakeEngine(frames=5)
    pl = QueuePlayer()
    v = TTSVoice(eng, pl, high_water=3)
    v.start()
    try:
        v.speak("你好。", tag=7)
        # 背压：播放器队列深了就等（等声卡把帧消费掉）。
        # 硬塞的话播放器会把最旧的帧挤掉，句头就没了。
        wait_until(lambda: len(pl.pushed) >= 3)
        time.sleep(0.2)
        check("背压生效：队列到 3 帧就停", len(pl.pushed) == 3, len(pl.pushed))
        check("还没播完时不算 drained", not v.drained(7))
        check("标签是这一轮的", all(t == 7 for _, t in pl.pushed))
        check("合成线程只合成了一次", eng.calls == ["你好。"], eng.calls)

        # 声卡开始消费 -> 剩下的帧推出去
        def pump():
            pl.drain()
            return len(pl.pushed) >= 5
        ok = wait_until(pump)
        check("五帧都推进去了", ok and len(pl.pushed) == 5, len(pl.pushed))

        def pump2():
            pl.drain()
            return v.drained(7)
        ok = wait_until(pump2)
        check("播完之后 drained 为真", ok, v.stats())
    finally:
        v.stop()


def test_voice_stream():
    print("")
    print("== 嗓子层：流式引擎边合成边推（CosyVoice）==")
    eng = FakeStreamEngine(pieces=3, frames_per_piece=2, gap=0.15)
    pl = QueuePlayer()
    v = TTSVoice(eng, pl, high_water=20)
    v.start()
    try:
        v.speak("今天天气不错。", tag=9)
        ok = wait_until(lambda: len(pl.pushed) >= 2, timeout=1.0)
        check("第一块到了就推给播放器（不等整句）",
              ok and len(pl.pushed) == 2, len(pl.pushed))
        check("还没吐完时不算 drained", not v.drained(9))
        ok = wait_until(lambda: len(pl.pushed) >= 6, timeout=3.0)
        check("三块共 6 帧都推完", ok and len(pl.pushed) == 6, len(pl.pushed))

        def pump():
            pl.drain()
            return v.drained(9)
        check("播完 drained 为真", wait_until(pump, timeout=2.0), v.stats())
    finally:
        v.stop()


def test_voice_stream_cancel():
    print("")
    print("== 嗓子层：流式合成中途插话，作废后不再推块 ==")
    eng = FakeStreamEngine(pieces=5, frames_per_piece=2, gap=0.15)
    pl = QueuePlayer()
    v = TTSVoice(eng, pl, high_water=20)
    v.start()
    try:
        v.speak("老大，你听我说。", tag=4)
        wait_until(lambda: len(pl.pushed) >= 2, timeout=1.0)
        v.cancel(4)
        check("插话会通知引擎取消", eng.cancel_calls >= 1, eng.cancel_calls)
        n_at_cancel = len(pl.pushed)
        time.sleep(0.6)
        check("作废后不再往播放器推新帧",
              len(pl.pushed) == n_at_cancel, (n_at_cancel, len(pl.pushed)))
    finally:
        v.stop()


def test_voice_cancel():
    print("")
    print("== 嗓子层：插话时没念出来的话要作废 ==")
    eng = FakeEngine(frames=5, delay=0.25)
    pl = QueuePlayer()
    v = TTSVoice(eng, pl, high_water=3)
    v.start()
    try:
        v.speak("喂，你还在吗？", tag=3)
        time.sleep(0.05)
        v.cancel(3)
        time.sleep(0.5)
        check("作废之后一帧都没推出去", len(pl.pushed) == 0, len(pl.pushed))
        check("作废之后算 drained", v.drained(3))
    finally:
        v.stop()


def _dialogue(script, tts, player=None):
    from pet.dialogue import Dialogue, DialogueConfig
    be = ScriptBackend(script)
    pl = player or QueuePlayer()
    d = Dialogue(backend=be, player=pl, config=DialogueConfig(persona="tuan"),
                 tts=tts)
    d._next_frame_at = time.monotonic()
    d.start()
    d._next_frame_at = time.monotonic()
    return d, pl


def test_dialogue_tts_branch():
    print("")
    print("== 对话主管：TTS 模式下模型的音频不外放 ==")
    tts = FakeTTS()
    script = [Frame(audio=loud(0.2), text="老大。", done=False, token=1)]
    d, pl = _dialogue(script, tts)
    check("模型这一轮说了话", d.speaking, d.speaking)
    check("模型的音频没有进播放器", len(pl.pushed) == 0, len(pl.pushed))
    check("这句话交给了 TTS", len(tts.spoken) == 1, tts.spoken)
    if tts.spoken:
        check("交的是整句", tts.spoken[0][0] == "老大。", tts.spoken[0])
        check("标签是这一轮的轮次号", tts.spoken[0][1] == d._turn_id,
              tts.spoken[0])


def test_dialogue_parrot_blocked():
    print("")
    print("== 对话主管：背角色卡的那一轮一个字都不许念 ==")
    tts = FakeTTS()
    card = "秋裤我是老大我是老大的小伙伴我是秋裤的"
    script = [Frame(audio=loud(0.2), text=card + "。", done=False, token=1)]
    d, pl = _dialogue(script, tts)
    d._echo_basis = card
    d.feed(None, False, 0.0)
    check("判成照抄提示词", d._turn_parrot, d._turn_parrot)
    check("一句都没交给 TTS", len(tts.spoken) == 0, tts.spoken)
    check("这一轮被作废（计数 +1）", d.parrot_turns == 1, d.parrot_turns)


def test_dialogue_waits_for_tts():
    print("")
    print("== 对话主管：轮次结束要等声音真的播完 ==")
    tts = FakeTTS()
    tts.drained_flag = False
    script = ([Frame(audio=loud(0.2), text="老大。", done=False, token=1)]
              + [Frame(audio=loud(0.0), text="", done=False, token=1)] * 40)
    d, pl = _dialogue(script, tts)
    for _ in range(40):
        d.feed(None, False, 0.0)
        if not d.speaking:
            break
    check("声音没播完就不收尾", d.speaking, d.speaking)
    tts.drained_flag = True
    for _ in range(40):
        d.feed(None, False, 0.0)
        if not d.speaking:
            break
    check("播完了才收尾", not d.speaking, d.speaking)


def test_dialogue_interrupt_cancels():
    print("")
    print("== 对话主管：插话要把没念出来的话作废 ==")
    tts = FakeTTS()
    script = ([Frame(audio=loud(0.2), text="老大，你在吗？", done=False, token=1)]
              + [Frame(audio=loud(0.2), text="", done=False, token=1)] * 10)
    d, pl = _dialogue(script, tts)
    d._interrupt()
    check("这一轮被作废了", tts.cancelled, tts.cancelled)
    check("作废的是这一轮的轮次号",
          tts.cancelled and tts.cancelled[0] == d._turn_id, tts.cancelled)


def test_pace_realtime():
    print("")
    print("== 节拍：TTS 模式按墙钟产帧 ==")
    from pet.dialogue import Dialogue, DialogueConfig
    be = ScriptBackend([Frame(audio=loud(0.1), text="", done=False, token=1)])
    pl = QueuePlayer()
    d = Dialogue(backend=be, player=pl, config=DialogueConfig(persona="tuan"),
                 tts=FakeTTS())
    d._next_frame_at = None
    t0 = time.monotonic()
    d._pace_realtime()
    dt = time.monotonic() - t0
    check("会等一帧的节拍（0~150ms）", 0.0 <= dt <= 0.15, dt)
    check("下一次节拍点在 ~133ms 之后",
          d._next_frame_at - time.monotonic() > 0.0, d._next_frame_at)


def main():
    print("=" * 62)
    print("TTS 嗓子层回归（Haru 当大脑 + TTS 当嗓子）")
    print("=" * 62)
    test_engine_factory()
    test_player_fill_switch()
    test_flush_partial()
    test_voice_pipeline()
    test_voice_stream()
    test_voice_stream_cancel()
    test_voice_cancel()
    test_dialogue_tts_branch()
    test_dialogue_parrot_blocked()
    test_dialogue_waits_for_tts()
    test_dialogue_interrupt_cancels()
    test_pace_realtime()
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
