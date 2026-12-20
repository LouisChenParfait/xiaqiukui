"""声学啸叫看门狗自检（pet/howl.py + pet/dialogue.py 的接线）。

背景：老大 2026-12-07 13:26 录的 51 秒啸叫里，11.5 秒起是一段
9600 Hz 纯音，连着响了 39.7 秒。同样的纯音在桌宠自己的落盘波形
（models/.haru_llama/playback/play_degenerate_0007~0009）里就有，
那是进声卡之前的模型输出 —— 所以来源是模型输出崩塌，不是房间自激。

看门狗判据（两道）：
  1. 高频(>4kHz)能量占比 > 0.8
  2. 窄带确认：高频区的谱峰 3dB 带宽 < 5 Hz，且帧间峰位漂移 < 30 Hz
连续 hold_frames 帧都满足才判定。

不需要模型、不需要 GPU、不需要声卡。
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# 自检别往真机的诊断目录里写：_dump_frames / _dump_played 会写
# models/.haru_llama/playback，跑一次自检就把真机刚落盘的帧结构覆盖掉了。
import pet.dialogue as _dlg
_dlg.ROOT = Path(tempfile.gettempdir()) / "haru_test_dumps"

FAILURES = []


def check(name, cond, detail=""):
    if cond:
        print("  [OK]   " + name)
    else:
        print("  [FAIL] " + name + " " + str(detail))
        FAILURES.append(name)


def tone(freq=9601.0, level=0.12, n=3200):
    """一帧 9601 Hz 纯音（真机录到的那个频率）。"""
    import numpy as np
    t = np.arange(n, dtype=np.float32) / 24000.0
    return (np.sin(2.0 * np.pi * freq * t) * level).astype(np.float32)


def voice_like(n=3200, f0=300.0, level=0.15, seed=3):
    """一段宽带的类人声信号（基频 + 谐波 + 噪声），用来测误报。"""
    import numpy as np
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=np.float32) / 24000.0
    x = np.zeros(n, dtype=np.float32)
    for k in range(1, 12):
        x += (1.0 / k) * np.sin(2.0 * np.pi * f0 * k * t)
    x = x / np.max(np.abs(x)) + 0.12 * rng.standard_normal(n).astype(np.float32)
    return (x * level).astype(np.float32)


class ScriptBackend:
    """按剧本吐帧的假后端。"""

    name = "llama"

    def __init__(self, frames):
        from pet.backend import Frame
        from pet.player import SpeechGate
        self._frames = list(frames)
        self._i = 0
        self.gate = SpeechGate(frozenset(), tail_frames=0)
        self.silent_tokens = frozenset()
        self.Frame = Frame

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
        return self.Frame(audio=None, text="", done=True, token=None)


class FakePlayer:
    enabled = True
    muted = False

    def __init__(self):
        self.pushed = []
        self.cleared = 0
        self.faded = 0
        self.played_tag = None
        self.played_out_rms = 0.0

    def push(self, pcm, tag=None):
        import numpy as np
        self.pushed.append((pcm, tag))
        self.played_tag = tag
        if pcm is None:
            self.played_out_rms = 0.0
        else:
            a = np.asarray(pcm, dtype=np.float32)
            self.played_out_rms = float(np.sqrt(np.mean(a ** 2))) if a.size else 0.0

    def qsize(self):
        return 0

    def fade_in(self, seconds=0.3):
        pass

    def fade_out(self, seconds=0.4):
        self.faded += 1

    def clear(self):
        self.cleared += 1

    def recent_output(self, t0, t1):
        return None, None

    def depth_stats(self):
        return {"min": 0, "max": 0, "avg": 0.0, "samples": 0,
                "underruns": 0, "drops": 0}


def frame(audio, text=""):
    from pet.backend import Frame
    return Frame(audio=audio, text=text, done=False, token=1234)


def test_detector_unit():
    print("")
    print("== HowlDetector 单元 ==")
    from pet.howl import HowlDetector

    det = HowlDetector()
    fired = 0
    for _ in range(20):
        if det.feed(tone()):
            fired += 1
            break
    check("9.6kHz 纯音被抓住", fired == 1, fired)
    check("触发次数记上了", det.triggers == 1, det.triggers)

    det2 = HowlDetector()
    fired2 = 0
    for _ in range(20):
        if det2.feed(voice_like()):
            fired2 += 1
            break
    check("类人声宽带信号不误报", fired2 == 0, fired2)

    # 只喂 3 帧（不够 hold_frames）不该触发
    det3 = HowlDetector()
    fired3 = 0
    for _ in range(3):
        if det3.feed(tone()):
            fired3 += 1
            break
    check("连续帧不够不触发", fired3 == 0, fired3)

    # reset 之后重新武装
    det4 = HowlDetector()
    for _ in range(20):
        if det4.feed(tone()):
            break
    det4.reset()
    check("reset 后重新武装", det4.stats()["fired"] is False, det4.stats())


def test_dialogue_wiring():
    print("")
    print("== 对话主管接线（1 字 + 纯音，真机那次的样子）==")
    from pet.dialogue import Dialogue, DialogueConfig
    from pet.memory import MemoryStore

    tmp = Path(tempfile.mktemp(suffix=".jsonl"))
    try:
        ms = MemoryStore(tmp)
        # 第 1 帧带一个字（让「没出字就不放声」这条不生效），
        # 后面全是 9.6kHz 纯音 —— 真机录到的就是这一段
        script = [frame(tone(), "嗯")] + [frame(tone()) for _ in range(60)]
        be = ScriptBackend(script)
        pl = FakePlayer()
        d = Dialogue(backend=be, memory=ms, player=pl,
                     config=DialogueConfig(persona="tuan"))

        d.start()
        d.feed(None, True, 0.5)          # 老大开口，打开允许窗口
        used = 0
        for _ in range(40):
            used += 1
            if d.howl_triggers:
                break
            d.feed(None, False, 0.0)

        check("看门狗抓到了纯音", d.howl_triggers == 1, d.howl_triggers)
        check("比文字判据快（20 帧内就动手）", used <= 12, used)
        check("这一轮被作废", not d.speaking, d.speaking)
        check("排队里的声音被清掉", pl.cleared >= 1, pl.cleared)
        check("切断后不许她自己开新一轮", d._allow_until == 0.0, d._allow_until)
        import time as _t
        check("麦克风冷静期已开启", d._degenerate_until > _t.monotonic(),
              d._degenerate_until)
        check("纯音没写进记忆", ms.turns() == [],
              [r.get("text") for r in ms.turns()])
        check("统计里有啸叫计数", d.stats().get("howl_triggers") == 1,
              d.stats())
    finally:
        try:
            tmp.unlink()
        except Exception:
            pass


def test_normal_speech_not_cut():
    print("")
    print("== 正常语音不能被看门狗误伤 ==")
    from pet.dialogue import Dialogue, DialogueConfig

    # 正常说话：每隔几帧就出字（Haru 的帧结构本来就是「文字帧 -> 字音帧」），
    # 这样才不会被「距上次出字 N 帧」那条文字判据误伤。
    script = [frame(voice_like(), "老大你好" if k % 4 == 0 else "")
              for k in range(40)]
    be = ScriptBackend(script)
    pl = FakePlayer()
    d = Dialogue(backend=be, memory=None, player=pl,
                 config=DialogueConfig(persona="tuan"))
    d.start()
    d.feed(None, True, 0.5)
    for _ in range(30):
        d.feed(None, False, 0.0)
    check("正常语音没被判成啸叫", d.howl_triggers == 0, d.howl_triggers)
    check("也没被文字判据误伤", d.degenerate_turns == 0, d.degenerate_turns)
    check("这一轮还在说", d.speaking, d.speaking)


def test_switch_off():
    print("")
    print("== 看门狗可以关掉 ==")
    from pet.dialogue import Dialogue, DialogueConfig

    d = Dialogue(backend=ScriptBackend([]), memory=None, player=FakePlayer(),
                 config=DialogueConfig(persona="tuan", howl_hold_frames=0))
    check("howl_hold_frames=0 时不装检测器", d.howl is None, d.howl)


def test_real_sample():
    print("")
    print("== 真机落盘的 9.6kHz 纯音（有这个文件才跑）==")
    import wave
    import numpy as np
    from pet.howl import HowlDetector

    p = ROOT / "models" / ".haru_llama" / "playback" / "play_degenerate_0007.wav"
    if not p.exists():
        print("  [SKIP] 找不到落盘样本（models/.haru_llama/playback）")
        return
    w = wave.open(str(p))
    sr = w.getframerate()
    x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
    w.close()
    # 后端会不停往这个目录写新的落盘样本，写死的序号早晚会被覆盖成
    # 静音/普通语音。那时候断言是**假失败**：看门狗没坏，是样本没了。
    # 所以先看这个文件里到底还有没有可检测的声音：
    #   有 -> 必须抓住（真机跑飞的纯音逃不过看门狗）
    #   没有 -> 样本已被覆盖，跳过，等下次跑飞时再验
    rms = float(np.sqrt(np.mean(x ** 2))) if len(x) else 0.0
    if rms < 1e-3:
        print("  [SKIP] 落盘样本已被后端覆盖（rms=%.6f，不是纯音样本）" % rms)
        return
    det = HowlDetector(sample_rate=sr)
    fired = None
    for i in range(0, len(x) - 3200, 3200):
        if det.feed(x[i:i + 3200]):
            fired = i / sr
            break
    check("真机落盘的纯音被抓到", fired is not None, fired)
    if fired is not None:
        check("1 秒内就抓到", fired <= 1.2, fired)


def main() -> int:
    print("Haru v2.5 声学啸叫看门狗自检")
    print("=" * 44)
    test_detector_unit()
    test_dialogue_wiring()
    test_normal_speech_not_cut()
    test_switch_off()
    test_real_sample()
    print("")
    print("=" * 44)
    if FAILURES:
        print("失败 " + str(len(FAILURES)) + " 项：")
        for f in FAILURES:
            print("  - " + f)
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
