# -*- coding: utf-8 -*-
"""塌方恢复自检：跑飞之后必须换新会话。

背景（2026-12-07 真机事故）
--------------------------
老大录的 13:58 那段：先是一段 9.6kHz 啸叫（模型跑飞），被切断之后，
她接下来的话被切成 0.1~0.27 秒的碎块——「说话不连贯、颤颤巍巍、有抖动」。

查下来不是播放链路在切：
  - 播放器的欠载计数那段时间几乎没涨（几十分钟才 +30），撑不起 8 秒 25 段静音；
  - 录音里那些「空档」是**精确的数字零**，长度都等于一个播放帧（133ms）；
  - 帧结构落盘显示：文字帧照吐，但音频头只敢出一小段一小段
    （MCP「照说这一句」那条路径上更极端：39 帧全是文字，音频 rms=2e-05）。

=> 结论：模型在塌方之后**同一个会话里一直吐碎块**。光掐声没用，
   必须**换一个新会话**，她才恢复成正常说话。

这个自检钉住这几件事：
  1. 跑飞被切断 -> 必须重建会话；
  2. 重建完不能连着重建（否则一轮塌方能触发好几次重建）；
  3. 正常说话绝不重建；
  4. 「只吐字不出声」必须分两种形态：
     - 帧帧都在出字、却一帧声音都没有 = 音频头哑了 -> 必须抓住；
     - 只吐一两个字然后安静 = 模型的正常停顿 -> 绝不能砍。
       砍了会「砍一轮 -> 重建 -> 又踩同一个坑」无限循环：真机日志里
       「跑飞 4->6 / 重建 4->6」就是这么转起来的，每次重建烧 2 秒。

不需要模型、不需要 GPU、不需要声卡。
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

FAILURES = []


def check(name, cond, detail=""):
    if cond:
        print("  [OK]   " + name)
    else:
        print("  [FAIL] " + name + " " + str(detail))
        FAILURES.append(name)


def voice(level=0.15, n=3200):
    import numpy as np
    rng = np.random.default_rng(3)
    t = np.arange(n, dtype=np.float32) / 24000.0
    x = np.zeros(n, dtype=np.float32)
    for k in range(1, 12):
        x += (1.0 / k) * np.sin(2.0 * np.pi * 300.0 * k * t)
    x = x / np.max(np.abs(x)) + 0.12 * rng.standard_normal(n).astype(np.float32)
    return (x * level).astype(np.float32)


def silent(n=3200):
    import numpy as np
    return np.full(n, 0.00002, dtype=np.float32)


class ScriptBackend:
    """按剧本吐帧的假后端，并记录会话被重建了几次。"""

    name = "llama"

    def __init__(self, frames):
        from pet.backend import Frame
        from pet.player import SpeechGate
        self._frames = list(frames)
        self._i = 0
        self.gate = SpeechGate(frozenset(), tail_frames=0)
        self.silent_tokens = frozenset()
        self.Frame = Frame
        self.opens = 0

    def open(self, system_prompt, reference=None, *, speak_first=True):
        self.opens += 1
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


def make(frames, **cfg):
    from pet.dialogue import Dialogue, DialogueConfig
    be = ScriptBackend(frames)
    pl = FakePlayer()
    d = Dialogue(backend=be, memory=None, player=pl,
                 config=DialogueConfig(persona="tuan", **cfg))
    return d, be, pl


def frame(audio, text="", token=None):
    from pet.backend import Frame
    return Frame(audio=audio, text=text, done=False, token=token)


def redirect_dumps():
    """测试别往真机的诊断目录里写（会覆盖真机落盘的帧结构）。"""
    import pet.dialogue as dlg
    dlg.ROOT = Path(tempfile.gettempdir()) / "haru_test_dumps"


def test_collapse_triggers_rebuild():
    print("")
    print("== 跑飞被切断 -> 必须换新会话 ==")
    # 30 帧有声、零字：这就是「跑飞（有声没字）」的形态
    script = [frame(voice(), "") for _ in range(30)]
    d, be, pl = make(script)
    d.start()
    d.feed(None, True, 0.5)
    d._last_rebuild = 0.0          # 允许触发重建
    for _ in range(40):
        d.feed(None, False, 0.0)
        if d.degenerate_turns:
            break
    check("跑飞被抓住了", d.degenerate_turns == 1, d.degenerate_turns)
    check("会话被重建了", d.recovery_rebuilds == 1, d.recovery_rebuilds)
    check("后端确实重新 open 过", be.opens == 2, be.opens)
    check("重建后不再出声（等老大先开口）", d._allow_until == 0.0, d._allow_until)


def test_text_without_voice_is_cut():
    print("")
    print("== 音频头哑了（帧帧出字、零声音）必须被抓 ==")
    # 真塌方的形态：每一帧都在出字，却一帧音频都没有（rms=2e-05）
    script = [frame(silent(), "老大老大老大老大") for _ in range(12)]
    d, be, pl = make(script)
    d.start()
    d.feed(None, True, 0.5)
    d._last_rebuild = 0.0
    for _ in range(40):
        d.feed(None, False, 0.0)
        if d.degenerate_turns:
            break
    check("只吐字不出声被判跑飞", d.degenerate_turns == 1, d.degenerate_turns)
    check("这一轮被作废", not d.speaking, d.speaking)
    check("确实重建了会话", d.recovery_rebuilds == 1, d.recovery_rebuilds)


def test_short_text_only_not_cut():
    print("")
    print("== 只吐一两个字然后安静（正常停顿）绝不能砍 ==")
    # 真机帧结构：这种形态每一轮都有（「嗯」「老二」「我说老大」）。
    # 砍了会「砍一轮 -> 重建 -> 又踩同一个坑」无限循环。
    script = ([frame(silent(), "老大") for _ in range(3)]
              + [frame(silent(), "") for _ in range(40)])
    d, be, pl = make(script)
    d.start()
    d.feed(None, True, 0.5)
    for _ in range(50):
        d.feed(None, False, 0.0)
    check("没有误判跑飞", d.degenerate_turns == 0, d.degenerate_turns)
    check("没有重建会话", d.recovery_rebuilds == 0, d.recovery_rebuilds)
    check("按正常静音收尾（这一轮无声音）", d.silent_turns == 1, d.silent_turns)
    check("判据没被降级（只遇到一次）", d._textonly_disabled is False,
          d._textonly_disabled)


def test_textonly_streak_downgrades():
    print("")
    print("== 连续两轮都是这个形态 -> 降级，绝不无限循环 ==")
    script = [frame(silent(), "老大老大老大老大") for _ in range(12)]
    d, be, pl = make(script)
    d.start()
    d.feed(None, True, 0.5)
    d._last_rebuild = 0.0
    for _ in range(40):
        d.feed(None, False, 0.0)
        if d.degenerate_turns:
            break
    check("第一轮被抓", d.degenerate_turns == 1, d.degenerate_turns)
    # 重建后老大再开口，新会话又吐了一串字 -> 第二轮应该降级而不是再砍
    d._degenerate_until = 0.0     # 麦克风冷静期已过（否则这一声会被当成回声丢掉）
    d.feed(None, True, 0.5)
    for _ in range(40):
        d.feed(None, False, 0.0)
        if d._textonly_disabled:
            break
    check("第二轮没有再砍（只砍了 1 次）", d.degenerate_turns == 1,
          d.degenerate_turns)
    check("已经降级", d._textonly_disabled is True, d._textonly_disabled)
    check("降级后不再重建会话", d.recovery_rebuilds == 1, d.recovery_rebuilds)


def test_no_rebuild_storm():
    print("")
    print("== 重建不能连着来 ==")
    script = [frame(voice(), "") for _ in range(30)]
    d, be, pl = make(script)
    d.start()
    d.feed(None, True, 0.5)
    d._last_rebuild = 0.0
    for _ in range(120):
        d.feed(None, False, 0.0)
    check("重建次数没爆（<=2）", d.recovery_rebuilds <= 2, d.recovery_rebuilds)
    check("统计里有重建计数", "recovery_rebuilds" in d.stats(), d.stats())


def test_normal_speech_never_rebuilds():
    print("")
    print("== 正常说话绝不重建 ==")
    script = [frame(voice(), "老大你好呀" if k % 4 == 0 else "") for k in range(60)]
    d, be, pl = make(script)
    d.start()
    d.feed(None, True, 0.5)
    for _ in range(60):
        d.feed(None, False, 0.0)
    check("没有重建", d.recovery_rebuilds == 0, d.recovery_rebuilds)
    check("没有误判跑飞", d.degenerate_turns == 0, d.degenerate_turns)


def test_burst_counter():
    print("")
    print("== 有声段计数（碎块检测的底数）==")
    # 有声 -> 静音 -> 有声 -> 静音：应该数出 2 段
    script = ([frame(voice(), "") for _ in range(3)]
              + [frame(silent(), "") for _ in range(2)]
              + [frame(voice(), "") for _ in range(3)])
    d, be, pl = make(script)
    d.start()
    d.feed(None, True, 0.5)
    for _ in range(8):
        d.feed(None, False, 0.0)
    check("数出 2 段有声", d._turn_bursts == 2, d._turn_bursts)
    check("帧计数在走", d._turn_frames_count >= 8, d._turn_frames_count)


def test_dump_seq_not_overwritten():
    print("")
    print("== 诊断落盘的文件名不能被重建覆盖 ==")
    d, be, pl = make([frame(voice(), "") for _ in range(30)])
    d.start()
    d.feed(None, True, 0.5)
    d._last_rebuild = 0.0
    for _ in range(40):
        d.feed(None, False, 0.0)
        if d.degenerate_turns:
            break
    import pet.dialogue as dlg
    folder = Path(dlg.ROOT) / "models" / ".haru_llama" / "playback"
    files = sorted(p.name for p in folder.glob("frames_*.txt")) if folder.exists() else []
    check("帧结构落盘了", len(files) >= 1, files)
    check("序号是单调的（不会每轮覆盖同一个文件）",
          len(set(files)) == len(files), files)


if __name__ == "__main__":
    redirect_dumps()
    test_collapse_triggers_rebuild()
    test_text_without_voice_is_cut()
    test_short_text_only_not_cut()
    test_textonly_streak_downgrades()
    test_no_rebuild_storm()
    test_normal_speech_never_rebuilds()
    test_burst_counter()
    test_dump_seq_not_overwritten()
    print("")
    if FAILURES:
        print("FAILED: %d" % len(FAILURES))
        for f in FAILURES:
            print("  - " + f)
        sys.exit(1)
    print("ALL PASS")
