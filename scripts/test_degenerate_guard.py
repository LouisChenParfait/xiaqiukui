"""v2.5 啸叫闭环守卫自检。

背景（2026-12-07 真机事故）
--------------------------
模型跑飞（吐了 1 个字就一直响，或干脆一个字都不吐）-> 外放出去
-> 麦克风把它收了回来 -> VAD 判成「老大在说话」-> 开新一轮 -> 又跑飞
-> 无限循环 = 用户听到的啸叫。

三道闸（都在 pet/dialogue.py）
------------------------------
1) 跑飞判定改看「距上次出新字过了多少帧」。
   旧判据看「这一轮总共说了几个字是不是 0」—— 沾一个字就永远不触发。
   实测那轮 502 Hz 的长啸就是「1 字」，一路响到 30 秒硬闸才被收。
2) 判定命中后**真的**掐掉声音（fade_out + clear：排队里的也要清，
   不然它还在 0.8 秒抖动缓冲里等着照播）。
3) 切断之后不许她自己开新一轮（_allow_until 归零）+ 麦克风冷静期
   （把 pcm 置零再喂模型，别让这段回声变成「老大在说话」）。

不需要模型、不需要 GPU、不需要声卡。
"""

from __future__ import annotations

import sys
import tempfile
import time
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


def loud(level=0.05):
    import numpy as np
    return np.full(3200, level, dtype=np.float32)


class ScriptBackend:
    """按剧本吐帧的假后端：可以精确控制「这一帧有没有字」。"""

    name = "llama"          # 和真机一致：走 facts 记忆模式

    def __init__(self, frames):
        from pet.backend import Frame
        from pet.player import SpeechGate
        self._frames = list(frames)
        self._i = 0
        self.gate = SpeechGate(frozenset(), tail_frames=0)
        self.silent_tokens = frozenset()
        self.last_pcm = None
        self.steps = 0
        self.Frame = Frame

    def open(self, system_prompt, reference=None, *, speak_first=True):
        self._i = 0

    def start(self):
        return self._next()

    def step(self, user_audio):
        self.steps += 1
        self.last_pcm = user_audio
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
    """记录收播动作的假播放器（不碰声卡）。"""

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
        # 报告「这一轮真的播出去了没有」：对话主管靠它决定文字能不能上气泡。
        self.played_tag = tag
        if pcm is None:
            self.played_out_rms = 0.0
        else:
            a = np.asarray(pcm, dtype=np.float32)
            self.played_out_rms = float(np.sqrt(np.mean(a ** 2))) if a.size else 0.0

    def qsize(self):
        return 0                 # 队列恒浅：_pace 不会 sleep，测试跑得快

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


def frame(text="", level=0.05):
    from pet.backend import Frame
    return Frame(audio=loud(level), text=text, done=False, token=1234)


def test_degenerate_cut():
    print("")
    print("== 跑飞切断（1 字长啸就是真机那次的样子）==")
    from pet.dialogue import Dialogue, DialogueConfig
    from pet.memory import MemoryStore

    tmp = Path(tempfile.mktemp(suffix=".jsonl"))
    try:
        ms = MemoryStore(tmp)
        # 剧本：先吐 1 个字，然后一路只有声音没有字（502 Hz 长啸的形态）
        script = [frame("嗯")] + [frame("") for _ in range(80)]
        be = ScriptBackend(script)
        pl = FakePlayer()
        d = Dialogue(backend=be, memory=ms, player=pl,
                     config=DialogueConfig(persona="tuan"))

        d.start()
        check("开始后进入说话状态", d.speaking, d.speaking)

        for _ in range(60):
            if d.degenerate_turns:
                break
            d.feed(None, False, 0.0)

        check("跑飞被识别出来", d.degenerate_turns == 1,
              d.degenerate_turns)
        check("跑飞那一轮被收了", not d.speaking, d.speaking)
        check("队列里的声音被清掉（不会照播）",
              pl.cleared >= 1, pl.cleared)
        check("播出中的声音被淡出", pl.faded >= 1, pl.faded)
        check("切断后不许她自己开新一轮",
              d._allow_until == 0.0, d._allow_until)
        check("麦克风冷静期已开启",
              d._degenerate_until > time.monotonic(),
              d._degenerate_until)
        check("跑飞的那句字没写进记忆",
              ms.turns() == [], [r.get("text") for r in ms.turns()])

        # 切断之后继续喂帧：她不能自己又开一轮
        for _ in range(20):
            d.feed(None, False, 0.0)
        check("切断后不会自己重新开轮",
              not d.speaking, d.speaking)
        check("连续多轮只记一次跑飞",
              d.degenerate_turns == 1, d.degenerate_turns)
    finally:
        try:
            tmp.unlink()
        except Exception:
            pass


def test_long_hole_cut():
    print("")
    print("== 句中哑掉一大截又接着出字 -> 整轮作废 + 换新会话 ==")
    from pet.dialogue import Dialogue, DialogueConfig

    # 剧本 = 真机退化轮的样子（v3.7.1 实测）：
    #   说一句 -> 哑 20 帧（2.7s）-> 又接着出字，而且内容在复读自己
    script = ([frame("说。")]
              + [frame("", level=0.0) for _ in range(20)]
              + [frame("你说了什么话？")]
              + [frame("", level=0.0) for _ in range(30)])
    be = ScriptBackend(script)
    pl = FakePlayer()
    d = Dialogue(backend=be, memory=None, player=pl,
                 config=DialogueConfig(persona="tuan"))
    d.start()
    for _ in range(40):
        if d.long_hole_turns:
            break
        d.feed(None, False, 0.0)
    check("句中哑掉被识别出来", d.long_hole_turns == 1, d.long_hole_turns)
    check("这一轮被收了（不在说话状态）", not d.speaking, d.speaking)
    check("队列里的声音被清掉（不会照播）", pl.cleared >= 1, pl.cleared)
    check("切断后不许她自己开新一轮", d._allow_until == 0.0, d._allow_until)


def test_lead_in_silence_not_cut():
    print("")
    print("== 一轮开头就哑很久，不算退化 ==")
    from pet.dialogue import Dialogue, DialogueConfig

    # 还没说话就安静了很久，然后才开口：这是正常的起头留白
    script = ([frame("", level=0.0) for _ in range(20)]
              + [frame("老大你在吗")]
              + [frame("", level=0.0) for _ in range(10)])
    be = ScriptBackend(script)
    pl = FakePlayer()
    d = Dialogue(backend=be, memory=None, player=pl,
                 config=DialogueConfig(persona="tuan"))
    d.start()
    for _ in range(25):
        d.feed(None, False, 0.0)
    check("起头留白没有被当成哑轮", d.long_hole_turns == 0,
          d.long_hole_turns)


def test_normal_pause_not_cut():
    print("")
    print("== 正常的短停顿不能被当成退化 ==")
    from pet.dialogue import Dialogue, DialogueConfig

    # 每 8 帧说一次，中间只安静 7 帧（< 12 帧的阀值）
    script = []
    for i in range(60):
        if i % 8 == 0:
            script.append(frame("老大你好", level=0.05))
        else:
            script.append(frame("", level=0.0))
    be = ScriptBackend(script)
    pl = FakePlayer()
    d = Dialogue(backend=be, memory=None, player=pl,
                 config=DialogueConfig(persona="tuan"))
    d.start()
    for _ in range(50):
        d.feed(None, False, 0.0)
    check("正常短停顿没有被当成哑轮", d.long_hole_turns == 0,
          d.long_hole_turns)


def test_mic_cooldown():
    print("")
    print("== 麦克风冷静期（切断回声喂回模型）==")
    import numpy as np
    from pet.dialogue import Dialogue, DialogueConfig

    script = [frame("嗯")] + [frame("") for _ in range(80)]
    be = ScriptBackend(script)
    pl = FakePlayer()
    d = Dialogue(backend=be, memory=None, player=pl,
                 config=DialogueConfig(persona="tuan"))
    d.start()
    for _ in range(60):
        if d.degenerate_turns:
            break
        d.feed(None, False, 0.0)
    check("已进入冷静期", d._degenerate_until > time.monotonic())

    before = d._allow_until
    noise = np.full(3200, 0.25, dtype=np.float32)   # 假装回声
    d.feed(noise, True, 0.25)
    got = be.last_pcm
    check("冷静期里麦克风被置零（不喂给模型）",
          got is not None and float(np.max(np.abs(got))) == 0.0,
          None if got is None else float(np.max(np.abs(got))))
    check("冷静期里的回声不会重新开不可一轮",
              d._allow_until == before, (before, d._allow_until))


def test_normal_turn_not_cut():
    print("")
    print("== 正常话轮不能被误伤 ==")
    from pet.dialogue import Dialogue, DialogueConfig

    # 每 8 帧出一次字（间隔小于 12 帧的阀值），总字数也超过 8
    script = []
    for i in range(60):
        script.append(frame("老大你好" if i % 8 == 0 else ""))
    be = ScriptBackend(script)
    pl = FakePlayer()
    texts = []
    d = Dialogue(backend=be, memory=None, player=pl,
                 config=DialogueConfig(persona="tuan"),
                 on_text=lambda t, k: texts.append(t))
    d.start()
    for _ in range(50):
        d.feed(None, False, 0.0)
    check("正常话轮没被判成跑飞",
          d.degenerate_turns == 0, d.degenerate_turns)
    check("正常话轮还在说", d.speaking, d.speaking)
    check("正常话轮的字上了气泡", len(texts) > 0, texts)


def test_parrot_resets():
    print("")
    print("== 照抄之后下一轮能恢复出声 ==")
    from pet.dialogue import Dialogue, DialogueConfig

    bad = "秋裤我是老大 我是老大的小伙伴我是秋裤的"
    # 剧本：背角色卡那帧 -> 两帧空 -> 新一轮说「你好哦」
    script = [frame(bad)] + [frame("") for _ in range(2)] + [frame("你好哦")] * 10
    be = ScriptBackend(script)
    pl = FakePlayer()
    d = Dialogue(backend=be, memory=None, player=pl,
                 config=DialogueConfig(persona="tuan"))
    d.start()
    d.feed(None, False, 0.0)
    check("背角色卡被拦下", d._turn_parrot is True, d._turn_parrot)
    check("背角色卡的声音被清掉", pl.cleared >= 1, pl.cleared)

    d._end_turn()
    # 老大重新开口（真实场景就是这一步）
    d._allow_until = time.monotonic() + 30.0
    pl.pushed.clear()
    for _ in range(6):
        d.feed(None, False, 0.0)
    check("新一轮把「照抄」标记清掉了",
          d._turn_parrot is False, d._turn_parrot)
    loud_pushed = [p for p, _ in pl.pushed
                   if p is not None and float(abs(p).max()) > 0.01]
    check("新一轮的声音没被误静音", len(loud_pushed) > 0,
          len(loud_pushed))


def test_warmup_frame_without_text():
    print("")
    print("== 预热帧没有字也不能崩（真机踩过）==")
    from pet.dialogue import Dialogue, DialogueConfig

    # 2026-12-07 真机事故：新增 _turn_text_gap 时只加到了 _reset_turn，
    # 没加到 __init__。start() 的预热帧**没有字** -> 走进 else 分支 ->
    # AttributeError -> 后端启动即崩。单元测试首帧带字，所以没抓到。
    script = [frame("")] + [frame("\u4f60\u597d\u54e6")] * 5
    be = ScriptBackend(script)
    pl = FakePlayer()
    d = Dialogue(backend=be, memory=None, player=pl,
                 config=DialogueConfig(persona="tuan"))
    ok = True
    err = ""
    try:
        d.start()
    except AttributeError as exc:
        ok = False
        err = str(exc)
    check("\u9884\u70ed\u5e27\u6ca1\u5b57\u4e5f\u80fd\u5f00\u8bdd\uff08\u4e0d\u5d29\uff09", ok, err)
    check("\u6ca1\u5b57\u7684\u90a3\u4e00\u5e27\u8ba1\u4e0a\u4e86\u95f4\u9694",
          d._turn_text_gap == 1, d._turn_text_gap)


def test_all_attrs_initialized():
    print("")
    print("== \u7c7b\u91cc\u8bfb\u5230\u7684 self.* \u90fd\u8981\u5728 __init__ \u91cc\u6709\u521d\u503c ==")
    import ast
    from pathlib import Path as _Path

    src = _Path(__file__).resolve().parent.parent / "pet" / "dialogue.py"
    tree = ast.parse(src.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef) or node.name != "Dialogue":
            continue
        funcs = {f.name: f for f in node.body if isinstance(f, ast.FunctionDef)}
        names = set(funcs)

        def store(fname):
            out = set()
            for n in ast.walk(funcs.get(fname) or ast.parse("").body):
                if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) \
                   and n.value.id == "self" and isinstance(n.ctx, ast.Store):
                    out.add(n.attr)
            return out

        init = store("__init__")
        loads = set()
        for n in ast.walk(node):
            if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) \
               and n.value.id == "self" and isinstance(n.ctx, ast.Load):
                loads.add(n.attr)
        missing = sorted(a for a in loads if a not in init and a not in names)
        check("\u6ca1\u6709\u6f0f\u521d\u59cb\u5316\u7684\u5c5e\u6027", not missing, missing)


def main() -> int:
    print("Haru v2.5 嗓叫闭环守卫自检")
    print("=" * 44)
    test_degenerate_cut()
    test_long_hole_cut()
    test_lead_in_silence_not_cut()
    test_normal_pause_not_cut()
    test_mic_cooldown()
    test_normal_turn_not_cut()
    test_parrot_resets()
    test_warmup_frame_without_text()
    test_all_attrs_initialized()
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
