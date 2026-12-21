"""回归：抖动缓冲必须真的建得起来（说话不再断断续续）。

背景（2026-12-21 老大报「她的声音断断续续、抖动感强」）
--------------------------------------------------
查下来是两个原因叠在一起：

1. **主循环被麦克风帧率锁死**。麦克风每 133.3ms 送一帧（正好一帧音频的
   长度），老主循环每轮都阻塞等它，再跑一次推理（实测 62~94ms）。于是产帧
   周期 ≈ 133.3ms，和播放器的消耗周期**一模一样**：抖动缓冲（目标 6 帧）
   永远建不起来（实测深度只有 1~3），队列一空就是整帧 133ms 的数字静音插在
   话中间 —— 这就是「断断续续」。
2. **诊断失明**：播放器的欠载计数只在「有帧 -> 空」的跳变处加一，连续空转
   被吞掉（一口气断 85 次只记 1 次）；欠载静音又没进 _played，所以「断续」
   指标看不见它。

修法（main.py 主循环 + pet/dialogue.py step_model）
------------------------------------------------
她说话的时候**不等麦克风**：模型这一步只管产帧，麦克风来不来它都走。
推理 62~94ms < 一帧 133ms，产帧就能跑在实时前面，缓冲攒到 6 帧（0.8s），
推理偶尔慢一下也不会断流。

这个测试用**虚拟时钟**把主循环的节奏跑一遍（不碰模型、不碰 GPU、不碰声卡）：
  - 麦克风每 133.3ms 送一帧
  - 模型每次推理 62~109ms（实测区间）
  - 播放器每 133.3ms 消费一帧，队列空就是欠载
再故意在第 20 帧塞一次 0.5 秒的推理停顿（GPU 被别的进程占住时就是
这样），看缓冲吃不吃得下这口停顿。

    python scripts\\test_jitter_buffer.py
"""

from __future__ import annotations

import random
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pet.dialogue as _dlg
_dlg.ROOT = Path(tempfile.gettempdir()) / "haru_test_dumps"

import numpy as np

FAILURES = []


def check(name, cond, detail=""):
    if cond:
        print("  [OK]   " + name)
    else:
        print("  [FAIL] " + name + " " + str(detail))
        FAILURES.append(name)


FRAME_SEC = 3200 / 24000.0
INFER_MIN, INFER_MAX = 0.062, 0.109
MIC_JITTER = 0.010
STALL_AT = 20
STALL_SEC = 0.5


class FakeClock:
    """虚拟时钟：让 dialogue 的 time.monotonic / time.sleep 走假时间。"""

    def __init__(self, t=10000.0):
        self.t = t

    def monotonic(self):
        return self.t

    def time(self):
        return self.t

    def sleep(self, s):
        self.t += max(0.0, float(s))


class QueuePlayer:
    """模拟 AudioPlayer：队列 + 按 133.3ms 一帧消费，队列空就是欠载。"""

    enabled = True
    muted = False

    def __init__(self, clock):
        self.clock = clock
        self.q = []
        self.underruns = 0
        self.played_tag = None
        self.played_out_rms = 0.0
        self.pushed = 0
        self._next_due = clock.t
        self._playing = False     # 起播前的预热不算欠载（和真播放器一样）

    def push(self, pcm, tag=None):
        # 入队时刻要记下来：播放器只在**帧已经就位**的那一拍才拿它，
        # 否则就是欠载（队列空了只能填数字静音）。
        self.q.append((self.clock.t, pcm, tag))
        self.pushed += 1
        self.played_tag = tag
        self.played_out_rms = 0.05

    def qsize(self):
        return len(self.q)

    def fade_in(self, seconds=0.3):
        pass

    def fade_out(self, seconds=0.4):
        pass

    def clear(self):
        self.q.clear()

    def recent_output(self, t0, t1):
        return None, None

    def depth_stats(self):
        return {"min": 0, "max": 0, "avg": 0.0, "samples": 0,
                "underruns": self.underruns, "drops": 0, "underrun_events": 0}

    def consume(self):
        """按真实音频时钟推进播放器的消费。

        每一拍只取**那一拍之前就已经入队**的帧；来不及就是欠载
        （老代码这时往声卡里填整整 133ms 的数字静音）。
        """
        while self.clock.t >= self._next_due:
            tick = self._next_due
            self._next_due += FRAME_SEC
            if self.q and self.q[0][0] <= tick:
                self.q.pop(0)
                self._playing = True
            elif self._playing:
                self.underruns += 1


class ScriptBackend:
    """每次 step 吐一帧有字有声的帧。"""

    name = "llama"
    silent_tokens = frozenset()

    def __init__(self):
        from pet.backend import Frame
        from pet.player import SpeechGate
        self.Frame = Frame
        self.gate = SpeechGate(frozenset(), tail_frames=0)
        self.steps = 0

    def open(self, system_prompt, reference=None, *, speak_first=True):
        pass

    def start(self):
        return self.Frame(audio=None, text="", done=True, token=None)

    def step(self, user_audio):
        self.steps += 1
        audio = np.full(3200, 0.05, dtype=np.float32)
        return self.Frame(audio=audio, text="老大", done=False, token=1)

    def close(self):
        pass


def simulate(decoupled: bool, stall: float = 0.0, duration: float = 8.0,
             seed: int = 7):
    """跑一遍主循环的节奏，返回 (欠载次数, 队列最大深度, 产帧数)。"""
    import pet.dialogue as dlg
    from pet.dialogue import Dialogue, DialogueConfig

    rnd = random.Random(seed)
    clock = FakeClock()
    player = QueuePlayer(clock)
    backend = ScriptBackend()
    cfg = DialogueConfig(target_queue=6, barge_in=False, echo_guard=0.0,
                         require_audible=False)
    dialogue = Dialogue(backend, None, player=player, config=cfg)
    dialogue._session_ready = True
    dialogue._forced = True

    sil = np.zeros(3200, dtype=np.float32)
    old_time = dlg.time
    dlg.time = clock
    max_depth = 0
    try:
        mic_next = clock.t
        end = clock.t + duration
        while clock.t < end:
            have_mic = clock.t >= mic_next
            if have_mic:
                mic_next += FRAME_SEC + rnd.uniform(-MIC_JITTER, MIC_JITTER)
                dialogue.feed_mic(sil, False, 0.0, clock.t)
                pcm = sil
            else:
                pcm = None
            if not decoupled:
                # 老节奏：产帧之前必须先阻塞等到麦克风（这就是锁死的地方）
                if not have_mic:
                    clock.t = mic_next
                    mic_next += FRAME_SEC + rnd.uniform(-MIC_JITTER, MIC_JITTER)
                    dialogue.feed_mic(sil, False, 0.0, clock.t)
                    pcm = sil
            infer = rnd.uniform(INFER_MIN, INFER_MAX)
            if stall and backend.steps == STALL_AT:
                infer = stall            # GPU 被占住：推理卡住半秒
            clock.t += infer
            dialogue.step_model(pcm)     # 产帧并入队
            player.consume()
            max_depth = max(max_depth, player.qsize())
    finally:
        dlg.time = old_time
    return player.underruns, max_depth, backend.steps


def main() -> int:
    print("== 老节奏（产帧被麦克风锁死） ==")
    old_under, old_depth, old_steps = simulate(decoupled=False)
    print("   无停顿：欠载 %d 次 | 队列最大深度 %d | 产帧 %d"
          % (old_under, old_depth, old_steps))
    old_under_s, old_depth_s, _ = simulate(decoupled=False, stall=STALL_SEC)
    print("   0.5s 停顿：欠载 %d 次 | 队列最大深度 %d"
          % (old_under_s, old_depth_s))
    print("== 新节奏（产帧不等麦克风） ==")
    new_under, new_depth, new_steps = simulate(decoupled=True)
    print("   无停顿：欠载 %d 次 | 队列最大深度 %d | 产帧 %d"
          % (new_under, new_depth, new_steps))
    new_under_s, new_depth_s, _ = simulate(decoupled=True, stall=STALL_SEC)
    print("   0.5s 停顿：欠载 %d 次 | 队列最大深度 %d"
          % (new_under_s, new_depth_s))
    print()

    check("老节奏：缓冲建不到目标深度（复现老毛病）", old_depth < 6,
          "最大深度 %d" % old_depth)
    check("老节奏：一次 0.5 秒停顿就把话切断", old_under_s > 0,
          "欠载 %d 次" % old_under_s)
    check("新节奏：缓冲能攒到目标深度 6", new_depth >= 6,
          "最大深度 %d" % new_depth)
    check("新节奏：同样一次停顿不再断流", new_under_s == 0,
          "欠载 %d 次" % new_under_s)
    check("新节奏：比老节奏多攒了 4 帧以上的余量",
          new_depth - old_depth >= 4,
          "新 %d vs 老 %d" % (new_depth, old_depth))

    print()
    if FAILURES:
        print("失败 %d 项：" % len(FAILURES))
        for f in FAILURES:
            print("  - " + f)
        return 1
    print("全部通过：抖动缓冲建得起来了，推理卡顿不会再切断说话。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
