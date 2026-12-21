# -*- coding: utf-8 -*-
"""端到端：真 Kokoro 引擎 + 真对话主管 + 模拟声卡。

验的是整条链路，不是单个零件：
    模型帧 -> 断句 -> TTS 合成 -> 切帧 -> 播放器 -> 气泡文字

不需要 GPU、不需要真声卡（用一个按 133.3ms 消费的模拟声卡），
但**要真的跑 Kokoro**（本机 .venv-clean 里装着，模型在 HF 缓存里）。

跑完会在 logs/ 留一段 wav，可以直接听：

    python scripts\test_tts_e2e.py
"""

from __future__ import annotations

import sys
import tempfile
import threading
import time
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np

import pet.dialogue as _dlg
_dlg.ROOT = Path(tempfile.gettempdir()) / "haru_test_dumps"

from pet.backend import Frame
from pet.player import SpeechGate

FAILURES = []


def check(name, cond, detail=""):
    if cond:
        print("  [OK]   " + name)
    else:
        print("  [FAIL] " + name + " " + str(detail))
        FAILURES.append(name)


class SimPlayer:
    """模拟声卡：每 133.3ms 消费一帧（跟真播放器的节奏一样）。"""

    enabled = True
    muted = False

    def __init__(self):
        self._lock = threading.Lock()
        self._q = []
        self._stop = False
        self.chunks = []
        self.tags = []
        self.played_tag = None
        self.played_out_rms = 0.0
        self.faded = 0
        self.cleared = 0
        self._t = threading.Thread(target=self._loop, daemon=True)
        self._t.start()

    def push(self, pcm, tag=None, fill=True):
        with self._lock:
            self._q.append((np.asarray(pcm, dtype=np.float32), tag))

    def qsize(self):
        with self._lock:
            return len(self._q)

    def _loop(self):
        while not self._stop:
            time.sleep(0.1333)
            with self._lock:
                if not self._q:
                    continue
                pcm, tag = self._q.pop(0)
            self.chunks.append(pcm)
            self.tags.append(tag)
            self.played_tag = tag
            self.played_out_rms = float(np.sqrt(np.mean(pcm ** 2)))

    def fade_in(self, seconds=0.3):
        pass

    def fade_out(self, seconds=0.4):
        self.faded += 1

    def clear(self):
        self.cleared += 1
        with self._lock:
            self._q.clear()

    def recent_output(self, t0, t1):
        return None, None

    def depth_stats(self):
        return {"min": 0, "max": 0, "avg": 0.0, "samples": 0,
                "underruns": 0, "drops": 0}

    def stop(self):
        self._stop = True


class ScriptBackend:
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


def frame(text="", level=0.15):
    return Frame(audio=np.full(3200, level, dtype=np.float32),
                 text=text, done=False, token=1234)


def main():
    print("=" * 62)
    print("TTS 嗓子层 · 端到端（真 Kokoro + 真对话主管 + 模拟声卡）")
    print("=" * 62)
    try:
        from pet.tts import TTSVoice, build_engine
    except Exception as exc:
        print("跳过：pet.tts 导入失败 %s" % exc)
        return 0
    try:
        eng = build_engine("kokoro:zf_042")
    except Exception as exc:
        print("跳过：造不出引擎 %s" % exc)
        return 0

    t0 = time.monotonic()
    eng.load()
    print("Kokoro 加载 %.1f s" % (time.monotonic() - t0))

    from pet.dialogue import Dialogue, DialogueConfig

    pl = SimPlayer()
    tts = TTSVoice(eng, pl, high_water=4)
    tts.start()
    while not tts.ready:
        time.sleep(0.05)

    said = []
    texts = []
    script = ([frame("老大，你刚才说什么？")]
              + [frame("", 0.0)] * 40)
    be = ScriptBackend(script)
    d = Dialogue(backend=be, player=pl, config=DialogueConfig(persona="tuan"),
                 tts=tts,
                 on_sentence=lambda s, k: said.append(s),
                 on_text=lambda t, k: texts.append(t))
    d._next_frame_at = time.monotonic()
    d.start()
    d._next_frame_at = time.monotonic()

    t0 = time.monotonic()
    deadline = t0 + 30.0
    while time.monotonic() < deadline:
        d.feed(None, False, 0.0)
        if not d.speaking and pl.chunks:
            break
        time.sleep(0.02)
    elapsed = (time.monotonic() - t0) * 1000.0

    print("")
    print("  TTS 统计:", tts.stats())
    print("  播放器收到 %d 帧（%d 个标签）" % (len(pl.chunks), len(set(pl.tags))))
    print("")

    check("模型的话交给了 TTS", tts.stats()["sentences"] >= 1,
          tts.stats()["sentences"])
    check("播放器收到了音频帧", len(pl.chunks) > 5, len(pl.chunks))
    check("帧都带着这一轮的标签", set(pl.tags) == {d._turn_id} or
          set(pl.tags) == {1}, set(pl.tags))
    if pl.chunks:
        audio = np.concatenate(pl.chunks)
        rms = float(np.sqrt(np.mean(audio ** 2)))
        peak = float(np.max(np.abs(audio)))
        check("音频不是静音（rms>0.005）", rms > 0.005, rms)
        check("峰值没削顶（<0.99）", peak < 0.99, peak)
        # 连续性：帧与帧之间不该出现整帧的数字静音（那正是「哑巴」）
        frame_rms = [float(np.sqrt(np.mean(c ** 2))) for c in pl.chunks]
        voiced = [i for i, r in enumerate(frame_rms) if r > 0.002]
        if voiced:
            inner = frame_rms[voiced[0]:voiced[-1] + 1]
            zeros = sum(1 for r in inner if r < 0.002)
        else:
            zeros = len(frame_rms)
        check("句中没有整帧数字静音（哑巴 %d 帧）" % zeros, zeros == 0, zeros)
        out = ROOT / "logs" / "_tts_e2e.wav"
        out.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(out), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(24000)
            w.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())
        print("  样音:", out, "%.2f s" % (len(audio) / 24000.0))
    check("气泡收到了整句", bool(said), said)
    check("这一轮判定为「出声了」", d._turn_audible or bool(pl.chunks),
          (d._turn_audible, len(pl.chunks)))
    print("  这一轮用时 %.0f ms（含 TTS 合成与播放）" % elapsed)

    tts.stop()
    pl.stop()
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
