"""回归：句中空洞要填上（说话不再一顿一顿），气泡要显示整轮原话。

背景（2026-12-21 老大报「声音又抖动了」+「气泡里的文字又被固定了」）
-------------------------------------------------------------------------
量了 196 轮逐帧落盘才发现两件事：

1. **「抖动感」是句中空洞**。模型（Haru-4B 的音频头）经常吐 2~3 帧
   几乎没声音的帧，而且**正好卡在词与词之间**：196 轮里空洞占活跃
   时间的 26%，共 273 处。包络一顿一顿地砸到零 —— 录音里量到的
   2.7Hz 振幅调制就是它。
   （顺带排除了「音频头采样步数不够」这条假设：1 步空洞率 25.8%，
   2 步 32.1%，4 步 44.9% —— 一步反而最好，所以这条路不通。）

2. **气泡被固定是显示层的 bug**。UtteranceAssembler.current 以前返回的
   是 _buf，而 _buf 每次断句就被清空 —— 于是 current 只剩「最近一次
   断句之后的那一小段」。她一开口，气泡上只剩「老大，请转。」这种碎片，
   后面说什么都不再变，看着像冻住了。

修法：
  - 播放器把句中空洞**填**成上一帧的余音（逐帧衰减）。
    **帧数一个不少**：播放器的音频时钟和模型帧率是 1:1 绑的
    （一帧 133.3ms = 一次声卡回调），删帧会让音频总时长变短、
    推流跟不上消耗，队列直接见底 —— 反而更断续（真踩过：队列从 6
    掉到 1~3、欠载 40->937）。
  - current 改成「本轮原话全文」，另开 pending 给「照抄提示词」的判据用。

    python scripts\\test_gap_fill.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np

from pet.player import AudioPlayer
from pet.utterance import UtteranceAssembler

FAILURES = []


def check(name, cond, detail=""):
    if cond:
        print("  [OK]   " + name)
    else:
        print("  [FAIL] " + name + " " + str(detail))
        FAILURES.append(name)


def loud(level=0.2, n=3200):
    return np.full(n, level, dtype=np.float32)


def quiet(level=0.0005, n=3200):
    return np.full(n, level, dtype=np.float32)


def qsize(p):
    return p._q.qsize()


def drain(p):
    out = []
    while True:
        try:
            out.append(p._q.get_nowait())
        except Exception:
            return out


def levels(items):
    return [float(np.sqrt(np.mean(np.asarray(d, dtype=np.float32) ** 2)))
            for d, _ in items]


def test_gap_is_filled():
    print("== 句中空洞要填上，而且帧数一个不少 ==")
    p = AudioPlayer()
    p.enabled = True
    p.push(loud(), tag=1)          # 有声
    p.push(quiet(), tag=1)         # 空洞
    p.push(quiet(), tag=1)         # 空洞
    p.push(loud(), tag=1)          # 又有声
    check("4 帧进 4 帧（帧数不变！）", qsize(p) == 4, "进了 %d 帧" % qsize(p))
    check("记下填了 2 处", p._holes_fixed == 2, str(p._holes_fixed))
    items = drain(p)
    lv = levels(items)
    check("空洞帧不再接近数字静音（有余音了）",
          lv[1] > 0.05 and lv[2] > 0.005,
          "电平 %s" % [round(v, 4) for v in lv])
    check("余音逐帧衰减", lv[1] > lv[2], [round(v, 4) for v in lv[1:3]])
    check("有声的帧一点没动", abs(lv[0] - 0.2) < 1e-3 and abs(lv[3] - 0.2) < 1e-3,
          [round(v, 4) for v in lv])
    check("顺序没乱", lv[0] > 0.01 and lv[3] > 0.01, [round(v, 4) for v in lv])


def test_first_filled_frame_is_seamless():
    print("== 填进去的第一帧要和上一帧严丝合缝 ==")
    p = AudioPlayer()
    p.enabled = True
    a = np.linspace(-0.3, 0.3, 3200).astype(np.float32)
    p.push(a, tag=2)
    p.push(quiet(), tag=2)
    items = drain(p)
    check("空洞帧的第一份余音就是上一帧的波形（接缝处无咔哒）",
          np.allclose(items[1][0], a, atol=1e-6),
          "最大偏差 %s" % float(np.max(np.abs(items[1][0] - a))))


def test_long_pause_not_filled():
    print("== 真的长停顿不填（否则说完话还在嗡嗡） ==")
    p = AudioPlayer()
    p.enabled = True
    p.push(loud(), tag=3)
    for _ in range(6):
        p.push(quiet(), tag=3)
    items = drain(p)
    lv = levels(items)
    check("6 帧全在队列里", len(items) == 7, str(len(items)))
    check("只填了前 3 帧", p._hole_frames_filled == 3, str(p._hole_frames_filled))
    check("第 4 帧往后是真的静音了", lv[4] < 0.01,
          [round(v, 4) for v in lv])


def test_speech_content_intact():
    print("== 填洞不能动语音内容 ==")
    p = AudioPlayer()
    p.enabled = True
    p.push(loud(0.25), tag=5)
    p.push(quiet(), tag=5)
    p.push(loud(0.30), tag=5)
    items = drain(p)
    lv = levels(items)
    check("两段有声原样保留（电平不变）",
          abs(lv[0] - 0.25) < 1e-3 and abs(lv[2] - 0.30) < 1e-3,
          [round(v, 4) for v in lv])


def test_turn_reset():
    print("== 一轮结束要清掉余音上下文 ==")
    p = AudioPlayer()
    p.enabled = True
    p.push(loud(), tag=6)
    p.push(quiet(), tag=6)
    p.flush_gaps()
    drain(p)
    p2 = AudioPlayer()
    p2.enabled = True
    p2.push(quiet(), tag=7)      # 新一轮第一帧就是空洞
    items = drain(p2)
    lv = levels(items)
    check("新一轮的空洞不会被上一轮的声音填",
          lv[0] < 0.01, round(lv[0], 5))


def test_assembler_current_is_whole_turn():
    print("== 气泡要显示整轮原话 ==")
    asm = UtteranceAssembler(max_chars=140, max_sentences=6)
    asm.feed("老大")
    asm.feed("，")
    asm.feed("你刚才")
    asm.feed("说了什么？")
    check("断句之后 current 是整句",
          asm.current == "老大，你刚才说了什么？", repr(asm.current))
    asm.feed("你再说一遍。")
    check("第二句之后 current 是两句加起来",
          asm.current == "老大，你刚才说了什么？你再说一遍。", repr(asm.current))
    check("sentences 仍然按句收着",
          asm.turn.sentences == ["老大，你刚才说了什么？", "你再说一遍。"],
          str(asm.turn.sentences))

    asm2 = UtteranceAssembler(max_chars=140, max_sentences=6)
    asm2.feed("老大")
    check("pending 只留没断句的那一段", asm2.pending == "老大", repr(asm2.pending))
    asm2.feed("，你好")
    check("pending 跟着新字长", asm2.pending == "老大，你好", repr(asm2.pending))
    check("current 也就是这些字", asm2.current == "老大，你好", repr(asm2.current))


def test_assembler_limit():
    print("== 气泡文字有上限 ==")
    asm = UtteranceAssembler(max_chars=20, max_sentences=6)
    for i in range(12):
        asm.feed("话%d，" % i)
    check("current 不超过 max_chars", len(asm.current) <= 20, len(asm.current))


def test_bubble_text_only_grows():
    print("== 气泡文本一轮之内只能追加，不能被整段替换 ==")
    # v3.7 的 bug：max_sentences 溢出时把显示文本换成「最后 6 句拼起来」，
    # 于是气泡文本中途被替换 -> 前端判定「不是上一片的延续」-> 打字机重开。
    asm = UtteranceAssembler(max_chars=140, max_sentences=6)
    prev = ""
    replaced = 0
    for i in range(12):
        asm.feed("第%d句。" % i)
        cur = asm.current
        if prev and not cur.startswith(prev):
            replaced += 1
        prev = cur
    check("12 句之后 current 是整轮原话", asm.current == "".join(
        "第%d句。" % i for i in range(12)), repr(asm.current))
    check("一轮之内没有一次被整段替换", replaced == 0, "%d 次" % replaced)
    check("sentences 按上限收着（只留最后 6 句）",
          len(asm.turn.sentences) == 6, len(asm.turn.sentences))
    check("pending 仍然是「自上次断句以来那一小段」",
          asm.pending == "", repr(asm.pending))


def test_long_hole_is_counted():
    print("== 句中长空洞要被记数（填洞治不了，只能让老大看见） ==")
    p = AudioPlayer()
    p.enabled = True
    p.push(loud(), tag=8)          # 有声
    for _ in range(6):            # 句中哑掉 6 帧
        p.push(quiet(), tag=8)
    p.push(loud(), tag=8)          # 又出声
    st = p.depth_stats()
    check("记到 1 段空洞", st["hole_runs"] == 1, st["hole_runs"])
    check("记到 1 段句中长空洞（>3 帧）", st["long_holes"] == 1, st["long_holes"])
    check("长空洞一共 6 帧", st["long_hole_frames"] == 6, st["long_hole_frames"])
    check("还是只填了前 3 帧（多了就是嗡嗡）",
          st["hole_frames_filled"] == 3, st["hole_frames_filled"])


def test_lead_in_silence_is_not_long_hole():
    print("== 起头的留白不算长空洞 ==")
    p = AudioPlayer()
    p.enabled = True
    for _ in range(5):            # 一轮开头还没出声
        p.push(quiet(), tag=9)
    p.push(loud(), tag=9)
    st = p.depth_stats()
    check("起头留白不算句中长空洞", st["long_holes"] == 0, st["long_holes"])
    check("但空洞段数照记", st["hole_runs"] == 1, st["hole_runs"])


def main() -> int:
    test_gap_is_filled()
    test_first_filled_frame_is_seamless()
    test_long_pause_not_filled()
    test_speech_content_intact()
    test_turn_reset()
    test_assembler_current_is_whole_turn()
    test_assembler_limit()
    test_bubble_text_only_grows()
    test_long_hole_is_counted()
    test_lead_in_silence_is_not_long_hole()
    print()
    if FAILURES:
        print("失败 %d 项：" % len(FAILURES))
        for f in FAILURES:
            print("  - " + f)
        return 1
    print("全部通过：句中空洞被填上（不再一顿一顿），气泡显示整轮原话，"
          "句中长空洞被记数。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
