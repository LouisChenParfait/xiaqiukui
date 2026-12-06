r"""参数化渲染版自检（不需要模型、不需要 GPU）。

    .venv-clean\Scripts\python.exe scripts\selftest_param.py

覆盖老大给的四条验收要点：

  1. 参数化渲染可独立运行，且可随时切回原图集 fallback 做对照
  2. 给定同一 PAD 输入与随机种子，渲染结果可复现
  3. 状态切换时视觉过渡有惯性/过冲，无跳帧
  4. 抽象造型下，眼睛/嘴/姿态等特征仍清晰可读

外加：agent 状态 -> PAD 目标值的映射、SSE 状态通道真的能把状态带进桌宠。
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "desktop"))

FAILURES = []


def check(name, cond, detail=""):
    if cond:
        print("  [OK]   " + name)
    else:
        print("  [FAIL] " + name + " " + str(detail))
        FAILURES.append(name)


def _rgba(img):
    return np.asarray(img.convert("RGBA"), dtype=np.float32) / 255.0


def _box(a, x0, x1, y0, y1):
    return a[y0:y1, x0:x1]


class _State:
    """假状态：自检不连后端，也不去动真鼠标。"""
    talking = False
    level_s = 0.0
    gaze = (0.0, 0.0)
    pet_until = 0.0
    typing_until = 0.0
    bubble_text = ""
    bubble_until = 0.0
    agent_state = ""

    def __init__(self, agent_state=""):
        self.agent_state = agent_state


# ---------------------------------------------------------------- 1 可复现
def test_reproducible():
    print("")
    print("== 可复现（同 PAD + 同种子 = 同画面） ==")
    from param.pad import PAD
    from param.renderer import ParamRenderer

    r = ParamRenderer(seed=42)
    pad = PAD(0.30, 0.20, 0.10)
    a = r.render_static(pad, elapsed=1.7, seed=42)
    b = r.render_static(pad, elapsed=1.7, seed=42)
    check("同一 PAD + 同一种子 -> 像素完全一致", a.tobytes() == b.tobytes())

    c = r.render_static(pad, elapsed=1.7, seed=7)
    diff = float(np.abs(_rgba(a) - _rgba(c)).mean())
    check("换种子 -> 画面确实变了（种子不是摆设）", diff > 0.0002, "diff=%.6f" % diff)

    d = r.render_static(PAD(0.36, 0.20, 0.10), elapsed=1.7, seed=42)
    diff2 = float(np.abs(_rgba(a) - _rgba(d)).mean())
    check("PAD 动一点 -> 画面平滑跟着动（连续插值）", diff2 > 0.0002, "diff=%.6f" % diff2)
    check("PAD 动一点不会跳一大截（不是离散标签）", diff2 < 0.05, "diff=%.6f" % diff2)


# ---------------------------------------------------------------- 2 惯性/过冲
def test_spring():
    print("")
    print("== 状态切换的惯性 / 过冲 ==")
    from param.pad import STATE_PAD
    from param.renderer import ParamRenderer

    r = ParamRenderer(seed=42)
    st = _State()
    target = STATE_PAD["review"].pleasure
    vals = []
    for i in range(140):
        st.agent_state = "idle" if i < 20 else "review"
        r.render(1000.0 + i / 25.0, st)
        vals.append(r.sp_pleasure.value)
    peak = max(vals)
    check("情绪目标突变时会过冲（活物感）", peak > target + 0.02,
          "peak=%.4f target=%.4f" % (peak, target))
    check("最后收敛到目标值", abs(vals[-1] - target) < 0.06,
          "last=%.4f target=%.4f" % (vals[-1], target))
    check("不是一步跳到位（前 3 帧还远未到目标）",
          abs(vals[21] - target) > 0.05, "v21=%.4f" % vals[21])


# ---------------------------------------------------------------- 3 无跳帧
def _frame_deltas(pick, n=90):
    """逐帧渲染，返回每帧与上一帧的像素差。"""
    from param.renderer import ParamRenderer
    r = ParamRenderer(seed=42)
    st = _State()
    prev = None
    out = []
    for i in range(n):
        st.agent_state = pick(i)
        a = _rgba(r.render(2000.0 + i / 25.0, st))
        if prev is not None:
            out.append(float(np.abs(a - prev).mean()))
        prev = a
    return out


def test_no_jump():
    print("")
    print("== 状态切换无跳帧 ==")
    from param.pad import pad_for_state
    from param.renderer import ParamRenderer

    base = _frame_deltas(lambda i: "idle")
    trans = _frame_deltas(lambda i: "idle" if i < 30 else "review")
    max_base = max(base)
    max_trans = max(trans)

    r2 = ParamRenderer(seed=42)
    a_idle = _rgba(r2.render_static(pad_for_state("idle"), elapsed=1.7, seed=42))
    a_rev = _rgba(r2.render_static(pad_for_state("review"), elapsed=1.7, seed=42))
    hard = float(np.abs(a_idle - a_rev).mean())

    check("过渡期间画面在动（不是定格）", max_trans > 0.0005,
          "max=%.6f" % max_trans)
    check("没有哪一帧就把整个状态变化干完（单帧变化 < 状态总差异）",
          max_trans < hard * 0.8,
          "max=%.5f hard=%.5f" % (max_trans, hard))
    big = sum(1 for d in trans if d > hard * 0.12)
    check("变化摊在好几帧上（不是一帧到位）", big >= 4,
          "big_frames=%d hard=%.5f" % (big, hard))
    check("过渡的单帧变化只是待机动画的同量级（没有瞬移）",
          max_trans < max_base * 8.0 + 0.001,
          "max=%.6f idle_base=%.6f" % (max_trans, max_base))


# ---------------------------------------------------------------- 4 可读性
def test_readable():
    print("")
    print("== 五官可读性 ==")
    from param.character import Rig
    from param.pad import pad_for_state
    from param.renderer import ParamRenderer

    r = ParamRenderer(seed=42)
    states = ["idle", "waiting", "running", "review", "failed"]
    imgs = {s: _rgba(r.render_static(pad_for_state(s), elapsed=1.7, seed=42))
            for s in states}

    # 眼睛区（两只眼都在里面）
    stats = {}
    for s, a in imgs.items():
        eye = _box(a, 132, 208, 122, 168)
        alpha = eye[..., 3]
        lum = eye[..., :3].mean(axis=2)
        blue = eye[..., 2]
        drawn = alpha > 0.4
        dark = int((drawn & (lum < 0.45)).sum())
        white = int((drawn & (blue > 0.93) & (eye[..., 0] > 0.93)).sum())
        stats[s] = (dark, white)
        check("%s: 眼区有深色像素（瞳孔/眼线看得见）" % s, dark > 15, stats[s])

    check("running 眼白最多（睁大眼）",
          stats["running"][1] == max(v[1] for v in stats.values()), stats)
    check("review 眯成月牙（眼白几乎消失）",
          stats["review"][1] < stats["running"][1] * 0.35, stats)

    # 嘴：弧线方向要分得出来（中间比两角低 = 笑；中间比两角高 = 撇嘴）
    for s in states:
        rig = Rig(pad_for_state(s))
        a = imgs[s]
        my = 182
        hw = rig.mouth_w * 0.5
        y0, y1 = my - 12, my + 16

        def dark_ys(x0, x1):
            reg = _box(a, x0, x1, y0, y1)
            m = (reg[..., 3] > 0.4) & (reg[..., :3].mean(axis=2) < 0.45)
            if not m.any():
                return None
            ys, xs = np.nonzero(m)
            return float(ys.mean()) + y0

        mid = dark_ys(int(170 - 4), int(170 + 5))
        cor = dark_ys(int(170 - hw - 3), int(170 - hw + 3))
        cor2 = dark_ys(int(170 + hw - 3), int(170 + hw + 3))
        if mid is None or cor is None or cor2 is None:
            check("%s: 嘴区有可辨认的线条" % s, False, (mid, cor, cor2))
            continue
        corner = (cor + cor2) * 0.5
        d = mid - corner
        if s == "review":
            check("review 嘴角上扬（中间比两角低）", d > 0.8, "d=%.2f" % d)
        elif s == "failed":
            check("failed 嘴角下垂（中间比两角高）", d < -0.8, "d=%.2f" % d)
        else:
            check("%s: 嘴有线可读" % s, True, "d=%.2f" % d)

    # 姿态：五个状态两两不能长得一样
    worst = 1e9
    worst_pair = ""
    for i, s1 in enumerate(states):
        for s2 in states[i + 1:]:
            d = float(np.abs(imgs[s1] - imgs[s2]).mean())
            if d < worst:
                worst, worst_pair = d, s1 + "/" + s2
    check("五个状态两两可区分（最接近的一对也有明显差别）",
          worst > 0.0035, "worst=%s diff=%.5f" % (worst_pair, worst))


# ---------------------------------------------------------------- 5 连续视线
def test_gaze():
    print("")
    print("== 连续眼球朝向（替代 16 向图集） ==")
    from param.renderer import ParamRenderer

    r = ParamRenderer(seed=42)
    st = _State()

    def pupil(gaze):
        st.gaze = gaze
        # 时间要往前走，弹簧才走得动（视线本身也是弹簧驱动的）
        for i in range(60):
            r.render(500.0 + i / 25.0, st)
        # 眨眼那几帧眼睛是闭的，取瞳孔最清楚的一帧来量
        best = None
        for k in range(8):
            eye = _box(_rgba(r.render(502.4 + k / 25.0, st)), 133, 163, 124, 166)
            m = (eye[..., 3] > 0.4) & (eye[..., :3].mean(axis=2) < 0.45)
            n = int(m.sum())
            if n < 8:
                continue
            ys, xs = np.nonzero(m)
            cand = (float(xs.mean()), float(ys.mean()), n)
            if best is None or cand[2] > best[2]:
                best = cand
        return best[:2] if best else None

    right = pupil((4.0, 0.0))
    left = pupil((-4.0, 0.0))
    up = pupil((0.0, -4.0))
    down = pupil((0.0, 4.0))
    check("视线有方向（能算出瞳孔位置）",
          right and left and up and down, (right, left, up, down))
    if right and left and up and down:
        check("看右和看左，瞳孔位置不同", right[0] - left[0] > 2.0,
              "right=%s left=%s" % (right, left))
        check("看上和看下，瞳孔高度不同", abs(up[1] - down[1]) > 1.0,
              "up=%s down=%s" % (up, down))
        check("斜着看也能算（任意角度连续值）",
              abs(pupil((2.8, 2.8))[0] - right[0]) > 0.5, "diag")


# ---------------------------------------------------------------- 6 状态映射
def test_mapping():
    print("")
    print("== 状态 -> PAD 映射 ==")
    from param.pad import (STATE_PAD, canonical_state, pad_for_state)

    check("agent working -> running", canonical_state("working") == "running")
    check("agent thinking -> running", canonical_state("thinking") == "running")
    check("agent done -> review", canonical_state("done") == "review")
    check("agent error -> failed", canonical_state("error") == "failed")
    check("agent waiting -> waiting", canonical_state("waiting") == "waiting")
    check("未知状态回落到 idle",
          pad_for_state("???").as_tuple() == pad_for_state("idle").as_tuple())
    pads = [STATE_PAD[k] for k in ("idle", "waiting", "running", "review", "failed")]
    check("五个状态的 PAD 互不相同",
          len(set(p.as_tuple() for p in pads)) == 5,
          [p.as_tuple() for p in pads])


# ---------------------------------------------------------------- 6 窗口接入
def test_window():
    print("")
    print("== 桌宠窗口接入 ==")
    import pet_window as pw

    st = pw.State()
    pw.on_event({"text": "老大我在", "state": "working"}, st)
    check("SSE 事件把 agent 状态带进桌宠", st.agent_state == "working", st.agent_state)
    pw.on_event({"text": "普通聊天"}, st)
    check("普通聊天消息不会把状态清掉", st.agent_state == "working", st.agent_state)

    pr = pw.ParamPetRenderer()
    img = pr.render(time.time(), st)
    check("参数化渲染器能出图", img.size == (pw.STAGE_W, pw.STAGE_H), img.size)
    check("参数化渲染器忽略换形象请求（它不依赖精灵表）",
          pr.set_sprite("whatever") is False)

    # agent 状态 -> 表情，端到端真的接上了
    import numpy as np
    shots = {}
    for ag in ("idle", "working", "done", "error"):
        st.agent_state = ag
        st.agent_state_at = time.time()
        pr.impl.set_state(ag)
        for _ in range(40):        # 让弹簧走到位
            pr.render(time.time(), st)
        shots[ag] = _rgba(pr.render(time.time(), st))
    for a in ("working", "done", "error"):
        d = float(np.abs(shots[a] - shots["idle"]).mean())
        check("agent 状态 %s 会换成不同的表情" % a, d > 0.003, "diff=%.5f" % d)

    r = pw.Renderer()
    img2 = r.render(time.time(), st)
    check("原图集 fallback 仍然能出图（随时切回去对照）",
          img2.size == (pw.STAGE_W, pw.STAGE_H), img2.size)


def main() -> int:
    test_reproducible()
    test_spring()
    test_no_jump()
    test_readable()
    test_gaze()
    test_mapping()
    test_window()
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
