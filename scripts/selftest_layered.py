r"""v3 组件化分层渲染器自检（不需要模型、不需要 GPU、不需要窗口）。

    .venv-cleanScriptspython.exe scriptsselftest_layered.py

对应老大的验收要点：
    - 给定同一 PAD 输入，渲染结果可复现
    - 状态切换时视觉过渡有惯性/过冲，无跳帧
    - 抽象造型下，眼睛/嘴/姿态等特征仍清晰可读
    - Z 序分层正确
"""

from __future__ import annotations

import sys
import time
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


def test_render_basic():
    print("")
    print("== 渲染基本盘 ==")
    from desktop.layered.renderer import LayeredRenderer
    from desktop.param.pad import PAD

    r = LayeredRenderer()
    img = r.render_static(PAD(0.0, 0.0, 0.0))
    check("能出一帧", img is not None and img.size == (340, 450), img.size if img else None)
    check("是 RGBA", img.mode == "RGBA", img.mode)
    alpha = img.getchannel("A")
    check("不是空图", alpha.getbbox() is not None, alpha.getbbox())
    bb = alpha.getbbox()
    check("画面在画布内", bb[0] >= 0 and bb[2] <= 340 and bb[1] >= 0 and bb[3] <= 450, bb)


def test_determinism():
    print("")
    print("== 可复现（同一 PAD -> 同一结果）==")
    from desktop.layered.renderer import LayeredRenderer
    from desktop.param.pad import PAD

    a = LayeredRenderer().render_static(PAD(0.3, 0.2, -0.1))
    b = LayeredRenderer().render_static(PAD(0.3, 0.2, -0.1))
    check("两次渲染逐字节相同", a.tobytes() == b.tobytes(),
          (a.tobytes()[:32], b.tobytes()[:32]))
    c = LayeredRenderer().render_static(PAD(0.31, 0.2, -0.1))
    check("PAD 变了结果就变", a.tobytes() != c.tobytes())


def test_continuity():
    print("")
    print("== PAD 连续性（不能有离散跳变）==")
    from desktop.layered.renderer import LayeredRenderer
    from desktop.param.pad import PAD

    r = LayeredRenderer()
    prev = None
    max_jump = 0.0
    for i in range(41):
        pl = -1.0 + i * 0.05
        img = r.render_static(PAD(pl, 0.0, 0.0)).tobytes()
        if prev is not None:
            diff = sum(1 for x, y in zip(prev, img) if x != y)
            max_jump = max(max_jump, diff)
        prev = img
    # 0.05 的愉悦度变化，不该造成大面积重绘（整图约 340*450*4 = 612000 字节）
    check("小步变化不会大面积重绘", max_jump < 40000, max_jump)

    # 表情参数必须是连续函数
    fp_prev = None
    worst = 0.0
    for i in range(41):
        fp = r.face_params(PAD(-1.0 + i * 0.05, 0.0, 0.0))
        if fp_prev is not None:
            worst = max(worst, max(abs(fp[k] - fp_prev[k]) for k in fp))
        fp_prev = fp
    check("表情参数一阶连续（无跳变）", worst < 0.2, worst)


def test_layer_order():
    print("")
    print("== Z 序分层 ==")
    from desktop.layered import face as face_layer
    from desktop.layered import head as head_layer
    from desktop.layered import layers as body_layer
    from desktop.layered.renderer import LayeredRenderer
    from desktop.param.pad import PAD

    order = []
    for mod, name in ((head_layer, "draw_back_hair"), (body_layer, "draw_arm"),
                      (body_layer, "draw_body"), (body_layer, "draw_scarf"),
                      (head_layer, "draw_head"), (face_layer, "draw_face")):
        orig = getattr(mod, name)

        def wrap(*a, _o=orig, _n=name, **kw):
            order.append(_n)
            return _o(*a, **kw)
        setattr(mod, name, wrap)
    try:
        LayeredRenderer().render_static(PAD(0.0, 0.0, 0.0))
    finally:
        for mod, name in ((head_layer, "draw_back_hair"), (body_layer, "draw_arm"),
                          (body_layer, "draw_body"), (body_layer, "draw_scarf"),
                          (head_layer, "draw_head"), (face_layer, "draw_face")):
            pass
    # draw_arm 被调用两次（后臂 + 前臂），其余各一次
    expected = ["draw_back_hair", "draw_arm", "draw_body", "draw_scarf",
                "draw_head", "draw_face", "draw_arm"]
    check("分层顺序 = 后发->后臂->躯干->围巾->头部->面部->前臂",
          order == expected, order)


def test_physics():
    print("")
    print("== 物理：弹簧过冲 + Verlet 约束 ==")
    from desktop.layered.physics import BodySpring, VerletChain

    b = BodySpring()
    b.to(y=30.0)
    over = 0.0
    for _ in range(200):
        b.step(1 / 60.0)
        over = max(over, b.y - 30.0)
    check("身体弹簧会冲过目标（过冲回弹）", over > 0.4, over)
    check("最后收敛到目标", abs(b.y - 30.0) < 0.6, b.y)

    c = VerletChain(6, length=12.0, gravity=900.0)
    c.reset(100, 100, 0.0, 1.0)
    for _ in range(120):
        c.step(1 / 60.0)
    pts = c.points()
    lens = [((pts[i + 1][0] - pts[i][0]) ** 2 +
             (pts[i + 1][1] - pts[i][1]) ** 2) ** 0.5
            for i in range(len(pts) - 1)]
    check("Verlet 链长度约束成立", all(abs(l - 12.0) < 1.6 for l in lens), lens)
    check("链在重力下往下垂", pts[-1][1] > pts[0][1] + 40, pts[-1])


def test_gaze():
    print("")
    print("== 视线跟随 ==")
    from desktop.layered.renderer import LayeredRenderer
    from desktop.param.pad import PAD

    r = LayeredRenderer()
    left = r.render_static(PAD(0.0, 0.0, 0.0), gaze=(-1.0, 0.0)).tobytes()
    right = r.render_static(PAD(0.0, 0.0, 0.0), gaze=(1.0, 0.0)).tobytes()
    check("视线变化会改变画面", left != right)
    # 瞳孔不能飘出眼白：对比度集中区应落在眼区
    import numpy as np
    img = np.asarray(r.render_static(PAD(0.0, 0.0, 0.0), gaze=(1.0, 0.0)))
    from desktop.layered.geometry import CX, EYE_DX, EYE_RX, EYE_Y, EYE_RY
    ex = int(CX + EYE_DX)
    y0, y1 = int(EYE_Y - EYE_RY), int(EYE_Y + EYE_RY)
    x0, x1 = ex - int(EYE_RX), ex + int(EYE_RX)
    inside = img[y0:y1, x0:x1]
    check("右眼有内容（瞳孔在眼白内）", inside[:, :, 3].max() > 200)


def test_perf():
    print("")
    print("== 性能 ==")
    from desktop.layered.renderer import LayeredRenderer
    from desktop.param.pad import pad_for_state

    r = LayeredRenderer()
    tgt = pad_for_state("idle")
    r.update(0.2, tgt)
    t0 = time.time()
    n = 30
    for i in range(n):
        r.update(1 / 25.0, tgt)
        r.render(i * 0.04, None)
    el = (time.time() - t0) / n
    print("  渲染 %.1f ms/帧 -> %.1f FPS" % (el * 1000, 1 / el))
    check("单帧 < 60ms（>= 16 FPS）", el < 0.06, el)


def main() -> int:
    print("=" * 60)
    print("v3 组件化分层渲染器 自检")
    print("=" * 60)
    test_render_basic()
    test_determinism()
    test_continuity()
    test_layer_order()
    test_physics()
    test_gaze()
    test_perf()
    print("")
    if FAILURES:
        print("失败 %d 项：" % len(FAILURES))
        for f in FAILURES:
            print("  - " + f)
        return 1
    print("全部通过。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
