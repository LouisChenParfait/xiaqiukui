"""面部图层：眉 / 眼 / 鼻 / 嘴 / 腮红。

眼睛是重点，拆成四层分开画：

    眼白（上下眼睑围成的杏仁形）
    虹膜（跟着视线移动，并被裁在眼白形状里）
    瞳孔（虹膜中心）
    高光（一大一小两点）

为什么必须拆层：整张眼睛贴图做不出视线跟随。瞳孔坐标 = gaze（连续向量），
由 PAD 情绪 + 鼠标位置共同驱动，所以拆层是「视线跟随」的物理前提。

嘴巴 = 三次贝塞尔闭合曲线，控制点随情绪变：
    嘴角上扬 -> 两端控制点 y 变小（嘴角上翘）
    张开度   -> 上下控制点分开（变成一个洞，能看见舌头）
所有参数都是 PAD 的连续函数，没有离散分支。
"""

from __future__ import annotations

import math

from PIL import ImageChops

from .geometry import (BROW_Y, CX, EYE_DX, EYE_RX, EYE_RY, EYE_Y, MOUTH_Y,
                       NOSE_Y)
from .palette import KAPPA, Palette, Path2D, aggdraw, brush, mix, pen, shade


def draw_face(p, T, P, *, pad=None, gaze=(0.0, 0.0), blink: float = 0.0,
              talking: bool = False, mouth_open: float = 0.0,
              smile: float = 0.0, mouth_w: float = 1.0,
              eye_open: float = 1.0, lower_cut: float = 0.0) -> None:
    """整张脸：眼 -> 眉 -> 鼻 -> 嘴 -> 腮红。

    gaze      : 瞳孔偏移 (-1..1)，PAD + 鼠标共同驱动
    blink     : 0 = 睁，1 = 闭
    eye_open  : 眼睛张开度（PAD 决定基础值，blink 再压扁）
    lower_cut : 下眼睑上抬量（开心 -> 笑眼）
    mouth_open: 嘴巴张开度
    smile     : 嘴角上扬度（正 = 笑）
    """
    open_amt = max(0.03, eye_open * (1.0 - max(0.0, min(1.0, blink))))

    for side in (-1, 1):
        _draw_one_eye(p, T, P, CX + side * EYE_DX, EYE_Y, EYE_RX, EYE_RY,
                      open_amt, lower_cut, gaze)

    # ---- 眉毛（PAD 驱动：角度 + 高度 + 弧度）
    if pad is not None:
        brow_tilt = 0.55 * pad.arousal * (-1.0 if pad.pleasure < 0 else 1.0)
        brow_h = -3.0 * pad.arousal + 6.0 * max(0.0, -pad.pleasure)
        brow_arc = 0.5 + 0.9 * max(0.0, pad.pleasure)
    else:
        brow_tilt, brow_h, brow_arc = 0.0, 0.0, 0.5
    for side in (-1, 1):
        bx = CX + side * EYE_DX
        by = BROW_Y + brow_h
        p.fill(_brow_path(T, bx, by, 13.0, brow_tilt, brow_arc),
               P.hair_deep, alpha=0.92)

    # ---- 鼻子（小椭圆 + 高光点）
    p.fill(Path2D().ellipse(CX + 1, NOSE_Y, 3.8, 2.9, 0),
           P.skin_shadow, alpha=0.55)
    p.fill(Path2D().ellipse(CX + 2.4, NOSE_Y - 1.3, 1.6, 1.1, 0),
           P.skin_light, alpha=0.85)

    # ---- 嘴巴
    _draw_mouth(p, T, P, CX, MOUTH_Y, mouth_open, smile, mouth_w, talking)

    # ---- 腮红（PAD：愉悦度越高越浓，带斜线排线）
    if pad is not None:
        blush_amt = max(0.0, pad.pleasure) * 0.95 + 0.12
    else:
        blush_amt = 0.2
    for side in (-1, 1):
        bx = CX + side * 43
        by = 161
        p.fill(Path2D().ellipse(bx, by, 13.0, 8.0, 0),
               P.blush, alpha=0.40 * blush_amt)
        for k in (-1, 0, 1):
            hx = bx + k * 5.0
            p.fill(Path2D().ellipse(hx, by - 1.5, 1.0, 4.2, 0.35),
                   P.blush, alpha=0.62 * blush_amt)


def _draw_one_eye(p, T, P, cx, cy, rx, ry, open_amt, lower_cut,
                  gaze) -> None:
    """一只眼睛：眼白 -> 虹膜 -> 瞳孔 -> 高光（虹膜被眼白形状裁剪）。

    瞳孔偏移 = gaze（连续向量），被限制在眼白范围内（不会飘出去）。
    """
    shape = _eye_shape(T, cx, cy, rx, ry, open_amt, lower_cut)

    # 眼白
    p.fill(shape, P.eye_white)

    # 虹膜层（单独一层，最后用眼白形状裁剪）
    iris_r = rx * 0.74
    max_dx = rx * 0.30
    max_dy = ry * 0.26
    ix = cx + gaze[0] * max_dx
    iy = cy + gaze[1] * max_dy - ry * 0.07

    # 虹膜层只开眼睛那么大的小画布（省掉整图分配）
    box = (int(cx - rx - 10), int(cy - ry - 10),
           int(cx + rx + 11), int(cy + ry + 11))
    img, dr, off = p.region(box)
    dx, dy = off
    dr.path(Path2D().ellipse(ix, iy, iris_r, iris_r, 0)
            .translated(-dx, -dy).to_agg(), brush(P.iris), None)
    # 琥珀色渐层（虹膜下缘更亮，参考图那样）
    dr.path(Path2D().ellipse(ix, iy + iris_r * 0.34, iris_r * 0.80,
                             iris_r * 0.50, 0)
            .translated(-dx, -dy).to_agg(), brush(P.iris_gold, 0.72), None)
    # 瞳孔
    dr.path(Path2D().ellipse(ix, iy, iris_r * 0.46, iris_r * 0.52, 0)
            .translated(-dx, -dy).to_agg(), brush(P.pupil), None)
    # 高光：左上大 + 右下小
    dr.path(Path2D().ellipse(ix - iris_r * 0.34, iy - iris_r * 0.40,
                             iris_r * 0.30, iris_r * 0.31, 0)
            .translated(-dx, -dy).to_agg(), brush(P.spark_big), None)
    dr.path(Path2D().ellipse(ix + iris_r * 0.38, iy + iris_r * 0.30,
                             iris_r * 0.16, iris_r * 0.16, 0)
            .translated(-dx, -dy).to_agg(), brush(P.spark_small, 0.9), None)
    dr.flush()

    # 用眼白形状裁掉溢出的部分
    mask, mdr, _ = p.region(box)
    mdr.path(shape.translated(-dx, -dy).to_agg(),
             aggdraw.Brush((255, 255, 255, 255)), None)
    mdr.flush()
    merged = ImageChops.multiply(img.getchannel("A"), mask.getchannel("A"))
    img.putalpha(merged)
    p.composite_at(img, off)

    # 上睫毛（粗线，内眼角细外眼角尖）+ 下眼睑线
    p.fill(_lash_path(T, cx, cy, rx, ry, open_amt), P.line)
    lower = Path2D()
    lower.move_to(*T(cx - rx * 0.92, cy + 1.0))
    lower.cubic_to(*T(cx - rx * 0.60, cy + ry * 0.62 * (1.0 - lower_cut)),
                   *T(cx + rx * 0.60, cy + ry * 0.62 * (1.0 - lower_cut)),
                   *T(cx + rx * 0.92, cy + 1.0))
    p.fill(lower, None, outline=P.line, w=1.6)


def _eye_shape(T, cx, cy, rx, ry, open_amt, lower_cut) -> Path2D:
    """眼睛轮廓：上弧饱满，下弧可以被「笑眼」抬起来。

    open_amt  : 张开度（整体高度）
    lower_cut : 下眼睑上抬量（0 = 正常，0.75 = 弯成月牙）
    """
    up = ry * max(0.02, open_amt)
    lo = ry * max(0.02, open_amt) * (1.0 - max(0.0, min(0.92, lower_cut)))
    p = Path2D()
    p.move_to(*T(cx - rx, cy))
    p.cubic_to(*T(cx - rx * 0.60, cy - up * 1.10),
               *T(cx + rx * 0.60, cy - up * 1.10),
               *T(cx + rx, cy))
    p.cubic_to(*T(cx + rx * 0.68, cy + lo * 0.98),
               *T(cx - rx * 0.68, cy + lo * 0.98),
               *T(cx - rx, cy))
    p.close()
    return p


def _lash_path(T, cx, cy, rx, ry, open_amt) -> Path2D:
    """上睫毛：贴着上眼睑的一条粗带，两端收成尖。"""
    up = ry * max(0.02, open_amt)
    p = Path2D()
    p.move_to(*T(cx - rx * 1.03, cy - 0.5))
    p.cubic_to(*T(cx - rx * 0.60, cy - up * 1.07),
               *T(cx + rx * 0.60, cy - up * 1.07),
               *T(cx + rx * 1.03, cy - 2.2))
    p.cubic_to(*T(cx + rx * 0.58, cy - up * 1.00 + 5.4),
               *T(cx - rx * 0.58, cy - up * 1.00 + 5.4),
               *T(cx - rx * 1.03, cy - 0.5))
    p.close()
    return p


def _brow_path(T, cx, cy, w, tilt, arc) -> Path2D:
    """眉毛：一条细长的弧线，外端随 tilt 抬/压。"""
    p = Path2D()
    p.move_to(*T(cx - w, cy + tilt * 7.0))
    p.cubic_to(*T(cx - w * 0.42, cy - 2.5 - arc * 3.0),
               *T(cx + w * 0.42, cy - 2.5 - arc * 3.0),
               *T(cx + w, cy - tilt * 7.0))
    p.cubic_to(*T(cx + w * 0.42, cy + 1.8 - arc * 3.0),
               *T(cx - w * 0.42, cy + 1.8 - arc * 3.0),
               *T(cx - w, cy + tilt * 7.0))
    p.close()
    return p


def _draw_mouth(p, T, P, cx, cy, open_amt, smile, width, talking) -> None:
    """嘴巴：三次贝塞尔闭合曲线。

    open_amt : 张开度 0..1（说话时更大）
    smile    : 嘴角上扬度（正 = 笑，负 = 撇嘴）
    width    : 宽度系数（开心时嘴角往两边拉开）
    """
    half = 11.5 * max(0.4, width)
    if talking:
        open_amt = max(open_amt, 0.34)
    up = smile * 7.0             # 嘴角上翘量（负 y = 向上）
    h = 2.5 + 12.5 * max(0.0, open_amt)

    m = Path2D()
    # 上唇线：从左嘴角到右嘴角，中间略凹
    m.move_to(*T(cx - half, cy - up))
    m.cubic_to(*T(cx - half * 0.55, cy - up * 0.55 + 1.2),
               *T(cx + half * 0.55, cy - up * 0.55 + 1.2),
               *T(cx + half, cy - up))
    # 下唇：控制点随张开度下移
    m.cubic_to(*T(cx + half * 0.62, cy + h + up * 0.35),
               *T(cx - half * 0.62, cy + h + up * 0.35),
               *T(cx - half, cy - up))
    m.close()

    if open_amt > 0.06:
        p.fill(m, P.mouth_in, outline=P.line, w=2.2)
        tongue = Path2D()
        tongue.move_to(*T(cx - half * 0.44, cy + h * 0.60))
        tongue.cubic_to(*T(cx - half * 0.22, cy + h * 0.98),
                        *T(cx + half * 0.22, cy + h * 0.98),
                        *T(cx + half * 0.44, cy + h * 0.60))
        tongue.cubic_to(*T(cx, cy + h * 0.74), *T(cx, cy + h * 0.74),
                        *T(cx - half * 0.44, cy + h * 0.60))
        tongue.close()
        p.fill(tongue, P.tongue)
    else:
        # 闭合：只画一条线（嘴角上扬就是这条线的形状）
        line = Path2D()
        line.move_to(*T(cx - half, cy - up))
        line.cubic_to(*T(cx - half * 0.5, cy + 2.0 + up * 0.45),
                     *T(cx + half * 0.5, cy + 2.0 + up * 0.45),
                     *T(cx + half, cy - up))
        p.fill(line, None, outline=P.mouth_line, w=2.6)


__all__ = ["draw_face"]
