"""v3 组件化分层渲染：调色板 + Path2D 路径工具。

为什么放弃纯 SDF（老大 2026-12-07 的判断，正确）：
  SDF 擅长「软融合的团块」，不擅长「精致的组件」。参考图那种造型需要：
    - 有明确轮廓线和描边的部件（眼睛的上下眼睑、眉毛的收笔）
    - 渐变体积感（脸的右上受光、头发的丝缕高光）
    - 复杂形状（围巾的缠绕与垂尾、百褶裙的褶）
  这些用「距离场 + smooth-min」做出来只有糊成一团的色块。

所以改成**组件化分层**：每个部件是一个独立的路径（Path2D 语义），
按 Z 序叠画；部件的形状参数和物理状态全部由 PAD 连续驱动。

绘制后端：aggdraw（抗锯齿路径 + 描边）+ numpy 渐变遮罩（见 gradients.py）。
aggdraw 1.3.19 的能力边界（实测）：
  Path: moveto / lineto / curveto / rmoveto / rlineto / rcurveto / close / polygon
  没有 arc / qcurveto —— 弧一律用三次贝塞尔拼。
  Brush 只有纯色，没有渐变。
"""

from __future__ import annotations

import math

try:
    import aggdraw
except ImportError:   # pragma: no cover
    aggdraw = None


# ------------------------------------------------------------------ 配色
class Palette:
    """参考图配色。每一项都是 (r, g, b)，0..1。

    对应 Flat Desi.png（Q 版三头身：棕发 + 红围巾 + 黄毛衣 + 深裙 + 白袜棕靴）。
    """

    # 皮肤
    skin = (0.99, 0.86, 0.77)
    skin_shadow = (0.95, 0.77, 0.68)
    skin_light = (1.00, 0.92, 0.85)
    blush = (0.97, 0.52, 0.49)
    blush_soft = (0.99, 0.66, 0.62)

    # 头发（深棕 + 暖调高光）
    hair = (0.34, 0.19, 0.13)
    hair_deep = (0.22, 0.12, 0.08)
    hair_light = (0.50, 0.30, 0.19)
    hair_hi = (0.70, 0.45, 0.28)

    # 描边（统一的深褐描边，Q 版厚描边）
    line = (0.22, 0.12, 0.09)
    line_soft = (0.32, 0.19, 0.13)

    # 围巾（正红）
    scarf = (0.82, 0.19, 0.18)
    scarf_light = (0.93, 0.29, 0.25)
    scarf_dark = (0.60, 0.12, 0.13)

    # 毛衣（明黄）
    coat = (0.99, 0.78, 0.28)
    coat_light = (1.00, 0.87, 0.44)
    coat_shade = (0.89, 0.65, 0.20)
    coat_rib = (0.85, 0.60, 0.17)

    # 裙子（深褐）
    skirt = (0.31, 0.18, 0.15)
    skirt_light = (0.41, 0.25, 0.19)
    skirt_dark = (0.20, 0.11, 0.09)

    # 袜子 / 鞋
    sock = (0.98, 0.96, 0.93)
    sock_band = (0.62, 0.80, 0.89)
    shoe = (0.35, 0.20, 0.14)
    shoe_light = (0.46, 0.28, 0.19)
    shoe_dark = (0.23, 0.12, 0.09)

    # 眼睛（琥珀色大眼）
    eye_white = (1.00, 0.99, 0.98)
    eye_shade = (0.86, 0.81, 0.79)
    iris = (0.44, 0.26, 0.13)
    iris_deep = (0.22, 0.11, 0.06)
    iris_gold = (0.95, 0.70, 0.24)
    pupil = (0.10, 0.05, 0.03)
    spark_big = (1.00, 1.00, 1.00)
    spark_small = (1.00, 0.96, 0.88)

    # 嘴 / 舌
    mouth_line = (0.46, 0.16, 0.15)
    mouth_in = (0.57, 0.19, 0.21)
    tongue = (0.93, 0.50, 0.52)

    # 花饰
    flower_red = (0.85, 0.19, 0.19)
    flower_yellow = (0.98, 0.82, 0.24)

    # 特效
    sweat = (0.62, 0.85, 0.96)
    heart = (0.96, 0.36, 0.44)


def rgba(c, a: float = 1.0):
    """(r,g,b) 0..1 -> aggdraw 用的 RGBA 元组。"""
    return (int(max(0.0, min(1.0, c[0])) * 255),
            int(max(0.0, min(1.0, c[1])) * 255),
            int(max(0.0, min(1.0, c[2])) * 255),
            int(max(0.0, min(1.0, a)) * 255))


def mix(c1, c2, t: float):
    """两个颜色线性混合。"""
    t = max(0.0, min(1.0, float(t)))
    return (c1[0] + (c2[0] - c1[0]) * t,
            c1[1] + (c2[1] - c1[1]) * t,
            c1[2] + (c2[2] - c1[2]) * t)


def shade(c, amount: float):
    """amount > 0 提亮，< 0 压暗。"""
    if amount >= 0:
        return mix(c, (1.0, 1.0, 1.0), amount)
    return mix(c, (0.0, 0.0, 0.0), -amount)


# ------------------------------------------------------------------ 路径工具
# 圆弧的三次贝塞尔逼近系数
KAPPA = 0.5522847498


class Path2D:
    """路径构建器（对应浏览器的 Path2D）。

    add_* 往命令列表追加；最后由 to_agg() 翻译成 aggdraw.Path。
    坐标都是「世界坐标」（画布像素）。
    """

    def __init__(self):
        self.ops: list[tuple] = []

    # -- 基础
    def move_to(self, x, y):
        self.ops.append(("M", float(x), float(y)))
        return self

    def line_to(self, x, y):
        self.ops.append(("L", float(x), float(y)))
        return self

    def close(self):
        self.ops.append(("Z",))
        return self

    # -- 曲线
    def cubic_to(self, x1, y1, x2, y2, x, y):
        """三次贝塞尔（两个控制点 + 终点）。"""
        self.ops.append(("C", float(x1), float(y1), float(x2), float(y2),
                         float(x), float(y)))
        return self

    # -- 组合形状
    def ellipse(self, cx, cy, rx, ry, rot=0.0):
        """椭圆（aggdraw 没有椭圆路径，用四段三次贝塞尔拼）。"""
        rx, ry = float(rx), float(ry)
        a = math.radians(float(rot))
        ca, sa = math.cos(a), math.sin(a)

        def pt(x, y):
            return (cx + x * ca - y * sa, cy + x * sa + y * ca)

        segs = (
            ((rx, 0.0), (rx, KAPPA * ry), (KAPPA * rx, ry), (0.0, ry)),
            ((0.0, ry), (-KAPPA * rx, ry), (-rx, KAPPA * ry), (-rx, 0.0)),
            ((-rx, 0.0), (-rx, -KAPPA * ry), (-KAPPA * rx, -ry), (0.0, -ry)),
            ((0.0, -ry), (KAPPA * rx, -ry), (rx, -KAPPA * ry), (rx, 0.0)),
        )
        self.move_to(*pt(rx, 0.0))
        for (sx, sy), (c1x, c1y), (c2x, c2y), (ex, ey) in segs:
            self.cubic_to(*pt(c1x, c1y), *pt(c2x, c2y), *pt(ex, ey))
        self.close()
        return self

    def circle(self, cx, cy, r):
        return self.ellipse(cx, cy, r, r)

    def round_rect(self, x, y, w, h, r, rot=0.0):
        """圆角矩形（r 可以是单个值或 (tl, tr, br, bl)）。"""
        try:
            if isinstance(r, (tuple, list)):
                tl, tr, br, bl = [float(v) for v in r]
            else:
                tl = tr = br = bl = float(r)
        except (TypeError, ValueError):
            tl = tr = br = bl = float(r)
        x0, y0 = float(x), float(y)
        x1, y1 = x0 + float(w), y0 + float(h)
        a = math.radians(float(rot))
        ca, sa = math.cos(a), math.sin(a)
        cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5

        def pt(px, py):
            dx, dy = px - cx, py - cy
            return (cx + dx * ca - dy * sa, cy + dx * sa + dy * ca)

        self.move_to(*pt(x0 + tl, y0))
        self.line_to(*pt(x1 - tr, y0))
        self.cubic_to(*pt(x1 - tr + KAPPA * tr, y0),
                     *pt(x1, y0 + tr - KAPPA * tr), *pt(x1, y0 + tr))
        self.line_to(*pt(x1, y1 - br))
        self.cubic_to(*pt(x1, y1 - br + KAPPA * br),
                     *pt(x1 - br + KAPPA * br, y1), *pt(x1 - br, y1))
        self.line_to(*pt(x0 + bl, y1))
        self.cubic_to(*pt(x0 + bl - KAPPA * bl, y1),
                     *pt(x0, y1 - bl + KAPPA * bl), *pt(x0, y1 - bl))
        self.line_to(*pt(x0, y0 + tl))
        self.cubic_to(*pt(x0, y0 + tl - KAPPA * tl),
                     *pt(x0 + tl - KAPPA * tl, y0), *pt(x0 + tl, y0))
        self.close()
        return self

    # -- 平移
    def translated(self, dx, dy):
        """返回平移后的副本（用来把路径画到局部小画布上）。"""
        out = Path2D()
        for op in self.ops:
            if op[0] == "Z":
                out.ops.append(op)
            elif op[0] == "C":
                out.ops.append(("C", op[1] + dx, op[2] + dy,
                                op[3] + dx, op[4] + dy,
                                op[5] + dx, op[6] + dy))
            else:
                out.ops.append((op[0], op[1] + dx, op[2] + dy))
        return out

    # -- 包围盒
    def bbox(self, pad: float = 0.0):
        """返回 (x0, y0, x1, y1)。三次贝塞尔不会超出控制点的凸包，
        所以把所有控制点一起取 min/max 就是保守但够用的包围盒。"""
        xs, ys = [], []
        for op in self.ops:
            if op[0] == "Z":
                continue
            xs.append(op[1])
            ys.append(op[2])
            if op[0] == "C":
                xs.append(op[3])
                ys.append(op[4])
                xs.append(op[5])
                ys.append(op[6])
        if not xs:
            return (0.0, 0.0, 0.0, 0.0)
        return (min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad)

    # -- 输出
    def to_agg(self):
        """翻译成 aggdraw.Path。"""
        if aggdraw is None:
            raise RuntimeError("需要 aggdraw：pip install aggdraw")
        p = aggdraw.Path()
        for op in self.ops:
            k = op[0]
            if k == "M":
                p.moveto(op[1], op[2])
            elif k == "L":
                p.lineto(op[1], op[2])
            elif k == "C":
                p.curveto(op[1], op[2], op[3], op[4], op[5], op[6])
            elif k == "Z":
                p.close()
        return p


def brush(color, alpha=1.0):
    """实色画笔。"""
    return aggdraw.Brush(rgba(color, alpha))


def pen(color, width=2.0, alpha=1.0):
    """描边画笔。"""
    return aggdraw.Pen(rgba(color, alpha), int(round(width)))


__all__ = ["Palette", "Path2D", "rgba", "mix", "shade", "brush", "pen",
           "aggdraw", "KAPPA"]
