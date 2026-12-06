"""SDF（距离场）图元 + smooth-min 融合 + numpy 光栅化。

这是参数化渲染的地基：

角色不再是一张张切好的图，而是**一组数学图元**。
情绪变了就改图元的半径、位置、融合系数 k，画面自己就变了。

为什么用 SDF 而不是直接画椭圆：

  - 融合：smooth-min 能把两个圆融成一块有机形状（头发和脸、
    身体和手臂），这是「程序化造型」的核心手感。
  - 挖洞：smooth-max（把洞取反再取反）能在脸上抠出嘴、
    眼皮能盖住眼球，参数一变形状就跟着变。
  - 抗锯齿：alpha = clip(0.5 - d/feather)，边缘天然平滑，
    不用另外描边。

性能：全部用 numpy 向量化，且**只在自己的包围盒里算**，
所以一只眼睛 30x20 像素只算 600 个点，整帧下来几毫秒。
"""

from __future__ import annotations

import math

import numpy as np


def smooth_min(a: np.ndarray, b: np.ndarray, k: float) -> np.ndarray:
    """多项式 smooth-min：k 越大融合越「黏」。k=0 就是普通 min。"""
    if k <= 0:
        return np.minimum(a, b)
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return b * (1.0 - h) + a * h - k * h * (1.0 - h)


def smooth_max(a: np.ndarray, b: np.ndarray, k: float) -> np.ndarray:
    """多项式 smooth-max（用来挖洞）。"""
    if k <= 0:
        return np.maximum(a, b)
    h = np.clip(0.5 - 0.5 * (b - a) / k, 0.0, 1.0)
    return b * (1.0 - h) + a * h + k * h * (1.0 - h)


class Shape:
    """SDF 图元基类。sdf() 返回**有符号距离**：内部负、外部正。"""

    def bounds(self) -> tuple[float, float, float, float]:
        raise NotImplementedError

    def sdf(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def translated(self, dx: float, dy: float) -> "Shape":
        raise NotImplementedError


class Circle(Shape):
    def __init__(self, cx: float, cy: float, r: float):
        self.cx, self.cy, self.r = float(cx), float(cy), float(r)

    def bounds(self):
        return (self.cx - self.r, self.cy - self.r, self.cx + self.r, self.cy + self.r)

    def sdf(self, xs, ys):
        return np.hypot(xs - self.cx, ys - self.cy) - self.r

    def translated(self, dx, dy):
        return Circle(self.cx + dx, self.cy + dy, self.r)


class Ellipse(Shape):
    """椭圆。近似 SDF：归一化半径减一再乘短半轴。"""

    def __init__(self, cx: float, cy: float, rx: float, ry: float):
        self.cx, self.cy = float(cx), float(cy)
        self.rx, self.ry = float(rx), float(ry)

    def bounds(self):
        return (self.cx - self.rx, self.cy - self.ry, self.cx + self.rx, self.cy + self.ry)

    def sdf(self, xs, ys):
        rx = max(self.rx, 1e-6)
        ry = max(self.ry, 1e-6)
        k = np.hypot((xs - self.cx) / rx, (ys - self.cy) / ry)
        return (k - 1.0) * min(rx, ry)

    def translated(self, dx, dy):
        return Ellipse(self.cx + dx, self.cy + dy, self.rx, self.ry)


class RotEllipse(Shape):
    """可旋转的椭圆。

    头歪一点、眉毛压低一点，表情就完全不同——所以脸的所有部件
    都得能跟着头的倾角转。椭圆没法用「两个端点 + 半径」表达旋转，
    就单独开一个类：世界坐标 -> 局部坐标（逆旋转）-> 归一化半径。
    """

    def __init__(self, cx: float, cy: float, rx: float, ry: float, deg: float = 0.0):
        self.cx, self.cy = float(cx), float(cy)
        self.rx, self.ry = float(rx), float(ry)
        self.deg = float(deg)

    def bounds(self):
        # 旋转后的包围盒：用外接圆半径，最保险
        r = max(self.rx, self.ry)
        return (self.cx - r, self.cy - r, self.cx + r, self.cy + r)

    def sdf(self, xs, ys):
        a = math.radians(self.deg)
        c, s = math.cos(a), math.sin(a)
        dx = xs - self.cx
        dy = ys - self.cy
        u = dx * c + dy * s        # 逆旋转 -> 局部 x
        v = -dx * s + dy * c       # 逆旋转 -> 局部 y
        rx = max(self.rx, 1e-6)
        ry = max(self.ry, 1e-6)
        k = np.hypot(u / rx, v / ry)
        return (k - 1.0) * min(rx, ry)

    def translated(self, dx, dy):
        return RotEllipse(self.cx + dx, self.cy + dy, self.rx, self.ry, self.deg)


class Capsule(Shape):
    """胶囊（两圆 + 中间矩形）：四肢、脖子、围巾都靠它。"""

    def __init__(self, x0: float, y0: float, x1: float, y1: float, r: float):
        self.x0, self.y0 = float(x0), float(y0)
        self.x1, self.y1 = float(x1), float(y1)
        self.r = float(r)

    def bounds(self):
        return (min(self.x0, self.x1) - self.r, min(self.y0, self.y1) - self.r,
                max(self.x0, self.x1) + self.r, max(self.y0, self.y1) + self.r)

    def sdf(self, xs, ys):
        px, py = xs - self.x0, ys - self.y0
        bx, by = self.x1 - self.x0, self.y1 - self.y0
        denom = bx * bx + by * by
        if denom < 1e-9:
            return np.hypot(px, py) - self.r
        h = np.clip((px * bx + py * by) / denom, 0.0, 1.0)
        return np.hypot(px - bx * h, py - by * h) - self.r

    def translated(self, dx, dy):
        return Capsule(self.x0 + dx, self.y0 + dy, self.x1 + dx, self.y1 + dy, self.r)


class RoundBox(Shape):
    """圆角矩形：身体、书本、方块。"""

    def __init__(self, cx: float, cy: float, hw: float, hh: float, r: float = 0.0):
        self.cx, self.cy = float(cx), float(cy)
        self.hw, self.hh = float(hw), float(hh)
        self.r = max(0.0, min(float(r), self.hw, self.hh))

    def bounds(self):
        return (self.cx - self.hw, self.cy - self.hh, self.cx + self.hw, self.cy + self.hh)

    def sdf(self, xs, ys):
        qx = np.abs(xs - self.cx) - (self.hw - self.r)
        qy = np.abs(ys - self.cy) - (self.hh - self.r)
        outside = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0))
        inside = np.minimum(np.maximum(qx, qy), 0.0)
        return outside + inside - self.r

    def translated(self, dx, dy):
        return RoundBox(self.cx + dx, self.cy + dy, self.hw, self.hh, self.r)


class Field:
    """一个区域的距离场。可以往里 union 图元、subtract 挖洞。"""

    def __init__(self, x0: float, y0: float, x1: float, y1: float):
        self.x0, self.y0 = float(x0), float(y0)
        self.x1, self.y1 = float(x1), float(y1)
        xs = np.arange(int(math.floor(x0)), int(math.ceil(x1))) + 0.5
        ys = np.arange(int(math.floor(y0)), int(math.ceil(y1))) + 0.5
        self.xs = xs[None, :]
        self.ys = ys[:, None]
        self.d = np.full((len(ys), len(xs)), 1e6, dtype=np.float64)

    @property
    def shape(self) -> tuple[int, int]:
        return self.d.shape

    def union(self, shape: Shape, k: float = 0.0) -> "Field":
        """并入一个图元（k>0 时是平滑融合）。"""
        d = shape.sdf(self.xs, self.ys)
        self.d = smooth_min(self.d, d, k) if k > 0 else np.minimum(self.d, d)
        return self

    def subtract(self, shape: Shape, k: float = 0.0) -> "Field":
        """挖掉一个图元（平滑挖洞）。"""
        d = shape.sdf(self.xs, self.ys)
        self.d = smooth_max(self.d, -d, k) if k > 0 else np.maximum(self.d, -d)
        return self
    def intersect(self, shape: Shape, k: float = 0.0) -> "Field":
        """只保留同时在两个区域里的部分（用来把刘海裁到眉毛以上）。"""
        d = shape.sdf(self.xs, self.ys)
        self.d = smooth_max(self.d, d, k) if k > 0 else np.maximum(self.d, d)
        return self


def field_of(shapes, k: float = 0.0, pad: float = 2.0) -> Field:
    """一组图元融成一个场（包围盒取并集）。"""
    if not shapes:
        return Field(0, 0, 1, 1)
    x0 = min(s.bounds()[0] for s in shapes) - pad
    y0 = min(s.bounds()[1] for s in shapes) - pad
    x1 = max(s.bounds()[2] for s in shapes) + pad
    y1 = max(s.bounds()[3] for s in shapes) + pad
    f = Field(x0, y0, x1, y1)
    for s in shapes:
        f.union(s, k)
    return f


def field_alpha(field: Field, feather: float = 1.0) -> np.ndarray:
    """距离场 -> 抗锯齿 alpha（0..1）。"""
    if feather <= 0:
        return (field.d <= 0).astype(np.float64)
    return np.clip(0.5 - field.d / feather, 0.0, 1.0)


def composite(canvas: np.ndarray, field: Field, color, alpha: float = 1.0,
              feather: float = 1.0) -> None:
    """把一个场按颜色贴到画布上（就地修改）。

    canvas 是 (H, W, 4) 的 float 数组，0..1，非预乘 alpha。
    """
    H, W = canvas.shape[:2]
    a = field_alpha(field, feather) * float(alpha)
    if a.size == 0 or not np.any(a > 0):
        return
    x0 = int(math.floor(field.x0))
    y0 = int(math.floor(field.y0))
    h, w = a.shape
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(W, x0 + w), min(H, y0 + h)
    if sx1 <= sx0 or sy1 <= sy0:
        return
    sub = a[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0]
    if sub.size == 0:
        return
    dst = canvas[sy0:sy1, sx0:sx1]
    sa = sub[..., None]                     # (h, w, 1)
    da = dst[..., 3:4]                      # (h, w, 1)
    src_rgb = np.array(color[:3], dtype=np.float64)[None, None, :]
    out_a = sa + da * (1.0 - sa)
    safe = np.where(out_a > 1e-6, out_a, 1.0)
    dst[..., :3] = (src_rgb * sa + dst[..., :3] * da * (1.0 - sa)) / safe
    dst[..., 3:4] = out_a


__all__ = ["Shape", "Circle", "Ellipse", "Capsule", "RoundBox", "Field",
           "field_of", "field_alpha", "composite", "smooth_min", "smooth_max"]
