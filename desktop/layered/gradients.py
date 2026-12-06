"""渐变与体积感工具。

为什么不用 aggdraw 的渐变：aggdraw 1.3.19 没有 LinearGradient /
RadialGradient（只有 Brush / Pen / Font / Path / Symbol / Dib / Draw），
Brush 只接受纯色。所以渐变自己算：

    1. aggdraw 把部件画成纯色形状（alpha 就是形状本身）；
    2. numpy 生成一张径向渐变；
    3. 用形状的 alpha 当遮罩，把渐变的 RGB 贴到形状上；
    4. 描边留到最后画，保证轮廓线不被渐变染色。

渐变只在部件包围盒内计算（box 参数），一个头部 150x140 的包围盒
只要零点几毫秒，比整张 340x450 重算便宜一个量级。
"""

from __future__ import annotations

import math

import numpy as np
from PIL import Image


def _grid(size, box):
    """算出一个 box（可能是 None），返回 (w, h, x0, y0, x1, y1)。"""
    w, h = int(size[0]), int(size[1])
    if box is None:
        x0, y0, x1, y1 = 0, 0, w, h
    else:
        x0, y0, x1, y1 = [int(round(v)) for v in box]
        x0 = max(0, x0)
        y0 = max(0, y0)
        x1 = min(w, x1)
        y1 = min(h, y1)
    x1 = max(x1, x0 + 1)
    y1 = max(y1, y0 + 1)
    return w, h, x0, y0, x1, y1


def radial_gradient(size, cx, cy, r, inner, outer,
                   gamma: float = 1.6, alpha: float = 1.0,
                   box=None) -> Image.Image:
    """径向渐变图（RGBA）。

    inner 在圆心，outer 在半径 r 处；gamma > 1 让过渡更聚拢在圆心附近
    （更像受光面），gamma < 1 更平缓（更像环境光）。

    注意：alpha 是从圆心往外衰减的，这张图单独用的时候是一团柔光；
    当作部件的着色器用时（apply_gradient）只取它的 RGB，alpha 会被
    形状自己的 alpha 顶掉。
    """
    w, h, x0, y0, x1, y1 = _grid(size, box)
    ww, hh = x1 - x0, y1 - y0
    yy, xx = np.mgrid[0:hh, 0:ww]
    gx = (xx + x0).astype(np.float32)
    gy = (yy + y0).astype(np.float32)
    rr = np.sqrt((gx - float(cx)) ** 2 + (gy - float(cy)) ** 2)
    t = np.clip(rr / max(1e-6, float(r)), 0.0, 1.0) ** float(gamma)
    c0 = np.array(inner[:3], dtype=np.float32)
    c1 = np.array(outer[:3], dtype=np.float32)
    rgb = (c0[None, None, :] * (1.0 - t[:, :, None])
           + c1[None, None, :] * t[:, :, None])
    a = (np.clip(1.0 - t, 0.0, 1.0) * float(alpha) * 255.0).astype(np.uint8)
    patch = np.empty((hh, ww, 4), dtype=np.uint8)
    patch[:, :, :3] = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
    patch[:, :, 3] = a
    out = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    out.paste(Image.fromarray(patch, "RGBA"), (x0, y0))
    return out


def linear_gradient(size, x0, y0, x1, y1, inner, outer,
                    alpha: float = 1.0, box=None) -> Image.Image:
    """线性渐变图（RGBA）。"""
    w, h, bx0, by0, bx1, by1 = _grid(size, box)
    ww, hh = bx1 - bx0, by1 - by0
    yy, xx = np.mgrid[0:hh, 0:ww]
    gx = (xx + bx0).astype(np.float32)
    gy = (yy + by0).astype(np.float32)
    dx, dy = float(x1) - float(x0), float(y1) - float(y0)
    den = dx * dx + dy * dy
    t = 0.0 if den < 1e-9 else np.clip(
        ((gx - float(x0)) * dx + (gy - float(y0)) * dy) / den, 0.0, 1.0)
    c0 = np.array(inner[:3], dtype=np.float32)
    c1 = np.array(outer[:3], dtype=np.float32)
    rgb = (c0[None, None, :] * (1.0 - t[:, :, None])
           + c1[None, None, :] * t[:, :, None])
    a = np.full((hh, ww), float(alpha) * 255.0, dtype=np.uint8)
    patch = np.empty((hh, ww, 4), dtype=np.uint8)
    patch[:, :, :3] = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
    patch[:, :, 3] = a
    out = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    out.paste(Image.fromarray(patch, "RGBA"), (bx0, by0))
    return out


def apply_gradient(dst: Image.Image, shape_alpha: Image.Image,
                   grad: Image.Image, box=None) -> None:
    """把渐变的 RGB 按形状的 alpha 贴到 dst 上（就地修改）。

    shape_alpha : alpha 通道是部件形状的图（描边处 alpha 也高）。
    grad        : 渐变图，只取它的 RGB。
    box         : 只在这个矩形内做运算；None = 整张。
    """
    if box is None:
        x0, y0, x1, y1 = 0, 0, dst.width, dst.height
    else:
        x0, y0, x1, y1 = [int(v) for v in box]
        x0 = max(0, x0)
        y0 = max(0, y0)
        x1 = min(dst.width, x1)
        y1 = min(dst.height, y1)
    if x1 <= x0 or y1 <= y0:
        return
    d = np.asarray(dst.crop((x0, y0, x1, y1)).convert("RGBA"),
                   dtype=np.float32)
    sa = np.asarray(shape_alpha.crop((x0, y0, x1, y1)).convert("RGBA"),
                    dtype=np.float32)
    ga = np.asarray(grad.crop((x0, y0, x1, y1)).convert("RGBA"),
                    dtype=np.float32)
    m = (sa[:, :, 3] / 255.0)[:, :, None]
    d[:, :, :3] = d[:, :, :3] * (1.0 - m) + ga[:, :, :3] * m
    dst.paste(Image.fromarray(np.clip(d, 0, 255).astype(np.uint8), "RGBA"),
              (x0, y0))


def gradient_shape(size, path, inner, outer, *, cx, cy, r,
                   gamma: float = 1.6, alpha: float = 1.0,
                   line=None, line_w: float = 0.0, box=None):
    """一个「带径向渐变的部件」，画在**只覆盖它包围盒**的小图层上。

    返回 (图层, 偏移量)。偏移量是这个图层在画布上的左上角。
    只算包围盒而不是整张 340x450，是这一版能跑到 25FPS 的关键。

    line / line_w : 最后再画的描边（描边在渐变之后，才不会被染色）。
    """
    from .palette import aggdraw, brush, pen

    bb = box if box is not None else path.bbox(pad=4.0)
    x0 = max(0, int(math.floor(bb[0])))
    y0 = max(0, int(math.floor(bb[1])))
    x1 = min(int(size[0]), int(math.ceil(bb[2])))
    y1 = min(int(size[1]), int(math.ceil(bb[3])))
    if x1 <= x0 or y1 <= y0:
        return Image.new("RGBA", (1, 1), (0, 0, 0, 0)), (0, 0)
    bw, bh = x1 - x0, y1 - y0

    layer = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
    d = aggdraw.Draw(layer)
    d.path(path.translated(-x0, -y0).to_agg(), brush(inner, alpha), None)
    d.flush()

    grad = radial_gradient((bw, bh), cx - x0, cy - y0, r, inner, outer,
                           gamma=gamma, alpha=alpha)
    apply_gradient(layer, layer, grad)

    if line is not None and line_w > 0:
        d2 = aggdraw.Draw(layer)
        d2.path(path.translated(-x0, -y0).to_agg(), None, pen(line, line_w))
        d2.flush()
    return layer, (x0, y0)


__all__ = ["radial_gradient", "linear_gradient", "apply_gradient",
           "gradient_shape"]
