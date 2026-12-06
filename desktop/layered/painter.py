"""绘制器：aggdraw 画路径 + numpy 渐变，两种方式混排。

aggdraw 1.3.19 只能画纯色（Brush 不接受渐变），所以带渐变的部件走
三步：在部件自己的包围盒里画成纯色形状 -> numpy 生成径向渐变 ->
用形状 alpha 当遮罩把渐变贴回去 -> 最后再描边（描边在渐变之后画，
才不会被染色）。

**只算包围盒**，不整张 340x450 重算：这是这一版能跑到 25FPS 的关键
（整图算一次渐变 + 合成要 2~3ms，十几��部件就是 30ms+）。

合成顺序有个坑：改画布像素前必须先把 aggdraw 挂起的命令 flush 掉，
否则 aggdraw 会拿旧缓冲把刚贴上去的渐变覆盖掉。所以 composite() 每次
都 flush -> 贴 -> 重新建 Draw。
"""

from __future__ import annotations

from PIL import Image

from .gradients import gradient_shape
from .palette import aggdraw, brush, pen


class Painter:
    """一张 RGBA 画布 + 一支 aggdraw 画笔。"""

    def __init__(self, size=(340, 450)):
        self.size = (int(size[0]), int(size[1]))
        self.canvas = Image.new("RGBA", self.size, (0, 0, 0, 0))
        self._dr = aggdraw.Draw(self.canvas)

    # ---- 基础 -------------------------------------------------------
    def flush(self) -> None:
        self._dr.flush()

    def composite(self, img: Image.Image) -> None:
        """把一块画好的图层贴到画布上（会打断 aggdraw 的挂起状态）。"""
        self.flush()
        self.canvas.alpha_composite(img)
        self._dr = aggdraw.Draw(self.canvas)

    def composite_at(self, img: Image.Image, offset) -> None:
        """把一块小图层按偏移贴到画布上（带 alpha 的 source-over）。"""
        self.flush()
        self.canvas.paste(img, offset, img.getchannel("A"))
        self._dr = aggdraw.Draw(self.canvas)

    def region(self, box):
        """开一块只覆盖 box 的小画布。返回 (img, aggdraw.Draw, 偏移量)。"""
        x0 = int(box[0])
        y0 = int(box[1])
        x1 = int(box[2])
        y1 = int(box[3])
        img = Image.new("RGBA", (max(1, x1 - x0), max(1, y1 - y0)),
                        (0, 0, 0, 0))
        return img, aggdraw.Draw(img), (x0, y0)

    # ---- 画 ----------------------------------------------------------
    def fill(self, path, color, alpha: float = 1.0,
             outline=None, w: float = 0.0) -> None:
        """纯色填充（可选描边）。color=None 表示只描边。"""
        b = brush(color, alpha) if color is not None else None
        pe = pen(outline, w, alpha) if (outline is not None and w > 0) else None
        self._dr.path(path.to_agg(), b, pe)

    def grad(self, path, inner, outer, *, cx, cy, r, gamma: float = 1.6,
             alpha: float = 1.0, outline=None, w: float = 0.0,
             box=None) -> None:
        """径向渐变填充（可选描边）。光从 (cx, cy) 打过来。"""
        layer, off = gradient_shape(self.size, path, inner, outer,
                                    cx=cx, cy=cy, r=r, gamma=gamma,
                                    alpha=alpha, line=outline, line_w=w,
                                    box=box)
        self.composite_at(layer, off)

    def done(self) -> Image.Image:
        self.flush()
        return self.canvas


__all__ = ["Painter"]
