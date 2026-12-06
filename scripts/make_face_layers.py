"""把团团精修立绘拆成「底图 + 眉毛/眼睛/嘴」可独立驱动的图层。

不依赖 OpenCV：用脸部干净区域拟合二次曲面估计肤色，把五官区域抹成肤色得到底图；
再按同样的椭圆蒙版从原图抠出每个五官（带羽化），存成独立 RGBA 小图。
HTML 里把这些小图叠在底图原位，用 CSS transform 实现眨眼/挑眉/张嘴。

用法: python scripts/make_face_layers.py [输入PNG] [输出目录]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

DEFAULT_SRC = Path("ui/assets/tuan/idle.png")
DEFAULT_OUT = Path("ui/assets/tuan/layers")

# 原图像素坐标（1023×1258）：(cx, cy, rx, ry, pad)
FEATURES = {
    "brow_L": (332, 288, 38, 16, 10),
    "brow_R": (568, 290, 38, 16, 10),
    "eye_L": (318, 405, 46, 62, 10),
    "eye_R": (572, 412, 46, 62, 10),
    "mouth": (455, 690, 60, 82, 12),
}


def ellipse_mask(size, cx, cy, rx, ry):
    im = Image.new("L", size, 0)
    ImageDraw.Draw(im).ellipse((cx - rx, cy - ry, cx + rx, cy + ry), fill=255)
    return np.asarray(im, dtype=np.float32) / 255.0


def fit_skin(rgb):
    """用脸部干净像素拟合二次曲面，估计平滑肤色场。"""
    h, w = rgb.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    # 脸部区域，排除头发/五官：按颜色筛出暖色浅肤色
    region = (xx > 190) & (xx < 860) & (yy > 280) & (yy < 960)
    r, g, b = rgb[:, :, 0].astype(float), rgb[:, :, 1].astype(float), rgb[:, :, 2].astype(float)
    skin = region & (r > 205) & (g > 170) & (b > 145) & ((r - b) > 18)
    # 均匀采样，避免像素过多导致矩阵过大
    idx = np.flatnonzero(skin)
    if idx.size > 40000:
        idx = idx[np.linspace(0, idx.size - 1, 40000).astype(int)]
    x = xx.ravel()[idx] / w
    y = yy.ravel()[idx] / h
    A = np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], axis=1)
    coef = np.linalg.lstsq(A, np.stack([r.ravel()[idx], g.ravel()[idx], b.ravel()[idx]], axis=1), rcond=None)[0]
    X = np.stack([np.ones_like(xx.ravel()), xx.ravel() / w, yy.ravel() / h,
                  (xx.ravel() / w) ** 2, (xx.ravel() / w) * (yy.ravel() / h),
                  (yy.ravel() / h) ** 2], axis=1)
    field = (X @ coef).reshape(h, w, 3)
    return np.clip(field, 0, 255).astype(np.uint8)


def main():
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_SRC
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_OUT
    features = FEATURES
    if len(sys.argv) > 3:
        # 第三参数：JSON 文件，格式同 FEATURES，用于其他立绘版本
        features = {k: tuple(v) for k, v in json.loads(Path(sys.argv[3]).read_text(encoding="utf-8")).items()}
    out.mkdir(parents=True, exist_ok=True)

    im = Image.open(src).convert("RGBA")
    rgb = np.array(im)[:, :, :3]
    h, w = rgb.shape[:2]
    skin = fit_skin(rgb)

    union = np.zeros((h, w), dtype=np.float32)
    meta = {}
    for name, (cx, cy, rx, ry, pad) in features.items():
        mask = ellipse_mask((w, h), cx, cy, rx, ry)
        union = np.maximum(union, mask)
        x0, y0 = max(cx - rx - pad, 0), max(cy - ry - pad, 0)
        x1, y1 = min(cx + rx + pad + 1, w), min(cy + ry + pad + 1, h)
        crop = im.crop((x0, y0, x1, y1))
        a = (mask[y0:y1, x0:x1] * 255).astype(np.uint8)
        # 轻度羽化，避免拼回时出现硬边
        a_img = Image.fromarray(a).filter(ImageFilter.GaussianBlur(1.0))
        crop.putalpha(a_img)
        crop.save(out / f"{name}.png")
        meta[name] = {"x": x0, "y": y0, "w": x1 - x0, "h": y1 - y0}
        print(f"  {name}: ({x0},{y0}) {x1-x0}×{y1-y0}")

    # 底图：五官区域用拟合肤色替换，边界羽化
    feather = Image.fromarray((union * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(2.0))
    alpha = np.asarray(feather, dtype=np.float32)[:, :, None] / 255.0
    base_rgb = (rgb * (1 - alpha) + skin.astype(np.float32) * alpha).astype(np.uint8)
    base = Image.fromarray(base_rgb, "RGB")
    base.putalpha(im.getchannel("A"))
    base.save(out / "base.png")

    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"分层完成：{out}（{w}×{h}）")


if __name__ == "__main__":
    main()
