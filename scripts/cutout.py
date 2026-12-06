"""把白底手绘立绘抠成透明底 PNG。

思路：白色 mask 做连通域标记，只把与图像边缘连通的白区设为透明；
眼镜内部被黑框封闭的白色不会被抠掉。边缘做 1px 羽化。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

THRESHOLD = 232  # 通道值全部 >= 此值视为白


def cutout(src: str, dst: str, threshold: int = THRESHOLD) -> None:
    im = Image.open(src).convert("RGBA")
    rgb = np.array(im)[:, :, :3]
    h, w = rgb.shape[:2]

    # 有些图四角带淡灰绿角标/旧纸纹理，需要放宽阈值才能从边缘连通域抠干净
    white = np.all(rgb >= threshold, axis=2)
    labels, n = ndimage.label(white)
    edge = set(np.unique(labels[0, :])) | set(np.unique(labels[-1, :])) \
        | set(np.unique(labels[:, 0])) | set(np.unique(labels[:, -1]))
    edge.discard(0)
    bg = np.isin(labels, list(edge)) if edge else np.zeros_like(white)

    alpha = np.where(bg, 0, 255).astype(np.uint8)

    # 羽化：背景边界外一圈半透明，避免锯齿
    inner = ndimage.binary_erosion(~bg, iterations=1)
    boundary = (~bg) & (~inner)
    alpha[boundary] = 128

    out = np.array(im)
    out[:, :, 3] = alpha
    result = Image.fromarray(out, "RGBA")

    # 裁掉透明边
    ys, xs = np.where(alpha > 0)
    if len(xs):
        pad = 8
        x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad + 1, w)
        y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad + 1, h)
        result = result.crop((x0, y0, x1, y1))

    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    result.save(dst)
    print(f"抠图完成：{dst} ({result.width}×{result.height})")


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4):
        raise SystemExit("用法: cutout.py <输入图> <输出PNG> [白底阈值,默认232]")
    cutout(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) == 4 else THRESHOLD)
