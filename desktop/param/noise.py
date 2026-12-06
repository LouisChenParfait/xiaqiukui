"""Simplex 噪声（numpy 向量化，固定种子可复现）。

用途：**只**给次要部分加质感——

  - 呼吸：胸腔起伏的微抖动
  - 头发/围巾的轻微摆动
  - 脸色的斑驳（避免大面积纯色显得死板）

可读性优先：噪声**不能**糊在眼睛、嘴这些高可读特征上，
否则表情就认不出来了。

固定种子 -> 同一 PAD 输入下渲染结果一致（验收要求）。
"""

from __future__ import annotations

import numpy as np

_GRAD2 = np.array([[1, 1], [-1, 1], [1, -1], [-1, -1],
                   [1, 0], [-1, 0], [0, 1], [0, -1]], dtype=np.float64)

_F2 = 0.5 * (np.sqrt(3.0) - 1.0)
_G2 = (3.0 - np.sqrt(3.0)) / 6.0


def _perm(seed: int) -> np.ndarray:
    """种子 -> 置换表（512 长，索引掩到 0..255）。"""
    rng = np.random.default_rng(int(seed) & 0x7FFFFFFF)
    p = rng.permutation(256).astype(np.int32)
    return np.concatenate([p, p])


def _grad(idx: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    g = _GRAD2[idx & 7]
    return g[..., 0] * x + g[..., 1] * y


def simplex2d(x, y, seed: int = 0) -> np.ndarray:
    """2D simplex 噪声，返回大致 -1..1 的数组。x/y 可以是标量或数组。"""
    p = _perm(seed)
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    scalar = (x.ndim == 0 and y.ndim == 0)
    x = np.atleast_1d(x)
    y = np.atleast_1d(y)
    x, y = np.broadcast_arrays(x, y)

    s = (x + y) * _F2
    i = np.floor(x + s).astype(np.int64)
    j = np.floor(y + s).astype(np.int64)
    t = (i + j) * _G2
    x0 = x - (i - t)
    y0 = y - (j - t)

    i1 = (x0 > y0).astype(np.int64)
    j1 = 1 - i1
    x1 = x0 - i1 + _G2
    y1 = y0 - j1 + _G2
    x2 = x0 - 1.0 + 2.0 * _G2
    y2 = y0 - 1.0 + 2.0 * _G2

    ii = i & 255
    jj = j & 255
    gi0 = p[ii + p[jj]]
    gi1 = p[ii + i1 + p[(jj + j1) & 255]]
    gi2 = p[ii + 1 + p[(jj + 1) & 255]]

    n0 = _grad(gi0, x0, y0)
    n1 = _grad(gi1, x1, y1)
    n2 = _grad(gi2, x2, y2)

    def _corner(t: float, n: np.ndarray) -> np.ndarray:
        # 传进来的 t 已经是 r^2（x^2+y^2）。
        # 标准 simplex：t0 = 0.5 - r^2，贡献是 t0^4 * (g·x)。
        # 之前写成 0.5 - t*t 且只平方两次，幅度会大十几倍，
        # 呼吸变成抽搐、碎发直接飞出脑袋外。
        tt = np.clip(0.5 - t, 0.0, None)
        tt2 = tt * tt
        return tt2 * tt2 * n

    v = (70.0 * (_corner(x0 * x0 + y0 * y0, n0)
                 + _corner(x1 * x1 + y1 * y1, n1)
                 + _corner(x2 * x2 + y2 * y2, n2)))
    if scalar:
        return float(v[0])
    return v


def fbm2d(x, y, seed: int = 0, octaves: int = 3,
          lacunarity: float = 2.0, gain: float = 0.5) -> np.ndarray:
    """分形叠加（多倍频），更像自然纹理。"""
    total = np.zeros_like(np.asarray(x, dtype=np.float64), dtype=np.float64)
    amp = 1.0
    norm = 0.0
    freq = 1.0
    for o in range(max(1, octaves)):
        total = total + amp * np.asarray(simplex2d(np.asarray(x) * freq,
                                                 np.asarray(y) * freq,
                                                 seed + o * 101), dtype=np.float64)
        norm += amp
        amp *= gain
        freq *= lacunarity
    return total / max(norm, 1e-9)


__all__ = ["simplex2d", "fbm2d"]
