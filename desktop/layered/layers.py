"""躯干图层：毛衣 / 百褶裙 / 腿 / 袜 / 鞋 + 手臂 + 围巾。

围巾垂尾用 Verlet 质点链画：每个质点画一段梯形，越往下越窄，
链本身在物理层（physics.py）里被身体位移拖着走。
"""

from __future__ import annotations

import math

from .geometry import (BODY_BOT, BODY_HW, BODY_TOP, CX, FOOT_Y, KNEE_Y,
                       LEG_HW, LEG_TOP, NECK_Y, SCARF_BOT, SCARF_TOP,
                       SHOE_TOP, SHOULDER_Y, SOCK_BOT, SOCK_TOP, SKIRT_BOT,
                       SKIRT_HW, SKIRT_TOP)
from .palette import KAPPA, Palette, Path2D, brush, mix, pen, shade


def draw_body(p, T, P) -> None:
    """躯干：腿 + 白袜 + 棕靴 + 百褶裙 + 毛衣。"""
    # ---- 腿（皮肤）
    for side in (-1, 1):
        lx = CX + side * 20
        leg = Path2D()
        leg.move_to(*T(lx - LEG_HW, LEG_TOP))
        leg.line_to(*T(lx + LEG_HW, LEG_TOP))
        leg.cubic_to(*T(lx + LEG_HW - 0.5, 348), *T(lx + LEG_HW - 1.2, 362),
                     *T(lx + LEG_HW - 1.5, KNEE_Y))
        leg.line_to(*T(lx - LEG_HW + 1.5, KNEE_Y))
        leg.cubic_to(*T(lx - LEG_HW + 1.2, 362), *T(lx - LEG_HW + 0.5, 348),
                     *T(lx - LEG_HW, LEG_TOP))
        leg.close()
        p.fill(leg, P.skin, outline=P.line, w=2.4)

    # ---- 白袜
    for side in (-1, 1):
        lx = CX + side * 20
        sock = Path2D()
        sock.move_to(*T(lx - LEG_HW + 0.5, SOCK_TOP))
        sock.line_to(*T(lx + LEG_HW - 0.5, SOCK_TOP))
        sock.line_to(*T(lx + LEG_HW - 0.8, SOCK_BOT - 4))
        sock.cubic_to(*T(lx + LEG_HW - 1.0, SOCK_BOT + 3),
                      *T(lx - LEG_HW + 1.0, SOCK_BOT + 3),
                      *T(lx - LEG_HW + 0.8, SOCK_BOT - 4))
        sock.close()
        p.grad(sock, P.sock, P.sock_band, cx=lx + 6, cy=SOCK_TOP + 8, r=44,
               gamma=1.1, outline=P.line, w=2.4)
        # 袜口蓝边
        band = Path2D()
        band.move_to(*T(lx - LEG_HW + 0.5, SOCK_TOP))
        band.line_to(*T(lx + LEG_HW - 0.5, SOCK_TOP))
        band.line_to(*T(lx + LEG_HW - 0.6, SOCK_TOP + 9))
        band.line_to(*T(lx - LEG_HW + 0.6, SOCK_TOP + 9))
        band.close()
        p.fill(band, P.sock_band)

    # ---- 棕靴
    for side in (-1, 1):
        lx = CX + side * 20
        shoe = Path2D()
        shoe.move_to(*T(lx - 13, SHOE_TOP))
        shoe.line_to(*T(lx + 13, SHOE_TOP))
        shoe.cubic_to(*T(lx + 16, 406), *T(lx + 17, 418), *T(lx + 14, FOOT_Y - 3))
        shoe.line_to(*T(lx - 14, FOOT_Y - 3))
        shoe.cubic_to(*T(lx - 16, 416), *T(lx - 15, 405), *T(lx - 13, SHOE_TOP))
        shoe.close()
        p.grad(shoe, P.shoe_light, P.shoe_dark, cx=lx + 6, cy=SHOE_TOP + 6,
               r=42, gamma=1.2, outline=P.line, w=2.5)
        # 靴面搭扣
        strap = Path2D()
        strap.move_to(*T(lx - 12, SHOE_TOP + 9))
        strap.cubic_to(*T(lx - 4, SHOE_TOP + 4), *T(lx + 4, SHOE_TOP + 4),
                       *T(lx + 12, SHOE_TOP + 8))
        strap.line_to(*T(lx + 12, SHOE_TOP + 12))
        strap.cubic_to(*T(lx + 4, SHOE_TOP + 8), *T(lx - 4, SHOE_TOP + 8),
                       *T(lx - 12, SHOE_TOP + 13))
        strap.close()
        p.fill(strap, P.shoe_dark)
        # 鞋面高光
        p.fill(Path2D().ellipse(lx + 3, SHOE_TOP + 16, 6, 3.4, -0.3),
               P.shoe_light, alpha=0.6)

    # ---- 百褶裙
    skirt = Path2D()
    skirt.move_to(*T(CX - 46, SKIRT_TOP))
    skirt.line_to(*T(CX + 46, SKIRT_TOP))
    skirt.cubic_to(*T(CX + 54, 320), *T(CX + SKIRT_HW, 336),
                   *T(CX + SKIRT_HW, SKIRT_BOT))
    skirt.line_to(*T(CX - SKIRT_HW, SKIRT_BOT))
    skirt.cubic_to(*T(CX - SKIRT_HW, 336), *T(CX - 54, 320),
                   *T(CX - 46, SKIRT_TOP))
    skirt.close()
    p.grad(skirt, P.skirt_light, P.skirt_dark, cx=CX + 18, cy=SKIRT_TOP + 8,
           r=76, gamma=1.15, outline=P.line, w=3.0)
    # 褶子：五条深色竖缝
    for i in (-2, -1, 0, 1, 2):
        x0 = CX + i * 19
        fold = Path2D()
        fold.move_to(*T(x0 - 3.5, SKIRT_TOP + 3))
        fold.cubic_to(*T(x0 - 5, 318), *T(x0 - 6, 334), *T(x0 - 5, SKIRT_BOT - 2))
        fold.line_to(*T(x0 + 1, SKIRT_BOT - 2))
        fold.cubic_to(*T(x0 + 1, 334), *T(x0 + 1, 318), *T(x0 + 1.5, SKIRT_TOP + 3))
        fold.close()
        p.fill(fold, P.skirt_dark, alpha=0.55)
    # 裙腰
    waist = Path2D()
    waist.move_to(*T(CX - 46, SKIRT_TOP))
    waist.line_to(*T(CX + 46, SKIRT_TOP))
    waist.line_to(*T(CX + 47, SKIRT_TOP + 8))
    waist.line_to(*T(CX - 47, SKIRT_TOP + 8))
    waist.close()
    p.fill(waist, P.skirt_dark, alpha=0.5)

    # ---- 毛衣
    torso = Path2D()
    torso.move_to(*T(CX - 40, BODY_TOP))
    torso.cubic_to(*T(CX - 58, 214), *T(CX - BODY_HW, 250),
                   *T(CX - BODY_HW, BODY_BOT - 16))
    torso.cubic_to(*T(CX - BODY_HW, BODY_BOT - 6), *T(CX - 52, BODY_BOT),
                   *T(CX - 44, BODY_BOT))
    torso.line_to(*T(CX + 44, BODY_BOT))
    torso.cubic_to(*T(CX + 52, BODY_BOT), *T(CX + BODY_HW, BODY_BOT - 6),
                   *T(CX + BODY_HW, BODY_BOT - 16))
    torso.cubic_to(*T(CX + BODY_HW, 250), *T(CX + 58, 214),
                   *T(CX + 40, BODY_TOP))
    torso.close()
    p.grad(torso, P.coat_light, P.coat_shade, cx=CX + 22, cy=222, r=104,
           gamma=1.25, outline=P.line, w=3.0)

    # 毛衣下摆罗纹
    hem = Path2D()
    hem.move_to(*T(CX - BODY_HW, BODY_BOT - 17))
    hem.cubic_to(*T(CX - BODY_HW, BODY_BOT - 6), *T(CX - 52, BODY_BOT),
                 *T(CX - 44, BODY_BOT))
    hem.line_to(*T(CX + 44, BODY_BOT))
    hem.cubic_to(*T(CX + 52, BODY_BOT), *T(CX + BODY_HW, BODY_BOT - 6),
                 *T(CX + BODY_HW, BODY_BOT - 17))
    hem.close()
    p.fill(hem, P.coat_rib)
    for i in range(-5, 6):
        x0 = CX + i * 11
        rib = Path2D()
        rib.move_to(*T(x0, BODY_BOT - 15))
        rib.line_to(*T(x0, BODY_BOT - 1))
        p.fill(rib, P.coat_shade, alpha=0.55)


def draw_arm(p, T, P, *, back: bool, swing: float = 0.0) -> None:
    """手臂：蓬起的袖子 + 罗纹袖口 + 手掌。

    back=True 画后臂（在躯干之后、头之前）；front=True 画前臂（最上层）。
    swing 是手臂摆动角（度）。
    """
    side = 1 if back else -1          # 后臂在画面右边
    sx, sy = CX + side * 46, SHOULDER_Y - 2
    ang = math.radians(90 - side * 26.0 + swing * side * 0.6)
    ux, uy = math.cos(ang), math.sin(ang)
    L = 78.0
    wx, wy = sx + ux * L, sy + uy * L

    sleeve = _tube(T, sx, sy, wx, wy, 19.0, 13.5, bulge=1.38, tip=10.0)
    p.grad(sleeve, P.coat_light if not back else P.coat,
           P.coat_shade, cx=sx + side * 14, cy=sy + 10, r=86, gamma=1.25,
           outline=P.line, w=2.8)

    # 袖口罗纹
    cuff = _tube(T, wx - ux * 15, wy - uy * 15, wx + ux * 1.5, wy + uy * 1.5,
                 15.5, 13.5, bulge=1.05, tip=3.0)
    p.fill(cuff, P.coat_rib)

    # 手掌（朝下微微朝外）
    hand = Path2D().ellipse(wx + ux * 11, wy + uy * 11, 10.5, 8.0,
                             ang - math.pi / 2)
    p.grad(hand, P.skin_light, P.skin_shadow,
           cx=wx + ux * 11 + 4, cy=wy + uy * 11 - 4, r=26, gamma=1.2,
           outline=P.line, w=2.2)
    # 手指分缝
    for k in (-1, 0, 1):
        fx = wx + ux * 15 + (uy) * k * 3.4
        fy = wy + uy * 15 - (ux) * k * 3.4
        p.fill(Path2D().ellipse(fx, fy, 1.0, 4.4, ang - math.pi / 2),
               P.skin_shadow, alpha=0.5)


def draw_scarf(p, T, P, *, chain_points=None, chain_tangents=None) -> None:
    """围巾：脖子上绕的一圈 + 一条垂尾（垂尾由 Verlet 链驱动）。"""
    # ---- 环绕脖子的一圈
    wrap = Path2D()
    wrap.move_to(*T(CX - 46, SCARF_TOP))
    wrap.cubic_to(*T(CX - 58, 200), *T(CX - 58, 222), *T(CX - 44, SCARF_BOT))
    wrap.line_to(*T(CX + 44, SCARF_BOT))
    wrap.cubic_to(*T(CX + 58, 222), *T(CX + 58, 200), *T(CX + 46, SCARF_TOP))
    wrap.close()
    p.grad(wrap, P.scarf_light, P.scarf_dark, cx=CX + 22, cy=SCARF_TOP + 8,
           r=76, gamma=1.2, outline=P.line, w=3.0)

    # 缠绕的褶皱：一条斜向的暗带
    fold = Path2D()
    fold.move_to(*T(CX - 44, SCARF_TOP + 2))
    fold.cubic_to(*T(CX - 24, SCARF_TOP + 16), *T(CX + 4, SCARF_TOP + 22),
                  *T(CX + 26, SCARF_TOP + 12))
    fold.cubic_to(*T(CX + 2, SCARF_TOP + 28), *T(CX - 26, SCARF_TOP + 22),
                  *T(CX - 44, SCARF_TOP + 8))
    fold.close()
    p.fill(fold, P.scarf_dark, alpha=0.55)
    # 上面那圈的高光
    hi = Path2D()
    hi.move_to(*T(CX - 40, SCARF_TOP + 3))
    hi.cubic_to(*T(CX - 20, SCARF_TOP + 12), *T(CX + 8, SCARF_TOP + 15),
                *T(CX + 30, SCARF_TOP + 7))
    hi.cubic_to(*T(CX + 6, SCARF_TOP + 21), *T(CX - 22, SCARF_TOP + 18),
                *T(CX - 40, SCARF_TOP + 8))
    hi.close()
    p.fill(hi, P.scarf_light, alpha=0.45)

    # ---- 垂尾（Verlet 驱动，链节点已经是世界坐标）
    # 画成**一整条飘带**：逐段填色但不描边（接缝处不会露出线），
    # 最后再统一画两侧轮廓 —— 否则每段各自描边会变成一串小方块。
    if chain_points and len(chain_points) >= 2:
        n = len(chain_points)
        left, right = [], []
        for i in range(n):
            x, y = chain_points[i]
            if chain_tangents:
                tx, ty = chain_tangents[min(i, len(chain_tangents) - 1)]
            else:
                tx, ty = 0.0, 1.0
            nx, ny = -ty, tx
            w = 19.0 - 4.5 * (i / max(1, n - 1))
            left.append((x + nx * w, y + ny * w))
            right.append((x - nx * w, y - ny * w))

        # 尾端圆头
        ex, ey = chain_points[-1]
        tx, ty = chain_tangents[-1] if chain_tangents else (0.0, 1.0)
        p.fill(Path2D().ellipse(ex + tx * 3.0, ey + ty * 3.0, 12.5, 12.5, 0),
               P.scarf_dark)

        # 主体
        for i in range(n - 1):
            seg = Path2D()
            seg.move_to(*left[i])
            seg.line_to(*left[i + 1])
            seg.line_to(*right[i + 1])
            seg.line_to(*right[i])
            seg.close()
            p.fill(seg, mix(P.scarf, P.scarf_dark,
                            0.22 * i / max(1, n - 2)))
        # 两侧轮廓
        edge = Path2D()
        edge.move_to(*left[0])
        for pt in left[1:]:
            edge.line_to(*pt)
        p.fill(edge, None, outline=P.line, w=2.4)
        edge = Path2D()
        edge.move_to(*right[0])
        for pt in right[1:]:
            edge.line_to(*pt)
        p.fill(edge, None, outline=P.line, w=2.4)
        # 飘带上的一道折痕
        fold = Path2D()
        fold.move_to(*left[0])
        for pt in left[1:2]:
            fold.line_to(*pt)
        p.fill(fold, None, outline=P.scarf_dark, w=2.0)


def _tube(T, sx, sy, wx, wy, w0, w1, bulge: float = 1.2,
          tip: float = 8.0) -> Path2D:
    """从 (sx,sy) 到 (wx,wy) 画一根由宽 w0 收到 w1 的圆头管子（袖子）。"""
    dx, dy = wx - sx, wy - sy
    L = math.hypot(dx, dy) or 1.0
    ux, uy = dx / L, dy / L
    nx, ny = -uy, ux
    mx, my = (sx + wx) * 0.5, (sy + wy) * 0.5
    bm = (w0 + w1) * 0.5 * bulge
    p = Path2D()
    p.move_to(*T(sx + nx * w0, sy + ny * w0))
    p.cubic_to(*T(mx + nx * bm + ux * L * 0.20, my + ny * bm + uy * L * 0.20),
               *T(wx + nx * w1 * 0.62, wy + ny * w1 * 0.62),
               *T(wx + nx * w1, wy + ny * w1))
    p.cubic_to(*T(wx + nx * w1 * 0.40 + ux * tip,
                  wy + ny * w1 * 0.40 + uy * tip),
               *T(wx - nx * w1 * 0.40 + ux * tip,
                  wy - ny * w1 * 0.40 + uy * tip),
               *T(wx - nx * w1, wy - ny * w1))
    p.cubic_to(*T(mx - nx * bm + ux * L * 0.20, my - ny * bm + uy * L * 0.20),
               *T(sx - nx * w0 * 0.62, sy - ny * w0 * 0.62),
               *T(sx - nx * w0, sy - ny * w0))
    p.close()
    return p


__all__ = ["draw_body", "draw_arm", "draw_scarf"]
