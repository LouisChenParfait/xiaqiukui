"""头部图层：后发壳 / 脸 / 刘海 / 两侧发丝 / 呆毛 / 花饰。

造型照参考图反推：短鲍伯头 + 中分尖刘海 + 两侧长发丝 + 一根向左勾的
呆毛 + 右侧小红花。

头发拆成三个部件，各有各的用处：
    后发壳（Z 序第 1 层，脸后面）：撑出头的体积，带径向渐变；
    刘海（头部层内、脸之上）：用一串「发尖」拼出尖尖的分缝感；
    两侧发丝：把脸框起来（参考图里头发压在脸颊两侧）。
"""

from __future__ import annotations

import math

from .geometry import (CX, FACE_CY, FACE_RX, FACE_RY, FLOWER_X, FLOWER_Y,
                       HAIR_HW, HAIR_TIP, HAIR_TOP)
from .palette import KAPPA, Palette, Path2D, brush, mix, pen, shade

# 刘海的发尖序列：(相对中线的横偏移, 发尖 y)。从左往右。
# 中间最低（压到眼睛上沿），两侧收上去。
FRINGE = [(-74, 98), (-58, 118), (-42, 132), (-24, 128), (-4, 137),
          (14, 129), (32, 134), (50, 124), (64, 110), (74, 96)]


def draw_back_hair(p, T, P, sway: float = 0.0) -> None:
    """后发壳：一个大圆润的发型外壳，画在脸后面。

    sway : 头发被甩动的横向偏移（像素），由物理层给。
    """
    s = float(sway)
    path = Path2D()
    path.move_to(*T(CX - 92 + s * 0.4, 192))
    path.cubic_to(*T(CX - 106 + s * 0.6, 146), *T(CX - 104 + s * 0.6, 92),
                  *T(CX - 88 + s * 0.5, 56))
    path.cubic_to(*T(CX - 78 + s * 0.4, 26), *T(CX - 40, HAIR_TOP),
                  *T(CX, HAIR_TOP + 1))
    path.cubic_to(*T(CX + 40, HAIR_TOP + 1), *T(CX + 78 + s * 0.3, 26),
                  *T(CX + 88 + s * 0.4, 56))
    path.cubic_to(*T(CX + 104 + s * 0.5, 92), *T(CX + 106 + s * 0.5, 146),
                  *T(CX + 92 + s * 0.4, 192))
    path.cubic_to(*T(CX + 62, 170), *T(CX - 62, 170),
                  *T(CX - 92 + s * 0.4, 192))
    path.close()
    # 光从右上来：圆心放在右上角，内亮外暗
    p.grad(path, P.hair_light, P.hair_deep, cx=CX + 30, cy=56, r=135,
           gamma=1.15, outline=P.line, w=3.0)

    # 发丝纹理：几条顺着发型走的浅色带
    for i, (ox, oy, ln, al) in enumerate((
            (-66, 58, 78, 0.45), (-38, 42, 100, 0.38), (-6, 36, 104, 0.32),
            (26, 38, 96, 0.28), (56, 50, 74, 0.26))):
        st = Path2D()
        st.move_to(*T(CX + ox, oy))
        st.cubic_to(*T(CX + ox - 10, oy + ln * 0.45),
                    *T(CX + ox + 6, oy + ln * 0.75),
                    *T(CX + ox - 4, oy + ln))
        st.cubic_to(*T(CX + ox + 12, oy + ln * 0.72),
                    *T(CX + ox - 2, oy + ln * 0.42),
                    *T(CX + ox + 7, oy))
        st.close()
        p.fill(st, P.hair_hi, alpha=al)


def draw_head(p, T, P, *, tilt: float = 0.0) -> None:
    """头部：耳朵 + 脸 + 刘海 + 两侧发丝 + 呆毛 + 花饰。

    脸用径向渐变做出体积感：光从右上来，左下偏暗。
    """
    # ---- 耳朵（先画，脸压在上面）
    for side in (-1, 1):
        ear = Path2D().ellipse(CX + side * 66, 150, 10, 14, 0)
        p.fill(ear, P.skin, outline=P.line, w=2.2)
        inner = Path2D().ellipse(CX + side * 66, 151, 5, 8, 0)
        p.fill(inner, P.skin_shadow, alpha=0.75)

    # ---- 脸（圆额 + 收下巴，不是纯椭圆）
    face = Path2D()
    face.move_to(*T(CX, FACE_CY - FACE_RY))
    face.cubic_to(*T(CX + 46, FACE_CY - FACE_RY), *T(CX + FACE_RX, FACE_CY - 24),
                  *T(CX + FACE_RX, FACE_CY + 6))
    face.cubic_to(*T(CX + FACE_RX, FACE_CY + 36), *T(CX + 32, FACE_CY + FACE_RY),
                  *T(CX, FACE_CY + FACE_RY))
    face.cubic_to(*T(CX - 32, FACE_CY + FACE_RY), *T(CX - FACE_RX, FACE_CY + 36),
                  *T(CX - FACE_RX, FACE_CY + 6))
    face.cubic_to(*T(CX - FACE_RX, FACE_CY - 24), *T(CX - 46, FACE_CY - FACE_RY),
                  *T(CX, FACE_CY - FACE_RY))
    face.close()
    p.grad(face, P.skin_light, P.skin_shadow, cx=CX + 28, cy=FACE_CY - 28,
           r=118, gamma=1.3, outline=P.line, w=3.0)

    # ---- 刘海
    p.grad(_fringe_path(T), P.hair_light, P.hair_deep, cx=CX + 24, cy=44,
           r=120, gamma=1.2, outline=P.line, w=2.8)
    # 刘海高光带
    hi = Path2D()
    hi.move_to(*T(CX - 50, 62))
    hi.cubic_to(*T(CX - 20, 44), *T(CX + 26, 44), *T(CX + 52, 60))
    hi.cubic_to(*T(CX + 26, 52), *T(CX - 20, 52), *T(CX - 50, 62))
    hi.close()
    p.fill(hi, P.hair_hi, alpha=0.42)

    # ---- 两侧发丝（压在脸颊两侧）
    for side in (-1, 1):
        p.grad(_lock_path(T, side), P.hair_light, P.hair_deep,
               cx=CX + side * 76, cy=100, r=90, gamma=1.25,
               outline=P.line, w=2.6)

    # ---- 呆毛（随身体惯性摆动）
    p.grad(_ahoge_path(T, tilt), P.hair_light, P.hair_deep,
           cx=CX + 8, cy=18, r=48, gamma=1.2, outline=P.line, w=2.4)

    # ---- 右侧小红花
    draw_flower(p, T, P, FLOWER_X, FLOWER_Y)


def _fringe_path(T) -> Path2D:
    """刘海：顶部发壳 + 一串尖尖的发尖。"""
    p = Path2D()
    p.move_to(*T(CX - 74, 98))
    p.cubic_to(*T(CX - 88, 44), *T(CX - 42, HAIR_TOP + 2), *T(CX, HAIR_TOP + 3))
    p.cubic_to(*T(CX + 42, HAIR_TOP + 2), *T(CX + 88, 44), *T(CX + 74, 96))
    # 发尖边界：从右往左，每两个发尖之间用一条上拱的曲线分开
    for i in range(len(FRINGE) - 1, 0, -1):
        x0, y0 = FRINGE[i]
        x1, y1 = FRINGE[i - 1]
        lift = min(y0, y1) - 13.0
        p.cubic_to(*T(CX + x0 + (x1 - x0) * 0.28, lift),
                   *T(CX + x0 + (x1 - x0) * 0.72, lift),
                   *T(CX + x1, y1))
    p.close()
    return p


def _lock_path(T, side: int) -> Path2D:
    """一侧的长发丝：外缘垂下来到发尖，内缘贴着脸颊往上收。"""
    s = float(side)
    p = Path2D()
    p.move_to(*T(CX + s * 72, 72))
    p.cubic_to(*T(CX + s * 94, 90), *T(CX + s * 98, 130),
               *T(CX + s * 90, 162))
    p.cubic_to(*T(CX + s * 86, 182), *T(CX + s * 76, 196),
               *T(CX + s * 67, 203))
    p.cubic_to(*T(CX + s * 74, 180), *T(CX + s * 72, 148),
               *T(CX + s * 61, 118))
    p.cubic_to(*T(CX + s * 55, 98), *T(CX + s * 62, 82),
               *T(CX + s * 72, 72))
    p.close()
    return p


def _ahoge_path(T, tilt: float = 0.0) -> Path2D:
    """呆毛：从头顶长出来、向左勾一个弯（参考图那根翘毛）。"""
    b = float(tilt) * 150.0
    p = Path2D()
    p.move_to(*T(CX - 12, 34))
    p.cubic_to(*T(CX - 3, 14), *T(CX + 20, 2), *T(CX + 34 + b, 10))
    p.cubic_to(*T(CX + 43 + b, 26), *T(CX + 30 + b, 38), *T(CX + 16, 37))
    p.cubic_to(*T(CX + 28, 20), *T(CX + 7, 17), *T(CX - 2, 24))
    p.cubic_to(*T(CX - 6, 28), *T(CX - 9, 31), *T(CX - 12, 34))
    p.close()
    return p


def draw_flower(p, T, P, cx, cy) -> None:
    """小红花发饰：5 片花瓣 + 花心 + 一朵小副花。"""
    for i in range(5):
        a = -math.pi / 2 + i * 2 * math.pi / 5
        px = cx + math.cos(a) * 9.5
        py = cy + math.sin(a) * 9.5
        pet = Path2D().ellipse(px, py, 6.8, 6.4, 0)
        p.fill(pet, P.flower_red, outline=P.line, w=1.8)
    core = Path2D().ellipse(cx, cy, 4.6, 4.6, 0)
    p.fill(core, P.flower_yellow, outline=P.line, w=1.5)
    # 副花（小一点，歪在下面）
    sx, sy = cx - 9, cy + 10
    for i in range(5):
        a = i * 2 * math.pi / 5
        px = sx + math.cos(a) * 5.5
        py = sy + math.sin(a) * 5.5
        pet = Path2D().ellipse(px, py, 4.0, 3.8, 0)
        p.fill(pet, P.flower_red, outline=P.line, w=1.4)
    p.fill(Path2D().ellipse(sx, sy, 2.6, 2.6, 0), P.flower_yellow)


__all__ = ["draw_back_hair", "draw_head", "draw_flower", "FRINGE"]
