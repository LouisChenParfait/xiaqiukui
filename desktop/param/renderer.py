"""参数化渲染器：PAD -> 画面。

接口和原来的精灵表渲染器完全一致（render(t, st) -> PIL.Image），
所以桌宠窗口可以随时在两版之间切换。

三层结构：

  1. 情绪层（PAD）：状态 -> PAD 目标值 -> 弹簧积分 -> 当前 PAD。
     目标值突变时画面有过冲、回弹，不跳帧。
  2. 物理层（二级运动）：头发、围巾、身体跟手臂，
     用弹簧链让大动作之后还会晃。
  3. 质感层：simplex 噪声只加在呼吸起伏、头发摆动、脸色斑驳上，
     **绝不糊在眼睛和嘴上**（可读性优先）。

表情怎么画出来
  脸的所有部件都用**头部局部坐标** + 头倾角 tilt：
  头一歪，眼、眉、嘴一起歪。这是最便宜也最有效的情绪信号。
  - 眉：用 inner / outer 两端的独立抬落，不写「角度 x side」
    （左右镜像翻车过一次，见 character.py 的注释）。
  - 眼：睁大 / 眯成月牙 / 垂下 三种形态按连续量混合。
  - 嘴：一条「缎带」——上沿是弧线，下沿平移一个开口高度，
    所以闭嘴时它就是一条弯弯的线，张嘴时变成口腔 + 舌头。

可复现（验收要求）：给定同一 PAD + 同一随机种子 + 同一时刻，
渲染结果一致。所以 render_static() 是**纯函数**。
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .character import BODY_Y, CX, HEAD_Y, Palette, Rig
from .noise import simplex2d
from .pad import PAD, pad_for_state
from .sdf import (Capsule, Circle, Ellipse, RotEllipse, RoundBox, composite,
                  field_of)
from .spring import Spring, SpringChain


def _rot(px: float, py: float, deg: float) -> tuple[float, float]:
    """绕原点旋转（度）。屏幕坐标 y 向下，正角度 = 顺时针。"""
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return (px * c - py * s, px * s + py * c)


def _arc(cx: float, cy: float, half_w: float, curve: float,
         n: int = 9) -> list[tuple[float, float]]:
    """采样一条抛物线弧。

    curve > 0：中间低、两头高（U 形 = 嘴角上扬的笑）
    curve < 0：中间高、两头低（∩ 形 = 眯眼月牙）
    """
    pts = []
    for i in range(n):
        t = -1.0 + 2.0 * i / max(1, n - 1)
        pts.append((cx + half_w * t, cy + curve * (1.0 - t * t)))
    return pts


def _stroke(pts, r: float = 1.9, k: float = 1.2):
    """把一串点变成一条连续的粗线（每点一个圆，smooth-min 融起来）。"""
    shapes = [Circle(x, y, r) for (x, y) in pts]
    return field_of(shapes, k=k)


def _band(pts, thickness: float, r: float = 1.4, k: float = 1.0):
    """把一条弧线变成一条有厚度的「带子」（口腔、眯眼都靠它）。"""
    shapes = [Capsule(x, y, x, y + thickness, r) for (x, y) in pts]
    return field_of(shapes, k=k)


def _heart(d, x, y, size, color, alpha=255) -> None:
    """画一颗心（摸头的时候冒出来）。"""
    r = size / 2.0
    d.ellipse((x - r, y - r, x, y), fill=color + (alpha,))
    d.ellipse((x, y - r, x + r * 2 - r, y), fill=color + (alpha,))
    d.polygon([(x - r, y - r * 0.2), (x + r, y - r * 0.2), (x, y + r * 1.6)],
              fill=color + (alpha,))


def _load_font(size: int):
    for path in ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/msyhbd.ttc",
                 "C:/Windows/Fonts/simhei.ttf"):
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    try:
        return ImageFont.load_default()
    except Exception:
        return None


class ParamRenderer:
    """参数化渲染器。"""

    def __init__(self, width: int = 340, height: int = 450, seed: int = 42):
        self.width = int(width)
        self.height = int(height)
        self.seed = int(seed)
        self.started = time.time()

        # 情绪层：三个轴各自一根弹簧
        self.sp_pleasure = Spring(0.0, freq=1.7, damping=0.55)
        self.sp_arousal = Spring(0.0, freq=2.3, damping=0.50)
        self.sp_dominance = Spring(0.0, freq=1.9, damping=0.55)
        self.pad_target = PAD()

        # 物理层：二级运动
        self.hair_chain = SpringChain(3, freq=2.6, damping=0.34)
        self.scarf_chain = SpringChain(3, freq=2.1, damping=0.30)
        self.body_bob = Spring(0.0, freq=2.4, damping=0.40)
        self.squash = Spring(0.0, freq=3.4, damping=0.32)

        # 视线：连续角度（替代 16 向图集）
        self.gaze_angle = Spring(0.0, freq=3.0, damping=0.60)
        self.gaze_amount = Spring(0.0, freq=2.6, damping=0.60)
        self.mouth = Spring(0.0, freq=7.0, damping=0.45)
        self.blink = Spring(1.0, freq=9.0, damping=0.85)

        self._last_t = None
        self._last_state = ""
        self._blink_at = 0.0      # 眨眼倒计时（>0 表示正在闭眼）
        self._blink_phase = 0.0
        self.bubble_font = _load_font(14)
        self.bubble_font_big = _load_font(18)

    # ------------------------------------------------------------ 情绪
    def set_state(self, state) -> None:
        """设置 agent 状态（idle/waiting/running/review/failed）。"""
        self.pad_target = pad_for_state(state)

    def _pad(self) -> PAD:
        """当前情绪（夹在合理范围内，弹簧再怎么抖也炸不了画面）。"""
        cl = lambda v: max(-1.5, min(1.5, float(v)))
        return PAD(cl(self.sp_pleasure.value), cl(self.sp_arousal.value),
                   cl(self.sp_dominance.value))

    def _step_physics(self, dt: float, st) -> None:
        """推进所有弹簧。目标值来自当前状态 + 局部刺激。"""
        tgt = self.pad_target
        now = time.time()
        talking = bool(getattr(st, "talking", False))
        level = float(getattr(st, "level_s", 0.0) or 0.0)

        extra_p = 0.0
        extra_a = 0.0
        if talking:
            extra_p += 0.10
            extra_a += 0.22
        if now < float(getattr(st, "pet_until", 0.0) or 0.0):
            extra_p += 0.45
            extra_a += 0.30
        if now < float(getattr(st, "typing_until", 0.0) or 0.0):
            extra_a += 0.12

        self.sp_pleasure.to(tgt.pleasure + extra_p)
        self.sp_arousal.to(tgt.arousal + extra_a)
        self.sp_dominance.to(tgt.dominance)
        self.sp_pleasure.step(dt)
        self.sp_arousal.step(dt)
        self.sp_dominance.step(dt)

        # 二级运动：身体上下 + 挤压拉伸
        self.body_bob.to(3.0 * self.sp_arousal.value + 2.0 * self.sp_pleasure.value)
        self.body_bob.step(dt)
        self.squash.to(0.5 * abs(self.sp_arousal.velocity) * 0.05)
        self.squash.step(dt)

        # 头发/围巾跟身体：延迟一环 -> 甩动
        self.hair_chain.drive(-self.sp_arousal.velocity * 0.9)
        self.hair_chain.step(dt)
        self.scarf_chain.drive(self.sp_arousal.velocity * 1.1)
        self.scarf_chain.step(dt)

        # 视线：连续角度
        gx, gy = getattr(st, "gaze", (0.0, 0.0))
        ang = math.atan2(float(gy), float(gx)) if (abs(gx) + abs(gy)) > 1e-6 else 0.0
        amt = min(1.0, (abs(gx) + abs(gy)) / 4.0)
        self.gaze_angle.to(ang)
        self.gaze_amount.to(amt)
        self.gaze_angle.step(dt)
        self.gaze_amount.step(dt)

        # 嘴：说话音量驱动
        self.mouth.to(min(1.0, level * 3.2) if talking else 0.0)
        self.mouth.step(dt)

        # 眨眼：定时 + 激活度高时更频繁
        self._blink_phase += dt
        period = max(2.2, 4.8 - 2.2 * max(0.0, self.sp_arousal.value))
        if self._blink_phase > period:
            self._blink_phase = 0.0
            self._blink_at = 0.16
        if self._blink_at > 0:
            self._blink_at -= dt
            self.blink.to(0.06)
        else:
            self.blink.to(1.0)
        self.blink.step(dt)

    # ------------------------------------------------------------ 绘制
    def _draw_character(self, canvas, rig: Rig, elapsed: float) -> None:
        """把角色画到画布上。"""
        # 呼吸 + 噪声抖动（只作用在整体起伏，不糊五官）
        noise = float(simplex2d(elapsed * 0.7, 3.1, seed=self.seed))
        breath = math.sin(elapsed * 2.0 * math.pi / 3.4) * (1.6 + 1.2 * rig.pad.arousal)
        bob = self.body_bob.value + breath + noise * 0.8

        # 挤压拉伸：竖直速度大 -> 纵向拉长、横向压扁
        sq = max(-0.25, min(0.25, self.squash.value))
        hair_swing = self.hair_chain.springs[-1].value * 0.6 if self.hair_chain.n else 0.0
        scarf_swing = self.scarf_chain.springs[-1].value * 0.8 if self.scarf_chain.n else 0.0

        tilt = rig.head_tilt
        hx = CX + rig.head_dx + hair_swing * 0.5
        hy = HEAD_Y + rig.head_dy + bob * 0.35
        hr = rig.head_r * (1.0 - sq * 0.5)
        hr_y = rig.head_r * (1.0 + sq * 0.5)

        def F(lx: float, ly: float) -> tuple[float, float]:
            """头部局部坐标 -> 世界坐标（跟着头倾角一起转）。"""
            rx, ry = _rot(lx, ly, tilt)
            return (hx + rx, hy + ry)

        # ---- 腿 + 鞋 ----
        body_cx = CX + rig.lean * 0.5
        body_y = BODY_Y + rig.body_dy + bob
        leg_y = body_y + rig.body_hh - 6
        for side in (-1, 1):
            lx = CX + side * 13.0 * rig.leg_spread
            composite(canvas, field_of([Capsule(lx, leg_y, lx + side * 2.0,
                                          leg_y + 40.0, 8.5)], k=6.0),
                      Palette.sock, feather=1.0)
            composite(canvas, field_of([RoundBox(lx + side * 2.0 + 3.0,
                                          leg_y + 48.0, 12.0, 7.0, 5.0)], k=4.0),
                      Palette.shoe, feather=1.0)

        # ---- 手臂（先画，露在身体轮廓外面才看得见）----
        # 正角度 = 向内收；负 = 向外甩
        sh_y = body_y - rig.body_hh + 14 - rig.shoulder_drop
        hands = []
        for side in (-1, 1):
            sx = body_cx + side * (rig.body_hw - 4)
            ex, ey = _rot(side * 26.0, 80.0 + rig.arm_rest,
                           -rig.arm_swing * side)
            composite(canvas, field_of([Capsule(sx, sh_y, sx + ex, sh_y + ey, 8.5)],
                                          k=10.0),
                      Palette.coat_arm, feather=1.0)
            hands.append((sx + ex, sh_y + ey))

        # ---- 身体 ----
        composite(canvas, field_of([RoundBox(body_cx, body_y, rig.body_hw,
                                          rig.body_hh * (1.0 + sq * 0.5), 26.0)],
                                         k=rig.k_body),
                  Palette.coat, feather=1.0)
        composite(canvas, field_of([RoundBox(body_cx, body_y + rig.body_hh - 12,
                                          rig.body_hw - 4, 12.0, 10.0)], k=8.0),
                  Palette.coat_shade, alpha=0.55, feather=1.0)

        # ---- 手（画在身体之上）----
        for (hx_, hy_) in hands:
            composite(canvas, field_of([Circle(hx_, hy_, 7.0)], k=4.0),
                      Palette.skin, feather=1.0)

        # ---- 围巾 ----
        sc_y = body_y - rig.body_hh + 6
        composite(canvas, field_of([Capsule(body_cx - 26, sc_y, body_cx + 26,
                                          sc_y + 2, 11.0)], k=12.0),
                  Palette.scarf, feather=1.0)
        composite(canvas, field_of([Capsule(body_cx + 12, sc_y + 6,
                                          body_cx + 20 + scarf_swing * 1.5,
                                          sc_y + 40, 8.0)], k=8.0),
                  Palette.scarf_dark, feather=1.0)

        # ---- 后发（在脸后面，先画）----
        # j0/j1 来自种子场：换个种子，发际线的宽窄和碎发位置就变。
        j0 = float(simplex2d(0.5, 2.5, seed=self.seed))
        j1 = float(simplex2d(4.5, 8.5, seed=self.seed))
        bh = F(0.0, -8.0)
        composite(canvas, field_of([RotEllipse(bh[0], bh[1],
                                          hr * (1.03 + 0.05 * j0),
                                          hr_y * (1.03 + 0.04 * j1), tilt)],
                                         k=rig.k_head),
                  Palette.hair, feather=1.0)
        # 两侧的鬓发：贴着脸的两条，不挡五官
        for side in (-1, 1):
            p0 = F(side * hr * 0.86, -18.0)
            p1 = F(side * hr * 0.80, hr * 0.38)
            composite(canvas, field_of([Capsule(p0[0], p0[1], p1[0], p1[1], 9.0)],
                                          k=8.0),
                      Palette.hair, feather=1.0)

        # ---- 头（椭圆 + 下颌胶囊，smooth-min 融成脸）----
        jaw0 = F(0.0, hr_y * 0.40)
        jaw1 = F(0.0, hr_y * 0.58)
        head_field = field_of([RotEllipse(hx, hy, hr * 0.99, hr_y, tilt),
                               Capsule(jaw0[0], jaw0[1], jaw1[0], jaw1[1], hr * 0.54)],
                               k=rig.k_head)
        composite(canvas, head_field, Palette.skin, feather=1.0)

        # =============================================== 眼睛
        blink = max(0.0, min(1.0, self.blink.value))
        open_h = max(0.0, min(1.6, rig.eye_open * (1.0 - 0.35 * rig.eye_droop) * blink))
        squint = max(0.0, min(1.0, rig.eye_squint * blink))
        eff_ry = max(1.0, min(20.0,
                                rig.eye_r * open_h * (1.0 - 0.72 * squint)))
        bow = squint * (0.50 * rig.eye_r + 0.60 * eff_ry)
        droop_dy = rig.eye_droop * 4.0

        gaze_off_x = math.cos(self.gaze_angle.value) * self.gaze_amount.value * 4.2
        gaze_off_y = math.sin(self.gaze_angle.value) * self.gaze_amount.value * 3.0

        for side in (-1, 1):
            ex, ey = F(side * rig.eye_dx, rig.eye_ly + droop_dy)
            eye_ell = Ellipse(ex, ey, rig.eye_r, eff_ry)

            # 眼白：睁眼是椭圆，眯眼时淡出、换成月牙弧
            if squint < 0.995:
                composite(canvas, field_of([eye_ell], k=2.0), Palette.eye_white,
                          alpha=1.0 - squint, feather=1.0)
                if squint < 0.5:
                    pr = rig.pupil_r * min(1.0, max(0.35, open_h))
                    px = ex + gaze_off_x
                    py = ey + gaze_off_y + droop_dy * 0.4
                    iris_field = field_of([Circle(px, py, pr)], k=2.0)
                    iris_field.intersect(eye_ell, k=1.0)
                    composite(canvas, iris_field, Palette.iris,
                              alpha=1.0 - squint, feather=1.0)
                    composite(canvas, field_of([Circle(px - pr * 0.32,
                                                 py - pr * 0.34, pr * 0.36)],
                                               k=2.0),
                              Palette.iris_hi, alpha=0.9 * (1.0 - squint),
                              feather=1.0)

            # 眯眼月牙：中间高两头低的一道弧（就是动漫里的「^^」）
            if squint > 0.02:
                arc_pts = _arc(ex, ey - eff_ry * 0.25, rig.eye_r * 0.80, -bow, n=7)
                composite(canvas, _stroke(arc_pts, r=2.0, k=1.0),
                          Palette.brow, alpha=squint * 0.95, feather=1.0)

        # =============================================== 眉毛
        half = rig.brow_len * 0.5
        for side in (-1, 1):
            p_in = F(side * (rig.eye_dx - half),
                     rig.brow_ly - rig.brow_inner_lift)
            p_out = F(side * (rig.eye_dx + half),
                      rig.brow_ly - rig.brow_outer_lift)
            composite(canvas, field_of([Capsule(p_in[0], p_in[1], p_out[0],
                                                p_out[1], 2.2)], k=1.5),
                      Palette.brow, feather=1.0)

        # =============================================== 腮红
        if rig.blush > 0.02:
            for side in (-1, 1):
                bx, by = F(side * (rig.eye_dx + 15), rig.blush_ly)
                composite(canvas, field_of([Ellipse(bx, by, 13, 8)], k=2.0),
                          Palette.blush, alpha=rig.blush * 0.55, feather=5.0)

        # =============================================== 嘴
        open_eff = rig.mouth_openness(rig.mouth_open)
        half_w = rig.mouth_w * 0.5
        mx, my = F(0.0, rig.mouth_ly)
        arc_pts = _arc(mx, my, half_w, rig.mouth_curve, n=9)

        lip_h = 2.0 + 13.0 * open_eff
        if open_eff > 0.02:
            cavity = _band(arc_pts, lip_h, r=1.5, k=1.0)
            composite(canvas, cavity, Palette.mouth_in,
                      alpha=min(1.0, open_eff * 1.5), feather=1.0)
            if open_eff > 0.35:
                tongue = Ellipse(mx, my + rig.mouth_curve * 0.2 + lip_h * 0.74,
                                 half_w * 0.55, lip_h * 0.30)
                composite(canvas, field_of([tongue], k=2.0), Palette.tongue,
                          alpha=min(1.0, (open_eff - 0.35) * 2.2), feather=1.0)
        # 嘴唇线：闭嘴时它就是那条弯弯的线
        composite(canvas, _stroke(arc_pts, r=2.2, k=1.2),
                  Palette.mouth_line, feather=1.0)

        # =============================================== 刘海
        # 盖在脸上，但裁到眉毛以上（不挡眼睛和眉毛）
        bang_c = F(0.0, -22.0)
        bang_field = field_of([RotEllipse(bang_c[0], bang_c[1], hr * 1.00,
                                          hr_y * 0.72, tilt)], k=rig.k_head)
        clip_y = rig.brow_ly - 3.0
        cc = F(0.0, clip_y - 1200.0)
        bang_field.intersect(Circle(cc[0], cc[1], 1200.0), k=2.0)
        composite(canvas, bang_field, Palette.hair, feather=1.0)
        # 一撮斜刘海，增加生气（同样裁到眉毛以上，否则会像一道假眉毛）
        b0 = F(-hr * 0.52, -46.0)
        b1 = F(hr * 0.04, -34.0)
        bang2 = field_of([Capsule(b0[0], b0[1], b1[0], b1[1], hr * 0.15)], k=8.0)
        bang2.intersect(Circle(cc[0], cc[1], 1200.0), k=2.0)
        composite(canvas, bang2, Palette.hair_light, feather=1.0)

        # ---- 随种子走的碎发 ----
        # 固定种子 -> 同一 PAD 每次画面完全一样（老大要的「认得出来」）。
        # 噪声取自种子场，所以换个种子她的发型细节就会变。
        for i in range(3):
            jx = float(simplex2d(i * 7.31 + 0.5, 2.5, seed=self.seed))
            jy = float(simplex2d(i * 3.17 + 9.5, 6.5, seed=self.seed))
            sx = (-0.46 + 0.46 * i) * hr + jx * hr * 0.18
            sy = -44.0 + jy * 5.0
            s0 = F(sx, sy)
            s1 = F(sx + jx * hr * 0.14, sy + 8.0)
            strand = field_of([Capsule(s0[0], s0[1], s1[0], s1[1], hr * 0.075)],
                              k=6.0)
            strand.intersect(Circle(cc[0], cc[1], 1200.0), k=2.0)
            composite(canvas, strand, Palette.hair_light, feather=1.0)

        # =============================================== 汗滴（不跟着头转）
        if rig.sweat > 0.05:
            sx = hx + rig.eye_dx + 21
            sy = hy + rig.eye_ly - 24
            sr = 2.2 + 2.0 * rig.sweat
            composite(canvas, field_of([Circle(sx, sy, sr),
                                        Capsule(sx, sy - sr * 0.6, sx,
                                                sy - sr * 2.1, sr * 0.55)],
                                       k=1.2),
                      Palette.sweat, alpha=rig.sweat, feather=1.0)
            composite(canvas, field_of([Circle(sx - sr * 0.32, sy + sr * 0.25,
                                                sr * 0.30)], k=1.0),
                      (1.0, 1.0, 1.0), alpha=rig.sweat * 0.85, feather=1.0)

    # ------------------------------------------------------------ 气泡
    def _draw_bubble(self, img: Image.Image, st, t: float) -> None:
        """气泡和原版一样（用 PIL 画文字）。"""
        if not (t < st.bubble_until and st.bubble_text):
            return
        if self.bubble_font is None:
            self.bubble_font = _load_font(14)
            self.bubble_font_big = _load_font(18)
        if self.bubble_font is None:
            return
        d = ImageDraw.Draw(img)
        text = st.bubble_text
        lines, cur = [], ""
        for ch in text:
            cur += ch
            if len(cur) >= 15:
                lines.append(cur)
                cur = ""
        if cur:
            lines.append(cur)
        lines = lines[-3:]
        pad, lh = 9, 20
        tw = max([d.textlength(s, font=self.bubble_font) for s in lines] or [40])
        bw, bh = int(tw + pad * 2), len(lines) * lh + pad * 2 + 10
        bx = int(self.width / 2 - bw / 2)
        by = 2
        d.rounded_rectangle((bx, by, bx + bw, by + bh), radius=13,
                            fill=(255, 253, 247, 245), outline=(43, 38, 34, 255), width=2)
        d.polygon([(bx + bw / 2 - 8, by + bh), (bx + bw / 2 + 8, by + bh),
                   (bx + bw / 2, by + bh + 10)],
                  fill=(255, 253, 247, 245), outline=(43, 38, 34, 255))
        for i, line in enumerate(lines):
            d.text((bx + pad, by + pad + i * lh), line,
                   font=self.bubble_font, fill=(58, 51, 48, 255))

    # ------------------------------------------------------------ 入口
    def render(self, t: float, st) -> Image.Image:
        """主渲染入口（和精灵表版同签名）。"""
        elapsed = t - self.started
        dt = 0.04 if self._last_t is None else max(0.001, min(0.05, t - self._last_t))
        self._last_t = t

        state = str(getattr(st, "agent_state", "") or "")
        if state and state != self._last_state:
            self.set_state(state)
            self._last_state = state

        self._step_physics(dt, st)
        rig = Rig(self._pad())
        rig = rig.with_gaze(self.gaze_angle.value, self.gaze_amount.value)
        rig = rig.with_mouth(self.mouth.value)

        canvas = np.zeros((self.height, self.width, 4), dtype=np.float64)
        self._draw_character(canvas, rig, elapsed)
        img = Image.fromarray((np.clip(canvas, 0, 1) * 255).astype(np.uint8), "RGBA")
        self._draw_effects(img, st, t)
        self._draw_bubble(img, st, t)
        return img

    # ------------------------------------------------------------ 特效
    def _draw_effects(self, img: Image.Image, st, t: float) -> None:
        """摸头冒的心心、久没说话的「z」——和精灵表版保持一致。"""
        d = ImageDraw.Draw(img)
        if t < float(getattr(st, "pet_until", 0.0) or 0.0):
            k = min(1.0, (st.pet_until - t) / 1.4)
            for i in range(3):
                _heart(d, 150 + i * 26, 120 - int(24 * (1 - k)) - i * 8,
                       13, (0xD4, 0x53, 0x7E), int(220 * k))
        talking = bool(getattr(st, "talking", False)) or t < st.typing_until
        if (not talking and t > st.pet_until and t > st.bubble_until
                and (t % 9) > 6.5):
            d.text((262, 96), "z", font=self.bubble_font_big,
                   fill=(0x6B, 0x62, 0x59, 220))
            d.text((280, 74), "z", font=self.bubble_font,
                   fill=(0x6B, 0x62, 0x59, 180))

    def render_static(self, pad: PAD, elapsed: float = 0.0,
                      seed=None) -> Image.Image:
        """**纯函数**渲染：给定 PAD + 时刻 + 种子，结果确定。

        用来做可复现验收，也方便离线导出表情表。
        """
        class _FakeState:
            talking = False
            level_s = 0.0
            gaze = (0.0, 0.0)
            pet_until = 0.0
            typing_until = 0.0
            bubble_text = ""
            bubble_until = 0.0
            agent_state = ""

        r = ParamRenderer(self.width, self.height,
                          self.seed if seed is None else seed)
        r.started = 0.0
        r._blink_at = 0.0
        r.sp_pleasure.set(pad.pleasure)
        r.sp_arousal.set(pad.arousal)
        r.sp_dominance.set(pad.dominance)
        for _ in range(3):
            r._step_physics(1.0 / 60.0, _FakeState())
        rig = Rig(r._pad()).with_gaze(0.0, 0.0).with_mouth(0.0)
        canvas = np.zeros((self.height, self.width, 4), dtype=np.float64)
        r._draw_character(canvas, rig, elapsed)
        return Image.fromarray((np.clip(canvas, 0, 1) * 255).astype(np.uint8), "RGBA")


__all__ = ["ParamRenderer"]
