"""角色建模：把 PAD 情绪 + 局部状态变成一组 SDF 图元。

这一层决定「什么样的情绪长什么样的脸」。

原则（老大定的）：

  1. 可读性优先：眼睛、嘴、眉毛、姿态必须一眼可辨。
     噪声和物理效果只加在次要部分（呼吸起伏、头发、围巾）。
  2. 一切连续：所有视觉参数都是 PAD 的**连续函数**，
     没有 if/else 的情绪分支，所以「有点开心」和「很开心」
     只是同一函数的两个取值，中间值也有意义。
  3. 融合系数 k 是参数：k 越大形状越「黏」（软），
     k 越小越「硬」（轮廓分明）。dominance 高 -> k 小，
     看起来更挺拔、精神。
  4. 脸的所有部件用**头部局部坐标**（相对头心）+ 头倾角：
     头一歪，眼、眉、嘴一起歪。这是最便宜的情绪信号，
     而且天然避免「左右镜像写错」这类 bug（见下方 brow 的 inner/outer）。

坐标系
  画布 340x450，头心在 (CX, HEAD_Y)，半径 HEAD_R。
  脸部件用局部坐标 (lx, ly)：lx = 0 是脸的竖直中线，
  ly = 0 是眼睛所在的高度（向上为负）。
  渲染器负责把局部坐标按 head_tilt 旋转到世界坐标。

这里**不画任何东西**，只出数值。真正的图元拼装在 renderer.py，
两处分开是为了「同一套 Rig 也能导出静态表情表」。
"""

from __future__ import annotations

import math

from .pad import PAD
from .sdf import Capsule, Circle, Ellipse, RoundBox


def _clamp(v: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return lo if v < lo else (hi if v > hi else v)


# ---------------------------------------------------------------- 配色
class Palette:
    """基础色。情绪会微调色相和饱和度，但不做「换皮肤」这种事。"""

    skin = (0.99, 0.87, 0.78)
    skin_shade = (0.93, 0.76, 0.68)
    hair = (0.42, 0.28, 0.20)
    hair_light = (0.55, 0.38, 0.26)
    coat = (0.96, 0.74, 0.28)
    coat_shade = (0.85, 0.60, 0.18)
    coat_arm = (0.86, 0.60, 0.19)
    scarf = (0.83, 0.25, 0.29)
    scarf_dark = (0.66, 0.17, 0.22)
    shoe = (0.30, 0.26, 0.28)
    sock = (0.95, 0.95, 0.93)
    eye_white = (0.99, 0.99, 0.99)
    iris = (0.24, 0.20, 0.24)
    iris_hi = (0.62, 0.66, 0.78)
    mouth_in = (0.52, 0.20, 0.24)
    mouth_line = (0.38, 0.13, 0.17)
    tongue = (0.90, 0.44, 0.47)
    blush = (0.96, 0.52, 0.52)
    brow = (0.36, 0.24, 0.19)
    sweat = (0.60, 0.83, 0.96)


# 画布锚点（340x450）
CX = 170.0
HEAD_Y = 148.0
HEAD_R = 60.0
BODY_Y = 292.0
BODY_HW = 42.0
BODY_HH = 52.0


class Rig:
    """把 PAD 变成具体数值的中间层。

    这些都是**连续函数**，没有离散分支。
    """

    def __init__(self, pad: PAD):
        self.pad = pad
        p, a, d = pad.pleasure, pad.arousal, pad.dominance

        # --- 半波整流：把 PAD 拆成 6 个情绪分量 ---
        # max(0, x) 在 0 处连续，所以整套映射仍然是连续的
        joy = max(0.0, p)        # 愉悦正向
        sorrow = max(0.0, -p)    # 愉悦负向（难过 / 受挫）
        alert = max(0.0, a)      # 高激活（精神、急）
        calm = max(0.0, -a)      # 低激活（放松、慵懒）
        proud = max(0.0, d)      # 高支配（挺拔、主导）
        meek = max(0.0, -d)      # 低支配（顺从、收着）
        self.joy, self.sorrow = joy, sorrow
        self.alert, self.calm = alert, calm
        self.proud, self.meek = proud, meek

        # --- 复合意图 ---
        # 光靠 p/a/d 三个数分不开「等待」和「干活」：
        # 两者 p 都接近 0，但等待是「高激活 + 顺从」，干活是「高激活 + 自信」。
        self.quest = _clamp(alert * meek * 2.6)              # 疑问 / 等待
        self.focus = _clamp(alert * (0.35 + 0.65 * proud))   # 专注干活
        self.press = _clamp(self.focus * 0.9 + proud * 0.30)  # 抿嘴

        # --- 头部 ---
        # 愉悦 -> 脸圆一点；支配 -> 头略抬；受挫 -> 头垂
        self.head_r = HEAD_R * (1.0 + 0.045 * joy - 0.035 * sorrow)
        self.head_dx = 1.6 * proud - 1.2 * meek
        self.head_dy = (7.0 * sorrow - 3.0 * self.quest - 5.0 * self.focus
                        + 1.2 * alert - 2.0 * proud)
        self.head_tilt = (10.0 * joy - 12.5 * sorrow + 6.25 * proud
                           - 5.0 * meek + 6.0 * self.quest)

        # --- 眼睛 ---
        self.eye_dx = 22.0 - 1.2 * proud
        self.eye_ly = -4.0
        self.eye_r = 13.0
        # 睁开度：精神时睁大，平静时半垂，难过时下垂
        self.eye_open = (0.78 + 0.42 * alert - 0.18 * calm
                         + 0.10 * joy - 0.22 * sorrow)
        # 眯眼（0..1）：笑到一定程度眼睛弯成月牙
        self.eye_squint = _clamp(1.7 * joy - 0.55 * alert, 0.0, 1.0)
        # 垂眼（0..1）：难过时上睑压下来
        self.eye_droop = _clamp(1.5 * sorrow - 0.40 * alert, 0.0, 1.0)
        self.pupil_r = 6.6 + 0.7 * alert - 1.6 * self.focus - 0.8 * sorrow
        # 视线：连续角度（弧度），由 gaze 传入
        self.gaze_angle = 0.0
        self.gaze_amount = 0.0

        # --- 眉毛 ---
        # 用 inner / outer 两端的**独立抬落**表示，
        # 绝不写「角度 x side」——那会让左右镜像翻车。
        #   inner 上抬 + outer 下抬 = 八字（委屈）
        #   inner 下压 + outer 上抬 = 生气
        #   两端都上抬             = 开心
        self.brow_ly = -30.0 + 2.5 * alert - 3.0 * sorrow - 1.5 * self.focus
        self.brow_len = 17.0 + 2.0 * alert
        self.brow_inner_lift = (7.0 * sorrow - 2.0 * proud * sorrow
                                + 1.4 * joy - 2.0 * alert)
        self.brow_outer_lift = (5.5 * joy + 2.0 * proud - 5.0 * sorrow
                                + 0.8 * alert + 4.5 * self.quest)

        # --- 嘴 ---
        # 嘴角弧度：正 = 上扬（U），负 = 下垂（∩）
        self.mouth_ly = 34.0
        self.mouth_w = (23.0 + 4.0 * joy - 3.0 * self.press
                        + 1.5 * alert - 2.0 * sorrow)
        self.mouth_curve = (9.0 * joy - 7.5 * sorrow + 0.8 * alert
                            - 2.5 * self.focus + 1.2 * self.quest)
        # 不说话时也微张一点嘴（等待 / 委屈）
        self.mouth_rest_open = 0.45 * self.quest + 0.12 * sorrow
        self.mouth_open = 0.0                 # 由说话电平驱动

        # --- 腮红 ---
        self.blush = _clamp(0.12 + 0.75 * joy + 0.20 * alert - 0.45 * sorrow,
                            0.0, 1.0)
        self.blush_ly = 14.0

        # --- 汗滴（受挫的经典符号）---
        self.sweat = _clamp(1.30 * sorrow - 0.35 * alert, 0.0, 1.0)

        # --- 身体 / 姿态 ---
        self.body_hw = BODY_HW * (1.0 + 0.030 * proud - 0.050 * meek)
        self.body_hh = BODY_HH * (1.0 + 0.035 * alert - 0.045 * sorrow)
        self.body_dy = 2.2 * alert + 4.5 * sorrow - 2.0 * self.quest
        self.lean = 3.0 * proud - 3.0 * meek
        self.shoulder_drop = (2.5 * sorrow + 1.6 * meek
                               - 1.8 * self.focus - 1.2 * proud)
        self.arm_swing = (18.0 * alert + 10.0 * proud - 12.0 * meek
                          - 10.0 * sorrow + 8.0 * self.focus)
        self.arm_rest = 6.0 * sorrow + 4.0 * meek
        self.leg_spread = 1.0 + 0.05 * alert + 0.03 * proud

        # --- 融合系数 ---
        # 支配度高 -> 轮廓硬（k 小）；愉悦低 -> 轮廓软（k 大）
        self.k_head = 10.0 - 5.0 * proud + 4.0 * sorrow + 2.0 * meek
        self.k_body = 16.0 - 7.0 * proud + 5.0 * sorrow + 3.0 * meek

    # ------------------------------------------------------------ 局部输入
    def with_gaze(self, angle: float, amount: float) -> "Rig":
        """把连续视线方向装进来（替代原来的 16 向图集）。"""
        self.gaze_angle = float(angle)
        self.gaze_amount = max(0.0, min(1.0, float(amount)))
        return self

    def with_mouth(self, openness: float) -> "Rig":
        """说话时的张嘴程度（0..1，来自后端音量）。"""
        self.mouth_open = max(0.0, min(1.0, float(openness)))
        return self

    # ------------------------------------------------------------ 派生
    def eye_aperture(self) -> tuple[float, float, float]:
        """(睁开高度, 眯眼量, 垂眼量) —— 渲染器算眼眶用。"""
        open_h = self.eye_open * (1.0 - 0.35 * self.eye_squint)
        open_h *= 1.0 - 0.35 * self.eye_droop
        return max(0.05, open_h), self.eye_squint, self.eye_droop

    def mouth_openness(self, speech: float) -> float:
        """说话音量 + 状态自带的微张，取大者。"""
        return max(0.0, min(1.0, max(speech, self.mouth_rest_open)))


def _rot(px: float, py: float, deg: float) -> tuple[float, float]:
    """绕原点旋转（度）。屏幕坐标 y 向下，正角度 = 顺时针。"""
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return (px * c - py * s, px * s + py * c)


__all__ = ["Rig", "Palette", "CX", "HEAD_Y", "HEAD_R", "BODY_Y", "BODY_HW",
           "BODY_HH"]
