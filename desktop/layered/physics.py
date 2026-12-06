"""物理层：身体弹簧 + 围巾 Verlet 质点链。

两级运动（老大要的「二级动画」）：
  一级：身体主弹簧（Spring）—— 响应情绪变化、窗口拖拽的惯性。
        它带一个阻尼系数，产生「冲过头 -> 弹回来」的活物感。
  二级：围巾尾部（Verlet 质点链）—— 挂在一级产生的位移上，
        自己甩动。身体往左，围巾晚半拍跟过去，还会飘。

为什么围巾用 Verlet 而不是弹簧链：
  弹簧链每个环节只能在自己轴上伸缩，做不出「甩」的弧线；
  Verlet 质点有位置和约束，能画出自然的垂坠 + 飘摆。

Verlet 积分（位置 Verlet）：
    x_new = x + (x - x_prev) * damping + a * dt^2
  位置直接存，不用速度 —— 天然带惯性。
"""

from __future__ import annotations

import math


class BodySpring:
    """身体主弹簧：一个 2D 偏移 + 旋转 + 缩放，带过冲回弹。

    offset : 身体整体位移（像素）—— 情绪突变时身体会「弹」一下
    tilt   : 身体倾斜（弧度）—— 头歪、身体歪都靠它
    squash : 挤压拉伸系数（1 = 不变）
    """

    def __init__(self):
        self.x = 0.0
        self.y = 0.0
        self.vx = 0.0
        self.vy = 0.0
        self.tilt = 0.0
        self.tilt_v = 0.0
        self.squash = 1.0
        self.squash_v = 0.0
        # 目标
        self.tx = 0.0
        self.ty = 0.0
        self.ttilt = 0.0
        self.tsquash = 1.0
        # 弹簧参数
        self.freq = 2.4        # Hz，越高越跟手
        self.damping = 0.42    # <1 欠阻尼 -> 有过冲（活物感来源）
        self.tilt_freq = 2.0
        self.tilt_damping = 0.45
        self.squash_freq = 3.2
        self.squash_damping = 0.38

    def impulse(self, dx: float = 0.0, dy: float = 0.0,
                 dtilt: float = 0.0) -> None:
        """给一个瞬时冲量（拖拽窗口、猛点头、被吓到）。"""
        self.vx += float(dx)
        self.vy += float(dy)
        self.tilt_v += float(dtilt)

    def to(self, x=0.0, y=0.0, tilt=0.0, squash=1.0) -> None:
        """设目标。"""
        self.tx = float(x)
        self.ty = float(y)
        self.ttilt = float(tilt)
        self.tsquash = float(squash)

    def step(self, dt: float) -> None:
        dt = max(0.0, min(0.05, float(dt)))
        if dt <= 0:
            return
        self._spring2(("x", "y"), ("vx", "vy"), ("tx", "ty"),
                     self.freq, self.damping, dt)
        self._spring2(("tilt",), ("tilt_v",), ("ttilt",),
                     self.tilt_freq, self.tilt_damping, dt)
        self._spring2(("squash",), ("squash_v",), ("tsquash",),
                     self.squash_freq, self.squash_damping, dt)

    def _spring2(self, vals, vels, tgts, freq, damping, dt) -> None:
        w = 2.0 * math.pi * float(freq)
        n = max(1, int(math.ceil(dt * w / 0.5)))
        h = dt / n
        for _ in range(n):
            for v, vv, t in zip(vals, vels, tgts):
                a = (w * w * (getattr(self, t) - getattr(self, v))
                     - 2.0 * damping * w * getattr(self, vv))
                setattr(self, vv, getattr(self, vv) + a * h)
                setattr(self, v, getattr(self, v) + getattr(self, vv) * h)


class VerletChain:
    """Verlet 质点链：围巾垂尾 / 头发飘动。

    nodes : [(x, y, px, py), ...]  位置 + 上一帧位置
    用「位置 Verlet」：速度隐含在 (x - px) 里，天然带惯性。
    """

    def __init__(self, n: int, length: float = 12.0, gravity: float = 900.0,
                 damping: float = 0.86, stiffness: float = 0.55):
        self.n = int(n)
        self.length = float(length)
        self.gravity = float(gravity)
        self.damping = float(damping)
        self.stiffness = float(stiffness)   # 约束松弛度（1 = 刚性）
        self.nodes: list[list[float]] = []

    def reset(self, x: float, y: float, dx: float = 0.0, dy: float = 1.0) -> None:
        """把链摆成一列（dx, dy 是初始朝向的单位向量）。"""
        n = math.hypot(dx, dy) or 1.0
        ux, uy = dx / n, dy / n
        self.nodes = []
        for i in range(self.n):
            px = x + ux * self.length * i
            py = y + uy * self.length * i
            self.nodes.append([px, py, px, py])

    def pin(self, index: int, x: float, y: float) -> None:
        """把某个节点钉在固定位置（围巾挂在脖子上）。"""
        while len(self.nodes) <= index:
            self.nodes.append([x, y, x, y])
        node = self.nodes[index]
        node[0] = x
        node[1] = y

    def step(self, dt: float, wind_x: float = 0.0, wind_y: float = 0.0) -> None:
        """推进一帧。wind 是外力（拖拽惯性、呼吸起伏、情绪带来的飘动）。"""
        dt = max(0.0, min(0.05, float(dt)))
        if dt <= 0 or not self.nodes:
            return
        g = self.gravity * dt * dt
        for node in self.nodes:
            x, y, px, py = node
            vx = (x - px) * self.damping + float(wind_x) * dt * dt
            vy = (y - py) * self.damping + (self.gravity + float(wind_y)) * dt * dt
            node[2] = x
            node[3] = y
            node[0] = x + vx
            node[1] = y + vy
        self._constrain()

    def _constrain(self, iterations: int = 4) -> None:
        """长度约束：相邻节点保持 length 距离。"""
        for _ in range(int(iterations)):
            for i in range(len(self.nodes) - 1):
                a = self.nodes[i]
                b = self.nodes[i + 1]
                dx = b[0] - a[0]
                dy = b[1] - a[1]
                d = math.hypot(dx, dy)
                if d < 1e-6:
                    dx, dy, d = 0.0, 1.0, 1.0
                diff = (d - self.length) / d * self.stiffness
                ox = dx * diff
                oy = dy * diff
                # 第一个节点钉住（不移动），其余均分
                if i == 0:
                    b[0] -= ox
                    b[1] -= oy
                else:
                    a[0] += ox * 0.5
                    a[1] += oy * 0.5
                    b[0] -= ox * 0.5
                    b[1] -= oy * 0.5

    def points(self) -> list[tuple[float, float]]:
        return [(n[0], n[1]) for n in self.nodes]

    def tangents(self) -> list[tuple[float, float]]:
        """每段的单位切向量（画围巾的宽度/褶皱要用）。"""
        out = []
        for i in range(len(self.nodes) - 1):
            a = self.nodes[i]
            b = self.nodes[i + 1]
            dx, dy = b[0] - a[0], b[1] - a[1]
            d = math.hypot(dx, dy) or 1.0
            out.append((dx / d, dy / d))
        return out


__all__ = ["BodySpring", "VerletChain"]
