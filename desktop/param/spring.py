"""弹簧阻尼积分：一阶/二阶的物理过渡。

这是「活物感」的来源。
目标值突变时（比如从 idle 切到 failed），画面不该立刻跳过去，
而应该：冲过头 -> 弹回来 -> 一点点收敛。

模型：半隐式欧拉

    a = w^2 * (target - x) - 2*zeta*w*v
    v += a*dt
    x += v*dt

  w      = 2*pi*freq，freq 是自然频率（Hz）
  zeta   = 阻尼比：1 = 临界阻尼（不过冲），<1 = 欠阻尼（过冲+回弹）

频率越高越「跟手」，越低越「黏」。二级运动（头发、围巾、袖子）用
更低的频率 + 更低的阻尼比，这样大动作之后还会晃。
"""

from __future__ import annotations

import math


class Spring:
    """一维弹簧阻尼。"""

    def __init__(self, value: float = 0.0, freq: float = 2.2, damping: float = 0.55):
        self.value = float(value)
        self.target = float(value)
        self.velocity = 0.0
        self.freq = float(freq)
        self.damping = float(damping)

    def set(self, value: float) -> None:
        """硬设值（不产生速度），用于初始化或复位。"""
        self.value = self.target = float(value)
        self.velocity = 0.0

    def to(self, target: float) -> None:
        """设目标值，不立即跳过去。"""
        self.target = float(target)

    def step(self, dt: float) -> float:
        """推进 dt 秒，返回当前值。

        注意：显式欧拉在 w*dt 接近 2 时会发散（值直接飞成天文数字，
        把 SDF 的包围盒撑爆）。眨眼弹簧 freq=9Hz、dt=1/25s 正好踩雷，
        所以这里把 dt 切成 w*dt <= 0.5 的小步再积分。
        """
        dt = float(dt)
        if dt <= 0:
            return self.value
        if dt > 0.05:          # 掉帧/卡顿时别让积分炸掉
            dt = 0.05
        w = 2.0 * math.pi * self.freq
        n = max(1, int(math.ceil(dt * w / 0.5)))
        h = dt / n
        for _ in range(n):
            a = (w * w * (self.target - self.value)
                 - 2.0 * self.damping * w * self.velocity)
            self.velocity += a * h
            self.value += self.velocity * h
        return self.value

    @property
    def settled(self) -> bool:
        """够接近目标了吗（用来省 CPU）。"""
        return abs(self.value - self.target) < 1e-3 and abs(self.velocity) < 1e-3


class SpringVec:
    """多维弹簧（2D/3D）。每个分量独立积分，但参数共享。"""

    def __init__(self, value=(0.0, 0.0), freq: float = 2.2, damping: float = 0.55):
        self.value = [float(v) for v in value]
        self.target = [float(v) for v in value]
        self.velocity = [0.0] * len(self.value)
        self.freq = float(freq)
        self.damping = float(damping)

    def set(self, value) -> None:
        self.value = [float(v) for v in value]
        self.target = list(self.value)
        self.velocity = [0.0] * len(self.value)

    def to(self, target) -> None:
        self.target = [float(v) for v in target]

    def step(self, dt: float) -> list[float]:
        dt = float(dt)
        if dt <= 0:
            return list(self.value)
        if dt > 0.05:
            dt = 0.05
        w = 2.0 * math.pi * self.freq
        n = max(1, int(math.ceil(dt * w / 0.5)))
        h = dt / n
        for _ in range(n):
            for i in range(len(self.value)):
                a = (w * w * (self.target[i] - self.value[i])
                     - 2.0 * self.damping * w * self.velocity[i])
                self.velocity[i] += a * h
                self.value[i] += self.velocity[i] * h
        return list(self.value)


class SpringChain:
    """弹簧链：后一个环节跟在前一个后面（头发、围巾尾、身体跟随手臂）。

    这就是二级运动：一级是情绪目标，二级是「一级带动二级」。
    """

    def __init__(self, n: int, freq: float = 2.0, damping: float = 0.4,
                 spread: float = 0.35):
        self.n = int(n)
        self.springs = [Spring(0.0, freq, damping) for _ in range(self.n)]
        self.spread = float(spread)

    def drive(self, target: float) -> None:
        """第一环追目标，后面每环追前一环（延迟一环 = 甩动）。"""
        self.springs[0].to(target)
        for i in range(1, self.n):
            self.springs[i].to(self.springs[i - 1].value)

    def step(self, dt: float) -> list[float]:
        return [s.step(dt) for s in self.springs]


__all__ = ["Spring", "SpringVec", "SpringChain"]
