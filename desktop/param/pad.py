"""PAD 连续情绪模型：愉悦度 / 激活度 / 支配度。

为什么用连续量而不是离散标签

老大要的是「每种情绪独一无二、能长出未设计过的表现」。
离散标签（happy / sad / angry）做不到这件事：插值出来的中间态没有对应的贴图，
只能硬切，视觉上永远是「跳帧」。

PAD 三个连续量可以连续插值：「有点开心」和「很开心」是同一套参数的
pleasure=0.25 和 pleasure=0.7，**同一套渲染函数**，中间任何值都能出图。

三个轴的含义（参照 PAD 情绪模型）：

  Pleasure  愉悦度  -1 痛苦 / 0 中性 / +1 愉悦
  Arousal   激活度  -1 平静 / 0 中性 / +1 激动（动作幅度、语速、眨眼频率）
  Dominance 支配度  -1 顺从 / 0 中性 / +1 主导（姿态挺拔 vs 蜷缩）

所有视觉参数（头的倾角、眼的睁开度、眉毛角度、嘴的曲率、腮红浓度、
身体重心、四肢摆幅）都由这三个数驱动，没有第二个「情绪开关」。
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PAD:
    """一个情绪点。三个分量都限制在 -1..1。"""

    pleasure: float = 0.0
    arousal: float = 0.0
    dominance: float = 0.0

    def clamp(self) -> "PAD":
        cl = lambda v: max(-1.0, min(1.0, float(v)))
        return PAD(cl(self.pleasure), cl(self.arousal), cl(self.dominance))

    def lerp(self, other: "PAD", u: float) -> "PAD":
        u = max(0.0, min(1.0, float(u)))
        return PAD(self.pleasure + (other.pleasure - self.pleasure) * u,
                   self.arousal + (other.arousal - self.arousal) * u,
                   self.dominance + (other.dominance - self.dominance) * u)

    def offset(self, dp: float = 0.0, da: float = 0.0, dd: float = 0.0) -> "PAD":
        """在当前情绪上叠加一个偏移（局部刺激用：被摸头、说话中…）。"""
        return PAD(self.pleasure + dp, self.arousal + da, self.dominance + dd).clamp()

    def as_tuple(self) -> tuple[float, float, float]:
        return (self.pleasure, self.arousal, self.dominance)

    def __str__(self) -> str:
        return "P%+.2f A%+.2f D%+.2f" % self.as_tuple()


# --- 状态 -> PAD 目标值 ------------------------------------------------
#
# 老大给的五个状态：idle / waiting / running / review / failed。
# 另加后端本来就在用的几个（listening / speaking / reacting），
# 它们是「本地事件」而不是 agent 状态，单独列出来。

STATE_PAD: dict[str, PAD] = {
    # agent 状态
    "idle":     PAD(0.06, -0.14, 0.02),   # 平静待机，呼吸慢，眼神放松
    "waiting":  PAD(-0.06, 0.40, -0.34),  # 在等老大回应：疑问眉，头微歪，嘴微张
    "running":  PAD(0.20, 0.78, 0.46),    # 正在干活：专注，眼睛睁大，抿嘴，身体前倾
    "review":   PAD(0.62, 0.16, 0.34),    # 完成了/在汇报：满意，眼睛弯成月牙
    "failed":   PAD(-0.62, 0.42, -0.50),  # 出错：受挫，八字眉，嘴角下垂，肩膀塌
    # 本地事件
    "listening": PAD(0.10, 0.28, 0.05),  # 在听老大说话
    "speaking":  PAD(0.25, 0.45, 0.25),  # 正在说话
    "reacting":  PAD(0.42, 0.62, 0.20),  # 互动（被摸头）
}

DEFAULT_STATE = "idle"


# agent 桥（pet/agent_bridge.py）上报的状态 -> 五大状态。
# agent 用的是 working / thinking / waiting / done / error，
# 桌宠这边要的是 idle / waiting / running / review / failed，映射一次。
AGENT_STATUS_MAP = {
    "idle": "idle",
    "waiting": "waiting",
    "working": "running",
    "thinking": "running",
    "running": "running",
    "done": "review",
    "review": "review",
    "error": "failed",
    "failed": "failed",
}


def canonical_state(state: str | None) -> str:
    """状态名归一化（agent 状态 -> 五大状态）。"""
    s = str(state or "").strip().lower()
    return AGENT_STATUS_MAP.get(s, s)


def pad_for_state(state: str | None) -> PAD:
    """状态名 -> PAD 目标值。未知状态回落到 idle。

    既接受五大状态（idle/waiting/running/review/failed），
    也直接接受 agent 桥的状态（working/done/error…）。
    """
    if not state:
        return STATE_PAD[DEFAULT_STATE]
    return STATE_PAD.get(canonical_state(state), STATE_PAD[DEFAULT_STATE])


def known_states() -> list[str]:
    return list(STATE_PAD.keys())


__all__ = ["PAD", "STATE_PAD", "DEFAULT_STATE", "pad_for_state",
           "known_states", "canonical_state", "AGENT_STATUS_MAP"]
