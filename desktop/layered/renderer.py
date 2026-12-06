"""v3 组件化分层渲染器（LayeredRenderer）。

相对 v2（纯 SDF）的三个关键变化：

1. **按图层画**，Z 序固定：
       后发 -> 后臂 -> 躯干 -> 围巾 -> 头部 -> 面部 -> 前臂
   每个部件是独立路径，可以有描边、渐变、纹理，不受 smooth-min 融合限制。

2. **脸部参数化**：眼白 + 瞳孔分离。瞳孔位置 = PAD 情绪 + 鼠标位置
   共同驱动的连续向量（不是 16 向图集）。嘴巴是三次贝塞尔闭合曲线，
   控制点随情绪变。

3. **两级物理**：
       一级 = 身体主弹簧（BodySpring，欠阻尼 0.42，冲过头再弹回来）；
       二级 = 围巾垂尾的 Verlet 质点链（能甩出弧线，弹簧链做不到）。

4. **光影**：脸 / 头发 / 毛衣 / 围巾都用径向渐变，不是死板的纯色块。

5. **PAD 驱动**：所有形状参数和物理目标都是 PAD 的连续函数，
   没有离散情绪分支 —— 「有点开心」和「很开心」是同一套参数的两个取值。
"""

from __future__ import annotations

import math

from PIL import Image

from ..param.pad import PAD, pad_for_state
from ..param.spring import Spring
from . import face as face_layer
from . import head as head_layer
from . import layers as body_layer
from .geometry import CX, FOOT_Y, H, NECK_Y, W
from .painter import Painter
from .palette import KAPPA, Palette, Path2D, aggdraw, brush, mix, pen
from .physics import BodySpring, VerletChain

# 围巾垂尾的挂点（局部坐标）与链参数
SCARF_PIN = (CX + 28.0, 222.0)


def _clamp(v, lo=-1.0, hi=1.0):
    return lo if v < lo else (hi if v > hi else v)


class LayeredRenderer:
    """组件化分层渲染器。

    用法和 v2 的 ParamRenderer 一样：render(t, st) -> PIL.Image，
    所以桌宠窗口可以无缝切换。
    """

    def __init__(self, *, seed: int = 42, size=(W, H)):
        self.seed = int(seed)
        self.size = (int(size[0]), int(size[1]))

        # 情绪弹簧：PAD 三个分量各自平滑跟随（目标突变 -> 过冲 -> 回弹）
        self.p_pleasure = Spring(0.0, 1.6, 0.62)
        self.p_arousal = Spring(0.0, 1.9, 0.58)
        self.p_dominance = Spring(0.0, 1.5, 0.60)

        # 视线：瞳孔偏移（连续向量）
        self.gaze_x = Spring(0.0, 4.2, 0.85)
        self.gaze_y = Spring(0.0, 4.2, 0.85)

        # 眨眼：0 = 全睁，1 = 全闭
        self.blink = Spring(0.0, 8.0, 0.5)
        self._blink_timer = 2.0

        # 物理
        self.body = BodySpring()
        self.scarf = VerletChain(5, length=13.0, gravity=980.0,
                                 damping=0.90, stiffness=0.70)
        self.hair_chain = VerletChain(4, length=14.0, gravity=520.0,
                                      damping=0.84, stiffness=0.55)

        self.breath = 0.0
        self.pad_target = pad_for_state("idle")
        self._talking = False
        self._scarf_init = False
        self._last_t = None

    # ---------------------------------------------------------- PAD 派生
    def _pad(self) -> PAD:
        return PAD(self.p_pleasure.value, self.p_arousal.value,
                   self.p_dominance.value)

    def set_state(self, state) -> None:
        """设置 agent 状态（idle/waiting/running/review/failed）。"""
        self.pad_target = pad_for_state(state)

    def face_params(self, p: PAD) -> dict:
        """PAD -> 面部形状参数。**这是整套表情的映射表**。

        每个数都是 PAD 的连续函数，没有离散分支：
        同样的输入永远得到同样的输出（同种子可复现）。
        """
        # 眼睛张开度：激动 -> 睁大；难过 -> 眯；开心 -> 略睁
        eye_open = (1.0
                    + 0.26 * p.arousal
                    - 0.30 * max(0.0, -p.pleasure)
                    + 0.10 * max(0.0, p.pleasure))
        # 笑眼：愉悦度越高，下眼睑抬得越高（最后弯成月牙）
        lower_cut = 0.62 * max(0.0, p.pleasure)
        # 嘴巴：张开度（说话/激动时大）
        mouth_open = max(0.0, 0.32 * p.arousal + 0.20 * p.pleasure - 0.10
                         + 0.12 * max(0.0, -p.dominance))
        # 嘴角上扬度
        smile = p.pleasure * 0.95 + p.dominance * 0.12
        # 嘴巴宽度
        mouth_w = 1.0 + 0.24 * p.pleasure + 0.08 * p.arousal
        return {"eye_open": eye_open, "lower_cut": lower_cut,
                "mouth_open": mouth_open, "smile": smile, "mouth_w": mouth_w}

    def body_params(self, p: PAD) -> dict:
        """PAD -> 身体物理目标值。"""
        bob = math.sin(self.breath * 2.0 * math.pi) * (1.4 + 1.8 * abs(p.arousal))
        return {
            "y": bob * 0.5 - 3.2 * p.dominance + 4.5 * max(0.0, -p.dominance),
            "tilt": (0.035 * p.arousal * (1.0 if p.pleasure >= 0 else -1.0)
                     - 0.045 * p.dominance),
            "squash": 1.0 + 0.022 * p.arousal - 0.020 * max(0.0, -p.pleasure),
            "arm_swing": 7.0 * p.arousal + 5.0 * p.pleasure,
        }

    def params(self) -> dict:
        """当前所有派生参数（演示 / 打印用）。"""
        p = self._pad()
        d = {"pad": p.as_tuple()}
        d.update(self.face_params(p))
        d.update(self.body_params(p))
        d["gaze"] = (self.gaze_x.value, self.gaze_y.value)
        d["blink"] = self.blink.value
        d["body_offset"] = (self.body.x, self.body.y)
        return d

    # ---------------------------------------------------------- 变换
    def _transforms(self):
        """返回 (T, TH)：身体变换 与 头部变换（头部绕脖子单独转）。"""
        bx, by = self.body.x, self.body.y
        tilt = self.body.tilt
        sq = self.body.squash
        ct, stt = math.cos(tilt), math.sin(tilt)

        def T(x, y):
            dx = (x - CX) * sq
            dy = (y - FOOT_Y) * sq
            return (CX + dx * ct - dy * stt + bx,
                    FOOT_Y + dx * stt + dy * ct + by)

        nx, ny = T(CX, NECK_Y)
        ha = tilt * 0.55
        hc, hs = math.cos(ha), math.sin(ha)

        def TH(x, y):
            dx, dy = x - CX, y - NECK_Y
            return (nx + dx * hc - dy * hs, ny + dx * hs + dy * hc)

        return T, TH

    # ---------------------------------------------------------- 步进
    def impulse(self, dx: float = 0.0, dy: float = 0.0,
                dtilt: float = 0.0) -> None:
        """给身体一个瞬时冲量（拖窗口、被吓到、猛点头）。"""
        self.body.impulse(dx, dy, dtilt)

    def update(self, dt: float, pad_target: PAD = None,
               gaze=(0.0, 0.0), talking: bool = False) -> None:
        """推进一帧物理。gaze 是鼠标方向的连续偏移 (-1..1)。"""
        if pad_target is None:
            pad_target = getattr(self, "pad_target", None) or PAD()
        self.p_pleasure.to(pad_target.pleasure)
        self.p_arousal.to(pad_target.arousal)
        self.p_dominance.to(pad_target.dominance)
        self.p_pleasure.step(dt)
        self.p_arousal.step(dt)
        self.p_dominance.step(dt)

        p = self._pad()

        # 视线：情绪（Pleasure 高 -> 眼睛微微上挑）叠加鼠标方向
        gx = _clamp(gaze[0] + 0.10 * p.pleasure)
        gy = _clamp(gaze[1] - 0.10 * p.dominance)
        self.gaze_x.to(gx)
        self.gaze_y.to(gy)
        self.gaze_x.step(dt)
        self.gaze_y.step(dt)

        # 眨眼：唤醒度越高 -> 眨得越勤
        self._blink_timer -= dt
        if self._blink_timer <= 0:
            self._blink_timer = (1.6 + 2.6 * (1.0 - max(0.0, p.arousal))
                                 + 0.4 * abs(p.pleasure))
            self.blink.to(1.0)
        else:
            self.blink.to(0.0)
        self.blink.step(dt)

        self._talking = bool(talking)

        # 呼吸：激活度越高越快
        self.breath += dt * (1.1 + 0.9 * max(0.0, p.arousal))

        # 身体主弹簧
        bp = self.body_params(p)
        self.body.to(x=0.0, y=bp["y"], tilt=bp["tilt"], squash=bp["squash"])
        self.body.step(dt)

        # 围巾 / 头发：挂在身体上，被身体速度拖拽 + 情绪带来的飘动
        T, TH = self._transforms()
        px, py = T(*SCARF_PIN)
        if not self._scarf_init:
            self.scarf.reset(px, py, 0.12, 1.0)
            hx, hy = TH(CX - 34, 46)
            self.hair_chain.reset(hx, hy, 0.1, 1.0)
            self._scarf_init = True
        self.scarf.pin(0, px, py)
        wind_x = (-self.body.vx * 22.0
                  + 46.0 * p.arousal * math.sin(self.breath * 3.1))
        wind_y = -self.body.vy * 16.0 - 34.0 * p.arousal
        self.scarf.step(dt, wind_x, wind_y)

        hx, hy = TH(CX - 34, 46)
        self.hair_chain.pin(0, hx, hy)
        self.hair_chain.step(dt, -self.body.vx * 16.0
                             + 26.0 * p.arousal * math.sin(self.breath * 2.3),
                             -self.body.vy * 9.0)

    # ---------------------------------------------------------- 绘制
    def render(self, t: float = 0.0, st=None) -> Image.Image:
        """渲染一帧。t 是 time.time()。"""
        p = self._pad()
        P = Palette
        painter = Painter(self.size)
        T, TH = self._transforms()

        fp = self.face_params(p)
        bp = self.body_params(p)
        arm_swing = bp["arm_swing"]

        # ---- 图层 1：后发（脸后面）
        sway = 0.0
        if len(self.hair_chain.nodes) >= 2:
            tip = self.hair_chain.nodes[-1]
            sway = float(tip[0] - self.hair_chain.nodes[0][0])
        head_layer.draw_back_hair(painter, TH, P, sway=sway)

        # ---- 图层 2：后臂
        body_layer.draw_arm(painter, T, P, back=True, swing=arm_swing)

        # ---- 图层 3：躯干
        body_layer.draw_body(painter, T, P)

        # ---- 图层 4：围巾（环绕 + Verlet 垂尾）
        body_layer.draw_scarf(painter, T, P,
                              chain_points=self.scarf.points(),
                              chain_tangents=self.scarf.tangents())

        # ---- 图层 5：头部（脸 + 刘海 + 发丝 + 呆毛 + 花）
        head_layer.draw_head(painter, TH, P, tilt=self.body.tilt)

        # ---- 图层 6：面部（眼 / 眉 / 鼻 / 嘴 / 腮红）
        face_layer.draw_face(painter, TH, P, pad=p,
                             gaze=(self.gaze_x.value, self.gaze_y.value),
                             blink=self.blink.value,
                             talking=self._talking,
                             mouth_open=fp["mouth_open"], smile=fp["smile"],
                             mouth_w=fp["mouth_w"],
                             eye_open=fp["eye_open"],
                             lower_cut=fp["lower_cut"])

        # ---- 图层 7：前臂
        body_layer.draw_arm(painter, T, P, back=False, swing=arm_swing)

        return painter.done()

    # ---------------------------------------------------------- 静态渲染
    def render_static(self, pad: PAD, *, gaze=(0.0, 0.0),
                      talking: bool = False) -> Image.Image:
        """**纯函数**渲染：给定 PAD，结果确定（可复现验收）。

        用来离线导出表情表 / 状态对比图。
        """
        self.p_pleasure.set(pad.pleasure)
        self.p_arousal.set(pad.arousal)
        self.p_dominance.set(pad.dominance)
        self.gaze_x.set(gaze[0])
        self.gaze_y.set(gaze[1])
        self.blink.set(0.0)
        self._talking = bool(talking)
        self.breath = 0.0

        p = self._pad()
        bp = self.body_params(p)
        self.body.x = 0.0
        self.body.y = bp["y"]
        self.body.vx = self.body.vy = 0.0
        self.body.tilt = bp["tilt"]
        self.body.tilt_v = 0.0
        self.body.squash = bp["squash"]
        self.body.squash_v = 0.0

        T, TH = self._transforms()
        px, py = T(*SCARF_PIN)
        self.scarf.reset(px, py, 0.10, 1.0)
        for _ in range(30):
            self.scarf.pin(0, px, py)
            self.scarf.step(1.0 / 60.0, 0.0, 0.0)
        hx, hy = TH(CX - 34, 46)
        self.hair_chain.reset(hx, hy, 0.1, 1.0)
        return self.render(0.0, None)


__all__ = ["LayeredRenderer", "SCARF_PIN"]
