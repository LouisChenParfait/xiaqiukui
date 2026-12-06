"""v3 组件化渲染的画布锚点（唯一真源）。

坐标是照着参考图反推的（比例：头含发 166px，身体 240px，接近三头身）：

    画布      340 x 450
    发顶      y=22        下巴     y=192
    眼        y=146       嘴       y=179
    围巾      y=192..230  毛衣下摆 y=302
    百褶裙    y=296..346  脚底     y=432

所有图层都从这里取锚点。谁都不许再自己写一份 CX —— v2 就是这么把
NameError 反复坑出来的。
"""

from __future__ import annotations

W, H = 340, 450
CX = 170.0

# ---- 头部 --------------------------------------------------------------
FACE_CY = 126.0
FACE_RX = 70.0
FACE_RY = 66.0

HAIR_TOP = 22.0
HAIR_HW = 95.0
HAIR_TIP = 196.0

FLOWER_X = CX + 60.0
FLOWER_Y = 96.0

# ---- 五官 --------------------------------------------------------------
EYE_Y = 146.0
EYE_DX = 31.0
EYE_RX = 19.5
EYE_RY = 22.0

BROW_Y = 120.0
NOSE_Y = 163.0
MOUTH_Y = 179.0

# ---- 身体 --------------------------------------------------------------
NECK_Y = 194.0

SCARF_TOP = 192.0
SCARF_BOT = 230.0

SHOULDER_Y = 220.0
BODY_TOP = 206.0
BODY_BOT = 302.0
BODY_HW = 62.0

SKIRT_TOP = 296.0
SKIRT_BOT = 346.0
SKIRT_HW = 60.0

LEG_TOP = 330.0
LEG_HW = 11.0
KNEE_Y = 368.0

SOCK_TOP = 368.0
SOCK_BOT = 404.0

SHOE_TOP = 398.0
FOOT_Y = 432.0

__all__ = ["W", "H", "CX", "FACE_CY", "FACE_RX", "FACE_RY", "HAIR_TOP",
           "HAIR_HW", "HAIR_TIP", "FLOWER_X", "FLOWER_Y", "EYE_Y", "EYE_DX",
           "EYE_RX", "EYE_RY", "BROW_Y", "NOSE_Y", "MOUTH_Y", "NECK_Y",
           "SCARF_TOP", "SCARF_BOT", "SHOULDER_Y", "BODY_TOP", "BODY_BOT",
           "BODY_HW", "SKIRT_TOP", "SKIRT_BOT", "SKIRT_HW", "LEG_TOP",
           "LEG_HW", "KNEE_Y", "SOCK_TOP", "SOCK_BOT", "SHOE_TOP", "FOOT_Y"]
