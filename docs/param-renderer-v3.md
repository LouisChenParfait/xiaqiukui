# v3 组件化分层渲染器（LayeredRenderer）

老大 2026-12-07 的规格：**放弃 v2 的纯 SDF 造型**，改成
「组件化分层渲染 + 物理/参数驱动」的混合方案。

> 背景：v2 用「距离场 + smooth-min」把头身四肢糊成一团色块，视觉表现力
> 不足以承载参考图那种精致造型。SDF 擅长软融合的团块，不擅长有明确
> 轮廓线、渐变体积感、复杂缠绕形状的部件。所以 v3 换回「每个部件一条
> 路径」的画法，但**驱动方式不变**：所有形状参数和物理目标仍然全部由
> 连续的 PAD 变量算出来。

---

## 0. 效果

五状态对比（idle / waiting / running / review / failed）：

![五状态](img/layered_states.png)

PAD 连续扫描（横轴愉悦度、纵轴激活度）——**中间任意一格都能出图**，
这就是「没有离散情绪标签」的证据：

![PAD 扫描](img/layered_pad_sweep.png)

视线跟随（瞳孔跟着鼠标走）：

![视线](img/layered_gaze.png)

状态切换的连续过程（身体弹簧过冲 + 围巾甩动）：

![过程](img/layered_process.png)

---

## 1. 分层与 Z 序

渲染严格按图层进行（`renderer.py:render`）：

| # | 图层 | 部件 | 说明 |
|---|------|------|------|
| 1 | 后发 | 发型外壳 + 发丝纹理 | 撑出头部的体积，画在脸后面 |
| 2 | 后臂 | 蓬袖 + 袖口 + 手 | 被躯干压住一半 |
| 3 | 躯干 | 腿 / 白袜 / 棕靴 / 百褶裙 / 毛衣 | 毛衣带下摆罗纹 |
| 4 | 围巾 | 环绕一圈 + Verlet 垂尾 | 垂尾是二级运动 |
| 5 | 头部 | 耳朵 / 脸 / 刘海 / 两侧发丝 / 呆毛 / 小红花 | 脸用径向渐变 |
| 6 | 面部 | 眼 / 眉 / 鼻 / 嘴 / 腮红 | 全部参数化 |
| 7 | 前臂 | 蓬袖 + 袖口 + 手 | 压在最上层 |

自检 `scripts/selftest_layered.py` 里有「Z 序分层」一项，直接给图层函数
打桩记录调用顺序，改坏了会立刻红。

---

## 2. 脸部参数化（重点）

### 2.1 眼睛 = 四层拆开画

`eye_white → iris → pupil → highlight`

**为什么必须拆**：整张眼睛贴图做不出视线跟随。瞳孔必须是一个能独立
移动的图层。

- 瞳孔坐标 = `gaze`（连续向量），来源是 **PAD 情绪 + 鼠标位置**：
  `gx = clamp(mouse_x + 0.10 * Pleasure)`，`gy = clamp(mouse_y - 0.10 * Dominance)`
- 虹膜层画在只有眼睛大小的独立小画布上，再用**眼白形状当遮罩**裁掉溢出
  （`face.py:_draw_one_eye`），所以瞳孔永远不会飘出眼眶
- 眼睛轮廓不是椭圆，是「上弧饱满 + 下弧可抬」的杏仁形：
  `lower_cut = 0.62 * max(0, Pleasure)` —— 开心时下眼睑抬起来，弯成笑眼

### 2.2 嘴巴 = 三次贝塞尔闭合曲线

`face.py:_draw_mouth`

| 参数 | 来源 | 效果 |
|------|------|------|
| 张开度 `mouth_open` | `max(0, 0.32*A + 0.20*P - 0.10 + 0.12*max(0,-D))` | 上下控制点分开 → 变成一个洞（看得见舌头） |
| 嘴角上扬 `smile` | `0.95*P + 0.12*D` | 两端控制点 y 变小 → 嘴角上翘；负值就是撇嘴 |
| 宽度 `mouth_w` | `1 + 0.24*P + 0.08*A` | 开心时嘴角往两边拉开 |

### 2.3 眉毛 / 腮红

- 眉毛：角度 `±0.55*A`、高度 `-3*A + 6*max(0,-P)`、弧度 `0.5 + 0.9*P`
- 腮红：浓度 `max(0,P)*0.95 + 0.12`，带斜线排线（参考图那种）

---

## 3. 物理：两级

### 一级：身体主弹簧（`physics.py:BodySpring`）

2D 位移 + 倾斜 + 挤压，**欠阻尼 0.42** → 目标突变时冲过头再弹回来，
这就是「活物感」的来源。

- `y = bob*0.5 - 3.2*D + 4.5*max(0,-D)`：挺拔 / 缩身
- `tilt = 0.035*A - 0.045*D`
- `squash = 1 + 0.022*A - 0.020*max(0,-P)`：激动拉伸、受挫压缩

窗口拖拽时桌宠适配层会给身体一个冲量（`LayeredPetRenderer.render`），
她会被甩一下。

### 二级：围巾垂尾（`physics.py:VerletChain`）

**位置 Verlet** 质点链（5 质点 × 13px），挂在脖子上：

```
x_new = x + (x - x_prev) * damping + a * dt^2
```

为什么不用弹簧链：弹簧链每个环节只能在自己轴上伸缩，做不出「甩」的
弧线；Verlet 质点有位置和约束，能画出自然的垂坠 + 飘摆。挂点跟着身体
位移走 → **身体先动，围巾晚半拍跟过去**。

---

## 4. 光影

aggdraw 1.3.19 没有渐变（`Brush` 只接受纯色），所以自己来：

1. 在部件**自己的包围盒**里画成纯色形状（alpha 就是形状）
2. numpy 生成径向渐变
3. 用形状 alpha 当遮罩，把渐变的 RGB 贴回去
4. 描边最后画（描边在渐变之后，才不会被染色）

脸 / 头发 / 毛衣 / 围巾都有径向渐变，光从右上来。

> 性能关键：**只算包围盒**，不整张 340×450 重算。
> 一开始整图算 + 整图合成，十几个部件就是 40ms/帧；改成包围盒之后
> 降到 21ms/帧。

---

## 5. PAD 映射表（没有离散分支）

「有点开心」和「很开心」是**同一套函数**的两个取值：

```
eye_open   = 1 + 0.26*A - 0.30*max(0,-P) + 0.10*max(0,P)
lower_cut  = 0.62*max(0,P)
mouth_open = max(0, 0.32*A + 0.20*P - 0.10 + 0.12*max(0,-D))
smile      = 0.95*P + 0.12*D
mouth_w    = 1 + 0.24*P + 0.08*A
```

完整对照表见 `logs/layered_params.txt`（由 `scripts/preview_layered.py`
自动生成），扫描图见 `logs/layered_pad_sweep.png`（5×5 网格，
横轴愉悦度、纵轴激活度）。

---

## 6. 接入

```powershell
# 桌宠窗口直接用 v3
.venv-clean\Scripts\python.exe desktop\pet_window.py --renderer layered

# 托盘菜单里三档循环切换：精灵表 -> 参数化 SDF(v2) -> 组件化分层(v3)
```

三套渲染器共存，原图集永远留着当 fallback。

---

## 7. 文件

```
desktop/layered/geometry.py    画布锚点（唯一真源）
desktop/layered/palette.py     配色 + Path2D 路径工具（moveto/lineto/cubic/
                              ellipse/round_rect/translated/bbox）
desktop/layered/gradients.py   径向/线性渐变 + 遮罩合成
desktop/layered/painter.py     绘制器：aggdraw + 局部图层合成
desktop/layered/physics.py     BodySpring / VerletChain
desktop/layered/head.py        后发 / 脸 / 刘海 / 发丝 / 呆毛 / 花
desktop/layered/layers.py      躯干 / 手臂 / 围巾
desktop/layered/face.py        眼 / 眉 / 鼻 / 嘴 / 腮红
desktop/layered/renderer.py    LayeredRenderer（Z 序 + PAD + 物理步进）
scripts/preview_layered.py     演示脚本（状态图 / PAD 扫描 / 视线 / 过程 GIF）
scripts/selftest_layered.py    自检（16 项）
```

---

## 8. 自检与性能

```powershell
.venv-clean\Scripts\python.exe scripts\selftest_layered.py
```

16 项全通过。实测 **21~22 ms/帧 → 45~48 FPS**（340×450，含径向渐变）。

---

## 9. 还没做的

- 第三阶段（老大标注为可选）：预生成质感片段 + 状态机交叉淡入
- 多套角色/换色（目前配色写死在 `palette.py`，没做成可配置项）
- 音频：v3 不碰音频，语音仍走原有链路
