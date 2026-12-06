r"""v3 组件化渲染器的演示脚本（老大要的「参数控制表情和物理的过程」）。

产出（都在 logs/ 下）：

  layered_states.png     五个状态并排对比（idle/waiting/running/review/failed）
  layered_pad_sweep.png  PAD 连续扫描图：愉悦度 x 激活度 5x5 网格，
                         证明「有点开心」和「很开心」是同一套参数的插值
  layered_gaze.png       视线跟随演示条（瞳孔随鼠标移动）
  layered_process.png    状态切换的关键帧横排（看弹簧过冲/回弹）
  layered_process.gif    状态切换的连续过程（身体惯性 + 围巾甩动）
  layered_params.txt     PAD -> 派生参数对照表（每个表情参数怎么算出来的）

用法：
    .venv-clean\Scripts\python.exe scripts\preview_layered.py
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from PIL import Image, ImageDraw, ImageFont

from desktop.layered.renderer import LayeredRenderer
from desktop.param.pad import PAD, STATE_PAD, pad_for_state

LOGS = ROOT / "logs"
BG = (243, 238, 231, 255)
HEAD_BOX = (62, 8, 278, 212)          # 头部裁剪框（做表情图用）
FACE_BOX = (92, 92, 248, 200)         # 眼部特写框


def _font(size: int):
    for path in (r"C:\Windows\Fonts\msyh.ttc",
                 r"C:\Windows\Fonts\simhei.ttf",
                 r"C:\Windows\Fonts\msyhbd.ttc",
                 r"C:\Windows\Fonts\arial.ttf"):
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    return ImageFont.load_default()


def _on_bg(img: Image.Image) -> Image.Image:
    bg = Image.new("RGBA", img.size, BG)
    bg.alpha_composite(img)
    return bg.convert("RGB")


def _label(canvas: Image.Image, xy, text, size=18, color=(60, 48, 40)):
    d = ImageDraw.Draw(canvas)
    d.text(xy, text, font=_font(size), fill=color)


def sheet_states(r: LayeredRenderer) -> Path:
    """五个状态并排。"""
    states = ["idle", "waiting", "running", "review", "failed"]
    titles = {
        "idle": "待机 idle",
        "waiting": "等待 waiting",
        "running": "干活 running",
        "review": "完成 review",
        "failed": "出错 failed",
    }
    w, h = 340, 450
    head = 46
    out = Image.new("RGB", (w * len(states), h + head), BG)
    for i, st in enumerate(states):
        pad = STATE_PAD[st]
        img = _on_bg(r.render_static(pad))
        out.paste(img, (i * w, head))
        _label(out, (i * w + 12, 10), titles[st], 20)
        _label(out, (i * w + 12, head + h - 22),
               "P%+.2f A%+.2f D%+.2f" % pad.as_tuple(), 13, (120, 104, 92))
    p = LOGS / "layered_states.png"
    out.save(p)
    return p


def sheet_pad_sweep(r: LayeredRenderer) -> Path:
    """PAD 连续扫描：行=激活度，列=愉悦度。

    这一张是「没有离散情绪」的证据：网格里每格都是同一套函数的输出，
    中间任意一格都能出图。
    """
    vals = [-1.0, -0.5, 0.0, 0.5, 1.0]
    bw, bh = HEAD_BOX[2] - HEAD_BOX[0], HEAD_BOX[3] - HEAD_BOX[1]
    left, top = 92, 54
    out = Image.new("RGB", (left + bw * len(vals), top + bh * len(vals) + 34),
                    BG)
    for r_i, ar in enumerate(vals):
        for c_i, pl in enumerate(vals):
            img = r.render_static(PAD(pl, ar, 0.0)).crop(HEAD_BOX)
            out.paste(_on_bg(img), (left + c_i * bw, top + r_i * bh))
    d = ImageDraw.Draw(out)
    for c_i, pl in enumerate(vals):
        _label(out, (left + c_i * bw + bw // 2 - 26, 24),
               "P%+.1f" % pl, 16, (90, 76, 66))
    for r_i, ar in enumerate(vals):
        _label(out, (8, top + r_i * bh + bh // 2 - 10),
               "A%+.1f" % ar, 16, (90, 76, 66))
    _label(out, (left, 8), "PAD 连续扫描（横轴愉悦度 / 纵轴激活度）："
                            "同一套参数的插值，没有离散情绪标签", 18)
    p = LOGS / "layered_pad_sweep.png"
    out.save(p)
    return p


def sheet_gaze(r: LayeredRenderer) -> Path:
    """视线跟随：瞳孔跟着 gaze 连续移动。"""
    steps = [(-1.0, 0.0), (-0.6, -0.4), (-0.2, 0.3), (0.2, -0.3),
             (0.6, 0.4), (1.0, 0.0)]
    bw, bh = FACE_BOX[2] - FACE_BOX[0], FACE_BOX[3] - FACE_BOX[1]
    out = Image.new("RGB", (bw * len(steps), bh + 52), BG)
    for i, (gx, gy) in enumerate(steps):
        img = r.render_static(PAD(0.2, 0.1, 0.0), gaze=(gx, gy)).crop(FACE_BOX)
        out.paste(_on_bg(img), (i * bw, 40))
        _label(out, (i * bw + 10, 12),
               "gaze(%+.1f,%+.1f)" % (gx, gy), 14, (90, 76, 66))
    _label(out, (8, 0), "视线跟随：瞳孔坐标 = PAD 情绪 + 鼠标位置（连续向量）",
           17)
    p = LOGS / "layered_gaze.png"
    out.save(p)
    return p


def process(r: LayeredRenderer):
    """状态切换的连续过程：身体弹簧过冲 + 围巾 Verlet 甩动。"""
    seq = [(0, "idle"), (22, "failed"), (50, "review"), (82, "idle")]
    dt = 1.0 / 25.0
    frames = []
    keys = []
    target = pad_for_state("idle")
    for i in range(110):
        for at, st in seq:
            if i == at:
                target = pad_for_state(st)
                keys.append((i, st))
        r.update(dt, target)
        frames.append(_on_bg(r.render(i * dt, None)))

    # 关键帧横排
    picks = [0, 16, 24, 34, 48, 56, 66, 88]
    w, h = 340, 450
    out = Image.new("RGB", (w * len(picks), h + 46), BG)
    for i, fi in enumerate(picks):
        out.paste(frames[fi], (i * w, 46))
        _label(out, (i * w + 12, 12), "t=%.2fs" % (fi * dt), 16, (90, 76, 66))
    p_png = LOGS / "layered_process.png"
    out.save(p_png)

    # GIF
    gif = frames[::2]
    p_gif = LOGS / "layered_process.gif"
    gif[0].save(p_gif, save_all=True, append_images=gif[1:],
                duration=80, loop=0, optimize=True)
    return p_png, p_gif


def dump_params(r: LayeredRenderer) -> Path:
    """PAD -> 派生参数对照表。"""
    lines = []
    lines.append("PAD -> 派生参数映射表（v3 组件化渲染）")
    lines.append("=" * 78)
    lines.append("")
    lines.append("一、五个状态的目标 PAD")
    for st in ("idle", "waiting", "running", "review", "failed"):
        p = STATE_PAD[st]
        lines.append("  %-9s P%+.2f  A%+.2f  D%+.2f" % ((st,) + p.as_tuple()))
    lines.append("")
    lines.append("二、每个状态解出来的表情/物理参数")
    lines.append("  %-9s %-28s %-22s %-10s" % ("状态", "眼神(张开/笑眼)",
                                                "嘴(张开/上扬/宽)", "身体"))
    for st in ("idle", "waiting", "running", "review", "failed"):
        p = STATE_PAD[st]
        fp = r.face_params(p)
        bp = r.body_params(p)
        lines.append("  %-9s %-28s %-22s %-10s" % (
            st,
            "%.2f / %.2f" % (fp["eye_open"], fp["lower_cut"]),
            "%.2f / %+.2f / %.2f" % (fp["mouth_open"], fp["smile"],
                                     fp["mouth_w"]),
            "y=%+.1f tilt=%+.3f sq=%.3f" % (bp["y"], bp["tilt"], bp["squash"])))
    lines.append("")
    lines.append("三、愉悦度连续扫描（arousal=0, dominance=0）")
    lines.append("  %-8s %-10s %-10s %-10s %-10s" % ("P", "眼张开", "笑眼",
                                                      "嘴张开", "嘴角"))
    for pl in (-1.0, -0.5, 0.0, 0.5, 1.0):
        fp = r.face_params(PAD(pl, 0.0, 0.0))
        lines.append("  %+-8.2f %-10.3f %-10.3f %-10.3f %+-10.3f" % (
            pl, fp["eye_open"], fp["lower_cut"], fp["mouth_open"],
            fp["smile"]))
    lines.append("")
    lines.append("四、激活度连续扫描（pleasure=0, dominance=0）")
    lines.append("  %-8s %-10s %-10s %-10s %-10s" % ("A", "眼张开", "嘴张开",
                                                      "身体位移", "手臂摆角"))
    for ar in (-1.0, -0.5, 0.0, 0.5, 1.0):
        fp = r.face_params(PAD(0.0, ar, 0.0))
        bp = r.body_params(PAD(0.0, ar, 0.0))
        lines.append("  %+-8.2f %-10.3f %-10.3f %-10.2f %-10.2f" % (
            ar, fp["eye_open"], fp["mouth_open"], bp["y"], bp["arm_swing"]))
    lines.append("")
    lines.append("五、物理层")
    lines.append("  身体一级：BodySpring（频率 2.4Hz，阻尼 0.42 欠阻尼 -> 冲过头再弹回）")
    lines.append("  围巾二级：VerletChain 位置积分 5 质点 x 13px，"
                 "挂点跟着身体走 -> 身体先动、围巾晚半拍")
    lines.append("  眨眼：激活度越高眨得越勤（间隔 1.6 + 2.6*(1-A) 秒）")
    lines.append("  视线：瞳孔偏移 = clamp(鼠标方向 + 0.10*Pleasure)，"
                 "再经 4.2Hz 弹簧平滑")
    txt = "\n".join(lines)
    p = LOGS / "layered_params.txt"
    p.write_text(txt, encoding="utf-8")
    return p


def main() -> int:
    LOGS.mkdir(parents=True, exist_ok=True)
    r = LayeredRenderer()
    t0 = time.time()
    out = []
    out.append(sheet_states(r))
    out.append(sheet_pad_sweep(r))
    out.append(sheet_gaze(r))
    png, gif = process(r)
    out.append(png)
    out.append(gif)
    out.append(dump_params(r))

    # 性能
    tgt = pad_for_state("idle")
    t1 = time.time()
    n = 30
    for i in range(n):
        r.update(1 / 25.0, tgt)
        r.render(i * 0.04, None)
    el = (time.time() - t1) / n
    for p in out:
        print("  写出 %s" % p.relative_to(ROOT))
    print("渲染性能：%.1f ms/帧 -> %.1f FPS" % (el * 1000, 1 / el))
    print("总耗时 %.1fs" % (time.time() - t0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
