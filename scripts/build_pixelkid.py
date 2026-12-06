"""把 AI 生成的像素精灵表切成可以直接播的动画帧（多角色）。

输入：art/src/<角色>_<动画>.jpg（多模态生成的单张精灵表）
输出：ui/assets/<角色>/<动画名>/<序号>.png + meta.json

关键点
------
1. 白底抠图：只抠掉**与画面边缘连通**的白，角色身上的白色（袜子、眼睛高光）
   不会被误抠。
2. 帧对齐：先把所有帧的 alpha 包围盒取并集，再**统一缩放系数**缩放，
   最后按「脚底对齐 + 水平居中」贴到同一张画布上。
   注意：不能每帧各自缩放到同样高度——跳跃帧抬手时包围盒更高，
   各自缩放会让角色在动画里忽大忽小。
3. 保留 16 位的硬像素感：用 NEAREST 缩放，不做平滑。

用法：
    .venv-clean\Scripts\python.exe scripts\build_pixelkid.py            # 全部有素材的角色
    .venv-clean\Scripts\python.exe scripts\build_pixelkid.py --char pixelcat
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "art" / "src"
ASSETS = ROOT / "ui" / "assets"

WHITE_THRESH = 232          # 通道值全 >= 此值算白
TARGET_H = 320              # 帧画布高度（像素）
MAX_CANVAS = 1200          # 画布边长硬上限（超过就报错，绝不硬开）
MAX_PIXELS = 4_000_000    # 画布像素总数硬上限（约 16MB 位图）

# 精灵表的分格方式（和生成时的提示词一一对应）
# fps 是「节奏」旋钮：太快会像抽风，太慢会像卡住。
# v3.1 实测后调慢一档（用户反馈：只调动画节奏和表情）。
COMMON_SHEETS = {
    "play":   {"cols": 2, "rows": 2, "fps": 6,  "loop": True},
    "lookup": {"cols": 3, "rows": 1, "fps": 3,  "loop": False},
    "talk":   {"cols": 2, "rows": 2, "fps": 8,  "loop": True},
    "wave":   {"cols": 2, "rows": 2, "fps": 7,  "loop": True},
    "stand":  {"cols": 2, "rows": 2, "fps": 4,  "loop": True},
}

# 每个角色：精灵表文件名前缀（art/src/<前缀>_<动画>.jpg）+ 立绘
CHARACTERS: dict[str, dict] = {
    "pixelkid": {
        "files": {
            "play": "pixelkid_play_v2.jpg", "lookup": "pixelkid_lookup_v2.jpg",
            "talk": "pixelkid_talk_v2.jpg", "wave": "pixelkid_wave_v2.jpg",
            "stand": "pixelkid_stand.jpg",
        },
        "portrait": "pixelkid_character.jpg",
    },
    "pixelcat": {
        "files": {
            "play": "pixelcat_play.jpg", "lookup": "pixelcat_lookup.jpg",
            "talk": "pixelcat_talk.jpg", "wave": "pixelcat_wave.jpg",
            "stand": "pixelcat_stand.jpg",
        },
        "portrait": "pixelcat_character.jpg",
    },
    "pixelboy": {
        "files": {
            "play": "pixelboy_play.jpg", "lookup": "pixelboy_lookup.jpg",
            "talk": "pixelboy_talk.jpg", "wave": "pixelboy_wave.jpg",
            "stand": "pixelboy_stand.jpg",
        },
        "portrait": "pixelboy_character.jpg",
    },
}


def strip_white(im: Image.Image) -> Image.Image:
    """抠掉与画面边缘连通的白底（角色身上的白色保留）。"""
    arr = np.array(im.convert("RGB"))
    white = np.all(arr >= WHITE_THRESH, axis=2)
    labels, _ = ndimage.label(white)
    edge = (set(np.unique(labels[0, :])) | set(np.unique(labels[-1, :]))
            | set(np.unique(labels[:, 0])) | set(np.unique(labels[:, -1])))
    edge.discard(0)
    bg = np.isin(labels, list(edge)) if edge else np.zeros_like(white)
    out = np.array(im.convert("RGBA"))
    out[:, :, 3] = np.where(bg, 0, 255).astype(np.uint8)
    return Image.fromarray(out, "RGBA")


def alpha_bbox(im: Image.Image):
    """内容包围盒。带 alpha 的用 alpha；纯 RGB 的按「非白即内容」算。"""
    if im.mode == "RGBA":
        a = np.array(im.getchannel("A"))
    else:
        arr = np.array(im.convert("RGB"))
        a = np.where(np.all(arr >= WHITE_THRESH, axis=2), 0, 255).astype(np.uint8)
    ys, xs = np.where(a > 8)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def cut_cells(path: Path, cols: int, rows: int) -> list[Image.Image]:
    """把精灵表切成 cols×rows 格。

    注意：**不能直接按整图四等分**。生成器经常把网格摆在偏右/偏下的
    位置（实测 pixelboy_talk 的 2×2 网格只占右边 3/4，左边整片空白），
    按整图切就会切出大片空白格，角色被挤到画布一角、画布还特别宽。
    所以先找整张图的内容范围，再在内容范围里等分。
    """
    im = Image.open(path).convert("RGB")
    bb = alpha_bbox(strip_white(im))
    if bb:
        x0, y0, x1, y1 = bb
    else:
        x0, y0, x1, y1 = 0, 0, im.width, im.height
    cw, ch = x1 - x0, y1 - y0
    cells = []
    for r in range(rows):
        for c in range(cols):
            cx0 = x0 + int(round(c * cw / cols))
            cx1 = x0 + int(round((c + 1) * cw / cols))
            cy0 = y0 + int(round(r * ch / rows))
            cy1 = y0 + int(round((r + 1) * ch / rows))
            cells.append(strip_white(im.crop((cx0, cy0, cx1, cy1))))
    return cells


def plan_anim(name: str, cells: list, spec: dict) -> dict:
    """只算几何，不建图。用来先验算尺寸，避免开出离谱的大画布。

    对齐策略（v3.3 定稿）：
      - **每帧按自己的内容居中**：生成器把同一角色在四个格子里摆得又散又不齐，
        硬套一个公共画布会把画布拉得极宽、角色挤在一边；
      - **脚底对齐**：所有帧的脚落在同一条线上，动画不会上下抖；
      - **统一缩放**：缩放系数按各帧身高的中位数算，角色不会忽大忽小。
    """
    boxes = [alpha_bbox(c) for c in cells]
    if not all(boxes):
        raise SystemExit(f"{name}: 有格子抠完背景后是空的")
    heights = [float(b[3] - b[1]) for b in boxes]
    med_h = float(np.median(heights))
    if med_h <= 1.0:
        raise SystemExit(f"{name}: 抠出来的内容高度只有 {med_h:.1f} 像素，素材不对？")
    scale = TARGET_H / med_h
    widths = [max(1, int(round((b[2] - b[0]) * scale))) for b in boxes]
    hs = [max(1, int(round(h * scale))) for h in heights]
    canvas_w = max(widths) + 8
    canvas_h = max(hs) + 12
    if canvas_w > MAX_CANVAS or canvas_h > MAX_CANVAS:
        raise SystemExit(f"{name}: 画布尺寸异常 {canvas_w}x{canvas_h}，已中止")
    if canvas_w * canvas_h > MAX_PIXELS:
        raise SystemExit(f"{name}: 画布像素数 {canvas_w * canvas_h} 超限，已中止")
    return {"boxes": boxes, "scale": scale, "canvas_w": canvas_w,
            "canvas_h": canvas_h, "widths": widths, "heights": hs,
            "med_h": med_h}


def build_anim(name: str, spec: dict, src: Path, out_dir: Path) -> dict:
    """切帧 + 按「脚底锚点」对齐。

    AI 生成的精灵表里，同一角色在四个格子里的站位常常不一样（实测 pixelcat
    的 stand 画布宽到 488 像素，角色还偏在右边）。这里用每个格子的
    「内容中心 x + 底边 y」当锚点，取中位数做基准，所有格子按脚底对齐到同一处：
    - 角色在画布里居中；
    - 各帧之间不会左右乱跳；
    - 抬手的动作还在（因为对齐的是脚，不是整块内容）。
    """
    if not src.exists():
        raise SystemExit(f"缺少素材：{src}")
    cells = cut_cells(src, spec["cols"], spec["rows"])
    plan = plan_anim(name, cells, spec)
    boxes = plan["boxes"]
    scale = plan["scale"]
    canvas_w = plan["canvas_w"]
    canvas_h = plan["canvas_h"]
    widths = plan["widths"]
    heights = plan["heights"]

    dst_dir = out_dir / name
    dst_dir.mkdir(parents=True, exist_ok=True)
    for old in dst_dir.glob("*.png"):
        old.unlink()

    frames: list = []
    for i, cell in enumerate(cells):
        canvas = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
        b = boxes[i]
        content = cell.crop(b)
        cw = widths[i]
        ch = heights[i]
        scaled = content.resize((cw, ch), Image.NEAREST)
        # 水平居中 + 脚底对齐
        px = (canvas_w - cw) // 2
        py = canvas_h - 12 - ch
        # paste 会自动裁掉越界的部分（alpha_composite 不行，负偏移会炸）
        canvas.paste(scaled, (px, py), scaled)
        frames.append(canvas)

    # 裁掉左右空白：AI 生成的各格站位不一致，画布会留出很宽的边，
    # 桌宠窗口只有 340 像素宽，留白太多角色会显得小、还会被裁掉。
    ux0, uy0, ux1, uy1 = None, None, None, None
    for fr in frames:
        bb = alpha_bbox(fr)
        if not bb:
            continue
        ux0 = bb[0] if ux0 is None else min(ux0, bb[0])
        uy0 = bb[1] if uy0 is None else min(uy0, bb[1])
        ux1 = bb[2] if ux1 is None else max(ux1, bb[2])
        uy1 = bb[3] if uy1 is None else max(uy1, bb[3])
    if ux0 is not None:
        pad = 6
        ux0 = max(0, ux0 - pad); uy0 = max(0, uy0 - pad)
        ux1 = min(canvas_w, ux1 + pad); uy1 = min(canvas_h, uy1 + pad)
        frames = [fr.crop((ux0, uy0, ux1, uy1)) for fr in frames]
        canvas_w, canvas_h = ux1 - ux0, uy1 - uy0
    for i, fr in enumerate(frames):
        fr.save(dst_dir / f"{i}.png")
    print(f"  {name}: {len(cells)} 帧 -> {canvas_w}×{canvas_h}  (fps={spec['fps']})")
    return {"dir": name, "fps": spec["fps"], "loop": spec["loop"],
            "frames": len(cells), "w": canvas_w, "h": canvas_h}


def build_character(cid: str, spec: dict, dry_run: bool = False) -> bool:
    out_dir = ASSETS / cid
    files = spec["files"]
    missing = [f for f in files.values() if not (SRC / f).exists()]
    if missing:
        print(f"[art] {cid}: 缺 {len(missing)} 张素材，先跳过（{missing[0]}…）")
        return False
    print(f"[art] {cid} -> {out_dir}")
    anims = {}
    for name, common in COMMON_SHEETS.items():
        s = dict(common)
        s["file"] = files[name]
        if dry_run:
            cells = cut_cells(SRC / files[name], s["cols"], s["rows"])
            plan = plan_anim(name, cells, s)
            print(f"  {name}: 计划画布 {plan["canvas_w"]}×{plan["canvas_h"]} "
                  f"(缩放 {plan["scale"]:.3f}，内容高 {plan["height"]:.0f}px，"
                  f"{plan["canvas_w"] * plan["canvas_h"] / 1e6:.2f} Mpx)")
            continue
        anims[name] = build_anim(name, s, SRC / files[name], out_dir)

    portrait_src = SRC / spec.get("portrait", "")
    if portrait_src.exists():
        p = strip_white(Image.open(portrait_src))
        b = alpha_bbox(p)
        if b:
            p = p.crop(b)
            h = min(TARGET_H, p.height)
            p = p.resize((max(1, int(p.width * h / p.height)), h), Image.NEAREST)
            p.save(out_dir / "portrait.png")
            print(f"  portrait: {p.width}×{p.height}")

    (out_dir / "meta.json").write_text(json.dumps(
        {"anims": anims, "portrait": "portrait.png"}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--char", default="", help="只构建某个角色（默认全部）")
    ap.add_argument("--dry-run", action="store_true",
                    help="只验算画布尺寸，不真的开图（防手滑）")
    a = ap.parse_args()
    ids = [a.char] if a.char else list(CHARACTERS.keys())
    ok = 0
    for cid in ids:
        if cid not in CHARACTERS:
            print("未知角色：", cid)
            continue
        if build_character(cid, CHARACTERS[cid], dry_run=a.dry_run):
            ok += 1
    print(f"[art] 完成 {ok}/{len(ids)} 个角色")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())