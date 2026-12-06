"""参数化渲染预览：把每个状态渲染成一张图，排成一张对比表。

用法：
    python scripts/preview_param.py
    -> logs/param_preview.png
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "desktop"))

from PIL import Image, ImageDraw

from param.pad import STATE_PAD, pad_for_state
from param.renderer import ParamRenderer


def main() -> int:
    r = ParamRenderer(seed=42)
    states = ["idle", "waiting", "running", "review", "failed"]
    tiles = []
    t0 = time.time()
    for name in states:
        pad = pad_for_state(name)
        img = r.render_static(pad, elapsed=1.7)
        tiles.append((name, img))
    dt = (time.time() - t0) / max(1, len(states))

    w, h = tiles[0][1].size
    sheet = Image.new("RGBA", (w * len(tiles), h + 22), (250, 248, 244, 255))
    d = ImageDraw.Draw(sheet)
    for i, (name, img) in enumerate(tiles):
        sheet.alpha_composite(img, (i * w, 22))
        d.text((i * w + 8, 5), "%s %s" % (name, pad_for_state(name)), fill=(40, 36, 33, 255))
    out = ROOT / "logs" / "param_preview.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    print("每帧 %.1f ms -> %s" % (dt * 1000, out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
