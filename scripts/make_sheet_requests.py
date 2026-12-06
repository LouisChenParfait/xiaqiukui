"""按已有模板，为新角色批量拼装精灵表生成请求。

用法：
    python scripts/make_sheet_requests.py --cat-url <url> --boy-url <url> --out art/requests/sheets_chars.json

沿用 art/requests/sheets_v2.json + stand.json 的提示词，只替换：
  - 参考图 URL（新角色设定图）
  - output_file 前缀
  - 英文人称代词（cat=她 / boy=他）
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _swap(text: str, female: bool) -> str:
    """把模板里的英文人称代词换成目标角色的。"""
    if female:
        return text
    for a, b in (("She ", "He "), ("she ", "he "), ("her ", "his "),
                 ("Her ", "His "), ("hers ", "his ")):
        text = text.replace(a, b)
    return text


def build(cat_url: str, boy_url: str) -> dict:
    templates: list = []
    for fname in ("sheets_v2.json", "stand.json"):
        path = ROOT / "art" / "requests" / fname
        data = json.loads(path.read_text(encoding="utf-8"))
        for req in data["requests"]:
            templates.append(req)

    out = []
    for tag, url, female in (("pixelcat", cat_url, True),
                              ("pixelboy", boy_url, False)):
        for req in templates:
            base = str(req.get("output_file", "sheet"))
            anim = base.split("_", 1)[1] if "_" in base else base
            if anim.endswith("_v2"):
                anim = anim[:-3]
            item = {
                "prompt": _swap(req["prompt"], female),
                "aspect_ratio": req.get("aspect_ratio", "2:1"),
                "area": req.get("area", "2K"),
                "reference_images": [{"url": url, "mime_type": "image/jpeg"}],
                "output_file": tag + "_" + anim,
            }
            out.append(item)
    return {"requests": out}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cat-url", required=True)
    ap.add_argument("--boy-url", required=True)
    ap.add_argument("--out", default="art/requests/sheets_chars.json")
    ap.add_argument("--only", default="", help="只输出某个角色（pixelcat / pixelboy）")
    a = ap.parse_args()
    data = build(a.cat_url, a.boy_url)
    if a.only:
        data["requests"] = [r for r in data["requests"]
                             if r["output_file"].startswith(a.only + "_")]
    reqs = data["requests"]
    path = ROOT / a.out
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[art] 写入", path, "共", len(reqs), "个请求")
    for r in reqs:
        print("  -", r["output_file"], r["aspect_ratio"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())