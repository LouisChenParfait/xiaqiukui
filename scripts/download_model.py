"""多线程 Range 下载 Haru-4B 权重。

HF 不支持 HEAD 探测大小，用 Range: bytes=0-0 读 Content-Range。
代理用法（可选，仅在直连 HF 不通时需要）：
    python scripts/download_model.py --proxy http://127.0.0.1:18081
也可通过环境变量 HTTPS_PROXY / HTTP_PROXY 指定；两者都没有就直连。
"""

from __future__ import annotations

import argparse
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

URL = "https://huggingface.co/higurashi-ai/Haru-4B/resolve/main/model.safetensors"
CHUNK = 8 * 1024 * 1024  # 8 MB


def probe() -> int:
    headers = {"Range": "bytes=0-0", "User-Agent": "haru-pet-downloader"}
    with requests.get(URL, headers=headers, stream=True, timeout=(15, 60)) as r:
        r.raise_for_status()
        cr = r.headers.get("Content-Range", "")
        if "bytes 0-0/" not in cr:
            raise RuntimeError(f"无法探测文件大小，Content-Range={cr!r}，status={r.status_code}")
        return int(cr.split("/")[-1])


def fetch_range(start: int, end: int, path: Path, idx: int, retries: int = 4) -> None:
    part = path.with_name(path.name + f".part{idx}")
    want = end - start + 1
    for attempt in range(retries):
        try:
            headers = {"Range": f"bytes={start}-{end}", "User-Agent": "haru-pet-downloader"}
            with requests.get(URL, headers=headers, stream=True, timeout=(15, 90)) as r:
                if r.status_code not in (200, 206):
                    raise RuntimeError(f"HTTP {r.status_code}")
                buf = bytearray()
                for block in r.iter_content(chunk_size=256 * 1024):
                    if block:
                        buf.extend(block)
                if len(buf) != want:
                    raise RuntimeError(f"长度不符 {len(buf)} != {want}")
                part.write_bytes(buf)
                return
        except Exception as exc:
            if attempt == retries - 1:
                raise RuntimeError(f"分片 {idx} 失败: {exc}")
            time.sleep(1.5 * (attempt + 1))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="models/Haru-4B/model.safetensors")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--proxy", default="", help="可选 HTTP 代理，如 http://127.0.0.1:18081；也可用环境变量 HTTPS_PROXY")
    args = ap.parse_args()
    if args.proxy:
        os.environ["HTTP_PROXY"] = args.proxy
        os.environ["HTTPS_PROXY"] = args.proxy

    root = Path(__file__).resolve().parent.parent
    out = (root / args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and not args.force:
        print(f"已存在：{out} ({out.stat().st_size / 1e9:.2f} GB)，跳过。--force 强制重下")
        return 0

    print("探测文件大小…", flush=True)
    total = probe()
    print(f"文件大小 {total / 1e9:.2f} GB，{args.workers} 线程并发", flush=True)

    ranges = []
    s = 0
    idx = 0
    while s < total:
        e = min(s + CHUNK - 1, total - 1)
        ranges.append((s, e, idx))
        s = e + 1
        idx += 1

    done = 0
    lock = threading.Lock()

    def task(item):
        nonlocal done
        s, e, i = item
        fetch_range(s, e, out, i)
        with lock:
            done += 1
            print(f"  分片 {done}/{len(ranges)} 完成", flush=True)

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(task, r) for r in ranges]
        for f in as_completed(futures):
            f.result()

    with out.open("wb") as w:
        for _, _, i in ranges:
            part = out.with_name(out.name + f".part{i}")
            w.write(part.read_bytes())
            part.unlink()

    size = out.stat().st_size
    if size != total:
        raise RuntimeError(f"合并后大小不符 {size} != {total}")
    speed = size / 1e6 / max(time.time() - t0, 1)
    print(f"完成：{out} ({size / 1e9:.2f} GB)，平均 {speed:.1f} MB/s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
