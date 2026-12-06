"""合并 Range 下载的分片为完整 safetensors，支持中断续接。

不删除原分片——批量 unlink 会触发本机安全策略拦截（>=50 个）。
合并后可用 --verify 校验 safetensors 头。
"""

from __future__ import annotations

import json
import re
import struct
from pathlib import Path

root = Path(__file__).resolve().parent.parent
out = root / "models/Haru-4B/model.safetensors"
CHUNK = 8 * 1024 * 1024

parts = {}
for p in out.parent.glob(out.name + ".part*"):
    m = re.search(r"\.part(\d+)$", p.name)
    if m:
        parts[int(m.group(1))] = p

if not parts:
    raise SystemExit("没有找到分片")

max_idx = max(parts)
n_parts = max_idx + 1
prefix_len = 0
if out.exists():
    prefix_len = out.stat().st_size
    if prefix_len % CHUNK != 0:
        raise SystemExit(f"现有主文件大小 {prefix_len} 不是 {CHUNK} 的整数倍，无法安全续接")
    n_merged = prefix_len // CHUNK
    print(f"检测到已合并 {n_merged} 片（{prefix_len / 1e6:.0f} MB），从分片 {n_merged} 续接", flush=True)
else:
    missing = set(range(n_parts)) - set(parts)
    if missing:
        raise SystemExit(f"分片缺失：{sorted(missing)[:20]}")

tmp = out.with_suffix(".merging")
with tmp.open("wb") as w:
    if prefix_len:
        with out.open("rb") as r:
            while True:
                buf = r.read(4 * 1024 * 1024)
                if not buf:
                    break
                w.write(buf)
    start = prefix_len // CHUNK
    for i in range(start, n_parts):
        p = parts.get(i)
        if p is None:
            raise SystemExit(f"缺分片 {i}")
        w.write(p.read_bytes())
        if (i - start + 1) % 200 == 0:
            print(f"  已续接 {i - start + 1}/{n_parts - start}", flush=True)

size = tmp.stat().st_size
tmp.replace(out)
print(f"合并完成：{out} ({size / 1e9:.2f} GB)", flush=True)

if size == 0:
    raise SystemExit("空文件")
with out.open("rb") as f:
    head = f.read(8)
    if len(head) != 8:
        raise SystemExit("文件太短")
    hlen = struct.unpack("<Q", head)[0]
    if hlen > 100 * 1024 * 1024:
        raise SystemExit(f"safetensors header 长度异常：{hlen}")
    header = json.loads(f.read(hlen))
    print(f"safetensors 校验通过：header {hlen} 字节，{len(header)} 个张量条目", flush=True)
