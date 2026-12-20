# -*- coding: utf-8 -*-
"""离线 ASR 的**独立进程**：faster-whisper 跑在单独一个进程里。

为什么必须独立进程
------------------
主进程（后端）里跑着 torch（4B / 122B 模型），它和 faster-whisper 背后的
ctranslate2 **都带 OpenMP 运行时**。同一个进程里初始化两套 OpenMP 会把
进程直接打挂——不是 Python 异常，是 C 层 abort，**不留任何 traceback**，
进程就这么凭空消失（真机事故 2026-12-17：后端停在「加载模型，跑开场预热…」
然后整个进程没了，只剩一个空 cmd 窗口）。

所以 ASR 单独一个进程，和本地大脑（pet/local_brain_server.py）一个思路：
主进程把音频喂进去，它把文字吐回来，两边彻底隔离，谁也碰不到谁。

协议（stdin / stdout）
---------------------
    主 -> 子：4 字节小端长度 + int16 小端 PCM（24kHz 单声道）
    子 -> 主：一行 JSON {"text": "..."}
    启动握手：子进程先写一行 {"ready": true, "model": "base"}

重采样（24k -> 16k）放在**子进程**里做：那边没有 torch，
scipy 想怎么用怎么用，不会再和主进程抢 OpenMP。
"""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pet.asr import AsrEngine          # noqa: E402


def _write(out, obj) -> None:
    out.write(json.dumps(obj, ensure_ascii=False).encode("utf-8") + b"\n")
    out.flush()


def main() -> int:
    model = sys.argv[1] if len(sys.argv) > 1 else "base"
    sample_rate = 24000
    if len(sys.argv) > 2:
        try:
            sample_rate = int(sys.argv[2])
        except ValueError:
            pass
    try:
        import numpy as np
    except Exception:
        return 1

    eng = AsrEngine(model)
    out = sys.stdout.buffer
    stdin = sys.stdin.buffer
    _write(out, {"ready": True, "model": model})

    while True:
        hdr = stdin.read(4)
        if not hdr or len(hdr) < 4:
            break
        n = struct.unpack("<I", hdr)[0]
        buf = bytearray()
        while len(buf) < n:
            chunk = stdin.read(n - len(buf))
            if not chunk:
                break
            buf.extend(chunk)
        if len(buf) < n:
            break
        try:
            pcm = np.frombuffer(bytes(buf), dtype="<i2").astype("float32") / 32768.0
            text = eng.transcribe(pcm, sample_rate)
        except Exception as exc:
            text = ""
            _write(out, {"error": str(exc)})
            continue
        _write(out, {"text": text})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
