# -*- coding: utf-8 -*-
"""批处理里的中文提示都走这里。

为什么不在 .bat 里直接写中文：cmd 读 UTF-8 批处理时按字节记位置、按字符解码，
中文一多就对不上，于是把半句话当命令跑，报
    '一两分钟，别急着关窗口。' is not recognized as an internal or external command
所以批处理一律纯 ASCII，中文提示由这个脚本打印。

用法：
    python scripts/hint.py no_ref
"""
import os
import sys

HINTS = {
    "no_ref": "[提示] 未找到 assets/voice.wav：没有参考音频时音色会漂移、会蹦外语。",
    "env_not_ready": "环境未就绪：先按 README 建 venv、装 CUDA 版 torch 与 requirements.txt。",
    "mics_hint": "记下你要用的编号，然后： scripts/start_chat.bat --mic-device 编号",
}


def setup_console() -> None:
    """让控制台能显示中文（不依赖批处理里的 chcp）。"""
    if os.name != "nt":
        return
    try:
        import ctypes
        k = ctypes.windll.kernel32
        k.SetConsoleOutputCP(65001)
        k.SetConsoleCP(65001)
    except Exception:
        pass


def main() -> int:
    setup_console()
    key = sys.argv[1] if len(sys.argv) > 1 else ""
    text = HINTS.get(key, "")
    if text:
        print(text, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
