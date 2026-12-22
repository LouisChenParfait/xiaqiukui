# -*- coding: utf-8 -*-
"""后端启动监督器：把 main.py 当子进程跑，崩了自动重试并说清原因。

为什么要有这个（两个坑都是真机踩出来的）
--------------------------------------------------
1. **cmd 批处理里写中文会被 cmd 当命令执行**。
   之前的 start_backend.cmd 里有这么一句
       echo [backend] 加载模型 + 开场预热，可能要一两分钟，别急着关窗口。
   cmd 读 UTF-8 批处理时按字节记位置、按字符解码，中文一多就对不上，
   于是把半句话当命令跑，报
       '一两分钟，别急着关窗口。' is not recognized as an internal or external command
   所以：**批处理只留纯 ASCII**，中文提示全部交给 Python 打印
   （Python 走 utf-8 stdout，chcp 65001 下显示正常）。

2. **后端崩在「加载模型」这一步**：
   上一个后端刚被强杀时，CUDA 上下文还在收尾，这时候再加载 CUDA DLL 会吃到
   access violation（0xC0000005，C 层崩，不留 traceback，只留 faulthandler 的栈）。
   所以重试前要先把显存等干净、并且多等一会儿，别 10 秒就硬上。

跑法：
    python scripts/run_backend.py --backend torch --asr base --log-file logs/backend.log
    python scripts/run_backend.py --banner      # 只打印启动横幅（给 start_all.bat 用）
"""

from __future__ import annotations

import argparse
import io
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _default_python() -> str:
    """找一个能用的解释器：先 .venv-clean，再 .venv，都没有就用当前这个。

    老大机器上 .venv 是空的（3.13，没装依赖），.venv-clean 才是全套；
    新克隆的机器只有 .venv（setup.py 建的），所以两个都要看。
    """
    for name in (".venv-clean", ".venv"):
        for parts in (("Scripts", "python.exe"), ("bin", "python")):
            p = ROOT / name / parts[0] / parts[1]
            if p.is_file():
                return str(p)
    return sys.executable


DEFAULT_PY = _default_python()

BANNER = [
    "=" * 60,
    "  Haru 桌宠 · 一键启动",
    "  后端(Haru-4B / MiniCPM 文本大脑 + 离线 ASR 记忆链) + 3D 桌宠(小柚)",
    "=" * 60,
    "",
]

# 退出码 -> 人话。Windows 上子进程崩了，returncode 是 NTSTATUS 取负。
CRASH_HINTS = {
    -1073741819: ("0xC0000005 访问冲突（C 层崩，不留 traceback）",
                 "最常见：上一个后端刚被强杀，CUDA 上下文还在收尾，"
                 "这时候再加载 CUDA DLL 就会炸。等久一点再试通常就好。"),
    -1073740791: ("0xC0000409 栈缓冲溢出 / 参数不对", ""),
    -1073741814: ("0xC0000006 非法指令", ""),
    -1073741510: ("0xC0000138 非法指令（Ctrl+C 之类）", ""),
}


def setup_console() -> None:
    """让控制台能显示中文。

    不靠批处理里的 chcp：那台机器上 PATH 少了 System32 时 chcp 会找不到，
    于是 Python 的 UTF-8 输出全是乱码。这里自己把控制台代码页设成 65001。
    """
    if os.name != "nt":
        return
    try:
        import ctypes
        k = ctypes.windll.kernel32
        k.SetConsoleOutputCP(65001)
        k.SetConsoleCP(65001)
    except Exception:
        pass


def _say(msg: str = "") -> None:
    print(msg, flush=True)


def gpu_memory_mb() -> int:
    """显卡当前占用的显存（MB）；查不到返回 -1。"""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=8)
        if out.returncode != 0:
            return -1
        vals = [int(v.strip()) for v in out.stdout.split() if v.strip().isdigit()]
        return max(vals) if vals else -1
    except Exception:
        return -1


def wait_for_gpu(timeout: float = 30.0) -> None:
    """等显存回落。

    上一个后端被强杀之后，它的显存要过一会儿才真正还给驱动；这段时间里
    新进程去初始化 CUDA，要么 OOM，要么直接 access violation。
    """
    deadline = time.time() + timeout
    last = -1
    while time.time() < deadline:
        used = gpu_memory_mb()
        if used < 0:
            return
        if used != last:
            _say("[backend] 当前显存占用 %d MB" % used)
            last = used
        if used < 4000:
            return
        time.sleep(2.0)


def child_env() -> dict:
    env = dict(os.environ)
    env.setdefault("HF_HUB_OFFLINE", "1")
    env.setdefault("PYTHONIOENCODING", "utf-8")
    env.setdefault("NO_PROXY", "127.0.0.1,localhost,::1,0.0.0.0")
    env["no_proxy"] = env.get("NO_PROXY", "")
    return env


def mark_log(log_file: str, text: str) -> None:
    """往后端日志里补一行标记。

    wait_backend.py 靠死标记判断「后端已经退了」，没有它老大就得干等 5 分钟。
    """
    try:
        p = Path(log_file)
        if not p.is_absolute():
            p = ROOT / p
        p.parent.mkdir(parents=True, exist_ok=True)
        with io.open(str(p), "a", encoding="utf-8") as f:
            f.write(text + chr(10))
    except Exception:
        pass


def tail_log(log_file: str, lines: int = 18) -> None:
    """把日志尾巴打出来，省得老大自己去翻文件。"""
    try:
        p = Path(log_file)
        if not p.is_absolute():
            p = ROOT / p
        if not p.is_file():
            return
        text = p.read_text(encoding="utf-8", errors="replace").splitlines()
        for line in text[-lines:]:
            _say("  | " + line)
    except Exception:
        pass


def run_backend(args: argparse.Namespace, passthrough: list) -> int:
    py = str(args.python or DEFAULT_PY)
    if not Path(py).is_file():
        py = sys.executable
    cmd = [py, "main.py",
           "--backend", args.backend,
           "--asr", args.asr,
           "--log-file", args.log_file]
    cmd.extend(passthrough)

    attempts = max(1, int(args.attempts))
    rc = 1
    for attempt in range(1, attempts + 1):
        if attempt > 1:
            # 等久一点：上一个后端刚被强杀时，CUDA 上下文还在收尾，
            # 这时候起新进程会撞出 0xC0000005 访问冲突（真机踩过 3 次）。
            # 10 秒不够，得给驱动几十秒。
            wait = 30 * attempt
            _say("")
            _say("[backend] 第 %d 次启动，等 %d 秒再试……" % (attempt, wait))
            wait_for_gpu(timeout=45.0)
            time.sleep(wait)
        _say("[backend] 起 Haru 后端（backend=%s，asr=%s）……" % (args.backend, args.asr))
        _say("[backend] 加载模型 + 开场预热，可能要一两分钟，别急着关窗口。")
        _say("[backend] 日志：%s" % args.log_file)
        _say("")
        try:
            rc = subprocess.call(cmd, cwd=str(ROOT), env=child_env())
        except KeyboardInterrupt:
            _say("[backend] 被中断，退出。")
            return 130
        if rc == 0:
            mark_log(args.log_file, "[backend] process exited (rc=0)")
            _say("[backend] 后端正常退出。")
            return 0
        hint = CRASH_HINTS.get(rc)
        _say("")
        _say("[backend] 后端退出码 %d。" % rc)
        if hint:
            _say("[backend] %s" % hint[0])
            if hint[1]:
                _say("[backend] %s" % hint[1])
        else:
            _say("[backend] 异常退出（不是 0）。")
        _say("[backend] 崩溃现场在 %s 里（faulthandler 抓的 C 层栈）。" % args.log_file)
        tail_log(args.log_file)
        if attempt >= attempts:
            break
    mark_log(args.log_file, "[backend] process exited (rc=%d)" % rc)
    _say("")
    _say("[backend] 连续 %d 次都起不来（最后退出码 %d）。" % (attempts, rc))
    return rc


def main() -> int:
    ap = argparse.ArgumentParser(description="Haru 后端启动监督器")
    ap.add_argument("--banner", action="store_true", help="只打印启动横幅")
    ap.add_argument("--backend", default="torch")
    # 默认 medium：base 档转写出来是繁体+乱码，会污染记忆（见 pet/asr.py）
    ap.add_argument("--asr", default="medium")
    ap.add_argument("--log-file", default="logs/backend.log")
    ap.add_argument("--attempts", type=int, default=3)
    ap.add_argument("--python", default="")
    args, rest = ap.parse_known_args()
    setup_console()
    if args.banner:
        for line in BANNER:
            _say(line)
        return 0
    return run_backend(args, rest)


if __name__ == "__main__":
    sys.exit(main())
