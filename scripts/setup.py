# -*- coding: utf-8 -*-
"""一键准备运行环境。

    python scripts/setup.py            # 只体检，告诉你还差什么
    python scripts/setup.py --install  # 建 .venv + 装依赖
    python scripts/setup.py --all      # 再加上 clone 官方 Haru 仓库

它不做的事：下模型权重（十几 GB，太大不放这里），那个用
scripts/download_model.py 单独跑。
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VENV = ROOT / ".venv"
VENDOR = ROOT / "vendor" / "Haru"
HARU_REPO = "https://github.com/higurashi-ai/Haru"
MODEL_DIR = ROOT / "models" / "Haru-4B"
REF_VOICE = ROOT / "assets" / "voice.wav"

MIN_PY = (3, 10)
CUDA_INDEX = "https://download.pytorch.org/whl/cu128"


def ok(msg):
    print("[ ok ] " + msg)


def need(msg):
    print("[need] " + msg)


def warn(msg):
    print("[warn] " + msg)


def step(msg):
    print()
    print("== " + msg + " ==")


def venv_python():
    if os.name == "nt":
        return VENV / "Scripts" / "python.exe"
    return VENV / "bin" / "python"


def run(cmd):
    cmd = [str(c) for c in cmd]
    print("  $ " + " ".join(cmd))
    return subprocess.call(cmd)


def check_python():
    step("Python")
    if sys.version_info < MIN_PY:
        need("需要 Python >= 3.10，当前 " + sys.version.split()[0])
        return False
    ok(sys.version.split()[0] + "  " + sys.executable)
    return True


def check_venv():
    step("虚拟环境")
    exe = venv_python()
    if exe.is_file():
        ok(".venv 已就绪  " + str(exe))
        return True
    need(".venv 还没有，跑 scripts/setup.py --install")
    return False


def do_venv():
    step("创建 .venv")
    if run([sys.executable, "-m", "venv", str(VENV)]) != 0:
        need("venv 创建失败")
        return False
    ok(".venv 建好了")
    return True


def do_pip(torch_index=CUDA_INDEX, voice=False):
    step("装依赖")
    run([venv_python(), "-m", "pip", "install", "--upgrade", "pip"])
    if torch_index:
        print("  torch 走 " + torch_index + "（CPU 用户用 --torch-index none）")
        run([venv_python(), "-m", "pip", "install", "torch", "--index-url", torch_index])
    run([venv_python(), "-m", "pip", "install", "-r", str(ROOT / "requirements.txt")])
    if voice:
        run([venv_python(), "-m", "pip", "install", "-r", str(ROOT / "requirements-voice.txt")])
    ok("依赖装完了")
    return True


def do_vendor():
    step("官方仓库 vendor/Haru")
    if VENDOR.is_dir() and any(VENDOR.iterdir()):
        ok("已有 " + str(VENDOR))
        return True
    if shutil.which("git") is None:
        need("没找到 git，先装 Git")
        return False
    VENDOR.parent.mkdir(parents=True, exist_ok=True)
    if run(["git", "clone", "--depth", "1", HARU_REPO, str(VENDOR)]) != 0:
        need("clone 失败")
        return False
    ok("clone 好了")
    step("装官方依赖")
    for pkg in ("haru", "haru_llama"):
        target = VENDOR / pkg
        if not target.is_dir():
            warn("vendor/Haru/" + pkg + " 不存在，跳过")
            continue
        run([venv_python(), "-m", "pip", "install", "-e", str(target)])
    ok("官方依赖装完了")
    return True


def check_model():
    step("模型权重")
    if MODEL_DIR.is_dir():
        ok("已有 " + str(MODEL_DIR))
    else:
        need("缺 models/Haru-4B（十几 GB）")
        print("       python scripts/download_model.py")
    step("参考音")
    if REF_VOICE.is_file():
        ok("已有 " + str(REF_VOICE))
    else:
        need("缺 assets/voice.wav")
        print("       仓库里本来就带一份；如果被清掉了，跑 scripts/set_reference.py 换一个")


def main() -> int:
    ap = argparse.ArgumentParser(description="准备 Haru 桌宠的运行环境")
    ap.add_argument("--install", action="store_true", help="建 .venv 并装依赖")
    ap.add_argument("--vendor", action="store_true", help="clone 官方 Haru 仓库到 vendor/")
    ap.add_argument("--all", action="store_true", help="--install + --vendor")
    ap.add_argument("--voice", action="store_true", help="连开源 TTS 依赖一起装")
    ap.add_argument("--torch-index", default=CUDA_INDEX,
                    help="torch 的 wheel 源；CPU 用户传 none")
    args = ap.parse_args()

    print("Haru 桌宠 · 环境准备")
    print("仓库根目录 " + str(ROOT))

    good = check_python()

    if args.all or args.install:
        if not check_venv():
            do_venv()
        do_pip(torch_index=(None if args.torch_index.lower() in ("none", "") else args.torch_index),
               voice=args.voice)
        good = True

    if args.all or args.vendor:
        if not check_venv():
            need("先装依赖再建 vendor")
        else:
            do_vendor()
        good = True

    check_model()

    print()
    if good:
        print("下一步：")
        print("  python scripts/download_model.py    # 下模型权重")
        print("  scripts\\start_all.bat               # 起后端 + 桌宠")
    else:
        print("还差点东西，照上面的 [need] 提示补齐。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
