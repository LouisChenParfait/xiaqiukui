# -*- coding: utf-8 -*-
"""本机路径探测：别把「模型放哪」写死成绝对路径。

同一份模型在不同人的机器上位置不一样，所以按优先级找：

  1. 环境变量 HARU_LOCAL_BRAIN_MODEL
  2. 仓库内 models/MiniCPM5-1B
  3. 用户目录 hf_models/MiniCPM5-1B
  4. 各盘根目录 hf_models/MiniCPM5-1B

都找不到就返回 (2)，报错信息会指向一个明确的位置。
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

ENV_KEY = "HARU_LOCAL_BRAIN_MODEL"
MODEL_NAME = "MiniCPM5-1B"


def _candidates(name: str = MODEL_NAME):
    yield ROOT / "models" / name
    yield Path.home() / "hf_models" / name
    for letter in "CDEFG":
        # 注意：Path("D:") 是盘相对路径（anchor 只有 "D:"），必须写成 "D:/" 才是绝对路径
        yield Path(letter + ":/") / "hf_models" / name


def find_local_brain_model(name: str = MODEL_NAME) -> str:
    """返回本地小模型目录（军师用的那个）。找不到就用仓库内的默认位置。"""
    env = os.environ.get(ENV_KEY)
    if env:
        return env
    for cand in _candidates(name):
        try:
            if cand.is_dir():
                return str(cand)
        except OSError:
            continue
    return str(ROOT / "models" / name)
