# -*- coding: utf-8 -*-
"""桌宠的名字 —— 全仓库唯一真源。

改名字只需要一条命令：

    python scripts/rename_pet.py --new-name 小柚 --short 柚

那条命令会：
  1. 把本文件的 NAME / SHORT 换成新名字
  2. 全仓库（源码 / 文档 / 记忆库）里出现的旧名字字面量一并替换
  3. 校验：旧名字一个不剩，新名字与本文件完全一致

所以：**别处不要再硬写名字**，需要用名字的一律从这里取。

名字的「内部 id」（persona id 'tuan'、文件名 pet-tuan.html）不随改名动，
那是给程序用的稳定键；只有给人看的字面量会变。
"""
from __future__ import annotations

NAME = "小团团"    # 全名：自称、窗口标题、台词里
SHORT = "团团"     # 简称：历史台词前缀、菜单短名


def display_name() -> str:
    """全名。"""
    return NAME


def short_name() -> str:
    """简称。"""
    return SHORT


def all_names() -> list[str]:
    """全部名字变体（长的放前面）。"""
    out = [NAME]
    if SHORT and SHORT != NAME:
        out.append(SHORT)
    return out