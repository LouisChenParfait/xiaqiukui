# -*- coding: utf-8 -*-
"""一条命令给桌宠改名。

    python scripts/rename_pet.py --new-name 小柚 --short 柚     # 改名
    python scripts/rename_pet.py --new-name 小柚 --dry-run       # 先看会改哪些
    python scripts/rename_pet.py --check                         # 校验一致性

做法：
  * pet/petname.py 是唯一真源（NAME / SHORT）
  * 先改真源里的常量
  * 再把全仓库里的旧名字字面量替换掉
  * 记忆库先备份再改
  * 最后校验：旧名残留数必须为 0

中文字面量不可能出现在 Python 标识符里，所以直接文本替换对 .py 也是安全的
（只会动字符串、注释、docstring）。
"""
from __future__ import annotations

import argparse
import importlib.util
import re
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PETNAME_FILE = ROOT / 'pet' / 'petname.py'

SKIP_DIR_PREFIX = ('.venv', 'node_modules', '__pycache__', '.git', '.pytest_cache',
                   '.mypy_cache', '.workbuddy', 'dist', 'build', 'backups', 'logs')
SKIP_SUFFIX = {'.wav', '.png', '.jpg', '.jpeg', '.psd', '.pth', '.onnx', '.exe', '.dll',
               '.zip', '.pyc', '.ico', '.svg', '.mp3', '.mp4', '.safetensors', '.bin'}
TEXT_SUFFIX = {'.py', '.js', '.mjs', '.html', '.css', '.md', '.txt', '.cmd', '.bat',
               '.json', '.jsonl', '.yml', '.yaml', '.toml', '.ini'}


def read_current_names() -> tuple[str, str]:
    """从 pet/petname.py **求值后**读常量，而不是读源码文本。"""
    spec = importlib.util.spec_from_file_location('_haru_petname', PETNAME_FILE)
    if spec and spec.loader:
        mod = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(mod)
            return str(mod.NAME), str(mod.SHORT)
        except Exception:
            pass
    src = PETNAME_FILE.read_text(encoding='utf-8')
    m_name = re.search(r'^NAME\s*=\s*["\'](.*?)["\']', src, re.M)
    m_short = re.search(r'^SHORT\s*=\s*["\'](.*?)["\']', src, re.M)
    if not m_name:
        raise SystemExit('pet/petname.py 里找不到 NAME 常量')
    return m_name.group(1), (m_short.group(1) if m_short else m_name.group(1))


def collect_files(include_memory: bool = True) -> list[Path]:
    out: list[Path] = []
    for p in ROOT.rglob('*'):
        if not p.is_file():
            continue
        rel = p.relative_to(ROOT)
        if any(part.startswith(SKIP_DIR_PREFIX) or part in SKIP_DIR_PREFIX
               for part in rel.parts):
            continue
        if p.suffix.lower() in SKIP_SUFFIX:
            continue
        if p == PETNAME_FILE:
            continue
        if p.suffix.lower() not in TEXT_SUFFIX:
            continue
        if rel.parts and rel.parts[0] == 'scripts' and p.name.startswith('_'):
            continue   # 临时脚本，永远删不掉，不参与改名
        if p.name.startswith('memory_backup_'):
            continue
        if p.suffix.lower() == '.jsonl' and not (include_memory
                                                and rel.as_posix() == 'pet/memory.jsonl'):
            continue
        out.append(p)
    return sorted(out)


def name_variants(s: str) -> list[str]:
    """名字的所有写法：原样 + 一反斜杠转义 + 两反斜杠转义。

    压缩过的 JS（deskpet3d.html）和 bytes 字面量里的中文常写成反斜杠 uXXXX 的
    转义形式，纯文本替换抓不到，所以三种写法都要一起换。
    """
    if not s:
        return []
    bs = chr(92)
    one = ''.join(bs + 'u%04x' % ord(ch) for ch in s)
    return [s, one, one.replace(bs, bs + bs)]


def make_replacer(old_name: str, old_short: str, new_name: str, new_short: str):
    """一次性替换，避免新名被再替一遍。"""
    mapping = {}
    pairs = [(old_name, new_name)]
    if old_short and old_short != old_name:
        pairs.append((old_short, new_short))
    for o, n in pairs:
        for ov, nv in zip(name_variants(o), name_variants(n)):
            mapping[ov] = nv
    if not mapping:
        return lambda s: s
    # 长写法先匹配：两反斜杠版里含着一反斜杠版
    keys = sorted(mapping, key=len, reverse=True)
    pattern = re.compile('|'.join(re.escape(k) for k in keys))

    def repl(s: str) -> str:
        return pattern.sub(lambda m: mapping[m.group(0)], s)
    return repl


def count_name(txt: str, name: str) -> int:
    """一个名字在文本里出现多少次（原样 + 两种转义写法）。"""
    return sum(txt.count(v) for v in name_variants(name))


def read_text_keep(p: Path) -> str:
    with open(p, 'r', encoding='utf-8', newline='') as f:
        return f.read()


def write_text_keep(p: Path, txt: str) -> None:
    with open(p, 'w', encoding='utf-8', newline='') as f:
        f.write(txt)


def update_petname_file(new_name: str, new_short: str) -> bool:
    src = read_text_keep(PETNAME_FILE)
    out = re.sub(r'^(NAME\s*=\s*)["\'].*?["\']',
                 lambda m: m.group(1) + '"' + new_name + '"',
                 src, count=1, flags=re.M)
    out = re.sub(r'^(SHORT\s*=\s*)["\'].*?["\']',
                 lambda m: m.group(1) + '"' + new_short + '"',
                 out, count=1, flags=re.M)
    if out != src:
        write_text_keep(PETNAME_FILE, out)
    return out != src


def main() -> int:
    ap = argparse.ArgumentParser(description='一条命令给桌宠改名')
    ap.add_argument('--new-name', help='新全名，如 小柚')
    ap.add_argument('--short', help='新简称，如 柚；不填则从全名推导')
    ap.add_argument('--old-name', help='覆盖旧全名（一般不用）')
    ap.add_argument('--old-short', help='覆盖旧简称（一般不用）')
    ap.add_argument('--dry-run', action='store_true', help='只报告不写磁盘')
    ap.add_argument('--check', action='store_true', help='校验一致性')
    ap.add_argument('--no-memory', action='store_true', help='不动 pet/memory.jsonl')
    args = ap.parse_args()

    cur_name, cur_short = read_current_names()
    old_name = args.old_name or cur_name
    old_short = args.old_short or cur_short

    if args.check:
        files = collect_files()
        hits = 0
        touched = 0
        for p in files:
            try:
                txt = read_text_keep(p)
            except Exception:
                continue
            n = count_name(txt, cur_name) + (count_name(txt, cur_short) if cur_short != cur_name else 0)
            hits += n
            if n:
                touched += 1
        print('当前名字：%s / %s' % (cur_name, cur_short))
        print('出现次数：%d，涉及文件：%d / %d' % (hits, touched, len(files)))
        if hits == 0:
            print('!! 仓库里一个当前名字都没找到 —— 要么名字手改了 pet/petname.py 没跑改名，')
            print('   要么源码里还留着别的旧名。用 --old-name/--old-short 指定旧名再跑一次。')
        return 0

    if not args.new_name:
        print('--new-name 必填（或用 --check）')
        return 2

    new_name = args.new_name.strip()
    if args.short:
        new_short = args.short.strip()
    elif new_name.startswith('小') and len(new_name) > 2:
        new_short = new_name[1:]
    else:
        new_short = new_name
    if not new_name or not new_short:
        print('名字不能为空')
        return 2
    if new_name == old_name and new_short == old_short:
        print('名字没变，无需改')
        return 0

    repl = make_replacer(old_name, old_short, new_name, new_short)
    files = collect_files(include_memory=not args.no_memory)

    mem = ROOT / 'pet' / 'memory.jsonl'
    if mem.exists() and not args.no_memory and not args.dry_run:
        ts = time.strftime('%Y%m%d_%H%M%S')
        bak = ROOT / 'pet' / ('memory_backup_rename_%s.jsonl' % ts)
        shutil.copy2(mem, bak)
        print('记忆库已备份：%s' % bak.relative_to(ROOT).as_posix())

    changed = []
    total = 0
    for p in files:
        try:
            txt = read_text_keep(p)
        except Exception:
            continue
        new = repl(txt)
        if new == txt:
            continue
        n = count_name(txt, old_name) + (count_name(txt, old_short) if old_short != old_name else 0)
        total += n
        rel = p.relative_to(ROOT).as_posix()
        changed.append((rel, n))
        if not args.dry_run:
            write_text_keep(p, new)

    if not args.dry_run:
        update_petname_file(new_name, new_short)

    print('旧名：%s / %s   ->   新名：%s / %s' % (old_name, old_short, new_name, new_short))
    print('替换次数：%d，涉及文件：%d' % (total, len(changed)))
    for rel, n in changed:
        print('   %-52s %3d' % (rel, n))

    if args.dry_run:
        print('\n(dry-run，未写磁盘)')
        return 0

    leftover = 0
    for p in collect_files():
        try:
            txt = read_text_keep(p)
        except Exception:
            continue
        leftover += count_name(txt, old_name) + (count_name(txt, old_short) if old_short != old_name else 0)
    print('校验：旧名残留 %d 处' % leftover)
    return 0 if leftover == 0 else 1


if __name__ == '__main__':
    sys.exit(main())