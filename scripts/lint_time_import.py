r"""静态检查：用了 time.xxx 但没 import time 的文件。

真机事故（2026-12-17）：pet/player.py 只写了 from time import monotonic，
但 _open_stream() 里用了 time.sleep(0.8)。首选输出设备一超时，
就走「首选重试」分支 -> NameError -> 播放器整个起不来 -> 她有字没声。
Windows 音频栈一抽风就会踩到，所以这个坑必须被自动拦住。

    python scripts\lint_time_import.py [目录]
"""

import ast
import os
import sys


def check_file(path):
    """返回 (time 问题列表, 其它问题列表)。"""
    try:
        src = open(path, "r", encoding="utf-8").read()
    except Exception as exc:
        return [], ["%s: 读不了 %s" % (path, exc)]
    try:
        tree = ast.parse(src, filename=path)
    except SyntaxError as exc:
        # 老脚本本来就有语法错误，不算这次的锅，只是提醒一下
        return [], ["%s: 语法错误 %s（与 time 无关）" % (path, exc)]

    has_module = any(isinstance(n, ast.Import)
                     and any(a.name == "time" for a in n.names)
                     for n in ast.walk(tree))
    # 注意：from time import monotonic 只带进 monotonic，不带进 time
    problems = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            v = node.value
            if (isinstance(v, ast.Name) and v.id == "time"
                    and not has_module):
                problems.append("%s:%d: 用了 time.%s 但没有 import time"
                                % (path, node.lineno, node.attr))
    return sorted(set(problems)), []


def main(argv):
    roots = argv[1:] or [os.path.dirname(os.path.dirname(
        os.path.abspath(__file__)))]
    bad = []
    other = []
    for root in roots:
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames
                           if d not in (".venv", ".venv-clean", ".venv-haru",
                                        "__pycache__", "node_modules", ".git",
                                        "models", "vendor", "ui")]
            for fn in filenames:
                if fn.endswith(".py"):
                    b, o = check_file(os.path.join(dirpath, fn))
                    bad.extend(b)
                    other.extend(o)
    for b in bad:
        print("[time] " + b)
    for o in other:
        print("[其它] " + o)
    print("\n%s" % ("发现 %d 处 time 导入问题" % len(bad) if bad
                    else "OK：没有「用了 time. 却没 import time」的文件"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
