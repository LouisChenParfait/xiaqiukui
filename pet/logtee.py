"""控制台 + 文件双写日志，顺便用 faulthandler 抓 C 层崩溃。

为什么要有这个：
    真机事故——后端窗口「空的」，一个字都没有，进程就没了。
    Python 层的异常都会打 traceback，但 OpenMP / ctranslate2 / torch 这类
    库在 C 层 abort（SIGABRT）或段错误时，Python 根本来不及抛异常，
    窗口里就只剩一片空白。

    faulthandler.enable(file=...) 能在 SIGABRT / SIGSEGV / SIGFPE 时
    把 C 栈打到文件里；配合 stdout 双写，日志文件就是「死因现场」。

用法：
    from pet.logtee import install
    install("logs/backend.log")     # 之后再 print 的都进文件
"""

import faulthandler
import io
import os
import sys


class _Tee(io.TextIOBase):
    """同时写两个流：控制台 + 文件。文件写失败不许影响控制台。"""

    def __init__(self, primary, mirror):
        self._primary = primary
        self._mirror = mirror

    def write(self, s):
        for h in (self._primary, self._mirror):
            try:
                h.write(s)
            except Exception:
                pass
        return len(s)

    def flush(self):
        for h in (self._primary, self._mirror):
            try:
                h.flush()
            except Exception:
                pass

    def isatty(self):
        try:
            return bool(self._primary.isatty())
        except Exception:
            return False

    def fileno(self):
        return self._primary.fileno()

    def writable(self):
        return True

    def readable(self):
        return False

    def seekable(self):
        return False


def install(path):
    """把 stdout/stderr 双写进 path，并让 faulthandler 也写进同一个文件。

    返回打开的文件对象（调用方自己负责 close），失败返回 None。
    """
    if not path:
        return None
    try:
        path = os.path.abspath(path)
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        fh = open(path, "a", encoding="utf-8", errors="replace")
    except Exception:
        return None

    sys.stdout = _Tee(sys.stdout, fh)
    sys.stderr = _Tee(sys.stderr, fh)

    # C 层崩溃（SIGABRT/SIGSEGV）在这里留栈，别再让窗口变空白
    try:
        faulthandler.enable(file=fh, all_threads=True)
    except Exception:
        pass

    try:
        sys.stdout.write("[logtee] 日志已开启：%s\n" % path)
        sys.stdout.flush()
    except Exception:
        pass
    return fh
