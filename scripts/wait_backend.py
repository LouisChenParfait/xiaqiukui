r"""等后端就绪：轮询 /status，成功退出码 0，超时或后端中途死掉返回 1。

给 scripts\start_all.bat 用。以前它死等 3 秒就起桌宠窗口，
后端还在加载模型，桌宠只能退回 file://，EventSource 被跨域拒掉——
表现就是「她不说话、气泡不冒」。现在改成真等 /status 回 ok。

    python scripts\wait_backend.py [port] [timeout_seconds] [--log-file PATH] [--dead-marker TEXT]

--dead-marker：日志里出现这段文字就说明后端进程已经退了（_start_backend.cmd
在 python 退出后补的那行），立刻放弃等待，别让老大干等五分钟。
"""

import argparse
import json
import os
import sys
import time
import urllib.request


def _opener():
    # 本机回环，别让代理环境变量（HTTP_PROXY 之类）插一脚
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _log_has_marker(log_file, marker):
    if not log_file or not marker:
        return False
    try:
        if not os.path.isfile(log_file):
            return False
        with open(log_file, "r", encoding="utf-8", errors="replace") as f:
            return marker in f.read()
    except Exception:
        return False


def wait(port=8999, timeout=240.0, log_file="", dead_marker="", quiet=False):
    url = "http://127.0.0.1:%d/status" % int(port)
    op = _opener()
    t0 = time.time()
    last = "还没连上"
    while time.time() - t0 < timeout:
        if _log_has_marker(log_file, dead_marker):
            if not quiet:
                print("[wait] 后端进程已经退了（见 %s），不等了" % log_file,
                      flush=True)
            return False
        try:
            with op.open(url, timeout=3) as r:
                body = r.read().decode("utf-8", "replace")
            try:
                data = json.loads(body)
            except Exception:
                data = {}
            if data.get("ready"):
                if not quiet:
                    print("[wait] 后端就绪，用时 %.1fs" % (time.time() - t0),
                          flush=True)
                return True
            last = body[:160]
        except Exception as exc:
            last = "%s: %s" % (type(exc).__name__, exc)
        time.sleep(1.0)
    if not quiet:
        print("[wait] 等后端超时（%.0fs）：%s" % (timeout, last), flush=True)
    return False


def main(argv=None):
    ap = argparse.ArgumentParser(description="等 Haru 后端就绪")
    ap.add_argument("port", nargs="?", type=int, default=8999)
    ap.add_argument("timeout", nargs="?", type=float, default=240.0)
    ap.add_argument("--log-file", default="")
    ap.add_argument("--dead-marker", default="")
    args = ap.parse_args(argv)
    ok = wait(args.port, args.timeout, args.log_file, args.dead_marker)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
