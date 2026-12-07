"""把 Haru 后端收工停掉，把模型占用的内存/显存还回系统。

桌宠窗口右键菜单里的「退出并释放后端内存」走的是同一个 /shutdown 端点；
这个脚本是命令行版本 —— 后端不在桌宠窗口旁边、或者窗口已经关掉了也能用。

    python scripts/stop_backend.py            # 默认 8999
    python scripts/stop_backend.py --port 9000

后端收到后会收工退出（模型 / 音频 / 麦克风全放掉），几十 GB 内存立刻回来。
"""

import argparse
import json
import sys
import urllib.request


def stop(port: int, timeout: float = 8.0) -> int:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    url = f"http://127.0.0.1:{port}/shutdown"
    try:
        req = urllib.request.Request(url, data=b"{}",
                                     headers={"Content-Type": "application/json"})
        with opener.open(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", "replace")
        print(f"[stop] 后端已收到关闭指令：{body}")
        print("[stop] 它会在下一轮主循环收工，模型内存正在释放……")
        return 0
    except Exception as exc:
        reason = str(exc)
        if "refused" in reason or "10061" in reason:
            print(f"[stop] {port} 端口没有后端在跑，没什么要释放的。")
            return 0
        print(f"[stop] 失败：{reason}")
        return 1


def main() -> int:
    ap = argparse.ArgumentParser(description="停止 Haru 后端并释放模型内存")
    ap.add_argument("--port", type=int, default=8999, help="后端 HTTP 端口（默认 8999）")
    ap.add_argument("--timeout", type=float, default=8.0, help="请求超时秒数")
    args = ap.parse_args()
    return stop(args.port, args.timeout)


if __name__ == "__main__":
    sys.exit(main())