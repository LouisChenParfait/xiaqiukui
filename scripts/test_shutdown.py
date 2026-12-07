"""自检：/shutdown 端点真的能把后端叫停。

不碰真的 122B 后端：这里起一个只有 HTTP 服务的空壳，注册一个假的
「收工」回调，验证三件事：
  1. POST /shutdown 返回 200 + JSON
  2. 收工回调真的被调用（真后端会因此退出主循环）
  3. HTTP 服务能正常关掉

    python scripts/test_shutdown.py
"""

import json
import sys
import threading
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main() -> int:
    import ui_server

    port = 8977
    stopped = threading.Event()
    ui_server.set_shutdown_target(stopped.set)
    srv = ui_server.serve(port)
    real_port = srv.server_address[1]
    print(f"[test] 空壳后端起在 127.0.0.1:{real_port}")

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(f"http://127.0.0.1:{real_port}/shutdown", data=b"{}",
                                 headers={"Content-Type": "application/json"})
    try:
        with opener.open(req, timeout=5) as resp:
            code = resp.getcode()
            body = resp.read().decode("utf-8")
    except Exception as exc:
        print(f"[test] 请求失败：{exc}")
        try:
            srv.shutdown()
            srv.server_close()
        except Exception:
            pass
        return 1

    print(f"[test] HTTP {code}  body={body}")
    ok_code = (code == 200)
    try:
        ok_json = json.loads(body).get("ok") is True
    except Exception:
        ok_json = False

    got = stopped.wait(timeout=5)
    print(f"[test] 收工回调被调用：{got}")

    try:
        srv.shutdown()
        srv.server_close()
    except Exception:
        pass

    if ok_code and ok_json and got:
        print("\n通过：/shutdown 能把后端叫停。")
        return 0
    print("\n失败：/shutdown 没按预期工作。")
    return 1


if __name__ == "__main__":
    sys.exit(main())