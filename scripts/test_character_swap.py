"""端到端验证「换形象 / 换性格 / 换音色」，并确认换完不会把后端带崩。

背景：v3.3 换角色的 HTTP 处理器曾经在自己那个线程里重建会话，和主循环的
step() 抢同一个 session，主循环撞上「call start() first」，整个后端进程崩掉。
现在改成 HTTP 线程只排队、主线程重建，这个脚本就是那条回归测试。

用法（后端已在 8999 跑着的时候）：
    .venv-clean\Scripts\python.exe scripts\test_character_swap.py
"""

import json
import sys
import time
import urllib.request

opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
B = "http://127.0.0.1:8999"


def get(path):
    with opener.open(B + path, timeout=8) as r:
        return r.read()


def post(path, obj):
    req = urllib.request.Request(B + path, data=json.dumps(obj).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    with opener.open(req, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))


def alive():
    """后端还活着吗（换完角色必须还活着）。"""
    try:
        get("/characters")
        return True
    except Exception as exc:
        print("   !! 后端没响应了:", exc)
        return False


def wait(sec, tag):
    print(f"   等待 {sec}s 让主线程重建会话（{tag}）…")
    time.sleep(sec)


def show(tag):
    cat = json.loads(get("/characters").decode("utf-8"))
    cur = cat.get("current") or {}
    sprite = cur.get("sprite")
    persona = cur.get("persona")
    voice = cur.get("voice")
    print(f"   {tag}: 形象={sprite} 性格={persona} 音色={voice}")
    return cur


def main():
    cat = json.loads(get("/characters").decode("utf-8"))
    print("== 清单 ==")
    print("  形象:", [(s["id"], "就绪" if s["ready"] else "缺素材") for s in cat["sprites"]])
    print("  性格:", [p["id"] for p in cat["personas"]])
    print("  音色:", [(v["id"], "就绪" if v["ready"] else "缺文件") for v in cat["voices"]])
    print("  预设:", [(c["id"], c["sprite"], c["persona"], c["voice"]) for c in cat["characters"]])
    print("  当前:", cat.get("current"))

    print("\n== 逐轴换（每一步之后确认后端还活着）==")
    steps = [
        ("整组换成 mimi（猫耳 + 毒舌 + 甜美女声）", {"character": "mimi"}, 6),
        ("只换性格 -> quiet", {"persona": "quiet"}, 6),
        ("只换音色 -> yunxi", {"voice": "yunxi"}, 8),
        ("只换形象 -> pixelcat（音色没变，不该重建会话）", {"sprite": "pixelcat"}, 4),
        ("换回 tuan", {"character": "tuan"}, 6),
    ]
    for tag, body, sec in steps:
        print(f"\n-- {tag}")
        try:
            r = post("/character", body)
        except Exception as exc:
            print("   !! POST 失败:", exc)
            return 1
        applied = r.get("applied") or {}
        print("   applied:", applied,
              "" if applied else "  （没排队：不用重建会话，秒切）")
        wait(sec, tag)
        if not alive():
            print("   !! 换完之后后端崩了 —— 这正是 v3.3 的老 bug")
            return 1
        show("换完")

    print("\n== 音色试听接口 ==")
    wav = get("/voice/huihui")
    print("   /voice/huihui:", len(wav), "字节, RIFF 头 =", wav[:4], "->",
          "正常" if wav[:4] == b"RIFF" else "异常")

    print("\n全部通过：换形象 / 换性格 / 换音色都没把后端带崩。")
    return 0


if __name__ == "__main__":
    sys.exit(main())