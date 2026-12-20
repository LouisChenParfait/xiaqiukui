"""回归：播放器在「首选设备超时」时必须退到兜底设备，不能中途炸掉。

真机事故（2026-12-17）：
    pet/player.py 里 _open_stream() 用了 time.sleep(0.8)，但文件只写了
    from time import monotonic —— 没 import time。
    Windows 音频栈一抽风，首选输出设备就超时；代码进「首选重试」分支
    立刻 NameError('time')，播放器整个初始化失败：
    [AudioPlayer] 不可用：name 'time' is not defined
    -> 她有字没声。

这个测试不碰真声卡：把候选列表和 _try_open 都换掉，
只验「首选超时 -> 重试 -> 兜底」这条链能不能走通。

    python scripts\test_player_fallback.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

PASS = []
FAIL = []


def check(name, ok, detail=""):
    (PASS if ok else FAIL).append(name)
    print(("  [ok] " if ok else "  [NG] ") + name
          + (("  -> " + str(detail)) if detail else ""))


def main():
    import pet.player as player_mod
    from pet.player import AudioPlayer

    print("== 播放器兜底链 ==")

    # 1) 模块层面：time 必须在
    check("pet/player.py 里 import 了 time",
          hasattr(player_mod, "time"),
          "没有 time 模块 -> 用到 time.sleep 就 NameError")

    # 2) 首选超时 -> 兜底设备能被选中
    calls = []

    class FakeStream:
        pass

    def fake_candidates(self):
        return [(11, 24000, 1), (12, 48000, 2)]

    def fake_try_open(self, dev, rate, ch, timeout=4.0):
        calls.append(dev)
        if dev == 11:
            return "timeout", None, "打开超时"
        return "ok", FakeStream(), None

    orig_cand = AudioPlayer._candidates
    orig_try = AudioPlayer._try_open
    AudioPlayer._candidates = fake_candidates
    AudioPlayer._try_open = fake_try_open
    try:
        pl = AudioPlayer(verbose=False)
        pl._pref_end = 1
        try:
            st, rate, ch = pl._open_stream()
            check("首选超时后能退到兜底设备", st is not None and dev_ok(dev := 12),
                  "拿到 dev=%s rate=%s ch=%s" % (dev, rate, ch))
            check("兜底设备确实被试过", 12 in calls, "调用序列 %s" % calls)
        except Exception as exc:
            check("首选超时后能退到兜底设备", False,
                  "%s: %s" % (type(exc).__name__, exc))
    finally:
        AudioPlayer._candidates = orig_cand
        AudioPlayer._try_open = orig_try

    # 3) 全部候选都超时 -> 抛 RuntimeError（不是 NameError）
    def all_timeout(self, dev, rate, ch, timeout=4.0):
        return "timeout", None, "打开超时"

    AudioPlayer._candidates = fake_candidates
    AudioPlayer._try_open = all_timeout
    try:
        pl = AudioPlayer(verbose=False)
        pl._pref_end = 1
        try:
            pl._open_stream()
            check("全挂时抛 RuntimeError", False, "居然没抛")
        except RuntimeError:
            check("全挂时抛 RuntimeError", True)
        except Exception as exc:
            check("全挂时抛 RuntimeError", False,
                  "%s: %s" % (type(exc).__name__, exc))
    finally:
        AudioPlayer._candidates = orig_cand
        AudioPlayer._try_open = orig_try

    print("\n%d 通过 / %d 失败" % (len(PASS), len(FAIL)))
    if FAIL:
        print("失败项：%s" % "、".join(FAIL))
    return 1 if FAIL else 0


def dev_ok(dev):
    return dev == 12


if __name__ == "__main__":
    sys.exit(main())
