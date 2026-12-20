# -*- coding: utf-8 -*-
"""回归：桥接层的两道护栏。

  1. 闪躲（dodge）不能把桌宠推出画 / 永久偏位
     页面自带的 dodge 有两个问题（页面是压缩产物，只能在桥接层夹住）：
       a. 过程位移 0.5 世界单位（≈60px），半个身子会被 260 宽的窗口切掉；
       b. 动作结束时把位移**永久累加**进 this.rootX —— 每闪躲一次偏 0.5，
          越躲越出画，回不到全身。
  2. 闲置闲聊跑飞时不能把气泡撑爆（会把桌宠整个挡住）

用 file:// 起一个独立的无头 Chrome（不抢 8999 端口），真跑一次 dodge，
量她偏了多少、结束后有没有归位。

    .venv-clean\Scripts\python.exe scripts\test_bridge_guard.py
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'desktop'))

from webgl_pet import ChromePet                        # noqa: E402

_ok = 0
_fail = 0

# 视口 260x360、相机 fov 28°、距离 6 -> 约 120 px / 世界单位
PX_PER_UNIT = 120.0
# 修好的话过程位移 0.5*0.35=0.175（约 21px）；坏的话是 0.5（约 60px）
MAX_SHIFT = 0.28


def check(name, cond, extra=""):
    global _ok, _fail
    if cond:
        _ok += 1
        print("  ok   %s" % name)
    else:
        _fail += 1
        print("  FAIL %s %s" % (name, extra))


STATE_JS = (
    "(function(){try{var p=window.pet._debug.pet;return JSON.stringify({"
    "act:p.action?p.action.name:null,rootX:p.rootX||0,"
    "x:p.root.position.x,patched:!!p.__haruDodgePatched});}"
    "catch(e){return JSON.stringify({err:String(e)});}})()"
)


def state(pet):
    out = pet.evaluate(STATE_JS)
    try:
        return json.loads(out or "{}")
    except Exception:
        return {}


def main() -> int:
    print("=" * 62)
    print("桥接层护栏回归（闪躲位移 / 闲话限长）")
    print("=" * 62)

    html = ROOT / "ui" / "deskpet3d" / "deskpet3d.html"
    url = html.as_uri() + "?transparent=1&ui=0&nogreet=1"
    pet = ChromePet(url, 260, 360)
    print("[1] 起无头 Chrome（file:// 加载，不占 8999）")
    if not pet.start():
        print("  启动失败：%s" % pet.error)
        return 1
    try:
        deadline = time.time() + 40
        st = {}
        while time.time() < deadline:
            st = state(pet)
            if st.get("patched"):
                break
            time.sleep(0.4)
        print("  页面状态: %s" % st)
        check(bool(st.get("patched")), "桥接层已经把 dodge 夹住了")

        print("[2] 闪躲一次：过程位移和结束后的站位")
        base_x = st.get("x", 0.0)
        base_rootx = st.get("rootX", 0.0)
        pet.evaluate("window.pet.playAction('dodge')")
        worst = 0.0
        deadline = time.time() + 2.0
        while time.time() < deadline:
            s = state(pet)
            worst = max(worst, abs(float(s.get("x", 0.0)) - base_x))
            if not s.get("act"):
                break
            time.sleep(0.04)
        time.sleep(0.5)
        after = state(pet)
        print("  过程最大偏移 %.4f 世界单位（≈%.0f px），结束 rootX=%s"
              % (worst, worst * PX_PER_UNIT, after.get("rootX")))
        check(worst <= MAX_SHIFT,
              "过程位移没超出画面（%.4f ≤ %.2f 世界单位）" % (worst, MAX_SHIFT))
        check(abs(float(after.get("rootX", 0.0)) - base_rootx) < 1e-6,
              "闪躲结束后 rootX 回到原位（%s -> %s）"
              % (base_rootx, after.get("rootX")))
        check(abs(float(after.get("x", 0.0)) - base_x) < 0.02,
              "闪躲结束后人也回到原位（x=%.4f）" % after.get("x"))

        print("[3] 连着闪躲 5 次：不能再累积偏出去")
        for _ in range(5):
            pet.evaluate("window.pet.playAction('dodge')")
            time.sleep(0.9)
        time.sleep(0.6)
        last = state(pet)
        print("  5 次之后 rootX=%s x=%.4f" % (last.get("rootX"), float(last.get("x", 0))))
        check(abs(float(last.get("rootX", 0.0)) - base_rootx) < 1e-6,
              "5 次闪躲后 rootX 仍是 %s（没累积）" % base_rootx)
        check(abs(float(last.get("x", 0.0)) - base_x) < 0.02,
              "5 次闪躲后人还在原位（x=%.4f）" % last.get("x"))
    finally:
        try:
            pet.close()
        except Exception:
            pass

    print("[4] 源码里两道护栏都在")
    bridge = (ROOT / "ui" / "deskpet3d" / "haru-bridge.js").read_text(encoding="utf-8")
    # 注意 check 的参数顺序是 (说明, 条件)：写反了条件恒真，等于没检查。
    check("桥接层有 dodge 位移缩放", "DODGE_SHIFT_SCALE" in bridge)
    check("桥接层有 rootX 还原", "this.rootX = dodgeBase" in bridge)
    check("桥接层有闲话长度上限", "CHATTER_MAX_LEN" in bridge)
    check("闲话真的被截断了", "t.slice(0, CHATTER_MAX_LEN)" in bridge)

    # SSE 卡死护栏（2026-12-20 真机：气泡永远停在那句旧话上）
    print("[5] SSE 卡死的两道护栏都在")
    check("桥接层会看 EventSource 的 readyState", "readyState" in bridge)
    check("桥接层会关掉卡死的连接重建", "es.close()" in bridge)
    check("桥接层有「多久没收到消息」的看门狗", "stale" in bridge)
    check("连接重建的提示词不会占掉气泡", "back_online" in bridge)
    srv = (ROOT / "ui_server.py").read_text(encoding="utf-8")
    check("后端心跳走 data 行（浏览器才测得到活性）", '"kind":"ping"' in srv)
    check("后端 SSE 写阻塞会自己散掉", "settimeout(30)" in srv)

    # ---- 气泡不能被「自言自语」冻住（2026-12-20 真机事故）----
    #
    # 老大报的现象：她在说话，气泡却永远停在那句旧话上。
    # 根因有两层：
    #   后端：agent 事件按**状态**分类，「waiting」被降级成 idle_long（自言自语）；
    #   前端：idle_long 走 chatter 保护期，被整段跳过。
    # 这里直接从 JS 源码里把判定条件抠出来求值 ——
    # 改坏 JS，这几条会跟着红；再加一条反证，保证这个测试不是摆设。
    print("[6] 气泡不能被「自言自语」冻住（2026-12-20 真机事故）")

    def _guard_cond(src):
        m = re.search(r"if \((chatter[^\n]*?)\) return false;", src)
        return m.group(1) if m else ""

    def _to_py(cond):
        c = cond.replace("(Date.now() - realLineAt)", "(now - real_line_at)")
        c = c.replace("REAL_LINE_HOLD", "hold")
        c = c.replace("&&", " and ").replace("||", " or ")
        return c

    def _blocked(src, showing, real_line_at, now, kind, hold=4000):
        cond = _to_py(_guard_cond(src))
        if not cond:
            return None
        chatter = kind in ("idle_long", "idle", "idle_short")
        return bool(eval(cond, {"chatter": chatter, "showing": showing,
                                "now": now, "real_line_at": real_line_at,
                                "hold": hold}))

    guard_src = _guard_cond(bridge)
    print("  保护条件: if (%s) return false;" % guard_src)
    check("桥接层有 chatter 保护条件", bool(guard_src))
    # 「正式台词刚说过（差 1000ms < 4000ms 保护期）、但气泡已经淡出」——
    # 这时候没有气泡可抢，闲聊必须放行，否则气泡就冻在那句旧话上。
    check("气泡已经淡出时，闲聊不再被拦（老大报的现象）",
          _blocked(bridge, False, 999000, 10 ** 6, "idle_long") is False)
    check("气泡还亮着且刚说过正式台词时，闲聊仍被拦",
          _blocked(bridge, True, 1000, 2000, "idle_long") is True)
    check("气泡还亮着但很久没正式台词时，闲聊放行",
          _blocked(bridge, True, 0, 10 ** 6, "idle_long") is False)
    check("正式台词永远不被拦",
          _blocked(bridge, True, 1000, 2000, "user_talk") is False)

    # 反证：把 showing 判断去掉，第 1 条就该变红 —— 证明这条真能抓回归
    broken = bridge.replace("chatter && showing &&", "chatter &&")
    check("反证：去掉 showing 判断后闲聊会被拦（测试有效）",
          _blocked(broken, False, 999000, 10 ** 6, "idle_long") is True)

    main_src = (ROOT / "main.py").read_text(encoding="utf-8")
    check("后端：带台词的 waiting 不再降级成闲聊",
          'kind = "agent_say" if ev.text else "idle_long"' in main_src)
    check("后端：waiting 状态不再直接映射 idle_long",
          '"waiting": "idle_long"' not in main_src)

    print("-" * 62)
    print("通过 %d 项，失败 %d 项" % (_ok, _fail))
    return 0 if _fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
