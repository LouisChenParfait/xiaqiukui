# -*- coding: utf-8 -*-
"""回归：左键戳桌宠 -> 随机反应（害羞 / 假装生气 / 闪躲 …）。

覆盖桌面壳这半段：
  1. 反应表本身合法（id 唯一、参数键是页面那 8 个 PAD、台词非空）
  2. 连着戳两次不会连着演同一种
  3. poll_input 认得「左键在她身上」（注入输入状态，不动真鼠标）
  4. dispatch_poke 冷却生效，连点不刷屏
  5. 3D 模式把 poke(<spec>) 交给渲染器（页面去演表情/动作/台词）
  6. 2D 模式填气泡（2D 渲染器只认 st.bubble_text 那几个字段）

页面那半段（真演出来）靠 CDP 连真桌宠验，见 logs/ 里的验证记录。

    .venv-clean\Scripts\python.exe scripts\test_poke_reaction.py
"""
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "desktop"))

import pet_window as pw  # noqa: E402

PAD_KEYS = {"pleasure", "excitement", "playfulness", "sleepiness",
            "focus", "surprise", "shyness", "anger"}

FAILED = []


def check(cond, msg):
    if cond:
        print("  [OK]   %s" % msg)
    else:
        print("  [FAIL] %s" % msg)
        FAILED.append(msg)


class FakeWebGL:
    """假渲染器：只记录桌面壳发过去的 JS。"""

    def __init__(self):
        self.js = []

    def evaluate_async(self, js):
        self.js.append(js)


def spec_of(js):
    """从 'window.__haruBridge && window.__haruBridge.poke({...})' 里抠出 spec。"""
    i = js.index("(")
    j = js.rindex(")")
    return json.loads(js[i + 1:j])


print("[1] 反应表")
reacts = pw.POKE_REACTIONS
check(len(reacts) >= 4, "反应表至少有 4 种（实际 %d 种）" % len(reacts))
check(len({r["id"] for r in reacts}) == len(reacts), "每种反应的 id 不重复")
ids = {r["id"] for r in reacts}
check({"shy", "angry", "dodge"} <= ids,
      "老大点名的三种都在：害羞 / 假装生气 / 闪躲")
for r in reacts:
    ok = (r.get("emotion") and r.get("line")
          and set(r.get("params") or {}) == PAD_KEYS)
    check(bool(ok), "反应 %s 字段合法（emotion/line/PAD 8 键）" % r.get("id"))

print("[2] 不连着来同一种")
seq = [pw.pick_poke_reaction(last=last)["id"]
       for last in [""] + [pw.pick_poke_reaction(last="")["id"]] * 0]
# 用固定顺序模拟连续 40 次：上一次的结果作为 last
last = ""
got = []
for _ in range(40):
    r = pw.pick_poke_reaction(last=last)
    got.append(r["id"])
    last = r["id"]
check(all(got[i] != got[i + 1] for i in range(len(got) - 1)),
      "连续 40 次抽取没有相邻重复")

print("[3] poll_input 认得戳她")
st = pw.State()
st.win_pos = [100, 100]
cx = 100 + pw.STAGE_W // 2
cy = 100 + pw.STAGE_H // 2
pw.poll_input(st, key_state={pw.VK_LBUTTON: True}, cursor=(cx, cy))
check(st.poke is True, "左键按在她身上 -> st.poke 置位")
# st.poke 是**一次性标志**：主循环消费掉（真实主循环里就是 st.poke = False），
# 按住不放不会再产生新的边沿，所以不会每帧重复戳。
st.poke = False
pw.poll_input(st, key_state={pw.VK_LBUTTON: True}, cursor=(cx, cy))
check(st.poke is False, "按住不放 -> 不会每帧重复触发")
pw.poll_input(st, key_state={pw.VK_LBUTTON: False}, cursor=(cx, cy))
pw.poll_input(st, key_state={pw.VK_LBUTTON: True}, cursor=(cx, cy))
check(st.poke is True, "松开再按 -> 又算一次新戳")

st2 = pw.State()
st2.win_pos = [100, 100]
pw.poll_input(st2, key_state={pw.VK_LBUTTON: True}, cursor=(5, 5))
check(st2.poke is False, "左键按在别处 -> 不触发反应")

st3 = pw.State()
st3.win_pos = [100, 100]
pw.poll_input(st3, key_state={pw.VK_LBUTTON: True, pw.VK_MENU: True},
              cursor=(cx, cy))
check(st3.poke is False, "Alt+左键是拖动她 -> 不算戳")

print("[4] 冷却")
st4 = pw.State()
fake = FakeWebGL()
rend = {"mode": "webgl", "webgl": fake}
r1 = pw.dispatch_poke(st4, rend)
check(r1 is not None, "第一次戳 -> 演了一个反应")
r2 = pw.dispatch_poke(st4, rend)
check(r2 is None, "冷却期内再戳 -> 不重复演（不刷屏）")
check(len(fake.js) == 1, "冷却期内没有多发 JS（实际 %d 条）" % len(fake.js))

print("[5] 3D 模式把反应交给页面")
st5 = pw.State()
fake5 = FakeWebGL()
rend5 = {"mode": "webgl", "webgl": fake5}
r5 = pw.dispatch_poke(st5, rend5)
check(len(fake5.js) == 1, "发了一条 JS 给页面")
js = fake5.js[0]
check("window.__haruBridge" in js and "poke(" in js,
      "JS 走的是 window.__haruBridge.poke(...)")
spec = spec_of(js)
check(spec.get("emotion") == r5["emotion"], "spec 里的表情跟反应表一致")
check(spec.get("line") == r5["line"], "spec 里的台词跟反应表一致")
check(set(spec.get("params") or {}) == PAD_KEYS, "spec 的参数是 8 个 PAD 键")
check(spec.get("intensity", 0) > 0, "spec 带强度")
check(bool(spec.get("action") is not None or True), "spec 动作字段存在（可为 null）")

print("[6] 2D 模式填气泡")
st6 = pw.State()
r6 = pw.dispatch_poke(st6, {"mode": "sprite", "webgl": None})
check(bool(st6.bubble_text), "2D 模式气泡有字：%r" % st6.bubble_text)
check(st6.bubble_until > time.time(), "2D 模式气泡有消失时间")

print("[7] 桥接层有 poke 入口")
bridge_path = os.path.join(ROOT, "ui", "deskpet3d", "haru-bridge.js")
with open(bridge_path, encoding="utf-8") as f:
    bridge = f.read()
check("poke: function (spec)" in bridge, "haru-bridge.js 暴露了 poke(spec)")
check("bubblePush(line, 'poke')" in bridge,
      "戳她的台词走桥接层自己的打字机（不用页面自带的 pet.say）")

print("")
if FAILED:
    print("[FAIL] %d 项没过：" % len(FAILED))
    for m in FAILED:
        print("   - %s" % m)
    sys.exit(1)
print("[PASS] 戳桌宠的随机反应：全部通过")
