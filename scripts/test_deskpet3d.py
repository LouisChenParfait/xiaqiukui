# -*- coding: utf-8 -*-
# 集成测试：3D 桌宠 x 语音对话的接缝。
#
# 跑的是真链路：
#     ui_server（真 SSE 服务） -> 3D 页面（同源 EventSource）-> window.pet
#
# 验证：
#   1. 页面能从后端加载，无头 Chrome 里渲染出画面（帧里有非透明像素）
#   2. /events 推的台词 -> 3D 角色的情绪参数真的变了
#   3. /speak 推的音量 -> 嘴张开（mouthOpen 变大）
#   4. agent 状态 -> 表情预设
#   5. 截帧速率够用（>= 15fps）
#
# 用法：
#     python scripts/test_deskpet3d.py

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'desktop'))

from ui_server import emit, emit_speak, serve          # noqa: E402
from webgl_pet import ChromePet, WebGLPetRenderer       # noqa: E402

# 端口可以换：真机后端常年占着 8999，测试要能跟它并存跑
PORT = int(os.environ.get("HARU_TEST_PORT", "8999"))

_ok = 0
_fail = 0


def check(name, cond, extra=""):
    global _ok, _fail
    if cond:
        _ok += 1
        print("  ok   %s" % name)
    else:
        _fail += 1
        print("  FAIL %s %s" % (name, extra))


STATE_JS = (
    "(function(){try{"
    "var e=window.pet._debug.emo;"
    "var c=e.rig(performance.now()/1000);"
    "return JSON.stringify({values:e.values(),dominant:e.dominant(),"
    "mouthOpen:c.mouthOpen,mouthWidth:c.mouthWidth,label:e.label,"
    "talking:!!e.talking});"
    "}catch(e){return JSON.stringify({err:String(e)});}})()"
)


def pet_state(pet):
    """取 3D 角色当前的表情状态（rig 出来的嘴型/眼睛参数）。"""
    out = pet.evaluate(STATE_JS)
    if not out:
        return {}
    try:
        return json.loads(out)
    except Exception:
        return {}


def main() -> int:
    print("=" * 62)
    print("3D 桌宠 x 语音对话 集成测试")
    print("=" * 62)

    print("[0] 渲染器接口自检")
    check("WebGLPetRenderer 有 navigate（3D 页面 file:// -> http:// 要用）",
          hasattr(WebGLPetRenderer, "navigate"))

    print("[0] 起 ui_server（真 SSE 服务）")
    try:
        srv = serve(PORT)
    except SystemExit as exc:
        print("  端口 %d 起不来：%s" % (PORT, exc))
        return 1
    print("  ui_server 就绪 http://127.0.0.1:%d" % PORT)

    url = ("http://127.0.0.1:%d/deskpet3d/deskpet3d.html"
           "?transparent=1&ui=0&nogreet=1&port=%d" % (PORT, PORT))
    pet = ChromePet(url, 260, 360)

    print("[1] 起无头 Chrome（加载 3D 页面）")
    t0 = time.time()
    if not pet.start():
        print("  启动失败：%s" % pet.error)
        try:
            srv.shutdown()
        except Exception:
            pass
        return 1
    print("  就绪，用时 %.1fs" % (time.time() - t0))

    try:
        print("[2] 画面检查")
        time.sleep(2.5)
        img = pet.latest()
        check("拿到帧", img is not None)
        if img is not None:
            a = img.getchannel("A")
            hist = a.histogram()
            opaque = hist[255]
            transp = hist[0]
            colors = len(img.convert("RGB").getcolors(maxcolors=1000000) or [])
            check("画面有内容", colors > 200, "colors=%d" % colors)
            check("有实体像素", opaque > 5000, "opaque=%d" % opaque)
            check("背景透明", transp > 5000, "transp=%d" % transp)
            out = ROOT / "logs" / "deskpet3d_frame.png"
            out.parent.mkdir(exist_ok=True)
            img.save(out)
            print("  存帧 %s" % out)

        print("[3] /events 台词 -> 情绪")
        # 先复位：连接时 /events 的问候语（秋裤在这里！）已经给了 joy 预设，
        # 不复位的话愉悦度是顶格的，测不出变化
        pet.evaluate("window.pet.setEmotion({emotion:'neutral',intensity:1})")
        time.sleep(1.2)
        before = pet_state(pet)
        print("  推：老大我好开心呀~")
        emit("老大我好开心呀~", "chat")
        time.sleep(1.8)
        after = pet_state(pet)
        print("  前 %s" % before)
        print("  后 %s" % after)
        bv = before.get("values") or {}
        av = after.get("values") or {}
        check("愉悦度明显上升", float(av.get("pleasure") or 0) > float(bv.get("pleasure") or 0) + 0.15,
              "%s -> %s" % (bv.get("pleasure"), av.get("pleasure")))
        check("解析出情绪标签", after.get("label") not in (None, ""), str(after.get("label")))
        print("[3b] 补充词表（内置词表命不中的话）")
        # 这句里没有内置词表的词（「累」「困」「开心」都没有），
        # 只有补充词表认的「辛苦」，所以必然走补充词表那条路
        pet.evaluate("window.pet.setEmotion({emotion:'neutral',intensity:1})")
        time.sleep(1.2)
        b2 = pet_state(pet)
        emit("老大你今天辛苦了呀", "chat")
        time.sleep(1.8)
        a2 = pet_state(pet)
        bv2 = (b2.get("values") or {})
        av2 = (a2.get("values") or {})
        check("补充词表生效（害羞上升）",
              float(av2.get("shyness") or 0) > float(bv2.get("shyness") or 0) + 0.05,
              "shyness %s -> %s" % (bv2.get("shyness"), av2.get("shyness")))
        check("补充词表生效（愉悦下降）",
              float(av2.get("pleasure") or 0) < float(bv2.get("pleasure") or 0) - 0.05,
              "pleasure %s -> %s" % (bv2.get("pleasure"), av2.get("pleasure")))

        print("[4] /speak 音量 -> 嘴张开")
        time.sleep(0.6)
        base = pet_state(pet)
        base_mouth = float(base.get("mouthOpen") or 0.0)
        emit_speak("start", "", level=0.0)
        for _ in range(6):
            emit_speak("frame", "你", level=0.25)
            time.sleep(0.08)
        talking = pet_state(pet)
        talk_mouth = float(talking.get("mouthOpen") or 0.0)
        emit_speak("end", "", level=0.0)
        print("  静默嘴=%.3f 说话嘴=%.3f" % (base_mouth, talk_mouth))
        check("说话时嘴张开了", talk_mouth > base_mouth + 0.05,
              "base=%.3f talk=%.3f" % (base_mouth, talk_mouth))
        time.sleep(0.8)
        quiet = pet_state(pet)
        quiet_mouth = float(quiet.get("mouthOpen") or 0.0)
        check("说完闭嘴", quiet_mouth < talk_mouth,
              "talk=%.3f quiet=%.3f" % (talk_mouth, quiet_mouth))

        print("[5] agent 状态 -> 表情")
        emit("", "", state="working")
        time.sleep(1.2)
        work = pet_state(pet)
        print("  %s" % work)
        check("working 映射成专注类情绪",
              work.get("dominant") in ("focused", "neutral", "excited"),
              str(work.get("dominant")))
        check("专注度明显上升",
              float((work.get("values") or {}).get("focus") or 0) > 0.5,
              str((work.get("values") or {}).get("focus")))
        print("[5b] 事件类型 kind -> 表情")
        emit("", "gpu_hot")
        time.sleep(1.2)
        hot = pet_state(pet)
        print("  %s" % hot)
        check("gpu_hot 映射成惊讶",
              float((hot.get("values") or {}).get("surprise") or 0) > 0.3,
              str((hot.get("values") or {}).get("surprise")))
        print("[5c] 地面投影已去掉")
        nshadow = pet.evaluate(
            "(function(){var n=0;window.pet._debug.scene.traverse(function(o){"
            "if(o.isMesh&&o.material&&o.material.type==='ShadowMaterial')n++;});"
            "return n;})()")
        check("场景里没有地面投影平面了", int(nshadow or 0) == 0,
              "count=%s" % nshadow)

        print("[6] 截帧速率")
        f0 = pet._frames
        time.sleep(3.0)
        fps = (pet._frames - f0) / 3.0
        print("  实测 %.1f fps" % fps)
        check("帧率够用（>=15fps）", fps >= 15.0, "%.1f fps" % fps)

    finally:
        pet.close()
        try:
            srv.shutdown()
        except Exception:
            pass

    print("-" * 62)
    print("通过 %d 项，失败 %d 项" % (_ok, _fail))
    return 0 if _fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
