r"""v3 核心模块自检（不需要模型、不需要 GPU）。

    .venv-cleanScriptspython.exe scriptsselftest_v3.py

覆盖：文本管线、角色卡、分层记忆、后端抽象、对话主管、Agent 接入层。
"""

from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

FAILURES = []


def check(name, cond, detail=""):
    if cond:
        print("  [OK]   " + name)
    else:
        print("  [FAIL] " + name + " " + str(detail))
        FAILURES.append(name)


def test_utterance():
    print("")
    print("== 文本管线 ==")
    from pet.utterance import (UtteranceAssembler, similarity, split_sentences,
                                trim_to_length)

    sents = split_sentences("我刚想说你今天怎么样？没事吧……那你吃饭了没")
    check("按标点断句", sents == ["我刚想说你今天怎么样？", "没事吧……", "那你吃饭了没"], sents)

    asm = UtteranceAssembler()
    chunks = ["我刚", "想问你", "今天", "怎么样？", "没", "事吧", "……", "对了", "你还没", "吃午饭呢"]
    done = []
    for c in chunks:
        done.extend(asm.feed(c))
    tail = asm.finish()
    check("碎片拼成整句", done == ["我刚想问你今天怎么样？", "没事吧……"], done)
    check("尾巴也收进来了", tail == "对了你还没吃午饭呢", repr(tail))
    check("全量文本完整", "你还没吃午饭呢" in asm.current, asm.current)

    asm2 = UtteranceAssembler()
    asm2.feed("今天天气不错。")
    check("完全重复被丢掉", asm2.feed("今天天气不错。") == [])
    check("高度相似被丢掉", asm2.feed("今天天气真不错啊。") == [])
    check("限长截断", len(trim_to_length("一" * 200, 20)) <= 21)
    check("相似度", abs(similarity("你好呀", "你好呀") - 1.0) < 1e-6)


def test_card():
    print("")
    print("== 角色卡 ==")
    from pet.card import (build_line_prompt, build_system_prompt, get_persona,
                          list_personas)

    check("有多套人设", len(list_personas()) >= 4, list_personas())
    for key in list_personas():
        p = get_persona(key)
        check("人设 " + key + " 附和为少", p["backchannel"] == "low", p["backchannel"])
        check("人设 " + key + " 有情境", bool(p.get("situation")))

    prompt = build_system_prompt("user_talk", "", persona="tuan",
                                 facts="- 老大在做一个叫 Haru 的桌宠",
                                 history="老大：今天在调桌宠\n秋裤：我知道呀")
    check("注入事实", "Haru 的桌宠" in prompt)
    check("注入最近对话", "今天在调桌宠" in prompt)
    # 实验结论：结构化清单块会让 base model「对着记忆说话」，必须用叙述式
    check("记忆是叙述式而非清单", "【你记得的事】" not in prompt, prompt[-100:])
    check("记忆写成一句话", "老大刚才说" in prompt, prompt[-100:])
    for _k in list_personas():
        _p = get_persona(_k)["persona"]
        check("人设 " + _k + " 无条款式规则",
              ("不要" not in _p and "必须" not in _p), _p[:50])

    line = build_line_prompt("任务完成啦！", persona="anchor")
    check("照说提示含原句", "任务完成啦！" in line)
    check("照说提示要求原样说", "原样说出来" in line)


def test_memory():
    print("")
    print("== 分层记忆 ==")
    from pet.memory import MemoryStore, extract_facts

    tmp = Path(tempfile.mktemp(suffix=".jsonl"))
    try:
        ms = MemoryStore(tmp)
        ms.append("user", "我叫张三")
        ms.append("pet", "你好呀")
        ms.append("user", "我在做一个叫 Haru 的桌宠项目")
        ms.append("agent", "任务完成")

        facts = ms.facts()
        check("抽出事实", any("Haru" in f for f in facts), facts)
        hist = ms.history_block(10)
        check("历史有老大", "老大：我在做一个叫 Haru 的桌宠项目" in hist, hist)
        check("历史有秋裤", "秋裤：你好呀" in hist, hist)
        check("历史有 agent", "外面的 agent：任务完成" in hist, hist)

        ms2 = MemoryStore(tmp)
        check("跨实例读回事实", ms2.facts() == facts, ms2.facts())
        check("跨实例读回历史", "你好呀" in ms2.history_block(10))

        ms2.add_fact("老大喜欢像素风")
        ms2.add_fact("老大喜欢像素风")
        check("事实去重", ms2.facts().count("老大喜欢像素风") == 1, ms2.facts())
        check("抽取 我叫", any("张三" in f for f in extract_facts("我叫张三")),
              extract_facts("我叫张三"))
        check("抽取 我喜欢", any("像素" in f for f in extract_facts("我喜欢像素风")),
              extract_facts("我喜欢像素风"))
    finally:
        try:
            tmp.unlink()
        except Exception:
            pass


def test_sanitize():
    print("")
    print("== 记忆净化（复读闭环的堵口）==")
    from pet.sanitize import explain, is_gibberish, is_filler_only, is_loop, worth_remembering

    # 正常话（短的也要收 —— 长度不是判据）
    for t in ("老大你没事吧", "我叫张三", "你好呀", "任务完成",
              "我在做一个叫 Haru 的桌宠项目", "哎，哎，老大，你没事吧？"):
        check("正常话进记忆：%s" % t, worth_remembering(t), explain(t))

    # 真机事故里的胡话
    for t in ("嘿嘿嘿嘿", "哦呵呵呵呵诋诋诋你诋你嘿嘿嘿嘿诋诋嗯嗯你诋嗯哈哈诋诋哈哈嗯哈哈哈哈哈哈",
              "你诶你好你好啊诋毁你好你好诋毁你好嗯嗯诋毁你好诋毁诋毁啊",
              "啊我我我", "嗯呵呵", "嗯"):
        check("胡话不进记忆：%s" % t[:12], not worth_remembering(t), explain(t))

    check("全是语气词", is_filler_only("嗯呵呵"))
    check("不是语气词", not is_filler_only("你好呀"))

    # 复读闭环（v2.5 新增）：base 模型把同一句说三遍，
    # 真机 memory.jsonl 里 90 条污染记录全是这一类。
    for t in ("老大你在吗老大你在吗", "老大老大老大你在吗老大",
              "我我在我在哎老大哎老大", "老大怎么不理我啊老大",
              "老大。老大，我好像又听到你说话了。你刚才说什么？"):
        check("复读不进记忆：%s" % t[:10], not worth_remembering(t), explain(t))
    check("复读检测", is_loop("今天天气不错呢", ["今天天气不错呢"]))
    check("复读检测（近似）", is_loop("今天天气真不错呢", ["今天天气不错呢"]))
    check("不同的话不算复读", not is_loop("我在调桌宠", ["今天天气不错呢"]))

    # 记忆写入端：胡话不落盘
    import tempfile
    tmp2 = Path(tempfile.mktemp(suffix=".jsonl"))
    try:
        from pet.memory import MemoryStore
        ms = MemoryStore(tmp2)
        ms.append("pet", "老大你没事吧")
        ms.append("pet", "嘿嘿嘿嘿")
        ms.append("pet", "啊我我我")
        ms.append("pet", "今天天气不错呢")
        hist = ms.history_block(10)
        check("胡话没写进记忆", "嘿嘿嘿嘿" not in hist and "啊我我我" not in hist, hist)
        check("正常话写进了记忆", "老大你没事吧" in hist, hist)
    finally:
        try:
            tmp2.unlink()
        except Exception:
            pass


def test_factify():
    print("")
    print("== 事实化（122B 的短期记忆） ==")
    from pet.factify import factify, is_question
    from pet.memory import MemoryStore

    check("陈述句事实化", factify("我明天要去北京出差") == "老大明天要去北京出差",
          factify("我明天要去北京出差"))
    check("句中的我也能换", factify("今天我有点累") == "老大今天有点累",
          factify("今天我有点累"))
    check("我们 -> 老大", factify("我们明天开会") == "老大明天开会",
          factify("我们明天开会"))
    check("问句不事实化", factify("今天天气怎么样？") == "", factify("今天天气怎么样？"))
    check("带问号的也不事实化", factify("你在干嘛？") == "", factify("你在干嘛？"))
    check("冲着秋裤说的不算老大的事实", factify("你今天怎么样") == "",
          factify("你今天怎么样"))
    check("识别疑问句", is_question("你吃饭了吗") and not is_question("我吃饱了"))

    import tempfile
    from pathlib import Path
    tmp = Path(tempfile.gettempdir()) / "haru_factify_test.jsonl"
    try:
        tmp.unlink()
    except Exception:
        pass
    ms = MemoryStore(tmp)
    ms.append("user", "我明天要去北京出差")
    ms.append("pet", "好呀老大，一路顺风")
    g = ms.gists()
    check("老大说的话会事实化成一条短期事实",
          any("北京" in x for x in g), g)
    check("模型自己的输出绝不事实化（复读闭环的根）",
          not any("一路顺风" in x for x in g), g)
    blk = ms.facts_block()
    check("短期事实进了事实卡", "北京" in blk, blk)
    check("事实卡是陈述句，不带引号", '"' not in blk and "「" not in blk, blk)
    # TTL 这条要有确定性：0.0001s 的窗口太窄，时钟分辨率下会时灵时不灵。
    time.sleep(0.02)
    check("超时的短期事实会被丢掉", ms.gists(max_age=0.005) == [],
          ms.gists(max_age=0.005))

    ms2 = MemoryStore(tmp, recent_facts=False)
    check("--no-recent-facts 能整个关掉", ms2.gists() == [], ms2.gists())
    try:
        tmp.unlink()
    except Exception:
        pass


def test_history_mode():
    print("")
    print("== 记忆注入策略（122B 复读的根因）==")
    from pet.card import (HISTORY_MODE_FACTS, HISTORY_MODE_NARRATE, HISTORY_MODE_QUOTE,
                          build_system_prompt)

    hist = "秋裤：老大你今天忙到什么时候呀"
    facts = "- 老大叫老大"

    p_facts = build_system_prompt("user_talk", "老大就在旁边", persona="tuan",
                                  facts=facts, history=hist, other_name="老大",
                                  history_mode=HISTORY_MODE_FACTS)
    check("facts 模式不注入原话", "忙到什么时候" not in p_facts, p_facts)
    check("facts 模式保留事实卡", "老大叫老大" in p_facts, p_facts)

    p_quote = build_system_prompt("user_talk", "老大就在旁边", persona="tuan",
                                  facts=facts, history=hist, other_name="老大",
                                  history_mode=HISTORY_MODE_QUOTE)
    check("quote 模式注入原话", "忙到什么时候" in p_quote, p_quote)

    p_narr = build_system_prompt("user_talk", "老大就在旁边", persona="tuan",
                                 facts=facts, history=hist, other_name="老大",
                                 history_mode=HISTORY_MODE_NARRATE)
    check("narrate 模式不注入原话", "忙到什么时候" not in p_narr, p_narr)

    # 122B 后端自动选 facts，4B 选 quote
    from pet.backend import MockBackend
    from pet.dialogue import Dialogue, DialogueConfig
    d_llama = Dialogue(backend=MockBackend(), config=DialogueConfig())
    d_llama.backend.name = "llama"
    check("122B 用 facts 模式", d_llama._history_mode() == HISTORY_MODE_FACTS,
          d_llama._history_mode())
    d_4b = Dialogue(backend=MockBackend(), config=DialogueConfig())
    d_4b.backend.name = "torch"
    check("4B 用 quote 模式", d_4b._history_mode() == HISTORY_MODE_QUOTE,
          d_4b._history_mode())
    d_manual = Dialogue(backend=MockBackend(),
                         config=DialogueConfig(history_mode="narrate"))
    check("手动指定模式生效", d_manual._history_mode() == HISTORY_MODE_NARRATE,
          d_manual._history_mode())


def test_prompt_echo_guard():
    print("")
    print("== 提示词回声（背角色卡）==")
    from pet.backend import MockBackend
    from pet.card import (HISTORY_MODE_FACTS, build_line_prompt,
                          build_system_prompt)
    from pet.dialogue import Dialogue, DialogueConfig

    d = Dialogue(backend=MockBackend(), memory=None,
                 config=DialogueConfig(persona="tuan"))
    d._prompt_text = build_system_prompt("user_talk", "老大就在旁边", persona="tuan")

    # 真机事故里她背的是这一段
    bad = "秋裤我是老大 我是老大的小伙伴我是秋裤的"
    check("认出背角色卡", d._looks_like_prompt_echo(bad) != "",
          d._looks_like_prompt_echo(bad))

    # 正常话不能被误杀
    for good in ("老大你还没睡醒吗", "你说啊", "诶，老大还在吗？",
                 "今天天气不错呢", "我在这儿陪着你呢"):
        check("正常话不误杀：%s" % good, d._looks_like_prompt_echo(good) == "",
              d._looks_like_prompt_echo(good))

    # --- 2026-12-07 真机事故：/say 说的那句被回声闸整轮作废 ---
    # 根因：_line_prompt 把台词原文写进提示词，模型说出来必然命中 >= 6 字。
    line = "老大我在呢，天亮了"
    d._prompt_text = build_line_prompt(line, persona="tuan")
    d._echo_basis = d._line_basis(line)
    check("台词不被当照抄（/say 路径）",
          d._looks_like_prompt_echo(line) == "",
          d._looks_like_prompt_echo(line))
    check("台词基准里已经没有台词本身",
          line.replace("，", "") not in d._echo_basis.replace("，", ""),
          d._echo_basis)
    check("台词路径仍能抓背角色卡",
          d._looks_like_prompt_echo(bad) != "",
          d._looks_like_prompt_echo(bad))

    # --- 事实卡/历史原话不该算「照抄提示词」 ---
    # 她正常提到老大明天的安排，不该整轮被丢弃。
    d2 = Dialogue(backend=MockBackend(), memory=None,
                  config=DialogueConfig(persona="tuan"))
    d2._prompt_text = build_system_prompt(
        "user_talk", "老大就在旁边", persona="tuan",
        facts="老大明天要去北京出差", history="",
        history_mode=HISTORY_MODE_FACTS)
    d2._echo_basis = d2._card_basis()
    check("事实卡不算照抄",
          d2._looks_like_prompt_echo("老大明天要去北京出差") == "",
          d2._looks_like_prompt_echo("老大明天要去北京出差"))
    check("背角色卡照样抓（事实卡在场时）",
          d2._looks_like_prompt_echo(bad) != "",
          d2._looks_like_prompt_echo(bad))


def test_backend():
    print("")
    print("== 后端抽象 ==")
    from pet.backend import BACKENDS, MockBackend, describe_backends

    check("三种后端都在", set(BACKENDS) == set(["torch", "llama", "vllm"]),
          list(BACKENDS))
    desc = describe_backends()
    check("有后端说明", "torch" in desc and "llama" in desc and "vllm" in desc)

    mb = MockBackend()
    mb.open("角色卡")
    f = mb.start()
    check("Mock 出帧", f is not None and f.text != "", f.text if f else None)


def test_dialogue():
    print("")
    print("== 对话主管 ==")
    from pet.backend import MockBackend
    from pet.dialogue import Dialogue, DialogueConfig, TurnPhase

    d = Dialogue(backend=None, memory=None)
    check("初始状态空闲", d.phase == TurnPhase.IDLE, d.phase)
    check("初始没有说话", not d.speaking)

    sentences = []
    d2 = Dialogue(backend=MockBackend(), memory=None,
                  config=DialogueConfig(persona="tuan"),
                  on_sentence=lambda s, k: sentences.append(s))
    d2.start()
    d2.feed(None, True, 0.5)      # 用户开口，打开允许窗口
    for _ in range(30):
        d2.feed(None, False, 0.0)
    check("Mock 能出句子", len(sentences) >= 1, sentences)


def test_mic_vad():
    print("")
    print("== 麦克风判定 ==")
    import numpy as np
    from pet.mic import MicInput

    # 安静麦克风：噪声底 5e-5，说话 8e-4（信噪比 16 倍）
    m = MicInput(threshold=0.008, gain=1.0)
    rng = np.random.default_rng(0)
    noise = (rng.standard_normal(3200) * 0.00005).astype(np.float32)
    speech = (rng.standard_normal(3200) * 0.0008).astype(np.float32)
    got = []

    def drain():
        out = []
        while True:
            try:
                out.append(m._q.get_nowait())
            except Exception:
                break
        return out

    for _ in range(60):
        m._emit(noise.copy())
    drain()
    check("噪声底已建立", m._floor > 0, m._floor)

    m._emit(speech.copy())
    items = drain()
    voiced = items[-1][1] if items else False
    check("安静麦也能判出说话", bool(voiced), voiced)

    m._emit(noise.copy())
    items = drain()
    quiet = items[-1][1] if items else True
    check("噪声不算说话", not quiet, quiet)

    # 增益必须在 VAD 之前生效
    m2 = MicInput(threshold=0.008, gain=4.0)
    m2._emit((rng.standard_normal(3200) * 0.0001).astype(np.float32))
    it2 = m2._q.get_nowait()
    check("增益作用在电平上", it2[2] > 0.0004, it2[2])

    # 用本机实测电平回归：底噪 6e-5、说话 6e-4（USBAudio2.0 真实量级）
    m3 = MicInput(threshold=0.008, gain=1.0, agc=True)
    rng2 = np.random.default_rng(1)
    noise2 = (rng2.standard_normal(3200) * 0.00006).astype(np.float32)
    speech2 = (rng2.standard_normal(3200) * 0.0006).astype(np.float32)
    for _ in range(60):
        m3._emit(noise2.copy())
    while True:
        try:
            m3._q.get_nowait()
        except Exception:
            break
    m3._emit(speech2.copy())
    it3 = m3._q.get_nowait()
    check("安静声卡 + AGC 判出说话", bool(it3[1]), it3)
    check("AGC 把电平拉到阈值之上", it3[2] >= 0.008, it3[2])
    check("AGC 倍数生效", m3.level_info()["gain"] > 5.0, m3.level_info())

    # 关掉 AGC 时，靠信噪比那一路也能判出（阈值路径仍然够不着）
    m4 = MicInput(threshold=0.008, gain=1.0, agc=False)
    for _ in range(60):
        m4._emit(noise2.copy())
    while True:
        try:
            m4._q.get_nowait()
        except Exception:
            break
    m4._emit(speech2.copy())
    it4 = m4._q.get_nowait()
    check("无 AGC 时信噪比仍能判出", bool(it4[1]), it4)




def test_echo_guard():
    print("")
    print("== 回声闸 ==")
    from pet.backend import MockBackend
    from pet.dialogue import Dialogue, DialogueConfig

    d = Dialogue(backend=MockBackend(), memory=None,
                 config=DialogueConfig(persona="tuan", echo_guard=3.0,
                                       vad_threshold=0.008, barge_frames=3))
    d.start()
    d.speaking = True
    d.feed(None, True, 0.010)        # 回声级：低于 阈值×3
    check("回声级不会自己打断自己", d.speaking, d.speaking)
    d.feed(None, True, 0.050)        # 明显更响，但只有一帧
    check("一帧杂音不打断（v3.3）", d.speaking, d.speaking)
    d.feed(None, True, 0.050)
    d.feed(None, True, 0.050)        # 连续 3 帧才算真插话
    check("连续多帧才算插话", not d.speaking, d.speaking)

    d2 = Dialogue(backend=MockBackend(), memory=None,
                  config=DialogueConfig(persona="tuan", echo_guard=1.0,
                                        vad_threshold=0.008, barge_frames=3))
    d2.start()
    d2.speaking = True
    for _ in range(3):
        d2.feed(None, True, 0.010)   # 闸门关掉，回声也打断
    check("闸门关掉时不拦回声", not d2.speaking, d2.speaking)

def test_agent_bridge():
    print("")
    print("== Agent 接入层 ==")
    import json as _json
    import urllib.request as _urlreq
    from pet.agent_bridge import (AgentBridge, label_for_tool, normalize_action,
                                  normalize_status, parse_hook_payload)

    check("状态归一化", normalize_status("coding") == "working")
    check("未知状态被丢弃", normalize_status("乱七八糟") == "")
    check("动作归一化", normalize_action("celebrate") == "happy")
    check("工具标签", label_for_tool("Edit") == "写代码中…", label_for_tool("Edit"))
    check("浏览器工具标签", label_for_tool("web_fetch") == "查阅资料中…")

    ev = parse_hook_payload({"hookEventName": "PreToolUse", "tool_name": "Edit",
                              "transcriptPath": "C:/tmp/claude/x.jsonl"})
    check("认出 Claude Code", ev is not None and ev.source == "Claude Code",
          ev.source if ev else None)
    check("工具转状态", ev is not None and ev.status == "working")
    check("工具带文案", ev is not None and ev.text == "写代码中…",
          ev.text if ev else None)

    ev2 = parse_hook_payload({"status": "done", "session": "s1",
                              "transcriptPath": "C:/tmp/codex/s.jsonl"})
    check("认出 Codex", ev2 is not None and ev2.source == "Codex")
    check("带 session", ev2 is not None and ev2.session == "s1")

    got = []
    said = []
    remembered = []

    bridge = AgentBridge(port=27421, on_event=lambda e: got.append(e),
                          on_say=lambda t, k: said.append((t, k)),
                          status_provider=lambda: {"gpu": 42},
                          remember=lambda t: remembered.append(t))
    ok = bridge.start()
    check("HTTP MCP 起来了", ok)
    if not ok:
        return

    try:
        req = _urlreq.Request(f"http://127.0.0.1:{bridge.port}/mcp",
                               data=_json.dumps({"jsonrpc": "2.0", "id": 1,
                                                 "method": "initialize"}).encode(),
                               headers={"Content-Type": "application/json"})
        with _urlreq.urlopen(req, timeout=5) as r:
            obj = _json.loads(r.read().decode())
        check("MCP initialize",
              obj.get("result", {}).get("serverInfo", {}).get("name") == "haru-pet",
              obj)

        req = _urlreq.Request(f"http://127.0.0.1:{bridge.port}/mcp",
                               data=_json.dumps({"jsonrpc": "2.0", "id": 2,
                                                 "method": "tools/list"}).encode(),
                               headers={"Content-Type": "application/json"})
        with _urlreq.urlopen(req, timeout=5) as r:
            obj = _json.loads(r.read().decode())
        names = [t["name"] for t in obj.get("result", {}).get("tools", [])]
        check("工具齐全", set(names) == set(["get_system_status", "get_pet_mood",
                                             "haru_say", "pet_remember"]), names)

        req = _urlreq.Request(f"http://127.0.0.1:{bridge.port}/mcp",
                               data=_json.dumps({"jsonrpc": "2.0", "id": 3,
                                                 "method": "tools/call",
                                                 "params": {"name": "haru_say",
                                                            "arguments": {"text": "搞定啦"}}}).encode(),
                               headers={"Content-Type": "application/json"})
        with _urlreq.urlopen(req, timeout=5) as r:
            _json.loads(r.read().decode())
        check("haru_say 生效", said == [("搞定啦", "agent_say")], said)

        req = _urlreq.Request(f"http://127.0.0.1:{bridge.port}/mcp",
                               data=_json.dumps({"jsonrpc": "2.0", "id": 4,
                                                 "method": "tools/call",
                                                 "params": {"name": "pet_remember",
                                                            "arguments": {"text": "老大在写代码"}}}).encode(),
                               headers={"Content-Type": "application/json"})
        with _urlreq.urlopen(req, timeout=5) as r:
            _json.loads(r.read().decode())
        check("pet_remember 生效", remembered == ["老大在写代码"], remembered)

        req = _urlreq.Request(f"http://127.0.0.1:{bridge.port}/hook",
                               data=_json.dumps({"status": "done",
                                                 "transcriptPath": "C:/tmp/claude/y.jsonl"}).encode(),
                               headers={"Content-Type": "application/json"})
        with _urlreq.urlopen(req, timeout=5) as r:
            obj = _json.loads(r.read().decode())
        check("hook 摄入成功", obj.get("ok") is True, obj)
        check("hook 事件回调", len(got) == 1 and got[0].status == "done",
              got[0].to_dict() if got else None)

        with _urlreq.urlopen(f"http://127.0.0.1:{bridge.port}/health", timeout=5) as r:
            obj = _json.loads(r.read().decode())
        check("health 可用", obj.get("ok") is True, obj)
    finally:
        bridge.stop()


def test_gate_energy():
    print("")
    print("== 语音门控（能量判据，v3.1）==")
    import numpy as np
    from pet.backend import Frame
    from pet.player import SpeechGate

    PAD, EOP = 248076, 248071
    loud = (np.random.default_rng(1).standard_normal(3200) * 0.05).astype(np.float32)
    quiet = np.full(3200, 3e-05, dtype=np.float32)

    # pad token 但音频是真语音 -> 必须保留（这正是「说到一半被掐断」的元凶）
    gate = SpeechGate(silent_tokens={PAD, EOP}, tail_frames=0)
    f = Frame(audio=loud, text="", done=False, token=PAD)
    out = gate.pcm(f)
    peak = float(np.max(np.abs(out)))
    check("pad 帧里的真语音不会被静音", peak > 0.01, peak)

    # pad token 且是真静音 -> 换成数字静音
    gate2 = SpeechGate(silent_tokens={PAD, EOP}, tail_frames=0)
    f2 = Frame(audio=quiet, text="", done=False, token=PAD)
    out2 = gate2.pcm(f2)
    check("真静音照样换成数字静音", float(np.max(np.abs(out2))) < 1e-6,
          float(np.max(np.abs(out2))))

    # 有文字 token -> 一律算说话
    gate3 = SpeechGate(silent_tokens={PAD, EOP}, tail_frames=0)
    f3 = Frame(audio=quiet, text="好", done=False, token=1234)
    check("有文字 token 一律算说话", gate3.is_speech(f3) is True)


def test_turn_lock():
    print("")
    print("== 放行权限锁到整轮结束 ==")
    from pet.backend import MockBackend
    from pet.dialogue import Dialogue, DialogueConfig

    # 关掉插话打断：这里只想单独验证「放行权限」的逻辑
    d = Dialogue(backend=MockBackend(), memory=None,
                 config=DialogueConfig(persona="tuan", voice_window=0.05,
                                       barge_in=False))
    d.start()
    check("开口后进入说话状态", d.speaking, d.speaking)
    d.feed(None, True, 0.2)          # 用户出声，打开允许窗口

    # 模拟「用户出声后的允许窗口已经过期」
    d._allow_until = 0.0
    for _ in range(12):
        d.feed(None, False, 0.0)
    check("窗口过期也不收回本轮权限", d._turn_allowed and d.speaking,
          (d._turn_allowed, d.speaking))

    # 结束这一轮后，窗口过期就该拦住新一轮
    d._end_turn()
    d._allow_until = 0.0
    for _ in range(15):
        d.feed(None, False, 0.0)
    check("窗口过期后新一轮被拦下", not d.speaking, d.speaking)


def test_echo_correlation():
    print("")
    print("== 回声相关性判定 ==")
    import numpy as np
    from pet.echo import EchoDetector

    det = EchoDetector()
    rng = np.random.default_rng(7)
    out = (rng.standard_normal(3200) * 0.05).astype(np.float32)
    t = 100.0

    info = det.analyze(out, t, out, t)
    check("自己的声音被判成回声", info["echo"], info)

    other = (rng.standard_normal(3200) * 0.05).astype(np.float32)
    info2 = det.analyze(other, t, out, t)
    check("不相干的声音不算回声", not info2["echo"], info2)

    # 没有参考信号时不要瞎判
    info3 = det.analyze(other, t, None, 0.0)
    check("没有参考时不判回声", not info3["echo"], info3)


def test_soft_rebuild():
    print("")
    print("== 软重建（静置后不能崩）==")
    from pet.backend import MockBackend
    from pet.dialogue import Dialogue, DialogueConfig

    d = Dialogue(backend=MockBackend(), memory=None,
                 config=DialogueConfig(persona="tuan"))
    d.start()
    d.feed(None, True, 0.2)
    # 静置 5 分钟（或聊满 12 轮）会触发软重建：换新会话后必须还能继续 step()。
    # v3 这里只 open() 不 start()，下一帧直接 RuntimeError 把后端带崩。
    d.soft_rebuild(speak_first=False)
    ok = True
    try:
        for _ in range(5):
            d.feed(None, False, 0.0)
    except RuntimeError as exc:
        ok = False
        print(f"    重建后报错：{exc}")
    check("软重建后还能继续对话", ok, ok)


def test_barge_and_jitter():
    print("")
    print("== 打断策略 / 抖动缓冲 / 淡出（v3.3）==")
    import numpy as np
    from pet.backend import MockBackend
    from pet.dialogue import Dialogue, DialogueConfig
    from pet.player import AudioPlayer

    # 1) 插话计数只在「它正在说话」时累加。
    #    v3 不管它说不说话都在累加，等它一开口计数早就满了，
    #    下一个有声帧直接把它自己打断——用户说的「抽风」。
    d = Dialogue(backend=MockBackend(), memory=None,
                 config=DialogueConfig(persona="tuan", barge_frames=3,
                                       echo_guard=1.0, vad_threshold=0.008))
    d.start()
    d.speaking = False
    for _ in range(6):
        d.feed(None, True, 0.2)     # 用户一直在说话，它还没开口
    d.speaking = True               # 现在它开口了
    d.feed(None, True, 0.2)
    check("它刚开口不会被立刻打断", d.speaking, d.speaking)

    # 2) 抖动缓冲：目标深度来自配置
    pl = AudioPlayer(target_depth=6)
    pl.enabled = True          # 不开声卡也要能测队列
    check("播放器记住目标深度", pl.target_depth == 6, pl.target_depth)
    pcm = np.zeros(3200, dtype=np.float32)
    for _ in range(10):
        pl.push(pcm)
    check("队列深度按目标累积", pl.qsize() == 10, pl.qsize())
    st = pl.depth_stats()
    check("深度统计可用", st["samples"] == 10 and st["max"] >= 6, st)

    # 3) 淡出：打断时音量降到 0，不是一刀切
    pl._gain = 1.0
    pl.fade_out(0.4)
    check("淡出会把音量推向 0", pl._gain_target == 0.0, pl._gain_target)
    pl.fade_in(0.3)
    check("下一轮淡回 1", pl._gain_target == 1.0, pl._gain_target)

    # 4) 运行统计字段齐全
    st2 = d.stats()
    for k in ("interrupts", "infer_ms", "queue", "phase"):
        check("统计含 " + k, k in st2, st2)


def test_voice_before_text():
    print("")
    print("== 「有字没声」两道闸（v3.4）==")
    from pet.backend import MockBackend
    from pet.dialogue import Dialogue, DialogueConfig
    from pet.player import AudioPlayer

    class FakePlayer:
        """只会收、不会播的假播放器：模拟「模型出帧了，喇叭还没出声」。"""
        enabled = True
        muted = False

        def __init__(self):
            self.pushed = []
            self.played_tag = None
            self.played_out_rms = 0.0
            self.played_rms = 0.0

        def push(self, pcm, tag=None):
            self.pushed.append((pcm, tag))

        def qsize(self):
            return len(self.pushed)

        def fade_in(self, seconds=0.3):
            pass

        def fade_out(self, seconds=0.4):
            pass

        def clear(self):
            pass

        def recent_output(self, t0, t1):
            return None, None

        def depth_stats(self):
            return {"min": 0, "max": 0, "avg": 0.0, "samples": 0,
                    "underruns": 0, "drops": 0}

    # 1) 这一轮还没出声（喇叭还没播）-> 用户插话也不打断她
    d = Dialogue(backend=MockBackend(), memory=None,
                 config=DialogueConfig(persona="tuan", echo_guard=1.0,
                                       vad_threshold=0.008, barge_frames=3,
                                       barge_wait_seconds=99.0))
    d.start()
    d.speaking = True
    d._turn_audible = False          # 模拟「这一轮还没出声」
    for _ in range(6):
        d.feed(None, True, 0.5)
    check("没出声的轮次不被打断（否则就是有字没声）", d.interrupts == 0,
          d.interrupts)

    # 2) 出声之后再插话照旧生效
    d._turn_audible = True
    for _ in range(3):
        d.feed(None, True, 0.5)
    # 注：打断后模型会接着说，下一帧就起新一轮，所以看的是打断计数
    check("出声之后仍然能插话", d.interrupts == 1, d.interrupts)

    # 3) 文字等声音一起出现：喇叭没出声时气泡不能有字
    texts = []
    pl = FakePlayer()
    d3 = Dialogue(backend=MockBackend(), memory=None,
                  config=DialogueConfig(persona="tuan"),
                  player=pl, on_text=lambda t, k: texts.append(t))
    d3.start()
    check("喇叭没出声时气泡不出字", texts == [], texts)
    pl.played_tag = d3._turn_id       # 模拟喇叭把这一轮播出去（有声）
    pl.played_out_rms = 0.1
    d3.feed(None, False, 0.0)
    check("出声之后文字才上气泡", len(texts) > 0, texts)

    # 4) 整轮都没出声：气泡不留字（不然还是「有字没声」）
    texts2 = []
    d4 = Dialogue(backend=MockBackend(), memory=None,
                  config=DialogueConfig(persona="tuan"),
                  player=FakePlayer(), on_text=lambda t, k: texts2.append(t))
    d4.start()
    d4._end_turn()
    check("整轮没出声就不显示字", texts2 == [], texts2)
    check("统计出无声轮次", d4.silent_turns >= 1, d4.silent_turns)

    # 5) 打断之后余音不会冒出来：淡出到底就把队列丢掉
    pl2 = AudioPlayer(target_depth=6)
    pl2.enabled = True
    pl2._gain = 1.0
    pl2.fade_out(0.4)
    check("淡出会标记清队列", pl2._clear_on_fade, pl2._clear_on_fade)
    pl2.fade_in(0.3)
    check("下一轮淡回时先清掉余音",
          (not pl2._clear_on_fade) and pl2._gain == 0.0,
          (pl2._clear_on_fade, pl2._gain))

def test_characters():
    print("")
    print("== 角色三轴（形象 × 性格 × 音色）==")
    from pet.characters import (catalog, get_character, list_characters,
                                resolve, voice_path)

    check("有角色预设", len(list_characters()) >= 3, list_characters())
    c = get_character("mimi")
    check("预设带三轴", all(k in c for k in ("sprite", "persona", "voice")), c)

    r1 = resolve(character="mimi")
    r2 = resolve(character="mimi", sprite="pixelboy")
    check("形象可以单独覆盖",
          r2["sprite"] == "pixelboy" and r2["persona"] == r1["persona"],
          (r1, r2))
    r3 = resolve(character="mimi", voice="yunxi")
    check("音色可以单独覆盖",
          r3["voice"] == "yunxi" and r3["sprite"] == r1["sprite"], (r1, r3))

    cat = catalog()
    check("清单含三轴",
          all(k in cat for k in ("sprites", "personas", "voices", "characters")),
          list(cat))
    check("每个形象都切好帧了", all(s["ready"] for s in cat["sprites"]),
          cat["sprites"])
    check("随仓库分发的音色都在",
          all(v["ready"] for v in cat["voices"] if not v.get("local_only")),
          cat["voices"])
    check("现役参考音在位",
          any(v["id"] == "huihui" and v["ready"] for v in cat["voices"]),
          cat["voices"])
    p = voice_path("huihui")
    check("音色能解析成文件", bool(p) and Path(p).exists(), p)
    check("未知音色返回 None", voice_path("压根没有的音色") is None)


def test_character_swap_queue():
    print("")
    print("== 换角色（排队 + 主线程重建）==")
    from pet.backend import MockBackend
    from pet.dialogue import Dialogue, DialogueConfig

    d = Dialogue(backend=MockBackend(), memory=None,
                 config=DialogueConfig(persona="tuan"),
                 voice_id="huihui", voice_path="assets/voice.wav")

    # 只换形象：音色没变 -> 不该排队
    # （否则用户每点一下形象就要重建会话，卡一下，还可能打断它说话）
    applied = d.set_character(persona=None, voice_path="assets/voice.wav", voice_id="huihui")
    check("音色没变不排队", not applied and not d.has_pending(), applied)

    # 只换性格 -> 要排队
    applied = d.set_character(persona="sharp", voice_path="assets/voice.wav", voice_id="huihui")
    check("换性格会排队", applied.get("persona") == "sharp" and d.has_pending(), applied)

    # 换成真的不同的音色 -> 要排队
    applied = d.set_character(persona="sharp", voice_path="assets/voices/yunxi.wav", voice_id="yunxi")
    check("换音色会排队", applied.get("voice") == "yunxi", applied)

    # 主线程执行重建
    check("主线程重建生效", d.apply_pending() is True)
    check("重建后记住音色", d.voice_id == "yunxi", d.voice_id)
    check("重建后性格生效", d.cfg.persona == "sharp", d.cfg.persona)
    check("队列清空", not d.has_pending())


def test_pet_menu():
    print("")
    print("== 桌宠身上的右键菜单 ==")
    import sys as _sys
    from pathlib import Path as _Path
    _root = _Path(__file__).resolve().parent.parent
    if str(_root / "desktop") not in _sys.path:
        _sys.path.insert(0, str(_root / "desktop"))
    import pet_window as pw
    import tray
    from pet.characters import catalog

    cat = catalog()
    items = pw.build_pet_menu(cat)
    labels = [it[2] for it in items]
    check("菜单里没有角色选择（这一版只留一个形象）",
          "选择角色" not in labels, labels)
    check("菜单没有角色选择页入口",
          "打开角色选择页…" not in labels, labels)
    check("菜单有性格 / 音色两个子菜单",
          all(x in labels for x in ("选择性格", "选择音色")), labels)
    check("菜单有隐藏 / 静音 / 退出",
          all(x in labels for x in ("隐藏桌宠", "静音", "退出桌宠")), labels)

    subs = {it[2]: it[3] for it in items if it[0] == "sub"}
    check("这一版只暴露一个角色预设", len(cat["characters"]) == 1, cat["characters"])
    check("性格子菜单项数对",
          len(subs["选择性格"]) == len(cat["personas"]), len(subs["选择性格"]))
    check("音色子菜单项数对",
          len(subs["选择音色"]) == len(cat["voices"]), len(subs["选择音色"]))

    # 命令号 -> 发给后端的 spec
    # 角色命令号这一版没有菜单入口了，但解析逻辑留着（下一版加新角色直接能用）。
    spec = pw.resolve_menu_command(tray.CMD_CHARACTER_BASE + 1, cat)
    check("角色命令号没入口时返回空", spec is None, spec)
    spec = pw.resolve_menu_command(tray.CMD_PERSONA_BASE, cat)
    check("性格命令号对得上",
          spec == {"persona": cat["personas"][0]["id"]}, spec)
    spec = pw.resolve_menu_command(tray.CMD_VOICE_BASE + 2, cat)
    check("音色命令号对得上",
          spec == {"voice": cat["voices"][2]["id"]}, spec)
    check("打开选择页不是换角色",
          pw.resolve_menu_command(tray.CMD_OPEN_SELECTOR, cat) is None)
    check("退出不是换角色",
          pw.resolve_menu_command(tray.CMD_QUIT, cat) is None)

    # 真正的 Win32 菜单能不能建出来。
    # v3.3 的 bug：子菜单句柄按 c_void_p 传给 AppendMenuW（第三个参数声明是
    # c_size_t），直接抛 ArgumentError，又被 except 吞掉 —— 菜单一个都没建出来，
    # 表现就是「右键点了没反应」。
    menu, subs = tray.build_menu(items)
    try:
        check("真菜单建出来了", bool(menu), menu)
        check("两个子菜单都建了", len(subs) == 2, len(subs))
    finally:
        for s in subs:
            tray.user32.DestroyMenu(s)
        tray.user32.DestroyMenu(menu)

    # 右键检测：注入状态，不用真去动鼠标
    st = pw.State()
    st.win_pos = [100, 100]
    pw.poll_input(st, key_state={pw.VK_RBUTTON: True}, cursor=(150, 200))
    check("右键按在她身上 -> 要弹菜单", st.menu_at == (150, 200), st.menu_at)
    pw.poll_input(st, key_state={pw.VK_RBUTTON: False}, cursor=(150, 200))
    check("右键松开 -> 复位", st.rbtn_down is False, st.rbtn_down)
    st.menu_at = None
    pw.poll_input(st, key_state={pw.VK_RBUTTON: True}, cursor=(600, 700))
    check("右键按在别处 -> 不弹菜单", st.menu_at is None, st.menu_at)
    pw.poll_input(st, key_state={pw.VK_RBUTTON: False}, cursor=(600, 700))

    # 菜单主人：必须能拿到前台资格，否则 TrackPopupMenu 会把菜单秒关
    owner = pw.MenuOwner()
    ok = owner.create()
    check("菜单主人窗口能建出来", ok, owner.hwnd)
    if ok:
        prev = tray.force_foreground(owner.hwnd)
        fg = int(tray.user32.GetForegroundWindow() or 0)
        check("菜单主人能拿到前台资格", fg == int(owner.hwnd or 0),
              (fg, owner.hwnd))
        tray.restore_foreground(prev)
        owner.close()


def test_model_choice():
    print("")
    print("== 启动时选模型（4B / 122B）==")
    import argparse
    import builtins
    import contextlib
    import io
    import os
    import main as app

    def mkargs(**kw):
        ns = argparse.Namespace(backend="auto", gguf=None)
        for k, v in kw.items():
            setattr(ns, k, v)
        return ns

    class _Tty(io.StringIO):
        def isatty(self):
            return True

    real_input = builtins.input
    real_stdin = sys.stdin

    def ask(answers):
        it = iter(answers)
        builtins.input = lambda *a, **k: next(it)

    try:
        check("显式 torch 就直接用",
              app._choose_backend(mkargs(backend="torch")) == "torch")
        check("显式 llama 就直接用",
              app._choose_backend(mkargs(backend="llama")) == "llama")

        os.environ["HARU_BACKEND"] = "llama"
        try:
            check("HARU_BACKEND 生效", app._choose_backend(mkargs()) == "llama")
        finally:
            os.environ.pop("HARU_BACKEND", None)

        sys.stdin = io.StringIO("")
        check("非交互默认 4B", app._choose_backend(mkargs()) == "torch")

        sys.stdin = _Tty("")
        with contextlib.redirect_stdout(io.StringIO()):
            ask(["1"])
            check("交互选 1 -> 4B", app._choose_backend(mkargs()) == "torch")

            real_ready = app._llama_ready
            app._llama_ready = lambda a: (False, "测试：没准备好")
            try:
                ask(["2", "y"])
                check("122B 没准备好 -> 退回 4B",
                      app._choose_backend(mkargs()) == "torch")
            finally:
                app._llama_ready = real_ready

            app._llama_ready = lambda a: (True, "")
            try:
                ask(["2"])
                check("122B 准备好了 -> 用 llama",
                      app._choose_backend(mkargs()) == "llama")
            finally:
                app._llama_ready = real_ready
    finally:
        builtins.input = real_input
        sys.stdin = real_stdin


def test_turn_length():
    print("")
    print("== 话轮不能无限长 ==")
    import time
    from pet.backend import MockBackend
    from pet.dialogue import Dialogue, DialogueConfig

    # turn_gap_frames 给到天荒地老（模拟模型自己说个没完），
    # 只靠 max_turn_seconds 这道硬闸把话轮收回来。
    d = Dialogue(backend=MockBackend(), memory=None,
                 config=DialogueConfig(persona="tuan", turn_gap_frames=1000000,
                                      max_turn_seconds=0.2))
    d.start()
    d.feed(None, True, 0.5)
    started = d.speaking
    check("用户开口后它开始说话", started, d.speaking)
    t0 = time.time()
    while time.time() - t0 < 3.0 and d.speaking:
        d.feed(None, False, 0.0)
        time.sleep(0.02)
    check("到点强制收话（不让它霸着话轮）", not d.speaking,
          (round(time.time() - t0, 2), d.speaking))


def test_sprite_guard():
    print("")
    print("== 切帧安全阀（v3.3 死机复盘）==")
    sys.path.insert(0, str(ROOT / "scripts"))
    from PIL import Image
    from build_pixelkid import MAX_CANVAS, MAX_PIXELS, plan_anim

    cell = Image.new("RGB", (400, 400), (255, 255, 255))
    cell.paste(Image.new("RGB", (100, 200), (200, 40, 40)), (150, 100))
    plan = plan_anim("t", [cell] * 4, {"cols": 2, "rows": 2})
    check("画布边长有界",
          plan["canvas_w"] <= MAX_CANVAS and plan["canvas_h"] <= MAX_CANVAS,
          (plan["canvas_w"], plan["canvas_h"]))
    check("画布像素有界",
          plan["canvas_w"] * plan["canvas_h"] <= MAX_PIXELS,
          plan["canvas_w"] * plan["canvas_h"])

    # 复现死机那次的元凶：内容高度被算成 1 像素 -> 必须直接报错，
    # 绝不能拿它去开一张几十万像素宽的巨图（那会把内存顶爆、机器直接卡死）。
    thin = Image.new("RGB", (400, 400), (255, 255, 255))
    thin.paste(Image.new("RGB", (300, 1), (0, 0, 0)), (50, 200))
    ok = False
    try:
        plan_anim("thin", [thin] * 4, {"cols": 2, "rows": 2})
    except SystemExit:
        ok = True
    check("内容过扁直接报错（不开巨图）", ok)


def main() -> int:
    print("Haru v3 自检")
    print("=" * 40)
    test_utterance()
    test_card()
    test_memory()
    test_sanitize()
    test_factify()
    test_history_mode()
    test_prompt_echo_guard()
    test_backend()
    test_dialogue()
    test_mic_vad()
    test_echo_guard()
    test_gate_energy()
    test_turn_lock()
    test_echo_correlation()
    test_soft_rebuild()
    test_barge_and_jitter()
    test_voice_before_text()
    test_characters()
    test_character_swap_queue()
    test_pet_menu()
    test_model_choice()
    test_turn_length()
    test_sprite_guard()
    test_agent_bridge()
    print("")
    print("=" * 40)
    if FAILURES:
        print("失败 " + str(len(FAILURES)) + " 项：")
        for f in FAILURES:
            print("  - " + f)
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())