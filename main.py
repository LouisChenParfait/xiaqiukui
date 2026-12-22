r"""Haru 桌宠 v3 —— 入口。

v3 相对 v1/v2 的变化（都是冲着用户实测的那几个问题去的）：

  不连贯  -> 会话长期存活 + 角色卡重写（降 backchannel、去「说到一半就忘」）
  没记忆  -> 记忆真的进活会话（软重建）+ 双向记录 + 事实卡
  说一半断 -> 模型产帧按音频时钟节拍，播放器一帧不丢
  太絮叨  -> 断句成整句再显示 + 去重 + 限长 + 人设约束
  不能插话 -> 用户一开口就立刻掐掉它的声音

链路：

    麦克风 -> Dialogue -> Haru 后端(torch / llama / vllm) -> 音频 + 气泡
                        ^
                        |
    Agent(MCP/hook) -> AgentBridge -> haru_say / 表情 / 气泡

用法：

    # 自由对话（麦克风）
    .venv-clean\Scripts\python.exe main.py

    # 换人设 / 换后端
    .venv-clean\Scripts\python.exe main.py --persona sharp
    .venv-clean\Scripts\python.exe main.py --backend llama --llama-quant NVFP4

    # 不加载模型，只验证链路
    .venv-clean\Scripts\python.exe main.py --mock
"""

from __future__ import annotations

import argparse
import logging
import os
import queue
import sys
import threading
import time
import warnings
from pathlib import Path

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
logging.getLogger("transformers").setLevel(logging.ERROR)

# 代理避坑：本地 8998 / 8999 / WebSocket 不能走系统代理
for _var in ("NO_PROXY", "no_proxy"):
    _old = os.environ.get(_var, "")
    _extra = "127.0.0.1,localhost,::1,0.0.0.0"
    os.environ[_var] = (f"{_old},{_extra}" if _old else _extra)

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from pet.agent_bridge import AgentBridge, AgentEvent      # noqa: E402
from pet.backend import build_backend, describe_backends   # noqa: E402
from pet.dialogue import Dialogue, DialogueConfig          # noqa: E402
from pet.strategy import Strategist                      # noqa: E402

from pet.localpaths import find_local_brain_model           # noqa: E402
from pet.mcp_protocol import MCPClient                  # noqa: E402
from pet.memory import MemoryStore                         # noqa: E402


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Haru 桌宠 v3")
    ap.add_argument("--mock", action="store_true", help="不加载模型，只验证链路")
    ap.add_argument("--backend", default="auto", choices=["auto", "torch", "llama", "vllm", "minicpm"],
                    help="模型后端：auto=启动时让你选 4B/122B（非交互默认 4B）/ "
                         "torch=本机PyTorch / llama=122B GGUF / vllm=realtime WS / "
                         "minicpm=MiniCPM5-1B 文本大脑（轻量，要配 --tts-voice 与 ASR）")
    ap.add_argument("--model", default="",
                    help="模型：本地目录优先（默认 models/Haru-4B），也可给 HF 仓库名")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--reference", default="", help="3s-3min 单音色参考音频")
    ap.add_argument("--gguf", default=None, help="llama 后端的 GGUF 目录或文件")
    ap.add_argument("--llama-quant", default="IQ2_S-IQ4_XS", choices=["NVFP4", "IQ2_S-IQ4_XS"],
                    help="量化版本：IQ2_S-IQ4_XS 约 14GiB 显存 + 40GiB 内存（稳）；"
                         "NVFP4 约 20GiB 显存 + 57GiB 内存（质量更好，24GB 卡有点紧）")
    ap.add_argument("--llama-gpu-layers", type=int, default=3,
                    help="llama 后端放显存里的专家层数（每层约 1.3GiB）")
    ap.add_argument("--vllm-url", default="ws://127.0.0.1:8000/v1/realtime?duplex=1")
    ap.add_argument("--persona", default=None,
                    help="性格：tuan / sharp / quiet / anchor（默认随角色预设）")
    ap.add_argument("--character", default="",
                    help="角色预设：tuan / mimi / xiaopang / xiaodi（--list-characters 看全部）")
    ap.add_argument("--sprite", default="",
                    help="形象：pixelkid / pixelcat / pixelboy（覆盖预设）")
    ap.add_argument("--voice", default="",
                    help="音色 id（huihui/xiaoyi/...）或参考音频路径（覆盖预设）")
    ap.add_argument("--list-characters", action="store_true",
                    help="列出所有角色/形象/性格/音色后退出")
    ap.add_argument("--user-name", default="老大", help="它怎么称呼你")
    ap.add_argument("--seed", type=int, default=42, help="采样种子，固定后音色更稳")
    ap.add_argument("--eop-bias", type=float, default=0.8,
                    help="越大模型越早开口（0=不催；0.6~1.0 会明显更爱说话）。\n                         实测 1.2 会把话切得很碎（13 段/6 处磕巴），\n                         0.8 是 7 段/2 处磕巴 —— 默认取 0.8")
    ap.add_argument("--temperature", type=float, default=0.7,
                    help="说话活泼度，越高越发散")
    ap.add_argument("--top-k", type=int, default=25)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--guidance-scale", type=float, default=1.75,
                    help="音频引导强度（官方有效范围 1~2）：越大越贴参考音的音色，"
                         "越小越发散。老大的参考音是女声，但聊久了模型会往"
                         "老大的男声上滑，所以默认取 1.75（比官方默认 1.5 更贴音色）")
    ap.add_argument("--list-personas", action="store_true")
    ap.add_argument("--list-backends", action="store_true")
    ap.add_argument("--list-mics", action="store_true", help="列出所有输入设备后退出")
    ap.add_argument("--mic-device", default=None, help="麦克风设备号或名字片段")
    ap.add_argument("--mic-probe", dest="mic_probe", action="store_true",
                    help="启动时做 2 秒声音自检并自动挑麦克风。"
                         "默认**关**：探针会并行独占开十几个输入设备，"
                         "在这台机器上会把输出端点一起封掉，"
                         "跑完探针后同进程里声音和麦克风都开不了。")
    ap.add_argument("--no-mic-probe", dest="mic_probe", action="store_false")
    ap.add_argument("--mic-probe-seconds", type=float, default=2.0)
    ap.add_argument("--vad-threshold", type=float, default=0.008)
    ap.add_argument("--mic-gain", type=float, default=2.0,
                    help="麦克风增益（现在加在判定之前，会真正生效）")
    ap.add_argument("--no-agc", action="store_true",
                    help="关闭自动增益（自动把说话声拉到目标电平）")
    ap.add_argument("--speak-first", dest="speak_first", action="store_true",
                    help="让它先开口（默认不开口，等老大先说。\n"
                         "开了它可能先背一段自我介绍——实测 base model 会照抄角色卡）")
    ap.add_argument("--no-speak-first", dest="speak_first", action="store_false",
                    help="（默认）让它等老大先开口")
    ap.add_argument("--voice-window", type=float, default=45.0,
                    help="用户出声后允许它开新一轮的秒数（v3 是 20s，\n"
                         "太短会导致模型分几句说时后半句被静音）")
    ap.add_argument("--no-barge-in", dest="barge_in", action="store_false",
                    help="不许插话打断")
    ap.add_argument("--echo-guard", type=float, default=3.0,
                    help="回声闸：它说话时，麦克风要超过阈值×这个倍数才算插话"
                         "（防止它把自己的声音当成人话，自己打断自己；1=关闭闸门）")
    ap.add_argument("--echo-corr", type=float, default=0.35,
                    help="回声相关系数阈值：麦克风信号与自己刚播出的波形相关到"
                         "这个程度就判定是回声，不算插话（pet/echo.py）")
    ap.add_argument("--barge-frames", type=int, default=3,
                    help="连续多少帧判为「真插话」（回声通常只一两帧，\n"
                         "回声闸关掉时可以调到 2~3 更稳）")
    ap.add_argument("--target-queue", type=int, default=6,
                    help="播放器抖动缓冲目标深度（帧，6≈0.8 秒）。缓冲够深，"
                         "推理偶尔卡一下也不会在话中间插静音")
    ap.add_argument("--echo-env", type=float, default=0.45,
                    help="回声判据：包络相关系数阈值（0~1，越低越容易判成回声）")
    ap.add_argument("--no-voice-gate", dest="voice_gate", action="store_false",
                    help="不压制自言自语（默认只在用户近期出声时才让它说话）")
    ap.add_argument("--turn-gap-frames", type=int, default=25,
                    help="连续多少帧**真静音**算这一轮说完（≈3.3s，按音频能量判，\n"
                         "不是按文字——文字 token 是稀疏的）")
    ap.add_argument("--max-turn-seconds", type=float, default=30.0,
                    help="一轮最长多少秒（硬闸：模型霸着话轮不让插话时兜底）")
    ap.add_argument("--soft-rebuild-turns", type=int, default=12,
                    help="每多少轮把记忆重新灌进会话")
    ap.add_argument("--memory", default=None, help="记忆文件路径")
    ap.add_argument("--history-mode", default="auto",
                    choices=["auto", "facts", "quote", "narrate"],
                    help="记忆怎么进提示词。auto = 122B 只给事实卡（默认），4B 给带引号的原话")
    ap.add_argument("--no-recent-facts", action="store_true",
                    help="关掉「事实化」的短期记忆（老大刚说的话改写成陈述句当事实卡）。"
                         "怀疑她复读就加这个")
    ap.add_argument("--tts-voice", default="",
                    help="换嗓子：TTS 引擎:音色id，比如 kokoro:zf_042。\n"
                         "默认空 = 还是秋裤自己（Haru 音频头）的声音。\n"
                         "Haru 继续当大脑（一直听、实时判断、被打断就让话），\n"
                         "只是声音改由 TTS 念：模型自己排的「句中哑巴」就彻底没了。")
    ap.add_argument("--tts-speed", type=float, default=1.0,
                    help="TTS 语速（1.0 = 原速，1.1 稍快）")
    ap.add_argument("--port", type=int, default=8999, help="UI/SSE 端口")
    ap.add_argument("--agent-port", type=int, default=27420, help="HTTP MCP 端口")
    ap.add_argument("--no-agent", action="store_true", help="不启动 HTTP MCP server")
    ap.add_argument("--brain", default="rule", choices=["rule", "mcp", "local"],
                    help="事件台词怎么来。rule=固定模板池（默认）；"
                         "local=本地 MiniCPM5-1B 经 MCP 出台词（不出网）；"
                         "mcp=外部 agent（MCPClient 自己 spawn 的命令）")
    ap.add_argument("--asr", default="medium",
                    choices=["off", "tiny", "base", "small", "medium"],
                    help="离线 ASR（记忆链）：把老大说的话转成文字写进记忆。\n"
                         "off=不启用；medium 默认（简体+标点，最准，CPU 上慢一点）。\n"
                         "base 快但乱（实测把「你怎么才来呀」转成「你個操作你什麼才來呀」）。\n"
                         "本机 HF 缓存里这些模型都在，不用联网；跑在 CPU 上，不占显存。")
    ap.add_argument("--log-file", default="",
                    help="把 stdout/stderr 双写进这个文件（崩溃留证据）。"
                         "顺便开 faulthandler：SIGABRT/SIGSEGV 这类 C 层"
                         "崩溃也会写进去，不用对着空白窗口猜。")
    ap.add_argument("--local-brain-model", default=find_local_brain_model(),
                    help="本地模型目录（--brain local）")
    ap.add_argument("--local-brain-device", default="auto",
                    choices=["auto", "cpu", "cuda"],
                    help="本地模型跑哪：auto=显存够就用 cuda，否则 cpu")
    ap.add_argument("--strategist", default="off", choices=["off", "local"],
                    help="军师：谁给话题抓手。off=不要；local=本地小模型"
                         "在后台说「老大最近在聊什么」，抓手进的是提示词，"
                         "不是她的嘴（所以不延迟）")
    ap.add_argument("--strategy-rebuild-interval", type=float, default=90.0,
                    help="军师换了话题后，至少隔多少秒才重建会话"
                         "（重建才会把新料带进她的提示词；隔太短会话会被拆碎）")
    ap.add_argument("--mcp-agent-command", default="",
                    help="--brain mcp 时要 spawn 的外部 agent 命令（空格分隔）")
    ap.add_argument("--idle-seconds", type=float, default=240.0,
                    help="安静多久后让桌宠自己嘟囔一句（秒）。\n"
                         "默认 4 分钟；0=不主动说话")
    ap.add_argument("--once", action="store_true", help="只处理一个事件后退出")
    return ap


def _print_mics() -> None:
    from pet.mic import print_input_devices
    print_input_devices()


def _resolve_model(args) -> str:
    """模型定位：本地目录优先，别去联网下载。

    v3 踩过的坑：默认写 HF 仓库名 + 启动脚本强制 HF_HUB_OFFLINE=1，
    结果模型明明就在 models/Haru-4B，它却去 HF 下载并被离线模式拒绝：
        OfflineModeIsEnabled: Cannot reach https://hf-mirror.com/api/models/...
    """
    raw = (args.model or "").strip()
    if raw:
        cand = Path(raw)
        if not cand.is_absolute():
            cand = ROOT / raw
        if cand.is_dir():
            os.environ["HF_HUB_OFFLINE"] = "1"
            return str(cand)
        os.environ["HF_HUB_OFFLINE"] = "0"      # 仓库名：允许联网下载
        return raw
    local = ROOT / "models" / "Haru-4B"
    if local.is_dir():
        os.environ["HF_HUB_OFFLINE"] = "1"
        print(f"[main] 使用本地模型：{local}", flush=True)
        return str(local)
    os.environ["HF_HUB_OFFLINE"] = "0"
    return "higurashi-ai/Haru-4B"


def _resolve_minicpm(args) -> str:
    """文本大脑（MiniCPM5-1B）的模型目录。

    --model 指定 > 本机查找（models/ 或各盘 hf_models/）> HF 仓库名。
    """
    raw = (args.model or "").strip()
    if raw:
        cand = Path(raw)
        if not cand.is_absolute():
            cand = ROOT / raw
        if cand.is_dir():
            os.environ["HF_HUB_OFFLINE"] = "1"
            print(f"[main] 使用本地模型：{cand}", flush=True)
            return str(cand)
        os.environ["HF_HUB_OFFLINE"] = "0"
        return raw
    from pet.localpaths import find_local_brain_model
    local = find_local_brain_model()
    if local and Path(local).is_dir():
        os.environ["HF_HUB_OFFLINE"] = "1"
        print(f"[main] 使用本地模型：{local}", flush=True)
        return local
    os.environ["HF_HUB_OFFLINE"] = "0"
    return "openbmb/MiniCPM5-1B"


def _pick_mic(args):
    dev = args.mic_device
    if dev is None and args.mic_probe:
        from pet.mic import probe_input_devices
        print(f"[mic] 声音自检 {args.mic_probe_seconds:.1f}s：请现在对着麦克风说一句话…",
              flush=True)
        ranked = probe_input_devices(seconds=args.mic_probe_seconds)
        for idx, name, peak, rms in ranked[:5]:
            print(f"[mic]   #{idx:<3} peak={peak:.5f} rms={rms:.5f}  {name}", flush=True)
        if ranked and ranked[0][2] >= 0.001:
            dev = ranked[0][0]
            print(f"[mic] 自动选中 #{dev} {ranked[0][1]}", flush=True)
            if ranked[0][2] < 0.01:
                print("[mic] ⚠ 自检期间峰值很低（多半是自检那两秒你还没开口）。"
                      "v3 有自动增益，正常说话即可；仍无反应就加 --mic-gain 8。", flush=True)
    return dev


def _gguf_dir(args) -> Path:
    """122B 的 GGUF 仓库目录（默认本机 models\\Haru-122B-GGUF）。"""
    given = getattr(args, "gguf", None)
    if given:
        return Path(given).expanduser()
    return ROOT / "models" / "Haru-122B-GGUF"


def _llama_ready(args) -> tuple:
    """122B 现在能不能直接跑？返回 (能不能, 缺什么)。

    三样都要齐：
      1) haru_llama 这个 Python 包；
      2) 编好的 libharu_llama.so（llama.cpp + CUDA，本机自己编）；
      3) GGUF 仓库：量化目录里的 *.gguf + 仓库顶层的 config.json / tokenizer.json /
         codec.safetensors（两个 build 共用）。
    """
    try:
        import haru_llama  # noqa: F401
    except Exception:
        return False, ("haru_llama 没装：pip install -e vendor\\Haru\\haru_llama")

    cands = []
    if os.environ.get("HARU_LLAMA_LIB"):
        cands.append(Path(os.environ["HARU_LLAMA_LIB"]))
    if os.environ.get("HARU_LLAMA_HOME"):
        cands.append(Path(os.environ["HARU_LLAMA_HOME"]) / "libharu_llama.so")
    cands.append(Path.home() / ".cache" / "haru_llama" / "libharu_llama.so")
    cands.append(ROOT / "models" / ".haru_llama" / "libharu_llama.so")
    if not any(p.is_file() for p in cands):
        return False, ("llama.cpp 还没编：python -m haru_llama.build"
                       "（要 git + cmake + C++ 编译器 + CUDA）")

    repo = _gguf_dir(args)
    quant_name = getattr(args, "llama_quant", None) or "NVFP4"
    quant = repo / quant_name
    if not repo.is_dir():
        return False, f"没找到 GGUF 仓库目录 {repo}"
    if not quant.is_dir() or not list(quant.glob("*.gguf")):
        return False, (f"{repo} 里没有 {quant_name} 的 *.gguf"
                       "（NVFP4 约 72.3GB，内存紧张用 IQ2_S-IQ4_XS 约 48.5GB）")
    for name in ("config.json", "tokenizer.json", "codec.safetensors"):
        if not (repo / name).is_file() and not (quant / name).is_file():
            return False, f"缺 {name}（跑 scripts\\fetch_gguf_extras.py 补齐）"
    return True, ""


def _choose_backend(args) -> str:
    """启动时让用户选模型：Haru-4B 还是 Haru-122B。

    两者是**同一套全双工架构**（133ms 一帧 / 用户音频 + 模型音频 + 文字三流相加 /
    7.5Hz / 同一个 MeanFlow 音频头 / 同一套角色卡 + 参考音频控制），
    区别在语言底座：

      4B   —— 纯 base model，没有对话 SFT，容易自己说个没完、抢不到话轮；
      122B —— 语言底座是 Qwen3.5-122B-A10B，另用 300 小时合成全双工对话 +
              真实双轨录音做过 SFT，插嘴、附和、抢话这些节奏更稳，更不容易跑飞。

    非交互启动（后台跑、脚本、CI）不打扰人，直接用 4B。
    """
    want = (args.backend or "auto").lower()
    if want != "auto":
        return want
    env = os.environ.get("HARU_BACKEND", "").strip().lower()
    if env in ("torch", "llama", "vllm"):
        print(f"[main] HARU_BACKEND={env}", flush=True)
        return env
    try:
        interactive = bool(sys.stdin) and sys.stdin.isatty()
    except Exception:
        interactive = False
    if not interactive:
        print("[main] 非交互启动：用 Haru-4B（要 122B 就加 --backend llama）", flush=True)
        return "torch"

    print("")
    print("=" * 60, flush=True)
    print(" Haru 桌宠 · 选模型", flush=True)
    print("-" * 60, flush=True)
    print(" 1) Haru-4B（默认，12GB 显存就够，装完即用）", flush=True)
    print("    纯 base model：语言底座是 Qwen3.5 文本模型 + 声码器 + MeanFlow 头。", flush=True)
    print("    架构和 122B 完全一样，但没做过对话 SFT——容易自己说个没完。", flush=True)
    print("", flush=True)
    print(" 2) Haru-122B-A10B-Preview（语言底座换成 Qwen3.5-122B-A10B）", flush=True)
    print("    同一套全双工架构，另用 300 小时合成全双工对话 + 真实双轨录音做了 SFT：", flush=True)
    print("    插嘴、附和、抢话这些对话节奏更稳，更不容易跑飞。", flush=True)
    print("    代价：48~72GB 量化包 + 自己编 llama.cpp（docs\\deploy-122b.md）。", flush=True)
    print("=" * 60, flush=True)
    try:
        ans = input(" 选 1 还是 2（直接回车 = 1）：").strip().lower()
    except (EOFError, KeyboardInterrupt):
        ans = ""
    if ans not in ("2", "2)", "122b", "llama"):
        print("[main] 用 Haru-4B", flush=True)
        return "torch"
    ok, why = _llama_ready(args)
    if ok:
        print("[main] 用 Haru-122B-A10B-Preview（GGUF / llama.cpp）", flush=True)
        return "llama"
    print(f"[main] 122B 现在还跑不了：{why}", flush=True)
    print("       完整步骤见 docs\\deploy-122b.md", flush=True)
    try:
        ans2 = input(" 先用 4B 顶一下？(Y/n) ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        ans2 = "y"
    if ans2 in ("", "y", "yes"):
        print("[main] 先用 Haru-4B", flush=True)
        return "torch"
    print("[main] 已退出（122B 没准备好）", flush=True)
    raise SystemExit(1)


def setup_console() -> None:
    """让控制台能显示中文。

    不靠批处理里的 chcp：那台机器上 PATH 少了 System32 时 chcp 会找不到，
    于是 Python 的 UTF-8 输出全是乱码。这里自己把控制台代码页设成 65001。
    """
    if os.name != "nt":
        return
    try:
        import ctypes
        k = ctypes.windll.kernel32
        k.SetConsoleOutputCP(65001)
        k.SetConsoleCP(65001)
    except Exception:
        pass


def main() -> int:
    setup_console()
    args = _build_parser().parse_args()


    if getattr(args, "log_file", ""):
        from pet.logtee import install as _install_logtee
        _install_logtee(args.log_file)

    if args.list_personas:
        from pet.card import list_personas
        for k in list_personas():
            print(" -", k)
        return 0
    if args.list_backends:
        print(describe_backends())
        return 0
    if args.list_mics:
        _print_mics()
        return 0
    if args.list_characters:
        from pet.characters import catalog
        cat = catalog()
        print("角色预设：")
        for c in cat["characters"]:
            print(f"  {c['id']:<10} {c['name']}（{c['title']}）"
                  f" 形象={c['sprite']} 性格={c['persona']} 音色={c['voice']}")
        print("\n形象：" + "  ".join(f"{s['id']}{'' if s['ready'] else '(缺素材)'}"
                                   for s in cat["sprites"]))
        print("性格：" + "  ".join(p["id"] for p in cat["personas"]))
        print("音色：" + "  ".join(f"{v['id']}{'' if v['ready'] else '(缺文件)'}"
                                   for v in cat["voices"]))
        print("\n三轴可以自由组合：--sprite pixelcat --persona sharp --voice xiaoyi")
        return 0

    # 启动时选模型（4B / 122B）。--mock 和各个 --list-* 都不问。
    # 显式给了 --backend 就不再问（老写好的脚本里带 --backend 也没用）
    if not args.mock and args.backend == "auto":
        args.backend = _choose_backend(args)
    # llama 后端默认用本机的 GGUF 目录，别去 HF 现下 72GB
    if args.backend == "llama" and not args.gguf:
        _local = ROOT / "models" / "Haru-122B-GGUF"
        if _local.is_dir():
            args.gguf = str(_local)

    from ui_server import (emit, emit_speak, serve as serve_ui, set_mute_target,
                       set_pet_state, set_character_target,
                       set_current_character, emit_character,
                       set_shutdown_target, set_backend_ready,
                           set_strategy_target)
    from pet.characters import resolve as resolve_character

    # 三轴解析：预设 + 覆盖。形象给桌宠窗口，人设/音色给后端。
    spec = resolve_character(character=args.character or None,
                             sprite=args.sprite or None,
                             persona=args.persona or None,
                             voice=args.voice or None)
    args.persona = spec["persona"]
    if not args.reference and spec.get("voice_path"):
        args.reference = spec["voice_path"]
    print(f"[main] 角色 {spec['character']}：形象 {spec['sprite']} "
          f"| 性格 {spec['persona']} | 音色 {spec['voice']}", flush=True)
    print(f"[main] 音频引导 {args.guidance_scale}（越大越贴参考音音色，官方范围 1~2）",
          flush=True)
    from pet.player import AudioPlayer

    memory = MemoryStore(args.memory, recent_facts=not args.no_recent_facts)
    print(f"[main] 记忆文件：{memory.path}"
          f"（事实化短期记忆：{'开' if memory.recent_facts else '关'}）", flush=True)

    # ---- 记忆链：离线 ASR
    # 模型是语音对话模型（直接吃音频），它能听懂老大说什么；
    # 但记忆系统只记她的台词，老大说了什么从来没进过 memory.jsonl。
    # 这里用 faster-whisper 在 CPU 上把老大每一段话转成文字写进记忆，
    # 记忆才有「老大刚说了什么」，下一轮提示词才带得上。
    asr_worker = None
    if getattr(args, "asr", "off") and args.asr != "off":
        try:
            from pet.asr import build_worker
            # autostart=False：等模型装好再起 ASR 子进程。
            # 两个进程同时初始化 OpenMP/cuDNN 会跟 CUDA 驱动撞车，
            # 偶发 0xc000001d 把后端整个打没（真机事故 2026-12-17）。
            asr_worker = build_worker(args.asr, autostart=False)
            print(f"[main] 离线 ASR 已启用（{args.asr}，CPU）："
                  "老大说的话会被转写成文字写进记忆", flush=True)
        except Exception as exc:
            print(f"[main] 离线 ASR 起不来，记忆链这一环先空着：{exc}", flush=True)

    # 「退出并释放后端内存」用：桌宠窗口发 /shutdown -> 这个事件让主循环收工，
    # finally 把模型 / 音频 / 麦克风全放掉，进程退出，几十 GB 内存立刻还回来。
    _stop = threading.Event()
    set_shutdown_target(_stop.set)

    srv = serve_ui(args.port)
    print(f"[main] 桌宠页面 http://127.0.0.1:{args.port}/pet.html", flush=True)

    player = AudioPlayer(verbose=True)
    set_mute_target(player)

    # ---- agent 接入层（KuroCat 式 HTTP MCP）
    say_q: "queue.Queue[tuple[str, str]]" = queue.Queue()

    def on_agent_event(ev: AgentEvent) -> None:
        kind = {"working": "cpu_busy", "thinking": "cpu_busy",
                "done": "git_commit", "error": "gpu_hot"}.get(ev.status, "agent_say")
        # ??????????2026-12-20 ??????
        #
        # ?waiting??? agent ?????????????????????
        # ?????????????? idle_long????????????
        # ???? + 60 ????????????????????????
        # ????????????????????????????????
        if ev.status == "waiting":
            kind = "agent_say" if ev.text else "idle_long"
        act = {"happy": "naughty", "sleep": "idle_long", "pet": "back_online",
               "angry": "gpu_hot"}.get(ev.action, "")
        if ev.text:
            emit(ev.text, kind, state=str(ev.status or ""))
        elif ev.status:
            emit("", "", state=str(ev.status or ""))
        if ev.status == "done":
            say_q.put((ev.text or "任务完成啦！", "agent_say"))
        elif ev.status == "error":
            say_q.put((ev.text or "出错了…", "agent_say"))
        print(f"[agent] {ev.source} {ev.status or ev.action}: {ev.text}", flush=True)

    def on_agent_say(text: str, kind: str = "agent_say") -> None:
        say_q.put((text, kind))

    agent = None
    if not args.no_agent:
        agent = AgentBridge(
            port=args.agent_port,
            on_event=on_agent_event,
            on_say=on_agent_say,
            status_provider=lambda: {"pet_state": "idle", "gpu": None,
                                     "backend": args.backend, "persona": args.persona},
            remember=lambda t: memory.add_fact(t),
            mood_provider=lambda: "idle",
        )
        agent.start()

    # ---- 后端
    if args.mock:
        from pet.backend import MockBackend
        backend = MockBackend()
        print("[main] Mock 模式：不加载模型，只验证链路", flush=True)
    else:
        kwargs = {"reference_path": args.reference or None, "seed": args.seed}
        kwargs.update(eop_bias=args.eop_bias, temperature=args.temperature,
                      top_k=args.top_k, top_p=args.top_p,
                      guidance_scale=args.guidance_scale)
        if args.backend == "torch":
            kwargs.update(model_repo=_resolve_model(args), device=args.device)
        elif args.backend == "minicpm":
            kwargs.update(model_path=_resolve_minicpm(args), device=args.device)
        elif args.backend == "llama":
            kwargs.update(gguf=args.gguf, quant=args.llama_quant,
                          gpu_expert_layers=args.llama_gpu_layers)
        elif args.backend == "vllm":
            kwargs.update(url=args.vllm_url)
        backend = build_backend(args.backend, **kwargs)
        print(f"[main] 后端 {args.backend} 就绪中…", flush=True)

    cfg = DialogueConfig(
        persona=args.persona,
        voice_window=args.voice_window,
        turn_gap_frames=args.turn_gap_frames,
        max_turn_seconds=args.max_turn_seconds,
        soft_rebuild_turns=args.soft_rebuild_turns,
        barge_in=args.barge_in,
        barge_frames=args.barge_frames,
        target_queue=args.target_queue,
        echo_guard=args.echo_guard,
        echo_corr=args.echo_corr,
        echo_env=args.echo_env,
        vad_threshold=args.vad_threshold,
        speak_first=args.speak_first,
        user_name=args.user_name,
        seed=args.seed,
        history_mode=args.history_mode,
    )

    player.target_depth = max(1, int(args.target_queue))

    # ---- TTS 嗓子层（v3.8）：Haru 当大脑，TTS 当嗓子。
    #     默认不开（还是她自己的声音）；开了之后模型照常跑、照常听、
    #     照常被打断，只是声音由 TTS 念。
    tts_voice = None
    if args.tts_voice:
        try:
            from pet.tts import (TTSVoice, build_engine,
                                  preload_tts_imports)
            # 依赖必须在**主线程**导完：kokoro 依赖 transformers，
            # 主线程随后加载 Haru 模型也要用 transformers；
            # 两边同时导入（惰性模块）会撞成半初始化，报的是
            # 「cannot import name 'AlbertModel'」（真机踩过）。
            preload_tts_imports()
            _engine = build_engine(args.tts_voice, speed=args.tts_speed)
            # 引擎也在主线程加载：跟主线程后面的 CUDA 初始化错开，
            # 免得两个线程同时碰 torch。
            _engine.load()
            tts_voice = TTSVoice(
                _engine, player,
                high_water=max(1, int(args.target_queue)),
                on_diag=lambda m: print(f"[tts] {m}", flush=True))
            tts_voice.start()
            print(f"[main] 换嗓子：{args.tts_voice}（Haru 继续当大脑）",
                  flush=True)
        except Exception as exc:
            print(f"[main] ⚠ 换嗓子失败（仍用秋裤自己的声音）：{exc}",
                  flush=True)
            tts_voice = None

    if args.backend == "minicpm" and tts_voice is None:
        print("[main] ⚠ minicpm 文本大脑没有自己的嗓子：加 --tts-voice cosyvoice:qiuku 才会出声",
              flush=True)

    dialogue = Dialogue(
        backend, memory, player=player, config=cfg,
        asr=asr_worker, tts=tts_voice,
        voice_id=spec.get("voice", ""), voice_path=args.reference or "",
        on_text=lambda t, k: emit(t, k),
        on_sentence=lambda s, k: emit(s, k),
        on_speak=lambda what, level=0.0, phoneme="": emit_speak(
            what, phoneme, level=level),
        on_state=set_pet_state,
        on_diag=lambda msg: print(f"[turn] {msg}", flush=True),
    )
    if tts_voice is not None:
        # 嘴形跟着 TTS 真正在响的帧走（模型帧在 TTS 模式下不外放）
        tts_voice._on_frame = dialogue._on_tts_frame

    # ---- 运行时换角色（选择器页面 POST /character）
    def apply_character(req: dict) -> dict:
        """人设/音色都是**会话级**设定，改了要重建会话才生效。

        这里只**排队**（HTTP 线程），真正的重建由主线程在下一轮循环里做。
        v3.3 踩过的坑：HTTP 线程直接重建会话，会和主循环的 step() 抢同一个
        session，主循环撞上「call start() first」，整个后端直接崩掉。
        """
        persona = str(req.get("persona") or "")
        vp = req.get("voice_path")
        applied = dialogue.set_character(persona=persona or None,
                                       voice_path=vp,
                                       voice_id=req.get("voice"))
        if applied:
            print(f"[main] 收到换角色请求 {applied}，下一轮重建会话", flush=True)
        return applied

    set_character_target(apply_character)
    set_current_character(spec)

    # ---- 人设长期记忆（老大在菜单里维护的那份）
    # ui_server 不认识 MemoryStore，靠回调解耦；
    # ui_server.py 里那两个注册函数是并行加的，这里做了降级，
    # 万一还没到位也不至于把后端带崩。
    try:
        from ui_server import (set_persona_memory_target,
                               set_persona_memory_apply_target)
    except ImportError:
        set_persona_memory_target = None
        set_persona_memory_apply_target = None

    def _persona_items() -> list:
        try:
            return list(memory.persona_items())
        except Exception:
            return []

    def _push_persona_event(items) -> None:
        """把长期记忆推给 3D 页面（/events 的 kind="persona"）。

        桌宠那边靠它把「她的性格基调」当所有表情的底色。
        """
        text = "；".join(str(x).strip() for x in (items or []) if str(x).strip())
        if not text:
            return
        try:
            emit(text, "persona")
        except Exception:
            pass

    def _persona_save(items) -> list:
        try:
            # set_persona_items 返回的是「写了几条」，不是条目本身
            memory.set_persona_items(items)
        except Exception as exc:
            print(f"[main] 长期记忆落盘失败：{exc}", flush=True)
            return _persona_items()
        saved = _persona_items()
        try:
            dialogue.set_persona_memory(True)   # 下一轮重建会话
        except Exception:
            pass
        _push_persona_event(saved)
        print(f"[main] 长期记忆已更新（{len(saved)} 条），下一轮重建会话",
              flush=True)
        return saved

    def _persona_apply() -> bool:
        try:
            dialogue.set_persona_memory(True)
            return True
        except Exception:
            return False

    if set_persona_memory_target is not None:
        try:
            set_persona_memory_target(_persona_items, _persona_save)
            if set_persona_memory_apply_target is not None:
                set_persona_memory_apply_target(_persona_apply)
            _push_persona_event(_persona_items())
        except Exception as exc:
            print(f"[main] 长期记忆接口没接上：{exc}", flush=True)

    # ---- 事件源（路线 A）：GPU 发烫 / git 提交 / 空闲 → 让秋裤伙一句
    from pet.brain import Brain
    from pet.events import EventBus
    bus = EventBus(ROOT, mock=args.mock, idle_seconds=args.idle_seconds)

    def _spawn_decide(brain, ev, out_q):
        """后台算台词：本地模型推理 1~3 秒，不能挡住主循环读麦克风。

        算完把台词塞进 out_q，主循环下一轮会取出来让秋裤伙说。
        同一时刻只允许一个推理在跑（本地模型是独占的，排队更稳）。
        """
        import threading
        if getattr(_spawn_decide, "_busy", False):
            return
        _spawn_decide._busy = True

        def _worker():
            try:
                text = brain.decide(ev).text
                if text:
                    out_q.put((text, ev.kind))
            except Exception as exc:
                print("[main] 算台词出错：%s" % exc, flush=True)
            finally:
                _spawn_decide._busy = False

        threading.Thread(target=_worker, daemon=True, name="brain-decide").start()

    # ---- 台词来源：rule（模板池）/ local（本地 MiniCPM5-1B）/ mcp（外部 agent）
    brain = None
    local_client = None
    if args.brain in ("local", "mcp"):
        if args.brain == "local":
            # 本地模型：spawn 一个子进程跑 pet.local_brain_server，
            # 全程本地推理、不出网、不占 122B 的显存（模型在子进程里）。
            cmd = [sys.executable, "-m", "pet.local_brain_server",
                   "--model", args.local_brain_model,
                   "--device", args.local_brain_device]
            print("[brain] 本地模型：%s（device=%s）" % (
                args.local_brain_model, args.local_brain_device), flush=True)
            client = MCPClient(cmd, cwd=str(ROOT), timeout=120.0)
            local_client = client
            brain = Brain(mode="mcp", memory=memory, mcp=client,
                          mcp_tool="think", mcp_direct=True)

        else:
            raw_cmd = (args.mcp_agent_command or "").strip()
            if not raw_cmd:
                print("[brain] --brain mcp 需要 --mcp-agent-command", flush=True)
                return 2
            cmd = raw_cmd.split()
            print("[brain] 外部 agent：%s" % " ".join(cmd), flush=True)
            client = MCPClient(cmd, cwd=str(ROOT), timeout=60.0)
            brain = Brain(mode="mcp", memory=memory, mcp=client,
                          mcp_tool="get_system_status", mcp_direct=False)
    if brain is None:
        brain = Brain(mode="rule", memory=memory)

    # ---- 军师：小模型当话题参谋（抓手只进提示词，不进嘴）
    # 事件台词还是用手写模板池：1B 小模型出的台词实测不行
    #（出现过「大哥，我马上会！」这种），军师只管「老大最近在聊什么」。
    if args.strategist == "local":
        if local_client is None:
            cmd = [sys.executable, "-m", "pet.local_brain_server",
                   "--model", args.local_brain_model,
                   "--device", args.local_brain_device]
            print(f"[brain] 军师：本地模型 {args.local_brain_model}"
                  f"（device={args.local_brain_device}）", flush=True)
            local_client = MCPClient(cmd, cwd=str(ROOT), timeout=120.0)
        strategist = Strategist(
            client=local_client, memory=memory,
            user_name=args.user_name,
            rebuild_interval=args.strategy_rebuild_interval,
            on_error=lambda e: print("[军师] 算不出来：%s" % e, flush=True),
            on_line=lambda s: print("[军师] %s" % s, flush=True))
        dialogue.strategist = strategist
        try:
            set_strategy_target(lambda: strategist.stats())
        except Exception:
            pass
        print("[brain] 军师已挂上：小模型在后台给话题抓手"
              "（重建会话限流 %.0f 秒）" % args.strategy_rebuild_interval,
              flush=True)

    if args.mock:
        from pet.backend import MockBackend
        print("[main] Mock：事件 → 台词 → 气泡", flush=True)
        for ev in bus.mock_events():
            text = brain.decide(ev).text
            print(f"[桌宠] {ev.kind}: {text}", flush=True)
            emit(text, ev.kind)
            time.sleep(1.2)
        return 0

    # ---- 先加载模型（主线程；这时候进程里还没有任何音频原生线程）
    # 这一步会 import torch 并初始化 CUDA。真机事故（2026-12-20）：之前模型是
    # 在**麦克风和输出都开着**的时候加载的 —— torch 加载 CUDA DLL 的那一刻，
    # PortAudio 的原生回调线程正在跑（而且那次麦克风的第一个候选还超时了，
    # 留下一个半开着的原生线程），撞出 0xC0000005 访问冲突（C 层崩、不留
    # traceback），后端连续两次都起不来。现在把模型加载挪到开音频设备之前：
    # 这一步跑的时候，进程里只有主线程。
    print("[main] 加载模型，跑开场预热…", flush=True)
    dialogue.start()

    # ---- 麦克风 + 输出（顺序很重要，见 pet/audio_recovery.py）
    from pet.mic import MicInput
    from pet.audio_recovery import AudioRecovery
    dev = _pick_mic(args)

    def _make_mic():
        return MicInput(threshold=args.vad_threshold, device=dev, verbose=True,
                        gain=args.mic_gain, agc=not args.no_agc)

    # 先输出、后麦克风：本机上 WDM-KS 麦克风会独占并封掉所有输出端点，
    # 先开麦克风的话播放器就再也开不了（有字没声）。详见 pet/audio_recovery.py。
    audio = AudioRecovery(player, _make_mic)
    mic = audio.start()

    import numpy as np
    silence = np.zeros(3200, dtype=np.float32)
    # 模型（torch/CUDA/cuDNN）装好了，现在再起 ASR 子进程（ctranslate2
    # 那套 OpenMP + cuDNN）。两边不同时初始化，就避开了 0xc000001d。
    if asr_worker is not None:
        try:
            if asr_worker.start():
                print("[main] 离线 ASR 子进程已就绪（模型装好后起，避开 CUDA 初始化撞车）", flush=True)
        except Exception as exc:
            print(f"[main] ASR 子进程起不来：{exc}", flush=True)

    set_backend_ready(True)   # 模型上 GPU 了，/status 的 ready 从这里起才为真
    # 输出开不了就后台退避重试：Windows 音频服务恢复后自动接管。
    audio.start_retry()

    # 模型现在是在开麦之前加载的，这里理论上没有积压；
    # 留着这一手，万一以后有人改了顺序，也不至于「按旧声音回答」。
    dropped = mic.flush() if mic is not None else 0
    if dropped:
        print(f"[main] 清掉加载期间积压的 {dropped} 帧麦克风音频（麦克风延迟归零）",
              flush=True)
    player.underruns = 0
    print("[main] 自由对话已就绪。对着麦克风说话，Ctrl+C 退出。", flush=True)
    print(f"[main] 角色选择页 http://127.0.0.1:{args.port}/character.html", flush=True)
    emit_character(spec)      # 告诉桌宠窗口用哪个形象
    print(f"[main] 人设 {args.persona} | 插话打断 {'开' if args.barge_in else '关'}"
          f" | 允许开口窗口 {args.voice_window}s", flush=True)

    last_event_poll = 0.0
    mic_frames = 0
    mic_silent = 0
    try:
        while not _stop.is_set():
            # 外部让秋裤伙说的话（MCP agent / /say）
            while True:
                try:
                    text, kind = say_q.get_nowait()
                except queue.Empty:
                    break
                try:
                    dialogue.say(text, kind)
                except Exception as exc:
                    print(f"[main] 秋裤说这句时出错：{exc}", flush=True)

            # 事件源（低频）
            now = time.time()
            if now - last_event_poll > 5.0:
                last_event_poll = now
                try:
                    for ev in bus.poll():
                        # 本地模型推理要 1~3 秒，同步调会卡住主循环，
                        # 期间麦克风一帧不读 -> 用户说的话直接丢掉。
                        # 所以丢到后台线程去算，算完再塞回 say_q。
                        if args.brain in ("local", "mcp"):
                            _spawn_decide(brain, ev, say_q)
                        else:
                            say_q.put((brain.decide(ev).text, ev.kind))
                except Exception:
                    pass

            # 换角色的重建放这里（主线程），别在 HTTP 线程里动会话
            if dialogue.has_pending():
                dialogue.apply_pending()

            # 她说话的时候**不等麦克风**。
            # 老实现每轮都阻塞等一帧麦克风（133.3ms），于是主循环一圈
            # 就等于 133.3ms —— 和播放器的消耗速率一模一样，抖动缓冲
            # （目标 6 帧）永远建不起来（实测深度只有 1~3），队列一空就是
            # 整帧 133ms 的数字静音插在话中间：老大报的「断断续续」。
            # 现在麦克风有数据就喂、没有就照样产帧，产帧就能跑在实时前面。
            # 空闲时仍然阻塞等：老大说话一帧都不能丢。
            speaking = bool(getattr(dialogue, "speaking", False))
            if mic is not None:
                item = mic.read(timeout=0.0 if speaking else 0.5)
            else:
                item = None
                time.sleep(0.2)
            if item is None:
                feed, voiced, rms, t_cap = silence, False, 0.0, None
            else:
                feed, voiced, rms = item[0], item[1], item[2]
                t_cap = item[3] if len(item) > 3 else None
            try:
                if speaking and item is None:
                    # 这一轮没有新的麦克风数据：不喂麦克风（插话计数和
                    # 记忆链都靠麦克风帧，别搅乱），但模型照样往前走一帧。
                    dialogue.step_model(None)
                else:
                    dialogue.feed(feed, voiced, rms, t_cap)
            except Exception as exc:
                # 单帧出错**不许**把整个后端带崩。真机事故：会话超 32k
                # 上下文时 haru_llama 抛 RuntimeError，直接冒到顶层 ->
                # 后端凌晨 4 点就没了，桌宠还站着但没脑子也没声音。
                print(f"[main] ⚠ 这一帧出错（{exc}），重建会话继续", flush=True)
                try:
                    dialogue.soft_rebuild(speak_first=False)
                except Exception as exc2:
                    print(f"[main] ⚠ 重建会话也失败：{exc2}", flush=True)
                    time.sleep(1.0)
                continue
            # 主循环被卡住过（模型加载、软重建要重建整个会话）时，麦克风队列
            # 会积压旧帧：她会「按两秒前的旧声音回答」，而且麦克风延迟要
            # 十几分钟才排空。延迟一大就把积压丢掉（正在说的那帧已经进模型了）。
            if mic is not None and dialogue.mic_lag > 800.0:
                n = mic.flush()
                if n:
                    print(f"[main] 清掉积压的 {n} 帧麦克风音频"
                          f"（延迟 {dialogue.mic_lag:.0f}ms → 0）", flush=True)

            # 实时电平表：一秒一行，调试麦克风最直观
            mic_frames += 1
            if mic is not None and mic_frames % 8 == 0:
                info = mic.level_info()
                print(f"[mic] rms={info['rms']:.5f} 底噪={info['floor']:.5f} "
                      f"信噪={info['snr']:.1f}x 增益x{info['gain']:.0f} | "
                      f"有声 {info['voiced']}/{info['frames']} 帧 "
                      f"| 阈值 {info['threshold']}", flush=True)
                st = dialogue.stats()
                dp = player.depth_stats()
                ps = player.pushed_samples
                ys = player.played_samples
                drift = (ps - ys) / 24000.0
                # 「用户耳朵听到的」断续情况：真正播进声卡的波形里，
                # 话说到中间被塞了几段短静音（cuts）和欠载（underruns）。
                try:
                    gs = player.output_gap_stats(12.0)
                except Exception:
                    gs = {"cuts": 0, "cut_s": 0.0, "voiced_s": 0.0}
                ts_info = ""
                if tts_voice is not None:
                    _ts = tts_voice.stats()
                    ts_info = (f" | TTS 句{_ts['sentences']} 帧{_ts['frames']} "
                               f"待合{_ts['pending']} "
                               f"首包{_ts['first_packet_ms']:.0f}ms "
                               f"合成均{_ts['synth_avg']:.0f}ms")
                print(f"[run] 循环 {st['loop_ms']:.0f}ms 推理 {st['infer_ms']:.0f}ms "
                      f"节拍等 {st['pace_wait']:.0f}ms 麦滞后 {st['mic_lag']:.0f}ms | "
                      f"队列 {st['queue']} (均 {dp['avg']:.1f} 深 {dp['min']}~{dp['max']}) | "
                      f"空转 {dp['underruns']}次/{dp.get('underrun_events', 0)}断 "
                      f"丢帧 {dp['drops']} "
                      f"填洞 {dp.get('holes_fixed', 0)}处/{dp.get('hole_frames_filled', 0)}帧 "
                      f"长空洞 {dp.get('long_holes', 0)}处/{dp.get('long_hole_frames', 0)}帧 | "
                      f"| 断续 {gs["cuts"]}段/{gs["cut_s"]:.1f}s "
                      f"声{gs["voiced_s"]:.1f}s | "
                      f"推播差 {drift:+.1f}s | 播出声 {player.played_peak:.3f} "
                      f"| 打断 {st['interrupts']} | 无声轮 {st['silent_turns']} "
                      f"| 跑飞 {st['degenerate_turns']} 照抄 {st['parrot_turns']} "
                      f"碎块 {st.get('collapse_hits', 0)} "
                      f"哑轮 {st.get('long_hole_turns', 0)} "
                      f"| 啸叫 {st['howl_triggers']} | 重建 {st['recovery_rebuilds']} "
                      f"| 记忆 {dialogue.asr_texts}条(丢回声{dialogue.asr_echo_drops}) 事实卡{len(memory.facts())} "
                      f"| 静音 {'开' if getattr(player, 'muted', False) else '关'} "
                      f"| 本轮出声 {st['turn_audible']}{ts_info} | {st['phase']}",
                      flush=True)
                if info["frames"] >= 40 and info["voiced"] == 0:
                    print("[mic] ⚠ 一直没判出说话。加大 --mic-gain（比如 8），"
                          "或检查 Windows「设置 → 隐私 → 麦克风」是否允许桌面应用访问。",
                          flush=True)
                # 麦克风长时间没信号（被静音/关掉/插错口）——表现就是
                # 「她怎么不说话」，最容易被误判成模型坏了。这里明确喊一声。
                mic_silent = mic_silent + 1 if info["rms"] < 0.002 else 0
                if mic_silent == 20:
                    print("[mic] ⚠ 连续 20 秒没收到任何声音，她听不见你。"
                          "检查 Windows「声音 → 输入」里麦克风是不是被静音/静音了，"
                          "或者输入设备选错了（后端会用系统默认的输入设备；"
                          "设备是死的会自动换一个，但换之前这段她听不见）。", flush=True)
                elif mic_silent == 300:
                    print("[mic] ⚠ 麦克风还是没信号（5 分钟了）。", flush=True)
    except KeyboardInterrupt:
        print("\n[main] 退出", flush=True)
    finally:
        try:
            audio.stop()
        except Exception:
            pass
        try:
            dialogue.stop()
        except Exception:
            pass
        if mic is not None:
            mic.stop()
        player.stop()
        if agent is not None:
            agent.stop()
        try:
            srv.shutdown()
            srv.server_close()
        except Exception:
            pass
        print(f"[main] 播放空转 {player.underruns} 次 / 丢帧 {player.drops} 次"
              "（都应为 0 附近，否则声音会断续）", flush=True)
    if _stop.is_set():
        print("[main] 收到 /shutdown：后端已收工，模型占用的内存/显存已释放。", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())