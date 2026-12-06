r"""真机逐帧说话测试：加载模型 → 说一段话 → 边播边驱动嘴型 + 气泡。

用法（先开页面 http://127.0.0.1:8999/pet-boy.html）：
    .venv-clean\Scripts\python.exe scripts\talk_test.py --kind gpu_hot
    .venv-clean\Scripts\python.exe scripts\talk_test.py --kind back_online --loops 3

验证三件事：
  1. 模型真的出声（audio 帧推给 AudioPlayer）
  2. 逐帧文字累积到气泡（emit）
  3. 嘴型随说话开合（emit_speak start/frame/end → 前端 talk 动画）
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
import warnings
from pathlib import Path

# transformers 5.x 的 fallback 提示与 past_key_values 弃用警告只是噪音，
# 不影响正确性；屏蔽后日志才看得清（尤其那个吓人的 output_capturing Traceback）
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")  # 必须在 transformers 导入前设
logging.getLogger("transformers").setLevel(logging.ERROR)

for _v in ("NO_PROXY", "no_proxy"):
    _o = os.environ.get(_v, "")
    os.environ[_v] = f"{_o},127.0.0.1,localhost,::1,0.0.0.0" if _o else "127.0.0.1,localhost,::1,0.0.0.0"
os.environ["HF_HUB_OFFLINE"] = "1"

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main() -> int:
    ap = argparse.ArgumentParser(description="真机逐帧说话测试")
    ap.add_argument("--kind", default="gpu_hot", help="情境类型，决定角色卡和表情")
    ap.add_argument("--text", default="", help="塞进角色卡的模糊情境文字")
    ap.add_argument("--loops", type=int, default=1, help="说几轮")
    ap.add_argument("--max-seconds", type=float, default=12.0)
    ap.add_argument("--no-audio", action="store_true", help="不出声，只验证状态推送")
    args = ap.parse_args()

    from ui_server import emit, emit_speak, serve

    srv = serve(8999)
    print("[talk_test] 页面 http://127.0.0.1:8999/pet-boy.html", flush=True)

    from pet.player import AudioPlayer, SpeechGate
    player = AudioPlayer(verbose=True)
    # 注意：播放器要在模型加载之后才启动，否则加载+预热的几秒会一直在空转填静音

    print("[talk_test] 加载模型…", flush=True)
    import numpy as np
    from haru import DuplexConfig, DuplexSession, HaruModel
    t0 = time.time()
    model = HaruModel.from_pretrained(str(ROOT / "models" / "Haru-4B"), device="cuda")
    print(f"[talk_test] 模型加载 {time.time()-t0:.1f}s", flush=True)
    if not args.no_audio:
        player.start()

    from pet.card import build_system_prompt
    from pet.brain import Brain
    from pet.events import Event

    brain = Brain(seed=7)

    for loop in range(args.loops):
        utterance = brain.decide(Event(args.kind, args.text or "测试"))
        prompt = build_system_prompt(args.kind, utterance.text, variant=loop)
        cfg = DuplexConfig(speak_first=True, eop_bias=0.5, max_frames=256)
        session = DuplexSession(model, system_prompt=prompt, config=cfg)
        # Haru 非语音帧也会解码出噪声，播出来像收音机串台；统一门控掉
        gate = SpeechGate((session.pad_id, session.eop_id))

        print(f"[talk_test] 第 {loop+1} 轮：{utterance.text}", flush=True)
        emit(utterance.text, args.kind)
        emit_speak("start", kind=args.kind)
        player.underruns = 0  # 只统计本轮真实说话期间的空转

        frame = session.start()
        spoken = ""
        t_start = time.time()
        n_frames = 0
        deadline = t_start + args.max_seconds

        # 节奏关键：一帧音频 = 3200/24000 = 133ms。
        # 旧写法固定 sleep(0.133) 再加推理 75~110ms → 每帧 205~240ms，
        # 产出慢于设备消费 → 播放队列经常空 → callback 填静音 → 断续。
        # 新写法：先全速攒 3 帧缓冲，之后按 133ms 节拍推，队列稳定不空不溢。
        FRAME_SEC = 3200 / 24000
        MIN_BUFFER = 6  # 约 0.8s 缓冲，抗住推理抖动
        last_push = 0.0
        step_times: list[float] = []
        q_depths: list[int] = []
        while not frame.done and time.time() < deadline:
            if frame.audio is not None and not args.no_audio:
                player.push(gate.pcm(frame))
                q_depths.append(player.qsize())
                now = time.time()
                if last_push == 0.0:
                    last_push = now  # 首帧做时间基准
                if player.qsize() >= MIN_BUFFER:
                    # 缓冲够了，按设备节拍走：不足 133ms 就补齐，避免快推堆积
                    wait = FRAME_SEC - (now - last_push)
                    if wait > 0:
                        time.sleep(wait)
                last_push = time.time()
            if frame.text:
                spoken += frame.text
                # 逐字推嘴型：前端每收到一帧就张一下嘴
                emit_speak("frame", frame.text, kind=args.kind)
                emit(spoken, args.kind)
            n_frames += 1
            _t = time.time()
            frame = session.step(np.zeros(3200, dtype=np.float32))
            step_times.append((time.time() - _t) * 1000)

        emit_speak("end", kind=args.kind)
        _avg_step = sum(step_times) / max(len(step_times), 1)
        _avg_q = sum(q_depths) / max(len(q_depths), 1)
        print(f"[talk_test] 说完：{n_frames} 帧 / {time.time()-t_start:.1f}s / 文字「{spoken}」", flush=True)
        print(f"[talk_test] 诊断：推理均值 {_avg_step:.0f}ms/帧（目标 ≤133），"
              f"推入时队列均值 {_avg_q:.1f} 帧", flush=True)
        time.sleep(0.8)

    player.stop()
    srv.shutdown()
    print(f"[talk_test] 完成（播放空转 {player.underruns} 次，越少越连贯）", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
