r"""探针：逐帧打印 Haru 的 token / 文本 / 音频电平，用事实定位「话说一半被掐断」。

用户实测症状：说话说到某个逗号前的字，突然掐断、后半句没了。
候选原因有三类，逐帧打数据来排除，而不是猜：

  A 模型自己停了        -> 连续很长的 PAD/EOP 静音段（>=30 帧 = 4s）
  B 我们把话腰斩了      -> 放行窗口过期 / 回声自打断 / 门控压成静音
  C 播放队列丢帧        -> player.drops > 0

用法：
    .venv-clean\Scripts\python.exe scripts\probe_tokens.py --seconds 40
    .venv-clean\Scripts\python.exe scripts\probe_tokens.py --seconds 40 --user-voice assets\voice.wav

输出：logs\probe_tokens.csv（每帧一行）+ 控制台统计
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402


def build_card(persona: str = "tuan") -> str:
    from pet.card import build_system_prompt
    return build_system_prompt(
        "user_talk", "老大就在旁边，随便聊点什么",
        persona=persona, facts="", history="", other_name="老大")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "models" / "Haru-4B"))
    ap.add_argument("--seconds", type=float, default=40.0)
    ap.add_argument("--reference", default=str(ROOT / "assets" / "voice.wav"))
    ap.add_argument("--user-voice", default="",
                    help="把这段 wav 当成用户说话喂进去（模拟用户在讲）")
    ap.add_argument("--user-delay", type=float, default=0.0,
                    help="先安静几秒再让用户开口（秒）")
    ap.add_argument("--user-seconds", type=float, default=0.0,
                    help="用户连着说几秒后闭嘴（0=一直循环说）")
    ap.add_argument("--persona", default="tuan")
    ap.add_argument("--csv", default=str(ROOT / "logs" / "probe_tokens.csv"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from haru import HaruModel, DuplexConfig, DuplexSession
    from haru.audio import load_audio, prepare_reference

    print("[probe] 加载模型...", flush=True)
    t0 = time.time()
    model = HaruModel.from_pretrained(args.model, device="cuda")
    print(f"[probe] 模型就绪 {time.time() - t0:.1f}s", flush=True)

    ref = None
    if args.reference and Path(args.reference).exists():
        ref = prepare_reference(load_audio(args.reference), sample_rate=24000)
        print(f"[probe] 参考音色 {args.reference}", flush=True)

    cfg = DuplexConfig(speak_first=True, eop_bias=0.0, seed=args.seed)
    sess = DuplexSession(model, system_prompt=build_card(args.persona),
                         reference=ref, config=cfg)
    sess.start()

    user_frames = None
    if args.user_voice and Path(args.user_voice).exists():
        audio = load_audio(args.user_voice, sample_rate=24000)
        n = len(audio) // 3200
        user_frames = [np.asarray(audio[i * 3200:(i + 1) * 3200], dtype=np.float32)
                       for i in range(n)]
        print(f"[probe] 用户语音 {args.user_voice}"
              f"（{len(user_frames)} 帧 = {len(user_frames) * 0.1333:.1f}s）", flush=True)

    pad_id = model.config.pad_token_id
    eop_id = model.config.eop_token_id

    rows = []
    t_start = time.time()
    uf = 0
    delay_frames = int(args.user_delay / 0.1333)
    speak_frames = int(args.user_seconds / 0.1333) if args.user_seconds else None
    while time.time() - t_start < args.seconds:
        if user_frames and uf >= delay_frames and (
                speak_frames is None or (uf - delay_frames) < speak_frames):
            u = user_frames[(uf - delay_frames) % len(user_frames)]
            uf += 1
        else:
            if user_frames and speak_frames is not None and uf >= delay_frames + speak_frames:
                uf += 1
            u = np.zeros(3200, dtype=np.float32)
        frame = sess.step(u)
        a = np.asarray(frame.audio, dtype=np.float32)
        tok = int(frame.token)
        rows.append({
            "i": frame.index,
            "t": round(time.time() - t_start, 3),
            "tok": tok,
            "kind": "pad" if tok == pad_id else ("eop" if tok == eop_id else "txt"),
            "text": frame.text.replace("\n", "\\n"),
            "arms": round(float(np.sqrt(np.mean(a * a))), 5),
            "apeak": round(float(np.max(np.abs(a))), 5),
        })
        if len(rows) % 30 == 0:
            print(f"  ... {len(rows)} 帧 / {time.time() - t_start:.1f}s", flush=True)

    out = Path(args.csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    kinds = [r["kind"] for r in rows]
    runs = []
    cur = 0
    for k in kinds:
        if k in ("pad", "eop"):
            cur += 1
        else:
            if cur:
                runs.append(cur)
            cur = 0
    if cur:
        runs.append(cur)

    print("")
    print("[probe] 统计")
    print(f"  总帧 {len(rows)}  文本帧 {kinds.count('txt')}  "
          f"pad {kinds.count('pad')}  eop {kinds.count('eop')}")
    if runs:
        rs = sorted(runs)
        p90 = rs[min(len(rs) - 1, int(len(rs) * 0.9))]
        print(f"  静音段 {len(runs)} 段：最长 {max(runs)} 帧({max(runs) * 0.1333:.2f}s)  "
              f"中位 {rs[len(rs) // 2]} 帧  p90 {p90} 帧")
        longs = [r for r in runs if r >= 30]
        print(f"  >=30 帧(4s) 的静音段 {len(longs)} 段 -> "
              f"{'会触发 _end_turn（当前就是这里腰斩）' if longs else '不会触发 _end_turn'}")
    print(f"  CSV: {out}")
    print(f"  全文: {''.join(r['text'] for r in rows)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
