# -*- coding: utf-8 -*-
"""CosyVoice2 流式合成 sidecar：跑在 CosyVoice 自己的 wzf310 环境里。

为什么单开一个进程
------------------
CosyVoice 的依赖（torch 2.8+cu128、onnxruntime、wetext、Matcha-TTS…）
装在它自己的 wzf310（Python 3.10）环境里；Haru 主进程跑在 .venv-clean
（Python 3.12）。两边依赖放进一个解释器会打架，所以让 CosyVoice
在自己的解释器里待着，主进程用 stdin/stdout 的 JSON 行跟它说话。

协议（一行一条 JSON，UTF-8；stdout 只走协议，日志一律走 stderr）
----------------------------------------------------------------
主进程 -> sidecar:
  {"cmd": "speak", "id": 7, "text": "……", "prompt_wav": "…wav", "prompt_text": "……"}
  {"cmd": "cancel", "id": 7}
  {"cmd": "shutdown"}
sidecar -> 主进程:
  {"type": "ready", "sr": 24000}
  {"type": "chunk", "id": 7, "pcm": "<base64 int16 LE mono 24k>"}
  {"type": "end", "id": 7}
  {"type": "error", "id": 7, "message": "……"}
"""

import argparse
import base64
import json
import logging
import os
import queue
import sys
import threading
import time


def _bootstrap(root):
    """按 CosyVoice 启动脚本的方式把它的依赖路径挂上。"""
    for p in [root,
              os.path.join(root, "wzf310", "Lib", "site-packages", "torch", "lib"),
              os.path.join(root, "wzf310", "Lib", "site-packages", "onnxruntime", "capi"),
              os.path.join(root, "ffmpeg", "bin")]:
        os.environ["PATH"] = p + os.pathsep + os.environ.get("PATH", "")
    os.environ.setdefault("HF_HOME", os.path.join(root, "hf_download"))
    os.environ.setdefault("TRANSFORMERS_CACHE", os.path.join(root, "tf_download"))
    os.environ.setdefault("MODELSCOPE_CACHE", os.path.join(root, "ms_download"))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    sys.path.insert(0, os.path.join(root, "third_party", "Matcha-TTS"))
    sys.path.insert(0, root)


def apply_speedups(steps=10, no_cfg=False):
    """[可选] 提速开关（默认全关 = 原版精度）。

    实测（空显卡整句 RTF，见 logs/_final_samples.log）：
      std10   1.00~1.17      首包 1.9~2.0s
      nocfg10 0.99~1.12      首包 1.3~1.8s
      nocfg5  0.79~0.88      首包 1.1s      <- 实时可用的那档

    steps : flow 去噪步数 10 -> 5（flow 5.0s -> 3.3s）。
    no_cfg: 去掉 CFG 的无条件分支（batch 2 -> 1），省得不多，首包快些。
    """
    import cosyvoice.flow.flow_matching as fm
    if int(steps) != 10:
        orig = fm.CausalConditionalCFM.forward
        n = int(steps)
        def fwd(self, mu, mask, n_timesteps, temperature=1.0, spks=None,
                cond=None, streaming=False):
            return orig(self, mu, mask, n, temperature, spks, cond, streaming)
        fm.CausalConditionalCFM.forward = fwd
    if no_cfg:
        def fast_solve(self, x, t_span, mu, mask, spks, cond, streaming=False):
            t = t_span[0].unsqueeze(0)
            dt = t_span[1] - t_span[0]
            for step in range(1, len(t_span)):
                dphi_dt = self.forward_estimator(x, mask, mu, t, spks, cond, streaming)
                x = x + dt * dphi_dt
                t = t + dt
                if step < len(t_span) - 1:
                    dt = t_span[step + 1] - t
            return x.float()
        fm.ConditionalCFM.solve_euler = fast_solve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--model", default="pretrained_models/CosyVoice2-0.5B")
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--no-cfg", action="store_true")
    args = ap.parse_args()

    # stdout 是协议通道：先把真 stdout 留住，其余 print/tqdm 全改去 stderr
    proto = sys.stdout
    sys.stdout = sys.stderr

    def emit(obj):
        proto.write(json.dumps(obj, ensure_ascii=False) + "\n")
        proto.flush()

    root = os.path.abspath(args.root)
    os.chdir(root)
    _bootstrap(root)

    logging.getLogger("cosyvoice").setLevel(logging.WARNING)
    import numpy as np
    from cosyvoice.cli.cosyvoice import CosyVoice2
    from cosyvoice.utils.file_utils import load_wav

    model_dir = args.model if os.path.isabs(args.model) else os.path.join(root, args.model)
    t0 = time.time()
    cosy = CosyVoice2(model_dir, fp16=True)
    sr = int(cosy.sample_rate)
    apply_speedups(args.steps, args.no_cfg)
    print("[sidecar] 提速 steps=%d no_cfg=%s" % (args.steps, args.no_cfg), file=sys.stderr, flush=True)
    print("[sidecar] 模型就绪 %.1fs sr=%d" % (time.time() - t0, sr), file=sys.stderr, flush=True)

    cmds = queue.Queue()
    cancel_lock = threading.Lock()
    cancelled = set()

    def reader():
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except Exception as exc:
                print("[sidecar] 坏命令：%s" % exc, file=sys.stderr, flush=True)
                continue
            if d.get("cmd") == "cancel":
                with cancel_lock:
                    cancelled.add(int(d.get("id", -1)))
            else:
                cmds.put(d)

    threading.Thread(target=reader, name="stdin-reader", daemon=True).start()
    emit({"type": "ready", "sr": sr})

    prompt_cache = {}
    while True:
        try:
            d = cmds.get(timeout=0.2)
        except queue.Empty:
            continue
        cmd = d.get("cmd")
        if cmd == "shutdown":
            break
        if cmd != "speak":
            continue
        sid = int(d.get("id", 0))
        try:
            pw = d.get("prompt_wav") or ""
            pt = d.get("prompt_text") or ""
            prompt = prompt_cache.get(pw)
            if prompt is None:
                prompt = load_wav(pw, 16000)
                prompt_cache[pw] = prompt
            muted = False
            for out in cosy.inference_zero_shot(d.get("text", ""), pt, prompt, stream=True):
                with cancel_lock:
                    if sid in cancelled:
                        muted = True
                if muted:
                    continue
                sp = out["tts_speech"].squeeze(0).cpu().numpy().astype(np.float32)
                pcm = np.clip(sp * 32767.0, -32768, 32767).astype(np.int16).tobytes()
                emit({"type": "chunk", "id": sid, "pcm": base64.b64encode(pcm).decode("ascii")})
            with cancel_lock:
                cancelled.discard(sid)
            emit({"type": "end", "id": sid})
        except Exception as exc:
            with cancel_lock:
                cancelled.discard(sid)
            emit({"type": "error", "id": sid, "message": "%s: %s" % (type(exc).__name__, exc)})
    try:
        proto.close()
    except Exception:
        pass


if __name__ == "__main__":
    main()
