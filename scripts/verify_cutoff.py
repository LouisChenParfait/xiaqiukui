r"""端到端验证「话说到一半被掐断」这个症状修好了没有。

怎么验才算数
------------
把真模型（Haru-4B）接进真对话主管（Dialogue），放一段「用户说话」的参考音，
然后逐帧记录：

    1) 模型这一帧到底有没有在出声（音频 RMS > 0.002，实测双峰分界）
    2) 对话主管把它推给播放器的是**真声音**还是**数字静音**

「模型在说话但推出去的是静音」= 用户听到的「突然掐断」。改完这个数必须是 0。

同时打印旧判据（只看 token）会静音掉多少帧，作为对照。

跑法：
    .venv-clean\Scripts\python.exe scripts\verify_cutoff.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from pet.backend import TorchBackend  # noqa: E402
from pet.dialogue import Dialogue, DialogueConfig  # noqa: E402
from pet.memory import MemoryStore  # noqa: E402

SPEECH_RMS = 0.002          # 实测：静音 < 1e-4，语音 >= 1e-2
FRAME = 3200


class RecorderPlayer:
    """假装是播放器，把对话主管推过来的每一帧记下来。"""

    muted = False

    def __init__(self):
        self.frames = []          # (推过来的 rms, 是否被压成静音)

    def push(self, pcm):
        if pcm is None:
            return
        rms = float(np.sqrt(np.mean(np.asarray(pcm, dtype=np.float32) ** 2)))
        self.frames.append((rms, rms < 1e-6))

    def clear(self):
        self.frames.append((0.0, True))

    def qsize(self):
        return 0


def main() -> int:
    model_dir = ROOT / "models" / "Haru-4B"
    ref = ROOT / "assets" / "voice.wav"
    if not model_dir.exists():
        print("没有 models/Haru-4B，跳过")
        return 0

    print("加载模型…", flush=True)
    backend = TorchBackend(model_repo=str(model_dir), device="cuda",
                           reference_path=str(ref) if ref.exists() else None,
                           seed=42)

    import tempfile
    memory = MemoryStore(Path(tempfile.gettempdir()) / "haru_verify_memory.jsonl")
    player = RecorderPlayer()
    sentences = []
    d = Dialogue(backend, memory, player=player,
                 config=DialogueConfig(persona="tuan",
                                       voice_window=45.0, turn_gap_frames=75,
                                       barge_in=False),
                 on_sentence=lambda s, k: sentences.append(s),
                 on_diag=lambda m: print(f"  [turn] {m}", flush=True))
    # 必须先包住 backend.start/step 再 d.start()，否则第一帧对不齐、后面全体错位一帧
    model_energy = []
    real_step = backend.step
    real_start = backend.start

    def wrap_start():
        f = real_start()
        model_energy.append(float(np.sqrt(np.mean(np.asarray(f.audio, dtype=np.float32) ** 2))))
        return f

    def wrap_step(u):
        f = real_step(u)
        model_energy.append(float(np.sqrt(np.mean(np.asarray(f.audio, dtype=np.float32) ** 2))))
        return f

    backend.start = wrap_start
    backend.step = wrap_step

    d.start()
    print("预热完成，开始对话", flush=True)

    # 用户参考音当麦克风输入：先说 3 秒，然后闭嘴
    from haru.audio import load_audio
    audio = load_audio(str(ref), sample_rate=24000)
    n = len(audio) // FRAME
    user = [np.asarray(audio[i * FRAME:(i + 1) * FRAME], dtype=np.float32)
            for i in range(n)]
    silence = np.zeros(FRAME, dtype=np.float32)

    t0 = time.time()
    total = 0
    frames = int(__import__("os").environ.get("VERIFY_FRAMES", "150"))
    for i in range(frames):                  # 默认 150 帧 ≈ 20 秒
        if i < 23:                            # 前 3 秒：用户在说话
            pcm = user[i % len(user)]
            voiced = True
            rms = 0.05
        else:
            pcm = silence
            voiced = False
            rms = 0.0
        d.feed(pcm, voiced, rms)
        total = i + 1
        if total % 50 == 0:
            print(f"  ...{total} 帧", flush=True)
    print(f"跑了 {total} 帧，耗时 {time.time() - t0:.1f}s", flush=True)

    # ---- 统计
    n = min(len(model_energy), len(player.frames))
    cut = 0
    played = 0
    details = []
    for i in range(n):
        if model_energy[i] > SPEECH_RMS:
            played += 1
            if player.frames[i][1]:            # 推出去的是静音 = 被掐断
                cut += 1
                details.append((i, round(model_energy[i], 5),
                                d.last_allowed, d.speaking, d._turn_allowed,
                                d._silence_run))
    print("  被掐断的帧 (序号, 模型能量, 放行, 在说话, 权限, 静音游程):")
    for row in details[:40]:
        print("    ", row)
    print("")
    print("== 结果 ==")
    print(f"  模型真正在出声的帧：{played}")
    print(f"  其中被压成静音（= 用户听到的掐断）：{cut}")
    print(f"  拼出的完整句：{sentences}")
    print("")
    if cut == 0:
        print("  [OK] 没有一句话被腰斩")
        return 0
    print(f"  [FAIL] 还有 {cut} 帧真语音被压成静音")
    return 1


if __name__ == "__main__":
    sys.exit(main())
