"""音频栈自愈：Windows 音频服务抽风时的开设备策略。

真机事故（2026-12-07 凌晨，反复 6 次）
--------------------------------------------------------------------------
现象：后端日志里 `[AudioPlayer] 不可用：no output device`，
      但独立进程用同样的设备同样的参数，0.01s 就打开成功。

排查结论（逐条实测，scripts/probe_audio_*.py 的实验记录）：
1. Audiosrv 会反复崩溃（exit code 1067），SCM 按 60/120/180 秒退避重启。
   崩溃期设备列表会缩水（85 -> 33），非 WDM-KS 端点整个消失。
2. USB 麦克风只有 **WDM-KS** 能打开（PortAudio 对 WDM-KS 输入支持好），
   MME / DirectSound / WASAPI 的输入端点一律开不了或永久挂住。
3. **WDM-KS 麦克风一旦独占，会让同一进程/其它进程的所有输出端点失效**：
   42 个输出设备（含 Realtek / NVIDIA / VB-Audio）全部打不开。
   而 PortAudio 的 WDM-KS 输出端点本身就不支持（Blocking API not supported）。
   -> 也就是说：**这台机器上「有麦克风」和「能出声」是互斥的**。
4. 后端是双进程（.venv-clean 启动器 + Confucius4-R2T2 worker），
   worker 里的 WDM-KS 独占会封住宿主进程看到的输出端点。

对策（不依赖提权）：
- 开设备一律带超时看门狗 + 候选回退链（见 pet/mic.py、pet/player.py）。
- 播放器开不了时起后台线程退避重试，音频服务恢复后自动接管（不用重启后端）。
- 麦克风开不了不影响后端存活：agent / MCP / 桌面页照样能叫她说话。

彻底修复需要管理员权限（按用户指示未触发 UAC）：
  1. 禁用计划任务 \\ASUS\\NoiseCancelingEngine（华硕降噪引擎崩溃会拖垮 Audiosrv）；
  2. 重启 Audiosrv + AudioEndpointBuilder；
  3. 或重启 Windows / 拔插 USB 声卡。
"""

from __future__ import annotations

import threading
import time


class AudioRecovery:
    """把「麦克风 + 输出」的打开顺序和重试策略收在一处。

    为什么需要它：这两个设备在本机是**互斥**的（WDM-KS 独占会封掉所有输出端点），
    而且 Windows 音频服务会周期崩溃。谁先开、失败后要不要换顺序、
    什么时候再重试——这些判断散在 main.py 里很容易写错，这里统一处理。
    """

    def __init__(self, player, mic_factory, *, verbose: bool = True):
        self.player = player
        self._mic_factory = mic_factory
        self.verbose = verbose
        self.stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    # ---------------------------------------------------------- 日志
    def _say(self, msg: str) -> None:
        if self.verbose:
            print(msg, flush=True)

    # ---------------------------------------------------------- 启动
    def start(self) -> object | None:
        """开麦克风；成功返回 mic，失败返回 None（后端照常跑）。

        顺序：**先输出、后麦克风**。
        本机上 WDM-KS 麦克风会独占并封掉所有输出端点，
        所以如果先开麦克风，播放器就再也开不了（有字没声）。
        反过来先开输出，麦克风可能开不了（听不见你说话）——
        两者只能取一个，那就优先保证「她能出声」。
        """
        if not self.player.enabled:
            try:
                self.player.start()
            except Exception:
                pass
        mic = None
        try:
            mic = self._mic_factory()
            if not mic.start():
                mic = None
        except Exception as exc:
            self._say(f"[main] ⚠ 麦克风打开出错：{exc}")
            mic = None
        if mic is None:
            self._say("[main] ⚠ 麦克风不可用，继续跑（她还能被 agent / MCP 叫起来说话，"
                      "但听不到你说话；插上麦克风或修好音频设备后重启即可）")
        return mic

    # ---------------------------------------------------------- 后台重试
    def start_retry(self) -> None:
        """后台退避重试：音频服务恢复后自动接管输出。

        实测：Audiosrv 崩溃后约 2 分钟被 SCM 拉起，端点随之恢复，
        同一个设备再试就 0.01s 打开成功。不重试的话，她会一直「有字没声」。
        """
        if self.player.enabled or self._thread is not None:
            return

        def _loop() -> None:
            delay = 5.0
            tries = 0
            while not self.stop_event.is_set():
                if self.stop_event.wait(delay):
                    return
                tries += 1
                try:
                    if self.player.start(quiet=True):
                        self._say(f"[main] 音频输出已恢复（第 {tries} 次重试）")
                        return
                except Exception:
                    pass
                delay = min(delay * 1.5, 30.0)

        self._thread = threading.Thread(target=_loop, daemon=True,
                                       name="player-retry")
        self._thread.start()

    def stop(self) -> None:
        self.stop_event.set()
