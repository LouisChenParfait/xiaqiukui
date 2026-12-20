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
    @staticmethod
    def _mic_is_exclusive(mic) -> bool:
        """这个麦克风的端点是不是 **WDM-KS 独占**（会封掉所有输出端点）。

        判据看它实际开在哪个 host api 上：
          - WDM-KS  -> 独占（USB 声卡就是这种）：必须先输出后麦克风；
          - 其它    -> 不独占：先麦克风后输出更稳。

        实测（2026-12-07，Colorfire Pluto 换设备后踩到）：
        写死「先输出」时，输出先开会把同卡的 MME 输入端点顶掉，
        麦克风只好掉到 Realtek 空插孔 —— 老大换了设备等于没换。
        """
        try:
            import sounddevice as sd
            idx = int(mic._stream.device)
            info = sd.query_devices(idx)
            api = sd.query_hostapis(info["hostapi"])["name"]
            return "WDM-KS" in api
        except Exception:
            # 判不出来就按「独占」处理（老规矩，保守）
            return True

    def start(self) -> object | None:
        """开麦克风；成功返回 mic，失败返回 None（后端照常跑）。

        顺序：**先输出、后麦克风**。
        本机上 WDM-KS 麦克风会独占并封掉所有输出端点，
        所以如果先开麦克风，播放器就再也开不了（有字没声）。
        反过来先开输出，麦克风可能开不了（听不见你说话）——
        两者只能取一个，那就优先保证「她能出声」。
        """
        mic = None
        # 先按「麦克风独占与否」决定顺序：
        #   - 独占(WDM-KS)：先输出后麦克风（麦克风会封输出端点）
        #   - 不独占(MME/WASAPI/DS)：先麦克风后输出
        # 麦克风先开还有个好处：能第一时间知道它开在哪个端点上，
        # 顺序判断也更准。
        probe = None
        try:
            probe = self._mic_factory()
        except Exception as exc:
            self._say(f"[main] ⚠ 麦克风打开出错：{exc}")

        exclusive = True
        if probe is not None:
            try:
                if not probe.start():
                    probe = None
                else:
                    exclusive = self._mic_is_exclusive(probe)
                    self._say(f"[main] 麦克风端点"
                              f"{'独占(WDM-KS)' if exclusive else '不独占'}"
                              f"，按此顺序开设备")
            except Exception as exc:
                self._say(f"[main] ⚠ 麦克风打开出错：{exc}")
                probe = None

        if exclusive:
            # 麦克风已经开在 WDM-KS 上 = 独占，输出端点这时已经被封死了，
            # 播放器再开必然超时 -> 她变成「有字没声」。
            # 只能倒过来：关掉麦克风 -> 先把输出端点拿到手 -> 再用 WDM-KS 重开。
            self._say("[main] 麦克风独占(WDM-KS)：先关掉它，把输出端点拿到手再重开")
            try:
                probe.stop()
            except Exception:
                pass
            probe = None
            if not self.player.enabled:
                try:
                    self.player.start()
                except Exception:
                    pass
            try:
                probe = self._mic_factory()
                if probe is not None and not probe.start():
                    probe = None
            except Exception:
                probe = None
            mic = probe
        else:
            mic = probe
            if not self.player.enabled:
                try:
                    self.player.start()
                except Exception:
                    pass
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
