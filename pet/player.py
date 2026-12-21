"""本地音频播放：24 kHz float32 帧 → sounddevice 输出。

无 sounddevice 时降级为静默（链路仍可跑通）。

v3.3 的两个改动（冲着用户实测的「磕磕绊绊 / 抽风」去的）
------------------------------------------------------
1. **抖动缓冲**：以前生产端严格按音频时钟节拍产帧，队列深度几乎是 0，
   于是推理只要比实时慢一点（GPU 被别的进程占着时经常慢好几倍），
   播放器的回调就会「没音频可放」，填一段静音插进话中间——
   这就是「磕磕绊绊」。实测一轮对话下来空转 81 次。
   现在队列维持一个目标深度（默认 6 帧 ≈ 0.8s），生产端只在**队列比目标深**
   时才等节拍；队列浅了就尽快产帧，把推理的抖动吸收在缓冲里。

2. **淡出而不是硬切**：用户插话时以前直接 player.clear()，正在播的那句被一刀
   切掉，听感就是「咔」一下断在半个字上。现在先在 ~0.4s 内把音量淡到 0
   再清队列，断音但不刺耳；等下一轮说话再把音量淡回来。
"""

from __future__ import annotations

import queue
import threading
import time
from collections import deque
from time import monotonic

SAMPLE_RATE = 24000
FRAME_SAMPLES = 3200  # 133 ms


class SpeechGate:
    """判断这一帧模型到底有没有在出声（v3.1：能量 + token 双判）。

    v3 只看 token，这是错的。实测（scripts/probe_tokens.py，Haru-4B 真机）：
    Haru 的文字 token 是**稀疏采样**，一个 utterance 的结构是

        eop 标记 -> 1~4 个文字帧 -> 4~5 个 pad 帧（这里才是真正的字音）-> 真静音

    也就是说 pad token 只表示「这一帧没有新文字」，**不代表静音**：那些 pad 帧
    的音频 RMS 高达 0.17、峰值 0.39，是实打实的话。只按 token 判断，等于把每个
    句子最后 4~5 个字音换成数字静音——用户听到的就是「总是到某个逗号前的字
    突然说到一半就掐断」。

    v3.1 的判据（scripts/probe_tokens.py 实测 656 帧的分布是干净双峰）：
        rms < 1e-4 的 605 帧是真静音，rms >= 1e-2 的 43 帧是真语音，
        1e-3 ~ 3e-3 之间一帧都没有 -> 取 0.002 做阈值毫无争议。

    于是：没有文字 token 的帧靠能量判（0.002），有文字 token 的帧用更低的门限
    （0.0005），保证任何一帧真话音都不会被切掉；纯静音一律换成数字静音（仍推
    一帧，保持 133ms 播放节拍，避免 underrun）。
    """

    def __init__(self, silent_tokens, tail_frames: int = 3,
                 rms_thresh: float = 0.002, text_rms_thresh: float = 0.0005):
        self.silent = frozenset(int(t) for t in silent_tokens)
        self.tail_frames = tail_frames
        self.rms_thresh = rms_thresh
        self.text_rms_thresh = text_rms_thresh
        self._tail = 0
        self._zero = None

    @staticmethod
    def _rms(audio) -> float:
        import numpy as np
        try:
            return float(np.sqrt(np.mean(np.asarray(audio, dtype=np.float32) ** 2)))
        except Exception:
            return 0.0

    def is_speech(self, frame) -> bool:
        """这一帧是不是真在出声（能量判据，和 pcm() 用同一套）。"""
        audio = getattr(frame, "audio", None)
        if audio is None:
            return False
        rms = self._rms(audio)
        token = getattr(frame, "token", None)
        if token is None:
            # Mock / 旧 Frame 没带 token：退化为「有文字就算在说话」
            return bool(getattr(frame, "text", "")) or rms > self.rms_thresh
        try:
            by_token = int(token) not in self.silent
        except Exception:
            by_token = bool(getattr(frame, "text", ""))
        if by_token:
            # 有文字 token = 一定在说话（哪怕这一帧声音还没出来）
            return True
        return rms > self.rms_thresh

    def pcm(self, frame):
        """返回该帧真正该送给播放器的 PCM；None 表示没有音频。"""
        if frame.audio is None:
            return None
        import numpy as np

        speech = self.is_speech(frame)
        if speech:
            self._tail = self.tail_frames
        elif self._tail > 0:
            self._tail -= 1
            speech = True

        if speech:
            return frame.audio
        if self._zero is None or len(self._zero) != len(frame.audio):
            self._zero = np.zeros_like(frame.audio)
        return self._zero


class AudioPlayer:
    def __init__(self, *, verbose: bool = False, target_depth: int = 6):
        self.verbose = verbose
        self.target_depth = int(target_depth)      # 抖动缓冲目标深度（帧）
        self._q: queue.Queue = queue.Queue(maxsize=64)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._stream = None
        self.enabled = False
        self.underruns = 0      # 播放中没音频可放的**每一次**回调（断续指标）
        self.underrun_events = 0  # 从「有帧」到「空」的跳变次数（诊断用）
        self.drops = 0      # 缓冲满导致丢帧的次数（正常应为 0）
        self.muted = False   # 静音开关（托盘菜单 → /mute 端点）
        self.depth_min = 0  # 队列深度统计
        self.depth_max = 0
        self.depth_sum = 0
        self.depth_n = 0
        self._playing = False   # 已经播过东西（用来区分「起播前空转」和「中途断流」）
        self.pushed_samples = 0  # 累计推入的采样数
        self.played_samples = 0  # 累计真正播出去的采样数
        self.played_rms = 0.0   # 最后一帧真正播出去的音量（原始波形）
        self.played_out_rms = 0.0  # 真正送进声卡的音量（含淡出淡入增益）
        self.played_peak = 0.0  # 最近 ~1.3s 播出去的最大音量（诊断用）
        self.played_tag = None  # 最后播出去的那一帧的标签（对话主管用它对齐文字）
        self._clear_on_fade = False  # 淡出到底后把剩下的队列丢掉（打断时别让余音冒出来）
        self._gain = 1.0        # 当前音量（淡出/淡入用）
        self._gain_target = 1.0
        self._gain_step = 0.0   # >0 表示每帧向目标靠近这么多
        # 真正播出去的波形（带时刻），回声检测要拿它当参考
        self._played: deque[tuple[float, object]] = deque(maxlen=96)
        self._hole_fade = 0.0        # 断流之后下一帧做 8ms 淡入（别咔一声）
        # --- v3.7 填洞：模型吐出来的句中空洞 -------------------------
        # 实测（196 轮逐帧落盘）：句中的空洞占活跃时间的 26%，
        # 一段 2~3 帧（267~400ms），而且**紧挨着词边界**——
        # 包络一顿一顿地砸到零，录音里量到的 2.7Hz 振幅调制
        # （老大说的「抖动感」）就是这么来的。
        #
        # **关键：帧数必须不变。**
        # 播放器的音频时钟和模型的帧率是 1:1 绑的（一帧 = 133.3ms =
        # 一次声卡回调）。把空洞帧从流里删掉 = 音频总时长变短 =
        # 推流速率跟不上消耗速率 = 队列见底 = 欠载 = 反而更断续。
        # （这个坑真踩过：压洞版本队列从 6 掉到 1~3、欠载 40->937。）
        # 所以改成**填**：空洞帧里放上一帧的余音（逐帧衰减），
        # 帧数一模一样，推流速率一模一样，只有包络不再砸到零。
        self._hole_rms = 0.01          # 低于这个电平算「没声音」
        self._last_loud = None         # 上一帧有声波形（填洞用）
        self._hole_run = 0             # 当前这段空洞已经填了几帧
        self._holes_fixed = 0          # 填了几处空洞（诊断）
        self._hole_frames_filled = 0   # 填了几帧（诊断）
        self._hole_runs = 0            # 一共遇到几段空洞（诊断）
        self._long_holes = 0           # 其中「句中长空洞」有几段（诊断）
        self._long_hole_frames = 0     # 长空洞一共有多少帧（诊断）
        self._hole_had_prev = False    # 当前这段空洞前面有没有声音（区分起头留白）
        self._out_rate = SAMPLE_RATE      # 输出设备实际采样率（不等于 24k 时要重采样）
        self._out_channels = 1
        self._rs_buf = None               # 重采样跨帧缓冲

    # 走 Windows 音频服务（Audiosrv）托管的 host api：端点由服务端点构建器
    # 维护，服务挂掉时打开设备会**永久卡住**（不抛异常，就是挂着）。
    _SERVICE_APIS = ("MME", "Windows WASAPI", "Windows DirectSound")

    # 虚拟声线：播到这些设备上**等于没出声**（用户听不见，指标却显示
    # 「有声音」）。兜底列表必须跳过它们，否则后端会安安静静地
    # 把声音播进 CABLE 虚拟声缆里。
    _VIRTUAL_OUTPUT_HINTS = ("CABLE", "VB-Audio", "AI Noise-Canceling",
                              "声音映射器", "Stereo Mix", "立体声混音")

    def _candidates(self):
        """(设备索引, 采样率, 声道数) 候选组合。

        默认输出设备的 24kHz（MME 会自己重采样，时间轴才对）
        -> 设备原生率（回调里线性重采样）
        -> **同名设备的其它 host api 副本**（MME 挂了还有 WASAPI / DirectSound）。

        实测（2026-12-07，Audiosrv 崩溃后半残期）：
          MME #11 @24000 -> Device unavailable（这台的 MME 只认 44100）
          MME #11 @44100 -> OK
          WASAPI #37 @48000 -> Invalid sample rate
          WASAPI #41 @48000 -> OK
          DirectSound #28 -> OK
        所以候选必须**按采样率铺开**，不能只试 24k。
        """
        import sounddevice as sd
        out = []
        seen = set()

        def _add(dev, rate):
            key = (int(dev), int(rate))
            if key in seen:
                return
            seen.add(key)
            out.append((int(dev), int(rate), 1))

        devs = []
        try:
            devs = list(sd.query_devices())
        except Exception:
            devs = []
        try:
            dev = sd.default.device[1]
        except Exception:
            dev = None
        name = None
        if dev is not None:
            try:
                info = sd.query_devices(dev)
                name = info.get("name")
                native = int(info.get("default_samplerate") or 0)
                _add(dev, SAMPLE_RATE)
                if native and native != SAMPLE_RATE:
                    _add(dev, native)
            except Exception:
                pass
        if name:
            try:
                for d in devs:
                    if (d.get("max_output_channels") or 0) <= 0:
                        continue
                    if d.get("name") != name or d["index"] == dev:
                        continue
                    nat = int(d.get("default_samplerate") or 0)
                    if nat:
                        _add(d["index"], nat)
            except Exception:
                pass
        # 「首选组」的边界 = 系统默认输出 + 它的同名副本。
        # 这一组要连试两遍，全失败才退到兜底（见 _open_stream）。
        self._pref_end = len(out)
        # **兜底：任意可用的输出设备**（不限名字）。
        # Audiosrv 崩溃后半残期，设备列表会缩水到只剩 WDM-KS（33 个），
        # 而默认输出设备可能整个消失 -> 上面一个候选都拿不到。
        # 这个时候宁可开到 Realtek / NVIDIA 上去，也不要没有声音。
        #
        # 但**必须跳过虚拟声线**（CABLE / VB-Audio / AI 降噪 / 声音映射器）：
        # 播到虚拟设备上等于没出声，用户听不见，日志却显示「就绪」。
        # 兜底也要限量：挨个试三四十个端点，一个超时 4 秒就是卡死两分钟。
        try:
            for d in devs:
                if (d.get("max_output_channels") or 0) <= 0:
                    continue
                nm = str(d.get("name") or "")
                if any(k in nm for k in self._VIRTUAL_OUTPUT_HINTS):
                    continue
                nat = int(d.get("default_samplerate") or 0)
                if nat:
                    _add(d["index"], nat)
        except Exception:
            pass
        return out

    def _try_open(self, dev, rate, ch, timeout=4.0):
        """在独立线程里试开；卡住就放弃。

        返回 (状态, 流)：状态是 ok / err / timeout。
        timeout 和 err 必须分开：卡住说明**音频服务**死了（同一层的其它候选
        也会卡），这时不该再一个个试下去，直接放弃这次尝试。
        """
        import sounddevice as sd
        box: dict = {}

        def work() -> None:
            try:
                st = sd.OutputStream(samplerate=rate, channels=ch, dtype="float32",
                                     callback=self._callback, blocksize=FRAME_SAMPLES)
                st.start()
                box["st"] = st
            except Exception as exc:
                box["exc"] = exc

        th = threading.Thread(target=work, daemon=True)
        th.start()
        th.join(max(0.5, float(timeout)))
        if th.is_alive():
            return "timeout", None, "打开超时（音频服务可能卡住了）"
        if "st" in box:
            return "ok", box["st"], None
        return "err", None, str(box.get("exc"))[:70] or "未知原因"

    def _open_stream(self):
        cands = self._candidates()
        if not cands:
            raise RuntimeError("no output device")
        pref_end = int(getattr(self, "_pref_end", len(cands)))
        # 老大在 Windows 里选的输出（= 系统默认输出）那一组连试两遍，
        # 整组还是失败才退到兜底设备（pet/mic.py 里是同样的道理）。
        rounds = [("首选", list(range(0, pref_end))),
                  ("首选重试", list(range(0, pref_end))),
                  ("兜底", list(range(pref_end, len(cands))))]
        timeouts = 0
        for name, idxs in rounds:
            if name == "首选重试":
                time.sleep(0.8)
            for i in idxs:
                dev, rate, ch = cands[i]
                status, st, err = self._try_open(dev, rate, ch)
                if st is not None:
                    return st, rate, ch
                if status == "timeout":
                    # 音频服务卡死：这一批候选都会卡，别一个个耗下去。
                    timeouts += 1
                    print(f"[AudioPlayer] {name} 候选 #{dev} @ {rate}Hz 打开超时",
                          flush=True)
                    break
                print(f"[AudioPlayer] {name} 候选 #{dev} @ {rate}Hz 打开失败：{err}",
                      flush=True)
        raise RuntimeError("no output device (all candidates failed or timed out)")

    def start(self, open_timeout: float = 0.0, *, quiet: bool = False) -> bool:
        """开输出。**必须带超时**：Windows 音频栈抽风时打开设备会永远不返回。

        quiet=True 时不打印失败信息（后台重试线程用：
        Audiosrv 崩溃期间每 5 秒失败一次，不该刷一屏日志）。
        """
        try:
            import numpy as np
            box: dict = {}

            def _open() -> None:
                try:
                    box["res"] = self._open_stream()
                except Exception as exc:
                    box["exc"] = exc

            th = threading.Thread(target=_open, daemon=True)
            th.start()
            try:
                budget = 5.0 * max(1, len(self._candidates()))
            except Exception:
                budget = 10.0
            if open_timeout > 0:
                budget = float(open_timeout)
            th.join(max(0.5, min(40.0, budget)))
            if th.is_alive():
                if self.verbose and not quiet:
                    print("[AudioPlayer] ⚠ 打开输出设备超时（Windows 音频栈可能卡住了）",
                          flush=True)
                self.enabled = False
                return False
            if "res" not in box:
                if quiet:
                    self.enabled = False
                    return False
                raise box.get("exc") or RuntimeError("no output device")
            self._stream, rate, ch = box["res"]
            self._out_rate = rate
            self._out_channels = ch
            self.enabled = True
            if self.verbose:
                tail = "" if rate == SAMPLE_RATE else f"（设备原生 {rate}Hz）"
                dev_desc = ""
                try:
                    import sounddevice as sd
                    idx = int(self._stream.device)
                    info = sd.query_devices(idx)
                    api = sd.query_hostapis(info["hostapi"])["name"]
                    dev_desc = f"#{idx} {info.get('name')} ({api}) "
                except Exception:
                    pass
                print(f"[AudioPlayer] 就绪：{dev_desc}{rate}Hz {ch}ch{tail}",
                      flush=True)
        except Exception as exc:
            if self.verbose and not quiet:
                print(f"[AudioPlayer] 不可用：{exc}", flush=True)
            self.enabled = False
            return False
        self._thread = threading.Thread(target=self._pump, daemon=True, name="audio-player")
        self._thread.start()
        return True

    def _resample(self, data, frames):
        """24kHz -> 设备原生采样率的线性重采样（带跨帧缓冲）。

        设备只认原生率时（比如 WASAPI 的 48k），不重采样声音会快一倍。
        """
        import numpy as np
        buf = np.asarray(data, dtype=np.float32)
        if self._rs_buf is not None and len(self._rs_buf):
            buf = np.concatenate((self._rs_buf, buf))
        need = int(round(frames * SAMPLE_RATE / float(self._out_rate)))
        if len(buf) < need:
            buf = np.concatenate((buf, np.zeros(need - len(buf), dtype=np.float32)))
        src = np.arange(need, dtype=np.float64) * (SAMPLE_RATE / float(self._out_rate))
        out = np.interp(src, np.arange(len(buf), dtype=np.float64), buf).astype(np.float32)
        self._rs_buf = buf[need:]
        return out

    def _callback(self, outdata, frames, time, status):
        try:
            item = self._q.get_nowait()
        except queue.Empty:
            # 队列空了：起播前是「预热」，播过之后才是真的断流
            if self._playing:
                self.underrun_events += 1
            # **每一次**空回调都算一次欠载。以前只在「有帧 -> 空」的跳变
            # 处加一，连续空转被吞掉：一口气断 85 次只记 1 次 ——
            # 「断续」指标失明就是这么来的。
            self.underruns += 1
            self._playing = False
            outdata[:] = 0.0
            self.played_out_rms = 0.0
            # 把这段静音也记进 _played：不然 output_gap_stats 看不见欠载，
            # 「用户耳朵里到底断了几处」永远是 0。
            try:
                import numpy as np
                self._played.append((monotonic(),
                                     np.zeros(frames, dtype=np.float32)))
            except Exception:
                pass
            # 断完之后的下一帧做 8ms 淡入：数字静音切回声音会「咔」一下。
            self._hole_fade = 1.0
            return
        # 队列里存的是 (波形, 标签)；老代码直接塞裸数组也兼容
        if isinstance(item, tuple):
            data, tag = item
        else:
            data, tag = item, None
        self._playing = True
        if self._out_rate != SAMPLE_RATE:
            data = self._resample(data, frames)
        n = min(len(data), frames)
        outdata[:n, 0] = data[:n]
        self.played_samples += n
        self.played_tag = tag
        try:
            import numpy as np
            self.played_rms = float(np.sqrt(np.mean(
                np.asarray(data[:n], dtype=np.float32) ** 2)))
            self.played_peak = max(self.played_peak * 0.9, self.played_rms)
        except Exception:
            pass
        if n < frames:
            outdata[n:, 0] = 0.0
        if self._hole_fade > 0.0:
            # 断流之后的第一帧做 8ms 淡入，别「咔」一下
            try:
                import numpy as np
                k = min(n, int(0.008 * (self._out_rate or SAMPLE_RATE)))
                if k > 0:
                    outdata[:k, 0] *= np.linspace(0.0, 1.0, k,
                                                 dtype=np.float32)
                    self._hole_fade = 0.0
            except Exception:
                self._hole_fade = 0.0
        # 淡出/淡入：每帧向目标音量靠近一点
        if self._gain != self._gain_target and self._gain_step > 0:
            step = self._gain_step
            if self._gain < self._gain_target:
                self._gain = min(self._gain_target, self._gain + step)
            else:
                self._gain = max(self._gain_target, self._gain - step)
        if self._gain < 0.999:
            outdata[:] *= self._gain
        try:
            import numpy as np
            # 真正送进声卡的电平：淡出到底时这就是 0，
            # 对话主管靠它判断「这一轮用户到底听见声音了没」。
            self.played_out_rms = float(np.sqrt(np.mean(
                np.asarray(outdata[:n, 0], dtype=np.float32) ** 2)))
        except Exception:
            pass
        # 淡出到底：把剩下的队列丢掉。否则被打断的那句会在下一轮淡入时
        # 又冒出来（用户听到的是「明明打断了，她还在说」）。
        if self._clear_on_fade and self._gain_target <= 0.0 and self._gain <= 0.001:
            self._clear_on_fade = False
            self.clear()
        try:
            self._played.append((monotonic(), data))
        except Exception:
            pass

    def _pump(self) -> None:
        while not self._stop.wait(0.2):
            pass

    @property
    def out_rate(self) -> int:
        """真正送进声卡的采样率（设备原生率）。

        不是 24k 时播出去的内容已经重采样过了 —— 量基频要用这个率。
        """
        return int(self._out_rate or SAMPLE_RATE)

    def qsize(self) -> int:
        """当前待播放帧数。生产端用它做背压，避免缓冲空掉填静音。"""
        return self._q.qsize()

    @property
    def capacity(self) -> int:
        """队列最多装几帧（TTS 嗓子层的背压用）。"""
        try:
            return int(self._q.maxsize)
        except Exception:
            return 0

    def depth_stats(self) -> dict:
        """队列深度统计（判断抖动缓冲有没有起作用）。"""
        avg = (self.depth_sum / self.depth_n) if self.depth_n else 0.0
        return {"min": self.depth_min, "max": self.depth_max,
                "avg": round(avg, 2), "samples": self.depth_n,
                "underruns": self.underruns, "drops": self.drops,
                "underrun_events": self.underrun_events,
                "holes_fixed": self._holes_fixed,
                "hole_frames_filled": self._hole_frames_filled,
                "hole_runs": self._hole_runs,
                "long_holes": self._long_holes,
                "long_hole_frames": self._long_hole_frames}

    def push(self, pcm, tag=None, fill=True) -> None:
        """把一帧推进播放队列。tag 是这一帧属于哪一轮（对话主管用来对齐文字）。

        fill=False：不做空洞填补（v3.8 的 TTS 嗓子层用）。
        TTS 合成出来的音频天然带停顿（词与词之间），那是**正常的呼吸**，
        不是模型音频头的病 —— 拿上一帧的余音去填，听起来就是「嗡嗡」。

        v3.7：顺带把模型吐出来的**句中空洞**填上。
        空洞 = 这一帧几乎没有声音（rms < 0.01）。
        它是音频头跟不上文字留下的：实测占活跃时间的 26%，
        一段 2~3 帧，正好卡在词与词之间 —— 包络一顿一顿地砸到零，
        就是老大说的「断断续续、抖动感」。

        填法：空洞帧里放**上一帧的余音**（同一段波形，逐帧 -9dB）。
        第一帧原样接上（波形连续，一点接缝都没有），后面逐帧衰减。

        **帧数一个不少**：播放器的音频时钟和模型帧率是 1:1 绑的
        （一帧 133.3ms = 一次声卡回调），删帧会让音频总时长变短、
        推流跟不上消耗，队列直接见底 —— 反而更断续（真踩过：
        队列从 6 掉到 1~3、欠载 40->937）。这里只改内容，不改帧数。
        """
        if not self.enabled or pcm is None:
            return
        if not fill:
            # TTS 嗓子：原样推进，别碰空洞统计（词与词之间的停顿是正常的）
            self._last_loud = None
            self._hole_run = 0
            self._push_now(pcm, tag)
            return
        lvl = self._level(pcm)
        if lvl < self._hole_rms:
            if self._hole_run == 0:
                self._hole_runs += 1
                # 这段空洞前面有没有声音：起头的留白不算「句中长空洞」，
                # 中间哑掉的才算（那才是模型音频头的病）。
                self._hole_had_prev = self._last_loud is not None
            self._hole_run += 1
            filled = self._fill_tail(pcm)
            if filled is not None:
                pcm = filled
                self._holes_fixed += 1
                self._hole_frames_filled += 1
        else:
            if self._hole_run > 3 and self._hole_had_prev:
                # 句中哑掉超过 3 帧：填了就是「嗡嗡」，只能记数。
                # 真实 196 轮实测：273 段空洞里 102 段是这种，占空洞总帧数 75%。
                self._long_holes += 1
                self._long_hole_frames += self._hole_run
            self._hole_run = 0
            self._last_loud = pcm
        self._push_now(pcm, tag)

    def _fill_tail(self, pcm):
        """把空洞帧填成上一帧的余音（帧长不变）。

        填不了就返回 None（原样放行）。
        """
        if self._last_loud is None or self._hole_run > 3:
            # 空洞超过 3 帧：那是真的停顿（词与词之间的正常间隔），
            # 再填下去就变成「说完话还在嗡嗡」。
            return None
        try:
            import numpy as np
            a = np.asarray(self._last_loud, dtype=np.float32)
            n = len(pcm)
            if a.size == 0 or n == 0:
                return None
            # 余音：同一段波形重复，每重复一次衰减 9dB。
            # 第一遍原样 -> 和上一帧严丝合缝，接缝处一点咔哒都没有。
            # 跨帧也衰减：这段空洞的第 2 帧就是 -9dB，第 3 帧 -18dB。
            gain = 0.355 ** (self._hole_run - 1)
            reps = int(np.ceil(n / len(a)))
            dec = np.array([gain * (0.355 ** i) for i in range(reps)],
                           dtype=np.float32)
            out = np.concatenate([a * dec[i] for i in range(reps)])[:n]
            return out.astype(np.float32)
        except Exception:
            return None

    @staticmethod
    def _level(pcm) -> float:
        try:
            import numpy as np
            a = np.asarray(pcm, dtype=np.float32)
            if a.size == 0:
                return 0.0
            return float(np.sqrt(np.mean(a ** 2)))
        except Exception:
            return 0.0

    def flush_gaps(self) -> None:
        """一轮结束：把「余音」的上下文清掉。

        下一轮的第一帧如果又是空洞，不该拿上一轮的声音去填。
        """
        self._last_loud = None
        self._hole_run = 0

    def _push_now(self, pcm, tag=None) -> None:
        try:
            self._q.put_nowait((pcm, tag))
            self.pushed_samples += len(pcm)
            d = self._q.qsize()
            self.depth_min = min(self.depth_min or d, d)
            self.depth_max = max(self.depth_max, d)
            self.depth_sum += d
            self.depth_n += 1
        except queue.Full:
            # 缓冲满了说明生产快于消费：丢最旧的一帧，防止延迟无限累积。
            self.drops += 1
            try:
                self._q.get_nowait()
                self._q.put_nowait((pcm, tag))
            except queue.Empty:
                pass

    def recent_output(self, t0: float, t1: float):
        """取 [t0, t1] 之间真正播出去的 PCM（连续波形）+ 它的起始时刻。

        回声检测（pet/echo.py）要拿它和麦克风信号做相关性：自己播出去的声音
        被麦克风收回来时，两段波形是相关的；真人插话则不相关。
        """
        import numpy as np
        chunks = [(t, d) for t, d in self._played if t + len(d) / SAMPLE_RATE >= t0
                  and t <= t1]
        if not chunks:
            return None, None
        start = chunks[0][0]
        total = int((t1 - start) * SAMPLE_RATE) + SAMPLE_RATE
        buf = np.zeros(max(total, 1), dtype=np.float32)
        for t, d in chunks:
            off = int(round((t - start) * SAMPLE_RATE))
            if off < 0:
                continue
            end = min(off + len(d), len(buf))
            if end > off:
                buf[off:end] = d[:end - off]
        return buf, start

    def output_gap_stats(self, seconds: float = 12.0) -> dict:
        """最近真正播进声卡的音频里，「话说到中间被切掉」的次数。

        这是「用户耳朵到底听到了什么」的唯一权威口径：
        self._played 里存的是**送进声卡**的波形（不是模型输出）。
        模型吐了字音但被静音/被掐掉/播放器断流，在这儿都能看出来。

        分两类：
          - cuts：夹在两段声音之间的**短**静音（20~900ms）——
            话说到一半被切断，用户说的「颤颤巍巍、有抖动」就是它；
          - long_gaps：>900ms 的静音 —— 两轮之间的正常停顿，不算问题。

        另外注意：**播放欠载（队列空了）不会出现在 _played 里**
        （回调直接填静音就返回了），欠载要看 player.underruns。
        @"""
        import numpy as np
        now = monotonic()
        chunks = [(t, d) for t, d in self._played if t >= now - seconds]
        empty = {"cuts": 0, "cut_s": 0.0, "long_gaps": 0, "voiced_s": 0.0,
                 "span_s": 0.0, "frames": 0}
        if not chunks:
            return empty
        rate = float(self._out_rate or SAMPLE_RATE)
        voiced = []
        durs = []
        for _t, d in chunks:
            a = np.asarray(d, dtype=np.float32)
            durs.append(len(a) / rate)
            # 阈值 1e-4：模型「静音」时的底噪是 3e-5，真字音是 1e-1 量级。
            voiced.append(bool(a.size) and float(np.max(np.abs(a))) > 1e-4)
        n = len(voiced)
        cuts = 0
        cut_s = 0.0
        long_gaps = 0
        i = 0
        while i < n:
            if not voiced[i]:
                j = i
                while j < n and not voiced[j]:
                    j += 1
                dur = sum(durs[i:j])
                if i > 0 and j < n:          # 夹在两段声音中间
                    if dur <= 0.9:
                        cuts += 1
                        cut_s += dur
                    else:
                        long_gaps += 1
                i = j
            else:
                i += 1
        return {"cuts": cuts, "cut_s": round(cut_s, 2),
                "long_gaps": long_gaps,
                "voiced_s": round(sum(durs[k] for k in range(n) if voiced[k]), 2),
                "span_s": round(sum(durs), 2), "frames": n}

    def dump_recent(self, path: str, seconds: float = 12.0) -> bool:
        """把最近 seconds 秒真正播出去的波形存成 wav（离线分析用）。

        排查「回啸」这类怪声时，需要看她到底播了什么：
        是一个长音？是同一句在重复？还是同一段声音延迟后又出现一次？
        """
        try:
            import numpy as np
            import wave
            now = monotonic()
            chunks = [(t, d) for t, d in self._played if t >= now - seconds]
            if not chunks:
                return False
            start = chunks[0][0]
            end_t = chunks[-1][0] + len(chunks[-1][1]) / SAMPLE_RATE
            total = int((end_t - start) * SAMPLE_RATE)
            buf = np.zeros(max(total, 1), dtype=np.float32)
            for t, d in chunks:
                off = int(round((t - start) * SAMPLE_RATE))
                end = min(off + len(d), len(buf))
                if end > off:
                    buf[off:end] = d[:end - off]
            with wave.open(path, "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(SAMPLE_RATE)
                w.writeframes((np.clip(buf, -1.0, 1.0) * 32767).astype("<i2").tobytes())
            return True
        except Exception:
            return False

    def fade_out(self, seconds: float = 0.4) -> None:
        """在 seconds 内把音量淡到 0（打断时用，不刺耳）。

        淡完之后队列里剩下的音频会被丢掉（_clear_on_fade）：
        不丢的话，被打断的那句会在下一轮淡入时又冒出来。
        """
        frames = max(1.0, seconds / (FRAME_SAMPLES / SAMPLE_RATE))
        self._gain_step = max(self._gain_step, 1.0 / frames)
        self._gain_target = 0.0
        self._clear_on_fade = True

    def fade_in(self, seconds: float = 0.3) -> None:
        """把音量淡回 1（下一轮开口时用）。"""
        # 上一轮被打断时淡出还没走完：先把余音丢掉再淡回来，
        # 否则被打断的那半句会在这一轮里又冒出来（用户明明打断了，她还在说）。
        if self._clear_on_fade:
            self._clear_on_fade = False
            self._gain = 0.0
            self.clear()
        frames = max(1.0, seconds / (FRAME_SAMPLES / SAMPLE_RATE))
        self._gain_step = max(self._gain_step, 1.0 / frames)
        self._gain_target = 1.0

    def gain_now(self) -> float:
        return self._gain

    def clear(self) -> None:
        """清空待播队列（用户插话时用：立刻掐掉正在说的话）。"""
        self._last_loud = None
        self._hole_run = 0
        while True:
            try:
                self._q.get_nowait()
            except queue.Empty:
                return

    def stop(self) -> None:
        self._stop.set()
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
        self.enabled = False