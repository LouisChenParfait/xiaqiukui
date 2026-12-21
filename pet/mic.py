"""麦克风采集 + 轻量 VAD。

Haru 每帧吃 3200 采样 @ 24 kHz（133 ms）。sounddevice 回调天然按块给数据，
我们把它转成 24 kHz 单声道 float32 的定长帧，并用能量阈值做发声检测：
- 静音帧仍然要喂给模型（全双工模型靠连续帧推进），但标记 voiced=False
- 上层可以据此决定"只在有人说话时才把真实音频喂进去 / 才播报"

2026-12-05 实测坑（务必保留这段逻辑）：
本机系统默认输入是 `#1 麦克风 (Realtek(R) Audio)` —— 一个没插麦的空插孔，
采样出来是数字静音（peak 0.00003）；真正在用的是 `#6 麦克风 (USBAudio2.0)`
（系统默认输出也是 USBAudio2.0）。如果直接用 sounddevice 默认设备，rms 恒为
0.0000，语音门控会把秋裤所有输出压成静音，表现就是「完全不说话、对我没反应」。
因此加入「启动 2 秒自检、按实测电平自动挑麦」+ 运行时数字静音告警。
"""

from __future__ import annotations

import queue
import threading
import time
from collections import deque
from time import monotonic
from typing import Any

SAMPLE_RATE = 24000
FRAME_SAMPLES = 3200

# 回环/虚拟设备采到的是系统播放的声音，不是人声。自动挑麦时必须排除，
# 否则桌面放音乐时「立体声混音」会比真麦克风还响，秋裤就开始跟音乐聊天。
LOOPBACK_HINTS = (
    "立体声混音", "stereo mix", "what u hear", "loopback", "混音",
    "cable output", "cable in", "virtual cable", "虚拟麦克风", "输出",
)
# rms 低于此值基本可判定设备输出的是数字静音（不是安静房间，是设备本身没信号）
DIGITAL_SILENCE = 1e-4


def is_loopback(name: str) -> bool:
    low = name.lower()
    return any(h.lower() in low for h in LOOPBACK_HINTS)


def wdm_ks_inputs() -> list[dict]:
    """WDM-KS 输入设备（USB 声卡就是这种）。

    WDM-KS 只能用**非阻塞**（回调）方式打开：blocksize 走阻塞 API 会直接
    报 "Blocking API not supported yet"（实测）。所以它既不能被下面那个
    探针批量探测，也不能和别的设备一起并行独占。
    """
    return [d for d in list_input_devices() if "WDM-KS" in d["hostapi"]]


def list_input_devices() -> list[dict]:
    """列出所有带输入通道的设备（含编号、Host API、是否回环）。"""
    import sounddevice as sd

    out = []
    for i, d in enumerate(sd.query_devices()):
        if int(d.get("max_input_channels", 0)) <= 0:
            continue
        try:
            api = sd.query_hostapis(d["hostapi"])["name"]
        except Exception:
            api = "?"
        out.append({
            "index": i,
            "name": d["name"],
            "hostapi": api,
            "channels": int(d["max_input_channels"]),
            "rate": int(d.get("default_samplerate") or SAMPLE_RATE),
            "loopback": is_loopback(d["name"]),
        })
    return out


def print_input_devices() -> None:
    """--list-mics：只列设备，不加载模型、不占麦克风。"""
    import sounddevice as sd

    try:
        default_in = sd.default.device[0]
    except Exception:
        default_in = None
    print("可用输入设备（* = 系统默认，R = 回环/虚拟设备，别当麦克风用）：", flush=True)
    for d in list_input_devices():
        flag = ("*" if d["index"] == default_in else " ") + ("R" if d["loopback"] else " ")
        print(f"  [{flag}] {d['index']:>3}  {d['name']}  "
              f"({d['hostapi']}, {d['channels']}ch, {d['rate']}Hz)", flush=True)
    print("\n指定方式：--mic-device 6  或  --mic-device USBAudio2.0", flush=True)
    print("不指定则启动时做 2 秒声音自检，自动挑电平最高的真实麦克风。", flush=True)


def resolve_device(device: Any) -> int | None:
    """--mic-device 既接受编号也接受名字片段。"""
    if device is None:
        return None
    if isinstance(device, int):
        return device
    s = str(device).strip()
    if s.isdigit():
        return int(s)
    devs = list_input_devices()
    for d in devs:                     # 先挑非回环
        if not d["loopback"] and s.lower() in d["name"].lower():
            return d["index"]
    for d in devs:
        if s.lower() in d["name"].lower():
            return d["index"]
    print(f"[Mic] 找不到名字含 '{s}' 的输入设备，改用系统默认（--list-mics 可查看）")
    return None


def _open_probe_stream(idx: int, holder: dict):
    """按 24 kHz 打开；设备不支持则退回它自己的默认采样率。探测只看电平，不用重采样。"""
    import numpy as np
    import sounddevice as sd

    def cb(indata, frames, t, status, holder=holder):
        try:
            a = np.asarray(indata[:, 0], dtype=np.float32)
            holder["peak"] = max(holder["peak"], float(np.max(np.abs(a))))
            holder["sum"] += float(np.sum(a * a))
            holder["n"] += a.size
        except Exception:
            pass

    info = sd.query_devices(idx)
    rates = [SAMPLE_RATE, int(info.get("default_samplerate") or SAMPLE_RATE)]
    for rate in dict.fromkeys(rates):
        st = None
        try:
            st = sd.InputStream(samplerate=rate, channels=1, dtype="float32",
                                device=idx, blocksize=1024, callback=cb)
            st.start()
            return st
        except Exception:
            if st is not None:
                try:
                    st.close()
                except Exception:
                    pass
    return None


def probe_input_devices(seconds: float = 2.0, *, exclude_loopback: bool = True,
                        max_devices: int = 16,
                        open_timeout: float = 8.0) -> list[tuple]:
    """同时打开候选输入设备录 seconds 秒，返回 [(idx, name, peak, rms)] 按 peak 降序。

    **必须并行开**：本机有 44 个输入设备，其中很多被别的程序独占，
    独占失败要等好几秒才报错——串行开的话光"开设备"这一步就要 100 多秒
    （实测 16 个设备 102.7 秒），启动时看起来像卡死。
    所以每个设备一个线程并行开，并给开设备这一段一个总时间预算。
    """
    devs = [d for d in list_input_devices() if not (exclude_loopback and d["loopback"])]
    # WDM-KS 一律不参与探针：
    #   1) blocksize 走阻塞 API 根本开不了（"Blocking API not supported yet"）；
    #   2) 它是独占端点，并行开它会把**同设备的输出端点**一起封掉，
    #      结果是探针跑完，输出和麦克风在同一个进程里都再也开不了
    #      （真机事故：2026-12-07 07:47 后端启动后同时失去麦克风和声音）。
    # 它的电平由 _wdm_ks_inputs() 那条路单独处理。
    devs = [d for d in devs if "WDM-KS" not in d["hostapi"]]
    devs = devs[:max_devices]
    if not devs:
        return []
    holders = [{"peak": 0.0, "sum": 0.0, "n": 0} for _ in devs]
    streams: list[Any] = [None] * len(devs)

    def _open(i: int) -> None:
        try:
            streams[i] = _open_probe_stream(devs[i]["index"], holders[i])
        except Exception:
            streams[i] = None

    threads = []
    for i in range(len(devs)):
        th = threading.Thread(target=_open, args=(i,), daemon=True)
        th.start()
        threads.append(th)
    deadline = time.time() + max(1.0, float(open_timeout))
    for th in threads:
        th.join(max(0.0, deadline - time.time()))

    opened = [i for i in range(len(devs)) if streams[i] is not None]
    if not opened:
        return []
    time.sleep(max(0.2, seconds))
    result = []
    for i in opened:
        holder = holders[i]
        try:
            streams[i].stop()
            streams[i].close()
        except Exception:
            pass
        rms = (holder["sum"] / holder["n"]) ** 0.5 if holder["n"] else 0.0
        result.append((devs[i]["index"], devs[i]["name"], holder["peak"], rms))
    result.sort(key=lambda x: x[2], reverse=True)
    # 超时之后才打开成功的（迟到的线程）也关掉，别漏设备
    for i in range(len(devs)):
        if i in opened or streams[i] is None:
            continue
        try:
            streams[i].close()
        except Exception:
            pass
    return result


class MicInput:
    def __init__(self, *, threshold: float = 0.012, device: Any = None,
                 channels: int = 1, verbose: bool = False, gain: float = 1.0,
                 snr_threshold: float = 3.0, min_rms: float = 0.0005,
                 agc: bool = True, target_level: float = 0.05, max_gain: float = 50.0):
        self.threshold = threshold
        self.gain = float(gain or 1.0)
        self.snr_threshold = float(snr_threshold)
        self.min_rms = float(min_rms)
        self.agc = bool(agc)
        self.target_level = float(target_level)
        self.max_gain = float(max_gain)
        self._levels: deque = deque(maxlen=150)      # 最近 ~20s 的电平（算噪声底）
        self._floor = 0.0                            # 噪声底估计
        self._speech_level = 0.0                     # 说话电平（峰值保持）
        self._agc_gain = 1.0                         # 自动增益倍数
        self._last_rms = 0.0
        self._voiced_count = 0
        self._frame_count = 0
        self.device = resolve_device(device)
        # 候选设备（按顺序试）。没指定设备时：系统默认 -> WDM-KS 的 USB 设备。
        self._cand_list = []
        self._cand_pos = 0
        self._dead_frames = 0      # 连续「数字静音」帧数（设备没接上/被静音的证据）
        self.channels = channels
        self.verbose = verbose
        self.enabled = False
        # 连续若干帧都是「数字静音」(peak < DIGITAL_SILENCE) → 设备选错了
        self.silent_streak = 0
        self._q: queue.Queue = queue.Queue(maxsize=16)
        self._stop = threading.Event()
        self._stream = None
        self._buf = None
        self._raw = None
        self._ratio = 1.0        # SAMPLE_RATE / 设备实际采样率
        self._rate = SAMPLE_RATE
        self._voiced = False

    def level_info(self) -> dict:
        """给控制台看的实时电平诊断（main.py 每秒打一行）。"""
        return {
            "rms": self._last_rms,
            "floor": self._floor,
            "snr": self._last_rms / max(self._floor, 1e-9),
            "gain": self.gain * self._agc_gain,
            "voiced": self._voiced_count,
            "frames": self._frame_count,
            "threshold": self.threshold,
            "silent": self.silent_streak,
        }

    def _candidates(self):
        """(设备索引, 采样率) 候选组合，按成功率排序。

        MME/DirectSound 可以在 24kHz 打开（驱动内部重采样），
        WASAPI/WDM-KS 只认自己的原生采样率。

        另外：**同名设备在别的 host api 里还有一份**
        （比如 USBAudio2.0 同时有 MME / DirectSound / WASAPI / WDM-KS 四个）。
        Windows 音频服务抽风时，MME/WASAPI 打开会一直卡住，
        而 WDM-KS 是直接走内核驱动、不经过音频服务，
        所以把同名设备的其它 api 也放进候选里当救兵。
        """
        import sounddevice as sd
        out = []
        try:
            devs = sd.query_devices()
        except Exception:
            devs = []
        name = None
        if self.device is None:
            # 没指定设备：**先走系统默认的输入设备**。
            # （下面的同名副本会把「默认设备换 host api」的路走完，
            #   走完还不行才进兜底列表 —— 见同名副本那段注释。）
            # 老大在 Windows「声音」里换了设备（USBAudio2.0 -> Colorfire Pluto），
            # 后端必须跟着换；原来这里直接钉死 WDM-KS 的 USB 设备，
            # 老大换完系统默认，后端还在听老设备（实测踩过）。
            try:
                default_in = sd.default.device[0]
            except Exception:
                default_in = None
            if default_in is not None:
                try:
                    info = sd.query_devices(default_in)
                    if int(info.get("max_input_channels") or 0) > 0:
                        nat = int(info.get("default_samplerate") or 0)
                        out.append((default_in, SAMPLE_RATE))
                        if nat and nat != SAMPLE_RATE:
                            out.append((default_in, nat))
                        # **同名设备的其它 host api 副本**：
                        # 系统默认 = MME #1，但它在 MME 下开不起来（实测
                        # Colorfire Pluto：MME FAIL，DS/WASAPI/WDM-KS 都 OK）。
                        # 不补这一段，失败后就会一路掉到 Realtek 空插孔。
                except Exception:
                    pass
            # **同名设备的其它 host api 副本**：
            # 系统默认 = MME #1，但它在 MME 下开不起来（实测 Colorfire Pluto：
            # MME FAIL，DS/WASAPI/WDM-KS 都 OK）。不补这一段，
            # 失败后就会一路掉到 Realtek 空插孔 —— 老大换了设备等于没换。
            # 这一组必须排在兜底列表**前面**。
            try:
                default_info = sd.query_devices(default_in) if default_in is not None else None
            except Exception:
                default_info = None
            same = (default_info or {}).get("name")
            if same:
                for d2 in devs:
                    if (d2.get("max_input_channels") or 0) <= 0:
                        continue
                    if d2.get("name") != same:
                        continue
                    n2 = int(d2.get("default_samplerate") or 0)
                    if not n2:
                        continue
                    pair = (int(d2["index"]), n2)
                    if pair not in out:
                        out.append(pair)
            # 兜底：WDM-KS（USB 声卡就是这种）。它开不了阻塞 API，
            # _try_open 用的是 blocksize=1600 的回调方式，所以能开。
            # 优先带 "USB" 的（真麦克风），再退到其它 WDM-KS 输入。
            #
            # **只留真实麦克风，且限量**：原来是把全部 WDM-KS 输入端点
            # （含 CABLE Output、立体声混音、蓝牙耳机…）挨个试一遍，
            # 一次要开十几个独占端点 —— 实测把 Windows 音频服务搞崩过
            # （Audiosrv 崩溃 7 次，崩了之后 MME/WASAPI/DirectSound 端点
            #  全部消失，只剩 WDM-KS，后端再也开不到 Colorfire 的 MME）。
            wd = [d for d in wdm_ks_inputs() if not d.get("loopback")]
            wd = [d for d in wd
                  if not any(k in d["name"] for k in
                             ("CABLE", "立体声混音", "Stereo Mix", "线路输入",
                              "Line in", "耳机", "Headset"))]
            wd.sort(key=lambda d: 0 if "USB" in d["name"].upper() else 1)
            # 「首选组」的边界 = 系统默认输入 + 它的同名副本。
            # 这一组要连试两遍，全失败才退到兜底（见 _open_stream）。
            self._pref_end = len(out)
            for d in wd[:6]:
                out.append((d["index"], d["rate"]))
            self._cand_list = list(out)
            return out
        if self.device is not None:
            try:
                info = sd.query_devices(self.device)
                native = int(info.get("default_samplerate") or 0)
                name = info.get("name")
                out.append((self.device, SAMPLE_RATE))
                if native and native != SAMPLE_RATE:
                    out.append((self.device, native))
            except Exception:
                pass
        if name:
            for d in devs:
                if (d.get("max_input_channels") or 0) <= 0:
                    continue
                if d.get("name") != name or d["index"] == self.device:
                    continue
                nat = int(d.get("default_samplerate") or 0)
                if nat:
                    out.append((d["index"], nat))
        # 明确指定了设备时，整张表都是「老大选的」这一组
        self._pref_end = len(out)
        self._cand_list = list(out)
        return out

    def _try_open(self, dev, rate, timeout=4.0):
        """在独立线程里试开一组参数。卡住就放弃。

        返回 (流, 失败原因)：**失败原因必须留下来**。
        以前失败就返回 None，谁也不知道是「设备被占用」「采样率不对」
        还是「声道数不对」——排查一次设备问题全靠猜。

        声道数也要能退让：有些 USB 端点只认 2 声道，
        1 声道直接报 "Invalid number of channels"。
        """
        import sounddevice as sd
        box: dict = {}

        def work() -> None:
            for ch in (self.channels, 2):
                try:
                    st = sd.InputStream(samplerate=rate, channels=ch,
                                        dtype="float32", device=dev,
                                        blocksize=1600, callback=self._callback)
                    st.start()
                    box["st"] = st
                    box["ch"] = ch
                    return
                except Exception as exc:
                    box["exc"] = "%s（试了 %d 声道）" % (str(exc)[:70], ch)

        th = threading.Thread(target=work, daemon=True)
        th.start()
        th.join(max(0.5, float(timeout)))
        if th.is_alive():
            return None, "打开超时（Windows 音频栈可能卡住了）"
        st = box.get("st")
        if st is not None:
            return st, None
        return None, box.get("exc") or "未知原因"

    def _try_open_patient(self, dev: int, rate: int, *, patience: int = 0):
        """开一次设备；如果是「打开超时」，原地等一下再试一次。

        为什么要有这一层：上一个会话刚放手时，Windows 音频栈要几秒才
        释放端点，这时候开设备会超时。**超时不代表这个设备不行**，
        急着换下一个反而会换到同一台机器的另一个 api 副本
        （MME -> WASAPI）——本机实测：MME 超时后直接换 WASAPI 打开，
        下一秒原生音频线程就 access violation 了（2026-12-20 真机）。
        """
        st, err = self._try_open(dev, rate)
        if st is not None:
            return st, err
        for _ in range(max(0, int(patience))):
            if st is not None:
                break
            if "超时" not in str(err or ""):
                break
            time.sleep(2.5)
            st, err2 = self._try_open(dev, rate)
            if st is not None:
                print(f"[Mic] 候选 #{dev} @ {rate}Hz 等 2.5 秒后重试成功",
                      flush=True)
                return st, None
            err = err2 or err
        return st, err

    def _open_stream(self, start: int = 0):
        """真正去打开设备。逐个候选试，每个都有超时，绝不无限期卡住。

        顺序很重要：**老大在 Windows 里选的设备（= 系统默认输入）那一组
        要连试两遍**，整组还是失败才退到别的物理设备。

        为什么：Windows 音频栈会「刚被上一个进程占用过」，端点要等零点
        几秒才释放。实测（2026-12-07 换 Colorfire）：首选组第一次全失败，
        一次就掉到 Realtek 空插孔 —— 老大换了设备等于没换。
        """
        cands = self._candidates()
        if not cands:
            raise RuntimeError("no input device")
        pref_end = int(getattr(self, "_pref_end", len(cands)))
        if start == 0 and pref_end < len(cands):
            rounds = [("首选", list(range(0, pref_end))),
                      ("首选重试", list(range(0, pref_end))),
                      ("兜底", list(range(pref_end, len(cands))))]
        else:
            rounds = [("候选", list(range(max(0, start), len(cands))))]
        for name, idxs in rounds:
            if name == "首选重试":
                time.sleep(0.8)     # 给音频栈一点释放上一个会话的时间
            for i in idxs:
                dev, rate = cands[i]
                # 首选的第一个候选多给它几次机会：那是老大在 Windows 里
                # 选的那个（不独占、能和扬声器共存），等它比换设备划算。
                patience = 2 if (name == "首选" and i == 0) else 0
                st, err = self._try_open_patient(dev, rate, patience=patience)
                if st is not None:
                    self._cand_pos = i
                    return st, rate
                print(f"[Mic] {name} 候选 #{dev} @ {rate}Hz 打开失败：{err}",
                      flush=True)
        raise RuntimeError("no input device (all candidates failed or timed out)")

    def _switch_candidate(self) -> bool:
        """当前设备送来的是**精确的数字静音**（空插孔/被静音/没接上）
        -> 自动换下一个候选设备。

        触发条件：连续 110 帧（≈15 秒）peak < 1e-6。
        安静的房间不会触发——真麦克风的噪声底在 1e-4 量级，
        而死设备送出来的是**精确的 0**。
        """
        nxt = self._cand_pos + 1
        if nxt >= len(self._cand_list):
            return False
        try:
            if self._stream is not None:
                self._stream.stop()
                self._stream.close()
        except Exception:
            pass
        self._stream = None
        try:
            st, rate = self._open_stream(start=nxt)
        except Exception as exc:
            print(f"[Mic] 换设备失败：{exc}", flush=True)
            return False
        self._stream = st
        self._rate = rate
        self._ratio = SAMPLE_RATE / rate
        self._dead_frames = 0
        try:
            import sounddevice as sd
            dev = sd.query_devices(int(st.device))
            print(f"[Mic] 当前设备是死的，已自动换到 #{int(st.device)} "
                  f"{dev.get('name')} @ {rate}Hz", flush=True)
        except Exception:
            print(f"[Mic] 当前设备是死的，已自动换到候选 #{self._cand_pos}",
                  flush=True)
        return True

    def start(self, open_timeout: float = 0.0) -> bool:
        """开麦。

        **打开设备这一步必须带超时**：Windows 音频栈抽风时
        （服务重启后端点只剩 WDM-KS、或设备被独占卡住），
        PortAudio 的 Pa_OpenStream 会**永远不返回**。
        实测就是整个后端卡在 mic.start() 上、连模型都加载不了。
        所以放到线程里开，超时就放弃（宁可没麦克风，也不能整个宠物陪葬）。
        """
        try:
            import numpy as np
            # sounddevice 不在这里 import：它 import 时就会枚举设备，
            # 而枚举在 Windows 音频栈抽风时同样可能挂住（要放在看门狗线程里）。
            self._buf = np.zeros(0, dtype=np.float32)
            self._raw = np.zeros(0, dtype=np.float32)

            box: dict = {}

            def _open() -> None:
                try:
                    box["res"] = self._open_stream()
                except Exception as exc:
                    box["exc"] = exc

            th = threading.Thread(target=_open, daemon=True)
            th.start()
            # 预算按候选数给：每个候选自己最多等 4 秒，全链最坏 4.5s x 候选数
            try:
                budget = 5.0 * max(1, len(self._candidates()))
            except Exception:
                budget = 10.0
            if open_timeout > 0:
                budget = float(open_timeout)
            th.join(max(0.5, min(40.0, budget)))
            if th.is_alive():
                print("[Mic] ⚠ 打开设备超时（Windows 音频栈可能卡住了），放弃麦克风",
                      flush=True)
                return False
            if "res" not in box:
                raise box.get("exc") or RuntimeError("no input device")
            self._stream, self._rate = box["res"]
            self._ratio = SAMPLE_RATE / self._rate
            self.enabled = True
            if self.verbose:
                import sounddevice as sd
                idx = int(self._stream.device)
                dev = sd.query_devices(idx)
                try:
                    api = sd.query_hostapis(dev["hostapi"])["name"]
                except Exception:
                    api = "?"
                tail = "" if self._rate == SAMPLE_RATE else f" → 重采样 {SAMPLE_RATE}Hz"
                print(f"[Mic] 设备 #{idx} {dev['name']} @ {self._rate}Hz "
                      f"ch={self.channels} ({api}){tail}", flush=True)
                if is_loopback(dev["name"]):
                    print("[Mic] ⚠ 这是回环/虚拟设备，采到的是系统播放的声音而不是你说话！", flush=True)
        except Exception as exc:
            if self.verbose:
                print(f"[Mic] 不可用：{exc}", flush=True)
            self.enabled = False
            return False
        return True

    def _emit(self, frame, t_captured: float | None = None):
        import numpy as np
        if t_captured is None:
            t_captured = monotonic()
        raw_rms = float(np.sqrt(np.mean(frame * frame)))
        # 设备死了的证据：送来的是**精确的数字静音**（peak 恒为 0）。
        # 安静的房间不是这个值（噪声底在 1e-4 量级）。
        try:
            if float(np.max(np.abs(frame))) < 1e-6:
                self._dead_frames += 1
            else:
                self._dead_frames = 0
        except Exception:
            pass
        # 1) 噪声底：最近 20s 电平的 10 分位（连续说话时也不会被带偏）
        self._levels.append(raw_rms)
        if len(self._levels) >= 20:
            ordered = sorted(self._levels)
            # WASAPI 会送来真正的数字静音帧，10 分位会被拉到 0，信噪比就没意义了。
            # 给个下限，指标才有参考价值（判定逻辑不受影响）。
            self._floor = max(ordered[int(len(ordered) * 0.1)], 1e-5)
        snr = raw_rms / max(self._floor, 1e-9)
        # 2) 自动增益：把说话声拉到目标电平。
        #    用「与增益无关」的信噪比来识别在不在说话，所以增益不会反过来影响判定；
        #    没有这一步，安静声卡（本机 USBAudio2.0 只有 rms 0.00006）永远够不到阈值。
        if self.agc and snr >= self.snr_threshold and raw_rms > 0.0:
            self._speech_level = max(raw_rms, self._speech_level * 0.995)
            self._agc_gain = min(max(self.target_level / max(self._speech_level, 1e-9),
                                     1.0), self.max_gain)
        # 3) 用户增益 × 自动增益，然后才判电平
        gain = self.gain * self._agc_gain
        if gain != 1.0:
            frame = frame * gain
            rms = float(np.sqrt(np.mean(frame * frame)))
        else:
            rms = raw_rms
        # 4) 发声判定：绝对阈值 OR 信噪比判定（安静麦克风靠后者）
        voiced = (rms >= self.threshold
                  or (rms >= self.min_rms and snr >= self.snr_threshold))
        self._last_rms = rms
        self._frame_count += 1
        if voiced:
            self._voiced_count += 1
        peak = float(np.max(np.abs(frame)))
        self.silent_streak = self.silent_streak + 1 if peak < DIGITAL_SILENCE else 0
        # 第 4 项是采集时刻（time.monotonic），回声检测拿它和已播出的波形对齐
        item = (frame, voiced, rms, t_captured)
        try:
            self._q.put_nowait(item)
        except queue.Full:
            try:
                self._q.get_nowait()
            except queue.Empty:
                pass
            self._q.put_nowait(item)

    def _callback(self, indata, frames, time, status):
        import numpy as np
        t_captured = monotonic()
        chunk = np.asarray(indata[:, 0], dtype=np.float32)
        # 某些驱动在流刚起时会给 0 维/空块：
        # np.concatenate 会抛「zero-dimensional arrays cannot be concatenated」，
        # 在回调线程里抛异常 = 整个音频流死掉。
        if chunk.ndim == 0:
            chunk = chunk.reshape(1)
        if chunk.size == 0:
            return
        if self._ratio == 1.0:
            self._buf = np.concatenate([self._buf, chunk])
            while len(self._buf) >= FRAME_SAMPLES:
                frame = self._buf[:FRAME_SAMPLES].copy()
                self._buf = self._buf[FRAME_SAMPLES:]
                self._emit(frame, t_captured)
        else:
            # 原生率 → 24kHz：固定长度线性插值，48000Hz 时 6400 → 3200，
            # 44100Hz 时 5880 → 3200，帧长恒定，Haru 的 133ms 节拍不变。
            self._raw = np.concatenate([self._raw, chunk])
            need = max(1, int(round(FRAME_SAMPLES / self._ratio)))
            while len(self._raw) >= need:
                seg = self._raw[:need]
                self._raw = self._raw[need:]
                frame = np.interp(
                    np.linspace(0, need - 1, FRAME_SAMPLES, dtype=np.float32),
                    np.arange(need, dtype=np.float32), seg,
                ).astype(np.float32)
                self._emit(frame, t_captured)

    def flush(self) -> int:
        """丢掉队列里积压的旧帧，返回丢了几帧。

        模型加载要好几分钟，这期间麦克风一直在录，队列（16 帧 ≈ 2s）
        会塞满：主循环恢复后要按几分钟前的旧声音回答，而且麦克风会一直
        "慢" 1~2 秒（主循环每帧比实时快 3ms，排空要十几分钟）。
        模型就绪后调一次，把这段积压清掉，延迟回到 0。
        """
        n = 0
        while True:
            try:
                self._q.get_nowait()
                n += 1
            except queue.Empty:
                return n

    def read(self, timeout: float = 0.5):
        """返回 (frame[3200] float32, voiced: bool, rms: float, t_captured) 或 None。

        t_captured 是这一帧的采集时刻（time.monotonic），回声检测用。
        """
        # 设备送来的一直是数字静音 -> 换下一个候选
        if self._dead_frames > 110 and self._cand_pos + 1 < len(self._cand_list):
            try:
                self._switch_candidate()
            except Exception:
                pass
        try:
            item = self._q.get(timeout=timeout)
        except queue.Empty:
            return None
        self._voiced = item[1]
        return item

    @property
    def voiced(self) -> bool:
        return self._voiced

    def stop(self) -> None:
        self._stop.set()
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
        self.enabled = False


def pick_input_device(name_hint: str = "") -> int | None:
    """按名字挑输入设备；默认让 sounddevice 选系统默认。"""
    return resolve_device(name_hint or None)
