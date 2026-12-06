"""对话主管：管住「什么时候开口、说什么、说多久、记什么」。

v3.1 的核心改动（冲着用户实测的「最后几个字总是说不完，到某个逗号前的字突然掐断」）
--------------------------------------------------------------------------
v3 有两条路会把话腰斩，v3.1 两条都堵上：

1. **放行权限中途过期**
   v3 判定「这一轮说完了」用的是「连续 30 帧(4s)没有文字」，而且一判定完就把
   放行权限清零。模型说一句长话、中间在逗号处停了 4 秒以上 ->
   判定「说完了」-> 权限清零 -> 后面那半句因为超出了「用户出声后的允许窗口」
   被压成静音 -> 用户听到的就是「到某个逗号前的字突然掐断」。

   v3.1：**放行权限一旦拿到就锁到这一轮真正结束**，只在「模型从沉默进入语音」
   那一刻判一次；轮次结束改用「语音 token 连续静音 N 帧」（默认 45 帧≈6s）。

2. **回声自打断**
   输出输入都走 USBAudio2.0，喇叭离麦近。它说话时麦克风把它自己收了进去 ->
   判定「用户插话」-> player.clear() 把正在播的句子硬切。
   v3 只按电平挡（阈值×倍数），但 AGC 会把回声一起拉到目标电平，电平这招等于没挡。

   v3.1：加 pet/echo.py —— 拿自己刚播出去的波形当参考算相关性，
   确认是回声就不算插话。

其余职责不变：会话长期存活（软重建带记忆）、按音频时钟节拍产帧（队列不丢帧）、
文本断句去重限长、用户插话立即掐断、事件源与 MCP 接入。
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

from .card import (HISTORY_MODE_FACTS, HISTORY_MODE_QUOTE, build_line_prompt,
                    build_system_prompt)
from .echo import EchoDetector
from .utterance import UtteranceAssembler, longest_common_substring

SAMPLE_RATE = 24000
FRAME_SAMPLES = 3200
FRAME_SEC = FRAME_SAMPLES / SAMPLE_RATE
ROOT = Path(__file__).resolve().parent.parent

# 判「照抄提示词」时忽略的标点
_PROMPT_ECHO_PUNCT = set("，。！？；：、,.!?;:~～…—－-（）()「」『』《》〈〉【】 \t\r\n")


class TurnPhase(str, Enum):
    IDLE = "idle"
    LISTENING = "listening"
    SPEAKING = "speaking"
    INTERRUPTED = "interrupted"


@dataclass
class DialogueConfig:
    persona: str = "tuan"
    voice_window: float = 45.0          # 用户出声后允许它开新一轮的秒数
    turn_gap_frames: int = 25           # 连续多少帧**真静音**算这一轮说完（≈3.3s）
    max_turn_seconds: float = 30.0      # 一轮最长多少秒（硬闸，防止模型霸着话轮）
    max_turn_chars: int = 140           # 一轮话最多多少字进气泡
    max_sentences: int = 6              # 一轮最多几句
    target_queue: int = 6               # 播放器抖动缓冲目标深度（帧，≈0.8s）
    soft_rebuild_turns: int = 12        # 每多少轮软重建一次（带记忆）
    idle_rebuild_seconds: float = 300.0  # 空闲多久后软重建（把记忆灌回去）
    barge_in: bool = True               # 允许用户插话打断
    barge_frames: int = 3               # 连续多少帧判为「真插话」
                                         # v3 是 1：一帧杂音就掐断句子，太脆，
                                         # 实测会把「它自己的回声」当成插话，
                                         # 结果它总在半个字上被自己打断（抽风）
    echo_guard: float = 3.0             # 回声闸：它说话时，麦克风要超过阈值×这个倍数才算插话
    require_audible: bool = True        # 只有这一轮真的出声了才允许被打断（见 feed()）
    audible_rms: float = 0.002          # 「出声」的判定电平（和语音门控一个量级）
    barge_wait_seconds: float = 6.0     # 这一轮一直没出声时，最多等这么久就放开打断
    echo_corr: float = 0.35             # 回声相关系数阈值：与自身输出相关到这个程度就不算插话
    echo_env: float = 0.45              # 回声包络相关阈值（实测纯回声中位 0.50）
    interrupt_fade: float = 0.4          # 被打断时淡出的秒数（不硬切）
    vad_threshold: float = 0.008        # 麦克风发声阈值（回声闸要用）
    speak_first: bool = False           # 默认**不**主动开口（见下面 start() 的说明）
    user_name: str = "老大"              # 它怎么称呼你
    seed: int = 42
    history_mode: str = "auto"          # 记忆进提示词的方式（auto/facts/quote/narrate）


class Dialogue:
    """管一场对话。

    用法（main.py 的主循环）：

        d = Dialogue(backend, memory, player=player, on_sentence=show,
                   on_speak=mouth, on_state=state)
        d.start()
        while True:
            pcm, voiced, rms = mic.read(timeout=0.5)
            d.feed(pcm, voiced, rms)
    """

    def __init__(self, backend, memory=None, *, player=None, config=None,
                 reference=None, asr=None,
                 voice_id: str = "", voice_path: str = "",
                 on_text=None, on_sentence=None, on_speak=None, on_state=None,
                 on_diag=None):
        self.backend = backend
        self.memory = memory
        self.player = player
        self.cfg = config or DialogueConfig()
        self.reference = reference
        self.asr = asr
        self.on_text = on_text
        self.on_sentence = on_sentence
        self.on_speak = on_speak
        self.on_state = on_state
        self.on_diag = on_diag
        self.phase = TurnPhase.IDLE
        self.speaking = False
        self.assembler = UtteranceAssembler(max_chars=self.cfg.max_turn_chars,
                                            max_sentences=self.cfg.max_sentences)
        self.echo = EchoDetector(corr_thresh=self.cfg.echo_corr,
                                 env_thresh=self.cfg.echo_env)
        self._session_ready = False
        self._last_voice = 0.0
        self._allow_until = 0.0
        self._turn_allowed = False     # 本轮是否有权出声（起声时判一次，锁到本轮结束）
        self._forced = False
        # 这一轮到底有没有真的出声。
        # 用户报的现象是「有字没声」：气泡上有字，喇叭没声。根因是 Haru 的
        # 帧结构「先出文字帧（带静音）、后出字音帧」，再叠加播放器 ~0.8s 的
        # 抖动缓冲，她开口后有大约 1.5s 是「有字没声」的窗口；这个窗口里
        # 用户的说话（或任何大信号）被判成插话 -> 打断这一轮 -> 文字留在
        # 气泡里、声音一次都没响过（而且会一轮接一轮地循环）。
        # 所以：没出声的轮次不打断；文字也等出声了再上气泡。
        self._turn_audible = False        # 这一轮的声音**真的播出去过**（用户听见了）
        self._turn_speaker_audible = False  # 同上（诊断用）
        self._turn_voice_frames = 0        # 模型侧产出了几个有声帧（诊断用）
        self._turn_peak_level = 0.0         # 这一轮模型音频的最高电平（诊断用）
        self._turn_frames: list[tuple] = []  # 这一轮每帧的 (token, text, rms)（诊断用）
        self._turn_text_chars = 0          # 这一轮模型说了几个字（诊断用）
        self._turn_parrot = False            # 这一轮是不是在照抄提示词（背角色卡）
        self._prompt_text = ""               # 当前会话的提示词（判「照抄」用）
        # 回声闸的**比对基准**：一般等于当前提示词；「照说这一句」时改成
        # 去掉台词本身的角色卡（见 _line_basis）。
        self._echo_basis = ""
        self._turn_id = 0                  # 轮次编号（打给播放器当标签）
        self.silent_turns = 0             # 「只有文字没有声音」的轮次数（诊断）
        self._barge_wait = 0              # 这一轮里被「等首个音」压住的插话帧数
        self._hold_sentences: list[str] = []   # 还没出声，先攒着的整句
        self._hold_text = ""                   # 还没出声，先攒着的实时气泡文本
        self._silence_run = 0          # 连续「没有语音 token」的帧数
        self._barge_run = 0            # 连续「像真插话」的帧数
        self._turns = 0
        self._muted_frames = 0         # 本轮被压成静音的帧数（诊断用）
        self._turn_started = 0.0        # 这一轮是什么时候开始的（算最长时长用）
        self._last_rebuild = time.monotonic()
        self._next_frame_at = None
        self._kind = "user_talk"
        self._stop = False
        self.interrupts = 0        # 被插话打断的次数（诊断）
        self.infer_ms = 0.0         # 最近一帧的推理耗时（ms）
        self.infer_avg = 0.0
        self.infer_max = 0.0
        self._infer_n = 0
        self._infer_sum = 0.0
        self.mic_lag = 0.0         # 麦克风帧从采集到进模型的滞后（ms）
        self.loop_ms = 0.0          # 主循环一圈的耗时（ms）
        self.pace_wait_ms = 0.0     # 其中花在等节拍上的时间
        self._last_feed = 0.0
        # 换角色是 HTTP 线程发起的，但**会话只能在主线程重建**：
        # v3.3 实际崩过一次——HTTP 线程 open() 完还没 start()，
        # 主循环的 step() 就撞上「call start() first」，整个后端带崩。
        self._lock = threading.RLock()
        self._pending_persona: str | None = None
        self._pending_voice: tuple | None = None
        # 当前生效的音色（用于判断「音色是不是真的变了」——
        # 只换形象/只换性格时不该重建会话）
        self.voice_id = voice_id
        self.voice_path = voice_path
        self.last_allowed = True             # 诊断用：本帧有没有被静音

    # ---------------------------------------------------------- 提示词
    def _facts(self) -> str:
        return self.memory.facts_block() if self.memory else ""

    def _history(self) -> str:
        return self.memory.history_block() if self.memory else ""

    def _history_mode(self) -> str:
        """这次会话的记忆注入策略。

        122B（llama / vllm 后端）是 base 模型：把对话原话放进提示词，
        它会逐字抄出来（实测三轮，见 pet/card.py 的 HISTORY_MODE_* 注释）。
        所以 122B 只给事实卡，不给原话。

        4B（torch 后端）实测能跟着对话走，记忆照常给。
        """
        mode = (self.cfg.history_mode or "auto").lower()
        if mode != "auto":
            return mode
        name = getattr(self.backend, "name", "")
        if name in ("llama", "vllm"):
            return HISTORY_MODE_FACTS
        return HISTORY_MODE_QUOTE

    def _chat_prompt(self) -> str:
        return build_system_prompt(
            "user_talk", "老大就在旁边，随便聊点什么",
            persona=self.cfg.persona, facts=self._facts(), history=self._history(),
            other_name=self.cfg.user_name, history_mode=self._history_mode())

    def _card_basis(self) -> str:
        """回声闸的比对基准：**只有角色卡**，不含事实卡、不含历史原话。

        为什么不能拿整份提示词当基准：
        1. 「照说这一句」路径（/say、MCP haru_say）会把台词原文写进情境，
           模型把它说出来必然命中 >= 6 个字的公共子串 -> 整轮作废。
        2. 事实卡也是提示词的一部分。她正常提到「老大明天要去北京出差」，
           照样命中 >= 6 字 -> 一轮被当成「背角色卡」丢弃（用户只看到没反应）。
        所以基准只留**人设那几段**：背角色卡照样抓，其它一律放过。
        """
        try:
            return build_system_prompt(
                "user_talk", "老大就在旁边，随便聊点什么",
                persona=self.cfg.persona, facts="", history="",
                other_name=self.cfg.user_name, history_mode=self._history_mode())
        except Exception as exc:
            # 兜底别再静默吞异常：上一次就是这里把一个 TypeError 藏了三天，
            # 表现成「基准退化成整份提示词」，回声闸又开始误杀。
            self._diag(f"回声闸基准构建失败（沿用当前提示词）：{exc}")
            return self._prompt_text

    def _line_basis(self, line: str) -> str:
        """「照说这一句」时的回声闸比对基准：角色卡本体，但**不含台词**。

        实测事故（2026-12-07）：MCP 让团团伙说「老大我在呢，天亮了」，
        整轮被回声闸判成「照抄提示词」而作废（静音、不写记忆、不上气泡）。
        根因是 _line_prompt 把台词原文写进了情境，于是模型把它说出来时
        必然命中 >= 6 个字的公共子串。

        修法：这条路径只用**去掉台词后的角色卡**做比对基准——
        台词照说不算命中，背角色卡照旧抓。
        """
        line = (line or "").strip()
        if not line:
            return self._prompt_text
        try:
            basis = build_line_prompt(line, persona=self.cfg.persona, facts="",
                                     history="", other_name=self.cfg.user_name)
        except Exception:
            return self._prompt_text
        for form in ("\u300c%s\u300d" % line, line):
            basis = basis.replace(form, "")
        return basis

    def _line_prompt(self, line: str) -> str:
        """「照说这一句」的提示。

        这条路径不走对话历史（她要说的就是指定那一句），
        但事实卡照给——事实是设定，不是「她刚说过的话」。
        """
        return build_line_prompt(line, persona=self.cfg.persona,
                                 facts=self._facts(), history="",
                                 other_name=self.cfg.user_name)

    # ---------------------------------------------------------- 会话
    def start(self):
        """建会话并跑完开场预热。"""
        prompt = self._chat_prompt()
        self._prompt_text = prompt
        self._echo_basis = self._card_basis()
        self.backend.open(prompt, reference=self.reference,
                          speak_first=self.cfg.speak_first)
        self._session_ready = True
        self._last_rebuild = time.monotonic()
        # 默认 speak_first=False：让它等老大先开口。
        #
        # 实测（scripts/exp_card.py）：speak_first=True 时模型是「主动开口」，
        # 没有可接的话就只能拿自我介绍开场，于是把角色卡逐字背出来——
        #     「团团软乎乎的，慢半拍」「脑袋很清醒，听得懂」……
        # 同一个模型、同一张卡，关掉主动开口就变成正常接话：
        #     「老大，你刚才说什么？不是，老大，刚才你说什么？」
        # 想让它先开口就加 --speak-first，但要接受它可能先背一段自我介绍。
        self._allow_until = time.monotonic() + 12.0
        frame = self.backend.start()
        self._handle(frame)
        return frame

    def stop(self) -> None:
        self._stop = True
        try:
            self.backend.close()
        except Exception:
            pass
        self._session_ready = False

    def _rebuild(self, prompt: str, *, speak_first: bool, echo_basis: str | None = None):
        """重建会话（带记忆）。软重建：不丢上下文，只刷新记忆。

        返回新会话的第一帧。**必须 start() 之后才能 step()**：
        Haru 的 DuplexSession.step() 在没 start() 过时会抛
        `RuntimeError: call start() first`。v3 的软重建只 open() 不 start()，
        于是静置 5 分钟（idle_rebuild_seconds）或聊满 12 轮触发重建后，
        下一帧直接把整个后端带崩——桌宠会「说着说着就没了」。
        """
        old_session = getattr(self.backend, "_session", None)
        try:
            self.backend.open(prompt, reference=self.reference, speak_first=speak_first)
            self._prompt_text = prompt
            self._echo_basis = prompt if echo_basis is None else echo_basis
        except Exception as exc:
            # v3.3：以前这里把异常吞掉，换角色失败时后端直接崩；
            # 现在报错 + 把旧会话换回去，至少还能继续说话。
            self._diag(f"重建会话失败（沿用旧会话）：{exc}")
            try:
                self.backend._session = old_session
            except Exception:
                pass
            return None
        self._reset_turn()
        self._last_rebuild = time.monotonic()
        self._turns = 0
        try:
            return self.backend.start()
        except Exception as exc:
            # 会话开了但没 start()，下一帧 step() 会抛 "call start() first"
            # 把整个后端带崩（v3.3 实际发生过一次）。这里退回旧会话。
            self._diag(f"重建后启动失败（沿用旧会话）：{exc}")
            try:
                self.backend._session = old_session
            except Exception:
                pass
            return None

    def soft_rebuild(self, *, speak_first: bool = True) -> None:
        """把最新记忆灌回活会话。"""
        if not self._session_ready:
            return
        frame = self._rebuild(self._chat_prompt(), speak_first=speak_first,
                             echo_basis=self._card_basis())
        if frame is not None:
            self._handle(frame)      # 新会话的第一帧也要过一遍门控

    def _reset_turn(self) -> None:
        self.assembler.reset()
        self.speaking = False
        self._turn_started = 0.0
        self._silence_run = 0
        self._barge_run = 0
        self._barge_wait = 0
        self._turn_allowed = False
        self._muted_frames = 0
        self._forced = False
        self._turn_audible = False
        self._turn_speaker_audible = False
        self._turn_voice_frames = 0
        self._hold_sentences = []
        self._hold_text = ""
        self._turn_parrot = False

    # ---------------------------------------------------------- 主循环
    def feed(self, pcm, voiced: bool, rms: float = 0.0, t: float | None = None):
        """喂一帧麦克风音频（133ms），推进一次模型。

        t 是这一帧的采集时刻（time.monotonic），回声检测用它和播放器
        已播出的波形对齐；没有也不影响功能，只是回声判定退回电平。
        """
        if not self._session_ready:
            return None
        now = time.monotonic()
        if voiced:
            # 回声闸：它正在说话时，麦克风很可能把它的声音收了进去（输出输入同一个
            # USB 声卡，喇叭离麦又近）。不挡住的话它会**自己把自己打断**——
            # 正是用户报的那个「话说一半就断」。这里两道闸：
            #   1) 相关性：这段麦克风信号是不是就是自己刚播出去的那段（pet/echo.py）
            #   2) 电平：必须明显超过阈值×echo_guard 才可能是真人插话
            if self.speaking and self.cfg.echo_guard > 1.0:
                if self._is_echo(pcm, t):
                    voiced = False
                elif rms < self.cfg.vad_threshold * self.cfg.echo_guard:
                    voiced = False
            if voiced:
                self._last_voice = now
                self._allow_until = now + self.cfg.voice_window
                if self.speaking:
                    # v3.3 修 bug：插话计数只在「它正在说话」时累加。
                    # 原来不管它说不说话都在累加，等它一开口，计数器早就满了，
                    # 下一个有声的帧直接把它自己打断——用户说的「抽风」。
                    #
                    # v3.4 再加一道：**这一轮还没出声就不打断**。
                    # 她开口后有 ~1.5s 是「气泡有字、喇叭没声」的窗口，
                    # 在这个窗口里打断 = 文字留着、声音一次没响 = 用户报的
                    # 「她有的时候说的话没有声音」。等她出声之后再插话照旧生效。
                    can_interrupt = ((not self.cfg.require_audible)
                                    or self._turn_audible)
                    if (not can_interrupt
                            and (now - self._turn_started) > self.cfg.barge_wait_seconds):
                        # 等太久了（这一轮可能真的没声音）：放开打断，
                        # 别让用户一直插不进去。
                        can_interrupt = True
                    if can_interrupt:
                        self._barge_run += 1
                        if (self.cfg.barge_in
                                and self._barge_run >= max(1, self.cfg.barge_frames)):
                            self._interrupt(rms=rms, pcm=pcm, t=t)
                    else:
                        self._barge_run = 0
                        if self._barge_wait == 0:
                            self._diag("插话等待首个音：这一轮还没出声，先让她把话说完")
                        self._barge_wait += 1
                else:
                    self._barge_run = 0
            else:
                self._barge_run = 0
        else:
            self._barge_run = 0

        if t is not None:
            self.mic_lag = (now - t) * 1000.0
        t_infer = time.monotonic()
        if self._last_feed:
            self.loop_ms = (t_infer - self._last_feed) * 1000.0
        self._last_feed = t_infer
        frame = self.backend.step(pcm)
        dt = (time.monotonic() - t_infer) * 1000.0
        self.infer_ms = dt
        self._infer_sum += dt
        self._infer_n += 1
        self.infer_avg = self._infer_sum / max(1, self._infer_n)
        self.infer_max = max(self.infer_max, dt)
        self._handle(frame)
        return frame

    def _is_echo(self, pcm, t) -> bool:
        """这段麦克风信号是不是它自己的回声（相关性判定）。"""
        if self.player is None or pcm is None or t is None:
            return False
        try:
            out, t0 = self.player.recent_output(t - 1.0, t + 0.2)
        except Exception:
            return False
        if out is None or t0 is None:
            return False
        try:
            info = self.echo.analyze(pcm, t, out, t0)
        except Exception:
            return False
        return bool(info.get("echo"))

    def _looks_like_prompt_echo(self, text: str) -> str:
        """这句话是不是在照抄提示词（角色卡/事实卡）。返回命中的片段。

        实测事故（2026-12-07）：清掉记忆里的胡话之后，122B 改成背角色卡——
        「团团我是老大 我是老大的小伙伴我是团团的」，一口气 93 字。
        base 模型的通病：提示词里有什么，它就顺着说什么。

        判据：这一轮的文字和提示词有 >= 6 个字的公共子串。
        正常话最多命中 2 个字（「老大」），背卡片能命中 7 个（「是老大的小伙伴」）。
        """
        basis = self._echo_basis or self._prompt_text
        if not text or not basis:
            return ""
        a = "".join(ch for ch in text if ch not in _PROMPT_ECHO_PUNCT)
        if len(a) < 6:
            return ""
        b = "".join(ch for ch in basis if ch not in _PROMPT_ECHO_PUNCT)
        hit = longest_common_substring(a, b)
        if len(hit) >= 6:
            return hit
        return ""

    def _handle(self, frame, *, pace: bool = True) -> None:
        """处理一帧：起声判定 -> 放行 -> 推音频 -> 攒文本 -> 收尾。"""
        if frame is None:
            return
        now = time.monotonic()
        speech = self._is_speech(frame)

        if speech:
            self._silence_run = 0
        else:
            self._silence_run += 1

        # --- 起声判定：只在「模型从沉默进入语音」这一刻判一次。
        #     判完就锁住，句中的停顿不会把权限清掉（v3 的腰斩元凶）。
        if speech and not self.speaking:
            allow = self._forced or (now <= self._allow_until)
            self._turn_allowed = allow
            if allow:
                self.speaking = True
                self._turn_started = now
                self.assembler.reset()
                self._muted_frames = 0
                self._barge_run = 0      # 新的一轮，插话计数从头数
                self._barge_wait = 0
                self._turn_id += 1               # 新的一轮，换个标签
                self._turn_audible = False        # 这一轮还没出声
                self._turn_speaker_audible = False
                self._turn_voice_frames = 0
                self._turn_peak_level = 0.0
                self._turn_frames = []
                self._turn_text_chars = 0
                self._hold_sentences = []
                self._hold_text = ""
                if self.player is not None:
                    try:
                        self.player.fade_in()   # 上一轮被打断时淡出过
                    except Exception:
                        pass
                self._set_phase(TurnPhase.SPEAKING)
                self._emit_speak("start")
            else:
                self._muted_frames += 1     # 这一整段话都压成静音

        # --- 本轮是否放行（一旦 True 就锁到本轮结束）
        allowed = self._turn_allowed and self.speaking
        self.last_allowed = allowed          # 诊断用：本帧有没有被静音

        # --- 文本先收字（后面「没字就不放声」要用）
        text = getattr(frame, "text", "") or ""
        if text and allowed:
            self._turn_text_chars += len(text)

        # --- 音频
        pcm = None
        try:
            pcm = self.backend.gate.pcm(frame)
        except Exception:
            pcm = getattr(frame, "audio", None)
        level = 0.0
        if pcm is not None:
            try:
                import numpy as np
                level = float(np.sqrt(np.mean(
                    np.asarray(pcm, dtype=np.float32) ** 2)))
            except Exception:
                level = 0.0
        # 模型侧电平（不受下面的静音决定影响）：诊断「模型有没有出声」用
        model_level = level
        if pcm is not None and self.player is not None:
            # **没出字就不放声**。
            # 实测 122B（IQ2_S）状态跑偏时会吐「没有字的长音」——
            # 9.6kHz 的削顶噪音，每轮 2.7 秒、一轮接一轮，用户听到的就是
            # 「回啸」。既然一个字都没有，这段声音就不该出喇叭：
            # 等她真的开口（第一个字到达）再放声。
            mute_now = (not allowed) or getattr(self.player, "muted", False)
            if self._turn_parrot:
                mute_now = True          # 照抄提示词的那一轮：一帧声音都不放
            if self._turn_text_chars == 0:
                mute_now = True
            if mute_now:
                import numpy as np
                pcm = np.zeros_like(pcm)
                level = 0.0
            # 每帧打上「属于哪一轮」的标签：喇叭播出这一帧时，
            # 对话主管才知道「这一轮的声音真的出去了」。
            self.player.push(pcm, tag=self._turn_id)
        # 模型侧：这一帧有没有字音（诊断用）
        if model_level > self.cfg.audible_rms:
            self._turn_voice_frames += 1
        if model_level > self._turn_peak_level:
            self._turn_peak_level = model_level
        try:
            self._turn_frames.append((getattr(frame, "token", None),
                                       (getattr(frame, "text", "") or "")[:12],
                                       round(level, 5)))
            if len(self._turn_frames) > 120:
                del self._turn_frames[:60]
        except Exception:
            pass
        # 喇叭侧：**这一轮**的声音有没有真的播出去。
        # 播放器有 ~0.8s 的抖动缓冲，「模型出帧」不等于「用户听见」；
        # 「用户到底听见没有」只有这里说了算——
        # 它同时决定「能不能打断」（没听见就没什么可打断的）。
        if self.player is not None:
            try:
                if (getattr(self.player, "played_tag", None) == self._turn_id
                        and float(getattr(self.player, "played_out_rms", 0.0))
                        > self.cfg.audible_rms):
                    self._turn_audible = True
                    self._turn_speaker_audible = True
            except Exception:
                pass
        elif level > self.cfg.audible_rms:
            # 没有播放器（自检/单元测试）：按模型产出的有声帧算
            self._turn_audible = True
            self._turn_speaker_audible = True
        # 每帧把真实音量推给桌宠：嘴型跟着声音走，而不是自顾自地闪
        if allowed and self.speaking:
            self._emit_speak("frame", level=level)

        # --- 文本
        # 文字**等声音一起出现**：她开口后有 ~1.5s 是「有字没声」的窗口
        # （先文字帧后字音帧 + 播放器 0.8s 抖动缓冲），这段时间里如果被打断，
        # 气泡上的字就永远没有对应的声音——用户报的就是这个。
        # 所以这一轮还没出声时，文字先攒着，等出声了再一次性放给气泡。
        text = getattr(frame, "text", "") or ""
        if text and allowed:
            for s in self.assembler.feed(text):
                self._hold_sentences.append(s)
            # 照抄提示词（背角色卡）：这一轮从现在起不要了。
            hit = self._looks_like_prompt_echo(self.assembler.current)
            if hit:
                self._turn_parrot = True
                self._diag(f"这一轮在照抄提示词（命中「{hit}」），整轮作废")
                try:
                    if self.player is not None:
                        self.player.fade_out(0.12)
                except Exception:
                    pass
                self._hold_sentences = []
                self._hold_text = ""
                return
            if self._turn_audible:
                self._flush_held()          # 已经出声：文字实时上气泡
                self._emit_text(self.assembler.current)
            else:
                self._hold_text = self.assembler.current
        elif allowed and self._turn_audible and self._hold_sentences:
            # 这一轮刚出声（这一帧没有新文字）：把之前攒着的句子放出去
            self._flush_held()
            self._emit_text(self.assembler.current)
        elif self.speaking and not allowed:
            self._muted_frames += 1

        # --- 模型跑飞：有声音但一个��都没说。
        #     实测 122B 的 IQ2_S 会这样（听起来就是「回啸」：一直响但没有词），
        #     最多能响满 30 秒硬闸。说满 ~2.7 秒还没有字，直接收掉，
        #     并把这一段播出去的波形落盘（要靠波形分辨是长音还是重复）。
        if (self.speaking and self._turn_text_chars == 0
                and self._turn_voice_frames >= 20):
            self._dump_played("degenerate")
            self._end_turn(reason="只有声音没有字（模型跑飞）")
            return

        # --- 轮次结束：连续静音足够久（语音 token 层面，不是文字层面）
        #     v3.3 之前这里是 75 帧（10 秒）：Haru-4B 是纯 base model，
        #     自己说个没完，常常凑不满 10 秒真静音 -> 一轮永远不结束 ->
        #     她一直霸着话轮，你插话她也不停（用户报「对我说话没反应」）。
        #     现在 25 帧（3.3s）就让出话轮；再加一道硬闸：最长 30 秒必须收。
        if self.speaking:
            if self._silence_run >= self.cfg.turn_gap_frames:
                self._end_turn(reason=f"静音 {self._silence_run} 帧")
            elif (self.cfg.max_turn_seconds > 0 and self._turn_started
                  and now - self._turn_started > self.cfg.max_turn_seconds):
                self._end_turn(reason=f"说满 {now - self._turn_started:.0f}s")

        if pace:
            self._pace()

    def _is_speech(self, frame) -> bool:
        """这一帧是不是真在出声。

        必须用**音频能量**判，不能用文字 token：实测 Haru 的 pad token 帧里
        有 4~5 帧是满能量的真字音（详见 pet/player.py 的 SpeechGate 注释）。
        按 token 判的话，模型每句话最后那几帧会被当成「静音」，轮次计数和
        放行权限都会在句子中间跳变——用户听到的就是「话说到一半被掐断」。
        """
        gate = getattr(self.backend, "gate", None)
        if gate is not None and hasattr(gate, "is_speech"):
            try:
                return bool(gate.is_speech(frame))
            except Exception:
                pass
        token = getattr(frame, "token", None)
        if token is None:
            return bool(getattr(frame, "text", ""))
        silent = getattr(self.backend, "silent_tokens", ())
        try:
            return int(token) not in silent
        except Exception:
            return True

    def _pace(self) -> None:
        """按**队列深度**节拍：队列比目标深才等，浅了立刻产帧。

        v3 是严格按音频时钟节拍（每 133ms 产一帧），队列深度几乎是 0。
        推理只要比实时慢（GPU 被别的进程占着时实测慢好几倍），播放器的
        回调就没音频可放，只能填静音插进话中间——用户听到的就是「磕磕绊绊」。
        实测一轮对话下来播放空转 81 次。

        现在队列维持 target_queue 帧（默认 6 帧 ≈ 0.8s）：
          - 队列比目标深 -> 产得太快，等节拍，别让延迟越积越多；
          - 队列比目标浅 -> 推理跟不上或刚起播，马上产帧把深度补上。
        推理的抖动被缓冲吸收，播放端不断流。
        """
        target = self._next_frame_at
        now = time.monotonic()
        if target is None:
            target = now
        depth = self.player.qsize() if self.player is not None else 0
        limit = max(1, int(self.cfg.target_queue))
        if depth < limit:
            # 队列浅：不等，把这帧尽快算出来填深度
            self._next_frame_at = now
            return
        wait = target - now
        if wait > 0:
            time.sleep(wait)
            self.pace_wait_ms = wait * 1000.0
            now = time.monotonic()
        self._next_frame_at = target + FRAME_SEC
        if self._next_frame_at < now:
            # 推理跟不上就别硬撑，重新对齐（宁可声音晚一点也不砍字）
            self._next_frame_at = now

    # ---------------------------------------------------------- 收尾
    def _flush_held(self) -> None:
        """把攒着的整句放给气泡（这一轮已经出声，文字和声音一起出现）。"""
        if not self._hold_sentences:
            return
        for s in self._hold_sentences:
            self._emit_sentence(s)
        self._hold_sentences = []

    def _dump_played(self, tag: str) -> None:
        """把这一轮真正播出去的波形落盘（分析「回啸」用）。"""
        if self.player is None:
            return
        try:
            folder = ROOT / "models" / ".haru_llama" / "playback"
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / ("play_%s_%04d.wav" % (tag, self._turns))
            if getattr(self.player, "dump_recent", None) is not None:
                if self.player.dump_recent(str(path)):
                    self._diag(f"已落盘播放波形 {path.name}")
        except Exception:
            pass

    def _dump_frames(self, tag: str) -> None:
        """把这一轮模型吐的每一帧（token / 字 / 电平）落盘。

        「有字没声」要分清三种情况，光看日志不够：
        - 模型这轮只出字不出声（音频头静默）
        - 模型出字也出声，但被播放环节吞了
        - 字其实是「她准备说的话」，声音在后面的帧才来
        帧结构一落盘，这三种一眼就能分清。
        """
        try:
            folder = ROOT / "models" / ".haru_llama" / "playback"
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / ("frames_%s_%04d.txt" % (tag, self._turns))
            lines = ["# idx token text rms"]
            for i, (tok, txt, rms) in enumerate(self._turn_frames):
                lines.append("%3d  %-8s  %-14s  %.5f" % (i, tok, txt or "-", rms))
            path.write_text("\n".join(lines), encoding="utf-8")
            self._diag(f"已落盘帧结构 {path.name}（{len(self._turn_frames)} 帧）")
        except Exception:
            pass

    def _drop_held(self, why: str) -> None:
        """这一轮没出声：这些字从来没被说出来，气泡里不能留（否则就是「有字没声」）。

        但要分清两种「没出声」：
        - 模型侧有声帧（_turn_voice_frames > 0）-> 声音是有的，只是没播出去
          （静音开关/设备/队列），这种**保留文字**：内容是真的，
          而且用户能在日志里看到「声音没播出来」这条线索。
        - 模型侧一个有声帧都没有 -> 模型这轮就没说话，文字丢掉。
        """
        n = len(self._hold_text or "") + sum(len(s) for s in self._hold_sentences)
        model_had_voice = self._turn_voice_frames > 0
        self._hold_sentences = []
        self._hold_text = ""
        if n and not model_had_voice:
            self.silent_turns += 1
            self._dump_frames("silent")
            self._diag(f"这一轮只有文字没有声音（{n} 字，模型有声帧 0、"
                       f"峰值 {self._turn_peak_level:.4f}），气泡不显示：{why}")
        elif n:
            self.silent_turns += 1
            self._diag(f"这一轮模型有声音但没播出去（{n} 字，有声帧 "
                       f"{self._turn_voice_frames}、峰值 {self._turn_peak_level:.4f}），"
                       f"检查是不是静音了：{why}")

    def _end_turn(self, reason: str = "") -> None:
        tail = self.assembler.finish()
        if tail:
            self._hold_sentences.append(tail)
        full = self.assembler.current.strip()
        if self._turn_parrot:
            self._drop_held("这一轮在照抄提示词")
            full = ""
        elif self._turn_audible:
            self._flush_held()
            self._emit_text(full)
        else:
            self._drop_held("这一轮没有出声")
        if full and self.memory is not None:
            try:
                self.memory.append("pet", full)
            except Exception:
                pass
        self.speaking = False
        self._turn_allowed = False
        self._silence_run = 0
        self._barge_run = 0
        self._turns += 1
        self._emit_speak("end")
        self._set_phase(TurnPhase.IDLE)
        self._diag(f"一轮说完（{reason or '结束'}）：{len(self.assembler.current)} 字")
        self._maybe_soft_rebuild()

    def _interrupt(self, rms: float = 0.0, pcm: Any = None, t: float | None = None) -> None:
        """用户插话：把正在播的声音**淡出**掉，这一轮作废。

        v3 是直接 player.clear()，一刀切在半个字上，听感是「咔」一下断掉。
        用户说的「磕磕绊绊、抽风」有一半来自这里。现在先淡出 ~0.4s
        再清队列：断音不刺耳，下一轮开口再淡回来。
        """
        if not self.speaking:
            return
        self.assembler.interrupt()
        self.interrupts += 1
        if self._turn_parrot:
            self._drop_held("这一轮在照抄提示词")
        elif self._turn_audible:
            self._flush_held()          # 说过的字留在气泡里
        else:
            self._drop_held("还没出声就被打断")
        if self.player is not None:
            try:
                self.player.fade_out(self.cfg.interrupt_fade)
            except Exception:
                pass
        self.speaking = False
        self._turn_allowed = False
        self._silence_run = 0
        self._barge_run = 0
        self._emit_speak("end")
        self._set_phase(TurnPhase.INTERRUPTED)
        e = self.echo.last
        # out = 同一时间窗里她自己的播放电平。
        # mic 尖峰时 out 也高 -> 大概率是自己播出去的声音被收回来了（回声）；
        # out 很低但 mic 很高 -> 真的是人在说话。
        self._diag(f"被打断：rms={rms:.4f} 出声={e.get('out')} corr={e.get('corr')} "
                   f"env={e.get('env')} lag={e.get('lag_ms')}ms "
                   f"residual={e.get('residual')} echo={e.get('echo')} | "
                   f"这轮出声过={self._turn_audible} 喇叭出声过={self._turn_speaker_audible} "
                   f"字音帧={self._turn_voice_frames}")
        try:
            self._dump_echo_case(pcm, t, rms)
        except Exception:
            pass

    def _dump_echo_case(self, pcm, t, rms) -> None:
        """把这次打断的原始材料落盘（麦克风那一帧 + 同一时间窗的播放波形）。

        离线分析用：回声判据到底该怎么算，光看相关系数不够，得看原始波形。
        """
        if pcm is None or t is None or self.player is None:
            return
        try:
            out, t0 = self.player.recent_output(t - 1.0, t + 0.2)
        except Exception:
            return
        if out is None or t0 is None:
            return
        try:
            import numpy as np
            folder = ROOT / "models" / ".haru_llama" / "echo_cases"
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / ("case_%04d.npz" % self.interrupts)
            np.savez(path, mic=np.asarray(pcm, dtype=np.float32),
                     out=np.asarray(out, dtype=np.float32),
                     t_mic=float(t), out_t0=float(t0), rms=float(rms))
        except Exception:
            pass

    def _maybe_soft_rebuild(self) -> None:
        """轮数够多或空闲太久 -> 软重建，把记忆灌回活会话。"""
        now = time.monotonic()
        due = (self._turns >= self.cfg.soft_rebuild_turns
               or (now - self._last_rebuild) > self.cfg.idle_rebuild_seconds)
        if due and self._session_ready:
            try:
                self.soft_rebuild(speak_first=False)
            except Exception:
                pass

    # ---------------------------------------------------------- 外部说话
    def say(self, text: str, kind: str = "agent_say") -> None:
        """外部（MCP agent / /say）让团团伙说一句话。

        Haru 的角色卡在会话建立后固定，没法在活会话里插一句指定台词，
        所以这里开一个「照说」短会话：把台词写进情境让模型原样说，
        说完再把聊天会话（带记忆）接回去。
        """
        text = (text or "").strip()
        if not text:
            return
        self._interrupt()
        self._kind = kind
        old_gap = self.cfg.turn_gap_frames
        try:
            frame = self._rebuild(self._line_prompt(text), speak_first=True,
                                 echo_basis=self._line_basis(text))
            self._forced = True
            self._allow_until = time.monotonic() + 30.0
            # 这一句不用等 6 秒静音才收尾，1.6 秒就够了
            self.cfg.turn_gap_frames = 12
            if frame is None:
                return
            deadline = time.monotonic() + 30.0
            said = False
            while True:
                self._handle(frame, pace=False)   # 照说模式自己控节拍
                if self.speaking:
                    said = True
                elif said:
                    break                     # 这一句说完了
                if getattr(frame, "done", False) or time.monotonic() > deadline:
                    break
                time.sleep(FRAME_SEC)
                frame = self.backend.step(self._silence())
        except Exception:
            pass
        finally:
            self.cfg.turn_gap_frames = old_gap
            try:
                if self.memory is not None and self.speaking:
                    self.memory.append("pet", self.assembler.current)
            except Exception:
                pass
            try:
                self._rebuild(self._chat_prompt(), speak_first=False,
                             echo_basis=self._card_basis())
            except Exception:
                pass
            # 回到聊天会话：同样要把第一帧跑掉，否则下一次 step() 会炸

    @staticmethod
    def _silence():
        try:
            import numpy as np
            return np.zeros(FRAME_SAMPLES, dtype=np.float32)
        except Exception:
            return None

    def set_character(self, *, persona: str | None = None,
                    voice_path: str | None = None,
                    voice_id: str | None = None) -> dict:
        """线程安全地排队一次「换人设 / 换音色」。

        只排队，不在这里重建会话——重建必须回到主线程（见 apply_pending）。
        """
        with self._lock:
            applied: dict = {}
            if persona and persona != self.cfg.persona:
                self._pending_persona = persona
                applied["persona"] = persona
            if voice_path and not self._voice_unchanged(voice_id, voice_path):
                self._pending_voice = (voice_id or "", voice_path)
                applied["voice"] = voice_id
        return applied

    def _voice_unchanged(self, voice_id, voice_path) -> bool:
        """音色是不是其实没变。

        选择页每次都把完整的 spec 发过来（带 voice_path），所以哪怕用户只点了
        「换个形象」，也会带着同一份参考音路径过来。参考音没变就不该重建
        会话——重建一次要几秒，而且会打断它正在说的话。
        """
        if not self.voice_id and not self.voice_path:
            return False
        if voice_id and self.voice_id and voice_id != self.voice_id:
            return False
        return voice_path == self.voice_path

    def has_pending(self) -> bool:
        with self._lock:
            return bool(self._pending_persona or self._pending_voice)

    def apply_pending(self) -> bool:
        """主线程调用：执行排队的换角色。

        必须由主线程执行：会话是**线程私有**的，HTTP 线程 open() 完还没 start()
        的那个窗口里，主循环的 step() 会撞上「call start() first」把后端带崩
        （v3.3 实际崩过一次）。
        """
        with self._lock:
            persona = self._pending_persona
            voice = self._pending_voice
            self._pending_persona = None
            self._pending_voice = None
        if not persona and not voice:
            return False
        if persona:
            self.cfg.persona = persona
        if voice:
            self.voice_id = voice[0]
            self.voice_path = voice[1]
            try:
                # 参考音是会话级缓存，换音色必须换路径并清缓存
                self.backend.reference_path = voice[1]
                self.backend._reference = None
            except Exception:
                pass
        try:
            self._rebuild(self._chat_prompt(), speak_first=False,
                         echo_basis=self._card_basis())
            self._diag(f"已换成 人设={persona or self.cfg.persona}"
                      f" 音色={voice[0] if voice else self.cfg.persona}")
            return True
        except Exception as exc:
            self._diag(f"换角色失败：{exc}")
            return False


    # ---------------------------------------------------------- 统计
    def stats(self) -> dict:
        """给 main.py 每秒打一行用的运行指标。"""
        q = 0
        if self.player is not None:
            try:
                q = self.player.qsize()
            except Exception:
                q = 0
        return {
            "phase": self.phase.value,
            "speaking": self.speaking,
            "interrupts": self.interrupts,
            "turn_audible": self._turn_audible,
            "silent_turns": self.silent_turns,
            "infer_ms": round(self.infer_ms, 1),
            "infer_avg": round(self.infer_avg, 1),
            "infer_max": round(self.infer_max, 1),
            "mic_lag": round(self.mic_lag, 1),
            "queue": q,
            "loop_ms": round(self.loop_ms, 1),
            "pace_wait": round(self.pace_wait_ms, 1),
        }

    # ---------------------------------------------------------- 回调
    def _emit_sentence(self, s: str) -> None:
        if self.on_sentence:
            try:
                self.on_sentence(s, self._kind)
            except Exception:
                pass

    def _emit_text(self, t: str) -> None:
        if self.on_text:
            try:
                self.on_text(t, self._kind)
            except Exception:
                pass

    def _emit_speak(self, what: str, level: float = 0.0) -> None:
        if self.on_speak:
            try:
                self.on_speak(what, level)
            except TypeError:
                try:                       # 兼容只收一个参数的旧回调
                    self.on_speak(what)
                except Exception:
                    pass
            except Exception:
                pass

    def _diag(self, msg: str) -> None:
        if self.on_diag:
            try:
                self.on_diag(msg)
            except Exception:
                pass

    def _set_phase(self, p: TurnPhase) -> None:
        self.phase = p
        if self.on_state:
            try:
                self.on_state(p.value)
            except Exception:
                pass


if __name__ == "__main__":
    d = Dialogue(backend=None, memory=None)
    print("phase:", d.phase, "speaking:", d.speaking)
