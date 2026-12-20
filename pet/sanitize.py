"""记忆净化：胡话不许进记忆，也不许从记忆里被端出来复读。

为什么需要它（真机事故，2026-12-07）

122B 是 base 模型：把一段胡话用「你回了一句「…」」的形式灌回提示词，
它会**逐字复读**。对照实验（scripts/exp_122b_prompt.py / exp_122b_history.py /
exp_122b_history2.py，同一模型、同一量化、同一参考音）：

    A 简单提示词 + eop0.0 + 先开口   -> "嗨，兄弟，我是你的桌面宠物团团。 你的"   正常
    B 简单提示词 + eop0.8 + 先开口   -> "你猜我是什么？ 猜对了，我给你奖励。"     正常
    C 角色卡+记忆 + eop0.8          -> " 你嗯哈哈哈哈哈哈你好我是你电脑里的小团团…"  复读胡话
    D 角色卡+记忆 + eop0.0          -> 同上，还是复读                              复读胡话
    E 角色卡 无记忆 + eop0.8        -> "老大你在说什么啊 我听着听着我好像有点听不太清啊" 正常
    F 角色卡 无记忆 + eop0.0        -> 同上，正常

结论：**胡话的唯一来源是记忆块**，跟量化（IQ2_S/NVFP4 都一样）、
跟 eop_bias、跟 speak_first 都无关。

闭环是这样的：
    模型跑飞 -> 输出「诋毁你好」「嘿嘿嘿嘿」-> pet/dialogue.py 原样写进 memory.jsonl
    -> 下一轮被读回来当上下文（你回了一句「…」）-> base 模型照抄 -> 更长的胡话
    -> 再写进记忆 -> 越滚越坏（实测 197 条全是胡话）。

本模块负责堵两头：
  1. 写入端（worth_remembering）：跑飞的、复读的、全是语气词的，都不记。
  2. 读取端（is_gibberish）：已经写进去的胡话，也不许再被端出来当上下文。

判定依据（纯规则，可解释，不依赖语义模型）：
  A. 同字连排 >= 4 次（「哈哈哈哈哈哈」「嗯嗯嗯嗯嗯」）
  B. 连续 >= 12 个汉字不打任何标点
  C. 相邻叠字占比 >= 50%（至少 4 个字：「啊我我我」）
  D. 不同汉字种类 / 总字数 < 0.34（满屏同几个字），至少 8 个字才算
  E. 全是语气词/笑声（「嗯」「嗯呵呵」「嘿嘿嘿」）
  F. 和最近说过的话几乎一样（复读）

注意：**不用「太短」当判据**。老大说「我叫张三」「任务完成」都很正常，
按长度一刀切会误杀（自检就是这么抓到的）。
"""

from __future__ import annotations

import string
from difflib import SequenceMatcher

CJK_PUNCT = "，。！？；：、,.!?;:~～…—－-（）()「」『』《》〈〉【】"
PUNCT = set(CJK_PUNCT) | set(string.punctuation) | {"\u3000", "\t", "\r", "\n"}

# 全是这些字 = 没说话（语气词、笑声、叹词）
FILLER_CHARS = set("嗯啊哦唔呃呵嘿嘻哈唉哎呦噢唔嘛呗啦咯哼哼嘿嘻呵呵嗯啊哦")

RUN_LIMIT = 4          # 同字连排上限
MAX_UNPUNCTUATED = 12  # 无标点连串上限
MAX_STUTTER = 0.5      # 叠字占比上限
MIN_STUTTER_CHARS = 4  # 叠字判定至少要有这么多个字
MIN_DIVERSITY = 0.34   # 字种占比下限（模型输出用）
MIN_DIVERSITY_CHARS = 8

# 真人说话的宽松阈值（给 ASR 转写的老大原话用）。
#
# 为什么模型和老大要分开：base 模型跑飞时最爱吐「一长串没有标点的汉字」，
# 12 字无标点就判胡话，对它是对的。但老大真人说话 + ASR 转写正好相反：
# 口语化，整句常常不带标点（「我明天要去北京出差记得提醒我买火车票」19 字），
# 用模型的阈值会把老大**正常说的话**全判成胡话、整条丢掉——
# 记忆链就断在这条规则上（记忆链上线后老大的话一条都存不进来）。
USER_MAX_UNPUNCTUATED = 30
USER_MIN_DIVERSITY = 0.22
LOOP_SIMILARITY = 0.8  # 和最近一句的相似度超过这个算复读
LOOP_FRAGMENT_LEN = 3    # 句尾连续两遍的片段，长度至少这个才算复读
LOOP_FRAGMENT_COUNT = 3  # 两字片段在整句里出现这么多次也算复读


def _han(text: str) -> str:
    """去掉标点，只留汉字/字母/数字。"""
    return "".join(ch for ch in text if ch not in PUNCT)


def longest_repeat(text: str) -> int:
    """同一个字符最长连续出现次数。"""
    best = run = 0
    prev = ""
    for ch in text:
        run = run + 1 if ch == prev else 1
        prev = ch
        if run > best:
            best = run
    return best


def longest_wo_punct(text: str) -> int:
    """最长的「纯汉字、无标点」连续片段长度。

    只数汉字：英文字母和数字会把句子断开（"我在做一个叫 Haru 的桌宠项目"
    里 "Haru" 前后各是一段汉字，不能算成 17 字无标点的胡话）。
    """
    best = run = 0
    for ch in text:
        if "\u4e00" <= ch <= "\u9fff":
            run += 1
            if run > best:
                best = run
        else:
            run = 0
    return best


def stutter_ratio(text: str) -> float:
    """相邻重复字占比：「你你你」「诋诋」这种。"""
    han = _han(text)
    if len(han) < MIN_STUTTER_CHARS:
        return 0.0
    dup = sum(1 for i in range(len(han) - 1) if han[i] == han[i + 1])
    return dup / max(1, len(han) - 1)


def is_filler_only(text: str) -> bool:
    """整句都是语气词/笑声 = 没说话。"""
    han = _han(text)
    if not han:
        return False
    return all(ch in FILLER_CHARS for ch in han)


def repeated_fragment(text: str) -> str:
    """同一句里有没有重复出现的片段（复读）。返回命中的片段，没有就空串。

    为什么必须单独加这条规则：现有规则是照着「哈哈哈哈哈哈」那种乱码设计的，
    但 base 模型复读时更常见的是**短句复读**——
        「老大你在吗老大你在吗」
        「老大老大老大你在吗老大」
        「我我在我在哎老大哎老大」
    这些句子：同字连排不到 4 次、无标点连串不到 12 字、叠字占比不高、字种也不低，
    现有规则**全都拦不住**，于是它们被原样写进记忆，再被读回提示词，
    模型再逐字复读——闭环就是这么滚起来的。
    真机实测（2026-12-07 13:20）：memory.jsonl 里 90 条全是这种，0 条老大说的。

    判据（四条都查）：
      1. 句首 4 个字里有重复的 2-gram（"老大老大…"）
      2. 句首和句尾的 2-gram 相同（"老大……老大"）
      3. 长度 >= 3 的片段在**句尾连续出现两遍**
      4. 长度为 2 的片段在整句里出现 >= 3 次
    """
    han = _han(text)
    n = len(han)
    if n < 4:
        return ""
    best = ""

    # 1) 句首 4 字里有重复的 2-gram
    head = han[:4]
    for i in range(len(head) - 1):
        sub = head[i:i + 2]
        if head.count(sub) >= 2:
            best = sub
            break

    # 2) 句首 == 句尾（2 字）
    if n >= 6 and han[:2] == han[-2:]:
        if len(han[:2]) > len(best):
            best = han[:2]

    # 3) 句尾两遍（长度 >= 3）
    for L in range(LOOP_FRAGMENT_LEN, n // 2 + 1):
        if han[n - 2 * L:n - L] == han[n - L:n]:
            if len(han[n - L:n]) > len(best):
                best = han[n - L:n]
            break

    # 4) 两字片段出现 >= 3 次
    counts: dict[str, int] = {}
    for i in range(n - 1):
        sub = han[i:i + 2]
        counts[sub] = counts.get(sub, 0) + 1
    for sub, c in counts.items():
        if c >= LOOP_FRAGMENT_COUNT and len(sub) > len(best):
            best = sub
    return best

# 简体里**不存在**的繁体专用字。
#
# 为什么需要它：base 档 faster-whisper 转出来的是**繁体**
# （实测「你怎么才来呀」-> 「你個操作你什麼才來呀」），
# 那些繁体句子进了记忆，她读到就跟着念（复读）。
# 现在的 ASR 档（medium）固定输出简体，所以记忆里出现繁体
# = 一定是识别错误的产物。
#
# 只收「简体里确实不用」的字。别把 后/里/表/工/同/交/情/几/么/发/干/钟
# 这些简体常用字放进来（它们在简体里另有正主，当繁体判会误杀正常句子）。
TRADITIONAL_ONLY = set(
    "丟亂亞來係倆倉個們側備傳債傷傾僅價億優儲兇兒內兩冊凈凍別刪則剛剝創劃劇劉動務勞勵"
    "勸勻匯區協卻厲參吶員唄問啞啟喚喪單喲嗎嗚嘆嘍嘗嘯噠嚇嚴囑國圍園圓圖團執報場塊墜墻"
    "壓壞壯壽夠夢夾奮媽學實寧寫寬寵將專對導層屬師帶幀幫幹幾庫廠廢廣張強彈彎後徑從復徹"
    "悅惡愛態慣慮憂憐憑憶應懶懷懸戰戲戶拋掃掛揚換揮搖搗搶摳撐撲擁擇擊擋擔據擠擬擴擺擾"
    "攏攔攝攢攤敗敘敵數斂斬斷時暢暫曉曬書會朧東柵條棄棧業極榮構樁樂標樣橋機橢橫檔檢檻"
    "欄權歐歡歲歷歸殘殺殼毀氣決沒沖況涼淺減測渾湊湯準溝溫滯滾滿漢漬漲漸潑潔潤潰濃濕濟"
    "濾瀏灘災為無煙煩熱燈燒燙營爭爺爾狀獎獨獲獻現環產畫異當疊瘋療癢癥發皺盜盡監盤眾睜"
    "瞇瞼碩確碼礎礦禮稅種稱穀積穩窩競筆節範篩簡簽糧約紅紋納純紙級紛細紹終組絆結絕絡給"
    "統絲綁經綠維綱網綴綿緊緒線緞緣編緩練縫縮縱縷總織繞繪繫繼續纏纜罵羅義習翹聯聰聲職"
    "聽脈腦腳膚膠膽臉臟臨臺與興舉舊艷艸莊華萬葉著蓋蔥蕩薦藉藍藥蘿處虛號蟲蠟術衛裏補裝"
    "製複褲襪襯見規視親覺覽觀觸訂計訊訓記訝訪設許訴診詆評詞詢試詩詬話該詳認誒誘語誠誤"
    "誦誨說誰課調談請論諧謀謄講謝證識譚譜譯議護讀變讓豎豐豬貓貝負貢貧貫責買費貼資賞賣"
    "質賴賽贊跡蹤躍軀車軌軍軟軸較載輔輕輪輯輸輿轉轍轟辦辭辯這連進運過達遞遠適遲選遺還"
    "邊邏鄰醫釋釘針鈕鈴鉛鉤銀銳銷鋪鋸錄錘錢錦錨錯錶鍋鍵鎖鏈鏡鐘鐵長門閃閉開閑間閘閥閱"
    "閾闖關陣陰陳陽隊階際隨險隱隸雖雙雜雞離難電靈靜韓響頁頂項順須預頓領頜頭頰頸頻顆題"
    "額顏願類顧顫顯風飄飛飯飽飾餓饋饒馬駁駐騰驅驗驚驟體鬢鬧魚鮑鮮鳥鴉鵝鹽麗麥麼黃點黽"
    "齊齒龍龜"
)


def has_traditional_chars(text: str) -> bool:
    """文本里有没有简体里不用的繁体字（识别错误的铁证）。"""
    for ch in (text or ""):
        if ch in TRADITIONAL_ONLY:
            return True
    return False


def is_gibberish(text: str, *, user: bool = False) -> bool:
    """这段发言是不是跑飞了（只看这一句的结构）。

    user=True 用**宽松**阈值，给真人说的话（ASR 转写）用；
    模型输出必须用严格阈值——base 模型跑飞时最爱吐一长串没标点的汉字。
    """
    text = (text or "").strip()
    if not text:
        return False
    han = _han(text)
    if not han:
        return False
    if longest_repeat(text) >= RUN_LIMIT:
        return True
    if longest_wo_punct(text) >= (USER_MAX_UNPUNCTUATED if user else MAX_UNPUNCTUATED):
        return True
    if stutter_ratio(text) >= MAX_STUTTER:
        return True
    if (len(han) >= MIN_DIVERSITY_CHARS
            and len(set(han)) / len(han) < (USER_MIN_DIVERSITY if user else MIN_DIVERSITY)):
        return True
    # 繁体 = 老-ASR 识别错误的铁证（medium 档只出简体）
    if user and has_traditional_chars(text):
        return True
    if is_filler_only(text):
        return True
    if repeated_fragment(text):
        return True
    return False


def is_loop(text: str, recent: list[str]) -> bool:
    """这句话是不是刚才说过的那句（复读）。"""
    text = (text or "").strip()
    if not text or not recent:
        return False
    for prev in recent:
        if not prev:
            continue
        if text == prev:
            return True
        if SequenceMatcher(None, text, prev).ratio() >= LOOP_SIMILARITY:
            return True
    return False


def worth_remembering(text: str, recent: list[str] | None = None, *,
                      user: bool = False) -> bool:
    """这句话要不要写进记忆。

    user=True：这是老大说的（ASR 转写），用宽松阈值，别把正常口语误杀。
    """
    text = (text or "").strip()
    if not text:
        return False
    if is_gibberish(text, user=user):
        return False
    if is_loop(text, recent or []):
        return False
    return True


def explain(text: str, *, user: bool = False) -> str:
    """给日志用：为什么这条不进记忆。"""
    han = _han(text or "")
    if not han:
        return ""
    reasons = []
    r = longest_repeat(text)
    if r >= RUN_LIMIT:
        reasons.append("同字连续%d次" % r)
    p = longest_wo_punct(text)
    if p >= (USER_MAX_UNPUNCTUATED if user else MAX_UNPUNCTUATED):
        reasons.append("连续%d字无标点" % p)
    s = stutter_ratio(text)
    if s >= MAX_STUTTER:
        reasons.append("叠字占比%.0f%%" % (s * 100))
    k = len(set(han))
    if (len(han) >= MIN_DIVERSITY_CHARS
            and k / len(han) < (USER_MIN_DIVERSITY if user else MIN_DIVERSITY)):
        reasons.append("字种%d/%d" % (k, len(han)))
    if is_filler_only(text):
        reasons.append("全是语气词")
    if user and has_traditional_chars(text):
        reasons.append("含繁体字（识别错误）")
    frag = repeated_fragment(text)
    if frag:
        reasons.append(f"句内复读「{frag}」")
    return "，".join(reasons)


__all__ = ["is_gibberish", "is_filler_only", "is_loop", "worth_remembering", "explain",
           "repeated_fragment", "has_traditional_chars"]

if __name__ == "__main__":
    samples = [
        ("老大你没事吧", True),
        ("哎，哎，老大，你没事吧？", True),
        ("今天天气不错呢", True),
        ("我在这儿陪着你呢，别累着自己。", True),
        ("我叫张三", True),
        ("你好呀", True),
        ("任务完成", True),
        ("我在做一个叫 Haru 的桌宠项目", True),
        ("嘿嘿嘿嘿", False),
        ("哦呵呵呵呵诋诋诋你诋你嘿嘿嘿嘿诋诋嗯嗯你诋嗯哈哈诋诋哈哈嗯哈哈哈哈哈哈", False),
        ("你诶你好你好啊诋毁你好你好诋毁你好嗯嗯诋毁你好诋毁诋毁啊", False),
        ("啊我我我", False),
        ("嗯呵呵", False),
        ("嗯", False),
        # v2.5：短句复读（真机 90 条污染记忆全是这种）
        ("老大你在吗老大你在吗", False),
        ("老大老大老大你在吗老大", False),
        ("我我在我在哎老大哎老大", False),
        ("老大怎么不理我啊老大", False),
        ("老大。老大，我好像又听到你说话了。你刚才说什么？", False),
        # 正常话不能被误伤
        ("老大你没事吧", True),
        ("哎，哎，老大，你没事吧？", True),
        ("我在这儿陪着你呢，别累着自己。", True),
        ("老大，那个项目我记着呢", True),
    ]
    bad = 0
    for text, want in samples:
        got = worth_remembering(text)
        ok = "OK  " if got == want else "FAIL"
        if got != want:
            bad += 1
        print("%s worth=%s want=%s | %r | %s" % (ok, got, want, text, explain(text)))
    print("")
    print("--- 繁体（老 ASR 识别错误）---")
    trad_cases = [
        # 繁体 = 老 ASR 档的产物（medium 档只出简体），必须被拦
        ("老大兩黃石", False),
        ("老大新歌詞也說這個", False),
        ("老大住頭方便越低", False),
        ("老大中文字幕後", False),
        ("老大彈團軟呼呼", False),
        # 简体正常话必须放行
        ("老大准备做饭了", True),
        ("老大听见我说话了吗", True),
        ("后面一点", True),
        ("老大说她表演得很厉害", True),
        ("老大今天很高兴", True),
        # 简体常用字不能被判成繁体（防误伤）
        ("老大表演得很厉害", True),
        ("老大今天要干活", True),
        ("老大说这里只有一个", True),
        ("老大他个子很高", True),
        ("老大最喜欢这个", True),
        ("老大后面那家店", True),
        ("老大表妹来了", True),
        ("老大交给我了", True),
        ("老大感觉很疲倦", True),
    ]
    for text, want in trad_cases:
        got = worth_remembering(text, user=True)
        ok = "OK  " if got == want else "FAIL"
        if got != want:
            bad += 1
        print("%s user_worth=%s want=%s | %r | %s"
              % (ok, got, want, text, explain(text, user=True)))

    loop = worth_remembering("今天天气不错呢", ["今天天气不错呢"])
    print("%s loop detection: %r" % ("OK  " if not loop else "FAIL", loop))
    if loop:
        bad += 1
    print("%d/%d passed" % (len(samples) - bad + 1, len(samples) + 1))
    raise SystemExit(1 if bad else 0)
