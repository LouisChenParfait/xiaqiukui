# -*- coding: utf-8 -*-
"""从真实语料反推出「繁体专用字表」，写进 pet/sanitize.py。

为什么不用手抄字表
------------------
手抄必然出错，我已经踩了三次：
    「演」被当繁体（表演是简体常用字）
    「得」被当繁体（繁简同形）
    「後」被误剔（繁体专用字，简体是「后」）
每张手抄表都要人肉复核，迟早再错。

怎么自动推
----------
判据：**简体 -> 繁体**会变的那一个字形，才是真的繁体字形。
    「后」-> 「後」   变了   -> 「後」是真繁体字形，收进表
    「得」-> 「得」   没变   -> 「得」是繁简同形，绝不能收（会误杀正常话）
所以：
    1. 收集语料（源码 + 记忆库）里出现的所有汉字
    2. 逐个做 简->繁 转换；结果和原字不同 -> 把那个繁体字形收进表
这样收进来的每个字，都有一个「简体里的另一个字」对应它，不可能含同形字。

用法：
    .venv-clean\Scripts\python.exe scripts\gen_traditional_table.py
"""
import ctypes
import io
import os
import re
import sys
from ctypes import wintypes

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
_fn = kernel32.LCMapStringW
_fn.argtypes = [wintypes.LCID, wintypes.DWORD, wintypes.LPCWSTR, ctypes.c_int,
               wintypes.LPWSTR, ctypes.c_int]
_fn.restype = ctypes.c_int
LCMAP_TRADITIONAL_CHINESE = 0x04000000
LCMAP_SIMPLIFIED_CHINESE = 0x02000000
LOCALE_ZH_CN = 0x0804

LEFT = chr(92)
PAT = re.compile("TRADITIONAL_ONLY = set" + LEFT + "(.*?" + LEFT + ")", re.S)


def _conv(s, flags):
    n = _fn(LOCALE_ZH_CN, flags, s, len(s), None, 0)
    if n <= 0:
        raise ctypes.WinError(ctypes.get_last_error())
    buf = ctypes.create_unicode_buffer(n)
    _fn(LOCALE_ZH_CN, flags, s, len(s), buf, n)
    return buf[:n]


def to_trad(s):
    return _conv(s, LCMAP_TRADITIONAL_CHINESE)


def to_simp(s):
    return _conv(s, LCMAP_SIMPLIFIED_CHINESE)


SKIP_DIRS = {".venv-clean", ".git", "logs", "node_modules", "__pycache__",
             ".venv", "dist", "build", "assets"}
TEXT_EXT = (".py", ".js", ".html", ".cmd", ".bat", ".md", ".txt", ".jsonl")


def corpus_chars():
    chars = set()
    for dirpath, dirs, files in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for name in files:
            if not name.lower().endswith(TEXT_EXT):
                continue
            try:
                text = io.open(os.path.join(dirpath, name), encoding="utf-8",
                                errors="ignore").read()
            except Exception:
                continue
            chars.update(re.findall(r"[\u4e00-\u9fff]", text))
    return chars


def main():
    chars = corpus_chars()
    print("语料字数：%d" % len(chars))

    derived = set()
    for c in chars:
        try:
            t = to_trad(c)
        except Exception:
            continue
        if t != c:
            # 简->繁可能是一对多（「后」->「後」这种也可能是「後後」，
            # 「发」->「發髮」），逐字收，别只取第一个
            for ch in t:
                derived.add(ch)
    print("语料推导出的繁体字：%d" % len(derived))

    # 手抄表补充：只取「繁体->简体会变」的（语料没覆盖到的繁体专用字）
    manual = set(
        "們個這麼說話時沒為對開關問題學國圖書電腦網應當經濟總萬億買賣車馬長風飛鳥魚雞龍"
        "門間樣聽見聲語點還覺歲頭興無兒體親愛歡樂黃醫麗辦條給結級紙紅綠藍麥幾處備導"
        "燈燒營爺節範圍線組織練習種東裏邊過進遠運動錢銀鐵閉陰陽隨機靜畫詩詞論試驗證據數"
        "讀寫講課該錯誤認識記憶緒態達溝關係聯繫領導幹職員戰將隊敵讓誰請謝幫轉變藉輿檢測願"
        "慮憂憐攝錄製複襯補裝離閱觀眾評議辯廠礦鐘錶響風藥療護衛環溫濕熱涼凍結穀糧莊嚴"
        "檔資訊鏈網頁軟設開發優後")
    # Windows 的转换表推不出这几个：简体里用别的字，且不建立映射
    # （「后」在简体里主要指皇后，转换表保守地不映成「後」）。
    # 但它们确实是繁体字形（base 档 ASR 常输出「後」「藉」）。
    MANUAL_EXTRA = set("後藉")
    extra, same = set(), set()
    for c in manual:
        try:
            s = to_simp(c)
        except Exception:
            continue
        if s != c or c in MANUAL_EXTRA:
            extra.add(c)
        else:
            same.add(c)
    print("手抄补充 %d 个；繁->简不变的 %d 个（靠语料推导补）：%s"
          % (len(extra), len(same), "".join(sorted(same))))

    final = derived | extra
    print("最终表：%d 个" % len(final))
    for probe in ("後", "兩", "說", "這", "們", "個", "時", "間", "得", "后", "演"):
        print("  抽查 %s 在表里: %s" % (probe, probe in final))

    kept = "".join(sorted(final))
    NEW = ("TRADITIONAL_ONLY = set(" + chr(10)
           + "".join('    "%s"' % kept[i:i + 40] + chr(10)
                     for i in range(0, len(kept), 40))
           + ")")

    P = os.path.join(ROOT, "pet", "sanitize.py")
    src = io.open(P, encoding="utf-8").read()
    if not PAT.search(src):
        raise SystemExit("table block not found")
    src = PAT.sub(lambda m: NEW, src, count=1)
    io.open(P, "w", encoding="utf-8", newline="").write(src)
    print("已写入 %s" % P)


if __name__ == "__main__":
    main()
