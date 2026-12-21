"""角色清单：形象 × 性格 × 音色，三条轴互相独立，客户自己搭配。

为什么要拆成三条轴
----------------
「不同形象 + 不同性格 + 不同音色」如果做成一个个打包好的角色，客户就没得选了。
这里把它拆开：

    形象 sprite  —— ui/assets/<sprite>/ 下的精灵表（16 位像素风）
    性格 persona —— pet/card.py 里的 PERSONAS（角色卡）
    音色 voice   —— 参考音频。Haru 用它学**音色 + 语速 + 情绪**，
                    所以换音色等于换一个人的说话方式。

三条轴自由组合，CHARACTERS 只是几组「推荐搭配」的快捷方式。

运行时切换（ui_server.py 的 POST /character）：
    - 换形象：桌宠窗口收到 SSE 事件后重载精灵表
    - 换性格：后端改 persona 并重建会话（角色卡是会话级设定）
    - 换音色：后端换参考音频并重建会话（音色是会话级设定）
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


# ------------------------------------------------------------------ 形象
SPRITES: dict[str, dict] = {
    "pixelkid": {
        "name": "秋裤",
        "dir": "ui/assets/pixelkid",
        "desc": "圆脸短发的像素萌娃，软乎乎的，默认形象",
    },
    "pixelcat": {
        "name": "猫耳少女",
        "dir": "ui/assets/pixelcat",
        "desc": "猫耳短发少女，粉色卫衣，机灵又爱闹",
    },
    "pixelboy": {
        "name": "元气少年",
        "dir": "ui/assets/pixelboy",
        "desc": "蓝色连帽衫的少年，嘴快爱抬杠",
    },
}

DEFAULT_SPRITE = "pixelkid"


# ------------------------------------------------------------------ 音色
# path 相对项目根。参考音频要求 3 秒~3 分钟、单声道。
VOICES: dict[str, dict] = {
    "kokoro_loli": {
        "name": "少女音（Kokoro 开源）",
        "local_only": True,
        "path": "assets/voices/kokoro/zf_092.wav",
        "desc": "Kokoro-82M-v1.1-zh，Apache-2.0，中文语料无偿授权，基频约 347Hz（候选库里的音色，需先跑 scripts/make_voice_candidates.py 生成）",
    },
    "huihui": {
        "name": "现役少女音",
        "path": "assets/voice.wav",
        "desc": "Kokoro-82M-v1.1-zh 开源少女音（Apache-2.0），已设为默认参考音",
    },
    "xiaoyi": {
        "name": "甜美女声",
        "local_only": True,
        "path": "assets/voices/zh-CN-XiaoyiNeural.wav",
        "desc": "微软晓伊，亮一点、活泼一点（微软 Edge TTS，需本地生成，不随仓库分发）",
    },
    "xiaoxiao": {
        "name": "自然女声",
        "local_only": True,
        "path": "assets/voices/zh-CN-XiaoxiaoNeural.wav",
        "desc": "微软晓晓，最平稳，适合长时间挂着（微软 Edge TTS，需本地生成，不随仓库分发）",
    },
    "yunjian": {
        "name": "磁性男声",
        "local_only": True,
        "path": "assets/voices/zh-CN-YunjianNeural.wav",
        "desc": "微软云健，播音腔（微软 Edge TTS，需本地生成，不随仓库分发）",
    },
    "yunxi": {
        "name": "清亮男声",
        "local_only": True,
        "path": "assets/voices/zh-CN-YunxiNeural.wav",
        "desc": "微软云希，年轻、爱讲道理（微软 Edge TTS，需本地生成，不随仓库分发）",
    },
    "yunxia": {
        "name": "少年音",
        "local_only": True,
        "path": "assets/voices/zh-CN-YunxiaNeural.wav",
        "desc": "微软云夏，语速偏快（微软 Edge TTS，需本地生成，不随仓库分发）",
    },
}

DEFAULT_VOICE = "huihui"


# ------------------------------------------------------------------ 性格
# 性格表在 pet/card.py（PERSONAS）。这里只列 id，详情运行时去取。
DEFAULT_PERSONA = "tuan"


# ------------------------------------------------------------------ 推荐搭配
CHARACTERS: dict[str, dict] = {
    "tuan": {
        "name": "秋裤",
        "title": "默认小伙伴",
        "sprite": "pixelkid",
        "persona": "tuan",
        "voice": "huihui",
        "desc": "软乎乎慢半拍的小可爱，日常陪聊",
    },
    "mimi": {
        "name": "咪咪",
        "title": "毒舌小猫咪",
        "sprite": "pixelcat",
        "persona": "sharp",
        "voice": "xiaoyi",
        "desc": "嘴上不饶人，其实很关心你",
    },
    "xiaopang": {
        "name": "小胖",
        "title": "安静小跟班",
        "sprite": "pixelboy",
        "persona": "quiet",
        "voice": "yunxi",
        "desc": "话不多，但每句都在点上",
    },
    "xiaodi": {
        "name": "小弟",
        "title": "干活报信的",
        "sprite": "pixelboy",
        "persona": "anchor",
        "voice": "yunjian",
        "desc": "只讲真正知道的事，不加情绪",
    },
}

DEFAULT_CHARACTER = "tuan"

# 这一版只保留现在这一个形象（老大 2026-12-21 拍板）。
# CHARACTERS / SPRITES 的数据一个没删，下一版加新角色时把开关改回 False 就行。
SINGLE_CHARACTER_MODE = True


# ------------------------------------------------------------------ 接口
def list_characters() -> list[str]:
    """所有推荐搭配的 id。"""
    return list(CHARACTERS.keys())


def get_character(cid: str) -> dict:
    """取一个推荐搭配；未知 id 回落到默认。"""
    return dict(CHARACTERS.get(cid) or CHARACTERS[DEFAULT_CHARACTER])


def voice_path(vid: str) -> str | None:
    """音色 id（或直接给路径）-> 绝对路径；找不到返回 None。"""
    if not vid:
        return None
    raw = str(vid)
    info = VOICES.get(raw)
    if info:
        p = ROOT / info["path"]
        return str(p) if p.exists() else None
    p = Path(raw)
    if not p.is_absolute():
        p = ROOT / p
    return str(p) if p.exists() else None


def resolve(*, character: str | None = None, sprite: str | None = None,
            persona: str | None = None, voice: str | None = None) -> dict:
    """把「预设 + 三轴覆盖」解析成一份生效配置。

    返回 {"character","sprite","persona","voice","voice_path","title","desc"}
    """
    base = get_character(character or DEFAULT_CHARACTER)
    sp = sprite or base.get("sprite") or DEFAULT_SPRITE
    pe = persona or base.get("persona") or DEFAULT_PERSONA
    vo = voice or base.get("voice") or DEFAULT_VOICE
    return {
        "character": character or DEFAULT_CHARACTER,
        "sprite": sp if sp in SPRITES else DEFAULT_SPRITE,
        "persona": pe,
        "voice": vo,
        "voice_path": voice_path(vo),
        "title": base.get("title", ""),
        "desc": base.get("desc", ""),
    }


def catalog(current: dict | None = None) -> dict:
    """给选择器页面用的完整清单。"""
    from pet.card import PERSONAS
    sprites = list(SPRITES.items())
    characters = list(CHARACTERS.items())
    if SINGLE_CHARACTER_MODE:
        cur = current or resolve()
        keep_sprite = cur.get("sprite") or DEFAULT_SPRITE
        keep_char = cur.get("character") or DEFAULT_CHARACTER
        sprites = [(k, v) for k, v in sprites if k == keep_sprite]
        characters = [(k, v) for k, v in characters if k == keep_char]
    out = {
        "sprites": [
            {"id": k, "name": v["name"], "desc": v["desc"],
             "dir": v["dir"],
             "ready": (ROOT / v["dir"] / "meta.json").exists()}
            for k, v in sprites
        ],
        "voices": [
            {"id": k, "name": v["name"], "desc": v["desc"],
             "path": v["path"],
             "local_only": v.get("local_only", False),
             "ready": (ROOT / v["path"]).exists()}
            for k, v in VOICES.items()
        ],
        "personas": [
            {"id": k, "name": v.get("name", k), "desc": v.get("persona", "")[:40]}
            for k, v in PERSONAS.items()
        ],
        "characters": [
            {"id": k, "name": v["name"], "title": v.get("title", ""),
             "desc": v.get("desc", ""), "sprite": v["sprite"],
             "persona": v["persona"], "voice": v["voice"]}
            for k, v in characters
        ],
        "current": current or resolve(),
    }
    return out


if __name__ == "__main__":
    import json
    print(json.dumps(catalog(), ensure_ascii=False, indent=2))