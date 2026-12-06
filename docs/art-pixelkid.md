# 16 位像素动态萌娃（v3.1 美术）

取代原来的「小团团」手绘立绘。现在桌宠是一只 **16 位像素风的小丫头**，
住在屏幕右下角，会自己玩、抬头看、转头说话、挥手卖萌。

## 素材从哪来

全部由多模态图像模型生成（mcode-tools connector call connector__matrix__generate_image）：

| 文件 | 内容 | 生成参数 |
| --- | --- | --- |
| art/src/pixelkid_character.jpg | 角色设定图（后面三套动画都以它为参考，保证同一个人） | 1:1 / 2K |
| art/src/pixelkid_play_v2.jpg | 淘气玩耍 4 帧（表情版） | 2:1 / 2K |
| art/src/pixelkid_lookup_v2.jpg | 停下抬头看 3 帧（星星眼版） | 3:1 / 2K |
| art/src/pixelkid_talk_v2.jpg | 转头对镜头张嘴 4 帧（口型+眉毛+眼神都在变） | 2:1 / 2K |
| art/src/pixelkid_wave_v2.jpg | 挥手卖萌 4 帧（带眨眼） | 2:1 / 2K |
| art/src/pixelkid_*.jpg（无 _v2） | 第一版，对照保留 | 2:1 / 2K |

提示词要点：16-bit / SNES 风格、硬边像素、有限暖色板、**纯白平背景**、
每一格里角色大小和站位完全一致（只有动作变）。白背景是为了后面能抠图。

## 切帧流水线

scripts/build_pixelkid.py：

1. **抠白底**：只抠掉*与画面边缘连通*的白，角色身上的白（袜子、眼睛高光）不误抠。
2. **取并集包围盒**：所有帧的 alpha 包围盒取并集，避免帧与帧之间抖动。
3. **统一缩放系数**：按并集高度算**一个**缩放系数，所有帧共用。
   （每帧各自缩放到同高的话，抬手帧包围盒更高，角色会在动画里忽大忽小。）
4. **脚底对齐 + 水平居中**贴到同一张画布。
5. NEAREST 缩放，保留 16 位硬像素感。

输出：

    ui/assets/pixelkid/
      meta.json          动画表：名字 / 帧数 / fps
      portrait.png       角色立绘
      play/0..3.png      淘气玩耍
      lookup/0..2.png    抬头看
      talk/0..3.png      说话嘴型
      wave/0..3.png      挥手

## 节奏旋钮

帧率写在 `scripts/build_pixelkid.py` 的 `SHEETS` 里（改完重跑一次该脚本即可重写 meta.json）：

    play   6 fps   淘气跳，167ms 一帧，太快会像抽风
    lookup 3 fps   抬头看，慢一点才有「发呆」的感觉
    talk   8 fps   说话嘴型，8 帧左右读得清，再快就糊了
    wave   7 fps   挥手

待机时间轴在 `desktop/pet_window.py` 的 `Renderer.IDLE_*`：

    玩 14 秒 -> 停下抬头看 3.5 秒 -> 继续玩，每三轮插一次挥手

## 桌宠怎么用这些动画

desktop/pet_window.py 的 Renderer 加了 sprite 模式（有 meta.json 就用精灵表，
没有就退回老的分层立绘）。选动画的规则：

    正在说话            -> talk    （转头对镜头，嘴型循环）
    刚开机 / 被摸头      -> wave    （挥手卖萌）
    每 17 秒里的 3.6 秒  -> lookup  （停下抬头看上方）
    其余                -> play    （在右下角淘气地玩）

窗口默认就在屏幕右下角（sw - STAGE_W - 60, sh - STAGE_H - 80），
正好是「屏幕右下半屏」。

## 想改形象

    1. 重新生成角色设定图（art/requests/character.json）
    2. 用它当参考重新生成四套精灵表（art/requests/sheets.json）
    3. .venv-clean\Scripts\python.exe scripts\build_pixelkid.py
