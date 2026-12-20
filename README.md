# 团团 · Haru 桌宠 v3.3

一只住在电脑里的小家伙：会跟你说话、会记得你说过什么、
会按你敲键盘的节奏动嘴，还能接 MCP 把 Agent 的运行状况转述给你。
形象、性格、音色三样分开，你自己挑。

底座是 [Haru](https://github.com/higurashi-ai/Haru) 全双工语音模型（2026-12-03 发布的
`Haru-122B-A10B-Preview`，或本机现成的 `Haru-4B`）。
形态参考 [KuroCat](https://github.com/qianyiai/KuroCat)：原生透明置顶窗口，不是网页标签页。

## 30 秒上手

```powershell
# 1) 自检（不需要模型，135 项，1 秒跑完）
scripts\selftest.bat

# 2) 自由对话（麦克风）
scripts\start_chat.bat

# 3) 桌宠上桌（另一个窗口）
scripts\start_desktop.bat

# 4) 一次全起
scripts\start_all.bat
```

## 它现在能做什么

| 能力 | 说明 |
|---|---|
| 自由对话 | 麦克风常驻，全双工，你说话它回话 |
| 插话打断 | 你一开口它立刻闭嘴（`--no-barge-in` 可关） |
| 真的记得 | 对话按轮记 + 事实卡，下次接着聊 |
| 不絮叨 | 角色卡重写 + 断句 + 去重 + 限长 |
| 不断句 | 产帧按音频时钟节拍，一帧不丢 |
| **形象 × 性格 × 音色** | 三轴自由组合，运行时热切换，见下 |
| **身上右键菜单** | 在她身上点右键就能换角色/性格/音色、打开选择页、退出 |
| 接 Agent | HTTP MCP server（27420）+ 多家 agent hook 解析 |
| 悬浮桌面 | 透明置顶、鼠标穿透、零全局钩子、托盘菜单、开机自启 |
| 像素萌娃 | 三套形象 × 五套动画：淘气玩 / 抬头看 / 转头说话 / 挥手卖萌 / 待机 |

## 换形象 / 换性格 / 换音色

三根轴，随便组合。**换哪一轴都不影响另外两轴。**

| 轴 | 决定 | 换它要重建会话吗 |
|---|---|---|
| 形象 | `pixelkid`（像素丫头）/ `pixelcat`（猫耳少女）/ `pixelboy`（像素小子） | 不用，桌宠窗口本地换精灵表，秒切 |
| 性格 | `tuan` 软萌 / `sharp` 毒舌 / `quiet` 安静 / `anchor` 主播腔 | 要，重建会话（几秒） |
| 音色 | `huihui` `kokoro_loli` `xiaoyi` `xiaoxiao` `yunjian` `yunxi` `yunxia` | 要，重建会话（几秒） |

四种方式：

**① 在她身上点右键**（不用开网页）：

```
选择角色   ▸ 团团 / 咪咪 / 小胖 / 小迪
选择性格   ▸ 软萌 / 毒舌 / 安静 / 主播
选择音色   ▸ 7 个音色
打开角色选择页…
---
隐藏桌宠 / 静音 / 退出桌宠
```

**② 网页选择器**：`http://127.0.0.1:8999/character.html`
（左边推荐搭配一键整套，右边三轴分栏，中间实时预览，下面能试听音色）

**③ 命令行**：

```powershell
main.py --character mimi                   # 整套
main.py --sprite pixelcat --persona sharp  # 只覆盖两轴
main.py --voice yunxi                      # 只换音色
main.py --list-characters                  # 看清单
```

**④ 桌宠退出方式**（三种都行）：

- 在她身上点右键 → 「退出桌宠」
- 托盘图标右键 → 「退出」
- 快捷键 `Ctrl+Alt+Q`

细节见 [docs/v3.3-character-system.md](docs/v3.3-character-system.md)。

## Haru-122B 到底是什么？知识层要不要另配 LLM？

一句话：**它解决「说」，不解决「知道」。**

- Haru-122B-A10B-Preview 的骨架是 **Qwen3.5-122B-A10B**（MoE，122B 总参 / 10B 激活），
  在这上面做了持续预训练 + 微调，变成能全双工说话的语音模型。
  所以它**不是纯 TTS**：每个 133ms 帧它都输出文本 token，也有文本能力。
- 但官方 README 的 Limitations 写得很直白：它「能自然对话，但**不是可靠的事实来源**，
  也不像助手那样听指令」。
- 所以：**答对事实、算数、查资料、调用工具，得另配一个 LLM 做知识/推理层。**
  换 122B 换不来「它知道得更多」，只换来更稳的语感和更少的胡言乱语（代价是慢）。
- 这套桌宠已经把位置留好了：`pet/brain.py` 负责事件→台词决策，HTTP MCP（27420）
  接外部 Agent，知识层挂在那边，**语音层仍然用 Haru**。

## 4B 还是 122B？启动时选

**同一套全双工架构，区别只在语言底座**（这点很重要：换模型不用改上层代码）。

| | Haru-4B | Haru-122B-A10B-Preview |
|---|---|---|
| 架构 | 133ms 一帧 / 用户音频 + 模型音频 + 文字**三流相加** / 7.5Hz / 同一个 MeanFlow 音频头 / 同一套角色卡 + 参考音频控制 | **完全一样** |
| 语言底座 | Qwen3.5 文本模型 + VibeVoice 声码器 + MeanFlow 头 | **Qwen3.5-122B-A10B**（MoE，122B 总参 / 10B 激活）继续预训练 |
| 训练 | **纯 base model**，没做过对话 SFT | 额外用 **300 小时合成全双工对话 + 真实双轨录音**做 SFT，稳住对话行为 |
| 对话节奏 | 容易自己说个没完、抢不到话轮（插嘴 / 附和 / 抢话不稳） | **插嘴、附和、抢话这些节奏都有，比 4B 不容易跑飞** |
| 装多大 | `model.safetensors` **10.5GB**（bf16） | GGUF：NVFP4 约 20GiB 显存 + 57GiB 内存；IQ2_S-IQ4_XS 约 14GiB + 40GiB（下载 48.5GB / 72.3GB） |
| 门槛 | 12GB 显存，pip 装完直接开 | 要装 CMake + MSVC 编 llama.cpp，再下量化包 |
| 适合谁 | **绝大多数人**（GitHub 默认走这条） | 有 24GB+ 显卡、64GB 内存、愿意折腾的人 |

**启动时会问你选哪个**（直接跑 `main.py`，或 `scripts\start_all.bat`）：

```
 Haru 桌宠 · 选模型
 1) Haru-4B（默认，12GB 显存就够，装完即用）
 2) Haru-122B-A10B-Preview（语言底座换成 Qwen3.5-122B-A10B）
 选 1 还是 2（直接回车 = 1）：
```

- 非交互启动（后台跑、脚本、CI）不打扰人，直接用 4B
- 想固定：`--backend torch` / `--backend llama`，或环境变量 `HARU_BACKEND=llama`
- 选 122B 但环境没准备好，会告诉你缺什么（llama.cpp 没编 / GGUF 没下），
  并问要不要先用 4B 顶一下

**这个仓库的定位：4B 是默认，122B 是可选升级。**

```powershell
# 默认（4B，开箱即用）
scripts\start_all.bat

# 想上 122B（先按 docs/deploy-122b.md 装工具链 + 下 GGUF）
scripts\start_122b.bat
```

后端是可插拔的（`torch` / `llama` / `vllm`）：人设、记忆、三轴角色、桌宠 UI 这些
上层逻辑跟模型无关，换模型**不用改一行代码**。所以 GitHub 上放 4B 的启动脚本、
把 122B 的完整步骤写进 [docs/deploy-122b.md](docs/deploy-122b.md)，两边都不耽误。

模型权重**不要进仓库**（10GB），`.gitignore` 已经排除了 `models/`、`*.safetensors`、
`*.part`；用户自己从 HuggingFace 拉。

## v3.3 改了什么

| 改动 | 说明 |
|---|---|
| **三轴可选** | 形象 / 性格 / 音色分开挑，运行时热切换；换形象不重建会话（秒切） |
| **身上右键菜单** | 形象 / 性格 / 音色 / 打开选择页 / 隐藏 / 静音 / 退出，全在她身上（v3.3 修完两个 Win32 坑才真的能弹出来） |
| **换角色不再崩后端** | HTTP 线程只排队，主线程重建会话；原来两线程抢同一个 session 会撞上「call start() first」把后端带崩 |
| **不抽风** | 插话计数只在它说话时累加（原来它一开口就自己打断自己）；打断改成 0.4s 淡出 |
| **不霸着话轮** | 一轮静音 3.3s 就收（原来要 10s，4B 自己说个没完就永远不收 → 你插话她也不停）；再加 30s 硬闸 |
| **启动时选模型** | 4B / 122B 二选一，环境没准备好会告诉你缺什么 |
| **不磕巴** | 播放器加 6 帧抖动缓冲，节拍按队列深度算：队列从 1 帧变稳在 6 帧，空转 143→0，丢帧 0 |
| **说话节奏** | `eop_bias` 默认 1.2→0.8（实测磕巴 6 处→2 处） |
| **三套新形象** | pixelcat / pixelboy 各五套精灵表生成并切帧 |
| **不再死机** | 切帧脚本的高度算错 → 画布 46 万像素 × 0.6GB 位图，内存顶爆；修公式 + 硬上限 + `--dry-run` |

细节见 [docs/v3.3-character-system.md](docs/v3.3-character-system.md) 与
[docs/v3.3-voice-polish.md](docs/v3.3-voice-polish.md)，
死机复盘见 [docs/incident-freeze-2026-12-06.md](docs/incident-freeze-2026-12-06.md)。

## v3.1 改了什么

| 改动 | 说明 |
|---|---|
| **不再说到一半被掐断** | 语音门控从「按 token 判静音」改成「按音频能量」；放行权限锁到整轮结束；轮次结束按真静音算而不是按文字空档。定位过程和实测数据见 [docs/fix-cutoff-v3.1.md](docs/fix-cutoff-v3.1.md) |
| **换音色** | 参考音换成 **Kokoro-82M-v1.1-zh**（Apache-2.0，中文语料由龙猫数据无偿提供）合成的少女音，许可干净；79 个候选在 assets/voices/kokoro/audition.html |
| **像素萌娃** | 形象推翻手绘立绘，改成 16 位像素小丫头，五套动画由多模态模型生成，见 [docs/art-pixelkid.md](docs/art-pixelkid.md) |
| **嘴型跟声音** | 后端每帧把真实音量推给桌宠，嘴按音量开合；待机改成安静的 `stand`，闹腾只作点缀 |
| **话多话少** | `--eop-bias` 是真旋钮（实测说话占比 44.5%→76.5%），`--idle-seconds` 默认 4 分钟 |
| **不再静置崩** | 修掉软重建只 open() 不 start() 导致后端崩掉的 bug（静置 5 分钟必崩） |

```powershell
scripts\selftest.bat                                  # 自检（135 项）
scripts\test_character_swap.py                       # 端到端验证换角色（且不会把后端带崩）
scripts\test_pet_menu.py                              # 真弹一次右键菜单再关掉（链路验证）
.venv-clean\Scripts\python.exe scripts\probe_tokens.py --seconds 40   # 看模型逐帧在干什么
.venv-clean\Scripts\python.exe scripts\verify_cutoff.py               # 端到端验证「没有被掐断」
.venv-clean\Scripts\python.exe scripts\verify_reacts.py              # 端到端验证「她对麦克风里的话有反应」（会出声）
.venv-clean\Scripts\python.exe scripts\make_voice_reference.py --list # 看可用音色
.venv-clean\Scripts\python.exe scripts\make_voice_candidates.py     # 跑一遍 Kokoro 全量中文女声（55 个，Apache-2.0）
.venv-clean\Scripts\python.exe scripts\make_voice_shifted.py       # 给候选做整半音升调变体（补偿模型压低音高）
.venv-clean\Scripts\python.exe scripts\build_voice_audition.py     # 生成试听对比页 audition.html
.venv-clean\Scripts\python.exe scripts\rename_pet.py --check      # 改名一致性自检
.venv-clean\Scripts\python.exe scripts\rename_pet.py --new-name 小满 --short 满   # 一键改全仓库的名字
.venv-clean\Scripts\python.exe scripts\record_voice.py        # 录自己的参考音（先停后端）
.venv-clean\Scripts\python.exe scripts\build_pixelkid.py             # 精灵表切帧（先 --dry-run）
.venv-clean\Scripts\python.exe scripts\probe_talkativeness.py      # 量「话多话少」（eop_bias 对照）
.venv-clean\Scripts\python.exe scripts\probe_echo.py                # 量回声回路
.venv-clean\Scripts\python.exe scripts\set_reference.py --speed=1.2 # 参考音只提速不改音高
```

## 常用命令

```powershell
main.py --list-personas      # 看人设
main.py --list-characters    # 看形象/性格/音色三轴清单
main.py --list-backends      # 看后端怎么选
main.py --list-mics          # 看麦克风
main.py --mock               # 不加载模型，验证链路
main.py --character mimi     # 换整套角色
main.py --persona sharp      # 换性格
main.py --user-name 二哥      # 改它怎么称呼你
main.py --backend llama      # 换 122B（GGUF，见 docs/deploy-122b.md）
```

## 文档

- `docs/v3.3-character-system.md` —— **三轴系统 + 右键菜单 + 换角色崩溃复盘**
- `docs/v3.3-voice-polish.md` —— **语音调优：不磕巴、不抽风的定位过程与实测数据**
- `docs/incident-freeze-2026-12-06.md` —— **死机复盘**（切帧脚本算错高度 → 内存顶爆）
- `docs/arch-v3.md` —— 架构 + 五个历史问题的根因与修法 + 已知限制
- `docs/art-spec.md` —— **美术清单：老大要配合出什么**
- `docs/deploy-122b.md` —— 在这台机器上跑 122B 的完整步骤
- `docs/art-design.md` —— 角色视觉设定与像素风规范（历史档）

## 环境

本机就绪环境是 `.venv-clean`（Python 3.12.7 / torch 2.8.0+cu128 / CUDA 可用）。

```powershell
.venv-clean\Scripts\python.exe main.py
.venv-clean\Scripts\python.exe desktop\pet_window.py
```

注意：

- 代理会劫持 localhost，所有本地访问都要设 `NO_PROXY=127.0.0.1,localhost,::1,0.0.0.0`
  （启动脚本已内嵌）。
- 8999 端口残留会让新进程收不到 SSE —— 重启前先在旧窗口 Ctrl+C。
- 麦克风选错设备 = 它完全听不见你说话。`main.py --list-mics` 看编号，
  `--mic-device 6` 指定；启动时会自动做 2 秒自检挑电平最高的真麦克风。
- `scripts\*.bat` 必须是 CRLF 换行，否则 cmd 会把命令行切碎。
- 模型默认用**本地** models/Haru-4B（启动脚本强制 HF_HUB_OFFLINE=1，所以全程不联网下载）。要换模型：
  `main.py --model <本地目录或 HF 仓库名>`。
- 麦克风很轻也能用：v3 的发声判定是**绝对阈值 + 信噪比双轨**，安静麦靠信噪比那一路；
  仍然判不出就加 `--mic-gain 8`（增益现在加在判定之前，会真正生效）。
- 麦克风和输出在同一个 USB 声卡上时，它会把自己的声音收进去。v3 加了**回声闸**：
  它说话期间，只有超过阈值×3 的声音才算插话（--echo-guard 1 可关掉闸门）。
  实测结论：在本机声学环境里回声和真人语音**分不开**（包络相关 0.50→0.54 几乎不变），
  回声闸只能挡一部分，见 docs/v3.3-voice-polish.md。
- 启动时那 2 秒自检要**真的说一句话**，否则探针会挑错设备（会打印警告提示）。
- Haru 不带音色文件。`assets/voice.wav` 现在是 **Kokoro-82M-v1.1-zh**（Apache-2.0，
  中文语料由龙猫数据免费无偿提供）合成的少女音锚点，许可干净、可自由分发。
  要换音色跑 `scripts/set_reference.py <wav>`；要试听全部候选看
  `assets/voices/kokoro/audition.html`。
- **生成美术前先 `--dry-run`**：切帧脚本会打印每张图的尺寸，确认画布不是几十万像素
  再真跑。2026-12-06 那次死机就是画布被算成 46 万像素、单张位图 0.6GB 顶爆内存。
