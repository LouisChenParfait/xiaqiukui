# 小秋裤 · Haru

**一个住在 Windows 桌面上的 3D 桌宠。** 你对着麦克风说话，她用你指定的音色回你，
嘴型跟着真实音量动，闲下来会自己碎碎念；也能被 Claude Code / Cursor 这类 Agent
通过 MCP 派话，让她念叨你正在做的事。

全栈本地：语音模型跑在本机 GPU，参考音是 Apache-2.0 的开源模型合成，
**不联网、不上传、不需要任何 API Key**。

---

## 她能做什么

| 能力 | 说明 |
|---|---|
| 真·语音对话 | 全双工。你一开口她立刻闭嘴；她说话时你能插嘴打断 |
| 3D 形象 + 口型 | 待机 / 说话 / 情绪各有动作，嘴按每帧真实音量开合 |
| 换音色 | 内置 7 个音色；参考音可用开源 Kokoro 现场合成，55 个中文女声候选 |
| 换性格 | 4 套人设（性格 / 形象 / 音色 三轴独立），运行时热切换，不用重启 |
| 记得住你 | 长期记忆落盘，跨会话有效；人设和记忆都能在界面里手动改 |
| Agent 推话 | MCP 协议接入，外部 Agent 可以直接给她派台词、表情、气泡 |
| 摸得着 | 点她会反应；右键她身上：换性格 / 换音色 / 改记忆 / 静音 / 退出 |
| 摸鱼友好 | 全局零钩子，只轮询；透明、置顶、鼠标穿透，不挡你干活 |

---

## 环境要求

| 项 | 要求 |
|---|---|
| 操作系统 | Windows 10 / 11（桌宠壳是 Win32 + WebView2；**后端本身跨平台**） |
| Python | 3.10+，建议 3.12 |
| 显存 | 12 GB 起（Haru-4B），24 GB 更稳 |
| 磁盘 | 依赖约 6 GB + 模型约 10 GB |
| 其它 | Git（拉官方仓库）、第一次下模型要联网 |

CPU 也能跑通链路（`main.py --mock`），但对话慢到没法用。

---

## 五分钟跑起来

```powershell
git clone https://github.com/LouisChenParfait/xiaqiukui.git
cd xiaqiukui

python scripts\setup.py --all       # 建 .venv、装依赖、拉官方仓库
python scripts\download_model.py    # 下 Haru-4B 权重（约 10 GB）

scripts\start_all.bat               # 起后端 + 桌宠
```

`start_all.bat` 会开两个窗口：后端（模型加载 + 预热，最长等 5 分钟）和桌宠。
后端日志在 `logs\backend.log`，桌宠日志在 `logs\pet_window.log`。

### 手动分步跑

```powershell
.venv\Scripts\python.exe scripts\run_backend.py --backend torch --asr medium --strategist local
.venv\Scripts\python.exe desktop\pet_window.py
```

---

## 常用命令

```powershell
main.py --list-personas      # 看有哪些人设
main.py --list-characters    # 看形象 / 性格 / 音色三轴清单
main.py --list-mics          # 看麦克风设备编号
main.py --list-backends      # 看后端怎么选

main.py --mock               # 不加载模型，只验证整条链路（秒出，最适合先试）
main.py --persona sharp      # 换性格
main.py --character tuan     # 换整套角色
main.py --user-name 你的称呼  # 她怎么称呼你
main.py --seed 42            # 固定采样种子，音色更稳

scripts\start_desktop.bat    # 只起桌宠壳（不加载模型）
scripts\start_mcp.bat       # 只起 MCP server（给外部 Agent 用）
scripts\selftest.bat        # 自检（不需要模型）
```

### 后端可插拔

`--backend` 四选一，上层逻辑（人设、记忆、桌宠 UI）跟模型无关，换模型不用改代码：

- `torch` —— 本机 PyTorch 跑 Haru-4B，**默认**，12 GB 显存就够
- `minicpm` —— **方案 B（瘦身）**：MiniCPM5-1B 文本大脑（权重约 2 GB）+ 离线 ASR 听 + TTS 嗓子说。
  不是原生双工（等 ASR 断句后再生成，延迟比 4B 高），必须配 `--tts-voice`（如 `cosyvoice:qiuku`，
  本机要有 CosyVoice，路径可用 `HARU_COSY_VOICE_ROOT` 指定）。`scripts\start_backend.cmd` /
  `scripts\start_chat.bat` 在检测到 MiniCPM5-1B 与 CosyVoice 时会自动用它，否则回退 Haru-4B；
  设 `HARU_LAUNCH=4b` 可强制回退。
- `llama` —— Haru-122B-A10B（GGUF），48~72 GB 量化包，步骤见 [docs/deploy-122b.md](docs/deploy-122b.md)
- `vllm` —— realtime WebSocket 服务

`--backend auto`（默认）会在启动时问你要 4B 还是 122B；非交互场景直接用 4B。

---

## 目录结构

```
main.py                 后端入口（对话 / ASR / 模型 / MCP 事件）
ui_server.py            本地 HTTP + SSE，桌宠壳从这里拿台词和嘴型
pet/                    核心：对话、记忆、人设卡、麦克风、事件、MCP
desktop/                桌宠壳（Win32 窗口、WebView2、CDP 注入、菜单）
ui/                     前端页面（2D 精灵 / 3D 桌宠 / 性格音色页 / 记忆页）
art/                    美术素材与出图请求
assets/                 参考音（Kokoro 合成）、角色 PSD
scripts/                启动、自检、音色工具、模型下载
docs/                   设计文档、踩坑复盘、调优实测数据
tools/ninja/             编译 122B 后端用的 ninja（Windows 二进制）
```

模型权重（`models/`）和官方仓库（`vendor/`）**都不在仓库里**，用上面的 setup /
download 脚本自己拉。

---

## 音色

参考音决定她听起来是谁。仓库里带的 `assets/voice.wav` 是用
[Kokoro-82M-v1.1-zh](https://huggingface.co/hexgrad/Kokoro-82M-v1.1-zh)（Apache-2.0）
合成的 21 秒女声，可以自由分发。

想换一个，把开源 TTS 依赖装上，本地生成候选：

```powershell
.venv\Scripts\python.exe -m pip install -r requirements-voice.txt
.venv\Scripts\python.exe scripts\make_voice_candidates.py   # 55 个中文女声 + 基频
.venv\Scripts\python.exe scripts\make_voice_shifted.py      # 升调变体（补偿模型压低音高）
.venv\Scripts\python.exe scripts\build_voice_audition.py    # 生成试听页
.venv\Scripts\python.exe scripts\set_reference.py assets\voices\kokoro\zf_073.wav
```

试听页在 `assets/voices/kokoro/audition.html`（本地生成，不在仓库里）。

也可以用自己的声音：录 3 秒到 3 分钟的中文，`.venv\Scripts\python.exe
scripts\record_voice.py`，或者直接把 wav 丢给 `scripts\set_reference.py`。

---

## 记忆

长期记忆落在 `pet/memory.jsonl`（本地文件，**不在仓库里**）。后端同时记两边：
你说的和她说的；重启后还在。

- 事实卡：她记住的关于你的事
- 历史对话：按时间窗进提示词
- 人设：4 套预设，也可以在 `ui/persona-memory.html` 里手改

要清干净：`scripts\clean_memory.py`。

---

## 让 Agent 给她派话

桌宠暴露了一个 MCP server，外部 Agent（Claude Code、Cursor……）可以直接让她说话：

```powershell
scripts\start_mcp.bat
```

可用工具：`haru_say`（派台词）、表情、气泡等。后端也有 HTTP 接口，
`pet/agent_bridge.py` 里是协议细节。

---

## 常见问题

**她完全听不见我说话**
麦克风选错设备 = 她什么都收不到。先 `main.py --list-mics` 看编号，再
`main.py --mic-device 编号`。启动时默认会做 2 秒自检挑电平最高的真麦克风
（`--no-mic-probe` 可关）。

**端口 8999 被占 / 收不到事件**
重启前先把旧的后端窗口关掉（Ctrl+C）。代理会劫持 localhost，
所以本地访问要设 `NO_PROXY=127.0.0.1,localhost,::1,0.0.0.0`（启动脚本已内嵌）。

**气泡把她整个罩住了 / 说到一半被掐断**
这两类问题都改过并且有回归测试兜着，见
[docs/fix-cutoff-v3.1.md](docs/fix-cutoff-v3.1.md) 和
[docs/v3.3-voice-polish.md](docs/v3.3-voice-polish.md)。

**聊天时她会自己打断自己**
`--eop-bias` 是真旋钮（越大越爱插话），默认 0.8 是一堆实测里磕巴最少的值。

**`.bat` 脚本命令行被切碎了**
批处理必须是 CRLF 换行，否则 cmd 会把命令行拆开执行。

**改名**
名字的唯一真源在 `pet/petname.py`，改完用
`scripts/rename_pet.py --new-name 新名字 --short 简称` 一键改全仓库。

---

## 开发

```powershell
scripts\selftest.bat                                    # 整体自检
.venv\Scripts\python.exe scripts\selftest_v3.py       # v3 契约
.venv\Scripts\python.exe scripts\test_character_swap.py  # 换角色端到端
.venv\Scripts\python.exe scripts\test_pet_menu.py        # 真弹一次右键菜单
.venv\Scripts\python.exe scripts\rename_pet.py --check    # 改名一致性
```

改完记得跑一遍 `scripts/selftest.bat`。桌宠壳是零全局钩子的纯轮询实现，
别往里塞键盘钩子。

---

## 许可与致谢

本仓库代码以 **MIT** 协议发布，见 [LICENSE](LICENSE)。

第三方组件与素材的授权说明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)：

- **Haru**（语音模型与推理栈）—— Apache-2.0，`higurashi-ai/Haru`，setup 时 clone
- **Kokoro-82M-v1.1-zh**（参考音）—— Apache-2.0，`hexgrad/Kokoro-82M-v1.1-zh`
- 角色美术与 3D 模型 —— 本仓库作者原创
