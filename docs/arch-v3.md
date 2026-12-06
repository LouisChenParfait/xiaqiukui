# Haru 桌宠 v3 架构

> 2026-12-06 重构。目标：把用户实测的五个问题（说话不连贯 / 不能顺畅沟通 / 没有记忆 /
> 说不完话就中断 / 说话太絮叨）从根上解决，并把 KuroCat 那种「浮在桌面上的动画 +
> 接很多 Agent 的 MCP」形态补齐。

## 一、五个问题的代码级根因与修法

| 症状 | 真正的根因 | v3 修法 | 落在哪个文件 |
|---|---|---|---|
| 说不完话就中断 | 模型推理 75~110ms < 播放帧 133ms，帧比播放快。AudioPlayer.push 队列满时丢最旧的一帧，丢的正是句子开头 | 模型产帧按音频时钟节拍（Dialogue._pace），队列永不溢出，一帧不丢 | pet/dialogue.py, pet/player.py |
| 没有记忆 | 记忆只在重建会话时注入，而 chat 模式默认永不重建 → 记忆从没进过活会话；只记团团的单向发言；写盘时还只留最近 60 条 | 会话长期存活，靠软重建把记忆灌回去；双向记录；JSONL 只追加不截断；另加事实卡 | pet/memory.py, pet/dialogue.py |
| 记忆是乱的 | 每个有文字的帧都 append 一次 → 存进去全是「我刚 / 我刚才 / 我刚才想」 | 按轮记：一轮话结束才记一条完整发言 | pet/dialogue.py |
| 说话太絮叨 | 角色卡 backchannel=high（附和词多），人设里又写着「常常说到一半就忘了要说什么」「没头没尾」—— 是人设在教它絮叨 | 角色卡重写：附和降到「少」，人设改成「听得懂、在回应、不重复、说完就停」；再加断句 + 去重 + 限长兜底 | pet/card.py, pet/utterance.py |
| 说话不连贯 | 气泡逐帧刷碎片文本；模型每次开口都重建会话，KV cache 被清空，上下文全丢 | 文本先拼成完整句再显示；会话长期存活，只在软重建时刷新 | pet/utterance.py, pet/dialogue.py |
| 不能插话 | 只能等它说完 | 用户一开口就立刻掐掉音频，模型那边靠全双工自然收声 | pet/dialogue.py |

## 二、模块

```
pet/
  utterance.py    文本管线：碎片 -> 整句 -> 去重 -> 限长
  card.py         角色卡 v2：4 套人设 + 记忆注入
  memory.py       分层记忆：对话轮 + 事实卡 + 追加写
  backend.py      Haru 后端抽象：torch / llama / vllm 三条路，一套接口
  dialogue.py     对话主管：轮次状态机 / 背压 / 插话 / 软重建
  agent_bridge.py HTTP MCP server + 多家 agent hook 解析（KuroCat 式）
  bridge.py       旧的事件桥（保留，路线 A）
  brain.py        事件 -> 台词（规则 / MCP）
  events.py       事件源（nvidia-smi / git / 空闲）
  mic.py          麦克风 + VAD + 自动挑麦
  player.py       24kHz 播放 + SpeechGate + 静音 + 丢帧计数
  mcp_protocol.py MCP stdio 最小实现
  mcp_server.py   stdio MCP server（给 Claude Code 等当工具用）
desktop/
  pet_window.py   原生透明分层窗口（零全局钩子）
  tray.py         托盘图标 / 右键菜单 / 开机自启 / 配置持久化
ui_server.py      静态页 + SSE（气泡 / 嘴型 / 状态）+ /mute + /say
main.py           v3 入口
scripts/
  selftest_v3.py  40+ 项自检，不需要模型
```

## 三、对话主管（pet/dialogue.py）

一次麦克风帧 = 133ms = 一次模型 step。v3 把「麦克风时钟」和「模型时钟」锁在一起：

```
麦克风帧 -> backend.step(pcm) -> 放行判定 -> 推音频(带背压) -> 攒文本 -> 收尾
```

- **轮次级放行锁定**：一轮话开始前判一次「用户近期有没有出声」，开口后锁到说完，
  中途不再逐帧重判（v1 逐帧重判 → 腰斩）。
- **背压**：模型产帧按 133ms 节拍，播放器队列永远不溢出。
- **插话**：voiced=True 且正在说话 → 清空播放队列 + 本轮作废。
- **软重建**：轮数到 soft_rebuild_turns（默认 12）或空闲超过 idle_rebuild_seconds
  （默认 300s）时，用带记忆的新角色卡重建会话。会话上下文不丢，记忆刷新。
- **说话锁**：外部（MCP agent）让团团伙话时，开一个「照说」短会话（把台词写进
  情境让它原样说），说完再把聊天会话接回去。

## 四、记忆

pet/memory.jsonl（可用 HARU_MEMORY 环境变量覆盖），只追加不截断：

```json
{"ts": 1730000000.0, "type": "turn", "speaker": "user", "text": "今天在调桌宠"}
{"ts": 1730000001.0, "type": "fact", "text": "老大在做一个叫 Haru 的桌宠"}
```

注入角色卡时格式：

```
【你记得的事】
- 老大在做一个叫 Haru 的桌宠

【最近的对话】
老大：今天在调桌宠
团团：我知道呀

（以上只是你脑子里的背景，不要逐条念出来，也不要复述。）
```

最后那句括号是必须的——不写，模型会把记忆当台词念出来（v1 实测过）。

## 五、Agent 接入（KuroCat 式）

pet/agent_bridge.py 起一个 HTTP MCP server：127.0.0.1:27420/mcp

| 工具 | 作用 |
|---|---|
| get_system_status | 查本机运行状态 |
| get_pet_mood | 查桌宠状态 |
| haru_say | 让桌宠说一句话（真出声 + 气泡 + 表情） |
| pet_remember | 记一条长期事实，下次聊天带上 |

另外 POST /hook 收各家 agent 的生命周期事件（Claude Code / Codex / Cursor /
Gemini / WorkBuddy / DeepSeek / 千问 / Copilot 等），自动认出是哪个 agent，
把工具名映射成「写代码中…」「运行命令中…」这类文案。

接法示例（Claude Code 的 MCP 配置）：

```json
{
  "mcpServers": {
    "haru-pet": { "type": "http", "url": "http://127.0.0.1:27420/mcp" }
  }
}
```

## 六、命令行

```
main.py                              自由对话（默认就是聊天模式）
main.py --persona sharp             换人设：tuan / sharp / quiet / anchor
main.py --backend llama             换后端：torch / llama / vllm
main.py --mock                      不加载模型，只验证链路
main.py --no-barge-in               不许插话打断
main.py --soft-rebuild-turns 6      更频繁地把记忆灌回会话
main.py --list-personas             看人设
main.py --list-backends             看后端怎么选
main.py --list-mics                 看麦克风
```

## 七、已知限制

- **用户说的话没有转写**。Haru 自己能「听懂」，但应用层拿不到老大的原话，
  所以记忆里老大那侧只有事实卡和 VAD 分段，没有逐句文本。
  想补上：装个 sherpa-onnx 离线 ASR（本机已装 sherpa_onnx，只差模型文件），
  接到 Dialogue(asr=...) 即可。
- haru_say 会重建会话（Haru 的角色卡建好就固定，没法在活会话里插指定台词），
  频繁调用会有预热开销。
- vLLM 后端的 WebSocket 事件名按官方 README 实现，**没有连真服务器验证过**
  （本机没有多卡环境）。用之前请先 vllm serve ... --omni 起服务再连。

## 八、人设怎么写才不絮叨（实测结论，本节最值钱）

用本机 Haru-4B 实测了 11 种人设写法（scripts/exp_prompt.py / exp_prompt2.py /
exp_prompt3.py），同一模型、同一参考音，只看开口第一句话：

| 写法 | 模型输出 | 结论 |
|---|---|---|
| A 长篇分条人设 | 团团是老大电脑里的小伙伴。他软乎乎的，慢半拍… | **模型把角色卡逐字念了出来** |
| B 描述式人设 | 兄弟，你已经很久没有出现在我的面前了。 | 干净的人话 |
| E 描述式 + 祈使句规则 | 大大的爱 是一颗颗小颗的心 | 追加规则会让输出退化 |
| K 描述式 + 叙述式约束 | 好，老大，你跟我 从 从 从 一而始。 | 出现重复退化 |
| M 描述式 + 结构化记忆块 | 老大的话让团团又听得非常的清楚 团团的心情也非常的轻松 | **模型开始对着记忆说话** |
| L 描述式 + 叙述式记忆 | 今天呢，我要来给你捣乱。 | **全场最佳** |

Haru-4B 是 base model，**规则是会被引用的**：人设里写「你一次只说一件事」，
它就真的说「他只会说一件事」。所以 v2.1 的写法是：

1. **人设 = 短描述段**，像介绍一个人，不写条款清单。
2. **记忆 = 一句白话**，不用【记忆】这种结构化块。
3. 行为约束（别重复、说完就停、别复述）**不写进人设**，交给：
   - backchannel 降到「少」
   - 文本管线（断句 / 去重 / 限长 / 过滤纯标点）pet/utterance.py
   - 对话主管的轮次状态机 pet/dialogue.py

换句话说：**「絮叨」一半是人设写坏的，一半是显示方式坏的。**
这也是为什么 v3 把角色卡整个重写，而不是在旧卡上打补丁。

### 称呼

`--user-name` 可以改它怎么称呼你（默认「老大」）。

## 九、麦克风这条线（v3.1）

用户实测：麦克风接在 USB 声卡（USBAudio2.0）上，探针两次量到完全不同的电平
（不说话 0.00006 / 说话 0.0077），阈值固定 0.008 时就时灵时不灵。

v3.1 的三条改动：

1. **增益加在判定之前**。v1/v2 把 --mic-gain 加在 VAD 之后，「小声 -> 判不出说话 ->
   不加增益」是个死循环。
2. **自动增益 AGC**：用与增益无关的**信噪比**识别「在不在说话」，据此把说话声
   拉到目标电平（默认 0.05，最高 50 倍）。所以判定与增益互不干扰，安静声卡也能用。
3. **回声闸**：输出输入同一个声卡时，它会把自己的声音收进去并**自己打断自己**
   （正是用户报的「话说一半就断」）。它说话期间只有超过阈值×echo_guard 的
   信号才算真插话，默认 3 倍，--echo-guard 1 可关。

另加**实时电平表**（每秒一行）：

```
[mic] rms=0.09250 底噪=0.00001 信噪=6358.9x 增益x7 | 有声 69/104 帧 | 阈值 0.008
```

「有声 N/M 帧」一直是 0 就说明麦没接对或没说话，直接加 --mic-gain 8。
