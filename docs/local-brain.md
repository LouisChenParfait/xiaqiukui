# 本地模型大脑（MiniCPM5-1B，不走云端 API）

把 MiniCPM5-1B 接进项目里现成的 MCP 接缝，全程本地推理，不出网。

## 一句话结论

能接，而且接得比想象中干净：MiniCPM5-1B 的 `config.json` 写的是
`architectures: ["LlamaForCausalLM"]`，所以 **transformers 原生就能加载**，
既不需要 `llama_cpp`，也不需要 llama.cpp 二进制，更不需要 C++ 工具链
（本机没有 cmake/ninja/cl）。

## 用法

```powershell
# 事件台词改由本地模型出（默认是 --brain rule 固定模板池）
python main.py --brain local `
    --local-brain-model D:\hf_models\MiniCPM5-1B `
    --local-brain-device auto
```

`--local-brain-device auto` 的行为：显存够（>=3GB）就用 cuda，否则退回 cpu。
本机 122B 起来后 4090D 只剩 ~5.3GB，MiniCPM5-1B 是 1B 稠密模型，
bf16 权重约 2.2GB，能挤进去但很紧；显存再紧就自动落到 CPU（慢但不出错）。

## 接缝长什么样

项目里本来就有双向 MCP 接缝（`pet/mcp_protocol.py`），这次接的是 **Pet → Agent** 方向：

```
main.py --brain local
   └─ Brain(mode="mcp", mcp_direct=True)      pet/brain.py
        └─ MCPClient.call_tool("think", ...)  pet/mcp_protocol.py
             └─ spawn 子进程                    subprocess.Popen
                  └─ pet/local_brain_server.py  （stdio JSON-RPC）
                       └─ transformers 加载 MiniCPM5-1B → 本地推理
```

本地 server 暴露两个工具：

| 工具 | 作用 |
|---|---|
| `think` | 给一个情境，让模型以秋裤口吻说一句中文短句（事件台词用这个） |
| `chat` | 自由对话，可带 history |

它是一个**标准 MCP stdio server**，所以不只 Haru 能接，任何 MCP client 都能接。

## 为什么单独开一个进程

1. **显存互斥**：122B 起来后 4090D 只剩 ~5GB，本模型再挤进同一个进程就是自杀式分配。
2. **崩溃隔离**：本地模型炸了只带崩子进程，桌宠的 122B 会话不受影响。
3. **不卡主循环**：`MCPClient` 是同步阻塞的（`fut.result(timeout=30)`），推理必须离开桌宠主循环。

## 安全护栏

外部 agent / 本地模型给的台词是**不可信输入**，不能直接喂给秋裤伙的嗓子。

`pet/brain.py` 的 `_line_is_sane()` 在台词进「照说这一句」通道前拦一道：

| 判据 | 动作 |
|---|---|
| 有效字数 < 2 或 > 40 | 拦（长度按去掉标点空白后的字数算） |
| 同字连排 >= 4（「哈哈哈哈哈哈」） | 拦 |
| 句内复读（`sanitize.repeated_fragment`） | 拦 |
| 纯语气词（`sanitize.is_filler_only`） | 拦 |

拦下来就退回模板池（`TEMPLATES`），秋裤伙不会说出难听的话，
也不会把胡话灌进「照说」通道去冒险。

### 刻意不拦的两条

`sanitize.is_gibberish` 的「叠字」和「无标点长串」两条**没有**用在台词上。
它们是**记忆**的判据（防胡话进记忆后被复读），不是台词的判据。

实测踩过这个坑：模板池里的正常台词「嗡嗡嗡……它在干嘛呢，我听不懂。」
被叠字判据拦掉了。拿记忆的尺子量台词会误杀。

## 不阻塞主循环

本地模型推理要 1~3 秒。`main.py` 原来在主循环里同步调 `brain.decide(ev)`，
推理期间麦克风一帧不读 → 用户说的话直接丢掉。

现在 `--brain local` / `--brain mcp` 走后台线程（`main.py` 的 `_spawn_decide`）：

- 算台词丢进后台线程，算完塞回 `say_q`，主循环下一轮取出来让秋裤伙说
- 同一时刻只允许一个推理在跑（`_busy` 标志），本地模型是独占的，排队更稳
- `--brain rule`（默认）走原来的同步路径，零变化

## 这条路能干什么、不能干什么

**能**：事件驱动的台词。GPU 发烫、git 提交、长时间安静、外部 agent 汇报状态——
这些场合让本地模型根据运行时状态自己组织一句中文，比固定模板池自然得多。

**不能**：让秋裤伙「对话时更聪明」。这条路的下游是「外部指定台词 → 照说这一句」，
而秋裤伙日常对话用的是它自己 122B 里的 LLM。给 122B 外挂一个 1B 模型是**降级**
（122B 是 A10B，激活 10B 的 MoE），而且端到端语音模型的音频头绑死在自家 LM 的
hidden 空间上（`Haru-4B/config.json` 里 `lm.hidden_size=2560` 与 `head.hidden_size=2560`
一一对应），小模型的 hidden 驱动不了秋裤的嗓子。

所以：

- 想要「对话更聪明」→ 修记忆链（ASR 接进主循环 → user turn → 事实卡/摘要），
  秋裤伙自己就有「智力」，收益远大于换模型。
- 想要「事件台词别那么机械」→ `--brain local`，这就是它的主场。

## 权重

```
D:\hf_models\MiniCPM5-1B\
  config.json                    726 B
  generation_config.json         213 B
  tokenizer.json              9.89 MB
  tokenizer_config.json        94.4 KB
  special_tokens_map.json        551 B
  chat_template.jinja           9.06 KB
  model.safetensors.index.json  18.0 KB
  model-00000-of-00001.safetensors  2.16 GB
```

下载脚本：`scripts/fetch_minicpm5.ps1`（走 hf-mirror；
本机代理拦了 huggingface.co 的 `resolve` 端点，但 `api` 端点是通的）。

实测：加载 10.2s（cuda/bf16），单句生成 ~3s。

## 踩过的坑

### 1. Think 模式把台词吃光

MiniCPM5 默认是 Think 模式，模型先吐 `<think>...</think>`，48 个 token 全部消耗在
思考过程里，一句台词都没轮到，`clean_line` 返回空。

解法：`chat_template.jinja` 支持 `enable_thinking=False`（会预填一个空的
`<think></think>`）。

### 2. `MCPClient` 在 Windows 上按 GBK 解码

`pet/mcp_protocol.py` 里 `subprocess.Popen(..., text=True)` 没指定 encoding，
Windows 上默认 GBK。任何返回中文的 MCP server 都会在解码时炸
`UnicodeDecodeError`——`initialize` 因为是纯 ASCII 能过，`tools/list` 带中文描述就挂。

已修：显式加 `encoding="utf-8", errors="replace"`。

### 3. `PERSONA_PROMPT` 写成元组

```python
PERSONA_PROMPT = (
    "你是「秋裤」……",
    "但脑子清楚。",
)   # <- 括号里有逗号 = 元组，不是字符串
```

`str + tuple` 直接抛 `can only concatenate tuple (not "str") to tuple`。
解法：`"".join((...))`。

### 4. server 报错的 JSON 不能进台词

server 出错时返回 `{"ok": false, "error": ...}`。这串东西如果被当成「外部听说的
消息」拼进模板，秋裤伙会念出：

> （秋裤从外面听说的情况）{"ok": false, "error": "boom"}……所以我猜是这样的。

已在 `pet/brain.py` 里挡掉。

## 自检

```powershell
python scripts/test_local_brain.py              # 43 项，不加载模型
python scripts/test_local_brain.py --with-model  # 47 项，含真模型出话
```

覆盖：MCP 协议闭环 / `clean_line` 清洗规则 / `_extract_line` 解包 /
台词护栏 `_line_is_sane`（含 4 条真实模型台词放行）/ `Brain` 的 direct 与非 direct 分支 /
`MCPClient` UTF-8 解码 / 真模型出话。

## 改动清单

| 文件 | 改动 |
|---|---|
| `pet/local_brain_server.py` | 新增：本地模型 MCP server |
| `pet/mcp_protocol.py` | 修：`MCPClient` 强制 UTF-8 解码 |
| `pet/brain.py` | 加 `mcp_direct` 模式 + `_extract_line` + 台词护栏 `_line_is_sane` + 挡错误 JSON |
| `main.py` | 加 `--brain` / `--local-brain-model` / `--local-brain-device` / `--mcp-agent-command`；后台线程算台词 |
| `scripts/test_local_brain.py` | 新增：自检 |
| `scripts/fetch_minicpm5.ps1` | 新增：权重下载 |
