# 在这台机器上跑 Haru-122B-A10B-Preview

> **状态（2026-12-06 深夜）：122B 已经在本机跑通并出声。**
> 语言模型跑在 llama.cpp（自编 CUDA 版），音频头和 codec 跑在 torch/GPU。
> 实测：模型就绪 28.8s，单帧 87ms（实时预算 133ms），她说出了完整的中文句子。

## 一、现在的状态

| 东西 | 状态 | 位置 |
|---|---|---|
| `IQ2_S-IQ4_XS` 量化（48.5GB） | ✅ | `models\Haru-122B(IQ2_S + IQ4_XS)` |
| `NVFP4` 量化（72.3GB） | ✅ | `models\Haru-122B(NVFP4)` |
| GGUF 仓库共用文件 | ✅ | `models\Haru-122B-GGUF\`（config/tokenizer/codec） |
| `haru_llama` Python 包 | ✅ | pip editable 装自 `D:\AI_TTS\Haru\vendor\Haru\haru_llama` |
| llama.cpp 后端（CUDA） | ✅ | `models\.haru_llama\libharu_llama.so`（65MB） |
| 本地 CUDA 13.4 工具链 | ✅ | `models\.haru_llama\cuda13\`（不装系统） |
| MSVC / CMake / Ninja | ✅ | VS 生成工具 2026 + `.venv-clean\Scripts\cmake.exe` + `tools\ninja` |

## 二、跑起来

```powershell
scripts\start_122b.bat
```

**带日志的版本**（调试必备：stdout = 程序诊断，stderr = llama.cpp 的图打印噪音）：

```powershell
scripts\start_122b_logged.bat --mic-device USBAudio2.0
Get-Content logs\haru-122b.log -Encoding UTF8 -Tail 40   # 程序自己的诊断
Get-Content logs\haru-122b.err.log -Tail 10             # llama.cpp 的噪音
```

等价于：

```powershell
.venv-clean\Scripts\python.exe main.py --backend llama `
    --llama-quant IQ2_S-IQ4_XS `
    --gguf D:\WorkSpaces\MiniMax\Haru\models\Haru-122B-GGUF `
    --reference assets\voice.wav
```

只验证模型本身（不说话，只看它能不能加载 + 前向）：

```powershell
.venv-clean\Scripts\python.exe scripts\verify_122b.py       # 加载 + 一次前向
.venv-clean\Scripts\python.exe scripts\verify_122b_talk.py  # 真的说一句中文
```

## 三、目录为什么这么摆

`haru_llama` 认的是 **HF 上那个 GGUF 仓库的结构**（`haru_llama/model.py`）：

```
Haru-122B-GGUF/
  config.json  tokenizer.json  tokenizer_config.json  codec.safetensors   <- 两个 build 共用
  IQ2_S-IQ4_XS/   *.gguf  +  Haru-122B-A10B-Preview-IQ2_S-IQ4_XS-audio.safetensors
  NVFP4/          *.gguf  +  Haru-122B-A10B-Preview-NVFP4-audio.safetensors
```

你下的两个文件夹名字对不上，所以这里用 **junction（目录联接）** 指过去——
**一个字节都没动**，你原来那两个文件夹还在原地：

```
models\Haru-122B-GGUF\IQ2_S-IQ4_XS  ──junction──►  models\Haru-122B(IQ2_S + IQ4_XS)
models\Haru-122B-GGUF\NVFP4         ──junction──►  models\Haru-122B(NVFP4)
```

共用文件是 `scripts\fetch_gguf_extras.py` 补的，一共 2.5GB：
`codec.safetensors` 1.37GB + NVFP4 的 `audio.safetensors` 1.08GB + tokenizer。

## 四、本地 CUDA 13.4 工具链（为什么需要它）

本机装的 CUDA 12.8 **编不动**：VS 2026 的 MSVC 是 19.5x，CUDA 12.8 的 `cudafe++`
在解析 CUDA 头文件时直接崩（`ACCESS_VIOLATION`），换 MSVC 14.51/14.52、
换 `-std=c++17/20`、加 `/utf-8` 都一样崩。MSVC 自己的 STL 也写着
「expected CUDA 13.2 / 13.4 or newer」。

所以不用装系统 CUDA：NVIDIA 的 **Windows 组件 zip** 拼一个本地工具链出来，
放在 `models\.haru_llama\cuda13\`：

```powershell
.venv-clean\Scripts\python.exe scripts\fetch_cuda13_toolkit.py
```

它下载并合并这些组件（官方 redistrib，共约 500MB）：

| 组件 | 作用 |
|---|---|
| `cuda_nvcc` | nvcc / cudafe++ / ptxas |
| `libnvvm` | cicc + libdevice（CUDA 13 里从 nvcc 拆出来了） |
| `cuda_cudart` | CUDA 头文件 + cudart.lib + cuda.lib |
| `cccl` | thrust / cub（ggml-cuda 的 sum/mean/ssm-scan 要） |
| `libcublas` | cublas / cublasLt 头文件与库 |
| `cuda_nvml_dev` | nvml.h（ggml-cuda.cu 要） |
| `cuda_crt` | host_config.h 等 |
| `cuda_cuobjdump` | 工具 |

## 五、编译 llama.cpp（只做一次）

```powershell
scripts\build_122b_backend.bat
```

它做四件事：

1. `git` 拉 llama.cpp 到固定 commit `66a3b01b0a243f119b144abfa7122b1677ea9114`；
2. 打两个 patch（router bias / hidden states only）；
3. `cmake -G Ninja -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89`，
   编译器指向本地 CUDA 13.4；
4. 产出 `libharu_llama.so`（约 65MB）。

**git 拉不动的话**（本机全局配置把 github.com 改写到了 ghproxy 镜像，那个镜像很慢）：

```powershell
$env:GIT_CONFIG_GLOBAL = 'NUL'      # 忽略全局配置里的 insteadOf 改写
git -C models\.haru_llama\llama.cpp remote set-url origin https://github.com/ggml-org/llama.cpp.git
```

## 六、Windows 上改了五处（上游只验证过 Linux/macOS）

在 `D:\AI_TTS\Haru\vendor\Haru\haru_llama`：

1. `csrc/CMakeLists.txt`：Windows 上共享库默认叫 `haru_llama.dll`，
   而 `build.py` / `engine.py` 都找 `libharu_llama.so` → 加了
   `set_target_properties(haru_llama PROPERTIES PREFIX "lib" SUFFIX ".so")`。
2. `engine.py`：`os.sched_getaffinity` 是 Linux 专有 → Windows 上改用 `os.cpu_count()`。
3. `engine.py`：Python 3.8 起 ctypes 不再走 PATH 找依赖 DLL → 加了
   `os.add_dll_directory`（自动找 `models\.haru_llama\cuda13\bin\x64`）。
4. `csrc/bridge.cpp`：MSVC 默认不导出符号（Linux 的 ELF 才是全导出）→
   给 6 个 C ABI 函数加 `__declspec(dllexport)`。
5. `build.py`：加了 `--generator` / `--cmake-arg` / `--no-cuda`，
   Windows 上才能用 Ninja（VS 生成器要 CUDA 的 VS 集成组件，新版 CUDA 不带）。

## 七、实测数字（本机：RTX 4090D 24GB / 95.8GB 内存 / 32 逻辑核）

| 指标 | 实测 |
|---|---|
| llama.cpp 加载模型 | 14.2s（mmap，不占满内存） |
| 后端就绪（含音频头/codec 上卡） | 28.8s |
| 语言模型单步解码 | 中位 35ms |
| 整帧（LM + 音频头 + codec） | 87ms / 133ms 预算 |
| 显存占用 | 约 3.5GB（非专家权重在卡上，专家在内存） |
| 主机内存 | mmap 48.5GB 文件，页缓存可回收 |

llama.cpp 这条路**每帧要读 8 个专家**，吃 CPU 核心和内存带宽。
单帧超过 133ms 就不是实时的，她会「反应变慢」——这是硬件到顶了，不是 bug。
官方只保证「RTX 4090 + 64GB 内存能跑」，没保证实时。**想要快就留在 4B。**

## 八、第一次启动要等（别以为卡死了）

第一次启动时，系统要把 48.5GB 的 GGUF 从磁盘读进页缓存，本机磁盘约 **270MB/s**，
所以**要等 2~3 分钟**，这期间进程几乎不烧 CPU（是在等盘）。之后每次启动都是 14s。

代价是内存：页缓存吃掉约 48GB，**空闲内存会掉到 10GB 左右**。
这时候别开吃内存的大程序，否则模型会被挤出缓存，下次启动又要重读一遍。

## 九、「她说话没声音，只有头顶上有字」（v3.4 修复）

用户报的现象：她能听见、能对话，但**有的时候说的话没有声音**，只剩气泡上的字。

### 根因（三条证据串起来）

1. 真机落盘的打断样本（`models\.haru_llama\echo_cases\case_*.npz`）显示，
   **每一次打断发生时，她自己刚播出的那一秒音频都是空的**（`out_rms=0.0000`）。
2. `scripts\probe_122b_levels.py` 量到 122B 的帧结构：
   一轮话是「文字帧 0~9（几乎同时带字音）+ 十几个纯 pad 帧（真正的字音）」，
   也就是说**整句话的音频在头 1.3 秒里就全生成完了**。
3. 播放器有 **0.8 秒的抖动缓冲**（`--target-queue 6`）。
   于是她一开口，文字立刻上气泡，而声音还在队列里排着。

把三件事叠起来：**气泡的字已经显示了，声音还在队列里没播出去**。
这时候用户的说话（或任何大信号）被判成插话 → 打断 →
队列里那段还没播的音频被清掉 → **字留着，声音一次都没响过**。
而且打断后模型立刻起新一轮，同样的事再发生一次，于是变成「她一直没声音」。

### 改了什么

| 位置 | 改动 |
|---|---|
| `pet/dialogue.py` | **没出声的轮次不打断**：只有「这一轮的声音真的播出去过」才允许插话（等太久会自动放开） |
| `pet/dialogue.py` | **文字等声音一起上气泡**：没出声时文字先攒着，出声了才放给前端；整轮都没出声就把文字丢掉（宁可什么都不显示，也不显示「有字没声」） |
| `pet/player.py` | 每帧带「属于哪一轮」的标签，对话主管据此判断「用户到底听见没有」；打断淡出后把余音丢掉（否则被打断的半句会在下一轮又冒出来） |
| `pet/echo.py` | 包络相关改成**全延迟范围**独立搜索，方向修正为 `tm - lag`（原来只在波形相关的 best_lag 附近 ±40ms 找包络，真实环境里波形相关只有 0.2，包络相关跟着一起废掉） |
| `pet/backend.py` | Mock 后端的文字帧也带真声音（否则「文字等声音」这条路径在自检里测不到） |
| `pet/dialogue.py` | **模型跑飞自动收声**：有声音但 2.7 秒一个字都没说（122B 的 IQ2_S 会这样，听起来就是「回啸」）→ 直接收掉这一轮，并把播出的波形落盘到 `models\.haru_llama\playback\` |
| `pet/dialogue.py` | **没出字就不放声**：这一轮还没出过一个字时，模型的音频一律压成静音。122B 状态跑偏时会吐「没有字的长音」（实测 9.6kHz 削顶噪音，每轮 2.7 秒、一轮接一轮 = 用户听到的「回啸」），一个字都没有的声音本来就不该出喇叭 |
| `pet/dialogue.py` | 每一轮的帧结构落盘 `models\.haru_llama\playback\frames_*.txt`（token / 字 / 电平），「有字没声」到底是模型没出声还是播放环节吞了，看这个一眼就知道 |
| `desktop/pet_window.py` | 后端卡住时电平停更 → 说话动画只按电平选帧 → 整个 sprite 冻在同一帧（张着嘴不动）。现在电平 0.35s 没更新就改走时间轴，1.5s 没更新就闭嘴 |

### 怎么确认它好了

日志里看这三项（`logs\haru-122b.log`）：

```
[run] ... 播出声 0.182 | 打断 0 | 无声轮 0 | 本轮出声 True | speaking
[turn] 插话等待首个音：这一轮还没出声，先让她把话说完
```

- `播出声`：喇叭真正播出去的电平。她说话时应该在 **0.1~0.3**，是 0 就说明没出声。
- `本轮出声`：这一轮的声音已经真的播出去了（打断闸就看这个）。
- `无声轮`：出现「只有文字没有声音」的轮次数，正常应该长期是 0。
- `打断`：被插话打断的次数。真人在说话时它会涨（这才是对的）。

自己触发一句台词（不用等人说话）：

```powershell
.venv-clean\Scripts\python.exe scripts\mcp_say.py "今天天气不错呢"
```

## 十、测试桌宠前先关掉别的 llama 服务（重要）

本机 2026-12-06 出过一次「回啸 + 桌宠僵住 + 内存满」三连，根因不在桌宠：

```
llama-server --alias Hy-MT3-30B-A3B-Q8 -ngl 999 -c 16384 --port 8090
```

（`D:\llama.cpp\启动llama-翻译（混元MT3）.bat`，混元 MT3 翻译服务）
它自己占 **31GB 内存**，还 `-ngl 999` 把能上卡的层全搬上卡。

和 122B 同时跑的结果：

| | 关掉翻译服务时 | 翻译服务开着时 |
|---|---|---|
| 系统可用内存 | 35GB | **2.4GB** |
| 麦克风延迟 | 0ms | 1234ms（页缓存被反复换出） |
| 表现 | 顺畅 | 一阵阵地卡住、模型跑飞（回啸）、桌宠冻住 |

**跑桌宠之前先关掉翻译服务**（或者反过来：测桌宠时别开它）。
122B 的 48.5GB GGUF 靠页缓存才跑得快，内存一紧就疯狂换页。

## 十一、「有字没声」和「回啸」的真相（2026-12-07 定案）

### 11.1 有字没声 / 回啸：还是那两条规则

两件事都**不是播放环节的 bug**，是模型这轮的状态不对。
帧结构落盘（`models/.haru_llama/playback/frames_*.txt`）是判据：

```
# 有字没声（text 有、声音没有）——模型这轮根本没打算出声
  0  109747    呵呵              0.00001
  1  109747    呵呵              0.00001
  2  248076                    0.00001      <- 248076 = 静音 token

# 回啸（声音有、字没有）——模型吐的是 9.6kHz 削顶噪音
#   波形：play_degenerate_*.wav，rms 0.13、峰值 1.000（削死）、主频 9.6kHz
```

修法（两个方向各自处理）：

- 有字没声 → 文字扣住不放，气泡不显示（宁可不说，别「有字没声」）
- 没字有声 → 音频压成静音（别「没字乱叫」）
- 插话 → 只有这一轮的声音**真的播出去过**才允许打断

### 11.2 胡话（「诋毁你好」「嘿嘿嘿嘿」）：真因是记忆块，不是量化

**这一条推翻了这个文档上一版写的「换 NVFP4 能根治」。**

实测：IQ2_S 和 NVFP4 两种量化，胡话一模一样 —— 所以量化不是原因。

用同一模型、同一量化、同一参考音跑对照实验
（`scripts/exp_122b_prompt.py`，一次加载模型跑六组）：

| 组 | 提示词 | eop_bias | speak_first | 她说的 |
|---|---|---|---|---|
| A | 简单一句话 | 0.0 | 是 | 嗨，兄弟，我是你的桌面宠物秋裤。 你的 |
| B | 简单一句话 | 0.8 | 是 | 你猜我是什么？ 猜对了，我给你奖励。 |
| C | 角色卡 + 记忆 | 0.8 | 否 | **你嗯哈哈哈哈哈哈你好我是你电脑里的小秋裤…** |
| D | 角色卡 + 记忆 | 0.0 | 否 | **同上，还是复读** |
| E | 角色卡（无记忆） | 0.8 | 否 | 老大你在说什么啊 我听着听着我好像有点听不太清啊 |
| F | 角色卡（无记忆） | 0.0 | 否 | 同上，正常 |

**只有 C/D 胡，C/D 和 E/F 的唯一差别就是记忆块。**

闭环是这样的：

```
模型跑飞 -> 输出「诋毁你好」「嘿嘿嘿嘿」
  -> pet/dialogue.py 一字不差地写进 pet/memory.jsonl
  -> 下一轮 build_system_prompt 把这段当上下文喂回去（「你回了一句「…」」）
  -> 122B 是 base 模型，它**逐字复读**
  -> 更长的胡话再写进记忆 -> 越滚越坏
```

事故当天 `pet/memory.jsonl` 里 197 条发言全是胡话。

### 11.3 什么写法会让她复读

（`scripts/exp_122b_history.py` / `exp_122b_history2.py`）

| 写法 | 结果 |
|---|---|
| 引用她的原话（带引号） | **复读** |
| 只引用老大说过的话 | 复读（只是复读对象变了） |
| 改成不带引号的陈述句 | **还是复读** |
| 加一句「不要重复上面的句子」 | **还是复读**（base 模型不听劝） |
| 只给事实卡，不给历史原话 | 正常 |

结论：**提示词里不能出现她的原话**。改写法、加禁令都没用。

### 11.4 改了什么

- `pet/card.py`：加 `history_mode`，三种策略
  （`facts` 只给事实卡 / `quote` 带引号原话 / `narrate` 不带引号的概括）。
- `pet/dialogue.py`：`122B`（llama / vllm 后端）自动用 `facts`；
  `4B`（torch 后端）用 `quote`。可用 `--history-mode` 手动覆盖。
- `pet/sanitize.py`（新）：胡话检测。
  写入端拦跑飞的发言，读取端过滤已经落盘的胡话。
  判据：同字连排 >= 4、连续 >= 12 个汉字无标点、叠字占比 >= 50%、
  字种占比 < 0.34、全是语气词、和最近说过的话几乎一样。
  **不用「太短」当判据** —— 老大说「我叫张三」「任务完成」都很正常。
- `pet/memory.py`：写入前净化，读取时再滤一遍。
- `scripts/clean_memory.py`：清洗已有的记忆文件（先自动备份）。
  实测 202 行 -> 保留 45 行。
- 备份留在 `pet/memory_backup_20261207.jsonl`。

### 11.5 怎么确认它好了

```powershell
# 1) 看她说的是不是人话（这是判据）
Get-Content logs\haru-122b.log -Tail 40 -Encoding UTF8 | Select-String "turn"

# 2) 记忆里不该再有胡话
python scripts\clean_memory.py --dry-run   # 应该显示「删除 0」

# 3) 全套自检
python scripts\selftest_v3.py               # 全部通过
```

### 11.6 清掉胡话之后的新症状：她开始背角色卡

记忆清干净之后，出现另一种胡话：

```
「秋裤我是老大 我是老大的小伙伴我是秋裤的」   <- 一口气 93 字
```

这还是在背提示词，只是这次背的是**角色卡**而不是记忆。
base 模型的通病：提示词里有什么，它就顺着说什么。

修法（`pet/dialogue.py`）：**提示词回声闸**。

- 每轮出字时，比对这一轮的文字和当前提示词的**最长公共子串**；
  >= 6 个字就判定成「照抄提示词」。
- 命中就：这一轮的声音立刻淡出、一帧都不放，文字丢掉，不写进记忆。
- 正常话最多命中 2 个字（「老大」），背卡片能命中 7 个（「是老大的小伙伴」），
  阈值 6 不会误杀。

### 11.7 「只有后台在跑、没有形象」的真因

不是桌宠没启动，是**她待在另一块屏上**。

这台机器是两块 1707x960 的屏（物理 3840x2160，缩放 2.25）。
原来的逻辑只在**启动时**摆一次位置，
老大在右边屏干活、她停在左边屏，他看到的就是「只有后台在跑」。

而且「跟随鼠标所在屏幕」那段代码**从来没生效过**：
它自己定义了一个 POINT 结构体，而模块给 `GetCursorPos` 设的 argtypes 是
`LP_POINT` —— ctypes 抛类型不匹配的异常，被 `except Exception` 吞掉，
函数返回 None，于是「不在鼠标那块屏就挪过去」这条判断从来没跑过。

现在改成两件事：

1. `_cursor_monitor_rect()` 用 `wintypes.POINT` / `wintypes.RECT`（类型对上），
   并显式声明 `MonitorFromPoint` / `GetMonitorInfoW` 的 argtypes。
2. **实时跟随**：鼠标换到另一块屏，立刻把她按同样的相对位置挪过去；
   拖动她的时候不跟。

实测：

```
鼠标 (856,828) 在左屏   -> 她在 (1307,430)
鼠标挪到 (2400,400) 右屏 -> 她挪到 (3014,430)
鼠标放回 (856,828)     -> 她回到 (1307,430)
```

> 顺带记一笔：`ImageGrab` 截不到分层窗口（`WS_EX_LAYERED` + 
> `UpdateLayeredWindow`），截图里看不到她**不代表她没画**。
> 要确认她画出来了，用 `PrintWindow` 直接抓她自己的窗口
> （`PW_RENDERFULLCONTENT`），别信全屏截图。
## 十二、还欠着的

- 跟 4B 的对话质量对比，要真人试（尤其插嘴/附和/抢话这些节奏）。
- 122B 现在只拿事实卡，不拿「老大刚才说过什么」——短期记忆等于没有。
  想恢复记忆又不要复读，得走「事实化」：把对话压成事实句（像
  「老大今天在调桌宠的语音」）再当事实卡注入。
  这条路要单独做一轮实验（base 模型对事实句的复读风险比原话低，但没测过）。
- 麦克风积压：模型加载、软重建（重建整个会话）那几秒会把麦克风队列塞满，
  她会「按两秒前的旧声音回答」。已修：加载完和主循环卡住过（延迟 > 800ms）
  就把积压的旧帧丢掉（`pet/mic.py: flush()`）。
- 播放器缓冲深度：现在队列稳定在 1~5 帧（目标 6），偶发「播出空转」。
  想让缓冲更深就得让产出跑在麦克风前面（多 ~0.8s 延迟），本轮没做——
  真人听感上现在是顺的。
- 122B 的 `talk_test`（逐帧嘴型 + 气泡）还没在桌宠窗口里跑过。
