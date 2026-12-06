# Windows 音频栈修复（需要管理员权限）


---

## 2026-12-07 补充：两个真机根因（已修）

### 根因 A：麦克风「声音自检」探针会把同进程的音频端点全部毒死

**现象**：后端启动后日志是

    [mic] 声音自检 2.0s：请现在对着麦克风说一句话…
    [AudioPlayer] 不可用：no output device (all candidates failed or timed out)
    [Mic] 不可用：no input device

—— 探针跑完，**输出和麦克风在同一个进程里都再也开不了**；
换一个进程开输出却是好的（scripts/check_audio.py 报 23 个可用端点）。

**原因**：pet/mic.py 的 probe_input_devices() 会**并行独占打开十几个输入设备**
（每个设备一个线程）。WDM-KS 端点是独占的，而且 USB 声卡的输入一旦被独占，
同设备的输出端点会跟着被封；探针关闭流之后驱动没有立刻释放锁，
于是这个进程剩下的生命里输出都开不了。

另外 WDM-KS 只能用非阻塞（回调）方式打开：blocksize=1024 走阻塞 API
直接报 Blocking API not supported yet，所以探针**根本开不了这个麦克风**
（探针白跑，还把输出害了）。

**修法**（pet/mic.py + main.py）：

1. 探针**跳过所有 WDM-KS 设备**；
2. 没指定 --mic-device 时，MicInput 自动回退到 WDM-KS 输入设备
   （优先名字带 USB 的），走 blocksize=1600 的回调路径 —— 这条路实测能开；
3. 探针改成**默认关闭**（--mic-probe 显式开启）。这台机器上只有一个真麦克风，
   探针既选不出来又有副作用，没理由默认跑。

**验证**：不带任何参数启动后端 ->
[AudioPlayer] 就绪：24000Hz 1ch + [Mic] 设备 #83 麦克风 (USBAudio2.0) @ 48000Hz ch=1 (Windows WDM-KS)，
两个设备同时在线。

### 根因 B：会话超过 32k 上下文会把整个后端带走

**现象**：后端在 2026-12-07 04:04 静默死亡，日志尾部是

    RuntimeError: the conversation is longer than the context of 32768 positions

这个异常从 pet/dialogue.py 的 feed() 一路冒到主循环外，**进程直接退出**。
桌宠窗口还活着，但后端没了 —— 没脑子、也没声音。

**修法**（pet/backend.py + main.py）：

1. BaseBackend.step() 捕获这个错误 -> 重开一个新会话（对话历史清零，
   人设和事实还在）-> 重试这一帧；
2. 主循环的 dialogue.feed() 外面再包一层 try/except：单帧出错不许带走后端，
   最多重建一次会话。

**注意**：这次死亡和音频无关 —— 凌晨 4 点那次是 Audiosrv 崩溃潮导致的，
输出开不了 + 麦克风独占把输出封死，两件事叠在一起。

---

本脚本修复 2026-12-07 凌晨反复出现的故障：
  - Windows Audio (Audiosrv) 反复崩溃（exit code 1067），一天崩 6 次；
  - 崩溃后所有**输出**端点失效（42 个输出设备全部打不开，MME/WASAPI/DS/WDM-KS）；
  - 输入端点正常（USB 麦克风走 WDM-KS 能用）。
表现就是桌宠「有字没声」：模型出声了（峰值 0.29）但喇叭不响。

崩溃关联的元凶：华硕 Armoury Device 的降噪引擎
  C:\Program Files (x86)\ASUS\ArmouryDevice\dll\MBLedSDK\NoiseCancelingEngine.exe
  由计划任务 \\ASUS\\NoiseCancelingEngine 拉起（它崩溃会拖垮 Audiosrv）。

## 用法

在**管理员** PowerShell 里跑：

```powershell
powershell -ExecutionPolicy Bypass -File scripts\fix_audio_stack.ps1
```

脚本做四件事（都可单独执行）：
  1. 禁用华硕降噪引擎计划任务（根因）；
  2. 重启 Audiosrv + AudioEndpointBuilder（重建端点）；
  3. 把默认输出/输入设备设回 Windows 推荐的；
  4. 复查：列出输出端点并各播 50ms 静音测试。

## 不用管理员权限的替代方案

  - 拔插一次 USB 声卡（会触发端点重建），
  - 或直接重启 Windows。

桌宠端已经做了兜底（见 pet/audio_recovery.py）：
  音频服务恢复后后台线程自动接管输出，不需要重启后端。
