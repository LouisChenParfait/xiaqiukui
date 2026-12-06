# Windows 音频栈修复（需要管理员权限）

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
