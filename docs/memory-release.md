# 退出后内存腾不出来 —— 根因与修法

## 症状

右键点小秋裤 → 「退出桌宠」 → 窗口没了，但**内存一点没降**，
122B 的模型还在后台占着几十 GB。

## 根因：退出的是「窗口」，不是「后端」

Haru 是两个独立进程：

| 进程 | 是什么 | 退出桌宠时 |
|---|---|---|
| `desktop/pet_window.py` | 桌宠窗口（画图、接 SSE、弹菜单） | **退了** |
| `main.py --backend llama` | 后端（122B 模型 + TTS + 麦克风 + HTTP 服务） | **照跑不误** |

所以「退出桌宠」只关掉了看得到的那部分。真正占内存的是后端进程：

- 内存：约 **43 GB**（专家层在主机内存里）
- 显存：约 **17 GB** / 24 GB（IQ2_S-IQ4_XS 的层在 GPU 上）

而且原来**没有任何入口**能把它停掉：菜单里只有「隐藏桌宠」「静音」「退出桌宠」，
后端既没有 `/shutdown` 端点，也没有命令行脚本。于是「退出」之后内存就永远挂着。

## 修法

### 1. 后端加 `/shutdown` 端点（`ui_server.py`）

```python
def set_shutdown_target(fn) -> None:
    """注册「让整个后端收工退出」的回调。"""
```

`POST /shutdown` → 先回 200 JSON（客户端要拿到确认），再用守护线程延迟 0.3s 调回调。
**先响应再停**：顺序反了客户端拿不到 200，还会把 serve_forever 一起停掉。

### 2. 主循环收工（`main.py`）

```python
_stop = threading.Event()
set_shutdown_target(_stop.set)
...
while not _stop.is_set():   # 原来�� while True:
```

`/shutdown` → `_stop` 置位 → 主循环下一轮（最多 0.5s，麦克风 read 的超时）退出 →
`finally` 里 `audio.stop()` / `dialogue.stop()` / `mic.stop()` / `player.stop()` /
`agent.stop()` / `srv.shutdown()` 依次执行 → 进程退出 → 内存和显存全部还回系统。

### 3. 桌宠加菜单项（`desktop/pet_window.py` + `desktop/tray.py`）

- 新命令号 `CMD_QUIT_RELEASE = 1007`
- 桌宠身上右键菜单 + 托盘菜单都加「退出并释放后端内存」
- 选它 → 打 `/shutdown` → 后端收工 → 窗口退出

**为什么不在菜单回调里直接发 HTTP**：托盘菜单是在窗口过程（window proc）里调的，
塞个网络请求进去会卡住窗口。所以 `on_menu` 只置一个标记，
主循环下一轮再处理 —— 托盘路径和身上菜单路径共用同一段逻辑。

### 4. 普通「退出桌宠」现在会提醒

只关窗口的话，会打一行日志告诉老大后端还占着内存、要用哪个菜单项。

## 菜单项顺序的坑

菜单在屏幕下方放不下时，Windows 会**向上翻转**，此时鼠标抬起的位置正好落在菜单最后一项上
（右键不移动就松开 = 直接选中那一项）。所以最危险的那项**不能放最后**：

- 改之前：最后一项是「退出桌宠」
- 改之后：**「退出桌宠」留在末位**，把「退出并释放后端内存」放在它上面

## 怎么用

```
右键小秋裤 → 退出并释放后端内存
```

或者托盘图标右键 → 同一项。

窗口已经关掉了、后端还在跑的时候，用命令行：

```powershell
& 'D:\WorkSpaces\MiniMax\Haru\.venv-clean\Scripts\python.exe' 'D:\WorkSpaces\MiniMax\Haru\scripts\stop_backend.py'
```

## 实测

| | 之前 | 之后 |
|---|---|---|
| 后端进程 | 2 个 | **0 个** |
| 内存 | 43.5 GB | **0 GB** |
| 显存 | 17506 MiB | **3472 MiB**（只剩系统自己的） |
| 桌宠进程 | — | 0 个（干净退出） |

后端日志收尾：

```
[main] 播放空转 19 次 / 丢帧 0 次（都应为 0 附近，否则声音会断续）
[main] 收到 /shutdown：后端已收工，模型占用的内存/显存已释放。
```

## 自检

```powershell
python scripts/test_shutdown.py    # /shutdown 端点：200 + 回调确实被调用
python scripts/test_pet_menu.py    # 菜单结构 + 真弹一次菜单
```

`scripts/test_shutdown.py` 起一个只有 HTTP 服务的空壳（端口 8977），
注册一个假的「收工」回调，验证返回 200、回调被调用、服务能关掉 —— 不碰真的 122B 后端。
