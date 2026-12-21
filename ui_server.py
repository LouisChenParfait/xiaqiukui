"""桌宠 UI 服务：静态页面 + SSE 事件推送。

浏览器打开 http://127.0.0.1:8999/pet-boy.html
Python 侧调用 emit(text, kind) 让秋裤说话。
无第三方依赖，只用标准库。
"""

from __future__ import annotations

import json
import os
import queue
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

UI_DIR = Path(__file__).resolve().parent / "ui"
_clients: list[queue.Queue] = []       # 文本气泡
_speak_clients: list[queue.Queue] = []  # 实时音素/嘴型驱动
_say_clients: list[queue.Queue] = []   # 后端消费的「让秋裤说」队列（/say -> 语音合成）
_lock = threading.Lock()

PET_STATE = "idle"          # 当前秋裤状态：idle / listening / speaking / reacting
_mute_target = None            # 播放器（托盘菜单的「静音」开关打 /mute 端点）
_character_target = None       # main.py 注册的「换角色」回调（人设/音色要重建会话）
_persona_memory_getter = None   # () -> list[str]，读当前长期记忆
_persona_memory_setter = None   # (items: list[str]) -> list[str]，落盘并返回最终保存的条目
_persona_memory_apply = None    # () -> None，保存后立刻重建会话并把新记忆灌进去
_current_character: dict = {}  # 当前生效的角色配置（给选择器页面回显）
_shutdown_target = None      # main.py 注册的「整个后端收工退出」回调（/shutdown 端点）
_backend_ready = False        # 模型真加载完了没（/status 的 ready 字段）



def set_mute_target(p) -> None:
    """注册播放器，让 /mute 端点能真的把声音关掉。"""
    global _mute_target
    _mute_target = p


def set_character_target(fn) -> None:
    """注册换角色的回调：fn(spec: dict) -> dict（返回实际生效的部分）。"""
    global _character_target
    _character_target = fn


def set_persona_memory_target(getter, setter) -> None:
    """注册长期记忆的读写回调。

    ui_server 不认识 MemoryStore，只认这两个回调 ——
    存储层（pet/memory.py）是别人并行实现的，接口可能再变，解耦掉。
    """
    global _persona_memory_getter, _persona_memory_setter
    _persona_memory_getter = getter
    _persona_memory_setter = setter


def set_persona_memory_apply_target(fn) -> None:
    """注册「保存后立刻生效」的回调：fn() -> None。

    桌宠那边负责重建会话、把新记忆灌进提示词。
    没注册也不影响保存 —— 只是要等下一轮对话才生效。
    """
    global _persona_memory_apply
    _persona_memory_apply = fn


_strategy_target = None       # main.py 注册的「军师状态」回调（/status 里看得见它有没有在算）


def set_strategy_target(fn) -> None:
    """注册军师状态的回调：fn() -> dict。

    只读不写：/status 只是把军师的内部统计（算了几次、耗时多少、
    最新的抓手是什么、有没有算失败）报出来，方便看清这条链路通没通。
    """
    global _strategy_target
    _strategy_target = fn


def set_shutdown_target(fn) -> None:
    """注册「让整个后端收工退出」的回调。

    只关桌宠窗口腾不出内存：122B 的模型 + TTS 还在后端进程里，
    占着几十 GB 内存和十几 GB 显存。这个回调让主循环收工，
    finally 把模型 / 音频 / 麦克风全放掉，进程退出，内存立刻还回系统。
    """
    global _shutdown_target
    _shutdown_target = fn



def set_backend_ready(v: bool) -> None:
    """模型到底加载完了没。

    HTTP 服务是**先** listen 的（模型还在加载，端口就已经通了），
    所以「端口能连」不等于「后端就绪」。start_all.bat 等的就是这个字段，
    不然桌宠会在模型还没上 GPU 时就以为一切就绪。
    """
    global _backend_ready
    _backend_ready = bool(v)

def set_current_character(spec: dict) -> None:
    global _current_character
    _current_character = dict(spec or {})


def emit_character(spec: dict) -> None:
    """通知桌宠窗口换形象（精灵表是桌宠侧的事，后端只管人设/音色）。"""
    payload = ("data: " + json.dumps({"state": "character",
                                     "sprite": spec.get("sprite", ""),
                                     "persona": spec.get("persona", ""),
                                     "voice": spec.get("voice", "")},
                                    ensure_ascii=False) + "\n\n")
    with _lock:
        for q in list(_speak_clients):
            try:
                q.put_nowait(payload)
            except queue.Full:
                pass


def set_pet_state(s: str) -> None:
    global PET_STATE
    PET_STATE = s or "idle"


def emit_say(text: str, kind: str = "agent_say") -> None:
    """agent / 外部触发的「让秋裤说这句话」：推给所有页面的气泡 + 订阅者的说话队列。"""
    emit(text, kind)
    payload = f"data: {json.dumps({'text': text, 'kind': kind}, ensure_ascii=False)}\n\n"
    with _lock:
        for q in list(_say_clients):
            try:
                q.put_nowait(payload)
            except queue.Full:
                pass


def subscribe_say(q: queue.Queue) -> None:
    with _lock:
        _say_clients.append(q)


def unsubscribe_say(q: queue.Queue) -> None:
    with _lock:
        try:
            _say_clients.remove(q)
        except ValueError:
            pass


def status_payload() -> dict:
    """供 MCP 工具 /api 调试用的运行状态快照。"""
    from pet.events import gpu_utilization, gpu_detail, latest_commit_time
    gpu = gpu_utilization()
    gpu_d = gpu_detail() if gpu is not None else ""
    ts = latest_commit_time(Path(__file__).resolve().parent)
    return {
        "pet_state": PET_STATE,
        "gpu": gpu,
        "gpu_detail": gpu_d,
        "last_commit_ts": ts,
        "ready": _backend_ready,
        "backend": "ok",
        "strategist": (_strategy_target() if _strategy_target else {}),
    }


def emit(text: str, kind: str = "", state: str = "") -> None:
    """给所有已连接页面推一句话。

    state: 可选的 agent 状态（working/waiting/done/error…）。
    桌宠窗口拿它当参数化渲染的情绪输入（PAD 目标值）。
    """
    payload = f"data: {json.dumps({'text': text, 'kind': kind, 'state': state}, ensure_ascii=False)}\n\n"
    with _lock:
        for q in list(_clients):
            try:
                q.put_nowait(payload)
            except queue.Full:
                pass


def emit_speak(state: str, phoneme: str = "", *, kind: str = "",
                 level: float = 0.0) -> None:
    """推实时说话状态给前端驱动嘴型。

    state: 'start' | 'frame' | 'end'
      - start: 开始说话，切到说话表情
      - frame: 每帧驱动嘴开合，phoneme 为该帧识别出的字
      - end:   说完，恢复 idle
    """
    payload = f"data: {json.dumps({'state': state, 'p': phoneme, 'kind': kind, 'lv': round(float(level), 4)}, ensure_ascii=False)}\n\n"
    with _lock:
        for q in list(_speak_clients):
            try:
                q.put_nowait(payload)
            except queue.Full:
                pass


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _write(self, data: bytes | str) -> None:
        """写 SSE；写失败即为客户端断开，由上层统一收摊。"""
        self.wfile.write(data.encode("utf-8") if isinstance(data, str) else data)
        self.wfile.flush()

    def _sse(self, bucket: list[queue.Queue], hello: bytes = b"") -> None:
        """通用 SSE 长连接：把本连接排队接到 bucket，循环推消息。

        浏览器刷新/关页时 socket 会断开，此时心跳 ping 或消息写入会抛
        ConnectionAbortedError(WinError 10053) / BrokenPipeError 等 OSError，
        属于正常收摊，必须静默处理，否则 socketserver 会打印一整坨 traceback。
        """
        q: queue.Queue | None = None
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            # 写阻塞的连接要能自己散掉：客户端不读了的话 socket 缓冲区会满，
            # _write 一直卡着，队列随之塞满，后端 emit() 会静默丢消息
            #（页面再也收不到新台词，气泡停在那句旧话上 —— 2026-12-20 真机）。
            # 给 socket 设写超时：卡住超过 30 秒就断开，客户端自己会重连。
            try:
                self.connection.settimeout(30)
            except OSError:
                pass
            q = queue.Queue(maxsize=64)
            with _lock:
                bucket.append(q)
            if hello:
                self._write(hello)
            while True:
                try:
                    msg = q.get(timeout=5)   # 5s 心跳，断线更快被发现并清理
                except queue.Empty:
                    # 心跳要走 data 行，不能是 SSE 注释：浏览器不把注释
                    # 交给 onmessage，前端就没法用「多久没收到消息」
                    # 判断这条连接是不是卡死了。
                    msg = b'data: {"kind":"ping"}\n\n'
                self._write(msg)
        except OSError:
            # 连接已断：正常退出，不打日志
            pass
        finally:
            if q is not None:
                with _lock:
                    if q in bucket:
                        bucket.remove(q)

    def do_GET(self):
        if self.path.startswith("/events"):
            self._sse(_clients, b"data: {\"text\":\"\\u79cb\\u88e4\\u5728\\u8fd9\\u91cc\\uff01\",\"kind\":\"back_online\"}\n\n")
            return

        if self.path.startswith("/speak"):
            self._sse(_speak_clients)
            return

        if self.path.startswith("/characters"):
            import json as _json
            from pet.characters import catalog
            body = _json.dumps(catalog(_current_character or None),
                              ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        # 精确匹配，别把 /persona-memory.html（静态页）也吃进来
        if self.path.split("?")[0].rstrip("/") == "/persona-memory":
            items = []
            if _persona_memory_getter is not None:
                try:
                    raw = _persona_memory_getter() or []
                except Exception as exc:
                    self.send_error(500, f"read failed: {exc}")
                    return
                if isinstance(raw, (list, tuple)):
                    items = [s for s in raw if isinstance(s, str)]
            try:
                from pet.memory import PERSONA_MAX_ITEMS as _max_items
            except Exception:
                _max_items = 12
            body = json.dumps({"items": items, "max_items": _max_items},
                              ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if self.path.startswith("/status"):
            import json as _json
            body = _json.dumps(status_payload(), ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if self.path.startswith("/voice/"):
            vid = self.path.split("?")[0].rstrip("/").rsplit("/", 1)[-1]
            from pet.characters import VOICES
            info = VOICES.get(vid)
            if not info:
                self.send_error(404)
                return
            f = Path(__file__).resolve().parent / info["path"]
            if not f.is_file():
                self.send_error(404)
                return
            data = f.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        name = self.path.split("?")[0].lstrip("/") or "pet.html"
        target = (UI_DIR / name).resolve()
        if not str(target).startswith(str(UI_DIR.resolve())) or not target.is_file():
            self.send_error(404)
            return
        data = target.read_bytes()
        ctype = {".png": "image/png", ".jpg": "image/jpeg", ".json": "application/json",
                 ".js": "application/javascript", ".css": "text/css"}.get(target.suffix.lower(), "text/html; charset=utf-8")
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        if self.path.split("?")[0].startswith("/mute"):
            try:
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length > 0 else b"{}"
                payload = json.loads(raw.decode("utf-8") or "{}")
            except Exception:
                self.send_error(400, "bad json")
                return
            muted = bool(payload.get("muted"))
            if _mute_target is not None:
                try:
                    _mute_target.muted = muted
                except Exception:
                    pass
            body = json.dumps({"ok": True, "muted": muted}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path.split("?")[0].startswith("/character"):
            try:
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length > 0 else b"{}"
                payload = json.loads(raw.decode("utf-8") or "{}")
            except Exception:
                self.send_error(400, "bad json")
                return
            from pet.characters import resolve
            cur = _current_character or {}
            if payload.get("character"):
                spec = resolve(character=payload.get("character"),
                               sprite=payload.get("sprite"),
                               persona=payload.get("persona"),
                               voice=payload.get("voice"))
            else:
                # 只改一轴时，另外两轴保持当前值——不能被预设悄悄重置
                spec = resolve(sprite=payload.get("sprite") or cur.get("sprite"),
                               persona=payload.get("persona") or cur.get("persona"),
                               voice=payload.get("voice") or cur.get("voice"))
                spec["character"] = cur.get("character", "tuan")
                spec["title"] = cur.get("title", "")
                spec["desc"] = cur.get("desc", "")
            applied = {}
            if _character_target is not None:
                try:
                    applied = _character_target(spec) or {}
                except Exception as exc:
                    self.send_error(500, f"apply failed: {exc}")
                    return
            set_current_character(spec)
            emit_character(spec)
            body = json.dumps({"ok": True, "spec": spec, "applied": applied},
                              ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path.split("?")[0].startswith("/persona-memory/apply"):  # 先判它，别被下面那条抢走
            # 请求体先读掉，不然 keep-alive 连接上会残留脏字节
            try:
                length = int(self.headers.get("Content-Length") or 0)
                if length > 0:
                    self.rfile.read(length)
            except Exception:
                pass
            applied = False
            if _persona_memory_apply is not None:
                try:
                    _persona_memory_apply()
                    applied = True
                except Exception as exc:
                    print(f"[ui] 人设记忆生效回调出错：{exc}", flush=True)
            body = json.dumps({"ok": True, "applied": applied}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path.split("?")[0].rstrip("/") == "/persona-memory":
            try:
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length > 0 else b"{}"
                payload = json.loads(raw.decode("utf-8") or "{}")
            except Exception:
                self.send_error(400, "bad json")
                return
            raw_items = payload.get("items") if isinstance(payload, dict) else None
            if not isinstance(raw_items, list):
                self.send_error(400, "items must be a list")
                return
            # 不是字符串的丢掉；空串和纯空白也丢掉
            items = [s.strip() for s in raw_items if isinstance(s, str) and s.strip()]
            if _persona_memory_setter is None:
                self.send_error(503, "persona memory not ready")
                return
            try:
                saved = _persona_memory_setter(items)
            except Exception as exc:
                self.send_error(500, f"save failed: {exc}")
                return
            if not isinstance(saved, list):
                saved = items
            final = [s for s in saved if isinstance(s, str)]
            body = json.dumps({"ok": True, "items": final}, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path.split("?")[0].startswith("/say"):
            try:
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length > 0 else b"{}"
                payload = json.loads(raw.decode("utf-8") or "{}")
            except Exception:
                self.send_error(400, "bad json")
                return
            text = str(payload.get("text") or "").strip()
            kind = str(payload.get("kind") or "agent_say") or "agent_say"
            if not text:
                self.send_error(400, "empty text")
                return
            with _lock:
                for q in list(_say_clients):
                    try:
                        q.put_nowait(f"data: {json.dumps({'text': text, 'kind': kind}, ensure_ascii=False)}\n\n")
                    except queue.Full:
                        pass
            emit(text, kind)
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            body = json.dumps({"ok": True, "text": text, "kind": kind}).encode("utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path.split("?")[0].startswith("/shutdown"):
            # 请求体先读掉，不然 keep-alive 连接上会残留脏字节
            try:
                length = int(self.headers.get("Content-Length") or 0)
                if length > 0:
                    self.rfile.read(length)
            except Exception:
                pass
            body = json.dumps({"ok": True, "stopping": True}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            # 响应写完再停：客户端要拿到这个 200 才知道后端收到了
            if _shutdown_target is not None:
                def _go():
                    try:
                        _shutdown_target()
                    except Exception as exc:
                        print(f"[ui] shutdown 回调出错：{exc}", flush=True)
                _t = threading.Timer(0.3, _go)
                _t.daemon = True      # 守护线程：不许反过来把进程吊住
                _t.start()
            return
        self.send_error(404)

    def log_message(self, *args):
        pass


class _QuietThreadingHTTPServer(ThreadingHTTPServer):
    """SSE 是无限长连接：请求线程设 daemon，进程退出才不会被挂住；
    客户端断开引发的 socket 异常也不要打到控制台（Handler 已处理，这里双保险）。"""

    daemon_threads = True
    # Windows 的 SO_REUSEADDR 允许多个进程同时绑同一端口，连接会被随机分给其中一个，
    # 出现「新进程启动了却收不到任何 SSE」这种极难排查的情况。NT 上必须关掉，
    # 让第二个实例直接 bind 失败并报清楚；POSIX 上保留以便快速重启。
    allow_reuse_address = (os.name != "nt")

    def handle_error(self, request, client_address):
        exc = sys.exc_info()[1]
        if isinstance(exc, OSError):
            return
        super().handle_error(request, client_address)


def serve(port: int = 8999) -> ThreadingHTTPServer:
    try:
        srv = _QuietThreadingHTTPServer(("127.0.0.1", port), Handler)
    except OSError as exc:
        raise SystemExit(
            f"[ui] 端口 {port} 已被占用（{exc}）。\n"
            "多半是上一份桌宠还在跑：在那个窗口按 Ctrl+C 关掉，或结束对应的 python.exe 后再启动。"
        ) from exc
    threading.Thread(target=srv.serve_forever, daemon=True, name="ui-server").start()
    return srv


if __name__ == "__main__":
    import time
    srv = serve()
    print(f"桌宠页面: http://127.0.0.1:8999/pet-boy.html")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        srv.shutdown()
