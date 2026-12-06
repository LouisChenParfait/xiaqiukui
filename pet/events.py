"""事件源：本机状态 → Event。Mock 模式全程无外部依赖，便于无模型测试。"""

from __future__ import annotations

import json
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable


@dataclass
class Event:
    kind: str
    detail: str = ""
    priority: int = 1  # 0 高，1 普通，2 低
    ts: float = field(default_factory=time.time)

    def __str__(self) -> str:
        return f"[{self.kind}] {self.detail}"


def _run(cmd: list[str], timeout: float = 3.0) -> str:
    try:
        out = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout,
            encoding="utf-8", errors="replace",
        )
        return out.stdout.strip()
    except Exception:
        return ""


def gpu_utilization() -> float | None:
    """用 nvidia-smi 查 GPU 利用率百分比；失败返回 None。"""
    out = _run([
        "nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu",
        "--format=csv,noheader,nounits",
    ])
    if not out:
        return None
    try:
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        return float(parts[0])
    except (ValueError, IndexError):
        return None


def gpu_detail() -> str:
    out = _run([
        "nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu",
        "--format=csv,noheader,nounits",
    ])
    if not out:
        return ""
    try:
        p = [x.strip() for x in out.splitlines()[0].split(",")]
        return f"显卡忙到 {p[0]}%，显存 {p[1]}/{p[2]} MB，温度 {p[3]} 度"
    except (ValueError, IndexError):
        return out[:100]


def latest_commit_time(repo: Path) -> float | None:
    out = _run(["git", "log", "-1", "--format=%ct"], timeout=2.0) if repo.exists() else ""
    try:
        return float(out) if out else None
    except ValueError:
        return None


class EventBus:
    """轮询各事件源，去重后推入队列。"""

    def __init__(self, project_root: Path, *, mock: bool = False, idle_seconds: float = 1800.0):
        self.root = Path(project_root)
        self.mock = mock
        self.idle_seconds = idle_seconds
        self._last_user_ts = time.time()
        self._last_commit_ts: float | None = None
        self._last_gpu_high = False
        self._last_idle_fired = False
        self._schedule: list[tuple[float, Callable[[], Event | None]]] = []
        self._next_poll: dict[str, float] = {}
        if not mock:
            self._schedule = [
                (10.0, self._check_gpu),
                (30.0, self._check_git),
                (15.0, self._check_idle),
            ]

    def note_user_activity(self) -> None:
        self._last_user_ts = time.time()
        self._last_idle_fired = False

    def poll(self, now: float | None = None) -> list[Event]:
        now = now if now is not None else time.time()
        if self.mock:
            return []
        events: list[Event] = []
        for interval, check in self._schedule:
            name = check.__name__
            if now >= self._next_poll.get(name, 0.0):
                self._next_poll[name] = now + interval
                event = check()
                if event:
                    events.append(event)
        return events

    def _check_gpu(self) -> Event | None:
        util = gpu_utilization()
        if util is None:
            return None
        high = util >= 85.0
        if high and not self._last_gpu_high:
            self._last_gpu_high = True
            return Event("gpu_hot", gpu_detail(), priority=0)
        if not high:
            self._last_gpu_high = False
        return None

    def _check_git(self) -> Event | None:
        target = self.root / "vendor" / "Haru"
        if not target.exists():
            target = self.root
        ts = latest_commit_time(target)
        if ts is None:
            return None
        if self._last_commit_ts is None:
            self._last_commit_ts = ts
            return None
        if ts > self._last_commit_ts:
            self._last_commit_ts = ts
            return Event("git_commit", f"刚刚有一次提交，时间 {int(ts)}", priority=1)
        return None

    def _check_idle(self) -> Event | None:
        elapsed = time.time() - self._last_user_ts
        if elapsed >= self.idle_seconds and not self._last_idle_fired:
            self._last_idle_fired = True
            return Event("idle_long", f"已经 {int(elapsed)} 秒没人理它了", priority=2)
        if elapsed < self.idle_seconds / 2:
            self._last_idle_fired = False
        return None

    def mock_events(self) -> list[Event]:
        """测试用：按固定顺序吐出事件。"""
        return [
            Event("gpu_hot", "显卡忙到 97%，显存 22000/24564 MB，温度 71 度", 0),
            Event("git_commit", "刚刚有一次提交", 1),
            Event("idle_long", "已经 1800 秒没人理它了", 2),
        ]


if __name__ == "__main__":
    bus = EventBus(Path(__file__).resolve().parent.parent)
    print("gpu:", gpu_utilization(), gpu_detail())
    for e in bus.mock_events():
        print(e)
