"""打印各状态解算出来的 Rig 数值，用来核对「五个状态是不是真的不一样」。

    python scripts/rig_table.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "desktop"))

from param.character import Rig
from param.pad import pad_for_state

FIELDS = [
    ("eye_open", "%.2f"), ("eye_squint", "%.2f"), ("eye_droop", "%.2f"),
    ("pupil_r", "%.1f"), ("brow_ly", "%+.1f"),
    ("brow_inner", "%+.2f"), ("brow_outer", "%+.2f"),
    ("mouth_w", "%.1f"), ("mouth_curve", "%+.2f"), ("mouth_rest_open", "%.2f"),
    ("blush", "%.2f"), ("sweat", "%.2f"),
    ("head_dy", "%+.1f"), ("head_tilt", "%+.2f"),
    ("body_dy", "%+.1f"), ("shoulder", "%+.2f"), ("arm_swing", "%+.1f"),
    ("k_head", "%.1f"), ("k_body", "%.1f"),
]


def main() -> int:
    states = ["idle", "waiting", "running", "review", "failed"]
    rigs = {}
    for s in states:
        rigs[s] = Rig(pad_for_state(s))
    print("%-14s" % "字段", "".join("%11s" % s for s in states))
    for name, fmt in FIELDS:
        row = []
        for s in states:
            r = rigs[s]
            if name == "brow_inner":
                v = r.brow_inner_lift
            elif name == "brow_outer":
                v = r.brow_outer_lift
            elif name == "shoulder":
                v = r.shoulder_drop
            else:
                v = getattr(r, name)
            row.append(fmt % v)
        print("%-14s" % name, "".join("%11s" % x for x in row))
    print()
    for s in states:
        r = rigs[s]
        print("%-8s open=%.2f squint=%.2f droop=%.2f  quest=%.2f focus=%.2f press=%.2f"
              % (s, r.eye_open, r.eye_squint, r.eye_droop, r.quest, r.focus, r.press))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
