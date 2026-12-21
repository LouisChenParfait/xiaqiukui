# -*- coding: utf-8 -*-
"""Build the audition page for all Kokoro voice candidates (natural + pitch-shifted)."""
import argparse
import json
import os
import sys

import numpy as np
import soundfile as sf
import librosa

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KDIR = os.path.join(ROOT, 'assets', 'voices', 'kokoro')


def fill_p10p90(row):
    if row.get('f0_p10'):
        return row
    path = os.path.join(KDIR, row['file'])
    if not os.path.exists(path):
        return row
    try:
        y, sr = sf.read(path, dtype='float32')
    except Exception:
        return row
    if y.ndim > 1:
        y = y.mean(axis=1)
    yt, _ = librosa.effects.trim(y, top_db=42)
    if len(yt) < sr // 2:
        yt = y
    y16 = librosa.resample(yt, orig_sr=sr, target_sr=16000)
    f0, vf, vp = librosa.pyin(y16, fmin=140, fmax=700, sr=16000, frame_length=1024, hop_length=256)
    v = f0[np.isfinite(f0) & (vp > 0.55)]
    if len(v) < 10:
        return row
    row['f0_p10'] = round(float(np.percentile(v, 10)), 1)
    row['f0_p90'] = round(float(np.percentile(v, 90)), 1)
    row['f0_std'] = round(float(np.std(v)), 1)
    return row


def esc(s):
    return (str(s).replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;'))


def build_html(rows):
    h = []
    h.append('<!doctype html>')
    h.append('<html lang="zh-CN"><head><meta charset="utf-8">')
    h.append('<title>Haru 萝莉音候选 · 试听台</title>')
    h.append('<style>')
    h.append('body{background:#12131a;color:#e8e8ef;font:15px/1.6 "Microsoft YaHei",sans-serif;margin:0;padding:32px 40px 80px}')
    h.append('h1{font-size:24px;margin:0 0 4px}')
    h.append('.sub{color:#8b8da0;margin-bottom:28px}')
    h.append('.card{background:#1b1d28;border:1px solid #2a2d3d;border-radius:14px;padding:20px 24px;margin-bottom:22px}')
    h.append('h2{font-size:17px;margin:0 0 14px;color:#cfd2e6}')
    h.append('table{width:100%;border-collapse:collapse}')
    h.append('th,td{text-align:left;padding:7px 10px;border-bottom:1px solid #262936}')
    h.append('th{color:#8b8da0;font-weight:500;font-size:13px}')
    h.append('button{background:#3d5afe;border:0;color:#fff;border-radius:8px;padding:4px 12px;cursor:pointer;font-size:13px}')
    h.append('button:hover{background:#5c78ff}')
    h.append('code{background:#262936;padding:1px 6px;border-radius:5px;font-size:12px;color:#9fb4ff}')
    h.append('.bar{height:6px;background:#2a2d3d;border-radius:3px;overflow:hidden;display:inline-block;width:130px;vertical-align:middle;margin-left:8px}')
    h.append('.bar>i{display:block;height:100%;background:linear-gradient(90deg,#5c78ff,#c86dd7)}')
    h.append('.tag{font-size:11px;padding:1px 7px;border-radius:9px;background:#2f3b52;color:#9fb4ff;margin-left:6px}')
    h.append('.pick{background:#243a2c;color:#7ee0a8;font-size:11px;padding:1px 7px;border-radius:9px;margin-left:6px}')
    h.append('.up{background:#3b2f52;color:#c6a0ff;font-size:11px;padding:1px 7px;border-radius:9px;margin-left:6px}')
    h.append('.top{color:#ffd166}')
    h.append('</style></head><body>')
    h.append('<h1>Haru 桌宠 · 萝莉音候选试听台</h1>')
    sub1 = '<div class="sub">全部来自 <code>Kokoro-82M-v1.1-zh</code>（Apache-2.0，中文语料由龙猫数据无偿提供），本机离线合成，无版权风险。'
    sub2 = '带 <span class="up">↑n</span> 的是在原声基础上整半音升调（相位声码器，时长不变）。基频越高越幼态。</div>'
    h.append(sub1 + sub2)
    base_dir = os.path.join(ROOT, 'assets', 'voices')
    labels = [('zh-CN-XiaoyiNeural.wav', '微软晓伊（旧参考音基线）'),
              ('zh-CN-XiaoxiaoNeural.wav', '微软晓晓'),
              ('zh-CN-YunxiaNeural.wav', '微软云夏（少年音）'),
              ('zh-CN-YunjianNeural.wav', '微软云健'),
              ('zh-CN-YunxiNeural.wav', '微软云希')]
    h.append('<div class="card"><h2>基线对照</h2><table>')
    h.append('<tr><th>名称</th><th>试听</th></tr>')
    if os.path.exists(os.path.join(ROOT, 'assets', 'voice.wav')):
        h.append('<tr><td>现役参考音 assets/voice.wav（已切到 Kokoro zf_073）</td><td><button onclick="play(this)">▶ 播放</button> <code>../../voice.wav</code></td></tr>')
    for fn, lab in labels:
        if os.path.exists(os.path.join(base_dir, fn)):
            h.append('<tr><td>%s</td><td><button onclick="play(this)">▶ 播放</button> <code>../%s</code></td></tr>' % (esc(lab), esc(fn)))
    h.append('</table></div>')
    picks = [r['voice'] for r in rows[:6]]
    h.append('<div class="card"><h2>优先试听（基频最高的 6 个）</h2><table>')
    h.append('<tr><th>ID</th><th>基频 (Hz)</th><th>稳定度 std</th><th>音域 p10~p90</th><th>试听</th></tr>')
    for r in rows[:6]:
        up = '<span class="up">↑%d</span>' % r['shift_semitones'] if r.get('shift_semitones') else ''
        h.append('<tr><td><code>%s</code>%s</td><td>%.1f</td><td>%.1f</td><td>%.0f ~ %.0f</td><td><button onclick="play(this)">▶ 播放</button></td></tr>' % (r['file'], up, r.get('f0_median', 0), r.get('f0_std', 0), r.get('f0_p10', 0), r.get('f0_p90', 0)))
    h.append('</table></div>')
    h.append('<div class="card"><h2>全部 %d 个候选</h2><table>' % len(rows))
    h.append('<tr><th>#</th><th>ID</th><th>基频 (Hz)</th><th>时长</th><th>试听</th></tr>')
    for r in rows:
        f0 = r.get('f0_median', 0)
        w = int(max(2, min(100, (f0 - 170) / 3.2)))
        cls = ' class="top"' if r['voice'] in picks else ''
        up = '<span class="up">↑%d</span>' % r['shift_semitones'] if r.get('shift_semitones') else ''
        pick = '<span class="pick">推荐</span>' if r['voice'] == picks[0] else ''
        h.append('<tr%s><td>%s</td><td><code>%s</code>%s%s</td><td>%.1f <span class="bar"><i style="width:%d%%"></i></span></td><td>%.1fs</td><td><button onclick="play(this)">▶</button></td></tr>' % (cls, r.get('rank', ''), r['file'], up, pick, f0, w, r.get('trimmed_duration', r.get('duration', 0))))
    h.append('</table></div>')
    h.append('<div class="card"><h2>怎么用</h2>')
    h.append('<p>挑中意的那一栏，把它的 <code>ID</code>（比如 <code>zf_073_up3</code>）告诉我，或者直接跑：</p>')
    h.append('<p><code>python scripts/set_reference.py assets/voices/kokoro/zf_073_up3.wav</code> —— 换成这个音色（自动备份旧参考音）</p>')
    h.append('<p><code>python scripts/rename_pet.py --new-name 新名字 --short 简称</code> —— 一键改全仓库的名字</p>')
    h.append('<p>换完参考音要重启后端：参考音是在建会话时读进去的。</p>')
    h.append('</div>')
    h.append('<audio id="au"></audio>')
    h.append('<script>function play(btn){var tr=btn.closest("tr");var c=tr.querySelector("code");if(!c)return;var au=document.getElementById("au");au.src=c.textContent.trim();au.play();}</script>')
    h.append('</body></html>')
    return '\n'.join(h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--index', default=os.path.join(KDIR, 'index.json'))
    ap.add_argument('--out', default=os.path.join(KDIR, 'audition.html'))
    args = ap.parse_args()
    if not os.path.exists(args.index):
        print('missing', args.index)
        return 2
    with open(args.index, encoding='utf-8') as f:
        data = json.load(f)
    rows = [fill_p10p90(r) for r in data.get('voices', [])]
    rows.sort(key=lambda r: r.get('f0_median', 0), reverse=True)
    for i, r in enumerate(rows, 1):
        r['rank'] = i
    with open(args.index, 'w', encoding='utf-8') as f:
        json.dump({'repo': data.get('repo'), 'license': data.get('license'), 'sample_rate': data.get('sample_rate'), 'count': len(rows), 'voices': rows}, f, ensure_ascii=False, indent=1)
    html = build_html(rows)
    with open(args.out, 'w', encoding='utf-8', newline='') as f:
        f.write(html)
    print('wrote', args.out, len(rows), 'candidates')
    return 0


if __name__ == '__main__':
    sys.exit(main())