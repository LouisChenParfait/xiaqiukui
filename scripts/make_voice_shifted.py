# -*- coding: utf-8 -*-
"""Make pitch-boosted variants of the top Kokoro candidates.

The 4B model pulls the output pitch down relative to the reference, so a
young-sounding reference needs to start higher. Shift by whole semitones
with a phase vocoder (duration preserved).
"""
import json
import os
import sys

import numpy as np
import soundfile as sf
import librosa

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KDIR = os.path.join(ROOT, 'assets', 'voices', 'kokoro')
SEMIS = [2, 3, 4]
TOP = ['zf_073', 'zf_067', 'zf_074', 'zf_084', 'zf_092', 'zf_085', 'zf_038', 'zf_077']


def f0_of(y, sr):
    yt, _ = librosa.effects.trim(y, top_db=42)
    if len(yt) < sr // 2:
        yt = y
    y16 = librosa.resample(yt, orig_sr=sr, target_sr=16000)
    f0, vf, vp = librosa.pyin(y16, fmin=140, fmax=700, sr=16000, frame_length=1024, hop_length=256)
    v = f0[np.isfinite(f0) & (vp > 0.55)]
    if len(v) < 10:
        return 0.0
    return round(float(np.median(v)), 1)


def main():
    out = []
    for vid in TOP:
        src = os.path.join(KDIR, vid + '.wav')
        if not os.path.exists(src):
            continue
        y, sr = sf.read(src, dtype='float32')
        if y.ndim > 1:
            y = y.mean(axis=1)
        base_f0 = f0_of(y, sr)
        print('%-8s base f0=%6.1f dur=%.1fs' % (vid, base_f0, len(y) / float(sr)), flush=True)
        for n in SEMIS:
            z = librosa.effects.pitch_shift(y, sr=sr, n_steps=n)
            peak = float(np.max(np.abs(z)))
            if peak > 0:
                z = z * (0.88 / peak)
            name = '%s_up%d.wav' % (vid, n)
            sf.write(os.path.join(KDIR, name), z, sr, subtype='PCM_16')
            f0 = f0_of(z, sr)
            out.append({'voice': vid + '_up%d' % n, 'file': name,
                        'f0_median': f0, 'f0_p10': 0.0, 'f0_p90': 0.0, 'f0_std': 0.0,
                        'trimmed_duration': round(len(z) / float(sr), 2),
                        'base_voice': vid, 'shift_semitones': n})
            print('   %-16s f0=%6.1f (base %+.0f Hz)' % (name, f0, f0 - base_f0), flush=True)
    idx_path = os.path.join(KDIR, 'index.json')
    with open(idx_path, encoding='utf-8') as f:
        data = json.load(f)
    have = {v['voice'] for v in data['voices']}
    data['voices'].extend([o for o in out if o['voice'] not in have])
    data['count'] = len(data['voices'])
    with open(idx_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    print('added', len(out), 'shifted variants; total', data['count'])
    return 0


if __name__ == '__main__':
    sys.exit(main())