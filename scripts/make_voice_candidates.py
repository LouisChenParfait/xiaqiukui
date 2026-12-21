# -*- coding: utf-8 -*-
"""Generate Kokoro (Apache-2.0) Chinese female voice candidates for Haru.

Every candidate is a clean 24 kHz mono wav plus F0 metrics, so we can rank
the 100 Chinese speakers by pitch and pick a young-girl timbre for the
voice reference. No online service, no third-party voice licensing.
"""
import argparse
import json
import os
import sys
import time
import traceback

REPO = 'hexgrad/Kokoro-82M-v1.1-zh'
SAMPLE_RATE = 24000
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, 'assets', 'voices', 'kokoro')

TEXT = [
    '\u8001\u5927\uff0c\u4f60\u56de\u6765\u5566\uff01\u6211\u5728\u7a97\u8fb9\u7b49\u4e86\u4f60\u4e00\u6574\u4e2a\u4e0b\u5348\uff0c\u7a97\u5916\u7684\u4e91\u90fd\u53d8\u6210\u6a58\u8272\u4e86\u3002',
    '\u4eca\u5929\u4e5f\u8981\u597d\u597d\u5403\u996d\u54e6\uff0c\u4e0d\u8bb8\u518d\u8bf4\u4e0d\u997f\u4e86\uff0c\u9a97\u4eba\u662f\u6ca1\u6709\u7528\u7684\u3002',
    '\u55ef\u2026\u2026\u8ba9\u6211\u60f3\u60f3\u770b\uff0c\u8fd9\u4ef6\u4e8b\u60c5\u561b\uff0c\u6211\u5927\u6982\u77e5\u9053\u4e00\u70b9\u70b9\uff0c\u4f46\u8fd8\u60f3\u518d\u542c\u4f60\u591a\u8bb2\u4e24\u53e5\u3002',
]

def zf_voices(voices_dir):
    if not os.path.isdir(voices_dir):
        return []
    names = [n[:-3] for n in os.listdir(voices_dir) if n.startswith('zf_') and n.endswith('.pt')]
    return sorted(names)

def f0_metrics(y, sr):
    import numpy as np
    import librosa
    out = {'f0_median': 0.0, 'f0_p90': 0.0, 'rms': 0.0, 'centroid': 0.0}
    try:
        rms = float(np.sqrt(np.mean(np.square(y)))) if len(y) else 0.0
        out['rms'] = round(rms, 5)
        if len(y) > sr // 4:
            f0 = librosa.yin(y, fmin=120, fmax=600, sr=sr, frame_length=2048)
            f0 = f0[np.isfinite(f0)]
            f0 = f0[f0 > 100]
            if len(f0):
                out['f0_median'] = round(float(np.median(f0)), 1)
                out['f0_p90'] = round(float(np.percentile(f0, 90)), 1)
            sp = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
            out['centroid'] = round(float(np.mean(sp)), 1)
    except Exception as e:
        out['err'] = '%s: %s' % (type(e).__name__, e)
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=OUT_DIR)
    ap.add_argument('--voices', default=None, help='comma separated voice ids, default all zf_*')
    ap.add_argument('--index', default=None)
    args = ap.parse_args()

    os.environ['HF_HUB_OFFLINE'] = '1'
    os.makedirs(args.out, exist_ok=True)

    import numpy as np
    import soundfile as sf
    import torch
    from kokoro import KModel, KPipeline

    torch.set_num_threads(max(1, (os.cpu_count() or 4) - 2))

    voices_dir = None
    for cand in [os.path.join(os.path.expanduser(r'~\.cache\huggingface\hub'),
                            'models--hexgrad--Kokoro-82M-v1.1-zh', 'snapshots')]:
        if os.path.isdir(cand):
            snaps = [os.path.join(cand, d) for d in os.listdir(cand)]
            for s in snaps:
                vd = os.path.join(s, 'voices')
                if os.path.isdir(vd):
                    voices_dir = vd
                    break
            if voices_dir:
                break
    if not voices_dir:
        print('FATAL: kokoro voices dir not found')
        return 2

    if args.voices:
        voices = [v.strip() for v in args.voices.split(',') if v.strip()]
    else:
        voices = zf_voices(voices_dir)
    print('candidates: %d' % len(voices))

    model = KModel(repo_id=REPO).to('cpu').eval()
    pipe = KPipeline(lang_code='z', repo_id=REPO, model=model)

    index = []
    t_start = time.time()
    for i, voice in enumerate(voices):
        wav_path = os.path.join(args.out, voice + '.wav')
        try:
            chunks = []
            for sentence in TEXT:
                for res in pipe(sentence, voice=voice):
                    a = res.audio
                    chunks.append(a.detach().cpu().numpy() if hasattr(a, 'detach') else np.asarray(a))
                    chunks.append(np.zeros(SAMPLE_RATE // 4, dtype='float32'))
            audio = np.concatenate(chunks) if chunks else None
            if audio is None or len(audio) < SAMPLE_RATE // 2:
                raise RuntimeError('empty audio')
            peak = float(np.max(np.abs(audio)))
            if peak > 0:
                audio = audio * (0.85 / peak)
            sf.write(wav_path, audio, SAMPLE_RATE)
            m = f0_metrics(audio, SAMPLE_RATE)
            m.update({'voice': voice, 'file': os.path.basename(wav_path),
                      'duration': round(len(audio) / float(SAMPLE_RATE), 2)})
            index.append(m)
            print('[%2d/%2d] %-7s f0=%.1f dur=%.1fs' % (i + 1, len(voices), voice,
                  m.get('f0_median', 0.0), m.get('duration', 0.0)))
        except Exception as e:
            print('[%2d/%2d] %-7s FAIL %s: %s' % (i + 1, len(voices), voice,
                  type(e).__name__, e))
            traceback.print_exc()

    index.sort(key=lambda d: d.get('f0_median', 0.0), reverse=True)
    for rank, row in enumerate(index, 1):
        row['rank_by_pitch'] = rank
    idx_path = args.index or os.path.join(args.out, 'index.json')
    with open(idx_path, 'w', encoding='utf-8') as f:
        json.dump({'repo': REPO, 'license': 'apache-2.0', 'sample_rate': SAMPLE_RATE,
                   'count': len(index), 'voices': index}, f, ensure_ascii=False, indent=1)
    print('wrote', idx_path)
    print('top10 by pitch:', ', '.join('%s(%.0fHz)' % (r['voice'], r.get('f0_median', 0.0))
                                      for r in index[:10]))
    print('elapsed %.1fs' % (time.time() - t_start))
    return 0

if __name__ == '__main__':
    sys.exit(main())