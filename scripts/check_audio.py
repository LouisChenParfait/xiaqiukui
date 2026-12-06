import sys
import numpy as np
import sounddevice as sd

print('Audio stack check')
print('=' * 40)
try:
    apis = [a['name'] for a in sd.query_hostapis()]
    devs = sd.query_devices()
except Exception as exc:
    print('device enumeration failed:', exc)
    raise SystemExit(2)

outs = [(i, d) for i, d in enumerate(devs) if (d.get('max_output_channels') or 0) > 0]
ins = [(i, d) for i, d in enumerate(devs) if (d.get('max_input_channels') or 0) > 0]
print('host apis :', apis)
print('devices   :', len(devs))
print('output    :', len(outs))
print('input     :', len(ins))

ok = []
for i, d in outs:
    rate = int(d.get('default_samplerate') or 0)
    if not rate:
        continue
    try:
        st = sd.OutputStream(device=i, samplerate=rate, channels=1,
                             dtype='float32', blocksize=3200)
        st.start()
        st.write((0.02 * np.sin(2 * np.pi * 440 *
                         np.arange(int(rate * 0.05)) / rate)).astype('float32'))
        st.stop()
        st.close()
        ok.append((i, apis[d['hostapi']], d['name']))
        print('  [OK]  #%-3d %-22s %s' % (i, apis[d['hostapi']], d['name']))
    except Exception:
        pass

print('=' * 40)
if ok:
    print('usable output endpoints:', len(ok))
    raise SystemExit(0)
print('NO usable output endpoint - audio stack is broken.')
print('Run (as admin): scripts\\fix_audio_stack.ps1')
raise SystemExit(1)
