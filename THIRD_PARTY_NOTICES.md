# Third-party notices

This project bundles or depends on the following third-party work.
Full license texts travel with each dependency.

## Haru - full-duplex speech model and inference stack

- Project: `higurashi-ai/Haru` (https://github.com/higurashi-ai/Haru)
- License: Apache License 2.0
- Used for: the speech model itself, the inference code, and the audio codec.
- How it is obtained: `scripts/setup.py` clones it into `vendor/Haru/`.
  It is **not** vendored in this repository, so upstream updates are picked up
  automatically. Its own third-party notices (VibeVoice acoustic tokenizer,
  Moshi web client, mlx-lm, llama.cpp and the JS bundle licenses) travel
  with it: see `vendor/Haru/THIRD_PARTY_NOTICES.md` and `vendor/Haru/LICENSE`.
- Model weights: `higurashi-ai/Haru-4B` on HuggingFace, fetched by
  `scripts/download_model.py`. The weights are **not** in this repository.

## Kokoro-82M-v1.1-zh - the voice reference audio

- Project: `hexgrad/Kokoro-82M-v1.1-zh` (https://huggingface.co/hexgrad/Kokoro-82M-v1.1-zh)
- License: Apache License 2.0
- Used for: `assets/voice.wav`, the 21-second reference clip that decides how
  the pet sounds. It is synthesized from the Kokoro checkpoint (speaker
  `zf_073`), so it carries that model's Apache-2.0 license and may be
  redistributed with this repository.
- The Chinese training data was freely and permissively granted to the
  project by LongMaoData.
- Regenerate it or pick another voice with `scripts/make_voice_candidates.py`
  (see `requirements-voice.txt`). The 79-clip candidate bank itself is
  generated locally and is not committed.

## Character art and the 3D model

`ui/deskpet3d/deskpet3d.html`, `ui/assets/**`, `art/**` and
`assets/Flat_Desi.*` are the original work of this repository's author,
built from their own layered PSD source. They contain no third-party IP.

## Python packages

Everything else comes from PyPI and keeps its own license; see
`requirements.txt` and `requirements-voice.txt`.
