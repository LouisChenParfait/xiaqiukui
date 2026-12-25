# Haru · 小秋裤

[English](README.en.md) | [简体中文](README.md)

![Haru · 小秋裤](docs/img/readme/hero_en.png)

**A 3D desktop pet living on your Windows desktop.** Talk to her through the microphone and she answers in the voice you picked, her lips moving with the real volume of what she says. When she is idle she mutters to herself; agents like Claude Code or Cursor can also feed her lines over MCP and have her comment on what you are doing.

The whole stack runs locally: the speech model runs on your own GPU and the reference voice is synthesized with an Apache-2.0 open-source model. **No cloud, no uploads, no API key.**

---

## What she can do

| Feature | Description |
|---|---|
| Real voice conversation | Full-duplex. The moment you start speaking she stops; you can also cut in while she is talking |
| 3D avatar + lip-sync | Separate animations for idle / talking / mood; her mouth opens by the real volume of every frame |
| Voice swapping | 7 built-in voices; reference audio can be generated on the spot with open-source Kokoro — 55 Chinese female candidates |
| Personality swapping | 4 personas (personality / avatar / voice are three independent axes), hot-switched at runtime, no restart |
| Remembers you | Long-term memory on disk, survives restarts; both personas and memory can be edited by hand in the UI |
| Agent-fed lines | MCP bridge; external agents can feed her lines, expressions and bubbles directly |
| Touchable | Click her and she reacts; right-click her body: swap persona / voice / edit memory / mute / quit |
| Worker-friendly | Zero global hooks, polling only; transparent, always on top, click-through — never blocks your work |

![Persona & voice settings page](docs/img/readme/ui_character.png)

*Persona & voice settings page — swap the persona or the voice and hit Apply; it takes effect immediately (the UI text is in Chinese for now).*

---

## Requirements

| Item | Requirement |
|---|---|
| OS | Windows 10 / 11 (the shell is Win32 + WebView2; **the backend itself is cross-platform**) |
| Python | 3.10+, 3.12 recommended |
| VRAM | 12 GB minimum (Haru-4B), 24 GB is safer |
| Disk | ~6 GB of dependencies + ~10 GB of model weights |
| Other | Git (to fetch the official repo), network access for the first model download |

The pipeline also runs on CPU (`main.py --mock`), but conversation becomes too slow to be usable.

---

## Up and running in five minutes

```powershell
git clone https://github.com/LouisChenParfait/xiaqiukui.git
cd xiaqiukui

python scripts\setup.py --all       # create .venv, install dependencies, fetch the official repo
python scripts\download_model.py    # download the Haru-4B weights (~10 GB)

scripts\start_all.bat               # start backend + desktop pet
```

`start_all.bat` opens two windows: the backend (model load + warm-up, up to 5 minutes) and the desktop pet.
Backend log: `logs\backend.log`; pet log: `logs\pet_window.log`.

### Step by step

```powershell
.venv\Scripts\python.exe scripts\run_backend.py --backend torch --asr medium --strategist local
.venv\Scripts\python.exe desktop\pet_window.py
```

---

## Common commands

```powershell
main.py --list-personas      # list the personas
main.py --list-characters    # list the avatar / personality / voice catalog
main.py --list-mics          # list microphone device indices
main.py --list-backends      # show how the backend is chosen

main.py --mock               # no model loaded, just the whole pipeline (instant; best first try)
main.py --persona sharp      # change personality
main.py --character tuan     # change the whole character
main.py --user-name NAME     # what she calls you
main.py --seed 42            # fixed sampling seed for a steadier voice

scripts\start_desktop.bat    # desktop shell only (no model loaded)
scripts\start_mcp.bat        # MCP server only (for external agents)
scripts\selftest.bat         # self-test (no model needed)
```

### Pluggable backends

`--backend` takes one of three values. Everything above it (personas, memory, pet UI) is model-agnostic, so switching models needs no code changes:

- `torch` — Haru-4B in local PyTorch, **the default**, fits in 12 GB of VRAM
- `llama` — Haru-122B-A10B (GGUF), a 48~72 GB quantized bundle; steps in [docs/deploy-122b.md](docs/deploy-122b.md)
- `vllm` — realtime WebSocket service

`--backend auto` (the default) asks you at startup whether you want the 4B or the 122B; in non-interactive contexts it just uses the 4B.

---

## Layout

```
main.py                 backend entry (dialogue / ASR / model / MCP events)
ui_server.py            local HTTP + SSE; the pet shell gets its lines and lip-sync from here
pet/                    core: dialogue, memory, persona cards, microphone, events, MCP
desktop/                pet shell (Win32 window, WebView2, CDP injection, menus)
ui/                     frontend pages (2D sprites / 3D pet / persona-voice page / memory page)
art/                    art assets and generation requests
assets/                 reference voices (Kokoro-synthesized), character PSDs
scripts/                launch, self-test, voice tools, model download
docs/                   design docs, post-mortems, tuning measurements
tools/ninja/            ninja for building the 122B backend (Windows binary)
```

Model weights (`models/`) and the official repo (`vendor/`) are **not** in this repository; the setup / download scripts fetch them.

---

## Voice

The reference clip decides how she sounds. The bundled `assets/voice.wav` is a 21-second female voice synthesized with [Kokoro-82M-v1.1-zh](https://huggingface.co/hexgrad/Kokoro-82M-v1.1-zh) (Apache-2.0), so it can be redistributed freely.

To replace it, install the open-source TTS dependencies and generate candidates locally:

```powershell
.venv\Scripts\python.exe -m pip install -r requirements-voice.txt
.venv\Scripts\python.exe scripts\make_voice_candidates.py   # 55 Chinese female voices + pitch
.venv\Scripts\python.exe scripts\make_voice_shifted.py      # pitch-shifted variants (compensate the model pulling pitch down)
.venv\Scripts\python.exe scripts\build_voice_audition.py    # build the audition page
.venv\Scripts\python.exe scripts\set_reference.py assets\voices\kokoro\zf_073.wav
```

The audition page is at `assets/voices/kokoro/audition.html` (generated locally, not committed).

Or use your own voice: record 3 seconds to 3 minutes of Chinese with `.venv\Scripts\python.exe scripts\record_voice.py`, or hand a wav straight to `scripts\set_reference.py`.

---

## Memory

Long-term memory lives in `pet/memory.jsonl` (a local file, **not in the repo**). The backend records both sides — what you said and what she said — and it survives restarts.

- Fact cards: things she remembers about you
- Conversation history: enters the prompt within a time window
- Personas: 4 presets, editable by hand in `ui/persona-memory.html`

To wipe it clean: `scripts\clean_memory.py`.

---

## Letting an agent feed her lines

The pet exposes an MCP server, so external agents (Claude Code, Cursor, ...) can talk through her:

```powershell
scripts\start_mcp.bat
```

Tools include `haru_say` (hand her a line), expressions, bubbles and more. The backend also has an HTTP interface; `pet/agent_bridge.py` has the protocol details.

---

## FAQ

**She cannot hear me at all**
A wrong microphone device means she receives nothing. Run `main.py --list-mics` to get indices, then `main.py --mic-device <index>`. At startup a 2-second probe picks the real microphone with the highest level by default (`--no-mic-probe` turns it off).

**Port 8999 is busy / no events arrive**
Close the old backend window (Ctrl+C) before restarting. Proxies hijack localhost, so local access needs `NO_PROXY=127.0.0.1,localhost,::1,0.0.0.0` (the launch scripts set it).

**The bubble covers her whole body / she gets cut off mid-sentence**
Both were fixed and are covered by regression tests; see [docs/fix-cutoff-v3.1.md](docs/fix-cutoff-v3.1.md) and [docs/v3.3-voice-polish.md](docs/v3.3-voice-polish.md).

**She keeps interrupting herself during a chat**
`--eop-bias` is a real knob (higher = more eager to jump in); the default 0.8 was the least stuttering value in a batch of measurements.

**`.bat` scripts get their command lines shredded**
Batch files must use CRLF line endings, otherwise cmd splits the command lines apart.

**Renaming**
The single source of truth for the name is `pet/petname.py`; after changing it, run `scripts\rename_pet.py --new-name NEW --short SHORT` to rename the whole repository.

---

## Development

```powershell
scripts\selftest.bat                                    # overall self-test
.venv\Scripts\python.exe scripts\selftest_v3.py       # v3 contract
.venv\Scripts\python.exe scripts\test_character_swap.py  # end-to-end character swap
.venv\Scripts\python.exe scripts\test_pet_menu.py        # really pop the right-click menu once
.venv\Scripts\python.exe scripts\rename_pet.py --check    # rename consistency
```

Run `scripts\selftest.bat` after changes. The shell is pure polling with zero global hooks — please do not put keyboard hooks in it.

---

## License & credits

Code in this repository is released under the **MIT** license, see [LICENSE](LICENSE).

Third-party components and assets are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md):

- **Haru** (speech model and inference stack) — Apache-2.0, `higurashi-ai/Haru`, cloned during setup
- **Kokoro-82M-v1.1-zh** (reference voice) — Apache-2.0, `hexgrad/Kokoro-82M-v1.1-zh`
- Character art and 3D model — original work by the repository author
