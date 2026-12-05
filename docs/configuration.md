# Install, configure and run

## Requirements

- **Linux with systemd and an NVIDIA GPU** with about 8 GB of VRAM free. IndexTTS-2 in fp16
  peaked at 8.0 GB here, emotion-from-text model included.
- **IndexTTS**, installed as its [README](https://github.com/index-tts/index-tts) describes:
  cloned to `~/index-tts`, `uv sync` done, and the IndexTTS-2 weights in `checkpoints/`. This
  server runs inside that venv, because it imports the `indextts` package.
- **For Home Assistant:** Docker somewhere on the LAN for `wyoming_openai`
  ([home-assistant.md](home-assistant.md)).
- No ffmpeg. Audio handling is numpy and soundfile.

## Installing

```sh
git clone https://github.com/JameZUK/IndexTTS-HomeAssistant.git
cd IndexTTS-HomeAssistant
sudo ./deploy/install.sh
```

`install.sh`:

1. installs the API's three dependencies (fastapi, uvicorn, python-multipart) into the
   index-tts venv, with `uv` if it can find it and `pip` otherwise;
2. copies the `indextts_api` package into the index-tts checkout, beside the model code;
3. writes `/etc/systemd/system/indextts-api.service` from the template in `deploy/`;
4. enables and restarts the service, then waits for `/health` to return 200 (the first model
   load takes 30–45 s).

| Variable | Default | |
|---|---|---|
| `SERVICE_USER` | the user who ran `sudo` | who the service runs as |
| `INDEX_TTS_DIR` | `~SERVICE_USER/index-tts` | the index-tts checkout |
| `PORT` | `8021` | where the API listens |

Run it again after pulling changes. It always restarts the service, because `enable --now` only
starts a stopped unit and would leave the old code running.

## Settings

All settings are environment variables in the installed unit
(`/etc/systemd/system/indextts-api.service`). After editing it, run
`sudo systemctl daemon-reload && sudo systemctl restart indextts-api`. Paths under `~` are the
service user's home.

| Variable | Default | |
|---|---|---|
| `INDEXTTS_VERSION` | `2` | `2` (IndexTTS-2) or `2.5` |
| `INDEXTTS_MODEL_DIR` | `checkpoints_2/` if it exists (2.0), else `checkpoints/` | weights, relative to the index-tts checkout |
| `INDEXTTS_CFG` | `<model dir>/config.yaml` | model config |
| `INDEXTTS_VOICE_DIR` | `~/indextts-voices` | voice library |
| `INDEXTTS_CACHE_DIR` | `~/indextts-cache` | phrase cache |
| `INDEXTTS_CLIPS_DIR` | `~/indextts-clips` | clip renders |
| `INDEXTTS_OUT_DIR` | `/tmp/indextts-out` | temporary renders |
| `INDEXTTS_FP16` | `1` | half precision (bf16 on 2.5) |
| `INDEXTTS_IDLE_UNLOAD_S` | `0` | seconds idle before releasing ~7.3 GB of VRAM; 0 keeps it resident |
| `INDEXTTS_WARM_VOICE` | first voice | whose conditioning to pre-warm at startup |
| `INDEXTTS_QWEN_EMO` | `1` | load QwenEmotion (emotion from text, ~1.2 GB) |
| `INDEXTTS_DEFAULT_EMOTION` | `none` | when neither request nor voice names one |
| `INDEXTTS_AUTO_EMO_ALPHA` | `0.6` | strength of `auto` |
| `INDEXTTS_NUM_BEAMS` | `3` | upstream's default |
| `INDEXTTS_LANG` | `EN` | 2.5 only |
| `INDEXTTS_LEXICON` | `<voice dir>/lexicon.txt` | pronunciation lexicon (2.5) |
| `INDEXTTS_STREAM` | `1` | stream long renders ([long-text.md](long-text.md)) |
| `INDEXTTS_LONGFORM` | `1` | sentence/paragraph cutting and joining |
| `INDEXTTS_PAUSE_MS` | `paragraph=350,sentence=120,clause=60` | room tone per break |
| `INDEXTTS_PHRASE_CACHE` | `1` | enable the cache |
| `INDEXTTS_CACHE_MAX_MB` | `2048` | LRU cap |
| `INDEXTTS_CACHE_MAX_CHARS` | `400` | longer text is cached only on request |
| `INDEXTTS_CLIPS` | `1` | `0` turns the clip endpoints off (404) |
| `INDEXTTS_CLIPS_MAX_QUEUED` | `4` | queued + rendering |
| `INDEXTTS_CLIPS_MAX_MB` | `512` | ready clips on disk |
| `INDEXTTS_CLIPS_DEFAULT_TTL_S` | `86400` | clip lifetime once ready |
| `INDEXTTS_LEVELS` | `1` | per-voice output gain ([voice-levels.md](voice-levels.md)) |
| `INDEXTTS_LEVELS_FILE` | `<voice dir>/levels.json` | the gain table, written by `python -m indextts_api.calibrate` |
| `INDEXTTS_LEVEL_TARGET_LUFS` | `-20` | calibration target |
| `INDEXTTS_LEVEL_CEILING_DBFS` | `-1` | peak guard on boosts |
| `INDEXTTS_ACCEL` `INDEXTTS_TORCH_COMPILE` `INDEXTTS_CUDA_KERNEL` `INDEXTTS_DEEPSPEED` | `0` | upstream's speed-ups ([performance.md](performance.md)) |

## Running IndexTTS-2.5

Set `INDEXTTS_VERSION=2.5` in the unit (weights in `checkpoints/`, or set `INDEXTTS_MODEL_DIR`),
then restart. Each version has its own cache keys, so switching back and forth never serves one
model's audio as the other's. Read [why it isn't the default](performance.md#why-not-indextts-25)
first.

## Running it

- **`/health`** returns 503 until the model is usable, then 200. It reports the voices, cache,
  clips, levels, the fitted render model, and which speed-ups actually took effect.
- **A restart takes ~40–45 s**, and the voices are unavailable for that time. Check `/health` for
  queued or rendering clips first: they can't survive a restart.
- **Reading the log:** `journalctl -u indextts-api -q -o cat | grep indextts_api:` shows the
  voice, emotion, pieces and cache hits of each request. The unit sets `PYTHONUNBUFFERED=1` so
  IndexTTS's own `>>` lines arrive in order.
- **If speech starts failing with 500s, check file descriptors first:**
  `ls /proc/$(systemctl show -p MainPID --value indextts-api)/fd | wc -l`. A leak killed the
  service once (2026-11-26). It is fixed, and the count stays flat at ~50.
- **Releasing the GPU:** `INDEXTTS_IDLE_UNLOAD_S=900` frees the VRAM after 15 idle minutes, at
  the cost of a 25–45 s reload on the next request.

## Benchmarking

From the index-tts checkout, with the service stopped (one IndexTTS needs most of the card):

```sh
cd ~/index-tts
.venv/bin/python /path/to/IndexTTS-HomeAssistant/deploy/bench.py \
    --version 2 --name baseline --voice ~/indextts-voices/narrator.wav --out /tmp/bench
python3 /path/to/IndexTTS-HomeAssistant/deploy/bench_wer.py /tmp/bench \
    --stt http://127.0.0.1:8000/v1/audio/transcriptions
```

`bench.py` runs one configuration per process (`--accel`, `--compile`, `--cuda-kernel`,
`--deepspeed`, `--beams`). `bench_wer.py` scores every render through any OpenAI-compatible
Whisper endpoint, because a faster setting that garbles the speech isn't faster.

## Development

```sh
python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
.venv/bin/python -m pytest -q        # 217 tests, no GPU or model needed
```

The suite stubs the engine, so everything but the model itself is tested on any machine. CI runs
it on Python 3.11–3.13.
