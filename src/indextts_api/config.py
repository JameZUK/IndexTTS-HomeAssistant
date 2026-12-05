"""Runtime configuration, all overridable by environment variable."""
from __future__ import annotations

import os
from pathlib import Path


def _flag(name: str, default: bool) -> bool:
    return os.getenv(name, "1" if default else "0") not in ("0", "false", "False", "no")


# Which model: "2" (IndexTTS-2) or "2.5". Each has its own checkpoint directory, so switching
# is one variable and a restart. 2.0 is the default: 2.5 was tried and rolled back on
# 2026-11-20 because it turns British voices American (upstream #794/#759/#801): two
# British voices lost their accents while an American one was fine, and nothing in 2.5's
# controls fixes it.
VERSION = os.getenv("INDEXTTS_VERSION", "2")
if VERSION not in ("2", "2.5"):
    raise SystemExit(f"INDEXTTS_VERSION must be 2 or 2.5, not {VERSION!r}")


def _default_model_dir() -> Path:
    """Weights relative to the working directory, which is the index-tts checkout (the
    service imports `indextts` from there). Upstream downloads into `checkpoints/`; with
    both versions installed, keep IndexTTS-2 in `checkpoints_2/` and 2.5 in `checkpoints/`."""
    if VERSION == "2" and Path("checkpoints_2").is_dir():
        return Path("checkpoints_2").absolute()
    return Path("checkpoints").absolute()


MODEL_DIR = Path(os.getenv("INDEXTTS_MODEL_DIR") or _default_model_dir())
CFG_PATH = Path(os.getenv("INDEXTTS_CFG", str(MODEL_DIR / "config.yaml")))
VOICE_DIR = Path(os.getenv("INDEXTTS_VOICE_DIR") or Path.home() / "indextts-voices")
CACHE_DIR = Path(os.getenv("INDEXTTS_CACHE_DIR") or Path.home() / "indextts-cache")
OUT_DIR = Path(os.getenv("INDEXTTS_OUT_DIR", "/tmp/indextts-out"))

# Half precision: fp16 on IndexTTS-2, bf16 on 2.5 (what each was released for).
USE_FP16 = _flag("INDEXTTS_FP16", True)
# Upstream's optional speed-ups. Defaults are what measured best on an RTX 2000 Ada
# (16 GB, 2026-11-20); see the README's "Performance, measured".
ACCEL = _flag("INDEXTTS_ACCEL", False)              # triton + CUDA-graph GPT engine; needs flash_attn + gcc
TORCH_COMPILE = _flag("INDEXTTS_TORCH_COMPILE", False)
CUDA_KERNEL = _flag("INDEXTTS_CUDA_KERNEL", False)  # BigVGAN fused kernel; JIT-built, needs nvcc
DEEPSPEED = _flag("INDEXTTS_DEEPSPEED", False)
QWEN_EMO = _flag("INDEXTTS_QWEN_EMO", True)         # emotion-from-text; ~1.2 GB VRAM
UPSTREAM_NUM_BEAMS = 3
NUM_BEAMS = int(os.getenv("INDEXTTS_NUM_BEAMS", str(UPSTREAM_NUM_BEAMS)))
LANG = os.getenv("INDEXTTS_LANG", "EN")             # 2.5 only; per-request `lang` overrides
LANGS = ("EN", "ZH", "ZHEN", "JA", "ES", "AR")

# Emotion when a request names none and the voice has no default of its own: "none" leaves
# the delivery to the reference clip, which is how the voices sounded best in listening
# tests; "auto" reads it from the text with QwenEmotion (~2.4 s a call, and on 2.5 it
# spoiled the delivery of at least one voice). A message can still ask for any emotion with a [tts: ...] directive.
DEFAULT_EMOTION = os.getenv("INDEXTTS_DEFAULT_EMOTION", "none")
AUTO_EMO_ALPHA = float(os.getenv("INDEXTTS_AUTO_EMO_ALPHA", "0.6"))   # upstream's example

# Pronunciation fixes, applied to every request (2.5 only): one "word | CMU phonemes" a line.
LEXICON = Path(os.getenv("INDEXTTS_LEXICON", str(VOICE_DIR / "lexicon.txt")))

# Stream long renders piece by piece (WAV with an open-ended length). `stream` per request
# overrides; short text is always one piece and is never streamed.
STREAM = _flag("INDEXTTS_STREAM", True)

IDLE_UNLOAD_S = int(os.getenv("INDEXTTS_IDLE_UNLOAD_S", "0"))   # 0 = stay resident
WARM_VOICE = os.getenv("INDEXTTS_WARM_VOICE", "")               # conditioning to pre-warm
PHRASE_CACHE = _flag("INDEXTTS_PHRASE_CACHE", True)
CACHE_MAX_MB = int(os.getenv("INDEXTTS_CACHE_MAX_MB", "2048"))
# Text longer than this is cached only when a request sets use_cache: true explicitly. The
# Wyoming bridge cannot send use_cache, so before this every morning briefing and bedtime
# report was kept for good -- never replayed, and listed in full by GET /v1/cache. Household
# phrases are far shorter. The same limit decides which entries /v1/cache lists in full.
CACHE_MAX_CHARS = int(os.getenv("INDEXTTS_CACHE_MAX_CHARS", "400"))

# Clip slots (docs/clip-slots.md): one-off background renders under an unguessable ID.
CLIPS = _flag("INDEXTTS_CLIPS", True)
CLIPS_DIR = Path(os.getenv("INDEXTTS_CLIPS_DIR") or Path.home() / "indextts-clips")
CLIPS_MAX_QUEUED = int(os.getenv("INDEXTTS_CLIPS_MAX_QUEUED", "4"))   # queued + rendering
CLIPS_MAX_MB = int(os.getenv("INDEXTTS_CLIPS_MAX_MB", "512"))
CLIPS_DEFAULT_TTL_S = int(os.getenv("INDEXTTS_CLIPS_DEFAULT_TTL_S", "86400"))

# How long a render takes, until enough calls have been timed to fit it live:
# (seconds per second of audio, seconds per call). Fitted on an RTX 2000 Ada on 2026-11-20 from
# IndexTTS's own per-call timing lines: IndexTTS-2 1.22 s/s + 2.6 s, IndexTTS-2.5 0.72 s/s + 3.8 s.
RENDER_MODEL_DEFAULT = {"2": (1.22, 2.6), "2.5": (0.72, 3.8)}[VERSION]
CHARS_PER_AUDIO_S_DEFAULT = 15.5   # English voices measured 14.9-16.4

# Long-form synthesis (longform.py): cut at sentence and paragraph breaks and join with the
# voice's own room tone, instead of IndexTTS's comma cuts and 200 ms of zeros.
LONGFORM = _flag("INDEXTTS_LONGFORM", True)


def _pauses(spec: str) -> dict[str, int]:
    """'paragraph=350,sentence=120,clause=60' -> {'paragraph': 350, ...}. Unknown or
    malformed entries are ignored rather than failing the service at start."""
    out: dict[str, int] = {}
    for part in spec.split(","):
        k, _, v = part.partition("=")
        k = k.strip()
        if k in ("clause", "sentence", "paragraph") and v.strip().isdigit():
            out[k] = int(v)
    return out


PAUSE_MS = _pauses(os.getenv("INDEXTTS_PAUSE_MS", ""))   # empty = longform's defaults

MODEL_NAME = "indextts-2"         # what /v1/models advertises; clients send it back
MODEL_TAG = "indextts-2.5" if VERSION == "2.5" else ""   # in cache keys: 2.5 audio differs

# Fixed by the model; the order is load-bearing. Upstream README documents it.
EMOTIONS = ["happy", "angry", "sad", "afraid", "disgusted", "melancholic", "surprised", "calm"]

# --- reference-clip policy -------------------------------------------------------------
# Hard limits (reject outside these) and the band that actually clones well. Measured on
# an RTX 2000 Ada: a trimmed 9 s reference synthesised at RTF 1.57 where the same voice's
# untrimmed 23 s clip managed only 2.00, so a tight reference is faster *and* cleaner.
REF_MIN_S, REF_MAX_S = 2.0, 60.0
REF_PREFERRED_S = (6.0, 15.0)

# Normalisation targets. Every stored reference is brought to these so that cloned output
# is consistent between voices instead of inheriting each clip's recording level.
TARGET_SR = 24000
TARGET_RMS_DBFS = -20.0
TARGET_PEAK_CEILING_DBFS = -1.0
TRIM_SILENCE_DB = -45.0      # frames quieter than this at the edges are trimmed
KEEP_EDGE_SILENCE_S = 0.05

# Per-voice output level (levels.py). The reference normalisation above does NOT make the
# output consistent: 34 voices measured on 2026-12-05 still spanned 5.7 LU. So each voice also gets
# one fixed gain from levels.json (written by python -m indextts_api.calibrate), applied as audio
# leaves the server. It is one gain per voice, never per clip, so a voice keeps its own ups
# and downs. The ceiling only holds back a boost that would clip.
LEVELS = _flag("INDEXTTS_LEVELS", True)
LEVELS_FILE = Path(os.getenv("INDEXTTS_LEVELS_FILE", str(VOICE_DIR / "levels.json")))
LEVEL_TARGET_LUFS = float(os.getenv("INDEXTTS_LEVEL_TARGET_LUFS", "-20"))
LEVEL_CEILING_DBFS = float(os.getenv("INDEXTTS_LEVEL_CEILING_DBFS", "-1"))

# Thresholds for the quality verdict.
# True SNR needs VAD, so instead: how loud the quietest passages are in absolute terms.
# Above this there is audible background, which gets cloned along with the voice.
MAX_QUIET_LEVEL_DBFS = -48.0
# Dynamic range below which a clip is taken to have no pauses, so its quiet frames must
# not be read as a noise floor.
PAUSE_RANGE_DB = 12.0
MIN_BANDWIDTH_HZ = 7000.0    # lossy/telephone sources sound dull when cloned
MAX_CLIPPED_PCT = 0.10
