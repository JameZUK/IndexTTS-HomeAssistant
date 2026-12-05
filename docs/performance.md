# Performance and reliability

Everything here was measured on an RTX 2000 Ada (16 GB, shared with other models), in
November 2026.

## IndexTTS-2, as deployed

fp16, from IndexTTS's own timing lines:

| | |
|---|---|
| Cost per render, fitted | **1.22 s per second of speech + 2.6 s per call** |
| Share of time: GPT / s2mel / vocoder | **62% / 28% / 5%** |
| Fresh short line (`none` or a named emotion) | ~4–5 s; ~7 s with `auto` |
| 47 s briefing, streamed | first audio 41 s, done 66 s, no stall |
| Cache hit | 3–4 ms |
| After switching voice | +0.6 s, once (conditioning is cached for one voice) |
| Model load | 30–45 s |

Not yet tried on 2.0:

- `accel`, which targets that 62% (it needs flash_attn and gcc);
- one beam;
- `torch.compile`;
- fewer s2mel diffusion steps (hard-coded to 25 upstream);
- shorter references (the fixed cost);
- a larger piece budget.

All but `accel` and `torch.compile` can change the sound, so a listening test comes before any
of them.

## Why not IndexTTS-2.5

2.5 was deployed on 2026-11-20 and rolled back the same day. It's ~30% faster with the same word
error rate, but **it turns British voices American**. Two British voices lost their accents; an
American one was fine. No 2.5 setting fixes it, and upstream has it open (discussion #794,
issues #759 and #801).

The cause is 2.5's speaker conditioning: one CAMPPlus embedding instead of 2.0's
sequence-level reference features, plus a forced `<|EN|>` language token. **Speed and WER
can't catch this, so judge a model change by ear, or by speaker similarity, before deploying
it.**

### The comparison

`deploy/bench.py` runs one configuration per fresh process (no compile cache or graphs leak
between runs); `deploy/bench_wer.py` scores every render with Whisper. RTF over three texts,
best of three renders each:

| Config | Load | VRAM after load | Peak | RTF | WER |
|---|---:|---:|---:|---:|---:|
| IndexTTS-2, fp16 | 30 s | 6.5 GB | 8.0 GB | 1.37 | 4.3% |
| **IndexTTS-2.5, bf16** | 27 s | 6.4 GB | 7.3 GB | **0.95–1.03** | **4.3%** |
| 2.5 + `accel` | 39 s | **8.0 GB** | 8.8 GB | 1.07 | 4.3% |
| 2.5 + `accel` + 1 beam | 34 s | 8.0 GB | 8.8 GB | 1.01 | **7.2%** |
| 2.5 + 1 beam | 27 s | 6.4 GB | 7.3 GB | 1.00 | 4.3% |
| 2.5 + `torch_compile` | 23 s | 6.0 GB | 7.4 GB | 1.03 | 4.3% |
| 2.5 + CUDA kernel | — | — | — | falls back | — |

- **Run-to-run noise is about ±5–10%.** An identical configuration measured 0.95 and 1.05,
  so single-beam's apparent 7% did not reproduce.
- **The 4.3% WER is normalisation, not error.** The front end says "it is" for "It's", and
  Whisper writes "10.30". **`accel` + single-beam made a real one: "rising to nine" →
  "rising tonight".**
- **`accel` works but doesn't pay here.** It cut the GPT stage 4.24 → 3.51 s (−17%), but in
  2.5 GPT is only ~45% of a render (s2mel ~40%, vocoder ~5%), so the total gain is inside the
  noise. It also costs **1.6 GB** on a full card. It needs `flash_attn` (prebuilt wheel
  `2.8.3.post2+cu12torch2.8cxx11abiTRUE-cp311`) and a C compiler (gcc) for triton.
- **The CUDA kernel** JIT-builds with `nvcc`; without it, IndexTTS falls back to torch.
  **DeepSpeed** accelerates the same stage as `accel`.
- **On 2.5 every call costs ~3.8 s before any audio**, whatever its length (fitted: 0.72 s per
  second of audio + 3.8 s). That's why short lines run at RTF ~2 and long pieces at under 1.
- Emotion from text adds ~2.4 s per reading (run on its own thread, read ahead).

All speed-ups stay one variable away (`INDEXTTS_ACCEL`, `INDEXTTS_TORCH_COMPILE`,
`INDEXTTS_CUDA_KERNEL`, `INDEXTTS_DEEPSPEED`, `INDEXTTS_NUM_BEAMS`). `/health` reports what the
model actually ended up with, which can differ from what was asked for.

### Differences on 2.0

- `speed` and `lang` are dropped.
- The lexicon isn't applied, and inline `<word|PHONES>` markup is reduced to the plain word,
  rather than being read aloud.
- Generation settings enter the cache key only when they differ from upstream's, so a change
  of default never orphans phrases cached before it. A test pins an old-style key as a hit.

## Reliability

- **One model instance, one synthesis at a time,** behind a lock. The model isn't thread-safe,
  and a second copy wouldn't fit in VRAM.
- **`/health` returns 503 until the model is loaded.** Some TTS servers return 200 while still
  initialising, which makes naive readiness checks pass minutes early; this one doesn't.
- **Writes are atomic.** References and cache entries are written to a `.part` file and renamed,
  so a crash mid-write can't leave a truncated file where a valid one is expected.
- **Streamed WAV headers are handled.** `decode()` reads Kokoro's streamed WAV header, which
  declares `nframes = 0x7FFFFFFF`; a naive reader reports 89,478 seconds of audio.
- **Voice names can't escape the voice directory.** They match `^[a-z0-9][a-z0-9_-]{0,47}$`,
  which admits no `.` or `/`, and a test checks it.
- **systemd restarts it on failure,** with `TimeoutStartSec=300`, because the model load alone
  can take 45 s.
- **There is no authentication.** Run it on a trusted LAN.
