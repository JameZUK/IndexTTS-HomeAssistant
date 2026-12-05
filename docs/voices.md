# Making voices

How to turn a recording into a voice, and how to shape it once it exists. For finding and
cutting good recordings, and consent, see [references.md](references.md).

## There is no training step

IndexTTS-2 is **zero-shot**. You don't train a voice: the model derives a speaker embedding from
the reference clip at inference time, every time. Uploading a sample *is* creating the voice.

So what makes voices consistent isn't training but **ingest discipline**, which is most of what
this service does:

| Problem | What this does about it |
|---|---|
| Two clips of the same person at different levels clone differently | Normalises every reference to a fixed RMS, peak ceiling and sample rate |
| A 30-second clip is slow and bleeds its delivery into every line | Picks the best few seconds automatically |
| A noisy or lossy sample clones noisy and dull | Analyses it on upload and tells you, before you build on it |
| Re-uploading a voice would serve stale cached audio | Cache keys include a fingerprint of the reference file |

## What makes a good reference clip

A trimmed **9-second** reference synthesised at RTF 1.57, where the same voice's untrimmed
**23-second** clip managed only 2.00. A tight reference is both faster and cleaner. Longer isn't
better.

| Property | Aim for | Why |
|---|---|---|
| **Length** | 6–15 s (hard limits 2–60 s) | Too short starves the model; too long is slower and carries the original delivery into everything |
| **Content** | Continuous, ordinary speech | Pauses, music and laughter are wasted reference |
| **Tone** | Level and even, for an announcement voice | Pitch and energy variance in the reference carries through. A theatrical clip makes "the back door is open" sound theatrical |
| **Noise** | Quiet passages below −48 dBFS | Background noise is cloned along with the voice |
| **Bandwidth** | ≥ 7 kHz of real energy | A 64 kbps mp3 stops around 11 kHz and clones dull |
| **Level** | Peak above −30 dBFS, no clipping | Normalising a quiet clip lifts its noise floor too |
| **Channels / rate** | Anything | Downmixed and resampled on ingest |

## Check a clip first

This stores nothing:

```sh
curl -s -X POST http://localhost:8021/v1/voices/analyze -F voice_file=@sample.mp3 | jq
```

It returns:

- a `verdict` of `ok`, `warn` or `reject`;
- plain-English `guidance`;
- the chosen `auto_trim` window;
- the measurements before and after normalisation: quiet-passage level, bandwidth, clipping,
  silence, pitch median and spread.

The console does the same, then lets you name the voice and add it:

![Measuring a 38-second recording: verdict ok, the 10-second window auto-trim chose, and the measurements, ready to save as a voice](images/measure.png)

## The browser console

<http://localhost:8021/> serves a single-page console for:

- uploading and measuring references;
- auditioning voices with moods;
- pre-rendering phrase sets;
- inspecting and clearing the cache.

The upload flow is deliberately two-step and mirrors the API: **measure first**, read the
verdict and the proposed auto-trim window, *then* name and commit. A bad reference is caught
before it becomes a voice you build announcements on.

It's one file served from the package (`static/index.html`). There's no build step and no
dependency beyond the fonts, and it falls back to system fonts offline.

![Auditioning a voice with the happy mood. The line is already cached, so it comes back as a hit with no synthesis; below, the cached phrases with their voice and mood](images/audition.png)

<sub>Demo voices made from synthetic audio.</sub>

## Creating a voice

```sh
# Automatic: the best ~10 s window is chosen for you
curl -X POST http://localhost:8021/v1/voices \
     -F voice_file=@narrator.wav -F voice_name=narrator

# Or pick the window yourself
curl -X POST http://localhost:8021/v1/voices \
     -F voice_file=@narrator.wav -F voice_name=narrator -F start=12 -F duration=9

# Give a voice a default mood, used when a request names none
curl -X POST http://localhost:8021/v1/voices \
     -F voice_file=@narrator.wav -F voice_name=narrator-calm -F default_emotion=calm
```

Form fields: `voice_name` (required), `start`, `duration`, `auto_trim` (default true),
`target_s`, `default_emotion`, `overwrite`, `normalise`, `accept_warnings`.

Voice names match `^[a-z0-9][a-z0-9_-]{0,47}$`.

**Accents** work the same way, and only this way: there's no accent parameter. An Irish voice
needs an Irish reference clip; a Scottish voice needs a Scottish one.

## A voice's default mood

Home Assistant only ever names a voice, so a voice can carry its own default. Set it in place,
without re-uploading:

```sh
curl -X PATCH http://localhost:8021/v1/voices/narrator -H 'Content-Type: application/json' \
     -d '{"default_emotion": "calm"}'          # or auto, none, null
```

A request's own emotion still wins. The emotions themselves are described in
[api.md](api.md#emotion).

## A borrowed delivery

A voice's timbre and its delivery can come from different clips. Store a short second clip with
exactly the delivery you want (3 s is enough), then make it the voice's default:

```sh
curl -X PATCH http://localhost:8021/v1/voices/butler -H 'Content-Type: application/json' \
     -d '{"default_emotion": "like:butler-delivery", "default_emo_alpha": 0.7}'
```

- `default_emo_alpha` (0–1, `null` to clear) is the strength of the voice's default when a
  request sets no `emo_alpha`. A request's own emotion or `emo_alpha` still wins.
- A clip that another voice borrows from can't be deleted (409) until that voice's default
  changes.
- If its file goes missing anyway, the voice falls back to `none` rather than failing.

## Effects

A clone copies how its reference sounds at the mouth, so an effect on the clip (a shimmer,
a chorus) mostly doesn't survive cloning. A voice that should always carry one gets it after
synthesis instead:

```sh
curl -X PATCH http://localhost:8021/v1/voices/assistant -H 'Content-Type: application/json' \
     -d '{"fx": "shimmer"}'                    # null removes it
```

- It runs on every path: speech, each stream piece, prerender and clips.
- It's part of the cache key (`fx@VERSION`), so changing or removing it never serves the
  other sound.
- It's pure numpy (`fx.py`), with no ffmpeg.

Presets:

- `shimmer`: a faint octave (0.24) and fifth (0.12) above the voice through a phase
  vocoder, a 55 ms chorus, then back to the dry render's loudness under a 0.97 peak
  ceiling. Costs ~1 s per 18 s of audio. Made for a synthetic assistant voice.

**Re-uploading a voice writes fresh metadata,** so set its `fx` and default delivery again
afterwards.

## Levels: one gain per voice

A clone comes out about as loud as its reference recording, even after the reference has
been normalised. In a library of 34 voices, the same phrases ranged from -17.0 to -22.8 LUFS,
a spread of 5.7 LU. So each voice gets **one fixed gain**, which moves its median loudness to
-20 LUFS.

It's deliberately not per-clip normalisation. Every clip in a voice moves by the same amount, so
the voice keeps its own ups and downs. The one exception: a boost that would push a clip's peak
past -1 dBFS is held back for that clip, so nothing clips.

After adding voices, pre-render a fixed set of phrases in each, then measure:

```sh
cd ~/index-tts && .venv/bin/python -m indextts_api.calibrate --dry-run   # then without
```

A new voice plays at 0 dB until it has 20 cached clips. Responses carry `X-Level-dB`. The design,
the meter and the measurements are in [voice-levels.md](voice-levels.md).
