# Clip slots: render long text ahead of time, play it instantly later

**Status: implemented 2026-11-20.** This is the design as it was specified for a Home
Assistant household's morning and bedtime reports; see *As built* at the end for where the
code differs from it.

## Why

On IndexTTS-2, rendering is slower than real time: ~2.6 s per call plus ~1.2–1.4 s per
second of speech. Home Assistant has two long, personalised announcements:

| | Length | Render on 2.0 | Today |
|---|---:|---:|---|
| Morning briefing | ~150 s, ~400 words | ~4–4½ min | silence until the whole render is done |
| Bedtime report | ~60–65 s, ~250 words | ~1½–2 min | the same, at the moment it's due |

HA will compose these early and have the API render them in the background. At the moment
they are due, HA plays the finished file straight away. The phrase cache can't do this job,
for three reasons:

- **It's keyed on the exact text**, so HA would have to carry the identical 2–3 KB text to
  playback time. The only route to a speaker that streams it is a `GET /v1/audio/speech?input=…`
  URL. That puts the whole briefing into the URL, which lands in HA's state and history and
  in this service's access log.
- **It keeps everything for good, and lists it unauthenticated** at `GET /v1/cache`. In
  practice it filled up with every morning briefing, names and expected visitors included
  (found 2026-11-20).
- HA's own TTS cache can't render without playing, and ChimeTTS's `say_url` writes public
  files.

A **clip slot** is a one-off render held under an unguessable ID: private, short-lived, and
playable from a short URL.

## API

All under `/v1/clips`. LAN-only, like the rest of the service. **No endpoint ever returns or
logs the text.**

### `POST /v1/clips`: queue a render

The body takes the same fields as `POST /v1/audio/speech` (`SpeechRequest`): `input`,
`voice`, `emotion`, `emo_alpha`, `emo_reference`, `num_beams`, `temperature`, `top_p`,
`top_k`, `max_text_tokens_per_segment`, `longform`. Leading and per-paragraph
`[tts: …]` directives work too. It adds:

| Field | Default | Meaning |
|---|---|---|
| `label` | `null` | a short, non-secret tag for logs and status (`"morning"`, `"bedtime"`), max 32 chars, `[a-z0-9_-]` |
| `ttl_s` | 86400 | delete the clip this long after it is ready; 60–604800 |
| `replaces` | `null` | the ID of an older clip, deleted only once this one is **ready**, so the caller always has something playable |
| `priority` | `"background"` | `"background"` gives way to live requests between pieces (see *Scheduling*); `"normal"` behaves like a live request |

`use_cache`, `stream` and `response_format` aren't accepted (422). A clip never touches
the phrase cache, and is always WAV.

Response **202**:

```json
{
  "id": "Zq3V…",                         // secrets.token_urlsafe(16): 128 bits, unguessable
  "status": "queued",
  "url": "/v1/clips/Zq3V….wav",
  "label": "morning",
  "voice": "narrator",
  "pieces": 9,
  "estimate": {"audio_s": 148.0, "render_s": 205.0, "ready_by": "2026-11-21T06:18:25Z"}
}
```

`estimate` comes from the same render model the stream uses (`_render_model`, fitted to
recent pieces). The characters-per-second figure comes from recent renders of that voice. HA
uses `render_s` to decide how early to start, so make it honest, not optimistic.

Errors:
- **400/422** for a bad voice, directive or field, exactly as `/v1/audio/speech`.
- **429** when the clip queue is full (`INDEXTTS_CLIPS_MAX_QUEUED`, default 4).

### `GET /v1/clips/{id}`: status (JSON)

```json
{
  "id": "Zq3V…", "label": "morning", "voice": "narrator", "emotion": "none",
  "status": "rendering",                 // queued | rendering | ready | failed | cancelled
  "pieces_done": 4, "pieces": 9,
  "audio_s": 61.2,                       // rendered so far; the total once ready
  "created": "…", "started": "…", "ready_at": null, "expires_at": null,
  "eta_s": 118,                          // re-estimated after each piece; 0 when ready
  "error": null
}
```

Returns **404** for an unknown, expired or deleted ID. Once a clip is `ready`, `audio_s` is
the exact length, which HA needs for its speaker lock.

### `GET /v1/clips/{id}.wav`: the audio

- **200** with `audio/wav` once ready. Serve it with `FileResponse`, giving a real
  `Content-Length` and **Range support**, because Cast devices may range-request.
- **425 Too Early** while queued or rendering, with a `Retry-After` header set from `eta_s`.
- **404** otherwise.
- No streaming of a half-done clip. HA plays a clip only once it is ready, and uses the live
  path if it isn't.

### `DELETE /v1/clips/{id}`

- Deletes a ready clip.
- **Cancels a queued or rendering one.** A rendering clip stops after its current piece
  (synthesis of a piece can't be interrupted) and frees the GPU for whatever is waiting.
- 204, or 404 if the ID is unknown.

There is **no list endpoint.** `GET /health` gains counts only:

```json
"clips": {"queued": 0, "rendering": 1, "ready": 2, "bytes": 13107200,
          "max_queued": 4, "dir": "/home/you/indextts-clips"},
"render_model": {"per_call_s": 2.6, "per_audio_s": 1.24, "chars_per_audio_s": {"narrator": 15.8, "butler": 14.9}}
```

`render_model` lets HA estimate lead time before it has composed anything. It can be the
values from the last N renders, the fitted values, or a mix.

## Behaviour

### Rendering
- Run the **same `_prepare`** as `/v1/audio/speech`, so directives, the default emotion,
  `like=`, per-paragraph settings and long-form planning all behave identically.
- Render with the **same piece loop and `LF.join`** as `_render`, so the joins sound the same
  as a streamed or cached render. Write to `<CLIPS_DIR>/<id>.part.wav`, then rename to
  `<id>.wav` when finished (atomic).
- **Keep the text in memory only.** It must not be written to disk, the metadata file or the
  log. The log line follows the existing style with no text:
  `clip Zq3V… morning narrator/none: 9 piece(s), 2214 chars`.
  - **The model's own prints:** `infer_v2.py` prints the text (`origin text:…`, line 404)
    and the segments (line 536) only when `verbose` is set. `_synth_blocking` passes
    `verbose=False`, so keep it that way for clips.
  - **One leak remains:** the unknown-token warning (lines 528–530) is printed regardless,
    and lists the tokens that couldn't be encoded. Those are fragments, not the text, but
    worth knowing.
- Metadata goes in `<id>.json`, holding status, timestamps, voice, label, emotion label,
  pieces, `audio_s`, the `ttl_s` expiry and a **SHA-256 of the prepared text** (so a repeat
  submit can be recognised), but **not** the text.

### Scheduling
- **One clip renders at a time**, FIFO, in a background task started in `lifespan`. Other
  clips wait as `queued`.
- **Each piece takes `engine.lock` separately**, as `_render` already does, so live requests
  interleave between pieces. `asyncio.Lock` wakes waiters in FIFO order and doesn't let the
  releasing task barge back in, so a live request queued during a piece gets the lock next.
- **Background priority (should).** Before each piece, a `background` clip also waits while
  any foreground request is waiting for the engine: keep a counter of waiting foreground
  callers. Without this, a live announcement can still land behind one clip piece
  (~10–17 s). With it, the worst case is the piece already running.
- **Duplicate submit:** if a `queued`, `rendering` or `ready` clip has the same text hash,
  voice and params, return **200** with that clip instead of rendering again.
  - HA's morning job can fire twice, for example after an HA restart. This makes a retry free.

### Lifetime and storage
- `INDEXTTS_CLIPS_DIR` (default `~/indextts-clips`), created at start with mode 0700.
- A **janitor** runs at start and every 5 minutes. It deletes expired clips and orphaned
  `.part.wav`/`.json` files. It also enforces `INDEXTTS_CLIPS_MAX_MB` (default 512) by
  deleting the oldest **ready** clips first; it never deletes a queued or rendering one.
- **Restart:**
  - **Ready clips survive**: metadata and WAV are on disk.
  - **Queued and rendering clips do not**, because their text was only in memory. On start
    they're marked `failed` (`error: "service restarted"`), so HA sees a definite state
    rather than a 404 that looks like an expiry.
  - Their `.part.wav` is deleted.
- `replaces` deletes the old clip as soon as the new one is `ready`. If the new one fails,
  the old one stays.

### Config (all optional)

| Env | Default |
|---|---|
| `INDEXTTS_CLIPS` | `1`. `0` turns the endpoints off with 404 |
| `INDEXTTS_CLIPS_DIR` | `~/indextts-clips` |
| `INDEXTTS_CLIPS_MAX_QUEUED` | `4` |
| `INDEXTTS_CLIPS_MAX_MB` | `512` |
| `INDEXTTS_CLIPS_DEFAULT_TTL_S` | `86400` |

## How Home Assistant uses it

1. **Compose:** HA's AI writes the briefing, keeping its paragraph breaks and `…` pauses,
   which a typical announce script flattens. It's sent here directly, so per-paragraph
   `[tts: emotion=…]` works.
2. **Submit:** a `rest_command` POSTs `/v1/clips` with `label`, `voice`, `ttl_s` and, for a
   bedtime re-render, `replaces`. No secret is needed. HA stores the returned `id` and
   `estimate` in helpers.
3. **Poll:** `GET /v1/clips/{id}` (a `rest_command` with `response_variable`) until `ready`,
   or until it's time to play.
4. **Play:** the announce script gets a "clip" mode. It still claims the speaker for
   `audio_s`, sets the volume and pauses music, then calls `media_player.play_media` with
   `http://tts-host:8021/v1/clips/<id>.wav` and restores everything afterwards.
5. **Late-breaking items:** at bedtime, the volatile items (open windows and doors, the
   alarm) are spoken live in the same voice. That's an ordinary `/v1/audio/speech` request
   sent the moment the clip starts playing, so it renders while the clip plays.
6. **Tidy:** HA deletes the clip after it has played, or lets the TTL take it. Before playing
   a bedtime clip it cancels any re-render still running, to free the engine for the live
   tail.

**What the URL exposes:** only the ID. It never contains text. Anyone on the LAN who has
the ID can fetch the audio until it's deleted or expires. That's the same exposure as today's
API, but scoped to a single clip.

## Related changes worth doing at the same time

- **Phrase-cache privacy** (found 2026-11-20). Every long bridge request is cached forever
  and listed in full by `GET /v1/cache`. Suggestions:
  - **(a)** `INDEXTTS_CACHE_MAX_CHARS` (e.g. 400): don't cache longer text unless a request
    sets `use_cache: true` explicitly. The bridge never does, so briefings stop landing there.
  - **(b)** Truncate or hash `text` in the `/v1/cache` listing.
  - **(c)** A one-off purge of today's briefing and bedtime entries.
- **`PYTHONUNBUFFERED=1` in the unit.** IndexTTS's own `>>` prints are block-buffered, so
  they reach the journal late, in the next request's window. That made one-piece requests
  look double-rendered during the 2026-11-20 retest.
- **Bridge voices.** The Wyoming bridge only offers the voices in its `TTS_VOICES`. Clips
  take any library voice, so this matters only for the live tail.

## Tests

- **Lifecycle:** submit → `queued` → `rendering` → `ready`, and the `.wav` serves 200 with
  `Content-Length`. A Range request returns 206.
- **425** with `Retry-After` before ready; **404** after DELETE and after TTL expiry (fake
  clock); **429** when the queue is full.
- **Cancel:** DELETE while rendering stops after the current piece. The part file is
  removed and status becomes `cancelled` (or 404).
- **`replaces`:** the old clip is deleted only once the new one is ready, and kept if the
  new one fails.
- **Duplicate submit** returns the existing clip, and doesn't render twice.
- **Privacy:** after a full lifecycle, grep `<CLIPS_DIR>`, the metadata, the log capture
  and `/v1/cache` for a marker word from the input. It must appear nowhere. The phrase cache
  gains no entry.
- **Interleaving:** while a 5-piece background clip renders, a live `/v1/audio/speech`
  request starts within one piece (or at once, with background priority).
- **Restart:**
  - a ready clip still serves;
  - a rendering one reports `failed` / "service restarted";
  - no `.part.wav` is left behind.
- **Same audio pipeline:** a clip of a 3-paragraph text has `pieces` = 3, and its joins
  match `_render`'s, using a deterministic fake engine as in `test_longform.py`.

## Acceptance (on the GPU host)

- A 2-minute, 6-paragraph test clip renders in the background. Meanwhile a live
  `tts.speak` line in another voice from HA starts within one piece.
- `play_media` of the ready clip's URL on a Cast display starts within ~1 s and plays
  through.
- The `estimate.render_s` returned at submit is within ±20% of the real render time.
- `GET /v1/cache` doesn't list the clip's text, and neither does the journal.

## As built (2026-11-20)

Everything above is implemented, with these differences:

- **Repeat-submit detection uses the job's cache key**, not a separate SHA-256 of the text.
  The key already hashes the prepared text, voice, every audio setting and the reference
  file's fingerprint, so "same text, voice and params" is exactly one comparison.
- **`DELETE` on a queued or rendering clip removes the ID at once** (404 afterwards); the
  render stops after its current piece and discards its output. So `cancelled` is never a
  status anyone sees; the statuses are `queued`, `rendering`, `ready` and `failed`.
- **A failed clip's status stays readable for an hour** (`expires_at`), then the janitor
  removes it. That includes "service restarted".
- **`INDEXTTS_CLIPS_MAX_QUEUED` counts the rendering clip too** (queued + rendering).
- **`replaces` naming an unknown or expired ID is not an error**: it's a no-op, because a
  stale ID in an HA helper is normal.
- **The `.wav` route answers `HEAD` too**, in case a Cast device probes before fetching.
- **Background priority polls** (every 50 ms) for waiting live requests instead of using an
  event, so the engine object isn't tied to one event loop. Measured in a test: a live
  request issued mid-piece starts as soon as that piece ends.
- **`estimate.render_s`** = Σ over pieces of (rate × predicted audio + per-call cost), plus
  2.4 s for the first QwenEmotion reading when the emotion is `auto`. `ready_by` adds the
  remaining estimate of every clip ahead in the queue. Live requests that interleave aren't
  predicted, so a busy morning makes a clip late, never early.
- **The unknown-token warning** (`infer_v2.py` 528–530) still prints the tokens IndexTTS
  can't encode, as noted above; with `PYTHONUNBUFFERED=1` it lands in the journal promptly.
- **`/v1/prerender` runs at background priority too.** Found in the acceptance run: a long
  prerender batch at foreground priority (HA's clock-time phrases) starved a background clip
  for minutes, because its next phrase was always already waiting. Live requests still go
  first; a prerender and a clip take turns.
- **"Within one piece" can be ~20 s.** Clip pieces are paragraph-sized: in the acceptance
  run a 13.6 s-of-audio piece took 22.5 s, and a live request that arrived 3 s into it
  waited for the rest. Smaller clip pieces would cut that wait at ~2.6 s of render per
  extra piece; not done.
- **Status carries `synth_s`:** the GPU seconds of the clip's own pieces. Wall time
  (`ready_at` − `started`) includes whatever live or prerender work interleaved, so compare
  the estimate with `synth_s`, and use the wall time for lead-time learning.
