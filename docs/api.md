# API reference

The server speaks the OpenAI audio API (`POST /v1/audio/speech`), so any OpenAI TTS client
works. Everything else here is an extension. FastAPI's interactive docs are at `/docs`.

## Speaking

```sh
curl -X POST http://localhost:8021/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"input":"The back door has been open for eleven minutes.","voice":"narrator"}' \
  --output out.wav
```

| Field | |
|---|---|
| `input` | the text (required) |
| `voice` | library name; defaults to the first stored voice |
| `emotion` | one of `happy angry sad afraid disgusted melancholic surprised calm`, or `auto` / `none` |
| `emo_vector` | 8 floats 0–1 in that order, for blends |
| `emo_text` | a description, converted to emotion by the model |
| `emo_alpha` | 0–1, how strongly to apply it (default 1.0) |
| `emo_reference` | a stored voice whose *delivery* to borrow ("say it like that"); its timbre is not used |
| `lang` | 2.5: `EN ZH ZHEN JA ES AR`; default `INDEXTTS_LANG` (EN) |
| `speed` | OpenAI speed. 2.5 maps it to `duration_factor = 1/speed` (0.5–2.0); 2.0 ignores it |
| `pronunciations` | `{"Siobhan": "SH IH0 . V AO1 N"}`, merged over the lexicon (2.5) |
| `num_beams` `temperature` `top_p` `top_k` | generation settings; defaults are upstream's (beams 3) |
| `use_cache` | set false to force a fresh render |
| `longform` | false = IndexTTS's own cutting, for A/B; default from `INDEXTTS_LONGFORM` (on) |
| `stream` | false = one complete WAV even for long text; default `INDEXTTS_STREAM` (on) |
| `response_format` | `wav` or `pcm` only. mp3 or opus would need ffmpeg |

Unknown fields are **rejected**, not ignored, so a typo fails loudly.

Response headers report `X-Voice`, `X-Emotion`, `X-Cache` (`hit`/`miss`/`bypass`),
`X-Pieces`, `X-Stream`, `X-Synth-Seconds`, `X-Audio-Seconds`, `X-RTF` and `X-Level-dB`.

`GET /v1/audio/speech?input=...&voice=...&emotion=...` does the same from a URL, which is what
a media player needs ([home-assistant.md](home-assistant.md#playing-a-url)).

## Emotion

Precedence:

1. the request's own: `emo_vector`, `emotion`, `emo_text`, `emo_reference`;
2. the voice's `default_emotion` ([voices.md](voices.md#a-voices-default-mood));
3. `INDEXTTS_DEFAULT_EMOTION`, which defaults to **`none`**, each voice's own delivery. That's
   how the voices sounded best in listening tests.

The modes:

- **`none`**: no emotion conditioning; the delivery is the reference clip's own.
- **an emotion name**: one of the eight, at `emo_alpha` (1.0).
- **`emo_vector`**: a blend, eight weights in the order above.
- **`emo_reference`**: another stored clip's delivery, at `emo_alpha`.
- **`auto`**: QwenEmotion reads the emotion from the text itself, applied at
  `INDEXTTS_AUTO_EMO_ALPHA` (0.6, upstream's example) unless the request sets `emo_alpha`.
  In a long render **each piece is read separately**, so the emotion follows the content.

QwenEmotion (~1.2 GB of VRAM) always runs on its own thread, never inside synthesis. Synthesis
is handed the finished vector, which is exactly what `use_emo_text` does internally, so it can
read upcoming pieces while the current one renders. **It costs ~2.4 s per reading**: a fresh
short phrase takes ~7 s with `auto`, against ~4.5 s with a named emotion. Pre-render fixed
phrases (they are then cache hits), or name the emotion.

## Controls from plain text

Home Assistant reaches this API through Wyoming, and a Wyoming request carries **only the text
and a voice name**. So every control can also ride in the text, which passes through
`tts.speak` and the bridge untouched:

```
[tts: emotion=calm speed=1.1]
Good morning. The bins go out tonight.

[tts: emotion=happy]
And tomorrow is Saturday, so no alarm!
```

| Key | Value | Where |
|---|---|---|
| `emotion` | an emotion name, `auto` or `none` | start, or start of a paragraph |
| `alpha` | 0–1, the emotion's strength | start, or start of a paragraph |
| `like` | a stored voice whose delivery to borrow (= `emo_reference`) | start, or start of a paragraph |
| `speed` | 0.25–4.0 | start only |
| `lang` | `EN ZH ZHEN JA ES AR` | start only |

- A directive at the **very start** applies to the whole request. One at the **start of a later
  paragraph** changes that paragraph only.
- **Square brackets, because HA renders `{{ }}` as Jinja** before the text leaves it.
- **Strict:** an unknown key or bad value is a **422 naming it**, never read aloud. Ordinary
  bracketed text (`[Applause]`) isn't a directive and is left alone.
- An explicit request field beats the directive.

## Pronunciation (2.5)

Inline, as IndexTTS-2.5 markup: `<Siobhan|SH IH0 . V AO1 N>`. Or once, for good, in the lexicon:
`INDEXTTS_LEXICON` (default `<voice dir>/lexicon.txt`), one `word | ARPAbet` a line:

```
Siobhan | SH IH0 . V AO1 N
Niamh   | N IY1 V
```

- It's applied to every request as `<word|PHONEMES>` markup: whole words, case-insensitive,
  never inside markup that's already there, longest entries first.
- `GET`/`PUT /v1/lexicon` and `DELETE /v1/lexicon/{word}` manage it.
- Bad lines are rejected with their line number. A broken file is skipped (and reported in
  `/health`) rather than taking TTS down.
- Changing an entry changes the cache key of every text that contains the word.

On IndexTTS-2 the lexicon isn't applied, and inline markup is reduced to the plain word rather
than being read aloud.

## Phrase cache and pre-rendering

Synthesis is ~1.6–2× real time, so a live announcement takes seconds. Household announcements
are mostly a fixed set of sentences, so render them once:

```sh
curl -X POST http://localhost:8021/v1/prerender -H 'Content-Type: application/json' -d '{
  "voice": "narrator",
  "phrases": ["The back door is open.", "The washing machine has finished.",
              "There is someone at the front gate."]
}'
```

Afterwards those phrases return in milliseconds with `X-Cache: hit`.

- `GET /v1/cache` shows what's stored.
- `DELETE /v1/cache?voice=narrator` clears one voice's entries, and `DELETE /v1/cache?min_chars=401`
  only the long ones.
- Pre-rendering runs at background priority, so live requests go first.

The cache key covers the voice, the exact text, every emotion parameter, the effect and a
fingerprint of the reference file. So re-uploading a voice invalidates its phrases rather than
serving them in the old voice.

**Long text isn't cached unless a request asks for it.** Text over `INDEXTTS_CACHE_MAX_CHARS`
(400) is usually one-off and personal (a morning briefing, a bedtime report) and is never
replayed. The Wyoming bridge can't send `use_cache`, so without this limit every briefing would
be kept for good. A long request is cached only with an explicit `"use_cache": true`.
`GET /v1/cache` (which has no auth) lists long entries without their text.

## Clips

For long announcements known in advance, render in the background and play the finished file
when it's due. The design and the reasons are in [clip-slots.md](clip-slots.md).

```sh
curl -X POST http://localhost:8021/v1/clips -H 'Content-Type: application/json' -d '{
  "input": "Good morning…\n\nThe weather today…", "voice": "narrator",
  "label": "morning", "ttl_s": 3600}'
# 202 {"id": "Zq3V…", "status": "queued", "url": "/v1/clips/Zq3V….wav", "pieces": 9,
#      "estimate": {"audio_s": 148.0, "render_s": 205.0, "ready_by": "…"}}
curl http://localhost:8021/v1/clips/Zq3V…          # status, pieces_done, eta_s, audio_s
curl -O http://localhost:8021/v1/clips/Zq3V….wav   # 425 + Retry-After until ready, then the WAV
curl -X DELETE http://localhost:8021/v1/clips/Zq3V…  # delete, or cancel after the current piece
```

- **The body** is `/v1/audio/speech`'s, directives included, plus:
  - `label` (`[a-z0-9_-]`, ≤ 32);
  - `ttl_s` (60–604800; default 86400 after it's ready);
  - `replaces` (an older clip, deleted only once this one is ready);
  - `priority` (`background`, the default, or `normal`).

  `use_cache`, `stream` and `response_format` are refused (422).
- **The text never reaches disk or the log.** It's held in memory until the render is done;
  the metadata file has the job's cache key, not the text. There's no list endpoint, and the
  128-bit ID is the only way to the audio.
- **Same pipeline as everything else,** so a clip sounds exactly like the buffered render of the
  same text (there's a test for that).
- **Live requests go first.** One clip renders at a time. Between pieces, a background clip
  stands aside for any live request waiting for the engine.
- **Repeats and limits:** a repeat submit of the same text and settings returns the existing
  clip (200), so a retry is free. More than `INDEXTTS_CLIPS_MAX_QUEUED` (4) queued or rendering
  is a 429.
- **Restarts:** ready clips survive. Queued and rendering ones can't (their text was only in
  memory), so they read `failed` / "service restarted" for an hour.
- **Estimates** (`estimate` here, `render_model` in `/health`) are fitted to recent calls and
  each voice's characters per second.

## Endpoints

| | |
|---|---|
| `GET /` | the browser console (`/ui` redirects here) |
| `GET /health` | **503 until the model is genuinely usable**, then 200 |
| `GET /v1/models` | OpenAI model list |
| `POST /v1/audio/speech` | synthesis |
| `GET /v1/audio/speech?...` | the same from a URL, for media players |
| `POST /v1/prerender` | warm the cache for a phrase set |
| `GET POST /v1/voices` | list / create |
| `POST /v1/voices/analyze` | vet a clip without storing it |
| `GET DELETE /v1/voices/{name}` | metadata / remove |
| `PATCH /v1/voices/{name}` | set `default_emotion` (incl. `like:<voice>`), `default_emo_alpha` and/or `fx` in place |
| `GET /v1/voices/{name}/sample` | download the stored reference |
| `GET PUT /v1/lexicon`, `DELETE /v1/lexicon/{word}` | pronunciation lexicon |
| `GET DELETE /v1/cache` | inspect / clear |
| `POST /v1/clips`, `GET DELETE /v1/clips/{id}`, `GET HEAD /v1/clips/{id}.wav` | one-off background renders played later from a short URL |
