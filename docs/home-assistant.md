# Home Assistant: setup, and what we learned using it

This server was built for one Home Assistant household. It has been in daily use there since
November 2026, across a rotation of about 35 voices, for:

- morning and bedtime reports;
- doorbell greetings;
- one-off lines from characters.

This page covers how HA reaches the server and what went wrong along the way. Facts are dated, and
the timings are from IndexTTS-2 on an RTX 2000 Ada with HA 2026.11.

## The Wyoming bridge

HA talks to TTS engines over the Wyoming protocol.
[`wyoming_openai`](https://github.com/roryeckel/wyoming_openai) turns that into calls to the
OpenAI speech API, which is what this server speaks. Run one instance just for IndexTTS:

```yaml
# docker-compose.yml, on any host that can reach the GPU host
services:
  wyoming-indextts:
    image: ghcr.io/roryeckel/wyoming_openai:latest
    container_name: wyoming-indextts
    restart: unless-stopped
    ports:
      - "10300:10300"
    environment:
      WYOMING_URI: tcp://0.0.0.0:10300
      WYOMING_LANGUAGES: en
      TTS_OPENAI_URL: http://tts-host:8021/v1
      TTS_BACKEND: OPENAI
      TTS_MODELS: indextts-2
      TTS_VOICES: narrator butler announcer      # every voice HA may ask for
```

Then in HA go to **Settings → Devices & services → Add integration → Wyoming Protocol**, and give
it the bridge's host and port. A new TTS entity appears, offering the voices in `TTS_VOICES`.

If you already run `wyoming_openai` for a fast engine like Kokoro, keep it and give this instance
another host port (`"10301:10300"`). Kokoro answers in ~0.1 s, and it is still the right engine for
anything urgent.

- **List every voice in `TTS_VOICES`.** `wyoming_openai` rejects a voice that isn't listed with
  a Wyoming error ("Text-to-speech synthesis failed"), so HA gets no audio. HA's voice list comes
  from the bridge's settings, not live from this server. After adding a voice:
  1. edit `TTS_VOICES`;
  2. recreate the container (`docker compose up -d`);
  3. reload the Wyoming integration in HA.
- **Leave `indextts-2` out of `TTS_STREAMING_MODELS`.** In that mode `wyoming_openai` splits the
  text into sentences and sends each one as a separate request (confirmed in its source,
  December 2026). Per-paragraph directives, paragraph pauses and the long-form joins would
  then not apply, and every sentence would pay the ~2.6 s cost of a call. Without it, the
  whole text goes in one request, which is what this server is built for.
- **The bridge path is not streamed.** `wyoming_openai` 0.9.0 advertised
  `supports_synthesize_streaming: false`, so HA collected the whole WAV before playing (checked
  2026-11-20). For long text that should start early, play a URL (below) or use a clip.
- **HA never sends `use_cache`.** So through the bridge, short lines are cached here and long
  ones (over `INDEXTTS_CACHE_MAX_CHARS`, 400) aren't. That keeps one-off reports out of the
  phrase cache.

## Three ways in

| Route | Good for | Streams? |
|---|---|---|
| **The Wyoming bridge**: `tts.speak`, ChimeTTS, your own announce scripts | short lines and anything HA's TTS tools expect | no |
| **`media_player.play_media`** with a `GET /v1/audio/speech?…` URL | long text that should start early; every option | yes. A 47 s briefing started at 41 s of a 66 s render, with no stall |
| **Clips**: `POST /v1/clips` from a `rest_command`, then play `/v1/clips/<id>.wav` | long reports known in advance | n/a: ready before it plays |

Everything the server can do is reachable from HA:

| From HA | How |
|---|---|
| emotion, per-paragraph emotion, speed, `like`, lang | a `[tts: ...]` directive in the message |
| pronunciation | inline `<word\|PHONEMES>`, or the lexicon |
| a voice that is always calm, or always sounds like one line | set its default once ([voices.md](voices.md#a-voices-default-mood)) |
| streaming | `play_media` with a `GET /v1/audio/speech?...` URL |
| long reports with no wait | clips, from a `rest_command` |

### Controls in the text

A Wyoming request carries only the text and a voice, so every other control rides in the text
([api.md](api.md#controls-from-plain-text) lists them all):

```yaml
action: tts.speak
target:
  entity_id: tts.indextts            # the bridge's TTS entity
data:
  media_player_entity_id: media_player.kitchen
  options:
    voice: narrator
  message: |-
    [tts: emotion=calm]
    Good morning. The bins go out tonight.

    [tts: emotion=happy]
    And tomorrow is Saturday, so no alarm!
```

The directives use square brackets because HA renders `{{ }}` as Jinja.

**Check that nothing rewrites the text on its way out.** One announce script "cleaned" every
message before speaking it (found 2026-11-20):

- it turned line breaks into ". ";
- it replaced anything but letters, digits, spaces and `. , ? ! ' " -` with a space.

So the directive was **read aloud** ("tts emotion calm"), the paragraphs were lost (and with them
the clean joins and per-paragraph emotion), and inline pronunciations were spelled out. The same
script's AI rewrite step cut long text down to one or two sentences. Long text needs a verbatim
path.

### Playing a URL

```yaml
action: media_player.play_media
target:
  entity_id: media_player.office
data:
  media_content_type: music
  media_content_id: >-
    http://tts-host:8021/v1/audio/speech?voice=narrator&emotion=calm&input={{ message | urlencode }}
```

The player streams straight from the server, so long text starts as soon as the lead buffer allows.
The text is in the URL, though, so it lands in HA's state history and in this server's access
log. For long, personal text, use a clip.

## Clips: reports rendered ahead of time

How clips work is in [clip-slots.md](clip-slots.md). From HA you need three REST commands:

```yaml
rest_command:
  tts_clip_submit:
    url: http://tts-host:8021/v1/clips
    method: POST
    content_type: application/json
    payload: >-
      {{ {"input": text, "voice": voice, "label": label, "ttl_s": 7200} | tojson }}
  tts_clip_status:
    url: "http://tts-host:8021/v1/clips/{{ id }}"
    method: GET
  tts_clip_delete:
    url: "http://tts-host:8021/v1/clips/{{ id }}"
    method: DELETE
```

```yaml
# compose the report, then:
- action: rest_command.tts_clip_submit
  data: {text: "{{ report }}", voice: narrator, label: morning}
  response_variable: clip          # clip.content.id, clip.content.estimate.render_s
# ...later, once tts_clip_status says "ready":
- action: media_player.play_media
  target: {entity_id: media_player.bedroom}
  data:
    media_content_type: music
    media_content_id: "http://tts-host:8021/v1/clips/{{ clip_id }}.wav"
```

What we learned:

- **Plan lead times from `GET /health` → `render_model`.** It holds the fitted per-call and
  per-second costs, and each voice's characters per second. A 6-paragraph clip was estimated at
  118 s and took 107 s.
- **Don't delete a clip the moment `play_media` returns.** It returns before a Cast device has
  fetched the file. Deleting 25 ms later left the speaker a 404, and only the short line before
  the clip was heard (2026-11-21). Wait out the clip's `audio_s`, or let its TTL remove it.
- **Don't mark a clip played until the speaker actually played it.** Otherwise there's nothing to
  fall back to when the speaker was off.
- **After a server restart,** a queued or rendering clip reads `failed` ("service restarted").
  Treat that as "resubmit, or speak it live".
- **If you re-render when the content changes,** keep noisy values out of the fingerprint. One
  morning the feels-like temperature flipped back and forth and used up every allowed re-render by
  07:35. The clip that finally played was then too old, and the report was made live.
- **A test render leaves state behind.** If your automation records "rendered today", reset it
  after an evening test.
- **Check that the composed text isn't an error message.** When a language model composes the
  report, check the response type, not just that some text came back. An "Error communicating
  with the API" message was once read out in a character voice.

## ChimeTTS

[Chime TTS](https://github.com/nimroddolev/chime_tts) adds a chime before a line and handles
speaker volume. It works with these voices, with care:

- **Raise its timeouts.** Set `queue_timeout` to **600** (Chime's own maximum, `MAX_TIMEOUT` in
  its `const.py`) and `tts_timeout` to **420**. The defaults (60/30) time out on a long render.
- **Chime has one global queue** across all speakers. Keep urgent announcements (doorbell,
  alarm) on a fast engine through `tts.speak`. Through Chime they can wait behind a minute-long
  character render.
- **Never use `say_url`.** It writes public `/config/www/chime_tts/*.mp3` files that
  `clear_cache` doesn't delete. Plain `say` keeps its temporary file under `/media`, which needs a
  login.
- **Wrap Chime in your own script.** Called directly, Chime can't restore the volume of a speaker
  that was asleep (state `off`, so there is no `volume_level` to restore).
- **Its fallback to another engine is untested here.** Chime may pass an IndexTTS voice name to an
  engine that doesn't have it.

## HA's own TTS cache

- **The key is sha1(message) + language + options + engine, with no model version.** After a
  model change, HA keeps replaying old renders until the wording changes. That happened after the
  IndexTTS-2.5 rollback.
- The files in `/config/tts` survive HA restarts.
- **`tts.clear_cache` deletes everything,** including lines you pre-warmed on purpose. A
  doorbell greeting that has to be instant then waits ~40 s on the next ring. To re-render one
  line, change its wording or send `cache: false`.
- **Pre-warming a line:** the speaker isn't part of the key. Playing the exact line once on any
  speaker caches it for all of them.
- **This server's cache is separate.** The model version, voice fingerprint, fx and emotion are
  all in its key, so a model or voice change never replays old audio.

## Timing, as heard from HA

| What | Measured |
|---|---|
| Short line (4–6 s of speech) via `tts.speak`, call to first sound | 9.6–13 s. A Cast speaker starts ~1 s after the audio is ready |
| The same via ChimeTTS | a few seconds more |
| A cached phrase | instant (2–4 ms at the API) |
| Rule of thumb for a fresh render | ~2.6 s a call + ~1.2–1.4 s per second of speech |
| Live ~400-word morning report | 3–4½ min before anything plays (128–150 s of speech) |
| Pre-rendered clip | instant. A 75 s clip took 2 min 9 s to render; a live tail in the same voice followed with no gap |
| A live line while a clip renders | waits for the piece already rendering (16.9 s measured), then its own ~9 s |

IndexTTS speaks at ~3.9 words/s on average, but **voices differ: one ran at 2.2–2.6 words/s**.
That matters wherever a player limits length. One doorbell's speaker cut every clip at 23.04 s
(368,640 samples at 16 kHz). In the slow voice, 42 words took 15.9 s, and 49 words with "…"
pauses took 22.0 s.

## Volume

- **Cloned voices sound louder than Kokoro at the same speaker volume** (2026-11-18). Lines at
  0.8 were too loud and 0.56 was "much better", so start character lines around **0.55**.
- **Voices differ from each other** by up to ~6 LU, roughly as loud as their references. The
  server evens that out with one gain per voice ([voice-levels.md](voice-levels.md)). The average
  stays about the same, so speaker volumes set in HA don't need changing.

## Adding a voice, end to end

1. Measure the clip (`POST /v1/voices/analyze`), upload it, and `PATCH` its `fx` or
   `default_emotion` if it needs one.
2. Add it to the bridge's `TTS_VOICES`, recreate the container and reload the integration. Check
   that HA lists it.
3. Add it wherever your automations choose voices.
4. Pre-render the fixed phrases it will say (`POST /v1/prerender`).
   - Pre-rendering runs at background priority, so live requests go first.
   - A server restart cuts it off. Run it again and it skips what's already cached.
   - **If a script waits for it, wait on its PID, not `pgrep -f`.** Inside `bash -c`,
     `pgrep -f` matches its own command line and never ends. That once silently skipped nine
     voices' pre-renders for 36 h.
5. Re-run the level calibration ([voice-levels.md](voice-levels.md#calibration)). Until then the
   voice plays at 0 dB.
6. Listen once on a real speaker at ~0.55.

## Privacy

- **The API has no authentication.** Keep it on your LAN, as the household does.
- Long text (over 400 characters) is never cached unless a request asks for it. A clip's text
  never reaches disk or the log.
- `GET /v1/cache` lists short cached phrases in full. A `GET /v1/audio/speech` URL puts its text
  in HA's history and the access log.
- In HA, clip IDs kept in helpers go into the recorder, and composed text shows up in script
  traces. Both stay inside HA.
- The voices are clones. See [the consent note](../README.md#voices-consent-and-licence).

Restarts, logs and troubleshooting are in [configuration.md](configuration.md#running-it).
