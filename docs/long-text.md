# Long text: one take, streamed

A two-minute briefing is many model calls. This page is how they're cut, joined and streamed so
it sounds like one person reading it, and starts as early as it safely can.

## Long text sounds like one take

IndexTTS-2 renders long text as independent pieces and glues them with 200 ms of digital
zeros. On a 46 s briefing that went wrong in three ways, all measured:

- **It cut mid-sentence.** Every comma is a candidate cut and pieces are packed to the token
  budget, so both cuts landed inside a sentence (`…booked for ten thirty,` ‖ `and the
  engineer…`). Each piece is a separate utterance, so the first half dropped its pitch as if
  finishing and the second restarted cold: **+3 dB and +6–11 semitones across each cut.**
- **On a voice with a noisy reference, the gap was a dropout.** The model reproduces its
  reference's background almost exactly. One reference sat at −33.4 dBFS between phrases, and its
  renders paused at −33.5, against −80 to −90 for the clean voices. Inside that bed, 200 ms of
  zeros is the room switching off. On the clean voices it's inaudible, and the fault there is
  the cut.
- **Paragraphs were ignored**: a blank line got no more pause than a comma.

`longform.py` does the cutting and joining instead:

1. Text is split into paragraphs, then sentences.
2. Whole sentences are packed up to `max_text_tokens_per_segment`, and a paragraph always ends a
   piece. A sentence is cut internally only if it's over budget on its own, and then at the
   clause nearest its middle.
3. Pieces are level-matched (whole-piece, ±4 dB, so a sentence's natural fall survives).
4. They're joined with a pause sized to the break. The pause is filled with **the voice's own
   room tone, cut from the model's own pauses**, so a clean voice gets near-silence and a noisy
   one gets its own bed, with equal-power crossfades.

Result on the same briefing:

| | Before | After |
|---|---|---|
| Cuts | 2, both mid-sentence | 3, all at paragraph breaks |
| Longest digital silence | 200 ms | 1 ms |
| RTF | 1.57 | 1.52 |

**Still there:** a 1–4 dB and pitch lift after a cut. It now falls where a speaker resets at a
new paragraph, not mid-sentence.

| Setting | |
|---|---|
| `INDEXTTS_LONGFORM=0` | turn it off service-wide (`"longform": false` per request, for A/B) |
| `INDEXTTS_PAUSE_MS=paragraph=350,sentence=120,clause=60` | room tone inserted per break. The heard gap is this **plus** the model's own slow-down at a piece end: 350 ms → ~520–590 ms, inside the model's own pause range (up to ~540 ms) |

- Text short enough to be one piece (no blank line, up to 1.6 characters per budget token)
  takes **exactly the old path, cache key included**, so pre-rendered phrases are untouched.
- Long renders are cached under their own key, so an old-style render is never served as new.
- **Pieces take the engine lock one at a time.** A short announcement waits behind at most one
  piece of a long render, not the whole thing.
- Planning uses a second tokenizer built exactly as IndexTTS builds its own (glossary
  included). If the counts disagreed, IndexTTS would silently re-split a piece at a comma and
  bring the fault back. To check it, compare the journal's `torch.Size([1, N])` lines (one per
  generated segment) with `X-Pieces`.

## Streaming

Long text (more than one piece) streams by default. The server sends a WAV header with both
sizes **open-ended (`0xFFFFFFFF`)**, which `wyoming_openai` reads as unbounded, then PCM as each
piece is joined. What's cached afterwards is **byte-for-byte what was streamed**, with real
sizes in the header.

Rendering runs at about real time, so a stream that starts too early runs dry. The first
version did: a player would have played "Good morning." and then **waited 13.4 s**. So a
stream starts only once a lead buffer predicts the player will never run dry. Each remaining
piece is modelled as `rate × audio + fixed`, fitted to the pieces rendered so far, and must be
ready before playback reaches it.

| 49 s briefing (on 2.5) | first audio | done | stall |
|---|---:|---:|---|
| no lead buffer | 6.0 s | 62.7 s | **13.4 s** |
| lead buffer | **35.3 s** | 52.8 s | none |
| not streamed | 52.8 s | 52.8 s | — |

- **The gain grows with length.** The buffer has to cover the next piece's render, so on a
  2½-minute briefing first audio moves by minutes, not seconds.
- **The first sentence is deliberately not split off to start sooner.** At a few seconds of
  fixed cost per call, a one-sentence opener made first audio *later*.
- `"stream": false` (or `INDEXTTS_STREAM=0`) returns one complete WAV instead.

For text that's known in advance, a [clip](clip-slots.md) beats streaming: it's rendered before
it's needed and plays at once.
