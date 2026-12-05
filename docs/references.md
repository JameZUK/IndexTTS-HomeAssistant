# Reference clips: choosing, cutting and shaping them

IndexTTS-2 clones a voice from one short recording, so that recording decides almost everything:
the timbre, the accent, the room, the delivery. This page is what we learned building a library
of about 35 voices. The basics (length, noise, bandwidth) are in the
[voices.md](voices.md#what-makes-a-good-reference-clip); this is the practice.

## Consent first

A clone reproduces a real person's voice, and it is convincing. Use recordings you have the right
to use: your own voice, family and friends who agree, or datasets that license their speakers'
recordings for this. Keep what you make private unless the person agreed otherwise.

- **No reference audio is committed to this repository.** `.gitignore` excludes audio at any
  depth, and the `references/` directory entirely. The one exception is the README demo, whose
  voice comes from EARS (below).
- **Keep a private record of where every reference came from**: the source, the offset, how it
  was edited. You will need it to rebuild a voice, and to answer for it.

Recorded datasets with consent and a licence are a good start. One voice here is built on EARS
(Richter et al., *EARS: An Anechoic Fullband Speech Dataset Benchmarked for Speech Enhancement
and Dereverberation*, Interspeech 2024): anechoic, 48 kHz, many speakers and emotional styles, under **CC BY-NC 4.0**. That means
attribution, and non-commercial use only.

## Check before you build on it

`POST /v1/voices/analyze` measures a clip without storing it. It reports a verdict, plain-English
guidance and the window auto-trim would pick. The console at `/` does the same in two steps:
measure, then commit.

What the verdicts meant in practice:

- **`warn` for a background bed** (quiet passages at −38 to −47 dBFS, typical of TV audio) is worth
  taking seriously. The model reproduces the reference's background almost to the decibel, so the
  clone's pauses carry the same bed. The long-form joiner fills its gaps with that bed rather than
  silence, so joins don't drop out. But the bed is there in every line.
- **`warn` isn't always a no.** One of the best-liked voices here has a `warn` reference. Listen
  before deciding.
- **Expressive references make expressive clones.** The most even reference here had 7.7 semitones
  of pitch spread, and the most expressive 17.1. For a flat announcement voice, pick the even
  one; a theatrical clip makes "the back door is open" sound theatrical.

## Cutting a clip

- **Cut at the source's native sample rate**, and let the server resample. Extracting at 24 kHz
  caps the bandwidth measurement at its 12 kHz Nyquist limit, so a clean 44.1 kHz source looks
  lossy:

  ```sh
  ffmpeg -ss 120 -t 55 -i source.m4a -ac 1 -c:a pcm_s16le cut.wav
  ```

- **Give auto-trim room.** A 30–55 s cut of continuous speech lets it choose the best ~10 s window.
  Upload the whole cut, not your guess at the best ten seconds.
- **A tight reference is faster as well as cleaner.** A trimmed 9 s reference rendered at RTF
  1.57, and the same voice's untrimmed 23 s clip at 2.00. The reference is reprocessed on every
  call.

## Finding one speaker in a long recording

A recording credited to two speakers isn't always an even split. In one 9½-hour recording, the
wanted speaker read about 200 seconds (0.9%). A 16-window spot check found only the other speaker
and suggested the wanted one wasn't there at all. Sampling can't find something that sparse.
Map the whole file:

```sh
ffmpeg -i long.m4a -ac 1 -ar 8000 -c:a pcm_s16le long-8k.wav   # small and fast to scan
```

- **Map pitch over the whole file**, say median F0 per 20 s window, and look for runs in the
  speaker's range. That found three short runs, and the last was the clean one.
- **Filter candidates by median F0** so the other speaker can't outrank the one you want.
- **For a conversation** (an interview, a family recording), get word timings with Whisper, then score each line
  with a speaker-embedding model against a few lines you know are the right speaker. CAMPPlus,
  which IndexTTS-2 itself uses, separates speakers cleanly and runs fine on a CPU.

## Shaping a voice

### Splice short lines into one reference

When the delivery you want comes in short bursts, splice several into one reference and upload
it with `auto_trim=false`. Level-match each line to the strongest one and leave 0.3–0.4 s gaps.
One voice here is ~17 s of eight short lines from one character. It carried the energy the
character needed, where a cleaner single passage of calm conversation sounded flat.

### Borrow a delivery: `like:`

A voice's timbre and its delivery can come from different clips. Store a second, short clip (3 s
is enough) with exactly the delivery you want, then make it the voice's default:

```sh
curl -X PATCH http://localhost:8021/v1/voices/butler -H 'Content-Type: application/json' \
     -d '{"default_emotion": "like:butler-delivery", "default_emo_alpha": 0.7}'
```

Home Assistant only ever names the voice, so this is how it gets the delivery without a
directive. 0.7 was the strength chosen by ear; an `angry` emotion at 0.6 was a poor substitute.

### Make it not a copy of anyone

A voice that is a character rather than a person can start from a consented recording and be
moved away from it:

1. Splice the takes that carry the mood you want. One voice here is a speaker's "amused" take
   followed by his "proud" one, so the clone's natural delivery is amused and a little pleased
   with itself.
2. Shift the pitch with the formants preserved, so the clone isn't a straight copy:
   `rubberband=pitch=2^(3/12):formant=preserved` in ffmpeg (+3 semitones; +1.5 was drier and
   closer to the original).
3. Add an effect after synthesis, because effects on the reference mostly don't survive cloning:
   `PATCH /v1/voices/<name> {"fx": "shimmer"}`.

## Accents

There is no accent setting. An Irish voice needs an Irish reference, and a Scottish voice a
Scottish one. Watch for model regressions here: **IndexTTS-2.5 turned British references
American** (upstream discussion #794, issues #759 and #801), which is why this server runs
IndexTTS-2. Speed and word error rate can't catch that; only listening, or a speaker-similarity
score, can.
