# Voice levels: one gain per voice

**Status: implemented 2026-12-05.** On by default (`INDEXTTS_LEVELS=1`); a voice has no gain
until calibration has measured it.

## Why

A listener, after a morning report: different voices come out at different volumes. They do. A
clone comes out about as loud as its reference recording, and the reference normalisation
(`audio.normalise`: RMS to -20 dBFS, peak ceiling -1 dBFS) doesn't change that. The model
reproduces how the speaker projects, not the level of the file.

Measured on a library of 34 voices, using the phrase cache. Every voice had the same 81 short
phrases cached (clock times and fillers, pre-rendered for a briefing), so the comparison is like
for like:

- **Between voices:** with ffmpeg's EBU R128 meter on 14 of those phrases in all 34 voices, the
  voice medians ranged from -17.0 to -22.8 LUFS. That is a **5.7 LU spread**, roughly 1.5× as
  loud, around a median of -19.9.
- **Within a voice** the level varies a lot too: one voice's 14 phrases spanned 8.5 LU. Much of
  that is just how the person speaks.
- A few clips had true peaks over 0 dBFS (+0.7 and +0.9 dBTP).

Calibrating over all 2,859 cached clips, the gains came out between -2.99 dB and +3.23 dB. Most
voices' own clips spanned 3-6 LU. Four spanned 10-13 LU, because older test lines were cached
alongside the shared phrases; the median ignores those outliers.

| median loudness | voices | gain |
|---|---:|---|
| louder than -19 LUFS | 10 | -1.1 to -3.0 dB |
| -19 to -21 LUFS | 18 | -1.0 to +1.0 dB |
| quieter than -21 LUFS | 6 | +1.2 to +3.2 dB |

## The requirement: keep each voice's own variation

A natural voice varies in level from line to line, and that variance is part of how it sounds. So
the obvious fix was ruled out: per-clip loudness normalisation, which brings every clip to the
target. It would flatten a shout and a mutter to the same level, and every short line would come
out the same.

So **each voice gets one fixed gain**: the distance from its median to the target. Every clip in
that voice moves by exactly that much. A voice's loud lines stay loud and its quiet lines stay
quiet, within a clip and from one clip to the next. Only how the voices compare with each other
changes.

## Design

### Target and peak guard

- **Target: -20 LUFS** (`INDEXTTS_LEVEL_TARGET_LUFS`). The voices' median was -19.9, so the average
  loudness stays about the same: loud voices come down and quiet ones go up, by about as much
  either way. Speaker volumes already set in Home Assistant need no change.
- **Peak guard: -1 dBFS** (`INDEXTTS_LEVEL_CEILING_DBFS`), on sample peaks, for **boosts only**:
  - A boost that would push a clip's peak past the ceiling is reduced for that clip, just enough.
    It is never turned into a cut.
  - A clip already over the ceiling gets no boost and no cut. Cutting a hot clip would change its
    level against the voice's other clips.
  - A cut is applied in full, since it only lowers peaks. The loud voices' overs come down with
    their gain.
  - Simulated on 476 sample clips, the guard held back 22 clips, all in boosted voices.
- **Clamp ±6 dB** in the calibration (`--max-gain`), as a sanity limit. The largest real gain was
  +3.23.

### Where the gain goes on

The phrase cache keeps the **raw** renders, and the gain is applied as audio leaves the server. So
the calibration always measures the model's own output and can be re-run at any time without ever
compounding a gain.

| Path | What happens |
|---|---|
| `POST/GET /v1/audio/speech`, cache hit | a levelled temp copy of the cached file is sent, then deleted |
| buffered render, cached | the raw file goes into the cache; the response is levelled in place |
| buffered render, `use_cache: false` | levelled in place |
| streamed render (`_stream`) | each joined piece is levelled as it is sent; the cache gets the raw pieces |
| clips (`/v1/clips`) | levelled in place before the clip is marked ready (clips are never cached) |
| `/v1/prerender` | caches raw only; the gain goes on when the phrase is later served |

A voice with a gain of 0, or no entry, takes exactly the old code path and its bytes are unchanged.

In a stream the peak guard works per piece, since later pieces aren't rendered yet. A boosted piece
that would clip gets a little less boost than its neighbours. The buffered paths guard the whole
clip at once.

The per-piece level matching in long renders (`longform.match_levels`, pieces brought within
±4 dB of their median) is unchanged and runs before the gain.

### The table

`levels.json` lives in the voice directory (`INDEXTTS_LEVELS_FILE`, default
`~/indextts-voices/levels.json`):

```json
{
 "target_lufs": -20.0,
 "measured": "2026-12-05T07:54:06",
 "method": "median BS.1770 integrated loudness of each voice's cached clips; one gain per voice (indextts_api.calibrate)",
 "voices": {
  "narrator": {"gain_db": 3.23, "median_lufs": -23.23, "clips": 82, "spread_lu": 8.2},
  "butler": {"gain_db": -2.99, "median_lufs": -16.99, "clips": 111, "spread_lu": 12.1}
 }
}
```

The server only reads `gain_db`. It re-reads the file whenever its mtime changes, so a new
calibration takes effect on the next request without a restart. A missing, empty or unreadable file
means 0 dB for every voice, with a warning in the log, so a bad file never stops speech.

### The meter

`levels.integrated_lufs` is ITU-R BS.1770-4 integrated loudness, as in libebur128 (which ffmpeg's
`ebur128` filter uses):

- the K-weighting pre-filter: a high shelf at 1681.97 Hz (+4.0 dB), then a high pass at 38.1 Hz,
  designed for the clip's own sample rate;
- 400 ms blocks with 75 % overlap;
- an absolute gate at -70 LUFS, then a relative gate 10 LU below the ungated mean.

It uses scipy's `lfilter` when scipy is installed (the index-tts venv has it) and falls back to a
plain Python loop otherwise. No ffmpeg or pyloudnorm is needed.

- **Validated:** on 119 real cached clips it matches ffmpeg's `ebur128` to within ±0.05 LU (median
  +0.012).
- **Tested** against the BS.1770 reference: a 997 Hz sine at -20 dBFS reads -23.01 LUFS.

Only calibration measures anything. Serving multiplies by a stored number.

## Calibration

From the index-tts checkout, with its venv:

```sh
cd ~/index-tts
.venv/bin/python -m indextts_api.calibrate --dry-run   # print the table, write nothing
.venv/bin/python -m indextts_api.calibrate             # write levels.json
```

For each voice it reads the phrase cache's sidecars (`<key>.json`, for the voice name), measures every
cached WAV, and takes the median. A voice with fewer than `--min-clips` (20) cached clips keeps its
previous entry, or gets none and plays at 0 dB. It never prints any text. 2,859 clips take about
5 s.

Options: `--cache`, `--out`, `--target`, `--min-clips`, `--max-gain`, `--dry-run`. The defaults
come from `config.py`. It is in the package, so `deploy/install.sh` installs it along with the server.

## Operating it

- **Adding a voice:** it plays at its natural level until it has 20 cached clips. Pre-render the
  same fixed set of phrases in every voice (`POST /v1/prerender`), then re-run the calibration. The
  same phrases everywhere make the comparison fair.
- **Re-uploading a voice** changes its cache key, so its old phrases stop being hits and are evicted
  over time. Its entry in `levels.json` stays. Re-calibrate once its phrases are re-rendered.
- **Checking:**
  - every speech response carries `X-Level-dB` (for example `-2.99`);
  - `/health` has `levels: {file, voices, target_lufs, measured}`.
- **Undo, quickest first:**
  1. rename or delete `levels.json`: every voice is at 0 dB from the next request;
  2. set `INDEXTTS_LEVELS=0` in the unit and restart.

| Variable | Default | |
|---|---|---|
| `INDEXTTS_LEVELS` | `1` | apply the per-voice gains |
| `INDEXTTS_LEVELS_FILE` | `<voice dir>/levels.json` | the gain table |
| `INDEXTTS_LEVEL_TARGET_LUFS` | `-20` | the calibration's target |
| `INDEXTTS_LEVEL_CEILING_DBFS` | `-1` | the peak guard for boosts |

## Result

Measured on the live server after deploying: 14 phrases × 34 voices, all cache hits.

| | before | after |
|---|---|---|
| voice medians | -23.2 … -17.0 LUFS | -21.0 … -19.6 LUFS |
| spread between voices | 6.1 LU | 1.4 LU |
| range of one voice's own phrases (three voices) | 8.0 / 5.7 / 4.0 LU | 8.0 / 5.7 / 4.0 LU |

The 1.4 LU left over comes from measuring 14 phrases, while the gains came from each voice's full set
of ~82. That's close to the smallest difference anyone notices (~1 dB).

## Not covered

- **Other TTS engines** you run beside this one (Kokoro, Piper) are separate servers and aren't
  levelled here.
- **Speaker volume in Home Assistant** is separate. Callers still set it.

## Files

- `src/indextts_api/levels.py`: the meter, `apply` with the peak guard, `level_file`, and the `Levels`
  table that reloads on change.
- `src/indextts_api/calibrate.py`: the calibration CLI.
- `src/indextts_api/app.py`: `_gain`, `_levelled_copy`, and the hooks in `speech`, `_stream` and
  `_run_clip`; `levels` in `/health`.
- `src/indextts_api/config.py`: the four settings above.
- `tests/test_levels.py`: 18 tests covering the meter, the gain rules, the table, the calibration, and
  every serving path through the stub engine. Their API fixture uses a temporary `levels.json`, never
  the host's.
