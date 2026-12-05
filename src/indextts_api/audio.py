"""Reference-clip analysis and normalisation.

Cloning is only as good as the reference. Two clips of the same person recorded at
different levels produce noticeably different clones, so every upload is brought to one
standard: mono, fixed sample rate, silence-trimmed, RMS-normalised with a peak ceiling.

Analysis runs first and is returned to the caller, so a poor clip is reported rather than
silently producing a poor voice. Nothing here needs the model or a GPU.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import soundfile as sf

from . import config as C

FRAME = 1024


def _dbfs(x: float) -> float:
    return -math.inf if x <= 0 else 20.0 * math.log10(min(x, 1.0))


def _fmt_db(v: float) -> float | None:
    return None if v == -math.inf else round(v, 1)


def decode(path: str | Path) -> tuple[np.ndarray, int]:
    """Decode any supported file to mono float32.

    Falls back to librosa for formats libsndfile will not read (mp3, m4a). Also immune to
    kokoro's streamed WAV header, which declares nframes = 0x7FFFFFFF: soundfile reads the
    real frame count from the data chunk.
    """
    path = str(path)
    try:
        data, sr = sf.read(path, dtype="float32", always_2d=True)
        audio = data.mean(axis=1)
    except Exception:
        import librosa
        audio, sr = librosa.load(path, sr=None, mono=True)
    return np.ascontiguousarray(audio, dtype=np.float32), int(sr)


def _frame_rms(audio: np.ndarray) -> np.ndarray:
    n = len(audio) // FRAME * FRAME
    if n == 0:
        return np.array([float(np.sqrt(np.mean(audio**2)))]) if len(audio) else np.array([0.0])
    frames = audio[:n].reshape(-1, FRAME)
    return np.sqrt((frames**2).mean(axis=1))


def _bandwidth(audio: np.ndarray, sr: int) -> float:
    """Highest frequency still carrying real energy, averaged over the whole clip.

    A 64 kbps mp3 is band-limited around 11 kHz and clones dull; this is how to notice
    before wondering why the voice sounds muffled.

    Averaged deliberately: an earlier version measured only the first 0.34 s, which landed
    on whatever happened to be at the start -- a breath or a consonant -- and reported
    5 kHz for a full-bandwidth audiobook. One window is not a measurement.
    """
    win = 4096
    if len(audio) < win:
        return 0.0
    hop = max(win, (len(audio) - win) // 40 or win)      # ~40 windows across the clip
    hann = np.hanning(win)
    acc = np.zeros(win // 2 + 1)
    n = 0
    for i in range(0, len(audio) - win + 1, hop):
        frame = audio[i:i + win]
        # Skip near-silent frames: their spectrum is noise and would drag the estimate.
        if np.sqrt(np.mean(frame**2)) < 10 ** (-50 / 20):
            continue
        acc += np.abs(np.fft.rfft(frame * hann)) ** 2
        n += 1
    if n == 0 or acc.max() <= 0:
        return 0.0
    psd = acc / n
    freqs = np.fft.rfftfreq(win, 1.0 / sr)
    above = np.flatnonzero(psd >= psd.max() * 10 ** (-40 / 10))   # -40 dB in power
    return float(freqs[above[-1]]) if len(above) else 0.0


def _f0_autocorr(frame: np.ndarray, sr: int, fmin: float, fmax: float) -> float | None:
    """F0 of one frame by autocorrelation peak. No librosa, so this always works."""
    frame = frame - frame.mean()
    n = len(frame)
    if n < 256 or not np.any(frame):
        return None
    # FFT-based autocorrelation, zero-padded to avoid circular wrap
    spec = np.fft.rfft(frame, 2 * n)
    ac = np.fft.irfft(spec * np.conj(spec))[:n]
    if ac[0] <= 0:
        return None
    ac /= ac[0]
    lo, hi = int(sr / fmax), min(int(sr / fmin), n - 1)
    if hi <= lo:
        return None
    window = ac[lo:hi]
    k = int(np.argmax(window))
    # A weak peak means the frame is unvoiced; reject rather than invent a pitch.
    if window[k] < 0.3:
        return None
    return float(sr / (lo + k))


def _pitch(audio: np.ndarray, sr: int) -> tuple[float | None, float | None]:
    """Median F0 and its 10-90 percentile spread in semitones: evidence about tone."""
    fmin, fmax = 60.0, 400.0
    size = 2048
    step = max(size // 2, 1)
    vals = []
    for i in range(0, max(len(audio) - size, 0), step):
        f = _f0_autocorr(audio[i:i + size], sr, fmin, fmax)
        if f and fmin < f < fmax:
            vals.append(f)
    if len(vals) < 10:
        return None, None
    v = np.array(vals)
    lo, hi = np.percentile(v, [10, 90])
    spread = 12 * math.log2(hi / lo) if lo > 0 else None
    return round(float(np.median(v)), 1), (round(spread, 1) if spread else None)


@dataclass
class Analysis:
    seconds: float
    sample_rate: int
    channels: int
    peak_dbfs: float | None
    rms_dbfs: float | None
    quiet_level_dbfs: float | None
    dynamic_range_db: float | None
    clipped_pct: float
    dc_offset: float
    bandwidth_hz: float
    silence_lead_s: float
    silence_trail_s: float
    pitch_median_hz: float | None
    pitch_spread_semitones: float | None
    verdict: str = "ok"                       # ok | warn | reject
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return asdict(self)


def analyse(audio: np.ndarray, sr: int, channels: int = 1) -> Analysis:
    secs = len(audio) / sr if sr else 0.0
    peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
    rms = float(np.sqrt(np.mean(audio**2))) if len(audio) else 0.0
    rf = _frame_rms(audio)
    # SNR needs genuine silence to measure the floor against. On dense narration with no
    # pauses the quietest frames are still speech, and treating them as noise reported
    # 8 dB for a studio audiobook. So: only measure the floor from frames that are
    # actually quiet in absolute terms, and report None when there are too few.
    speech = float(np.percentile(rf, 75)) if len(rf) else 0.0
    # Deliberately NOT called SNR. Measuring true SNR needs voice-activity detection:
    # without it, the quietest frames of dense narration are still speech, and an earlier
    # version of this accused a studio audiobook of an 8 dB noise floor. These two are
    # simply facts about the waveform -- how loud the quiet passages are, and how far
    # below the loud ones -- which is enough to judge a reference by.
    floor = float(np.percentile(rf, 10)) if len(rf) else 0.0
    dynamic_range = (20 * math.log10(speech / floor)) if (floor > 0 and speech > floor) else None

    thresh = 10 ** (C.TRIM_SILENCE_DB / 20)
    loud = np.flatnonzero(rf >= max(thresh, floor * 2)) if len(rf) else np.array([])
    lead = float(loud[0] * FRAME / sr) if len(loud) else 0.0
    trail = float((len(rf) - 1 - loud[-1]) * FRAME / sr) if len(loud) else 0.0

    pm, ps = _pitch(audio, sr)
    a = Analysis(
        seconds=round(secs, 2), sample_rate=sr, channels=channels,
        peak_dbfs=_fmt_db(_dbfs(peak)), rms_dbfs=_fmt_db(_dbfs(rms)),
        quiet_level_dbfs=_fmt_db(_dbfs(floor)),
        dynamic_range_db=(round(dynamic_range, 1) if dynamic_range else None),
        clipped_pct=round(float(np.mean(np.abs(audio) >= 0.999) * 100), 3) if len(audio) else 0.0,
        dc_offset=round(float(np.mean(audio)), 5) if len(audio) else 0.0,
        bandwidth_hz=round(_bandwidth(audio, sr)),
        silence_lead_s=round(lead, 2), silence_trail_s=round(trail, 2),
        pitch_median_hz=pm, pitch_spread_semitones=ps,
    )

    # --- verdict ----------------------------------------------------------------------
    if not (C.REF_MIN_S <= secs <= C.REF_MAX_S):
        a.verdict = "reject"
        a.notes.append(f"{secs:.1f}s is outside the permitted {C.REF_MIN_S:.0f}-"
                       f"{C.REF_MAX_S:.0f}s. Use start/duration to trim.")
    elif not (C.REF_PREFERRED_S[0] <= secs <= C.REF_PREFERRED_S[1]):
        a.verdict = "warn"
        a.notes.append(f"{secs:.1f}s is outside the {C.REF_PREFERRED_S[0]:.0f}-"
                       f"{C.REF_PREFERRED_S[1]:.0f}s that clones best. Short clips give the "
                       f"model too little; long ones are slower and bleed their delivery "
                       f"into every line.")
    # The quiet-level figure is only a *noise floor* if pauses exist to measure it in.
    # Without enough dynamic range there are no pauses, the quiet frames are still speech,
    # and reading them as background is how an earlier version accused a studio audiobook
    # of an 8 dB noise floor. So the warning is gated on there being pauses at all.
    has_pauses = a.dynamic_range_db is not None and a.dynamic_range_db >= C.PAUSE_RANGE_DB
    if has_pauses and a.quiet_level_dbfs is not None \
            and a.quiet_level_dbfs > C.MAX_QUIET_LEVEL_DBFS:
        a.verdict = "reject" if a.verdict == "reject" else "warn"
        a.notes.append(f"Between phrases the level only falls to {a.quiet_level_dbfs:.0f} "
                       f"dBFS, so there is audible background rather than silence. "
                       f"Whatever sits behind the voice -- room, music, hiss -- is cloned "
                       f"with it.")
    elif not has_pauses:
        a.notes.append(f"Unbroken speech: only {a.dynamic_range_db:.0f} dB between its "
                       f"quietest and loudest passages, so there are no pauses to measure "
                       f"a noise floor in. Normal for narration -- judge the background "
                       f"by ear instead.")
    if a.bandwidth_hz and a.bandwidth_hz < C.MIN_BANDWIDTH_HZ:
        a.verdict = "reject" if a.verdict == "reject" else "warn"
        a.notes.append(f"Energy stops at {a.bandwidth_hz/1000:.1f} kHz, so this is a lossy "
                       f"or telephone-grade source. The clone will sound dull. Prefer an "
                       f"uncompressed or high-bitrate original.")
    if a.clipped_pct > C.MAX_CLIPPED_PCT:
        a.verdict = "reject" if a.verdict == "reject" else "warn"
        a.notes.append(f"{a.clipped_pct:.2f}% of samples are clipped. Distortion is "
                       f"reproduced in the clone.")
    if a.peak_dbfs is not None and a.peak_dbfs < -30:
        a.verdict = "reject" if a.verdict == "reject" else "warn"
        a.notes.append(f"Peak is only {a.peak_dbfs:.0f} dBFS. Normalisation will lift the "
                       f"noise floor with the voice.")
    if abs(a.dc_offset) > 0.01:
        a.notes.append(f"DC offset {a.dc_offset:+.3f} will be removed on normalisation.")
    if a.pitch_spread_semitones is not None and a.pitch_spread_semitones > 14:
        a.notes.append(f"Pitch spans {a.pitch_spread_semitones:.0f} semitones — a very "
                       f"animated delivery. Good for expressive lines, poor for a neutral "
                       f"announcement voice; prefer a level-toned passage for the latter.")
    if a.verdict == "ok" and not a.notes:
        a.notes.append("Good reference: right length, clean, full bandwidth.")
    return a


def normalise(audio: np.ndarray, sr: int) -> tuple[np.ndarray, int, dict]:
    """Bring a clip to the house standard so every voice clones at the same level."""
    steps: dict[str, object] = {}

    if abs(float(np.mean(audio))) > 1e-4:          # remove DC before anything else
        audio = audio - float(np.mean(audio))
        steps["dc_removed"] = True

    rf = _frame_rms(audio)
    thresh = 10 ** (C.TRIM_SILENCE_DB / 20)
    loud = np.flatnonzero(rf >= thresh)
    if len(loud):
        keep = int(C.KEEP_EDGE_SILENCE_S * sr)
        a0 = max(0, loud[0] * FRAME - keep)
        a1 = min(len(audio), (loud[-1] + 1) * FRAME + keep)
        if a0 > 0 or a1 < len(audio):
            steps["trimmed_s"] = round((len(audio) - (a1 - a0)) / sr, 2)
            audio = audio[a0:a1]

    if sr != C.TARGET_SR:
        try:
            import librosa
            audio = librosa.resample(audio, orig_sr=sr, target_sr=C.TARGET_SR)
        except Exception:                           # linear fallback, no librosa needed
            n = int(round(len(audio) * C.TARGET_SR / sr))
            audio = np.interp(np.linspace(0, len(audio) - 1, n),
                              np.arange(len(audio)), audio).astype(np.float32)
        steps["resampled_from"] = sr
        sr = C.TARGET_SR

    rms = float(np.sqrt(np.mean(audio**2))) if len(audio) else 0.0
    if rms > 0:
        gain = 10 ** (C.TARGET_RMS_DBFS / 20) / rms
        peak = float(np.max(np.abs(audio))) * gain
        ceiling = 10 ** (C.TARGET_PEAK_CEILING_DBFS / 20)
        if peak > ceiling:                          # keep headroom rather than clip
            gain *= ceiling / peak
            steps["peak_limited"] = True
        audio = (audio * gain).astype(np.float32)
        steps["gain_db"] = round(20 * math.log10(gain), 2)

    steps["target_rms_dbfs"] = C.TARGET_RMS_DBFS
    steps["sample_rate"] = sr
    return np.clip(audio, -1.0, 1.0), sr, steps


def write_wav(path: str | Path, audio: np.ndarray, sr: int) -> None:
    """Write atomically, so a crash mid-write cannot leave a half-written reference."""
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".part")
    # format must be explicit: soundfile infers it from the extension, and ".part" is
    # not one it knows.
    sf.write(tmp, audio, sr, subtype="PCM_16", format="WAV")
    tmp.replace(path)


# --------------------------------------------------------------------- automatic trimming

def _speech_mask(audio: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-frame RMS and a boolean speech mask, relative to the clip's own noise floor."""
    rf = _frame_rms(audio)
    if not len(rf):
        return rf, rf.astype(bool)
    floor = float(np.percentile(rf, 10))
    thresh = max(floor * 3.0, 10 ** (C.TRIM_SILENCE_DB / 20))
    return rf, rf >= thresh


def auto_window(audio: np.ndarray, sr: int,
                target_s: float | None = None) -> tuple[int, int, dict]:
    """Pick the best contiguous window of a long clip to clone from.

    Scores every candidate position on how much of it is actually speech and how level
    the delivery is, then nudges the edges to the nearest pause so it does not cut
    mid-syllable. Returns sample offsets plus the reasoning, which is stored on the voice
    so a surprising choice can be understood later.

    A steady window matters as much as a clean one: pitch and energy variance in the
    reference carry into every synthesised line.
    """
    target_s = target_s or (C.REF_PREFERRED_S[0] + C.REF_PREFERRED_S[1]) / 2
    total_s = len(audio) / sr
    if total_s <= target_s * 1.1:
        return 0, len(audio), {"method": "whole-clip",
                               "reason": f"clip is {total_s:.1f}s, already near the "
                                         f"{target_s:.0f}s target"}

    rf, speech = _speech_mask(audio, sr)
    fps = sr / FRAME                                  # frames per second
    win = max(1, int(round(target_s * fps)))
    hop = max(1, int(round(0.25 * fps)))
    if win >= len(rf):
        return 0, len(audio), {"method": "whole-clip", "reason": "shorter than the window"}

    # dB per frame, for a variance measure that matches how loudness is perceived
    with np.errstate(divide="ignore"):
        db = 20 * np.log10(np.maximum(rf, 1e-10))

    best = None
    for s in range(0, len(rf) - win + 1, hop):
        e = s + win
        seg_speech = speech[s:e]
        coverage = float(seg_speech.mean())
        if coverage < 0.25:                           # mostly silence, skip
            continue
        voiced_db = db[s:e][seg_speech]
        if not len(voiced_db):
            continue
        spread = float(np.std(voiced_db))
        # Prefer: lots of speech, even delivery, boundaries that land in a pause.
        score = (coverage * 2.0
                 - min(spread, 20.0) / 20.0
                 + (0.15 if not speech[s] else 0.0)
                 + (0.15 if not speech[min(e, len(speech) - 1)] else 0.0))
        if best is None or score > best[0]:
            best = (score, s, e, coverage, spread)

    if best is None:                                  # no window had enough speech
        return 0, min(len(audio), int(target_s * sr)), {
            "method": "fallback-head",
            "reason": "no window reached 25% speech; took the opening segment"}

    _, s, e, coverage, spread = best

    # Nudge each edge to the nearest pause within 0.4 s, to avoid clipping a syllable.
    slack = int(round(0.4 * fps))
    for lo in range(s, max(0, s - slack) - 1, -1):
        if not speech[lo]:
            s = lo
            break
    for hi in range(e, min(len(speech), e + slack)):
        if not speech[hi]:
            e = hi
            break

    return s * FRAME, min(len(audio), e * FRAME), {
        "method": "best-window",
        "target_s": round(target_s, 1),
        "from_s": round(s * FRAME / sr, 2),
        "to_s": round(min(len(audio), e * FRAME) / sr, 2),
        "source_length_s": round(total_s, 2),
        "speech_coverage": round(coverage, 3),
        "level_spread_db": round(spread, 1),
        "reason": f"highest speech coverage ({coverage*100:.0f}%) with the most even "
                  f"level (±{spread:.1f} dB) of all {target_s:.0f}s windows",
    }
