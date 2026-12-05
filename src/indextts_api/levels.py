"""Per-voice output level: one fixed gain per voice, so the voices match each other.

Each cloned voice comes out about as loud as its reference recording. On 2026-12-05 a library
of 34 voices spanned 5.7 LU: the same 14 short phrases in every voice, measured with ffmpeg's
EBU R128 meter, ranged from -17.0 to -22.8 LUFS around a median of -19.9. Listeners hear that
jump between voices, but a natural voice also varies in level from line to line, and that
variation is part of how it sounds. It has to survive.

So this is deliberately NOT per-clip loudness normalisation. A voice gets one gain: the
distance from its typical loudness to the target. Every clip in that voice moves by exactly
that much, so a shout stays louder than a mutter, within a clip and between clips. The one
exception is the peak guard. If a boost would push a clip's peak past the ceiling, that clip
alone gets less boost, so nothing clips. A cut is never guarded, because it only lowers peaks.

The gains live in levels.json beside the voices, written by `python -m indextts_api.calibrate`
from the phrase cache. The cache keeps the raw renders, and the gain is applied as audio leaves the
server. So calibration always measures untouched audio and can be re-run at any time, for
example after adding a voice and pre-rendering a set of phrases in it. A voice with no entry
plays at 0 dB, exactly as before.

The meter is ITU-R BS.1770-4 integrated loudness (K-weighting, 400 ms blocks with 75 %
overlap, absolute gate at -70 LUFS, relative gate at -10 LU), as in libebur128, which ffmpeg's
ebur128 filter uses. Only calibration needs it; serving only multiplies by a stored gain.
"""
from __future__ import annotations

import json
import logging
import math
import os
from pathlib import Path

import numpy as np
import soundfile as sf

log = logging.getLogger("indextts_api.levels")


# ----------------------------------------------------------------------------- the meter

def _k_weighting(sr: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """The two BS.1770 pre-filter biquads (high shelf, then high pass) for any sample rate,
    with libebur128's analogue-prototype constants."""
    f0, g, q = 1681.974450955533, 3.999843853973347, 0.7071752369554196
    k = math.tan(math.pi * f0 / sr)
    vh = 10 ** (g / 20)
    vb = vh ** 0.4996667741545416
    a0 = 1 + k / q + k * k
    shelf = (np.array([(vh + vb * k / q + k * k) / a0, 2 * (k * k - vh) / a0,
                       (vh - vb * k / q + k * k) / a0]),
             np.array([1.0, 2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0]))
    f0, q = 38.13547087602444, 0.5003270373238773
    k = math.tan(math.pi * f0 / sr)
    a0 = 1 + k / q + k * k
    highpass = (np.array([1.0, -2.0, 1.0]),
                np.array([1.0, 2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0]))
    return [shelf, highpass]


def _lfilter(b: np.ndarray, a: np.ndarray, x: np.ndarray) -> np.ndarray:
    """scipy's lfilter where it exists (the index-tts venv has it), else a direct-form-I
    loop, which is slow but only ever used by tests and small inputs."""
    try:
        from scipy.signal import lfilter
        return lfilter(b, a, x)
    except ImportError:
        y = np.zeros(len(x))
        x1 = x2 = y1 = y2 = 0.0
        b0, b1, b2 = (float(v) for v in b)
        _, a1, a2 = (float(v) for v in a)
        for i, xi in enumerate(x.tolist()):
            yi = b0 * xi + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
            x2, x1, y2, y1 = x1, xi, y1, yi
            y[i] = yi
        return y


def integrated_lufs(x: np.ndarray, sr: int) -> float | None:
    """Integrated loudness of mono audio in LUFS, or None when there is nothing above the
    absolute gate (silence) or the clip is shorter than one 400 ms block."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim > 1:
        x = x.mean(axis=1)
    for b, a in _k_weighting(sr):
        x = _lfilter(b, a, x)
    block, hop = int(round(0.4 * sr)), int(round(0.1 * sr))
    if len(x) < block:
        return None
    sq = np.concatenate([[0.0], np.cumsum(x * x)])
    starts = np.arange(0, len(x) - block + 1, hop)
    z = (sq[starts + block] - sq[starts]) / block           # mean square of each block
    with np.errstate(divide="ignore"):
        lk = -0.691 + 10 * np.log10(z)
    z = z[lk > -70.0]                                       # absolute gate
    if not len(z):
        return None
    rel = -0.691 + 10 * math.log10(z.mean()) - 10.0         # relative gate
    with np.errstate(divide="ignore"):
        z = z[-0.691 + 10 * np.log10(z) > rel]
    return float(-0.691 + 10 * math.log10(z.mean())) if len(z) else None


def file_lufs(path: Path | str) -> tuple[float | None, float]:
    """(integrated LUFS, duration s) of a WAV file."""
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return integrated_lufs(x.mean(axis=1), sr), len(x) / sr


# ------------------------------------------------------------------------------ the gain

def apply(x: np.ndarray, gain_db: float, ceiling_dbfs: float = -1.0) -> tuple[np.ndarray, float]:
    """Scale mono float audio by the voice's gain. Returns (audio, gain actually applied).

    A boost is held back just enough to keep the peak at or under the ceiling. A clip that
    is already over the ceiling gets no boost at all (it is never cut for being hot: that
    would change its level against the voice's other clips). A cut is applied in full."""
    if not gain_db or not len(x):
        return x, 0.0
    g = float(gain_db)
    if g > 0:
        peak = float(np.max(np.abs(x)))
        if peak > 0:
            room = ceiling_dbfs - 20 * math.log10(peak)
            g = min(g, max(0.0, room))
    if g == 0.0:
        return x, 0.0
    return (np.asarray(x, dtype=np.float32) * np.float32(10 ** (g / 20))), round(g, 2)


def level_file(path: Path | str, gain_db: float, ceiling_dbfs: float = -1.0) -> float:
    """Apply a voice's gain to a finished WAV in place (PCM16, as every render is written).
    Returns the gain actually applied; 0 leaves the file untouched."""
    if not gain_db:
        return 0.0
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    y, g = apply(x.mean(axis=1), gain_db, ceiling_dbfs)
    if g:
        tmp = Path(str(path) + ".lvl")
        sf.write(str(tmp), y, sr, subtype="PCM_16", format="WAV")
        os.replace(tmp, path)
    return g


class Levels:
    """The per-voice gain table (levels.json), re-read whenever the file changes, so a new
    calibration takes effect without a restart. A missing or unreadable file means 0 dB for
    every voice, which is the behaviour before levels existed."""

    def __init__(self, path: Path | str):
        self.path = Path(path)
        self._mtime: float | None = None
        self._gains: dict[str, float] = {}
        self._doc: dict = {}

    def _refresh(self) -> None:
        try:
            m = self.path.stat().st_mtime
        except FileNotFoundError:
            self._mtime, self._gains, self._doc = None, {}, {}
            return
        if m == self._mtime:
            return
        self._mtime = m
        try:
            doc = json.loads(self.path.read_text())
            self._gains = {str(k): float(v["gain_db"])
                           for k, v in (doc.get("voices") or {}).items()}
            self._doc = doc
        except Exception as exc:          # a bad file must never stop speech
            log.warning("levels: cannot read %s (%s: %s); every voice at 0 dB",
                        self.path, type(exc).__name__, exc)
            self._gains, self._doc = {}, {}

    def gain_db(self, voice: str) -> float:
        self._refresh()
        return self._gains.get(voice, 0.0)

    def summary(self) -> dict:
        self._refresh()
        return {"file": str(self.path), "voices": len(self._gains),
                "target_lufs": self._doc.get("target_lufs"),
                "measured": self._doc.get("measured")}
