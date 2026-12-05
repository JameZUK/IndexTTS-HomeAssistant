"""Per-voice effects, applied to the rendered audio after synthesis.

A clone copies how a reference clip sounds at the mouth. An effect on that clip (a
shimmer, a chorus) is mostly lost: the model hears it as part of the room and renders a
plain voice. A voice that is a character rather than a person (a synthetic assistant voice,
say) has its shimmer put back here instead, on every path: speech, stream pieces,
prerender and clips.

Pure numpy, so the server needs no ffmpeg and the index-tts venv does not grow for this.
The shimmer matches the ffmpeg chain it was auditioned as:
    asplit=3; [b] rubberband=pitch=2.0, volume=0.24; [c] rubberband=pitch=1.4983,
    volume=0.12; amix=normalize=0; chorus=0.7:0.9:55:0.3:0.25:2; alimiter
"""
from __future__ import annotations

import numpy as np

# Part of every affected voice's cache key: bump it when a preset's sound changes, so
# phrases rendered with the old sound are not served as if they were new.
VERSION = 1

N_FFT = 1024
HOP = 256


def _stft(x: np.ndarray) -> np.ndarray:
    win = np.hanning(N_FFT + 1)[:-1]
    pad = N_FFT // 2
    xp = np.pad(x, (pad, pad + N_FFT))
    frames = 1 + (len(xp) - N_FFT) // HOP
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(frames)[:, None]
    return np.fft.rfft(xp[idx] * win, axis=1)


def _istft(spec: np.ndarray, length: int) -> np.ndarray:
    """Overlap-add. HOP divides N_FFT, so every (N_FFT/HOP)th frame tiles end to end and
    each group adds in as one contiguous slice."""
    win = np.hanning(N_FFT + 1)[:-1]
    frames = np.fft.irfft(spec, N_FFT, axis=1) * win
    n = N_FFT + HOP * (len(frames) - 1)
    y, wsum = np.zeros(n), np.zeros(n)
    for r in range(N_FFT // HOP):
        group = frames[r::N_FFT // HOP]
        start = r * HOP
        flat = group.reshape(-1)
        y[start:start + len(flat)] += flat
        wsum[start:start + len(flat)] += np.tile(win ** 2, len(group))
    y = np.divide(y, wsum, out=np.zeros_like(y), where=wsum > 1e-8)
    pad = N_FFT // 2
    y = y[pad:pad + length]
    return np.pad(y, (0, max(0, length - len(y))))


def _stretch(spec: np.ndarray, factor: float) -> np.ndarray:
    """Phase-vocoder time stretch: `factor` x as many frames, each bin's phase advanced
    by its measured rate."""
    steps = np.arange(0, len(spec) - 1, 1.0 / factor)
    i = steps.astype(int)
    a = (steps - i)[:, None]
    nxt = np.minimum(i + 1, len(spec) - 1)
    mag = (1 - a) * np.abs(spec[i]) + a * np.abs(spec[nxt])
    omega = 2 * np.pi * HOP * np.arange(spec.shape[1]) / N_FFT
    dphi = np.angle(spec[nxt]) - np.angle(spec[i]) - omega
    dphi -= 2 * np.pi * np.round(dphi / (2 * np.pi))
    adv = omega + dphi
    phase = np.angle(spec[0]) + np.vstack([np.zeros((1, spec.shape[1])),
                                           np.cumsum(adv[:-1], axis=0)])
    return mag * np.exp(1j * phase)


def _resample(x: np.ndarray, n: int) -> np.ndarray:
    """FFT resample to n samples. Truncating the spectrum is an ideal low-pass, so
    squeezing a stretched layer back to length cannot alias."""
    spec = np.fft.rfft(x)
    m = n // 2 + 1
    out = np.zeros(m, dtype=complex)
    k = min(m, len(spec))
    out[:k] = spec[:k]
    return np.fft.irfft(out, n) * (n / len(x))


def pitch_shift(x: np.ndarray, factor: float) -> np.ndarray:
    """Same length, pitch x factor (formants move with it, as rubberband's default)."""
    n = len(x)
    stretched = _istft(_stretch(_stft(x), factor), int(round(n * factor)))
    return _resample(stretched, n)


def chorus(x: np.ndarray, sr: int, in_gain=0.7, out_gain=0.9, delay_ms=55.0, decay=0.3,
           speed_hz=0.25, depth_ms=2.0) -> np.ndarray:
    """One modulated tap, as ffmpeg's chorus: out = (in*in_gain + tap*decay) * out_gain,
    the tap's delay swinging between delay_ms and delay_ms + depth_ms."""
    t = np.arange(len(x))
    d = (delay_ms + depth_ms * 0.5 * (1 + np.sin(2 * np.pi * speed_hz * t / sr))) * sr / 1000
    pos = t - d
    lo = np.floor(pos).astype(int)
    frac = pos - lo
    ok = lo >= 0
    tap = np.zeros(len(x))
    lo_ok = lo[ok]
    hi_ok = np.minimum(lo_ok + 1, len(x) - 1)
    tap[ok] = (1 - frac[ok]) * x[lo_ok] + frac[ok] * x[hi_ok]
    return (x * in_gain + tap * decay) * out_gain


def _match_level(y: np.ndarray, ref: np.ndarray, ceiling: float = 0.97) -> np.ndarray:
    """Back to the dry render's loudness, so an effected voice sits level with the rest
    of the rotation, then under a peak ceiling (alimiter's job)."""
    r_in = float(np.sqrt(np.mean(ref ** 2)))
    r_out = float(np.sqrt(np.mean(y ** 2)))
    if r_in > 0 and r_out > 0:
        y = y * (r_in / r_out)
    peak = float(np.max(np.abs(y))) if len(y) else 0.0
    return y * (ceiling / peak) if peak > ceiling else y


def shimmer(x: np.ndarray, sr: int) -> np.ndarray:
    """A faint octave and fifth above the voice, gently chorused: bright, a little
    unearthly, still plainly speech."""
    wet = x + 0.24 * pitch_shift(x, 2.0) + 0.12 * pitch_shift(x, 1.4983)
    return _match_level(chorus(wet, sr), x)


PRESETS = {"shimmer": shimmer}


def apply(x: np.ndarray, sr: int, name: str | None) -> np.ndarray:
    """Run preset `name` on mono float audio; None (or a clip too short to effect) passes
    through. Always returns float32 of the same length."""
    if not name or len(x) < N_FFT * 2:
        return x
    y = PRESETS[name](np.asarray(x, dtype=np.float64), sr)
    return np.clip(y, -1.0, 1.0).astype(np.float32)
