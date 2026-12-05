"""Per-voice post-effects: pitch layers land where they should and nothing changes length."""
import numpy as np

from indextts_api import fx as FX


def _peak_hz(y, sr):
    y = y[2000:-2000] * np.hanning(len(y) - 4000)
    return np.argmax(np.abs(np.fft.rfft(y))) * sr / len(y)


def test_pitch_shift_moves_a_tone_and_keeps_its_length():
    sr = 22050
    s = np.sin(2 * np.pi * 200 * np.arange(2 * sr) / sr)
    for factor, want in ((2.0, 400.0), (1.4983, 299.7)):
        y = FX.pitch_shift(s, factor)
        assert len(y) == len(s)
        assert abs(_peak_hz(y, sr) - want) < 3.0


def test_shimmer_keeps_length_level_and_headroom(tone):
    x, sr = tone(seconds=6.0, sr=22050)
    y = FX.apply(x, sr, "shimmer")
    assert len(y) == len(x) and y.dtype == np.float32
    rms = lambda a: 20 * np.log10(np.sqrt(np.mean(a.astype(float) ** 2)))
    assert abs(rms(y) - rms(x)) < 1.5          # sits level with un-effected voices
    assert np.max(np.abs(y)) <= 0.97 + 1e-6
    assert not np.allclose(y, x)


def test_no_effect_and_very_short_audio_pass_through(tone):
    x, sr = tone(seconds=2.0, sr=22050)
    assert FX.apply(x, sr, None) is x
    short = x[:1000]
    assert FX.apply(short, sr, "shimmer") is short
