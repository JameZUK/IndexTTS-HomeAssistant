"""Analysis and normalisation: the part that makes voices consistent."""
import math

import numpy as np
import soundfile as sf

from indextts_api import audio as A
from indextts_api import config as C


def test_decode_survives_a_bogus_frame_count(tmp_path, tone):
    """kokoro writes nframes = 0x7FFFFFFF on streamed WAVs. A naive reader believes it
    and reports 89,478 seconds; decode() must report the real length."""
    audio, sr = tone(seconds=4.0)
    p = tmp_path / "streamed.wav"
    sf.write(p, audio, sr, subtype="PCM_16")
    raw = bytearray(p.read_bytes())
    i = raw.find(b"data")
    raw[i + 4:i + 8] = (0x7FFFFFFF).to_bytes(4, "little")   # the kokoro pathology
    p.write_bytes(bytes(raw))

    decoded, got_sr = A.decode(p)
    assert got_sr == sr
    assert abs(len(decoded) / got_sr - 4.0) < 0.1


def test_normalise_hits_the_target_level(tone):
    quiet, sr = tone(seconds=8.0, level=0.02)
    loud, _ = tone(seconds=8.0, level=0.9)
    for src in (quiet, loud):
        out, out_sr, steps = A.normalise(src, sr)
        rms_dbfs = 20 * math.log10(float(np.sqrt(np.mean(out**2))))
        assert abs(rms_dbfs - C.TARGET_RMS_DBFS) < 1.5, steps
        assert out_sr == C.TARGET_SR
        assert float(np.max(np.abs(out))) <= 10 ** (C.TARGET_PEAK_CEILING_DBFS / 20) + 1e-3


def test_normalise_is_consistent_across_wildly_different_inputs(tone):
    """Two recordings of the same voice at different levels must end up matched;
    that is the whole point of normalising on ingest."""
    a, sr = tone(seconds=8.0, level=0.05)
    b, _ = tone(seconds=8.0, level=0.8)
    ra = 20 * math.log10(float(np.sqrt(np.mean(A.normalise(a, sr)[0] ** 2))))
    rb = 20 * math.log10(float(np.sqrt(np.mean(A.normalise(b, sr)[0] ** 2))))
    assert abs(ra - rb) < 0.5


def test_normalise_trims_leading_silence(tone):
    audio, sr = tone(seconds=8.0, silence_head=3.0)
    out, out_sr, steps = A.normalise(audio, sr)
    assert steps.get("trimmed_s", 0) > 2.0
    assert len(out) / out_sr < 8.5


def test_dc_offset_removed(tone):
    audio, sr = tone(seconds=8.0)
    out, _, steps = A.normalise(audio + 0.2, sr)
    assert steps.get("dc_removed") is True
    assert abs(float(np.mean(out))) < 0.01


def test_analysis_flags_a_short_clip(tone):
    audio, sr = tone(seconds=3.0)
    a = A.analyse(audio, sr)
    assert a.verdict == "warn"
    assert any("clones best" in n for n in a.notes)


def test_analysis_rejects_an_absurd_length(tone):
    audio, sr = tone(seconds=1.0)
    assert A.analyse(audio, sr).verdict == "reject"


def _with_gaps(tone, seconds=10.0, noise=0.0, level=0.3, sr=24000):
    """Speech with real pauses in it, so the noise floor can be measured."""
    import numpy as np
    chunk, sr = tone(seconds=seconds / 2, level=level, noise=noise)
    gap = np.zeros(int(0.8 * sr), np.float32)
    if noise:
        rng = np.random.default_rng(1)
        gap = gap + rng.normal(0, noise, gap.shape).astype(np.float32)
    half = len(chunk) // 2
    return np.concatenate([chunk[:half], gap, chunk[half:], gap]), sr


def test_noisy_background_is_flagged(tone):
    """A clip with real pauses whose floor is audibly high gets a warning; a clean one
    does not. noise=0.005 puts the floor near -45 dBFS with pauses still visible, which
    is what a realistically noisy reference looks like."""
    clean, sr = _with_gaps(tone, noise=0.0003)
    noisy, _ = _with_gaps(tone, noise=0.005)
    a, b = A.analyse(clean, sr), A.analyse(noisy, sr)
    assert a.quiet_level_dbfs < b.quiet_level_dbfs
    assert not any("audible background" in n for n in a.notes)
    assert any("audible background" in n for n in b.notes), b.notes
    assert b.verdict in ("warn", "reject")


def test_noise_that_swamps_the_signal_is_a_known_blind_spot(tone):
    """Documented limitation. When noise is loud enough to fill the pauses, the
    statistics become indistinguishable from dense clean speech, so no claim is made
    either way. It must still not accuse -- silence is the safe failure here."""
    swamped, sr = _with_gaps(tone, noise=0.05)
    a = A.analyse(swamped, sr)
    assert a.dynamic_range_db < 12            # pauses have been filled in
    assert any("Unbroken speech" in n for n in a.notes)


def test_dense_speech_is_not_accused_of_noise(tone):
    """Unbroken narration has no silence. An earlier version read that as an 8 dB noise
    floor and accused a studio audiobook; it must only note the compression."""
    import numpy as np
    sr = 24000
    t = np.arange(int(10 * sr)) / sr
    sig = sum(np.sin(2 * np.pi * 120 * k * t) / k for k in (1, 2, 3)) / 3
    audio = (sig * (0.85 + 0.15 * np.sin(2 * np.pi * 3 * t)) * 0.3).astype(np.float32)
    a = A.analyse(audio, sr)
    assert not any("audible background" in n for n in a.notes)
    assert any("Unbroken speech" in n for n in a.notes)
    assert a.dynamic_range_db is not None


def test_measures_are_always_reported(tone):
    """Both are plain facts about the waveform, so neither should ever come back None
    for real audio."""
    audio, sr = tone(seconds=10.0)
    a = A.analyse(audio, sr)
    assert a.quiet_level_dbfs is not None
    assert a.dynamic_range_db is not None


def test_bandwidth_uses_the_whole_clip_not_just_the_start(tone):
    """A quiet or dull opening must not set the verdict for the whole clip."""
    import numpy as np
    body, sr = tone(seconds=10.0, f0=120.0, level=0.3)
    t = np.arange(int(2.0 * sr)) / sr
    dull_head = (0.02 * np.sin(2 * np.pi * 80 * t)).astype(np.float32)
    clip = np.concatenate([dull_head, body])

    full = A.analyse(body, sr).bandwidth_hz
    with_head = A.analyse(clip, sr).bandwidth_hz
    # the 2 s dull opening must barely move the estimate
    assert abs(with_head - full) < max(400.0, full * 0.25), (with_head, full)


def test_bandwidth_detects_a_genuinely_band_limited_clip(tone):
    """Low-passed audio should be reported as band-limited, and flagged."""
    import numpy as np
    audio, sr = tone(seconds=10.0, f0=120.0, level=0.3)
    spec = np.fft.rfft(audio)
    freqs = np.fft.rfftfreq(len(audio), 1.0 / sr)
    spec[freqs > 3000] = 0
    limited = np.fft.irfft(spec).astype(np.float32)
    a = A.analyse(limited, sr)
    assert a.bandwidth_hz < 3500
    assert any("lossy" in n or "dull" in n for n in a.notes)


def test_analysis_flags_band_limited_audio(tone):
    """A lossy source band-limited well below 7 kHz should be called out: it clones dull."""
    audio, sr = tone(seconds=10.0, f0=120.0)
    a = A.analyse(audio, sr)
    assert a.bandwidth_hz < 2000            # three harmonics of 120 Hz
    assert a.verdict == "warn"
    assert any("lossy" in n or "dull" in n for n in a.notes)


def test_analysis_flags_clipping(tone):
    audio, sr = tone(seconds=10.0, level=1.0)
    audio = np.clip(audio * 4, -1, 1)
    a = A.analyse(audio, sr)
    assert a.clipped_pct > C.MAX_CLIPPED_PCT
    assert any("clipped" in n for n in a.notes)


def test_analysis_reports_pitch(tone):
    audio, sr = tone(seconds=10.0, f0=150.0)
    a = A.analyse(audio, sr)
    assert a.pitch_median_hz is not None
    assert 120 < a.pitch_median_hz < 190


def test_write_wav_is_atomic(tmp_path, tone):
    audio, sr = tone(seconds=6.0)
    p = tmp_path / "out.wav"
    A.write_wav(p, audio, sr)
    assert p.exists()
    assert not list(tmp_path.glob("*.part"))
