import numpy as np
import pytest
import soundfile as sf


@pytest.fixture
def tone():
    """A synthetic 'voice': harmonics with an amplitude envelope, so pitch and speech
    detection have something real to find."""
    def make(seconds=10.0, sr=24000, f0=120.0, level=0.3, silence_head=0.0, noise=0.0):
        t = np.arange(int(seconds * sr)) / sr
        sig = sum(np.sin(2 * np.pi * f0 * k * t) / k for k in (1, 2, 3))
        env = 0.5 + 0.5 * np.sin(2 * np.pi * 3.0 * t)      # syllable-rate envelope
        out = (sig / 3.0 * env * level).astype(np.float32)
        if noise:
            rng = np.random.default_rng(0)
            out = out + rng.normal(0, noise, out.shape).astype(np.float32)
        if silence_head:
            out = np.concatenate([np.zeros(int(silence_head * sr), np.float32), out])
        return np.clip(out, -1, 1), sr
    return make


@pytest.fixture
def wav_file(tmp_path, tone):
    def make(name="ref.wav", **kw):
        audio, sr = tone(**kw)
        p = tmp_path / name
        sf.write(p, audio, sr, subtype="PCM_16")
        return p
    return make
