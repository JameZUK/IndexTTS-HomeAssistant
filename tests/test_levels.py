"""Per-voice output level (levels.py, calibrate.py) and how the API applies it."""
import io
import json
import os

import numpy as np
import pytest
import soundfile as sf

from indextts_api import calibrate as CAL
from indextts_api import levels as LV
from test_api import BRIEFING, _parse_stream, _upload, client  # noqa: F401  (fixture)
from test_clips import PARAS, _wait


def _sine(level=0.1, f=997.0, seconds=2.0, sr=24000):
    t = np.arange(int(seconds * sr)) / sr
    return (level * np.sin(2 * np.pi * f * t)).astype(np.float32), sr


# --------------------------------------------------------------------------------- meter

def test_meter_reads_the_bs1770_reference_tone():
    """A full-scale 997 Hz sine is -3.01 LUFS on one channel, so 0.1 (-20 dBFS) is -23.01."""
    x, sr = _sine(0.1)
    assert LV.integrated_lufs(x, sr) == pytest.approx(-23.01, abs=0.1)


def test_meter_tracks_gain_exactly():
    x, sr = _sine(0.2, f=300.0)
    a = LV.integrated_lufs(x, sr)
    b = LV.integrated_lufs(x * 10 ** (-6 / 20), sr)
    assert a - b == pytest.approx(6.0, abs=0.01)


def test_silence_and_too_short_have_no_loudness():
    assert LV.integrated_lufs(np.zeros(24000, np.float32), 24000) is None
    x, sr = _sine(0.1, seconds=0.3)
    assert LV.integrated_lufs(x, sr) is None


# ---------------------------------------------------------------------------------- gain

def test_zero_gain_is_a_no_op():
    x, _ = _sine()
    y, g = LV.apply(x, 0.0)
    assert y is x and g == 0.0


def test_a_cut_is_exact_and_never_guarded():
    x = np.array([0.99, -0.5, 0.25], np.float32)          # already over the ceiling
    y, g = LV.apply(x, -6.0)
    assert g == -6.0
    assert np.allclose(y, x * 10 ** (-6 / 20), atol=1e-6)


def test_a_boost_is_held_at_the_ceiling():
    x = np.array([0.5, -0.25], np.float32)                 # peak -6.02 dBFS
    y, g = LV.apply(x, 9.0, ceiling_dbfs=-1.0)
    assert g == pytest.approx(5.02, abs=0.01)
    assert 20 * np.log10(np.max(np.abs(y))) == pytest.approx(-1.0, abs=0.01)


def test_a_hot_clip_gets_no_boost_and_no_cut():
    x = np.array([0.95, -0.2], np.float32)
    y, g = LV.apply(x, 3.0, ceiling_dbfs=-1.0)
    assert g == 0.0 and np.array_equal(y, x)


def test_level_file_in_place(tmp_path):
    p = tmp_path / "a.wav"
    x, sr = _sine(0.2)
    sf.write(p, x, sr, subtype="PCM_16")
    assert LV.level_file(p, -6.0) == -6.0
    y, _ = sf.read(p, dtype="float32")
    assert np.max(np.abs(y)) == pytest.approx(0.2 * 10 ** (-6 / 20), abs=1e-3)
    assert not list(tmp_path.glob("*.lvl"))
    assert LV.level_file(p, 0.0) == 0.0


# --------------------------------------------------------------------------------- table

def test_missing_or_bad_table_means_zero(tmp_path):
    lv = LV.Levels(tmp_path / "levels.json")
    assert lv.gain_db("narrator") == 0.0
    (tmp_path / "levels.json").write_text("{not json")
    assert lv.gain_db("narrator") == 0.0


def test_table_is_reread_when_it_changes(tmp_path):
    p = tmp_path / "levels.json"
    p.write_text(json.dumps({"voices": {"narrator": {"gain_db": -1.5}}}))
    lv = LV.Levels(p)
    assert lv.gain_db("narrator") == -1.5 and lv.gain_db("butler") == 0.0
    p.write_text(json.dumps({"voices": {"narrator": {"gain_db": 2.0}}}))
    st = p.stat()
    os.utime(p, (st.st_atime, st.st_mtime + 5))
    assert lv.gain_db("narrator") == 2.0


# ----------------------------------------------------------------------------- calibrate

def _fake_cache(root, voices):
    """voices: {name: [amplitudes]} -> one cached 300 Hz clip per amplitude, as the
    phrase cache stores them (key.wav + key.json)."""
    root.mkdir(parents=True, exist_ok=True)
    n = 0
    for v, amps in voices.items():
        for a in amps:
            x, sr = _sine(a, f=300.0, seconds=1.0)
            sf.write(root / f"k{n}.wav", x, sr, subtype="PCM_16")
            (root / f"k{n}.json").write_text(json.dumps({"voice": v, "text": "t", "params": {}}))
            n += 1


def test_calibrate_one_gain_per_voice_from_the_median(tmp_path):
    cache = tmp_path / "cache"
    _fake_cache(cache, {"loud": [0.4, 0.2, 0.2], "quiet": [0.05, 0.05, 0.1], "few": [0.1]})
    out = tmp_path / "levels.json"
    ref = LV.integrated_lufs(_sine(0.2, f=300.0, seconds=1.0)[0], 24000)
    assert CAL.main(["--cache", str(cache), "--out", str(out), "--target", str(ref),
                     "--min-clips", "2", "--max-gain", "20"]) == 0
    doc = json.loads(out.read_text())
    assert doc["target_lufs"] == pytest.approx(ref)
    v = doc["voices"]
    assert v["loud"]["gain_db"] == pytest.approx(0.0, abs=0.05)     # median clip is the target
    assert v["quiet"]["gain_db"] == pytest.approx(12.04, abs=0.05)  # 0.05 -> 0.2 is +12 dB
    assert "few" not in v                                            # under min-clips: 0 dB


def test_calibrate_clamps_keeps_previous_and_dry_run_writes_nothing(tmp_path):
    cache = tmp_path / "cache"
    _fake_cache(cache, {"quiet": [0.01] * 3, "few": [0.1]})
    out = tmp_path / "levels.json"
    CAL.main(["--cache", str(cache), "--out", str(out), "--dry-run"])
    assert not out.exists()
    out.write_text(json.dumps({"voices": {"few": {"gain_db": -2.5}}}))
    CAL.main(["--cache", str(cache), "--out", str(out), "--target", "-20",
              "--min-clips", "2", "--max-gain", "6"])
    v = json.loads(out.read_text())["voices"]
    assert v["quiet"]["gain_db"] == 6.0                  # clamped
    assert v["few"] == {"gain_db": -2.5}                 # too few clips now: kept as it was


# ------------------------------------------------------------------------------- the API

def _set_gain(voice, db):
    from indextts_api import config as C
    p = C.VOICE_DIR / "levels.json"
    p.write_text(json.dumps({"target_lufs": -20, "voices": {voice: {"gain_db": db}}}))
    st = p.stat()
    os.utime(p, (st.st_atime, st.st_mtime + 1))          # defeat mtime granularity


def _peak(wav_bytes):
    x, _ = sf.read(io.BytesIO(wav_bytes), dtype="float32")
    return float(np.max(np.abs(x)))


def test_no_table_leaves_speech_exactly_as_before(client):
    from indextts_api import app as mod
    _upload(client)
    r = client.post("/v1/audio/speech", json={"input": "the back door is open"})
    assert r.headers["x-level-db"] == "+0.00"
    cached = next(iter(mod.cache.root.glob("*.wav")))
    assert r.content == cached.read_bytes()


def test_a_voice_gain_is_applied_and_the_cache_stays_raw(client):
    from indextts_api import app as mod
    _upload(client)
    _set_gain("tester", -6.0)
    body = {"input": "the washing machine has finished"}
    first = client.post("/v1/audio/speech", json=body)
    second = client.post("/v1/audio/speech", json=body)
    assert first.headers["x-cache"] == "miss" and second.headers["x-cache"] == "hit"
    assert first.headers["x-level-db"] == "-6.00"
    raw = next(iter(mod.cache.root.glob("*.wav"))).read_bytes()
    assert _peak(raw) == pytest.approx(0.1, abs=1e-3)               # the stub's raw level
    assert _peak(first.content) == pytest.approx(0.1 * 10 ** (-6 / 20), abs=1e-3)
    assert first.content == second.content                          # hit levelled the same
    assert not list(mod.C.OUT_DIR.glob("*.wav"))                    # temp copies cleaned up


def test_uncached_speech_is_levelled(client):
    _upload(client)
    _set_gain("tester", 3.0)
    r = client.post("/v1/audio/speech", json={"input": "hello there", "use_cache": False})
    assert r.headers["x-cache"] == "bypass"
    assert _peak(r.content) == pytest.approx(0.1 * 10 ** (3 / 20), abs=1e-3)


def test_a_stream_is_levelled_and_cached_raw(client):
    from indextts_api import app as mod
    _upload(client)
    _set_gain("tester", -6.0)
    r = client.post("/v1/audio/speech", json={"input": BRIEFING})
    assert r.headers["x-stream"] == "1" and r.headers["x-level-db"] == "-6.00"
    *_, pcm = _parse_stream(r.content)
    raw, _ = sf.read(next(iter(mod.cache.root.glob("*.wav"))), dtype="int16")
    assert len(raw) == len(pcm)
    # every sample moved by the same -6 dB: the voice's own ups and downs are kept
    assert np.allclose(pcm, raw * 10 ** (-6 / 20), atol=1.5)


def test_a_clip_is_levelled(client):
    _upload(client)
    plain = client.post("/v1/audio/speech",
                        json={"input": PARAS, "stream": False, "use_cache": False}).content
    _set_gain("tester", -6.0)
    cid = client.post("/v1/clips", json={"input": PARAS}).json()["id"]
    _wait(client, cid)
    clip = client.get(f"/v1/clips/{cid}.wav").content
    a, _ = sf.read(io.BytesIO(plain), dtype="int16")
    b, _ = sf.read(io.BytesIO(clip), dtype="int16")
    assert len(a) == len(b)
    assert np.allclose(b, a * 10 ** (-6 / 20), atol=1.5)


def test_health_reports_the_table(client):
    _upload(client)
    _set_gain("tester", -1.0)
    lv = client.get("/health").json()["levels"]
    assert lv["voices"] == 1 and lv["target_lufs"] == -20
