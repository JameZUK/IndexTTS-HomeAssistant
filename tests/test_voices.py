"""The voice library: naming rules, normalisation on ingest, atomic metadata."""
import json

import pytest

from indextts_api import config as C
from indextts_api.voices import VoiceError, VoiceLibrary, check_name


@pytest.fixture
def lib(tmp_path):
    return VoiceLibrary(tmp_path / "voices")


# "A" is deliberately absent: names are lowercased, so it is valid as "a".
@pytest.mark.parametrize("bad", [
    "", " ", "-leading", "has space", "has/slash", "has.dot",
    "../../etc/passwd", "x" * 49, "ünïcode", "_under",
])
def test_bad_names_rejected(bad):
    with pytest.raises(VoiceError):
        check_name(bad)


@pytest.mark.parametrize("good", ["alice", "uk-george", "voice_1", "a", "a1-b_2"])
def test_good_names_accepted(good):
    assert check_name(good) == good


def test_name_is_lowercased():
    assert check_name("  Alice  ") == "alice"


def test_path_traversal_cannot_escape_the_voice_dir(lib, wav_file):
    """The regex is the only thing between a form field and the filesystem."""
    with pytest.raises(VoiceError):
        lib.add(wav_file(seconds=10.0), "../../../tmp/pwned")
    assert not list(lib.root.parent.glob("pwned*"))


def test_add_then_get(lib, wav_file):
    rec = lib.add(wav_file(seconds=10.0), "tester")
    assert rec["name"] == "tester"
    assert lib.get("tester").exists
    assert lib.names() == ["tester"]


def test_add_normalises_and_records_it(lib, wav_file):
    rec = lib.add(wav_file(seconds=10.0, level=0.02), "quiet")
    assert rec["normalisation"]["gain_db"] > 6          # a quiet clip was lifted
    assert rec["analysis"]["sample_rate"] == C.TARGET_SR
    assert abs(rec["analysis"]["rms_dbfs"] - C.TARGET_RMS_DBFS) < 2


def test_two_different_levels_land_at_the_same_loudness(lib, wav_file):
    """The consistency guarantee: ingest level must not leak into the stored voice."""
    a = lib.add(wav_file(name="a.wav", seconds=10.0, level=0.03), "a")
    b = lib.add(wav_file(name="b.wav", seconds=10.0, level=0.7), "b")
    assert abs(a["analysis"]["rms_dbfs"] - b["analysis"]["rms_dbfs"]) < 1.0


def test_duplicate_refused_then_allowed_with_overwrite(lib, wav_file):
    lib.add(wav_file(seconds=10.0), "dup")
    with pytest.raises(VoiceError) as e:
        lib.add(wav_file(seconds=10.0), "dup")
    assert e.value.status == 409
    assert lib.add(wav_file(seconds=10.0), "dup", overwrite=True)["name"] == "dup"


def test_too_short_is_rejected(lib, wav_file):
    with pytest.raises(VoiceError) as e:
        lib.add(wav_file(seconds=1.0), "tiny")
    assert "rejected" in e.value.message


def test_warnings_can_be_refused(lib, wav_file):
    with pytest.raises(VoiceError):
        lib.add(wav_file(seconds=3.0), "shortish", accept_warnings=False)
    # the same clip is accepted when warnings are tolerated
    assert lib.add(wav_file(seconds=3.0), "shortish", accept_warnings=True)


def test_explicit_window_overrides_auto_trim(lib, wav_file):
    rec = lib.add(wav_file(seconds=30.0), "windowed", start=5.0, duration=8.0)
    assert rec["trimmed_from"] == {"start": 5.0, "duration": 8.0}
    assert rec["auto_trim"] is None
    assert 7.0 < rec["analysis"]["seconds"] < 9.0


def test_auto_trim_shortens_a_long_clip(lib, wav_file):
    rec = lib.add(wav_file(seconds=40.0), "longone")
    assert rec["auto_trim"] is not None
    assert rec["auto_trim"]["method"] == "best-window"
    assert rec["analysis"]["seconds"] < 14.0


def test_unknown_default_emotion_rejected(lib, wav_file):
    with pytest.raises(VoiceError):
        lib.add(wav_file(seconds=10.0), "moody", default_emotion="smug")


def test_metadata_written_atomically(lib, wav_file):
    lib.add(wav_file(seconds=10.0), "atomic")
    assert not list(lib.root.glob("*.part"))
    assert json.loads((lib.root / "atomic.json").read_text())["name"] == "atomic"


def test_get_missing_voice_is_404(lib):
    with pytest.raises(VoiceError) as e:
        lib.get("nope")
    assert e.value.status == 404


def test_delete(lib, wav_file):
    lib.add(wav_file(seconds=10.0), "bye")
    lib.delete("bye")
    assert lib.names() == []


def test_guidance_is_returned(lib, wav_file):
    rec = lib.add(wav_file(seconds=10.0), "advised")
    assert isinstance(rec["guidance"], list) and rec["guidance"]
