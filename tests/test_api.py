"""HTTP surface, exercised with a stub engine so the suite needs no GPU or model."""
import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient


@pytest.fixture
def client(tmp_path, monkeypatch):
    from indextts_api import config as C
    monkeypatch.setattr(C, "VOICE_DIR", tmp_path / "voices")
    monkeypatch.setattr(C, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(C, "OUT_DIR", tmp_path / "out")
    monkeypatch.setattr(C, "LEXICON", tmp_path / "voices" / "lexicon.txt")

    from indextts_api import app as mod
    from indextts_api.cache import PhraseCache
    from indextts_api.voices import VoiceLibrary

    mod.library = VoiceLibrary(C.VOICE_DIR)
    mod.cache = PhraseCache(C.CACHE_DIR, max_mb=64)
    from indextts_api.levels import Levels
    mod.levels = Levels(C.VOICE_DIR / "levels.json")     # never the host's real table
    from indextts_api.clips import ClipStore
    mod.clips = ClipStore(tmp_path / "clips", max_mb=64)
    mod._calls.clear()
    mod._voice_cps.clear()

    calls = {"n": 0, "texts": [], "kw": [], "refs": []}

    async def fake_synth(ref, text, out, kw, background=False):
        """Write a plausible wav instead of running a 7 GB model."""
        calls["n"] += 1
        calls["texts"].append(text)
        calls["kw"].append(dict(kw))
        calls["refs"].append(str(ref))
        calls.setdefault("bg", []).append(background)
        sr = 24000
        secs = max(0.5, len(text) * 0.06)
        t = np.arange(int(secs * sr)) / sr
        sf.write(out, (0.1 * np.sin(2 * np.pi * 150 * t)).astype(np.float32), sr,
                 subtype="PCM_16", format="WAV")
        return 0.123

    async def noop(*a, **k):
        return None

    async def fake_emotion(text):
        calls.setdefault("emo", []).append(text)
        return [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]          # "calm"

    monkeypatch.setattr(mod.engine, "synthesise", fake_synth)
    monkeypatch.setattr(mod.engine, "emotion_vector", fake_emotion)
    monkeypatch.setattr(mod.engine, "ensure_loaded", noop)
    monkeypatch.setattr(mod.engine, "warm", noop)
    mod.engine.state = "ready"

    with TestClient(mod.app) as c:
        c.calls = calls
        yield c


@pytest.fixture
def v25(monkeypatch):
    """Run as IndexTTS-2.5 (the deployed default is 2.0 since the 2026-11-20 rollback)."""
    from indextts_api import config as C
    monkeypatch.setattr(C, "VERSION", "2.5")
    monkeypatch.setattr(C, "MODEL_TAG", "indextts-2.5")


@pytest.fixture
def auto_default(monkeypatch):
    from indextts_api import config as C
    monkeypatch.setattr(C, "DEFAULT_EMOTION", "auto")


def _upload(client, name="tester", seconds=10.0, **form):
    sr = 24000
    t = np.arange(int(seconds * sr)) / sr
    sig = sum(np.sin(2 * np.pi * 120 * k * t) / k for k in (1, 2, 3))
    env = 0.5 + 0.5 * np.sin(2 * np.pi * 3 * t)
    audio = (sig / 3 * env * 0.3).astype(np.float32)
    import io
    buf = io.BytesIO()
    sf.write(buf, audio, sr, format="WAV", subtype="PCM_16")
    buf.seek(0)
    return client.post("/v1/voices", files={"voice_file": ("ref.wav", buf, "audio/wav")},
                       data={"voice_name": name, **form})


def test_health_reports_ready(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["model_loaded"] is True


def test_health_is_503_while_loading(client):
    from indextts_api import app as mod
    mod.engine.state = "loading"
    try:
        assert client.get("/health").status_code == 503
    finally:
        mod.engine.state = "ready"


def test_models_endpoint(client):
    assert client.get("/v1/models").json()["data"][0]["id"] == "indextts-2"


def test_speech_without_a_voice_is_an_error(client):
    r = client.post("/v1/audio/speech", json={"input": "hello"})
    assert r.status_code == 400
    assert "no voices stored" in r.json()["detail"]


def test_upload_then_speak(client):
    assert _upload(client).status_code == 200
    r = client.post("/v1/audio/speech", json={"input": "the back door is open"})
    assert r.status_code == 200
    assert r.headers["content-type"] == "audio/wav"
    assert r.headers["x-voice"] == "tester"
    assert r.headers["x-cache"] == "miss"
    assert len(r.content) > 1000


def test_second_identical_request_is_a_cache_hit(client):
    _upload(client)
    body = {"input": "the washing machine has finished"}
    first = client.post("/v1/audio/speech", json=body)
    second = client.post("/v1/audio/speech", json=body)
    assert first.headers["x-cache"] == "miss"
    assert second.headers["x-cache"] == "hit"
    assert second.headers["x-synth-seconds"] == "0.000"
    assert client.calls["n"] == 1            # the model ran exactly once
    assert first.content == second.content


def test_cache_can_be_bypassed(client):
    _upload(client)
    body = {"input": "hello there", "use_cache": False}
    client.post("/v1/audio/speech", json=body)
    client.post("/v1/audio/speech", json=body)
    assert client.calls["n"] == 2


def test_emotion_changes_the_cache_key(client):
    _upload(client)
    client.post("/v1/audio/speech", json={"input": "same words"})
    r = client.post("/v1/audio/speech", json={"input": "same words", "emotion": "sad"})
    assert r.headers["x-cache"] == "miss"
    assert r.headers["x-emotion"] == "sad"
    assert client.calls["n"] == 2


def test_reuploading_a_voice_invalidates_its_cache(client):
    """Otherwise a changed reference would keep serving audio in the previous voice."""
    _upload(client)
    body = {"input": "mind the step"}
    client.post("/v1/audio/speech", json=body)
    assert client.post("/v1/audio/speech", json=body).headers["x-cache"] == "hit"
    assert _upload(client, overwrite="true").status_code == 200
    assert client.post("/v1/audio/speech", json=body).headers["x-cache"] == "miss"


def test_unknown_emotion_rejected(client):
    _upload(client)
    r = client.post("/v1/audio/speech", json={"input": "hi", "emotion": "smug"})
    assert r.status_code == 422


def test_bad_emo_vector_rejected(client):
    _upload(client)
    assert client.post("/v1/audio/speech",
                       json={"input": "hi", "emo_vector": [1, 0, 0]}).status_code == 422
    assert client.post("/v1/audio/speech",
                       json={"input": "hi", "emo_vector": [2] + [0] * 7}).status_code == 422


def test_unsupported_format_rejected_explicitly(client):
    _upload(client)
    r = client.post("/v1/audio/speech", json={"input": "hi", "response_format": "mp3"})
    assert r.status_code == 422
    assert "ffmpeg" in str(r.json())


def test_typo_in_a_field_is_rejected_not_ignored(client):
    _upload(client)
    r = client.post("/v1/audio/speech", json={"input": "hi", "exaggeration": 1.2})
    assert r.status_code == 422          # extra="forbid": a wrong field must not be silent


def test_unknown_voice_is_404(client):
    _upload(client)
    r = client.post("/v1/audio/speech", json={"input": "hi", "voice": "nobody"})
    assert r.status_code == 404


def test_analyze_does_not_store(client):
    import io
    sr = 24000
    t = np.arange(int(10 * sr)) / sr
    buf = io.BytesIO()
    sf.write(buf, (0.3 * np.sin(2 * np.pi * 120 * t)).astype(np.float32), sr,
             format="WAV", subtype="PCM_16")
    buf.seek(0)
    r = client.post("/v1/voices/analyze",
                    files={"voice_file": ("x.wav", buf, "audio/wav")})
    assert r.status_code == 200
    body = r.json()
    assert "verdict" in body and "guidance" in body
    assert body["analysis_after_normalisation"]["sample_rate"] == 24000
    assert client.get("/v1/voices").json()["count"] == 0      # nothing persisted


def test_prerender_warms_the_cache(client):
    _upload(client)
    phrases = ["the front door is open", "the garage is open", "the post has arrived"]
    r = client.post("/v1/prerender", json={"voice": "tester", "phrases": phrases})
    assert r.status_code == 200
    assert r.json()["rendered"] == 3
    before = client.calls["n"]
    for p in phrases:
        assert client.post("/v1/audio/speech", json={"input": p}).headers["x-cache"] == "hit"
    assert client.calls["n"] == before        # served entirely from cache


def test_prerender_skips_what_is_cached(client):
    _upload(client)
    client.post("/v1/prerender", json={"voice": "tester", "phrases": ["one", "two"]})
    r = client.post("/v1/prerender", json={"voice": "tester", "phrases": ["two", "three"]})
    assert r.json() ["already_cached"] == 1
    assert r.json()["rendered"] == 1


def test_delete_voice_clears_its_cache(client):
    _upload(client)
    client.post("/v1/audio/speech", json={"input": "goodbye"})
    r = client.delete("/v1/voices/tester")
    assert r.status_code == 200
    assert r.json()["cache_entries_cleared"] >= 1
    assert client.get("/v1/voices").json()["count"] == 0


def test_voice_sample_is_downloadable(client):
    _upload(client)
    r = client.get("/v1/voices/tester/sample")
    assert r.status_code == 200 and r.headers["content-type"] == "audio/wav"


def test_no_temp_files_are_left_behind(client):
    from indextts_api import config as C
    _upload(client)
    client.post("/v1/audio/speech", json={"input": "tidy up"})
    client.post("/v1/audio/speech", json={"input": "tidy up", "use_cache": False})
    leftovers = [p for p in C.OUT_DIR.glob("*") if p.is_file()]
    assert leftovers == [], leftovers


# ------------------------------------------------------------------------------ longform

BRIEFING = ("Good morning. It is cold today, four degrees and rising to nine by the "
            "afternoon, with rain later on.\n\n"
            "The boiler service is booked for ten thirty. Someone needs to be in to let "
            "the engineer through the side gate.\n\n"
            "The bins go out tonight, green and food, not black.")


def test_a_multi_paragraph_text_is_rendered_one_paragraph_at_a_time(client):
    _upload(client)
    r = client.post("/v1/audio/speech", json={"input": BRIEFING, "use_cache": False, "stream": False})
    assert r.status_code == 200
    assert r.headers["x-pieces"] == "3"
    assert client.calls["n"] == 3
    assert client.calls["texts"][1].startswith("The boiler service")
    # joined: longer than the three pieces' audio alone by roughly two paragraph pauses
    total = sf.info(__import__("io").BytesIO(r.content)).duration
    pieces = sum(max(0.5, len(t) * 0.06) for t in client.calls["texts"])
    assert pieces + 0.5 < total < pieces + 1.0


def test_longform_false_hands_the_whole_text_to_indextts(client):
    _upload(client)
    r = client.post("/v1/audio/speech",
                    json={"input": BRIEFING, "use_cache": False, "longform": False})
    assert r.headers["x-pieces"] == "1"
    assert client.calls["texts"] == [BRIEFING]


def test_short_phrases_take_exactly_the_old_path(client):
    _upload(client)
    r = client.post("/v1/audio/speech", json={"input": "The garage door is closed."})
    assert r.headers["x-pieces"] == "1"
    assert client.calls["texts"] == ["The garage door is closed."]


def test_a_long_render_is_cached_under_its_own_key(client):
    _upload(client)
    first = client.post("/v1/audio/speech", json={"input": BRIEFING, "stream": False})
    second = client.post("/v1/audio/speech", json={"input": BRIEFING})
    assert (first.headers["x-cache"], second.headers["x-cache"]) == ("miss", "hit")
    assert second.headers["x-pieces"] == "3"
    assert client.calls["n"] == 3                 # rendered once, then served from cache
    old_style = client.post("/v1/audio/speech", json={"input": BRIEFING, "longform": False})
    assert old_style.headers["x-cache"] == "miss"  # different method, different audio


def test_prerender_and_speech_agree_on_long_text(client):
    _upload(client)
    client.post("/v1/prerender", json={"voice": "tester", "phrases": [BRIEFING]})
    r = client.post("/v1/audio/speech", json={"input": BRIEFING})
    assert r.headers["x-cache"] == "hit"


def test_no_piece_files_are_left_behind(client):
    from indextts_api import config as C
    _upload(client)
    client.post("/v1/audio/speech", json={"input": BRIEFING, "use_cache": False, "stream": False})
    client.post("/v1/audio/speech", json={"input": BRIEFING, "use_cache": False})
    assert not list(C.OUT_DIR.glob("piece-*.wav"))
    assert not list(C.OUT_DIR.glob("stream-*.wav"))



# ------------------------------------------------------------- 2.5: emotion, speed, lexicon

def test_default_emotion_reads_it_from_the_text(client, auto_default):
    """INDEXTTS_DEFAULT_EMOTION=auto: QwenEmotion decides, at the softer auto alpha."""
    from indextts_api import config as C
    _upload(client)
    r = client.post("/v1/audio/speech", json={"input": "The back door is open!"})
    assert r.headers["x-emotion"] == "auto"
    kw = client.calls["kw"][-1]
    # synthesis is handed QwenEmotion's vector, never use_emo_text
    assert "use_emo_text" not in kw and kw["emo_vector"][-1] == 1.0
    assert kw["emo_alpha"] == C.AUTO_EMO_ALPHA
    assert client.calls["emo"] == ["The back door is open!"]


def test_an_explicit_alpha_overrides_the_auto_default(client, auto_default):
    _upload(client)
    client.post("/v1/audio/speech", json={"input": "hello", "emo_alpha": 0.9})
    assert client.calls["kw"][-1]["emo_alpha"] == 0.9


def test_emotion_none_leaves_delivery_to_the_clip(client):
    _upload(client)
    r = client.post("/v1/audio/speech", json={"input": "hello", "emotion": "none"})
    assert r.headers["x-emotion"] == "none"
    kw = client.calls["kw"][-1]
    assert not any(k in kw for k in ("use_emo_text", "emo_vector", "emo_audio_prompt"))


def test_a_named_emotion_beats_the_default(client):
    _upload(client)
    client.post("/v1/audio/speech", json={"input": "hello", "emotion": "calm"})
    assert client.calls["kw"][-1]["emo_vector"][-1] == 1.0


def test_auto_without_qwen_fails_loudly_when_asked_for(client, monkeypatch):
    from indextts_api import config as C
    monkeypatch.setattr(C, "QWEN_EMO", False)
    _upload(client)
    assert client.post("/v1/audio/speech",
                       json={"input": "hello", "emotion": "auto"}).status_code == 422


def test_auto_default_without_qwen_quietly_falls_back(client, monkeypatch, auto_default):
    """A server default must never turn into failed announcements."""
    from indextts_api import config as C
    monkeypatch.setattr(C, "QWEN_EMO", False)
    _upload(client)
    r = client.post("/v1/audio/speech", json={"input": "hello"})
    assert r.status_code == 200 and r.headers["x-emotion"] == "none"


def test_emotion_reference_uses_another_clip_for_delivery_only(client):
    _upload(client, name="tester")
    _upload(client, name="shouting")
    r = client.post("/v1/audio/speech",
                    json={"input": "hello", "voice": "tester", "emo_reference": "shouting",
                          "emo_alpha": 0.7})
    assert r.headers["x-emotion"] == "like:shouting"
    kw = client.calls["kw"][-1]
    assert kw["emo_audio_prompt"].endswith("shouting.wav") and kw["emo_alpha"] == 0.7
    assert client.calls["refs"][-1].endswith("tester.wav")        # timbre still tester's


def test_unknown_emotion_reference_is_404(client):
    _upload(client)
    assert client.post("/v1/audio/speech",
                       json={"input": "hello", "emo_reference": "nobody"}).status_code == 404


def test_speed_becomes_duration_factor(client, v25):
    _upload(client)
    client.post("/v1/audio/speech", json={"input": "hello", "speed": 1.25})
    assert client.calls["kw"][-1]["duration_factor"] == 0.8
    client.post("/v1/audio/speech", json={"input": "hello", "speed": 0.25})
    assert client.calls["kw"][-1]["duration_factor"] == 2.0      # clamped to the model's range
    client.post("/v1/audio/speech", json={"input": "hello", "speed": 1.0})
    assert "duration_factor" not in client.calls["kw"][-1]


def test_lang_defaults_and_is_validated(client, v25):
    _upload(client)
    client.post("/v1/audio/speech", json={"input": "hola", "lang": "es"})
    assert client.calls["kw"][-1]["lang"] == "ES"
    assert client.post("/v1/audio/speech",
                       json={"input": "x", "lang": "klingon"}).status_code == 422


def test_num_beams_is_sent_only_when_it_differs_from_upstream(client):
    _upload(client)
    client.post("/v1/audio/speech", json={"input": "hello"})
    assert "num_beams" not in client.calls["kw"][-1]          # upstream's 3, implicitly
    client.post("/v1/audio/speech", json={"input": "hello", "num_beams": 1, "top_k": 10})
    assert client.calls["kw"][-1]["num_beams"] == 1 and client.calls["kw"][-1]["top_k"] == 10


def test_lexicon_marks_up_the_text_the_model_gets(client, v25):
    _upload(client)
    r = client.put("/v1/lexicon", json={"entries": {"Siobhan": "SH IH0 . V AO1 N"}})
    assert r.status_code == 200
    client.post("/v1/audio/speech", json={"input": "Siobhan is online."})
    assert client.calls["texts"][-1] == "<Siobhan|SH IH0 . V AO1 N> is online."


def test_a_lexicon_change_changes_the_cache_key(client, v25):
    _upload(client)
    client.post("/v1/audio/speech", json={"input": "Siobhan is online."})
    client.put("/v1/lexicon", json={"entries": {"Siobhan": "SH IH0 . V AO1 N"}})
    r = client.post("/v1/audio/speech", json={"input": "Siobhan is online."})
    assert r.headers["x-cache"] == "miss"


def test_request_pronunciations_merge_over_the_lexicon(client, v25):
    _upload(client)
    client.put("/v1/lexicon", json={"entries": {"Niamh": "N IY1 V"}})
    client.post("/v1/audio/speech", json={"input": "Niamh and Siobhan.",
                                          "pronunciations": {"Siobhan": "S IY0 . OW1 . B AH0 N"}})
    assert client.calls["texts"][-1] == "<Niamh|N IY1 V> and <Siobhan|S IY0 . OW1 . B AH0 N>."


def test_bad_pronunciations_are_rejected(client, v25):
    _upload(client)
    assert client.put("/v1/lexicon", json={"entries": {"x": "not phonemes!"}}).status_code == 422
    assert client.post("/v1/audio/speech",
                       json={"input": "x", "pronunciations": {"x": "lowercase nonsense?"}}
                       ).status_code == 422


def test_lexicon_delete(client):
    client.put("/v1/lexicon", json={"entries": {"Siobhan": "SH IH0 . V AO1 N", "Niamh": "N IY1 V"}})
    assert client.delete("/v1/lexicon/siobhan").json()["deleted"] == "Siobhan"
    assert list(client.get("/v1/lexicon").json()["entries"]) == ["Niamh"]
    assert client.delete("/v1/lexicon/siobhan").status_code == 404


def test_markup_survives_longform_planning(client, v25):
    """'G OW1 . IH0 NG' has a full stop in it; it must not be taken for a sentence end."""
    _upload(client)
    client.put("/v1/lexicon", json={"entries": {"Siobhan": "SH IH0 . V AO1 N"}})
    client.post("/v1/audio/speech", json={"input": BRIEFING.replace("boiler", "Siobhan"),
                                          "use_cache": False, "stream": False})
    joined = " ".join(client.calls["texts"])
    assert "<Siobhan|SH IH0 . V AO1 N>" in joined
    assert not any(t.endswith("S IY1 .") for t in client.calls["texts"])


# --------------------------------------------------------------------------- streaming

def _parse_stream(content: bytes):
    import struct
    assert content[:4] == b"RIFF" and content[8:12] == b"WAVE"
    riff = struct.unpack("<I", content[4:8])[0]
    sr = struct.unpack("<I", content[24:28])[0]
    data = struct.unpack("<I", content[40:44])[0]
    pcm = np.frombuffer(content[44:], "<i2")
    return riff, data, sr, pcm


def test_long_text_streams_with_an_open_ended_header(client):
    _upload(client)
    r = client.post("/v1/audio/speech", json={"input": BRIEFING, "use_cache": False})
    assert r.status_code == 200 and r.headers["x-stream"] == "1"
    riff, data, sr, pcm = _parse_stream(r.content)
    assert riff == 0xFFFFFFFF and data == 0xFFFFFFFF     # what wyoming_openai reads as unbounded
    assert sr == 24000 and len(pcm) > sr * 3


def test_streaming_uses_the_planned_pieces_unchanged(client):
    """No one-sentence opener: each 2.5 call costs ~3.5 s, so it made first audio later."""
    _upload(client)
    r = client.post("/v1/audio/speech", json={"input": BRIEFING, "use_cache": False})
    assert r.headers["x-pieces"] == "3"
    assert client.calls["texts"][0].startswith("Good morning. It is cold today")


def test_a_streamed_render_is_cached_as_a_proper_wav(client):
    _upload(client)
    first = client.post("/v1/audio/speech", json={"input": BRIEFING})
    _, _, sr, streamed = _parse_stream(first.content)
    second = client.post("/v1/audio/speech", json={"input": BRIEFING})
    assert second.headers["x-cache"] == "hit"
    import io
    cached, csr = sf.read(io.BytesIO(second.content), dtype="int16")
    assert csr == sr and np.array_equal(cached, streamed)    # cached = exactly what was heard


def test_stream_false_returns_a_sized_wav(client):
    _upload(client)
    r = client.post("/v1/audio/speech", json={"input": BRIEFING, "use_cache": False,
                                              "stream": False})
    assert "x-stream" not in r.headers
    import io
    assert sf.info(io.BytesIO(r.content)).duration > 3


def test_short_text_never_streams(client):
    _upload(client)
    r = client.post("/v1/audio/speech", json={"input": "The door is open.", "stream": True})
    assert "x-stream" not in r.headers and r.headers["x-pieces"] == "1"


def test_health_reports_the_new_settings(client):
    h = client.get("/health").json()
    for k in ("model_version", "speedups", "qwen_emotion", "default_emotion", "stream", "lexicon"):
        assert k in h



# ------------------------------------------------ HA reach: directives, GET, voice defaults

def test_a_leading_directive_sets_emotion_and_speed_from_the_text(client, v25):
    """What a Wyoming request (text + voice only) needs to reach every control."""
    _upload(client)
    r = client.post("/v1/audio/speech",
                    json={"input": "[tts: emotion=happy speed=1.25] It's the weekend!"})
    assert r.headers["x-emotion"] == "happy"
    kw = client.calls["kw"][-1]
    assert kw["emo_vector"][0] == 1.0 and kw["duration_factor"] == 0.8
    assert client.calls["texts"][-1] == "It's the weekend!"     # never read aloud


def test_an_explicit_field_beats_the_directive(client):
    _upload(client)
    r = client.post("/v1/audio/speech",
                    json={"input": "[tts: emotion=happy] Hello.", "emotion": "sad"})
    assert r.headers["x-emotion"] == "sad"


def test_directive_like_takes_delivery_from_another_clip(client):
    _upload(client, name="tester")
    _upload(client, name="shouty")
    client.post("/v1/audio/speech", json={"input": "[tts: like=shouty alpha=0.5] Oi!"})
    kw = client.calls["kw"][-1]
    assert kw["emo_audio_prompt"].endswith("shouty.wav") and kw["emo_alpha"] == 0.5


def test_paragraph_directives_change_emotion_per_paragraph(client):
    _upload(client)
    text = ("[tts: emotion=calm] The bins go out tonight, green and food.\n\n"
            "[tts: emotion=happy] And then it is the weekend at last!")
    r = client.post("/v1/audio/speech", json={"input": text, "use_cache": False,
                                              "stream": False})
    assert r.headers["x-pieces"] == "2"
    k1, k2 = client.calls["kw"][-2:]
    assert k1["emo_vector"][-1] == 1.0 and k2["emo_vector"][0] == 1.0
    assert client.calls["texts"][-2:] == ["The bins go out tonight, green and food.",
                                          "And then it is the weekend at last!"]


def test_paragraph_directives_are_in_the_cache_key(client):
    _upload(client)
    a = "Hello there friend.\n\n[tts: emotion=happy] Good news!"
    b = "Hello there friend.\n\n[tts: emotion=sad] Good news!"
    client.post("/v1/audio/speech", json={"input": a, "stream": False})
    assert client.post("/v1/audio/speech",
                       json={"input": b, "stream": False}).headers["x-cache"] == "miss"


@pytest.mark.parametrize("bad", ["[tts: emotion=grumpy] hi", "[tts: volume=11] hi",
                                 "[tts: speed=fast] hi", "[tts: emotion=happy]   ",
                                 "Hi.\n\n[tts: speed=2] Para two."])
def test_bad_directives_fail_loudly(client, bad):
    _upload(client)
    r = client.post("/v1/audio/speech", json={"input": bad})
    assert r.status_code == 422, r.text


def test_text_in_ordinary_brackets_is_left_alone(client):
    _upload(client)
    client.post("/v1/audio/speech", json={"input": "[Applause] Thank you."})
    assert client.calls["texts"][-1] == "[Applause] Thank you."


def test_get_speech_for_play_media(client, v25):
    _upload(client)
    r = client.get("/v1/audio/speech", params={"input": "The door is open.",
                                               "emotion": "calm", "speed": "1.25"})
    assert r.status_code == 200 and r.headers["x-emotion"] == "calm"
    assert client.calls["kw"][-1]["duration_factor"] == 0.8


def test_get_speech_validates_like_post(client):
    _upload(client)
    assert client.get("/v1/audio/speech",
                      params={"input": "x", "emotion": "grumpy"}).status_code == 422


def test_a_voice_default_emotion_can_be_set_in_place(client):
    _upload(client)
    r = client.patch("/v1/voices/tester", json={"default_emotion": "calm"})
    assert r.status_code == 200
    assert client.post("/v1/audio/speech",
                       json={"input": "hello"}).headers["x-emotion"] == "calm"
    assert client.patch("/v1/voices/tester",
                        json={"default_emotion": "grumpy"}).status_code == 422


def test_a_voice_default_can_borrow_another_clips_delivery(client):
    _upload(client, name="tester")
    _upload(client, name="shouting")
    r = client.patch("/v1/voices/tester",
                     json={"default_emotion": "like:shouting", "default_emo_alpha": 0.7})
    assert r.status_code == 200
    assert r.json()["voice"]["default_emotion"] == "like:shouting"
    assert r.json()["voice"]["default_emo_alpha"] == 0.7
    # a request that names only the voice (as Home Assistant does) gets the delivery
    r = client.post("/v1/audio/speech", json={"input": "hello", "voice": "tester"})
    assert r.headers["x-emotion"] == "like:shouting"
    kw = client.calls["kw"][-1]
    assert kw["emo_audio_prompt"].endswith("shouting.wav") and kw["emo_alpha"] == 0.7
    assert client.calls["refs"][-1].endswith("tester.wav")        # timbre still tester's
    # the request's own settings still win
    client.post("/v1/audio/speech", json={"input": "hello there", "voice": "tester",
                                          "emo_alpha": 0.3})
    assert client.calls["kw"][-1]["emo_alpha"] == 0.3
    r = client.post("/v1/audio/speech", json={"input": "hi", "voice": "tester",
                                              "emotion": "calm"})
    assert r.headers["x-emotion"] == "calm" and client.calls["kw"][-1]["emo_alpha"] == 1.0
    # and the strength can be reset
    r = client.patch("/v1/voices/tester", json={"default_emo_alpha": None})
    assert "default_emo_alpha" not in r.json()["voice"]


def test_a_borrowed_delivery_must_exist_and_cannot_be_deleted_from_under_a_voice(client):
    _upload(client, name="tester")
    _upload(client, name="shouting")
    assert client.patch("/v1/voices/tester",
                        json={"default_emotion": "like:nobody"}).status_code == 404
    assert client.patch("/v1/voices/tester",
                        json={"default_emo_alpha": 1.5}).status_code == 422
    client.patch("/v1/voices/tester", json={"default_emotion": "like:shouting"})
    assert client.delete("/v1/voices/shouting").status_code == 409
    client.patch("/v1/voices/tester", json={"default_emotion": None})
    assert client.delete("/v1/voices/shouting").status_code == 200


def test_a_named_default_emotion_uses_the_default_strength(client):
    _upload(client)
    client.patch("/v1/voices/tester", json={"default_emotion": "angry", "default_emo_alpha": 0.4})
    r = client.post("/v1/audio/speech", json={"input": "hello"})
    assert r.headers["x-emotion"] == "angry" and client.calls["kw"][-1]["emo_alpha"] == 0.4


def test_a_voice_post_effect_is_set_in_place_and_keys_the_cache(client):
    _upload(client)
    before = client.post("/v1/audio/speech", json={"input": "hello there"})
    assert before.headers["x-cache"] == "miss"
    r = client.patch("/v1/voices/tester", json={"fx": "shimmer"})
    assert r.status_code == 200 and r.json()["voice"]["fx"] == "shimmer"
    assert r.json()["voice"].get("default_emotion") is None     # untouched
    after = client.post("/v1/audio/speech", json={"input": "hello there"})
    assert after.headers["x-cache"] == "miss"                    # its own cache entry
    assert after.content != before.content
    assert client.patch("/v1/voices/tester", json={"fx": None}).json()["voice"].get("fx") is None
    again = client.post("/v1/audio/speech", json={"input": "hello there"})
    assert again.headers["x-cache"] == "hit" and again.content == before.content


def test_post_effect_runs_on_every_piece_of_a_long_render(client):
    _upload(client)
    client.patch("/v1/voices/tester", json={"fx": "shimmer"})
    text = "\n\n".join(["This is a paragraph of a long briefing with several words."] * 3)
    r = client.post("/v1/audio/speech", json={"input": text, "stream": False})
    assert r.status_code == 200 and int(r.headers["x-pieces"]) > 1


def test_voice_patch_rejects_unknown_fx_and_empty_bodies(client):
    _upload(client)
    assert client.patch("/v1/voices/tester", json={"fx": "reverb"}).status_code == 422
    assert client.patch("/v1/voices/tester", json={}).status_code == 422


def test_emotion_is_read_ahead_once_per_piece(client, auto_default):
    _upload(client)
    client.post("/v1/audio/speech", json={"input": BRIEFING, "use_cache": False,
                                          "stream": False})
    assert client.calls["emo"] == client.calls["texts"]        # one reading per piece


def test_stream_release_covers_the_next_pieces_render():
    from indextts_api.app import _ready_to_release
    per_char = 0.08                        # ~12.5 chars a second of speech
    # 11.5 s in hand after one piece that rendered at RTF 1.2; the next piece is ~14.5 s
    # of audio and would take ~21 s: release now and the player waits. Hold.
    assert not _ready_to_release(11.5, [(11.5, 13.8)], [181, 194, 97], per_char)
    # two pieces (26 s) in hand: the third and fourth now arrive in time. Go.
    assert _ready_to_release(26.0, [(11.5, 13.8), (14.5, 18.3)], [194, 97], per_char)
    # rendering faster than real time (10 s of audio in 7 s): go after the first piece
    assert _ready_to_release(10.0, [(10.0, 7.0)], [60, 60], 0.1)
    # nothing left to render: always go
    assert _ready_to_release(0.5, [(0.5, 9.0)], [], per_char)


def test_render_model_separates_rate_from_overhead():
    from indextts_api.app import _render_model
    rate, fixed = _render_model([(1.35, 5.29), (15.53, 15.42), (7.78, 8.52)])
    # measured: 0.72 s of render per s of audio + 3.8 s per call
    assert 0.6 <= rate < 0.9 and 3.0 < fixed < 4.5



# ------------------------------------------------------------------- 2.0 (the default)

def test_the_default_is_indextts_2_with_no_emotion_conditioning(client):
    from indextts_api import config as C
    _upload(client)
    r = client.post("/v1/audio/speech", json={"input": "The back door is open."})
    assert C.VERSION == "2" and r.headers["x-emotion"] == "none"
    kw = client.calls["kw"][-1]
    assert not any(k in kw for k in ("use_emo_text", "emo_vector", "emo_audio_prompt"))


def test_a_phrase_cached_before_the_2_5_work_is_still_a_hit(client):
    """The renders rated excellent on 2026-11-17 are keyed on max_text_tokens_per_segment
    alone. Adding num_beams to every key had orphaned all of them."""
    from indextts_api import app as mod
    from indextts_api.app import _fingerprint
    _upload(client)
    v = mod.library.get("tester")
    old_key = mod.cache.key("tester", "The back door is open.",
                            {"max_text_tokens_per_segment": 120}, _fingerprint(v.wav))
    sr = 24000
    src = mod.C.OUT_DIR / "old.wav"
    sf.write(src, np.zeros(sr, np.float32), sr, subtype="PCM_16")
    mod.cache.put(old_key, src)
    r = client.post("/v1/audio/speech", json={"input": "The back door is open."})
    assert r.headers["x-cache"] == "hit" and client.calls["n"] == 0


def test_on_2_0_markup_is_reduced_to_the_word(client):
    _upload(client)
    client.post("/v1/audio/speech", json={"input": "Ask <Siobhan|SH IH0 . V AO1 N> about it."})
    assert client.calls["texts"][-1] == "Ask Siobhan about it."


def test_on_2_0_the_lexicon_is_not_applied(client):
    _upload(client)
    client.put("/v1/lexicon", json={"entries": {"Siobhan": "SH IH0 . V AO1 N"}})
    client.post("/v1/audio/speech", json={"input": "Siobhan is online."})
    assert client.calls["texts"][-1] == "Siobhan is online."


def test_on_2_0_speed_and_lang_are_dropped_not_sent(client):
    _upload(client)
    client.post("/v1/audio/speech", json={"input": "[tts: speed=1.3 lang=ES] Hola."})
    kw = client.calls["kw"][-1]
    assert "duration_factor" not in kw and "lang" not in kw
    assert client.calls["texts"][-1] == "Hola."


def test_on_2_0_emotion_directives_still_work(client):
    _upload(client)
    r = client.post("/v1/audio/speech", json={"input": "[tts: emotion=calm] Good night."})
    assert r.headers["x-emotion"] == "calm"
    assert client.calls["kw"][-1]["emo_vector"][-1] == 1.0


LONG = " ".join(["The kitchen light was left on and the porch door is still unlocked."] * 8)


def test_long_text_is_not_cached_unless_asked(client):
    _upload(client)
    assert len(LONG) > 400
    r = client.post("/v1/audio/speech", json={"input": LONG, "stream": False})
    assert r.status_code == 200 and r.headers["x-cache"] == "bypass"
    assert client.get("/v1/cache").json()["stats"]["entries"] == 0
    r = client.post("/v1/audio/speech", json={"input": LONG, "stream": False, "use_cache": True})
    assert r.headers["x-cache"] == "miss"
    e = client.get("/v1/cache").json()["entries"]
    assert len(e) == 1 and e[0]["text"] is None and e[0]["chars"] == len(LONG)
    assert client.post("/v1/audio/speech", json={"input": "Short one."}).headers["x-cache"] == "miss"
    assert client.delete("/v1/cache?min_chars=401").json()["cleared"] == 1
    assert [x["text"] for x in client.get("/v1/cache").json()["entries"]] == ["Short one."]


def test_prerender_runs_at_background_priority(client):
    _upload(client)
    r = client.post("/v1/prerender", json={"voice": "tester", "phrases": ["One.", "Two."]})
    assert r.json()["rendered"] == 2
    assert client.calls["bg"][-2:] == [True, True]
