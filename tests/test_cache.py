"""Phrase cache: correctness of the key, and that re-uploading a voice invalidates it."""
from indextts_api.cache import PhraseCache


def _wav(tmp_path, name, size=2048):
    p = tmp_path / name
    p.write_bytes(b"RIFF" + b"\0" * size)
    return p


def test_key_is_stable_and_order_independent():
    a = PhraseCache.key("v", "hello", {"emo_alpha": 1.0, "emo_vector": [0] * 8}, "fp")
    b = PhraseCache.key("v", "hello", {"emo_vector": [0] * 8, "emo_alpha": 1.0}, "fp")
    assert a == b


def test_key_changes_with_every_meaningful_input():
    base = dict(voice="v", text="hello", params={"emo_alpha": 1.0},
                voice_fingerprint="fp")
    k = PhraseCache.key(**base)
    assert k != PhraseCache.key(**{**base, "voice": "w"})
    assert k != PhraseCache.key(**{**base, "text": "hello."})
    assert k != PhraseCache.key(**{**base, "params": {"emo_alpha": 0.5}})
    # the fingerprint is what stops a re-uploaded voice serving the old audio
    assert k != PhraseCache.key(**{**base, "voice_fingerprint": "fp2"})


def test_put_then_get(tmp_path):
    c = PhraseCache(tmp_path / "c", max_mb=10)
    assert c.get("k1") is None and c.misses == 1
    c.put("k1", _wav(tmp_path, "a.wav"))
    assert c.get("k1") is not None and c.hits == 1


def test_put_is_atomic(tmp_path):
    c = PhraseCache(tmp_path / "c", max_mb=10)
    c.put("k1", _wav(tmp_path, "a.wav"))
    assert not list((tmp_path / "c").glob("*.part"))


def test_eviction_respects_the_size_cap(tmp_path):
    c = PhraseCache(tmp_path / "c", max_mb=0)          # cap of zero: evict everything
    c.put("k1", _wav(tmp_path, "a.wav"))
    assert c.get("k1") is None


def test_eviction_removes_least_recently_used_first(tmp_path):
    """Fill with a generous cap, stamp distinct mtimes, then tighten and evict -- doing
    it this way avoids put() evicting the very files the test is still stamping."""
    import os
    import time
    c = PhraseCache(tmp_path / "d", max_mb=100)
    now = time.time()
    for i in range(4):
        c.put(f"key{i}", _wav(tmp_path, f"b{i}.wav", size=400 * 1024))
        os.utime(c.path(f"key{i}"), (now + i, now + i))

    c.max_bytes = 1024 * 1024                          # now only ~2 of 4 fit
    c.evict()
    assert c.stats()["bytes"] <= c.max_bytes
    assert c.get("key0") is None                       # oldest went first
    assert c.get("key3") is not None                   # newest survived


def test_clear_by_voice_leaves_others(tmp_path):
    c = PhraseCache(tmp_path / "c", max_mb=10)
    for key, voice in (("k1", "alice"), ("k2", "alice"), ("k3", "bob")):
        c.put(key, _wav(tmp_path, f"{key}.wav"))
        c.index(key, voice, "hello", {})
    assert c.clear(voice="alice") == 2
    assert c.get("k3") is not None


def test_entries_lists_what_was_indexed(tmp_path):
    c = PhraseCache(tmp_path / "c", max_mb=10)
    c.put("k1", _wav(tmp_path, "a.wav"))
    c.index("k1", "alice", "the door is open", {"emo_alpha": 1.0})
    e = c.entries()
    assert len(e) == 1 and e[0]["voice"] == "alice"
    assert e[0]["text"] == "the door is open"


def test_long_text_is_listed_without_it_and_can_be_purged(tmp_path):
    from indextts_api.cache import PhraseCache
    c = PhraseCache(tmp_path, max_mb=8)
    for k, text in (("a" * 32, "Short phrase."), ("b" * 32, "Long " * 100)):
        src = tmp_path / "src.wav"
        src.write_bytes(b"RIFF" + b"\0" * 100)
        c.put(k, src)
        c.index(k, "v", text, {"emo_text": text})
    listed = {e["key"]: e for e in c.entries(max_chars=400)}
    assert listed["a" * 32]["text"] == "Short phrase."
    assert listed["b" * 32]["text"] is None and listed["b" * 32]["chars"] == 500
    assert "emo_text" not in listed["b" * 32]["params"]
    assert c.clear(min_chars=401) == 1
    assert [e["key"] for e in c.entries()] == ["a" * 32]
