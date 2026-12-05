"""Clip slots (docs/clip-slots.md), with the stub engine from test_api.py."""
import asyncio
import json
import logging
import time

import numpy as np
import pytest
import soundfile as sf

from test_api import _upload, client  # noqa: F401  (client is a fixture)

PARAS = ("The first paragraph is about the weather, which is mild and dry.\n\n"
         "The second paragraph covers the bins, which go out tonight.\n\n"
         "The third paragraph says goodnight to everybody in the house.")


def _wait(client, cid, want=("ready",), timeout=5.0):
    t = time.time() + timeout
    while time.time() < t:
        r = client.get(f"/v1/clips/{cid}")
        if r.status_code == 404 or r.json()["status"] in want:
            return r
        time.sleep(0.02)
    raise AssertionError(f"clip {cid} never reached {want}: {r.json()}")


@pytest.fixture
def slow(client, monkeypatch):
    """Make each stub synthesis take `slow.delay` seconds, so clips can be caught mid-render."""
    from indextts_api import app as mod
    fake = mod.engine.synthesise

    class S:
        delay = 0.25

    async def slow_synth(ref, text, out, kw, background=False):
        await asyncio.sleep(S.delay)
        return await fake(ref, text, out, kw, background=background)
    monkeypatch.setattr(mod.engine, "synthesise", slow_synth)
    return S


def test_lifecycle_and_range(client):
    _upload(client)
    r = client.post("/v1/clips", json={"input": PARAS, "label": "bedtime", "ttl_s": 600})
    assert r.status_code == 202
    b = r.json()
    assert b["status"] == "queued" and b["url"] == f"/v1/clips/{b['id']}.wav"
    assert len(b["id"]) >= 22 and b["label"] == "bedtime" and b["pieces"] == 3
    assert b["estimate"]["render_s"] > 0 and b["estimate"]["audio_s"] > 0
    st = _wait(client, b["id"]).json()
    assert st["pieces_done"] == 3 and st["audio_s"] > 0 and st["eta_s"] == 0
    assert st["synth_s"] > 0
    assert st["expires_at"] is not None
    w = client.get(b["url"])
    assert w.status_code == 200 and w.headers["content-type"] == "audio/wav"
    assert int(w.headers["content-length"]) == len(w.content) > 1000
    assert abs(float(w.headers["x-audio-seconds"]) - st["audio_s"]) < 0.01
    part = client.get(b["url"], headers={"Range": "bytes=0-99"})
    assert part.status_code == 206 and len(part.content) == 100
    assert client.head(b["url"]).status_code == 200
    assert client.calls["bg"][-3:] == [True, True, True]     # background by default


def test_clip_audio_matches_the_ordinary_render(client):
    """Same _prepare, piece loop and join as POST /v1/audio/speech."""
    _upload(client)
    cid = client.post("/v1/clips", json={"input": PARAS}).json()["id"]
    _wait(client, cid)
    clip = client.get(f"/v1/clips/{cid}.wav").content
    plain = client.post("/v1/audio/speech",
                        json={"input": PARAS, "stream": False, "use_cache": False}).content
    import io
    a, _ = sf.read(io.BytesIO(clip), dtype="int16")
    b, _ = sf.read(io.BytesIO(plain), dtype="int16")
    assert np.array_equal(a, b)


def test_too_early_then_ready(client, slow):
    _upload(client)
    cid = client.post("/v1/clips", json={"input": PARAS}).json()["id"]
    r = client.get(f"/v1/clips/{cid}.wav")
    assert r.status_code == 425 and int(r.headers["retry-after"]) >= 1
    _wait(client, cid)
    assert client.get(f"/v1/clips/{cid}.wav").status_code == 200


def test_delete_ttl_and_unknown_are_404(client):
    _upload(client)
    from indextts_api import app as mod
    a = client.post("/v1/clips", json={"input": "First clip."}).json()["id"]
    b = client.post("/v1/clips", json={"input": "Second clip."}).json()["id"]
    _wait(client, a), _wait(client, b)
    assert client.delete(f"/v1/clips/{a}").status_code == 204
    assert client.get(f"/v1/clips/{a}").status_code == 404
    assert client.get(f"/v1/clips/{a}.wav").status_code == 404
    assert client.delete(f"/v1/clips/{a}").status_code == 404
    mod.clips.clips[b].expires_at = time.time() - 1                # the TTL has passed
    assert client.get(f"/v1/clips/{b}.wav").status_code == 404
    assert not list(mod.clips.root.glob(f"{b}*"))
    assert client.get("/v1/clips/nonesuch").status_code == 404


def test_queue_full_is_429(client, slow, monkeypatch):
    from indextts_api import config as C
    monkeypatch.setattr(C, "CLIPS_MAX_QUEUED", 2)
    _upload(client)
    assert client.post("/v1/clips", json={"input": "One."}).status_code == 202
    assert client.post("/v1/clips", json={"input": "Two."}).status_code == 202
    r = client.post("/v1/clips", json={"input": "Three."})
    assert r.status_code == 429


def test_cancel_while_rendering_stops_after_the_current_piece(client, slow):
    from indextts_api import app as mod
    _upload(client)
    n0 = client.calls["n"]
    cid = client.post("/v1/clips", json={"input": PARAS}).json()["id"]
    _wait(client, cid, want=("rendering",))
    t = time.time() + 3
    while client.get(f"/v1/clips/{cid}").json()["pieces_done"] < 1 and time.time() < t:
        time.sleep(0.02)
    assert client.delete(f"/v1/clips/{cid}").status_code == 204
    time.sleep(3 * slow.delay)
    assert client.calls["n"] - n0 == 2              # the piece running at DELETE, no more
    assert client.get(f"/v1/clips/{cid}").status_code == 404
    assert not list(mod.clips.root.glob(f"{cid}*"))


def test_replaces_only_once_ready_and_not_on_failure(client, monkeypatch):
    from indextts_api import app as mod
    _upload(client)
    old = client.post("/v1/clips", json={"input": "Old version."}).json()["id"]
    _wait(client, old)
    new = client.post("/v1/clips", json={"input": "New version.", "replaces": old}).json()["id"]
    _wait(client, new)
    assert client.get(f"/v1/clips/{old}").status_code == 404
    assert client.get(f"/v1/clips/{new}.wav").status_code == 200

    async def broken(*a, **k):
        raise RuntimeError("GPU fell over")
    monkeypatch.setattr(mod.engine, "synthesise", broken)
    bad = client.post("/v1/clips", json={"input": "Newer version.", "replaces": new}).json()["id"]
    st = _wait(client, bad, want=("failed",)).json()
    assert "RuntimeError" in st["error"]
    assert client.get(f"/v1/clips/{bad}.wav").status_code == 404
    assert client.get(f"/v1/clips/{new}.wav").status_code == 200     # the old one stays


def test_duplicate_submit_returns_the_same_clip(client):
    _upload(client)
    first = client.post("/v1/clips", json={"input": PARAS, "label": "morning"})
    _wait(client, first.json()["id"])
    n = client.calls["n"]
    again = client.post("/v1/clips", json={"input": PARAS, "label": "morning"})
    assert again.status_code == 200 and again.json()["id"] == first.json()["id"]
    assert again.json()["status"] == "ready" and client.calls["n"] == n
    other = client.post("/v1/clips", json={"input": PARAS, "emotion": "calm"})
    assert other.status_code == 202 and other.json()["id"] != first.json()["id"]


def test_the_text_is_nowhere(client, caplog):
    """Not on disk, not in a log line, not in /v1/cache; and no phrase-cache entry."""
    from indextts_api import app as mod
    _upload(client)
    marker = "Quillizander"
    text = PARAS.replace("weather", marker)
    with caplog.at_level(logging.INFO, logger="indextts_api"):
        cid = client.post("/v1/clips", json={"input": text, "label": "morning"}).json()["id"]
        st = _wait(client, cid).json()
        client.get(f"/v1/clips/{cid}.wav")
        client.delete(f"/v1/clips/{cid}")
    assert st["status"] == "ready"
    logged = "\n".join(r.getMessage() for r in caplog.records)
    assert cid in logged and marker not in logged
    for p in mod.clips.root.rglob("*"):
        assert marker.encode() not in p.read_bytes(), p
    assert marker not in client.get("/v1/cache").text
    assert mod.cache.stats()["entries"] == 0
    meta_cid = client.post("/v1/clips", json={"input": text}).json()["id"]
    _wait(client, meta_cid)
    meta = json.loads((mod.clips.root / f"{meta_cid}.json").read_text())
    assert "input" not in meta and "text" not in meta and marker not in json.dumps(meta)


def test_clip_only_fields_and_rejects(client):
    _upload(client)
    for bad in ({"use_cache": False}, {"stream": True}, {"response_format": "wav"},
                {"label": "Not OK!"}, {"ttl_s": 5}, {"priority": "urgent"}, {"nonsense": 1}):
        r = client.post("/v1/clips", json={"input": "Hello.", **bad})
        assert r.status_code == 422, bad
    r = client.post("/v1/clips", json={"input": "[tts: emotion=calm] Hello there.",
                                       "priority": "normal"})
    assert r.status_code == 202 and r.json()["emotion"] == "calm"
    _wait(client, r.json()["id"])
    assert client.calls["bg"][-1] is False
    assert client.post("/v1/clips", json={"input": "Hi.", "voice": "nobody"}).status_code == 404


def test_clips_can_be_switched_off(client, monkeypatch):
    from indextts_api import config as C
    monkeypatch.setattr(C, "CLIPS", False)
    _upload(client)
    assert client.post("/v1/clips", json={"input": "Hello."}).status_code == 404


def test_health_reports_counts_and_render_model(client):
    _upload(client)
    cid = client.post("/v1/clips", json={"input": "Counting."}).json()["id"]
    _wait(client, cid)
    h = client.get("/health").json()
    assert h["clips"]["ready"] == 1 and h["clips"]["max_queued"] >= 1
    rm = h["render_model"]
    assert rm["per_call_s"] >= 0 and rm["per_audio_s"] > 0 and "tester" in rm["chars_per_audio_s"]


def test_restart_keeps_ready_and_fails_pending(tmp_path):
    from indextts_api.clips import Clip, ClipStore
    s = ClipStore(tmp_path, max_mb=8)
    s.start()
    ready = s.add(None, voice="v", emotion="none", key="k1", pieces=1, chars=5, ttl_s=600)
    ready.status, ready.ready_at, ready.expires_at = "ready", time.time(), time.time() + 600
    s.save(ready)
    sf.write(s.wav(ready.id), np.zeros(2400, np.float32), 24000, subtype="PCM_16")
    busy = s.add(None, voice="v", emotion="none", key="k2", pieces=3, chars=50, ttl_s=600)
    busy.status = "rendering"
    s.save(busy)
    s.part(busy.id).write_bytes(b"half")
    (tmp_path / "stray.part.wav").write_bytes(b"x")

    t = ClipStore(tmp_path, max_mb=8)
    r = t.start()
    assert r == {"kept": 2, "failed_by_restart": 1}
    assert t.get(ready.id).status == "ready" and t.wav(ready.id).exists()
    b = t.get(busy.id)
    assert b.status == "failed" and b.error == "service restarted"
    assert not t.part(busy.id).exists() and not (tmp_path / "stray.part.wav").exists()
    assert oct(tmp_path.stat().st_mode & 0o777) == "0o700"


def test_janitor_size_cap_takes_oldest_ready_only(tmp_path):
    from indextts_api.clips import ClipStore
    s = ClipStore(tmp_path, max_mb=1)
    s.start()
    ids = []
    for i in range(3):
        c = s.add(None, voice="v", emotion="none", key=f"k{i}", pieces=1, chars=5, ttl_s=600)
        c.status, c.ready_at = "ready", 1000.0 + i
        s.save(c)
        (tmp_path / f"{c.id}.wav").write_bytes(b"\0" * 600_000)
        ids.append(c.id)
    q = s.add(None, voice="v", emotion="none", key="kq", pieces=1, chars=5, ttl_s=600)
    r = s.janitor()
    assert r["evicted"] == 2
    assert s.get(ids[0]) is None and s.get(ids[1]) is None and s.get(ids[2]) is not None
    assert s.get(q.id).status == "queued"


def test_background_hands_the_lock_to_a_waiting_live_request():
    """The Engine's own lock logic: a background caller queued first still goes after a
    foreground caller that arrived while a piece was running."""
    from indextts_api.engine import Engine
    order = []

    async def main():
        e = Engine()
        await e.lock.acquire()                      # a piece is running

        async def bg():
            await e._acquire(True)
            order.append("bg")
            e.lock.release()

        async def fg():
            await e._acquire(False)
            order.append("fg")
            e.lock.release()
        b = asyncio.create_task(bg())
        await asyncio.sleep(0.01)                   # bg is queued on the lock first
        f = asyncio.create_task(fg())
        await asyncio.sleep(0.01)
        e.lock.release()                            # the piece ends
        await asyncio.wait_for(asyncio.gather(b, f), 2)
    asyncio.run(main())
    assert order == ["fg", "bg"]


def test_live_request_starts_within_one_piece(client, monkeypatch):
    """With the real Engine.synthesise (lock and priority), a live request issued while a
    5-piece clip renders is synthesised after at most the piece already running."""
    from indextts_api import app as mod
    from indextts_api.engine import Engine
    _upload(client)
    piece = 0.3
    log = []

    def blocking(ref, text, out, kw):
        log.append((time.time(), text))
        time.sleep(piece)
        sr = 24000
        t = np.arange(int(max(0.5, len(text) * 0.06) * sr)) / sr
        sf.write(out, (0.1 * np.sin(2 * np.pi * 150 * t)).astype(np.float32), sr,
                 subtype="PCM_16", format="WAV")
    monkeypatch.setattr(mod.engine, "synthesise", Engine.synthesise.__get__(mod.engine))
    monkeypatch.setattr(mod.engine, "_synth_blocking", blocking)
    monkeypatch.setattr(mod.engine, "lock", asyncio.Lock())
    mod.engine.fg_waiting = 0
    five = "\n\n".join(f"Paragraph number {i} of the long clip, with a few words." for i in range(5))
    cid = client.post("/v1/clips", json={"input": five}).json()["id"]
    _wait(client, cid, want=("rendering",))
    time.sleep(piece * 0.5)
    t0 = time.time()
    r = client.post("/v1/audio/speech", json={"input": "The door is open.", "use_cache": False})
    assert r.status_code == 200
    live_start = next(t for t, x in log if x == "The door is open.")
    assert live_start - t0 < piece * 1.5           # waited for one piece at most
    assert sum(1 for t, x in log if x != "The door is open." and t >= t0) >= 1   # clip continues
    _wait(client, cid, timeout=10)


def test_prerender_and_clip_take_turns(client, monkeypatch):
    """The 2026-11-20 starvation: a foreground prerender kept a background clip waiting for
    minutes. Both are background now, so on the real lock they alternate."""
    import threading
    from indextts_api import app as mod
    from indextts_api.engine import Engine
    _upload(client)
    order = []

    def blocking(ref, text, out, kw):
        order.append("pre" if text.startswith("Phrase") else "clip")
        time.sleep(0.1)
        sr = 24000
        t = np.arange(int(max(0.5, len(text) * 0.06) * sr)) / sr
        sf.write(out, (0.1 * np.sin(2 * np.pi * 150 * t)).astype(np.float32), sr,
                 subtype="PCM_16", format="WAV")
    monkeypatch.setattr(mod.engine, "synthesise", Engine.synthesise.__get__(mod.engine))
    monkeypatch.setattr(mod.engine, "_synth_blocking", blocking)
    monkeypatch.setattr(mod.engine, "lock", asyncio.Lock())
    mod.engine.fg_waiting = 0
    five = "\n\n".join(f"Paragraph number {i} of the long clip, with a few words." for i in range(5))
    cid = client.post("/v1/clips", json={"input": five}).json()["id"]
    _wait(client, cid, want=("rendering",))
    pre = threading.Thread(target=client.post, args=("/v1/prerender",),
                           kwargs={"json": {"voice": "tester",
                                            "phrases": [f"Phrase {i}." for i in range(6)]}})
    pre.start()
    _wait(client, cid, timeout=10)
    pre.join(10)
    first_pre = order.index("pre")
    last_pre = len(order) - 1 - order[::-1].index("pre")
    # Alternating looks like clip, pre, clip, pre, ...; starved, the clip renders nothing
    # until the prerender is done: clip, pre, pre, pre, pre, pre, pre, clip, clip, ...
    assert order[first_pre:last_pre].count("clip") >= 3, order
