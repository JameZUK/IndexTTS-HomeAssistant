"""Clip slots: one-off renders held under an unguessable ID, played later from a short URL.

The design is docs/clip-slots.md. What this module guarantees:

- **The text never reaches disk.** It lives only in the queued job, in memory. The metadata
  file holds status, timings, voice, label and the job's cache key (a hash of the text and
  every setting that shapes the audio, used to recognise a repeat submit) -- not the text.
- **A ready clip survives a restart**; a queued or rendering one cannot (its text is gone)
  and is reported `failed` / "service restarted" rather than vanishing into a 404.
- **Nothing lists the clips.** Only an ID's holder can see or fetch one.
"""
from __future__ import annotations

import json
import os
import secrets
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

FINISHED_KEEP_S = 3600       # how long a failed clip's status stays readable
PENDING = ("queued", "rendering")


def _iso(t: float | None) -> str | None:
    return None if t is None else time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t))


@dataclass
class Clip:
    id: str
    voice: str
    emotion: str
    key: str                 # the job's cache key: repeat-submit detection, never the text
    pieces: int
    chars: int
    ttl_s: int
    label: str | None = None
    priority: str = "background"
    replaces: str | None = None
    status: str = "queued"   # queued | rendering | ready | failed
    created: float = field(default_factory=time.time)
    started: float | None = None
    ready_at: float | None = None
    expires_at: float | None = None
    pieces_done: int = 0
    audio_s: float = 0.0
    synth_s: float = 0.0     # GPU time of its own pieces (wall time includes others')
    est_audio_s: float = 0.0
    est_render_s: float = 0.0
    eta_s: float = 0.0
    error: str | None = None
    # in memory only, never serialised
    job: Any = field(default=None, repr=False, compare=False)
    cancelled: bool = field(default=False, repr=False, compare=False)

    _MEMORY_ONLY = ("job", "cancelled")

    def meta(self) -> dict:
        d = asdict(self)
        for k in self._MEMORY_ONLY:
            d.pop(k, None)
        return d

    def public(self) -> dict:
        return {"id": self.id, "label": self.label, "voice": self.voice,
                "emotion": self.emotion, "status": self.status, "priority": self.priority,
                "pieces_done": self.pieces_done, "pieces": self.pieces,
                "audio_s": round(self.audio_s, 2), "synth_s": round(self.synth_s, 2),
                "created": _iso(self.created), "started": _iso(self.started),
                "ready_at": _iso(self.ready_at), "expires_at": _iso(self.expires_at),
                "eta_s": round(self.eta_s) if self.status in PENDING else 0,
                "error": self.error}


class ClipStore:
    def __init__(self, root: Path, max_mb: int):
        self.root = Path(root)
        self.max_bytes = max_mb * 1024 * 1024
        self.clips: dict[str, Clip] = {}
        self.order: list[str] = []       # FIFO of queued IDs

    # ---------------------------------------------------------------- files
    def wav(self, cid: str) -> Path:
        return self.root / f"{cid}.wav"

    def part(self, cid: str) -> Path:
        return self.root / f"{cid}.part.wav"

    def _meta_path(self, cid: str) -> Path:
        return self.root / f"{cid}.json"

    def save(self, c: Clip) -> None:
        if c.id not in self.clips:           # deleted meanwhile: do not resurrect it
            return
        tmp = self.root / f".{c.id}.json.tmp"
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump(c.meta(), f)
        tmp.replace(self._meta_path(c.id))

    def _remove_files(self, cid: str) -> None:
        for p in (self.wav(cid), self.part(cid), self._meta_path(cid)):
            p.unlink(missing_ok=True)

    # ---------------------------------------------------------------- lifecycle
    def start(self) -> dict:
        """Create the directory (0700) and reload what a previous run left. Returns counts."""
        self.root.mkdir(parents=True, exist_ok=True)
        os.chmod(self.root, 0o700)
        self.clips, self.order = {}, []
        kept = failed = 0
        for mp in sorted(self.root.glob("*.json")):
            try:
                d = json.loads(mp.read_text())
                c = Clip(**{k: v for k, v in d.items() if k in Clip.__dataclass_fields__})
            except Exception:
                mp.unlink(missing_ok=True)
                continue
            self.part(c.id).unlink(missing_ok=True)
            if c.status in PENDING:
                c.status, c.error, c.eta_s = "failed", "service restarted", 0.0
                c.expires_at = time.time() + FINISHED_KEEP_S
                failed += 1
            elif c.status == "ready" and not self.wav(c.id).exists():
                mp.unlink(missing_ok=True)
                continue
            self.clips[c.id] = c
            self.save(c)
            kept += 1
        self.janitor()
        return {"kept": kept, "failed_by_restart": failed}

    def add(self, job: Any, **fields) -> Clip:
        cid = secrets.token_urlsafe(16)          # 128 bits
        c = Clip(id=cid, job=job, **fields)
        self.clips[cid] = c
        self.order.append(cid)
        self.save(c)
        return c

    def next_queued(self) -> Clip | None:
        while self.order:
            c = self.clips.get(self.order.pop(0))
            if c is not None and c.status == "queued" and not c.cancelled:
                return c
        return None

    def get(self, cid: str) -> Clip | None:
        c = self.clips.get(cid)
        if c is not None and c.expires_at is not None and c.expires_at <= time.time():
            self.delete(cid)
            return None
        return c

    def find_duplicate(self, key: str) -> Clip | None:
        for c in self.clips.values():
            if c.key == key and (c.status in PENDING or c.status == "ready") and not c.cancelled:
                if self.get(c.id) is not None:
                    return c
        return None

    def delete(self, cid: str) -> bool:
        """Delete a clip, cancelling it if it is queued or rendering. A rendering clip
        stops after its current piece; the worker sees `cancelled` and discards it."""
        c = self.clips.pop(cid, None)
        if c is None:
            return False
        c.cancelled = True
        c.job = None             # a rendering clip's worker holds its own reference
        if cid in self.order:
            self.order.remove(cid)
        self._remove_files(cid)
        return True

    def pending(self) -> list[Clip]:
        return [c for c in self.clips.values() if c.status in PENDING]

    def janitor(self) -> dict:
        """Expired clips, orphaned files, then the size cap (oldest ready first; never a
        queued or rendering clip)."""
        now = time.time()
        expired = sum(1 for cid, c in list(self.clips.items())
                      if c.expires_at is not None and c.expires_at <= now and self.delete(cid))
        rendering = {c.id for c in self.clips.values() if c.status == "rendering"}
        orphans = 0
        for p in self.root.glob("*"):
            cid = p.name.split(".")[0]
            if p.name.endswith(".part.wav"):
                if cid not in rendering:
                    p.unlink(missing_ok=True)
                    orphans += 1
            elif p.suffix in (".wav", ".json") and cid not in self.clips:
                p.unlink(missing_ok=True)
                orphans += 1
            elif p.name.startswith(".") and p.name.endswith(".tmp") and now - p.stat().st_mtime > 60:
                p.unlink(missing_ok=True)
        ready = sorted((c for c in self.clips.values() if c.status == "ready"),
                       key=lambda c: c.ready_at or 0)
        total = sum(self.wav(c.id).stat().st_size for c in ready if self.wav(c.id).exists())
        evicted = 0
        while total > self.max_bytes and ready:
            c = ready.pop(0)
            if self.wav(c.id).exists():
                total -= self.wav(c.id).stat().st_size
            self.delete(c.id)
            evicted += 1
        return {"expired": expired, "orphans": orphans, "evicted": evicted}

    def stats(self) -> dict:
        n = {s: 0 for s in ("queued", "rendering", "ready", "failed")}
        for c in self.clips.values():
            n[c.status] = n.get(c.status, 0) + 1
        size = sum(p.stat().st_size for p in self.root.glob("*.wav")) if self.root.exists() else 0
        return {**n, "bytes": size, "dir": str(self.root)}
