"""Phrase cache: the single biggest win for Home Assistant announcements.

Synthesis costs ~6 s on this hardware, but household announcements are overwhelmingly
repeats of the same handful of sentences. Keyed on everything that affects the audio, a
repeat is served from disk in milliseconds instead.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import time
from pathlib import Path

from . import config as C


class PhraseCache:
    def __init__(self, root: Path | None = None, max_mb: int | None = None):
        self.root = Path(root or C.CACHE_DIR)
        self.max_bytes = (max_mb if max_mb is not None else C.CACHE_MAX_MB) * 1024 * 1024
        self.root.mkdir(parents=True, exist_ok=True)
        self.hits = self.misses = 0

    @staticmethod
    def key(voice: str, text: str, params: dict, voice_fingerprint: str = "") -> str:
        """Hash every input that changes the audio.

        voice_fingerprint is the reference file's mtime+size, so re-uploading a voice
        under the same name invalidates its cached phrases instead of serving stale audio
        in the old voice.
        """
        payload = json.dumps(
            {"voice": voice, "text": text, "fp": voice_fingerprint,
             "params": {k: params[k] for k in sorted(params)}},
            sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()[:32]

    def path(self, key: str) -> Path:
        return self.root / f"{key}.wav"

    def get(self, key: str) -> Path | None:
        p = self.path(key)
        if p.exists() and p.stat().st_size > 0:
            self.hits += 1
            p.touch()                # mtime doubles as the LRU timestamp
            return p
        self.misses += 1
        return None

    def put(self, key: str, src: Path | str) -> Path:
        dst = self.path(key)
        tmp = dst.with_suffix(".wav.part")
        shutil.copyfile(src, tmp)
        tmp.replace(dst)             # atomic, so a reader never sees a partial file
        self.evict()
        return dst

    def evict(self) -> int:
        """Drop least-recently-used entries until under the size cap."""
        files = sorted(self.root.glob("*.wav"), key=lambda p: p.stat().st_mtime)
        total = sum(p.stat().st_size for p in files)
        removed = 0
        while total > self.max_bytes and files:
            victim = files.pop(0)
            total -= victim.stat().st_size
            victim.unlink(missing_ok=True)
            removed += 1
        return removed

    def clear(self, voice: str | None = None, min_chars: int | None = None) -> int:
        """Clear everything, or only the entries matching a voice and/or a minimum text
        length, via their sidecar index (an entry with no readable index is kept)."""
        n = 0
        for p in list(self.root.glob("*.wav")):
            idx = p.with_suffix(".json")
            if voice is not None or min_chars is not None:
                try:
                    d = json.loads(idx.read_text())
                except Exception:
                    continue
                if voice is not None and d.get("voice") != voice:
                    continue
                if min_chars is not None and len(d.get("text") or "") < min_chars:
                    continue
            p.unlink(missing_ok=True)
            idx.unlink(missing_ok=True)
            n += 1
        return n

    def index(self, key: str, voice: str, text: str, params: dict) -> None:
        """Record what a key was, so it can be listed and selectively cleared."""
        self.path(key).with_suffix(".json").write_text(json.dumps(
            {"voice": voice, "text": text, "params": params,
             "created": time.strftime("%Y-%m-%dT%H:%M:%S")}, indent=2))

    def stats(self) -> dict:
        files = list(self.root.glob("*.wav"))
        return {
            "entries": len(files),
            "bytes": sum(p.stat().st_size for p in files),
            "max_bytes": self.max_bytes,
            "hits": self.hits,
            "misses": self.misses,
        }

    def entries(self, max_chars: int | None = None) -> list[dict]:
        """Every entry. Text longer than `max_chars` is left out (`text: null`), with its
        length in `chars`."""
        out = []
        for idx in sorted(self.root.glob("*.json")):
            try:
                d = json.loads(idx.read_text())
            except Exception:
                continue
            wav = idx.with_suffix(".wav")
            if wav.exists():
                text = d.get("text") or ""
                d["key"], d["bytes"], d["chars"] = idx.stem, wav.stat().st_size, len(text)
                if max_chars is not None and len(text) > max_chars:
                    d["text"], d["text_hidden"] = None, True
                    d.get("params", {}).pop("emo_text", None)
                out.append(d)
        return out
