"""The voice library: upload a sample, get a reusable named voice.

There is no training step. IndexTTS-2 is zero-shot: it derives a speaker embedding from
the reference clip at inference time. What makes voices *consistent* is therefore not
training but ingest discipline -- every reference normalised to the same level, rate and
trim, with a quality verdict attached so a bad sample is caught at upload.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import audio as A
from . import config as C
from . import fx as FX

NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,47}$")


class VoiceError(Exception):
    """Raised with a message intended for the caller."""

    def __init__(self, message: str, status: int = 422):
        super().__init__(message)
        self.message, self.status = message, status


def check_name(name: str | None) -> str:
    name = (name or "").strip().lower()
    # The pattern admits no '.' or '/', so this also forecloses path traversal.
    if not NAME_RE.match(name):
        raise VoiceError("voice name must be 1-48 characters of a-z, 0-9, '_' or '-', "
                         "beginning with a letter or digit")
    return name


@dataclass
class Voice:
    name: str
    wav: Path
    meta: Path

    @property
    def exists(self) -> bool:
        return self.wav.exists()

    def read_meta(self) -> dict:
        try:
            return json.loads(self.meta.read_text())
        except Exception:
            return {}


class VoiceLibrary:
    def __init__(self, root: Path | None = None):
        self.root = Path(root or C.VOICE_DIR)
        self.root.mkdir(parents=True, exist_ok=True)

    def path(self, name: str) -> Voice:
        name = check_name(name)
        return Voice(name, self.root / f"{name}.wav", self.root / f"{name}.json")

    def list(self) -> list[dict]:
        out = []
        for meta in sorted(self.root.glob("*.json")):
            try:
                d = json.loads(meta.read_text())
            except Exception:
                continue
            d["exists"] = (self.root / f"{meta.stem}.wav").exists()
            out.append(d)
        return out

    def names(self) -> list[str]:
        return [v["name"] for v in self.list() if v.get("exists")]

    def get(self, name: str) -> Voice:
        v = self.path(name)
        if not v.exists:
            raise VoiceError(f"no voice '{v.name}'; stored: {self.names()}", status=404)
        return v

    def set_default_emotion(self, name: str, emotion: str | None) -> dict:
        """Change a stored voice's default emotion without re-uploading it. Leaves the
        reference file alone, so its cached phrases stay valid for other emotions.

        `like:<voice>` makes another stored clip's *delivery* the default (its timbre is
        not used), for a voice that should always sound like one particular line."""
        allowed = [*C.EMOTIONS, "auto", "none", "like:<voice>"]
        if emotion is not None and emotion.startswith("like:"):
            emotion = f"like:{self.get(emotion[5:]).name}"     # 404 if there is no such clip
        elif emotion is not None and emotion not in allowed:
            raise VoiceError(f"default_emotion must be one of {allowed} or null")
        v = self.get(name)
        meta = v.read_meta()
        meta["default_emotion"] = emotion
        self._write_meta(v, meta)
        return meta

    def set_default_emo_alpha(self, name: str, alpha: float | None) -> dict:
        """How strongly the voice's default emotion is applied when a request does not
        set emo_alpha itself; null goes back to the request default (1.0)."""
        v = self.get(name)
        meta = v.read_meta()
        if alpha is None:
            meta.pop("default_emo_alpha", None)
        else:
            meta["default_emo_alpha"] = float(alpha)
        self._write_meta(v, meta)
        return meta

    def borrowers(self, name: str) -> list[str]:
        """Voices whose default delivery is borrowed from `name`."""
        return [d["name"] for d in self.list()
                if d.get("default_emotion") == f"like:{name}" and d.get("name") != name]

    @staticmethod
    def _write_meta(v: "Voice", meta: dict) -> None:
        tmp = v.meta.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(meta, indent=2))
        tmp.replace(v.meta)

    def set_fx(self, name: str, fx: str | None) -> dict:
        """Give a stored voice a post-effect (fx.PRESETS), or none. Cached phrases stay
        valid: the effect is part of the cache key, so each setting has its own."""
        if fx is not None and fx not in FX.PRESETS:
            raise VoiceError(f"fx must be one of {sorted(FX.PRESETS)} or null")
        v = self.get(name)
        meta = v.read_meta()
        if fx is None:
            meta.pop("fx", None)
        else:
            meta["fx"] = fx
        tmp = v.meta.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(meta, indent=2))
        tmp.replace(v.meta)
        return meta

    def delete(self, name: str) -> None:
        v = self.get(name)
        if users := self.borrowers(v.name):
            raise VoiceError(f"'{v.name}' is the default delivery of {users}; change their "
                             "default_emotion first", status=409)
        v.wav.unlink()
        v.meta.unlink(missing_ok=True)

    def analyse_file(self, src: Path, start: float = 0.0,
                     duration: float | None = None) -> tuple[np.ndarray, int, A.Analysis]:
        """Decode, trim to the requested window, and report on it. No side effects."""
        raw, sr = A.decode(src)
        if len(raw) == 0:
            raise VoiceError("the upload decoded to no audio")
        if start or duration is not None:
            a = int(max(0.0, start) * sr)
            if a >= len(raw):
                raise VoiceError(f"start={start}s is past the end of a "
                                 f"{len(raw)/sr:.1f}s clip")
            b = len(raw) if duration is None else min(len(raw), a + int(duration * sr))
            raw = raw[a:b]
        return raw, sr, A.analyse(raw, sr)

    def add(self, src: Path, name: str, *, original_filename: str | None = None,
            start: float = 0.0, duration: float | None = None,
            default_emotion: str | None = None, overwrite: bool = False,
            normalise: bool = True, accept_warnings: bool = True,
            auto_trim: bool = True, target_s: float | None = None) -> dict:
        v = self.path(name)
        if v.exists and not overwrite:
            raise VoiceError(f"voice '{v.name}' already exists; pass overwrite=true "
                             f"to replace it", status=409)
        allowed = [*C.EMOTIONS, "auto", "none"]   # auto = from the text; none = the clip's own
        if default_emotion is not None and default_emotion not in allowed:
            raise VoiceError(f"default_emotion must be one of {allowed}")

        raw, sr, before = self.analyse_file(src, start, duration)

        # Automatic window selection, unless an explicit start/duration was given: a long
        # clip is cut down to its best few seconds rather than cloned whole.
        window: dict | None = None
        if auto_trim and not start and duration is None:
            a, b, window = A.auto_window(raw, sr, target_s)
            if (a, b) != (0, len(raw)):
                raw = raw[a:b]
                before = A.analyse(raw, sr)

        if before.verdict == "reject":
            raise VoiceError("reference rejected: " + " ".join(before.notes))
        if before.verdict == "warn" and not accept_warnings:
            raise VoiceError("reference has warnings and accept_warnings=false: "
                             + " ".join(before.notes))

        if normalise:
            out, out_sr, steps = A.normalise(raw, sr)
            after = A.analyse(out, out_sr)
        else:
            out, out_sr, steps = raw, sr, {"normalised": False}
            after = before

        A.write_wav(v.wav, out, out_sr)
        record = {
            "name": v.name,
            "original_filename": original_filename or src.name,
            "seconds": after.seconds,
            "sample_rate": out_sr,
            "default_emotion": default_emotion,
            "trimmed_from": ({"start": start, "duration": duration}
                             if (start or duration is not None) else None),
            "auto_trim": window,
            "normalisation": steps,
            "analysis": after.as_dict(),
            "analysis_before_normalisation": before.as_dict(),
            "verdict": before.verdict,
            "guidance": before.notes,
            "uploaded": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        tmp = v.meta.with_suffix(".json.part")
        tmp.write_text(json.dumps(record, indent=2))
        tmp.replace(v.meta)                       # atomic: never a half-written record
        return record
