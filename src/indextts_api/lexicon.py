"""Pronunciation fixes, applied as IndexTTS-2.5 markup.

IndexTTS-2.5 reads `<word|CMU PHONEMES>` inline: `<going|G OW1 . IH0 NG>` says "going"
with exactly those ARPAbet phonemes, syllables split by " . ". This module keeps a small
lexicon -- names and words the model gets wrong -- and marks them up in every
request, so nobody has to write markup in an HA template.

File format, one entry a line, `#` for comments:

    Siobhan  | SH IH0 . V AO1 N
    Niamh    | N IY1 V

Matching is whole-word and case-insensitive, never inside existing markup, and the word's
own spelling is kept (the model sees `<Siobhan|SH IH0 . V AO1 N>`). IndexTTS-2 has no markup,
so the lexicon is not applied there.
"""
from __future__ import annotations

import re
from pathlib import Path

_ENTRY = re.compile(r"^\s*([^#|][^|]*?)\s*\|\s*([A-Za-z0-9 .]+?)\s*$")
_PHONES = re.compile(r"^(?:[A-Z]{1,3}[0-2]?|\.)(?: (?:[A-Z]{1,3}[0-2]?|\.))*$")
_cache: dict[str, tuple[float, dict[str, str]]] = {}


class LexiconError(ValueError):
    pass


def parse(text: str) -> dict[str, str]:
    """Entries from lexicon text. Bad lines raise, naming the line, rather than being
    skipped -- a silently ignored fix is indistinguishable from one that did not work."""
    out: dict[str, str] = {}
    for n, line in enumerate(text.splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        m = _ENTRY.match(line)
        if not m:
            raise LexiconError(f"line {n}: expected 'word | PHONEMES', got {line!r}")
        word, phones = m.group(1).strip(), " ".join(m.group(2).upper().split())
        if not _PHONES.match(phones):
            raise LexiconError(f"line {n}: {phones!r} is not ARPAbet (e.g. 'SH IH0 . V AO1 N')")
        out[word] = phones
    return out


def render(entries: dict[str, str]) -> str:
    width = max((len(w) for w in entries), default=0)
    return "".join(f"{w.ljust(width)} | {p}\n" for w, p in sorted(entries.items(), key=lambda e: e[0].lower()))


def load(path: Path) -> dict[str, str]:
    """The lexicon file, re-read only when it changes. A missing file is an empty lexicon."""
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return {}
    hit = _cache.get(str(path))
    if hit and hit[0] == mtime:
        return hit[1]
    entries = parse(path.read_text(encoding="utf-8"))
    _cache[str(path)] = (mtime, entries)
    return entries


def save(path: Path, entries: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(render(entries), encoding="utf-8")
    tmp.replace(path)


_MARKUP = re.compile(r"<[^|<>\n]+\|[^<>\n]+>")


def strip(text: str) -> str:
    """`<word|PHONES>` -> `word`: for a model with no markup (IndexTTS-2), which would
    otherwise read the phonemes aloud."""
    return re.sub(r"<([^|<>\n]+)\|[^<>\n]+>", r"\1", text)


def apply(text: str, entries: dict[str, str]) -> tuple[str, list[str]]:
    """Mark up every lexicon word in `text`. Returns (text, words applied). Longer entries
    first, so "Niamh Rose" wins over "Niamh" when both exist."""
    if not entries:
        return text, []
    held: list[str] = []

    def hold(m: re.Match) -> str:
        held.append(m.group())
        return f"\x00{len(held) - 1}\x00"

    work = _MARKUP.sub(hold, text)
    applied: list[str] = []
    for word in sorted(entries, key=len, reverse=True):
        pat = re.compile(rf"(?<![\w\x00]){re.escape(word)}(?![\w\x00])", re.IGNORECASE)

        def mark(m: re.Match, phones=entries[word]) -> str:
            held.append(f"<{m.group()}|{phones}>")
            return f"\x00{len(held) - 1}\x00"

        work, n = pat.subn(mark, work)
        if n:
            applied.append(word)
    while "\x00" in work:
        work = re.sub(r"\x00(\d+)\x00", lambda m: held[int(m.group(1))], work)
    return work, applied
