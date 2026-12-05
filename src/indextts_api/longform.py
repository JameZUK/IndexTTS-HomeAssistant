"""Long-form synthesis: cut where a speaker would pause, join so it sounds like one take.

IndexTTS-2 generates long text as independent pieces of at most
`max_text_tokens_per_segment` tokens and glues them with a fixed 200 ms of digital zeros.
Measured on a 46 s briefing (2026-11-20), that produces three faults:

1. **It cuts mid-sentence.** Every comma is a candidate cut and the pieces are packed
   greedily to the budget, so both cuts in the sample landed at a comma inside a sentence
   (`...booked for ten thirty,` | `and the engineer...`). Each piece is a separate
   utterance, so the first half ends with sentence-final falling pitch and the second
   restarts cold: +3 dB and +6 to +11 semitones across each seam.
2. **For a voice with a noisy reference, the gap is a dropout.** The model reproduces its
   reference's background almost to the decibel: one voice's reference sits at
   -33.4 dBFS between phrases and its renders pause at -33.5, while three clean voices
   (references -73 to -87) pause at -80 to -90. On the noisy voice, 200 ms of exact
   zeros inside that bed is the room switching off and on -- the "separate clip" sound.
   On the clean voices zeros are inaudible and the fault is the cut, not the gap. Either
   way the fixed gap was the longest pause in the render: the model's own sentence pauses
   are 130-160 ms.
3. **Paragraphs are ignored.** Blank lines are normalised away, so a new topic gets no
   more pause than a comma.

This module replaces that cutting and joining. Text is split into paragraphs, then
sentences; whole sentences are packed up to the budget, and a paragraph always ends a
piece. A sentence is only cut internally if it is over budget on its own, and then at the
clause boundary nearest its middle. Pieces are level-matched and joined with a pause sized
to the kind of break, filled with the voice's own room tone and crossfaded.

Everything here is numpy and text: no model, so it is tested without a GPU.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable

import numpy as np

# Bump when the planning or joining changes audibly, so cached long renders are redone.
VERSION = 1

# Room tone inserted after each kind of break, in ms. The heard gap is this PLUS the
# model's own slow-down at the end of the piece: 500 ms inserted at a paragraph measured
# 580-770 ms, against the model's own sentence pauses of median 229 / max ~490 ms
# (2026-11-20). These put each kind of join just above the model's own
# pauses, so no join stands out as the longest gap. "clause" is used only when a single
# sentence is over budget on its own. Overridable: INDEXTTS_PAUSE_MS.
DEFAULT_PAUSES_MS = {"clause": 60, "sentence": 120, "paragraph": 350, "end": 0}

_ABBREVIATIONS = {
    "mr", "mrs", "ms", "dr", "prof", "st", "sr", "jr", "vs", "etc", "e.g", "i.e", "no",
    "approx", "mt", "ft", "dept", "est", "fig", "inc", "ltd", "co", "rd", "ave",
}
_SENTENCE_END = re.compile(r"[.!?…]+[\"'’”)\]]*(?=\s+|$)")
# Clause boundaries, strongest first. A dash only counts with space around it, so
# "mid-afternoon" is never a cut point.
_CLAUSE_MARKS = [re.compile(r"[;:](?=\s)"), re.compile(r"\s[—–-]\s"),
                 re.compile(r",(?=\s)")]


@dataclass(frozen=True)
class Piece:
    text: str
    pause: str          # kind of break after this piece: clause | sentence | paragraph | end
    para: int = 0       # which paragraph it came from, for per-paragraph directives


# ------------------------------------------------------------------------------ planning

def split_paragraphs(text: str) -> list[str]:
    return [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]


def split_sentences(paragraph: str) -> list[str]:
    """Sentences in a paragraph. A single newline also ends a sentence, because templated
    text (one fact per line) has no punctuation there and would otherwise run on."""
    out: list[str] = []
    for line in [ln.strip() for ln in paragraph.split("\n") if ln.strip()]:
        start = 0
        for m in _SENTENCE_END.finditer(line):
            end = m.end()
            before = line[start:m.start()].split()
            word = before[-1].lower().rstrip(".") if before else ""
            # "Dr." / "e.g." / an initial like "J." are not sentence ends.
            if m.group().startswith(".") and len(m.group().rstrip("\"'’”)]")) == 1:
                if word in _ABBREVIATIONS or (len(word) == 1 and word.isalpha()):
                    continue
            s = line[start:end].strip()
            if s:
                out.append(s)
            start = end
        tail = line[start:].strip()
        if tail:
            # A bare line with no terminal punctuation: end it, so the model closes it.
            out.append(tail if re.search(r"[.!?…][\"'’”)\]]*$", tail) else tail + ".")
    return out


def _split_long(sentence: str, count: Callable[[str], int], budget: int) -> list[str]:
    """Cut an over-budget sentence at the clause boundary nearest its middle, recursively."""
    if count(sentence) <= budget:
        return [sentence]
    mid = len(sentence) / 2
    for mark in _CLAUSE_MARKS:
        cuts = [m.end() for m in mark.finditer(sentence) if 0 < m.end() < len(sentence)]
        if cuts:
            cut = min(cuts, key=lambda c: abs(c - mid))
            break
    else:
        spaces = [m.start() for m in re.finditer(r"\s", sentence)]
        if not spaces:
            return [sentence]       # one enormous "word"; nothing sensible to do
        cut = min(spaces, key=lambda c: abs(c - mid))
    left, right = sentence[:cut].strip(), sentence[cut:].strip()
    if not left or not right:
        return [sentence]
    return _split_long(left, count, budget) + _split_long(right, count, budget)


def plan(text: str, count: Callable[[str], int], budget: int = 120) -> list[Piece]:
    """Pieces to synthesise one at a time. Each is at most `budget` tokens by `count`
    (which must be the model's own tokenizer, or IndexTTS will re-split the piece at a
    comma and bring the original fault back).

    The real tokenizer costs ~32 ms a call (its text normaliser), and counting every
    candidate join took 1.9 s on an 850-character briefing. So each sentence is counted
    once, a candidate piece is costed as the sum of its sentences plus one token per join
    for slack, and each finished piece is checked exactly once."""
    memo: dict[str, int] = {}
    # Pronunciation markup (<word|G OW1 . IH0 NG>) contains full stops and spaces, so it
    # is masked while splitting and restored in every piece; counting sees the real text.
    text, spans = _mask(text)

    def cnt(s: str) -> int:
        if s not in memo:
            memo[s] = count(_unmask(s, spans))
        return memo[s]

    pieces = _plan_masked(text, cnt, budget)
    return [Piece(_unmask(p.text, spans), p.pause, p.para) for p in pieces]


_MARKUP = re.compile(r"<[^|<>\n]+\|[^<>\n]+>")


def _mask(text: str) -> tuple[str, list[str]]:
    spans: list[str] = []

    def keep(m: re.Match) -> str:
        spans.append(m.group())
        return f"\x00{len(spans) - 1}\x00"
    return _MARKUP.sub(keep, text), spans


def _unmask(text: str, spans: list[str]) -> str:
    return re.sub(r"\x00(\d+)\x00", lambda m: spans[int(m.group(1))], text) if spans else text


def _plan_masked(text: str, cnt: Callable[[str], int], budget: int) -> list[Piece]:
    pieces: list[Piece] = []
    paragraphs = split_paragraphs(text)
    for pi, para in enumerate(paragraphs):
        units: list[tuple[str, str, int]] = []      # (text, kind of break after it, tokens)
        for sentence in split_sentences(para):
            parts = _split_long(sentence, cnt, budget)
            kinds = ["clause"] * (len(parts) - 1) + ["sentence"]
            units += [(p, k, cnt(p)) for p, k in zip(parts, kinds)]
        groups: list[list[tuple[str, str, int]]] = []
        current: list[tuple[str, str, int]] = []
        for u in units:
            est = sum(c for _, _, c in current) + u[2] + len(current)
            if current and est > budget:
                groups.append(current)
                current = []
            current.append(u)
        if current:
            groups.append(current)
        last_para = pi == len(paragraphs) - 1
        for gi, g in enumerate(groups):
            # Verify the estimate. If joining ever costs more than the slack allows,
            # fall back to one piece per unit rather than hand IndexTTS an over-budget piece.
            joined = " ".join(t for t, _, _ in g)
            members = [g] if len(g) == 1 or cnt(joined) <= budget else [[u] for u in g]
            for mi, m in enumerate(members):
                final = gi == len(groups) - 1 and mi == len(members) - 1
                kind = ("end" if last_para else "paragraph") if final else m[-1][1]
                pieces.append(Piece(" ".join(t for t, _, _ in m), kind, pi))
    if pieces and pieces[-1].pause != "end":
        pieces[-1] = Piece(pieces[-1].text, "end", pieces[-1].para)
    return pieces


# ------------------------------------------------------------------------------- joining

def _frames_db(x: np.ndarray, hop: int) -> np.ndarray:
    n = len(x) // hop
    if n == 0:
        return np.full(1, -120.0)
    f = x[: n * hop].reshape(n, hop)
    return 20 * np.log10(np.sqrt((f ** 2).mean(axis=1)) + 1e-12)


def speech_level_db(x: np.ndarray, sr: int) -> float:
    """Loudness of the voiced part: power mean of 10 ms frames within 25 dB of the
    loudest, so pauses and room tone do not drag it down."""
    db = _frames_db(x, max(1, sr // 100))
    v = db[db > db.max() - 25]
    return float(10 * np.log10(np.mean(10 ** (v / 10)))) if len(v) else -120.0


def match_levels(wavs: list[np.ndarray], sr: int, max_gain_db: float = 4.0) -> list[np.ndarray]:
    """Bring every piece to the median speech level, within +/- max_gain_db. Whole-piece
    level only: the natural fall at the end of a sentence is left alone."""
    levels = [speech_level_db(w, sr) for w in wavs]
    target = float(np.median(levels))
    out = []
    for w, lv in zip(wavs, levels):
        g = float(np.clip(target - lv, -max_gain_db, max_gain_db))
        out.append((w * 10 ** (g / 20)).astype(np.float32))
    return out


def _pause_runs(w: np.ndarray, sr: int) -> list[np.ndarray]:
    """The model's own pauses in one piece: frames more than 15 dB under its speech level,
    in runs of at least 50 ms, with 20 ms shaved off each end so no speech edge comes
    along. 15, not 20: a noisy reference's bed can be only ~21 dB under its speech, and a 20 dB cut
    found too few pause frames."""
    hop = max(1, sr // 100)
    db = _frames_db(w, hop)
    quiet = db < speech_level_db(w, sr) - 15
    keep, i = [], 0
    while i < len(quiet):
        if not quiet[i]:
            i += 1
            continue
        j = i
        while j < len(quiet) and quiet[j]:
            j += 1
        if (j - i) >= 5:
            a, b = (i + 2) * hop, (j - 2) * hop
            if b - a >= hop:
                keep.append(w[a:b])
        i = j
    return keep


def _floor_db(w: np.ndarray, sr: int) -> float:
    return float(np.percentile(_frames_db(w, max(1, sr // 100)), 5))


def _bank(runs: list[np.ndarray], floor_db: float, sr: int,
          rng: np.random.Generator) -> np.ndarray:
    if sum(len(k) for k in runs) >= int(0.08 * sr):
        return _concat_xfade(runs, int(0.005 * sr))
    # Follow the voice's own floor, so a noisy voice is not dropped into silence; bounded
    # so a piece made only of quiet speech cannot turn the fill into audible hiss.
    amp = 10 ** (float(np.clip(floor_db, -90.0, -30.0)) / 20)
    return (rng.normal(0, amp, int(0.5 * sr))).astype(np.float32)


def room_tone(wavs: list[np.ndarray], sr: int, rng: np.random.Generator) -> np.ndarray:
    """The voice's own background, cut from the model's pauses -- whatever that voice's
    reference carried. A clean voice yields near-silence (-80 to -90 dBFS measured); a
    noisy one (-33.5 measured) yields its bed, so the gap matches either way and
    nothing is invented. If the pieces have no pauses at all, falls back to noise at
    their quietest level."""
    runs = [r for w in wavs for r in _pause_runs(w, sr)]
    return _bank(runs, min(_floor_db(w, sr) for w in wavs), sr, rng)


def _equal_power(n: int) -> tuple[np.ndarray, np.ndarray]:
    t = np.linspace(0, np.pi / 2, n, dtype=np.float32)
    return np.cos(t), np.sin(t)


def _concat_xfade(parts: list[np.ndarray], n: int) -> np.ndarray:
    out = parts[0].astype(np.float32)
    for p in parts[1:]:
        k = min(n, len(out), len(p))
        if k == 0:
            out = np.concatenate([out, p])
            continue
        fo, fi = _equal_power(k)
        out = np.concatenate([out[:-k], out[-k:] * fo + p[:k] * fi, p[k:]])
    return out


def _tone_of(bank: np.ndarray, n: int, rng: np.random.Generator, sr: int) -> np.ndarray:
    """n samples of room tone, looped with crossfades if the bank is shorter."""
    if n <= 0:
        return np.zeros(0, np.float32)
    xf = int(0.01 * sr)
    out = np.zeros(0, np.float32)
    while len(out) < n:
        start = int(rng.integers(0, max(1, len(bank) - 1)))
        chunk = np.concatenate([bank[start:], bank[:start]])
        out = chunk if len(out) == 0 else _concat_xfade([out, chunk], min(xf, len(chunk) // 2))
    return out[:n].astype(np.float32)


class Joiner:
    """Join pieces incrementally, so audio can be streamed as each piece is ready.

    `add()` returns the samples that are final, holding back only the crossfade's worth
    at the end, which the next piece overlaps. `finish()` returns that remainder. Pieces
    are level-matched to `target_db` -- the median of all pieces when the caller knows
    them up front (`join()`), or the first piece's level when streaming. Room tone comes
    from every piece seen so far."""

    def __init__(self, sr: int, pause_ms: dict[str, int] | None = None,
                 xfade_ms: float = 12.0, seed: int = 0, target_db: float | None = None,
                 max_gain_db: float = 4.0):
        self.sr = sr
        self.pm = {**DEFAULT_PAUSES_MS, **(pause_ms or {})}
        self.xf = max(1, int(sr * xfade_ms / 1000))
        self.rng = np.random.default_rng(seed)
        self.target, self.max_gain = target_db, max_gain_db
        self._runs: list[np.ndarray] = []
        self._floor = 0.0
        self._tail: np.ndarray | None = None
        self._pending = "sentence"

    def _prep(self, w: np.ndarray) -> np.ndarray:
        w = np.asarray(w, dtype=np.float32).reshape(-1)
        level = speech_level_db(w, self.sr)
        if self.target is None:
            self.target = level
        g = float(np.clip(self.target - level, -self.max_gain, self.max_gain))
        w = w * np.float32(10 ** (g / 20))
        peak = float(np.max(np.abs(w))) if len(w) else 0.0
        if peak > 0.98:                    # per piece, since a stream cannot look ahead
            w = w * np.float32(0.98 / peak)
        self._runs += _pause_runs(w, self.sr)
        self._floor = min(self._floor, _floor_db(w, self.sr))
        return w

    def add(self, w: np.ndarray, pause_after: str) -> np.ndarray:
        w = self._prep(w)
        xf = min(self.xf, max(1, len(w) // 2))
        if self._tail is None:
            seg = w
        else:
            gap = int(self.sr * self.pm.get(self._pending, self.pm["sentence"]) / 1000)
            bank = _bank(self._runs, self._floor, self.sr, self.rng)
            # the crossfades overlap the gap at both ends, so lengthen it to keep the pause true
            tone = _tone_of(bank, gap + 2 * self.xf, self.rng, self.sr)
            seg = _concat_xfade([self._tail, tone, w], self.xf)
        self._tail = seg[-xf:]
        self._pending = pause_after
        return seg[:-xf].astype(np.float32)

    def finish(self) -> np.ndarray:
        tail, self._tail = self._tail, None
        return (tail if tail is not None else np.zeros(0, np.float32)).astype(np.float32)


def join(wavs: list[np.ndarray], sr: int, pauses: list[str],
         pause_ms: dict[str, int] | None = None, xfade_ms: float = 12.0,
         seed: int = 0) -> np.ndarray:
    """Join pieces as one take: level-matched, room tone in the gaps, equal-power
    crossfades at every edge. `pauses[i]` is the kind of break after piece i. The same
    Joiner a stream uses, so what is cached is exactly what a stream would have played."""
    if not wavs:
        return np.zeros(0, np.float32)
    wavs = [np.asarray(w, dtype=np.float32).reshape(-1) for w in wavs]
    if len(wavs) == 1:
        return wavs[0]
    target = float(np.median([speech_level_db(w, sr) for w in wavs]))
    j = Joiner(sr, pause_ms, xfade_ms, seed, target_db=target)
    out = np.concatenate([j.add(w, p) for w, p in zip(wavs, pauses)] + [j.finish()])
    peak = float(np.max(np.abs(out))) if len(out) else 0.0
    if peak > 0.98:
        out = out * (0.98 / peak)
    return out.astype(np.float32)
