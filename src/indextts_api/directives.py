"""In-text directives: every IndexTTS-2.5 control, reachable from plain text.

Home Assistant reaches this API through the Wyoming bridge, and a Wyoming synthesize event
carries only the text and a voice name. So controls ride in the text itself, which passes
through `tts.speak`, the bridge and any other client untouched:

    [tts: emotion=calm speed=1.1]
    Good morning. The house is quiet.

    [tts: emotion=happy]
    And it's your birthday!

A directive at the very start applies to the whole request. One at the start of a later
paragraph changes the emotion for that paragraph only (emotion, alpha, like), which is
how a briefing can be calm about the bins and pleased about the weekend.

Square brackets, not braces: HA renders `{{ }}` as a Jinja template before the text ever
leaves it. Keys and values are checked strictly -- a typo is an error that names it, not
silence, and never read aloud.

| key | value | |
|---|---|---|
| emotion | happy angry sad afraid disgusted melancholic surprised calm auto none | |
| alpha | 0-1 | emotion strength |
| like | a stored voice name | take the delivery from that clip |
| speed | 0.25-4.0 | whole request only |
| lang | EN ZH ZHEN JA ES AR | whole request only |
"""
from __future__ import annotations

import re

from . import config as C

_BLOCK = re.compile(r"^\s*\[tts:([^\]]*)\]\s*", re.IGNORECASE)
_PAIR = re.compile(r"([a-z_]+)\s*=\s*([^\s,;]+)")
EMOTIONS = [*C.EMOTIONS, "auto", "none"]
GLOBAL_KEYS = {"emotion", "alpha", "like", "speed", "lang"}
PARAGRAPH_KEYS = {"emotion", "alpha", "like"}


class DirectiveError(ValueError):
    pass


def _parse_block(body: str, allowed: set[str], where: str) -> dict:
    out: dict = {}
    rest = _PAIR.sub("", body).replace(",", " ").replace(";", " ").strip()
    if rest:
        raise DirectiveError(f"{where}: could not read {rest!r}; use key=value pairs")
    for k, v in _PAIR.findall(body):
        k = k.lower()
        if k not in allowed:
            raise DirectiveError(f"{where}: '{k}' is not allowed here; use {sorted(allowed)}")
        if k == "emotion":
            if v.lower() not in EMOTIONS:
                raise DirectiveError(f"{where}: emotion must be one of {EMOTIONS}")
            out["emotion"] = v.lower()
        elif k == "alpha":
            out["emo_alpha"] = _number(v, 0.0, 1.0, where, k)
        elif k == "speed":
            out["speed"] = _number(v, 0.25, 4.0, where, k)
        elif k == "lang":
            if v.upper() not in C.LANGS:
                raise DirectiveError(f"{where}: lang must be one of {list(C.LANGS)}")
            out["lang"] = v.upper()
        elif k == "like":
            out["emo_reference"] = v
    return out


def _number(v: str, lo: float, hi: float, where: str, k: str) -> float:
    try:
        x = float(v)
    except ValueError:
        raise DirectiveError(f"{where}: {k}={v!r} is not a number") from None
    if not lo <= x <= hi:
        raise DirectiveError(f"{where}: {k} must be between {lo} and {hi}")
    return x


def leading(text: str) -> tuple[dict, str]:
    """The whole-request directive, if the text starts with one, and the text without it."""
    m = _BLOCK.match(text)
    if not m:
        return {}, text
    return _parse_block(m.group(1), GLOBAL_KEYS, "directive"), text[m.end():]


def paragraphs(text: str) -> tuple[str, dict[int, dict]]:
    """Strip paragraph directives. Returns the text and {paragraph index: settings}, where
    the index counts non-empty paragraphs exactly as longform.split_paragraphs does."""
    parts = re.split(r"(\n\s*\n)", text)
    out, overrides, idx = [], {}, 0
    for part in parts:
        if re.fullmatch(r"\n\s*\n", part) or not part.strip():
            out.append(part)
            continue
        m = _BLOCK.match(part)
        if m:
            overrides[idx] = _parse_block(m.group(1), PARAGRAPH_KEYS, f"paragraph {idx + 1}")
            part = part[m.end():]
            if not part.strip():
                raise DirectiveError(f"paragraph {idx + 1}: a directive with no text after it")
        out.append(part)
        idx += 1
    return "".join(out), overrides
