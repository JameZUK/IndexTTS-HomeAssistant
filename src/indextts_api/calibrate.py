"""Measure each voice's typical loudness from the phrase cache and write levels.json.

    cd ~/index-tts && .venv/bin/python -m indextts_api.calibrate --dry-run
    cd ~/index-tts && .venv/bin/python -m indextts_api.calibrate

For every voice with enough cached clips: the median integrated loudness (BS.1770) of its
clips, and the one gain that moves that median to the target (levels.py says why it is one
gain per voice, not per clip). The cache holds raw renders, so this always measures the
model's own output and can be re-run at any time. The running server re-reads levels.json
on the next request; no restart is needed.

It is most accurate when every voice has the same set of phrases cached (pre-render one fixed
set per voice with /v1/prerender), which makes the comparison like for like. A voice with too few clips keeps its previous
entry, or none (0 dB). Text is never printed.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

from . import config as C
from . import levels as LV


def measure(cache_dir: Path) -> dict[str, list[float]]:
    """voice -> integrated LUFS of each of its cached clips (silent clips skipped)."""
    out: dict[str, list[float]] = defaultdict(list)
    for meta in sorted(cache_dir.glob("*.json")):
        wav = meta.with_suffix(".wav")
        if not wav.exists():
            continue
        try:
            voice = json.loads(meta.read_text()).get("voice")
            lufs, _ = LV.file_lufs(wav)
        except Exception as exc:
            print(f"skip {wav.name}: {type(exc).__name__}: {exc}", file=sys.stderr)
            continue
        if voice and lufs is not None:
            out[voice].append(lufs)
    return dict(out)


def plan(measured: dict[str, list[float]], target: float, min_clips: int, max_gain: float,
         previous: dict | None = None) -> tuple[dict, list[str]]:
    """(voices entries for levels.json, names kept from before or left out)."""
    voices, held = {}, []
    prev = (previous or {}).get("voices") or {}
    for v in sorted(set(measured) | set(prev)):
        xs = measured.get(v, [])
        if len(xs) < min_clips:
            if v in prev:
                voices[v] = prev[v]
            held.append(v)
            continue
        med = statistics.median(xs)
        g = max(-max_gain, min(max_gain, target - med))
        voices[v] = {"gain_db": round(g, 2), "median_lufs": round(med, 2), "clips": len(xs),
                     "spread_lu": round(max(xs) - min(xs), 1)}
    return voices, held


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cache", type=Path, default=C.CACHE_DIR)
    ap.add_argument("--out", type=Path, default=C.LEVELS_FILE)
    ap.add_argument("--target", type=float, default=C.LEVEL_TARGET_LUFS)
    ap.add_argument("--min-clips", type=int, default=20)
    ap.add_argument("--max-gain", type=float, default=6.0)
    ap.add_argument("--dry-run", action="store_true", help="print the table, write nothing")
    a = ap.parse_args(argv)

    t0 = time.time()
    measured = measure(a.cache)
    previous = None
    if a.out.exists():
        try:
            previous = json.loads(a.out.read_text())
        except Exception:
            previous = None
    voices, held = plan(measured, a.target, a.min_clips, a.max_gain, previous)

    print(f"{'voice':16}{'clips':>6}{'median LUFS':>13}{'spread LU':>11}{'gain dB':>9}")
    for v, e in sorted(voices.items(), key=lambda kv: kv[1].get("median_lufs", 0), reverse=True):
        print(f"{v:16}{e.get('clips', 0):6}{e.get('median_lufs', float('nan')):13.1f}"
              f"{e.get('spread_lu', float('nan')):11.1f}{e['gain_db']:+9.2f}")
    if held:
        print(f"too few clips (< {a.min_clips}), previous entry kept or 0 dB: {', '.join(held)}")
    print(f"{sum(len(x) for x in measured.values())} clips, {len(measured)} voices, "
          f"target {a.target} LUFS, {time.time() - t0:.1f} s")
    if a.dry_run:
        return 0

    doc = {"target_lufs": a.target, "measured": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "method": "median BS.1770 integrated loudness of each voice's cached clips; "
                     "one gain per voice (indextts_api.calibrate)",
           "voices": voices}
    tmp = a.out.with_suffix(".json.part")
    tmp.write_text(json.dumps(doc, indent=1) + "\n")
    os.replace(tmp, a.out)
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
