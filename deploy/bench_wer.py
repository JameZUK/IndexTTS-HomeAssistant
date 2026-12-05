#!/usr/bin/env python3
"""Score benchmark renders for intelligibility: Whisper transcribes each wav and the word
error rate against the script is reported, per configuration.

    python bench_wer.py /tmp/bench [--stt http://127.0.0.1:8000/v1/audio/transcriptions]

Any OpenAI-compatible transcription endpoint works (speaches, for example); --model picks
the Whisper model it should use.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.request
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from bench import TEXTS  # noqa: E402

NUM = {"four": "4", "nine": "9", "three": "3", "ten": "10", "thirty": "30"}


def norm(s: str) -> list[str]:
    s = s.lower().replace("o'clock", "oclock")
    s = re.sub(r"[^a-z0-9' ]+", " ", s)
    return [NUM.get(w, w) for w in s.split()]


def wer(ref: list[str], hyp: list[str]) -> float:
    d = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, d[0] = d[0], i
        for j, h in enumerate(hyp, 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r != h))
            prev, d[j] = d[j], cur
    return d[len(hyp)] / max(1, len(ref))


def transcribe(url: str, wav: Path, model: str) -> str:
    b = uuid.uuid4().hex
    body = (f"--{b}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n"
            f"{model}\r\n"
            f"--{b}\r\nContent-Disposition: form-data; name=\"language\"\r\n\r\nen\r\n"
            f"--{b}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n"
            "Content-Type: audio/wav\r\n\r\n").encode() + wav.read_bytes() + f"\r\n--{b}--\r\n".encode()
    req = urllib.request.Request(url, data=body,
                                 headers={"Content-Type": f"multipart/form-data; boundary={b}"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())["text"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--stt", default="http://127.0.0.1:8000/v1/audio/transcriptions")
    ap.add_argument("--model", default="Systran/faster-distil-whisper-large-v3")
    a = ap.parse_args()
    for cfg in sorted(p for p in Path(a.root).iterdir() if (p / "result.json").exists()):
        res = json.loads((cfg / "result.json").read_text())
        scores = {}
        for key, text in TEXTS.items():
            hyp = transcribe(a.stt, cfg / f"{key}.wav", a.model)
            scores[key] = {"wer": round(wer(norm(text), norm(hyp)), 3), "heard": hyp.strip()}
        res["wer"] = scores
        res["wer_mean"] = round(sum(v["wer"] for v in scores.values()) / len(scores), 3)
        (cfg / "result.json").write_text(json.dumps(res, indent=1))
        print(f"{cfg.name:22s} WER mean {res['wer_mean']:.3f}  " +
              "  ".join(f"{k}={v['wer']:.2f}" for k, v in scores.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
