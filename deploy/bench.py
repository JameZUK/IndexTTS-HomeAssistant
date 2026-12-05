#!/usr/bin/env python3
"""Benchmark one IndexTTS configuration in a fresh process.

    cd ~/index-tts && .venv/bin/python /path/to/indextts-api/deploy/bench.py \
        --version 2.5 --name accel --accel --voice ~/indextts-voices/narrator.wav --out /tmp/bench

Run it from the index-tts checkout, with its venv, so the relative checkpoint paths resolve.

Loads the model with the given flags, warms the voice, renders a fixed text set, and writes
<out>/<name>/result.json plus one wav per text. Run each configuration as its own process
so CUDA graphs, compile caches and allocator state never leak from one run into the next.
The service must be stopped first: one IndexTTS instance needs most of the free VRAM.

Score intelligibility afterwards with bench_wer.py (Whisper round trip), because a faster
setting that garbles the speech is not faster.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

TEXTS = {
    "short": "The back door has been left open.",
    "medium": ("Good morning. It's going to be cold today, four degrees right now, "
               "rising to nine by the afternoon, with rain after three o'clock."),
    "long": ("The boiler service is booked for ten thirty, and the engineer has asked that "
             "someone is in to let them through the side gate, because the front path is "
             "still blocked by the skip. Then at four, there's the school pickup, which is "
             "your turn this week."),
}
EMO_TEXT = "medium"          # also rendered once with emotion-from-text, to cost QwenEmotion


def gpu_used_mib() -> int:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.strip().splitlines()
    return int(out[0]) if out else -1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", choices=["2", "2.5"], default="2.5")
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", default="/tmp/bench")
    ap.add_argument("--voice", required=True, help="reference wav, e.g. a stored voice's .wav")
    ap.add_argument("--accel", action="store_true")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--cuda-kernel", action="store_true")
    ap.add_argument("--deepspeed", action="store_true")
    ap.add_argument("--no-qwen", action="store_true")
    ap.add_argument("--beams", type=int, default=3)
    ap.add_argument("--repeat", type=int, default=2, help="renders per text; best is kept")
    a = ap.parse_args()

    import torch
    out = Path(a.out) / a.name
    out.mkdir(parents=True, exist_ok=True)
    res: dict = {"name": a.name, "version": a.version, "flags": vars(a), "texts": {}}
    base = gpu_used_mib()
    t0 = time.perf_counter()
    if a.version == "2.5":
        from indextts.infer_v2_5 import IndexTTS2
        tts = IndexTTS2(cfg_path="checkpoints/config.yaml", model_dir="checkpoints", use_bf16=True,
                        use_cuda_kernel=a.cuda_kernel, use_deepspeed=a.deepspeed,
                        use_accel=a.accel, use_torch_compile=a.compile,
                        use_qwen_emo=not a.no_qwen)
        extra = {"lang": "EN"}
    else:
        from indextts.infer_v2 import IndexTTS2
        tts = IndexTTS2(cfg_path="checkpoints_2/config.yaml", model_dir="checkpoints_2",
                        use_fp16=True, use_cuda_kernel=a.cuda_kernel, use_deepspeed=a.deepspeed,
                        use_accel=a.accel, use_torch_compile=a.compile,
                        use_qwen_emo=not a.no_qwen)
        extra = {}
    res["load_s"] = round(time.perf_counter() - t0, 1)
    res["vram_after_load_mib"] = gpu_used_mib() - base
    res["effective_flags"] = {k: getattr(tts, k, None) for k in
                              ("use_cuda_kernel", "use_accel", "use_torch_compile")}
    torch.cuda.reset_peak_memory_stats()

    def render(text: str, path: Path, **kw) -> float:
        t = time.perf_counter()
        tts.infer(spk_audio_prompt=a.voice, text=text, output_path=str(path), verbose=False,
                  num_beams=a.beams, **extra, **kw)
        return time.perf_counter() - t

    warm = render("Ready.", out / "warm.wav")         # conditioning + any lazy compile
    res["warm_s"] = round(warm, 2)
    import soundfile as sf
    for key, text in TEXTS.items():
        times = []
        for i in range(a.repeat):
            p = out / f"{key}.wav"
            times.append(render(text, p))
        dur = sf.info(str(out / f"{key}.wav")).duration
        res["texts"][key] = {"synth_s": round(min(times), 2), "all_s": [round(x, 2) for x in times],
                             "audio_s": round(dur, 2), "rtf": round(min(times) / dur, 3)}
    if not a.no_qwen:
        p = out / f"{EMO_TEXT}-emotext.wav"
        s = render(TEXTS[EMO_TEXT], p, use_emo_text=True, emo_alpha=0.6)
        dur = sf.info(str(p)).duration
        res["emo_text"] = {"synth_s": round(s, 2), "audio_s": round(dur, 2),
                           "rtf": round(s / dur, 3)}
    res["vram_peak_alloc_mib"] = round(torch.cuda.max_memory_allocated() / 2**20)
    res["vram_peak_reserved_mib"] = round(torch.cuda.max_memory_reserved() / 2**20)
    res["vram_now_mib"] = gpu_used_mib() - base
    tot_s = sum(v["synth_s"] for v in res["texts"].values())
    tot_a = sum(v["audio_s"] for v in res["texts"].values())
    res["rtf_overall"] = round(tot_s / tot_a, 3)
    (out / "result.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("name", "load_s", "vram_after_load_mib",
                                         "vram_peak_reserved_mib", "rtf_overall",
                                         "effective_flags")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
