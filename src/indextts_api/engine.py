"""Model lifecycle: load, serialise, optionally release.

Two hard constraints shape this. The model is not thread-safe, and one instance needs
~7.3 GB of VRAM, often on a card shared with other models -- so there is
exactly one instance and exactly one synthesis at a time.

It also caches speaker conditioning for a single reference path internally, evicting on
any change. Measured here: repeated calls on one voice held 6.0 s +/- 0.06, while
alternating two voices added ~0.8 s per call. Hence `warm()`, and hence the phrase cache
being the real answer rather than fighting that eviction.
"""
from __future__ import annotations

import asyncio
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from . import config as C


class EngineError(Exception):
    def __init__(self, message: str, status: int = 503):
        super().__init__(message)
        self.message, self.status = message, status


class Engine:
    def __init__(self) -> None:
        self._tts: Any = None
        self.state = "unloaded"          # unloaded | loading | ready | error
        self.error: str | None = None
        self.lock = asyncio.Lock()       # one synthesis at a time
        # Foreground callers waiting for the lock. A background caller (a clip) stands aside
        # while this is non-zero, so a live announcement never queues behind more than the
        # piece already running.
        self.fg_waiting = 0
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="indextts")
        # QwenEmotion gets its own thread so it can read upcoming pieces while the current
        # one synthesises. It is the only thread that ever touches the Qwen model:
        # synthesis is always handed a ready vector, never use_emo_text.
        self._emo_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="qwen-emo")
        self.last_used = 0.0
        self.loaded_at = 0.0
        self.warm_voice: str | None = None
        self._planner: Any = None
        self._planner_lock = threading.Lock()

    async def emotion_vector(self, text: str) -> list[float]:
        """QwenEmotion's reading of `text`, in C.EMOTIONS order. Handing this to infer() as
        emo_vector, with the same emo_alpha, is exactly what infer(use_emo_text=True) does
        internally (infer_v2_5.py: list(qwen_emo.inference(text).values()), then scaled)."""
        await self.ensure_loaded()
        qwen = getattr(self._tts, "qwen_emo", None)
        if qwen is None:
            raise EngineError("emotion from text needs QwenEmotion, which is not loaded "
                              "(INDEXTTS_QWEN_EMO=0)", status=422)
        d = await asyncio.get_running_loop().run_in_executor(self._emo_pool, qwen.inference, text)
        return [float(x) for x in d.values()]

    # ------------------------------------------------------------------ lifecycle
    def _load_blocking(self) -> None:
        try:
            t0 = time.time()
            common = dict(cfg_path=str(C.CFG_PATH), model_dir=str(C.MODEL_DIR),
                          use_cuda_kernel=C.CUDA_KERNEL, use_deepspeed=C.DEEPSPEED,
                          use_accel=C.ACCEL, use_torch_compile=C.TORCH_COMPILE,
                          use_qwen_emo=C.QWEN_EMO)
            if C.VERSION == "2.5":
                from indextts.infer_v2_5 import IndexTTS2
                self._tts = IndexTTS2(use_bf16=C.USE_FP16, **common)
            else:
                from indextts.infer_v2 import IndexTTS2
                self._tts = IndexTTS2(use_fp16=C.USE_FP16, **common)
            self.loaded_at = time.time()
            self.load_seconds = round(self.loaded_at - t0, 1)
            self._planner = self._build_planner()
            self.state, self.error = "ready", None
        except Exception as exc:
            self._tts, self.state = None, "error"
            self.error = f"{type(exc).__name__}: {exc}"

    def _build_planner(self) -> Any:
        """A second text front end, for long-form planning only.

        Built exactly as IndexTTS2.__init__ builds its own (glossary included) so token
        counts agree -- if they did not, IndexTTS would re-split a piece at a comma and
        bring back the mid-sentence cuts longform exists to remove. Separate from the
        model's instance so planning never touches an object the inference thread is
        using."""
        import os
        from indextts.utils.front import TextNormalizer
        norm = TextNormalizer(enable_glossary=True)
        norm.load()
        glossary = os.path.join(str(C.MODEL_DIR), "glossary.yaml")
        if os.path.exists(glossary):
            norm.load_glossary_from_yaml(glossary)
        if C.VERSION == "2.5":
            from indextts.utils.tokenizer import get_tokenizer
            return norm, get_tokenizer(multilingual=True, model_dir=str(C.MODEL_DIR))
        from indextts.utils.front import TextTokenizer
        return TextTokenizer(self._tts.bpe_path, norm)

    def _count_v25(self, text: str, lang: str) -> int:
        """Mirrors IndexTTS2.infer_generator (infer_v2_5.py) up to its segmentation: the same
        cleanup, normalisation, casing and markup, then prefix and text tokens counted
        separately, which is how split_text_by_tokens costs them. Japanese kana G2P is
        not mirrored, so a Japanese count can be slightly off."""
        import re
        from indextts.infer_v2_5 import apply_pronunciation_annotations
        from indextts.utils.nemo_tn import normalize_text as nemo_text_normalize
        norm, tok = self._planner
        lg = lang.lower()
        t = norm.clean_pattern.sub(lambda x: norm.char_rep_map[x.group()], text)
        if lg in ("zh", "zhen", "en"):
            t = norm.normalize(t)
        elif lg in ("ja", "es"):
            t = nemo_text_normalize(t, lg)
        if lg in ("ja", "zh", "zhen", "en"):
            t = t.lower()
        if lg == "es":
            t = t.upper()
        t = apply_pronunciation_annotations(t)
        t = re.sub(r"<\|([^|]+)\|>", lambda m: f"<|{m.group(1).upper()}|>", t)
        prefix = f"<|{lg}|> "
        return (len(tok.encode(prefix, allowed_special="all"))
                + len(tok.encode(t, allowed_special="all")))

    def count_tokens(self, text: str, lang: str | None = None) -> int:
        """Tokens the model will see for `text`. Before the model is loaded (and in the
        test suite) this is a deliberate overestimate -- 0.45 a character against 0.32
        measured -- so pieces come out small, never over budget."""
        planner = self._planner
        if planner is None:
            return max(1, int(len(text) * 0.45) + 1)
        with self._planner_lock:
            if C.VERSION == "2.5":
                return self._count_v25(text, lang or C.LANG)
            return len(planner.tokenize(text))

    def budget(self, max_tokens: int) -> int:
        """The most tokens one piece may have. 2.5 also caps it at its text position
        capacity minus two (split_text_by_tokens)."""
        if C.VERSION == "2.5" and self._tts is not None:
            cap = self._tts.gpt.text_pos_embedding.emb.num_embeddings - 2
            return min(max_tokens, cap)
        return max_tokens

    async def ensure_loaded(self) -> None:
        if self.state == "ready":
            return
        if self.state == "error":
            raise EngineError(f"model failed to load: {self.error}")
        if self.state == "loading":
            while self.state == "loading":
                await asyncio.sleep(0.25)
        elif self.state == "unloaded":
            self.state = "loading"
            await asyncio.get_running_loop().run_in_executor(self._pool, self._load_blocking)
        if self.state != "ready":
            raise EngineError(f"model failed to load: {self.error}")

    def unload(self) -> None:
        self._tts, self.state, self.warm_voice = None, "unloaded", None
        self._planner = None
        try:
            import gc

            import torch
            gc.collect()
            torch.cuda.empty_cache()
        except Exception:
            pass

    # ------------------------------------------------------------------ synthesis
    def _synth_blocking(self, ref: str, text: str, out: str, kw: dict) -> None:
        kw = dict(kw)
        if C.VERSION == "2.5":
            lang = kw.pop("lang", C.LANG)
            self._tts.infer(spk_audio_prompt=ref, text=text, output_path=out, lang=lang,
                            verbose=False, **kw)
        else:
            # IndexTTS-2 has neither a language token nor speed control.
            kw.pop("lang", None)
            kw.pop("duration_factor", None)
            self._tts.infer(spk_audio_prompt=ref, text=text, output_path=out,
                            verbose=False, **kw)

    async def _acquire(self, background: bool) -> None:
        """Take the synthesis lock. asyncio.Lock is FIFO and a releasing task cannot barge
        back in, so foreground requests interleave between a long render's pieces. A
        background caller also waits while any foreground caller is waiting, and if one
        arrived while it was queued it hands the lock straight on. Polled rather than
        signalled: an asyncio.Event would bind to one event loop, and this object outlives
        the test suite's loops; 50 ms is nothing beside a piece."""
        if not background:
            self.fg_waiting += 1
            try:
                await self.lock.acquire()
            finally:
                self.fg_waiting -= 1
            return
        while True:
            while self.fg_waiting:
                await asyncio.sleep(0.05)
            await self.lock.acquire()
            if not self.fg_waiting:
                return
            self.lock.release()

    async def synthesise(self, ref: Path, text: str, out: Path, kw: dict,
                         background: bool = False) -> float:
        """Serialised synthesis. Returns the seconds synthesis took (not the queueing)."""
        await self.ensure_loaded()
        await self._acquire(background)
        try:
            await self.ensure_loaded()       # may have been unloaded while queued
            t0 = time.time()
            await asyncio.get_running_loop().run_in_executor(
                self._pool, self._synth_blocking, str(ref), text, str(out), kw)
            took = time.time() - t0
        finally:
            self.lock.release()
        self.last_used = time.time()
        self.warm_voice = str(ref)
        return took

    async def warm(self, ref: Path) -> None:
        """Prime the internal conditioning cache for a voice with a throwaway line."""
        import os
        import tempfile
        C.OUT_DIR.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(suffix=".wav", dir=C.OUT_DIR)
        os.close(fd)        # mkstemp's descriptor must be closed, or it leaks (EMFILE, 2026-11-26)
        tmp = Path(name)
        try:
            await self.synthesise(ref, "Ready.", tmp, {})
        finally:
            tmp.unlink(missing_ok=True)

    async def idle_reaper(self) -> None:
        """Release the GPU after a spell of inactivity, when configured to."""
        while True:
            await asyncio.sleep(30)
            if (C.IDLE_UNLOAD_S and self.state == "ready" and self.last_used
                    and time.time() - self.last_used > C.IDLE_UNLOAD_S
                    and not self.lock.locked()):
                async with self.lock:
                    self.unload()

    def status(self) -> dict:
        return {
            "state": self.state,
            "model_loaded": self.state == "ready",
            "error": self.error,
            "busy": self.lock.locked(),
            "warm_voice": Path(self.warm_voice).stem if self.warm_voice else None,
            "load_seconds": getattr(self, "load_seconds", None),
            "model_version": C.VERSION,
            "fp16": C.USE_FP16,
            "speedups": {
                # what the model actually ended up with, which can differ from what was
                # asked for: the CUDA kernel silently falls back to torch without nvcc
                "accel": bool(getattr(self._tts, "use_accel", False)) if self._tts else C.ACCEL,
                "torch_compile": (bool(getattr(self._tts, "use_torch_compile", False))
                                  if self._tts else C.TORCH_COMPILE),
                "cuda_kernel": (bool(getattr(self._tts, "use_cuda_kernel", False))
                                if self._tts else C.CUDA_KERNEL),
                "num_beams": C.NUM_BEAMS,
            },
            "qwen_emotion": bool(getattr(self._tts, "qwen_emo", None)) if self._tts else C.QWEN_EMO,
            "idle_unload_s": C.IDLE_UNLOAD_S,
        }
