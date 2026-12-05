"""HTTP surface: OpenAI-compatible speech plus voice-library and cache management."""
from __future__ import annotations

import asyncio
import functools
import logging
import math
import os
import re
import struct
import tempfile
import time
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field, ValidationError
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response, StreamingResponse
from starlette.background import BackgroundTask

from . import audio as A
from . import config as C
from . import directives as D
from . import fx as FX
from . import levels as LV
from . import lexicon as LX
from . import longform as LF
from .cache import PhraseCache
from .clips import FINISHED_KEEP_S, Clip, ClipStore
from .engine import Engine, EngineError
from .schemas import ClipRequest, LexiconUpdate, PrerenderRequest, SpeechRequest
from .voices import VoiceLibrary, VoiceError


def _mktemp(**kw) -> Path:
    """mkstemp() returns an OPEN descriptor as well as the path. Close it: discarding it
    leaked one fd per render until the process hit its 1024 limit (2026-11-26, EMFILE)."""
    fd, name = tempfile.mkstemp(**kw)
    os.close(fd)
    return Path(name)

engine = Engine()
library = VoiceLibrary()
cache = PhraseCache()
levels = LV.Levels(C.LEVELS_FILE)
clips = ClipStore(C.CLIPS_DIR, C.CLIPS_MAX_MB)
_clip_wake: asyncio.Event | None = None     # set when a clip is queued; made in lifespan


@asynccontextmanager
async def lifespan(_: FastAPI):
    for d in (C.VOICE_DIR, C.CACHE_DIR, C.OUT_DIR):
        d.mkdir(parents=True, exist_ok=True)
    for stale in C.OUT_DIR.glob("*.wav"):      # anything a crash left behind
        _cleanup(stale)

    async def boot() -> None:
        # Load eagerly so the first announcement does not pay the ~25-45 s model load,
        # but never block binding the port: /health reports 503 until it is ready.
        await engine.ensure_loaded()
        name = C.WARM_VOICE or next(iter(library.names()), None)
        if name:
            try:
                await engine.warm(library.get(name).wav)
            except Exception:
                pass                            # warming is best-effort
    tasks = [asyncio.create_task(boot())]
    if C.IDLE_UNLOAD_S:
        tasks.append(asyncio.create_task(engine.idle_reaper()))
    if C.CLIPS:
        global _clip_wake
        _clip_wake = asyncio.Event()
        r = clips.start()
        if any(r.values()):
            log.info("clips: %d kept from the last run, %d marked failed (service restarted)",
                     r["kept"], r["failed_by_restart"])
        tasks += [asyncio.create_task(_clip_worker()), asyncio.create_task(_clip_janitor())]
    try:
        yield
    finally:
        for t in tasks:
            t.cancel()


app = FastAPI(title="IndexTTS-2 API", version="1.0.0",
              description="Zero-shot voice cloning over an OpenAI-compatible endpoint.",
              lifespan=lifespan)


STATIC = Path(__file__).parent / "static"


def _cleanup(path: str | Path) -> None:
    try:
        os.unlink(path)
    except OSError:
        pass


def _fingerprint(wav: Path) -> str:
    """Identify a reference file's contents cheaply, to invalidate its cached phrases."""
    try:
        st = wav.stat()
        return f"{int(st.st_mtime)}:{st.st_size}"
    except OSError:
        return ""


@app.exception_handler(VoiceError)
async def _voice_error(_, exc: VoiceError):
    return JSONResponse({"detail": exc.message}, status_code=exc.status)


@app.exception_handler(EngineError)
async def _engine_error(_, exc: EngineError):
    return JSONResponse({"detail": exc.message}, status_code=exc.status)


# ------------------------------------------------------------------------------ status

@app.get("/health")
async def health():
    lex = _lexicon(None) if C.VERSION == "2.5" else {}
    body = {**engine.status(),
            "status": "healthy" if engine.state == "ready" else engine.state,
            "voices": library.names(),
            "cache": cache.stats() if C.PHRASE_CACHE else {"enabled": False},
            "emotions": C.EMOTIONS,
            "default_emotion": C.DEFAULT_EMOTION,
            "longform": C.LONGFORM, "stream": C.STREAM,
            "lang": C.LANG if C.VERSION == "2.5" else None,
            "lexicon": {"entries": len(lex), "error": _lexicon_error},
            "clips": ({**clips.stats(), "max_queued": C.CLIPS_MAX_QUEUED} if C.CLIPS
                      else {"enabled": False}),
            "levels": levels.summary() if C.LEVELS else {"enabled": False},
            "render_model": _render_model_report()}
    # 503 until genuinely usable: a readiness probe must not pass while loading.
    return JSONResponse(body, status_code=200 if engine.state == "ready" else 503)


@app.get("/", include_in_schema=False)
async def ui():
    """The browser console. Served from the package so there is nothing to deploy
    separately and nothing to build."""
    index = STATIC / "index.html"
    if not index.exists():
        return JSONResponse({"detail": "UI not installed; see /docs for the API"},
                            status_code=404)
    # no-store: the page is small and this avoids a stale console after a redeploy
    return FileResponse(index, media_type="text/html",
                        headers={"Cache-Control": "no-store"})


@app.get("/ui", include_in_schema=False)
async def ui_alias():
    return RedirectResponse("/")


@app.get("/v1/models")
async def models():
    return {"object": "list",
            "data": [{"id": C.MODEL_NAME, "object": "model", "owned_by": "bilibili"}]}


# ------------------------------------------------------------------------------ voices

@app.get("/v1/voices")
async def voices_list():
    v = library.list()
    return {"voices": v, "count": len(v)}


@app.get("/v1/voices/{name}")
async def voice_get(name: str):
    return library.get(name).read_meta()


@app.get("/v1/voices/{name}/sample")
async def voice_sample(name: str):
    v = library.get(name)
    return FileResponse(v.wav, media_type="audio/wav",
                        filename=f"{v.name}-reference.wav")


@app.post("/v1/voices/analyze")
async def voice_analyze(
    voice_file: UploadFile = File(...),
    start: float = Form(0.0),
    duration: float | None = Form(None),
    auto_trim: bool = Form(True),
    target_s: float | None = Form(None),
):
    """Report on a clip without storing it, so a reference can be vetted first."""
    tmp = _mktemp(suffix=Path(voice_file.filename or "").suffix or ".bin",
                   dir=C.OUT_DIR)
    try:
        tmp.write_bytes(await voice_file.read())
        raw, sr, before = library.analyse_file(tmp, start, duration)
        window = None
        after = before
        trimmed = raw
        if auto_trim and not start and duration is None:
            a, b, window = A.auto_window(raw, sr, target_s)
            if (a, b) != (0, len(raw)):
                trimmed = raw[a:b]
                after = A.analyse(trimmed, sr)
            else:
                window = None          # the whole clip was kept; nothing to report
        normalised, out_sr, steps = A.normalise(trimmed, sr)
        return {
            "filename": voice_file.filename,
            "verdict": after.verdict,
            "guidance": after.notes,
            "auto_trim": window,
            "analysis_as_uploaded": before.as_dict(),
            "analysis_after_trim": after.as_dict() if window else None,
            "analysis_after_normalisation": A.analyse(normalised, out_sr).as_dict(),
            "normalisation": steps,
        }
    finally:
        _cleanup(tmp)


@app.post("/v1/voices")
async def voice_upload(
    voice_file: UploadFile = File(...),
    voice_name: str = Form(...),
    start: float = Form(0.0),
    duration: float | None = Form(None),
    auto_trim: bool = Form(True),
    target_s: float | None = Form(None),
    default_emotion: str | None = Form(None),
    overwrite: bool = Form(False),
    normalise: bool = Form(True),
    accept_warnings: bool = Form(True),
):
    raw = await voice_file.read()
    if not raw:
        raise VoiceError("empty upload")
    tmp = _mktemp(suffix=Path(voice_file.filename or "").suffix or ".bin",
                   dir=C.OUT_DIR)
    try:
        tmp.write_bytes(raw)
        record = library.add(
            tmp, voice_name, original_filename=voice_file.filename,
            start=start, duration=duration, default_emotion=default_emotion,
            overwrite=overwrite, normalise=normalise,
            accept_warnings=accept_warnings, auto_trim=auto_trim, target_s=target_s)
    finally:
        _cleanup(tmp)
    # Re-uploading a name must not serve the previous voice's cached phrases.
    if C.PHRASE_CACHE:
        cache.clear(voice=record["name"])
    return {"message": "voice stored", "voice": record}


class VoicePatch(BaseModel):
    default_emotion: str | None = None  # an emotion, "auto", "none", "like:<voice>", or null
    default_emo_alpha: float | None = Field(None, ge=0.0, le=1.0)  # strength of that default
    fx: str | None = None               # an fx.PRESETS name, or null for none


@app.patch("/v1/voices/{name}")
async def voice_patch(name: str, body: VoicePatch):
    """Set a voice's default emotion and/or post-effect in place. HA picks a voice by
    name, so this is how a voice can always be, say, calm, or always shimmer, without
    anything in the text. Only the fields sent are changed."""
    sent = body.model_fields_set
    if not sent:
        raise VoiceError("nothing to change: send default_emotion, default_emo_alpha and/or fx")
    meta = None
    if "default_emotion" in sent:
        meta = library.set_default_emotion(name, body.default_emotion)
    if "default_emo_alpha" in sent:
        meta = library.set_default_emo_alpha(name, body.default_emo_alpha)
    if "fx" in sent:
        meta = library.set_fx(name, body.fx)
    return {"voice": meta}


@app.delete("/v1/voices/{name}")
async def voice_delete(name: str):
    library.delete(name)
    cleared = cache.clear(voice=name) if C.PHRASE_CACHE else 0
    return {"message": f"deleted '{name}'", "cache_entries_cleared": cleared}


# ------------------------------------------------------------------------------- cache

@app.get("/v1/cache")
async def cache_list():
    """Entries longer than INDEXTTS_CACHE_MAX_CHARS are listed without their text: this
    endpoint has no auth, and long text is personal (briefings, bedtime reports)."""
    return {"stats": cache.stats(), "entries": cache.entries(max_chars=C.CACHE_MAX_CHARS)}


@app.delete("/v1/cache")
async def cache_clear(voice: str | None = None, min_chars: int | None = None):
    """Clear everything, one voice's entries, and/or only entries of at least `min_chars`
    characters (the one-off long renders)."""
    return {"cleared": cache.clear(voice=voice, min_chars=min_chars)}


# ---------------------------------------------------------------------------- synthesis

log = logging.getLogger("indextts_api")
if not log.handlers:          # uvicorn configures only its own loggers; give ours a voice
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter("%(levelname)s: indextts_api: %(message)s"))
    log.addHandler(_h)
    log.setLevel(logging.INFO)


def _emotion_kwargs(req: SpeechRequest, meta: dict) -> tuple[dict, str]:
    """Which emotion conditioning a request gets, and a label for X-Emotion.

    Explicit request settings win (vector, named emotion, emo_text, emo_reference); then
    the voice's own default_emotion; then INDEXTTS_DEFAULT_EMOTION. "auto" asks QwenEmotion
    to read the emotion from the text itself, at INDEXTTS_AUTO_EMO_ALPHA unless the
    request set emo_alpha; "none" leaves the delivery to the reference clip."""
    if req.emo_vector is not None:
        return {"emo_vector": req.emo_vector, "emo_alpha": req.emo_alpha}, "vector"
    explicit = req.emotion
    if explicit is None and req.emo_text:
        if not C.QWEN_EMO:
            raise VoiceError("emo_text needs QwenEmotion, which is off (INDEXTTS_QWEN_EMO=0)")
        return {"use_emo_text": True, "emo_text": req.emo_text, "emo_alpha": req.emo_alpha}, "text"
    if explicit is None and req.emo_reference:
        ref = library.get(req.emo_reference)            # 404 if there is no such clip
        return {"emo_audio_prompt": str(ref.wav), "emo_alpha": req.emo_alpha}, f"like:{ref.name}"
    emotion = explicit or meta.get("default_emotion") or C.DEFAULT_EMOTION
    alpha = req.emo_alpha
    if (explicit is None and meta.get("default_emotion")
            and "emo_alpha" not in req.model_fields_set
            and meta.get("default_emo_alpha") is not None):
        alpha = meta["default_emo_alpha"]              # the voice's own default strength
    if emotion.startswith("like:"):                    # a voice's default delivery
        try:
            ref = library.get(emotion[5:])
        except VoiceError:                             # a default cannot fail a request
            log.warning("%s: default delivery '%s' is missing; using none",
                        meta.get("name"), emotion)
            return {}, "none"
        return {"emo_audio_prompt": str(ref.wav), "emo_alpha": alpha}, f"like:{ref.name}"
    if emotion == "auto":
        if not C.QWEN_EMO:
            if explicit == "auto":
                raise VoiceError("emotion 'auto' needs QwenEmotion, which is off (INDEXTTS_QWEN_EMO=0)")
            return {}, "none"                           # a default cannot fail a request
        alpha = req.emo_alpha if "emo_alpha" in req.model_fields_set else C.AUTO_EMO_ALPHA
        return {"use_emo_text": True, "emo_alpha": alpha}, "auto"
    if emotion == "none" or emotion not in C.EMOTIONS:
        return {}, "none"
    return {"emo_vector": [1.0 if e == emotion else 0.0 for e in C.EMOTIONS],
            "emo_alpha": alpha}, emotion


def _gen_kwargs(req: SpeechRequest) -> dict:
    """Only settings that differ from upstream's defaults. Anything in here is part of the
    cache key, so adding num_beams=3 unconditionally (as the 2.5 work did) silently orphaned
    every phrase cached before it -- including the 2.0 renders rated excellent."""
    g: dict[str, Any] = {}
    beams = req.num_beams or C.NUM_BEAMS
    if beams != C.UPSTREAM_NUM_BEAMS:
        g["num_beams"] = beams
    for k in ("temperature", "top_p", "top_k"):
        if getattr(req, k) is not None:
            g[k] = getattr(req, k)
    return g


_lexicon_error: str | None = None


def _lexicon(extra: dict[str, str] | None) -> dict[str, str]:
    """The household lexicon plus this request's own entries. A broken lexicon file must
    not take TTS down: it is skipped, and /health says why."""
    global _lexicon_error
    try:
        entries = LX.load(C.LEXICON)
        _lexicon_error = None
    except LX.LexiconError as exc:
        entries, _lexicon_error = {}, f"{C.LEXICON}: {exc}"
    if extra:
        try:
            entries = {**entries, **LX.parse(LX.render(extra))}
        except LX.LexiconError as exc:
            raise VoiceError(f"pronunciations: {exc}") from exc
    return entries


@dataclass
class _Job:
    voice: Any
    kw: dict                 # settings for every piece
    label: str
    text: str                # what the model is given: directives out, lexicon markup in
    pieces: list
    params: dict
    key: str
    para_kw: dict            # paragraph index -> that paragraph's own settings
    fx: str | None = None    # the voice's post-effect (fx.PRESETS), run on each piece

    def kw_for(self, para: int) -> dict:
        return self.para_kw.get(para, self.kw)


_EMO_KEYS = ("emo_vector", "emo_alpha", "use_emo_text", "emo_text", "emo_audio_prompt")
_EMO_FIELDS = ("emotion", "emo_vector", "emo_text", "emo_reference", "emo_alpha")


async def _plan(text: str, kw: dict, enabled: bool, force: bool = False) -> list[LF.Piece]:
    """The pieces a text will be rendered as; [] means one ordinary IndexTTS call.

    Short text with no blank line is always one piece, so it skips planning, which needs
    the real tokenizer at ~32 ms a call. That keeps household phrases on the single-call
    path and cache hits at a couple of milliseconds. The cut-off is generous: at the
    measured 0.32 tokens a character, budget x 1.6 characters is half the budget.
    `force` plans regardless: per-paragraph directives need per-paragraph pieces."""
    budget = engine.budget(int(kw.get("max_text_tokens_per_segment", 120)))
    t = text.strip()
    if not force and (not enabled or (len(t) <= budget * 1.6 and not re.search(r"\n\s*\n", t))):
        return []
    count = functools.partial(engine.count_tokens, lang=kw.get("lang"))
    return await asyncio.to_thread(LF.plan, t, count, budget)


def _apply_directive(req: SpeechRequest) -> SpeechRequest:
    """Fold a leading [tts: ...] directive into the request. A field the request set
    explicitly wins over the text; the directive fills in everything else."""
    try:
        opts, rest = D.leading(req.input)
    except D.DirectiveError as exc:
        raise VoiceError(str(exc)) from exc
    if not opts:
        return req
    if not rest.strip():
        raise VoiceError("directive: there is no text after it")
    data = req.model_dump(exclude_unset=True)
    for k, v in opts.items():
        data.setdefault(k, v)
    data["input"] = rest
    return SpeechRequest(**data)


async def _prepare(req: SpeechRequest) -> _Job:
    """Everything about a request that decides its audio, settled once, so that speech,
    streaming and prerender can never disagree about the cache key."""
    names = library.names()
    if not names:
        raise VoiceError("no voices stored; POST a reference clip to /v1/voices first",
                         status=400)
    req = _apply_directive(req)
    v = library.get(req.voice) if req.voice else library.get(names[0])
    meta = v.read_meta()
    try:
        body, para_opts = D.paragraphs(req.input)
    except D.DirectiveError as exc:
        raise VoiceError(str(exc)) from exc
    kw, label = _emotion_kwargs(req, meta)
    kw.update(_gen_kwargs(req))
    kw["max_text_tokens_per_segment"] = req.max_text_tokens_per_segment
    text = body
    if C.VERSION == "2.5":
        kw["lang"] = req.lang or C.LANG
        if req.speed and abs(req.speed - 1.0) > 1e-3:
            kw["duration_factor"] = round(min(2.0, max(0.5, 1.0 / req.speed)), 3)
        text, _ = LX.apply(text, _lexicon(req.pronunciations))
    else:
        # IndexTTS-2 has no pronunciation markup and would read "<Siobhan|SH IH0 . V AO1 N>"
        # aloud, so keep just the word. speed and lang are not supported and are dropped.
        text = LX.strip(text)
    para_kw: dict[int, dict] = {}
    if para_opts:
        base = {k: x for k, x in req.model_dump(exclude_unset=True).items()
                if k not in _EMO_FIELDS}
        shared = {k: x for k, x in kw.items() if k not in _EMO_KEYS}
        for i, o in para_opts.items():
            pk, _ = _emotion_kwargs(SpeechRequest(**{**base, **o, "input": "x"}), meta)
            para_kw[i] = {**shared, **pk}
        label += f"+{len(para_kw)}para"
    pieces = await _plan(text, kw, C.LONGFORM if req.longform is None else req.longform,
                         force=bool(para_kw))
    params = dict(kw)
    if C.MODEL_TAG:
        params["model"] = C.MODEL_TAG
    fx = meta.get("fx") if meta.get("fx") in FX.PRESETS else None
    if fx:
        params["fx"] = f"{fx}@{FX.VERSION}"
    refs = {kw.get("emo_audio_prompt")} | {p.get("emo_audio_prompt") for p in para_kw.values()}
    for r in sorted(x for x in refs if x):   # re-uploading an emotion clip must invalidate
        params.setdefault("emo_ref_fp", {})[r] = _fingerprint(Path(r))
    if para_kw:
        params["paragraphs"] = {str(i): {k: p[k] for k in _EMO_KEYS if k in p}
                                for i, p in sorted(para_kw.items())}
    if len(pieces) > 1:
        # Long renders get their own key, so one cached by the old method is never
        # served as if it were new.
        params["longform"] = LF.VERSION
    key = cache.key(v.name, text, params, _fingerprint(v.wav))
    return _Job(v, kw, label, text, pieces, params, key, para_kw, fx)


class _Emotions:
    """QwenEmotion readings for a job's pieces, all requested up front. The emotion thread
    reads ahead while synthesis works through earlier pieces, so only the first piece
    waits for it. Identical source text is read once."""

    def __init__(self, job: _Job, parts: list[tuple[str, int]]):
        self.futs: list = []
        seen: dict[str, Any] = {}
        for text, para in parts:
            kw = job.kw_for(para)
            if not kw.get("use_emo_text"):
                self.futs.append(None)
                continue
            src = kw.get("emo_text") or text
            if src not in seen:
                seen[src] = asyncio.ensure_future(engine.emotion_vector(src))
            self.futs.append(seen[src])

    async def kw(self, i: int, kw: dict) -> dict:
        f = self.futs[i]
        if f is None:
            return kw
        out = {k: x for k, x in kw.items() if k not in ("use_emo_text", "emo_text")}
        out["emo_vector"] = await f
        return out

    def cancel(self) -> None:
        for f in self.futs:
            if f is not None and not f.done():
                f.cancel()


# ------------------------------------------------------------------- render timing
# Every IndexTTS call's (audio s, synthesis s), and each voice's (chars, audio s): what clip
# estimates and /health's render_model are fitted to. In memory; a restart starts over from
# C.RENDER_MODEL_DEFAULT.
_calls: deque = deque(maxlen=48)
_voice_cps: dict[str, deque] = {}


def _observe(voice: str, chars: int, audio_s: float, synth_s: float) -> None:
    if audio_s > 0.2 and synth_s > 0:
        _calls.append((audio_s, synth_s))
        _voice_cps.setdefault(voice, deque(maxlen=24)).append((chars, audio_s))


def _fleet_model() -> tuple[float, float]:
    """(seconds per second of audio, seconds per call) from recent calls, once there are
    enough of different lengths to separate the two; until then the measured defaults."""
    if len(_calls) >= 4 and np.ptp([a for a, _ in _calls]) > 1.0:
        a, d = np.array(_calls).T
        rate, fixed = np.polyfit(a, d, 1)
        if rate > 0:
            return float(rate), max(0.0, float(fixed))
    return C.RENDER_MODEL_DEFAULT


def _chars_per_s(voice: str) -> float:
    d = _voice_cps.get(voice)
    if d:
        audio = sum(a for _, a in d)
        if audio > 5.0:
            return sum(c for c, _ in d) / audio
    return C.CHARS_PER_AUDIO_S_DEFAULT


def _render_model_report() -> dict:
    rate, fixed = _fleet_model()
    return {"per_call_s": round(fixed, 2), "per_audio_s": round(rate, 3),
            "fitted_on_calls": len(_calls) if (rate, fixed) != C.RENDER_MODEL_DEFAULT else 0,
            "chars_per_audio_s": {n: round(_chars_per_s(n), 1) for n in library.names()}}


def _parts(job: _Job) -> list[tuple[int, str]]:
    return [(len(p.text), p.pause) for p in job.pieces] or [(len(job.text), "end")]


def _estimate(job: _Job, start: int = 0, done_audio: float = 0.0,
              done_chars: int = 0) -> tuple[float, float]:
    """(audio s, render s) for the job's pieces from `start` on. Once a render has a few
    seconds of its own audio, its own characters-per-second rate is used."""
    rate, fixed = _fleet_model()
    cps = done_chars / done_audio if done_audio > 3.0 else _chars_per_s(job.voice.name)
    pm = {**LF.DEFAULT_PAUSES_MS, **C.PAUSE_MS}
    parts = _parts(job)[start:]
    speech = [c / cps for c, _ in parts]
    pauses = sum(pm.get(k, 0) for _, k in parts) / 1000.0 if len(job.pieces) > 1 else 0.0
    render = sum(rate * a + fixed for a in speech)
    if start == 0 and any(job.kw_for(p).get("use_emo_text") for p in {0, *job.para_kw}):
        render += 2.4               # the first QwenEmotion reading; later ones read ahead
    return sum(speech) + pauses, render


async def _render_piece(job: _Job, text: str, kw: dict,
                        background: bool = False) -> tuple[np.ndarray, int, float]:
    tmp = _mktemp(suffix=".wav", prefix="piece-", dir=C.OUT_DIR)
    try:
        took = await engine.synthesise(job.voice.wav, text, tmp, kw, background=background)
        x, sr = sf.read(str(tmp), dtype="float32", always_2d=True)
        _observe(job.voice.name, len(text), len(x) / sr, took)
        x = x.mean(axis=1)
        if job.fx:
            x = await asyncio.to_thread(FX.apply, x, sr, job.fx)
        return x, sr, took
    finally:
        _cleanup(tmp)


def _gain(voice: str) -> float:
    """The voice's fixed output gain in dB (levels.py); 0 when levels are off or unset."""
    return levels.gain_db(voice) if C.LEVELS else 0.0


def _levelled_copy(src: Path, gain_db: float) -> Path:
    """A temporary copy of a raw render with the voice's gain applied. The phrase cache
    keeps raw audio, so calibration always measures what the model made."""
    dst = _mktemp(suffix=".wav", prefix="level-", dir=C.OUT_DIR)
    try:
        x, sr = sf.read(str(src), dtype="float32", always_2d=True)
        y, _ = LV.apply(x.mean(axis=1), gain_db, C.LEVEL_CEILING_DBFS)
        sf.write(str(dst), y, sr, subtype="PCM_16", format="WAV")
    except BaseException:
        _cleanup(dst)
        raise
    return dst


def _fx_file(path: Path, name: str) -> None:
    """Run a voice's post-effect on a finished single-piece render, in place."""
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    sf.write(str(path), FX.apply(x.mean(axis=1), sr, name), sr, subtype="PCM_16", format="WAV")


async def _render(job: _Job, out: Path, background: bool = False,
                  progress=None) -> tuple[float, int]:
    """Synthesise a job into `out` as one complete WAV. Returns (synthesis s, pieces).

    Each piece takes the engine lock separately, so a short announcement waits behind at
    most one piece of a long render rather than all of it. `background` (clips) also lets
    any waiting live request go first. `progress(i, audio_s, synth_s)` is called after each
    piece and may raise to stop the render there."""
    if len(job.pieces) <= 1:
        emos = _Emotions(job, [(job.text, 0)])
        kw = await emos.kw(0, job.kw_for(0))
        took = await engine.synthesise(job.voice.wav, job.text, out, kw, background=background)
        if job.fx:
            await asyncio.to_thread(_fx_file, out, job.fx)
        a = sf.info(str(out)).duration
        _observe(job.voice.name, len(job.text), a, took)
        if progress:
            progress(0, a, took)
        return took, 1
    emos = _Emotions(job, [(p.text, p.para) for p in job.pieces])
    took, wavs, sr = 0.0, [], 0
    try:
        for i, p in enumerate(job.pieces):
            x, sr, t = await _render_piece(job, p.text, await emos.kw(i, job.kw_for(p.para)),
                                           background=background)
            wavs.append(x)
            took += t
            if progress:
                progress(i, len(x) / sr, t)
    finally:
        emos.cancel()
    y = await asyncio.to_thread(LF.join, wavs, sr, [p.pause for p in job.pieces], C.PAUSE_MS)
    sf.write(str(out), y, sr, subtype="PCM_16", format="WAV")
    return took, len(job.pieces)


def _wav_header(sr: int) -> bytes:
    """PCM16 mono WAV header with both sizes open-ended (0xFFFFFFFF): the length is not
    known until the last piece is rendered. wyoming_openai reads that as 'unbounded'."""
    return (b"RIFF" + struct.pack("<I", 0xFFFFFFFF) + b"WAVE"
            + b"fmt " + struct.pack("<IHHIIHH", 16, 1, 1, sr, sr * 2, 2, 16)
            + b"data" + struct.pack("<I", 0xFFFFFFFF))


def _pcm16(x: np.ndarray) -> bytes:
    return (np.clip(x, -1.0, 1.0) * 32767).astype("<i2").tobytes()


# Seconds of slack kept between a piece being ready and the player reaching it.
LEAD_MARGIN_S = 1.5
# Fixed cost of one IndexTTS-2.5 call before any audio, measured 2026-11-20: a 1.35 s piece
# took 5.29 s, a 15.5 s piece 15.4 s. Used until two pieces have been timed.
CALL_OVERHEAD_S = 3.5


def _render_model(done: list[tuple[float, float]]) -> tuple[float, float]:
    """(seconds of render per second of audio, fixed seconds per call), fitted to the
    (audio s, render s) of the pieces rendered so far.

    One piece cannot separate the two, so the measured overhead is assumed -- but never
    more than half that piece's own render time, so the model always reproduces the piece
    it was fitted to. (Flooring the rate instead predicted a slower render than the one
    just observed, and a faster-than-real-time stream was never released.)"""
    if len(done) >= 2:
        a = np.array([x for x, _ in done])
        d = np.array([y for _, y in done])
        if np.ptp(a) > 1.0:
            rate, fixed = np.polyfit(a, d, 1)
            if rate > 0:
                return float(rate), max(0.0, float(fixed))
    a, d = done[-1]
    fixed = min(CALL_OVERHEAD_S, 0.5 * d)
    return max(0.1, (d - fixed) / max(a, 1e-6)), fixed


def _ready_to_release(buffer_s: float, done: list[tuple[float, float]],
                      remaining_chars: list[int], audio_per_char: float) -> bool:
    """Will a player that starts now never run dry?

    Measured on the first 2.5 deploy: with no lead, a player would have played "Good
    morning." and then waited 13.4 s. Each remaining piece j is predicted to take
    rate x audio + fixed to render, and must be ready before playback reaches it:
    sum(render of pieces up to j) <= buffer + sum(audio before j) - margin, for every j.
    The next piece usually decides it -- the buffer must cover its whole render -- which
    is why one long first paragraph is not enough on its own."""
    if not remaining_chars:
        return True
    rate, fixed = _render_model(done)
    t_render, t_play = 0.0, buffer_s
    for ch in remaining_chars:
        a = ch * audio_per_char
        t_render += rate * a + fixed
        if t_render > t_play - LEAD_MARGIN_S:
            return False
        t_play += a
    return True


async def _stream(job: _Job, use_cache: bool, headers: dict) -> StreamingResponse:
    """Send a long render as each piece is joined, once a lead buffer predicts the player
    will never run dry (_ready_to_release). The first piece renders before the response
    begins, so a failure there is still an ordinary HTTP error; a later failure can only
    end the stream early, which is logged.

    The first sentence is deliberately NOT split off to start sooner: every IndexTTS-2.5
    call costs ~3.5 s before any audio, so a one-sentence opener made first audio later."""
    pieces = job.pieces
    emos = _Emotions(job, [(p.text, p.para) for p in pieces])
    t0 = time.perf_counter()
    try:
        x0, sr, _ = await _render_piece(job, pieces[0].text,
                                        await emos.kw(0, job.kw_for(pieces[0].para)))
    except BaseException:
        emos.cancel()
        raise
    first_wall = time.perf_counter() - t0
    joiner = LF.Joiner(sr, C.PAUSE_MS)
    chars = [len(p.text) for p in pieces]
    gain = _gain(job.voice.name)

    def out(raw: np.ndarray, raw_pcm: bytes) -> bytes:
        """What the player gets: the raw piece with the voice's gain. The peak guard works
        per piece here, since later pieces are not rendered yet."""
        if not gain:
            return raw_pcm
        return _pcm16(LV.apply(raw, gain, C.LEVEL_CEILING_DBFS)[0])

    async def body():
        heard: list[bytes] = []          # raw (before the voice's gain), for the cache
        held: list[bytes] = []
        done: list[tuple[float, float]] = []
        released, audio_s, done_chars = False, 0.0, 0
        try:
            for i, p in enumerate(pieces):
                if i == 0:
                    x, wall = x0, first_wall
                else:
                    t = time.perf_counter()
                    x, _, _ = await _render_piece(job, p.text,
                                                  await emos.kw(i, job.kw_for(p.para)))
                    wall = time.perf_counter() - t
                raw = joiner.add(x, p.pause)
                heard.append(_pcm16(raw))
                c = out(raw, heard[-1])
                a = len(x) / sr
                done.append((a, wall))
                audio_s += a
                done_chars += chars[i]
                if released:
                    yield c
                    continue
                held.append(c)
                if _ready_to_release(audio_s, done, chars[i + 1:], audio_s / max(1, done_chars)):
                    released = True
                    log.info("stream released after %d/%d pieces, %.1f s of audio in hand, "
                             "%.1f s in", i + 1, len(pieces), audio_s, time.perf_counter() - t0)
                    yield _wav_header(sr) + b"".join(held)
                    held = []
            raw = joiner.finish()
            heard.append(_pcm16(raw))
            c = out(raw, heard[-1])
            yield (b"" if released else _wav_header(sr) + b"".join(held)) + c
        except Exception as exc:          # headers are gone; all we can do is stop
            log.warning("stream for %r ended early: %s: %s", job.voice.name,
                        type(exc).__name__, exc)
            return
        finally:
            emos.cancel()
        if C.PHRASE_CACHE and use_cache:
            # cache what was heard before the voice's gain (the cache is always raw; a
            # hit gets the gain on the way out), with real sizes in the header
            tmp = _mktemp(suffix=".wav", prefix="stream-", dir=C.OUT_DIR)
            try:
                pcm = np.frombuffer(b"".join(heard), dtype="<i2")
                sf.write(str(tmp), pcm, sr, subtype="PCM_16", format="WAV")
                cache.put(job.key, tmp)
                cache.index(job.key, job.voice.name, job.text, job.params)
            finally:
                _cleanup(tmp)

    return StreamingResponse(body(), media_type="audio/wav", headers={
        **headers, "X-Cache": "miss" if use_cache and C.PHRASE_CACHE else "bypass",
        "X-Pieces": str(len(pieces)), "X-Stream": "1"})


@app.post("/v1/audio/speech")
async def speech(req: SpeechRequest):
    job = await _prepare(req)
    gain = _gain(job.voice.name)
    headers = {"X-Voice": job.voice.name, "X-Emotion": job.label, "X-Level-dB": f"{gain:+.2f}"}
    # Long text is one-off and personal (briefings): cached only when asked for explicitly.
    use_cache = C.PHRASE_CACHE and req.use_cache and (
        "use_cache" in req.model_fields_set or len(job.text) <= C.CACHE_MAX_CHARS)
    if use_cache:
        hit = cache.get(job.key)
        if hit:
            log.info("speech %s/%s: cache hit", job.voice.name, job.label)
            info = sf.info(str(hit))
            hit_headers = {**headers, "X-Cache": "hit", "X-Synth-Seconds": "0.000",
                           "X-Pieces": str(max(1, len(job.pieces))),
                           "X-Audio-Seconds": f"{info.duration:.3f}", "X-RTF": "0.000"}
            if gain:
                lv = await asyncio.to_thread(_levelled_copy, hit, gain)
                return FileResponse(lv, media_type="audio/wav", filename="speech.wav",
                                    headers=hit_headers, background=BackgroundTask(_cleanup, lv))
            return FileResponse(hit, media_type="audio/wav", filename="speech.wav",
                                headers=hit_headers)

    stream = C.STREAM if req.stream is None else req.stream
    log.info("speech %s/%s: %d piece(s), %s, %d chars%s", job.voice.name, job.label,
             max(1, len(job.pieces)), "stream" if stream and len(job.pieces) > 1 else "buffered",
             len(job.text), "" if use_cache or not req.use_cache else ", not cached (long)")
    if stream and len(job.pieces) > 1:
        return await _stream(job, use_cache, headers)

    out = _mktemp(suffix=".wav", prefix="speech-", dir=C.OUT_DIR)
    try:
        took, n = await _render(job, out)
        if not out.exists() or out.stat().st_size == 0:
            raise HTTPException(500, "synthesis produced no audio")
        info = sf.info(str(out))
        timing = {"X-Synth-Seconds": f"{took:.3f}", "X-Pieces": str(n),
                  "X-Audio-Seconds": f"{info.duration:.3f}",
                  "X-RTF": f"{took/info.duration:.3f}" if info.duration else "na"}
        if use_cache:
            cached = cache.put(job.key, out)            # raw: the gain goes on as it is sent
            cache.index(job.key, job.voice.name, job.text, job.params)
            if gain:
                await asyncio.to_thread(LV.level_file, out, gain, C.LEVEL_CEILING_DBFS)
                return FileResponse(out, media_type="audio/wav", filename="speech.wav",
                                    headers={**headers, "X-Cache": "miss", **timing},
                                    background=BackgroundTask(_cleanup, out))
            _cleanup(out)
            return FileResponse(cached, media_type="audio/wav", filename="speech.wav",
                                headers={**headers, "X-Cache": "miss", **timing})
        if gain:
            await asyncio.to_thread(LV.level_file, out, gain, C.LEVEL_CEILING_DBFS)
        return FileResponse(out, media_type="audio/wav", filename="speech.wav",
                            headers={**headers, "X-Cache": "bypass", **timing},
                            background=BackgroundTask(_cleanup, out))
    except (HTTPException, EngineError, VoiceError):
        _cleanup(out)
        raise
    except Exception as exc:
        _cleanup(out)
        raise HTTPException(500, f"synthesis failed: {type(exc).__name__}: {exc}") from exc


@app.get("/v1/audio/speech")
async def speech_get(
    input: str, voice: str | None = None, emotion: str | None = None,
    emo_alpha: float | None = None, emo_reference: str | None = None,
    speed: float | None = None, lang: str | None = None, stream: bool | None = None,
    use_cache: bool | None = None, num_beams: int | None = None,
):
    """The same synthesis as POST, from a URL, so Home Assistant can hand a media player
    `.../v1/audio/speech?voice=narrator&input=...` and the player streams straight
    from here, with every option the POST body has (pronunciations go inline as markup)."""
    data = {k: x for k, x in dict(input=input, voice=voice, emotion=emotion,
                                   emo_alpha=emo_alpha, emo_reference=emo_reference,
                                   speed=speed, lang=lang, stream=stream,
                                   use_cache=use_cache, num_beams=num_beams).items()
            if x is not None}
    try:
        req = SpeechRequest(**data)
    except ValidationError as exc:
        raise HTTPException(422, exc.errors(include_url=False, include_context=False)) from exc
    return await speech(req)


@app.post("/v1/prerender")
async def prerender(req: PrerenderRequest):
    """Warm the cache for a fixed phrase set.

    This is how announcements become instant: render the household's standard lines once,
    then every later request is a cache hit at a few milliseconds instead of seconds.

    Batch work, so it runs at background priority, like a clip: a live request waiting for
    the engine goes first, and a prerender and a clip take turns. At foreground priority a
    long prerender (HA's clock-time phrases, 2026-11-20) starved a clip for minutes, because
    its next phrase was always already waiting.
    """
    v = library.get(req.voice)
    extra = {"emo_alpha": req.emo_alpha} if "emo_alpha" in req.model_fields_set else {}
    done, skipped, failed, synth_s, label = [], [], [], 0.0, None
    for phrase in req.phrases:
        # The same _prepare as /v1/audio/speech, so a pre-rendered phrase is a hit.
        job = await _prepare(SpeechRequest(input=phrase, voice=v.name, emotion=req.emotion,
                                           lang=req.lang, **extra))
        label = job.label
        if cache.get(job.key):
            skipped.append(phrase)
            continue
        out = _mktemp(suffix=".wav", prefix="pre-", dir=C.OUT_DIR)
        try:
            synth_s += (await _render(job, out, background=True))[0]
            cache.put(job.key, out)
            cache.index(job.key, v.name, job.text, job.params)
            done.append(phrase)
        except Exception as exc:
            failed.append({"phrase": phrase, "error": f"{type(exc).__name__}: {exc}"})
        finally:
            _cleanup(out)
    return {"voice": v.name, "emotion": label, "rendered": len(done),
            "already_cached": len(skipped), "failed": failed,
            "synthesis_seconds": round(synth_s, 1), "cache": cache.stats()}


# ------------------------------------------------------------------------------- clips
# docs/clip-slots.md. No endpoint and no log line ever carries a clip's text.

class _ClipCancelled(Exception):
    pass


def _need_clips() -> None:
    if not C.CLIPS:
        raise HTTPException(404, "clips are off (INDEXTTS_CLIPS=0)")


def _clip_reply(c: Clip) -> dict:
    if c.status == "ready":
        ready_by = c.ready_at
    else:
        ahead = sum(x.eta_s for x in clips.pending() if x is not c and x.created < c.created)
        ready_by = time.time() + ahead + c.eta_s
    return {"id": c.id, "status": c.status, "url": f"/v1/clips/{c.id}.wav",
            "label": c.label, "voice": c.voice, "emotion": c.emotion, "pieces": c.pieces,
            "estimate": {"audio_s": round(c.est_audio_s, 1), "render_s": round(c.est_render_s, 1),
                         "ready_by": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ready_by))}}


async def _run_clip(c: Clip) -> None:
    job, c.job = c.job, None          # from here the text lives only in this frame
    if c.cancelled or job is None:
        return
    c.status, c.started, c.eta_s = "rendering", time.time(), c.est_render_s
    clips.save(c)
    part = clips.part(c.id)
    chars = [n for n, _ in _parts(job)]
    done = {"audio": 0.0, "chars": 0}

    def progress(i: int, audio_s: float, synth_s: float) -> None:
        done["audio"] += audio_s
        c.synth_s += synth_s
        done["chars"] += chars[i]
        c.pieces_done, c.audio_s = i + 1, done["audio"]
        c.eta_s = _estimate(job, i + 1, done["audio"], done["chars"])[1]
        if c.cancelled:
            raise _ClipCancelled
        clips.save(c)

    try:
        await _render(job, part, background=c.priority == "background", progress=progress)
        if c.cancelled:
            raise _ClipCancelled
        gain = _gain(job.voice.name)            # clips are never cached, so level in place
        if gain:
            await asyncio.to_thread(LV.level_file, part, gain, C.LEVEL_CEILING_DBFS)
        dur = sf.info(str(part)).duration
        os.replace(part, clips.wav(c.id))
        c.status, c.ready_at, c.eta_s, c.audio_s = "ready", time.time(), 0.0, dur
        c.expires_at = c.ready_at + c.ttl_s
        clips.save(c)
        log.info("clip %s %s: ready, %.1f s of audio, %.1f s of synthesis in %.1f s "
                 "(estimated %.1f s)", c.id, c.label or "-", dur, c.synth_s,
                 c.ready_at - c.started, c.est_render_s)
        if c.replaces and c.replaces != c.id and clips.delete(c.replaces):
            log.info("clip %s: replaced %s", c.id, c.replaces)
    except _ClipCancelled:
        part.unlink(missing_ok=True)
        log.info("clip %s %s: cancelled after %d/%d piece(s)", c.id, c.label or "-",
                 c.pieces_done, c.pieces)
    except Exception as exc:
        part.unlink(missing_ok=True)
        c.status, c.eta_s = "failed", 0.0
        c.error = f"{type(exc).__name__}: {str(exc)[:200]}"
        c.expires_at = time.time() + FINISHED_KEEP_S
        clips.save(c)
        log.warning("clip %s %s: failed: %s", c.id, c.label or "-", type(exc).__name__)


async def _clip_worker() -> None:
    """One clip at a time, FIFO. Pieces take the engine lock one by one, so live requests
    interleave."""
    while True:
        c = clips.next_queued()
        if c is None:
            _clip_wake.clear()
            await _clip_wake.wait()
            continue
        await _run_clip(c)


async def _clip_janitor() -> None:
    while True:
        await asyncio.sleep(300)
        r = clips.janitor()
        if any(r.values()):
            log.info("clips janitor: %s", r)


@app.post("/v1/clips", status_code=202)
async def clip_submit(req: ClipRequest):
    """Queue a background render. Returns its ID, URL and an honest estimate (202), or the
    existing clip (200) when the same text and settings are already queued or ready."""
    _need_clips()
    job = await _prepare(req.speech())
    dup = clips.find_duplicate(job.key)
    if dup is not None:
        log.info("clip %s %s: repeat submit, returning it (%s)", dup.id, dup.label or "-",
                 dup.status)
        return JSONResponse(_clip_reply(dup), status_code=200)
    if len(clips.pending()) >= C.CLIPS_MAX_QUEUED:
        raise HTTPException(429, f"clip queue is full ({C.CLIPS_MAX_QUEUED} queued or rendering)")
    audio_s, render_s = _estimate(job)
    c = clips.add(job, voice=job.voice.name, emotion=job.label, key=job.key,
                  pieces=max(1, len(job.pieces)), chars=len(job.text),
                  ttl_s=req.ttl_s or C.CLIPS_DEFAULT_TTL_S, label=req.label,
                  priority=req.priority, replaces=req.replaces,
                  est_audio_s=audio_s, est_render_s=render_s, eta_s=render_s)
    log.info("clip %s %s %s/%s: %d piece(s), %d chars, %s, estimate %.0f s", c.id,
             c.label or "-", c.voice, c.emotion, c.pieces, c.chars, c.priority, render_s)
    if _clip_wake is not None:
        _clip_wake.set()
    return _clip_reply(c)


# Before /v1/clips/{clip_id}, which would otherwise match "<id>.wav" too.
@app.api_route("/v1/clips/{clip_id}.wav", methods=["GET", "HEAD"])
async def clip_audio(clip_id: str):
    """The finished WAV, with Content-Length and Range support (FileResponse). 425 with
    Retry-After while it renders: HA plays a clip only once it is ready."""
    _need_clips()
    c = clips.get(clip_id)
    if c is None:
        raise HTTPException(404, "no such clip (unknown, expired or deleted)")
    if c.status in ("queued", "rendering"):
        return JSONResponse({"detail": f"clip is {c.status}", "eta_s": round(c.eta_s)},
                            status_code=425,
                            headers={"Retry-After": str(max(1, math.ceil(c.eta_s)))})
    if c.status != "ready" or not clips.wav(c.id).exists():
        raise HTTPException(404, f"clip {c.status}: {c.error}" if c.error else f"clip {c.status}")
    return FileResponse(clips.wav(c.id), media_type="audio/wav",
                        headers={"Cache-Control": "no-store",
                                 "X-Audio-Seconds": f"{c.audio_s:.3f}"})


@app.get("/v1/clips/{clip_id}")
async def clip_status(clip_id: str):
    _need_clips()
    c = clips.get(clip_id)
    if c is None:
        raise HTTPException(404, "no such clip (unknown, expired or deleted)")
    return c.public()


@app.delete("/v1/clips/{clip_id}", status_code=204)
async def clip_delete(clip_id: str):
    """Delete a clip, or cancel a queued or rendering one (it stops after its current
    piece). The ID is gone at once: later requests get 404."""
    _need_clips()
    c = clips.get(clip_id)
    if c is None or not clips.delete(clip_id):
        raise HTTPException(404, "no such clip (unknown, expired or deleted)")
    log.info("clip %s %s: deleted (was %s)", c.id, c.label or "-", c.status)
    return Response(status_code=204)


# ----------------------------------------------------------------------------- lexicon

@app.get("/v1/lexicon")
async def lexicon_get():
    entries = _lexicon(None)
    return {"path": str(C.LEXICON), "entries": entries, "count": len(entries),
            "error": _lexicon_error,
            "applies": C.VERSION == "2.5",
            "format": "word | ARPAbet phonemes, syllables split by ' . ' (e.g. SH IH0 . V AO1 N)"}


@app.put("/v1/lexicon")
async def lexicon_put(req: LexiconUpdate):
    try:
        new = LX.parse(LX.render(req.entries))
    except LX.LexiconError as exc:
        raise VoiceError(str(exc)) from exc
    merged = new if req.replace else {**_lexicon(None), **new}
    LX.save(C.LEXICON, merged)
    return {"count": len(merged), "entries": merged}


@app.delete("/v1/lexicon/{word}")
async def lexicon_delete(word: str):
    entries = _lexicon(None)
    hit = next((w for w in entries if w.lower() == word.lower()), None)
    if hit is None:
        raise VoiceError(f"'{word}' is not in the lexicon", status=404)
    del entries[hit]
    LX.save(C.LEXICON, entries)
    return {"deleted": hit, "count": len(entries)}
