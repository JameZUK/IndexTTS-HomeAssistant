"""Request models. Extra fields are rejected so a typo cannot silently do nothing."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from . import config as C

# Besides the eight model emotions: "auto" reads the emotion from the text (QwenEmotion),
# "none" leaves the delivery entirely to the voice's reference clip.
EMOTION_CHOICES = [*C.EMOTIONS, "auto", "none"]


def _check_emotion(v):
    if v is not None and v not in EMOTION_CHOICES:
        raise ValueError(f"emotion must be one of {EMOTION_CHOICES}")
    return v


class SpeechRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    input: str = Field(min_length=1, max_length=8000)
    voice: str | None = None
    model: str | None = None                  # accepted for OpenAI compatibility
    response_format: str = "wav"
    # OpenAI speed (1.0 = normal). IndexTTS-2.5 maps it to duration_factor = 1/speed,
    # within the model's 0.5-2.0; IndexTTS-2 has no rate control and ignores it.
    speed: float | None = Field(None, ge=0.25, le=4.0)
    lang: str | None = None                   # 2.5: EN ZH ZHEN JA ES AR; default INDEXTTS_LANG

    emotion: str | None = None
    emo_vector: list[float] | None = None
    emo_text: str | None = None
    emo_alpha: float = Field(1.0, ge=0.0, le=1.0)
    # Take the emotion from another stored clip ("say it like that one"). Names a voice in
    # the library; its timbre is NOT used, only its delivery, scaled by emo_alpha.
    emo_reference: str | None = None

    # Per-word pronunciation for this request, merged over the lexicon (2.5 only):
    # {"Siobhan": "SH IH0 . V AO1 N"}
    pronunciations: dict[str, str] | None = None

    # Generation settings; None = the server defaults. Beam search is upstream's choice.
    num_beams: int | None = Field(None, ge=1, le=5)
    temperature: float | None = Field(None, gt=0.0, le=2.0)
    top_p: float | None = Field(None, gt=0.0, le=1.0)
    top_k: int | None = Field(None, ge=1, le=200)

    max_text_tokens_per_segment: int = Field(120, ge=20, le=400)
    use_cache: bool = True
    # Cut at sentence/paragraph breaks and join as one take. None = the server default
    # (INDEXTTS_LONGFORM); false gives IndexTTS's own cutting, for A/B comparison.
    longform: bool | None = None
    # Stream a long render piece by piece. None = server default (INDEXTTS_STREAM); false
    # returns one complete WAV with real sizes in its header.
    stream: bool | None = None

    @field_validator("emotion")
    @classmethod
    def _known_emotion(cls, v):
        return _check_emotion(v)

    @field_validator("lang")
    @classmethod
    def _known_lang(cls, v):
        if v is not None and v.upper() not in C.LANGS:
            raise ValueError(f"lang must be one of {list(C.LANGS)}")
        return v.upper() if v else v

    @field_validator("emo_vector")
    @classmethod
    def _vector_shape(cls, v):
        if v is not None:
            if len(v) != 8:
                raise ValueError(f"emo_vector needs exactly 8 values, ordered {C.EMOTIONS}")
            if any(not 0.0 <= x <= 1.0 for x in v):
                raise ValueError("emo_vector values must be between 0 and 1")
        return v

    @field_validator("response_format")
    @classmethod
    def _format(cls, v):
        if v.lower() not in ("wav", "pcm"):
            raise ValueError(f"response_format '{v}' is not supported; this server returns "
                             "wav (there is no ffmpeg on the host to transcode with)")
        return v.lower()


class PrerenderRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    voice: str
    phrases: list[str] = Field(min_length=1, max_length=500)
    emotion: str | None = None
    emo_alpha: float = Field(1.0, ge=0.0, le=1.0)
    lang: str | None = None

    @field_validator("emotion")
    @classmethod
    def _known_emotion(cls, v):
        return _check_emotion(v)

    @field_validator("lang")
    @classmethod
    def _known_lang(cls, v):
        if v is not None and v.upper() not in C.LANGS:
            raise ValueError(f"lang must be one of {list(C.LANGS)}")
        return v.upper() if v else v


class LexiconUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    entries: dict[str, str]          # word -> ARPAbet, e.g. {"Siobhan": "SH IH0 . V AO1 N"}
    replace: bool = False            # true: the lexicon becomes exactly `entries`


# A clip is always a complete WAV, never streamed, and never goes near the phrase cache.
_CLIP_REJECTS = ("use_cache", "stream", "response_format")
_CLIP_FIELDS = {"label", "ttl_s", "replaces", "priority"}


class ClipRequest(SpeechRequest):
    """POST /v1/clips: the speech fields plus the slot's own (docs/clip-slots.md)."""
    label: str | None = Field(None, pattern=r"^[a-z0-9_-]{1,32}$")    # non-secret tag for logs
    ttl_s: int | None = Field(None, ge=60, le=604800)                  # None = server default
    replaces: str | None = Field(None, pattern=r"^[A-Za-z0-9_-]{1,64}$")
    priority: Literal["background", "normal"] = "background"

    @model_validator(mode="before")
    @classmethod
    def _speech_only_fields(cls, data):
        if isinstance(data, dict):
            bad = [k for k in _CLIP_REJECTS if k in data]
            if bad:
                raise ValueError(f"{', '.join(bad)}: not accepted for clips (a clip is always "
                                 "a complete WAV and never uses the phrase cache)")
        return data

    def speech(self) -> SpeechRequest:
        return SpeechRequest(**self.model_dump(exclude_unset=True, exclude=_CLIP_FIELDS),
                             use_cache=False, stream=False)
