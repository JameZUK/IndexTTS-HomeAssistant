"""Automatic window selection: given a long clip, find the part worth cloning."""
import numpy as np

from indextts_api import audio as A


def test_short_clip_is_left_alone(tone):
    audio, sr = tone(seconds=9.0)
    a, b, info = A.auto_window(audio, sr, target_s=10.0)
    assert (a, b) == (0, len(audio))
    assert info["method"] == "whole-clip"


def test_picks_the_speech_not_the_silence(tone):
    """Speech in the middle, long silences either side: the window must land on speech."""
    speech, sr = tone(seconds=10.0, level=0.3)
    pad = np.zeros(int(12 * sr), np.float32)
    clip = np.concatenate([pad, speech, pad])

    a, b, info = A.auto_window(clip, sr, target_s=8.0)
    assert info["method"] == "best-window"
    start_s, end_s = a / sr, b / sr
    # entirely inside the speech region (12s..22s), allowing the edge-snap slack
    assert start_s >= 11.0, info
    assert end_s <= 23.0, info
    assert info["speech_coverage"] > 0.5


def test_prefers_the_steadier_passage(tone):
    """One passage level, one wildly varying. The level one should win."""
    sr = 24000
    steady, _ = tone(seconds=10.0, level=0.3)
    t = np.arange(int(10 * sr)) / sr
    wobbly, _ = tone(seconds=10.0, level=0.3)
    wobbly = (wobbly * (0.05 + 0.95 * np.abs(np.sin(2 * np.pi * 0.3 * t)))).astype(np.float32)
    clip = np.concatenate([wobbly, steady])

    a, b, info = A.auto_window(clip, sr, target_s=8.0)
    # the steady half starts at 10 s; the chosen midpoint should sit in it
    assert ((a + b) / 2) / sr > 10.0, info


def test_window_respects_the_target_length(tone):
    audio, sr = tone(seconds=40.0)
    a, b, info = A.auto_window(audio, sr, target_s=10.0)
    chosen = (b - a) / sr
    assert 9.0 <= chosen <= 12.0, info   # target plus edge-snap slack


def test_all_silence_falls_back_without_crashing():
    sr = 24000
    silent = np.zeros(int(30 * sr), np.float32)
    a, b, info = A.auto_window(silent, sr, target_s=10.0)
    assert b > a
    assert info["method"] in ("fallback-head", "best-window")
