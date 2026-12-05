"""Long-form planning and joining. Pure numpy and text, so no GPU or model.

The faults these guard against were measured on a real 46 s render (2026-11-20): cuts at a
comma inside a sentence, a +3 dB / +6..11 semitone jump across each cut, 200 ms of digital
zeros dropped into a noisy voice's -33.5 dBFS room tone, and paragraph breaks ignored.
"""
import math

import numpy as np
import pytest

from indextts_api import longform as L

SR = 22050
BRIEFING = (
    "Good morning. It's Friday the twentieth of November, and it's going to be a cold one: "
    "four degrees right now, rising to nine by mid-afternoon, with a fair chance of rain "
    "after about three o'clock, so you'll want a coat if you're heading out later.\n\n"
    "You've got two things in the calendar today. The boiler service is booked for ten "
    "thirty, and the engineer has asked that someone is in to let them through the side "
    "gate, because the front path is still blocked by the skip. Then at four, there's the "
    "school pickup, which is your turn this week.\n\n"
    "The bins go out tonight. It's the green recycling bin and the food caddy, not the "
    "black bin, which was last week.\n\n"
    "Overnight, the house was quiet. The back door was locked at eleven fifteen, the garage "
    "stayed shut, and nobody rang the doorbell. Is there anything else you'd like me to "
    "check before you go?"
)


def words(s: str) -> int:
    """Stand-in tokenizer: about 1.5 tokens a word, which is close to the real one."""
    return math.ceil(len(s.split()) * 1.5)


# ------------------------------------------------------------------------------ sentences

def test_abbreviations_and_initials_do_not_end_a_sentence():
    s = L.split_sentences("Dr. Smith called at 3.30 today. J. Bloggs did not. Mr. Jones, e.g. him.")
    assert s == ["Dr. Smith called at 3.30 today.", "J. Bloggs did not.",
                 "Mr. Jones, e.g. him."]


def test_question_and_exclamation_end_sentences_and_keep_quotes():
    s = L.split_sentences('Is it raining? "No!" she said. Fine.')
    assert s == ["Is it raining?", '"No!"', "she said.", "Fine."]


def test_a_bare_line_is_closed_so_templated_text_does_not_run_on():
    s = L.split_sentences("Weather: cold\nBins: green and food\nDone.")
    assert s == ["Weather: cold.", "Bins: green and food.", "Done."]


# ------------------------------------------------------------------------------- planning

def test_short_text_is_one_piece():
    assert L.plan("The garage door is closed.", words) == [
        L.Piece("The garage door is closed.", "end")]


def test_every_paragraph_ends_a_piece_and_gets_a_paragraph_pause():
    pieces = L.plan(BRIEFING, words, budget=120)
    assert [p.pause for p in pieces] == ["paragraph", "paragraph", "paragraph", "end"]
    assert pieces[1].text.startswith("You've got two things")
    assert pieces[2].text.startswith("The bins go out tonight.")


def test_no_cut_falls_inside_a_sentence_when_the_sentences_fit():
    """The original fault: IndexTTS cut at '...ten thirty,' | 'and the engineer...'."""
    for budget in (40, 60, 120):
        for p in L.plan(BRIEFING, words, budget=budget):
            if p.pause != "clause":
                assert p.text.rstrip("\"')").endswith((".", "?", "!")), (budget, p)


def test_pieces_never_exceed_the_budget():
    for budget in (30, 45, 60, 120):
        for p in L.plan(BRIEFING, words, budget=budget):
            assert words(p.text) <= budget, (budget, p)


def test_sentences_are_packed_not_emitted_one_by_one():
    pieces = L.plan(BRIEFING, words, budget=120)
    assert len(pieces) == 4                     # one per paragraph, not one per sentence


def test_an_over_budget_sentence_is_cut_at_a_clause_near_its_middle():
    long = ("This sentence keeps going with one clause after another, because templated "
            "text sometimes runs on, and the planner has to cut it somewhere sensible, "
            "rather than at an arbitrary token, which is what the model would otherwise do.")
    pieces = L.plan(long, words, budget=30)
    assert len(pieces) >= 2
    assert all(p.pause == "clause" for p in pieces[:-1]) and pieces[-1].pause == "end"
    assert all(p.text.endswith(",") for p in pieces[:-1])     # cut after a comma
    assert all(words(p.text) <= 30 for p in pieces)
    assert " ".join(p.text for p in pieces) == long           # nothing lost or reordered


def test_a_hyphenated_word_is_never_a_cut_point():
    s = ("It will rise to nine by mid-afternoon and stay there until well after the "
         "school run has finished and everyone is home again for the evening")
    for p in L.plan(s, words, budget=20):
        assert not p.text.startswith("afternoon")


def test_the_last_piece_never_asks_for_a_pause():
    assert L.plan(BRIEFING, words, budget=120)[-1].pause == "end"


# -------------------------------------------------------------------------------- joining

def speechlike(seconds: float, level_db: float, bed_db: float, seed: int = 0) -> np.ndarray:
    """Bursts of harmonic 'speech' at level_db with pauses on a noise bed at bed_db --
    the shape of a real render, including a voice that carries its reference's room."""
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    t = np.arange(n) / SR
    voiced = sum(np.sin(2 * np.pi * 130 * k * t) / k for k in (1, 2, 3))
    env = ((t % 1.0) < 0.75).astype(np.float32)          # 750 ms talk, 250 ms pause
    sig = voiced / np.sqrt(np.mean(voiced ** 2)) * 10 ** (level_db / 20) * env
    bed = rng.normal(0, 10 ** (bed_db / 20), n)
    return (sig + bed).astype(np.float32)


def gap_level_db(y: np.ndarray, start_s: float, dur_s: float) -> float:
    seg = y[int(start_s * SR): int((start_s + dur_s) * SR)]
    return 20 * np.log10(np.sqrt(np.mean(seg ** 2)) + 1e-12)


def longest_zero_run(y: np.ndarray) -> int:
    best = run = 0
    for z in (y == 0.0):
        run = run + 1 if z else 0
        best = max(best, run)
    return best


def test_no_digital_silence_in_the_joins():
    wavs = [speechlike(3.0, -14, -35, s) for s in range(3)]
    y = L.join(wavs, SR, ["paragraph", "sentence", "end"])
    assert longest_zero_run(y) < int(0.005 * SR)


@pytest.mark.parametrize("bed_db", [-35.0, -90.0])
def test_the_gap_carries_the_voices_own_bed_whatever_it_is(bed_db):
    """A noisy reference leaves a -33.5 dBFS bed in the pauses; a clean one leaves
    -90. The fill must match each, not impose either."""
    wavs = [speechlike(3.0, -14, bed_db, s) for s in range(2)]
    y = L.join(wavs, SR, ["paragraph", "end"], pause_ms={"paragraph": 400})
    gap_start = len(wavs[0]) / SR + 0.05             # inside the gap, clear of the fades
    assert abs(gap_level_db(y, gap_start, 0.25) - bed_db) < 3.0


def test_pieces_are_brought_to_one_level():
    wavs = [speechlike(3.0, -10, -60, 1), speechlike(3.0, -16, -60, 2)]
    out = L.match_levels(wavs, SR)
    a, b = (L.speech_level_db(w, SR) for w in out)
    assert abs(a - b) < 0.5


def test_level_matching_is_bounded():
    """A piece that is genuinely quiet (a whisper emotion) is not dragged up by 20 dB."""
    wavs = [speechlike(3.0, -10, -60, 1), speechlike(3.0, -30, -80, 2)]
    out = L.match_levels(wavs, SR, max_gain_db=4.0)
    before = [L.speech_level_db(w, SR) for w in wavs]
    after = [L.speech_level_db(w, SR) for w in out]
    assert all(abs(x - y) <= 4.01 for x, y in zip(before, after))


def test_the_pause_is_as_long_as_asked():
    wavs = [speechlike(2.0, -14, -60, s) for s in range(2)]
    pause = 350
    y = L.join(wavs, SR, ["paragraph", "end"], pause_ms={"paragraph": pause}, xfade_ms=12)
    expected = len(wavs[0]) + len(wavs[1]) + int(SR * pause / 1000)
    assert abs(len(y) - expected) <= 2


def test_joins_do_not_click():
    """The biggest sample-to-sample step anywhere must be no worse than in the pieces
    themselves: a click is a step far larger than the signal ever makes."""
    wavs = [speechlike(2.0, -12, -35, s) for s in range(3)]
    y = L.join(wavs, SR, ["sentence", "paragraph", "end"])
    worst_in_pieces = max(np.max(np.abs(np.diff(w))) for w in wavs)
    assert np.max(np.abs(np.diff(y))) <= worst_in_pieces * 1.5


def test_a_single_piece_passes_through_untouched():
    w = speechlike(2.0, -14, -40, 3)
    assert np.array_equal(L.join([w], SR, ["end"]), w)


def test_output_never_clips():
    wavs = [np.clip(speechlike(2.0, -1, -40, s) * 1.3, -1, 1) for s in range(2)]
    y = L.join(wavs, SR, ["paragraph", "end"])
    assert np.max(np.abs(y)) <= 0.98 + 1e-6


def test_pieces_with_no_pauses_still_get_a_fill_not_silence():
    t = np.arange(int(2.0 * SR)) / SR
    tone = (0.2 * np.sin(2 * np.pi * 150 * t)).astype(np.float32)    # no pause anywhere
    y = L.join([tone, tone], SR, ["paragraph", "end"])
    assert longest_zero_run(y) < int(0.005 * SR)


# ------------------------------------------------------------------ streaming and markup

def test_the_incremental_joiner_matches_the_batch_join():
    """What a stream plays must be what join() would have produced, sample for sample,
    when both level-match to the same target."""
    wavs = [speechlike(2.0, -14 + i, -40, i) for i in range(3)]
    pauses = ["sentence", "paragraph", "end"]
    batch = L.join(wavs, SR, pauses)
    target = float(np.median([L.speech_level_db(w, SR) for w in wavs]))
    j = L.Joiner(SR, target_db=target)
    streamed = np.concatenate([j.add(w, p) for w, p in zip(wavs, pauses)] + [j.finish()])
    assert np.allclose(batch, streamed, atol=1e-6)


def test_the_joiner_holds_back_only_a_crossfade():
    j = L.Joiner(SR)
    w = speechlike(2.0, -14, -40, 0)
    first = j.add(w, "paragraph")
    assert len(first) == len(w) - j.xf


def test_markup_is_never_split_and_never_counted_as_a_sentence_end():
    text = "Ask <Siobhan|SH IH0 . V AO1 N> about it. Then tell <Niamh|N IY1 V> too."
    pieces = L.plan(text, words, budget=6)
    joined = " ".join(p.text for p in pieces)
    assert "<Siobhan|SH IH0 . V AO1 N>" in joined and "<Niamh|N IY1 V>" in joined
    assert all(p.text.count("<") == p.text.count(">") for p in pieces)
