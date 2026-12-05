"""Pronunciation lexicon: parsing and markup. No model needed."""
import pytest

from indextts_api import lexicon as LX


def test_parse_and_render_round_trip():
    text = "# names\nSiobhan | SH IH0 . V AO1 N\nNiamh  |  n iy1 v\n"
    e = LX.parse(text)
    assert e == {"Siobhan": "SH IH0 . V AO1 N", "Niamh": "N IY1 V"}
    assert LX.parse(LX.render(e)) == e


@pytest.mark.parametrize("bad", ["Siobhan S IY1", "Siobhan | SH IH0 ! V", "| S IY1"])
def test_bad_lines_are_rejected_with_their_line_number(bad):
    with pytest.raises(LX.LexiconError, match="line 1"):
        LX.parse(bad)


def test_whole_words_only_case_insensitive_spelling_kept():
    out, applied = LX.apply("siobhan, Siobhans and SIOBHAN.", {"Siobhan": "SH IH0 . V AO1 N"})
    assert out == "<siobhan|SH IH0 . V AO1 N>, Siobhans and <SIOBHAN|SH IH0 . V AO1 N>."
    assert applied == ["Siobhan"]


def test_existing_markup_is_left_alone():
    out, _ = LX.apply("<Siobhan|S IY0 . OW1 . B AH0 N> and Siobhan", {"Siobhan": "SH IH0 . V AO1 N"})
    assert out == "<Siobhan|S IY0 . OW1 . B AH0 N> and <Siobhan|SH IH0 . V AO1 N>"


def test_longer_entries_win():
    e = {"Niamh": "N IY1 V", "Niamh Rose": "N IY1 V . R OW1 Z"}
    out, _ = LX.apply("Niamh Rose is up; Niamh too.", e)
    assert out == ("<Niamh Rose|N IY1 V . R OW1 Z> is up; "
                   "<Niamh|N IY1 V> too.")


def test_missing_file_is_an_empty_lexicon(tmp_path):
    assert LX.load(tmp_path / "nope.txt") == {}


def test_save_then_load(tmp_path):
    p = tmp_path / "lex.txt"
    LX.save(p, {"Siobhan": "SH IH0 . V AO1 N"})
    assert LX.load(p) == {"Siobhan": "SH IH0 . V AO1 N"}
