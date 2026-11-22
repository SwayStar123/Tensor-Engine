from fractions import Fraction

from tests.release_coord import LLAMA_WIDTHS, _criteria, _derivation, release_stage1_baselines


def test_coord_compares_a_quantity_whose_violations_hold_along_width(_derivation):
    """μP's residual multiplier 1 outgrows the stream over depth only (L^1/2): a width slope rests on nothing violated,
    so every row is compared (at the registered widths, which identify the logits' tie, `coord.law_drops`)."""
    derivation = _derivation("mup")
    assert derivation.unsound and not derivation.unsound_along({"width": Fraction(1)})
    for row in _criteria("mup", derivation, LLAMA_WIDTHS).values():
        assert row["undetermined"] is None and row["violations"] == []
