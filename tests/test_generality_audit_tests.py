"""Generality audit 2, area tests: xfail demonstrations (strict: a fix flips them)."""
import pytest

from tests.test_attention_mask_signals import POWERLESS


@pytest.mark.xfail(strict=True, reason="GA2-T-1: 22 attention-mask nulls are skipped as powerless: the detector cannot fire on them")
def test_every_attention_mask_null_is_powered():
    """A wrong prediction must fail the shipped check (module docstring, "nulls"): a null whose calibration z is under
    the limit plus norm.ppf(POWER) sqrt(2) is skipped, so the check passes the wrong rule there."""
    assert {family: sorted(cells) for family, cells in POWERLESS.items() if cells} == {}
