"""`format_table`'s compact cells: an undetermined coefficient prints a code (after its determined part where only
gamma_D is open), one footnote per distinct reason, under a one-line summary."""
from fractions import Fraction

import tensor_engine as te
from tensor_engine.model_zoo.models import mlp

UNASSERTED = te.TrainingScale.noise_dominated(duration_exponent=None)


def _table(opt) -> tuple[dict, list[str]]:
    rules = te.parameterize(te.derive_for(mlp(depth=2, biases=False), opt), opt, training=UNASSERTED)
    return rules, te.format_table(rules).splitlines()


def test_an_open_duration_power_renders_the_batch_power_and_one_footnote():
    """Adam's lr and decay without gamma_D: their B and width powers printed, the D power open (decay against it),
    every such cell sharing the footnote of their one reason."""
    rules, lines = _table(te.ADAM)
    assert lines[0] == ("3 parameters (3 stepped): 15 coefficients determined, 6 up to gamma_D, 0 undetermined; "
                        "1 open reason below; 0 rules refused")
    hidden = lines[4].split()
    assert hidden[:4] == ["W_h1", "hidden", "x", "hidden"]
    assert "B^(1/2) n^-1 D^gamma_D ?1" in lines[4] and "B^(1/2) n D^(-1-gamma_D) ?1" in lines[4]
    assert rules["W_h1"].lr.along("batch") == Fraction(1, 2) and rules["W_h1"].lr.along("tokens") is None
    notes = [line for line in lines if line.startswith("?")]
    assert notes == [f"?1 {rules['W_h1'].lr.reason}"]


def test_undetermined_cells_print_a_code_and_their_reason_once():
    rules, lines = _table(te.MUON)
    assert [line.split()[-5:-2] for line in lines[3:6]] == [["?1", "?1", "?1"]] * 3
    assert [line for line in lines if line.startswith("?")] == [f"?1 {rules['W_in'].lr.reason}"]
    assert "9 undetermined; 1 open reason below" in lines[0]
