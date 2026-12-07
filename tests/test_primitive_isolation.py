"""A rule patched on a registered primitive instance does not outlive its test: the polluter runs, then the victims
(a planted mutant) in file order."""
from fractions import Fraction

from experiments.fuzz import mutants
from tensor_engine import primitives


def test_polluter_patches_a_rule_on_the_instance(monkeypatch):
    act = primitives.PRIMITIVES["act"]
    monkeypatch.setattr(act, "forward", act.forward)
    assert "forward" in vars(act)


def test_a_mutant_can_be_planted_after_the_polluter():
    with mutants.planted(mutants.Mutant("act", "forward", Fraction(1, 2))):
        assert "forward" in vars(primitives.PRIMITIVES["act"])
    assert "forward" not in vars(primitives.PRIMITIVES["act"])

