"""Engine soundness: for the one-hidden-layer MLP the engine's point is executed-maximal and lexicographically maximal.

Lean: statements generated into `formal/TensorEngine/Generated/Soundness.lean`; proofs in
`formal/TensorEngine/Proofs/Soundness.lean` from `formal/TensorEngine/Soundness/` (statements `Basic`, `Statement`;
the engine's point `xstar` is tied to `solve.derive` by `tests/test_soundness_statement.py`). No rule computes from
these claims and they have no exponent reading."""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "Soundness"
LEAN_IMPORTS: tuple[str, ...] = ("TensorEngine.Soundness.Basic",)
LEAN_OPENS: tuple[str, ...] = ()
EXTRA_THEOREMS: tuple[str, ...] = ()

_USED_BY = "the engine's derivation for MLPs (`solve.derive`, `solve._objective_order`)"

SOUNDNESS_STAGE1_ONE = Claim(
    name="soundness_stage1_one",
    used_by=_USED_BY,
    statement=("Stage 1 at depth one. One hidden layer, d-dimensional input x != 0, scalar readout, Gaussian init, one "
               "step of normalised SGD or Adam's first step with eps = eps0 rms(g), eps0 > 0; phi odd, strictly "
               "increasing, C^1 with phi, phi' Lipschitz and phi' vanishing on a null set; l C^1 with l'(0) != 0 and a "
               "null zero set of l'; positive constants (`Soundness.Hyp`). The engine's point x* "
               "(`derive_for(mlp(1, act, biases=False), SGD / ADAM)`) is executed-maximal (every weight's local action "
               "is Theta_P(1)); it is the lexicographic maximum, in the engine's order (`solve._objective_order`), of "
               "the executed feasible set (every probe O_P(1), plus the stated desiderata) and of the stability set "
               "alone; and the gradient RMS of each layer at x* is Theta_P(n^gradExp). Not stated: more than one "
               "step; the shipped deterministic lr (normalised SGD is used; transfer is open); depth k >= 2 "
               "(unconditionally); the general-graph EndGoal is a schema."),
    terms=(),
    lean_identity="Soundness.Stage1One",
)

SOUNDNESS_STAGE1_OF_DEEP_FACTS = Claim(
    name="soundness_stage1_of_deep_facts",
    used_by=_USED_BY,
    statement=("Every depth reduces to isolated facts about the executed network at x*. For every k, `DeepFacts k` "
               "implies `Stage1At k` (the statement of `soundness_stage1_one` at depth k). `DeepFacts k` is: DeepInit "
               "(init activations have RMS bounded below and bounded normalised fourth moment), BackpropInit "
               "(n rms(df/dh_m) bounded below at init), BackpropDeloc (backward signals delocalised at init), NonDeg "
               "(a weight's gradient and l'(f0) vanish with probability -> 0), Coherence (the readout's coherent "
               "coefficient bounded away from 0), ChangeLower (each hidden activation after the first changes by "
               "Theta(1)) and OutChange (the output changes by Theta(1)); all at x*, for every `Hyp` setup."),
    terms=(),
    lean_identity="∀ k, Soundness.DeepFacts k → Soundness.Stage1At k",
)

CLAIMS: tuple[Claim, ...] = (SOUNDNESS_STAGE1_ONE, SOUNDNESS_STAGE1_OF_DEEP_FACTS)

__all__ = claim_exports(globals())
