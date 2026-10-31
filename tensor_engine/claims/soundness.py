"""Engine soundness: the engine's point for depth-k MLPs is executed-maximal and lexicographically maximal (k = 1;
every k from three one-step limit facts).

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

SOUNDNESS_INIT_FACTS = Claim(
    name="soundness_init_facts",
    used_by=_USED_BY,
    statement=("The init-level facts about the executed depth-k MLP at x*, for every k and every `Hyp` setup: DeepInit "
               "(each hidden activation has RMS bounded below in probability and bounded normalised fourth moment), "
               "BackpropInit (n rms(df/dh_m) bounded below), BackpropDeloc (the backward signal's normalised fourth "
               "moment is tight, at any exponents agreeing with x*'s init up to layer m) and NonDeg (a weight's "
               "gradient and l'(f0) vanish with probability 0). Proof: layer-by-layer Gaussian conditioning, rank-one "
               "conditioning for the transposed use, a law of large numbers with random parameters."),
    terms=(),
    lean_identity=("∀ k, Soundness.DeepInit k ∧ Soundness.BackpropInit k ∧ Soundness.BackpropDeloc k ∧ "
                   "Soundness.NonDeg k"),
)

SOUNDNESS_STAGE1_OF_STEP = Claim(
    name="soundness_stage1_of_step",
    used_by=_USED_BY,
    statement=("Every depth from the one-step limit facts at x*: for every k, Coherence k (the readout's coherent "
               "coefficient (1/n) sum_j Z_out,j Delta phi(h_(k-1))_j is bounded away from 0), ChangeLower k (each "
               "hidden activation after the first changes by Theta(1)) and OutChange k (the output changes by "
               "Theta(1)) imply `Stage1At k` (the statement of `soundness_stage1_one` at depth k); at k = 2, "
               "Coherence 2 and OutChange 2 suffice. Open: these three facts for k >= 2 (a depth-k one-step program "
               "and the sign induction of findings 2026-10-31; docs/todo.md)."),
    terms=(),
    lean_identity=("(∀ k, Soundness.Coherence k → Soundness.ChangeLower k → Soundness.OutChange k → "
                   "Soundness.Stage1At k) ∧ (Soundness.Coherence 2 → Soundness.OutChange 2 → Soundness.Stage1At 2)"),
)

CLAIMS: tuple[Claim, ...] = (SOUNDNESS_STAGE1_ONE, SOUNDNESS_INIT_FACTS, SOUNDNESS_STAGE1_OF_STEP)

__all__ = claim_exports(globals())
