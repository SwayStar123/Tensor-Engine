"""Engine soundness: the engine's point for depth-k MLPs is executed-maximal and lexicographically maximal (k = 1 and
k = 2 proved; every k from the readout coherence, the output change and the middle layers' changes, open for k >= 3);
under the shipped deterministic lr and eps it is stable and maximal at every k.

Lean: statements generated into `formal/TensorEngine/Generated/Soundness.lean`; proofs in
`formal/TensorEngine/Proofs/Soundness.lean` from `formal/TensorEngine/Soundness/` (statements `Basic`, `Statement`;
the engine's point `xstar` is tied to `solve.derive` by `tests/test_claims_soundness.py`). No rule computes from
these claims and they have no exponent reading."""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "Soundness"
LEAN_IMPORTS: tuple[str, ...] = (
    "TensorEngine.Soundness.Basic", "Mathlib.Analysis.SpecialFunctions.Trigonometric.Arctan")
LEAN_OPENS: tuple[str, ...] = ()
EXTRA_THEOREMS: tuple[str, ...] = ()

_USED_BY = ("verification of `solve.derive`'s output (its exponents, `solve._objective_order`) for bias-free depth-k "
            "MLPs, one step of normalised SGD or Adam's first step, proved at k <= 2: the point it returns is the "
            "executed network's maximal-update point; no engine rule computes from it")

SOUNDNESS_STAGE1_ONE = Claim(
    name="soundness_stage1_one",
    used_by=_USED_BY,
    statement=("Stage 1 at depth one. One hidden layer, one d-dimensional input x != 0 (batch 1), scalar readout, "
               "Gaussian init, one step of normalised SGD or Adam's first step with eps = eps0 rms(g), eps0 > 0; phi "
               "odd, strictly increasing, C^1 with phi, phi' Lipschitz and phi' vanishing on a null set; l C^1 with "
               "l'(0) != 0 and a null zero set of l'; positive constants (`Soundness.Hyp`). The engine's point x* "
               "(`derive_for(mlp(1, act, biases=False), SGD / ADAM)`) is executed-maximal (every weight's local action "
               "is Theta_P(1)); it is the lexicographic maximum, in the engine's order (`solve._objective_order`), of "
               "the executed feasible set (every probe O_P(1), plus the stated desiderata) and of the stability set "
               "alone; and the gradient RMS of each layer at x* is Theta_P(n^gradExp). Not stated: more than one "
               "step; the shipped deterministic lr and eps (normalised steps are used; at x* see "
               "`soundness_shipped_xstar`); depth k >= 3 "
               "(`soundness_stage1_two` is depth two); the general-graph EndGoal is a schema."),
    terms=(),
    lean_identity="Soundness.Stage1At 1",
)

SOUNDNESS_STAGE1_TWO = Claim(
    name="soundness_stage1_two",
    used_by=_USED_BY,
    statement=("Stage 1 at depth two, unconditionally: the statement of `soundness_stage1_one` for the MLP with two "
               "hidden layers (W_in, an n x n hidden matrix, the readout). The readout coherence and the output "
               "change at x* are bounded away from 0 (`coherence_two`, `outChange_two`): rank-two Gaussian "
               "conditioning of the hidden matrix (its forward use W_h u, its transposed use in backprop, then its use "
               "W_h u' on the moved input, conditioned after the first two), laws of large numbers over two iid row "
               "families with random parameters and a random step function, and the sign of the limit by pairing "
               "arguments (odd strictly increasing phi)."),
    terms=(),
    lean_identity="Soundness.Stage1At 2",
)

SOUNDNESS_INIT_FACTS = Claim(
    name="soundness_init_facts",
    used_by=_USED_BY,
    statement=("The init-level facts about the executed depth-k MLP at x*, for every k and every `Hyp` setup: DeepInit "
               "(each hidden activation has RMS bounded below in probability and bounded normalised fourth moment), "
               "BackpropInit (n rms(df/dh_m) bounded below), BackpropDeloc (the backward signal's normalised fourth "
               "moment is tight, at any exponents agreeing with x*'s init up to layer m) and NonDeg (at every width "
               "n >= 1 and every exponent vector, a layer's gradient RMS and l'(f0) are nonzero with probability one). "
               "Proof: layer-by-layer Gaussian conditioning, rank-one "
               "conditioning for the transposed use, a law of large numbers with random parameters."),
    terms=(),
    lean_identity=("∀ k, Soundness.DeepInit k ∧ Soundness.BackpropInit k ∧ Soundness.BackpropDeloc k ∧ "
                   "Soundness.NonDeg k"),
)

SOUNDNESS_STAGE1_OF_STEP = Claim(
    name="soundness_stage1_of_step",
    used_by=_USED_BY,
    statement=("Every depth from the one-step limit facts at x*. For every k, Coherence k (the readout's coherent "
               "coefficient (1/n) sum_j Z_out,j Delta phi(h_(k-1))_j is bounded away from 0 in probability) alone "
               "gives x* executed-maximal, the lexicographic maximum of the stability set in the engine's order, and "
               "the gradient RMS of each layer Theta_P(n^gradExp). With ChangeLower k (each hidden activation strictly "
               "between the first and the last changes by Theta(1); the last follows from Coherence k, the first is "
               "proved) and OutChange k (the output changes by Theta(1)) it gives `Stage1At k` (the statement of "
               "`soundness_stage1_one` at depth k); ChangeLower k is vacuous for k <= 2. Open: Coherence k and "
               "OutChange k for k >= 3 (a depth-k one-step program and the sign induction of findings 2026-10-31, "
               "a conjecture checked numerically; docs/todo.md)."),
    terms=(),
    lean_identity=("(∀ k, Soundness.Coherence k → ∀ (d : ℕ) (S : Soundness.Setup k d), Soundness.Hyp S → "
                   "S.Maximal (Soundness.xstar k) ∧ Soundness.LexMax {p | S.Stable p} (Soundness.order k) "
                   "(Soundness.xstar k) ∧ ∀ l, Soundness.ThetaP (Soundness.law k d) (S.gradRms (Soundness.xstar k) l) "
                   "(Soundness.gradExp k l)) ∧ "
                   "(∀ k, Soundness.Coherence k → Soundness.ChangeLower k → Soundness.OutChange k → "
                   "Soundness.Stage1At k)"),
)

SOUNDNESS_HYP_WITNESS = Claim(
    name="soundness_hyp_witness",
    used_by=_USED_BY,
    statement=("`Soundness.Hyp` is satisfiable: phi = arctan, l(y) = (y - 1)^2 / 2, any depth k >= 1, any input "
               "x != 0, positive constants, eps0 > 0 and either optimizer satisfy every field (strictly increasing, "
               "odd, C^1, Lipschitz, Lipschitz derivative with no zero, l C^1 with l'(0) = -1 and a null zero set of "
               "l')."),
    terms=(),
    lean_identity=("∀ (k d : ℕ), 1 ≤ k → ∀ (x : Fin d → ℝ), x ≠ 0 → ∀ (c : Soundness.Coord k → ℝ), "
                   "(∀ i, 0 < c i) → ∀ (ε₀ : ℝ), 0 < ε₀ → ∀ (opt : Soundness.Opt), "
                   "Soundness.Hyp (⟨x, Real.arctan, fun y => (y - 1) ^ 2 / 2, opt, c, ε₀⟩ : Soundness.Setup k d)"),
)

SOUNDNESS_SHIPPED_XSTAR = Claim(
    name="soundness_shipped_xstar",
    used_by=("verification of the hyperparameters the engine ships for bias-free depth-k MLPs at its point (SGD lr "
             "exponent mu - grad_peak, Adam lr exponent mu and eps exponent grad): one step of either is stable and "
             "maximal; no engine rule computes from it"),
    statement=("The shipped deterministic lr and eps at x*, at every depth k and for every `Hyp` setup: one step of "
               "SGD at lr c n^(mu - gradExp) on the raw gradient, or Adam's first step at lr c n^mu with eps = "
               "eps0 n^gradExp (`Setup.shipStep`, gradExp the engine's gradient exponent), from the init at x*: every "
               "probe is O_P(1) and every weight's local action is Theta_P(1). Per draw the shipped step is a "
               "normalised step with a random step constant (SGD) or relative eps (Adam), set by the gradient's RMS "
               "over n^gradExp, which is Theta_P(1) at x*: stability holds for any step with layer RMS O_P(n^mu), "
               "and each action is at least a normalised run's. Only x* is claimed: the lexicographic maximality of `soundness_stage1_one` is false in shipped "
               "coordinates (executed counterexample: k = 1, tanh, sigma_in = 0, input lr exponent mu - gradExp = 2 > "
               "1, sigma_out = -2: every probe O(1) and the step not lazy)."),
    terms=(),
    lean_identity=("∀ k (d : ℕ) (S : Soundness.Setup k d), Soundness.Hyp S → "
                   "(∀ q, Soundness.BigOP (Soundness.law k d) "
                   "(S.shipProbe (Soundness.gradExp k) (Soundness.xstar k) q) 0) ∧ "
                   "∀ l, Soundness.ThetaP (Soundness.law k d) "
                   "(S.shipProbe (Soundness.gradExp k) (Soundness.xstar k) (.action l)) 0"),
)

CLAIMS: tuple[Claim, ...] = (SOUNDNESS_STAGE1_ONE, SOUNDNESS_STAGE1_TWO, SOUNDNESS_INIT_FACTS, SOUNDNESS_STAGE1_OF_STEP,
                             SOUNDNESS_HYP_WITNESS, SOUNDNESS_SHIPPED_XSTAR)

__all__ = claim_exports(globals())
