"""Engine soundness: the engine's point for bias-free depth-k MLPs is executed-maximal and lexicographically maximal
(proved at every depth k >= 1); under the shipped deterministic lr and eps it is stable and maximal at every k.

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
            "MLPs, one step of normalised SGD or Adam's first step, proved at every depth: the point it returns is "
            "executed-maximal and the lexicographic maximum (engine order) of the executed stable / feasible set; no "
            "engine rule computes from it")

SOUNDNESS_STAGE1 = Claim(
    name="soundness_stage1",
    used_by=_USED_BY,
    statement=("Stage 1 at every depth k >= 1. Bias-free MLP with k hidden layers, one d-dimensional input x != 0 "
               "(batch 1), scalar readout, Gaussian init, one step of normalised SGD or Adam's first step with eps = "
               "eps0 rms(g), eps0 > 0; phi strictly increasing and odd or one-signed, C^1 with phi, phi' Lipschitz "
               "and phi' vanishing on a null set; l C^1 with l'(0) != 0 and a null zero set of l'; positive "
               "constants (`Soundness.Hyp`). The point x* is the engine's (`derive_for(mlp(k, act, biases=False), "
               "SGD / ADAM)`) by a test at k <= 8 (`tests/test_claims_soundness.py`), not by a certificate. It is "
               "executed-maximal (every weight's local action is Theta_P(1)); it is the lexicographic maximum, in the "
               "engine's order (`solve._objective_order`), of the executed feasible set (every probe O_P(1), plus the "
               "stated desiderata) and of the stability set alone; and the gradient RMS of each layer at x* is "
               "Theta_P(n^gradExp). Proof: iterated rank-two Gaussian conditioning of each hidden "
               "matrix over its uses in the step, laws of large numbers over iid row families with random parameters "
               "and a random step function, and the sign of each layer's limit by pairing (strictly increasing phi, "
               "odd or one-signed). Not stated: more than one step; batches; the shipped lr for the lexicographic "
               "part (see `soundness_shipped_xstar`); phi taking both signs without being odd (false at one "
               "constant: for phi = 1 + logsigmoid the readout's coherent term vanishes at one hidden step "
               "constant); other graph classes."),
    terms=(),
    lean_identity="Soundness.Stage1",
)

SOUNDNESS_INIT_FACTS = Claim(
    name="soundness_init_facts",
    used_by=_USED_BY,
    statement=("The init-level facts about the executed depth-k MLP at x*, for every k and every `Hyp` setup: DeepInit "
               "(each hidden activation has RMS bounded below in probability and bounded normalised fourth moment, "
               "each pre-activation RMS bounded below), BackpropInit (n rms(df/dh_m) bounded below), BackpropDeloc "
               "(the backward signal's normalised fourth "
               "moment is tight, at any exponents agreeing with x*'s init up to layer m) and NonDeg (at every width "
               "n >= 1 and every exponent vector, a layer's gradient RMS and l'(f0) are nonzero with probability one). "
               "Proof: layer-by-layer Gaussian conditioning, rank-one "
               "conditioning for the transposed use, a law of large numbers with random parameters."),
    terms=(),
    lean_identity=("∀ k, Soundness.DeepInit k ∧ Soundness.BackpropInit k ∧ Soundness.BackpropDeloc k ∧ "
                   "Soundness.NonDeg k"),
)

SOUNDNESS_HYP_WITNESS = Claim(
    name="soundness_hyp_witness",
    used_by=_USED_BY,
    statement=("`Soundness.Hyp` is satisfiable by an odd and by a one-signed activation: phi = arctan and phi = "
               "softplus = log(1 + e^y), with l(y) = (y - 1)^2 / 2, any depth k >= 1, any input x != 0, positive "
               "constants, eps0 > 0 and either optimizer, satisfy every field (strictly increasing, odd resp. "
               "one-signed (>= 0), C^1, Lipschitz, Lipschitz derivative with no zero, l C^1 with l'(0) = -1 and a "
               "null zero set of l')."),
    terms=(),
    lean_identity=("∀ (k d : ℕ), 1 ≤ k → ∀ (x : Fin d → ℝ), x ≠ 0 → ∀ (c : Soundness.Coord k → ℝ), "
                   "(∀ i, 0 < c i) → ∀ (ε₀ : ℝ), 0 < ε₀ → ∀ (opt : Soundness.Opt), "
                   "Soundness.Hyp (⟨x, Real.arctan, fun y => (y - 1) ^ 2 / 2, opt, c, ε₀⟩ : Soundness.Setup k d) ∧ "
                   "Soundness.Hyp (⟨x, fun y => Real.log (1 + Real.exp y), fun y => (y - 1) ^ 2 / 2, opt, c, ε₀⟩ : "
                   "Soundness.Setup k d)"),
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
               "and each action is at least a normalised run's. Only x* is claimed: the lexicographic maximality of "
               "`soundness_stage1` is false in shipped coordinates (executed counterexample: k = 1, tanh, sigma_in = "
               "0, input lr exponent mu - gradExp = 2 > 1, sigma_out = -2: every probe O(1) and the step not lazy; "
               "numerical, not in Lean)."),
    terms=(),
    lean_identity=("∀ k (d : ℕ) (S : Soundness.Setup k d), Soundness.Hyp S → "
                   "(∀ q, Soundness.BigOP (Soundness.law k d) "
                   "(S.shipProbe (Soundness.gradExp k) (Soundness.xstar k) q) 0) ∧ "
                   "∀ l, Soundness.ThetaP (Soundness.law k d) "
                   "(S.shipProbe (Soundness.gradExp k) (Soundness.xstar k) (.action l)) 0"),
)

CLAIMS: tuple[Claim, ...] = (SOUNDNESS_STAGE1, SOUNDNESS_INIT_FACTS, SOUNDNESS_HYP_WITNESS, SOUNDNESS_SHIPPED_XSTAR)

__all__ = claim_exports(globals())
