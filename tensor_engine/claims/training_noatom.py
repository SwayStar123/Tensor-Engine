"""No atoms at the relu kink beyond step 0 in the fixed-fan-in training theorems.

Lean: statements generated into `formal/TensorEngine/Generated/TrainingNoAtom.lean`; proofs in
`formal/TensorEngine/Proofs/TrainingNoAtom.lean` (lemmas under `formal/TensorEngine/Proofs/TrainingNoAtom/`).
Formalization round 4.

The one-hidden-layer network, fixed input dimension d, T μP SGD steps on a fixed batch, is a row program
(`claims/programs.py`, `training_batch_sgd_limit`): in the limit every row is a deterministic function of its
initial row (u_0, v_0) ~ N(0, I_(d+1)), and the relu case of that theorem assumed that the pre-activation
⟨u_s, ξ_b⟩/√d has no atom at the kink 0 at every step s. For a two-slope activation (relu: slopes 1, 0) this is
proved here, from the structure of the row map: one step is z ↦ (I − η K_w) z, K_w = [[0, w], [wᵀ, 0]], with w
depending on z only through the activation pattern, so the map after s steps is piecewise linear with finitely many
invertible pieces and pulls null sets back to null sets.
"""
from __future__ import annotations

from .core import Claim

AREA = "TrainingNoAtom"
LEAN_IMPORTS: tuple[str, ...] = ("TensorEngine.Proofs.TrainingNoAtom.AdamNoAtom",
                                 "TensorEngine.Proofs.TrainingNoAtom.Sharp")
EXTRA_THEOREMS: tuple[str, ...] = ()


def _lean(text: str) -> str:
    """Spell the two-slope activation pair of the statements."""
    return (text.replace("@φ'", "(Programs.TrainNoAtom.slope α β)")
            .replace("@φ", "(Programs.TrainNoAtom.twoSlope α β)"))


_TWO_SLOPE = ("Two-slope activation φ(x) = α x for x > 0 and β x for x ≤ 0 (`Programs.TrainNoAtom.twoSlope`; relu is "
              "α = 1, β = 0, leaky relu β = slope), with the derivative as torch evaluates it, φ'(x) = α for x > 0 and "
              "β for x ≤ 0 (`slope`; relu' = 1[x > 0], value 0 at the kink). ")

_NONDEG = ("Nondegeneracy (`Programs.TrainNoAtom.NonDeg`): for every step s and every choice of slopes c_b ∈ {α, β} "
           "(an activation pattern), η² ‖Σ_(b<B) θ_(sB+b) c_b ξ_b‖² ≠ B² d, i.e. η |w| ≠ 1 for the vector w = "
           "(1/(B √d)) Σ_b θ_(sB+b) c_b ξ_b of that pattern: finitely many inequalities per step, each excluding one "
           "value of η² for given loss gradients. ")

TRAINING_SGD_PIECEWISE_LINEAR = Claim(
    name="training_sgd_piecewise_linear",
    used_by=("`training_noatom_sgd`: the structure that removes the root-counting obstacle (no fresh Gaussian "
             "coordinate beyond step 0 is needed)"),
    statement=("Exact algebra, every real state, every real input. " + _TWO_SLOPE + "The per-row batch "
               "SGD recursion of `training_batch_sgd_limit` (`Programs.Training.rsB`, one step on the state z = (u, v) "
               "∈ ℝ^(d+1) with loss gradients ϑ_b: `TrainNoAtom.sgStep`, the same formulas as `rsB`) is, for the "
               "two-slope activation, exactly the linear map z ↦ (I − η K_w) z, i.e. u_j ← u_j − η v w_j, v ← v − η "
               "Σ_j w_j u_j, with w = w_S = (1/(B √d)) Σ_b ϑ_b c_b ξ_b (c_b = α if b ∈ S else β) and S = the "
               "activation pattern {b < B : ⟨u, ξ_b⟩/√d > 0} of the current state (`pattern`, `wS`, `Lw`): "
               "piecewise linear, no approximation (Lean: the pieces are indexed by the subsets of range B). (This uses φ(x) = φ'(x) x, i.e. positive "
               "homogeneity of the activation, and that the gradient with respect to u and the one with respect to "
               "v are the same vector w.) Each piece is injective as soon as η² |w_S|² ≠ 1 (v (1 − η² |w|²) = 0 "
               "from (I − η K_w) z = 0)."),
    terms=(),
    lean_identity=_lean("""
∀ {d : ℕ} (α β η : ℝ) (B : ℕ) (ξs : ℕ → Fin d → ℝ) (ϑ : ℕ → ℝ) (z : Fin (d + 1) → ℝ),
  Programs.TrainNoAtom.sgStep @φ @φ' η B ξs ϑ z
    = Programs.TrainNoAtom.Lw η (Programs.TrainNoAtom.wS α β B ξs ϑ (Programs.TrainNoAtom.pattern B ξs z)) z ∧
  ∀ (w : Fin d → ℝ), η ^ 2 * ∑ j, w j ^ 2 ≠ 1 → Function.Injective (Programs.TrainNoAtom.Lw η w)
"""),
)

TRAINING_NOATOM_SGD = Claim(
    name="training_noatom_sgd",
    used_by=("`training_batch_sgd_relu_limit` (discharges the no-atom hypothesis of `training_batch_sgd_limit` at "
             "every step, which was proved only at step 0)"),
    statement=("No atom at the relu kink at every step, in the limit row of batch SGD. " + _TWO_SLOPE + "Setting: "
               "the per-row recursion `Programs.Training.rsB` of T μP SGD steps on the batch ξ_0, ..., ξ_(B-1) "
               "(fixed input dimension d) for ANY real sequence θ of loss gradients (index tB + b), started at the "
               "row (u_0, v_0) ~ N(0, I_(d+1)) (`stdPi`). " + _NONDEG + "Then, for every nonzero input x and every "
               "step t, P(⟨u_t, x⟩/√d = 0) = 0. Proof: one step is piecewise linear with invertible pieces "
               "(`training_sgd_piecewise_linear`), and a map whose every value is one of finitely many invertible "
               "linear maps applied to its argument pulls null sets back to null sets (a finite union of linear "
               "preimages; no measurability of the pieces needed), so the state after t steps is a nonsingular "
               "function of the Gaussian row, and the pre-activation is a nonzero linear functional of that state "
               "(x ≠ 0, `noAtom_zero`). Not covered: the hypothesis is sharp, not removable: if η |w_S| = 1 for a "
               "pattern that occurs, an atom can occur (d = 1, B = 1, ξ = 1, relu, η θ_0 = 1, η θ_1 = −1: "
               "u_2 = 0 on the open set u_0 > 0, v_0 < u_0; `training_noatom_sgd_sharp`, also checked numerically). The "
               "hypothesis is on the θ's as given; `training_batch_sgd_relu_limit` applies it to the limit loss "
               "gradients, `training_batch_sgd_relu_limit_bounded` gives a θ-free sufficient condition."),
    terms=(),
    lean_identity=_lean("""
∀ {d : ℕ} (α β η : ℝ) (B : ℕ) (ξs : ℕ → Fin d → ℝ) (θ : ℕ → ℝ),
  (∀ (s : ℕ) (c : ℕ → ℝ), (∀ b < B, c b = α ∨ c b = β) →
    η ^ 2 * ∑ j, (∑ b ∈ Finset.range B, θ (s * B + b) * c b * ξs b j) ^ 2 ≠ (B : ℝ) ^ 2 * d) →
  ∀ (x : Fin d → ℝ), x ≠ 0 → ∀ t : ℕ,
    Programs.stdPi (d + 1) {r | Programs.Training.hu (Programs.Training.rsB @φ @φ' η B ξs t θ r).1 x = 0} = 0
"""),
)

_LIMIT_CONCLUSION = """
    (∀ (s b : ℕ) (hd_batch_index : b < B),
      Programs.stdPi (d + 1) {r | Programs.Training.hu (Programs.Training.rsB @φ @φ' η B ξs s
      (Programs.Training.thetaStarB @φ @φ' dloss η B ξs) r).1 (ξs b) = 0} = 0) ∧
    (∀ p, Programs.CvP (fun n => Limits.weightLaw n (d + 1))
        (fun _ E => Programs.Training.chiHatB @φ @φ' dloss η B ξs E p)
        (Programs.Training.thetaStarB @φ @φ' dloss η B ξs p)) ∧
    (∀ (t : ℕ) (x : Fin d → ℝ), Programs.CvP (fun n => Limits.weightLaw n (d + 1))
        (fun n E => Programs.Training.out @φ (1 / n) (Programs.Training.trajB @φ @φ' dloss η B ξs E t).1
          (Programs.Training.trajB @φ @φ' dloss η B ξs E t).2 x)
        (∫ r, (Programs.Training.rsB @φ @φ' η B ξs t (Programs.Training.thetaStarB @φ @φ' dloss η B ξs) r).2
          * @φ (Programs.Training.hu (Programs.Training.rsB @φ @φ' η B ξs t
              (Programs.Training.thetaStarB @φ @φ' dloss η B ξs) r).1 x) ∂(Programs.stdPi (d + 1)))) ∧
    (∀ (t : ℕ) (x : Fin d → ℝ), Programs.CvP (fun n => Limits.weightLaw n (d + 1))
        (fun n E => Ops.meanSquare n (fun i => Programs.Training.hid
          (Programs.Training.trajB @φ @φ' dloss η B ξs E t).1 x i - Programs.Training.hid (Programs.Training.Ue E) x i))
        (∫ r, (Programs.Training.hu (Programs.Training.rsB @φ @φ' η B ξs t
            (Programs.Training.thetaStarB @φ @φ' dloss η B ξs) r).1 x - Programs.Training.hu (Fin.init r) x) ^ 2
          ∂(Programs.stdPi (d + 1))))
"""

_LIMIT_TEXT = ("T μP SGD steps on a fixed batch ξ_0, ..., ξ_(B-1) (gradient of the mean loss (1/B) Σ_b ℓ_b(f(ξ_b)), "
               "m = 1/n, lr = η n), one-hidden-layer network x ↦ ⟨v, φ(U x/√d)⟩/n with iid N(0, 1) weights, fixed input "
               "dimension d, executed with the engine's ops (`Programs.Training.trajB`, as in "
               "`training_batch_sgd_limit`, whose per-row recursion, loss-gradient recursion and row-program "
               "limit this uses unchanged). " + _TWO_SLOPE)

TRAINING_BATCH_SGD_RELU_LIMIT = Claim(
    name="training_batch_sgd_relu_limit",
    used_by=("validation (tests/test_claims_training_noatom.py, tests/test_programs_training.py): the Tensor Programs "
             "IV limit of relu batch SGD beyond step 0 with the no-atom hypothesis of `training_batch_sgd_limit` "
             "proved instead of assumed; backs the engine's width exponent 0 for the feature and output change of "
             "a relu network after any fixed number of batch steps"),
    statement=(_LIMIT_TEXT + "In probability as n → ∞, no rate. Hypotheses: ℓ'_b continuous; every training input "
               "ξ_b ≠ 0 (b < B); the nondegeneracy condition on the LIMIT loss gradients θ = χ̊ = `thetaStarB` "
               "(the limit of the realised gradients, computed from the row-law recursion). " + _NONDEG + "Conclusion: "
               "(1) the no-atom hypothesis of `training_batch_sgd_limit` holds at every step s for every training "
               "input (by `training_noatom_sgd`); (2) χ_p → χ̊_p for every p; (3) the output after t steps on any x "
               "converges to E[v^t φ(⟨u^t, x⟩/√d)]; (4) ms(h^t(x) − h^0(x)) converges to E[(⟨u^t − u^0, x⟩/√d)²]. "
               "This is `training_batch_sgd_limit` for the relu-type branch with its hypothesis on the activation "
               "derivative replaced by the (stated) condition on the loss gradients. Not covered: other activations "
               "with kinks (the argument uses φ(x) = φ'(x) x with φ' taking finitely many values, i.e. piecewise "
               "linear through 0); a nondegeneracy violation (η |w| = 1 for an occurring pattern): the condition excludes, "
               "for each η, finitely many values of the θ-dependent quantity η² ‖Σ_b θ_(sB+b) c_b ξ_b‖², and "
               "since θ = χ̊ itself depends on η (and ℓ' is only continuous) nothing is claimed about the set of "
               "bad η (for small η see `training_batch_sgd_relu_limit_bounded`); stated for every step s, not a "
               "finite horizon (`training_batch_sgd_relu_limit_horizon`). Adam: not covered (its update is "
               "not linear on a pattern)."),
    terms=(),
    lean_identity=_lean("""
∀ {d : ℕ} (α β η : ℝ) (dloss : ℕ → ℝ → ℝ) (B : ℕ) (ξs : ℕ → Fin d → ℝ),
  (∀ b, Continuous (dloss b)) → (∀ b < B, ξs b ≠ 0) →
  (∀ (s : ℕ) (c : ℕ → ℝ), (∀ b < B, c b = α ∨ c b = β) →
    η ^ 2 * ∑ j, (∑ b ∈ Finset.range B, Programs.Training.thetaStarB @φ @φ' dloss η B ξs (s * B + b) * c b * ξs b j) ^ 2
      ≠ (B : ℝ) ^ 2 * d) →""" + _LIMIT_CONCLUSION),
)

TRAINING_BATCH_SGD_RELU_LIMIT_BOUNDED = Claim(
    name="training_batch_sgd_relu_limit_bounded",
    used_by=("`training_batch_sgd_relu_limit` with a nondegeneracy condition that does not mention the limit loss "
             "gradients: bounded loss derivative (logistic / cross-entropy: |ℓ'| ≤ 1) and a learning rate below an "
             "explicit threshold"),
    statement=(_LIMIT_TEXT + "Hypotheses: ℓ'_b continuous and |ℓ'_b| ≤ M everywhere; every ξ_b ≠ 0 (b < B); "
               "η² M² γ² Σ_(b<B) Σ_j ξ_bj² < B d with γ = max(|α|, |β|) (relu: γ = 1; equivalently η M γ "
               "· rms(ξ) < 1, rms² = (1/(B d)) Σ_(b,j) ξ_bj², the root mean square coordinate of the batch). Then "
               "every `NonDeg` inequality holds at every step (|θ_p| ≤ M, so η |w_S| ≤ η M γ ‖ξ‖_F/√(B d) < 1 by "
               "Cauchy-Schwarz) and the conclusion of `training_batch_sgd_relu_limit` holds. The threshold is "
               "sufficient, not necessary (the exact condition is the one of `training_batch_sgd_relu_limit`); it is "
               "a condition on the product η M, not an assumption that the update is small in any other sense. The "
               "logistic / cross-entropy loss satisfies the bound with M = 1 for targets in [0, 1] (|σ(f) − y| ≤ 1), "
               "so the condition reads η γ rms(ξ) < 1 (not formalized as a Lean instance). The squared loss is NOT "
               "covered (ℓ' is unbounded): its condition on the limit gradients is checked numerically only "
               "(tests/test_claims_training_noatom.py)."),
    terms=(),
    lean_identity=_lean("""
∀ {d : ℕ} (α β η M : ℝ) (dloss : ℕ → ℝ → ℝ) (B : ℕ) (ξs : ℕ → Fin d → ℝ),
  (∀ b, Continuous (dloss b)) → (∀ b x, |dloss b x| ≤ M) → (∀ b < B, ξs b ≠ 0) →
  η ^ 2 * M ^ 2 * (max |α| |β|) ^ 2 * ∑ b ∈ Finset.range B, ∑ j, ξs b j ^ 2 < B * d →""" + _LIMIT_CONCLUSION),
)

_HORIZON_SGD_CONCLUSION = """
    (∀ (s b : ℕ) (hd_batch_index : b < B) (hd_step_index : s < T),
      Programs.stdPi (d + 1) {r | Programs.Training.hu (Programs.Training.rsB @φ @φ' η B ξs s
      (Programs.Training.thetaStarB @φ @φ' dloss η B ξs) r).1 (ξs b) = 0} = 0) ∧
    (∀ (p : ℕ) (hd_step_index : p ≤ T * B), Programs.CvP (fun n => Limits.weightLaw n (d + 1))
        (fun _ E => Programs.Training.chiHatB @φ @φ' dloss η B ξs E p)
        (Programs.Training.thetaStarB @φ @φ' dloss η B ξs p)) ∧
    (∀ (t : ℕ) (x : Fin d → ℝ) (hd_step_index : t ≤ T),
      Programs.CvP (fun n => Limits.weightLaw n (d + 1))
        (fun n E => Programs.Training.out @φ (1 / n) (Programs.Training.trajB @φ @φ' dloss η B ξs E t).1
          (Programs.Training.trajB @φ @φ' dloss η B ξs E t).2 x)
        (∫ r, (Programs.Training.rsB @φ @φ' η B ξs t (Programs.Training.thetaStarB @φ @φ' dloss η B ξs) r).2
          * @φ (Programs.Training.hu (Programs.Training.rsB @φ @φ' η B ξs t
              (Programs.Training.thetaStarB @φ @φ' dloss η B ξs) r).1 x) ∂(Programs.stdPi (d + 1)))) ∧
    (∀ (t : ℕ) (x : Fin d → ℝ) (hd_step_index : t ≤ T),
      Programs.CvP (fun n => Limits.weightLaw n (d + 1))
        (fun n E => Ops.meanSquare n (fun i => Programs.Training.hid
          (Programs.Training.trajB @φ @φ' dloss η B ξs E t).1 x i - Programs.Training.hid (Programs.Training.Ue E) x i))
        (∫ r, (Programs.Training.hu (Programs.Training.rsB @φ @φ' η B ξs t
            (Programs.Training.thetaStarB @φ @φ' dloss η B ξs) r).1 x - Programs.Training.hu (Fin.init r) x) ^ 2
          ∂(Programs.stdPi (d + 1))))
"""

TRAINING_BATCH_SGD_RELU_LIMIT_HORIZON = Claim(
    name="training_batch_sgd_relu_limit_horizon",
    used_by=("`training_batch_sgd_relu_limit` for a finite horizon: the nondegeneracy condition is needed only for "
             "the first T steps, so a degenerate step after the horizon does not affect the statement"),
    statement=(_LIMIT_TEXT + "Horizon: T steps, 0 < B. In probability as n → ∞, no rate. Hypotheses: ℓ'_b continuous; "
               "every training input ξ_b ≠ 0 (b < B); the nondegeneracy condition on the LIMIT loss gradients "
               "θ = χ̊ = `thetaStarB`, for the steps s < T only (`NonDegBelow`): for every s < T and every choice of "
               "slopes c_b ∈ {α, β}, η² ‖Σ_(b<B) θ_(sB+b) c_b ξ_b‖² ≠ B² d. Conclusion: (1) the limit "
               "pre-activations of the training inputs have no atom at 0 at the steps s < T; (2) χ_p → χ̊_p for "
               "p ≤ T B; (3) the output on any x after t ≤ T steps → E[v^t φ(⟨u^t, x⟩/√d)]; (4) ms(h^t(x) − h^0(x)) → "
               "E[(⟨u^t − u^0, x⟩/√d)²], t ≤ T. The relu-type proof of `training_batch_sgd_limit` is run with the "
               "no-atom hypothesis restricted to the horizon (the rows after t steps read the kink only at steps "
               "< t; `Programs.Training.rowProg_limit`, `batchSGD_limit_of_rule_le`). Not covered: Adam "
               "(`training_adam_relu_limit_horizon`)."),
    terms=(),
    lean_identity=_lean("""
∀ {d : ℕ} (α β η : ℝ) (dloss : ℕ → ℝ → ℝ) (B : ℕ) (ξs : ℕ → Fin d → ℝ) (T : ℕ),
  ∀ (hr_at_least_one_term : 0 < B), (∀ b, Continuous (dloss b)) → (∀ b < B, ξs b ≠ 0) →
  (∀ s < T, ∀ (c : ℕ → ℝ), (∀ b < B, c b = α ∨ c b = β) →
    η ^ 2 * ∑ j, (∑ b ∈ Finset.range B, Programs.Training.thetaStarB @φ @φ' dloss η B ξs (s * B + b) * c b * ξs b j) ^ 2
      ≠ (B : ℝ) ^ 2 * d) →""" + _HORIZON_SGD_CONCLUSION),
)

_HORIZON_ADAM_CONCLUSION = """
    (∀ (s b : ℕ) (hd_batch_index : b < B) (hd_step_index : s < T),
      Programs.stdPi (d + 1) {r | Programs.Training.hu (Programs.Training.rsA @φ @φ' η ε β₁ β₂ B ξs s
      (Programs.Training.thetaStarA @φ @φ' dloss η ε β₁ β₂ B ξs) r).u (ξs b) = 0} = 0) ∧
    (∀ (p : ℕ) (hd_step_index : p ≤ T * B), Programs.CvP (fun n => Limits.weightLaw n (d + 1))
        (fun _ E => Programs.Training.chiHatA @φ @φ' dloss η ε β₁ β₂ B ξs E p)
        (Programs.Training.thetaStarA @φ @φ' dloss η ε β₁ β₂ B ξs p)) ∧
    (∀ (t : ℕ) (x : Fin d → ℝ) (hd_step_index : t ≤ T),
      Programs.CvP (fun n => Limits.weightLaw n (d + 1))
        (fun n E => Programs.Training.out @φ (1 / n)
          (Programs.Training.trajA @φ @φ' dloss η ε β₁ β₂ B ξs E t).U
          (Programs.Training.trajA @φ @φ' dloss η ε β₁ β₂ B ξs E t).v x)
        (∫ r, (Programs.Training.rsA @φ @φ' η ε β₁ β₂ B ξs t
            (Programs.Training.thetaStarA @φ @φ' dloss η ε β₁ β₂ B ξs) r).v
          * @φ (Programs.Training.hu (Programs.Training.rsA @φ @φ' η ε β₁ β₂ B ξs t
              (Programs.Training.thetaStarA @φ @φ' dloss η ε β₁ β₂ B ξs) r).u x) ∂(Programs.stdPi (d + 1)))) ∧
    (∀ (t : ℕ) (x : Fin d → ℝ) (hd_step_index : t ≤ T),
      Programs.CvP (fun n => Limits.weightLaw n (d + 1))
        (fun n E => Ops.meanSquare n (fun i => Programs.Training.hid
          (Programs.Training.trajA @φ @φ' dloss η ε β₁ β₂ B ξs E t).U x i
          - Programs.Training.hid (Programs.Training.Ue E) x i))
        (∫ r, (Programs.Training.hu (Programs.Training.rsA @φ @φ' η ε β₁ β₂ B ξs t
            (Programs.Training.thetaStarA @φ @φ' dloss η ε β₁ β₂ B ξs) r).u x
          - Programs.Training.hu (Fin.init r) x) ^ 2 ∂(Programs.stdPi (d + 1))))
"""

TRAINING_ADAM_RELU_LIMIT_HORIZON = Claim(
    name="training_adam_relu_limit_horizon",
    used_by=("validation (tests/test_claims_training_noatom.py): the Tensor Programs IV limit of T Adam steps of a "
             "relu-type network with the no-atom hypothesis of `training_adam_multistep_limit` proved instead of "
             "assumed, in the regime a_T < 1 (the Adam update, as a function of the initial row, is a contraction "
             "perturbation of the identity)"),
    statement=("T μP Adam steps on a fixed batch (the shipped bias-corrected EMA Adam, lr η, ε/n on every tensor, "
               "`Programs.Training.trajA`, as in `training_adam_multistep_limit`, whose per-row recursion `rsA` and "
               "row-program limit this uses), one-hidden-layer network, fixed input dimension d. " + _TWO_SLOPE +
               "Horizon T steps, 0 < B. In probability as n → ∞, no rate. Hypotheses: 0 ≤ β₁ < 1, 0 < β₂ < 1, ε > 0; "
               "ℓ'_b continuous; 0 ≤ M with |χ̊_p| ≤ M for the limit loss gradients χ̊ = `thetaStarA` at p < T B (this holds "
               "whenever |ℓ'_b| ≤ M everywhere, e.g. logistic loss, since χ̊_p = ℓ'_b(·); `thetaStarA_bound`; it is "
               "a condition on the limit, checkable from the row-law recursion); ξ_b ≠ 0; and the SMALL LEARNING "
               "RATE condition a_T < 1, "
               "where (a_s, μ_s, ν_s) = `Programs.TrainNoAtom.lipSeq R η β₁ β₂ ε s` with R = `wBound` = M γ "
               "Σ_(b<B) Σ_j |ξ_bj| / (B √d), γ = max(|α|, |β|): a_0 = μ_0 = ν_0 = 0 and, with g_s = R (1 + a_s), "
               "μ_(s+1) = β₁ μ_s + (1 − β₁) g_s, ν_(s+1) = √β₂ ν_s + √(1 − β₂) g_s, a_(s+1) = a_s + |η| "
               "(μ_(s+1) + K_(s+1) ν_(s+1)) / ((1 − β₁^(s+1)) ε), K the moment-cone constant `momK` (K_0 = 0, "
               "K_(s+1) = β₁ K_s/√β₂ + (1 − β₁)/√(1 − β₂)); informal remark, not proved: a_T = O(|η| R T²/ε) for fixed β, so the condition "
               "says that η times the gradient's Lipschitz constant over ε, summed over the horizon, is below 1, "
               "so it excludes the sign-like regime ε → 0 and large η. Conclusion: (1) the limit pre-activations of "
               "the training inputs have no atom at 0 at the steps s < T; (2) χ_p → χ̊_p for p ≤ T B; (3) the output "
               "on any x after t ≤ T steps and (4) ms(h^t(x) − h^0(x)) converge, t ≤ T, to their row-program limits "
               "(`thetaStarA`). Proof: with the activation pattern frozen the row recursion is a map of the initial "
               "row built from K_w z = (v w, ⟨w, u⟩), Adam's moments and the coordinate update, whose Lipschitz "
               "constants in the sup norm are bounded by the recursion above (`fz_lip`; the update (m/c₁)/(N/c₂ + "
               "ε) is (|Δm| + K|ΔN|)/(c₁ ε)-Lipschitz on the cone |m| ≤ K N, `adamCoord_lip`); z_T − z_0 is then "
               "a_T-Lipschitz, so the frozen map is antilipschitz and pulls null sets back to null sets "
               "(`NS_of_contraction`); the actual row follows the frozen map of its own pattern history, so the "
               "preimage of the hyperplane ⟨u, x⟩ = 0 lies in a finite union of null sets. Not covered: the exact "
               "(sharp) condition, a_T < 1 is a sufficient condition (the true exceptional set for Adam is not "
               "characterized: SGD's is, `training_noatom_sgd`); no ε → 0 sign limit."),
    terms=(),
    lean_identity=_lean("""
∀ {d : ℕ} (α β η ε β₁ β₂ M : ℝ) (dloss : ℕ → ℝ → ℝ) (B : ℕ) (ξs : ℕ → Fin d → ℝ) (T : ℕ),
  ∀ (hr_at_least_one_term : 0 < B), (∀ b, Continuous (dloss b)) → 0 ≤ M →
  (∀ p < T * B, |Programs.Training.thetaStarA @φ @φ' dloss η ε β₁ β₂ B ξs p| ≤ M) → (∀ b < B, ξs b ≠ 0) →
  ∀ (hf_optimizer_betas : 0 ≤ β₁) (hf_optimizer_betas : β₁ < 1),
  0 < β₂ → ∀ (hf_optimizer_betas : β₂ < 1), 0 < ε →
  (Programs.TrainNoAtom.lipSeq (Programs.TrainNoAtom.wBound α β M B ξs) η β₁ β₂ ε T).1 < 1 →""" + _HORIZON_ADAM_CONCLUSION),
)

TRAINING_NOATOM_SGD_SHARP = Claim(
    name="training_noatom_sgd_sharp",
    used_by=("`training_noatom_sgd`, `training_batch_sgd_relu_limit`: shows the nondegeneracy condition cannot be "
             "dropped from the no-atom statement"),
    statement=("Sharpness of the nondegeneracy condition of `training_noatom_sgd`. Configuration: d = 1, B = 1, "
               "ξ_0 = 1, relu (α = 1, β = 0), any η ≠ 0, loss gradients θ_0 = 1/η, θ_1 = −1/η (`thetaBad`; zero "
               "afterwards; any later values). (1) The nondegeneracy inequality fails at step 0 for the all-active "
               "pattern: η² θ_0² ξ² = 1 = B² d. (2) The row recursion `rsB` after two steps has a pre-activation "
               "that is exactly 0 on the open set {u_0 > 0, v_0 < u_0} (u_1 = u_0 − v_0, v_1 = v_0 − u_0, "
               "u_2 = u_1 + v_1 = 0), which has positive N(0, I_2) measure: an atom at the kink at step 2. So the "
               "no-atom conclusion needs the stated condition on the loss gradients; whether such gradients arise as "
               "limit loss gradients of a continuous loss is a separate question: such an ℓ' exists because the step-1 "
               "limit output E[v₁ relu(u₁)] ≈ −0.91 ≠ 0 differs from the step-0 one (Monte Carlo, not proved in "
               "Lean), so a continuous ℓ' can take the values 1/η and −1/η at the two limit outputs. The example sits "
               "exactly on the boundary η |w| = 1 of the `training_batch_sgd_relu_limit_bounded` condition (M = "
               "1/η, γ = 1, rms(ξ) = 1), which is consistent with that condition being sufficient and with the "
               "boundary being where atoms can appear."),
    terms=(),
    lean_identity=_lean("""
∀ η : ℝ, η ≠ 0 →
  (∃ c : ℕ → ℝ, (∀ b < 1, c b = 1 ∨ c b = 0) ∧
    η ^ 2 * ∑ j : Fin 1, (∑ b ∈ Finset.range 1, Programs.TrainNoAtom.thetaBad η (0 * 1 + b) * c b
      * (fun _ : Fin 1 => (1 : ℝ)) j) ^ 2 = ((1 : ℕ) : ℝ) ^ 2 * ((1 : ℕ) : ℝ)) ∧
  Programs.stdPi (1 + 1) {r | Programs.Training.hu (Programs.Training.rsB (Programs.TrainNoAtom.twoSlope 1 0)
    (Programs.TrainNoAtom.slope 1 0) η 1 (fun _ => fun _ : Fin 1 => (1 : ℝ)) 2 (Programs.TrainNoAtom.thetaBad η) r).1
    (fun _ => 1) = 0} ≠ 0
"""),
)

CLAIMS: tuple[Claim, ...] = (TRAINING_SGD_PIECEWISE_LINEAR, TRAINING_NOATOM_SGD, TRAINING_BATCH_SGD_RELU_LIMIT,
                             TRAINING_BATCH_SGD_RELU_LIMIT_BOUNDED, TRAINING_BATCH_SGD_RELU_LIMIT_HORIZON,
                             TRAINING_ADAM_RELU_LIMIT_HORIZON, TRAINING_NOATOM_SGD_SHARP)
