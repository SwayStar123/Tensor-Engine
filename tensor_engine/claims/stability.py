"""Stability of programs under mean-square perturbations: the operator norm of a Gaussian matrix,
programs whose inputs are approximately rowwise (round 3).

Lean: statements generated into `formal/TensorEngine/Generated/Stability.lean`; proofs in
`formal/TensorEngine/Proofs/Stability.lean` (lemmas under `formal/TensorEngine/Proofs/Programs/Stability/`:
`Net` (ε-nets of the unit ball by volume), `Reduce` (operator norm from a net), `Tail` (Gaussian tail of a
bilinear form), `OpNorm`, `Basic` / `Perturb` / `Transfer` / `Program` (program stability)).

These claims are the toolkit for programs that are NOT NETSOR⊤ programs on the nose but are close to one in mean
square: Adam's entrywise update of an n x n matrix, non-smooth nonlinearities (relu) approximated by smooth ones,
inputs that only approximately depend rowwise on earlier G-vars. No rule computes from them and they have no
exponent reading.
"""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "Stability"
LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.MeasureTheory.Integral.Bochner.Basic",
                                 "TensorEngine.Proofs.Limits.Defs",
                                 "TensorEngine.Proofs.Programs.General.X.Base")
LEAN_OPENS = ("MeasureTheory",)
EXTRA_THEOREMS: tuple[str, ...] = ()

_MATS = ("M square n x n matrices with iid N(0, 1) entries (one iid family over all entries, `Programs.matsLaw`), "
         "matrix w being `Programs.blk Ws w`")

_PROGRAMS = ("Two NETSOR⊤ programs with abstract input maps (`Programs.GenX.gvarsT`) run on the SAME matrices "
             "(" + _MATS + "), with the same matrix map mat and transpose map tr, and input maps X, X' "
             "(`Programs.GenX.InMap`: the input x̃^k of instruction k is a deterministic function, given n, of "
             "the whole array of the earlier G-vars of its own program: it does not depend on the matrices "
             "directly and uses no other randomness; any such function is allowed, no measurability, "
             "pseudo-Lipschitz or rowwise structure is assumed); "
             "instruction k computes g^k = `Ops.linear (1/√n) W_(mat k) x̃^k`, or `Ops.linearT (1/√n) W_(mat k) "
             "x̃^k` (Wᵀ) when tr k. ms(v) = (1/n) Σ_i v_i² (`Programs.Stab.ms`); \"V → 0 in mean square in "
             "probability\" (`Programs.Stab.MsToZero`) means P(ms(V) ≥ ε) → 0 as n → ∞ for every ε > 0, P the "
             "(outer) measure of the bad set under `Programs.matsLaw`; a scalar Y → 0 (or Y → c) in probability means "
             "P(|Y| ≥ ε) → 0 (P(|Y - c| ≥ ε) → 0) for every ε > 0, with the same outer measure.")

GAUSSIAN_MATRIX_OPERATOR_NORM = Claim(
    name="gaussian_matrix_operator_norm",
    used_by=("program stability (`program_stability`, `program_stability_quantitative`): the bound "
             "ms(W x / √n) ≤ C² ms(x) behind every perturbation estimate of a program through a Gaussian matrix"),
    statement=("For " + _MATS + ", every n and every w: the probability that W_w/√n has operator norm "
               "(Euclidean) greater than 8, i.e. that Σ_i (Σ_j W_ij v_j / √n)² ≤ 64 Σ_j v_j² fails for some v "
               "(`Programs.Stab.OpNormLe`), is at most (81 e^(-8))^n; since 81 e^(-8) < 1 it tends to 0 as "
               "n → ∞. Exact finite-n bound, no hypothesis. Proof: a (1/4)-net of the Euclidean unit ball with at "
               "most 9^n points (a maximal (1/4)-separated set; Haar measure of balls scales as r^n); "
               "‖A‖ ≤ max_(u,v in net) uᵀ A v / (1 - 2/4); for fixed u, v in the unit ball uᵀ W v ~ N(0, ‖u‖²‖v‖²) "
               "with variance ≤ 1 so P(uᵀ W v ≥ 4 √n) ≤ e^(-8n) (Chernoff with the Gaussian mgf); union bound over "
               "the ≤ 81^n pairs. The constant 8 is what this argument gives; the sharp constant is 2 + o(1) "
               "(validation: tests/test_claims_stability.py measures ≈ 2)."),
    terms=(),
    lean_identity="""
∀ (M : ℕ) (w : Fin M),
  (∀ n : ℕ, Programs.matsLaw M n {Ws | ¬ Programs.Stab.OpNormLe (fun i j => Programs.blk Ws w i j / Real.sqrt n) 8}
      ≤ ENNReal.ofReal ((81 * Real.exp (-8)) ^ n)) ∧
  Filter.Tendsto (fun n => Programs.matsLaw M n
      {Ws | ¬ Programs.Stab.OpNormLe (fun i j => Programs.blk Ws w i j / Real.sqrt n) 8}) Filter.atTop (nhds 0)
""",
)

PROGRAM_STABILITY = Claim(
    name="program_stability",
    used_by=("Adam on n x n matrices, relu via smoothing, and removing nondegeneracy hypotheses (round 3): "
             "transfer the master theorem of a NETSOR⊤ program to a program whose inputs are only close to it in "
             "mean square"),
    statement=("(1) " + _PROGRAMS + " Hypothesis: for every k < K, IF every earlier G-var difference "
               "g^s - g'^s (s < k; columns of the programs run to K instructions) → 0 in mean square in "
               "probability, THEN the input difference x̃^k - x̃'^k (inputs computed from each program's own "
               "earlier G-vars) → 0 in mean square in probability. Conclusion: every G-var difference "
               "g^s - g'^s, s < K, → 0 in mean square in probability. Proof: induction over instructions; "
               "g^k - g'^k = (1/√n) W (x̃^k - x̃'^k) (also for Wᵀ: ‖Wᵀ‖ = ‖W‖), so on the event "
               "‖W/√n‖ ≤ 8 (`gaussian_matrix_operator_norm`) ms(g^k - g'^k) ≤ 64 ms(x̃^k - x̃'^k); a union bound "
               "handles the bad event. "
               "(2) Transfer of averages: for any two width-indexed random arrays G, G' (n rows, K columns, "
               "functions of the matrices) such that every column difference G_s - G'_s → 0 in mean square in "
               "probability, and the mean squared row norm (1/n) Σ_i ‖G_i‖² (‖·‖ the sup norm of the row in ℝ^K) of the "
               "FIRST array is bounded in "
               "probability (for every δ > 0 there is B with P((1/n) Σ_i ‖G_i‖² > B) ≤ δ for all large n; e.g. "
               "when it converges in probability, as the master theorem gives for f = ‖·‖²), and any f "
               "pseudo-Lipschitz of degree 1, |f u - f v| ≤ L (1 + ‖u‖ + ‖v‖) ‖u - v‖ (sup norm, "
               "`Limits.PseudoLipschitz f L 1`): (1/n) Σ_i f(G'_i) - (1/n) Σ_i f(G_i) → 0 in probability (P(|·| ≥ ε) "
               "→ 0, outer measure). Proof: "
               "Cauchy-Schwarz, |difference|² ≤ L² · 3 (1 + 4 S + Δ) Δ with S the mean squared row norm and Δ "
               "the sum of the column mean squares. Degree p > 1 test functions are not covered (they would need "
               "higher moments of G' - G)."),
    terms=(),
    lean_identity="""
(∀ {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (X X' : Programs.GenX.InMap) (K : ℕ),
  (∀ k < K, (∀ s : Fin K, (s : ℕ) < k → Programs.Stab.MsToZero (fun n Ws i =>
        Programs.GenX.gvarsT mat tr X n K Ws i s - Programs.GenX.gvarsT mat tr X' n K Ws i s)) →
      Programs.Stab.MsToZero (fun n Ws => Programs.GenX.xin X (Programs.GenX.gvarsT mat tr X n k Ws) k
        - Programs.GenX.xin X' (Programs.GenX.gvarsT mat tr X' n k Ws) k)) →
  ∀ s : Fin K, Programs.Stab.MsToZero (fun n Ws i =>
    Programs.GenX.gvarsT mat tr X n K Ws i s - Programs.GenX.gvarsT mat tr X' n K Ws i s)) ∧
(∀ {M K : ℕ} (G G' : (n : ℕ) → (Programs.Idx M n → ℝ) → Fin n → Fin K → ℝ),
  (∀ s : Fin K, Programs.Stab.MsToZero (fun n Ws i => G n Ws i s - G' n Ws i s)) →
  (∀ δ : ENNReal, 0 < δ → ∃ B : ℝ, ∀ᶠ n in Filter.atTop,
      Programs.matsLaw M n {Ws | B < (∑ i, ‖G n Ws i‖ ^ 2) / n} ≤ δ) →
  ∀ (f : (Fin K → ℝ) → ℝ) (L : ℝ), Limits.PseudoLipschitz f L 1 → ∀ ε : ℝ, ∀ (hd_positive_tolerance : 0 < ε),
    Filter.Tendsto (fun n => Programs.matsLaw M n
      {Ws | ε ≤ |(∑ i, f (G' n Ws i)) / n - (∑ i, f (G n Ws i)) / n|}) Filter.atTop (nhds 0))
""",
)

PROGRAM_STABILITY_QUANTITATIVE = Claim(
    name="program_stability_quantitative",
    used_by=("relu via smoothing (round 3): a program approximated by programs whose input error only vanishes "
             "as a smoothing parameter → 0; the G-var error is then bounded by 64 times the input error bound"),
    statement=(_PROGRAMS + " \"ms(V) ≤ η + o(1) in probability\" means P(ms(V) ≥ η + ε) → 0 as n → ∞ for every "
               "ε > 0. Given bounds θ_k (any reals, e.g. defined recursively from a modulus of continuity of the "
               "input maps). Hypothesis: for every k < K, IF every earlier G-var difference g^s - g'^s (s < k) "
               "has ms ≤ 64 θ_s + o(1) in probability, THEN the input difference x̃^k - x̃'^k has "
               "ms ≤ θ_k + o(1) in probability. Conclusion: every G-var difference g^s - g'^s, s < K, has "
               "ms ≤ 64 θ_s + o(1) in probability. 64 = 8² with 8 the operator-norm bound of "
               "`gaussian_matrix_operator_norm`. Proof as in `program_stability` (1)."),
    terms=(),
    lean_identity="""
∀ {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (X X' : Programs.GenX.InMap) (K : ℕ) (θ : ℕ → ℝ),
  (∀ k < K, (∀ s : Fin K, (s : ℕ) < k → ∀ ε : ℝ, 0 < ε → Filter.Tendsto (fun n => Programs.matsLaw M n
        {Ws | 64 * θ s + ε ≤ Programs.Stab.ms (fun i =>
          Programs.GenX.gvarsT mat tr X n K Ws i s - Programs.GenX.gvarsT mat tr X' n K Ws i s)})
        Filter.atTop (nhds 0)) →
      ∀ ε : ℝ, 0 < ε → Filter.Tendsto (fun n => Programs.matsLaw M n
        {Ws | θ k + ε ≤ Programs.Stab.ms (Programs.GenX.xin X (Programs.GenX.gvarsT mat tr X n k Ws) k
          - Programs.GenX.xin X' (Programs.GenX.gvarsT mat tr X' n k Ws) k)}) Filter.atTop (nhds 0)) →
  ∀ s : Fin K, ∀ ε : ℝ, ∀ (hd_positive_tolerance : 0 < ε), Filter.Tendsto (fun n => Programs.matsLaw M n
    {Ws | 64 * θ s + ε ≤ Programs.Stab.ms (fun i =>
      Programs.GenX.gvarsT mat tr X n K Ws i s - Programs.GenX.gvarsT mat tr X' n K Ws i s)})
    Filter.atTop (nhds 0)
""",
)

PROGRAM_STABILITY_INPUTS = Claim(
    name="program_stability_inputs",
    used_by=("discharging the input hypothesis of `program_stability` (1) for concrete programs: rowwise Lipschitz "
             "inputs (the non-vacuity witness), and the backprop product g · act'(h) (Adam on n x n matrices, "
             "relu via smoothing, round 3)"),
    statement=("Sufficient conditions for the input hypothesis of `program_stability` (1). Notation as there; "
               "arrays G, G' are width-indexed random n x k arrays (functions of the matrices), rows G_i ∈ ℝ^k with "
               "the sup norm ‖·‖. "
               "(1) Program level (non-vacuity): if X is rowwise, x̃^k_i = φ_k(g^0_i, ..., g^(k-1)_i) with "
               "|φ_k u - φ_k v| ≤ L_k ‖u - v‖, and the second program's inputs are X's rowwise inputs of its own "
               "G-vars up to an error → 0 in mean square in probability (φ_k(g'_i) - x̃'^k_i), then every G-var "
               "difference of the two programs → 0 in mean square in probability (the hypothesis of "
               "`program_stability` (1) holds). "
               "(2) Rowwise Lipschitz inputs, array level: if every column difference G_s - G'_s → 0 in mean square "
               "in probability and |φ u - φ v| ≤ L ‖u - v‖, then φ(G_i) - φ(G'_i) → 0 in mean square in "
               "probability (ms ≤ L² Σ_s ms(G_s - G'_s)). "
               "(3) A bounded Lipschitz factor times a coordinate (the backprop product g · act'(h)): x_i = "
               "b(G_i) G_ic with |b| ≤ B and |b u - b v| ≤ L ‖u - v‖; if every column difference → 0 in mean square "
               "in probability AND the FIRST array's column c is empirically uniformly integrable in probability "
               "(for every η > 0 there is R with P((1/n) Σ_i G_ic² 1{|G_ic| > R} ≥ η) → 0), then "
               "b(G_i) G_ic - b(G'_i) G'_ic → 0 in mean square in probability. Proof: truncation, ms(x - x') ≤ "
               "2B² ms(G_c - G'_c) + 2R²L² Σ_s ms(G_s - G'_s) + 8B² (1/n) Σ_i G_ic² 1{|G_ic| > R}. "
               "(4) The uniform integrability from the master theorem: if for every R the averages "
               "(1/n) Σ_i max(A_i² - R², 0) converge in probability to some c_R and inf_R c_R = 0, then A is "
               "empirically uniformly integrable in probability; (5) u ↦ max(u_c² - R², 0) is pseudo-Lipschitz of "
               "degree 1 with constant 1 (so the master theorem applies to it); (6) c_R = E max(Z² - R², 0) has "
               "inf_R c_R = 0 for any square-integrable Z on any measure space (dominated convergence; the master "
               "theorem's limit is such an integral over the Gaussian row map). Not covered: inputs that are "
               "neither rowwise Lipschitz nor of the product form must be handled case by case (sums are handled "
               "by adding the mean-square bounds)."),
    terms=(),
    lean_identity="""
(∀ {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (X X' : Programs.GenX.InMap) (K : ℕ)
    (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) (L : ℕ → ℝ), (∀ k u v, |φ k u - φ k v| ≤ L k * ‖u - v‖) →
  ∀ (hd_row_input : ∀ (n k : ℕ) (G : Fin n → Fin k → ℝ) (i : Fin n), X k G i = φ k (G i)),
  (∀ k < K, Programs.Stab.MsToZero (fun n Ws i =>
      φ k (Programs.GenX.gvarsT mat tr X' n k Ws i) - X' k (Programs.GenX.gvarsT mat tr X' n k Ws) i)) →
  ∀ s : Fin K, Programs.Stab.MsToZero (fun n Ws i =>
    Programs.GenX.gvarsT mat tr X n K Ws i s - Programs.GenX.gvarsT mat tr X' n K Ws i s)) ∧
(∀ {M k : ℕ} (φ : (Fin k → ℝ) → ℝ) (L : ℝ), (∀ u v, |φ u - φ v| ≤ L * ‖u - v‖) →
  ∀ (G G' : (n : ℕ) → (Programs.Idx M n → ℝ) → Fin n → Fin k → ℝ),
  (∀ s : Fin k, Programs.Stab.MsToZero (fun n Ws i => G n Ws i s - G' n Ws i s)) →
  Programs.Stab.MsToZero (fun n Ws i => φ (G n Ws i) - φ (G' n Ws i))) ∧
(∀ {M k : ℕ} (b : (Fin k → ℝ) → ℝ) (B L : ℝ), (∀ u, |b u| ≤ B) → (∀ u v, |b u - b v| ≤ L * ‖u - v‖) →
  ∀ (c : Fin k) (G G' : (n : ℕ) → (Programs.Idx M n → ℝ) → Fin n → Fin k → ℝ),
  (∀ s : Fin k, Programs.Stab.MsToZero (fun n Ws i => G n Ws i s - G' n Ws i s)) →
  (∀ η : ℝ, 0 < η → ∃ R : ℝ, Filter.Tendsto (fun n => Programs.matsLaw M n
      {Ws | η ≤ (∑ i, if R < |G n Ws i c| then G n Ws i c ^ 2 else 0) / n}) Filter.atTop (nhds 0)) →
  Programs.Stab.MsToZero (fun n Ws i => b (G n Ws i) * G n Ws i c - b (G' n Ws i) * G' n Ws i c)) ∧
(∀ {M : ℕ} (A : (n : ℕ) → (Programs.Idx M n → ℝ) → Fin n → ℝ) (cR : ℝ → ℝ),
  (∀ R ε : ℝ, 0 < ε → Filter.Tendsto (fun n => Programs.matsLaw M n
      {Ws | ε ≤ |(∑ i, max (A n Ws i ^ 2 - R ^ 2) 0) / n - cR R|}) Filter.atTop (nhds 0)) →
  (∀ η : ℝ, 0 < η → ∃ R, cR R < η) →
  ∀ η : ℝ, ∀ (hd_positive_tolerance : 0 < η), ∃ R : ℝ, Filter.Tendsto (fun n => Programs.matsLaw M n
      {Ws | η ≤ (∑ i, if R < |A n Ws i| then A n Ws i ^ 2 else 0) / n}) Filter.atTop (nhds 0)) ∧
(∀ {K : ℕ} (c : Fin K) (R : ℝ), Limits.PseudoLipschitz (fun u : Fin K → ℝ => max (u c ^ 2 - R ^ 2) 0) 1 1) ∧
(∀ {α : Type} [MeasurableSpace α] (μ : Measure α) (f : α → ℝ), Integrable (fun x => f x ^ 2) μ →
  ∀ η : ℝ, ∀ (hd_positive_tolerance : 0 < η), ∃ R : ℝ, ∫ x, max (f x ^ 2 - R ^ 2) 0 ∂μ < η)
""",
)

CLAIMS: tuple[Claim, ...] = (GAUSSIAN_MATRIX_OPERATOR_NORM, PROGRAM_STABILITY, PROGRAM_STABILITY_QUANTITATIVE,
                             PROGRAM_STABILITY_INPUTS)

__all__ = claim_exports(globals())
