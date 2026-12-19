"""O(1/n) rates for K inputs through the SAME weights of an MLP at init, with an UNBOUNDED Lipschitz activation
(relu, gelu, silu included): the K x K kernel and K-input test functions (formalization round 4; closes the gaps of
`rates.py`: boundedness of phi for pairs, and more than two inputs).

Claims: `mlp_kernel_rate` (K inputs, Gram-matrix induction over depth), `mlp_pair_rate_unbounded` (its K = 2
case in the `Rates.kernel2` / `Rates.gauss2` language of `mlp_pair_rate`, without boundedness) and
`mlp_training_step_rate` (an L1 rate for one muP SGD step, the stretch goal). Lean: statements
generated into `formal/TensorEngine/Generated/RatesPair.lean`; proofs assembled in
`formal/TensorEngine/Proofs/RatesPair.lean` from `formal/TensorEngine/Proofs/RatesPair/`:
  * `Defs.lean`: the kernel (`kernelK`, `postKernelK`, `gaussK`), the empirical Gram data (`empG`) and the explicit
    constants (`gramConst`, `crossConst`, `testConst`, `varC0`, `varC1`, `meanC`, `cStar`) the statements name;
  * `Row.lean`: the law of K rows (w . u_a)_a of an iid Gaussian vector is N(0, G) (two centred Gaussian measures
    with the same covariance: `IsGaussian.ext_covarianceBilinDual`);
  * `Sqrt.lean`: perturbation of the symmetric positive semi-definite square root in the Frobenius norm with only
    the limit S >= lam I in the denominators (Sylvester equation; sqrt(S) >= sqrt(lam) I by an eigenvector argument);
  * `Moments.lean`, `Couple.lean`: moments of absolute linear forms of a standard Gaussian and the coupling of
    Gaussian averages E f(sqrt(G) Z) vs E f(sqrt(S) Z) for functions of at most quadratic growth;
  * `Layer.lean`: one layer for K inputs, conditionally on the previous layers (exact mean-square error of an iid
    row average, bounded through the previous two files);
  * `Depth.lean`, `Final.lean`: the induction over depth and the consequences for the pre-activations;
  * `Pair.lean`: K = 2 in the Cholesky form of round 3 (`covMat`, `pairLam`, `kernelK_pair`);
  * `Witness.lean`: the non-vacuity witness (phi = id, K = 2, `nonvacuity`);
  * `TrainDefs.lean`, `TrainAux.lean`, `Train.lean`: a rate for one muP SGD step of the one-hidden-layer network of
    `Programs.Training` (`mlp_training_step_rate`; constants `growD`, `mom4`, `trainConst`).

The claims quantify `mlp_gaussian_process_limit` (and `mlp_pair_rate`) for several inputs at once; no rule
computes from them. They validate reading the cross-input Gram data of a hidden layer (what the K tokens of a batch
see through the same weights) as a deterministic constant at finite width.
"""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "RatesPair"
LEAN_IMPORTS: tuple[str, ...] = ("TensorEngine.Proofs.RatesPair.Defs", "TensorEngine.Proofs.RatesPair.TrainDefs")

_SETTING = ("Setting: the MLP of `Limits.pre` / `Limits.law` (`mlp_gaussian_process_limit`, `mlp_init_rate`): K "
            "FIXED inputs x_1, ..., x_K in R^d0 (d0 arbitrary, fixed as n grows) pushed through the SAME weights, "
            "every hidden layer of width n >= 1, layer l+1 computes h^(l+1)(x_a) = `Ops.linear (σ/√fan_in) W^(l+1) "
            "a^l(x_a)` with a^0 = x_a, a^l = φ(h^l), independent weight matrices with iid N(0, 1) entries, no "
            "biases. Hypothesis on φ: L-Lipschitz, |φ y - φ y'| <= L |y - y'| (UNBOUNDED allowed: relu, gelu, silu, "
            "leaky relu, tanh, ...; φ 0 may be nonzero). ")

_KERNEL = ("Limit kernel (`RatesPair.kernelK`): Σ_0 = σ² (⟨x_a, x_b⟩_d0)_ab (`meanGram`, ⟨u, v⟩_d = (1/d) Σ_j u_j v_j), "
           "Σ_(l+1),ab = σ² E[φ(Y_a) φ(Y_b)], Y ~ N(0, Σ_l); the Gaussian average is `RatesPair.gaussK S f` = "
           "∫ f(√S z) dN(0, I_K)(z), √S the symmetric positive semi-definite root (`CFC.sqrt`): for a positive "
           "semi-definite S and any factor C with C Cᵀ = S the integral of f(C z) is the same (second conjunct, "
           "proved, f continuous), so the definition does not depend on the choice of factor. P_l = `postKernelK` "
           "(Σ_l = σ² P_l) is the limit of the Gram data (1/fan_in) ⟨a^l(x_a), a^l(x_b)⟩ of the layer inputs "
           "(`RatesPair.empG`). ")

MLP_KERNEL_RATE = Claim(
    name="mlp_kernel_rate",
    used_by=("validation (tests/test_claims_rates_pair.py): the K x K Gram data of a hidden layer (the cross-input "
             "kernel of K tokens / batch rows through the same weights) concentrates at rate n^-1/2 with an "
             "explicit constant, for unbounded activations; extends mlp_init_rate (K = 1) and mlp_pair_rate "
             "(K = 2, bounded φ) to K inputs and relu / gelu / silu"),
    statement=(_SETTING + _KERNEL +
               "NONDEGENERACY (the only extra hypothesis; the constants contain 1/lam and 1/tr Σ_k): every "
               "limit kernel up to the depth in question satisfies Σ_k >= lam_k I with lam_k > 0 given as data "
               "(vᵀ Σ_k v >= lam_k |v|² for all v; for k = 0 it means x_1..x_K linearly independent and σ ≠ 0). "
               "Degenerate limits (collinear inputs in the limit) are NOT covered: there the Gaussian average is "
               "only Hölder-1/2 in the Gram matrix for Lipschitz test functions, and the O(1/n) statement would "
               "need the exact-degeneracy propagation (a degenerate limit of the pre-activations is exactly "
               "degenerate at finite width), not formalized. Explicit constants (`RatesPair/Defs.lean`, restated "
               "in the conjuncts): for A = 2 L |φ 0|, B = L², tS = tr Σ_l, `varC0 A B K tS = 3 A² K² tS + 12 B² K⁴ "
               "tS²`, `varC1 A B K tS = A² K³/tS + 12 B² K⁵`, `cStar K tS lam = 2 √(tS/lam) + 2 √K`, `meanC A B K "
               "tS lam = 2 (A + 2 B K √tS)² K²/lam + 2 B² K⁴ (cStar)²`; C_0 = 0, C_(l+1)(n) = K² varC0 + K² "
               "(varC1/n + meanC) σ⁴ C_l(n) at the data (tS = tr Σ_l, lam_l) of the limit kernel Σ_l = `kernelK l` "
               "(`gramConst`); C_l(n)/n bounds E ‖empG_l − P_l‖²_F, the squared Frobenius distance of the "
               "empirical Gram data of the K layer inputs to its limit. Then for every depth l and width n >= 1 "
               "(expectations as lower integrals over the weights of layers 1..l+1, so no integrability side "
               "condition is hidden): (1) if Σ_k is nondegenerate for k < l: E ‖empG_l − P_l‖²_F <= gramConst_l/n; "
               "(2) the same hypothesis, every entry (a, b) of the pre-activation Gram matrix: "
               "E(⟨h^(l+1)(x_a), h^(l+1)(x_b)⟩_n − Σ_l,ab)² <= crossConst/n, crossConst = 8 (Σ_l,aa² + "
               "Σ_l,bb²) + (16/n + 2) σ⁴ C_l(n), and its L¹ form E|.| <= √(crossConst/n); (3) if Σ_k is "
               "nondegenerate for k <= l, for every Ψ : R^K → R with |Ψ y − Ψ y'| <= LΨ Σ_a |y_a − y'_a| (ℓ¹-"
               "Lipschitz): E((1/n) Σ_i Ψ(h_i^(l+1)(x_1), ..., h_i^(l+1)(x_K)) − E Ψ(Y))² <= testConst/n, "
               "testConst = 3 LΨ² K² tS + (LΨ² K³/(n tS) + 2 LΨ² K²/lam_l) σ⁴ C_l(n), Y ~ N(0, Σ_l), and the L¹ "
               "form. Proof: given the previous layers the n rows (W_i ⬝ u_a)_a are iid N(0, G), G the Gram matrix "
               "of the scaled layer inputs (`Row.lean`; any n, any K), so the mean-square error of a row average "
               "of f is Var f(√G Z)/n + (E f(√G Z) − c)² EXACTLY; for the entry functions φ(y_a) φ(y_b) (at most "
               "quadratic growth, `PL1`: |f y − f y'| <= (A + B(‖y‖₁ + ‖y'‖₁))‖y − y'‖₁, which replaces the "
               "boundedness of round 3) the variance is bounded by the fourth Gaussian moment of absolute linear "
               "forms in terms of tr G, and the mean (E f(√G Z) − E f(√S Z)) is bounded by the coupling Z ↦ "
               "(√G Z, √S Z) with ‖√G − √S‖²_F <= ‖G − S‖²_F/lam (Sylvester equation, √S >= √lam I) and "
               "‖√G − √S‖²_F <= cStar ‖G − S‖_F (global growth in two regimes), so only the limit S enters the "
               "denominators and no regime restriction on the empirical Gram G; the pre-activation Gram entries "
               "follow by polarization through the one-input layer (`Rates.cross_bound`). Loose constants "
               "(geometric in depth, crude moment and Cauchy-Schwarz bounds). Measured slack bound / measured mean "
               "square (K = 3 inputs, relu and silu, 12 seeds, widths 48-768, tests/test_claims_rates_pair.py): input "
               "Gram ~7e3-2e4 at layer 1 and ~1e9-2e10 at layer 2; Gram entries of the pre-activations 18-38 at "
               "layer 1, ~5e5-2e6 at layer 2, ~1e11 at layer 3; the test function |y_0| + |y_1 - y_2| 60-80, "
               "~1e7-5e7, ~1e13: valid at every depth but of use as a number only at the first layer or two, as "
               "a statement of the O(1/n) scaling beyond. Gaussian weights are used. Non-vacuity of the "
               "nondegeneracy hypothesis: see `RatesPair.nonvacuity` (mlp_pair_rate_unbounded: φ = id, x = e_0, x' = e_1 "
               "at K = 2 satisfy it at every depth; the width n is universally quantified). "
               "NOT covered: degenerate limit kernels, non-Gaussian weights, biases, pseudo-Lipschitz (non-"
               "Lipschitz) φ or Ψ. Rates for training: see mlp_training_step_rate (one step, one hidden layer). Non-vacuity: the Lean witness `nonvacuity` is the linear case (φ = id, K = 2); relu, gelu and silu satisfy the nondegeneracy hypothesis numerically (the K = 3 tests of tests/test_claims_rates_pair.py), not formalized. The arc-cosine argument for relu: Σ_(l+1) is determined by the correlation ρ_l of Σ_l through κ(ρ) = (√(1 − ρ²) + (π − arccos ρ) ρ)/π, which stays strictly inside (−1, 1) for |ρ| < 1, so a nondegenerate pair stays nondegenerate; for K >= 3 strict positive-definiteness of the arc-cosine kernel on pairwise non-parallel inputs is standard but unformalized. No exponent reading."),
    terms=(),
    lean_identity="""
(∀ (K d0 : ℕ) (x : Fin K → Fin d0 → ℝ) (σ : ℝ) (φ : ℝ → ℝ),
  RatesPair.kernelK σ φ x 0 = σ ^ 2 • RatesPair.meanGram d0 x ∧
  (∀ (l : ℕ) (a b : Fin K), RatesPair.kernelK σ φ x (l + 1) a b
      = σ ^ 2 * RatesPair.gaussK (RatesPair.kernelK σ φ x l) (fun y => φ (y a) * φ (y b))) ∧
  (∀ l : ℕ, RatesPair.kernelK σ φ x l = σ ^ 2 • RatesPair.postKernelK σ φ x l)) ∧
(∀ (K : ℕ) (S C : Matrix (Fin K) (Fin K) ℝ), Matrix.PosSemidef S →
  ∀ (hd_covariance_factor : C * Matrix.transpose C = S),
  ∀ f : (Fin K → ℝ) → ℝ, Continuous f →
    RatesPair.gaussK S f = ∫ z, f (Matrix.mulVec C z) ∂(RatesPair.stdK K)) ∧
(∀ (A B : ℝ) (K : ℕ) (t lam : ℝ),
  RatesPair.varC0 A B K t = 3 * A ^ 2 * K ^ 2 * t + 12 * B ^ 2 * K ^ 4 * t ^ 2 ∧
  RatesPair.varC1 A B K t = A ^ 2 * K ^ 3 / t + 12 * B ^ 2 * K ^ 5 ∧
  RatesPair.cStar K t lam = 2 * Real.sqrt (t / lam) + 2 * Real.sqrt K ∧
  RatesPair.meanC A B K t lam
    = 2 * (A + 2 * B * K * Real.sqrt t) ^ 2 * K ^ 2 / lam
      + 2 * B ^ 2 * K ^ 4 * RatesPair.cStar K t lam ^ 2) ∧
(∀ (σ : ℝ) (φ : ℝ → ℝ) (L : ℝ) (K d0 : ℕ) (x : Fin K → Fin d0 → ℝ) (lam : ℕ → ℝ) (n : ℕ),
  RatesPair.gramConst σ φ L x lam n 0 = 0 ∧
  (∀ l : ℕ, RatesPair.gramConst σ φ L x lam n (l + 1)
      = K ^ 2 * RatesPair.varC0 (2 * L * |φ 0|) (L ^ 2) K (RatesPair.trK (RatesPair.kernelK σ φ x l))
        + K ^ 2 * (RatesPair.varC1 (2 * L * |φ 0|) (L ^ 2) K (RatesPair.trK (RatesPair.kernelK σ φ x l)) / n
            + RatesPair.meanC (2 * L * |φ 0|) (L ^ 2) K (RatesPair.trK (RatesPair.kernelK σ φ x l)) (lam l))
          * σ ^ 4 * RatesPair.gramConst σ φ L x lam n l) ∧
  (∀ (l : ℕ) (a b : Fin K), RatesPair.crossConst σ φ L x lam n l a b
      = 8 * (RatesPair.kernelK σ φ x l a a ^ 2 + RatesPair.kernelK σ φ x l b b ^ 2)
        + (16 / n + 2) * σ ^ 4 * RatesPair.gramConst σ φ L x lam n l) ∧
  (∀ (LΨ : ℝ) (l : ℕ), RatesPair.testConst σ φ L LΨ x lam n l
      = 3 * LΨ ^ 2 * K ^ 2 * RatesPair.trK (RatesPair.kernelK σ φ x l)
        + (LΨ ^ 2 * K ^ 3 / (n * RatesPair.trK (RatesPair.kernelK σ φ x l)) + 2 * LΨ ^ 2 * K ^ 2 / lam l)
          * σ ^ 4 * RatesPair.gramConst σ φ L x lam n l)) ∧
∀ (K d0 : ℕ) (x : Fin K → Fin d0 → ℝ) (σ : ℝ) (φ : ℝ → ℝ) (L : ℝ), ∀ (hr_at_least_one_term : 0 < K),
  (∀ y y', |φ y - φ y'| ≤ L * |y - y'|) → ∀ (lam : ℕ → ℝ) (l n : ℕ), ∀ (hr_at_least_one_term : 0 < n),
    ((∀ k < l, 0 < lam k ∧
        ∀ v : Fin K → ℝ, lam k * ∑ a, v a ^ 2 ≤ RatesPair.quad (RatesPair.kernelK σ φ x k) v) →
      ∫⁻ ω, ENNReal.ofReal (RatesPair.fro2
          (RatesPair.empG d0 n σ φ x l ω - RatesPair.postKernelK σ φ x l)) ∂(Limits.law d0 n l)
        ≤ ENNReal.ofReal (RatesPair.gramConst σ φ L x lam n l / n) ∧
      ∀ a b : Fin K,
        ∫⁻ z, ENNReal.ofReal ((Rates.meanProd n (Limits.pre d0 n σ φ (x a) l z)
            (Limits.pre d0 n σ φ (x b) l z) - RatesPair.kernelK σ φ x l a b) ^ 2) ∂(Limits.law d0 n (l + 1))
          ≤ ENNReal.ofReal (RatesPair.crossConst σ φ L x lam n l a b / n) ∧
        ∫⁻ z, ENNReal.ofReal |Rates.meanProd n (Limits.pre d0 n σ φ (x a) l z)
            (Limits.pre d0 n σ φ (x b) l z) - RatesPair.kernelK σ φ x l a b| ∂(Limits.law d0 n (l + 1))
          ≤ ENNReal.ofReal (Real.sqrt (RatesPair.crossConst σ φ L x lam n l a b / n))) ∧
    ((∀ k ≤ l, 0 < lam k ∧
        ∀ v : Fin K → ℝ, lam k * ∑ a, v a ^ 2 ≤ RatesPair.quad (RatesPair.kernelK σ φ x k) v) →
      ∀ (Ψ : (Fin K → ℝ) → ℝ) (LΨ : ℝ), (∀ y y' : Fin K → ℝ, |Ψ y - Ψ y'| ≤ LΨ * ∑ a, |y a - y' a|) →
        ∫⁻ z, ENNReal.ofReal (((∑ i, Ψ (fun a => Limits.pre d0 n σ φ (x a) l z i)) / n
            - RatesPair.gaussK (RatesPair.kernelK σ φ x l) Ψ) ^ 2) ∂(Limits.law d0 n (l + 1))
          ≤ ENNReal.ofReal (RatesPair.testConst σ φ L LΨ x lam n l / n) ∧
        ∫⁻ z, ENNReal.ofReal |(∑ i, Ψ (fun a => Limits.pre d0 n σ φ (x a) l z i)) / n
            - RatesPair.gaussK (RatesPair.kernelK σ φ x l) Ψ| ∂(Limits.law d0 n (l + 1))
          ≤ ENNReal.ofReal (Real.sqrt (RatesPair.testConst σ φ L LΨ x lam n l / n)))
""",
)

MLP_PAIR_RATE_UNBOUNDED = Claim(
    name="mlp_pair_rate_unbounded",
    used_by=("validation (tests/test_claims_rates_pair.py): closes the gap of mlp_pair_rate (two inputs through the "
             "same weights, boundedness of φ was a proof convenience excluding relu / gelu / silu): the cross term "
             "and pair test functions of an unbounded Lipschitz activation at rate n^-1/2"),
    statement=("The K = 2 case of mlp_kernel_rate in the Cholesky language of mlp_pair_rate, for an UNBOUNDED "
               "Lipschitz φ. Setting as mlp_pair_rate: two FIXED inputs x, x' in R^d0 through the SAME weights "
               "(`Limits.pre d0 n σ φ x l z`, `... x' l z` on the same draw z, `Limits.law`: independent layers, iid "
               "N(0, 1) entries, executed `Ops.linear (σ/√fan_in)`, no biases), hypothesis on φ: only L-Lipschitz, |φ y "
               "- φ y'| <= L |y - y'| (relu, gelu, silu, ... included; φ 0 may be nonzero); width n >= 1 (the "
               "dimension condition n >= 2 of round 3 is gone: the row law is identified by Gaussian covariance, not "
               "by an orthonormal pair). Limit: the pair kernel Σ_l = `Rates.kernel2` (a, c, b) with `Rates.gauss2` "
               "(Cholesky form), exactly as in mlp_pair_rate; first conjuncts (all proved): (1) the K = 2 kernel of "
               "mlp_kernel_rate on the inputs ![x, x'] IS `covMat (Rates.kernel2 σ φ x x' k)` (the 2 x 2 matrix "
               "[[a, c], [c, b]]) as long as the earlier pair kernels are nondegenerate; (2) for a nondegenerate "
               "S (a > 0, a b > c², i.e. b − c²/a > 0), the Gaussian average `RatesPair.gaussK (covMat S) (fun y => g "
               "(y 0, y 1))` is `Rates.gauss2 g S` for continuous g; (3) `RatesPair.pairLam S` = det/(a + b) = a (b − "
               "c²/a)/(a + b) is a lower bound of the smallest eigenvalue: vᵀ [[a, c], [c, b]] v >= pairLam S |v|². "
               "Rates: if the pair kernels Σ_k are nondegenerate for k < l (resp. k <= l): (a) E(⟨h^(l+1)(x), "
               "h^(l+1)(x')⟩_n − Σ_l.c)² <= crossConst/n and the L¹ form E|.| <= √(crossConst/n); (b) for every "
               "ψ : R² → R with |ψ y − ψ y'| <= Lψ (|y₁ − y'₁| + |y₂ − y'₂|): E((1/n) Σ_i ψ(h_i, h'_i) − E ψ(U, "
               "U'))² <= testConst/n, (U, U') ~ N(0, Σ_l) (`Rates.gauss2 ψ`), and the L¹ form; the constants are "
               "those of mlp_kernel_rate at K = 2 with lam_k = pairLam(Σ_k) (`RatesPair.crossConst`, "
               "`testConst`, `gramConst`), so they are geometric in depth and loose (measured slack for relu, σ = √2, 32 seeds: ~15-20 at layer 1, "
               "~1e4 at layer 2, ~2e8 at layer 3). Non-vacuity (`RatesPair.nonvacuity`, proved): φ = id (L = 1), σ = 1, x = e_0, x' = e_1 of R² give the pair kernel "
               "diag(1/2, 1/2) at every depth, so the nondegeneracy hypotheses hold at every depth (and so do the `KPD` "
               "hypotheses of mlp_kernel_rate at K = 2 with lam = pairLam); the width n is universally quantified (every n >= 1). "
               "NOT covered: degenerate "
               "limit kernels (the nondegeneracy hypothesis of round 3 is kept: det > 0 at every depth), "
               "non-Gaussian weights, biases. No exponent reading."),
    terms=(),
    lean_identity="""
(∀ S : Rates.Cov2, 0 < S.a → 0 < S.b - S.c ^ 2 / S.a →
    RatesPair.pairLam S = S.a * (S.b - S.c ^ 2 / S.a) / (S.a + S.b) ∧
    ∀ v : Fin 2 → ℝ, RatesPair.pairLam S * ∑ a, v a ^ 2 ≤ RatesPair.quad (RatesPair.covMat S) v) ∧
(∀ (S : Rates.Cov2), 0 < S.a → 0 ≤ S.b - S.c ^ 2 / S.a → ∀ g : ℝ × ℝ → ℝ, Continuous g →
    RatesPair.gaussK (RatesPair.covMat S) (fun y => g (y 0, y 1)) = Rates.gauss2 g S) ∧
(∀ (d0 : ℕ) (x x' : Fin d0 → ℝ) (σ : ℝ) (φ : ℝ → ℝ) (L : ℝ), (∀ y y', |φ y - φ y'| ≤ L * |y - y'|) →
  ∀ l : ℕ, (∀ k < l, 0 < (Rates.kernel2 σ φ x x' k).a
      ∧ 0 < (Rates.kernel2 σ φ x x' k).b - (Rates.kernel2 σ φ x x' k).c ^ 2 / (Rates.kernel2 σ φ x x' k).a) →
    RatesPair.kernelK σ φ ![x, x'] l = RatesPair.covMat (Rates.kernel2 σ φ x x' l)) ∧
∀ (d0 : ℕ) (x x' : Fin d0 → ℝ) (σ : ℝ) (φ : ℝ → ℝ) (L : ℝ), (∀ y y', |φ y - φ y'| ≤ L * |y - y'|) →
  ∀ (l n : ℕ), ∀ (hr_at_least_one_term : 0 < n),
    ((∀ k < l, 0 < (Rates.kernel2 σ φ x x' k).a
        ∧ 0 < (Rates.kernel2 σ φ x x' k).b - (Rates.kernel2 σ φ x x' k).c ^ 2 / (Rates.kernel2 σ φ x x' k).a) →
      ∫⁻ z, ENNReal.ofReal ((Rates.meanProd n (Limits.pre d0 n σ φ x l z) (Limits.pre d0 n σ φ x' l z)
          - (Rates.kernel2 σ φ x x' l).c) ^ 2) ∂(Limits.law d0 n (l + 1))
        ≤ ENNReal.ofReal (RatesPair.crossConst σ φ L ![x, x']
            (fun k => RatesPair.pairLam (Rates.kernel2 σ φ x x' k)) n l 0 1 / n) ∧
      ∫⁻ z, ENNReal.ofReal |Rates.meanProd n (Limits.pre d0 n σ φ x l z) (Limits.pre d0 n σ φ x' l z)
          - (Rates.kernel2 σ φ x x' l).c| ∂(Limits.law d0 n (l + 1))
        ≤ ENNReal.ofReal (Real.sqrt (RatesPair.crossConst σ φ L ![x, x']
            (fun k => RatesPair.pairLam (Rates.kernel2 σ φ x x' k)) n l 0 1 / n))) ∧
    ((∀ k ≤ l, 0 < (Rates.kernel2 σ φ x x' k).a
        ∧ 0 < (Rates.kernel2 σ φ x x' k).b - (Rates.kernel2 σ φ x x' k).c ^ 2 / (Rates.kernel2 σ φ x x' k).a) →
      ∀ (ψ : ℝ × ℝ → ℝ) (Lψ : ℝ), (∀ y y' : ℝ × ℝ, |ψ y - ψ y'| ≤ Lψ * (|y.1 - y'.1| + |y.2 - y'.2|)) →
        ∫⁻ z, ENNReal.ofReal (((∑ i, ψ (Limits.pre d0 n σ φ x l z i, Limits.pre d0 n σ φ x' l z i)) / n
            - Rates.gauss2 ψ (Rates.kernel2 σ φ x x' l)) ^ 2) ∂(Limits.law d0 n (l + 1))
          ≤ ENNReal.ofReal (RatesPair.testConst σ φ L Lψ ![x, x']
              (fun k => RatesPair.pairLam (Rates.kernel2 σ φ x x' k)) n l / n) ∧
        ∫⁻ z, ENNReal.ofReal |(∑ i, ψ (Limits.pre d0 n σ φ x l z i, Limits.pre d0 n σ φ x' l z i)) / n
            - Rates.gauss2 ψ (Rates.kernel2 σ φ x x' l)| ∂(Limits.law d0 n (l + 1))
          ≤ ENNReal.ofReal (Real.sqrt (RatesPair.testConst σ φ L Lψ ![x, x']
              (fun k => RatesPair.pairLam (Rates.kernel2 σ φ x x' k)) n l / n)))
""",
)

MLP_TRAINING_STEP_RATE = Claim(
    name="mlp_training_step_rate",
    used_by=("validation (tests/test_claims_rates_pair.py): a rate for the training claim `training_step_mup_limit` "
             "(one μP SGD step of the one-hidden-layer network of `Programs.Training`): E|f' − f̊'| = O(n^-1/2) "
             "with an explicit constant, and the output at init is O(n^-1/2); with the init rates it supports "
             "reading the one-step output change as a deterministic Θ(1) number at finite width"),
    statement=("Rate of the TP4 limit after one μP SGD step (L¹, O(n^-1/2)). Network and step exactly as "
               "`training_step_exact` / `training_step_mup_limit` (`Programs.Training`): n × d input weights U and a readout "
               "v with iid N(0, 1) entries (one array E : n × (d + 1), law `Limits.weightLaw n (d + 1)`, rows iid), f = "
               "(1/n) Σ_i v_i φ(h_i), h = `Ops.linear (1/√d) U ξ`, one training sample ξ, χ = ℓ'(f), μP step m = 1/n, lrU = "
               "lrV = η n, output after the step on ξ' : f' = `outAfter` = (1/n) Σ_i `stepMap`(χ, E_i) "
               "(`outAfter_mup`), limit f̊' = `outLimit` = E[(Z^v − η χ̊ φ(Z^h)) φ(Z^h̄ − η χ̊ ⟨ξ,ξ̄⟩/d Z^v φ'(Z^h))], χ̊ = "
               "ℓ'(0). Hypotheses: φ Lφ-Lipschitz; φ' measurable with |φ'| <= M, NOT necessarily continuous nor the "
               "derivative of φ (relu with any value of relu'(0), gelu, silu, tanh, ...); ℓ' bounded, |ℓ'| <= Bℓ, and "
               "Lℓ-Lipschitz (e.g. the logistic or a Huber loss; the squared loss has unbounded ℓ' and is NOT covered). "
               "Conclusions, for every width n >= 1 (lower integral over the array, so no integrability side condition "
               "is hidden): (1) at init E|f| <= (|φ 0| + Lφ ‖ξ‖₁/√d) √(mom4) / √n, mom4 = E (1 + ‖r‖)⁴ = `RatesPair."
               "mom4 d`, r ~ N(0, I_(d+1)), ‖·‖ = the max-norm max_i |r_i| (Lean's Pi norm, NOT the Euclidean norm) (a Gaussian moment of one row, finite); (2) after one step E|f' − f̊'| <= "
               "`trainConst` / √n with the explicit constant trainConst = CΨ √mom4 + Lℓ (CX² + 2 CK²) mom4/2, CX = |φ 0| + "
               "Lφ ‖ξ‖₁/√d, D = `growD` = 1 + ‖ξ‖₁/√d + ‖ξ'‖₁/√d + |η| (|φ 0| + Lφ ‖ξ‖₁/√d) + |η| |⟨ξ,ξ̄⟩/d| M (the linear "
               "growth of the four row functions), CK = 2 (1 + Bℓ) D² Lφ + D |φ 0|, CΨ = (1 + Bℓ) D |φ 0| + (1 + Bℓ)² D² Lφ. "
               "Proof: χ = ℓ'(f) with f centred, |χ − χ̊| <= Lℓ |f| and E f² <= E (vφ(h))²/n (iid, mean zero by "
               "independence of the readout row entry); the global Lipschitz bound of Ψ(χ, r) = (v − η χ φ(h)) φ(h̄ − η χ g v "
               "φ'(h)) in χ on |χ| <= Bℓ (`affine_bound_glob`) gives |f' − (1/n) Σ_i Ψ(χ̊, E_i)| <= Lℓ |f| CK (1/n) Σ_i "
               "(1 + ‖E_i‖)², whose product is bounded in L¹ by Cauchy-Schwarz at second moments only (AM-GM: "
               "√n E f² + E ((1/n) Σ ...)²/√n; E ((1/n) Σ G_i)² <= 2 E G² by the variance of an iid average); the iid "
               "average (1/n) Σ_i Ψ(χ̊, E_i) has mean f̊' and variance <= E Ψ²/n, so E|.| <= √(EΨ²/n). The rate is stated "
               "in L¹ (n^-1/2), not in mean square: the product of two O(n^-1/2) fluctuations in mean square needs "
               "fourth moments of iid averages, not formalized. Constants are loose (crude moment bounds, "
               "Cauchy-Schwarz): measured for the logistic loss (Bℓ = 1, Lℓ = 1/4), tanh and relu, d = 5, η = 0.8, widths "
               "64-1024, 120 seeds, E|f' − f̊'| = 0.07 → 0.017 (tanh) and 0.11 → 0.024 (relu), i.e. n^-1/2 as claimed, "
               "while the bound trainConst/√n (max-norm mom4 = 63.4 at d = 5) is ~2e5-3.4e5 times larger (and the init bound ~22-27 times larger) — "
               "valid but only a scaling statement. One step, one training sample, one hidden layer; several steps, Adam, batches and "
               "deeper networks: not covered (their limits are `training_multistep_mup_limit`, `training_adam_step_limit`, "
               "`training_batch_sgd_limit`, `netsor_mlp_sgd_step_limit`, without rates). Gaussian weights. Non-vacuity: no Lean witness; the hypotheses are elementary (e.g. φ = id, φ' = 1, a constant ℓ', or the logistic loss with φ = tanh, as in the tests). No exponent reading."),
    terms=(),
    lean_identity="""
(∀ {d : ℕ} (φ : ℝ → ℝ) (Lφ M η : ℝ) (ξ ξ' : Fin d → ℝ),
  RatesPair.growD φ Lφ M η ξ ξ'
    = 1 + Programs.Training.inA ξ + Programs.Training.inA ξ' + |η| * (|φ 0| + Lφ * Programs.Training.inA ξ)
      + |η| * |Programs.Training.gram ξ ξ'| * M) ∧
(∀ d : ℕ, RatesPair.mom4 d = ∫ r, ((1 + ‖r‖) ^ 2) ^ 2 ∂(Programs.stdPi (d + 1))) ∧
(∀ {d : ℕ} (φ : ℝ → ℝ) (Lφ M Lℓ Bℓ η : ℝ) (ξ ξ' : Fin d → ℝ),
  RatesPair.trainConst φ Lφ M Lℓ Bℓ η ξ ξ'
    = ((1 + Bℓ) * RatesPair.growD φ Lφ M η ξ ξ' * |φ 0|
        + (1 + Bℓ) ^ 2 * RatesPair.growD φ Lφ M η ξ ξ' ^ 2 * Lφ) * Real.sqrt (RatesPair.mom4 d)
      + Lℓ * ((|φ 0| + Lφ * Programs.Training.inA ξ) ^ 2 * RatesPair.mom4 d
          + 2 * (2 * (1 + Bℓ) * RatesPair.growD φ Lφ M η ξ ξ' ^ 2 * Lφ
              + RatesPair.growD φ Lφ M η ξ ξ' * |φ 0|) ^ 2 * RatesPair.mom4 d) / 2) ∧
∀ {d : ℕ} (φ φ' dloss : ℝ → ℝ) (Lφ M Lℓ Bℓ η : ℝ) (ξ ξ' : Fin d → ℝ),
  (∀ x y, |φ x - φ y| ≤ Lφ * |x - y|) → ∀ (hr_measurable : Measurable φ'), (∀ x, |φ' x| ≤ M) → (∀ x, |dloss x| ≤ Bℓ) →
  (∀ x y, |dloss x - dloss y| ≤ Lℓ * |x - y|) → ∀ n : ℕ, ∀ (hr_at_least_one_term : 0 < n),
    ∫⁻ E, ENNReal.ofReal |Programs.Training.out φ (1 / n) (Programs.Training.Ue E) (Programs.Training.ve E) ξ|
        ∂(Limits.weightLaw n (d + 1))
      ≤ ENNReal.ofReal ((|φ 0| + Lφ * Programs.Training.inA ξ) * Real.sqrt (RatesPair.mom4 d) / Real.sqrt n) ∧
    ∫⁻ E, ENNReal.ofReal |Programs.Training.outAfter φ φ' dloss (1 / n) (η * n) (η * n)
          (Programs.Training.Ue E) (Programs.Training.ve E) ξ ξ'
        - Programs.Training.outLimit φ φ' η (dloss 0) ξ ξ'| ∂(Limits.weightLaw n (d + 1))
      ≤ ENNReal.ofReal (RatesPair.trainConst φ Lφ M Lℓ Bℓ η ξ ξ' / Real.sqrt n)
""",
)

CLAIMS: tuple[Claim, ...] = (MLP_KERNEL_RATE, MLP_PAIR_RATE_UNBOUNDED, MLP_TRAINING_STEP_RATE)

# further Lean theorems (the lemmas the claim is built from) whose axioms the tests check
EXTRA_THEOREMS: tuple[str, ...] = (
    "RatesPair.map_eq_of_gram", "RatesPair.map_rows", "RatesPair.row_avg_exact", "RatesPair.gaussK_eq_factor",
    "RatesPair.smul_one_le_rt", "RatesPair.rt_perturb_lin", "RatesPair.rt_perturb_sqrt", "RatesPair.pl1_var",
    "RatesPair.pl1_diff", "RatesPair.memLp_comp", "RatesPair.layer_entry", "RatesPair.gram_mse",
    "RatesPair.cross_mse", "RatesPair.test_mse", "RatesPair.cross_l1", "RatesPair.test_l1",
    "RatesPair.gaussK_pair", "RatesPair.kernelK_pair", "RatesPair.pairLam_le", "RatesPair.pair_cross_mse",
    "RatesPair.pair_test_mse", "RatesPair.pair_cross_l1", "RatesPair.pair_test_l1",
    "RatesPair.affine_bound_glob", "RatesPair.out_init_rate", "RatesPair.outAfter_rate", "RatesPair.nonvacuity",
)

# the claims, exported by name from `tensor_engine.claims`
__all__ = claim_exports(globals())
