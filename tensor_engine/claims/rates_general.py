"""Non-asymptotic Tensor Programs master theorem: an n^-1/2 rate with an explicit constant for general NETSOR⊤+
programs (`Programs.GenX`, the program object of `netsor_moment_master_theorem`) and for the executed T-step μP SGD
training of `netsor_mlp_t_steps_executed`.

Lean: the constants the statements name (`RatesGen.rPar`, `rTest`, `rMomTop`, `thBd`, `tPhiC`, `tPsiC`, `cMax`,
`widthMin`: closed-form recursions over the instruction index, built from the tail calculus `RC`/`CvR` and the
regularity calculus `QC`/`QPL`) are in `formal/TensorEngine/Proofs/RatesGeneral/Defs.lean`. Not yet registered in
`claims.AREAS`: the area is added with `Proofs/RatesGeneral.lean` (registering it first makes the generated axioms
file import a missing module).

The constants are exact recursions over program data, but astronomically loose (lam = Θ = 1: A ~ 1e14 for one
instruction, ~1e113 for the 3-instruction witness, ~10^(2.9e7) for one SGD step of the MLP): the claims prove the
n^-1/2 exponent with a computable constant, not a practical width. No rule computes from them.
"""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "RatesGeneral"
LEAN_IMPORTS: tuple[str, ...] = ("TensorEngine.Proofs.Programs.General.X.MlpTDefs",
                                 "TensorEngine.Proofs.RatesGeneral.Defs")
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory")

_HYP = ("Hypotheses (program data, every one explicit): (i) every input nonlinearity φ_a and moment nonlinearity ψ_a "
        "(a <= K) is regular in (moments, row) with explicit constants, the moments as a parameter "
        "(`RatesGen.PhiReg`: for every moment vector m₀ with ‖m₀‖ <= Θ and every m within 1 of m₀, "
        "|f_a(m; u)| <= L (1 + ‖u‖)^g and |f_a(m; u) − f_a(m'; u')| <= L (1 + ‖u‖ + ‖u'‖)^p (‖m − m'‖ + ‖u − u'‖); "
        "products of G-vars, and of G-vars with derivatives such as act'(h) g, are allowed: the degrees grow); "
        "(ii) QUANTITATIVE NONDEGENERACY: every limit pivot of the first K instructions (`cholRec` u u of "
        "the stage-u limit Gram matrix within u's class, u < K, also for last uses) is >= lam > 0 (the sqrt in the "
        "last pivot is only n^-1/4-Lipschitz at 0, so last uses are included); (iii) every entry of the limit "
        "parameters θ*_K (`GenX.thetaStarG … K K`: Cholesky entries, inverse pivots, Ż coefficients, limit "
        "moments) is bounded by Θ in absolute value (`netsor_limit_param_bound` gives a proved Θ = `RatesGen.thBd`). "
        "(ii) and (iii) are properties of the deterministic limit, checked by computing it; (ii) fails exactly at "
        "the degenerate programs `netsor_moment_master_stable` covers without a rate (a zero loss derivative in "
        "the limit, act' ≡ 0, duplicated inputs). The constants also read the largest class size "
        "(`RatesGen.cMax`: uses of one matrix in one orientation). Gaussian weights, square n x n matrices, every "
        "width n >= 1. ")

_FORM = ("Form of every bound: P(|X − x*| >= t) <= A/(n t²) + B/n for every n >= 1 and t > 0 (`RatesGen.CvR`): "
         "Chebyshev on the row averages plus union bounds; B/n is the failure probability of the events on which "
         "the empirical pivots stay >= lam/2 and the empirical parameters within distance 1 of the limit. So "
         "P(|X − x*| >= ε) <= δ as soon as n >= (A/ε² + B)/δ (the dependence on δ is 1/δ, not log 1/δ; "
         "`rate_to_width` for a multiplicative window). A plain mean-square bound E|X − x*|² <= C/n is NOT claimed: "
         "the empirical parameters contain the inverse empirical pivots, which have no moment bound at finite n, so "
         "the parameter-perturbation step holds only on that event. ")

NETSOR_MASTER_RATE = Claim(
    name="netsor_master_rate",
    used_by=("the n^-1/2 rate of the Tensor Programs master theorem for general NETSOR⊤+ programs (the class of the "
             "executed training programs), with a constant computable from the program data; the engine's proved "
             "minimum width per coefficient reads `RatesGen.rTest` / `rPar` (astronomically loose, see the module)"),
    statement=("Non-asymptotic master theorem for NETSOR⊤+ (the program of `netsor_moment_master_theorem`: "
               "`GenX.gvarsT` with the input map `GenX.xM σ φ ψ`, M square n x n matrices with iid N(0, 1) entries, "
               "any number of forward and transposed uses of each matrix, scalar moments m_b = (1/n) Σ_i ψ_b(m_(<b); "
               "g_i^(<b)) entering later inputs as coefficients). " + _HYP + _FORM + "Conclusions, with the "
               "constants of `formal/TensorEngine/Proofs/RatesGeneral/Defs.lean`: (1) every entry of the empirical "
               "parameters θ̂_K (`GenX.thetaHatG`, the resampled program's Cholesky / Gram-Schmidt quantities and "
               "moments) is within t of θ*_K except with probability <= rPar.A/(n t²) + rPar.B/n; (2) for every "
               "pseudo-Lipschitz test function f (constant Lf, degree pf, |f 0| <= Lf) the EXECUTED average "
               "(1/n) Σ_i f(g^0_i, ..., g^(K-1)_i) is within t of E f(Z), Z = `GenX.zG K θ*_K ξ` (ξ ~ N(0, I_K), the "
               "limit row map of `netsor_moment_master_theorem`), with constants `rTest K Lf pf`; (3) every moment "
               "m_b, b < K, is within t of the stored limit moment pg θ*_K 4 b b (= E ψ_b(m*_(<b); Z^(b)), "
               "`GenX.momStar_eq`) with constants rPar, and the last moment m_K with `rMomTop`. The constants: "
               "`qSt k` bounds the growth and the Lipschitz modulus in (θ, e) of every coordinate of the stage-k row "
               "map for θ within 1 of θ*_k (`QPL`, a quantitative `LocPL`); `rPar (k+1)` follows from `rPar k` "
               "through the row averages at stage k (`rLLN`, one per integrand: the exact iid-row variance at θ* "
               "plus ‖θ̂ − θ*‖ times an average Lipschitz modulus), the empirical Cholesky factor (`rChol` to the "
               "class rank: pivots >= lam in every quotient and square root), the Ż coefficients and inverse pivots, "
               "and a union bound over the entries row k adds. Proof plan: exact resampling (`netsor_general_resample_law`) and the row map with "
               "empirical parameters (`GenX.rowInv_all`) as in `netsor_moment_master_theorem`, with every in-probability "
               "step (`lln_param`, `cholRec_cvp`, `CvP.mul`, inverse) replaced by its tail-constant version."),
    terms=(),
    lean_identity="""
∀ {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)
  (K : ℕ) (cφ cψ : ℕ → RatesGen.QC) (lam Θ : ℝ),
  RatesGen.PhiReg φ cφ Θ K → RatesGen.PhiReg ψ cψ Θ K → 0 < lam →
  (∀ u < K, lam ≤ Programs.cholRec (Programs.cls mat tr)
      (Programs.GenX.gramG mat tr σ φ u (Programs.GenX.thetaStarG mat tr σ φ ψ K u)) u u) →
  (∀ s t q, |Programs.GenX.thetaStarG mat tr σ φ ψ K K s t q| ≤ Θ) →
  let cm := RatesGen.cMax (Programs.cls mat tr) K
  let R := RatesGen.rPar σ cφ cψ lam Θ cm K
  (∀ s t q (n : ℕ), 1 ≤ n → ∀ x : ℝ, 0 < x →
    Limits.weightLaw n K {E | x ≤ |Programs.GenX.thetaHatG mat tr σ φ ψ K K E s t q
        - Programs.GenX.thetaStarG mat tr σ φ ψ K K s t q|}
      ≤ ENNReal.ofReal (R.A / (n * x ^ 2) + R.B / n)) ∧
  (∀ (f : (Fin K → ℝ) → ℝ) (Lf : ℝ) (pf : ℕ), Limits.PseudoLipschitz f Lf pf → |f 0| ≤ Lf →
    ∀ (n : ℕ), 1 ≤ n → ∀ x : ℝ, 0 < x →
    Programs.matsLaw M n {Ws | x ≤ |(∑ i, f (Programs.GenX.gvarsT mat tr (Programs.GenX.xM σ φ ψ) n K Ws i)) / n
        - ∫ ξ, f (Programs.GenX.zG mat tr σ φ K (Programs.GenX.thetaStarG mat tr σ φ ψ K K) ξ)
            ∂(Programs.stdPi K)|}
      ≤ ENNReal.ofReal ((RatesGen.rTest σ cφ cψ lam Θ cm K Lf pf).A / (n * x ^ 2)
          + (RatesGen.rTest σ cφ cψ lam Θ cm K Lf pf).B / n)) ∧
  (∀ b < K, ∀ (n : ℕ), 1 ≤ n → ∀ x : ℝ, 0 < x →
    Programs.matsLaw M n {Ws | x ≤ |Programs.GenX.momF ψ
          (Programs.GenX.gvarsT mat tr (Programs.GenX.xM σ φ ψ) n K Ws) b
        - Programs.GenX.pg (Programs.GenX.thetaStarG mat tr σ φ ψ K K) 4 b b|}
      ≤ ENNReal.ofReal (R.A / (n * x ^ 2) + R.B / n)) ∧
  (∀ (n : ℕ), 1 ≤ n → ∀ x : ℝ, 0 < x →
    Programs.matsLaw M n {Ws | x ≤ |Programs.GenX.momF ψ
          (Programs.GenX.gvarsT mat tr (Programs.GenX.xM σ φ ψ) n K Ws) K
        - ∫ ξ, ψ K (fun c : Fin K => Programs.GenX.pg (Programs.GenX.thetaStarG mat tr σ φ ψ K K) 4 c c)
            (Programs.GenX.zG mat tr σ φ K (Programs.GenX.thetaStarG mat tr σ φ ψ K K) ξ) ∂(Programs.stdPi K)|}
      ≤ ENNReal.ofReal ((RatesGen.rMomTop σ cφ cψ lam Θ cm K).A / (n * x ^ 2)
          + (RatesGen.rMomTop σ cφ cψ lam Θ cm K).B / n))
""",
)

NETSOR_LIMIT_PARAM_BOUND = Claim(
    name="netsor_limit_param_bound",
    used_by="hypothesis (iii) of `netsor_master_rate` from (i) and (ii): a proved Θ (`netsor_mlp_t_steps_rate`)",
    statement=("Under (ii) of `netsor_master_rate`, and (i) at every moment bound Θ' >= 0 with constants cφ Θ', "
               "cψ Θ', every entry of the limit parameters θ*_K is bounded by `RatesGen.thBd` (stage by stage, at "
               "the bound Θ_k of the earlier stages: |L*_kt| <= √Γ*_kk <= √I_gram, |λ*_k| <= 1/lam, "
               "|c*_tk| <= I_Ż (1 + cm √I_gram), |m*_k| <= I_mom, h* = 0, the I the `iBd` bounds on the Gaussian "
               "integrals of the stage-k integrands, cm = `cMax`). Much cruder than a computed θ* (1e198 for the "
               "3-instruction witness, whose θ* entries are 0 or 1)."),
    terms=(),
    lean_identity="""
∀ {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)
  (K : ℕ) (cφ cψ : ℝ → ℕ → RatesGen.QC) (lam : ℝ),
  (∀ Θ, 0 ≤ Θ → RatesGen.PhiReg φ (cφ Θ) Θ K) → (∀ Θ, 0 ≤ Θ → RatesGen.PhiReg ψ (cψ Θ) Θ K) → 0 < lam →
  (∀ u < K, lam ≤ Programs.cholRec (Programs.cls mat tr)
      (Programs.GenX.gramG mat tr σ φ u (Programs.GenX.thetaStarG mat tr σ φ ψ K u)) u u) →
  ∀ s t q, |Programs.GenX.thetaStarG mat tr σ φ ψ K K s t q|
    ≤ RatesGen.thBd σ cφ cψ lam (RatesGen.cMax (Programs.cls mat tr) K) K
""",
)

NETSOR_MLP_T_STEPS_RATE = Claim(
    name="netsor_mlp_t_steps_rate",
    used_by=("the n^-1/2 rate of the EXECUTED network's output along T μP SGD steps (rate version of "
             "`netsor_mlp_t_steps_executed_free`)"),
    statement=("The executed network of `netsor_mlp_t_steps_executed` (x ↦ ⟨v, act(W act(U x)/√n)⟩_n trained for T "
               "μP SGD steps, learning rate η n on U, W, v, on x0 = (1, 0), from the program's arrays, "
               "`GenX.tState`). Hypotheses: act, act' (`dact`) and ℓ' (`dl`) κ-Lipschitz, |act 0|, |dl 0| <= κ and "
               "|act'| <= κ (bounded, as in `netsor_mlp_t_steps_free`: tanh, gelu, silu; with an unbounded act' the "
               "growth degree doubles at every step); every limit pivot of the program (`GenX.tMat`, `tTr`, "
               "`tPhi`, `tPsi`, `tK T` instructions) is >= lam > 0. (1) The inputs and moments are regular "
               "(`RatesGen.PhiReg`) with the explicit constants `RatesGen.tPhiC`, `tPsiC` at every moment bound Θ "
               "(recursions over the steps mirroring `GenX.h1F`, `h2F`, `vF`, `d2F`). (2) For every t <= T and "
               "n >= 1, ε > 0: P(|f_t − f*_t| >= ε) <= R.A/(n ε²) + R.B/n, f_t the executed output after t steps, "
               "f*_t the limit moment pg θ* 4 (outIdx t) (outIdx t), R = `rPar` of the program at Θ = `thBd`. Proof: "
               "f_t is the program moment at every width (`GenX.tState_out`); (1) gives `netsor_master_rate`'s (i), "
               "`netsor_limit_param_bound` its (iii). The pivot hypothesis can fail in real training: a vanishing "
               "limit loss derivative ℓ'(f*_t) = 0, η = 0, or linearly dependent limit features act(h1_t); there "
               "only `netsor_mlp_t_steps_executed_free` (no rate) applies. Not yet shown satisfiable for T >= 1 "
               "(round 2 proves the reused pivots nonzero, not the last uses). The constant is 10^(3e56) at T = 1 "
               "(10^(2.9e7) with a computed Θ = 1 through `netsor_master_rate`)."),
    terms=(),
    lean_identity="""
∀ (act dact dl : ℝ → ℝ) (κ η lam : ℝ) (T : ℕ),
  (∀ x y, |act x - act y| ≤ κ * |x - y|) → (∀ x y, |dact x - dact y| ≤ κ * |x - y|) →
  (∀ x y, |dl x - dl y| ≤ κ * |x - y|) → |act 0| ≤ κ → (∀ x, |dact x| ≤ κ) → |dl 0| ≤ κ →
  (∀ Θ, RatesGen.PhiReg (Programs.GenX.tPhi act dact dl η T) (fun _ => RatesGen.tPhiC κ η Θ T) Θ (Programs.GenX.tK T) ∧
    RatesGen.PhiReg (Programs.GenX.tPsi act dact dl η T) (fun _ => RatesGen.tPsiC κ η Θ T) Θ (Programs.GenX.tK T)) ∧
  (0 < lam →
    (∀ u < Programs.GenX.tK T, lam ≤ Programs.cholRec (Programs.cls (Programs.GenX.tMat T) (Programs.GenX.tTr T))
        (Programs.GenX.gramG (Programs.GenX.tMat T) (Programs.GenX.tTr T) (fun _ => 1)
          (Programs.GenX.tPhi act dact dl η T) u
          (Programs.GenX.thetaStarG (Programs.GenX.tMat T) (Programs.GenX.tTr T) (fun _ => 1)
            (Programs.GenX.tPhi act dact dl η T) (Programs.GenX.tPsi act dact dl η T) (Programs.GenX.tK T) u)) u u) →
    let cm := RatesGen.cMax (Programs.cls (Programs.GenX.tMat T) (Programs.GenX.tTr T)) (Programs.GenX.tK T)
    let Θ := RatesGen.thBd (fun _ => 1) (fun Θ _ => RatesGen.tPhiC κ η Θ T) (fun Θ _ => RatesGen.tPsiC κ η Θ T)
      lam cm (Programs.GenX.tK T)
    let R := RatesGen.rPar (fun _ => 1) (fun _ => RatesGen.tPhiC κ η Θ T) (fun _ => RatesGen.tPsiC κ η Θ T) lam Θ cm
      (Programs.GenX.tK T)
    ∀ t ≤ T, ∀ (n : ℕ), 1 ≤ n → ∀ ε : ℝ, 0 < ε →
      Programs.matsLaw (Programs.GenX.tK T + 1) n {Ws | ε ≤ |Programs.GenX.netOut act
            (Programs.GenX.tState act dact dl η T Ws t).2.1 (Programs.GenX.tState act dact dl η T Ws t).1
            (Programs.GenX.tState act dact dl η T Ws t).2.2 ![1, 0]
          - Programs.GenX.pg (Programs.GenX.thetaStarG (Programs.GenX.tMat T) (Programs.GenX.tTr T) (fun _ => 1)
              (Programs.GenX.tPhi act dact dl η T) (Programs.GenX.tPsi act dact dl η T) (Programs.GenX.tK T)
              (Programs.GenX.tK T)) 4 (Programs.GenX.outIdx T t) (Programs.GenX.outIdx T t)|}
        ≤ ENNReal.ofReal (R.A / (n * ε ^ 2) + R.B / n))
""",
)

NETSOR_MASTER_RATE_WITNESS = Claim(
    name="netsor_master_rate_witness",
    used_by="non-vacuity of `netsor_master_rate`: its hypotheses hold for a program with a transposed reuse",
    statement=("One matrix W used forward, transposed, then forward on the transposed output: g0 = W 1, "
               "g1 = Wᵀ 1, g2 = W g1 (σ ≡ 1, φ_2(m; u) = u_1, every other input 1, no moments). Every limit pivot "
               "is >= 1, the nonlinearities satisfy `PhiReg` at every Θ (constants (1, 0, 1) for φ_2, (1, 0, 0) for "
               "the constant inputs, 0 for ψ), and the limit is not the Gaussian-independence answer: E Z2 = 1 (the "
               "Ż term of W Wᵀ 1 / n), so `netsor_master_rate` applies with lam = 1 to a limit with a nonzero Ż "
               "coefficient. The probability bound it gives is nontrivial only at astronomical width (A ~ 1e113 at "
               "Θ = 1)."),
    terms=(),
    lean_identity="""
let mat : ℕ → Fin 1 := fun _ => 0
let tr : ℕ → Bool := fun k => decide (k = 1)
let σ : ℕ → ℝ := fun _ => 1
let φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ := fun k _ u => if k = 2 then Programs.eg u 1 else 1
let ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ := fun _ _ _ => 0
(∀ u < 3, 1 ≤ Programs.cholRec (Programs.cls mat tr)
    (Programs.GenX.gramG mat tr σ φ u (Programs.GenX.thetaStarG mat tr σ φ ψ 3 u)) u u) ∧
  (∀ Θ, RatesGen.PhiReg φ (fun a => if a = 2 then RatesGen.qCoord else ⟨1, 0, 0⟩) Θ 3 ∧
    RatesGen.PhiReg ψ (fun _ => ⟨0, 0, 0⟩) Θ 3) ∧
  ∫ ξ, Programs.GenX.zG mat tr σ φ 3 (Programs.GenX.thetaStarG mat tr σ φ ψ 3 3) ξ 2 ∂(Programs.stdPi 3) = 1
""",
)

RATE_TO_WIDTH = Claim(
    name="rate_to_width",
    used_by=("the engine's proved minimum width: from tail constants (A, B) of a positive mean-square-like statistic "
             "X → x* (`netsor_master_rate`), the width from which X lies within the factor F² of x* (its root "
             "within F) with probability >= 1 − δ"),
    statement=("For any family X_n with P(|X_n − x*| >= t) <= A/(n t²) + B/n (n >= 1, t > 0; `RatesGen.CvR`), "
               "x* > 0, F > 1, δ > 0: every n >= `RatesGen.widthMin` = (A / (x* (1 − F⁻²))² + B) / δ has "
               "P(X_n < x*/F² or X_n > F² x*) <= δ (the window's nearer edge is x*(1 − F⁻²) away)."),
    terms=(),
    lean_identity="""
∀ {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] (μ : ∀ n, Measure (Ω n)) (X : ∀ n, Ω n → ℝ) (xs : ℝ)
  (r : RatesGen.RC) (F δ : ℝ),
  RatesGen.CvR μ X xs r → 0 < xs → 1 < F → 0 < δ →
  ∀ n : ℕ, 1 ≤ n → RatesGen.widthMin r xs F δ ≤ n →
    μ n {ω | X n ω < xs / F ^ 2 ∨ F ^ 2 * xs < X n ω} ≤ ENNReal.ofReal δ
""",
)

CLAIMS: tuple[Claim, ...] = (NETSOR_MASTER_RATE, NETSOR_LIMIT_PARAM_BOUND, NETSOR_MLP_T_STEPS_RATE,
                             NETSOR_MASTER_RATE_WITNESS, RATE_TO_WIDTH)

EXTRA_THEOREMS: tuple[str, ...] = ()

__all__ = claim_exports(globals())
