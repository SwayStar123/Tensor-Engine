"""Non-asymptotic Tensor Programs master theorem: an n^-1/2 rate with explicit constants for general NETSOR⊤+
programs (`Programs.GenX`) and for the executed T-step training of `netsor_mlp_t_steps_executed`.

The constants (`RatesGen.rPar`, `rTest`, `rMom`, `thBd`, `tPhiC`, `tPsiC`, `cMax`, `widthMin`) are closed-form
recursions in `formal/TensorEngine/Proofs/RatesGeneral/Defs.lean`.

They are astronomically loose: at feasible (lam, Θ), A ~ 1e14 for one instruction, ~1e115 for the 3-instruction
witness, ~10^(6.4e7) for one SGD step of the MLP (the T = 1 witness with y = η = 1, Θ = 3), by a Python transcription of
Defs.lean (tests/test_claims_rates_general.py). The content is the n^-1/2 exponent and the 1/δ dependence; no engine
width reads these constants.
"""
from __future__ import annotations

from .core import Bounds, Claim, claim_exports

AREA = "RatesGeneral"
LEAN_IMPORTS: tuple[str, ...] = ("TensorEngine.Proofs.Limits.Defs",
                                 "TensorEngine.Proofs.Programs.General.X.MlpTDefs",
                                 "TensorEngine.Proofs.RatesGeneral.Defs")
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory")

_HYP = ("Hypotheses: (i) every input and moment nonlinearity is regular in (moments, row) with explicit constants "
        "(`RatesGen.PhiReg`, moments as a parameter); (ii) every limit pivot of a use whose matrix is used again "
        "before K is >= lam > 0 and every other pivot is 0 or >= lam (`RatesGen.PivotOK`; implies "
        "`NonDegenerateG`); (iii) every entry of the limit parameters θ*_K is bounded by Θ "
        "(`netsor_limit_param_bound` proves a cruder Θ). (ii) and (iii) are properties of the deterministic limit, "
        "not checked by any code. Gaussian weights, square n x n matrices, every n >= 1. ")

_FORM = ("Every bound has the form P(|X − x*| >= t) <= A/(n t²) + B/n (`RatesGen.CvR`), so n >= (A/ε² + B)/δ gives "
         "probability <= δ (`rate_to_width`); by the separate lemmas `RatesGen.CvR.cvI` / `RatesGen.CvR.cvP`, each such "
         "bound puts its bad events in the O(1/n) rate ideal (`Rate.CvI Rate.InvRate`), hence in probability. No mean-square "
         "bound is claimed: the empirical parameters contain inverse empirical pivots, which have no finite-n moment. ")


_PIVOTS = """(∀ u < K, RatesGen.PivotOK lam (Programs.cholRec (Programs.cls mat tr)
      (Programs.GenX.gramG mat tr σ φ u (Programs.GenX.thetaStarG mat tr σ φ ψ K u)) u u) (Programs.usedLater mat K u))"""

NETSOR_MASTER_RATE = Claim(
    name="netsor_master_rate",
    conditional_on=("bounded limit parameters (not checked)",),
    used_by=("no engine width reads it: the n^-1/2 exponent and the 1/δ dependence for general NETSOR⊤+ programs; "
             "nontrivial only for n ≳ 1e14/(t² δ) (one instruction) to 1e115/(t² δ) (the 3-instruction witness)"),
    statement=("Exponent-only result (the n^-1/2 rate and the 1/δ dependence; the constants are astronomical, not a "
               "usable width). Non-asymptotic master theorem for NETSOR⊤+ (the program of "
               "`netsor_moment_master_theorem`: "
               "`GenX.gvarsT` with the input map `GenX.xM σ φ ψ`, M square n x n matrices with iid N(0, 1) entries, "
               "any number of forward and transposed uses of each matrix, scalar moments entering later inputs as "
               "coefficients). " + _HYP + _FORM + "Conclusions, with the constants of `RatesGeneral/Defs.lean` "
               "(cm = `cMax (cls mat tr) K`): (1) for every pseudo-Lipschitz f (constant Lf, degree pf, |f 0| <= Lf) "
               "the EXECUTED average (1/n) Σ_i f(g^0_i, ..., g^(K-1)_i) is within t of E f(Z), Z = `GenX.zG K θ*_K ξ`, "
               "with constants `rTest K Lf pf`; (2) every moment m_b, b <= K, is within t of its limit in "
               "`netsor_moment_master_theorem` (2), with constants `rMom`. Proof: the in-probability steps of that "
               "theorem replaced by their tail-constant versions (`RatesGen.thetaHat_cvr`)."),
    terms=(),
    lean_identity="""
∀ {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)
  (K : ℕ) (cφ cψ : ℕ → RatesGen.QC) (lam Θ : ℝ),
  RatesGen.PhiReg φ cφ Θ K → RatesGen.PhiReg ψ cψ Θ K → 0 < lam →
  """ + _PIVOTS + """ →
  ∀ (hp_bounded_limit_parameters_not_checked_ : ∀ s t q, |Programs.GenX.thetaStarG mat tr σ φ ψ K K s t q| ≤ Θ),
  let cm := RatesGen.cMax (Programs.cls mat tr) K
  (∀ (f : (Fin K → ℝ) → ℝ) (Lf : ℝ) (pf : ℕ), Limits.PseudoLipschitz f Lf pf → |f 0| ≤ Lf →
    ∀ (n : ℕ), 1 ≤ n → ∀ x : ℝ, 0 < x →
    Programs.matsLaw M n {Ws | x ≤ |(∑ i, f (Programs.GenX.gvarsT mat tr (Programs.GenX.xM σ φ ψ) n K Ws i)) / n
        - ∫ ξ, f (Programs.GenX.zG mat tr σ φ K (Programs.GenX.thetaStarG mat tr σ φ ψ K K) ξ)
            ∂(Programs.stdPi K)|}
      ≤ ENNReal.ofReal ((RatesGen.rTest σ cφ cψ lam Θ cm K Lf pf).A / (n * x ^ 2)
          + (RatesGen.rTest σ cφ cψ lam Θ cm K Lf pf).B / n)) ∧
  (∀ b ≤ K, ∀ (n : ℕ), 1 ≤ n → ∀ x : ℝ, 0 < x →
    Programs.matsLaw M n {Ws | x ≤ |Programs.GenX.momF ψ
          (Programs.GenX.gvarsT mat tr (Programs.GenX.xM σ φ ψ) n K Ws) b
        - ∫ ξ, ψ b (fun c : Fin b => Programs.GenX.pg (Programs.GenX.thetaStarG mat tr σ φ ψ K b) 4 c c)
            (Programs.GenX.zG mat tr σ φ b (Programs.GenX.thetaStarG mat tr σ φ ψ K b) ξ) ∂(Programs.stdPi b)|}
      ≤ ENNReal.ofReal ((RatesGen.rMom σ cφ cψ lam Θ cm K).A / (n * x ^ 2)
          + (RatesGen.rMom σ cφ cψ lam Θ cm K).B / n))
""",
)

NETSOR_LIMIT_PARAM_BOUND = Claim(
    name="netsor_limit_param_bound",
    used_by="hypothesis (iii) of `netsor_master_rate` from (i) and (ii): a proved Θ (`netsor_mlp_t_steps_rate`)",
    statement=("Exponent-only, as `netsor_master_rate`. Under (ii) of `netsor_master_rate`, and (i) at every moment "
               "bound Θ' >= 0, every entry of θ*_K is "
               "bounded by `RatesGen.thBd` (defined stage by stage in Defs.lean). Much cruder than the limit itself "
               "(1e205 for the 3-instruction witness, whose θ* entries are 0 or 1)."),
    terms=(),
    lean_identity="""
∀ {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)
  (K : ℕ) (cφ cψ : ℝ → ℕ → RatesGen.QC) (lam : ℝ),
  (∀ Θ, 0 ≤ Θ → RatesGen.PhiReg φ (cφ Θ) Θ K) → (∀ Θ, 0 ≤ Θ → RatesGen.PhiReg ψ (cψ Θ) Θ K) → 0 < lam →
  """ + _PIVOTS + """ →
  ∀ s t q, |Programs.GenX.thetaStarG mat tr σ φ ψ K K s t q|
    ≤ RatesGen.thBd σ cφ cψ lam (RatesGen.cMax (Programs.cls mat tr) K) K
""",
)

_T_PIVOTS = """(∀ u < Programs.GenX.tK T, RatesGen.PivotOK lam
      (Programs.cholRec (Programs.cls (Programs.GenX.tMat T) (Programs.GenX.tTr T))
        (Programs.GenX.gramG (Programs.GenX.tMat T) (Programs.GenX.tTr T) (fun _ => 1)
          (Programs.GenX.tPhi act dact dl η T) u
          (Programs.GenX.thetaStarG (Programs.GenX.tMat T) (Programs.GenX.tTr T) (fun _ => 1)
            (Programs.GenX.tPhi act dact dl η T) (Programs.GenX.tPsi act dact dl η T) (Programs.GenX.tK T) u)) u u)
      (Programs.usedLater (Programs.GenX.tMat T) (Programs.GenX.tK T) u))"""

_T_LIMIT = """∫ ξ, Programs.GenX.tPsi act dact dl η T (Programs.GenX.outIdx T t)
            (fun c : Fin (Programs.GenX.outIdx T t) => Programs.GenX.pg (Programs.GenX.thetaStarG
              (Programs.GenX.tMat T) (Programs.GenX.tTr T) (fun _ => 1) (Programs.GenX.tPhi act dact dl η T)
              (Programs.GenX.tPsi act dact dl η T) (Programs.GenX.tK T) (Programs.GenX.outIdx T t)) 4 c c)
            (Programs.GenX.zG (Programs.GenX.tMat T) (Programs.GenX.tTr T) (fun _ => 1)
              (Programs.GenX.tPhi act dact dl η T) (Programs.GenX.outIdx T t)
              (Programs.GenX.thetaStarG (Programs.GenX.tMat T) (Programs.GenX.tTr T) (fun _ => 1)
                (Programs.GenX.tPhi act dact dl η T) (Programs.GenX.tPsi act dact dl η T) (Programs.GenX.tK T)
                (Programs.GenX.outIdx T t)) ξ)
          ∂(Programs.stdPi (Programs.GenX.outIdx T t))"""

NETSOR_MLP_T_STEPS_RATE = Claim(
    name="netsor_mlp_t_steps_rate",
    used_by=("the n^-1/2 rate of the EXECUTED network's output along T training steps: the rate version of "
             "`netsor_mlp_t_steps_executed_free` (same executed output, same limit); no engine code reads it"),
    statement=("Exponent-only, as `netsor_master_rate` (the constant below is no usable width). The executed network "
               "of `netsor_mlp_t_steps_executed` (x ↦ ⟨v, act(W act(U x)/√n)⟩_n trained for T "
               "steps with dact and dl, learning rate η n, on x0 = (1, 0); μP SGD on a loss ℓ when dact = act', "
               "dl = ℓ'). Hypotheses: act, dact, dl κ-Lipschitz, |act 0|, |dl 0| <= κ, |dact| <= κ (tanh, gelu, silu); "
               "the program's limit pivots satisfy (ii) of `netsor_master_rate`. (1) The inputs and moments are "
               "regular (`RatesGen.PhiReg`) with constants `RatesGen.tPhiC`, `tPsiC` at every Θ. (2) For every t <= T, "
               "n >= 1, ε > 0: P(|f_t − f*_t| >= ε) <= R.A/(n ε²) + R.B/n, f_t the executed output after t steps, "
               "f*_t the limit of `netsor_mlp_t_steps_executed_free`, R = `rMom` of the program at Θ = `thBd`. "
               "(ii) is shown satisfiable by `netsor_mlp_t_steps_rate_witness` (T = 1, linear act; not for T >= 2 or "
               "nonlinear act), and can fail in real training (a vanishing limit loss derivative at a reused "
               "backward use, η = 0, linearly dependent limit features); there only "
               "`netsor_mlp_t_steps_executed_free` (no rate) applies. The constant is 10^(6.4e7) at T = 1 with Θ = 3 "
               "(the witness at y = η = 1) and 10^(5.9e56) with Θ = `thBd`."),
    terms=(),
    lean_identity="""
∀ (act dact dl : ℝ → ℝ) (κ η lam : ℝ) (T : ℕ),
  (∀ x y, |act x - act y| ≤ κ * |x - y|) → (∀ x y, |dact x - dact y| ≤ κ * |x - y|) →
  (∀ x y, |dl x - dl y| ≤ κ * |x - y|) → |act 0| ≤ κ → (∀ x, |dact x| ≤ κ) → |dl 0| ≤ κ →
  (∀ Θ, RatesGen.PhiReg (Programs.GenX.tPhi act dact dl η T) (fun _ => RatesGen.tPhiC κ η Θ T) Θ (Programs.GenX.tK T) ∧
    RatesGen.PhiReg (Programs.GenX.tPsi act dact dl η T) (fun _ => RatesGen.tPsiC κ η Θ T) Θ (Programs.GenX.tK T)) ∧
  (0 < lam →
    """ + _T_PIVOTS + """ →
    let cm := RatesGen.cMax (Programs.cls (Programs.GenX.tMat T) (Programs.GenX.tTr T)) (Programs.GenX.tK T)
    let Θ := RatesGen.thBd (fun _ => 1) (fun Θ _ => RatesGen.tPhiC κ η Θ T) (fun Θ _ => RatesGen.tPsiC κ η Θ T)
      lam cm (Programs.GenX.tK T)
    let R := RatesGen.rMom (fun _ => 1) (fun _ => RatesGen.tPhiC κ η Θ T) (fun _ => RatesGen.tPsiC κ η Θ T) lam Θ cm
      (Programs.GenX.tK T)
    ∀ t ≤ T, ∀ (n : ℕ), 1 ≤ n → ∀ ε : ℝ, 0 < ε →
      Programs.matsLaw (Programs.GenX.tK T + 1) n {Ws | ε ≤ |Programs.GenX.netOut act
            (Programs.GenX.tState act dact dl η T Ws t).2.1 (Programs.GenX.tState act dact dl η T Ws t).1
            (Programs.GenX.tState act dact dl η T Ws t).2.2 ![1, 0]
          - """ + _T_LIMIT + """|}
        ≤ ENNReal.ofReal (R.A / (n * ε ^ 2) + R.B / n))
""",
)

NETSOR_MLP_T_STEPS_RATE_WITNESS = Claim(
    name="netsor_mlp_t_steps_rate_witness",
    used_by="non-vacuity of `netsor_mlp_t_steps_rate`: its pivot hypothesis holds for one step of a linear MLP",
    statement=("T = 1, act = id, dact = 1, dl(f) = f − y with y ≠ 0, η ≠ 0 (μP SGD on ℓ(f) = (f − y)²/2 of the "
               "linear network; κ = max(1, |y|) satisfies the regularity hypotheses). Every limit pivot of the "
               "12-instruction program is >= lam = min(1, |y|, |η y|) (placeholders 1, W forward on h1_0 1, Wᵀ on "
               "δh2_0 |y|, W forward on h1_1 = h1_0 − η Wᵀδh2_0/√n |η y|), every entry of θ* is bounded by "
               "Θ = max(1, |y|, 1/|y|, 3 |η y|, y² |1 − 3η|), and the limit output after the step is "
               "f*_1 = 3 η y ≠ 0 (one contribution per trained layer), so the rate is about a moving limit."),
    terms=(),
    lean_identity="""
∀ (y η : ℝ), y ≠ 0 → η ≠ 0 →
  let act : ℝ → ℝ := fun x => x
  let dact : ℝ → ℝ := fun _ => 1
  let dl : ℝ → ℝ := fun f => f - y
  let T : ℕ := 1
  let lam : ℝ := min 1 (min |y| |η * y|)
  (∀ u < Programs.GenX.tK T, lam ≤ Programs.cholRec (Programs.cls (Programs.GenX.tMat T) (Programs.GenX.tTr T))
      (Programs.GenX.gramG (Programs.GenX.tMat T) (Programs.GenX.tTr T) (fun _ => 1)
        (Programs.GenX.tPhi act dact dl η T) u
        (Programs.GenX.thetaStarG (Programs.GenX.tMat T) (Programs.GenX.tTr T) (fun _ => 1)
          (Programs.GenX.tPhi act dact dl η T) (Programs.GenX.tPsi act dact dl η T) (Programs.GenX.tK T) u)) u u) ∧
  (∀ s t q, |Programs.GenX.thetaStarG (Programs.GenX.tMat T) (Programs.GenX.tTr T) (fun _ => 1)
      (Programs.GenX.tPhi act dact dl η T) (Programs.GenX.tPsi act dact dl η T) (Programs.GenX.tK T)
      (Programs.GenX.tK T) s t q| ≤ max 1 (max |y| (max |y|⁻¹ (max (3 * |η * y|) (y ^ 2 * |1 - 3 * η|))))) ∧
  (let t : ℕ := 1
   """ + _T_LIMIT + """ = 3 * η * y)
""",
)

NETSOR_MASTER_RATE_WITNESS = Claim(
    name="netsor_master_rate_witness",
    used_by=("non-vacuity of `netsor_master_rate` for a moment-free program (ψ ≡ 0) with a transposed reuse; "
             "`netsor_mlp_t_steps_rate_witness` is the witness with moments"),
    statement=("One matrix W used forward, transposed, then forward on the transposed output: g0 = W 1, "
               "g1 = Wᵀ 1, g2 = W g1 (σ ≡ 1, φ_2(m; u) = u_1, every other input 1, no moments). Every limit pivot "
               "is >= 1, the nonlinearities satisfy `PhiReg` at every Θ with the constants `qCoord` = (1, 0, 1), "
               "and the limit is not the Gaussian-independence answer: E Z2 = 1 (the Ż term of W Wᵀ 1 / n), so "
               "`netsor_master_rate` applies with lam = 1, Θ = 1 to a limit with a nonzero Ż coefficient. The "
               "probability bound it gives is nontrivial only at astronomical width (A ~ 1e115)."),
    terms=(),
    lean_identity="""
let mat : ℕ → Fin 1 := fun _ => 0
let tr : ℕ → Bool := fun k => decide (k = 1)
let σ : ℕ → ℝ := fun _ => 1
let φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ := fun k _ u => if k = 2 then Programs.eg u 1 else 1
let ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ := fun _ _ _ => 0
(∀ u < 3, 1 ≤ Programs.cholRec (Programs.cls mat tr)
    (Programs.GenX.gramG mat tr σ φ u (Programs.GenX.thetaStarG mat tr σ φ ψ 3 u)) u u) ∧
  (∀ Θ, RatesGen.PhiReg φ (fun _ => RatesGen.qCoord) Θ 3 ∧ RatesGen.PhiReg ψ (fun _ => RatesGen.qCoord) Θ 3) ∧
  ∫ ξ, Programs.GenX.zG mat tr σ φ 3 (Programs.GenX.thetaStarG mat tr σ φ ψ 3 3) ξ 2 ∂(Programs.stdPi 3) = 1
""",
)

RATE_TO_WIDTH = Claim(
    name="rate_to_width",
    bounds=Bounds.UPPER,
    used_by=("no engine consumer: the width from which tail constants (A, B) of a positive statistic X → x* "
             "(`netsor_master_rate`) keep X within the factor F² of x* (its root within F) with probability "
             ">= 1 − δ"),
    statement=("For any family X_n with P(|X_n − x*| >= t) <= A/(n t²) + B/n (n >= 1, t > 0; `RatesGen.CvR`), "
               "x* > 0, F > 1, δ > 0: every n >= `RatesGen.widthMin` = (A / (x* (1 − F⁻²))² + B) / δ has "
               "P(X_n < x*/F² or X_n > F² x*) <= δ (the window's nearer edge is x*(1 − F⁻²) away)."),
    terms=(),
    lean_identity="""
∀ {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] (μ : ∀ n, Measure (Ω n)) (X : ∀ n, Ω n → ℝ) (xs : ℝ)
  (r : RatesGen.RC) (F δ : ℝ),
  RatesGen.CvR μ X xs r → 0 < xs → 1 < F → 0 < δ →
  ∀ n : ℕ, ∀ (hr_at_least_one_term : 1 ≤ n) (hd_width_threshold : RatesGen.widthMin r xs F δ ≤ n),
    μ n {ω | X n ω < xs / F ^ 2 ∨ F ^ 2 * xs < X n ω} ≤ ENNReal.ofReal δ
""",
)

MSE_WINDOW = Claim(
    name="mse_window",
    bounds=Bounds.UPPER,
    used_by=("min_width (`_Chain._width`: only part (2): a nonnegative combination Σ_a w_a X_a of "
             "mean-square-controlled statistics, the executed mean squares at the stated positions, has "
             "root-mean-square error <= Σ_a w_a √(M_a/n) (Minkowski; no independence across a). Part (1), the "
             "Chebyshev window around the limit, is `mse_window_interval` with the limit as the reported value)"),
    statement=("(1) `RatesGen.mse_to_width`: for X measurable on a probability space or any measure space, x* > 0, "
               "F > 1, ∫ (X − x*)² <= M/n implies μ{X < x*/F² or X > F² x*} <= M / (n (x*(1 − F⁻²))²). "
               "(2) `RatesGen.mse_minkowski`: for a finite family X_a with ∫ (X_a − x_a)² <= M_a/n and weights "
               "w_a >= 0, ∫ (Σ w_a X_a − Σ w_a x_a)² <= (Σ w_a √(M_a/n))². Lower integrals (ENNReal), so no "
               "integrability side condition."),
    terms=(),
    lean_identity="""
(∀ {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) (X : Ω → ℝ), ∀ (hr_measurable : AEMeasurable X μ),
  ∀ (xs F M : ℝ) (n : ℕ), 0 < xs → 1 < F →
    ∫⁻ ω, ENNReal.ofReal ((X ω - xs) ^ 2) ∂μ ≤ ENNReal.ofReal (M / n) →
    μ {ω | X ω < xs / F ^ 2 ∨ F ^ 2 * xs < X ω} ≤ ENNReal.ofReal (M / (n * (xs * (1 - 1 / F ^ 2)) ^ 2))) ∧
(∀ {Ω ι : Type*} [MeasurableSpace Ω] (μ : Measure Ω) (s : Finset ι) (X : ι → Ω → ℝ),
  ∀ (hr_measurable : ∀ a ∈ s, AEMeasurable (X a) μ), ∀ (x M w : ι → ℝ) (n : ℕ)
    (hf_position_weights : ∀ a ∈ s, 0 ≤ w a),
    (∀ a ∈ s, ∫⁻ ω, ENNReal.ofReal ((X a ω - x a) ^ 2) ∂μ ≤ ENNReal.ofReal (M a / n)) →
    ∫⁻ ω, ENNReal.ofReal ((∑ a ∈ s, w a * X a ω - ∑ a ∈ s, w a * x a) ^ 2) ∂μ
      ≤ ENNReal.ofReal ((∑ a ∈ s, w a * Real.sqrt (M a / n)) ^ 2))
""",
)

CLAIMS: tuple[Claim, ...] = (NETSOR_MASTER_RATE, NETSOR_LIMIT_PARAM_BOUND, NETSOR_MLP_T_STEPS_RATE,
                             NETSOR_MLP_T_STEPS_RATE_WITNESS, NETSOR_MASTER_RATE_WITNESS, RATE_TO_WIDTH, MSE_WINDOW)

# the main lemmas under the claims: the empirical-parameter rate (about the resampled program's θ̂), the tail calculus
# (rate LLN, Cholesky and pivot tails), the law transfer and the regularity of the training program
EXTRA_THEOREMS: tuple[str, ...] = (
    "RatesGen.lln_rate", "RatesGen.cholRec_cvr_rank", "RatesGen.pivot_cvr_last",
    "RatesGen.diag_cvr", "RatesGen.param_step", "RatesGen.thetaHat_cvr", "RatesGen.exec_agree",
    "RatesGen.master_test", "RatesGen.master_mom_lt", "RatesGen.master_mom_top", "RatesGen.thetaStar_le_thBd",
    "RatesGen.phiReg_tPhi", "RatesGen.phiReg_tPsi", "RatesGen.netsor_mlp_t_steps_rate_witness_pivotOK",
    "RatesGen.CvR.cvI", "RatesGen.CvR.cvP", "Rate.rateIdeal_invRate")

__all__ = claim_exports(globals())
