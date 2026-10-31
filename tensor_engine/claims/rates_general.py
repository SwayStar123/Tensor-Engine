"""Non-asymptotic Tensor Programs master theorem: an n^-1/2 rate with an explicit constant for general NETSOR⊤+
programs (`Programs.GenX`, the program object of `netsor_moment_master_theorem`) and for the executed T-step
training of `netsor_mlp_t_steps_executed`.

Lean: the constants the statements name (`RatesGen.rPar`, `rTest`, `rMom`, `thBd`, `tPhiC`, `tPsiC`, `cMax`,
`widthMin`: closed-form recursions over the instruction index, built from the tail calculus `RC`/`CvR` and the
regularity calculus `QC`/`QPL`) are in `formal/TensorEngine/Proofs/RatesGeneral/Defs.lean`; the proofs are assembled in
`Proofs/RatesGeneral.lean` from `Proofs/RatesGeneral/`.

The constants are astronomically loose: at feasible (lam, Θ), A ~ 1e14 for one instruction, ~1e115 for the
3-instruction witness, ~10^(6.4e7) for one SGD step of the MLP (the T = 1 witness with y = η = 1, Θ = 3). The content
is the n^-1/2 exponent and the 1/δ dependence; no rule and no engine width reads these constants. The evaluator
(`_mirror`) is a float mirror of Defs.lean (mpmath, not an enclosure) for the magnitudes quoted here.
"""
from __future__ import annotations

from math import factorial

from mpmath import mp, mpf, sqrt as msqrt

from .core import Claim, claim_exports

AREA = "RatesGeneral"
LEAN_IMPORTS: tuple[str, ...] = ("TensorEngine.Proofs.Programs.General.X.MlpTDefs",
                                 "TensorEngine.Proofs.RatesGeneral.Defs")
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory")


def _mirror(_constants, *, sigma, cphi, cpsi, lam, theta, cm, K, test=(1, 1)):
    """Float mirror of Defs.lean: `rPar`, `rTest` (test = (Lf, pf)), `rMom` at stage K, as (A, B) mpf pairs.
    ``sigma``, ``cphi``, ``cpsi`` are functions of the instruction index; regularity constants are (L, p, g)."""
    mp.dps = 30
    lam, theta = mpf(lam), mpf(theta)

    def gm(m, q):
        return 4 * mpf(m + 1) ** (q + 1) * factorial(q)

    def q_add(x, y):
        return (x[0] + y[0], max(x[1], y[1]), max(x[2], y[2]))

    def q_mul(x, y):
        return (2 * x[0] * y[0], max(x[2] + y[1], y[2] + x[1]), x[2] + y[2])

    def q_max(x, y):
        return (max(x[0], y[0]), max(x[1], y[1]), max(x[2], y[2]))

    def q_sum(m, x):
        return (m * x[0], x[1], x[2])

    def q_comp(c, x):     # qComp for a test function (c = (L, p)), qCompQ for c = (L, p, g)
        if len(c) == 2:
            return (c[0] * (1 + 2 * x[0]) ** (c[1] + 1), x[2] * c[1] + x[1], x[2] * (c[1] + 1))
        return (c[0] * (1 + 2 * x[0]) ** max(c[1] + 1, c[2]), x[2] * c[1] + x[1], x[2] * c[2])

    def r_add(x, y):
        return (4 * (x[0] + y[0]), x[1] + y[1])

    def r_union(x, y):
        return (x[0] + y[0], x[1] + y[1])

    def r_max(x, y):
        return (max(x[0], y[0]), max(x[1], y[1]))

    def r_mul(x, y, cb, db):
        return (4 * (x[0] * (1 + db) ** 2 + y[0] * cb ** 2), x[1] + 2 * y[1] + y[0])

    def r_inv(x):
        return (4 * x[0] / lam ** 4, 4 * x[0] / lam ** 2 + 2 * x[1])

    def r_lln(m, c, r):
        return (4 * c[0] ** 2 * (2 ** c[1] * gm(m, c[1]) + 1) ** 2 * r[0] + 4 * c[0] ** 2 * gm(m, 2 * c[2]),
                r[0] + 2 * r[1] + mpf(4) ** c[1] * gm(m, 2 * c[1]))

    def r_diag(m, c, r):
        return (4 * c[0] ** 2 * (mpf(4) ** c[1] * gm(m, 2 * c[1]) + 1) * r[0] + 4 * c[0] ** 4 * gm(m, 4 * c[2]) / lam ** 2,
                r[0] + 2 * r[1] + mpf(16) ** c[1] * gm(m, 4 * c[1]))

    def r_chol(g, j):
        c = (mpf(0), mpf(0))
        for jj in range(j):
            num = r_add(g, (mpf(jj) ** 3 * r_mul(c, c, theta, theta)[0], jj * r_mul(c, c, theta, theta)[1]))
            dg = (num[0] / lam ** 2, num[1])
            c = r_max(c, r_max(dg, r_mul(num, r_inv(dg), theta ** 2, 1 / lam)))
        return c

    par = (theta + 1, 0, 0)
    st = [(mpf(0), 0, 0)]

    def inp(k, x):
        c = cphi(0)
        for a in range(1, k + 1):
            c = q_max(c, cphi(a))
        s = max(abs(sigma(a)) for a in range(k + 1))
        y = q_comp(c, x)
        return (s * y[0], y[1], y[2])

    def row_a(k, x):
        return q_add((mpf(1), 0, 1), q_sum(min(k, cm), q_mul(par, x)))

    for k in range(K):
        x, m = st[-1], min(k, cm)
        gam = q_mul(par, q_add(q_mul(par, row_a(k, x)), q_sum(m, q_mul(par, x))))
        new_g = q_add(q_add(q_sum(m, q_mul(par, gam)), q_mul(par, row_a(k, x))), q_sum(m, q_mul(par, x)))
        new_d = q_mul(par, q_add(inp(k, x), q_sum(m, q_mul(par, x))))
        st.append(q_max(x, q_max(new_g, new_d)))
    rpar = (mpf(0), mpf(0))
    for k in range(K):
        x, m = st[k], min(k, cm)
        i, a = inp(k, x), row_a(k, x)
        zd = q_max(q_mul(a, i), q_mul(a, x))
        chol = r_chol(r_lln(k + 1, q_mul(i, i), rpar), min(k + 1, cm))
        diag = r_diag(k + 1, q_add(i, q_sum(m, q_mul(par, x))),
                      r_union(rpar, (min(k, cm) * chol[0], min(k, cm) * chol[1])))
        z = r_lln(k + 1, zd, rpar)
        c = r_add(z, (mpf(m) ** 3 * r_mul(chol, z, theta, zd[0] * gm(k, zd[2]))[0],
                      m * r_mul(chol, z, theta, zd[0] * gm(k, zd[2]))[1]))
        row = r_union(r_max(chol, diag), r_union(r_lln(k + 1, q_mul(x, (mpf(1), 0, 1)), rpar), c))
        new = r_union((min(k + 1, cm) * row[0], min(k + 1, cm) * row[1]),
                      r_union(r_inv(chol), r_lln(k + 1, q_comp(cpsi(k), x), rpar)))
        rpar = r_union(rpar, new)
    rtest = r_lln(K, q_comp(test, st[K]), rpar)
    rmom = r_max(rpar, r_lln(K, q_comp(cpsi(K), st[K]), rpar))
    return {"rPar": rpar, "rTest": rtest, "rMom": rmom}


_HYP = ("Hypotheses (program data, every one explicit): (i) every input nonlinearity φ_a and moment nonlinearity ψ_a "
        "(a <= K) is regular in (moments, row) with explicit constants, the moments as a parameter "
        "(`RatesGen.PhiReg`: for every moment vector m₀ with ‖m₀‖ <= Θ and every m within 1 of m₀, "
        "|f_a(m; u)| <= L (1 + ‖u‖)^g and |f_a(m; u) − f_a(m'; u')| <= L (1 + ‖u‖ + ‖u'‖)^p (‖m − m'‖ + ‖u − u'‖); "
        "products of G-vars, and of G-vars with derivatives such as act'(h) g, are allowed: the degrees grow); "
        "(ii) QUANTITATIVE NONDEGENERACY (`RatesGen.PivotOK`): every use u < K whose matrix is used again before K has limit pivot "
        "(`cholRec` u u of the stage-u limit Gram matrix within u's class) >= lam > 0, and every other use has limit "
        "pivot 0 or >= lam. (ii) implies `NonDegenerateG` (hence `RankStableG`) and adds the quantitative bound lam; "
        "zero pivots at last uses are allowed (the pivot is a row root-mean-square, so the ℓ² triangle inequality "
        "gives an n^-1/2 rate there too). Programs with a zero pivot at a reused use are covered, without a rate, "
        "only by `netsor_moment_master_theorem` (under `RankStableG`) and `netsor_moment_master_stable` (degree-1 "
        "tests, `MsStab`); (iii) every entry of the limit parameters θ*_K (`GenX.thetaStarG … K K`: Cholesky "
        "entries, inverse pivots, Ż coefficients, limit moments) is bounded by Θ in absolute value "
        "(`netsor_limit_param_bound` gives a proved, much cruder Θ = `RatesGen.thBd`). (ii) and (iii) are "
        "properties of the deterministic limit, not checked by any code. The constants also read the largest "
        "class size (`RatesGen.cMax`: uses of one matrix in one orientation). Gaussian weights, square n x n "
        "matrices, every width n >= 1. ")

_FORM = ("Form of every bound: P(|X − x*| >= t) <= A/(n t²) + B/n for every n >= 1 and t > 0 (`RatesGen.CvR`): "
         "Chebyshev on the row averages plus union bounds; B/n is the failure probability of the events on which "
         "the empirical pivots stay >= lam/2 and the empirical parameters within distance 1 of the limit. So "
         "P(|X − x*| >= ε) <= δ as soon as n >= (A/ε² + B)/δ (the dependence on δ is 1/δ, not log 1/δ; "
         "`rate_to_width` for a multiplicative window). A plain mean-square bound E|X − x*|² <= C/n is NOT claimed: "
         "the empirical parameters contain the inverse empirical pivots, which have no moment bound at finite n, so "
         "the parameter-perturbation step holds only on that event. ")

_PIVOTS = """(∀ u < K, RatesGen.PivotOK lam (Programs.cholRec (Programs.cls mat tr)
      (Programs.GenX.gramG mat tr σ φ u (Programs.GenX.thetaStarG mat tr σ φ ψ K u)) u u) (Programs.usedLater mat K u))"""

NETSOR_MASTER_RATE = Claim(
    name="netsor_master_rate",
    used_by=("no engine width reads it (min_width reads only `mlp_init_rate` and `mse_window`): the n^-1/2 exponent and the 1/δ "
             "dependence of the Tensor Programs master theorem for general NETSOR⊤+ programs (the class of the "
             "executed training programs), with a constant computable from the program data; the bound is "
             "nontrivial only for n ≳ 1e14/(t² δ) (one instruction) to 1e115/(t² δ) (the 3-instruction witness)"),
    statement=("Non-asymptotic master theorem for NETSOR⊤+ (the program of `netsor_moment_master_theorem`: "
               "`GenX.gvarsT` with the input map `GenX.xM σ φ ψ`, M square n x n matrices with iid N(0, 1) entries, "
               "any number of forward and transposed uses of each matrix, scalar moments m_b = (1/n) Σ_i ψ_b(m_(<b); "
               "g_i^(<b)) entering later inputs as coefficients). " + _HYP + _FORM + "Conclusions, with the "
               "constants of `formal/TensorEngine/Proofs/RatesGeneral/Defs.lean` (cm = `cMax (cls mat tr) K`): "
               "(1) for every pseudo-Lipschitz test function f (constant Lf, degree pf, |f 0| <= Lf) the EXECUTED "
               "average (1/n) Σ_i f(g^0_i, ..., g^(K-1)_i) is within t of E f(Z), Z = `GenX.zG K θ*_K ξ` "
               "(ξ ~ N(0, I_K), the limit row map of `netsor_moment_master_theorem`), with constants `rTest K Lf pf`; "
               "(2) every moment m_b, b <= K, is within t of exactly the limit of `netsor_moment_master_theorem` (2), "
               "E ψ_b(m*_(<b); Z^(b)), with constants `rMom`. The constants: `qSt k` bounds the growth and the "
               "Lipschitz modulus in (θ, e) of every coordinate of the stage-k row map for θ within 1 of θ*_k "
               "(`QPL`, a quantitative `LocPL`); `rPar (k+1)` (the empirical parameters θ̂, `RatesGen.thetaHat_cvr`) "
               "follows from `rPar k` through the row averages at stage k (`rLLN`, one per integrand: the exact "
               "iid-row variance at θ* plus ‖θ̂ − θ*‖ times an average Lipschitz modulus), the empirical Cholesky "
               "factor (`rChol` to the class rank: pivots >= lam in every quotient and square root; `rDiag` for a "
               "last-use pivot), the Ż coefficients and inverse pivots, and a union bound over the entries row k "
               "adds. Proof plan: exact resampling (`netsor_general_resample_law`) and the row map with empirical "
               "parameters (`GenX.rowInv_all`) as in `netsor_moment_master_theorem`, with every in-probability step "
               "(`lln_param`, `cholRec_cvp`, `CvP.mul`, inverse) replaced by its tail-constant version."),
    terms=(),
    lean_identity="""
∀ {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)
  (K : ℕ) (cφ cψ : ℕ → RatesGen.QC) (lam Θ : ℝ),
  RatesGen.PhiReg φ cφ Θ K → RatesGen.PhiReg ψ cψ Θ K → 0 < lam →
  """ + _PIVOTS + """ →
  (∀ s t q, |Programs.GenX.thetaStarG mat tr σ φ ψ K K s t q| ≤ Θ) →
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
    evaluator=_mirror,
)

NETSOR_LIMIT_PARAM_BOUND = Claim(
    name="netsor_limit_param_bound",
    used_by="hypothesis (iii) of `netsor_master_rate` from (i) and (ii): a proved Θ (`netsor_mlp_t_steps_rate`)",
    statement=("Under (ii) of `netsor_master_rate`, and (i) at every moment bound Θ' >= 0 with constants cφ Θ', "
               "cψ Θ', every entry of the limit parameters θ*_K is bounded by `RatesGen.thBd` (stage by stage, at "
               "the bound Θ_k of the earlier stages: |L*_kt| <= √Γ*_kk <= √I_gram, |λ*_k| <= 1/lam, "
               "|c*_tk| <= I_Ż (1 + cm √I_gram), |m*_k| <= I_mom, h* = 0, the I the `iBd` bounds on the Gaussian "
               "integrals of the stage-k integrands, cm = `cMax`). Much cruder than the limit itself (1e205 for the "
               "3-instruction witness, whose θ* entries are 0 or 1)."),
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
    statement=("The executed network of `netsor_mlp_t_steps_executed` (x ↦ ⟨v, act(W act(U x)/√n)⟩_n trained for T "
               "steps of the update rule with dact and dl, learning rate η n on U, W, v, on x0 = (1, 0), from the "
               "program's arrays, `GenX.tState`); it is μP SGD on a loss ℓ when dact = act' and dl = ℓ' "
               "(`GenX.netGradV_hasDerivAt`, `netGradW_hasDerivAt`, `netGradU_hasDerivAt`). Hypotheses: act, dact "
               "and dl κ-Lipschitz, |act 0|, |dl 0| <= κ and |dact| <= κ (bounded, as in "
               "`netsor_mlp_t_steps_free`: tanh, gelu, silu; with an unbounded dact the growth degree doubles at every "
               "step); the program's limit pivots satisfy (ii) of `netsor_master_rate`. (1) The inputs and moments are "
               "regular (`RatesGen.PhiReg`) with the explicit constants `RatesGen.tPhiC`, `tPsiC` at every moment "
               "bound Θ (recursions over the steps mirroring `GenX.h1F`, `h2F`, `vF`, `d2F`). (2) For every t <= T "
               "and n >= 1, ε > 0: P(|f_t − f*_t| >= ε) <= R.A/(n ε²) + R.B/n, f_t the executed output after t "
               "steps, f*_t the limit of `netsor_mlp_t_steps_executed_free`, R = `rMom` of the program at "
               "Θ = `thBd`. Proof: f_t is the program moment at every width (`GenX.tState_out`); (1) gives "
               "`netsor_master_rate`'s (i), `netsor_limit_param_bound` its (iii). CONDITIONAL until "
               "`netsor_mlp_t_steps_rate_witness` is proved: (ii) is shown satisfiable only there (T = 1, linear "
               "act). (ii) can fail in real training: a vanishing limit loss derivative at a reused backward use, "
               "η = 0, or linearly dependent limit features act(h1_t); there only `netsor_mlp_t_steps_executed_free` "
               "(no rate) applies. The constant is 10^(6.4e7) at T = 1 with Θ = 3 (the witness at y = η = 1, where "
               "every |θ*| <= 3) and 10^(5.9e56) with Θ = `thBd`."),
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
  ∀ n : ℕ, 1 ≤ n → RatesGen.widthMin r xs F δ ≤ n →
    μ n {ω | X n ω < xs / F ^ 2 ∨ F ^ 2 * xs < X n ω} ≤ ENNReal.ofReal δ
""",
)

MSE_WINDOW = Claim(
    name="mse_window",
    used_by=("min_width (`_Chain.width`, `_Chain.bound`: from the mean-square bound E (X − x*)² <= M/n of "
             "`mlp_init_rate` to the window probability, X the executed mean square, a continuous function of the "
             "Gaussian weights, so measurable): (1) P(X ∉ [x*/F², F² x*]) <= M / (n (x*(1 − F⁻²))²) (Chebyshev); "
             "(2) a nonnegative combination Σ_a w_a X_a of mean-square-controlled statistics has root-mean-square "
             "error <= Σ_a w_a √(M_a/n) (Minkowski; no independence across a)"),
    statement=("(1) `RatesGen.mse_to_width`: for X measurable on a probability space or any measure space, x* > 0, "
               "F > 1, ∫ (X − x*)² <= M/n implies μ{X < x*/F² or X > F² x*} <= M / (n (x*(1 − F⁻²))²). "
               "(2) `RatesGen.mse_minkowski`: for a finite family X_a with ∫ (X_a − x_a)² <= M_a/n and weights "
               "w_a >= 0, ∫ (Σ w_a X_a − Σ w_a x_a)² <= (Σ w_a √(M_a/n))². Lower integrals (ENNReal), so no "
               "integrability side condition."),
    terms=(),
    lean_identity="""
(∀ {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) (X : Ω → ℝ), AEMeasurable X μ →
  ∀ (xs F M : ℝ) (n : ℕ), 0 < xs → 1 < F →
    ∫⁻ ω, ENNReal.ofReal ((X ω - xs) ^ 2) ∂μ ≤ ENNReal.ofReal (M / n) →
    μ {ω | X ω < xs / F ^ 2 ∨ F ^ 2 * xs < X ω} ≤ ENNReal.ofReal (M / (n * (xs * (1 - 1 / F ^ 2)) ^ 2))) ∧
(∀ {Ω ι : Type*} [MeasurableSpace Ω] (μ : Measure Ω) (s : Finset ι) (X : ι → Ω → ℝ),
  (∀ a ∈ s, AEMeasurable (X a) μ) → ∀ (x M w : ι → ℝ) (n : ℕ), (∀ a ∈ s, 0 ≤ w a) →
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
    "RatesGen.phiReg_tPhi", "RatesGen.phiReg_tPsi", "RatesGen.netsor_mlp_t_steps_rate_witness_pivotOK")

__all__ = claim_exports(globals())
