"""Tensor Programs limits with non-smooth / piecewise nonlinearities (relu and the activation registry):
no-atom conditions and smoothing, at init and in training, round 3.

Lean: statements generated into `formal/TensorEngine/Generated/NonSmooth.lean`; proofs in
`formal/TensorEngine/Proofs/NonSmooth.lean` (lemmas under `formal/TensorEngine/Proofs/`).
"""
from __future__ import annotations

from .core import Claim, claim_exports  # noqa: F401

AREA = "NonSmooth"
LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.MeasureTheory.Measure.MeasureSpaceDef",
                                 "TensorEngine.Proofs.Programs.Degenerate.FrozenLimit",
                                 "TensorEngine.Proofs.Programs.NonSmooth.RankPWExampleDefs",
                                 "TensorEngine.Proofs.Programs.NonSmooth.TrainDefs",
                                 "TensorEngine.Proofs.Programs.NonSmooth.ClassADefs")
LEAN_OPENS = ("MeasureTheory",)
EXTRA_THEOREMS: tuple[str, ...] = ()

NS = "Programs.GenX.NonSmooth"

NONSMOOTH_NO_ATOM = Claim(
    name="nonsmooth_no_atom",
    used_by=("discharging the no-atom hypothesis (`Programs.GenX.NonSmooth.KinksOK`) of "
             "`netsor_piecewise_master_theorem` on concrete programs (`netsor_relu_mlp_init`, "
             "`netsor_relu_mlp_t_steps`)"),
    statement=("No atoms from the structure of the limit, by Fubini over one Gaussian coordinate. (1) If every "
               "section of a measurable set S ⊆ R^k along a coordinate j lies in the zero set of a nonconstant affine "
               "function of that coordinate (∀ ξ ∃ a ≠ 0, b: ∀ x, ξ with ξ_j := x in S → a x + b = 0; empty "
               "sections allowed, so piecewise statements are covered), then P(ξ ∈ S) = 0 under ξ ~ N(0, I_k) "
               "(`NonSmooth.stdPi_null_of_affine`). (2) A measurable κ that is affine with nonzero slope along "
               "coordinate j (slope and intercept may depend on the other coordinates) has an absolutely continuous "
               "law: P(κ(ξ) ∈ N) = 0 for every Lebesgue-null measurable N (`stdPi_preimage_null_of_affine`); in "
               "particular c ξ_j + g(ξ) with c ≠ 0 and g not depending on ξ_j has no atom. (3) In the limit row map "
               "of a NETSOR⊤+ program (`Programs.GenX.zG`, any parameters θ, nonlinearities measurable in the row for "
               "each moment vector), the G-var coordinate j is affine in ξ_j with slope its pivot pg θ 0 j j "
               "(`Programs.GenX.zG_update_self`), so when the pivot is nonzero Z_j has no atom: P(Z_j ∈ N) = 0 for "
               "every null N (`NonSmooth.zG_noAtom`). Hence a preactivation h = W x (a G-var) plus any terms that "
               "are functions of earlier coordinates has no atom at the kink of relu' when its pivot (the limit "
               "norm of the part of x not explained by the earlier inputs of W) is nonzero."),
    terms=(),
    lean_identity="""
(∀ {k : ℕ} (j : Fin k) {S : Set (Fin k → ℝ)}, MeasurableSet S →
    (∀ ξ : Fin k → ℝ, ∃ a b : ℝ, a ≠ 0 ∧ ∀ x, Function.update ξ j x ∈ S → a * x + b = 0) →
    Programs.stdPi k S = 0) ∧
  (∀ {k : ℕ} (j : Fin k) {κ : (Fin k → ℝ) → ℝ}, Measurable κ →
    (∀ ξ, ∃ a b : ℝ, a ≠ 0 ∧ ∀ x, κ (Function.update ξ j x) = a * x + b) →
    ∀ {N : Set ℝ}, MeasurableSet N → volume N = 0 → Programs.stdPi k (κ ⁻¹' N) = 0) ∧
  (∀ {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ),
    (∀ a (m : Fin a → ℝ), Measurable (φ a m)) → ∀ {u : ℕ} (θ : Programs.GenX.ParG u) (j : Fin u),
    Programs.GenX.pg θ 0 j j ≠ 0 → ∀ {N : Set ℝ}, MeasurableSet N → volume N = 0 →
      Programs.stdPi u ((fun ξ => Programs.GenX.zG mat tr σ φ u θ ξ j) ⁻¹' N) = 0)
""",
)

NETSOR_PIECEWISE_MASTER_THEOREM = Claim(
    name="netsor_piecewise_master_theorem",
    used_by=("Tensor Programs limits of relu networks in backprop and training: every average and moment of a "
             "NETSOR⊤+ program whose nonlinearities contain relu' (instances `netsor_relu_mlp_init`, "
             "`netsor_relu_mlp_t_steps`)"),
    statement=("Master theorem for NETSOR⊤+ programs with PIECEWISE pseudo-Lipschitz nonlinearities, in "
               "probability. Program: as in `netsor_moment_master_theorem` (M square n x n matrices with iid N(0, 1) "
               "entries, `Programs.matsLaw`; forward and transposed uses in any order, `Programs.GenX.gvarsT` with "
               "the executed `Ops.linear` / `Ops.linearT` at factor 1/√n; moments m_b = (1/n) Σ_i ψ_b(m_(<b); g_i)), "
               "but every nonlinearity φ_a(m; u) and moment function ψ_b(m; u) is a well-formed piecewise "
               "expression (`NonSmooth.PExpr`, `NonSmooth.pwFun`, `NonSmooth.PWF`): built from the variables (the "
               "moments m_(<a) and the row u = (g^0, ..., g^(a-1))), pseudo-Lipschitz functions of finitely many "
               "expressions, and unit steps 1[κ > 0] of an expression κ (relu' = 1[· > 0] with relu'(0) = 0 as "
               "in torch; products δ · relu'(h); relu' of a preactivation that itself contains steps, as in "
               "training: h1_(t+1) = h1_t − η δx1_t relu'(h1_t); every pseudo-Lipschitz function). Hypotheses: "
               "(a) rank stability `Programs.GenX.RankStableG … K` (as in `netsor_moment_master_theorem`: every "
               "use of a matrix used again whose limit pivot is ZERO has a zero empirical pivot with "
               "probability -> 1; implied by `NonDegenerateG`, which excludes zero limit pivots, and, under (b), by "
               "moment-free degenerate inputs, `netsor_piecewise_rank_stable`); (b) no atom at the kinks, "
               "`NonSmooth.KinksOK … K`: for every instruction a < K and every step 1[κ > 0] in φ_a, "
               "P(κ(m*; Z^0, ..., Z^(a-1)) = 0) = 0 under ξ ~ N(0, I_a), Z the stage-a limit "
               "row map and m* its limit moments (`NonSmooth.limPt`); likewise for ψ_b, b <= K. Then (1) for every "
               "well-formed piecewise test function f of the K G-vars whose own kinks have no atom under the limit "
               "law: P(|(1/n) Σ_i f(g_i) − E f(Z)| >= ε) -> 0, Z = `Programs.GenX.zG K θ* ξ` with the limit "
               "parameters θ* = `Programs.GenX.thetaStarG` (e.g. the fraction of active units (1/n) Σ_i relu'(h_i)); "
               "(2) the same for every pseudo-Lipschitz f; (3) every moment m_b, b <= K, converges in probability to "
               "E ψ_b(m*_(<b); Z^(b)). Proof (`NonSmooth.netsorPW_master_pw`, `netsorPW_moments`): the proof of "
               "`netsor_moment_master_theorem` (exact resampling, which needs only measurability; the row-map "
               "identity; induction on the parameters with a law of large numbers with a random parameter) with "
               "pseudo-Lipschitz-near-θ* replaced by LOCAL REGULARITY (`NonSmooth.LocReg`): |F(θ, e) − F(θ*, e)| <= "
               "D_j(e) for ‖θ − θ*‖ <= 1/(j+1), with measurable envelopes D_j -> 0 a.e. sharing ONE polynomial bound "
               "C (1 + ‖e‖)^p, uniformly in j; steps "
               "preserve it because |1[F > 0] − 1[F* > 0]| <= 1[|F*| <= D_j] -> 0 off the null set {F* = 0}; the LLN "
               "with a random parameter holds for LocReg functions by dominated convergence of E D_j "
               "(`NonSmooth.lln_param_reg`); zero pivots as in the degenerate proof (`cholRec_cvp_deg`, "
               "`inv_pivot_cvp_deg`). No smoothing of relu' and no operator-norm bound are needed. Gaussian weights, square "
               "matrices, fixed number of instructions, no rate. No exponent reading."),
    terms=(),
    lean_identity=f"""
∀ {{M : ℕ}} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (eφ eψ : (a : ℕ) → {NS}.PExpr (a + a)),
  {NS}.PWF eφ → {NS}.PWF eψ → ∀ (K : ℕ),
  Programs.GenX.RankStableG mat tr σ ({NS}.pwFun eφ) ({NS}.pwFun eψ) K →
  {NS}.KinksOK mat tr σ eφ eψ K →
  (∀ (f : {NS}.PExpr K), f.WF →
    f.NoKinkAtom (Programs.stdPi K) (Programs.GenX.zG mat tr σ ({NS}.pwFun eφ) K
      (Programs.GenX.thetaStarG mat tr σ ({NS}.pwFun eφ) ({NS}.pwFun eψ) K K)) →
    ∀ (ε : ℝ), 0 < ε → Filter.Tendsto (fun n => Programs.matsLaw M n
        {{Ws | ε ≤ |(∑ i, f.eval (Programs.GenX.gvarsT mat tr
              (Programs.GenX.xM σ ({NS}.pwFun eφ) ({NS}.pwFun eψ)) n K Ws i)) / n
          - ∫ ξ, f.eval (Programs.GenX.zG mat tr σ ({NS}.pwFun eφ) K
              (Programs.GenX.thetaStarG mat tr σ ({NS}.pwFun eφ) ({NS}.pwFun eψ) K K) ξ) ∂(Programs.stdPi K)|}})
      Filter.atTop (nhds 0)) ∧
  (∀ (f : (Fin K → ℝ) → ℝ) (L : ℝ) (p : ℕ), Limits.PseudoLipschitz f L p → ∀ (ε : ℝ), 0 < ε →
    Filter.Tendsto (fun n => Programs.matsLaw M n
        {{Ws | ε ≤ |(∑ i, f (Programs.GenX.gvarsT mat tr
              (Programs.GenX.xM σ ({NS}.pwFun eφ) ({NS}.pwFun eψ)) n K Ws i)) / n
          - ∫ ξ, f (Programs.GenX.zG mat tr σ ({NS}.pwFun eφ) K
              (Programs.GenX.thetaStarG mat tr σ ({NS}.pwFun eφ) ({NS}.pwFun eψ) K K) ξ) ∂(Programs.stdPi K)|}})
      Filter.atTop (nhds 0)) ∧
  (∀ b ≤ K, ∀ (ε : ℝ), 0 < ε →
    Filter.Tendsto (fun n => Programs.matsLaw M n
        {{Ws | ε ≤ |Programs.GenX.momF ({NS}.pwFun eψ) (Programs.GenX.gvarsT mat tr
              (Programs.GenX.xM σ ({NS}.pwFun eφ) ({NS}.pwFun eψ)) n K Ws) b
          - ∫ ξ, {NS}.pwFun eψ b (fun c : Fin b => Programs.GenX.pg
                (Programs.GenX.thetaStarG mat tr σ ({NS}.pwFun eφ) ({NS}.pwFun eψ) K b) 4 c c)
              (Programs.GenX.zG mat tr σ ({NS}.pwFun eφ) b
                (Programs.GenX.thetaStarG mat tr σ ({NS}.pwFun eφ) ({NS}.pwFun eψ) K b) ξ) ∂(Programs.stdPi b)|}})
      Filter.atTop (nhds 0))
""",
)

_AE = f"{NS}.aeMat (fun _ => false) (fun _ => 1) ({NS}.pwFun {NS}.aePhiE) ({NS}.pwFun {NS}.mlpPsiE)"

NETSOR_PIECEWISE_RANK_STABLE = Claim(
    name="netsor_piecewise_rank_stable",
    used_by=("removes the pivot hypothesis of `netsor_piecewise_master_theorem` for programs whose degenerate uses do "
             "not read the moments (every moment-free program, every frozen program); with the frozen route "
             "(`netsor_piecewise_master_frozen`) the relu limits need no nondegeneracy (`batch_relu_mlp_t_steps`)"),
    statement=("Rank stability WITHOUT nondegeneracy for NETSOR⊤+ programs with piecewise nonlinearities "
               "(`NonSmooth.PWF`, as in `netsor_piecewise_master_theorem`). Hypotheses: no atom at the kinks "
               "(`NonSmooth.KinksOK`) and the zero-pivot uses, with the earlier uses of their classes, do not read the "
               "moments (`Programs.GenX.DegMomentFree`). Then `Programs.GenX.RankStableG`: every zero limit pivot has a "
               "zero empirical pivot with probability -> 1. A zero limit pivot gives a linear relation only almost "
               "everywhere (`NonSmooth.limit_span_pw`); it holds at finite width because each executed row is the limit "
               "row map at a Gaussian row built column by column, each coordinate affine in its fresh column with "
               "nonzero slope on an event of probability -> 1, so the rows avoid Gaussian-null sets "
               "(`NonSmooth.colRow_null`; induction over uses, `NonSmooth.exactInProb_pw`). Inputs that read a moment "
               "use the empirical moment at finite width, where the limit relation need not hold: those programs go "
               "through `netsor_piecewise_master_frozen`. Witness (second conjunct, `NonSmooth.rankStableG_pw_ae`): "
               "g0 = A 1, g1 = W 1[g0 > 0], g2 = W 1[g0 ≥ 0], g3 = W 1. The inputs of g1 and g2 are equal off "
               "{g0 = 0} and differ on it, so the limit pivot of g2 is zero (Z0 = ξ0 has no atom) and "
               "`NonDegenerateG` fails; the step inputs are not pseudo-Lipschitz, so `rankStableG_of_momentFree` "
               "(JointPL) does not apply; it meets every hypothesis above."),
    terms=(),
    lean_identity=f"""
(∀ {{M : ℕ}} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (eφ eψ : (a : ℕ) → {NS}.PExpr (a + a)),
  {NS}.PWF eφ → {NS}.PWF eψ → ∀ (K : ℕ),
  {NS}.KinksOK mat tr σ eφ eψ K →
  Programs.GenX.DegMomentFree mat tr σ ({NS}.pwFun eφ) ({NS}.pwFun eψ) K →
  Programs.GenX.RankStableG mat tr σ ({NS}.pwFun eφ) ({NS}.pwFun eψ) K) ∧
((∀ u : Fin 2 → ℝ, {NS}.pwFun {NS}.aePhiE 2 0 u = {NS}.pwFun {NS}.aePhiE 1 0 (fun c => u (Fin.castLE one_le_two c))
    ↔ u 0 ≠ 0) ∧
  {NS}.PWF {NS}.aePhiE ∧ {NS}.PWF {NS}.mlpPsiE ∧
  {NS}.KinksOK {NS}.aeMat (fun _ => false) (fun _ => 1) {NS}.aePhiE {NS}.mlpPsiE 4 ∧
  Programs.GenX.DegMomentFree {_AE} 4 ∧
  Programs.cholRec (Programs.cls {NS}.aeMat (fun _ => false))
    (Programs.GenX.gramG {NS}.aeMat (fun _ => false) (fun _ => 1) ({NS}.pwFun {NS}.aePhiE) 2
      (Programs.GenX.thetaStarG {_AE} 4 2)) 2 2 = 0 ∧
  ¬ Programs.GenX.NonDegenerateG {_AE} 4 ∧
  Programs.GenX.RankStableG {_AE} 4)
""",
)


def _frz(n: str, k: str) -> str:
    return (f"Programs.GenX.gvarsT mat tr (Programs.GenX.xM σ (Programs.GenX.phiFrozen mat tr σ ({NS}.pwFun eφ) "
            f"({NS}.pwFun eψ) K) ({NS}.pwFun eψ)) {n} {k} Ws")


_MSTAR = f"Programs.GenX.momStar mat tr σ ({NS}.pwFun eφ) ({NS}.pwFun eψ) K"

NETSOR_PIECEWISE_MASTER_FROZEN = Claim(
    name="netsor_piecewise_master_frozen",
    used_by=("the limits of piecewise programs whose inputs READ the moments (relu SGD: ℓ'(f_t), inner products of the "
             "updates) with no pivot hypothesis: `batch_relu_mlp_t_steps`"),
    statement=("Master theorem for NETSOR⊤+ programs with piecewise nonlinearities whose inputs read the moments, "
               "with NO pivot hypothesis. The frozen program (moments in the inputs replaced by their limits, "
               "`Programs.GenX.phiFrozen`) is piecewise (`NonSmooth.eFrozen`), moment-free, with the same limit and "
               "kinks, so rank stable by `netsor_piecewise_rank_stable`. Hypotheses: no atom at the kinks (`KinksOK`); "
               "along the frozen arrays every input is mean-square stable at the limit moments and every moment has "
               "stable averages (`Programs.GenX.StabAlong`, `AvgStabAlong`). Then every DEGREE-1 pseudo-Lipschitz "
               "average of the executed G-vars and every moment converge in probability (`GenX.frozen_close`). Degree "
               "p > 1 is not claimed."),
    terms=(),
    lean_identity=f"""
∀ {{M : ℕ}} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (eφ eψ : (a : ℕ) → {NS}.PExpr (a + a)) (K : ℕ),
  {NS}.PWF eφ → {NS}.PWF eψ → {NS}.KinksOK mat tr σ eφ eψ K →
  (∀ k < K, Programs.GenX.StabAlong (fun n Ws => {_frz('n', 'k')}) ({NS}.pwFun eφ k)
    (fun c : Fin k => {_MSTAR} c)) →
  (∀ b ≤ K, Programs.GenX.AvgStabAlong (fun n Ws => {_frz('n', 'b')}) ({NS}.pwFun eψ b)
    (fun c : Fin b => {_MSTAR} c)) →
  (∀ (f : (Fin K → ℝ) → ℝ) (L : ℝ), Limits.PseudoLipschitz f L 1 → ∀ (ε : ℝ), 0 < ε →
    Filter.Tendsto (fun n => Programs.matsLaw M n
        {{Ws | ε ≤ |(∑ i, f (Programs.GenX.gvarsT mat tr
              (Programs.GenX.xM σ ({NS}.pwFun eφ) ({NS}.pwFun eψ)) n K Ws i)) / n
          - ∫ ξ, f (Programs.GenX.zG mat tr σ ({NS}.pwFun eφ) K
              (Programs.GenX.thetaStarG mat tr σ ({NS}.pwFun eφ) ({NS}.pwFun eψ) K K) ξ) ∂(Programs.stdPi K)|}})
      Filter.atTop (nhds 0)) ∧
  (∀ b ≤ K, ∀ (ε : ℝ), 0 < ε →
    Filter.Tendsto (fun n => Programs.matsLaw M n
        {{Ws | ε ≤ |Programs.GenX.momF ({NS}.pwFun eψ) (Programs.GenX.gvarsT mat tr
              (Programs.GenX.xM σ ({NS}.pwFun eφ) ({NS}.pwFun eψ)) n K Ws) b - {_MSTAR} b|}})
      Filter.atTop (nhds 0))
""",
)

NETSOR_GIA_DIAGONAL_LIMIT = Claim(
    name="netsor_gia_diagonal_limit",
    used_by=("the explicit limit of `netsor_relu_mlp_init` (independent Gaussian G-vars at init, gradient "
             "independence)"),
    statement=("Gradient-independence programs have a diagonal limit. NETSOR⊤+ program without moments (ψ ≡ 0, "
               "`NonSmooth.psi0`), any nonlinearities φ, horizon K. Hypotheses: (i) every class (matrix, direction) is "
               "used at most once among the first K instructions; (ii) ℓ : ℕ -> ℝ with ℓ_c >= 0 and ℓ_c² = "
               "E (σ_c φ_c(0; ℓ_0 ξ_0, ..., ℓ_(c-1) ξ_(c-1)))², ξ ~ N(0, I_c), for c < K; (iii) every Ż coefficient "
               "vanishes: E[ξ_t σ_k φ_k(0; ℓ ξ)] = 0 for t < k < K, t the use of the opposite class (the other "
               "direction of the matrix of k). Then the limit row map is diagonal, Z_c = ℓ_c ξ_c for every stage "
               "k <= K (`NonSmooth.zG_star_diag`; independent centred Gaussians, Yang's GIA), and the limit pivots are "
               "the ℓ_c (`NonSmooth.pivot_star_diag`). Exact statement about the limit parameters (defined by "
               "integrals); no measurability or regularity of φ is needed."),
    terms=(),
    lean_identity=f"""
∀ {{M : ℕ}} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)
  {{K : ℕ}} (ℓ : ℕ → ℝ),
  (∀ a b, a < K → b < K → Programs.cls mat tr a = Programs.cls mat tr b → a = b) →
  (∀ c < K, 0 ≤ ℓ c ∧ ℓ c ^ 2 = ∫ ξ, (σ c * φ c 0 ({NS}.diagRow ℓ ξ)) ^ 2 ∂(Programs.stdPi c)) →
  (∀ k < K, ∀ t : Fin k, Programs.cls mat tr t = Programs.oppClass mat tr k →
    ∫ ξ : Fin k → ℝ, ξ t * (σ k * φ k 0 ({NS}.diagRow ℓ ξ)) ∂(Programs.stdPi k) = 0) →
  (∀ k ≤ K, ∀ ξ, Programs.GenX.zG mat tr σ φ k (Programs.GenX.thetaStarG mat tr σ φ {NS}.psi0 K k) ξ
      = {NS}.diagRow ℓ ξ) ∧
  (∀ c < K, Programs.cholRec (Programs.cls mat tr)
      (Programs.GenX.gramG mat tr σ φ c (Programs.GenX.thetaStarG mat tr σ φ {NS}.psi0 K c)) c c = ℓ c)
""",
)

NETSOR_RELU_MLP_INIT = Claim(
    name="netsor_relu_mlp_init",
    used_by=("validation (tests/test_claims_nonsmooth.py): the Tensor Programs limit of a deep relu MLP at "
             "initialisation, forward and backward, every layer, with the no-atom hypothesis discharged; the "
             "backward kernel behind reading every relu gradient as Θ(1) per coordinate"),
    statement=("Deep relu MLP at initialisation, forward and backward of the readout, as a NETSOR⊤ program with "
               "piecewise nonlinearities (`NonSmooth.mlpMat D`, `mlpTr D`, `mlpSig s0 σw`, `mlpPhiE D`, "
               "`mlpPsiE`; K = 2D + 2 instructions, `mlpK D`): readout v (instruction 0), h^0 = s0 · A 1 (a "
               "fixed-fan-in input of norm-scale s0, instruction 1), D hidden n x n layers h^l = σw W_l relu(h^(l-1)) "
               "/ √n (l = 1..D, relu = `Ops.relu`), then the backward pass of n·⟨v, relu(h^D)⟩_n: σw W_lᵀ δ^l / √n "
               "for l = D..1 with δ^D = v ⊙ relu'(h^D), δ^(l-1) = (σw W_lᵀ δ^l / √n) ⊙ relu'(h^(l-1)), relu' = "
               "1[· > 0] (= `Ops.reluVjp 1`). Hypotheses: s0 ≠ 0, σw ≠ 0. Then (1) `NonDegenerateG` holds; (2) the "
               "no-atom hypothesis `KinksOK` holds (DISCHARGED: every kink relu'(h^l) sits at a forward G-var whose "
               "limit is ℓ ξ with ℓ > 0); (3) the limit row map is diagonal, Z_c = ℓ_c ξ_c (independent centred "
               "Gaussians: every Ż coefficient vanishes, gradient independence holds here because v is fresh), "
               "ℓ = `NonSmooth.mlpEll D s0 σw`; (4) for every well-formed piecewise test function f of the K G-vars "
               "whose kinks have no atom under the diagonal Gaussian law, (1/n) Σ_i f(g_i) -> E f(ℓ ξ) in "
               "probability; (5) the forward kernel ℓ_(l+1)² = s0² (σw²/2)^l (h^l, l <= D: E relu(Z)² = E Z²/2) and "
               "the backward kernel ℓ_(D+2+j)² = (σw²/2)^(j+1) (σw W_(D-j)ᵀ δ^(D-j): each layer contributes σw² "
               "E relu'(Z)² = σw²/2); (6) the mean square of every G-var converges to ℓ_c² and the fraction of its "
               "positive coordinates (1/n) Σ_i relu'(g^c_i) to 1/2, in probability. That the backward instructions "
               "are the chain rule of the readout is by construction (not restated as a gradient identity); the "
               "Gaussian law of the fixed-fan-in first layer is encoded as a fresh matrix on a constant input."),
    terms=(),
    lean_identity=f"""
∀ (D : ℕ) {{s0 σw : ℝ}}, s0 ≠ 0 → σw ≠ 0 →
  Programs.GenX.NonDegenerateG ({NS}.mlpMat D) ({NS}.mlpTr D) ({NS}.mlpSig s0 σw) ({NS}.pwFun ({NS}.mlpPhiE D))
      ({NS}.pwFun {NS}.mlpPsiE) ({NS}.mlpK D) ∧
  {NS}.KinksOK ({NS}.mlpMat D) ({NS}.mlpTr D) ({NS}.mlpSig s0 σw) ({NS}.mlpPhiE D) {NS}.mlpPsiE ({NS}.mlpK D) ∧
  (∀ k ≤ {NS}.mlpK D, ∀ ξ, Programs.GenX.zG ({NS}.mlpMat D) ({NS}.mlpTr D) ({NS}.mlpSig s0 σw)
      ({NS}.pwFun ({NS}.mlpPhiE D)) k
      (Programs.GenX.thetaStarG ({NS}.mlpMat D) ({NS}.mlpTr D) ({NS}.mlpSig s0 σw) ({NS}.pwFun ({NS}.mlpPhiE D))
        ({NS}.pwFun {NS}.mlpPsiE) ({NS}.mlpK D) k) ξ = {NS}.diagRow ({NS}.mlpEll D s0 σw) ξ) ∧
  (∀ f : {NS}.PExpr ({NS}.mlpK D), f.WF →
    f.NoKinkAtom (Programs.stdPi ({NS}.mlpK D)) ({NS}.diagRow ({NS}.mlpEll D s0 σw)) → ∀ (ε : ℝ), 0 < ε →
    Filter.Tendsto (fun n => Programs.matsLaw (D + 2) n {{Ws | ε ≤ |(∑ i, f.eval (Programs.GenX.gvarsT
        ({NS}.mlpMat D) ({NS}.mlpTr D) (Programs.GenX.xM ({NS}.mlpSig s0 σw) ({NS}.pwFun ({NS}.mlpPhiE D))
          ({NS}.pwFun {NS}.mlpPsiE)) n ({NS}.mlpK D) Ws i)) / n
      - ∫ ξ, f.eval ({NS}.diagRow ({NS}.mlpEll D s0 σw) ξ) ∂(Programs.stdPi ({NS}.mlpK D))|}})
      Filter.atTop (nhds 0)) ∧
  (∀ l ≤ D, {NS}.mlpEll D s0 σw (l + 1) ^ 2 = s0 ^ 2 * (σw ^ 2 / 2) ^ l) ∧
  (∀ j, {NS}.mlpEll D s0 σw (D + 2 + j) ^ 2 = (σw ^ 2 / 2) ^ (j + 1)) ∧
  (∀ (c : Fin ({NS}.mlpK D)) (ε : ℝ), 0 < ε →
    Filter.Tendsto (fun n => Programs.matsLaw (D + 2) n {{Ws | ε ≤ |(∑ i, (Programs.GenX.gvarsT
        ({NS}.mlpMat D) ({NS}.mlpTr D) (Programs.GenX.xM ({NS}.mlpSig s0 σw) ({NS}.pwFun ({NS}.mlpPhiE D))
          ({NS}.pwFun {NS}.mlpPsiE)) n ({NS}.mlpK D) Ws i c) ^ 2) / n - {NS}.mlpEll D s0 σw c ^ 2|}})
      Filter.atTop (nhds 0)) ∧
  (∀ (c : Fin ({NS}.mlpK D)) (ε : ℝ), 0 < ε →
    Filter.Tendsto (fun n => Programs.matsLaw (D + 2) n {{Ws | ε ≤ |(∑ i, {NS}.heav (Programs.GenX.gvarsT
        ({NS}.mlpMat D) ({NS}.mlpTr D) (Programs.GenX.xM ({NS}.mlpSig s0 σw) ({NS}.pwFun ({NS}.mlpPhiE D))
          ({NS}.pwFun {NS}.mlpPsiE)) n ({NS}.mlpK D) Ws i c)) / n - 1 / 2|}})
      Filter.atTop (nhds 0))
""",
)

_GX = "Programs.GenX"


def _tth(u: str) -> str:
    return (f"({_GX}.thetaStarG ({_GX}.tMat T) ({_GX}.tTr T) (fun _ => 1) ({_GX}.tPhi Ops.relu {NS}.heav dl η T) "
            f"({_GX}.tPsi Ops.relu {NS}.heav dl η T) ({_GX}.tK T) {u})")

NETSOR_RELU_MLP_T_STEPS = Claim(
    name="netsor_relu_mlp_t_steps",
    used_by=("validation (tests/test_claims_nonsmooth.py): T μP SGD steps of a relu MLP with an n x n hidden "
             "matrix at the infinite-width limit, relu' in the backward pass and in every update, every hypothesis "
             "of the piecewise master theorem discharged (round 2's `netsor_mlp_t_steps` excluded relu)"),
    statement=("Round 2's T-step program (`netsor_mlp_t_steps`: x ↦ ⟨v, act(W act(U x)/√n)⟩_n trained on one input "
               "for T SGD steps with learning rate η n on U, W and v; `Programs.GenX.tMat`, `tTr`, `tPhi`, `tPsi`, "
               "`tK T` instructions) with act = relu (`Ops.relu`) and act' = relu' = 1[· > 0] "
               "(`NonSmooth.heav`, relu'(0) = 0 as torch's backward), written as piecewise expressions "
               "(`NonSmooth.tPhiE dl η T`, `tPsiE`; `pwFun` of them IS `tPhi Ops.relu heav dl η T`, `tPsi …`). "
               "Hypotheses: ℓ' (dl) Lipschitz and never 0 (the logistic loss; as round 2 assumes for tanh); η ≠ 0. "
               "Then (1) `NonDegenerateG` holds (`NonSmooth.relu_t_nonDegenerate`), and so does a nonzero pivot of the "
               "last forward use of W (`relu_t_last_pivot`). Round 2's proof (act injective, act' never 0, the "
               "residual continuous) does not apply to relu; here each pivot is the L² norm of the Gram-Schmidt "
               "residual (`NonSmooth.pivot_sq_eq_pw`, for piecewise nonlinearities), and the residual is nonzero on a "
               "set of positive Gaussian measure by Fubini (`stdPi_pos_of_sections`): for the forward use at step "
               "t ≥ 1 the input relu(h1_t) is relu of a nonconstant affine function of the coordinate of the "
               "transposed use at step t − 1 on {h1_(t-1) > 0}, which has positive measure (`pos_h1`); for the "
               "transposed use at step t the input ℓ'(f_t) v_t relu'(h2_t) jumps along the coordinate of the forward "
               "use (h2_t affine in it with slope the forward pivot) on {v_t ≠ 0}, which has positive measure "
               "(`pos_v`); the earlier directions of the class never read that coordinate. (2) The no-atom "
               "hypothesis `NonSmooth.KinksOK` holds (`NonSmooth.relu_t_kinksOK`): every kink is relu'(h1_s) or "
               "relu'(h2_r) at a limit pre-activation; h2_r = Z_(W fwd at step r) − η Σ_(r'<r) ⟨x1_r', x1_r⟩ δh2_r' "
               "is affine in the fresh Gaussian coordinate of the forward use with slope its pivot; h1_(s+1) = h1_s "
               "− η δx1_s relu'(h1_s) is affine in the coordinate of the transposed use at step s with slope −η L on "
               "{h1_s > 0} and equals h1_s on {h1_s < 0}; {h1_s = 0} is null by induction from h1_0 = ξ_0 "
               "(`NonSmooth.null_h1`, `null_h2`, Fubini `nonsmooth_no_atom`). (3) Every pseudo-Lipschitz average of "
               "the tK T G-vars converges in probability to its limit row-map value, and (4) every moment (the "
               "outputs f_t, the inner products of the weight updates) converges. (5) The EXECUTED network's output "
               "after t <= T SGD steps (`Programs.GenX.tState`, the executed `netStepU`/`netStepW`/`netStepV` with "
               "relu and relu', round 2's exact identification `tState_out`, which holds for any act and act') "
               "converges in probability to the limit moment f*_t. By `netsor_piecewise_master_theorem`. From "
               "iid N(0, 1) network weights instead of the program's arrays: `netsor_relu_mlp_t_steps_network_law`."),
    terms=(),
    lean_identity=f"""
∀ (dl : ℝ → ℝ) (η : ℝ) (T : ℕ), {_GX}.Lip dl → (∀ f, dl f ≠ 0) → η ≠ 0 →
  {_GX}.NonDegenerateG ({_GX}.tMat T) ({_GX}.tTr T) (fun _ => 1) ({_GX}.tPhi Ops.relu {NS}.heav dl η T)
    ({_GX}.tPsi Ops.relu {NS}.heav dl η T) ({_GX}.tK T) ∧
  Programs.cholRec (Programs.cls ({_GX}.tMat T) ({_GX}.tTr T)) ({_GX}.gramG ({_GX}.tMat T) ({_GX}.tTr T)
      (fun _ => 1) ({_GX}.tPhi Ops.relu {NS}.heav dl η T) ({_GX}.fIdx T T) {_tth('(' + _GX + '.fIdx T T)')})
      ({_GX}.fIdx T T) ({_GX}.fIdx T T) ≠ 0 ∧
  {NS}.pwFun ({NS}.tPhiE dl η T) = {_GX}.tPhi Ops.relu {NS}.heav dl η T ∧
  {NS}.pwFun ({NS}.tPsiE dl η T) = {_GX}.tPsi Ops.relu {NS}.heav dl η T ∧
  {NS}.KinksOK ({_GX}.tMat T) ({_GX}.tTr T) (fun _ => 1) ({NS}.tPhiE dl η T) ({NS}.tPsiE dl η T) ({_GX}.tK T) ∧
  (∀ (f : (Fin ({_GX}.tK T) → ℝ) → ℝ) (L : ℝ) (p : ℕ), Limits.PseudoLipschitz f L p → ∀ (ε : ℝ), 0 < ε →
    Filter.Tendsto (fun n => Programs.matsLaw ({_GX}.tK T + 1) n {{Ws | ε ≤ |(∑ i, f ({_GX}.gvarsT ({_GX}.tMat T)
        ({_GX}.tTr T) ({_GX}.xM (fun _ => 1) ({_GX}.tPhi Ops.relu {NS}.heav dl η T)
          ({_GX}.tPsi Ops.relu {NS}.heav dl η T)) n ({_GX}.tK T) Ws i)) / n
      - ∫ ξ, f ({_GX}.zG ({_GX}.tMat T) ({_GX}.tTr T) (fun _ => 1) ({_GX}.tPhi Ops.relu {NS}.heav dl η T)
          ({_GX}.tK T) {_tth('(' + _GX + '.tK T)')} ξ) ∂(Programs.stdPi ({_GX}.tK T))|}})
      Filter.atTop (nhds 0)) ∧
  (∀ b ≤ {_GX}.tK T, ∀ (ε : ℝ), 0 < ε →
    Filter.Tendsto (fun n => Programs.matsLaw ({_GX}.tK T + 1) n {{Ws | ε ≤ |{_GX}.momF
        ({_GX}.tPsi Ops.relu {NS}.heav dl η T) ({_GX}.gvarsT ({_GX}.tMat T) ({_GX}.tTr T)
          ({_GX}.xM (fun _ => 1) ({_GX}.tPhi Ops.relu {NS}.heav dl η T) ({_GX}.tPsi Ops.relu {NS}.heav dl η T)) n
          ({_GX}.tK T) Ws) b
      - ∫ ξ, {_GX}.tPsi Ops.relu {NS}.heav dl η T b
          (fun c : Fin b => {_GX}.pg {_tth('b')} 4 c c)
          ({_GX}.zG ({_GX}.tMat T) ({_GX}.tTr T) (fun _ => 1) ({_GX}.tPhi Ops.relu {NS}.heav dl η T) b
            {_tth('b')} ξ) ∂(Programs.stdPi b)|}}) Filter.atTop (nhds 0)) ∧
  (∀ t ≤ T, ∀ (ε : ℝ), 0 < ε →
    Filter.Tendsto (fun n => Programs.matsLaw ({_GX}.tK T + 1) n {{Ws | ε ≤ |{_GX}.netOut Ops.relu
        ({_GX}.tState Ops.relu {NS}.heav dl η T Ws t).2.1 ({_GX}.tState Ops.relu {NS}.heav dl η T Ws t).1
        ({_GX}.tState Ops.relu {NS}.heav dl η T Ws t).2.2 ![1, 0]
      - ∫ ξ, {_GX}.tPsi Ops.relu {NS}.heav dl η T ({_GX}.outIdx T t)
          (fun c : Fin ({_GX}.outIdx T t) => {_GX}.pg {_tth('(' + _GX + '.outIdx T t)')} 4 c c)
          ({_GX}.zG ({_GX}.tMat T) ({_GX}.tTr T) (fun _ => 1) ({_GX}.tPhi Ops.relu {NS}.heav dl η T) ({_GX}.outIdx T t)
            {_tth('(' + _GX + '.outIdx T t)')} ξ) ∂(Programs.stdPi ({_GX}.outIdx T t))|}})
      Filter.atTop (nhds 0))
""",
)

_GXA = "Programs.GenX"
_TSA = f"{_GXA}.thetaStarG mat tr σ φ ψ K"

NETSOR_PARAM_CONTROLLED_MASTER = Claim(
    name="netsor_param_controlled_master",
    used_by=("G5b, first half: the class-𝒜 (global polynomial growth) form of TP III's parameter-controlled NETSOR⊤+ "
             "master theorem [A:144-159] (TP I [L:2464], [L:2650], TP2 [F:270-294] part 1), false as printed (P70 "
             "§1). Local growth in m (u / √m; P447 𝒜_loc, Thm 1.7) and external parameters are not covered. "
             "Contains `netsor_piecewise_master_theorem` through `classA_of_pw`"),
    statement=("Master theorem for NETSOR⊤+ programs in CLASS 𝒜, in probability (P447 Thm 1.4, refereed). Program as in "
               "`netsor_piecewise_master_theorem` (M square n x n matrices with iid N(0, 1) entries, forward and "
               "transposed uses at factor 1/√n, inputs σ_a φ_a(m_(<a); g^(<a)_i), moments m_b = (1/n) Σ_i ψ_b(m_(<b); "
               "g^(<b)_i)), with arbitrary φ, ψ. Class 𝒜 (`NonSmooth.ClassA`): every φ_a, ψ_b is jointly Borel in the "
               "stacked vector (m; u) (`NonSmooth.stacked`), and every φ_a (a < K) and ψ_b (b ≤ K) is polynomially "
               "bounded and continuous at its limit point (m*_(<c); Z^(<c)(ξ)) for a.e. ξ ~ N(0, I_c), c its index "
               "(`NonSmooth.RegAt`, `NonSmooth.limPtA`). (1) Under rank stability `Programs.GenX.RankStableG`, for "
               "every Borel test f of the K G-vars that is polynomially bounded and continuous at Z(ξ) for a.e. ξ: "
               "(1/n) Σ_i f(g_i) → E f(Z) in probability, Z = `zG K θ*` with θ* = `thetaStarG`; every moment m_b, "
               "b ≤ K, converges in probability to E ψ_b(m*_(<b); Z^(<b)). (2) TP III's parameter control gives the "
               "continuity: if |φ(m; u) − φ(m₀; u)| ≤ f(m) φ̄(u) for all m, u, with f continuous at m₀, f(m₀) = 0 and "
               "φ̄ polynomially bounded, then φ is jointly continuous at (m₀; u₀) wherever the frozen map φ(m₀; ·) is "
               "continuous at u₀ (the control is needed only for m near m₀, so TP III's [0, ∞]-valued f is covered). "
               "This gives the continuity only: class 𝒜 also asks for a polynomial bound jointly in (m; u), which "
               "parameter control does not imply (e^m u). (3) Piecewise programs (`NonSmooth.PWF`) without kink atoms (`NonSmooth.KinksOK`) "
               "are in class 𝒜. The hypothesis replacing TP III's is continuity at the limit a.e.: P70 §1's program "
               "(h² = (1 + m) 𝟏, test 𝟏{x ≠ y}) is rank stable and parameter-controlled but its test is discontinuous "
               "on the limit diagonal Z¹ = Z², and its average is 1 against the limit 0 (TP III's formulation, not "
               "formalised; as a GenX program it needs one dummy use). (1) and (2) give P70 (18) in probability without "
               "external parameters for jointly Borel, jointly polynomially bounded maps; its a.s. form is not covered. "
               "Proof: the piecewise proof "
               "(exact resampling, row-map identity, θ̂ → θ* by stage induction, `lln_param_reg`) with "
               "`NonSmooth.LocReg.comp_cont` (a Borel polynomially bounded map continuous at the base row a.e. "
               "preserves local regularity; the envelope is the open-ball oscillation, jointly Borel in centre and "
               "radius) in place of the induction on piecewise syntax. Gaussian weights, square matrices, no rate; tests do "
               "not read the moments (a test reading m_(<K) is the last moment ψ_K; tests reading m_K are not covered)."),
    terms=(),
    lean_identity=f"""
(∀ {{M : ℕ}} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) (K : ℕ),
  {NS}.ClassA mat tr σ φ ψ K → {_GXA}.RankStableG mat tr σ φ ψ K →
  (∀ (f : (Fin K → ℝ) → ℝ), Measurable f → {NS}.RegAt f ({_GXA}.zG mat tr σ φ K ({_TSA} K)) →
    ∀ (ε : ℝ), 0 < ε → Filter.Tendsto (fun n => Programs.matsLaw M n
        {{Ws | ε ≤ |(∑ i, f ({_GXA}.gvarsT mat tr ({_GXA}.xM σ φ ψ) n K Ws i)) / n
          - ∫ ξ, f ({_GXA}.zG mat tr σ φ K ({_TSA} K) ξ) ∂(Programs.stdPi K)|}})
      Filter.atTop (nhds 0)) ∧
  (∀ b ≤ K, ∀ (ε : ℝ), 0 < ε →
    Filter.Tendsto (fun n => Programs.matsLaw M n
        {{Ws | ε ≤ |{_GXA}.momF ψ ({_GXA}.gvarsT mat tr ({_GXA}.xM σ φ ψ) n K Ws) b
          - ∫ ξ, ψ b (fun c : Fin b => {_GXA}.pg ({_TSA} b) 4 c c)
              ({_GXA}.zG mat tr σ φ b ({_TSA} b) ξ) ∂(Programs.stdPi b)|}})
      Filter.atTop (nhds 0))) ∧
(∀ {{a : ℕ}} {{φ : (Fin a → ℝ) → (Fin a → ℝ) → ℝ}} {{m₀ u₀ : Fin a → ℝ}} {{f φbar : (Fin a → ℝ) → ℝ}},
  f m₀ = 0 → ContinuousAt f m₀ → ∀ {{C : ℝ}} {{p : ℕ}}, (∀ u, |φbar u| ≤ C * (1 + ‖u‖) ^ p) →
  (∀ᶠ m in nhds m₀, ∀ u, |φ m u - φ m₀ u| ≤ f m * φbar u) → ContinuousAt (φ m₀) u₀ →
  ContinuousAt ({NS}.stacked φ) (Fin.append m₀ u₀)) ∧
(∀ {{M : ℕ}} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (eφ eψ : (a : ℕ) → {NS}.PExpr (a + a)),
  {NS}.PWF eφ → {NS}.PWF eψ → ∀ (K : ℕ), {NS}.KinksOK mat tr σ eφ eψ K →
  {NS}.ClassA mat tr σ ({NS}.pwFun eφ) ({NS}.pwFun eψ) K)
""",
)

CLAIMS: tuple[Claim, ...] = (NONSMOOTH_NO_ATOM, NETSOR_PIECEWISE_MASTER_THEOREM, NETSOR_PIECEWISE_RANK_STABLE,
                             NETSOR_PIECEWISE_MASTER_FROZEN, NETSOR_GIA_DIAGONAL_LIMIT, NETSOR_RELU_MLP_INIT,
                             NETSOR_RELU_MLP_T_STEPS, NETSOR_PARAM_CONTROLLED_MASTER)

__all__ = claim_exports(globals())
