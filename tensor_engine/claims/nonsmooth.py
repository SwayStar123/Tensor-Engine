"""Tensor Programs limits with non-smooth / piecewise nonlinearities (relu and the activation registry):
no-atom conditions and smoothing, at init and in training, round 3.

Lean: statements generated into `formal/TensorEngine/Generated/NonSmooth.lean`; proofs in
`formal/TensorEngine/Proofs/NonSmooth.lean` (lemmas under `formal/TensorEngine/Proofs/`).
"""
from __future__ import annotations

from .core import Claim, claim_exports  # noqa: F401

AREA = "NonSmooth"
LEAN_IMPORTS: tuple[str, ...] = (
    "Mathlib.MeasureTheory.Measure.MeasureSpaceDef",
    "TensorEngine.Proofs.ParamControlled.ModesRank",
    "TensorEngine.Proofs.ParamControlled.ParameterRates",
    "TensorEngine.Proofs.Programs.NoRank.Zdot",
    "TensorEngine.Proofs.Programs.NonSmooth.StepPivotWitnessDefs",
    "TensorEngine.Proofs.Programs.NonSmooth.TrainDefs",
)
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory", "TensorEngine.Programs", "TensorEngine.Programs.GenX",
              "TensorEngine.Programs.GenX.NonSmooth", "TensorEngine.Programs.GenX.ParamControlled",
              "TensorEngine.Programs.NoRank", "TensorEngine.ProgramsAS", "TensorEngine.Rate",
              "Filter")
AXIOM_IMPORTS = ("TensorEngine.Proofs.ParamControlled.Regularity", "TensorEngine.Proofs.ParamControlled.WitnessModes")
EXTRA_THEOREMS = tuple(
    f"Programs.GenX.ParamControlled.{name}"
    for name in ("transpose_hypotheses", "normalization_hypotheses", "yang_hypotheses", "external_hypotheses",
                 "example_readout_hypotheses", "example_feedback_hypotheses",
                 "independent_hypotheses", "external_as_hypotheses", "selected_mixed_hypotheses",
                 "selected_driven_hypotheses", "external_transfer_hypotheses",
                 "pb_comp_pb", "localRegAt_of_paramControl", "classA_of_jointPL", "master",
                 "uniform_stage_off_rank", "rankStableI_of_degMomentFree_A")
)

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
(∀ {k : ℕ} (j : Fin k) {S : Set (Fin k → ℝ)} (hd_measurable_event : MeasurableSet S),
    (∀ ξ : Fin k → ℝ, ∃ a b : ℝ, a ≠ 0 ∧ ∀ x, Function.update ξ j x ∈ S → a * x + b = 0) →
    Programs.stdPi k S = 0) ∧
  (∀ {k : ℕ} (j : Fin k) {κ : (Fin k → ℝ) → ℝ} (hr_measurable : Measurable κ),
    (∀ ξ, ∃ a b : ℝ, a ≠ 0 ∧ ∀ x, κ (Function.update ξ j x) = a * x + b) →
    ∀ {N : Set ℝ} (hd_measurable_event : MeasurableSet N) (hd_null_set : volume N = 0), Programs.stdPi k (κ ⁻¹' N) = 0) ∧
  (∀ {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ),
    ∀ (hr_measurable : ∀ a (m : Fin a → ℝ), Measurable (φ a m)), ∀ {u : ℕ} (θ : Programs.GenX.ParG u) (j : Fin u),
    Programs.GenX.pg θ 0 j j ≠ 0 → ∀ {N : Set ℝ} (hd_measurable_event : MeasurableSet N) (hd_null_set : volume N = 0),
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
               "E ψ_b(m*_(<b); Z^(b)). Proof: `classA_of_pw` gives class 𝒜 from the no-kink-atom "
               "hypotheses. `ParamControlled.master` then applies with `ProbRate`: the same local regularity "
               "and random-parameter LLN control the resampled parameters and the test averages. "
               "No smoothing of relu' and no operator-norm bound are needed. Gaussian weights, square "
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
    ∀ (ε : ℝ) (hd_positive_tolerance : 0 < ε), Filter.Tendsto (fun n => Programs.matsLaw M n
        {{Ws | ε ≤ |(∑ i, f.eval (Programs.GenX.gvarsT mat tr
              (Programs.GenX.xM σ ({NS}.pwFun eφ) ({NS}.pwFun eψ)) n K Ws i)) / n
          - ∫ ξ, f.eval (Programs.GenX.zG mat tr σ ({NS}.pwFun eφ) K
              (Programs.GenX.thetaStarG mat tr σ ({NS}.pwFun eφ) ({NS}.pwFun eψ) K K) ξ) ∂(Programs.stdPi K)|}})
      Filter.atTop (nhds 0)) ∧
  (∀ (f : (Fin K → ℝ) → ℝ) (L : ℝ) (p : ℕ), Limits.PseudoLipschitz f L p → ∀ (ε : ℝ) (hd_positive_tolerance : 0 < ε),
    Filter.Tendsto (fun n => Programs.matsLaw M n
        {{Ws | ε ≤ |(∑ i, f (Programs.GenX.gvarsT mat tr
              (Programs.GenX.xM σ ({NS}.pwFun eφ) ({NS}.pwFun eψ)) n K Ws i)) / n
          - ∫ ξ, f (Programs.GenX.zG mat tr σ ({NS}.pwFun eφ) K
              (Programs.GenX.thetaStarG mat tr σ ({NS}.pwFun eφ) ({NS}.pwFun eψ) K K) ξ) ∂(Programs.stdPi K)|}})
      Filter.atTop (nhds 0)) ∧
  (∀ b (hd_moment_index : b ≤ K) (ε : ℝ) (hd_positive_tolerance : 0 < ε),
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
               "zero empirical pivot with probability -> 1. This is the class-𝒜 rank theorem "
               "(`ParamControlled.rankStableI_of_degMomentFree_A`) for `ProbRate`, using `classA_of_pw`. "
               "Inputs that read a moment "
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
  (∀ (f : (Fin K → ℝ) → ℝ) (L : ℝ), Limits.PseudoLipschitz f L 1 → ∀ (ε : ℝ) (hd_positive_tolerance : 0 < ε),
    Filter.Tendsto (fun n => Programs.matsLaw M n
        {{Ws | ε ≤ |(∑ i, f (Programs.GenX.gvarsT mat tr
              (Programs.GenX.xM σ ({NS}.pwFun eφ) ({NS}.pwFun eψ)) n K Ws i)) / n
          - ∫ ξ, f (Programs.GenX.zG mat tr σ ({NS}.pwFun eφ) K
              (Programs.GenX.thetaStarG mat tr σ ({NS}.pwFun eφ) ({NS}.pwFun eψ) K K) ξ) ∂(Programs.stdPi K)|}})
      Filter.atTop (nhds 0)) ∧
  (∀ b (hd_moment_index : b ≤ K) (ε : ℝ) (hd_positive_tolerance : 0 < ε),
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
               "`GenX.psi0`), any nonlinearities φ, horizon K. Hypotheses: (i) every class (matrix, direction) is "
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
  ∀ (hd_diagonal_scale : ∀ c < K, 0 ≤ ℓ c ∧ ℓ c ^ 2 =
      ∫ ξ, (σ c * φ c 0 ({NS}.diagRow ℓ ξ)) ^ 2 ∂(Programs.stdPi c)),
  (∀ k < K, ∀ t : Fin k, Programs.cls mat tr t = Programs.oppClass mat tr k →
    ∫ ξ : Fin k → ℝ, ξ t * (σ k * φ k 0 ({NS}.diagRow ℓ ξ)) ∂(Programs.stdPi k) = 0) →
  (∀ k (hd_program_stage : k ≤ K), ∀ ξ, Programs.GenX.zG mat tr σ φ k (Programs.GenX.thetaStarG mat tr σ φ Programs.GenX.psi0 K k) ξ
      = {NS}.diagRow ℓ ξ) ∧
  (∀ c (hd_program_index : c < K), Programs.cholRec (Programs.cls mat tr)
      (Programs.GenX.gramG mat tr σ φ c (Programs.GenX.thetaStarG mat tr σ φ Programs.GenX.psi0 K c)) c c = ℓ c)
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
  (∀ k (hd_program_stage : k ≤ {NS}.mlpK D), ∀ ξ, Programs.GenX.zG ({NS}.mlpMat D) ({NS}.mlpTr D) ({NS}.mlpSig s0 σw)
      ({NS}.pwFun ({NS}.mlpPhiE D)) k
      (Programs.GenX.thetaStarG ({NS}.mlpMat D) ({NS}.mlpTr D) ({NS}.mlpSig s0 σw) ({NS}.pwFun ({NS}.mlpPhiE D))
        ({NS}.pwFun {NS}.mlpPsiE) ({NS}.mlpK D) k) ξ = {NS}.diagRow ({NS}.mlpEll D s0 σw) ξ) ∧
  (∀ f : {NS}.PExpr ({NS}.mlpK D), f.WF →
    f.NoKinkAtom (Programs.stdPi ({NS}.mlpK D)) ({NS}.diagRow ({NS}.mlpEll D s0 σw)) → ∀ (ε : ℝ) (hd_positive_tolerance : 0 < ε),
    Filter.Tendsto (fun n => Programs.matsLaw (D + 2) n {{Ws | ε ≤ |(∑ i, f.eval (Programs.GenX.gvarsT
        ({NS}.mlpMat D) ({NS}.mlpTr D) (Programs.GenX.xM ({NS}.mlpSig s0 σw) ({NS}.pwFun ({NS}.mlpPhiE D))
          ({NS}.pwFun {NS}.mlpPsiE)) n ({NS}.mlpK D) Ws i)) / n
      - ∫ ξ, f.eval ({NS}.diagRow ({NS}.mlpEll D s0 σw) ξ) ∂(Programs.stdPi ({NS}.mlpK D))|}})
      Filter.atTop (nhds 0)) ∧
  (∀ l (hd_layer_index : l ≤ D), {NS}.mlpEll D s0 σw (l + 1) ^ 2 = s0 ^ 2 * (σw ^ 2 / 2) ^ l) ∧
  (∀ j, {NS}.mlpEll D s0 σw (D + 2 + j) ^ 2 = (σw ^ 2 / 2) ^ (j + 1)) ∧
  (∀ (c : Fin ({NS}.mlpK D)) (ε : ℝ) (hd_positive_tolerance : 0 < ε),
    Filter.Tendsto (fun n => Programs.matsLaw (D + 2) n {{Ws | ε ≤ |(∑ i, (Programs.GenX.gvarsT
        ({NS}.mlpMat D) ({NS}.mlpTr D) (Programs.GenX.xM ({NS}.mlpSig s0 σw) ({NS}.pwFun ({NS}.mlpPhiE D))
          ({NS}.pwFun {NS}.mlpPsiE)) n ({NS}.mlpK D) Ws i c) ^ 2) / n - {NS}.mlpEll D s0 σw c ^ 2|}})
      Filter.atTop (nhds 0)) ∧
  (∀ (c : Fin ({NS}.mlpK D)) (ε : ℝ) (hd_positive_tolerance : 0 < ε),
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
  (∀ (f : (Fin ({_GX}.tK T) → ℝ) → ℝ) (L : ℝ) (p : ℕ), Limits.PseudoLipschitz f L p → ∀ (ε : ℝ) (hd_positive_tolerance : 0 < ε),
    Filter.Tendsto (fun n => Programs.matsLaw ({_GX}.tK T + 1) n {{Ws | ε ≤ |(∑ i, f ({_GX}.gvarsT ({_GX}.tMat T)
        ({_GX}.tTr T) ({_GX}.xM (fun _ => 1) ({_GX}.tPhi Ops.relu {NS}.heav dl η T)
          ({_GX}.tPsi Ops.relu {NS}.heav dl η T)) n ({_GX}.tK T) Ws i)) / n
      - ∫ ξ, f ({_GX}.zG ({_GX}.tMat T) ({_GX}.tTr T) (fun _ => 1) ({_GX}.tPhi Ops.relu {NS}.heav dl η T)
          ({_GX}.tK T) {_tth('(' + _GX + '.tK T)')} ξ) ∂(Programs.stdPi ({_GX}.tK T))|}})
      Filter.atTop (nhds 0)) ∧
  (∀ b (hd_moment_index : b ≤ {_GX}.tK T) (ε : ℝ) (hd_positive_tolerance : 0 < ε),
    Filter.Tendsto (fun n => Programs.matsLaw ({_GX}.tK T + 1) n {{Ws | ε ≤ |{_GX}.momF
        ({_GX}.tPsi Ops.relu {NS}.heav dl η T) ({_GX}.gvarsT ({_GX}.tMat T) ({_GX}.tTr T)
          ({_GX}.xM (fun _ => 1) ({_GX}.tPhi Ops.relu {NS}.heav dl η T) ({_GX}.tPsi Ops.relu {NS}.heav dl η T)) n
          ({_GX}.tK T) Ws) b
      - ∫ ξ, {_GX}.tPsi Ops.relu {NS}.heav dl η T b
          (fun c : Fin b => {_GX}.pg {_tth('b')} 4 c c)
          ({_GX}.zG ({_GX}.tMat T) ({_GX}.tTr T) (fun _ => 1) ({_GX}.tPhi Ops.relu {NS}.heav dl η T) b
            {_tth('b')} ξ) ∂(Programs.stdPi b)|}}) Filter.atTop (nhds 0)) ∧
  (∀ t (hd_step_index : t ≤ T) (ε : ℝ) (hd_positive_tolerance : 0 < ε),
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
    used_by=("The class-𝒜 form of TP III's parameter-controlled NETSOR⊤+ master theorem [A:144-159] (TP I "
             "[L:2464], [L:2650], TP2 [F:270-294] part 1), with the necessary almost-everywhere "
             "continuity hypothesis. Generalises "
             "`netsor_piecewise_master_theorem`, a corollary through `classA_of_pw`"),
    statement=("Master theorem for NETSOR⊤+ programs in class 𝒜, in probability. Program as in "
               "`netsor_piecewise_master_theorem`, with arbitrary φ, ψ. Class 𝒜 (`NonSmooth.ClassA`): every φ_a, ψ_b "
               "is jointly Borel in (m; u) (`NonSmooth.stacked`), and every φ_a (a < K) and ψ_b (b ≤ K) is "
               "polynomially bounded and continuous at its limit point (m*_(<c); Z^(<c)(ξ)), c its index, for a.e. "
               "ξ ~ N(0, I_c) (`NonSmooth.RegAt`, `NonSmooth.limPtA`). (1) Under `Programs.GenX.RankStableG`, "
               "(1/n) Σ_i f(g_i) → E f(Z) for every Borel test f of the K G-vars that is polynomially bounded and "
               "continuous at Z(ξ) for a.e. ξ (Z = `zG K θ*`, θ* = `thetaStarG`), and every moment m_b, b ≤ K, "
               "converges to E ψ_b(m*_(<b); Z^(<b)). (2) Parameter control |φ(m; u) − φ(m₀; u)| ≤ f(m) φ̄(u) for m "
               "near m₀, with f continuous at m₀, f(m₀) = 0 and φ̄ polynomially bounded, makes φ jointly continuous "
               "at (m₀; u₀) wherever φ(m₀; ·) is continuous at u₀; it does not give the joint polynomial bound "
               "(e^m u). (3) Piecewise programs without kink atoms (`NonSmooth.KinksOK`) are in class 𝒜. Continuity "
               "at the limit a.e. is the hypothesis TP III lacks. The accompanying parameter-controlled "
               "results cover terminal-moment tests, "
               "external parameters, local moment growth, and almost-sure and complete convergence."),
    terms=(),
    lean_identity=f"""
(∀ {{M : ℕ}} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) (K : ℕ),
  {NS}.ClassA mat tr σ φ ψ K → {_GXA}.RankStableG mat tr σ φ ψ K →
  (∀ (f : (Fin K → ℝ) → ℝ) (hr_measurable : Measurable f), {NS}.RegAt f ({_GXA}.zG mat tr σ φ K ({_TSA} K)) →
    ∀ (ε : ℝ) (hd_positive_tolerance : 0 < ε), Filter.Tendsto (fun n => Programs.matsLaw M n
        {{Ws | ε ≤ |(∑ i, f ({_GXA}.gvarsT mat tr ({_GXA}.xM σ φ ψ) n K Ws i)) / n
          - ∫ ξ, f ({_GXA}.zG mat tr σ φ K ({_TSA} K) ξ) ∂(Programs.stdPi K)|}})
      Filter.atTop (nhds 0)) ∧
  (∀ b (hd_moment_index : b ≤ K) (ε : ℝ) (hd_positive_tolerance : 0 < ε),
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

# Parameter-controlled NETSOR⊤+ extensions.
NETSOR_PC_MASTER = Claim(
    name="netsor_pc_master",
    used_by="Row averages and scalar moments of NETSOR⊤+ programs with matrix reuse and transposes",
    statement=("At every stage k ≤ K, the resampled parameters converge to their starred values and the "
               "empirical average of a test of the row and all realised moments m₀,…,mₖ converges to its "
               "Gaussian expectation. For any order s, fixed-tolerance tails lie in the same rate ideal as "
               "the events that a pivot before k used again before K is nonzero despite its zero limit. "
               "Maps and tests must be Borel, continuous "
               "at almost every limiting input, and polynomially bounded in the row locally in the parameters. "
               "A threshold with an atom at its jump can violate continuity. Moment feedback can make a "
               "zero limit pivot nonzero at every finite width."),
    terms=(),
    lean_identity=r"""
∀ {I : (ℕ → ENNReal) → Prop} {s : ℕ} (_hI : RateIdeal I s) {M : ℕ} (p : Spec M)
    (_hA : ClassALoc p) {k : ℕ} (hd_program_stage : k ≤ p.K) (_hP : p.pivots I k),
  (∀ i j q, CvI I (fun n => Limits.weightLaw n k) (fun n E => p.hat k n E i j q) (p.star k i j q)) ∧
  ∀ f : (Fin (k + 1) → ℝ) → (Fin k → ℝ) → ℝ, LocalRegAt f (fun b => p.mstar b) (p.row k) →
    CvI I (matsLaw M) (fun n W => (∑ i, f (fun b => p.moment k b n W) (p.rows k n W i)) / n)
      (∫ ξ, f (fun b => p.mstar b) (p.row k ξ) ∂(stdPi k))
""",
)

NETSOR_PC_UNIFORM_STAGE_OFF_RANK = Claim(
    name="netsor_pc_uniform_stage_off_rank",
    used_by="Uniform concentration of resampled prefixes before imposing pivot control",
    statement=("For a locally regular family, every prefix k ≤ K, tolerance ε > 0 and order s, there is "
               "a neighborhood of the external parameter center where the probability of a resampled "
               "parameter deviation of at least ε outside rank failure is at most C/nˢ. The neighborhood "
               "and C may depend on s. Rank failures themselves need not be rare."),
    terms=(),
    lean_identity=r"""
∀ {M l : ℕ} (e : ExtSpec M l) {s : ℕ} (_he : ExtLocal e) (k : ℕ) (hd_program_stage : k ≤ e.K),
  ∀ ε (hd_positive_tolerance : ε > 0), ∃ δ > 0, ∃ C : ENNReal, C ≠ ⊤ ∧ ∀ θ, ‖θ - e.center‖ ≤ δ → ∀ n ≥ 1,
    Limits.weightLaw n k ({E | ε ≤ ‖(e.atParam θ).hat k n E - e.limit.star k‖} \ resampledRank e θ k n)
      ≤ C / (n : ENNReal)^s
""",
)

NETSOR_PC_GLOBAL_STAGE_PROB = Claim(
    name="netsor_pc_global_stage_prob",
    used_by="Probability limits for global class-𝒜 programs",
    statement=("Under stagewise pivot control, global class A moments, test averages and resampled parameters "
               "converge in probability. The final Gaussian readout allows tests of the realised terminal moment."),
    terms=(),
    lean_identity=r"""
GlobalStage ProbRate ∧ (∀ {M : ℕ} (p : Spec M), p.Global → ∀ k (hd_program_stage : k ≤ p.K), p.pivots ProbRate k →
      ∀ k' (hd_program_stage : k' ≤ k), ∀ s t q, CvI ProbRate (fun n => Limits.weightLaw n k')
        (fun _ E => thetaHatG p.mat p.tr p.σ p.φ p.ψ p.K k' E s t q) (p.star k' s t q))
""",
)

NETSOR_PC_GLOBAL_STAGE_RATE = Claim(
    name="netsor_pc_global_stage_rate",
    used_by="Class-𝒜 moment and row limits at each prefix",
    statement=("For any polynomial order, the ideal controlling pivot failures also controls the deviation "
               "probabilities of class A moments, test averages and resampled parameters. Final tests can read the "
               "realised terminal moment."),
    terms=(),
    lean_identity=r"""
∀ {I : (ℕ → ENNReal) → Prop}
{s : ℕ} (_hI : RateIdeal I s),
  GlobalStage I ∧ (∀ {M : ℕ} (p : Spec M), p.Global → ∀ k (hd_program_stage : k ≤ p.K), p.pivots I k →
      ∀ k' (hd_program_stage : k' ≤ k), ∀ s t q, CvI I (fun n => Limits.weightLaw n k')
        (fun _ E => thetaHatG p.mat p.tr p.σ p.φ p.ψ p.K k' E s t q) (p.star k' s t q))
""",
)

NETSOR_PC_LOCAL_MASTER_PROB = Claim(
    name="netsor_pc_local_master_prob",
    used_by="Probability consequence of the local master theorem",
    statement=("Under rank stability, local class A moments converge to their limiting values, and tests reading "
               "the realised terminal moment converge in probability to their Gaussian expectations."),
    terms=(),
    lean_identity=r"""
∀ {M : ℕ} (p : Spec M)
(_h : ClassALoc p) (_hR : RankStableG p.mat p.tr p.σ p.φ p.ψ p.K),
  LocalConclusion p ProbRate
""",
)

NETSOR_PC_LOCAL_MASTER_RATE = Claim(
    name="netsor_pc_local_master_rate",
    used_by="Local moment and test readouts at the terminal stage",
    statement=("Under rate-ideal rank stability, fixed-tolerance deviation probabilities of local class A "
               "moments and test averages from their Gaussian limits belong to the same rate ideal. "
               "Tests can read the realised terminal moment."),
    terms=(),
    lean_identity=r"""
∀ {M : ℕ} (p : Spec M) {I : (ℕ → ENNReal) → Prop}
{s : ℕ} (_hI : RateIdeal I s) (_h : ClassALoc p) (_hR : p.rank I),
  LocalConclusion p I
""",
)

NETSOR_PC_CLAMP_PRESERVATION = Claim(
    name="netsor_pc_clamp_preservation",
    used_by="Replacing locally controlled feedback by globally controlled feedback at the same rank rate",
    statement=("In every polynomial rate ideal, one positive clamp radius preserves rank stability, all "
               "starred parameters and limit rows. The executed rows and moments agree outside a single "
               "escape event whose probabilities belong to the ideal."),
    terms=(),
    lean_identity=r"""
∀ {M : ℕ} (p : Spec M) {I : (ℕ → ENNReal) → Prop} {s : ℕ}
    (_hI : RateIdeal I s) (_h : ClassALoc p) (_hR : p.rank I),
  ∃ δ > 0, CommonRadius p δ ∧ (p.clamped δ).Global ∧ (p.clamped δ).rank I ∧
    (∀ k ≤ p.K, (p.clamped δ).star k = p.star k ∧ (p.clamped δ).row k = p.row k) ∧
    I (fun n => matsLaw M n (escape p (p.clamped δ) p.K p.K δ n)) ∧
    ∀ n W, W ∉ escape p (p.clamped δ) p.K p.K δ n →
      (p.clamped δ).rows p.K n W = p.rows p.K n W ∧
      ∀ b ≤ p.K, (p.clamped δ).moment p.K b n W = p.moment p.K b n W
""",
)

NETSOR_PC_FROZEN_STAR_BRIDGE = Claim(
    name="netsor_pc_frozen_star_bridge",
    used_by="Identifies the finite Gaussian row before taking its law",
    statement="Freezing moments preserves the first four starred parameter slots and the pointwise limit row.",
    terms=(),
    lean_identity=r"""
∀ {M : ℕ} (p : Spec M)
{k : ℕ} (hd_program_stage : k ≤ p.K),
  RelP (Programs.thetaStarG p.mat p.tr p.σ p.frozen p.K k) (p.star k) ∧
    p.frozenRow k = p.row k
""",
)

NETSOR_PC_ZG_EQ_ZROW_AE = Claim(
    name="netsor_pc_zg_eq_zrow_ae",
    used_by="Identifies the frozen limit row for the law comparison",
    statement="The frozen limit row agrees almost everywhere with the measurable master row.",
    terms=(),
    lean_identity=r"""
∀ {M : ℕ} (p : Spec M)
{T : (k : ℕ) → ((Fin k → ℝ) → ℝ) → Prop}
    (_hT : Programs.Measurable.TestClass p.mat p.tr p.σ p.frozen 1 T) (hr_measurable : ∀ a, Measurable (p.frozen a))
    (_hφT : ∀ a, T a (p.frozen a)),
  ∀ k (hd_program_stage : k ≤ p.K),
    p.frozenRow k =ᵐ[stdPi k] Programs.Measurable.zRow p.mat p.tr p.σ p.frozen 1 k
""",
)

NETSOR_PC_LIMLAW_FROZEN_EQ_MAP_ZG = Claim(
    name="netsor_pc_limlaw_frozen_eq_map_zg",
    used_by="Supplies the frozen readout law in mixed-growth transfer",
    statement="The measurable frozen-program limit law is the Gaussian pushforward by the original starred row.",
    terms=(),
    lean_identity=r"""
∀ {M : ℕ} (p : Spec M)
{T : (k : ℕ) → ((Fin k → ℝ) → ℝ) → Prop}
    (_hT : Programs.Measurable.TestClass p.mat p.tr p.σ p.frozen 1 T) (hr_measurable : ∀ a, Measurable (p.frozen a))
    (_hφT : ∀ a, T a (p.frozen a)) {k : ℕ} (hd_program_stage : k ≤ p.K),
  Programs.Measurable.limLaw p.mat p.tr p.σ p.frozen 1 k = (stdPi k).map (p.row k)
""",
)

NETSOR_PC_UNIFORM_OFF_RANK = Claim(
    name="netsor_pc_uniform_off_rank",
    used_by="Uniform bound used to integrate out an independent parameter",
    statement=("For every order s and fixed tolerance, the probability of a local test deviation outside "
               "rank failure is at most C/nˢ uniformly near the external parameter center."),
    terms=(),
    lean_identity=r"""
∀ {M l : ℕ} (e : ExtSpec M l) {s : ℕ}
(_he : ExtLocal e) (f : e.Test) (_hf : e.LocalTest f) (ε : ℝ) (hd_positive_tolerance : 0 < ε),
  ∃ δ > 0, ∃ C : ENNReal, C ≠ ⊤ ∧ ∀ θ, ‖θ - e.center‖ < δ → ∀ n ≥ 1,
      matsLaw M n ({W | ε ≤ |e.average f θ n W - e.expect f|} \ e.badRank θ e.K n)
        ≤ C / (n : ENNReal)^s
""",
)

NETSOR_PC_INDEPENDENT_OFF_RANK = Claim(
    name="netsor_pc_independent_off_rank",
    used_by="Single-width estimate used in the independent-parameter modes",
    statement=("When the external parameter is independent of the weights at each width, test deviations "
               "outside rank failure and the parameter tail have probability at most C/nˢ for every order s."),
    terms=(),
    lean_identity=r"""
∀ {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [hd_probability_space : IsProbabilityMeasure P] {M l : ℕ}
    (e : ExtSpec M l) {s : ℕ} (W : Coupling M Ω P) (Θ : ℕ → Ω → Fin l → ℝ)
(_he : ExtLocal e) (hr_measurable : ∀ n, Measurable (Θ n))
    (_hInd : ∀ n, IndepFun (Θ n) (W.weights n) P)
    (f : e.Test) (_hf : e.LocalTest f) (ε : ℝ) (hd_positive_tolerance : 0 < ε),
  ∃ δ > 0, ∃ C : ENNReal, C ≠ ⊤ ∧ ∀ n ≥ 1,
      P ({ω | ε ≤ |e.average f (Θ n ω) n (W.weights n ω) - e.expect f|} \
        ({ω | W.weights n ω ∈ e.badRank (Θ n ω) e.K n} ∪ {ω | δ ≤ ‖Θ n ω - e.center‖}))
        ≤ C / (n : ENNReal)^s
""",
)

NETSOR_PC_EXTERNAL_TEST_TRANSFER = Claim(
    name="netsor_pc_external_test_transfer",
    used_by="Transfers a frozen-parameter row limit to parameter-dependent tests",
    statement=("Final test averages retain their rate or almost sure limit when the external parameters "
               "share the program randomness."),
    terms=(),
    lean_identity=r"""
∀ {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [hd_probability_space : IsProbabilityMeasure P]
    {k l : ℕ} {I : (ℕ → ENNReal) → Prop} (d : TestData Ω k l)
{s : ℕ} (_hI : RateIdeal I s) (f : (Fin l → ℝ) → (Fin k → ℝ) → ℝ)
    (_hMom : ∀ q : ℕ, Integrable (fun ξ => (1 + ‖d.limit ξ‖)^q) (stdPi k))
    (_hf : (ParamControl f d.center ∧ Measurable (f d.center) ∧ RegAt (f d.center) d.limit) ∨
      LocalRegAt f d.center d.limit),
  ((∀ h, Measurable h → RegAt h d.limit → CvI I (fun _ => P) (d.read h)
        (∫ ξ, h (d.limit ξ) ∂(stdPi k))) →
      ParamCvI I P d.Θ d.center → CvI I (fun _ => P) (d.readExt f)
        (∫ ξ, f d.center (d.limit ξ) ∂(stdPi k))) ∧
    ((∀ h, Measurable h → RegAt h d.limit → ConvergesAS P (d.read h)
        (∫ ξ, h (d.limit ξ) ∂(stdPi k))) →
      ConvergesAS P d.Θ d.center → ConvergesAS P (d.readExt f)
        (∫ ξ, f d.center (d.limit ξ) ∂(stdPi k)))
""",
)

NETSOR_PC_INTERNAL_INDEPENDENT_RATE = Claim(
    name="netsor_pc_internal_independent_rate",
    used_by="Combines off-rank test estimates with parameter and rank tails",
    statement=("With independent external parameters, moment and test tails belong to the common rate "
               "ideal of parameter and rank deviations."),
    terms=(),
    lean_identity=r"""
∀ {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [hd_probability_space : IsProbabilityMeasure P] {M l : ℕ}
    (e : ExtSpec M l) (W : Coupling M Ω P) (Θ : ℕ → Ω → Fin l → ℝ) {I : (ℕ → ENNReal) → Prop}
(_he : ExtLocal e) {s : ℕ} (_hI : RateIdeal I s)
    (hr_measurable : ∀ n, Measurable (Θ n)) (_hi : ∀ n, IndepFun (Θ n) (W.weights n) P)
    (_hΘ : ParamCvI I P Θ e.center)
    (_hR : I fun n => P {ω | W.weights n ω ∈ e.badRank (Θ n ω) e.K n}),
  ExtConclusion e I W Θ
""",
)

NETSOR_PC_INTERNAL_MOMENTS_RATE = Claim(
    name="netsor_pc_internal_moments_rate",
    used_by="Encodes external parameters as functions of the stored moments",
    statement=("Under rank stability, continuous moment-defined parameters preserve the local class A rates for "
               "moments and for test averages reading the realised terminal moment, with the corresponding "
               "Gaussian expectations."),
    terms=(),
    lean_identity=r"""
∀ {M l : ℕ} (e : ExtSpec M l) {I : (ℕ → ENNReal) → Prop}
(_he : ExtLocal e) {s : ℕ} (_hI : RateIdeal I s)
    (H : (k : ℕ) → (Fin k → ℝ) → Fin l → ℝ) (hr_measurable : ∀ a, Measurable (H a))
    (_hH : ∀ a ≤ e.K, ContinuousAt (H a) (fun b => e.limit.mstar b) ∧
      H a (fun b => e.limit.mstar b) = e.center)
    (_hR : (e.internalize H).rank I),
  LocalConclusion (e.internalize H) I
""",
)

NETSOR_PC_RANKSTABLEI_OF_DEGMOMENTFREE_A = Claim(
    name="netsor_pc_rankstablei_of_degmomentfree_a",
    used_by="Supplies the rank premise for local class-A rates",
    statement=("In local class 𝒜, if every zero-pivot input and the earlier inputs of its class ignore "
               "the moments, rank failures belong to every polynomial rate ideal. Moment feedback in those "
               "inputs can break an exact linear relation even when the moments converge."),
    terms=(),
    lean_identity=r"""
∀ {M : ℕ} (p : Spec M) {I : (ℕ → ENNReal) → Prop} {s : ℕ} (_hI : RateIdeal I s)
    (_hA : ClassALoc p) (_hMF : DegMomentFree p.mat p.tr p.σ p.φ p.ψ p.K),
  p.rank I
""",
)

NETSOR_PC_INTERNAL_INDEPENDENT_AS = Claim(
    name="netsor_pc_internal_independent_as",
    used_by="Almost-sure mode on a given coupling with independent parameters",
    statement=("Under eventual rank stability, moment and test averages with independent external "
               "parameters converge almost surely."),
    terms=(),
    lean_identity=r"""
∀ {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [hd_probability_space : IsProbabilityMeasure P]
    {M l : ℕ} (e : ExtSpec M l) (W : Coupling M Ω P) (Θ : ℕ → Ω → Fin l → ℝ)
(_he : ExtLocal e) (hr_measurable : ∀ n, Measurable (Θ n))
    (_hi : ∀ n, IndepFun (Θ n) (W.weights n) P) (_hΘ : ConvergesAS P Θ e.center)
    (_hR : EventualRank e W Θ),
  ExtConclusionAS e W Θ
""",
)

NETSOR_PC_EXTERNAL_READOUT_AS = Claim(
    name="netsor_pc_external_readout_as",
    used_by="Almost-sure mode with parameters used only by the readout",
    statement=("With eventual rank stability, final test averages converge almost surely even with "
               "dependent external readout parameters."),
    terms=(),
    lean_identity=r"""
∀ {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [hd_probability_space : IsProbabilityMeasure P]
    {M l : ℕ} (p : Spec M) (W : Coupling M Ω P) (Θ : ℕ → Ω → Fin l → ℝ)
(θ₀ : Fin l → ℝ) (_hA : ClassALoc p) (_hΘ : ConvergesAS P Θ θ₀)
    (_hR : EventualRank (p.withReadoutParam (0 : Fin 0 → ℝ)) W (fun _ _ => 0)),
  ExtConclusionAS (p.withReadoutParam θ₀) W Θ
""",
)

NETSOR_PC_PIVOT_ZERO_OF_RANKS_A = Claim(
    name="netsor_pc_pivot_zero_of_ranks_a",
    used_by="Turns Yang rank equalities into exact empirical pivot identities",
    statement="A zero limit pivot and matching ranks with and without its input force a zero empirical pivot.",
    terms=(),
    lean_identity=r"""
∀ {M : ℕ} (p : Spec M)
(_hA : ClassALoc p) {u n : ℕ} (hd_program_index : u < p.K) (_h0 : p.pivotStar u = 0)
    (X : Idx M n → ℝ)
    (_h₁ : (Matrix.of fun (i : Fin n) (t : (insert u (earlier p.mat p.tr u) : Finset ℕ)) =>
      p.input u t n X i).rank =
      (Matrix.of fun a b : (insert u (earlier p.mat p.tr u) : Finset ℕ) =>
        gramG p.mat p.tr p.σ p.φ u (p.star u) a b).rank)
    (_h₂ : (Matrix.of fun (i : Fin n) (t : earlier p.mat p.tr u) => p.input u t n X i).rank =
      (Matrix.of fun a b : earlier p.mat p.tr u => gramG p.mat p.tr p.σ p.φ u (p.star u) a b).rank),
  p.pivot n u X = 0
""",
)

NETSOR_PC_YANG_PROBABILITY = Claim(
    name="netsor_pc_yang_probability",
    used_by="Local probability limit under Yang rank stability",
    statement="Yang rank stability on any coupling gives convergence in probability of local moment and test averages.",
    terms=(),
    lean_identity=r"""
∀ {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [hd_probability_space : IsProbabilityMeasure P] {M : ℕ} (p : Spec M) (W : Coupling M Ω P)
(_hA : ClassALoc p)
    (_hY : YangRankStable p.mat p.tr p.σ p.φ p.ψ P W.weights p.K),
  p.rank ProbRate ∧ LocalConclusion p ProbRate
""",
)

NETSOR_PC_YANG_PRODUCT_MODES = Claim(
    name="netsor_pc_yang_product_modes",
    used_by="Complete and almost-sure modes under a product coupling",
    statement=("Yang rank stability on the product coupling gives summable deviations and almost sure "
               "convergence of local averages."),
    terms=(),
    lean_identity=r"""
∀ {M : ℕ} (p : Spec M)
(_hA : ClassALoc p)
    (_hY : YangRankStable p.mat p.tr p.σ p.φ p.ψ (productLaw M) (fun n ω => ω n) p.K ∨
      YangRankStableCond p.mat p.tr p.σ p.φ p.ψ (productLaw M) (fun n ω => ω n) p.K),
  p.rank SummableRate ∧ LocalConclusion p SummableRate ∧ LocalConclusionAS p (productCoupling M)
""",
)

NETSOR_PC_GOODBAD_SPLIT_MIXED = Claim(
    name="netsor_pc_goodbad_split_mixed",
    used_by="Mean errors for inputs, moments and tests at each stage",
    statement=("Mixed-growth row errors converge to zero in empirical mean q-th power under quadratic row "
               "closeness and tight selected moments."),
    terms=(),
    lean_identity=r"""
∀ {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)} [hd_probability_space : ∀ n, IsProbabilityMeasure (μ n)]
    {A : Type*} [NormedAddCommGroup A] [MeasurableSpace A] {k : ℕ}
    {S : Set ℕ} {q : ℕ} {f : A → (Fin k → ℝ) → ℝ} {m₀ : A}
    {m : ∀ n, Ω n → A} {G F : ∀ n, Ω n → Fin n → Fin k → ℝ} {z : (Fin k → ℝ) → Fin k → ℝ}
(_hq : q = 1 ∨ q = 2) (_hf : Admissible S q f m₀ z)
    (_hF : FrozenReadout μ F z) (_hMom : ∀ s : ℕ, Integrable (fun ξ => (1 + ‖z ξ‖)^s) (stdPi k))
    (_hm : ParamClose μ m m₀) (_hGF : RowsClose μ G F) (_hS : MaskedMomBdd μ S G),
  CvI ProbRate μ (fun n ω => (∑ i, readError q f m m₀ G F n ω i) / n) 0
""",
)

NETSOR_PC_MOMBDD_CHARACTERIZATION = Claim(
    name="netsor_pc_mombdd_characterization",
    used_by="Links convergence of local readouts and tightness of the full empirical moments",
    statement=("Tight empirical moments are equivalent to local class A readout convergence in probability "
               "together with asymptotic closeness of the executed and frozen rows. Tight Ż moments suffice."),
    terms=(),
    lean_identity=r"""
∀ {M : ℕ} (p : Spec M)
(_hA : ClassALoc p),
  ((LocalConclusion p ProbRate ∧ ∀ a ≤ p.K, RowsClose (matsLaw M) (p.rows a) (p.frozenRows a)) ↔
      MomBdd (p.rows p.K)) ∧ (ZdotMom p.mat p.tr (xM p.σ p.φ p.ψ) p.K → MomBdd (p.rows p.K))
""",
)

NETSOR_PC_OPPOSITE_MASTER = Claim(
    name="netsor_pc_opposite_master",
    used_by="Obtains local readouts from the opposite-class rank hypothesis",
    statement=("Opposite-orientation rank stability implies tight empirical moments and convergence of "
               "local class A averages."),
    terms=(),
    lean_identity=r"""
∀ {M : ℕ} (p : Spec M)
(_hA : ClassALoc p) (_hO : RankStableOpp p.mat p.tr p.σ p.φ p.ψ p.K),
  MomBdd (p.rows p.K) ∧ LocalConclusion p ProbRate
""",
)

NETSOR_PC_MIXED_MASTER = Claim(
    name="netsor_pc_mixed_master",
    used_by="Moment and test limits without external parameters",
    statement=("Under mixed-growth bounds, selected empirical moments are tight and admissible moment "
               "and test averages converge in probability to their frozen limits. For each earlier input "
               "of the opposite class of a selected coordinate, "
               "the limit pivot must be nonzero or the probability of a nonzero empirical pivot must tend to zero, "
               "and the input must have local polynomial growth in the selected row coordinates alone. "
               "No other rank hypothesis is required."),
    terms=(),
    lean_identity=r"""
∀ {M : ℕ} (p : Spec M)
(_hA : ClassALoc p) (S : Set ℕ) (_hS : OppCondition p S)
    (_hi : ∀ a < p.K, Admissible S 2 (p.φ a) (fun b => p.mstar b) (p.row a))
    (_hm : ∀ b ≤ p.K, Admissible S 1 (p.ψ b) (fun c => p.mstar c) (p.row b)),
  MixedStage p S p.K ∧ ∀ f : p.Test, Admissible S 1 f (fun b => p.mstar b) (p.row p.K) →
      CvI ProbRate (matsLaw M) (p.average f) (p.expect f)
""",
)

NETSOR_PC_LINQUAD_MASTER = Claim(
    name="netsor_pc_linquad_master",
    used_by="Rank-free limits under linear and quadratic growth",
    statement=("With at-most-linear row growth of inputs and at-most-quadratic row growth of moments and tests, "
               "anticipative parameters give convergence in probability of moment and test averages to their "
               "frozen limits, without rank stability."),
    terms=(),
    lean_identity=r"""
∀ {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [hd_probability_space : IsProbabilityMeasure P]
    {M l : ℕ} (e : ExtSpec M l) (W : Coupling M Ω P) (Θ : ℕ → Ω → Fin l → ℝ)
(_he : ExtLocal e)
    (_hΘ : ParamCvI ProbRate P Θ e.center)
    (_hi : ∀ a < e.K, DegreeAtMost 1 (e.φ a) ((fun b => e.limit.mstar b), e.center))
    (_hm : ∀ b ≤ e.K, DegreeAtMost 2 (e.ψ b) ((fun c => e.limit.mstar c), e.center)),
  DrivenStage e W Θ ∅ e.K ∧ ∀ f : e.Test, e.LocalTest f →
      DegreeAtMost 2 f ((fun b => e.limit.mstar b), e.center) →
      CvI ProbRate (fun _ => P) (fun n ω => e.average f (Θ n ω) n (W.weights n ω)) (e.expect f)
""",
)

NETSOR_PC_DRIVEN_MIXED_MASTER = Claim(
    name="netsor_pc_driven_mixed_master",
    used_by="Selected-prefix comparison and mixed-growth readouts with anticipative parameters",
    statement=("With converging anticipative parameters, a parameter-free selected prefix and mixed-growth bounds, "
               "selected empirical moments are tight and admissible moment and test averages converge in probability "
               "to their frozen limits. For each earlier input of the opposite class of a selected coordinate, "
               "the limit pivot must be nonzero or the probability of a nonzero empirical pivot must tend to zero, "
               "and the input must have local polynomial growth in the selected row coordinates alone. "
               "No other rank hypothesis is required."),
    terms=(),
    lean_identity=r"""
∀ {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [hd_probability_space : IsProbabilityMeasure P]
    {M l : ℕ} (e : ExtSpec M l) (W : Coupling M Ω P) (Θ : ℕ → Ω → Fin l → ℝ)
(_he : ExtLocal e)
    (_hΘ : ParamCvI ProbRate P Θ e.center) (S : Set ℕ) (_hS : DrivenOpp e W Θ S)
    (_hf : PrefixFree e S)
    (_hi : ∀ a < e.K, Admissible S 2 (e.φ a) ((fun b => e.limit.mstar b), e.center) (e.limit.row a))
    (_hm : ∀ b ≤ e.K, Admissible S 1 (e.ψ b) ((fun c => e.limit.mstar c), e.center) (e.limit.row b)),
  DrivenStage e W Θ S e.K ∧ ∀ f : e.Test,
      Admissible S 1 f ((fun b => e.limit.mstar b), e.center) (e.limit.row e.K) →
      CvI ProbRate (fun _ => P) (fun n ω => e.average f (Θ n ω) n (W.weights n ω)) (e.expect f)
""",
)

CLAIMS: tuple[Claim, ...] = (NONSMOOTH_NO_ATOM, NETSOR_PIECEWISE_MASTER_THEOREM, NETSOR_PIECEWISE_RANK_STABLE,
                             NETSOR_PIECEWISE_MASTER_FROZEN, NETSOR_GIA_DIAGONAL_LIMIT, NETSOR_RELU_MLP_INIT,
                             NETSOR_RELU_MLP_T_STEPS, NETSOR_PARAM_CONTROLLED_MASTER,
    NETSOR_PC_MASTER,
    NETSOR_PC_UNIFORM_STAGE_OFF_RANK,
    NETSOR_PC_GLOBAL_STAGE_PROB,
    NETSOR_PC_GLOBAL_STAGE_RATE,
    NETSOR_PC_LOCAL_MASTER_PROB,
    NETSOR_PC_LOCAL_MASTER_RATE,
    NETSOR_PC_CLAMP_PRESERVATION,
    NETSOR_PC_FROZEN_STAR_BRIDGE,
    NETSOR_PC_ZG_EQ_ZROW_AE,
    NETSOR_PC_LIMLAW_FROZEN_EQ_MAP_ZG,
    NETSOR_PC_UNIFORM_OFF_RANK,
    NETSOR_PC_INDEPENDENT_OFF_RANK,
    NETSOR_PC_EXTERNAL_TEST_TRANSFER,
    NETSOR_PC_INTERNAL_INDEPENDENT_RATE,
    NETSOR_PC_INTERNAL_MOMENTS_RATE,
    NETSOR_PC_RANKSTABLEI_OF_DEGMOMENTFREE_A,
    NETSOR_PC_INTERNAL_INDEPENDENT_AS,
    NETSOR_PC_EXTERNAL_READOUT_AS,
    NETSOR_PC_PIVOT_ZERO_OF_RANKS_A,
    NETSOR_PC_YANG_PROBABILITY,
    NETSOR_PC_YANG_PRODUCT_MODES,
    NETSOR_PC_GOODBAD_SPLIT_MIXED,
    NETSOR_PC_MOMBDD_CHARACTERIZATION,
    NETSOR_PC_OPPOSITE_MASTER,
    NETSOR_PC_MIXED_MASTER,
    NETSOR_PC_LINQUAD_MASTER,
    NETSOR_PC_DRIVEN_MIXED_MASTER,
)

__all__ = claim_exports(globals())
