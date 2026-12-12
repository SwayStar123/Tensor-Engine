"""NETSOR⊤+ without rank stability: the master theorem at every test degree for jointly pseudo-Lipschitz programs.

Lean: statements generated into `formal/TensorEngine/Generated/NoRank.lean`; proofs in `formal/TensorEngine/Proofs/NoRank.lean`
(lemmas under `formal/TensorEngine/Proofs/Programs/NoRank/`: `Defs` (`MomBdd`, `RankStableOpp`), `JointStab`, `Close`,
`Master`, `Vectors`, `PLMoments`, `Pivot`, `Opp`, `Stable`, `Rewrite`, `RewriteMaster`, `Witness`, `MlpStep`,
`ZdotSplit`, `Zdot`, `ZdotMaster`, `ScalarMom`, `ScalarTight`, `ScalarLimit`, `ScalarWitness` and
`Proofs/NoRank/Initial/` for TP4 initialization; execution
stability with scalars in `formal/TensorEngine/Proofs/ProgramsAS/ScalarExec`). Task 40.

The end-goal theorem is TP3's NETSOR⊤+ master theorem without rank stability (`thm:PLNetsorT+MasterTheoremNoRS`, almost
sure, every program vector): for jointly pseudo-Lipschitz nonlinearities every pseudo-Lipschitz average and every moment
converges, with no rank hypothesis. Its in-probability form for G-var averages, moments and every program vector (G-vars
and inputs) is reduced here exactly to bounded empirical moments of every order of the executed G-vars (`MomBdd`,
necessary and sufficient), which is proved for every program whose rank-unstable uses are not read by a later use of the
opposite orientation (`RankStableOpp`): all programs using each matrix in one orientation, all rank-stable programs, and
the mixed cases. For jointly pseudo-Lipschitz programs `MomBdd` holds with no such restriction
(`netsor_moment_master_joint_pl`), so the master theorem holds at every degree for every one of them; `ZdotMom`
(sufficient, not shown necessary) remains for the earlier route. Gaussian initial vectors: `netsor_initial_vectors`.
Random initial scalars (tight, or → θ° in probability): `netsor_moment_random_scalars`. The `master_initial_*`
claims combine Gaussian initial vectors and random initial scalars, with continuous parameter-only moments (A3(1)).
Row-dependent kernels and tests still require pseudo-Lipschitz regularity. The TP calculator's Gaussian-matrix rules
(`tp/gaussian.py`) read `netsor_moment_master_joint_pl`'s constants; no rule computes from the other claims.
"""
from __future__ import annotations

from .core import F, Claim, claim_exports

AREA = "NoRank"
LEAN_IMPORTS: tuple[str, ...] = ("TensorEngine.Proofs.Programs.NoRank.Rewrite",
                                 "TensorEngine.Proofs.Programs.NoRank.Vectors",
                                 "TensorEngine.Proofs.Programs.NoRank.Witness",
                                 "TensorEngine.Proofs.Programs.General.X.MZdotDefs",
                                 "TensorEngine.Proofs.NoRank.Initial.Program",
                                 "TensorEngine.Proofs.ProgramsAS.ScalarDefs",
                                 "TensorEngine.Proofs.RankFree.AdmissionDefs",
                                 "TensorEngine.Proofs.RankFree.LocalPL")
AXIOM_IMPORTS = (
    "TensorEngine.Proofs.RankFree.CodedWitness",
    "TensorEngine.Proofs.RankFree.CodedNamedWitness",
    "TensorEngine.Proofs.RankFree.PivotWitness",
    "TensorEngine.Proofs.RankFree.SpikeSeparation",
    "TensorEngine.Proofs.RankFree.ThresholdSource",
    "TensorEngine.Proofs.RankFree.UnreadPivotWitness",
    "TensorEngine.Proofs.RankFree.Witness",
)
LEAN_OPENS = ("MeasureTheory", "Filter", "Topology")
EXTRA_THEOREMS: tuple[str, ...] = (
    "Programs.RankFree.linear_rank_free_rate",
    "Programs.RankFree.answer_moment_bound",
    "Programs.RankFree.all_degree_reduction",
    "Programs.RankFree.mixed_growth_rate",
    "Programs.RankFree.local_joint_pl_rate",
    "Programs.RankFree.local_joint_lip_rate",
    "Programs.RankFree.exact_opposite_rate",
    "Programs.RankFree.answer_moment_bound_instance",
    "Programs.RankFree.linear_rank_free_rate_instance",
    "Programs.RankFree.all_degree_reduction_instance",
    "Programs.RankFree.mixed_growth_rate_instance",
    "Programs.RankFree.single_pivot_instance",
    "Programs.RankFree.single_pivot_unread_instance",
    "Programs.RankFree.single_pivot_not_flat_instance",
    "Programs.RankFree.mixed_term_instance",
    "Programs.RankFree.local_joint_pl_degree_one_instance",
    "Programs.RankFree.ofGenX_rows",
    "Programs.RankFree.local_joint_pl_rate_instance",
    "Programs.RankFree.local_joint_lip_rate_instance",
    "Programs.RankFree.exact_opposite_rate_instance",
    "Programs.RankFree.spike_linear_hypotheses",
    "Programs.RankFree.spike_diverges",
    "Programs.RankFree.extra_bounded_test_fails",
    "Programs.RankFree.diagonal_witness",
    "Programs.RankFree.threshold_witness",
    "Programs.RankFree.threshold_source_witness",
    "Programs.RankFree.coded_witness",
    "Programs.RankFree.coded_named_witness",
)

_PROGRAM = ("NETSOR⊤+ program (`Programs.GenX.gvarsT` with the input map `Programs.GenX.xM σ φ ψ`): M square n x n "
            "matrices with iid N(0, 1) entries (`Programs.matsLaw`); g^k = `Ops.linear (1/√n) W_(mat k) x̃^k` or "
            "`Ops.linearT (1/√n) W_(mat k) x̃^k` when `tr k`, any reuse and order of forward and transposed uses; moments "
            "m_b = (1/n) Σ_i ψ_b(m_(<b); g_i^(<b)) (`Programs.GenX.momF`), inputs x̃^k_j = σ_k φ_k(m_(<k); g_j^(<k)). "
            "`Programs.GenX.JointPL f`: f_a is pseudo-Lipschitz jointly in (moments, row) (a product of two G-vars "
            "g g' is, of degree 1; a division by a moment is not, x/√(max(m, 0) + ε) with ε > 0 (RMSNorm, LayerNorm) "
            "is). `Programs.StableDeg.ConvDeg p G Z`: every "
            "pseudo-Lipschitz average of degree p (growth |u|^(p+1)) converges in probability to its expectation "
            "under the limit row map Z = `Programs.GenX.zG … K θ*` (θ* = `Programs.GenX.thetaStarG`), ξ ~ N(0, I_K). "
            "`Programs.NoRank.MomBdd G`: for every q, (1/n) Σ_i |G_i|^q is bounded in probability. m*_b = "
            "`Programs.GenX.momStar` (the limit moments).")

NETSOR_MOMENT_MASTER_MOMENTS = Claim(
    name="netsor_moment_master_moments",
    used_by=("the NETSOR⊤+ master theorem at every degree under `RankStableOpp` (`netsor_moment_master_rank_opp`); the "
             "exact form of the remaining gap (bounded moments) for programs outside `RankStableOpp`"),
    statement=(_PROGRAM + " Hypotheses: φ, ψ jointly pseudo-Lipschitz; no rank, pivot or nondegeneracy hypothesis. "
               "(1) The executed G-vars converge at every degree (∀ p, ConvDeg p) if and only if they have bounded "
               "empirical moments of every order (MomBdd). (2) Under MomBdd every moment m_b, b <= K, converges in "
               "probability to m*_b. (3) Under MomBdd the stacked row (g_i, x̃_i) of the G-vars and the K program inputs "
               "x̃^k_i (`Programs.GenX.xin`) obeys the master theorem at every degree, with limit row map "
               "(Z, x̃*(Z)), x̃*_k = σ_k φ_k(m*_(<k); Z^(<k)) (`Programs.NoRank.inRow`): TP3's every-program-vector "
               "form for every G-var and every input x̃^k (a vector that only feeds a moment needs a use to be "
               "covered). So for jointly pseudo-Lipschitz programs (products of unbounded G-vars "
               "included) the master theorem at every degree is exactly MomBdd, with no `RankStableG` (for mean-square "
               "stable programs that are not jointly pseudo-Lipschitz see `netsor_moment_stable_all_degrees`). "
               "Proof: the frozen program (moments replaced by m*, `Programs.GenX.phiFrozen`) is moment "
               "free, hence rank stable, and obeys the master theorem at every degree with the same limit row map "
               "(`Programs.GenX.thetaStar_frozen`); by induction over instructions the executed G-vars stay o(1) close "
               "to the frozen ones in mean square (`Programs.Stab.gvars_msClose`): a jointly pseudo-Lipschitz "
               "difference h(m; G'_i) - h(m*; G_i) is controlled on rows of norm <= R by |m - m*| and the row distance "
               "and on the other rows by the tails of both arrays, which MomBdd and the frozen master theorem make "
               "tight (`Programs.NoRank.msToZero_jointPL`, `cvp_avg_jointPL`); so the moments converge and the inputs "
               "stay close. Degree 1 transfers (`Programs.Stab.avg_limit_transfer`) and degree p follows from tight "
               "tails (`Programs.StableDeg.convDeg_of_weakTailUI`). For (3), f(u, x̃(m; u)) is jointly pseudo-Lipschitz "
               "in (m, u), so `cvp_avg_jointPL` moves m to m* and (1) gives the limit of the pseudo-Lipschitz "
               "f(u, x̃(m*; u)). The converse (the ⇒ half of (1), the elementary one): the "
               "degree-q test |u|^(q+1) has a converging, hence bounded, average. Gaussian weights, square matrices, in probability, no rate."),
    terms=(),
    lean_identity="""
∀ {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) (K : ℕ),
  Programs.GenX.JointPL φ → Programs.GenX.JointPL ψ →
  ((∀ p : ℕ, Programs.StableDeg.ConvDeg p
      (fun n Ws => Programs.GenX.gvarsT mat tr (Programs.GenX.xM σ φ ψ) n K Ws)
      (Programs.GenX.zG mat tr σ φ K (Programs.GenX.thetaStarG mat tr σ φ ψ K K)))
    ↔ Programs.NoRank.MomBdd (fun n Ws => Programs.GenX.gvarsT mat tr (Programs.GenX.xM σ φ ψ) n K Ws)) ∧
  (Programs.NoRank.MomBdd (fun n Ws => Programs.GenX.gvarsT mat tr (Programs.GenX.xM σ φ ψ) n K Ws) →
    ∀ b ≤ K, Programs.CvP (fun n => Programs.matsLaw M n)
      (fun n Ws => Programs.GenX.momF ψ (Programs.GenX.gvarsT mat tr (Programs.GenX.xM σ φ ψ) n K Ws) b)
      (Programs.GenX.momStar mat tr σ φ ψ K b)) ∧
  (Programs.NoRank.MomBdd (fun n Ws => Programs.GenX.gvarsT mat tr (Programs.GenX.xM σ φ ψ) n K Ws) →
    ∀ p : ℕ, Programs.StableDeg.ConvDeg p
      (fun n Ws i => (Fin.append (Programs.GenX.gvarsT mat tr (Programs.GenX.xM σ φ ψ) n K Ws i)
        (fun k : Fin K => Programs.GenX.xin (Programs.GenX.xM σ φ ψ)
          (Programs.GenX.gvarsT mat tr (Programs.GenX.xM σ φ ψ) n K Ws) k i) : Fin (K + K) → ℝ))
      (fun ξ => Fin.append (Programs.GenX.zG mat tr σ φ K (Programs.GenX.thetaStarG mat tr σ φ ψ K K) ξ)
        (Programs.NoRank.inRow σ φ (fun b : Fin K => Programs.GenX.momStar mat tr σ φ ψ K b)
          (Programs.GenX.zG mat tr σ φ K (Programs.GenX.thetaStarG mat tr σ φ ψ K K) ξ))))
""",
)

# Ẑ_j and x̃*_a of the limit row ξ (`Programs.GenX.zHat`, `xStar`)
_ZHAT = {j: f"Programs.GenX.zHat mat tr σ φ ψ K {j} ξ" for j in ("i", "j", "k", "t")} | {
    "tp": "Programs.GenX.zHat mat tr σ φ ψ K t' ξ"}
_XSTAR = {a: f"Programs.GenX.xStar mat tr σ ψ (φ := φ) K {a} ξ" for a in ("k", "t")}

NETSOR_MOMENT_MASTER_JOINTPL = Claim(
    name="netsor_moment_master_joint_pl",
    used_by=("tp.gaussian.GaussianMatrix._apply_unit (Ẑ sampled with covariance hat_covariance x the inputs' Gram "
             "matrix, conditioned only on its own family) and tp.gaussian.GaussianMatrix._zdot (Ż = zdot_coefficient "
             "x the inputs of the opposite family weighted by the regression of x on that family's Ẑ): the TP "
             "calculator's Gaussian-matrix limit, for square matrices (W^T's factor rho = n_out/n_in = 1), Gaussian "
             "weights and jointly pseudo-Lipschitz programs, with no rank hypothesis; rectangular factors, "
             "non-pseudo-Lipschitz classes and the Z-dot control variates stay unbridged (tp/claim_bridge.py "
             "NOT_BRIDGED). Also closes the `MomBdd` gap of `netsor_moment_master_moments` and "
             "`netsor_moment_master_rank_opp`"),
    statement=(_PROGRAM + " Hypotheses: φ, ψ jointly pseudo-Lipschitz; NO rank, pivot, orientation or nondegeneracy "
               "hypothesis; deterministic (no) initial data. (1) The executed G-vars have bounded empirical moments of "
               "every order (MomBdd). Hence (2) ∀ p, ConvDeg p: every pseudo-Lipschitz average of degree p converges in "
               "probability to its limit under the limit row map, and (3) every moment m_b, b <= K, converges in "
               "probability to m*_b. The limit row map is Yang's Z (TP4 Def 7.3, `netsor_zdot_identification`): (4) "
               "Cov(Ẑ_i, Ẑ_j) = hat_covariance [same class] E x̃^i x̃^j (Ẑ = `Programs.GenX.zHat`, linear in ξ), and (5) "
               "for every a solving the normal equations of the regression of x̃^k on the opposite class's earlier Ẑ_t "
               "(Σ_t' a_t' E Ẑ_t Ẑ_t' = E Ẑ_t x̃^k), Z_k = Ẑ_k + zdot_coefficient Σ_t a_t x̃^t at every row (both "
               "constants 1). This is the square, in-probability case (G-var tests and moments) of TP4 Thm "
               "7.4 / TP3 `thm:PLNetsorT+MasterTheoremNoRS`, at every degree. `Programs.ClipMom.momBdd_of_clippable` "
               "applies Markov to the shared moment tables, giving `Programs.Outer.momBdd_xO` for the "
               "interleaved program at horizon 2K. At every draw, "
               "`Programs.Outer.gvarsT_embed` identifies column b with outer column 2b+1. Projecting to the odd "
               "columns can only decrease the row norm, giving (1) (`Programs.NoRank.netsor_moment_mom_bdd_jointPL`), and "
               "`Programs.NoRank.master_of_momBdd` gives (2) and (3); (4) and (5) are "
               "`Programs.GenX.zdot_identification` (with (4) turning the regression's Gram into the inputs'). Gaussian "
               "initial vectors: `netsor_initial_vectors`; random initial scalars: `netsor_moment_random_scalars`. "
               "For both together and continuous parameter-only moments (A3(1)), see `master_initial_in_probability`. "
               "Gaussian weights, square matrices, in probability, no rate."),
    terms=(),
    constants=(("hat_covariance", F(1)), ("zdot_coefficient", F(1))),
    lean_identity=f"""
∀ {{M : ℕ}} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) (K : ℕ),
  Programs.GenX.JointPL φ → Programs.GenX.JointPL ψ →
  Programs.NoRank.MomBdd (fun n Ws => Programs.GenX.gvarsT mat tr (Programs.GenX.xM σ φ ψ) n K Ws) ∧
  (∀ p : ℕ, Programs.StableDeg.ConvDeg p
      (fun n Ws => Programs.GenX.gvarsT mat tr (Programs.GenX.xM σ φ ψ) n K Ws)
      (Programs.GenX.zG mat tr σ φ K (Programs.GenX.thetaStarG mat tr σ φ ψ K K))) ∧
  (∀ b ≤ K, Programs.CvP (fun n => Programs.matsLaw M n)
      (fun n Ws => Programs.GenX.momF ψ (Programs.GenX.gvarsT mat tr (Programs.GenX.xM σ φ ψ) n K Ws) b)
      (Programs.GenX.momStar mat tr σ φ ψ K b)) ∧
  (∀ i j : ℕ, i < K → j < K → ∫ ξ, {_ZHAT['i']} * {_ZHAT['j']} ∂(Programs.stdPi K)
      = if Programs.cls mat tr i = Programs.cls mat tr j then
          {{k_hat_covariance}} * Programs.GenX.gramG mat tr σ φ K (Programs.GenX.thetaStarG mat tr σ φ ψ K K) i j
        else 0) ∧
  ∀ k (hk : k < K) (a : ℕ → ℝ),
    (∀ t < k, Programs.cls mat tr t = Programs.oppClass mat tr k →
      ∑ t' : Fin k, (if Programs.cls mat tr t' = Programs.oppClass mat tr k then
          a t' * (∫ ξ, {_ZHAT['t']} * {_ZHAT['tp']} ∂(Programs.stdPi K)) else 0)
        = ∫ ξ, {_ZHAT['t']} * {_XSTAR['k']} ∂(Programs.stdPi K)) →
    ∀ ξ, Programs.GenX.zG mat tr σ φ K (Programs.GenX.thetaStarG mat tr σ φ ψ K K) ξ ⟨k, hk⟩
      = {_ZHAT['k']} + {{k_zdot_coefficient}} * ∑ t : Fin k,
          if Programs.cls mat tr t = Programs.oppClass mat tr k then a t * {_XSTAR['t']} else 0
""",
)

NETSOR_MOMENT_MASTER_RANK_OPP = Claim(
    name="netsor_moment_master_rank_opp",
    used_by=("the NETSOR⊤+ master theorem at every degree with rank stability required only where a later use of the "
             "opposite orientation reads the Gram-Schmidt directions: every program using each matrix in one "
             "orientation (matrix reuse, "
             "inputs reading moments, rank-unstable uses), every rank-stable program, and the mixed cases"),
    statement=(_PROGRAM + " `Programs.NoRank.RankStableOpp … K`: every use u that is followed (before K) by a use j of "
               "the same matrix with the OPPOSITE orientation (tr u ≠ tr j), and whose limit pivot is zero, has a zero "
               "empirical pivot with probability -> 1. Uses that no later opposite use reads are unconstrained: their "
               "empirical pivots may stay nonzero while the limit pivot is zero (rank instability), e.g. x̃^u = x̃^s + "
               "m v with m -> 0 a moment. (1) `RankStableG` (the hypothesis of `netsor_moment_master_theorem`) implies "
               "it. (2) Programs in which every matrix is used in one orientation only before K (no transposes, or a "
               "matrix only ever transposed) satisfy it vacuously. (3) With φ, ψ jointly "
               "pseudo-Lipschitz it implies MomBdd. (4) Hence every degree and every moment converge "
               "(`netsor_moment_master_moments`). Proof of (3), strong induction over the columns: the 2r-th moment of "
               "g^k is bounded by ⟨x̃^k, x̃^k⟩_n and the moments of the opposite-class Gram-Schmidt directions "
               "(`Programs.StableDeg.gvar_mom_bdd`, exact resampling); a direction's moments by its class's inputs' "
               "moments and inverse empirical pivots (`Programs.StableDeg.gsDir_mom_bdd`, 0⁻¹ = 0); every pivot read "
               "this way belongs to a use followed by the opposite use k, so it is zero with probability -> 1 when "
               "its limit is zero, and otherwise converges to its positive limit (the empirical Gram matrix of the "
               "prefix converges by the frozen comparison of `netsor_moment_master_moments`, then "
               "`Programs.cholRec_cvp_deg`). For a zero-limit pivot read by a later opposite use, "
               "`mixed_growth_rate` covers the single-pivot admission case and `local_joint_lip_rate` covers "
               "locally Lipschitz gates. A normalized vanishing residual can still be spiky, so these "
               "results do not imply a termwise bound. "
               "`netsor_moment_factor_rewrite` moves a single moment factor past its matrix use, which helps only when "
               "the rewritten program has bounded moments (e.g. satisfies `RankStableOpp`)."),
    terms=(),
    lean_identity="""
∀ {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) (K : ℕ),
  (Programs.GenX.RankStableG mat tr σ φ ψ K → Programs.NoRank.RankStableOpp mat tr σ φ ψ K) ∧
  ((∀ u j, u < j → j < K → mat u = mat j → tr u = tr j) → Programs.NoRank.RankStableOpp mat tr σ φ ψ K) ∧
  (Programs.GenX.JointPL φ → Programs.GenX.JointPL ψ → Programs.NoRank.RankStableOpp mat tr σ φ ψ K →
    Programs.NoRank.MomBdd (fun n Ws => Programs.GenX.gvarsT mat tr (Programs.GenX.xM σ φ ψ) n K Ws)) ∧
  (Programs.GenX.JointPL φ → Programs.GenX.JointPL ψ → Programs.NoRank.RankStableOpp mat tr σ φ ψ K →
    (∀ p : ℕ, Programs.StableDeg.ConvDeg p
      (fun n Ws => Programs.GenX.gvarsT mat tr (Programs.GenX.xM σ φ ψ) n K Ws)
      (Programs.GenX.zG mat tr σ φ K (Programs.GenX.thetaStarG mat tr σ φ ψ K K))) ∧
    ∀ b ≤ K, Programs.CvP (fun n => Programs.matsLaw M n)
      (fun n Ws => Programs.GenX.momF ψ (Programs.GenX.gvarsT mat tr (Programs.GenX.xM σ φ ψ) n K Ws) b)
      (Programs.GenX.momStar mat tr σ φ ψ K b))
""",
)

NETSOR_MOMENT_RANK_UNSTABLE_WITNESS = Claim(
    name="netsor_moment_rank_unstable_witness",
    used_by=("showing that `netsor_moment_master_rank_opp` reaches programs `netsor_moment_master_theorem` excludes"),
    statement=("A rank-unstable program with a transpose (`Programs.GenX.NoRankWitness`): one matrix (M = 1), σ ≡ 1, "
               "K = 4; use 0 is TRANSPOSED with input 1 (g^0 = Wᵀ 1/√n), uses 1, 2, 3 are forward with inputs g^0, "
               "g^0 + m_1 (g^0)² and g^0, with the moment m_1 = (1/n) Σ_i g^0_i (so the limit of g^1 carries a nonzero "
               "Ż term, and the input of use 2 is a moment times a product of two unbounded G-vars). (1) φ, ψ are "
               "jointly pseudo-Lipschitz. (2) The limit pivot of use 2 is zero (m*_1 = E Z^0 = 0, so the limit inputs of "
               "uses 1 and 2 coincide), while its empirical pivot is nonzero with probability 1 at every n >= 2 (it "
               "vanishes only on the null sets Σ_ij W_ij = 0, g^0_0 = 0, g^0_1 = 0, g^0_0 = g^0_1 of the Gaussian "
               "law); so `RankStableG … 4` FAILS and `netsor_moment_master_theorem` does not apply. (3) "
               "`RankStableOpp … 4` holds (only use 0 is followed by an opposite use; its limit pivot is 1), so every "
               "degree and every moment converge (`netsor_moment_master_rank_opp`). With use 3 transposed instead see "
               "`netsor_moment_joint_pl_witness`."),
    terms=(),
    lean_identity="""
Programs.GenX.JointPL Programs.GenX.NoRankWitness.wPhi ∧ Programs.GenX.JointPL Programs.GenX.NoRankWitness.wPsi ∧
  ¬ Programs.GenX.RankStableG Programs.GenX.NoRankWitness.wMat (Programs.GenX.NoRankWitness.wTr false)
      Programs.GenX.NoRankWitness.wSig Programs.GenX.NoRankWitness.wPhi Programs.GenX.NoRankWitness.wPsi 4 ∧
  ((∀ p : ℕ, Programs.StableDeg.ConvDeg p
      (fun n Ws => Programs.GenX.gvarsT Programs.GenX.NoRankWitness.wMat (Programs.GenX.NoRankWitness.wTr false)
        (Programs.GenX.xM Programs.GenX.NoRankWitness.wSig Programs.GenX.NoRankWitness.wPhi
          Programs.GenX.NoRankWitness.wPsi) n 4 Ws)
      (Programs.GenX.zG Programs.GenX.NoRankWitness.wMat (Programs.GenX.NoRankWitness.wTr false)
        Programs.GenX.NoRankWitness.wSig Programs.GenX.NoRankWitness.wPhi 4
        (Programs.GenX.thetaStarG Programs.GenX.NoRankWitness.wMat (Programs.GenX.NoRankWitness.wTr false)
          Programs.GenX.NoRankWitness.wSig Programs.GenX.NoRankWitness.wPhi Programs.GenX.NoRankWitness.wPsi 4 4))) ∧
    ∀ b ≤ 4, Programs.CvP (fun n => Programs.matsLaw 1 n)
      (fun n Ws => Programs.GenX.momF Programs.GenX.NoRankWitness.wPsi
        (Programs.GenX.gvarsT Programs.GenX.NoRankWitness.wMat (Programs.GenX.NoRankWitness.wTr false)
          (Programs.GenX.xM Programs.GenX.NoRankWitness.wSig Programs.GenX.NoRankWitness.wPhi
            Programs.GenX.NoRankWitness.wPsi) n 4 Ws) b)
      (Programs.GenX.momStar Programs.GenX.NoRankWitness.wMat (Programs.GenX.NoRankWitness.wTr false)
        Programs.GenX.NoRankWitness.wSig Programs.GenX.NoRankWitness.wPhi Programs.GenX.NoRankWitness.wPsi 4 b))
""",
)

_W = "Programs.GenX.NoRankWitness."
_WP = f"{_W}wMat ({_W}wTr true) {_W}wSig {_W}wPhi {_W}wPsi"
_WG = f"Programs.GenX.gvarsT {_W}wMat ({_W}wTr true) (Programs.GenX.xM {_W}wSig {_W}wPhi {_W}wPsi) n 4 Ws"

NETSOR_MOMENT_JOINT_PL_WITNESS = Claim(
    name="netsor_moment_joint_pl_witness",
    used_by=("showing that `netsor_moment_master_joint_pl` (the limit the TP calculator's Gaussian-matrix rules "
             "read) reaches programs with a nonzero Ż term outside `RankStableOpp`, hence outside "
             "`netsor_moment_master_rank_opp`, `netsor_moment_master_theorem` and `netsor_moment_master_rate`. No "
             "rule reads it"),
    statement=("The program of `netsor_moment_rank_unstable_witness` with use 3 TRANSPOSED "
               "(`Programs.GenX.NoRankWitness.wTr true`): use 2 (input g^0 + m_1 (g^0)², zero limit pivot, empirical "
               "pivot nonzero with probability 1 at every n >= 2) is now followed by a use of the opposite "
               "orientation. (1) φ, ψ are jointly pseudo-Lipschitz. (2) `RankStableOpp … 4` FAILS, and so do `RankStableG` "
               "and `Rate.RankStableI I` for every rate ideal I (`ProbRate`, `SummableRate`, …: `RankStableI I` "
               "implies `RankStableG`), so none of `netsor_moment_master_rank_opp`, `netsor_moment_master_theorem` "
               "and `netsor_moment_master_rate` applies. (3) The G-vars have bounded moments, and every degree and "
               "every moment converge (`netsor_moment_master_joint_pl`)."),
    terms=(),
    lean_identity=f"""
Programs.GenX.JointPL {_W}wPhi ∧ Programs.GenX.JointPL {_W}wPsi ∧
  ¬ Programs.NoRank.RankStableOpp {_WP} 4 ∧ ¬ Programs.GenX.RankStableG {_WP} 4 ∧
  (∀ I : (ℕ → ENNReal) → Prop, Rate.RateIdeal I 2 → ¬ Rate.RankStableI I {_WP} 4) ∧
  Programs.NoRank.MomBdd (fun n Ws => {_WG}) ∧
  (∀ p : ℕ, Programs.StableDeg.ConvDeg p (fun n Ws => {_WG})
    (Programs.GenX.zG {_W}wMat ({_W}wTr true) {_W}wSig {_W}wPhi 4 (Programs.GenX.thetaStarG {_WP} 4 4))) ∧
  ∀ b ≤ 4, Programs.CvP (fun n => Programs.matsLaw 1 n) (fun n Ws => Programs.GenX.momF {_W}wPsi ({_WG}) b)
    (Programs.GenX.momStar {_WP} 4 b)
""",
)

NETSOR_MOMENT_STABLE_ALL_DEGREES = Claim(
    name="netsor_moment_stable_all_degrees",
    used_by=("the mean-square stable (frozen-moment) route of `netsor_moment_master_stable` at every degree given "
             "MomBdd (so with one orientation per matrix), for "
             "nonlinearities that are not jointly pseudo-Lipschitz (moment-continuous coefficients)"),
    statement=(_PROGRAM + " (1) Every matrix used in one orientation only before K, ANY measurable input map X "
               "(moments, outer events): if every input's mean square ms(x̃^k), k < K, is bounded in probability then "
               "MomBdd holds for the executed G-vars, with no pivot or rank hypothesis (exact resampling: with no "
               "earlier use of the opposite class the new G-var is Σ_s L_ks a_s with a_s = e_s or 0 and Σ_s L_ks² <= "
               "ms(x̃^k); `netsor_moment_master_zdot` (a), (c)). (2) Under the "
               "hypotheses of `netsor_moment_master_stable` (φ_k mean-square stable at m*, `Programs.GenX.MsStab`; ψ_b "
               "with stable averages, `Programs.GenX.AvgStab`) MomBdd gives every degree. (3) Under the same "
               "hypotheses, one orientation per matrix and xM measurable, every degree holds (the inputs' mean squares "
               "are bounded because they are close to the frozen program's)."),
    terms=(),
    lean_identity="""
(∀ {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (X : Programs.GenX.InMap) (K : ℕ), Programs.GenX.Meas X →
  (∀ u j, u < j → j < K → mat u = mat j → tr u = tr j) →
  (∀ k < K, Programs.Stab.BddInProb (fun n Ws =>
    Programs.Stab.ms (Programs.GenX.xin X (Programs.GenX.gvarsT mat tr X n k Ws) k))) →
  Programs.NoRank.MomBdd (fun n Ws => Programs.GenX.gvarsT mat tr X n K Ws)) ∧
(∀ {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) (K : ℕ),
  (∀ k < K, Programs.GenX.MsStab (φ k) (fun c : Fin k => Programs.GenX.momStar mat tr σ φ ψ K c)) →
  (∀ b ≤ K, Programs.GenX.AvgStab (ψ b) (fun c : Fin b => Programs.GenX.momStar mat tr σ φ ψ K c)) →
  Programs.NoRank.MomBdd (fun n Ws => Programs.GenX.gvarsT mat tr (Programs.GenX.xM σ φ ψ) n K Ws) →
  ∀ p : ℕ, Programs.StableDeg.ConvDeg p (fun n Ws => Programs.GenX.gvarsT mat tr (Programs.GenX.xM σ φ ψ) n K Ws)
    (Programs.GenX.zG mat tr σ φ K (Programs.GenX.thetaStarG mat tr σ φ ψ K K))) ∧
(∀ {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) (K : ℕ),
  (∀ k < K, Programs.GenX.MsStab (φ k) (fun c : Fin k => Programs.GenX.momStar mat tr σ φ ψ K c)) →
  (∀ b ≤ K, Programs.GenX.AvgStab (ψ b) (fun c : Fin b => Programs.GenX.momStar mat tr σ φ ψ K c)) →
  Programs.GenX.Meas (Programs.GenX.xM σ φ ψ) →
  (∀ u j, u < j → j < K → mat u = mat j → tr u = tr j) →
  ∀ p : ℕ, Programs.StableDeg.ConvDeg p (fun n Ws => Programs.GenX.gvarsT mat tr (Programs.GenX.xM σ φ ψ) n K Ws)
    (Programs.GenX.zG mat tr σ φ K (Programs.GenX.thetaStarG mat tr σ φ ψ K K)))
""",
)

NETSOR_MOMENT_FACTOR_REWRITE = Claim(
    name="netsor_moment_factor_rewrite",
    used_by=("programs outside `RankStableOpp` whose rank-unstable input is a moment coefficient times a jointly "
             "pseudo-Lipschitz vector, e.g. a backward input ℓ'(f) v act'(h) through Wᵀ with ℓ'(f*) = 0 followed by "
             "W forward again: factoring ℓ'(f) out gives the input v act'(h), whose limit pivot need not vanish; "
             "applies whenever the rewritten program has bounded moments, e.g. satisfies `RankStableOpp` (a sum of "
             "several moment-weighted terms, as in later SGD steps, is not covered)"),
    statement=(_PROGRAM + " Factor a moment coefficient out of one use u: if σ_u φ_u(m; v) = c(m_(<u)) ω_u(m; v) for "
               "all m, v, let P' have σ'_u = 1, φ'_u = ω_u, and every later φ'_j, ψ'_b read the row with coordinate "
               "u multiplied by c(m_(<u)) (`Programs.NoRank.rewritePhi`, `rewritePsi`, `scaleAt`). (1) Exact, every "
               "n and every draw: the moments of P and P' agree, every G-var except column u agrees, and column u of "
               "P is c(m_(<u)) times column u of P' (W(c ω) = c W ω for `Ops.linear` and `Ops.linearT`). (2) If φ, "
               "ψ are jointly pseudo-Lipschitz, c is pseudo-Lipschitz, and P' has bounded moments (MomBdd at "
               "horizon K; e.g. P' satisfies `RankStableOpp`, `netsor_moment_master_rank_opp`), then P converges at "
               "every degree and every moment converges (MomBdd passes from P' to P since |row of P| <= (1 + "
               "|c(m)|) |row of P'| with the moments bounded in probability; then `netsor_moment_master_moments`). One factor per rewrite; a sum of several "
               "moment-weighted terms (Taylor forms of several steps) is not covered."),
    terms=(),
    lean_identity="""
∀ {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ ψ ω : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)
  (u : ℕ) (c : (Fin u → ℝ) → ℝ), (∀ m v, σ u * φ u m v = c m * ω u m v) →
  (∀ (n K : ℕ) (Ws : Programs.Idx M n → ℝ),
    (∀ b ≤ K, Programs.GenX.momF (Programs.NoRank.rewritePsi u c ψ)
        (Programs.GenX.gvarsT mat tr (Programs.GenX.xM (Function.update σ u 1) (Programs.NoRank.rewritePhi u c ω φ)
          (Programs.NoRank.rewritePsi u c ψ)) n K Ws) b
      = Programs.GenX.momF ψ (Programs.GenX.gvarsT mat tr (Programs.GenX.xM σ φ ψ) n K Ws) b) ∧
    (∀ (i : Fin n) (s : Fin K), (s : ℕ) ≠ u → Programs.GenX.gvarsT mat tr (Programs.GenX.xM σ φ ψ) n K Ws i s
      = Programs.GenX.gvarsT mat tr (Programs.GenX.xM (Function.update σ u 1) (Programs.NoRank.rewritePhi u c ω φ)
          (Programs.NoRank.rewritePsi u c ψ)) n K Ws i s) ∧
    ∀ (i : Fin n) (s : Fin K), (s : ℕ) = u → Programs.GenX.gvarsT mat tr (Programs.GenX.xM σ φ ψ) n K Ws i s
      = c (fun b : Fin u => Programs.GenX.momF ψ (Programs.GenX.gvarsT mat tr (Programs.GenX.xM σ φ ψ) n K Ws) b) *
        Programs.GenX.gvarsT mat tr (Programs.GenX.xM (Function.update σ u 1) (Programs.NoRank.rewritePhi u c ω φ)
          (Programs.NoRank.rewritePsi u c ψ)) n K Ws i s) ∧
  (∀ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz c L p → Programs.GenX.JointPL φ → Programs.GenX.JointPL ψ →
    ∀ K : ℕ, Programs.NoRank.MomBdd (fun n Ws => Programs.GenX.gvarsT mat tr
      (Programs.GenX.xM (Function.update σ u 1) (Programs.NoRank.rewritePhi u c ω φ)
        (Programs.NoRank.rewritePsi u c ψ)) n K Ws) →
    (∀ q : ℕ, Programs.StableDeg.ConvDeg q
      (fun n Ws => Programs.GenX.gvarsT mat tr (Programs.GenX.xM σ φ ψ) n K Ws)
      (Programs.GenX.zG mat tr σ φ K (Programs.GenX.thetaStarG mat tr σ φ ψ K K))) ∧
    ∀ b ≤ K, Programs.CvP (fun n => Programs.matsLaw M n)
      (fun n Ws => Programs.GenX.momF ψ (Programs.GenX.gvarsT mat tr (Programs.GenX.xM σ φ ψ) n K Ws) b)
      (Programs.GenX.momStar mat tr σ φ ψ K b))
""",
)

NETSOR_MLP_SGD_STEP_ALL_DEGREES = Claim(
    name="netsor_mlp_sgd_step_all_degrees",
    used_by=("one μP SGD step of an MLP with an n x n hidden matrix at every test degree, with no pivot hypothesis; "
             "upgrades `netsor_mlp_sgd_step_limit_free` (degree 1, act' bounded)"),
    statement=("The program of `netsor_mlp_sgd_step_limit` (one μP SGD step of x ↦ ⟨v, act(W act(U x)/√n)⟩_n, "
               "`Programs.GenX.mlpMat`, `mlpTr`, `mlpPhi`, `mlpPsi`, σ ≡ 1, K = 7: W forward (use 3), Wᵀ on δh2 = "
               "ℓ'(f) v act'(h2) (use 5), W forward again (use 6)). Hypotheses: act, act' (`dact`) and ℓ' (`dl`) "
               "Lipschitz (`dact` any Lipschitz function, act' for the SGD reading). NOT assumed: act' bounded, act ≢ 0, "
               "act' ≢ 0, ℓ'(0) ≠ 0; so ℓ'(f*) = 0 is included, where use 5 has a zero limit pivot while ℓ'(f) ≠ 0 at "
               "finite width is possible (not formalized: that the empirical pivot is then nonzero). Then "
               "every pseudo-Lipschitz average of every degree of the seven G-vars and every moment (the output after "
               "the step f' = m7) converge in probability to the limit row map values. Proof: factor ℓ'(m4) out of use "
               "5 (`netsor_moment_factor_rewrite`); in the rewritten program only uses 3 and 5 precede an opposite use, "
               "and a zero limit pivot there forces act ≡ 0 (use 3) or act'(L*_33 t) = 0 for all t (use 5; act, act' "
               "continuous, Gaussian of full support), which makes the executed input exactly 0 at every width; so "
               "`RankStableOpp` holds and `netsor_moment_master_rank_opp` applies. One step: later steps add sums of "
               "moment-weighted terms, which the single-factor rewrite does not cover."),
    terms=(),
    lean_identity="""
∀ (act dact dl : ℝ → ℝ) (ρ s η : ℝ), Programs.GenX.Lip act → Programs.GenX.Lip dact → Programs.GenX.Lip dl →
  (∀ p : ℕ, Programs.StableDeg.ConvDeg p (fun n Ws => Programs.GenX.gvarsT Programs.GenX.mlpMat Programs.GenX.mlpTr
      (Programs.GenX.xM (fun _ => 1) (Programs.GenX.mlpPhi act dact dl ρ s η) (Programs.GenX.mlpPsi act dact dl ρ s η))
      n 7 Ws)
    (Programs.GenX.zG Programs.GenX.mlpMat Programs.GenX.mlpTr (fun _ => 1) (Programs.GenX.mlpPhi act dact dl ρ s η) 7
      (Programs.GenX.thetaStarG Programs.GenX.mlpMat Programs.GenX.mlpTr (fun _ => 1)
        (Programs.GenX.mlpPhi act dact dl ρ s η) (Programs.GenX.mlpPsi act dact dl ρ s η) 7 7))) ∧
  ∀ b ≤ 7, Programs.CvP (fun n => Programs.matsLaw 5 n)
    (fun n Ws => Programs.GenX.momF (Programs.GenX.mlpPsi act dact dl ρ s η)
      (Programs.GenX.gvarsT Programs.GenX.mlpMat Programs.GenX.mlpTr
        (Programs.GenX.xM (fun _ => 1) (Programs.GenX.mlpPhi act dact dl ρ s η) (Programs.GenX.mlpPsi act dact dl ρ s η))
        n 7 Ws) b)
    (Programs.GenX.momStar Programs.GenX.mlpMat Programs.GenX.mlpTr (fun _ => 1)
      (Programs.GenX.mlpPhi act dact dl ρ s η) (Programs.GenX.mlpPsi act dact dl ρ s η) 7 b)
""",
)

NETSOR_MOMENT_MASTER_ZDOT = Claim(
    name="netsor_moment_master_zdot",
    used_by=("the remaining open hypothesis for programs with transposes (sufficient, not shown necessary): ZdotMom ⇒ MomBdd; it holds "
             "under `RankStableOpp`; open when a zero-limit-pivot use with a nonzero empirical pivot, or a later use "
             "of its class, is read by a later opposite use"),
    statement=(_PROGRAM + " Exact split at every width, zero pivots included: g^k = Σ_{s <= k} L_ks a_s + "
               "Σ_{t < k, cls t = opp k} ⟨a_t, x̃^k⟩_n q_t, with a_s the executed answers (resampled, so of the law "
               "of the fresh Gaussian columns) and q_t the ⟨·,·⟩_n-unit Gram-Schmidt directions; the first sum has "
               "bounded moments once ⟨x̃^k, x̃^k⟩_n does (L_ks² <= ⟨x̃^k, x̃^k⟩_n), so only the Ż terms ⟨a_t, x̃^k⟩_n q_t "
               "matter. `Programs.NoRank.ZdotMom mat tr X K`: every moment of every Ż term of the stage-K executed "
               "program is bounded in probability. (a) Any measurable input map X: bounded input mean squares "
               "ms(x̃^k), k < K, and ZdotMom give MomBdd. (b) Bounded input mean squares and bounded moments of the "
               "opposite-class directions (the hypotheses of `Programs.StableDeg.gvar_mom_bdd`) give ZdotMom "
               "(|⟨a_t, x̃^k⟩_n|² <= ⟨a_t, a_t⟩_n ⟨x̃^k, x̃^k⟩_n). (c) One orientation per matrix gives ZdotMom "
               "(no Ż terms). (d) For jointly pseudo-Lipschitz φ, ψ, ZdotMom at horizon K gives every degree and "
               "every moment: it passes to every earlier stage (answer columns and inputs are stage-invariant), so "
               "the stage-k input mean squares are bounded by `netsor_moment_master_moments` and (a) applies "
               "inductively. (e) `RankStableOpp` gives ZdotMom (through the direction bounds of (b)). Where those "
               "bounds fail (a spiky normalised vanishing residual q_t) ZdotMom is not implied: it is observed "
               "numerically in one spike program with pseudo-Lipschitz maps (`tests/test_claims_no_rank.py`), and "
               "refuted for kernels that are not pseudo-Lipschitz on vectors whose support fraction vanishes with n "
               "where the engine states rank stability instead (`assumptions.RANK_STABLE_LIMIT`). "
               "`all_degree_reduction` characterizes boundedness of the total correction, not its terms. "
               "`local_joint_pl_rate` and `local_joint_lip_rate` give sufficient conditions for this sum form."),
    terms=(),
    lean_identity="""
∀ {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (K : ℕ),
  (∀ X : Programs.GenX.InMap, Programs.GenX.Meas X →
    (∀ k < K, Programs.Stab.BddInProb (fun n Ws =>
      Programs.Stab.ms (Programs.GenX.xin X (Programs.GenX.gvarsT mat tr X n k Ws) k))) →
    Programs.NoRank.ZdotMom mat tr X K →
    Programs.NoRank.MomBdd (fun n Ws => Programs.GenX.gvarsT mat tr X n K Ws)) ∧
  (∀ X : Programs.GenX.InMap, Programs.GenX.Meas X →
    (∀ k < K, Programs.Stab.BddInProb (fun n Ws =>
      Programs.Stab.ms (Programs.GenX.xin X (Programs.GenX.gvarsT mat tr X n k Ws) k))) →
    (∀ k < K, ∀ t < k, Programs.cls mat tr t = Programs.oppClass mat tr k → ∀ r : ℕ,
      Programs.Stab.BddInProb (fun n Ws => Programs.StableDeg.mom (2 * r)
        (Programs.gsDir (Programs.cls mat tr) (Programs.GenX.xin X (Programs.GenX.gvarsT mat tr X n K Ws)) t))) →
    Programs.NoRank.ZdotMom mat tr X K) ∧
  (∀ X : Programs.GenX.InMap, (∀ u j, u < j → j < K → mat u = mat j → tr u = tr j) →
    Programs.NoRank.ZdotMom mat tr X K) ∧
  (∀ (σ : ℕ → ℝ) (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ),
    Programs.GenX.JointPL φ → Programs.GenX.JointPL ψ →
    Programs.NoRank.ZdotMom mat tr (Programs.GenX.xM σ φ ψ) K →
    (∀ p : ℕ, Programs.StableDeg.ConvDeg p
      (fun n Ws => Programs.GenX.gvarsT mat tr (Programs.GenX.xM σ φ ψ) n K Ws)
      (Programs.GenX.zG mat tr σ φ K (Programs.GenX.thetaStarG mat tr σ φ ψ K K))) ∧
    ∀ b ≤ K, Programs.CvP (fun n => Programs.matsLaw M n)
      (fun n Ws => Programs.GenX.momF ψ (Programs.GenX.gvarsT mat tr (Programs.GenX.xM σ φ ψ) n K Ws) b)
      (Programs.GenX.momStar mat tr σ φ ψ K b)) ∧
  (∀ (σ : ℕ → ℝ) (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ),
    Programs.GenX.JointPL φ → Programs.GenX.JointPL ψ → Programs.NoRank.RankStableOpp mat tr σ φ ψ K →
    Programs.NoRank.ZdotMom mat tr (Programs.GenX.xM σ φ ψ) K)
""",
)

_RS_G = ("Programs.GenX.gvarsT mat tr (Programs.GenX.xM σ (ProgramsAS.atS φ (θ n Ws)) (ProgramsAS.atS ψ (θ n Ws))) "
         "n K Ws")
_RS_P0 = "mat tr σ (ProgramsAS.atS φ θ0) (ProgramsAS.atS ψ θ0) K"
_RS_Z0 = (f"Programs.GenX.zG mat tr σ (ProgramsAS.atS φ θ0) K (Programs.GenX.thetaStarG {_RS_P0} K)")
_RS_THETA = "1 + Programs.eg (fun i : Fin n => W (0, i, i)) 0 / Real.log (n + 2)"

NETSOR_MOMENT_RANDOM_SCALARS = Claim(
    name="netsor_moment_random_scalars",
    used_by=("TP4 Setup 7.2(3)'s random initial scalars in the rank-free master theorem (in probability): scalars "
             "computed from the matrices, e.g. data- or weight-dependent coefficients; complements "
             "`netsor_initial_scalars`; extends `netsor_moment_master_joint_pl` (r = 0). No rule reads it: the TP "
             "calculator's Gaussian-matrix rules read only the r = 0 case"),
    statement=(_PROGRAM + " Here the inputs and moments also read r initial scalars θ_n ∈ ℝ^r, a random vector with "
               "ANY dependence on the matrices: at scalars c the program is `Programs.GenX.xM σ (ProgramsAS.atS φ c) "
               "(ProgramsAS.atS ψ c)` (σ_k φ_k(c; m; g_j), ψ_b(c; m; g_j)), executed at c = θ_n(W). Hypotheses: φ, ψ "
               "jointly pseudo-Lipschitz in (scalars, moments, row) (`ProgramsAS.JointPLS`); no rank hypothesis. "
               "(0) Witness: one scalar used multiplicatively, x̃^k = θ (1 + g^0), m_k = θ (g^0)², is JointPLS, and "
               "θ_n = 1 + W_e₀ / log(n + 2) for the matrix entry e₀ = (0, 0, 0) (0 at n = 0) converges to 1 in "
               "probability and at every n ≥ 1 exceeds any bound B in absolute value, and differs from any given "
               "value, with positive probability (so it is not bounded at any width). "
               "(1) θ_n tight ⇒ the executed G-vars have bounded empirical moments of every order (MomBdd). (2) θ_n "
               "→ θ° in probability (θ° deterministic, no rate; a.s. convergence included) ⇒ at every degree every "
               "pseudo-Lipschitz average converges to its limit under the limit row map of the program at θ°, every "
               "average of a jointly pseudo-Lipschitz h((θ_n, m), row) converges to E h((θ°, m*); Z), and every "
               "moment m_b, b <= K, converges to m*_b of the program at θ°. Proof: (1) "
               "`Programs.NoRank.momBdd_random_scalars`: `VardimReal.uniform_moments_family` supplies the ClipMom "
               "bounds uniformly over a cube of fixed scalars. These bounds, execution "
               "stability in (scalars, matrices) and a grid of mesh 1/n bound the supremum over the cube in "
               "probability; (2) `Programs.NoRank.master_random_scalars`: the executed G-vars stay close to the "
               "frozen program at θ° (`Programs.GenX.frozen_close_upto`, input maps read at θ_n(W)). For A3(1) "
               "continuous parameter-only moments and Gaussian initial vectors, see `master_initial_in_probability` "
               "and `master_initial_ae`. Gaussian weights, square matrices, in probability."),
    terms=(),
    lean_identity=f"""
(ProgramsAS.JointPLS (fun k (c : Fin 1 → ℝ) (_ : Fin k → ℝ) (u : Fin k → ℝ) => c 0 * (1 + Programs.eg u 0)) ∧
  ProgramsAS.JointPLS (fun k (c : Fin 1 → ℝ) (_ : Fin k → ℝ) (u : Fin k → ℝ) => c 0 * Programs.eg u 0 ^ 2) ∧
  Programs.CvP (fun n => Programs.matsLaw 1 n) (fun n (W : Programs.Idx 1 n → ℝ) => {_RS_THETA}) 1 ∧
  (∀ n : ℕ, 1 ≤ n → ∀ B : ℝ, 0 < Programs.matsLaw 1 n {{W : Programs.Idx 1 n → ℝ | B < |{_RS_THETA}|}}) ∧
  ∀ n : ℕ, 1 ≤ n → ∀ c : ℝ, 0 < Programs.matsLaw 1 n {{W : Programs.Idx 1 n → ℝ | {_RS_THETA} ≠ c}}) ∧
∀ {{M r : ℕ}} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
  (φ ψ : (k : ℕ) → (Fin r → ℝ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) (K : ℕ)
  (θ : (n : ℕ) → (Programs.Idx M n → ℝ) → Fin r → ℝ),
  ProgramsAS.JointPLS φ → ProgramsAS.JointPLS ψ →
  (Programs.Tight (fun n => Programs.matsLaw M n) (fun n Ws => ‖θ n Ws‖) →
    Programs.NoRank.MomBdd (fun n Ws => {_RS_G})) ∧
  ∀ θ0 : Fin r → ℝ, (∀ i, Programs.CvP (fun n => Programs.matsLaw M n) (fun n Ws => θ n Ws i) (θ0 i)) →
    (∀ p : ℕ, Programs.StableDeg.ConvDeg p (fun n Ws => {_RS_G}) ({_RS_Z0})) ∧
    (∀ (h : (Fin (r + K) → ℝ) → (Fin K → ℝ) → ℝ) (L : ℝ) (p : ℕ),
      Limits.PseudoLipschitz (fun v : Fin (r + K + K) → ℝ =>
        h (fun b => v (Fin.castAdd K b)) (fun c => v (Fin.natAdd (r + K) c))) L p →
      Programs.CvP (fun n => Programs.matsLaw M n)
        (fun n Ws => (∑ i, h (Fin.append (θ n Ws)
          (fun b => Programs.GenX.momF (ProgramsAS.atS ψ (θ n Ws)) ({_RS_G}) b)) ({_RS_G} i)) / n)
        (∫ ξ, h (Fin.append θ0 (fun b => Programs.GenX.momStar {_RS_P0} b)) ({_RS_Z0} ξ) ∂(Programs.stdPi K))) ∧
    ∀ b ≤ K, Programs.CvP (fun n => Programs.matsLaw M n)
      (fun n Ws => Programs.GenX.momF (ProgramsAS.atS ψ (θ n Ws)) ({_RS_G}) b) (Programs.GenX.momStar {_RS_P0} b)
""",
)

MASTER_INITIAL_IN_PROBABILITY = Claim(
    name="master_initial_in_probability",
    used_by="In-probability form of the TP4 master theorem with initial data. No rule consumes it",
    statement=("For a finite NETSOR⊤⁺ program, each width uses independent square matrices with iid standard "
               "Gaussian entries and iid N(μ, S) initial vector rows independent of the matrices, with positive "
               "semidefinite S. Each matrix use scales by σ_k/√n, and matrix-free slots allow consecutive moments. "
               "Measurable initial scalars may depend on the entire draw. If they converge in probability to "
               "deterministic c₀, every selected moment and every jointly pseudo-Lipschitz test average of the row "
               "and scalars through the terminal moment converges in probability to its population limit at c₀. "
               "Matrix inputs and row-dependent moments are jointly pseudo-Lipschitz of arbitrary degree, and "
               "parameter-only moments may be continuous (TP4 A3(1)). There is no rank hypothesis. The population "
               "limit is TP4 Def 7.3's Z and θ̊ (`master_initial_identification`)."),
    terms=(),
    lean_identity="""
∀ {M d r K : ℕ} (P : Programs.NoRank.Initial.Program M d r) (μ : Fin d → ℝ)
    (S : Matrix (Fin d) (Fin d) ℝ)
    (hφ : ∀ k < K, Programs.NoRank.Initial.Joint (P.input k))
    (hψ : ∀ b ≤ K, Programs.NoRank.Initial.Joint (P.ψ b) ∨ Programs.NoRank.Initial.ParameterOnly (P.ψ b))
    {X : ℕ → Type*} [∀ n, MeasurableSpace (X n)]
    (ν : ∀ n, Measure (X n)) [∀ n, IsProbabilityMeasure (ν n)] (Q : ∀ n, X n → Programs.NoRank.Initial.Draw M d n)
    (hQ : Programs.NoRank.Initial.GaussianDraws ν μ S Q)
    (θ : ∀ n, X n → Fin r → ℝ) (c₀ : Fin r → ℝ) (hm : ∀ n, Measurable (θ n))
    (hθ : Programs.CvP ν (fun n x => ‖θ n x - c₀‖) 0)
    (o : Programs.NoRank.Initial.Readout r d K) (ho : o.Regular),
  Programs.CvP ν (fun n x => P.eval o (θ n x) (Q n x)) (P.limit μ S o c₀)
""",
)

MASTER_INITIAL_AE = Claim(
    name="master_initial_ae",
    used_by="Almost-sure readout and moment limits for TP4 Theorem 7.4. No rule consumes it",
    statement=("On a given probability space, each width has the Gaussian initialization of "
               "`master_initial_in_probability`, with σ per matrix use and matrix-free slots for consecutive "
               "moments. If the initial scalars converge almost surely to deterministic c₀, each selected "
               "moment and each jointly pseudo-Lipschitz readout average converges almost surely to its population "
               "limit at c₀. Scalars may depend on the draw. Matrix inputs and row-dependent moments are jointly "
               "pseudo-Lipschitz of any degree, and parameter-only moments may be continuous (TP4 A3(1)). There "
               "is no rank hypothesis. Almost-sure scalar convergence alone does not guarantee summability. "
               "The population limit is TP4 Def 7.3's (`master_initial_identification`)."),
    terms=(),
    lean_identity="""
∀ {M d r K : ℕ} (P : Programs.NoRank.Initial.Program M d r) (μ : Fin d → ℝ)
    (S : Matrix (Fin d) (Fin d) ℝ)
    (hφ : ∀ k < K, Programs.NoRank.Initial.Joint (P.input k))
    (hψ : ∀ b ≤ K, Programs.NoRank.Initial.Joint (P.ψ b) ∨ Programs.NoRank.Initial.ParameterOnly (P.ψ b))
    {Ω : Type*} [MeasurableSpace Ω] (ν : Measure Ω) [IsProbabilityMeasure ν]
    (Q : ∀ n, Ω → Programs.NoRank.Initial.Draw M d n)
    (hQ : Programs.NoRank.Initial.GaussianDraws (fun _ => ν) μ S Q)
    (θ : ℕ → Ω → Fin r → ℝ) (c₀ : Fin r → ℝ)
    (hθ : ∀ᵐ ω ∂ν, Tendsto (fun n => θ n ω) atTop (𝓝 c₀))
    (o : Programs.NoRank.Initial.Readout r d K) (ho : o.Regular),
  ∀ᵐ ω ∂ν, Tendsto (fun n => P.eval o (θ n ω) (Q n ω)) atTop (𝓝 (P.limit μ S o c₀))
""",
)

MASTER_INITIAL_VECTORS_AE = Claim(
    name="master_initial_vectors_ae",
    used_by="Vector-test clause of TP4 Theorem 7.4. No rule consumes it",
    statement=("Under the Gaussian initialization and TP4 A3 hypotheses of `master_initial_ae`, with σ per "
               "matrix use and matrix-free slots for consecutive moments, take any fixed finite list of vector "
               "outputs given by jointly pseudo-Lipschitz row kernels. They may read the initial vectors, matrix "
               "outputs and all scalar registers through the terminal moment. The width average of any "
               "pseudo-Lipschitz test of that list converges almost surely on the given space to the corresponding "
               "population expectation at the deterministic initial-scalar limit. The same pseudo-Lipschitz "
               "composition gives the in-probability and complete modes under their respective scalar hypotheses. "
               "The expectation is over TP4 Def 7.3's Z (`master_initial_identification`)."),
    terms=(),
    lean_identity="""
∀ {M d r K : ℕ} (P : Programs.NoRank.Initial.Program M d r) (μ : Fin d → ℝ)
    (S : Matrix (Fin d) (Fin d) ℝ)
    (hφ : ∀ k < K, Programs.NoRank.Initial.Joint (P.input k))
    (hψ : ∀ b ≤ K, Programs.NoRank.Initial.Joint (P.ψ b) ∨ Programs.NoRank.Initial.ParameterOnly (P.ψ b))
    {Ω : Type*} [MeasurableSpace Ω] (ν : Measure Ω) [IsProbabilityMeasure ν]
    (Q : ∀ n, Ω → Programs.NoRank.Initial.Draw M d n)
    (hQ : Programs.NoRank.Initial.GaussianDraws (fun _ => ν) μ S Q)
    (θ : ℕ → Ω → Fin r → ℝ) (c₀ : Fin r → ℝ)
    (hθ : ∀ᵐ ω ∂ν, Tendsto (fun n => θ n ω) atTop (𝓝 c₀))
    {l : ℕ} (v : Fin l → Programs.NoRank.Initial.Test r d K) (hv : ∀ j, Programs.NoRank.Initial.Joint (v j))
    {f : (Fin l → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hf : Limits.PseudoLipschitz f L p),
  let o : Programs.NoRank.Initial.Readout r d K := .test (fun a u => f (fun j => v j a u))
  ∀ᵐ ω ∂ν, Tendsto (fun n => P.eval o (θ n ω) (Q n ω)) atTop (𝓝 (P.limit μ S o c₀))
""",
)

MASTER_INITIAL_COMPLETE = Claim(
    name="master_initial_complete",
    used_by="Complete-convergence form for TP4 initialization. No rule consumes it",
    statement=("For the finite square Gaussian program and TP4 A3 readouts of `master_initial_in_probability`, "
               "with σ per matrix use and matrix-free slots for consecutive moments, suppose the measurable initial "
               "scalars converge completely to deterministic c₀. They may depend on the entire draw. Each regular "
               "readout has summable deviation probabilities from its population limit at c₀ at every positive "
               "tolerance. Remark. Borel–Cantelli gives almost-sure convergence under every coupling of the full "
               "per-width laws. The population limit is TP4 Def 7.3's (`master_initial_identification`)."),
    terms=(),
    lean_identity="""
∀ {M d r K : ℕ} (P : Programs.NoRank.Initial.Program M d r) (μ : Fin d → ℝ)
    (S : Matrix (Fin d) (Fin d) ℝ)
    (hφ : ∀ k < K, Programs.NoRank.Initial.Joint (P.input k))
    (hψ : ∀ b ≤ K, Programs.NoRank.Initial.Joint (P.ψ b) ∨ Programs.NoRank.Initial.ParameterOnly (P.ψ b))
    {X : ℕ → Type*} [∀ n, MeasurableSpace (X n)]
    (ν : ∀ n, Measure (X n)) [∀ n, IsProbabilityMeasure (ν n)] (Q : ∀ n, X n → Programs.NoRank.Initial.Draw M d n)
    (hQ : Programs.NoRank.Initial.GaussianDraws ν μ S Q)
    (θ : ∀ n, X n → Fin r → ℝ) (c₀ : Fin r → ℝ) (hm : ∀ n, Measurable (θ n))
    (hθ : ∀ ε > 0, Rate.SummableRate fun n => ν n {x | ε ≤ ‖θ n x - c₀‖})
    (o : Programs.NoRank.Initial.Readout r d K) (ho : o.Regular),
  ∀ ε > 0, Rate.SummableRate fun n => ν n {x | ε ≤ |P.eval o (θ n x) (Q n x) - P.limit μ S o c₀|}
""",
)

MASTER_INITIAL_IDENTIFICATION = Claim(
    name="master_initial_identification",
    used_by=("Identifies the limit of `master_initial_in_probability`, `master_initial_ae`, `master_initial_vectors_ae` "
             "and `master_initial_complete` with TP4 Def 7.3 (gap G1). No rule consumes it"),
    statement=("For the program of `master_initial_in_probability` under its hypotheses (inputs before the horizon K "
               "jointly pseudo-Lipschitz; each moment jointly pseudo-Lipschitz or continuous parameter-only), at the "
               "scalar limit c, Z = `P.limitRow μ S K c` on ξ ~ N(0, I_(d+K)) and θ̊ = `P.starMoment μ S K c` satisfy "
               "TP4 Def 7.3 [TP4:1473-1508] with Remark F.2 [TP4:2456-2466]. x̃^k = σ_k φ_k(c, θ̊_(<k); Z_(<d+k)) is "
               "the limit input; Yang's σ_W² sits in x̃, with σ per use. Z^v is the initial-vector block. (ZNonlin⁺) "
               "Every readout limit is E h(c, θ̊; Z) or θ̊_b, by definition. (ZInit) Z^v has law `ivRow μ S` (N(μ, S) when S ⪰ 0); Ẑ^v := Z^v is definitional. "
               "(ZMoment) For b ≤ K, θ̊_b = E ψ_b(c, θ̊_(<b); Z_(<d+b)), with an integrable integrand. (ZHat) "
               "Some family Ẑ_k = Σ_s L_ks ξ_s is jointly Gaussian with mean zero. It has Cov(Ẑ_i, Ẑ_j) = "
               "[same matrix and orientation] E x̃^i x̃^j. Each class is independent of Z^v and of the other classes. "
               "(ZDot) For k < K: E[x̃^t Ż_k] = E[Ẑ_t x̃^k] for earlier uses t of the opposite class. Rem F.2's normal "
               "equations Σ_t' a_t' E x̃^t x̃^t' = E Ẑ_t x̃^k have a solution. Every solution gives "
               "Z_(d+k) = Ẑ_k + Σ_t a_t x̃^t at every row, so C⁺b does. Every differentiable pseudo-Lipschitz "
               "unwinding x̃^k = Φ(Z^v, Ẑ_(<k)) gives eqn:Zdot, Z_(d+k) = Ẑ_k + Σ_t E[∂Φ/∂Ẑ_t] x̃^t. One exists "
               "when the inputs before K are differentiable in the row. Classes include the zero matrix of the "
               "matrix-free slots, whose Z is 0. Def 7.3 assumes Ẑ independent of the initial vectors, which Setup "
               "7.2 [TP4:1456-1459] does not state (`master_initial_dependent_witness`). Proof: the encoding with "
               "inputs truncated after K satisfies `netsor_zdot_identification` at horizon d + K. The fresh classes of "
               "the initial vectors are neither an instruction's class nor its opposite, so the sums reindex to the "
               "program's uses."),
    terms=(),
    lean_identity="""
∀ {M d r K : ℕ} (P : Programs.NoRank.Initial.Program M d r) (μ : Fin d → ℝ) (S : Matrix (Fin d) (Fin d) ℝ)
    (hφ : ∀ k < K, Programs.NoRank.Initial.Joint (P.input k))
    (hψ : ∀ b ≤ K, Programs.NoRank.Initial.Joint (P.ψ b) ∨ Programs.NoRank.Initial.ParameterOnly (P.ψ b))
    (c : Fin r → ℝ),
  let Z := P.limitRow μ S K c
  let θ := P.starMoment μ S K c
  let x : ℕ → (Fin (d + K) → ℝ) → ℝ := fun k ξ =>
    P.σ k * P.input k (Fin.append c fun j : Fin k => θ j) fun l : Fin (d + k) => Programs.eg (Z ξ) l
  let v : (Fin (d + K) → ℝ) → Fin d → ℝ := fun ξ i => Z ξ (Fin.castAdd K i)
  (∀ h : Programs.NoRank.Initial.Test r d K, P.limit μ S (.test h) c
    = ∫ ξ, h (Fin.append c fun b : Fin (K + 1) => θ b) (Z ξ) ∂(Programs.stdPi (d + K))) ∧
  (∀ b : Fin (K + 1), P.limit μ S (.moment b) c = θ b) ∧
  (Programs.stdPi (d + K)).map v = Programs.IV.ivRow μ S ∧
  (∀ b ≤ K, Integrable (fun ξ => P.ψ b (Fin.append c fun j : Fin b => θ j)
      fun l : Fin (d + b) => Programs.eg (Z ξ) l) (Programs.stdPi (d + K)) ∧
    θ b = ∫ ξ, P.ψ b (Fin.append c fun j : Fin b => θ j) (fun l : Fin (d + b) => Programs.eg (Z ξ) l)
      ∂(Programs.stdPi (d + K))) ∧
  ∃ L : ℕ → Fin (d + K) → ℝ,
    let Zh : ℕ → (Fin (d + K) → ℝ) → ℝ := fun k ξ => ∑ s, L k s * ξ s
    (∀ i < K, ∀ j < K, ∫ ξ, Zh i ξ * Zh j ξ ∂(Programs.stdPi (d + K))
      = if Programs.cls P.matIndex P.tr i = Programs.cls P.matIndex P.tr j then
          ∫ ξ, x i ξ * x j ξ ∂(Programs.stdPi (d + K)) else 0) ∧
    (∀ cc : Fin (2 * (M + 1)), ProbabilityTheory.IndepFun
      (fun ξ (j : Fin K) => if Programs.cls P.matIndex P.tr j = cc then Zh j ξ else 0)
      (fun ξ => (v ξ, fun j : Fin K => if Programs.cls P.matIndex P.tr j = cc then 0 else Zh j ξ))
      (Programs.stdPi (d + K))) ∧
    ∀ k (hk : k < K),
      (P.mat k = none → ∀ ξ, Z ξ (Fin.natAdd d ⟨k, hk⟩) = 0) ∧
      (∀ t < k, Programs.cls P.matIndex P.tr t = Programs.oppClass P.matIndex P.tr k →
        ∫ ξ, x t ξ * (Z ξ (Fin.natAdd d ⟨k, hk⟩) - Zh k ξ) ∂(Programs.stdPi (d + K))
          = ∫ ξ, Zh t ξ * x k ξ ∂(Programs.stdPi (d + K))) ∧
      (∃ a : ℕ → ℝ, ∀ t < k, Programs.cls P.matIndex P.tr t = Programs.oppClass P.matIndex P.tr k →
        ∑ t' : Fin k, (if Programs.cls P.matIndex P.tr t' = Programs.oppClass P.matIndex P.tr k then
            a t' * ∫ ξ, x t ξ * x t' ξ ∂(Programs.stdPi (d + K)) else 0)
          = ∫ ξ, Zh t ξ * x k ξ ∂(Programs.stdPi (d + K))) ∧
      (∀ a : ℕ → ℝ, (∀ t < k, Programs.cls P.matIndex P.tr t = Programs.oppClass P.matIndex P.tr k →
          ∑ t' : Fin k, (if Programs.cls P.matIndex P.tr t' = Programs.oppClass P.matIndex P.tr k then
              a t' * ∫ ξ, x t ξ * x t' ξ ∂(Programs.stdPi (d + K)) else 0)
            = ∫ ξ, Zh t ξ * x k ξ ∂(Programs.stdPi (d + K))) →
        ∀ ξ, Z ξ (Fin.natAdd d ⟨k, hk⟩) = Zh k ξ + ∑ t : Fin k,
          if Programs.cls P.matIndex P.tr t = Programs.oppClass P.matIndex P.tr k then a t * x t ξ else 0) ∧
      (∀ Φ : (Fin (d + k) → ℝ) → ℝ, Differentiable ℝ Φ → (∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz Φ L p) →
        (∀ ξ, x k ξ = Φ (Fin.append (v ξ) fun j : Fin k => Zh j ξ)) →
        ∀ ξ, Z ξ (Fin.natAdd d ⟨k, hk⟩) = Zh k ξ + ∑ t : Fin k,
          if Programs.cls P.matIndex P.tr t = Programs.oppClass P.matIndex P.tr k then
            (∫ η, fderiv ℝ Φ (Fin.append (v η) fun j : Fin k => Zh j η) (Pi.single (Fin.natAdd d t) 1)
              ∂(Programs.stdPi (d + K))) * x t ξ
          else 0) ∧
      ((∀ k' < K, ∀ a, Differentiable ℝ (P.input k' a)) →
        ∃ Φ : (Fin (d + k) → ℝ) → ℝ, Differentiable ℝ Φ ∧ (∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz Φ L p) ∧
          ∀ ξ, x k ξ = Φ (Fin.append (v ξ) fun j : Fin k => Zh j ξ))
""",
)

MASTER_INITIAL_DEPENDENT_WITNESS = Claim(
    name="master_initial_dependent_witness",
    used_by=("Shows that `master_initial_identification` needs the initial vectors independent of the matrices, which "
             "TP4 Setup 7.2 omits and `Programs.NoRank.Initial` builds in. No rule consumes it"),
    statement=("TP4 Setup 7.2 [TP4:1456-1459] samples each matrix iid N(0, σ_W²/n), \"independent of other W′\", and "
               "the initial-vector rows iid from Z^𝒱, but does not say the vectors are independent of the matrices; "
               "Def 7.3's ZHat [TP4:1497] takes Ẑ independent of Ẑ^𝒱 = Z^𝒱. Witness: one square matrix W with iid "
               "N(0, 1) entries (`Programs.matsLaw`), the initial vector v = W 1/√n (`Programs.IV.vOf` with μ = 0, "
               "A = 1) and one transposed use g = Wᵀ v/√n, read as (1/n) Σ_β g_β. The program's input and moment are "
               "jointly pseudo-Lipschitz and the readout regular; v has the iid N(0, 1) rows Setup 7.2 asks for; "
               "the limit of `master_initial_identification` (Def 7.3) is 0; yet the readout is (1/n) Σ_α v_α², "
               "which converges in probability to 1. So Def 7.3 needs the joint independence that "
               "`Programs.NoRank.Initial.Draw`'s law (matrices and Gaussian rows drawn independently) supplies."),
    terms=(),
    lean_identity="""
let P : Programs.NoRank.Initial.Program 1 1 0 :=
  { mat := fun _ => some 0, tr := fun _ => true, σ := fun _ => 1, φ := fun k _ u => u (Fin.castAdd k 0),
    ψ := fun _ _ _ => 0 }
let o : Programs.NoRank.Initial.Readout 0 1 1 := .test fun _ u => u (Fin.natAdd 1 0)
let Q : ∀ n, (Programs.Idx 1 n → ℝ) → Programs.NoRank.Initial.Draw 1 1 n :=
  fun _ W => (Programs.IV.vOf (M := 0) 0 1 W, W)
(∀ k < 1, Programs.NoRank.Initial.Joint (P.input k)) ∧ (∀ b ≤ 1, Programs.NoRank.Initial.Joint (P.ψ b)) ∧
  o.Regular ∧
  (∀ n, (Programs.matsLaw 1 n).map (fun W => (Q n W).1) = Measure.pi fun _ => Programs.IV.ivRow 0 1) ∧
  P.limit 0 1 o Fin.elim0 = 0 ∧
  Programs.CvP (fun n => Programs.matsLaw 1 n) (fun n W => P.eval o Fin.elim0 (Q n W)) 1
""",
)


_RF = "Programs.RankFree"
_RF_PROGRAM = f"∀ {{M K L : ℕ}} (P : {_RF}.Program M K L)"
_RF_TEST = f"(f : {_RF}.Kernel K ({_RF}.count L P.stage K))"
_RF_TAIL = "P.momBdd .fast Set.univ K ∧ P.zdotSumMom .fast ∧ P.allDegree Rate.FastRate"

LINEAR_RANK_FREE_RATE = Claim(
    name="linear_rank_free_rate",
    used_by="Square frozen-program comparison; no rule consumes it",
    statement=("Under joint L¹ continuity, at most linear input growth and at most quadratic moment and test growth, "
               "the same-draw feedback-to-frozen mean-square error, scalar deviations and test deviations have "
               "tails of every polynomial order. No rank or orientation assumption."),
    terms=(),
    lean_identity=f"""
{_RF_PROGRAM} (_hφ : P.gateCont (fun _ => 1)) (_hψ : P.scalarCont (fun _ => 2))
    {_RF_TEST} (_hf : {_RF}.HCont 2 f (P.law K) (fun l => P.star K l)),
  P.transfer Rate.FastRate f
""",
)

ANSWER_MOMENT_BOUND = Claim(
    name="answer_moment_bound",
    used_by="Rank-free answer bounds; no rule consumes it",
    statement=("For arbitrary Borel inputs, the even answer moment (order 2r, zero-based use s) exceeds "
               "(s+1)^(2r-1)((2r-1)!!+s+1) with probability at most C/n^p, also for the unmasked innovation. "
               "For p>0, C=p^(2p+1)2^(2p)(4pr-1)!!+2s·2^(pr)(pr)!; C=1 for p=0. A mean-square-one direction "
               "has even moment at most n^(r-1)."),
    terms=(),
    lean_identity=f"""
∀ {{M n K : ℕ}} (mat : ℕ → Fin M) (tr : ℕ → Bool) (X : Programs.GenX.InMap)
    (_hX : Programs.GenX.Meas X) {{s r : ℕ}} (_hs : s < K) (_hr : 0 < r) (_hn : 0 < n) (p : ℕ),
  let B : ℝ := ((s : ℝ) + 1) ^ (2 * r - 1) * ((Nat.doubleFactorial (2 * r - 1) : ℝ) + s + 1)
  let A := {{W : {_RF}.Draw M n | B < Programs.StableDeg.mom (2 * r)
    (Programs.GenX.colOf (Programs.GenX.ansR mat tr X K W) s)}}
  let U := {{E : Fin n → {_RF}.Row K | B < Programs.StableDeg.mom (2 * r)
    ({_RF}.unmaskedAnswer mat tr X s E)}}
  let C : ENNReal := if p = 0 then 1 else
    (p : ENNReal) ^ (2 * p + 1) * 2 ^ (2 * p) * (Nat.doubleFactorial (4 * p * r - 1) : ENNReal) +
      2 * s * 2 ^ (p * r) * (Nat.factorial (p * r) : ENNReal)
  Programs.matsLaw M n A ≤ Limits.weightLaw n K U ∧
  Limits.weightLaw n K U ≤ C / (n : ENNReal) ^ p ∧
  ∀ q : {_RF}.Row n, Programs.ip q q ≤ 1 →
    ‖q‖ ≤ √(n : ℝ) ∧ Programs.StableDeg.mom (2 * r) q ≤ (n : ℝ) ^ (r - 1) ∧
    (Programs.StableDeg.mom (2 * r) q) ^ ((2 * (r : ℝ))⁻¹) ≤ (n : ℝ) ^ (1 / 2 - 1 / (2 * (r : ℝ))) ∧
    (Programs.StableDeg.mom (2 * r) q) / (n : ℝ) ^ r ≤ 1 / n
""",
)

ALL_DEGREE_REDUCTION = Claim(
    name="all_degree_reduction",
    used_by="Square convergence and moment equivalences; no rule consumes it",
    statement=("For square (H-cont) feedback, all-degree empirical convergence, G-var moment boundedness and "
               "moment boundedness of the total opposite-class correction are equivalent, in fast-tail or "
               "ordinary probability mode. There is no termwise direction bound."),
    terms=(),
    lean_identity=f"""
{_RF_PROGRAM} (mode : {_RF}.Mode) (_hφ : ∃ p, P.gateCont p) (_hψ : ∃ p, P.scalarCont p),
  (P.allDegree mode.rate ↔ P.momBdd mode Set.univ K) ∧
  (P.momBdd mode Set.univ K ↔ P.zdotSumMom mode)
""",
)

MIXED_GROWTH_RATE = Claim(
    name="mixed_growth_rate",
    used_by="Square mixed-growth convergence with single-pivot admission; no rule consumes it",
    statement=("Mixed admissibility and one of four opposite-class conditions on every selected column yield "
               "fixed moment ceilings on those columns and fast frozen, scalar and terminal-test deviations."),
    terms=(),
    lean_identity=f"""
{_RF_PROGRAM} (S : Set ℕ) (_h : P.Mixed S) (_ha : ∀ k < K, k ∈ S → P.admits S k)
    {_RF_TEST} (_hf : {_RF}.Admissible S 1 f (P.law K) (fun l => P.star K l)),
  P.momBdd .fast S K ∧ P.transfer Rate.FastRate f
""",
)

LOCAL_JOINT_PL_RATE = Claim(
    name="local_joint_pl_rate",
    used_by="Local joint PL convergence for square programs; no rule consumes it",
    statement=("Conditional on global joint PL tail bounds for square programs (SquareG9), locally jointly PL "
               "inputs and moments and locally Lipschitz scalar maps give stretched-exponential tails for each "
               "coordinate moment above its population value plus one. The exponent is the minimum of the "
               "scalar and coordinate-moment exponents; all (H-cont) tests converge at every polynomial order."),
    terms=(),
    lean_identity=f"""
{_RF_PROGRAM} (p : ℕ) (_hφ : P.gatePL p) (_hψ : P.scalarPL p)
    (_hG9 : ∀ Q : {_RF}.Program M K L, Q.globalPL p → {_RF}.SquareG9 Q p),
  (∀ k < K, ∀ r > 0, {_RF}.Stretched (min ({_RF}.beta K p p) ({_RF}.beta K p (2 * r - 1))) fun n =>
    Programs.matsLaw M n {{W | (∫ u, |Programs.eg u k| ^ (2 * r) ∂P.law K) + 1 <
      Programs.StableDeg.mom (2 * r) (Programs.GenX.colOf (P.rows K n W) k)}}) ∧ {_RF_TAIL}
""",
)

LOCAL_JOINT_LIP_RATE = Claim(
    name="local_joint_lip_rate",
    used_by="Local Lipschitz convergence for square programs; no rule consumes it",
    statement=("Jointly Lipschitz gates near the scalar limit suffice for fast G-var and correction-sum moment "
               "ceilings and all-degree (H-cont) convergence. Moment integrands need not be PL."),
    terms=(),
    lean_identity=f"""
{_RF_PROGRAM} (_hφ : P.gatePL 0) (_hψ : ∃ p, P.scalarCont p),
  {_RF_TAIL}
""",
)

EXACT_OPPOSITE_RATE = Claim(
    name="exact_opposite_rate",
    used_by="Square convergence with exact opposite-class identities; no rule consumes it",
    statement=("With mixed-growth admissibility, all-row identities at opposite-class zero pivots give fixed "
               "moment ceilings on selected columns. Same-draw frozen errors, scalar deviations and terminal-test "
               "deviations have tails of every polynomial order."),
    terms=(),
    lean_identity=f"""
{_RF_PROGRAM} (S : Set ℕ) (_h : P.Mixed S) (_ha : P.exactOpposite S)
    {_RF_TEST} (_hf : {_RF}.Admissible S 1 f (P.law K) (fun l => P.star K l)),
  P.momBdd .fast S K ∧ P.transfer Rate.FastRate f
""",
)

CLAIMS: tuple[Claim, ...] = (NETSOR_MOMENT_MASTER_MOMENTS, NETSOR_MOMENT_MASTER_JOINTPL,
                             NETSOR_MOMENT_MASTER_RANK_OPP, NETSOR_MOMENT_MASTER_ZDOT,
                             NETSOR_MOMENT_RANK_UNSTABLE_WITNESS, NETSOR_MOMENT_JOINT_PL_WITNESS,
                             NETSOR_MOMENT_STABLE_ALL_DEGREES,
                             NETSOR_MOMENT_FACTOR_REWRITE, NETSOR_MLP_SGD_STEP_ALL_DEGREES,
                             NETSOR_MOMENT_RANDOM_SCALARS, MASTER_INITIAL_IN_PROBABILITY, MASTER_INITIAL_AE,
                             MASTER_INITIAL_VECTORS_AE, MASTER_INITIAL_COMPLETE, MASTER_INITIAL_IDENTIFICATION,
                             MASTER_INITIAL_DEPENDENT_WITNESS, LINEAR_RANK_FREE_RATE, ANSWER_MOMENT_BOUND,
                             ALL_DEGREE_REDUCTION, MIXED_GROWTH_RATE, LOCAL_JOINT_PL_RATE,
                             LOCAL_JOINT_LIP_RATE, EXACT_OPPOSITE_RATE)

__all__ = claim_exports(globals())
