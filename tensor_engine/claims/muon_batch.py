"""Muon (the executed Newton-Schulz orthogonalisation, Nesterov momentum) on n x n hidden matrices with a batch of
B > 1 inputs per step: executed identity and infinite-width training limit, round 4.

Lean: statements generated into `formal/TensorEngine/Generated/MuonBatch.lean`; proofs in
`formal/TensorEngine/Proofs/MuonBatch.lean` (lemmas under `formal/TensorEngine/Proofs/MuonBatch/`, namespace
`Programs.GenX.MuonBatch`, nested under `Programs.GenX` like round 3's `Programs.GenX.Muon`, so that the NETSOR⊤+ names
resolve to `GenX`). The batch-1 case is `muon_limit.py`.

With batch size 1 the gradient of the hidden matrix is rank one and Muon's momentum after t steps is A C Bᵀ with one
column per step (`muon_orthogonalise_core`, proved there for any number K of columns). With B inputs per step the
gradient is (1/B) Σ_b δ_b x_bᵀ/(n√n) and the momentum is A C Bᵀ with the B columns of every step, so the same core
lemma applies with K = (w + 1) B columns at step w: the program has one pseudo-column p = t B + b per (step, sample),
instructions as in the batch-1 layout (block p: ⟨x_r, x_p⟩, W forward on x_p, f_p, ⟨δ_r, δ_p⟩, W transposed on δ_p),
the first-layer columns of U and v as initial instructions, and the cores R_w over the first (w + 1) B columns.
`muon_batch_gradient` says the backward maps are the derivatives of the batch-mean loss, `muon_batch_executed` that the
program is T executed steps, `muon_batch_limit` the limit (no pivot or input condition), `muon_batch_pivots` the
pivot structure. tests/test_claims_muon_batch.py checks the program against
the shipped `EngineOptimizer` on the batch-mean loss, the limit numerically and that the engine's Muon rules are this
parameterization in another gauge.
"""
from __future__ import annotations

from .core import Claim, claim_exports
from .updates import NEWTON_SCHULZ_BAND
from ..assumptions import FLAT_SPECTRUM, ORTHOGONAL_SATURATED_BRANCH_PREMISE

AREA = "MuonBatch"
LEAN_IMPORTS: tuple[str, ...] = ("TensorEngine.Proofs.MuonBatch.Dedup",
                                 "TensorEngine.Proofs.MuonBatch.RankCap",
                                 "TensorEngine.Proofs.Programs.General.X.YLogistic",
                                 "TensorEngine.Proofs.MuonBatch.Witness", "TensorEngine.Proofs.MuonBatch.Trained")
EXTRA_THEOREMS: tuple[str, ...] = ("Rules.Actions.RankCap.nsIter_frobenius_eq", "Rules.Actions.RankCap.card_nonzero_le_rank")


def lean_ns(text: str) -> str:
    """Lean text with `§` standing for the namespace `Programs.GenX.MuonBatch.`."""
    return text.replace("§", "Programs.GenX.MuonBatch.")


_NETWORK = (
    "Network (`Programs.GenX.MuonBatch`, configuration `Cfg` = (T steps, batch size B, input dimension d, inputs "
    "x_b ∈ ℝ^d for b < B; only b < B are used)): x ↦ f = ⟨v, act(W act(U x)/√n)⟩_n computed with `Ops.linear` "
    "(U : n x d, W : n x n stored with multiplier 1/√n, v : n; readout multiplier 1/n: `BatchLimit.netH1`, `BatchLimit.netH2`, `BatchLimit.netOut`), trained on "
    "the fixed batch x_0, ..., x_(B−1) with the batch-mean loss L = (1/B) Σ_(b<B) ℓ_b(f(x_b)) (per-sample losses: "
    "labels, sample weights; ℓ'_b = `dl b`). Backward maps per sample (`BatchLimit.netDelta2`, `BatchLimit.netDx1`): δh2_b = ℓ'_b(f_b) v "
    "act'(h2_b), δx1 = `Ops.linearT (1/√n) W δh2`; the batch gradients (`bGradW`, `bGradU`, `bGradV`) are their batch "
    "means, namely ∂L/∂W = (1/B) Σ_b δh2_b act(h1_b)ᵀ/(n√n), ∂L/∂U = (1/B) Σ_b (δx1_b ⊙ act'(h1_b)) x_bᵀ/n, "
    "∂L/∂v = (1/B) Σ_b ℓ'_b(f_b) act(h2_b)/n; they are the coordinate derivatives of L (`muon_batch_gradient`, act' "
    "and ℓ'_b being the derivatives). U and v take μP SGD steps (learning "
    "rate η n in this gauge: the engine's SGD exponents; `bStepU`, `bStepV`). W takes executed Muon steps "
    "(`Programs.GenX.Muon.muonStep` = tensor_engine/calculus.Orthogonal.execute then `EngineOptimizer.step` on its free "
    "path: sphere=False): with G = ∂L/∂W the buffer M ← μ M + G (M_0 = 0), "
    "the direction O = `Ops.orthogonalise ks (ε0/√n) (G + μ M)` (Nesterov; Frobenius normalisation 1/(‖·‖_F + eps), then "
    "ks Newton-Schulz steps with Muon's quintic; the Lean op is differential-tested against "
    "torch_optim.orthogonalise), and W ← W − λ√n O. In the multiplier-free gauge (effective weight W/√n) this is lr λ and "
    "eps ε0, both width-independent: the engine's Muon rules for a hidden n x n matrix (`calculus.MUON`: lr exponent "
    "(fan_out − fan_in)/2 = 0, eps exponent (fan_in − fan_out)/2 = 0, tests/test_calculus.py). act, its derivative dact, "
    "ℓ'_b = dl b: any functions in the exact claims. `muState` iterates the steps from the program's arrays (U = [g_0, ..., "
    "g_(d−1)], W = W_0, v = g_d).")

_PROGRAM = (
    "The program (`muPhi`, `muPsi`; layout `Cfg.lay` = `Lay` with e = d + 1 initial instructions, S = T B training "
    "columns and S + B blocks of 2S + 3 instructions: `Lay.fIdx`, `Lay.bIdx`, `Lay.pIdx`, `Lay.qIdx`, `Lay.outIdx`, "
    "`Lay.tMat`, `Lay.tTr`, `Lay.tK`): pseudo-column p = t B + b is the sample b of step t; W_0 is used forward on "
    "x_p = act(h1_p) (every block) and transposed on δ_p = δh2_p = ℓ'_(p mod B)(f_p) v act'(h2_p) (p < S); the moments are "
    "⟨x_r, x_p⟩_n and ⟨δ_r, δ_p⟩_n for r ≤ p (r < S) and the outputs f_p; the core R_w = `coreB` of step w is "
    "`coreIter ks nz` of the moment Gram matrices P̂_w = (⟨δ_r, δ_s⟩_n), Q̂_w = (⟨x_r, x_s⟩_n) (r, s < N_w = (w + 1) B) "
    "and the Nesterov coefficients C_w = diag((1/B)(1 + μ) on the columns of step w, (1/B) μ^(w − step + 1) before) "
    "(`nestB`), with normalisation map nz; then h2_p = W_0 x_p/√n − λ Σ_(w<t) Σ_(s<N_w) (Σ_(r<N_w) R_w[s,r] ⟨x_r, x_p⟩_n) δ_s "
    "(`h2B`), δx1_p = W_0ᵀ δ_p/√n − λ Σ_(w<t) Σ_(r<N_w) (Σ_(s<N_w) R_w[s,r] ⟨δ_s, δ_p⟩_n) x_r (`dx1B`), "
    "h1_(tB+b) = Σ_k x_b(k) g_k − (η/B) Σ_(w<t) Σ_(a<B) ⟨x_a, x_b⟩ δx1_(wB+a) act'(h1_(wB+a)) (`h1B`), "
    "v_t = g_d − (η/B) Σ_(s<tB) ℓ'_(s mod B)(f_s) act(h2_s) (`vB`).")

MUON_BATCH_GRADIENT = Claim(
    name="muon_batch_gradient",
    used_by=("makes `muon_batch_executed` / `muon_batch_limit` statements about training on the batch-mean loss "
             "(validation: tests/test_claims_muon_batch.py, torch autograd)"),
    statement=("Exact, every width n, every weight value, every configuration `Cfg` (batch size B, dimension d, "
               "inputs x_b), act and every ℓ_b differentiable with derivatives dact and dl b (hypotheses of the claim). "
               + _NETWORK + " For the batch-mean loss L(W, U, v) = (1/B) Σ_(b<B) ℓ_b(f(x_b)) with f computed by the "
               "executed forward pass: the derivative at 0 of t ↦ L with v_i, resp. W_ij, resp. U_ik, replaced by its "
               "value + t is `bGradV` i, resp. `bGradW` i j, resp. `bGradU` i k. The per-sample statements are round 2's "
               "`netGrad*_hasDerivAt` with input dimension d instead of 2 (chain rule through `Ops.linear`)."),
    terms=(),
    lean_identity=lean_ns("""
∀ (C : §Cfg) (act dact : ℝ → ℝ) (ℓ dl : ℕ → ℝ → ℝ), (∀ x, HasDerivAt act (dact x) x) →
  (∀ b f, HasDerivAt (ℓ b) (dl b f) f) →
  ∀ {n : ℕ} (W : Fin n → Fin n → ℝ) (U : Fin n → Fin C.d → ℝ) (v : Fin n → ℝ),
    (∀ i, HasDerivAt (fun t => 1 / (C.B : ℝ) * ∑ b : Fin C.B,
        ℓ b (BatchLimit.netOut act W U (fun k => v k + if k = i then t else 0) (C.x b))) (§bGradV C act dl W U v i) 0) ∧
    (∀ i j, HasDerivAt (fun t => 1 / (C.B : ℝ) * ∑ b : Fin C.B,
        ℓ b (BatchLimit.netOut act (fun k l => W k l + if k = i ∧ l = j then t else 0) U v (C.x b)))
      (§bGradW C act dact dl W U v i j) 0) ∧
    (∀ i (j : Fin C.d), HasDerivAt (fun t => 1 / (C.B : ℝ) * ∑ b : Fin C.B,
        ℓ b (BatchLimit.netOut act W (fun k l => U k l + if k = i ∧ l = j then t else 0) v (C.x b)))
      (§bGradU C act dact dl W U v i j) 0)
"""),
)

MUON_BATCH_EXECUTED = Claim(
    name="muon_batch_executed",
    used_by=("makes `muon_batch_limit` a statement about T executed Muon steps on a batch (validation: "
             "tests/test_claims_muon_batch.py, torch training with the shipped EngineOptimizer on the batch-mean loss)"),
    statement=("Exact, every width n ≥ 1, every weight value, every T, B ≥ 1, d, inputs, μ, ks, λ, η, ε0, act, dact, dl, "
               "by induction on the steps. " + _NETWORK + " " + _PROGRAM + " With the executed normalisation nz = "
               "`nzExec ε0` (τ ↦ 1/(√τ + ε0)), after t ≤ T executed steps and for every training input x_b (b < B): the "
               "output is the program moment f_(tB+b) (`muMo … (outIdx (tB + b))`), the first layer on x_b is h1_(tB+b), the "
               "second layer is h2_(tB+b), the readout weights are v_t (`vB … (tB)`), all evaluated on the program's "
               "G-vars (`muRw`) and moments (`muMo`). The proof's invariant (`muInv`) also gives the buffer "
               "M_t = Σ_(s<t) μ^(t−1−s) G_s and W_t x/√n = W_0 x/√n − λ Σ_(w<t) A_w R_w B_wᵀ x/n (by "
               "`muon_orthogonalise_core` of round 3 with K = (w + 1) B columns and the Gram matrices equal to the "
               "program's moments). The iid N(0, 1) network initialization: `muon_batch_network_law`. Division by 0 "
               "reads as 0 in the Lean op: at ε0 = 0 and a zero momentum input torch's orthogonalise returns NaN "
               "(0/0) where `Ops.orthogonalise` returns 0 (a null event under the Gaussian law)."),
    terms=(),
    lean_identity=lean_ns("""
∀ (C : §Cfg) (μ : ℝ) (ks : ℕ) (act dact : ℝ → ℝ) (dl : ℕ → ℝ → ℝ) (η lam ε0 : ℝ) {n : ℕ}
  (Ws : Programs.Idx (C.lay.tK + 1) n → ℝ), ∀ (hr_at_least_one_term : 0 < C.B),
  ∀ t (hd_step_index : t ≤ C.T), ∀ b (hd_batch_index : b < C.B),
  BatchLimit.netOut act (§muState C μ ks act dact dl η lam Ws ε0 t).2.1 (§muState C μ ks act dact dl η lam Ws ε0 t).1
      (§muState C μ ks act dact dl η lam Ws ε0 t).2.2.1 (C.x b)
    = §muMo C μ ks (Programs.GenX.Muon.nzExec ε0) act dact dl η lam Ws (C.lay.outIdx (t * C.B + b)) ∧
  (∀ i, BatchLimit.netH1 (§muState C μ ks act dact dl η lam Ws ε0 t).1 (C.x b) i
    = §h1B C μ ks (Programs.GenX.Muon.nzExec ε0) act dact η lam
        (§muRw C μ ks (Programs.GenX.Muon.nzExec ε0) act dact dl η lam Ws i)
        (§muMo C μ ks (Programs.GenX.Muon.nzExec ε0) act dact dl η lam Ws) (t * C.B + b)) ∧
  (∀ i, BatchLimit.netH2 act (§muState C μ ks act dact dl η lam Ws ε0 t).2.1 (§muState C μ ks act dact dl η lam Ws ε0 t).1
      (C.x b) i
    = §h2B C μ ks (Programs.GenX.Muon.nzExec ε0) act dact dl η lam
        (§muRw C μ ks (Programs.GenX.Muon.nzExec ε0) act dact dl η lam Ws i)
        (§muMo C μ ks (Programs.GenX.Muon.nzExec ε0) act dact dl η lam Ws) (t * C.B + b)) ∧
  (∀ i, (§muState C μ ks act dact dl η lam Ws ε0 t).2.2.1 i
    = §vB C μ ks (Programs.GenX.Muon.nzExec ε0) act dact dl η lam
        (§muRw C μ ks (Programs.GenX.Muon.nzExec ε0) act dact dl η lam Ws i)
        (§muMo C μ ks (Programs.GenX.Muon.nzExec ε0) act dact dl η lam Ws) (t * C.B))
"""),
)

MOM_STAR = "§muMomStar C μ ks (Programs.GenX.Muon.nzExec ε0) act dact dl η lam"

# The frozen-route hypotheses: regularity, and the executed normalisation continuous at the limit Frobenius moments.
_HYPS = lean_ns("""∀ (hr_at_least_one_term : 0 < C.B),
  Programs.GenX.Lip act → Programs.GenX.Lip dact → (∀ b, Programs.GenX.Lip (dl b)) →
  (∃ B, ∀ x, |dact x| ≤ B) → 0 ≤ ε0 → (0 < ε0 ∨ ∀ w < C.T, 0 < §tauB C μ (""" + MOM_STAR + """) w) →""")

_HYPS_TEXT = ("Hypotheses: B ≥ 1; act, act' (dact), every ℓ'_b (dl b) Lipschitz (for every b; only b < B are read, so this "
              "is no restriction); act' bounded (needed for the stability of the backward inputs; the pivot route did not "
              "need it, so an unbounded Lipschitz act' is covered only by `muon_batch_pivots`); ε0 ≥ 0; and ε0 > 0 or τ*_w > 0 for every w < T, where τ*_w = "
              "`tauB C μ muMomStar w` = tr(C_wᵀ P*_w C_w Q*_w) is the limit of n ‖N_w‖_F² for the Nesterov input N_w, "
              "computed from the executed program's limit moments (`muMomStar` with nz = `nzExec ε0`): the executed "
              "normalisation τ ↦ 1/(√τ + ε0) is then continuous at every τ*_w the program reads (`continuousAt_nzExec`). "
              "For ε0 > 0 there is no condition on the limit; for ε0 = 0, τ*_w > 0 holds under `muon_batch_pivots`; "
              "dropping "
              "`0 < ε0 ∨ τ*_w > 0` is refuted for the MLP program at B = 1 (`muon_tau_alternative_needed`), not "
              "proved for the batch layout. NO "
              "pivot, rank or input condition: repeated, linearly dependent, zero and antipodal inputs and B > d are all "
              "covered, any μ and η.")

_FROZEN_PROOF = ("Proof: Muon's core R_w is continuous in the moments wherever nz is continuous at τ_w "
                 "(`Muon.continuousAt_coreIter`: Newton–Schulz is a polynomial), so the program's inputs are mean-square "
                 "stable and its moments have stable averages at its limit moments (`msStab_muPhi`, `avgStab_muPsi`: "
                 "Lipschitz compositions, coefficients continuous in the moments, products with the bounded act'), and "
                 "the NETSOR⊤+ master theorem for stable programs applies (`GenX.netsorGenM_master_frozen_lt`: the "
                 "executed program stays close in mean square to the FROZEN program, whose inputs read the limit moments "
                 "and which is moment-free, hence rank stable; the moment map at the horizon is read by no instruction "
                 "and is cut, `psiCut`).")

_ZROW = lean_ns("""Programs.GenX.zG C.lay.tMat C.lay.tTr (fun _ => 1)
            (§muPhi C μ ks (Programs.GenX.Muon.nzExec ε0) act dact dl η lam) C.lay.tK
            (Programs.GenX.thetaStarG C.lay.tMat C.lay.tTr (fun _ => 1)
              (§muPhi C μ ks (Programs.GenX.Muon.nzExec ε0) act dact dl η lam)
              (§muPsi C μ ks (Programs.GenX.Muon.nzExec ε0) act dact dl η lam) C.lay.tK C.lay.tK) ξ""")

_MLIM = lean_ns("""
  (∀ b (hd_program_index : b < C.lay.tK), ∀ (ε : ℝ) (hd_positive_tolerance : 0 < ε),
      Filter.Tendsto (fun n => Programs.matsLaw (C.lay.tK + 1) n {Ws | ε ≤
          |§muMo C μ ks (Programs.GenX.Muon.nzExec ε0) act dact dl η lam Ws b - """ + MOM_STAR + """ b|})
        Filter.atTop (nhds 0)) ∧
    (∀ (f : (Fin C.lay.tK → ℝ) → ℝ) (L : ℝ), Limits.PseudoLipschitz f L 1 →
      ∀ (ε : ℝ) (hd_positive_tolerance : 0 < ε),
      Filter.Tendsto (fun n => Programs.matsLaw (C.lay.tK + 1) n {Ws | ε ≤ |(∑ i, f
          (§muG C μ ks (Programs.GenX.Muon.nzExec ε0) act dact dl η lam Ws i)) / n
        - ∫ ξ, f (""" + _ZROW + """) ∂(Programs.stdPi C.lay.tK)|})
        Filter.atTop (nhds 0)) ∧
    (∀ t (hd_step_index : t ≤ C.T), ∀ b (hd_batch_index : b < C.B),
      ∀ (ε : ℝ) (hd_positive_tolerance : 0 < ε),
      Filter.Tendsto (fun n => Programs.matsLaw (C.lay.tK + 1) n {Ws | ε ≤
          |BatchLimit.netOut act (§muState C μ ks act dact dl η lam Ws ε0 t).2.1 (§muState C μ ks act dact dl η lam Ws ε0 t).1
              (§muState C μ ks act dact dl η lam Ws ε0 t).2.2.1 (C.x b)
            - """ + MOM_STAR + """ (C.lay.outIdx (t * C.B + b))|})
        Filter.atTop (nhds 0))
""")


MUON_BATCH_LIMIT = Claim(
    name="muon_batch_limit",
    used_by=("validation (tests/test_claims_muon_batch.py): T executed Muon steps with batch size B on the hidden "
             "matrix of an MLP at the infinite-width limit (proved: under the engine's Muon μP rules the training "
             "converges to a width-independent limit; that Muon's change of h2 in that limit is nonzero, i.e. Θ(1) per "
             "coordinate, is checked numerically, not proved), checked against torch training and the Monte Carlo "
             "limit row map"),
    statement=("Limit in probability as n → ∞ (weights iid N(0, 1): `Programs.matsLaw`), for every T, ks, λ, μ, η and "
               "configuration. " + _NETWORK + " " + _PROGRAM + " " + _HYPS_TEXT + " Conclusions: every moment b < tK of "
               "the EXECUTED program (nz = `nzExec ε0`), every pseudo-Lipschitz average of DEGREE 1 (|f(u) − f(u')| ≤ "
               "L (1 + ‖u‖ + ‖u'‖) ‖u − u'‖) of its G-vars, and the executed network's output on every training input x_b "
               "after t ≤ T Muon steps (`muon_batch_executed`) converge in probability to the executed program's limit "
               "row map values. " + _FROZEN_PROOF + " The limit is not GIA: Muon's update enters through the moments and "
               "the cores, and W_0 is reused forward and transposed. Not covered: test functions of degree > 1 (covered "
               "under the pivot conditions, `muon_batch_pivots`). Caveat on the engine's unit singular values "
               "(`calculus.Orthogonal`): the limit update A R_w Bᵀ/n has rank up to (w + 1) B with the Newton-Schulz "
               "image of the normalised singular values of the Nesterov input; the proved band [0.68, 1.21] after 5 "
               "steps (`newton_schulz_band`) needs each normalised singular value ≥ "
               f"{NEWTON_SCHULZ_BAND.value('delta')} = {float(NEWTON_SCHULZ_BAND.value('delta')):g}; with more aligned "
               "gradients, batches of nearly parallel inputs or longer horizons a direction can stay below the band "
               "(engine finding 2 of round 3). From iid N(0, 1) weights: `muon_batch_network_law`. Not formalized: "
               "for the engine's Muon rules (rank-capped `Orthogonal(rank=...)`), that the update rank is "
               "min(B (w + 1), n)."),
    terms=(),
    lean_identity=lean_ns("""
∀ (C : §Cfg) (μ : ℝ) (ks : ℕ) (act dact : ℝ → ℝ) (dl : ℕ → ℝ → ℝ) (η lam ε0 : ℝ),
  """) + _HYPS + _MLIM,
)

TRAINED_LIMIT = """§trainB C μ ks act dact dl η lam (Programs.GenX.Muon.nzExec ε0) k t b
          (Programs.eg (""" + _ZROW + """))
          (""" + MOM_STAR + """)"""

MUON_BATCH_TRAINED_AVERAGES = Claim(
    name="muon_batch_trained_averages",
    used_by=("the empirical distribution of the trained first layer, second layer and readout weights of the executed "
             "batch Muon network converges at infinite width (the Muon analogue of `batch_mlp_trained_averages`)"),
    statement=("The executed network of `muon_batch_executed` (`MuonBatch.muState`), under the hypotheses of "
               "`muon_batch_limit` (no pivot, rank or input condition). For every t ≤ T, training input b < B, Lipschitz "
               "φ and k ∈ {h1 on x_b, h2 on x_b, readout weights} (`MuonBatch.trainQ`), the average over the n "
               "coordinates of φ(k-th quantity after t steps) converges in probability to E φ(trainB) with "
               "`MuonBatch.trainB` the program's row functions h1B / h2B / vB at the limit row (`GenX.zG … thetaStarG`, "
               "ξ ~ N(0, I_K)) and the limit moments. Proof: the quantities are `trainB` of the executed rows and moments "
               "(`muState_out`); `trainB` is mean-square stable at the limit moments (`msStab_h1B`, `msStab_h2B`, "
               "`msStab_vB`), so φ ∘ trainB has stable averages and the frozen theorem for nonlinearities of the moments "
               "and the row applies (`GenX.master_frozen_avg_lt`). The three quantities are treated one at a time. From "
               "iid N(0, 1) weights: `muon_batch_network_law`."),
    terms=(),
    lean_identity=lean_ns("""
∀ (C : §Cfg) (μ : ℝ) (ks : ℕ) (act dact : ℝ → ℝ) (dl : ℕ → ℝ → ℝ) (η lam ε0 : ℝ),
  """) + _HYPS + lean_ns("""
  ∀ t (hd_step_index : t ≤ C.T), ∀ b (hd_batch_index : b < C.B),
    ∀ (k : Fin 3) (φ : ℝ → ℝ), Programs.GenX.Lip φ → ∀ ε : ℝ, ∀ (hd_positive_tolerance : 0 < ε),
    Filter.Tendsto (fun n => Programs.matsLaw (C.lay.tK + 1) n {Ws | ε ≤
        |(∑ i, φ (§trainQ C μ ks act dact dl η lam ε0 Ws k t b i)) / n
          - ∫ ξ, φ (""" + TRAINED_LIMIT + """) ∂(Programs.stdPi C.lay.tK)|})
      Filter.atTop (nhds 0)
"""),
)

MUON_BATCH_PIVOTS = Claim(
    name="muon_batch_pivots",
    used_by=("the pivot structure of the batch Muon program (no ε0 > 0 limit needs it): τ*_w > 0, which "
             "`muon_batch_limit` takes for ε0 = 0, and test functions of every degree"),
    statement=("For the program of `muon_batch_limit`, under the input condition `MuonBatch.FwdCond` (the Gram matrix "
               "K = (⟨x_a, x_b⟩)_(a,b<B) of the training inputs nonsingular and act injective; or act' the derivative of "
               "act and separating the inputs, `AdamBatch.RidgeSep act' x B`, any rank, so d < B is allowed) and act, "
               "act', ℓ'_b Lipschitz; act bounded; act' never 0 and not constant; ℓ'_b never 0 (b < B); η ≠ 0; ε0 ≥ 0; "
               "μ ≠ −1; B ≥ 1: (1) τ*_w > 0 for every w < T (`tau_exec_pos`): P*_w = (E δ_r δ_s), Q*_w = (E x_r x_s) "
               "(r, s < (w + 1) B) are the limit Gram matrices of the inputs of the transposed and forward uses of W_0 "
               "(`mom_q_gram`, `mom_p_gram`); at the nonzero pivots they are ℓ ℓᵀ and m mᵀ with ℓ, m the lower-triangular "
               "limit Cholesky factors, so τ*_w ≥ (c_last ℓ_last,last m_last,last)² > 0 (c_last = (1 + μ)/B); for the "
               "executed program by induction on w. (2) Every moment, every pseudo-Lipschitz average of ANY degree p of the "
               "executed program's G-vars and the executed outputs on the training inputs converge in probability to the "
               "limit row map values (the conclusions of `muon_batch_limit`, all degrees). Proof: the NETSOR⊤+ master "
               "theorem with all degrees for a CLIPPED program (normalisation 1/(√max(τ, κ) + ε0), κ > 0 below every τ*_w; a "
               "proof device, `nzClip`), jointly pseudo-Lipschitz and NONDEGENERATE (`mu_nonDegenerate`: the transposed "
               "uses by round 2's later-use pivot lemma, the forward uses by `pivot_ne_of_shift` with rows in which the "
               "G-vars of the previous step's transposed uses (resp. the first-layer columns, at step 0) are moved: with "
               "a nonsingular Gram matrix along K⁻¹ e_b (`fwd_exists`); under RidgeSep, a zero forward pivot would give "
               "⟨w, x_a⟩ = 0 for every a with w = act'(⟨Z, x_b⟩) x_b − Σ_(i<b) β_i act'(⟨Z, x_i⟩) x_i in the span of the "
               "inputs for every Z, `mu_fwd_rel`, which RidgeSep excludes); the clipped program has the same limit as the "
               "executed one and the same G-vars on the event {τ̂_w ≥ κ for all w < T}, whose probability → 1. Why an "
               "input condition here: with identical inputs x_1 = x_2 the two forward uses of W in one step have the same "
               "input at every step, so the limit pivot of the second one is zero. Non-vacuity of the RidgeSep branch "
               "(second to fourth conjuncts): for every T and B ≥ 1 the configuration with d = 1 and inputs x_b = (b + 1) "
               "(`depCfg`, B > d for B ≥ 2) satisfies RidgeSep for tanh' (`ridgeSep_tanh`: nonzero inputs, pairwise "
               "distinct up to sign) and tanh' is tanh's derivative; its Gram matrix is singular at B = 2. The other "
               "branch: `muon_batch_witness`."),
    terms=(),
    lean_identity=lean_ns("""
(∀ (C : §Cfg) (μ : ℝ) (ks : ℕ) (act dact : ℝ → ℝ) (dl : ℕ → ℝ → ℝ) (η lam ε0 : ℝ),
  ∀ (hr_at_least_one_term : 0 < C.B), §FwdCond C act dact →
  Programs.GenX.Lip act → Programs.GenX.Lip dact → (∀ b, Programs.GenX.Lip (dl b)) → 0 ≤ ε0 → η ≠ 0 →
  (∀ x, dact x ≠ 0) → (∃ y1 y2, dact y1 ≠ dact y2) → (∀ b < C.B, ∀ f, dl b f ≠ 0) →
  (∃ B, ∀ x, |act x| ≤ B) → μ ≠ -1 →
  (∀ w (hd_step_index : w < C.T), 0 < §tauB C μ (""" + MOM_STAR + """) w) ∧
    (∀ b (hd_program_index : b < C.lay.tK), ∀ (ε : ℝ) (hd_positive_tolerance : 0 < ε),
      Filter.Tendsto (fun n => Programs.matsLaw (C.lay.tK + 1) n {Ws | ε ≤
          |§muMo C μ ks (Programs.GenX.Muon.nzExec ε0) act dact dl η lam Ws b - """ + MOM_STAR + """ b|})
        Filter.atTop (nhds 0)) ∧
    (∀ (f : (Fin C.lay.tK → ℝ) → ℝ) (L : ℝ) (p : ℕ), Limits.PseudoLipschitz f L p →
      ∀ (ε : ℝ) (hd_positive_tolerance : 0 < ε),
      Filter.Tendsto (fun n => Programs.matsLaw (C.lay.tK + 1) n {Ws | ε ≤ |(∑ i, f
          (§muG C μ ks (Programs.GenX.Muon.nzExec ε0) act dact dl η lam Ws i)) / n
        - ∫ ξ, f (""" + _ZROW + """) ∂(Programs.stdPi C.lay.tK)|})
        Filter.atTop (nhds 0)) ∧
    (∀ t (hd_step_index : t ≤ C.T), ∀ b (hd_batch_index : b < C.B),
      ∀ (ε : ℝ) (hd_positive_tolerance : 0 < ε),
      Filter.Tendsto (fun n => Programs.matsLaw (C.lay.tK + 1) n {Ws | ε ≤
          |BatchLimit.netOut act (§muState C μ ks act dact dl η lam Ws ε0 t).2.1 (§muState C μ ks act dact dl η lam Ws ε0 t).1
              (§muState C μ ks act dact dl η lam Ws ε0 t).2.2.1 (C.x b)
            - """ + MOM_STAR + """ (C.lay.outIdx (t * C.B + b))|})
        Filter.atTop (nhds 0))) ∧
(∀ T B : ℕ, Programs.AdamBatch.RidgeSep (fun y => 1 - Real.tanh y ^ 2) (§depCfg T B).x (§depCfg T B).B) ∧
(∀ x, HasDerivAt Real.tanh (1 - Real.tanh x ^ 2) x) ∧
(∀ T : ℕ, (Matrix.of fun a b : Fin (§depCfg T 2).B => (§depCfg T 2).ker a b).det = 0)
"""),
)

MUON_BATCH_WITNESS = Claim(
    name="muon_batch_witness",
    used_by=("non-vacuity of `muon_batch_limit` and of the nonsingular-Gram branch of `muon_batch_pivots` (every "
             "hypothesis is met on the growing family T, B → ∞)"),
    statement=("Non-vacuity witness for `muon_batch_limit` and `muon_batch_pivots`: for EVERY number of steps T and EVERY "
               "batch size B ≥ 1 "
               "there is a configuration (T steps, batch size B, input dimension d = B, inputs the standard basis "
               "vectors e_0, ..., e_(B−1) of ℝ^B, so the Gram matrix is the identity) whose Gram matrix is nonsingular, "
               "and tanh with the logistic loss (act = tanh, act' = 1 − tanh², ℓ'_b = `dlogistic` for every b) satisfies every "
               "activation hypothesis of both: act, act', ℓ' Lipschitz; act' bounded (|1 − tanh²| ≤ 1); act injective and "
               "bounded; act' never 0 and not constant; ℓ' never 0. The scalar hypotheses are witnessed too: ε0 = 1 "
               "(0 ≤ 1 and 0 < 1, so `muon_batch_limit` needs no condition on the limit), η = 1 (1 ≠ 0), μ = 0 (0 ≠ −1), "
               "and ε0 = 0 for `muon_batch_pivots`. The pivot hypotheses mention the batch size B only through the "
               "nonsingular Gram matrix, so this family discharges them along B → ∞ and T → ∞; the width n is the "
               "limit variable of the theorems themselves (n : ℕ)."),
    terms=(),
    lean_identity=lean_ns("""
∀ T B : ℕ, ∀ (hr_at_least_one_term : 0 < B),
  ∃ C : §Cfg, C.T = T ∧ C.B = B ∧ 0 < C.B ∧ (Matrix.of fun a b : Fin C.B => C.ker a b).det ≠ 0 ∧
  Programs.GenX.Lip Real.tanh ∧ Programs.GenX.Lip (fun y => 1 - Real.tanh y ^ 2) ∧
  (∀ b : ℕ, Programs.GenX.Lip ((fun _ : ℕ => Programs.GenX.dlogistic) b)) ∧ Function.Injective Real.tanh ∧
  (∀ x, 1 - Real.tanh x ^ 2 ≠ 0) ∧ (∃ y1 y2, 1 - Real.tanh y1 ^ 2 ≠ 1 - Real.tanh y2 ^ 2) ∧
  (∀ b < C.B, ∀ f, (fun _ : ℕ => Programs.GenX.dlogistic) b f ≠ 0) ∧
  (∃ B' : ℝ, ∀ x, |Real.tanh x| ≤ B') ∧ (∃ B' : ℝ, ∀ x, |1 - Real.tanh x ^ 2| ≤ B') ∧ (0 : ℝ) ≤ 1 ∧ (0 : ℝ) < 1 ∧
  (0 : ℝ) ≤ 0 ∧ (1 : ℝ) ≠ 0 ∧ (0 : ℝ) ≠ -1
"""),
)

_RC = "Rules.Actions.RankCap."

_DELTA, _LO, _HI, _STEPS = (NEWTON_SCHULZ_BAND.value(k) for k in ("delta", "lo", "hi", "steps"))

MUON_RANK_CAP = Claim(
    name="muon_rank_cap",
    used_by=("`calculus.Orthogonal` with a rank cap (`rank=R`; `rank=\"auto\"` reads it with `calculus.read_rank`): "
             "the entries of the flat update are "
             "sqrt(r/(m n)), r = min(R, m, n); `muon_actions` (its rank-independent product Gq qmu) and "
             "`flat_update_action` (the action of a rank-r orthonormal-column update)"),
    statement=("Rank-capped Muon, exact finite-size statements about the executed direction `Ops.orthogonalise steps eps g` "
               "(`torch_optim.orthogonalise`: Frobenius-normalise by ‖g‖_F + eps, then `steps` Newton-Schulz quintic steps; "
               "any shape, any g, any steps, eps ≥ 0), with the constants delta, lo, hi of `newton_schulz_band` "
               f"({_DELTA}, {_LO}, {_HI}). With X = `normalised eps g` = g/(‖g‖_F + eps): "
               "(1) RANK CAP. If rank g ≤ R then ‖orthogonalise g‖_F² ≤ hi² R: the update's entries have mean square "
               "at most hi² R/(m n), whatever the spectrum of g (the sum over the eigenvalues d_j of the oriented Gram "
               "matrix of φ^steps(d_j), φ(t) = t (a + b t + c t²)², φ(0) = 0, φ^k ≤ hi² on [0, 1]; at most "
               "rank-many d_j are nonzero). In the TP regime (R = batch x positions x momentum horizon, fixed) this is the "
               "rank-one-like scale O(1/n) of `muon_batch_limit` (the momentum has (w + 1) B columns): entries sqrt(R)/n for "
               "a square matrix, against the full-rank 1/sqrt(n); for R ≥ min(m, n) the bound is the vacuous-in-R "
               f"hi² min(m, n). (2) BAND LOWER BOUND. With steps ≥ {_STEPS}, every eigenvalue d_j ≥ delta² of the "
               "oriented Gram matrix (wide or square g: XᵀX; tall g: X Xᵀ, the executed op orthogonalises the transpose) "
               "contributes "
               "at least lo² to ‖orthogonalise g‖_F² (`newton_schulz_band` on sqrt(d_j)): ‖orthogonalise g‖_F² ≥ lo² "
               "#{j : d_j ≥ delta²}. For a g of flat spectrum over r directions the normalised singular values are "
               f"1/sqrt(r) ≥ delta iff r ≤ {int(_DELTA ** -2)}, so ‖O‖_F² ∈ [lo² r, hi² r] = [{float(_LO ** 2):.2f} r, "
               f"{float(_HI ** 2):.2f} r] in that width-independent window: the 'r = min(R, m, n)' reading of "
               "`Orthogonal.entry` is accurate to those constants there. Beyond it, or for a decaying spectrum, "
               "this bound counts only the directions with d_j ≥ delta²; the smaller ones grow at least "
               f"{NEWTON_SCHULZ_BAND.value('growth')}-fold per step (`newton_schulz_band` (2)) but need not reach "
               "the band, and the effective rank can be smaller than min(R, m, n) (the `orthogonal_flat_spectrum` "
               "assumption). (3) The eigendecomposition in (2) exists for every g, wide or tall (spectral "
               "theorem on XᵀX for m ≤ n, on X Xᵀ for n < m), so the hypotheses of (2) are not vacuous. NOT shown: "
               "that R is the hard number of per-step outer-product terms (a graph / data input, `Graph(uses=...)`), "
               "the momentum history's lift of the rank (`calculus.LAG_LIFT`, derived from the filter and the "
               "quintic), and anything about training dynamics."),
    terms=(),
    constants=(("delta", _DELTA), ("lo", _LO), ("hi", _HI), ("steps", _STEPS)),
    lean_identity=lean_ns("""
∀ {m n : ℕ} (steps : ℕ) (eps : ℝ), ∀ (hf_rank_cap_eps_nonnegative : 0 ≤ eps), ∀ (g : Fin m → Fin n → ℝ),
  (∀ R : ℕ, (Matrix.of g).rank ≤ R → ∑ i, ∑ j, Ops.orthogonalise steps eps g i j ^ 2 ≤ {k_hi} ^ 2 * R) ∧
  (∀ (hd_wide_matrix : m ≤ n), ∃ (V : Matrix (Fin n) (Fin n) ℝ) (d : Fin n → ℝ), Matrix.transpose V * V = 1 ∧
    Matrix.transpose (""" + _RC + """normalised eps g) * """ + _RC + """normalised eps g = V * Matrix.diagonal d * Matrix.transpose V) ∧
  (∀ (hd_tall_matrix : n < m), ∃ (V : Matrix (Fin m) (Fin m) ℝ) (d : Fin m → ℝ), Matrix.transpose V * V = 1 ∧
    """ + _RC + """normalised eps g * Matrix.transpose (""" + _RC + """normalised eps g)
      = V * Matrix.diagonal d * Matrix.transpose V) ∧
  (∀ (hd_wide_matrix : m ≤ n), ∀ (hf_rank_band_steps : {n_steps} ≤ steps),
    ∀ (V : Matrix (Fin n) (Fin n) ℝ) (d : Fin n → ℝ),
    ∀ (hd_gram_eigendecomposition : Matrix.transpose V * V = 1),
    ∀ (hd_gram_eigendecomposition :
      Matrix.transpose (""" + _RC + """normalised eps g) * """ + _RC + """normalised eps g
        = V * Matrix.diagonal d * Matrix.transpose V),
    {k_lo} ^ 2 * ((Finset.univ.filter fun j => {k_delta} ^ 2 ≤ d j).card : ℝ)
      ≤ ∑ i, ∑ j, Ops.orthogonalise steps eps g i j ^ 2) ∧
  (∀ (hd_tall_matrix : n < m), ∀ (hf_rank_band_steps : {n_steps} ≤ steps),
    ∀ (V : Matrix (Fin m) (Fin m) ℝ) (d : Fin m → ℝ),
    ∀ (hd_gram_eigendecomposition : Matrix.transpose V * V = 1),
    ∀ (hd_gram_eigendecomposition :
      """ + _RC + """normalised eps g * Matrix.transpose (""" + _RC + """normalised eps g)
        = V * Matrix.diagonal d * Matrix.transpose V),
    {k_lo} ^ 2 * ((Finset.univ.filter fun j => {k_delta} ^ 2 ≤ d j).card : ℝ)
      ≤ ∑ i, ∑ j, Ops.orthogonalise steps eps g i j ^ 2)
"""),
    rests=(FLAT_SPECTRUM, ORTHOGONAL_SATURATED_BRANCH_PREMISE),
)

MUON_BATCH_REPEATED = Claim(
    name="muon_batch_repeated",
    used_by=("repeated inputs in a batch: the limit of `muon_batch_limit` of a batch in which a sample is repeated "
             "(its forward pivots are zero) is the distinct batch's"),
    statement=("(1) Exact, every width n, T, μ, ks, λ, η, ε0 and per-sample losses: an EXPANDED batch "
               "(`MuonBatch.expCfg C B σ s`: the same T and d, B samples, sample b has the input s_b x_(σ b) of the "
               "distinct batch C, B_C ≤ B, with signs s_b such that act(s_b z) = s_b act(z) and, if s_b ≠ 0, act'(s_b z) = "
               "act'(z): copies (s_b = 1, any act), antipodal copies (s_b = −1, act odd, act' even) and zero inputs "
               "(s_b = 0, act(0) = 0)) with per-sample loss derivatives ℓ'_b trains exactly like C with the aggregated "
               "derivatives ℓ̃'_u(f) = (B_C/B) Σ_(σ b = u) s_b ℓ'_b(s_b f) (`Programs.Agg`): each per-sample gradient is "
               "s_b ℓ'_b(s_b f) times the class's gradient for the loss derivative 1 (`BatchLimit.netGrad*_smul`), so the executed state (SGD on U and v, Muon on W: they see "
               "the gradients only) after t steps from the initial arrays is the same (`muState_exp`; the expanded "
               "batch's program has more instructions, its initial arrays are those of the smaller program because the "
               "first d + 1 columns are row sums of the matrices 1..d + 1: `muRw_init`). (2) The m-fold repetition "
               "(`repCfg m C`, σ b = b/m, sample b with the loss derivative of its class): under the hypotheses of "
               "`muon_batch_limit` for the DISTINCT batch C (no input condition; for ε0 = 0, τ*_w > 0 of the distinct "
               "batch), the executed output of the repeated batch on the input of sample b "
               "after t ≤ T steps converges in probability to the limit moment of the distinct batch at the class b/m, "
               "for every m ≥ 1 (`muon_rep_output_limit`: `muon_batch_limit` for C and the exact identity (1); the smaller "
               "family of Gaussian matrices is a marginal of the "
               "larger one: `matsLaw_restrict_le`). (3) For m ≥ 2 the repeated batch has a SINGULAR Gram matrix "
               "(`rep_gram_singular`) and zero forward pivots, a case `muon_batch_pivots` excludes; the witness family "
               "(standard basis, any T and B ≥ 1, any m ≥ 2) has the distinct batch's Gram matrix nonsingular and the "
               "repeated one's singular. Unequal multiplicities, and repeats of dependent distinct inputs (B > d): "
               "`muon_batch_tanh_weighted` (also antipodal and zero inputs). The statement is about the output; the other "
               "trained quantities of the distinct batch transfer the same way (not formalized)."),
    terms=(),
    lean_identity=lean_ns("""
(∀ (C : §Cfg) (B : ℕ) (σ : ℕ → ℕ) (s : ℕ → ℝ) (dl dl' : ℕ → ℝ → ℝ) (act dact : ℝ → ℝ) (hr_at_least_one_term : 0 < C.B)
   (hd_expanded_batch : C.B ≤ B), Programs.Agg C.B B σ s dl dl' → (∀ b < B, ∀ z, act (s b * z) = s b * act z) →
   (∀ b < B, s b ≠ 0 → ∀ z, dact (s b * z) = dact z) → ∀ (μ : ℝ) (ks : ℕ) (η lam ε0 : ℝ) {n : ℕ}
   (Ws : Programs.Idx ((§expCfg C B σ s).lay.tK + 1) n → ℝ) (t : ℕ),
   §muState (§expCfg C B σ s) μ ks act dact dl η lam Ws ε0 t
     = §muState C μ ks act dact dl' η lam (Programs.resWs (§tK_mono C σ s hd_expanded_batch) Ws) ε0 t) ∧
(∀ (C : §Cfg) (μ : ℝ) (ks : ℕ) (act dact : ℝ → ℝ) (dl : ℕ → ℝ → ℝ) (η lam ε0 : ℝ) (m : ℕ),
  ∀ (hr_at_least_one_term : 0 < m),
  """ + _HYPS + """
  ∀ t (hd_step_index : t ≤ C.T), ∀ b (hd_batch_index : b < m * C.B),
      ∀ (ε : ℝ) (hd_positive_tolerance : 0 < ε),
    Filter.Tendsto (fun n => Programs.matsLaw ((§repCfg m C).lay.tK + 1) n {Ws | ε ≤
        |BatchLimit.netOut act (§muState (§repCfg m C) μ ks act dact (fun b => dl (b / m)) η lam Ws ε0 t).2.1
            (§muState (§repCfg m C) μ ks act dact (fun b => dl (b / m)) η lam Ws ε0 t).1
            (§muState (§repCfg m C) μ ks act dact (fun b => dl (b / m)) η lam Ws ε0 t).2.2.1 ((§repCfg m C).x b)
          - """ + MOM_STAR + """ (C.lay.outIdx (t * C.B + b / m))|})
      Filter.atTop (nhds 0)) ∧
(∀ T B' m : ℕ, ∀ (hr_at_least_one_term : 0 < B'), 2 ≤ m →
  (Matrix.of fun a b : Fin (§witnessCfg T B').B => (§witnessCfg T B').ker a b).det ≠ 0 ∧
  (Matrix.of fun a b : Fin (§repCfg m (§witnessCfg T B')).B => (§repCfg m (§witnessCfg T B')).ker a b).det = 0)
"""),
)

_TANH = "Real.tanh (fun y => 1 - Real.tanh y ^ 2)"
_EXP = "(§muState (§expCfg C B σ s) μ ks " + _TANH + " (fun b => Programs.GenX.ylogistic (ys b)) η lam Ws ε0 t)"

MUON_BATCH_TANH_WEIGHTED = Claim(
    name="muon_batch_tanh_weighted",
    used_by=("the limit of `muon_batch_limit` in closed form through a smaller distinct batch: repeated, antipodal "
             "and zero inputs, unequal multiplicities"),
    statement=("Configuration: B_C ≥ 1 distinct samples (any inputs x_u ∈ ℝ^d, any rank) and an expanded batch of B samples b with input "
               "s_b x_(σ b) (s_b ∈ {1, −1, 0}: a copy, an antipodal copy or a zero input; `expCfg C B σ s`) and label y_b, "
               "whose signed labels agree on each class (s_b y_b = κ_(σ b) when s_b ≠ 0), every class u < B_C "
               "with m_u ≥ 1 samples of nonzero sign (unequal m_u allowed), tanh with the logistic loss ℓ'_b = y_b "
               "dlogistic(y_b ·) (`ylogistic`), ε0 ≥ 0 and one of: ε0 > 0; τ*_w > 0 for w < T of the weighted distinct batch; "
               "the distinct inputs nonzero and pairwise distinct up to sign (`AdamBatch.SignDistinct`), κ_u ≠ 0, η ≠ 0, "
               "μ ≠ −1 (then τ*_w > 0 by `tau_exec_pos`, the forward pivots by `ridgeSep_tanh`, as in `muon_batch_pivots`); "
               "any T, ks, λ, μ, η otherwise. The executed output of the expanded "
               "batch on its sample b after t ≤ T executed Muon steps converges in probability to s_b times the limit "
               "moment, at the class σ b, of the distinct batch with labels κ_u and loss derivatives weighted by "
               "B_C m_u / B (deduplication: `muon_batch_repeated` (1), with s_b ylogistic(y_b)(s_b f) = ylogistic(κ_u)(f); a "
               "zero sample's output is 0 at every width; the distinct batch's limit: `muon_batch_limit`, tanh' bounded "
               "by 1). Coverage: every tanh / logistic batch whose signed labels s_b y_b are equal on each ±-class, of any "
               "rank, at ε0 > 0; at ε0 = 0 when τ*_w > 0 (e.g. sign-distinct distinct inputs with nonzero labels). Example (second conjunct): for every T, the inputs (1), (2) of ℝ¹ (`depCfg T 2`, B_C = 2 > d = 1, "
               "singular distinct Gram matrix) with the four samples of `signed_fibers_witness` (σ = 0, 0, 0, 1; signs 1, "
               "−1, 0, 1; labels 1, −1, 1, 1; multiplicities 2, 1). Not covered in closed form: inconsistent signed labels "
               "in a class (no aggregated loss derivative; the expanded batch's own limit is `muon_batch_limit`). The "
               "statement is about the output."),
    terms=(),
    lean_identity=lean_ns("""
(∀ (C : §Cfg) (B : ℕ) (σ mult : ℕ → ℕ) (s ys κ : ℕ → ℝ) (μ : ℝ) (ks : ℕ) (η lam ε0 : ℝ),
  ∀ (hd_batch_map : ∀ b < B, σ b < C.B),
  (∀ b < B, s b = 1 ∨ s b = -1 ∨ s b = 0) → (∀ b < B, s b ≠ 0 → s b * ys b = κ (σ b)) →
  ∀ (hd_multiplicity : ∀ u < C.B, ((Finset.range B).filter fun b => σ b = u ∧ s b ≠ 0).card = mult u),
  (∀ u < C.B, 0 < mult u) → ∀ (hr_at_least_one_term : 0 < C.B), 0 ≤ ε0 →
  (0 < ε0 ∨ (∀ w < C.T, 0 < §tauB C μ (§muMomStar C μ ks (Programs.GenX.Muon.nzExec ε0) """ + _TANH + """
    (fun u f => (C.B : ℝ) * mult u / B * Programs.GenX.ylogistic (κ u) f) η lam) w) ∨
    (Programs.AdamBatch.SignDistinct C.B C.x ∧ (∀ u < C.B, κ u ≠ 0) ∧ η ≠ 0 ∧ μ ≠ -1)) →
  ∀ t (hd_step_index : t ≤ C.T), ∀ b (hd_batch_index : b < B),
      ∀ (ε : ℝ) (hd_positive_tolerance : 0 < ε),
    Filter.Tendsto (fun n => Programs.matsLaw ((§expCfg C B σ s).lay.tK + 1) n {Ws | ε ≤
        |BatchLimit.netOut Real.tanh """ + _EXP + """.2.1 """ + _EXP + """.1
            """ + _EXP + """.2.2.1 ((§expCfg C B σ s).x b)
          - s b * §muMomStar C μ ks (Programs.GenX.Muon.nzExec ε0) """ + _TANH + """
              (fun u f => (C.B : ℝ) * mult u / B * Programs.GenX.ylogistic (κ u) f) η lam
              (C.lay.outIdx (t * C.B + σ b))|})
      Filter.atTop (nhds 0)) ∧
(∀ T : ℕ, (Matrix.of fun a b : Fin (§depCfg T 2).B => (§depCfg T 2).ker a b).det = 0 ∧
  let σ : ℕ → ℕ := fun b => if b < 3 then 0 else 1
  let s : ℕ → ℝ := fun b => if b = 1 then -1 else if b = 2 then 0 else 1
  let ys : ℕ → ℝ := fun b => if b = 1 then -1 else 1
  let mult : ℕ → ℕ := fun u => if u = 0 then 2 else 1
  (∀ b < 4, σ b < (§depCfg T 2).B) ∧ (∀ b < 4, s b = 1 ∨ s b = -1 ∨ s b = 0) ∧
    (∀ b < 4, s b ≠ 0 → s b * ys b = 1) ∧
    (∀ u < (§depCfg T 2).B, ((Finset.range 4).filter fun b => σ b = u ∧ s b ≠ 0).card = mult u) ∧
    (∀ u < (§depCfg T 2).B, 0 < mult u) ∧ mult 0 ≠ mult 1 ∧ s 1 = -1 ∧ s 2 = 0)
"""),
)

CLAIMS: tuple[Claim, ...] = (MUON_BATCH_GRADIENT, MUON_BATCH_EXECUTED, MUON_BATCH_LIMIT, MUON_BATCH_PIVOTS,
                             MUON_BATCH_TRAINED_AVERAGES,
                             MUON_BATCH_WITNESS,
                             MUON_RANK_CAP, MUON_BATCH_REPEATED, MUON_BATCH_TANH_WEIGHTED)

__all__ = claim_exports(globals())
