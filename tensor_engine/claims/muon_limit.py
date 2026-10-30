"""Infinite-width training limits of Muon (the executed Newton-Schulz orthogonalisation) on n x n hidden
matrices, round 3.

Lean: statements generated into `formal/TensorEngine/Generated/MuonLimit.lean`; proofs in
`formal/TensorEngine/Proofs/MuonLimit.lean` (lemmas under `formal/TensorEngine/Proofs/Programs/Muon/`: `Core`
(Newton-Schulz on A R Bᵀ), `Defs` (the program and the executed training), `Rows`, `Exec` (the program IS the
executed training), `Cont` / `Stab` (continuity of the core; mean-square stability), `FrozenLimit` (the limit and the
trained averages), `PL` / `Limit` / `Pivots` / `Final` / `TauPos` (the pivot structure)).

With batch size 1 the gradient of the hidden matrix is rank one, δ xᵀ, so Muon's momentum after t steps is A C Bᵀ
with A = [δ_0..δ_t], B = [x_0..x_t]; the Frobenius normalisation and every Newton-Schulz step keep the form A R Bᵀ,
with the small core R a function of the Gram matrices of A and B, i.e. of scalar moments. So T executed Muon steps
are a NETSOR⊤+ program and their infinite-width limit follows from the NETSOR⊤+ master theorem for stable programs
(the frozen route: no pivot condition). No rule computes
from these claims (they validate the engine's Muon rules on a concrete network).
"""
from __future__ import annotations

from .core import Claim, claim_exports  # noqa: F401

AREA = "MuonLimit"
LEAN_IMPORTS: tuple[str, ...] = ("TensorEngine.Proofs.Programs.Muon.Defs", "TensorEngine.Proofs.NetLaw.Muon",
                                 "TensorEngine.Proofs.UpdatesBasic")
EXTRA_THEOREMS: tuple[str, ...] = ()

_NETWORK = ("Network (`Programs.GenX.netOut`, as in `netsor_mlp_sgd_step_executed`): x ↦ f = ⟨v, act(W act(U x)/√n)⟩_n "
            "computed with `Ops.linear` (U : n x 2, W : n x n stored with multiplier 1/√n, v : n), trained on the "
            "single input x0 = (1, 0) (batch size 1). U and v take μP SGD steps (`netStepU`, `netStepV`, learning rate "
            "η n in this gauge: the engine's SGD exponents). W takes executed Muon steps (`Programs.GenX.Muon.muonStep`, "
            "= tensor_engine/calculus.Orthogonal.execute then `EngineOptimizer._step` on its free path: sphere=False, "
            "lr_free and anytime off): with the gradient G = ∂L/∂W "
            "(`netGradW` = δh2 act(h1)ᵀ/(n√n), the derivative of the loss by `netsor_mlp_sgd_step_executed`), the "
            "buffer M ← μ M + G (M_0 = 0), the direction O = `Ops.orthogonalise ks (ε0/√n) (G + μ M)` (Nesterov; "
            "Frobenius normalisation 1/(‖·‖_F + eps), then ks Newton-Schulz steps with Muon's quintic; the Lean op is "
            "differential-tested against torch_optim.orthogonalise), and W ← W − λ√n O. In the multiplier-free gauge "
            "(effective weight W/√n) this is lr λ and eps ε0, both width-independent: the engine's Muon rules for a "
            "hidden n x n matrix (`calculus.MUON`: lr exponent (fan_out − fan_in)/2 = 0, eps exponent (fan_in − "
            "fan_out)/2 = 0, tests/test_calculus.py). act, its derivative dact, ℓ' = dl: any functions in the exact "
            "claims. `Programs.GenX.Muon.muState` iterates the steps from the program's arrays (U = [g0, 0], W = W_0, "
            "v = g1).")

_PROGRAM = ("The program (`Programs.GenX.Muon.muPhi`, `muPsi`; matrices and transposes `tMat T`, `tTr T` and layout "
            "of `netsor_mlp_t_steps`, `tK T` = 2 + (2T + 3)(T + 1) instructions): W_0 is used forward on x_t = act(h1_t) "
            "(t ≤ T) and transposed on δ_t = δh2_t = ℓ'(f_t) v_t act'(h2_t) (t < T); the moments are ⟨x_r, x_t⟩_n and "
            "⟨δ_r, δ_t⟩_n for r ≤ t (r < T) and the outputs f_t; the core R_w = `Programs.GenX.Muon.core` of step w "
            "is `coreIter ks nz` of the moment Gram matrices P̂_w = (⟨δ_r, δ_s⟩_n), Q̂_w = (⟨x_r, x_s⟩_n) (r, s ≤ w) and "
            "the Nesterov coefficients C_w = diag(μ^(w−s+1) (s < w), 1 + μ (s = w)) (`nest`), with normalisation map "
            "nz; then h2_t = W_0 x_t/√n − λ Σ_(w<t) Σ_(s≤w) (Σ_(r≤w) R_w[s,r] ⟨x_r, x_t⟩_n) δ_s (`h2M`), δx1_t = "
            "W_0ᵀ δ_t/√n − λ Σ_(w<t) Σ_(r≤w) (Σ_(s≤w) R_w[s,r] ⟨δ_s, δ_t⟩_n) x_r, h1_(t+1) = h1_t − η δx1_t "
            "act'(h1_t) (`h1M`), v_t = v_0 − η Σ_(s<t) ℓ'(f_s) act(h2_s) (`vM`).")

MUON_ORTHOGONALISE_CORE = Claim(
    name="muon_orthogonalise_core",
    used_by=("`muon_mlp_t_steps_executed`: Muon's executed direction on a batch-size-1 momentum buffer is a "
             "function of scalar moments (validation: tests/test_claims_muon_limit.py against "
             "torch_optim.orthogonalise)"),
    statement=("Exact, over the reals, every n ≥ 1, any K, any eps scale ε0, any number of steps. (1) One "
               "Newton-Schulz step X ↦ a X + (b X Xᵀ + (c X Xᵀ)(X Xᵀ)) X (`Ops.nsStepMatrix`) maps A R Bᵀ (A, B : "
               "n x K, R : K x K) to A R' Bᵀ with R' = `Programs.GenX.Muon.nsCore` a b c (AᵀA) (BᵀB) R = a R + "
               "(b S + (c S) S) R, S = R (BᵀB) Rᵀ (AᵀA). (2) The executed `Ops.orthogonalise steps (ε0/√n)` of the "
               "n x n matrix A C Bᵀ/(n√n) (a momentum Σ c_s δ_s x_sᵀ of rank-one gradients δ_s x_sᵀ/(n√n) when C is "
               "diagonal; n < n is false, so no transpose) equals A (R/n) Bᵀ with R = `coreIter steps (nzExec ε0)` "
               "(gramN A A) (gramN B B) C: start from C/(√τ + ε0), τ = tr(Cᵀ P̂ C Q̂) = n ‖A C Bᵀ/(n√n)‖_F² "
               "(`gramTr`), then `steps` times `nsCore` with Muon's (a, b, c) = (3.4445, −4.7750, 2.0315) on the "
               "NORMALISED Gram matrices P̂ = AᵀA/n, Q̂ = BᵀB/n (`gramN`): the core depends on A and B only through "
               "their scalar moments. Division by 0 reads as 0 (as in the op when τ = ε0 = 0)."),
    terms=(),
    lean_identity="""
(∀ {n K : ℕ} (a b c : ℝ) (A B : Matrix (Fin n) (Fin K) ℝ) (R : Matrix (Fin K) (Fin K) ℝ),
  Ops.nsStepMatrix a b c (A * R * Matrix.transpose B)
    = A * Programs.GenX.Muon.nsCore a b c (Matrix.transpose A * A) (Matrix.transpose B * B) R
      * Matrix.transpose B) ∧
(∀ {n K : ℕ}, 0 < n → ∀ (steps : ℕ) (ε0 : ℝ) (A B : Matrix (Fin n) (Fin K) ℝ) (C : Matrix (Fin K) (Fin K) ℝ),
  Matrix.of (Ops.orthogonalise steps (ε0 / Real.sqrt n)
      (Matrix.of.symm ((1 / (n * Real.sqrt n)) • (A * C * Matrix.transpose B))))
    = A * ((1 / (n : ℝ)) • Programs.GenX.Muon.coreIter steps (Programs.GenX.Muon.nzExec ε0)
        (Programs.GenX.Muon.gramN A A) (Programs.GenX.Muon.gramN B B) C) * Matrix.transpose B)
""",
)

MUON_MLP_T_STEPS_EXECUTED = Claim(
    name="muon_mlp_t_steps_executed",
    used_by=("makes `muon_mlp_t_steps_limit` a statement about T executed Muon steps (validation: "
             "tests/test_claims_muon_limit.py, torch training with the shipped EngineOptimizer)"),
    statement=("Exact, every width n, every weight value, every T, μ, ks, λ, η, ε0, by induction on the steps. "
               + _NETWORK + " " + _PROGRAM + " With the executed normalisation nz = `nzExec ε0` (τ ↦ 1/(√τ + ε0)), "
               "after t ≤ T executed steps: the output on x0 is the program moment f_t (`momF … (outIdx T t)`), the "
               "first layer is h1_t, the second layer is h2_t, the readout weights are v_t, all evaluated on the "
               "program's G-vars (`muRw`) and moments (`muMo`). The proof's invariant (`Programs.GenX.Muon.muInv`) "
               "also gives the buffer M_t = Σ_(s<t) μ^(t−1−s) G_s and W_t x/√n = W_0 x/√n − λ Σ_(w<t) A_w R_w "
               "B_wᵀ x/n (by `muon_orthogonalise_core` with the Gram matrices equal to the program's moments). The iid "
               "N(0, 1) network initialization: `muon_mlp_t_steps_network_law`. Division by 0 reads as 0 in the "
               "Lean op: at ε0 = 0 and a zero momentum "
               "input torch's orthogonalise returns NaN (0/0) where `Ops.orthogonalise` returns 0 (a null event "
               "under the Gaussian law)."),
    terms=(),
    lean_identity="""
∀ (T : ℕ) (μ : ℝ) (ks : ℕ) (act dact dl : ℝ → ℝ) (η lam ε0 : ℝ) {n : ℕ}
  (Ws : Programs.Idx (Programs.GenX.tK T + 1) n → ℝ) (t : ℕ), t ≤ T →
  Programs.GenX.netOut act (Programs.GenX.Muon.muState T μ ks act dact dl η lam Ws ε0 t).2.1
      (Programs.GenX.Muon.muState T μ ks act dact dl η lam Ws ε0 t).1
      (Programs.GenX.Muon.muState T μ ks act dact dl η lam Ws ε0 t).2.2.1 ![1, 0]
    = Programs.GenX.Muon.muMo T μ ks (Programs.GenX.Muon.nzExec ε0) act dact dl η lam Ws
        (Programs.GenX.outIdx T t) ∧
  (∀ i, Programs.GenX.netH1 (Programs.GenX.Muon.muState T μ ks act dact dl η lam Ws ε0 t).1 ![1, 0] i
    = Programs.GenX.Muon.h1M T μ ks (Programs.GenX.Muon.nzExec ε0) act dact η lam
        (Programs.GenX.Muon.muRw T μ ks (Programs.GenX.Muon.nzExec ε0) act dact dl η lam Ws i)
        (Programs.GenX.Muon.muMo T μ ks (Programs.GenX.Muon.nzExec ε0) act dact dl η lam Ws) t) ∧
  (∀ i, Programs.GenX.netH2 act (Programs.GenX.Muon.muState T μ ks act dact dl η lam Ws ε0 t).2.1
      (Programs.GenX.Muon.muState T μ ks act dact dl η lam Ws ε0 t).1 ![1, 0] i
    = Programs.GenX.Muon.h2M T μ ks (Programs.GenX.Muon.nzExec ε0) act dact dl η lam
        (Programs.GenX.Muon.muRw T μ ks (Programs.GenX.Muon.nzExec ε0) act dact dl η lam Ws i)
        (Programs.GenX.Muon.muMo T μ ks (Programs.GenX.Muon.nzExec ε0) act dact dl η lam Ws) t) ∧
  (∀ i, (Programs.GenX.Muon.muState T μ ks act dact dl η lam Ws ε0 t).2.2.1 i
    = Programs.GenX.Muon.vM T μ ks (Programs.GenX.Muon.nzExec ε0) act dact dl η lam
        (Programs.GenX.Muon.muRw T μ ks (Programs.GenX.Muon.nzExec ε0) act dact dl η lam Ws i)
        (Programs.GenX.Muon.muMo T μ ks (Programs.GenX.Muon.nzExec ε0) act dact dl η lam Ws) t)
""",
)

_MS = "Programs.GenX.Muon.muMomStar T μ ks (Programs.GenX.Muon.nzExec ε0) act dact dl η lam"
_PHI = "Programs.GenX.Muon.muPhi T μ ks (Programs.GenX.Muon.nzExec ε0) act dact dl η lam"
_PSI = "Programs.GenX.Muon.muPsi T μ ks (Programs.GenX.Muon.nzExec ε0) act dact dl η lam"
_ZROW = ("Programs.GenX.zG (Programs.GenX.tMat T) (Programs.GenX.tTr T) (fun _ => 1) (" + _PHI + ") (Programs.GenX.tK T) "
         "(Programs.GenX.thetaStarG (Programs.GenX.tMat T) (Programs.GenX.tTr T) (fun _ => 1) (" + _PHI + ") (" + _PSI
         + ") (Programs.GenX.tK T) (Programs.GenX.tK T)) ξ")

# The frozen-route hypotheses: regularity, and the executed normalisation continuous at the limit Frobenius moments.
_HYPS = """Programs.GenX.Lip act → Programs.GenX.Lip dact → Programs.GenX.Lip dl → (∃ B, ∀ x, |dact x| ≤ B) → 0 ≤ ε0 →
  (0 < ε0 ∨ ∀ w < T, 0 < Programs.GenX.Muon.tauM T μ (""" + _MS + """) w) →"""

_HYPS_TEXT = ("Hypotheses: act, act' (dact), ℓ' (dl) Lipschitz; act' bounded (needed for the stability of the backward "
              "inputs ℓ'(f) v act'(h2); the pivot route did not need it, so an unbounded Lipschitz act' is covered only "
              "by `muon_mlp_t_steps_pivots`); ε0 ≥ 0; and ε0 > 0 or τ*_w > 0 for every w < T, "
              "where τ*_w = `tauM T μ muMomStar w` = tr(C_wᵀ P*_w C_w Q*_w) is the limit of n ‖N_w‖_F² for the Nesterov "
              "input N_w, computed from the executed program's limit moments (`Programs.GenX.Muon.muMomStar` with nz = "
              "`nzExec ε0`): the executed normalisation τ ↦ 1/(√τ + ε0) is then continuous at every τ*_w the program reads "
              "(`continuousAt_nzExec`). For ε0 > 0 there is no condition on the limit; for ε0 = 0, τ*_w > 0 holds under "
              "`muon_mlp_t_steps_pivots`. The τ alternative cannot be dropped: in the setting of `muon_eps0_degenerate_no_limit` "
              "(squared loss, target 0, so f*_0 = 0 and τ*_0 = 0) every other hypothesis holds at ε0 = 0 and conclusion "
              "(3) fails (`muon_tau_alternative_needed`: at ε0 = 0 Muon normalises the vanishing gradient, so W moves by "
              "Θ(1) along the random sign of f_0 and f_1 has no limit; regression check: "
              "tests/test_claims_muon_limit.py::test_tau_condition_is_needed_at_eps0_zero). NO "
              "pivot, injectivity or nondegeneracy condition, any μ and η (act = silu, not injective, is checked against "
              "the shipped optimizer).")

_FROZEN_PROOF = ("Proof: Muon's core R_w is continuous in the moments wherever nz is continuous at τ_w "
                 "(`continuousAt_coreIter`: Newton–Schulz is a polynomial), so the program's inputs are mean-square "
                 "stable and its moments have stable averages at its limit moments (`Programs.GenX.Muon.msStab_muPhi`, "
                 "`avgStab_muPsi`: Lipschitz compositions, coefficients continuous in the moments, products with the "
                 "bounded act'), and the NETSOR⊤+ master theorem for stable programs applies "
                 "(`GenX.netsorGenM_master_frozen_lt`: the executed program stays close in mean square to the FROZEN "
                 "program, whose inputs read the limit moments and which is moment-free, hence rank stable; the moment "
                 "map at the horizon tK is read by no instruction and is cut, `psiCut`).")

MUON_MLP_T_STEPS_LIMIT = Claim(
    name="muon_mlp_t_steps_limit",
    used_by=("validation (tests/test_claims_muon_limit.py): T executed Muon steps on the hidden matrix of an MLP at "
             "the infinite-width limit (proved: under the engine's Muon μP rules the training converges to a "
             "width-independent limit; that Muon's change of h2 in that limit is nonzero, i.e. Θ(1) per coordinate, "
             "is checked numerically, not proved), checked against torch training and the Monte Carlo "
             "limit row map"),
    statement=("Limit in probability as n → ∞ (weights iid N(0, 1): `Programs.matsLaw`), for every T, ks, λ, μ, η. "
               + _NETWORK + " " + _PROGRAM + " " + _HYPS_TEXT + " Conclusions: every moment b < tK T of the EXECUTED "
               "program (nz = `nzExec ε0`), every pseudo-Lipschitz average of DEGREE 1 (|f(u) − f(u')| ≤ L (1 + ‖u‖ + "
               "‖u'‖) ‖u − u'‖) of its G-vars, and the executed network's output after t ≤ T Muon steps "
               "(`muon_mlp_t_steps_executed`) converge in probability to the executed program's limit row map values. "
               + _FROZEN_PROOF + " The limit is not GIA: Muon's update enters through the moments and the cores, and "
               "W_0 is reused forward and transposed. Not covered: test functions of degree > 1 (covered under the pivot "
               "conditions, `muon_mlp_t_steps_pivots`). Caveat on the engine's unit singular values "
               "(`calculus.Orthogonal`): the limit update A R_w Bᵀ/n has rank w + 1 with the Newton-Schulz image of the "
               "normalised singular values of the Nesterov input; the proved band [0.68, 1.21] after 5 steps "
               "(`newton_schulz_band`) needs each normalised singular value ≥ 7/2500 = 0.0028, and at step 1 of the test "
               "configuration the second one is only 0.0084 (lifted to 0.71); with more aligned gradients or longer "
               "horizons a direction can stay below the band. From iid N(0, 1) network weights instead of the program's "
               "arrays: `muon_mlp_t_steps_network_law`."),
    terms=(),
    lean_identity="""
∀ (T : ℕ) (μ : ℝ) (ks : ℕ) (act dact dl : ℝ → ℝ) (η lam ε0 : ℝ),
  """ + _HYPS + """
    (∀ b < Programs.GenX.tK T, ∀ (ε : ℝ), 0 < ε →
      Filter.Tendsto (fun n => Programs.matsLaw (Programs.GenX.tK T + 1) n {Ws | ε ≤
          |Programs.GenX.Muon.muMo T μ ks (Programs.GenX.Muon.nzExec ε0) act dact dl η lam Ws b - """ + _MS + """ b|})
        Filter.atTop (nhds 0)) ∧
    (∀ (f : (Fin (Programs.GenX.tK T) → ℝ) → ℝ) (L : ℝ), Limits.PseudoLipschitz f L 1 → ∀ (ε : ℝ), 0 < ε →
      Filter.Tendsto (fun n => Programs.matsLaw (Programs.GenX.tK T + 1) n {Ws | ε ≤ |(∑ i, f
          (Programs.GenX.Muon.muG T μ ks (Programs.GenX.Muon.nzExec ε0) act dact dl η lam Ws i)) / n
        - ∫ ξ, f (""" + _ZROW + """) ∂(Programs.stdPi (Programs.GenX.tK T))|})
        Filter.atTop (nhds 0)) ∧
    (∀ t ≤ T, ∀ (ε : ℝ), 0 < ε →
      Filter.Tendsto (fun n => Programs.matsLaw (Programs.GenX.tK T + 1) n {Ws | ε ≤
          |Programs.GenX.netOut act (Programs.GenX.Muon.muState T μ ks act dact dl η lam Ws ε0 t).2.1
              (Programs.GenX.Muon.muState T μ ks act dact dl η lam Ws ε0 t).1
              (Programs.GenX.Muon.muState T μ ks act dact dl η lam Ws ε0 t).2.2.1 ![1, 0]
            - """ + _MS + """ (Programs.GenX.outIdx T t)|})
        Filter.atTop (nhds 0))
""",
)

MUON_MLP_TRAINED_AVERAGES = Claim(
    name="muon_mlp_trained_averages",
    used_by=("the empirical distribution of the trained first layer, second layer and readout weights of the executed "
             "batch-size-1 Muon network converges at infinite width (the Muon analogue of `adam_mlp_t_steps_limit` (2) "
             "and of `muon_batch_trained_averages`)"),
    statement=("The executed network of `muon_mlp_t_steps_executed` (`Programs.GenX.Muon.muState`), under the hypotheses "
               "of `muon_mlp_t_steps_limit`. For every t ≤ T, Lipschitz φ and k ∈ {h1 = netH1, h2 = netH2, readout "
               "weights v} (`Programs.GenX.Muon.trainQ`), the average over the n coordinates of φ(k-th quantity after t "
               "steps) converges in probability to E φ(trainM) with `Programs.GenX.Muon.trainM` the program's row "
               "functions h1M / h2M / vM at the limit row (`GenX.zG … thetaStarG`, ξ ~ N(0, I_K)) and the limit moments "
               "(`muMomStar`). Proof: the quantities are `trainM` of the executed rows and moments (`muState_out`); "
               "`trainM` is mean-square stable at the limit moments (`msStab_h1M`, `msStab_h2M`, `msStab_vM`), so φ ∘ "
               "trainM has stable averages and the frozen theorem for nonlinearities of the moments and the row applies "
               "(`GenX.master_frozen_avg_lt`). These quantities read the (random) moments, so they are not degree-1 tests "
               "of the G-vars. The three quantities are treated one at a time. From iid N(0, 1) weights: "
               "`muon_mlp_t_steps_network_law`."),
    terms=(),
    lean_identity="""
∀ (T : ℕ) (μ : ℝ) (ks : ℕ) (act dact dl : ℝ → ℝ) (η lam ε0 : ℝ),
  """ + _HYPS + """
  ∀ t ≤ T, ∀ (k : Fin 3) (φ : ℝ → ℝ), Programs.GenX.Lip φ → ∀ ε : ℝ, 0 < ε →
    Filter.Tendsto (fun n => Programs.matsLaw (Programs.GenX.tK T + 1) n {Ws | ε ≤
        |(∑ i, φ (Programs.GenX.Muon.trainQ T μ ks act dact dl η lam Ws ε0 k t i)) / n
          - ∫ ξ, φ (Programs.GenX.Muon.trainM T μ ks (Programs.GenX.Muon.nzExec ε0) act dact dl η lam k t
              (Programs.eg (""" + _ZROW + """)) (""" + _MS + """)) ∂(Programs.stdPi (Programs.GenX.tK T))|})
      Filter.atTop (nhds 0)
""",
)

MUON_MLP_T_STEPS_PIVOTS = Claim(
    name="muon_mlp_t_steps_pivots",
    used_by=("the pivot structure of the Muon program (no ε0 > 0 limit needs it): τ*_w > 0, which "
             "`muon_mlp_t_steps_limit` takes for ε0 = 0, and test functions of every degree"),
    statement=("For the program of `muon_mlp_t_steps_limit`, under: act, act', ℓ' Lipschitz; act injective and bounded; "
               "act' never 0 and not constant; ℓ' never 0; η ≠ 0; ε0 ≥ 0; μ ≠ −1 (round 2's hypotheses of "
               "`netsor_mlp_t_steps`; tanh with the logistic loss satisfies them, `tanh_logistic_T_hyps`). (1) τ*_w > 0 "
               "for every w < T (`Programs.GenX.Muon.tau_exec_pos`): P*_w = (E δ_r δ_s), Q*_w = (E x_r x_s) are the limit "
               "Gram matrices of the inputs of the transposed and forward uses of W_0 (`mom_q_gram`, `mom_p_gram`); at the "
               "nonzero pivots they are ℓ ℓᵀ and m mᵀ with ℓ, m the lower-triangular limit Cholesky factors "
               "(`chol_identity`), so τ*_w = Σ_(t,t') (Σ_s c_s ℓ_st m_st')² ≥ (c_w ℓ_ww m_ww)² > 0 (c_w = 1 + μ); for the "
               "executed program by induction on w. (2) Every moment, every pseudo-Lipschitz average of ANY degree p of the "
               "executed program's G-vars and the executed output converge in probability to the limit row map values (the "
               "conclusions of `muon_mlp_t_steps_limit`, all degrees). Proof: the NETSOR⊤+ master theorem "
               "with all degrees for a CLIPPED program (normalisation 1/(√max(τ, κ) + ε0), κ > 0 below every τ*_w; a "
               "proof device, `nzClip`), which is jointly pseudo-Lipschitz and NONDEGENERATE "
               "(`Programs.GenX.Muon.muon_nonDegenerate`, round 2's later-use pivot argument: Muon's terms in h1 and h2 "
               "involve only earlier G-vars and the moments); it has the same limit as the executed program (the two agree "
               "at the limit moments, `GenX.thetaStarG_congr_at`) and the same G-vars on the event {τ̂_w ≥ κ for all w < T}, whose "
               "probability → 1."),
    terms=(),
    lean_identity="""
∀ (T : ℕ) (μ : ℝ) (ks : ℕ) (act dact dl : ℝ → ℝ) (η lam ε0 : ℝ),
  Programs.GenX.Lip act → Programs.GenX.Lip dact → Programs.GenX.Lip dl → 0 ≤ ε0 → η ≠ 0 →
  Function.Injective act → (∀ x, dact x ≠ 0) → (∃ y1 y2, dact y1 ≠ dact y2) → (∀ f, dl f ≠ 0) →
  (∃ B, ∀ x, |act x| ≤ B) → μ ≠ -1 →
  (∀ w < T, 0 < Programs.GenX.Muon.tauM T μ (""" + _MS + """) w) ∧
    (∀ b < Programs.GenX.tK T, ∀ (ε : ℝ), 0 < ε →
      Filter.Tendsto (fun n => Programs.matsLaw (Programs.GenX.tK T + 1) n {Ws | ε ≤
          |Programs.GenX.Muon.muMo T μ ks (Programs.GenX.Muon.nzExec ε0) act dact dl η lam Ws b - """ + _MS + """ b|})
        Filter.atTop (nhds 0)) ∧
    (∀ (f : (Fin (Programs.GenX.tK T) → ℝ) → ℝ) (L : ℝ) (p : ℕ), Limits.PseudoLipschitz f L p → ∀ (ε : ℝ), 0 < ε →
      Filter.Tendsto (fun n => Programs.matsLaw (Programs.GenX.tK T + 1) n {Ws | ε ≤ |(∑ i, f
          (Programs.GenX.Muon.muG T μ ks (Programs.GenX.Muon.nzExec ε0) act dact dl η lam Ws i)) / n
        - ∫ ξ, f (""" + _ZROW + """) ∂(Programs.stdPi (Programs.GenX.tK T))|})
        Filter.atTop (nhds 0)) ∧
    (∀ t ≤ T, ∀ (ε : ℝ), 0 < ε →
      Filter.Tendsto (fun n => Programs.matsLaw (Programs.GenX.tK T + 1) n {Ws | ε ≤
          |Programs.GenX.netOut act (Programs.GenX.Muon.muState T μ ks act dact dl η lam Ws ε0 t).2.1
              (Programs.GenX.Muon.muState T μ ks act dact dl η lam Ws ε0 t).1
              (Programs.GenX.Muon.muState T μ ks act dact dl η lam Ws ε0 t).2.2.1 ![1, 0]
            - """ + _MS + """ (Programs.GenX.outIdx T t)|})
        Filter.atTop (nhds 0))
""",
)

_MUON_ENGINE_TIE = ("The width-scaled ε rules of `calculus.MUON` (eps exponent (fan_in − fan_out)/2: a positive ε0 on the "
                    "effective weight, width-independent) are load-bearing: at ε0 = 0 the μP limit is undefined at a "
                    "degenerate limit gradient (`muon_eps0_degenerate_no_limit`), and `muon_mlp_t_steps_limit` needs ε0 > 0 "
                    "or τ*_w > 0")

_EPS0_SETTING = ("Setting (the witness): one step (T = 1), no momentum (μ = 0), act = id, act' = 1, η = 0 so U and v are "
                 "frozen and only the hidden matrix moves, x0 = (1, 0), ε0 = 0, any ks and λ, network of "
                 "`muon_mlp_t_steps_executed`. With ℓ' = id (squared loss, target 0) f*_0 = 0, so the limit gradient "
                 "vanishes (ℓ'(f*_0) = 0, τ*_0 = 0).")


def _fout(dl: str, eps0: str, t: str = "1") -> str:
    """The executed output after t steps in the setting of `_EPS0_SETTING`, from the program's arrays Ws."""
    state = f"(Programs.GenX.Muon.muState 1 0 ks id (fun _ => 1) {dl} 0 lam Ws {eps0} {t})"
    return f"Programs.GenX.netOut id {state}.2.1 {state}.1 {state}.2.2.1 ![1, 0]"


def _no_limit(dl: str, eps0: str) -> str:
    return (f"(∀ c : ℝ, ¬ ∀ ε : ℝ, 0 < ε → Filter.Tendsto (fun n => Programs.matsLaw (Programs.GenX.tK 1 + 1) n {{Ws | ε ≤ "
            f"|{_fout(dl, eps0)} - c|}}) Filter.atTop (nhds 0))")


def _limit(dl: str, eps0: str, c: str) -> str:
    return (f"(∀ ε : ℝ, 0 < ε → Filter.Tendsto (fun n => Programs.matsLaw (Programs.GenX.tK 1 + 1) n {{Ws | ε ≤ "
            f"|{_fout(dl, eps0)} - ({c})|}}) Filter.atTop (nhds 0))")


def _theta(dl: str) -> str:
    phi = f"Programs.GenX.Muon.muPhi 1 0 ks nz id (fun _ => 1) {dl} 0 lam"
    psi = f"Programs.GenX.Muon.muPsi 1 0 ks nz id (fun _ => 1) {dl} 0 lam"
    return (f"Programs.GenX.thetaStarG (Programs.GenX.tMat 1) (Programs.GenX.tTr 1) (fun _ => 1) ({phi}) ({psi}) "
            "(Programs.GenX.tK 1)")


_TAU0 = ("Programs.GenX.Muon.tauM 1 0 (Programs.GenX.Muon.muMomStar 1 0 ks (Programs.GenX.Muon.nzExec 0) id "
         "(fun _ => 1) id 0 lam) 0")

MUON_EPS0_ONE_STEP = Claim(
    name="muon_eps0_one_step",
    used_by=("`muon_eps0_degenerate_no_limit`, `muon_eps0_degenerate_undetermined`: the exact executed output of one "
             "Muon step at ε0 = 0. " + _MUON_ENGINE_TIE),
    statement=("Exact, every width n ≥ 1, every weight value (U, W, v), every ks, λ, ℓ'. Setting: μ = 0, act = id, "
               "act' = 1, η = 0 (U and v frozen), ε0 = 0, x0 = (1, 0), network of `muon_mlp_t_steps_executed` "
               "(`Programs.GenX.Muon.muRun`). The output after one executed Muon step is f_0 − λ s_ks sign(ℓ'(f_0)) "
               "√(V H) with s_ks = `Updates.nsPoly^[ks] 1` ∈ [17/25, 121/100] (Muon's quintic iterated ks times from 1), "
               "V = ‖v‖²/n, H = ‖U_·0‖²/n. Proof: the gradient is rank one, δ xᵀ/(n√n) with δ = ℓ'(f_0) v, x = U_·0 "
               "(`netGradW`), so by `muon_orthogonalise_core` the update is δ (R/n) xᵀ with the 1 x 1 core R = s_ks "
               "(√(pq))⁻¹, p = ℓ'(f_0)² V, q = H, when ε0 = 0 (`coreIter_one_eps0`: Newton-Schulz is 0-homogeneous "
               "after the Frobenius normalisation, so its size is s_ks whatever the size of the gradient). Division by "
               "0 reads as 0 and sign 0 = 0 in Lean; these differ from torch (NaN) only on the event "
               "ℓ'(f_0) V H = 0, which is null under the iid Gaussian law when ℓ' = id (`netLawD_out0_null`)."),
    terms=(),
    lean_identity="""
∀ (dl : ℝ → ℝ) (ks : ℕ) (lam : ℝ) {n : ℕ}, 0 < n →
  ∀ (θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)),
    Programs.GenX.netOut id (Programs.GenX.Muon.muRun 0 ks id (fun _ => 1) dl 0 lam 0 θ 1).2.1
        (Programs.GenX.Muon.muRun 0 ks id (fun _ => 1) dl 0 lam 0 θ 1).1
        (Programs.GenX.Muon.muRun 0 ks id (fun _ => 1) dl 0 lam 0 θ 1).2.2.1 ![1, 0]
      = Programs.GenX.netOut id θ.2.1 θ.1 θ.2.2 ![1, 0]
        - lam * Updates.nsPoly^[ks] 1 * Real.sign (dl (Programs.GenX.netOut id θ.2.1 θ.1 θ.2.2 ![1, 0]))
          * Real.sqrt ((∑ i, θ.2.2 i ^ 2) / n * ((∑ i, θ.1 i 0 ^ 2) / n))
""",
)

MUON_EPS0_DEGENERATE_NO_LIMIT = Claim(
    name="muon_eps0_degenerate_no_limit",
    used_by=("the ε0 > 0 hypothesis alternative of `muon_mlp_t_steps_limit` is needed. " + _MUON_ENGINE_TIE),
    statement=(_EPS0_SETTING + " Limit in probability as n → ∞ (weights iid N(0, 1): `Programs.matsLaw`). For every ks and "
               "λ ≠ 0: (1) τ*_0 = 0. (2) At ε0 = 0 the executed output after one step has NO limit in probability. (3) At "
               "every ε0 > 0 it tends to 0. Proof: (1) f*_0 = 0 (`momStar_out0`: the limit moment is the integral of an "
               "odd function of ξ_1), so the limit gradient vanishes. (2) By `muon_eps0_one_step` the output is f_0 − λ "
               "s_ks sign(f_0) √(VH): f_0 → 0, V, H → 1 (law of large numbers), so |f_1 − f_0| → |λ| s_ks > 0, while the "
               "output is odd under v ↦ −v, which preserves the law, so any limit would be 0 (`CvP.eq_zero_of_odd`): the "
               "update follows the sign of the CLT-scale fluctuation f_0 = O(n^-1/2), which no NETSOR⊤+ moment carries. "
               "(3) For ε0 > 0 a limit exists (`muon_out_limit_netLaw`, the iid-law form of `muon_frozen_limit`) and is 0 by the same symmetry. Hence `muon_mlp_t_steps_limit` "
               "fails without its τ alternative (`muon_tau_alternative_needed`); τ*_w > 0 is sufficient (`muon_frozen_limit`) "
               "and cannot be dropped. Not claimed: that τ*_w = 0 forces non-convergence (with ℓ' ≡ 0 the update is 0 and "
               "the limit exists)."),
    terms=(),
    lean_identity="""
∀ (ks : ℕ) (lam : ℝ), lam ≠ 0 →
  """ + _TAU0 + """ = 0 ∧
  """ + _no_limit("id", "0") + """ ∧
  (∀ ε0 : ℝ, 0 < ε0 → """ + _limit("id", "ε0", "0") + """)
""",
)

MUON_TAU_ALTERNATIVE_NEEDED = Claim(
    name="muon_tau_alternative_needed",
    used_by=("states that the τ alternative of `muon_mlp_t_steps_limit` cannot be dropped (witness of "
             "`muon_eps0_degenerate_no_limit`). " + _MUON_ENGINE_TIE),
    statement=(_EPS0_SETTING + " At this witness every hypothesis of `muon_mlp_t_steps_limit` except the alternative "
               "holds (act = id, act' = 1, ℓ' = id Lipschitz, act' bounded by 1, ε0 = 0 ≥ 0), the alternative fails "
               "(τ*_0 = 0 and ε0 = 0), and conclusion (3) at t = 1 (the executed output converges to its limit "
               "moment f*_1) fails for every ks and λ ≠ 0."),
    terms=(),
    lean_identity="""
∀ (ks : ℕ) (lam : ℝ), lam ≠ 0 →
  Programs.GenX.Lip id ∧ Programs.GenX.Lip (fun _ : ℝ => (1 : ℝ)) ∧ Programs.GenX.Lip id ∧
  (∃ B : ℝ, ∀ _ : ℝ, |(1 : ℝ)| ≤ B) ∧ (0 : ℝ) ≤ 0 ∧
  ¬ ((0 : ℝ) < 0 ∨ ∀ w < 1, 0 < Programs.GenX.Muon.tauM 1 0 (Programs.GenX.Muon.muMomStar 1 0 ks
      (Programs.GenX.Muon.nzExec 0) id (fun _ => 1) id 0 lam) w) ∧
  ¬ (∀ t ≤ 1, ∀ ε : ℝ, 0 < ε → Filter.Tendsto (fun n => Programs.matsLaw (Programs.GenX.tK 1 + 1) n {Ws | ε ≤
      |""" + _fout("id", "0", "t") + """
        - Programs.GenX.Muon.muMomStar 1 0 ks (Programs.GenX.Muon.nzExec 0) id (fun _ => 1) id 0 lam
            (Programs.GenX.outIdx 1 t)|}) Filter.atTop (nhds 0))
""",
)

MUON_EPS0_DEGENERATE_UNDETERMINED = Claim(
    name="muon_eps0_degenerate_undetermined",
    used_by=("at τ*_w = 0 the limit program need not determine the executed limit at ε0 = 0: the normalisation map "
             "nz cannot be repaired at 0 (the ε0-width rules of `calculus.MUON` avoid the degenerate point). "
             + _MUON_ENGINE_TIE),
    statement=(_EPS0_SETTING + " An existence statement (the losses ℓ'' = |·|, −|·| below are not standard losses; "
               "they are Lipschitz, vanish at 0 and have constant sign elsewhere). For every normalisation map nz "
               "(any function of τ, replacing τ ↦ 1/(√τ + ε0)) and every ℓ'' with ℓ''(0) = 0: (1) the limit row map "
               "(`thetaStarG`, at every stage up to tK 1) and every limit moment of the program with ℓ'' are those of the "
               "squared loss ℓ' = id, since every read of ℓ' in the program is at f*_0 = 0 (`stored_out0`, "
               "`dl_agree`, via `GenX.thetaStarG_congr_at`). Yet the executed outputs differ in the limit: (2) no "
               "limit for ℓ' = id (`muon_eps0_degenerate_no_limit`), (3) the limit −λ s_ks for ℓ'' = |·| and (4) +λ s_ks "
               "for ℓ'' = −|·|, s_ks = `Updates.nsPoly^[ks] 1` ≥ 17/25 (`muon_eps0_one_step`, f_0 → 0, V, H → 1, "
               "f_0 ≠ 0 a.s.). So at ε0 = 0 the executed limit is not a function of the limit program when τ*_0 = 0: it "
               "is governed by the sign of √n f_0, a CLT-scale quantity that no NETSOR⊤+ moment carries."),
    terms=(),
    lean_identity="""
∀ (ks : ℕ) (lam : ℝ), lam ≠ 0 →
  (∀ (nz dl₂ : ℝ → ℝ), dl₂ 0 = 0 →
    (∀ a ≤ Programs.GenX.tK 1, """ + _theta("dl₂") + """ a = """ + _theta("id") + """ a) ∧
    (∀ b < Programs.GenX.tK 1, Programs.GenX.Muon.muMomStar 1 0 ks nz id (fun _ => 1) dl₂ 0 lam b
      = Programs.GenX.Muon.muMomStar 1 0 ks nz id (fun _ => 1) id 0 lam b)) ∧
  """ + _no_limit("id", "0") + """ ∧
  """ + _limit("(fun x => |x|)", "0", "-(lam * Updates.nsPoly^[ks] 1)") + """ ∧
  """ + _limit("(fun x => -|x|)", "0", "lam * Updates.nsPoly^[ks] 1") + """
""",
)

CLAIMS: tuple[Claim, ...] = (MUON_ORTHOGONALISE_CORE, MUON_MLP_T_STEPS_EXECUTED, MUON_MLP_T_STEPS_LIMIT,
                             MUON_MLP_TRAINED_AVERAGES, MUON_MLP_T_STEPS_PIVOTS, MUON_EPS0_ONE_STEP,
                             MUON_EPS0_DEGENERATE_NO_LIMIT, MUON_TAU_ALTERNATIVE_NEEDED,
                             MUON_EPS0_DEGENERATE_UNDETERMINED)

__all__ = claim_exports(globals())
