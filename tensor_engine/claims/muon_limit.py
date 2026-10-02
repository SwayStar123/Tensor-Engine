"""Infinite-width training limits of Muon (the executed Newton-Schulz orthogonalisation) on n x n hidden
matrices, round 3.

Lean: statements generated into `formal/TensorEngine/Generated/MuonLimit.lean`; proofs in
`formal/TensorEngine/Proofs/MuonLimit.lean` (lemmas under `formal/TensorEngine/Proofs/Programs/Muon/`: `Core`
(Newton-Schulz on A R Bᵀ), `Defs` (the program and the executed training), `Rows`, `Exec` (the program IS the
executed training), `PL` (joint pseudo-Lipschitz regularity), `Limit` (the limit)).

With batch size 1 the gradient of the hidden matrix is rank one, δ xᵀ, so Muon's momentum after t steps is A C Bᵀ
with A = [δ_0..δ_t], B = [x_0..x_t]; the Frobenius normalisation and every Newton-Schulz step keep the form A R Bᵀ,
with the small core R a function of the Gram matrices of A and B, i.e. of scalar moments. So T executed Muon steps
are a NETSOR⊤+ program and their infinite-width limit follows from the NETSOR⊤+ master theorem. No rule computes
from these claims (they validate the engine's Muon rules on a concrete network).
"""
from __future__ import annotations

from .core import Claim  # noqa: F401

AREA = "MuonLimit"
LEAN_IMPORTS = ("TensorEngine.Proofs.Programs.Stability.Defs", "TensorEngine.Proofs.Limits.Defs",
                "TensorEngine.Proofs.Programs.General.X.MMom", "TensorEngine.Proofs.Programs.Muon.Defs")
EXTRA_THEOREMS: tuple[str, ...] = ()

_NETWORK = ("Network (`Programs.GenX.netOut`, as in `netsor_mlp_sgd_step_executed`): x ↦ f = ⟨v, act(W act(U x)/√n)⟩_n "
            "computed with `Ops.linear` (U : n x 2, W : n x n stored with multiplier 1/√n, v : n), trained on the "
            "single input x0 = (1, 0) (batch size 1). U and v take μP SGD steps (`netStepU`, `netStepV`, learning rate "
            "η n in this gauge: the engine's SGD exponents). W takes executed Muon steps (`Programs.GenX.Muon.muonStep`, "
            "= tensor_engine/torch_precond.py `_muon` then `EngineOptimizer._step` on its free path: sphere=False, "
            "schedule_free=False, lr_free and anytime off): with the gradient G = ∂L/∂W "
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
               "B_wᵀ x/n (by `muon_orthogonalise_core` with the Gram matrices equal to the program's moments). Not "
               "formalized: that the first column of U (A1/√n) and v (C1/√n) have iid N(0, 1) entries (U's second "
               "column is 0 and never read). Division by 0 reads as 0 in the Lean op: at ε0 = 0 and a zero momentum "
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

MUON_MLP_T_STEPS_LIMIT = Claim(
    name="muon_mlp_t_steps_limit",
    used_by=("validation (tests/test_claims_muon_limit.py): T executed Muon steps on the hidden matrix of an MLP at "
             "the infinite-width limit (proved: under the engine's Muon μP rules the training converges to a "
             "width-independent limit; that Muon's change of h2 in that limit is nonzero, i.e. Θ(1) per coordinate, "
             "is checked numerically, not proved), checked against torch training and the Monte Carlo "
             "limit row map"),
    statement=("Limit in probability as n → ∞ (weights iid N(0, 1): `Programs.matsLaw`), for every T, ks, λ. "
               + _NETWORK + " " + _PROGRAM + " Hypotheses: act, act' (dact), ℓ' (dl) Lipschitz; act injective and "
               "bounded; act' never 0 and not constant; ℓ' never 0; η ≠ 0 (round 2's hypotheses of "
               "`netsor_mlp_t_steps`; tanh with the logistic loss satisfies them, `tanh_logistic_T_hyps`); ε0 ≥ 0; "
               "μ ≠ −1. No hypothesis on the limit. Conclusions: (1) τ*_w > 0 for every w < T, where τ*_w = "
               "`tauM T μ muMomStar w` = tr(C_wᵀ P*_w C_w Q*_w) is the limit of n ‖N_w‖_F² for the Nesterov input N_w, "
               "computed from the EXECUTED program's limit moments (`Programs.GenX.Muon.muMomStar` with nz = nzExec "
               "ε0) (`Programs.GenX.Muon.tau_exec_pos`): P*_w = (E δ_r δ_s), Q*_w = (E x_r x_s) are the limit Gram "
               "matrices of the inputs of the transposed and forward uses of W_0 (`mom_q_gram`, `mom_p_gram`); at the "
               "nonzero pivots they are ℓ ℓᵀ and m mᵀ with ℓ, m the lower-triangular limit Cholesky factors "
               "(`chol_identity`), so τ*_w = Σ_(t,t') (Σ_s c_s ℓ_st m_st')² ≥ (c_w ℓ_ww m_ww)² > 0 (c_w = 1 + μ); "
               "for the executed program by induction on w (τ*_w reads only the cores of steps w' < w, so a clip "
               "below τ*_(<w) is inactive there). (2) Every moment b < tK T and every pseudo-Lipschitz average of the "
               "G-vars of the EXECUTED program, and the executed network's output after t ≤ T Muon steps "
               "(`muon_mlp_t_steps_executed`), converge in probability to the executed program's limit row map "
               "values. Proof: the executed normalisation τ ↦ 1/(√τ + ε0) is not Lipschitz at τ = 0, so the "
               "NETSOR⊤+ master theorem is applied to a clipped program (normalisation 1/(√max(τ, κ) + ε0), κ > 0 "
               "below every τ*_w; a proof device, `nzClip`). The clipped program is jointly pseudo-Lipschitz and "
               "NONDEGENERATE (`Programs.GenX.Muon.muon_nonDegenerate`, round 2's later-use pivot argument: Muon's "
               "terms in h1 and h2 involve only earlier G-vars and the moments), so it converges; it has the same "
               "limit as the executed program (the two agree at the limit moments, `thetaStarG_congr`), and the same "
               "G-vars and moments on the event {τ̂_w ≥ κ for all w < T} (`gvarsT_moment_congr`), whose probability "
               "→ 1. The limit is not GIA: Muon's update enters through the moments and the cores, and W_0 is reused "
               "forward and transposed. Caveat on the engine's unit singular values (`calculus.Orthogonal`): the "
               "limit update A R_w Bᵀ/n has rank w + 1 with the Newton-Schulz image of the normalised singular values "
               "of the Nesterov input; the proved band [0.68, 1.21] after 5 steps (`newton_schulz_band`) needs each "
               "normalised singular value ≥ 7/2500 = 0.0028, and at step 1 of the test configuration the second one "
               "is only 0.0084 (lifted to 0.71); with more aligned gradients or longer horizons a direction can stay "
               "below the band. Not formalized: that the first column of the network's initial U (A1/√n) and v (C1/√n) "
               "(the program's arrays) have iid N(0, 1) entries (U's second column is 0)."),
    terms=(),
    lean_identity="""
∀ (T : ℕ) (μ : ℝ) (ks : ℕ) (act dact dl : ℝ → ℝ) (η lam ε0 : ℝ),
  Programs.GenX.Lip act → Programs.GenX.Lip dact → Programs.GenX.Lip dl → 0 ≤ ε0 → η ≠ 0 →
  Function.Injective act → (∀ x, dact x ≠ 0) → (∃ y1 y2, dact y1 ≠ dact y2) → (∀ f, dl f ≠ 0) →
  (∃ B, ∀ x, |act x| ≤ B) → μ ≠ -1 →
  (∀ w < T, 0 < Programs.GenX.Muon.tauM T μ
      (Programs.GenX.Muon.muMomStar T μ ks (Programs.GenX.Muon.nzExec ε0) act dact dl η lam) w) ∧
    (∀ b < Programs.GenX.tK T, ∀ (ε : ℝ), 0 < ε →
      Filter.Tendsto (fun n => Programs.matsLaw (Programs.GenX.tK T + 1) n {Ws | ε ≤
          |Programs.GenX.Muon.muMo T μ ks (Programs.GenX.Muon.nzExec ε0) act dact dl η lam Ws b
            - Programs.GenX.Muon.muMomStar T μ ks (Programs.GenX.Muon.nzExec ε0) act dact dl η lam b|})
        Filter.atTop (nhds 0)) ∧
    (∀ (f : (Fin (Programs.GenX.tK T) → ℝ) → ℝ) (L : ℝ) (p : ℕ), Limits.PseudoLipschitz f L p → ∀ (ε : ℝ), 0 < ε →
      Filter.Tendsto (fun n => Programs.matsLaw (Programs.GenX.tK T + 1) n {Ws | ε ≤ |(∑ i, f
          (Programs.GenX.Muon.muG T μ ks (Programs.GenX.Muon.nzExec ε0) act dact dl η lam Ws i)) / n
        - ∫ ξ, f (Programs.GenX.zG (Programs.GenX.tMat T) (Programs.GenX.tTr T) (fun _ => 1)
            (Programs.GenX.Muon.muPhi T μ ks (Programs.GenX.Muon.nzExec ε0) act dact dl η lam) (Programs.GenX.tK T)
            (Programs.GenX.thetaStarG (Programs.GenX.tMat T) (Programs.GenX.tTr T) (fun _ => 1)
              (Programs.GenX.Muon.muPhi T μ ks (Programs.GenX.Muon.nzExec ε0) act dact dl η lam)
              (Programs.GenX.Muon.muPsi T μ ks (Programs.GenX.Muon.nzExec ε0) act dact dl η lam)
              (Programs.GenX.tK T) (Programs.GenX.tK T)) ξ) ∂(Programs.stdPi (Programs.GenX.tK T))|})
        Filter.atTop (nhds 0)) ∧
    (∀ t ≤ T, ∀ (ε : ℝ), 0 < ε →
      Filter.Tendsto (fun n => Programs.matsLaw (Programs.GenX.tK T + 1) n {Ws | ε ≤
          |Programs.GenX.netOut act (Programs.GenX.Muon.muState T μ ks act dact dl η lam Ws ε0 t).2.1
              (Programs.GenX.Muon.muState T μ ks act dact dl η lam Ws ε0 t).1
              (Programs.GenX.Muon.muState T μ ks act dact dl η lam Ws ε0 t).2.2.1 ![1, 0]
            - Programs.GenX.Muon.muMomStar T μ ks (Programs.GenX.Muon.nzExec ε0) act dact dl η lam
                (Programs.GenX.outIdx T t)|})
        Filter.atTop (nhds 0))
""",
)

CLAIMS: tuple[Claim, ...] = (MUON_ORTHOGONALISE_CORE, MUON_MLP_T_STEPS_EXECUTED, MUON_MLP_T_STEPS_LIMIT)

__all__ = [name for name, value in list(globals().items()) if isinstance(value, Claim)]
