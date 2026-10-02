"""Infinite-width training limits of Adam (the executed update, with eps) on n x n hidden matrices: entrywise
(outer) nonlinearities of the gradient (Tensor Programs IVb).

Lean: statements generated into `formal/TensorEngine/Generated/AdamLimit.lean`; proofs in
`formal/TensorEngine/Proofs/AdamLimit.lean` (lemmas under `formal/TensorEngine/Proofs/Programs/Adam/`).

The network is the MLP of `netsor_mlp_t_steps`, x -> <v, act(W act(U x)/sqrt(n))>_n (readout multiplier 1/n),
trained on one input by the shipped Adam with the muP learning rates / epsilons of this gauge (U, v: lr eta, eps eps0/n; W: lr eta/sqrt(n),
eps eps0/(n sqrt(n))); tests/test_claims_adam_limit.py checks that this is the engine's muP Adam rule set in
another gauge and validates the limit numerically.
"""
from __future__ import annotations

from .core import Claim

AREA = "AdamLimit"
LEAN_IMPORTS = ("TensorEngine.Proofs.Programs.Adam.Limit",)
EXTRA_THEOREMS: tuple[str, ...] = ()

_NET = ("Network (`Programs.AdamMlp`, configuration `Cfg` = (act, act', ℓ', η, β₁, β₂, ε)): x ↦ "
        "f = ⟨v, act(W act(U x)/√n)⟩_n (`GenX.netOut`, readout multiplier 1/n, U : n × 2, W : n × n, v : n), "
        "trained on x0 = (1, 0) by T steps of the shipped Adam (`torch_precond._adam`: m ← β₁ m + (1 − β₁) g, "
        "w ← β₂ w + (1 − β₂) g·g, update (m/(1 − β₁^t))/(√(w/(1 − β₂^t)) + ε_p) = `Training.adamUpd`), with the μP "
        "learning rates and epsilons of this gauge: lr η, eps ε/n on U and v; lr η/√n, eps ε/(n√n) on W "
        "(`AdamMlp.step`, `AdamMlp.run`); the gradients are `GenX.netGradU/W/V`, the coordinate derivatives of "
        "ℓ(f(x0)) through the executed ops when act' and ℓ' are the derivatives (`netsor_mlp_sgd_step_executed`). "
        "The Lean update reads x/0 as 0, so it is torch's update only when 1 − β₁^t ≠ 0 and 1 − β₂^t ≠ 0 for the "
        "step counts t used (e.g. 0 ≤ β₁ < 1, 0 < β₂ < 1; at β₁ = 1 torch gives nan).")

ADAM_MAP_BOUNDED_LIPSCHITZ = Claim(
    name="adam_map_bounded_lipschitz",
    used_by=("the regularity of Adam's update as an outer nonlinearity (`Outer.Regular`) and as a program "
             "nonlinearity (pseudo-Lipschitz calculus) in `adam_mlp_t_steps_limit`"),
    statement=("For every number of steps t, the shipped Adam update of a gradient history g_0, ..., g_(t-1) "
               "(`AdamMlp.adS` = `Training.adamUpd` of the bias-corrected EMA moments, ε added outside the square "
               "root) is bounded and globally Lipschitz in the history (sup norm), when 0 < β₂ < 1 and ε > 0 (no "
               "condition on β₁; β₁² < β₂ only matters for constants uniform in t). Proof: with M = Σ a_r g_r and "
               "N = √(Σ d_r g_r²) (d_r > 0), |M| ≤ (Σ |a_r|/√d_r) N (Cauchy-Schwarz termwise), so |update| is "
               "bounded, and |N − N'| ≤ (Σ √d_r) ‖g − g'‖, giving a Lipschitz constant of order 1/ε."),
    terms=(),
    lean_identity="""
∀ (c : Programs.AdamMlp.Cfg), 0 < c.β₂ → c.β₂ < 1 → 0 < c.ε → ∀ t : ℕ,
  (∃ B, 0 ≤ B ∧ ∀ g : Fin t → ℝ, |Programs.AdamMlp.adS c g| ≤ B) ∧
  (∃ L, 0 ≤ L ∧ ∀ g g' : Fin t → ℝ, |Programs.AdamMlp.adS c g - Programs.AdamMlp.adS c g'| ≤ L * ‖g - g'‖)
""",
)

ADAM_MLP_T_STEPS_EXECUTED = Claim(
    name="adam_mlp_t_steps_executed",
    used_by=("makes `adam_mlp_t_steps_limit` a statement about T executed Adam steps of the network computed "
             "with `Ops.linear` / `Ops.linearT`"),
    statement=("Exact, every width n, every weight value. " + _NET + " The executed program "
               "(`AdamMlp.Xexec`, a `GenX` program with an abstract input map, `K T = 3T + 4` instructions, layout "
               "`aMat`, `aTr`): every G-var is the executed op on its input, g^k = `Ops.linear (1/√n)` (or "
               "`Ops.linearT` for the transposed uses) of the instruction's matrix applied to phiRow_k of the rows: "
               "x1_t = act(h1_t) at `fI t` (W forward), δh2_t at `bI t` (W transposed, t < T), 1 otherwise; its "
               "events are the exact finite-n OUTER averages: yF_t,i = (1/n) Σ_j (Σ_(s<t) qW_ij(s)) x1_t,j with "
               "qW_ij(s) = adS((δh2_r,i x1_r,j)_(r≤s)) (an entrywise nonlinearity of the gradient history, not a "
               "function of row i alone), f_t = (1/n) Σ_l v_t,l act(h2_t,l), yB_t,j = (1/n) Σ_l (Σ_(s<t) qW_lj(s)) "
               "δh2_t,l. Starting from the program's arrays as weights (`AdamMlp.init`: U = [g0, 0], W = W_0, "
               "v = g1, moments 0), after t ≤ T executed Adam steps (`run_identity`): the output on x0 is "
               "(1/n) Σ_l v_t,l act(h2_t,l), the first layer is h1_t, the second layer h2_t = g^(fI t) − η yF_t, "
               "the readout weights v_t, the backprop signal at h2 is δh2_t = ℓ'(f_t) v_t act'(h2_t) and (t < T) the "
               "one at act(h1) is δx1_t = g^(bI t) − η yB_t, all row functions (`h1`, `h2`, `vv`, `dd`, `d1`) of "
               "the program's rows and events. The proof's invariant: W_t x/√n = W_0 x/√n − η (1/n) Σ_j "
               "(Σ_(s<t) qW_ij(s)) x_j and its transpose, and every Adam moment of U_i0, W_ij, v_i is the EMA of "
               "its gradient history scaled by 1/n, 1/(n√n), 1/n. Not formalized: that U = [A𝟙/√n, 0], "
               "v = C𝟙/√n (row sums of iid N(0, 1) matrices A, C) have iid N(0, 1) entries."),
    terms=(),
    lean_identity="""
∀ (c : Programs.AdamMlp.Cfg) (T : ℕ) {n : ℕ} (Ws : Programs.Idx (Programs.AdamMlp.K T + 1) n → ℝ),
  (∀ (k : ℕ), k < Programs.AdamMlp.K T → ∀ i : Fin n,
    Programs.AdamMlp.aA c T Ws i k = (if Programs.AdamMlp.aTr k then
        Ops.linearT (1 / Real.sqrt n) (Programs.blk Ws (Programs.AdamMlp.aMat T k))
          (fun j => Programs.AdamMlp.phiRow c k (Programs.AdamMlp.aA c T Ws j) (Programs.AdamMlp.aZ c T Ws j))
      else Ops.linear (1 / Real.sqrt n) (Programs.blk Ws (Programs.AdamMlp.aMat T k))
          (fun j => Programs.AdamMlp.phiRow c k (Programs.AdamMlp.aA c T Ws j) (Programs.AdamMlp.aZ c T Ws j))) i) ∧
  (∀ (i : Fin n) (t : ℕ),
    Programs.AdamMlp.aZ c T Ws i (3 * t)
      = (∑ j, (∑ s : Fin t, Programs.AdamMlp.qW c (Programs.AdamMlp.aA c T Ws) (Programs.AdamMlp.aZ c T Ws) i j s)
          * Programs.AdamMlp.x1 c (Programs.AdamMlp.aA c T Ws j) (Programs.AdamMlp.aZ c T Ws j) t) / n ∧
    Programs.AdamMlp.aZ c T Ws i (3 * t + 1)
      = (∑ l, Programs.AdamMlp.vv c (Programs.AdamMlp.aA c T Ws l) (Programs.AdamMlp.aZ c T Ws l) t
          * c.act (Programs.AdamMlp.h2 c (Programs.AdamMlp.aA c T Ws l) (Programs.AdamMlp.aZ c T Ws l) t)) / n ∧
    Programs.AdamMlp.aZ c T Ws i (3 * t + 2)
      = (∑ l, (∑ s : Fin t, Programs.AdamMlp.qW c (Programs.AdamMlp.aA c T Ws) (Programs.AdamMlp.aZ c T Ws) l i s)
          * Programs.AdamMlp.dd c (Programs.AdamMlp.aA c T Ws l) (Programs.AdamMlp.aZ c T Ws l) t) / n) ∧
  (∀ t : ℕ, t ≤ T →
    Programs.GenX.netOut c.act (Programs.AdamMlp.run c (Programs.AdamMlp.init c T Ws) t).W
        (Programs.AdamMlp.run c (Programs.AdamMlp.init c T Ws) t).U
        (Programs.AdamMlp.run c (Programs.AdamMlp.init c T Ws) t).v Programs.AdamMlp.x0
      = (∑ l, Programs.AdamMlp.vv c (Programs.AdamMlp.aA c T Ws l) (Programs.AdamMlp.aZ c T Ws l) t
          * c.act (Programs.AdamMlp.h2 c (Programs.AdamMlp.aA c T Ws l) (Programs.AdamMlp.aZ c T Ws l) t)) / n ∧
    (∀ i, Programs.GenX.netH1 (Programs.AdamMlp.run c (Programs.AdamMlp.init c T Ws) t).U Programs.AdamMlp.x0 i
      = Programs.AdamMlp.h1 c (Programs.AdamMlp.aA c T Ws i) (Programs.AdamMlp.aZ c T Ws i) t) ∧
    (∀ i, Programs.GenX.netH2 c.act (Programs.AdamMlp.run c (Programs.AdamMlp.init c T Ws) t).W
        (Programs.AdamMlp.run c (Programs.AdamMlp.init c T Ws) t).U Programs.AdamMlp.x0 i
      = Programs.AdamMlp.h2 c (Programs.AdamMlp.aA c T Ws i) (Programs.AdamMlp.aZ c T Ws i) t) ∧
    (∀ i, (Programs.AdamMlp.run c (Programs.AdamMlp.init c T Ws) t).v i
      = Programs.AdamMlp.vv c (Programs.AdamMlp.aA c T Ws i) (Programs.AdamMlp.aZ c T Ws i) t) ∧
    (∀ i, Programs.GenX.netDelta2 c.act c.dact c.dl (Programs.AdamMlp.run c (Programs.AdamMlp.init c T Ws) t).W
        (Programs.AdamMlp.run c (Programs.AdamMlp.init c T Ws) t).U
        (Programs.AdamMlp.run c (Programs.AdamMlp.init c T Ws) t).v Programs.AdamMlp.x0 i
      = Programs.AdamMlp.dd c (Programs.AdamMlp.aA c T Ws i) (Programs.AdamMlp.aZ c T Ws i) t) ∧
    (t < T → ∀ j, Programs.GenX.netDx1 c.act c.dact c.dl (Programs.AdamMlp.run c (Programs.AdamMlp.init c T Ws) t).W
        (Programs.AdamMlp.run c (Programs.AdamMlp.init c T Ws) t).U
        (Programs.AdamMlp.run c (Programs.AdamMlp.init c T Ws) t).v Programs.AdamMlp.x0 j
      = Programs.AdamMlp.d1 c (Programs.AdamMlp.aA c T Ws j) (Programs.AdamMlp.aZ c T Ws j) t))
""",
)

ADAM_OUTER_CONSISTENT = Claim(
    name="adam_outer_consistent",
    used_by=("the limit outer functions of `adam_mlp_t_steps_limit` exist (the ideal program is well defined); "
             "non-vacuity of its hypotheses on Fs, Gs"),
    statement=("For every configuration with act, act', ℓ' Lipschitz, act and act' bounded, 0 < β₂ < 1, ε > 0 "
               "(`AdamMlp.Reg`), and every T, the pair of limit outer functions (`Fstar`, `Gstar`, defined by "
               "recursion over the events, `outerRec`) is Lipschitz (`OuterPL`) and CONSISTENT (`Consistent`): "
               "Fs_t(a) = E[Uf_t(a ⊙ X1_(<t)) X1_t] and Gs_t(b) = E[Uf_t(Δ_(<t) ⊙ b) Δ_t] (`Outer.outerLim` of the "
               "Adam outer forms QF, QG, Uf_t(p) = Σ_(s<t) adS(p_0..p_s)), where (X1_r, Δ_r) = (x1_r, δh2_r) of the "
               "limit row (`uStar`, `zStar`) of the ideal program built from the same pair: the NETSOR⊤+ program "
               "(`idealPhi`, `idealPsi`, `GenX.xM`) in which every outer average of `adam_mlp_t_steps_executed` is "
               "replaced by Fs_t / Gs_t of the row, and whose limit is the master theorem's row map "
               "(`GenX.zG … thetaStarG`). Well-founded because the limit law of the instructions an event reads "
               "depends only on the earlier outer functions (`GenX.thetaStarG_congr`, `GenX.zG_lt_congr`)."),
    terms=(),
    lean_identity="""
∀ (c : Programs.AdamMlp.Cfg) (T : ℕ), Programs.AdamMlp.Reg c →
  Programs.AdamMlp.OuterPL (Programs.AdamMlp.Fstar c T) ∧ Programs.AdamMlp.OuterPL (Programs.AdamMlp.Gstar c T) ∧
    Programs.AdamMlp.Consistent c T (Programs.AdamMlp.Fstar c T) (Programs.AdamMlp.Gstar c T)
""",
)

ADAM_MLP_T_STEPS_LIMIT = Claim(
    name="adam_mlp_t_steps_limit",
    used_by=("validation (tests/test_claims_adam_limit.py): the infinite-width limit of T executed μP Adam steps "
             "(entrywise, with ε) of an MLP with an n x n hidden matrix exists and is the ideal NETSOR⊤+ program's "
             "limit (Tensor Programs IVb): under the engine's μP Adam rules the training dynamics of a hidden matrix "
             "trained by Adam have a finite, width-independent limit (O(1)); that the limit moves (Θ(1) feature "
             "learning) is checked numerically, not proved"),
    statement=(_NET + " Hypotheses: act, act', ℓ' Lipschitz; act and act' bounded (tanh with the logistic loss); "
               "0 < β₂ < 1; ε > 0 (`AdamMlp.Reg`); and every TRANSPOSED use bI t (t < T) of W in the ideal program "
               "of the consistent pair (`adam_outer_consistent`) has a nonzero limit pivot (`cholRec` of the stage "
               "limit Gram matrix: the limit backward signal δh2_t keeps a nonzero L² residual after projecting out "
               "the earlier ones; the forward uses need no condition). This implies `GenX.RankStableG`, the "
               "hypothesis of the NETSOR⊤+ moment master theorem (`rankStable_of_pivots`: the forward inputs x1_t "
               "read no moments, since h1_t reads only the transposed outer events Gs_s(x1_(<s)), and "
               "`GenX.rankStableG_of_degMomentFree` handles zero-pivot moment-free uses); the pivot condition is "
               "itself discharged under act injective, act' never 0 and not constant, ℓ' never 0, η ≠ 0, "
               "0 ≤ β₁ < 1 (`adam_transposed_pivots`; tanh with the logistic loss: `adam_mlp_tanh_logistic`). "
               "Then (1) the executed output on x0 after t ≤ T steps converges in probability to "
               "E[v*_t act(h2*_t)] over the limit rows (`uStar`, `zStar` of the ideal program; ξ ~ N(0, I_K)); (2) "
               "every degree-1 pseudo-Lipschitz average (1/n) Σ_i f(q_i) of the executed NETWORK's trained quantities "
               "q ∈ {h1_t = netH1, act(h1_t), h2_t = netH2, v_t, δh2_t = netDelta2 : t ≤ T} after t executed steps "
               "(`netQ`, equal to the rows of `Xexec` by `adam_mlp_t_steps_executed`) converges in probability to "
               "E f(q(limit row)) (`trainQ` on the limit rows), e.g. the first-layer feature change ms(h1_t − h1_0) "
               "and the hidden one. Proof: the executed program "
               "(`adam_mlp_t_steps_executed`) and the ideal one run on the same matrices; by induction over the "
               "instructions every input difference is small in mean square (`Stab.gvars_msClose'`, operator norm "
               "of the Gaussian matrices ≤ 8): row functions are Lipschitz compositions, products of a bounded "
               "factor with one whose ideal version has a bounded fourth moment, random scalars ℓ'(f_t) converging, "
               "and each outer average is close to the same average over the ideal rows (deterministic bound with "
               "mean squares only) which is close to its limit Fs_t / Gs_t of the row (`Outer.outer_lln`, its law "
               "of large numbers being the master theorem with converging moments, `lln_mom`). Given the pivot "
               "condition, no hypothesis on β₁; ε → 0 (pure sign) is excluded."),
    terms=(),
    lean_identity="""
∀ (c : Programs.AdamMlp.Cfg) (T : ℕ), Programs.AdamMlp.Reg c →
  (∀ t < T, Programs.cholRec (Programs.cls (Programs.AdamMlp.aMat T) Programs.AdamMlp.aTr)
    (Programs.GenX.gramG (Programs.AdamMlp.aMat T) Programs.AdamMlp.aTr (fun _ => 1)
      (Programs.AdamMlp.idealPhi c (Programs.AdamMlp.Fstar c T) (Programs.AdamMlp.Gstar c T)) (Programs.AdamMlp.bI t)
      (Programs.GenX.thetaStarG (Programs.AdamMlp.aMat T) Programs.AdamMlp.aTr (fun _ => 1)
        (Programs.AdamMlp.idealPhi c (Programs.AdamMlp.Fstar c T) (Programs.AdamMlp.Gstar c T))
        (Programs.AdamMlp.idealPsi c (Programs.AdamMlp.Fstar c T) (Programs.AdamMlp.Gstar c T)) (Programs.AdamMlp.K T)
        (Programs.AdamMlp.bI t))) (Programs.AdamMlp.bI t) (Programs.AdamMlp.bI t) ≠ 0) →
  (∀ t : ℕ, t ≤ T → ∀ ε : ℝ, 0 < ε →
    Filter.Tendsto (fun n => Programs.matsLaw (Programs.AdamMlp.K T + 1) n {Ws | ε ≤ |Programs.GenX.netOut c.act
        (Programs.AdamMlp.run c (Programs.AdamMlp.init c T Ws) t).W
        (Programs.AdamMlp.run c (Programs.AdamMlp.init c T Ws) t).U
        (Programs.AdamMlp.run c (Programs.AdamMlp.init c T Ws) t).v Programs.AdamMlp.x0
      - ∫ ξ, Programs.AdamMlp.vv c (Programs.AdamMlp.uStar c T (Programs.AdamMlp.Fstar c T) (Programs.AdamMlp.Gstar c T) ξ)
            (Programs.AdamMlp.zStar c T (Programs.AdamMlp.Fstar c T) (Programs.AdamMlp.Gstar c T) ξ) t
          * c.act (Programs.AdamMlp.h2 c
            (Programs.AdamMlp.uStar c T (Programs.AdamMlp.Fstar c T) (Programs.AdamMlp.Gstar c T) ξ)
            (Programs.AdamMlp.zStar c T (Programs.AdamMlp.Fstar c T) (Programs.AdamMlp.Gstar c T) ξ) t)
          ∂(Programs.stdPi (Programs.AdamMlp.K T))|}) Filter.atTop (nhds 0)) ∧
  (∀ {D : ℕ} (sel : Fin D → Fin 5 × ℕ), (∀ d, (sel d).2 ≤ T) → ∀ (f : (Fin D → ℝ) → ℝ) (L : ℝ),
    Limits.PseudoLipschitz f L 1 → ∀ ε : ℝ, 0 < ε →
    Filter.Tendsto (fun n => Programs.matsLaw (Programs.AdamMlp.K T + 1) n {Ws | ε ≤ |(∑ i, f fun d =>
        Programs.AdamMlp.netQ c T Ws (sel d).1 (sel d).2 i) / n
      - ∫ ξ, f (fun d => Programs.AdamMlp.trainQ c (sel d).1 (sel d).2
            (Programs.AdamMlp.uStar c T (Programs.AdamMlp.Fstar c T) (Programs.AdamMlp.Gstar c T) ξ)
            (Programs.AdamMlp.zStar c T (Programs.AdamMlp.Fstar c T) (Programs.AdamMlp.Gstar c T) ξ))
          ∂(Programs.stdPi (Programs.AdamMlp.K T))|}) Filter.atTop (nhds 0))
""",
)

_PIVOT = """Programs.cholRec (Programs.cls (Programs.AdamMlp.aMat T) Programs.AdamMlp.aTr)
      (Programs.GenX.gramG (Programs.AdamMlp.aMat T) Programs.AdamMlp.aTr (fun _ => 1)
        (Programs.AdamMlp.idealPhi c (Programs.AdamMlp.Fstar c T) (Programs.AdamMlp.Gstar c T)) (Programs.AdamMlp.bI t)
        (Programs.GenX.thetaStarG (Programs.AdamMlp.aMat T) Programs.AdamMlp.aTr (fun _ => 1)
          (Programs.AdamMlp.idealPhi c (Programs.AdamMlp.Fstar c T) (Programs.AdamMlp.Gstar c T))
          (Programs.AdamMlp.idealPsi c (Programs.AdamMlp.Fstar c T) (Programs.AdamMlp.Gstar c T)) (Programs.AdamMlp.K T)
          (Programs.AdamMlp.bI t))) (Programs.AdamMlp.bI t) (Programs.AdamMlp.bI t) ≠ 0"""

ADAM_TRANSPOSED_PIVOTS = Claim(
    name="adam_transposed_pivots",
    used_by="discharges the pivot hypothesis of `adam_mlp_t_steps_limit` (with `adam_mlp_tanh_logistic`)",
    statement=("For the ideal Adam program of the consistent pair (`adam_outer_consistent`), every transposed use "
               "bI t (t < T) of W has a nonzero limit pivot, under: `Reg c`; η ≠ 0; act injective; act' never 0 and "
               "not constant; ℓ' never 0; 0 ≤ β₁ < 1 (`AdamMlp.pivot_bI_star`, Adam/Pivots.lean). Proof (the "
               "argument of `netsor_mlp_t_steps` for SGD): bI 0 and fI 0 are first uses of their class "
               "(`GenX.pivot_first_ne`: the limit input is nonzero somewhere); from step 1 on they are later-use "
               "pivots (`netsor_later_use_pivot`): the forward input x1_t depends on the Gaussian coordinate of the "
               "transposed use bI (t − 1) through h1_t (act injective, act' ≠ 0, and Adam's update separates g from "
               "−g in its newest gradient entry when 0 ≤ β₁ < 1, `piv_adS_flip`), and the transposed input δh2_t "
               "depends on that of the forward use fI t through act'(h2_t) (act' not constant, v_t ≠ 0 at a row with "
               "large v_0)."),
    terms=(),
    lean_identity="""
∀ (c : Programs.AdamMlp.Cfg) (T : ℕ), Programs.AdamMlp.Reg c → c.η ≠ 0 → Function.Injective c.act →
  (∀ x, c.dact x ≠ 0) → (∃ y1 y2, c.dact y1 ≠ c.dact y2) → (∀ f, c.dl f ≠ 0) → 0 ≤ c.β₁ → c.β₁ < 1 →
  ∀ t < T, """ + _PIVOT + "\n",
)

ADAM_MLP_TANH_LOGISTIC = Claim(
    name="adam_mlp_tanh_logistic",
    used_by=("non-vacuity of `adam_mlp_t_steps_limit`: for tanh with the logistic loss the infinite-width limit of "
             "T executed μP Adam steps holds with no hypothesis beyond the hyperparameter ranges η ≠ 0, "
             "0 ≤ β₁ < 1, 0 < β₂ < 1, ε > 0"),
    statement=("Configuration c = (tanh, 1 − tanh², ℓ' of the logistic loss ℓ(f) = log(1 + e^(−f)) "
               "(`GenX.dlogistic`), η, β₁, β₂, ε) with η ≠ 0, 0 ≤ β₁ < 1, 0 < β₂ < 1, ε > 0 (`AdamMlp.tanhCfg`): "
               "`Reg c` holds (tanh, tanh', ℓ' Lipschitz, |tanh| ≤ 1, |tanh'| ≤ 1), every transposed pivot is nonzero "
               "(`adam_transposed_pivots`: tanh injective, tanh' > 0 and not constant, ℓ' < 0), and so, for every T, "
               "the executed output of the network after t ≤ T μP Adam steps (`adam_mlp_t_steps_executed`) "
               "converges in probability to E[v*_t tanh(h2*_t)] over the limit rows of the ideal program, and every "
               "degree-1 pseudo-Lipschitz average of the network's trained quantities converges "
               "(`adam_mlp_t_steps_limit`): no hypothesis beyond these hyperparameter ranges. Not formalized: that "
               "U = [A𝟙/√n, 0], v = C𝟙/√n (row sums of iid N(0, 1) matrices) have iid N(0, 1) entries (the network "
               "is initialized from the program's Gaussian arrays, `AdamMlp.init`)."),
    terms=(),
    lean_identity="""
∀ (η β₁ β₂ e0 : ℝ) (T : ℕ), η ≠ 0 → 0 ≤ β₁ → β₁ < 1 → 0 < β₂ → β₂ < 1 → 0 < e0 →
  let c := Programs.AdamMlp.Cfg.mk Real.tanh (fun y => 1 - Real.tanh y ^ 2) Programs.GenX.dlogistic η β₁ β₂ e0
  Programs.AdamMlp.Reg c ∧ (∀ t < T, """ + _PIVOT + """) ∧
  (∀ t : ℕ, t ≤ T → ∀ ε : ℝ, 0 < ε →
    Filter.Tendsto (fun n => Programs.matsLaw (Programs.AdamMlp.K T + 1) n {Ws | ε ≤ |Programs.GenX.netOut c.act
        (Programs.AdamMlp.run c (Programs.AdamMlp.init c T Ws) t).W
        (Programs.AdamMlp.run c (Programs.AdamMlp.init c T Ws) t).U
        (Programs.AdamMlp.run c (Programs.AdamMlp.init c T Ws) t).v Programs.AdamMlp.x0
      - ∫ ξ, Programs.AdamMlp.vv c (Programs.AdamMlp.uStar c T (Programs.AdamMlp.Fstar c T) (Programs.AdamMlp.Gstar c T) ξ)
            (Programs.AdamMlp.zStar c T (Programs.AdamMlp.Fstar c T) (Programs.AdamMlp.Gstar c T) ξ) t
          * c.act (Programs.AdamMlp.h2 c
            (Programs.AdamMlp.uStar c T (Programs.AdamMlp.Fstar c T) (Programs.AdamMlp.Gstar c T) ξ)
            (Programs.AdamMlp.zStar c T (Programs.AdamMlp.Fstar c T) (Programs.AdamMlp.Gstar c T) ξ) t)
          ∂(Programs.stdPi (Programs.AdamMlp.K T))|}) Filter.atTop (nhds 0)) ∧
  (∀ {D : ℕ} (sel : Fin D → Fin 5 × ℕ), (∀ d, (sel d).2 ≤ T) → ∀ (f : (Fin D → ℝ) → ℝ) (L : ℝ),
    Limits.PseudoLipschitz f L 1 → ∀ ε : ℝ, 0 < ε →
    Filter.Tendsto (fun n => Programs.matsLaw (Programs.AdamMlp.K T + 1) n {Ws | ε ≤ |(∑ i, f fun d =>
        Programs.AdamMlp.netQ c T Ws (sel d).1 (sel d).2 i) / n
      - ∫ ξ, f (fun d => Programs.AdamMlp.trainQ c (sel d).1 (sel d).2
            (Programs.AdamMlp.uStar c T (Programs.AdamMlp.Fstar c T) (Programs.AdamMlp.Gstar c T) ξ)
            (Programs.AdamMlp.zStar c T (Programs.AdamMlp.Fstar c T) (Programs.AdamMlp.Gstar c T) ξ))
          ∂(Programs.stdPi (Programs.AdamMlp.K T))|}) Filter.atTop (nhds 0))
""",
)

CLAIMS: tuple[Claim, ...] = (ADAM_MAP_BOUNDED_LIPSCHITZ, ADAM_MLP_T_STEPS_EXECUTED, ADAM_OUTER_CONSISTENT,
                             ADAM_MLP_T_STEPS_LIMIT, ADAM_TRANSPOSED_PIVOTS, ADAM_MLP_TANH_LOGISTIC)

__all__ = [name for name, value in list(globals().items()) if isinstance(value, Claim)]
