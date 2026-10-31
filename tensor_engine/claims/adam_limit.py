"""Infinite-width training limits of Adam (the executed update, with eps) on n x n hidden matrices: entrywise
(outer) nonlinearities of the gradient (Tensor Programs IVb).

Lean: statements generated into `formal/TensorEngine/Generated/AdamLimit.lean`; proofs in
`formal/TensorEngine/Proofs/AdamLimit.lean` (lemmas under `formal/TensorEngine/Proofs/Programs/Adam/`).

The network is the MLP of `netsor_mlp_t_steps`, x -> <v, act(W act(U x)/sqrt(n))>_n (readout multiplier 1/n),
trained on the single input x0 = (1, 0) by the shipped Adam with the muP learning rates / epsilons of this gauge (U, v: lr eta, eps eps0/n; W: lr eta/sqrt(n),
eps eps0/(n sqrt(n))); tests/test_claims_adam_limit.py checks that this is the engine's muP Adam rule set in
another gauge and validates the limit numerically.
"""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "AdamLimit"
LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.Data.Real.Sign", "TensorEngine.Proofs.Programs.Adam.Eps0SignProg",
                                 "TensorEngine.Proofs.Programs.Adam.Pivots")
EXTRA_THEOREMS: tuple[str, ...] = ()

_NET = ("Network (`Programs.AdamMlp`, configuration `Cfg` = (act, act', ℓ', η, β₁, β₂, ε)): x ↦ "
        "f = ⟨v, act(W act(U x)/√n)⟩_n (`GenX.netOut`, readout multiplier 1/n, U : n × 2, W : n × n, v : n), "
        "trained on x0 = (1, 0) by T steps of the shipped Adam (`calculus.Elementwise.execute`: m ← β₁ m + (1 − β₁) g, "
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
               "its gradient history scaled by 1/n, 1/(n√n), 1/n. The iid N(0, 1) network initialization: "
               "`adam_mlp_t_steps_network_law`."),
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
    statement=("For every configuration with act and ℓ' Lipschitz, 0 < β₂ < 1, ε > 0 (`AdamMlp.RegA`) and act' a "
               "well-formed piecewise expression e (`NonSmooth.PExpr`: pseudo-Lipschitz functions and unit steps, so "
               "act' may jump, e.g. relu' = step(var 0); a Lipschitz act' is `fnE act' (var 0)`), and every T, the pair "
               "of limit outer functions (`Fstar`, `Gstar`, defined by recursion over the events, `recPair`) is "
               "Lipschitz (`OuterPL`) and CONSISTENT (`Consistent`): "
               "Fs_t(a) = E[Uf_t(a ⊙ X1_(<t)) X1_t] and Gs_t(b) = E[Uf_t(Δ_(<t) ⊙ b) Δ_t] (`Outer.outerLim` of the "
               "Adam outer forms QF, QG, Uf_t(p) = Σ_(s<t) adS(p_0..p_s)), where (X1_r, Δ_r) = (x1_r, δh2_r) of the "
               "limit row (`uStar`, `zStar`) of the ideal program built from the same pair: the NETSOR⊤+ program "
               "(`idealPhi`, `idealPsi`, `GenX.xM`) in which every outer average of `adam_mlp_t_steps_executed` is "
               "replaced by Fs_t / Gs_t of the row, and whose limit is the master theorem's row map "
               "(`GenX.zG … thetaStarG`). Well-founded because the limit law of the instructions an event reads "
               "depends only on the earlier outer functions (`GenX.thetaStarG_congr`, `GenX.zG_lt_congr`). Lipschitz "
               "with act and act' unbounded or discontinuous: the rows x1_r, δh2_r are piecewise expressions of the "
               "limit row map (no atom condition), measurable with polynomial growth (`NonSmooth.ProgWF.pb_row`), hence "
               "square integrable, so the limit of an outer average of the Adam form is Lipschitz in the outer row "
               "(`Outer.outerLim_pl`)."),
    terms=(),
    lean_identity="""
∀ (c : Programs.AdamMlp.Cfg) (T : ℕ) (e : Programs.GenX.NonSmooth.PExpr 1), Programs.AdamMlp.RegA c → e.WF →
  (∀ x, e.eval ![x] = c.dact x) →
  Programs.AdamMlp.OuterPL (Programs.AdamMlp.Fstar c T) ∧ Programs.AdamMlp.OuterPL (Programs.AdamMlp.Gstar c T) ∧
    Programs.AdamMlp.Consistent c T (Programs.AdamMlp.Fstar c T) (Programs.AdamMlp.Gstar c T)
""",
)

_LIMIT = """  (∀ t : ℕ, t ≤ T → ∀ ε : ℝ, 0 < ε →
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
"""

_PROOF = ("Proof: the executed program (`adam_mlp_t_steps_executed`) is compared with the FROZEN ideal program, whose "
          "inputs read the limit moments m* in place of their own (`GenX.phiFrozen`): with act' = e it is a program "
          "with piecewise nonlinearities, moment-free, whose kinks are the kinks of e along h1*_r, h2*_r "
          "(`AdamMlp.kinksBelow_top`), so by the piecewise master theorem its rows obey the LLN for every row "
          "functional that is piecewise at the limit point, with NO pivot hypothesis "
          "(`NonSmooth.frozen_rows_lln_pw`, from `NonSmooth.lln_frozen_expr`), with the limit rows of the moment "
          "program (`GenX.thetaStar_frozen`). Both run on the same matrices; by induction over the instructions every "
          "input difference is small in mean square (`Stab.gvars_msClose'`, operator norm of the Gaussian matrices "
          "≤ 8, `GenX.rows_close`): row functions are Lipschitz compositions; act' of a close pre-activation is close "
          "(`NonSmooth.rowClose_expr`: through each unit step of e by the tent bound ms(heav X − heav X') ≤ "
          "avg tent_δ(X') + ms(X − X')/δ², small because the limit has no atom at the kink, `GenX.RowsLLN.rowClose_heav`); "
          "products of a bounded factor (act') with one whose ideal version has a bounded fourth moment; the output "
          "event is an average of a product of two unbounded close factors (`GenX.RowsLLN.avg_mul_close`); the random "
          "scalars ℓ'(f_t) converge to ℓ'(m*_(oI t)) (`mStar_oI`); each outer average is close to the same average "
          "over the ideal rows (mean squares only) which is close to its limit Fs_t / Gs_t of the row "
          "(`Outer.outer_lln`, with the rows square integrable). No hypothesis on β₁; ε → 0 (pure sign) is excluded "
          "(ε > 0 makes Adam's update Lipschitz in the gradient history). Not covered: test functions of degree > 1 "
          "(`adam_net_avg_degree`).")

_CONCL = ("Then (1) the executed output on x0 after t ≤ T steps converges in probability to E[v*_t act(h2*_t)] over "
          "the limit rows (`uStar`, `zStar` of the ideal program of the constructed pair (`Fstar`, `Gstar`, "
          "`adam_outer_consistent`); ξ ~ N(0, I_K)); (2) every degree-1 pseudo-Lipschitz average (1/n) Σ_i f(q_i) of "
          "the executed NETWORK's trained quantities q ∈ {h1_t = netH1, act(h1_t), h2_t = netH2, v_t, δh2_t = "
          "netDelta2 : t ≤ T} after t executed steps (`netQ`, equal to the rows of `Xexec` by "
          "`adam_mlp_t_steps_executed`) converges in probability to E f(q(limit row)) (`trainQ` on the limit rows), "
          "e.g. the first-layer feature change ms(h1_t − h1_0) and the hidden one. ")

ADAM_MLP_PW_LIMIT = Claim(
    name="adam_mlp_pw_limit",
    used_by=("the act-generic Adam limit: under the engine's μP Adam rules T executed Adam steps of an MLP with an n x n "
             "hidden matrix (act' piecewise) have a width-independent limit; `adam_mlp_t_steps_limit` (Lipschitz act') "
             "and the relu limits (`adam_relu_t_steps_limit`, act' = relu' = step(var 0)) are its instances"),
    statement=(_NET + " Hypotheses: act and ℓ' Lipschitz, 0 < β₂ < 1, ε > 0 (`AdamMlp.RegA`); act' bounded and equal "
               "to e, a piecewise expression whose function nodes are Lipschitz (`NonSmooth.PExpr.LipWF`: Lipschitz "
               "maps and unit steps 1[κ > 0], relu'(0) = 0 as torch); NO ATOM of e along the limit pre-activations it "
               "is applied to (`AdamMlp.KinkFree`: every step of e has P(κ(h1*_r) = 0) = 0 for r < T and "
               "P(κ(h2*_t) = 0) = 0 for t ≤ T under the limit law). act need not be bounded. NO pivot or rank "
               "condition. The no-atom hypothesis is a sufficient proof device (`rowClose_expr` needs it), not a claim "
               "that the limit fails without it: without it the limit is not proved. " + _CONCL + _PROOF),
    terms=(),
    lean_identity="""
∀ (c : Programs.AdamMlp.Cfg) (T : ℕ) (e : Programs.GenX.NonSmooth.PExpr 1), Programs.AdamMlp.RegA c →
  (∃ B, ∀ x, |c.dact x| ≤ B) → e.LipWF → (∀ x, e.eval ![x] = c.dact x) →
  Programs.AdamMlp.KinkFree c T e (Programs.AdamMlp.Fstar c T) (Programs.AdamMlp.Gstar c T) →
""" + _LIMIT,
)

ADAM_MLP_T_STEPS_LIMIT = Claim(
    name="adam_mlp_t_steps_limit",
    used_by=("validation (tests/test_claims_adam_limit.py): the infinite-width limit of T executed μP Adam steps "
             "(entrywise, with ε) of an MLP with an n x n hidden matrix exists and is the ideal NETSOR⊤+ program's "
             "limit (Tensor Programs IVb): under the engine's μP Adam rules the training dynamics of a hidden matrix "
             "trained by Adam have a finite, width-independent limit (O(1)); that the limit moves (Θ(1) feature "
             "learning) is checked numerically, not proved"),
    statement=(_NET + " Hypotheses: act, act', ℓ' Lipschitz; act' bounded; 0 < β₂ < 1; ε > 0 (`AdamMlp.RegA`). act "
               "need not be bounded (e.g. act' bounded and Lipschitz, as for SiLU or GELU). NO pivot or rank condition "
               "(zero limit pivots, e.g. of the transposed uses when the limit backward signals are dependent, are "
               "allowed). The instance of `adam_mlp_pw_limit` with the step-free expression e = `fnE act' (var 0)`, "
               "which has no kink. " + _CONCL + _PROOF),
    terms=(),
    lean_identity="""
∀ (c : Programs.AdamMlp.Cfg) (T : ℕ), Programs.AdamMlp.RegA c → (∃ B, ∀ x, |c.dact x| ≤ B) →
  Programs.GenX.Lip c.dact →
""" + _LIMIT,
)

PIVOT = """Programs.cholRec (Programs.cls (Programs.AdamMlp.aMat T) Programs.AdamMlp.aTr)
      (Programs.GenX.gramG (Programs.AdamMlp.aMat T) Programs.AdamMlp.aTr (fun _ => 1)
        (Programs.AdamMlp.idealPhi c (Programs.AdamMlp.Fstar c T) (Programs.AdamMlp.Gstar c T)) (Programs.AdamMlp.bI t)
        (Programs.GenX.thetaStarG (Programs.AdamMlp.aMat T) Programs.AdamMlp.aTr (fun _ => 1)
          (Programs.AdamMlp.idealPhi c (Programs.AdamMlp.Fstar c T) (Programs.AdamMlp.Gstar c T))
          (Programs.AdamMlp.idealPsi c (Programs.AdamMlp.Fstar c T) (Programs.AdamMlp.Gstar c T)) (Programs.AdamMlp.K T)
          (Programs.AdamMlp.bI t))) (Programs.AdamMlp.bI t) (Programs.AdamMlp.bI t) ≠ 0"""

# The activation / loss / optimizer class of `adam_transposed_pivots` (c : Cfg, Reg c given).
PIVOT_CLASS = """c.η ≠ 0 → Function.Injective c.act → (∀ x, c.dact x ≠ 0) → (∃ y1 y2, c.dact y1 ≠ c.dact y2) →
  (∀ t < T, c.dl (Programs.AdamMlp.fLim c T (Programs.AdamMlp.Fstar c T) (Programs.AdamMlp.Gstar c T) t) ≠ 0) →
  0 ≤ c.β₁ → c.β₁ < 1 →"""

ADAM_TRANSPOSED_PIVOTS = Claim(
    name="adam_transposed_pivots",
    used_by=("structure of the limit of `adam_mlp_t_steps_limit` (which needs no pivots): the limit backward "
             "signals δh2*_t (t < T) are linearly independent in L² (with `adam_mlp_tanh_logistic`)"),
    statement=("For the ideal Adam program of the consistent pair (`adam_outer_consistent`), every transposed use "
               "bI t (t < T) of W has a nonzero limit pivot, under: `Reg c`; η ≠ 0; act injective; act' never 0 and "
               "not constant; ℓ' ≠ 0 at the limit outputs f*_t = `AdamMlp.fLim`, t < T (implied by ℓ' never 0; a "
               "proof device: the transposed pivot reads ℓ'(f*_t)); 0 ≤ β₁ < 1 (`AdamMlp.pivot_bI_star`, Adam/Pivots.lean). Proof (the "
               "argument of `netsor_mlp_t_steps` for SGD): bI 0 and fI 0 are first uses of their class "
               "(`GenX.pivot_first_ne`: the limit input is nonzero somewhere); from step 1 on they are later-use "
               "pivots (`netsor_later_use_pivot`): the forward input x1_t depends on the Gaussian coordinate of the "
               "transposed use bI (t − 1) through h1_t (act injective, act' ≠ 0, and Adam's update separates g from "
               "−g in its newest gradient entry when 0 ≤ β₁ < 1, `piv_adS_flip`), and the transposed input δh2_t "
               "depends on that of the forward use fI t through act'(h2_t) (act' not constant, v_t ≠ 0 at a row with "
               "large v_0)."),
    terms=(),
    lean_identity="""
∀ (c : Programs.AdamMlp.Cfg) (T : ℕ), Programs.AdamMlp.Reg c → """ + PIVOT_CLASS + """
  ∀ t < T, """ + PIVOT + "\n",
)

ADAM_MLP_TANH_LOGISTIC = Claim(
    name="adam_mlp_tanh_logistic",
    used_by=("non-vacuity of `adam_mlp_t_steps_limit` and `adam_mlp_t_steps_network_law` (tanh with the logistic "
             "loss, every η and β₁) and of `adam_transposed_pivots`"),
    statement=("Configuration c = (tanh, 1 − tanh², ℓ' of the logistic loss ℓ(f) = log(1 + e^(−f)) "
               "(`GenX.dlogistic`), η, β₁, β₂, ε) with 0 < β₂ < 1, ε > 0 (`AdamMlp.tanhCfg`): `Reg c` holds (tanh, "
               "tanh', ℓ' Lipschitz, |tanh| ≤ 1, |tanh'| ≤ 1), so the limits of `adam_mlp_t_steps_limit` hold for "
               "every η and β₁ (for Lean's update; it is torch's when 1 − β₁^t ≠ 0); if also η ≠ 0 and "
               "0 ≤ β₁ < 1, every transposed pivot is nonzero (`adam_transposed_pivots`: tanh injective, tanh' > 0 "
               "and not constant, ℓ' < 0)."),
    terms=(),
    lean_identity="""
∀ (η β₁ β₂ e0 : ℝ) (T : ℕ), 0 < β₂ → β₂ < 1 → 0 < e0 →
  let c := Programs.AdamMlp.Cfg.mk Real.tanh (fun y => 1 - Real.tanh y ^ 2) Programs.GenX.dlogistic η β₁ β₂ e0
  Programs.AdamMlp.Reg c ∧ (η ≠ 0 → 0 ≤ β₁ → β₁ < 1 → ∀ t < T, """ + PIVOT + """)
""",
)

_EPS0_SETTING = (
    "Setting (`AdamMlp.eps0Cfg`): act = tanh, act' = 1 − tanh², ℓ' = id (the squared loss ℓ(f) = f²/2, target 0, so "
    "ℓ'(f*_0) = 0 at the limit: every limit gradient vanishes), any η, β₁, β₂, ε, the μP rules of `AdamMlp.step` (eps ε/n "
    "on v); β₁ ≠ 1 and β₂ ≠ 1 only make bias correction 1 − β^1 nonzero.")

_EPS0_LET = """let c := fun ε : ℝ => (Programs.AdamMlp.Cfg.mk Real.tanh (fun y => 1 - Real.tanh y ^ 2) id η β₁ β₂ ε)
  let sel : Fin 3 → Fin 5 × ℕ := ![(3, 0), (3, 1), (2, 0)]
  let f : (Fin 3 → ℝ) → ℝ := fun u => (u 0 - u 1) * Real.tanh (u 2)"""

_EPS0_MATS = """Filter.Tendsto (fun n => Programs.matsLaw (Programs.AdamMlp.K 1 + 1) n {Ws | ε ≤ |(∑ i, f fun d =>
        Programs.AdamMlp.netQ (c @E) 1 Ws (sel d).1 (sel d).2 i) / n - @L|}) Filter.atTop (nhds 0)"""

_EPS0_NET = """Filter.Tendsto (fun n => Programs.GenX.netLawD 2 n {θ | ε ≤ |(∑ i, f fun d =>
        Programs.AdamMlp.stateQ (c @E) (Programs.AdamMlp.run (c @E) (Programs.AdamMlp.networkState θ) (sel d).2)
          (sel d).1 i) / n - @L|}) Filter.atTop (nhds 0)"""

ADAM_EPS0_SIGN_STEP = Claim(
    name="adam_eps0_sign_step",
    used_by=("`adam_eps0_degenerate_no_limit`: the exact one-step update at ε = 0 is the sign update, which follows the "
             "sign of the output at init; the shipped optimizer's ε = 0 step is checked in "
             "tests/test_claims_adam_limit.py"),
    statement=(_EPS0_SETTING + " Exact, every width n and weights θ = (U, W, v): after one Adam step from zero "
               "moments the readout weight is v_i − η g_i/(|g_i| + ε/n), g_i = ℓ'(f_0) act(h2_0,i)/n = `netGradV` "
               "(bias correction cancels the moments' scale: `Training.adamUpd` of ((1−β₁) g, (1−β₂) g²) at t = 1); at "
               "ε = 0 this is v_i − η sign(f_0 tanh(h2_0,i)). Lean reads 0/0 as 0 where g_i = 0, i.e. where "
               "f_0 tanh(h2_0,i) = 0 (torch gives NaN there); the part f_0 = 0 is null (`netLawD_out0_null`)."),
    terms=(),
    lean_identity="""
∀ (η β₁ β₂ ε : ℝ), β₁ ≠ 1 → β₂ ≠ 1 →
  let c := Programs.AdamMlp.Cfg.mk Real.tanh (fun y => 1 - Real.tanh y ^ 2) id η β₁ β₂ ε
  ∀ {n : ℕ} (θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)) (i : Fin n),
    (Programs.AdamMlp.run c (Programs.AdamMlp.networkState θ) 1).v i
      = θ.2.2 i - η * (Programs.GenX.netGradV Real.tanh id θ.2.1 θ.1 θ.2.2 ![1, 0] i
          / (|Programs.GenX.netGradV Real.tanh id θ.2.1 θ.1 θ.2.2 ![1, 0] i| + ε / n)) ∧
    (ε = 0 → (Programs.AdamMlp.run c (Programs.AdamMlp.networkState θ) 1).v i
      = θ.2.2 i - η * Real.sign (Programs.GenX.netOut Real.tanh θ.2.1 θ.1 θ.2.2 ![1, 0]
          * Real.tanh (Programs.GenX.netH2 Real.tanh θ.2.1 θ.1 ![1, 0] i)))
""",
)

ADAM_EPS0_DEGENERATE_NO_LIMIT = Claim(
    name="adam_eps0_degenerate_no_limit",
    used_by=("the hypothesis ε > 0 of `adam_mlp_t_steps_limit` cannot be removed: the witness (tanh, T = 1, ℓ' = id with "
             "target 0, so ℓ'(f*_0) = 0) has no limit at ε = 0; the limit can fail at a degenerate limit gradient "
             "(it need not, e.g. ℓ' ≡ 0); the shipped optimizer's ε = 0 step is checked in "
             "tests/test_claims_adam_limit.py"),
    statement=(_EPS0_SETTING + " Test: f(u) = (u_0 − u_1) tanh(u_2) (pseudo-Lipschitz of degree 1) on the selection "
               "sel = (v_0, v_1, h2_0), i.e. the average of (v_0 − v_1) tanh(h2_0) over the neurons, T = 1: exactly "
               "conclusion (2) of `adam_mlp_t_steps_limit` (the `netQ` average under `matsLaw`). (1) At ε = 0 and "
               "η ≠ 0 it has NO limit in probability, for any L: it is η sign(f_0) ⟨|tanh h2_0|⟩_n "
               "(`adam_eps0_sign_step`) with ⟨|tanh h2_0|⟩_n → L0 > 0 and f_0 odd under v ↦ −v (`CvP.eq_zero_of_odd`). "
               "(2) For every ε > 0 and "
               "0 < β₂ < 1 the limit exists (`adam_net_avg_limit`) and is 0, by the same oddness. (3) At every "
               "width n and every network the test average at ε tends to its value at ε = 0 as ε → 0⁺ (Adam's first "
               "update g/(|g| + ε/n) → sign g, also where g = 0). So for every ε > 0 the test tends to 0 in "
               "probability, the ε → 0⁺ limit exists at each width, and the width limit at ε = 0 does not exist; the "
               "limit in probability at ε = 0 is not the limit of the ε > 0 ones. At a nondegenerate limit gradient "
               "(ℓ'(0) ≠ 0) the T = 1 limit at ε = 0 exists (`adam_eps0_one_step_limit`); T ≥ 2 is open."),
    terms=(),
    lean_identity="""
∀ (η β₁ β₂ : ℝ),
  """ + _EPS0_LET + """
  (∃ L', Limits.PseudoLipschitz f L' 1) ∧
  (η ≠ 0 → β₁ ≠ 1 → β₂ ≠ 1 → ∀ L : ℝ, ¬ ∀ ε : ℝ, 0 < ε →
    """ + _EPS0_MATS.replace("@E", "0").replace("@L", "L") + """) ∧
  (0 < β₂ → β₂ < 1 → ∀ e : ℝ, 0 < e → ∀ ε : ℝ, 0 < ε →
    """ + _EPS0_MATS.replace("@E", "e").replace("@L", "0") + """) ∧
  (β₁ ≠ 1 → β₂ ≠ 1 → ∀ {n : ℕ} (θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)),
    Filter.Tendsto (fun e : ℝ => (∑ i, f fun d => Programs.AdamMlp.stateQ (c e)
        (Programs.AdamMlp.run (c e) (Programs.AdamMlp.networkState θ) (sel d).2) (sel d).1 i) / n)
      (nhdsWithin 0 (Set.Ioi 0)) (nhds ((∑ i, f fun d => Programs.AdamMlp.stateQ (c 0)
        (Programs.AdamMlp.run (c 0) (Programs.AdamMlp.networkState θ) (sel d).2) (sel d).1 i) / n)))
""",
)

ADAM_EPS0_NETWORK_LAW = Claim(
    name="adam_eps0_network_law",
    used_by=("the iid-network-law form of `adam_eps0_degenerate_no_limit` (weights U, W, v iid N(0, 1), zero Adam "
             "moments, as in `adam_mlp_t_steps_network_law`)"),
    statement=(_EPS0_SETTING + " Same test and selection as `adam_eps0_degenerate_no_limit`, for the network law "
               "`netLawD 2` (`stateQ` of the run from `networkState θ`): no limit in probability at ε = 0 (η ≠ 0), "
               "limit 0 for every ε > 0 (0 < β₂ < 1), and at ε = 0 the test average is η sign(f_0) L0 up to a term "
               "tending to 0 in probability, L0 > 0: its sign is the sign of the output at init."),
    terms=(),
    lean_identity="""
∀ (η β₁ β₂ : ℝ),
  """ + _EPS0_LET + """
  (η ≠ 0 → β₁ ≠ 1 → β₂ ≠ 1 → ∀ L : ℝ, ¬ ∀ ε : ℝ, 0 < ε →
    """ + _EPS0_NET.replace("@E", "0").replace("@L", "L") + """) ∧
  (0 < β₂ → β₂ < 1 → ∀ e : ℝ, 0 < e → ∀ ε : ℝ, 0 < ε →
    """ + _EPS0_NET.replace("@E", "e").replace("@L", "0") + """) ∧
  (η ≠ 0 → β₁ ≠ 1 → β₂ ≠ 1 → ∃ L0 : ℝ, 0 < L0 ∧ ∀ ε : ℝ, 0 < ε →
    """ + _EPS0_NET.replace("@E", "0").replace(
        "@L", "(η * Real.sign (Programs.GenX.netOut Real.tanh θ.2.1 θ.1 θ.2.2 ![1, 0]) * L0)") + """)
""",
)

_E0_Q = """Programs.AdamMlp.trainQ c @K @T (Programs.AdamMlp.sgU c ξ)
            (Programs.AdamMlp.sgZ c (Programs.AdamMlp.sgU c ξ) (Programs.AdamMlp.sgM c))"""

ADAM_EPS0_ONE_STEP_LIMIT = Claim(
    name="adam_eps0_one_step_limit",
    used_by=("validation (tests/test_claims_adam_limit.py): at a nondegenerate limit gradient the engine's μP Adam "
             "learning-rate exponents give a width-independent limit of the first Adam step even at ε = 0 (the sign "
             "update), so ε's width exponent is not what makes that step's limit exist; at a degenerate limit gradient "
             "it is (`adam_eps0_degenerate_no_limit`)"),
    statement=(_NET + " T = 1, ε = 0. Hypotheses (`AdamMlp.SgReg`): β₁ ≠ 1, β₂ ≠ 1 (bias correction defined; outside [0, 1) the result "
               "concerns Lean's update, not torch's, which rejects such betas and gives NaN for β₂ > 1); act, "
               "act', ℓ' Lipschitz; act' bounded; ℓ'(0) ≠ 0; act and act' vanish only on Lebesgue-null sets. These are "
               "those of `adam_mlp_t_steps_limit` with ε > 0 replaced by ε = 0 and 0 < β₂ < 1 by β₁, β₂ ≠ 1, plus "
               "ℓ'(0) ≠ 0 and the null zero sets. At ε = 0 torch's update of an exactly zero gradient entry is 0/0 = nan: U's second column "
               "(never read by x0 = (1, 0)) has gradient 0, and as an optimised parameter it makes torch's output NaN "
               "after the step (NaN·0), so the theorem matches the shipped optimizer only when that column is not an "
               "optimised parameter (as in the test, which optimises U[:, 0] alone); Lean's update reads 0/0 as 0 (no "
               "move) and sign 0 = 0 on the probability-0 events g = 0 elsewhere, torch's on every other entry. From zero "
               "moments the ε = 0 step is the sign update of U, W and v (`adS_one_eps0`), and "
               "sign(δh2_0,i x1_0,j) = sign δh2_0,i · sign x1_0,j factorises the W term: h2_1 = W_0 x1_1/√n − "
               "η sign(δh2_0) ⟨sign x1_0, x1_1⟩_n. So the executed network after t ≤ 1 steps IS a NETSOR⊤+ program "
               "with sign nonlinearities and three moments f_0, M = ⟨sign x1_0, x1_1⟩_n, f_1 (the sign program "
               "`sgPhi`, `sgPsi`, layout `aMat 1`; `sg_gvars`, `sg_out`, `sg_netQ`, exact at every width; its events "
               "`sgZ`). Conclusions: (1) the executed output after t ≤ 1 steps converges in probability to the limit "
               "moment f*_t = `sgM c (oI t)`; (2) every degree-1 pseudo-Lipschitz average of the network's trained "
               "quantities (`netQ`: h1_t, act(h1_t), h2_t, v_t, δh2_t, t ≤ 1) converges in probability to its "
               "expectation over the limit row (`trainQ` on `sgU`, `sgZ`); (3)–(4) the same for iid N(0, 1) weights "
               "and zero moments (`netLawD 2`); (5) f*_0 = 0; (6) f*_t = E[v*_t act(h2*_t)] over the limit row. "
               "Witness: tanh with the logistic loss, every η, β₁ ≠ 1, β₂ ≠ 1 (tanh vanishes only at 0, tanh' "
               "never, ℓ'(0) = −1/2). Proof: the sign program's kinks are act(h1_0), δx1_0 act'(h1_0), "
               "ℓ'(f_0) act(h2_0) and δh2_0; in the limit h1*_0, v*_0, h2*_0, δx1*_0 are G-var coordinates whose "
               "pivots are nonzero (first uses of their class, with a.s. nonzero inputs 1, 1, act(h1*_0), δh2*_0), "
               "hence absolutely continuous (`zG_noAtom`), and f*_0 = E[v*_0 act(h2*_0)] = 0 (odd in v*_0), so "
               "ℓ'(f*_0) = ℓ'(0) ≠ 0: no kink has an atom (`sgPW`). Every input and moment is stable along the "
               "frozen program (sign = 1[κ > 0] − 1[−κ > 0], stable because κ has no atom at 0; averages of "
               "degree-1 pseudo-Lipschitz functions of stable functions by Cauchy–Schwarz, `avgStabAlong_pl`), so "
               "the piecewise master theorem with no pivot hypothesis applies (`netsorPW_master_frozen`, "
               "`netsorPW_avg_frozen`). With `adam_eps0_degenerate_no_limit` (tanh, ℓ' = id with target 0, so "
               "ℓ'(0) = 0: no limit at ε = 0): for tanh at T = 1 the hypothesis ℓ'(0) ≠ 0 separates the two; no "
               "statement for other ℓ' with ℓ'(0) = 0 (e.g. ℓ' ≡ 0 converges). Not covered: T ≥ 2, where Adam's ε = 0 "
               "update m̂/√v̂ of a history of length ≥ 2 is not of product form; missing an a.e. version of "
               "`Outer.outer_lln` / `OuterClose` for that 0-homogeneous outer nonlinearity (continuous off the "
               "all-zero history)."),
    terms=(),
    lean_identity="""
(∀ (c : Programs.AdamMlp.Cfg), Programs.AdamMlp.SgReg c →
  (∀ t : ℕ, t ≤ 1 → ∀ ε : ℝ, 0 < ε →
    Filter.Tendsto (fun n => Programs.matsLaw (Programs.AdamMlp.K 1 + 1) n {Ws | ε ≤ |Programs.GenX.netOut c.act
        (Programs.AdamMlp.run c (Programs.AdamMlp.init c 1 Ws) t).W
        (Programs.AdamMlp.run c (Programs.AdamMlp.init c 1 Ws) t).U
        (Programs.AdamMlp.run c (Programs.AdamMlp.init c 1 Ws) t).v Programs.AdamMlp.x0
      - Programs.AdamMlp.sgM c (Programs.AdamMlp.oI t)|}) Filter.atTop (nhds 0)) ∧
  (∀ {D : ℕ} (sel : Fin D → Fin 5 × ℕ), (∀ d, (sel d).2 ≤ 1) → ∀ (f : (Fin D → ℝ) → ℝ) (L : ℝ),
    Limits.PseudoLipschitz f L 1 → ∀ ε : ℝ, 0 < ε →
    Filter.Tendsto (fun n => Programs.matsLaw (Programs.AdamMlp.K 1 + 1) n {Ws | ε ≤ |(∑ i, f fun d =>
        Programs.AdamMlp.netQ c 1 Ws (sel d).1 (sel d).2 i) / n
      - ∫ ξ, f (fun d => """ + _E0_Q.replace("@K", "(sel d).1").replace("@T", "(sel d).2") + """)
          ∂(Programs.stdPi (Programs.AdamMlp.K 1))|}) Filter.atTop (nhds 0)) ∧
  (∀ t : ℕ, t ≤ 1 → ∀ ε : ℝ, 0 < ε →
    Filter.Tendsto (fun n => Programs.GenX.netLawD 2 n {θ | ε ≤ |Programs.GenX.netOut c.act
        (Programs.AdamMlp.run c (Programs.AdamMlp.networkState θ) t).W
        (Programs.AdamMlp.run c (Programs.AdamMlp.networkState θ) t).U
        (Programs.AdamMlp.run c (Programs.AdamMlp.networkState θ) t).v Programs.AdamMlp.x0
      - Programs.AdamMlp.sgM c (Programs.AdamMlp.oI t)|}) Filter.atTop (nhds 0)) ∧
  (∀ {D : ℕ} (sel : Fin D → Fin 5 × ℕ), (∀ d, (sel d).2 ≤ 1) → ∀ (f : (Fin D → ℝ) → ℝ) (L : ℝ),
    Limits.PseudoLipschitz f L 1 → ∀ ε : ℝ, 0 < ε →
    Filter.Tendsto (fun n => Programs.GenX.netLawD 2 n {θ | ε ≤ |(∑ i, f fun d => Programs.AdamMlp.stateQ c
        (Programs.AdamMlp.run c (Programs.AdamMlp.networkState θ) (sel d).2) (sel d).1 i) / n
      - ∫ ξ, f (fun d => """ + _E0_Q.replace("@K", "(sel d).1").replace("@T", "(sel d).2") + """)
          ∂(Programs.stdPi (Programs.AdamMlp.K 1))|}) Filter.atTop (nhds 0)) ∧
  Programs.AdamMlp.sgM c (Programs.AdamMlp.oI 0) = 0 ∧
  (∀ t : ℕ, t ≤ 1 → Programs.AdamMlp.sgM c (Programs.AdamMlp.oI t)
    = ∫ ξ, """ + _E0_Q.replace("@K", "3").replace("@T", "t") + """
      * c.act (""" + _E0_Q.replace("@K", "2").replace("@T", "t") + """) ∂(Programs.stdPi (Programs.AdamMlp.K 1)))) ∧
(∀ (η β₁ β₂ : ℝ), β₁ ≠ 1 → β₂ ≠ 1 → Programs.AdamMlp.SgReg
  (Programs.AdamMlp.Cfg.mk Real.tanh (fun y => 1 - Real.tanh y ^ 2) Programs.GenX.dlogistic η β₁ β₂ 0))
""",
)

CLAIMS: tuple[Claim, ...] = (ADAM_MAP_BOUNDED_LIPSCHITZ, ADAM_MLP_T_STEPS_EXECUTED, ADAM_OUTER_CONSISTENT,
                             ADAM_MLP_PW_LIMIT, ADAM_MLP_T_STEPS_LIMIT, ADAM_TRANSPOSED_PIVOTS, ADAM_MLP_TANH_LOGISTIC,
                             ADAM_EPS0_SIGN_STEP, ADAM_EPS0_DEGENERATE_NO_LIMIT, ADAM_EPS0_NETWORK_LAW,
                             ADAM_EPS0_ONE_STEP_LIMIT)

__all__ = claim_exports(globals())
