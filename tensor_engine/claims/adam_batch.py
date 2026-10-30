"""Adam (the executed update, with eps) on n x n hidden matrices with a batch of B > 1 inputs per step: the
infinite-width training limit (entrywise (outer) nonlinearities of the batch-mean gradient; Tensor Programs IVb).

Lean: statements generated into `formal/TensorEngine/Generated/AdamBatch.lean`; proofs in
`formal/TensorEngine/Proofs/AdamBatch.lean` (lemmas under `formal/TensorEngine/Proofs/AdamBatch/`).
Formalization round 4; the batch-1 case is `adam_limit.py`.

The network is the MLP of `adam_limit.py` with an input layer of fixed fan-in d, x -> <v, act(W act(U x)/sqrt(n))>_n
(readout multiplier 1/n, U : n x d), trained on a fixed batch x_0, ..., x_(B-1) by the shipped Adam with the muP
learning rates / epsilons of this gauge (U, v: lr eta, eps eps0/n; W: lr eta/sqrt(n), eps eps0/(n sqrt(n))) on the
batch-mean loss; tests/test_claims_adam_batch.py checks that the program is the shipped optimizer's run, that this is
the engine's muP Adam rule set in another gauge and validates the limit numerically.
"""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "AdamBatch"
LEAN_IMPORTS: tuple[str, ...] = ("TensorEngine.Proofs.AdamBatch.Weighted", "TensorEngine.Proofs.AdamBatch.Cancel",
                                 "TensorEngine.Proofs.AdamBatch.Grad", "TensorEngine.Proofs.AdamBatch.ReluLimit")
EXTRA_THEOREMS: tuple[str, ...] = ("Programs.AdamBatch.gram_witness_det", "Programs.AdamBatch.signDistinct_of_gram",
                                   "Programs.AdamBatch.DiagInputs.signDistinct")


def lean_ns(text: str) -> str:
    """Lean text with `§` standing for the namespace `Programs.AdamBatch.`."""
    return text.replace("§", "Programs.AdamBatch.")


_NET = ("Network (`Programs.AdamBatch`, configuration `Cfg d` = (B > 0, act, act', per-sample loss derivatives ℓ'_b, "
        "inputs x_b ∈ ℝ^d (b ∈ ℕ, only b < B are used), η, β₁, β₂, ε)): x ↦ f = ⟨v, act(W act(U x)/√n)⟩_n (`BatchLimit.netOut`, "
        "readout multiplier 1/n, U : n × d, W : n × n, v : n; the executed ops `Ops.linear` / `Ops.linearT`), trained "
        "on the fixed batch x_0, ..., x_(B−1) by T steps of the shipped Adam (`calculus.Elementwise.execute`: m ← β₁ m + (1 − β₁) g, "
        "w ← β₂ w + (1 − β₂) g·g, update (m/(1 − β₁^t))/(√(w/(1 − β₂^t)) + ε_p) = `Training.adamUpd`) on the batch-mean "
        "loss L = (1/B) Σ_(b<B) ℓ_b(f(x_b)), with the μP learning rates and epsilons of this gauge: lr η, eps ε/n on U and "
        "v; lr η/√n, eps ε/(n√n) on W (`AdamBatch.step`, `AdamBatch.run`); the gradients are the batch means "
        "`gradU/W/V` of the per-sample backward maps (δh2_b = ℓ'_b(f_b) v act'(h2_b), δx1_b = Wᵀ δh2_b/√n), which are the "
        "coordinate derivatives of L through the executed ops when act' and ℓ'_b are the derivatives "
        "(`adam_batch_gradient`). The Lean update reads x/0 as 0, so it is torch's update only when 1 − β₁^t ≠ 0 and "
        "1 − β₂^t ≠ 0 for the step counts t used (e.g. 0 ≤ β₁ < 1, 0 < β₂ < 1; at β₁ = 1 torch gives nan).")

ADAM_BATCH_GRADIENT = Claim(
    name="adam_batch_gradient",
    used_by="`adam_batch_executed`: the executed Adam step uses the gradient of the batch-mean loss",
    statement=("For act differentiable with derivative act' and per-sample losses ℓ_b differentiable with derivatives "
               "ℓ'_b (b ∈ ℕ), at every width n, input dimension d, batch size B and weight value, the partial "
               "derivative of the batch-mean loss L = (1/B) Σ_(b<B) ℓ_b(f(x_b)) (`batchLoss`; f the executed forward "
               "pass `BatchLimit.netOut`, built from `Ops.linear`) with respect to a coordinate of v, W or U is the batch mean "
               "`gradV`, `gradW`, `gradU` of the per-sample backward maps: ∂L/∂v_i = (1/B) Σ_b ℓ'_b(f_b) act(h2_(b,i))/n, "
               "∂L/∂W_ij = (1/B) Σ_b δh2_(b,i) act(h1_(b,j))/(n √n), ∂L/∂U_ij = (1/B) Σ_b δx1_(b,i) act'(h1_(b,i)) x_(b,j)/n "
               "(δh2_b = ℓ'_b(f_b) v act'(h2_b), δx1_b = `Ops.linearT (1/√n) W δh2_b`). This is the chain rule through "
               "the executed ops (per-sample: `BatchLimit.netGradV/W/U_hasDerivAt`, of which `gradV/W/U` are the batch "
               "means), then the sum over the batch."),
    terms=(),
    lean_identity=lean_ns("""
∀ {d n B : ℕ} (act dact : ℝ → ℝ) (xs : ℕ → Fin d → ℝ) (ℓ dl : ℕ → ℝ → ℝ),
  (∀ x, HasDerivAt act (dact x) x) → (∀ b f, HasDerivAt (ℓ b) (dl b f) f) →
  ∀ (W : Fin n → Fin n → ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ),
    (∀ i : Fin n, HasDerivAt (fun t => §batchLoss (act := act) B xs ℓ W U (fun k => v k + if k = i then t else 0))
      (§gradV act B xs dl W U v i) 0) ∧
    (∀ i j : Fin n, HasDerivAt (fun t => §batchLoss (act := act) B xs ℓ
        (fun k l => W k l + if k = i ∧ l = j then t else 0) U v) (§gradW act dact B xs dl W U v i j) 0) ∧
    (∀ (i : Fin n) (j : Fin d), HasDerivAt (fun t => §batchLoss (act := act) B xs ℓ W
        (fun k l => U k l + if k = i ∧ l = j then t else 0) v) (§gradU act dact B xs dl W U v i j) 0)
"""),
)

ADAM_BATCH_EXECUTED = Claim(
    name="adam_batch_executed",
    used_by=("makes `adam_batch_limit` a statement about T executed Adam steps of the network computed with `Ops.linear` "
             "/ `Ops.linearT` on a batch of B > 1 inputs"),
    statement=("Exact, every width n, every weight value. " + _NET + " The executed program (`AdamBatch.Xexec`, a `GenX` "
               "program with an abstract input map, `K B d T = d + 1 + 3 (T + 1) B` instructions, layout `aMat`, `aTr`): "
               "instructions 0..d−1 are the columns of U_0 and d is v_0 (own matrices, input 1), then per slot p = tB + b "
               "(t ≤ T, b < B) the instructions `fI t b = d + 1 + 3p` (W forward), `oI t b` (a placeholder hosting the "
               "moment f_(t,b)) and `bI t b` (W transposed); every G-var is the executed op on its input, g^k = "
               "`Ops.linear (1/√n)` (or `Ops.linearT` for the transposed uses) of the instruction's matrix applied to "
               "phiRow_k of the rows: x1_(t,b) = act(h1_(t,b)) at `fI t b` (W forward), δh2_(t,b) at `bI t b` (W "
               "transposed), 1 otherwise; its events are the exact finite-n OUTER averages: yF_(t,b),i = (1/n) Σ_j "
               "(Σ_(s<t) qW_ij(s)) x1_(t,b),j with qW_ij(s) = adS(((1/B) Σ_b' δh2_(r,b'),i x1_(r,b'),j)_(r≤s)) (an entrywise "
               "nonlinearity of the BATCH-MEAN gradient history, not a function of row i alone), f_(t,b) = (1/n) Σ_l v_t,l "
               "act(h2_(t,b),l), yB_(t,b),j = (1/n) Σ_l (Σ_(s<t) qW_lj(s)) δh2_(t,b),l. Starting from the program's arrays as "
               "weights (`AdamBatch.init`: U = [g_0, ..., g_(d−1)], W = W_0, v = g_d, moments 0), after t ≤ T executed Adam "
               "steps (`run_identity`): the first layer is U_t = `hh t` (Adam on U_ij with the history of (1/B) Σ_b δx1_(r,b),i "
               "act'(h1_(r,b),i) x_b,j), the readout weights are v_t, and for every sample b < B the output on x_b is "
               "(1/n) Σ_l v_t,l act(h2_(t,b),l), the first layer h1_(t,b), the second layer h2_(t,b) = g^(fI t b) − η yF_(t,b), "
               "the backprop signals δh2_(t,b) = ℓ'_b(f_(t,b)) v_t act'(h2_(t,b)) and δx1_(t,b) = g^(bI t b) − η yB_(t,b), all "
               "row functions of the program's rows and events. The proof's invariant: W_t x/√n = W_0 x/√n − η (1/n) Σ_j "
               "(Σ_(s<t) qW_ij(s)) x_j and its transpose, and every Adam moment of U_ij, W_ij, v_i is the EMA of its gradient "
               "history scaled by 1/n, 1/(n√n), 1/n. Each step uses W forward B times and transposed B times. The layout is "
               "uniform: it includes the transposed uses at step T, which the trained quantities do not read. The "
               "iid N(0, 1) network initialization: `adam_batch_network_law`."),
    terms=(),
    lean_identity=lean_ns("""
∀ {d : ℕ} (c : §Cfg d) (T : ℕ) {n : ℕ} (Ws : Programs.Idx (§K c.B d T + 1) n → ℝ),
  (∀ k < §K c.B d T, ∀ i : Fin n,
    §aA c T Ws i k = (if §aTr d k then
        Ops.linearT (1 / Real.sqrt n) (Programs.blk Ws (§aMat c.B d T k))
          (fun j => §phiRow c k (§aA c T Ws j) (§aZ c T Ws j))
      else Ops.linear (1 / Real.sqrt n) (Programs.blk Ws (§aMat c.B d T k))
          (fun j => §phiRow c k (§aA c T Ws j) (§aZ c T Ws j))) i) ∧
  (∀ (i : Fin n) (t b : ℕ), b < c.B →
    §aZ c T Ws i (§eF c.B t b)
      = (∑ j, (∑ s : Fin t, §qW c (§aA c T Ws) (§aZ c T Ws) i j s) * §x1 c (§aA c T Ws j) (§aZ c T Ws j) t b) / n ∧
    §aZ c T Ws i (§eO c.B t b)
      = (∑ l, §vv c (§aA c T Ws l) (§aZ c T Ws l) t * c.act (§h2 c (§aA c T Ws l) (§aZ c T Ws l) t b)) / n ∧
    §aZ c T Ws i (§eB c.B t b)
      = (∑ l, (∑ s : Fin t, §qW c (§aA c T Ws) (§aZ c T Ws) l i s) * §dd c (§aA c T Ws l) (§aZ c T Ws l) t b) / n) ∧
  (∀ t : ℕ, t ≤ T →
    (∀ (i : Fin n) (j : Fin d), (§run c (§init c T Ws) t).U i j = §hh c (§aA c T Ws i) (§aZ c T Ws i) t j) ∧
    (∀ i, (§run c (§init c T Ws) t).v i = §vv c (§aA c T Ws i) (§aZ c T Ws i) t) ∧
    ∀ b < c.B,
      BatchLimit.netOut c.act (§run c (§init c T Ws) t).W (§run c (§init c T Ws) t).U (§run c (§init c T Ws) t).v (c.xs b)
        = (∑ l, §vv c (§aA c T Ws l) (§aZ c T Ws l) t * c.act (§h2 c (§aA c T Ws l) (§aZ c T Ws l) t b)) / n ∧
      (∀ i, BatchLimit.netH1 (§run c (§init c T Ws) t).U (c.xs b) i = §h1 c (§aA c T Ws i) (§aZ c T Ws i) t b) ∧
      (∀ i, BatchLimit.netH2 c.act (§run c (§init c T Ws) t).W (§run c (§init c T Ws) t).U (c.xs b) i
        = §h2 c (§aA c T Ws i) (§aZ c T Ws i) t b) ∧
      (∀ i, BatchLimit.netDelta2 c.act c.dact (c.dl b) (§run c (§init c T Ws) t).W (§run c (§init c T Ws) t).U
          (§run c (§init c T Ws) t).v (c.xs b) i = §dd c (§aA c T Ws i) (§aZ c T Ws i) t b) ∧
      (∀ j, BatchLimit.netDx1 c.act c.dact (c.dl b) (§run c (§init c T Ws) t).W (§run c (§init c T Ws) t).U
          (§run c (§init c T Ws) t).v (c.xs b) j = §d1 c (§aA c T Ws j) (§aZ c T Ws j) t b))
"""),
)

ADAM_BATCH_OUTER_CONSISTENT = Claim(
    name="adam_batch_outer_consistent",
    used_by=("the limit outer functions of `adam_batch_limit` and `adam_batch_pw_limit` exist (the ideal program is "
             "well defined); non-vacuity of their hypotheses on Fs, Gs"),
    statement=("For every configuration with act and ℓ'_b (b < B) Lipschitz, 0 < β₂ < 1, ε > 0 (`AdamBatch.RegA`; B > 0 "
               "is part of `Cfg`) and act' a well-formed piecewise expression e (`NonSmooth.PExpr`: pseudo-Lipschitz "
               "functions and unit steps, so act' may jump, e.g. relu' = step(var 0); a Lipschitz act' is "
               "`fnE act' (var 0)`), and every T, the limit outer functions (`Fstar`, `Gstar`, "
               "indexed by the slot (t, b), defined by recursion over the events, `EventRec.star`) are Lipschitz "
               "(`OuterPL`, "
               "sup norm on the flat history) and CONSISTENT (`Consistent`): for b < B, Fs_(t,b)(a) = E[Uf_t(P(a, X1_(<t))) "
               "X1_(t,b)] and Gs_(t,b)(a) = E[Uf_t(P(Δ_(<t), a)) Δ_(t,b)] (`Outer.outerLim` of the Adam outer forms QF, QG, "
               "Uf_t(p) = Σ_(s<t) adS(p_0..p_s), P(a, w)_s = (1/B) Σ_b' a_(s,b') w_(s,b') the batch-mean gradient "
               "history), where (X1_(r,b'), Δ_(r,b')) = (x1_(r,b'), δh2_(r,b')) of the limit row (`uStar`, `zStar`) of the "
               "ideal program built from the same pair: the NETSOR⊤+ program (`idealPhi`, `idealPsi`, `GenX.xM`) in which "
               "every outer average of `adam_batch_executed` is replaced by Fs / Gs of the row, and whose limit is the "
               "master theorem's row map (`GenX.zG … thetaStarG`). Well-founded because the limit law of the instructions "
               "an event reads depends only on the earlier outer functions (`GenX.thetaStarG_congr`, "
               "`GenX.zG_lt_congr`). Lipschitz with act and act' unbounded or discontinuous: the rows x1_(r,b'), "
               "δh2_(r,b') are piecewise expressions of the limit row map (no atom condition), measurable with "
               "polynomial growth (`NonSmooth.ProgWF.pb_row`), hence square integrable, so the limit of an outer "
               "average of the Adam form is Lipschitz in the outer row (`Outer.outerLim_pl`)."),
    terms=(),
    lean_identity=lean_ns("""
∀ {d : ℕ} (c : §Cfg d) (T : ℕ) (e : Programs.GenX.NonSmooth.PExpr 1), §RegA c → e.WF →
  (∀ x, e.eval ![x] = c.dact x) →
  §OuterPL (§Fstar c T) ∧ §OuterPL (§Gstar c T) ∧ §Consistent c T (§Fstar c T) (§Gstar c T)
"""),
)

def _pivot(use: str, d: str = "d", rel: str = "≠ 0") -> str:
    """The limit pivot of instruction `use` of the ideal program (dimension d) compared with 0."""
    return lean_ns(f"""Programs.cholRec (Programs.cls (§aMat c.B {d} T) (§aTr {d}))
        (Programs.GenX.gramG (§aMat c.B {d} T) (§aTr {d}) (fun _ => 1) (§idealPhi c (§Fstar c T) (§Gstar c T)) ({use})
          (Programs.GenX.thetaStarG (§aMat c.B {d} T) (§aTr {d}) (fun _ => 1) (§idealPhi c (§Fstar c T) (§Gstar c T))
            (§idealPsi c (§Fstar c T) (§Gstar c T)) (§K c.B {d} T) ({use})))
        ({use}) ({use}) {rel}""")


TRANSPOSED_PIVOT = _pivot("§bI c.B d t b")

_LIMIT = lean_ns("""
  (∀ t : ℕ, t ≤ T → ∀ b < c.B, ∀ ε : ℝ, 0 < ε →
    Filter.Tendsto (fun n => Programs.matsLaw (§K c.B d T + 1) n {Ws | ε ≤ |BatchLimit.netOut c.act
        (§run c (§init c T Ws) t).W (§run c (§init c T Ws) t).U (§run c (§init c T Ws) t).v (c.xs b)
      - ∫ ξ, §vv c (§uStar c T (§Fstar c T) (§Gstar c T) ξ) (§zStar c T (§Fstar c T) (§Gstar c T) ξ) t
          * c.act (§h2 c (§uStar c T (§Fstar c T) (§Gstar c T) ξ) (§zStar c T (§Fstar c T) (§Gstar c T) ξ) t b)
          ∂(Programs.stdPi (§K c.B d T))|}) Filter.atTop (nhds 0)) ∧
  (∀ {D : ℕ} (sel : Fin D → Fin 5 × ℕ × ℕ), (∀ e, (sel e).2.1 ≤ T) → (∀ e, (sel e).2.2 < c.B) →
    ∀ (f : (Fin D → ℝ) → ℝ) (L : ℝ), Limits.PseudoLipschitz f L 1 → ∀ ε : ℝ, 0 < ε →
    Filter.Tendsto (fun n => Programs.matsLaw (§K c.B d T + 1) n {Ws | ε ≤ |(∑ i, f fun e =>
        §netQ c T Ws (sel e).1 (sel e).2.1 (sel e).2.2 i) / n
      - ∫ ξ, f (fun e => §trainQ c (sel e).1 (sel e).2.1 (sel e).2.2
            (§uStar c T (§Fstar c T) (§Gstar c T) ξ) (§zStar c T (§Fstar c T) (§Gstar c T) ξ))
          ∂(Programs.stdPi (§K c.B d T))|}) Filter.atTop (nhds 0))""")

_CONCL = ("Then (1) the executed output on every training input x_b after t ≤ T steps converges in probability to "
          "E[v*_t act(h2*_(t,b))] over the limit rows (`uStar`, `zStar` of the ideal program; ξ ~ N(0, I_K)); (2) every "
          "degree-1 pseudo-Lipschitz average (1/n) Σ_i f(q_i) of the executed "
          "NETWORK's trained quantities q ∈ {h1_(t,b) = BatchLimit.netH1, act(h1_(t,b)), h2_(t,b) = BatchLimit.netH2, "
          "v_t, δh2_(t,b) = BatchLimit.netDelta2 : t ≤ T, b < B} after t executed steps (`netQ`, equal to the rows of "
          "`Xexec` by `adam_batch_executed`) converges in probability to E f(q(limit row)) (`trainQ` on the limit "
          "rows), e.g. the first-layer feature change ms(h1_(t,b) − h1_(0,b)) and the hidden one. ")

_TAIL = ("No hypothesis on β₁; ε → 0 (pure sign) is excluded (ε > 0 makes Adam's update Lipschitz in the gradient "
         "history). Not covered: test functions of degree > 1; the first-layer weights U_t themselves are not among the "
         "selectable quantities (their products with the inputs h1_(t,b) are). From iid N(0, 1) weights: "
         "`adam_batch_network_law`.")

ADAM_BATCH_PW_LIMIT = Claim(
    name="adam_batch_pw_limit",
    used_by=("the act-generic batch Adam limit: `adam_batch_limit` (Lipschitz act') is its instance with e = "
             "`fnE act' (var 0)`, and `adam_batch_relu_limit` (act' = relu' = step(var 0), `NullTop` for `KinkFree`) "
             "is its relu instance"),
    statement=(_NET + " Hypotheses: act and ℓ'_b (b < B) Lipschitz, 0 < β₂ < 1, ε > 0 (`AdamBatch.RegA`); act' bounded "
               "and equal to e, a piecewise expression whose function nodes are Lipschitz (`NonSmooth.PExpr.LipWF`: "
               "Lipschitz maps and unit steps 1[κ > 0], relu'(0) = 0 as torch); no atom of e along the limit "
               "pre-activations it is applied to (`AdamBatch.KinkFree`: every step of e has P(κ(h1*_(r,b)) = 0) = 0 for "
               "r < T and P(κ(h2*_(t,b)) = 0) = 0 for t ≤ T, b < B, under the limit law). `KinkFree` is a SUFFICIENT "
               "device of the proof (it makes act' of a close pre-activation close); the claim does not say that the "
               "limit fails at an atom. act need not be bounded. NO pivot or rank condition. For the step-free instance e = "
               "`fnE act' (var 0)` (`adam_batch_limit`) repeated, dependent, zero and antipodal inputs and classes whose "
               "signed labels cancel are all covered. For a step e (relu' = step(var 0)) the claim holds exactly "
               "when `KinkFree` does, which can fail: a zero input x_b = 0 gives h1*_(0,b) = 0 almost surely, an atom "
               "of e at 0 (the limit itself is expected to hold there, not proved here); what is proved for relu is "
               "`adam_batch_relu_limit` (`NullTop` as a hypothesis) and `adam_batch_relu_limit_disjoint` (`NullTop` "
               "discharged for nonzero inputs with disjoint supports). " + _CONCL + "Proved against the FROZEN ideal "
               "program (inputs reading the limit moments, `GenX.phiFrozen`), which is moment-free and with act' = e "
               "has piecewise nonlinearities whose kinks are the kinks of e along h1*_(r,b), h2*_(r,b) "
               "(`AdamBatch.kinksBelow_top`), so its rows obey the LLN for piecewise row functionals with no pivot "
               "hypothesis (`NonSmooth.frozen_rows_lln_pw`); act' of a close pre-activation is close through each "
               "unit step of e (`NonSmooth.rowClose_expr`), and the output event is an average of a product of two "
               "unbounded close factors (`GenX.RowsLLN.avg_mul_close`) (proof sketch: `Proofs/AdamBatch/Limit.lean`). "
               + _TAIL),
    terms=(),
    lean_identity=lean_ns("""
∀ {d : ℕ} (c : §Cfg d) (T : ℕ) (e : Programs.GenX.NonSmooth.PExpr 1), §RegA c →
  (∃ B, ∀ x, |c.dact x| ≤ B) → e.LipWF → (∀ x, e.eval ![x] = c.dact x) →
  §KinkFree c T e (§Fstar c T) (§Gstar c T) →""") + _LIMIT + "\n",
)

ADAM_BATCH_LIMIT = Claim(
    name="adam_batch_limit",
    used_by=("validation (tests/test_claims_adam_batch.py): the infinite-width limit of T executed μP Adam steps "
             "(entrywise, with ε, batch-mean gradient) of an MLP with an n x n hidden matrix on a batch of B > 1 "
             "inputs exists and is the ideal NETSOR⊤+ program's limit (Tensor Programs IVb): under the engine's μP Adam "
             "rules the training dynamics of a hidden matrix trained by Adam on a batch have a finite, width-independent "
             "limit (O(1)); that the limit moves (Θ(1) feature learning) is checked numerically, not proved; it is the instance of "
             "`adam_batch_pw_limit` with e = `fnE act' (var 0)`"),
    statement=(_NET + " Hypotheses: act, act', ℓ'_b (b < B) Lipschitz; act' bounded; 0 < β₂ < 1; ε > 0 "
               "(`AdamBatch.RegA`). act need not be bounded (e.g. act' bounded and Lipschitz, as for SiLU or GELU). "
               "NO pivot, rank or input condition: repeated, dependent, zero and antipodal inputs and classes whose "
               "signed labels cancel (zero limit pivots, `adam_batch_cancel_pivot_zero`) are all covered. The instance "
               "of `adam_batch_pw_limit` with the step-free expression e = `fnE act' (var 0)`, which has no kink. "
               + _CONCL + "Proved against the FROZEN ideal program (inputs reading the limit moments, "
               "`GenX.phiFrozen`), which is moment-free and so needs no rank hypothesis (proof sketch: "
               "`Proofs/AdamBatch/Limit.lean`). " + _TAIL),
    terms=(),
    lean_identity=lean_ns("""
∀ {d : ℕ} (c : §Cfg d) (T : ℕ), §RegA c → (∃ B, ∀ x, |c.dact x| ≤ B) → Programs.GenX.Lip c.dact →""") + _LIMIT + "\n",
)

RELU_HYP = lean_ns("""c.act = Ops.relu → c.dact = Programs.GenX.NonSmooth.heav →
  (∀ b < c.B, Programs.GenX.Lip (c.dl b)) → (∀ b < c.B, ∀ f, c.dl b f ≠ 0) → c.η ≠ 0 → 0 ≤ c.β₁ → c.β₁ < 1 → 0 < c.β₂ →
  c.β₂ < 1 → 0 < c.ε → (∀ b < c.B, c.xs b ≠ 0) →
  (∀ b < c.B, ∀ b' < c.B, b ≠ b' → ∀ j, c.xs b j * c.xs b' j = 0) →""")

_RELU_NET = ("Network and conclusion of `adam_batch_pw_limit` with act = `Ops.relu` and act' = relu' = 1[· > 0] = "
             "`NonSmooth.heav` = step(var 0) (relu'(0) = 0 as torch), so `KinkFree` is `NullTop`: "
             "P(h1*_(r,b) = 0) = 0 for r < T and P(h2*_(t,b) = 0) = 0 for t ≤ T, b < B, under the limit law. `NullTop` "
             "is a SUFFICIENT device of the proof (it makes relu' of a close pre-activation close); the claim does not "
             "say that the limit fails without it.")

ADAM_BATCH_RELU_LIMIT = Claim(
    name="adam_batch_relu_limit",
    used_by=("the relu batch Adam limit (the instance of `adam_batch_pw_limit` with e = step(var 0)), the form that "
             "keeps the no-atom condition `NullTop` as a hypothesis: it covers the batches (repeated, overlapping, "
             "cancelling) that `adam_batch_relu_limit_disjoint` does not"),
    statement=(_RELU_NET + " Hypotheses: ℓ'_b Lipschitz (b < B), 0 < β₂ < 1, ε > 0, `NullTop`. No condition on η, β₁, "
               "the inputs or the labels. " + _CONCL + _TAIL),
    terms=(),
    lean_identity=lean_ns("""
∀ {d : ℕ} (c : §Cfg d) (T : ℕ), c.act = Ops.relu → c.dact = Programs.GenX.NonSmooth.heav →
  (∀ b < c.B, Programs.GenX.Lip (c.dl b)) → 0 < c.β₂ → c.β₂ < 1 → 0 < c.ε → §NullTop c T →""") + _LIMIT + "\n",
)

_TAIL_RELU = ("ε → 0 (pure sign) is excluded (ε > 0 makes Adam's update Lipschitz in the gradient history). Not "
              "covered: test functions of degree > 1; the first-layer weights U_t themselves are not among the "
              "selectable quantities (their products with the inputs h1_(t,b) are). From iid N(0, 1) weights: "
              "`adam_batch_relu_network_law`.")

_RELU_DISJ = ("Hypotheses: act = relu, act' = relu' = `NonSmooth.heav`, ℓ'_b Lipschitz and never 0 (b < B), η ≠ 0, "
              "0 ≤ β₁ < 1, 0 < β₂ < 1, ε > 0, every input nonzero (x_b ≠ 0, b < B) and the inputs have pairwise "
              "DISJOINT supports (x_(b,j) x_(b',j) = 0 for b ≠ b'). The disjointness is a PROOF DEVICE of unknown "
              "necessity (it reduces the first-layer pre-activation of a sample to a one-row weighted Adam "
              "trajectory and makes each earlier forward input independent of the coordinate the next one is moved "
              "along); together with x_b ≠ 0 it forces B ≤ d. The witness `adam_batch_relu_witness` is one-hot "
              "(x_b = e_b). Repeated, overlapping or cancelling batches: `adam_batch_relu_limit` with `NullTop` as "
              "a hypothesis; `NullTop` for overlapping supports is open.")

ADAM_BATCH_RELU_NULL_TOP = Claim(
    name="adam_batch_relu_null_top",
    used_by=("the no-atom hypothesis `NullTop` of `adam_batch_relu_limit` discharged for disjoint supports "
             "(`adam_batch_relu_limit_disjoint`)"),
    statement=(_RELU_NET + " " + _RELU_DISJ + " Then `NullTop` holds for every T. Proof: the limit pivots of every "
               "forward and transposed use of W of every slot are nonzero (`AdamBatch.relu_piv_all`: positive-measure "
               "residual along one Gaussian coordinate, Fubini; for the forward use at step t ≥ 1 the weighted Adam "
               "update separates the newest gradient entry from its negative), so h2*_(t,b) is affine in the "
               "coordinate of the forward use with that pivot as slope (`AdamBatch.null_h2`), and h1*_(r,b) is a "
               "weighted Adam trajectory gated by relu' whose level sets along the coordinate of the transposed use "
               "are null (identity theorem for analytic functions or strict monotonicity, `AdamMlp.frz_null_w`; "
               "`AdamBatch.null_h1`)."),
    terms=(),
    lean_identity=lean_ns("""
∀ {d : ℕ} (c : §Cfg d) (T : ℕ), """) + RELU_HYP + lean_ns(" §NullTop c T\n"),
)

ADAM_BATCH_RELU_LIMIT_DISJOINT = Claim(
    name="adam_batch_relu_limit_disjoint",
    used_by=("executed batch Adam on relu MLPs under the engine's μP rules has a finite, width-independent limit "
             "equal to the frozen ideal program's (Tensor Programs IVb) for nonzero inputs with disjoint supports "
             "(validation: tests/test_claims_adam_batch.py)"),
    statement=(_RELU_NET + " " + _RELU_DISJ + " " + _CONCL + "Proof: "
               "`adam_batch_relu_null_top` and `adam_batch_relu_limit`. " + _TAIL_RELU),
    terms=(),
    lean_identity=lean_ns("""
∀ {d : ℕ} (c : §Cfg d) (T : ℕ), """) + RELU_HYP + _LIMIT + "\n",
)

ADAM_BATCH_RELU_WITNESS = Claim(
    name="adam_batch_relu_witness",
    used_by="the hypotheses of `adam_batch_relu_null_top` and `adam_batch_relu_limit_disjoint` are satisfiable",
    statement=("The hypotheses of `adam_batch_relu_limit_disjoint` hold for a configuration with d = B = 2, relu, "
               "ℓ'_b = `ylogistic (±1)` (ℓ_b = log(1 + e^(−y_b f)), y = (1, −1)), η = 1, β₁ = 9/10, β₂ = 999/1000, "
               "ε = 10⁻⁸ and ONE-HOT inputs x_b = e_b (the witness is one-hot: the only disjoint-support batches it "
               "exhibits are coordinate vectors)."),
    terms=(),
    lean_identity=lean_ns("""
∃ c : §Cfg 2, c.B = 2 ∧ (∀ b < c.B, ∀ j, c.xs b j = 0 ∨ c.xs b j = 1) ∧
  (c.act = Ops.relu ∧ c.dact = Programs.GenX.NonSmooth.heav ∧
  (∀ b < c.B, Programs.GenX.Lip (c.dl b)) ∧ (∀ b < c.B, ∀ f, c.dl b f ≠ 0) ∧ c.η ≠ 0 ∧ 0 ≤ c.β₁ ∧ c.β₁ < 1 ∧
  0 < c.β₂ ∧ c.β₂ < 1 ∧ 0 < c.ε ∧ (∀ b < c.B, c.xs b ≠ 0) ∧
  (∀ b < c.B, ∀ b' < c.B, b ≠ b' → ∀ j, c.xs b j * c.xs b' j = 0))
"""),
)

_OUT_STAR = lean_ns("""∫ ξ, §vv c (§uStar c T (§Fstar c T) (§Gstar c T) ξ) (§zStar c T (§Fstar c T) (§Gstar c T) ξ) t
      * c.act (§h2 c (§uStar c T (§Fstar c T) (§Gstar c T) ξ) (§zStar c T (§Fstar c T) (§Gstar c T) ξ) t b)
      ∂(Programs.stdPi (§K c.B d T))""")
_DL_STAR = "(∀ t : ℕ, t ≤ T → ∀ b < c.B, c.dl b (" + _OUT_STAR + ") ≠ 0)"
_FPIV = _pivot("§fI c.B d t b")

ADAM_BATCH_PIVOTS = Claim(
    name="adam_batch_pivots",
    used_by=("the pivot structure of the moment-reading ideal program (transposed pivots follow from the forward ones), "
             "the step shared by `adam_batch_sep_pivots`, `adam_batch_gram_pivots`, `adam_batch_diag_pivots`"),
    statement=("For the ideal batch Adam program of the consistent pair (`adam_batch_outer_consistent`), every transposed "
               "use bI t b (t ≤ T, b < B) of W has a nonzero limit pivot, under: `Reg c`; act' not constant; ℓ'_b nonzero at "
               "the limit output f*_(t,b) E[v*_t act(h2*_(t,b))] (the limit of `adam_batch_limit`; implied by ℓ'_b never 0); and the limit pivots of ALL forward uses fI t b (t ≤ T, b < B) are nonzero (the limit inputs "
               "x1_(t,b) of the forward uses are linearly independent in L²: a condition on the inputs x_b at step 0, "
               "and on the limit dynamics later; it fails exactly when some x1_(t,b) is an L² combination of the earlier "
               "ones, e.g. for repeated inputs). No condition on η, β₁ (`AdamBatch.pivot_bI_of_fwd`, Pivots.lean). Proof "
               "(the argument of `adam_transposed_pivots`, second half, per slot, by induction over the slots in order): "
               "the forward use fI t b of the slot comes after every earlier transposed use, so its Gaussian row "
               "coordinate can be moved freely (its slope is its forward pivot) without changing the earlier ones; that "
               "shifts h2_(t,b) and keeps v_t and the output moment f_(t,b) (`piv_shift_fI`); δh2_(t,b) = ℓ'_b(f_(t,b)) v_t "
               "act'(h2_(t,b)) then depends on that coordinate (act' not constant, ℓ'_b(f*_(t,b)) ≠ 0, v_t ≠ 0 at a row with large "
               "v_0), so `GenX.pivot_ne_of_dep` gives the pivot given the earlier transposed pivots."),
    terms=(),
    lean_identity=lean_ns("""
∀ {d : ℕ} (c : §Cfg d) (T : ℕ), §Reg c → (∃ y1 y2, c.dact y1 ≠ c.dact y2) →
  """) + _DL_STAR + lean_ns(""" →
  (∀ t : ℕ, t ≤ T → ∀ b < c.B, """) + _FPIV + lean_ns(""") →
  ∀ t : ℕ, t ≤ T → ∀ b < c.B, """) + TRANSPOSED_PIVOT + "\n",
)

ADAM_BATCH_TANH_LOGISTIC = Claim(
    name="adam_batch_tanh_logistic",
    used_by=("non-vacuity of `adam_batch_limit` and `adam_batch_network_law`: every tanh / logistic batch (any inputs, "
             "any labels, any η, β₁) meets their hypothesis"),
    statement=("Configuration c = (B > 0, tanh, 1 − tanh², ℓ'_b = y_b · dlogistic(y_b ·) of the logistic loss "
               "ℓ_b(f) = log(1 + e^(−y_b f)), inputs x_b, η, β₁, β₂, ε) (`AdamBatch.tanhCfg`) with 0 < β₂ < 1, ε > 0: "
               "`Reg c` holds (tanh, tanh', ℓ'_b Lipschitz, |tanh| ≤ 1, |tanh'| ≤ 1). So by `adam_batch_limit` its "
               "executed outputs and trained averages converge for every T, whatever the inputs (repeated, dependent, "
               "zero, antipodal) and labels."),
    terms=(),
    lean_identity=lean_ns("""
∀ {d : ℕ} (B : ℕ) (hB : 0 < B) (ys : ℕ → ℝ) (xs : ℕ → Fin d → ℝ) (η β₁ β₂ e0 : ℝ),
  0 < β₂ → β₂ < 1 → 0 < e0 → §Reg (§tanhCfg B hB ys xs η β₁ β₂ e0)
"""),
)

_DIAG = lean_ns("""(∀ b < c.B, ∃ (j : Fin d) (a : ℝ), a ≠ 0 ∧ ∀ j', c.xs b j' = if j' = j then a else 0) ∧
    (∀ b < c.B, ∀ b' < c.B, b ≠ b' → ∀ j, c.xs b j ≠ 0 → c.xs b' j = 0)""")

ADAM_BATCH_DIAG_PIVOTS = Claim(
    name="adam_batch_diag_pivots",
    used_by=("the pivot structure of the moment-reading ideal program: every limit pivot is nonzero for diagonal inputs "
             "and any act meeting its hypotheses (no differentiability), so that program is rank stable there; for tanh, "
             "diagonal inputs are sign-distinct (`DiagInputs.signDistinct`, `adam_batch_tanh_dependent`)"),
    statement=("For DIAGONAL inputs (`DiagInputs`: every x_b, b < B, is a nonzero multiple of one standard basis vector, "
               "distinct inputs use distinct basis vectors: x_b = λ_b e_(σ b), σ injective, so d ≥ B), the limit pivots of ALL uses of "
               "W in the ideal batch Adam program of the consistent pair (the forward uses fI t b and the transposed uses "
               "bI t b, t ≤ T, b < B) are nonzero, under: `Reg c`; η ≠ 0; act injective; act' never 0 and not constant; "
               "ℓ'_b nonzero at the limit outputs E[v*_t act(h2*_(t,b))] (implied by ℓ'_b never 0); 0 ≤ β₁ < 1 "
               "(`AdamBatch.diag_pivots`). Proof, by induction over the slots in order: "
               "transposed uses as in `adam_batch_pivots` (`pivot_bI_step`); the forward use of slot (t, b): its limit input "
               "x1_(t,b) = act(λ_b hh_t(σ b)) depends on the Gaussian row coordinate of the transposed use bI (t−1) b of "
               "the same sample (through the newest entry of Adam's gradient history for the single column σ b, which "
               "separates g from −g when 0 ≤ β₁ < 1; its slope is the transposed pivot of that slot) or, at t = 0, on the "
               "coordinate σ b of U_0, and the limit inputs of the earlier forward uses do not (each reads the coordinates "
               "of its own sample only: the other samples enter the single column σ b' with coefficient 0). That coordinate "
               "is not after the earlier forward uses of the same step in the program's index order, so the later-use pivot "
               "lemma is used in its input-independence form (`pivot_ne_of_dep'`). Any inputs act' separates, of any "
               "rank: `adam_batch_sep_pivots` (a first-order argument)."),
    terms=(),
    lean_identity=lean_ns("""
∀ {d : ℕ} (c : §Cfg d) (T : ℕ), §Reg c → """) + _DIAG + lean_ns(""" → c.η ≠ 0 → Function.Injective c.act →
  (∀ x, c.dact x ≠ 0) → (∃ y1 y2, c.dact y1 ≠ c.dact y2) → """) + _DL_STAR + lean_ns(""" → 0 ≤ c.β₁ → c.β₁ < 1 →
  ∀ t : ℕ, t ≤ T → ∀ b < c.B, (""") + _FPIV + ") ∧\n    (" + TRANSPOSED_PIVOT + ")\n",
)

_GRAM = lean_ns("""(Matrix.of fun a b : Fin c.B => ∑ j, c.xs a j * c.xs b j).det ≠ 0""")

ADAM_BATCH_GRAM_PIVOTS = Claim(
    name="adam_batch_gram_pivots",
    used_by=("the pivot structure of the moment-reading ideal program: every limit pivot is nonzero for a nonsingular "
             "input Gram matrix"),
    statement=("For a batch whose input Gram matrix K = (⟨x_a, x_b⟩)_(a,b<B) is NONSINGULAR (so d ≥ B; the inputs are "
               "linearly independent; no diagonality), the limit pivots of ALL uses of W in the ideal batch Adam program of "
               "the consistent pair (the forward uses fI t b and the transposed uses bI t b, t ≤ T, b < B) are nonzero, "
               "under: `Reg c`; act differentiable with derivative act' (`HasDerivAt`), act' never 0 and not constant; "
               "ℓ'_b nonzero at the limit outputs E[v*_t act(h2*_(t,b))] (implied by ℓ'_b never 0); η ≠ 0; 0 ≤ β₁ < 1 (`AdamBatch.gram_pivots`). Proof: a nonsingular Gram matrix and "
               "act' ≠ 0 give `RidgeSep` (`ridgeSep_of_gram`: the ridge relation at one point contradicts linear "
               "independence), then `adam_batch_sep_pivots`. `gram_witness_det`: for every B ≥ 1 the standard "
               "basis of ℝ^B (d = B) has Gram matrix the identity, so the hypothesis is met on the whole ray B → ∞."),
    terms=(),
    lean_identity=lean_ns("""
∀ {d : ℕ} (c : §Cfg d) (T : ℕ), §Reg c → """) + _GRAM + lean_ns(""" → (∀ x, HasDerivAt c.act (c.dact x) x) →
  c.η ≠ 0 → (∀ x, c.dact x ≠ 0) → (∃ y1 y2, c.dact y1 ≠ c.dact y2) →
  """) + _DL_STAR + lean_ns(""" → 0 ≤ c.β₁ → c.β₁ < 1 → ∀ t : ℕ, t ≤ T → ∀ b < c.B, (""") + _FPIV + ") ∧\n    (" + TRANSPOSED_PIVOT + ")\n",
)

_SEP = lean_ns("""§RidgeSep c.dact c.xs c.B""")

ADAM_BATCH_SEP_PIVOTS = Claim(
    name="adam_batch_sep_pivots",
    used_by=("the pivot structure of the moment-reading ideal program: every limit pivot is nonzero for inputs act' "
             "separates, of any rank (B > d allowed); for tanh: `adam_batch_tanh_dependent`"),
    statement=("For a batch whose inputs act' separates (`RidgeSep act' xs B`: for no b < B, coefficients β and radius R "
               "does every Z ∈ ℝ^d have a point u with |u_j − Z_j| ≤ R and act'(⟨u, x_b⟩) x_b = Σ_(i<b) β_i act'(⟨u, x_i⟩) "
               "x_i; no rank condition on the inputs), the limit pivots of ALL uses of W in the ideal batch Adam program "
               "of the consistent pair (forward uses fI t b and transposed uses bI t b, t ≤ T, b < B) are nonzero, under: "
               "`Reg c`; act differentiable with derivative act' never 0 and not constant; ℓ'_b nonzero at the limit outputs "
               "E[v*_t act(h2*_(t,b))] (implied by ℓ'_b never 0); η ≠ 0; "
               "0 ≤ β₁ < 1 (`AdamBatch.sep_pivots`). Proof, by induction over the slots in order: transposed uses as in "
               "`adam_batch_pivots`. The forward use of slot (t, b) (`fwd_rel`): if its pivot were 0, its limit input "
               "would be, at every row, a fixed combination (β) of the earlier forward uses' limit inputs "
               "(`GenX.limit_span_of_pivot_zero`). Fix any Z as the U_0 column coordinates of the row and move, one sample "
               "a0 at a time, the Gaussian coordinates of the previous step's transposed uses (at t = 0 the U_0 "
               "coordinates) so that the newest Adam gradient entry of first-layer column j shifts by τ act'(h1_(t−1,a0)) "
               "x_(a0,j)/B; differentiating at τ = 0 gives Σ_j λ_j x_(a0,j) (Σ_b' y_b' x_(b',j)) = 0 for every a0 "
               "(λ_j > 0, `adS_newest_deriv`), hence Σ_b' y_b' x_b' = 0 (`lam_finish`): the RidgeSep relation at the "
               "first-layer row u of the base row, and |u − Z| ≤ R uniformly because Adam's update is bounded "
               "(`hh_dev`). A nonsingular Gram matrix implies RidgeSep (`ridgeSep_of_gram`); for tanh every batch of "
               "nonzero inputs pairwise distinct up to sign satisfies it (`adam_batch_tanh_dependent`)."),
    terms=(),
    lean_identity=lean_ns("""
∀ {d : ℕ} (c : §Cfg d) (T : ℕ), §Reg c → """) + _SEP + lean_ns(""" → (∀ x, HasDerivAt c.act (c.dact x) x) →
  c.η ≠ 0 → (∀ x, c.dact x ≠ 0) → (∃ y1 y2, c.dact y1 ≠ c.dact y2) →
  """) + _DL_STAR + lean_ns(""" → 0 ≤ c.β₁ → c.β₁ < 1 → ∀ t : ℕ, t ≤ T → ∀ b < c.B, (""") + _FPIV + ") ∧\n    (" + TRANSPOSED_PIVOT + ")\n",
)

ADAM_BATCH_TANH_DEPENDENT = Claim(
    name="adam_batch_tanh_dependent",
    used_by=("the pivot structure of the moment-reading ideal program for tanh: nonzero limit pivots for every batch of "
             "nonzero inputs pairwise distinct up to sign, with no rank condition (B > d allowed); the input condition "
             "is necessary"),
    statement=("Configuration c = (B > 0, tanh, 1 − tanh², ℓ'_b = y_b · dlogistic(y_b ·) with labels y_b ≠ 0, inputs x_b, "
               "η, β₁, β₂, ε) with η ≠ 0, 0 ≤ β₁ < 1, 0 < β₂ < 1, ε > 0 (`AdamBatch.tanhCfg`), and inputs that are nonzero "
               "with x_a ≠ x_b and x_a ≠ −x_b for a ≠ b < B (`SignDistinct`; any rank: linearly dependent inputs and "
               "B > d are allowed): every limit pivot of the forward and transposed uses is nonzero "
               "(`adam_batch_sep_pivots` with `ridgeSep_tanh`). The input condition is necessary: a "
               "zero input has act(h1) = 0, and x_a = ±x_b gives act(h1_a) = ±act(h1_b) exactly at every width and step "
               "(tanh is odd), so a forward pivot is 0. It contains the nonsingular-Gram and the diagonal tanh batches "
               "(`signDistinct_of_gram`, `DiagInputs.signDistinct`). Non-vacuity (second conjunct): x_b = (b + 1) ∈ ℝ¹ "
               "satisfies the input condition for every B (B > d = 1 on the whole ray), and its Gram matrix is singular "
               "at B = 2."),
    terms=(),
    lean_identity=lean_ns("""
(∀ {d : ℕ} (B : ℕ) (hB : 0 < B) (ys : ℕ → ℝ) (xs : ℕ → Fin d → ℝ) (η β₁ β₂ e0 : ℝ) (T : ℕ),
  (∀ b < B, ys b ≠ 0) → η ≠ 0 → 0 ≤ β₁ → β₁ < 1 → 0 < β₂ → β₂ < 1 → 0 < e0 → §SignDistinct B xs →
  let c := §tanhCfg B hB ys xs η β₁ β₂ e0
  ∀ t : ℕ, t ≤ T → ∀ b < c.B, (""") + _FPIV + ") ∧\n    (" + TRANSPOSED_PIVOT + lean_ns(""")) ∧
((∀ B : ℕ, §SignDistinct B §depXs) ∧ (Matrix.of fun a b : Fin 2 => ∑ j, §depXs a j * §depXs b j).det = 0)
"""),
)

_OUT = lean_ns("""BatchLimit.netOut {act} (§run {c} (§init {c} T Ws) t).W (§run {c} (§init {c} T Ws) t).U
          (§run {c} (§init {c} T Ws) t).v ({x})""")

ADAM_BATCH_DEDUP = Claim(
    name="adam_batch_dedup",
    used_by=("repeated, antipodal and zero inputs in a batch: `adam_batch_cancel_pivot_zero` (4), "
             "`adam_batch_tanh_weighted_limit`; expresses the limit of an expanded batch by the distinct batch's"),
    statement=("Exact deduplication with signs (`Dedup c c' σ s`): sample b of c has the input s_b x'_(σ b) of the "
               "distinct batch c', with act(s_b z) = s_b act(z) and, if s_b ≠ 0, act'(s_b z) = act'(z) (copies s_b = 1 "
               "for any act; antipodal copies s_b = −1 for an odd act with an even act'; zero inputs s_b = 0 when "
               "act(0) = 0), and the loss derivatives aggregate, ℓ̃'_u(f) = (B'/B) Σ_(σ b = u) s_b ℓ'_b(s_b f) "
               "(`Programs.Agg`). Then every Adam run of c is the run of c' (each per-sample gradient is s_b ℓ'_b(s_b f) "
               "times the class's for the loss derivative 1, `BatchLimit.netGrad*_smul`). If B' ≤ B, convergence of "
               "c''s output on x'_(σ b) to L transfers to c's output on x_b with limit s_b L (the output is s_b "
               "times the class's at every width), and convergence of any trained-network observable transfers "
               "unchanged."),
    terms=(),
    lean_identity=lean_ns("""
∀ {d : ℕ} (c c' : §Cfg d) (σ : ℕ → ℕ) (s : ℕ → ℝ), §Dedup c c' σ s →
  (∀ {n : ℕ} (S0 : §Net n d) (t : ℕ), §run c' S0 t = §run c S0 t) ∧
  (c'.B ≤ c.B → ∀ (T t b : ℕ) (L : ℝ), b < c.B →
    Programs.InProb.ToConst (M := §K c'.B d T + 1) (fun (n : ℕ) (Ws : Programs.Idx (§K c'.B d T + 1) n → ℝ) =>
      """) + _OUT.format(act="c'.act", c="c'", x="c'.xs (σ b)") + lean_ns(""") L →
    Programs.InProb.ToConst (M := §K c.B d T + 1) (fun (n : ℕ) (Ws : Programs.Idx (§K c.B d T + 1) n → ℝ) =>
      """) + _OUT.format(act="c.act", c="c", x="c.xs b") + lean_ns(""") (s b * L)) ∧
  (c'.B ≤ c.B → ∀ (T t : ℕ) (F : ∀ n, §Net n d → ℝ) (L : ℝ),
    Programs.InProb.ToConst (M := §K c'.B d T + 1)
      (fun n Ws => F n (§run c' (§init c' T Ws) t)) L →
    Programs.InProb.ToConst (M := §K c.B d T + 1)
      (fun n Ws => F n (§run c (§init c T Ws) t)) L)
"""),
)

ADAM_BATCH_DEDUP_QUANTITIES = Claim(
    name="adam_batch_dedup_quantities",
    used_by="the empirical averages of expanded batches, `adam_batch_tanh_weighted_limit`",
    statement=("Exact, every width and network state: under `Dedup c c' σ s`, if sample b's loss derivative at s_b f "
               "is s_b r times its class's at f (s_b ≠ 0), each of the five quantities selected by `adam_batch_limit` "
               "(h1, act(h1), h2, v, δh2) of sample b is a fixed multiple (`qCoef`: s_b, s_b, s_b, 1, s_b r) of the same "
               "quantity of its class; for a zero sample (s_b = 0) h1, act(h1), h2 vanish and δh2 = ℓ'_b(0) act'(0) v "
               "(`qIdx` reads v). The finite-width identification behind the empirical averages of expanded batches."),
    terms=(),
    lean_identity=lean_ns("""
∀ {d n : ℕ} (c c' : §Cfg d) (σ : ℕ → ℕ) (s : ℕ → ℝ), §Dedup c c' σ s → ∀ (S : §Net n d) (b : ℕ), b < c.B →
  ∀ r : ℝ, (s b ≠ 0 → ∀ f, c.dl b (s b * f) = s b * r * c'.dl (σ b) f) → ∀ (k : Fin 5) (i : Fin n),
  ![BatchLimit.netH1 S.U (c.xs b) i, c.act (BatchLimit.netH1 S.U (c.xs b) i),
    BatchLimit.netH2 c.act S.W S.U (c.xs b) i, S.v i,
    BatchLimit.netDelta2 c.act c.dact (c.dl b) S.W S.U S.v (c.xs b) i] k =
  §qCoef (s b) r (c.dl b 0 * c.dact 0) k *
  ![BatchLimit.netH1 S.U (c'.xs (σ b)) i, c'.act (BatchLimit.netH1 S.U (c'.xs (σ b)) i),
    BatchLimit.netH2 c'.act S.W S.U (c'.xs (σ b)) i, S.v i,
    BatchLimit.netDelta2 c'.act c'.dact (c'.dl (σ b)) S.W S.U S.v (c'.xs (σ b)) i] (§qIdx (s b) k)
"""),
)

_SGN = lean_ns("""(∀ b < B, σ b < B') → (∀ b < B, s b = 1 ∨ s b = -1 ∨ s b = 0) → (∀ b < B, s b ≠ 0 → s b * ys b = κ (σ b)) →
  (∀ u < B', ((Finset.range B).filter fun b => σ b = u ∧ s b ≠ 0).card = mult u) →""")

ADAM_BATCH_TANH_WEIGHTED = Claim(
    name="adam_batch_tanh_weighted",
    used_by="expanded batches (repeated, antipodal and zero inputs, unequal multiplicities) trained by Adam",
    statement=("Exact at every width and for every number of steps: if sample b of an expanded batch has the input "
               "s_b x_(σ b) (s_b ∈ {1, −1, 0}: a copy, an antipodal copy or a zero input of one of B' distinct inputs) and "
               "the label y_b, the signed labels agree on each class (s_b y_b = κ_(σ b) when s_b ≠ 0), and class u has "
               "m_u samples with s_b ≠ 0, Adam on the expanded batch (`expCfg`) equals Adam on the distinct inputs with "
               "labels κ_u and logistic loss derivatives weighted by B' m_u / B (`adam_batch_dedup`: tanh odd, tanh' even, "
               "s ylogistic(y)(s f) = ylogistic(s y)(f)). No Gram, regularity or Gaussian hypothesis. The "
               "weighted pivots and limit: `adam_batch_tanh_weighted_limit`."),
    terms=(),
    lean_identity=lean_ns("""
∀ {d : ℕ} (B B' : ℕ) (hB : 0 < B) (hB' : 0 < B') (σ mult : ℕ → ℕ) (s ys κ : ℕ → ℝ) (xs : ℕ → Fin d → ℝ)
  (η β₁ β₂ e0 : ℝ),
  """) + _SGN + lean_ns("""
  ∀ {n : ℕ} (S : §Net n d) (t : ℕ),
    §run (§weightedTanhCfg B' hB' κ xs (fun u => (B' : ℝ) * mult u / B) η β₁ β₂ e0) S t =
      §run (§expCfg hB σ s ys xs η β₁ β₂ e0) S t
"""),
)

_STAR_W = lean_ns("(§uStar c T (§Fstar c T) (§Gstar c T) ξ) (§zStar c T (§Fstar c T) (§Gstar c T) ξ)")

ADAM_BATCH_TANH_WEIGHTED_LIMIT = Claim(
    name="adam_batch_tanh_weighted_limit",
    used_by=("the trained averages of an expanded tanh / logistic batch (repeated, antipodal and zero inputs, unequal "
             "multiplicities) in terms of the weighted distinct batch; its outputs: `adam_batch_cancel_pivot_zero` (4)"),
    statement=("Configuration: B' ≥ 1 distinct inputs x_u ∈ ℝ^d and an expanded batch of B samples b with input "
               "s_b x_(σ b) (s_b ∈ {1, −1, 0}) and label y_b (`expCfg`), signed labels agreeing on each class "
               "(s_b y_b = κ_(σ b) when s_b ≠ 0), class u with m_u samples of nonzero sign, tanh with the logistic "
               "loss, 0 < β₂ < 1, ε > 0. With `wCfg` the distinct configuration with labels κ_u and loss derivatives "
               "weighted by B' m_u / B (`adam_batch_tanh_weighted`), every degree-1 pseudo-Lipschitz average of the "
               "expanded network's executed quantities h1, tanh(h1), h2, v, δh2 (times t ≤ T, samples b < B) converges "
               "in probability to the weighted limit expectation (`adam_batch_limit`) at the class σ b of the quantity "
               "`qIdx (s_b) k` times `sCoef` (s_b for h1, tanh(h1), h2; 1 for v; s_b / w_u for δh2, w_u = B' m_u / B, "
               "with m_u ≥ 1; for a zero sample δh2 = ℓ'_b(0) tanh'(0) v). Non-vacuity (second conjunct): the four "
               "samples of `signed_fibers_witness` (σ = 0, 0, 0, 1; signs 1, −1, 0, 1; labels 1, −1, 1, 1; "
               "multiplicities 2, 1). Not covered: signed labels inconsistent within a class (their outputs: "
               "`adam_batch_cancel_pivot_zero` (4))."),
    terms=(),
    lean_identity=lean_ns("""
(∀ {d : ℕ} (B B' : ℕ) (hB : 0 < B) (hB' : 0 < B') (σ mult : ℕ → ℕ) (s ys κ : ℕ → ℝ) (xs : ℕ → Fin d → ℝ)
  (η β₁ β₂ e0 : ℝ) (T : ℕ),
  """) + _SGN + lean_ns("""
  (∀ u < B', 0 < mult u) → 0 < β₂ → β₂ < 1 → 0 < e0 →
  let c := §wCfg B hB' mult κ xs η β₁ β₂ e0
  let ce := §expCfg hB σ s ys xs η β₁ β₂ e0
  ∀ {D : ℕ} (sel : Fin D → Fin 5 × ℕ × ℕ), (∀ e, (sel e).2.1 ≤ T) → (∀ e, (sel e).2.2 < B) →
    ∀ (f : (Fin D → ℝ) → ℝ) (L : ℝ), Limits.PseudoLipschitz f L 1 →
    Programs.InProb.ToConst (M := §K B d T + 1)
      (fun n Ws => (∑ i, f fun e => §netQ ce T Ws (sel e).1 (sel e).2.1 (sel e).2.2 i) / n)
      (∫ ξ, f (fun e => §sCoef B B' σ mult s ys (sel e).2.2 (sel e).1
          * §trainQ c (§qIdx (s (sel e).2.2) (sel e).1) (sel e).2.1 (σ (sel e).2.2) """) + _STAR_W + lean_ns(""")
        ∂(Programs.stdPi (§K B' d T)))) ∧
(let σ : ℕ → ℕ := fun b => if b < 3 then 0 else 1
  let s : ℕ → ℝ := fun b => if b = 1 then -1 else if b = 2 then 0 else 1
  let ys : ℕ → ℝ := fun b => if b = 1 then -1 else 1
  let mult : ℕ → ℕ := fun u => if u = 0 then 2 else 1
  (∀ b < 4, σ b < 2) ∧ (∀ b < 4, s b = 1 ∨ s b = -1 ∨ s b = 0) ∧ (∀ b < 4, s b ≠ 0 → s b * ys b = 1) ∧
    (∀ u < 2, ((Finset.range 4).filter fun b => σ b = u ∧ s b ≠ 0).card = mult u) ∧ (∀ u < 2, 0 < mult u) ∧
    mult 0 ≠ mult 1 ∧ s 1 = -1 ∧ s 2 = 0)
"""),
)

_AGG = lean_ns("(§aggTanhCfg B hB' σ s ys xs η β₁ β₂ e0)")


ADAM_BATCH_CANCEL_PIVOT_ZERO = Claim(
    name="adam_batch_cancel_pivot_zero",
    used_by=("the boundary of the pivot theory: a class whose signed labels cancel has a zero transposed pivot, so the "
             "moment-reading ideal program is not rank stable; the limit still holds (`adam_batch_limit` needs no "
             "pivots, (4)); inconsistent classes that do not cancel have nonzero pivots when the aggregated derivative "
             "avoids 0 at the limit outputs (witnessed for small η)"),
    statement=("(1) For every configuration with `Reg c`, every T and every class b < B, the step-0 limit output "
               "f*_(0,b) = E[v_0 act(h2*_(0,b))] is 0 (`mom_out0`: the Ż coefficients of the forward use fI 0 b on the "
               "earlier transposed uses vanish, since its input reads the first-layer coordinates only, `cxU_fI0`, so "
               "the integrand is odd in v_0); hence if ℓ'_b(0) = 0 the limit input ℓ'_b(f*_(0,b)) v_0 act'(h2) of the "
               "step-0 transposed use bI 0 b is identically 0 and its limit pivot is 0 (`bI0_pivot_zero`). "
               "(2) Every signed "
               "expanded tanh / logistic batch (input s_b x_(σ b), s_b ∈ {1, −1, 0}, label y_b; labels not required "
               "consistent) deduplicates exactly to `aggTanhCfg`, class u with the loss derivative "
               "(B' / B) Σ_(σ b = u) ℓ'_(s_b y_b)(f), regular for 0 < β₂ < 1, ε > 0. If class u cancels "
               "(Σ_(σ b = u) s_b y_b = 0), the bI 0 u pivot of `aggTanhCfg` is 0, in the given class order. "
               "(3) Non-vacuity at a class u ≠ 0 after a non-cancelling class: (x_0, 1), (x_1, 1), (−x_1, 1), "
               "x_u = u + 1 ∈ ℝ¹: class 1 cancels and its bI 0 1 pivot is 0, while class 0 has ℓ̃'_0(0) ≠ 0 and a "
               "nonzero bI 0 0 pivot (`bI00_pivot_ne`). (4) Every signed expanded batch, cancelling classes included, "
               "has a limit: its executed output on sample b after t ≤ T steps converges in probability to s_b times "
               "the aggregated limit E[v*_t tanh(h2*_(t,σ b))] (B' ≤ B; `adam_batch_limit` needs no pivots). (5) If "
               "every aggregated class derivative is nonzero at the limit outputs E[v*_t tanh(h2*_(t,u))] (t ≤ T), all "
               "pivots of `aggTanhCfg` are nonzero (nonzero inputs pairwise distinct up to sign, any rank, η ≠ 0, "
               "0 ≤ β₁ < 1). (6) Non-vacuity of (5) for every T, with a non-cancelling inconsistent "
               "class: eight copies of (x, 1) and one (−x, 1) (`wS`), whose derivative (e^f − 8) / (9 (1 + e^f)) "
               "changes sign at log 8; for |η| ≤ η₀(T, β₂, ε) every limit output is at most 1 + |η| B_t ≤ 2 "
               "(`abs_outLim_le`), so the derivative avoids 0 there."),
    terms=(),
    lean_identity=lean_ns("""
(∀ {d : ℕ} (c : §Cfg d) (T : ℕ), §Reg c → ∀ b < c.B,
  """) + _OUT_STAR.replace(") t\n", ") 0\n").replace(") t b)", ") 0 b)") + lean_ns(""" = 0 ∧ (c.dl b 0 = 0 →
    """) + _pivot("§bI c.B d 0 b", rel="= 0") + lean_ns(""")) ∧
(∀ {d : ℕ} (B B' : ℕ) (hB : 0 < B) (hB' : 0 < B') (σ : ℕ → ℕ) (s ys : ℕ → ℝ) (xs : ℕ → Fin d → ℝ)
  (η β₁ β₂ e0 : ℝ), (∀ b < B, σ b < B') → (∀ b < B, s b = 1 ∨ s b = -1 ∨ s b = 0) → 0 < β₂ → β₂ < 1 → 0 < e0 →
  §Dedup (§expCfg hB σ s ys xs η β₁ β₂ e0) """) + _AGG + lean_ns(""" σ s ∧ §Reg """) + _AGG + lean_ns(""" ∧
    ∀ u < B', ∑ b ∈ (Finset.range B).filter (fun b => σ b = u), s b * ys b = 0 →
      ∀ T : ℕ, let c := """) + _AGG + lean_ns("""
      """) + _pivot("§bI c.B d 0 u", rel="= 0").replace("\n", "\n    ") + lean_ns(""") ∧
(§SignDistinct 2 §depXs ∧ ∀ (η β₁ β₂ e0 : ℝ) (T : ℕ), 0 < β₂ → β₂ < 1 → 0 < e0 →
  let σ : ℕ → ℕ := fun b => if b = 0 then 0 else 1
  let s : ℕ → ℝ := fun b => if b = 2 then -1 else 1
  let c := §aggTanhCfg 3 two_pos σ s (fun _ => 1) §depXs η β₁ β₂ e0
  §Dedup (§expCfg three_pos σ s (fun _ => 1) §depXs η β₁ β₂ e0) c σ s ∧ §Reg c ∧ c.dl 0 0 ≠ 0 ∧ c.dl 1 0 = 0 ∧
    """) + _pivot("§bI c.B 1 0 1", "1", "= 0") + " ∧\n    " + _pivot("§bI c.B 1 0 0", "1") + lean_ns(""") ∧
(∀ {d : ℕ} (B B' : ℕ) (hB : 0 < B) (hB' : 0 < B') (σ : ℕ → ℕ) (s ys : ℕ → ℝ) (xs : ℕ → Fin d → ℝ)
  (η β₁ β₂ e0 : ℝ) (T : ℕ), (∀ b < B, σ b < B') → (∀ b < B, s b = 1 ∨ s b = -1 ∨ s b = 0) → B' ≤ B →
  0 < β₂ → β₂ < 1 → 0 < e0 →
  let c := """) + _AGG + lean_ns("""
  ∀ t : ℕ, t ≤ T → ∀ b < B, ∀ ε : ℝ, 0 < ε →
    Filter.Tendsto (fun n => Programs.matsLaw (§K B d T + 1) n {Ws | ε ≤ |BatchLimit.netOut Real.tanh
        (§run (§expCfg hB σ s ys xs η β₁ β₂ e0) (§init (§expCfg hB σ s ys xs η β₁ β₂ e0) T Ws) t).W
        (§run (§expCfg hB σ s ys xs η β₁ β₂ e0) (§init (§expCfg hB σ s ys xs η β₁ β₂ e0) T Ws) t).U
        (§run (§expCfg hB σ s ys xs η β₁ β₂ e0) (§init (§expCfg hB σ s ys xs η β₁ β₂ e0) T Ws) t).v
        (fun j => s b * xs (σ b) j)
      - s b * ∫ ξ, §vv c (§uStar c T (§Fstar c T) (§Gstar c T) ξ) (§zStar c T (§Fstar c T) (§Gstar c T) ξ) t
          * Real.tanh (§h2 c (§uStar c T (§Fstar c T) (§Gstar c T) ξ) (§zStar c T (§Fstar c T) (§Gstar c T) ξ) t
            (σ b)) ∂(Programs.stdPi (§K B' d T))|}) Filter.atTop (nhds 0)) ∧
(∀ {d : ℕ} (B B' : ℕ) (hB' : 0 < B') (σ : ℕ → ℕ) (s ys : ℕ → ℝ) (xs : ℕ → Fin d → ℝ) (η β₁ β₂ e0 : ℝ) (T : ℕ),
  §SignDistinct B' xs → η ≠ 0 → 0 ≤ β₁ → β₁ < 1 → 0 < β₂ → β₂ < 1 → 0 < e0 →
  let c := """) + _AGG + lean_ns("""
  """) + _DL_STAR + lean_ns(""" →
  ∀ t : ℕ, t ≤ T → ∀ b < c.B, (""") + _FPIV + ") ∧\n    (" + TRANSPOSED_PIVOT + lean_ns(""")) ∧
(∀ {d : ℕ} (xs : ℕ → Fin d → ℝ) (β₁ β₂ e0 : ℝ) (T : ℕ), 0 < β₂ → β₂ < 1 → 0 < e0 →
  ∃ η₀ > 0, ∀ η : ℝ, |η| ≤ η₀ →
    let c := §aggTanhCfg 9 one_pos (fun _ => 0) §wS (fun _ => 1) xs η β₁ β₂ e0
    ∑ b ∈ Finset.range 9, §wS b * 1 ≠ 0 ∧ """) + _DL_STAR.replace("t b)", "t b)") + lean_ns(""")
"""),
)

CLAIMS: tuple[Claim, ...] = (ADAM_BATCH_GRADIENT, ADAM_BATCH_EXECUTED, ADAM_BATCH_OUTER_CONSISTENT,
                             ADAM_BATCH_PW_LIMIT, ADAM_BATCH_LIMIT, ADAM_BATCH_RELU_LIMIT,
                             ADAM_BATCH_RELU_NULL_TOP, ADAM_BATCH_RELU_LIMIT_DISJOINT, ADAM_BATCH_RELU_WITNESS,
                             ADAM_BATCH_PIVOTS, ADAM_BATCH_TANH_LOGISTIC, ADAM_BATCH_DIAG_PIVOTS,
                             ADAM_BATCH_GRAM_PIVOTS, ADAM_BATCH_SEP_PIVOTS, ADAM_BATCH_TANH_DEPENDENT,
                             ADAM_BATCH_DEDUP,
                             ADAM_BATCH_DEDUP_QUANTITIES, ADAM_BATCH_TANH_WEIGHTED,
                             ADAM_BATCH_TANH_WEIGHTED_LIMIT, ADAM_BATCH_CANCEL_PIVOT_ZERO)

__all__ = claim_exports(globals())
