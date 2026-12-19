"""The pre-norm transformer under the shipped Adam as an instance of the generic Adam network IR
(`claims/adam_net.py`): `deep_transformer(qk_norm=False, scale_heads=False)` with head dimension = d_ff = width n and H
heads, L layers, S positions, in the Lean gauge of the engine's ADAM table (`derive_for` + `parameterize`; pinned and
differential-tested against the shipped `EngineOptimizer` in tests/test_claims_transformer_adam.py).

Lean: statements generated into `formal/TensorEngine/Generated/TransformerAdam.lean`; proofs in
`formal/TensorEngine/Proofs/TransformerAdam.lean` (lemmas under `formal/TensorEngine/Proofs/Transformer/`). Every
statement is at a FIXED depth L: the L^-1 of the residual factor and of the block epsilons are constants of the
configuration, so none of these statements verifies a depth exponent.
"""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "TransformerAdam"
LEAN_IMPORTS = ("TensorEngine.Proofs.Transformer.Limit",
                "TensorEngine.Proofs.Transformer.QK",
                "TensorEngine.Proofs.Transformer.InitPos")
EXTRA_THEOREMS: tuple[str, ...] = ("Programs.Transformer.witnessCfg_witness",
                                   "Programs.Transformer.ceWitnessCfg_witness",
                                   "Programs.Transformer.witnessCfg_hloss")

X = "Programs.Transformer"
_AN = "Programs.AdamNet"
_NET = f"({X}.tfF c).net"
_FW = f"({X}.tfF c).fw"
_RE = "Programs.AdamNet.RE"
_ARRAYS = f"Programs.Idx ({_NET}.nMat T) n → ℝ"
_ENGINE = ("`derive_for` + `parameterize` on `deep_transformer(qk_norm=False, scale_heads=False)` under ADAM (per-group "
           "init / lr / eps width and depth exponents, residual L^-1 and scores n^-1 factors), which "
           "tests/test_claims_transformer_adam.py pins; the Lean gauge is tied to the shipped `EngineOptimizer` through "
           "a Python transcription of the Lean run (the differential test), not by executing the Lean; W_q / W_k's eps "
           "excepted: the shipped engine sizes them at their init reading, n^-1/2 below `Cfg.epsN`'s (the training "
           "gradient), which these statements do not cover")
_FORWARD = ("The network (`Transformer/Net.lean`): the executed `Ops` transformer with embedding E x_p, L pre-norm "
            "layers (RMS norms with gains, H heads of causal softmax attention with scores ⟨Q, K⟩_n/n, residual factor "
            "c₀/L, a d_ff = n MLP with activation act), the final norm and the untied readout R with multiplier 1/n, "
            "on S positions")
_NETWORK = (_FORWARD + ", trained by the shipped Adam, the run of its generic IR, the network `(tfF c).net` generated "
            "from the forward IR `tfF` by reverse mode (`netState`: one bias-corrected `matrixStep` per parameter "
            "(matrix, embedding column, readout row, gain) per step, ε outside the root) at the Lean-gauge rates "
            "`Cfg.lrN`, `Cfg.epsN`")
_REG = ("`Reg`: every ℓ_p' Lipschitz, act Lipschitz, act' bounded and Lipschitz, ε_norm > 0, 0 < β₂ < 1 "
        "(β₁ any real: where β₁^t = 1 the update is 0, outside the shipped range), every group epsilon positive; "
        "the lrs and c₀ are arbitrary")
_DEPTH = ("L, H, S, d, O and T are fixed: the width limit does not verify the depth exponents (the L^-1 of the "
          "residual and of the block epsilons are constants here)")
_UPPER = ("Verifies the upper side for the init, lr, residual and score factors (finite limits, which too-small "
          "exponents also give); ε > 0 at its exponent is a hypothesis of the route (ε → 0 can fail), not a verified "
          "side")

TRANSFORMER_ADAM_EXECUTED = Claim(
    name="transformer_adam_executed",
    used_by=(_ENGINE + "; the executed network is the generic IR's run (`adam_net_exec_eq`), so the limits of "
             "`adam_net_mom_limit` and `adam_net_avg_limit` apply to it"),
    statement=("Exact, every width n, every L, H, S, d, O, every weight value. " + _NETWORK + ". Started from the "
               "entries read from the program's arrays (`readOff`: embedding columns and readout rows the program's "
               "Gaussian columns, matrices its blocks, gains 1). Training is the IR run (`netState`, `Net.exRun`). "
               "At the run's weights after t steps (`runW`), every forward field of the executed network, its outputs, "
               "scores, attention weights and stream ms are the IR's row expressions and moments (proved, "
               "`ExecFwd`); the backward fields (`Fld.adj`: `Weights.fld`) are the generated adjoint rows (`fldRE`), "
               "not claimed to be loss derivatives (the parameter gradients built from them are, "
               "`transformer_adam_gradient`). Limitation: the gauge `Cfg.lrN` / `Cfg.epsN` is checked in "
               "tests/test_claims_transformer_adam.py only against a hand-written Python transcription of `Cfg.lean` "
               "(`_lean_lrN`, `_lean_epsN`), not against the Lean itself; not part of this statement. It is the "
               "shipped Adam for 0 ≤ β₁ < 1, 0 ≤ β₂ < 1, ε > 0; outside that range Lean's x/0 = 0 and √ of a "
               "negative = 0 give junk values where torch gives NaN or rejects the betas."),
    terms=(),
    lean_identity=f"""
∀ (c : {X}.Cfg) {{T : ℕ}} (t : ℕ) {{n : ℕ}} (Ws : {_ARRAYS}),
  (∀ (F : {X}.Fld c.L c.H c.S c.O) (i : Fin n),
    ({X}.runW c T Ws t).fld F i = {X}.exRow c T Ws t ({X}.fldRE F) i) ∧
  (∀ (p : Fin c.S) (o : Fin c.O), ({X}.runW c T Ws t).f p o = {X}.exMom c T Ws t ({X}.FTag.f p o)) ∧
  (∀ (l : Fin c.L) (h : Fin c.H) (p q : Fin c.S),
    (({X}.runW c T Ws t).fwd l).sc h p q = {X}.exMom c T Ws t ({X}.FTag.s l h p q)) ∧
  (∀ (l : Fin c.L) (h : Fin c.H) (p q : Fin c.S), (({X}.runW c T Ws t).fwd l).P h p q =
    Ops.causalSoftmaxRow p (fun j : Fin c.S => {X}.exMom c T Ws t ({X}.FTag.s l h p j)) q) ∧
  ∀ (l : Fin (c.L + 1)) (p : Fin c.S),
    Programs.Stab.ms (({X}.runW c T Ws t).x l p) = {X}.exMom c T Ws t ({X}.FTag.msx l p)
""",
)

_RUN = f"({X}.runW c T Ws t)"
_RUN1 = f"({X}.runW c T Ws (t + 1))"
_OWN = f"{_RUN}.own {_RUN1}"
_ROW1 = f"{X}.exRow c T Ws (t + 1)"
_NRM = f"{X}.nrm c.εN"

TRANSFORMER_OWN_EXECUTED = Claim(
    name="transformer_own_executed",
    used_by=(_ENGINE + "; the own updates (`Weights.own`) of the network are the generic IR's own-update quantities "
             "(`adam_net_own_limit`, `adam_net_vown_limit`), the engine's maximal-update desideratum (each update "
             "moves its layer's output by Θ(1), recipe step 3)"),
    statement=("Exact, every width n, every weight value. Training is the IR run (`netState`); for the network of "
               "`transformer_adam_executed` (forward quantities proved equal to the IR's, `ExecFwd`), the own "
               "update of each parameter group at step t + 1 (`Weights.own` from the weights after t steps to those "
               "after t + 1) is the IR's parameter change between those steps applied to the IR's row expression of "
               "the group's input at step t + 1: the embedding Σ_a Δw_a x_pa; a matrix (ΔW input row)/√n; a norm "
               "gain Δγ times the RMS-normalised input; the readout (Σ_i Δw_oi z_pi)/n. The own update is the "
               "network's change of the group's output through its own parameter change, not the change of the "
               "stream (which the trained embedding alone moves by Θ(1))."),
    terms=(),
    lean_identity=f"""
∀ (c : {X}.Cfg) {{T : ℕ}} (t : ℕ) {{n : ℕ}} (Ws : {_ARRAYS}),
  let S := {_NET}.exRun T Ws t
  let S' := {_NET}.exRun T Ws (t + 1)
  (∀ (p : Fin c.S) (i : Fin n), {_OWN} {X}.Group.embed p i =
    ∑ a : Fin c.d, (S'.w ({X}.Vec.emb a) i - S.w ({X}.Vec.emb a) i) * c.x p a) ∧
  (∀ (m : {X}.Mat c.L c.H) (p : Fin c.S) (i : Fin n), {_OWN} ({X}.Group.mat m) p i =
    (∑ j : Fin n, (S'.W m i j - S.W m i j) * {_ROW1} ({X}.matInRE m p) j) * (1 / Real.sqrt n)) ∧
  (∀ (l : Fin c.L) (p : Fin c.S) (i : Fin n), {_OWN} ({X}.Group.gainA l) p i =
    (S'.w ({X}.Vec.gA l) i - S.w ({X}.Vec.gA l) i) *
      {_ROW1} ({_NRM} ({_FW} ({X}.FTag.msx l.castSucc p)) ({_RE}.row ({_FW} ({X}.FTag.x l.castSucc p)))) i) ∧
  (∀ (l : Fin c.L) (p : Fin c.S) (i : Fin n), {_OWN} ({X}.Group.gainM l) p i =
    (S'.w ({X}.Vec.gM l) i - S.w ({X}.Vec.gM l) i) *
      {_ROW1} ({_NRM} ({_FW} ({X}.FTag.msy l p)) ({_RE}.row ({_FW} ({X}.FTag.y l p)))) i) ∧
  (∀ (p : Fin c.S) (i : Fin n), {_OWN} {X}.Group.gainF p i =
    (S'.w {X}.Vec.gF i - S.w {X}.Vec.gF i) *
      {_ROW1} ({_NRM} ({_FW} ({X}.FTag.msx (Fin.last c.L) p))
        ({_RE}.row ({_FW} ({X}.FTag.x (Fin.last c.L) p)))) i) ∧
  ∀ (p : Fin c.S) (o : Fin c.O), {_OWN} {X}.Group.readout p o =
    (∑ i : Fin n, (S'.w ({X}.Vec.rd o) i - S.w ({X}.Vec.rd o) i) * {_ROW1} ({_RE}.row ({_FW} ({X}.FTag.z p))) i) *
      (1 / (n : ℝ))
""",
)

TRANSFORMER_ADAM_GRADIENT = Claim(
    name="transformer_adam_gradient",
    used_by=(_ENGINE + "; the parameter gradients the IR's Adam step of `transformer_adam_executed` uses are the loss "
             "gradient of the executed network (recipe step 5: the optimizer calculus acts on the gradient), so the "
             "limits of `transformer_adam_limit` are about gradient training of Σ_p ℓ_p when dl = ∇ℓ_p, dact = act' "
             "off the activation's kinks and the iterates avoid them"),
    statement=("Exact, every width n > 0, every L, H, S, d, O, every weight value. " + _FORWARD
               + "; the gradients are those `Net.step` feeds Adam. Under ε_norm > 0, act Lipschitz at the points of a "
               "set K (`LipAt`) with act' = `dact` off K (relu-type: K the kinks), and each ℓ_p having gradient `dl` "
               "(`Cfg.dl`), "
               "the loss Σ_p ℓ_p(f_p) of the executed network with the IR's matrices W and vector parameters w "
               "(`Weights.ofIR`) along any line (W + s dW, w + s dw) has at every time s the derivative "
               "Σ gradient · direction, with the matrix gradients `mOuterW` / (n√n) and the vector gradients "
               "`vOuterW` / n of the generated network `(tfF c).net` at the point of the line, except at times s where "
               "some MLP pre-activation of the executed network is in K (K = ∅ for a differentiable act); the times "
               "where the formula fails are countably many when K is countable. Zero RMS mean squares are covered: the "
               "scale is smooth on the half-line the mean squares live in. Route: reverse mode generates the "
               "adjoints of the forward IR `tfF`, whose gradients "
               "are the loss gradients (`FNet.badTimes_subset_hit`, `tfF_kinks`); the backward signals themselves "
               "are not claimed to be loss derivatives. The "
               "squared-loss witness satisfies the loss hypothesis (`witnessCfg_hloss`); gelu' = `geluVjp 1` is not "
               "proved here."),
    terms=(),
    lean_identity=f"""
∀ (c : {X}.Cfg) (K : Set ℝ), 0 < c.εN → (∀ u ∈ K, {_AN}.LipAt c.act u) → (∀ u ∉ K, HasDerivAt c.act (c.dact u) u) →
  (∀ (p : Fin c.S) (f : Fin c.O → ℝ), HasFDerivAt (c.loss p)
    (∑ o : Fin c.O, c.dl p f o • ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin c.O => ℝ) o) f) →
  ∀ {{n : ℕ}} (hr_at_least_one_term : 0 < n),
  ∀ (W : {X}.Mat c.L c.H → Fin n → Fin n → ℝ) (w : {X}.Vec c.L c.d c.O → Fin n → ℝ)
    (dW : {X}.Mat c.L c.H → Fin n → Fin n → ℝ) (dw : {X}.Vec c.L c.d c.O → Fin n → ℝ),
  let bad := {{s : ℝ | ¬ HasDerivAt
    (fun s : ℝ => ∑ p : Fin c.S, c.loss p (({X}.Weights.ofIR (W + s • dW) (w + s • dw)).f p))
    ((∑ k : {X}.Mat c.L c.H, ∑ i : Fin n, ∑ j : Fin n,
        {_NET}.mOuterW (W + s • dW) (w + s • dw) k i j / (n * Real.sqrt n) * dW k i j) +
      ∑ v : {X}.Vec c.L c.d c.O, ∑ i : Fin n, {_NET}.vOuterW (W + s • dW) (w + s • dw) v i / n * dw v i) s}}
  bad ⊆ {{s | ∃ (l : Fin c.L) (p : Fin c.S) (i : Fin n),
    (({X}.Weights.ofIR (W + s • dW) (w + s • dw)).fwd l).hid p i ∈ K}} ∧ (K.Countable → bad.Countable)
""",
)

TRANSFORMER_ADAM_SPEC = Claim(
    name="transformer_adam_spec",
    used_by=(_ENGINE + ": the per-group Adam rates of the IR are the Lean gauge of the engine's table (`Cfg.lrN`: "
             "matrix η/√n, others η; `Cfg.epsN`: matrix ε/(L n √n), block gains ε/(L n), embedding, final gain and "
             "readout ε/n), the depth factor 1/L of the block epsilons being data; `test_engine_table` pins the "
             "table and `test_lean_gauge_is_the_engine_run_but_the_query_and_key_eps` runs the gauge on the shipped "
             "`EngineOptimizer`; "
             "`Cfg.lrN` / `Cfg.epsN` themselves are compared to the table only through a Python transcription "
             "(`_lean_lrN`, `_lean_epsN`), not the Lean"),
    statement=("Exact. For every configuration, the generated network `(tfF c).net` of `transformer_adam_executed` is "
               "well-formed (`Net.WF`: every instruction reads only smaller ranks), it is regular (`Net.Reg`) under "
               + _REG + ", and its per-group rates in the IR's width-n form (matrix lr η_m/√n, eps ε_m/(n√n), vector "
               "lr η_v, eps ε_v/n, with the block epsilons carrying the depth factor 1/L) are `Cfg.lrN` and "
               "`Cfg.epsN` of the group "
               "(`tfF_mlr_gauge`, `tfF_meps_gauge`, `tfF_vlr_gauge`, `tfF_veps_gauge`). Regularity and well-formedness "
               "are what the generic limits of `adam_net_mom_limit` and `adam_net_avg_limit` ask of an instance."),
    terms=(),
    lean_identity=f"""
∀ (c : {X}.Cfg), {_NET}.WF ∧ ({X}.Reg c → {_NET}.Reg) ∧
  (∀ (n : ℕ) (k : {X}.Mat c.L c.H), {_NET}.mlr k / Real.sqrt n = c.lrN n ({X}.Group.mat k)) ∧
  (∀ (n : ℕ) (k : {X}.Mat c.L c.H), {_NET}.meps k / (n * Real.sqrt n) = c.epsN n ({X}.Group.mat k)) ∧
  (∀ (n : ℕ) (v : {X}.Vec c.L c.d c.O), {_NET}.vlr v = c.lrN n ({X}.Vec.group c v)) ∧
  ∀ (n : ℕ) (v : {X}.Vec c.L c.d c.O), {_NET}.veps v / n = c.epsN n ({X}.Vec.group c v)
""",
)


def _limit_program() -> str:
    to_const = "Programs.InProb.ToConst"
    arr = f"(x : ℕ) (Ws : Programs.Idx ({_NET}.nMat T) x → ℝ)"
    return f"""
∀ {{c : {X}.Cfg}}, {X}.Reg c → ∀ (T : ℕ),
  (∀ (t : ℕ) (hd_step_index : t ≤ T),
    (∀ (p : Fin c.S) (o : Fin c.O), {to_const} (fun {arr} => ({X}.runW c T Ws t).f p o)
      ({X}.momLim c T t ({X}.FTag.f p o))) ∧
    (∀ (l : Fin c.L) (h : Fin c.H) (p q : Fin c.S), {to_const} (fun {arr} => (({X}.runW c T Ws t).fwd l).sc h p q)
      ({X}.momLim c T t ({X}.FTag.s l h p q))) ∧
    (∀ (l : Fin c.L) (h : Fin c.H) (p q : Fin c.S), {to_const} (fun {arr} => (({X}.runW c T Ws t).fwd l).P h p q)
      (Ops.causalSoftmaxRow p (fun j : Fin c.S => {X}.momLim c T t ({X}.FTag.s l h p j)) q)) ∧
    (∀ (l : Fin (c.L + 1)) (p : Fin c.S), {to_const} (fun {arr} => Programs.Stab.ms (({X}.runW c T Ws t).x l p))
      ({X}.momLim c T t ({X}.FTag.msx l p))) ∧
    (∀ (hd_step_index : t + 1 ≤ T) (g : {X}.Group c.L c.H) (p : Fin c.S), {to_const}
      (fun {arr} => Programs.Stab.ms (({X}.runW c T Ws t).own ({X}.runW c T Ws (t + 1)) g p))
      ({X}.ownLim c T t g p))) ∧
  ∀ {{D : ℕ}} (sel : Fin D → {X}.Fld c.L c.H c.S c.O × ℕ)
      (hd_step_index : ∀ d : Fin D, (sel d).2 ≤ T),
    ∀ (F : (Fin D → ℝ) → ℝ) (K : ℝ), Limits.PseudoLipschitz F K 1 →
      {to_const} (fun (n : ℕ) (Ws : Programs.Idx ({_NET}.nMat T) n → ℝ) =>
        (∑ i : Fin n, F fun d : Fin D => ({X}.runW c T Ws (sel d).2).fld (sel d).1 i) / n)
        ({X}.fldLim c T sel F)
"""


TRANSFORMER_ADAM_LIMIT_PROGRAM = Claim(
    name="transformer_adam_limit_program",
    used_by=(_ENGINE + ": the engine's per-group init, lr, residual and scores exponents keep the executed "
             "network's training dynamics finite at a fixed depth (the upper side; ε > 0 is assumed); the instance of "
             "`adam_net_mom_limit`, `adam_net_avg_limit`, `adam_net_own_limit` and `adam_net_vown_limit`"),
    statement=("Probabilistic. " + _NETWORK + ", read from the program's arrays (`transformer_adam_executed`; the "
               "arrays iid N(0, 1), n → ∞). Under " + _REG + ", for every L, H, S, d, O, T, inputs and loss: at every "
               "step t ≤ T the outputs, scores and ms of the stream converge in probability to the IR's limit moments "
               "(`momLim`: `momR` of `mStar`) and the attention weights to the causal softmax of the limit scores; "
               "every degree-1 pseudo-Lipschitz average (1/n) Σ_i F(fields_i) of the fields (`Fld`, forward and the "
               "generated adjoints `Fld.adj`) at steps ≤ T converges to its expectation over the limit rows "
               "(`fldLim`); "
               "and for t + 1 ≤ T the ms of every group's own update at step t + 1 converges to `ownLim`. No pivot or "
               "rank hypothesis (the frozen ideal program of `adam_net_mom_limit`). Not covered: test functions of "
               "degree > 1, positivity of the limits. " + _UPPER + ". " + _DEPTH + "."),
    terms=(),
    lean_identity=_limit_program(),
)

TRANSFORMER_ADAM_LIMIT = Claim(
    name="transformer_adam_limit",
    used_by=(_ENGINE + ": the engine's init, lr, residual and scores exponents keep the executed network trained by "
             "the shipped Adam finite and width-independent from the network's own initialization (the upper side, "
             "ε > 0 assumed; Θ(1) needs the lower side); `transformer_adam_limit_program` transported to the "
             "network's iid init"),
    statement=("Probabilistic (`Programs.Transformer.LimitStatement`, G1). Under " + _REG + ", for every L, H, S, d, O, "
               "inputs and loss, for the network of `transformer_adam_executed` from its own initialization "
               "(embedding, matrices and readout iid N(0, 1), gains 1, zero Adam moments): at every step t the "
               "outputs, every layer's and head's scores and attention weights, ms of the stream and ms of every "
               "group's own update at step t + 1 converge in probability (n → ∞) to constants, and so does every "
               "degree-1 pseudo-Lipschitz field average at any steps. The Lean identity is existential (the limits "
               "are some constants); that they are the IR's frozen-ideal TP limit is "
               "`transformer_adam_limit_program`, whose program-array limits transport to the network's law because "
               "the array law pushes forward to it and the observables are measurable. The limits are not shown "
               "nonzero. " + _UPPER + ". " + _DEPTH + "."),
    terms=(),
    lean_identity=f"{X}.LimitStatement",
)

_QK_ARR = f"(x : ℕ) (Ws : Programs.Idx ({_NET}.nMat T) x → ℝ)"
_QK_MOM = f"{_NET}.momW ({_NET}.exRun T Ws 1).W ({_NET}.exRun T Ws 1).w"

TRANSFORMER_ADAM_QK_STEP1 = Claim(
    name="transformer_adam_qk_step1",
    used_by=("the engine's ε rule for W_q / W_k of `deep_transformer(qk_norm=False, scale_heads=False)` under ADAM "
             "tracks the training-scale gradient (`gradient_scale = TRAINING`: the attention backward ⟨∂L/∂A, V⟩ adds "
             "coherently, `ATTEND_BACKWARD_PROBS`); at step 1 that gradient is at the init (incoherent) scale and → 0,"
             " so in the width limit at fixed ε₀ Adam damps the update. Heuristic estimate (not proved): the "
             "normalised update is ~ C/(ε₀√n) with C = O(1) (the L in ε cancels the residual factor c₀/L), so the "
             "limit binds only for n ≳ (C/ε₀)², astronomical at the default ε₀ = 1e-12; at practical widths the step-1"
             " update is plausibly sign-like. A finding (docs/findings_log.md 2026-10-31). Instance of "
             "`adam_net_parity`"),
    statement=("Probabilistic. For the network of `transformer_adam_limit_program` from the program's arrays, under "
               + _REG + ", every T ≥ 1, every lr, layer l and head h: Σ_p ms of the step-1 own updates "
               "(W_1 − W_0) a_1p/√n of W_Q^{lh} and W_K^{lh} → 0, the step-1 score moments ⟨q_1p, k_1r⟩_n → 0 and "
               "the step-1 attention weights → the causal-uniform 1/(p + 1) on keys q ≤ p. Mechanism: under "
               "R → −R the step-0 forward rows are even and every backward row odd, so ⟨∂L/∂A, V⟩ → 0 and the "
               "softmax backward vanishes; Adam with ε > 0 maps a vanishing gradient to a vanishing update in the "
               "limit (heuristically it binds only for n ≳ (C/ε₀)², C = O(1)); then under W_Q^{lh} → −W_Q^{lh} "
               "the step-1 query is odd and the key even (`adam_net_parity`). Stated for the program's arrays; the "
               "network's own iid initialization is `transformer_adam_qk_step1_law`. Not covered: step ≥ 2 (open)."),
    terms=(),
    lean_identity=f"""
∀ {{c : {X}.Cfg}}, {X}.Reg c → ∀ {{T : ℕ}} (hd_step_index : 1 ≤ T) (l : Fin c.L) (h : Fin c.H),
  Programs.InProb.ToConst (fun {_QK_ARR} => ∑ p : Fin c.S, Programs.Stab.ms
    ({X}.own1 c T ({X}.Mat.q l h) ({_RE}.row ({_FW} ({X}.FTag.a l p))) Ws)) 0 ∧
  Programs.InProb.ToConst (fun {_QK_ARR} => ∑ p : Fin c.S, Programs.Stab.ms
    ({X}.own1 c T ({X}.Mat.k l h) ({_RE}.row ({_FW} ({X}.FTag.a l p))) Ws)) 0 ∧
  ∀ (p q : Fin c.S),
    Programs.InProb.ToConst (fun {_QK_ARR} => {_QK_MOM} ({_FW} ({X}.FTag.s l h p q))) 0 ∧
    Programs.InProb.ToConst (fun {_QK_ARR} => Ops.causalSoftmaxRow p
      (fun r : Fin c.S => {_QK_MOM} ({_FW} ({X}.FTag.s l h p r))) q) (if q ≤ p then 1 / ((p : ℝ) + 1) else 0)
""",
)

TRANSFORMER_ADAM_WITNESS_REG = Claim(
    name="transformer_adam_witness_reg",
    used_by=(_ENGINE + ": non-vacuity of `transformer_adam_limit` and `transformer_adam_limit_program`: the "
             "configurations of the feature-learning witness meet their hypotheses"),
    statement=("Exact. Every configuration of the witness (`Witness`: orthonormal inputs, act gelu or tanh with act' "
               "its executed VJP, a loss whose derivative is Lipschitz and nonzero at f = 0 (squared or logistic with"
               " a nonzero label, softmax cross-entropy with y_po ≠ 1/O somewhere: `Loss.squared`, `Loss.logistic`, "
               "`Loss.ce`), c₀ ≠ 0, ε_norm > 0, "
               "0 ≤ β₁ < 1, 0 < β₂ < 1, every epsilon and every base lr positive; L and H arbitrary) satisfies "
               + _REG + ". It does not say that the witness's limits are nonzero."),
    terms=(),
    lean_identity=f"∀ {{c : {X}.Cfg}}, {X}.Witness c → {X}.Reg c",
)

_NET0 = f"({X}.tfZ c).net"


def _gram(group: str) -> str:
    return f"{X}.GramPos (c := c) T ({_NET0}.{group})"


TRANSFORMER_ADAM_WITNESS_GRAM_POS = Claim(
    name="transformer_adam_witness_gram_pos",
    used_by=(_ENGINE + ": init positivity for the maximal-update lower bound `transformer_adam_feature_learning` "
             "(a nonzero step-1 own update, recipe step 3)"),
    statement=("Exact positivity, at the witness (`Witness`), zero lr and any T. In the frozen limit of the zero-lr "
               "network, the step-0 gradient Gram Σ_ij E[L_i L_j] E[R_i R_j] over the gradient pairs i, j (`GramPos`; "
               "L, R the left and right gradient factors' step-0 limit rows) is positive for W_O and W_down in every "
               "layer and head, for some embedding column, for the final gain and for some readout row: the criterion "
               "of `adam_net_step_alignment`. Route: the left factors correlate with a readout row's init "
               "(`Net.reR0_indep`, `Net.integral_vslot_mul_reR0`), and the right factors move with the coordinate of "
               "their last use (causal softmax with a positive diagonal, nonzero W_V / W_up pivots, orthonormal "
               "tokens, act nonconstant). W_V, W_up and the block gains: `witness_initPos_bwd` (step-0 transposed "
               "uses), "
               "used by `transformer_adam_feature_learning`. Says nothing at η > 0."),
    terms=(),
    lean_identity=f"""
∀ {{c : {X}.Cfg}}, {X}.Witness c → ∀ (T : ℕ),
  (∀ (l : Fin c.L) (h : Fin c.H), {_gram(f"mgrad ({X}.Mat.o l h)")}) ∧
  (∀ l : Fin c.L, {_gram(f"mgrad ({X}.Mat.down l)")}) ∧
  (∃ a : Fin c.d, {_gram(f"vgrad ({X}.Vec.emb a)")}) ∧
  {_gram(f"vgrad {X}.Vec.gF")} ∧
  ∃ o : Fin c.O, {_gram(f"vgrad ({X}.Vec.rd o)")}
""",
)

TRANSFORMER_ADAM_FEATURE_LEARNING = Claim(
    name="transformer_adam_feature_learning",
    used_by=("the engine's maximal-update desideratum (recipe step 3: each update moves its layer's output by Θ(1)) at "
             "its derived exponents for `deep_transformer(qk_norm=False, scale_heads=False)` under ADAM: the lower "
             "side of Θ(1) at the witness, only below a non-constructive base lr η₀ that depends on T and the whole "
             "config, for W_O, W_V, W_down, W_up, E, γ_A (when H ≥ 1), γ_M, γ_F and R; not W_Q / W_K "
             "(`transformer_adam_qk_step1_law`), not the depth exponents"),
    statement=("Probabilistic (`FeatureLearningStatement`, G2). At the witness (`Witness`: orthonormal inputs, act "
               "gelu or tanh, a loss whose derivative is Lipschitz and nonzero at f = 0 (squared or logistic with a "
               "nonzero label, softmax cross-entropy with y_po ≠ 1/O somewhere: `Loss.squared`, `Loss.logistic`, "
               "`Loss.ce`), c₀ ≠ 0, ε_norm > 0, 0 ≤ β₁ < 1, "
               "0 < β₂ < 1, every epsilon and base lr positive; L, H arbitrary), for every T there is η₀ > 0 such "
               "that for every base lr scale η ∈ (0, η₀) (`Cfg.scaleLr`), step t < T, layer and head: Σ_p ms of the "
               "own update at step t + 1 of W_O, W_V, W_down, W_up, the embedding, the attention gains (when H ≥ 1), "
               "the MLP gains, the final gain and the readout converges in probability (n → ∞, the network's own iid "
               "initialization) to a positive constant. These are own updates, not stream movement (the trained "
               "embedding alone moves the stream by Θ(1)). Verifies the lower side (lr exponents not too small, ε "
               "exponents not too large) for W_O, W_V, W_down, W_up, E, γ_A (when H ≥ 1), γ_M, γ_F and R, at the "
               "witness, below η₀, which is non-constructive and depends "
               "on T and the whole config. Route: "
               "`transformer_adam_witness_gram_pos` and, for W_V, W_up and the block gains, step-0 transposed uses "
               "(a transposed use whose input has positive second moment moves linearly with the coordinate of a "
               "transposed use of its matrix, zero pivots allowed: `Net.exists_pg_ne_bwd`, `Net.uStar_update_bwd`), "
               "Adam's first step and `adam_net_small_lr_positivity`; the own-update ms of the scaled net over η² "
               "tends to the positive step-1 direction integral as η → 0 (`Net.ownStar_div_tendsto`), which gives "
               "positivity below η₀ and no size at a given η; steps ≥ 2 follow from step 1 by this continuity (at "
               "η → 0 every step's Adam direction is the step-1 direction, `adam_net_const_history`). Upper side: "
               "`transformer_adam_limit`. Not covered: "
               "η ≥ η₀ (positivity can fail at isolated η), W_Q and W_K (`transformer_adam_qk_step1_law`), the "
               "attention gains when H = 0 (their gradient is 0). " + _DEPTH + "."),
    terms=(),
    lean_identity=f"{X}.FeatureLearningStatement",
)

TRANSFORMER_ADAM_QK_STEP1_LAW = Claim(
    name="transformer_adam_qk_step1_law",
    used_by=("the engine's ε rule for W_q / W_k of `deep_transformer(qk_norm=False, scale_heads=False)` under ADAM "
             "tracks the training-scale gradient (`gradient_scale = TRAINING`: the attention backward ⟨∂L/∂A, V⟩ adds "
             "coherently, `ATTEND_BACKWARD_PROBS`); at step 1 that gradient is at the init (incoherent) scale and → 0,"
             " so in the width limit at fixed ε₀ Adam damps the update. Heuristic estimate (not proved): the "
             "normalised update is ~ C/(ε₀√n) with C = O(1) (the L in ε cancels the residual factor c₀/L), so the "
             "limit binds only for n ≳ (C/ε₀)², astronomical at the default ε₀ = 1e-12; at practical widths the step-1"
             " update is plausibly sign-like. A finding (docs/findings_log.md 2026-10-31)"),
    statement=("Probabilistic (`QKStep1Statement`, G3). `transformer_adam_qk_step1` for the network's own iid "
               "initialization (embedding, matrices and readout iid N(0, 1), gains 1, zero Adam moments): under "
               + _REG + ", every L, H, S, d, O, inputs and loss, every lr, layer l and head h, Σ_p ms of the step-1 "
               "own updates of W_Q^{lh} and W_K^{lh} → 0, the step-1 scores → 0 and the step-1 attention weights → "
               "the causal-uniform 1/(p + 1) on keys q ≤ p, in probability (n → ∞) at fixed ε₀: a width limit that "
               "heuristically binds only for n ≳ (C/ε₀)², C = O(1). Not covered: step ≥ 2 (open), practical "
               "widths at small ε₀."),
    terms=(),
    lean_identity=f"{X}.QKStep1Statement",
)

CLAIMS: tuple[Claim, ...] = (
    TRANSFORMER_ADAM_EXECUTED,
    TRANSFORMER_OWN_EXECUTED,
    TRANSFORMER_ADAM_GRADIENT,
    TRANSFORMER_ADAM_SPEC,
    TRANSFORMER_ADAM_LIMIT_PROGRAM,
    TRANSFORMER_ADAM_LIMIT,
    TRANSFORMER_ADAM_QK_STEP1,
    TRANSFORMER_ADAM_WITNESS_REG,
    TRANSFORMER_ADAM_WITNESS_GRAM_POS,
    TRANSFORMER_ADAM_FEATURE_LEARNING,
    TRANSFORMER_ADAM_QK_STEP1_LAW,
)

__all__ = claim_exports(globals())
