"""Deep-MLP training limits with a batch of B > 1 inputs per step (SGD) on n x n hidden matrices.

Lean: statements generated into `formal/TensorEngine/Generated/BatchLimit.lean`; proofs in
`formal/TensorEngine/Proofs/BatchLimit.lean` (lemmas under `formal/TensorEngine/Proofs/BatchLimit/`).
Formalization round 4.

The network is the MLP of `netsor_mlp_t_steps`, x -> <v, act(W act(U x)/sqrt(n))>_n (readout multiplier 1/n), now
trained by T SGD steps on the MEAN gradient of a batch of B inputs (any Gram matrix, repeated inputs allowed), with the
muP learning rate eta*n on every weight (the gauge of round 3; tests/test_claims_batch_limit.py checks that it is the
engine's muP SGD rule set for tests/models.py's mlp in another gauge).
"""
from __future__ import annotations

from .core import Claim

AREA = "BatchLimit"
LEAN_IMPORTS: tuple[str, ...] = ("TensorEngine.Proofs.BatchLimit.Dedup", "TensorEngine.Proofs.BatchLimit.ReluDefs",
                                 "TensorEngine.Proofs.BatchLimit.ReluFresh", "TensorEngine.Proofs.BatchLimit.ReluWitness",
                                 "TensorEngine.Proofs.BatchLimit.Trained")
EXTRA_THEOREMS: tuple[str, ...] = ()

_NET = ("Network and program (`BatchLimit.Cfg c`: input dimension d, B ≥ 1 batch inputs x_b = (X b j)_(j<d) and E ≥ 0 "
        "further EVALUATION inputs x_B, ..., x_(B+E−1) that carry no gradient (P = B + E inputs in all), T steps, "
        "activation act with derivative act' = `dact`, per-example loss derivatives ℓ'_b = `dl b` (b < B: e.g. labels), "
        "η): x ↦ f = ⟨v, act(W act(U x)/√n)⟩_n (`BatchLimit.netOut`: h1 = `Ops.linear 1 U x`, h2 = `Ops.linear (1/√n) "
        "W act(h1)`, f = `Ops.linear (1/n) [v] act(h2)`; U : n × d, W : n × n, v : n) trained by T SGD steps on the "
        "mean loss (1/B) Σ_(b<B) ℓ_b(f(x_b)) with learning rate η n on every weight (`Cfg.stepU/W/V`: weight − η n × "
        "(1/B) Σ_(b<B) of the per-example gradients `netGradU/W/V`, which are the coordinate derivatives of ℓ_b ∘ f, "
        "`batch_mlp_gradient`). The program (`Cfg.tPhi`, `Cfg.tPsi`, a NETSOR⊤+ program with K = `c.K` = d + 1 + "
        "(2TP + 3)(T + 1)P instructions): the P examples of one step are P consecutive 'sub-steps' s = tP + b whose "
        "weights are those after t steps (the updates of the sub-steps r < cut s = P ⌊s/P⌋), with example weights "
        "wt b = 1/B (b < B) and 0 (b ≥ B); instructions 0..d−1 are the columns of U (A_c 1/√n), d is v (C 1/√n), then "
        "per sub-step s: moments ⟨act h1_r, act h1_s⟩ (r < cut s), W forward on act(h1_s), the output f_s = ⟨v_s, "
        "act(h2_s)⟩, moments ⟨δh2_r, δh2_s⟩, W transposed on δh2_s (batch sub-steps only: s < TP and s mod P < B; an evaluation sub-step has no "
        "transposed use, its instruction is a placeholder with input 1), with W_0 the single matrix of all uses of "
        "W (`Cfg.h1F`, `h2F`, `vF`, `d2F` are the recursively defined first and second layers, readout weights and "
        "backprop signal in terms of the G-vars and the moments).")

_INIT = ("The network is initialized from the program's Gaussian arrays (`Cfg.tState`); from iid N(0, 1) weights "
         "(`GenX.netLawD`), the conclusions of `batch_mlp_t_steps_executed_free` and `batch_mlp_trained_averages` are "
         "`batch_mlp_t_steps_network_law`.")

_HYPS = ("Hypotheses: act, act' (`dact`) Lipschitz, act' bounded, and every ℓ'_b (`dl b`, every b: only b < B are used "
         "by training, the others are never read, so this is no restriction) Lipschitz. NOT assumed: any pivot, rank or "
         "nondegeneracy condition (act injective, act' never 0, ℓ' never 0, η ≠ 0, a nonsingular Gram matrix of the "
         "inputs, distinct inputs, B ≤ d). Discharged in Lean for act = tanh with per-example logistic losses of any "
         "real labels (`batch_mlp_tanh_logistic`; |1 − tanh²| ≤ 1); gelu, silu and the squared loss satisfy them "
         "mathematically (not formalized here); relu is excluded (act' must be Lipschitz; see `batch_relu_mlp_t_steps`). "
         "A fixed number of steps T and a fixed batch size B and input dimension d, the limit is in the width n only, "
         "Gaussian initial weights, no rate.")

BATCH_MLP_GRADIENT = Claim(
    name="batch_mlp_gradient",
    used_by=("makes `batch_mlp_t_steps_executed` a statement about batch SGD of the network computed with "
             "`Ops.linear` / `Ops.linearT`: the executed step is the SGD step of the mean loss"),
    statement=("Exact, every width n, every weight value. The executed network of `batch_mlp_t_steps_executed` on "
               "inputs of any dimension d. For act with derivative act' (`dact`) and per-example losses ℓ_b with "
               "derivatives ℓ'_b (`dl b`): the coordinate derivatives of the MEAN loss t ↦ (1/B) Σ_(b<B) ℓ_b(f(x_b)) "
               "along v_i, W_ij, U_ij (the weight perturbed by t in that coordinate, at t = 0) exist and are "
               "(1/B) Σ_(b<B) of `netGradV/W/U` = ℓ'(f) act(h2_i)/n, δh2_i act(h1_j)/(n√n), δx1_i act'(h1_i) x_j/n "
               "(δh2 = ℓ'(f) v act'(h2), δx1 = `Ops.linearT (1/√n) W δh2`); so `Cfg.stepV/W/U` (weight − η n × the "
               "mean of the per-example gradients) is the SGD step with learning rate η n on the mean loss. This needs act "
               "differentiable everywhere with derivative act' (tanh, gelu, ...). For relu it does NOT apply: the "
               "executed relu step uses torch's subgradient convention relu'(0) = 0 (`NonSmooth.heav`), which is not a "
               "derivative at 0 and is not covered by this claim; the relu identification of the step with SGD of the mean "
               "loss therefore rests on that convention (the executed identity `batch_mlp_t_steps_executed` holds for any "
               "act, act' as stated). Proof: the "
               "per-example derivatives by the chain rule through the executed ops (`netGradV_hasDerivAt` etc., "
               "round 3's argument for inputs of dimension d), then linearity of the derivative of a finite mean."),
    terms=(),
    lean_identity="""
∀ (c : BatchLimit.Cfg) (ℓ : ℕ → ℝ → ℝ), (∀ x, HasDerivAt c.act (c.dact x) x) → (∀ b f, HasDerivAt (ℓ b) (c.dl b f) f) →
  ∀ (n : ℕ) (W : Fin n → Fin n → ℝ) (U : Fin n → Fin c.d → ℝ) (v : Fin n → ℝ),
    (∀ i : Fin n, ∃ g, HasDerivAt (fun t => 1 / (c.B : ℝ) * ∑ b : Fin c.B,
        ℓ b (BatchLimit.netOut c.act W U (fun k => v k + if k = i then t else 0) (c.inp b))) g 0 ∧
      c.stepV W U v i = v i - c.η * n * g) ∧
    (∀ i j : Fin n, ∃ g, HasDerivAt (fun t => 1 / (c.B : ℝ) * ∑ b : Fin c.B,
        ℓ b (BatchLimit.netOut c.act (fun k l => W k l + if k = i ∧ l = j then t else 0) U v (c.inp b))) g 0 ∧
      c.stepW W U v i j = W i j - c.η * n * g) ∧
    (∀ (i : Fin n) (j : Fin c.d), ∃ g, HasDerivAt (fun t => 1 / (c.B : ℝ) * ∑ b : Fin c.B,
        ℓ b (BatchLimit.netOut c.act W (fun k l => U k l + if k = i ∧ l = j then t else 0) v (c.inp b))) g 0 ∧
      c.stepU W U v i j = U i j - c.η * n * g)
""",
)

BATCH_MLP_T_STEPS_EXECUTED = Claim(
    name="batch_mlp_t_steps_executed",
    used_by=("makes `batch_mlp_t_steps_free` a statement about T executed batch SGD steps of the network computed with "
             "`Ops.linear` / `Ops.linearT`; the check of tests/test_claims_batch_limit.py that the program is torch's "
             "batch-mean SGD"),
    statement=("Exact, every width n, every weight value, by induction on the steps. " + _NET + " Starting from the "
               "program's arrays as weights (U = [g_0, ..., g_(d−1)], W = W_0 = the matrix of the uses of W, v = g_d; "
               "`Cfg.tState` iterates the executed batch step `stepU/W/V`), after t ≤ T steps and for every input "
               "b < B + E (a batch input or an evaluation input): the output on x_b is the program moment f_(tP+b) "
               "(`momF … (outIdx (tP + b))`), the first layer on x_b is h1_(tP+b) (`h1F`), the second layer is "
               "h2_(tP+b) (`h2F`), the readout weights are v_(tP+b) (`vF`; the same for every b), all evaluated on "
               "the program's G-vars (`tRw`) and moments (`tMo`); the invariant (first conjunct, `Cfg.tInv`) also states W_t x/√n = W_0 x/√n − η "
               "Σ_(r<tP) wt_r ⟨act(h1_r), x⟩_n δh2_r and its transpose. The evaluation inputs are "
               "evaluated at every step with the weights of that step (their gradients never enter). " + _INIT),
    terms=(),
    lean_identity="""
∀ (c : BatchLimit.Cfg) (n : ℕ) (Ws : Programs.Idx (c.K + 1) n → ℝ) (t : ℕ), t ≤ c.T → c.tInv Ws t ∧ ∀ b : ℕ, b < c.P →
  BatchLimit.netOut c.act (c.tState Ws t).2.1 (c.tState Ws t).1 (c.tState Ws t).2.2 (c.inp b)
      = Programs.GenX.momF c.tPsi (c.tG Ws) (c.outIdx (t * c.P + b)) ∧
  (∀ i, BatchLimit.netH1 (c.tState Ws t).1 (c.inp b) i = c.h1F (c.tRw Ws i) (c.tMo Ws) (t * c.P + b)) ∧
  (∀ i, BatchLimit.netH2 c.act (c.tState Ws t).2.1 (c.tState Ws t).1 (c.inp b) i
      = c.h2F (c.tRw Ws i) (c.tMo Ws) (t * c.P + b)) ∧
  (∀ i, (c.tState Ws t).2.2 i = c.vF (c.tRw Ws i) (c.tMo Ws) (t * c.P + b))
""",
)

BATCH_MLP_T_STEPS_FREE = Claim(
    name="batch_mlp_t_steps_free",
    used_by=("T batch SGD steps of an MLP at the infinite-width limit with no pivot hypothesis (round 3's "
             "`netsor_mlp_t_steps_free` for B = 1); the executed outputs, `batch_mlp_t_steps_executed_free`"),
    statement=("The program of `batch_mlp_t_steps_executed`. " + _HYPS + " Then every degree-1 pseudo-Lipschitz "
               "average (1/n) Σ_i f(g^0_i, ..., g^(K−1)_i) of the program's G-vars (the columns of U, v, and the "
               "forward and transposed uses of W at every sub-step, from which the trained first layers, second layers "
               "and readout weights are explicit functions, `Cfg.h1F` etc.) and every moment m_b (b ≤ K: the outputs "
               "f_s on every batch and evaluation input and step, the update inner products ⟨act h1_r, act h1_s⟩, "
               "⟨δh2_r, δh2_s⟩) converge in probability to the limit row map's value (`Cfg.avgLim`, `Cfg.momLim`: the "
               "Gaussian expectation over the limit row map `Programs.GenX.zG K θ*`, the moments read from the limit "
               "parameters). Proof: the recursively defined inputs h1_s, h2_s, v_s, δh2_s and the moments are "
               "mean-square stable at every moment vector (`BatchLimit.Cfg.msStab_tPhi`, `avgStab_tPsi`, by "
               "induction over the sub-steps: sums of Lipschitz compositions, continuous coefficients times a "
               "bounded stable factor), so `netsor_moment_master_stable` applies. Restricted to test functions of degree 1 (|f(u) − f(u')| ≤ "
               "L (1 + ‖u‖ + ‖u'‖) ‖u − u'‖). Gaussian weights, square n × n matrices; no rate."),
    terms=(),
    lean_identity="""
∀ (c : BatchLimit.Cfg), Programs.GenX.Lip c.act → Programs.GenX.Lip c.dact → (∃ B, ∀ x, |c.dact x| ≤ B) →
  (∀ b, Programs.GenX.Lip (c.dl b)) →
  (∀ (f : (Fin c.K → ℝ) → ℝ) (L : ℝ), Limits.PseudoLipschitz f L 1 → ∀ ε : ℝ, 0 < ε →
    Filter.Tendsto (fun n => Programs.matsLaw (c.K + 1) n {Ws | ε ≤ |c.avgEmp Ws f - c.avgLim f|})
      Filter.atTop (nhds 0)) ∧
  (∀ b ≤ c.K, ∀ ε : ℝ, 0 < ε →
    Filter.Tendsto (fun n => Programs.matsLaw (c.K + 1) n
      {Ws | ε ≤ |Programs.GenX.momF c.tPsi (c.tG Ws) b - c.momLim b|}) Filter.atTop (nhds 0))
""",
)

BATCH_MLP_T_STEPS_EXECUTED_FREE = Claim(
    name="batch_mlp_t_steps_executed_free",
    used_by=("the EXECUTED network's outputs along T batch SGD steps converge at infinite width, on every batch input "
             "and on further fixed evaluation inputs (corollary of `batch_mlp_t_steps_executed` and "
             "`batch_mlp_t_steps_free`); validated numerically in tests/test_claims_batch_limit.py"),
    statement=("The executed network of `batch_mlp_t_steps_executed` (T batch SGD steps, `Cfg.tState`). " + _HYPS +
               " Then for every t ≤ T and every input b < B + E (a batch input or one of the E evaluation inputs: "
               "fixed vectors in ℝ^d, linearly dependent or repeated inputs allowed) the executed output on x_b after "
               "t steps converges in probability to the limit moment f*_(tP+b) (`Cfg.momLim (outIdx (tP + b))`). "
               "Proof: the output is exactly the program's moment at every width (`batch_mlp_t_steps_executed`, "
               "`Cfg.tState_out`), and every moment of the program converges (`batch_mlp_t_steps_free`, "
               "`Cfg.exec_out_limit_free`). The output is a moment, so the degree-1 restriction on test functions of "
               "the G-vars does not apply to this conclusion. " + _INIT),
    terms=(),
    lean_identity="""
∀ (c : BatchLimit.Cfg), Programs.GenX.Lip c.act → Programs.GenX.Lip c.dact → (∃ B, ∀ x, |c.dact x| ≤ B) →
  (∀ b, Programs.GenX.Lip (c.dl b)) → ∀ t ≤ c.T, ∀ b : ℕ, b < c.P → ∀ ε : ℝ, 0 < ε →
    Filter.Tendsto (fun n => Programs.matsLaw (c.K + 1) n {Ws | ε ≤ |BatchLimit.netOut c.act
        (c.tState Ws t).2.1 (c.tState Ws t).1 (c.tState Ws t).2.2 (c.inp b)
      - c.momLim (c.outIdx (t * c.P + b))|}) Filter.atTop (nhds 0)
""",
)

BATCH_MLP_TRAINED_AVERAGES = Claim(
    name="batch_mlp_trained_averages",
    used_by=("the empirical distribution of the trained first layer, second layer and readout weights of the executed "
             "network (any batch or evaluation input, any step) converges at infinite width, with no pivot hypothesis; "
             "validated numerically in tests/test_claims_batch_limit.py"),
    statement=("The executed network of `batch_mlp_t_steps_executed`. " + _HYPS + " Then for every t ≤ T, every input "
               "b < B + E and every Lipschitz φ : ℝ → ℝ, the average over the n coordinates i of (1) φ(h1_i) with h1 = "
               "the first layer `BatchLimit.netH1` of the executed network after t steps on x_b, (2) φ(h2_i), h2 = its "
               "second layer `netH2`, (3) φ(v_i), v = its readout weights after t steps, converges in probability to the "
               "Gaussian expectation E φ(h1F(Z; m*)), E φ(h2F(Z; m*)), E φ(vF(Z; m*)) at the sub-step tP + b: the first "
               "layer, second layer and readout weights as the explicit functions `Cfg.h1F`, `h2F`, `vF` of the row "
               "and the moments, evaluated at the limit row Z = `Cfg.zRow ξ` (the stage-K limit row map "
               "`Programs.GenX.zG K θ*`, ξ ~ N(0, I_K)) and the limit moments m* = `Cfg.mStar` (= `Cfg.momLim`). "
               "Proof: the executed quantities are exactly h1F, h2F, vF of the program's rows and moments "
               "(`batch_mlp_t_steps_executed`); these are mean-square stable (`msStab_h1F` etc.), so "
               "φ ∘ (h1F, h2F, vF) has stable averages, and `GenX.master_frozen_avg` (the proof of "
               "`netsor_moment_master_stable`, ending with `AvgStab` of this nonlinearity applied to the frozen "
               "program's rows, whose master theorem holds for every pseudo-Lipschitz test function) gives the limit. "
               "Why not a degree-1 pseudo-Lipschitz test of the G-vars: h1F etc. also read the (random) moments, and "
               "φ ∘ h2F is only degree 2 in the row when φ is of degree 1. The three quantities are treated one at a "
               "time (their joint empirical law would need a vector Lipschitz φ: not covered). " + _INIT),
    terms=(),
    lean_identity="""
∀ (c : BatchLimit.Cfg), Programs.GenX.Lip c.act → Programs.GenX.Lip c.dact → (∃ B, ∀ x, |c.dact x| ≤ B) →
  (∀ b, Programs.GenX.Lip (c.dl b)) → ∀ t ≤ c.T, ∀ b : ℕ, b < c.P → ∀ φ : ℝ → ℝ, Programs.GenX.Lip φ →
    (∀ ε : ℝ, 0 < ε → Filter.Tendsto (fun n => Programs.matsLaw (c.K + 1) n {Ws | ε ≤ |(∑ i, φ (BatchLimit.netH1
        (c.tState Ws t).1 (c.inp b) i)) / n
      - ∫ ξ, φ (c.h1F (Programs.eg (c.zRow ξ)) c.mStar (t * c.P + b)) ∂(Programs.stdPi c.K)|}) Filter.atTop (nhds 0)) ∧
    (∀ ε : ℝ, 0 < ε → Filter.Tendsto (fun n => Programs.matsLaw (c.K + 1) n {Ws | ε ≤ |(∑ i, φ (BatchLimit.netH2 c.act
        (c.tState Ws t).2.1 (c.tState Ws t).1 (c.inp b) i)) / n
      - ∫ ξ, φ (c.h2F (Programs.eg (c.zRow ξ)) c.mStar (t * c.P + b)) ∂(Programs.stdPi c.K)|}) Filter.atTop (nhds 0)) ∧
    (∀ ε : ℝ, 0 < ε → Filter.Tendsto (fun n => Programs.matsLaw (c.K + 1) n {Ws | ε ≤ |(∑ i, φ ((c.tState Ws t).2.2 i)) / n
      - ∫ ξ, φ (c.vF (Programs.eg (c.zRow ξ)) c.mStar (t * c.P + b)) ∂(Programs.stdPi c.K)|}) Filter.atTop (nhds 0))
""",
)

_NS = "Programs.GenX.NonSmooth"

_LIMIT_CONCL = f"""
    (∀ (f : (Fin c.K → ℝ) → ℝ) (L : ℝ), Limits.PseudoLipschitz f L 1 → ∀ ε : ℝ, 0 < ε →
      Filter.Tendsto (fun n => Programs.matsLaw (c.K + 1) n {{Ws | ε ≤ |c.avgEmp Ws f - c.avgLim f|}})
        Filter.atTop (nhds 0)) ∧
    (∀ b ≤ c.K, ∀ ε : ℝ, 0 < ε → Filter.Tendsto (fun n => Programs.matsLaw (c.K + 1) n
      {{Ws | ε ≤ |Programs.GenX.momF c.tPsi (c.tG Ws) b - c.momLim b|}}) Filter.atTop (nhds 0)) ∧
    (∀ t ≤ c.T, ∀ b : ℕ, b < c.P → ∀ ε : ℝ, 0 < ε → Filter.Tendsto (fun n => Programs.matsLaw (c.K + 1) n
      {{Ws | ε ≤ |BatchLimit.netOut c.act (c.tState Ws t).2.1 (c.tState Ws t).1 (c.tState Ws t).2.2 (c.inp b)
        - c.momLim (c.outIdx (t * c.P + b))|}}) Filter.atTop (nhds 0))
""".strip("\n")

_AVG_CONCL = f"""
  ∀ t ≤ c.T, ∀ b : ℕ, b < c.P → ∀ φ : ℝ → ℝ, Programs.GenX.Lip φ →
    (∀ ε : ℝ, 0 < ε → Filter.Tendsto (fun n => Programs.matsLaw (c.K + 1) n {{Ws | ε ≤ |(∑ i, φ (BatchLimit.netH1
        (c.tState Ws t).1 (c.inp b) i)) / n
      - ∫ ξ, φ (c.h1F (Programs.eg (c.zRow ξ)) c.mStar (t * c.P + b)) ∂(Programs.stdPi c.K)|}}) Filter.atTop (nhds 0)) ∧
    (∀ ε : ℝ, 0 < ε → Filter.Tendsto (fun n => Programs.matsLaw (c.K + 1) n {{Ws | ε ≤ |(∑ i, φ (BatchLimit.netH2 c.act
        (c.tState Ws t).2.1 (c.tState Ws t).1 (c.inp b) i)) / n
      - ∫ ξ, φ (c.h2F (Programs.eg (c.zRow ξ)) c.mStar (t * c.P + b)) ∂(Programs.stdPi c.K)|}}) Filter.atTop (nhds 0)) ∧
    (∀ ε : ℝ, 0 < ε → Filter.Tendsto (fun n => Programs.matsLaw (c.K + 1) n {{Ws | ε ≤ |(∑ i, φ ((c.tState Ws t).2.2 i)) / n
      - ∫ ξ, φ (c.vF (Programs.eg (c.zRow ξ)) c.mStar (t * c.P + b)) ∂(Programs.stdPi c.K)|}}) Filter.atTop (nhds 0))
""".strip("\n")

BATCH_RELU_MLP_T_STEPS = Claim(
    name="batch_relu_mlp_t_steps",
    used_by=("T batch SGD steps of a RELU MLP at the infinite-width limit (round 3's `netsor_relu_mlp_t_steps` for "
             "B = 1), under the no-atom hypothesis of the piecewise master theorem, repeated or dependent inputs "
             "included; tests/test_claims_batch_limit.py checks it numerically, for generic inputs and for a repeated "
             "input whose pivot vanishes"),
    statement=("CONDITIONAL theorem (no atom at the kinks). The program of `batch_mlp_t_steps_executed` with act = relu "
               "(`Ops.relu`) and act' = 1[· > 0] (`NonSmooth.heav`, torch's relu'(0) = 0), written as piecewise "
               "expressions (`Cfg.tPhiE`, `Cfg.tPsiE`; `NonSmooth.pwFun` of them IS `c.tPhi`, `c.tPsi`: first two "
               "conjuncts). Hypotheses: every ℓ'_b Lipschitz, and (KO) `NonSmooth.KinksOK`, ASSUMED, not proved: no "
               "atom at 0 of any kink argument h1_s, h2_r in the limit. Then, with no `NonDegenerateG` hypothesis (inputs "
               "whose pivots vanish, e.g. repeated inputs, included), every degree-1 pseudo-Lipschitz average of the "
               "G-vars, every moment and the executed output on every batch and evaluation input after t ≤ T steps "
               "converge in probability (`Cfg.relu_limit`, via `netsor_piecewise_master_frozen` and "
               "`netsor_piecewise_rank_stable`). Under (ND) `Programs.GenX.NonDegenerateG` too, averages of every "
               "degree converge (`Cfg.relu_limit_of_pivots`). KO is not proved here; for B > 1 it follows from nonzero "
               "inputs and freshness (`batch_relu_kinks_ok`, whence `batch_relu_mlp_t_steps_fresh` without KO) "
               "and for T = 1 from nonzero inputs alone (`batch_relu_kinks_ok_one_step`). "
               "tests/test_claims_batch_limit.py checks it numerically at its two runs (generic and repeated input: "
               "the limit mass of h1_s, h2_s within δ of 0 shrinks like δ). " + _INIT),
    terms=(),
    lean_identity=f"""
∀ (c : BatchLimit.Cfg), c.act = Ops.relu → c.dact = {_NS}.heav → (∀ b, Programs.GenX.Lip (c.dl b)) →
  {_NS}.pwFun c.tPhiE = c.tPhi ∧ {_NS}.pwFun c.tPsiE = c.tPsi ∧
  ({_NS}.KinksOK c.tMat c.tTr (fun _ => 1) c.tPhiE c.tPsiE c.K →
    (∀ (f : (Fin c.K → ℝ) → ℝ) (L : ℝ), Limits.PseudoLipschitz f L 1 → ∀ ε : ℝ, 0 < ε →
      Filter.Tendsto (fun n => Programs.matsLaw (c.K + 1) n {{Ws | ε ≤ |c.avgEmp Ws f - c.avgLim f|}})
        Filter.atTop (nhds 0)) ∧
    (∀ b ≤ c.K, ∀ ε : ℝ, 0 < ε → Filter.Tendsto (fun n => Programs.matsLaw (c.K + 1) n
      {{Ws | ε ≤ |Programs.GenX.momF c.tPsi (c.tG Ws) b - c.momLim b|}}) Filter.atTop (nhds 0)) ∧
    (∀ t ≤ c.T, ∀ b : ℕ, b < c.P → ∀ ε : ℝ, 0 < ε → Filter.Tendsto (fun n => Programs.matsLaw (c.K + 1) n
      {{Ws | ε ≤ |BatchLimit.netOut c.act (c.tState Ws t).2.1 (c.tState Ws t).1 (c.tState Ws t).2.2 (c.inp b)
        - c.momLim (c.outIdx (t * c.P + b))|}}) Filter.atTop (nhds 0)) ∧
    (Programs.GenX.NonDegenerateG c.tMat c.tTr (fun _ => 1) c.tPhi c.tPsi c.K →
      ∀ (f : (Fin c.K → ℝ) → ℝ) (L : ℝ) (p : ℕ), Limits.PseudoLipschitz f L p → ∀ ε : ℝ, 0 < ε →
        Filter.Tendsto (fun n => Programs.matsLaw (c.K + 1) n {{Ws | ε ≤ |c.avgEmp Ws f - c.avgLim f|}})
          Filter.atTop (nhds 0)))
""",
)

BATCH_RELU_TRAINED_AVERAGES = Claim(
    name="batch_relu_trained_averages",
    used_by=("the empirical distribution of the trained first layer, second layer and readout weights of the executed "
             "RELU network converges at infinite width under no atom at the kinks, with no `NonDegenerateG` hypothesis "
             "(`batch_mlp_trained_averages` for relu)"),
    statement=("The executed relu network of `batch_relu_mlp_t_steps` (act = relu, act' = relu' = 1[· > 0], every ℓ'_b "
               "Lipschitz) under the no-atom hypothesis `NonSmooth.KinksOK`, ASSUMED here (discharged by "
               "`batch_relu_kinks_ok`; see `batch_relu_trained_averages_fresh`); no `NonDegenerateG` hypothesis. "
               "Then for every t ≤ T, every input b < B + E and every Lipschitz φ : ℝ → ℝ, the averages of "
               "φ(h1_i), φ(h2_i), φ(v_i) (the executed first layer `BatchLimit.netH1`, second layer `netH2` and readout "
               "weights after t steps) converge in probability to E φ(h1F(Z; m*)), E φ(h2F(Z; m*)), E φ(vF(Z; m*)) "
               "at the sub-step tP + b (Z = `Cfg.zRow ξ`, m* = `Cfg.mStar`, as in `batch_mlp_trained_averages`). "
               "Proof (`Cfg.relu_trained_avg`): φ(Q(m; u)) for Q = h1F, h2F, vF has stable averages along the frozen "
               "program (`ReluStab.lean`), so the frozen route gives the limit (`NonSmooth.netsorPW_avg_frozen`); "
               "the kinks of Q read at the horizon are the steps of earlier h1_r, h2_r, whose zero sets at the horizon "
               "are preimages of their zero sets at the instruction relu(h1_s) (the moment v_s relu(h2_s)) under the "
               "restriction of the Gaussian row (`Cfg.atom_h1E_stage`, `atom_h2E_stage`), so KinksOK at those "
               "instructions covers them. " + _INIT),
    terms=(),
    lean_identity=f"""
∀ (c : BatchLimit.Cfg), c.act = Ops.relu → c.dact = {_NS}.heav → (∀ b, Programs.GenX.Lip (c.dl b)) →
  {_NS}.KinksOK c.tMat c.tTr (fun _ => 1) c.tPhiE c.tPsiE c.K →
{_AVG_CONCL}
""",
)

_FRESH = ("cholL c i j = L*_ij is the limit Cholesky factor of the program's inputs (the factor whose diagonal is "
          "the pivot of `NonDegenerateG`). FwdFresh: for every sub-step s ≥ P some direction w has "
          "Σ_j L*_(fIdx s, j) w_j ≠ 0 and Σ_j L*_(fIdx q, j) w_j = 0 for the batch sub-steps q < cut s (η ≠ 0). "
          "BwdFresh: for every sub-step s ≥ P and every set S of batch sub-steps of the previous step with some "
          "⟨x_q, x_s⟩ ≠ 0, some sub-step q' of that step has Σ_(q ∈ S) ⟨x_q, x_s⟩ L*_(bIdx q, bIdx q') ≠ 0 (η ≠ 0). "
          "Both are sufficient proof devices, not claimed necessary: tests/test_claims_batch_limit.py checks them "
          "numerically, and in one example where FwdFresh fails the kink mass still shrinks (numerical evidence "
          "only).")
_HX = ("hX: if T ≥ 1, every input x_b, b < B + E, has a nonzero entry (for an evaluation input this is a layout "
       "artefact: its step nodes enter h1_s with coefficient 0)")
_REF = "hX, FwdFresh and BwdFresh as defined in `batch_relu_kinks_ok`"
_COVER = ("No `NonDegenerateG` is assumed; freshness, a pivot-like condition on the limit Cholesky factor, replaces "
          "it. T ≥ 2 histories in which a step cancels (e.g. a repeated input with conflicting labels) fail freshness "
          "and stay open; T = 1 is covered completely by the `_one_step` claims. Freshness is witnessed for B = 1 at "
          "every T and for B ≥ 2 only at T = 1, where it is not needed; B ≥ 2 with T ≥ 2 is open "
          "(`batch_relu_fresh_witness`).")
_COVER1 = ("Freshness is witnessed for B = 1 at every T, for B ≥ 2 only at T = 1 (where it is not needed); B ≥ 2 "
           "with T ≥ 2 is open (`batch_relu_fresh_witness`).")
_FRESH_HYPS = f"""c.act = Ops.relu → c.dact = {_NS}.heav → (∀ b, Programs.GenX.Lip (c.dl b)) →
  (0 < c.T → ∀ b < c.P, ∃ j : Fin c.d, c.X b j ≠ 0) → c.FwdFresh → c.BwdFresh →"""
_KO = f"{_NS}.KinksOK c.tMat c.tTr (fun _ => 1) c.tPhiE c.tPsiE c.K"

BATCH_RELU_KINKS_OK = Claim(
    name="batch_relu_kinks_ok",
    used_by="proof lemma of `batch_relu_mlp_t_steps_fresh` and `batch_relu_trained_averages_fresh` (no engine reading "
            "of its own)",
    statement=("The no-atom hypothesis `KinksOK` of `batch_relu_mlp_t_steps` (act = relu, act' = 1[· > 0], every ℓ'_b "
               "Lipschitz), any B ≥ 1, E, T, η. (1) " + _HX + ", FwdFresh and BwdFresh imply KinksOK. (2) A zero input "
               "with T ≥ 1 makes KinksOK false: the atom sits under the coefficient wt ⟨x_b, x_s⟩ = 0, so this "
               "concerns the syntactic hypothesis; the limit itself is expected to exist there, not proved. (3) "
               "`NonDegenerateG` and a nonzero pivot of the last forward use imply FwdFresh and BwdFresh. "
               + _FRESH + " " + _COVER),
    terms=(),
    lean_identity=f"""
(∀ (c : BatchLimit.Cfg), {_FRESH_HYPS}
    {_KO}) ∧
  (∀ (c : BatchLimit.Cfg), 0 < c.T → ∀ b < c.P, (∀ j : Fin c.d, c.X b j = 0) → ¬ {_KO}) ∧
  (∀ (c : BatchLimit.Cfg), Programs.GenX.NonDegenerateG c.tMat c.tTr (fun _ => 1) c.tPhi c.tPsi c.K →
    c.cholL (c.fIdx (c.nb - 1)) (c.fIdx (c.nb - 1)) ≠ 0 → c.FwdFresh ∧ c.BwdFresh)
""",
)

_ENGINE = ("executed batch relu SGD under the engine's μP rules has an infinite-width limit with no "
           "`NonDegenerateG` hypothesis")

BATCH_RELU_MLP_T_STEPS_FRESH = Claim(
    name="batch_relu_mlp_t_steps_fresh",
    used_by=_ENGINE + " (the engine's relu SGD run for B ≥ 1 under freshness, without assuming KinksOK)",
    statement=("`batch_relu_mlp_t_steps` with KinksOK replaced by " + _REF + ": every degree-1 pseudo-Lipschitz "
               "average of the G-vars, every moment and the executed output on every batch and evaluation input "
               "after t ≤ T steps converge in probability. " + _COVER1 + " " + _INIT),
    terms=(),
    lean_identity=f"""
∀ (c : BatchLimit.Cfg), {_FRESH_HYPS}
{_LIMIT_CONCL}
""",
)

BATCH_RELU_TRAINED_AVERAGES_FRESH = Claim(
    name="batch_relu_trained_averages_fresh",
    used_by=_ENGINE + " (the empirical distribution of the trained first layer, second layer and readout weights)",
    statement=("`batch_relu_trained_averages` with KinksOK replaced by " + _REF + ": for every t ≤ T, input "
               "b < B + E and Lipschitz φ, the averages of φ(h1_i), φ(h2_i), φ(v_i) of the executed network converge "
               "in probability to the Gaussian limits. " + _COVER1 + " " + _INIT),
    terms=(),
    lean_identity=f"""
∀ (c : BatchLimit.Cfg), {_FRESH_HYPS}
{_AVG_CONCL}
""",
)

_ONE_HYPS = f"""c.T = 1 → c.act = Ops.relu → c.dact = {_NS}.heav → (∀ b, Programs.GenX.Lip (c.dl b)) →
  (∀ b < c.P, ∃ j : Fin c.d, c.X b j ≠ 0) →"""
_HX1 = ("hX: every input x_b, b < B + E, has a nonzero entry (for an evaluation input a layout artefact: its step nodes "
        "enter h1_s with coefficient 0)")

BATCH_RELU_KINKS_OK_ONE_STEP = Claim(
    name="batch_relu_kinks_ok_one_step",
    used_by="proof lemma of `batch_relu_mlp_t_steps_one_step` and `batch_relu_trained_averages_one_step` (no engine "
            "reading of its own)",
    statement=("`KinksOK` of `batch_relu_mlp_t_steps` at T = 1 (act = relu, act' = 1[· > 0], every ℓ'_b Lipschitz; any "
               "B ≥ 1, E, η, repeated or dependent inputs, conflicting labels, vanishing ℓ'): KinksOK holds if and only "
               "if " + _HX1 + ". No freshness hypothesis; the direction ⇒ is the zero-input failure of "
               "`batch_relu_kinks_ok`, which concerns the syntactic hypothesis, not the limit."),
    terms=(),
    lean_identity=f"""
∀ (c : BatchLimit.Cfg), c.T = 1 → c.act = Ops.relu → c.dact = {_NS}.heav → (∀ b, Programs.GenX.Lip (c.dl b)) →
  ({_KO} ↔ ∀ b < c.P, ∃ j : Fin c.d, c.X b j ≠ 0)
""",
)

BATCH_RELU_MLP_T_STEPS_ONE_STEP = Claim(
    name="batch_relu_mlp_t_steps_one_step",
    used_by=_ENGINE + " after one step (T = 1), with no freshness hypothesis",
    statement=("`batch_relu_mlp_t_steps` at T = 1 with KinksOK replaced by " + _HX1 + " (`batch_relu_kinks_ok_one_step`): "
               "every degree-1 pseudo-Lipschitz average of the G-vars, every moment and the executed output on every "
               "batch and evaluation input after t ≤ 1 steps converge in probability. " + _INIT),
    terms=(),
    lean_identity=f"""
∀ (c : BatchLimit.Cfg), {_ONE_HYPS}
{_LIMIT_CONCL}
""",
)

BATCH_RELU_TRAINED_AVERAGES_ONE_STEP = Claim(
    name="batch_relu_trained_averages_one_step",
    used_by=_ENGINE + " after one step (T = 1; the empirical distribution of the trained weights)",
    statement=("`batch_relu_trained_averages` at T = 1 with KinksOK replaced by " + _HX1 + " "
               "(`batch_relu_kinks_ok_one_step`): for every t ≤ 1, input b < B + E and Lipschitz φ, the averages of "
               "φ(h1_i), φ(h2_i), φ(v_i) of the executed network converge in probability to the Gaussian limits. "
               + _INIT),
    terms=(),
    lean_identity=f"""
∀ (c : BatchLimit.Cfg), {_ONE_HYPS}
{_AVG_CONCL}
""",
)

BATCH_RELU_FRESH_WITNESS = Claim(
    name="batch_relu_fresh_witness",
    used_by="non-vacuity of `batch_relu_kinks_ok` and the `_fresh` claims",
    statement=("Two witnesses that FwdFresh and BwdFresh are satisfiable and their premise is met. (1) "
               "`BatchLimit.cfg1 dl η T`: one input, any T, relu, every ℓ' Lipschitz and never 0, η ≠ 0: the batch "
               "program is round 3's single-input T-step program, so its nondegeneracy gives both conditions "
               "(`cfg1_fresh`); concretely T = 2, ℓ' ≡ 1, η = 1, where BwdFresh applies at s = 2 with S = {1}. "
               "(2) `BatchLimit.witCfg`: T = 1, B = 2 inputs e₀ and e₀ + e₁ (Gram matrix [[1, 1], [1, 2]]), no "
               "evaluation input, ℓ'_b ≡ 1, η = 1: batch coupling (S = {0, 1}, s = 3), though at T = 1 freshness is "
               "not needed (`batch_relu_kinks_ok_one_step`). Open: B ≥ 2 with T ≥ 2, which needs the pivot of the "
               "second example of a step and the transposed pivots of the last step."),
    terms=(),
    lean_identity="""
(∀ (dl : ℝ → ℝ) (η : ℝ) (T : ℕ), Programs.GenX.Lip dl → (∀ f, dl f ≠ 0) → η ≠ 0 →
    (BatchLimit.cfg1 dl η T).FwdFresh ∧ (BatchLimit.cfg1 dl η T).BwdFresh) ∧
  (BatchLimit.cfg1 (fun _ => 1) 1 2).FwdFresh ∧ (BatchLimit.cfg1 (fun _ => 1) 1 2).BwdFresh ∧
  (BatchLimit.cfg1 (fun _ => 1) 1 2).η ≠ 0 ∧
  (∃ (s : ℕ) (S : Finset ℕ), (BatchLimit.cfg1 (fun _ => 1) 1 2).P ≤ s ∧ s < (BatchLimit.cfg1 (fun _ => 1) 1 2).nb ∧
    (∀ q ∈ S, (BatchLimit.cfg1 (fun _ => 1) 1 2).cut s - (BatchLimit.cfg1 (fun _ => 1) 1 2).P ≤ q ∧
      q < (BatchLimit.cfg1 (fun _ => 1) 1 2).cut s ∧ (BatchLimit.cfg1 (fun _ => 1) 1 2).ex q <
        (BatchLimit.cfg1 (fun _ => 1) 1 2).B) ∧
    (∃ q ∈ S, (BatchLimit.cfg1 (fun _ => 1) 1 2).gram ((BatchLimit.cfg1 (fun _ => 1) 1 2).ex q)
      ((BatchLimit.cfg1 (fun _ => 1) 1 2).ex s) ≠ 0)) ∧
  BatchLimit.witCfg.FwdFresh ∧ BatchLimit.witCfg.BwdFresh ∧ BatchLimit.witCfg.η ≠ 0 ∧
  ∃ (s : ℕ) (S : Finset ℕ), BatchLimit.witCfg.P ≤ s ∧ s < BatchLimit.witCfg.nb ∧
    (∀ q ∈ S, BatchLimit.witCfg.cut s - BatchLimit.witCfg.P ≤ q ∧ q < BatchLimit.witCfg.cut s ∧
      BatchLimit.witCfg.ex q < BatchLimit.witCfg.B) ∧
    (∃ q ∈ S, BatchLimit.witCfg.gram (BatchLimit.witCfg.ex q) (BatchLimit.witCfg.ex s) ≠ 0)
""",
)

BATCH_MLP_TANH_LOGISTIC = Claim(
    name="batch_mlp_tanh_logistic",
    used_by=("non-vacuity of `batch_mlp_t_steps_free` / `batch_mlp_t_steps_executed_free`: a concrete batch network "
             "whose limit holds with NO remaining hypothesis"),
    statement=("act = tanh (act' = 1 − tanh², Lipschitz and |act'| ≤ 1 by round 3's `netsor_mlp_tanh_logistic` facts) with "
               "the per-example logistic losses ℓ_(y_b)(f) = log(1 + e^(−y_b f)) of arbitrary real labels y_b (ℓ'_y = "
               "`BatchLimit.dlogY y` = −y/(1 + e^(y f)); it is the derivative of f ↦ logistic(y f), "
               "`BatchLimit.hasDerivAt_logY`, and Lipschitz for every y, `lip_dlogY`). Then for `BatchLimit.tanhCfg` "
               "with EVERY input dimension d, batch size B ≥ 1, number of evaluation inputs E, number of steps T, "
               "inputs X (any Gram matrix: repeated or linearly dependent inputs, B > d) and learning rate η "
               "(including η = 0), every hypothesis of `batch_mlp_t_steps_executed_free` holds, so the executed output "
               "of the network on every batch and evaluation input after t ≤ T batch SGD steps converges in "
               "probability to the limit moment. (The squared loss ℓ'_b(f) = f − y_b is Lipschitz and covered by the "
               "general theorem; not instantiated.) " + _INIT),
    terms=(),
    lean_identity="""
(∀ y f : ℝ, HasDerivAt (fun f => Programs.GenX.logistic (y * f)) (BatchLimit.dlogY y f) f) ∧
  (∀ y : ℝ, Programs.GenX.Lip (BatchLimit.dlogY y)) ∧
  ∀ (d B E T : ℕ) (hB : 0 < B) (X : ℕ → ℕ → ℝ) (y : ℕ → ℝ) (η : ℝ),
    let c := BatchLimit.tanhCfg d B E T hB X y η
    ∀ t ≤ T, ∀ b : ℕ, b < B + E → ∀ ε : ℝ, 0 < ε →
      Filter.Tendsto (fun n => Programs.matsLaw (c.K + 1) n {Ws | ε ≤ |BatchLimit.netOut Real.tanh
          (c.tState Ws t).2.1 (c.tState Ws t).1 (c.tState Ws t).2.2 (c.inp b)
        - c.momLim (c.outIdx (t * (B + E) + b))|}) Filter.atTop (nhds 0)
""",
)

_EXP = "(BatchLimit.tanhCfg d B 0 T hB (fun b j => s b * X (σ b) j) ys η)"
_WCFG = "(BatchLimit.wTanhCfg d B' T hB' X κ (fun u => (B' : ℝ) * mult u / B) η)"

BATCH_MLP_TANH_WEIGHTED = Claim(
    name="batch_mlp_tanh_weighted",
    used_by="repeated, antipodal and zero inputs and unequal multiplicities trained by SGD: the limit is the weighted "
            "distinct batch's",
    statement=("(1) Exact, every width, step and weight value: an expanded batch (`Cfg.expCfg c B σ s dl`: B samples, "
               "sample b has the input s_b x_(σ b) of the distinct batch c and loss derivative ℓ'_b, no evaluation "
               "inputs; c has none either, c.B ≤ B) with act(s_b z) = s_b act(z) and, if s_b ≠ 0, act'(s_b z) = "
               "act'(z), whose ℓ'_b aggregate to c's (`Programs.Agg`: ℓ'_c,u(f) = (B_c/B) Σ_(σ b = u) s_b ℓ'_b(s_b f)) "
               "has the executed SGD state of c, started from the restricted arrays (`Cfg.tState_exp`). (2) Under the "
               "hypotheses of `batch_mlp_t_steps_executed_free` for c (act, act', every ℓ'_c,u Lipschitz, act' "
               "bounded), the expanded batch's executed output on its sample b after t ≤ T steps converges in "
               "probability to s_b times the limit moment of c at the class σ b. (3) tanh with per-example logistic "
               "losses, signs s_b ∈ {1, −1, 0}, signed labels s_b y_b = κ_(σ b) when s_b ≠ 0, and m_u ≥ 1 samples of "
               "nonzero sign in class u: c is the distinct batch with labels κ_u and the class-u loss derivative "
               "weighted by B' m_u / B (`wTanhCfg`); no hypothesis beyond the fiber map (any inputs, labels, η). "
               "Existence of the expanded batch's limit was already `batch_mlp_tanh_logistic` (SGD needs no pivot "
               "condition, so inconsistent signed labels are covered there); the new content is its identification "
               "with the weighted distinct batch's limit."),
    terms=(),
    lean_identity=f"""
(∀ (c : BatchLimit.Cfg) (B : ℕ) (hB : 0 < B) (σ : ℕ → ℕ) (s : ℕ → ℝ) (dl : ℕ → ℝ → ℝ) (hE : c.E = 0)
  (hle : c.B ≤ B), Programs.Agg c.B B σ s dl c.dl → (∀ b < B, ∀ z, c.act (s b * z) = s b * c.act z) →
  (∀ b < B, s b ≠ 0 → ∀ z, c.dact (s b * z) = c.dact z) →
  (∀ {{n : ℕ}} (Ws : Programs.Idx ((c.expCfg hB σ s dl).K + 1) n → ℝ) (t : ℕ),
    (c.expCfg hB σ s dl).tState Ws t = c.tState (Programs.resWs (c.K_mono hB σ s dl hE hle) Ws) t) ∧
  (Programs.GenX.Lip c.act → Programs.GenX.Lip c.dact → (∃ L, ∀ x, |c.dact x| ≤ L) →
    (∀ u, Programs.GenX.Lip (c.dl u)) → ∀ t ≤ c.T, ∀ b < B, ∀ ε : ℝ, 0 < ε →
    Filter.Tendsto (fun n => Programs.matsLaw ((c.expCfg hB σ s dl).K + 1) n {{Ws | ε ≤ |BatchLimit.netOut c.act
        ((c.expCfg hB σ s dl).tState Ws t).2.1 ((c.expCfg hB σ s dl).tState Ws t).1
        ((c.expCfg hB σ s dl).tState Ws t).2.2 ((c.expCfg hB σ s dl).inp b)
      - s b * c.momLim (c.outIdx (t * c.P + σ b))|}}) Filter.atTop (nhds 0))) ∧
(∀ (d B B' T : ℕ) (hB : 0 < B) (hB' : 0 < B') (σ mult : ℕ → ℕ) (s ys κ : ℕ → ℝ) (X : ℕ → ℕ → ℝ) (η : ℝ),
  (∀ b < B, σ b < B') → (∀ b < B, s b = 1 ∨ s b = -1 ∨ s b = 0) → (∀ b < B, s b ≠ 0 → s b * ys b = κ (σ b)) →
  (∀ u < B', ((Finset.range B).filter fun b => σ b = u ∧ s b ≠ 0).card = mult u) →
  (∀ u < B', 0 < mult u) → ∀ t ≤ T, ∀ b < B, ∀ ε : ℝ, 0 < ε →
    Filter.Tendsto (fun n => Programs.matsLaw ({_EXP}.K + 1) n {{Ws | ε ≤ |BatchLimit.netOut Real.tanh
        ({_EXP}.tState Ws t).2.1 ({_EXP}.tState Ws t).1 ({_EXP}.tState Ws t).2.2 ({_EXP}.inp b)
      - s b * {_WCFG}.momLim ({_WCFG}.outIdx (t * B' + σ b))|}}) Filter.atTop (nhds 0))
""",
)

CLAIMS: tuple[Claim, ...] = (BATCH_MLP_GRADIENT, BATCH_MLP_T_STEPS_EXECUTED, BATCH_MLP_T_STEPS_FREE,
                             BATCH_MLP_T_STEPS_EXECUTED_FREE, BATCH_MLP_TRAINED_AVERAGES,
                             BATCH_RELU_MLP_T_STEPS, BATCH_RELU_TRAINED_AVERAGES, BATCH_RELU_KINKS_OK,
                             BATCH_RELU_MLP_T_STEPS_FRESH, BATCH_RELU_TRAINED_AVERAGES_FRESH, BATCH_RELU_KINKS_OK_ONE_STEP,
                             BATCH_RELU_MLP_T_STEPS_ONE_STEP, BATCH_RELU_TRAINED_AVERAGES_ONE_STEP,
                             BATCH_RELU_FRESH_WITNESS, BATCH_MLP_TANH_LOGISTIC,
                             BATCH_MLP_TANH_WEIGHTED)
