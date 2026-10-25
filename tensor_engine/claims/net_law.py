"""Exact network facts needed to transfer program-array limits to iid network weights."""
from __future__ import annotations

from .adam_limit import _PIVOT
from .core import Claim, claim_exports

AREA = "NetLaw"
LEAN_IMPORTS = ("TensorEngine.Proofs.NetLaw.Adam", "TensorEngine.Proofs.NetLaw.Muon", "TensorEngine.Proofs.NetLaw.Sgd",
                "TensorEngine.Proofs.Programs.NonSmooth.TrainDefs", "TensorEngine.Proofs.Programs.General.X.MlpTDefs")
EXTRA_THEOREMS: tuple[str, ...] = ()

NETWORK_UNUSED_INPUT_COLUMN = Claim(
    name="network_unused_input_column",
    used_by="the iid-network-law transport",
    statement=("For x0 = (1, 0), one SGD step has zero gradient and no update in U's second column, and the output "
               "is invariant under replacing that column. No regularity hypothesis is needed; all other weights "
               "remain arbitrary, so the witness is not a one-point network."),
    terms=(),
    lean_identity="""
∀ (act dact dl : ℝ → ℝ) (η : ℝ) {n : ℕ} (W : Fin n → Fin n → ℝ)
    (U : Fin n → Fin 2 → ℝ) (v : Fin n → ℝ) (z : Fin n → ℝ),
  (∀ i, Programs.GenX.netGradU act dact dl W U v ![1, 0] i 1 = 0) ∧
  (∀ i, Programs.GenX.netStepU act dact dl η W U v ![1, 0] i 1 = U i 1) ∧
  Programs.GenX.netOut act W (fun i j => if j = 1 then z i else U i j) v ![1, 0]
    = Programs.GenX.netOut act W U v ![1, 0]
""",
)

NETWORK_UNUSED_INPUT_COLUMN_RUN = Claim(
    name="network_unused_input_column_run",
    used_by="the iid-network-law transport at every finite SGD horizon",
    statement=("For x0 = (1, 0), replacing U's second column preserves W, v, U's first column, and the output "
               "through every finite SGD run. No regularity hypothesis is needed; the remaining weights, replacement "
               "column, and step count are arbitrary, so the history is not fixed or constant."),
    terms=(),
    lean_identity="""
∀ (act dact dl : ℝ → ℝ) (η : ℝ) {n : ℕ} (W : Fin n → Fin n → ℝ)
    (U : Fin n → Fin 2 → ℝ) (v z : Fin n → ℝ) (t : ℕ),
  let a := Programs.GenX.sgdRun act dact dl η (U, W, v) t
  let b := Programs.GenX.sgdRun act dact dl η (Programs.GenX.replaceSecond U z, W, v) t
  b.2 = a.2 ∧ b.1 = Programs.GenX.replaceSecond a.1 z ∧
    Programs.GenX.netOut act b.2.1 b.1 b.2.2 ![1, 0]
      = Programs.GenX.netOut act a.2.1 a.1 a.2.2 ![1, 0]
""",
)

ADAM_NETWORK_UNUSED_INPUT_COLUMN_RUN = Claim(
    name="adam_network_unused_input_column_run",
    used_by="the iid-network-law transport for executed Adam runs of `AdamMlp`",
    statement=("For x0 = (1, 0), replacing U's unused second column in a zero-moment Adam state changes the "
               "executed run only in that column: all other parameters, all moments and the output agree at "
               "every finite step. No hypothesis on the configuration (Lean's total division; the shipped Adam "
               "needs eps > 0, beta < 1)."),
    terms=(),
    lean_identity="""
∀ (c : Programs.AdamMlp.Cfg) {n : ℕ}
    (θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ))
    (z : Fin n → ℝ) (t : ℕ),
  let a := Programs.AdamMlp.run c (Programs.AdamMlp.networkState θ) t
  let b := Programs.AdamMlp.run c
    (Programs.AdamMlp.networkState (Programs.GenX.replaceSecond θ.1 z, θ.2)) t
  b.U = Programs.GenX.replaceSecond a.U z ∧ b.W = a.W ∧ b.v = a.v ∧
    b.mU = a.mU ∧ b.wU = a.wU ∧ b.mW = a.mW ∧ b.wW = a.wW ∧
    b.mv = a.mv ∧ b.wv = a.wv ∧
    Programs.GenX.netOut c.act b.W b.U b.v Programs.AdamMlp.x0 =
      Programs.GenX.netOut c.act a.W a.U a.v Programs.AdamMlp.x0
""",
)

NETWORK_INITIAL_WEIGHTS_JOINT_LAW = Claim(
    name="network_initial_weights_joint_law",
    used_by="transporting program-array limits to iid network initialization",
    statement=("Three distinct Gaussian driving blocks map exactly to the product law of two iid standard-Gaussian "
               "vectors and one iid standard-Gaussian matrix. Distinctness is the only hypothesis; the full product "
               "law is nondegenerate rather than a marginal witness."),
    terms=(),
    lean_identity="""
∀ {M n : ℕ} (w₀ w₁ w₂ : Fin M), w₀ ≠ w₁ → w₀ ≠ w₂ → w₁ ≠ w₂ →
  (Programs.matsLaw M n).map (fun Ws =>
    ((Programs.GenX.gaussianColumn Ws w₁, Programs.GenX.gaussianColumn Ws w₂), Programs.blk Ws w₀)) =
    ((Programs.stdPi n).prod (Programs.stdPi n)).prod (Limits.weightLaw n n)
""",
)

NETWORK_PROGRAM_INITIAL_COLUMNS = Claim(
    name="network_program_initial_columns",
    used_by=("the measure-map transport from the executed SGD program to iid network initialization"),
    statement=("The first two G-vars of every finite-step SGD program are the Gaussian columns of fresh blocks 1 "
               "and 2. No analytic training hypothesis is needed; all entries of the distinct driving blocks remain "
               "free, so the initialization is not a one-point witness."),
    terms=(),
    lean_identity="""
∀ (act dact dl : ℝ → ℝ) (η : ℝ) (T n : ℕ)
    (Ws : Programs.Idx (Programs.GenX.tK T + 1) n → ℝ),
  (fun i => Programs.GenX.tRw act dact dl η T Ws i 0) =
      Programs.GenX.gaussianColumn Ws ⟨1, by unfold Programs.GenX.tK Programs.GenX.bsz; omega⟩ ∧
  (fun i => Programs.GenX.tRw act dact dl η T Ws i 1) =
      Programs.GenX.gaussianColumn Ws ⟨2, by unfold Programs.GenX.tK Programs.GenX.bsz; omega⟩
""",
)

NETWORK_LAW_EVENT_TRANSPORT = Claim(
    name="network_law_event_transport",
    used_by=("transporting each measurable finite-width bad event from a program-array law through an exact "
             "initial-weight pushforward"),
    statement=("An exact measurable pushforward preserves the probability of every measurable event. The only "
               "hypotheses that can fail are measurability and the pushforward identity; nondegeneracy is inherited "
               "from the target measure rather than asserted by this transport lemma."),
    terms=(),
    lean_identity="""
∀ {α β : Type} [MeasurableSpace α] [MeasurableSpace β]
    (μ : MeasureTheory.Measure α) (ν : MeasureTheory.Measure β) (f : α → β),
  Measurable f → MeasureTheory.Measure.map f μ = ν →
    ∀ E : Set β, MeasurableSet E → μ (f ⁻¹' E) = ν E
""",
)

NETWORK_SGD_BAD_EVENT_MEASURABLE = Claim(
    name="network_sgd_bad_event_measurable",
    used_by="the iid-network-law transfer for every finite executed SGD horizon",
    statement=("At every finite width and step count, the executed SGD output bad event is measurable when act, "
               "dact, and dl are measurable (relu' = 1[· > 0] included). Weights and the target remain "
               "unrestricted, so the event is not a one-point witness."),
    terms=(),
    lean_identity="""
∀ (act dact dl : ℝ → ℝ), Measurable act → Measurable dact → Measurable dl →
  ∀ (η c ε : ℝ) (n t : ℕ), MeasurableSet
    {θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) |
      ε ≤ |Programs.GenX.netOut act (Programs.GenX.sgdRun act dact dl η θ t).2.1
        (Programs.GenX.sgdRun act dact dl η θ t).1
        (Programs.GenX.sgdRun act dact dl η θ t).2.2 ![1, 0] - c|}
""",
)

NETWORK_INITIAL_WEIGHTS_WITH_UNUSED_COLUMN = Claim(
    name="network_initial_weights_with_unused_column",
    used_by="the full iid-network initialization transport, including U's otherwise unused second column",
    statement=("Four distinct Gaussian driving blocks map exactly to two iid input columns, an independent hidden "
               "matrix, and an independent readout vector. Distinctness is the only hypothesis; the full product "
               "Gaussian law is nondegenerate rather than a marginal witness."),
    terms=(),
    lean_identity="""
∀ {M n : ℕ} (w₀ w₁ w₂ w₃ : Fin M), w₀ ≠ w₁ → w₀ ≠ w₂ → w₀ ≠ w₃ →
  w₁ ≠ w₂ → w₁ ≠ w₃ → w₂ ≠ w₃ →
  (Programs.matsLaw M n).map (fun Ws =>
    (((Programs.GenX.gaussianColumn Ws w₁, Programs.GenX.gaussianColumn Ws w₂),
      Programs.blk Ws w₀), Programs.GenX.gaussianColumn Ws w₃)) =
    (((Programs.stdPi n).prod (Programs.stdPi n)).prod (Limits.weightLaw n n)).prod
      (Programs.stdPi n)
""",
)

NETSOR_MLP_T_STEPS_NETWORK_LAW = Claim(
    name="netsor_mlp_t_steps_network_law",
    used_by="iid-Gaussian user-network convergence for the executed finite-step SGD MLP",
    statement=("The iid-standard-Gaussian two-layer network trained for t ≤ T executed SGD steps converges in "
               "probability to the program limit; assumes Lipschitz act, dact, and dl, with bounded dact. These "
               "conditions can fail for supplied derivatives or losses; every network entry has a full independent "
               "Gaussian law and every positive error threshold is covered."),
    terms=(),
    lean_identity="""
∀ (act dact dl : ℝ → ℝ) (η : ℝ) (T : ℕ), Programs.GenX.Lip act →
  Programs.GenX.Lip dact → Programs.GenX.Lip dl → (∃ B, ∀ x, |dact x| ≤ B) →
  ∀ t ≤ T, ∀ (ε : ℝ), 0 < ε → Filter.Tendsto (fun n => Programs.GenX.netLaw n
    {θ | ε ≤ |Programs.GenX.netOut act
      (Programs.GenX.sgdRun act dact dl η θ t).2.1
      (Programs.GenX.sgdRun act dact dl η θ t).1
      (Programs.GenX.sgdRun act dact dl η θ t).2.2 ![1, 0] -
      ∫ ξ, Programs.GenX.tPsi act dact dl η T (Programs.GenX.outIdx T t)
        (fun c : Fin (Programs.GenX.outIdx T t) => Programs.GenX.pg (Programs.GenX.thetaStarG
          (Programs.GenX.tMat T) (Programs.GenX.tTr T) (fun _ => 1)
          (Programs.GenX.tPhi act dact dl η T) (Programs.GenX.tPsi act dact dl η T)
          (Programs.GenX.tK T) (Programs.GenX.outIdx T t)) 4 c c)
        (Programs.GenX.zG (Programs.GenX.tMat T) (Programs.GenX.tTr T) (fun _ => 1)
          (Programs.GenX.tPhi act dact dl η T) (Programs.GenX.outIdx T t)
          (Programs.GenX.thetaStarG (Programs.GenX.tMat T) (Programs.GenX.tTr T) (fun _ => 1)
            (Programs.GenX.tPhi act dact dl η T) (Programs.GenX.tPsi act dact dl η T)
            (Programs.GenX.tK T) (Programs.GenX.outIdx T t)) ξ)
        ∂(Programs.stdPi (Programs.GenX.outIdx T t))|}) Filter.atTop (nhds 0)
""",
)

_A = "Programs.AdamMlp."
_STAR = (f"({_A}uStar c T ({_A}Fstar c T) ({_A}Gstar c T) ξ) ({_A}zStar c T ({_A}Fstar c T) ({_A}Gstar c T) ξ)")
_RUN = f"({_A}run c ({_A}networkState θ) t)"
_ADAM_NETLAW = f"""
  (∀ t : ℕ, t ≤ T → ∀ ε : ℝ, 0 < ε →
    Filter.Tendsto (fun n => Programs.GenX.netLaw n {{θ | ε ≤ |Programs.GenX.netOut c.act {_RUN}.W {_RUN}.U
        {_RUN}.v {_A}x0
      - ∫ ξ, {_A}vv c {_STAR} t * c.act ({_A}h2 c {_STAR} t) ∂(Programs.stdPi ({_A}K T))|}}) Filter.atTop (nhds 0)) ∧
  (∀ {{D : ℕ}} (sel : Fin D → Fin 5 × ℕ), (∀ d, (sel d).2 ≤ T) → ∀ (f : (Fin D → ℝ) → ℝ) (L : ℝ),
    Limits.PseudoLipschitz f L 1 → ∀ ε : ℝ, 0 < ε →
    Filter.Tendsto (fun n => Programs.GenX.netLaw n {{θ | ε ≤ |(∑ i, f fun d =>
        {_A}stateQ c ({_A}run c ({_A}networkState θ) (sel d).2) (sel d).1 i) / n
      - ∫ ξ, f (fun d => {_A}trainQ c (sel d).1 (sel d).2 {_STAR}) ∂(Programs.stdPi ({_A}K T))|}}) Filter.atTop (nhds 0))"""

ADAM_MLP_T_STEPS_NETWORK_LAW = Claim(
    name="adam_mlp_t_steps_network_law",
    used_by="the limit of `adam_mlp_t_steps_limit` for the network's own iid-Gaussian initialization",
    statement=("The conclusions of `adam_mlp_t_steps_limit` under the iid NETWORK law: initial U (n × 2), W (n × n), "
               "v (n) with iid N(0, 1) entries (`netLaw`) and zero Adam moments (`AdamMlp.networkState`), trained on "
               "x0 = (1, 0) by t ≤ T executed μP Adam steps. Same hypotheses (`Reg c` and the transposed pivot "
               "condition). Then the output converges in probability to E[v*_t act(h2*_t)] and every degree-1 "
               "pseudo-Lipschitz average of h1_t, act(h1_t), h2_t, v_t, δh2_t (`stateQ`) converges to its limit "
               "expectation. Proof: the program's first two G-vars are the Gaussian columns of its blocks 1 and 2; "
               "U's unused second column, filled from block 3, changes no trained quantity "
               "(`adam_network_unused_input_column_run`); the run is measurable in the weights; the read-off of "
               "blocks 0..3 pushes the array law forward to `netLaw` exactly "
               "(`network_initial_weights_with_unused_column`). Non-vacuity: `adam_mlp_tanh_network_law`."),
    terms=(),
    lean_identity=f"""
∀ (c : {_A}Cfg) (T : ℕ), {_A}Reg c →
  (∀ t < T, {_PIVOT}) →{_ADAM_NETLAW}
""",
)

ADAM_MLP_TANH_NETWORK_LAW = Claim(
    name="adam_mlp_tanh_network_law",
    used_by="non-vacuity of `adam_mlp_t_steps_network_law`",
    statement=("For tanh with the logistic loss (`AdamMlp.tanhCfg`) and η ≠ 0, 0 ≤ β₁ < 1, 0 < β₂ < 1, ε > 0, for "
               "every T: from iid N(0, 1) initial weights (`netLaw`) and zero moments, the executed output after "
               "t ≤ T μP Adam steps and every degree-1 pseudo-Lipschitz average of the trained quantities converge "
               "in probability to their limits. No hypothesis beyond these hyperparameter ranges (the pivots are "
               "discharged by `adam_mlp_tanh_logistic`)."),
    terms=(),
    lean_identity=f"""
∀ (η β₁ β₂ e0 : ℝ) (T : ℕ), η ≠ 0 → 0 ≤ β₁ → β₁ < 1 → 0 < β₂ → β₂ < 1 → 0 < e0 →
  let c := {_A}tanhCfg η β₁ β₂ e0{_ADAM_NETLAW}
""",
)

_M = "Programs.GenX.Muon."
_MRUN = f"({_M}muRun μ ks act dact dl η lam ε0 θ t)"

MUON_MLP_T_STEPS_NETWORK_LAW = Claim(
    name="muon_mlp_t_steps_network_law",
    used_by="the output limit of `muon_mlp_t_steps_limit` for the network's own iid-Gaussian initialization",
    statement=("The output conclusion of `muon_mlp_t_steps_limit` under the iid NETWORK law: initial U (n × 2), "
               "W (n × n), v (n) with iid N(0, 1) entries (`netLaw`), Muon buffer 0, trained on x0 = (1, 0) by t ≤ T "
               "executed steps (`Muon.muRun`: μP SGD on U and v, Muon on W). Same hypotheses (act, act', ℓ' "
               "Lipschitz; act injective and bounded; act' never 0 and not constant; ℓ' never 0; η ≠ 0; ε0 ≥ 0; "
               "μ ≠ −1; tanh with the logistic loss satisfies them). Then the output converges in probability to the "
               "limit moment f*_t. Proof: `muState` is `muRun` from the program's arrays, whose first two G-vars are "
               "the Gaussian columns of blocks 1 and 2; U's unused second column, filled from block 3, changes "
               "nothing else (`muRun_replace_second`); the run is measurable (Newton–Schulz is polynomial after the "
               "Frobenius normalisation); the read-off of blocks 0..3 pushes the array law forward to `netLaw`."),
    terms=(),
    lean_identity=f"""
∀ (T : ℕ) (μ : ℝ) (ks : ℕ) (act dact dl : ℝ → ℝ) (η lam ε0 : ℝ),
  Programs.GenX.Lip act → Programs.GenX.Lip dact → Programs.GenX.Lip dl → 0 ≤ ε0 → η ≠ 0 →
  Function.Injective act → (∀ x, dact x ≠ 0) → (∃ y1 y2, dact y1 ≠ dact y2) → (∀ f, dl f ≠ 0) →
  (∃ B, ∀ x, |act x| ≤ B) → μ ≠ -1 →
  ∀ t ≤ T, ∀ (ε : ℝ), 0 < ε →
    Filter.Tendsto (fun n => Programs.GenX.netLaw n {{θ | ε ≤ |Programs.GenX.netOut act {_MRUN}.2.1 {_MRUN}.1
        {_MRUN}.2.2.1 ![1, 0] - {_M}muMomStar T μ ks ({_M}nzExec ε0) act dact dl η lam (Programs.GenX.outIdx T t)|}})
      Filter.atTop (nhds 0)
""",
)

_NS = "Programs.GenX.NonSmooth"
_RRUN = f"(Programs.GenX.sgdRun Ops.relu {_NS}.heav dl η θ t)"
_RTH = ("(Programs.GenX.thetaStarG (Programs.GenX.tMat T) (Programs.GenX.tTr T) (fun _ => 1) "
        f"(Programs.GenX.tPhi Ops.relu {_NS}.heav dl η T) (Programs.GenX.tPsi Ops.relu {_NS}.heav dl η T) "
        "(Programs.GenX.tK T) (Programs.GenX.outIdx T t))")

NETSOR_RELU_MLP_T_STEPS_NETWORK_LAW = Claim(
    name="netsor_relu_mlp_t_steps_network_law",
    used_by="the output limit of `netsor_relu_mlp_t_steps` for the network's own iid-Gaussian initialization",
    statement=("The output conclusion of `netsor_relu_mlp_t_steps` under the iid NETWORK law: initial U (n × 2), "
               "W (n × n), v (n) with iid N(0, 1) entries (`netLaw`), trained on x0 = (1, 0) by t ≤ T executed μP "
               "SGD steps with act = relu and act' = relu' = 1[· > 0] (`sgdRun`). Same hypotheses (ℓ' Lipschitz and "
               "never 0, e.g. the logistic loss; η ≠ 0). Then the output converges in probability to the limit "
               "moment f*_t. Proof: the transfer of `netsor_mlp_t_steps_network_law` (`sgd_out_limit_netLaw`), which "
               "needs only measurable act, act', ℓ'; relu' is measurable, not continuous."),
    terms=(),
    lean_identity=f"""
∀ (dl : ℝ → ℝ) (η : ℝ) (T : ℕ), Programs.GenX.Lip dl → (∀ f, dl f ≠ 0) → η ≠ 0 →
  ∀ t ≤ T, ∀ (ε : ℝ), 0 < ε →
    Filter.Tendsto (fun n => Programs.GenX.netLaw n {{θ | ε ≤ |Programs.GenX.netOut Ops.relu {_RRUN}.2.1 {_RRUN}.1
        {_RRUN}.2.2 ![1, 0]
      - ∫ ξ, Programs.GenX.tPsi Ops.relu {_NS}.heav dl η T (Programs.GenX.outIdx T t)
          (fun c : Fin (Programs.GenX.outIdx T t) => Programs.GenX.pg {_RTH} 4 c c)
          (Programs.GenX.zG (Programs.GenX.tMat T) (Programs.GenX.tTr T) (fun _ => 1)
            (Programs.GenX.tPhi Ops.relu {_NS}.heav dl η T) (Programs.GenX.outIdx T t) {_RTH} ξ)
        ∂(Programs.stdPi (Programs.GenX.outIdx T t))|}}) Filter.atTop (nhds 0)
""",
)

CLAIMS: tuple[Claim, ...] = (
    NETWORK_UNUSED_INPUT_COLUMN,
    NETWORK_UNUSED_INPUT_COLUMN_RUN,
    ADAM_NETWORK_UNUSED_INPUT_COLUMN_RUN,
    NETWORK_INITIAL_WEIGHTS_JOINT_LAW,
    NETWORK_PROGRAM_INITIAL_COLUMNS,
    NETWORK_LAW_EVENT_TRANSPORT,
    NETWORK_SGD_BAD_EVENT_MEASURABLE,
    NETWORK_INITIAL_WEIGHTS_WITH_UNUSED_COLUMN,
    NETSOR_MLP_T_STEPS_NETWORK_LAW,
    ADAM_MLP_T_STEPS_NETWORK_LAW,
    ADAM_MLP_TANH_NETWORK_LAW,
    MUON_MLP_T_STEPS_NETWORK_LAW,
    NETSOR_RELU_MLP_T_STEPS_NETWORK_LAW,
)
__all__ = claim_exports(globals())
