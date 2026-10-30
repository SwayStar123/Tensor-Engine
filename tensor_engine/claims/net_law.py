"""Exact network facts needed to transfer program-array limits to iid network weights."""
from __future__ import annotations

from .adam_batch import RELU_HYP, lean_ns as adam_batch_ns
from .adam_relu import dl_star
from .muon_batch import MOM_STAR, TRAINED_LIMIT, lean_ns as muon_batch_ns
from .batch_limit import FRESH_COVER
from .core import Claim, claim_exports
from .stable_degree import all_degrees_identity
from .norm_adam import EPS0_FLOOR, EPS0_HYPS, RELU_HYP_L, RELU_HYP_L0

AREA = "NetLaw"
LEAN_IMPORTS = ("TensorEngine.Proofs.NetLaw.Adam",
                "TensorEngine.Proofs.NetLaw.NormNet",
                "TensorEngine.Proofs.NetLaw.AdamBatch", "TensorEngine.Proofs.AdamBatch.ReluLimit",
                "TensorEngine.Proofs.NetLaw.Batch",
                "TensorEngine.Proofs.NetLaw.MuonBatch", "TensorEngine.Proofs.NetLaw.AttentionAdam",
                "TensorEngine.Proofs.NormAdam.Eps0",
                "TensorEngine.Proofs.AdamRelu.Cfg", "TensorEngine.Proofs.BatchLimit.ReluDefs",
                "TensorEngine.Proofs.BatchLimit.ReluFresh", "TensorEngine.Proofs.BatchLimit.Trained")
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
  ∀ t ≤ T, ∀ (ε : ℝ), 0 < ε → Filter.Tendsto (fun n => Programs.GenX.netLawD 2 n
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

_NS = "Programs.GenX.NonSmooth"
_A = "Programs.AdamMlp."
_STAR = (f"({_A}uStar c T ({_A}Fstar c T) ({_A}Gstar c T) ξ) ({_A}zStar c T ({_A}Fstar c T) ({_A}Gstar c T) ξ)")
_RUN = f"({_A}run c ({_A}networkState θ) t)"
_ADAM_NETLAW = f"""
  (∀ t : ℕ, t ≤ T → ∀ ε : ℝ, 0 < ε →
    Filter.Tendsto (fun n => Programs.GenX.netLawD 2 n {{θ | ε ≤ |Programs.GenX.netOut c.act {_RUN}.W {_RUN}.U
        {_RUN}.v {_A}x0
      - ∫ ξ, {_A}vv c {_STAR} t * c.act ({_A}h2 c {_STAR} t) ∂(Programs.stdPi ({_A}K T))|}}) Filter.atTop (nhds 0)) ∧
  (∀ {{D : ℕ}} (sel : Fin D → Fin 5 × ℕ), (∀ d, (sel d).2 ≤ T) → ∀ (f : (Fin D → ℝ) → ℝ) (L : ℝ),
    Limits.PseudoLipschitz f L 1 → ∀ ε : ℝ, 0 < ε →
    Filter.Tendsto (fun n => Programs.GenX.netLawD 2 n {{θ | ε ≤ |(∑ i, f fun d =>
        {_A}stateQ c ({_A}run c ({_A}networkState θ) (sel d).2) (sel d).1 i) / n
      - ∫ ξ, f (fun d => {_A}trainQ c (sel d).1 (sel d).2 {_STAR}) ∂(Programs.stdPi ({_A}K T))|}})
      Filter.atTop (nhds 0))"""

ADAM_MLP_T_STEPS_NETWORK_LAW = Claim(
    name="adam_mlp_t_steps_network_law",
    used_by="the limit of `adam_mlp_t_steps_limit` for the network's own iid-Gaussian initialization",
    statement=("The conclusions of `adam_mlp_t_steps_limit` under the iid NETWORK law: initial U (n × 2), W (n × n), "
               "v (n) with iid N(0, 1) entries (`netLawD 2`) and zero Adam moments (`AdamMlp.networkState`), trained on "
               "x0 = (1, 0) by t ≤ T executed μP Adam steps. Same hypotheses (`RegA c`, act' bounded and Lipschitz; act "
               "need not be bounded; no pivot condition). Then the "
               "output converges in probability to E[v*_t act(h2*_t)] and every degree-1 "
               "pseudo-Lipschitz average of h1_t, act(h1_t), h2_t, v_t, δh2_t (`stateQ`) converges to its limit "
               "expectation. Non-vacuity: `adam_mlp_tanh_logistic` (tanh meets `Reg`, hence these)."),
    terms=(),
    lean_identity=f"""
∀ (c : {_A}Cfg) (T : ℕ), {_A}RegA c → (∃ B, ∀ x, |c.dact x| ≤ B) → Programs.GenX.Lip c.dact →{_ADAM_NETLAW}
""",
)

_DEGREE_NETLAW = f"""∀ (f : (Fin D → ℝ) → ℝ) (L : ℝ), Limits.PseudoLipschitz f L p → ∀ ε : ℝ, 0 < ε →
    Filter.Tendsto (fun n => Programs.GenX.netLawD 2 n {{θ | ε ≤ |(∑ i, f fun d =>
        {_A}stateQ c ({_A}run c ({_A}networkState θ) (sel d).2) (sel d).1 i) / n
      - ∫ ξ, f (fun d => {_A}trainQ c (sel d).1 (sel d).2 {_STAR}) ∂(Programs.stdPi ({_A}K T))|}})
      Filter.atTop (nhds 0)"""

ADAM_NET_AVG_ALL_DEGREES_NETWORK_LAW = Claim(
    name="adam_net_avg_all_degrees_network_law",
    used_by="the degree-p limits of `adam_net_avg_all_degrees` for the network's own iid-Gaussian initialization",
    statement=("`adam_net_avg_all_degrees` under the iid NETWORK law: initial U (n × 2), W (n × n), v (n) with iid N(0, 1) "
               "entries (`netLawD 2`) and zero Adam moments, trained on x0 = (1, 0) by t ≤ T executed μP Adam steps. Same "
               "four cases and hypotheses (`Reg c` with nonzero transposed pivots before every selected h2_t, t ≥ 1; no "
               "pivot hypothesis when no selected quantity is h2_t at t ≥ 1; the class of `adam_transposed_pivots`; "
               "tanh with the logistic loss, for every selection). Conclusion: for every p, every pseudo-Lipschitz f of degree p, "
               "(1/n) sum_i f(q_sel(i)) of the network (`stateQ`) converges in probability to E f(q_sel at the limit "
               "row). The program-array statement `ConvDeg p` is exactly this for each f, so it transports through "
               "`avg_netLaw`; the pivot hypothesis is a proof device, as there."),
    terms=(),
    lean_identity=all_degrees_identity(_DEGREE_NETLAW),
)


_N = "Programs.NormAdamExec."
_NRUN = f"({_N}run c (Programs.NormAdam.netState c θ) t)"


def _nfg(q: str) -> str:
    return f"({_N}Fstar {q} T) ({_N}Gstar {q} T)"


def _nstar(q: str) -> str:
    return f"({_N}uStar {q} T {_nfg(q)} ξ) ({_N}zStar {q} T {_nfg(q)} ξ)"


def _norm_netlaw(q: str) -> str:
    """The network c from iid weights converges to the limit of program q."""
    st = _nstar(q)
    return f"""
  (∀ t : ℕ, t ≤ T → ∀ ε : ℝ, 0 < ε →
    Filter.Tendsto (fun n => Programs.GenX.netLawD 2 n {{θ | ε ≤ |Programs.NormAdam.outN c {_NRUN}
      - ∫ ξ, {_N}vv {q} {st} t * c.act ({_N}h2 {q} {st} t) ∂(Programs.stdPi ({_N}K T))|}}) Filter.atTop (nhds 0)) ∧
  (∀ {{D : ℕ}} (sel : Fin D → Fin 6 × ℕ), (∀ d, (sel d).2 ≤ T) → ∀ (f : (Fin D → ℝ) → ℝ) (L : ℝ),
    Limits.PseudoLipschitz f L 1 → ∀ ε : ℝ, 0 < ε →
    Filter.Tendsto (fun n => Programs.GenX.netLawD 2 n {{θ | ε ≤ |(∑ i, f fun d =>
        {_N}stateQ c ({_N}run c (Programs.NormAdam.netState c θ) (sel d).2) (sel d).1 i) / n
      - ∫ ξ, f (fun d => {_N}trainQ {q} (sel d).1 (sel d).2 {st}) ∂(Programs.stdPi ({_N}K T))|}})
      Filter.atTop (nhds 0))"""


_NORM_NETLAW = _norm_netlaw("c")
_NCLIP = f"({_N}clip c δ)"

NORM_MLP_ADAM_T_STEPS_NETWORK_LAW = Claim(
    name="norm_mlp_adam_t_steps_network_law",
    used_by="the limit of `norm_mlp_adam_t_steps_limit` for the normalised network's own iid-Gaussian initialization",
    statement=("The conclusions of `norm_mlp_adam_t_steps_limit` under the iid NETWORK law: initial U (n × 2), "
               "W (n × n), v (n) with iid N(0, 1) entries (`netLawD 2`), gain γ and zero Adam moments "
               "(`NormAdam.netState`), trained on x0 = (1, 0) by t ≤ T executed μP Adam steps of the RMS-normalised "
               "MLP with a trained gain (`NormAdam.run`). Same hypotheses (`AdamMlp.RegA c.adam`: act, ℓ' Lipschitz, "
               "0 < β₂ < 1, ε_Adam > 0; act' bounded and Lipschitz; act need not be bounded; ε_norm > 0; no pivot "
               "condition). Then the output "
               "converges in probability to E[v*_t act(h2*_t)] and every degree-1 pseudo-Lipschitz average of h1_t, "
               "x1_t, h2_t, v_t, δh2_t and the gain g_t (`NormAdamExec.stateQ`) converges to its limit expectation. "
               "Proof: U's second column is unused at x0 (`NormAdamExec.run_replace_second`), the run is measurable, and the read-off "
               "of four distinct program blocks pushes the array law to `netLawD 2` (`netLaw_tendsto_cols`). "
               "Non-vacuity: `norm_mlp_adam_tanh_logistic`."),
    terms=(),
    lean_identity=f"""
∀ (c : Programs.NormAdam.Cfg) (T : ℕ), Programs.AdamMlp.RegA c.adam → (∃ B, ∀ x, |c.dact x| ≤ B) →
  Programs.GenX.Lip c.dact → 0 < c.εNorm →{_NORM_NETLAW}
""",
)

NORM_MLP_ADAM_EPS0_NETWORK_LAW = Claim(
    name="norm_mlp_adam_eps0_network_law",
    used_by="the limit of `norm_mlp_adam_eps0_limit` (ε_norm = 0 included) for the network's own iid-Gaussian initialization",
    statement=("The floor and limit conclusions of `norm_mlp_adam_eps0_limit` (not its bad-event clause, which follows from "
               "the act² average limit > δ) under the iid NETWORK law (`netLawD 2`, gain γ, zero "
               "Adam moments, `NormAdam.netState`), same hypotheses (Adam part `RegA`, act' bounded and Lipschitz, "
               "ε_norm ≥ 0, act bounded away from 0 on a half-line; no pivot condition): some δ₀ > 0 "
               "such that for every δ ∈ (0, δ₀], δ lies below every limit moment μ*_t (t ≤ T) of `clip c δ`, and the "
               "output and every degree-1 "
               "pseudo-Lipschitz average of the trained quantities (`stateQ`) after t ≤ T executed μP Adam steps "
               "converge in probability to the limit of `clip c δ`. Proof: the transport of "
               "`norm_mlp_adam_t_steps_network_law` (`NormAdamExec.out_netLaw`, `avg_netLaw`) applied to "
               "`norm_mlp_adam_eps0_limit`. Non-vacuity: `norm_mlp_adam_tanh_eps0`."),
    terms=(),
    lean_identity=f"""
∀ (c : Programs.NormAdam.Cfg) (T : ℕ), {EPS0_HYPS}
  {EPS0_FLOOR}{_norm_netlaw(_NCLIP)}
""",
)

NORM_MLP_ADAM_RELU_NETWORK_LAW = Claim(
    name="norm_mlp_adam_relu_network_law",
    used_by="the limit of `norm_mlp_adam_relu_limit` for the relu normalised network's own iid-Gaussian initialization",
    statement=("The conclusions of `norm_mlp_adam_relu_limit` under the iid NETWORK law (`netLawD 2`, gain γ, zero Adam "
               "moments, `NormAdam.netState`, as `norm_mlp_adam_t_steps_network_law`), under the same hypotheses: act = "
               "relu, act' = `NonSmooth.heav`, ℓ' Lipschitz and nonzero at the limit outputs (t < T), η ≠ 0 or η_G ≠ 0, "
               "γ ≠ 0, 0 ≤ β₁ < 1, 0 < β₂ < 1, ε_Adam > 0, ε_norm > 0. Proof: `norm_mlp_adam_relu_limit` and `NormAdamExec.out_netLaw` / "
               "`avg_netLaw` (relu' is measurable, not Lipschitz). Non-vacuity: `norm_mlp_adam_relu_logistic`."),
    terms=(),
    lean_identity=f"""
∀ (c : Programs.NormAdam.Cfg) (T : ℕ), {RELU_HYP_L} 0 < c.εNorm →{_NORM_NETLAW}
""",
)

NORM_MLP_ADAM_RELU_EPS0_NETWORK_LAW = Claim(
    name="norm_mlp_adam_relu_eps0_network_law",
    used_by=("the limit of `norm_mlp_adam_relu_eps0_limit` (ε_norm = 0 included) for the relu normalised network's own "
             "iid-Gaussian initialization"),
    statement=("The floor and limit conclusions of `norm_mlp_adam_relu_eps0_limit` (not its bad-event clause) under the "
               "iid NETWORK law, as `norm_mlp_adam_eps0_network_law`, under the same hypotheses as "
               "`norm_mlp_adam_relu_eps0_limit` (ε_norm ≥ 0). Proof: the transport `NormAdamExec.out_netLaw` / "
               "`avg_netLaw` applied to `norm_mlp_adam_relu_eps0_limit`. Non-vacuity: `norm_mlp_adam_relu_logistic`."),
    terms=(),
    lean_identity=f"""
∀ (c : Programs.NormAdam.Cfg) (T : ℕ), {RELU_HYP_L0} 0 ≤ c.εNorm →
  {EPS0_FLOOR}{_norm_netlaw(_NCLIP)}
""",
)

_NRUN_SGD = "(Programs.NormNet.runN act dact dl ε η γ θ t)"

NORM_MLP_T_STEPS_NETWORK_LAW = Claim(
    name="norm_mlp_t_steps_network_law",
    used_by=("the limits of `norm_mlp_executed_limits` (the engine's norm rules in the limit) for the normalised "
             "network's own iid-Gaussian initialization"),
    statement=("The convergences of `norm_mlp_executed_limits` under the iid NETWORK law: initial U (n × 2), W (n × n), "
               "v (n) with iid N(0, 1) entries (`netLawD 2`), trained on x0 = (1, 0) by t ≤ T executed μP SGD steps of "
               "the RMS-normalised MLP (`NormNet.runN`, the step of `NormNet.stateN` from any weights). Same hypotheses: "
               "act, act', ℓ' Lipschitz, act' bounded, norm eps ε > 0; any η, γ. Then the output f_t → f*_t, the norm "
               "input's mean square ms(a_t) → μ*, the norm output's ms(x1_t) → γ² μ*/(μ* + ε), the gradient arriving "
               "at the norm ms(γ δx1_t) → υ*, ⟨γ δx1_t, a_t⟩_n → τ*, and the gradient leaving it ms(dA_t) → D* "
               "(`NormNet.dAStar`), in probability. Proof: `stateN` is `runN` from the program's first two G-vars, the "
               "Gaussian columns of blocks 1 and 2 (`NormNet.RwN_eq_gaussianColumn`); each observable is a measurable "
               "function of the state that ignores U's second column at x0 (`NormNet.runN_replace_second`); "
               "`netLaw_tendsto_cols` transports (`NormNet.cvP_netLaw_of_stateN`). Non-vacuity: "
               "`norm_mlp_tanh_network_law`."),
    terms=(),
    lean_identity=f"""
∀ (act dact dl : ℝ → ℝ) (η γ ε : ℝ) (T : ℕ), Programs.GenX.Lip act → Programs.GenX.Lip dact →
  (∃ B, ∀ x, |dact x| ≤ B) → Programs.GenX.Lip dl → 0 < ε → ∀ t ≤ T,
  let μs := Programs.NormNet.momStarN act dact dl (Programs.NormNet.sN ε) η γ T (Programs.NormNet.muI T t)
  let τs := Programs.NormNet.momStarN act dact dl (Programs.NormNet.sN ε) η γ T (Programs.NormNet.tauI T t)
  let υs := Programs.NormNet.momStarN act dact dl (Programs.NormNet.sN ε) η γ T (Programs.NormNet.upI T t)
  Programs.CvP (fun n => Programs.GenX.netLawD 2 n) (fun n θ => Programs.NormNet.netOutN act ε (fun _ => γ) {_NRUN_SGD}.2.1
      {_NRUN_SGD}.1 {_NRUN_SGD}.2.2 ![1, 0])
    (Programs.NormNet.momStarN act dact dl (Programs.NormNet.sN ε) η γ T (Programs.NormNet.oI T t)) ∧
  Programs.CvP (fun n => Programs.GenX.netLawD 2 n) (fun n θ => Ops.meanSquare n
      (Programs.NormNet.netAN act {_NRUN_SGD}.1 ![1, 0])) μs ∧
  Programs.CvP (fun n => Programs.GenX.netLawD 2 n) (fun n θ => Ops.meanSquare n
      (Programs.NormNet.netX1 act ε (fun _ => γ) {_NRUN_SGD}.1 ![1, 0])) (γ ^ 2 * (μs / (μs + ε))) ∧
  Programs.CvP (fun n => Programs.GenX.netLawD 2 n) (fun n θ => Ops.meanSquare n (fun j => γ *
      Programs.NormNet.netDx1N act dact dl ε (fun _ => γ) {_NRUN_SGD}.2.1 {_NRUN_SGD}.1 {_NRUN_SGD}.2.2 ![1, 0] j)) υs ∧
  Programs.CvP (fun n => Programs.GenX.netLawD 2 n) (fun n θ => (∑ j, γ *
      Programs.NormNet.netDx1N act dact dl ε (fun _ => γ) {_NRUN_SGD}.2.1 {_NRUN_SGD}.1 {_NRUN_SGD}.2.2 ![1, 0] j
      * Programs.NormNet.netAN act {_NRUN_SGD}.1 ![1, 0] j) / n) τs ∧
  Programs.CvP (fun n => Programs.GenX.netLawD 2 n) (fun n θ => Ops.meanSquare n
      (Programs.NormNet.netDAN act dact dl ε (fun _ => γ) {_NRUN_SGD}.2.1 {_NRUN_SGD}.1 {_NRUN_SGD}.2.2 ![1, 0]))
    (Programs.NormNet.dAStar ε υs τs μs)
""",
)

_NRUN_TANH = ("(Programs.NormNet.runN Real.tanh (fun y => 1 - Real.tanh y ^ 2) Programs.GenX.dlogistic ε η γ θ t)")

NORM_MLP_TANH_NETWORK_LAW = Claim(
    name="norm_mlp_tanh_network_law",
    used_by="non-vacuity of `norm_mlp_t_steps_network_law`",
    statement=("For tanh with the logistic loss, every η, γ, norm eps ε > 0 and T: from iid N(0, 1) initial weights "
               "(`netLawD 2`), the executed output of the RMS-normalised MLP after t ≤ T μP SGD steps converges in "
               "probability to its limit moment. No hypothesis beyond ε > 0 (`norm_mlp_tanh_logistic` discharges the "
               "rest)."),
    terms=(),
    lean_identity=f"""
∀ (η γ ε : ℝ) (T : ℕ), 0 < ε → ∀ t ≤ T, ∀ (ζ : ℝ), 0 < ζ →
  Filter.Tendsto (fun n => Programs.GenX.netLawD 2 n {{θ | ζ ≤ |Programs.NormNet.netOutN Real.tanh ε (fun _ => γ) {_NRUN_TANH}.2.1
      {_NRUN_TANH}.1 {_NRUN_TANH}.2.2 ![1, 0]
    - Programs.NormNet.momStarN Real.tanh (fun y => 1 - Real.tanh y ^ 2) Programs.GenX.dlogistic (Programs.NormNet.sN ε)
      η γ T (Programs.NormNet.oI T t)|}}) Filter.atTop (nhds 0)
""",
)

ADAM_RELU_T_STEPS_NETWORK_LAW = Claim(
    name="adam_relu_t_steps_network_law",
    used_by="the limit of `adam_relu_t_steps_limit_momentum` for the network's own iid-Gaussian initialization",
    statement=("The conclusions of `adam_relu_t_steps_limit_momentum` under the iid NETWORK law: initial U (n × 2), "
               "W (n × n), v (n) with iid N(0, 1) entries (`netLawD 2`) and zero Adam moments (`AdamMlp.networkState`), "
               "trained on x0 = (1, 0) by t ≤ T executed μP Adam steps with momentum of the relu MLP "
               "(`AdamRelu.rcfg`: act = relu, act' = 1[· > 0], relu'(0) = 0 as torch). Same hypotheses (ℓ' Lipschitz "
               "and ℓ'(f*_t) ≠ 0 at the limit outputs, t < T; η ≠ 0; 0 ≤ β₁ < 1; 0 < β₂ < 1; ε > 0). Then the "
               "output converges in probability to E[v*_t relu(h2*_t)] and every degree-1 pseudo-Lipschitz average of h1_t, relu(h1_t), h2_t, v_t, "
               "δh2_t (`AdamMlp.stateQ`) converges to its limit expectation. Proof: the transport of "
               "`adam_mlp_t_steps_network_law` (`AdamMlp.out_netLaw`, `avg_netLaw`) needs only measurable act, act', "
               "ℓ' (relu' is measurable, not continuous). Non-vacuity (second conjunct): the logistic loss's ℓ' is "
               "Lipschitz and never 0."),
    terms=(),
    lean_identity=f"""
(∀ (dl : ℝ → ℝ) (η β₁ β₂ e0 : ℝ) (T : ℕ), Programs.GenX.Lip dl → {dl_star("e0")} → η ≠ 0 → 0 ≤ β₁ → β₁ < 1 →
  0 < β₂ → β₂ < 1 → 0 < e0 →
  let c := Programs.AdamRelu.rcfg dl η β₁ β₂ e0{_ADAM_NETLAW}) ∧
(Programs.GenX.Lip Programs.GenX.dlogistic ∧ ∀ f, Programs.GenX.dlogistic f ≠ 0)
""",
)

_BRUN = "(c.netRun θ t)"
_BLAW = "Programs.GenX.netLawD c.d n"

_BCONCL = f"""  (∀ ε : ℝ, 0 < ε → Filter.Tendsto (fun n => {_BLAW} {{θ | ε ≤ |BatchLimit.netOut c.act {_BRUN}.2.1 {_BRUN}.1
      {_BRUN}.2.2 (c.inp b) - c.momLim (c.outIdx (t * c.P + b))|}}) Filter.atTop (nhds 0)) ∧
  ∀ φ : ℝ → ℝ, Programs.GenX.Lip φ →
    (∀ ε : ℝ, 0 < ε → Filter.Tendsto (fun n => {_BLAW} {{θ | ε ≤ |(∑ i, φ (BatchLimit.netH1 {_BRUN}.1 (c.inp b) i)) / n
      - ∫ ξ, φ (c.h1F (Programs.eg (c.zRow ξ)) c.mStar (t * c.P + b)) ∂(Programs.stdPi c.K)|}}) Filter.atTop (nhds 0)) ∧
    (∀ ε : ℝ, 0 < ε → Filter.Tendsto (fun n => {_BLAW} {{θ | ε ≤ |(∑ i, φ (BatchLimit.netH2 c.act {_BRUN}.2.1
        {_BRUN}.1 (c.inp b) i)) / n
      - ∫ ξ, φ (c.h2F (Programs.eg (c.zRow ξ)) c.mStar (t * c.P + b)) ∂(Programs.stdPi c.K)|}}) Filter.atTop (nhds 0)) ∧
    (∀ ε : ℝ, 0 < ε → Filter.Tendsto (fun n => {_BLAW} {{θ | ε ≤ |(∑ i, φ ({_BRUN}.2.2 i)) / n
      - ∫ ξ, φ (c.vF (Programs.eg (c.zRow ξ)) c.mStar (t * c.P + b)) ∂(Programs.stdPi c.K)|}}) Filter.atTop (nhds 0))
"""

BATCH_MLP_T_STEPS_NETWORK_LAW = Claim(
    name="batch_mlp_t_steps_network_law",
    used_by=("the limits of `batch_mlp_t_steps_executed_free` and `batch_mlp_trained_averages` (batch SGD, any batch "
             "size B and input dimension d) for the network's own iid-Gaussian initialization"),
    statement=("The conclusions of `batch_mlp_t_steps_executed_free` and `batch_mlp_trained_averages` under the iid "
               "NETWORK law: U (n × d), W (n × n), v (n) independent with iid N(0, 1) entries (`GenX.netLawD`), "
               "trained by t ≤ T executed batch SGD steps (`BatchLimit.Cfg.netRun`: `stepU/W/V` from any weights). "
               "Same hypotheses (act, act' Lipschitz, act' bounded, every ℓ'_b Lipschitz; no pivot or rank "
               "condition; non-vacuity: `batch_mlp_tanh_logistic`). Then on every batch or evaluation input b < B + E "
               "the output converges in probability to f*_(tP+b), and the averages of Lipschitz φ of the first "
               "layer, second layer and readout weights converge to their Gaussian limits. Proof: the program's "
               "initial G-vars are the normalised row sums of d + 1 distinct blocks, which with block 0 are exactly "
               "iid N(0, 1) (`GenX.matsLaw_map_blockNetworkD`, by `Blocks.map_sel_sum_var` on disjoint coordinate "
               "sets), so `Cfg.tState` is `netRun` from that read-off (`Cfg.tState_zero`, `tState_eq_netRun`)."),
    terms=(),
    lean_identity=f"""
∀ (c : BatchLimit.Cfg), Programs.GenX.Lip c.act → Programs.GenX.Lip c.dact → (∃ B, ∀ x, |c.dact x| ≤ B) →
  (∀ b, Programs.GenX.Lip (c.dl b)) → ∀ t ≤ c.T, ∀ b : ℕ, b < c.P →
{_BCONCL}""",
)

_ABATCH_RELU_HYP = adam_batch_ns(RELU_HYP)

_ARUN = "(§run c (§networkStateD θ) t)"
_ASTAR = "(§uStar c T (§Fstar c T) (§Gstar c T) ξ) (§zStar c T (§Fstar c T) (§Gstar c T) ξ)"

BATCH_RELU_MLP_T_STEPS_NETWORK_LAW = Claim(
    name="batch_relu_mlp_t_steps_network_law",
    used_by=("the output limit of `batch_relu_mlp_t_steps` and the limits of `batch_relu_trained_averages` for the "
             "network's own iid-Gaussian initialization"),
    statement=("The output conclusion of `batch_relu_mlp_t_steps` and the conclusions of "
               "`batch_relu_trained_averages` under the iid NETWORK law (`GenX.netLawD`), trained by t ≤ T executed "
               "batch SGD steps from those weights (`BatchLimit.Cfg.netRun`) with act = relu, act' = relu' = "
               "1[· > 0]. Same hypotheses: every ℓ'_b Lipschitz and no atom at the kinks (`KinksOK`, assumed here; "
               "discharged by `batch_relu_kinks_ok`, see `batch_relu_network_law_fresh`); no `NonDegenerateG` "
               "hypothesis. "
               "Then on every batch or evaluation input b < B + E the output "
               "converges in probability to f*_(tP+b), and the averages of Lipschitz φ of the first layer, second "
               "layer and readout weights converge to their Gaussian limits."),
    terms=(),
    lean_identity=f"""
∀ (c : BatchLimit.Cfg), c.act = Ops.relu → c.dact = {_NS}.heav → (∀ b, Programs.GenX.Lip (c.dl b)) →
  {_NS}.KinksOK c.tMat c.tTr (fun _ => 1) c.tPhiE c.tPsiE c.K → ∀ t ≤ c.T, ∀ b : ℕ, b < c.P →
{_BCONCL}""",
)

BATCH_RELU_NETWORK_LAW_FRESH = Claim(
    name="batch_relu_network_law_fresh",
    used_by=("executed batch relu SGD under the engine's μP rules from the network's own iid-Gaussian initialization "
             "has an infinite-width limit with no `NonDegenerateG` hypothesis"),
    statement=("`batch_relu_mlp_t_steps_network_law` with KinksOK replaced by hX, FwdFresh and BwdFresh as defined in "
               "`batch_relu_kinks_ok` (not claimed necessary). " + FRESH_COVER + " Then on every batch or "
               "evaluation input b < B + E the output converges in probability to f*_(tP+b), and the averages of "
               "Lipschitz φ of the first layer, second layer and readout weights converge to their Gaussian limits."),
    terms=(),
    lean_identity=f"""
∀ (c : BatchLimit.Cfg), c.act = Ops.relu → c.dact = {_NS}.heav → (∀ b, Programs.GenX.Lip (c.dl b)) →
  (0 < c.T → ∀ b < c.P, ∃ j : Fin c.d, c.X b j ≠ 0) → c.FwdFresh → c.BwdFresh →
  ∀ t ≤ c.T, ∀ b : ℕ, b < c.P →
{_BCONCL}""",
)

BATCH_RELU_NETWORK_LAW_ONE_STEP = Claim(
    name="batch_relu_network_law_one_step",
    used_by=("executed batch relu SGD under the engine's μP rules after one step (T = 1) from the network's own "
             "iid-Gaussian initialization has an infinite-width limit with no pivot hypothesis"),
    statement=("`batch_relu_mlp_t_steps_network_law` at T = 1 with KinksOK replaced by nonzero inputs (hX: every input "
               "x_b, b < B + E, has a nonzero entry; for an evaluation input a layout artefact), no freshness "
               "hypothesis (`batch_relu_kinks_ok_one_step`). Then on every batch or evaluation input b < B + E the "
               "output converges in probability to f*_(tP+b), and the averages of Lipschitz φ of the first layer, "
               "second layer and readout weights converge to their Gaussian limits."),
    terms=(),
    lean_identity=f"""
∀ (c : BatchLimit.Cfg), c.T = 1 → c.act = Ops.relu → c.dact = {_NS}.heav → (∀ b, Programs.GenX.Lip (c.dl b)) →
  (∀ b < c.P, ∃ j : Fin c.d, c.X b j ≠ 0) → ∀ t ≤ c.T, ∀ b : ℕ, b < c.P →
{_BCONCL}""",
)

_ABATCH_NL = adam_batch_ns(f"""
  (∀ t : ℕ, t ≤ T → ∀ b < c.B, ∀ ε : ℝ, 0 < ε →
    Filter.Tendsto (fun n => Programs.GenX.netLawD d n {{θ | ε ≤ |BatchLimit.netOut c.act {_ARUN}.W {_ARUN}.U
        {_ARUN}.v (c.xs b)
      - ∫ ξ, §vv c {_ASTAR} t * c.act (§h2 c {_ASTAR} t b) ∂(Programs.stdPi (§K c.B d T))|}}) Filter.atTop (nhds 0)) ∧
  (∀ {{D : ℕ}} (sel : Fin D → Fin 5 × ℕ × ℕ), (∀ e, (sel e).2.1 ≤ T) → (∀ e, (sel e).2.2 < c.B) →
    ∀ (f : (Fin D → ℝ) → ℝ) (L : ℝ), Limits.PseudoLipschitz f L 1 → ∀ ε : ℝ, 0 < ε →
    Filter.Tendsto (fun n => Programs.GenX.netLawD d n {{θ | ε ≤ |(∑ i, f fun e =>
        §netQState c (§run c (§networkStateD θ) (sel e).2.1) (sel e).1 (sel e).2.2 i) / n
      - ∫ ξ, f (fun e => §trainQ c (sel e).1 (sel e).2.1 (sel e).2.2 {_ASTAR}) ∂(Programs.stdPi (§K c.B d T))|}})
      Filter.atTop (nhds 0))
""")

ADAM_BATCH_NETWORK_LAW = Claim(
    name="adam_batch_network_law",
    used_by="the limits of `adam_batch_limit` (batch Adam, B ≥ 1) for the network's own iid-Gaussian initialization",
    statement=("The conclusions of `adam_batch_limit` under the iid NETWORK law: U (n × d), W (n × n), v (n) "
               "independent with iid N(0, 1) entries (`GenX.netLawD`) and zero Adam moments "
               "(`AdamBatch.networkStateD`), trained on the batch by t ≤ T executed μP Adam steps (`AdamBatch.run`). "
               "Same hypotheses as `adam_batch_limit` (`AdamBatch.RegA c`, act' Lipschitz and bounded; no pivot "
               "condition). Then the output on every training input "
               "converges in "
               "probability to E[v*_t act(h2*_(t,b))] and every degree-1 pseudo-Lipschitz average of the trained "
               "quantities (`AdamBatch.netQState`) converges to its limit expectation. Proof: `AdamBatch.init` is the "
               "network read from d + 2 distinct program blocks (`AdamBatch.init_eq`), whose law is `netLawD` "
               "(`GenX.matsLaw_map_blockNetworkD`); the run is measurable (`AdamBatch.measurable_run`)."),
    terms=(),
    lean_identity=adam_batch_ns("""
∀ {d : ℕ} (c : §Cfg d) (T : ℕ), §RegA c → (∃ B, ∀ x, |c.dact x| ≤ B) → Programs.GenX.Lip c.dact →""") + _ABATCH_NL,
)

ADAM_BATCH_RELU_NETWORK_LAW = Claim(
    name="adam_batch_relu_network_law",
    used_by=("the limits of `adam_batch_relu_limit_disjoint` (relu, batch Adam, nonzero inputs with disjoint supports) "
             "for the network's own iid-Gaussian initialization"),
    statement=("The conclusions of `adam_batch_relu_limit_disjoint` under the iid NETWORK law (`GenX.netLawD`, "
               "`AdamBatch.networkStateD`, as `adam_batch_network_law`), under the same hypotheses: act = relu, act' = "
               "relu' = `NonSmooth.heav`, ℓ'_b Lipschitz and nonzero at the limit outputs f*_(t,b), η ≠ 0, 0 ≤ β₁ < 1, "
               "0 < β₂ < 1, ε > 0, every "
               "input nonzero with pairwise DISJOINT supports (a proof device of unknown necessity; it forces B ≤ d; "
               "the witness `adam_batch_relu_witness` is one-hot). Proof: `adam_batch_relu_limit_disjoint` and "
               "`AdamBatch.adam_batch_out_netLaw_of` / `adam_batch_avg_netLaw_of` (relu' is measurable, not "
               "Lipschitz)."),
    terms=(),
    lean_identity=adam_batch_ns("""
∀ {d : ℕ} (c : §Cfg d) (T : ℕ), """) + _ABATCH_RELU_HYP + _ABATCH_NL,
)

ADAM_BATCH_RELU_LIMIT_NETWORK_LAW = Claim(
    name="adam_batch_relu_limit_network_law",
    used_by=("the limits of `adam_batch_relu_limit` (relu, batch Adam, `NullTop` as a hypothesis, so repeated, "
             "overlapping or cancelling batches where `NullTop` holds) for the network's own iid-Gaussian initialization"),
    statement=("The conclusions of `adam_batch_relu_limit` under the iid NETWORK law (`GenX.netLawD`, "
               "`AdamBatch.networkStateD`, as `adam_batch_network_law`), under its hypotheses: act = relu, act' = "
               "relu' = `NonSmooth.heav`, ℓ'_b Lipschitz, 0 < β₂ < 1, ε > 0, `NullTop`; no condition on η, β₁, the inputs "
               "or the labels. Proof: `adam_batch_relu_limit` and `AdamBatch.adam_batch_out_netLaw_of` / "
               "`adam_batch_avg_netLaw_of` (relu' is measurable, not Lipschitz); "
               "`adam_batch_relu_network_law` is the instance with `NullTop` from disjoint supports."),
    terms=(),
    lean_identity=adam_batch_ns("""
∀ {d : ℕ} (c : §Cfg d) (T : ℕ), c.act = Ops.relu → c.dact = Programs.GenX.NonSmooth.heav →
  (∀ b < c.B, Programs.GenX.Lip (c.dl b)) → 0 < c.β₂ → c.β₂ < 1 → 0 < c.ε → §NullTop c T →""") + _ABATCH_NL,
)

_MRUND = "(§muRunD C μ ks act dact dl η lam ε0 θ t)"

MUON_BATCH_NETWORK_LAW = Claim(
    name="muon_batch_network_law",
    used_by=("the output limit of `muon_batch_limit` and the trained averages of `muon_batch_trained_averages` (batch "
             "Muon) for the network's own iid-Gaussian initialization"),
    statement=("The output conclusion of `muon_batch_limit` and the conclusion of `muon_batch_trained_averages` under "
               "the iid NETWORK law: U (n × d), W (n × n), v (n) "
               "independent with iid N(0, 1) entries (`GenX.netLawD`), Muon buffer 0, trained on the batch by t ≤ T "
               "executed steps (`MuonBatch.muRunD`: μP SGD on U and v, Muon on W, from any weights). Hypotheses of "
               "`muon_batch_limit` (B ≥ 1; act, act', ℓ'_b Lipschitz; act' bounded; ε0 ≥ 0; ε0 > 0 or τ*_w > 0 for "
               "w < T; no pivot, rank or input condition; non-vacuity: `muon_batch_witness`). Then the "
               "output on every training input converges in probability to the limit moment, and the averages of "
               "Lipschitz φ of h1, h2 on x_b and of the readout weights (`MuonBatch.trainQD`) converge to their "
               "limits. Proof: the program's "
               "state `muState` is `muRunD` from the network read from d + 2 distinct blocks (`MuonBatch.muState_eq`), "
               "whose law is `netLawD`; Newton–Schulz is continuous, so the run is measurable."),
    terms=(),
    lean_identity=muon_batch_ns("""
∀ (C : §Cfg) (μ : ℝ) (ks : ℕ) (act dact : ℝ → ℝ) (dl : ℕ → ℝ → ℝ) (η lam ε0 : ℝ),
  0 < C.B → Programs.GenX.Lip act → Programs.GenX.Lip dact → (∀ b, Programs.GenX.Lip (dl b)) →
  (∃ B, ∀ x, |dact x| ≤ B) → 0 ≤ ε0 → (0 < ε0 ∨ ∀ w < C.T, 0 < §tauB C μ (""" + MOM_STAR + """) w) →
  ∀ t ≤ C.T, ∀ b < C.B,
  (∀ (ε : ℝ), 0 < ε → Filter.Tendsto (fun n => Programs.GenX.netLawD C.d n {θ | ε ≤
      |BatchLimit.netOut act """ + _MRUND + """.2.1 """ + _MRUND + """.1 """ + _MRUND + """.2.2.1 (C.x b)
        - """ + MOM_STAR + """ (C.lay.outIdx (t * C.B + b))|}) Filter.atTop (nhds 0)) ∧
  ∀ (k : Fin 3) (φ : ℝ → ℝ), Programs.GenX.Lip φ → ∀ ε : ℝ, 0 < ε →
    Filter.Tendsto (fun n => Programs.GenX.netLawD C.d n {θ | ε ≤
        |(∑ i, φ (§trainQD C μ ks act dact dl η lam ε0 θ k t b i)) / n
          - ∫ ξ, φ (""" + TRAINED_LIMIT + """) ∂(Programs.stdPi C.lay.tK)|})
      Filter.atTop (nhds 0)
"""),
)

_M = "Programs.GenX.Muon."
_MRUN = f"({_M}muRun μ ks act dact dl η lam ε0 θ t)"
_MMS = f"{_M}muMomStar T μ ks ({_M}nzExec ε0) act dact dl η lam"
_MPHI = f"{_M}muPhi T μ ks ({_M}nzExec ε0) act dact dl η lam"
_MPSI = f"{_M}muPsi T μ ks ({_M}nzExec ε0) act dact dl η lam"

MUON_MLP_T_STEPS_NETWORK_LAW = Claim(
    name="muon_mlp_t_steps_network_law",
    used_by=("the output limit of `muon_mlp_t_steps_limit` and the trained averages of `muon_mlp_trained_averages` "
             "for the network's own iid-Gaussian initialization"),
    statement=("The output conclusion of `muon_mlp_t_steps_limit` and the conclusion of `muon_mlp_trained_averages` "
               "under the iid NETWORK law: initial U (n × 2), W (n × n), v (n) with iid N(0, 1) entries (`netLawD 2`), "
               "Muon buffer 0, trained on x0 = (1, 0) by t ≤ T executed steps (`Muon.muRun`: μP SGD on U and v, Muon on "
               "W). Same hypotheses (act, act', ℓ' Lipschitz; act' bounded; ε0 ≥ 0; ε0 > 0 or τ*_w > 0 for w < T; no "
               "pivot condition). Then the output converges in probability to the limit moment f*_t, and the averages "
               "of Lipschitz φ of h1, h2 and of the readout weights (`Muon.trainQD`) converge to their limits. Proof: "
               "U's second column is unused (`muRun_replace_second`), the program's first two G-vars are the Gaussian "
               "columns of its blocks 1 and 2, and the run is measurable (`netLaw_tendsto_cols`). Non-vacuity (second "
               "conjunct): tanh with the logistic loss satisfies every activation and loss hypothesis (ε0 > 0 needs no "
               "condition on the limit)."),
    terms=(),
    lean_identity=f"""
(∀ (T : ℕ) (μ : ℝ) (ks : ℕ) (act dact dl : ℝ → ℝ) (η lam ε0 : ℝ),
  Programs.GenX.Lip act → Programs.GenX.Lip dact → Programs.GenX.Lip dl → (∃ B, ∀ x, |dact x| ≤ B) → 0 ≤ ε0 →
  (0 < ε0 ∨ ∀ w < T, 0 < {_M}tauM T μ ({_MMS}) w) →
  ∀ t ≤ T,
  (∀ (ε : ℝ), 0 < ε →
    Filter.Tendsto (fun n => Programs.GenX.netLawD 2 n {{θ | ε ≤ |Programs.GenX.netOut act {_MRUN}.2.1 {_MRUN}.1
        {_MRUN}.2.2.1 ![1, 0] - {_MMS} (Programs.GenX.outIdx T t)|}})
      Filter.atTop (nhds 0)) ∧
  ∀ (k : Fin 3) (φ : ℝ → ℝ), Programs.GenX.Lip φ → ∀ ε : ℝ, 0 < ε →
    Filter.Tendsto (fun n => Programs.GenX.netLawD 2 n {{θ | ε ≤
        |(∑ i, φ ({_M}trainQD μ ks act dact dl η lam ε0 θ k t i)) / n
          - ∫ ξ, φ ({_M}trainM T μ ks ({_M}nzExec ε0) act dact dl η lam k t
              (Programs.eg (Programs.GenX.zG (Programs.GenX.tMat T) (Programs.GenX.tTr T) (fun _ => 1) ({_MPHI})
                (Programs.GenX.tK T) (Programs.GenX.thetaStarG (Programs.GenX.tMat T) (Programs.GenX.tTr T) (fun _ => 1)
                  ({_MPHI}) ({_MPSI}) (Programs.GenX.tK T) (Programs.GenX.tK T)) ξ)) ({_MMS}))
            ∂(Programs.stdPi (Programs.GenX.tK T))|}})
      Filter.atTop (nhds 0)) ∧
(Programs.GenX.Lip Real.tanh ∧ Programs.GenX.Lip (fun y => 1 - Real.tanh y ^ 2) ∧
  Programs.GenX.Lip Programs.GenX.dlogistic ∧ (∃ B : ℝ, ∀ x, |1 - Real.tanh x ^ 2| ≤ B))
""",
)

def _eps0_out(eps0: str) -> str:
    """The executed output after one step in the witness of `muon_eps0_degenerate_no_limit`, from the network weights θ."""
    run = f"(Programs.GenX.Muon.muRun 0 ks id (fun _ => 1) id 0 lam {eps0} θ 1)"
    return f"Programs.GenX.netOut id {run}.2.1 {run}.1 {run}.2.2.1 ![1, 0]"


MUON_EPS0_NETWORK_LAW = Claim(
    name="muon_eps0_network_law",
    used_by=("`muon_eps0_degenerate_no_limit` for the network's own iid-Gaussian initialization: the hypothesis "
             "`0 < ε0 ∨ τ*_w > 0` of `muon_mlp_t_steps_network_law` cannot be removed there either (the same witness)"),
    statement=("The witness of `muon_eps0_degenerate_no_limit` (T = 1, μ = 0, act = id, act' = 1, η = 0, ℓ' = id, x0 = "
               "(1, 0), any ks, λ ≠ 0) under the iid NETWORK law (`netLawD 2`; initial U, W, v iid N(0, 1), executed "
               "`Muon.muRun`): at ε0 = 0 the executed output after one step has no limit in probability, and for every "
               "ε0 > 0 it tends to 0. Proof: `muon_eps0_degenerate_no_limit`'s argument (the output is odd under "
               "v ↦ −v, `netLawD_flipV`, and moves by |λ| s_ks along sign f_0) carried out directly under `netLawD 2`; "
               "`muon_eps0_degenerate_no_limit` is the same statement on the program's arrays (`matsLaw`), related by "
               "`cvP_matsLaw_iff_netLawD`."),
    terms=(),
    lean_identity=f"""
∀ (ks : ℕ) (lam : ℝ), lam ≠ 0 →
  (∀ c : ℝ, ¬ ∀ ε : ℝ, 0 < ε → Filter.Tendsto (fun n => Programs.GenX.netLawD 2 n {{θ | ε ≤ |{_eps0_out("0")} - c|}})
      Filter.atTop (nhds 0)) ∧
  (∀ ε0 : ℝ, 0 < ε0 → ∀ ε : ℝ, 0 < ε → Filter.Tendsto (fun n => Programs.GenX.netLawD 2 n {{θ | ε ≤
      |{_eps0_out("ε0")} - 0|}}) Filter.atTop (nhds 0))
""",
)

_RRUN = f"(Programs.GenX.sgdRun Ops.relu {_NS}.heav dl η θ t)"
_RTH = ("(Programs.GenX.thetaStarG (Programs.GenX.tMat T) (Programs.GenX.tTr T) (fun _ => 1) "
        f"(Programs.GenX.tPhi Ops.relu {_NS}.heav dl η T) (Programs.GenX.tPsi Ops.relu {_NS}.heav dl η T) "
        "(Programs.GenX.tK T) (Programs.GenX.outIdx T t))")

NETSOR_RELU_MLP_T_STEPS_NETWORK_LAW = Claim(
    name="netsor_relu_mlp_t_steps_network_law",
    used_by="the output limit of `netsor_relu_mlp_t_steps` for the network's own iid-Gaussian initialization",
    statement=("The output conclusion of `netsor_relu_mlp_t_steps` under the iid NETWORK law: initial U (n × 2), "
               "W (n × n), v (n) with iid N(0, 1) entries (`netLawD 2`), trained on x0 = (1, 0) by t ≤ T executed μP "
               "SGD steps with act = relu and act' = relu' = 1[· > 0] (`sgdRun`). Same hypotheses (ℓ' Lipschitz and "
               "never 0, e.g. the logistic loss; η ≠ 0). Then the output converges in probability to the limit "
               "moment f*_t (relu' is measurable, not continuous, which is all the transfer needs)."),
    terms=(),
    lean_identity=f"""
∀ (dl : ℝ → ℝ) (η : ℝ) (T : ℕ), Programs.GenX.Lip dl → (∀ f, dl f ≠ 0) → η ≠ 0 →
  ∀ t ≤ T, ∀ (ε : ℝ), 0 < ε →
    Filter.Tendsto (fun n => Programs.GenX.netLawD 2 n {{θ | ε ≤ |Programs.GenX.netOut Ops.relu {_RRUN}.2.1 {_RRUN}.1
        {_RRUN}.2.2 ![1, 0]
      - ∫ ξ, Programs.GenX.tPsi Ops.relu {_NS}.heav dl η T (Programs.GenX.outIdx T t)
          (fun c : Fin (Programs.GenX.outIdx T t) => Programs.GenX.pg {_RTH} 4 c c)
          (Programs.GenX.zG (Programs.GenX.tMat T) (Programs.GenX.tTr T) (fun _ => 1)
            (Programs.GenX.tPhi Ops.relu {_NS}.heav dl η T) (Programs.GenX.outIdx T t) {_RTH} ξ)
        ∂(Programs.stdPi (Programs.GenX.outIdx T t))|}}) Filter.atTop (nhds 0)
""",
)

_AP = "Programs.AttentionAdam.Prog"
_ANET = f"({_AP}.netRun c θ t).weights ({_AP}.attnTok c.x θ)"


def _attn_tends(obs: str, lim: str) -> str:
    """Convergence in probability under the iid attention law."""
    return (f"Filter.Tendsto (fun n => Programs.GenX.attnLawD d n {{θ | ε ≤ |{obs}\n      - {lim}|}}) "
            "Filter.atTop (nhds 0)")


ATTENTION_ADAM_NETWORK_LAW = Claim(
    name="attention_adam_network_law",
    used_by="the limits of `attention_adam_limit` and `attention_adam_avg_limit` for the network's own iid init",
    statement=("The conclusions of `attention_adam_limit` and `attention_adam_avg_limit` under the iid NETWORK "
               "law: W_Q, W_K, W_V, W_O (n × n), the embedding U (n × d; tokens H_p = Σ_c x_pc u_c, "
               "`AttentionAdam.Prog.attnTok`) and the readout v (n) independent with iid N(0, 1) entries "
               "(`GenX.attnLawD`) and zero Adam moments, trained by t ≤ T steps of the same μP Adam run "
               "(`AttentionAdam.Prog.netRun`). Same hypothesis (`Prog.Reg c`; no pivot condition). Then the outputs, "
               "scores and attention weights (t ≤ T) and attendBackP (t < T) converge in probability to their limits, "
               "and every degree-1 pseudo-Lipschitz average of the fields (`Prog.fldW`: Q, K, V, A, Y, v, and n "
               "times the backward signals for t < T) converges to its expectation over the limit rows."),
    terms=(),
    lean_identity=f"""
∀ {{S d : ℕ}} (c : {_AP}.Cfg S d) (T : ℕ), {_AP}.Reg c →
  (∀ t ≤ T,
    (∀ p, ∀ ε : ℝ, 0 < ε → {_attn_tends(f"Programs.AttnNet.nF {_ANET} p", f"{_AP}.momLim c T (.fm t p)")}) ∧
    (∀ p q, ∀ ε : ℝ, 0 < ε →
      {_attn_tends(f"Programs.AttnNet.nSc {_ANET} p q", f"{_AP}.momLim c T (.sc t p q)")}) ∧
    (∀ p q, ∀ ε : ℝ, 0 < ε → {_attn_tends(f"Programs.AttnNet.nP {_ANET} p q",
      f"Ops.causalSoftmaxRow p (fun k => {_AP}.momLim c T (.sc t p k)) q")}) ∧
    (t < T → ∀ p q, ∀ ε : ℝ, 0 < ε →
      {_attn_tends(f"Programs.AttnNet.bPm c.dl {_ANET} p q", f"{_AP}.momLim c T (.dp t p q)")})) ∧
  ∀ {{D : ℕ}} (sel : Fin D → {_AP}.Fld × ℕ × Fin S), (∀ k, (sel k).1.InRange T (sel k).2.1) →
    ∀ (f : (Fin D → ℝ) → ℝ) (L : ℝ), Limits.PseudoLipschitz f L 1 → ∀ ε : ℝ, 0 < ε →
    Filter.Tendsto (fun n => Programs.GenX.attnLawD d n {{θ | ε ≤ |(∑ i, f fun k =>
        {_AP}.fldW c ({_AP}.netRun c θ (sel k).2.1).weights ({_AP}.attnTok c.x θ) (sel k).1 (sel k).2.2 i) / n
      - ∫ ξ, f (fun k => {_AP}.fldR c (sel k).1 (sel k).2.1 (sel k).2.2 ({_AP}.uStar c T ({_AP}.Ostar c T) ξ)
        ({_AP}.zStar c T ({_AP}.Ostar c T) ξ)) ∂(Programs.stdPi ({_AP}.K S d T))|}}) Filter.atTop (nhds 0)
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
    ADAM_NET_AVG_ALL_DEGREES_NETWORK_LAW,
    NORM_MLP_ADAM_T_STEPS_NETWORK_LAW,
    NORM_MLP_ADAM_EPS0_NETWORK_LAW,
    NORM_MLP_ADAM_RELU_NETWORK_LAW,
    NORM_MLP_ADAM_RELU_EPS0_NETWORK_LAW,
    NORM_MLP_T_STEPS_NETWORK_LAW,
    NORM_MLP_TANH_NETWORK_LAW,
    ADAM_RELU_T_STEPS_NETWORK_LAW,
    BATCH_MLP_T_STEPS_NETWORK_LAW,
    BATCH_RELU_MLP_T_STEPS_NETWORK_LAW,
    BATCH_RELU_NETWORK_LAW_FRESH,
    BATCH_RELU_NETWORK_LAW_ONE_STEP,
    ADAM_BATCH_NETWORK_LAW,
    ADAM_BATCH_RELU_NETWORK_LAW,
    ADAM_BATCH_RELU_LIMIT_NETWORK_LAW,
    MUON_BATCH_NETWORK_LAW,
    MUON_MLP_T_STEPS_NETWORK_LAW,
    MUON_EPS0_NETWORK_LAW,
    NETSOR_RELU_MLP_T_STEPS_NETWORK_LAW,
    ATTENTION_ADAM_NETWORK_LAW,
)
__all__ = claim_exports(globals())
