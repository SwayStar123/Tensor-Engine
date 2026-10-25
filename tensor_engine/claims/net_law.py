"""Exact network facts needed to transfer program-array limits to iid network weights."""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "NetLaw"
LEAN_IMPORTS = ("TensorEngine.Proofs.NetLaw.Defs", "TensorEngine.Proofs.Programs.General.X.MlpTDefs")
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
               "dact, and dl are continuous. These hypotheses can fail for supplied derivatives or losses; weights "
               "and the target remain unrestricted, so the event is not a one-point witness."),
    terms=(),
    lean_identity="""
∀ (act dact dl : ℝ → ℝ), Continuous act → Continuous dact → Continuous dl →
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
)
__all__ = claim_exports(globals())
