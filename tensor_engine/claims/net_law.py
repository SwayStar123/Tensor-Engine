"""Exact network facts needed to transfer program-array limits to iid network weights."""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "NetLaw"
LEAN_IMPORTS = ("TensorEngine.Proofs.NetLaw.Defs", "TensorEngine.Proofs.Programs.General.X.MlpTDefs")
EXTRA_THEOREMS: tuple[str, ...] = ()

NETWORK_UNUSED_INPUT_COLUMN = Claim(
    name="network_unused_input_column",
    used_by=("the pending pushforward from the Tensor Program array law to the full iid network law; it permits "
             "the independently Gaussian second column of U to be integrated out"),
    statement=("Exact at every width and for arbitrary activation, derivative, loss derivative, learning rate, and "
               "weights. On the training input x0 = (1, 0), the first-layer gradient in U's second column is zero, "
               "one executed SGD step leaves that column unchanged, and replacing only that column leaves the "
               "network output unchanged. This proves the deterministic unused-column part of the network-law "
               "transfer. It is nondegenerate: every other entry of U, W, and v is arbitrary. The remaining "
               "network-law theorem requires the unproved measure-preserving pushforward identifying the program's "
               "Gaussian row sums and hidden matrix with their product Gaussian law."),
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
    used_by=("integrating the independent second input column out of the pending iid-network-law transfer at any "
             "finite SGD horizon"),
    statement=("Exact at every width and every finite number of executed SGD steps on x0 = (1, 0). Replacing the "
               "second column of U by an arbitrary vector leaves W, v, and the first column of U identical along "
               "the entire run, preserves the replacement vector in U's second column, and leaves the output "
               "identical. No regularity hypotheses are required. This is nondegenerate because U's first column, "
               "W, v, the replacement column, and the step count are arbitrary. It proves the deterministic "
               "free-column transfer; the full network-law result still requires the measure-preserving joint "
               "pushforward for the program's first two G-vars and hidden matrix."),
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

CLAIMS: tuple[Claim, ...] = (NETWORK_UNUSED_INPUT_COLUMN, NETWORK_UNUSED_INPUT_COLUMN_RUN)

__all__ = claim_exports(globals())

NETWORK_INITIAL_WEIGHTS_JOINT_LAW = Claim(
    name="network_initial_weights_joint_law",
    used_by=("the pending transport of executed-network limit theorems from their program arrays to iid network "
             "initialization"),
    statement=("Exact at every width. Three distinct blocks of the program's iid Gaussian driving array, with two "
               "blocks applied to the constant unit-norm input and the third retained as a matrix, jointly have the "
               "product law of two iid standard Gaussian vectors and an iid standard Gaussian matrix. This is a "
               "nondegenerate full product law, not a marginal or one-point witness. The theorem has no analytic "
               "hypotheses that can fail at Gaussian initialization or in training. Applying it to the first two "
               "fresh instructions and block zero of each optimizer program, and transporting the convergence event, "
               "remains open."),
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
    statement=("Exact at every width. The first two G-vars of the T-step SGD program are the row-sum Gaussian "
               "columns of fresh driving blocks 1 and 2, while its hidden matrix is block 0 by definition. "
               "Thus the concrete initial arrays used by the executed program are identified with the three "
               "coordinates in network_initial_weights_joint_law. No analytic training hypothesis is involved, "
               "and the witness is nondegenerate because all entries of three distinct iid Gaussian blocks remain "
               "free. Transporting the convergence event through Measure.map_apply remains open."),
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
    statement=("For arbitrary measurable spaces and probability measures, an exact pushforward identity makes the "
               "probability of every measurable event equal to the probability of its preimage. This is the generic "
               "Measure.map_apply step needed by all executed-network initial-law corollaries. It is exact and has "
               "no Gaussian or training hypotheses; nondegeneracy is inherited from the supplied target measure, "
               "rather than manufactured by this transport lemma. For the MLP application the remaining obligation "
               "is measurability of the finite executed-run bad event and adjoining the independent unused column."),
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
    statement=("At every finite width and step count, the event that the executed SGD network output differs from "
               "a fixed target by at least epsilon is measurable when the activation, its supplied derivative, and "
               "the loss derivative are continuous. The theorem bounds no probability by itself; it discharges the "
               "event-regularity premise of Measure.map_apply. Lipschitz hypotheses in the limit theorem imply these "
               "continuity hypotheses. The weights and target are unrestricted, so the event is not reduced to a "
               "one-point or constant-history witness."),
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
    statement=("Exact at every width. Four distinct blocks of the program driving array give two Gaussian input "
               "columns, an independent Gaussian hidden matrix, and an independent Gaussian readout column. "
               "Thus the column which is zero in the existing executed program can be adjoined with its full iid "
               "Gaussian law. There are no training hypotheses to fail, and the witness is the nondegenerate full "
               "product Gaussian law. The optimizer-specific convergence corollaries remain to be transported."),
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
    statement=("The executed two-layer MLP, initialized with iid N(0,1) entries in both columns of U, W, and v "
               "under Programs.GenX.netLaw and trained by the same finite-width SGD steps as the program, converges "
               "in probability at every t <= T to exactly the program theorem's Gaussian limit moment. The "
               "hypotheses are unchanged: act, dact, and dl are Lipschitz and dact is bounded; these conditions may "
               "fail for supplied derivatives or losses in real training, but Gaussian initialization itself adds "
               "no hypothesis. The witness is nondegenerate because every network entry has an independent full "
               "standard Gaussian law and the theorem covers every positive error threshold, not a constant or "
               "one-point history."),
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

CLAIMS = CLAIMS + (
    NETWORK_INITIAL_WEIGHTS_JOINT_LAW,
    NETWORK_PROGRAM_INITIAL_COLUMNS,
    NETWORK_LAW_EVENT_TRANSPORT,
    NETWORK_SGD_BAD_EVENT_MEASURABLE,
    NETWORK_INITIAL_WEIGHTS_WITH_UNUSED_COLUMN,
    NETSOR_MLP_T_STEPS_NETWORK_LAW,
)
__all__ = claim_exports(globals())
