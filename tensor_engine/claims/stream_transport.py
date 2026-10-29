"""Normalised-stream transport research steps behind the stated assumption `NORMALIZED_STREAM_TRANSPORT`
(`docs/research/hdepth_one_step.md`): the perturbation expansion of a trained product of tangent maps, the summation by
parts of the frame-rotation term, Doob over intervals (init-suffix item 2) for independent products, and the moving
frame (item 1) that supplies its hypotheses on an equivariant block model. Nothing in the engine reads them: they
verify research steps toward the assumption, not a rule.

Lean: statements generated into `formal/TensorEngine/Generated/StreamTransport.lean`; proofs in
`formal/TensorEngine/Proofs/StreamTransport.lean` from
`Proofs/StreamTransport/{Insertion,Doob,IndepProduct,MovingFrame,FrameLaw,BlockFrame}.lean`."""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "StreamTransport"
LEAN_IMPORTS = ("TensorEngine.Proofs.StreamTransport.BlockFrame",)
LEAN_OPENS = ("MeasureTheory",)
EXTRA_THEOREMS: tuple[str, ...] = (
    "StreamTransport.seg_add_eq_sum_powerset", "StreamTransport.norm_insertion_part_le",
    "StreamTransport.norm_seg_add_le_exp", "StreamTransport.norm_seg_add_interval_le",
    "StreamTransport.lintegral_runMax_rpow_le", "StreamTransport.lintegral_sup_interval_rpow_le",
    "StreamTransport.lintegral_sup_interval_transport_le", "StreamTransport.iIndepFun_reframe",
)

STREAM_TRANSPORT_PERTURBATION = Claim(
    name="stream_transport_perturbation",
    used_by="research toward NORMALIZED_STREAM_TRANSPORT (hdepth_one_step.md, Perturbation reduction)",
    statement=("In any normed ring, if every contiguous product of A_0, ..., A_(L-1), including the empty one, has "
               "norm at most K, the ordered product of the A_j + E_j has norm at most K + sum_(r>=1) B_r, B_r the "
               "norm of its r-insertion part, and at most K prod_j (1 + K ||E_j||). No hypothesis on the E_j."),
    terms=(),
    lean_identity="""
∀ {R : Type} [NormedRing R] (A E : ℕ → R) (L : ℕ) (K : ℝ),
  (∀ l k, l + k ≤ L → ‖StreamTransport.seg A l k‖ ≤ K) →
  ‖StreamTransport.seg (A + E) 0 L‖ ≤
      K + ∑ r ∈ Finset.range L,
        ‖∑ S ∈ (Finset.range L).powersetCard (r + 1), StreamTransport.seg (StreamTransport.pick A E S) 0 L‖ ∧
    ‖StreamTransport.seg (A + E) 0 L‖ ≤ K * ∏ j ∈ Finset.range L, (1 + K * ‖E j‖)
""",
)

STREAM_TRANSPORT_ROTATION_SUMMATION = Claim(
    name="stream_transport_rotation_summation",
    used_by="research toward NORMALIZED_STREAM_TRANSPORT (hdepth_one_step.md, Trained weighted-insertion lemma)",
    statement=("In any ring, for L = n + 1 blocks with suffix products A_(>j), prefix products A_(<j) and "
               "D_j = A_j - 1: sum_(j<L) A_(>j)(W_j - W_(j+1))A_(<j) = A_(>0) W_0 - W_L A_(<L-1) - "
               "sum_(j<L-1) A_(>j+1)(D_(j+1) W_(j+1) - W_(j+1) D_j)A_(<j). Exact, for arbitrary A and W."),
    terms=(),
    lean_identity="""
∀ {R : Type} [Ring R] (A W : ℕ → R) (n : ℕ),
  ∑ j ∈ Finset.range (n + 1), StreamTransport.seg A (j + 1) (n - j) * (W j - W (j + 1)) * StreamTransport.seg A 0 j =
    StreamTransport.seg A 1 n * W 0 - W (n + 1) * StreamTransport.seg A 0 n -
      ∑ j ∈ Finset.range n, StreamTransport.seg A (j + 2) (n - 1 - j) *
        ((A (j + 1) - 1) * W (j + 1) - W (j + 1) * (A j - 1)) * StreamTransport.seg A 0 j
""",
)

STREAM_TRANSPORT_DOOB_INTERVALS = Claim(
    name="stream_transport_doob_intervals",
    used_by="research toward NORMALIZED_STREAM_TRANSPORT (hdepth_one_step.md, Init suffix bound item 2)",
    statement=("For independent integrable random elements A_j of a second-countable Banach algebra with its Borel "
               "sigma-algebra, E A_j = lam 1, lam != 0, and g(l,m) = |lam|^-(m-l) ||A_(m-1)...A_l||: "
               "for every real p > 1, E sup_(l<=m<=L) g(l,m)^p <= (p/(p-1))^(2p) E g(0,L)^p (Doob over intervals). "
               "On an equivariant block model, item 1 (stream_transport_moving_frame) supplies them."),
    terms=(),
    lean_identity="""
∀ {Ω R : Type} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ] [NormedRing R] [NormedAlgebra ℝ R]
  [CompleteSpace R] [MeasurableSpace R] [BorelSpace R] [SecondCountableTopology R] (A : ℕ → Ω → R) (lam : ℝ),
  (∀ j, Measurable (A j)) → ProbabilityTheory.iIndepFun A μ → (∀ j, Integrable (A j) μ) → lam ≠ 0 →
  (∀ j, ∫ ω, A j ω ∂μ = lam • (1 : R)) → ∀ (p : ℝ), 1 < p → ∀ L : ℕ,
  ∫⁻ ω, ⨆ l, ⨆ m, ⨆ (_ : l ≤ m ∧ m ≤ L), ENNReal.ofReal (StreamTransport.gnorm A lam l m ω ^ p) ∂μ ≤
    ENNReal.ofReal ((p / (p - 1)) ^ (2 * p)) * ∫⁻ ω, ENNReal.ofReal (StreamTransport.gnorm A lam 0 L ω ^ p) ∂μ
""",
)

STREAM_TRANSPORT_FRAME_CHANGE = Claim(
    name="stream_transport_frame_change",
    used_by="research toward NORMALIZED_STREAM_TRANSPORT (hdepth_one_step.md, Init suffix bound item 1)",
    statement=("For isometries Q_j : V -> E (Q_j^T Q_j = 1) and maps A_j taking the range of Q_j into that of "
               "Q_(j+1), the frame maps Ã_j = Q_(j+1)^T A_j Q_j satisfy ||Ã_(l+k-1)...Ã_l|| = "
               "||A_(l+k-1)...A_l Q_l|| for all l, k; if moreover A_j Q_j Q_j^T = A_j, then "
               "||Ã_(l+k-1)...Ã_l|| = ||A_(l+k-1)...A_l|| for k >= 1. Deterministic."),
    terms=(),
    lean_identity="""
∀ {V E : Type} [NormedAddCommGroup V] [InnerProductSpace ℝ V] [CompleteSpace V] [NormedAddCommGroup E]
  [InnerProductSpace ℝ E] [CompleteSpace E] (A : ℕ → E →L[ℝ] E) (Q : ℕ → V →L[ℝ] E),
  (∀ j, ContinuousLinearMap.adjoint (Q j) ∘L Q j = 1) →
  (∀ j, Q (j + 1) ∘L ContinuousLinearMap.adjoint (Q (j + 1)) ∘L A j ∘L Q j = A j ∘L Q j) →
  (∀ l k, ‖StreamTransport.seg (StreamTransport.frameMap A Q) l k‖ = ‖StreamTransport.seg A l k ∘L Q l‖) ∧
    ((∀ j, A j ∘L Q j ∘L ContinuousLinearMap.adjoint (Q j) = A j) →
      ∀ l k, 0 < k → ‖StreamTransport.seg (StreamTransport.frameMap A Q) l k‖ = ‖StreamTransport.seg A l k‖)
""",
)

STREAM_TRANSPORT_SCALAR_MEAN = Claim(
    name="stream_transport_scalar_mean",
    used_by="research toward NORMALIZED_STREAM_TRANSPORT (hdepth_one_step.md, Init suffix bound item 1)",
    statement=("A random operator on a real inner-product space whose law is invariant under conjugation by the "
               "reflection through every line (orthogonal maps, so in particular by all of O(V)) has mean c 1 "
               "(Schur). No integrability hypothesis (a non-integrable one has mean 0)."),
    terms=(),
    lean_identity="""
∀ {Ω V : Type} [MeasurableSpace Ω] (μ : Measure Ω) [NormedAddCommGroup V] [InnerProductSpace ℝ V]
  [MeasurableSpace (V →L[ℝ] V)] [BorelSpace (V →L[ℝ] V)] (B : Ω → V →L[ℝ] V),
  (∀ v : V, ProbabilityTheory.IdentDistrib B
    (fun ω => ((ℝ ∙ v).reflection : V →L[ℝ] V) ∘L B ω ∘L ((ℝ ∙ v).reflection : V →L[ℝ] V)) μ μ) →
  ∃ c : ℝ, ∫ ω, B ω ∂μ = c • (1 : V →L[ℝ] V)
""",
)

STREAM_TRANSPORT_MOVING_FRAME = Claim(
    name="stream_transport_moving_frame",
    used_by="research toward NORMALIZED_STREAM_TRANSPORT (hdepth_one_step.md, Init suffix bound items 1 and 2)",
    statement=("Equivariant block model: weights W_j i.i.d. with an O(E)-invariant law; block map F, tangent map J "
               "(h ⊥ x implies F h w ⊥ J h w x) and frame rotation R (orthogonal, R h (F h w) h = F h w on the "
               "sphere ||h|| = ||r e||, r != 0, so F preserves that sphere: the shipped stream only at stream "
               "eps = 0, with R extended to antipodal pairs) all O(E)-equivariant; h_(j+1) = F h_j W_j, O_(j+1) = "
               "R(h_j, h_(j+1)) O_j from an orthogonal O_0 with O_0^T h_0 = r e; Q_j = O_j iota, iota an isometry "
               "of V onto e^⊥; J(r e, W_0) integrable; measurable maps, second-countable Borel operator spaces. "
               "Then the frame maps Ã_j = Q_(j+1)^T A_j Q_j (A_j = J h_j W_j) have one mean lam 1, and if "
               "lam != 0, for every real p > 1, E sup_(l<=m<=L) (|lam|^-(m-l) ||A_(m-1)...A_l Q_l||)^p <= "
               "(p/(p-1))^(2p) E (|lam|^-L ||A_(L-1)...A_0 Q_0||)^p."),
    terms=(),
    lean_identity="""
∀ {E V W Ω : Type} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [CompleteSpace E] [NormedAddCommGroup V]
  [InnerProductSpace ℝ V] [CompleteSpace V] [MeasurableSpace W] [MeasurableSpace E] [MeasurableSpace (E →L[ℝ] E)]
  [BorelSpace (E →L[ℝ] E)] [SecondCountableTopology (E →L[ℝ] E)] [MeasurableSpace (V →L[ℝ] V)]
  [BorelSpace (V →L[ℝ] V)] [SecondCountableTopology (V →L[ℝ] V)] [MeasurableSpace Ω] (μ : Measure Ω)
  [IsProbabilityMeasure μ] (act : (E →L[ℝ] E) → W → W) (F : E → W → E) (J : E → W → E →L[ℝ] E)
  (R : E → E → E →L[ℝ] E) (e : E) (ι : V →L[ℝ] E) (r : ℝ) (Wt : ℕ → Ω → W) (h0 : E) (O0 : E →L[ℝ] E),
  ContinuousLinearMap.adjoint ι ∘L ι = 1 → (∀ x, inner ℝ e (ι x) = 0) →
  (∀ y, inner ℝ e y = 0 → ι (ContinuousLinearMap.adjoint ι y) = y) →
  (∀ U ∈ unitary (E →L[ℝ] E), ∀ h w, F (U h) (act U w) = U (F h w)) →
  (∀ U ∈ unitary (E →L[ℝ] E), ∀ h w, J (U h) (act U w) = U * J h w * star U) →
  (∀ U ∈ unitary (E →L[ℝ] E), ∀ h h', R (U h) (U h') = U * R h h' * star U) →
  (∀ h h', R h h' ∈ unitary (E →L[ℝ] E)) → r ≠ 0 →
  (∀ h w, ‖h‖ = ‖r • e‖ → R h (F h w) h = F h w) →
  (∀ h w x, inner ℝ h x = 0 → inner ℝ (F h w) (J h w x) = 0) →
  Measurable (Function.uncurry act) → Measurable (Function.uncurry F) → Measurable (Function.uncurry J) →
  Measurable (Function.uncurry R) →
  (∀ j, Measurable (Wt j)) → ProbabilityTheory.iIndepFun Wt μ →
  (∀ j, ProbabilityTheory.IdentDistrib (Wt j) (Wt 0) μ μ) →
  (∀ U ∈ unitary (E →L[ℝ] E), (μ.map (Wt 0)).map (act U) = μ.map (Wt 0)) →
  Integrable (fun ω => J (r • e) (Wt 0 ω)) μ →
  O0 ∈ unitary (E →L[ℝ] E) → star O0 h0 = r • e →
  ∃ lam : ℝ, (∀ j, ∫ ω, StreamTransport.frameMap (fun i => J (StreamTransport.blockState F R h0 O0 Wt i ω).1 (Wt i ω))
      (fun i => (StreamTransport.blockState F R h0 O0 Wt i ω).2 ∘L ι) j ∂μ = lam • (1 : V →L[ℝ] V)) ∧
    (lam ≠ 0 → ∀ p : ℝ, 1 < p → ∀ L : ℕ,
      ∫⁻ ω, ⨆ l, ⨆ m, ⨆ (_ : l ≤ m ∧ m ≤ L), ENNReal.ofReal (((|lam| ^ (m - l))⁻¹ *
        ‖StreamTransport.seg (fun i => J (StreamTransport.blockState F R h0 O0 Wt i ω).1 (Wt i ω)) l (m - l) ∘L
          ((StreamTransport.blockState F R h0 O0 Wt l ω).2 ∘L ι)‖) ^ p) ∂μ ≤
      ENNReal.ofReal ((p / (p - 1)) ^ (2 * p)) * ∫⁻ ω, ENNReal.ofReal (((|lam| ^ L)⁻¹ *
        ‖StreamTransport.seg (fun i => J (StreamTransport.blockState F R h0 O0 Wt i ω).1 (Wt i ω)) 0 L ∘L
          ((StreamTransport.blockState F R h0 O0 Wt 0 ω).2 ∘L ι)‖) ^ p) ∂μ)
""",
)

CLAIMS = (STREAM_TRANSPORT_PERTURBATION, STREAM_TRANSPORT_ROTATION_SUMMATION, STREAM_TRANSPORT_DOOB_INTERVALS,
          STREAM_TRANSPORT_FRAME_CHANGE, STREAM_TRANSPORT_SCALAR_MEAN, STREAM_TRANSPORT_MOVING_FRAME)

__all__ = claim_exports(globals())
