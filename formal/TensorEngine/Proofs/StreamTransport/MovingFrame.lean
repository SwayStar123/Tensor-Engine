/- Init-transport item 1 of `docs/research/normalized_stream.md` (moving frame), the parts that do not need the
   block law: the frame change of an interval product and its norm, the scalar mean of a reflection-invariant random
   operator (Schur), and Doob over intervals (item 2) for the transports themselves once the frame maps are
   independent. -/
import TensorEngine.Proofs.StreamTransport.IndepProduct
import Mathlib.Analysis.InnerProductSpace.Adjoint
import Mathlib.Analysis.InnerProductSpace.Projection.Reflection
import Mathlib.LinearAlgebra.Center
import Mathlib.Probability.IdentDistrib

open MeasureTheory ProbabilityTheory ContinuousLinearMap

namespace TensorEngine.StreamTransport

variable {V E : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V] [CompleteSpace V]
  [NormedAddCommGroup E] [InnerProductSpace ℝ E] [CompleteSpace E]

/-- The block maps in the moving frame, `Ã_j = Q_(j+1)^† A_j Q_j`, for frames `Q_j : V → E` (in the shipped
probe `V = e_1^⊥` and `Q_j` the frame's last `n - 1` columns, an isometry onto `h_j^⊥`). -/
noncomputable def frameMap (A : ℕ → E →L[ℝ] E) (Q : ℕ → V →L[ℝ] E) (j : ℕ) : V →L[ℝ] V :=
  adjoint (Q (j + 1)) ∘L A j ∘L Q j

/-- An isometry (`Q^† Q = 1`) has norm at most `1`. -/
lemma norm_le_one_of_isometry {Q : V →L[ℝ] E} (hQ : adjoint Q ∘L Q = 1) : ‖Q‖ ≤ 1 :=
  opNorm_le_bound _ zero_le_one fun x => by rw [(Q.norm_map_iff_adjoint_comp_self.2 hQ) x, one_mul]

/-- So does its adjoint. -/
lemma norm_adjoint_le_one_of_isometry {Q : V →L[ℝ] E} (hQ : adjoint Q ∘L Q = 1) : ‖adjoint Q‖ ≤ 1 := by
  rw [LinearIsometryEquiv.norm_map]
  exact norm_le_one_of_isometry hQ

variable {A : ℕ → E →L[ℝ] E} {Q : ℕ → V →L[ℝ] E}

/-- Telescoping of the frames: `S_k = A_(l+k-1)...A_l Q_l` stays in the range of `Q_(l+k)`, and the frame product is
`Ã_(l+k-1)...Ã_l = Q_(l+k)^† S_k`. -/
lemma seg_frameMap_aux (hQ : ∀ j, adjoint (Q j) ∘L Q j = 1)
    (hAQ : ∀ j, Q (j + 1) ∘L adjoint (Q (j + 1)) ∘L A j ∘L Q j = A j ∘L Q j) (l k : ℕ) :
    Q (l + k) ∘L adjoint (Q (l + k)) ∘L (seg A l k ∘L Q l) = seg A l k ∘L Q l ∧
      seg (frameMap A Q) l k = adjoint (Q (l + k)) ∘L seg A l k ∘L Q l := by
  have hQx : ∀ j x, adjoint (Q j) (Q j x) = x := fun j x => by simpa using congrArg (· x) (hQ j)
  induction k with
  | zero => exact ⟨by ext x; simp [hQx], by ext x; simp [hQx]⟩
  | succ k ih =>
    have hS : ∀ x, seg A l k (Q l x) = Q (l + k) (adjoint (Q (l + k)) (seg A l k (Q l x))) := fun x => by
      simpa using (congrArg (· x) ih.1).symm
    have hA : ∀ x, Q (l + k + 1) (adjoint (Q (l + k + 1)) (A (l + k) (seg A l k (Q l x)))) =
        A (l + k) (seg A l k (Q l x)) := fun x => by
      rw [hS x]
      simpa using congrArg (· (adjoint (Q (l + k)) (seg A l k (Q l x)))) (hAQ (l + k))
    refine ⟨?_, ?_⟩
    · ext x
      simpa [seg_succ, ← add_assoc] using hA x
    · ext x
      simp only [seg_succ, ih.2, mul_def, comp_apply, frameMap, ← add_assoc]
      rw [← hS x]

/-- **Frame change (init-transport item 1).** For isometries `Q_j : V → E` and maps `A_j` taking the range of `Q_j`
into that of `Q_(j+1)`, the frame maps `Ã_j = Q_(j+1)^† A_j Q_j` satisfy `‖Ã_(l+k-1)...Ã_l‖ = ‖A_(l+k-1)...A_l Q_l‖`,
the norm of the interval transport on the range of `Q_l` (via the telescoping `seg_frameMap_aux`). -/
theorem norm_seg_frameMap (hQ : ∀ j, adjoint (Q j) ∘L Q j = 1)
    (hAQ : ∀ j, Q (j + 1) ∘L adjoint (Q (j + 1)) ∘L A j ∘L Q j = A j ∘L Q j) (l k : ℕ) :
    ‖seg (frameMap A Q) l k‖ = ‖seg A l k ∘L Q l‖ := by
  obtain ⟨hrange, hseg⟩ := seg_frameMap_aux hQ hAQ l k
  set X := seg A l k ∘L Q l
  have hQn := norm_le_one_of_isometry (hQ (l + k))
  have hQa := norm_adjoint_le_one_of_isometry (hQ (l + k))
  rw [hseg]
  refine le_antisymm ((opNorm_comp_le _ _).trans (by nlinarith [norm_nonneg X])) ?_
  calc ‖X‖ = ‖Q (l + k) ∘L (adjoint (Q (l + k)) ∘L X)‖ := by rw [hrange]
    _ ≤ ‖Q (l + k)‖ * ‖adjoint (Q (l + k)) ∘L X‖ := opNorm_comp_le _ _
    _ ≤ ‖adjoint (Q (l + k)) ∘L X‖ := by nlinarith [norm_nonneg (adjoint (Q (l + k)) ∘L X)]

/-- If moreover each `A_j` vanishes off the range of `Q_j` (`A_j Q_j Q_j^† = A_j`, as the shipped tangent maps
`P_(h_(j+1)) J_j P_(h_j)` do), the frame product carries the full operator norm of every nonempty interval. -/
theorem norm_seg_frameMap_eq (hQ : ∀ j, adjoint (Q j) ∘L Q j = 1)
    (hAQ : ∀ j, Q (j + 1) ∘L adjoint (Q (j + 1)) ∘L A j ∘L Q j = A j ∘L Q j)
    (hAP : ∀ j, A j ∘L Q j ∘L adjoint (Q j) = A j) (l : ℕ) {k : ℕ} (hk : 0 < k) :
    ‖seg (frameMap A Q) l k‖ = ‖seg A l k‖ := by
  obtain ⟨b, rfl⟩ := Nat.exists_eq_add_of_lt hk
  rw [norm_seg_frameMap hQ hAQ, Nat.zero_add, Nat.add_comm b 1]
  have hT : seg A l (1 + b) ∘L Q l ∘L adjoint (Q l) = seg A l (1 + b) := by
    rw [seg_add, seg_succ, seg_zero, mul_one, Nat.add_zero, mul_def]
    ext x
    simpa using congrArg (fun S => seg A (l + 1) b (S x)) (hAP l)
  set T := seg A l (1 + b)
  have hQn := norm_le_one_of_isometry (hQ l)
  have hQa := norm_adjoint_le_one_of_isometry (hQ l)
  refine le_antisymm ((opNorm_comp_le _ _).trans (by nlinarith [norm_nonneg T])) ?_
  calc ‖T‖ = ‖(T ∘L Q l) ∘L adjoint (Q l)‖ := by rw [comp_assoc, hT]
    _ ≤ ‖T ∘L Q l‖ * ‖adjoint (Q l)‖ := opNorm_comp_le _ _
    _ ≤ ‖T ∘L Q l‖ := by nlinarith [norm_nonneg (T ∘L Q l)]

omit [CompleteSpace V] in
/-- An operator commuting with the reflection through every line is a scalar. -/
lemma exists_eq_smul_one_of_commute_reflection {M : V →L[ℝ] V}
    (h : ∀ v x, M ((ℝ ∙ v).reflection x) = (ℝ ∙ v).reflection (M x)) : ∃ c : ℝ, M = c • 1 := by
  obtain ⟨c, hc⟩ := (M : V →ₗ[ℝ] V).exists_eq_smul_id_of_forall_notLinearIndependent fun v => by
    obtain ⟨a, ha⟩ := Submodule.mem_span_singleton.1 ((Submodule.reflection_eq_self_iff (M v)).1 (by
      rw [← h, Submodule.reflection_mem_subspace_eq_self (Submodule.mem_span_singleton_self v)]))
    rw [LinearIndependent.pair_iff]
    push Not
    exact ⟨a, -1, by simp [ha], by norm_num⟩
  exact ⟨c, ContinuousLinearMap.coe_injective (by simpa using hc)⟩

omit [CompleteSpace V] in
/-- **Scalar mean (Schur, init-transport item 1).** A random operator on a real inner-product space whose law is
invariant under conjugation by the reflection through every line (orthogonal maps, so in particular under conjugation
by all of `O(V)`) has mean `c 1`. No integrability needed (a non-integrable one has mean `0`). -/
theorem exists_integral_eq_smul_one_of_reflection {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}
    [MeasurableSpace (V →L[ℝ] V)] [BorelSpace (V →L[ℝ] V)] {B : Ω → V →L[ℝ] V}
    (h : ∀ v : V, IdentDistrib B (fun ω => ((ℝ ∙ v).reflection : V →L[ℝ] V) ∘L B ω ∘L
      ((ℝ ∙ v).reflection : V →L[ℝ] V)) μ μ) :
    ∃ c : ℝ, ∫ ω, B ω ∂μ = c • 1 := by
  refine exists_eq_smul_one_of_commute_reflection fun v x => ?_
  set ρ := ((ℝ ∙ v).reflection).toContinuousLinearEquiv
  have hconj : ∫ ω, B ω ∂μ = ρ.arrowCongr ρ (∫ ω, B ω ∂μ) := by
    rw [← ContinuousLinearEquiv.integral_comp_comm, (h v).integral_eq]
    congr 1
  conv_lhs => rw [hconj]
  simp [ρ, Submodule.reflection_symm, Submodule.reflection_reflection]

/-- **Doob over intervals for the transports (init-transport items 1 and 2).** Random frames and maps as in
`norm_seg_frameMap`; if the frame maps `Ã_j` are independent, integrable and identically distributed, and the law of
`Ã_0` is invariant under conjugation by line reflections, then `E Ã_j = λ 1` for one `λ`, and if `λ ≠ 0`, for every
`p > 1`, the interval transports `T_(m<-l)` on the range of `Q_l` satisfy
`E sup_(l<=m<=L) (|λ|^-(m-l) ‖T_(m<-l) Q_l‖)^p <= (p/(p-1))^(2p) E (|λ|^-L ‖T_(L<-0) Q_0‖)^p`. The probabilistic
hypotheses on the `Ã_j` hold on an equivariant block model (`lintegral_sup_interval_block_transport_le`). -/
theorem lintegral_sup_interval_transport_le {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]
    [MeasurableSpace (V →L[ℝ] V)] [BorelSpace (V →L[ℝ] V)] [SecondCountableTopology (V →L[ℝ] V)]
    {A : ℕ → Ω → E →L[ℝ] E} {Q : ℕ → Ω → V →L[ℝ] E} (hQ : ∀ j ω, adjoint (Q j ω) ∘L Q j ω = 1)
    (hAQ : ∀ j ω, Q (j + 1) ω ∘L adjoint (Q (j + 1) ω) ∘L A j ω ∘L Q j ω = A j ω ∘L Q j ω)
    (hm : ∀ j, Measurable fun ω => frameMap (A · ω) (Q · ω) j)
    (hind : iIndepFun (fun j ω => frameMap (A · ω) (Q · ω) j) μ)
    (hint : Integrable (fun ω => frameMap (A · ω) (Q · ω) 0) μ)
    (hid : ∀ j, IdentDistrib (fun ω => frameMap (A · ω) (Q · ω) j) (fun ω => frameMap (A · ω) (Q · ω) 0) μ μ)
    (hrefl : ∀ v : V, IdentDistrib (fun ω => frameMap (A · ω) (Q · ω) 0) (fun ω =>
      ((ℝ ∙ v).reflection : V →L[ℝ] V) ∘L frameMap (A · ω) (Q · ω) 0 ∘L ((ℝ ∙ v).reflection : V →L[ℝ] V)) μ μ) :
    ∃ lam : ℝ, (∀ j, ∫ ω, frameMap (A · ω) (Q · ω) j ∂μ = lam • 1) ∧ (lam ≠ 0 → ∀ p : ℝ, 1 < p → ∀ L : ℕ,
      ∫⁻ ω, ⨆ l, ⨆ m, ⨆ (_ : l ≤ m ∧ m ≤ L),
        ENNReal.ofReal (((|lam| ^ (m - l))⁻¹ * ‖seg (A · ω) l (m - l) ∘L Q l ω‖) ^ p) ∂μ ≤
      ENNReal.ofReal ((p / (p - 1)) ^ (2 * p)) *
        ∫⁻ ω, ENNReal.ofReal (((|lam| ^ L)⁻¹ * ‖seg (A · ω) 0 L ∘L Q 0 ω‖) ^ p) ∂μ) := by
  obtain ⟨lam, hlam⟩ := exists_integral_eq_smul_one_of_reflection hrefl
  have hmean : ∀ j, ∫ ω, frameMap (A · ω) (Q · ω) j ∂μ = lam • 1 := fun j => (hid j).integral_eq.trans hlam
  refine ⟨lam, hmean, fun hne p hp L => ?_⟩
  have hg : ∀ l m ω, gnorm (fun j ω => frameMap (A · ω) (Q · ω) j) lam l m ω =
      (|lam| ^ (m - l))⁻¹ * ‖seg (A · ω) l (m - l) ∘L Q l ω‖ := fun l m ω => by
    rw [gnorm, wprod, norm_seg_frameMap (hQ · ω) (hAQ · ω)]
  have hg0 : ∀ ω, gnorm (fun j ω => frameMap (A · ω) (Q · ω) j) lam 0 L ω =
      (|lam| ^ L)⁻¹ * ‖seg (A · ω) 0 L ∘L Q 0 ω‖ := fun ω => by simpa using hg 0 L ω
  simp_rw [← hg0, ← hg]
  exact lintegral_sup_interval_rpow_le_of_iIndep hm hind (fun j => (hid j).integrable_iff.2 hint) hne hmean hp L

end TensorEngine.StreamTransport
