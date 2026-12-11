import TensorEngine.Proofs.Gaussian.AdaptiveQueries.Blocks
import TensorEngine.Proofs.Gaussian.AdaptiveQueries.Sandwich
import Mathlib.Data.Fintype.Sum

open MeasureTheory ProbabilityTheory
open TensorEngine.Programs (stdG)
open scoped Matrix ProbabilityTheory

noncomputable section

namespace TensorEngine.Gaussian.AdaptiveQueries

variable {M N X : Type*} [Fintype M] [Fintype N] [DecidableEq M] [DecidableEq N]
  [MeasurableSpace X]

/-- A block contains a product in one orientation and zeros in the other. -/
abbrev matrixWidth (M N : Type*) [Fintype M] [Fintype N] := Fintype.card (M ⊕ N)

/-- The orientation and both candidate inputs depend only on the mark and past answers. -/
structure MatrixQueries (M N X : Type*) [Fintype M] [Fintype N] [MeasurableSpace X] where
  forward : (k : ℕ) → X × (Fin (k * matrixWidth M N) → ℝ) → Prop
  measurable_forward : ∀ k, MeasurableSet {z | forward k z}
  rightInput : (k : ℕ) → X × (Fin (k * matrixWidth M N) → ℝ) → N → ℝ
  leftInput : (k : ℕ) → X × (Fin (k * matrixWidth M N) → ℝ) → M → ℝ
  measurable_rightInput : ∀ k, Measurable (rightInput k)
  measurable_leftInput : ∀ k, Measurable (leftInput k)

namespace MatrixQueries

variable (q : MatrixQueries M N X)

open Classical in
/-- Input to the forward product, set to zero at transpose steps. -/
def u (k : ℕ) (h : X × (Fin (k * matrixWidth M N) → ℝ)) : N → ℝ :=
  if q.forward k h then q.rightInput k h else 0

open Classical in
/-- Input to the transpose product, set to zero at forward steps. -/
def v (k : ℕ) (h : X × (Fin (k * matrixWidth M N) → ℝ)) : M → ℝ :=
  if q.forward k h then 0 else q.leftInput k h

omit [DecidableEq M] [DecidableEq N] in
lemma measurable_u (k : ℕ) : Measurable (q.u k) :=
  Measurable.ite (q.measurable_forward k) (q.measurable_rightInput k) measurable_const

omit [DecidableEq M] [DecidableEq N] in
lemma measurable_v (k : ℕ) : Measurable (q.v k) :=
  Measurable.ite (q.measurable_forward k) measurable_const (q.measurable_leftInput k)

private def entryCoeff (k : ℕ) (h : X × (Fin (k * matrixWidth M N) → ℝ)) :
    M ⊕ N → M × N → ℝ
  | .inl i => fun p => if p.1 = i then q.u k h p.2 else 0
  | .inr j => fun p => if p.2 = j then q.v k h p.1 else 0

private lemma entryCoeff_dot (k : ℕ) (h : X × (Fin (k * matrixWidth M N) → ℝ))
    (z : M × N → ℝ) (j : M ⊕ N) :
    dotProduct (q.entryCoeff k h j) z =
      Sum.elim ((ofFlat z).mulVec (q.u k h)) ((ofFlat z).transpose.mulVec (q.v k h)) j := by
  cases j with
  | inl i =>
    simp [dotProduct, Fintype.sum_prod_type, entryCoeff, Matrix.mulVec, ofFlat,
      mul_comm]
  | inr j =>
    simp [dotProduct, Fintype.sum_prod_type_right, entryCoeff, Matrix.mulVec, ofFlat,
      mul_comm]

private def blocks : BlockQueries (M × N) X (matrixWidth M N) where
  coeff k h j := q.entryCoeff k h ((Fintype.equivFin (M ⊕ N)).symm j)
  measurable_coeff k j := by
    generalize (Fintype.equivFin (M ⊕ N)).symm j = a
    refine measurable_pi_iff.2 fun p => ?_
    cases a with
    | inl i =>
      by_cases h : p.1 = i
      · simp only [entryCoeff, ite_eq_left h]
        exact (measurable_pi_apply _).comp (q.measurable_u k)
      · simp only [entryCoeff, ite_eq_right h]
        exact measurable_const
    | inr j =>
      by_cases h : p.2 = j
      · simp only [entryCoeff, ite_eq_left h]
        exact (measurable_pi_apply _).comp (q.measurable_v k)
      · simp only [entryCoeff, ite_eq_right h]
        exact measurable_const

/-- Earlier blocks are precisely the corresponding prefix of the transcript. -/
def past {k : ℕ} (s : Fin (k * matrixWidth M N) → ℝ) (i : Fin k) :
    Fin (i.val * matrixWidth M N) → ℝ :=
  s ∘ Fin.castLE (Nat.mul_le_mul_right _ i.isLt.le)

def transcript (x : X) (k : ℕ) (W : Matrix M N ℝ) : Fin (k * matrixWidth M N) → ℝ :=
  observe q.blocks.scalar x (fun p => W p.1 p.2) (k * matrixWidth M N)

lemma measurable_transcript (x : X) (k : ℕ) : Measurable (q.transcript x k) :=
  (measurable_observe q.blocks.scalar _).comp
    (measurable_const.prodMk (measurable_pi_iff.2 fun _ => measurable_id.eval_matrix))

/-- Each block consists of the requested product, padded with zeros in the inactive orientation. -/
lemma transcript_apply (x : X) (k : ℕ) (W : Matrix M N ℝ) (i : Fin k) (j : M ⊕ N) :
    let s := q.transcript x k W
    let h := (x, past s i)
    s (finProdFinEquiv (i, Fintype.equivFin (M ⊕ N) j)) =
      Sum.elim (W.mulVec (q.u i h)) (W.transpose.mulVec (q.v i h)) j := by
  let z : M × N → ℝ := fun p => W p.1 p.2
  let e := Fintype.equivFin (M ⊕ N)
  have hp : observe q.blocks.scalar x z (i * matrixWidth M N) =
      past (q.transcript x k W) i :=
    (observe_prefix q.blocks.scalar x z (Nat.mul_le_mul_right _ i.isLt.le)).symm
  change observe q.blocks.scalar x z (k * matrixWidth M N) (finProdFinEquiv (i, e j)) = _
  calc
    _ = dotProduct (q.blocks.coeff i (x, observe q.blocks.scalar x z (i * matrixWidth M N)) (e j)) z :=
      q.blocks.observe_coord x z i (e j)
    _ = _ := by
      rw [hp]
      have h := q.entryCoeff_dot i (x, past (q.transcript x k W) i) z j
      rw [show ofFlat z = W from rfl] at h
      simpa only [blocks, e, Equiv.symm_apply_apply] using h


def inputProjection (x : X) {k : ℕ} (s : Fin (k * matrixWidth M N) → ℝ) : Matrix N N ℝ :=
  spanProjection fun i : Fin k => q.u i (x, past s i)

def outputProjection (x : X) {k : ℕ} (s : Fin (k * matrixWidth M N) → ℝ) : Matrix M M ℝ :=
  spanProjection fun i : Fin k => q.v i (x, past s i)

def knownPart (x : X) {k : ℕ} (s : Fin (k * matrixWidth M N) → ℝ) : Matrix M N ℝ :=
  ofFlat (measuredPart q.blocks.scalar x 0 1 _ s)

omit [DecidableEq M] [DecidableEq N] in
lemma measurable_inputProjection (x : X) (k : ℕ) : Measurable (q.inputProjection x (k := k)) :=
  (measurable_spanProjection k).comp (measurable_pi_iff.2 fun i => (q.measurable_u i).comp
    (measurable_const.prodMk (measurable_pi_iff.2 fun _ => measurable_pi_apply _)))

omit [DecidableEq M] [DecidableEq N] in
lemma measurable_outputProjection (x : X) (k : ℕ) : Measurable (q.outputProjection x (k := k)) :=
  (measurable_spanProjection k).comp (measurable_pi_iff.2 fun i => (q.measurable_v i).comp
    (measurable_const.prodMk (measurable_pi_iff.2 fun _ => measurable_pi_apply _)))

lemma measurable_knownPart (x : X) (k : ℕ) : Measurable (q.knownPart x (k := k)) :=
  measurable_ofFlat.comp ((measurable_measuredPart q.blocks.scalar 1 _).comp
    (measurable_const.prodMk (measurable_const.prodMk measurable_id)))

omit [DecidableEq M] in
lemma inputProjection_spec (x : X) {k : ℕ} (s : Fin (k * matrixWidth M N) → ℝ) :
    ProjectsOnto (q.inputProjection x s) (fun i : Fin k => q.u i (x, past s i)) :=
  spanProjection_spec _

omit [DecidableEq N] in
lemma outputProjection_spec (x : X) {k : ℕ} (s : Fin (k * matrixWidth M N) → ℝ) :
    ProjectsOnto (q.outputProjection x s) (fun i : Fin k => q.v i (x, past s i)) :=
  spanProjection_spec _

private lemma residual_eq (x : X) {k : ℕ} (s : Fin (k * matrixWidth M N) → ℝ) (z : M × N → ℝ) :
    ofFlat ((residual q.blocks.scalar x _ s).mulVec z) =
      (1 - q.outputProjection x s) * ofFlat z * (1 - q.inputProjection x s) := by
  let T := residual q.blocks.scalar x (k * matrixWidth M N) s
  obtain ⟨hsym, hidem, hker⟩ := projection_spec q.blocks.scalar x (k * matrixWidth M N) s
  apply sandwich_of_projects (q.inputProjection_spec x s) (q.outputProjection_spec x s) T
  · simp [T, residual, hsym]
  · intro w
    change (1 - projection q.blocks.scalar x _ s).mulVec w = w ↔ _
    rw [complement_mulVec_eq_self, hker]
    have hc (i : Fin k) (j : M ⊕ N) :
        let t := finProdFinEquiv (i, Fintype.equivFin (M ⊕ N) j)
        dotProduct (q.blocks.scalar.coeff t (x, s ∘ Fin.castLE t.isLt.le)) w =
          Sum.elim ((ofFlat w).mulVec (q.u i (x, past s i)))
            ((ofFlat w).transpose.mulVec (q.v i (x, past s i))) j := by
      dsimp only
      rw [BlockQueries.scalar_coeff]
      simpa only [blocks, Equiv.symm_apply_apply, past] using q.entryCoeff_dot i (x, past s i) w j
    constructor
    · intro h i
      exact ⟨funext fun r => (hc i (.inl r)).symm.trans (h _),
        funext fun c => (hc i (.inr c)).symm.trans (h _)⟩
    · intro h t
      obtain ⟨⟨i,j⟩, rfl⟩ := finProdFinEquiv.surjective t
      obtain ⟨j, rfl⟩ := (Fintype.equivFin (M ⊕ N)).surjective j
      rw [hc]
      cases j with
      | inl r => exact congrFun (h i).1 r
      | inr c => exact congrFun (h i).2 c
  · intro w
    rw [Matrix.mulVec_mulVec, show T * T = T from complement_idempotent hidem]

/-- The recovered part and the two-sided residual sum to the original matrix. -/
lemma knownPart_add_residual (x : X) (k : ℕ) (W : Matrix M N ℝ) :
    let s := q.transcript x k W
    q.knownPart x s + (1 - q.outputProjection x s) * W * (1 - q.inputProjection x s) = W := by
  let z : M × N → ℝ := fun p => W p.1 p.2
  let s := q.transcript x k W
  have h := measuredPart_eq q.blocks.scalar x 0 z (b := 1) zero_lt_one (k * matrixWidth M N)
  simp only [zero_add, one_smul] at h
  change measuredPart q.blocks.scalar x 0 1 _ s = (projection q.blocks.scalar x _ s).mulVec z at h
  have hW : ofFlat z = W := rfl
  have hr := q.residual_eq x s z
  rw [hW] at hr
  change q.knownPart x s + (1 - q.outputProjection x s) * W * (1 - q.inputProjection x s) = W
  rw [← hr]
  change ofFlat (measuredPart q.blocks.scalar x 0 1 _ s + (residual q.blocks.scalar x _ s).mulVec z) = W
  rw [h, residual, Matrix.sub_mulVec, Matrix.one_mulVec, ← hW]
  congr 1
  abel

end MatrixQueries

instance : StandardBorelSpace (Matrix M N ℝ) :=
  inferInstanceAs (StandardBorelSpace (M → N → ℝ))

/-- Standard Gaussian law on a matrix, via its entries indexed by pairs. -/
def matrixLaw (M N : Type*) [Fintype M] [Fintype N] : Measure (Matrix M N ℝ) :=
  (stdG (M × N)).map ofFlat

instance : IsProbabilityMeasure (matrixLaw M N) :=
  (Measure.isProbabilityMeasure_map_iff measurable_ofFlat.aemeasurable).2 inferInstance

/-- Adaptive forward and transpose products leave a Gaussian in the two orthogonal complements. -/
theorem adaptive_matrix_gaussian (q : MatrixQueries M N X) (x : X) (k : ℕ) :
    let s := q.transcript x k
    ∀ᵐ h ∂(matrixLaw M N).map s,
      condDistrib id s (matrixLaw M N) h =
        (matrixLaw M N).map fun Z => q.knownPart x h +
          (1 - q.outputProjection x h) * Z * (1 - q.inputProjection x h) := by
  let κ := posteriorKernel q.blocks.scalar x 0 1 (k * matrixWidth M N)
  let s := q.transcript x k
  have hs : Measurable s := q.measurable_transcript x k
  have h := (hasCondDistrib_adaptive q.blocks.scalar x 0 zero_lt_one (k * matrixWidth M N)).comp_left
    (f := ofFlat) measurable_ofFlat
  have he : (fun G => observe q.blocks.scalar x G (k * matrixWidth M N)) = s ∘ ofFlat := by
    funext G
    have hflat : (fun p : M × N => (ofFlat G) p.1 p.2) = G := by
      funext ⟨i,j⟩
      rfl
    change _ = observe q.blocks.scalar x (fun p => (ofFlat G) p.1 p.2) (k * matrixWidth M N)
    rw [hflat]
  have hh : HasCondDistrib ofFlat (s ∘ ofFlat) (κ.map ofFlat) (stdG (M × N)) := by
    rw [← he]
    simpa only [zero_add, one_smul, Function.comp_id] using h
  have hj : (matrixLaw M N).map (fun W => (s W, W)) = (matrixLaw M N).map s ⊗ₘ κ.map ofFlat := by
    have hpair : Measurable (fun W => (s W, W)) := hs.prodMk measurable_id
    unfold matrixLaw
    rw [Measure.map_map hpair measurable_ofFlat, Measure.map_map hs measurable_ofFlat]
    exact hh.map_eq
  filter_upwards [condDistrib_ae_eq_of_measure_eq_compProd_of_measurable hs measurable_id hj] with t ht
  have hm : Measurable fun Z => measuredPart q.blocks.scalar x 0 1 (k * matrixWidth M N) t +
      (residual q.blocks.scalar x (k * matrixWidth M N) t).mulVec Z :=
    (posterior_measurable q.blocks.scalar x 0 1 _).comp (measurable_const.prodMk measurable_id)
  rw [ht, Kernel.map_apply _ measurable_ofFlat, posteriorKernel_apply, Measure.map_map measurable_ofFlat hm]
  have hf : Measurable fun Z : Matrix M N ℝ => q.knownPart x t +
          (1 - q.outputProjection x t) * Z * (1 - q.inputProjection x t) := by
    exact (continuous_const.add ((continuous_const.matrix_mul continuous_id).matrix_mul
      continuous_const)).measurable
  rw [matrixLaw, Measure.map_map hf measurable_ofFlat]
  congr 1
  funext Z
  change q.knownPart x t + ofFlat ((residual q.blocks.scalar x _ t).mulVec Z) = _
  rw [q.residual_eq, Function.comp_apply]

end TensorEngine.Gaussian.AdaptiveQueries
