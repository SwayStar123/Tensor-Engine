import TensorEngine.OpsReal
import Mathlib.Probability.ProductMeasure
import TensorEngine.Proofs.Gaussian.Defs
import TensorEngine.Proofs.Gaussian.AdaptiveQueries.Blocks
import TensorEngine.Proofs.Gaussian.AdaptiveQueries.Marked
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

lemma measurable_transcript_joint (k : ℕ) :
    Measurable (fun z : X × Matrix M N ℝ => q.transcript z.1 k z.2) :=
  (measurable_observe q.blocks.scalar _).comp
    (measurable_fst.prodMk (measurable_pi_iff.2 fun _ => measurable_snd.eval_matrix))

lemma measurable_transcript (x : X) (k : ℕ) : Measurable (q.transcript x k) :=
  (q.measurable_transcript_joint k).comp measurable_prodMk_left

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

/-- The indexed transcript through the executed forward and transpose products. -/
lemma transcript_apply_ops {m n : ℕ} (q : MatrixQueries (Fin m) (Fin n) X)
    (x : X) (k : ℕ) (W : Matrix (Fin m) (Fin n) ℝ) (i : Fin k) (j : Fin m ⊕ Fin n) :
    let s := q.transcript x k W
    let h := (x, past s i)
    s (finProdFinEquiv (i, Fintype.equivFin (Fin m ⊕ Fin n) j)) =
      Sum.elim (Ops.linear 1 W (q.u i h)) (Ops.linearT 1 W (q.v i h)) j := by
  dsimp only
  rw [q.transcript_apply]
  cases j with
  | inl r =>
    change W.mulVec _ r = Ops.linear 1 (fun i j => W i j) _ r
    rw [Ops.linear_apply, mul_one]
    rfl
  | inr c =>
    change W.transpose.mulVec _ c = Ops.linearT 1 (fun i j => W i j) _ c
    rw [Ops.linearT_apply, mul_one]
    simp only [Matrix.mulVec, Matrix.transpose_apply, dotProduct, mul_comm]

def inputProjection (x : X) {k : ℕ} (s : Fin (k * matrixWidth M N) → ℝ) : Matrix N N ℝ :=
  spanProjection fun i : Fin k => q.u i (x, past s i)

def outputProjection (x : X) {k : ℕ} (s : Fin (k * matrixWidth M N) → ℝ) : Matrix M M ℝ :=
  spanProjection fun i : Fin k => q.v i (x, past s i)

omit [Fintype M] [Fintype N] [DecidableEq M] [DecidableEq N] in
private lemma measurable_affine_ofFlat (m : Matrix M N ℝ) (b : ℝ) :
    Measurable (fun z : M × N → ℝ => m + b • ofFlat z) := by
  refine Matrix.measurable_iff.mpr fun i j => ?_
  change Measurable (fun z : M × N → ℝ => m i j + b * z (i,j))
  have h : Measurable (fun z : M × N → ℝ => z (i,j)) := measurable_pi_apply (i,j)
  exact (measurable_const (a := m i j)).add (h.const_mul b)

/-- Reconstruct the observed component, including the prior mean. -/
def affineKnownPart (x : X) (m : Matrix M N ℝ) (b : ℝ) {k : ℕ}
    (s : Fin (k * matrixWidth M N) → ℝ) : Matrix M N ℝ :=
  m + b • ofFlat (measuredPart q.blocks.scalar x (fun p => m p.1 p.2) b _ s)

abbrev knownPart (x : X) {k : ℕ} (s : Fin (k * matrixWidth M N) → ℝ) : Matrix M N ℝ :=
  q.affineKnownPart x 0 1 s

lemma measurable_affineKnownPart_joint (m : Matrix M N ℝ) (b : ℝ) (k : ℕ) :
    Measurable fun z : X × (Fin (k * matrixWidth M N) → ℝ) => q.affineKnownPart z.1 m b z.2 :=
  (measurable_affine_ofFlat m b).comp ((measurable_measuredPart q.blocks.scalar b _).comp
    (measurable_fst.prodMk (measurable_const.prodMk measurable_snd)))

omit [DecidableEq M] [DecidableEq N] in
lemma measurable_inputProjection_joint (k : ℕ) :
    Measurable fun z : X × (Fin (k * matrixWidth M N) → ℝ) => q.inputProjection z.1 z.2 :=
  (measurable_spanProjection k).comp (measurable_pi_iff.2 fun i => (q.measurable_u i).comp
    (measurable_fst.prodMk (measurable_pi_iff.2 fun _ => (measurable_pi_apply _).comp measurable_snd)))

omit [DecidableEq M] [DecidableEq N] in
lemma measurable_outputProjection_joint (k : ℕ) :
    Measurable fun z : X × (Fin (k * matrixWidth M N) → ℝ) => q.outputProjection z.1 z.2 :=
  (measurable_spanProjection k).comp (measurable_pi_iff.2 fun i => (q.measurable_v i).comp
    (measurable_fst.prodMk (measurable_pi_iff.2 fun _ => (measurable_pi_apply _).comp measurable_snd)))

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
    have hT : IsIdempotentElem T :=
      (show IsIdempotentElem (projection q.blocks.scalar x _ s) from hidem).one_sub
    rw [Matrix.mulVec_mulVec, hT.eq]

/-- The reconstructed affine component plus the centered residual is the original matrix. -/
lemma affineKnownPart_add_residual (x : X) (m : Matrix M N ℝ) {b : ℝ} (hb : 0 < b)
    (k : ℕ) (W : Matrix M N ℝ) :
    let s := q.transcript x k W
    q.affineKnownPart x m b s +
      (1 - q.outputProjection x s) * (W - m) * (1 - q.inputProjection x s) = W := by
  let z : M × N → ℝ := b⁻¹ • (fun p => (W - m) p.1 p.2)
  let m₀ : M × N → ℝ := fun p => m p.1 p.2
  let s := q.transcript x k W
  have hz : b • ofFlat z = W - m := by
    ext i j
    change b * (b⁻¹ * (W i j - m i j)) = _
    rw [← mul_assoc, mul_inv_cancel₀ hb.ne', one_mul, Matrix.sub_apply]
  have hW : m + b • ofFlat z = W := by rw [hz]; abel
  have hs : observe q.blocks.scalar x (m₀ + b • z) (k * matrixWidth M N) = s := by
    change q.transcript x k (m + b • ofFlat z) = s
    rw [hW]
  have h := measuredPart_eq q.blocks.scalar x m₀ z hb (k * matrixWidth M N)
  change measuredPart q.blocks.scalar x m₀ b _ (observe q.blocks.scalar x (m₀ + b • z) _) =
    (projection q.blocks.scalar x _ (observe q.blocks.scalar x (m₀ + b • z) _)).mulVec z at h
  rw [hs] at h
  change m + b • ofFlat (measuredPart q.blocks.scalar x m₀ b _ s) + _ = W
  rw [← hz, Matrix.mul_smul, Matrix.smul_mul, ← q.residual_eq x s z, h, add_assoc, ← smul_add]
  change m + b • ofFlat ((projection q.blocks.scalar x _ s).mulVec z +
    (residual q.blocks.scalar x _ s).mulVec z) = W
  rw [residual, Matrix.sub_mulVec, Matrix.one_mulVec]
  have hsum (a : M × N → ℝ) : a + (z - a) = z := by abel
  rw [hsum, hW]

end MatrixQueries

scoped instance : StandardBorelSpace (Matrix M N ℝ) :=
  inferInstanceAs (StandardBorelSpace (M → N → ℝ))

/-- The nested product law, viewed as a law on matrices. -/
def matrixEntryLaw (m : Matrix M N ℝ) (v : NNReal) : Measure (Matrix M N ℝ) :=
  (GaussianCond.entryLaw (fun i j => m i j) v).map Matrix.of

instance (m : Matrix M N ℝ) (v : NNReal) : IsProbabilityMeasure (matrixEntryLaw m v) :=
  (Measure.isProbabilityMeasure_map_iff (Matrix.measurable_of M N ℝ).aemeasurable).2 inferInstance

omit [DecidableEq M] [DecidableEq N] in
private lemma map_ofFlat_pi (ρ : M × N → Measure ℝ) [∀ p, IsProbabilityMeasure (ρ p)] :
    (Measure.pi ρ).map ofFlat =
      (Measure.pi fun i => Measure.pi fun j => ρ (i,j)).map Matrix.of := by
  have hc : (Measure.pi ρ).map (MeasurableEquiv.curry M N ℝ) =
      Measure.pi fun i => Measure.pi fun j => ρ (i,j) := by
    simpa only [Measure.infinitePi_eq_pi] using
      Measure.infinitePi_map_curry (fun i j => ρ (i,j))
  rw [← hc, Measure.map_map (Matrix.measurable_of M N ℝ) (MeasurableEquiv.curry M N ℝ).measurable]
  rfl

/-- Standard Gaussian matrix law. -/
def matrixLaw (M N : Type*) [Fintype M] [Fintype N] : Measure (Matrix M N ℝ) :=
  matrixEntryLaw (0 : Matrix M N ℝ) 1

instance : IsProbabilityMeasure (matrixLaw M N) := inferInstanceAs
  (IsProbabilityMeasure (matrixEntryLaw (0 : Matrix M N ℝ) 1))

omit [DecidableEq M] [DecidableEq N] in
lemma map_ofFlat_stdG : (stdG (M × N)).map ofFlat = matrixLaw M N :=
  map_ofFlat_pi _

lemma matrixLaw_fin (n m : ℕ) :
    matrixLaw (Fin n) (Fin m) = (GaussianCond.law n m 1).map Matrix.of := rfl

/-- Each block of the existing independent matrix family has the standard matrix law. -/
lemma matsLaw_map_matrix (n : ℕ) {l : ℕ} (w : Fin l) :
    (Programs.matsLaw l n).map (fun z => Matrix.of (Programs.blk z w)) =
      matrixLaw (Fin n) (Fin n) := by
  let e := MeasurableEquiv.curry (Fin l) (Fin n × Fin n) ℝ
  have he : (Programs.matsLaw l n).map e =
      Measure.pi fun _ : Fin l => stdG (Fin n × Fin n) := by
    simpa only [e, Programs.matsLaw, stdG, Measure.infinitePi_eq_pi] using
      Measure.infinitePi_map_curry (fun (_ : Fin l) (_ : Fin n × Fin n) => gaussianReal 0 1)
  rw [← map_ofFlat_stdG, ← (measurePreserving_eval (fun _ : Fin l => stdG (Fin n × Fin n)) w).map_eq,
    ← he, Measure.map_map (measurable_pi_apply w) e.measurable,
    Measure.map_map measurable_ofFlat ((measurable_pi_apply w).comp e.measurable)]
  rfl

omit [DecidableEq M] [DecidableEq N] in
/-- A scaled and shifted standard draw has independent entries with variance b². -/
lemma map_affine_ofFlat (m : Matrix M N ℝ) (b : ℝ) :
    (stdG (M × N)).map (fun z => m + b • ofFlat z) =
      matrixEntryLaw m (Real.toNNReal (b ^ 2)) := by
  let f (p : M × N) (z : ℝ) := m p.1 p.2 + b * z
  have hf (p : M × N) : Measurable (f p) := measurable_const.add (measurable_id.const_mul _)
  have h (p : M × N) : (gaussianReal 0 1).map (f p) =
      gaussianReal (m p.1 p.2) (Real.toNNReal (b ^ 2)) := by
    have ha : Measurable (fun z : ℝ => m p.1 p.2 + z) := measurable_const.add measurable_id
    have hm : Measurable (fun z : ℝ => b * z) := measurable_id.const_mul _
    calc
      _ = ((gaussianReal 0 1).map (fun z => b * z)).map (fun z => m p.1 p.2 + z) :=
        (Measure.map_map ha hm).symm
      _ = _ := by
        rw [gaussianReal_map_const_mul, gaussianReal_map_const_add]
        simp [Real.toNNReal_of_nonneg (sq_nonneg b)]
  have (p : M × N) : IsProbabilityMeasure ((gaussianReal 0 1).map (f p)) :=
    (Measure.isProbabilityMeasure_map_iff (hf p).aemeasurable).2 inferInstance
  have hpi := Measure.pi_map_pi (μ := fun _ : M × N => gaussianReal 0 1)
    (fun p => (hf p).aemeasurable)
  have hmap : Measurable (fun (z : M × N → ℝ) p => f p (z p)) :=
    measurable_pi_iff.2 fun p => (hf p).comp (measurable_pi_apply p)
  change (stdG (M × N)).map (ofFlat ∘ fun z p => f p (z p)) = _
  rw [← Measure.map_map measurable_ofFlat hmap]
  change ((Measure.pi fun _ : M × N => gaussianReal 0 1).map (fun z p => f p (z p))).map ofFlat = _
  rw [hpi]
  simp_rw [h]
  exact map_ofFlat_pi _

private lemma map_affine_posterior (q : MatrixQueries M N X) (x : X) (m : Matrix M N ℝ)
    (b : ℝ) {k : ℕ} (t : Fin (k * matrixWidth M N) → ℝ) :
    let m₀ : M × N → ℝ := fun p => m p.1 p.2
    let μ := (stdG (M × N)).map fun Z =>
      measuredPart q.blocks.scalar x m₀ b _ t + (residual q.blocks.scalar x _ t).mulVec Z
    μ.map (fun z => m + b • ofFlat z) =
      (matrixLaw M N).map fun Z => q.affineKnownPart x m b t +
        b • ((1 - q.outputProjection x t) * Z * (1 - q.inputProjection x t)) := by
  let m₀ : M × N → ℝ := fun p => m p.1 p.2
  have hm : Measurable fun Z => measuredPart q.blocks.scalar x m₀ b (k * matrixWidth M N) t +
      (residual q.blocks.scalar x (k * matrixWidth M N) t).mulVec Z :=
    (posterior_measurable q.blocks.scalar x m₀ b _).comp (measurable_const.prodMk measurable_id)
  have hf : Measurable fun Z : Matrix M N ℝ => q.affineKnownPart x m b t +
      b • ((1 - q.outputProjection x t) * Z * (1 - q.inputProjection x t)) :=
    (continuous_const.add (((continuous_const.matrix_mul continuous_id).matrix_mul
      continuous_const).const_smul b)).measurable
  dsimp only
  rw [Measure.map_map (MatrixQueries.measurable_affine_ofFlat m b) hm, ← map_ofFlat_stdG,
    Measure.map_map hf measurable_ofFlat]
  congr 1
  funext Z
  have hadd : ∀ u v : M × N → ℝ, ofFlat (u + v) = ofFlat u + ofFlat v := fun _ _ => rfl
  simp only [Function.comp_apply, MatrixQueries.affineKnownPart, hadd, smul_add,
    q.residual_eq, ← add_assoc, m₀]

/-- Adaptive forward and transpose products of an affine Gaussian matrix. -/
theorem adaptive_affine_matrix_gaussian (q : MatrixQueries M N X) (x : X) (m : Matrix M N ℝ)
    {b : ℝ} (hb : 0 < b) (k : ℕ) :
    let s := q.transcript x k
    ∀ᵐ h ∂(matrixEntryLaw m (Real.toNNReal (b ^ 2))).map s,
      condDistrib id s (matrixEntryLaw m (Real.toNNReal (b ^ 2))) h =
      (matrixLaw M N).map fun Z => q.affineKnownPart x m b h +
        b • ((1 - q.outputProjection x h) * Z * (1 - q.inputProjection x h)) := by
  let m₀ : M × N → ℝ := fun p => m p.1 p.2
  let F : (M × N → ℝ) → Matrix M N ℝ := fun z => m + b • ofFlat z
  let κ := posteriorKernel q.blocks.scalar x m₀ b (k * matrixWidth M N)
  let s := q.transcript x k
  let μ := matrixEntryLaw m (Real.toNNReal (b ^ 2))
  have hF : Measurable F := MatrixQueries.measurable_affine_ofFlat m b
  have hs : Measurable s := q.measurable_transcript x k
  have h := (hasCondDistrib_adaptive q.blocks.scalar x m₀ hb (k * matrixWidth M N)).comp_left hF
  have he : (fun G => observe q.blocks.scalar x (m₀ + b • G) (k * matrixWidth M N)) = s ∘ F := by
    funext G
    have hflat : (fun p : M × N => F G p.1 p.2) = m₀ + b • G := by
      funext ⟨i,j⟩
      rfl
    change _ = observe q.blocks.scalar x (fun p => F G p.1 p.2) (k * matrixWidth M N)
    rw [hflat]
  have hh : HasCondDistrib F (s ∘ F) (κ.map F) (stdG (M × N)) := by
    rw [← he]
    simpa only [Function.comp_id] using h
  have hj : μ.map (fun W => (s W, W)) = μ.map s ⊗ₘ κ.map F := by
    have hpair : Measurable (fun W => (s W, W)) := hs.prodMk measurable_id
    rw [show μ = (stdG (M × N)).map F from (map_affine_ofFlat m b).symm,
      Measure.map_map hpair hF, Measure.map_map hs hF]
    exact hh.map_eq
  filter_upwards [condDistrib_ae_eq_of_measure_eq_compProd_of_measurable hs measurable_id hj] with t ht
  rw [ht, Kernel.map_apply _ hF, posteriorKernel_apply]
  exact map_affine_posterior q x m b t

/-- Matrix posterior given both the independent mark and the product history. -/
def markedMatrixPosteriorKernel (q : MatrixQueries M N X) (m : Matrix M N ℝ) (b : ℝ) (k : ℕ) :
    Kernel (X × (Fin (k * matrixWidth M N) → ℝ)) (Matrix M N ℝ) :=
  (markedPosteriorKernel q.blocks.scalar (fun p => m p.1 p.2) b _).map (fun z => m + b • ofFlat z)

instance (q : MatrixQueries M N X) (m : Matrix M N ℝ) (b : ℝ) (k : ℕ) :
    IsMarkovKernel (markedMatrixPosteriorKernel q m b k) :=
  Kernel.IsMarkovKernel.map _ (MatrixQueries.measurable_affine_ofFlat m b)

lemma markedMatrixPosteriorKernel_apply (q : MatrixQueries M N X) (m : Matrix M N ℝ) (b : ℝ)
    (k : ℕ) (x : X) (t : Fin (k * matrixWidth M N) → ℝ) :
    markedMatrixPosteriorKernel q m b k (x,t) =
      (matrixLaw M N).map fun Z => q.affineKnownPart x m b t +
        b • ((1 - q.outputProjection x t) * Z * (1 - q.inputProjection x t)) := by
  rw [markedMatrixPosteriorKernel, Kernel.map_apply _ (MatrixQueries.measurable_affine_ofFlat m b),
    markedPosteriorKernel_apply]
  exact map_affine_posterior q x m b t

/-- Disintegrate an affine Gaussian matrix jointly over the independent mark and the observations. -/
theorem hasCondDistrib_adaptive_matrix_marked (ν : Measure X) [IsProbabilityMeasure ν]
    (q : MatrixQueries M N X) (m : Matrix M N ℝ) {b : ℝ} (hb : 0 < b) (k : ℕ) :
    HasCondDistrib Prod.snd (fun z => (z.1, q.transcript z.1 k z.2))
      (markedMatrixPosteriorKernel q m b k) (ν.prod (matrixEntryLaw m (Real.toNNReal (b ^ 2)))) := by
  let F : (M × N → ℝ) → Matrix M N ℝ := fun z => m + b • ofFlat z
  let μ := ν.prod (matrixEntryLaw m (Real.toNNReal (b ^ 2)))
  let E : X × (M × N → ℝ) → X × Matrix M N ℝ := Prod.map id F
  let S := fun z : X × Matrix M N ℝ => (z.1, q.transcript z.1 k z.2)
  have hF : Measurable F := MatrixQueries.measurable_affine_ofFlat m b
  have hE : Measurable E := measurable_id.prodMap hF
  have hS : Measurable S := measurable_fst.prodMk (q.measurable_transcript_joint k)
  have hJ : Measurable (fun z => (S z, z.2)) := hS.prodMk measurable_snd
  have hFmap : (stdG (M × N)).map F = matrixEntryLaw m (Real.toNNReal (b ^ 2)) :=
    map_affine_ofFlat m b
  have hμ : (ν.prod (stdG (M × N))).map E = μ := by
    simpa only [E, μ, Measure.map_id, hFmap] using
      (Measure.map_prod_map ν (stdG (M × N)) measurable_id hF).symm
  let m₀ : M × N → ℝ := fun p => m p.1 p.2
  let T := fun z : X × (M × N → ℝ) =>
    (z.1, observe q.blocks.scalar z.1 (m₀ + b • z.2) (k * matrixWidth M N))
  have hT : T = S ∘ E := by
    funext ⟨x,Z⟩
    refine Prod.ext rfl ?_
    change observe q.blocks.scalar x (m₀ + b • Z) _ =
      observe q.blocks.scalar x (fun p => F Z p.1 p.2) _
    have hflat : (fun p : M × N => F Z p.1 p.2) = m₀ + b • Z := by
      funext ⟨i,j⟩
      rfl
    rw [hflat]
  have h := (hasCondDistrib_adaptive_marked ν q.blocks.scalar m₀ hb (k * matrixWidth M N)).comp_left hF
  refine ⟨hJ.aemeasurable, ?_⟩
  change μ.map (fun z => (S z, z.2)) = μ.map S ⊗ₘ markedMatrixPosteriorKernel q m b k
  rw [← hμ, Measure.map_map hJ hE, Measure.map_map hS hE]
  change (ν.prod (stdG (M × N))).map (fun z => ((S ∘ E) z, F z.2)) =
    (ν.prod (stdG (M × N))).map (S ∘ E) ⊗ₘ markedMatrixPosteriorKernel q m b k
  rw [← hT]
  exact h.map_eq

/-- The matrix posterior for independent marks and affine Gaussian matrices on any sample space. -/
theorem hasCondDistrib_adaptive_matrix_indep {Ω : Type*} [MeasurableSpace Ω]
    (μ : Measure Ω) [IsProbabilityMeasure μ] {ξ : Ω → X} {W : Ω → Matrix M N ℝ}
    (hξ : Measurable ξ) (hW : Measurable W) (hind : IndepFun ξ W μ)
    (q : MatrixQueries M N X) (m : Matrix M N ℝ) {b : ℝ} (hb : 0 < b)
    (hprior : μ.map W = matrixEntryLaw m (Real.toNNReal (b ^ 2))) (k : ℕ) :
    HasCondDistrib W (fun ω => (ξ ω, q.transcript (ξ ω) k (W ω)))
      (markedMatrixPosteriorKernel q m b k) μ := by
  have : IsProbabilityMeasure (μ.map ξ) :=
    (Measure.isProbabilityMeasure_map_iff hξ.aemeasurable).2 inferInstance
  exact hasCondDistrib_of_indepFun_prod hξ hW hind hprior
    (measurable_fst.prodMk (q.measurable_transcript_joint k))
    (hasCondDistrib_adaptive_matrix_marked (μ.map ξ) q m hb k)

/-- Adaptive forward and transpose products leave a Gaussian in the two orthogonal complements. -/
theorem adaptive_matrix_gaussian (q : MatrixQueries M N X) (x : X) (k : ℕ) :
    let s := q.transcript x k
    ∀ᵐ h ∂(matrixLaw M N).map s,
      condDistrib id s (matrixLaw M N) h =
        (matrixLaw M N).map fun Z => q.knownPart x h +
          (1 - q.outputProjection x h) * Z * (1 - q.inputProjection x h) := by
  simpa only [one_pow, Real.toNNReal_one, matrixLaw, MatrixQueries.knownPart, MatrixQueries.affineKnownPart,
    Matrix.zero_apply, ← Pi.zero_def, one_smul, zero_add] using
    adaptive_affine_matrix_gaussian q x 0 zero_lt_one k

end TensorEngine.Gaussian.AdaptiveQueries
