import TensorEngine.Proofs.Gaussian.AdaptiveQueries.Adaptive
import TensorEngine.Proofs.AdamSde.Shift
import Mathlib.Probability.Kernel.Composition.IntegralCompProd

/-! Gaussian affine shifts, tilts, and integration against the adaptive posterior. -/

open MeasureTheory ProbabilityTheory
open scoped Matrix ENNReal ProbabilityTheory

noncomputable section

namespace TensorEngine.Programs.OuterNG.Transcript

open TensorEngine.Gaussian.AdaptiveQueries

variable {A X : Type*} [Fintype A] [DecidableEq A] [MeasurableSpace X]

def leverageOf (P : Matrix A A ℝ) (e : A) : ℝ :=
  let r := P.mulVec (Pi.single e 1)
  dotProduct r r

lemma norm_le_sum_abs (Z : A → ℝ) : ‖Z‖ ≤ ∑ i, |Z i| := by
  refine (pi_norm_le_iff_of_nonneg (Finset.sum_nonneg fun _ _ => abs_nonneg _)).2 fun i => ?_
  simpa only [Real.norm_eq_abs] using
    (Finset.single_le_sum (f := fun j => |Z j|) (fun j _ => abs_nonneg (Z j)) (Finset.mem_univ i))

lemma dot_abs_le (d Z : A → ℝ) :
    |dotProduct d Z| ≤ (∑ i, |d i|) * (∑ i, |Z i|) := by
  rw [dotProduct,Finset.sum_mul]
  refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun i _ => ?_)
  rw [abs_mul]
  exact mul_le_mul_of_nonneg_left
    (Finset.single_le_sum (f := fun j => |Z j|) (fun j _ => abs_nonneg (Z j)) (Finset.mem_univ i)) (abs_nonneg _)

lemma integrable_gaussian_growth {F : (A → ℝ) → ℝ} (hF : Measurable F) (C r : ℝ)
    (D : ℕ) (hC : 0 ≤ C) (hr : 0 ≤ r)
    (h : ∀ Z, |F Z| ≤ C*(1+‖Z‖)^D * Real.exp (r * ∑ i, |Z i|)) :
    Integrable F (stdG A) := by
  refine (AdamSde.integrable_prod_exp_abs C (D+r)).mono' hF.aestronglyMeasurable
    (ae_of_all _ fun Z => ?_)
  rw [Real.norm_eq_abs]
  refine (h Z).trans ?_
  have hm : 0 ≤ ∑ i, |Z i| := Finset.sum_nonneg fun _ _ => abs_nonneg _
  have hf : 1 + ‖Z‖ ≤ Real.exp (∑ i, |Z i|) := by
    linarith [norm_le_sum_abs Z, Real.add_one_le_exp (∑ i, |Z i|)]
  rw [add_mul,Real.exp_add,Real.exp_nat_mul,←mul_assoc]
  exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left
    (pow_le_pow_left₀ (by positivity) hf _) hC) (Real.exp_nonneg _)

lemma integrable_gaussian_tilted {F : (A → ℝ) → ℝ} (hF : Measurable F)
    {C : ℝ} (hC : 0 ≤ C) (D : ℕ) (h : ∀ Z, |F Z| ≤ C*(1+‖Z‖)^D)
    (d : A → ℝ) (t : ℝ) :
    Integrable (fun Z => F Z * Real.exp (t * dotProduct d Z - t^2 * dotProduct d d / 2)) (stdG A) := by
  have hm : Measurable fun Z => t * dotProduct d Z - t^2 * dotProduct d d / 2 :=
    ((measurable_dot (u := fun _ => d) (v := id) measurable_const measurable_id).const_mul _).sub_const _
  refine integrable_gaussian_growth (hF.mul hm.exp) C (|t| *∑ i,|d i|) D hC
    (mul_nonneg (abs_nonneg _) (Finset.sum_nonneg fun _ _ => abs_nonneg _)) fun Z => ?_
  rw [abs_mul,abs_of_nonneg (Real.exp_nonneg _),mul_assoc (|t|) (∑ i, |d i|)]
  refine mul_le_mul (h Z) (Real.exp_le_exp.2 ?_) (Real.exp_nonneg _) (by positivity)
  have hdd : 0 ≤ dotProduct d d := Finset.sum_nonneg fun i _ => mul_self_nonneg _
  calc
    _ ≤ t * dotProduct d Z := sub_le_self _ (by positivity)
    _ ≤ |t * dotProduct d Z| := le_abs_self _
    _ ≤ _ := by rw [abs_mul]; exact mul_le_mul_of_nonneg_left (dot_abs_le d Z) (abs_nonneg _)

lemma stdG_shift (d : A → ℝ) (t : ℝ) {F : (A → ℝ) → ℝ} (hF : Measurable F) :
    (∫ Z, F (Z + t • d) ∂stdG A) =
      ∫ Z, F Z * Real.exp (t * dotProduct d Z - t^2 * dotProduct d d/2) ∂stdG A := by
  have he (Z : A → ℝ) : Z + t • d = fun i => Z i + t*d i := rfl
  simp_rw [he]
  simpa only [stdG,AdamSde.N1,dotProduct,pow_two] using AdamSde.integral_shift d t hF


lemma stdG_tilt_lintegral (d : A → ℝ) (t : ℝ) :
    (∫⁻ Z, ENNReal.ofReal (Real.exp (t * dotProduct d Z - t^2 * dotProduct d d / 2)) ∂stdG A) = 1 := by
  have h := stdG_shift d t (F := fun _ => 1) measurable_const
  rw [integral_const,probReal_univ,one_smul] at h
  simp only [one_mul] at h
  have hI : Integrable (fun Z => Real.exp (t * dotProduct d Z - t^2 * dotProduct d d / 2)) (stdG A) := by
    simpa only [one_mul] using integrable_gaussian_tilted (F := fun _ : A → ℝ => 1)
      measurable_const zero_le_one 0 (by simp) d t
  rw [← ofReal_integral_eq_lintegral_ofReal hI (ae_of_all _ fun _ => Real.exp_nonneg _), ← h]
  norm_num


lemma projection_complement {P : Matrix A A ℝ} (hs : P.transpose = P) (hi : P*P=P) (e : A) :
    let Q := 1-P
    let E : A → ℝ := Pi.single e 1
    let d := Q.mulVec E
    let l := leverageOf P e
    Q.transpose = Q ∧ Q*Q = Q ∧ Q.mulVec d = d ∧
    dotProduct d d + l = 1 ∧ ‖d‖ ≤ 1 := by
  let Q := (1 : Matrix A A ℝ)-P
  let E : A → ℝ := Pi.single e 1
  let d := Q.mulVec E
  have hQ : Q.transpose = Q := by simp [Q,hs]
  have hQQ : Q*Q = Q := by simp [Q,Matrix.sub_mul,Matrix.mul_sub,hi]
  have hQP : P*Q=0 := by simp [Q,Matrix.mul_sub,hi]
  have hd : Q.mulVec d = d := by rw [show d = Q.mulVec E from rfl, Matrix.mulVec_mulVec,hQQ]
  have hv : d + P.mulVec E = E := by simp [d,Q,Matrix.sub_mulVec,sub_add_cancel]
  have hz : dotProduct (P.mulVec E) d = 0 := by
    rw [←dot_comm_mulVec hs,show d = Q.mulVec E from rfl,Matrix.mulVec_mulVec,hQP,Matrix.zero_mulVec,dotProduct_zero]
  have hdz : dotProduct d d + leverageOf P e = 1 := by
    have he : dotProduct E E = 1 := by simp [E, single_dotProduct]
    rw [←hv,add_dotProduct,dotProduct_add,dotProduct_add,hz,dotProduct_comm d (P.mulVec E),hz] at he
    simpa [leverageOf,E] using he
  have hl : 0 ≤ leverageOf P e := Finset.sum_nonneg fun _ _ => mul_self_nonneg _
  refine ⟨hQ,hQQ,hd,hdz, (pi_norm_le_iff_of_nonneg zero_le_one).2 fun i => ?_⟩
  change ‖d i‖ ≤ 1
  rw [Real.norm_eq_abs, ← show |(1 : ℝ)| = 1 from abs_one, ← sq_le_sq]
  have hh : d i ^ 2 ≤ dotProduct d d := by
    unfold dotProduct
    simpa only [pow_two] using (Finset.single_le_sum (f := fun j => d j * d j)
      (fun j _ => mul_self_nonneg _) (Finset.mem_univ i))
  nlinarith

lemma adaptive_lintegral (q : Queries A X) (x : X) (m : A → ℝ) {b : ℝ} (hb : 0 < b)
    (k : ℕ) {F : (Fin k → ℝ) × (A → ℝ) → ℝ≥0∞} (hf : Measurable F) :
    let s := fun G => observe q x (m+b • G) k
    (∫⁻ G, F (s G,G) ∂stdG A) =
      ∫⁻ h, ∫⁻ Z, F (h, measuredPart q x m b k h + (residual q x k h).mulVec Z) ∂stdG A
        ∂((stdG A).map s) := by
  let s := fun G => observe q x (m+b • G) k
  have hs : Measurable s := (measurable_observe q k).comp (measurable_const.prodMk
    (measurable_const.add ((measurable_id : Measurable (id : (A → ℝ) → A → ℝ)).const_smul b)))
  change (∫⁻ G, F (s G,G) ∂stdG A) = _
  have hj : (stdG A).map (fun G => (s G,G)) =
      (stdG A).map s ⊗ₘ condDistrib id s (stdG A) :=
    (compProd_map_condDistrib hs.aemeasurable aemeasurable_id).symm
  have hsG : Measurable (fun G => (s G,G)) := hs.prodMk measurable_id
  rw [←lintegral_map hf hsG,hj,Measure.lintegral_compProd hf]
  refine lintegral_congr_ae ?_
  filter_upwards [adaptive_gaussian q x m hb k] with h hh
  have hfh : Measurable fun G => F (h,G) := hf.comp measurable_prodMk_left
  have hpost : Measurable fun Z => measuredPart q x m b k h + (residual q x k h).mulVec Z :=
    measurable_const.add (measurable_mv (fun _ _ => measurable_const) measurable_id)
  rw [hh,lintegral_map hfh hpost]
lemma adaptive_integral (q : Queries A X) (x : X) (m : A → ℝ) {b : ℝ} (hb : 0 < b)
    (k : ℕ) {F : (Fin k → ℝ) × (A → ℝ) → ℝ} (hf : Measurable F)
    (hi : Integrable (fun G => F (observe q x (m+b • G) k,G)) (stdG A)) :
    let s := fun G => observe q x (m+b • G) k
    (∫ G, F (s G,G) ∂stdG A) =
      ∫ h, ∫ Z, F (h, measuredPart q x m b k h + (residual q x k h).mulVec Z) ∂stdG A
        ∂((stdG A).map s) := by
  let s := fun G => observe q x (m+b • G) k
  have hs : Measurable s := (measurable_observe q k).comp (measurable_const.prodMk
    (measurable_const.add ((measurable_id : Measurable (id : (A → ℝ) → A → ℝ)).const_smul b)))
  change (∫ G, F (s G,G) ∂stdG A) = _
  have hj : (stdG A).map (fun G => (s G,G)) =
      (stdG A).map s ⊗ₘ condDistrib id s (stdG A) :=
    (compProd_map_condDistrib hs.aemeasurable aemeasurable_id).symm
  have hsG : Measurable (fun G => (s G,G)) := hs.prodMk measurable_id
  have hiF := (integrable_map_measure hf.aestronglyMeasurable hsG.aemeasurable).2 hi
  rw [hj] at hiF
  rw [← integral_map hsG.aemeasurable hf.aestronglyMeasurable,hj,Measure.integral_compProd hiF]
  refine integral_congr_ae ?_
  filter_upwards [adaptive_gaussian q x m hb k] with h hh
  have hfh : Measurable fun G => F (h,G) := hf.comp measurable_prodMk_left
  have hpost : Measurable fun Z => measuredPart q x m b k h + (residual q x k h).mulVec Z :=
    measurable_const.add (measurable_mv (fun _ _ => measurable_const) measurable_id)
  rw [hh,integral_map hpost.aemeasurable hfh.aestronglyMeasurable]

lemma affine_poly_bound {F : (A → ℝ) → ℝ} {C : ℝ} {D : ℕ}
    (hC : 0 ≤ C) (h : ∀ Y, |F Y| ≤ C*(1+‖Y‖)^D)
    (m G E : A → ℝ) (b v : ℝ) (hE : ‖E‖ ≤ 1) :
    |F (m + b • G + v • E)| ≤ C * (1+‖m‖+|b|+|v|)^D * (1+‖G‖)^D := by
  refine (h _).trans ?_
  rw [mul_assoc,← mul_pow]
  refine mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) ?_ _) hC
  have hf := (norm_add_le (m+b • G) (v • E)).trans
    (add_le_add (norm_add_le m (b • G)) le_rfl)
  rw [norm_smul,norm_smul,Real.norm_eq_abs,Real.norm_eq_abs] at hf
  nlinarith [mul_le_mul_of_nonneg_left hE (abs_nonneg v),
    norm_nonneg G, abs_nonneg b, mul_nonneg (norm_nonneg m) (norm_nonneg G), mul_nonneg (abs_nonneg v) (norm_nonneg G)]


end TensorEngine.Programs.OuterNG.Transcript
