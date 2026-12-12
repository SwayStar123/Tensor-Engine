import Mathlib.Probability.ProductMeasure
import TensorEngine.Proofs.Programs.Measurable.RowConcentration
import TensorEngine.Proofs.Programs.Measurable.Design
import TensorEngine.Proofs.Programs.K4
import TensorEngine.Proofs.Programs.Stability.Tail
import TensorEngine.Proofs.DepthRay.Flip
import TensorEngine.Proofs.Elementwise
import TensorEngine.Proofs.GaussMoments
import TensorEngine.Proofs.BorelFeedback.Envelope

open Set Filter MeasureTheory ProbabilityTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

set_option maxHeartbeats 800000

open Programs

variable {d m : ℕ}

private lemma cos_gaussian (a : ℝ) (v : NNReal) :
    (∫ y, Real.cos (a+y) ∂gaussianReal 0 v) = Real.cos a * Real.exp (-(v : ℝ)/2) := by
  have hi : Integrable (fun x : ℝ => Complex.exp ((1 : ℂ) * x * Complex.I)) (gaussianReal a v) := by
    apply Integrable.of_bound (by fun_prop) 1
    exact Eventually.of_forall fun x => by simp [Complex.norm_exp]
  have h := congrArg (RCLike.re : ℂ → ℝ) (charFun_gaussianReal (μ := a) (v := v) 1)
  rw [charFun_apply_real,Complex.ofReal_one,← integral_re hi] at h
  have hmap : (gaussianReal 0 v).map (fun y => a+y) = gaussianReal a v := by
    simpa using gaussianReal_map_const_add (μ := 0) (v := v) a
  have hcos : (∫ x, Real.cos x ∂gaussianReal a v) = Real.cos a * Real.exp (-(v : ℝ)/2) := by
    simpa [Complex.exp_re,neg_div,mul_comm] using h
  rw [← hmap,integral_map (by fun_prop) (by fun_prop)] at hcos
  exact hcos

private def second (x : Row d) := (∑ i, x i ^ 2) / (d : ℝ)

private def wave (γ a s : ℝ) := Real.cos (γ*s) * Real.exp (-(a*s)/2)

private lemma wave_bound {γ a : ℝ} (hγ : 0 ≤ γ) (ha : a ∈ Set.Icc (0:ℝ) 1) {s : ℝ} (hs : 0 ≤ s) :
    |wave γ a s - wave γ a 1| ≤ (γ+1)*|s-1| := by
  have hp := mul_nonneg ha.1 hs
  have he : |Real.exp (-(a*s)/2)| ≤ 1 := by
    rw [abs_of_pos (Real.exp_pos _),Real.exp_le_one_iff]
    linarith
  have hc : |Real.cos (γ*s) - Real.cos (γ*1)| ≤ γ*|s-1| := by
    refine (Real.abs_cos_sub_cos_le _ _).trans_eq ?_
    rw [← mul_sub,abs_mul,abs_of_nonneg hγ]
  have hd : |Real.exp (-(a*s)/2)-Real.exp (-(a*1)/2)| ≤ |s-1| := by
    refine (abs_exp_sub_exp_le_of_nonpos (by linarith) (by linarith [ha.1])).trans ?_
    rw [show -(a*s)/2 - -(a*1)/2 = -(a/2)*(s-1) by ring,abs_mul,abs_neg,
      abs_of_nonneg (by linarith [ha.1] : 0 ≤ a/2)]
    exact mul_le_of_le_one_left (abs_nonneg _) (by linarith [ha.2])
  unfold wave
  rw [show ∀ x y z w : ℝ, x*y-z*w = (x-z)*y+z*(y-w) from fun _ _ _ _ => by ring]
  refine (abs_add_le _ _).trans ?_
  rw [abs_mul,abs_mul,add_mul,one_mul]
  exact add_le_add ((mul_le_of_le_one_right (abs_nonneg _) he).trans hc)
    ((mul_le_of_le_one_left (abs_nonneg _) (Real.abs_cos_le_one _)).trans hd)

private lemma wave_error (hd : 0 < d) {γ a : ℝ} (hγ : 0 ≤ γ) (ha : a ∈ Set.Icc (0:ℝ) 1) :
    |(∫ x, wave γ a (second x) ∂stdPi d) - wave γ a 1| ≤ (γ+1)*√(2/(d:ℝ)) := by
  have hh := Limits.pi_avg _ (Limits.memLp_sq_gaussianReal 1) hd
  have hm : MemLp second 2 (stdPi d) := hh.1
  have hμ : ∫ x, second x ∂stdPi d = 1 :=
    hh.2.1.trans (by simpa using integral_sq_gaussianReal_zero 1)
  have hv : variance second (stdPi d) = 2/(d:ℝ) :=
    hh.2.2.trans (by simp [Limits.variance_sq_gaussianReal])
  rw [variance_eq_integral hm.aestronglyMeasurable.aemeasurable,hμ] at hv
  have hL : MemLp (fun x => second x - 1) 2 (stdPi d) := hm.sub (memLp_const 1)
  have hI := DepthRay.integral_mul_le_sqrt hL.abs (memLp_const (μ := stdPi d) (p := 2) (1 : ℝ))
  change (∫ x, |second x - 1| * 1 ∂stdPi d) ≤
    √(∫ x, |second x - 1| ^ 2 ∂stdPi d) * √(∫ _ : Row d, (1 : ℝ)^2 ∂stdPi d) at hI
  simp only [mul_one,sq_abs,hv,one_pow,integral_const,probReal_univ,one_smul,Real.sqrt_one] at hI
  have hW : Integrable (fun x => wave γ a (second x)) (stdPi d) := by
    apply Integrable.of_bound (by unfold wave second; fun_prop) 1
    refine ae_of_all _ fun x => ?_
    have hn : 0 ≤ a * second x := mul_nonneg ha.1 (by unfold second; positivity)
    rw [Real.norm_eq_abs,wave,abs_mul,abs_of_pos (Real.exp_pos _)]
    exact (mul_le_of_le_one_right (abs_nonneg _) (Real.exp_le_one_iff.2 (by linarith))).trans
      (Real.abs_cos_le_one _)
  have hi := hL.integrable (by norm_num)
  have hw : (∫ _ : Row d, wave γ a 1 ∂stdPi d) = wave γ a 1 := by simp
  rw [← hw,← integral_sub hW (integrable_const _)]
  refine abs_integral_le_integral_abs.trans ((integral_mono (hW.sub (integrable_const _)).abs
    (hi.abs.const_mul (γ+1)) (fun x => wave_bound hγ ha (by unfold second; positivity))).trans ?_)
  rw [integral_const_mul]
  exact mul_le_mul_of_nonneg_left hI (by positivity)

/-- One column on the return pass, normalized at the input width of each instruction. -/
def returnColumn (j : Fin m) (W : Fin d → Row m) : ℝ :=
  (∑ i, W i j * Ops.linear (1 / √(m:ℝ)) W (fun _ => 1) i) / √(d:ℝ)

private def replaceColumn (j : Fin m) (z : Row d × (Fin d × Fin m → ℝ)) (i : Fin d) (l : Fin m) :=
  if l = j then z.1 i else z.2 (i,l)

private lemma replacement_law (j : Fin m) :
    ((stdPi d).prod (stdG (Fin d × Fin m))).map (replaceColumn j) = Limits.weightLaw d m := by
  let e := (MeasurableEquiv.sumPiEquivProdPi (fun _ : Fin d ⊕ (Fin d × Fin m) => ℝ)).symm
  have he : ((stdPi d).prod (stdG (Fin d × Fin m))).map e = stdG (Fin d ⊕ (Fin d × Fin m)) :=
    (measurePreserving_sumPiEquivProdPi_symm (X := fun _ : Fin d ⊕ (Fin d × Fin m) => ℝ)
      (fun _ => gaussianReal 0 1)).map_eq
  let κ (a : Fin d × Fin m) : Fin d ⊕ (Fin d × Fin m) := if a.2 = j then .inl a.1 else .inr a
  have hk : Function.Injective κ := by
    rintro ⟨i,l⟩ ⟨i',l'⟩
    by_cases h : l = j <;> by_cases h' : l' = j <;> simp [κ,h,h']
  let R (x : Fin d ⊕ (Fin d × Fin m) → ℝ) (i : Fin d × Fin m) := x (κ i)
  have hR : Measurable R := measurable_pi_iff.2 fun i => measurable_pi_apply (κ i)
  let E := MeasurableEquiv.curry (Fin d) (Fin m) ℝ
  have heq : replaceColumn (d := d) j = E ∘ R ∘ e := by
    funext z i l
    change (if l = j then z.1 i else z.2 (i,l)) = e z (κ (i,l))
    simp only [κ]
    split <;> rfl
  rw [heq, ← Measure.map_map E.measurable (hR.comp e.measurable), ← Measure.map_map hR e.measurable, he,
    show (stdG (Fin d ⊕ (Fin d × Fin m))).map R = _ from stdG_map_comp hk]
  unfold stdG Limits.weightLaw
  rw [← Measure.infinitePi_eq_pi]
  simpa only [Measure.infinitePi_eq_pi] using
    Measure.infinitePi_map_curry (fun (_ : Fin d) (_ : Fin m) => gaussianReal 0 1)

/-- Expose column j; all other columns contribute a single independent Gaussian linear form. -/
private lemma conditional_wave (hd : 0 < d) (hm : 0 < m) (j : Fin m) (x : Row d) :
    (∫ w, Real.cos (returnColumn j (replaceColumn j (x,w))) ∂stdG (Fin d × Fin m)) =
      wave √((d:ℝ)/m) (1-1/(m:ℝ)) (second x) := by
  let c (a : Fin d × Fin m) := if a.2 = j then 0 else x a.1 / √(m:ℝ) / √(d:ℝ)
  let a := √((d:ℝ)/m) * second x
  have hd' : 0 < (d:ℝ) := by exact_mod_cast hd
  have hm' : 0 < (m:ℝ) := by exact_mod_cast hm
  have he (w : Fin d × Fin m → ℝ) :
      returnColumn j (replaceColumn j (x,w)) = a + ∑ b, w b * c b := by
    have ha : a = ∑ i, x i ^ 2 / √(m:ℝ) / √(d:ℝ) := by
      unfold a second
      rw [← Finset.sum_div,← Finset.sum_div,Real.sqrt_div hd'.le]
      field_simp [Real.sqrt_ne_zero'.2 hd',Real.sqrt_ne_zero'.2 hm'] <;>
        simp [Real.sq_sqrt hd'.le] <;> ring
    rw [ha,Fintype.sum_prod_type,← Finset.sum_add_distrib,returnColumn,Finset.sum_div]
    refine Finset.sum_congr rfl fun i _ => ?_
    have hsplit : (∑ l, replaceColumn j (x,w) i l) = x i + ∑ l : Fin m, if l = j then 0 else w (i,l) := by
      have hdiag : (∑ l : Fin m, if l = j then x i else 0) = x i := by simp
      conv_rhs => lhs; rw [← hdiag]
      rw [← Finset.sum_add_distrib]
      apply Finset.sum_congr rfl
      intro l _
      unfold replaceColumn
      split <;> simp
    rw [Ops.linear_apply]
    simp only [mul_one,hsplit,show replaceColumn j (x,w) i j = x i from ite_eq_left rfl]
    rw [add_mul,mul_add,add_div]
    congr 1
    · ring
    · rw [Finset.sum_mul,Finset.mul_sum,Finset.sum_div]
      refine Finset.sum_congr rfl fun l _ => ?_
      dsimp only [c]
      split <;> ring
  have hv : ∑ b, c b ^ 2 = (1-1/(m:ℝ))*second x := by
    rw [Fintype.sum_prod_type,second,Finset.sum_div,Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    let y := (x i / √(m:ℝ) / √(d:ℝ))^2
    have he (l : Fin m) : c (i,l) ^ 2 = y - if l = j then y else 0 := by
      by_cases hl : l = j <;> simp [c,hl,y]
    simp_rw [he]
    rw [Finset.sum_sub_distrib]
    simp [y,div_pow,Real.sq_sqrt hd'.le,Real.sq_sqrt hm'.le]
    field_simp
  simp_rw [he]
  have h := cos_gaussian a (∑ b, c b ^ 2).toNNReal
  have hw : Measurable (fun w : Fin d × Fin m → ℝ => ∑ b, w b * c b) :=
    Finset.measurable_sum _ fun b _ => (measurable_pi_apply b).mul_const _
  rw [← Stab.map_sum_gaussian,integral_map hw.aemeasurable (by fun_prop),
    Real.coe_toNNReal _ (by positivity),hv] at h
  exact h

lemma measurable_returnColumn (j : Fin m) : Measurable (returnColumn (d := d) j) := by
  unfold returnColumn
  simp only [Ops.linear_apply]
  fun_prop

lemma integral_return_cos (hd : 0 < d) (hm : 0 < m) (j : Fin m) :
    (∫ W, Real.cos (returnColumn j W) ∂Limits.weightLaw d m) =
      ∫ x, wave √((d:ℝ)/m) (1-1/(m:ℝ)) (second x) ∂stdPi d := by
  have hr : Measurable (replaceColumn (d := d) j) := by
    refine measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun l => ?_
    unfold replaceColumn
    split_ifs <;> fun_prop
  have h : Measurable (fun W : Fin d → Row m => Real.cos (returnColumn j W)) :=
    Real.continuous_cos.measurable.comp (measurable_returnColumn j)
  have hi : Integrable (fun z => Real.cos (returnColumn j (replaceColumn j z)))
      ((stdPi d).prod (stdG (Fin d × Fin m))) :=
    Integrable.of_bound (h.comp hr).aestronglyMeasurable 1
      (ae_of_all _ fun _ => by rw [Real.norm_eq_abs]; exact Real.abs_cos_le_one _)
  rw [← replacement_law j,integral_map hr.aemeasurable h.aestronglyMeasurable,integral_prod _ hi]
  exact integral_congr_ae (ae_of_all _ (conditional_wave hd hm j))

lemma return_cos_error (hd : 0 < d) (hm : 0 < m) :
    |(∫ W, Programs.Measurable.winAvg m (fun j => Real.cos (returnColumn j W)) ∂Limits.weightLaw d m) -
      Real.cos √((d:ℝ)/m) * Real.exp (-(1-1/(m:ℝ))/2)| ≤ √(2/(m:ℝ)) + √(2/(d:ℝ)) := by
  have hd' : 0 < (d:ℝ) := by exact_mod_cast hd
  have hm' : 0 < (m:ℝ) := by exact_mod_cast hm
  have hi (j : Fin m) : Integrable (fun W => Real.cos (returnColumn j W)) (Limits.weightLaw d m) :=
    Integrable.of_bound (Real.continuous_cos.measurable.comp (measurable_returnColumn j)).aestronglyMeasurable
      1 (ae_of_all _ fun _ => by rw [Real.norm_eq_abs]; exact Real.abs_cos_le_one _)
  have ha : 1-1/(m:ℝ) ∈ Set.Icc (0:ℝ) 1 :=
    ⟨sub_nonneg.2 (div_le_one_of_le₀ (by exact_mod_cast hm) hm'.le),sub_le_self _ (by positivity)⟩
  have h := wave_error hd (Real.sqrt_nonneg ((d:ℝ)/m)) ha
  have hs : √((d:ℝ)/m) * √(2/(d:ℝ)) = √(2/(m:ℝ)) := by
    rw [← Real.sqrt_mul (by positivity)]
    congr 1
    field_simp
  have hw (γ a : ℝ) : wave γ a 1 = Real.cos γ * Real.exp (-a/2) := by simp [wave]
  rw [hw, add_mul, hs, one_mul] at h
  simp only [Programs.Measurable.winAvg_self]
  rw [integral_const_mul,integral_finsetSum _ (fun j _ => hi j)]
  simp only [integral_return_cos hd hm,Finset.sum_const,Finset.card_univ,Fintype.card_fin,nsmul_eq_mul,
    inv_mul_cancel_left₀ hm'.ne']
  exact h

end TensorEngine.BorelFeedback.VarDim
