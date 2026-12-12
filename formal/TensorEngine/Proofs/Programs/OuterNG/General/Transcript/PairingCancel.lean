import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.PathRegularity
import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.CoordinateMean
import Mathlib.MeasureTheory.SpecificCodomains.Pi
import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.TaylorPair

/-! Coordinate averaging and weighted integration for centered entry laws. -/

open MeasureTheory ProbabilityTheory Set Filter
open scoped ENNReal Matrix

noncomputable section

namespace TensorEngine.Programs.OuterNG.Transcript

open OuterAS OuterRate

variable {M V n : ℕ}

open private mixLaw_memLp_norm from TensorEngine.Proofs.Programs.OuterNG.General.Transcript.PathRegularity

lemma memLp_mixLaw_id (E : EntryLaws M) (V n : ℕ) {r : ℝ} (hr : 1 ≤ r) :
    MemLp (id : MixDraw M V n → MixDraw M V n) (ENNReal.ofReal r) (mixLaw E V n) :=
  (memLp_norm_iff aestronglyMeasurable_id).1 (mixLaw_memLp_norm E hr)

lemma all_moment_polynomial {Ω : Type*} [NormedAddCommGroup Ω] [MeasurableSpace Ω]
    [BorelSpace Ω] [SecondCountableTopology Ω] (μ : Measure Ω) [IsFiniteMeasure μ]
    (hμ : ∀ r : ℝ, 1 ≤ r → MemLp (id : Ω → Ω) (ENNReal.ofReal r) μ)
    (C : ℝ) (D : ℕ) : Integrable (fun ω => C*(1+‖ω‖)^D) μ := by
  rcases Nat.eq_zero_or_pos D with rfl | hD
  · simpa using (integrable_const C : Integrable (fun _ : Ω => C) μ)
  have h := (memLp_const (1:ℝ) (μ := μ) (p := ENNReal.ofReal (D:ℝ))).add
    (hμ D (by exact_mod_cast hD)).norm
  have hLp : MemLp (fun ω : Ω => 1+‖ω‖) D μ := by
    change MemLp ((fun _ : Ω => (1:ℝ)) + fun ω => ‖id ω‖) D μ
    simpa only [ENNReal.ofReal_natCast] using h
  exact (hLp.integrable_norm_pow'.const_mul C).congr (ae_of_all _ fun ω => by
    dsimp only
    rw [Real.norm_of_nonneg (by positivity)])

set_option maxHeartbeats 600000 in
/-- A factor depending on all coordinates except e integrates independently of the e-th entry. -/
lemma integrate_coordinate_factor (E : EntryLaws M) (e : Idx M n)
    (H : PrimitiveDraw M V n → ℝ) (hH : Measurable H)
    (hupdate : ∀ z : PrimitiveDraw M V n, ∀ a,
      H (z.1, coordinateMean z.2 e a) = H z)
    {f : ℝ → ℝ} (hf : Measurable f) (hzero : ∫ x, f x ∂E.law n e = 0) :
    ∫ z, f (z.2 e) * H z ∂drawLaw E V n = 0 := by
  let X := Inputs V n
  let p := fun i : Idx M n => i ≠ e
  let U := (i : Subtype p) → ℝ
  let Z := (i : {i // ¬p i}) → ℝ
  let ν₀ := Measure.pi fun i : Subtype p => E.law n i
  let ν₁ := Measure.pi fun i : {i // ¬p i} => E.law n i
  let μ := Measure.pi fun _ : Fin n => stdPi V
  let equiv := MeasurableEquiv.piEquivPiSubtypeProd (fun _ : Idx M n => ℝ) p
  let ex := (MeasurableEquiv.refl X).prodCongr equiv
  let i₀ : {i // ¬p i} := ⟨e,by simp [p]⟩
  have hh : MeasurePreserving equiv (Univ.prodLaw (E.law n)) (ν₀.prod ν₁) :=
    measurePreserving_piEquivPiSubtypeProd (E.law n) p
  have hPres : MeasurePreserving ex (drawLaw E V n) (μ.prod (ν₀.prod ν₁)) := by
    refine ⟨ex.measurable,?_⟩
    change ((μ.prod (Univ.prodLaw (E.law n))).map (Prod.map id equiv)) = _
    rw [← Measure.map_prod_map _ _ measurable_id equiv.measurable,Measure.map_id,hh.map_eq]
  let ass := (MeasurableEquiv.prodAssoc : (X × U) × Z ≃ᵐ X × U × Z).symm
  have hAss : MeasurePreserving ass (μ.prod (ν₀.prod ν₁)) ((μ.prod ν₀).prod ν₁) :=
    (measurePreserving_prodAssoc μ ν₀ ν₁).symm _
  let ep := ex.trans ass
  have he : MeasurePreserving ep (drawLaw E V n) ((μ.prod ν₀).prod ν₁) := hAss.comp hPres
  let a : X × U → ℝ := fun z => H (z.1,equiv.symm (z.2,0))
  let g : Z → ℝ := fun z => f (z i₀)
  have hEq (z : (X × U) × Z) : f ((ep.symm z).2 e) * H (ep.symm z) = a z.1 * g z.2 := by
    change f ((equiv.symm (z.1.2,z.2)) e) *
      H (z.1.1,equiv.symm (z.1.2,z.2)) = _
    have h₁ : (equiv.symm (z.1.2,z.2)) e = z.2 i₀ := by
      simp [equiv,i₀,p,MeasurableEquiv.piEquivPiSubtypeProd]
    have h₂ : coordinateMean (equiv.symm (z.1.2,z.2)) e 0 = equiv.symm (z.1.2,0) := by
      funext j
      by_cases hj : j = e
      · subst j
        simp [coordinateMean,equiv,p,MeasurableEquiv.piEquivPiSubtypeProd]
      · simp [coordinateMean,equiv,p,hj,MeasurableEquiv.piEquivPiSubtypeProd]
    rw [h₁,← hupdate (z.1.1,equiv.symm (z.1.2,z.2)) 0,h₂]
    change g z.2 * a z.1 = a z.1 * g z.2
    exact mul_comm _ _
  have hJ : Measurable (fun z : PrimitiveDraw M V n => f (z.2 e)*H z) :=
    (hf.comp ((measurable_pi_apply e).comp measurable_snd)).mul hH
  rw [← (he.symm ep).integral_comp' (fun z : PrimitiveDraw M V n => f (z.2 e) * H z)]
  change (∫ z : (X × U) × Z, f ((ep.symm z).2 e) * H (ep.symm z) ∂(μ.prod ν₀).prod ν₁) = 0
  refine (integral_congr_ae (ae_of_all _ hEq)).trans ?_
  rw [integral_prod_mul]
  have hg : ∫ z, g z ∂ν₁ = 0 := by
    have hmap : ν₁.map (fun z : Z => z i₀) = E.law n e :=
      (measurePreserving_eval (fun i : {i // ¬p i} => E.law n i) i₀).map_eq
    rw [show g = (fun z : Z => f (z i₀)) from rfl, ← integral_map
      (measurable_pi_apply i₀).aemeasurable hf.aestronglyMeasurable,hmap,hzero]
  rw [hg,mul_zero]

def coordinateAverageDraw (a b : ℝ) (e : Idx M n) (r : ℝ) (z : MixDraw M V n) :
    PrimitiveDraw M V n :=
  (z.1.1,coordinateMean (a • z.1.2) e (r * (a * z.1.2 e)) + b • z.2)

lemma measurable_coordinateAverageDraw (a b : ℝ) (e : Idx M n) :
    Measurable (fun z : ℝ × MixDraw M V n => coordinateAverageDraw a b e z.1 z.2) := by
  refine measurable_snd.fst.fst.prodMk (measurable_pi_iff.2 fun j => ?_)
  by_cases hj : j = e
  · subst j
    simp only [coordinateAverageDraw,Pi.add_apply,coordinateMean,Function.update_self,Pi.smul_apply,
      smul_eq_mul]
    fun_prop
  · simp only [coordinateAverageDraw,Pi.add_apply,coordinateMean,Function.update_of_ne hj,Pi.smul_apply,
      smul_eq_mul]
    fun_prop

lemma coordinateMean_norm_le {a r : ℝ} (ha : |a| ≤ 1) (hr : |r| ≤ 1) (e : Idx M n) (T : Entries M n) :
    ‖coordinateMean (a • T) e (r * (a * T e))‖ ≤ ‖T‖ := by
  refine (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun j => ?_
  by_cases hj : j = e
  · subst j
    simp only [coordinateMean,Function.update_self,Real.norm_eq_abs,abs_mul]
    exact (mul_le_of_le_one_left (by positivity) hr).trans
      ((mul_le_of_le_one_left (abs_nonneg _) ha).trans (norm_le_pi_norm T e))
  · simp only [coordinateMean,Function.update_of_ne hj,Pi.smul_apply,smul_eq_mul,Real.norm_eq_abs,abs_mul]
    exact (mul_le_of_le_one_left (abs_nonneg _) ha).trans (norm_le_pi_norm T j)

lemma coordinateAverageDraw_norm_le {a b r : ℝ} (ha : |a| ≤ 1) (hb : |b| ≤ 1) (hr : |r| ≤ 1)
    (e : Idx M n) (z : MixDraw M V n) :
    ‖coordinateAverageDraw a b e r z‖ ≤ 2 * ‖z‖ := by
  have hT := (norm_snd_le z.1).trans (norm_fst_le z)
  have hX := (norm_fst_le z.1).trans (norm_fst_le z)
  have hG := norm_snd_le z
  refine norm_prod_le_iff.2 ⟨hX.trans (by linarith [norm_nonneg z]),?_⟩
  calc
    _ ≤ ‖coordinateMean (a • z.1.2) e (r*(a*z.1.2 e))‖ + ‖b • z.2‖ := norm_add_le _ _
    _ ≤ ‖z‖ + ‖z‖ := by
      exact add_le_add ((coordinateMean_norm_le ha hr e z.1.2).trans hT)
        (by rw [norm_smul,Real.norm_eq_abs]; exact (mul_le_of_le_one_left (norm_nonneg _) hb).trans hG)
    _ = _ := by ring

/-- Uniform integrability on the compact interpolation in the single coordinate mean. -/
lemma coordinate_integrable {F : PrimitiveDraw M V n → ℝ} (hF : Measurable F)
    (hpoly : ∃ C : ℝ, 0 ≤ C ∧ ∃ D : ℕ, ∀ y, |F y| ≤ C*(1+‖y‖)^D)
    (E : EntryLaws M) {ν : Measure ℝ} [IsFiniteMeasure ν]
    (hν : ∀ᵐ r ∂ν, |r| ≤ 1) {a b : ℝ} (ha : |a| ≤ 1) (hb : |b| ≤ 1)
    (e : Idx M n) {W : ℝ × MixDraw M V n → ℝ} (hW : Measurable W)
    (hWB : ∃ C : ℝ, 0 ≤ C ∧ ∃ D : ℕ, ∀ r, |r| ≤ 1 → ∀ z, |W (r,z)| ≤ C*(1+‖z‖)^D) :
    Integrable (fun z => W z * F (coordinateAverageDraw a b e z.1 z.2))
      (ν.prod (mixLaw E V n)) := by
  obtain ⟨C,hC,D,hFbound⟩ := hpoly
  obtain ⟨B,hB,K,hWbound⟩ := hWB
  have hI := (all_moment_polynomial (mixLaw E V n) (fun r hr => memLp_mixLaw_id E V n hr)
    (B*C*2^D) (K+D)).comp_snd ν
  refine hI.mono' (hW.mul (hF.comp (measurable_coordinateAverageDraw a b e))).aestronglyMeasurable ?_
  have hν' : ∀ᵐ z ∂ν.prod (mixLaw E V n), |z.1| ≤ 1 :=
    (Measure.ae_prod_iff_ae_ae (p := fun z : ℝ × MixDraw M V n => |z.1| ≤ 1)
      (measurableSet_le measurable_fst.abs measurable_const)).2
      (hν.mono fun _ hr => ae_of_all _ fun _ => hr)
  filter_upwards [hν'] with z hz
  rw [Real.norm_eq_abs,abs_mul]
  have hN : 1+‖coordinateAverageDraw a b e z.1 z.2‖ ≤ 2*(1+‖z.2‖) := by
    linarith [coordinateAverageDraw_norm_le ha hb hz e z.2]
  calc
    _ ≤ (B*(1+‖z.2‖)^K)*(C*(2*(1+‖z.2‖))^D) :=
      mul_le_mul (hWbound z.1 hz z.2)
        ((hFbound _).trans (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) hN _) hC))
        (abs_nonneg _) (by positivity)
    _ = _ := by simp only [pow_add,mul_pow]; ring


lemma coordinate_integrable_fixed {F : PrimitiveDraw M V n → ℝ} (hF : Measurable F)
    (hpoly : ∃ C : ℝ, 0 ≤ C ∧ ∃ D : ℕ, ∀ y, |F y| ≤ C*(1+‖y‖)^D)
    (E : EntryLaws M) {a b r : ℝ} (ha : |a| ≤ 1) (hb : |b| ≤ 1) (hr : |r| ≤ 1)
    (e : Idx M n) {W : MixDraw M V n → ℝ} (hW : Measurable W)
    (hWB : ∃ C : ℝ, 0 ≤ C ∧ ∃ D : ℕ, ∀ z, |W z| ≤ C*(1+‖z‖)^D) :
    Integrable (fun z => W z * F (coordinateAverageDraw a b e r z)) (mixLaw E V n) := by
  have hν : ∀ᵐ t ∂(Measure.dirac r), |t| ≤ 1 := by simpa using hr
  have h := coordinate_integrable hF hpoly E hν ha hb e (hW.comp measurable_snd)
    (by obtain ⟨C,hC,D,hD⟩ := hWB; exact ⟨C,hC,D,fun _ _ => hD⟩)
  simpa only [ae_dirac_eq,Filter.eventually_pure,Function.comp_apply] using ((integrable_prod_iff h.aestronglyMeasurable).1 h).1

set_option maxHeartbeats 1500000 in
lemma coordinate_taylor_cancel {F : PrimitiveDraw M V n → ℝ} (hF : Measurable F)
    (hpoly : ∃ C : ℝ, 0 ≤ C ∧ ∃ D : ℕ, ∀ y, |F y| ≤ C*(1+‖y‖)^D)
    (E : EntryLaws M) {a b : ℝ} (ha : |a| ≤ 1) (hb : 0 < b) (hb₁ : |b| ≤ 1)
    (e : Idx M n) :
    (Integrable (fun z => (b*z.1.2 e-a*z.2 e)*F (z.1.1,a • z.1.2+b • z.2)) (mixLaw E V n)) ∧
    (IntervalIntegrable (fun r => ∫ z, let u := z.2 e
      let x := a*u
      (u*x^2*(1-r)-a*x)*iteratedDeriv 2 (meanTest F z.1 (a • z.2) b e) (r*x) ∂drawLaw E V n)
      volume 0 1) ∧
    (∫ z, (b*z.1.2 e-a*z.2 e)*F (z.1.1,a • z.1.2+b • z.2) ∂mixLaw E V n) =
      b*∫ r in (0:ℝ)..1, ∫ z, let u := z.2 e
        let x := a*u
        (u*x^2*(1-r)-a*x)*iteratedDeriv 2 (meanTest F z.1 (a • z.2) b e) (r*x) ∂drawLaw E V n := by
  let μ := drawLaw E V n
  let γ := stdG (Idx M n)
  let ν := (volume : Measure ℝ).restrict (Ioc 0 1)
  haveI : IsFiniteMeasure ν := ⟨by simp [ν, Real.volume_Ioc]⟩
  let u := fun z : PrimitiveDraw M V n => z.2 e
  let x := fun z => a*u z
  let H := fun z : PrimitiveDraw M V n => meanTest F z.1 (a • z.2) b e
  let G := fun (r : ℝ) (z : MixDraw M V n) => coordinateAverageDraw a b e r z
  let w := fun r z => u z*(x z)^2*(1-r)-a*x z
  let f₀ := fun z : MixDraw M V n => (b*u z.1-a*z.2 e)*F (G 1 z)
  let f₁ := fun z : MixDraw M V n => u z.1 * F (G 0 z)
  let f₂ := fun z : MixDraw M V n => (a*((u z.1)^2-1)*z.2 e/b) * F (G 0 z)
  let f₃ := fun z : ℝ × MixDraw M V n => w z.1 z.2.1 * (z.2.2 e ^ 2-1)/b^2 * F (G z.1 z.2)
  have hJun (r : ℝ) : Measurable (G r) :=
    (measurable_coordinateAverageDraw a b e).comp (measurable_const.prodMk measurable_id)
  have hφ (z : PrimitiveDraw M V n) : ∃ C : ℝ, ∃ D : ℕ, ∀ Y, |F (z.1,Y)| ≤ C*(1+‖Y‖)^D := by
    obtain ⟨C,hC,D,hD⟩ := hpoly
    refine ⟨C*(1+‖z.1‖)^D,D,fun Y => (hD _).trans ?_⟩
    have h : 1+‖(z.1,Y)‖ ≤ (1+‖z.1‖)*(1+‖Y‖) := by
      rw [Prod.norm_def]
      have hh : max ‖z.1‖ ‖Y‖ ≤ ‖z.1‖+‖Y‖ :=
        max_le (le_add_of_nonneg_right (norm_nonneg _)) (le_add_of_nonneg_left (norm_nonneg _))
      nlinarith [mul_nonneg (norm_nonneg z.1) (norm_nonneg Y)]
    rw [mul_assoc,←mul_pow]
    exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) h D) hC
  have hnorm (z : MixDraw M V n) : |u z.1| ≤ ‖z‖ ∧ |z.2 e| ≤ ‖z‖ :=
    ⟨(norm_le_pi_norm z.1.2 e).trans ((norm_snd_le z.1).trans (norm_fst_le z)),
      (norm_le_pi_norm z.2 e).trans (norm_snd_le z)⟩
  have hw_bound {r : ℝ} (hr : |r| ≤ 1) (z : MixDraw M V n) :
      |w r z.1| ≤ 3*(1+‖z‖)^3 := by
    have hA : |x z.1| ≤ 1+‖z‖ := by
      rw [show x z.1 = a * u z.1 from rfl,abs_mul]
      exact (mul_le_of_le_one_left (abs_nonneg _) ha).trans (by linarith [(hnorm z).1])
    have hU : |u z.1| ≤ 1+‖z‖ := by linarith [(hnorm z).1]
    have h₁ : |1-r| ≤ 2 := (abs_sub _ _).trans (by rw [abs_one]; linarith)
    have h₂ : |u z.1| * |x z.1|^2 ≤ (1+‖z‖)*(1+‖z‖)^2 :=
      mul_le_mul hU (pow_le_pow_left₀ (abs_nonneg _) hA 2) (by positivity) (by positivity)
    calc
      _ ≤ |u z.1| * |x z.1|^2 * |1-r| + |a| * |x z.1| :=
        (abs_sub _ _).trans_eq (by simp only [abs_mul,abs_pow])
      _ ≤ (1+‖z‖)*(1+‖z‖)^2*2 + 1*(1+‖z‖) :=
        add_le_add (mul_le_mul h₂ h₁ (abs_nonneg _) (by positivity))
          (mul_le_mul ha hA (abs_nonneg _) zero_le_one)
      _ ≤ _ := by
        have ht : 1 ≤ 1+‖z‖ := by linarith [norm_nonneg z]
        have hh : 1+‖z‖ ≤ (1+‖z‖)^3 := le_self_pow₀ ht (by norm_num)
        nlinarith
  have hsq (s t : ℝ) (ht : 0 ≤ t) (hs : |s| ≤ t) : |s^2-1| ≤ (1+t)^2 := by
    have hh := (pow_le_pow_left₀ (abs_nonneg _) hs 2)
    rw [sq_abs] at hh
    exact (abs_sub _ _).trans (by rw [abs_of_nonneg (sq_nonneg s),abs_one]; nlinarith)
  have hf₀ : Integrable f₀ (mixLaw E V n) := coordinate_integrable_fixed hF hpoly E ha hb₁
    (by norm_num) e (by dsimp [u]; fun_prop) (by
      refine ⟨2,by norm_num,1,fun z => ?_⟩
      refine (abs_sub _ _).trans ?_
      rw [abs_mul,abs_mul,pow_one]
      calc
        _ ≤ 1*‖z‖ + 1*‖z‖ := by gcongr; exact (hnorm z).1; exact (hnorm z).2
        _ ≤ _ := by linarith)
  have hf₁ : Integrable f₁ (mixLaw E V n) := coordinate_integrable_fixed hF hpoly E ha hb₁
    (by norm_num) e (by dsimp [u]; fun_prop)
    ⟨1,zero_le_one,1,fun z => by simpa using (hnorm z).1.trans (le_add_of_nonneg_left zero_le_one)⟩
  have hf₂ : Integrable f₂ (mixLaw E V n) := coordinate_integrable_fixed hF hpoly E ha hb₁
    (by norm_num) e (by dsimp [u]; fun_prop) (by
      refine ⟨1/b,by positivity,3,fun z => ?_⟩
      rw [abs_div,abs_of_pos hb,abs_mul,abs_mul]
      calc
        _ ≤ (1*(1+‖z‖)^2*(1+‖z‖))/b := by
          gcongr
          · exact hsq _ _ (norm_nonneg _) (hnorm z).1
          · linarith [(hnorm z).2]
        _ = _ := by ring)
  have hr : ∀ᵐ r ∂ν, |r| ≤ 1 := (ae_restrict_mem measurableSet_Ioc).mono fun r hr => by
    rw [abs_of_nonneg hr.1.le]
    exact hr.2
  have hf₃ : Integrable f₃ (ν.prod (mixLaw E V n)) := coordinate_integrable hF hpoly E hr ha hb₁ e
    (by dsimp [w,x,u]; fun_prop) (by
      refine ⟨3/b^2,by positivity,5,fun r hr z => ?_⟩
      rw [abs_div,abs_of_nonneg (sq_nonneg b),abs_mul]
      calc
        _ ≤ ((3*(1+‖z‖)^3)*(1+‖z‖)^2)/b^2 := by
          gcongr
          · exact hw_bound hr z
          · exact hsq _ _ (norm_nonneg _) (hnorm z).2
        _ = _ := by ring)
  have hf₃' : Integrable (fun z : (ℝ × PrimitiveDraw M V n) × Entries M n =>
      f₃ (z.1.1,(z.1.2,z.2))) ((ν.prod μ).prod γ) :=
    (measurePreserving_prodAssoc ν μ γ).integrable_comp_of_integrable hf₃
  have h0 (r z) : H z (r*x z) = ∫ g, F (G r (z,g)) ∂γ := rfl
  have h1 (r z) : b * deriv (H z) (r*x z) = ∫ g, g e * F (G r (z,g)) ∂γ :=
    (meanTest_jet_at F hF z.1 (hφ z) (a • z.2) hb e (r*x z)).1
  have h2 (r z) : b^2 * iteratedDeriv 2 (H z) (r*x z) =
      ∫ g, (g e^2-1)*F (G r (z,g)) ∂γ :=
    (meanTest_jet_at F hF z.1 (hφ z) (a • z.2) hb e (r*x z)).2
  let J := fun r z => w r z * iteratedDeriv 2 (H z) (r*x z)
  have hJ (r z) : J r z = ∫ g, f₃ (r,(z,g)) ∂γ := by
    dsimp only [J,f₃]
    have hv := (eq_div_iff (pow_ne_zero 2 hb.ne')).2 ((mul_comm _ _).trans (h2 r z))
    rw [hv,show w r z * ((∫ g, (g e^2-1)*F (G r (z,g)) ∂γ) / b^2) =
      (w r z/b^2) * ∫ g, (g e^2-1)*F (G r (z,g)) ∂γ by ring, ←integral_const_mul]
    apply integral_congr_ae
    exact ae_of_all _ fun _ => by ring
  have hJI : Integrable (Function.uncurry J) (ν.prod μ) := by
    refine hf₃'.integral_prod_left.congr (ae_of_all _ fun z => ?_)
    exact (hJ z.1 z.2).symm
  have hswap : (∫ z, (∫ r in (0:ℝ)..1, J r z) ∂μ) =
      ∫ r in (0:ℝ)..1, ∫ z, J r z ∂μ := by
    simp_rw [intervalIntegral.integral_of_le (by norm_num : (0:ℝ) ≤ 1)]
    exact (integral_integral_swap hJI).symm
  have hC₀ (z : PrimitiveDraw M V n) : H z 0 = ∫ g, F (G 0 (z,g)) ∂γ := by simpa using h0 0 z
  have hC₁ (z : PrimitiveDraw M V n) :
      deriv (H z) 0 = (∫ g, g e*F (G 0 (z,g)) ∂γ)/b := by
    apply (eq_div_iff hb.ne').2
    simpa [mul_comm] using h1 0 z
  have hφm : Measurable (fun z => H z 0) := by
    simp_rw [hC₀]
    exact ((hF.comp (hJun 0)).stronglyMeasurable.integral_prod_right').measurable
  have hφm' : Measurable (fun z => deriv (H z) 0) := by
    simp_rw [hC₁]
    exact (((measurable_pi_apply e).comp measurable_snd).mul (hF.comp (hJun 0))).stronglyMeasurable
      |>.integral_prod_right' |>.measurable |>.div_const b
  have hinv (z : PrimitiveDraw M V n) (v : ℝ) :
      H (z.1, coordinateMean z.2 e v) = H z := by
    have hMean : a • coordinateMean z.2 e v = coordinateMean (a • z.2) e (a*v) := by
      funext i
      by_cases hi : i = e
      · subst i
        simp [coordinateMean]
      · simp [coordinateMean,Function.update_of_ne hi]
    change meanTest F z.1 (a • coordinateMean z.2 e v) b e = _
    rw [hMean, meanTest_update]
  have hzer₀ : ∫ z, u z*H z 0 ∂μ = 0 :=
    integrate_coordinate_factor E e _ hφm (fun z y => congrFun (hinv z y) 0)
      measurable_id (E.std n e).mean
  have hzer₁ : ∫ z, a*((u z)^2-1)*deriv (H z) 0 ∂μ = 0 := by
    have hStd := E.std n e
    have hh : (∫ t, t^2-1 ∂E.law n e) = 0 := by
      rw [integral_sub hStd.int (integrable_const _), hStd.var,integral_const,probReal_univ,one_smul,sub_self]
    have hh' := integrate_coordinate_factor E e (fun z => deriv (H z) 0) hφm'
      (fun z y => congrFun (congrArg deriv (hinv z y)) 0) (f := fun t => a*(t^2-1))
      (by fun_prop) (by rw [integral_const_mul,hh,mul_zero])
    exact hh'
  have hZ (z : PrimitiveDraw M V n) : coordinateMean (a • z.2) e (x z) = a • z.2 := by
    funext i
    by_cases hi : i = e
    · subst i
      simp [coordinateMean,x,u]
    · simp [coordinateMean,Function.update_of_ne hi]
  have hG₁ (z : MixDraw M V n) : G 1 z = (z.1.1,a • z.1.2 + b • z.2) := by
    dsimp [G,coordinateAverageDraw]
    rw [one_mul,hZ]
  have hf₁' : Integrable (fun z => u z*H z 0) μ := by
    refine hf₁.integral_prod_left.congr (ae_of_all _ fun z => ?_)
    change (∫ g, f₁ (z,g) ∂γ) = u z*H z 0
    rw [hC₀,←integral_const_mul]
  have hf₂' : Integrable (fun z => a*((u z)^2-1)*deriv (H z) 0) μ := by
    refine hf₂.integral_prod_left.congr (ae_of_all _ fun z => ?_)
    change (∫ g, f₂ (z,g) ∂γ) = a*((u z)^2-1)*deriv (H z) 0
    rw [hC₁,show a*((u z)^2-1)*((∫ g, g e*F (G 0 (z,g)) ∂γ)/b) =
      (a*((u z)^2-1)/b)*(∫ g, g e*F (G 0 (z,g)) ∂γ) by ring,←integral_const_mul]
    exact integral_congr_ae (ae_of_all _ fun _ => by dsimp [f₂]; ring)
  have hprod : ∀ᵐ z ∂μ, (∫ g, f₀ (z,g) ∂γ) =
      b*(u z*H z (x z)-a*deriv (H z) (x z)) := by
    have hi (W : MixDraw M V n → ℝ) (hW : Measurable W)
        (hWB : ∀ z, |W z| ≤ (1+‖z‖)^1) := coordinate_integrable_fixed hF hpoly E ha hb₁
      (show |(1:ℝ)| ≤ 1 by norm_num) e hW ⟨1,zero_le_one,1,fun z => by simpa only [one_mul] using hWB z⟩
    have hI₁ := hi (fun _ => 1) measurable_const (by intro z; simp)
    have hI₂ := hi (fun z => z.2 e) ((measurable_pi_apply e).comp measurable_snd)
      (fun z => by simpa using (hnorm z).2.trans (le_add_of_nonneg_left zero_le_one))
    filter_upwards [(integrable_prod_iff hI₁.aestronglyMeasurable).1 hI₁ |>.1,
      (integrable_prod_iff hI₂.aestronglyMeasurable).1 hI₂ |>.1] with z hz₁ hz₂
    have hi₁ : Integrable (fun g => F (G 1 (z,g))) γ := by
      change Integrable (fun g => F (coordinateAverageDraw a b e 1 (z,g))) (matsLaw M n)
      simpa only [one_mul] using hz₁
    have hi₂ : Integrable (fun g => g e * F (G 1 (z,g))) γ := hz₂
    change (∫ g, (b*u z-a*g e)*F (G 1 (z,g)) ∂γ) = _
    simp_rw [sub_mul,mul_assoc]
    rw [integral_sub ((hi₁.const_mul (u z)).const_mul b) (hi₂.const_mul a),
      integral_const_mul,integral_const_mul,integral_const_mul,←h0 1 z,←h1 1 z,one_mul]
    ring
  have hT (z : PrimitiveDraw M V n) : b*(u z*H z (x z)-a*deriv (H z) (x z)) =
      b*(u z*H z 0+a*((u z)^2-1)*deriv (H z) 0) + b*∫ r in (0:ℝ)..1, J r z :=
    taylor_pairing (meanTest_score hF z.1 (hφ z) (a • z.2) hb e).1 a b (u z)
  have hintJ : Integrable (fun z => ∫ r in (0:ℝ)..1, J r z) μ := by
    simp_rw [intervalIntegral.integral_of_le (by norm_num : (0:ℝ) ≤ 1)]
    exact hJI.swap.integral_prod_left
  refine ⟨?_, ?_, ?_⟩
  · simpa only [f₀,hG₁,u] using hf₀
  · exact (intervalIntegrable_iff_integrableOn_Ioc_of_le (by norm_num : (0:ℝ) ≤ 1)).2 hJI.integral_prod_left
  · simp_rw [←hG₁]
    change (∫ z, f₀ z ∂μ.prod γ) = b*∫ r in (0:ℝ)..1, ∫ z, J r z ∂μ
    have hi₀ : Integrable f₀ (μ.prod γ) := hf₀
    rw [integral_prod _ hi₀,integral_congr_ae hprod,←hswap]
    simp_rw [hT]
    have hA : Integrable (fun z => b*(u z*H z 0+a*((u z)^2-1)*deriv (H z) 0)) μ :=
      (hf₁'.add hf₂').const_mul b
    have hB : Integrable (fun z => b*∫ r in (0:ℝ)..1, J r z) μ := hintJ.const_mul b
    rw [integral_add hA hB,integral_const_mul,integral_const_mul,integral_add hf₁' hf₂',
      hzer₀,hzer₁,add_zero,mul_zero,zero_add]

end TensorEngine.Programs.OuterNG.Transcript
