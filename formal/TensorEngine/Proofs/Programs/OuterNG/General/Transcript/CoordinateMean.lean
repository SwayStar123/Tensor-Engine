import Mathlib.Analysis.Calculus.ContDiff.Deriv
import Mathlib.Analysis.Calculus.ParametricIntegral
import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.GaussianTilt
import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.History
import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.LikelihoodBounds

/-! Derivatives of Gaussian tests when one mean coordinate varies about a fixed base. -/

open MeasureTheory Filter Set Topology
open scoped Matrix ContDiff

noncomputable section

namespace TensorEngine.Programs.OuterNG.Transcript

open OuterAS OuterRate

variable {M V n : ℕ}

def coordinateMean (m : Entries M n) (e : Idx M n) (y : ℝ) : Entries M n :=
  Function.update m e y

lemma coordinateMean_eq_add (m : Entries M n) (e : Idx M n) (y : ℝ) :
    coordinateMean m e y = m + (y-m e) • Pi.single e 1 := by
  funext i
  by_cases hi : i = e
  · subst i
    simp [coordinateMean]
  · simp [coordinateMean, Function.update_of_ne hi, Pi.single_apply, hi, Ne.symm hi]

/-- The varying mean is y; the other means, mark and noise scale b are fixed. -/
def meanTest (F : Inputs V n × Entries M n → ℝ) (x₀ : Inputs V n) (m : Entries M n)
    (b : ℝ) (e : Idx M n) (y : ℝ) : ℝ :=
  ∫ G, F (x₀, coordinateMean m e y + b • G) ∂stdG (Idx M n)

/-- Columns of the scalar jet can be integrated against a common local majorant. -/
lemma integral_jet_two {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω)
    (F₀ F₁ F₂ : ℝ → Ω → ℝ) (hm : ∀ t, Measurable (F₀ t) ∧ Measurable (F₁ t) ∧ Measurable (F₂ t))
    (hd₀ : ∀ t z, HasDerivAt (fun u => F₀ u z) (F₁ t z) t)
    (hd₁ : ∀ t z, HasDerivAt (fun u => F₁ u z) (F₂ t z) t)
    (hc₂ : ∀ z, Continuous (fun u => F₂ u z))
    (hbound : ∀ t, ∃ B : Ω → ℝ, Integrable B μ ∧ ∀ u ∈ Metric.ball t 1, ∀ z,
      |F₀ u z| ≤ B z ∧ |F₁ u z| ≤ B z ∧ |F₂ u z| ≤ B z) :
    let f := fun t => ∫ z, F₀ t z ∂μ
    ContDiff ℝ 2 f ∧ deriv f = (fun t => ∫ z, F₁ t z ∂μ) ∧
      iteratedDeriv 2 f = (fun t => ∫ z, F₂ t z ∂μ) := by
  let f₀ := fun t => ∫ z, F₀ t z ∂μ
  let f₁ := fun t => ∫ z, F₁ t z ∂μ
  let f₂ := fun t => ∫ z, F₂ t z ∂μ
  have hd (t : ℝ) : HasDerivAt f₀ (f₁ t) t ∧ HasDerivAt f₁ (f₂ t) t := by
    obtain ⟨B,hBi,hB⟩ := hbound t
    have ht : t ∈ Metric.ball t 1 := Metric.mem_ball_self zero_lt_one
    have hs := Metric.ball_mem_nhds t zero_lt_one
    have h₀i : Integrable (F₀ t) μ := hBi.mono' (hm t).1.aestronglyMeasurable
      (ae_of_all μ fun z => by rw [Real.norm_eq_abs]; exact (hB t ht z).1)
    have h₁i : Integrable (F₁ t) μ := hBi.mono' (hm t).2.1.aestronglyMeasurable
      (ae_of_all μ fun z => by rw [Real.norm_eq_abs]; exact (hB t ht z).2.1)
    refine ⟨(hasDerivAt_integral_of_dominated_loc_of_deriv_le hs
      (Eventually.of_forall fun u => (hm u).1.aestronglyMeasurable) h₀i
      (hm t).2.1.aestronglyMeasurable
      (ae_of_all μ fun z u hu => by rw [Real.norm_eq_abs]; exact (hB u hu z).2.1)
      hBi (ae_of_all μ fun z u _ => hd₀ u z)).2, ?_⟩
    exact (hasDerivAt_integral_of_dominated_loc_of_deriv_le hs
      (Eventually.of_forall fun u => (hm u).2.1.aestronglyMeasurable) h₁i
      (hm t).2.2.aestronglyMeasurable
      (ae_of_all μ fun z u hu => by rw [Real.norm_eq_abs]; exact (hB u hu z).2.2)
      hBi (ae_of_all μ fun z u _ => hd₁ u z)).2
  have h₀ : deriv f₀ = f₁ := funext fun t => (hd t).1.deriv
  have h₁ : deriv f₁ = f₂ := funext fun t => (hd t).2.deriv
  have hc : Continuous f₂ := continuous_iff_continuousAt.2 fun t => by
    obtain ⟨B,hBi,hB⟩ := hbound t
    have hs : ∀ᶠ u in 𝓝 t, u ∈ Metric.ball t 1 := Metric.ball_mem_nhds t zero_lt_one
    exact continuousAt_of_dominated (Eventually.of_forall fun u => (hm u).2.2.aestronglyMeasurable)
      (hs.mono fun u hu =>
        ae_of_all μ fun z => by rw [Real.norm_eq_abs]; exact (hB u hu z).2.2)
      hBi (ae_of_all μ fun z => (hc₂ z).continuousAt)
  change ContDiff ℝ 2 f₀ ∧ deriv f₀ = f₁ ∧ iteratedDeriv 2 f₀ = f₂
  refine ⟨?_,h₀,?_⟩
  · rw [show (2 : ℕ∞ω) = 1+1 by norm_num,contDiff_succ_iff_deriv,h₀,contDiff_one_iff_deriv,h₁]
    exact ⟨fun t => (hd t).1.differentiableAt, by simp, fun t => (hd t).2.differentiableAt,hc⟩
  · rw [show (2 : ℕ) = 1+1 from rfl, iteratedDeriv_succ,iteratedDeriv_one,h₀,h₁]

lemma gaussian_polynomial_tilt_bound {A : Type*} [Fintype A]
    {f : (A → ℝ) → ℝ} {C b : ℝ} {D : ℕ} (hC : 0 ≤ C) (hb : 0 < b)
    (hf : ∀ G, |f G| ≤ C * (1+‖G‖)^D) (e : A) (x₀ : ℝ) :
    ∃ B : (A → ℝ) → ℝ, Integrable B (stdG A) ∧
      ∀ y ∈ Metric.ball x₀ 1, ∀ G, ∀ j ≤ 2,
        |f G * iteratedDeriv j (likelihood b (G e) 1) y| ≤ B G := by
  classical
  let R := 1+|x₀|
  let U := R / b
  let Q := ((U+1)^2+1) * (1+1/b)^2
  let B := fun G : A → ℝ => (C*Q) * (1+‖G‖)^D * Real.exp ((U+2)*∑ i, |G i|)
  have hU : 0 ≤ U := by dsimp [U,R]; positivity
  have hQ : 0 ≤ Q := by dsimp [Q]; positivity
  refine ⟨B,integrable_gaussian_growth (by dsimp [B]; fun_prop) (C*Q) (U+2) D
    (mul_nonneg hC hQ) (by linarith) (fun G => abs_of_nonneg (by dsimp [B]; positivity) |>.le), ?_⟩
  intro y hy G j hj
  have hy' : |y| ≤ R := by
    have h := abs_add_le (y-x₀) x₀
    rw [sub_add_cancel] at h
    rw [Metric.mem_ball,Real.dist_eq] at hy
    dsimp [R]
    linarith
  have hyv : |y| * (Real.sqrt 1/b) ≤ U := by
    rw [Real.sqrt_one,mul_one_div]
    exact div_le_div_of_nonneg_right hy' hb.le
  have hL := likelihood_derivative_bound hb zero_lt_one hU (z := G e) (l := 1)
    zero_le_one le_rfl hyv j hj
  rw [Real.sqrt_one,div_one] at hL
  have hj' : (1/b)^j ≤ (1+1/b)^2 := by
    calc
      _ ≤ (1+1/b)^j := pow_le_pow_left₀ (by positivity) (by linarith) _
      _ ≤ _ := pow_le_pow_right₀ (by linarith [show 0 ≤ (1:ℝ)/b by positivity] : 1 ≤ 1+1/b) hj
  have hG : |G e| ≤ ∑ i, |G i| :=
    Finset.single_le_sum (fun i _ => abs_nonneg (G i)) (Finset.mem_univ e)
  rw [abs_mul]
  calc
    _ ≤ (C * (1+‖G‖)^D) * ((((U+1)^2+1) * (1/b)^j) * Real.exp ((U+2)*|G e|)) :=
      mul_le_mul (hf G) hL (abs_nonneg _) (by positivity)
    _ ≤ (C * (1+‖G‖)^D) * (Q * Real.exp ((U+2)*∑ i, |G i|)) := by
      dsimp only [Q]
      gcongr
    _ = B G := by dsimp [B]; ring

lemma meanTest_jet_at_base {F : Inputs V n × Entries M n → ℝ} (hF : Measurable F) (x₀ : Inputs V n)
    (hpoly : ∃ C : ℝ, ∃ D : ℕ, ∀ Y, |F (x₀, Y)| ≤ C * (1 + ‖Y‖)^D)
    (m : Entries M n) {b : ℝ} (hb : 0 < b) (e : Idx M n) :
    ContDiff ℝ 2 (meanTest F x₀ m b e) ∧
      b * deriv (meanTest F x₀ m b e) (m e) =
        ∫ G, G e * F (x₀, m + b • G) ∂stdG (Idx M n) ∧
      b^2 * iteratedDeriv 2 (meanTest F x₀ m b e) (m e) =
        ∫ G, (G e ^ 2 - 1) * F (x₀,m+b • G) ∂stdG (Idx M n) := by
  let f := fun G : Entries M n => F (x₀,m+b • G)
  let J := fun (j : ℕ) y G => f G * iteratedDeriv j (likelihood b (G e) 1) y
  have hf : Measurable f := hF.comp (measurable_const.prodMk (measurable_const.add
    (measurable_id.const_smul b)))
  obtain ⟨C,D,hpoly⟩ := hpoly
  have hC : 0 ≤ C := by simpa using (abs_nonneg _).trans (hpoly 0)
  have hP (G : Entries M n) : |f G| ≤ (C*(1+‖m‖+|b|)^D)*(1+‖G‖)^D := by
    have hB : 1+‖m+b • G‖ ≤ (1+‖m‖+|b|)*(1+‖G‖) := by
      have h := norm_add_le m (b • G)
      rw [norm_smul,Real.norm_eq_abs] at h
      nlinarith [norm_nonneg m,norm_nonneg G,abs_nonneg b,
        mul_nonneg (norm_nonneg m) (norm_nonneg G)]
    exact (hpoly _).trans (by
      rw [mul_assoc,← mul_pow]
      exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) hB D) hC)
  have hformula (v : ℝ) : meanTest F x₀ m b e (m e+v) = ∫ G, J 0 v G ∂stdG (Idx M n) := by
    have hcoord : coordinateMean m e (m e+v) = m + v • Pi.single e 1 := by
      rw [coordinateMean_eq_add,add_sub_cancel_left]
    have h := stdG_shift (Pi.single e 1) (v/b) hf
    unfold meanTest
    rw [hcoord]
    convert h using 1
    · apply integral_congr_ae
      refine ae_of_all _ fun G => congrArg (fun Y => F (x₀,Y)) ?_
      rw [smul_add, smul_smul, show b*(v/b) = v by field_simp]
      abel
    · apply integral_congr_ae
      refine ae_of_all _ fun G => congrArg (fun t => f G * Real.exp t) ?_
      simp only [J,iteratedDeriv_zero,likelihood,single_dotProduct,one_mul,Pi.single_eq_same]
      ring
  have hmeas (y : ℝ) : Measurable (J 0 y) ∧ Measurable (J 1 y) ∧ Measurable (J 2 y) := by
    simp only [J,iteratedDeriv_zero,iteratedDeriv_one,likelihood_second,
      (hasDerivAt_likelihood b _ _ _).deriv,likelihood,scoreSlope]
    exact ⟨hf.mul (by fun_prop),hf.mul (by fun_prop),hf.mul (by fun_prop)⟩
  have hjet := integral_jet_two (stdG (Idx M n)) (J 0) (J 1) (J 2) hmeas
    (fun t G => by
      simpa only [J,iteratedDeriv_zero,iteratedDeriv_one,(hasDerivAt_likelihood b _ _ _).deriv]
        using (hasDerivAt_likelihood b (G e) 1 t).const_mul (f G))
    (fun t G => by
      simp only [J,iteratedDeriv_one,likelihood_second,(hasDerivAt_likelihood b _ _ _).deriv]
      convert (((hasDerivAt_likelihood b (G e) 1 t).mul
        (hasDerivAt_scoreSlope b (G e) 1 t)).const_mul (f G)) using 1
      ring)
    (fun G => by simp only [J,likelihood_second,likelihood,scoreSlope]; fun_prop)
    (fun t => by
      obtain ⟨B,hI,hB⟩ := gaussian_polynomial_tilt_bound (by positivity : 0 ≤ C*(1+‖m‖+|b|)^D)
        hb hP e t
      exact ⟨B,hI,fun y hy G => ⟨hB y hy G 0 (by norm_num),hB y hy G 1 (by norm_num),
        hB y hy G 2 le_rfl⟩⟩)
  let H := fun v => ∫ G, J 0 v G ∂stdG (Idx M n)
  have hf' : meanTest F x₀ m b e = fun y => H (y-m e) := by
    funext y
    simpa [H] using hformula (y-m e)
  rw [hf']
  refine ⟨hjet.1.comp (contDiff_id.sub contDiff_const), ?_, ?_⟩
  · have hd : HasDerivAt H (∫ G, J 1 0 G ∂stdG (Idx M n)) 0 := by
      simpa only [hjet.2.1] using (hjet.1.differentiable (by norm_num) 0).hasDerivAt
    have hdy := hd.comp_of_eq (x := m e) ((hasDerivAt_id (m e)).sub_const (m e)) (by simp)
    have hdy' : deriv (fun y => H (y-m e)) (m e) = ∫ G, J 1 0 G ∂stdG (Idx M n) := by
      simpa only [Function.comp_def,id_eq,mul_one] using hdy.deriv
    rw [hdy',← integral_const_mul]
    apply integral_congr_ae
    refine ae_of_all _ fun G => ?_
    simp only [J,iteratedDeriv_one,(hasDerivAt_likelihood b _ _ _).deriv,likelihood,scoreSlope]
    simp [f]
    field_simp
    <;> ring
  · rw [iteratedDeriv_comp_sub_const]
    change b^2 * iteratedDeriv 2 H (m e - m e) = _
    rw [sub_self,show iteratedDeriv 2 H = (fun t => ∫ G, J 2 t G ∂stdG (Idx M n)) from hjet.2.2,
      ← integral_const_mul]
    apply integral_congr_ae
    refine ae_of_all _ fun G => ?_
    simp only [J,likelihood_second,likelihood,scoreSlope,sq,zero_mul,zero_div,sub_zero,
      Real.exp_zero,one_mul,f]
    field_simp
    <;> ring

lemma meanTest_score {F : Inputs V n × Entries M n → ℝ} (hF : Measurable F) (x₀ : Inputs V n)
    (hpoly : ∃ C : ℝ, ∃ D : ℕ, ∀ Y, |F (x₀, Y)| ≤ C * (1 + ‖Y‖)^D)
    (m : Entries M n) {b : ℝ} (hb : 0 < b) (e : Idx M n) :
    ContDiff ℝ 2 (meanTest F x₀ m b e) ∧
      b * deriv (meanTest F x₀ m b e) (m e) =
        ∫ G, G e * F (x₀, m + b • G) ∂stdG (Idx M n) := by
  obtain ⟨hC,h₁,_⟩ := meanTest_jet_at_base hF x₀ hpoly m hb e
  exact ⟨hC,h₁⟩

lemma meanTest_update (F : Inputs V n × Entries M n → ℝ) (x₀ : Inputs V n)
    (m : Entries M n) (b y : ℝ) (e : Idx M n) :
    meanTest F x₀ (coordinateMean m e y) b e = meanTest F x₀ m b e := by
  funext w
  have he : coordinateMean (coordinateMean m e y) e w = coordinateMean m e w := by
    funext i
    by_cases hi : i = e
    · subst i
      simp [coordinateMean]
    · simp [coordinateMean,Function.update_of_ne hi]
  unfold meanTest
  rw [he]

lemma meanTest_jet_at (F : Inputs V n × Entries M n → ℝ) (hF : Measurable F) (x₀ : Inputs V n)
    (hpoly : ∃ C : ℝ, ∃ D : ℕ, ∀ Y, |F (x₀, Y)| ≤ C * (1 + ‖Y‖)^D)
    (m : Entries M n) {b : ℝ} (hb : 0 < b) (e : Idx M n) (y : ℝ) :
    b * deriv (meanTest F x₀ m b e) y =
      (∫ G, G e * F (x₀,coordinateMean m e y + b • G) ∂stdG (Idx M n)) ∧
    b^2 * iteratedDeriv 2 (meanTest F x₀ m b e) y =
      (∫ G, (G e ^ 2 - 1) * F (x₀,coordinateMean m e y + b • G) ∂stdG (Idx M n)) := by
  have h := (meanTest_jet_at_base hF x₀ hpoly (coordinateMean m e y) hb e).2
  rw [meanTest_update, show coordinateMean m e y e = y by simp [coordinateMean]] at h
  exact h

end TensorEngine.Programs.OuterNG.Transcript
