/- `transfer_explicit` (P114 (6.1)-(6.3)): the quotient step, and the width-n transfer of the gain and curvature.
   Pointwise, the realised residual differs from the uniform one by p(f) - p(0), at most |f| / 2, and H(f) from H0 by
   at most 3 |p(f) - p(0)| (`softmax_hessian_lipschitz`); Cauchy-Schwarz in expectation (`AbsInt.integral_sqrt_mul_le`)
   turns the pointwise bounds into the stated moments. -/
import TensorEngine.Proofs.KappaKernel.Softmax
import TensorEngine.AbsInt.Moments

open MeasureTheory

namespace TensorEngine
namespace KappaKernel

variable {K : ℕ}

lemma abs_dot_le (a b : Fin K → ℝ) : |a ⬝ᵥ b| ≤ √(a ⬝ᵥ a) * √(b ⬝ᵥ b) := by
  rw [← Real.sqrt_mul (dot_self_nonneg a), ← Real.sqrt_sq_eq_abs]
  exact Real.sqrt_le_sqrt (dot_cs a b)

lemma smax_zero [NeZero K] : smax (0 : Fin K → ℝ) = fun _ => (K : ℝ)⁻¹ := by
  funext i
  simp [smax]

/-- |p(f) - p(0)| <= |f| / 2. -/
lemma smax_dev [NeZero K] (f : Fin K → ℝ) :
    √((smax f - smax 0) ⬝ᵥ (smax f - smax 0)) ≤ 1 / 2 * √(f ⬝ᵥ f) := by
  have h := smax_lip f 0
  rw [sub_zero] at h
  calc √((smax f - smax 0) ⬝ᵥ (smax f - smax 0)) ≤ √(1 / 4 * (f ⬝ᵥ f)) := Real.sqrt_le_sqrt h
    _ = 1 / 2 * √(f ⬝ᵥ f) := by
      rw [Real.sqrt_mul (by norm_num), show (1 / 4 : ℝ) = (1 / 2) ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]

lemma r0_le (hK : 2 ≤ K) (y : Fin K) :
    √(((fun _ => (K : ℝ)⁻¹) - Pi.single y (1 : ℝ)) ⬝ᵥ ((fun _ => (K : ℝ)⁻¹) - Pi.single y (1 : ℝ))) ≤ √2 := by
  rw [r0_dot (by omega) y]
  exact Real.sqrt_le_sqrt (by have : (0 : ℝ) ≤ (K : ℝ)⁻¹ := by positivity
                              linarith)

/-- The gain's pointwise transfer. -/
lemma gain_pt [NeZero K] (hK : 2 ≤ K) (f T T' : Fin K → ℝ) (y : Fin K) :
    |(smax f - Pi.single y 1) ⬝ᵥ T - ((fun _ => (K : ℝ)⁻¹) - Pi.single y 1) ⬝ᵥ T'|
      ≤ 1 / 2 * (√(f ⬝ᵥ f) * √(T ⬝ᵥ T)) + √2 * √((T - T') ⬝ᵥ (T - T')) := by
  have e : (smax f - Pi.single y 1) ⬝ᵥ T - ((fun _ => (K : ℝ)⁻¹) - Pi.single y 1) ⬝ᵥ T'
      = (smax f - smax 0) ⬝ᵥ T + ((fun _ => (K : ℝ)⁻¹) - Pi.single y 1) ⬝ᵥ (T - T') := by
    rw [smax_zero]
    simp only [sub_dotProduct, dotProduct_sub]
    ring
  rw [e]
  refine (abs_add_le _ _).trans (add_le_add ?_ ?_)
  · refine (abs_dot_le _ _).trans ?_
    have := smax_dev f
    nlinarith [Real.sqrt_nonneg (T ⬝ᵥ T), Real.sqrt_nonneg ((smax f - smax 0) ⬝ᵥ (smax f - smax 0))]
  · refine (abs_dot_le _ _).trans (mul_le_mul_of_nonneg_right (r0_le hK y) (Real.sqrt_nonneg _))

/-- The Gauss-Newton part's pointwise transfer: H(f) against H0 = H(0), T against T'. -/
lemma ggn_pt [NeZero K] (f T T' : Fin K → ℝ) :
    |T ⬝ᵥ Matrix.mulVec (cov (smax f)) T - T' ⬝ᵥ Matrix.mulVec (cov (smax 0)) T'|
      ≤ 3 / 2 * √(f ⬝ᵥ f) * (T ⬝ᵥ T) + √(T ⬝ᵥ T) * √((T - T') ⬝ᵥ (T - T'))
        + 1 / 2 * ((T - T') ⬝ᵥ (T - T')) := by
  set Δ := T - T'
  have hT' : T' = T - Δ := by simp [Δ]
  have h0 : ∀ i, 0 ≤ smax (0 : Fin K → ℝ) i := fun i => (smax_pos _ i).le
  have hf0 : ∀ i, 0 ≤ smax f i := fun i => (smax_pos _ i).le
  -- |H0 v| <= |v| / 2
  have hop : ∀ v : Fin K → ℝ, √(Matrix.mulVec (cov (smax 0)) v ⬝ᵥ Matrix.mulVec (cov (smax 0)) v)
      ≤ 1 / 2 * √(v ⬝ᵥ v) := by
    intro v
    calc _ ≤ √(1 / 4 * (v ⬝ᵥ v)) := Real.sqrt_le_sqrt (cov_op h0 (smax_sum 0) v)
      _ = 1 / 2 * √(v ⬝ᵥ v) := by
        rw [Real.sqrt_mul (by norm_num), show (1 / 4 : ℝ) = (1 / 2) ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
  have hb : ∀ a v : Fin K → ℝ, |a ⬝ᵥ Matrix.mulVec (cov (smax 0)) v| ≤ 1 / 2 * (√(a ⬝ᵥ a) * √(v ⬝ᵥ v)) := by
    intro a v
    refine (abs_dot_le _ _).trans ?_
    nlinarith [hop v, Real.sqrt_nonneg (a ⬝ᵥ a)]
  have hsub : √(Matrix.mulVec (cov (smax f) - cov (smax 0)) T ⬝ᵥ Matrix.mulVec (cov (smax f) - cov (smax 0)) T)
      ≤ 3 / 2 * √(f ⬝ᵥ f) * √(T ⬝ᵥ T) := by
    have h := cov_sub hf0 (smax_sum f) h0 (smax_sum 0) T
    calc _ ≤ √(9 * ((smax f - smax 0) ⬝ᵥ (smax f - smax 0)) * (T ⬝ᵥ T)) := Real.sqrt_le_sqrt h
      _ = 3 * √((smax f - smax 0) ⬝ᵥ (smax f - smax 0)) * √(T ⬝ᵥ T) := by
        rw [Real.sqrt_mul' _ (dot_self_nonneg T), Real.sqrt_mul (by norm_num),
          show (9 : ℝ) = 3 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
      _ ≤ 3 * (1 / 2 * √(f ⬝ᵥ f)) * √(T ⬝ᵥ T) := by
        gcongr
        exact smax_dev f
      _ = _ := by ring
  have e : T ⬝ᵥ Matrix.mulVec (cov (smax f)) T - T' ⬝ᵥ Matrix.mulVec (cov (smax 0)) T'
      = T ⬝ᵥ Matrix.mulVec (cov (smax f) - cov (smax 0)) T + (T ⬝ᵥ Matrix.mulVec (cov (smax 0)) Δ
        + Δ ⬝ᵥ Matrix.mulVec (cov (smax 0)) T - Δ ⬝ᵥ Matrix.mulVec (cov (smax 0)) Δ) := by
    rw [hT']
    simp only [Matrix.sub_mulVec, Matrix.mulVec_sub, dotProduct_sub, sub_dotProduct]
    ring
  rw [e]
  have h1 : |T ⬝ᵥ Matrix.mulVec (cov (smax f) - cov (smax 0)) T| ≤ 3 / 2 * √(f ⬝ᵥ f) * (T ⬝ᵥ T) := by
    refine (abs_dot_le _ _).trans ?_
    calc √(T ⬝ᵥ T) * _ ≤ √(T ⬝ᵥ T) * (3 / 2 * √(f ⬝ᵥ f) * √(T ⬝ᵥ T)) :=
          mul_le_mul_of_nonneg_left hsub (Real.sqrt_nonneg _)
      _ = 3 / 2 * √(f ⬝ᵥ f) * (√(T ⬝ᵥ T) * √(T ⬝ᵥ T)) := by ring
      _ = _ := by rw [Real.mul_self_sqrt (dot_self_nonneg T)]
  have h2 := hb T Δ
  have h3 := hb Δ T
  have h4 := hb Δ Δ
  rw [Real.mul_self_sqrt (dot_self_nonneg Δ)] at h4
  have := abs_add_le (T ⬝ᵥ Matrix.mulVec (cov (smax 0)) Δ + Δ ⬝ᵥ Matrix.mulVec (cov (smax 0)) T)
    (-(Δ ⬝ᵥ Matrix.mulVec (cov (smax 0)) Δ))
  have := abs_add_le (T ⬝ᵥ Matrix.mulVec (cov (smax 0)) Δ) (Δ ⬝ᵥ Matrix.mulVec (cov (smax 0)) T)
  have := abs_add_le (T ⬝ᵥ Matrix.mulVec (cov (smax f) - cov (smax 0)) T)
    (T ⬝ᵥ Matrix.mulVec (cov (smax 0)) Δ + Δ ⬝ᵥ Matrix.mulVec (cov (smax 0)) T
      - Δ ⬝ᵥ Matrix.mulVec (cov (smax 0)) Δ)
  rw [abs_neg] at *
  simp only [sub_eq_add_neg] at *
  nlinarith [Real.sqrt_nonneg (T ⬝ᵥ T), Real.sqrt_nonneg (Δ ⬝ᵥ Δ)]

/-- The network-curvature part's pointwise transfer. -/
lemma nc_pt [NeZero K] (hK : 2 ≤ K) (f W W0 : Fin K → ℝ) (y : Fin K) :
    |(smax f - Pi.single y 1) ⬝ᵥ W - ((fun _ => (K : ℝ)⁻¹) - Pi.single y 1) ⬝ᵥ W0|
      ≤ 1 / 2 * (√(f ⬝ᵥ f) * √(W ⬝ᵥ W)) + √2 * √((W - W0) ⬝ᵥ (W - W0)) :=
  gain_pt hK f W W0 y

/-- |E X - E Y| <= E of a pointwise bound on |X - Y|. -/
lemma abs_integral_sub_le {Ω : Type*} [MeasureSpace Ω] {X Y Bd : Ω → ℝ} (hX : Integrable X) (hY : Integrable Y)
    (hB : Integrable Bd) (h : ∀ ω, |X ω - Y ω| ≤ Bd ω) : |(∫ ω, X ω) - ∫ ω, Y ω| ≤ ∫ ω, Bd ω := by
  rw [← integral_sub hX hY]
  exact (abs_integral_le_integral_abs).trans (integral_mono (hX.sub hY).abs hB h)

/-- (6.3): the quotient step. -/
lemma quotient {Ai Bi An Bn δA δB aS : ℝ} (ha : aS ≤ Ai) (hA : |An - Ai| ≤ δA) (hB : |Bn - Bi| ≤ δB)
    (hδ : δA < aS) : |Bn / An - Bi / Ai| ≤ (δB + |Bi / Ai| * δA) / (aS - δA) := by
  have hδ0 : 0 ≤ δA := (abs_nonneg _).trans hA
  have hAi : 0 < Ai := by linarith
  have hAn : aS - δA ≤ An := by have := (abs_le.1 hA).1; linarith
  have hpos : 0 < aS - δA := by linarith
  have hAn0 : 0 < An := by linarith
  have e : Bn / An - Bi / Ai = ((Bn - Bi) - Bi / Ai * (An - Ai)) / An := by
    field_simp
    ring
  rw [e, abs_div, abs_of_pos hAn0]
  have hnum : |(Bn - Bi) - Bi / Ai * (An - Ai)| ≤ δB + |Bi / Ai| * δA := by
    refine (abs_sub _ _).trans (add_le_add hB ?_)
    rw [abs_mul]
    exact mul_le_mul_of_nonneg_left hA (abs_nonneg _)
  calc |(Bn - Bi) - Bi / Ai * (An - Ai)| / An ≤ (δB + |Bi / Ai| * δA) / An :=
        div_le_div_of_nonneg_right hnum hAn0.le
    _ ≤ (δB + |Bi / Ai| * δA) / (aS - δA) :=
        div_le_div_of_nonneg_left (by have := (abs_nonneg _).trans hB; positivity) hpos hAn

/-- E √X <= √(E X), with √X integrable. -/
lemma integral_sqrt_le {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)] {X : Ω → ℝ}
    (hX0 : ∀ ω, 0 ≤ X ω) (hX : Integrable X) : Integrable (fun ω => √(X ω)) ∧ ∫ ω, √(X ω) ≤ √(∫ ω, X ω) := by
  have h := AbsInt.integral_sqrt_mul_le hX0 (fun _ => zero_le_one) hX (integrable_const (1 : ℝ))
  simp only [Real.sqrt_one, mul_one, integral_const, probReal_univ, smul_eq_mul] at h
  exact h

theorem transfer_explicit : transfer_explicit_identity := by
  refine ⟨fun ha hA hB hδ => quotient ha hA hB hδ, ?_⟩
  intro Ω _ _ K n e U M dn y f Tn Ti Wn W0 hK hn he hU hM p H u H0 rn r0 hff hffb hT4 hT4b hD hDb hW hWb hWD hWDb
    hrT hr0T hG hG0 hrW hr0W hW0
  have : NeZero K := ⟨by omega⟩
  have nn : ∀ v : Fin K → ℝ, 0 ≤ v ⬝ᵥ v := dot_self_nonneg
  -- the moments
  have hTT2 : ∀ ω, √((Tn ω ⬝ᵥ Tn ω) ^ 2) = Tn ω ⬝ᵥ Tn ω := fun ω => Real.sqrt_sq (nn _)
  obtain ⟨hTTi, hTTb⟩ := integral_sqrt_le (fun ω => sq_nonneg (Tn ω ⬝ᵥ Tn ω)) hT4
  simp only [hTT2] at hTTi hTTb
  have hU4 : √(∫ ω, (Tn ω ⬝ᵥ Tn ω) ^ 2) ≤ U ^ 2 := by
    calc _ ≤ √(U ^ 4) := Real.sqrt_le_sqrt hT4b
      _ = U ^ 2 := by rw [show U ^ 4 = (U ^ 2) ^ 2 by ring, Real.sqrt_sq (by positivity)]
  have sT : √(∫ ω, Tn ω ⬝ᵥ Tn ω) ≤ U := by
    calc _ ≤ √(U ^ 2) := Real.sqrt_le_sqrt (hTTb.trans hU4)
      _ = U := Real.sqrt_sq hU
  have sf : √(∫ ω, f ω ⬝ᵥ f ω) ≤ √K / √n := by
    rw [← Real.sqrt_div' _ hn.le]
    exact Real.sqrt_le_sqrt hffb
  have sD : √(∫ ω, (Tn ω - Ti ω) ⬝ᵥ (Tn ω - Ti ω)) ≤ e := by
    calc _ ≤ √(e ^ 2) := Real.sqrt_le_sqrt hDb
      _ = e := Real.sqrt_sq he
  have sW : √(∫ ω, Wn ω ⬝ᵥ Wn ω) ≤ M := by
    calc _ ≤ √(M ^ 2) := Real.sqrt_le_sqrt hWb
      _ = M := Real.sqrt_sq hM
  have hsK : 0 ≤ √(K : ℝ) / √n := by positivity
  obtain ⟨ifT, bfT⟩ := AbsInt.integral_sqrt_mul_le (fun ω => nn (f ω)) (fun ω => nn (Tn ω)) hff hTTi
  obtain ⟨ifT2, bfT2⟩ := AbsInt.integral_sqrt_mul_le (fun ω => nn (f ω)) (fun ω => sq_nonneg (Tn ω ⬝ᵥ Tn ω)) hff hT4
  simp only [hTT2] at ifT2 bfT2
  obtain ⟨iTD, bTD⟩ := AbsInt.integral_sqrt_mul_le (fun ω => nn (Tn ω)) (fun ω => nn (Tn ω - Ti ω)) hTTi hD
  obtain ⟨iD, bD⟩ := integral_sqrt_le (fun ω => nn (Tn ω - Ti ω)) hD
  obtain ⟨ifW, bfW⟩ := AbsInt.integral_sqrt_mul_le (fun ω => nn (f ω)) (fun ω => nn (Wn ω)) hff hW
  have h0 : ∀ a b : ℝ, 0 ≤ a → 0 ≤ b → ∀ c d : ℝ, 0 ≤ c → a ≤ c → b ≤ d → a * b ≤ c * d :=
    fun a b ha hb c d hc hac hbd => mul_le_mul hac hbd hb hc
  have sfn := Real.sqrt_nonneg (∫ ω, f ω ⬝ᵥ f ω)
  refine ⟨?_, ?_⟩
  · have hpt : ∀ ω, |rn ω ⬝ᵥ Tn ω - r0 ω ⬝ᵥ Ti ω|
        ≤ 1 / 2 * (√(f ω ⬝ᵥ f ω) * √(Tn ω ⬝ᵥ Tn ω)) + √2 * √((Tn ω - Ti ω) ⬝ᵥ (Tn ω - Ti ω)) :=
      fun ω => gain_pt hK (f ω) (Tn ω) (Ti ω) (y ω)
    refine (abs_integral_sub_le hrT hr0T ((ifT.const_mul _).add (iD.const_mul _)) hpt).trans ?_
    simp only [Pi.add_apply]
    rw [integral_add (ifT.const_mul _) (iD.const_mul _), integral_const_mul, integral_const_mul]
    have h1 : ∫ ω, √(f ω ⬝ᵥ f ω) * √(Tn ω ⬝ᵥ Tn ω) ≤ √K / √n * U :=
      bfT.trans (h0 _ _ sfn (Real.sqrt_nonneg _) _ _ hsK sf sT)
    have h2 : ∫ ω, √((Tn ω - Ti ω) ⬝ᵥ (Tn ω - Ti ω)) ≤ e := bD.trans sD
    have : √(K : ℝ) / √n * U = U * √K / √n := by ring
    rw [div_mul_eq_div_div, show U * √(K : ℝ) / 2 / √n = 1 / 2 * (√K / √n * U) by ring]
    nlinarith [Real.sqrt_nonneg (2 : ℝ)]
  · have hH0 : H0 = cov (smax 0) := by rw [smax_zero]; rfl
    have hgg : ∀ ω, |Tn ω ⬝ᵥ Matrix.mulVec (H (f ω)) (Tn ω) - Ti ω ⬝ᵥ Matrix.mulVec H0 (Ti ω)|
        ≤ 3 / 2 * (√(f ω ⬝ᵥ f ω) * (Tn ω ⬝ᵥ Tn ω)) + √(Tn ω ⬝ᵥ Tn ω) * √((Tn ω - Ti ω) ⬝ᵥ (Tn ω - Ti ω))
          + 1 / 2 * ((Tn ω - Ti ω) ⬝ᵥ (Tn ω - Ti ω)) := fun ω => by
      rw [hH0, ← mul_assoc]
      exact ggn_pt (f ω) (Tn ω) (Ti ω)
    have hnc : ∀ ω, |rn ω ⬝ᵥ Wn ω - r0 ω ⬝ᵥ W0 ω|
        ≤ 1 / 2 * (√(f ω ⬝ᵥ f ω) * √(Wn ω ⬝ᵥ Wn ω)) + √2 * √((Wn ω - W0 ω) ⬝ᵥ (Wn ω - W0 ω)) :=
      fun ω => nc_pt hK (f ω) (Wn ω) (W0 ω) (y ω)
    have iB2 := ((ifT2.const_mul (3 / 2)).add iTD).add (hD.const_mul (1 / 2))
    have iB3 := (ifW.const_mul (1 / 2)).add (hWD.const_mul (√2))
    have g1 := abs_integral_sub_le hG hG0 iB2 hgg
    have g2 := abs_integral_sub_le hrW hr0W iB3 hnc
    rw [hW0, sub_zero] at g2
    simp only [Pi.add_apply] at g1 g2
    have s1 := integral_add ((ifT2.const_mul (3 / 2 : ℝ)).add iTD) (hD.const_mul (1 / 2 : ℝ))
    have s2 := integral_add (ifT2.const_mul (3 / 2 : ℝ)) iTD
    simp only [Pi.add_apply] at s1 s2
    rw [s1, s2, integral_const_mul, integral_const_mul] at g1
    rw [integral_add (ifW.const_mul _) (hWD.const_mul _), integral_const_mul, integral_const_mul] at g2
    have b1 : ∫ ω, √(f ω ⬝ᵥ f ω) * (Tn ω ⬝ᵥ Tn ω) ≤ √K / √n * U ^ 2 :=
      bfT2.trans (h0 _ _ sfn (Real.sqrt_nonneg _) _ _ hsK sf hU4)
    have b2 : ∫ ω, √(Tn ω ⬝ᵥ Tn ω) * √((Tn ω - Ti ω) ⬝ᵥ (Tn ω - Ti ω)) ≤ U * e :=
      bTD.trans (h0 _ _ (Real.sqrt_nonneg _) (Real.sqrt_nonneg _) _ _ hU sT sD)
    have b3 : ∫ ω, √(f ω ⬝ᵥ f ω) * √(Wn ω ⬝ᵥ Wn ω) ≤ √K / √n * M :=
      bfW.trans (h0 _ _ sfn (Real.sqrt_nonneg _) _ _ hsK sf sW)
    have e1 : ((∫ ω, Tn ω ⬝ᵥ Matrix.mulVec (H (f ω)) (Tn ω)) + ∫ ω, rn ω ⬝ᵥ Wn ω)
        - ∫ ω, Ti ω ⬝ᵥ Matrix.mulVec H0 (Ti ω)
        = ((∫ ω, Tn ω ⬝ᵥ Matrix.mulVec (H (f ω)) (Tn ω)) - ∫ ω, Ti ω ⬝ᵥ Matrix.mulVec H0 (Ti ω))
          + ∫ ω, rn ω ⬝ᵥ Wn ω := by ring
    rw [e1]
    refine (abs_add_le _ _).trans ?_
    nlinarith [Real.sqrt_nonneg (2 : ℝ), abs_nonneg (∫ ω, rn ω ⬝ᵥ Wn ω)]

end KappaKernel
end TensorEngine
