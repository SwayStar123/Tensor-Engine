import TensorEngine.Proofs.VardimRate.BetaStar.GaussianAverage
import TensorEngine.Proofs.VardimRate.BetaStar.GaussianRows

open MeasureTheory ProbabilityTheory Finset Filter Set
open scoped ENNReal InnerProductSpace Topology

noncomputable section

namespace TensorEngine.VardimReal.BetaStar.Program

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (P : Program C)

/-- Coordinate maxima and polynomial envelope averages. -/
theorem envelope_probability (p q : ℕ) (hp : P.Valid p q) (hD : 1 ≤ P.depth)
    (R K : ℝ) (hR : 1 ≤ R) (hK : 0 < K) :
    let β := exponent P.depth p (P.outDegree p q)
    ∃ M₀ > (0 : ℝ), ∀ M ≥ M₀, ∀ δ c₀ : ℝ, 0 < δ → δ ≤ 1 → 0 < c₀ → c₀ ≤ 1 →
      P.EventRate R β (fun n => {x | ¬ P.EnvelopeGood n x p q K M δ
        (c₀ * (minDim n : ℝ) ^ β)}) := by
  let D := P.depth
  let β := exponent D p (P.outDegree p q)
  let r₁ := 2 * (p+1)^(D/2)
  let r₂ := (P.outDegree p q+1)*(p+1)^((D-1)/2)
  have hr₁ : 0 < r₁ := by unfold r₁; positivity
  have hr₂ : 0 < r₂ := by unfold r₂; positivity
  have hβ : 0 < β := lt_min zero_lt_one (lt_min (by positivity) (by positivity))
  let F (r : ℕ) (z : Fin P.T → ℝ) := 1+‖z‖^r
  let m₁ := ∫ z, F r₁ z ∂Programs.stdPi P.T
  let m₂ := ∫ z, F r₂ z ∂Programs.stdPi P.T
  let m₀ := ∫ z : Fin P.T → ℝ, ‖z‖^2 ∂Programs.stdPi P.T
  obtain ⟨K₀,hK₀,b₀,hb₀,htail⟩ := centered_gaussian_tail P.T 2 (by decide) 1
  have hSq : ∀ u ≥ (0 : ℝ),
      (Programs.stdPi P.T) {z | u ≤ |‖z‖^2-m₀|} ≤ ENNReal.ofReal (K₀*Real.exp (-(b₀*u))) := by
    have h := (htail (fun z => ‖z‖^2) (by fun_prop)
      (fun z => by simp : ∀ z : Fin P.T → ℝ, |‖z‖^2| ≤ (1:ℝ)*(1+‖z‖^2))).2
    simpa only [m₀, Nat.cast_ofNat, div_self (by norm_num : (2:ℝ) ≠ 0), min_self, Real.rpow_one] using h
  obtain ⟨K₁,hK₁,b₁,hb₁,N₁,hA₁⟩ := gaussian_average P.T r₁ hr₁ 1 1 zero_lt_one le_rfl
  obtain ⟨K₂,hK₂,b₂,hb₂,N₂,hA₂⟩ := gaussian_average P.T r₂ hr₂ 1 1 zero_lt_one le_rfl
  let M₀ := 2 + |m₀| + |m₁| + |m₂|
  have hM₀ : 0 < M₀ := by unfold M₀; positivity
  refine ⟨M₀,hM₀,?_⟩
  intro M hM δ c₀ _ _ hc₀ hc₁
  have hM1 : 1 ≤ M := by
    unfold M₀ at hM
    linarith [abs_nonneg m₀, abs_nonneg m₁, abs_nonneg m₂]
  have hM0 : m₀+1 ≤ M := by
    unfold M₀ at hM
    linarith [le_abs_self m₀, abs_nonneg m₁, abs_nonneg m₂]
  have hM_sq : m₀ + 1 ≤ M^2 := hM0.trans (by nlinarith [sq_nonneg (M-1)])
  let a := min (b₀*c₀/2) (min b₁ b₂)
  have ha : 0 < a := lt_min (half_pos (mul_pos hb₀ hc₀)) (lt_min hb₁ hb₂)
  have hpw : Tendsto (fun ν : ℕ => (ν : ℝ)^β) atTop atTop :=
    (tendsto_rpow_atTop hβ).comp tendsto_natCast_atTop_atTop
  have hYlim := hpw.const_mul_atTop hc₀
  obtain ⟨N₃,hN₃⟩ := eventually_atTop.1 (hYlim.eventually (eventually_ge_atTop (1:ℝ)))
  have habs : Tendsto (fun ν : ℕ => (ν : ℝ)*Real.exp (-(b₀*c₀/2*(ν:ℝ)^β))) atTop (𝓝 0) := by
    have h := (tendsto_rpow_mul_exp_neg_mul_atTop_nhds_zero (1/β) (b₀*c₀/2)
      (half_pos (mul_pos hb₀ hc₀))).comp hpw
    convert h using 1
    funext ν
    simp only [Function.comp_apply, one_div, Real.rpow_rpow_inv (Nat.cast_nonneg ν) hβ.ne', neg_mul]
  obtain ⟨N₄,hN₄⟩ := eventually_atTop.1 (habs.eventually (Iio_mem_nhds zero_lt_one))
  let B := (Fintype.card C : ℝ)*(R*K₀+K₁+K₂)
  have hK₀' := zero_lt_one.trans_le hK₀
  have hB : 0 < B := mul_pos (by exact_mod_cast Fintype.card_pos)
    (by positivity : 0 < R*K₀+K₁+K₂)
  refine ⟨B,hB,a,ha,max (max N₁ N₂) (max N₃ N₄),?_⟩
  intro n hn hN
  let ν := minDim n
  let Y := c₀*(ν:ℝ)^β
  let w := Real.exp (-(a*(ν:ℝ)^β))
  have hY : 1 ≤ Y := hN₃ ν (((le_max_left N₃ N₄).trans (le_max_right _ _)).trans hN)
  have hba : a ≤ b₀*c₀/2 := min_le_left _ _
  have habs' : (ν:ℝ)*Real.exp (-(b₀*c₀/2*(ν:ℝ)^β)) ≤ 1 :=
    (hN₄ ν (((le_max_right N₃ N₄).trans (le_max_right _ _)).trans hN)).le
  have hMax (c : C) (i : Fin (n c)) :
      P.sampleLaw n {x | M*Real.sqrt Y < ‖P.gaussianRow n x c i‖} ≤
        ENNReal.ofReal (K₀*Real.exp (-(b₀*Y))) := by
    let S : Set (Fin (n c) → Fin P.T → ℝ) := {z | M*Real.sqrt Y < ‖z i‖}
    have hS : MeasurableSet S := measurableSet_lt measurable_const (measurable_pi_apply i).norm
    change P.sampleLaw n ((fun x => P.gaussianRow n x c) ⁻¹' S) ≤ _
    rw [P.gaussian_row_event n p q hp hn.pos c S hS]
    let S' := {u : Fin P.T → ℝ | Y ≤ |‖u‖^2-m₀|}
    have hS' : MeasurableSet S' := measurableSet_le measurable_const
      (((continuous_norm.pow 2).sub continuous_const).abs.measurable)
    refine (measure_mono (t := (fun z => z i) ⁻¹' S') ?_).trans ?_
    · intro z hz
      change M*Real.sqrt Y < ‖P.mask c (z i)‖ at hz
      change Y ≤ |‖z i‖^2-m₀|
      have hsq := pow_le_pow_left₀ (show 0 ≤ M*Real.sqrt Y by positivity)
        (hz.le.trans (P.norm_mask_le c (z i))) 2
      rw [mul_pow, Real.sq_sqrt (zero_le_one.trans hY)] at hsq
      have hpos : Y ≤ ‖z i‖^2-m₀ := by
        have h := mul_le_mul_of_nonneg_right hM_sq (zero_le_one.trans hY)
        nlinarith [mul_nonneg (show 0 ≤ m₀ by unfold m₀; exact integral_nonneg fun _ => by positivity)
          (sub_nonneg.mpr hY)]
      exact hpos.trans (le_abs_self _)
    · rw [(measurePreserving_eval (fun _ : Fin (n c) => Programs.stdPi P.T) i).measure_preimage
        hS'.nullMeasurableSet]
      exact hSq Y (zero_le_one.trans hY)
  have hMax' (c : C) :
      P.sampleLaw n (⋃ i : Fin (n c), {x | M*Real.sqrt Y < ‖P.gaussianRow n x c i‖}) ≤
        ENNReal.ofReal (R*K₀*w) := by
    refine (measure_iUnion_fintype_le _ _).trans ((sum_le_sum fun i _ => hMax c i).trans ?_)
    rw [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, ← ENNReal.ofReal_natCast,
      ← ENNReal.ofReal_mul (Nat.cast_nonneg _)]
    apply ENNReal.ofReal_le_ofReal
    have hExp : Real.exp (-(b₀*Y)) =
        Real.exp (-(b₀*c₀/2*(ν:ℝ)^β))*Real.exp (-(b₀*c₀/2*(ν:ℝ)^β)) := by
      rw [← Real.exp_add]
      congr 1
      unfold Y
      ring
    rw [hExp]
    have hW : Real.exp (-(b₀*c₀/2*(ν:ℝ)^β)) ≤ w :=
      Real.exp_le_exp.mpr (neg_le_neg (mul_le_mul_of_nonneg_right hba (Real.rpow_nonneg (by positivity) _)))
    calc
      _ ≤ (R*ν)*(K₀*(Real.exp (-(b₀*c₀/2*(ν:ℝ)^β))*Real.exp (-(b₀*c₀/2*(ν:ℝ)^β)))) :=
        mul_le_mul_of_nonneg_right (hn.upper c) (by positivity)
      _ = R*K₀*((ν:ℝ)*Real.exp (-(b₀*c₀/2*(ν:ℝ)^β)))*Real.exp (-(b₀*c₀/2*(ν:ℝ)^β)) := by ring
      _ ≤ _ := by
        have h := mul_le_mul (mul_le_mul_of_nonneg_left habs' (by positivity : 0 ≤ R*K₀))
          hW (Real.exp_pos _).le (by positivity : 0 ≤ R*K₀*1)
        simpa only [mul_one] using h
  have hβ₁ : β ≤ min (1:ℝ) (2/(r₁:ℝ)) := by
    refine le_min (min_le_left _ _) ?_
    have he : (r₁ : ℝ) = 2*((p:ℝ)+1)^(D/2) := by simp [r₁]
    rw [he, div_mul_eq_div_div, div_self (by norm_num : (2:ℝ) ≠ 0)]
    exact (min_le_right _ _).trans (min_le_left _ _)
  have hβ₂ : β ≤ min (1:ℝ) (2/(r₂:ℝ)) := by
    refine le_min (min_le_left _ _) ?_
    have he : (r₂:ℝ) = ((P.outDegree p q:ℝ)+1)*((p:ℝ)+1)^((D-1)/2) := by simp [r₂]
    rw [he]
    exact (min_le_right _ _).trans (min_le_right _ _)
  have hAvg (r N₀ : ℕ) (K b : ℝ) (hKn : 0 ≤ K) (hb : 0 < b)
      (hba : a ≤ b) (hβr : β ≤ min (1:ℝ) (2/(r:ℝ))) (hN₀ : N₀ ≤ ν)
      (hMavg : (∫ z, F r z ∂Programs.stdPi P.T)+1 ≤ M)
      (hAV : ∀ N : ℕ, N₀ ≤ N → ∀ f : (Fin P.T → ℝ) → ℝ,
        Measurable f → (∀ z, |f z| ≤ 1*(1+‖z‖^r)) →
          (Measure.pi fun _ : Fin N => Programs.stdPi P.T)
            {z | (1:ℝ) ≤ |(∑ i, (f (z i)-∫ x, f x ∂Programs.stdPi P.T))/N|} ≤
              ENNReal.ofReal (K * Real.exp (-(b*(N:ℝ)^(min 1 (2/(r:ℝ)))))))
      (c : C) :
      P.sampleLaw n {x | M < P.rowAverage n x c (F r)} ≤ ENNReal.ofReal (K*w) := by
    let S : Set (Fin (n c) → Fin P.T → ℝ) := {z | M < (∑ i, F r (z i))/n c}
    have hf : Measurable (F r) := by unfold F; fun_prop
    have hS : MeasurableSet S := measurableSet_lt measurable_const (by fun_prop)
    change P.sampleLaw n ((fun x => P.gaussianRow n x c) ⁻¹' S) ≤ _
    rw [P.gaussian_row_event n p q hp hn.pos c S hS]
    let μ := Programs.stdPi P.T
    have hs : ((fun (z : Fin (n c) → Fin P.T → ℝ) (i : Fin (n c)) => P.mask c (z i)) ⁻¹' S) ⊆
        {z : Fin (n c) → Fin P.T → ℝ | (1:ℝ) ≤ |(∑ i, (F r (z i)-∫ x, F r x ∂μ))/n c|} := by
      intro z hz
      change M < (∑ i, F r (P.mask c (z i)))/n c at hz
      have hn0 : (0:ℝ) < n c := by exact_mod_cast hn.pos c
      have hmono : (∑ i, F r (P.mask c (z i))) / n c ≤ (∑ i, F r (z i)) / n c :=
        div_le_div_of_nonneg_right (sum_le_sum fun i _ => add_le_add_right
          (pow_le_pow_left₀ (norm_nonneg _) (P.norm_mask_le c (z i)) r) _) hn0.le
      change (1:ℝ) ≤ |(∑ i, (F r (z i)-∫ x, F r x ∂μ))/n c|
      rw [sum_sub_distrib, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, sub_div,
        mul_div_cancel_left₀ _ hn0.ne']
      exact (by linarith only [hMavg, hz.trans_le hmono] : (1:ℝ) ≤
        (∑ i, F r (z i))/n c - ∫ x, F r x ∂μ).trans (le_abs_self _)
    refine (measure_mono hs).trans ((hAV _ (hN₀.trans (Nat.cast_le.mp (hn.lower c)))
      (F r) hf (by intro z; simp [F, abs_of_nonneg (by positivity : 0 ≤ 1+‖z‖^r)])).trans ?_)
    apply ENNReal.ofReal_le_ofReal
    apply mul_le_mul_of_nonneg_left _ hKn
    apply Real.exp_le_exp.mpr
    apply neg_le_neg
    have hpow : (ν:ℝ)^β ≤ (n c:ℝ)^min 1 (2/(r:ℝ)) :=
      (Real.rpow_le_rpow_of_exponent_le hn.one_le hβr).trans
        (Real.rpow_le_rpow (by positivity) (hn.lower c)
          (le_min zero_le_one (div_nonneg zero_le_two (Nat.cast_nonneg r))))
    exact mul_le_mul hba hpow (Real.rpow_nonneg (by positivity) _) hb.le
  let EM (c : C) : Set (P.Sample n) := ⋃ i, {x | M*Real.sqrt Y < ‖P.gaussianRow n x c i‖}
  let E₁ (c : C) : Set (P.Sample n) := {x | M < P.rowAverage n x c (F r₁)}
  let E₂ (c : C) : Set (P.Sample n) := {x | M < P.rowAverage n x c (F r₂)}
  have hsub : {x | ¬ P.EnvelopeGood n x p q K M δ Y} ⊆
      (⋃ c, EM c ∪ E₁ c ∪ E₂ c) := by
    intro x hx
    by_contra hh
    apply hx
    constructor
    · intro c i
      exact le_of_not_gt fun h => hh (mem_iUnion.2 ⟨c,Or.inl (Or.inl (mem_iUnion.2 ⟨i,h⟩))⟩)
    · intro c
      exact le_of_not_gt fun h => hh (mem_iUnion.2 ⟨c,Or.inl (Or.inr h)⟩)
    · intro c
      exact le_of_not_gt fun h => hh (mem_iUnion.2 ⟨c,Or.inr h⟩)
  refine (measure_mono hsub).trans ((measure_iUnion_fintype_le _ _).trans ?_)
  calc
    _ ≤ ∑ _c : C, ENNReal.ofReal ((R*K₀+K₁+K₂)*w) := by
      refine sum_le_sum fun c _ => ?_
      have h₁ : P.sampleLaw n (E₁ c) ≤ ENNReal.ofReal (K₁*w) :=
        hAvg r₁ N₁ K₁ b₁ hK₁.le hb₁ ((min_le_right _ _).trans (min_le_left _ _)) hβ₁
          (((le_max_left N₁ N₂).trans (le_max_left _ _)).trans hN)
          (by unfold M₀ at hM; linarith [abs_nonneg m₀, le_abs_self m₁, abs_nonneg m₂])
          hA₁ c
      have h₂ : P.sampleLaw n (E₂ c) ≤ ENNReal.ofReal (K₂*w) :=
        hAvg r₂ N₂ K₂ b₂ hK₂.le hb₂ ((min_le_right _ _).trans (min_le_right _ _)) hβ₂
          (((le_max_right N₁ N₂).trans (le_max_left _ _)).trans hN)
          (by unfold M₀ at hM; linarith [abs_nonneg m₀, abs_nonneg m₁, le_abs_self m₂])
          hA₂ c
      have hu := (measure_union_le (μ := P.sampleLaw n) (EM c) (E₁ c)).trans
        (add_le_add (hMax' c) h₁)
      refine ((measure_union_le (EM c ∪ E₁ c) (E₂ c)).trans (add_le_add hu h₂)).trans_eq ?_
      rw [← ENNReal.ofReal_add (by positivity) (by positivity),
        ← ENNReal.ofReal_add (by positivity) (by positivity)]
      congr 1
      ring
    _ = _ := by
      rw [sum_const,nsmul_eq_mul, ← ENNReal.ofReal_natCast,
        ← ENNReal.ofReal_mul (Nat.cast_nonneg _), ← mul_assoc] <;> rfl

end TensorEngine.VardimReal.BetaStar.Program
