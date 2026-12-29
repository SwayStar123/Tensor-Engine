/- A tall transpose bound cannot simply be continued through a gate. With independent standard
   Gaussian preactivations and comparable fans, even the upper estimate fails uniformly over
   the incoming signal. This is not a claim about a particular loss gradient. -/
import Mathlib.Analysis.SpecialFunctions.Pow.Asymptotics
import TensorEngine.Proofs.ElementwiseBasic
import TensorEngine.Proofs.GaussMoments
import TensorEngine.Proofs.Gaussian.Basic
import TensorEngine.Proofs.TransposeBounds.Chi

open Filter MeasureTheory ProbabilityTheory Topology
open TensorEngine.TransposeBounds

noncomputable section

namespace TensorEngine.Core.MulBackward

variable {m n : ℕ}

abbrev gateLaw (n : ℕ) := Measure.pi fun _ : Fin n => gaussianReal 0 1

/-- Gate after the transpose, at unit gain. The RHS uses the CLT squared norm n‖g‖²
    times the gate mean square, as required for a uniform weighted analogue of `tall_band`. -/
def UniformUpper (W : Fin m → Fin n → ℝ) (B : Fin n → ℝ) (C : ℝ) : Prop :=
  ∀ g : Fin m → ℝ,
    ∑ j, Ops.mulElem (Ops.linearT 1 W g j) (B j) ^ 2 ≤ C * (∑ j, B j ^ 2) * ∑ i, g i ^ 2

/-- Test the upstream signal given by one column, itself a single forward query. -/
theorem UniformUpper.column {W : Fin m → Fin n → ℝ} {B : Fin n → ℝ} {C : ℝ}
    (h : UniformUpper W B C) (hC : 0 ≤ C) (j : Fin n) :
    (∑ i, W i j ^ 2) * B j ^ 2 ≤ C * ∑ l, B l ^ 2 := by
  let g := fun i => W i j
  have ha := (Finset.single_le_sum (f := fun l => Ops.mulElem (Ops.linearT 1 W g l) (B l) ^ 2)
    (fun _ _ => sq_nonneg _) (Finset.mem_univ j)).trans (h g)
  have he : Ops.linearT 1 W g j = ∑ i, W i j ^ 2 := by simp [g, sq]
  rw [Ops.mulElem, he, mul_pow, sq, mul_assoc] at ha
  have hs : 0 ≤ ∑ i, W i j ^ 2 := Finset.sum_nonneg fun _ _ => sq_nonneg _
  rcases hs.eq_or_lt with hz | hp
  · rw [← hz, zero_mul]
    positivity
  · rw [mul_comm (C * _)] at ha
    exact le_of_mul_le_mul_left ha hp

private theorem bad_cols (m n : ℕ) :
    GaussianCond.law m n 1 {W | ∃ j, ∑ i, W i j ^ 2 < (m : ℝ) / 2} ≤
      (n : ENNReal) * ENNReal.ofReal (Real.exp (-(m : ℝ) / 16)) := by
  rw [Set.ofPred_exists]
  refine (measure_iUnion_fintype_le _ _).trans ?_
  have h := chi_sq_lower m (show 0 ≤ (m : ℝ) / 16 by positivity)
  have hs : Real.sqrt ((m : ℝ) * (m / 16)) = m / 4 := by
    rw [show (m : ℝ) * (m / 16) = (m / 4) ^ 2 by ring, Real.sqrt_sq (by positivity)]
  rw [hs, show (m : ℝ) - 2 * (m / 4) = m / 2 by ring, neg_div'] at h
  have hbound (j : Fin n) : GaussianCond.law m n 1 {W | ∑ i, W i j ^ 2 < (m : ℝ) / 2} ≤
      ENNReal.ofReal (Real.exp (-(m : ℝ) / 16)) := by
    have mp : MeasurePreserving (fun W : Fin m → Fin n → ℝ => fun l i => W i l)
        (GaussianCond.law m n 1) (GaussianCond.law n m 1) :=
      ⟨by fun_prop, GaussianCond.law_map_transpose _ _ _⟩
    exact (((measurePreserving_eval (fun _ : Fin n => gateLaw m) j).comp mp).measure_preimage_le _).trans h
  simpa only [Finset.sum_const, nsmul_eq_mul, Finset.card_univ, Fintype.card_fin] using
    Finset.sum_le_sum (s := Finset.univ) (fun j _ => hbound j)

private theorem prob_le (φ : ℝ → ℝ) (hu : ∀ x, |φ x| ≤ |x|) (hl : ∀ x, 0 ≤ x → x ≤ 2 * φ x)
    {C A : ℝ} (hC : 0 ≤ C) (hm : 0 < (m : ℝ)) (h : (n : ℝ) ≤ A * m) :
    ((gateLaw n).prod (GaussianCond.law m n 1)) {p | UniformUpper p.2 (φ ∘ p.1) C} ≤
      ENNReal.ofReal (Real.exp (-(n : ℝ))) +
        (gaussianReal 0 1 (Set.Iic (Real.sqrt (40 * C * A)))) ^ n +
        n * ENNReal.ofReal (Real.exp (-(m : ℝ) / 16)) := by
  let X := {x : Fin n → ℝ | (5 : ℝ) * n < ∑ j, x j ^ 2}
  let T := Set.univ.pi (fun _ : Fin n => Set.Iic (Real.sqrt (40 * C * A)))
  let Y := {W : Fin m → Fin n → ℝ | ∃ j, ∑ i, W i j ^ 2 < (m : ℝ) / 2}
  have sub : {p : (Fin n → ℝ) × (Fin m → Fin n → ℝ) | UniformUpper p.2 (φ ∘ p.1) C} ⊆
      ((X ∪ T) ×ˢ Set.univ) ∪ (Set.univ ×ˢ Y) := by
    rintro ⟨x, W⟩ hw
    by_cases hy : W ∈ Y
    · exact Or.inr ⟨Set.mem_univ _, hy⟩
    left
    refine ⟨?_, Set.mem_univ _⟩
    by_cases hx : x ∈ X
    · exact Or.inl hx
    right
    change UniformUpper W (φ ∘ x) C at hw
    have hb : ∑ j, (φ ∘ x) j ^ 2 ≤ 5 * n := by
      exact (Finset.sum_le_sum (fun j _ => sq_le_sq.mpr (hu (x j)))).trans (not_lt.mp hx)
    intro j _
    change x j ≤ Real.sqrt _
    by_cases hxj : 0 ≤ x j
    · have hcol : (m : ℝ) / 2 ≤ ∑ i, W i j ^ 2 := not_lt.mp fun bad => hy ⟨j, bad⟩
      have hsq := (mul_le_mul_of_nonneg_right hcol (sq_nonneg ((φ ∘ x) j))).trans
        ((hw.column hC j).trans (mul_le_mul_of_nonneg_left (hb.trans (mul_le_mul_of_nonneg_left h (by norm_num))) hC))
      apply Real.le_sqrt_of_sq_le
      apply le_of_mul_le_mul_left _ hm
      have hh := pow_le_pow_left₀ hxj (hl (x j) hxj) 2
      simp only [Function.comp_apply] at hsq
      nlinarith [mul_le_mul_of_nonneg_left hh hm.le]
    · exact (le_of_not_ge hxj).trans (Real.sqrt_nonneg _)
  have hx : gateLaw n X ≤ ENNReal.ofReal (Real.exp (-(n : ℝ))) := by
    have t := chi_sq_upper n (show 0 ≤ (n : ℝ) by positivity)
    rw [Real.sqrt_mul_self (Nat.cast_nonneg _), show (n : ℝ) + 2 * n + 2 * n = 5 * n by ring] at t
    exact t
  refine (measure_mono sub).trans ((measure_union_le _ _).trans ?_)
  rw [Measure.prod_prod, Measure.prod_prod, measure_univ, measure_univ, mul_one, one_mul]
  refine add_le_add ((measure_union_le _ _).trans (add_le_add hx ?_)) (bad_cols m n)
  unfold gateLaw T
  rw [Measure.pi_pi]
  simp

/-- If fan-out is at least a fixed fraction of fan-in, the probability of *any fixed*
    uniform upper constant tends to zero, even with Gaussian gate input independent of W. -/
theorem no_uniform_upper (φ : ℝ → ℝ) (hu : ∀ x, |φ x| ≤ |x|) (hl : ∀ x, 0 ≤ x → x ≤ 2 * φ x)
    (a : ℕ → ℕ) {A C : ℝ} (hA : 0 < A) (hC : 0 ≤ C) (ha : ∀ᶠ n : ℕ in atTop, (n : ℝ) ≤ A * a n) :
    Tendsto (fun n => ((gateLaw n).prod (GaussianCond.law (a n) n 1))
      {p | UniformUpper p.2 (φ ∘ p.1) C}) atTop (𝓝 0) := by
  let t := Real.sqrt (40 * C * A)
  have hp : gaussianReal 0 1 (Set.Iic t) < 1 := by
    have hh : 0 < gaussianReal 0 1 (Set.Ioi t) :=
      pos_iff_ne_zero.mpr fun h => (by simpa using gaussianReal_absolutelyContinuous' 0 one_ne_zero h : False)
    rw [← Set.compl_Ioi, prob_compl_eq_one_sub measurableSet_Ioi]
    exact ENNReal.sub_lt_self ENNReal.one_ne_top one_ne_zero hh.ne'
  have hg := ENNReal.tendsto_pow_atTop_nhds_zero_of_lt_one hp
  have he := ENNReal.tendsto_ofReal (Real.tendsto_exp_atBot.comp
    (tendsto_neg_atTop_atBot.comp (tendsto_natCast_atTop_atTop (R := ℝ))))
  have hc := ENNReal.tendsto_ofReal
    ((tendsto_rpow_mul_exp_neg_mul_atTop_nhds_zero 1 (1 / (16 * A)) (by positivity)).comp
      (tendsto_natCast_atTop_atTop (R := ℝ)))
  simp only [Function.comp_def, Real.rpow_one, ENNReal.ofReal_zero] at he hc
  have hs := (he.add hg).add hc
  simp only [zero_add] at hs
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hs (.of_forall fun _ => zero_le) ?_
  filter_upwards [ha, eventually_gt_atTop 0] with n hn hn0
  have hm : (0 : ℝ) < a n := pos_of_mul_pos_right
    (lt_of_lt_of_le (by exact_mod_cast hn0 : (0 : ℝ) < n) hn) hA.le
  refine (prob_le φ hu hl hC hm hn).trans (add_le_add le_rfl ?_)
  rw [ENNReal.ofReal_mul (Nat.cast_nonneg _), ENNReal.ofReal_natCast]
  apply mul_le_mul_right
  apply ENNReal.ofReal_le_ofReal
  apply Real.exp_le_exp.mpr
  field_simp
  linarith

/-- Both the raw projection and its SiLU image are measurable and satisfy the two tail conditions. -/
theorem gate_tails :
    ∀ φ ∈ [(id : ℝ → ℝ), Ops.silu], Measurable φ ∧ (∀ x, |φ x| ≤ |x|) ∧ (∀ x, 0 ≤ x → x ≤ 2 * φ x) := by
  simp only [List.mem_cons, List.not_mem_nil, or_false]
  rintro φ (rfl | rfl)
  · refine ⟨measurable_id, fun _ => le_rfl, fun x hx => ?_⟩
    simp only [id]
    linarith
  refine ⟨?_, fun x => (abs_silu_facts x).1, fun x hx => ?_⟩
  · rw [show Ops.silu = fun x => x * Real.sigmoid x from funext Ops.silu_real]
    exact measurable_id.mul _root_.continuous_sigmoid.measurable
  have h := Real.sigmoid_strictMono.monotone hx
  rw [Real.sigmoid_zero] at h
  rw [Ops.silu_real]
  nlinarith [mul_le_mul_of_nonneg_left h hx]

private theorem transpose_moment (j : Fin n) (a : ℝ) :
    (∫ W, Ops.linearT 1 W (fun _ => a) j ^ 2 ∂GaussianCond.law m n 1) = m * a ^ 2 := by
  let col := fun W : Fin m → Fin n → ℝ => fun i => W i j
  have hc : MeasurePreserving col (GaussianCond.law m n 1) (gateLaw m) :=
    (measurePreserving_eval (fun _ : Fin n => gateLaw m) j).comp
      ⟨by fun_prop, GaussianCond.law_map_transpose _ _ _⟩
  let Y := fun w : Fin m → ℝ => (∑ i, w i * a) * (1 : ℝ)
  have hy : Measurable Y := by
    unfold Y
    fun_prop
  have h : (gateLaw m).map Y = gaussianReal 0 ((m : ℝ) * a ^ 2).toNNReal := by
    simpa [Y, gateLaw] using GaussianCond.map_row_gaussian_var 1 1 (fun _ : Fin m => a)
  have he : (∫ w, Y w ^ 2 ∂gateLaw m) = m * a ^ 2 := by
    rw [← integral_map hy.aemeasurable (show Measurable (fun z : ℝ => z ^ 2) by fun_prop).aestronglyMeasurable, h,
      integral_sq_gaussianReal_zero, Real.coe_toNNReal _ (by positivity)]
  rw [← hc.map_eq, integral_map hc.measurable.aemeasurable (hy.pow_const 2).aestronglyMeasurable] at he
  simpa [Ops.linearT_apply, Y, col, mul_comm a] using he

/-- Even exact CLT second moments at *every* coordinate do not imply an upper comparison in
    expectation. A signal decided from the gate preactivations alone (independent of W) can concentrate its
    energy on the rare event that all preactivations are large. This is not a network loss. -/
theorem no_marginal_upper (φ : ℝ → ℝ) (hf : Measurable φ) (hu : ∀ x, |φ x| ≤ |x|)
    (hl : ∀ x, 0 ≤ x → x ≤ 2 * φ x) {C : ℝ} (hC : 0 ≤ C) (hm : 0 < m) (n : ℕ) :
    let μ := (gateLaw n).prod (GaussianCond.law m n 1)
    ∃ g : (Fin n → ℝ) → Fin m → ℝ, Measurable g ∧ (∫ x, ∑ i, g x i ^ 2 ∂gateLaw n) = 1 ∧
      ∀ j : Fin n,
        let DY := fun p => Ops.linearT 1 p.2 (g p.1) j
        (∫ p, DY p ^ 2 ∂μ) = 1 ∧ (∫ x, φ (x j) ^ 2 ∂gateLaw n) ≤ 1 ∧
          C < ∫ p, Ops.mulElem (DY p) (φ (p.1 j)) ^ 2 ∂μ := by
  intro μ
  let r := 2 * Real.sqrt (C + 1)
  let E := Set.univ.pi (fun _ : Fin n => Set.Ioi r)
  have hE : MeasurableSet E := MeasurableSet.univ_pi fun _ => measurableSet_Ioi
  let p := (gateLaw n).real E
  have hp : 0 < p := by
    apply ENNReal.toReal_pos _ (measure_ne_top _ _)
    unfold gateLaw E
    rw [Measure.pi_pi]
    simp only [Finset.prod_const, Finset.card_univ, Fintype.card_fin]
    exact pow_ne_zero _ fun h => by simpa using gaussianReal_absolutelyContinuous' 0 one_ne_zero h
  let a := (Real.sqrt (p * m))⁻¹
  let g := E.indicator (fun _ => fun _ : Fin m => a)
  have scale : p * (m * a ^ 2) = 1 := by
    rw [← mul_assoc, show a ^ 2 = (p * m)⁻¹ by
      unfold a
      rw [inv_pow, Real.sq_sqrt (by positivity)]]
    exact mul_inv_cancel₀ (by positivity)
  refine ⟨g, measurable_const.indicator hE, ?_, fun j => ?_⟩
  · have hs : (fun x => ∑ i, g x i ^ 2) = E.indicator (fun _ => (m : ℝ) * a ^ 2) := by
      funext x
      by_cases h : x ∈ E <;> simp [g, h]
    rw [hs, integral_indicator hE, setIntegral_const, smul_eq_mul]
    exact scale
  have eval (F : (Fin n → ℝ) → ℝ) :
      (∫ z, Ops.mulElem (Ops.linearT 1 z.2 (g z.1) j) (F z.1) ^ 2 ∂μ) =
        (∫ x in E, F x ^ 2 ∂gateLaw n) * (m * a ^ 2) := by
    rw [← integral_indicator hE, ← transpose_moment (m := m) j a, ← integral_prod_mul]
    refine integral_congr_ae (ae_of_all _ fun z => ?_)
    by_cases h : z.1 ∈ E <;> simp [g, h, Ops.mulElem, mul_pow, mul_comm]
  have hu' := measurePreserving_eval (fun _ : Fin n => gaussianReal 0 1) j
  have hX : MemLp (fun x => x j) 2 (gateLaw n) := by
    simpa using (memLp_id_gaussianReal 2).comp_measurePreserving hu'
  have hB : MemLp (fun x => φ (x j)) 2 (gateLaw n) :=
    hX.norm.mono' (hf.comp (measurable_pi_apply j)).aestronglyMeasurable (ae_of_all _ fun x => hu _)
  refine ⟨?_, ?_, ?_⟩
  · simpa [Ops.mulElem, setIntegral_const, p] using (eval (fun _ => 1)).trans (by simpa [p] using scale)
  · refine (integral_mono hB.integrable_sq hX.integrable_sq (fun x => sq_le_sq.mpr (hu _))).trans_eq ?_
    have he := integral_map (μ := Measure.pi fun _ : Fin n => gaussianReal 0 1) hu'.measurable.aemeasurable
      (show Measurable (fun z : ℝ => z ^ 2) by fun_prop).aestronglyMeasurable
    rw [hu'.map_eq, integral_sq_std] at he
    exact he.symm
  · rw [eval (fun x => φ (x j))]
    have hs : (∫ _ in E, C + 1 ∂gateLaw n) ≤ ∫ x in E, φ (x j) ^ 2 ∂gateLaw n := by
      refine setIntegral_mono_on (integrable_const _) hB.integrable_sq.integrableOn hE fun x hx => ?_
      have hxj : 2 * Real.sqrt (C + 1) < x j := hx j (Set.mem_univ _)
      have h := hxj.trans_le (hl _ (lt_trans (by positivity) hxj).le)
      exact Real.sqrt_le_iff.mp (by linarith : Real.sqrt (C + 1) ≤ φ (x j)) |>.2
    rw [setIntegral_const, smul_eq_mul] at hs
    apply lt_of_lt_of_le _ (mul_le_mul_of_nonneg_right hs (by positivity))
    change C < p * (C + 1) * _
    rw [mul_comm p, mul_assoc, scale]
    linarith

end TensorEngine.Core.MulBackward
