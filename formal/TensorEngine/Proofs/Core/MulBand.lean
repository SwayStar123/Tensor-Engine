/- A tall transpose bound cannot simply be continued through a gate. With independent standard
   Gaussian preactivations and comparable fans, even the upper estimate fails uniformly over
   the incoming signal. This is not a claim about a particular loss gradient. -/
import Mathlib.Analysis.SpecialFunctions.Pow.Asymptotics
import TensorEngine.Proofs.ElementwiseBasic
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

/-- Both the raw projection and its SiLU image satisfy the two tail conditions. -/
theorem gate_tails :
    ∀ φ ∈ [(id : ℝ → ℝ), Ops.silu], (∀ x, |φ x| ≤ |x|) ∧ (∀ x, 0 ≤ x → x ≤ 2 * φ x) := by
  simp only [List.mem_cons, List.not_mem_nil, or_false]
  rintro φ (rfl | rfl)
  · refine ⟨fun _ => le_rfl, fun x hx => ?_⟩
    simp only [id]
    linarith
  refine ⟨fun x => (abs_silu_facts x).1, fun x hx => ?_⟩
  have h := Real.sigmoid_strictMono.monotone hx
  rw [Real.sigmoid_zero] at h
  rw [Ops.silu_real]
  nlinarith [mul_le_mul_of_nonneg_left h hx]

end TensorEngine.Core.MulBackward
