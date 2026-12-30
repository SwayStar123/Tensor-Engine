/- Uniform scale of a tall Gaussian transpose. Use the coarse Gram net for the upper
   bound, then a finer net with a multiplicative small ball for the lower bound. -/
import Mathlib.Analysis.Complex.ExponentialBounds
import TensorEngine.Proofs.Composition3.RectOpNorm
import TensorEngine.Proofs.Gaussian.Basic
import TensorEngine.Proofs.TransposeBounds.GramNet

open MeasureTheory ProbabilityTheory Finset Real
open TensorEngine.Comp3 (rectCLM rectCLM_apply)

noncomputable section

namespace TensorEngine.TransposeBounds

variable {a b : ℕ}

private abbrev Vec (a : ℕ) := EuclideanSpace ℝ (Fin a)
private abbrev Table (b a : ℕ) := Fin b → Fin a → ℝ

private lemma unit_lower {p B : ℝ} (hp : 0 ≤ p) (hp1 : p ≤ 1) (hB : 0 ≤ B)
    (A : Vec a →L[ℝ] Vec b) (hi : ∀ x, ‖A x‖ ≤ 5 * B * ‖x‖)
    {N : Finset (Vec a)} (cover : ∀ x : Vec a, ‖x‖ ≤ 1 → ∃ y ∈ N, ‖x - y‖ ≤ p / 12)
    (lo : ∀ y ∈ N, p * B * ‖y‖ ≤ ‖A y‖) (x : Vec a) (hx : ‖x‖ = 1) :
    p / 2 * B ≤ ‖A x‖ := by
  obtain ⟨y, hy, hd⟩ := cover x hx.le
  have h1 : 11 / 12 ≤ ‖y‖ := by linarith [norm_sub_norm_le x y]
  have h2 := hi (x - y)
  rw [map_sub] at h2
  have h3 := mul_le_mul_of_nonneg_left hd (show 0 ≤ 5 * B by positivity)
  have h4 := mul_le_mul_of_nonneg_left h1 (mul_nonneg hp hB)
  linarith [lo y hy, norm_sub_norm_le (A y) (A x), norm_sub_rev (A y) (A x)]

private lemma normalize_iff (A : Vec a →L[ℝ] Vec b) (x : Vec a) (hx : x ≠ 0) (r : ℝ) :
    r * ‖x‖ ≤ ‖A x‖ ↔ r ≤ ‖A (‖x‖⁻¹ • x)‖ := by
  rw [map_smul, norm_smul, norm_inv, norm_norm, ← div_eq_inv_mul, le_div_iff₀ (norm_pos_iff.mpr hx)]

private lemma point_small (t : ℝ) (x : Vec a) :
    Limits.weightLaw b a {E | ¬ (exp (-t) * √b * ‖x‖ ≤ ‖rectCLM E x‖)} ≤
      ENNReal.ofReal (exp ((1/2 - t) * b)) := by
  by_cases hx : x = 0
  · simp [hx]
  let y := ‖x‖⁻¹ • x
  have hy : ‖y‖ = 1 := by
    unfold y
    rw [norm_smul, norm_inv, norm_norm, inv_mul_cancel₀ (norm_ne_zero_iff.mpr hx)]
  have mp : MeasurePreserving (fun E : Table b a => fun j => ∑ i, E j i * y i)
      (Limits.weightLaw b a) (Measure.pi fun _ : Fin b => gaussianReal 0 1) :=
    ⟨by fun_prop, col_law y.ofLp (by rw [← EuclideanSpace.real_norm_sq_eq, hy, one_pow])⟩
  refine le_trans (measure_mono ?_) ((mp.measure_preimage_le _).trans (chi_sq_small b t))
  intro E h
  have h' : ‖rectCLM E y‖ < exp (-t) * √b :=
    lt_of_not_ge (mt (normalize_iff (rectCLM E) x hx _).mpr h)
  have hs := pow_le_pow_left₀ (norm_nonneg _) h'.le 2
  rw [EuclideanSpace.real_norm_sq_eq, mul_pow, sq_sqrt (Nat.cast_nonneg _)] at hs
  exact hs

private lemma exp_three : 9 ≤ exp 3 := by
  have h := pow_le_pow_left₀ (by norm_num) exp_one_gt_d9.le 3
  rw [← exp_nat_mul] at h
  norm_num at h
  linarith

private lemma upper (hab : (a : ℝ) ≤ b) :
    Limits.weightLaw b a {E | ¬ ∀ x, ‖rectCLM E x‖ ≤ 5 * √b * ‖x‖} ≤
      ENNReal.ofReal (2 * exp (-(b : ℝ))) := by
  have h := gram_tail (d := b) (D := b) (r := a) (fun i j => if i = j then (1 : ℝ) else 0)
    (fun i j => by simp [eq_comm]) (fun i j => by simp) (by simp) (u := 4 * b) (by positivity)
  simp only [ite_mul, one_mul, zero_mul, sum_ite_eq, mem_univ, ite_true] at h
  refine le_trans (measure_mono ?_) (h.trans (ENNReal.ofReal_le_ofReal ?_))
  · intro E hn
    by_contra hc
    apply hn
    intro x
    have hc' := le_of_not_gt fun h' => hc ⟨x.ofLp, h'⟩
    have he : √((b : ℝ) * (4 * b)) = 2 * b := by
      rw [show (b : ℝ) * (4 * b) = (2 * b : ℝ) ^ 2 by ring, sqrt_sq (by positivity)]
    rw [he] at hc'
    apply le_of_sq_le_sq _ (by positivity)
    rw [mul_pow, mul_pow, sq_sqrt (Nat.cast_nonneg _), EuclideanSpace.real_norm_sq_eq,
      EuclideanSpace.real_norm_sq_eq]
    simp only [rectCLM_apply]
    linarith [(le_abs_self _).trans hc']
  · calc
      _ ≤ 2 * exp 3 ^ a * exp (-(4 * b)) := by
        gcongr
        exact exp_three
      _ ≤ _ := by
        rw [← exp_nat_mul, mul_assoc, ← exp_add]
        gcongr
        linarith

private lemma net_cost {t : ℝ} (ht : 0 ≤ t) (hab : (a : ℝ) ≤ b)
    (hgap : 6 * (b : ℝ) ≤ t * (b - a)) :
    (1 + 2 / (exp (-t) / 12)) ^ a * exp ((1/2 - t) * b) ≤ exp (-(b : ℝ)) := by
  have he : 25 ≤ exp 4 := by
    have h := pow_le_pow_left₀ (by norm_num) exp_one_gt_d9.le 4
    rw [← exp_nat_mul] at h
    norm_num at h
    linarith
  have hbase : 1 + 2 / (exp (-t) / 12) ≤ exp (4 + t) := by
    rw [exp_add, exp_neg, div_div_eq_mul_div, div_inv_eq_mul]
    nlinarith [one_le_exp_iff.mpr ht]
  calc
    _ ≤ exp (4 + t) ^ a * exp ((1/2 - t) * b) := by gcongr
    _ ≤ _ := by
      rw [← exp_nat_mul, ← exp_add, exp_le_exp]
      linarith [Nat.cast_nonneg b (α := ℝ)]

private theorem rect_band {t : ℝ} (ht : 0 ≤ t) (hab : (a : ℝ) ≤ b)
    (hgap : 6 * (b : ℝ) ≤ t * (b - a)) :
    Limits.weightLaw b a {E | ¬ ∀ x, exp (-t) / 2 * √b * ‖x‖ ≤ ‖rectCLM E x‖ ∧
        ‖rectCLM E x‖ ≤ 5 * √b * ‖x‖} ≤ ENNReal.ofReal (3 * exp (-(b : ℝ))) := by
  obtain ⟨N, -, cover, card⟩ := Programs.Stab.exists_net (n := a) (ε := exp (-t) / 12) (by positivity)
  let bad (y : Vec a) := {E : Table b a | ¬ (exp (-t) * √b * ‖y‖ ≤ ‖rectCLM E y‖)}
  have hnet : Limits.weightLaw b a (⋃ y ∈ N, bad y) ≤ ENNReal.ofReal (exp (-(b : ℝ))) := by
    refine (measure_biUnion_finset_le _ _).trans ((sum_le_sum fun y _ => point_small t y).trans ?_)
    rw [sum_const, nsmul_eq_mul, ← ENNReal.ofReal_natCast, ← ENNReal.ofReal_mul (by positivity)]
    exact ENNReal.ofReal_le_ofReal ((mul_le_mul_of_nonneg_right card (exp_pos _).le).trans (net_cost ht hab hgap))
  rw [show 3 * exp (-(b : ℝ)) = 2 * exp (-b) + exp (-b) by ring, ENNReal.ofReal_add (by positivity) (by positivity)]
  refine le_trans (measure_mono ?_) ((measure_union_le _ _).trans (add_le_add (upper hab) hnet))
  intro E hE
  by_contra hn
  simp only [Set.mem_union, Set.mem_iUnion, Set.mem_ofPred_eq, bad, not_or, not_exists, not_not] at hn
  apply hE
  intro x
  refine ⟨?_, hn.1 x⟩
  by_cases hx : x = 0
  · simp [hx]
  rw [normalize_iff _ _ hx]
  apply unit_lower (exp_pos _).le (exp_le_one_iff.mpr (by linarith)) (sqrt_nonneg _) _ hn.1 cover hn.2
  rw [norm_smul, norm_inv, norm_norm, inv_mul_cancel₀ (norm_ne_zero_iff.mpr hx)]

/-- Simultaneous over every gradient and scalar gain, including ones chosen after seeing W.
    The gain k includes the entry standard deviation. Divide through by b for mean squares. -/
theorem tall_band {ρ : ℝ} (hρ : ρ < 1) (hab : (a : ℝ) ≤ ρ * b) :
    Limits.weightLaw a b {W | ∃ (g : Fin a → ℝ) (k : ℝ),
      ¬ ((exp (-(6 / (1 - ρ))) / 2) ^ 2 * b * (k ^ 2 * ∑ i, g i ^ 2) ≤ ∑ j, Ops.linearT k W g j ^ 2 ∧
        ∑ j, Ops.linearT k W g j ^ 2 ≤ 25 * b * (k ^ 2 * ∑ i, g i ^ 2))} ≤
      ENNReal.ofReal (3 * exp (-(b : ℝ))) := by
  let t := 6 / (1 - ρ)
  have ht : 0 ≤ t := div_nonneg (by norm_num) (by linarith)
  have hab' : (a : ℝ) ≤ b := hab.trans (mul_le_of_le_one_left (by positivity) hρ.le)
  have gap : 6 * (b : ℝ) ≤ t * (b - a) := by
    calc
      _ = t * (b - ρ * b) := by
        rw [show (b : ℝ) - ρ * b = (1 - ρ) * b by ring, ← mul_assoc,
          div_mul_cancel₀ _ (sub_pos.mpr hρ).ne']
      _ ≤ _ := by gcongr
  have tr : MeasurePreserving (fun W : Table a b => fun j i => W i j)
      (Limits.weightLaw a b) (Limits.weightLaw b a) :=
    ⟨by fun_prop, GaussianCond.law_map_transpose a b 1⟩
  refine le_trans (measure_mono ?_) ((tr.measure_preimage_le _).trans (rect_band ht hab' gap))
  rintro W ⟨g, k, hk⟩ h
  apply hk
  let A := rectCLM (fun j i => W i j)
  let x : Vec a := WithLp.toLp 2 g
  have he : ∑ j, Ops.linearT k W g j ^ 2 = ‖A x‖ ^ 2 * k ^ 2 := by
    simp only [Ops.linearT_apply, mul_pow, EuclideanSpace.real_norm_sq_eq, A, x, rectCLM_apply, mul_comm]
    rw [mul_sum]
  rw [he, show ∑ i, g i ^ 2 = ‖x‖ ^ 2 from (EuclideanSpace.real_norm_sq_eq x).symm]
  obtain ⟨lo, hi⟩ := h x
  have hl := pow_le_pow_left₀ (by positivity) lo 2
  have hu := pow_le_pow_left₀ (norm_nonneg _) hi 2
  rw [mul_pow, mul_pow, sq_sqrt (Nat.cast_nonneg _)] at hl hu
  constructor
  · convert mul_le_mul_of_nonneg_right hl (sq_nonneg k) using 1
    ring
  · convert mul_le_mul_of_nonneg_right hu (sq_nonneg k) using 1
    ring

/-- A nonzero signal depending on the first column, at aspect 1/4. -/
theorem tall_band_witness :
    Limits.weightLaw 16 64 {W |
      (∑ j, Ops.linearT 1 W (fun i => 1 + W i 0 ^ 2) j ^ 2) < (exp (-8) / 2) ^ 2 * 64 * 16} ≤
      ENNReal.ofReal (1 / 1000000) := by
  have he : 3000000 ≤ exp 64 := by
    have h := pow_le_pow_left₀ (by norm_num) exp_three 7
    rw [← exp_nat_mul] at h
    exact (show (3000000 : ℝ) ≤ 9 ^ 7 by norm_num).trans (h.trans (exp_le_exp.mpr (by norm_num)))
  have ht := tall_band (a := 16) (b := 64) (ρ := 1/4) (by norm_num) (by norm_num)
  refine le_trans (measure_mono ?_) (ht.trans (ENNReal.ofReal_le_ofReal ?_))
  · intro W h
    refine ⟨fun i => 1 + W i 0 ^ 2, 1, fun band => ?_⟩
    have hsum : (16 : ℝ) ≤ ∑ i, (1 + W i 0 ^ 2) ^ 2 := by
      simpa using sum_le_sum (s := univ) (f := fun _ : Fin 16 => (1 : ℝ))
        (g := fun i => (1 + W i 0 ^ 2) ^ 2) (fun i _ => by nlinarith [sq_nonneg (W i 0)])
    simp only [Set.mem_ofPred_eq] at h
    refine not_lt_of_ge ?_ h
    have lo := band.1
    norm_num only [one_pow, one_mul, Nat.cast_ofNat, show (6 : ℝ) / (1 - 1/4) = 8 by norm_num] at lo
    exact (mul_le_mul_of_nonneg_left hsum (by positivity)).trans lo
  · rw [exp_neg, ← div_eq_mul_inv, div_le_div_iff₀ (exp_pos _) (by norm_num)]
    push_cast
    linarith

end TensorEngine.TransposeBounds
