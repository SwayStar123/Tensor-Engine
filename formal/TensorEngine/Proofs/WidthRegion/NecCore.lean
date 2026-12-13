import TensorEngine.Proofs.WidthRegion.NecTail

open MeasureTheory ProbabilityTheory Finset
open scoped ENNReal
open TensorEngine.Programs (stdPi)

noncomputable section

namespace TensorEngine.WidthRegion

/-- The ±1 sign gate: h² ≡ 1, so the conditional variance is exactly 1. -/
def hSign (t : ℝ) : ℝ := if t < 0 then -1 else 1

lemma hSign_sq (t : ℝ) : hSign t ^ 2 = 1 := by
  unfold hSign
  split_ifs <;> norm_num

lemma hSign_mul (t : ℝ) : t * hSign t = |t| := by
  unfold hSign
  split_ifs with h
  · rw [abs_of_neg h]
    ring
  · rw [abs_of_nonneg (not_lt.1 h)]
    ring

lemma measurable_hSign : Measurable hSign :=
  Measurable.ite (measurableSet_lt measurable_id measurable_const) measurable_const measurable_const

lemma meanSq_hSign {a : ℕ} (ha : 0 < a) (g : Fin a → ℝ) : meanSq hSign g = 1 := by
  unfold meanSq
  simp only [hSign_sq, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one]
  exact div_self (Nat.cast_ne_zero.2 ha.ne')

lemma meanProd_hSign {a : ℕ} (g : Fin a → ℝ) : meanProd hSign g = (∑ i, |g i|) / a := by
  unfold meanProd
  simp only [hSign_mul]

lemma mixture_hSign {a b : ℕ} (ha : 0 < a) (g : Fin a → ℝ) (z : Fin b → ℝ) (j : Fin b) :
    mixture hSign g z j = √((a : ℝ) / b) * ((∑ i, |g i|) / a) + (z j - (∑ k, z k) / b) := by
  unfold mixture
  rw [meanSq_hSign ha, meanProd_hSign, Real.sqrt_one, one_mul]

lemma centre_hSign (d : ℕ) (γ : ℝ) :
    centre hSign (fun x => x ^ d) γ = Qstar d (γ * absMean) := by
  unfold centre
  have h1 : ∫ t, t * hSign t ∂gaussianReal 0 1 = absMean := by
    simp only [hSign_mul]
    rfl
  have h2 : (∫ t, hSign t ^ 2 ∂gaussianReal 0 1).toNNReal = 1 := by
    simp [hSign_sq]
  rw [h1, h2]
  have h3 : gaussianReal (γ * absMean) 1 = (gaussianReal 0 1).map (fun t => t + γ * absMean) := by
    rw [gaussianReal_map_add_const, zero_add]
  rw [h3, integral_map (by fun_prop) (by fun_prop)]
  unfold Qstar
  simp_rw [add_comm (γ * absMean)]

/-- x^d - y^d ≥ (x - y) y^(d-1) in absolute value on the nonnegative reals. -/
lemma abs_pow_sub_pow_ge {d : ℕ} (hd : 1 ≤ d) {x y : ℝ} (hx : 0 ≤ x) (hy : 0 ≤ y) :
    |x - y| * y ^ (d - 1) ≤ |x ^ d - y ^ d| := by
  have hs : 0 ≤ ∑ i ∈ range d, x ^ i * y ^ (d - 1 - i) :=
    Finset.sum_nonneg fun i _ => mul_nonneg (pow_nonneg hx i) (pow_nonneg hy _)
  have hge : y ^ (d - 1) ≤ ∑ i ∈ range d, x ^ i * y ^ (d - 1 - i) := by
    obtain ⟨n, rfl⟩ : ∃ n, d = n + 1 := ⟨d - 1, by omega⟩
    rw [Finset.sum_range_succ']
    simp only [pow_zero, one_mul, Nat.add_sub_cancel, Nat.sub_zero]
    have : 0 ≤ ∑ i ∈ range n, x ^ (i + 1) * y ^ (n - (i + 1)) :=
      Finset.sum_nonneg fun i _ => mul_nonneg (pow_nonneg hx _) (pow_nonneg hy _)
    linarith
  rw [← geom_sum₂_mul, abs_mul, abs_of_nonneg hs]
  calc |x - y| * y ^ (d - 1) ≤ |x - y| * ∑ i ∈ range d, x ^ i * y ^ (d - 1 - i) :=
        mul_le_mul_of_nonneg_left hge (abs_nonneg _)
    _ = _ := mul_comm _ _


lemma absMean_pos : 0 < absMean := by
  have h0 : 0 ≤ absMean := integral_nonneg fun t => abs_nonneg t
  have h2 : absMean ^ 2 = 2 / Real.pi := absMean_sq
  have : 0 < absMean ^ 2 := by
    rw [h2]
    exact div_pos two_pos Real.pi_pos
  exact lt_of_le_of_ne h0 fun h => by rw [← h] at this; simp at this

/-- The deterministic core of necessity: a macroscopic shift of the mean coefficient D moves the
    d-th empirical moment of y by at least κ γ^(d-1)/√b. -/
lemma nec_det {n a b : ℕ} (hb : 0 < b) (hba : b ≤ a) {z : Fin b → ℝ} {g : Fin a → ℝ} {t c : ℝ}
    (hc : 0 < c) (ht : 0 ≤ t) (hγ0 : 1 ≤ √((a : ℝ) / b))
    (hD : c / √(a : ℝ) ≤ |(∑ i, |g i|) / a - absMean|) (hD1 : |(∑ i, |g i|) / a - absMean| < 1)
    (hclose : ∀ l ≤ n + 2, |cmom b z l - gmom l| ≤ t / √(b : ℝ) * Kc l)
    (hγ : 2 * (t * (∑ m ∈ range (n + 2 + 1), ((n + 2).choose m : ℝ) * Kc (n + 2 - m)) *
        (absMean + 2) ^ n) / (c * absMean ^ (n + 1)) ≤ √((a : ℝ) / b)) :
    c * absMean ^ (n + 1) / 2 * √((a : ℝ) / b) ^ (n + 1) / √(b : ℝ) ≤
      |qemp (n + 2) b (√((a : ℝ) / b) * ((∑ i, |g i|) / a)) z -
        Qstar (n + 2) (√((a : ℝ) / b) * absMean)| := by
  set γ := √((a : ℝ) / b) with hγdef
  set D := (∑ i, |g i|) / (a : ℝ) with hDdef
  set d₀ := absMean with hd₀
  set K' := ∑ m ∈ range (n + 2 + 1), ((n + 2).choose m : ℝ) * Kc (n + 2 - m) with hK'
  have hd₀0 : 0 < d₀ := absMean_pos
  have hb' : (0 : ℝ) < b := Nat.cast_pos.2 hb
  have ha' : (0 : ℝ) < a := Nat.cast_pos.2 (hb.trans_le hba)
  have hsb : 0 < √(b : ℝ) := Real.sqrt_pos.2 hb'
  have hsa : √(a : ℝ) = γ * √(b : ℝ) := by
    rw [hγdef, Real.sqrt_div' _ hb'.le, div_mul_cancel₀ _ hsb.ne']
  have hγpos : 0 < γ := lt_of_lt_of_le one_pos hγ0
  have hD0 : 0 ≤ D := div_nonneg (Finset.sum_nonneg fun i _ => abs_nonneg _) ha'.le
  have hDle : D ≤ d₀ + 1 := by
    have := (abs_lt.1 hD1).2
    linarith
  set X := γ * D with hX
  set X' := γ * d₀ with hX'
  have hX0 : 0 ≤ X := mul_nonneg hγpos.le hD0
  have hX'0 : 0 ≤ X' := mul_nonneg hγpos.le hd₀0.le
  -- the mean of y moves by c / √b
  have hshift : c / √(b : ℝ) ≤ |X - X'| := by
    have h1 : γ * (c / √(a : ℝ)) ≤ γ * |D - d₀| := mul_le_mul_of_nonneg_left hD hγpos.le
    have h2 : γ * (c / √(a : ℝ)) = c / √(b : ℝ) := by
      rw [hsa]
      field_simp
    have h3 : |X - X'| = γ * |D - d₀| := by
      rw [hX, hX', ← mul_sub, abs_mul, abs_of_pos hγpos]
    linarith
  have hQ : c / √(b : ℝ) * (γ * d₀) ^ (n + 1) ≤ |Qstar (n + 2) X - Qstar (n + 2) X'| := by
    calc c / √(b : ℝ) * X' ^ (n + 1) ≤ |X - X'| * X' ^ (n + 1) :=
          mul_le_mul_of_nonneg_right hshift (pow_nonneg hX'0 _)
      _ ≤ |X ^ (n + 2) - X' ^ (n + 2)| := by
          have := abs_pow_sub_pow_ge (d := n + 2) (by omega) hX0 hX'0
          simpa using this
      _ ≤ _ := Qstar_abs_ge hX0 hX'0
  have herr := qemp_error hb (d := n + 2) (by omega) z (τ := t / √(b : ℝ)) (by positivity) hclose hX0
  simp only [Nat.add_sub_cancel] at herr
  have h1X : 1 + X ≤ γ * (d₀ + 2) := by
    have : X ≤ γ * (d₀ + 1) := mul_le_mul_of_nonneg_left hDle hγpos.le
    nlinarith
  have hpow : (1 + X) ^ n ≤ (γ * (d₀ + 2)) ^ n := pow_le_pow_left₀ (by linarith) h1X n
  have hK'0 : 0 ≤ K' := Finset.sum_nonneg fun m _ => mul_nonneg (Nat.cast_nonneg _) (Kc_nonneg _)
  have herr2 : |qemp (n + 2) b X z - Qstar (n + 2) X| ≤ t / √(b : ℝ) * ((γ * (d₀ + 2)) ^ n * K') :=
    herr.trans (mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right hpow hK'0) (by positivity))
  have hsub : |Qstar (n + 2) X - Qstar (n + 2) X'| - |qemp (n + 2) b X z - Qstar (n + 2) X| ≤
      |qemp (n + 2) b X z - Qstar (n + 2) X'| := by
    have e : Qstar (n + 2) X - Qstar (n + 2) X' =
        (qemp (n + 2) b X z - Qstar (n + 2) X') - (qemp (n + 2) b X z - Qstar (n + 2) X) := by ring
    have := abs_sub (qemp (n + 2) b X z - Qstar (n + 2) X') (qemp (n + 2) b X z - Qstar (n + 2) X)
    rw [← e] at this
    linarith
  set A := t * K' * (d₀ + 2) ^ n with hA
  have hA2 : 2 * A ≤ c * d₀ ^ (n + 1) * γ := by
    have hpos : 0 < c * d₀ ^ (n + 1) := by positivity
    have := (div_le_iff₀ hpos).1 hγ
    rw [hA]
    nlinarith
  have hmain : c * d₀ ^ (n + 1) / 2 * γ ^ (n + 1) / √(b : ℝ) ≤
      c / √(b : ℝ) * (γ * d₀) ^ (n + 1) - t / √(b : ℝ) * ((γ * (d₀ + 2)) ^ n * K') := by
    have hnn : 0 ≤ γ ^ n * (c * d₀ ^ (n + 1) * γ - 2 * A) :=
      mul_nonneg (pow_nonneg hγpos.le n) (by linarith)
    have : c / √(b : ℝ) * (γ * d₀) ^ (n + 1) - t / √(b : ℝ) * ((γ * (d₀ + 2)) ^ n * K') -
        c * d₀ ^ (n + 1) / 2 * γ ^ (n + 1) / √(b : ℝ) =
        (γ ^ n * (c * d₀ ^ (n + 1) * γ - 2 * A) / 2) / √(b : ℝ) := by
      rw [hA]
      simp only [mul_pow]
      field_simp
      ring
    have h0 : 0 ≤ (γ ^ n * (c * d₀ ^ (n + 1) * γ - 2 * A) / 2) / √(b : ℝ) := by positivity
    linarith
  linarith [hsub, hQ, herr2, hmain]

end TensorEngine.WidthRegion
