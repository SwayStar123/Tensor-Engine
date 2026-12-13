import TensorEngine.Proofs.WidthRegion.Moments

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.WidthRegion

/-- Empirical raw moment (1/b) Σ z_j^m. -/
def emom (b : ℕ) (z : Fin b → ℝ) (m : ℕ) : ℝ := (∑ j, z j ^ m) / b

/-- Moment of the centred sample, (1/b) Σ (z_j - mean z)^l. -/
def cmom (b : ℕ) (z : Fin b → ℝ) (l : ℕ) : ℝ := (∑ j, (z j - (∑ k, z k) / b) ^ l) / b

/-- E_b (x + z_j - mean z)^d. -/
def qemp (d b : ℕ) (x : ℝ) (z : Fin b → ℝ) : ℝ := (∑ j, (x + (z j - (∑ k, z k) / b)) ^ d) / b

lemma cmom_eq (hb : 0 < b) (z : Fin b → ℝ) (l : ℕ) :
    cmom b z l = ∑ m ∈ range (l + 1), (-emom b z 1) ^ (l - m) * emom b z m * l.choose m := by
  have h1 : (∑ k, z k) / b = emom b z 1 := by simp [emom]
  unfold cmom
  simp_rw [h1, sub_eq_add_neg, add_pow]
  rw [Finset.sum_comm, Finset.sum_div]
  refine Finset.sum_congr rfl fun m _ => ?_
  unfold emom
  rw [← Finset.sum_mul, ← Finset.sum_mul]
  ring

lemma cmom_zero (hb : 0 < b) (z : Fin b → ℝ) : cmom b z 0 = 1 := by
  unfold cmom
  simp [hb.ne']

lemma cmom_one (hb : 0 < b) (z : Fin b → ℝ) : cmom b z 1 = 0 := by
  unfold cmom
  simp only [pow_one, Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
    nsmul_eq_mul]
  field_simp
  ring

/-- Bound on the centred-moment error from closeness of the raw moments. -/
def Kc (l : ℕ) : ℝ := 1 + ∑ m ∈ range l, l.choose m * (|gmom m| + 1)

lemma Kc_nonneg (l : ℕ) : 0 ≤ Kc l := by
  unfold Kc
  have : 0 ≤ ∑ m ∈ range l, (l.choose m : ℝ) * (|gmom m| + 1) :=
    Finset.sum_nonneg fun m _ => mul_nonneg (Nat.cast_nonneg _) (by positivity)
  linarith

lemma cmom_close (hb : 0 < b) (z : Fin b → ℝ) {τ : ℝ} (hτ0 : 0 ≤ τ) (hτ : τ ≤ 1) {l : ℕ}
    (hz : ∀ m ≤ l, |emom b z m - gmom m| ≤ τ) : |cmom b z l - gmom l| ≤ τ * Kc l := by
  rcases Nat.eq_zero_or_pos l with rfl | hl
  · simpa [cmom_zero hb, gmom_zero] using mul_nonneg hτ0 (Kc_nonneg 0)
  have he1 : |emom b z 1| ≤ τ := by
    simpa [gmom_one] using hz 1 hl
  have he1' : |emom b z 1| ≤ 1 := he1.trans hτ
  have hsum : cmom b z l - gmom l = (emom b z l - gmom l) +
      ∑ m ∈ range l, (-emom b z 1) ^ (l - m) * emom b z m * l.choose m := by
    rw [cmom_eq hb, Finset.sum_range_succ]
    simp
    ring
  rw [hsum]
  refine (abs_add_le _ _).trans ?_
  have hterm (m : ℕ) (hm : m ∈ range l) :
      |(-emom b z 1) ^ (l - m) * emom b z m * l.choose m| ≤ τ * (l.choose m * (|gmom m| + 1)) := by
    have hml : m < l := mem_range.1 hm
    have hp : |emom b z 1| ^ (l - m) ≤ τ :=
      (pow_le_of_le_one (abs_nonneg _) he1' (by omega)).trans he1
    have hm' : |emom b z m| ≤ |gmom m| + 1 := by
      have := hz m hml.le
      calc |emom b z m| = |(emom b z m - gmom m) + gmom m| := by ring_nf
        _ ≤ |emom b z m - gmom m| + |gmom m| := abs_add_le _ _
        _ ≤ |gmom m| + 1 := by linarith
    rw [abs_mul, abs_mul, abs_pow, abs_neg, Nat.abs_cast]
    calc |emom b z 1| ^ (l - m) * |emom b z m| * (l.choose m : ℝ)
        ≤ τ * (|gmom m| + 1) * (l.choose m : ℝ) := by
          gcongr
      _ = τ * (l.choose m * (|gmom m| + 1)) := by ring
  calc |emom b z l - gmom l| + |∑ m ∈ range l, (-emom b z 1) ^ (l - m) * emom b z m * l.choose m|
      ≤ τ + ∑ m ∈ range l, τ * (l.choose m * (|gmom m| + 1)) :=
        add_le_add (hz l le_rfl) ((Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum hterm))
    _ = τ * Kc l := by
        unfold Kc
        rw [← Finset.mul_sum]
        ring

/-- The expansion of E_b (x + z_j - mean z)^d in the centred moments. -/
lemma qemp_eq (hb : 0 < b) (d : ℕ) (x : ℝ) (z : Fin b → ℝ) :
    qemp d b x z = ∑ m ∈ range (d + 1), x ^ m * cmom b z (d - m) * d.choose m := by
  unfold qemp cmom
  simp_rw [add_pow]
  rw [Finset.sum_comm, Finset.sum_div]
  refine Finset.sum_congr rfl fun m _ => ?_
  rw [← Finset.sum_mul, ← Finset.mul_sum]
  ring

lemma qemp_error (hb : 0 < b) {d : ℕ} (hd : 2 ≤ d) (z : Fin b → ℝ) {τ : ℝ} (hτ : 0 ≤ τ)
    (hclose : ∀ l ≤ d, |cmom b z l - gmom l| ≤ τ * Kc l) {x : ℝ} (hx : 0 ≤ x) :
    |qemp d b x z - Qstar d x| ≤
      τ * ((1 + x) ^ (d - 2) * ∑ m ∈ range (d + 1), d.choose m * Kc (d - m)) := by
  rw [qemp_eq hb, Qstar_eq, ← Finset.sum_sub_distrib]
  have hterm (m : ℕ) (hm : m ∈ range (d + 1)) :
      |x ^ m * cmom b z (d - m) * d.choose m - x ^ m * gmom (d - m) * d.choose m| ≤
        τ * ((1 + x) ^ (d - 2) * (d.choose m * Kc (d - m))) := by
    have hmd : m ≤ d := Nat.lt_succ_iff.1 (mem_range.1 hm)
    have hrhs : 0 ≤ τ * ((1 + x) ^ (d - 2) * (d.choose m * Kc (d - m))) :=
      mul_nonneg hτ (mul_nonneg (by positivity) (mul_nonneg (Nat.cast_nonneg _) (Kc_nonneg _)))
    by_cases hm2 : d - 1 ≤ m
    · have h0 : cmom b z (d - m) = gmom (d - m) := by
        rcases (by omega : m = d ∨ m = d - 1) with h | h
        · rw [h, Nat.sub_self, cmom_zero hb, gmom_zero]
        · rw [h, show d - (d - 1) = 1 by omega, cmom_one hb, gmom_one]
      rw [h0, sub_self, abs_zero]
      exact hrhs
    · have hm3 : m ≤ d - 2 := by omega
      have hx1 : x ^ m ≤ (1 + x) ^ (d - 2) :=
        (pow_le_pow_left₀ hx (by linarith) m).trans (pow_le_pow_right₀ (by linarith) hm3)
      rw [← sub_mul, ← mul_sub, abs_mul, abs_mul, abs_of_nonneg (pow_nonneg hx m),
        Nat.abs_cast]
      have := hclose (d - m) (Nat.sub_le d m)
      calc x ^ m * |cmom b z (d - m) - gmom (d - m)| * (d.choose m : ℝ)
          ≤ (1 + x) ^ (d - 2) * (τ * Kc (d - m)) * (d.choose m : ℝ) := by gcongr
        _ = τ * ((1 + x) ^ (d - 2) * (d.choose m * Kc (d - m))) := by ring
  calc |∑ m ∈ range (d + 1), (x ^ m * cmom b z (d - m) * d.choose m - x ^ m * gmom (d - m) * d.choose m)|
      ≤ ∑ m ∈ range (d + 1), τ * ((1 + x) ^ (d - 2) * (d.choose m * Kc (d - m))) :=
        (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum hterm)
    _ = _ := by
        rw [← Finset.mul_sum, ← Finset.mul_sum]

end TensorEngine.WidthRegion
