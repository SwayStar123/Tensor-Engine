import TensorEngine.Proofs.SinkhornSensitivity.Defs
import TensorEngine.Proofs.StreamMix

namespace TensorEngine.SinkhornSensitivity

open scoped BigOperators

private lemma col_margin_identity {n : ℕ} (A : Fin n → Fin n → ℝ) (ε : ℝ)
    (p q : Fin n → ℝ) (hp : ∀ i, 0 < p i) (hq : ∀ j, 0 < q j)
    (hcol : ∀ j, ∑ i, A i j / (p i * q j) = 1 - ε) (j : Fin n) :
    ∑ i, A i j / p i = (1 - ε) * q j := by
  calc
    ∑ i, A i j / p i = ∑ i, (A i j / (p i * q j)) * q j := by
      apply Finset.sum_congr rfl
      intro i _
      field_simp [(hp i).ne', (hq j).ne']
    _ = (∑ i, A i j / (p i * q j)) * q j := by rw [Finset.sum_mul]
    _ = _ := by rw [hcol]

private lemma row_margin_identity {n : ℕ} (A : Fin n → Fin n → ℝ) (ε : ℝ)
    (p q : Fin n → ℝ) (hp : ∀ i, 0 < p i) (hq : ∀ j, 0 < q j)
    (hrow : ∀ i, ∑ j, A i j / (p i * q j) = 1 - ε) (i : Fin n) :
    ∑ j, A i j / q j = (1 - ε) * p i := by
  calc
    ∑ j, A i j / q j = ∑ j, (A i j / (p i * q j)) * p i := by
      apply Finset.sum_congr rfl
      intro j _
      field_simp [(hp i).ne', (hq j).ne']
    _ = (∑ j, A i j / (p i * q j)) * p i := by rw [Finset.sum_mul]
    _ = _ := by rw [hrow]

/-- The balanced column potentials have dimension-free pairwise ratio. -/
theorem fixed_q_ratio {n : ℕ} (hn : 1 ≤ n) (ε H : ℝ) (Z : Fin n → Fin n → ℝ)
    (hε : 0 ≤ ε) (hε1 : ε < 1) (hZ : ∀ i j, |Z i j| ≤ H)
    (p q : Fin n → ℝ) (hp : ∀ i, 0 < p i) (hq : ∀ j, 0 < q j)
    (hrow : ∀ i, ∑ j, Ops.sinkhornSoftmax ε Z i j / (p i * q j) = 1 - ε)
    (hcol : ∀ j, ∑ i, Ops.sinkhornSoftmax ε Z i j / (p i * q j) = 1 - ε) :
    ∀ j l, q j ≤ Real.exp (2 * H) * q l := by
  intro j l
  let A := Ops.sinkhornSoftmax ε Z
  have hratio := TensorEngine.sinkhornSoftmax_row_ratio ε H Z hε hZ
  have hs : ∑ i, A i j / p i ≤ Real.exp (2 * H) * ∑ i, A i l / p i := by
    rw [Finset.mul_sum]
    exact Finset.sum_le_sum fun i _ => by
      dsimp [A]
      calc
        Ops.sinkhornSoftmax ε Z i j / p i ≤
            (Real.exp (2 * H) * Ops.sinkhornSoftmax ε Z i l) / p i :=
          div_le_div_of_nonneg_right (hratio i l j) (hp i).le
        _ = Real.exp (2 * H) * (Ops.sinkhornSoftmax ε Z i l / p i) := by ring
  rw [col_margin_identity A ε p q hp hq hcol,
    col_margin_identity A ε p q hp hq hcol] at hs
  nlinarith [Real.exp_pos (2 * H)]

/-- The balanced row potentials have the same dimension-free pairwise ratio. -/
theorem fixed_p_ratio {n : ℕ} (hn : 1 ≤ n) (ε H : ℝ) (Z : Fin n → Fin n → ℝ)
    (hε : 0 ≤ ε) (hε1 : ε < 1) (hZ : ∀ i j, |Z i j| ≤ H)
    (p q : Fin n → ℝ) (hp : ∀ i, 0 < p i) (hq : ∀ j, 0 < q j)
    (hrow : ∀ i, ∑ j, Ops.sinkhornSoftmax ε Z i j / (p i * q j) = 1 - ε)
    (hcol : ∀ j, ∑ i, Ops.sinkhornSoftmax ε Z i j / (p i * q j) = 1 - ε) :
    ∀ i k, p i ≤ Real.exp (2 * H) * p k := by
  intro i k
  let A := Ops.sinkhornSoftmax ε Z
  let R := Real.exp (2 * H)
  have hqrat := fixed_q_ratio hn ε H Z hε hε1 hZ p q hp hq hrow hcol
  have hterm (j l : Fin n) : A i j / q j * A k l ≤ R * (A k l / q l * A i j) := by
    have hAij : 0 ≤ A i j := by
      simp only [A, Ops.sinkhornSoftmax, Ops.softmaxRow, TensorEngine.Ops.sumFin_eq_sum]
      exact add_nonneg (div_nonneg (Real.exp_pos _).le
        (Finset.sum_nonneg fun _ _ => (Real.exp_pos _).le)) hε
    have hAkl : 0 ≤ A k l := by
      simp only [A, Ops.sinkhornSoftmax, Ops.softmaxRow, TensorEngine.Ops.sumFin_eq_sum]
      exact add_nonneg (div_nonneg (Real.exp_pos _).le
        (Finset.sum_nonneg fun _ _ => (Real.exp_pos _).le)) hε
    have := hqrat l j
    have hdiv : 1 / q j ≤ R * (1 / q l) := by
      rw [show R * (1 / q l) = R / q l by ring,
        div_le_div_iff₀ (hq j) (hq l)]
      simpa [R] using this
    dsimp [R] at hdiv ⊢
    calc
      A i j / q j * A k l = (1 / q j) * (A i j * A k l) := by ring
      _ ≤ (Real.exp (2 * H) * (1 / q l)) * (A i j * A k l) :=
        mul_le_mul_of_nonneg_right hdiv (mul_nonneg hAij hAkl)
      _ = Real.exp (2 * H) * (A k l / q l * A i j) := by ring
  have hdouble := Finset.sum_le_sum (s := Finset.univ) fun j _ =>
    Finset.sum_le_sum (s := Finset.univ) fun l _ => hterm j l
  have hs : (∑ j, A i j / q j) * (∑ l, A k l) ≤
      R * ((∑ l, A k l / q l) * (∑ j, A i j)) := by
    calc
      _ = ∑ j, ∑ l, A i j / q j * A k l := by
        rw [Finset.sum_mul]
        apply Finset.sum_congr rfl
        intro j _
        rw [Finset.mul_sum]
      _ ≤ ∑ j, ∑ l, R * (A k l / q l * A i j) := hdouble
      _ = _ := by
        simp_rw [Finset.mul_sum]
        apply Finset.sum_congr rfl
        intro j _
        rw [Finset.sum_mul, Finset.mul_sum]
  have hi := TensorEngine.sinkhornSoftmax_row_sum ε Z i
  have hk := TensorEngine.sinkhornSoftmax_row_sum ε Z k
  change ∑ j, A i j = 1 + n * ε at hi
  change ∑ j, A k j = 1 + n * ε at hk
  rw [row_margin_identity A ε p q hp hq hrow,
    row_margin_identity A ε p q hp hq hrow, hi, hk] at hs
  have ht : 0 < (1 : ℝ) + n * ε := by positivity
  dsimp [R] at hs ⊢
  have hc : 0 < (1 - ε) * (1 + (n : ℝ) * ε) := mul_pos (sub_pos.mpr hε1) ht
  apply (mul_le_mul_iff_of_pos_right hc).mp
  nlinarith

/-- A positive balanced scaling can be regauged so all row factors lie in `[1,R]`. -/
theorem fixed_regauge {n : ℕ} (hn : 1 ≤ n) (ε H : ℝ) (Z : Fin n → Fin n → ℝ)
    (hε : 0 ≤ ε) (hε1 : ε < 1) (hZ : ∀ i j, |Z i j| ≤ H)
    (p q : Fin n → ℝ) (hp : ∀ i, 0 < p i) (hq : ∀ j, 0 < q j)
    (hrow : ∀ i, ∑ j, Ops.sinkhornSoftmax ε Z i j / (p i * q j) = 1 - ε)
    (hcol : ∀ j, ∑ i, Ops.sinkhornSoftmax ε Z i j / (p i * q j) = 1 - ε) :
    ∃ p' q' : Fin n → ℝ, (∀ i, 0 < p' i) ∧ (∀ j, 0 < q' j) ∧
      (∀ i, ∑ j, Ops.sinkhornSoftmax ε Z i j / (p' i * q' j) = 1 - ε) ∧
      (∀ j, ∑ i, Ops.sinkhornSoftmax ε Z i j / (p' i * q' j) = 1 - ε) ∧
      (∀ i, 1 ≤ p' i ∧ p' i ≤ Real.exp (2 * H)) := by
  have hne : (Finset.univ : Finset (Fin n)).Nonempty := by
    exact ⟨⟨0, hn⟩, Finset.mem_univ _⟩
  obtain ⟨m, -, hm⟩ := Finset.exists_min_image Finset.univ p hne
  let c := 1 / p m
  let p' := fun i => c * p i
  let q' := fun j => q j / c
  have hc : 0 < c := one_div_pos.mpr (hp m)
  have hprod (i j) : p' i * q' j = p i * q j := by
    dsimp [p', q', c]
    field_simp [(hp m).ne']
  refine ⟨p', q', fun i => mul_pos hc (hp i), fun j => div_pos (hq j) hc, ?_, ?_, ?_⟩
  · intro i
    simpa only [hprod] using hrow i
  · intro j
    simpa only [hprod] using hcol j
  · intro i
    have hmi : p m ≤ p i := hm i (Finset.mem_univ i)
    have hratio := fixed_p_ratio hn ε H Z hε hε1 hZ p q hp hq hrow hcol i m
    dsimp [p', c]
    constructor
    · rw [one_div_mul_eq_div]
      exact (one_le_div (hp m)).mpr hmi
    · rw [one_div_mul_eq_div]
      exact (div_le_iff₀ (hp m)).mpr (by simpa [mul_comm] using hratio)

/-- In the row-factor gauge `[1,R]`, each column factor is controlled by its raw mass. -/
theorem fixed_q_bounds {n : ℕ} (hn : 1 ≤ n) (ε H : ℝ) (Z : Fin n → Fin n → ℝ)
    (hε : 0 ≤ ε) (hε1 : ε < 1) (hZ : ∀ i j, |Z i j| ≤ H)
    (p q : Fin n → ℝ) (hp : ∀ i, 0 < p i) (hq : ∀ j, 0 < q j)
    (hrow : ∀ i, ∑ j, Ops.sinkhornSoftmax ε Z i j / (p i * q j) = 1 - ε)
    (hcol : ∀ j, ∑ i, Ops.sinkhornSoftmax ε Z i j / (p i * q j) = 1 - ε)
    (hgauge : ∀ i, 1 ≤ p i ∧ p i ≤ Real.exp (2 * H)) :
    ∀ j, (∑ i, Ops.sinkhornSoftmax ε Z i j) / (Real.exp (2 * H) * (1 - ε)) ≤ q j ∧
      q j ≤ (∑ i, Ops.sinkhornSoftmax ε Z i j) / (1 - ε) := by
  intro j
  let A := Ops.sinkhornSoftmax ε Z
  have hA (i : Fin n) : 0 ≤ A i j := by
    simp only [A, Ops.sinkhornSoftmax, Ops.softmaxRow, TensorEngine.Ops.sumFin_eq_sum]
    exact add_nonneg (div_nonneg (Real.exp_pos _).le
      (Finset.sum_nonneg fun _ _ => (Real.exp_pos _).le)) hε
  have hid := col_margin_identity A ε p q hp hq hcol j
  have hlo : (∑ i, A i j) / Real.exp (2 * H) ≤ ∑ i, A i j / p i := by
    rw [Finset.sum_div]
    exact Finset.sum_le_sum fun i _ => (div_le_div_iff₀ (Real.exp_pos _) (hp i)).mpr <|
      mul_le_mul_of_nonneg_left (hgauge i).2 (hA i)
  have hhi : ∑ i, A i j / p i ≤ ∑ i, A i j :=
    Finset.sum_le_sum fun i _ => (div_le_iff₀ (hp i)).2 <|
      by simpa [mul_comm] using mul_le_mul_of_nonneg_left (hgauge i).1 (hA i)
  change (∑ i, A i j) / (_ * _) ≤ q j ∧ q j ≤ (∑ i, A i j) / _
  rw [div_le_iff₀ (mul_pos (Real.exp_pos _) (sub_pos.mpr hε1)),
    le_div_iff₀ (sub_pos.mpr hε1)]
  rw [hid] at hlo hhi
  constructor
  · have := (div_le_iff₀ (Real.exp_pos (2 * H))).mp hlo
    nlinarith
  · nlinarith

/-- Every column of softmax-plus-floor has mass at least its row mass divided by `R`. -/
theorem softmax_col_floor {n : ℕ} (hn : 1 ≤ n) (ε H : ℝ) (Z : Fin n → Fin n → ℝ)
    (hε : 0 ≤ ε) (hε1 : ε < 1) (hZ : ∀ i j, |Z i j| ≤ H) :
    ∀ j, (1 + n * ε) / Real.exp (2 * H) ≤ ∑ i, Ops.sinkhornSoftmax ε Z i j := by
  intro j
  have hratio := TensorEngine.sinkhornSoftmax_row_ratio ε H Z hε hZ
  have hentry (i : Fin n) : 1 + (n : ℝ) * ε ≤
      (n : ℝ) * Real.exp (2 * H) * Ops.sinkhornSoftmax ε Z i j := by
    have hs := Finset.sum_le_sum (s := Finset.univ) fun l _ => hratio i j l
    rw [TensorEngine.sinkhornSoftmax_row_sum] at hs
    simpa only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
      ← Finset.mul_sum, mul_assoc] using hs
  have hs := Finset.sum_le_sum (s := Finset.univ) fun i _ => hentry i
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
    ← Finset.mul_sum] at hs
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  rw [div_le_iff₀ (Real.exp_pos _)]
  nlinarith

#print axioms fixed_q_ratio
#print axioms fixed_p_ratio
#print axioms fixed_regauge
#print axioms fixed_q_bounds
#print axioms softmax_col_floor

end TensorEngine.SinkhornSensitivity

