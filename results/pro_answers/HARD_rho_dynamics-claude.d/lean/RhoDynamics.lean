import Mathlib

/-!
Depth write coherence `rho`: exact Gram algebra of a finite family `U : Fin L → E` in a real inner
product space, the noise/drift split, the engine-law depth transfer, and the positivity lemma.
Model-free: nothing here mentions a network. Division-free forms are stated first; the divided
forms carry exactly the hypotheses they need (Lean's `x / 0 = 0` is checked at `L ≤ 1`, `D = 0`).
-/

namespace TensorEngine.RhoDynamics

open Finset Filter Topology
open scoped RealInnerProductSpace

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] {L : ℕ}

/-- Sum of squared norms (incoherent energy). -/
def D (U : Fin L → E) : ℝ := ∑ l, ‖U l‖ ^ 2

/-- Squared norm of the sum (coherent energy). -/
def Q (U : Fin L → E) : ℝ := ‖∑ l, U l‖ ^ 2

/-- Pooled diagonal cross term. -/
def diag (U V : Fin L → E) : ℝ := ∑ i, ⟪U i, V i⟫

/-- Pooled off-diagonal cross term over ordered pairs `i ≠ j`. -/
def off (U V : Fin L → E) : ℝ := ∑ i, ∑ j ∈ univ.erase i, ⟪U i, V j⟫

/-- Write coherence; junk at `L = 1` (value `0`) and at `D U = 0` (value `-1/(L-1)`). -/
noncomputable def rho (U : Fin L → E) : ℝ := (Q U / D U - 1) / ((L : ℝ) - 1)

/-! ### T1 Gram identity -/

theorem inner_sum_sum (U V : Fin L → E) : ⟪∑ i, U i, ∑ j, V j⟫ = diag U V + off U V := by
  rw [sum_inner]
  unfold diag off
  rw [← sum_add_distrib]
  refine sum_congr rfl fun i _ => ?_
  rw [inner_sum]
  exact (Finset.add_sum_erase _ (fun j => ⟪U i, V j⟫) (mem_univ i)).symm

theorem diag_comm (U V : Fin L → E) : diag U V = diag V U :=
  sum_congr rfl fun _ _ => real_inner_comm _ _

theorem off_comm (U V : Fin L → E) : off U V = off V U := by
  have h1 := inner_sum_sum U V
  have h2 := inner_sum_sum V U
  rw [real_inner_comm, diag_comm] at h2
  linarith

theorem diag_self (U : Fin L → E) : diag U U = D U :=
  sum_congr rfl fun _ _ => real_inner_self_eq_norm_sq _

/-- T1, division-free: holds for every `L` (both sides vanish at `L ≤ 1`). -/
theorem Q_sub_D (U : Fin L → E) : Q U - D U = off U U := by
  have h := inner_sum_sum U U
  rw [real_inner_self_eq_norm_sq, diag_self] at h
  unfold Q
  linarith

omit [InnerProductSpace ℝ E] in
theorem D_nonneg (U : Fin L → E) : 0 ≤ D U := sum_nonneg fun _ _ => sq_nonneg _

omit [InnerProductSpace ℝ E] in
theorem Q_nonneg (U : Fin L → E) : 0 ≤ Q U := sq_nonneg _

omit [InnerProductSpace ℝ E] in
theorem Q_eq_zero_of_D_eq_zero (U : Fin L → E) (h : D U = 0) : Q U = 0 := by
  have h0 : ∀ i ∈ (univ : Finset (Fin L)), ‖U i‖ ^ 2 = 0 :=
    (sum_eq_zero_iff_of_nonneg fun _ _ => sq_nonneg _).1 h
  have hU : ∀ i ∈ (univ : Finset (Fin L)), U i = 0 := fun i hi => by
    simpa using h0 i hi
  simp [Q, sum_eq_zero hU]

omit [InnerProductSpace ℝ E] in
/-- `D · (Q/D − 1) = Q − D` with no positivity hypothesis (`D = 0` forces `Q = 0`). -/
theorem D_mul_ratio_sub_one (U : Fin L → E) : D U * (Q U / D U - 1) = Q U - D U := by
  by_cases h : D U = 0
  · rw [h, Q_eq_zero_of_D_eq_zero U h]
    simp
  · field_simp

theorem off_self_eq_zero_of_le_one (U : Fin L → E) (hL : L ≤ 1) : off U U = 0 := by
  have : Subsingleton (Fin L) := Fin.subsingleton_iff_le_one.2 hL
  refine sum_eq_zero fun i _ => sum_eq_zero fun j hj => ?_
  exact absurd (Subsingleton.elim j i) (ne_of_mem_erase hj)

/-- T1 in `rho` form, unconditional: at `L ≤ 1` and at `D U = 0` both sides are `0`. -/
theorem rho_mul (U : Fin L → E) : rho U * ((L : ℝ) - 1) * D U = off U U := by
  rw [← Q_sub_D, ← D_mul_ratio_sub_one]
  by_cases hL : (L : ℝ) - 1 = 0
  · have h1 : L = 1 := by exact_mod_cast sub_eq_zero.1 hL
    have h0 := off_self_eq_zero_of_le_one U h1.le
    rw [← Q_sub_D, ← D_mul_ratio_sub_one] at h0
    rw [hL, h0]
    simp
  · unfold rho
    field_simp

/-! ### T2 bounds -/

omit [InnerProductSpace ℝ E] in
theorem Q_le (U : Fin L → E) : Q U ≤ L * D U := by
  have h1 : ‖∑ l, U l‖ ≤ ∑ l, ‖U l‖ := norm_sum_le _ _
  have h2 : (∑ l, ‖U l‖) ^ 2 ≤ L * ∑ l, ‖U l‖ ^ 2 := by
    simpa using sq_sum_le_card_mul_sum_sq (s := (univ : Finset (Fin L))) (f := fun l => ‖U l‖)
  exact (pow_le_pow_left₀ (norm_nonneg _) h1 2).trans h2

omit [InnerProductSpace ℝ E] in
/-- T2. Both hypotheses are needed: `rho` is junk at `L = 1` and at `D U = 0`. -/
theorem rho_bounds (U : Fin L → E) (hL : 1 < L) (hD : 0 < D U) :
    -(1 / ((L : ℝ) - 1)) ≤ rho U ∧ rho U ≤ 1 := by
  have hL' : (0 : ℝ) < (L : ℝ) - 1 := by
    have : (1 : ℝ) < L := by exact_mod_cast hL
    linarith
  have h0 : 0 ≤ Q U / D U := div_nonneg (Q_nonneg U) hD.le
  have h1 : Q U / D U ≤ L := (div_le_iff₀ hD).2 (Q_le U)
  unfold rho
  constructor
  · rw [← neg_div, div_le_div_iff_of_pos_right hL']
    linarith
  · rw [div_le_one hL']
    linarith

/-! ### T3 noise/drift split -/

theorem off_add_left (U V W : Fin L → E) : off (U + V) W = off U W + off V W := by
  simp [off, inner_add_left, sum_add_distrib]

theorem off_add_right (U V W : Fin L → E) : off U (V + W) = off U V + off U W := by
  simp [off, inner_add_right, sum_add_distrib]

theorem diag_add_left (U V W : Fin L → E) : diag (U + V) W = diag U W + diag V W := by
  simp [diag, inner_add_left, sum_add_distrib]

theorem diag_add_right (U V W : Fin L → E) : diag U (V + W) = diag U V + diag U W := by
  simp [diag, inner_add_right, sum_add_distrib]

theorem off_add_self (N A : Fin L → E) :
    off (N + A) (N + A) = off N N + 2 * off N A + off A A := by
  rw [off_add_left, off_add_right, off_add_right, off_comm A N]
  ring

theorem D_add (N A : Fin L → E) : D (N + A) = D N + 2 * diag N A + D A := by
  rw [← diag_self, diag_add_left, diag_add_right, diag_add_right, diag_comm A N, diag_self,
    diag_self]
  ring

/-- T3, pooled form: only the two pooled off-diagonal sums must vanish; the diagonal cross
`diag N A` is free (it moves `D` and `Q` equally). -/
theorem split_pooled (N A : Fin L → E) (hNN : off N N = 0) (hNA : off N A = 0) :
    Q (N + A) - D (N + A) = Q A - D A := by
  rw [Q_sub_D, Q_sub_D, off_add_self, hNN, hNA]
  ring

theorem off_eq_zero_of_pairwise (U V : Fin L → E) (h : ∀ i j, i ≠ j → ⟪U i, V j⟫ = 0) :
    off U V = 0 :=
  sum_eq_zero fun i _ => sum_eq_zero fun j hj => h i j (ne_of_mem_erase hj).symm

/-- T3, pairwise form: noise parts mutually orthogonal and orthogonal to the other blocks' drift. -/
theorem split (N A : Fin L → E) (hNN : ∀ i j, i ≠ j → ⟪N i, N j⟫ = 0)
    (hNA : ∀ i j, i ≠ j → ⟪N i, A j⟫ = 0) :
    Q (N + A) - D (N + A) = Q A - D A :=
  split_pooled N A (off_eq_zero_of_pairwise N N hNN) (off_eq_zero_of_pairwise N A hNA)

/-- T3 corollary, product form, unconditional in `L` and in the energies. -/
theorem rho_mul_split (N A : Fin L → E) (hNN : off N N = 0) (hNA : off N A = 0) :
    rho (N + A) * ((L : ℝ) - 1) * D (N + A) = rho A * ((L : ℝ) - 1) * D A := by
  rw [rho_mul, rho_mul, ← Q_sub_D, ← Q_sub_D, split_pooled N A hNN hNA]

/-- T3 corollary: `rho = r · f`, `f = D_drift / D`. At `L = 1` both sides are `0`; at `D A = 0`
the junk `rho A` is multiplied by `0`. The diagonal cross sits inside `D (N + A)`. -/
theorem rho_eq_drift_mul_share (N A : Fin L → E) (hNN : off N N = 0) (hNA : off N A = 0)
    (hD : 0 < D (N + A)) : rho (N + A) = rho A * (D A / D (N + A)) := by
  have h := rho_mul_split N A hNN hNA
  by_cases hL : (L : ℝ) - 1 = 0
  · simp [rho, hL]
  · field_simp
    have := mul_left_cancel₀ hL (by linear_combination h :
      ((L : ℝ) - 1) * (rho (N + A) * D (N + A)) = ((L : ℝ) - 1) * (rho A * D A))
    linarith

/-- With the diagonal cross also zero the denominator is `D N + D A` (`a0² + τ²`). -/
theorem rho_eq_drift_mul_share' (N A : Fin L → E) (hNN : off N N = 0) (hNA : off N A = 0)
    (hd : diag N A = 0) (hD : 0 < D N + D A) : rho (N + A) = rho A * (D A / (D N + D A)) := by
  have hDadd : D (N + A) = D N + D A := by rw [D_add, hd]; ring
  rw [← hDadd] at hD ⊢
  exact rho_eq_drift_mul_share N A hNN hNA hD

/-! ### T4 weighted-mean lift -/

/-- T4, division-free: two channels whose pooled cross terms (off-diagonal and diagonal) vanish. -/
theorem lift (X A : Fin L → E) (ho : off X A = 0) (hd : diag X A = 0) :
    D (X + A) = D X + D A ∧ Q (X + A) - D (X + A) = (Q X - D X) + (Q A - D A) := by
  refine ⟨by rw [D_add, hd]; ring, ?_⟩
  rw [Q_sub_D, Q_sub_D, Q_sub_D, off_add_self, ho]
  ring

/-- T4: `J − 1 = (1 − f)(J_x − 1) + f (K − 1)` with `J = Q/D`, `f = D A / D (X + A)`.
Only `0 < D (X + A)` is needed: an empty channel has weight `0`. -/
theorem lift_ratio (X A : Fin L → E) (ho : off X A = 0) (hd : diag X A = 0)
    (hD : 0 < D (X + A)) :
    Q (X + A) / D (X + A) - 1 =
      (1 - D A / D (X + A)) * (Q X / D X - 1) + D A / D (X + A) * (Q A / D A - 1) := by
  obtain ⟨h1, h2⟩ := lift X A ho hd
  have hne := hD.ne'
  have e1 : 1 - D A / D (X + A) = D X / D (X + A) := by
    field_simp
    linarith
  rw [e1, div_mul_eq_mul_div, div_mul_eq_mul_div, D_mul_ratio_sub_one, D_mul_ratio_sub_one,
    ← add_div, ← h2]
  field_simp

/-! ### T6 positivity forces the coherent floor -/

/-- T6a: a positive floor on the pairwise drift overlaps is a floor on `Q − D`, hence on `Q`.
No sign condition on `k0`, `t`; `L = 0, 1` give `0 ≤ 0`. -/
theorem offdiag_floor (N A : Fin L → E) (k0 t : ℝ) (hNN : ∀ i j, i ≠ j → ⟪N i, N j⟫ = 0)
    (hNA : ∀ i j, i ≠ j → ⟪N i, A j⟫ = 0)
    (hpos : ∀ i j, i ≠ j → k0 * t ^ 2 ≤ ⟪A i, A j⟫) :
    k0 * t ^ 2 * L * ((L : ℝ) - 1) ≤ Q (N + A) - D (N + A) := by
  rw [split N A hNN hNA, Q_sub_D]
  have h : ∑ i : Fin L, ∑ _j ∈ univ.erase i, k0 * t ^ 2 ≤ off A A :=
    sum_le_sum fun i _ => sum_le_sum fun j hj => hpos i j (ne_of_mem_erase hj).symm
  have hc : ∀ i : Fin L, ((univ.erase i).card : ℝ) = (L : ℝ) - 1 := fun i => by
    rw [card_erase_of_mem (mem_univ i), card_univ, Fintype.card_fin,
      Nat.cast_sub (Nat.one_le_of_lt i.2)]
    simp
  have e : ∑ i : Fin L, ∑ _j ∈ univ.erase i, k0 * t ^ 2 = k0 * t ^ 2 * L * ((L : ℝ) - 1) := by
    simp only [sum_const, nsmul_eq_mul, hc, card_univ, Fintype.card_fin]
    ring
  linarith

theorem Q_floor (N A : Fin L → E) (k0 t : ℝ) (hNN : ∀ i j, i ≠ j → ⟪N i, N j⟫ = 0)
    (hNA : ∀ i j, i ≠ j → ⟪N i, A j⟫ = 0)
    (hpos : ∀ i j, i ≠ j → k0 * t ^ 2 ≤ ⟪A i, A j⟫) :
    k0 * t ^ 2 * L * ((L : ℝ) - 1) ≤ Q (N + A) :=
  (offdiag_floor N A k0 t hNN hNA hpos).trans (sub_le_self _ (D_nonneg _))

omit [InnerProductSpace ℝ E] in
/-- Energy ceiling; the diagonal cross is handled by the triangle inequality (Cauchy–Schwarz). -/
theorem D_add_le (N A : Fin L → E) (a M t : ℝ) (ha : 0 ≤ a) (hM : 0 ≤ M) (ht : 0 ≤ t)
    (hN : ∀ i, ‖N i‖ ^ 2 ≤ a) (hA : ∀ i, ‖A i‖ ^ 2 ≤ M * t ^ 2) :
    D (N + A) ≤ L * (a + M * t ^ 2 + 2 * Real.sqrt (a * M) * t) := by
  have hterm : ∀ i ∈ (univ : Finset (Fin L)),
      ‖(N + A) i‖ ^ 2 ≤ a + M * t ^ 2 + 2 * Real.sqrt (a * M) * t := fun i _ => by
    have h1 : ‖N i‖ ≤ Real.sqrt a := Real.le_sqrt_of_sq_le (hN i)
    have h2 : ‖A i‖ ≤ Real.sqrt M * t := by
      have := Real.le_sqrt_of_sq_le (hA i)
      rwa [Real.sqrt_mul hM, Real.sqrt_sq ht] at this
    have h3 : ‖(N + A) i‖ ≤ Real.sqrt a + Real.sqrt M * t :=
      (norm_add_le _ _).trans (add_le_add h1 h2)
    have h4 := pow_le_pow_left₀ (norm_nonneg _) h3 2
    have e : (Real.sqrt a + Real.sqrt M * t) ^ 2 = a + M * t ^ 2 + 2 * Real.sqrt (a * M) * t := by
      rw [Real.sqrt_mul ha]
      nlinarith [Real.sq_sqrt ha, Real.sq_sqrt hM]
    linarith
  have := sum_le_sum hterm
  simpa [D, mul_add] using this

/-- T6b: `J − 1 ≥ k0 t² (L−1) / (a + M t² + 2 √(a M) t)`. `0 < D` excludes `L = 0`. -/
theorem ratio_floor (N A : Fin L → E) (k0 a M t : ℝ) (hk : 0 ≤ k0) (ha : 0 ≤ a) (hM : 0 ≤ M)
    (ht : 0 ≤ t) (hNN : ∀ i j, i ≠ j → ⟪N i, N j⟫ = 0)
    (hNA : ∀ i j, i ≠ j → ⟪N i, A j⟫ = 0)
    (hpos : ∀ i j, i ≠ j → k0 * t ^ 2 ≤ ⟪A i, A j⟫)
    (hN : ∀ i, ‖N i‖ ^ 2 ≤ a) (hA : ∀ i, ‖A i‖ ^ 2 ≤ M * t ^ 2) (hD : 0 < D (N + A)) :
    k0 * t ^ 2 * ((L : ℝ) - 1) / (a + M * t ^ 2 + 2 * Real.sqrt (a * M) * t) ≤
      Q (N + A) / D (N + A) - 1 := by
  set den := a + M * t ^ 2 + 2 * Real.sqrt (a * M) * t with hden
  have hle := D_add_le N A a M t ha hM ht hN hA
  have hfl := offdiag_floor N A k0 t hNN hNA hpos
  have hL : 0 < L := by
    rcases Nat.eq_zero_or_pos L with h | h
    · subst h
      simp [D] at hD
    · exact h
  have hL' : (0 : ℝ) < L := by exact_mod_cast hL
  have hL1 : (0 : ℝ) ≤ (L : ℝ) - 1 := by
    have : (1 : ℝ) ≤ L := by exact_mod_cast hL
    linarith
  have hdp : 0 < den := pos_of_mul_pos_right (hD.trans_le hle) hL'.le
  have e : Q (N + A) / D (N + A) - 1 = (Q (N + A) - D (N + A)) / D (N + A) := by
    field_simp
  rw [e, div_le_div_iff₀ hdp hD]
  have hn : 0 ≤ k0 * t ^ 2 * ((L : ℝ) - 1) := by positivity
  calc k0 * t ^ 2 * ((L : ℝ) - 1) * D (N + A)
      ≤ k0 * t ^ 2 * ((L : ℝ) - 1) * (L * den) := mul_le_mul_of_nonneg_left hle hn
    _ = k0 * t ^ 2 * L * ((L : ℝ) - 1) * den := by ring
    _ ≤ (Q (N + A) - D (N + A)) * den := mul_le_mul_of_nonneg_right hfl hdp.le

/-- T6c: a bounded makeup `c² Q ≤ s²` forces `c ≤ s / (t √(k0 L (L−1)))`, i.e. `c = O(1/L)`. -/
theorem multiplier_bound (N A : Fin L → E) (k0 t c s : ℝ) (hk : 0 < k0) (ht : 0 < t)
    (hs : 0 ≤ s) (hL : 1 < L) (hNN : ∀ i j, i ≠ j → ⟪N i, N j⟫ = 0)
    (hNA : ∀ i j, i ≠ j → ⟪N i, A j⟫ = 0)
    (hpos : ∀ i j, i ≠ j → k0 * t ^ 2 ≤ ⟪A i, A j⟫)
    (hmk : c ^ 2 * Q (N + A) ≤ s ^ 2) :
    c ≤ s / (t * Real.sqrt (k0 * L * ((L : ℝ) - 1))) := by
  have hL1 : (0 : ℝ) < (L : ℝ) - 1 := by
    have : (1 : ℝ) < L := by exact_mod_cast hL
    linarith
  have hL0 : (0 : ℝ) < L := by linarith
  have hr : 0 < k0 * L * ((L : ℝ) - 1) := by positivity
  have hsq : 0 < Real.sqrt (k0 * L * ((L : ℝ) - 1)) := Real.sqrt_pos.2 hr
  have hfl := Q_floor N A k0 t hNN hNA hpos
  have h1 : (c * (t * Real.sqrt (k0 * L * ((L : ℝ) - 1)))) ^ 2 ≤ s ^ 2 := by
    have e : (c * (t * Real.sqrt (k0 * L * ((L : ℝ) - 1)))) ^ 2 =
        c ^ 2 * (k0 * t ^ 2 * L * ((L : ℝ) - 1)) := by
      rw [mul_pow, mul_pow, Real.sq_sqrt hr.le]
      ring
    rw [e]
    exact (mul_le_mul_of_nonneg_left hfl (sq_nonneg c)).trans hmk
  rw [le_div_iff₀ (mul_pos ht hsq)]
  exact (abs_le_of_sq_le_sq' h1 hs).2

/-! ### T5 engine-law transfer (equal `rho` at two depths) and depth profiles -/

/-- Pooled form of `offdiag_floor`: only the SUM of the drift pair products is bounded below (Theorem A's floor is
on the pair average, not pairwise), and only the pooled noise sums vanish. -/
theorem offdiag_floor_pooled (N A : Fin L → E) (k : ℝ) (hNN : off N N = 0) (hNA : off N A = 0)
    (hpos : k * L * ((L : ℝ) - 1) ≤ off A A) :
    k * L * ((L : ℝ) - 1) ≤ Q (N + A) - D (N + A) := by
  rw [split_pooled N A hNN hNA, Q_sub_D]
  exact hpos

/-- Pooled ratio floor: `J - 1 ≥ k (L - 1) / B` when the write energy per unit is at most `B`. -/
theorem ratio_floor_pooled (N A : Fin L → E) (k B : ℝ) (hk : 0 ≤ k) (hNN : off N N = 0)
    (hNA : off N A = 0) (hpos : k * L * ((L : ℝ) - 1) ≤ off A A) (hB : D (N + A) ≤ L * B)
    (hD : 0 < D (N + A)) :
    k * ((L : ℝ) - 1) / B ≤ Q (N + A) / D (N + A) - 1 := by
  have hfl := offdiag_floor_pooled N A k hNN hNA hpos
  have hL : 0 < L := by
    rcases Nat.eq_zero_or_pos L with h | h
    · subst h
      simp [D] at hD
    · exact h
  have hL' : (0 : ℝ) < L := by exact_mod_cast hL
  have hL1 : (0 : ℝ) ≤ (L : ℝ) - 1 := by
    have : (1 : ℝ) ≤ L := by exact_mod_cast hL
    linarith
  have hdp : 0 < B := pos_of_mul_pos_right (hD.trans_le hB) hL'.le
  have e : Q (N + A) / D (N + A) - 1 = (Q (N + A) - D (N + A)) / D (N + A) := by
    field_simp
  rw [e, div_le_div_iff₀ hdp hD]
  have hn : 0 ≤ k * ((L : ℝ) - 1) := by positivity
  calc k * ((L : ℝ) - 1) * D (N + A)
      ≤ k * ((L : ℝ) - 1) * (L * B) := mul_le_mul_of_nonneg_left hB hn
    _ = k * L * ((L : ℝ) - 1) * B := by ring
    _ ≤ (Q (N + A) - D (N + A)) * B := mul_le_mul_of_nonneg_right hfl hdp.le

/-- Pooled multiplier bound: a bounded branch part `c² Q ≤ s²` forces `c ≤ s / √(k L (L - 1))`. -/
theorem multiplier_bound_pooled (N A : Fin L → E) (k c s : ℝ) (hk : 0 < k) (hs : 0 ≤ s)
    (hL : 1 < L) (hNN : off N N = 0) (hNA : off N A = 0)
    (hpos : k * L * ((L : ℝ) - 1) ≤ off A A) (hmk : c ^ 2 * Q (N + A) ≤ s ^ 2) :
    c ≤ s / Real.sqrt (k * L * ((L : ℝ) - 1)) := by
  have hL1 : (0 : ℝ) < (L : ℝ) - 1 := by
    have : (1 : ℝ) < L := by exact_mod_cast hL
    linarith
  have hL0 : (0 : ℝ) < L := by linarith
  have hr : 0 < k * L * ((L : ℝ) - 1) := by positivity
  have hsq : 0 < Real.sqrt (k * L * ((L : ℝ) - 1)) := Real.sqrt_pos.2 hr
  have hfl : k * L * ((L : ℝ) - 1) ≤ Q (N + A) := by
    have := offdiag_floor_pooled N A k hNN hNA hpos
    have hD := D_nonneg (N + A)
    linarith
  have h1 : (c * Real.sqrt (k * L * ((L : ℝ) - 1))) ^ 2 ≤ s ^ 2 := by
    rw [mul_pow, Real.sq_sqrt hr.le]
    exact (mul_le_mul_of_nonneg_left hfl (sq_nonneg c)).trans hmk
  rw [le_div_iff₀ hsq]
  exact (abs_le_of_sq_le_sq' h1 hs).2

/-- T5: the coherence transfer factor `H` lies between the incoherent (`1`) and the fully
coherent (`L1/L0`) values. -/
theorem transfer_bounds {L0 L1 r : ℝ} (h0 : 1 ≤ L0) (h01 : L0 ≤ L1) (hr0 : 0 ≤ r)
    (hr1 : r ≤ 1) :
    1 ≤ (1 + (L1 - 1) * r) / (1 + (L0 - 1) * r) ∧
      (1 + (L1 - 1) * r) / (1 + (L0 - 1) * r) ≤ L1 / L0 := by
  have hd : 0 < 1 + (L0 - 1) * r := by nlinarith
  have hL0 : 0 < L0 := by linarith
  constructor
  · rw [one_le_div hd]
    nlinarith [mul_le_mul_of_nonneg_right h01 hr0]
  · rw [div_le_div_iff₀ hd hL0]
    nlinarith [mul_nonneg (sub_nonneg.2 h01) (sub_nonneg.2 hr1)]

/-- T5: the profile `J(L) = 1 + a + b (L − 1)` has `J(L)/L → b` (exponent 1 when `b > 0`). -/
theorem profile_div_tendsto (a b : ℝ) :
    Tendsto (fun x : ℝ => (1 + a + b * (x - 1)) / x) atTop (𝓝 b) := by
  have h : Tendsto (fun x : ℝ => (1 + a - b) / x + b) atTop (𝓝 (0 + b)) :=
    (tendsto_const_nhds.div_atTop tendsto_id).add tendsto_const_nhds
  rw [zero_add] at h
  refine h.congr' ?_
  filter_upwards [eventually_gt_atTop 0] with x hx
  field_simp
  ring

/-- T5: with `b > 0` the stream norm `√(L J(L))` grows like `√b · L`. -/
theorem sqrt_profile_linear (a b : ℝ) :
    Tendsto (fun x : ℝ => Real.sqrt (x * (1 + a + b * (x - 1))) / x) atTop
      (𝓝 (Real.sqrt b)) := by
  have h := (Real.continuous_sqrt.tendsto b).comp (profile_div_tendsto a b)
  refine h.congr' ?_
  filter_upwards [eventually_gt_atTop 0] with x hx
  have e : (1 + a + b * (x - 1)) / x = x * (1 + a + b * (x - 1)) / x ^ 2 := by
    field_simp
  simp only [Function.comp]
  rw [e, Real.sqrt_div' _ (sq_nonneg x), Real.sqrt_sq hx.le]

/-- T5: with `b = 0` the profile is flat and `√(L J)/√L → √(1 + a)` (exponent 1/2). -/
theorem sqrt_profile_flat (a : ℝ) :
    Tendsto (fun x : ℝ => Real.sqrt (x * (1 + a + 0 * (x - 1))) / Real.sqrt x) atTop
      (𝓝 (Real.sqrt (1 + a))) := by
  refine tendsto_const_nhds.congr' ?_
  filter_upwards [eventually_gt_atTop 0] with x hx
  rw [zero_mul, add_zero, Real.sqrt_mul hx.le, mul_div_cancel_left₀ _ (Real.sqrt_pos.2 hx).ne']

/-! ### T7 lattice (AR(1)) kernel sum -/

theorem sum_range_sub (g : ℕ → ℝ) (n : ℕ) :
    ∑ i ∈ range n, g (n - i) = ∑ h ∈ Ico 1 (n + 1), g h := by
  refine sum_nbij' (fun i => n - i) (fun h => n - h) ?_ ?_ ?_ ?_ ?_
  all_goals
    intro a ha
    simp only [mem_range, mem_Ico] at *
    first | done | rfl | omega

/-- Lag-kernel sum over ordered pairs `i ≠ j` of `range n`. -/
theorem lag_sum_range (g : ℕ → ℝ) (n : ℕ) :
    ∑ i ∈ range n, ∑ j ∈ (range n).erase i, g (Nat.dist i j) =
      2 * ∑ h ∈ Ico 1 n, ((n : ℝ) - h) * g h := by
  induction n with
  | zero => simp
  | succ n ih =>
    have hlast : (range (n + 1)).erase n = range n := by
      rw [range_add_one, erase_insert notMem_range_self]
    have hin : ∀ i ∈ range n, ∑ j ∈ (range (n + 1)).erase i, g (Nat.dist i j) =
        g (n - i) + ∑ j ∈ (range n).erase i, g (Nat.dist i j) := fun i hi => by
      have hne : n ≠ i := (mem_range.1 hi).ne'
      rw [range_add_one, erase_insert_of_ne hne,
        sum_insert (fun h => notMem_range_self (mem_of_mem_erase h))]
      congr 2
      have := mem_range.1 hi
      unfold Nat.dist
      omega
    have hrow : ∑ j ∈ range n, g (Nat.dist n j) = ∑ j ∈ range n, g (n - j) :=
      sum_congr rfl fun j hj => by
        have := mem_range.1 hj
        congr 1
        unfold Nat.dist
        omega
    rw [sum_range_succ, hlast, sum_congr rfl hin, sum_add_distrib, ih, hrow, sum_range_sub]
    have hsplit : ∑ h ∈ Ico 1 (n + 1), (((n + 1 : ℕ) : ℝ) - h) * g h =
        ∑ h ∈ Ico 1 n, ((n : ℝ) - h) * g h + ∑ h ∈ Ico 1 (n + 1), g h := by
      have e1 : ∑ h ∈ Ico 1 (n + 1), (((n + 1 : ℕ) : ℝ) - h) * g h =
          ∑ h ∈ Ico 1 (n + 1), ((n : ℝ) - h) * g h + ∑ h ∈ Ico 1 (n + 1), g h := by
        rw [← sum_add_distrib]
        refine sum_congr rfl fun h _ => ?_
        push_cast
        ring
      rcases Nat.eq_zero_or_pos n with h0 | hpos
      · subst h0
        simp
      · rw [e1, sum_Ico_succ_top hpos]
        simp
    rw [hsplit]
    ring

/-- T7, `Fin` form with a general lag kernel `g`; `L = 0, 1` give `0 = 0`. -/
theorem lag_sum (g : ℕ → ℝ) (n : ℕ) :
    ∑ i : Fin n, ∑ j ∈ univ.erase i, g (Nat.dist i j) =
      2 * ∑ h ∈ Ico 1 n, ((n : ℝ) - h) * g h := by
  rw [← lag_sum_range, ← Fin.sum_univ_eq_sum_range (fun i => ∑ j ∈ (range n).erase i,
    g (Nat.dist i j))]
  refine sum_congr rfl fun i _ => ?_
  rw [sum_erase_eq_sub (mem_univ i), sum_erase_eq_sub (mem_range.2 i.2),
    Fin.sum_univ_eq_sum_range (fun j => g (Nat.dist i j))]

/-- T7: AR(1) kernel `t ^ |i − j|` (the exponent is `≥ 1` off the diagonal, so `0 ^ 0` never
occurs). -/
theorem ar1_offdiag (t : ℝ) (n : ℕ) :
    ∑ i : Fin n, ∑ j ∈ univ.erase i, t ^ Nat.dist i j =
      2 * ∑ h ∈ Ico 1 n, ((n : ℝ) - h) * t ^ h :=
  lag_sum (fun h => t ^ h) n

/-- T7: the AR(1) off-diagonal sum is `O(L)`, so the lattice-scale coherence is `O(1/L)`. -/
theorem ar1_bound (t : ℝ) (h0 : 0 ≤ t) (h1 : t < 1) (n : ℕ) :
    2 * ∑ h ∈ Ico 1 n, ((n : ℝ) - h) * t ^ h ≤ 2 * t * n / (1 - t) := by
  have h1t : 0 < 1 - t := sub_pos.2 h1
  have hgeo : ∑ k ∈ range (n - 1), t ^ k ≤ 1 / (1 - t) := by
    rw [le_div_iff₀ h1t]
    have := mul_neg_geom_sum t (n - 1)
    nlinarith [pow_nonneg h0 (n - 1)]
  have hI : ∑ h ∈ Ico 1 n, t ^ h = t * ∑ k ∈ range (n - 1), t ^ k := by
    rw [sum_Ico_eq_sum_range, mul_sum]
    exact sum_congr rfl fun k _ => by rw [pow_add, pow_one]
  have hle : ∑ h ∈ Ico 1 n, ((n : ℝ) - h) * t ^ h ≤ ∑ h ∈ Ico 1 n, (n : ℝ) * t ^ h :=
    sum_le_sum fun h _ => mul_le_mul_of_nonneg_right
      (sub_le_self _ (Nat.cast_nonneg h)) (pow_nonneg h0 h)
  rw [← mul_sum, hI] at hle
  have hn : (0 : ℝ) ≤ n := Nat.cast_nonneg n
  have h3 : (n : ℝ) * (t * ∑ k ∈ range (n - 1), t ^ k) ≤ n * (t * (1 / (1 - t))) :=
    mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hgeo h0) hn
  have e : 2 * t * n / (1 - t) = 2 * (n * (t * (1 / (1 - t)))) := by
    field_simp
  rw [e]
  linarith

/-- T7 combined: `rho`-scale statement, the AR(1) off-diagonal sum over `Fin n`. -/
theorem ar1_offdiag_le (t : ℝ) (h0 : 0 ≤ t) (h1 : t < 1) (n : ℕ) :
    ∑ i : Fin n, ∑ j ∈ univ.erase i, t ^ Nat.dist i j ≤ 2 * t * n / (1 - t) :=
  (ar1_offdiag t n).trans_le (ar1_bound t h0 h1 n)

/-! ### T8 the imposed-alpha quadratic -/

/-- Fixed-point polynomial of the imposed-alpha loop. -/
def p (l u κ x : ℝ) : ℝ := u * (l - 1) * x ^ 2 + (l + u - κ * u * (l - 1)) * x - κ * u

theorem loop_root_exists {l u κ : ℝ} (hl : 1 ≤ l) (hu : 0 ≤ u) (hκ : 0 ≤ κ) :
    ∃ x, 0 ≤ x ∧ x ≤ κ ∧ p l u κ x = 0 := by
  have hc : ContinuousOn (p l u κ) (Set.Icc 0 κ) := by
    unfold p
    fun_prop
  have hp0 : p l u κ 0 ≤ 0 := by
    have : p l u κ 0 = -(κ * u) := by
      unfold p
      ring
    rw [this]
    linarith [mul_nonneg hκ hu]
  have hp1 : 0 ≤ p l u κ κ := by
    have : p l u κ κ = l * κ := by
      unfold p
      ring
    rw [this]
    exact mul_nonneg (by linarith) hκ
  obtain ⟨x, hx, hpx⟩ := intermediate_value_Icc hκ hc ⟨hp0, hp1⟩
  exact ⟨x, hx.1, hx.2, hpx⟩

theorem loop_root_not_lt {l u κ x y : ℝ} (hl : 1 ≤ l) (hu : 0 ≤ u) (hκ : 0 ≤ κ) (hx : 0 ≤ x)
    (hxy : x < y) (px : p l u κ x = 0) (py : p l u κ y = 0) : False := by
  have hA : 0 ≤ u * (l - 1) := mul_nonneg hu (by linarith)
  have h1 : (y - x) * (u * (l - 1) * (x + y) + (l + u - κ * u * (l - 1))) = 0 := by
    unfold p at px py
    linear_combination py - px
  have h2 : u * (l - 1) * (x + y) + (l + u - κ * u * (l - 1)) = 0 :=
    (mul_eq_zero.1 h1).resolve_left (by linarith)
  have h3 : -(u * (l - 1) * x * y) = κ * u := by
    unfold p at px
    linear_combination px - x * h2
  have h4 : 0 ≤ u * (l - 1) * x * y := mul_nonneg (mul_nonneg hA hx) (by linarith)
  have h5 : 0 ≤ κ * u := mul_nonneg hκ hu
  have h6 : κ * u = 0 := by linarith
  have h7 : κ * u * (l - 1) = 0 := by rw [h6, zero_mul]
  have h8 : 0 ≤ u * (l - 1) * (x + y) := mul_nonneg hA (by linarith)
  linarith

/-- T8: exactly one root in `[0, ∞)`. Covers `l = 1`, `u = 0`, `κ = 0`; `κ ≤ 1` is not needed. -/
theorem loop_unique {l u κ : ℝ} (hl : 1 ≤ l) (hu : 0 ≤ u) (hκ : 0 ≤ κ) :
    ∃! x, 0 ≤ x ∧ p l u κ x = 0 := by
  obtain ⟨x, hx0, -, hpx⟩ := loop_root_exists hl hu hκ
  refine ⟨x, ⟨hx0, hpx⟩, fun y ⟨hy0, hpy⟩ => ?_⟩
  rcases lt_trichotomy y x with h | h | h
  · exact (loop_root_not_lt hl hu hκ hy0 h hpy hpx).elim
  · exact h
  · exact (loop_root_not_lt hl hu hκ hx0 h hpx hpy).elim

/-- T8: that root lies in `[0, κ]`. -/
theorem loop_root_le {l u κ x : ℝ} (hl : 1 ≤ l) (hu : 0 ≤ u) (hκ : 0 ≤ κ) (hx : 0 ≤ x)
    (h : p l u κ x = 0) : x ≤ κ := by
  obtain ⟨y, hy0, hyκ, hpy⟩ := loop_root_exists hl hu hκ
  have := (loop_unique hl hu hκ).unique ⟨hx, h⟩ ⟨hy0, hpy⟩
  rw [this]
  exact hyκ

end TensorEngine.RhoDynamics


#print axioms TensorEngine.RhoDynamics.Q_sub_D
#print axioms TensorEngine.RhoDynamics.rho_mul
#print axioms TensorEngine.RhoDynamics.Q_le
#print axioms TensorEngine.RhoDynamics.rho_bounds
#print axioms TensorEngine.RhoDynamics.split_pooled
#print axioms TensorEngine.RhoDynamics.split
#print axioms TensorEngine.RhoDynamics.rho_mul_split
#print axioms TensorEngine.RhoDynamics.rho_eq_drift_mul_share
#print axioms TensorEngine.RhoDynamics.rho_eq_drift_mul_share'
#print axioms TensorEngine.RhoDynamics.lift
#print axioms TensorEngine.RhoDynamics.lift_ratio
#print axioms TensorEngine.RhoDynamics.offdiag_floor
#print axioms TensorEngine.RhoDynamics.Q_floor
#print axioms TensorEngine.RhoDynamics.ratio_floor
#print axioms TensorEngine.RhoDynamics.multiplier_bound
#print axioms TensorEngine.RhoDynamics.transfer_bounds
#print axioms TensorEngine.RhoDynamics.profile_div_tendsto
#print axioms TensorEngine.RhoDynamics.sqrt_profile_linear
#print axioms TensorEngine.RhoDynamics.sqrt_profile_flat
#print axioms TensorEngine.RhoDynamics.ar1_offdiag
#print axioms TensorEngine.RhoDynamics.ar1_bound
#print axioms TensorEngine.RhoDynamics.ar1_offdiag_le
#print axioms TensorEngine.RhoDynamics.loop_unique
#print axioms TensorEngine.RhoDynamics.loop_root_le
#print axioms TensorEngine.RhoDynamics.offdiag_floor_pooled
#print axioms TensorEngine.RhoDynamics.ratio_floor_pooled
#print axioms TensorEngine.RhoDynamics.multiplier_bound_pooled
