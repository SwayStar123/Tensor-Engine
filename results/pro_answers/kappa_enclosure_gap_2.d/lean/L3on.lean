import Mathlib

open Set

/-- Second-order Taylor remainder using hypotheses on `[0,1]` only (one-sided derivatives there). -/
theorem taylor_second_order_on {phi phi' phi'' : ℝ → ℝ} {M : ℝ}
    (h1 : ∀ s ∈ Icc (0 : ℝ) 1, HasDerivWithinAt phi (phi' s) (Icc 0 1) s)
    (h2 : ∀ s ∈ Icc (0 : ℝ) 1, HasDerivWithinAt phi' (phi'' s) (Icc 0 1) s)
    (hM : ∀ s ∈ Icc (0 : ℝ) 1, |phi'' s| ≤ M) :
    |phi 1 - phi 0 - phi' 0| ≤ M / 2 := by
  have hb : ∀ s ∈ Icc (0 : ℝ) 1, |phi' s - phi' 0| ≤ M * s := by
    intro s hs
    have := (convex_Icc (0 : ℝ) s).norm_image_sub_le_of_norm_hasDerivWithin_le
      (f := phi') (f' := phi'') (C := M)
      (fun x hx => (h2 x ⟨hx.1, hx.2.trans hs.2⟩).mono (Icc_subset_Icc_right hs.2))
      (fun x hx => by simpa using hM x ⟨hx.1, hx.2.trans hs.2⟩)
      (left_mem_Icc.2 hs.1) (right_mem_Icc.2 hs.1)
    simpa [Real.norm_eq_abs, abs_of_nonneg hs.1, mul_comm] using this
  have hder : ∀ c : ℝ, ∀ s ∈ Icc (0 : ℝ) 1, HasDerivWithinAt
      (fun x => phi x - phi 0 - phi' 0 * x + c * x ^ 2)
      (phi' s - phi' 0 + c * (2 * s)) (Icc 0 1) s := by
    intro c s hs
    have h := ((h1 s hs).sub_const (phi 0)).sub
      ((hasDerivWithinAt_id s (Icc 0 1)).const_mul (phi' 0))
    have h' := h.add (((hasDerivWithinAt_pow 2 s (s := Icc (0:ℝ) 1))).const_mul c)
    convert h' using 1
    · funext x
      simp
    · simp
  have hcont : ∀ c : ℝ, ContinuousOn (fun x => phi x - phi 0 - phi' 0 * x + c * x ^ 2) (Icc 0 1) :=
    fun c x hx => (hder c x hx).continuousWithinAt
  have hint : ∀ x ∈ interior (Icc (0 : ℝ) 1), x ∈ Icc (0 : ℝ) 1 := fun x hx => interior_subset hx
  have hup : phi 1 - phi 0 - phi' 0 + (-(M / 2)) * 1 ^ 2 ≤ 0 := by
    have := antitoneOn_of_hasDerivWithinAt_nonpos (convex_Icc (0 : ℝ) 1) (hcont (-(M / 2)))
      (f' := fun s => phi' s - phi' 0 + (-(M / 2)) * (2 * s))
      (fun x hx => (hder _ x (hint x hx)).mono interior_subset)
      (fun x hx => by
        have := (abs_le.1 (hb x (hint x hx))).2
        nlinarith)
      (left_mem_Icc.2 zero_le_one) (right_mem_Icc.2 zero_le_one) zero_le_one
    simpa using this
  have hlo : 0 ≤ phi 1 - phi 0 - phi' 0 + (M / 2) * 1 ^ 2 := by
    have := monotoneOn_of_hasDerivWithinAt_nonneg (convex_Icc (0 : ℝ) 1) (hcont (M / 2))
      (f' := fun s => phi' s - phi' 0 + (M / 2) * (2 * s))
      (fun x hx => (hder _ x (hint x hx)).mono interior_subset)
      (fun x hx => by
        have := (abs_le.1 (hb x (hint x hx))).1
        nlinarith)
      (left_mem_Icc.2 zero_le_one) (right_mem_Icc.2 zero_le_one) zero_le_one
    simpa using this
  rw [abs_le]
  constructor <;> linarith

#print axioms taylor_second_order_on
