import Mathlib

open Set

/-- |f s - f 0| ≤ M s on [0,1] when |f'| ≤ M on [0,1]. -/
private theorem abs_sub_le_of_deriv {f : ℝ → ℝ} (hf : Differentiable ℝ f) {M : ℝ}
    (hM : ∀ s ∈ Icc (0 : ℝ) 1, |deriv f s| ≤ M) {s : ℝ} (hs : s ∈ Icc (0 : ℝ) 1) :
    |f s - f 0| ≤ M * s := by
  have := (convex_Icc (0 : ℝ) s).norm_image_sub_le_of_norm_deriv_le
    (f := f) (C := M) (fun x _ => hf.differentiableAt)
    (fun x hx => by simpa using hM x ⟨hx.1, hx.2.trans hs.2⟩)
    (left_mem_Icc.2 hs.1) (right_mem_Icc.2 hs.1)
  simpa [Real.norm_eq_abs, abs_of_nonneg hs.1, mul_comm] using this

theorem taylor_second_order {phi : ℝ → ℝ} (hphi : ContDiff ℝ 2 phi) {M : ℝ}
    (hM : ∀ s ∈ Icc (0 : ℝ) 1, |deriv (deriv phi) s| ≤ M) :
    |phi 1 - phi 0 - deriv phi 0| ≤ M / 2 := by
  have h2 : ContDiff ℝ ((1 : ℕ) + 1) phi := by
    convert hphi using 1
    norm_num
  obtain ⟨hd, -, hd'⟩ := contDiff_succ_iff_deriv.1 h2
  have hdd : Differentiable ℝ (deriv phi) := hd'.differentiable (by simp)
  have hb : ∀ s ∈ Icc (0 : ℝ) 1, |deriv phi s - deriv phi 0| ≤ M * s :=
    fun s hs => abs_sub_le_of_deriv hdd hM hs
  have hder : ∀ c : ℝ, ∀ s : ℝ, HasDerivAt
      (fun x => phi x - phi 0 - deriv phi 0 * x + c * x ^ 2)
      (deriv phi s - deriv phi 0 + c * (2 * s)) s := by
    intro c s
    have h := ((hd s).hasDerivAt.sub_const (phi 0)).sub ((hasDerivAt_id s).const_mul (deriv phi 0))
    have h' := h.add ((hasDerivAt_pow 2 s).const_mul c)
    convert h' using 1
    · funext x
      simp
    · simp
  have hcont : ∀ c : ℝ, Continuous (fun x => phi x - phi 0 - deriv phi 0 * x + c * x ^ 2) := by
    intro c
    fun_prop
  have hup : phi 1 - phi 0 - deriv phi 0 + (-(M / 2)) * 1 ^ 2 ≤ 0 := by
    have := antitoneOn_of_deriv_nonpos (convex_Icc (0 : ℝ) 1) (hcont (-(M / 2))).continuousOn
      (fun x _ => (hder _ x).differentiableAt.differentiableWithinAt)
      (fun x hx => by
        rw [(hder _ x).deriv]
        have := (abs_le.1 (hb x (interior_subset (by simpa using hx)))).2
        nlinarith)
      (left_mem_Icc.2 zero_le_one) (right_mem_Icc.2 zero_le_one) zero_le_one
    simpa using this
  have hlo : 0 ≤ phi 1 - phi 0 - deriv phi 0 + (M / 2) * 1 ^ 2 := by
    have := monotoneOn_of_deriv_nonneg (convex_Icc (0 : ℝ) 1) (hcont (M / 2)).continuousOn
      (fun x _ => (hder _ x).differentiableAt.differentiableWithinAt)
      (fun x hx => by
        rw [(hder _ x).deriv]
        have := (abs_le.1 (hb x (interior_subset (by simpa using hx)))).1
        nlinarith)
      (left_mem_Icc.2 zero_le_one) (right_mem_Icc.2 zero_le_one) zero_le_one
    simpa using this
  rw [abs_le]
  constructor <;> linarith

#print axioms taylor_second_order
