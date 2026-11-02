/- The T-step trajectory of the SP tanh MLP at η = κ/n, κ ∈ [0, B], deterministically. On ‖A₀‖_op ≤ 8, ‖v₀‖² ≤ 4,
   n Σ v₀⁴ ≤ 4, |r₀| ≤ R and smallConst T B (1 + R) ≤ √n, every step s < T satisfies
   |r_{s+1} − r_s (1 − κ Θ₀/n)| ≤ |r_s| errConst T B (1 + R)/√n (`resid_step_bound`); R enters only through the
   factor 1 + R. Induction (`inv_of_le`) with uniform constants: ‖A_s‖_op ≤ 8 + s, ‖v_s‖ ≤ 2 + s,
   n Σ v_s⁴ ≤ (2·4^s)², |r_s| ≤ R Γ^s, |Θ_s − Θ₀| ≤ s (B Γ^T + 1)(1 + R) √n kerPoly. -/
import TensorEngine.Proofs.LearningRateTransfer.SPTanh.Expansion

noncomputable section

namespace TensorEngine.LearningRateTransfer.SPTanh

open Programs

/-- Operator-norm bound on A up to step T. -/
def opC (T : ℕ) : ℝ := 8 + T

/-- ‖v‖ bound up to step T. -/
def vC (T : ℕ) : ℝ := 2 + T

/-- (n Σ v⁴)^(1/2) bound up to step T. -/
def fourC (T : ℕ) : ℝ := 2 * 4 ^ T

/-- Θ/n bound up to step T. -/
def kerC (T : ℕ) : ℝ := 1 + vC T ^ 2 + opC T ^ 2 * vC T ^ 2

/-- Per-step growth factor Γ of |r_s|. -/
def growth (T : ℕ) (B : ℝ) : ℝ := 2 + B * kerC T

/-- The width the trajectory needs, per unit of 1 + R. -/
def smallConst (T : ℕ) (B : ℝ) : ℝ :=
  growth T B ^ T * (B * vC T + B ^ 2 * expPoly (opC T) (vC T) (fourC T))

/-- The per-step error constant, per unit of |r_s| (1 + R)/√n. -/
def errConst (T : ℕ) (B : ℝ) : ℝ :=
  B ^ 2 * growth T B ^ T * expPoly (opC T) (vC T) (fourC T)
    + B * T * (B * growth T B ^ T + 1) * kerPoly (opC T) (vC T) (fourC T)

lemma expPoly_C_nonneg (T : ℕ) : 0 ≤ expPoly (opC T) (vC T) (fourC T) :=
  expPoly_nonneg (by unfold opC; positivity) (by unfold vC; positivity) (by unfold fourC; positivity)

lemma kerPoly_C_nonneg (T : ℕ) : 0 ≤ kerPoly (opC T) (vC T) (fourC T) :=
  kerPoly_nonneg (by unfold opC; positivity) (by unfold vC; positivity) (by unfold fourC; positivity)

lemma one_le_growth (T : ℕ) {B : ℝ} (hB : 0 ≤ B) : 1 ≤ growth T B := by
  have : 0 ≤ B * kerC T := mul_nonneg hB (by unfold kerC; positivity)
  unfold growth
  linarith

theorem errConst_nonneg (T : ℕ) {B : ℝ} (hB : 0 ≤ B) : 0 ≤ errConst T B := by
  have hΓ := (zero_le_one.trans (one_le_growth T hB))
  have := expPoly_C_nonneg T
  have := kerPoly_C_nonneg T
  unfold errConst
  positivity

/-- The two consequences of the smallness condition. -/
lemma small_le {T : ℕ} {B R : ℝ} {n : ℕ} (hB : 0 ≤ B) (hR : 0 ≤ R) (hsmall : smallConst T B * (1 + R) ≤ √n) :
    B * (R * growth T B ^ T) * vC T ≤ √n
      ∧ B * (B * (R * growth T B ^ T)) * expPoly (opC T) (vC T) (fourC T) ≤ √n := by
  have hΓ := pow_nonneg (zero_le_one.trans (one_le_growth T hB)) T
  have hv : 0 ≤ vC T := by unfold vC; positivity
  have hP := expPoly_C_nonneg T
  have h1 : 0 ≤ B * (R * growth T B ^ T) * vC T := by positivity
  have h2 : 0 ≤ B * (B * (R * growth T B ^ T)) * expPoly (opC T) (vC T) (fourC T) := by positivity
  have e : smallConst T B * (1 + R) = smallConst T B + (B * (R * growth T B ^ T) * vC T
      + B * (B * (R * growth T B ^ T)) * expPoly (opC T) (vC T) (fourC T)) := by
    unfold smallConst
    ring
  have hs : 0 ≤ smallConst T B := by unfold smallConst; positivity
  constructor <;> linarith

variable {n : ℕ}

lemma disp_zero (θ : Par n) : disp 0 θ = θ := by
  cases θ
  simp [disp]

theorem resid_succ_of_eq_zero {n : ℕ} (y η : ℝ) (s : ℕ) (θ : Par n) (h : resid y η s θ = 0) :
    resid y η (s + 1) θ = 0 := by
  rw [resid] at h ⊢
  rw [Function.iterate_succ_apply', step, h, mul_zero, disp_zero, h]

/-- One step against the frozen kernel of the current point. -/
lemma abs_out_step_sub_le {θ : Par n} {α ν μ κ : ℝ} (hn : 0 < n) (hκ : 0 ≤ κ) (hb : Bounds θ α ν μ) (y : ℝ) :
    |out (step y (κ / n) θ) - y - (out θ - y) * (1 - κ * kernel θ / n)|
      ≤ (κ * |out θ - y|) ^ 2 * expPoly α ν μ / √n := by
  have ht : (n : ℝ) * |κ / n * (out θ - y)| ≤ κ * |out θ - y| := by
    rw [abs_mul, abs_div, abs_of_nonneg hκ, Nat.abs_cast]
    field_simp
    rfl
  convert abs_out_disp_sub_le hb hn ht using 2
  rw [step]
  field_simp
  ring

/-- The invariants of the trajectory at step s (constants of horizon T). -/
structure Inv (y κ B R : ℝ) (T : ℕ) (θ : Par n) (s : ℕ) : Prop where
  bounds : Bounds ((step y (κ / n))^[s] θ) (8 + s) (2 + s) (2 * 4 ^ s)
  resid_bd : |resid y (κ / n) s θ| ≤ R * growth T B ^ s
  drift : |kernel ((step y (κ / n))^[s] θ) - kernel θ|
    ≤ s * ((B * growth T B ^ T + 1) * (1 + R)) * √n * kerPoly (opC T) (vC T) (fourC T)

section Trajectory

variable {y κ B R : ℝ} {T : ℕ} {θ : Par n}

lemma Inv.boundsC {s : ℕ} (h : Inv y κ B R T θ s) (hs : s ≤ T) :
    Bounds ((step y (κ / n))^[s] θ) (opC T) (vC T) (fourC T) := by
  have hs' : (s : ℝ) ≤ T := by exact_mod_cast hs
  refine h.bounds.mono (by unfold opC; linarith) (by unfold vC; linarith) ?_
  unfold fourC
  gcongr
  norm_num

lemma Inv.resid_le {s : ℕ} (h : Inv y κ B R T θ s) (hs : s ≤ T) (hB : 0 ≤ B) (hR : 0 ≤ R) :
    |resid y (κ / n) s θ| ≤ R * growth T B ^ T :=
  h.resid_bd.trans (mul_le_mul_of_nonneg_left (pow_le_pow_right₀ (one_le_growth T hB) hs) hR)

/-- The step size in units of 1/n: κ |r_s| ≤ B R Γ^T. -/
lemma Inv.step_le {s : ℕ} (h : Inv y κ B R T θ s) (hs : s ≤ T) (hB : 0 ≤ B) (hR : 0 ≤ R)
    (hκ : κ ∈ Set.Icc 0 B) : κ * |resid y (κ / n) s θ| ≤ B * (R * growth T B ^ T) :=
  mul_le_mul hκ.2 (h.resid_le hs hB hR) (abs_nonneg _) hB

lemma inv_zero (hA : Stab.OpNormLe θ.A 8) (hv : ∑ i, θ.v i ^ 2 ≤ 4)
    (hv4 : (n : ℝ) * ∑ i, θ.v i ^ 4 ≤ 4) (hr : |out θ - y| ≤ R) : Inv y κ B R T θ 0 where
  bounds := ⟨by norm_num, by norm_num, by norm_num, by simpa using hA, by norm_num; exact hv, by norm_num; exact hv4⟩
  resid_bd := by simpa [resid] using hr
  drift := by simp

lemma inv_succ (hn : 0 < n) (hB : 0 ≤ B) (hR : 0 ≤ R) (hκ : κ ∈ Set.Icc 0 B)
    (hsmall : smallConst T B * (1 + R) ≤ √n) {s : ℕ} (hs : s < T) (h : Inv y κ B R T θ s) :
    Inv y κ B R T θ (s + 1) := by
  obtain ⟨hsν, hsP⟩ := small_le (n := n) hB hR hsmall
  have hbT := h.boundsC hs.le
  have hσ := h.step_le hs.le hB hR hκ
  set θs := (step y (κ / n))^[s] θ
  set r := resid y (κ / n) s θ
  have hr : r = out θs - y := rfl
  have hσ0 : 0 ≤ κ * |r| := mul_nonneg hκ.1 (abs_nonneg _)
  have ht : (n : ℝ) * |κ / n * r| ≤ κ * |r| := by
    rw [abs_mul, abs_div, abs_of_nonneg hκ.1, Nat.abs_cast]
    field_simp
    rfl
  have hs' : (s : ℝ) ≤ T := by exact_mod_cast hs.le
  have hΓ0 := zero_le_one.trans (one_le_growth T hB)
  have hσν : κ * |r| * (2 + s) ≤ √n :=
    (mul_le_mul hσ (show (2 : ℝ) + s ≤ vC T by unfold vC; linarith) (by positivity) (by positivity)).trans hsν
  have hσ1 : κ * |r| ≤ √n := (le_mul_of_one_le_right hσ0 (by linarith)).trans hσν
  have hstep : (step y (κ / n))^[s + 1] θ = disp (κ / n * r) θs := by
    rw [Function.iterate_succ_apply', step]
    rfl
  have hres : resid y (κ / n) (s + 1) θ = out (step y (κ / n) θs) - y := by
    rw [resid, Function.iterate_succ_apply']
  refine ⟨?_, ?_, ?_⟩
  · rw [hstep]
    have h4 : (0 : ℝ) ≤ 2 * 4 ^ (s + 1) := by positivity
    have hb := h.bounds.disp hn ht hσν hσ1 h4 (by
      have : (1 : ℝ) ≤ 4 ^ s := one_le_pow₀ (by norm_num)
      rw [show ((2 : ℝ) * 4 ^ (s + 1)) ^ 2 = 64 * (4 ^ s) ^ 2 by ring]
      nlinarith)
    push_cast
    simpa only [add_assoc] using hb
  · have hcore := abs_out_step_sub_le hn hκ.1 hbT y
    rw [← hr] at hcore
    have hK : κ * kernel θs / n ≤ B * kerC T := by
      rw [div_le_iff₀ (by positivity)]
      calc κ * kernel θs ≤ B * (n * kerC T) := mul_le_mul hκ.2 (kernel_le hbT hn) (kernel_nonneg _) hB
        _ = B * kerC T * n := by ring
    have hK0 : 0 ≤ κ * kernel θs / n := by have := kernel_nonneg θs; have := hκ.1; positivity
    have hE : (κ * |r|) ^ 2 * expPoly (opC T) (vC T) (fourC T) / √n ≤ |r| := by
      rw [div_le_iff₀ (zero_lt_one.trans_le (one_le_sqrt_of_pos hn))]
      calc (κ * |r|) ^ 2 * expPoly (opC T) (vC T) (fourC T)
          = |r| * (κ * (κ * |r|) * expPoly (opC T) (vC T) (fourC T)) := by ring
        _ ≤ |r| * √n := mul_le_mul_of_nonneg_left (le_trans (mul_le_mul_of_nonneg_right
            (mul_le_mul hκ.2 hσ hσ0 hB) (expPoly_C_nonneg T)) hsP) (abs_nonneg _)
    have h1 : |r * (1 - κ * kernel θs / n)| ≤ |r| * (1 + B * kerC T) := by
      rw [abs_mul]
      exact mul_le_mul_of_nonneg_left (abs_le.2 ⟨by linarith, by linarith⟩) (abs_nonneg _)
    rw [hres, pow_succ, ← mul_assoc]
    calc |out (step y (κ / n) θs) - y| ≤ |r * (1 - κ * kernel θs / n)| + |r| := by
          have := abs_add_le (out (step y (κ / n) θs) - y - r * (1 - κ * kernel θs / n))
            (r * (1 - κ * kernel θs / n))
          rw [sub_add_cancel] at this
          linarith
      _ ≤ |r| * growth T B := by unfold growth; linarith
      _ ≤ R * growth T B ^ s * growth T B :=
          mul_le_mul_of_nonneg_right h.resid_bd (zero_le_one.trans (one_le_growth T hB))
  · rw [hstep]
    have hd := abs_kernel_disp_sub_le hbT hn ht hσ1
    have hc : κ * |r| + 1 ≤ (B * growth T B ^ T + 1) * (1 + R) := by
      have := pow_nonneg (zero_le_one.trans (one_le_growth T hB)) T
      nlinarith [mul_nonneg hB this, mul_nonneg (mul_nonneg hB this) hR]
    have hQ := kerPoly_C_nonneg T
    have hr0 := Real.sqrt_nonneg (n : ℝ)
    calc |kernel (disp (κ / n * r) θs) - kernel θ|
        ≤ |kernel (disp (κ / n * r) θs) - kernel θs| + |kernel θs - kernel θ| := abs_sub_le _ _ _
      _ ≤ (κ * |r| + 1) * √n * kerPoly (opC T) (vC T) (fourC T)
          + s * ((B * growth T B ^ T + 1) * (1 + R)) * √n * kerPoly (opC T) (vC T) (fourC T) :=
          add_le_add hd h.drift
      _ ≤ ((s + 1 : ℕ) : ℝ) * ((B * growth T B ^ T + 1) * (1 + R)) * √n * kerPoly (opC T) (vC T) (fourC T) := by
          push_cast
          nlinarith [mul_le_mul_of_nonneg_right hc (mul_nonneg hr0 hQ)]

lemma inv_of_le (hn : 0 < n) (hB : 0 ≤ B) (hR : 0 ≤ R) (hκ : κ ∈ Set.Icc 0 B)
    (hsmall : smallConst T B * (1 + R) ≤ √n) (hA : Stab.OpNormLe θ.A 8) (hv : ∑ i, θ.v i ^ 2 ≤ 4)
    (hv4 : (n : ℝ) * ∑ i, θ.v i ^ 4 ≤ 4) (hr : |out θ - y| ≤ R) : ∀ s ≤ T, Inv y κ B R T θ s
  | 0, _ => inv_zero hA hv hv4 hr
  | s + 1, hs => inv_succ hn hB hR hκ hsmall hs (inv_of_le hn hB hR hκ hsmall hA hv hv4 hr s (by omega))

end Trajectory

/-- **Per-step linearisation.** Each of the first T steps at η = κ/n follows the frozen-kernel recursion
    r ↦ r (1 − κ Θ₀/n) up to |r_s| errConst T B (1 + R)/√n. -/
theorem resid_step_bound {n : ℕ} (hn : 0 < n) (y : ℝ) (T : ℕ) {B R κ : ℝ} (hB : 0 ≤ B) (hR : 0 ≤ R)
    (θ : Par n) (hA : Stab.OpNormLe θ.A 8) (hv : ∑ i, θ.v i ^ 2 ≤ 4)
    (hv4 : (n : ℝ) * ∑ i, θ.v i ^ 4 ≤ 4) (hr : |out θ - y| ≤ R)
    (hsmall : smallConst T B * (1 + R) ≤ Real.sqrt n) (hκ : κ ∈ Set.Icc 0 B) {s : ℕ} (hs : s < T) :
    |resid y (κ / n) (s + 1) θ - resid y (κ / n) s θ * (1 - κ * kernel θ / n)|
      ≤ |resid y (κ / n) s θ| * (errConst T B * (1 + R) / Real.sqrt n) := by
  have h := inv_of_le hn hB hR hκ hsmall hA hv hv4 hr s hs.le
  obtain ⟨_, hsP⟩ := small_le (n := n) hB hR hsmall
  have hσ := h.step_le hs.le hB hR hκ
  have hcore := abs_out_step_sub_le hn hκ.1 (h.boundsC hs.le) y
  set θs := (step y (κ / n))^[s] θ
  set r := resid y (κ / n) s θ
  have hrr : out θs - y = r := rfl
  have hres : resid y (κ / n) (s + 1) θ = out (step y (κ / n) θs) - y := by
    rw [resid, Function.iterate_succ_apply']
  rw [hrr] at hcore
  rw [hres]
  have hr1 := one_le_sqrt_of_pos hn
  have hr0 : 0 < √(n : ℝ) := zero_lt_one.trans_le hr1
  have hP := expPoly_C_nonneg T
  have hQ := kerPoly_C_nonneg T
  have hΓ0 := zero_le_one.trans (one_le_growth T hB)
  have hΓ := pow_nonneg hΓ0 T
  have hs' : (s : ℝ) ≤ T := by exact_mod_cast hs.le
  -- the expansion error at the current point
  have hE : (κ * |r|) ^ 2 * expPoly (opC T) (vC T) (fourC T) / √n
      ≤ |r| * (B ^ 2 * growth T B ^ T * expPoly (opC T) (vC T) (fourC T) * (1 + R) / √n) := by
    rw [mul_div_assoc', div_le_div_iff_of_pos_right hr0]
    have : κ * (κ * |r|) ≤ B ^ 2 * growth T B ^ T * (1 + R) := by
      calc κ * (κ * |r|) ≤ B * (B * (R * growth T B ^ T)) := mul_le_mul hκ.2 hσ (mul_nonneg hκ.1 (abs_nonneg _)) hB
        _ ≤ B ^ 2 * growth T B ^ T * (1 + R) := by nlinarith [mul_nonneg (sq_nonneg B) hΓ]
    calc (κ * |r|) ^ 2 * expPoly (opC T) (vC T) (fourC T)
        = |r| * (κ * (κ * |r|) * expPoly (opC T) (vC T) (fourC T)) := by ring
      _ ≤ |r| * (B ^ 2 * growth T B ^ T * (1 + R) * expPoly (opC T) (vC T) (fourC T)) :=
          mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right this hP) (abs_nonneg _)
      _ = _ := by ring
  -- the kernel drift since initialisation
  have hD : |r| * κ * |kernel θs - kernel θ| / n
      ≤ |r| * (B * T * (B * growth T B ^ T + 1) * kerPoly (opC T) (vC T) (fourC T) * (1 + R) / √n) := by
    set X := |r| * (B * T * (B * growth T B ^ T + 1) * kerPoly (opC T) (vC T) (fourC T) * (1 + R)) with hXe
    have hX : |r| * κ * |kernel θs - kernel θ| ≤ X * √n :=
      calc |r| * κ * |kernel θs - kernel θ| ≤ |r| * B * (s * ((B * growth T B ^ T + 1) * (1 + R)) * √n
            * kerPoly (opC T) (vC T) (fourC T)) :=
            mul_le_mul (mul_le_mul_of_nonneg_left hκ.2 (abs_nonneg _)) h.drift (abs_nonneg _) (by positivity)
        _ ≤ |r| * B * (T * ((B * growth T B ^ T + 1) * (1 + R)) * √n * kerPoly (opC T) (vC T) (fourC T)) := by
            gcongr
        _ = X * √n := by rw [hXe]; ring
    have e : X * √n / n = X / √n := by
      rw [div_eq_div_iff (by positivity) hr0.ne', mul_assoc, Real.mul_self_sqrt (Nat.cast_nonneg n)]
    rw [mul_div_assoc', ← e]
    exact div_le_div_of_nonneg_right hX (Nat.cast_nonneg n)
  have e : out (step y (κ / n) θs) - y - r * (1 - κ * kernel θ / n)
      = (out (step y (κ / n) θs) - y - r * (1 - κ * kernel θs / n)) + r * κ * (kernel θ - kernel θs) / n := by
    ring
  rw [e]
  calc _ ≤ |out (step y (κ / n) θs) - y - r * (1 - κ * kernel θs / n)| + |r * κ * (kernel θ - kernel θs) / n| :=
        abs_add_le _ _
    _ ≤ |r| * (B ^ 2 * growth T B ^ T * expPoly (opC T) (vC T) (fourC T) * (1 + R) / √n)
        + |r| * (B * T * (B * growth T B ^ T + 1) * kerPoly (opC T) (vC T) (fourC T) * (1 + R) / √n) := by
        refine add_le_add (hcore.trans hE) (le_of_eq_of_le ?_ hD)
        rw [abs_div, abs_mul, abs_mul, abs_of_nonneg hκ.1, Nat.abs_cast, abs_sub_comm]
    _ = |r| * (errConst T B * (1 + R) / √n) := by
        unfold errConst
        ring

#print axioms resid_succ_of_eq_zero
#print axioms bin_sq_le
#print axioms resid_step_bound
#print axioms errConst_nonneg

end TensorEngine.LearningRateTransfer.SPTanh
