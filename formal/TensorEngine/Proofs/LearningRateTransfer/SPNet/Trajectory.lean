/- The T-step SP trajectory at η = κ/n, deterministically: the per-step residual recursion
   `resid_step_bound` with explicit constants, by induction on size bounds whose total drift is at most
   `driftTol`, with the residual at most doubling per step. -/
import TensorEngine.Proofs.LearningRateTransfer.SPNet.Expansion
import TensorEngine.Proofs.LearningRateTransfer.SPNet.Gaussian

noncomputable section

namespace TensorEngine.LearningRateTransfer.SPNet

variable {φ d : ℝ → ℝ}

open Programs

/-- The small-rate window B = 2/K in units κ = nη. -/
def window (φ d : ℝ → ℝ) : ℝ := 2 / (K φ d)

lemma window_pos (hφ : Regular φ d) : 0 < (window φ d) := div_pos two_pos (K_pos hφ)

/-- Total drift of the size bounds allowed over the horizon. -/
def driftTol : ℝ := 1 / 16

/-- Bound on ‖v‖ and on (n Σ v⁴)^(1/4) along the trajectory. -/
def vC : ℝ := √2 + driftTol

/-- Operator-norm bound on A along the trajectory. -/
def opC : ℝ := 8 + vC * driftTol

/-- The trajectory needs √n ≥ widthFloor. -/
def widthFloor : ℝ := 90

/-- Expansion coefficient per s²/√n once √n ≥ widthFloor. -/
def expConst : ℝ := expLead vC vC + (expP2 opC vC + expP3 opC vC / widthFloor) / widthFloor ^ 2

/-- Kernel-drift coefficient per s √n once √n ≥ widthFloor. -/
def kerConst : ℝ := kerLead vC vC + kerHi opC vC vC / widthFloor ^ 2

/-- The width the trajectory needs, per unit of 1 + R. -/
def smallConst (φ d : ℝ → ℝ) (T : ℕ) : ℝ := max widthFloor ((window φ d) * (2 ^ T - 1) / driftTol)

/-- The per-step error constant, per unit of |r_s| (1 + R)/√n. -/
def errConst (φ d : ℝ → ℝ) (T : ℕ) : ℝ := (window φ d) ^ 2 * 2 ^ (T - 1) * expConst
  + (window φ d) * (T - 1 : ℕ) * ((window φ d) * 2 ^ (T - 1) * kerConst + opC ^ 2 * vC ^ 2 / widthFloor)

/-- Drift of the size bounds after s steps, Σ_{k<s} window R 2^k / √n. -/
def sizeDrift (φ d : ℝ → ℝ) (R : ℝ) (n s : ℕ) : ℝ := (window φ d) * R * (2 ^ s - 1) / √n

lemma vC_pos : 0 < vC := by
  unfold vC driftTol
  positivity

lemma widthFloor_pos : 0 < widthFloor := by
  unfold widthFloor
  norm_num

variable {n : ℕ}

/-- The consequences of the smallness condition. -/
lemma small_le {T : ℕ} {R : ℝ} (hR : 0 ≤ R) (hsmall : smallConst φ d T * (1 + R) ≤ √n) :
    widthFloor ≤ √n ∧ sizeDrift φ d R n T ≤ driftTol := by
  have hτ : (0 : ℝ) < driftTol := by unfold driftTol; norm_num
  have h1 : widthFloor ≤ smallConst φ d T := le_max_left _ _
  have h2 : (window φ d) * (2 ^ T - 1) ≤ smallConst φ d T * driftTol := (div_le_iff₀ hτ).1 (le_max_right _ _)
  have hS := widthFloor_pos.trans_le h1
  have hW : widthFloor ≤ √n := by nlinarith
  refine ⟨hW, ?_⟩
  rw [sizeDrift, div_le_iff₀ (widthFloor_pos.trans_le hW)]
  nlinarith [mul_le_mul_of_nonneg_left h2 hR]

lemma sq_widthFloor_le (hW : widthFloor ≤ √n) : widthFloor ^ 2 ≤ n :=
  (pow_le_pow_left₀ widthFloor_pos.le hW 2).trans_eq (Real.sq_sqrt (Nat.cast_nonneg n))

lemma expConst_le (hW : widthFloor ≤ √n) :
    expLead vC vC + (expP2 opC vC + expP3 opC vC / √n) / n ≤ expConst := by
  have h2 : 0 ≤ expP2 opC vC := by unfold expP2 opC vC driftTol; positivity
  have h3 : 0 ≤ expP3 opC vC := by unfold expP3 opC vC driftTol; positivity
  have h := div_le_div₀ (add_nonneg h2 (div_nonneg h3 widthFloor_pos.le))
    (add_le_add le_rfl (div_le_div_of_nonneg_left h3 widthFloor_pos hW)) (pow_pos widthFloor_pos 2)
    (sq_widthFloor_le hW)
  unfold expConst
  linarith

lemma kerConst_le (hW : widthFloor ≤ √n) : kerLead vC vC + kerHi opC vC vC / n ≤ kerConst := by
  have h : 0 ≤ kerHi opC vC vC := by unfold kerHi opC vC driftTol; positivity
  have := div_le_div_of_nonneg_left h (pow_pos widthFloor_pos 2) (sq_widthFloor_le hW)
  unfold kerConst
  linarith

lemma sizeDrift_nonneg (hφ : Regular φ d) {R : ℝ} (hR : 0 ≤ R) (s : ℕ) : 0 ≤ sizeDrift φ d R n s := by
  have : (1 : ℝ) ≤ 2 ^ s := one_le_pow₀ one_le_two
  exact div_nonneg (mul_nonneg (mul_nonneg (window_pos hφ).le hR) (by linarith)) (Real.sqrt_nonneg _)

lemma sizeDrift_mono (hφ : Regular φ d) {R : ℝ} (hR : 0 ≤ R) {s T : ℕ} (hs : s ≤ T) : sizeDrift φ d R n s ≤ sizeDrift φ d R n T := by
  have := pow_le_pow_right₀ (one_le_two (α := ℝ)) hs
  have := window_pos hφ
  unfold sizeDrift
  gcongr

lemma sizeDrift_succ (R : ℝ) (s : ℕ) :
    sizeDrift φ d R n (s + 1) = sizeDrift φ d R n s + (window φ d) * R * 2 ^ s / √n := by
  unfold sizeDrift
  ring

/-- The size bounds of horizon T from those after s ≤ T steps. -/
lemma boundsC (hφ : Regular φ d) {θ : Par n} {R : ℝ} {s T : ℕ} (hR : 0 ≤ R) (hsmall : smallConst φ d T * (1 + R) ≤ √n)
    (hs : s ≤ T) (hb : Bounds θ (8 + vC * sizeDrift φ d R n s) (√2 + sizeDrift φ d R n s) (√2 + sizeDrift φ d R n s)) :
    Bounds θ opC vC vC := by
  have hd := (sizeDrift_mono hφ hR hs).trans (small_le hR hsmall).2
  exact hb.mono (add_le_add le_rfl (mul_le_mul_of_nonneg_left hd vC_pos.le)) (add_le_add le_rfl hd)
    (add_le_add le_rfl hd)

lemma disp_zero (θ : Par n) : disp φ d 0 θ = θ := by
  cases θ
  simp [disp]

theorem resid_succ_of_eq_zero (y η : ℝ) (s : ℕ) (θ : Par n) (h : resid φ d y η s θ = 0) :
    resid φ d y η (s + 1) θ = 0 := by
  rw [resid] at h ⊢
  rw [Function.iterate_succ_apply', step, h, mul_zero, disp_zero, h]

lemma n_mul_abs_le (hn : 0 < n) {κ : ℝ} (hκ : 0 ≤ κ) (r : ℝ) : (n : ℝ) * |κ / n * r| ≤ κ * |r| := by
  rw [abs_mul, abs_div, abs_of_nonneg hκ, Nat.abs_cast]
  exact le_of_eq (by field_simp)

/-- One step against the frozen kernel of the current point. -/
lemma abs_out_step_sub_le (hφ : Regular φ d) {θ : Par n} {α ν μ κ : ℝ} (hn : 0 < n) (hκ : 0 ≤ κ) (hb : Bounds θ α ν μ) (y : ℝ) :
    |out φ (step φ d y (κ / n) θ) - y - (out φ θ - y) * (1 - κ * kernel φ d θ / n)|
      ≤ (κ * |out φ θ - y|) ^ 2 * (expLead ν μ + (expP2 α ν + expP3 α ν / √n) / n) / √n := by
  convert abs_out_disp_sub_le hφ hb hn (n_mul_abs_le hn hκ _) using 2
  rw [step]
  field_simp
  ring

/-- The invariants of the trajectory at step s (horizon T). -/
structure Inv (φ d : ℝ → ℝ) (y κ R : ℝ) (T : ℕ) (θ : Par n) (s : ℕ) : Prop where
  bounds : Bounds ((step φ d y (κ / n))^[s] θ) (8 + vC * sizeDrift φ d R n s) (√2 + sizeDrift φ d R n s)
    (√2 + sizeDrift φ d R n s)
  resid_bd : |resid φ d y (κ / n) s θ| ≤ R * 2 ^ s
  drift : |kernel φ d ((step φ d y (κ / n))^[s] θ) - kernel φ d θ|
    ≤ s * ((window φ d) * 2 ^ (T - 1) * (1 + R) * √n * kerConst + opC ^ 2 * vC ^ 2)

section Trajectory

variable {y κ R : ℝ} {T : ℕ} {θ : Par n}

/-- The step size in units of 1/n. -/
lemma Inv.step_le (hφ : Regular φ d) {s : ℕ} (h : Inv φ d y κ R T θ s) (hκ : κ ∈ Set.Icc 0 (window φ d)) :
    κ * |resid φ d y (κ / n) s θ| ≤ (window φ d) * R * 2 ^ s :=
  (mul_le_mul hκ.2 h.resid_bd (abs_nonneg _) (window_pos hφ).le).trans_eq (by ring)

lemma Inv.step_le_horizon (hφ : Regular φ d) {s : ℕ} (h : Inv φ d y κ R T θ s) (hR : 0 ≤ R) (hκ : κ ∈ Set.Icc 0 (window φ d)) (hs : s < T) :
    κ * |resid φ d y (κ / n) s θ| ≤ (window φ d) * 2 ^ (T - 1) * (1 + R) := by
  have h2 : (2 : ℝ) ^ s ≤ 2 ^ (T - 1) := pow_le_pow_right₀ one_le_two (by omega)
  have hB := window_pos hφ
  calc κ * |resid φ d y (κ / n) s θ| ≤ (window φ d) * R * 2 ^ s := h.step_le hφ hκ
    _ ≤ (window φ d) * R * 2 ^ (T - 1) := mul_le_mul_of_nonneg_left h2 (mul_nonneg hB.le hR)
    _ ≤ (window φ d) * 2 ^ (T - 1) * (1 + R) := by nlinarith [mul_nonneg hB.le (pow_nonneg zero_le_two (T - 1))]

lemma inv_zero (hA : Stab.OpNormLe θ.A 8) (hv : ∑ i, θ.v i ^ 2 ≤ 2)
    (hv4 : (n : ℝ) * ∑ i, θ.v i ^ 4 ≤ 4) (hr : |out φ θ - y| ≤ R) : Inv φ d y κ R T θ 0 where
  bounds := by
    have h2 : √(2 : ℝ) ^ 2 = 2 := Real.sq_sqrt zero_le_two
    simp only [sizeDrift, pow_zero, sub_self, mul_zero, zero_div, add_zero, Function.iterate_zero, id]
    exact ⟨by norm_num, by positivity, by positivity, hA, by rw [h2]; exact hv,
      by rw [show (4 : ℕ) = 2 * 2 from rfl, pow_mul, h2]; linarith⟩
  resid_bd := by simpa [resid] using hr
  drift := by simp

/-- The per-step linearisation, from the invariants at step s. -/
lemma Inv.step_bound (hφ : Regular φ d) (hn : 0 < n) (hR : 0 ≤ R) (hκ : κ ∈ Set.Icc 0 (window φ d))
    (hsmall : smallConst φ d T * (1 + R) ≤ √n) {s : ℕ} (hs : s < T) (h : Inv φ d y κ R T θ s) :
    |resid φ d y (κ / n) (s + 1) θ - resid φ d y (κ / n) s θ * (1 - κ * kernel φ d θ / n)|
      ≤ |resid φ d y (κ / n) s θ| * (errConst φ d T * (1 + R) / √n) := by
  have hW := (small_le hR hsmall).1
  have hσ := h.step_le_horizon hφ hR hκ hs
  have hcore := abs_out_step_sub_le hφ hn hκ.1 (boundsC hφ hR hsmall hs.le h.bounds) y
  set θs := (step φ d y (κ / n))^[s] θ
  set r := resid φ d y (κ / n) s θ
  have hrr : out φ θs - y = r := rfl
  rw [hrr] at hcore
  have hres : resid φ d y (κ / n) (s + 1) θ = out φ (step φ d y (κ / n) θs) - y := by
    rw [resid, Function.iterate_succ_apply']
  have hB := window_pos hφ
  have hr0 := widthFloor_pos.trans_le hW
  have hσ0 : 0 ≤ κ * |r| := mul_nonneg hκ.1 (abs_nonneg _)
  have hE0 : 0 ≤ expConst := by
    unfold expConst expLead expP2 expP3 opC vC driftTol widthFloor
    positivity
  have hK0 : 0 ≤ kerConst := by
    unfold kerConst kerLead kerHi opC vC driftTol widthFloor
    positivity
  have hY0 : 0 ≤ opC ^ 2 * vC ^ 2 := by positivity
  -- the expansion error at the current point
  have hE : (κ * |r|) ^ 2 * (expLead vC vC + (expP2 opC vC + expP3 opC vC / √n) / n) / √n
      ≤ |r| * ((window φ d) * ((window φ d) * 2 ^ (T - 1) * (1 + R)) * expConst / √n) := by
    calc _ ≤ (κ * |r|) ^ 2 * expConst / √n :=
          div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left (expConst_le hW) (sq_nonneg _)) hr0.le
      _ = |r| * (κ * (κ * |r|) * expConst / √n) := by ring
      _ ≤ _ := mul_le_mul_of_nonneg_left (div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_right
          (mul_le_mul hκ.2 hσ hσ0 hB.le) hE0) hr0.le) (abs_nonneg _)
  -- the kernel drift since initialisation
  have hD : |r * κ * (kernel φ d θ - kernel φ d θs) / n| ≤ |r| * ((window φ d) * (T - 1 : ℕ)
      * ((window φ d) * 2 ^ (T - 1) * (1 + R) * kerConst + opC ^ 2 * vC ^ 2 * (1 + R) / widthFloor) / √n) := by
    have hs1 : (s : ℝ) ≤ (T - 1 : ℕ) := by exact_mod_cast (by omega : s ≤ T - 1)
    have hT0 : (0 : ℝ) ≤ (T - 1 : ℕ) := Nat.cast_nonneg _
    have hZ : 0 ≤ (window φ d) * 2 ^ (T - 1) * (1 + R) * √n * kerConst + opC ^ 2 * vC ^ 2 := by positivity
    have h1 : κ * |kernel φ d θs - kernel φ d θ| ≤ (window φ d) * ((T - 1 : ℕ)
        * ((window φ d) * 2 ^ (T - 1) * (1 + R) * √n * kerConst + opC ^ 2 * vC ^ 2)) :=
      mul_le_mul hκ.2 (h.drift.trans (mul_le_mul_of_nonneg_right hs1 hZ)) (abs_nonneg _) hB.le
    have hn' : (n : ℝ) = √n * √n := (Real.mul_self_sqrt (Nat.cast_nonneg n)).symm
    have hnW : widthFloor * √n ≤ n := by nlinarith [mul_le_mul_of_nonneg_right hW hr0.le]
    set rt := √(n : ℝ)
    have hY : opC ^ 2 * vC ^ 2 / n ≤ opC ^ 2 * vC ^ 2 * (1 + R) / widthFloor / rt := by
      rw [div_div, div_le_div_iff₀ (Nat.cast_pos.2 hn) (mul_pos widthFloor_pos hr0)]
      nlinarith [mul_le_mul_of_nonneg_left hnW hY0, mul_nonneg hY0 (Nat.cast_nonneg n : (0 : ℝ) ≤ n)]
    have e : (window φ d) * ((T - 1 : ℕ) * ((window φ d) * 2 ^ (T - 1) * (1 + R) * rt * kerConst + opC ^ 2 * vC ^ 2)) / n
        = (window φ d) * (T - 1 : ℕ) * ((window φ d) * 2 ^ (T - 1) * (1 + R) * kerConst / rt + opC ^ 2 * vC ^ 2 / n) := by
      rw [hn']
      field_simp
    have hfin : (window φ d) * 2 ^ (T - 1) * (1 + R) * kerConst / rt + opC ^ 2 * vC ^ 2 / n
        ≤ ((window φ d) * 2 ^ (T - 1) * (1 + R) * kerConst + opC ^ 2 * vC ^ 2 * (1 + R) / widthFloor) / rt := by
      rw [add_div]
      exact add_le_add le_rfl hY
    rw [abs_div, abs_mul, abs_mul, abs_of_nonneg hκ.1, Nat.abs_cast, abs_sub_comm, mul_assoc, mul_div_assoc]
    refine mul_le_mul_of_nonneg_left ((div_le_div_of_nonneg_right h1 (Nat.cast_nonneg n)).trans ?_) (abs_nonneg _)
    rw [e]
    exact (mul_le_mul_of_nonneg_left hfin (mul_nonneg hB.le hT0)).trans_eq (by ring)
  have e : out φ (step φ d y (κ / n) θs) - y - r * (1 - κ * kernel φ d θ / n)
      = (out φ (step φ d y (κ / n) θs) - y - r * (1 - κ * kernel φ d θs / n)) + r * κ * (kernel φ d θ - kernel φ d θs) / n := by
    ring
  rw [hres, e]
  refine (abs_add_le _ _).trans ((add_le_add (hcore.trans hE) hD).trans_eq ?_)
  unfold errConst
  ring

lemma inv_succ (hφ : Regular φ d) (hn : 0 < n) (hR : 0 ≤ R) (hκ : κ ∈ Set.Icc 0 (window φ d)) (hker : |kernel φ d θ / n - (K φ d)| ≤ (K φ d) / 4)
    (hsmall : smallConst φ d T * (1 + R) ≤ √n) (herr : errConst φ d T * (1 + R) / √n ≤ 1 / 2) {s : ℕ} (hs : s < T)
    (h : Inv φ d y κ R T θ s) : Inv φ d y κ R T θ (s + 1) := by
  have hstep := h.step_bound hφ hn hR hκ hsmall hs
  have hW := (small_le hR hsmall).1
  have hd := (sizeDrift_mono hφ hR hs.le).trans (small_le hR hsmall).2
  have hd0 := sizeDrift_nonneg hφ (n := n) hR s
  have hσ := h.step_le hφ hκ
  have hσT := h.step_le_horizon hφ hR hκ hs
  set θs := (step φ d y (κ / n))^[s] θ
  set r := resid φ d y (κ / n) s θ
  have hr0 := widthFloor_pos.trans_le hW
  have ht := n_mul_abs_le hn hκ.1 r
  have hnext : (step φ d y (κ / n))^[s + 1] θ = disp φ d (κ / n * r) θs := by
    rw [Function.iterate_succ_apply', step]
    rfl
  have hb' : Bounds (disp φ d (κ / n * r) θs) (8 + vC * sizeDrift φ d R n (s + 1)) (√2 + sizeDrift φ d R n (s + 1))
      (√2 + sizeDrift φ d R n (s + 1)) := by
    have hinc : κ * |r| / √n ≤ (window φ d) * R * 2 ^ s / √n := div_le_div_of_nonneg_right hσ hr0.le
    have hv : √2 + sizeDrift φ d R n s ≤ vC := by unfold vC; linarith
    have hα : κ * |r| * (√2 + sizeDrift φ d R n s) / √n ≤ vC * ((window φ d) * R * 2 ^ s / √n) := by
      rw [mul_div_right_comm, mul_comm vC]
      exact mul_le_mul hinc hv (by positivity)
        (div_nonneg (mul_nonneg (mul_nonneg (window_pos hφ).le hR) (by positivity)) hr0.le)
    rw [sizeDrift_succ]
    refine (h.bounds.disp hφ hn ht).mono ?_ ?_ ?_ <;> linarith
  refine ⟨hnext ▸ hb', ?_, ?_⟩
  · have hres : resid φ d y (κ / n) (s + 1) θ = out φ (step φ d y (κ / n) θs) - y := by
      rw [resid, Function.iterate_succ_apply']
    have hk0 : 0 ≤ κ * (kernel φ d θ / n) := mul_nonneg hκ.1 (div_nonneg (kernel_nonneg (φ := φ) (d := d) θ) (Nat.cast_nonneg n))
    have hk1 : κ * (kernel φ d θ / n) ≤ 5 / 2 := by
      have := mul_le_mul hκ.2 (show kernel φ d θ / n ≤ (K φ d) + (K φ d) / 4 by linarith [(abs_le.1 hker).2])
        (div_nonneg (kernel_nonneg (φ := φ) (d := d) θ) (Nat.cast_nonneg n)) (window_pos hφ).le
      have e : (window φ d) * ((K φ d) + (K φ d) / 4) = 5 / 2 := by
        unfold window
        field_simp [(K_pos hφ).ne']
        ring
      linarith
    have hfac : |1 - κ * kernel φ d θ / n| ≤ 3 / 2 := by
      rw [mul_div_assoc, abs_le]
      constructor <;> linarith
    have herr' := mul_le_mul_of_nonneg_left herr (abs_nonneg r)
    have hlin := abs_sub_abs_le_abs_sub (resid φ d y (κ / n) (s + 1) θ) (r * (1 - κ * kernel φ d θ / n))
    rw [abs_mul] at hlin
    have := mul_le_mul_of_nonneg_left hfac (abs_nonneg r)
    rw [pow_succ]
    nlinarith [h.resid_bd]
  · rw [hnext]
    have hk := abs_kernel_disp_sub_le hφ (boundsC hφ hR hsmall hs.le h.bounds) (boundsC hφ hR hsmall hs hb') hn ht
    have hK := kerConst_le hW
    have hKl : 0 ≤ kerLead vC vC + kerHi opC vC vC / n := by
      unfold kerLead kerHi opC vC driftTol
      positivity
    have hstepK : κ * |r| * √n * (kerLead vC vC + kerHi opC vC vC / n)
        ≤ (window φ d) * 2 ^ (T - 1) * (1 + R) * √n * kerConst :=
      mul_le_mul (mul_le_mul_of_nonneg_right hσT hr0.le) hK hKl (by have := window_pos hφ; positivity)
    calc |kernel φ d (disp φ d (κ / n * r) θs) - kernel φ d θ|
        ≤ |kernel φ d (disp φ d (κ / n * r) θs) - kernel φ d θs| + |kernel φ d θs - kernel φ d θ| := abs_sub_le _ _ _
      _ ≤ ((window φ d) * 2 ^ (T - 1) * (1 + R) * √n * kerConst + opC ^ 2 * vC ^ 2)
          + s * ((window φ d) * 2 ^ (T - 1) * (1 + R) * √n * kerConst + opC ^ 2 * vC ^ 2) :=
          add_le_add (hk.trans (by linarith)) h.drift
      _ = ((s + 1 : ℕ) : ℝ) * ((window φ d) * 2 ^ (T - 1) * (1 + R) * √n * kerConst + opC ^ 2 * vC ^ 2) := by
          push_cast
          ring

lemma inv_of_le (hφ : Regular φ d) (hn : 0 < n) (hR : 0 ≤ R) (hκ : κ ∈ Set.Icc 0 (window φ d)) (hker : |kernel φ d θ / n - (K φ d)| ≤ (K φ d) / 4)
    (hsmall : smallConst φ d T * (1 + R) ≤ √n) (herr : errConst φ d T * (1 + R) / √n ≤ 1 / 2)
    (hA : Stab.OpNormLe θ.A 8) (hv : ∑ i, θ.v i ^ 2 ≤ 2) (hv4 : (n : ℝ) * ∑ i, θ.v i ^ 4 ≤ 4)
    (hr : |out φ θ - y| ≤ R) : ∀ s ≤ T, Inv φ d y κ R T θ s
  | 0, _ => inv_zero hA hv hv4 hr
  | s + 1, hs => inv_succ hφ hn hR hκ hker hsmall herr hs
      (inv_of_le hφ hn hR hκ hker hsmall herr hA hv hv4 hr s (by omega))

end Trajectory

/-- **Per-step linearisation.** Each of the first T steps at η = κ/n follows the frozen-kernel recursion
    r ↦ r (1 − κ Θ₀/n) up to |r_s| errConst T (1 + R)/√n. -/
theorem resid_step_bound (hφ : Regular φ d) (hn : 0 < n) (y : ℝ) (T : ℕ) {R κ : ℝ} (hR : 0 ≤ R) (θ : Par n)
    (hA : Stab.OpNormLe θ.A 8) (hv : ∑ i, θ.v i ^ 2 ≤ 2) (hv4 : (n : ℝ) * ∑ i, θ.v i ^ 4 ≤ 4)
    (hker : |kernel φ d θ / n - (K φ d)| ≤ (K φ d) / 4) (hr : |out φ θ - y| ≤ R) (hsmall : smallConst φ d T * (1 + R) ≤ Real.sqrt n)
    (herr : errConst φ d T * (1 + R) / Real.sqrt n ≤ 1 / 2) (hκ : κ ∈ Set.Icc 0 (window φ d)) {s : ℕ} (hs : s < T) :
    |resid φ d y (κ / n) (s + 1) θ - resid φ d y (κ / n) s θ * (1 - κ * kernel φ d θ / n)|
      ≤ |resid φ d y (κ / n) s θ| * (errConst φ d T * (1 + R) / Real.sqrt n) :=
  (inv_of_le hφ hn hR hκ hker hsmall herr hA hv hv4 hr s hs.le).step_bound hφ hn hR hκ hsmall hs

#print axioms resid_step_bound

end TensorEngine.LearningRateTransfer.SPNet
