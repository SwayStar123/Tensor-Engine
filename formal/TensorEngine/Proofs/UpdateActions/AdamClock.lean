/- Adam's and AdEMAMix's step bounds along moving β clocks (claims `adam_clock_bound`, `ademamix_slow_moment`; pro
   answer P45, reconciled). The executed step with per-step betas (`calculus.Elementwise.execute`, bias corrections by
   the products of the betas, `calculus._bias_correction`) obeys |step| ≤ √C whenever every step's pair satisfies the
   local criterion (1 - β₁)² ≤ C (1 - β₂)(1 - β₁²/β₂) (`abs_adamDirS_le`), with no regularity of the schedule. Every
   fixed-beta, clock and box bound below is that criterion at a constant or clocked schedule; their sharpness and the
   refutations come from the exact Cauchy-Schwarz constant `adamCS`, attained (`adamDir_extremal`). -/
import Mathlib.Analysis.SpecificLimits.Basic
import TensorEngine.Proofs.UpdateActions.AdamSharp

set_option linter.unusedSimpArgs false

open Filter Topology

namespace TensorEngine.Rules.Actions

/-! ### The scheduled step and the local criterion -/

/-- The first-moment EMA with per-step betas, m_{t+1} = a_t m_t + (1 - a_t) g_t. -/
def mom1s (a g : ℕ → ℝ) : ℕ → ℝ
  | 0 => 0
  | t + 1 => a t * mom1s a g t + (1 - a t) * g t

/-- The second-moment EMA with per-step betas, v_{t+1} = b_t v_t + (1 - b_t) g_t². -/
def mom2s (b g : ℕ → ℝ) : ℕ → ℝ
  | 0 => 0
  | t + 1 => b t * mom2s b g t + (1 - b t) * g t ^ 2

/-- Adam's executed step after t updates with per-step betas a_i, b_i, each moment corrected by 1 minus the product of
    its betas (`_bias_correction`). -/
noncomputable def adamDirS (a b : ℕ → ℝ) (ε : ℝ) (g : ℕ → ℝ) (t : ℕ) : ℝ :=
  mom1s a g t / (1 - ∏ i ∈ Finset.range t, a i) /
    (Real.sqrt (mom2s b g t / (1 - ∏ i ∈ Finset.range t, b i)) + ε)

/-- The weight of g_k in a scheduled EMA after t updates: (1 - a_k) ∏_{k<l<t} a_l. -/
def emaW (a : ℕ → ℝ) (t k : ℕ) : ℝ := (1 - a k) * ∏ l ∈ Finset.Ico (k + 1) t, a l

theorem emaW_succ_of_lt (a : ℕ → ℝ) {t k : ℕ} (hk : k < t) : emaW a (t + 1) k = emaW a t k * a t := by
  unfold emaW
  rw [Finset.prod_Ico_succ_top (by omega : k + 1 ≤ t)]
  ring

theorem emaW_succ_self (a : ℕ → ℝ) (t : ℕ) : emaW a (t + 1) t = 1 - a t := by
  simp [emaW]

theorem mom1s_eq (a g : ℕ → ℝ) (t : ℕ) : mom1s a g t = ∑ k ∈ Finset.range t, emaW a t k * g k := by
  induction t with
  | zero => simp [mom1s]
  | succ t ih =>
    rw [mom1s, ih, Finset.sum_range_succ, emaW_succ_self, Finset.mul_sum]
    congr 1
    refine Finset.sum_congr rfl fun k hk => ?_
    rw [emaW_succ_of_lt a (Finset.mem_range.1 hk)]
    ring

theorem mom2s_eq (b g : ℕ → ℝ) (t : ℕ) : mom2s b g t = ∑ k ∈ Finset.range t, emaW b t k * g k ^ 2 := by
  induction t with
  | zero => simp [mom2s]
  | succ t ih =>
    rw [mom2s, ih, Finset.sum_range_succ, emaW_succ_self, Finset.mul_sum]
    congr 1
    refine Finset.sum_congr rfl fun k hk => ?_
    rw [emaW_succ_of_lt b (Finset.mem_range.1 hk)]
    ring

theorem emaW_pos {b : ℕ → ℝ} {t k : ℕ} (hk : k < t) (hb0 : ∀ i < t, 0 < b i) (hb1 : ∀ i < t, b i < 1) :
    0 < emaW b t k :=
  mul_pos (sub_pos.2 (hb1 k hk)) (Finset.prod_pos fun l hl => hb0 l (Finset.mem_Ico.1 hl).2)

theorem prod_range_lt_one {a : ℕ → ℝ} {t : ℕ} (ht : 1 ≤ t) (h0 : ∀ i < t, 0 ≤ a i) (h1 : ∀ i < t, a i < 1) :
    ∏ i ∈ Finset.range t, a i < 1 := by
  have hle : ∀ s ≤ t, 0 ≤ ∏ i ∈ Finset.range s, a i ∧ ∏ i ∈ Finset.range s, a i ≤ 1 := by
    intro s hs
    induction s with
    | zero => simp
    | succ s ih =>
      obtain ⟨p0, p1⟩ := ih (by omega)
      rw [Finset.prod_range_succ]
      exact ⟨mul_nonneg p0 (h0 s (by omega)), by nlinarith [h0 s (by omega), h1 s (by omega)]⟩
  obtain ⟨s, rfl⟩ : ∃ s, t = s + 1 := ⟨t - 1, by omega⟩
  rw [Finset.prod_range_succ]
  obtain ⟨p0, p1⟩ := hle s (by omega)
  nlinarith [h0 s (by omega), h1 s (by omega)]

/-- Cauchy-Schwarz with positive weights u: |Σ w g| ≤ √(Σ w²/u) √(Σ u g²). -/
theorem abs_sum_le_cs {s : Finset ℕ} {w u : ℕ → ℝ} (g : ℕ → ℝ) (hu : ∀ k ∈ s, 0 < u k) :
    |∑ k ∈ s, w k * g k| ≤ Real.sqrt (∑ k ∈ s, w k ^ 2 / u k) * Real.sqrt (∑ k ∈ s, u k * g k ^ 2) := by
  rw [← Real.sqrt_mul (Finset.sum_nonneg fun k hk => div_nonneg (sq_nonneg _) (hu k hk).le)]
  refine Real.abs_le_sqrt ?_
  have h := Finset.sum_mul_sq_le_sq_mul_sq s (fun k => w k / Real.sqrt (u k)) (fun k => Real.sqrt (u k) * g k)
  have e1 : ∀ k ∈ s, w k / Real.sqrt (u k) * (Real.sqrt (u k) * g k) = w k * g k := fun k hk => by
    have : Real.sqrt (u k) ≠ 0 := (Real.sqrt_pos.2 (hu k hk)).ne'
    field_simp
  have e2 : ∀ k ∈ s, (w k / Real.sqrt (u k)) ^ 2 = w k ^ 2 / u k := fun k hk => by
    rw [div_pow, Real.sq_sqrt (hu k hk).le]
  have e3 : ∀ k ∈ s, (Real.sqrt (u k) * g k) ^ 2 = u k * g k ^ 2 := fun k hk => by
    rw [mul_pow, Real.sq_sqrt (hu k hk).le]
  rwa [Finset.sum_congr rfl e1, Finset.sum_congr rfl e2, Finset.sum_congr rfl e3] at h

/-- Under the local criterion at every step, Σ_k w_k²/u_k ≤ C (1 - ∏ a_i²/b_i): each step multiplies the sum by
    a_t²/b_t and adds (1 - a_t)²/(1 - b_t) ≤ C (1 - a_t²/b_t). -/
theorem sum_emaW_ratio_le {a b : ℕ → ℝ} {C : ℝ} {t : ℕ} (hb0 : ∀ i < t, 0 < b i) (hb1 : ∀ i < t, b i < 1)
    (hC : ∀ i < t, (1 - a i) ^ 2 ≤ C * ((1 - b i) * (1 - a i ^ 2 / b i))) :
    ∑ k ∈ Finset.range t, emaW a t k ^ 2 / emaW b t k ≤ C * (1 - ∏ i ∈ Finset.range t, (a i ^ 2 / b i)) := by
  induction t with
  | zero => simp
  | succ t ih =>
    have hb0' := hb0 t (by omega)
    have hb1' := hb1 t (by omega)
    have ih' := ih (fun i hi => hb0 i (by omega)) (fun i hi => hb1 i (by omega)) (fun i hi => hC i (by omega))
    have hr : 0 ≤ a t ^ 2 / b t := div_nonneg (sq_nonneg _) hb0'.le
    have hstep : (1 - a t) ^ 2 / (1 - b t) ≤ C * (1 - a t ^ 2 / b t) := by
      rw [div_le_iff₀ (sub_pos.2 hb1')]
      nlinarith [hC t (by omega)]
    rw [Finset.sum_range_succ, emaW_succ_self, emaW_succ_self, Finset.prod_range_succ]
    have hsum : ∑ k ∈ Finset.range t, emaW a (t + 1) k ^ 2 / emaW b (t + 1) k
        = a t ^ 2 / b t * ∑ k ∈ Finset.range t, emaW a t k ^ 2 / emaW b t k := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun k hk => ?_
      rw [emaW_succ_of_lt a (Finset.mem_range.1 hk), emaW_succ_of_lt b (Finset.mem_range.1 hk)]
      ring
    rw [hsum]
    nlinarith [mul_le_mul_of_nonneg_left ih' hr]

/-- **The local criterion bounds the scheduled step** (pro answer P45, R4): if every step's betas satisfy
    (1 - a_i)² ≤ C (1 - b_i)(1 - a_i²/b_i), then |step| ≤ √C at count t, for every gradient sequence and ε ≥ 0, with no
    monotonicity or slow variation of the schedule. -/
theorem abs_adamDirS_le {a b : ℕ → ℝ} {C ε : ℝ} (hC0 : 0 ≤ C) (hε : 0 ≤ ε) {t : ℕ} (ht : 1 ≤ t)
    (ha0 : ∀ i < t, 0 ≤ a i) (ha1 : ∀ i < t, a i < 1) (hb0 : ∀ i < t, 0 < b i) (hb1 : ∀ i < t, b i < 1)
    (hC : ∀ i < t, (1 - a i) ^ 2 ≤ C * ((1 - b i) * (1 - a i ^ 2 / b i))) (g : ℕ → ℝ) :
    |adamDirS a b ε g t| ≤ Real.sqrt C := by
  set P := ∏ i ∈ Finset.range t, a i with hP
  set Q := ∏ i ∈ Finset.range t, b i with hQ
  have hP0 : 0 ≤ P := Finset.prod_nonneg fun i hi => ha0 i (Finset.mem_range.1 hi)
  have hP1 : P < 1 := prod_range_lt_one ht ha0 ha1
  have hQ0 : 0 < Q := Finset.prod_pos fun i hi => hb0 i (Finset.mem_range.1 hi)
  have hQ1 : Q < 1 := prod_range_lt_one ht (fun i hi => (hb0 i hi).le) hb1
  have hu : ∀ k ∈ Finset.range t, 0 < emaW b t k := fun k hk => emaW_pos (Finset.mem_range.1 hk) hb0 hb1
  set T := ∑ k ∈ Finset.range t, emaW a t k ^ 2 / emaW b t k with hT
  have hT0 : 0 ≤ T := Finset.sum_nonneg fun k hk => div_nonneg (sq_nonneg _) (hu k hk).le
  have hR : ∏ i ∈ Finset.range t, (a i ^ 2 / b i) = P ^ 2 / Q := by
    rw [Finset.prod_div_distrib, Finset.prod_pow]
  have hTC : T ≤ C * (1 - P ^ 2 / Q) := by
    have := sum_emaW_ratio_le (a := a) hb0 hb1 hC
    rwa [hR] at this
  -- (1 - P²/Q)(1 - Q) = (1 - P)² - (Q - P)²/Q ≤ (1 - P)²
  have hTQ : T * (1 - Q) ≤ C * (1 - P) ^ 2 := by
    have hid : (1 - P ^ 2 / Q) * (1 - Q) = (1 - P) ^ 2 - (Q - P) ^ 2 / Q := by
      field_simp
      ring
    have hq : 0 ≤ (Q - P) ^ 2 / Q := div_nonneg (sq_nonneg _) hQ0.le
    calc T * (1 - Q) ≤ C * (1 - P ^ 2 / Q) * (1 - Q) := mul_le_mul_of_nonneg_right hTC (by linarith)
      _ = C * ((1 - P) ^ 2 - (Q - P) ^ 2 / Q) := by rw [mul_assoc, hid]
      _ ≤ C * (1 - P) ^ 2 := mul_le_mul_of_nonneg_left (by linarith) hC0
  have h1P : 0 < 1 - P := by linarith
  have h1Q : 0 < 1 - Q := by linarith
  have hsQ : 0 < Real.sqrt (1 - Q) := Real.sqrt_pos.2 h1Q
  have hkey : Real.sqrt T * Real.sqrt (1 - Q) ≤ Real.sqrt C * (1 - P) := by
    rw [← Real.sqrt_mul hT0, ← Real.sqrt_sq h1P.le, ← Real.sqrt_mul hC0]
    exact Real.sqrt_le_sqrt hTQ
  have hT' : Real.sqrt T ≤ Real.sqrt C * (1 - P) / Real.sqrt (1 - Q) := by
    rw [le_div_iff₀ hsQ]
    exact hkey
  set V := ∑ k ∈ Finset.range t, emaW b t k * g k ^ 2 with hV
  have hV0 : 0 ≤ V := Finset.sum_nonneg fun k hk => mul_nonneg (hu k hk).le (sq_nonneg _)
  have hm : |mom1s a g t / (1 - P)| ≤ Real.sqrt C * Real.sqrt (V / (1 - Q)) := by
    rw [abs_div, abs_of_pos h1P, div_le_iff₀ h1P, Real.sqrt_div' _ h1Q.le, mom1s_eq]
    calc |∑ k ∈ Finset.range t, emaW a t k * g k| ≤ Real.sqrt T * Real.sqrt V := abs_sum_le_cs g hu
      _ ≤ Real.sqrt C * (1 - P) / Real.sqrt (1 - Q) * Real.sqrt V :=
          mul_le_mul_of_nonneg_right hT' (Real.sqrt_nonneg _)
      _ = Real.sqrt C * (Real.sqrt V / Real.sqrt (1 - Q)) * (1 - P) := by ring
  unfold adamDirS
  rw [← hP, ← hQ, mom2s_eq, ← hV]
  by_cases hd : Real.sqrt (V / (1 - Q)) + ε = 0
  · rw [hd, div_zero, abs_zero]
    exact Real.sqrt_nonneg _
  · have hd0 : 0 < Real.sqrt (V / (1 - Q)) + ε :=
      lt_of_le_of_ne (add_nonneg (Real.sqrt_nonneg _) hε) (Ne.symm hd)
    rw [abs_div, abs_of_pos hd0, div_le_iff₀ hd0]
    nlinarith [mul_nonneg (Real.sqrt_nonneg C) hε]

/-- The scheduled step depends on the betas of the first t updates only; on a constant stretch it is Adam's. -/
theorem adamDirS_eq_adamDir {a b : ℕ → ℝ} {a' b' ε : ℝ} (g : ℕ → ℝ) {t : ℕ} (ha : ∀ i < t, a i = a')
    (hb : ∀ i < t, b i = b') : adamDirS a b ε g t = adamDir a' b' ε g t := by
  have h1 : ∀ s ≤ t, mom1s a g s = mom1 a' g s := by
    intro s hs
    induction s with
    | zero => rfl
    | succ s ih => rw [mom1s, mom1, ih (by omega), ha s (by omega)]
  have h2 : ∀ s ≤ t, mom2s b g s = mom2 b' g s := by
    intro s hs
    induction s with
    | zero => rfl
    | succ s ih => rw [mom2s, mom2, ih (by omega), hb s (by omega)]
  have hpa : ∏ i ∈ Finset.range t, a i = a' ^ t := by
    rw [Finset.prod_congr rfl fun i hi => ha i (Finset.mem_range.1 hi), Finset.prod_const, Finset.card_range]
  have hpb : ∏ i ∈ Finset.range t, b i = b' ^ t := by
    rw [Finset.prod_congr rfl fun i hi => hb i (Finset.mem_range.1 hi), Finset.prod_const, Finset.card_range]
  unfold adamDirS adamDir
  rw [h1 t le_rfl, h2 t le_rfl, hpa, hpb]

/-- The scheduled step at constant betas is Adam's. -/
theorem adamDirS_const (a b ε : ℝ) (g : ℕ → ℝ) (t : ℕ) :
    adamDirS (fun _ => a) (fun _ => b) ε g t = adamDir a b ε g t :=
  adamDirS_eq_adamDir g (fun _ _ => rfl) (fun _ _ => rfl)

/-- `adamDir` is the executable op `Ops.adamUpdate` on the 1-based gradients, which `primcheck_updates` checks against
    `calculus.Elementwise.execute` (tests/test_lean_differential_updates.py). -/
theorem adamDir_eq_adamUpdate (b1 b2 ε : ℝ) (g : ℕ → ℝ) (t : ℕ) :
    adamDir b1 b2 ε g t = Ops.adamUpdate b1 b2 ε (fun k => g (k - 1)) t := by
  have h1 : ∀ s, mom1 b1 g s = Ops.adamEma b1 (fun k => (1 - b1) * g (k - 1)) s := by
    intro s
    induction s with
    | zero => rfl
    | succ s ih => simp only [mom1, Ops.adamEma, ih, Nat.add_sub_cancel]
  have h2 : ∀ s, mom2 b2 g s = Ops.adamEma b2 (fun k => (1 - b2) * g (k - 1) * g (k - 1)) s := by
    intro s
    induction s with
    | zero => rfl
    | succ s ih =>
      simp only [mom2, Ops.adamEma, ih, Nat.add_sub_cancel]
      ring
  rw [adamDir, Ops.adamUpdate, ← h1, ← h2, Ops.biasCorrection_eq, Ops.biasCorrection_eq]
  rfl

/-! ### Fixed betas: the exact constant and the stability dichotomy -/

/-- K(x, b) = (1 - x)² b / ((1 - b)(b - x²)): sup_t S_t² at fixed betas when x² < b. -/
noncomputable def adamK (x b : ℝ) : ℝ := (1 - x) ^ 2 * b / ((1 - b) * (b - x ^ 2))

/-- **Fixed betas with β₁² < β₂: |step| ≤ √K(β₁, β₂) at every count** (the criterion holds with equality). -/
theorem abs_adamDir_le_K {a b ε : ℝ} (ha0 : 0 ≤ a) (hab : a ^ 2 < b) (hb1 : b < 1) (hε : 0 ≤ ε) (g : ℕ → ℝ)
    {t : ℕ} (ht : 1 ≤ t) : |adamDir a b ε g t| ≤ Real.sqrt (adamK a b) := by
  have hb0 : 0 < b := lt_of_le_of_lt (sq_nonneg a) hab
  have ha1 : a < 1 := by nlinarith
  have hK0 : 0 ≤ adamK a b :=
    div_nonneg (mul_nonneg (sq_nonneg _) hb0.le) (mul_nonneg (by linarith) (by linarith))
  have hcrit : (1 - a) ^ 2 ≤ adamK a b * ((1 - b) * (1 - a ^ 2 / b)) := by
    refine le_of_eq ?_
    have h1 : (1 - b) ≠ 0 := by linarith
    have h2 : (b - a ^ 2) ≠ 0 := by linarith
    unfold adamK
    field_simp
  rw [← adamDirS_eq_adamDir (a := fun _ => a) (b := fun _ => b) (a' := a) (b' := b) (ε := ε) g (fun _ _ => rfl)
    (fun _ _ => rfl)]
  exact abs_adamDirS_le hK0 hε ht (fun _ _ => ha0) (fun _ _ => ha1) (fun _ _ => hb0) (fun _ _ => hb1)
    (fun _ _ => hcrit) g

theorem adamW_pos {b : ℝ} (hb0 : 0 < b) (hb1 : b < 1) {t : ℕ} (ht : 1 ≤ t) (k : ℕ) : 0 < adamW b t k :=
  div_pos (mul_pos (sub_pos.2 hb1) (pow_pos hb0 _)) (sub_pos.2 (pow_lt_one₀ hb0.le hb1 (by omega)))

theorem adamCS_sq {b1 b2 : ℝ} (hb2 : 0 < b2) (hb2' : b2 < 1) {t : ℕ} (ht : 1 ≤ t) :
    adamCS b1 b2 t ^ 2 = ∑ k ∈ Finset.range t, adamW b1 t k ^ 2 / adamW b2 t k :=
  Real.sq_sqrt (Finset.sum_nonneg fun k _ => div_nonneg (sq_nonneg _) (adamW_pos hb2 hb2' ht k).le)

/-- **The extremal history** g_k = λ w_k/u_k: the step is λ S_t² / (λ S_t + ε). At ε = 0, λ = 1 it is S_t, so
    `adamCS` is the exact supremum; for ε > 0 it tends to S_t as λ → ∞. -/
theorem adamDir_extremal {a b ε lam : ℝ} (hb0 : 0 < b) (hb1 : b < 1) (hlam : 0 ≤ lam)
    {t : ℕ} (ht : 1 ≤ t) :
    adamDir a b ε (fun k => lam * (adamW a t k / adamW b t k)) t
      = lam * adamCS a b t ^ 2 / (lam * adamCS a b t + ε) := by
  have hu := adamW_pos hb0 hb1 ht
  have hm : ∀ g : ℕ → ℝ, mom1 a g t / (1 - a ^ t) = ∑ k ∈ Finset.range t, adamW a t k * g k := fun g => by
    rw [mom1_eq, Finset.sum_div]
    exact Finset.sum_congr rfl fun k _ => by unfold adamW; ring
  have hv : ∀ g : ℕ → ℝ, mom2 b g t / (1 - b ^ t) = ∑ k ∈ Finset.range t, adamW b t k * g k ^ 2 := fun g => by
    rw [mom2_eq, Finset.sum_div]
    exact Finset.sum_congr rfl fun k _ => by unfold adamW; ring
  have hS := adamCS_sq (b1 := a) hb0 hb1 ht
  set S2 := ∑ k ∈ Finset.range t, adamW a t k ^ 2 / adamW b t k with hS2
  have hS0 : 0 ≤ S2 := Finset.sum_nonneg fun k _ => div_nonneg (sq_nonneg _) (hu k).le
  have e1 : ∑ k ∈ Finset.range t, adamW a t k * (lam * (adamW a t k / adamW b t k)) = lam * S2 := by
    rw [hS2, Finset.mul_sum]
    exact Finset.sum_congr rfl fun k _ => by have := (hu k).ne'; field_simp
  have e2 : ∑ k ∈ Finset.range t, adamW b t k * (lam * (adamW a t k / adamW b t k)) ^ 2 = lam ^ 2 * S2 := by
    rw [hS2, Finset.mul_sum]
    exact Finset.sum_congr rfl fun k _ => by have := (hu k).ne'; field_simp
  unfold adamDir
  simp only [hm, hv]
  rw [e1, e2, Real.sqrt_mul (sq_nonneg lam), Real.sqrt_sq hlam, hS]
  unfold adamCS
  rw [← hS2]

/-- The supremum over histories at count t is attained at ε = 0 and approached for every ε ≥ 0. -/
theorem adamCS_exact {a b ε : ℝ} (hb0 : 0 < b) (hb1 : b < 1) (hε : 0 ≤ ε) {t : ℕ}
    (ht : 1 ≤ t) {δ : ℝ} (hδ : 0 < δ) : ∃ g : ℕ → ℝ, adamCS a b t - δ < |adamDir a b ε g t| := by
  set S := adamCS a b t
  have hS0 : 0 ≤ S := Real.sqrt_nonneg _
  have hlam : 0 ≤ ε / δ + 1 := by positivity
  refine ⟨fun k => (ε / δ + 1) * (adamW a t k / adamW b t k), ?_⟩
  rw [adamDir_extremal hb0 hb1 hlam ht]
  rcases hS0.eq_or_lt with h | h
  · rw [show adamCS a b t = 0 from h.symm]
    simp [hδ]
    linarith
  · have hd : 0 < (ε / δ + 1) * S + ε := by positivity
    rw [abs_of_nonneg (by positivity), lt_div_iff₀ hd]
    have : ε < (ε / δ + 1) * δ := by
      rw [add_mul, div_mul_cancel₀ _ hδ.ne']
      linarith
    nlinarith [mul_lt_mul_of_pos_left this h, mul_nonneg hδ.le hε]

/-- S_t² in closed form: (1 - a)²(1 - b^t) / ((1 - a^t)²(1 - b)) Σ_{j<t} (a²/b)^j. -/
theorem adamCS_sq_eq {a b : ℝ} (ha0 : 0 ≤ a) (ha1 : a < 1) (hb0 : 0 < b) (hb1 : b < 1) {t : ℕ} (ht : 1 ≤ t) :
    adamCS a b t ^ 2 = (1 - a) ^ 2 * (1 - b ^ t) / ((1 - a ^ t) ^ 2 * (1 - b)) *
      ∑ j ∈ Finset.range t, (a ^ 2 / b) ^ j := by
  have hpa : 1 - a ^ t ≠ 0 := (sub_pos.2 (pow_lt_one₀ ha0 ha1 (by omega))).ne'
  have hpb : 1 - b ^ t ≠ 0 := (sub_pos.2 (pow_lt_one₀ hb0.le hb1 (by omega))).ne'
  have h1b : 1 - b ≠ 0 := by linarith
  rw [adamCS_sq hb0 hb1 ht, Finset.mul_sum,
    ← Finset.sum_range_reflect (fun j => (1 - a) ^ 2 * (1 - b ^ t) / ((1 - a ^ t) ^ 2 * (1 - b)) * (a ^ 2 / b) ^ j)]
  refine Finset.sum_congr rfl fun k _ => ?_
  unfold adamW
  generalize t - 1 - k = n
  have hbn : b ^ n ≠ 0 := pow_ne_zero _ hb0.ne'
  have hb0' : b ≠ 0 := hb0.ne'
  rw [div_pow (a ^ 2) b n]
  field_simp
  ring

/-- **Stable pair (a² < b): S_t² → K(a, b)**, so √K is the sharp uniform constant (approached as t → ∞). -/
theorem adamCS_sq_tendsto {a b : ℝ} (ha0 : 0 ≤ a) (hab : a ^ 2 < b) (hb1 : b < 1) :
    Tendsto (fun t => adamCS a b t ^ 2) atTop (𝓝 (adamK a b)) := by
  have hb0 : 0 < b := lt_of_le_of_lt (sq_nonneg a) hab
  have ha1 : a < 1 := by nlinarith
  set r := a ^ 2 / b with hr
  have hr0 : 0 ≤ r := div_nonneg (sq_nonneg _) hb0.le
  have hr1 : r < 1 := (div_lt_one hb0).2 hab
  have hlim : Tendsto (fun t : ℕ => (1 - a) ^ 2 / (1 - b) * (1 - b ^ t) / (1 - a ^ t) ^ 2 * (1 - r ^ t) / (1 - r))
      atTop (𝓝 ((1 - a) ^ 2 / (1 - b) * (1 - 0) / (1 - 0) ^ 2 * (1 - 0) / (1 - r))) :=
    ((((tendsto_const_nhds.mul (tendsto_const_nhds.sub (tendsto_pow_atTop_nhds_zero_of_lt_one hb0.le hb1))).div
      ((tendsto_const_nhds.sub (tendsto_pow_atTop_nhds_zero_of_lt_one ha0 ha1)).pow 2) (by norm_num)).mul
      (tendsto_const_nhds.sub (tendsto_pow_atTop_nhds_zero_of_lt_one hr0 hr1))).div tendsto_const_nhds
      (sub_pos.2 hr1).ne')
  have hval : (1 - a) ^ 2 / (1 - b) * (1 - 0) / (1 - 0) ^ 2 * (1 - 0) / (1 - r) = adamK a b := by
    have h1 : (1 - b) ≠ 0 := by linarith
    have h2 : (b - a ^ 2) ≠ 0 := by linarith
    have h3 : b ≠ 0 := hb0.ne'
    rw [hr]
    unfold adamK
    field_simp
  rw [hval] at hlim
  refine hlim.congr' ?_
  filter_upwards [eventually_ge_atTop 1] with t ht
  have hpa : 1 - a ^ t ≠ 0 := (sub_pos.2 (pow_lt_one₀ ha0 ha1 (by omega))).ne'
  rw [adamCS_sq_eq ha0 ha1 hb0 hb1 ht, ← hr, geom_sum_eq hr1.ne]
  have h1 : (1 - b) ≠ 0 := by linarith
  have h2 : (r - 1) ≠ 0 := by linarith
  have h3 : (1 - r) ≠ 0 := by linarith
  field_simp
  ring

/-- **Unstable pair (b ≤ a²): S_t² ≥ (1 - a)² t**, so no bound uniform in t exists. -/
theorem adamCS_sq_ge {a b : ℝ} (ha0 : 0 ≤ a) (ha1 : a < 1) (hb0 : 0 < b) (hb1 : b < 1) (hba : b ≤ a ^ 2) {t : ℕ}
    (ht : 1 ≤ t) : (1 - a) ^ 2 * t ≤ adamCS a b t ^ 2 := by
  have hr : 1 ≤ a ^ 2 / b := (one_le_div hb0).2 hba
  have hsum : (t : ℝ) ≤ ∑ j ∈ Finset.range t, (a ^ 2 / b) ^ j := by
    have := Finset.card_nsmul_le_sum (Finset.range t) (fun j => (a ^ 2 / b) ^ j) 1 fun j _ => one_le_pow₀ hr
    simpa using this
  have hat0 : 0 ≤ a ^ t := pow_nonneg ha0 _
  have hat1 : a ^ t < 1 := pow_lt_one₀ ha0 ha1 (by omega)
  have hbt : b ^ t ≤ b := pow_le_of_le_one hb0.le hb1.le (by omega)
  have hc : (1 - a) ^ 2 ≤ (1 - a) ^ 2 * (1 - b ^ t) / ((1 - a ^ t) ^ 2 * (1 - b)) := by
    rw [le_div_iff₀ (mul_pos (pow_pos (sub_pos.2 hat1) 2) (sub_pos.2 hb1))]
    have h1 : (1 - a ^ t) ^ 2 ≤ 1 := by nlinarith
    have h2 : (1 - a ^ t) ^ 2 * (1 - b) ≤ 1 - b ^ t := by nlinarith
    exact mul_le_mul_of_nonneg_left h2 (sq_nonneg (1 - a))
  rw [adamCS_sq_eq ha0 ha1 hb0 hb1 ht]
  have hs0 : 0 ≤ (t : ℝ) := Nat.cast_nonneg t
  calc (1 - a) ^ 2 * t ≤ (1 - a) ^ 2 * (1 - b ^ t) / ((1 - a ^ t) ^ 2 * (1 - b)) * t :=
        mul_le_mul_of_nonneg_right hc hs0
    _ ≤ _ := mul_le_mul_of_nonneg_left hsum (le_trans (sq_nonneg _) hc)

/-- S_t is unbounded at an unstable pair. -/
theorem adamCS_unbounded {a b : ℝ} (ha0 : 0 ≤ a) (ha1 : a < 1) (hb0 : 0 < b) (hb1 : b < 1) (hba : b ≤ a ^ 2)
    (M : ℝ) : ∃ t, 1 ≤ t ∧ M < adamCS a b t := by
  obtain ⟨n, hn⟩ := exists_nat_gt (M ^ 2 / (1 - a) ^ 2)
  have hpos : 0 < (1 - a) ^ 2 := by nlinarith
  refine ⟨n + 1, by omega, lt_of_pow_lt_pow_left₀ 2 (Real.sqrt_nonneg _) ?_⟩
  have := adamCS_sq_ge ha0 ha1 hb0 hb1 hba (t := n + 1) (by omega)
  rw [div_lt_iff₀ hpos] at hn
  push_cast at this
  nlinarith

/-- The extremal history at ε = 0 attains S_t. -/
theorem adamDir_attains {a b : ℝ} (hb0 : 0 < b) (hb1 : b < 1) {t : ℕ} (ht : 1 ≤ t) :
    adamDir a b 0 (fun k => 1 * (adamW a t k / adamW b t k)) t = adamCS a b t := by
  rw [adamDir_extremal hb0 hb1 zero_le_one ht, one_mul, one_mul, add_zero]
  have h0 : 0 ≤ adamCS a b t := Real.sqrt_nonneg _
  rcases h0.eq_or_lt with h | h
  · rw [← h]
    simp
  · rw [pow_two, mul_div_assoc, div_self h.ne', mul_one]

/-- **Unstable pair: Adam's step is unbounded over counts and histories** (ε = 0). -/
theorem adamDir_unbounded {a b : ℝ} (ha0 : 0 ≤ a) (ha1 : a < 1) (hb0 : 0 < b) (hb1 : b < 1) (hba : b ≤ a ^ 2)
    (M : ℝ) : ∃ t g, 1 ≤ t ∧ M < |adamDir a b 0 g t| := by
  obtain ⟨t, ht, hM⟩ := adamCS_unbounded ha0 ha1 hb0 hb1 hba M
  refine ⟨t, fun k => 1 * (adamW a t k / adamW b t k), ht, ?_⟩
  rw [adamDir_attains hb0 hb1 ht]
  exact lt_of_lt_of_le hM (le_abs_self _)

/-! ### Clocks 1 - β₁ = h, 1 - β₂ = κh -/

/-- K on the clock: (1 - κh) / (κ (2 - κ - h)), finite iff h < 2 - κ (b - a² = h (2 - κ - h)). -/
noncomputable def clockK (κ h : ℝ) : ℝ := (1 - κ * h) / (κ * (2 - κ - h))

theorem adamK_clock (κ h : ℝ) (hh : h ≠ 0) (hκ : κ ≠ 0) : adamK (1 - h) (1 - κ * h) = clockK κ h := by
  unfold adamK clockK
  have : (1 - κ * h) - (1 - h) ^ 2 = h * (2 - κ - h) := by ring
  rw [show 1 - (1 - h) = h by ring, show 1 - (1 - κ * h) = κ * h by ring, this]
  rcases eq_or_ne (2 - κ - h) 0 with h0 | h0
  · simp [h0]
  · field_simp

/-- The criterion on the clock: (1 - a)² ≤ M (1 - b)(1 - a²/b) iff clockK κ h ≤ M (0 < κ, κh < 1, h < 2 - κ). -/
theorem clock_criterion {κ h M : ℝ} (hκ : 0 < κ) (hκh : κ * h < 1) (hst : h < 2 - κ)
    (hM : clockK κ h ≤ M) : (1 - (1 - h)) ^ 2 ≤ M * ((1 - (1 - κ * h)) * (1 - (1 - h) ^ 2 / (1 - κ * h))) := by
  have hb : 0 < 1 - κ * h := by linarith
  have hd : 0 < κ * (2 - κ - h) := mul_pos hκ (by linarith)
  have hb' := hb.ne'
  have hrhs : (1 - (1 - κ * h)) * (1 - (1 - h) ^ 2 / (1 - κ * h)) = h ^ 2 * (κ * (2 - κ - h)) / (1 - κ * h) := by
    field_simp
    ring
  rw [hrhs, show 1 - (1 - h) = h by ring]
  unfold clockK at hM
  rw [div_le_iff₀ hd] at hM
  rw [mul_div_assoc', le_div_iff₀ hb]
  nlinarith [mul_le_mul_of_nonneg_left hM (sq_nonneg h)]

/-- **One clock with κ ≤ 1 (β₂ at least as slow as β₁): |step| ≤ κ^(-1/2)** at every count, for every gradient history,
    ε ≥ 0, and every schedule moving h along the clock (any warmup or switching), over the whole beta domain
    0 < h ≤ 1, κh < 1. The engine's discharge of `moving-beta step bound`, at ε > 0 only (at ε = 0 the executed
    step's 0/0 is nan where `adamDirS` reads 0). -/
theorem abs_adamDirS_clock_le {κ ε : ℝ} (hκ0 : 0 < κ) (hκ1 : κ ≤ 1) (hε : 0 ≤ ε) {h : ℕ → ℝ} {t : ℕ} (ht : 1 ≤ t)
    (hh0 : ∀ i < t, 0 < h i) (hh1 : ∀ i < t, h i ≤ 1) (hκh : ∀ i < t, κ * h i < 1) (g : ℕ → ℝ) :
    |adamDirS (fun i => 1 - h i) (fun i => 1 - κ * h i) ε g t| ≤ (Real.sqrt κ)⁻¹ := by
  rw [← Real.sqrt_inv]
  have hst : ∀ i < t, h i < 2 - κ := fun i hi => by
    rcases hκ1.lt_or_eq with hk | hk
    · linarith [hh1 i hi]
    · subst hk
      linarith [hκh i hi]
  refine abs_adamDirS_le (inv_nonneg.2 hκ0.le) hε ht (fun i hi => by linarith [hh1 i hi])
    (fun i hi => by linarith [hh0 i hi]) (fun i hi => by linarith [hκh i hi])
    (fun i hi => by nlinarith [hh0 i hi]) (fun i hi => clock_criterion hκ0 (hκh i hi) (hst i hi) ?_) g
  have hd : 0 < κ * (2 - κ - h i) := mul_pos hκ0 (by linarith [hst i hi])
  unfold clockK
  rw [div_le_iff₀ hd, ← mul_assoc, inv_mul_cancel₀ hκ0.ne', one_mul]
  nlinarith [mul_nonneg (sub_nonneg.2 hκ1) (sub_nonneg.2 (hh1 i hi))]

/-- The clock constant at fixed κ grows with h: clockK κ h ≤ clockK κ h₀ for h ≤ h₀ < 2 - κ. -/
theorem clockK_mono_h {κ h h0 : ℝ} (hκ : 0 < κ) (hh : h ≤ h0) (hst : h0 < 2 - κ) : clockK κ h ≤ clockK κ h0 := by
  unfold clockK
  rw [div_le_div_iff₀ (mul_pos hκ (by linarith)) (mul_pos hκ (by linarith))]
  nlinarith [mul_nonneg (mul_nonneg hκ.le (sub_nonneg.2 hh)) (sq_nonneg (1 - κ))]

/-- The clock constant is largest at the ends of a κ-interval (it falls on κ ≤ 1 and rises on κ ≥ 1). -/
theorem clockK_le_max {κm κp κ h : ℝ} (hm0 : 0 < κm) (hm : κm ≤ κ) (hp : κ ≤ κp) (hh1 : h ≤ 1)
    (hph : κp * h < 1) (hst : h < 2 - κp) : clockK κ h ≤ max (clockK κm h) (clockK κp h) := by
  have hκ0 : 0 < κ := lt_of_lt_of_le hm0 hm
  have hdκ : 0 < κ * (2 - κ - h) := mul_pos hκ0 (by linarith)
  rcases le_total κ 1 with h1 | h1
  · refine le_max_of_le_left ?_
    unfold clockK
    rw [div_le_div_iff₀ hdκ (mul_pos hm0 (by linarith))]
    -- (1 - κm h) κ (2 - κ - h) - (1 - κ h) κm (2 - κm - h) = (κ - κm)((1 - κm)(1 - κ) + (1 - h)(1 - κm κ))
    have hq : 0 ≤ (1 - κm) * (1 - κ) + (1 - h) * (1 - κm * κ) := by
      have : κm ≤ 1 := le_trans hm h1
      nlinarith [mul_nonneg (sub_nonneg.2 this) (sub_nonneg.2 h1), mul_nonneg (sub_nonneg.2 hh1)
        (sub_nonneg.2 (show κm * κ ≤ 1 by nlinarith))]
    nlinarith [mul_nonneg (sub_nonneg.2 hm) hq]
  · refine le_max_of_le_right ?_
    unfold clockK
    rw [div_le_div_iff₀ hdκ (mul_pos (lt_of_lt_of_le hκ0 hp) (by linarith))]
    -- the same factorisation with (κ, κp): its second factor (1 - h)(1 - κp) - (κ - 1)(1 - h κp) ≤ 0
    have hq : (1 - h) * (1 - κp) - (κ - 1) * (1 - h * κp) ≤ 0 := by
      nlinarith [mul_nonneg (sub_nonneg.2 hh1) (sub_nonneg.2 (le_trans h1 hp)),
        mul_nonneg (sub_nonneg.2 h1) (show 0 ≤ 1 - h * κp by nlinarith)]
    nlinarith [mul_nonneg (sub_nonneg.2 hp) (neg_nonneg.2 hq)]

/-- **The corrected box (C0 with h₀ ≤ 1 and h₀ < 2 - κ₊)**: any schedule switching freely inside
    κ ∈ [κ₋, κ₊], h ∈ (0, h₀] keeps |step| ≤ √max(clockK κ₋ h₀, clockK κ₊ h₀); each endpoint value is approached
    (`adamCS_sq_tendsto` with `adamK_clock`), so the constant is sharp. -/
theorem abs_adamDirS_box_le {κm κp h0 ε : ℝ} (hm0 : 0 < κm) (hmp : κm ≤ κp) (hh1 : h0 ≤ 1)
    (hph : κp * h0 < 1) (hst : h0 < 2 - κp) (hε : 0 ≤ ε) {h κ : ℕ → ℝ} {t : ℕ} (ht : 1 ≤ t)
    (hhi : ∀ i < t, 0 < h i ∧ h i ≤ h0) (hκi : ∀ i < t, κm ≤ κ i ∧ κ i ≤ κp) (g : ℕ → ℝ) :
    |adamDirS (fun i => 1 - h i) (fun i => 1 - κ i * h i) ε g t|
      ≤ Real.sqrt (max (clockK κm h0) (clockK κp h0)) := by
  have hk0 : ∀ i < t, 0 < κ i := fun i hi => lt_of_lt_of_le hm0 (hκi i hi).1
  have hkh : ∀ i < t, κ i * h i < 1 := fun i hi => by
    have := mul_le_mul (hκi i hi).2 (hhi i hi).2 (hhi i hi).1.le (by linarith [hk0 i hi, (hκi i hi).2])
    linarith
  have hM0 : 0 ≤ max (clockK κm h0) (clockK κp h0) := by
    refine le_max_of_le_right (div_nonneg (by linarith) (mul_nonneg (by linarith) (by linarith)))
  refine abs_adamDirS_le hM0 hε ht (fun i hi => by linarith [(hhi i hi).2]) (fun i hi => by linarith [(hhi i hi).1])
    (fun i hi => by linarith [hkh i hi]) (fun i hi => by nlinarith [(hhi i hi).1, hk0 i hi])
    (fun i hi => clock_criterion (hk0 i hi) (hkh i hi) (by linarith [(hhi i hi).2, (hκi i hi).2]) ?_) g
  calc clockK (κ i) (h i) ≤ clockK (κ i) h0 :=
        clockK_mono_h (hk0 i hi) (hhi i hi).2 (by linarith [(hκi i hi).2])
    _ ≤ _ := clockK_le_max hm0 (hκi i hi).1 (hκi i hi).2 hh1 hph hst

/-! ### Refutation witnesses -/

/-- **C0 as first posed admits unstable pairs**: its box (0 < κ₋ ≤ κ₊ < 2, h ∈ (0, h₀], h₀ ≤ 1, κ₊h₀ < 1) at κ₋ = κ₊ = 3/2,
    h₀ = 1/2 contains the pair (1 - h, 1 - κh) = (1/2, 1/4), where β₁² = β₂ and the step is unbounded. -/
theorem c0_counterexample :
    ∃ κ h₀ : ℝ, 0 < κ ∧ κ < 2 ∧ 0 < h₀ ∧ h₀ ≤ 1 ∧ κ * h₀ < 1 ∧
      ∀ M : ℝ, ∃ t g, 1 ≤ t ∧ M < |adamDir (1 - h₀) (1 - κ * h₀) 0 g t| :=
  ⟨3 / 2, 1 / 2, by norm_num, by norm_num, by norm_num, by norm_num, by norm_num,
    fun M => adamDir_unbounded (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) M⟩

/-- **A monotone warmup to safe targets does not certify a bound**: β₂ rising from 1/2 to 999/1000 after L steps at
    β₁ = 9/10 (target (9/10)² < 999/1000) steps above any M before its switch, for a long enough unstable prefix. -/
theorem monotone_warmup_counterexample (M : ℝ) :
    ∃ L t g, 1 ≤ t ∧ t ≤ L ∧ Monotone (fun i : ℕ => if i < L then (1 / 2 : ℝ) else 999 / 1000) ∧
      M < |adamDirS (fun _ => 9 / 10) (fun i => if i < L then 1 / 2 else 999 / 1000) 0 g t| := by
  obtain ⟨t, g, ht, hM⟩ :=
    adamDir_unbounded (a := 9 / 10) (b := 1 / 2) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
      (by norm_num) M
  refine ⟨t, t, g, ht, le_rfl, fun i j hij => ?_, ?_⟩
  · dsimp only
    split_ifs <;> first | omega | norm_num
  · rwa [adamDirS_eq_adamDir (a' := 9 / 10) (b' := 1 / 2) g (fun _ _ => rfl)
      (fun i hi => by simp [hi])]

/-! ### AdEMAMix's slow moment -/

/-- AdEMAMix's executed step past its warmup (`filter_transforms.AdEMAMix.execute`): (m̂₁ + α m₂) / (√v̂ + ε), with the
    uncorrected slow EMA m₂ of β₃ = c. -/
noncomputable def ademamixDir (a c b α ε : ℝ) (g : ℕ → ℝ) (t : ℕ) : ℝ :=
  (mom1 a g t / (1 - a ^ t) + α * mom1 c g t) / (Real.sqrt (mom2 b g t / (1 - b ^ t)) + ε)

/-- Its slow term m₂ / (√v̂ + ε). -/
noncomputable def slowDir (c b ε : ℝ) (g : ℕ → ℝ) (t : ℕ) : ℝ :=
  mom1 c g t / (Real.sqrt (mom2 b g t / (1 - b ^ t)) + ε)

theorem ademamixDir_eq (a c b α ε : ℝ) (g : ℕ → ℝ) (t : ℕ) :
    ademamixDir a c b α ε g t = adamDir a b ε g t + α * slowDir c b ε g t := by
  unfold ademamixDir adamDir slowDir
  ring

/-- The slow term is (1 - c^t) times Adam's step at betas (c, b): its exact constant is (1 - c^t) S_t(c, b). -/
theorem slowDir_eq {c b ε : ℝ} (hc0 : 0 ≤ c) (hc1 : c < 1) (g : ℕ → ℝ) {t : ℕ} (ht : 1 ≤ t) :
    slowDir c b ε g t = (1 - c ^ t) * adamDir c b ε g t := by
  have : 1 - c ^ t ≠ 0 := (sub_pos.2 (pow_lt_one₀ hc0 hc1 (by omega))).ne'
  have e : (1 - c ^ t) * (mom1 c g t / (1 - c ^ t)) = mom1 c g t := by field_simp
  unfold slowDir adamDir
  rw [mul_div_assoc', e]

/-- **Slow-moment exact constant**: S3_t² = (1 - c)²(1 - b^t)/(1 - b) Σ_{j<t} (c²/b)^j bounds the slow term and is
    attained at ε = 0. -/
theorem slowDir_exact {c b ε : ℝ} (hc0 : 0 ≤ c) (hc1 : c < 1) (hb0 : 0 < b) (hb1 : b < 1) (hε : 0 ≤ ε) {t : ℕ}
    (ht : 1 ≤ t) :
    ((1 - c ^ t) * adamCS c b t) ^ 2 = (1 - c) ^ 2 * (1 - b ^ t) / (1 - b) * ∑ j ∈ Finset.range t, (c ^ 2 / b) ^ j ∧
    (∀ g, |slowDir c b ε g t| ≤ (1 - c ^ t) * adamCS c b t) ∧
    slowDir c b 0 (fun k => 1 * (adamW c t k / adamW b t k)) t = (1 - c ^ t) * adamCS c b t := by
  have hct : 0 < 1 - c ^ t := sub_pos.2 (pow_lt_one₀ hc0 hc1 (by omega))
  refine ⟨?_, fun g => ?_, ?_⟩
  · rw [mul_pow, adamCS_sq_eq hc0 hc1 hb0 hb1 ht]
    have h1 : (1 - b) ≠ 0 := by linarith
    have h2 := hct.ne'
    field_simp
  · rw [slowDir_eq hc0 hc1 g ht, abs_mul, abs_of_pos hct]
    exact mul_le_mul_of_nonneg_left (abs_adamDir_le_cs hc0 hc1 hb0 hb1 hε g ht) hct.le
  · rw [slowDir_eq hc0 hc1 _ ht, adamDir_attains hb0 hb1 ht]

/-- **c² < b: the slow term is at most √K(c, b) at every count and history.** -/
theorem abs_slowDir_le_K {c b ε : ℝ} (hc0 : 0 ≤ c) (hc1 : c < 1) (hcb : c ^ 2 < b) (hb1 : b < 1) (hε : 0 ≤ ε)
    (g : ℕ → ℝ) {t : ℕ} (ht : 1 ≤ t) : |slowDir c b ε g t| ≤ Real.sqrt (adamK c b) := by
  have hct : 0 ≤ 1 - c ^ t := sub_nonneg.2 (pow_le_one₀ hc0 hc1.le)
  rw [slowDir_eq hc0 hc1 g ht, abs_mul, abs_of_nonneg hct]
  calc (1 - c ^ t) * |adamDir c b ε g t| ≤ 1 * |adamDir c b ε g t| :=
        mul_le_mul_of_nonneg_right (by linarith [pow_nonneg hc0 t]) (abs_nonneg _)
    _ ≤ _ := by rw [one_mul]; exact abs_adamDir_le_K hc0 hcb hb1 hε g ht

/-- **b ≤ c²: the slow term is unbounded over counts and histories** (ε = 0). -/
theorem slowDir_unbounded {c b : ℝ} (hc0 : 0 ≤ c) (hc1 : c < 1) (hb0 : 0 < b) (hb1 : b < 1) (hbc : b ≤ c ^ 2)
    (M : ℝ) : ∃ t g, 1 ≤ t ∧ M < |slowDir c b 0 g t| := by
  have hq : 0 < 1 - c := by linarith
  obtain ⟨t, ht, hM⟩ := adamCS_unbounded hc0 hc1 hb0 hb1 hbc (M / (1 - c))
  refine ⟨t, fun k => 1 * (adamW c t k / adamW b t k), ht, ?_⟩
  have hct : 1 - c ≤ 1 - c ^ t := by linarith [pow_le_of_le_one hc0 hc1.le (show t ≠ 0 by omega)]
  have hS0 : 0 ≤ adamCS c b t := Real.sqrt_nonneg _
  rw [(slowDir_exact hc0 hc1 hb0 hb1 le_rfl ht).2.2, abs_of_nonneg (mul_nonneg (by linarith) hS0)]
  rw [div_lt_iff₀ hq] at hM
  nlinarith [mul_le_mul_of_nonneg_right hct hS0]

/-- **The slow-clock threshold** on 1 - β₃ = h/μ, 1 - β₂ = κh (h ≤ μ, κh < 1): b - c² = (h/μ)(2 - μκ - h/μ). With
    μκ < 2 and h < μ(2 - μκ) the slow term is at most √K(c, b) = √((1 - κh)/(κ(μ(2 - μκ) - h))) at every count; with
    μκ ≥ 2 it is unbounded at every h > 0. -/
theorem slowDir_clock {μ κ h : ℝ} (hμ : 0 < μ) (hκ : 0 < κ) (hh : 0 < h) (hhμ : h ≤ μ) (hκh : κ * h < 1) :
    (μ * κ < 2 → h < μ * (2 - μ * κ) → ∀ ε g t, 0 ≤ ε → 1 ≤ t →
      |slowDir (1 - h / μ) (1 - κ * h) ε g t| ≤ Real.sqrt ((1 - κ * h) / (κ * (μ * (2 - μ * κ) - h)))) ∧
    (2 ≤ μ * κ → ∀ M, ∃ t g, 1 ≤ t ∧ M < |slowDir (1 - h / μ) (1 - κ * h) 0 g t|) := by
  have hq : 0 < h / μ := div_pos hh hμ
  have hq1 : h / μ ≤ 1 := (div_le_one hμ).2 hhμ
  have hc0 : 0 ≤ 1 - h / μ := by linarith
  have hb0 : 0 < 1 - κ * h := by linarith
  have hb1 : 1 - κ * h < 1 := by nlinarith
  have hμ' := hμ.ne'
  have hgap : (1 - κ * h) - (1 - h / μ) ^ 2 = h / μ * (2 - μ * κ - h / μ) := by
    field_simp
    ring
  constructor
  · intro hμκ hst ε g t hε ht
    have hst' : h / μ < 2 - μ * κ := by rw [div_lt_iff₀ hμ]; nlinarith
    have hab : (1 - h / μ) ^ 2 < 1 - κ * h := by nlinarith [mul_pos hq (show 0 < 2 - μ * κ - h / μ by linarith)]
    have hc1 : 1 - h / μ < 1 := by linarith
    have hct : 0 ≤ 1 - (1 - h / μ) ^ t := sub_nonneg.2 (pow_le_one₀ hc0 hc1.le)
    have hK : adamK (1 - h / μ) (1 - κ * h) = (1 - κ * h) / (κ * (μ * (2 - μ * κ) - h)) := by
      unfold adamK
      rw [hgap, show 1 - (1 - κ * h) = κ * h by ring, show 1 - (1 - h / μ) = h / μ by ring]
      have h3 : μ * (2 - μ * κ) - h ≠ 0 := by linarith
      have h4 : 2 - μ * κ - h / μ ≠ 0 := by linarith
      have h5 := hh.ne'
      have h6 := hκ.ne'
      field_simp
    rw [slowDir_eq hc0 hc1 g ht, abs_mul, abs_of_nonneg hct, ← hK]
    calc (1 - (1 - h / μ) ^ t) * |adamDir (1 - h / μ) (1 - κ * h) ε g t|
        ≤ 1 * |adamDir (1 - h / μ) (1 - κ * h) ε g t| :=
          mul_le_mul_of_nonneg_right (by linarith [pow_nonneg hc0 t]) (abs_nonneg _)
      _ ≤ _ := by rw [one_mul]; exact abs_adamDir_le_K hc0 hab hb1 hε g ht
  · intro hμκ M
    have hc1 : 1 - h / μ < 1 := by linarith
    have hba : 1 - κ * h ≤ (1 - h / μ) ^ 2 := by nlinarith [mul_nonneg hq.le (show 0 ≤ μ * κ - 2 + h / μ by linarith)]
    obtain ⟨t, ht, hM⟩ := adamCS_unbounded hc0 hc1 hb0 hb1 hba (M / (h / μ))
    refine ⟨t, fun k => 1 * (adamW (1 - h / μ) t k / adamW (1 - κ * h) t k), ht, ?_⟩
    have hct : h / μ ≤ 1 - (1 - h / μ) ^ t := by
      linarith [pow_le_of_le_one hc0 hc1.le (show t ≠ 0 by omega)]
    have hS0 : 0 ≤ adamCS (1 - h / μ) (1 - κ * h) t := Real.sqrt_nonneg _
    rw [(slowDir_exact hc0 hc1 hb0 hb1 le_rfl ht).2.2, abs_of_nonneg (mul_nonneg (by linarith) hS0)]
    rw [div_lt_iff₀ hq] at hM
    nlinarith [mul_le_mul_of_nonneg_right hct (Real.sqrt_nonneg _ : (0 : ℝ) ≤ adamCS (1 - h / μ) (1 - κ * h) t)]

/-- **Histories whose latest gradient is the largest are harmless** (e.g. decaying into the past,
    g_{t-1-j} = A ρ^j with |ρ| ≤ 1): the slow term is at most (1 - b)^(-1/2), whatever c. -/
theorem slowDir_latest_le {c b ε : ℝ} (hc0 : 0 ≤ c) (hc1 : c < 1) (hb0 : 0 < b) (hb1 : b < 1) (hε : 0 ≤ ε)
    {g : ℕ → ℝ} {t : ℕ} (ht : 1 ≤ t) (hg : ∀ k < t, |g k| ≤ |g (t - 1)|) :
    |slowDir c b ε g t| ≤ (Real.sqrt (1 - b))⁻¹ := by
  set A := |g (t - 1)| with hAdef
  have hA0 : 0 ≤ A := abs_nonneg _
  have hm : |mom1 c g t| ≤ A := by
    rw [mom1_eq]
    calc |∑ k ∈ Finset.range t, (1 - c) * c ^ (t - 1 - k) * g k|
        ≤ ∑ k ∈ Finset.range t, (1 - c) * c ^ (t - 1 - k) * A := by
          refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun k hk => ?_)
          rw [abs_mul, abs_of_nonneg (mul_nonneg (by linarith) (pow_nonneg hc0 _))]
          exact mul_le_mul_of_nonneg_left (hg k (Finset.mem_range.1 hk)) (mul_nonneg (by linarith) (pow_nonneg hc0 _))
      _ = A * (1 - c ^ t) := by
          rw [← Finset.sum_mul, ← Finset.mul_sum, Finset.sum_range_reflect (fun k => c ^ k) t,
            ← geom_sum_mul_neg c t]
          ring
      _ ≤ A * 1 := mul_le_mul_of_nonneg_left (by linarith [pow_nonneg hc0 t]) (abs_nonneg _)
      _ = A := mul_one A
  have hv : (1 - b) * A ^ 2 ≤ mom2 b g t / (1 - b ^ t) := by
    have hbt : 0 < 1 - b ^ t := sub_pos.2 (pow_lt_one₀ hb0.le hb1 (by omega))
    rw [le_div_iff₀ hbt, mom2_eq]
    obtain ⟨s, rfl⟩ : ∃ s, t = s + 1 := ⟨t - 1, by omega⟩
    rw [Finset.sum_range_succ]
    have hrest : 0 ≤ ∑ k ∈ Finset.range s, (1 - b) * b ^ (s + 1 - 1 - k) * g k ^ 2 :=
      Finset.sum_nonneg fun k _ => mul_nonneg (mul_nonneg (by linarith) (pow_nonneg hb0.le _)) (sq_nonneg _)
    have hA : A ^ 2 = g s ^ 2 := by rw [hAdef, sq_abs, show s + 1 - 1 = s by omega]
    rw [hA, show s + 1 - 1 - s = 0 by omega, pow_zero, mul_one]
    nlinarith [pow_nonneg hb0.le (s + 1), sq_nonneg (g s), mul_nonneg (sub_pos.2 hb1).le (sq_nonneg (g s)),
      mul_nonneg (mul_nonneg (sub_pos.2 hb1).le (sq_nonneg (g s))) (pow_nonneg hb0.le (s + 1))]
  have hs : Real.sqrt (1 - b) * A ≤ Real.sqrt (mom2 b g t / (1 - b ^ t)) := by
    rw [← Real.sqrt_sq hA0, ← Real.sqrt_mul (by linarith : (0 : ℝ) ≤ 1 - b)]
    exact Real.sqrt_le_sqrt hv
  have hsb : 0 < Real.sqrt (1 - b) := Real.sqrt_pos.2 (by linarith)
  unfold slowDir
  have hsb' := hsb.ne'
  rcases hA0.eq_or_lt with hA | hA
  · have : mom1 c g t = 0 := abs_nonpos_iff.1 (by rw [← hA] at hm; exact hm)
    rw [this, zero_div, abs_zero]
    positivity
  · have hd : 0 < Real.sqrt (mom2 b g t / (1 - b ^ t)) + ε := by nlinarith [mul_pos hsb hA]
    rw [abs_div, abs_of_pos hd, div_le_iff₀ hd]
    calc |mom1 c g t| ≤ A := hm
      _ = (Real.sqrt (1 - b))⁻¹ * (Real.sqrt (1 - b) * A) := by field_simp
      _ ≤ (Real.sqrt (1 - b))⁻¹ * (Real.sqrt (mom2 b g t / (1 - b ^ t)) + ε) :=
          mul_le_mul_of_nonneg_left (by linarith) (inv_nonneg.2 hsb.le)

/-- **AdEMAMix's whole step**: with a² < b and c² < b it is at most √K(a, b) + α √K(c, b) at every count; at the
    paper's defaults (β₁, β₂, β₃, α) = (0.9, 0.999, 0.9999, 5), where β₃² > β₂, it is unbounded at ε = 0. -/
theorem ademamixDir_bound {a c b α ε : ℝ} (ha0 : 0 ≤ a) (hc0 : 0 ≤ c) (hab : a ^ 2 < b) (hcb : c ^ 2 < b) (hb1 : b < 1)
    (hα : 0 ≤ α) (hε : 0 ≤ ε) (g : ℕ → ℝ) {t : ℕ} (ht : 1 ≤ t) :
    |ademamixDir a c b α ε g t| ≤ Real.sqrt (adamK a b) + α * Real.sqrt (adamK c b) := by
  have hc1 : c < 1 := by nlinarith
  have hct : 0 ≤ 1 - c ^ t := sub_nonneg.2 (pow_le_one₀ hc0 hc1.le)
  rw [ademamixDir_eq, slowDir_eq hc0 hc1 g ht]
  refine (abs_add_le _ _).trans (add_le_add (abs_adamDir_le_K ha0 hab hb1 hε g ht) ?_)
  rw [abs_mul, abs_mul, abs_of_nonneg hα, abs_of_nonneg hct]
  refine mul_le_mul_of_nonneg_left ?_ hα
  calc (1 - c ^ t) * |adamDir c b ε g t| ≤ 1 * |adamDir c b ε g t| :=
        mul_le_mul_of_nonneg_right (by linarith [pow_nonneg hc0 t]) (abs_nonneg _)
    _ ≤ _ := by rw [one_mul]; exact abs_adamDir_le_K hc0 hcb hb1 hε g ht

theorem ademamix_defaults_unbounded (M : ℝ) :
    ∃ t g, 1 ≤ t ∧ M < |ademamixDir (9 / 10) (9999 / 10000) (999 / 1000) 5 0 g t| := by
  obtain ⟨t, ht, hM⟩ := adamCS_unbounded (a := 9999 / 10000) (b := 999 / 1000) (by norm_num) (by norm_num)
    (by norm_num) (by norm_num) (by norm_num) ((M + Real.sqrt (adamK (9 / 10) (999 / 1000))) / (5 * (1 / 10000)))
  refine ⟨t, fun k => 1 * (adamW (9999 / 10000) t k / adamW (999 / 1000) t k), ht, ?_⟩
  have hslow := (slowDir_exact (c := 9999 / 10000) (b := 999 / 1000) (ε := 0) (by norm_num) (by norm_num)
    (by norm_num) (by norm_num) le_rfl ht).2.2
  have hfast := abs_adamDir_le_K (a := 9 / 10) (b := 999 / 1000) (by norm_num) (by norm_num) (by norm_num) le_rfl
    (fun k => 1 * (adamW (9999 / 10000) t k / adamW (999 / 1000) t k)) ht
  have hct : 1 / 10000 ≤ 1 - (9999 / 10000 : ℝ) ^ t := by
    linarith [pow_le_of_le_one (show (0 : ℝ) ≤ 9999 / 10000 by norm_num) (by norm_num) (show t ≠ 0 by omega)]
  have hS0 : 0 ≤ adamCS (9999 / 10000) (999 / 1000) t := Real.sqrt_nonneg _
  rw [div_lt_iff₀ (by norm_num)] at hM
  rw [ademamixDir_eq, hslow]
  have hlow : M < 5 * ((1 - (9999 / 10000 : ℝ) ^ t) * adamCS (9999 / 10000) (999 / 1000) t) -
      |adamDir (9 / 10) (999 / 1000) 0 (fun k => 1 * (adamW (9999 / 10000) t k / adamW (999 / 1000) t k)) t| := by
    nlinarith [mul_le_mul_of_nonneg_right hct hS0]
  calc M < 5 * ((1 - (9999 / 10000 : ℝ) ^ t) * adamCS (9999 / 10000) (999 / 1000) t) -
        |adamDir (9 / 10) (999 / 1000) 0 (fun k => 1 * (adamW (9999 / 10000) t k / adamW (999 / 1000) t k)) t| := hlow
    _ ≤ |adamDir (9 / 10) (999 / 1000) 0 (fun k => 1 * (adamW (9999 / 10000) t k / adamW (999 / 1000) t k)) t +
        5 * ((1 - (9999 / 10000 : ℝ) ^ t) * adamCS (9999 / 10000) (999 / 1000) t)| := by
      have := abs_sub_abs_le_abs_sub (5 * ((1 - (9999 / 10000 : ℝ) ^ t) * adamCS (9999 / 10000) (999 / 1000) t))
        (-adamDir (9 / 10) (999 / 1000) 0 (fun k => 1 * (adamW (9999 / 10000) t k / adamW (999 / 1000) t k)) t)
      rw [abs_neg, sub_neg_eq_add, add_comm] at this
      have hpos : 0 ≤ 5 * ((1 - (9999 / 10000 : ℝ) ^ t) * adamCS (9999 / 10000) (999 / 1000) t) := by
        nlinarith [mul_le_mul_of_nonneg_right hct hS0]
      rw [abs_of_nonneg hpos] at this
      linarith

end TensorEngine.Rules.Actions
