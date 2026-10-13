/- Depth behaviour of the pre-norm stream's limit recursion q_(l+1) = q_l + c² F_ε(q_l).

   The branch input of a pre-norm block has the BOUNDED scale γ² q/(q + ε) ≤ γ², so each block adds at most c² C γ² to the
   stream's mean square: q_l grows additively (linearly in l), not geometrically as in the no-norm recursion
   `ResNet.qrec`. With the engine's multiplier c = c0 L^-α the total growth is governed by L^(1-2α): uniformly bounded in the
   depth for α ≥ ½, unbounded for α < ½, and for ε = 0 exactly s0² + l c² Fsq act (γ²). -/
import TensorEngine.Proofs.PreNormLimit.Recursion
import TensorEngine.Proofs.ResidualLimit.Relu

open Filter Topology

noncomputable section

namespace TensorEngine.Programs.PreNorm

open TensorEngine.Programs.ResNet (qrec Fsq Fsq_nonneg Fsq_relu len_mul_gamma)

section Basic

variable (act : ℝ → ℝ) (ε γ s0 c : ℝ)

/-- The pre-norm recursion's mean square is nonnegative (F ≥ 0 always, so no hypothesis on ε is needed). -/
lemma preQ_nonneg (l : ℕ) : 0 ≤ preQ act ε γ s0 c l := by
  induction l with
  | zero =>
      rw [preQ_zero]
      exact sq_nonneg s0
  | succ l ih =>
      rw [preQ_succ]
      exact add_nonneg ih (mul_nonneg (sq_nonneg c) (Fsq_nonneg act _))

/-- The recursion is monotone: q_l ≤ q_(l+1). -/
lemma preQ_le_succ (l : ℕ) : preQ act ε γ s0 c l ≤ preQ act ε γ s0 c (l + 1) := by
  rw [preQ_succ]
  have : 0 ≤ c ^ 2 * preFsq act ε γ (preQ act ε γ s0 c l) :=
    mul_nonneg (sq_nonneg c) (Fsq_nonneg act _)
  linarith

/-- The recursion is monotone in l. -/
lemma preQ_mono : Monotone (preQ act ε γ s0 c) :=
  monotone_nat_of_le_succ (preQ_le_succ act ε γ s0 c)

/-- q_l ≥ s0² for every l. -/
lemma sq_le_preQ (l : ℕ) : s0 ^ 2 ≤ preQ act ε γ s0 c l :=
  preQ_mono act ε γ s0 c (Nat.zero_le l)

end Basic

section Ratio

/-- The bounded input scale r(q) = q/(q + ε) lies in [0, 1] for q, ε ≥ 0 (Lean's 0/0 = 0). -/
lemma ratio_mem {ε q : ℝ} (hε : 0 ≤ ε) (hq : 0 ≤ q) : 0 ≤ q / (q + ε) ∧ q / (q + ε) ≤ 1 := by
  refine ⟨div_nonneg hq (by linarith), ?_⟩
  rcases (add_nonneg hq hε).eq_or_lt with h | h
  · rw [← h]
    simp
  · rw [div_le_one h]
    linarith

/-- x ↦ x/(x + ε) is monotone on x ≥ 0 for ε ≥ 0 (including the degenerate case a + ε = 0). -/
lemma ratio_mono {ε a q : ℝ} (hε : 0 ≤ ε) (ha : 0 ≤ a) (haq : a ≤ q) :
    a / (a + ε) ≤ q / (q + ε) := by
  rcases (add_nonneg ha hε).eq_or_lt with h | h
  · rw [← h, div_zero]
    exact (ratio_mem hε (ha.trans haq)).1
  · have hq : 0 < q + ε := by linarith
    rw [div_le_div_iff₀ h hq]
    nlinarith [mul_nonneg hε (sub_nonneg.2 haq)]

end Ratio

section Sandwich

variable {act : ℝ → ℝ} {ε γ s0 C' C : ℝ}

/-- F(q) ≤ C q at q = 1 and F ≥ 0 give C ≥ 0. -/
lemma upper_const_nonneg (hup : ∀ q, 0 ≤ q → Fsq act q ≤ C * q) : 0 ≤ C := by
  have h1 := hup 1 zero_le_one
  have h2 := Fsq_nonneg act 1
  linarith

/-- The one-step upper bound F_ε(q) ≤ C γ² for q ≥ 0 (the branch input scale is at most γ²). -/
lemma preFsq_le (hε : 0 ≤ ε) (hup : ∀ q, 0 ≤ q → Fsq act q ≤ C * q) {q : ℝ} (hq : 0 ≤ q) :
    preFsq act ε γ q ≤ C * γ ^ 2 := by
  have hC := upper_const_nonneg hup
  obtain ⟨hr0, hr1⟩ := ratio_mem hε hq
  unfold preFsq
  calc Fsq act (γ ^ 2 * (q / (q + ε))) ≤ C * (γ ^ 2 * (q / (q + ε))) := hup _ (by positivity)
    _ ≤ C * (γ ^ 2 * 1) := by gcongr
    _ = C * γ ^ 2 := by ring

/-- The one-step lower bound F_ε(q) ≥ C' γ² (s0²/(s0² + ε)) whenever q ≥ s0². -/
lemma preFsq_ge (hε : 0 ≤ ε) (hlow : ∀ q, 0 ≤ q → C' * q ≤ Fsq act q) (hC' : 0 ≤ C') {q : ℝ}
    (hq : s0 ^ 2 ≤ q) :
    C' * γ ^ 2 * (s0 ^ 2 / (s0 ^ 2 + ε)) ≤ preFsq act ε γ q := by
  have hq0 : 0 ≤ q := (sq_nonneg s0).trans hq
  have hr := ratio_mono hε (sq_nonneg s0) hq
  obtain ⟨hr0, _⟩ := ratio_mem hε hq0
  unfold preFsq
  calc C' * γ ^ 2 * (s0 ^ 2 / (s0 ^ 2 + ε)) ≤ C' * γ ^ 2 * (q / (q + ε)) := by gcongr
    _ = C' * (γ ^ 2 * (q / (q + ε))) := by ring
    _ ≤ Fsq act (γ ^ 2 * (q / (q + ε))) := hlow _ (by positivity)

/-- Additive lower bound for a fixed multiplier c: q_l ≥ s0² + l c² C' γ² (s0²/(s0² + ε)). -/
lemma preQ_lower_fixed (hε : 0 ≤ ε) (hlow : ∀ q, 0 ≤ q → C' * q ≤ Fsq act q) (hC' : 0 ≤ C')
    (c : ℝ) (l : ℕ) :
    s0 ^ 2 + l * c ^ 2 * (C' * γ ^ 2 * (s0 ^ 2 / (s0 ^ 2 + ε))) ≤ preQ act ε γ s0 c l := by
  induction l with
  | zero => simp [preQ_zero]
  | succ l ih =>
      have hl := preFsq_ge (γ := γ) hε hlow hC' (sq_le_preQ act ε γ s0 c l)
      have hc2 := sq_nonneg c
      rw [preQ_succ]
      push_cast
      nlinarith [mul_le_mul_of_nonneg_left hl hc2]

/-- Additive upper bound for a fixed multiplier c: q_l ≤ s0² + l c² C γ². -/
lemma preQ_upper_fixed (hε : 0 ≤ ε) (hup : ∀ q, 0 ≤ q → Fsq act q ≤ C * q) (c : ℝ) (l : ℕ) :
    preQ act ε γ s0 c l ≤ s0 ^ 2 + l * c ^ 2 * (C * γ ^ 2) := by
  induction l with
  | zero => simp [preQ_zero]
  | succ l ih =>
      have hu := preFsq_le (γ := γ) hε hup (preQ_nonneg act ε γ s0 c l)
      have hc2 := sq_nonneg c
      rw [preQ_succ]
      push_cast
      nlinarith [mul_le_mul_of_nonneg_left hu hc2]

/-- **The pre-norm depth sandwich** (engine multiplier c = c0 L^-α, any real α, ε ≥ 0, L ≥ 1 blocks, l ≤ L): when
    C' q ≤ F(q) ≤ C q on q ≥ 0,
    s0² + l (L^-α)² c0² C' γ² s0²/(s0² + ε) ≤ q_l ≤ s0² + l (L^-α)² c0² C γ².
    The growth is additive in l, not exponential. -/
theorem preQ_sandwich (hε : 0 ≤ ε) (hlow : ∀ q, 0 ≤ q → C' * q ≤ Fsq act q)
    (hup : ∀ q, 0 ≤ q → Fsq act q ≤ C * q) (hC' : 0 ≤ C') (c0 α : ℝ) {L : ℕ} (_hL : 1 ≤ L)
    {l : ℕ} (_hl : l ≤ L) :
    s0 ^ 2 + l * ((L : ℝ) ^ (-α)) ^ 2 * (c0 ^ 2 * (C' * γ ^ 2 * (s0 ^ 2 / (s0 ^ 2 + ε))))
      ≤ preQ act ε γ s0 (c0 * (L : ℝ) ^ (-α)) l ∧
    preQ act ε γ s0 (c0 * (L : ℝ) ^ (-α)) l
      ≤ s0 ^ 2 + l * ((L : ℝ) ^ (-α)) ^ 2 * (c0 ^ 2 * (C * γ ^ 2)) := by
  have h1 := preQ_lower_fixed (γ := γ) (s0 := s0) hε hlow hC' (c0 * (L : ℝ) ^ (-α)) l
  have h2 := preQ_upper_fixed (γ := γ) (s0 := s0) hε hup (c0 * (L : ℝ) ^ (-α)) l
  constructor
  · calc _ = s0 ^ 2 + l * (c0 * (L : ℝ) ^ (-α)) ^ 2 * (C' * γ ^ 2 * (s0 ^ 2 / (s0 ^ 2 + ε))) := by
          ring
      _ ≤ _ := h1
  · calc _ ≤ s0 ^ 2 + l * (c0 * (L : ℝ) ^ (-α)) ^ 2 * (C * γ ^ 2) := h2
      _ = _ := by ring

/-- l (L^-α)² ≤ 1 for l ≤ L, L ≥ 1 and α ≥ ½. -/
lemma len_sq_le_one {L : ℕ} (hL : 1 ≤ L) {l : ℕ} (hl : l ≤ L) {α : ℝ} (hα : 1 / 2 ≤ α) :
    (l : ℝ) * ((L : ℝ) ^ (-α)) ^ 2 ≤ 1 := by
  have h := len_mul_gamma hL α 1
  have hexp : (L : ℝ) ^ (1 - 2 * α) ≤ 1 :=
    Real.rpow_le_one_of_one_le_of_nonpos (by exact_mod_cast hL) (by linarith)
  have hlL : (l : ℝ) ≤ L := by exact_mod_cast hl
  have hsq : 0 ≤ ((L : ℝ) ^ (-α)) ^ 2 := sq_nonneg _
  calc (l : ℝ) * ((L : ℝ) ^ (-α)) ^ 2 ≤ (L : ℝ) * ((L : ℝ) ^ (-α)) ^ 2 := by gcongr
    _ = (L : ℝ) * (((L : ℝ) ^ (-α)) ^ 2 * 1) := by ring
    _ = 1 * (L : ℝ) ^ (1 - 2 * α) := h
    _ ≤ 1 := by linarith

/-- **Depth-uniform bound for α ≥ ½**: with c = c0 L^-α, every l ≤ L, every L ≥ 1:
    q_l ≤ s0² + c0² C γ². The pre-norm stream's mean square is bounded uniformly in the depth, additively. -/
theorem preQ_bounded (hε : 0 ≤ ε) (hup : ∀ q, 0 ≤ q → Fsq act q ≤ C * q) (c0 : ℝ) {α : ℝ}
    (hα : 1 / 2 ≤ α) {L : ℕ} (hL : 1 ≤ L) {l : ℕ} (hl : l ≤ L) :
    preQ act ε γ s0 (c0 * (L : ℝ) ^ (-α)) l ≤ s0 ^ 2 + c0 ^ 2 * (C * γ ^ 2) := by
  have h2 := preQ_upper_fixed (γ := γ) (s0 := s0) hε hup (c0 * (L : ℝ) ^ (-α)) l
  have hC := upper_const_nonneg hup
  have hK : 0 ≤ c0 ^ 2 * (C * γ ^ 2) := by positivity
  have hlen := len_sq_le_one hL hl hα
  calc _ ≤ _ := h2
    _ = s0 ^ 2 + ((l : ℝ) * ((L : ℝ) ^ (-α)) ^ 2) * (c0 ^ 2 * (C * γ ^ 2)) := by ring
    _ ≤ s0 ^ 2 + 1 * (c0 ^ 2 * (C * γ ^ 2)) := by gcongr
    _ = _ := by ring

/-- **Divergence for α < ½**: with c = c0 L^-α, s0, c0, γ ≠ 0 and F(q) ≥ C' q (C' > 0), the stream's mean square after L
    blocks exceeds every bound for L large enough (lower bound s0² + c0² C' γ² (s0²/(s0² + ε)) L^(1-2α)). -/
theorem preQ_diverges {c0 : ℝ} (hε : 0 ≤ ε) (hs0 : s0 ≠ 0) (hc0 : c0 ≠ 0) (hγ : γ ≠ 0)
    (hC' : 0 < C') (hlow : ∀ q, 0 ≤ q → C' * q ≤ Fsq act q) {α : ℝ} (hα : α < 1 / 2) (B : ℝ) :
    ∃ L0 : ℕ, ∀ L : ℕ, L0 ≤ L → 1 ≤ L →
      B < preQ act ε γ s0 (c0 * (L : ℝ) ^ (-α)) L := by
  have hs2 : 0 < s0 ^ 2 := by positivity
  have hr : 0 < s0 ^ 2 / (s0 ^ 2 + ε) := div_pos hs2 (by linarith)
  set K := c0 ^ 2 * (C' * γ ^ 2 * (s0 ^ 2 / (s0 ^ 2 + ε))) with hK
  have hKpos : 0 < K := by positivity
  have hexp : Tendsto (fun L : ℕ => (L : ℝ) ^ (1 - 2 * α)) atTop atTop :=
    (tendsto_rpow_atTop (by linarith)).comp tendsto_natCast_atTop_atTop
  obtain ⟨L0, hL0⟩ := (hexp.eventually_gt_atTop (B / K)).exists_forall_of_atTop
  refine ⟨L0, fun L hL hL1 => ?_⟩
  have hlow' := preQ_lower_fixed (γ := γ) (s0 := s0) hε hlow hC'.le (c0 * (L : ℝ) ^ (-α)) L
  have hlen : (L : ℝ) * ((L : ℝ) ^ (-α)) ^ 2 = (L : ℝ) ^ (1 - 2 * α) := by
    have := len_mul_gamma hL1 α 1
    linarith
  have hx : B / K < (L : ℝ) ^ (1 - 2 * α) := hL0 L hL
  rw [div_lt_iff₀ hKpos] at hx
  calc B < s0 ^ 2 + (L : ℝ) ^ (1 - 2 * α) * K := by nlinarith
    _ = s0 ^ 2 + (L : ℝ) * ((L : ℝ) ^ (-α)) ^ 2 * K := by rw [hlen]
    _ = s0 ^ 2 + L * (c0 * (L : ℝ) ^ (-α)) ^ 2 * (C' * γ ^ 2 * (s0 ^ 2 / (s0 ^ 2 + ε))) := by
        rw [hK]
        ring
    _ ≤ _ := hlow'

end Sandwich

section Eps0

variable (act : ℝ → ℝ) (γ s0 c : ℝ)

/-- For ε = 0 and q ≠ 0 the bounded ratio is 1: F_0(q) = Fsq act (γ²). -/
lemma preFsq_eps0 {q : ℝ} (hq : q ≠ 0) : preFsq act 0 γ q = Fsq act (γ ^ 2) := by
  unfold preFsq
  rw [add_zero, div_self hq, mul_one]

/-- **Exactly linear growth for ε = 0**: for s0 ≠ 0, every c and l, q_l = s0² + l c² Fsq act (γ²). -/
theorem preQ_eps0 (hs0 : s0 ≠ 0) (l : ℕ) :
    preQ act 0 γ s0 c l = s0 ^ 2 + l * c ^ 2 * Fsq act (γ ^ 2) := by
  have hs2 : 0 < s0 ^ 2 := by positivity
  induction l with
  | zero => simp [preQ_zero]
  | succ l ih =>
      have hne : preQ act 0 γ s0 c l ≠ 0 := (hs2.trans_le (sq_le_preQ act 0 γ s0 c l)).ne'
      rw [preQ_succ, preFsq_eps0 act γ hne, ih]
      push_cast
      ring

/-- ε = 0 and α = ½ (c = c0 L^(-1/2)): q_L = s0² + c0² Fsq act (γ²), independent of the depth L ≥ 1. -/
theorem preQ_alpha_half_eps0 (hs0 : s0 ≠ 0) (c0 : ℝ) {L : ℕ} (hL : 1 ≤ L) :
    preQ act 0 γ s0 (c0 * (L : ℝ) ^ (-(1 / 2 : ℝ))) L = s0 ^ 2 + c0 ^ 2 * Fsq act (γ ^ 2) := by
  have hLpos : (0 : ℝ) < L := by exact_mod_cast hL
  have hsq : ((L : ℝ) ^ (-(1 / 2 : ℝ))) ^ 2 = (L : ℝ)⁻¹ := by
    rw [← Real.rpow_natCast, ← Real.rpow_mul hLpos.le]
    norm_num
    exact Real.rpow_neg_one _
  rw [preQ_eps0 act γ s0 _ hs0, mul_pow, hsq]
  field_simp

end Eps0

section Relu

/-- relu: F_ε(q) = γ² (q/(q + ε))/2 for q, ε ≥ 0. -/
theorem preFsq_relu {ε : ℝ} (hε : 0 ≤ ε) (γ : ℝ) {q : ℝ} (hq : 0 ≤ q) :
    preFsq Ops.relu ε γ q = γ ^ 2 * (q / (q + ε)) / 2 := by
  obtain ⟨hr0, _⟩ := ratio_mem hε hq
  unfold preFsq
  rw [Fsq_relu (by positivity)]

/-- relu, ε = 0: q_l = s0² + l c² γ²/2 exactly (s0 ≠ 0). -/
theorem preQ_relu_eps0 (γ s0 c : ℝ) (hs0 : s0 ≠ 0) (l : ℕ) :
    preQ Ops.relu 0 γ s0 c l = s0 ^ 2 + l * c ^ 2 * γ ^ 2 / 2 := by
  rw [preQ_eps0 Ops.relu γ s0 c hs0, Fsq_relu (sq_nonneg γ)]
  ring

end Relu

end TensorEngine.Programs.PreNorm
