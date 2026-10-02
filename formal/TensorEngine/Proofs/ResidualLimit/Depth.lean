/- The limit recursion of a residual stream's mean square, q_(l+1) = q_l + γ F(q_l), and its dependence on depth.
   With the engine's multiplier c = L^-α and γ = c² σ², l ≤ L blocks: bounded uniformly in L when α ≥ ½ and
   F(q) ≤ C q (relu, tanh, any Lipschitz act with act 0 = 0); exactly q_0 (1 + γ/2)^l for relu; unbounded in L for
   α < ½ when F(q) ≥ C' q > 0. -/
import Mathlib

open Filter Topology

noncomputable section

namespace TensorEngine.Programs.ResNet

/-- q_0 = q0, q_(l+1) = q_l + γ F(q_l). -/
def qrec (q0 γ : ℝ) (F : ℝ → ℝ) : ℕ → ℝ
  | 0 => q0
  | l + 1 => qrec q0 γ F l + γ * F (qrec q0 γ F l)

section Rec

variable {q0 γ C : ℝ} {F : ℝ → ℝ}

lemma qrec_zero : qrec q0 γ F 0 = q0 := rfl
lemma qrec_succ (l : ℕ) : qrec q0 γ F (l + 1) = qrec q0 γ F l + γ * F (qrec q0 γ F l) := rfl

lemma qrec_nonneg (hq0 : 0 ≤ q0) (hγ : 0 ≤ γ) (hF : ∀ q, 0 ≤ q → 0 ≤ F q) (l : ℕ) : 0 ≤ qrec q0 γ F l := by
  induction l with
  | zero => exact hq0
  | succ l ih => rw [qrec_succ]; exact add_nonneg ih (mul_nonneg hγ (hF _ ih))

/-- Upper bound for F(q) ≤ C q: q_l ≤ q0 (1 + γ C)^l. -/
lemma qrec_le_pow (hq0 : 0 ≤ q0) (hγ : 0 ≤ γ) (hC : 0 ≤ C) (hF0 : ∀ q, 0 ≤ q → 0 ≤ F q)
    (hF : ∀ q, 0 ≤ q → F q ≤ C * q) (l : ℕ) : qrec q0 γ F l ≤ q0 * (1 + γ * C) ^ l := by
  induction l with
  | zero => simp [qrec_zero]
  | succ l ih =>
      have hq := qrec_nonneg hq0 hγ hF0 l
      rw [qrec_succ, pow_succ, ← mul_assoc]
      calc qrec q0 γ F l + γ * F (qrec q0 γ F l)
          ≤ qrec q0 γ F l + γ * (C * qrec q0 γ F l) := by
            gcongr; exact hF _ hq
        _ = qrec q0 γ F l * (1 + γ * C) := by ring
        _ ≤ q0 * (1 + γ * C) ^ l * (1 + γ * C) :=
            mul_le_mul_of_nonneg_right ih (by positivity)

/-- Lower bound for F(q) ≥ C' q: q_l ≥ q0 (1 + γ C')^l. -/
lemma pow_le_qrec (hq0 : 0 ≤ q0) (hγ : 0 ≤ γ) (hC : 0 ≤ C) (hF0 : ∀ q, 0 ≤ q → 0 ≤ F q)
    (hF : ∀ q, 0 ≤ q → C * q ≤ F q) (l : ℕ) : q0 * (1 + γ * C) ^ l ≤ qrec q0 γ F l := by
  induction l with
  | zero => simp [qrec_zero]
  | succ l ih =>
      have hq := qrec_nonneg hq0 hγ hF0 l
      rw [qrec_succ, pow_succ, ← mul_assoc]
      calc q0 * (1 + γ * C) ^ l * (1 + γ * C) ≤ qrec q0 γ F l * (1 + γ * C) :=
            mul_le_mul_of_nonneg_right ih (by positivity)
        _ = qrec q0 γ F l + γ * (C * qrec q0 γ F l) := by ring
        _ ≤ qrec q0 γ F l + γ * F (qrec q0 γ F l) := by
            gcongr; exact hF _ hq

/-- Exact form for F(q) = C q: q_l = q0 (1 + γ C)^l. -/
lemma qrec_linear (hF : ∀ q, F q = C * q) (l : ℕ) : qrec q0 γ F l = q0 * (1 + γ * C) ^ l := by
  induction l with
  | zero => simp [qrec_zero]
  | succ l ih => rw [qrec_succ, ih, hF, pow_succ]; ring

end Rec

section Depth

variable {q0 σ2 C : ℝ} {F : ℝ → ℝ}

/-- Depth-uniform bound: γ = c² σ², l ≤ L, c² L ≤ 1 (the engine's multiplier c = L^-α with α ≥ ½):
    q_l ≤ q0 exp(σ² C). -/
lemma qrec_depth_bound (hq0 : 0 ≤ q0) (hσ : 0 ≤ σ2) (hC : 0 ≤ C) (hF0 : ∀ q, 0 ≤ q → 0 ≤ F q)
    (hF : ∀ q, 0 ≤ q → F q ≤ C * q) {c : ℝ} {L : ℕ} (hcL : c ^ 2 * L ≤ 1) {l : ℕ} (hl : l ≤ L) :
    qrec q0 (c ^ 2 * σ2) F l ≤ q0 * Real.exp (σ2 * C) := by
  have hγ : 0 ≤ c ^ 2 * σ2 := mul_nonneg (sq_nonneg c) hσ
  refine (qrec_le_pow hq0 hγ hC hF0 hF l).trans ?_
  refine mul_le_mul_of_nonneg_left ?_ hq0
  calc (1 + c ^ 2 * σ2 * C) ^ l ≤ Real.exp (c ^ 2 * σ2 * C) ^ l :=
        pow_le_pow_left₀ (by positivity) (by linarith [Real.add_one_le_exp (c ^ 2 * σ2 * C)]) l
    _ = Real.exp (l * (c ^ 2 * σ2 * C)) := by rw [← Real.exp_nat_mul]
    _ ≤ Real.exp (σ2 * C) := by
        apply Real.exp_le_exp.2
        have hlL : (l : ℝ) ≤ L := by exact_mod_cast hl
        have h1 : (l : ℝ) * c ^ 2 ≤ 1 := by nlinarith [sq_nonneg c]
        nlinarith [mul_nonneg hσ hC]

end Depth

section Diverge

/-- Divergence below α = ½: for γ = σ² L^(-2α), F(q) ≥ C q, q0 > 0, C σ² > 0, the stream after L blocks is
    ≥ q0 (1 + C σ² L^(1 - 2α)), which exceeds every bound as L → ∞ when α < ½. -/
lemma qrec_diverges {q0 σ2 C α : ℝ} {F : ℝ → ℝ} (hq0 : 0 < q0) (hσ : 0 < σ2) (hC : 0 < C)
    (hF0 : ∀ q, 0 ≤ q → 0 ≤ F q) (hF : ∀ q, 0 ≤ q → C * q ≤ F q) (hα : α < 1 / 2) (B : ℝ) :
    ∃ L0 : ℕ, ∀ L : ℕ, L0 ≤ L → 1 ≤ L →
      B < qrec q0 (((L : ℝ) ^ (-α)) ^ 2 * σ2) F L := by
  have hexp : Tendsto (fun L : ℕ => (L : ℝ) ^ (1 - 2 * α)) atTop atTop :=
    (tendsto_rpow_atTop (by linarith)).comp tendsto_natCast_atTop_atTop
  obtain ⟨L0, hL0⟩ := (hexp.eventually_gt_atTop (B / (q0 * (C * σ2)))).exists_forall_of_atTop
  refine ⟨L0, fun L hL hL1 => ?_⟩
  have hLpos : (0 : ℝ) < L := by exact_mod_cast hL1
  set γ := ((L : ℝ) ^ (-α)) ^ 2 * σ2 with hγ
  have hγ0 : 0 ≤ γ := by positivity
  have hlow := pow_le_qrec hq0.le hγ0 hC.le hF0 hF L
  have hber := one_add_mul_le_pow (show (-2 : ℝ) ≤ γ * C by nlinarith [mul_pos hC hσ, Real.rpow_pos_of_pos hLpos (-α)]) L
  have hcL : (L : ℝ) * γ = σ2 * (L : ℝ) ^ (1 - 2 * α) := by
    rw [hγ, ← Real.rpow_natCast, ← Real.rpow_mul hLpos.le]
    have : (L : ℝ) ^ (1 - 2 * α) = (L : ℝ) ^ (1 : ℝ) * (L : ℝ) ^ (-α * 2) := by
      rw [← Real.rpow_add hLpos]; ring_nf
    rw [this, Real.rpow_one]
    simp only [Nat.cast_ofNat]
    ring
  have h3 : B < q0 * (1 + L * (γ * C)) := by
    have := hL0 L hL
    have hq : B / (q0 * (C * σ2)) < (L : ℝ) ^ (1 - 2 * α) := this
    rw [div_lt_iff₀ (by positivity)] at hq
    nlinarith [mul_pos hq0 hC]
  calc B < q0 * (1 + L * (γ * C)) := h3
    _ ≤ q0 * (1 + γ * C) ^ L := mul_le_mul_of_nonneg_left hber hq0.le
    _ ≤ _ := hlow

end Diverge


section Sandwich

/-- With the engine's multiplier c = L^-α: L γ = σ² L^(1 − 2α) (γ = c² σ²). -/
lemma len_mul_gamma {L : ℕ} (hL : 1 ≤ L) (α σ2 : ℝ) :
    (L : ℝ) * (((L : ℝ) ^ (-α)) ^ 2 * σ2) = σ2 * (L : ℝ) ^ (1 - 2 * α) := by
  have hLpos : (0 : ℝ) < L := by exact_mod_cast hL
  rw [← Real.rpow_natCast, ← Real.rpow_mul hLpos.le]
  have : (L : ℝ) ^ (1 - 2 * α) = (L : ℝ) ^ (1 : ℝ) * (L : ℝ) ^ (-α * (2 : ℕ)) := by
    rw [← Real.rpow_add hLpos]; push_cast; ring_nf
  rw [this, Real.rpow_one]
  ring

/-- **The depth sandwich** (engine multiplier c = L^-α, any real α, L ≥ 1 blocks): when C' q ≤ F(q) ≤ C q on q ≥ 0,
    q0 (1 + C' σ² (l/L) L^(1−2α)) ≤ q_l ≤ q0 exp(C σ² (l/L) L^(1−2α)) for every l ≤ L; in particular at l = L the
    stream's growth is governed by the exponent L^(1−2α), the engine's depth coefficient of the stack
    `residual_depth_bound`. -/
theorem qrec_sandwich {q0 σ2 C' C α : ℝ} {F : ℝ → ℝ} (hq0 : 0 ≤ q0) (hσ : 0 ≤ σ2) (hC' : 0 ≤ C')
    (hF0 : ∀ q, 0 ≤ q → 0 ≤ F q) (hlow : ∀ q, 0 ≤ q → C' * q ≤ F q) (hup : ∀ q, 0 ≤ q → F q ≤ C * q)
    {L : ℕ} (hL : 1 ≤ L) {l : ℕ} (hl : l ≤ L) :
    q0 * (1 + C' * σ2 * ((l : ℝ) / L) * (L : ℝ) ^ (1 - 2 * α))
      ≤ qrec q0 (((L : ℝ) ^ (-α)) ^ 2 * σ2) F l ∧
    qrec q0 (((L : ℝ) ^ (-α)) ^ 2 * σ2) F l
      ≤ q0 * Real.exp (C * σ2 * ((l : ℝ) / L) * (L : ℝ) ^ (1 - 2 * α)) := by
  have hLpos : (0 : ℝ) < L := by exact_mod_cast hL
  set γ := ((L : ℝ) ^ (-α)) ^ 2 * σ2 with hγ
  have hγ0 : 0 ≤ γ := by positivity
  have hlγ : (l : ℝ) * γ = σ2 * ((l : ℝ) / L) * (L : ℝ) ^ (1 - 2 * α) := by
    have := len_mul_gamma hL α σ2
    rw [← hγ] at this
    have h2 : (l : ℝ) * γ = ((l : ℝ) / L) * ((L : ℝ) * γ) := by field_simp
    rw [h2, this]; ring
  have hC : 0 ≤ C := by
    have h1 := hup 1 zero_le_one
    have h2 := hlow 1 zero_le_one
    have h3 := hF0 1 zero_le_one
    nlinarith
  constructor
  · have hlowq := pow_le_qrec hq0 hγ0 hC' hF0 hlow l
    have hber := one_add_mul_le_pow (show (-2 : ℝ) ≤ γ * C' by have := mul_nonneg hγ0 hC'; linarith) l
    calc q0 * (1 + C' * σ2 * ((l : ℝ) / L) * (L : ℝ) ^ (1 - 2 * α))
        = q0 * (1 + l * (γ * C')) := by rw [← mul_assoc _ γ, show (l : ℝ) * γ = _ from hlγ]; ring
      _ ≤ q0 * (1 + γ * C') ^ l := mul_le_mul_of_nonneg_left hber hq0
      _ ≤ _ := hlowq
  · refine (qrec_le_pow hq0 hγ0 hC hF0 hup l).trans ?_
    refine mul_le_mul_of_nonneg_left ?_ hq0
    calc (1 + γ * C) ^ l ≤ Real.exp (γ * C) ^ l :=
          pow_le_pow_left₀ (by positivity) (by linarith [Real.add_one_le_exp (γ * C)]) l
      _ = Real.exp (l * (γ * C)) := by rw [← Real.exp_nat_mul]
      _ = _ := by
          congr 1
          rw [← mul_assoc, hlγ]; ring

end Sandwich

end TensorEngine.Programs.ResNet
