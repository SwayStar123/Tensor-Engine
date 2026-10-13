/- The executed Adam step u_t = (m_t / (1 - b1^t)) / (√(v_t / (1 - b2^t)) + ε) beyond step 1 (zero-initialised EMAs
   m ← b1 m + (1 - b1) g, v ← b2 v + (1 - b2) g²):

   * EMA envelope: lo ≤ x_t ≤ hi for all t ⇒ (1 - β^t) lo ≤ e_t ≤ (1 - β^t) hi;
   * a constant gradient g gives u_t = g / (|g| + ε) exactly at every step;
   * gradients of one sign with 0 < g_min ≤ g_t ≤ g_max give g_min / (g_max + ε) ≤ u_t ≤ g_max / (g_min + ε);
   * the general bound of `adam_step_bound` is at most (1 - b1) / ((1 - b1/√b2) √(1 - b2)) for every t when b1² < b2;
   * a gradient whose direction is fixed across steps, g_t = α_t G: m_t = G m^α_t, v_t = G² v^α_t, and the step is
     m̂^α G / (|G| √v̂^α + ε); at ε = 0 it is sign(G) · ρ_t with ρ_t = m̂^α / √v̂^α (the step-1 sign update scaled). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Algebra.Field.GeomSum
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Finset.Basic
import Mathlib.Basic.Real.Sign
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp

namespace TensorEngine.AttnCalc2

/-- EMA envelope. -/
theorem ema_envelope (β : ℝ) (h0 : 0 ≤ β) (h1 : β ≤ 1) (x e : ℕ → ℝ) (lo hi : ℝ) (he0 : e 0 = 0)
    (hrec : ∀ t, e (t + 1) = β * e t + (1 - β) * x t) (hx : ∀ t, lo ≤ x t ∧ x t ≤ hi) :
    ∀ t, (1 - β ^ t) * lo ≤ e t ∧ e t ≤ (1 - β ^ t) * hi := by
  intro t
  induction t with
  | zero => simp [he0]
  | succ t ih =>
    rw [hrec t, pow_succ]
    obtain ⟨hl, hh⟩ := hx t
    obtain ⟨il, ih'⟩ := ih
    have a1 := mul_le_mul_of_nonneg_left il h0
    have a2 := mul_le_mul_of_nonneg_left ih' h0
    have a3 := mul_le_mul_of_nonneg_left hl (sub_nonneg.2 h1)
    have a4 := mul_le_mul_of_nonneg_left hh (sub_nonneg.2 h1)
    constructor <;> nlinarith

lemma one_sub_pow_pos (β : ℝ) (h0 : 0 ≤ β) (h1 : β < 1) (n : ℕ) : 0 < 1 - β ^ (n + 1) := by
  have : β ^ (n + 1) < 1 := pow_lt_one₀ h0 h1 (Nat.succ_ne_zero n)
  linarith

/-- A constant gradient: the bias-corrected moments are g and g², so u = g / (|g| + ε) at every step. -/
theorem adam_constant (b1 b2 ε : ℝ) (hb1 : 0 ≤ b1) (hb1' : b1 < 1) (hb2 : 0 < b2) (hb2' : b2 < 1)
    (g : ℝ) (m v : ℕ → ℝ) (hm0 : m 0 = 0) (hv0 : v 0 = 0)
    (hm : ∀ t, m (t + 1) = b1 * m t + (1 - b1) * g) (hv : ∀ t, v (t + 1) = b2 * v t + (1 - b2) * g ^ 2)
    (n : ℕ) :
    m (n + 1) / (1 - b1 ^ (n + 1)) / (Real.sqrt (v (n + 1) / (1 - b2 ^ (n + 1))) + ε) = g / (|g| + ε) := by
  have em := ema_envelope b1 hb1 hb1'.le (fun _ => g) m g g hm0 hm (fun _ => ⟨le_rfl, le_rfl⟩) (n + 1)
  have ev := ema_envelope b2 hb2.le hb2'.le (fun _ => g ^ 2) v (g ^ 2) (g ^ 2) hv0 hv
    (fun _ => ⟨le_rfl, le_rfl⟩) (n + 1)
  have hm' : m (n + 1) = (1 - b1 ^ (n + 1)) * g := le_antisymm em.2 em.1
  have hv' : v (n + 1) = (1 - b2 ^ (n + 1)) * g ^ 2 := le_antisymm ev.2 ev.1
  have p1 := one_sub_pow_pos b1 hb1 hb1' n
  have p2 := one_sub_pow_pos b2 hb2.le hb2' n
  rw [hm', hv', mul_div_cancel_left₀ _ p1.ne', mul_div_cancel_left₀ _ p2.ne', Real.sqrt_sq_eq_abs]

/-- Gradients of one sign in [g_min, g_max], g_min > 0: g_min / (g_max + ε) ≤ u ≤ g_max / (g_min + ε). -/
theorem adam_same_sign (b1 b2 ε : ℝ) (hb1 : 0 ≤ b1) (hb1' : b1 < 1) (hb2 : 0 < b2) (hb2' : b2 < 1) (hε : 0 ≤ ε)
    (g m v : ℕ → ℝ) (hm0 : m 0 = 0) (hv0 : v 0 = 0)
    (hm : ∀ t, m (t + 1) = b1 * m t + (1 - b1) * g t) (hv : ∀ t, v (t + 1) = b2 * v t + (1 - b2) * g t ^ 2)
    (gmin gmax : ℝ) (hpos : 0 < gmin) (hg : ∀ t, gmin ≤ g t ∧ g t ≤ gmax) (n : ℕ) :
    gmin / (gmax + ε) ≤ m (n + 1) / (1 - b1 ^ (n + 1)) / (Real.sqrt (v (n + 1) / (1 - b2 ^ (n + 1))) + ε) ∧
      m (n + 1) / (1 - b1 ^ (n + 1)) / (Real.sqrt (v (n + 1) / (1 - b2 ^ (n + 1))) + ε) ≤ gmax / (gmin + ε) := by
  have p1 := one_sub_pow_pos b1 hb1 hb1' n
  have p2 := one_sub_pow_pos b2 hb2.le hb2' n
  have em := ema_envelope b1 hb1 hb1'.le g m gmin gmax hm0 hm hg (n + 1)
  have hg2 : ∀ t, gmin ^ 2 ≤ g t ^ 2 ∧ g t ^ 2 ≤ gmax ^ 2 := fun t =>
    ⟨pow_le_pow_left₀ hpos.le (hg t).1 2, pow_le_pow_left₀ (hpos.le.trans (hg t).1) (hg t).2 2⟩
  have ev := ema_envelope b2 hb2.le hb2'.le (fun t => g t ^ 2) v (gmin ^ 2) (gmax ^ 2) hv0 hv hg2 (n + 1)
  have hgmax : gmin ≤ gmax := (hg 0).1.trans (hg 0).2
  -- bias-corrected moments in the envelope
  have mlo : gmin ≤ m (n + 1) / (1 - b1 ^ (n + 1)) := by rw [le_div_iff₀ p1]; linarith [em.1]
  have mhi : m (n + 1) / (1 - b1 ^ (n + 1)) ≤ gmax := by rw [div_le_iff₀ p1]; linarith [em.2]
  have vlo : gmin ^ 2 ≤ v (n + 1) / (1 - b2 ^ (n + 1)) := by rw [le_div_iff₀ p2]; linarith [ev.1]
  have vhi : v (n + 1) / (1 - b2 ^ (n + 1)) ≤ gmax ^ 2 := by rw [div_le_iff₀ p2]; linarith [ev.2]
  have slo : gmin ≤ Real.sqrt (v (n + 1) / (1 - b2 ^ (n + 1))) := by
    rw [← Real.sqrt_sq hpos.le]; exact Real.sqrt_le_sqrt vlo
  have shi : Real.sqrt (v (n + 1) / (1 - b2 ^ (n + 1))) ≤ gmax := by
    rw [← Real.sqrt_sq (hpos.le.trans hgmax)]; exact Real.sqrt_le_sqrt vhi
  have d1 : 0 < gmin + ε := by linarith
  constructor
  · exact div_le_div₀ (hpos.le.trans mlo) mlo (by linarith) (by linarith)
  · exact div_le_div₀ (hpos.le.trans hgmax) mhi d1 (by linarith)

/-- The general bound of `adam_step_bound` is at most its t → ∞ value (1 - b1) / ((1 - b1/√b2) √(1 - b2)) when
    b1² < b2. -/
theorem adam_bound_uniform (b1 b2 : ℝ) (hb1 : 0 ≤ b1) (hb2 : 0 < b2) (hb2' : b2 < 1) (hsq : b1 ^ 2 < b2) (n : ℕ) :
    (1 - b1) / (1 - b1 ^ (n + 1)) * Real.sqrt ((1 - b2 ^ (n + 1)) / (1 - b2))
        * ∑ k ∈ Finset.range (n + 1), (b1 / Real.sqrt b2) ^ k
      ≤ (1 - b1) / ((1 - b1 / Real.sqrt b2) * Real.sqrt (1 - b2)) := by
  have hs : 0 < Real.sqrt b2 := Real.sqrt_pos.mpr hb2
  have hs1 : Real.sqrt b2 < 1 := by rw [Real.sqrt_lt' one_pos]; simpa using hb2'
  have hlt : b1 < Real.sqrt b2 := by
    rw [show b1 = Real.sqrt (b1 ^ 2) from (Real.sqrt_sq hb1).symm]
    exact Real.sqrt_lt_sqrt (sq_nonneg _) hsq
  set r := b1 / Real.sqrt b2 with hr
  have hr0 : 0 ≤ r := div_nonneg hb1 hs.le
  have hr1 : r < 1 := by rw [hr, div_lt_one hs]; exact hlt
  have hb1r : b1 ≤ r := by
    rw [hr, le_div_iff₀ hs]; nlinarith
  have hb1' : b1 < 1 := hlt.trans hs1
  have p1 := one_sub_pow_pos b1 hb1 hb1' n
  have hgeom : ∑ k ∈ Finset.range (n + 1), r ^ k = (1 - r ^ (n + 1)) / (1 - r) := by
    rw [geom_sum_eq hr1.ne, ← neg_div_neg_eq]; congr 1 <;> ring
  have hpow : b1 ^ (n + 1) ≤ r ^ (n + 1) := pow_le_pow_left₀ hb1 hb1r _
  have hfac : (1 - b1) / (1 - b1 ^ (n + 1)) * ((1 - r ^ (n + 1)) / (1 - r)) ≤ (1 - b1) / (1 - r) := by
    rw [div_mul_div_comm, div_le_div_iff₀ (mul_pos p1 (by linarith)) (by linarith)]
    have : (1 - r ^ (n + 1)) ≤ (1 - b1 ^ (n + 1)) := by linarith
    have h1b : 0 ≤ 1 - b1 := by linarith
    nlinarith [mul_le_mul_of_nonneg_left this (mul_nonneg h1b (sub_nonneg.2 hr1.le))]
  have hsqrt : Real.sqrt ((1 - b2 ^ (n + 1)) / (1 - b2)) ≤ 1 / Real.sqrt (1 - b2) := by
    rw [Real.sqrt_div' _ (by linarith), div_le_div_iff_of_pos_right (Real.sqrt_pos.mpr (by linarith))]
    rw [Real.sqrt_le_one]
    have : 0 ≤ b2 ^ (n + 1) := pow_nonneg hb2.le _
    linarith
  have hS0 : 0 ≤ Real.sqrt ((1 - b2 ^ (n + 1)) / (1 - b2)) := Real.sqrt_nonneg _
  have hF0 : 0 ≤ (1 - b1) / (1 - r) := div_nonneg (by linarith) (by linarith)
  rw [hgeom]
  calc (1 - b1) / (1 - b1 ^ (n + 1)) * Real.sqrt ((1 - b2 ^ (n + 1)) / (1 - b2)) * ((1 - r ^ (n + 1)) / (1 - r))
      = ((1 - b1) / (1 - b1 ^ (n + 1)) * ((1 - r ^ (n + 1)) / (1 - r)))
          * Real.sqrt ((1 - b2 ^ (n + 1)) / (1 - b2)) := by ring
    _ ≤ (1 - b1) / (1 - r) * (1 / Real.sqrt (1 - b2)) :=
        mul_le_mul hfac hsqrt hS0 hF0
    _ = (1 - b1) / ((1 - r) * Real.sqrt (1 - b2)) := by rw [div_mul_div_comm, mul_one]

/-- A gradient whose direction is fixed across steps, g_t = α_t G: the moments are G m^α and G² v^α, and the step is
    m̂^α G / (|G| √v̂^α + ε); at ε = 0, sign(G) times ρ = m̂^α / √v̂^α. -/
theorem adam_fixed_direction (b1 b2 : ℝ) (α mα vα : ℕ → ℝ) (hmα0 : mα 0 = 0) (hvα0 : vα 0 = 0)
    (hmα : ∀ t, mα (t + 1) = b1 * mα t + (1 - b1) * α t) (hvα : ∀ t, vα (t + 1) = b2 * vα t + (1 - b2) * α t ^ 2)
    (G : ℝ) (m v : ℕ → ℝ) (hm0 : m 0 = 0) (hv0 : v 0 = 0)
    (hm : ∀ t, m (t + 1) = b1 * m t + (1 - b1) * (α t * G))
    (hv : ∀ t, v (t + 1) = b2 * v t + (1 - b2) * (α t * G) ^ 2) (t : ℕ) :
    m t = G * mα t ∧ v t = G ^ 2 * vα t ∧
      (∀ ε : ℝ, m t / (1 - b1 ^ t) / (Real.sqrt (v t / (1 - b2 ^ t)) + ε)
        = mα t / (1 - b1 ^ t) * G / (|G| * Real.sqrt (vα t / (1 - b2 ^ t)) + ε)) ∧
      m t / (1 - b1 ^ t) / (Real.sqrt (v t / (1 - b2 ^ t)) + 0)
        = Real.sign G * (mα t / (1 - b1 ^ t) / Real.sqrt (vα t / (1 - b2 ^ t))) := by
  have hmt : ∀ t, m t = G * mα t := by
    intro t
    induction t with
    | zero => simp [hm0, hmα0]
    | succ t ih => rw [hm t, hmα t, ih]; ring
  have hvt : ∀ t, v t = G ^ 2 * vα t := by
    intro t
    induction t with
    | zero => simp [hv0, hvα0]
    | succ t ih => rw [hv t, hvα t, ih]; ring
  have hsq : Real.sqrt (v t / (1 - b2 ^ t)) = |G| * Real.sqrt (vα t / (1 - b2 ^ t)) := by
    rw [hvt t, mul_div_assoc, Real.sqrt_mul (sq_nonneg G), Real.sqrt_sq_eq_abs]
  refine ⟨hmt t, hvt t, fun ε => ?_, ?_⟩
  · rw [hsq, hmt t]; ring
  · rw [hsq, hmt t, add_zero]
    rcases lt_trichotomy G 0 with h | h | h
    · rw [Real.sign_of_neg h, abs_of_neg h]
      by_cases hz : Real.sqrt (vα t / (1 - b2 ^ t)) = 0
      · simp [hz]
      · field_simp
        rw [mul_div_mul_left _ _ h.ne]
    · simp [h]
    · rw [Real.sign_of_pos h, abs_of_pos h]
      by_cases hz : Real.sqrt (vα t / (1 - b2 ^ t)) = 0
      · simp [hz]
      · field_simp

end TensorEngine.AttnCalc2
