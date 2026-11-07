/- Proofs of the generated claim statements of area Recurrence (`TensorEngine/Generated/Recurrence.lean`, generated
   from `tensor_engine/claims/recurrence.py`): the gated delta rule's scan (unrolling, the contraction of its
   transition, the state bound, the read's second moment, the exact gradients of the read and of one step), the
   short causal convolution's window sum, and the bounded decay gate. One `<claim>_identity_holds` and one
   `<claim>_scaling_holds` per claim. -/
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Algebra.Field.GeomSum
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Generated.Recurrence
import TensorEngine.Proofs.Common

open MeasureTheory ProbabilityTheory

namespace TensorEngine

namespace RecurrenceProofs

/-- The line t ↦ x + t dx has derivative dx at 0. -/
lemma line_hasDerivAt (x dx : ℝ) : HasDerivAt (fun t : ℝ => x + t * dx) dx 0 := by
  simpa using ((hasDerivAt_id (0 : ℝ)).mul_const dx).const_add x

/-- ‖y - c k (k · y)‖² = ‖y‖² - c (2 - c ‖k‖²) (k · y)² for the decayed column y = α ⊙ x. -/
lemma erase_sq_sum {n : ℕ} (c : ℝ) (α k x : Fin n → ℝ) :
    ∑ i, (α i * x i - c * k i * ∑ l, k l * (α l * x l)) ^ 2
      = ∑ i, (α i * x i) ^ 2 - c * (2 - c * ∑ i, k i ^ 2) * (∑ l, k l * (α l * x l)) ^ 2 := by
  generalize hd : ∑ l, k l * (α l * x l) = d
  have h : ∑ i, (α i * x i - c * k i * d) ^ 2
      = ∑ i, (α i * x i) ^ 2 - 2 * c * d * (∑ i, k i * (α i * x i)) + c ^ 2 * d ^ 2 * ∑ i, k i ^ 2 := by
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring
  rw [h, hd]
  ring

/-- A decay bounded by amax in absolute value shrinks the squared norm by at most amax². -/
lemma decay_sq_sum_le {n : ℕ} (amax : ℝ) (α x : Fin n → ℝ) (h : ∀ i, |α i| ≤ amax) :
    ∑ i, (α i * x i) ^ 2 ≤ amax ^ 2 * ∑ i, x i ^ 2 := by
  rw [Finset.mul_sum]
  refine Finset.sum_le_sum fun i _ => ?_
  have ha : α i ^ 2 ≤ amax ^ 2 := by
    rw [← sq_abs]
    exact pow_le_pow_left₀ (abs_nonneg _) (h i) 2
  rw [mul_pow]
  exact mul_le_mul_of_nonneg_right ha (sq_nonneg _)

end RecurrenceProofs

open RecurrenceProofs

/-! ### delta_rule_unroll -/

theorem delta_rule_unroll_identity_holds : delta_rule_unroll_identity := by
  intro n m e α β k v S Φ h0 hS hΦ0 hΦ t
  have hstate : ∀ t i j, S t i j = ∑ s ∈ Finset.range t, β s * v s j * Φ t (s + 1) (k s) i := by
    intro t
    induction t with
    | zero => intro i j; simp [h0]
    | succ t ih =>
      intro i j
      rw [hS, Finset.sum_range_succ, hΦ0]
      have hrw : ∀ s ∈ Finset.range t, β s * v s j * Φ (t + 1) (s + 1) (k s) i
          = β s * v s j * (α t i * Φ t (s + 1) (k s) i
              - e * β t * k t i * ∑ l, k t l * (α t l * Φ t (s + 1) (k s) l)) := by
        intro s hs
        rw [hΦ t (s + 1) (k s) (Finset.mem_range.mp hs)]
      rw [Finset.sum_congr rfl hrw]
      simp only [ih]
      have hl : ∑ l, k t l * (α t l * ∑ s ∈ Finset.range t, β s * v s j * Φ t (s + 1) (k s) l)
          = ∑ s ∈ Finset.range t, β s * v s j * ∑ l, k t l * (α t l * Φ t (s + 1) (k s) l) := by
        simp only [Finset.mul_sum]
        rw [Finset.sum_comm]
        exact Finset.sum_congr rfl fun s _ => Finset.sum_congr rfl fun l _ => by ring
      have hr : ∑ s ∈ Finset.range t, β s * v s j * (α t i * Φ t (s + 1) (k s) i
            - e * β t * k t i * ∑ l, k t l * (α t l * Φ t (s + 1) (k s) l))
          = α t i * ∑ s ∈ Finset.range t, β s * v s j * Φ t (s + 1) (k s) i
            - e * β t * k t i * ∑ s ∈ Finset.range t, β s * v s j * ∑ l, k t l * (α t l * Φ t (s + 1) (k s) l) := by
        rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib]
        exact Finset.sum_congr rfl fun s _ => by ring
      rw [hl, hr]
      ring
  refine ⟨hstate t, fun q j => ?_⟩
  simp only [hstate t, Finset.mul_sum]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun s _ => Finset.sum_congr rfl fun i _ => by ring

theorem delta_rule_unroll_scaling_holds : delta_rule_unroll_scaling := by
  intro N b ξq ξk ξv gk gm hN
  simp only [← Real.rpow_add hN]
  congr 1
  ring

/-! ### delta_rule_contraction -/

theorem delta_rule_contraction_identity_holds : delta_rule_contraction_identity := by
  intro n e β amax α k x
  have hid := erase_sq_sum (e * β) α k x
  refine ⟨hid, decay_sq_sum_le amax α x, fun ha hc hc2 => ?_, fun ha hc hc2 => ?_⟩
  · have hnn : 0 ≤ e * β * (2 - e * β * ∑ i, k i ^ 2) * (∑ l, k l * (α l * x l)) ^ 2 :=
      mul_nonneg (mul_nonneg hc (by linarith)) (sq_nonneg _)
    rw [hid]
    linarith [decay_sq_sum_le amax α x ha]
  · -- the transpose: decay after the erasure; the erasure alone (α = 1) does not increase the norm
    have h1 := erase_sq_sum (e * β) (fun _ => (1 : ℝ)) k x
    simp only [one_mul] at h1
    have hnn : 0 ≤ e * β * (2 - e * β * ∑ i, k i ^ 2) * (∑ l, k l * x l) ^ 2 :=
      mul_nonneg (mul_nonneg hc (by linarith)) (sq_nonneg _)
    have hle : ∑ i, (x i - e * β * k i * ∑ l, k l * x l) ^ 2 ≤ ∑ i, x i ^ 2 := by
      rw [h1]; linarith
    have ham : 0 ≤ amax ^ 2 := sq_nonneg _
    calc ∑ i, (α i * (x i - e * β * k i * ∑ l, k l * x l)) ^ 2
        ≤ amax ^ 2 * ∑ i, (x i - e * β * k i * ∑ l, k l * x l) ^ 2 := decay_sq_sum_le amax α _ ha
      _ ≤ amax ^ 2 * ∑ i, x i ^ 2 := mul_le_mul_of_nonneg_left hle ham

theorem delta_rule_contraction_scaling_holds : delta_rule_contraction_scaling := by
  intro N b ξ s hN
  rw [rpow_sq_eq hN, ← Real.rpow_add hN, ← Real.rpow_add hN]
  congr 1
  ring

/-! ### delta_rule_state_bound -/

theorem delta_rule_state_bound_identity_holds : delta_rule_state_bound_identity := by
  intro E _ A w S a b ha hA hw h0 hS
  have hb : 0 ≤ b := (norm_nonneg _).trans (hw 0)
  have h1 : ∀ t, ‖S t‖ ≤ b * ∑ i ∈ Finset.range t, a ^ i := by
    intro t
    induction t with
    | zero => simp [h0]
    | succ t ih =>
      rw [hS, Finset.sum_range_succ', pow_zero]
      have hsh : ∑ i ∈ Finset.range t, a ^ (i + 1) = a * ∑ i ∈ Finset.range t, a ^ i := by
        rw [Finset.mul_sum]
        exact Finset.sum_congr rfl fun i _ => by ring
      calc ‖A t (S t) + w t‖ ≤ ‖A t (S t)‖ + ‖w t‖ := norm_add_le _ _
        _ ≤ a * ‖S t‖ + b := add_le_add (hA t _) (hw t)
        _ ≤ a * (b * ∑ i ∈ Finset.range t, a ^ i) + b := by gcongr
        _ = b * (∑ i ∈ Finset.range t, a ^ (i + 1) + 1) := by rw [hsh]; ring
  refine ⟨h1, fun ha1 t => ?_, fun ha1 t => ?_⟩
  · have hgeom : ∑ i ∈ Finset.range t, a ^ i ≤ 1 / (1 - a) := by
      rw [le_div_iff₀ (by linarith), geom_sum_mul_neg]
      have : 0 ≤ a ^ t := pow_nonneg ha t
      linarith
    calc ‖S t‖ ≤ b * ∑ i ∈ Finset.range t, a ^ i := h1 t
      _ ≤ b * (1 / (1 - a)) := mul_le_mul_of_nonneg_left hgeom hb
      _ = b / (1 - a) := mul_one_div b _
  · have hsum : ∑ i ∈ Finset.range t, a ^ i ≤ t := by
      calc ∑ i ∈ Finset.range t, a ^ i ≤ ∑ _i ∈ Finset.range t, (1 : ℝ) :=
            Finset.sum_le_sum fun i _ => pow_le_one₀ ha ha1
        _ = t := by simp
    calc ‖S t‖ ≤ b * ∑ i ∈ Finset.range t, a ^ i := h1 t
      _ ≤ b * t := mul_le_mul_of_nonneg_left hsum hb

theorem delta_rule_state_bound_scaling_holds : delta_rule_state_bound_scaling := by
  intro N μ ω hN
  rw [← Real.rpow_add hN]
  congr 1
  ring

/-! ### delta_rule_readout_moment -/

theorem delta_rule_readout_moment_identity_holds : delta_rule_readout_moment_identity := by
  intro Ω _ _ T a v hL2 horth
  have hint : ∀ s s', Integrable (fun ω => a s ω * a s' ω) := fun s s' => (hL2 s).integrable_mul (hL2 s')
  have hcross : ∀ s s', ∫ ω, a s ω * a s' ω = if s = s' then ∫ ω, (a s ω) ^ 2 else 0 := by
    intro s s'
    split_ifs with h
    · subst h
      simp [sq]
    · exact horth s s' h
  refine ⟨?_, fun ω => ?_⟩
  · calc ∫ ω, (∑ s, a s ω * v s) ^ 2
        = ∫ ω, ∑ s, ∑ s', (a s ω * a s' ω) * (v s * v s') := by
          congr 1
          ext ω
          rw [sq, Finset.sum_mul_sum]
          exact Finset.sum_congr rfl fun s _ => Finset.sum_congr rfl fun s' _ => by ring
      _ = ∑ s, ∑ s', (∫ ω, a s ω * a s' ω) * (v s * v s') := by
          rw [integral_finsetSum _ fun s _ => integrable_finsetSum _ fun s' _ => (hint s s').mul_const _]
          refine Finset.sum_congr rfl fun s _ => ?_
          rw [integral_finsetSum _ fun s' _ => (hint s s').mul_const _]
          exact Finset.sum_congr rfl fun s' _ => integral_mul_const _ _
      _ = ∑ s, v s ^ 2 * ∫ ω, (a s ω) ^ 2 := by
          simp only [hcross, ite_mul, zero_mul, Finset.sum_ite_eq, Finset.mem_univ, ite_true]
          exact Finset.sum_congr rfl fun s _ => by ring
  · have h := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun _ => (1 : ℝ)) (fun s => a s ω * v s)
    simpa using h

theorem delta_rule_readout_moment_scaling_holds : delta_rule_readout_moment_scaling := by
  intro N t w ξ hN
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN]
  constructor <;> (congr 1; ring)

/-! ### delta_rule_shared_projection -/

theorem delta_rule_shared_projection_identity_holds : delta_rule_shared_projection_identity := by
  constructor
  · intro Ω _ _ T w k v Ck Cv hint hmom
    calc ∫ ω, (∑ s, w s * k s ω * v s ω) ^ 2
        = ∫ ω, ∑ s, ∑ r, (w s * w r) * (k s ω * k r ω * (v s ω * v r ω)) := by
          congr 1
          ext ω
          rw [sq, Finset.sum_mul_sum]
          exact Finset.sum_congr rfl fun s _ => Finset.sum_congr rfl fun r _ => by ring
      _ = ∑ s, ∑ r, (w s * w r) * ∫ ω, k s ω * k r ω * (v s ω * v r ω) := by
          rw [integral_finsetSum _ fun s _ => integrable_finsetSum _ fun r _ => (hint s r).const_mul _]
          refine Finset.sum_congr rfl fun s _ => ?_
          rw [integral_finsetSum _ fun r _ => (hint s r).const_mul _]
          exact Finset.sum_congr rfl fun r _ => integral_const_mul _ _
      _ = ∑ s, ∑ r, w s * w r * (Ck s r * Cv s r) := by simp only [hmom]
  · intro T r w y C hw hy hC
    have hCss : ∀ s, C s s = 1 := fun s => by
      rw [hC, ← hy s]
      exact Finset.sum_congr rfl fun i _ => by ring
    have hf : ∀ s t, 0 ≤ w s * w t * C s t ^ 2 := fun s t =>
      mul_nonneg (mul_nonneg (hw s) (hw t)) (sq_nonneg _)
    have hCle : ∀ s t, C s t ^ 2 ≤ 1 := fun s t => by
      have h := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (y s) (y t)
      rw [hy s, hy t, one_mul, ← hC] at h
      exact h
    refine ⟨?_, ?_, ?_⟩
    · calc ∑ s, w s ^ 2 = ∑ s, w s * w s * C s s ^ 2 :=
            Finset.sum_congr rfl fun s _ => by rw [hCss]; ring
        _ ≤ ∑ s, ∑ t, w s * w t * C s t ^ 2 := Finset.sum_le_sum fun s _ =>
            Finset.single_le_sum (f := fun t => w s * w t * C s t ^ 2) (fun t _ => hf s t) (Finset.mem_univ s)
    · calc ∑ s, ∑ t, w s * w t * C s t ^ 2 ≤ ∑ s, ∑ t, w s * w t :=
            Finset.sum_le_sum fun s _ => Finset.sum_le_sum fun t _ => by
              have h1 := hCle s t
              have h2 := mul_nonneg (hw s) (hw t)
              nlinarith
        _ = (∑ s, w s) ^ 2 := by rw [sq, Finset.sum_mul_sum]
    · -- w^T (C o C) w = ||B||_F^2 for B = sum_s w_s y_s y_s^T, at least its diagonal's, at least (tr B)^2 / r
      have hM : ∑ s, ∑ t, w s * w t * C s t ^ 2
          = ∑ i, ∑ j, (∑ s, w s * y s i * y s j) ^ 2 := by
        have lhs : ∀ s t, w s * w t * C s t ^ 2
            = ∑ i, ∑ j, (w s * y s i * y s j) * (w t * y t i * y t j) := fun s t => by
          rw [hC, sq, Finset.sum_mul_sum, Finset.mul_sum]
          exact Finset.sum_congr rfl fun i _ => by rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun j _ => by ring
        have rhs : ∀ i j, (∑ s, w s * y s i * y s j) ^ 2
            = ∑ s, ∑ t, (w s * y s i * y s j) * (w t * y t i * y t j) := fun i j => by
          rw [sq, Finset.sum_mul_sum]
        simp only [lhs, rhs]
        calc ∑ s, ∑ t, ∑ i, ∑ j, (w s * y s i * y s j) * (w t * y t i * y t j)
            = ∑ s, ∑ i, ∑ t, ∑ j, (w s * y s i * y s j) * (w t * y t i * y t j) :=
              Finset.sum_congr rfl fun s _ => Finset.sum_comm
          _ = ∑ i, ∑ s, ∑ t, ∑ j, (w s * y s i * y s j) * (w t * y t i * y t j) := Finset.sum_comm
          _ = ∑ i, ∑ s, ∑ j, ∑ t, (w s * y s i * y s j) * (w t * y t i * y t j) :=
              Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun s _ => Finset.sum_comm
          _ = ∑ i, ∑ j, ∑ s, ∑ t, (w s * y s i * y s j) * (w t * y t i * y t j) :=
              Finset.sum_congr rfl fun i _ => Finset.sum_comm
      have hdiag : ∑ i, (∑ s, w s * y s i * y s i) ^ 2 ≤ ∑ i, ∑ j, (∑ s, w s * y s i * y s j) ^ 2 :=
        Finset.sum_le_sum fun i _ =>
          Finset.single_le_sum (f := fun j => (∑ s, w s * y s i * y s j) ^ 2) (fun j _ => sq_nonneg _)
            (Finset.mem_univ i)
      have htr : ∑ i, ∑ s, w s * y s i * y s i = ∑ s, w s := by
        rw [Finset.sum_comm]
        exact Finset.sum_congr rfl fun s _ => by
          calc ∑ i, w s * y s i * y s i = w s * ∑ i, y s i ^ 2 := by
                rw [Finset.mul_sum]
                exact Finset.sum_congr rfl fun i _ => by ring
            _ = w s := by rw [hy s, mul_one]
      have hcs := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun _ => (1 : ℝ))
        (fun i => ∑ s, w s * y s i * y s i)
      simp only [one_mul, one_pow, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
        mul_one] at hcs
      rw [htr] at hcs
      rw [hM]
      calc (∑ s, w s) ^ 2 ≤ r * ∑ i, (∑ s, w s * y s i * y s i) ^ 2 := hcs
        _ ≤ r * ∑ i, ∑ j, (∑ s, w s * y s i * y s j) ^ 2 :=
            mul_le_mul_of_nonneg_left hdiag (Nat.cast_nonneg r)

/-! ### delta_rule_self_read -/

theorem delta_rule_self_read_identity_holds : delta_rule_self_read_identity := by
  intro n m e β α k v S j
  have key : ∑ i, k i * (α i * S i j - e * β * k i * ∑ l, k l * (α l * S l j) + β * k i * v j)
      = (1 - e * β * ∑ i, k i ^ 2) * ∑ l, k l * (α l * S l j) + β * (∑ i, k i ^ 2) * v j := by
    have h : ∀ i, k i * (α i * S i j - e * β * k i * ∑ l, k l * (α l * S l j) + β * k i * v j)
        = k i * (α i * S i j) - (e * β * ∑ l, k l * (α l * S l j)) * k i ^ 2 + β * v j * k i ^ 2 :=
      fun i => by ring
    simp only [h, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
    ring
  refine ⟨key, fun he hθ => ?_⟩
  rw [key, he]
  have hθ' : 1 * β * ∑ i, k i ^ 2 = 1 := by rw [one_mul]; exact hθ
  rw [hθ', hθ]
  ring

/-! ### delta_rule_backward_query -/

theorem delta_rule_backward_query_identity_holds : delta_rule_backward_query_identity := by
  refine ⟨fun n m S q u dout => ?_, fun n m T β v P dout i => ?_⟩
  · have hterm : ∀ j, HasDerivAt (fun τ : ℝ => dout j * ∑ i, (q i + τ * u i) * S i j)
        (dout j * ∑ i, u i * S i j) 0 := fun j =>
      (HasDerivAt.fun_sum fun i _ => (line_hasDerivAt (q i) (u i)).mul_const (S i j)).const_mul (dout j)
    refine (HasDerivAt.fun_sum fun j _ => hterm j).congr_deriv ?_
    simp only [Finset.mul_sum, Finset.sum_mul]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring
  · simp only [Finset.sum_mul, Finset.mul_sum]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun s _ => Finset.sum_congr rfl fun j _ => by ring

theorem delta_rule_backward_query_scaling_holds : delta_rule_backward_query_scaling := by
  intro N b ξk ξv γ gv gm hN
  simp only [← Real.rpow_add hN]
  congr 1
  ring

/-! ### delta_rule_backward_value -/

theorem delta_rule_backward_value_identity_holds : delta_rule_backward_value_identity := by
  intro T m c v u dout
  have hterm : ∀ t j, HasDerivAt (fun τ : ℝ => dout t j * ∑ s, c t s * (v s j + τ * u s j))
      (dout t j * ∑ s, c t s * u s j) 0 := fun t j =>
    (HasDerivAt.fun_sum fun s _ => (line_hasDerivAt (v s j) (u s j)).const_mul (c t s)).const_mul (dout t j)
  refine (HasDerivAt.fun_sum fun t _ => HasDerivAt.fun_sum fun j _ => hterm t j).congr_deriv ?_
  simp only [Finset.mul_sum, Finset.sum_mul]
  calc ∑ t, ∑ j, ∑ s, dout t j * (c t s * u s j)
      = ∑ t, ∑ s, ∑ j, dout t j * (c t s * u s j) := Finset.sum_congr rfl fun t _ => Finset.sum_comm
    _ = ∑ s, ∑ t, ∑ j, dout t j * (c t s * u s j) := Finset.sum_comm
    _ = ∑ s, ∑ j, ∑ t, dout t j * (c t s * u s j) := Finset.sum_congr rfl fun s _ => Finset.sum_comm
    _ = ∑ s, ∑ j, ∑ t, c t s * dout t j * u s j :=
        Finset.sum_congr rfl fun s _ => Finset.sum_congr rfl fun j _ =>
          Finset.sum_congr rfl fun t _ => by ring

theorem delta_rule_backward_value_scaling_holds : delta_rule_backward_value_scaling := by
  intro N b ξq ξk γ gk gm hN
  simp only [← Real.rpow_add hN]
  congr 1
  ring

/-! ### delta_rule_backward_key -/

theorem delta_rule_backward_key_identity_holds : delta_rule_backward_key_identity := by
  intro n m e β α k u v S G
  refine ⟨?_, fun i => ?_⟩
  · have hterm : ∀ i j, HasDerivAt (fun τ : ℝ => G i j *
        (α i * S i j - e * β * (k i + τ * u i) * ∑ l, (k l + τ * u l) * (α l * S l j) + β * (k i + τ * u i) * v j))
        (G i j * (β * u i * v j
          - e * β * (u i * ∑ l, k l * (α l * S l j) + k i * ∑ l, u l * (α l * S l j)))) 0 := by
      intro i j
      have hs : HasDerivAt (fun τ : ℝ => ∑ l, (k l + τ * u l) * (α l * S l j)) (∑ l, u l * (α l * S l j)) 0 :=
        HasDerivAt.fun_sum fun l _ => (line_hasDerivAt (k l) (u l)).mul_const (α l * S l j)
      have hp := ((line_hasDerivAt (k i) (u i)).const_mul (e * β)).fun_mul hs
      have hq := ((line_hasDerivAt (k i) (u i)).const_mul β).mul_const (v j)
      have h := (((hasDerivAt_const (0 : ℝ) (α i * S i j)).sub hp).add hq).const_mul (G i j)
      convert h using 1
      simp only [zero_mul, add_zero]
      ring
    refine (HasDerivAt.fun_sum fun i _ => HasDerivAt.fun_sum fun j _ => hterm i j).congr_deriv ?_
    -- split the derivative into its write, erasure-by-u_i and erasure-by-u_l parts
    have hA : ∑ i, ∑ j, G i j * (β * u i * v j) = ∑ i, (β * ∑ j, G i j * v j) * u i := by
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [Finset.mul_sum, Finset.sum_mul]
      exact Finset.sum_congr rfl fun j _ => by ring
    have hB : ∑ i, ∑ j, G i j * (e * β * (u i * ∑ l, k l * (α l * S l j)))
        = ∑ i, (e * β * ∑ j, G i j * ∑ l, k l * (α l * S l j)) * u i := by
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [Finset.mul_sum, Finset.sum_mul]
      exact Finset.sum_congr rfl fun j _ => by ring
    have hC : ∑ i, ∑ j, G i j * (e * β * (k i * ∑ l, u l * (α l * S l j)))
        = ∑ i, (e * β * (α i * ∑ j, S i j * ∑ l, G l j * k l)) * u i := by
      simp only [Finset.mul_sum, Finset.sum_mul]
      calc ∑ i, ∑ j, ∑ l, G i j * (e * β * (k i * (u l * (α l * S l j))))
          = ∑ i, ∑ l, ∑ j, G i j * (e * β * (k i * (u l * (α l * S l j)))) :=
            Finset.sum_congr rfl fun i _ => Finset.sum_comm
        _ = ∑ l, ∑ i, ∑ j, G i j * (e * β * (k i * (u l * (α l * S l j)))) := Finset.sum_comm
        _ = ∑ l, ∑ j, ∑ i, G i j * (e * β * (k i * (u l * (α l * S l j)))) :=
            Finset.sum_congr rfl fun l _ => Finset.sum_comm
        _ = ∑ l, ∑ j, ∑ i, e * β * (α l * (S l j * (G i j * k i))) * u l :=
            Finset.sum_congr rfl fun l _ => Finset.sum_congr rfl fun j _ =>
              Finset.sum_congr rfl fun i _ => by ring
    have hsplit : ∀ i j, G i j * (β * u i * v j
          - e * β * (u i * ∑ l, k l * (α l * S l j) + k i * ∑ l, u l * (α l * S l j)))
        = G i j * (β * u i * v j) - G i j * (e * β * (u i * ∑ l, k l * (α l * S l j)))
          - G i j * (e * β * (k i * ∑ l, u l * (α l * S l j))) := fun i j => by ring
    have hrhs : ∀ i, (β * ∑ j, G i j * v j
          - e * β * (∑ j, G i j * ∑ l, k l * (α l * S l j) + α i * ∑ j, S i j * ∑ l, G l j * k l)) * u i
        = (β * ∑ j, G i j * v j) * u i - (e * β * ∑ j, G i j * ∑ l, k l * (α l * S l j)) * u i
          - (e * β * (α i * ∑ j, S i j * ∑ l, G l j * k l)) * u i := fun i => by ring
    simp only [hsplit, hrhs, Finset.sum_sub_distrib]
    rw [hA, hB, hC]
  · nlinarith [sq_nonneg (β * ∑ j, G i j * v j
      + e * β * (∑ j, G i j * ∑ l, k l * (α l * S l j) + α i * ∑ j, S i j * ∑ l, G l j * k l))]

theorem delta_rule_backward_key_scaling_holds : delta_rule_backward_key_scaling := by
  intro N b ξq ξk ξv γ gv gk gm hN
  constructor
  · simp only [← Real.rpow_add hN]
    congr 1
    ring
  · simp only [rpow_sq_eq hN, ← Real.rpow_add hN]
    congr 1
    ring

/-! ### delta_rule_backward_beta -/

theorem delta_rule_backward_beta_identity_holds : delta_rule_backward_beta_identity := by
  intro n m e β α k v S G
  refine ⟨?_, ?_⟩
  · have hterm : ∀ i j, HasDerivAt (fun τ : ℝ => G i j *
        (α i * S i j - e * (β + τ) * k i * ∑ l, k l * (α l * S l j) + (β + τ) * k i * v j))
        (G i j * (k i * v j - e * k i * ∑ l, k l * (α l * S l j))) 0 := by
      intro i j
      have hb : HasDerivAt (fun τ : ℝ => β + τ) 1 0 := by
        simpa using (hasDerivAt_id (0 : ℝ)).const_add β
      have hp := ((hb.const_mul e).mul_const (k i)).mul_const (∑ l, k l * (α l * S l j))
      have hq := (hb.mul_const (k i)).mul_const (v j)
      have h := (((hasDerivAt_const (0 : ℝ) (α i * S i j)).sub hp).add hq).const_mul (G i j)
      convert h using 1
      ring
    exact HasDerivAt.fun_sum fun i _ => HasDerivAt.fun_sum fun j _ => hterm i j
  · have hsplit : ∑ i, ∑ j, G i j * (k i * v j - e * k i * ∑ l, k l * (α l * S l j))
        = ∑ i, ∑ j, G i j * (k i * v j) - ∑ i, ∑ j, G i j * (e * k i * ∑ l, k l * (α l * S l j)) := by
      rw [← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [← Finset.sum_sub_distrib]
      exact Finset.sum_congr rfl fun j _ => by ring
    rw [hsplit]
    nlinarith [sq_nonneg (∑ i, ∑ j, G i j * (k i * v j)
      + ∑ i, ∑ j, G i j * (e * k i * ∑ l, k l * (α l * S l j)))]

theorem delta_rule_backward_beta_scaling_holds : delta_rule_backward_beta_scaling := by
  intro N b ξq ξk ξv γ gk gv gm hN
  constructor
  · simp only [← Real.rpow_add hN]
    congr 1
    ring
  · simp only [rpow_sq_eq hN, ← Real.rpow_add hN]
    congr 1
    ring

/-! ### delta_rule_backward_decay -/

theorem delta_rule_backward_decay_identity_holds : delta_rule_backward_decay_identity := by
  intro n m e β α k u v S G
  refine ⟨?_, fun i => ?_⟩
  · have hterm : ∀ i j, HasDerivAt (fun τ : ℝ => G i j *
        ((α i + τ * u i) * S i j - e * β * k i * ∑ l, k l * ((α l + τ * u l) * S l j) + β * k i * v j))
        (G i j * (u i * S i j - e * β * k i * ∑ l, k l * (u l * S l j))) 0 := by
      intro i j
      have hs : HasDerivAt (fun τ : ℝ => ∑ l, k l * ((α l + τ * u l) * S l j)) (∑ l, k l * (u l * S l j)) 0 :=
        HasDerivAt.fun_sum fun l _ => ((line_hasDerivAt (α l) (u l)).mul_const (S l j)).const_mul (k l)
      have h := ((((line_hasDerivAt (α i) (u i)).mul_const (S i j)).sub (hs.const_mul (e * β * k i))).add
        (hasDerivAt_const (0 : ℝ) (β * k i * v j))).const_mul (G i j)
      convert h using 1
      ring
    refine (HasDerivAt.fun_sum fun i _ => HasDerivAt.fun_sum fun j _ => hterm i j).congr_deriv ?_
    have hA : ∑ i, ∑ j, G i j * (u i * S i j) = ∑ i, u i * ∑ j, S i j * G i j := by
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun j _ => by ring
    have hB : ∑ i, ∑ j, G i j * (e * β * k i * ∑ l, k l * (u l * S l j))
        = ∑ i, u i * ∑ j, S i j * (e * β * k i * ∑ l, k l * G l j) := by
      simp only [Finset.mul_sum]
      calc ∑ i, ∑ j, ∑ l, G i j * (e * β * k i * (k l * (u l * S l j)))
          = ∑ i, ∑ l, ∑ j, G i j * (e * β * k i * (k l * (u l * S l j))) :=
            Finset.sum_congr rfl fun i _ => Finset.sum_comm
        _ = ∑ l, ∑ i, ∑ j, G i j * (e * β * k i * (k l * (u l * S l j))) := Finset.sum_comm
        _ = ∑ l, ∑ j, ∑ i, G i j * (e * β * k i * (k l * (u l * S l j))) :=
            Finset.sum_congr rfl fun l _ => Finset.sum_comm
        _ = ∑ l, ∑ j, ∑ i, u l * (S l j * (e * β * k l * (k i * G i j))) :=
            Finset.sum_congr rfl fun l _ => Finset.sum_congr rfl fun j _ =>
              Finset.sum_congr rfl fun i _ => by ring
    have hsplit : ∀ i j, G i j * (u i * S i j - e * β * k i * ∑ l, k l * (u l * S l j))
        = G i j * (u i * S i j) - G i j * (e * β * k i * ∑ l, k l * (u l * S l j)) := fun i j => by ring
    have hrhs : ∀ i, u i * ∑ j, S i j * (G i j - e * β * k i * ∑ l, k l * G l j)
        = u i * ∑ j, S i j * G i j - u i * ∑ j, S i j * (e * β * k i * ∑ l, k l * G l j) := by
      intro i
      rw [← mul_sub, ← Finset.sum_sub_distrib]
      congr 1
      exact Finset.sum_congr rfl fun j _ => by ring
    simp only [hsplit, hrhs, Finset.sum_sub_distrib]
    rw [hA, hB]
  · have hsplit : ∑ j, S i j * (G i j - e * β * k i * ∑ l, k l * G l j)
        = ∑ j, S i j * G i j - e * β * k i * ∑ j, S i j * ∑ l, k l * G l j := by
      rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
      exact Finset.sum_congr rfl fun j _ => by ring
    rw [hsplit]
    nlinarith [sq_nonneg (∑ j, S i j * G i j + e * β * k i * ∑ j, S i j * ∑ l, k l * G l j)]

theorem delta_rule_backward_decay_scaling_holds : delta_rule_backward_decay_scaling := by
  intro N b ξq ξk ξv γ gv gk gm gc hN
  constructor
  · simp only [rpow_sq_eq hN, ← Real.rpow_add hN]
    congr 1
    ring
  · simp only [rpow_sq_eq hN, ← Real.rpow_add hN]
    congr 1
    ring

/-! ### shortconv_window -/

theorem shortconv_window_identity_holds : shortconv_window_identity := by
  intro Ω _ _ K s w u hwL2 huL2 horth hvar hind
  refine ⟨?_, fun ω => Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun j => w j ω) (fun j => u j ω)⟩
  -- E[(w_j w_j')(u_j u_j')] = E[w_j w_j'] E[u_j u_j'] (the tap vector and the window vector are independent)
  have hprod : ∀ j j', ∫ ω, (w j ω * w j' ω) * (u j ω * u j' ω)
      = (∫ ω, w j ω * w j' ω) * ∫ ω, u j ω * u j' ω := by
    intro j j'
    have h := hind.comp (φ := fun x : Fin K → ℝ => x j * x j') (ψ := fun y : Fin K → ℝ => y j * y j')
      (by fun_prop) (by fun_prop)
    exact h.integral_fun_mul_eq_mul_integral ((hwL2 j).integrable_mul (hwL2 j')).aestronglyMeasurable
      ((huL2 j).integrable_mul (huL2 j')).aestronglyMeasurable
  have hint : ∀ j j', Integrable (fun ω => (w j ω * w j' ω) * (u j ω * u j' ω)) := by
    intro j j'
    have h := hind.comp (φ := fun x : Fin K → ℝ => x j * x j') (ψ := fun y : Fin K → ℝ => y j * y j')
      (by fun_prop) (by fun_prop)
    exact h.integrable_mul ((hwL2 j).integrable_mul (hwL2 j')) ((huL2 j).integrable_mul (huL2 j'))
  have hcross : ∀ j j', ∫ ω, w j ω * w j' ω = if j = j' then s ^ 2 else 0 := by
    intro j j'
    split_ifs with h
    · subst h
      simpa [sq] using hvar j
    · exact horth j j' h
  have huu : ∀ j, ∫ ω, u j ω * u j ω = ∫ ω, (u j ω) ^ 2 := fun j => by simp [sq]
  calc ∫ ω, (∑ j, w j ω * u j ω) ^ 2
      = ∫ ω, ∑ j, ∑ j', (w j ω * w j' ω) * (u j ω * u j' ω) := by
        congr 1
        ext ω
        rw [sq, Finset.sum_mul_sum]
        exact Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun j' _ => by ring
    _ = ∑ j, ∑ j', ∫ ω, (w j ω * w j' ω) * (u j ω * u j' ω) := by
        rw [integral_finsetSum _ fun j _ => integrable_finsetSum _ fun j' _ => hint j j']
        exact Finset.sum_congr rfl fun j _ => integral_finsetSum _ fun j' _ => hint j j'
    _ = s ^ 2 * ∑ j, ∫ ω, (u j ω) ^ 2 := by
        simp only [hprod, hcross, ite_mul, zero_mul, Finset.sum_ite_eq, Finset.mem_univ, ite_true, huu,
          Finset.mul_sum]

theorem shortconv_window_scaling_holds : shortconv_window_scaling := by
  intro N σ t ξ hN
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN]
  constructor <;> (congr 1; ring)

/-! ### bounded_decay_forward -/

/-- d/dy exp(gmin sigmoid(y)) = gmin sigmoid (1 - sigmoid) exp(gmin sigmoid). -/
lemma bounded_decay_hasDerivAt (gmin x : ℝ) :
    HasDerivAt (fun y : ℝ => Real.exp (gmin * (1 / (1 + Real.exp (-y)))))
      (gmin * ((1 / (1 + Real.exp (-x))) * (1 - 1 / (1 + Real.exp (-x))))
        * Real.exp (gmin * (1 / (1 + Real.exp (-x))))) x := by
  have hpos : 0 < 1 + Real.exp (-x) := by positivity
  have hd : HasDerivAt (fun y : ℝ => 1 + Real.exp (-y)) (-Real.exp (-x)) x := by
    simpa using ((hasDerivAt_neg x).exp).const_add 1
  have hs : HasDerivAt (fun y : ℝ => (1 + Real.exp (-y))⁻¹) (-(-Real.exp (-x)) / (1 + Real.exp (-x)) ^ 2) x :=
    hd.inv hpos.ne'
  have hs' : HasDerivAt (fun y : ℝ => 1 / (1 + Real.exp (-y)))
      (-(-Real.exp (-x)) / (1 + Real.exp (-x)) ^ 2) x := by
    rw [show (fun y : ℝ => 1 / (1 + Real.exp (-y))) = fun y => (1 + Real.exp (-y))⁻¹ from
      funext fun y => one_div _]
    exact hs
  have hf := (hs'.const_mul gmin).exp
  convert hf using 1
  field_simp
  ring

theorem bounded_decay_forward_identity_holds : bounded_decay_forward_identity := by
  intro gmin hg x
  have hderiv := bounded_decay_hasDerivAt gmin x
  set E := Real.exp (-x) with hE
  have hEpos : 0 < E := Real.exp_pos _
  set σ := 1 / (1 + E) with hσ
  have hσpos : 0 < σ := by positivity
  have hσle : σ ≤ 1 := by
    rw [hσ, div_le_one (by positivity)]
    linarith
  have hlow : gmin ≤ gmin * σ := by nlinarith
  have hup : gmin * σ ≤ 0 := mul_nonpos_of_nonpos_of_nonneg hg hσpos.le
  refine ⟨Real.exp_le_exp.mpr hlow, by simpa using Real.exp_le_exp.mpr hup, hderiv, ?_⟩
  have hss : 0 ≤ σ * (1 - σ) := mul_nonneg hσpos.le (by linarith)
  have hq : σ * (1 - σ) ≤ 1 / 4 := by nlinarith [sq_nonneg (σ - 1 / 2)]
  have hf1 : Real.exp (gmin * σ) ≤ 1 := by simpa using Real.exp_le_exp.mpr hup
  have hf0 : 0 < Real.exp (gmin * σ) := Real.exp_pos _
  rw [abs_mul, abs_mul, abs_of_nonneg hss, abs_of_pos hf0]
  calc |gmin| * (σ * (1 - σ)) * Real.exp (gmin * σ) ≤ |gmin| * (1 / 4) * 1 := by
        gcongr
    _ = |gmin| / 4 := by ring

theorem bounded_decay_forward_scaling_holds : bounded_decay_forward_scaling := by
  intro N _
  simp

end TensorEngine
