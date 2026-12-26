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
import TensorEngine.OpsReal.Elementwise
import TensorEngine.OpsReal.Gates
import TensorEngine.Proofs.Common
import TensorEngine.Proofs.Recurrence.AveragedErasure
import TensorEngine.Proofs.Recurrence.DecayWeights
import TensorEngine.Proofs.Recurrence.SharedProjectionWitness

open MeasureTheory ProbabilityTheory

namespace TensorEngine

namespace RecurrenceProofs

/-- The line t ↦ x + t dx has derivative dx at 0. -/
lemma line_hasDerivAt (x dx : ℝ) : HasDerivAt (fun t : ℝ => x + t * dx) dx 0 := by
  simpa using ((hasDerivAt_id (0 : ℝ)).mul_const dx).const_add x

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

theorem delta_rule_contraction_scaling_holds : delta_rule_contraction_scaling := by
  intro N b ξ s hN
  rw [rpow_sq_eq hN, ← Real.rpow_add hN, ← Real.rpow_add hN]
  congr 1
  ring

/-! ### delta_rule_state_bound -/

/-- The chain bound in its norm form (`Chain.norm_chain`): forcing ‖w_{t-1}‖ ≤ b at t ≥ 1, ratio a. -/
theorem delta_rule_state_bound_identity_holds : delta_rule_state_bound_identity := by
  intro E _ A w S a b ha hA hw h0 hS
  have hf : ∀ t, 0 ≤ (if t = 0 then 0 else ‖w (t - 1)‖) ∧ (if t = 0 then 0 else ‖w (t - 1)‖) ≤ b := fun t => by
    split_ifs
    · exact ⟨le_rfl, (norm_nonneg _).trans (hw 0)⟩
    · exact ⟨norm_nonneg _, hw _⟩
  have hc := Chain.norm_chain (fun _ => ha) hA h0 hS
  refine ⟨fun t => (hc t).trans ?_, fun ha1 t => (hc t).trans (Chain.contractive (fun _ => ⟨ha, le_rfl⟩) ha1 hf),
    fun ha1 t => (hc t).trans ((Chain.marginal (fun _ => ⟨ha, ha1⟩) fun s => (hf s).1).trans ?_)⟩
  · calc Chain.response (fun _ => a) (fun t => if t = 0 then 0 else ‖w (t - 1)‖) t
          = ∑ i ∈ Finset.range t, a ^ (t - (i + 1)) * ‖w i‖ := by
            rw [Chain.response, Finset.sum_range_succ']
            simp
      _ ≤ ∑ i ∈ Finset.range t, b * a ^ (t - 1 - i) := Finset.sum_le_sum fun i _ => by
            rw [show t - (i + 1) = t - 1 - i by omega, mul_comm b]
            exact mul_le_mul_of_nonneg_left (hw i) (pow_nonneg ha _)
      _ = b * ∑ i ∈ Finset.range t, a ^ i := by
            rw [← Finset.mul_sum, Finset.sum_range_reflect (fun i => a ^ i) t]
  · rw [Finset.sum_range_succ']
    simpa [mul_comm] using Finset.sum_le_sum fun s (_ : s ∈ Finset.range t) => hw s

theorem delta_rule_state_bound_scaling_holds : delta_rule_state_bound_scaling := by
  intro N μ ω hN
  rw [← Real.rpow_add hN]
  congr 1
  ring

/-! ### delta_rule_readout_moment -/

theorem delta_rule_readout_moment_identity_holds : delta_rule_readout_moment_identity := by
  intro Ω _ _ T a v ha horth
  refine ⟨?_, fun ω => ?_⟩
  · have e : ∀ ω, ∑ s, a s ω * v s = ∑ s, v s * a s ω := fun ω => Finset.sum_congr rfl fun s _ => mul_comm _ _
    simp_rw [e]
    exact Gram.expand_orth a v (Gram.pairInt_of_memLp ha) horth
  · simpa using sq_sum_le_card_mul_sum_sq (s := Finset.univ) (f := fun s => a s ω * v s)

theorem delta_rule_readout_moment_scaling_holds : delta_rule_readout_moment_scaling := by
  intro N t w ξ hN
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN]
  constructor <;> (congr 1; ring)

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

/-! ### delta_rule_decay_weights -/

theorem delta_rule_decay_weights_identity_holds : delta_rule_decay_weights_identity :=
  ⟨fun T dk dv q k v β t j => ⟨fun decay => DecayWeights.deltaRuleScan_read q k v decay β t j,
    fun a => DecayWeights.deltaRuleScan_read_scalar q k v a β t j⟩,
    fun _ _ _ h0 h1 h => DecayWeights.weight_sums_le h0 h1 h,
    fun erase q k v α β Φ hΦ0 hΦ t _ _ hρ0 hρ1 hB hα hβ hqk =>
      ⟨fun j => RecurrenceProofs.WriteErasure.scan_read erase k α v β Φ hΦ0 hΦ q t j,
        DecayWeights.read_weights_le erase k α β Φ hΦ0 hΦ q t hρ0 hρ1 hB hα hβ hqk⟩,
    fun erase k α β => ⟨_, RecurrenceProofs.WriteErasure.transport_spec erase k α β⟩⟩

theorem delta_rule_decay_weights_scaling_holds : delta_rule_decay_weights_scaling := by
  intro N g ρ K B S₁ S₂ hB hK h1 h2
  rw [one_mul]
  rw [← mul_one_div] at h1 h2
  have hB2 : 0 < B ^ 2 := by positivity
  refine ⟨(div_le_iff₀ hB).2 ?_, (div_le_iff₀ hB2).2 ?_⟩
  · nlinarith [mul_le_mul_of_nonneg_left hK hB.le]
  · nlinarith [mul_le_mul_of_nonneg_left hK hB2.le]

/-! ### delta_rule_state_cap -/

theorem delta_rule_state_cap_identity_holds : delta_rule_state_cap_identity :=
  ⟨fun k α β => ⟨RecurrenceProofs.WriteErasure.transport true k α β, by
    simpa using RecurrenceProofs.WriteErasure.transport_spec true k α β⟩, write_erasure_telescope⟩

theorem delta_rule_state_cap_scaling_holds : delta_rule_state_cap_scaling := by
  intro N g dk b c Q θ₀ K hdk hθ h1 h2 hg
  have hθc : 0 < b * c := by linarith
  have hgap : 0 < 2 - b * c := by linarith
  have hh : θ₀ ^ 2 ≤ b * c * (2 - b * c) := by nlinarith
  refine ⟨by field_simp, ?_⟩
  rw [one_mul]
  calc dk / (b * c * (2 - b * c)) ≤ K * N ^ g / θ₀ ^ 2 :=
        div_le_div₀ (by linarith) hg (by positivity) hh
    _ = K / θ₀ ^ 2 * N ^ g := by ring

/-! ### delta_rule_erasure_horizon -/

theorem delta_rule_erasure_horizon_identity_holds : delta_rule_erasure_horizon_identity := by
  intro Ω _ _ T n m k v β lo hi L H E hn hk hβ hw hiso hfresh hlo hle hhi hband hL hW hE0 hE j t
  exact DeltaMemory.Averaged.erasure_horizon_scan k v β lo hi L H E hn hk hβ hw hiso hfresh hlo hle hhi hband hL hW
    hE0 hE j t

theorem delta_rule_erasure_horizon_scaling_holds : delta_rule_erasure_horizon_scaling := by
  intro N g dk c K hdk hc hc1 hsize T
  have hdk0 : 0 < dk := by linarith
  have hr : 0 ≤ 1 - c / dk := sub_nonneg.2 ((div_le_one hdk0).2 (hc1.trans hdk))
  have hgap : 1 - (1 - c / dk) = c / dk := by ring
  have hsum : ∑ t ∈ Finset.range (T + 1), (1 - c / dk) ^ t ≤ dk / c := by
    have h := mul_neg_geom_sum (1 - c / dk) (T + 1)
    rw [hgap] at h
    rw [le_div_iff₀ hc]
    have hp := pow_nonneg hr (T + 1)
    have e : (∑ t ∈ Finset.range (T + 1), (1 - c / dk) ^ t) * c = dk * (c / dk * ∑ t ∈ Finset.range (T + 1),
        (1 - c / dk) ^ t) := by field_simp
    rw [e, h]
    nlinarith
  rw [one_mul]
  exact hsum.trans ((div_le_div_of_nonneg_right hsize hc.le).trans_eq (by ring))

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

/-- The executed gate min(exp(-5 sigmoid x), 1 - 2^-24) lies in [exp(-5), 1]. -/
lemma boundedDecay_mem (x : ℝ) : Real.exp (-5) ≤ Ops.boundedDecay x ∧ Ops.boundedDecay x ≤ 1 := by
  rw [Ops.boundedDecay_real, Ops.sigmoid_real]
  have h6 : Real.exp (-5) ≤ 1 / 6 := by
    have hm : Real.exp (-5) * Real.exp 5 = 1 := by rw [← Real.exp_add]; norm_num
    nlinarith [Real.add_one_le_exp (5 : ℝ), Real.exp_pos (-5 : ℝ)]
  refine ⟨le_min (Real.exp_le_exp.mpr (by linarith [Real.sigmoid_lt_one x])) (by linarith),
    (min_le_right _ _).trans (by norm_num)⟩

theorem bounded_decay_forward_identity_holds : bounded_decay_forward_identity := by
  unfold bounded_decay_forward_identity
  refine ⟨boundedDecay_mem, fun gmin hg x => ?_⟩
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
