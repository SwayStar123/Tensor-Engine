import TensorEngine.Generated.Transition
import TensorEngine.Proofs.Common
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith

open Finset

namespace TensorEngine

private theorem propagate (T : ℕ) (e q r : ℕ → ℝ)
    (h0 : e 0 = 0) (hr : ∀ j < T, 0 ≤ r j)
    (hs : ∀ j < T, e (j+1) ≤ r j * e j + q j) :
    e T ≤ ∑ s ∈ range T, (∏ j ∈ Ico (s+1) T, r j) * q s := by
  induction T with
  | zero => simp [h0]
  | succ t ih =>
    have prev := ih (fun i hi => hr i (by omega)) (fun i hi => hs i (by omega))
    apply (hs t (by omega)).trans
    apply (add_le_add_left (mul_le_mul_of_nonneg_left prev (hr t (by omega))) _).trans
    rw [sum_range_succ, mul_sum, Ico_self, prod_empty, one_mul]
    refine le_of_eq (congrArg (· + q t) (sum_congr rfl fun s h => ?_))
    rw [prod_Ico_succ_top (mem_range.mp h)]
    ring

theorem transition_propagation_identity_holds : transition_propagation_identity := by
  intro E _ _ T A U S r h0 hs hr ha
  apply propagate T (fun j => ‖S j‖) (fun j => ‖U j‖) r (by simp [h0]) hr
  intro j hj
  rw [hs j hj]
  exact (norm_add_le _ _).trans (add_le_add_left (ha j hj _) _)

theorem transition_propagation_scaling_holds : transition_propagation_scaling := by
  intro N ω τ U L hn hl hu hL
  have hp : 0 < N := by linarith
  rw [one_mul, one_mul, Real.rpow_add hp]
  exact mul_le_mul hu hL hl (by positivity)

theorem transition_propagation_read_holds : transition_propagation_read := by
  intro E _ _ F _ _ B x b m n hm hn hb
  calc
    _ ≤ (b * ‖x‖)^2 / n := div_le_div_of_nonneg_right (pow_le_pow_left₀ (norm_nonneg _) (hb x) _) hn.le
    _ = _ := by field_simp

theorem transition_propagation_change_holds : transition_propagation_change := by
  intro E _ _ T A U S r h0 hs B V R h g0 gs hr hb hd
  apply propagate T (fun j => ‖R j - S j‖) (fun j => h j * ‖S j‖ + ‖V j - U j‖) r (by simp [h0, g0]) hr
  intro j hj
  rw [gs j hj, hs j hj, show B j (R j) + V j - (A j (S j) + U j) =
    B j (R j - S j) + (B j (S j) - A j (S j) + (V j - U j)) by rw [map_sub]; abel]
  exact (norm_add_le _ _).trans (add_le_add (hb j hj _)
    ((norm_add_le _ _).trans (add_le_add_left (hd j hj _) _)))

theorem transition_propagation_backward_holds : transition_propagation_backward := by
  intro E _ _ T A AT G Z r hr ha hadj hend hz t ht
  induction ht using Nat.decreasingInduction with
  | self => simp [hend]
  | of_succ j hj ih =>
    have adj (y : E) : ‖AT j y‖ ≤ r j * ‖y‖ := by
      rcases (norm_nonneg (AT j y)).eq_or_lt with h | h
      · rw [← h]
        exact mul_nonneg (hr j hj) (norm_nonneg _)
      apply le_of_mul_le_mul_left _ h
      rw [← sq, ← real_inner_self_eq_norm_sq, ← hadj j hj]
      calc
        _ ≤ ‖A j (AT j y)‖ * ‖y‖ := real_inner_le_norm _ _
        _ ≤ r j * ‖AT j y‖ * ‖y‖ := mul_le_mul_of_nonneg_right (ha j hj _) (norm_nonneg _)
        _ = _ := by ring
    rw [hz j hj]
    apply (norm_add_le _ _).trans
    apply (add_le_add_right ((adj _).trans (mul_le_mul_of_nonneg_left ih (hr j hj))) _).trans
    rw [← Ico_add_one_right_eq_Icc, ← Ico_add_one_right_eq_Icc, sum_eq_sum_Ico_succ_bot (by omega : j < T+1),
        Ico_self, prod_empty, one_mul, mul_sum]
    refine le_of_eq (congrArg (‖G j‖ + ·) (sum_congr rfl fun s h => ?_))
    rw [prod_eq_prod_Ico_succ_bot (mem_Ico.mp h).1, mul_assoc]

theorem transition_energy_scalar_holds : transition_energy_scalar := by
  intro T e q r h0 hs
  simpa only [prod_pow] using propagate T e q (fun j => r j ^ 2) h0 (fun _ _ => sq_nonneg _) hs

theorem transition_energy_identity_holds : transition_energy_identity := by
  intro E _ _ Ω _ μ T A U S r hμ h0 hs ha cross
  apply transition_energy_scalar_holds T (fun j => ∑ w, μ w * ‖S j w‖^2)
    (fun j => ∑ w, μ w * ‖U j w‖^2) r (by simp [h0])
  intro j hj
  have hc := mul_nonpos_of_nonneg_of_nonpos (by norm_num : (0 : ℝ) ≤ 2) (cross j hj)
  apply le_trans _ (add_le_of_nonpos_right hc)
  simp only [mul_sum, ← sum_add_distrib]
  refine sum_le_sum fun w _ => ?_
  rw [hs j hj, norm_add_sq_real]
  have h := mul_le_mul_of_nonneg_left
    (pow_le_pow_left₀ (norm_nonneg _) (ha j hj w (S j w)) 2) (hμ w)
  linarith

theorem tied_write_step_holds : tied_write_step := by
  intro E _ _ x k b v
  rw [show x - (b * inner ℝ k x) • k + (b * v) • k = x + (b * (v - inner ℝ k x)) • k by module,
    norm_add_sq_real, norm_smul, Real.norm_eq_abs, real_inner_smul_right, real_inner_comm x k,
    mul_pow, sq_abs]
  ring

theorem tied_write_identity_holds : tied_write_identity := by
  intro E _ _ x k b v hk _ hb
  have h : 0 < 2 - b := by linarith
  rw [tied_write_step_holds, hk]
  field_simp
  ring

theorem tied_write_bound_holds : tied_write_bound := by
  intro E _ _ ι _ T S X k v b r h0 hk hb hd step
  apply transition_energy_scalar_holds T (fun j => ∑ i, ‖S j i‖^2)
    (fun j => b j / (2-b j) * ∑ i, v j i ^ 2) r (by simp [h0])
  intro j hj
  apply le_trans _ (add_le_add_left (hd j hj) _)
  rw [mul_sum, ← sum_add_distrib]
  refine sum_le_sum fun i _ => ?_
  obtain ⟨hl, hu⟩ := hb j hj
  rw [step j hj, tied_write_identity_holds _ _ _ _ (hk j hj) hl hu]
  exact sub_le_self _ (mul_nonneg (mul_nonneg hl (by linarith)) (sq_nonneg _))

private theorem memory (T : ℕ) (ρ a u : ℝ) (x : ℕ → ℝ) (ha : 0 ≤ a) (har : a ≤ ρ)
    (hr : ρ ≤ 1) (hu : 0 ≤ u) (h0 : x 0 = 0) (hs : ∀ j < T, x (j+1) ≤ a * x j + u) :
    x T ≤ u * (if ρ = 1 then (T : ℝ) else min (T : ℝ) (1 / (1-ρ))) := by
  have h : x T ≤ u * T ∧ (ρ < 1 → x T ≤ u * (1 / (1-ρ))) := by
    induction T with
    | zero =>
      simp only [h0, Nat.cast_zero, mul_zero, le_refl, true_and]
      intro hρ
      exact mul_nonneg hu (by have := sub_pos.mpr hρ; positivity)
    | succ t ih =>
      have p := ih (fun j hj => hs j (by omega))
      constructor
      · apply (hs t (by omega)).trans
        have h := (mul_le_mul_of_nonneg_left p.1 ha).trans (mul_le_mul_of_nonneg_right (har.trans hr) (by positivity))
        push_cast
        linarith
      intro hρ
      apply (hs t (by omega)).trans
      have h := sub_pos.mpr hρ
      apply (add_le_add_left ((mul_le_mul_of_nonneg_left (p.2 hρ) ha).trans (mul_le_mul_of_nonneg_right har (by positivity))) _).trans
      exact le_of_eq (by field_simp; ring)
  split
  · exact h.1
  · rw [mul_min_of_nonneg _ _ hu]
    exact le_min h.1 (h.2 (lt_of_le_of_ne hr (by assumption)))

/-- The state and change norm recursions with uniform write and transition-change caps. -/
theorem transition_propagation_sensitivity_holds : transition_propagation_sensitivity := by
  intro T ρ u v h x δ hρ hr hu hv hh x0 d0 hx hd L
  let cap (t : ℕ) := if ρ = 1 then (t : ℝ) else min (t : ℝ) (1 / (1-ρ))
  have xb (j) (hj : j ≤ T) : x j ≤ u * cap j :=
    memory j ρ ρ u x hρ le_rfl hr hu x0 (fun i hi => hx i (by omega))
  have hL : 0 ≤ L := by
    unfold L
    split
    · positivity
    · exact le_min (by positivity) (one_div_nonneg.mpr (sub_nonneg.mpr hr))
  rw [mul_min_of_nonneg _ _ (mul_nonneg hh hu), add_min]
  apply le_min
  · rw [← sub_le_iff_le_add]
    apply memory T ρ ρ v (fun j => δ j - h*u*((j : ℝ)*(j-1)/2)) hρ le_rfl hr hv (by simp [d0])
    intro j hj
    have le : cap j ≤ j := by unfold cap; split <;> simp
    have p := mul_le_mul_of_nonneg_left ((xb j hj.le).trans (mul_le_mul_of_nonneg_left le hu)) hh
    have nn : 0 ≤ (j : ℝ) * (j-1) := by
      cases j <;> push_cast <;> simp
      positivity
    have q := mul_le_of_le_one_left (mul_nonneg (mul_nonneg hh hu)
      (div_nonneg nn (by norm_num : (0 : ℝ) ≤ 2))) hr
    push_cast
    linarith [hd j hj]
  · have bound := memory T ρ ρ (h*(u*L)+v) δ hρ le_rfl hr (by positivity) d0
    rw [show v * L + h * u * L ^ 2 = (h * (u * L) + v) * L by ring]
    apply bound
    intro j hj
    have le : cap j ≤ L := by
      unfold cap L
      split <;> gcongr
    apply (hd j hj).trans
    rw [add_assoc]
    exact add_le_add_right (add_le_add_left (mul_le_mul_of_nonneg_left
      ((xb j hj.le).trans (mul_le_mul_of_nonneg_left le hu)) hh) _) _

theorem transition_memory_identity_holds : transition_memory_identity := by
  intro T ρ u m hρ hr hu hm
  constructor
  · intro a h0 hs
    have h := memory T ρ ρ u a hρ le_rfl hr hu h0 (fun j hj => (hs j hj).2)
    have hnn : 0 ≤ a T := by
      cases T with
      | zero => exact h0.ge
      | succ t => exact (hs t (by omega)).1
    apply le_trans (div_le_div_of_nonneg_right (pow_le_pow_left₀ hnn h 2) hm.le)
    rw [mul_pow, div_mul_eq_mul_div]
  · intro e h0 hs
    rw [div_mul_eq_mul_div]
    exact div_le_div_of_nonneg_right
      (memory T ρ (ρ^2) (u^2) e (sq_nonneg _) (by nlinarith) hr (sq_nonneg _) h0 hs) hm.le

theorem transition_memory_scaling_holds : transition_memory_scaling := by
  intro N ω τ η W T H hN ht hh hw hT hH
  have hn : 0 < N := by linarith
  have both (L l : ℝ) (hl : 0 ≤ L) (h : L ≤ N^l) :
      W * L^2 ≤ N^(ω + 2*l) ∧ W * L ≤ N^(ω + l) := by
    rw [Real.rpow_add hn, ← rpow_sq_eq hn, Real.rpow_add hn]
    constructor <;> gcongr
  simp only [one_mul]
  refine ⟨(both T τ ht hT).1, (both T τ ht hT).2, both _ _ (le_min ht hh) ?_⟩
  rcases le_total τ η with h | h
  · rw [min_eq_left h]
    exact (min_le_left _ _).trans hT
  · rw [min_eq_right h]
    exact (min_le_right _ _).trans hH

end TensorEngine
