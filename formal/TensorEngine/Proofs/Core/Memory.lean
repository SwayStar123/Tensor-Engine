/- Soundness of the chain's effective count (`Core/Memory.lean`): along a ray of growth rates r at size λ ≥ 1, a chain
   whose step norm is at most the product of its factors' norms, with forcings in [0, B] over a count of at least T + 1
   positions, accumulates at most B K λ^M, M the decided scale and K = 1 + Σ 1 / c over the factors' constants. -/
import TensorEngine.Core.Memory
import TensorEngine.Proofs.Core.Scale
import TensorEngine.Proofs.ChainBound
import Mathlib.Analysis.SpecialFunctions.Pow.Real

namespace TensorEngine.Core.Memory

open TensorEngine.Rules TensorEngine.Rules.Exp TensorEngine.Chain TensorEngine.Core.Scale

variable {A : Finset String} {r : String → ℝ}

/-- A factor's norms along the run (`ρf`) at size `lam` with constant `c`. -/
def Holds (A : Finset String) (r : String → ℝ) (lam c : ℝ) (ρf : ℕ → ℝ) : Factor → Prop
  | .unit => ∀ t, 0 ≤ ρf t ∧ ρf t ≤ 1
  | .gap g => ∀ t, 0 ≤ ρf t ∧ ρf t ≤ 1 - c * lam ^ val A r g
  | .open => False

private theorem holds_unit {lam c : ℝ} (hlam : 0 < lam) (hc : 0 < c) {ρf : ℕ → ℝ} {f : Factor}
    (h : Holds A r lam c ρf f) (t : ℕ) : 0 ≤ ρf t ∧ ρf t ≤ 1 := by
  cases f with
  | unit => exact h t
  | gap g => exact ⟨(h t).1, (h t).2.trans (by nlinarith [Real.rpow_pos_of_pos hlam (val A r g)])⟩
  | «open» => exact h.elim

theorem memory_sound {count : Exp} {s : Scale} {lam B : ℝ} {T : ℕ} {ρ a : ℕ → ℝ}
    {xs : List ((ℕ → ℝ) × ℝ × Factor)} (h : memory count (xs.map (·.2.2)) = .ok s) (hlam : 1 ≤ lam)
    (hxs : ∀ x ∈ xs, 0 < x.2.1 ∧ Holds A r lam x.2.1 x.1 x.2.2)
    (hρ : ∀ t, 0 ≤ ρ t ∧ ρ t ≤ (xs.map (·.1 t)).prod) (ha : ∀ t, 0 ≤ a t ∧ a t ≤ B)
    (hT : (T : ℝ) + 1 ≤ lam ^ val A r count) :
    response ρ a T ≤ B * (1 + (xs.map (1 / ·.2.1)).sum) * lam ^ sval A r s := by
  unfold memory at h
  split at h
  · cases h
  obtain rfl := (Except.ok.inj h).symm
  have hl0 : 0 < lam := by linarith
  have hB : 0 ≤ B := (ha 0).1.trans (ha 0).2
  have hunit : ∀ t, ∀ y ∈ xs.map (·.1 t), 0 ≤ y ∧ y ≤ 1 := fun t y hy => by
    obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hy
    exact holds_unit hl0 (hxs x hx).1 (hxs x hx).2 t
  have hsum : 0 ≤ (xs.map (1 / ·.2.1)).sum :=
    List.sum_nonneg fun y hy => by obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hy; exact (one_div_pos.2 (hxs x hx).1).le
  obtain ⟨m, hm, hv⟩ := exists_gval_eq (A := A) (r := r) (g := count :: (xs.map (·.2.2)).filterMap Factor.horizon)
    (List.cons_ne_nil _ _)
  simp only [sval, hv]
  have hpow : 0 < lam ^ val A r m := Real.rpow_pos_of_pos hl0 _
  rcases List.mem_cons.1 hm with rfl | hm
  · have hb := marginal (T := T) (fun t => ⟨(hρ t).1, (hρ t).2.trans
      (list_prod_le_one (hunit t))⟩) fun t => (ha t).1
    have hsa : ∑ t ∈ Finset.range (T + 1), a t ≤ B * ((T : ℝ) + 1) := by
      simpa [mul_comm] using Finset.sum_le_sum fun t (_ : t ∈ Finset.range (T + 1)) => (ha t).2
    nlinarith [mul_le_mul_of_nonneg_left hT hB, mul_nonneg hB hsum, mul_nonneg (mul_nonneg hB hsum) hpow.le]
  · obtain ⟨f, hf, hfm⟩ := List.mem_filterMap.1 hm
    obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hf
    obtain ⟨hc, hh⟩ := hxs x hx
    cases hx2 : x.2.2 with
    | unit => simp [hx2, Factor.horizon] at hfm
    | «open» => simp [hx2, Factor.horizon] at hfm
    | gap g =>
      simp only [hx2, Factor.horizon, Option.some.injEq] at hfm
      subst hfm
      rw [hx2] at hh
      have hg : 0 < lam ^ val A r g := Real.rpow_pos_of_pos hl0 _
      have hstep : ∀ t, 0 ≤ ρ t ∧ ρ t ≤ 1 - x.2.1 * lam ^ val A r g := fun t =>
        ⟨(hρ t).1, (hρ t).2.trans (gap_of_comp (List.mem_map.2 ⟨x, hx, rfl⟩) (hh t).2 (hunit t))⟩
      have hb := contractive hstep (by nlinarith) ha (T := T)
      have hneg : lam ^ val A r (Exp.neg g) = (lam ^ val A r g)⁻¹ := by
        rw [val_neg, Real.rpow_neg hl0.le]
      have hk : 1 / x.2.1 ≤ 1 + (xs.map (1 / ·.2.1)).sum :=
        le_add_of_nonneg_of_le zero_le_one (List.single_le_sum (fun y hy => by
          obtain ⟨z, hz, rfl⟩ := List.mem_map.1 hy; exact (one_div_pos.2 (hxs z hz).1).le) _
          (List.mem_map.2 ⟨x, hx, rfl⟩))
      calc response ρ a T ≤ B / (1 - (1 - x.2.1 * lam ^ val A r g)) := hb
        _ = B * (1 / x.2.1) * lam ^ val A r (Exp.neg g) := by rw [hneg, sub_sub_cancel]; field_simp
        _ ≤ B * (1 + (xs.map (1 / ·.2.1)).sum) * lam ^ val A r (Exp.neg g) := by
          gcongr

end TensorEngine.Core.Memory
