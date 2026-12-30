/- Soundness of the chain's effective count (`Core/Memory.lean`): along a ray of growth rates r at size λ ≥ 1, a chain
   whose step ratio is at most the product of its factors' norms (submultiplicativity, a premise of the caller), with
   forcings in [0, B] over a count of T + 1 ≤ C λ^count positions, accumulates at most B K λ^M, M the decided scale and
   K = C + Σ (c + 1 / c) over the factors' constants, uniform in λ. -/
import TensorEngine.Core.Memory
import TensorEngine.Proofs.Core.Scale
import TensorEngine.Proofs.ChainBound
import Mathlib.Analysis.SpecialFunctions.Pow.Real

namespace TensorEngine.Core.Memory

open TensorEngine.Rules TensorEngine.Rules.Exp TensorEngine.Chain TensorEngine.Core.Scale

variable {A : Finset String} {r : String → ℝ}

/-- A factor's step ratios `ρf` (norms; for a horizon, averaged ratios) at size `lam`, constant `c`: a premised
    horizon bounds its own chain's unit response. -/
def Holds (A : Finset String) (r : String → ℝ) (lam c : ℝ) (ρf : ℕ → ℝ) : Factor → Prop
  | .unit => ∀ t, 0 ≤ ρf t ∧ ρf t ≤ 1
  | .gap g => ∀ t, 0 ≤ ρf t ∧ ρf t ≤ 1 - c * lam ^ val A r g
  | .horizon h => (∀ t, 0 ≤ ρf t ∧ ρf t ≤ 1) ∧ ∀ T, response ρf (fun _ => 1) T ≤ c * lam ^ val A r h
  | .open => False

private theorem holds_unit {lam c : ℝ} (hlam : 0 < lam) (hc : 0 < c) {ρf : ℕ → ℝ} {f : Factor}
    (h : Holds A r lam c ρf f) (t : ℕ) : 0 ≤ ρf t ∧ ρf t ≤ 1 := by
  cases f with
  | unit => exact h t
  | gap g => exact ⟨(h t).1, (h t).2.trans (by nlinarith [Real.rpow_pos_of_pos hlam (val A r g)])⟩
  | horizon h' => exact h.1 t
  | «open» => exact h.elim

theorem memory_sound {count : Exp} {s : Scale} {lam B C : ℝ} {T : ℕ} {ρ a : ℕ → ℝ}
    {xs : List ((ℕ → ℝ) × ℝ × Factor)} (h : memory count (xs.map (·.2.2)) = .ok s) (hlam : 1 ≤ lam)
    (hxs : ∀ x ∈ xs, 0 < x.2.1 ∧ Holds A r lam x.2.1 x.1 x.2.2)
    (hρ : ∀ t, 0 ≤ ρ t ∧ ρ t ≤ (xs.map (·.1 t)).prod) (ha : ∀ t, 0 ≤ a t ∧ a t ≤ B)
    (hC : 0 ≤ C) (hT : (T : ℝ) + 1 ≤ C * lam ^ val A r count) :
    response ρ a T ≤ B * (C + (xs.map fun x => x.2.1 + 1 / x.2.1).sum) * lam ^ sval A r s := by
  unfold memory at h
  split at h
  case isFalse => cases h
  obtain rfl := (Except.ok.inj h).symm
  have hl0 : 0 < lam := by linarith
  have hB : 0 ≤ B := (ha 0).1.trans (ha 0).2
  have hunit : ∀ t, ∀ y ∈ xs.map (·.1 t), 0 ≤ y ∧ y ≤ 1 := fun t y hy => by
    obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hy
    exact holds_unit hl0 (hxs x hx).1 (hxs x hx).2 t
  have hterm : ∀ y ∈ xs.map (fun x => x.2.1 + 1 / x.2.1), 0 ≤ y := fun y hy => by
    obtain ⟨z, hz, rfl⟩ := List.mem_map.1 hy
    have := (hxs z hz).1
    positivity
  have hsum := List.sum_nonneg hterm
  -- a factor's constant and its inverse are at most K - C
  have hk : ∀ x ∈ xs, x.2.1 ≤ (xs.map fun x => x.2.1 + 1 / x.2.1).sum ∧
      1 / x.2.1 ≤ (xs.map fun x => x.2.1 + 1 / x.2.1).sum := fun x hx => by
    have hc := (hxs x hx).1
    have := List.single_le_sum hterm _ (List.mem_map.2 ⟨x, hx, rfl⟩)
    exact ⟨by linarith [one_div_pos.2 hc], by linarith⟩
  obtain ⟨m, hm, hv⟩ := exists_gval_eq (A := A) (r := r) (g := count :: (xs.map (·.2.2)).filterMap Factor.horizonOf)
    (List.cons_ne_nil _ _)
  simp only [sval, hv]
  have hpow : 0 < lam ^ val A r m := Real.rpow_pos_of_pos hl0 _
  rcases List.mem_cons.1 hm with rfl | hm
  · have hb := marginal (T := T) (fun t => ⟨(hρ t).1, (hρ t).2.trans (list_prod_le_one (hunit t))⟩) fun t => (ha t).1
    have hsa : ∑ t ∈ Finset.range (T + 1), a t ≤ B * ((T : ℝ) + 1) := by
      simpa [mul_comm] using Finset.sum_le_sum fun t (_ : t ∈ Finset.range (T + 1)) => (ha t).2
    nlinarith [mul_le_mul_of_nonneg_left hT hB, mul_nonneg (mul_nonneg hB hsum) hpow.le]
  · obtain ⟨f, hf, hfm⟩ := List.mem_filterMap.1 hm
    obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hf
    obtain ⟨hc, hh⟩ := hxs x hx
    have hK := hk x hx
    have hfac : ∀ t, ρ t ≤ x.1 t := fun t => (hρ t).2.trans ((gap_of_comp (g := 1 - x.1 t)
      (List.mem_map.2 ⟨x, hx, rfl⟩) (by linarith) (hunit t)).trans_eq (sub_sub_cancel 1 _))
    cases hx2 : x.2.2 with
    | unit => simp [hx2, Factor.horizonOf] at hfm
    | «open» => simp [hx2, Factor.horizonOf] at hfm
    | horizon h' =>
      simp only [hx2, Factor.horizonOf, Option.some.injEq] at hfm
      subst hfm
      rw [hx2] at hh
      calc response ρ a T ≤ response x.1 (fun _ => B) T :=
            response_mono (fun t => ⟨(hρ t).1, hfac t⟩) (fun t => ha t) T
        _ = B * response x.1 (fun _ => 1) T := response_const _ _ _
        _ ≤ B * (x.2.1 * lam ^ val A r h') := mul_le_mul_of_nonneg_left (hh.2 T) hB
        _ ≤ B * (C + (xs.map fun x => x.2.1 + 1 / x.2.1).sum) * lam ^ val A r h' := by
          rw [← mul_assoc]
          gcongr
          linarith [hK.1]
    | gap g =>
      simp only [hx2, Factor.horizonOf, Option.some.injEq] at hfm
      subst hfm
      rw [hx2] at hh
      have hg : 0 < lam ^ val A r g := Real.rpow_pos_of_pos hl0 _
      have hstep : ∀ t, 0 ≤ ρ t ∧ ρ t ≤ 1 - x.2.1 * lam ^ val A r g := fun t =>
        ⟨(hρ t).1, (hfac t).trans (hh t).2⟩
      have hb := contractive hstep (by nlinarith) ha (T := T)
      have hneg : lam ^ val A r (Exp.neg g) = (lam ^ val A r g)⁻¹ := by
        rw [val_neg, Real.rpow_neg hl0.le]
      calc response ρ a T ≤ B / (1 - (1 - x.2.1 * lam ^ val A r g)) := hb
        _ = B * (1 / x.2.1) * lam ^ val A r (Exp.neg g) := by rw [hneg, sub_sub_cancel]; field_simp
        _ ≤ B * (C + (xs.map fun x => x.2.1 + 1 / x.2.1).sum) * lam ^ val A r (Exp.neg g) := by
          gcongr
          linarith [hK.2]

/-- The hypotheses are satisfiable: a gate of ratio 1/2 (gap 1/2 at exponent zero), unit forcings over one position. -/
example : response (fun _ => 1 / 2) (fun _ => 1) 0 ≤ 1 * (1 + ([((fun _ => 1 / 2 : ℕ → ℝ), (1 / 2 : ℝ),
    Factor.gap [])].map fun x => x.2.1 + 1 / x.2.1).sum) * (2 : ℝ) ^ sval ∅ (fun _ => 0) [[[], []]] :=
  memory_sound (A := ∅) (r := fun _ => 0) (count := []) (C := 1) (T := 0) (by decide) (by norm_num)
    (fun x hx => by simp at hx; subst hx; refine ⟨by norm_num, fun t => ?_⟩; simp [val]; norm_num)
    (fun t => by simp) (fun t => by norm_num) (by norm_num) (by simp [val])

end TensorEngine.Core.Memory
