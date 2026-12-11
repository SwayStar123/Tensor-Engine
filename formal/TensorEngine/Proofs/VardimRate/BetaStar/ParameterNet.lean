-- owner: S-G9
import TensorEngine.Proofs.VardimRate.BetaStar.Rows
import Mathlib.Algebra.Order.Floor.Semiring

open Finset

noncomputable section

namespace TensorEngine.VardimReal.BetaStar.Program

variable {C : Type} (P : Program C)

/-- The parameter sup ball has an internal grid with polynomial covering size. -/
theorem params_grid (K ε : ℝ) (hK : 0 ≤ K) (hε : 0 < ε) :
    ∃ S : Finset P.Params, S.card ≤ (⌈2*K/ε⌉₊+1)^(2*P.T^2+P.T) ∧
      (∀ θ ∈ S, θ.Bounded K) ∧
      ∀ θ : P.Params, θ.Bounded K → ∃ ψ ∈ S, θ.gap ψ < ε := by
  classical
  let L := ⌈2*K/ε⌉₊+1
  let V := (Fin P.T → Fin P.T → Fin L) ×
    ((Fin P.T → Fin P.T → Fin L) × (Fin P.T → Fin L))
  let coord (i : Fin L) : ℝ := min K (-K+ε*i)
  let grid (v : V) : P.Params :=
    ⟨fun t r => coord (v.1 t r), fun t r => coord (v.2.1 t r), fun t => coord (v.2.2 t)⟩
  have hbc (i : Fin L) : |coord i| ≤ K := by
    apply abs_le.mpr
    unfold coord
    exact ⟨le_min (by linarith) (le_add_of_nonneg_right (by positivity)), min_le_left _ _⟩
  have hc (x : ℝ) (hx : |x| ≤ K) : ∃ i : Fin L, |x-coord i| < ε := by
    obtain ⟨hx₁,hx₂⟩ := abs_le.mp hx
    let u := (x+K)/ε
    let k := ⌊u⌋₊
    have hu : 0 ≤ u := div_nonneg (by linarith) hε.le
    have hul : u ≤ (⌈2*K/ε⌉₊ : ℝ) :=
      (div_le_div_of_nonneg_right (by linarith : x+K ≤ 2*K) hε.le).trans (Nat.le_ceil _)
    have hk : k < L := Nat.lt_succ_of_le (Nat.floor_le_of_le hul)
    have hf : (↑k:ℝ) ≤ u := Nat.floor_le hu
    have hfu : u < (↑k:ℝ)+1 := Nat.lt_floor_add_one u
    have hlow : -K+ε*k ≤ x := by
      have h' := (le_div_iff₀' hε).mp hf
      linarith only [h']
    have hhigh : x < -K+ε*k+ε := by
      have h' := (div_lt_iff₀' hε).mp hfu
      linarith only [h']
    refine ⟨⟨k,hk⟩,?_⟩
    change |x - min K (-K+ε*k)| < ε
    rw [min_eq_right (hlow.trans hx₂), abs_of_nonneg (sub_nonneg.mpr hlow)]
    linarith only [hhigh]
  let S := (univ : Finset V).image grid
  refine ⟨S,?_ ,?_ ,?_⟩
  · refine card_image_le.trans ?_
    rw [card_univ]
    change Fintype.card V ≤ L^(2*P.T^2+P.T)
    simp only [V, Fintype.card_prod, Fintype.card_fun, Fintype.card_fin, ← pow_mul, ← pow_add]
    ring_nf
    exact le_rfl
  · intro θ hθ
    obtain ⟨v,_,rfl⟩ := mem_image.mp hθ
    exact ⟨fun _ _ => ⟨hbc _,hbc _⟩, fun _ => hbc _⟩
  · intro θ hθ
    choose u hu using (fun t r => hc (θ.a t r) (hθ.1 t r).1)
    choose v hv using (fun t r => hc (θ.gamma t r) (hθ.1 t r).2)
    choose w hw using (fun t => hc (θ.mu t) (hθ.2 t))
    let z : V := (u,v,w)
    refine ⟨grid z,mem_image.mpr ⟨z,mem_univ _,rfl⟩,?_⟩
    simp only [Params.gap, max_lt_iff, pi_norm_lt_iff hε, Pi.sub_apply, Real.norm_eq_abs,
      grid,z]
    exact ⟨hu,hv,hw⟩

end TensorEngine.VardimReal.BetaStar.Program
