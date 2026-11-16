/- `kernel_batch_contractions`: P77b (22), (23), (25) and their matrix-kernel form over a held-out batch, from the iid
   batch moments (`Batch`). At the uniform logits the residuals and their means sum to zero, where H0 acts as 1/K. -/
import TensorEngine.Generated.KappaKernel
import TensorEngine.Proofs.KappaKernel.Batch

open Finset

namespace TensorEngine
namespace KappaKernel

variable {Ω : Type*} [Fintype Ω]

lemma iidE_eq (μ : Ω → ℝ) (n : ℕ) (F : (Fin n → Ω) → ℝ) :
    ∑ z : Fin n → Ω, (∏ i, μ (z i)) * F z = iidE μ n F := rfl

/-- A held-out batch's mean over its rows and positions averages like one held-out example. -/
lemma held_mean {μ : Ω → ℝ} (hμ : ∑ ω, μ ω = 1) {B' T : ℕ} (hB' : 0 < B') (F : Ω → Fin T → ℝ) :
    iidE μ B' (fun y => ((B' : ℝ) * T)⁻¹ * ∑ e, ∑ t, F (y e) t) = ∑ ω, μ ω * ((T : ℝ)⁻¹ * ∑ t, F ω t) := by
  rw [iidE_mul, iidE_sum]
  simp only [iidE_coord hμ _ (fun ω => ∑ t, F ω t), Finset.sum_const, Finset.card_univ, Fintype.card_fin,
    nsmul_eq_mul, Finset.mul_sum]
  have : (B' : ℝ) ≠ 0 := by exact_mod_cast hB'.ne'
  have h : (B' : ℝ)⁻¹ * B' = 1 := inv_mul_cancel₀ this
  rw [mul_inv]
  refine Finset.sum_congr rfl fun ω _ => Finset.sum_congr rfl fun t _ => ?_
  linear_combination (μ ω * ((T : ℝ)⁻¹ * F ω t)) * h

theorem general {μ : Ω → ℝ} (hμ : ∑ ω, μ ω = 1) {B B' T K : ℕ} (hB : 0 < B) (hB' : 0 < B')
    (r : Ω → Fin T → Fin K → ℝ) (U : Ω → Fin T → Ω → Fin K → ℝ) (H : Ω → Fin T → Matrix (Fin K) (Fin K) ℝ) :
    iidE μ B' (fun y => iidE μ B (fun z =>
        ((B' : ℝ) * T)⁻¹ * ∑ e, ∑ t, r (y e) t ⬝ᵥ ((B : ℝ)⁻¹ • ∑ b, U (y e) t (z b))))
      = ∑ ω, μ ω * ((T : ℝ)⁻¹ * ∑ t, r ω t ⬝ᵥ ∑ ω', μ ω' • U ω t ω') ∧
    iidE μ B' (fun y => iidE μ B (fun z => ((B' : ℝ) * T)⁻¹ * ∑ e, ∑ t,
        ((B : ℝ)⁻¹ • ∑ b, U (y e) t (z b)) ⬝ᵥ Matrix.mulVec (H (y e) t) ((B : ℝ)⁻¹ • ∑ b, U (y e) t (z b))))
      = ∑ ω, μ ω * ((T : ℝ)⁻¹ * ∑ t, ((B : ℝ)⁻¹ * ∑ ω', μ ω' * (U ω t ω' ⬝ᵥ Matrix.mulVec (H ω t) (U ω t ω'))
          + ((B : ℝ) - 1) / B * ((∑ ω', μ ω' • U ω t ω') ⬝ᵥ
            Matrix.mulVec (H ω t) (∑ ω', μ ω' • U ω t ω')))) := by
  have hlin : ∀ ω t, iidE μ B (fun z => r ω t ⬝ᵥ ((B : ℝ)⁻¹ • ∑ b, U ω t (z b)))
      = r ω t ⬝ᵥ ∑ ω', μ ω' • U ω t ω' := fun ω t => iidE_linear hμ hB (U ω t) (r ω t)
  have hquad := fun ω t => iidE_quad hμ hB (U ω t) (H ω t)
  constructor
  · have inner : ∀ y : Fin B' → Ω, iidE μ B (fun z =>
        ((B' : ℝ) * T)⁻¹ * ∑ e, ∑ t, r (y e) t ⬝ᵥ ((B : ℝ)⁻¹ • ∑ b, U (y e) t (z b)))
        = ((B' : ℝ) * T)⁻¹ * ∑ e, ∑ t, r (y e) t ⬝ᵥ ∑ ω', μ ω' • U (y e) t ω' := by
      intro y
      simp only [iidE_mul, iidE_sum, hlin]
    simp only [inner]
    exact held_mean hμ hB' (fun ω t => r ω t ⬝ᵥ ∑ ω', μ ω' • U ω t ω')
  · have inner : ∀ y : Fin B' → Ω, iidE μ B (fun z => ((B' : ℝ) * T)⁻¹ * ∑ e, ∑ t,
        ((B : ℝ)⁻¹ • ∑ b, U (y e) t (z b)) ⬝ᵥ Matrix.mulVec (H (y e) t) ((B : ℝ)⁻¹ • ∑ b, U (y e) t (z b)))
        = ((B' : ℝ) * T)⁻¹ * ∑ e, ∑ t, ((B : ℝ)⁻¹ * ∑ ω', μ ω' * (U (y e) t ω' ⬝ᵥ
            Matrix.mulVec (H (y e) t) (U (y e) t ω')) + ((B : ℝ) - 1) / B * ((∑ ω', μ ω' • U (y e) t ω') ⬝ᵥ
            Matrix.mulVec (H (y e) t) (∑ ω', μ ω' • U (y e) t ω'))) := by
      intro y
      simp only [iidE_mul, iidE_sum, hquad]
    simp only [inner]
    exact held_mean hμ hB' (fun ω t => (B : ℝ)⁻¹ * ∑ ω', μ ω' * (U ω t ω' ⬝ᵥ Matrix.mulVec (H ω t) (U ω t ω'))
      + ((B : ℝ) - 1) / B * ((∑ ω', μ ω' • U ω t ω') ⬝ᵥ Matrix.mulVec (H ω t) (∑ ω', μ ω' • U ω t ω')))

/-- P77b (22), (23) and E |t|² as a double kernel contraction. -/
theorem single_row {X : Type*} [Fintype X] (K B : ℕ) (ρ : X → ℝ) (π : X → Fin K → ℝ) (k : X → X → ℝ)
    (hρ : ∑ x, ρ x = 1) (hπ : ∀ x, ∑ y, π x y = 1) (hB : 0 < B) :
    let u : Fin K → ℝ := fun _ => (K : ℝ)⁻¹
    let r0 : Fin K → Fin K → ℝ := fun y => u - Pi.single y 1
    let H0 : Matrix (Fin K) (Fin K) ℝ := Matrix.diagonal u - Matrix.vecMulVec u u
    let μ : X × Fin K → ℝ := fun w => ρ w.1 * π w.1 w.2
    let V : X → (Fin B → X × Fin K) → Fin K → ℝ := fun x z => (B : ℝ)⁻¹ • ∑ b, k x (z b).1 • r0 (z b).2
    let e : X → Fin K → ℝ := fun x => u - π x
    let t : X → Fin K → ℝ := fun x => ∑ x', ρ x' • k x x' • e x'
    ∑ x, ∑ y, ρ x * π x y * iidE μ B (fun z => r0 y ⬝ᵥ V x z) = ∑ x, ∑ x', ρ x * ρ x' * k x x' * (e x ⬝ᵥ e x') ∧
      ∑ x, ∑ y, ρ x * π x y * iidE μ B (fun z => V x z ⬝ᵥ Matrix.mulVec H0 (V x z))
        = (K : ℝ)⁻¹ * ((1 - (K : ℝ)⁻¹) / B * ∑ x, ∑ x', ρ x * ρ x' * k x x' ^ 2
            + ((B : ℝ) - 1) / B * ∑ x, ρ x * (t x ⬝ᵥ t x)) ∧
      ∑ x, ρ x * (t x ⬝ᵥ t x) = ∑ x, ∑ x', ∑ x'', ρ x * ρ x' * ρ x'' * (k x x' * k x x'' * (e x' ⬝ᵥ e x'')) := by
  intro u r0 H0 μ V e t
  have hK : 0 < K := by
    rcases Nat.eq_zero_or_pos K with h | h
    · obtain ⟨x, -⟩ : (Finset.univ : Finset X).Nonempty := by
        by_contra hX
        rw [Finset.not_nonempty_iff_eq_empty] at hX
        simp [hX] at hρ
      have := hπ x
      subst h
      simp at this
    · exact h
  have hμ : ∑ w, μ w = 1 := by
    simp only [μ, Fintype.sum_prod_type, ← Finset.mul_sum, hπ, mul_one, hρ]
  have hsum_r0 : ∀ y, ∑ i, r0 y i = 0 := sum_r0 hK
  have hsum_e : ∀ x, ∑ i, e x i = 0 := by
    intro x
    have : (K : ℝ) ≠ 0 := by exact_mod_cast hK.ne'
    simp [e, u, Finset.sum_sub_distrib, hπ x, this]
  have hmix : ∀ x, ∑ y, π x y • r0 y = e x := fun x => mix_r0 (hπ x)
  have hmean : ∀ x, ∑ w, μ w • (k x w.1 • r0 w.2) = t x := by
    intro x
    simp only [μ, t, Fintype.sum_prod_type, ← hmix, Finset.smul_sum, smul_smul]
    exact Finset.sum_congr rfl fun x' _ => Finset.sum_congr rfl fun y _ => by ring_nf
  have hlin : ∀ x y, iidE μ B (fun z => r0 y ⬝ᵥ V x z) = r0 y ⬝ᵥ t x := by
    intro x y
    rw [← hmean x]
    exact iidE_linear hμ hB (fun w => k x w.1 • r0 w.2) (r0 y)
  have hquad : ∀ x, iidE μ B (fun z => V x z ⬝ᵥ Matrix.mulVec H0 (V x z))
      = (K : ℝ)⁻¹ * ((1 - (K : ℝ)⁻¹) / B * ∑ x', ρ x' * k x x' ^ 2 + ((B : ℝ) - 1) / B * (t x ⬝ᵥ t x)) := by
    intro x
    have h := iidE_quad hμ hB (fun w => k x w.1 • r0 w.2) H0
    rw [hmean x] at h
    refine h.trans ?_
    have h1 : ∀ w : X × Fin K, (k x w.1 • r0 w.2) ⬝ᵥ Matrix.mulVec H0 (k x w.1 • r0 w.2)
        = (K : ℝ)⁻¹ * (k x w.1 ^ 2 * (1 - (K : ℝ)⁻¹)) := by
      intro w
      rw [H0_quad (by simp only [Pi.smul_apply, smul_eq_mul]; rw [← Finset.mul_sum, hsum_r0, mul_zero]), smul_dotProduct, dotProduct_smul, r0_dot hK,
        smul_eq_mul, smul_eq_mul]
      ring
    have ht : ∑ i, t x i = 0 := sum_comb_zero _ _ _ fun x' => by
      simp [Pi.smul_apply, ← Finset.mul_sum, hsum_e]
    rw [H0_quad ht]
    simp only [h1, μ, Fintype.sum_prod_type]
    have e2 : ∀ x', ∑ y, ρ x' * π x' y * ((K : ℝ)⁻¹ * (k x x' ^ 2 * (1 - (K : ℝ)⁻¹)))
        = ρ x' * ((K : ℝ)⁻¹ * (k x x' ^ 2 * (1 - (K : ℝ)⁻¹))) := by
      intro x'
      rw [← Finset.sum_mul, ← Finset.mul_sum, hπ x', mul_one]
    simp only [e2, Finset.mul_sum, mul_add]
    congr 1
    · exact Finset.sum_congr rfl fun i _ => by ring
    · ring
  refine ⟨?_, ?_, ?_⟩
  · simp only [hlin]
    refine Finset.sum_congr rfl fun x _ => ?_
    have hx : ∑ y, ρ x * π x y * (r0 y ⬝ᵥ t x) = ρ x * (e x ⬝ᵥ t x) := by
      rw [← hmix x, sum_dotProduct, Finset.mul_sum]
      exact Finset.sum_congr rfl fun y _ => by rw [smul_dotProduct, smul_eq_mul]; ring
    rw [hx]
    simp only [t, dotProduct_sum, dotProduct_smul, smul_eq_mul, Finset.mul_sum]
    exact Finset.sum_congr rfl fun x' _ => by ring
  · have hy : ∀ x, ∑ y, ρ x * π x y * ((K : ℝ)⁻¹ * ((1 - (K : ℝ)⁻¹) / B * ∑ x', ρ x' * k x x' ^ 2
        + ((B : ℝ) - 1) / B * (t x ⬝ᵥ t x))) = ρ x * ((K : ℝ)⁻¹ * ((1 - (K : ℝ)⁻¹) / B * ∑ x', ρ x' * k x x' ^ 2
        + ((B : ℝ) - 1) / B * (t x ⬝ᵥ t x))) := by
      intro x
      rw [← Finset.sum_mul, ← Finset.mul_sum, hπ x, mul_one]
    simp only [hquad, hy]
    simp only [mul_add, Finset.sum_add_distrib, Finset.mul_sum]
    congr 1
    · exact Finset.sum_congr rfl fun x _ => Finset.sum_congr rfl fun x' _ => by ring
    · exact Finset.sum_congr rfl fun x _ => by ring
  · simp only [t, dotProduct_sum, sum_dotProduct, dotProduct_smul, smul_dotProduct, smul_eq_mul, Finset.mul_sum]
    exact Finset.sum_congr rfl fun x _ => Finset.sum_congr rfl fun x' _ => Finset.sum_congr rfl fun x'' _ => by
      rw [dotProduct_comm (e x'')]
      ring

/-- P77b (25): B iid sequences, the held position uniform. -/
theorem sequence (K B T : ℕ) (μ : Ω → ℝ) (Y : Ω → Fin T → Fin K) (k : Ω → Fin T → Ω → Fin T → ℝ)
    (hμ : ∑ ω, μ ω = 1) (hB : 0 < B) (hK : 0 < K) :
    let u : Fin K → ℝ := fun _ => (K : ℝ)⁻¹
    let r0 : Fin K → Fin K → ℝ := fun y => u - Pi.single y 1
    let H0 : Matrix (Fin K) (Fin K) ℝ := Matrix.diagonal u - Matrix.vecMulVec u u
    let Ut : Ω → Fin T → Ω → Fin K → ℝ := fun ω t ω' => (T : ℝ)⁻¹ • ∑ s, k ω t ω' s • r0 (Y ω' s)
    let tt : Ω → Fin T → Fin K → ℝ := fun ω t => ∑ ω', μ ω' • Ut ω t ω'
    let V : Ω → Fin T → (Fin B → Ω) → Fin K → ℝ := fun ω t z => (B : ℝ)⁻¹ • ∑ b, Ut ω t (z b)
    ∑ ω, μ ω * ((T : ℝ)⁻¹ * ∑ t, iidE μ B (fun z => r0 (Y ω t) ⬝ᵥ V ω t z))
        = ∑ ω, μ ω * ((T : ℝ)⁻¹ * ∑ t, r0 (Y ω t) ⬝ᵥ tt ω t) ∧
      ∑ ω, μ ω * ((T : ℝ)⁻¹ * ∑ t, iidE μ B (fun z => V ω t z ⬝ᵥ Matrix.mulVec H0 (V ω t z)))
        = (K : ℝ)⁻¹ * ((B : ℝ)⁻¹ * ∑ ω, μ ω * ((T : ℝ)⁻¹ * ∑ t, ∑ ω', μ ω' * (Ut ω t ω' ⬝ᵥ Ut ω t ω'))
            + ((B : ℝ) - 1) / B * ∑ ω, μ ω * ((T : ℝ)⁻¹ * ∑ t, tt ω t ⬝ᵥ tt ω t)) := by
  intro u r0 H0 Ut tt V
  have hU : ∀ ω t ω', ∑ i, Ut ω t ω' i = 0 := fun ω t ω' => by
    simp only [Ut, Pi.smul_apply, smul_eq_mul]
    rw [← Finset.mul_sum, sum_comb_zero _ _ _ fun s => sum_r0 hK (Y ω' s), mul_zero]
  have htt : ∀ ω t, ∑ i, tt ω t i = 0 := fun ω t => sum_comb_zero _ _ _ (hU ω t)
  constructor
  · have hl : ∀ ω t, iidE μ B (fun z => r0 (Y ω t) ⬝ᵥ V ω t z) = r0 (Y ω t) ⬝ᵥ tt ω t :=
      fun ω t => iidE_linear hμ hB (Ut ω t) (r0 (Y ω t))
    simp only [hl]
  · have hq : ∀ ω t, iidE μ B (fun z => V ω t z ⬝ᵥ Matrix.mulVec H0 (V ω t z))
        = (K : ℝ)⁻¹ * ((B : ℝ)⁻¹ * ∑ ω', μ ω' * (Ut ω t ω' ⬝ᵥ Ut ω t ω')
            + ((B : ℝ) - 1) / B * (tt ω t ⬝ᵥ tt ω t)) := by
      intro ω t
      rw [iidE_quad hμ hB (Ut ω t) H0, H0_quad (htt ω t)]
      have hd : ∀ ω', Ut ω t ω' ⬝ᵥ Matrix.mulVec H0 (Ut ω t ω') = (K : ℝ)⁻¹ * (Ut ω t ω' ⬝ᵥ Ut ω t ω') :=
        fun ω' => H0_quad (hU ω t ω')
      have hs : ∑ ω', μ ω' * ((K : ℝ)⁻¹ * (Ut ω t ω' ⬝ᵥ Ut ω t ω'))
          = (K : ℝ)⁻¹ * ∑ ω', μ ω' * (Ut ω t ω' ⬝ᵥ Ut ω t ω') := by
        rw [Finset.mul_sum]
        exact Finset.sum_congr rfl fun _ _ => by ring
      simp only [hd, hs]
      ring
    simp only [hq, mul_add, Finset.sum_add_distrib, Finset.mul_sum]
    congr 1
    · exact Finset.sum_congr rfl fun ω _ => Finset.sum_congr rfl fun t _ => Finset.sum_congr rfl fun ω' _ => by ring
    · exact Finset.sum_congr rfl fun ω _ => Finset.sum_congr rfl fun t _ => by ring

theorem kernel_batch_contractions : kernel_batch_contractions_identity := by
  refine ⟨?_, ?_, ?_⟩
  · intro Ω _ μ B B' T K r 𝒦 H _ hμ hB hB' E U V τ
    simp only [E, iidE_eq]
    exact general hμ hB hB' r U H
  · intro X _ K B ρ π k _ hρ _ hπ hB
    exact single_row K B ρ π k hρ hπ hB
  · intro Ω _ K B T μ Y k _ hμ hB hK
    exact sequence K B T μ Y k hμ hB hK

end KappaKernel
end TensorEngine
