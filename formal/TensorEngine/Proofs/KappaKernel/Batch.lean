/- `kernel_batch_contractions`: expectations over iid batches drawn from a finite law, as finite sums. A function of
   one draw averages to its law's mean, a product of two distinct draws' functions to the product of means, so a
   batch-mean tangent's quadratic form splits into its B diagonal and B (B - 1) off-diagonal pairs. -/
import TensorEngine.Proofs.KappaKernel.Uniform

open Finset

namespace TensorEngine
namespace KappaKernel

variable {Ω : Type*} [Fintype Ω]

/-- The expectation of F over n iid draws from the weights μ. -/
def iidE (μ : Ω → ℝ) (n : ℕ) (F : (Fin n → Ω) → ℝ) : ℝ := ∑ z : Fin n → Ω, (∏ i, μ (z i)) * F z

lemma iidE_sum {μ : Ω → ℝ} {n : ℕ} {ι : Type*} (s : Finset ι) (F : ι → (Fin n → Ω) → ℝ) :
    iidE μ n (fun z => ∑ a ∈ s, F a z) = ∑ a ∈ s, iidE μ n (F a) := by
  simp only [iidE, Finset.mul_sum]
  exact Finset.sum_comm

lemma iidE_mul {μ : Ω → ℝ} {n : ℕ} (c : ℝ) (F : (Fin n → Ω) → ℝ) :
    iidE μ n (fun z => c * F z) = c * iidE μ n F := by
  simp only [iidE, Finset.mul_sum]
  exact Finset.sum_congr rfl fun _ _ => by ring

/-- Σ_z Π_i f_i (z_i) = Π_i Σ_ω f_i ω. -/
lemma sum_prod_pi {n : ℕ} (f : Fin n → Ω → ℝ) : ∑ z : Fin n → Ω, ∏ i, f i (z i) = ∏ i, ∑ ω, f i ω := by
  rw [Finset.prod_univ_sum]
  simp

lemma iidE_coord {μ : Ω → ℝ} (hμ : ∑ ω, μ ω = 1) {n : ℕ} (b : Fin n) (g : Ω → ℝ) :
    iidE μ n (fun z => g (z b)) = ∑ ω, μ ω * g ω := by
  have h : ∀ z : Fin n → Ω, (∏ i, μ (z i)) * g (z b) = ∏ i, μ (z i) * (if i = b then g (z i) else 1) := by
    intro z
    rw [Finset.prod_mul_distrib, Finset.prod_ite_eq' Finset.univ b]
    simp
  have hs : ∀ i, ∑ ω, μ ω * (if i = b then g ω else 1) = if i = b then ∑ ω, μ ω * g ω else 1 := by
    intro i
    split_ifs <;> simp [hμ]
  simp only [iidE, h]
  rw [sum_prod_pi (fun i ω => μ ω * (if i = b then g ω else 1))]
  simp only [hs, Finset.prod_ite_eq' Finset.univ b, Finset.mem_univ, ite_true]

lemma iidE_pair {μ : Ω → ℝ} (hμ : ∑ ω, μ ω = 1) {n : ℕ} {b c : Fin n} (hbc : b ≠ c) (g h : Ω → ℝ) :
    iidE μ n (fun z => g (z b) * h (z c)) = (∑ ω, μ ω * g ω) * ∑ ω, μ ω * h ω := by
  have e : ∀ z : Fin n → Ω, (∏ i, μ (z i)) * (g (z b) * h (z c))
      = ∏ i, μ (z i) * ((if i = b then g (z i) else 1) * (if i = c then h (z i) else 1)) := by
    intro z
    rw [Finset.prod_mul_distrib, Finset.prod_mul_distrib, Finset.prod_ite_eq' Finset.univ b,
      Finset.prod_ite_eq' Finset.univ c]
    simp
  have hs : ∀ i, ∑ ω, μ ω * ((if i = b then g ω else 1) * (if i = c then h ω else 1))
      = (if i = b then ∑ ω, μ ω * g ω else 1) * (if i = c then ∑ ω, μ ω * h ω else 1) := by
    intro i
    by_cases hb : i = b
    · subst hb
      simp [hbc]
    · by_cases hc : i = c
      · subst hc
        simp [hb]
      · simp [hb, hc, hμ]
  simp only [iidE, e]
  rw [sum_prod_pi (fun i ω => μ ω * ((if i = b then g ω else 1) * (if i = c then h ω else 1)))]
  simp only [hs, Finset.prod_mul_distrib, Finset.prod_ite_eq' Finset.univ b, Finset.prod_ite_eq' Finset.univ c,
    Finset.mem_univ, ite_true]

variable {K : ℕ}

/-- The batch-mean tangent's linear part: E (r ⬝ (1/B) Σ_b U (z_b)) = r ⬝ Σ_ω μ ω U ω. -/
lemma iidE_linear {μ : Ω → ℝ} (hμ : ∑ ω, μ ω = 1) {B : ℕ} (hB : 0 < B) (U : Ω → Fin K → ℝ) (r : Fin K → ℝ) :
    iidE μ B (fun z => r ⬝ᵥ ((B : ℝ)⁻¹ • ∑ b, U (z b))) = r ⬝ᵥ ∑ ω, μ ω • U ω := by
  have e : ∀ z : Fin B → Ω, r ⬝ᵥ ((B : ℝ)⁻¹ • ∑ b, U (z b)) = (B : ℝ)⁻¹ * ∑ b, r ⬝ᵥ U (z b) := by
    intro z
    rw [dotProduct_smul, dotProduct_sum, smul_eq_mul]
  simp only [e]
  rw [iidE_mul, iidE_sum]
  simp only [iidE_coord hμ _ (fun ω => r ⬝ᵥ U ω), Finset.sum_const, Finset.card_univ, Fintype.card_fin,
    nsmul_eq_mul, dotProduct_sum, dotProduct_smul, smul_eq_mul]
  have : (B : ℝ) ≠ 0 := by exact_mod_cast hB.ne'
  field_simp

/-- The batch-mean tangent's quadratic form: B diagonal pairs at the one-draw moment, B (B - 1) at the mean's. -/
lemma iidE_quad {μ : Ω → ℝ} (hμ : ∑ ω, μ ω = 1) {B : ℕ} (hB : 0 < B) (U : Ω → Fin K → ℝ)
    (H : Matrix (Fin K) (Fin K) ℝ) :
    iidE μ B (fun z => ((B : ℝ)⁻¹ • ∑ b, U (z b)) ⬝ᵥ Matrix.mulVec H ((B : ℝ)⁻¹ • ∑ b, U (z b)))
      = (B : ℝ)⁻¹ * ∑ ω, μ ω * (U ω ⬝ᵥ Matrix.mulVec H (U ω))
        + ((B : ℝ) - 1) / B * ((∑ ω, μ ω • U ω) ⬝ᵥ Matrix.mulVec H (∑ ω, μ ω • U ω)) := by
  set m := ∑ ω, μ ω • U ω
  have e : ∀ z : Fin B → Ω, ((B : ℝ)⁻¹ • ∑ b, U (z b)) ⬝ᵥ Matrix.mulVec H ((B : ℝ)⁻¹ • ∑ b, U (z b))
      = ((B : ℝ)⁻¹ * (B : ℝ)⁻¹) * ∑ b, ∑ c, ∑ i, ∑ j, U (z b) i * (H i j * U (z c) j) := by
    intro z
    rw [Matrix.mulVec_smul, smul_dotProduct, dotProduct_smul, Matrix.mulVec_sum, sum_dotProduct]
    simp only [dotProduct_sum, dot_mulVec, smul_eq_mul]
    ring
  have hpair : ∀ b c : Fin B, iidE μ B (fun z => ∑ i, ∑ j, U (z b) i * (H i j * U (z c) j))
      = if b = c then ∑ ω, μ ω * (U ω ⬝ᵥ Matrix.mulVec H (U ω)) else m ⬝ᵥ Matrix.mulVec H m := by
    intro b c
    split_ifs with hbc
    · subst hbc
      rw [iidE_coord hμ b (fun ω => ∑ i, ∑ j, U ω i * (H i j * U ω j))]
      simp only [dot_mulVec]
    · rw [iidE_sum]
      simp only [iidE_sum]
      have h2 : ∀ i j, iidE μ B (fun z => U (z b) i * (H i j * U (z c) j))
          = (∑ ω, μ ω * U ω i) * ∑ ω, μ ω * (H i j * U ω j) :=
        fun i j => iidE_pair hμ hbc (fun ω => U ω i) (fun ω => H i j * U ω j)
      simp only [h2, dot_mulVec, m, Finset.sum_apply, Pi.smul_apply, smul_eq_mul, Finset.mul_sum]
      refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
      exact Finset.sum_congr rfl fun ω _ => by ring
  simp only [e]
  rw [iidE_mul, iidE_sum]
  simp only [iidE_sum, hpair]
  have hcount : ∀ (A C : ℝ), ∑ b : Fin B, ∑ c : Fin B, (if b = c then A else C) = B * A + ((B : ℝ) * B - B) * C := by
    intro A C
    have : ∀ b : Fin B, ∑ c : Fin B, (if b = c then A else C) = (A - C) + B * C := by
      intro b
      have e : ∀ c : Fin B, (if b = c then A else C) = (if b = c then A - C else 0) + C := fun c => by
        split_ifs <;> ring
      simp only [e, Finset.sum_add_distrib, Finset.sum_ite_eq, Finset.mem_univ, ite_true, Finset.sum_const,
        Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    simp only [this, Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    ring
  rw [hcount]
  have : (B : ℝ) ≠ 0 := by exact_mod_cast hB.ne'
  field_simp

end KappaKernel
end TensorEngine
