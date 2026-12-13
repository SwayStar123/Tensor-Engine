/- The semantic step under the core's slice and uncorrelated verdicts: if a measure-preserving involution of a draw
   negates one term and fixes the others, their cross moments vanish, so a sum's second moment is the sum of its
   terms'. A flip class's block is a term of this lemma, a block of at most `b` summands has second moment at most `b`
   times theirs. Verifies no graph: `Slices.lean` supplies, per verdict, which term flips alone; that the declared
   flips (`draw`, `odd`, carries, blocks, regroups) are such involutions of the draw stays trusted. -/
import Mathlib.MeasureTheory.Function.L2Space
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Algebra.Order.Chebyshev

namespace TensorEngine.Orthogonal

open MeasureTheory

variable {Ω ι : Type*} [MeasurableSpace Ω] {μ : Measure Ω}

/-- Term `x` of `A` flips alone: a measure-preserving involution negates it and fixes every other term. -/
def Negates (μ : Measure Ω) (A : ι → Ω → ℝ) (x : ι) : Prop :=
  ∃ σ : Ω → Ω, MeasurePreserving σ μ μ ∧ Function.Involutive σ ∧ (∀ ω, A x (σ ω) = -A x ω) ∧
    ∀ z, z ≠ x → ∀ ω, A z (σ ω) = A z ω

/-- A term that flips alone has vanishing cross moment with any other. -/
theorem cross_moment {A : ι → Ω → ℝ} {x y : ι} (h : Negates μ A x) (hne : y ≠ x) :
    ∫ ω, A x ω * A y ω ∂μ = 0 := by
  obtain ⟨σ, hmp, hinv, hx, hy⟩ := h
  let e : Ω ≃ᵐ Ω := ⟨hinv.toPerm σ, hmp.measurable, hmp.measurable⟩
  have h1 : ∫ ω, A x (σ ω) * A y (σ ω) ∂μ = ∫ ω, A x ω * A y ω ∂μ :=
    (hmp.integral_comp' (f := e) (fun ω => A x ω * A y ω) :)
  have h2 : ∫ ω, A x (σ ω) * A y (σ ω) ∂μ = -∫ ω, A x ω * A y ω ∂μ := by
    simp only [hx, hy y hne, neg_mul]
    exact integral_neg _
  linarith

variable {s : Finset ι} {A : ι → Ω → ℝ}

/-- Terms of which, for each pair, one flips alone: the sum's second moment is the sum of the terms' (each in `L²`). -/
theorem sum_second_moment (hL : ∀ x ∈ s, MemLp (A x) 2 μ)
    (hpair : ∀ x ∈ s, ∀ y ∈ s, x ≠ y → Negates μ A x ∨ Negates μ A y) :
    ∫ ω, (∑ x ∈ s, A x ω) ^ 2 ∂μ = ∑ x ∈ s, ∫ ω, A x ω ^ 2 ∂μ := by
  have hint : ∀ x ∈ s, ∀ y ∈ s, Integrable (fun ω => A x ω * A y ω) μ := fun x hx y hy =>
    (hL x hx).integrable_mul (hL y hy)
  have hexp : ∀ ω, (∑ x ∈ s, A x ω) ^ 2 = ∑ x ∈ s, ∑ y ∈ s, A x ω * A y ω := fun ω => by
    rw [sq, Finset.sum_mul_sum]
  simp_rw [hexp]
  rw [integral_finsetSum _ fun x hx => integrable_finsetSum _ fun y hy => hint x hx y hy]
  refine Finset.sum_congr rfl fun x hx => ?_
  rw [integral_finsetSum _ fun y hy => hint x hx y hy, Finset.sum_eq_single x]
  · simp only [sq]
  · intro y hy hne
    rcases hpair x hx y hy (Ne.symm hne) with h | h
    · exact cross_moment h hne
    · rw [show (fun ω => A x ω * A y ω) = fun ω => A y ω * A x ω from funext fun ω => mul_comm _ _]
      exact cross_moment h (Ne.symm hne)
  · intro hx'
    exact absurd hx hx'

/-- Blocks that each flip alone are orthogonal. -/
theorem blocks_orthogonal (hL : ∀ x ∈ s, MemLp (A x) 2 μ) (hall : ∀ x ∈ s, Negates μ A x) :
    ∫ ω, (∑ x ∈ s, A x ω) ^ 2 ∂μ = ∑ x ∈ s, ∫ ω, A x ω ^ 2 ∂μ :=
  sum_second_moment hL fun x hx _ _ _ => Or.inl (hall x hx)

/-- A block of `b` summands has second moment at most `b` times the summands'. -/
theorem block_second_moment {T : ι → Ω → ℝ} (hL : ∀ j ∈ s, MemLp (T j) 2 μ) :
    ∫ ω, (∑ j ∈ s, T j ω) ^ 2 ∂μ ≤ s.card * ∑ j ∈ s, ∫ ω, T j ω ^ 2 ∂μ := by
  have hsq : ∀ j ∈ s, Integrable (fun ω => T j ω ^ 2) μ := fun j hj =>
    ((hL j hj).integrable_mul (hL j hj)).congr (.of_forall fun ω => by simp [sq])
  have hsum : Integrable (fun ω => ∑ j ∈ s, T j ω ^ 2) μ := integrable_finsetSum _ hsq
  have hlhs : Integrable (fun ω => (∑ j ∈ s, T j ω) ^ 2) μ := by
    have : MemLp (fun ω => ∑ j ∈ s, T j ω) 2 μ := by
      have h := memLp_finsetSum' s hL
      rwa [show (∑ i ∈ s, T i) = fun ω => ∑ j ∈ s, T j ω from funext fun ω => Finset.sum_apply ω s T] at h
    exact (this.integrable_mul this).congr (.of_forall fun ω => by simp [sq])
  calc ∫ ω, (∑ j ∈ s, T j ω) ^ 2 ∂μ ≤ ∫ ω, (s.card : ℝ) * ∑ j ∈ s, T j ω ^ 2 ∂μ :=
        integral_mono hlhs (hsum.const_mul _) fun ω => sq_sum_le_card_mul_sum_sq
    _ = s.card * ∑ j ∈ s, ∫ ω, T j ω ^ 2 ∂μ := by
        rw [integral_const_mul, integral_finsetSum _ hsq]

/-- An average's second moment over a lookup-built input (`Core/Overlap.lean`'s `averages`): the weights `p` are
    nonnegative with total at least `c` over `m` positions (`c = 1` for a softmax row; a norm's positive rescale keeps a
    constant), the Gram is `sum_k s_k B_k + R` with `B_k` equality indicators (ones on their diagonals), `s_k >= 0` and
    `R` positive semidefinite (the Gram of the addends that join the lookups), so `p^T G p >= (sum_k s_k) c^2 / m`. -/
theorem convex_gram_lower {m : ℕ} {κ : Type*} (L : Finset κ) (s : κ → ℝ) (p : Fin m → ℝ) (B : κ → Fin m → Fin m → Bool)
    (R : Fin m → Fin m → ℝ) {c : ℝ} (hp : ∀ i, 0 ≤ p i) (hc : 0 ≤ c) (hs : c ≤ ∑ i, p i) (hk : ∀ k, 0 ≤ s k)
    (hB : ∀ k i, B k i i = true) (hR : ∀ x : Fin m → ℝ, 0 ≤ ∑ i, ∑ j, x i * x j * R i j) :
    (∑ k ∈ L, s k) * (c ^ 2 / m) ≤
      (∑ k ∈ L, s k * ∑ i, ∑ j, p i * p j * (if B k i j then 1 else 0)) + ∑ i, ∑ j, p i * p j * R i j := by
  have hdiag : (∑ k ∈ L, s k) * ∑ i, p i ^ 2 ≤ ∑ k ∈ L, s k * ∑ i, ∑ j, p i * p j * (if B k i j then 1 else 0) := by
    rw [Finset.sum_mul]
    refine Finset.sum_le_sum fun k _ => mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun i _ => ?_) (hk k)
    calc p i ^ 2 = p i * p i * (if B k i i then 1 else 0) := by simp [hB k i, sq]
      _ ≤ ∑ j, p i * p j * (if B k i j then 1 else 0) :=
        Finset.single_le_sum (f := fun j => p i * p j * (if B k i j then 1 else 0))
          (fun j _ => by have := hp i; have := hp j; split_ifs <;> positivity) (Finset.mem_univ i)
  have hsum : 0 ≤ ∑ k ∈ L, s k := Finset.sum_nonneg fun k _ => hk k
  have hm : c ^ 2 / m ≤ ∑ i, p i ^ 2 := by
    rcases Nat.eq_zero_or_pos m with rfl | hpos
    · simp [Finset.sum_eq_zero]
    · have : (0 : ℝ) < m := by exact_mod_cast hpos
      rw [div_le_iff₀ this]
      have h1 : c ^ 2 ≤ (∑ i, p i) ^ 2 := pow_le_pow_left₀ hc hs 2
      have h2 := sq_sum_le_card_mul_sum_sq (s := (Finset.univ : Finset (Fin m))) (f := p)
      simp only [Finset.card_univ, Fintype.card_fin] at h2
      linarith
  have hR' := hR p
  nlinarith [mul_le_mul_of_nonneg_left hm hsum]

end TensorEngine.Orthogonal
