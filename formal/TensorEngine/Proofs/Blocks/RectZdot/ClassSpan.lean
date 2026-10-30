/- Rectangular-class Ż: the Ż term is one combination of the inputs for every output channel. For an input channel b,
   the projections E[ξ_(t; b, a) res_k(b)] of the residual on the opposite pairs are, for all output channels a at once,
   the transposed channel Cholesky factors applied to one vector μ_b: a perturbation of the pair coordinates whose
   Gaussian parts add to zero over the output channels leaves the residual fixed (`bRes_shift_prefix`), so it is
   orthogonal to the residual in the Gaussian row (`integral_lin_mul_eq_zero_of_invariant`), and a linear functional
   vanishing on a kernel is a combination of the functionals cutting it out. Hence, with the pivot-free Gram-Schmidt
   identity of the inputs (`bInp_eq_sum_dir`), the Ż term of channel a is Σ_j κ_j bInp_j(a), κ independent of a
   (`bZdot_eq_span`). -/
import TensorEngine.Proofs.Blocks.RectZdot.ClassGauss
import Mathlib.LinearAlgebra.Dual.Lemmas

set_option linter.deprecated false

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Blocks

open Programs Programs.GenX
open Limits (PseudoLipschitz)

variable {D : ℕ} (S : Spec D)

/-! ### Perturbations of the opposite pair coordinates -/

/-- The row perturbation putting the weight d(a, t) on the coordinate (t; c, a) of every opposite use t < k. -/
def deltaOf (K k : ℕ) (c : Fin D) (d : Fin (S.outD k) → Fin k → ℝ) : Fin (K * (D * D)) → ℝ := fun i =>
  ∑ a : Fin (S.outD k), ∑ t : Fin k, if OppUse S t k ∧ (i : ℕ) = eIdx t c (S.chO k a) then d a t else 0

lemma eIdx_chO_inj {k t t' : ℕ} {c : Fin D} {a a' : Fin (S.outD k)}
    (h : eIdx t c (S.chO k a) = eIdx t' c (S.chO k a')) : t = t' ∧ a = a' := by
  obtain ⟨h1, -, h3⟩ := eIdx_injective h
  exact ⟨h1, Fin.ext (Fin.ext_iff.1 (Fin.castLE_injective _ h3))⟩

lemma rd_deltaOf {K k : ℕ} (hk : k < K) (c : Fin D) (d : Fin (S.outD k) → Fin k → ℝ) (u : Fin k)
    (a0 : Fin (S.outD k)) :
    rd (deltaOf S K k c d) (eIdx u c (S.chO k a0)) = if OppUse S u k then d a0 u else 0 := by
  have hlt := eIdx_lt (u.isLt.trans hk) c (S.chO k a0)
  simp only [rd, dif_pos hlt, deltaOf]
  rw [Finset.sum_eq_single a0]
  · rw [Finset.sum_eq_single u]
    · by_cases h : OppUse S u k <;> simp [h]
    · intro t _ htu
      have : ¬ (eIdx (u : ℕ) c (S.chO k a0) = eIdx (t : ℕ) c (S.chO k a0)) := fun h =>
        htu (Fin.ext (eIdx_chO_inj S h).1.symm)
      simp [this]
    · simp
  · intro a _ ha
    refine Finset.sum_eq_zero fun t _ => ?_
    have : ¬ (eIdx (u : ℕ) c (S.chO k a0) = eIdx (t : ℕ) c (S.chO k a)) := fun h =>
      ha (eIdx_chO_inj S h).2.symm
    simp [this]
  · simp

lemma sum_deltaOf_mul {K k : ℕ} (hk : k < K) (c : Fin D) (d : Fin (S.outD k) → Fin k → ℝ)
    (ξ : Fin (K * (D * D)) → ℝ) :
    ∑ i, deltaOf S K k c d i * ξ i
      = ∑ a : Fin (S.outD k), ∑ t : Fin k, if OppUse S t k then d a t * rd ξ (eIdx t c (S.chO k a)) else 0 := by
  simp only [deltaOf, Finset.sum_mul]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun a _ => ?_
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun t _ => ?_
  have hlt := eIdx_lt (t.isLt.trans hk) c (S.chO k a)
  rw [Finset.sum_eq_single ⟨eIdx t c (S.chO k a), hlt⟩]
  · by_cases h : OppUse S t k <;> simp [h, rd, hlt]
  · intro i _ hi
    have : ¬ ((i : ℕ) = eIdx t c (S.chO k a)) := fun h => hi (Fin.ext h)
    simp [this]
  · simp

lemma rd_smul {N : ℕ} (x : ℝ) (δ : Fin N → ℝ) (e : ℕ) : rd (x • δ) e = x * rd δ e := by
  unfold rd
  split_ifs <;> simp

/-- The support of the perturbation. -/
lemma deltaOf_supp {K k : ℕ} (c : Fin D) (hc : (c : ℕ) < S.inD k) (d : Fin (S.outD k) → Fin k → ℝ) (x : ℝ)
    (i : Fin (K * (D * D))) (hi : (x • deltaOf S K k c d) i ≠ 0) :
    ∃ (t : ℕ) (a : Fin (S.inD t)), (i : ℕ) = eIdx t c (S.chI t a) ∧ t < k ∧ S.mat t = S.mat k ∧
      S.tr t = !S.tr k ∧ (c : ℕ) < S.outD t := by
  have hne : deltaOf S K k c d i ≠ 0 := fun h => hi (by simp [h])
  obtain ⟨a, -, ha⟩ := Finset.exists_ne_zero_of_sum_ne_zero hne
  obtain ⟨t, -, ht⟩ := Finset.exists_ne_zero_of_sum_ne_zero ha
  have hcond : OppUse S t k ∧ (i : ℕ) = eIdx t c (S.chO k a) := by
    by_contra h
    exact ht (if_neg h)
  obtain ⟨hopp, hit⟩ := hcond
  obtain ⟨hout, hin⟩ := S.dims_of_opp hopp
  obtain ⟨hmat, htr⟩ := (cls_eq_opp_iff S.mat S.tr).1 hopp
  refine ⟨t, ⟨a, by rw [hin]; exact a.isLt⟩, ?_, t.isLt, hmat, ?_, by rw [hout]; exact hc⟩
  · rw [hit]
    congr 2
  · cases h : S.tr k <;> simp_all

end TensorEngine.Blocks
