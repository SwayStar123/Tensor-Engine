/- Pseudo-Lipschitz and measurability facts for the embedding of a block program: the embedded input, moment and
   test functions are the block ones composed with coordinate-sum maps (Lipschitz with constant D). -/
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Blocks.Embed

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Blocks

open Programs Programs.GenX
open Limits (PseudoLipschitz)

/-- Composition with a map that is Lipschitz (constant c ≥ 1) and fixes 0 keeps pseudo-Lipschitz regularity. -/
lemma pl_comp_lin {n n' : ℕ} {f : (Fin n → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hf : PseudoLipschitz f L p)
    (A : (Fin n' → ℝ) → (Fin n → ℝ)) (c : ℝ) (hc : 1 ≤ c) (hA0 : A 0 = 0)
    (hA : ∀ u u', ‖A u - A u'‖ ≤ c * ‖u - u'‖) :
    PseudoLipschitz (fun u => f (A u)) (|L| * c ^ (p + 1)) p := by
  intro u u'
  have h1 : ‖A u‖ ≤ c * ‖u‖ := by simpa [hA0] using hA u 0
  have h2 : ‖A u'‖ ≤ c * ‖u'‖ := by simpa [hA0] using hA u' 0
  have hc0 : 0 ≤ c := by linarith
  have hb : 1 + ‖A u‖ + ‖A u'‖ ≤ c * (1 + ‖u‖ + ‖u'‖) := by
    nlinarith [norm_nonneg u, norm_nonneg u']
  have h3 := hf (A u) (A u')
  have h4 : L * (1 + ‖A u‖ + ‖A u'‖) ^ p * ‖A u - A u'‖
      ≤ |L| * (c * (1 + ‖u‖ + ‖u'‖)) ^ p * (c * ‖u - u'‖) := by
    calc L * (1 + ‖A u‖ + ‖A u'‖) ^ p * ‖A u - A u'‖
        ≤ |L| * (1 + ‖A u‖ + ‖A u'‖) ^ p * ‖A u - A u'‖ := by
          gcongr
          exact le_abs_self L
      _ ≤ |L| * (c * (1 + ‖u‖ + ‖u'‖)) ^ p * (c * ‖u - u'‖) := by
          refine mul_le_mul (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) hb p) (abs_nonneg L))
            (hA u u') (norm_nonneg _) (by positivity)
  refine h3.trans (h4.trans (le_of_eq ?_))
  rw [mul_pow]
  ring

lemma norm_rd_sub_le {N : ℕ} (v v' : Fin N → ℝ) (e : ℕ) : |rd v e - rd v' e| ≤ ‖v - v'‖ := by
  unfold rd
  by_cases h : e < N
  · simp only [dif_pos h]
    have := norm_le_pi_norm (v - v') ⟨e, h⟩
    simpa [Real.norm_eq_abs] using this
  · simp [h]

lemma abs_sum_rd_sub_le {N : ℕ} (v v' : Fin N → ℝ) (g : Fin D → ℕ) :
    |(∑ b : Fin D, rd v (g b)) - ∑ b : Fin D, rd v' (g b)| ≤ D * ‖v - v'‖ := by
  rw [← Finset.sum_sub_distrib]
  calc |∑ b : Fin D, (rd v (g b) - rd v' (g b))| ≤ ∑ b : Fin D, |rd v (g b) - rd v' (g b)| :=
        Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ b : Fin D, ‖v - v'‖ := Finset.sum_le_sum fun b _ => norm_rd_sub_le v v' _
    _ = D * ‖v - v'‖ := by simp


variable {D : ℕ} (S : Spec D)

/-- The moments / blocks of a flat vector of k + k D coordinates. -/
def viewM {k : ℕ} (v : Fin (k + k * D) → ℝ) : Fin k → ℝ := fun t => v (Fin.castAdd (k * D) t)

def viewB {k : ℕ} (v : Fin (k + k * D) → ℝ) : Fin k → Fin D → ℝ :=
  fun t c => v (Fin.natAdd k (finProdFinEquiv (t, c)))

/-- Test functions of the block rows `Fin K → Fin D → ℝ`, as functions of K D flat coordinates. -/
def blockFlat {K : ℕ} (f : (Fin K → Fin D → ℝ) → ℝ) : (Fin (K * D) → ℝ) → ℝ :=
  fun v => f (fun t c => v (finProdFinEquiv (t, c)))

/-- The block nonlinearities and moment functions are pseudo-Lipschitz in (moments, blocks), jointly. -/
def BlockPL : Prop :=
  ∀ k, (∀ b : Fin D, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (fun v : Fin (k + k * D) → ℝ =>
      S.Φ k (viewM v) (viewB v) b) L p) ∧
    ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (fun v : Fin (k + k * D) → ℝ => S.Ψ k (viewM v) (viewB v)) L p

/-- The block nonlinearities and moment functions are measurable in (moments, blocks). -/
def BlockMeas : Prop :=
  ∀ k, (∀ b : Fin D, Measurable (fun p : (Fin k → ℝ) × (Fin k → Fin D → ℝ) => S.Φ k p.1 p.2 b)) ∧
    Measurable (fun p : (Fin k → ℝ) × (Fin k → Fin D → ℝ) => S.Ψ k p.1 p.2)

lemma norm_sub_comp_le {N N' : ℕ} (g : Fin N' → Fin N) (v v' : Fin N → ℝ) :
    ‖(fun b => v (g b)) - (fun b => v' (g b))‖ ≤ ‖v - v'‖ := by
  refine (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun b => ?_
  simpa using norm_le_pi_norm (v - v') (g b)

/-- The coordinate-sum map behind the embedded input function: (moments, blocks) read from the embedded
    (moments, row) of stage a. -/
def asmMap (k a : ℕ) (v : Fin (a + a) → ℝ) : Fin (k + k * D) → ℝ := fun i =>
  Fin.addCases (motive := fun _ => ℝ) (fun t => rd (fun b => v (Fin.castAdd a b)) ((t : ℕ) * (D * D)))
    (fun q => ∑ b : Fin D, rd (fun c => v (Fin.natAdd a c))
      ((finProdFinEquiv.symm q).1 * (D * D) + ((b : ℕ) + D * (finProdFinEquiv.symm q).2))) i

lemma asmMap_zero (hD : 0 < D) (k a : ℕ) : asmMap (D := D) k a 0 = 0 := by
  funext i
  refine Fin.addCases (fun t => ?_) (fun q => ?_) i <;> simp [asmMap, rd]

lemma asmMap_lip (hD : 0 < D) (k a : ℕ) (v v' : Fin (a + a) → ℝ) :
    ‖asmMap (D := D) k a v - asmMap k a v'‖ ≤ D * ‖v - v'‖ := by
  have hD1 : (1 : ℝ) ≤ D := by exact_mod_cast hD
  have hn : 0 ≤ (D : ℝ) * ‖v - v'‖ := by positivity
  refine (pi_norm_le_iff_of_nonneg hn).2 fun i => ?_
  refine Fin.addCases (fun t => ?_) (fun q => ?_) i
  · simp only [asmMap, Pi.sub_apply, Fin.addCases_left, Real.norm_eq_abs]
    refine (norm_rd_sub_le _ _ _).trans ?_
    refine (norm_sub_comp_le (Fin.castAdd a) v v').trans ?_
    nlinarith [norm_nonneg (v - v')]
  · simp only [asmMap, Pi.sub_apply, Fin.addCases_right, Real.norm_eq_abs]
    refine (abs_sum_rd_sub_le _ _ _).trans ?_
    gcongr
    exact norm_sub_comp_le (Fin.natAdd a) v v'


lemma asmMap_viewM {k a : ℕ} (v : Fin (a + a) → ℝ) :
    viewM (asmMap (D := D) k a v) = mrect D (fun b => v (Fin.castAdd a b)) k := by
  funext t
  simp [viewM, asmMap, mrect]

lemma asmMap_viewB {k a : ℕ} (v : Fin (a + a) → ℝ) :
    viewB (asmMap (D := D) k a v) = fun t : Fin k => asmRow D (fun c => v (Fin.natAdd a c)) t := by
  funext t c
  simp only [viewB, asmMap, asmRow, Fin.addCases_right, Equiv.symm_apply_apply]

lemma jointPL_eφ (h : BlockPL S) : JointPL (eφ S) := by
  intro a
  by_cases hv : (S.sub a).1.val < S.outD (a / (D * D)) ∧ (S.sub a).2.val < S.inD (a / (D * D))
  · obtain ⟨L, p, hf⟩ := (h (a / (D * D))).1 (S.sub a).2
    have hD1 : (1 : ℝ) ≤ D := by exact_mod_cast S.hD
    refine ⟨|L| * (D : ℝ) ^ (p + 1), p, ?_⟩
    have := pl_comp_lin hf (asmMap (D := D) (a / (D * D)) a) D hD1 (asmMap_zero S.hD _ _) (asmMap_lip S.hD _ _)
    convert this using 2
    simp only [eφ, if_pos hv, asmMap_viewM, asmMap_viewB]
  · refine ⟨0, 0, fun u u' => ?_⟩
    simp [eφ, if_neg hv]

lemma jointPL_eψ (h : BlockPL S) : JointPL (eψ S) := by
  intro a
  by_cases hv : a % (D * D) = 0
  · obtain ⟨L, p, hf⟩ := (h (a / (D * D))).2
    have hD1 : (1 : ℝ) ≤ D := by exact_mod_cast S.hD
    refine ⟨|L| * (D : ℝ) ^ (p + 1), p, ?_⟩
    have := pl_comp_lin hf (asmMap (D := D) (a / (D * D)) a) D hD1 (asmMap_zero S.hD _ _) (asmMap_lip S.hD _ _)
    convert this using 2
    simp only [eψ, if_pos hv, asmMap_viewM, asmMap_viewB]
  · refine ⟨0, 0, fun u u' => ?_⟩
    simp [eψ, if_neg hv]

/-- The block test function as a function of an embedded row: the assembled blocks. -/
def asmMapT (K : ℕ) (u : Fin (K * (D * D)) → ℝ) : Fin (K * D) → ℝ := fun q =>
  ∑ b : Fin D, rd u ((finProdFinEquiv.symm q).1 * (D * D) + ((b : ℕ) + D * (finProdFinEquiv.symm q).2))

lemma asmMapT_zero (K : ℕ) : asmMapT (D := D) K 0 = 0 := by
  funext q
  simp [asmMapT, rd]

lemma asmMapT_lip (K : ℕ) (u u' : Fin (K * (D * D)) → ℝ) :
    ‖asmMapT K u - asmMapT K u'‖ ≤ D * ‖u - u'‖ := by
  have hn : 0 ≤ (D : ℝ) * ‖u - u'‖ := by positivity
  refine (pi_norm_le_iff_of_nonneg hn).2 fun q => ?_
  simp only [asmMapT, Pi.sub_apply, Real.norm_eq_abs]
  exact abs_sum_rd_sub_le _ _ _

/-- A pseudo-Lipschitz block test function is pseudo-Lipschitz as a function of the embedded row. -/
lemma pl_test (hD : 0 < D) {K : ℕ} {f : (Fin K → Fin D → ℝ) → ℝ} (hf : ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (blockFlat f) L p) :
    ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (fun u : Fin (K * (D * D)) → ℝ => f (fun t => asmRow D u t)) L p := by
  obtain ⟨L, p, hf⟩ := hf
  have hD1 : (1 : ℝ) ≤ D := by exact_mod_cast hD
  refine ⟨|L| * (D : ℝ) ^ (p + 1), p, ?_⟩
  have := pl_comp_lin hf (asmMapT (D := D) K) D hD1 (asmMapT_zero K) (asmMapT_lip K)
  convert this using 2
  simp only [blockFlat, asmMapT, Equiv.symm_apply_apply]
  rfl

end TensorEngine.Blocks
