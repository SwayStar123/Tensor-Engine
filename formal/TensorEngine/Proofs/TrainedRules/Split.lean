/- The init weight's action on a change that splits into a part built through W0^T and a part independent of W0
   (claims.PROPAGATION_SPLIT, `rules.propagation_gain`).

   A change dx of a linear layer's input is the sum of a part `B` with ANY dependence on the init matrix W0 (built by
   backpropagation through W0 itself, or anything else) and a part `Ee` independent of W0. On the operator-norm event E
   (|W0 v|^2 <= 64 sd^2 (m + n) |v|^2 for all v; for Gaussian entries its complement has probability at most
   (9 e^-8)^(m+n)), with the change truncated to E as in `LinearNode.lean`:
       E ms(k W0 dx) <= 2 (64 k^2 sd^2 (n + n^2/m)) E ms(1_E B) + 2 k^2 sd^2 n E ms(Ee):
   the operator norm for the built part (no hypothesis on how it depends on W0), independence and the orthogonality of
   W0's entries for the rest (`EQ_linear_init`). With the built part of relative size `qs` (E ms(1_E B) <= qs E ms dx)
   and the rest no larger than the change up to a constant, the gain is at most
   128 qs (n + n^2/m) + 2 Ke n, whose scale is the model's `propagationGain` for the share s of the built part
   (`upper_split_gain`): max(fan_in/2, fan_in - fan_out/2 + s) (`propagationGain_ge`).

   `nodeHyp_linear_split` is `nodeHyp_linear_trained` with this decomposition in place of the operator-norm bound on
   the whole change (it IS that theorem for share 0: B = dx, Ee = 0). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Composition3.RectOpNorm
import TensorEngine.Proofs.RuleCheck.Link4Claims
import TensorEngine.Proofs.RuleCheck.Link7
import TensorEngine.Proofs.TrainedRules.GaussFields
import TensorEngine.Proofs.TrainedRules.OpNorm
import TensorEngine.Proofs.TrainedRules.SplitBasic

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Trained

open Exp TensorEngine.Rules

variable {A : Finset String} {r : String → ℝ}

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]

/-- **The init part's action on a split change**: for ANY dependence of B on W0 (and any B in L^2), a part Ee
    independent of the rows of W0, and the change truncated to the event E on which W0 has the operator-norm bound,
    E ms(k W0 dx) <= 2 k^2 sd^2 (64 (n + n^2/m)) E ms(1_E B) + 2 k^2 sd^2 n E ms(Ee). -/
theorem EQ_linRV_split_le {m nn : ℝ → ℕ} (kf sd : ℝ → ℝ) (W : ∀ N, Fin (m N) → Fin (nn N) → Ω N → ℝ)
    (B Ee : ∀ N, Ω N → Fin (nn N) → ℝ) (E : ∀ N, Set (Ω N)) (N : ℝ) (hm : 0 < m N) (hnn : 0 < nn N)
    (hEm : MeasurableSet (E N))
    (hop : ∀ ω ∈ E N, OpBound (m N) (nn N) (64 * sd N ^ 2) (fun i j => W N i j ω))
    (hW2 : ∀ i j, MemLp (W N i j) 2) (hB2 : ∀ j, MemLp (fun ω => B N ω j) 2)
    (hE2 : ∀ j, MemLp (fun ω => Ee N ω j) 2)
    (horth : ∀ i j j', j ≠ j' → ∫ ω, W N i j ω * W N i j' ω = 0) (hsd : ∀ i j, ∫ ω, (W N i j ω) ^ 2 = sd N ^ 2)
    (hind : ∀ i, IndepFun (fun ω j => W N i j ω) (fun ω j => Ee N ω j)) :
    EQ Ω m (linRV m nn kf (fun N ω i j => W N i j ω)
        (fun N ω j => (E N).indicator (fun ω => B N ω j + Ee N ω j) ω)) N
      ≤ 2 * (kf N ^ 2 * sd N ^ 2 * (64 * ((nn N : ℝ) + (nn N : ℝ) ^ 2 / m N))
            * EQ Ω nn (fun N ω j => (E N).indicator (fun ω => B N ω j) ω) N)
        + 2 * (kf N ^ 2 * sd N ^ 2 * ((nn N : ℝ) * EQ Ω nn Ee N)) := by
  classical
  set c1 : ℝ := kf N ^ 2 * (64 * sd N ^ 2) * ((nn N : ℝ) + (nn N : ℝ) ^ 2 / m N) with hc1
  have hc1_0 : 0 ≤ c1 := by positivity
  -- the truncated built part and the independent part's image, with their integrability
  have hB1 : ∀ j, MemLp (fun ω => (E N).indicator (fun ω => B N ω j) ω) 2 := fun j => (hB2 j).indicator hEm
  have iB1 : Integrable (fun ω => Ops.meanSquare (nn N) (fun j => (E N).indicator (fun ω => B N ω j) ω)) := by
    simp only [Ops.meanSquare_eq]
    exact (integrable_finset_sum _ fun j _ => (hB1 j).integrable_sq).div_const _
  have hY2 : ∀ i, MemLp (fun ω => Ops.linear (kf N) (fun i j => W N i j ω) (Ee N ω) i) 2 := by
    intro i
    have hprod : ∀ j, MemLp (fun ω => W N i j ω * Ee N ω j) 2 := fun j =>
      memLp_two_mul_of_indep (hW2 i j) (hE2 j) ((hind i).comp
        (φ := fun y : Fin (nn N) → ℝ => y j) (ψ := fun y : Fin (nn N) → ℝ => y j) (by fun_prop) (by fun_prop))
    have hs := (memLp_finset_sum Finset.univ fun j _ => hprod j).mul_const (kf N)
    have he : (fun ω => Ops.linear (kf N) (fun i j => W N i j ω) (Ee N ω) i)
        = fun ω => (∑ j, W N i j ω * Ee N ω j) * kf N := by
      funext ω; simp [Ops.linear_apply]
    rw [he]; exact hs
  have iLe : Integrable (fun ω => Ops.meanSquare (m N)
      (Ops.linear (kf N) (fun i j => W N i j ω) (Ee N ω))) := by
    simp only [Ops.meanSquare_eq]
    exact (integrable_finset_sum _ fun i _ => (hY2 i).integrable_sq).div_const _
  -- the pointwise bound
  have hpt : ∀ ω, Ops.meanSquare (m N) (Ops.linear (kf N) (fun i j => W N i j ω)
        (fun j => (E N).indicator (fun ω => B N ω j + Ee N ω j) ω))
      ≤ 2 * (c1 * Ops.meanSquare (nn N) (fun j => (E N).indicator (fun ω => B N ω j) ω)
          + Ops.meanSquare (m N) (Ops.linear (kf N) (fun i j => W N i j ω) (Ee N ω))) := by
    intro ω
    by_cases hω : ω ∈ E N
    · simp only [Set.indicator_of_mem hω]
      rw [linear_add_apply]
      refine (ms_add_le _ _ _).trans ?_
      have hB := ms_linear_le_of_opBound hm hnn (kf N) _ (fun i j => W N i j ω) (hop ω hω) (fun j => B N ω j)
      nlinarith [hB, Ops.meanSquare_nonneg (m N) (Ops.linear (kf N) (fun i j => W N i j ω) (Ee N ω))]
    · simp only [Set.indicator_of_notMem hω]
      have h0 : Ops.linear (kf N) (fun i j => W N i j ω) (fun _ => (0 : ℝ)) = fun _ => 0 := by
        funext i; simp [Ops.linear_apply]
      simp only [h0, ms_zero]
      have := Ops.meanSquare_nonneg (m N) (Ops.linear (kf N) (fun i j => W N i j ω) (Ee N ω))
      nlinarith
  have hint : Integrable (fun ω => 2 * (c1 * Ops.meanSquare (nn N)
      (fun j => (E N).indicator (fun ω => B N ω j) ω) + Ops.meanSquare (m N)
        (Ops.linear (kf N) (fun i j => W N i j ω) (Ee N ω)))) :=
    ((iB1.const_mul c1).add iLe).const_mul 2
  have h1 : EQ Ω m (linRV m nn kf (fun N ω i j => W N i j ω)
        (fun N ω j => (E N).indicator (fun ω => B N ω j + Ee N ω j) ω)) N
      ≤ ∫ ω, 2 * (c1 * Ops.meanSquare (nn N) (fun j => (E N).indicator (fun ω => B N ω j) ω)
          + Ops.meanSquare (m N) (Ops.linear (kf N) (fun i j => W N i j ω) (Ee N ω))) :=
    E_le (fun _ => Ops.meanSquare_nonneg _ _) hint hpt
  refine h1.trans (le_of_eq ?_)
  rw [integral_const_mul, integral_add (iB1.const_mul c1) iLe, integral_const_mul]
  have hL := EQ_linear_init m nn kf sd W Ee N (by exact_mod_cast hm) (by exact_mod_cast hnn) hW2 hE2 horth hsd hind
  have e1 : ∫ ω, Ops.meanSquare (nn N) (fun j => (E N).indicator (fun ω => B N ω j) ω)
      = EQ Ω nn (fun N ω j => (E N).indicator (fun ω => B N ω j) ω) N := rfl
  have e2 : ∫ ω, Ops.meanSquare (m N) (Ops.linear (kf N) (fun i j => W N i j ω) (Ee N ω))
      = kf N ^ 2 * sd N ^ 2 * ((nn N : ℝ) * EQ Ω nn Ee N) := hL
  rw [e1, e2, hc1]
  ring

/-! ### The finite-width identity of claims.PROPAGATION_SPLIT (one Gaussian matrix) -/

/-- **claims.PROPAGATION_SPLIT, finite width**: for a p x m matrix Z of independent N(0, 1) entries, a change b + e of
    its input with b ANY random vector in L^2 (any dependence on Z) and e in L^2 independent of Z, on the operator-norm
    event, E[1_E ms(k Z (b + e))] <= 128 k^2 (m + m^2/p) E ms(b) + 2 k^2 m E ms(e); the event has probability at least
    1 - (9 e^-8)^(m+p). -/
theorem propagation_split_bound {Ω : Type} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)] {m p : ℕ}
    (hm : 0 < m) (hp : 0 < p) (k : ℝ) (Z : Fin p → Fin m → Ω → ℝ) (b e : Fin m → Ω → ℝ)
    (hZm : ∀ i j, Measurable (Z i j)) (hZind : iIndepFun (fun q : Fin p × Fin m => Z q.1 q.2))
    (hZlaw : ∀ i j, HasLaw (Z i j) (gaussianReal 0 1)) (hb : ∀ j, MemLp (b j) 2) (he : ∀ j, MemLp (e j) 2)
    (hind : IndepFun (fun ω (q : Fin p × Fin m) => Z q.1 q.2 ω) (fun ω j => e j ω)) :
    (∫ ω in OpEv Z, Ops.meanSquare p (Ops.linear k (fun i' j => Z i' j ω) (fun j => b j ω + e j ω))
        ≤ 128 * k ^ 2 * (((m : ℝ) + (m : ℝ) ^ 2 / p) * ((∑ j, ∫ ω, (b j ω) ^ 2) / m))
          + 2 * (k ^ 2 * ((m : ℝ) * ((∑ j, ∫ ω, (e j ω) ^ 2) / m)))) ∧
      volume (OpEv Z)ᶜ ≤ ENNReal.ofReal ((9 * Real.exp (-8)) ^ (m + p)) := by
  refine ⟨?_, Comp3.gaussian_rect_opNorm Z hZind hZlaw⟩
  have hEm := measurableSet_opEv Z hZm
  have hW2 : ∀ i j, MemLp (Z i j) 2 := fun i j => memLp_of_stdGauss (hZlaw i j)
  have hrowind : ∀ i j j', j ≠ j' → IndepFun (Z i j) (Z i j') := fun i j j' hne =>
    hZind.indepFun (show ((i, j) : Fin p × Fin m) ≠ (i, j') by simpa using hne)
  have horth : ∀ i j j', j ≠ j' → ∫ ω, Z i j ω * Z i j' ω = 0 := fun i j j' hne =>
    integral_mul_of_stdGauss (hZlaw i j) (hZlaw i j') (hrowind i j j' hne)
  have hsd : ∀ i j, ∫ ω, (Z i j ω) ^ 2 = (1 : ℝ) ^ 2 := fun i j => by
    rw [integral_sq_of_stdGauss (hZlaw i j)]; norm_num
  have hrow : ∀ i, IndepFun (fun ω j => Z i j ω) (fun ω j => e j ω) := fun i =>
    hind.comp (φ := fun y : Fin p × Fin m → ℝ => fun j => y (i, j)) (ψ := id) (by fun_prop) measurable_id
  have hop : ∀ ω ∈ OpEv Z, OpBound p m (64 * (1 : ℝ) ^ 2) (fun i j => Z i j ω) := by
    intro ω hω v
    have := hω v
    simpa [add_comm] using this
  have key := EQ_linRV_split_le (Ω := fun _ : ℝ => Ω) (m := fun _ => p) (nn := fun _ => m) (fun _ => k)
    (fun _ => (1 : ℝ)) (fun _ i j ω => Z i j ω) (fun _ ω j => b j ω) (fun _ ω j => e j ω) (fun _ => OpEv Z) (1 : ℝ)
    hp hm hEm hop hW2 hb he horth hsd hrow
  -- read the expectations of mean squares as sums of second moments
  have eB : ∫ ω, Ops.meanSquare m (fun j => b j ω) = (∑ j, ∫ ω, (b j ω) ^ 2) / m := by
    simp only [Ops.meanSquare_eq]
    rw [integral_div, integral_finset_sum _ fun j _ => (hb j).integrable_sq]
  have eE : ∫ ω, Ops.meanSquare m (fun j => e j ω) = (∑ j, ∫ ω, (e j ω) ^ 2) / m := by
    simp only [Ops.meanSquare_eq]
    rw [integral_div, integral_finset_sum _ fun j _ => (he j).integrable_sq]
  have hB1 : EQ (fun _ : ℝ => Ω) (fun _ => m) (fun _ ω j => (OpEv Z).indicator (fun ω => b j ω) ω) 1
      ≤ ∫ ω, Ops.meanSquare m (fun j => b j ω) := by
    have iB : Integrable (fun ω => Ops.meanSquare m (fun j => b j ω)) := by
      simp only [Ops.meanSquare_eq]
      exact (integrable_finset_sum _ fun j _ => (hb j).integrable_sq).div_const _
    refine integral_mono_of_nonneg (ae_of_all _ fun ω => Ops.meanSquare_nonneg _ _) iB (ae_of_all _ fun ω => ?_)
    by_cases hω : ω ∈ OpEv Z
    · simp [Set.indicator_of_mem hω]
    · simp only [Set.indicator_of_notMem hω]
      rw [show (fun _ : Fin m => (0 : ℝ)) = fun _ => 0 from rfl, ms_zero]
      exact Ops.meanSquare_nonneg _ _
  have eL : EQ (fun _ : ℝ => Ω) (fun _ => p) (linRV (fun _ => p) (fun _ => m) (fun _ => k) (fun _ ω i j => Z i j ω)
        (fun _ ω j => (OpEv Z).indicator (fun ω => b j ω + e j ω) ω)) 1
      = ∫ ω in OpEv Z, Ops.meanSquare p (Ops.linear k (fun i' j => Z i' j ω) (fun j => b j ω + e j ω)) := by
    rw [← integral_indicator hEm]
    unfold EQ linRV
    refine integral_congr_ae (ae_of_all _ fun ω => ?_)
    by_cases hω : ω ∈ OpEv Z
    · simp [Set.indicator_of_mem hω]
    · simp only [Set.indicator_of_notMem hω]
      have h0 : Ops.linear k (fun i j => Z i j ω) (fun _ : Fin m => (0 : ℝ)) = fun _ => 0 := by
        funext i; simp [Ops.linear_apply]
      simp [h0, ms_zero]
  have eEE : EQ (fun _ : ℝ => Ω) (fun _ => m) (fun _ ω j => e j ω) 1 = (∑ j, ∫ ω, (e j ω) ^ 2) / m := by
    rw [← eE]; rfl
  rw [eL, eEE] at key
  have hc : 0 ≤ k ^ 2 * (1 : ℝ) ^ 2 * (64 * ((m : ℝ) + (m : ℝ) ^ 2 / p)) := by positivity
  have h1 := mul_le_mul_of_nonneg_left (hB1.trans_eq eB) hc
  have h2 : (∑ j, ∫ ω, (b j ω) ^ 2) / m = (∑ j, ∫ ω, (b j ω) ^ 2) / m := rfl
  simp only [one_pow, mul_one] at key h1
  nlinarith [key, h1]

end TensorEngine.Rules.Trained
