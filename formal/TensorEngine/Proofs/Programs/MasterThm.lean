/- The master theorem for NETSOR programs with matrix reuse (no transposes), in probability:
   * `Lmat_cvp`: the coefficient matrix of the resampled program converges in probability to the limit
     coefficient matrix `limStage` (induction over instructions; uses `NonDegenerate`);
   * `netsor_master_reuse`: (1/n) Σ_i ψ(g^0_i, ..., g^(k-1)_i) → E ψ(limStage k ξ), ξ ~ N(0, I_k), for the
     executed program (transfer through the exact resampling law of part I);
   * `nonDegenerate_of_used_once`: the hypothesis is vacuous when no matrix is used twice. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.Master
import TensorEngine.Proofs.Programs.ResampleLaw

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs

open Limits (PseudoLipschitz)

variable {M : ℕ} (mat : ℕ → Fin M) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ)

lemma pseudoLipschitz_gram (hφ : ∀ m, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (φ m) L p) (k a b : ℕ) :
    ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (fun u => inp σ φ k a u * inp σ φ k b u) L p := by
  obtain ⟨La, pa, ha⟩ := pseudoLipschitz_inp (σ := σ) hφ k a
  obtain ⟨Lb, pb, hb⟩ := pseudoLipschitz_inp (σ := σ) hφ k b
  exact ⟨_, _, PseudoLipschitz.mul' ha hb⟩

/-- The empirical Gram matrix of the resampled inputs converges to the limit Gram matrix, entrywise in
    probability, once the coefficient matrix does. -/
theorem gram_cvp (hφ : ∀ m, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (φ m) L p) (k : ℕ)
    (hL : ∀ a b : Fin k, CvP (fun n => Limits.weightLaw n k) (fun n E => Lmat mat σ φ n k E a b)
      (limStage mat σ φ k a b)) (a b : ℕ) :
    CvP (fun n => Limits.weightLaw n k) (fun n E => empGram σ φ (resG mat σ φ n k E) a b)
      (limGram σ φ (limStage mat σ φ k) a b) := by
  obtain ⟨L, p, h⟩ := pseudoLipschitz_gram σ φ hφ k a b
  have := lln_mv h (fun n E => Lmat mat σ φ n k E) (limStage mat σ φ k) hL
  refine CvP.congr (fun n E => ?_) this
  simp only [empGram, resG_eq_mv]

/-- **Convergence of the coefficients.** Under `NonDegenerate`, every entry of the resampled program's
    coefficient matrix converges in probability to the corresponding entry of `limStage`. -/
theorem Lmat_cvp (hφ : ∀ m, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (φ m) L p) {K : ℕ}
    (hND : NonDegenerate mat σ φ K) :
    ∀ (k : ℕ), k ≤ K → ∀ (a b : Fin k), CvP (fun n => Limits.weightLaw n k) (fun n E => Lmat mat σ φ n k E a b)
      (limStage mat σ φ k a b)
  | 0, _, a, _ => a.elim0
  | k + 1, hk, a, t => by
      have ih := Lmat_cvp hφ hND k (Nat.le_of_succ_le hk)
      have hgram := gram_cvp mat σ φ hφ k ih
      have hrow := cholRec_cvp mat (μ := fun n => Limits.weightLaw n k)
        (fun n E => empGram σ φ (resG mat σ φ n k E)) (limGram σ φ (limStage mat σ φ k)) hgram k
        (fun u hu hm => hND k u hu (Nat.lt_of_succ_le hk) hm)
      refine Fin.lastCases ?_ (fun a' => ?_) a
      · have h := CvP.transport (μ' := fun n => Limits.weightLaw n (k + 1)) (f := fun n => initCol)
          (fun n => measurable_initCol n k) (fun n => weightLaw_map_initCol n k) (hrow t)
        refine CvP.congr (fun n E => ?_) (h.congr_lim ?_)
        · simp only [Lmat, Fin.lastCases_last]
        · simp only [limStage, Fin.lastCases_last]
      · by_cases ht : (t : ℕ) < k
        · have h := CvP.transport (μ' := fun n => Limits.weightLaw n (k + 1)) (f := fun n => initCol)
            (fun n => measurable_initCol n k) (fun n => weightLaw_map_initCol n k) (ih a' ⟨t, ht⟩)
          refine CvP.congr (fun n E => ?_) (h.congr_lim ?_)
          · simp only [Lmat, Fin.lastCases_castSucc, dif_pos ht]
          · simp only [limStage, Fin.lastCases_castSucc, dif_pos ht]
        · refine CvP.congr (fun n E => ?_) ((CvP.const 0).congr_lim ?_)
          · simp only [Lmat, Fin.lastCases_castSucc, dif_neg ht]
          · simp only [limStage, Fin.lastCases_castSucc, dif_neg ht]

/-- **Master theorem for NETSOR programs with matrix reuse** (no transposes; Tensor Programs I). M square
    n × n matrices with iid N(0, 1) entries; instruction k computes g^k = `Ops.linear (σ k / √n) W_(mat k) x^k`
    with x^k_j = φ k (g^0_j, ..., g^(k-1)_j), the same matrix possibly used by several instructions (also on
    inputs that depend on its own earlier outputs). Every φ k pseudo-Lipschitz; `NonDegenerate` (the limit
    pivots that later uses of a matrix divide by are nonzero). Then for every k and pseudo-Lipschitz ψ,
    (1/n) Σ_i ψ(g^0_i, ..., g^(k-1)_i) → E ψ(limStage k ξ), ξ ~ N(0, I_k), in probability as n → ∞. -/
theorem netsor_master_reuse (hφ : ∀ m, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (φ m) L p)
    (k : ℕ) (hND : NonDegenerate mat σ φ k) :
    ∀ (ψ : (Fin k → ℝ) → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz ψ L p → ∀ ε > 0,
      Tendsto (fun n => matsLaw M n {Ws | ε ≤ |(∑ i, ψ (gvarsR mat σ φ n k Ws i)) / n
          - ∫ ξ, ψ (mv (limStage mat σ φ k) ξ) ∂(stdPi k)|}) atTop (𝓝 0) := by
  intro ψ L p hψ ε hε
  have hmeas : ∀ m, Measurable (φ m) := fun m => by
    obtain ⟨L', p', h'⟩ := hφ m
    exact h'.continuous.measurable
  have hlln := lln_mv hψ (fun n E => Lmat mat σ φ n k E) (limStage mat σ φ k) (Lmat_cvp mat σ φ hφ hND k le_rfl) ε hε
  refine hlln.congr' (Eventually.of_forall fun n => ?_)
  set c := ∫ ξ, ψ (mv (limStage mat σ φ k) ξ) ∂(stdPi k)
  have hS : MeasurableSet {G : Fin n → Fin k → ℝ | ε ≤ |(∑ i, ψ (G i)) / n - c|} :=
    measurableSet_le measurable_const ((((Finset.measurable_sum (f := fun i (G : Fin n → Fin k → ℝ) => ψ (G i))
      _ fun i _ => hψ.continuous.measurable.comp (measurable_pi_apply i))).div_const _).sub_const _).abs
  have h1 : matsLaw M n {Ws | ε ≤ |(∑ i, ψ (gvarsR mat σ φ n k Ws i)) / n - c|}
      = (matsLaw M n).map (gvarsR mat σ φ n k) {G | ε ≤ |(∑ i, ψ (G i)) / n - c|} :=
    (Measure.map_apply (measurable_gvarsR mat σ hmeas k) hS).symm
  beta_reduce
  rw [h1, resample_law mat σ hmeas k, Measure.map_apply (measurable_resG mat σ hmeas k) hS]
  simp only [Set.preimage_setOf_eq, resG_eq_mv]

/-- `NonDegenerate … K` holds vacuously when the first K instructions use distinct matrices (the setting of
    `Limits.netsor_master`). -/
theorem nonDegenerate_of_used_once {K : ℕ} (h : ∀ s j, s < j → j < K → mat s ≠ mat j) :
    NonDegenerate mat σ φ K :=
  fun j s hs hj hm => absurd hm (h s j hs hj)

end TensorEngine.Programs
