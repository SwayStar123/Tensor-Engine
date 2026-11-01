/- The CDC model at one unit-size class executes square networks, with unit covariance
   and adjoint dimension factors. -/
import TensorEngine.Proofs.Blocks.CDCRegularity
import TensorEngine.Proofs.Blocks.CDCRecursionLaw
import TensorEngine.Proofs.Blocks.CDCScalarDirection
import TensorEngine.Proofs.Blocks.CDCScalarRegression
import TensorEngine.Proofs.Blocks.CDCMaster
import TensorEngine.Proofs.Blocks.CDCMasterFrozen

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Blocks.CDC

open Programs Programs.GenX

variable (S : Spec Unit 1)

lemma square_size (c : Unit) : S.size c = 1 := by
  have hp := S.size_pos c
  have hl := S.size_le c
  omega

lemma square_inD (k : ℕ) : S.blocks.inD k = 1 := by
  simp only [Blocks.Spec.inD, square_size, ite_self]

lemma square_outD (k : ℕ) : S.blocks.outD k = 1 := by
  simp only [Blocks.Spec.outD, square_size, ite_self]

/-- A sole dimension class exposes the complete earlier scalar history. -/
lemma square_history {K : ℕ} (u : Fin K → Fin 1 → ℝ) :
    S.history () u 0 = fun t => u t 0 := by
  funext t
  simp only [Spec.history, Subsingleton.elim (S.outputClass t) (), ite_true]

/-- The same stored matrix is normalized by the square width in both orientations. -/
lemma square_weight_scale (m k : ℕ) :
    (1 / Real.sqrt (m * S.blocks.dI (S.mat k) : ℕ)) = 1 / Real.sqrt m := by
  change (1 / Real.sqrt (m * S.size (S.source (S.mat k)) : ℕ)) = _
  rw [square_size, Nat.mul_one]

lemma square_scalarInput {K k : ℕ} (hk : k < K) :
    scalarInput S K k = inputTest S k hk.le := by
  funext r
  simp only [scalarInput, dite_eq_left hk, square_size, Nat.cast_one, Real.sqrt_one,
    div_one, one_mul]

/-- The Gaussian covariance in the variable-dimension recursion specializes to the square
    Gram, including transpose uses and singular input Grams. -/
theorem square_hat_covariance (hφ : JointPL S.φ) (hψ : JointPL S.ψ) (hMF : MomentFree S.φ)
    {K : ℕ} (k l : Fin K) :
    cov[blockHat S k 0, blockHat S l 0; stdPi (K * (1 * 1))] =
      if cls S.mat S.tr k = cls S.mat S.tr l then
        inputCov S k l k.isLt.le l.isLt.le else 0 := by
  have hk : (0 : ℕ) < S.blocks.outD k := by rw [square_outD]; omega
  have hl : (0 : ℕ) < S.blocks.outD l := by rw [square_outD]; omega
  rw [covariance_blockHat S (blockPL_of_jointPL hφ hψ) (momentFree_blocks hMF) k l 0 0 hk hl]
  simp only [and_true, square_size, Nat.cast_one, div_one, one_mul]

/-- The canonical square correction is the unscaled adjoint regression. -/
theorem square_canonicalDot (hPL : BlockPL S.blocks) {K : ℕ} (k : Fin K) :
    canonicalDot S hPL k =
      adjointRegressionAt (l2Form (K * (1 * 1))) (l2Form (K * (1 * 1))) (cls S.mat S.tr)
        (regressionInput S hPL K) (regressionHat S K) k (oppClass S.mat S.tr k)
        (regressionInput S hPL K k) := by
  rw [canonicalDot_eq_regressionAt, square_inD, square_outD]
  simp only [Nat.cast_one, div_one, one_smul]

/-- The square normal equations have dimension factor one, even at zero pivots. -/
theorem square_canonicalDot_normal (hφ : JointPL S.φ) (hψ : JointPL S.ψ)
    (hMF : MomentFree S.φ) {K : ℕ} (k : Fin K) {i : ℕ} (hi : i < k)
    (hic : cls S.mat S.tr i = oppClass S.mat S.tr k) :
    l2Form (K * (1 * 1)) (regressionInput S (blockPL_of_jointPL hφ hψ) K i)
        (canonicalDot S (blockPL_of_jointPL hφ hψ) k) =
      l2Form (K * (1 * 1)) (regressionHat S K i)
        (regressionInput S (blockPL_of_jointPL hφ hψ) K k) := by
  rw [canonicalDot_normal S (blockPL_of_jointPL hφ hψ) (momentFree_blocks hMF) k hi hic,
    square_inD, square_outD]
  simp only [Nat.cast_one, div_one, one_mul]

lemma square_canonicalClassRow (hPL : BlockPL S.blocks) (K : ℕ) :
    canonicalClassRow S hPL K () = canonicalRow S hPL K := by
  funext ξ k
  simp only [canonicalClassRow, Subsingleton.elim (S.outputClass k) (), ite_true]

private lemma square_average_width (K : ℕ) (f : (Fin K → ℝ) → ℝ) :
    (fun (m : ℕ) (x : Fin (m * S.size ()) → (Fin K → ℝ)) =>
      (∑ q, f (x q)) / (m * S.size () : ℕ)) =
      fun (m : ℕ) (x : Fin (m * S.size ()) → (Fin K → ℝ)) =>
        (∑ q, f (x q)) / (m : ℝ) := by
  funext m x
  exact congrArg (fun n : ℕ => (∑ q, f (x q)) / (n : ℝ))
    (show m * S.size () = m by rw [square_size, Nat.mul_one])

/-- The variable-dimension master specializes to actual square networks, with their full
    scalar history, normalization by width, and the unit-ratio Gaussian/regression row. -/
theorem netsor_master_square_of_vardim
    (hφ : JointPL S.φ) (hψ : JointPL S.ψ) (hMF : MomentFree S.φ)
    (K : ℕ) (f : (Fin K → ℝ) → ℝ) (hf : PLx f) :
    CvP (fun m => (denseLaw S.blocks m).map (classRows S m K ()))
      (fun m x => (∑ q, f (x q)) / m)
      (∫ ξ, f (canonicalRow S (blockPL_of_jointPL hφ hψ) K ξ)
        ∂stdPi (K * (1 * 1))) := by
  have h := netsor_master_vardim_commensurate S hφ hψ hMF K () f hf
  rw [square_canonicalClassRow, square_average_width] at h
  exact h

/-- The square NETSOR+ corollary allows actual moment feedback. Rank stability is assumed
    for the original program; its limit moments determine the frozen canonical row. -/
theorem netsor_plus_master_square_of_vardim
    (hφ : JointPL S.φ) (hψ : JointPL S.ψ) (K : ℕ)
    (hRS : RankStableG (eMat S.blocks) (eTr S.blocks) (eσ S.blocks) (eφ S.blocks)
      (eψ S.blocks) (K * (1 * 1)))
    (f : (Fin K → ℝ) → ℝ) (hf : PLx f) :
    CvP (fun m => (denseLaw S.blocks m).map (classRows S m K ()))
      (fun m x => (∑ q, f (x q)) / m)
      (∫ ξ, f (canonicalRow (frozen S K) (frozen_blockPL S hφ hψ K) K ξ)
        ∂stdPi (K * (1 * 1))) := by
  have h := netsor_plus_master_vardim_commensurate S hφ hψ K hRS () f hf
  rw [square_canonicalClassRow, square_average_width] at h
  exact h

#print axioms square_hat_covariance
#print axioms square_canonicalDot
#print axioms square_canonicalDot_normal
#print axioms netsor_master_square_of_vardim
#print axioms netsor_plus_master_square_of_vardim

end TensorEngine.Blocks.CDC
