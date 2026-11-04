/- Variable-dimension master theorem on a fixed commensurate dimension ray.

   Every class c has dimension m * size(c), with positive fixed natural sizes. The actual dense
   program converges to the identified scalar Gaussian-plus-regression row. The Gaussian kernel
   is CDCRecursionCov.blockHat_kernel; the correction is the singular-safe canonicalDot of
   CDCScalarRegression, identified with the executed program in CDCZdotIdentify. This module
   assumes moment-free scalar inputs. It makes no assertion for arbitrary asymptotic dimension
   sequences, and no rank-stable NETSOR+ identification beyond that baseline.
-/
import TensorEngine.Proofs.Blocks.CDCZdotIdentify
import TensorEngine.Proofs.Blocks.CDCUniversal

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Blocks.CDC

open Programs Programs.GenX Programs.Univ

variable {C : Type} [DecidableEq C] {D : ℕ} (S : Spec C D)

/-- The actual class marginal is the identified scalar Gaussian-plus-regression law. -/
theorem classLimit_eq_canonical (hPL : BlockPL S.blocks) (hMF : BlockMomentFree S.blocks)
    (K : ℕ) (c : C) (f : (Fin K → ℝ) → ℝ) (hf : PLx f) :
    classLimit S K c f =
      ∫ ξ, f (canonicalClassRow S hPL K c ξ) ∂stdPi (K * (D * D)) := by
  rw [classLimit_of_channel hPL hMF K c ⟨0, S.size_pos c⟩ f hf]
  have hzero : Fin.castLE (S.size_le c) (⟨0, S.size_pos c⟩ : Fin (S.size c)) =
      (⟨0, S.hD⟩ : Fin D) := Fin.ext rfl
  simp only [blockLimit, channelTest, hzero]
  apply integral_congr_ae
  filter_upwards [] with ξ
  rw [history_eq_canonicalClassRow S hPL hMF K c ξ]

/-- **Commensurate variable-dimension master theorem.** Scalar pseudo-Lipschitz, moment-free
    CDC programs of dimensions m * size(c) converge for every pseudo-Lipschitz test to the
    identified Gaussian-plus-adjoint-regression law. Zero pivots are allowed. -/
theorem netsor_master_vardim_commensurate
    (hφ : JointPL S.φ) (hψ : JointPL S.ψ) (hMF : MomentFree S.φ)
    (K : ℕ) (c : C) (f : (Fin K → ℝ) → ℝ) (hf : PLx f) :
    CvP (fun m => (denseLaw S.blocks m).map (classRows S m K c))
      (fun m x => (∑ q : Fin (m * S.size c), f (x q)) / (m * S.size c : ℕ))
      (∫ ξ, f (canonicalClassRow S (blockPL_of_jointPL hφ hψ) K c ξ)
        ∂stdPi (K * (D * D))) := by
  rw [← classLimit_eq_canonical S (blockPL_of_jointPL hφ hψ) (momentFree_blocks hMF) K c f hf]
  exact classRows_master (blockPL_of_jointPL hφ hψ) (momentFree_blocks hMF) K c f hf

/-- Literal iid class-(a) universality for the same identified commensurate recursion.
    Arbitrary pseudo-Lipschitz test degree is covered by the stated all-moments hypothesis. -/
theorem netsor_master_vardim_commensurate_univ {μ : Measure ℝ} (hμ : Std μ)
    (hmom : ∀ q : ℕ, Integrable (fun x => |x| ^ q) μ)
    (hφ : JointPL S.φ) (hψ : JointPL S.ψ) (hMF : MomentFree S.φ)
    (hPS : ∀ k, PolySmooth (fun u => S.φ k 0 u))
    (K : ℕ) (c : C) (f : (Fin K → ℝ) → ℝ) (hf : PLx f) :
    CvP (fun m => (denseIidLaw S.blocks μ m).map (classRows S m K c))
      (fun m x => (∑ q : Fin (m * S.size c), f (x q)) / (m * S.size c : ℕ))
      (∫ ξ, f (canonicalClassRow S (blockPL_of_jointPL hφ hψ) K c ξ)
        ∂stdPi (K * (D * D))) := by
  rw [← classLimit_eq_canonical S (blockPL_of_jointPL hφ hψ) (momentFree_blocks hMF) K c f hf]
  exact classRows_master_univ hμ hmom hφ hψ hMF hPS K c f hf

#print axioms classLimit_eq_canonical
#print axioms netsor_master_vardim_commensurate
#print axioms netsor_master_vardim_commensurate_univ

end TensorEngine.Blocks.CDC
