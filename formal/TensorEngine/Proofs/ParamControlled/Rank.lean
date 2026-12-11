import TensorEngine.Proofs.ParamControlled.Clamp
import TensorEngine.Proofs.Programs.NonSmooth.RankPWThm
import TensorEngine.Proofs.ProgramsAS.Yang

open Filter MeasureTheory Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open Rate NonSmooth

variable {M : ℕ} (p : Spec M) {I : (ℕ → ℝ≥0∞) → Prop}

/-- Star input map viewed on the Gaussian prefix space. -/
abbrev Spec.starInput (u a : ℕ) (ξ : Fin u → ℝ) := inpM p.σ p.φ (p.star u) u a (p.row u ξ)

/-- Executed input map, including the input at stage u itself. -/
abbrev Spec.input (u a n : ℕ) (W : Idx M n → ℝ) := xin (xM p.σ p.φ p.ψ) (p.rows u n W) a

lemma pb_starInput (hA : ClassALoc p) {u a : ℕ} (hu : u ≤ p.K) (ha : a ≤ u) (haK : a < p.K) :
    PB (p.starInput u a) := by
  sorry

/-- Zero pivot gives an L² relation in the earlier same-class inputs. -/
lemma limit_span_A (hA : ClassALoc p) {u : ℕ} (hu : u < p.K) (h0 : p.pivotStar u = 0) :
    ∃ β : (t : ℕ) → ℝ, ∀ᵐ ξ ∂(stdPi u), p.starInput u u ξ =
      ∑ s ∈ ProgramsAS.earlier p.mat p.tr u, β s * p.starInput u s ξ := by
  sorry

/-- Exact empirical linear relation, with failures in the rate ideal. -/
def ExactInI (I : (ℕ → ℝ≥0∞) → Prop) (u : ℕ) (β : ℕ → ℝ) : Prop :=
  I fun n => matsLaw M n {W | ¬ ∀ i, p.input u u n W i =
    ∑ s ∈ ProgramsAS.earlier p.mat p.tr u, β s * p.input u s n W i}

lemma limit_grel_A (hI : RateIdeal I 2) (hA : p.Global) {u : ℕ} (hu : u < p.K)
    (hOK : p.pivots I (u+1)) {β : ℕ → ℝ} (hb : ExactInI p I u β) :
    ∀ᵐ ξ ∂(stdPi (u+1)), eg (p.row (u+1) ξ) u =
      ∑ s ∈ ProgramsAS.earlier p.mat p.tr u, β s * eg (p.row (u+1) ξ) s := by
  sorry

/-- The exact-relation induction uses the existing Gaussian preimage construction with rate-ideal tails. -/
lemma exactInI_A (hI : RateIdeal I 2) (hA : ClassALoc p)
    (hMF : DegMomentFree p.mat p.tr p.σ p.φ p.ψ p.K) :
    ∀ u < p.K, p.pivotStar u = 0 → ∃ β, ExactInI p I u β := by
  sorry

lemma exactInI_implies_pivot {u : ℕ} {β : ℕ → ℝ} (hI : RateIdeal I 2)
    (h : ExactInI p I u β) : I (fun n => matsLaw M n {W | p.pivot n u W ≠ 0}) := by
  sorry

/-- P447b Thm 3.1: moment-free degenerate inputs provide the inverse-square rank rate. -/
theorem rankStableI_invSq_of_degMomentFree_A (hA : ClassALoc p)
    (hMF : DegMomentFree p.mat p.tr p.σ p.φ p.ψ p.K) : p.rank InvSqRate := by
  intro u j hu hj _ hz
  obtain ⟨β, hb⟩ := exactInI_A p rateIdeal_invSqRate hA hMF u (hu.trans hj) hz
  exact exactInI_implies_pivot p rateIdeal_invSqRate hb

#print axioms rankStableI_invSq_of_degMomentFree_A

end TensorEngine.Programs.GenX.ParamControlled
