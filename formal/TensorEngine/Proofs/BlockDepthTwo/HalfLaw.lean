/- Even and odd Gaussian matrices as two independent matrix families. -/
import TensorEngine.Proofs.BlockDepthTwo.Causal

open MeasureTheory ProbabilityTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.BlockDepthTwo

open Programs
open DepthRay (wOf)

variable {L n : ℕ}

private def halfIndex (p : Idx L n ⊕ Idx L n) : Idx (2 * L) n :=
  p.elim (fun q => (⟨2 * q.1.val, by omega⟩, q.2))
    (fun q => (⟨2 * q.1.val + 1, by omega⟩, q.2))

private lemma halfIndex_bijective : Function.Bijective (halfIndex (L := L) (n := n)) := by
  constructor
  · intro a b h
    rcases a with a | a <;> rcases b with b | b <;>
      simp only [halfIndex, Sum.elim_inl, Sum.elim_inr, Prod.mk.injEq, Fin.mk.injEq] at h
    · congr 1
      exact Prod.ext (Fin.ext (by omega)) h.2
    · omega
    · omega
    · congr 1
      exact Prod.ext (Fin.ext (by omega)) h.2
  · intro p
    let q : Idx L n := (⟨p.1.val / 2, by have := p.1.isLt; omega⟩, p.2)
    by_cases h : p.1.val % 2 = 0
    · refine ⟨Sum.inl q, ?_⟩
      apply Prod.ext
      · apply Fin.ext
        change 2 * (p.1.val / 2) = p.1.val
        omega
      · rfl
    · refine ⟨Sum.inr q, ?_⟩
      apply Prod.ext
      · apply Fin.ext
        change 2 * (p.1.val / 2) + 1 = p.1.val
        omega
      · rfl

private def halfIndexEquiv : (Idx L n ⊕ Idx L n) ≃ Idx (2 * L) n :=
  Equiv.ofBijective halfIndex halfIndex_bijective

/-- Split the even (A) and odd (B) matrix entries. -/
def halfSplitEquiv : (Idx (2 * L) n → ℝ) ≃ᵐ (Idx L n → ℝ) × (Idx L n → ℝ) :=
  (MeasurableEquiv.piCongrLeft (fun _ : Idx (2 * L) n => ℝ) halfIndexEquiv).symm.trans
    (MeasurableEquiv.sumPiEquivProdPi (fun _ : Idx L n ⊕ Idx L n => ℝ))

def halfSplit (W : Idx (2 * L) n → ℝ) : (Idx L n → ℝ) × (Idx L n → ℝ) :=
  halfSplitEquiv W

def halfA (W : Idx (2 * L) n → ℝ) : Idx L n → ℝ := (halfSplit W).1

def halfB (W : Idx (2 * L) n → ℝ) : Idx L n → ℝ := (halfSplit W).2

def halfJoin (AB : (Idx L n → ℝ) × (Idx L n → ℝ)) : Idx (2 * L) n → ℝ :=
  halfSplitEquiv.symm AB

@[simp] lemma halfA_apply (W : Idx (2 * L) n → ℝ) (p : Idx L n) :
    halfA W p = W (⟨2 * p.1.val, by omega⟩, p.2) := rfl

@[simp] lemma halfB_apply (W : Idx (2 * L) n → ℝ) (p : Idx L n) :
    halfB W p = W (⟨2 * p.1.val + 1, by omega⟩, p.2) := rfl

@[simp] lemma halfSplit_halfJoin (AB : (Idx L n → ℝ) × (Idx L n → ℝ)) :
    halfSplit (halfJoin AB) = AB := halfSplitEquiv.apply_symm_apply AB

@[simp] lemma halfJoin_halfSplit (W : Idx (2 * L) n → ℝ) :
    halfJoin (halfSplit W) = W := halfSplitEquiv.symm_apply_apply W

@[simp] lemma halfA_halfJoin (AB : (Idx L n → ℝ) × (Idx L n → ℝ)) :
    halfA (halfJoin AB) = AB.1 := congrArg Prod.fst (halfSplit_halfJoin AB)

@[simp] lemma halfB_halfJoin (AB : (Idx L n → ℝ) × (Idx L n → ℝ)) :
    halfB (halfJoin AB) = AB.2 := congrArg Prod.snd (halfSplit_halfJoin AB)

/-- The two raw matrix families have the product Gaussian law. -/
theorem halfSplit_measurePreserving : MeasurePreserving (halfSplit (L := L) (n := n))
    (matsLaw (2 * L) n) ((matsLaw L n).prod (matsLaw L n)) := by
  have hi := measurePreserving_piCongrLeft
    (fun _ : Idx (2 * L) n => gaussianReal 0 1) (halfIndexEquiv (L := L) (n := n))
  have hs := measurePreserving_sumPiEquivProdPi
    (fun _ : Idx L n ⊕ Idx L n => gaussianReal 0 1)
  exact hs.comp hi.symm

theorem halfJoin_measurePreserving : MeasurePreserving (halfJoin (L := L) (n := n))
    ((matsLaw L n).prod (matsLaw L n)) (matsLaw (2 * L) n) :=
  MeasurePreserving.symm halfSplitEquiv halfSplit_measurePreserving

lemma gaussA_halfJoin (AB : (Idx L n → ℝ) × (Idx L n → ℝ)) (l : ℕ) :
    gaussA (halfJoin AB) l = fun i j => wOf AB.1 l i j / Real.sqrt n := by
  by_cases hl : l < L
  · funext i j
    have he := congrFun (halfA_halfJoin AB) (⟨l, hl⟩, i, j)
    simp only [halfA_apply] at he
    simpa [gaussA, wOf, hl, show 2 * l < 2 * L by omega, blk] using congrArg (· / Real.sqrt n) he
  · funext i j
    simp [gaussA, wOf, hl, show ¬2 * l < 2 * L by omega]

lemma gaussB_halfJoin (AB : (Idx L n → ℝ) × (Idx L n → ℝ)) (l : ℕ) :
    gaussB (halfJoin AB) l = fun i j => wOf AB.2 l i j / Real.sqrt n := by
  by_cases hl : l < L
  · funext i j
    have he := congrFun (halfB_halfJoin AB) (⟨l, hl⟩, i, j)
    simp only [halfB_apply] at he
    simpa [gaussB, wOf, hl, show 2 * l + 1 < 2 * L by omega, blk] using congrArg (· / Real.sqrt n) he
  · funext i j
    simp [gaussB, wOf, hl, show ¬2 * l + 1 < 2 * L by omega]

/-- Reexpress any event on the original initialization as an event on the independent families. -/
lemma halfJoin_event (s : Set (Idx (2 * L) n → ℝ)) :
    ((matsLaw L n).prod (matsLaw L n)) {AB | halfJoin AB ∈ s} = matsLaw (2 * L) n s :=
  halfJoin_measurePreserving.measure_preimage_equiv s

lemma halfJoin_lintegral (f : (Idx (2 * L) n → ℝ) → ℝ≥0∞) :
    ∫⁻ AB, f (halfJoin AB) ∂((matsLaw L n).prod (matsLaw L n))
      = ∫⁻ W, f W ∂matsLaw (2 * L) n :=
  halfJoin_measurePreserving.lintegral_comp_emb halfSplitEquiv.symm.measurableEmbedding f

/-- First fix the A matrices, then integrate the independent B matrices. -/
lemma halfJoin_event_fubini {s : Set (Idx (2 * L) n → ℝ)} (hs : MeasurableSet s) :
    matsLaw (2 * L) n s =
      ∫⁻ A, matsLaw L n {B | halfJoin (A, B) ∈ s} ∂matsLaw L n := by
  rw [← halfJoin_event s]
  exact Measure.prod_apply (hs.preimage halfJoin_measurePreserving.measurable)

end TensorEngine.BlockDepthTwo

#print axioms TensorEngine.BlockDepthTwo.halfSplit_measurePreserving
