import TensorEngine.Proofs.DyckRegion.PathSum

open Finset
open scoped Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs VardimReal VardimReal.Forward

variable {C : Type} {M : ℕ}

/-- Replace coordinate `u` of a row by the combination `Σ_{a ∈ B} c a · row a`. -/
def Row.substitute {k : ℕ} (u : ℕ) (B : Finset ℕ) (c : ℕ → ℝ) (r : Row k) : Row k :=
  fun j => if j.val = u then ∑ a ∈ B, c a * eg r a else r j

/-- The program with the pivot `u` deleted (its gate zero) and every read of `u` replaced by the
combination of the block-mates `B`. -/
def Program.eliminate (P : Program C M 0) (u : ℕ) (B : Finset ℕ) (c : ℕ → ℝ) : Program C M 0 :=
  { P with φ := fun k x => if k = u then 0 else P.φ k (Row.substitute u B c x.1, x.2) }

/-- `u` is a structural pivot over `B`: earlier uses of its matrix in its orientation whose reads
`u` contains. -/
structure Usage.Pivot (U : Usage C M) (u : ℕ) (B : Finset ℕ) : Prop where
  earlier : ∀ a ∈ B, a < u
  mat_eq : ∀ a ∈ B, U.skeleton.mat a = U.skeleton.mat u
  tr_eq : ∀ a ∈ B, U.skeleton.tr a = U.skeleton.tr u
  reads_le : ∀ a ∈ B, U.reads a ⊆ U.reads u

/-- The usage after eliminating the pivot: no instruction reads `u`, and its readers read `B`. -/
def Usage.eliminate (U : Usage C M) (u : ℕ) (B : Finset ℕ) (c : ℕ → ℝ) (h : U.Pivot u B) :
    Usage C M where
  skeleton := U.skeleton.eliminate u B c
  reads k := if k = u then ∅ else (U.reads k).erase u ∪ if u ∈ U.reads k then B else ∅
  causal k j hj := by
    by_cases hk : k = u
    · simp [hk] at hj
    simp only [hk, if_false, mem_union, mem_erase] at hj
    rcases hj with ⟨_, hj⟩ | hj
    · exact U.causal k j hj
    · split_ifs at hj with hu
      · have hc := U.causal k u hu
        refine ⟨(h.earlier j hj).trans hc.1, ?_⟩
        change U.skeleton.outputClass j = U.skeleton.inputClass k
        rw [← hc.2, outputClass_eq, outputClass_eq, h.mat_eq j hj, h.tr_eq j hj]
      · simp at hj

variable {U : Usage C M} {u : ℕ} {B : Finset ℕ}

/-- An instruction and the pivot standing in for a block-mate of it. -/
def Usage.Pivot.Sim (_ : U.Pivot u B) (a b : ℕ) : Prop := a = b ∨ (a ∈ B ∧ b = u)

lemma Usage.Pivot.Sim.refl (h : U.Pivot u B) (a : ℕ) : h.Sim a a := Or.inl rfl

lemma Usage.Pivot.Sim.matTr {h : U.Pivot u B} {a b : ℕ} (hs : h.Sim a b) :
    U.skeleton.mat a = U.skeleton.mat b ∧ U.skeleton.tr a = U.skeleton.tr b := by
  rcases hs with rfl | ⟨ha, rfl⟩
  · exact ⟨rfl, rfl⟩
  · exact ⟨h.mat_eq a ha, h.tr_eq a ha⟩

lemma Usage.Pivot.Sim.edgeRatio {h : U.Pivot u B} {a b : ℕ} (hs : h.Sim a b) (n : PosProfile C) :
    U.edgeRatio b n = U.edgeRatio a n := by
  obtain ⟨hm, ht⟩ := hs.matTr
  simp only [Usage.edgeRatio, inputClass_eq, outputClass_eq, hm, ht]

lemma Usage.Pivot.Sim.opp {h : U.Pivot u B} {t s t₁ s₀ : ℕ} (ho : U.Opp t s) (ht : h.Sim t t₁)
    (hs : h.Sim s s₀) (hlt : t₁ < s₀) : U.Opp t₁ s₀ := by
  refine ⟨hlt, ?_⟩
  have hc : cls U.skeleton.mat U.skeleton.tr t₁ = cls U.skeleton.mat U.skeleton.tr t :=
    (cls_eq_iff U.skeleton.mat U.skeleton.tr).2 ⟨ht.matTr.1.symm, ht.matTr.2.symm⟩
  rw [hc, ho.2]
  simp only [oppClass, hs.matTr.1, hs.matTr.2]

lemma Usage.Pivot.reads_sim (h : U.Pivot u B) (c : ℕ → ℕ → ℝ) {k k₀ s : ℕ}
    (hs : s ∈ (U.eliminate u B (c 0) h).reads k) (hk : h.Sim k k₀) :
    ∃ s₀, h.Sim s s₀ ∧ s₀ ∈ U.reads k₀ := by
  sorry

end TensorEngine.BorelFeedback.VarDim
