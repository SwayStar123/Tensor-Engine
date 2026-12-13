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
    simp only [hk, ↓reduceIte, mem_union, mem_erase] at hj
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

lemma Usage.Pivot.sim_refl (h : U.Pivot u B) (a : ℕ) : h.Sim a a := Or.inl rfl

lemma Usage.Pivot.sim_matTr (h : U.Pivot u B) {a b : ℕ} (hs : h.Sim a b) :
    U.skeleton.mat a = U.skeleton.mat b ∧ U.skeleton.tr a = U.skeleton.tr b := by
  rcases hs with rfl | ⟨ha, rfl⟩
  · exact ⟨rfl, rfl⟩
  · exact ⟨h.mat_eq a ha, h.tr_eq a ha⟩

lemma Usage.Pivot.sim_edgeRatio (h : U.Pivot u B) {a b : ℕ} (hs : h.Sim a b) (n : PosProfile C) :
    U.edgeRatio b n = U.edgeRatio a n := by
  obtain ⟨hm, ht⟩ := h.sim_matTr hs
  simp only [Usage.edgeRatio, inputClass_eq, outputClass_eq, hm, ht]

lemma Usage.Pivot.sim_opp (h : U.Pivot u B) {t s t₁ s₀ : ℕ} (ho : U.Opp t s) (ht : h.Sim t t₁)
    (hs : h.Sim s s₀) (hlt : t₁ < s₀) : U.Opp t₁ s₀ := by
  refine ⟨hlt, ?_⟩
  have hc : cls U.skeleton.mat U.skeleton.tr t₁ = cls U.skeleton.mat U.skeleton.tr t :=
    (cls_eq_iff U.skeleton.mat U.skeleton.tr).2 ⟨(h.sim_matTr ht).1.symm, (h.sim_matTr ht).2.symm⟩
  rw [hc, ho.2]
  simp only [oppClass, (h.sim_matTr hs).1, (h.sim_matTr hs).2]

lemma Usage.Pivot.reads_sim (h : U.Pivot u B) (c : ℕ → ℝ) {k k₀ s : ℕ}
    (hs : s ∈ (U.eliminate u B c h).reads k) (hk : h.Sim k k₀) :
    ∃ s₀, h.Sim s s₀ ∧ s₀ ∈ U.reads k₀ := by
  by_cases hku : k = u
  · simp [Usage.eliminate, hku] at hs
  simp only [Usage.eliminate, hku, ↓reduceIte, mem_union, mem_erase] at hs
  rcases hk with rfl | ⟨hkB, hk₀⟩
  · rcases hs with ⟨_, hm⟩ | hs
    · exact ⟨s, h.sim_refl s, hm⟩
    · split_ifs at hs with hu
      · exact ⟨u, Or.inr ⟨hs, rfl⟩, hu⟩
      · simp at hs
  · rw [hk₀]
    rcases hs with ⟨_, hm⟩ | hs
    · exact ⟨s, h.sim_refl s, h.reads_le k hkB hm⟩
    · split_ifs at hs with hu
      · have hlt := (U.causal k u hu).1
        exact absurd (h.earlier k hkB) (by omega)
      · simp at hs

/-- A derivation of the eliminated usage is matched by one of the original through the pivot, with
the same weight: a read of a block-mate becomes a read of `u`. -/
theorem Usage.Pivot.derivation (h : U.Pivot u B) (c : ℕ → ℝ) {k r : ℕ}
    (D' : Derivation (U.eliminate u B c h) k r) :
    ∀ k₀, h.Sim k k₀ → ∃ r₀, h.Sim r r₀ ∧ ∃ D : Derivation U k₀ r₀,
      ∀ n, D.weight U n = D'.weight (U.eliminate u B c h) n := by
  induction D' with
  | leaf hr =>
    intro k₀ hk
    obtain ⟨r₀, hr₀, hm⟩ := h.reads_sim c hr hk
    exact ⟨r₀, hr₀, .leaf hm, fun n => by
      rw [Derivation.weight_leaf, Derivation.weight_leaf]⟩
  | @node k r s t hs ho D₁' D₂' ih₁ ih₂ =>
    intro k₀ hk
    obtain ⟨s₀, hss, hs₀⟩ := h.reads_sim c hs hk
    obtain ⟨t₁, htt, D₁, hw₁⟩ := ih₁ s₀ hss
    obtain ⟨r₀, hrr, D₂, hw₂⟩ := ih₂ t₁ htt
    refine ⟨r₀, hrr, .node hs₀ (h.sim_opp ho htt hss D₁.lt) D₁ D₂, fun n => ?_⟩
    rw [Derivation.weight_node, Derivation.weight_node, hw₁, hw₂, h.sim_edgeRatio hss]
    rfl

/-- Every refocusing tree of the eliminated usage is matched by a refocusing tree of the original
with the same monomial. -/
theorem Usage.Pivot.refocusing (h : U.Pivot u B) (c : ℕ → ℝ) {k r : ℕ}
    (T' : Refocusing (U.eliminate u B c h) k r) :
    ∃ r₀, h.Sim r r₀ ∧ ∃ T : Refocusing U k r₀,
      ∀ n, T.monomial U n = T'.monomial (U.eliminate u B c h) n := by
  obtain ⟨r₀, hr, D, hw⟩ := h.derivation c T'.derive k (h.sim_refl k)
  refine ⟨r₀, hr, ⟨h.sim_opp T'.root hr (h.sim_refl k) D.lt, D⟩, fun n => ?_⟩
  rw [Refocusing.monomial_eq, Refocusing.monomial_eq]
  exact congrArg₂ _ rfl (hw n)

/-- Lemma Z, region form: the Dyck region of the original usage lies in that of the eliminated one. -/
theorem Usage.Pivot.dyck_region (h : U.Pivot u B) (c : ℕ → ℝ) (R : ℝ) (n : PosProfile C)
    (hn : ∀ {k r : ℕ} (T : Refocusing U k r), T.monomial U n ≤ R) :
    ∀ {k r : ℕ} (T' : Refocusing (U.eliminate u B c h) k r),
      T'.monomial (U.eliminate u B c h) n ≤ R := by
  intro k r T'
  obtain ⟨_, _, T, hT⟩ := h.refocusing c T'
  exact (hT n).symm ▸ hn T

end TensorEngine.BorelFeedback.VarDim
