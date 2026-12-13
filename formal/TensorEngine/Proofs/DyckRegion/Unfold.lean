import TensorEngine.Proofs.BorelFeedback.VarDim.Refocusing

open Finset
open scoped Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M : ℕ}
variable (U : Usage C M)

/-- Every matrix is used at most once in each orientation. -/
def Usage.Simple : Prop :=
  ∀ j k, U.skeleton.mat j = U.skeleton.mat k → U.skeleton.tr j = U.skeleton.tr k → j = k

/-- The earlier opposite uses of an instruction. -/
def Usage.partners (s : ℕ) : Finset ℕ := (range s).filter (U.Opp · s)

lemma Usage.mem_partners {s t : ℕ} : t ∈ U.partners s ↔ U.Opp t s := by
  simp only [Usage.partners, mem_filter, mem_range]
  exact ⟨fun h => h.2, fun h => ⟨h.1, h⟩⟩

/-- On a simple usage an instruction has at most one earlier opposite use: its first use. -/
lemma Usage.Simple.opp_unique (hU : U.Simple) {t t' k : ℕ} (h : U.Opp t k) (h' : U.Opp t' k) :
    t = t' := by
  obtain ⟨hm, ht⟩ := (cls_eq_opp_iff U.skeleton.mat U.skeleton.tr).1 h.2
  obtain ⟨hm', ht'⟩ := (cls_eq_opp_iff U.skeleton.mat U.skeleton.tr).1 h'.2
  refine hU t t' (hm.trans hm'.symm) ?_
  cases h₁ : U.skeleton.tr t <;> cases h₂ : U.skeleton.tr t' <;> cases h₃ : U.skeleton.tr k <;>
    simp_all

/-- The one-step unfolding of a derivation tree: a leaf, or its last node with both subtrees. -/
def Derivation.Unfold (k r : ℕ) : Type :=
  PLift (r ∈ U.reads k) ⊕
    Σ s : U.reads k, Σ t : U.partners s.1, Derivation U s.1 t.1 × Derivation U t.1 r

/-- Derivation trees are their one-step unfoldings. -/
def Derivation.unfoldEquiv (k r : ℕ) : Derivation U k r ≃ Derivation.Unfold U k r where
  toFun D := match D with
    | .leaf h => .inl ⟨h⟩
    | .node hs ho D₁ D₂ => .inr ⟨⟨_, hs⟩, ⟨_, (U.mem_partners).2 ho⟩, D₁, D₂⟩
  invFun
    | .inl h => .leaf h.down
    | .inr ⟨s, t, D₁, D₂⟩ => .node s.2 ((U.mem_partners).1 t.2) D₁ D₂
  left_inv D := by cases D <;> rfl
  right_inv x := by rcases x with ⟨h⟩ | ⟨s, t, D₁, D₂⟩ <;> rfl

/-- A derivation ends strictly before the instruction that reads it. -/
lemma Derivation.lt {k r : ℕ} (D : Derivation U k r) : r < k := by
  induction D with
  | leaf h => exact (U.causal _ _ h).1
  | node hs ho _ _ _ ih₂ => exact ih₂.trans (ho.1.trans (U.causal _ _ hs).1)

instance Derivation.finite (k r : ℕ) : Finite (Derivation U k r) := by
  induction k using Nat.strong_induction_on generalizing r with
  | _ k ih =>
    haveI : ∀ s : U.reads k, ∀ t : U.partners s.1,
        Finite (Derivation U s.1 t.1 × Derivation U t.1 r) := fun s t => by
      have hs := (U.causal k s.1 s.2).1
      have h₁ := ih s.1 hs t.1
      have h₂ := ih t.1 (((U.mem_partners).1 t.2).1.trans hs) r
      infer_instance
    exact Finite.of_equiv _ (Derivation.unfoldEquiv U k r).symm

noncomputable instance Derivation.fintype (k r : ℕ) : Fintype (Derivation U k r) :=
  Fintype.ofFinite _

instance Refocusing.finite (k r : ℕ) : Finite (Refocusing U k r) :=
  Finite.of_injective Refocusing.derive fun T T' h => by
    rcases T with ⟨_, d⟩
    rcases T' with ⟨_, d'⟩
    have : d = d' := h
    subst this
    rfl

noncomputable instance Refocusing.fintype (k r : ℕ) : Fintype (Refocusing U k r) :=
  Fintype.ofFinite _

end TensorEngine.BorelFeedback.VarDim
