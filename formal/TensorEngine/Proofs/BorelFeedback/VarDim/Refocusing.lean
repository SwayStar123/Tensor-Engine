import TensorEngine.Proofs.BorelFeedback.VarDim.DirectCore

open Set Finset Filter MeasureTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K L : ℕ}

variable (U : Usage C M L)

/-- A rooted refocusing tree closes an opposite use reached by a derivation. -/
structure Refocusing (k r : ℕ) where
  root : U.Opp r k
  derive : Derivation U k r

/-- The chronological instruction chain of a derivation. -/
def Derivation.chain {k r : ℕ} : Derivation U k r → List ℕ
  | .leaf _ => [r]
  | .node (s := s) _ _ T₁ T₂ => T₂.chain ++ T₁.chain ++ [s]

/-- The right ends of the Dyck pairs in the derivation. -/
def Derivation.right {k r : ℕ} : Derivation U k r → List ℕ
  | .leaf _ => []
  | .node (s := s) _ _ T₁ T₂ => T₂.right ++ T₁.right ++ [s]

/-- The chain including the final root instruction. -/
def Refocusing.chain {k r : ℕ} (T : Refocusing U k r) : List ℕ := T.derive.chain ++ [k]

/-- The closing instructions including the root. -/
def Refocusing.right {k r : ℕ} (T : Refocusing U k r) : List ℕ := T.derive.right ++ [k]

/-- The signed input/output multiplicity of a class in the refocusing monomial. -/
def Refocusing.exponent {k r : ℕ} (T : Refocusing U k r) (a : C) : ℤ :=
  ((T.right.filter fun j => U.skeleton.inputClass j == a).length : ℤ) -
    (T.right.filter fun j => U.skeleton.outputClass j == a).length

/-- Product of actual cross ratios over the closing instructions. -/
def Refocusing.monomial {k r : ℕ} (T : Refocusing U k r) (n : PosProfile C) : ℝ :=
  (T.right.map fun j => √((n.1 (U.skeleton.inputClass j) : ℝ) / n.1 (U.skeleton.outputClass j))).prod

/-- Tightness of all finite-width marginals of a schedule. -/
def ScheduleTight (n : ℕ → PosProfile C) (x : ∀ j, Draw M (n j) → ℝ) : Prop :=
  ∀ ε : ℝ≥0∞, 0 < ε → ∃ B : ℝ, ∀ j, matsLaw M (Width (n j)) {W | B < |x j W|} ≤ ε

/-- Grow one width quadratically and all others linearly. -/
def wideClass (a : C) (j : ℕ) : PosProfile C :=
  ⟨fun x => if x = a then (j+1)^2 else j+1,
    fun x => by
      change 0 < (if x = a then (j+1)^2 else j+1)
      split_ifs <;> positivity⟩

/-- The Dyck list is strictly increasing, and each consecutive pair is a direct syntactic read. -/
lemma refocusing_chain_order {k r : ℕ} (T : Refocusing U k r) :
    T.chain.Pairwise (· < ·) ∧ T.chain.length = 2 * T.right.length ∧
      T.chain.IsChain (fun a b => a ∈ U.reads b) := by
  have aux {b a : ℕ} (D : Derivation U b a) :
      D.chain.head? = some a ∧ D.chain.length = 2 * D.right.length + 1 ∧
        (D.chain ++ [b]).IsChain (fun x y => x ∈ U.reads y) := by
    induction D with
    | leaf h => simpa [Derivation.chain, Derivation.right, List.isChain_pair] using h
    | @node b a s t hs _ D₁ D₂ ih₁ ih₂ =>
      obtain ⟨hh₁, hl₁, hc₁⟩ := ih₁
      obtain ⟨hh₂, hl₂, hc₂⟩ := ih₂
      refine ⟨by simp [Derivation.chain, hh₂], ?_, ?_⟩
      · simp only [Derivation.chain, Derivation.right, List.length_append, List.length_singleton]
        omega
      · have hj : ((D₂.chain ++ D₁.chain) ++ [s]).IsChain (fun x y => x ∈ U.reads y) := by
          rw [List.append_assoc]
          cases he : D₁.chain with
          | nil => simp [he] at hh₁
          | cons x xs =>
            have hx : x = t := by simpa [he] using hh₁
            subst x
            simpa only [List.append_assoc, List.cons_append, List.nil_append] using
              (List.IsChain.append_overlap (l₂ := [t]) (l₃ := xs ++ [s]) hc₂
                (by simpa [he] using hc₁) (by simp))
        have hlink : ∀ x ∈ ((D₂.chain ++ D₁.chain) ++ [s]).getLast?,
            ∀ y ∈ ([b] : List ℕ).head?, x ∈ U.reads y := by
          simpa using hs
        simpa only [Derivation.chain, List.append_assoc] using
          (hj.append (List.IsChain.singleton b) hlink)
  obtain ⟨_, hl, hc⟩ := aux T.derive
  have ho : T.chain.IsChain (· < ·) :=
    hc.imp fun a b h => (U.causal b a h).1
  refine ⟨List.isChain_iff_pairwise.1 ho, ?_, hc⟩
  simp only [Refocusing.chain, Refocusing.right, List.length_append, List.length_singleton]
  omega

end TensorEngine.BorelFeedback.VarDim
