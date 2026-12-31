/- Soundness of the entry-transport query in defn.transport. Local storage maps (including the
   radix bijection at a valid reshape) and their scalar actions are the encoder boundary. -/
import TensorEngine.Core.Transport
import Mathlib.Logic.Equiv.Basic
import Mathlib.Algebra.Group.Basic
import Mathlib.Algebra.BigOperators.Group.List.Defs

namespace TensorEngine.Core.Transport

variable {X Y Z : Type}

/-- Every source coordinate has the same nonempty fibre: the extra digits of the copies. -/
def Uniform (f : X → Y) : Prop :=
  ∃ (K : Type) (_ : Nonempty K) (e : X ≃ Y × K), ∀ x, (e x).1 = f x

theorem uniform_comp {f : X → Y} {g : Y → Z} (hf : Uniform f) (hg : Uniform g) :
    Uniform (g ∘ f) := by
  obtain ⟨K, ⟨k⟩, e, he⟩ := hf
  obtain ⟨L, ⟨l⟩, d, hd⟩ := hg
  refine ⟨L × K, ⟨(l,k)⟩, (e.trans (Equiv.prodCongr d (Equiv.refl K))).trans
    (Equiv.prodAssoc Z L K), fun x => ?_⟩
  change (d (e x).1).1 = g (f x)
  rw [hd, he]

variable {V : Type} [AddCommGroup V]

/-- Kernel denotation of a local entry along a storage bijection. A Fold at the root
    executes its step once (defn.run); its accumulated stream is NOT a layout alias. -/
def entry (s : Step) (offset x : V) : V :=
  match s with
  | .offset => x + offset
  | _ => x

def transpose (s : Step) (x : V) : V :=
  match s with
  | .stop => 0
  | _ => x

/-- An executed chain and its VJP. A radix, singleton insertion/removal or roll supplies
    the executed reindexing at a valid shape. A broadcast replicates, its VJP sums.
    Coordinates can have any type; scalar arithmetic is exact (no floating rounding).
    A step's offset `c` is the same in every run: the encoder emits no offset by a moving buffer. -/
inductive Path : {A B : Type} → List Step → (A → B) →
    ((B → V) → A → V) → ((A → V) → B → V) → Prop
  | nil {A : Type} : Path (A := A) [] id id id
  | bij {A B C : Type} {ss : List Step} {g : B → C} {run back}
      (s : Step) (valid : s ≠ .bc) (e : A ≃ B) (c : A → V) (tail : Path ss g run back) :
      Path (s :: ss) (g ∘ e) (fun u i => entry s (c i) (run u (e i)))
        (fun v => back (fun j => transpose s (v (e.symm j))))
  | copies {A B C : Type} {ss : List Step} {g : B → C} {run back}
      (n : Nat) (e : A ≃ B × Fin (n+1)) (tail : Path ss g run back) :
      Path (.bc :: ss) (fun i => g (e i).1) (fun u i => run u (e i).1)
        (fun v => back (fun j => ((List.finRange (n+1)).map fun k => v (e.symm (j,k))).sum))

/-- The three quantities consumed by the frontend: entries themselves, finite changes
    between any two inputs (even across a stop), and the actual backpropagated gradient. -/
theorem analyse_sound {ss : List Step} {f : X → Y} {run back} (path : Path (V := V) ss f run back) :
    Uniform f ∧ ((analyse ss).unchanged → ∀ u i, run u i = u (f i)) ∧
    (∀ u v i, run u i - run v i = u (f i) - v (f i)) ∧
    ((analyse ss).single → Function.Bijective f) ∧
    ((analyse ss).active && (analyse ss).single → ∀ v i, back v (f i) = v i) := by
  induction path with
  | nil =>
    exact ⟨⟨PUnit, ⟨PUnit.unit⟩, (Equiv.prodPUnit _).symm, fun _ => rfl⟩,
      fun _ _ _ => rfl, fun _ _ _ => rfl, fun _ => Function.bijective_id, fun _ _ _ => rfl⟩
  | bij s _ e c _ ih =>
    obtain ⟨hu, hf, hd, hb, hg⟩ := ih
    refine ⟨uniform_comp ⟨PUnit, ⟨PUnit.unit⟩, e.trans (Equiv.prodPUnit _).symm, fun _ => rfl⟩ hu,
      ?_, ?_, ?_, ?_⟩
    · simp only [analyse, Bool.and_eq_true, decide_eq_true_eq]
      intro h u i
      rw [hf h.2]
      cases s <;> first | rfl | exact absurd rfl h.1
    · intro u v i
      rw [Function.comp_apply, ← hd]
      cases s <;> simp [entry]
    · simp only [analyse, Bool.and_eq_true]
      exact fun h => (hb h.2).comp e.bijective
    · simp only [analyse, Bool.and_eq_true, decide_eq_true_eq] at hg ⊢
      intro h v i
      rw [Function.comp_apply, hg ⟨h.1.2, h.2.2⟩, e.symm_apply_apply]
      cases s <;> first | rfl | exact absurd rfl h.1.1
  | copies n e _ ih =>
    refine ⟨uniform_comp (f := fun i => (e i).1) ⟨Fin (n+1), inferInstance, e, fun _ => rfl⟩ ih.1,
      ?_, fun u v i => ih.2.2.1 u v _, ?_, ?_⟩
    · simp only [analyse, Bool.and_eq_true]
      exact fun h u i => ih.2.1 h.2 u _
    · simp [analyse]
    · simp [analyse]

/-- The Cat coordinate space is the disjoint sum of the parts. Inside a part a
    broadcast may send many output coordinates to the same source coordinate. -/
def cat {n : Nat} {P : Fin n → Type} (parts : List Nat) (read : (i : Fin n) → P i → X)
    (u : Nat → X → V) (o : Σ i, P i) : V :=
  u (parts[o.1.val]?.getD n) (read o.1 o.2)

/-- The change on an operand survives verbatim on its part, independent of all
    other operands' changes. In particular a repeated source cannot cancel across slots. -/
theorem separate_sound {n : Nat} {parts : List Nat} (h : separate n parts)
    {P : Fin n → Type} (read : (i : Fin n) → P i → X) (u v : Nat → X → V)
    (i : Fin n) (x : P i) :
    cat parts read u ⟨i,x⟩ - cat parts read v ⟨i,x⟩ =
      u i.val (read i x) - v i.val (read i x) := by
  simp only [separate, decide_eq_true_eq] at h
  simp [cat, h, i.isLt]

/-- Each position coordinate read by a held map has its original storage slot, in both
    directions. The encoder sends 0 for every feature label and one identity per other
    label, singleton positions included. -/
theorem fixes_sound {src dst : List Nat} (h : fixes src dst) {l : Nat} (hl : l ≠ 0) (i : Nat) :
    src[i]? = some l ↔ dst[i]? = some l := by
  have eq : placed src = placed dst := of_decide_eq_true h
  have mem : (l, i) ∈ placed src ↔ (l, i) ∈ placed dst := by rw [eq]
  simpa [placed, List.mk_mem_zipIdx_iff_getElem?, hl] using mem

end TensorEngine.Core.Transport
