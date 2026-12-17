/- Soundness of the entry-transport query in defn.transport. Local storage maps (including the
   radix bijection at a valid reshape) and their scalar actions are the encoder boundary. -/
import TensorEngine.Core.Transport
import Mathlib.Logic.Equiv.Basic

namespace TensorEngine.Core.Transport

variable {X Y Z V : Type}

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

/-- Output-to-source path, with actual values at both ends. Stops cut the transpose but
    preserve the value. Adding a fixed offset preserves the differential but not the value. -/
inductive Path : {A B : Type} → List Step → (A → B) → (A → V) → (B → V) → Bool → Prop
  | nil {X : Type} (v : X → V) : Path [] id v v true
  | cons {X Y Z : Type} {s : Step} {ss : List Step} {v : X → V} {w : Y → V} {u : Z → V}
      {f : X → Y} {g : Y → Z} {live : Bool}
      (fibres : Uniform f) (once : s ≠ .copy → Function.Bijective f)
      (value : s ≠ .offset → ∀ x, v x = w (f x)) (tail : Path ss g w u live) :
      Path (s :: ss) (g ∘ f) v u (decide (s ≠ .stop) && live)

theorem analyse_sound {ss : List Step} {v : X → V} {u : Y → V} {f : X → Y} {live : Bool}
    (path : Path ss f v u live) :
    Uniform f ∧ ((analyse ss).unchanged → ∀ x, v x = u (f x)) ∧
    ((analyse ss).single → Function.Bijective f) ∧ (analyse ss).active = live := by
  induction path with
  | nil =>
    exact ⟨⟨PUnit, ⟨PUnit.unit⟩, (Equiv.prodPUnit _).symm, fun _ => rfl⟩, fun _ _ => rfl,
      fun _ => Function.bijective_id, rfl⟩
  | cons fibres once value _ ih =>
    refine ⟨uniform_comp fibres ih.1, ?_, ?_, ?_⟩
    · simp only [analyse, Bool.and_eq_true, decide_eq_true_eq]
      exact fun h x => (value h.1 x).trans (ih.2.1 h.2 _)
    · simp only [analyse, Bool.and_eq_true, decide_eq_true_eq]
      exact fun h => (ih.2.2.1 h.2).comp (once h.1)
    · simp only [analyse, ih.2.2.2]

/-- A concatenation addresses exactly one part at a coordinate (the outer tag of the
    disjoint union). Different operands cannot contribute there, even if they alias. -/
theorem separate_sound {n : Nat} {parts : List Nat} (h : separate n parts)
    (part : Fin n) : parts[part.val]? = some part.val := by
  simp only [separate, decide_eq_true_eq] at h
  simp [h, part.isLt]

/-- Each position coordinate read by a held map has its original storage slot, in both
    directions. The encoder omits singleton positions and supplies the radix renamings. -/
theorem fixes_sound {src dst : List Nat} (h : fixes src dst) {l : Nat} (hl : l ≠ 0) (i : Nat) :
    src[i]? = some l ↔ dst[i]? = some l := by
  have eq : placed src = placed dst := of_decide_eq_true h
  have mem : (l, i) ∈ placed src ↔ (l, i) ∈ placed dst := by rw [eq]
  simpa [placed, List.mk_mem_zipIdx_iff_getElem?, hl] using mem

end TensorEngine.Core.Transport
