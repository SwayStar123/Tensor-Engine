/- The width-generic check at a lowered sum node: when each block of an op's sum (`Lower.blocks`) is, as syntax, a
   template instance placed in the key space (`hb`), the template's two parity checks make `Lower.request` accept with
   the lifted masks (`lower_check`), so the sum's second moment is the sum of its blocks' at every block count
   (`lower_strict`). `hb` is a premise: no normaliser proves it for a traced cone. -/
import TensorEngine.Proofs.Core.LineageWidth
import TensorEngine.Proofs.Core.LineageLower

noncomputable section

namespace TensorEngine.Core.Lineage.Width

open TensorEngine.Core.Term (Valued Coord)
open MeasureTheory

variable {K G : Type} [DecidableEq K] {b n M d : ℕ}

/-- Block `j`'s lifted mask, placed by `f`. -/
def proposed (L : Layout b n M) (s : List (Fin b)) (f : Entry M d ⊕ G → K) : Lower.Masks K :=
  fun j => if h : j < n then [sendMask f (liftMask L d s ⟨j, h⟩)] else []

theorem lower_check {t : Form b} {s : List (Fin b)} {src : Source} {data : Bool}
    (ht : test t s src data 0 = true) (hn : 0 < n) (L : Layout b n M) (c : Codes n d)
    (f : Entry M d ⊕ G → K) (hf : Function.Injective f) (F : ℕ → Term G) (hF : ∀ k, poolFree (F k) = true)
    (kind : K → Source) (hk : ∀ a, kind (f (.inl a)) = src)
    (x : Fin n → Term K) (hb : ∀ i, x i = plug f F (inst L c i t)) :
    Lower.checked x kind data (proposed L s f) = true := by
  have h := physical_check ht hn L c f hf F hF kind hk (Lower.pack x) (fun i => i.val)
    fun i => (Lower.pack_expand x i).trans (hb i)
  rw [zero_mul] at h
  have hr : marked (Lower.pack x) (fun i => i.val) kind L s f =
      { src := kind, term := x, extra := fun i => proposed L s f i.val } := by
    simp only [marked, Lower.pack_expand, proposed, Fin.is_lt, ↓reduceDIte]
  rw [hr] at h
  exact h

theorem lower_strict (v : Valued) (E : Lower.Inputs (Term K)) (j : ℕ) (a : Lower.Site) (outer : List ℕ) (q : Coord)
    (hv : v.evaluable) (hj : j < v.term.nodes.size) (ha : Lower.inspect v j = some a) (ho : outer.Nodup)
    (hd : a.over.Nodup) (hi : ∀ l ∈ outer, l ∈ a.over)
    (hn : 0 < (Lower.coords E.ext outer q).length)
    (L : Layout b (Lower.coords E.ext outer q).length M) (c : Codes (Lower.coords E.ext outer q).length d)
    (t : Form b) (s : List (Fin b)) (src : Source) (data : Bool) (ht : test t s src data 0 = true)
    (f : Entry M d ⊕ G → K) (hf : Function.Injective f) (F : ℕ → Term G) (hF : ∀ k, poolFree (F k) = true)
    (kind : K → Source) (hk : ∀ x, kind (f (.inl x)) = src)
    (hb : ∀ i, Lower.blocks a v E outer q i = plug f F (inst L c i t))
    (ν : Measure (K → ℝ)) (Z : (K → ℝ) → ℕ → ℝ)
    (hl : ∀ r : List K, (∀ u ∈ r, allowed data (kind u) = true) → MeasurePreserving (flip r) ν ν)
    (hL : ∀ i : Fin (Lower.coords E.ext outer q).length,
      MemLp (fun w => Lower.block a v (Lower.realInputs (Z w) w E) outer ((Lower.coords E.ext outer q).get i)) 2 ν) :
    ∫ w, (v.v (Lower.realInputs (Z w) w E) j q)^2 ∂ν =
      ∑ i : Fin (Lower.coords E.ext outer q).length,
        ∫ w, (Lower.block a v (Lower.realInputs (Z w) w E) outer ((Lower.coords E.ext outer q).get i))^2 ∂ν := by
  refine Lower.site_strict v E j a outer q kind data (proposed L s f) ν Z ha ?_ hl hL
  rw [Lower.request, ha]
  change Lower.accepts a v E j outer q kind data (proposed L s f) = true
  simp only [Lower.accepts, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true, List.contains_iff_mem]
  exact ⟨⟨⟨⟨⟨hv, hj⟩, ho⟩, hd⟩, hi⟩,
    lower_check ht hn L c f hf F hF kind hk (Lower.blocks a v E outer q) hb⟩

end TensorEngine.Core.Lineage.Width
end
