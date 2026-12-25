/- Fixed offsets and multipliers in the entry projection. The argument x is the
   entry at this same output coordinate; coefficients may depend on the layout. -/
import Mathlib.Basic.Real.Basic
import Mathlib.Data.List.Induction
import Mathlib.Tactic.Ring
import TensorEngine.Core.ScalarTerm

namespace TensorEngine.Core.Scalar

def AffineEntry (f : ℝ → ℝ) : Prop := ∃ a b : ℝ, ∀ x, f x = a * x + b

noncomputable def applyBinary (fn : String) (x y : ℝ) : ℝ :=
  if fn == "add" then x + y else if fn == "sub" then x - y else if fn == "mul" then x * y else x / y

/-- On exact values, the operand not held fixed must be at the same coordinate
    and cannot be a divisor. Division is only used on a defined kernel path. -/
theorem affine_sound (labels : Array (List Nat)) (st : Array Entry) (i j : Nat)
    (fn : String) (binary : fn ≠ "identity") (v : Nat → ℝ → ℝ)
    (fixed : ∀ k, st[k]?.getD .other = .fixed → ∃ c, ∀ x, v k x = c)
    (affine : ∀ k, labels[k]? = labels[st.size]? → (st[k]?.getD .other).inPlace → AffineEntry (v k))
    (ok : (entry labels st ⟨.co fn, [i,j]⟩).inPlace) :
    AffineEntry (fun x => applyBinary fn (v i x) (v j x)) := by
  have eqFixed : ∀ t : Entry, (t == .fixed) → t = .fixed := by
    intro t
    cases t <;> intro h <;> try rfl
    all_goals change false = true at h
    all_goals cases h
  simp only [entry, List.getD_cons_zero, List.getD_cons_succ] at ok
  split at ok
  · contradiction
  split at ok
  · simp [binary] at *
  split at ok
  · rename_i h
    simp only [Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq] at h
    obtain ⟨names, sides⟩ := h
    simp at names
    rcases sides with ⟨r,l,p⟩ | ⟨l,r,p⟩
    · obtain ⟨c,hc⟩ := fixed j (eqFixed _ r)
      obtain ⟨a,b,ha⟩ := affine i (by simpa using l) p
      rcases names with rfl | rfl | rfl
      · exact ⟨a,b+c,fun x => by simp [applyBinary, ha, hc, add_assoc]⟩
      · exact ⟨a,b-c,fun x => by simp [applyBinary, ha, hc, sub_eq_add_neg, add_assoc]⟩
      · exact ⟨a*c,b*c,fun x => by
          simp [applyBinary, ha, hc]
          ring⟩
    · obtain ⟨c,hc⟩ := fixed i (eqFixed _ l)
      obtain ⟨a,b,ha⟩ := affine j (by simpa using r) p
      rcases names with rfl | rfl | rfl
      · exact ⟨a,c+b,fun x => by
          simp [applyBinary, ha, hc]
          ring⟩
      · exact ⟨-a,c-b,fun x => by
          simp [applyBinary, ha, hc]
          ring⟩
      · exact ⟨c*a,c*b,fun x => by
          simp [applyBinary, ha, hc]
          ring⟩
  · contradiction

abbrev Functions := Nat → ℝ → ℝ

def Fixed (f : ℝ → ℝ) : Prop := ∃ c, ∀ x, f x = c

/-- Python supplies one input coordinate, following the recorded bijection
    backwards through views. Every other coordinate is fixed. -/
def EntryLaw (v : Functions) (i : Nat) (n : Node) : Prop :=
  let j := n.args.getD 0 i
  match n.op with
  | .input .. => v i = id
  | .const _ | .epsilon | .mask | .leaf .. | .relation .. => Fixed (v i)
  | .fold | .stop | .radix => v i = v j
  | .co fn =>
    ((∀ k ∈ n.args, Fixed (v k)) → Fixed (v i)) ∧
    (fn = "identity" → v i = v j) ∧
    (["add","sub","mul"].contains fn →
      ∃ a b, n.args = [a,b] ∧ v i = fun x => applyBinary fn (v a x) (v b x))
  | _ => True

def EntryValid (v : Functions) (i : Nat) (e : Entry) : Prop :=
  (e = .fixed → Fixed (v i)) ∧ (e.inPlace || e == .view → AffineEntry (v i))

theorem entry_sound {v : Functions} (labels : Array (List Nat)) (st : Array Entry)
    (ih : ∀ k, EntryValid v k (st[k]?.getD .other))
    (n : Node) (law : EntryLaw v st.size n) :
    EntryValid v st.size (entry labels st n) := by
  let get := fun (i : Nat) => st[i]?.getD Entry.other
  have affine (k) (e : (get k).inPlace) := (ih k).2 (Bool.or_eq_true_iff.mpr (.inl e))
  have asFixed (k) (e : get k == .fixed) : Fixed (v k) := by
    apply (ih k).1
    change get k = .fixed
    cases t : get k <;> rw [t] at e <;> first | rfl | contradiction
  have other : EntryValid v st.size .other := ⟨by simp, by intro h; contradiction⟩
  have done : AffineEntry (v st.size) → EntryValid v st.size .affine := fun h => ⟨by simp,fun _ => h⟩
  rcases n with ⟨op,args⟩
  cases op with
  | input =>
    have e : v st.size = id := law
    exact ⟨by simp [entry], fun _ => by rw [e]; exact ⟨1,0,fun x => by simp⟩⟩
  | «fold» | stop =>
    have e : v st.size = v (args.getD 0 st.size) := law
    simp only [entry]
    split
    · apply done
      rw [e]
      rename_i h
      first | exact affine _ h | exact affine _ (Bool.and_eq_true_iff.mp h).2
    · exact other
  | radix =>
    have e : v st.size = v (args.getD 0 st.size) := law
    simp only [entry]
    split
    · rename_i h
      refine ⟨by simp,fun _ => ?_⟩
      rw [e]
      apply (ih _).2
      rcases Bool.or_eq_true_iff.mp h with i | i
      · exact Bool.or_eq_true_iff.mpr (.inl (Bool.or_eq_true_iff.mpr (.inl i)))
      · exact Bool.or_eq_true_iff.mpr (.inr i)
    · exact other
  | co fn =>
    simp only [entry, EntryLaw] at *
    split
    · rename_i e
      exact ⟨fun _ => law.1 (fun k m => asFixed k (List.all_eq_true.mp e k m)), by intro h; contradiction⟩
    split
    · rename_i e
      obtain ⟨name,h⟩ := Bool.and_eq_true_iff.mp e
      apply done
      rw [law.2.1 (eq_of_beq name)]
      exact affine _ (Bool.and_eq_true_iff.mp h).2
    split
    · rename_i e
      have names := (Bool.and_eq_true_iff.mp e).1
      have ne : fn ≠ "identity" := by intro hf; subst fn; contradiction
      obtain ⟨a,b,rfl,h⟩ := law.2.2 names
      apply done
      rw [h]
      apply affine_sound labels st a b fn ne v (fun k => (ih k).1) (fun k _ => affine k)
      simp only [entry, List.getD_cons_zero, List.getD_cons_succ] at *
      split <;> first | contradiction | rfl
    · exact other
  | «const» | epsilon | mask | leaf | relation => exact ⟨fun _ => law, by intro h; contradiction⟩
  | _ => exact other

def entries (ls : Array (List Nat)) (ns : List Node) :=
  ns.foldl (fun st n => st.push (entry ls st n)) #[]

def Coordinates (v : Functions) (ns : List Node) :=
  ∀ left n right, ns = left ++ n :: right → EntryLaw v left.length n

theorem entries_valid {v ns} (h : Coordinates v ns) (ls : Array (List Nat)) :
    (entries ls ns).size = ns.length ∧ ∀ i, EntryValid v i ((entries ls ns)[i]?.getD .other) := by
  induction ns using List.reverseRecOn with
  | nil => exact ⟨rfl, fun _ => ⟨by simp [entries], by intro e; contradiction⟩⟩
  | append_singleton pre n ih =>
    obtain ⟨size,ok⟩ := ih (fun l a r eq => h l a (r ++ [n]) (by simp [eq]))
    have eq : entries ls (pre ++ [n]) = (entries ls pre).push (entry ls (entries ls pre) n) := by
      simp [entries,List.foldl_append]
    rw [eq]
    refine ⟨by simp [size],?_⟩
    intro i
    rw [Array.getElem?_push]
    split
    · subst i
      apply entry_sound ls _ ok
      rw [size]
      exact h pre n [] rfl
    · exact ok i

theorem keeps_sound {v ns} (h : Coordinates v ns) (ls : Array (List Nat)) (arity : Nat)
    (ok : keeps arity ls ns) : arity = 1 ∧ AffineEntry (v (ns.length-1)) := by
  obtain ⟨size, valid⟩ := entries_valid h ls
  unfold keeps at ok
  split at ok
  · contradiction
  · rename_i one
    refine ⟨by simpa using one, (valid _).2 ?_⟩
    rw [← size]
    change (entries ls ns).back?.any _ = true at ok
    rw [Array.back?_eq_getElem?] at ok
    cases e : (entries ls ns)[(entries ls ns).size - 1]? <;> rw [e] at ok
    · contradiction
    · exact ok

end TensorEngine.Core.Scalar
