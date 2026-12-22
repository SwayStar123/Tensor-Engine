/- A common nonzero factor, not merely pointwise proportionality. The row
   binding (labels and factors supplied on the wire) is the kernel boundary. -/
import Mathlib.Algebra.Field.Basic
import Mathlib.Data.List.Induction
import TensorEngine.Core.ScalarDirection

namespace TensorEngine.Core.Scalar

variable {ι K : Type} [Field K]

def Common (v : ι → K) := ∃ a, ∀ i, v i = a

def Directed (x v : ι → K) : Direction → Prop
  | .other => True
  | .common => Common v
  | .fixed => ∃ a, a ≠ 0 ∧ ∀ i, v i = a
  | .multiple => ∃ a, a ≠ 0 ∧ ∀ i, v i = x i * a

/-- At each coordinate the output is related to the operand rows by the
    indicated kernel. A group reduction spans the requested row. A root or
    clamp is one function across it. Divisors are defined and gains fixed. -/
def RowLaw (x : ι → K) (v : Nat → ι → K) (k : Nat) : RowOp → Prop
  | .input => v k = x
  | .gain => ∃ a, a ≠ 0 ∧ ∀ i, v k i = a
  | .group => Common (v k)
  | .shift a b => ∀ i, v k i = v a i + v b i
  | .root a inv => ∃ g : K → K, (∀ i, v k i = g (v a i)) ∧ (inv → ∀ i, v k i ≠ 0)
  | .times a b => ∀ i, v k i = v a i * v b i
  | .ratio a b => ∀ i, v k i = v a i / v b i ∧ v b i ≠ 0
  | .opaqueNode => True

private theorem shared {x v : ι → K} {d} (h : Directed x v d) (s : d.shared) : Common v := by
  cases d <;> simp [Direction.shared] at s
  · exact h
  · obtain ⟨a,_,e⟩ := h
    exact ⟨a,e⟩

private theorem step_sound [Nonempty ι] {x : ι → K} {v : Nat → ι → K} {st : Array Direction} {op}
    (ih : ∀ i, Directed x (v i) (st[i]?.getD .other)) (h : RowLaw x v st.size op) :
    Directed x (v st.size) (rowStep st op) := by
  cases op with
  | opaqueNode => trivial
  | input => exact ⟨1,one_ne_zero,fun i => by rw [show v st.size = x from h, mul_one]⟩
  | gain | group => exact h
  | shift a b =>
    simp only [rowStep]
    split
    · rename_i e
      obtain ⟨s,t⟩ := Bool.and_eq_true_iff.mp e
      obtain ⟨c,hc⟩ := shared (ih a) s
      obtain ⟨d,hd⟩ := shared (ih b) t
      exact ⟨c+d,fun i => by rw [h i,hc,hd]⟩
    trivial
  | root a inv =>
    simp only [rowStep]
    split
    · rename_i s
      obtain ⟨c,hc⟩ := shared (ih a) s
      obtain ⟨g,e,nz⟩ := h
      have eq : ∀ i, v st.size i = g c := fun i => by rw [e,hc]
      split
      · rename_i hi
        obtain ⟨i⟩ := ‹Nonempty ι›
        exact ⟨g c, eq i ▸ nz hi i, eq⟩
      exact ⟨g c,eq⟩
    trivial
  | times a b =>
    have prod : ∀ i j, (∀ u, v st.size u = v i u * v j u) →
        (st[i]?.getD .other == .multiple && st[j]?.getD .other == .fixed) →
        Directed x (v st.size) .multiple := by
      intro i j eq e
      simp only [Bool.and_eq_true, beq_iff_eq] at e
      obtain ⟨c,nc,hc⟩ := show Directed x (v i) .multiple from e.1 ▸ ih i
      obtain ⟨d,nd,hd⟩ := show Directed x (v j) .fixed from e.2 ▸ ih j
      exact ⟨c*d,mul_ne_zero nc nd,fun u => by rw [eq,hc,hd,mul_assoc]⟩
    simp only [rowStep]
    split
    · exact prod a b h ‹_›
    split
    · exact prod b a (fun i => by rw [h i,mul_comm]) ‹_›
    trivial
  | ratio a b =>
    simp only [rowStep]
    split
    · rename_i e
      simp only [Bool.and_eq_true, beq_iff_eq] at e
      obtain ⟨c,nc,hc⟩ := show Directed x (v a) .multiple from e.1 ▸ ih a
      obtain ⟨d,hd⟩ := shared (ih b) e.2
      obtain ⟨i⟩ := ‹Nonempty ι›
      have nd : d ≠ 0 := hd i ▸ (h i).2
      exact ⟨c/d,div_ne_zero nc nd,fun u => by rw [(h u).1,hc,hd,mul_div_assoc]⟩
    trivial

private theorem directions_sound [Nonempty ι] {x : ι → K} {v : Nat → ι → K} {f} {ns : List Node}
    (law : ∀ l n r, ns = l ++ n :: r → RowLaw x v l.length (rowOp f l.length n)) :
    (directions f ns).size = ns.length ∧ ∀ i, Directed x (v i) ((directions f ns)[i]?.getD .other) := by
  induction ns using List.reverseRecOn with
  | nil => exact ⟨rfl,fun _ => by simp [directions,Directed]⟩
  | append_singleton pre n ih =>
    obtain ⟨size,ok⟩ := ih (fun l a r eq => law l a (r ++ [n]) (by simp [eq]))
    have eq : directions f (pre ++ [n]) = (directions f pre).push
        (rowStep (directions f pre) (rowOp f (directions f pre).size n)) := by simp [directions,List.foldl_append]
    rw [eq]
    refine ⟨by simp [size],fun i => ?_⟩
    rw [Array.getElem?_push]
    split
    · rename_i e
      subst i
      exact step_sound ok (by rw [size]; exact law pre n [] rfl)
    exact ok i

theorem direction_sound [Nonempty ι] {x : ι → K} {v : Nat → ι → K} {p : Program} {f}
    (law : ∀ l n r, p.nodes = l ++ n :: r → RowLaw x v l.length (rowOp f l.length n))
    (ok : direction p f) :
    ∃ c, c ≠ 0 ∧ ∀ i, v (p.nodes.length-1) i = x i * c := by
  obtain ⟨size,h⟩ := directions_sound law
  have last := beq_iff_eq.mp (Bool.and_eq_true_iff.mp ok).2
  rw [Array.back?_eq_getElem?,size] at last
  specialize h (p.nodes.length-1)
  rw [last] at h
  exact h

end TensorEngine.Core.Scalar
