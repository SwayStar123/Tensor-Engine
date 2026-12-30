/- A kernel witness on a typed broadcast + reshape. The negative
   coordinate order has the same volumes and is still evaluable. The
   emitted wire through compileBound is exercised at the Python boundary. -/
import TensorEngine.Proofs.Core.AdamLink

noncomputable section
namespace TensorEngine.Core.AdamCompile.Link.Example

open Term

private def data : Data where
  input := fun _ js => (js.getD 2 0 : ℝ) + 2
  dy := fun js => (js.getD 2 0 : ℝ) + (js.getD 1 0 : ℝ) + 2

private def k : Kernel :=
  ⟨fun l => [.batch,.time,.grow 1,.fixed 2,.fixed 2,.grow 2].getD l (.fixed 0),
    [.heads 1 2],.heads 2 2⟩

private def v (digits : List ℕ) : Term.Valued :=
  ⟨⟨#[], #[.input 0 [0,1,2,3],.move [0,1,2,4,3] [(0,[],.copy)],
    .move [0,1,5,3] [(1,digits,.radix digits [5])]],2,[]⟩,#[.none,.none,.none]⟩

private def valid : Program k .runtime (v [2,4]) where
  grade := fun _ => .plain
  rules := by
    intro i hi
    change i < 3 at hi
    interval_cases i <;> rfl
  root := by exact Nat.lt_succ_self 2
  regular := rfl
  output := rfl
  slots := by
    rintro (_|_) h
    · exact ⟨0,Nat.zero_lt_succ _,[0,1,2,3],rfl⟩
    · exact (h rfl).elim

/- Two examples, two tokens, two rows, two copies and two channels.
    At row one the transpose adds both head signals (5 and 6).
    The template gives this value *and* agrees on every other input. -/
set_option maxHeartbeats 1500000 in
theorem copies :
    let p : At 2 := ⟨2,2,1,1,1⟩
    ∃ c : Local, c.value (pick p data k) = 11 ∧
      ∀ X, c.value (pick p X k) = run p X k 1 0 (v [2,4]) (some false) 1 := by
  intro p
  obtain ⟨c,hc⟩ := valid.template (ε := 1) ⟨zero_lt_one,trivial⟩ 0 (some false) p.t 1
    (by exact Nat.lt_succ_self 1)
  have he (X) := hc p X (pick p X k) rfl (pick_ok p X k)
  refine ⟨c,?_,he⟩
  rw [he]
  let E := ext p k
  let T := v [2,4]
  let c := Coord.put (fun _ => 0) [0,1,2,3] [1,1,1,1]
  let dr := fun l => 0 + boxSum E [5] (sendAt [0,1,2,4,3]
    (T.pull E 2 1 [2,4] (.radix [2,4] [5])) (fun z => data.dy [z 0,z 1,z 5,z 3]) l) l
  change 0 + (0 + boxSum E [4] (sendAt [0,1,2,3] (T.pull E 1 0 [] .copy) dr c) c) = (11:ℝ)
  simp only [dr,boxSum_cons,boxSum_nil,show E 4 = 2 from rfl,show E 5 = 4 from rfl,Finset.sum_range_succ,
    Finset.sum_range_zero]
  norm_num [sendAt,Valued.pull,Action.index,Action.reads,c,Coord.put,Coord.set,flat,digits,
    show T.labelsOf 0 = [0,1,2,3] from rfl,show T.labelsOf 1 = [0,1,2,4,3] from rfl,
    E,ext,p,k,data,List.getD]

theorem reversed : IsEmpty (Program k .runtime (v [4,2])) := by
  constructor
  intro p
  have hh := Program.rule k .runtime _ 2 p (Nat.lt_succ_self 2)
  change Rule _ _ _ _ _ (.move [0,1,5,3] [(1,[4,2],.radix [4,2] [5])]) _ at hh
  generalize p.grade 2 = d at hh
  cases hh with
  | move _ h => contradiction

theorem wrong_column :
    let p : At 2 := ⟨2,2,1,1,1⟩
    (v [4,2]).evaluable ∧ run p data k 1 0 (v [2,4]) none 0 = 3 ∧
      run p data k 1 0 (v [4,2]) none 0 = 2 := by
  refine ⟨by rfl,?_,?_⟩
  · change ((1:ℕ) : ℝ) + 2 = 3
    norm_num
  · change ((0:ℕ) : ℝ) + 2 = 2
    norm_num

end TensorEngine.Core.AdamCompile.Link.Example
