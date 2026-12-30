/- Nontrivial panel and wire checks. The executable guards use a mutated
   *valued move*, not an unrecognized name or a malformed certificate. -/
import TensorEngine.Proofs.Core.AdamLink
import TensorEngine.Proofs.Core.AdamCompileSound

namespace TensorEngine.Core.AdamCompile.Link

namespace Example

private def views (order : String) : String :=
  let insert := fun (i : ℕ) (x y vd t : String) =>
    s!"op {i} kind=alias in={x} enc=_ out={y} vd={vd} adFloor=1/10 vt=" ++
      ("term " ++ t).replace " " "%20" ++ "\n"
  let split := insert 2 "raw" "heads" "_;_;w:1;w:1;1"
    ("5 b 0 0 _ p 0 0 _ f 2 2 d n2 f 1 2 d n1 f 2 1 i 2 0 2 in 0 3 0 1 2 " ++
     "move 4 0 1 3 4 1 0 1 2 radix 2 " ++ order ++ " 1 1 1 n2 2 2 n1 3 f2 4 2 _ _")
  let norm := insert 3 "heads" "normalized" "_;_;w:1;1"
    ("4 b 0 0 _ p 0 0 _ f 1 2 d n1 f 2 1 i 2 0 7 in 0 4 0 1 2 3 co 4 0 1 2 3 sq 1 0 " ++
     "red 3 0 1 2 1 3 1 leaf 0 co 3 0 1 2 add 2 2 3 co 3 0 1 2 rsqrt 1 4 co 4 0 1 2 3 mul 2 0 5 " ++
     "6 1 2 n1 2 f2 3 2 n1 2 f2 3 7 _ _ mean b _ _ _")
  let join := insert 4 "normalized" "u" "_;_;w:1;1;w:1"
    ("5 b 0 0 _ p 0 0 _ f 1 2 d n1 f 2 1 i 2 f 2 2 d n2 0 2 in 0 4 0 1 2 3 " ++
     "move 3 0 1 4 1 0 2 2 3 radix 1 4 1 1 2 n1 2 f2 3 1 n2 4 2 _ _")
  let text := ([6,5,4,3,2] : List Nat).foldl (fun w i =>
    w.replace s!"op {i} " s!"op {i+3} ") AdamCompile.Example.wire
  (text.replace "out=u " "out=raw ").replace "op 5 " (split ++ norm ++ join ++ "op 5 ")

private def probe (order : String) : Except String Bool := do
  let c ← Cert.parse (views order)
  let p ← compileOpen c
  unless p.layers.size == 10 && blockWidth p == 1 do throw "bad fixture"
  return (compileBound c).toOption.isSome

#guard (probe "3 4").toOption == some true
#guard (probe "4 3").toOption == some false

/-- This particular transposed view must fail, even though its volumes,
    shapes and power declarations can all agree. -/
theorem reversed {s : Site} {v : Term.Valued} (src : Netsor.termOf s.g = some v)
    (bad : v.nd 1 = .move [0,1,3,4] [(0,[2],.radix [2] [4,3])]) (axis : String) (ε : Rat) :
    resolve axis s ε = none := by
  cases resolve axis s ε with
  | none => rfl
  | some m =>
    have he := Option.some.inj (src.symm.trans m.source)
    rw [he] at bad
    generalize m.kernel = k at bad
    cases k <;> cases bad

noncomputable section

private def data : Data where
  input := fun _ js => (js.getD 2 0 : ℝ) + 2
  dy := fun js => (js.getD 2 0 : ℝ) + (js.getD 1 0 : ℝ) + 2

/-- At width two the transposed radix still evaluates and has exactly
    the same shapes. At the second row, channel zero, it reads physical
    column 1 rather than 2. -/
theorem wrong_column :
    let p : At 2 := ⟨2,2,1,1,1⟩
    let k := Kernel.split 1 2
    let w := k.wire (fun j => if j = 2 then "n2" else "n1")
    let v := {w with term := {w.term with nodes :=
      #[.input 0 [0,1,2], .move [0,1,3,4] [(0,[2],.radix [2] [4,3])]]}}
    v.evaluable ∧ run p data k 1 0 w none 0 = 4 ∧ run p data k 1 0 v none 0 = 3 := by
  refine ⟨by rfl, ?_, ?_⟩
  · change ((2:ℕ) : ℝ) + 2 = 4
    norm_num
  · change ((1:ℕ) : ℝ) + 2 = 3
    norm_num

/-- Two examples, two tokens, two rows, two copies and two channels.
    At row one the transpose adds both head signals (5 and 6). -/
theorem copies :
    let p : At 2 := ⟨2,2,1,1,1⟩
    let k := Kernel.expand 1 2 2
    let w := k.wire (fun _ => "n")
    w.evaluable ∧ run p data k 1 0 w none 3 = 3 ∧ run p data k 1 0 w (some false) 1 = 11 := by
  intro p k w
  have H := k.agrees (by rfl) p data (fun _ => "n") (ε := 1) zero_lt_one 0
  refine ⟨by rfl, (H none 3 (by decide)).trans ?_, (H (some false) 1 (by decide)).trans ?_⟩ <;>
    norm_num [k,p,Kernel.form,Programs.AdamNet.LocalHead.Template.value, x,u,slice,
      Kernel.shape,Kernel.layout,index,data,List.getD,Fin.sum_univ_two]

end
end Example

#print axioms Match.sound
#print axioms Kernel.coverage
#print axioms Example.copies
#print axioms Example.wrong_column
#print axioms Example.reversed
#print axioms Plan.head_width
#print axioms Plan.one_head
#print axioms Plan.dense_seed
#print axioms Plan.dense_forward
#print axioms Plan.dense_transpose
#print axioms Plan.dense_step
#print axioms Linked.value_eq
#print axioms Linked.pass_eq
#print axioms Linked.trained
#print axioms compileLinked_sound
#print axioms Bound.factor
#print axioms compileBound_sound

end TensorEngine.Core.AdamCompile.Link
