/- Gain-free fixed-head RMS, including the mean derivative at arbitrary
   signals. The bound adFloor supplies the only buffer. -/
import TensorEngine.Proofs.Core.AdamLinkEval

noncomputable section

namespace TensorEngine.Core.AdamCompile.Link

open Programs.AdamNet.LocalHead

open Term Term.Valued

private abbrev Bank := Array (Tensor ℝ)
private abbrev Read := ℕ → Tensor ℝ

private def push (cs : Bank) (x : ℕ × Tensor ℝ) := addAt cs x.1 x.2

private def inc (n : ℕ) (g : Read) (x : ℕ × Tensor ℝ) : Read :=
  fun i => if x.1 = i ∧ i < n then fun c => g i c + x.2 c else g i

private def read (cs : Bank) : Read := fun j => cs.getD j fun _ => 0

private lemma push_eq (cs : Bank) (L : List (ℕ × Tensor ℝ)) :
    (L.foldl push cs).size = cs.size ∧ read (L.foldl push cs) = L.foldl (inc cs.size) (read cs) := by
  induction L generalizing cs with
  | nil => exact ⟨rfl,rfl⟩
  | cons x L ih =>
    have step : read (push cs x) = inc cs.size (read cs) x := funext (addAt_getD cs x.1 x.2)
    simp only [List.foldl_cons, (ih _).1, (ih _).2,step]
    simp [push,addAt_size]

private def sweep (t : Valued) (E : Env ℝ) (dy : Tensor ℝ) : Read :=
  let n := t.term.nodes.size
  (List.range n).foldr (fun j cs =>
    (t.send E (t.v E) j (cs j)).foldl (inc n) cs)
    (read ((Array.replicate n fun _ => 0).set! t.term.root dy))

/-- Functional reduction of the ordinary sweep to avoid expanding
    intermediate modified arrays during kernel checking. -/
private lemma sweep_eq (t : Valued) (E : Env ℝ) (dy : Tensor ℝ) :
    read (t.cotangents E dy) = sweep t E dy := by
  let n := t.term.nodes.size
  let seed : Bank := (Array.replicate n fun _ => 0).set! t.term.root dy
  let orig := fun j (cs : Bank) => (t.send E (t.v E) j (read cs j)).foldl push cs
  let new := fun j (cs : Read) => (t.send E (t.v E) j (cs j)).foldl (inc n) cs
  suffices ∀ L : List ℕ, (L.foldr orig seed).size = n ∧
      read (L.foldr orig seed) = L.foldr new (read seed) from (this (List.range n)).2
  intro L
  induction L with
  | nil => exact ⟨by simp [seed],rfl⟩
  | cons x L ih =>
    rw [List.foldr_cons,List.foldr_cons]
    unfold orig new
    simp only [(push_eq _ _).1,(push_eq _ _).2]
    exact ⟨ih.1,by rw [← ih.2,← ih.1]⟩

private def second (d : ℕ) (v : ℕ → ℝ) (ε : ℝ) :=
  (List.range d).foldl (fun r c => r + v c * v c) 0 / ((1*d : ℕ) : ℝ) + ε

private lemma second_eq (d : ℕ) (v : ℕ → ℝ) (ε : ℝ) :
    second d v ε = Ops.meanSquare d (fun j => v j.val) + ε := by
  simp [second,oneSum,Ops.meanSquare_eq,sq]

private lemma correction {d : ℕ} (hd : 0 < d) {ε : ℝ} (he : 0 < ε) (v w : ℕ → ℝ) (a : Fin d) :
    let z := second d v ε
    let r := 1 / Real.sqrt z
    let m := (List.range d).foldl (fun s i => s + w i * v i) 0
    0 + (0 + w a * r + (0 + (0 + (0 + (0 + m) * (-r / ((↑(2:ℕ) : ℝ) * z))) * 1) /
      ((1*d : ℕ) : ℝ)) * ((↑(2:ℕ) : ℝ) * v a)) =
    Ops.rmsnormVjp ε (fun j => w j.val) (fun j => v j.val) a := by
  have hz : 0 < Ops.meanSquare d (fun j => v j.val) + ε :=
    add_pos_of_nonneg_of_pos (Ops.meanSquare_nonneg ..) he
  simp only [second_eq,oneSum,one_mul,Nat.cast_ofNat,Ops.rmsnormVjp_apply]
  have hs := Real.sq_sqrt hz.le
  field_simp
  ring_nf
  grind

set_option maxHeartbeats 2500000 in
theorem norm {S : ℕ} (p : At S) (X : Data) (name : ℕ → String) {ε : ℝ} (he : 0 < ε) (τ : ℝ)
    (h : ℕ) {d : ℕ} (hd : 0 < d) : Agrees p X (.norm h d) name he τ := by
  rintro (_|(_|_)) a ha
  · let v := fun j => X.input 0 [p.b,p.t,p.i.val*h+a/d,j]
    change v (a%d) * (1 / Real.sqrt (second d v ε)) = _
    rw [second_eq]
    simp [Kernel.form,Template.value,x,slice,Kernel.shape,Kernel.layout,index,
      Nat.mod_lt a hd,div_addr hd,Nat.mod_eq_of_lt (Fin.isLt _),Ops.rmsnorm,v]
    left
    rw [Nat.mul_comm (a/d),Nat.div_add_mod]
  · let v := fun j => X.input 0 [p.b,p.t,p.i.val*h+a/d,j]
    let w := fun j => X.dy [p.b,p.t,p.i.val*h+a/d,j]
    let k := Kernel.norm h d
    let T := k.wire name
    let E := env p X k ε τ
    let dy := fun c : Coord => X.dy [c 0,c 1,c 2,c 3]
    let xs := [p.b.val,p.t.val,p.i.val*h+a/d,a%d]
    change T.vjpInput E dy 0 xs = _
    rw [T.vjpInput_eq (by rfl) E dy (n := 0) (ls := [0,1,2,3]) (by exact Nat.zero_lt_succ 6) rfl]
    change read (T.cotangents E dy) 0 (Coord.put (fun _ => 0) [0,1,2,3] xs) = _
    rw [sweep_eq]
    refine Eq.trans (Eq.trans (zero_add _).symm (correction hd he v w ⟨_,Nat.mod_lt a hd⟩)) ?_
    simp [Kernel.form,Template.value,x,u,slice,Kernel.shape,Kernel.layout,index,
      Nat.mod_lt a hd,div_addr hd,Nat.mod_eq_of_lt (Fin.isLt _),v,w]
  · exact False.elim (Nat.not_lt_zero _ ha)

end TensorEngine.Core.AdamCompile.Link
