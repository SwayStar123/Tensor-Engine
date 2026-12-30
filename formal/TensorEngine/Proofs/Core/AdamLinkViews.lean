/- The radix maps and the scatter sums of the actual valued moves.
   No stride or transpose inferred from volume equality. -/
import TensorEngine.Proofs.Core.AdamLinkEval

noncomputable section

namespace TensorEngine.Core.AdamCompile.Link

open Term Programs.AdamNet.LocalHead Finset

variable {S : ℕ} (p : At S) (X : Data) (name : ℕ → String) {ε : ℝ} (he : 0 < ε) (τ : ℝ)
  {h d g : ℕ}

lemma unpack_eq {j i c : ℕ} (hc : c < d) : j/d = i ∧ j%d = c ↔ j = i*d+c := by
  constructor
  · rintro ⟨rfl,rfl⟩
    rw [Nat.mul_comm, Nat.div_add_mod]
  · rintro rfl
    let a : Fin d := ⟨c,hc⟩
    exact ⟨div_addr (Fin.pos a) _ a,mod_addr _ a⟩

private def inside (e : ℕ → ℕ) (ls : List ℕ) (c : Coord) :=
  if ls.all fun l => c l < e l then some c else none

private def flatten (e : ℕ → ℕ) (c : Coord) :=
  inside e [0,1,2] (c.set 2 ((0*e 3+c 3)*e 4+c 4))

private def unflatten (e : ℕ → ℕ) (c : Coord) :=
  let j := 0*e 4+c 4
  inside e [0,1,2,3] ((c.set 2 (j/(1*e 3))).set 3 (j%(1*e 3)))

private def repeatAt (e : ℕ → ℕ) (c : Coord) :=
  let j := 0*e 5+c 5
  inside e [0,1,2,4,3] ((c.set 2 (j/(1*e 4))).set 4 (j%(1*e 4)))

private def addr (ls xs : List ℕ) := Coord.put (fun _ => 0) ls xs

private lemma div_add (hd : 0 < d) (i a : ℕ) : (i*d+a)/d = i+a/d := by
  rw [Nat.add_comm (i*d), Nat.add_mul_div_right _ _ hd,Nat.add_comm]

private lemma flat_addr (i h a : ℕ) (_hd : 0 < d) :
    (i*h+a/d)*d+a%d = i*(h*d)+a := by
  rw [Nat.add_mul, Nat.mul_assoc, Nat.add_assoc, Nat.mul_comm (a/d),Nat.div_add_mod]

set_option maxHeartbeats 1500000

theorem split_view (h : ℕ) (hd : 0 < d) :
    Agrees p X (.split h d) name he τ := by
  let e := ext p (.split h d)
  rintro (_|(_|_)) a ha
  · change a < h*d at ha
    change readAt (flatten e) (fun c => X.input 0 [c 0,c 1,c 2])
      (addr [0,1,3,4] [p.b,p.t,p.i.val*h+a/d,a%d]) = _
    simp [readAt, flatten, inside, addr, Coord.put, Coord.set, e, ext, List.getD,
      flat_addr _ _ _ hd, pack_lt p.i.isLt ha,Kernel.form,Template.value,x,slice,index,
      Kernel.shape,Kernel.layout]
  · change a < h*d at ha
    let c := addr [0,1,2] [p.b,p.t,p.i.val*(h*d)+a]
    change 0 + (0 + boxSum e [3,4]
      (sendAt [0,1,2] (flatten e) (fun z => X.dy [z 0,z 1,z 3,z 4]) c) c) = _
    rw [zero_add, zero_add,boxSum_cons]
    let j := p.i.val*h+a/d
    have hj : j < p.rows*h := pack_lt p.i.isLt ((Nat.div_lt_iff_lt_mul hd).mpr ha)
    have hc := Nat.mod_lt a hd
    rw [sum_eq_single j]
    · rw [boxSum_cons,sum_eq_single (a%d)]
      · simp [sendAt, flatten, inside, c,addr,Coord.put,Coord.set,e,ext,List.getD,j,
          flat_addr _ _ _ hd,pack_lt p.i.isLt ha,Kernel.form,Template.value,u,slice,index,
          Kernel.shape,Kernel.layout]
      · intro k hk hne
        have hn : j*d+k ≠ p.i.val*(h*d)+a := by
          rw [← flat_addr _ _ _ hd]
          exact fun eq => hne (Nat.add_left_cancel eq)
        simp [sendAt,flatten,inside,c,addr,Coord.put,Coord.set,e,ext,List.getD]
        split_ifs <;> simp [Coord.set,hn]
      · exact fun hn => (hn (mem_range.mpr hc)).elim
    · intro l hl hn
      rw [boxSum_cons]
      apply sum_eq_zero
      intro k hk
      have hk' : k < d := mem_range.mp hk
      have hne : l*d+k ≠ p.i.val*(h*d)+a := by
        intro heq
        rw [← flat_addr _ _ _ hd] at heq
        exact hn (div_addr hd l ⟨k,hk'⟩ |>.symm.trans ((congrArg (· /d) heq).trans
          (div_addr hd j ⟨_,hc⟩)))
      simp [sendAt,flatten,inside,c,addr,Coord.put,Coord.set,e,ext,List.getD]
      split_ifs <;> simp [Coord.set,hne]
    · exact fun hn => (hn (mem_range.mpr hj)).elim
  · exact False.elim (Nat.not_lt_zero _ ha)

theorem join_view (h : ℕ) (hd : 0 < d) :
    Agrees p X (.join h d) name he τ := by
  let e := ext p (.join h d)
  rintro (_|(_|_)) a ha
  · change a < h*d at ha
    have hj := pack_lt p.i.isLt ((Nat.div_lt_iff_lt_mul hd).mpr ha)
    change readAt (unflatten e) (fun c => X.input 0 [c 0,c 1,c 2,c 3])
      (addr [0,1,4] [p.b,p.t,p.i.val*(h*d)+a]) = _
    simp [readAt,unflatten,inside,addr,Coord.put,Coord.set,e,ext,List.getD,← Nat.mul_assoc,
      div_add hd, Nat.mod_lt _ hd,hj,Kernel.form,Template.value,x,slice,index,
      Kernel.shape,Kernel.layout]
  · change a < h*d at ha
    let c := addr [0,1,2,3] [p.b,p.t,p.i.val*h+a/d,a%d]
    change 0 + (0 + boxSum e [4]
      (sendAt [0,1,2,3] (unflatten e) (fun z => X.dy [z 0,z 1,z 4]) c) c) = _
    rw [zero_add,zero_add,boxSum_cons]
    let j := p.i.val*(h*d)+a
    rw [sum_eq_single j]
    · have hj := pack_lt p.i.isLt ((Nat.div_lt_iff_lt_mul hd).mpr ha)
      simp [sendAt,unflatten,inside,c,addr,Coord.put,Coord.set,e,ext,List.getD,j,
        ← Nat.mul_assoc, div_add hd, Nat.mod_lt _ hd,hj,Kernel.form,
        Template.value,u,slice,index,Kernel.shape,Kernel.layout]
    · intro l hl hn
      have ne : ¬ (l/d = p.i.val*h+a/d ∧ l%d = a%d) := by
        rw [unpack_eq (Nat.mod_lt _ hd),flat_addr _ _ _ hd]
        exact hn
      simp [sendAt,unflatten,inside,c,addr,Coord.put,Coord.set,e,ext,List.getD]
      split_ifs <;> simp [Coord.set,ne]
    · exact fun hn => (hn (mem_range.mpr (pack_lt p.i.isLt ha))).elim
  · exact False.elim (Nat.not_lt_zero _ ha)

/-- Reverse of the second move: one expanded head (i,r) reads the
    specified (i,r) in the broadcast panel. -/
private lemma repeat_send (h : ℕ) (hg : 0 < g) {j c r : ℕ} (hj : j < p.rows*h)
    (hc : c < d) (hr : r < g) (w : Coord) (w0 : w 0 = p.b) (w1 : w 1 = p.t)
    (w2 : w 2 = j) (w3 : w 3 = c) (w4 : w 4 = r) :
    let e := ext p (.expand h d g)
    boxSum e [5] (sendAt [0,1,2,4,3] (repeatAt e) (fun z => X.dy [z 0,z 1,z 5,z 3]) w) w =
      X.dy [p.b,p.t,j*g+r,c] := by
  intro e
  rw [boxSum_cons,sum_eq_single (j*g+r)]
  · simp [sendAt,repeatAt,inside,Coord.set,e,ext,List.getD,w0,w1,w2,w3,w4,
      div_add hg,Nat.div_eq_of_lt hr,Nat.mod_eq_of_lt hr,hj,hc,hr]
  · intro l hl hn
    have hl' : l < p.rows*h*g := by rw [Nat.mul_assoc]; exact mem_range.mp hl
    have h1 := (Nat.div_lt_iff_lt_mul hg).mpr hl'
    have h2 := Nat.mod_lt l hg
    have ne := mt (unpack_eq (j := l) (i := j) hr).mp hn
    simp [sendAt,repeatAt,inside,Coord.set,e,ext,List.getD,w0,w1,w2,w3,w4,h1,h2,hc,ne]
  · intro hn
    apply False.elim ∘ hn
    exact mem_range.mpr (by change j*g+r < p.rows*(h*g); rw [← Nat.mul_assoc]; exact pack_lt hj hr)

theorem expand_view (h : ℕ) (hd : 0 < d) (hg : 0 < g) :
    Agrees p X (.expand h d g) name he τ := by
  let e := ext p (.expand h d g)
  rintro (_|(_|_)) a ha
  · change a < h*g*d at ha
    have hj := pack_lt p.i.isLt ((Nat.div_lt_iff_lt_mul hg).mpr ((Nat.div_lt_iff_lt_mul hd).mpr ha))
    have hc := Nat.mod_lt a hd
    change readAt (repeatAt e) (readAt (inside e [0,1,2,3])
      (fun z => X.input 0 [z 0,z 1,z 2,z 3])) (addr [0,1,5,3] [p.b,p.t,p.i.val*(h*g)+a/d,a%d]) = _
    simp [readAt,repeatAt,inside,addr,Coord.put,Coord.set,e,ext,List.getD,← Nat.mul_assoc,
      div_add hg, Nat.mod_lt _ hg,hj,hc,Kernel.form,Template.value,x,slice,index,
      Kernel.shape,Kernel.layout,div_add hd,Nat.div_eq_of_lt hc]
  · change a < h*d at ha
    let j := p.i.val*h+a/d
    have hj : j < p.rows*h := pack_lt p.i.isLt ((Nat.div_lt_iff_lt_mul hd).mpr ha)
    have hc := Nat.mod_lt a hd
    let w := addr [0,1,2,3] [p.b,p.t,j,a%d]
    let dr := fun l => 0 + boxSum e [5] (sendAt [0,1,2,4,3] (repeatAt e)
      (fun z => X.dy [z 0,z 1,z 5,z 3]) l) l
    change 0 + (0 + boxSum e [4] (sendAt [0,1,2,3] (inside e [0,1,2,3]) dr w) w) = _
    rw [zero_add,zero_add,boxSum_cons,← Fin.sum_univ_eq_sum_range]
    change (∑ r : Fin g, sendAt _ _ _ _ _) = _
    simp only [Kernel.form,Template.value,Option.isSome_some,↓reduceIte,val_total,u,val_vec]
    apply Finset.sum_congr rfl
    intro r _
    have hl : inside e [0,1,2,3] (w.set 4 r.val) = some (w.set 4 r.val) := by
      simp [inside,e,ext,List.getD,w,addr,Coord.put,Coord.set,hj,hc]
    rw [sendAt,hl]
    change (if [p.b.val,p.t.val,j,a%d] = [p.b.val,p.t.val,j,a%d] then dr (w.set 4 r.val) else 0) = _
    rw [ite_eq_left rfl]
    unfold dr
    rw [zero_add, repeat_send p X h hg hj hc r.isLt _ rfl rfl rfl rfl rfl]
    simp [slice,index,Kernel.shape,Kernel.layout,j,div_add hd,Nat.div_eq_of_lt hc]
    rw [Nat.add_mul, Nat.mul_assoc,Nat.add_assoc]
  · exact False.elim (Nat.not_lt_zero _ ha)

end TensorEngine.Core.AdamCompile.Link
