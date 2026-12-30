/- The two different rolls in the valued rotary term. One tiles the
   frequencies; one swaps the two halves. Only the latter reaches an input. -/
import TensorEngine.Proofs.Core.AdamLinkEval
import TensorEngine.Proofs.Core.NetsorTermFwd

noncomputable section

namespace TensorEngine.Core.AdamCompile.Link

open Term Programs.AdamNet.LocalHead

namespace Turn

def other (m j : ℕ) := if j < m then m+j else j-m

private lemma swap {m j : ℕ} (hj : j < m+m) :
    other m j < m+m ∧ other m (other m j) = j := by
  unfold other
  split_ifs <;> omega

def half (m : ℕ) := Int.fdiv (m+m : ℕ) 2

private lemma half_eq (m : ℕ) : half m = (m : ℤ) := by
  rw [half,Int.fdiv_eq_ediv_of_nonneg _ (by decide)]
  omega

def pull (E : ℕ → ℕ) (c : Coord) :=
  ((natOf? ((↑(c 3) - Int.fdiv (E 3) 2).fmod (E 3))).map ([·])).bind fun xs =>
    if [0,1,2,3].all fun l => c.put [3] xs l < E l then some (c.put [3] xs) else none

private lemma pull_eq {E : ℕ → ℕ} {m : ℕ} {c : Coord}
    (h : E 3 = m+m) (hb : c 0 < E 0) (ht : c 1 < E 1) (hi : c 2 < E 2) (hj : c 3 < m+m) :
    pull E c = some (c.set 3 (other m (c 3))) := by
  have he : (↑(c 3) - Int.fdiv (E 3) 2).fmod (E 3) = (other m (c 3) : ℤ) := by
    rw [h,Int.fmod_eq_emod_of_nonneg _ (by omega)]
    change (↑(c 3) - half m) % ↑(m + m) = _
    rw [half_eq]
    unfold other
    split
    · rw [← Int.add_emod_right,Int.emod_eq_of_lt] <;> omega
    · rw [Int.emod_eq_of_lt] <;> omega
  unfold pull
  rw [he]
  simp [natOf?,Coord.put,Coord.set,h,hb,ht,hi,(swap hj).1]

def angle (m : ℕ) (s b : ℚ) (c : Coord) :=
  let loc := fun z : Coord =>
    ((natOf? ((↑(z 3) - (0 : ℤ)).fmod m)).map ([·])).bind fun xs =>
      if [4].all fun l => (z.put [4] xs) l < m then some (z.put [4] xs) else none
  let v := fun z : Coord => (ofRat b : ℝ) ^ (-(ofRat (z 4 : ℤ) : ℝ) / ofRat (m : ℤ))
  (ofRat (c 1 : ℤ) : ℝ) * ofRat s * readAt loc v c

def phase (m : ℕ) (s b : ℚ) (t j : ℕ) : ℝ :=
  let v := fun i : ℕ => (ofRat b : ℝ) ^ (-(ofRat (i : ℤ) : ℝ) / ofRat (m : ℤ))
  let a := ((natOf? ((↑j - (0 : ℤ)).fmod m)).map ([·])).bind fun xs =>
    if [4].all fun l => (Coord.put (fun _ => 0) [4] xs) l < m then some (xs.headD 0) else none
  (ofRat (t : ℤ) : ℝ) * ofRat s * (match a with | none => 0 | some i => v i)

private lemma angle_eq (m : ℕ) (s b : ℚ) (c : Coord) :
    angle m s b c = phase m s b (c 1) (c 3) := by
  simp only [angle,phase,readAt]
  cases natOf? ((↑(c 3) - (0 : ℤ)).fmod m) <;> simp [Coord.put,Coord.set]
  rename_i v
  by_cases hv : v < m <;> simp [hv,Coord.set]

def factor (m : ℕ) (s b : ℚ) (z : Coord) :=
  let f := Real.sin (angle m s b z)
  if nonzero (ofRat (α := ℝ) (ofBool ((↑(z 3) : ℤ) < half m))) then -f else f

def cross (m : ℕ) (s b : ℚ) (t j : ℕ) :=
  let z := Real.sin (phase m s b t j)
  if nonzero (ofRat (α := ℝ) (ofBool ((↑j : ℤ) < half m))) then -z else z

private lemma factor_eq (m : ℕ) (s b : ℚ) (c : Coord) :
    factor m s b c = cross m s b (c 1) (c 3) := by rw [factor,angle_eq]; rfl

private lemma phase_eq {m : ℕ} (s b : ℚ) (t j : ℕ) (i : Fin m) (hj : j%m = i.val) :
    phase m s b t j = Ops.ropeFreqAngle (Ops.ropeInvFreq (b : ℝ) m) s t i := by
  have h : (↑j - (0 : ℤ)).fmod m = (i.val : ℤ) := by
    rw [sub_zero,Int.fmod_eq_emod_of_nonneg _ (by omega),← Int.natCast_emod,hj]
  unfold phase
  rw [h]
  simp [natOf?,Coord.put,Coord.set,i.isLt,Netsor.ofRat_real,Ops.ropeFreqAngle,Ops.ropeInvFreq]
  left
  congr 1
  have hm := Fin.pos i
  field_simp
  ring

private lemma cross_eq (m : ℕ) (s b : ℚ) (t j : ℕ) :
    cross m s b t j = if j < m then -Real.sin (phase m s b t j) else Real.sin (phase m s b t j) := by
  simp [cross,nonzero_iff,Netsor.ofRat_real,ofBool,half_eq]

private lemma rotate_eq {m : ℕ} (s b : ℚ) (t : ℕ) (v : ℕ → ℝ) (c : Fin (m+m)) (inv : Bool) :
    let j := c.val
    let l := other m j
    v j * Real.cos (phase m s b t j) + v l * cross m s b t (if inv then l else j) =
    Ops.ropeFreq (Ops.ropeInvFreq (b : ℝ) m) s inv t (fun k => v k) c := by
  refine Fin.addCases (fun i => ?_) (fun i => ?_) c
  · have h := i.isLt
    simp only [Ops.ropeFreq_left,Fin.val_castAdd]
    cases inv <;>
      simp [Ops.ropeTurn,other,cross_eq,h,phase_eq s b t _ i (Nat.mod_eq_of_lt h),
        phase_eq s b t (m+i.val) i (by simp [Nat.mod_eq_of_lt h]), -mul_eq_mul_right_iff] <;> ring_nf
  · have h := i.isLt
    simp only [Ops.ropeFreq_right,Fin.val_natAdd]
    cases inv <;>
      simp [Ops.ropeTurn,other,cross_eq,h,phase_eq s b t _ i (Nat.mod_eq_of_lt h),
        phase_eq s b t (m+i.val) i (by simp [Nat.mod_eq_of_lt h]), -mul_eq_mul_right_iff] <;> ring_nf

variable {S : ℕ} (p : At S) (X : Data) (h m : ℕ) (s b : ℚ) (a : ℕ)

def start := Coord.put (fun _ => 0) [0,1,2,3] [p.b,p.t,p.i.val*h+a/(m+m),a%(m+m)]

def direct (j : ℕ) := X.input 0 [p.b,p.t,p.i.val*h+a/(m+m),j]
def signal (j : ℕ) := X.dy [p.b,p.t,p.i.val*h+a/(m+m),j]

def scatter :=
  let e := ext p (.turn h m s b)
  let c := start p h m a
  let d := fun z : Coord => 0 + (0 + X.dy [z 0,z 1,z 2,z 3] * 1) * factor m s b z
  boxSum e [3] (sendAt [0,1,2,3] (pull e) d c) c

lemma scatter_eq (hm : 0 < m) (ha : a < h*(m+m)) :
    let k := other m (a%(m+m))
    scatter p X h m s b a = signal p X h m a k * cross m s b p.t k := by
  intro k
  let e := ext p (.turn h m s b)
  let c := start p h m a
  have hi := pack_lt p.i.isLt ((Nat.div_lt_iff_lt_mul (by omega : 0 < m+m)).mpr ha)
  have hc := Nat.mod_lt a (by omega : 0 < m+m)
  have hl (l : ℕ) (hl : l < m+m) : pull e (c.set 3 l) = some ((c.set 3 l).set 3 (other m l)) :=
    pull_eq (m := m) rfl p.b.isLt p.t.isLt hi hl
  change boxSum e [3] (sendAt _ _ _ c) c = _
  rw [boxSum_cons, Finset.sum_eq_single k]
  · have hi' : other m k = a%(m+m) := (swap hc).2
    rw [boxSum_nil,sendAt,hl k (swap hc).1]
    simp [c,start,Coord.put,Coord.set,hi',signal,factor_eq]
  · intro l hh hn
    have hh' : l < m+m := Finset.mem_range.mp hh
    have hne : other m l ≠ a%(m+m) := by
      intro hx
      exact hn ((swap hh').2.symm.trans (congrArg (other m) hx))
    rw [boxSum_nil,sendAt,hl l hh']
    simp [c,start,Coord.put,Coord.set,hne]
  · exact fun hn => (hn (Finset.mem_range.mpr (swap hc).1)).elim

def fwd :=
  let c := start p h m a
  direct p X h m a (c 3) * Real.cos (angle m s b c) +
    readAt (pull (ext p (.turn h m s b))) (fun z => X.input 0 [z 0,z 1,z 2,z 3]) c *
    factor m s b c

def bwd :=
  let c := start p h m a
  0 + (0 + scatter p X h m s b a + (0 + signal p X h m a (c 3) * 1) * Real.cos (angle m s b c))

def op (hm : 0 < m) (inv : Bool) :=
  Ops.ropeFreq (Ops.ropeInvFreq (b : ℝ) m) s inv p.t
    (fun j => (if inv then signal else direct) p X h m a j)
    ⟨_,Nat.mod_lt a (by omega : 0 < m+m)⟩

lemma forward (hm : 0 < m) (ha : a < h*(m+m)) :
    fwd p X h m s b a = op p X h m s b a hm false := by
  let c := start p h m a
  have hc := Nat.mod_lt a (by omega : 0 < m+m)
  have hi := pack_lt p.i.isLt ((Nat.div_lt_iff_lt_mul (by omega : 0 < m+m)).mpr ha)
  have hp := pull_eq (E := ext p (.turn h m s b)) (m := m) (c := c) rfl p.b.isLt p.t.isLt hi hc
  unfold fwd
  dsimp only
  rw [angle_eq,factor_eq,readAt,hp]
  exact rotate_eq s b p.t (direct p X h m a) ⟨_,hc⟩ false

lemma backward (hm : 0 < m) (ha : a < h*(m+m)) :
    bwd p X h m s b a = op p X h m s b a hm true := by
  simp only [bwd,angle_eq,zero_add,mul_one,scatter_eq p X h m s b a hm ha]
  rw [add_comm]
  exact rotate_eq s b p.t (signal p X h m a) ⟨_,Nat.mod_lt a (by omega)⟩ true

end Turn

set_option maxHeartbeats 6000000 in
set_option maxRecDepth 8000 in
theorem turn {S : ℕ} (p : At S) (X : Data) (name : ℕ → String) {ε : ℝ} (he : 0 < ε) (τ : ℝ)
    (h : ℕ) {m : ℕ} (hm : 0 < m) (s b : ℚ) :
    Agrees p X (.turn h m s b) name he τ := by
  have hd : 0 < m+m := by omega
  rintro (_|(_|_)) a ha
  · refine Eq.trans (Turn.forward p X h m s b a hm ha) ?_
    simp [Turn.op,Kernel.form,Template.value,x,slice,Kernel.shape,Kernel.layout,index,
      Nat.mod_lt a hd,div_addr hd,Nat.mod_eq_of_lt (Fin.isLt _),Turn.direct]
  · refine Eq.trans (Turn.backward p X h m s b a hm ha) ?_
    simp [Turn.op,Kernel.form,Template.value,u,slice,Kernel.shape,Kernel.layout,index,
      Nat.mod_lt a hd,div_addr hd,Nat.mod_eq_of_lt (Fin.isLt _),Turn.signal]
  · exact False.elim (Nat.not_lt_zero _ ha)

end TensorEngine.Core.AdamCompile.Link
