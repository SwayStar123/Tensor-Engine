/- The checked masked SSA. Suppressing exp on holes permits *any* finite
   detached shift, including when all unmasked scores are negative. -/
import TensorEngine.Proofs.Core.AdamLinkEval
import TensorEngine.Proofs.Core.NetsorTermFwd

noncomputable section

namespace TensorEngine.Core.AdamCompile.Link

open Term Programs.AdamNet.LocalHead

namespace Mask

variable {S : ℕ} (q : Fin S) (v w : ℕ → ℝ)

def test (j : ℕ) := nonzero (ofRat (α := ℝ) (ofBool ((↑j : ℤ) ≤ ↑q.val)))
def masked (j : ℕ) := if test q j then v j else 0
def shift := ((List.range S).map (masked q v)).foldl max (masked q v 0)
def weight (j : ℕ) := if test q j then Real.exp (masked q v j - shift q v) else 0
def den := (List.range S).foldl (fun s j => s + weight q v j) 0

/-- The extra contribution to node 3 through max is identically zero:
    stop sends no cotangent. Do not assume a unique winner. -/
def reverse (j : ℕ) : ℝ :=
  let Z := den q v
  let dZ := 0 + (List.range S).foldl (fun s l => s + w l * (-(weight q v l / Z) / Z)) 0
  let ds := 0 + w j * (1/Z) + dZ
  let de := 0 + (if test q j then ds else 0) * Real.exp (masked q v j - shift q v)
  let won := fun l => if masked q v l < shift q v then (0 : ℝ) else 1
  let ties := (List.range S).foldl (fun s l => s + won l) 0
  0 + (0 + (0 + de * 1 + 0 / ties * won j) * (if test q j then 1 else 0))

private lemma test_iff (j : Fin S) : test q j.val = true ↔ j ≤ q := by
  simp [test,nonzero_iff,Netsor.ofRat_real,ofBool]

theorem forward (j : Fin S) : weight q v j / den q v = Ops.causalSoftmaxRow q (fun k => v k) j := by
  let f := fun l : Fin S => if l ≤ q then Real.exp (v l) else 0
  have hw (l : Fin S) : weight q v l = f l * Real.exp (-shift q v) := by
    simp only [weight,masked,test_iff,f]
    split <;> simp [sub_eq_add_neg,Real.exp_add]
  rw [den,oneSum,hw,Ops.causalSoftmaxRow_eq]
  simp_rw [hw]
  rw [← Finset.sum_mul,mul_div_mul_right _ _ (Real.exp_pos _).ne']
  unfold f
  split_ifs <;> simp

theorem backward (j : Fin S) :
    reverse q v w j = Ops.causalSoftmaxBackRow q (fun k => v k) (fun k => w k) j := by
  rw [Ops.causalSoftmaxBackRow_apply]
  simp_rw [← forward q v]
  have sum :
      (List.range S).foldl (fun s l => s + w l * (-(weight q v l / den q v) / den q v)) 0 =
      -(∑ l : Fin S, w l * (weight q v l / den q v)) / den q v := by
    rw [oneSum,← Finset.sum_neg_distrib,Finset.sum_div]
    exact Finset.sum_congr rfl fun _ _ => by ring
  simp only [reverse, sum, zero_div,zero_mul,zero_add,add_zero,mul_one]
  rw [weight]
  split <;> ring

end Mask

set_option maxHeartbeats 4500000 in
theorem causal {S : ℕ} (p : At S) (X : Data) (name : ℕ → String) {ε : ℝ} (he : 0 < ε) (τ : ℝ)
    {h : ℕ} (hh : 0 < h) : Agrees p X (.causal h) name he τ := by
  rintro (_|(_|_)) a ha
  · have hj : a/h < S := (Nat.div_lt_iff_lt_mul hh).mpr ha
    let v := fun j => X.input 0 [p.b,p.t,j,p.i.val*h+a%h]
    refine Eq.trans (Mask.forward p.t v ⟨_,hj⟩) ?_
    simp [Kernel.form,Template.value,hj,x,slice,Kernel.shape,Kernel.layout,index,
      (show ∀ l, (l*h+a%h)/h = l from fun l => div_addr hh l ⟨_,Nat.mod_lt _ hh⟩),v]
  · have hj : a/h < S := (Nat.div_lt_iff_lt_mul hh).mpr ha
    let v := fun j => X.input 0 [p.b,p.t,j,p.i.val*h+a%h]
    let w := fun j => X.dy [p.b,p.t,j,p.i.val*h+a%h]
    refine Eq.trans (Mask.backward p.t v w ⟨_,hj⟩) ?_
    simp [Kernel.form,Template.value,hj,x,u,slice,Kernel.shape,Kernel.layout,index,
      (show ∀ l, (l*h+a%h)/h = l from fun l => div_addr hh l ⟨_,Nat.mod_lt _ hh⟩),v,w]
  · exact False.elim (Nat.not_lt_zero _ ha)

end TensorEngine.Core.AdamCompile.Link
