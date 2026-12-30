/- The actual contractions and both adjoints. Reduce the fixed SSA to a
   *single* remaining sum, then convert that fold to the PL template.
   In particular the key and value adjoints sum across query times. -/
import TensorEngine.Proofs.Core.AdamLinkEval

noncomputable section

namespace TensorEngine.Core.AdamCompile.Link

open Programs.AdamNet.LocalHead

variable {S : ℕ} (p : At S) (X : Data) (name : ℕ → String) {ε : ℝ} (he : 0 < ε) (τ : ℝ)
  {h d : ℕ}

set_option maxHeartbeats 1500000

private lemma key {a : ℕ} (hh : 0 < h) (hd : 0 < d) (ha : a < h*d) (j : ℕ) :
    (j*h+a/d)/h = j ∧ (j*h+a/d)%h = a/d :=
  let c : Fin h := ⟨_,(Nat.div_lt_iff_lt_mul hd).mpr ha⟩
  ⟨div_addr hh _ c, mod_addr _ c⟩

theorem score (hh : 0 < h) (hd : 0 < d) :
    Agrees p X (.score h d) name he τ := by
  rintro (_|(_|_)) a ha
  · let j := p.i.val*h+a%h
    change (List.range d).foldl (fun r c => r +
      (1 * X.input 0 [p.b,p.t,j,c] * X.input 1 [p.b,a/h,j,c])) 0 * τ = _
    rw [oneSum]
    simp [Kernel.form, Template.value, x, y, slice, Kernel.shape, Kernel.layout, index,
      div_addr hd, Nat.mod_eq_of_lt (Fin.isLt _), j]
  · let j := p.i.val*h+a/d
    change 0 + (0 + (List.range S).foldl (fun r t => r +
      (0 + X.dy [p.b,p.t,t,j] * τ) * (1 * X.input 1 [p.b,t,j,a%d])) 0) = _
    rw [oneSum]
    simp [Kernel.form, Template.value, u, y, slice, Kernel.shape, Kernel.layout, index,
      (key hh hd (a := a) ha _).1, (key hh hd (a := a) ha _).2, j]
  · let j := p.i.val*h+a/d
    change 0 + (0 + (List.range S).foldl (fun r t => r +
      (0 + X.dy [p.b,t,p.t,j] * τ) * (1 * X.input 0 [p.b,t,j,a%d])) 0) = _
    rw [oneSum]
    simp [Kernel.form, Template.value, u, x, slice, Kernel.shape, Kernel.layout, index,
      (key hh hd (a := a) ha _).1, (key hh hd (a := a) ha _).2, j]

theorem attend (hh : 0 < h) (hd : 0 < d) :
    Agrees p X (.attend h d) name he τ := by
  rintro (_|(_|_)) a ha
  · let j := p.i.val*h+a/d
    change (List.range S).foldl (fun r t => r +
      (1 * X.input 0 [p.b,p.t,t,j] * X.input 1 [p.b,t,j,a%d])) 0 = _
    rw [oneSum]
    simp [Kernel.form, Template.value, x, y, slice, Kernel.shape, Kernel.layout, index,
      (key hh hd (a := a) ha _).1, (key hh hd (a := a) ha _).2, j]
  · let j := p.i.val*h+a%h
    change 0 + (0 + (List.range d).foldl (fun r c => r +
      X.dy [p.b,p.t,j,c] * (1 * X.input 1 [p.b,a/h,j,c])) 0) = _
    rw [oneSum]
    simp [Kernel.form, Template.value, u, y, slice, Kernel.shape, Kernel.layout, index,
      div_addr hd, Nat.mod_eq_of_lt (Fin.isLt _), j]
  · let j := p.i.val*h+a/d
    change 0 + (0 + (List.range S).foldl (fun r t => r +
      X.dy [p.b,t,j,a%d] * (1 * X.input 0 [p.b,t,p.t,j])) 0) = _
    rw [oneSum]
    simp [Kernel.form, Template.value, u, x, slice, Kernel.shape, Kernel.layout, index,
      (key hh hd (a := a) ha _).1, (key hh hd (a := a) ha _).2, j]

end TensorEngine.Core.AdamCompile.Link
