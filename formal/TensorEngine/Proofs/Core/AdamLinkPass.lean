/- A full tensor for every local call, including all other batch and
   growing indices. Under the plan's layout, each projected slice reads
   exactly its input/cotangent panel. -/
import TensorEngine.Proofs.Core.AdamLinkTemplate
import TensorEngine.Proofs.Core.AdamLinkRect

noncomputable section

namespace TensorEngine.Core.AdamCompile

open Programs AdamNet Link

namespace Linked

variable {axis : String} (b : Linked axis) {n : ℕ}

def size (i : b.plan.Key) (e : Option Bool) :=
  match e with
  | none => b.plan.width i
  | some g => b.plan.fan i g

lemma size_le (i : b.plan.Key) (e : Option Bool) : b.size i e ≤ b.plan.cap := by
  cases e with
  | none => exact Plan.outBound i
  | some g => exact Plan.inBound i g

lemma batchSize : b.plan.run.ids.size / b.plan.run.seq * b.plan.run.seq = b.plan.run.ids.size :=
  Nat.div_mul_cancel (Nat.dvd_of_mod_eq_zero b.batch.2)

def point (x : b.plan.Pos) (i : Fin n) : At b.plan.run.seq :=
  ⟨_,n,⟨x.val / b.plan.run.seq, (Nat.div_lt_iff_lt_mul b.batch.1).mpr
    (by rw [b.batchSize]; exact x.isLt)⟩,i,b.time x⟩

/-- All rows at the same stage, before evaluation of this local call. -/
abbrev Panels (b : Linked axis) (n : ℕ) := Fin n → Option Bool → b.plan.Panel

def full (k : Kernel) (V : b.Panels n) (e : Option Bool) (xs : List ℕ) : ℝ :=
  let (i,a) := decode (k.shape e) xs
  let t := xs.getD 0 0 * b.plan.run.seq + xs.getD 1 0
  if hi : i < n then
    if ht : t < b.plan.run.ids.size then
      if ha : a < b.plan.cap then V ⟨_,hi⟩ e ⟨_,ht⟩ ⟨_,ha⟩ else 0
    else 0
  else 0

def tensor (k : Kernel) (V : b.Panels n) : Data :=
  ⟨fun l => b.full k V (some (l != 0)), b.full k V none⟩

private lemma load_eq (k : Kernel) (V : b.Panels n) (x : b.plan.Pos) (i : Fin n)
    (e : Option Bool) (t a : ℕ) (ha : a < (k.shape e).channels b.plan.run.seq)
    (hs : ∀ v, k.shape e ≠ .fixed v) :
    pick (b.point x i) (b.tensor k V) k (e,t,a) = b.load x (V i) (e,t,a) := by
  let p := b.point x i
  have h : b.full k V e (index p (k.shape e) t a) = b.load x (V i) (e,t,a) := by
    unfold full
    rw [unindex p ha hs]
    cases he : k.shape e with
    | fixed v => exact (hs v he).elim
    | _ => simp [load,index,List.getD,p,point,i.isLt]
  rcases e with _|(_|_) <;> exact h

lemma rows (i : b.plan.Key) {s : String} (hi : (b.plan.layer i).op = .head s)
    (V : b.Panels n) (x : b.plan.Pos) (j : Fin n) :
    let k := (b.matched i hi).kernel
    Slice (b.point x j) (b.tensor k V) k (b.load x (V j)) := by
  intro k e t a ht ha
  have P := (b.matched i hi).program
  have hs : ∀ v, k.shape e ≠ .fixed v := by
    have H : ∃ ls, fits k (k.shape e) ls := by
      cases e with
      | none => exact ⟨_,P.output⟩
      | some g =>
        obtain ⟨m,hm,ls,h⟩ := P.slots g (by
          change k.shape (some g) ≠ _
          intro eq
          rw [eq] at ha
          exact Nat.not_lt_zero _ ha)
        exact ⟨ls,P.fitsInput hm h⟩
    obtain ⟨ls,hl⟩ := H
    intro v hv
    rw [hv] at hl
    unfold fits at hl
    split at hl <;> contradiction
  rw [← b.load_eq k V x j e t a ha hs]
  exact pick_ok _ _ _ e t a ht ha

end Linked
end TensorEngine.Core.AdamCompile
