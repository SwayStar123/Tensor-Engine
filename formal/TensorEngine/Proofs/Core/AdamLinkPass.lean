/- A full tensor for every local call, including all other batch and
   growing indices. Under the plan's layout, each projected slice reads
   exactly its input/cotangent panel. -/
import TensorEngine.Proofs.Core.AdamLinkLocal
import TensorEngine.Proofs.Core.AdamLinkRect

noncomputable section

namespace TensorEngine.Core.AdamCompile

open Programs AdamNet Link

namespace Link

def decode (s : Shape) (xs : List ℕ) : ℕ × ℕ :=
  match s,xs with
  | .stream d, [_,_,a] => (a/d,a%d)
  | .heads h d, [_,_,j,c] => (j/h,j%h*d+c)
  | .scores h, [_,_,k,j] => (j/h,k*h+j%h)
  | _, _ => (0,0)

lemma unindex {S : ℕ} (p : At S) {s : Shape} {a : ℕ} (ha : a < s.channels S)
    (hs : ∀ v, s ≠ .fixed v) (t : ℕ) :
    decode s (index p s t a) = (p.i.val,a) := by
  cases s with
  | fixed v => exact (hs v rfl).elim
  | stream d =>
    change a < d at ha
    exact Prod.ext (div_addr (by omega) _ ⟨_,ha⟩) (mod_addr _ ⟨_,ha⟩)
  | heads h d =>
    change a < h*d at ha
    have hh := Nat.pos_of_mul_pos_right (Nat.zero_lt_of_lt ha)
    have hd := Nat.pos_of_mul_pos_left (Nat.zero_lt_of_lt ha)
    let j : Fin h := ⟨a/d,(Nat.div_lt_iff_lt_mul hd).mpr ha⟩
    change ((p.i.val*h+j.val)/h,(p.i.val*h+j.val)%h*d+a%d) = _
    rw [div_addr hh _ j,mod_addr _ j,Nat.mul_comm j.val,Nat.div_add_mod]
  | scores h =>
    change a < S*h at ha
    have hh := Nat.pos_of_mul_pos_left (Nat.zero_lt_of_lt ha)
    let j : Fin h := ⟨_,Nat.mod_lt a hh⟩
    change ((p.i.val*h+j.val)/h,a/h*h+(p.i.val*h+j.val)%h) = _
    rw [div_addr hh _ j,mod_addr _ j,Nat.mul_comm (a/h),Nat.div_add_mod]

end Link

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
    slice (b.point x i) (b.tensor k V) k (e,t,a) = b.load x (V i) (e,t,a) := by
  let p := b.point x i
  have h : b.full k V e (index p (k.shape e) t a) = b.load x (V i) (e,t,a) := by
    unfold full
    rw [unindex p ha hs]
    cases he : k.shape e with
    | fixed v => exact (hs v he).elim
    | _ => simp [load,index,List.getD,p,point,i.isLt]
  rcases e with _|(_|_) <;> exact h

theorem valid (i : b.plan.Key) {s : String} (hi : (b.plan.layer i).op = .head s) :
    (b.matched i hi).kernel.valid := by
  have h := (b.matched i hi).ok
  simp only [safe, Bool.and_eq_true] at h
  exact h.1.1.1.1.1.1

private lemma not_fixed {S c : ℕ} (k : Kernel) {f : Option Bool}
    (hc : c < (k.shape f).channels S) : ∀ v, k.shape f ≠ .fixed v := by
  intro v hv
  cases k <;> rcases f with _|(_|_) <;>
    simp [Kernel.shape,Kernel.layout,Shape.channels] at hc hv

theorem row_eq (i : b.plan.Key) {s : String} (hi : (b.plan.layer i).op = .head s)
    (τ : b.plan.Key → ℝ) (x : b.plan.Pos) (a : b.plan.Col) (j : Fin n)
    (e : Option Bool) (V : b.Panels n)
    (ha : a.val < ((b.matched i hi).kernel.shape e).channels b.plan.run.seq) :
    let k := (b.matched i hi).kernel
    (b.library τ).value i s hi e (fun g => V j (some g)) (V j none) x a =
      (k.form (b.floorPos i) (τ i) e (b.time x) a).value (slice (b.point x j) (b.tensor k V) k) := by
  intro k
  have ve : (fun l : Option Bool => match l with
      | none => V j none | some g => V j (some g)) = V j := by funext l; cases l <;> rfl
  change (k.template (b.floorPos i) (τ i) e (b.time x) a).value
    (b.load x (fun l => match l with | none => V j none | some g => V j (some g))) = _
  rw [ve,Kernel.template,ite_eq_left ha]
  refine k.locality (b.valid i hi) _ _ _ _ _ ha fun f t c _ hc => (b.load_eq k V x j f t c hc ?_).symm
  exact not_fixed k hc

end Linked
end TensorEngine.Core.AdamCompile
