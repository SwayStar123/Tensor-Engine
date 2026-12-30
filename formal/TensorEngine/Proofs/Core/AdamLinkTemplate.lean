/- One template per *port*, not one for the entire attention block. A
   variable is a (source or cotangent, within-example time, channel)
   triple. Score columns are key-major, as in the actual vt. -/
import TensorEngine.Core.AdamLink
import TensorEngine.Proofs.Core.AdamCompile
import TensorEngine.Proofs.LocalHead.Ports

noncomputable section

namespace TensorEngine.Core.AdamCompile.Link

open Programs AdamNet LocalHead

abbrev Slot := Option Bool × ℕ × ℕ
abbrev Local := Template Slot

def x (t a : ℕ) : Local := vec (some false,t,a)
def y (t a : ℕ) : Local := vec (some true,t,a)
def u (t a : ℕ) : Local := vec (none,t,a)

variable {S : ℕ} {ε : ℝ}

/-- The two axes of a panel are time and channel. For forward repeat
    drop the copy number; its transpose sums the consecutive copies. -/
def Kernel.form (k : Kernel) (he : 0 < ε) (τ : ℝ) (e : Option Bool)
    (t : Fin S) (a : ℕ) : Local :=
  match k with
  | .split .. | .join .. => if e.isSome then u t a else x t a
  | .norm _ d =>
    if hc : a % d < d then
      let atHead := fun (f : ℕ → ℕ → Local) (j : Fin d) => f t (a/d*d+j)
      let c : Fin d := ⟨_,hc⟩
      if e.isSome then rmsBack he (atHead u) (atHead x) c else rms he (atHead x) c
    else const 0
  | .turn _ m scale base =>
    if hc : a % (m+m) < m+m then
      rotate (Ops.ropeInvFreq (base : ℝ) m) scale e.isSome t
        (fun j => (if e.isSome then u else x) t (a/(m+m)*(m+m)+j)) ⟨_,hc⟩
    else const 0
  | .expand _ d g =>
    if e.isSome then
      total fun j : Fin g => u t ((a/d*g+j)*d+a%d)
    else x t (a/d/g*d+a%d)
  | .score h d =>
    match e with
    | none => (total fun j : Fin d =>
        x t (a%h*d+j) * y (a/h) (a%h*d+j)) * const τ
    | some false => total fun j : Fin S => u t (j*h+a/d) * const τ * y j a
    | some true => total fun j : Fin S => u j (t*h+a/d) * const τ * x j a
  | .causal h =>
    if hj : a/h < S then
      let rowAt := fun (f : ℕ → ℕ → Local) (j : Fin S) => f t (j*h+a%h)
      if e.isSome then softBack t (rowAt x) (rowAt u) ⟨_,hj⟩
      else softmax t (rowAt x) ⟨_,hj⟩
    else const 0
  | .attend h d =>
    match e with
    | none => total fun j : Fin S => x t (j*h+a/d) * y j a
    | some false => total fun j : Fin d => u t (a%h*d+j) * y (a/h) (a%h*d+j)
    | some true => total fun j : Fin S => u j a * x j (t*h+a/d)

def Kernel.template (k : Kernel) (he : 0 < ε) (τ : ℝ) (e : Option Bool)
    (t : Fin S) (a : ℕ) : Local :=
  if a < (k.shape e).channels S then k.form he τ e t a else const 0

end Link

open Programs AdamNet LocalHead

namespace Linked

variable {axis : String} (b : Linked axis)

def matched (i : b.plan.Key) {s : String} (hi : (b.plan.layer i).op = .head s) :
    Link.Match axis (b.plan.layer i).toSite (b.plan.layer i).floor :=
  let l := b.plan.layer i
  (Link.resolve axis l.toSite l.floor).get (by
    have h := List.find?_eq_none.mp b.linked i (by simp)
    change ¬ (!Link.resolved axis l && (headKind l).isSome) = true at h
    apply Option.isSome_iff_ne_none.mpr
    simpa [l,Link.resolved,headKind,hi] using h)

variable (τ : b.plan.Key → ℝ)

theorem floorPos (i : b.plan.Key) : 0 < ((b.plan.layer i).floor : ℝ) := by
  have h := b.plan.checked
  simp only [ready, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true] at h
  exact_mod_cast (h.2 i (by simp)).1.1.2

def time (t : b.plan.Pos) : Fin b.plan.run.seq := ⟨_, Nat.mod_lt t.val b.batch.1⟩

def row (i : b.plan.Key) {s : String} (hi : (b.plan.layer i).op = .head s)
    (e : Option Bool) (t : b.plan.Pos) (a : b.plan.Col) :=
  (b.matched i hi).kernel.template (b.floorPos i) (τ i) e (b.time t) a

/-- Turn the formal relative address into a batch-major address. In particular
    key zero is not necessarily token zero. Outside the panel read zero. -/
def load {α : Type} [Zero α] (t : b.plan.Pos) (v : Option Bool → b.plan.Pos → b.plan.Col → α)
    (z : Link.Slot) : α :=
  let r := t.val / b.plan.run.seq * b.plan.run.seq + z.2.1
  if hr : r < b.plan.run.ids.size then
    if hc : z.2.2 < b.plan.cap then v z.1 ⟨r,hr⟩ ⟨_,hc⟩ else 0
  else 0

variable {b}

private def actual {r : ℕ} (q : b.plan.Port r) (s : Link.Slot) : b.plan.E r :=
  let v := fun (e : Option Bool) => match e with
    | none => q.incoming
    | some g => q.input g
  letI : Zero (b.plan.E r) := ⟨.lit 0⟩
  b.load q.pos v s

private lemma substitution {r : ℕ} (q : b.plan.Port r) (s : Link.Slot)
    (U M : b.plan.Tag → ℝ) (W : b.plan.Tile → ℝ) :
    (actual (b := b) q s).lower.eval U M W =
      b.load q.pos (fun e => match e with
        | none => fun t a => (q.incoming t a).lower.eval U M W
        | some g => fun t a => (q.input g t a).lower.eval U M W) s := by
  unfold actual load
  dsimp only
  split
  · split
    · cases s.1 <;> rfl
    · simp [Plan.E.lower,RE.eval]
  · simp [Plan.E.lower,RE.eval]

variable (b)

/-- No unspecified panel implementation, no assumed regularity or locality. -/
def library : b.plan.Library where
  value := fun i _ hi e v d t a => (b.row τ i hi e t a).value
    (b.load t fun j => match j with | none => d | some g => v g)
  emit := fun q => (b.row τ q.site q.bound q.edge q.pos q.channel).emit
    fun s => (actual (b := b) q s).lower
  reads := fun q => (Template.link _ (fun s => (actual (b := b) q s).reads)
    (fun s => (actual (b := b) q s).poly)).1
  poly := fun q => (Template.link _ (fun s => (actual (b := b) q s).reads)
    (fun s => (actual (b := b) q s).poly)).2.1
  eval := fun q U M W => by
    rw [(Template.link _ (fun s => (actual (b := b) q s).reads)
      (fun s => (actual (b := b) q s).poly)).2.2 U M W]
    apply congrArg
    funext s
    exact substitution q s U M W

theorem regular : (Plan.net (b.library τ)).WF ∧ (Plan.net (b.library τ)).Poly :=
  ⟨Plan.wf _, Plan.poly _⟩

end Linked
end TensorEngine.Core.AdamCompile
