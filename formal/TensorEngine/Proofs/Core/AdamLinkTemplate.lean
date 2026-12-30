/- Extract one LocalHead.Code per coordinate. Classical choice only
   projects the witnesses built by the rule induction. No port callback
   or assumption on realizable histories. -/
import TensorEngine.Proofs.Core.AdamLinkBridge
import TensorEngine.Proofs.Core.AdamCompile

noncomputable section
namespace TensorEngine.Core.AdamCompile
open Programs AdamNet LocalHead

namespace Link
variable {axis : String} {s : Site} {f : Floor} (m : Match axis s f)
  {ε : ℝ} (he : Uses f ε) (τ : ℝ) {S : ℕ}

def Match.template (e : Option Bool) (u : Fin S) (a : ℕ) : Local :=
  if ha : a < (m.kernel.shape e).channels S then
    (m.program.template he τ e u a ha).choose
  else const 0

/-- All full tensors and cotangents, all rows, either direction. -/
theorem Match.sound (p : At S) (X : Data) (V : Slot → ℝ) (hv : Slice p X m.kernel V)
    (e : Option Bool) (a : ℕ) (ha : a < (m.kernel.shape e).channels S) :
    Netsor.termOf s.g = some m.vt ∧
    (m.template he τ e p.t a).value V = run p X m.kernel ε τ m.vt e a := by
  refine ⟨m.source,?_⟩
  rw [Match.template,dite_eq_left ha]
  exact (m.program.template he τ e p.t a ha).choose_spec p X V rfl hv

end Link

namespace Linked

variable {axis : String} (b : Linked axis)

def matched (i : b.plan.Key) {s : String} (hi : (b.plan.layer i).op = .head s) :
    Link.Match axis (b.plan.layer i).toSite (b.plan.layer i).floor :=
  let l := b.plan.layer i
  (Link.resolve axis l.toSite l.floor).toOption.get (by
    have h := List.find?_eq_none.mp b.linked i (by simp)
    change ¬ (!Link.resolved axis l && (headKind l).isSome) = true at h
    apply Option.isSome_iff_ne_none.mpr
    simpa [l,Link.resolved,headKind,hi] using h)

variable (δ : b.plan.Floors) (τ : b.plan.Key → ℝ)

theorem uses (i : b.plan.Key) : Link.Uses (b.plan.layer i).floor (b.plan.floor δ i) := by
  refine ⟨b.plan.floor_pos δ i,?_⟩
  unfold Plan.floor
  cases (b.plan.layer i).floor <;> trivial

def time (t : b.plan.Pos) : Fin b.plan.run.seq := ⟨_, Nat.mod_lt t.val b.batch.1⟩

def row (i : b.plan.Key) {s : String} (hi : (b.plan.layer i).op = .head s)
    (e : Option Bool) (t : b.plan.Pos) (a : b.plan.Col) :=
  (b.matched i hi).template (b.uses δ i) (τ i) e (b.time t) a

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
    ((actual (b := b) q s).lower δ).eval U M W =
      b.load q.pos (fun e => match e with
        | none => fun t a => ((q.incoming t a).lower δ).eval U M W
        | some g => fun t a => ((q.input g t a).lower δ).eval U M W) s := by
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
  floors := δ
  value := fun i _ hi e v d t a => (b.row δ τ i hi e t a).value
    (b.load t fun j => match j with | none => d | some g => v g)
  emit := fun q => (b.row δ τ q.site q.bound q.edge q.pos q.channel).emit
    fun s => (actual (b := b) q s).lower δ
  reads := fun q => (Template.link _ (fun s => (actual (b := b) q s).reads δ)
    (fun s => (actual (b := b) q s).poly δ)).1
  poly := fun q => (Template.link _ (fun s => (actual (b := b) q s).reads δ)
    (fun s => (actual (b := b) q s).poly δ)).2.1
  eval := fun q U M W => by
    rw [(Template.link _ (fun s => (actual (b := b) q s).reads δ)
      (fun s => (actual (b := b) q s).poly δ)).2.2 U M W]
    apply congrArg
    funext s
    exact substitution δ q s U M W

theorem regular : (Plan.net (b.library δ τ)).WF ∧ (Plan.net (b.library δ τ)).Poly :=
  ⟨Plan.wf _, Plan.poly _⟩

end Linked
end TensorEngine.Core.AdamCompile
