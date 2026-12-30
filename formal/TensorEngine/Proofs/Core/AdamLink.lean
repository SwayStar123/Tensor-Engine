/- Soundness of the fixed-panel closure, first on arbitrary tensors, then
   on the actual compiled instructions. No hypothesis about the forward
   pass, cotangents, distribution, or the existence of a head library. -/
import TensorEngine.Proofs.Core.AdamLinkEinsum
import TensorEngine.Proofs.Core.AdamLinkNorm
import TensorEngine.Proofs.Core.AdamLinkPass
import TensorEngine.Proofs.Core.AdamLinkRope
import TensorEngine.Proofs.Core.AdamLinkSoftmax
import TensorEngine.Proofs.Core.AdamLinkViews

noncomputable section

namespace TensorEngine.Core.AdamCompile

namespace Link

/-- The extension is never used in place of a supported real DAG. -/
theorem Kernel.coverage (k : Kernel) (name : ℕ → String) :
    k.extra = !(k.wire name).evaluable := by
  cases k <;> rfl

theorem Kernel.agrees (k : Kernel) (hk : k.valid) {S : ℕ} (p : At S) (X : Data)
    (name : ℕ → String) {ε : ℝ} (he : 0 < ε) (τ : ℝ) :
    Agrees p X k name he τ := by
  cases k <;> simp [Kernel.valid] at hk
  case split => exact split_view p X name he τ _ hk.2
  case join => exact join_view p X name he τ _ hk.2
  case norm => exact Link.norm p X name he τ _ hk.2
  case turn => exact Link.turn p X name he τ _ hk.1.2 _ _
  case expand => exact expand_view p X name he τ _ hk.1.2 hk.2
  case score => exact Link.score p X name he τ hk.1 hk.2
  case causal => exact Link.causal p X name he τ hk
  case attend => exact Link.attend p X name he τ hk.1 hk.2

/-- All environments on the checked ray: arbitrary input arrays, arbitrary
    incoming cotangent array and arbitrary scalar score factor. -/
theorem Match.sound {axis : String} {s : Site} {ε : ℚ} (m : Match axis s ε) :
    ∃ (vt : Term.Valued) (he : 0 < (ε : ℝ)), Netsor.termOf s.g = some vt ∧
      (s.xs,s.y) = m.kernel.layout ∧
      ∀ {S : ℕ} (p : At S) (X : Data) (τ : ℝ) (e : Option Bool) (a : ℕ),
      a < (m.kernel.shape e).channels S →
        run p X m.kernel ε τ vt e a = (m.kernel.form he τ e p.t a).value (slice p X m.kernel) := by
  have hs := m.ok
  simp only [safe,Bool.and_eq_true,decide_eq_true_eq] at hs
  have he : 0 < (ε : ℝ) := by exact_mod_cast hs.1.1.1.1.2
  exact ⟨_,he,m.source,m.shape,fun p X τ =>
    m.kernel.agrees hs.1.1.1.1.1.1 p X m.name he τ⟩

end Link

open Programs AdamNet Link

namespace Linked

variable {axis : String} (b : Linked axis) {n : ℕ}
  (i : b.plan.Key) {s : String} (hi : (b.plan.layer i).op = .head s)

include hi in
lemma channel_eq (e : Option Bool) :
    b.size i e = ((b.matched i hi).kernel.shape e).channels b.plan.run.seq := by
  have sh := (b.matched i hi).shape
  cases e with
  | none => exact congrArg (Shape.channels _) (congrArg Prod.snd sh)
  | some g =>
    simp only [size,Plan.fan,Kernel.shape,List.getD,show (b.plan.layer i).xs = _ from congrArg Prod.fst sh]
    cases (b.matched i hi).kernel.layout.1[g.toNat]? <;> rfl

variable (τ : b.plan.Key → ℝ)

/-- No external postulate that a linked row evaluates to the term. The
    equality holds simultaneously on all full operand/cotangent panels. -/
theorem value_eq {vt : Term.Valued} (src : Netsor.termOf (b.plan.layer i).g = some vt)
    (V : b.Panels n) (x : b.plan.Pos) (a : b.plan.Col) (j : Fin n)
    (e : Option Bool) (ha : a.val < b.size i e) :
    let k := (b.matched i hi).kernel
    (b.library τ).value i s hi e (fun g => V j (some g)) (V j none) x a =
      Link.run (b.point x j) (b.tensor k V) k (b.plan.layer i).floor (τ i) vt e a := by
  obtain ⟨v,he,hv,_,h⟩ := (b.matched i hi).sound
  obtain rfl := Option.some.inj (src.symm.trans hv)
  rw [b.channel_eq i hi] at ha
  exact (b.row_eq i hi τ x a j e V ha).trans (h (b.point x j) _ _ _ _ ha).symm

def tag (x : b.plan.Pos) (a : b.plan.Col) (e : Option Bool) : b.plan.Tag :=
  (i,x,a,match e with | none => .value | some g => .edge g)

def panels (A : b.plan.Weights n) (e : Option Bool) : b.Panels n :=
  fun j f x a => match f with
  | none => if e.isSome then (Plan.pass (b.library τ) A (i,x,a,.cot)).1 j else 0
  | some g =>
    match b.plan.parent i g with
    | some k => (Plan.pass (b.library τ) A (b.plan.up (i := i) k,x,a,.value)).1 j
    | none => 0

private lemma operands (A : b.plan.Weights n) (e : Option Bool) {r : ℕ} (h : 2*i.val ≤ r)
    (j : Fin n) :
    (fun g x a => (b.plan.input i h g x a).value
      (fun z => Plan.pass (b.library τ) A z.val) A.w j) =
    fun g => b.panels i τ A e j (some g) := by
  funext g x a
  unfold Plan.input panels
  cases hp : b.plan.parent i g <;> simp [Plan.E.value,hp]

/-- Every head instruction of the actual pass, at any states (including
    fully trained states). No scalar equation assumed at a port. -/
theorem pass_eq {vt : Term.Valued} (src : Netsor.termOf (b.plan.layer i).g = some vt)
    (A : b.plan.Weights n) (x : b.plan.Pos) (a : b.plan.Col) (j : Fin n)
    (e : Option Bool) (ha : a.val < b.size i e) :
    let k := (b.matched i hi).kernel
    (Plan.pass (b.library τ) A (b.tag i x a e)).1 j =
      Link.run (b.point x j) (b.tensor k (b.panels i τ A e)) k (b.plan.layer i).floor (τ i) vt e a := by
  refine Eq.trans ?_ (b.value_eq i hi τ src (b.panels i τ A e) x a j e ha)
  cases e with
  | none =>
    rw [Plan.pass,tag,Plan.code]
    unfold Plan.forward
    dsimp only
    split <;> rename_i hh <;> simp [hi] at hh
    subst s
    simp only [Plan.Line.exec]
    rw [← b.operands i τ A none (Nat.le_succ _) j]
    change _ = (b.library τ).value _ _ hi _ _ (fun _ _ => 0) _ _
    simp [Plan.E.value]
    rfl
  | some g =>
    rw [Plan.pass,tag,Plan.code]
    unfold Plan.edge
    dsimp only
    split <;> rename_i hh <;> simp [hi] at hh
    subst s
    simp only [Plan.Line.exec]
    rw [← b.operands i τ A (some g) (r := b.plan.back i + 2) (by unfold Plan.back; omega) j]
    rfl

/-- The actual AdamNet read on the trained state, for *every* channel
    of the physical shape. No padding or width side condition. The
    state is the network's by Plan.train_eq. -/
theorem trained {vt : Term.Valued} (src : Netsor.termOf (b.plan.layer i).g = some vt)
    (t : ℕ) (Z : Idx ((Plan.net (b.library τ)).nMat b.plan.run.steps) n → ℝ)
    (x : b.plan.Pos) (j : Fin n) (e : Option Bool) (a : Fin (b.size i e)) :
    let N := Plan.net (b.library τ)
    let T := b.plan.run.steps
    let A := Plan.train (b.library τ) (N.W0 T Z) (N.g0 T Z) t
    let k := (b.matched i hi).kernel
    N.reW A.W A.w (.row (b.tag i x (Fin.castLE (b.size_le i e) a) e)) j =
      Link.run (b.point x j) (b.tensor k (b.panels i τ A e)) k (b.plan.layer i).floor (τ i) vt e a := by
  intro N T A k
  have hh := b.pass_eq i hi τ src A x (Fin.castLE (b.size_le i e) a) j e a.isLt
  rw [Plan.pass_eq] at hh
  exact hh

end Linked

/-- Certificate entry point, with the same plan provenance as the gate
    checker. Scalar score leaves are not trainer or optimizer constants. -/
theorem compileLinked_sound {c : Cert.Cert} {b : Linked c.axis} (ok : compileLinked c = .ok b) :
    compileOpen c = .ok b.plan ∧
    (∀ τ, (Plan.net (b.library τ)).WF ∧ (Plan.net (b.library τ)).Poly) ∧
    ∀ (i : b.plan.Key) (s : String) (hi : (b.plan.layer i).op = .head s),
      ∃ vt, Netsor.termOf (b.plan.layer i).g = some vt ∧
      ∀ τ {n} (A : b.plan.Weights n) (x : b.plan.Pos) (a : b.plan.Col) (j : Fin n)
        (e : Option Bool), a.val < b.size i e →
        let k := (b.matched i hi).kernel
        (Plan.pass (b.library τ) A (b.tag i x a e)).1 j =
          Link.run (b.point x j) (b.tensor k (b.panels i τ A e)) k
            (b.plan.layer i).floor (τ i) vt e a :=
  ⟨(Linked.origin ok).compiled,b.regular,fun i _ hi =>
    ⟨_,(b.matched i hi).source,fun τ => b.pass_eq i hi τ (b.matched i hi).source⟩⟩

namespace Bound

variable {axis : String} (b : Bound axis)

def library := b.toLinked.library fun i => (b.scalar i : ℝ)

/-- No hidden choice of temperature for a score contraction. -/
theorem factor (i : b.plan.Key) {s : String} (hi : (b.plan.layer i).op = .head s)
    {h d : ℕ} (hk : (b.toLinked.matched i hi).kernel = .score h d) :
    ∃ v, ((b.plan.layer i).g.fields.filter (·.1 == "adFactor")) = [("adFactor",v)] ∧
      Cert.rat v = .ok (b.scalar i) := by
  have hf := (b.toLinked.matched i hi).ok
  simp [safe,hk] at hf
  have fg : (b.plan.layer i).g.factor = some (some []) := hf.2
  have hval : multiplier (b.plan.layer i) = some (b.scalar i) :=
    (Option.some_get (b.supplied i)).symm
  simp [multiplier,headKind,hi,fg] at hval
  split at hval <;> try contradiction
  rename_i a v hv
  have hm := List.mem_filter.mp (hv.symm ▸ (List.mem_cons_self (a := (a,v)) (l := [])))
  have he : a = "adFactor" := beq_iff_eq.mp hm.2
  subst a
  exact ⟨v,hv,by cases hs : Cert.rat v <;> simp [hs,Except.toOption] at hval ⊢; exact hval⟩

end Bound

theorem compileBound_sound {c : Cert.Cert} {b : Bound c.axis} (ok : compileBound c = .ok b) :
    compileLinked c = .ok b.toLinked ∧
    (Plan.net b.library).WF ∧ (Plan.net b.library).Poly := by
  refine ⟨?_,Plan.wf _,Plan.poly _⟩
  unfold compileBound at ok
  cases hc : compileLinked c with
  | error => simp [hc,Except.bind] at ok
  | ok p =>
    rw [hc] at ok
    change bindFactors p = .ok b at ok
    unfold bindFactors at ok
    split at ok <;> cases ok
    rfl

end TensorEngine.Core.AdamCompile
