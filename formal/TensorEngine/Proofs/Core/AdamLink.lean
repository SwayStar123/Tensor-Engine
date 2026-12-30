/- Soundness of the fixed-panel closure, first on arbitrary tensors, then
   on the actual compiled instructions. No hypothesis about the forward
   pass, cotangents, distribution, or the existence of a head library. -/
import TensorEngine.Proofs.Core.AdamLinkPass

noncomputable section
namespace TensorEngine.Core.AdamCompile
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

variable (δ : b.plan.Floors) (τ : b.plan.Key → ℝ)

/-- No external postulate that a linked row evaluates to the term. The
    equality holds simultaneously on all full operand/cotangent panels. -/
theorem value_eq {vt : Term.Valued} (src : Netsor.termOf (b.plan.layer i).g = some vt)
    (V : b.Panels n) (x : b.plan.Pos) (a : b.plan.Col) (j : Fin n)
    (e : Option Bool) (ha : a.val < b.size i e) :
    let k := (b.matched i hi).kernel
    (b.library δ τ).value i s hi e (fun g => V j (some g)) (V j none) x a =
      Link.run (b.point x j) (b.tensor k V) k (b.plan.floor δ i) (τ i) vt e a := by
  have ev := Option.some.inj (src.symm.trans (b.matched i hi).source)
  subst vt
  rw [b.channel_eq i hi] at ha
  have ve : (fun l : Option Bool => match l with
      | none => V j none | some g => V j (some g)) = V j := by funext l; cases l <;> rfl
  change ((b.matched i hi).template (b.uses δ i) (τ i) e (b.time x) a).value
    (b.load x (fun l => match l with | none => V j none | some g => V j (some g))) = _
  rw [ve]
  exact ((b.matched i hi).sound (b.uses δ i) (τ i) (b.point x j) _ _ (b.rows i hi V x j) e a ha).2

def tag (x : b.plan.Pos) (a : b.plan.Col) (e : Option Bool) : b.plan.Tag :=
  (i,x,a,match e with | none => .value | some g => .edge g)

def panels (A : b.plan.Weights n) (e : Option Bool) : b.Panels n :=
  fun j f x a => match f with
  | none => if e.isSome then (Plan.pass (b.library δ τ) A (i,x,a,.cot)).1 j else 0
  | some g =>
    match b.plan.parent i g with
    | some k => (Plan.pass (b.library δ τ) A (b.plan.up (i := i) k,x,a,.value)).1 j
    | none => 0

private lemma operands (A : b.plan.Weights n) (e : Option Bool) {r : ℕ} (h : 2*i.val ≤ r)
    (j : Fin n) :
    (fun g x a => (b.plan.input i h g x a).value δ
      (fun z => Plan.pass (b.library δ τ) A z.val) A.w j) =
    fun g => b.panels i δ τ A e j (some g) := by
  funext g x a
  unfold Plan.input panels
  cases hp : b.plan.parent i g <;> simp [Plan.E.value,hp]

/-- Every head instruction of the actual pass, at any states (including
    fully trained states). No scalar equation assumed at a port. -/
theorem pass_eq {vt : Term.Valued} (src : Netsor.termOf (b.plan.layer i).g = some vt)
    (A : b.plan.Weights n) (x : b.plan.Pos) (a : b.plan.Col) (j : Fin n)
    (e : Option Bool) (ha : a.val < b.size i e) :
    let k := (b.matched i hi).kernel
    (Plan.pass (b.library δ τ) A (b.tag i x a e)).1 j =
      Link.run (b.point x j) (b.tensor k (b.panels i δ τ A e)) k (b.plan.floor δ i) (τ i) vt e a := by
  refine Eq.trans ?_ (b.value_eq i hi δ τ src (b.panels i δ τ A e) x a j e ha)
  cases e with
  | none =>
    rw [Plan.pass,tag,Plan.code]
    unfold Plan.forward
    dsimp only
    split <;> rename_i hh <;> simp [hi] at hh
    subst s
    simp only [Plan.Line.exec]
    rw [← b.operands i δ τ A none (Nat.le_succ _) j]
    change _ = (b.library δ τ).value _ _ hi _ _ (fun _ _ => 0) _ _
    simp [Plan.E.value]
    rfl
  | some g =>
    rw [Plan.pass,tag,Plan.code]
    unfold Plan.edge
    dsimp only
    split <;> rename_i hh <;> simp [hi] at hh
    subst s
    simp only [Plan.Line.exec]
    rw [← b.operands i δ τ A (some g) (r := b.plan.back i + 2) (by unfold Plan.back; omega) j]
    rfl

/-- The actual AdamNet read on the trained state, for *every* channel
    of the physical shape. No padding or width side condition. The
    state is the network's by Plan.train_eq. -/
theorem trained {vt : Term.Valued} (src : Netsor.termOf (b.plan.layer i).g = some vt)
    (t : ℕ) (Z : Idx ((Plan.net (b.library δ τ)).nMat b.plan.run.steps) n → ℝ)
    (x : b.plan.Pos) (j : Fin n) (e : Option Bool) (a : Fin (b.size i e)) :
    let N := Plan.net (b.library δ τ)
    let T := b.plan.run.steps
    let A := Plan.train (b.library δ τ) (N.W0 T Z) (N.g0 T Z) t
    let k := (b.matched i hi).kernel
    N.reW A.W A.w (.row (b.tag i x (Fin.castLE (b.size_le i e) a) e)) j =
      Link.run (b.point x j) (b.tensor k (b.panels i δ τ A e)) k (b.plan.floor δ i) (τ i) vt e a := by
  intro N T A k
  have hh := b.pass_eq i hi δ τ src A x (Fin.castLE (b.size_le i e) a) j e a.isLt
  rw [Plan.pass_eq] at hh
  exact hh

end Linked

/-- Certificate entry point, with the same plan provenance as the gate
    checker. Scalar score leaves are not trainer or optimizer constants. -/
theorem compileLinked_sound {c : Cert.Cert} {b : Linked c.axis} (ok : compileLinked c = .ok b) :
    compileOpen c = .ok b.plan ∧
    (∀ δ τ, (Plan.net (b.library δ τ)).WF ∧ (Plan.net (b.library δ τ)).Poly) ∧
    ∀ (i : b.plan.Key) (s : String) (hi : (b.plan.layer i).op = .head s),
      ∃ vt, Netsor.termOf (b.plan.layer i).g = some vt ∧
      ∀ δ τ {n} (A : b.plan.Weights n) (x : b.plan.Pos) (a : b.plan.Col) (j : Fin n)
        (e : Option Bool), a.val < b.size i e →
        let k := (b.matched i hi).kernel
        (Plan.pass (b.library δ τ) A (b.tag i x a e)).1 j =
          Link.run (b.point x j) (b.tensor k (b.panels i δ τ A e)) k
            (b.plan.floor δ i) (τ i) vt e a :=
  ⟨(Linked.origin ok).compiled,b.regular,fun i _ hi =>
    ⟨_,(b.matched i hi).source,fun δ τ => b.pass_eq i hi δ τ (b.matched i hi).source⟩⟩

namespace Bound

variable {axis : String} (b : Bound axis)

def library (δ : b.plan.Floors) := b.toLinked.library δ fun i => (b.scalar i : ℝ)

/-- No hidden choice of temperature for a score contraction. -/
theorem factor (i : b.plan.Key) {s : String} (hi : (b.plan.layer i).op = .head s)
    (hk : scalarUsed (b.toLinked.matched i hi).vt) :
    ∃ v, ((b.plan.layer i).g.fields.filter (·.1 == "adFactor")) = [("adFactor",v)] ∧
      Cert.rat v = .ok (b.scalar i) := by
  have fg : (b.plan.layer i).g.factor = some (some []) :=
    (b.toLinked.matched i hi).factor.trans (ite_eq_left hk)
  have hval : multiplier (b.plan.layer i) = some (b.scalar i) :=
    (Option.some_get (b.supplied i)).symm
  simp [multiplier,headKind,hi,fg] at hval
  split at hval <;> try contradiction
  rename_i a v hv
  have hm := List.mem_filter.mp (hv.symm ▸ (List.mem_cons_self (a := (a,v)) (l := [])))
  have he : a = "adFactor" := beq_iff_eq.mp hm.2
  subst a
  exact ⟨v,hv,by cases hs : Cert.rat v <;> simp [hs,Except.toOption] at hval ⊢; exact hval⟩

/-- The actual scheduled GenX execution of any bound head, forward or
    pullback. Neither the score factor nor the forward program is supplied
    by the caller. A single symbolic floor assignment is used throughout. -/
theorem decoded (i : b.plan.Key) {s : String} (hi : (b.plan.layer i).op = .head s) :
    ∃ vt, Netsor.termOf (b.plan.layer i).g = some vt ∧
    ∀ (δ : b.plan.Floors) {n t : ℕ}, t ≤ b.plan.run.steps →
      ∀ (Z : Idx ((Plan.net (b.library δ)).nMat b.plan.run.steps) n → ℝ)
        (x : b.plan.Pos) (j : Fin n) (e : Option Bool) (a : Fin (b.size i e)),
        let N := Plan.net (b.library δ)
        let T := b.plan.run.steps
        let A := Plan.train (b.library δ) (N.W0 T Z) (N.g0 T Z) t
        let k := (b.matched i hi).kernel
        let u := b.tag i x (Fin.castLE (b.size_le i e) a) e
        N.decodeW b.plan.schedule T t (.row u)
          (Programs.Outer.row Programs.Outer.ordM (N.kernelW b.plan.schedule)
            (N.gvarsW b.plan.schedule T Z) (2 * N.K T) le_rfl j) =
          Link.run (b.point x j) (b.tensor k (b.panels i δ (fun m => b.scalar m) A e)) k
            (b.plan.floor δ i) (b.scalar i) vt e a := by
  refine ⟨_,(b.matched i hi).source,?_⟩
  intro δ n t ht Z x j e a N T A k u
  rw [Net.decodeW_exec (Plan.wf (b.library δ)) b.plan.schedule ht]
  exact (congrFun (Plan.trained_eq (b.library δ) T t Z u) j).symm.trans
    (b.toLinked.pass_eq i hi δ _ (b.matched i hi).source A x _ j e a.isLt)

end Bound

theorem compileBound_sound {c : Cert.Cert} {b : Bound c.axis} (ok : compileBound c = .ok b) :
    compileLinked c = .ok b.toLinked ∧
    ∀ δ, (Plan.net (b.library δ)).WF ∧ (Plan.net (b.library δ)).Poly := by
  refine ⟨?_,fun _ => ⟨Plan.wf _,Plan.poly _⟩⟩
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
