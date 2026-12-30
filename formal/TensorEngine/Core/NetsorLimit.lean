/- Eligibility of the compiled program's init rows. Forward marks require positive
   support at the matrix or moment frontier. Output cotangents need a rule-form tie and an effective
   Gaussian premise; the direct seed at init does not require homogeneous logits.
   Backward lifting remains restricted to plain homogeneous chains. -/
import TensorEngine.Core.NetsorCount
import TensorEngine.Core.NetsorKeys
import TensorEngine.Core.NetsorRowTie
import TensorEngine.Core.NetsorStream

namespace TensorEngine.Core.Netsor

open TensorEngine.Rules Cert

/-- Unchanged under rescaling: built from literals and already invariant moments. -/
def Expr.fixed (x : Expr) (steady : Nat → Bool := fun _ => false) : Bool := match x with
  | .lit _ => true
  | .mom j => steady j
  | .map _ e | .act _ e => e.fixed steady
  | .mul l r | .add l r => l.fixed steady && r.fixed steady
  | _ => false

/-- Exact multiplicative scaling, including products and maps of fixed arguments. -/
def Expr.homog (b : Nat) (x : Expr) (steady : Nat → Bool := fun _ => false) : Bool := match x with
  | .g j => decide (j < b)
  | .c _ | .v _ | .lit _ => true
  | .mul l r => l.homog b steady && r.homog b steady
  | .act .relu e => e.homog b steady
  | .act _ e => e.fixed steady
  | .mom _ | .map .. | .add .. => x.fixed steady
  | _ => false

/-- Fixed and multiplicatively scaling are propagated together so that testing a map
    never restarts a fold over its argument. -/
def Expr.gradeStep (b : Nat) (steady : Nat → Bool) (e : Expr) (l r : Bool × Bool) : Bool × Bool :=
  match e with
  | .lit _ => (true, true)
  | .mom j => (steady j, steady j)
  | .g j => (false, decide (j < b))
  | .c _ | .v _ => (false, true)
  | .mul .. => (l.1 && r.1, l.2 && r.2)
  | .act k _ => (l.1, if k == .relu then l.2 else l.1)
  | .map .. => (l.1, l.1)
  | .add .. => (l.1 && r.1, l.1 && r.1)
  | _ => (false, false)

def Expr.grade (x : Expr) (b : Nat) (steady : Nat → Bool) : Bool × Bool :=
  x.fold (false, false) (gradeStep b steady)

theorem Expr.grade_eq (x : Expr) (b : Nat) (s : Nat → Bool) :
    x.grade b s = (x.fixed s, x.homog b s) := by
  unfold grade
  induction x with
  | act k _ ih =>
    cases k <;> simp only [Expr.fold, ih] <;> rfl
  | _ => simp only [Expr.fold, *] <;> rfl

def Expr.fixedFast (x : Expr) (s : Nat → Bool) : Bool := (x.grade 0 s).1

def Expr.homogFast (b : Nat) (x : Expr) (s : Nat → Bool) : Bool := (x.grade b s).2

@[csimp] theorem Expr.fixed_eq_fast : @Expr.fixed = @Expr.fixedFast := by
  funext x s
  rw [fixedFast, grade_eq]

@[csimp] theorem Expr.homog_eq_fast : @Expr.homog = @Expr.homogFast := by
  funext b x s
  rw [homogFast, grade_eq]

def Expr.pathStep (ok : Nat → Bool) (e : Expr) (l r : Bool) : Bool := match e with
  | .g j => ok j
  | .act .relu _ => l
  | .mul .. => l && r
  | _ => true

/-- Every variable factor on a homogeneous path passes `ok`. -/
def Expr.path (ok : Nat → Bool) : Expr → Bool := Expr.fold true (pathStep ok)

def fixedTest : StageTest Bool := fun _ prior i => i.mom && i.input.fixed prior

def fixedAlgebra : Stages.Algebra Bool (Bool × Bool) where
  z := (false,false)
  step a := Expr.gradeStep 0 (a[·]?.getD false)
  emit i v := i.mom && v.1
  stable := by
    intro a v e h l r
    cases e <;> try rfl
    rename_i j
    have hj : j < a.size := h
    simp [Expr.gradeStep, Array.getElem?_push, hj, Nat.ne_of_lt hj]

def Prog.fixedArray (p : Prog) := p.scan false fixedTest

def Prog.fixedIndexed := Stages.scan fixedAlgebra

@[csimp] theorem Prog.fixedArray_eq : Prog.fixedArray = Prog.fixedIndexed := by
  funext p
  symm
  apply Stages.scan_eq
  intro a i
  exact congrArg (fun x => a.push (i.mom && x.1)) (i.input.grade_eq 0 (a[·]?.getD false))

@[macro_inline] def Prog.steady (p : Prog) : Nat → Bool :=
  let fixed := p.fixedArray
  fun k => fixed[k]?.getD false

/-- Local gauge, eligibility of all variable factors and the reason a path fails.
    A moment is skipped as a stage, never treated as a matrix factor. -/
structure GaugeCheck where
  grade : Bool × Bool := (false,false)
  path : Bool := true
  floor : Bool := false
  prior : Option Bool := none

def GaugeCheck.ok (x : GaugeCheck) := x.grade.2 && x.path

def GaugeCheck.reason (x : GaugeCheck) : Option Bool := if x.grade.2 then x.prior else some x.floor

def gaugeStep (fixed : Nat → Bool) (b : Nat) (prior : Nat → GaugeCheck) (e : Expr)
    (l r : GaugeCheck) : GaugeCheck :=
  { grade := Expr.gradeStep b fixed e l.grade r.grade
    path := Expr.pathStep (fun j => (prior j).ok) e l.path r.path
    floor := match e with
      | .map .. => !l.grade.1
      | .act .. => l.floor
      | .add .. | .mul .. | .vjp .. => l.floor || r.floor
      | _ => false
    prior := match e with
      | .g j => (prior j).reason
      | .mul .. => l.prior.or r.prior
      | .act .relu _ => l.prior
      | _ => none }

def gaugeSlot (i : Instr) (x : GaugeCheck) : GaugeCheck :=
  if i.mom then {grade := (true,true), path := false} else x

def scaleTest (fixed : Nat → Bool) : StageTest GaugeCheck :=
  fun j prior i => gaugeSlot i (i.input.fold {} (gaugeStep fixed j prior))

def scaleAlgebra (fixed : Nat → Bool) : Stages.Algebra GaugeCheck GaugeCheck where
  z := {}
  step a := gaugeStep fixed a.size (a[·]?.getD {})
  emit := gaugeSlot
  stable := by
    intro a v e h l r
    cases e <;> try rfl
    case act k _ => cases k <;> rfl
    rename_i j
    have hj : j < a.size := h
    simp only [gaugeStep, Expr.gradeStep, Expr.pathStep, Array.size_push, Array.getElem?_push,
      Nat.ne_of_lt hj, ite_false, decide_eq_true hj, decide_eq_true (Nat.lt_succ_of_lt hj)]

theorem gaugeStep_eq (fixed : Nat → Bool) (b : Nat) (prior : Nat → GaugeCheck) (e : Expr) :
    (e.fold {} (gaugeStep fixed b prior)).grade = e.grade b fixed ∧
    (e.fold {} (gaugeStep fixed b prior)).path = e.path (fun j => (prior j).ok) := by
  unfold Expr.grade Expr.path
  induction e <;> simp only [Expr.fold, gaugeStep, *, and_self]

theorem scaleTest_eq (fixed : Nat → Bool) (b : Nat) (prior : Nat → GaugeCheck) (i : Instr) :
    (scaleTest fixed b prior i).ok = (!i.mom && i.input.homog b fixed &&
      i.input.path (fun j => (prior j).ok)) := by
  have h := gaugeStep_eq fixed b prior i.input
  cases hm : i.mom <;> simp [scaleTest, gaugeSlot, hm, GaugeCheck.ok, h.1, h.2, Expr.grade_eq]

def Prog.scaleTable (p : Prog) (fixed : Nat → Bool) := p.scan {} (scaleTest fixed)

def Prog.scaleIndexed (p : Prog) (fixed : Nat → Bool) := Stages.scan (scaleAlgebra fixed) p

@[csimp] theorem Prog.scaleTable_eq_indexed : Prog.scaleTable = Prog.scaleIndexed := by
  funext p fixed
  symm
  apply Stages.scan_eq
  intro a i
  rfl

def Prog.scales (p : Prog) (j : Nat) : Bool := ((p.scaleTable p.steady)[j]?.getD {}).ok

/-- Homogeneity without assuming steady moments, for the plain backward lift. -/
def Prog.homog (p : Prog) (j : Nat) : Bool :=
  let slots := p.scaleTable (fun _ => false)
  (List.range (j + 1)).all fun i => !decide (i < p.forward) || slots[i]?.all (·.grade.2)

/-- The gradient a backward instruction starts from: the seed or an earlier marked backward G-var. -/
def Expr.cotBase (np : Nat) (ok : Nat → Bool) : Expr → Bool
  | .mul (.c q) .seed => decide (q < np)
  | .g j => ok j
  | _ => false

/-- A backward instruction's input: its base, or the VJP of its base at a Gaussian pre-activation. -/
def Expr.cot (np nv fw : Nat) (ok : Nat → Bool) : Expr → Bool
  | .vjp _ dy x => dy.cotBase np ok && x.gauss np nv fw
  | e => e.cotBase np ok

/-- Instruction `j` is a backward one whose input's first use of its matrix has a positive pivot. -/
def Prog.bwdOk (p : Prog) (j : Nat) : Bool :=
  match p.instrs[j]? with
  | some i =>
    decide (p.forward ≤ j ∧ i.scale < p.params.length ∧ i.mom = false) &&
      i.input.cot p.params.length p.vecs.length p.forward fun j' => if j' < j then p.bwdOk j' else false
  | none => false
termination_by j
decreasing_by omega

def Support.leading : Support → Bool
  | .affine _ => true
  | _ => false

namespace CotScan

def argument : Expr → Expr
  | .vjp _ _ x => x
  | _ => .seed

def check (np : Nat) (prior : Nat → Bool) (e : Expr) (gate : Bool) :=
  match e with
  | .vjp _ d _ => d.cotBase np prior && gate
  | _ => e.cotBase np prior

/-- Gate arguments on a plain tape are sums of distinct Gaussian leaves.
    With feedback we need a live leading coordinate at frozen moments;
    a moment slot is not a Gaussian leaf. -/
def gate (p : Prog) (plain : Bool) (e : Expr) :=
  if plain then e.gauss p.params.length p.vecs.length p.forward else (p.support p.forward e).leading

def valid (p : Prog) (plain : Bool) (prior : Nat → Bool) (e : Expr) :=
  check p.params.length prior e (gate p plain (argument e))

theorem valid_plain (p : Prog) (prior : Nat → Bool) (e : Expr) :
    valid p true prior e = e.cot p.params.length p.vecs.length p.forward prior := by
  cases e <;> rfl

/-- Share gate summaries even across overlapping roots. -/
def batch {α β : Type} (p : Prog) (plain : Bool) (get : α → Expr) (emit : α → Bool → β) (items : List α) :=
  if plain then
    Expr.batch none (Expr.keyStep p.params.length p.vecs.length p.forward)
      (fun x => argument (get x)) (fun x s => emit x s.isSome) items
  else
    Expr.batch {} p.analyze (fun x => argument (get x)) (fun x s => emit x (s.read p.forward).leading) items

theorem batch_eq {α β : Type} (p : Prog) (plain : Bool) (get : α → Expr) (emit : α → Bool → β) (items : List α) :
    batch p plain get emit items = items.map fun x => emit x (gate p plain (argument (get x))) := by
  cases plain <;> simp only [batch, gate, Bool.false_eq_true, ite_true, ite_false, Expr.batch_eq_map,
    Expr.keySet_gauss, Prog.support_eq_capped, ← Expr.joint_read] <;> rfl

def emit (np fw : Nat) (a : Array Bool) (i : Instr) (openGate : Bool) :=
  a.push (decide (fw ≤ a.size ∧ i.scale < np ∧ i.mom = false) &&
    check np (a[·]?.getD false) i.input openGate)

def annotate (p : Prog) (plain : Bool) (prior : Nat → Bool) (xs : List (Row × Support)) :=
  batch p plain (fun x => x.1.expr) (fun x g =>
    (x.1, x.2 == .diffuse || check p.params.length prior x.1.expr g)) xs

theorem annotate_eq (p : Prog) (plain : Bool) (prior : Nat → Bool) (xs : List (Row × Support)) :
    annotate p plain prior xs = xs.map fun x => (x.1, x.2 == .diffuse || valid p plain prior x.1.expr) := by
  simp only [annotate, batch_eq, valid]

end CotScan

def Prog.cotStep (p : Prog) (plain : Bool) : StageTest Bool :=
  fun j prior i => decide (p.forward ≤ j ∧ i.scale < p.params.length ∧ i.mom = false) &&
    CotScan.valid p plain prior i.input

def Prog.cotTable (p : Prog) (plain : Bool) := p.scan false (p.cotStep plain)

def Prog.cotIndexed (p : Prog) (plain : Bool) :=
  let verdicts := CotScan.batch p plain Instr.input Prod.mk p.instrs
  verdicts.foldl (fun a z => CotScan.emit p.params.length p.forward a z.1 z.2) #[]

@[csimp] theorem Prog.cotTable_eq_indexed : Prog.cotTable = Prog.cotIndexed := by
  funext p plain
  simp only [cotIndexed, CotScan.batch_eq, List.foldl_map, CotScan.emit]
  rfl

def Prog.cotOk (p : Prog) (plain : Bool) (j : Nat) := (p.cotTable plain)[j]?.getD false

theorem Prog.cotOk_eq {p : Prog} (plain : Bool) {j : Nat} {i : Instr} (hi : p.instrs[j]? = some i) :
    p.cotOk plain j = (decide (p.forward ≤ j ∧ i.scale < p.params.length ∧ i.mom = false) &&
      CotScan.valid p plain (fun k => if k < j then p.cotOk plain k else false) i.input) :=
  p.scan_eq _ (p.cotStep plain) hi

theorem Prog.cotOk_plain (p : Prog) : p.cotOk true = p.bwdOk := by
  funext j
  induction j using Nat.strongRecOn with
  | ind j ih =>
    rw [Prog.bwdOk]
    cases hi : p.instrs[j]? with
    | none =>
      have hn : (p.cotTable true).size ≤ j := by
        simpa [Prog.cotTable, Prog.scan, scan_size] using List.getElem?_eq_none_iff.mp hi
      simp [cotOk, Array.getElem?_eq_none hn]
    | some i =>
      have hp : (fun k => if k < j then p.cotOk true k else false) =
          fun k => if k < j then p.bwdOk k else false := by
        funext k
        split
        · exact ih k (by assumption)
        · rfl
      rw [cotOk_eq true hi, hp, CotScan.valid_plain]

/-- A backward input's VJPs are relus at one forward atom (`Expr.homog`): each derivative is 0-homogeneous. -/
def Expr.cotHom (fw : Nat) : Expr → Bool
  | .vjp .relu _ x => x.homog fw
  | .vjp .. => false
  | _ => true

/-- The backward G-vars a backward input reads (through a VJP's gradient) satisfy `ok`. -/
def Expr.cotDeps (ok : Nat → Bool) : Expr → Bool
  | .g j => ok j
  | .vjp _ dy _ => dy.cotDeps ok
  | _ => true

/-- Instruction `j` is a `bwdOk` one on a positively homogeneous chain: the forward pass is homogeneous (`Prog.homog`)
    and each VJP on the chain reads one relu atom, so the chain scales exactly with its base constants' factors. -/
def Prog.bwdHom (p : Prog) (j : Nat) : Bool :=
  match p.instrs[j]? with
  | some i =>
    p.bwdOk j && p.homog p.forward && i.input.cotHom p.forward &&
      i.input.cotDeps fun j' => if j' < j then p.bwdHom j' else false
  | none => false
termination_by j
decreasing_by omega

/-- `e` is a backward input of a positively homogeneous chain (`Prog.bwdHom`'s instruction test) read as a row: the
    seed or a `bwdHom` G-var, through at most one relu VJP at a homogeneous Gaussian pre-activation. -/
def Prog.homRow (p : Prog) (e : Expr) : Bool :=
  e.cot p.params.length p.vecs.length p.forward p.bwdHom && e.cotHom p.forward && e.cotDeps p.bwdHom

theorem Expr.leaves_not_fixed (np nv b : Nat) (x : Expr) (l : List Expr)
    (h : x.leaves np nv b = some l) : x.fixed = false := by
  induction x generalizing l with
  | g i => rfl
  | mul u v _ _ =>
    cases u <;> cases v <;> first | rfl | cases h
  | add x y ix iy =>
    rw [leaves] at h
    cases ex : x.leaves np nv b with
    | none => simp [ex] at h
    | some a => simp [fixed, ix a ex]
  | _ => cases h

/-- A fixed sum cannot consist of Gaussian leaves. The intersection of the
    two grammars at a homogeneous gate therefore consists exactly of atoms. -/
def Expr.gateAtom (np nv fw : Nat) : Expr → Bool
  | .g j => decide (j < fw)
  | .mul (.c q) (.v i) => decide (q < np ∧ i < nv)
  | _ => false

theorem Expr.gateAtom_eq (np nv fw : Nat) (x : Expr) :
    x.gateAtom np nv fw = (x.gauss np nv fw && x.homog fw) := by
  cases x with
  | g j =>
    by_cases h : j < fw <;> simp [gateAtom, gauss, leaves, h, homog]
  | mul l r =>
    cases l <;> cases r <;> try rfl
    rename_i q i
    by_cases h : q < np ∧ i < nv <;> simp [gateAtom, gauss, leaves, h, homog]
  | add l r =>
    simp only [gateAtom, gauss, leaves, homog, fixed]
    cases h : l.leaves np nv fw with
    | none => simp
    | some xs => simp [Expr.leaves_not_fixed _ _ _ l xs h]
  | _ => rfl

def Expr.gateCheck (np nv fw : Nat) (prior : Nat → Bool) : Expr → Bool
  | .vjp .relu d x => d.cotBase np prior && x.gateAtom np nv fw
  | .vjp .. => false
  | e => e.cotBase np prior

theorem Expr.gateCheck_eq (np nv fw : Nat) (prior : Nat → Bool) (e : Expr) :
    e.gateCheck np nv fw prior = (e.cot np nv fw prior && e.cotHom fw) := by
  cases e with
  | vjp k d x => cases k <;> simp [gateCheck, gateAtom_eq, cot, cotHom, Bool.and_assoc]
  | _ => simp [gateCheck, cot, cotHom]

theorem Expr.cot_deps (np nv fw : Nat) (f g : Nat → Bool) (e : Expr)
    (h : ∀ i, g i = true → f i = true) :
    (e.cot np nv fw f && e.cotDeps g) = e.cot np nv fw g := by
  have hh (i : Nat) : (f i && g i) = g i := by
    cases hg : g i with
    | false => simp
    | true => simp [h i hg]
  have mul (x y : Expr) : (x.mul y).cotBase np f = (x.mul y).cotBase np g := by
    cases x <;> try rfl
    cases y <;> rfl
  cases e with
  | g i => exact hh i
  | mul x y => simp only [cot, cotDeps, Bool.and_true, mul]
  | vjp k d x =>
    cases d with
    | g i => simp only [cot, cotBase, cotDeps, Bool.and_right_comm (f i) _ (g i), hh]
    | vjp _ _ _ => rfl
    | mul a b => simp only [cot, cotDeps, Bool.and_true, mul]
    | _ => simp [cot, cotBase, cotDeps]
  | _ => simp [cot, cotBase, cotDeps]

def chainStep (np nv fw : Nat) (hom : Bool) : StageTest Bool :=
  fun j prior i => hom && decide (fw ≤ j ∧ i.scale < np ∧ i.mom = false) && i.input.gateCheck np nv fw prior

/-- Each reference to a homogeneous backward stage already certifies its
    eligibility, so a single forward scan suffices for all homogeneous queries. -/
def Prog.chainTable (p : Prog) : Array Bool :=
  p.scan false (chainStep p.params.length p.vecs.length p.forward (p.homog p.forward))

theorem Prog.chainTable_eq (p : Prog) (j : Nat) : p.chainTable[j]?.getD false = p.bwdHom j := by
  induction j using Nat.strongRecOn with
  | ind j ih =>
    rw [Prog.bwdHom]
    cases hi : p.instrs[j]? with
    | none =>
      have hn : p.chainTable.size ≤ j := by
        simpa [Prog.chainTable, Prog.scan, scan_size] using List.getElem?_eq_none_iff.mp hi
      simp [Array.getElem?_eq_none hn]
    | some i =>
      have hand (k : Nat) : (if k < j then p.bwdHom k else false) = true →
          (if k < j then p.bwdOk k else false) = true := by
        split
        · rw [Prog.bwdHom]
          cases p.instrs[k]? <;> simp only [Bool.and_eq_true]
          · intro h
            cases h
          · exact fun h => h.1.1.1
        · exact id
      have hp : (fun k => if k < j then p.chainTable[k]?.getD false else false) =
          fun k => if k < j then p.bwdHom k else false := by
        funext k
        split
        · exact ih k (by assumption)
        · rfl
      have hs := p.scan_eq false (chainStep p.params.length p.vecs.length p.forward (p.homog p.forward)) hi
      rw [show p.chainTable[j]?.getD false = _ from hs, chainStep, Expr.gateCheck_eq]
      unfold chainTable at hp
      rw [hp, ← Expr.cot_deps _ _ _ _ _ _ hand, Prog.bwdOk, hi]
      simp only [Bool.and_assoc, Bool.and_comm, Bool.and_left_comm]

/-- Supply the common bounds and all earlier chain verdicts to a row query. -/
@[macro_inline] def Prog.homRowFast (p : Prog) : Expr → Bool :=
  let np := p.params.length
  let nv := p.vecs.length
  let fw := p.forward
  let chains := p.chainTable
  fun e => e.gateCheck np nv fw (chains[·]?.getD false)

@[csimp] theorem Prog.homRow_eq_fast : Prog.homRow = Prog.homRowFast := by
  funext p e
  simp only [homRowFast, Expr.gateCheck_eq, chainTable_eq, homRow]
  rw [Bool.and_right_comm, Expr.cot_deps _ _ _ _ _ _ (fun _ => id)]

def bwdWith (np : Nat) (params mats : Nat → Option String) (ins : Nat → Option Instr) (table : Nat → Bool)
    (rows : String → Bool → Option Row) (exactGauge : Bool) (g : GOp) : Bool :=
  exactGauge && match g.ins, g.param with
  | [t], some q =>
    match rows t true with
    | some ⟨_, _, .g j⟩ => table j && ((ins j).map fun i => mats i.mat == some q).getD false
    | some ⟨_, _, .mul (.c k) .seed⟩ => decide (k < np) && params k == some q
    | _ => false
  | _, _ => false

def Prog.bwdCheck (p : Prog) :=
  bwdWith p.params.length (p.params[·]?) (p.mats[·]?) (p.instrs[·]?) p.bwdHom

@[macro_inline] def Prog.backwardReader (p : Prog) :=
  let np := p.params.length
  let params := p.params.toArray
  let mats := p.mats.toArray
  let ins := p.instrs.toArray
  let table := p.chainTable
  bwdWith np (params[·]?) (mats[·]?) (ins[·]?) (table[·]?.getD false)

theorem Prog.backwardReader_eq (p : Prog) : p.backwardReader = p.bwdCheck := by
  funext rows gauge g
  simp only [backwardReader, bwdCheck, chainTable_eq, List.getElem?_toArray]

def Prog.bwdGauge (p : Prog) := p.homog p.forward && p.readout.homog p.forward

/-- The row an op returns to its input in a backward call, when it is the op's own matrix's transposed G-var or the
    readout's `κ · seed`, on a program whose forward pass and readout are positively homogeneous (its logits scale
    with the constants). -/
@[macro_inline] def Prog.bwdMarked (p : Prog) : GOp → Bool :=
  let rows := p.findRow
  let exactGauge := p.bwdGauge
  let check := p.backwardReader
  fun g => check rows exactGauge g

/-- At fixed moments the seed is almost surely nonzero. Its products with nonzero
    deterministic scalars inherit this property, independently of order and bracketing.
    Products of diffuse factors may also be diffuse; the separate rule-form tie
    restricts consumption to a chain with the compiled readout's scale.
    A gate needs positive support, not exact homogeneity. -/
def Prog.seedMarked (p : Prog) : GOp → Bool :=
  let rows := p.findRow
  let registered := members (p.mats ++ p.vecs)
  fun g => g.param.any registered &&
    ((rows g.out true).map Row.expr).any fun e =>
      (e.init p.zeroVec).support (fun _ => .unknown) (fun _ => .unknown) p.params.length .diffuse == .diffuse ||
      CotScan.valid p.atInit p.plain (p.atInit.cotOk p.plain) (e.init p.zeroVec)

/-- All direct-seed queries use the same zero mask and seed law. Keep the
    first-match semantics of `findRow` on the annotated rows. -/
def Prog.seedTable (p : Prog) (plain : Bool) : Prepared (GOp → Bool) × String :=
  let n := p.rows.length
  let step := Expr.supportStep (fun _ => .unknown) (fun _ => .unknown) p.params.length .diffuse
  let rows := Expr.batch .unknown step Row.expr (fun r a => (r, a)) p.rows
  let registered := members (p.mats ++ p.vecs)
  let cot := p.cotTable plain
  let marks := CotScan.annotate p plain (cot[·]?.getD false) rows
  let index := buckets (fun a => a.1.tensor) n marks
  let marked := fun g : GOp => g.param.any registered &&
    ((index[bucket n g.out]?.getD []).find? (fun a => a.1.tensor == g.out && a.1.backward == true)).any
      Prod.snd
  let why := "no registered cotangent has direct-seed or gate support"
  (⟨marked⟩, why)

theorem Prog.seedTable_eq (p : Prog) : (p.atInit.seedTable p.plain).1.read = p.seedMarked := by
  funext g
  simp only [CotScan.annotate_eq,
    seedMarked, seedTable, Row.matches, Expr.batch_eq_map, atInit, List.map_map, List.length_map,
    findRow, buckets_get, Option.getD_some, List.find?_filter, List.find?_map, Function.comp_def, Expr.support]
  cases p.rows.find? _ <;> rfl

/-- The extra premise for the bounded-logits lift: exact scaling of a moment-free
    chain, including its readout. The direct seed at init does not need this premise. -/
def Prog.chainGauge (p : Prog) : Bool :=
  p.plain && p.atInit.bwdGauge

/-- The op-output cotangent on a homogeneous chain, including zero-start vector parameters. -/
def Prog.gradMarkedTable (p : Prog) : Prepared (GOp → Bool) :=
  ⟨let eligible := p.homRow
   let rows := p.findRow
   let registered := members (p.mats ++ p.vecs)
   fun g => match g.param with
   | some q => registered q &&
     (rows g.out true).any (eligible ·.expr)
   | none => false⟩

/-- The mask and the explanation when no op qualifies, both at init. -/
def Prog.gradientTable (init : Prog) (plain chain : Bool) : Prepared (GOp → Bool) × String :=
  if chain then (init.gradMarkedTable, "no eligible homogeneous output cotangent") else init.seedTable plain

/-- A row that reads empirical feedback. The register may have zero limit;
    only the support of the *whole row* at frozen moments decides positivity. -/
def Expr.feedbackStep (e : Expr) (l r : Bool) : Bool := match e with
  | .mom _ => true
  | _ => l || r

def Expr.frontier (e : Expr) (feedback : Bool) : Bool := match e with
  | .g _ => true
  | _ => feedback

/-- Check the matrix and feedback rows in the same support calculus as a
    forward pivot. Only a separate operand tie can replace a matrix premise. -/
def Prog.forwardMarks (p : Prog) : Prepared (GOp → Bool) :=
  let rows := Expr.batch false Expr.feedbackStep Row.expr (fun r b => (r, r.expr.frontier b)) p.rows
  let marks := Expr.batch {} p.analyze (fun a : Row × Bool => a.1.expr)
    (fun a s => (a.1, a.2 && (s.read p.forward).positive)) rows
  let n := p.rows.length
  let index := buckets (fun a => a.1.tensor) n marks
  ⟨fun g => ((index[bucket n g.out]?.getD []).find? (fun a => a.1.matches g.out false)).any Prod.snd⟩

theorem Prog.forwardMarks_eq (p : Prog) (g : GOp) :
    p.forwardMarks.read g = (p.findRow g.out false).any fun r =>
      r.expr.frontier (r.expr.fold false Expr.feedbackStep) && (p.support p.forward r.expr).positive := by
  simp only [forwardMarks, Expr.batch_eq_map, List.map_map, findRow, buckets_get, Option.getD_some,
    List.find?_filter, List.find?_map, Function.comp_def]
  cases p.rows.find? _ <;> simp only [Option.map_none, Option.map_some, Option.any_none, Option.any_some,
    support_eq_capped, ← Expr.joint_read] <;> rfl

/-- Whether pass `pass`'s init row of op `g` is read through the master theorem: forward, a matrix
    or feedback row of positive support; backward, `bwdMarked`; gradient, a homogeneous chain, a Gaussian gate chain or a direct seed. -/
def Prog.markedTable (p : Prog) : Pass → Prepared (GOp → Bool)
  | .forward => p.atInit.forwardMarks
  | .backward =>
    let mark := p.atInit.bwdMarked
    let plain := p.plain
    ⟨fun g => plain && mark g⟩
  | .gradient => (p.atInit.gradientTable p.plain p.chainGauge).1
  | .change => ⟨fun _ => false⟩

@[macro_inline] def Prog.marked (p : Prog) (pass : Pass) : GOp → Bool :=
  (p.markedTable pass).read

/-- Per op, whether pass `pass` reads it through the master theorem; none outside the unshared, kink-free class. -/
def Prog.limitOps (p : Prog) (c : Cert) (pass : Pass) : List Bool :=
  if p.unshared && p.atInit.kinkFree then
    let mark := p.marked pass
    let eligible := Stream.eligible c p pass
    c.ops.map fun g => mark g && eligible.read g.out
  else List.replicate c.ops.length false

/-- The marks of `Prog.limitOps`; none where `c` does not compile. -/
def limitOps (c : Cert) (pass : Pass) : List Bool :=
  match compile c with
  | .ok p => p.limitOps c pass
  | .error _ => List.replicate c.ops.length false

/-- The first failed layout, pivot or continuity obligation. -/
def outsideClass (p : Prog) : String :=
  if !p.unshared then "an ill-formed program or a matrix used twice in one pass"
  else
    let init := p.atInit
    let eligible := init.forwardOk
    match (List.finRange init.instrs.length).find? (!eligible ·) with
    | some i => s!"instruction {i.val}: no positive forward pivot certificate"
    | none => if !init.readout.vjpFree then "the readout reads a VJP"
      else "a relu VJP's argument may have an atom at zero"

def gaugeRefusal (floor : Bool) : String :=
  if floor then
    "no input-gauge invariance certificate for a map with a fixed positive floor"
  else "no homogeneous chain for the row's exact gauge"

def Prog.liftRefusal (p : Prog) (fixed : Nat → Bool) (slots : Array GaugeCheck) : String :=
  let readout := p.readout.fold {} (gaugeStep fixed slots.size (slots[·]?.getD {}))
  match readout.reason with
  | some floor => gaugeRefusal floor
  | none => "the backward gauge lift excludes moment instructions and literal, moment or scalar-map reads"

/-- Why no backward edge is relabelled: `ub_lift` lifts the compiled program rescaled by `gaugeGain` at each feasible
    point, `compile_sound` (at `y`) ties that program to the engine's network and `row_tie_marked` each marked row's
    rule form to its gain, but the gain bound allows order-one logits, whose seed ℓ'(f) is correlated with the readout
    weights: that lift is unproved. -/
def bwdRefusal : String :=
  "the backward row's lift across the LP's feasible set is unproved (its gain bound allows order-one logits, whose " ++
    "seed is correlated with the readout)"

/-- `e` is a chain gradient row: the seed, a `bwdOk` G-var (`ok`) or a VJP of one, with no sum. -/
def Expr.chainRow (ok : Nat → Bool) : Expr → Bool
  | .mul (.c _) .seed => true
  | .g j => ok j
  | .vjp _ dy _ => dy.chainRow ok
  | _ => false

def Expr.chainStep (ok : Nat → Bool) (e : Expr) (x _y : Bool) : Bool := match e with
  | .vjp .. => x
  | _ => e.chainRow ok

theorem Expr.chainStep_eq (ok : Nat → Bool) (e : Expr) :
    e.fold false (chainStep ok) = e.chainRow ok := by
  induction e <;> simp only [fold, chainStep, *] <;> rfl

/-- For the rule tie only the cotangent spine matters: its VJP inputs need
    not be Gaussian. The limit mark independently checks support and kinks. -/
def spineStep (np : Nat) : StageTest Bool :=
  fun _ prior i => !i.mom && decide (i.scale < np) && i.input.chainRow prior

def spineAlgebra (np : Nat) : Stages.Algebra Bool Bool where
  z := false
  step a := Expr.chainStep (a[·]?.getD false)
  emit i v := !i.mom && decide (i.scale < np) && v
  stable := by
    intro a v e h l r
    cases e <;> try rfl
    case mul x y => cases x <;> cases y <;> rfl
    rename_i j
    have hj : j < a.size := h
    simp [Expr.chainStep, Expr.chainRow, Array.getElem?_push, hj, Nat.ne_of_lt hj]

def Prog.spineTable (p : Prog) := p.scan false (spineStep p.params.length)

def Prog.spineIndexed (p : Prog) := Stages.scan (spineAlgebra p.params.length) p

@[csimp] theorem Prog.spineTable_eq_indexed : Prog.spineTable = Prog.spineIndexed := by
  funext p
  symm
  apply Stages.scan_eq
  intro a i
  simp only [Stages.step, spineAlgebra, Expr.chainStep_eq, scanStep, spineStep]

def Prog.spine (p : Prog) (j : Nat) := p.spineTable[j]?.getD false

theorem Prog.spine_eq {p : Prog} {j : Nat} {i : Instr} (hi : p.instrs[j]? = some i) :
    p.spine j = (!i.mom && decide (i.scale < p.params.length) &&
      i.input.chainRow (fun k => if k < j then p.spine k else false)) :=
  p.scan_eq _ (spineStep p.params.length) hi

theorem Prog.spine_present {p : Prog} {j : Nat} (h : p.spine j = true) :
    ∃ i, p.instrs[j]? = some i := by
  cases hi : p.instrs[j]? with
  | none =>
    have hn : p.spineTable.size ≤ j := by
      simpa [spineTable, scan, scan_size] using List.getElem?_eq_none_iff.mp hi
    simp [spine, Array.getElem?_eq_none hn] at h
  | some i => exact ⟨i,rfl⟩

theorem Expr.chainRow_mono {f g : Nat → Bool} (h : ∀ i, f i = true → g i = true)
    (e : Expr) (he : e.chainRow f = true) : e.chainRow g = true := by
  induction e with
  | g i => exact h i he
  | vjp _ _ _ ih _ => exact ih he
  | mul x y _ _ => cases x <;> cases y <;> exact he
  | _ => exact he

theorem Expr.cot_chain {np nv fw : Nat} {f : Nat → Bool} {e : Expr}
    (h : e.cot np nv fw f = true) : e.chainRow f = true := by
  have base (x : Expr) (hx : x.cotBase np f = true) : x.chainRow f = true := by
    cases x with
    | g i => exact hx
    | mul a b => cases a <;> cases b <;> first | rfl | cases hx
    | _ => cases hx
  cases e with
  | vjp k d x => exact base d (Bool.and_eq_true_iff.mp h).1
  | _ => exact base _ h

/-- The structural tie retains every ordinary backward-eligible reference,
    including gates on nonhomogeneous sums. -/
theorem Prog.spine_of_bwdOk (p : Prog) (j : Nat) (h : p.bwdOk j = true) : p.spine j = true := by
  induction j using Nat.strongRecOn with
  | ind j ih =>
    rw [bwdOk] at h
    cases hi : p.instrs[j]? with
    | none => simp [hi] at h
    | some i =>
      simp only [hi, Bool.and_eq_true] at h
      rw [spine_eq hi, Bool.and_eq_true]
      have hs := of_decide_eq_true h.1
      refine ⟨by simp [hs.2.1, hs.2.2], Expr.chainRow_mono (fun k => ?_) _ (Expr.cot_chain h.2)⟩
      by_cases hk : k < j
      · simpa only [hk, ite_true] using ih k hk
      · simp [hk]

theorem Expr.chainRow_of_bwdOk {p : Prog} {e : Expr} (h : e.chainRow p.bwdOk = true) :
    e.chainRow p.spine = true :=
  e.chainRow_mono p.spine_of_bwdOk h

/-- The rule tie uses the original (not zero-masked) program. Resolve
    backward references once and share the row spines across all queries. -/
def Prog.tiedRows (p : Prog) : Prepared (String → Bool) :=
  let chains := p.spineTable
  let step := Expr.chainStep (chains[·]?.getD false)
  let n := p.rows.length
  let rows := Expr.batch false step Row.expr (fun r b => (r, b)) p.rows
  let index := buckets (fun a => a.1.tensor) n rows
  ⟨fun t => ((index[bucket n t]?.getD []).find? (fun a => a.1.tensor == t && a.1.backward == true)).any Prod.snd⟩

theorem Prog.tiedRows_eq (p : Prog) (t : String) :
    p.tiedRows.read t = (p.findRow t true).any (·.expr.chainRow p.spine) := by
  simp only [tiedRows, Expr.batch_eq_map, findRow, Row.matches, buckets_get, Option.getD_some,
    List.find?_filter, List.find?_map, Function.comp_def, Expr.chainStep_eq]
  cases p.rows.find? _ <;> rfl

def tieCheck (tied rows : String → Bool) (g : GOp) := tied g.out && rows g.out

/-- Tie the original cotangent spine to the rules on its live path alone. -/
@[macro_inline] def Prog.gradTie (p : Prog) (c : Cert) : GOp → Bool :=
  let tied := members (p.tie c)
  let rows := p.tiedRows
  tieCheck tied rows.read

/-- The rule tie is for a straight-line cotangent, not a sum over layers. -/
def gradientReport (c : Cert) (p init : Prog) : List Bool × String :=
  if c.streams.isEmpty then
    let choice := init.gradientTable p.plain (p.plain && init.bwdGauge)
    let grads := c.ops.map choice.1.read
    let tied := p.gradTie c
    let grad := grads.zipWith (· && tied ·) c.ops
    let why := if grad.any id then ""
      else if grads.any id then "no eligible init output cotangent is tied to its rules' form"
      else choice.2
    (grad, why)
  else ([], "no unrolled cotangent sum and rule-form tie for stream gradients")

/-- The base constants (by index) whose factors `Expr.facK` multiplies, with multiplicity, `tg` a G-var's. -/
def Expr.atoms (tg : Nat → List Nat) : Expr → List Nat
  | .g j => tg j
  | .c q => [q]
  | .mul x y => x.atoms tg ++ y.atoms tg
  | .act _ x => x.atoms tg
  | .vjp _ dy _ => dy.atoms tg
  | _ => []

/-- G-var `j`'s base constants (`Prog.gainK`'s): its matrix's and its input's. -/
def Prog.gainAtoms (p : Prog) (j : Nat) : List Nat :=
  match p.instrs[j]? with
  | none => []
  | some ins => ins.scale :: ins.input.atoms fun i => if _ : i < j then p.gainAtoms i else []
termination_by j
decreasing_by assumption

/-- The logits' base constants: the readout's and its input's. -/
def Prog.logitAtoms (p : Prog) : List Nat := p.scale :: p.readout.atoms p.gainAtoms

/-- The constant a fixed factor adds to a gauge (`factor`'s fixed case); 0 for a multiplier variable or none. -/
def fixedFactor (c : Cert) (g : GOp) : Rat :=
  match g.factor with
  | some (some e) => (along c e).getD 0
  | _ => 0

/-- The factor list as a sum circuit. A G-var references the circuit already built
    for its stage; neither a shared operand nor its multiplicity is copied. -/
def Expr.circuit (tg : Nat → Expr) : Expr → Expr :=
  Expr.fold .seed fun e l r => match e with
  | .g j => tg j
  | .c q => .c q
  | .mul .. => .mul l r
  | .act .. | .vjp .. => l
  | _ => .seed

def circuitTest : StageTest Expr :=
  fun _ prior i => .mul (.c i.scale) (i.input.circuit prior)

def circuitAlgebra : Stages.Algebra Expr Expr where
  z := .seed
  step a e l _r := match e with
    | .g j => a[j]?.getD .seed
    | .c q => .c q
    | .mul .. => .mul l _r
    | .act .. | .vjp .. => l
    | _ => .seed
  emit i v := .mul (.c i.scale) v
  stable := by
    intro a v e h l r
    cases e <;> try rfl
    rename_i j
    have hj : j < a.size := h
    simp [Array.getElem?_push, hj, Nat.ne_of_lt hj]

def Prog.circuits (p : Prog) := p.scan .seed circuitTest

def Prog.circuitIndexed := Stages.scan circuitAlgebra

@[csimp] theorem Prog.circuits_eq : Prog.circuits = Prog.circuitIndexed := by
  funext p
  symm
  apply Stages.scan_eq
  intro a i
  rfl

def Prog.logitCircuit (p : Prog) : Expr :=
  let stages := p.circuits
  .mul (.c p.scale) (p.readout.circuit (stages[·]?.getD .seed))

@[macro_inline] def Prog.multiplicities (p : Prog) : Nat → Nat :=
  Counts.total p.params.length p.logitCircuit

/-- Parameter `q`'s gauge as a linear form, less `fixedFactor`. -/
def gaugeFrom (op : String → Option GOp) (variableOf : String → String → Option Nat)
    (q : String) : Option Solver.Form := do
  let g ← op q
  let s ← variableOf "sigma" q
  match g.factor with
  | some Option.none => (variableOf "alpha" g.out).map fun a => [(s, 1), (a, 1)]
  | _ => pure [(s, 1)]

def gaugeForm (c : Cert) : String → Option Solver.Form :=
  gaugeFrom (fun q => c.ops.find? (·.param == some q)) (varOf c)

/-- Bucket the two first-match searches once per certificate. -/
def indexedGaugeTable (c : Cert) : Prepared (String → Option Solver.Form) :=
  ⟨let n := c.ops.length
   let ops := buckets (fun g : GOp => g.param.getD "") n c.ops
   gaugeFrom (fun q => (ops[bucket n q]?.getD []).find? (·.param == some q))
     (varIndex c).read⟩

@[macro_inline] def indexedGauge (c : Cert) : String → Option Solver.Form :=
  (indexedGaugeTable c).read

def weighted (count : Nat) (g : Option Solver.Form) : Option Solver.Form :=
  if count = 0 then some [] else g.map fun f => f.map fun t => (t.1, count * t.2)

/-- The logits' gauge, in parameter order. The extra slot fails if any used index is out of range. -/
def gainForm (c : Cert) (p : Prog) : Option Solver.Form :=
  let counts := p.atInit.multiplicities
  let param := p.params.toArray
  let form := indexedGauge c
  let terms := (List.range (p.params.length + 1)).map fun i => weighted (counts i) (param[i]?.bind form)
  if terms.all Option.isSome then some (terms.flatMap (·.getD [])) else none

/-- `f` and `g` are the same linear form. -/
def sameForm (f g : Solver.Form) : Bool := (Solver.clean (f ++ g.map fun e => (e.1, -e.2))).isEmpty

/-- The backward route: the first `ub` line on the logits' gain form (`gainForm`), and the ops `limitOps` marks
    backward; none outside the unshared, kink-free class or without such a bound. -/
def bwdRoute (c : Cert) (p : Prog) : Option (Nat × List Bool) :=
  if c.streams.isEmpty && p.plain && p.unshared && p.atInit.kinkFree then
    (gainForm c p).bind fun f => (c.ubs.findIdx? (sameForm ·.1 f)).map (·, p.limitOps c .backward)
  else none

/-- Match a forward claim to the instruction at its output: the same matrix,
    scale index and input row. An alias alone cannot discharge a claim.
    Intern the two sets of roots once, including unequal comparisons. -/
def Prog.forwardTies (p : Prog) (init : Prog) (c : Cert) : Prepared (GOp → Bool) :=
  let names := p.instrs.foldl (fun s i => Intern.classify s i.input) Intern.empty
  let names := p.rows.foldl (fun s r => Intern.classify s r.expr) names
  let rows := p.findRow
  let outputs := init.findRow
  let ins := p.instrs.toArray
  let mat := paramIndex p.mats
  let scale := paramIndex p.params
  let forms := indexedGauge c
  let point := c.lp.point.toArray
  ⟨fun g => match g.param, g.ins, outputs g.out false with
    | some q, [x], some ⟨_, _, .g j⟩ =>
      (ins[j]?).any fun i => mat q i.mat && scale q i.scale &&
        (rows x false).any (fun r => Intern.equalRows names [r] [{r with expr := i.input}]) &&
        (size c g "pin").toOption == some 1 &&
        (forms q).any fun f => Solver.eval f (point[·]?.getD 0) + fixedFactor c g == -1/2
    | _, _, _ => false⟩

/-- The gauge scan diagnoses the backward lift only. Output cotangents are
    candidates until the update reader checks their premise. -/
def limitOf (c : Cert) (r : Except Refusal Prog) : Limit × String :=
  match r with
  | .error e => ({ why := e, gradWhy := e }, e)
  | .ok p =>
    let init := p.atInit
    if p.unshared && init.kinkFree then
      let fwd := init.forwardMarks.read
      let eligible := Stream.slice c p
      let marks := (c.ops.map fun g => fwd g && eligible.read g.out).toArray
      let independent := c.indep.toArray
      let mask := (List.range c.ops.length).map fun i =>
        marks[i]?.getD false && !(independent[i]?.getD false)
      let grad := gradientReport c p init
      let why := if p.plain then bwdRefusal else
        let fixed := init.steady
        init.liftRefusal fixed (init.scaleTable fixed)
      let base := if mask.any id then "" else "no op's init forward row is read through the master theorem"
      let openRow := !c.streams.isEmpty && c.ops.any (fun g => fwd g && !eligible.read g.out)
      let forwardWhy := if openRow then
          "no exact gauge across the stream carry" ++ (if base.isEmpty then "" else "; " ++ base)
        else base
      let operands := (c.ops.map (p.forwardTies init c).read).toArray
      ({ mask, operands, why := forwardWhy, grad := grad.1, gradWhy := grad.2 }, why)
    else
      let why := outsideClass p
      ({ why, gradWhy := why }, why)

/-- The backward route, decided after the solve (`Solved.lift`); no row's check reads it, so it never changes which rows
    hold. `bwdRoute`'s bound, with no op marked until that link is proved (`bwdRefusal`). -/
def bwdLift (c : Cert) (r : Except Refusal Prog) (why : String := (limitOf c r).2) : Lift :=
  { route := (r.toOption.bind (bwdRoute c)).map fun (j, _) => (j, []), why }

/-- `c` with its forward limit mask, and beside it (never inside it, so no check reads it) its backward lift: one
    compile. -/
def withLimit (c : Cert) : Cert × Lift :=
  let r := compile c
  let result := limitOf c r
  ({ c with limit := result.1 }, bwdLift c r result.2)

end TensorEngine.Core.Netsor
