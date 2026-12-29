/- Which ops' init rows the master theorem reads at a compiled program (`Core/Netsor.lean`), per pass, in the program's
   unshared, kink-free Gaussian class. Forward: a square layer's pre-activation, a G-var that is a homogeneous composition
   of columns, products and relus. Backward: the transposed G-var of a matrix whose backward instruction reads the
   readout's seed, an earlier such G-var, or the VJP of either at a Gaussian pre-activation (the op's backward call's
   result), on a positively homogeneous chain (`Prog.bwdHom`), and the readout's own row `κ · seed`. Forward, the
   checker replaces the forward independence premises there (`restsOn`) by the stated Gaussian init draws; backward, a
   report relabels a marked edge's random backward independence after the solve (`bwdLift`, `relabel`); gradient, the
   update-attainment decision reads a marked op's output gradient as attained under them (`gradNode`) where its row is
   tied to its rules' form (`Prog.gradTie`). Soundness and the gauge lift: `Proofs/Core/Netsor{Limit,Backward,Grad}`. -/
import TensorEngine.Core.NetsorCount
import TensorEngine.Core.NetsorRowTie
import TensorEngine.Core.NetsorStages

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

def scaleTest (steady : Nat → Bool) : StageTest Bool :=
  fun j prior i => !i.mom && i.input.homog j steady && i.input.path prior

def Prog.scaleTable (p : Prog) : Array Bool := p.scan false (scaleTest p.steady)

def scaleAlgebra (fixed : Nat → Bool) : Stages.Algebra Bool ((Bool × Bool) × Bool) where
  z := ((false,false),true)
  step a e x y :=
    (Expr.gradeStep a.size fixed e x.1 y.1, Expr.pathStep (a[·]?.getD false) e x.2 y.2)
  emit i p := !i.mom && p.1.2 && p.2
  stable := by
    intro a v e h l r
    cases e <;> try rfl
    case act k _ => cases k <;> rfl
    rename_i j
    have hj : j < a.size := h
    simp only [Expr.gradeStep, Expr.pathStep, Array.size_push, Array.getElem?_push, Nat.ne_of_lt hj, ite_false,
      decide_eq_true hj, decide_eq_true (Nat.lt_succ_of_lt hj)]

theorem scaleAlgebra_eq (a : Array Bool) (fixed : Nat → Bool) (e : Expr) :
    e.fold (scaleAlgebra fixed).z ((scaleAlgebra fixed).step a) =
      (e.grade a.size fixed, e.path (a[·]?.getD false)) := by
  unfold Expr.grade Expr.path
  unfold scaleAlgebra
  induction e <;> simp only [Expr.fold, *]

def Prog.scaleIndexed (p : Prog) := Stages.scan (scaleAlgebra p.steady) p

@[csimp] theorem Prog.scaleTable_eq_indexed : Prog.scaleTable = Prog.scaleIndexed := by
  funext p
  symm
  apply Stages.scan_eq
  intro a i
  rw [Stages.step, scaleAlgebra_eq, Expr.grade_eq]
  rfl

def Prog.scales (p : Prog) (j : Nat) : Bool := p.scaleTable[j]?.getD false

/-- Every forward matrix up to `j` reads a homogeneous map of the G-vars before it. -/
def Prog.homog (p : Prog) (j : Nat) : Bool :=
  let stages := p.instrs.toArray
  (List.range (j + 1)).all fun i => !decide (i < p.forward) || (stages[i]?).all fun ins => ins.mom || ins.input.homog i

def Expr.gaugeBoundStep (e : Expr) (x y : Bool × Gates) : Bool × Gates := match e with
  | .lit _ => (true, {})
  | .g j => (false, ⟨j+1,true⟩)
  | .c _ | .v _ => (false, {})
  | .mul .. => (x.1 && y.1, x.2.both y.2)
  | .act .relu _ => x
  | .act _ _ | .map .. => (x.1, ⟨0,x.1⟩)
  | .add .. => (x.1 && y.1, ⟨0,x.1 && y.1⟩)
  | _ => (false, ⟨0,false⟩)

def Expr.gaugeBound : Expr → Bool × Gates := Expr.fold (false,{}) gaugeBoundStep

theorem Expr.gaugeBound_eq (e : Expr) (b : Nat) :
    (e.gaugeBound.1, e.gaugeBound.2.allows b) = e.grade b (fun _ => false) := by
  unfold gaugeBound grade
  induction e with
  | act k _ ih =>
    cases k <;> rw [Expr.fold, Expr.fold, ← ih] <;> simp [gaugeBoundStep, gradeStep, Gates.allows]
    · rfl
    · intro h; cases h
    · intro h; cases h
  | add x y ix iy | mul x y ix iy =>
    rw [Expr.fold, Expr.fold, ← ix, ← iy]
    simp only [gaugeBoundStep, gradeStep, Gates.both_eq]
    try simp [Gates.allows]
  | map _ _ ih =>
    rw [Expr.fold, Expr.fold, ← ih]
    simp [gaugeBoundStep, gradeStep, Gates.allows]
  | g j =>
    by_cases hj : j < b
    · simp [fold, gaugeBoundStep, gradeStep, Gates.allows, hj, show j + 1 ≤ b from hj]
    · simp [fold, gaugeBoundStep, gradeStep, Gates.allows, hj, show ¬j + 1 ≤ b from hj]
  | _ => simp [Expr.fold, gaugeBoundStep, gradeStep, Gates.allows]

theorem Expr.gaugeBound_allows (e : Expr) (b : Nat) : e.gaugeBound.2.allows b = e.homog b := by
  have h := e.gaugeBound_eq b
  rw [grade_eq] at h
  exact congrArg Prod.snd h

def Prog.homogIndexed (p : Prog) (j : Nat) : Bool :=
  let slots := (Expr.batch (false,{}) Expr.gaugeBoundStep Instr.input (fun i a => (i.mom,a.2)) p.instrs).toArray
  (List.range (j+1)).all fun i => !decide (i < p.forward) || slots[i]?.all fun s => s.1 || s.2.allows i

@[csimp] theorem Prog.homog_eq_indexed : Prog.homog = Prog.homogIndexed := by
  funext p j
  simp only [homog, homogIndexed, Expr.batch_eq_map, List.getElem?_toArray, List.getElem?_map]
  congr 1
  funext i
  cases p.instrs[i]? with
  | none => rfl
  | some ins =>
    simp only [Option.map_some, Option.all_some]
    rw [← Expr.gaugeBound_allows]
    rfl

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
          · intro h; cases h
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

def Row.matches (name : String) (bw : Bool) (r : Row) : Bool := r.tensor == name && r.backward == bw

@[macro_inline] def Prog.findRow (p : Prog) : String → Bool → Option Row :=
  let n := p.rows.length
  let a := buckets Row.tensor n p.rows
  fun name bw => (a[bucket n name]?.getD []).find? (fun r => Row.matches name bw r)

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
    restricts consumption to a chain with the compiled readout's scale. -/
def Prog.seedMarked (p : Prog) : GOp → Bool :=
  let rows := p.findRow
  let drawn := members (p.mats ++ p.vecs)
  fun g => g.param.any drawn &&
    ((rows g.out true).map Row.expr).any fun e =>
      (e.init p.zeroVec).support (fun _ => .unknown) (fun _ => .unknown) p.params.length .diffuse == .diffuse

/-- All direct-seed queries use the same zero mask and seed law. Keep the
    first-match semantics of `findRow` on the annotated rows. -/
def Prog.seedIndexedTable (p : Prog) : Prepared (GOp → Bool) :=
  ⟨let n := p.rows.length
   let step := Expr.supportStep (fun _ => .unknown) (fun _ => .unknown) p.params.length .diffuse
   let rows := Expr.batch .unknown step Row.expr (fun r a => (r, a)) p.atInit.rows
   let index := buckets (fun a => a.1.tensor) n rows
   let drawn := members (p.mats ++ p.vecs)
   fun g => g.param.any drawn &&
     ((index[bucket n g.out]?.getD []).find? (fun a => a.1.tensor == g.out && a.1.backward == true)).any
       (fun a => a.2 == .diffuse)⟩

@[macro_inline] def Prog.seedIndexed (p : Prog) : GOp → Bool :=
  (Prog.seedIndexedTable p).read

@[csimp] theorem Prog.seedMarked_eq_indexed : Prog.seedMarked = Prog.seedIndexed := by
  funext p g
  simp only [seedMarked, seedIndexed, seedIndexedTable, Row.matches, Expr.batch_eq_map, atInit, List.map_map, findRow, buckets_get,
    Option.getD_some, List.find?_filter, List.find?_map, Function.comp_def, Expr.support]
  cases p.rows.find? _ <;> rfl

/-- The extra premise for the bounded-logits lift: exact scaling of a moment-free
    chain, including its readout. The direct seed at init does not need this premise. -/
def Prog.chainGauge (p : Prog) : Bool :=
  p.plain && p.atInit.homog p.forward && p.atInit.readout.homog p.forward

/-- A drawn parameter's output gradient on a homogeneous chain. -/
def Prog.gradMarkedTable (p : Prog) : Prepared (GOp → Bool) :=
  ⟨let eligible := p.homRow
   let rows := p.findRow
   let drawn := members (p.mats ++ p.vecs)
   fun g => match g.param with
   | some q => drawn q &&
     (rows g.out true).any (eligible ·.expr)
   | none => false⟩

@[macro_inline] def Prog.gradMarked (p : Prog) : GOp → Bool :=
  (Prog.gradMarkedTable p).read

/-- Whether pass `pass`'s init row of op `g` is read through the master theorem: forward, a homogeneous G-var below the
    forward pass's end; backward, `bwdMarked`; gradient, a homogeneous chain or direct seed. -/
def Prog.markedTable (p : Prog) : Pass → Prepared (GOp → Bool)
  | .forward =>
    let init := p.atInit
    let rows := init.findRow
    let table := init.scaleTable
    ⟨fun g => match rows g.out false with
      | some ⟨_, _, .g j⟩ => decide (j < p.forward) && table[j]?.getD false
      | _ => false⟩
  | .backward =>
    let mark := p.atInit.bwdMarked
    let plain := p.plain
    ⟨fun g => plain && mark g⟩
  | .gradient => if p.chainGauge then p.atInit.gradMarkedTable else ⟨p.seedMarked⟩
  | .change => ⟨fun _ => false⟩

@[macro_inline] def Prog.marked (p : Prog) (pass : Pass) : GOp → Bool :=
  (p.markedTable pass).read

/-- Per op, whether pass `pass` reads it through the master theorem; none outside the unshared, kink-free class. -/
def Prog.limitOps (p : Prog) (c : Cert) (pass : Pass) : List Bool :=
  if p.unshared && p.atInit.kinkFree then c.ops.map (p.marked pass)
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

/-- A gauge failure on this path, distinguishing a fixed floor from
    other non-homogeneous maps. Only G-var edges carry a prior refusal. -/
structure GaugeCheck where
  grade : Bool × Bool := (false,false)
  floor : Bool := false
  prior : Option Bool := none

def GaugeCheck.reason (x : GaugeCheck) : Option Bool :=
  if x.grade.2 then x.prior else some x.floor

def diagnose (fixed : Nat → Bool) : Stages.Algebra GaugeCheck GaugeCheck where
  z := {}
  step a e l r :=
    { grade := Expr.gradeStep a.size fixed e l.grade r.grade
      floor := match e with
        | .map .. => !l.grade.1
        | .act .. => l.floor
        | .add .. | .mul .. | .vjp .. => l.floor || r.floor
        | _ => false
      prior := match e with
        | .g j => a[j]?.bind GaugeCheck.reason
        | .mul .. => l.prior.or r.prior
        | .act .relu _ => l.prior
        | _ => none }
  emit i x := if i.mom then {grade := (true,true)} else x
  stable := by
    intro a v e h l r
    cases e <;> try rfl
    case act k _ => cases k <;> rfl
    rename_i j
    have hj : j < a.size := h
    simp only [Expr.gradeStep, Array.size_push, Array.getElem?_push, Nat.ne_of_lt hj, ite_false,
      decide_eq_true hj, decide_eq_true (Nat.lt_succ_of_lt hj)]

def Prog.blocked (p : Prog) : Option (GaugeCheck × Nat) :=
  let slots := Stages.scan (diagnose p.steady) p
  (slots.toList.take p.forward).zipIdx.find? fun (x, _) => !x.grade.2

def Prog.liftRefusal (p : Prog) : String :=
  let a := diagnose p.steady
  let slots := Stages.scan a p
  match (p.readout.fold a.z (a.step slots)).reason with
  | some floor => gaugeRefusal floor
  | none => "the backward gauge lift excludes moment instructions and literal, moment or scalar-map reads"

/-- A skipped forward matrix is reported even when earlier rows are marked. -/
def Prog.forwardWhy (p : Prog) (mask : List Bool) : String :=
  match p.blocked with
  | some (i, j) => s!"instruction {j}: {gaugeRefusal i.floor}"
  | none => if mask.any id then "" else "no op's init forward row is read through the master theorem"

/-- Why the compiled `r` reads no op through the master theorem (`none`: it is in the unshared, kink-free class). -/
def outside : Except Refusal Prog → Option String
  | .error e => some e
  | .ok p => if p.unshared && p.atInit.kinkFree then none else some (outsideClass p)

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

def tieCheck (c : Cert) (rows : String → Bool) (tied : Bool) (g : GOp) :=
  tied && readsFrom c g.out && rows g.out

/-- The row tie at op `g`'s output gradient: `Prog.tie` holds, every backward call downstream of `g.out` reads
    (`readsFrom`) and its gradient row is a chain, so its rules' form is its base constants' gauges (`bwdForm_eval`). -/
@[macro_inline] def Prog.gradTie (p : Prog) (c : Cert) : GOp → Bool :=
  let tied := p.tie c
  let rows := p.tiedRows
  fun g => tieCheck c rows.read tied g

/-- The forward mask over the compiled `r` (a row at an op shown independent is not read through the master theorem: the
    core shows its premises) and the gradient mask (a homogeneous chain or direct seed, with `Prog.gradTie`), each with why it
    is empty. -/
def limitOf (c : Cert) (r : Except Refusal Prog) : Limit :=
  match r with
  | .error e => { why := e, gradWhy := e }
  | .ok p =>
    if p.unshared && p.atInit.kinkFree then
      let marks := (p.limitOps c .forward).toArray
      let independent := c.indep.toArray
      let mask := (List.range c.ops.length).map fun i =>
        marks[i]?.getD false && !(independent[i]?.getD false)
      let grads := p.limitOps c .gradient
      let tied := p.gradTie c
      let grad := grads.zipWith (· && tied ·) c.ops
      { mask, why := p.atInit.forwardWhy mask,
        grad, gradWhy := if grad.any id then ""
          else if grads.any id then "no init gradient the master theorem reads is tied to its rules' form"
          else if !p.plain then "no direct seed; " ++ p.atInit.liftRefusal
          else "no parameter's init gradient is read through the master theorem" }
    else { why := outsideClass p, gradWhy := outsideClass p }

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
   let m := c.vars.size
   let ops := buckets (fun g : GOp => g.param.getD "") n c.ops
   let vars := buckets (fun v : (String × String) × Nat => v.1.2) m c.vars.toList.zipIdx
   gaugeFrom (fun q => (ops[bucket n q]?.getD []).find? (·.param == some q))
     fun k t => ((vars[bucket m t]?.getD []).find? fun v => v.1.1 == k && v.1.2 == t).map Prod.snd⟩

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
  if p.unshared && p.atInit.kinkFree && p.plain then
    (gainForm c p).bind fun f => (c.ubs.findIdx? (sameForm ·.1 f)).map (·, p.limitOps c .backward)
  else none

/-- The backward route, decided after the solve (`Solved.lift`); no row's check reads it, so it never changes which rows
    hold. `bwdRoute`'s bound, with no op marked until that link is proved (`bwdRefusal`). -/
def bwdLift (c : Cert) (r : Except Refusal Prog) : Lift :=
  { route := (r.toOption.bind (bwdRoute c)).map fun (j, _) => (j, []), why := (outside r).getD
      (match r with | .ok p => if p.plain then bwdRefusal else p.atInit.liftRefusal | _ => bwdRefusal) }

/-- `c` with its forward limit mask, and beside it (never inside it, so no check reads it) its backward lift: one
    compile. -/
def withLimit (c : Cert) : Cert × Lift :=
  let r := compile c
  ({ c with limit := limitOf c r }, bwdLift c r)

end TensorEngine.Core.Netsor
