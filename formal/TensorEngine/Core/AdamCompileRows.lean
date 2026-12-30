/- The open row program. Finite, but lazy: do not materialize V*d embedding
   columns or p*q matrix tiles (let alone one copy per position) on a check.
   Stage dependencies are typed. The same key (i,a,b) is used for forward,
   transpose and the gradient, including for non-square matrices.
   Head denotes a link request to the fixed-channel compiler, not a free
   random input. The standalone compiler refuses unresolved links. -/
import TensorEngine.Core.AdamCompile

namespace TensorEngine.Core.AdamCompile

inductive Phase (n : Nat) where
  | aux (b : Fin n)
  | value
  | cot
  | dual (b : Fin n)
  | edge (second : Bool)
deriving DecidableEq, Repr

namespace Plan

variable (p : Plan)
abbrev Key := Fin p.layers.size
abbrev Pos := Fin p.run.ids.size

def layer (i : p.Key) := p.layers[i]
def width (i : p.Key) := (p.layer i).y.channels p.run.seq
def fan (i : p.Key) (second : Bool := false) : Nat :=
  (((p.layer i).xs[second.toNat]?).map (Shape.channels p.run.seq)).getD 0

/-- Common padded address space; all contractions are restricted to the
    actual fan. Fixed columns (including vocabulary) are not growing axes. -/
def cap : Nat := p.largest + 1

abbrev Col := Fin p.cap
abbrev Tile := p.Key × p.Col × p.Col
abbrev Tag := p.Key × p.Pos × p.Col × Phase p.cap

def group (k : p.Tile) : Group := (p.layer k.1).group

/-- Match checkGroup on the live bank: matrices at linear maps and
    vectors at lookups, gains and readouts. -/
def bank (k : p.Tile) (matrix : Bool) : Units :=
  units (p.layer k.1).initPower matrix (!matrix && (p.layer k.1).op == .readout)

def rank (a : p.Tag) : Nat :=
  let i := a.1.val
  let d := p.layers.size
  let rev := 2*d + 3*(d-1-i)
  match a.2.2.2 with
  | .aux _ => 2*i
  | .value => 2*i+1
  | .cot => rev
  | .dual _ => rev+1
  | .edge _ => rev+2

abbrev Before (r : Nat) := {a : p.Tag // p.rank a < r}

/-- Parent index by *operand*, not a membership lookup (x*x has two edges). -/
def parent (i : p.Key) (b : Bool) : Option (Fin i.val) := do
  let j ← (p.layer i).parents[b.toNat]?
  if h : j < i.val then return ⟨j,h⟩ else none

def up {i : p.Key} (j : Fin i.val) : p.Key := ⟨j.val, Nat.lt_trans j.isLt i.isLt⟩

/-- Syntactic row language over earlier tags. CE reads all class moments;
    the cutoff is the true vocabulary, not the padded address space. -/
inductive E (r : Nat) where
  | get (a : p.Before r)
  | mom (a : p.Before r)
  | vec (k : p.Tile)
  | lit (v : Rat)
  | mul (e f : E r)
  | sum {n : Nat} (es : Fin n → E r)
  | silu (e : E r)
  | slope (e : E r)
  | rms (i : p.Key) (e : E r)
  | ce (last a : p.Col) (target : Nat) (m : p.Col → p.Before r)

/-- A local bundled kernel only sees the panel of each operand, and
    (backward only) the panel of incoming cotangents at this site.
    No moment, weight or other information about the growing row. -/
structure Port (r : Nat) where
  site : p.Key
  kind : String
  bound : (p.layer site).op = .head kind
  pos : p.Pos
  channel : p.Col
  edge : Option Bool
  input : Bool → p.Pos → p.Col → p.E r
  incoming : p.Pos → p.Col → p.E r

inductive Line (r : Nat) where
  | row (e : p.E r)
  | fwd (k : p.Tile) (e : p.E r)
  | bwd (k : p.Tile) (e : p.E r)
  | mom (e f : p.E r)
  | port (q : p.Port r)

variable {p} {r : Nat}

def plus (x y : p.E r) : p.E r := .sum (n := 2) fun j => if j.val == 0 then x else y
def scale (s : Rat) (x : p.E r) : p.E r := .mul (.lit s) x

def total (d : Nat) (f : p.Col → p.E r) : p.E r :=
  .sum fun j : p.Col => if j.val < d then f j else .lit 0

variable (p)

def zero : p.Col := ⟨0, Nat.succ_pos _⟩

def input (i : p.Key) (h : 2*i.val ≤ r) (b : Bool) (x : p.Pos) (a : p.Col) : p.E r :=
  match p.parent i b with
  | none => .lit 0
  | some j => .get ⟨(p.up (i := i) j,x,a,.value), by
      change 2*j.val+1 < r
      omega⟩

def fAux (i : p.Key) (x : p.Pos) (a b : p.Col) : p.Line (2*i.val) :=
  let l := p.layer i
  let y := p.input i (Nat.le_refl _) false x
  match l.op with
  | .linear => .fwd (i,a,b) (scale l.group.scale (y b))
  | .rms => .mom (y a) (y a)
  | .readout => .mom (scale l.group.scale
      (total (p.fan i) fun j => .mul (.vec (i,a,j)) (y j))) (.lit 1)
  | _ => .row (.lit 0)

def inv (i : p.Key) (x : p.Pos) (h : 2*i.val < r) : p.E r :=
  .rms i (scale (1 / (p.width i : Rat))
    (total (p.width i) fun j => .mom ⟨(i,x,j,.aux p.zero), h⟩))

def forward (i : p.Key) (x : p.Pos) (a : p.Col) : p.Line (2*i.val+1) :=
  let l := p.layer i
  let y := p.input i (Nat.le_succ _)
  let u := y false x a
  let v := y true x a
  match h : l.op with
  | .lookup => .row (scale l.group.scale (total (p.fan i) fun j =>
      if j.val == p.run.ids[x] then .vec (i,j,a) else .lit 0))
  | .linear => .row (total (p.fan i) fun j => .get ⟨(i,x,a,.aux j), Nat.lt_succ_self _⟩)
  | .readout => .row (.mom ⟨(i,x,a,.aux p.zero), Nat.lt_succ_self _⟩)
  | .rms => .row (.mul (.vec (i,a,p.zero)) (.mul (p.inv i x (Nat.lt_succ_self _)) u))
  | .silu => .row (.silu u)
  | .mul => .row (.mul u v)
  | .add => .row (plus u v)
  | .head k => .port ⟨i,k,h,x,a,none,y,fun _ _ => .lit 0⟩

def back (i : p.Key) := 2*p.layers.size + 3*(p.layers.size-1-i.val)

/-- Reverse fan-in. Count every use, including both slots of a shared operand. -/
def contribution (i j : p.Key) (b : Bool) (x : p.Pos) (a : p.Col) : p.E (p.back i) :=
  if h : i.val < j.val then
    if (p.layer j).parents[b.toNat]? == some i.val then
      .get ⟨(j,x,a,.edge b), by
        change p.back j + 2 < p.back i
        unfold back
        omega⟩
    else .lit 0
  else .lit 0

def consumers (i : p.Key) : Array (p.Key × Bool) := p.adj.getD i.val #[]

def cot (i : p.Key) (x : p.Pos) (a : p.Col) : p.E (p.back i) :=
  if (p.layer i).op == .readout then
    let last : p.Col := ⟨min (p.width i - 1) (p.cap - 1), by have := p.zero.isLt; omega⟩
    scale (1 / (p.run.ids.size : Rat)) (.ce last a (p.run.targets.getD x.val 0) fun j =>
      ⟨(i,x,j,.aux p.zero), by change 2*i.val < p.back i; unfold back; omega⟩)
  else
    let uses := p.consumers i
    .sum fun k : Fin uses.size => p.contribution i uses[k].1 uses[k].2 x a

def dual (i : p.Key) (x : p.Pos) (a b : p.Col) : p.Line (p.back i+1) :=
  let l := p.layer i
  let dy : p.E (p.back i+1) := .get ⟨(i,x,a,.cot), Nat.lt_succ_self _⟩
  match l.op with
  | .linear => .bwd (i,a,b) (scale l.group.scale dy)
  | .rms => .mom (.mul (.vec (i,a,p.zero)) dy)
      (p.input i (by unfold back; omega) false x a)
  | _ => .row (.lit 0)

def incoming (i : p.Key) (x : p.Pos) (a : p.Col) : p.E (p.back i+2) :=
  .get ⟨(i,x,a,.cot), by change p.back i < p.back i+2; omega⟩

def edge (i : p.Key) (x : p.Pos) (a : p.Col) (b : Bool) : p.Line (p.back i+2) :=
  let l := p.layer i
  let y := p.input (r := p.back i+2) i (by unfold back; omega)
  let dy := p.incoming i x a
  match h : l.op with
  | .lookup => .row (.lit 0)
  | .linear => .row (total (p.width i) fun j => .get ⟨(i,x,j,.dual a), Nat.lt_succ_self _⟩)
  | .readout => .row (scale l.group.scale (total (p.width i) fun j =>
      .mul (.vec (i,j,a)) (p.incoming i x j)))
  | .rms =>
    let s := p.inv (r := p.back i+2) i x (by unfold back; omega)
    let dot := scale (-1 / (p.width i : Rat)) (total (p.width i) fun j =>
      .mom ⟨(i,x,j,.dual p.zero), Nat.lt_succ_self _⟩)
    .row (.mul s (plus (.mul (.vec (i,a,p.zero)) dy)
      (.mul (y false x a) (.mul (.mul s s) dot))))
  | .silu => .row (.mul dy (.slope (y false x a)))
  | .add => .row dy
  | .mul => .row (.mul dy (y (!b) x a))
  | .head k => .port ⟨i,k,h,x,a,some b,y,p.incoming i⟩

def code : (a : p.Tag) → p.Line (p.rank a)
  | (i,x,a,.aux b) => p.fAux i x a b
  | (i,x,a,.value) => p.forward i x a
  | (i,x,a,.cot) => .row (p.cot i x a)
  | (i,x,a,.dual b) => p.dual i x a b
  | (i,x,a,.edge b) => p.edge i x a b

def endRank : Nat := 5*p.layers.size+1

def signal (i : p.Key) (x : p.Pos) (a : p.Col) : p.E p.endRank :=
  .get ⟨(i,x,a,.cot), by change p.back i < p.endRank; unfold endRank back; omega⟩

/-- One pair of outer factors per position. Unused padding has zero
    gradient; the selector in lookup is per token (repetition allowed). -/
def grad (matrix : Bool) (k : p.Tile) (x : p.Pos) : p.E p.endRank × p.E p.endRank :=
  let (i,a,b) := k
  let l := p.layer i
  let dy := p.signal i x
  let y := p.input (r := p.endRank) i (by unfold endRank; omega) false x
  let noneUsed : p.E p.endRank × p.E p.endRank := (.lit 0,.lit 0)
  match matrix, l.op with
  | true, .linear | false, .readout =>
    if a.val < p.width i && b.val < p.fan i then (dy a, scale l.group.scale (y b)) else noneUsed
  | false, .lookup =>
    if a.val == p.run.ids[x] && b.val < p.width i then (dy b, .lit l.group.scale) else noneUsed
  | false, .rms =>
    if a.val < p.width i && b == p.zero then
      (dy a, .mul (p.inv i x (by unfold endRank; omega)) (y a))
    else noneUsed
  | _, _ => noneUsed

open TensorEngine.Rules

/-- Pin the generated rule and BOTH producer indices to this site, not a
    claim name, not just another use with the same exponent. -/
structure Gate (c : Cert.Cert) (i : p.Key) (ordered : Bool := false) where
  left : Fin i.val
  right : Fin i.val
  op : OpInfo
  vt : Term.Valued
  parsed : Netsor.termOf (p.layer i).g = some vt
  body : Product vt
  compiled : p.Compiled c ordered
  site : (p.layer i).op = .mul
  kind : op.kind = "mul"
  in0 : p.parent i false = some left
  in1 : p.parent i true = some right
  wire : (c.ops[i.val]?).map (fun g => (g.out, g.ins, g.fields)) =
    some ((p.layer i).g.out, [(p.layer (p.up (i := i) left)).g.out,
      (p.layer (p.up (i := i) right)).g.out], (p.layer i).g.fields)
  rule : Rules.Protocol.opInfo (p.layer i).g.fields = .ok op

def gate {ordered : Bool} (c : Cert.Cert) (i : p.Key) (src : p.Origin c ordered) : Option (p.Gate c i ordered) := do
  match h : p.parent i false, h' : p.parent i true,
      hr : Rules.Protocol.opInfo (p.layer i).g.fields, ht : Netsor.termOf (p.layer i).g with
  | some l, some r, .ok op, some t =>
    if hs : (p.layer i).op = .mul then
      if hk : op.kind = "mul" then
        if let some hb := product? t then
          if hw : (src.ops[i.val]?).map (fun g => (g.out, g.ins, g.fields)) =
              some ((p.layer i).g.out, [(p.layer (p.up (i := i) l)).g.out,
                (p.layer (p.up (i := i) r)).g.out], (p.layer i).g.fields) then
            return ⟨l,r,op,t,ht,hb,src.compiled,hs,hk,h,h',by rw [← src.source]; simpa using hw,hr⟩
    none
  | _, _, _, _ => none

variable {p} {c : Cert.Cert} {i : p.Key}

/-- Instruction pair (DY, other operand), for either VJP slot. Only
    query within the actual, non-padded channels of the product. -/
def Gate.pair {ordered : Bool} (g : p.Gate c i ordered) (x : p.Pos) (a : p.Col) (_ : a.val < p.width i)
    (second : Bool) : p.Tag × p.Tag :=
  ((i,x,a,.cot), (p.up (i := i) (if second then g.left else g.right),x,a,.value))

end Plan

end TensorEngine.Core.AdamCompile
