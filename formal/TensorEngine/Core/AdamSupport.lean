/- A structural support pass on the typed Adam plan. No expansion of the
   padded program or evaluation of real weights, moments or innovations.
   The result retains indices and proofs for the ket interpreter. -/
import TensorEngine.Core.AdamCompileRows

namespace TensorEngine.Core.AdamCompile.Plan

variable (p : Plan)

def src (i : p.Key) (b : Bool) : Option p.Key :=
  (p.parent i b).map (p.up (i := i))

abbrev Use := p.Key × Bool

def note (j : p.Key) (b : Bool) (a : Array (List p.Use)) :=
  match (p.layer j).parents[b.toNat]? with
  | some i => if i < j.val then a.modify i ((j,b) :: ·) else a
  | none => a

/-- Reverse adjacency, preserving both occurrences for a repeated operand. -/
def index (keys : List p.Key) : Array (List p.Use) :=
  keys.foldr (fun j a => p.note j false (p.note j true a)) (Array.replicate p.layers.size [])

def uses (i : p.Key) : List p.Use :=
  ((p.index (List.finRange p.layers.size))[i.val]?).getD []

abbrev Index := {d : p.Key → List p.Use // d = p.uses}

/-- Share the table across the scan and down recursive suffix paths. -/
def directory : p.Index :=
  let a := p.index (List.finRange p.layers.size)
  ⟨fun i => (a[i.val]?).getD [],rfl⟩

namespace Support

private def idsFit (fan cap : Nat) : Bool :=
  (List.finRange p.run.ids.size).all fun x => p.run.ids[x] < fan && p.run.ids[x] < cap

/-- A positive lookup and additive dense writes. -/
inductive Carry (p : Plan) : p.Key → Type where
  | seed {i} (op : (p.layer i).op = .lookup) (pos : 0 < (p.layer i).group.scale)
      (ids : (List.finRange p.run.ids.size).all (fun x =>
        p.run.ids[x] < p.fan i && p.run.ids[x] < p.cap)) : Carry p i
  | add {i} (op : (p.layer i).op = .add) (b : Bool) (u w : p.Key)
      (prev : p.src i b = some u) (write : p.src i (!b) = some w)
      (lin : (p.layer w).op = .linear) (path : Carry p u) : Carry p i

def carry : Nat → (i : p.Key) → Option (Carry p i)
  | 0, _ => none
  | fuel+1, i => do
    if h : (p.layer i).op = .lookup ∧ 0 < (p.layer i).group.scale ∧
        idsFit p (p.fan i) p.cap then
      return .seed h.1 h.2.1 h.2.2
    if h : (p.layer i).op = .add then
      let side (b : Bool) : Option (Carry p i) := do
        let some u := p.src i b | none
        let some w := p.src i (!b) | none
        if e : p.src i b = some u ∧ p.src i (!b) = some w ∧ (p.layer w).op = .linear then
          return .add h b u w e.1 e.2.1 e.2.2 (← carry fuel u)
        none
      side false <|> side true
    else none

structure Norm (i : p.Key) where
  u : p.Key
  op : (p.layer i).op = .rms
  pos : 0 < (p.layer i).group.scale
  wide : 0 < p.width i
  input : p.src i false = some u
  path : Carry p u

def norm (i : p.Key) : Option (Norm p i) := do
  let some u := p.src i false | none
  if e : (p.layer i).op = .rms ∧ 0 < (p.layer i).group.scale ∧
      0 < p.width i ∧ p.src i false = some u then
    return ⟨u,e.1,e.2.1,e.2.2.1,e.2.2.2,← carry p p.layers.size u⟩
  none

structure CE (i : p.Key) where
  r : p.Key
  only : p.uses i = [(r,false)]
  op : (p.layer r).op = .readout
  pos : 0 < (p.layer r).group.scale
  classes : 2 ≤ p.width r
  fits : p.width r ≤ p.cap
  labels : (List.finRange p.run.ids.size).all (fun x =>
    p.run.targets.getD x.val 0 < p.width r)

def ce (D : p.Index) (i : p.Key) : Option (CE p i) := do
  let [(r,false)] := D.val i | none
  if e : D.val i = [(r,false)] ∧ (p.layer r).op = .readout ∧
      0 < (p.layer r).group.scale ∧ 2 ≤ p.width r ∧ p.width r ≤ p.cap ∧
      (List.finRange p.run.ids.size).all (fun x => p.run.targets.getD x.val 0 < p.width r) then
    let ⟨only,op,pos,classes,fits,labels⟩ := e
    return ⟨r,by rwa [← D.property],op,pos,classes,fits,labels⟩
  none

def Two (xs : List p.Use) (a b : p.Use) := xs = [a,b] ∨ xs = [b,a]

instance (xs : List p.Use) (a b : p.Use) : Decidable (Two p xs a b) := by
  unfold Two
  infer_instance

def absent (v : Nat) : Bool :=
  (List.finRange p.run.ids.size).all fun x => p.run.targets.getD x.val 0 != v

/-- Follow the residual cotangent to a final norm and an unused CE
    column. At intermediate norms every reverse write must be dense. -/
inductive Tail (p : Plan) : p.Key → Type where
  | last {i} (j : p.Key) (only : p.uses i = [(j,false)]) (n : Norm p j) (c : CE p j)
      (v : p.Col) (real : v.val < p.width c.r) (unused : absent p v.val) : Tail p i
  | next {i} (j : p.Key) (b : Bool) (only : p.uses i = [(j,b)])
      (add : (p.layer j).op = .add) (rest : Tail p j) : Tail p i
  | split {i} (j : p.Key) (b : Bool) (k : p.Key) (both : Two p (p.uses i) (j,b) (k,false))
      (add : (p.layer j).op = .add) (n : Norm p k)
      (backs : (p.uses k).all (fun u => (p.layer u.1).op == .linear))
      (rest : Tail p j) : Tail p i

def tail (D : p.Index) : Nat → (i : p.Key) → Option (Tail p i)
  | 0, _ => none
  | fuel+1, i => do
    match D.val i with
    | [(j,b)] =>
      if e : D.val i = [(j,b)] ∧ (p.layer j).op = .add then
        return .next j b (by simpa only [D.property] using e.1) e.2 (← tail D fuel j)
      if e : D.val i = [(j,false)] then
        let n ← norm p j
        let c ← ce p D j
        -- A gap, if any, occurs by the batch size. Propose it in
        -- linear time and verify it directly against the labels.
        let bound := min (p.width c.r) (p.run.targets.size+1)
        let seen := p.run.targets.toList.foldl (fun a y => a.modify y (fun _ => true))
          (Array.replicate bound false)
        let some v := (List.range bound).find? (fun v => !seen.getD v true) | none
        if h : v < p.width c.r ∧ absent p v then
          return .last j (by rwa [← D.property]) n c ⟨v,Nat.lt_of_lt_of_le h.1 c.fits⟩ h.1 h.2
      none
    | [a,d] =>
      let side (u w : p.Use) : Option (Tail p i) := do
        if e : Two p (D.val i) u (w.1,false) ∧ (p.layer u.1).op = .add ∧
            (D.val w.1).all (fun z => (p.layer z.1).op == .linear) then
          return .split u.1 u.2 w.1 (by simpa only [D.property] using e.1) e.2.1
            (← norm p w.1) (by simpa only [D.property] using e.2.2) (← tail D fuel u.1)
        none
      side a d <|> side d a
    | _ => none

/-- b is the linear slot. u and v project the same source; d pulls
    back through the down map. Padded zero cannot serve as a pick. -/
structure Fork (i : p.Key) where
  b : Bool
  u : p.Key
  v : p.Key
  act : p.Key
  m : p.Key
  d : p.Key
  mul : (p.layer i).op = .mul
  active : p.src i (!b) = some act
  linear : p.src i b = some v
  silu : (p.layer act).op = .silu
  arg : p.src act false = some u
  left : (p.layer u).op = .linear
  right : (p.layer v).op = .linear
  first : p.src u false = some m
  second : p.src v false = some m
  fu : 0 < p.fan u
  fv : 0 < p.fan v
  su : 0 < (p.layer u).group.scale
  sv : 0 < (p.layer v).group.scale
  only : p.uses i = [(d,false)]
  down : (p.layer d).op = .linear
  sd : 0 < (p.layer d).group.scale
  wd : 0 < p.width d
  actual : 0 < p.width i ∧ p.width i ≤ p.cap ∧ p.width i ≤ p.width u ∧
    p.width i ≤ p.width v ∧ p.width i ≤ p.fan d

def fork (D : p.Index) (i : p.Key) (b : Bool) : Option (Fork p i) := do
  let some a := p.src i (!b) | none
  let some v := p.src i b | none
  let some u := p.src a false | none
  let some m := p.src u false | none
  let [(d,false)] := D.val i | none
  if e : (p.layer i).op = .mul ∧ p.src i (!b) = some a ∧ p.src i b = some v ∧
      (p.layer a).op = .silu ∧ p.src a false = some u ∧
      (p.layer u).op = .linear ∧ (p.layer v).op = .linear ∧
      p.src u false = some m ∧ p.src v false = some m then
    if h : 0 < p.fan u ∧ 0 < p.fan v ∧ 0 < (p.layer u).group.scale ∧
        0 < (p.layer v).group.scale ∧ D.val i = [(d,false)] ∧ (p.layer d).op = .linear ∧
        0 < (p.layer d).group.scale ∧ 0 < p.width d then
      if w : 0 < p.width i ∧ p.width i ≤ p.cap ∧ p.width i ≤ p.width u ∧
          p.width i ≤ p.width v ∧ p.width i ≤ p.fan d then
        let ⟨mul,act,lin,silu,arg,left,right,first,second⟩ := e
        let ⟨fu,fv,su,sv,only,down,sd,wd⟩ := h
        return ⟨b,u,v,a,m,d,mul,act,lin,silu,arg,left,right,first,second,fu,fv,su,sv,
          by rwa [← D.property],down,sd,wd,w⟩
  none

variable {p} {i : p.Key}

structure Residual (f : Fork p i) where
  mid : Norm p f.m
  both : Two p (p.uses f.m) (f.v,false) (f.u,false)
  distinct : f.v ≠ f.u
  rev : p.uses f.v = [(i,f.b)]
  path : Tail p f.d

def residual (D : p.Index) (f : Fork p i) : Option (Residual f) := do
  if e : Two p (D.val f.m) (f.v,false) (f.u,false) ∧ f.v ≠ f.u ∧ D.val f.v = [(i,f.b)] then
    let ⟨both,distinct,rev⟩ := e
    return ⟨← norm p f.m,by rwa [← D.property],distinct,by rwa [← D.property],
      ← tail p D p.layers.size f.d⟩
  none

inductive Route (f : Fork p i) where
  | gated (r : Residual f)
  | direct (path : Carry p f.m) (c : CE p f.d)

def route (D : p.Index) (f : Fork p i) : Option (Route f) := do
  if let some r := residual D f then return .gated r
  return .direct (← carry p p.layers.size f.m) (← ce p D f.d)

def checkAt (D : p.Index) (i : p.Key) : Option ((f : Fork p i) × Route f) := do
  let f ← fork p D i true <|> fork p D i false
  return ⟨f, ← route D f⟩

def check (p : Plan) := checkAt p.directory

end Support

/-- Check each typed product once, not once per position, tile or step. -/
def supportsAt (D : p.Index) (i : p.Key) : Bool :=
  0 < p.run.ids.size && (Support.checkAt D i).isSome

def supports (i : p.Key) : Bool := p.supportsAt p.directory i

/-- Literal Gated requires identical selected inputs, not just proportional ones. -/
def supportsGated (i : p.Key) : Bool :=
  0 < p.run.ids.size && match Support.check p i with
    | some ⟨f,.gated _⟩ => (p.layer f.u).group.scale == (p.layer f.v).group.scale
    | _ => false

def supportsAll : Bool :=
  let d := p.directory
  (List.finRange p.layers.size).all fun i => (p.layer i).op != .mul || p.supportsAt d i

/-- Also bind the wire index, producer order and valued VJP at every
    such site. For an open plan this does not discharge the library. -/
def checkSupport (c : Cert.Cert) : Bool :=
  p.supportsAll && (List.finRange p.layers.size).all fun i =>
    (p.layer i).op != .mul || (p.gate c i).isSome

end TensorEngine.Core.AdamCompile.Plan

namespace TensorEngine.Core.AdamCompile

/-- Standalone entry. Keep the provenance: matching one gate's fields
    does not establish that the trajectory came from this certificate. -/
structure Supported (c : Cert.Cert) extends Closed where
  origin : compile c = .ok toClosed
  checked : plan.checkSupport c

def compileSupported (c : Cert.Cert) : Except String (Supported c) :=
  match h : compile c with
  | .error e => .error e
  | .ok b =>
    if ok : b.plan.checkSupport c then .ok ⟨b,h,ok⟩
    else .error "unverified Adam product support or wire gate"

end TensorEngine.Core.AdamCompile
