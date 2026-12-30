/- A structural support pass on the typed Adam plan. No expansion of the
   padded program or evaluation of real weights, moments or innovations.
   The result retains indices and proofs for the ket interpreter. -/
import TensorEngine.Core.AdamLink

namespace TensorEngine.Core.AdamCompile.Plan

variable (p : Plan)

def src (i : p.Key) (b : Bool) : Option p.Key :=
  (p.parent i b).map (p.up (i := i))

abbrev Use := p.Key × Bool

def uses (i : p.Key) : List p.Use := (p.consumers i).toList

namespace Support

/-- Each slot is visited once in topological or reverse topological
    order. Failed lookups are final: never restart a path search. -/
abbrev Table {p : Plan} (A : p.Key → Type) := Array (Option ((i : p.Key) × A i))

def read {p : Plan} {A : p.Key → Type} (t : Table A) (i : p.Key) : Option (A i) := do
  let some ⟨j,a⟩ := t.getD i.val none | none
  if h : j = i then return h ▸ a
  none

def tabulate {p : Plan} {A : p.Key → Type} (keys : List p.Key)
    (step : Table A → (i : p.Key) → Option (A i)) : Table A :=
  keys.foldl (fun t i =>
    let result := (step t i).map (fun a => ⟨i,a⟩)
    t.setIfInBounds i.val result) (Array.replicate p.layers.size none)

def absent (v : Nat) : Bool :=
  (List.finRange p.run.ids.size).all fun x => p.run.targets.getD x.val 0 != v

def maxId := (List.ofFn p.run.ids.read).foldl Nat.max 0
def maxLabel := (List.ofFn p.run.targets.read).foldl Nat.max 0

/-- All batch scans, including verification of the proposed gap, are
    shared even when several products reach the same readout. -/
structure Batch where
  input : {n : Nat // n = maxId p}
  label : {n : Nat // n = maxLabel p}
  gap : Option {v : p.Col // absent p v.val}

def batch : Batch p :=
  let bound := min p.cap (p.run.targets.size+1)
  let seen := (List.ofFn p.run.targets.read).foldl (fun a y => a.modify y (fun _ => true))
    (Array.replicate bound false)
  let gap : Option {v : p.Col // absent p v.val} := do
    let some v := (List.range bound).find? (fun v => !seen.getD v true) | none
    if h : v < p.cap ∧ absent p v then return ⟨⟨v,h.1⟩,h.2⟩
    none
  ⟨⟨maxId p,rfl⟩,⟨maxLabel p,rfl⟩,gap⟩

/-- A nonzero lookup and additive dense writes. -/
inductive Carry (p : Plan) : p.Key → Type where
  | seed {i} (op : (p.layer i).op = .lookup) (ne : (p.layer i).group.scale ≠ 0)
      (ids : maxId p < p.fan i ∧ maxId p < p.cap) : Carry p i
  | add {i} (op : (p.layer i).op = .add) (b : Bool) (u w : p.Key)
      (prev : p.src i b = some u) (write : p.src i (!b) = some w)
      (lin : (p.layer w).op = .linear) (path : Carry p u) : Carry p i

def carry (B : Batch p) (paths : Table (Carry p)) (i : p.Key) : Option (Carry p i) := do
  if h : (p.layer i).op = .lookup ∧ (p.layer i).group.scale ≠ 0 ∧
      B.input.val < p.fan i ∧ B.input.val < p.cap then
    return .seed h.1 h.2.1 (by simpa only [B.input.property] using h.2.2)
  if h : (p.layer i).op = .add then
    let side (b : Bool) : Option (Carry p i) := do
      let some u := p.src i b | none
      let some w := p.src i (!b) | none
      if e : p.src i b = some u ∧ p.src i (!b) = some w ∧ (p.layer w).op = .linear then
        return .add h b u w e.1 e.2.1 e.2.2 (← read paths u)
      none
    side false <|> side true
  else none

structure Norm (i : p.Key) where
  u : p.Key
  op : (p.layer i).op = .rms
  pos : 0 < (p.layer i).group.baseScale
  wide : 0 < p.width i
  input : p.src i false = some u
  path : Carry p u

def norm (paths : Table (Carry p)) (i : p.Key) : Option (Norm p i) := do
  let some u := p.src i false | none
  if e : (p.layer i).op = .rms ∧ 0 < (p.layer i).group.baseScale ∧
      0 < p.width i ∧ p.src i false = some u then
    return ⟨u,e.1,e.2.1,e.2.2.1,e.2.2.2,← read paths u⟩
  none

structure CE (i : p.Key) where
  r : p.Key
  only : p.uses i = [(r,false)]
  op : (p.layer r).op = .readout
  ne : (p.layer r).group.scale ≠ 0
  classes : 2 ≤ p.width r
  fits : p.width r ≤ p.cap
  labels : maxLabel p < p.width r

def ce (B : Batch p) (i : p.Key) : Option (CE p i) := do
  let [(r,false)] := p.uses i | none
  if e : p.uses i = [(r,false)] ∧ (p.layer r).op = .readout ∧
      (p.layer r).group.scale ≠ 0 ∧ 2 ≤ p.width r ∧ p.width r ≤ p.cap ∧
      B.label.val < p.width r then
    let ⟨only,op,ne,classes,fits,labels⟩ := e
    return ⟨r,only,op,ne,classes,fits,by rwa [← B.label.property]⟩
  none

def Two (xs : List p.Use) (a b : p.Use) := xs = [a,b] ∨ xs = [b,a]

instance (xs : List p.Use) (a b : p.Use) : Decidable (Two p xs a b) := by
  unfold Two
  infer_instance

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

def tail (B : Batch p) (norms : Table (Norm p)) (heads : Table (CE p))
    (tails : Table (Tail p)) (i : p.Key) : Option (Tail p i) := do
  match p.uses i with
  | [(j,b)] =>
    if e : p.uses i = [(j,b)] ∧ (p.layer j).op = .add then
      return .next j b e.1 e.2 (← read tails j)
    if e : p.uses i = [(j,false)] then
      let n ← read norms j
      let c ← read heads j
      let v ← B.gap
      if h : v.val.val < p.width c.r then
        return .last j e n c v.val h v.property
    none
  | [a,d] =>
    let side (u w : p.Use) : Option (Tail p i) := do
      if e : Two p (p.uses i) u (w.1,false) ∧ (p.layer u.1).op = .add ∧
          (p.uses w.1).all (fun z => (p.layer z.1).op == .linear) then
        return .split u.1 u.2 w.1 e.1 e.2.1 (← read norms w.1) e.2.2 (← read tails u.1)
      none
    side a d <|> side d a
  | _ => none

structure Tables where
  paths : Table (Carry p)
  norms : Table (Norm p)
  heads : Table (CE p)
  tails : Table (Tail p)

def tables : Tables p :=
  let B := batch p
  let keys := List.finRange p.layers.size
  let paths := tabulate keys (carry p B)
  let norms := tabulate keys (fun _ => norm p paths)
  let heads := tabulate keys (fun _ => ce p B)
  let tails := tabulate keys.reverse (tail p B norms heads)
  ⟨paths,norms,heads,tails⟩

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
  su : (p.layer u).group.scale ≠ 0
  sv : (p.layer v).group.scale ≠ 0
  only : p.uses i = [(d,false)]
  down : (p.layer d).op = .linear
  sd : (p.layer d).group.scale ≠ 0
  wd : 0 < p.width d
  actual : 0 < p.width i ∧ p.width i ≤ p.cap ∧ p.width i ≤ p.width u ∧
    p.width i ≤ p.width v ∧ p.width i ≤ p.fan d

def fork (i : p.Key) (b : Bool) : Option (Fork p i) := do
  let some a := p.src i (!b) | none
  let some v := p.src i b | none
  let some u := p.src a false | none
  let some m := p.src u false | none
  let [(d,false)] := p.uses i | none
  if e : (p.layer i).op = .mul ∧ p.src i (!b) = some a ∧ p.src i b = some v ∧
      (p.layer a).op = .silu ∧ p.src a false = some u ∧
      (p.layer u).op = .linear ∧ (p.layer v).op = .linear ∧
      p.src u false = some m ∧ p.src v false = some m then
    if h : 0 < p.fan u ∧ 0 < p.fan v ∧ (p.layer u).group.scale ≠ 0 ∧
        (p.layer v).group.scale ≠ 0 ∧ p.uses i = [(d,false)] ∧ (p.layer d).op = .linear ∧
        (p.layer d).group.scale ≠ 0 ∧ 0 < p.width d then
      if w : 0 < p.width i ∧ p.width i ≤ p.cap ∧ p.width i ≤ p.width u ∧
          p.width i ≤ p.width v ∧ p.width i ≤ p.fan d then
        let ⟨mul,act,lin,silu,arg,left,right,first,second⟩ := e
        let ⟨fu,fv,su,sv,only,down,sd,wd⟩ := h
        return ⟨b,u,v,a,m,d,mul,act,lin,silu,arg,left,right,first,second,fu,fv,su,sv,
          only,down,sd,wd,w⟩
  none

variable {p} {i : p.Key}

structure Residual (f : Fork p i) where
  mid : Norm p f.m
  both : Two p (p.uses f.m) (f.v,false) (f.u,false)
  distinct : f.v ≠ f.u
  rev : p.uses f.v = [(i,f.b)]
  path : Tail p f.d

def residual (D : Tables p) (f : Fork p i) : Option (Residual f) := do
  -- Check arity before converting a potentially shared high-fanout list.
  guard ((p.consumers f.m).size == 2 && (p.consumers f.v).size == 1)
  if e : Two p (p.uses f.m) (f.v,false) (f.u,false) ∧ f.v ≠ f.u ∧ p.uses f.v = [(i,f.b)] then
    return ⟨← read D.norms f.m,e.1,e.2.1,e.2.2,← read D.tails f.d⟩
  none

inductive Route (f : Fork p i) where
  | gated (r : Residual f)
  | direct (path : Carry p f.m) (c : CE p f.d)

def route (D : Tables p) (f : Fork p i) : Option (Route f) := do
  if let some r := residual D f then return .gated r
  return .direct (← read D.paths f.m) (← read D.heads f.d)

def checkAt (D : Tables p) (i : p.Key) : Option ((f : Fork p i) × Route f) := do
  let f ← fork p i true <|> fork p i false
  return ⟨f, ← route D f⟩

def check (p : Plan) := checkAt (tables p)

end Support

def supportsAt (D : Support.Tables p) (i : p.Key) : Bool :=
  0 < p.run.ids.size && (Support.checkAt D i).isSome

def supports (i : p.Key) : Bool := p.supportsAt (Support.tables p) i

/-- The two checked projections share a normalized source, not necessarily a scale. -/
def gatedAt (D : Support.Tables p) (i : p.Key) : Bool :=
  0 < p.run.ids.size && match Support.checkAt D i with
    | some ⟨_,.gated _⟩ => true
    | _ => false

def supportsGated (i : p.Key) : Bool := p.gatedAt (Support.tables p) i

def products (test : p.Key → Bool) : Bool :=
  (List.finRange p.layers.size).all fun i => (p.layer i).op != .mul || test i

def supportsAll : Bool := p.products (p.supportsAt (Support.tables p))

def wireGates {ordered : Bool} {c : Cert.Cert} (src : p.Origin c ordered) : Bool :=
  p.products fun i => (p.gate c i src).isSome

/-- Exclude every exact draw erasure, not sign changes. Index the schedule
    once: each group forbids at most one rate, since the storage units cancel. -/
def checkRetention : Bool :=
  let rates := (materialized (((List.finRange p.run.steps).map p.run.rates).map (·, ()))).val
  (List.finRange p.layers.size).all fun i =>
    let g := (p.layer i).group
    let d := g.lr0 * g.wd0
    d == 0 || !(rates (1 / d)).isSome

/-- Positive VJP route, also for direct CE. -/
def checkEdges {c : Cert.Cert} (src : p.Origin c) : Bool :=
  p.checkRetention && p.supportsAll && p.wireGates src

/-- Exact Gated evidence AND a bound wire gate at every product. -/
def checkSupport {ordered : Bool} {c : Cert.Cert} (src : p.Origin c ordered) : Bool :=
  p.checkRetention && p.products (p.gatedAt (Support.tables p)) && p.wireGates src

end TensorEngine.Core.AdamCompile.Plan

namespace TensorEngine.Core.AdamCompile

def Bound.origin {c : Cert.Cert} {b : Bound c.axis} (ok : compileBound c = .ok b) :
    b.plan.Origin c :=
  Linked.origin (by
    unfold compileBound at ok
    cases hc : compileLinked c with
    | error => simp [hc, Except.bind] at ok
    | ok p =>
      rw [hc] at ok
      change bindFactors p = .ok b at ok
      unfold bindFactors at ok
      split at ok <;> try contradiction
      cases ok
      rfl)

/-- Standalone entry. Keep the provenance: matching one gate's fields
    does not establish that the trajectory came from this certificate. -/
structure Supported (c : Cert.Cert) extends Bound c.axis where
  origin : compileBound c = .ok toBound
  checked : plan.checkSupport (Bound.origin origin)

def compileSupported (c : Cert.Cert) : Except String (Supported c) :=
  match h : compileBound c with
  | .error e => .error e
  | .ok b =>
    if ok : b.plan.checkSupport (Bound.origin h) then .ok ⟨b,h,ok⟩
    else .error "unverified Adam product support or wire gate"

end TensorEngine.Core.AdamCompile
