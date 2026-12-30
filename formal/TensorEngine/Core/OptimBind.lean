/- The optimizer identity, bound: a parameter's transform descriptor (`xf`) is bound where the optimizer the user runs
   (`torch_optim.EngineOptimizer` on the groups `torch_bridge.param_groups` renders from the derivation's rules)
   executes, on the certificate's witness (`xw`: a seeded matrix and gradient sequence Python steps at the solve's ray
   ratio `R`), the step the core models for that descriptor (`direction`) at the engine's step coefficients: lr, eps
   and weight decay the witness's base constants times `R` to the stated `coef` exponents.

   Soundness (class 2, a differential): "bound" guarantees that on the witness inputs the executed optimizer's parameter
   values agree, within `tol` at every step and entry, with the core's step model of the descriptor (momentum form,
   normalisation, eps placement, decay coupling) run at the stated lr, eps and decay exponents, so a step coefficient of
   a bound parameter is one the executed optimizer runs with (`Core/StepCoef.lean`'s `witnessFault`); a bound step
   reading (`sx`) has that step's damping. Residual: the witness values are Python's torch run, which the core cannot
   see; one seeded input sequence of a few steps; compared in floats; the betas are the executed group's, not
   re-derived from the clock rules. Lean core only. -/
import TensorEngine.Core.CertData

namespace TensorEngine.Core.Optim

open TensorEngine.Rules Cert Structure

/-- An `xw` line's fields: the ray ratio `R`, the base lr, eps (none: an undamped group) and decay, the executed betas,
    whether decay is added to the gradient (L2) rather than to the weight, the matrix's row count, its initial entries
    (row-major), and per step the gradient's entries and the parameter's after the step. -/
structure Witness where
  ratio : Rat
  lr : Rat
  eps : Option Rat
  wd : Rat
  b1 : Rat
  b2 : Rat
  l2 : Bool
  rows : Nat
  x0 : List Rat
  grads : List (List Rat)
  xs : List (List Rat)

def rats (t : String) : Except String (List Rat) := (t.splitOn ",").mapM Structure.rat

/-- `<ratio> <lr> <eps|-> <wd> <beta1> <beta2> <l2 0|1> <rows> <x0> <g1;g2;..> <x1;x2;..>`, entries comma-separated. -/
def Witness.parse : List String → Except String Witness
  | [r, lr, e, wd, b1, b2, l2, rows, x0, gs, xs] => do
    let rat := Structure.rat
    let some rows := rows.toNat? | throw s!"bad row count '{rows}'"
    let eps ← if e == "-" then pure none else some <$> rat e
    pure { ratio := ← rat r, lr := ← rat lr, eps, wd := ← rat wd, b1 := ← rat b1, b2 := ← rat b2,
           l2 := ← Structure.bool l2, rows, x0 := ← rats x0,
           grads := ← (gs.splitOn ";").mapM rats, xs := ← (xs.splitOn ";").mapM rats }
  | ts => throw s!"bad optimizer witness ({ts.length} fields)"

/-- A rational in floating point (a witness value's is exact: a binary fraction). -/
def flt (q : Rat) : Float := Float.ofInt q.num / Float.ofNat q.den

/-- A group's executed coefficients and its matrix's row count. -/
structure Coefs where
  lr : Float
  eps : Float
  wd : Float
  b1 : Float
  b2 : Float
  l2 : Bool
  rows : Nat

/-- A matrix's optimizer state, entries row-major (empty: zero): momentum, the second moment (per entry, row or
    column), its run max, and the factored estimator's row and column sums. -/
structure State where
  m : Array Float := #[]
  v : Array Float := #[]
  vmax : Array Float := #[]
  r : Array Float := #[]
  c : Array Float := #[]

def sign (x : Float) : Float := if x > 0 then 1 else if x < 0 then -1 else 0

def map2 (f : Float → Float → Float) (a b : Array Float) : Array Float :=
  (Array.range b.size).map fun i => f (a.getD i 0) (b.getD i 0)

/-- Whether the descriptor's step adds eps (`Transform.damping`). -/
def damped : Desc → Bool
  | .normalised _ _ d _ => d
  | _ => false

/-- The EMA `a <- b2 a + (1 - b2) q` of each entry. -/
def ema (k : Coefs) (a q : Array Float) : Array Float := map2 (fun a q => a * k.b2 + (1 - k.b2) * q) a q

/-- The Adam family's second moment on the squares `sq` of a `k.rows`-row matrix (`SecondMoment.update`): its new
    state and the estimate `V` per entry. -/
def moment (k : Coefs) (s : State) (sq : Array Float) : Moment → Option (State × Array Float)
  | .entry =>
    let v := ema k s.v sq
    some ({ s with v }, v)
  | .rows =>
    let cols := sq.size / k.rows
    let v := ema k s.v ((Array.range k.rows).map fun i =>
      ((List.range cols).foldl (fun a j => a + sq.getD (i * cols + j) 0) 0) / cols.toFloat)
    some ({ s with v }, (Array.range sq.size).map fun e => v.getD (e / cols) 0)
  | .columns =>
    let cols := sq.size / k.rows
    let v := ema k s.v ((Array.range cols).map fun j =>
      ((List.range k.rows).foldl (fun a i => a + sq.getD (i * cols + j) 0) 0) / k.rows.toFloat)
    some ({ s with v }, (Array.range sq.size).map fun e => v.getD (e % cols) 0)
  | .factored =>
    let cols := sq.size / k.rows
    let r := ema k s.r ((Array.range k.rows).map fun i =>
      (List.range cols).foldl (fun a j => a + sq.getD (i * cols + j) 0) 0)
    let c := ema k s.c ((Array.range cols).map fun j =>
      (List.range k.rows).foldl (fun a i => a + sq.getD (i * cols + j) 0) 0)
    let total := r.foldl (· + ·) 0
    let total := if total == 0 then 1 else total
    some ({ s with r, c }, (Array.range sq.size).map fun e => r.getD (e / cols) 0 / total * c.getD (e % cols) 0)
  | .block => none

/-- The direction per unit lr of descriptor `d` at step `t` (from 1) on gradient `g`, as `Transform.execute` runs it,
    and the next state; none: a descriptor the core has no executable step model of. SGD is `G` through its momentum
    form; the Adam family `m̂ / (√V̂ + eps)` (`V` its estimator's, the run max under amsgrad; eps added to `g²` at
    power 2); Lion the sign of `b1 m + (1 - b1) g`, then `m <- b2 m + (1 - b2) g`. -/
def direction (k : Coefs) (t : Nat) (s : State) (g : Array Float) : Desc → Option (Array Float × State)
  | .plain => some (g, s)
  | .momentum f =>
    let c := match f with
      | .ema | .nesterovEma => 1 - k.b1
      | _ => 1
    let m := map2 (fun m g => m * k.b1 + c * g) s.m g
    let u := match f with
      | .nesterov => map2 (fun g m => g + k.b1 * m) g m
      | .nesterovEma => map2 (fun m g => m * k.b1 + g * (1 - k.b1)) m g
      | _ => m
    some (u, { s with m })
  | .normalised moment power true amsgrad => do
    if power != 1 && power != 2 then none
    let m := map2 (fun m g => m * k.b1 + (1 - k.b1) * g) s.m g
    let entry := moment == .entry
    let sq := g.map fun g => if power == 2 && !entry then g * g + k.eps else g * g
    let (s, v) ← Optim.moment k s sq moment
    -- per entry at power 2, eps joins the stored moment after the average (`SecondMoment.update`)
    let v := if power == 2 && entry then v.map (· + k.eps * (1 - k.b2)) else v
    let s := if power == 2 && entry then { s with v } else s
    let vmax := if t == 1 then v else map2 (fun a b => if a < b then b else a) s.vmax v
    let n := t.toFloat
    let u := map2 (fun m v =>
      let root := Float.sqrt (v / (1 - Float.pow k.b2 n))
      let mh := m / (1 - Float.pow k.b1 n)
      if power == 2 then mh / root else mh / (root + k.eps)) m (if amsgrad then vmax else v)
    pure (u, { s with m, vmax })
  | .normalised .entry _ false _ =>
    some (map2 (fun m g => sign (m * k.b1 + g * (1 - k.b1))) s.m g,
      { s with m := map2 (fun m g => m * k.b2 + (1 - k.b2) * g) s.m g })
  | _ => none

/-- Step `t` (`EngineOptimizer.step`): decay added to the gradient (L2) or applied to the weight first, then the
    direction at lr. -/
def step (d : Desc) (k : Coefs) (t : Nat) (s : State) (x g : Array Float) : Option (Array Float × State) := do
  let decays := k.wd != 0
  let g := if decays && k.l2 then map2 (fun x g => g + k.wd * x) x g else g
  let x := if decays && !k.l2 then x.map (· * (1 - k.lr * k.wd)) else x
  let (u, s) ← direction k t s g d
  pure (map2 (fun x u => x - k.lr * u) x u, s)

/-- The relative tolerance: the model mirrors the executed operations in IEEE double, so they differ by rounding only
    (at most 1e-18 on mlp's Adam and SGD witnesses), while an lr 1% off moves some entry by 2e-3 there. -/
def tol : Float := 1e-9

/-- The run of `d` at `k` from `x` on its gradients: why it leaves the executed values, if it does. -/
def runFault (d : Desc) (k : Coefs) (x : Array Float) (steps : List (Array Float × Array Float)) : Option String :=
  let rec go (t : Nat) (s : State) (x : Array Float) : List (Array Float × Array Float) → Option String
    | [] => none
    | (g, y) :: rest => match step d k t s x g with
      | none => some s!"no executable step model of descriptor {reprStr d}"
      | some (x', s') =>
        match (List.range y.size).find? fun i =>
            let (a, b) := (x'.getD i 0, y.getD i 0)
            !((a - b).abs ≤ tol * (if b.abs < 1 then 1 else b.abs)) with
        | some i =>
          some s!"step {t}, entry {i}: the core's model gives {x'.getD i 0}, the executed optimizer {y.getD i 0}"
        | none => go (t + 1) s' x' rest
  go 1 {} x steps

/-- `base` times `R` to the exponent `q`: a coefficient rendered at the witness's ratio. -/
def rendered (w : Witness) (base q : Rat) : Float := flt base * Float.pow (flt w.ratio) (flt q)

/-- Parameter `p`'s transform descriptor: its uses' `xf` line (as `readingOf` reads it). -/
def descOf (c : Cert) (p : String) : Option Desc :=
  (c.ops.filter (·.param == some p)).findSome? fun g => c.xfOf (Protocol.str g.fields "pname" "_")

/-- The exponent of step coefficient `kind` of `p` the certificate states. -/
def coefOf (c : Cert) (kind p : String) : Option Rat :=
  (c.coefs.find? fun e => e.1 == kind && e.2.1 == p).bind (·.2.2)

/-- Parameter `p`'s witness, where its descriptor is bound: the model of its descriptor at its stated coefficients
    reproduces the executed run; else why not. -/
def bindingOf (c : Cert) (p : String) : Except String Witness := do
  let some d := descOf c p | throw "no transform descriptor"
  let some ts := c.xws.lookup p | throw "no optimizer witness"
  if let "-" :: why := ts then
    throw s!"no optimizer witness ({← Protocol.pctDecode (" ".intercalate why)})"
  let w ← Witness.parse ts
  if !(1 < w.ratio && 0 < w.lr && 0 < w.wd && w.eps.all (0 < ·)) then
    throw "witness constants: a ratio above 1 and positive base lr, eps and decay expected"
  let n := w.x0.length
  if n == 0 || w.rows == 0 || n % w.rows != 0 || w.grads.length < 2 || w.grads.length != w.xs.length ||
      (w.grads ++ w.xs).any (·.length != n) then throw "witness shape: two or more steps of a matrix's entries"
  let some lr := coefOf c "lr" p | throw "no stated lr coefficient"
  let eps ← if damped d then match w.eps, coefOf c "eps" p with
      | some e, some q => pure (rendered w e q)
      | _, _ => throw "a damped step without a stated eps coefficient and base eps"
    else pure 0
  let wd := (coefOf c "wd" p).elim 0 (rendered w w.wd)
  let k : Coefs := ⟨rendered w w.lr lr, eps, wd, flt w.b1, flt w.b2, w.l2, w.rows⟩
  let arr := fun (l : List Rat) => (l.map flt).toArray
  if let some why := runFault d k (arr w.x0) ((w.grads.zip w.xs).map fun (g, x) => (arr g, arr x)) then throw why
  pure w

/-- The eps power of a descriptor's step: Adam's eps on `√V` (1) or on `g²` (2). -/
def epsPower : Desc → Option Rat
  | .normalised _ p true _ => some (p : Rat)
  | _ => none

/-- Parameter `p`'s step reading (`sx`) where the witness covers it: its descriptor bound, the step not weight-relative,
    and its damping the executed one's (undamped, or eps at the descriptor's power); else why not. Its entry claim is
    checked against the descriptor where read (`readingOf`); its sizing flags are the engine's, not the optimizer's. -/
def readingBindingOf (c : Cert) (p : String) : Except String Unit := do
  if let .error why := bindingOf c p then throw s!"its descriptor is not bound: {why}"
  let some r := c.sxs.lookup p | throw "no step reading"
  let some d := descOf c p | throw "no transform descriptor"
  if r.relative then throw "a weight-relative step reading"
  if r.eps.map (·.2) != epsPower d then throw "its damping is not the executed step's"

/-- Why a binding fails, none where it holds. -/
def reason {α : Type} : Except String α → Option String
  | .error why => some why
  | .ok _ => none

/-- Each trained parameter with a transform descriptor, and why its descriptor (`xf`) and its step reading (`sx`) are
    not bound (none: bound). -/
def bindings (c : Cert) : List (String × Option String × Option String) :=
  ((c.ops.filterMap fun g => if g.trainable then g.param else none).eraseDups.filter fun p => (descOf c p).isSome).map
    fun p => (p, reason (bindingOf c p), reason (readingBindingOf c p))

/-- The report's lines: `xbind <p> <xf> <sx>`, each `bound` or `unbound:<why>`. -/
def bindLines (c : Cert) : List String :=
  let word := fun (why : Option String) => why.elim "bound" fun w => s!"unbound:{Protocol.pctEncode w}"
  (bindings c).map fun (p, xf, sx) => s!"xbind {Protocol.pctEncode p} {word xf} {word sx}"

end TensorEngine.Core.Optim
