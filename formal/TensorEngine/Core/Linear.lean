/- The linearity guard of a derivation certificate's rule replay (`Core/Cert.lean`). The rule model (`Rules/Lang.lean`)
   is run there on exponent vectors whose keys are the scaling axis and the LP's unknowns (`$i`): sums, differences,
   rational multiples, concatenations, claims and routes then compute each term as an affine form of the unknowns, but
   a comparison (`Exp.le`, `max`, `min`, pruning, the gains' caps) would compare unknowns coefficient by coefficient,
   which is not their order. `linear` holds where no comparison reads a value that may hold an unknown: decided from the
   syntax of the branches an evaluation takes (`specialize`), every branch of an `each` body. `decided` lists the
   vocabulary items a replay reads whose value the engine's Python decided. Lean core only. -/
import TensorEngine.Generated.Rests
import TensorEngine.Rules.Lang

namespace TensorEngine.Rules

/-- A `Var` that is an LP unknown in the solver's symbolic pass: the parameter's scales, the gradient, the
    multiplier. -/
def Var.unknown : Var → Bool
  | .sigma | .mu | .grown | .grad | .factor => true
  | _ => false

def ItemRead.unknown : ItemRead → Bool
  | .input | .change => true
  | .size | .featureSize | .broadcastCopies => false

mutual
/-- `e`'s terms may hold an unknown (`bound`: the let-names bound to such values). -/
def Expr.tainted (bound : List String) : Expr → Bool
  | .input _ | .change _ | .deviation _ _ _ => true
  | .var v => v.unknown
  | .item r _ => r.unknown
  | .attr _ | .unit | .none | .fail _ | .require _ _ | .regime .. | .emit _ _ => false
  | .each _ b | .scale _ _ _ b | .times b _ | .maxOf b | .prune b | .term b _ _ | .need b _ | .seq _ b
  | .under _ _ _ b | .testedUse _ _ _ _ b => b.tainted bound
  | .effectiveCount s _ | .sumGains s _ => s.tainted bound
  | .sum a b | .sub a b | .cat a b | .orElse a b | .saturate a b | .ite _ a b => a.tainted bound || b.tainted bound
  | .claim _ args _ | .actingClaim _ args _ _ _ => args.tainted bound
  | .case _ cs => cs.tainted bound
  | .letE n v b => b.tainted (if v.tainted bound then n :: bound else bound)
  | .ref n => bound.contains n
  | .acting parts _ _ _ => parts.tainted bound
  | .updateGains fi fo _ pos rank _ => fi.tainted bound || fo.tainted bound || pos.tainted bound || rank.tainted bound
  | .propagationGain fi fo share _ => fi.tainted bound || fo.tainted bound || share.tainted bound

def Args.tainted (bound : List String) : Args → Bool
  | .nil => false
  | .cons _ e rest => e.tainted bound || rest.tainted bound

def Parts.tainted (bound : List String) : Parts → Bool
  | .nil => false
  | .cons e rest => e.tainted bound || rest.tainted bound

def Cases.tainted (bound : List String) : Cases → Bool
  | .nil => false
  | .cons _ e rest => e.tainted bound || rest.tainted bound
end

mutual
/-- No comparison in `e` (any branch) reads a value that may hold an unknown. -/
def Expr.linear (bound : List String) : Expr → Bool
  | .input _ | .change _ | .var _ | .item _ _ | .attr _ | .unit | .none | .fail _ | .ref _ => true
  | .deviation _ _ o => o.linear bound
  | .each _ b | .scale _ _ _ b | .times b _ | .term b _ _ | .need b _ | .emit _ b | .under _ _ _ b
  | .testedUse _ _ _ _ b => b.linear bound
  | .maxOf b | .prune b => !b.tainted bound && b.linear bound
  | .effectiveCount s _ | .sumGains s _ => !s.tainted bound && s.linear bound
  | .saturate a b => a.linear bound && b.linear bound
  | .sum a b | .sub a b | .cat a b | .orElse a b | .require a b | .seq a b | .regime a b _ _ =>
    a.linear bound && b.linear bound
  | .ite c a b => c.linear bound && a.linear bound && b.linear bound
  | .claim _ args _ | .actingClaim _ args _ _ _ => args.linear bound
  | .case _ cs => cs.linear bound
  | .letE n v b => v.linear bound && b.linear (if v.tainted bound then n :: bound else bound)
  | .acting parts _ _ _ => parts.linear bound
  | .updateGains fi fo _ pos rank _ =>
    !(fi.tainted bound || fo.tainted bound || pos.tainted bound || rank.tainted bound) &&
      fi.linear bound && fo.linear bound && pos.linear bound && rank.linear bound
  | .propagationGain fi fo share _ =>
    !(fi.tainted bound || fo.tainted bound || share.tainted bound) &&
      fi.linear bound && fo.linear bound && share.linear bound

def Args.linear (bound : List String) : Args → Bool
  | .nil => true
  | .cons _ e rest => e.linear bound && rest.linear bound

def Parts.linear (bound : List String) : Parts → Bool
  | .nil => true
  | .cons e rest => e.linear bound && rest.linear bound

def Cases.linear (bound : List String) : Cases → Bool
  | .nil => true
  | .cons _ e rest => e.linear bound && rest.linear bound

def Cond.linear (bound : List String) : Cond → Bool
  | .flag _ | .strIn _ _ | .deviatingAlong _ | .onCopies _ _ | .fixedSums _ _ => true
  | .absent e => e.linear bound
  | .le a b => !a.tainted bound && !b.tainted bound && a.linear bound && b.linear bound
  | .not c => c.linear bound
  | .and a b | .or a b => a.linear bound && b.linear bound
end

/-- The reading a premise `rulelang.Under` or `OnTestedInput` reads is keyed by (`Generated.rests` lists its premise). -/
def statedReading (premise : String) : String := s!"stated {premise}"

/-- Whether a count read in `env` grows (`claims.core.growing`): not the exponent 0; one that does not evaluate to one
    term counts as growing. -/
def grows (env : Env) (count : Expr) : Bool := ((eval env count).run' {}).toOption != some [Exp.one]

/-- The premises `rulelang.Under` reads in `env` (`claims.core.read_under`): none at training's gradient scale when
    `initOnly`; else `premises` where its count `over` grows (`.none`: no count, always), and, with a count, the sum's
    term moments. -/
def underPremises (env : Env) (premises : List String) (over : Expr) (initOnly : Bool) : List String :=
  if initOnly && env.ctx.assumptions.gradientScale == "training" then [] else
  match over with
  | .none => premises
  | count => (if grows env count then premises else []) ++ [Generated.sumTermMoments]

/-- The premises `rulelang.OnTestedInput` reads in `env` (`rules.tested_use_stated`, whose premise names
    `Generated.testedUse*` are): an aligned update's coherence with its tested input; a sign update's noncancellation
    and declared P_eff where its fan-in grows, and its coherence over a routed member's positions where those grow too.
    A tied copy run's pairing is not modelled (its aligned premise is read); an unread structure reads every premise. -/
def testedUsePremises (env : Env) (how : Str) (fanIn positions : Expr) (routed : Cond) : List String :=
  let sign := if grows env fanIn then Generated.testedUseSign ++
      (if ((holds env routed).run' {}).toOption != some false && grows env positions then Generated.testedUseRouted
       else [])
    else []
  match (env.str how).run' {} with
  | .ok "aligned" => Generated.testedUseAligned
  | .ok "sign" => sign
  | .ok _ => []
  | .error _ => Generated.testedUseAligned ++ Generated.testedUseSign ++ Generated.testedUseRouted

/-- A gain's claim depends on the environment in which the rule evaluates it. -/
inductive ClaimRead
  | named (name : String)
  | helper (gain : Expr)

/-- Only explicit claims in discarded conditions contribute to result attainment. -/
def branchClaims (reads : List (Env × ClaimRead)) : List String :=
  reads.filterMap fun
    | (_, .named name) => some name
    | (_, .helper _) => Option.none

mutual
/-- The claims `e` reads (any branch): the readings whose stated premises a replay of it rests on. -/
def Expr.claims : Expr → List ClaimRead
  | .input _ | .change _ | .var _ | .item _ _ | .attr _ | .unit | .none | .fail _ | .ref _ => []
  | .deviation _ _ b | .each _ b | .times b _ | .term b _ _ | .need b _ | .emit _ b | .maxOf b | .prune b => b.claims
  | e@(.under _ _ _ b) | e@(.testedUse _ _ _ _ b) => .helper e :: b.claims
  | e@(.effectiveCount b _) | e@(.sumGains b _) => .helper e :: b.claims
  | .scale c _ _ b => .named c.name :: b.claims
  | .sum a b | .sub a b | .cat a b | .orElse a b | .require a b | .seq a b | .saturate a b | .regime a b _ _
  | .letE _ a b => a.claims ++ b.claims
  | .ite c a b => c.claims ++ a.claims ++ b.claims
  | .claim c args _ | .actingClaim c args _ _ _ => .named c.name :: args.claims
  | .case _ cs => cs.claims
  | .acting parts _ _ _ => parts.claims
  | e@(.updateGains fi fo _ pos rank _) => .helper e :: (fi.claims ++ fo.claims ++ pos.claims ++ rank.claims)
  | e@(.propagationGain fi fo share _) => .helper e :: (fi.claims ++ fo.claims ++ share.claims)

def Args.claims : Args → List ClaimRead
  | .nil => []
  | .cons _ e rest => e.claims ++ rest.claims

def Parts.claims : Parts → List ClaimRead
  | .nil => []
  | .cons e rest => e.claims ++ rest.claims

def Cases.claims : Cases → List ClaimRead
  | .nil => []
  | .cons _ e rest => e.claims ++ rest.claims

def Cond.claims : Cond → List ClaimRead
  | .flag _ | .strIn _ _ | .deviatingAlong _ | .onCopies _ _ | .fixedSums _ _ => []
  | .absent e => e.claims
  | .le a b => a.claims ++ b.claims
  | .not c => c.claims
  | .and a b | .or a b => a.claims ++ b.claims
end

/-- The first alternative listing `v` (`evalCase`'s choice; `fail` where none does, as `evalCase` throws). -/
def Cases.pick (v : String) : Cases → Expr
  | .nil => .fail s!"no rule for '{v}'"
  | .cons values e rest => if values.contains v then e else Cases.pick v rest

/-- Every term of `xs` at most the matching one of `ys` by a constant (no unknown in their difference). -/
def termsBelow (xs ys : List Exp) : Bool :=
  xs.length == ys.length && (xs.zip ys).all fun (x, y) =>
    (x.sub y).all fun (k, q) => !k.startsWith "$" && decide (q ≤ 0)

/-- A saturation `min(a, b)` read exactly: both one term, their difference free of unknowns (`a` at the exact input,
    as `eval` reads it). Otherwise `eval` takes one operand, at least the minimum at every point. -/
def saturateExact (env : Env) (a b : Expr) : Bool :=
  match (eval env.atExact a).run' {}, (eval env b).run' {} with
  | .ok xs, .ok ys => termsBelow xs ys || termsBelow ys xs
  | _, _ => false

/-- For read analysis, keep both operands of every minimum reaching the result unchanged. -/
def Expr.minimumReads : Expr → Expr
  | .letE n a b => .letE n a b.minimumReads
  | .cat a b => .cat a.minimumReads b.minimumReads
  | .ite c a b => .ite c a.minimumReads b.minimumReads
  | .saturate a b => .cat a b
  | e => e

/-- `eval` with the comparison at result-position minima left to `pick`. Both operands run,
    in model order and with the model's effects. All other computations use `eval` unchanged. -/
def projectMin {α : Type} (pick : Exp → Exp → α) (env : Env) : Expr → RuleM (List α)
  | .letE n a b => do
    let v ← eval env a
    projectMin pick { env with bound := (n, v) :: env.bound } b
  | .cat a b => do
    let xs ← projectMin pick env a
    let ys ← projectMin pick env b
    pure (xs ++ ys)
  | .ite c a b => do
    if ← holds env c then projectMin pick env a else projectMin pick env b
  | .saturate a b => do
    let x ← oneTerm (← eval env.atExact a)
    let y ← oneTerm (← eval env b)
    pure [pick x y]
  | e => do
    let xs ← eval env e
    pure (xs.map fun x => pick x x)

/-- Fuse the two projections into one run (`Proofs/Core/Replay.lean`). -/
def pairedTerms := projectMin Prod.mk

/-! ### Decided reads

A vocabulary item whose value the engine's Python decided (an analysis of the graph, or an assumption the engine
derives), with no core fact checker yet: a replay that reads one rests on that decision, so `Core/Cert.lean` rejects
it naming the decider. Graph IR fields, the stated assumption settings and the LP's unknowns are not decided. -/


/-- A propagation share read: a share below 1 or none, listed or the stated default, is the engine's
    (`provenance.derive_propagation`); one at its bound 1 is decided too except where `Expr.decided` finds it free
    (`Env.shareFree`) or covered (`Proofs/Core/Share.lean`). -/
def Env.shareDecided (env : Env) : String :=
  if shareOf env.op env.ctx.assumptions == some Exp.one then
    "propagation share (at its bound 1, read where no proof covers it)"
  else "propagation share (provenance.derive_propagation: a share below 1 or none)"

/-- What decides an op's own entries: whether it has its own `Assumptions.activation_alignments` entry (the global
    setting is stated), and whether the core decides its parameter's update structure (`Core/Structure.lean`) and
    update rank (`Core/Rank.lean`, an exact rank's value aside), from the certificate's `xf` line. -/
structure Own where
  aa : Bool := false
  xf : Bool := false
  rank : Bool := false
  /-- The replay reads the op's share at none, the core's lower reading (`Cert.replay`'s `lower`). -/
  lower : Bool := false
  /-- The core decides the op's init coherence (`Core/Coherence.lean`): its replay reads its sums CLT. -/
  coherent : Bool := false
  /-- The core decides the op's `depth` read: its stream's declared depth (`Core/DepthRead.lean`). -/
  depth : Bool := false
  /-- The core decides the op's score-value overlap and collision floor (`Core/Overlap.lean`): the replay reads them. -/
  overlap : Bool := false
  /-- The core decides the op's average over a width-free count has its values' scale (`Overlap.averages`): both sides
      (`some true`) or above only. Read where the engine's flag is false, the incoherent arm. -/
  fixedAverage : Option Bool := none
  /-- The op's floored-divisor branch rests on its stated per-op premise (`Cert.floorPremised`). -/
  floorPremised : Bool := false
  /-- The engine reads only the op's averaged count coherent, on its stated premise (`Cert.averagePremised`). -/
  averaged : Bool := false
  /-- The decided-read families the check accepts (`Cert.acceptsDecided`): such a read is noted, never charged. -/
  accepts : String → Bool := fun _ => false
  /-- The core shows the op's writes mean zero given the earlier blocks (`Core/DepthTie.lean`). -/
  meanZero : Bool := false
  /-- The core decides the op's lookup read share from its bound counts (`Cert.readShare`): the replay reads it. -/
  readShare : Bool := false

/-- Init coherence read where the core does not decide the op's (`Assumptions.init_coherent`: the engine's entry, or
    unset, which the engine resolves itself and no line may pass off as every sum incoherent). -/
def Own.coherenceDecided (own : Own) : Option String :=
  if own.coherent then none else some "init coherence (Assumptions.init_coherent)"

/-- The claim reading an average coherent (`claims.COHERENT_SUM`), credited on `coherent averages`. -/
def averagedReading : String := "coherent_sum"

/-- Op `out`'s `Assumptions.init_coherent` entry is its averaged count alone, and it sums no coordinate: the
    coherent (Cauchy-Schwarz) reading of the average, attained on its stated premise (`averagedReading`). -/
def averagedPremised (a : Assumptions) (out : String) (sums : Bool) : Bool :=
  !sums && (a.initCoherent.bind (·.lookup out)).any fun dims => dims.map (·.1) == [averagedCount]

/-- The update-built change channels, whose untied depth reading is the assumption's (`Assumptions.depth_coherence`;
    so is `deviation`'s, no change channel, whose depth reads stay refused). -/
def builtChannels : List String := ["shared", "local", "prop_grown"]

/-- A depth tying read the core decides: the engine reads the writes untied where the core shows them mean zero
    (`Own.meanZero`), or, for `depth_how` (`how`), a built channel whose reading is the same tied or not. A `depth_how`
    read is decided only in a built channel or `prop`, where it names its premise (`DepthTie.readings`). -/
def Env.tieDecided (env : Env) (own : Own) (how : Bool) : Option String :=
  let ch := env.ctx.channel
  let dc := env.ctx.assumptions.depthCoherence
  let built := builtChannels.contains ch
  let same := built && depthCoherencePolicy ch true dc == depthCoherencePolicy ch false dc
  if !how && own.meanZero && !env.flag .depthTied ||
      how && (built || ch == "prop") && (own.meanZero && !env.flag .depthTied || same) then none
  else some "depth tying (Assumptions.depth_tied)"

def Var.decided (env : Env) (own : Own) : Var → Option String
  | .readShare => if own.readShare then none else
    some "read_share (vocabulary.read_share: not decided from the bound counts and a stated id law)"
  | .hiddenDiagonal => some "hidden_diagonal (keymask.hidden_diagonal)"
  | .stackDepth => some "stack_depth (depth_stack.stack_depth, vocabulary.earliest)"
  | .rank => if own.rank then none else
    some "update rank (Assumptions.update_ranks: without an xf line, or an exact rank's value, calculus.read_rank)"
  | .share => some env.shareDecided
  | .broadcastMean => some "broadcast mean (Assumptions.broadcast_means)"
  | .acrossOverlap | .acrossEffectiveCount =>
    if own.overlap then none else some "across overlap (Assumptions.across_overlaps, Assumptions.mean_collisions)"
  | .coherentSize => own.coherenceDecided
  | _ => none

def Attr.decided (own : Own) : Attr → Option String
  | .depth => if own.depth then none else some "depth (vocabulary.earliest)"
  | _ => none

/-- An update structure the core decides is not the engine's; one set in `st` without an `xf` line is. -/
def StrVar.decided (env : Env) (own : Own) : StrVar → Option String
  | .structure => match env.op.paramName with
    | some n => if !own.xf && env.ctx.assumptions.structures.any (·.1 == n) then
        some "update structure (the optimizer's, rules.param_structure)" else none
    | none => none
  | .activationAlignment => if own.aa then some "activation alignment (Assumptions.activation_alignments)" else none
  | .depthHow => env.tieDecided own true
  | _ => none

def Flag.decided (env : Env) (own : Own) : Flag → Option String
  | .subgaussianInput => some "subgaussian input (act.subgaussian_read)"
  | .nonpositiveInput => some "nonpositive input (act.nonpositive_read)"
  | .floorBound => if own.floorPremised then none else some "floor bound (base.floor_bound)"
  | .privateInput => some "private input (route.member_private)"
  | .initCoherent => own.coherenceDecided
  | .coherentAverage =>
    if own.averaged || (own.fixedAverage.isSome && !env.flag .coherentAverage) then none else own.coherenceDecided
  | .depthTied => env.tieDecided own false
  | .copyCommon => if env.ctx.assumptions.copyCommon.isSome then some "copy common part (Assumptions.copy_common)"
    else none
  | _ => none

def Str.decided (env : Env) (own : Own) : Str → List String
  | .var v => (v.decided env own).toList
  | .lit _ => []

/-- `e` is the share read itself. -/
def Expr.isShare : Expr → Bool
  | .var .share => true
  | _ => false

/-- A propagation gain's fans `fi`, `fo` as `eval` reads them (none: not one term each). -/
def Env.fans (env : Env) (fi fo : Expr) : Option (Exp × Exp) :=
  match ((do pure (← oneTerm (← eval env fi), ← oneTerm (← eval env fo))) : RuleM (Exp × Exp)).run' {} with
  | .ok p => some p
  | .error _ => none

/-- A share read no result depends on: fan-in at most fan-out on every axis (not a contraction,
    `provenance.contractions`), the stated share none or at most 1, and not the built part; the gain is then the same at
    every share at most 1 or none (`Proofs/Core/Share.lean`, `propagationGainPart_share_free`). -/
def Env.shareFree (env : Env) (fi fo : Expr) (part : String) : Bool :=
  part != "built" && (env.fans fi fo).any (fun (a, b) => a.le b) &&
    (shareOf env.op env.ctx.assumptions).all (·.le Exp.one)

mutual
/-- Whether every `ref n` in `e` sits where its terms reach `e`'s terms and effects unchanged or summed (`mono`: `e`
    itself does; `Expr.decided`'s positions). -/
def Expr.refMono (n : String) (mono : Bool) : Expr → Bool
  | .ref m => m != n || mono
  | .sum a b | .cat a b | .seq a b => a.refMono n mono && b.refMono n mono
  | .ite c a b => c.refMono n && a.refMono n mono && b.refMono n mono
  | .letE m a b => a.refMono n (mono && b.refMono m mono) && (m == n || b.refMono n mono)
  | .emit _ b | .need b _ | .under _ _ _ b | .testedUse _ _ _ _ b => b.refMono n mono
  | .require a b => a.refMono n mono && b.refMono n false
  | .acting parts _ _ _ => parts.refMono n mono
  | .deviation _ _ b | .each _ b | .term b _ _ | .maxOf b | .prune b | .scale _ _ _ b | .times b _
  | .effectiveCount b _ | .sumGains b _ => b.refMono n false
  | .sub a b | .orElse a b | .saturate a b | .regime a b _ _ => a.refMono n false && b.refMono n false
  | .case _ cs => cs.refMono n mono
  | .claim _ args _ | .actingClaim _ args _ _ _ => args.refMono n
  | .updateGains fi fo _ pos rank _ =>
    fi.refMono n false && fo.refMono n false && pos.refMono n false && rank.refMono n false
  | .propagationGain fi fo share _ => fi.refMono n false && fo.refMono n false && share.refMono n false
  | .var _ | .attr _ | .input _ | .change _ | .item _ _ | .unit | .none | .fail _ => true

def Args.refMono (n : String) : Args → Bool
  | .nil => true
  | .cons _ e rest => e.refMono n false && rest.refMono n

def Parts.refMono (n : String) (mono : Bool) : Parts → Bool
  | .nil => true
  | .cons e rest => e.refMono n mono && rest.refMono n mono

def Cases.refMono (n : String) (mono : Bool) : Cases → Bool
  | .nil => true
  | .cons _ e rest => e.refMono n mono && rest.refMono n mono

def Cond.refMono (n : String) : Cond → Bool
  | .absent e => e.refMono n false
  | .le a b => a.refMono n false && b.refMono n false
  | .not c => c.refMono n
  | .and a b | .or a b => a.refMono n && b.refMono n
  | .flag _ | .strIn _ _ | .deviatingAlong _ | .onCopies _ _ | .fixedSums _ _ => true
end

mutual
/-- The decided items `e` reads (any branch). `mono`: `e`'s terms reach the rule's terms and effects unchanged or summed
    (a sum, union, branch, let, effect or `acting` route); there a whole propagation gain's share at its bound 1 is
    covered (`Proofs/Core/Share.lean`: the gain over-states none at a share at most 1 or none), so not decided, and so
    is the core's lower reading there (`Own.lower`: share none, the gain at most the one at any share). A share no
    result depends on (`Env.shareFree`) is not decided anywhere. -/
def Expr.decided (env : Env) (own : Own) (mono : Bool := false) : Expr → List String
  | .var v => (v.decided env own).toList
  | .attr a => (a.decided own).toList
  | .input _ | .change _ | .item _ _ | .unit | .none | .fail _ | .ref _ => []
  | .sum a b | .cat a b | .seq a b => a.decided env own mono ++ b.decided env own mono
  | .ite (.flag .floorBound) a b =>
    (if mono then [] else (Flag.decided env own .floorBound).toList) ++ a.decided env own mono ++ b.decided env own mono
  | .ite c a b => c.decided env own ++ a.decided env own mono ++ b.decided env own mono
  | .letE n a b => a.decided env own (mono && b.refMono n mono) ++ b.decided env own mono
  | .emit _ b | .need b _ | .under _ _ _ b | .testedUse _ _ _ _ b => b.decided env own mono
  | .require a b => a.decided env own mono ++ b.decided env own
  | .acting parts _ _ _ => parts.decided env own mono
  | .case s cs => s.decided env own ++ cs.decided env own mono
  | .deviation _ _ b | .each _ b | .term b _ _ | .maxOf b | .prune b | .scale _ _ _ b => b.decided env own
  | .times b r | .effectiveCount b r | .sumGains b r => b.decided env own ++ r.decided env own
  | .saturate a b =>
    (if mono || saturateExact env a b then [] else ["saturate (a minimum over unknowns)"]) ++
      a.decided env own ++ b.decided env own
  | .sub a b | .orElse a b | .regime a b _ _ => a.decided env own ++ b.decided env own
  | .claim _ args _ | .actingClaim _ args _ _ _ => args.decided env own
  | .updateGains fi fo how pos rank _ =>
    fi.decided env own ++ fo.decided env own ++ how.decided env own ++ pos.decided env own ++ rank.decided env own
  | .propagationGain fi fo share part => fi.decided env own ++ fo.decided env own ++
    if share.isShare && (env.shareFree fi fo part || own.lower && mono && part != "built") then []
    else if mono && part == "whole" && share.isShare && shareOf env.op env.ctx.assumptions == some Exp.one then []
    else share.decided env own

def Args.decided (env : Env) (own : Own) : Args → List String
  | .nil => []
  | .cons _ e rest => e.decided env own ++ rest.decided env own

def Parts.decided (env : Env) (own : Own) (mono : Bool) : Parts → List String
  | .nil => []
  | .cons e rest => e.decided env own mono ++ rest.decided env own mono

def Cases.decided (env : Env) (own : Own) (mono : Bool) : Cases → List String
  | .nil => []
  | .cons _ e rest => e.decided env own mono ++ rest.decided env own mono

def Cond.decided (env : Env) (own : Own) : Cond → List String
  | .flag f => (f.decided env own).toList
  | .fixedSums _ _ => ["fixed sums (vocabulary.fixes_sums)"]
  | .strIn s _ => s.decided env own
  | .deviatingAlong _ | .onCopies _ _ => []
  | .absent e => e.decided env own
  | .le a b => a.decided env own ++ b.decided env own
  | .not c => c.decided env own
  | .and a b | .or a b => a.decided env own ++ b.decided env own
end

/-- A decided item's decider label (`decided`'s items: the text before its parenthesis). -/
def label (item : String) : String := ((item.splitOn " (").head?).getD item

/-- The decided reads `e`'s result over-states (`Expr.decided` covers them in a monotone position only: a whole gain's
    share at its bound 1, a floored divisor's branch above its limit, an inexact saturation), by label. Its terms then
    bound no lower-bound row (`Cert.boundRead`, `Expr.dropOver`). -/
def Expr.overstated (env : Env) (own : Own) (e : Expr) : List String :=
  let covered := e.decided env own true
  ((e.decided env own false).filter (!covered.contains ·)).map label |>.eraseDups

mutual
/-- The fragment `eval_commutes` (`Proofs/Core/Replay.lean`) covers: no comparison anywhere
    (`maxOf`, `prune`, `effectiveCount`, `saturate`, gains and `Cond.le` are out, whatever they read). -/
def Expr.substFrag : Expr → Bool
  | .maxOf _ | .prune _ | .effectiveCount _ _ | .saturate _ _ | .updateGains .. | .sumGains _ _
  | .propagationGain .. => false
  | .input _ | .change _ | .var _ | .item _ _ | .attr _ | .unit | .none | .fail _ | .ref _ => true
  | .each _ b | .scale _ _ _ b | .times b _ | .term b _ _ | .need b _ | .emit _ b | .deviation _ _ b | .under _ _ _ b
  | .testedUse _ _ _ _ b => b.substFrag
  | .sum a b | .sub a b | .cat a b | .orElse a b | .require a b | .seq a b | .regime a b _ _ | .letE _ a b =>
    a.substFrag && b.substFrag
  | .ite c a b => c.substFrag && a.substFrag && b.substFrag
  | .claim _ args _ | .actingClaim _ args _ _ _ => args.substFrag
  | .case _ cs => cs.substFrag
  | .acting parts _ _ _ => parts.substFrag

def Args.substFrag : Args → Bool
  | .nil => true
  | .cons _ e rest => e.substFrag && rest.substFrag

def Parts.substFrag : Parts → Bool
  | .nil => true
  | .cons e rest => e.substFrag && rest.substFrag

def Cases.substFrag : Cases → Bool
  | .nil => true
  | .cons _ e rest => e.substFrag && rest.substFrag

def Cond.substFrag : Cond → Bool
  | .le _ _ => false
  | .flag _ | .strIn _ _ | .deviatingAlong _ | .onCopies _ _ | .fixedSums _ _ => true
  | .absent e => e.substFrag
  | .not c => c.substFrag
  | .and a b | .or a b => a.substFrag && b.substFrag
end

mutual
/-- Whether `e` has a subexpression (itself included, any branch) that `p` holds of. -/
def Expr.has (p : Expr → Bool) (e : Expr) : Bool :=
  p e || match e with
  | .each _ b | .scale _ _ _ b | .times b _ | .maxOf b | .prune b | .term b _ _ | .need b _ | .emit _ b
  | .deviation _ _ b | .effectiveCount b _ | .sumGains b _ | .under _ _ _ b | .testedUse _ _ _ _ b => b.has p
  | .sum a b | .sub a b | .cat a b | .saturate a b | .orElse a b | .letE _ a b | .require a b | .regime a b _ _
  | .seq a b => a.has p || b.has p
  | .ite c a b => c.has p || a.has p || b.has p
  | .claim _ args _ | .actingClaim _ args _ _ _ => args.has p
  | .case _ cs => cs.has p
  | .acting parts _ _ _ => parts.has p
  | .updateGains fi fo _ pos rank _ => fi.has p || fo.has p || pos.has p || rank.has p
  | .propagationGain fi fo share _ => fi.has p || fo.has p || share.has p
  | _ => false

def Args.has (p : Expr → Bool) : Args → Bool
  | .nil => false
  | .cons _ e rest => e.has p || rest.has p

def Parts.has (p : Expr → Bool) : Parts → Bool
  | .nil => false
  | .cons e rest => e.has p || rest.has p

def Cases.has (p : Expr → Bool) : Cases → Bool
  | .nil => false
  | .cons _ e rest => e.has p || rest.has p

def Cond.has (p : Expr → Bool) : Cond → Bool
  | .absent e => e.has p
  | .le a b => a.has p || b.has p
  | .not c => c.has p
  | .and a b | .or a b => a.has p || b.has p
  | _ => false
end

/-- Nodes that can route terms to a different channel. -/
def Expr.routes : Expr → Bool
  | .emit .. | .acting .. | .actingClaim .. => true
  | _ => false

def Expr.effect : Expr → Bool
  | .require .. | .regime .. => true
  | e => e.routes

/-- The indices `prune` keeps of `ts`, by the same `pruneBelow` (`pruneKept_terms`). -/
def pruneKept (ts : List Exp) : List Nat :=
  let idx := (List.range ts.length).zip ts
  idx.filterMap fun (i, t) =>
    if idx.any (fun (j, u) => j != i && pruneBelow t u && (decide (j < i) || !pruneBelow u t)) then none else some i

/-- A specialization's state: the decided items the branch choices read, and the claims they read (a condition's, an
    `orElse`'s empty first operand's). Only the comparison guards throw in `ExceptT`; model errors stay in `RuleM`. -/
abbrev SpecM := StateT (List String × List (Env × ClaimRead)) (ExceptT String RuleM)

def noteDecided (items : List String) : SpecM Unit := modify fun (d, k) => (d ++ items, k)
def noteClaims (env : Env) (claims : List ClaimRead) : SpecM Unit :=
  modify fun (d, k) => (d, k ++ claims.map (env, ·))

/-- The reading a floored divisor's branch premise is keyed by (`assumptions.floor_branch`'s consequence). -/
def floorReading (bound : Bool) : String := s!"floor_bound={if bound then 1 else 0}"

/-- A floored divisor's branch read the replay keeps (`Expr.specialize`: one above its limit). -/
def Expr.isFloorRead : Expr → Bool
  | .ite (.flag .floorBound) _ _ => true
  | _ => false

/-- A floored divisor's branch read at its limit: the branch `env` takes (`a` on the floor-bound side, else `b`) is the
    smaller, termwise by a constant. The divisor is at least both √m and √eps, so its reading is the smaller branch
    (`primitives.norm.through_floor`); the other over-states. -/
def floorExact (env : Env) (a b : Expr) : Bool :=
  let (chosen, other) := if env.flag .floorBound then (a, b) else (b, a)
  match (eval env chosen).run' {}, (eval env other).run' {} with
  | .ok xs, .ok ys => termsBelow xs ys
  | _, _ => false

/-- Both branches evaluate in `env` to the same terms, with no effects: which one a condition takes changes nothing. -/
def branchesAgree (env : Env) (a b : Expr) : Bool :=
  !a.has Expr.effect && !b.has Expr.effect && match (eval env a).run' {}, (eval env b).run' {} with
    | .ok xs, .ok ys => xs == ys
    | _, _ => false

/-- A reference can carry claims from a binding that `Expr.claims` cannot see at the use. -/
def Expr.isRef : Expr → Bool
  | .ref _ => true
  | _ => false

def Expr.blocksMean : Expr → Bool
  | .var .broadcastMean => true
  | e => e.isRef || e.effect

/-- An erasable operand must be self-contained and commute with substitution (`eval_subst`). -/
def Expr.meanOperand (e : Expr) : Bool := e.substFrag && !e.has Expr.blocksMean

/-- Equal canonical singletons: a relative mean at most 1 (or absent) cannot raise the independent term.
    `meanFree_every` covers table replacement at fixed `gs`; the other gradient scale rechecks this guard. -/
def meanFree (env : Env) (t b : Expr) : Bool :=
  t.meanOperand && b.meanOperand &&
    match (eval env t).run' {}, (eval env b).run' {}, (broadcastMeanOf env.op env.ctx.assumptions).run' {} with
    | .ok [x], .ok [y], .ok m => x == y && x == Exp.normalize x && m.all (·.le Exp.one)
    | _, _, _ => false

/-- Keep the raw reads of the agreeing alternative, except a redundant shift under the total absence test. -/
def agreeingReads (env : Env) (own : Own) (takesA : Bool) (c : Cond) (a b : Expr) : List String :=
  match takesA, c, b with
  | true, .absent (.var .broadcastMean), .maxOf (.cat (.sum t (.var .broadcastMean)) y) =>
    if a.meanOperand && meanFree env t y then t.decided env own ++ y.decided env own else b.decided env own
  | _, _, _ => (if takesA then b else a).decided env own

mutual
/-- `e` with each branch an evaluation in `env` takes chosen (`ite`, `case`, `orElse`), decided by the model's own
    `holds`, `eval` and `Env.str`, so that `linear`, `claims` and `decided` see only what that evaluation reads; the
    decided items a choice reads are recorded (`own`: `Str.decided`'s). A choice that may read an unknown is refused
    (`tainted`: the let-names bound to values that may hold one): a condition that compares one, an `orElse` whose
    first operand is not `linear`. An `each` is kept whole: its body runs once per input. -/
def Expr.specialize (env : Env) (own : Own) (tainted : List String) : Expr → SpecM Expr
  | .ite (.flag .floorBound) a b => do
    let chosen ← if env.flag .floorBound then a.specialize env own tainted else b.specialize env own tainted
    -- at its limit the branch is no read; above it the read stays, for `Expr.decided` to cover or name
    if floorExact env a b then pure chosen else pure (.ite (.flag .floorBound) chosen chosen)
  | .ite c a b => do
    if c.has Expr.effect then liftM (throw "an effect in a branch condition" : RuleM Unit)
    if !c.linear tainted then throw "a branch condition compares an unknown"
    noteClaims env c.claims
    let takesA ← holds env c
    -- A decided choice between agreeing branches is no read. Where accepted, noting it is the weaker charge.
    let read := c.decided env own
    -- A discarded reference's binding would be invisible to the fixed-path claim check.
    if !read.isEmpty && !read.all (own.accepts ∘ label) && !(if takesA then b else a).has Expr.isRef &&
        branchesAgree env a b then
      noteDecided (agreeingReads env own takesA c a b)
      -- a term no result keeps reads the claims of the branches it takes, as a kept one does
      noteClaims env (← if takesA then b.specialize env own tainted else a.specialize env own tainted).claims
    else noteDecided read
    if takesA then a.specialize env own tainted else b.specialize env own tainted
  | .case s cs => do
    noteDecided (s.decided env own)
    cs.specialize env own tainted (← env.str s)
  | .orElse a b => do
    if !a.linear tainted then throw "an orElse's first operand compares an unknown"
    noteDecided (a.decided env own)
    if (← eval env a).isEmpty then
      if a.has Expr.effect then liftM (throw "an effect in an empty orElse arm" : RuleM Unit)
      noteClaims env a.claims
      b.specialize env own tainted
    else a.specialize env own tainted
  | .letE n v b => do
    let v' ← v.specialize env own tainted
    let inner := { env with bound := (n, ← eval env v) :: env.bound }
    return .letE n v' (← b.specialize inner own (if v.tainted tainted then n :: tainted else tainted))
  | .sum a b => return .sum (← a.specialize env own tainted) (← b.specialize env own tainted)
  | .sub a b => return .sub (← a.specialize env own tainted) (← b.specialize env own tainted)
  | .cat a b => return .cat (← a.specialize env own tainted) (← b.specialize env own tainted)
  | .saturate a b => return .saturate (← a.specialize env.atExact own tainted) (← b.specialize env own tainted)
  | .require a b => return .require (← a.specialize env own tainted) (← b.specialize env own tainted)
  | .seq a b => return .seq (← a.specialize env own tainted) (← b.specialize env own tainted)
  | .regime a b s w => return .regime (← a.specialize env own tainted) (← b.specialize env own tainted) s w
  | .scale c n t b => return .scale c n t (← b.specialize env own tainted)
  | .times b r => return .times (← b.specialize env own tainted) r
  | .maxOf (.cat (.sum t (.var .broadcastMean)) b) => do
    let b' ← b.specialize env own tainted
    let t' ← t.specialize env own tainted
    if meanFree env t b then
      noteClaims env t'.claims
      noteDecided (t.decided env own)
      return .maxOf b'
    return .maxOf (.cat (.sum t' (.var .broadcastMean)) b')
  | .maxOf b => return .maxOf (← b.specialize env own tainted)
  | .prune b => do
    -- Selecting only kept terms can erase a run that emitted all its results to another channel.
    if b.has Expr.effect then liftM (throw "a prune over effects" : RuleM Unit)
    let b' ← b.specialize env own tainted
    if !b'.tainted tainted then return .prune b'
    let ts ← eval env b'
    let kept := pruneKept ts
    -- Without a surviving projection nothing else records the body's reads or claims.
    if kept.isEmpty then
      if b.has Expr.isRef then throw "an empty prune may discard a binding's claims"
      noteDecided (b'.decided env own)
      noteClaims env b'.claims
    return kept.foldr (fun i e => .cat (.term b' i (some ts.length)) e) .none
  | .term b i n => return .term (← b.specialize env own tainted) i n
  | .need b w => return .need (← b.specialize env own tainted) w
  -- the premises read here are noted as readings (`statedReading`), and the transparent wrapper dropped
  | .under ps over initOnly b => do
    noteClaims env ((underPremises env ps over initOnly).map (.named ∘ statedReading))
    b.specialize env own tainted
  | .testedUse how fanIn positions routed b => do
    noteClaims env ((testedUsePremises env how fanIn positions routed).map (.named ∘ statedReading))
    b.specialize env own tainted
  | .emit ch b => return .emit ch (← b.specialize env own tainted)
  | .deviation i ax o => return .deviation i ax (← o.specialize env own tainted)
  | .effectiveCount s how => return .effectiveCount (← s.specialize env own tainted) how
  | .sumGains s how => return .sumGains (← s.specialize env own tainted) how
  | .claim c args p => return .claim c (← args.specialize env own tainted) p
  | .actingClaim c args i g d => return .actingClaim c (← args.specialize env own tainted) i g d
  | .acting parts i g d => return .acting (← parts.specialize env own tainted) i g d
  | .updateGains fi fo how pos rank part =>
    return .updateGains (← fi.specialize env own tainted) (← fo.specialize env own tainted) how
      (← pos.specialize env own tainted) (← rank.specialize env own tainted) part
  | .propagationGain fi fo share part =>
    return .propagationGain (← fi.specialize env own tainted) (← fo.specialize env own tainted)
      (← share.specialize env own tainted) part
  | e => pure e

def Args.specialize (env : Env) (own : Own) (tainted : List String) : Args → SpecM Args
  | .nil => pure .nil
  | .cons n e rest => return .cons n (← e.specialize env own tainted) (← rest.specialize env own tainted)

def Parts.specialize (env : Env) (own : Own) (tainted : List String) : Parts → SpecM Parts
  | .nil => pure .nil
  | .cons e rest => return .cons (← e.specialize env own tainted) (← rest.specialize env own tainted)

/-- `(Cases.pick v cs).specialize`. -/
def Cases.specialize (env : Env) (own : Own) (tainted : List String) (v : String) : Cases → SpecM Expr
  | .nil => pure (.fail s!"no rule for '{v}'")
  | .cons values e rest => if values.contains v then e.specialize env own tainted else rest.specialize env own tainted v
end

end TensorEngine.Rules
