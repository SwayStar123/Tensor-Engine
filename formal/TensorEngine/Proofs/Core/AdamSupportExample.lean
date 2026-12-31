/- Boundary probes, not a proof of the string parser. Exercise both
   routes, both operand orders, and rejection of a loss bypassing the gate. -/
import TensorEngine.Proofs.Core.AdamSupportRules
import TensorEngine.Proofs.Core.AdamCompileSound
import TensorEngine.Proofs.TrainedSupport.ScheduledMotion

namespace TensorEngine.Core.AdamCompile.Example

open Plan Programs Programs.AdamNet

private def unary (body : String) : String :=
  " vt=" ++ ("term 3 b 0 0 _ p 0 0 _ f 1 2 d n1 0 " ++ body).replace " " "%20"

private def rms (input name : String) : String :=
  "kind=norm norm_kind=rms in=" ++ input ++ " out=" ++ name ++ " pname=" ++ name ++
    " vmap=0 pview=0 adUse=1 groups=0 adStep=adam:1:1:1:0 law=const store=const execTranspose=0 adGroup=2:1/10:1 adFloor=1/100" ++
    " adFloorPolicy=2;1:1/100:float32:float32:float32:cpu;2:1/100:float32:float32:float32:cpu" ++
    " adBase=2:1/10:1:1/10 adGauge=1:1:0 adPowers=0:-1:0 adInit=const adDecay=1/10 adBetas=9/10:19/20" ++
    unary ("9 in 0 3 0 1 2 co 3 0 1 2 sq 1 0 red 2 0 1 1 2 1 leaf 0 co 2 0 1 add 2 2 3 " ++
      "co 2 0 1 rsqrt 1 4 co 3 0 1 2 mul 2 0 5 leaf 1 2 co 3 0 1 2 mul 2 6 7 8 " ++
      "1 1 n1 2 1 n1 2 9 _ _ mean b _ _ _ p _")

private def gain (name : String) : List String :=
  ["xf " ++ name ++ " normalised entry 1 1 0", "sx " ++ name ++ " adam_step_bound adam_damping 1 0 0 0",
   "coef lr " ++ name ++ " 0", "coef eps " ++ name ++ " -1", "coef wd " ++ name ++ " 0"]

-- Exercise non-unit coefficients, residual addition and two trainable gains.
private def normalized : String :=
  let ls := wire.splitOn "\n"
  let add := "kind=add in=x;y out=s" ++ unary
    "3 in 0 3 0 1 2 in 1 3 0 1 2 co 3 0 1 2 add 2 0 1 2 2 1 n1 2 1 n1 2 1 n1 2 3 _ _ _"
  let body := ((ls.drop 1).take 5).map fun l =>
    let op := ((l.drop 5).toString).replace "in=x " "in=m "
    (op.replace "adGroup=1:" "adGroup=3:").replace "adGauge=2:1/2:" "adGauge=2:3/2:"
  let read := ((ls[6]!.drop 5).toString).replace "in=y " "in=t "
  let ops := (rms "x" "m" :: body ++ [add,rms "s" "t",read]).mapIdx fun j l =>
    "op " ++ toString (j+1) ++ " " ++ l
  let fields := (ls.drop 7).flatMap fun l =>
    if l.startsWith "point " then
      ["var 10 sigma m","var 11 mu m","var 12 sigma t","var 13 mu t",l ++ " 0 0 0 0"]
    else [l.replace "0,1:1,0" "0,1:1,1"]
  "\n".intercalate ([ls[0]!] ++ ops ++ fields ++ gain "m" ++ gain "t")

-- All checks must reach the gate reader. An early parser or compiler
-- refusal is not an acceptable negative result.
private def probe (w : String) : Except String (List Bool × Bool × Bool) := do
  let c ← Cert.parse w
  match h : compileFixed c with
  | .error e => throw e
  | .ok b =>
    let p := b.plan
    let src := Closed.origin h
    let sites := (List.finRange p.layers.size).filter (fun i => (p.layer i).op == .mul)
    unless p.wireGates src do throw "unbound product"
    let full := (compileSupported c).toOption.isSome
    unless full == p.checkSupport src do throw "closed verdict mismatch"
    return (sites.map p.supportsGated, full, p.checkEdges src)

private def changeV (s name : String) : String :=
  "\n".intercalate ((s.splitOn "\n").map fun l =>
    if l.contains ("pname=" ++ name ++ " ") then
      (l.replace "adGroup=3:" "adGroup=5:").replace "adGauge=2:3/2:" "adGauge=2:5/2:"
    else l)

-- All five projection uses, including lookup and readout. At U,V,W
-- the unfused group scale is 3. Check magnitude as well as support:
-- dropping or squaring the literal would still be nonzero.
#guard Id.run do
  let text := normalized.replace "factor=1 adUse=1" "factor=1 adUse=-1/2"
  let .ok c := Cert.parse text | return false
  let .ok b := compileSupported c | return false
  let gs := (b.plan.layers.toList.filter (·.g.factor.isSome)).map (·.group)
  return gs.map Group.scale == [-1/2,-3/2,-3/2,-3/2,-1/2] &&
    gs.all (fun g => g.lr == 1/10 && g.eps == 1 && g.decay == 1/10)

-- A zero down projection is executable, but has no support. A gain
-- without a factor port cannot absorb another literal into its init.
#guard Id.run do
  let text := "\n".intercalate ((normalized.splitOn "\n").map fun l =>
    if l.contains "in=z " then l.replace "adUse=1" "adUse=0" else l)
  return (probe text).toOption == some ([false],false,false)
#guard (probe (normalized.replace "adUse=1 groups=0 adStep" "adUse=2 groups=0 adStep")).toOption == none

-- The same structural fork and a valid trainer. The second update erases
-- the draw exactly at 100; a negative retention at 101 is admissible.
#guard (probe (normalized.replace "1/2,1,1/4" "1/2,100,1/4")).toOption == some ([true],false,false)
#guard (probe (normalized.replace "1/2,1,1/4" "1/2,101,1/4")).toOption == some ([true],true,true)

#guard (probe wire).toOption == some ([false],false,true)
#guard (probe normalized).toOption == some ([true],true,true)
#guard (probe (normalized.replace "in=a;b" "in=b;a")).toOption == some ([true],true,true)
#guard (probe (changeV normalized "V")).toOption ==
  some ([true],true,true)
#guard (probe (wire.replace "in=z " "in=a ")).toOption == none

-- Insert a second residual fork with distinct matrix and gain keys.
private def stacked : String :=
  let ls := normalized.splitOn "\n"
  let copy := ((ls.drop 1).take 7).mapIdx fun j l =>
    let body := (l.drop 5).toString
    let renamed := ["m","u","a","b","z","y","s"].foldl (fun t k =>
      ((t.replace ("out=" ++ k ++ " ") ("out=" ++ k ++ "2 ")).replace
        ("in=" ++ k ++ " ") ("in=" ++ k ++ "2 "))) body
    let renamed := (((renamed.replace "in=x " "in=s ").replace "in=a;b " "in=a2;b2 ").replace
      "in=x;y " "in=s;y2 ").replace "pname=m " "pname=m2 "
    "op " ++ toString (j+8) ++ " " ++ ["U","V","W"].foldl
      (fun t k => t.replace ("pname=" ++ k ++ " ") ("pname=" ++ k ++ "2 ")) renamed
  let last := ["op 15 " ++ ((ls[8]!.drop 5).toString.replace "in=s " "in=s2 "),
    "op 16 " ++ (ls[9]!.drop 5).toString]
  let fields := (ls.drop 10).flatMap fun l =>
    if l.startsWith "point " then
      ["var 14 sigma m2","var 15 mu m2","var 16 sigma U2","var 17 mu U2",
       "var 18 sigma V2","var 19 mu V2","var 20 sigma W2","var 21 mu W2", l ++ " 0 0 -1/2 -1 -1/2 -1 -1/2 -1"]
    else [l]
  let groups := ["U","V","W"].flatMap fun k =>
    (ls.filter (fun l => l.contains (" " ++ k ++ " ") && !l.startsWith "op ")).map fun l =>
      l.replace (" " ++ k ++ " ") (" " ++ k ++ "2 ")
  "\n".intercalate (ls.take 8 ++ copy ++ last ++ fields ++ gain "m2" ++ groups)

#guard (probe stacked).toOption == some ([true,true],true,true)
#guard (probe (changeV stacked "V2")).toOption ==
  some ([true,true],true,true)
#guard (probe (stacked.replace "in=z2 " "in=a2 ")).toOption == none

variable {p : Plan} (L : p.Library)

/-- In particular, Gated cannot be the success criterion for the
    unmodified wire: there is no constant-initialized gain. -/
theorem no_gain (h : p.layers.all fun l => l.op != .rms) :
    IsEmpty ((net L).GatedW p.schedule p.run.steps) := by
  constructor
  intro B
  have hn : (p.layer (B.panel 0).mid.gain.1).op ≠ .rms := by
    simpa [layer] using Array.all_eq_true.mp h (B.panel 0).mid.gain.1.val (B.panel 0).mid.gain.1.isLt
  have he := (B.panel 0).mid.init
  change p.vstart _ = _ at he
  simp [vstart, hn] at he

/-- Not just outside the syntax: the cotangent at an unused product
    is identically zero at every innovation, even after training. -/
theorem dead {i : p.Key} (op : (p.layer i).op = .mul) (h : p.uses i = [])
    (s : ℕ) (x : p.Pos) (a : p.Col) (ξ : Support.Noise (Support.fixed L)) :
    Support.cotan (Support.fixed L) s i x a ξ = 0 := by
  rw [Support.collect (Support.fixed L) ξ (by rw [op]; decide), h]
  rfl

/- Kernel witness on a typed plan with signed, unequal, nonunit
   projection literals. Metadata is immaterial here: no
   assertion of wire matching for this separate constructed example. -/
private def layers (md : Cert.GOp) : Array Layer :=
  let mk := fun op xs y ps lit => Layer.mk
    ⟨⟨md, op, xs, y, if op == .readout then -1 else if op == .linear then -1/2 else 0⟩, ps⟩
    ⟨2,1,1,1/10,1,1/10,lit,by decide⟩ .runtime
  let d := Shape.stream 1
  let h := Shape.stream 2
  #[mk .lookup [.fixed 2] d [] (-2),
    mk .rms [d] d [0] 1,
    mk .linear [d] h [1] (-3/4),
    mk .silu [h] h [2] 1,
    mk .linear [d] h [1] (1/4),
    mk .mul [h,h] h [3,4] 1,
    mk .linear [h] d [5] (-1/2),
    mk .add [d,d] d [0,6] 1,
    mk .rms [d] d [7] 1,
    mk .readout [d] (.fixed 2) [8] (-3)]

private def residualBlock (md : Cert.GOp) : Closed :=
  let p := Plan.build ⟨9/10,19/20,3,2,#[0,1],#[1,1],![1/2,1,1/4]⟩ (layers md) (by
    norm_num [ready, layers]
    intro i
    fin_cases i <;> norm_num [Group.eps])
  ⟨p, by rfl⟩

private def md : Cert.GOp :=
  { ins := [], encs := [], out := "", stream := none, param := none, factor := none,
    budget := [], unit := false, mapped := false, split := false, zero := false, prog := none, draw := false,
    unknown := false, psum := false, odd := [], carry := [], blocks := [], regroup := [], sums := [], joint := [],
    addends := false, joins := false, overlap := {}, loss := false, sends := [], csum := false, osum := false,
    live := false, ignored := false, cut := [], fields := [] }

def trainedBlock : Closed := residualBlock md

local notation "Q" => Closed.plan trainedBlock
local notation "Lib" => (Closed.library trainedBlock (fun _ => Subtype.mk 1 one_pos))

def product : (Q).Key := ⟨5, by change 5 < 10; decide⟩

set_option maxRecDepth 8192 in
set_option maxHeartbeats 1500000 in
theorem accepted : (Q).supportsGated product := by decide +kernel

set_option maxRecDepth 8192 in
/-- An accepted two-position plan where a constant-initialized gain
    moves beyond pure decay in limiting mean square after one update. -/
theorem moving :
    let N := net Lib
    let T := (Q).run.steps
    ∃ k base, N.vinit k = some base ∧ ∃ c > (0 : ℝ), RowStats (M := N.nMat T) (fun _ z j =>
      (N.trainedW (Q).schedule T z 1 (.vpar k) j - N.retainV (Q).schedule 1 k * base)^2) c := by
  obtain ⟨f,h⟩ := Support.gated_sound Lib accepted
  obtain ⟨B,_⟩ := h ⟨0,by decide⟩ (Q).zero (by decide +kernel)
  have rate : ∀ i : Fin 10, ((Q).layer i).group.lr ≠ 0 := by decide +kernel
  have hr : (net Lib).vlr (B.panel 0).mid.gain ≠ 0 := by
    change (((Q).layer (B.panel 0).mid.gain.1).group.lr : ℝ) ≠ 0
    exact_mod_cast rate (B.panel 0).mid.gain.1
  have hw : ((Q).schedule.vec (B.panel 0).mid.gain).rate 0 ≠ 0 := by
    change ((Q).run.rate 0 : ℝ) ≠ 0
    exact_mod_cast (show (Q).run.rate 0 ≠ 0 by decide +kernel)
  exact ⟨(B.panel 0).mid.gain,(B.panel 0).mid.base,(B.panel 0).mid.init,B.movement (poly Lib) (wf Lib) (by decide) hr hw⟩

set_option maxRecDepth 8192 in
theorem retains : (Q).checkRetention := by
  apply checkRetention_iff.mpr
  have h : ∀ (i : Fin 10) (t : Fin 3),
      let g := ((Q).layer i).group
      1 - g.lr0 * (Q).run.rate t * g.wd0 ≠ 0 := by decide +kernel
  exact fun i t ht => h i ⟨t,ht⟩

set_option maxRecDepth 8192 in
/-- Global multiplier 100 makes the second retention exactly zero. -/
theorem erasure_refused : ¬ ((Q).scaledRates 100).checkRetention := by
  intro h
  have he := checkRetention_iff.mp h (⟨1,by decide⟩) 1 (by decide)
  apply he
  decide +kernel

set_option maxRecDepth 8192 in
/-- Both product VJPs at every step of the three-update witness. -/
theorem scheduled_both :
    let N := net Lib
    let T := (Q).run.steps
    ∃ B : N.GatedW (Q).schedule T, ∀ t ≤ T,
      ∀ e ∈ [(B.panel t).lin.expr, RE.lip Ops.silu ((B.panel t).act.row (B.panel t).i).expr],
      ∃ c > (0 : ℝ), RowStats (M := N.nMat T) (fun _ z j =>
        Ops.mulElem (N.trainedW (Q).schedule T z t ((B.panel t).dy.row (B.panel t).i).expr j)
          (N.trainedW (Q).schedule T z t e j) ^ 2) c := by
  obtain ⟨f,h⟩ := Support.gated_sound Lib accepted
  obtain ⟨B,_⟩ := h ⟨0,by decide⟩ (Q).zero (by decide +kernel)
  refine ⟨B,fun t ht e he => ?_⟩
  exact ⟨_, B.trained (poly Lib) (wf Lib) ht (B.keeps (retained Lib retains ht)) e he⟩

#print axioms retains
#print axioms erasure_refused
#print axioms scheduled_both
#print axioms accepted
#print axioms moving
#print axioms Plan.Support.Residual.sources_iff
#print axioms Plan.Support.gated_sound
#print axioms Plan.Support.supports_sound
#print axioms Plan.Gate.edge_positive
#print axioms Plan.Gate.attained
#print axioms Plan.checkSupport_sound
#print axioms Plan.checkSupport_edges
#print axioms Plan.checkEdges_sound
#print axioms no_gain
#print axioms dead

end TensorEngine.Core.AdamCompile.Example
