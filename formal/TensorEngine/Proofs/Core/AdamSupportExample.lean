/- Boundary probes, not a proof of the string parser. Exercise both
   routes, both operand orders, and a compiled loss bypassing the gate. -/
import TensorEngine.Proofs.Core.AdamSupportRules
import TensorEngine.Proofs.Core.AdamCompileSound
import TensorEngine.Proofs.TrainedSupport.Motion

namespace TensorEngine.Core.AdamCompile.Example

open Plan Programs Programs.AdamNet

private def unary (body : String) : String :=
  " vd=_;_;w:1 vt=" ++ ("term 3 b 0 0 _ p 0 0 _ f 1 2 d n1 0 " ++ body).replace " " "%20"

private def rms (input name : String) : String :=
  "kind=norm norm_kind=rms in=" ++ input ++ " out=" ++ name ++ " pname=" ++ name ++
    " law=const execTranspose=0 adGroup=2:1/10:1 adFloor=1/100" ++
    unary ("9 in 0 3 0 1 2 co 3 0 1 2 sq 1 0 red 2 0 1 1 2 1 leaf 0 co 2 0 1 add 2 2 3 " ++
      "co 2 0 1 rsqrt 1 4 co 3 0 1 2 mul 2 0 5 leaf 1 2 co 3 0 1 2 mul 2 6 7 8 " ++
      "1 1 n1 2 1 n1 2 9 _ _ mean b _ _ _ p _")

private def gain (name : String) : List String :=
  ["xf " ++ name ++ " elementwise", "sx " ++ name ++ " adam_step_bound adam_damping 1 0 0 0",
   "coef lr " ++ name ++ " 0", "coef eps " ++ name ++ " -1", "coef wd " ++ name ++ " 0"]

-- Exercise non-unit coefficients, residual addition and two trainable gains.
private def normalized : String :=
  let ls := wire.splitOn "\n"
  let add := "kind=add in=x;y out=s" ++ unary
    "3 in 0 3 0 1 2 in 1 3 0 1 2 co 3 0 1 2 add 2 0 1 2 2 1 n1 2 1 n1 2 1 n1 2 3 _ _ _"
  let body := ((ls.drop 1).take 5).map fun l =>
    (((l.drop 5).toString).replace "in=x " "in=m ").replace "adGroup=1:" "adGroup=3:"
  let read := ((ls[6]!.drop 5).toString).replace "in=y " "in=t "
  let ops := (rms "x" "m" :: body ++ [add,rms "s" "t",read]).mapIdx fun j l =>
    "op " ++ toString (j+1) ++ " " ++ l
  let fields := (ls.drop 7).flatMap fun l =>
    if l.startsWith "point " then
      ["var 10 sigma m","var 11 mu m","var 12 sigma t","var 13 mu t",l ++ " 0 0 0 0"]
    else [l.replace "0,1:1,0" "0,1:1,1"]
  "\n".intercalate ([ls[0]!] ++ ops ++ fields ++ gain "m" ++ gain "t")

private def probe (w : String) (k : Nat) : Except String String := do
  let c ← Cert.parse w
  let B ← compile c
  let p := B.plan
  if h : k < p.layers.size then
    let i : p.Key := ⟨k,h⟩
    let some _ := p.gate c i | throw "no wire match"
    if !p.supportsAll then
      if !p.supports i && (p.uses i).isEmpty then return "dead"
      return "refused"
    let _ ← compileSupported c
    match Support.check p i with
    | some ⟨_,.gated _⟩ =>
      if p.supportsGated i then return "gated"
      return "proportional"
    | some ⟨_,.direct ..⟩ =>
      if p.layers.all (fun l => l.op != .rms) then return "direct"
      throw "unexpected gain"
    | none => throw "not checked"
  throw "index"

#guard (probe wire 4).toOption == some "direct"
#guard (probe normalized 5).toOption == some "gated"
#guard (probe (normalized.replace "in=a;b" "in=b;a") 5).toOption == some "gated"
#guard (probe (normalized.replace "3:1/10:1 pname=V" "5:1/10:1 pname=V") 5).toOption ==
  some "proportional"
#guard (probe (wire.replace "in=z " "in=a ") 4).toOption == some "dead"

variable {p : Plan} (L : p.Library)

/-- In particular, Gated cannot be the success criterion for the
    unmodified wire: there is no constant-initialized gain. -/
theorem no_gain (h : p.layers.all fun l => l.op != .rms) :
    IsEmpty ((net L).Gated p.run.steps) := by
  constructor
  intro B
  have hn : (p.layer B.mid.gain.1).op ≠ .rms := by
    simpa [layer] using Array.all_eq_true.mp h B.mid.gain.1.val B.mid.gain.1.isLt
  have he := B.mid.init
  change p.vstart _ = _ at he
  simp [vstart, hn] at he

/-- Not just outside the syntax: the cotangent at an unused product
    is identically zero at every innovation, even after training. -/
theorem dead {i : p.Key} (op : (p.layer i).op = .mul) (h : p.uses i = [])
    (s : ℕ) (x : p.Pos) (a : p.Col) (ξ : Support.Noise L) :
    Support.cotan L s i x a ξ = 0 := by
  rw [Support.collect L ξ (by rw [op]; decide), h]
  rfl

/- Kernel witness on a typed plan. Metadata is immaterial here: no
   assertion of wire matching for this separate constructed example. -/
private def layers (md : Cert.GOp) : Array Layer :=
  let mk := fun op xs y ps => Layer.mk ⟨⟨md, op, xs, y⟩, ps⟩ ⟨2,1/10,1⟩ 1
  let d := Shape.stream 1
  let h := Shape.stream 2
  #[mk .lookup [.fixed 2] d [],
    mk .rms [d] d [0],
    mk .linear [d] h [1],
    mk .silu [h] h [2],
    mk .linear [d] h [1],
    mk .mul [h,h] h [3,4],
    mk .linear [h] d [5],
    mk .add [d,d] d [0,6],
    mk .rms [d] d [7],
    mk .readout [d] (.fixed 2) [8]]

private def closed (md : Cert.GOp) : Closed :=
  let p : Plan := ⟨⟨9/10,19/20,3,2,#[0,1],#[1,1]⟩, layers md, by
    norm_num [ready, layers]
    intro i
    fin_cases i <;> norm_num⟩
  ⟨p, by rfl⟩

private def md : Cert.GOp :=
  { ins := [], encs := [], out := "", stream := none, param := none, factor := none,
    budget := [], unit := false, mapped := false, split := false, zero := false, prog := none, draw := false,
    unknown := false, psum := false, odd := [], carry := [], blocks := [], regroup := [], sums := [], joint := [],
    addends := false, joins := false, overlap := {}, loss := false, sends := [], csum := false, osum := false,
    live := false, ignored := false, cut := [], fields := [] }

def trainedBlock : Closed := closed md

local notation "Q" => Closed.plan trainedBlock
local notation "Lib" => Closed.library trainedBlock

def product : (Q).Key := ⟨5, by change 5 < 10; decide⟩

set_option maxRecDepth 8192 in
set_option maxHeartbeats 1500000 in
theorem accepted : (Q).supportsGated product := by decide +kernel

set_option maxRecDepth 8192 in
/-- An accepted two-position plan where a constant-initialized gain
    genuinely moves in limiting mean square after one update. -/
theorem moving :
    let N := net Lib
    let T := (Q).run.steps
    ∃ k base, N.vinit k = some base ∧ ∃ c > (0 : ℝ), RowStats (M := N.nMat T) (fun _ z j =>
      (N.trained T 1 (.vpar k) z j - base)^2) c := by
  obtain ⟨f,h⟩ := Support.gated_sound Lib accepted
  obtain ⟨B,_⟩ := h ⟨0,by decide⟩ (Q).zero (by decide +kernel)
  have rate : ∀ i : Fin 10, ((Q).layer i).group.lr ≠ 0 := by decide +kernel
  have hr : (net Lib).vlr B.mid.gain ≠ 0 := by
    change (((Q).layer B.mid.gain.1).group.lr : ℝ) ≠ 0
    exact_mod_cast rate B.mid.gain.1
  exact ⟨B.mid.gain,B.mid.base,B.mid.init,B.movement (poly Lib) (wf Lib) (by decide) hr⟩

#print axioms accepted
#print axioms moving
#print axioms Plan.Support.Residual.sources_iff
#print axioms Plan.Support.gated_sound
#print axioms Plan.Support.supports_sound
#print axioms Plan.Gate.edge_positive
#print axioms Plan.Gate.attained
#print axioms Plan.checkSupport_sound
#print axioms no_gain
#print axioms dead

end TensorEngine.Core.AdamCompile.Example
