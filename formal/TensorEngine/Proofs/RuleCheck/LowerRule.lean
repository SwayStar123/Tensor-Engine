/- The part of `Proofs/RuleCheck/Lower.lean` with the results about the rule model's records and helpers. -/
import TensorEngine.Proofs.RuleCheck.GenRules
import TensorEngine.Proofs.RuleCheck.LowerBasic

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 4000000

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

/-! ### the bridge: per op, which lower claim -/

/-- An op's forward exponent is attained, given its inputs' (one constructor per covered case; `hid` the lower
    claim: the exact identity, a non-cancellation bound, claims.rms_norm_output_lower, a ReLU of a symmetric input).
    Constructors take the real quantities of the op's parameters with their scales from below. -/
inductive LowHyp (A : Finset String) (r : String → ℝ) : OpInfo → Option ParamScales → Ctx → List (ℝ → ℝ) →
    (ℝ → ℝ) → Prop
  | linearInit {op : OpInfo} {σ : Exp} {μ g : Option Exp} {ctx : Ctx} {k : Exp} {qx : ℝ → ℝ}
      {rest : List (ℝ → ℝ)} {qy s2 kk n : ℝ → ℝ} (hk : op.kind = "linear") (hf : ctx.factor = some k)
      (hcoh : initCoherent op ctx.assumptions = false) (hs2 : Lower A r s2 σ) (hkk : Lower A r kk k)
      (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r (fans op).1)
      (hid : ∀ N : ℝ, 1 ≤ N → qy N = kk N * s2 N * (n N * qx N)) :
      LowHyp A r op (some ⟨some σ, μ, g⟩) ctx (qx :: rest) qy
  | biasZero {op : OpInfo} {μ : Option Exp} {gr : Exp} {ctx : Ctx} {qx : ℝ → ℝ} {rest : List (ℝ → ℝ)}
      {qy : ℝ → ℝ} (hk : op.kind = "bias") (c : ℝ) (hc : 0 < c) (hid : ∀ N : ℝ, 1 ≤ N → c * qx N ≤ qy N) :
      LowHyp A r op (some ⟨none, μ, some gr⟩) ctx (qx :: rest) qy
  | actRelu {op : OpInfo} {p : Option ParamScales} {ctx : Ctx} {qx : ℝ → ℝ} {rest : List (ℝ → ℝ)} {qy : ℝ → ℝ}
      (hk : op.kind = "act") (hf : op.fn = "relu") (c : ℝ) (hc : 0 < c) (hid : ∀ N : ℝ, 1 ≤ N → c * qx N ≤ qy N) :
      LowHyp A r op p ctx (qx :: rest) qy
  | normRms {op : OpInfo} {σ : Exp} {μ g : Option Exp} {ctx : Ctx} {qx : ℝ → ℝ} {rest : List (ℝ → ℝ)}
      {qy qg : ℝ → ℝ} (hk : op.kind = "norm") (hfb : op.floorBound = false) (hl : op.normKind ≠ "l2")
      (hg : Lower A r qg σ) (c : ℝ) (hc : 0 < c)
      (hid : ∀ N : ℝ, 1 ≤ N → c * qg N ≤ qy N) :
      LowHyp A r op (some ⟨some σ, μ, g⟩) ctx (qx :: rest) qy
  | norm {op : OpInfo} {p : Option ParamScales} {ctx : Ctx} {g : Exp} {qx : ℝ → ℝ} {rest : List (ℝ → ℝ)}
      {qy qg : ℝ → ℝ} (hk : op.kind = "norm") (hfb : op.floorBound = false) (hno : normOutput op p = pure g)
      (hg : Lower A r qg g) (c : ℝ)
      (hc : 0 < c) (hid : ∀ N : ℝ, 1 ≤ N → c * qg N ≤ qy N) : LowHyp A r op p ctx (qx :: rest) qy
  | stream {op : OpInfo} {p : Option ParamScales} {ctx : Ctx} {qx : ℝ → ℝ} {rest : List (ℝ → ℝ)} {qy : ℝ → ℝ}
      (hk : op.kind = "stream") (hid : ∀ N : ℝ, 1 ≤ N → qy N = qx N) : LowHyp A r op p ctx (qx :: rest) qy
  | residual {op : OpInfo} {p : Option ParamScales} {ctx : Ctx} {k d : Exp} {qx qy : ℝ → ℝ} {rest : List (ℝ → ℝ)}
      {qz : ℝ → ℝ} (hk : op.kind = "residual") (hn : op.normalized = false)
      (hu : op.outputName ∉ ctx.assumptions.depthTied) (hf : ctx.factor = some k)
      (hd : op.depth = some d) (c : ℝ) (hc : 0 < c) (hid : ∀ N : ℝ, 1 ≤ N → c * qx N ≤ qz N) :
      LowHyp A r op p ctx (qx :: qy :: rest) qz
  | residualTied {op : OpInfo} {p : Option ParamScales} {ctx : Ctx} {k d : Exp} {qx qy : ℝ → ℝ} {rest : List (ℝ → ℝ)}
      {qz : ℝ → ℝ} {gs : List Exp} (hk : op.kind = "residual") (hn : op.normalized = false)
      (ht : op.outputName ∈ ctx.assumptions.depthTied) (hf : ctx.factor = some k) (hd : op.depth = some d)
      (hgs : sumGains d "aligned" one = pure gs) (c : ℝ) (hc : 0 < c)
      (hid : ∀ N : ℝ, 1 ≤ N → c * qx N ≤ qz N) : LowHyp A r op p ctx (qx :: qy :: rest) qz
  | gain {op : OpInfo} {σ : Exp} {μ g : Option Exp} {ctx : Ctx} {qx : ℝ → ℝ} {rest : List (ℝ → ℝ)}
      {qy qw : ℝ → ℝ} (hk : op.kind = "gain") (hw : Lower A r qw σ) (c : ℝ) (hc : 0 < c)
      (hid : ∀ N : ℝ, 1 ≤ N → c * (qw N * qx N) ≤ qy N) :
      LowHyp A r op (some ⟨some σ, μ, g⟩) ctx (qx :: rest) qy
  | add {op : OpInfo} {p : Option ParamScales} {ctx : Ctx} {qx qy : ℝ → ℝ} {rest : List (ℝ → ℝ)} {qz : ℝ → ℝ}
      (hk : op.kind = "add") (c : ℝ) (hc : 0 < c) (hid : ∀ N : ℝ, 1 ≤ N → c * qx N ≤ qz N) :
      LowHyp A r op p ctx (qx :: qy :: rest) qz

def biasOK : Option ParamScales → List Exp → Bool
  | some ⟨none, _, some gr⟩, x :: _ => gr.le x
  | _, _ => true

def lowerOKPrim (op : OpInfo) (p : Option ParamScales) (xs : List Exp) : Bool :=
  (if op.kind == "add" then addOK xs else true) && (if op.kind == "bias" then biasOK p xs else true)

/-- The checks the lower claims need: the dominance checks (`lowerOKPrim`) and no pretrained weight's grown part in the
    forward rule (`pretrainedShape p = false`): the grown part's terms can only raise the computed exponent, and no claim
    states that the grown part's action does not cancel the random part's, so the exponent is not claimed attained. -/
def lowerOK (op : OpInfo) (p : Option ParamScales) (xs : List Exp) : Bool :=
  (pretrainedShape p == false) && lowerOKPrim op p xs

end TensorEngine.Rules
