/- The part of `Proofs/RuleCheck/Bridge.lean` with the results about the rule model's records and helpers. -/
import Mathlib.Probability.Independence.Basic
import TensorEngine.Proofs.RuleCheck.ForwardBasic
import TensorEngine.Proofs.RuleCheck.GenRules

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 2000000

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

/-- What a forward op needs besides its inputs' scales, kind by kind, for the PRIMITIVE's forward rule (`forwardPrim`): the hypotheses of its per-op theorem (the
    op's claim `hid` on the real quantities, its parameters' scales, sizes as exact powers). -/
inductive FwdHypPrim (A : Finset String) (r : String → ℝ) : OpInfo → Option ParamScales → Ctx → List (ℝ → ℝ) →
    (ℝ → ℝ) → Prop
  | linearInit {op : OpInfo} {σ : Exp} {μ : Option Exp} {g : Option Exp} {ctx : Ctx} {k : Exp} {qx : ℝ → ℝ} {rest : List (ℝ → ℝ)} {qy : ℝ → ℝ} {s2 : ℝ → ℝ} {kk : ℝ → ℝ} {n : ℝ → ℝ} (hk : op.kind = "linear") (hf : ctx.factor = some k)
      (hcoh : initCoherent op ctx.assumptions = false) (hs2 : Upper A r s2 σ) (hkk : Upper A r kk k)
      (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r (fans op).1) (h0 : Nonneg s2 ∧ Nonneg qx ∧ Nonneg kk)
      (hid : ∀ N : ℝ, 1 ≤ N → qy N = kk N * s2 N * (n N * qx N)) :
      FwdHypPrim A r op (some ⟨some σ, μ, g⟩) ctx (qx :: rest) qy
  | linearCoherent {op : OpInfo} {σ : Exp} {μ : Option Exp} {g : Option Exp} {ctx : Ctx} {k : Exp} {qx : ℝ → ℝ} {rest : List (ℝ → ℝ)} {qy : ℝ → ℝ} {s2 : ℝ → ℝ} {kk : ℝ → ℝ} {n : ℝ → ℝ} (hk : op.kind = "linear") (hf : ctx.factor = some k)
      (hcoh : initCoherent op ctx.assumptions = true) (hs2 : Upper A r s2 σ) (hkk : Upper A r kk k)
      (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r (fans op).1) (h0 : Nonneg s2 ∧ Nonneg qx ∧ Nonneg kk) (K : ℝ)
      (hid : ∀ N : ℝ, 1 ≤ N → qy N ≤ K * (kk N * s2 N * (n N ^ 2 * qx N))) :
      FwdHypPrim A r op (some ⟨some σ, μ, g⟩) ctx (qx :: rest) qy
  | linearZeroAligned {op : OpInfo} {μ : Option Exp} {gr : Exp} {ctx : Ctx} {k : Exp} {rk : Option RankSetting} {qx : ℝ → ℝ} {rest : List (ℝ → ℝ)} {qy : ℝ → ℝ} {qG : ℝ → ℝ} {kk : ℝ → ℝ} {n : ℝ → ℝ} (hk : op.kind = "linear")
      (hst : structureOf op ctx.assumptions = pure "aligned") (hrank : rankOf op ctx.assumptions = pure rk)
      (hf : ctx.factor = some k) (hG : Upper A r qG gr) (hkk : Upper A r kk k)
      (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r (fans op).1) (h0 : Nonneg qG ∧ Nonneg qx ∧ Nonneg kk) (K : ℝ)
      (hid : ∀ N : ℝ, 1 ≤ N → qy N ≤ K * (kk N * qG N * n N ^ 2 * qx N)) :
      FwdHypPrim A r op (some ⟨none, μ, some gr⟩) ctx (qx :: rest) qy
  | bias {op : OpInfo} {σ : Exp} {μ : Option Exp} {g : Option Exp} {ctx : Ctx} {qx : ℝ → ℝ} {rest : List (ℝ → ℝ)} {qy : ℝ → ℝ} {qb : ℝ → ℝ} (hk : op.kind = "bias") (hb : Upper A r qb σ) (h0 : Nonneg qx ∧ Nonneg qb)
      (K : ℝ) (hid : ∀ N : ℝ, 1 ≤ N → qy N ≤ K * (qx N + qb N)) :
      FwdHypPrim A r op (some ⟨some σ, μ, g⟩) ctx (qx :: rest) qy
  | biasZero {op : OpInfo} {μ : Option Exp} {gr : Exp} {ctx : Ctx} {qx : ℝ → ℝ} {rest : List (ℝ → ℝ)} {qy : ℝ → ℝ} {qb : ℝ → ℝ} (hk : op.kind = "bias") (hb : Upper A r qb gr) (h0 : Nonneg qx ∧ Nonneg qb)
      (K : ℝ) (hid : ∀ N : ℝ, 1 ≤ N → qy N ≤ K * (qx N + qb N)) :
      FwdHypPrim A r op (some ⟨none, μ, some gr⟩) ctx (qx :: rest) qy
  | add {op : OpInfo} {p : Option ParamScales} {ctx : Ctx} {qx : ℝ → ℝ} {qy : ℝ → ℝ} {rest : List (ℝ → ℝ)} {qz : ℝ → ℝ} (hk : op.kind = "add") (h0 : Nonneg qx ∧ Nonneg qy) (K : ℝ)
      (hid : ∀ N : ℝ, 1 ≤ N → qz N ≤ K * (qx N + qy N)) : FwdHypPrim A r op p ctx (qx :: qy :: rest) qz
  | offset {op : OpInfo} {p : Option ParamScales} {ctx : Ctx} {qx : ℝ → ℝ} {rest : List (ℝ → ℝ)} {qy : ℝ → ℝ} {qc : ℝ → ℝ} (hk : op.kind = "offset") (hc : Upper A r qc Exp.one) (h0 : Nonneg qx ∧ Nonneg qc)
      (K : ℝ) (hid : ∀ N : ℝ, 1 ≤ N → qy N ≤ K * (qx N + qc N)) : FwdHypPrim A r op p ctx (qx :: rest) qy
  | gain {op : OpInfo} {σ : Exp} {μ : Option Exp} {g : Option Exp} {ctx : Ctx} {qx : ℝ → ℝ} {rest : List (ℝ → ℝ)} {qy : ℝ → ℝ} {qw : ℝ → ℝ} (hk : op.kind = "gain") (hw : Upper A r qw σ) (h0 : Nonneg qx ∧ Nonneg qw)
      (K : ℝ) (hid : ∀ N : ℝ, 1 ≤ N → qy N ≤ K * (qw N * qx N)) :
      FwdHypPrim A r op (some ⟨some σ, μ, g⟩) ctx (qx :: rest) qy
  | scale {op : OpInfo} {p : Option ParamScales} {ctx : Ctx} {k : Exp} {qx : ℝ → ℝ} {rest : List (ℝ → ℝ)} {qy : ℝ → ℝ} {kk : ℝ → ℝ} (hk : op.kind = "scale") (hf : ctx.factor = some k) (hkk : Upper A r kk k)
      (h0 : Nonneg qx ∧ Nonneg kk) (hid : ∀ N : ℝ, 1 ≤ N → qy N = kk N * qx N) : FwdHypPrim A r op p ctx (qx :: rest) qy
  | mul {op : OpInfo} {p : Option ParamScales} {ctx : Ctx} {qx : ℝ → ℝ} {qy : ℝ → ℝ} {rest : List (ℝ → ℝ)} {qz : ℝ → ℝ} (hk : op.kind = "mul") (h0 : Nonneg qx ∧ Nonneg qy)
      (hid : ∀ N : ℝ, 1 ≤ N → qz N = qx N * qy N) : FwdHypPrim A r op p ctx (qx :: qy :: rest) qz
  | actRelu {op : OpInfo} {p : Option ParamScales} {ctx : Ctx} {qx : ℝ → ℝ} {rest : List (ℝ → ℝ)} {qy : ℝ → ℝ} (hk : op.kind = "act") (hf : op.fn = "relu") (h0 : Nonneg qx) (K : ℝ)
      (hid : ∀ N : ℝ, 1 ≤ N → qy N ≤ K * qx N) : FwdHypPrim A r op p ctx (qx :: rest) qy
  | actBounded {op : OpInfo} {p : Option ParamScales} {ctx : Ctx} {qx : ℝ → ℝ} {rest : List (ℝ → ℝ)} {qy : ℝ → ℝ}
      (hk : op.kind = "act")
      (hf : op.fn = "tanh" ∨ op.fn = "silu" ∨ op.fn = "gelu" ∨ op.fn = "relu6" ∨ op.fn = "hardswish")
      (h0 : Nonneg qx) (K : ℝ) (hid : ∀ N : ℝ, 1 ≤ N → qy N ≤ K * qx N) : FwdHypPrim A r op p ctx (qx :: rest) qy
  | actConst {op : OpInfo} {p : Option ParamScales} {ctx : Ctx} {qx : ℝ → ℝ} {rest : List (ℝ → ℝ)} {qy : ℝ → ℝ}
      (hk : op.kind = "act") (hf : op.fn = "sigmoid" ∨ op.fn = "hardsigmoid" ∨ op.fn = "bounded_decay") (K : ℝ)
      (hid : ∀ N : ℝ, 1 ≤ N → qy N ≤ K) : FwdHypPrim A r op p ctx (qx :: rest) qy
  | actAffine {op : OpInfo} {p : Option ParamScales} {ctx : Ctx} {qx : ℝ → ℝ} {rest : List (ℝ → ℝ)} {qy : ℝ → ℝ}
      (hk : op.kind = "act") (hf : op.fn = "softplus" ∨ op.fn = "sqrt_softplus") (h0 : Nonneg qx) (K : ℝ)
      (hid : ∀ N : ℝ, 1 ≤ N → qy N ≤ K * (qx N + 1)) : FwdHypPrim A r op p ctx (qx :: rest) qy
  | actAbs {op : OpInfo} {p : Option ParamScales} {ctx : Ctx} {qx : ℝ → ℝ} {rest : List (ℝ → ℝ)} {qy : ℝ → ℝ}
      (hk : op.kind = "act") (hf : op.fn = "abs") (h0 : Nonneg qx) (K : ℝ)
      (hid : ∀ N : ℝ, 1 ≤ N → qy N ≤ K * qx N) : FwdHypPrim A r op p ctx (qx :: rest) qy
  | actRange {op : OpInfo} {p : Option ParamScales} {ctx : Ctx} {qx : ℝ → ℝ} {rest : List (ℝ → ℝ)} {qy : ℝ → ℝ}
      (hk : op.kind = "act") (hf : op.fn = "exp" ∨ op.fn = "sqrt") (h0 : Nonneg qx) (K : ℝ)
      (hid : ∀ N : ℝ, 1 ≤ N → qy N ≤ K * (qx N + 1)) : FwdHypPrim A r op p ctx (qx :: rest) qy
  | normRms {op : OpInfo} {σ : Exp} {μ : Option Exp} {g : Option Exp} {ctx : Ctx} {qx : ℝ → ℝ} {rest : List (ℝ → ℝ)} {qy : ℝ → ℝ} {qg : ℝ → ℝ} (hk : op.kind = "norm") (hl : op.normKind ≠ "l2") (hg : Upper A r qg σ)
      (h0 : Nonneg qg) (K : ℝ) (hid : ∀ N : ℝ, 1 ≤ N → qy N ≤ K * qg N) :
      FwdHypPrim A r op (some ⟨some σ, μ, g⟩) ctx (qx :: rest) qy
  | normRmsNoGain {op : OpInfo} {ctx : Ctx} {qx : ℝ → ℝ} {rest : List (ℝ → ℝ)} {qy : ℝ → ℝ} (hk : op.kind = "norm") (hl : op.normKind ≠ "l2") (K : ℝ)
      (hid : ∀ N : ℝ, 1 ≤ N → qy N ≤ K) : FwdHypPrim A r op none ctx (qx :: rest) qy
  | normL2 {op : OpInfo} {σ : Exp} {μ : Option Exp} {g : Option Exp} {ctx : Ctx} {o : Exp} {qx : ℝ → ℝ} {rest : List (ℝ → ℝ)} {qy : ℝ → ℝ} {qg : ℝ → ℝ} {n : ℝ → ℝ} (hk : op.kind = "norm") (hl : op.normKind = "l2")
      (ho : op.over = some o) (hg : Upper A r qg σ) (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r o) (h0 : Nonneg qg)
      (K : ℝ) (hid : ∀ N : ℝ, 1 ≤ N → qy N * n N ≤ K * qg N) :
      FwdHypPrim A r op (some ⟨some σ, μ, g⟩) ctx (qx :: rest) qy
  | reshape {op : OpInfo} {p : Option ParamScales} {ctx : Ctx} {qx : ℝ → ℝ} {rest : List (ℝ → ℝ)} {qy : ℝ → ℝ} (hk : op.kind = "reshape") (h0 : Nonneg qx) (K : ℝ)
      (hid : ∀ N : ℝ, 1 ≤ N → qy N ≤ K * qx N) : FwdHypPrim A r op p ctx (qx :: rest) qy
  | expand {op : OpInfo} {p : Option ParamScales} {ctx : Ctx} {qx : ℝ → ℝ} {rest : List (ℝ → ℝ)} {qy : ℝ → ℝ} (hk : op.kind = "expand") (h0 : Nonneg qx) (hid : ∀ N : ℝ, 1 ≤ N → qy N = qx N) :
      FwdHypPrim A r op p ctx (qx :: rest) qy
  | rope {op : OpInfo} {p : Option ParamScales} {ctx : Ctx} {qx : ℝ → ℝ} {rest : List (ℝ → ℝ)} {qy : ℝ → ℝ} (hk : op.kind = "rope") (h0 : Nonneg qx) (hid : ∀ N : ℝ, 1 ≤ N → qy N = qx N) :
      FwdHypPrim A r op p ctx (qx :: rest) qy
  | stream {op : OpInfo} {p : Option ParamScales} {ctx : Ctx} {qx : ℝ → ℝ} {rest : List (ℝ → ℝ)} {qy : ℝ → ℝ} (hk : op.kind = "stream") (hid : ∀ N : ℝ, 1 ≤ N → qy N = qx N) :
      FwdHypPrim A r op p ctx (qx :: rest) qy
  | residual {op : OpInfo} {p : Option ParamScales} {ctx : Ctx} {k : Exp} {d : Exp} {qx : ℝ → ℝ} {qy : ℝ → ℝ} {rest : List (ℝ → ℝ)} {qz : ℝ → ℝ} {kk : ℝ → ℝ} {L : ℝ → ℝ} (hk : op.kind = "residual") (hn : op.normalized = false)
      (hu : op.outputName ∉ ctx.assumptions.depthTied) (hf : ctx.factor = some k) (hd : op.depth = some d)
      (hkk : Upper A r kk k)
      (hL : ∀ N : ℝ, 1 ≤ N → L N = N ^ val A r d) (h0 : Nonneg qx ∧ Nonneg qy ∧ Nonneg kk)
      (hid : ∀ N : ℝ, 1 ≤ N → qz N = qx N + L N * kk N * qy N) : FwdHypPrim A r op p ctx (qx :: qy :: rest) qz
  | residualTied {op : OpInfo} {p : Option ParamScales} {ctx : Ctx} {k d : Exp} {qx : ℝ → ℝ} {qy : ℝ → ℝ} {rest : List (ℝ → ℝ)} {qz : ℝ → ℝ} {kk : ℝ → ℝ} {L : ℝ → ℝ} {gs : List Exp} (hk : op.kind = "residual") (hn : op.normalized = false)
      (ht : op.outputName ∈ ctx.assumptions.depthTied) (hf : ctx.factor = some k) (hd : op.depth = some d)
      (hgs : sumGains d "aligned" one = pure gs) (hkk : Upper A r kk k)
      (hL : ∀ N : ℝ, 1 ≤ N → L N = N ^ val A r d) (h0 : Nonneg qx ∧ Nonneg qy ∧ Nonneg kk) (K : ℝ)
      (hid : ∀ N : ℝ, 1 ≤ N → qz N ≤ K * (qx N + kk N * L N ^ 2 * qy N)) : FwdHypPrim A r op p ctx (qx :: qy :: rest) qz
  | residualNormalized {op : OpInfo} {p : Option ParamScales} {ctx : Ctx} {qx : ℝ → ℝ} {rest : List (ℝ → ℝ)} {qy : ℝ → ℝ} (hk : op.kind = "residual") (hn : op.normalized = true) (K : ℝ)
      (hid : ∀ N : ℝ, 1 ≤ N → qy N ≤ K) : FwdHypPrim A r op p ctx (qx :: rest) qy
  | contractInit {op : OpInfo} {p : Option ParamScales} {ctx : Ctx} {o : Exp} {k : Exp} {qx : ℝ → ℝ} {qy : ℝ → ℝ} {rest : List (ℝ → ℝ)} {qz : ℝ → ℝ} {kk : ℝ → ℝ} {n : ℝ → ℝ} (hk : op.kind = "contract") (hsame : op.sameInputs = false)
      (ho : op.over = some o) (hf : ctx.factor = some k) (hcoh : initCoherent op ctx.assumptions = false)
      (hkk : Upper A r kk k) (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r o) (h0 : Nonneg qx ∧ Nonneg qy ∧ Nonneg kk)
      (hid : ∀ N : ℝ, 1 ≤ N → qz N = kk N * n N * qx N * qy N) : FwdHypPrim A r op p ctx (qx :: qy :: rest) qz
  | contractSelf {op : OpInfo} {p : Option ParamScales} {ctx : Ctx} {o : Exp} {k : Exp} {qx : ℝ → ℝ} {qy : ℝ → ℝ} {rest : List (ℝ → ℝ)} {qz : ℝ → ℝ} {kk : ℝ → ℝ} {n : ℝ → ℝ} (hk : op.kind = "contract") (hsame : op.sameInputs = true)
      (ho : op.over = some o) (hf : ctx.factor = some k) (hkk : Upper A r kk k)
      (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r o) (h0 : Nonneg qx ∧ Nonneg qy ∧ Nonneg kk) (K : ℝ)
      (hid : ∀ N : ℝ, 1 ≤ N → qz N ≤ K * (kk N * n N ^ 2 * qx N * qy N)) : FwdHypPrim A r op p ctx (qx :: qy :: rest) qz
  | contractCoherent {op : OpInfo} {p : Option ParamScales} {ctx : Ctx} {o : Exp} {k : Exp} {qx : ℝ → ℝ} {qy : ℝ → ℝ} {rest : List (ℝ → ℝ)} {qz : ℝ → ℝ} {kk : ℝ → ℝ} {n : ℝ → ℝ} (hk : op.kind = "contract")
      (hcoh : initCoherent op ctx.assumptions = true) (ho : op.over = some o) (hf : ctx.factor = some k)
      (hkk : Upper A r kk k) (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r o) (h0 : Nonneg qx ∧ Nonneg qy ∧ Nonneg kk)
      (K : ℝ) (hid : ∀ N : ℝ, 1 ≤ N → qz N ≤ K * (kk N * n N ^ 2 * qx N * qy N)) :
      FwdHypPrim A r op p ctx (qx :: qy :: rest) qz
  | softmax {op : OpInfo} {p : Option ParamScales} {ctx : Ctx} {kx : Exp} {qx : ℝ → ℝ} {rest : List (ℝ → ℝ)} {qz : ℝ → ℝ} {n : ℝ → ℝ} (hk : op.kind = "softmax") (hkeys : op.keys = some kx)
      (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r kx) (K : ℝ) (hid : ∀ N : ℝ, 1 ≤ N → qz N * n N ^ 2 ≤ K) :
      FwdHypPrim A r op p ctx (qx :: rest) qz
  | attend {op : OpInfo} {p : Option ParamScales} {ctx : Ctx} {kx : Exp} {eff : Exp} {qw : ℝ → ℝ} {qs : ℝ → ℝ} {rest : List (ℝ → ℝ)} {qz : ℝ → ℝ} {qm : ℝ → ℝ} {n : ℝ → ℝ} (hk : op.kind = "attend") (hkeys : op.keys = some kx)
      (heff : effectiveCount kx (averageCoherence op ctx.assumptions ctx.assumptions.valueIndependence) = pure eff)
      (hao : acrossOverlapOf op ctx.assumptions = none)
      (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r kx) (h0 : Nonneg qw ∧ Nonneg qm ∧ Nonneg qs) (Km : ℝ)
      (hcommon : ∀ N : ℝ, 1 ≤ N → qm N * N ^ val A r eff ≤ Km * qs N) (K : ℝ)
      (hid : ∀ N : ℝ, 1 ≤ N → qz N ≤ K * (n N ^ 2 * qw N * qm N + n N * qw N * qs N)) :
      FwdHypPrim A r op p ctx (qw :: qs :: rest) qz
  | attendOverlap {op : OpInfo} {p : Option ParamScales} {ctx : Ctx} {kx eff e : Exp} {qw qs ql : ℝ → ℝ}
      {rest : List (ℝ → ℝ)} {qz qm n : ℝ → ℝ} (hk : op.kind = "attend") (hkeys : op.keys = some kx)
      (hcoh : op.outputName ∈ ctx.assumptions.coherentAverages)
      (heff : effectiveCount kx ctx.assumptions.valueIndependence = pure eff)
      (hao : acrossOverlapOf op ctx.assumptions = some e)
      (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r kx) (h0 : Nonneg qw ∧ Nonneg qm ∧ Nonneg qs ∧ Nonneg ql) (Km : ℝ)
      (hcommon : ∀ N : ℝ, 1 ≤ N → qm N * N ^ val A r eff ≤ Km * qs N) (K : ℝ)
      (hid : ∀ N : ℝ, 1 ≤ N → qz N ≤ K * (n N ^ 2 * qw N * qm N
        + n N ^ 2 * qw N * (qs N * ql N * N ^ (2 * val A r e)) + n N * qw N * qs N)) :
      FwdHypPrim A r op p ctx (qw :: qs :: ql :: rest) qz
  | lerp {op : OpInfo} {σ : Exp} {μ : Option Exp} {g : Option Exp} {ctx : Ctx} {qa : ℝ → ℝ} {qb : ℝ → ℝ} {rest : List (ℝ → ℝ)} {qz : ℝ → ℝ} {qw : ℝ → ℝ} (hk : op.kind = "lerp") (hw : Upper A r qw σ)
      (h0 : Nonneg qa ∧ Nonneg qb ∧ Nonneg qw) (K : ℝ)
      (hid : ∀ N : ℝ, 1 ≤ N → qz N ≤ K * (qa N + qw N * qb N + qw N * qa N)) :
      FwdHypPrim A r op (some ⟨some σ, μ, g⟩) ctx (qa :: qb :: rest) qz
  | actPass {op : OpInfo} {p : Option ParamScales} {ctx : Ctx} {qx : ℝ → ℝ} {rest : List (ℝ → ℝ)} {qy : ℝ → ℝ}
      (hk : op.kind = "act") (hf : op.fn = "identity" ∨ op.fn = "gelu_tanh" ∨ op.fn = "sin") (h0 : Nonneg qx) (K : ℝ)
      (hid : ∀ N : ℝ, 1 ≤ N → qy N ≤ K * qx N) : FwdHypPrim A r op p ctx (qx :: rest) qy
  | normL2NoGain {op : OpInfo} {ctx : Ctx} {o : Exp} {qx : ℝ → ℝ} {rest : List (ℝ → ℝ)} {qy n : ℝ → ℝ}
      (hk : op.kind = "norm") (hl : op.normKind = "l2") (ho : op.over = some o)
      (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r o) (K : ℝ) (hid : ∀ N : ℝ, 1 ≤ N → qy N * n N ≤ K) :
      FwdHypPrim A r op none ctx (qx :: rest) qy
  | linearZero {op : OpInfo} {μ : Option Exp} {gr : Exp} {ctx : Ctx} {k : Exp} {st : String} {rk : Option RankSetting}
      {gs : List Exp} {qx : ℝ → ℝ} {rest : List (ℝ → ℝ)} {qy qG kk Gq : ℝ → ℝ} (hk : op.kind = "linear")
      (hst : structureOf op ctx.assumptions = pure st) (hrank : rankOf op ctx.assumptions = pure rk) (hgs : gs ≠ [])
      (hug : updateGains (fans op).1 (fans op).2 st (positionsOf op) rk = pure gs) (hf : ctx.factor = some k)
      (hG : Upper A r qG gr) (hkk : Upper A r kk k) (hGq : UpperSum A r Gq gs)
      (h0 : Nonneg qG ∧ Nonneg qx ∧ Nonneg kk ∧ Nonneg Gq) (K : ℝ)
      (hid : ∀ N : ℝ, 1 ≤ N → qy N ≤ K * (Gq N * (kk N * qG N * qx N))) :
      FwdHypPrim A r op (some ⟨none, μ, some gr⟩) ctx (qx :: rest) qy
  | concat {op : OpInfo} {p : Option ParamScales} {ctx : Ctx} {qIn : List (ℝ → ℝ)} {qy : ℝ → ℝ} {tot : Exp} (hk : op.kind = "concat") (htot : dominantInputSize op = pure tot) (ns : List (ℝ → ℝ))
      (hns : List.Forall₂ (fun n sz => ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r sz) ns op.inputSizes)
      (h0 : ∀ q ∈ qIn, Nonneg q) (K : ℝ)
      (hid : ∀ N : ℝ, 1 ≤ N → qy N * N ^ val A r tot ≤ K * ((qIn.zip ns).map fun qn => qn.2 N * qn.1 N).sum) :
      FwdHypPrim A r op p ctx qIn qy

/-- One forward op of a graph, with its parameters and context. -/
structure FOp where
  op : OpInfo
  inputs : List Nat
  p : Option ParamScales
  ctx : Ctx

end TensorEngine.Rules
