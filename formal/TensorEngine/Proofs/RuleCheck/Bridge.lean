/- Bridges from the per-op forward theorems to the graph theorem: `FwdHyp` packages, op kind by op kind, exactly
   the hypotheses a per-op theorem needs besides its inputs' scales (the op's claim `hid` on the real quantities,
   its parameters' and multiplier's scales, its sizes); `forwardNode_localSound` derives the node's local soundness
   from it; `forward_graph_sound_of_claims` instantiates the graph theorem: in a graph where every op's claim
   holds for the actual quantities, every tensor's second moment has the scale the forward pass propagates.
   A case without a per-op theorem has no constructor, so such a graph cannot be given an `FwdHyp` (honest). -/
import Mathlib.Probability.Independence.Basic
import TensorEngine.Proofs.RuleCheck.Graph
import TensorEngine.Proofs.RuleCheck.PerOp7
import TensorEngine.Proofs.RuleCheck.ForwardTied
import TensorEngine.Proofs.RuleCheck.RequiresMono

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 2000000

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

/-- A self- or init-coherent contraction (claims.CONTRACT_SELF_DIAGONAL) when the operands are coherent by weight
    reuse rather than being one tensor. -/
theorem forward_contract_coherent_sound (hr : ∀ a, 0 ≤ r a) (op : OpInfo) (hk : op.kind = "contract")
    (o : Exp) (ho : op.over = some o) (x y k : Exp) (rest : List Exp) (p : Option ParamScales) (ctx : Ctx)
    (hcoh : initCoherent op ctx.assumptions = true) (hf : ctx.factor = some k) (s : Effects) (ts : List Exp)
    (s' : Effects) (h : (forwardPrim op (x :: y :: rest) p ctx).run s = .ok (ts, s'))
    (qz qx qy kk n : ℝ → ℝ) (hx : Upper A r qx x) (hy : Upper A r qy y) (hkk : Upper A r kk k)
    (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r o) (h0 : Nonneg qx ∧ Nonneg qy ∧ Nonneg kk) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → qz N ≤ K * (kk N * n N ^ 2 * qx N * qy N)) :
    ∃ m, maxList ts = some m ∧ Upper A r qz m := by
  have heq : (forwardPrim op (x :: y :: rest) p ctx).run s
      = (CONTRACT_SELF_DIAGONAL.exponent [("a", x), ("b", y), ("size", o), ("factor", k)]).run s := by
    simp [forwardPrim, hk, hcoh, ho, hf, nth, need, ctxFactor]
  rw [heq] at h
  let Q : String → ℝ → ℝ := fun nm => if nm = "a" then qx else if nm = "b" then qy
    else if nm = "size" then (fun N => n N ^ 2) else kk
  refine exponent_sound_max hr _ (by simp [CONTRACT_SELF_DIAGONAL]) _ ts s s' h Q ?_ ?_ qz ?_
  · simp only [CONTRACT_SELF_DIAGONAL, List.mem_singleton, forall_eq, List.forall_mem_cons, Q]
    simp
    exact ⟨h0.1, h0.2.1, fun N _ => sq_nonneg _, h0.2.2⟩
  · simp only [CONTRACT_SELF_DIAGONAL, List.mem_singleton, forall_eq, Scaled, List.forall_mem_cons, lookupE, Q]
    simp
    exact ⟨hx, hy, upper_count hn, hkk⟩
  · refine ⟨K, fun N hN => (hid N hN).trans_eq ?_⟩
    congr 1
    simp [claimSum, termProd, CONTRACT_SELF_DIAGONAL, Q]
    ring

/-- The values' common part, read through a quantity relation: qm · N^eff ≤ K qv gives the scale v - eff/2. -/
theorem upper_common {qm qv : ℝ → ℝ} {v eff : Exp} (hv : Upper A r qv v) (K : ℝ)
    (h : ∀ N : ℝ, 1 ≤ N → qm N * N ^ val A r eff ≤ K * qv N) (n0 : Nonneg qv) :
    Upper A r qm (v.add ((eff.neg).smul (1 / 2))) := by
  obtain ⟨C, hC0, hC⟩ := upper_nonneg_const hv
  refine ⟨max K 0 * C, fun N hN => ?_⟩
  have hN0 : 0 < N := by linarith
  have hp : 0 < N ^ val A r eff := Real.rpow_pos_of_pos hN0 _
  have hv' : 2 * val A r (v.add ((eff.neg).smul (1 / 2))) = 2 * val A r v - val A r eff := by simp; push_cast; ring
  rw [hv', Real.rpow_sub hN0, mul_div_assoc', le_div_iff₀ hp]
  calc qm N * N ^ val A r eff ≤ K * qv N := h N hN
    _ ≤ max K 0 * qv N := mul_le_mul_of_nonneg_right (le_max_left _ _) (n0 N hN)
    _ ≤ max K 0 * (C * N ^ (2 * val A r v)) := mul_le_mul_of_nonneg_left (hC N hN) (le_max_right _ _)
    _ = _ := by ring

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
  | linearZeroAligned {op : OpInfo} {μ : Option Exp} {gr : Exp} {ctx : Ctx} {k : Exp} {rk : Option Exp} {qx : ℝ → ℝ} {rest : List (ℝ → ℝ)} {qy : ℝ → ℝ} {qG : ℝ → ℝ} {kk : ℝ → ℝ} {n : ℝ → ℝ} (hk : op.kind = "linear")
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
  | actBounded {op : OpInfo} {p : Option ParamScales} {ctx : Ctx} {qx : ℝ → ℝ} {rest : List (ℝ → ℝ)} {qy : ℝ → ℝ} (hk : op.kind = "act") (hf : op.fn = "tanh" ∨ op.fn = "silu" ∨ op.fn = "gelu")
      (h0 : Nonneg qx) (K : ℝ) (hid : ∀ N : ℝ, 1 ≤ N → qy N ≤ K * qx N) : FwdHypPrim A r op p ctx (qx :: rest) qy
  | actSigmoid {op : OpInfo} {p : Option ParamScales} {ctx : Ctx} {qx : ℝ → ℝ} {rest : List (ℝ → ℝ)} {qy : ℝ → ℝ} (hk : op.kind = "act") (hf : op.fn = "sigmoid") (K : ℝ)
      (hid : ∀ N : ℝ, 1 ≤ N → qy N ≤ K) : FwdHypPrim A r op p ctx (qx :: rest) qy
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
      (hgs : sumGains d "aligned" (op.dilution.getD one) = pure gs) (hkk : Upper A r kk k)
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
      (heff : effectiveCount kx ctx.assumptions.valueIndependence = pure eff)
      (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r kx) (h0 : Nonneg qw ∧ Nonneg qm ∧ Nonneg qs) (Km : ℝ)
      (hcommon : ∀ N : ℝ, 1 ≤ N → qm N * N ^ val A r eff ≤ Km * qs N) (K : ℝ)
      (hid : ∀ N : ℝ, 1 ≤ N → qz N ≤ K * (n N ^ 2 * qw N * qm N + n N * qw N * qs N)) :
      FwdHypPrim A r op p ctx (qw :: qs :: rest) qz
  | lerp {op : OpInfo} {σ : Exp} {μ : Option Exp} {g : Option Exp} {ctx : Ctx} {qa : ℝ → ℝ} {qb : ℝ → ℝ} {rest : List (ℝ → ℝ)} {qz : ℝ → ℝ} {qw : ℝ → ℝ} (hk : op.kind = "lerp") (hw : Upper A r qw σ)
      (h0 : Nonneg qa ∧ Nonneg qb ∧ Nonneg qw) (K : ℝ)
      (hid : ∀ N : ℝ, 1 ≤ N → qz N ≤ K * (qa N + qw N * qb N + qw N * qa N)) :
      FwdHypPrim A r op (some ⟨some σ, μ, g⟩) ctx (qa :: qb :: rest) qz
  | actIdentity {op : OpInfo} {p : Option ParamScales} {ctx : Ctx} {qx : ℝ → ℝ} {rest : List (ℝ → ℝ)} {qy : ℝ → ℝ}
      (hk : op.kind = "act") (hf : op.fn = "identity") (h0 : Nonneg qx) (K : ℝ)
      (hid : ∀ N : ℝ, 1 ≤ N → qy N ≤ K * qx N) : FwdHypPrim A r op p ctx (qx :: rest) qy
  | normL2NoGain {op : OpInfo} {ctx : Ctx} {o : Exp} {qx : ℝ → ℝ} {rest : List (ℝ → ℝ)} {qy n : ℝ → ℝ}
      (hk : op.kind = "norm") (hl : op.normKind = "l2") (ho : op.over = some o)
      (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r o) (K : ℝ) (hid : ∀ N : ℝ, 1 ≤ N → qy N * n N ≤ K) :
      FwdHypPrim A r op none ctx (qx :: rest) qy
  | linearZero {op : OpInfo} {μ : Option Exp} {gr : Exp} {ctx : Ctx} {k : Exp} {st : String} {rk : Option Exp}
      {gs : List Exp} {qx : ℝ → ℝ} {rest : List (ℝ → ℝ)} {qy qG kk Gq : ℝ → ℝ} (hk : op.kind = "linear")
      (hst : structureOf op ctx.assumptions = pure st) (hrank : rankOf op ctx.assumptions = pure rk) (hgs : gs ≠ [])
      (hug : updateGains (fans op).1 (fans op).2 st (positionsOf op) rk = pure gs) (hf : ctx.factor = some k)
      (hG : Upper A r qG gr) (hkk : Upper A r kk k) (hGq : UpperSum A r Gq gs)
      (h0 : Nonneg qG ∧ Nonneg qx ∧ Nonneg kk ∧ Nonneg Gq) (K : ℝ)
      (hid : ∀ N : ℝ, 1 ≤ N → qy N ≤ K * (Gq N * (kk N * qG N * qx N))) :
      FwdHypPrim A r op (some ⟨none, μ, some gr⟩) ctx (qx :: rest) qy
  | concat {op : OpInfo} {p : Option ParamScales} {ctx : Ctx} {qIn : List (ℝ → ℝ)} {qy : ℝ → ℝ} {tot : Exp} (hk : op.kind = "concat") (htot : concatTotal op = pure tot) (ns : List (ℝ → ℝ))
      (hns : List.Forall₂ (fun n sz => ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r sz) ns op.inputSizes)
      (h0 : ∀ q ∈ qIn, Nonneg q) (K : ℝ)
      (hid : ∀ N : ℝ, 1 ≤ N → qy N * N ^ val A r tot ≤ K * ((qIn.zip ns).map fun qn => qn.2 N * qn.1 N).sum) :
      FwdHypPrim A r op p ctx qIn qy

theorem forall₂_zip_concat {es : List Exp} {qIn : List (ℝ → ℝ)} {sizes : List Exp} {ns : List (ℝ → ℝ)}
    (hes : List.Forall₂ (fun q e => Upper A r q e) qIn es)
    (hns : List.Forall₂ (fun n sz => ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r sz) ns sizes) (h0 : ∀ q ∈ qIn, Nonneg q) :
    List.Forall₂ (ConcatPart A r) ((es.map some).zip sizes) (qIn.zip ns) := by
  induction hes generalizing sizes ns with
  | nil => simp
  | @cons q e qs es' hqe _ ih =>
    cases hns with
    | nil => simp
    | @cons n sz ns' sizes' hn hrest =>
      simp only [List.map_cons, List.zip_cons_cons]
      exact List.Forall₂.cons ⟨hqe, h0 q List.mem_cons_self, hn⟩
        (ih hrest (fun q' hq' => h0 q' (List.mem_cons_of_mem _ hq')))

/-- **Soundness of the primitive's forward rule from the per-op theorems**: every forward op whose hypotheses are
    supplied bounds its output by the max of `forwardPrim`'s terms (and, but for a concatenation, which may have no
    term, there is one). -/
theorem fwdHypPrim_sound (hr : ∀ a, 0 ≤ r a) {op : OpInfo} {p : Option ParamScales} {ctx : Ctx}
    {qIn : List (ℝ → ℝ)} {qOut : ℝ → ℝ} (hyp : FwdHypPrim A r op p ctx qIn qOut) {es : List Exp}
    (hes : List.Forall₂ (fun q e => Upper A r q e) qIn es) {ts : List Exp} {eff : Effects}
    (hrun : (forwardPrim op es p ctx).run {} = .ok (ts, eff)) (hreq : ∀ b ∈ eff.requires, b.1.le b.2 = true) :
    (∀ m, maxList ts = some m → Upper A r qOut m) ∧ (op.kind ≠ "concat" → ∃ m, maxList ts = some m) := by
  have fin : ∀ m, maxList ts = some m → Upper A r qOut m →
      (∀ m', maxList ts = some m' → Upper A r qOut m') ∧ (op.kind ≠ "concat" → ∃ m, maxList ts = some m) :=
    fun m hm hU => ⟨fun m' hm' => by rw [hm] at hm'; cases hm'; exact hU, fun _ => ⟨m, hm⟩⟩
  cases hyp with
  | linearInit hk hf hcoh hs2 hkk hn h0 hid =>
    cases hes with | cons hx _ =>
    obtain ⟨m, hm, hU⟩ := forward_linear_init_sound hr op hk _ _ _ _ _ _ ctx hf hcoh {} ts eff hrun _ _ _ _ _ hs2 hx
      hkk hn h0 hid
    exact fin m hm hU
  | linearCoherent hk hf hcoh hs2 hkk hn h0 K hid =>
    cases hes with | cons hx _ =>
    obtain ⟨m, hm, hU⟩ := forward_linear_coherent_sound hr op hk _ _ _ _ _ _ ctx hf hcoh {} ts eff hrun _ _ _ _ _ hs2 hx
      hkk hn h0 K hid
    exact fin m hm hU
  | linearZeroAligned hk hst hrank hf hG hkk hn h0 K hid =>
    cases hes with | cons hx _ =>
    obtain ⟨m, hm, hU⟩ := forward_linear_zero_init_aligned_sound hr op hk ctx hst _ hrank _ _ _ _ _ hf {} ts eff hrun
      _ _ _ _ _ hG hx hkk hn h0 K hid
    exact fin m hm hU
  | bias hk hb h0 K hid =>
    cases hes with | cons hx _ =>
    obtain ⟨m, hm, hU⟩ := forward_bias_sound hr op hk _ _ _ _ _ ctx {} ts eff hrun _ _ _ hx hb h0 K hid
    exact fin m hm hU
  | biasZero hk hb h0 K hid =>
    cases hes with | cons hx _ =>
    obtain ⟨m, hm, hU⟩ := forward_bias_zero_sound hr op hk _ _ _ _ ctx {} ts eff hrun _ _ _ hx hb h0 K hid
    exact fin m hm hU
  | add hk h0 K hid =>
    cases hes with | cons hx hes => cases hes with | cons hy _ =>
    obtain ⟨m, hm, hU⟩ := forward_add_sound hr op hk _ _ _ _ ctx {} ts eff hrun _ _ _ hx hy h0 K hid
    exact fin m hm hU
  | offset hk hc h0 K hid =>
    cases hes with | cons hx _ =>
    obtain ⟨m, hm, hU⟩ := forward_offset_sound hr op hk _ _ _ ctx {} ts eff hrun _ _ _ hx hc h0 K hid
    exact fin m hm hU
  | gain hk hw h0 K hid =>
    cases hes with | cons hx _ =>
    obtain ⟨m, hm, hU⟩ := forward_gain_sound hr op hk _ _ _ _ _ ctx {} ts eff hrun _ _ _ hx hw h0 K hid
    exact fin m hm hU
  | scale hk hf hkk h0 hid =>
    cases hes with | cons hx _ =>
    obtain ⟨m, hm, hU⟩ := forward_scale_sound hr op hk _ _ _ _ ctx hf {} ts eff hrun _ _ _ hx hkk h0 hid
    exact fin m hm hU
  | mul hk h0 hid =>
    cases hes with | cons hx hes => cases hes with | cons hy _ =>
    obtain ⟨m, hm, hU⟩ := forward_mul_sound hr op hk _ _ _ _ ctx {} ts eff hrun _ _ _ hx hy h0 hid
    exact fin m hm hU
  | actRelu hk hf h0 K hid =>
    cases hes with | cons hx _ =>
    obtain ⟨m, hm, hU⟩ := forward_act_relu_sound op hk hf _ _ _ ctx {} ts eff hrun _ _ hx h0 K hid
    exact fin m hm hU
  | actBounded hk hf h0 K hid =>
    cases hes with | cons hx _ =>
    obtain ⟨m, hm, hU⟩ := forward_act_bounded_sound op hk hf _ _ _ ctx {} ts eff hrun _ _ hx h0 K hid
    exact fin m hm hU
  | actSigmoid hk hf K hid =>
    cases hes with | cons hx _ =>
    obtain ⟨m, hm, hU⟩ := forward_act_sigmoid_sound op hk hf _ _ _ ctx {} ts eff hrun _ K hid
    exact fin m hm hU
  | normRms hk hl hg h0 K hid =>
    cases hes with | cons hx _ =>
    obtain ⟨m, hm, hU⟩ := forward_norm_rms_sound op hk hl _ _ _ _ _ ctx {} ts eff hrun _ _ hg h0 K hid
    exact fin m hm hU
  | normRmsNoGain hk hl K hid =>
    cases hes with | cons hx _ =>
    obtain ⟨m, hm, hU⟩ := forward_norm_rms_nogain_sound op hk hl _ _ ctx {} ts eff hrun _ K hid
    exact fin m hm hU
  | normL2 hk hl ho hg hn h0 K hid =>
    cases hes with | cons hx _ =>
    obtain ⟨m, hm, hU⟩ := forward_norm_l2_sound op hk hl _ ho _ _ _ _ _ ctx {} ts eff hrun _ _ _ hg hn h0 K hid
    exact fin m hm hU
  | reshape hk h0 K hid =>
    cases hes with | cons hx _ =>
    obtain ⟨m, hm, hU⟩ := forward_reshape_sound op hk _ _ _ ctx {} ts eff hrun _ _ hx h0 K hid
    exact fin m hm hU
  | expand hk h0 hid =>
    cases hes with | cons hx _ =>
    obtain ⟨m, hm, hU⟩ := forward_expand_sound op hk _ _ _ ctx {} ts eff hrun _ _ hx h0 hid
    exact fin m hm hU
  | rope hk h0 hid =>
    cases hes with | cons hx _ =>
    obtain ⟨m, hm, hU⟩ := forward_rope_sound op hk _ _ _ ctx {} ts eff hrun _ _ hx h0 hid
    exact fin m hm hU
  | stream hk hid =>
    cases hes with | cons hx _ =>
    obtain ⟨m, hm, hU⟩ := forward_stream_sound op hk _ _ _ ctx {} ts eff hrun _ _ hx hid
    exact fin m hm hU
  | residual hk hn hu hf hd hkk hL h0 hid =>
    cases hes with | cons hx hes => cases hes with | cons hy _ =>
    obtain ⟨m, hm, hU⟩ := forward_residual_sound hr op hk hn _ _ _ _ _ _ ctx hu hf hd ts eff hrun hreq _ _ _ _ _ hx hy hkk
      hL h0 hid
    exact fin m hm hU
  | residualTied hk hn ht hf hd hgs hkk hL h0 K hid =>
    cases hes with | cons hx hes => cases hes with | cons hy _ =>
    obtain ⟨m, hm, hU⟩ := forward_residual_tied_sound hr op hk hn _ _ _ _ _ _ ctx ht hf hd _ hgs ts eff hrun hreq _ _ _ _ _
      hx hy hkk hL h0 K hid
    exact fin m hm hU
  | residualNormalized hk hn K hid =>
    cases hes with | cons hx _ =>
    obtain ⟨m, hm, hU⟩ := forward_residual_normalized_sound op hk hn _ (by simp) _ ctx {} ts eff hrun _ K hid
    exact fin m hm hU
  | contractInit hk hsame ho hf hcoh hkk hn h0 hid =>
    cases hes with | cons hx hes => cases hes with | cons hy _ =>
    obtain ⟨m, hm, hU⟩ := forward_contract_init_sound hr op hk hsame _ ho _ _ _ _ _ ctx hf hcoh {} ts eff hrun _ _ _ _ _
      hx hy hkk hn h0 hid
    exact fin m hm hU
  | contractSelf hk hsame ho hf hkk hn h0 K hid =>
    cases hes with | cons hx hes => cases hes with | cons hy _ =>
    obtain ⟨m, hm, hU⟩ := forward_contract_self_sound hr op hk hsame _ ho _ _ _ _ _ ctx hf {} ts eff hrun _ _ _ _ _
      hx hy hkk hn h0 K hid
    exact fin m hm hU
  | contractCoherent hk hcoh ho hf hkk hn h0 K hid =>
    cases hes with | cons hx hes => cases hes with | cons hy _ =>
    obtain ⟨m, hm, hU⟩ := forward_contract_coherent_sound hr op hk _ ho _ _ _ _ _ ctx hcoh hf {} ts eff hrun _ _ _ _ _
      hx hy hkk hn h0 K hid
    exact fin m hm hU
  | softmax hk hkeys hn K hid =>
    cases hes with | cons hx _ =>
    obtain ⟨m, hm, hU⟩ := forward_softmax_sound hr op hk _ hkeys _ _ _ ctx {} ts eff hrun _ _ hn K hid
    exact fin m hm hU
  | attend hk hkeys heff hn h0 Km hcommon K hid =>
    cases hes with | cons hw hes => cases hes with | cons hs _ =>
    obtain ⟨m, hm, hU⟩ := forward_attend_sound hr op hk _ _ hkeys ctx heff _ _ _ _ {} ts eff hrun _ _ _ _ _ hw
      (upper_common hs Km hcommon h0.2.2) hs hn h0 K hid
    exact fin m hm hU
  | lerp hk hw h0 K hid =>
    cases hes with | cons ha hes => cases hes with | cons hb _ =>
    obtain ⟨m, hm, hU⟩ := forward_lerp_sound hr op hk _ _ _ _ _ _ ctx {} ts eff hrun _ _ _ _ ha hb hw h0 K hid
    exact fin m hm hU
  | actIdentity hk hf h0 K hid =>
    cases hes with | cons hx _ =>
    obtain ⟨m, hm, hU⟩ := forward_act_identity_sound op hk hf _ _ _ ctx {} ts eff hrun _ _ hx h0 K hid
    exact fin m hm hU
  | normL2NoGain hk hl ho hn K hid =>
    cases hes with | cons hx _ =>
    obtain ⟨m, hm, hU⟩ := forward_norm_l2_nogain_sound op hk hl _ ho _ _ ctx {} ts eff hrun _ _ hn K hid
    exact fin m hm hU
  | linearZero hk hst hrank hgs hug hf hG hkk hGq h0 K hid =>
    cases hes with | cons hx _ =>
    obtain ⟨m, hm, hU⟩ := forward_linear_zero_init_sound hr op hk ctx _ hst _ hrank _ hgs hug _ _ _ _ _ hf {} ts eff
      hrun _ _ _ _ _ hG hx hkk hGq ⟨h0.1, h0.2.1, h0.2.2.1, h0.2.2.2⟩ K hid
    exact fin m hm hU
  | concat hk htot ns hns h0 K hid =>
    have hrun' : (concat op (es.map some)).run {} = .ok (ts, eff) := by
      have : (forwardPrim op es p ctx).run {} = (concat op (es.map some)).run {} := by
        cases es with
        | nil => cases hes; simp [forwardPrim, nth, need] at hrun; cases hrun
        | cons x es => simp [forwardPrim, hk, nth, need]
      rw [← this]; exact hrun
    have hsum := concat_sound hr op (es.map some) _ htot {} ts eff hrun' qOut (qIn.zip ns)
      (forall₂_zip_concat hes hns h0) K hid
    exact ⟨fun m hm' => upper_of_upperSum hr hsum hm', fun h => absurd hk h⟩

/-- The delta rule's soundness for a pretrained weight's grown part: the primitive's change rule for a live update of
    the grown part's size `g` (the random part's `σ` kept) with no input changing (the call `forward` makes, in the shared
    channel) bounds the
    quantity `qg` of the grown part's action on the input (E ms(G x) for a linear op). It is the delta per-op theorems'
    claim (`DeltaHyp`) for the shared channel at zero input change, stated for the single call; `GrownBridge.lean`
    derives it from `DeltaHyp`. -/
def GrownDelta (A : Finset String) (r : String → ℝ) (op : OpInfo) (σ g : Exp) (ctx : Ctx) (qIn : List (ℝ → ℝ))
    (qg : ℝ → ℝ) : Prop :=
  ∀ es : List Exp, List.Forall₂ (fun q e => Upper A r q e) qIn es → ∀ (s : Effects) (ts : List Exp) (s' : Effects),
    (delta op es (es.map fun _ => none) (some ⟨some σ, some g, none⟩) { ctx with channel := "shared" }).run s = .ok (ts, s') →
    UpperSum A r qg ts

/-- What a forward op needs for the model's `forward`: the primitive's per-op hypotheses, for a weight without a grown
    part acting at init (`pretrainedShape p = false`), or, for a pretrained weight with a random part (a random part,
    a grown part, no update: `rules.forward` adds the grown part's change terms), the primitive's hypotheses at that
    parameter (the random part's action, quantity `qb`), the delta rule's soundness for the grown part's action
    (`qg`), and the output's second moment bounded by a constant times their sum (the real weight is the random part
    plus the grown part: E ms((W0 + G) x) ≤ 2 (E ms(W0 x) + E ms(G x))). -/
inductive FwdHyp (A : Finset String) (r : String → ℝ) : OpInfo → Option ParamScales → Ctx → List (ℝ → ℝ) →
    (ℝ → ℝ) → Prop
  | prim {op : OpInfo} {p : Option ParamScales} {ctx : Ctx} {qIn : List (ℝ → ℝ)} {qy : ℝ → ℝ}
      (h : FwdHypPrim A r op p ctx qIn qy) (hng : pretrainedShape p = false) : FwdHyp A r op p ctx qIn qy
  | grown {op : OpInfo} {σ g : Exp} {ctx : Ctx} {qIn : List (ℝ → ℝ)} {qy qb qg : ℝ → ℝ} (hnc : op.kind ≠ "concat")
      (hb : FwdHypPrim A r op (some ⟨some σ, none, some g⟩) ctx qIn qb) (hd : GrownDelta A r op σ g ctx qIn qg)
      (h0 : Nonneg qb ∧ Nonneg qg) (K : ℝ) (hid : ∀ N : ℝ, 1 ≤ N → qy N ≤ K * (qb N + qg N)) :
      FwdHyp A r op (some ⟨some σ, none, some g⟩) ctx qIn qy

/-- Two bounds at scales below `e`, and a quantity at most a constant times their sum: the quantity has scale `e`. -/
theorem upper_of_le_add {q q1 q2 : ℝ → ℝ} {e : Exp} (h1 : Upper A r q1 e) (h2 : Upper A r q2 e) (n1 : Nonneg q1)
    (n2 : Nonneg q2) (K : ℝ) (h : ∀ N : ℝ, 1 ≤ N → q N ≤ K * (q1 N + q2 N)) : Upper A r q e := by
  obtain ⟨C1, hC10, hC1⟩ := upper_nonneg_const h1
  obtain ⟨C2, hC20, hC2⟩ := upper_nonneg_const h2
  refine ⟨max K 0 * (C1 + C2), fun N hN => ?_⟩
  have hp := Real.rpow_nonneg (show (0 : ℝ) ≤ N by linarith) (2 * val A r e)
  calc q N ≤ K * (q1 N + q2 N) := h N hN
    _ ≤ max K 0 * (q1 N + q2 N) := mul_le_mul_of_nonneg_right (le_max_left _ _) (add_nonneg (n1 N hN) (n2 N hN))
    _ ≤ max K 0 * ((C1 * N ^ (2 * val A r e)) + (C2 * N ^ (2 * val A r e))) :=
        mul_le_mul_of_nonneg_left (add_le_add (hC1 N hN) (hC2 N hN)) (le_max_right _ _)
    _ = _ := by ring

/-- **Local soundness of the model's `forward` node** from the per-op theorems and, for a pretrained weight, the
    delta rule's soundness for its grown part. -/
theorem forwardNode_localSound (hr : ∀ a, 0 ≤ r a) {op : OpInfo} {p : Option ParamScales} {ctx : Ctx}
    {qIn : List (ℝ → ℝ)} {qOut : ℝ → ℝ} (hyp : FwdHyp A r op p ctx qIn qOut) (inputs : List Nat) :
    LocalSound A r (forwardNode op inputs p ctx) qIn qOut := by
  intro es e he hes
  obtain ⟨ts, eff, hrun, hreq, hmax⟩ := forwardNode_ok he
  cases hyp with
  | prim h hng =>
    rw [forward_of_noGrown hng] at hrun
    exact (fwdHypPrim_sound hr h hes hrun hreq).1 e hmax
  | @grown σ g ctx qIn qy qb qg hnc hb hd h0 K hid =>
    simp only [forward] at hrun
    obtain ⟨ts1, s1, h1, hrun2⟩ := run_bind_ok' _ _ _ _ _ hrun
    obtain ⟨ts2, s2, h2, hrun3⟩ := run_bind_ok' _ _ _ _ _ hrun2
    obtain ⟨hts, hs⟩ := Prod.mk.inj (ok_pure_inj hrun3)
    subst hts
    subst hs
    -- the first part's checks hold: they are a prefix of the final ones
    have hpre := kr_delta op es (es.map fun _ => none) (some ⟨some σ, some g, none⟩) { ctx with channel := "shared" }
      s1 ts2 s2 h2
    have hreq1 : ∀ b ∈ s1.requires, b.1.le b.2 = true := fun b hb' => hreq b (hpre.subset hb')
    obtain ⟨hU1, hne1⟩ := fwdHypPrim_sound hr hb hes h1 hreq1
    obtain ⟨m1, hm1⟩ := hne1 hnc
    have hUS := hd es hes s1 ts2 s2 h2
    have hle : ∀ t ∈ ts1 ++ ts2, ∀ x, get t x ≤ get e x := le_maxList hmax
    have hb1 : Upper A r qb e :=
      upper_mono hr (hU1 m1 hm1) (get_maxList_le_of hm1 fun t ht => hle t (List.mem_append_left _ ht))
    have hb2 : Upper A r qg e := by
      cases ts2 with
      | nil =>
        obtain ⟨C, hC⟩ := hUS
        exact ⟨0, fun N hN => by simpa using hC N hN⟩
      | cons t2 ts2' =>
        obtain ⟨m2, hm2⟩ : ∃ m2, maxList (t2 :: ts2') = some m2 := ⟨_, rfl⟩
        exact upper_mono hr (upper_of_upperSum hr hUS hm2)
          (get_maxList_le_of hm2 fun t ht => hle t (List.mem_append_right _ ht))
    exact upper_of_le_add hb1 hb2 h0.1 h0.2 K hid

/-- One forward op of a graph, with its parameters and context. -/
structure FOp where
  op : OpInfo
  inputs : List Nat
  p : Option ParamScales
  ctx : Ctx

/-- **Forward graph soundness from the claims.** In a graph whose every op has its per-op hypotheses (`FwdHyp`: its
    claim on the actual quantities, its parameters' and sizes' scales), and whose inputs have their scales, every
    tensor's second moment has the scale the forward propagation computes, whenever propagation succeeds (every
    rule applies and records no violated `require_le`). -/
theorem forward_graph_sound_of_claims (hr : ∀ a, 0 ≤ r a) (q : Nat → ℝ → ℝ) (ops : List FOp) (env final : List Exp)
    (h : propagate env (ops.map fun o => forwardNode o.op o.inputs o.p o.ctx) = some final)
    (henv : ∀ i (hi : i < env.length), Upper A r (q i) env[i])
    (hyp : ∀ k (hk : k < ops.length), FwdHyp A r ops[k].op ops[k].p ops[k].ctx (ops[k].inputs.map q)
      (q (env.length + k))) :
    ∀ i (hi : i < final.length), Upper A r (q i) final[i] := by
  refine graph_sound q _ env final h henv fun k hk => ?_
  simp only [List.length_map] at hk
  simp only [List.getElem_map]
  exact forwardNode_localSound hr (hyp k hk) _

end TensorEngine.Rules
