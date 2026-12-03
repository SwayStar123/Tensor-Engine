/- The part of `Proofs/RuleCheck/Bridge3.lean` with the results about the rule model's records and helpers. -/
import Mathlib.Probability.Independence.Basic
import TensorEngine.Proofs.RuleCheck.ForwardBasic
import TensorEngine.Proofs.RuleCheck.GenRules

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 2000000

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

/-- What a backward op needs besides its output gradient's scale (`qg` its quantity), kind by kind: the hypotheses
    of its per-op theorem; `qs` are the quantities of the gradient contributions to its input slots, in order. -/
inductive BwdHyp (A : Finset String) (r : String → ℝ) : OpInfo → List Exp → Option ParamScales → Option Exp →
    Assumptions → (ℝ → ℝ) → List (ℝ → ℝ) → Prop
  | linearAligned {op : OpInfo} {a : Assumptions} {xs : List Exp} {σ gr k : Exp} {μ : Option Exp}
      {qg qgx s2 qG kk n : ℝ → ℝ} (hk : op.kind = "linear") (htr : a.gradientScale = "training")
      (hst : structureOf op a = pure "aligned") (hroute : op.routedOutput = none) (hs2 : Upper A r s2 σ)
      (hG : Upper A r qG gr) (hkk : Upper A r kk k)
      (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r (fans op).2) (h0 : Nonneg qg ∧ Nonneg s2 ∧ Nonneg qG ∧ Nonneg kk)
      (K : ℝ) (hid : ∀ N : ℝ, 1 ≤ N → qgx N ≤ K * (kk N * s2 N * n N * qg N + kk N * qG N * n N ^ 2 * qg N)) :
      BwdHyp A r op xs (some ⟨some σ, μ, some gr⟩) (some k) a qg [qgx]
  | linearInit {op : OpInfo} {a : Assumptions} {st : String} {xs : List Exp} {σ k : Exp} {μ gr : Option Exp}
      {qg qgx s2 kk n : ℝ → ℝ} (hk : op.kind = "linear") (hst : structureOf op a = pure st)
      (hno : a.gradientScale ≠ "training" ∨ gr = none) (hs2 : Upper A r s2 σ) (hkk : Upper A r kk k)
      (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r (fans op).2) (h0 : Nonneg qg ∧ Nonneg s2 ∧ Nonneg kk) (K : ℝ)
      (hid : ∀ N : ℝ, 1 ≤ N → qgx N ≤ K * (kk N * s2 N * n N * qg N)) :
      BwdHyp A r op xs (some ⟨some σ, μ, gr⟩) (some k) a qg [qgx]
  | linearNonaligned {op : OpInfo} {a : Assumptions} {st : String} {rk : Option RankSetting} {gs xs : List Exp}
      {σ gr k : Exp} {μ : Option Exp} {qg qgx s2 qG kk Gq n : ℝ → ℝ} (hk : op.kind = "linear")
      (htr : a.gradientScale = "training") (hst : structureOf op a = pure st) (hna : st ≠ "aligned")
      (hroute : op.routedOutput = none) (hrank : rankOf op a = pure rk)
      (hug : updateGains (fans op).2 (fans op).1 st (backwardPositionsOf op) rk = pure gs)
      (hs2 : Upper A r s2 σ) (hG : Upper A r qG gr) (hkk : Upper A r kk k) (hGq : UpperSum A r Gq gs)
      (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r (fans op).2)
      (h0 : Nonneg qg ∧ Nonneg s2 ∧ Nonneg qG ∧ Nonneg kk ∧ Nonneg Gq) (K : ℝ)
      (hid : ∀ N : ℝ, 1 ≤ N → qgx N ≤ K * (kk N * s2 N * n N * qg N + Gq N * (qg N * kk N * qG N))) :
      BwdHyp A r op xs (some ⟨some σ, μ, some gr⟩) (some k) a qg [qgx]
  | normRms {op : OpInfo} {a : Assumptions} {x σ : Exp} {xr : List Exp} {μ gr f : Option Exp}
      {qg qgx qw qx : ℝ → ℝ} (hk : op.kind = "norm") (hfb : op.floorBound = false) (hl : op.normKind ≠ "l2")
      (hll : op.normKind ≠ "layer")
      (hw : Upper A r qw σ) (hx : Lower A r qx x) (h0 : Nonneg qg ∧ Nonneg qw ∧ Nonneg qx) (K : ℝ)
      (hid : ∀ N : ℝ, 1 ≤ N → qgx N * qx N ≤ K * (qg N * qw N)) :
      BwdHyp A r op (x :: xr) (some ⟨some σ, μ, gr⟩) f a qg [qgx]
  | normLayer {op : OpInfo} {a : Assumptions} {x σ : Exp} {xr : List Exp} {μ gr f : Option Exp}
      {qg qgx qw qx : ℝ → ℝ} (hk : op.kind = "norm") (hfb : op.floorBound = false) (hl : op.normKind = "layer")
      (hw : Upper A r qw σ)
      (hx : Lower A r qx x) (h0 : Nonneg qg ∧ Nonneg qw ∧ Nonneg qx) (K : ℝ)
      (hid : ∀ N : ℝ, 1 ≤ N → qgx N * qx N ≤ K * (qg N * qw N)) :
      BwdHyp A r op (x :: xr) (some ⟨some σ, μ, gr⟩) f a qg [qgx]
  | normL2 {op : OpInfo} {a : Assumptions} {o x σ : Exp} {xr : List Exp} {μ gr f : Option Exp}
      {qg qgx qw qx n : ℝ → ℝ} (hk : op.kind = "norm") (hfb : op.floorBound = false) (hl : op.normKind = "l2")
      (ho : op.over = some o)
      (hw : Upper A r qw σ) (hx : Lower A r qx x) (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r o)
      (h0 : Nonneg qg ∧ Nonneg qw ∧ Nonneg qgx) (K : ℝ)
      (hid : ∀ N : ℝ, 1 ≤ N → qgx N * (n N * qx N) ≤ K * (qg N * qw N)) :
      BwdHyp A r op (x :: xr) (some ⟨some σ, μ, gr⟩) f a qg [qgx]
  | normFloor {op : OpInfo} {a : Assumptions} {x σ : Exp} {xr : List Exp} {p : Option ParamScales} {f : Option Exp}
      {qg qgx qw : ℝ → ℝ} (hk : op.kind = "norm") (hfb : op.floorBound = true) (hll : op.normKind ≠ "layer")
      (hσ : p.elim (some Exp.one) (·.sigma) = some σ) (hw : Upper A r qw σ) (h0 : Nonneg qg ∧ Nonneg qw) (K : ℝ)
      (hid : ∀ N : ℝ, 1 ≤ N → qgx N ≤ K * (qg N * qw N)) : BwdHyp A r op (x :: xr) p f a qg [qgx]
  | normFloorCentred {op : OpInfo} {a : Assumptions} {x σ : Exp} {xr : List Exp} {p : Option ParamScales}
      {f : Option Exp} {qg qgx qw : ℝ → ℝ} (hk : op.kind = "norm") (hfb : op.floorBound = true)
      (hl : op.normKind = "layer") (hσ : p.elim (some Exp.one) (·.sigma) = some σ) (hw : Upper A r qw σ)
      (h0 : Nonneg qg ∧ Nonneg qw) (K : ℝ) (hid : ∀ N : ℝ, 1 ≤ N → qgx N ≤ K * (qg N * qw N)) :
      BwdHyp A r op (x :: xr) p f a qg [qgx]
  | softmax {op : OpInfo} {a : Assumptions} {kx : Exp} {xs : List Exp} {p : Option ParamScales} {f : Option Exp}
      {qg qgx n : ℝ → ℝ} (hk : op.kind = "softmax") (hkeys : op.keys = some kx)
      (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r kx) (h0 : Nonneg qg) (K : ℝ)
      (hid : ∀ N : ℝ, 1 ≤ N → qgx N * n N ^ 2 ≤ K * qg N) : BwdHyp A r op xs p f a qg [qgx]
  | mul {op : OpInfo} {a : Assumptions} {x y : Exp} {xr : List Exp} {p : Option ParamScales} {f : Option Exp}
      {qg qgx qgy qx qy : ℝ → ℝ} (hk : op.kind = "mul") (hx : Upper A r qx x) (hy : Upper A r qy y)
      (h0 : Nonneg qg ∧ Nonneg qx ∧ Nonneg qy) (hidx : ∀ N : ℝ, 1 ≤ N → qgx N = qg N * qy N)
      (hidy : ∀ N : ℝ, 1 ≤ N → qgy N = qg N * qx N) : BwdHyp A r op (x :: y :: xr) p f a qg [qgx, qgy]
  | residual {op : OpInfo} {a : Assumptions} {xs : List Exp} {k : Exp} {p : Option ParamScales}
      {qg qgs qgb kk : ℝ → ℝ} (hk : op.kind = "residual") (hn : op.normalized = false) (hkk : Upper A r kk k)
      (h0 : Nonneg qg ∧ Nonneg kk) (hids : ∀ N : ℝ, 1 ≤ N → qgs N = qg N)
      (hidb : ∀ N : ℝ, 1 ≤ N → qgb N = kk N * qg N) : BwdHyp A r op xs p (some k) a qg [qgs, qgb]
  | residualNormalized {op : OpInfo} {a : Assumptions} {xs : List Exp} {k σs : Exp} {μ gr : Option Exp}
      {qg qgs qgb kk qa : ℝ → ℝ} (hk : op.kind = "residual") (hn : op.normalized = true) (hkk : Upper A r kk k)
      (hqa : Upper A r qa σs) (h0 : Nonneg qg ∧ Nonneg kk ∧ Nonneg qa) (K : ℝ)
      (hids : ∀ N : ℝ, 1 ≤ N → qgs N ≤ K * qg N) (hidb : ∀ N : ℝ, 1 ≤ N → qgb N ≤ K * (kk N * qa N * qg N)) :
      BwdHyp A r op xs (some ⟨some σs, μ, gr⟩) (some k) a qg [qgs, qgb]
  | contract {op : OpInfo} {a : Assumptions} {kc qc effK effQ k x y : Exp} {xr : List Exp} {p : Option ParamScales}
      {qg qga qgb kk nk nq qma qmb qx qy : ℝ → ℝ} (hk : op.kind = "contract") (hkeys : op.keys = some kc)
      (hqueries : op.queries = some qc)
      (heffK : effectiveCount kc (if a.gradientScale = "training" then "aligned" else a.valueIndependence) = pure effK)
      (heffQ : effectiveCount qc (if a.gradientScale = "training" then "aligned" else a.valueIndependence) = pure effQ)
      (hkk : Upper A r kk k) (hnk : ∀ N : ℝ, 1 ≤ N → nk N = N ^ val A r kc)
      (hnq : ∀ N : ℝ, 1 ≤ N → nq N = N ^ val A r qc)
      (hmb : Upper A r qmb (y.add ((effK.neg).smul (1 / 2)))) (hy : Upper A r qy y)
      (hma : Upper A r qma (x.add ((effQ.neg).smul (1 / 2)))) (hx : Upper A r qx x)
      (h0 : Nonneg qg ∧ Nonneg kk ∧ Nonneg qma ∧ Nonneg qmb ∧ Nonneg qx ∧ Nonneg qy) (K : ℝ)
      (hida : ∀ N : ℝ, 1 ≤ N → qga N ≤ K * (kk N * nk N ^ 2 * qg N * qmb N + kk N * nk N * qg N * qy N))
      (hidb : ∀ N : ℝ, 1 ≤ N → qgb N ≤ K * (kk N * nq N ^ 2 * qg N * qma N + kk N * nq N * qg N * qx N)) :
      BwdHyp A r op (x :: y :: xr) p (some k) a qg [qga, qgb]
  | attend {op : OpInfo} {a : Assumptions} {ps qc e1 e2 w v : Exp} {xr : List Exp} {p : Option ParamScales}
      {f : Option Exp} {qg qgp qgv qv qvm qw qgm D T : ℝ → ℝ} (hk : op.kind = "attend")
      (hps : op.inputSizes[0]? = some ps) (hqueries : op.queries = some qc)
      -- the output has v's dims: out - p counts the value dims dp sums over
      (he1 : effectiveCount (op.outputSize.sub ps) (if a.gradientScale = "training" then "aligned" else "independent")
        = pure e1)
      (he2 : effectiveCount qc (if a.gradientScale = "training" then "aligned" else a.valueIndependence) = pure e2)
      (hv : Upper A r qv v) (hvm : Upper A r qvm (v.add ((e1.neg).smul (1 / 2)))) (hw : Upper A r qw w)
      (Kg : ℝ) (hgm : ∀ N : ℝ, 1 ≤ N → qgm N * N ^ val A r e2 ≤ Kg * qg N)
      (hD : ∀ N : ℝ, 1 ≤ N → D N = N ^ val A r (op.outputSize.sub ps)) (hT : ∀ N : ℝ, 1 ≤ N → T N = N ^ val A r qc)
      (h0 : Nonneg qg ∧ Nonneg qv ∧ Nonneg qvm ∧ Nonneg qw ∧ Nonneg qgm) (K : ℝ)
      (hidp : ∀ N : ℝ, 1 ≤ N → qgp N ≤ K * (D N ^ 2 * qg N * qvm N + D N * qg N * qv N))
      (hidv : ∀ N : ℝ, 1 ≤ N → qgv N ≤ K * (T N ^ 2 * qw N * qgm N + T N * qw N * qg N)) :
      BwdHyp A r op (w :: v :: xr) p f a qg [qgp, qgv]
  | expand {op : OpInfo} {a : Assumptions} {xin : Exp} {xs : List Exp} {p : Option ParamScales} {f : Option Exp}
      {qg qgx n : ℝ → ℝ} (hk : op.kind = "expand") (hin : op.inputSizes = [xin])
      (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r (op.outputSize.sub xin)) (h0 : Nonneg qg) (K : ℝ)
      (hid : ∀ N : ℝ, 1 ≤ N → qgx N ≤ K * ((if initCoherent op a = true ∨
        (copyCommonAt a op.outputName = true ∧ a.gradientScale = "training") then n N ^ 2 else n N) * qg N)) :
      BwdHyp A r op xs p f a qg [qgx]
  | gain {op : OpInfo} {a : Assumptions} {xs : List Exp} {σ : Exp} {μ gr f : Option Exp} {qg qgx qw : ℝ → ℝ}
      (hk : op.kind = "gain") (hw : Upper A r qw σ) (h0 : Nonneg qg ∧ Nonneg qw) (K : ℝ)
      (hid : ∀ N : ℝ, 1 ≤ N → qgx N ≤ K * (qg N * qw N)) : BwdHyp A r op xs (some ⟨some σ, μ, gr⟩) f a qg [qgx]
  | lerp {op : OpInfo} {a : Assumptions} {xs : List Exp} {σ : Exp} {μ gr f : Option Exp} {qg qga qgb qw : ℝ → ℝ}
      (hk : op.kind = "lerp") (hw : Upper A r qw σ) (h0 : Nonneg qg ∧ Nonneg qw) (K : ℝ)
      (hida : ∀ N : ℝ, 1 ≤ N → qga N ≤ K * (qg N + qg N * qw N)) (hidb : ∀ N : ℝ, 1 ≤ N → qgb N ≤ K * (qg N * qw N)) :
      BwdHyp A r op xs (some ⟨some σ, μ, gr⟩) f a qg [qga, qgb]
  | reshape {op : OpInfo} {a : Assumptions} {xin : Exp} {xs : List Exp} {p : Option ParamScales} {f : Option Exp}
      {qg qgx ratio : ℝ → ℝ} (hk : op.kind = "reshape") (hin : op.inputSizes = [xin])
      (hratio : ∀ N : ℝ, 1 ≤ N → ratio N = N ^ val A r (op.outputSize.sub xin))
      (h0 : Nonneg qg) (K : ℝ) (hid : ∀ N : ℝ, 1 ≤ N → qgx N ≤ K * (ratio N * qg N)) :
      BwdHyp A r op xs p f a qg [qgx]
  | passthrough {op : OpInfo} {a : Assumptions} {xs : List Exp} {p : Option ParamScales} {f : Option Exp}
      {qg qgx : ℝ → ℝ} (hk : op.kind = "bias" ∨ op.kind = "act" ∨ op.kind = "offset" ∨
        op.kind = "rope" ∨ op.kind = "stream") (h0 : Nonneg qg) (K : ℝ)
      (hid : ∀ N : ℝ, 1 ≤ N → qgx N ≤ K * qg N) : BwdHyp A r op xs p f a qg [qgx]
  | concatInit {op : OpInfo} {a : Assumptions} {xs : List Exp} {p : Option ParamScales} {f : Option Exp}
      {qg : ℝ → ℝ} {qs : List (ℝ → ℝ)} (hk : op.kind = "concat") (htr : a.gradientScale ≠ "training")
      (hlen : qs.length = op.inputSizes.length) (h0 : Nonneg qg) (K : ℝ)
      (hid : ∀ q ∈ qs, ∀ N : ℝ, 1 ≤ N → q N ≤ K * qg N) : BwdHyp A r op xs p f a qg qs
  | concatTraining {op : OpInfo} {a : Assumptions} {xs : List Exp} {p : Option ParamScales} {f : Option Exp}
      {qg qc : ℝ → ℝ} {qs : List (ℝ → ℝ)} {cat : Exp} {cts : List Exp} (hk : op.kind = "concat")
      (htr : a.gradientScale = "training") (hconcat : concat op (xs.map some) = pure cts)
      (hcat : maxList cts = some cat) (hcatq : Lower A r qc cat) (h0 : Nonneg qg)
      (hlen : xs.length ≤ op.inputSizes.length) (hq : qs.length = xs.length) (qx : List (ℝ → ℝ)) (K : ℝ)
      (hslots : List.Forall₂ (fun x (p : (ℝ → ℝ) × (ℝ → ℝ)) => Upper A r p.2 x ∧ Nonneg p.2 ∧
        ∀ N : ℝ, 1 ≤ N → p.1 N ≤ K * (qg N + qg N * p.2 N / qc N)) xs (qs.zip qx)) : BwdHyp A r op xs p f a qg qs
  | add {op : OpInfo} {a : Assumptions} {xs : List Exp} {p : Option ParamScales} {f : Option Exp}
      {qg qga qgb : ℝ → ℝ} (hk : op.kind = "add") (h0 : Nonneg qg) (K : ℝ)
      (hida : ∀ N : ℝ, 1 ≤ N → qga N ≤ K * qg N) (hidb : ∀ N : ℝ, 1 ≤ N → qgb N ≤ K * qg N) :
      BwdHyp A r op xs p f a qg [qga, qgb]

end TensorEngine.Rules
