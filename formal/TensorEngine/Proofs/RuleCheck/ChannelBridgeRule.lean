/- The part of `Proofs/RuleCheck/ChannelBridge.lean` with the results about the rule model's records and helpers. -/
import TensorEngine.Proofs.RuleCheck.ChannelBridgeBasic
import TensorEngine.Proofs.RuleCheck.GenRules

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 4000000

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

def chParam (p : Option ParamScales) : Fin 4 → Option ParamScales
  | 0 => p
  | _ => p.map fun q => ({ q with mu := none } : ParamScales)

/-- The step's quantity in channel c: the parameter's step in the shared channel, none elsewhere (frozen). -/
noncomputable def muQ (qmu : ℝ → ℝ) : Fin 4 → (ℝ → ℝ)
  | 0 => qmu
  | _ => fun _ => 0

theorem muQ_nonneg {qmu : ℝ → ℝ} (h : Nonneg qmu) (c : Fin 4) : Nonneg (muQ qmu c) := by
  match c with
  | 0 => exact h
  | 1 | 2 | 3 => intro N _; exact le_refl 0

theorem chParam_some (σ mu gr : Option Exp) (c : Fin 4) :
    chParam (some ⟨σ, mu, gr⟩) c = some ⟨σ, if c = 0 then mu else none, gr⟩ := by
  match c with
  | 0 | 1 | 2 | 3 => rfl

theorem chParam_none (c : Fin 4) : chParam none c = none := by
  match c with
  | 0 | 1 | 2 | 3 => rfl

theorem muQ_scale' {qmu : ℝ → ℝ} {mu : Option Exp} (h : OptScale A r qmu mu) (c : Fin 4) :
    OptScale A r (muQ qmu c) (if c = 0 then mu else none) := by
  match c with
  | 0 => exact h
  | 1 | 2 | 3 => intro N _; rfl

/-- The depth coherence each channel sums its blocks with (`rules.delta` for `residual`): the layers of a depth-tied stream
    (`Assumptions.depthTied`) add their propagated and rotated changes coherently. -/
def chHow (op : OpInfo) (a : Assumptions) : Fin 4 → String
  | c => opDepthCoherencePolicy op a (chName c)

theorem chHow_spec (op : OpInfo) (ctx : Ctx) (c : Fin 4) :
    chHow op ctx.assumptions c =
      opDepthCoherencePolicy op ({ ctx with channel := chName c } : Ctx).assumptions
        ({ ctx with channel := chName c } : Ctx).channel := by
  rfl

theorem normOutput_chParam (op : OpInfo) (p : Option ParamScales) (c : Fin 4) :
    normOutput op (chParam p c) = normOutput op p := by
  match c with
  | 0 => rfl
  | 1 | 2 | 3 => cases p <;> rfl

theorem chParam_mu (p : Option ParamScales) (c : Fin 4) :
    (chParam p c).bind (·.mu) = if c = 0 then p.bind (·.mu) else none := by
  match c with
  | 0 => rfl
  | 1 | 2 | 3 => cases p <;> rfl

/-- The input change a parameter map's init part (`init`) or grown part (otherwise) acts on, summed into output
    channel c as `actingRoutes` sends the parts: shared and local keep theirs; the grown part of a propagated change
    goes to prop_grown; an init map drawn independently per block (`decorrelates`) sends the init part of a prop_grown
    change to prop, a constant one keeps it. -/
noncomputable def actedQ (q : ChangeQ) (decorrelates init : Bool) : Fin 4 → (ℝ → ℝ)
  | 0 => chq q 0
  | 1 => chq q 1
  | 2 => fun N => if init then chq q 2 N + (if decorrelates then chq q 3 N else 0) else 0
  | 3 => fun N => if init then (if decorrelates then 0 else chq q 3 N) else chq q 2 N + chq q 3 N

/-- What a (non-stream, non-norm) op's change node needs per channel: the hypotheses of its per-op delta theorem,
    with `hid c` the claim on channel c's quantities. Change quantities are nonnegative (`hn`). -/
inductive DeltaHyp (A : Finset String) (r : String → ℝ) : OpInfo → Option ParamScales → Ctx → List ChangeQ →
    ChangeQ → Prop
  | add {op : OpInfo} {p : Option ParamScales} {ctx : Ctx} {q1 q2 : ChangeQ} {rest : List ChangeQ} {qz : ChangeQ}
      (hk : op.kind = "add") (hn : ∀ c, Nonneg (chq q1 c) ∧ Nonneg (chq q2 c)) (K : ℝ)
      (hid : ∀ c (N : ℝ), 1 ≤ N → chq qz c N ≤ K * (chq q1 c N + chq q2 c N)) :
      DeltaHyp A r op p ctx (q1 :: q2 :: rest) qz
  | act {op : OpInfo} {p : Option ParamScales} {ctx : Ctx} {q1 : ChangeQ} {rest : List ChangeQ} {qz : ChangeQ}
      (hk : op.kind = "act") (hn : ∀ c, Nonneg (chq q1 c)) (K : ℝ)
      (hid : ∀ c (N : ℝ), 1 ≤ N → chq qz c N ≤ K * chq q1 c N) : DeltaHyp A r op p ctx (q1 :: rest) qz
  | passthrough {op : OpInfo} {p : Option ParamScales} {ctx : Ctx} {q1 : ChangeQ} {rest : List ChangeQ}
      {qz : ChangeQ} (hk : op.kind = "reshape" ∨ op.kind = "expand" ∨ op.kind = "rope" ∨ op.kind = "offset")
      (hn : ∀ c, Nonneg (chq q1 c)) (K : ℝ) (hid : ∀ c (N : ℝ), 1 ≤ N → chq qz c N ≤ K * chq q1 c N) :
      DeltaHyp A r op p ctx (q1 :: rest) qz
  | bias {op : OpInfo} {σ mu gr : Option Exp} {ctx : Ctx} {q1 : ChangeQ} {rest : List ChangeQ} {qz : ChangeQ}
      {qmu : ℝ → ℝ} (hk : op.kind = "bias") (hmu : OptScale A r qmu mu)
      (hn : ∀ c, Nonneg (chq q1 c)) (nmu : Nonneg qmu) (K : ℝ)
      (hid : ∀ c (N : ℝ), 1 ≤ N → chq qz c N ≤ K * (chq q1 c N + muQ qmu c N)) :
      DeltaHyp A r op (some ⟨σ, mu, gr⟩) ctx (q1 :: rest) qz
  | mul {op : OpInfo} {p : Option ParamScales} {ctx : Ctx} {q1 q2 : ChangeQ} {rest : List ChangeQ} {qz : ChangeQ}
      (hk : op.kind = "mul") (hn : Nonneg q1.1 ∧ Nonneg q2.1 ∧ ∀ c, Nonneg (chq q1 c) ∧ Nonneg (chq q2 c)) (K : ℝ)
      (hid : ∀ c (N : ℝ), 1 ≤ N → chq qz c N ≤ K * (chq q1 c N * q2.1 N + q1.1 N * chq q2 c N +
        chq q1 c N * chq q2 c N)) : DeltaHyp A r op p ctx (q1 :: q2 :: rest) qz
  | scale {op : OpInfo} {p : Option ParamScales} {ctx : Ctx} {k : Exp} {q1 : ChangeQ} {rest : List ChangeQ}
      {qz : ChangeQ} {kk : ℝ → ℝ} (hk : op.kind = "scale") (hf : ctx.factor = some k) (hkk : Upper A r kk k)
      (hn : Nonneg kk ∧ ∀ c, Nonneg (chq q1 c)) (hid : ∀ c (N : ℝ), 1 ≤ N → chq qz c N = kk N * chq q1 c N) :
      DeltaHyp A r op p ctx (q1 :: rest) qz
  | gain {op : OpInfo} {σ mu gr : Option Exp} {ctx : Ctx} {q1 : ChangeQ} {rest : List ChangeQ} {qz : ChangeQ}
      {qw qmu qG : ℝ → ℝ} (hk : op.kind = "gain") (hw : OptScale A r qw σ) (hmu : OptScale A r qmu mu)
      (hG : OptScale A r qG gr) (hn : Nonneg qw ∧ Nonneg qmu ∧ Nonneg qG ∧ Nonneg q1.1 ∧ ∀ c, Nonneg (chq q1 c))
      (K : ℝ) (hid : ∀ c (N : ℝ), 1 ≤ N → chq qz c N ≤ K * (qw N * actedQ q1 false true c N + muQ qmu c N * q1.1 N +
        qG N * actedQ q1 false false c N)) : DeltaHyp A r op (some ⟨σ, mu, gr⟩) ctx (q1 :: rest) qz
  | lerp {op : OpInfo} {σ mu gr : Option Exp} {ctx : Ctx} {q1 q2 : ChangeQ} {rest : List ChangeQ} {qz : ChangeQ}
      {qw qmu qG : ℝ → ℝ} (hk : op.kind = "lerp") (hw : OptScale A r qw σ) (hmu : OptScale A r qmu mu)
      (hG : OptScale A r qG gr) (hn : Nonneg qw ∧ Nonneg qmu ∧ Nonneg qG ∧ Nonneg q1.1 ∧ Nonneg q2.1 ∧
        ∀ c, Nonneg (chq q1 c) ∧ Nonneg (chq q2 c)) (K : ℝ)
      (hid : ∀ c (N : ℝ), 1 ≤ N → chq qz c N ≤ K * (chq q1 c N + qw N * actedQ q2 true true c N +
        qw N * actedQ q1 true true c N + muQ qmu c N * q1.1 N + muQ qmu c N * q2.1 N +
        qG N * actedQ q2 true false c N + qG N * actedQ q1 true false c N)) :
      DeltaHyp A r op (some ⟨σ, mu, gr⟩) ctx (q1 :: q2 :: rest) qz
  | contract {op : OpInfo} {p : Option ParamScales} {ctx : Ctx} {o ag k : Exp} {q1 q2 : ChangeQ}
      {rest : List ChangeQ} {qz : ChangeQ} {G kk : ℝ → ℝ} (hk : op.kind = "contract") (ho : op.over = some o)
      (hf : ctx.factor = some k) (hag : alignedGain o ctx.assumptions.activationAlignment = pure ag)
      (hG : Upper A r G ag) (hkk : Upper A r kk k)
      (hn : Nonneg G ∧ Nonneg kk ∧ Nonneg q1.1 ∧ Nonneg q2.1 ∧ ∀ c, Nonneg (chq q1 c) ∧ Nonneg (chq q2 c)) (K : ℝ)
      (hid : ∀ c (N : ℝ), 1 ≤ N → chq qz c N ≤ K * ((G N * kk N) * (chq q1 c N * q2.1 N + q1.1 N * chq q2 c N +
        chq q1 c N * chq q2 c N))) : DeltaHyp A r op p ctx (q1 :: q2 :: rest) qz
  | attend {op : OpInfo} {p : Option ParamScales} {ctx : Ctx} {kx ag u : Exp} {gs : List Exp} {q1 q2 : ChangeQ}
      {rest : List ChangeQ} {qz : ChangeQ} {G G' : ℝ → ℝ} (hk : op.kind = "attend") (hkeys : op.keys = some kx)
      (hag : alignedGain kx ctx.assumptions.activationAlignment = pure ag)
      (hvg : valueChangeGains kx ctx.assumptions = pure gs) (hu : u ∈ gs) (hG : Upper A r G ag)
      (hG' : Upper A r G' u)
      (hn : Nonneg G ∧ Nonneg G' ∧ Nonneg q1.1 ∧ Nonneg q2.1 ∧ ∀ c, Nonneg (chq q1 c) ∧ Nonneg (chq q2 c)) (K : ℝ)
      (hid : ∀ c (N : ℝ), 1 ≤ N → chq qz c N ≤ K * (G N * (chq q1 c N * q2.1 N + chq q1 c N * chq q2 c N) +
        G' N * (q1.1 N * chq q2 c N))) : DeltaHyp A r op p ctx (q1 :: q2 :: rest) qz
  | softmax {op : OpInfo} {p : Option ParamScales} {ctx : Ctx} {kx : Exp} {q1 : ChangeQ} {rest : List ChangeQ}
      {qz : ChangeQ} {n : ℝ → ℝ} (hk : op.kind = "softmax") (hkeys : op.keys = some kx)
      (hnk : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r kx) (hn : ∀ c, Nonneg (chq q1 c)) (K : ℝ)
      (hid : ∀ c (N : ℝ), 1 ≤ N → chq qz c N * n N ^ 2 ≤ K * chq q1 c N) : DeltaHyp A r op p ctx (q1 :: rest) qz

  /-- The linear map's four channels (`deltaChannels_linear_sound`), for a use not under a route (`Plain`).
      The `∀ d` share hypothesis covers unlisted and `derivedAt`-pinned uses, not a size read at its given
      change (`shareOf`). -/
  | linear {op : OpInfo} {σ : Exp} {mu gr : Option Exp} {ctx : Ctx} {q1 : ChangeQ} {rest : List ChangeQ}
      {qz : ChangeQ} {st : String} {rk : Option RankSetting} {gs : List Exp} {pg k : Exp} {qmu qG s2 kk Gq P : ℝ → ℝ}
      (hk : op.kind = "linear") (hst : structureOf op ctx.assumptions = pure st)
      (hrank : rankOf op ctx.assumptions = pure rk)
      (hug : updateGains (fans op).1 (fans op).2 st (positionsOf op) rk = pure gs) (hf : ctx.factor = some k)
      (hpg : ∀ d, propagationGain (fans op).1 (fans op).2 (shareOf op ctx.assumptions d) = pure pg) (hmu : OptScale A r qmu mu)
      (hG : OptScale A r qG gr) (hs2 : Upper A r s2 σ) (hkk : Upper A r kk k) (hP : Upper A r P pg)
      (hGq : UpperSum A r Gq gs)
      (hn : Nonneg q1.1 ∧ (∀ c, Nonneg (chq q1 c)) ∧ Nonneg qmu ∧ Nonneg qG ∧ Nonneg s2 ∧ Nonneg kk ∧ Nonneg Gq ∧
        Nonneg P) (K : ℝ)
      (hidS : ∀ N : ℝ, 1 ≤ N → chq qz 0 N ≤ K * (Gq N * (kk N * qmu N * q1.1 N) + Gq N * (kk N * qG N * chq q1 0 N)))
      (hidL : ∀ N : ℝ, 1 ≤ N → chq qz 1 N ≤ K * (kk N * s2 N * P N * chq q1 1 N + Gq N * (kk N * qG N * chq q1 1 N)
        + kk N * s2 N * P N * chq q1 0 N))
      (hidP : ∀ N : ℝ, 1 ≤ N → chq qz 2 N ≤ K * (kk N * s2 N * P N * (chq q1 2 N + chq q1 3 N)))
      (hidG : ∀ N : ℝ, 1 ≤ N → chq qz 3 N ≤ K * (Gq N * (kk N * qG N * (chq q1 2 N + chq q1 3 N))))
      (hplain : Plain op) :
      DeltaHyp A r op (some ⟨some σ, mu, gr⟩) ctx (q1 :: rest) qz

  | concat {op : OpInfo} {p : Option ParamScales} {ctx : Ctx} {q1 : ChangeQ} {rest : List ChangeQ} {qz : ChangeQ}
      {tot : Exp} (hk : op.kind = "concat") (htot : dominantInputSize op = pure tot) (ns : List (ℝ → ℝ))
      (hns : List.Forall₂ (fun n sz => ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r sz) ns op.inputSizes)
      (hn : ∀ q ∈ q1 :: rest, ∀ c, Nonneg (chq q c)) (K : ℝ)
      (hid : ∀ c (N : ℝ), 1 ≤ N → chq qz c N * N ^ val A r tot ≤
        K * ((((q1 :: rest).map (chq · c)).zip ns).map fun qn => qn.2 N * qn.1 N).sum) :
      DeltaHyp A r op p ctx (q1 :: rest) qz

  | stream {op : OpInfo} {p : Option ParamScales} {ctx : Ctx} {q1 : ChangeQ} {rest : List ChangeQ} {qz : ChangeQ}
      (hk : op.kind = "stream") (hid : ∀ c (N : ℝ), 1 ≤ N → chq qz c N ≤ chq q1 c N) :
      DeltaHyp A r op p ctx (q1 :: rest) qz
  | residual {op : OpInfo} {ctx : Ctx} {q1 q2 : ChangeQ} {rest : List ChangeQ} {qz : ChangeQ} {k d : Exp}
      {ods : Fin 4 → List Exp} {kk : ℝ → ℝ} {D : Fin 4 → ℝ → ℝ} (hk : op.kind = "residual")
      (hn : op.normalized = false) (hf : ctx.factor = some k) (hd : op.depth = some d)
      (hsg : ∀ c, sumGains d (chHow op ctx.assumptions c) one = pure (ods c))
      (hkk : Upper A r kk k) (hD : ∀ c, UpperSum A r (D c) (ods c))
      (h0 : Nonneg kk ∧ ∀ c, Nonneg (D c) ∧ Nonneg (chq q1 c) ∧ Nonneg (chq q2 c)) (K : ℝ)
      (hid : ∀ c (N : ℝ), 1 ≤ N → chq qz c N ≤ K * (chq q1 c N + kk N * D c N * chq q2 c N)) :
      DeltaHyp A r op none ctx (q1 :: q2 :: rest) qz
  | residualNormalized {op : OpInfo} {σs : Exp} {mu gr : Option Exp} {ctx : Ctx} {q1 q2 : ChangeQ} {qz : ChangeQ}
      {k d : Exp} {ods : Fin 4 → List Exp} {kk qa qmu : ℝ → ℝ} {D : Fin 4 → ℝ → ℝ} (hk : op.kind = "residual")
      (hn : op.normalized = true) (hf : ctx.factor = some k) (hd : op.depth = some d)
      (hsg : ∀ c, sumGains d (chHow op ctx.assumptions c) one = pure (ods c))
      (hmu : OptScale A r qmu mu) (hkk : Upper A r kk k) (hqa : Upper A r qa σs) (hD : ∀ c, UpperSum A r (D c) (ods c))
      (h0 : Nonneg kk ∧ Nonneg qa ∧ Nonneg qmu ∧ Nonneg q1.1 ∧ Nonneg q2.1 ∧
        ∀ c, Nonneg (D c) ∧ Nonneg (chq q1 c) ∧ Nonneg (chq q2 c)) (K : ℝ)
      (hid : ∀ c (N : ℝ), 1 ≤ N → chq qz c N ≤ K * (chq q1 c N + kk N * qa N * D c N * chq q2 c N +
        kk N * muQ qmu c N * D c N * (q1.1 N + q2.1 N))) :
      DeltaHyp A r op (some ⟨some σs, mu, gr⟩) ctx [q1, q2] qz

  | normRms {op : OpInfo} {σ : Exp} {mu gr : Option Exp} {ctx : Ctx} {q1 : ChangeQ} {rest : List ChangeQ}
      {qz : ChangeQ} {xe : Exp} {qg qmu : ℝ → ℝ} {qrel : Fin 4 → ℝ → ℝ} (hk : op.kind = "norm")
      (hzg : op.zeroGain = false) (hl : op.normKind ≠ "l2") (hxe : ctx.exact = some xe) (hx : Lower A r q1.1 xe) (hg : Upper A r qg σ)
      (hmu : OptScale A r qmu mu) (h0 : Nonneg qg ∧ Nonneg qmu ∧ ∀ c, Nonneg (qrel c) ∧ Nonneg (chq q1 c))
      (K1 K2 : ℝ) (hrel1 : ∀ c (N : ℝ), 1 ≤ N → qrel c N * q1.1 N ≤ K1 * (qg N * chq q1 c N))
      (hrel2 : ∀ c (N : ℝ), 1 ≤ N → qrel c N ≤ K2 * qg N)
      (hid : ∀ c (N : ℝ), 1 ≤ N → chq qz c N ≤ qrel c N + muQ qmu c N) :
      DeltaHyp A r op (some ⟨some σ, mu, gr⟩) ctx (q1 :: rest) qz

  | norm {op : OpInfo} {p : Option ParamScales} {ctx : Ctx} {q1 : ChangeQ} {rest : List ChangeQ} {qz : ChangeQ}
      {xe g : Exp} {qg qmu : ℝ → ℝ} {qrel : Fin 4 → ℝ → ℝ} (hk : op.kind = "norm") (hzg : op.zeroGain = false)
      (hno : normOutput op p = pure g) (hxe : ctx.exact = some xe) (hx : Lower A r q1.1 xe) (hg : Upper A r qg g)
      (hmu : OptScale A r qmu (p.bind (·.mu))) (h0 : Nonneg qg ∧ Nonneg qmu ∧ ∀ c, Nonneg (qrel c) ∧ Nonneg (chq q1 c))
      (K1 K2 : ℝ) (hrel1 : ∀ c (N : ℝ), 1 ≤ N → qrel c N * q1.1 N ≤ K1 * (qg N * chq q1 c N))
      (hrel2 : ∀ c (N : ℝ), 1 ≤ N → qrel c N ≤ K2 * qg N)
      (hid : ∀ c (N : ℝ), 1 ≤ N → chq qz c N ≤ qrel c N + muQ qmu c N) :
      DeltaHyp A r op p ctx (q1 :: rest) qz

end TensorEngine.Rules
