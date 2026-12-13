/- The per-op forward hypotheses (`FwdHyp`), whose grown part reads the change rule. -/
import Mathlib.Probability.Independence.Basic
import TensorEngine.Proofs.RuleCheck.BridgeRule
import TensorEngine.Proofs.RuleCheck.LangReads
import TensorEngine.Rules.Delta

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 2000000

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

/-- The delta rule's soundness for a pretrained weight's grown part: the primitive's change rule for a live update of
    the grown part's size `g` (the random part's `σ` kept) with no input changing (the call `forward` makes, in the shared
    channel) bounds the
    quantity `qg` of the grown part's action on the input (E ms(G x) for a linear op), for the single call with the
    terms it emits (`withEmits`, as `forward` reads it). `GrownBridge.lean` proves it for linear ops from the rule's
    evaluation and an action bound `hid` (plain and routed uses alike; `DeltaHyp` covers plain uses only). Grouped ops,
    routed MoE experts included, have no grown theorem (`withEmits_delta_ke` needs a kind outside `emittingKinds`). -/
def GrownDelta (A : Finset String) (r : String → ℝ) (op : OpInfo) (σ g : Exp) (ctx : Ctx) (qIn : List (ℝ → ℝ))
    (qg : ℝ → ℝ) : Prop :=
  ∀ es : List Exp, List.Forall₂ (fun q e => Upper A r q e) qIn es → ∀ (s : Effects) (ts : List Exp) (s' : Effects),
    (withEmits (delta op es (es.map fun _ => none) (some ⟨some σ, some g, none⟩)
      { ctx with channel := "shared" })).run s = .ok (ts, s') →
    UpperSum A r qg ts

/-- A `withEmits` run is a run of its computation, its terms followed by those it emitted; the checks are kept. -/
theorem withEmits_run {m : RuleM (List Exp)} {s s'' : Effects} {ts : List Exp}
    (h : (withEmits m).run s = .ok (ts, s'')) :
    ∃ ts0 s', m.run s = .ok (ts0, s') ∧ ts = ts0 ++ (s'.emits.drop s.emits.length).map (·.2) ∧
      s''.requires = s'.requires := by
  cases hm : m.run s with
  | error e =>
    simp [withEmits, StateT.run_bind, hm] at h
    all_goals cases h
  | ok v =>
    obtain ⟨ts0, s'⟩ := v
    simp [withEmits, StateT.run_bind, hm] at h
    obtain ⟨rfl, rfl⟩ := h
    exact ⟨ts0, s', rfl, by simp [List.map_drop], rfl⟩

/-- What a forward op needs for the model's `forward`: for a weight without a grown part acting at init
    (`pretrainedShape p = false`), the primitive's per-op hypotheses, or its generated forward rule read through `Reads`
    (`GenFwdHyp`: every activation, a linear init, the coherent contraction); or, for a pretrained weight with a
    random part (a random part, a grown part, no update: `rules.forward` adds the grown part's change terms), the
    primitive's hypotheses at that parameter (the random part's action, quantity `qb`), the delta rule's soundness for
    the grown part's action (`qg`), and the output's second moment bounded by a constant times their sum (the real weight is the random part
    plus the grown part: E ms((W0 + G) x) ≤ 2 (E ms(W0 x) + E ms(G x))). -/
inductive FwdHyp (A : Finset String) (r : String → ℝ) : OpInfo → Option ParamScales → Ctx → List (ℝ → ℝ) →
    (ℝ → ℝ) → Prop
  | prim {op : OpInfo} {p : Option ParamScales} {ctx : Ctx} {qIn : List (ℝ → ℝ)} {qy : ℝ → ℝ}
      (h : FwdHypPrim A r op p ctx qIn qy) (hng : pretrainedShape p = false) : FwdHyp A r op p ctx qIn qy
  | gen {op : OpInfo} {p : Option ParamScales} {ctx : Ctx} {qIn : List (ℝ → ℝ)} {qy : ℝ → ℝ}
      (h : GenFwdHyp A r op p ctx qIn qy) (hng : pretrainedShape p = false) : FwdHyp A r op p ctx qIn qy
  | grown {op : OpInfo} {σ g : Exp} {ctx : Ctx} {qIn : List (ℝ → ℝ)} {qy qb qg : ℝ → ℝ} (hnc : op.kind ≠ "concat")
      (hb : FwdHypPrim A r op (some ⟨some σ, none, some g⟩) ctx qIn qb) (hd : GrownDelta A r op σ g ctx qIn qg)
      (h0 : Nonneg qb ∧ Nonneg qg) (K : ℝ) (hid : ∀ N : ℝ, 1 ≤ N → qy N ≤ K * (qb N + qg N)) :
      FwdHyp A r op (some ⟨some σ, none, some g⟩) ctx qIn qy

end TensorEngine.Rules
