/- Soundness of the model's delta rules, continued: the norm (relative change, saturating) and the linear map's
   shared channel. -/
import TensorEngine.Proofs.RuleCheck.Delta2Basic
import TensorEngine.Proofs.RuleCheck.DeltaBasic
import TensorEngine.Proofs.RuleCheck.Forward2Basic
import TensorEngine.Proofs.RuleCheck.GenRulesDelta

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

/-- `delta` of an RMS norm with a gain, for a present input change: the rule's term is the relative change
    gain + dx - x when it is below the saturated bound `gain` on every axis, else `gain` (a rotation saturates); plus
    the gain's own step mu. The quantities: qrel the output change from the input change, with qrel · qx ≤ K1 qg qdx
    (g |dx| / |x|: the relative change, which needs a LOWER bound on the input, `hx`, the exact scale `ctx.exact`) and
    qrel ≤ K2 qg (saturation); qmu the gain step's contribution. Both branches are sound for every ray. -/
theorem delta_norm_rms_sound (hr : ∀ a, 0 ≤ r a) (op : OpInfo) (hk : op.kind = "norm") (hfb : op.floorBound = false)
    (hzg : op.zeroGain = false)
    (hl : op.normKind ≠ "l2") (x : Exp) (xr : List Exp) (d : Exp) (dr : List (Option Exp)) (σ : Exp) (mu gr : Option Exp) (ctx : Ctx)
    (xe : Exp) (hxe : ctx.exact = some xe) (s : Effects) (ts : List Exp) (s' : Effects)
    (h : (delta op (x :: xr) (some d :: dr) (some ⟨some σ, mu, gr⟩) ctx).run s = .ok (ts, s'))
    (qdy qrel qmu qg qdx qx : ℝ → ℝ) (hg : Upper A r qg σ) (hdx : Upper A r qdx d) (hx : Lower A r qx xe)
    (hmu : OptScale A r qmu mu) (h0 : Nonneg qg ∧ Nonneg qdx ∧ Nonneg qrel ∧ Nonneg qmu) (K1 K2 : ℝ)
    (hrel1 : ∀ N : ℝ, 1 ≤ N → qrel N * qx N ≤ K1 * (qg N * qdx N)) (hrel2 : ∀ N : ℝ, 1 ≤ N → qrel N ≤ K2 * qg N)
    (hid : ∀ N : ℝ, 1 ≤ N → qdy N ≤ qrel N + qmu N) : UpperSum A r qdy ts := by
  rw [delta_norm_rms op hk hfb hzg hl x xr d dr σ mu gr ctx xe hxe] at h
  obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
  -- the change term: either branch of the rule
  have hrel : Upper A r qrel (if ((((one.add σ).add one).add d).sub xe).le ((one.add σ).add one) = true
      then ((((one.add σ).add one).add d).sub xe) else ((one.add σ).add one)) := by
    split_ifs
    · exact upper_relative hg hdx hx ⟨h0.1, h0.2.1, h0.2.2.1⟩ K1 hrel1
    · exact upper_of_val_eq (upper_of_single hg K2 hrel2 h0.1) (by simp)
  generalize (if ((((one.add σ).add one).add d).sub xe).le ((one.add σ).add one) = true
      then ((((one.add σ).add one).add d).sub xe) else ((one.add σ).add one)) = ch at hrel
  cases mu with
  | none =>
    obtain ⟨C, hC⟩ := hrel
    refine ⟨C, fun N hN => ?_⟩
    have := hmu N hN
    simp only [Option.toList_none, Option.toList_some, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil,
      add_zero]
    linarith [hid N hN, hC N hN]
  | some m =>
    have hm : Upper A r qmu m := hmu
    obtain ⟨C1, hC10, hC1⟩ := upper_nonneg_const hrel
    obtain ⟨C2, hC20, hC2⟩ := upper_nonneg_const hm
    refine ⟨C1 + C2, fun N hN => ?_⟩
    have hN0 : 0 < N := by linarith
    have p1 := Real.rpow_nonneg hN0.le (2 * val A r ch)
    have p2 := Real.rpow_nonneg hN0.le (2 * val A r m)
    simp only [Option.toList_none, Option.toList_some, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil,
      add_zero]
    nlinarith [hid N hN, hC1 N hN, hC2 N hN]

end TensorEngine.Rules
