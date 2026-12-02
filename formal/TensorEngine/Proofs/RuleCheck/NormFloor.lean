/- Soundness of the model's norm rules on the floor-bound branch (`op.floorBound`: the normalising moment is at or
   below eps), from the claims `norm_floor_output` and `norm_floor_backward` / `centred_norm_floor_backward`. -/
import TensorEngine.Proofs.RuleCheck.Forward3Basic
import TensorEngine.Proofs.RuleCheck.ForwardBasic
import TensorEngine.Proofs.RuleCheck.GenRules
import TensorEngine.Rules.Backward
import TensorEngine.Rules.Forward

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

/-- A claim with the single term a·b is sound: its exponent bounds every q ≤ K · qa · qb. -/
theorem product_claim_sound (hr : ∀ a, 0 ≤ r a) (C : Claim) (na nb : String) (hne : na ≠ nb)
    (hC : C.terms = [[(na, (1 : Rat)), (nb, (1 : Rat))]]) (ea eb : Exp) (s : Effects) (ts : List Exp) (s' : Effects)
    (h : (C.exponent [(na, ea), (nb, eb)]).run s = .ok (ts, s')) (q qa qb : ℝ → ℝ) (ha : Upper A r qa ea)
    (hb : Upper A r qb eb) (h0 : Nonneg qa ∧ Nonneg qb) (K : ℝ) (hid : ∀ N : ℝ, 1 ≤ N → q N ≤ K * (qa N * qb N)) :
    ∃ m, maxList ts = some m ∧ Upper A r q m := by
  let Q : String → ℝ → ℝ := fun nm => if nm = na then qa else qb
  refine exponent_sound_max hr _ (by simp [hC]) _ ts s s' h Q ?_ ?_ q ⟨K, fun N hN => ?_⟩
  · simp only [hC, List.mem_singleton, forall_eq, List.forall_mem_cons, Q]
    simp [hne.symm]
    exact ⟨h0.1, h0.2⟩
  · simp only [hC, List.mem_singleton, forall_eq, Scaled, List.forall_mem_cons, lookupE, Q]
    simp [hne, hne.symm]
    exact ⟨ha, hb⟩
  · simpa [claimSum, termProd, hC, Q, hne.symm] using hid N hN

/-- `forward` of a floor-bound RMS or layer norm with a gain: claims.NORM_FLOOR_OUTPUT, ms(out) ≤ g² ms(x)/eps
    (`qg` bounds the gain's squared entries, `qx` the input's mean square; eps is a constant). -/
theorem forward_norm_floor_sound (hr : ∀ a, 0 ≤ r a) (op : OpInfo) (hk : op.kind = "norm")
    (hfb : op.floorBound = true) (hl : op.normKind ≠ "l2") (x σ : Exp) (rest : List Exp) (μ g : Option Exp)
    (ctx : Ctx) (s : Effects) (ts : List Exp) (s' : Effects)
    (h : (forwardPrim op (x :: rest) (some ⟨some σ, μ, g⟩) ctx).run s = .ok (ts, s'))
    (qy qg qx : ℝ → ℝ) (hg : Upper A r qg σ) (hx : Upper A r qx x) (h0 : Nonneg qg ∧ Nonneg qx) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → qy N ≤ K * (qg N * qx N)) : ∃ m, maxList ts = some m ∧ Upper A r qy m := by
  have heq : (forwardPrim op (x :: rest) (some ⟨some σ, μ, g⟩) ctx).run s
      = (NORM_FLOOR_OUTPUT.exponent [("gain", σ), ("x", x)]).run s := by
    simp [forwardPrim, hk, hfb, hl, Gen.normFloorOutput, Gen.normL2Length, l2Shift, need, nth, evalArgs, claimTerms,
      combinations, oneTerm]
  rw [heq] at h
  exact product_claim_sound hr _ "gain" "x" (by decide) (by simp [NORM_FLOOR_OUTPUT]) σ x s ts s' h qy qg qx hg hx
    h0 K hid

/-- `backward` of a floor-bound RMS or L2 norm: claims.NORM_FLOOR_BACKWARD, ms(vjp) ≤ g² ms(u)/eps, with no
    dependence on the input's scale (`qg` bounds the output gradient's mean square, `qw` the gain's squared
    entries). -/
theorem backward_norm_floor_sound (hr : ∀ a, 0 ≤ r a) (op : OpInfo) (hk : op.kind = "norm")
    (hfb : op.floorBound = true) (hll : op.normKind ≠ "layer") (x : Exp) (xr : List Exp) (g σ : Exp)
    (μ gr : Option Exp) (factor : Option Exp) (a : Assumptions) (s : Effects) (out : List (Option Exp)) (s' : Effects)
    (h : (backward op (x :: xr) g (some ⟨some σ, μ, gr⟩) factor a).run s = .ok (out, s'))
    (qgx qg qw : ℝ → ℝ) (hg : Upper A r qg g) (hw : Upper A r qw σ) (h0 : Nonneg qg ∧ Nonneg qw) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → qgx N ≤ K * (qg N * qw N)) : ∃ m, out = [some m] ∧ Upper A r qgx m := by
  have heq : (backward op (x :: xr) g (some ⟨some σ, μ, gr⟩) factor a).run s
      = ((fun ts => [maxList ts]) <$> NORM_FLOOR_BACKWARD.exponent [("g", g), ("gain", σ)]).run s := by
    simp [backward, hk, hfb, hll, nth, need]
  rw [heq] at h
  obtain ⟨ts, h1, rfl⟩ := run_map_ok _ _ _ _ _ h
  obtain ⟨m, hm, hU⟩ := product_claim_sound hr _ "g" "gain" (by decide) (by simp [NORM_FLOOR_BACKWARD]) g σ s ts s'
    h1 qgx qg qw hg hw h0 K hid
  exact ⟨m, by rw [hm], hU⟩

/-- `backward` of a floor-bound layer norm: claims.CENTRED_NORM_FLOOR_BACKWARD, the same bound in the centred
    output gradient (whose mean square is at most the gradient's). -/
theorem backward_norm_floor_centred_sound (hr : ∀ a, 0 ≤ r a) (op : OpInfo) (hk : op.kind = "norm")
    (hfb : op.floorBound = true) (hl : op.normKind = "layer") (x : Exp) (xr : List Exp) (g σ : Exp)
    (μ gr : Option Exp) (factor : Option Exp) (a : Assumptions) (s : Effects) (out : List (Option Exp)) (s' : Effects)
    (h : (backward op (x :: xr) g (some ⟨some σ, μ, gr⟩) factor a).run s = .ok (out, s'))
    (qgx qg qw : ℝ → ℝ) (hg : Upper A r qg g) (hw : Upper A r qw σ) (h0 : Nonneg qg ∧ Nonneg qw) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → qgx N ≤ K * (qg N * qw N)) : ∃ m, out = [some m] ∧ Upper A r qgx m := by
  have heq : (backward op (x :: xr) g (some ⟨some σ, μ, gr⟩) factor a).run s
      = ((fun ts => [maxList ts]) <$> CENTRED_NORM_FLOOR_BACKWARD.exponent [("g", g), ("gain", σ)]).run s := by
    simp [backward, hk, hfb, hl, nth, need]
  rw [heq] at h
  obtain ⟨ts, h1, rfl⟩ := run_map_ok _ _ _ _ _ h
  obtain ⟨m, hm, hU⟩ := product_claim_sound hr _ "g" "gain" (by decide) (by simp [CENTRED_NORM_FLOOR_BACKWARD]) g σ
    s ts s' h1 qgx qg qw hg hw h0 K hid
  exact ⟨m, by rw [hm], hU⟩

end TensorEngine.Rules
