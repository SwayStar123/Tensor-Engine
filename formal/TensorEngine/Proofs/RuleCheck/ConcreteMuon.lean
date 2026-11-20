/- The engine's derived exponents are upper bounds for the 2-hidden-layer ReLU MLP trained with Muon
   (`Rules/ExamplesMore.lean`: `MlpMuon.ops`, plain Muon, and `MlpMuon.opsRank`, Muon with every matrix's update rank
   capped by the positions per step; the differential test checks both are solve's networks). As in Concrete.lean the
   evaluator's output is computed by the kernel and every model side condition by computation; in addition the
   orthogonalized ("flat") update's gain is not taken as a computed list: it is derived from the sizes
   (`updateGains_flat_sound_sizes`: the update's rank is min(fan_in, fan_out), the cap R a count), so the per-op
   hypothesis on the matrices states claims.FLAT_UPDATE_ACTION on the real update (`LinearFlatClaims`). -/
import TensorEngine.Proofs.RuleCheck.ConcreteModel
import TensorEngine.Proofs.RuleCheck.Lower2
import TensorEngine.Rules.ExamplesMore

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 4000000

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

/-- A linear op y = k W x with a Gaussian init (variance s2 ~ σ) and an orthogonalized step (Muon) of size μ, as
    `LinearInitClaims` except for the update's gain: the real square RMS-to-RMS gain Gq of the update's direction
    (unit entries) satisfies claims.FLAT_UPDATE_ACTION, Gq ≤ Kg (n²/rank + n²/R) with n = fan_in, the rank
    min(fan_in, fan_out) and, if the update's rank is capped (`rk = some R`), the cap R. -/
def LinearFlatClaims (A : Finset String) (r : String → ℝ) (qx qy : ChangeQ) (σ μ gr k fi fo pg : Exp)
    (rk : Option Exp) : Prop :=
  ∃ (s2 kk n nout rq Rq qmu qG P Gq : ℝ → ℝ) (K Kg : ℝ),
    Upper A r s2 σ ∧ Upper A r kk k ∧ (∀ N : ℝ, 1 ≤ N → n N = N ^ val A r fi) ∧
    (∀ N : ℝ, 1 ≤ N → nout N = N ^ val A r fo) ∧ (∀ N : ℝ, 1 ≤ N → rq N = min (n N) (nout N)) ∧
    (∀ N : ℝ, 1 ≤ N → Rq N = match rk with
      | some R => N ^ val A r R
      | none => 1) ∧
    Upper A r qmu μ ∧ Upper A r qG gr ∧ Upper A r P pg ∧
    (∀ N : ℝ, 1 ≤ N → Gq N ≤ Kg * (n N ^ 2 / rq N + (if rk.isSome then n N ^ 2 / Rq N else 0))) ∧
    (Nonneg s2 ∧ Nonneg kk ∧ Nonneg qmu ∧ Nonneg qG ∧ Nonneg P ∧ Nonneg Gq) ∧
    (Nonneg qx.1 ∧ ∀ c, Nonneg (chq qx c)) ∧ (∀ c, Nonneg (chq qy c)) ∧
    (∀ N : ℝ, 1 ≤ N → qy.1 N = kk N * s2 N * (n N * qx.1 N)) ∧
    (∀ N : ℝ, 1 ≤ N → qy.2.1 N ≤ K * (Gq N * (kk N * qmu N * qx.1 N) + Gq N * (kk N * qG N * qx.2.1 N))) ∧
    (∀ N : ℝ, 1 ≤ N → qy.2.2.1 N ≤ K * (kk N * s2 N * P N * qx.2.2.1 N + Gq N * (kk N * qG N * qx.2.2.1 N)
      + kk N * s2 N * P N * qx.2.1 N)) ∧
    (∀ N : ℝ, 1 ≤ N → qy.2.2.2.1 N ≤ K * (kk N * s2 N * P N * (qx.2.2.2.1 N + qx.2.2.2.2 N))) ∧
    (∀ N : ℝ, 1 ≤ N → qy.2.2.2.2 N ≤ K * (Gq N * (kk N * qG N * (qx.2.2.2.1 N + qx.2.2.2.2 N))))

/-- The flat claims give the generic linear claims, the update gains `gs` being the model's (computed). -/
theorem linearInitClaims_of_flat (hr : ∀ a, 0 ≤ r a) {qx qy : ChangeQ} {σ μ gr k fi fo pg pos : Exp}
    {rk : Option Exp} {gs : List Exp} (hrun : (updateGains fi fo "flat" pos (rk.map .cap)).run {} = .ok (gs, {}))
    (hc : LinearFlatClaims A r qx qy σ μ gr k fi fo pg rk) : LinearInitClaims A r qx qy σ μ gr k fi pg gs := by
  obtain ⟨s2, kk, n, nout, rq, Rq, qmu, qG, P, Gq, K, Kg, hs2, hkk, hn, hout, hrq, hR, hmu, hG, hP, hGq, h0, hx0,
    hy0, hF, hS, hL, hPr, hGr⟩ := hc
  exact ⟨s2, kk, n, qmu, qG, P, Gq, K, hs2, hkk, hn, hmu, hG, hP,
    updateGains_flat_sound_sizes hr fi fo pos rk gs {} {} hrun Gq n nout rq Rq hn hout hrq
      (fun N hN => by have := hR N hN; cases rk <;> exact this) Kg hGq,
    h0, hx0, hy0, hF, hS, hL, hPr, hGr⟩

/-! ### the network, for either rank cap -/

/-- The side conditions of the model at the three matrices of `MlpMuon.net rk muH` (their update gains `gs0`, `gsH`,
    `gs6` and propagation gains), each decided by computation for a given cap. -/
def MlpMuon.Side (rk : Option Exp) (gs0 gsH gs6 : List Exp) : Prop :=
  (updateGains one (Ex.width 1) "flat" one (rk.map .cap)).run {} = .ok (gs0, {}) ∧
  (updateGains (Ex.width 1) (Ex.width 1) "flat" one (rk.map .cap)).run {} = .ok (gsH, {}) ∧
  (updateGains (Ex.width 1) one "flat" one (rk.map .cap)).run {} = .ok (gs6, {}) ∧
  propagationGain one (Ex.width 1) (some Exp.one) = pure one ∧
  propagationGain (Ex.width 1) (Ex.width 1) (some Exp.one)
    = pure (Ex.width (1/2)) ∧
  propagationGain (Ex.width 1) one (some Exp.one) = pure (Ex.width 1)

theorem MlpMuon.rankOf_net (rk : Option Exp) (name : String) (hn : name = "W_in" ∨ name = "W_h1" ∨ name = "W_out")
    (op : OpInfo) (hop : op.paramName = some name) (hsel : op.selects = false) :
    rankOf op (Ex.assume "flat" MlpMuon.structures (MlpMuon.ranks rk)) = pure (rk.map .cap) := by
  unfold rankOf
  rw [hop, hsel]
  rcases hn with rfl | rfl | rfl <;> cases rk <;> rfl

theorem MlpMuon.len (rk : Option Exp) (muH : Exp) : (MlpMuon.net rk muH).length = 8 := rfl

/-- **The derived exponents bound the real quantities for the MLP with Muon, any rank cap** (`MlpMuon.net rk muH`):
    given that the evaluator computes `Mlp2.vals` (`hev`) and the model's side conditions (`hside`), and only the
    claims on the real quantities at each op (`LinearFlatClaims` for the matrices: init identity, scales, the
    orthogonalized update's gain with the cap `rk`, change bounds; the zero-initialised biases' and the ReLUs'
    bounds) and the input's scale. -/
theorem mlpMuon_net_bounds (hr : ∀ a, 0 ≤ r a) (q : Nat → ChangeQ) (rk : Option Exp) (muH : Exp)
    (gs0 gsH gs6 : List Exp)
    (hev : evaluateStreams true (MlpMuon.net rk muH) (inputVals 1) MAX_STREAM_ITERATIONS [] 0
      = some (Mlp2.vals, [], true, 1))
    (hside : MlpMuon.Side rk gs0 gsH gs6)
    (hx : ChangeR A r (q 0) (one, none, none, none, none))
    (hW_in : LinearFlatClaims A r (q 0) (q 1) one one one one one (Ex.width 1) one rk)
    (hb_in : BiasZeroClaims A r (q 1) (q 2) one one)
    (hh0 : ReluClaims A r (q 2) (q 3))
    (hW_h1 : LinearFlatClaims A r (q 3) (q 4) (Ex.width (-1/2)) muH muH one (Ex.width 1) (Ex.width 1)
      (Ex.width (1/2)) rk)
    (hb_h1 : BiasZeroClaims A r (q 4) (q 5) one one)
    (hh1 : ReluClaims A r (q 5) (q 6))
    (hW_out : LinearFlatClaims A r (q 6) (q 7) (Ex.width (-1)) (Ex.width (-1)) (Ex.width (-1)) one
      (Ex.width 1) one (Ex.width 1) rk)
    (hb_out : BiasZeroClaims A r (q 7) (q 8) one one) :
    ∀ i (hi : i < Mlp2.vals.length), ChangeR A r (q i) Mlp2.vals[i] := by
  obtain ⟨hg0, hgH, hg6, hp0, hpH, hp6⟩ := hside
  refine (evaluate_sound hr q (MlpMuon.net rk muH) 1 Mlp2.vals [] 1 hev (fun i hi => by
    have hi0 : i = 0 := by omega
    subst hi0
    exact hx) fun j hj => ?_).1
  rw [MlpMuon.len] at hj
  match j, hj with
  | 0, _ =>
    exact nodeHyp_linearInit (op := ((MlpMuon.net rk muH)[0]'(by rw [MlpMuon.len]; omega)).op)
      (ctx := ((MlpMuon.net rk muH)[0]'(by rw [MlpMuon.len]; omega)).ctx) rfl rfl rfl rfl
      (MlpMuon.rankOf_net rk "W_in" (Or.inl rfl) _ rfl rfl)
      (by
        rewrite [linearUpdateGains_of_unrouted]
        · exact eq_pure_of_run (pureLike_updateGains _ _ _ _ _) hg0
        · rfl)
      (propagationGain_all (by rfl) (by rfl) hp0)
      (linearInitClaims_of_flat hr hg0 hW_in) rfl
  | 1, _ =>
    exact nodeHyp_biasZero (op := ((MlpMuon.net rk muH)[1]'(by rw [MlpMuon.len]; omega)).op)
      (ctx := ((MlpMuon.net rk muH)[1]'(by rw [MlpMuon.len]; omega)).ctx) rfl hb_in
  | 2, _ =>
    exact nodeHyp_relu (op := ((MlpMuon.net rk muH)[2]'(by rw [MlpMuon.len]; omega)).op) (p := none)
      (ctx := ((MlpMuon.net rk muH)[2]'(by rw [MlpMuon.len]; omega)).ctx) rfl rfl hh0
  | 3, _ =>
    exact nodeHyp_linearInit (op := ((MlpMuon.net rk muH)[3]'(by rw [MlpMuon.len]; omega)).op)
      (ctx := ((MlpMuon.net rk muH)[3]'(by rw [MlpMuon.len]; omega)).ctx) rfl rfl rfl rfl
      (MlpMuon.rankOf_net rk "W_h1" (Or.inr (Or.inl rfl)) _ rfl rfl)
      (by
        rewrite [linearUpdateGains_of_unrouted]
        · exact eq_pure_of_run (pureLike_updateGains _ _ _ _ _) hgH
        · rfl)
      (propagationGain_all (by rfl) (by rfl) hpH) (linearInitClaims_of_flat hr hgH hW_h1) rfl
  | 4, _ =>
    exact nodeHyp_biasZero (op := ((MlpMuon.net rk muH)[4]'(by rw [MlpMuon.len]; omega)).op)
      (ctx := ((MlpMuon.net rk muH)[4]'(by rw [MlpMuon.len]; omega)).ctx) rfl hb_h1
  | 5, _ =>
    exact nodeHyp_relu (op := ((MlpMuon.net rk muH)[5]'(by rw [MlpMuon.len]; omega)).op) (p := none)
      (ctx := ((MlpMuon.net rk muH)[5]'(by rw [MlpMuon.len]; omega)).ctx) rfl rfl hh1
  | 6, _ =>
    exact nodeHyp_linearInit (op := ((MlpMuon.net rk muH)[6]'(by rw [MlpMuon.len]; omega)).op)
      (ctx := ((MlpMuon.net rk muH)[6]'(by rw [MlpMuon.len]; omega)).ctx) rfl rfl rfl rfl
      (MlpMuon.rankOf_net rk "W_out" (Or.inr (Or.inr rfl)) _ rfl rfl)
      (by
        rewrite [linearUpdateGains_of_unrouted]
        · exact eq_pure_of_run (pureLike_updateGains _ _ _ _ _) hg6
        · rfl)
      (propagationGain_all (by rfl) (by rfl) hp6) (linearInitClaims_of_flat hr hg6 hW_out) rfl
  | 7, _ =>
    exact nodeHyp_biasZero (op := ((MlpMuon.net rk muH)[7]'(by rw [MlpMuon.len]; omega)).op)
      (ctx := ((MlpMuon.net rk muH)[7]'(by rw [MlpMuon.len]; omega)).ctx) rfl hb_out
  | n + 8, h => exact absurd h (by omega)

/-! ### the two derived networks -/

/-- Muon: the same exponents as Adam's network (`Mlp2.vals`): every hidden activation Θ(1) with Θ(1) changes, the
    output width^-1/2 at init with an O(1) change. -/
theorem MlpMuon.evaluate_eq :
    evaluateStreams true MlpMuon.ops (inputVals 1) MAX_STREAM_ITERATIONS [] 0 = some (Mlp2.vals, [], true, 1) := by
  decide +kernel

theorem MlpMuon.evaluates : EvaluatesTo 1 MlpMuon.ops Mlp2.vals :=
  evaluatesTo_of_run (S := []) (k := 1) (by decide +kernel)

/-- Rank-capped Muon: the same exponents (the hidden matrix's smaller step compensating the capped rank). -/
theorem MlpMuon.evaluate_eq_rank :
    evaluateStreams true MlpMuon.opsRank (inputVals 1) MAX_STREAM_ITERATIONS [] 0
      = some (Mlp2.vals, [], true, 1) := by
  decide +kernel

theorem MlpMuon.side : MlpMuon.Side none [one] [Ex.width (1/2)] [Ex.width 1] :=
  ⟨by decide +kernel, by decide +kernel, by decide +kernel,
    eq_pure_of_run (pureLike_propagationGain _ _ _) (by decide +kernel),
    eq_pure_of_run (pureLike_propagationGain _ _ _) (by decide +kernel),
    eq_pure_of_run (pureLike_propagationGain _ _ _) (by decide +kernel)⟩

theorem MlpMuon.side_rank : MlpMuon.Side (some (Ex.positions 1)) [one]
    [Ex.width (1/2), [("positions", -1/2), ("width", 1)]] [Ex.width 1] :=
  ⟨by decide +kernel, by decide +kernel, by decide +kernel,
    eq_pure_of_run (pureLike_propagationGain _ _ _) (by decide +kernel),
    eq_pure_of_run (pureLike_propagationGain _ _ _) (by decide +kernel),
    eq_pure_of_run (pureLike_propagationGain _ _ _) (by decide +kernel)⟩

/-- **The engine's derived scales are upper bounds for the 2-hidden-layer ReLU MLP trained with Muon**
    (`MlpMuon.ops`, solve's network by the differential test): every tensor's second moment at init and mean-square
    change per step in each channel is at most a width-independent constant times width^(2 e) for the exponent e the
    engine derives (`Mlp2.vals`). Given only the claims on the real quantities at each op: the matrices' Gaussian init
    identity, init / step / grown scales (W_in: 1, 1; W_h1: width^-1/2, width^-1/2; W_out: width^-1, width^-1), the
    orthogonalized update's gain (claims.FLAT_UPDATE_ACTION with rank min(fan_in, fan_out), no cap) and the change
    bounds per channel (`LinearFlatClaims`); the zero-initialised biases' and the ReLUs' bounds; the input's scale. -/
theorem mlp2_relu_muon_bounds (hr : ∀ a, 0 ≤ r a) (q : Nat → ChangeQ)
    (hx : ChangeR A r (q 0) (one, none, none, none, none))
    (hW_in : LinearFlatClaims A r (q 0) (q 1) one one one one one (Ex.width 1) one none)
    (hb_in : BiasZeroClaims A r (q 1) (q 2) one one)
    (hh0 : ReluClaims A r (q 2) (q 3))
    (hW_h1 : LinearFlatClaims A r (q 3) (q 4) (Ex.width (-1/2)) (Ex.width (-1/2))
      (Ex.width (-1/2)) one (Ex.width 1) (Ex.width 1) (Ex.width (1/2)) none)
    (hb_h1 : BiasZeroClaims A r (q 4) (q 5) one one)
    (hh1 : ReluClaims A r (q 5) (q 6))
    (hW_out : LinearFlatClaims A r (q 6) (q 7) (Ex.width (-1)) (Ex.width (-1)) (Ex.width (-1)) one
      (Ex.width 1) one (Ex.width 1) none)
    (hb_out : BiasZeroClaims A r (q 7) (q 8) one one) :
    ∀ i (hi : i < Mlp2.vals.length), ChangeR A r (q i) Mlp2.vals[i] :=
  mlpMuon_net_bounds hr q none _ _ _ _ MlpMuon.evaluate_eq MlpMuon.side hx hW_in hb_in hh0 hW_h1 hb_h1 hh1 hW_out
    hb_out

/-- **The same for rank-capped Muon** (`MlpMuon.opsRank`: each matrix's update rank at most R = the positions per
    step, `update_ranks`; solve's network by the differential test): the same derived exponents (`Mlp2.vals`) bound
    the real quantities along every ray of (width, positions), given the same claims except that the hidden matrix's
    step and grown part are width^-1 and claims.FLAT_UPDATE_ACTION is stated with the cap
    (Gq ≤ Kg (n²/min(n_in, n_out) + n²/R), R = positions). -/
theorem mlp2_relu_muon_rank_bounds (hr : ∀ a, 0 ≤ r a) (q : Nat → ChangeQ)
    (hx : ChangeR A r (q 0) (one, none, none, none, none))
    (hW_in : LinearFlatClaims A r (q 0) (q 1) one one one one one (Ex.width 1) one (some (Ex.positions 1)))
    (hb_in : BiasZeroClaims A r (q 1) (q 2) one one)
    (hh0 : ReluClaims A r (q 2) (q 3))
    (hW_h1 : LinearFlatClaims A r (q 3) (q 4) (Ex.width (-1/2)) (Ex.width (-1)) (Ex.width (-1)) one
      (Ex.width 1) (Ex.width 1) (Ex.width (1/2)) (some (Ex.positions 1)))
    (hb_h1 : BiasZeroClaims A r (q 4) (q 5) one one)
    (hh1 : ReluClaims A r (q 5) (q 6))
    (hW_out : LinearFlatClaims A r (q 6) (q 7) (Ex.width (-1)) (Ex.width (-1)) (Ex.width (-1)) one
      (Ex.width 1) one (Ex.width 1) (some (Ex.positions 1)))
    (hb_out : BiasZeroClaims A r (q 7) (q 8) one one) :
    ∀ i (hi : i < Mlp2.vals.length), ChangeR A r (q i) Mlp2.vals[i] :=
  mlpMuon_net_bounds hr q _ _ _ _ _ MlpMuon.evaluate_eq_rank MlpMuon.side_rank hx hW_in hb_in hh0 hW_h1 hb_h1 hh1
    hW_out hb_out

end TensorEngine.Rules
