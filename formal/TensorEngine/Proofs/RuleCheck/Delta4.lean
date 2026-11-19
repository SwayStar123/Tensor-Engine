/- Soundness of the model's delta rules, continued: the linear map's shared channel (and the term it emits to the local
   channel), the depth sum (`sum_gains`) and the residual stream. -/
import TensorEngine.Proofs.RuleCheck.BackwardBasic
import TensorEngine.Proofs.RuleCheck.Delta4Basic
import TensorEngine.Proofs.RuleCheck.Forward2Basic
import TensorEngine.Proofs.RuleCheck.GenRules
import TensorEngine.Proofs.RuleCheck.Present
import TensorEngine.Rules.Delta

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 1000000

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

/-- `delta` of a linear op in the shared channel, with aligned updates (claims.ALIGNED_UPDATE_ACTION): the change
    k (dW x + G dx) of y = k W x, W = W0 + G (init part, grown part) and dW the step, has the two terms
    mu + fan_in + factor + x and grown + fan_in + factor + dx (`hsh`: its mean square is ≤ K1 (kk qmu n² qx +
    kk qG n² qdx), n = fan_in); the init part's action k W0 dx is emitted to the local channel with the scale
    sigma + propagation gain + dx + factor (`hloc`: ≤ K2 kk s2 P qdx, P of the propagation gain's scale: the
    claims.TRANSPOSE_REUSE_ACTION / LINEAR_INIT_FORWARD reading, `hpg` the model's gain). A use not under a route
    (`Plain`). -/
theorem delta_linear_shared_aligned_sound (op : OpInfo) (hk : op.kind = "linear") (ctx : Ctx)
    (hst : structureOf op ctx.assumptions = pure "aligned") (rk : Option RankSetting)
    (hrank : rankOf op ctx.assumptions = pure rk) (hch : ctx.channel = "shared") (pg k : Exp)
    (hf : ctx.factor = some k) (hpg : propagationGain (fans op).1 (fans op).2 (shareOf op ctx.assumptions) = pure pg)
    (x σ μ gr d : Exp) (xr : List Exp) (dr : List (Option Exp)) (s : Effects) (ts : List Exp) (s' : Effects)
    (h : (delta op (x :: xr) (some d :: dr) (some ⟨some σ, some μ, some gr⟩) ctx).run s = .ok (ts, s'))
    (qsh qloc qx qdx qmu qG s2 kk n P : ℝ → ℝ) (hx : Upper A r qx x) (hdx : Upper A r qdx d)
    (hmu : Upper A r qmu μ) (hG : Upper A r qG gr) (hs2 : Upper A r s2 σ) (hkk : Upper A r kk k)
    (hP : Upper A r P pg) (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r (fans op).1)
    (h0 : Nonneg qx ∧ Nonneg qdx ∧ Nonneg qmu ∧ Nonneg qG ∧ Nonneg s2 ∧ Nonneg kk ∧ Nonneg P) (K1 K2 : ℝ)
    (hsh : ∀ N : ℝ, 1 ≤ N → qsh N ≤ K1 * (kk N * qmu N * n N ^ 2 * qx N + kk N * qG N * n N ^ 2 * qdx N))
    (hloc : ∀ N : ℝ, 1 ≤ N → qloc N ≤ K2 * (kk N * s2 N * P N * qdx N))
    (hplain : Plain op) :
    UpperSum A r qsh ts ∧ ∃ e, s'.emits = s.emits ++ [("local", e)] ∧ Upper A r qloc e := by
  have hp : op.supportOver = none := hplain
  simp [delta, hk, hst, hrank, hch, hf, hpg, hp, nth, need, ctxFactor, updateGains, ALIGNED_UPDATE_ACTION, Claim.coef, sumOpt,
    keep, emit] at h
  obtain ⟨rfl, rfl⟩ := Prod.mk.inj (ok_pure_inj h)
  obtain ⟨nx, ndx, nmu, nG, ns2, nkk, nP⟩ := h0
  have nn2 : Nonneg (fun N => n N ^ 2) := fun N _ => sq_nonneg _
  have hU1 := upper_mul (upper_mul (upper_mul hkk hmu nkk nmu) (upper_count hn) (nonneg_mul nkk nmu) nn2) hx
    (nonneg_mul (nonneg_mul nkk nmu) nn2) nx
  have hU2 := upper_mul (upper_mul (upper_mul hkk hG nkk nG) (upper_count hn) (nonneg_mul nkk nG) nn2) hdx
    (nonneg_mul (nonneg_mul nkk nG) nn2) ndx
  refine ⟨?_, ⟨_, rfl, ?_⟩⟩
  · have u := upperSum_append (upperSum_single (upper_const_mul hU1 K1 (nonneg_mul (nonneg_mul (nonneg_mul nkk nmu)
      nn2) nx))) (upperSum_single (upper_const_mul hU2 K1 (nonneg_mul (nonneg_mul (nonneg_mul nkk nG) nn2) ndx)))
      (q := qsh) (fun N hN => by
        have a1 := mul_nonneg (mul_nonneg (mul_nonneg (nkk N hN) (nmu N hN)) (sq_nonneg (n N))) (nx N hN)
        have a2 := mul_nonneg (mul_nonneg (mul_nonneg (nkk N hN) (nG N hN)) (sq_nonneg (n N))) (ndx N hN)
        have := hsh N hN
        nlinarith [le_max_left K1 0, le_max_right K1 0])
    exact upperSum_congr u (by simp; constructor <;> ring)
  · have hU := upper_const_mul (upper_mul (upper_mul (upper_mul hkk hs2 nkk ns2) hP (nonneg_mul nkk ns2) nP) hdx
      (nonneg_mul (nonneg_mul nkk ns2) nP) ndx) K2
      (nonneg_mul (nonneg_mul (nonneg_mul nkk ns2) nP) ndx)
    obtain ⟨C, hC⟩ := hU
    refine ⟨C, fun N hN => ?_⟩
    have hle : qloc N ≤ max K2 0 * (kk N * s2 N * P N * qdx N) := by
      have := hloc N hN
      have a := mul_nonneg (mul_nonneg (mul_nonneg (nkk N hN) (ns2 N hN)) (nP N hN)) (ndx N hN)
      nlinarith [le_max_left K2 0, le_max_right K2 0]
    have hv : val A r (((σ.add pg).add d).add k) = val A r (((k.add σ).add pg).add d) := by simp; ring
    rw [hv]
    exact hle.trans (hC N hN)

set_option maxHeartbeats 8000000 in
/-- `delta` of a pre-norm residual (no learned step) in any channel: the stream's change plus the L blocks' branch
    changes, summed over depth with the channel's coherence (`sum_gains`, `hsg`; `hD`: the depth sum has the scale of
    its terms, e.g. from `sumGains_sound`): ms ≤ K (qs + kk D qb). In the grown-map channel with both changes present
    the rule reads the response through the near-identity grown maps (`Gen.residualGrownResponse`: the incoming
    change, its forced response at depth exponent zero and the coherent sum of the per-block actions), whose terms
    have the same scales. This theorem bounds by those terms' scales; it takes the forced response's depth exponent
    from the claim's stated term and does not verify that bound (claims.FORCED_RESPONSE_NEAR_IDENTITY,
    `forced_response_near_identity`). -/
theorem delta_residual_sound (op : OpInfo) (hk : op.kind = "residual") (hn : op.normalized = false) (ctx : Ctx)
    (k d ds : Exp) (hf : ctx.factor = some k) (hd : op.depth = some d) (how : String)
    (hhow : how = opDepthCoherencePolicy op ctx.assumptions ctx.channel)
    (ods : List Exp) (hsg : sumGains d how one = pure ods)
    (x y : Exp) (xr : List Exp) (dx dy : Option Exp) (dr : List (Option Exp)) (s : Effects) (ts : List Exp)
    (s' : Effects) (h : (delta op (x :: y :: xr) (dx :: dy :: dr) none ctx).run s = .ok (ts, s'))
    (qz qs qb kk D : ℝ → ℝ) (hs : OptScale A r qs dx) (hb : OptScale A r qb dy) (hkk : Upper A r kk k)
    (hD : UpperSum A r D ods) (h0 : Nonneg qs ∧ Nonneg qb ∧ Nonneg kk ∧ Nonneg D) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → qz N ≤ K * (qs N + kk N * D N * qb N)) : UpperSum A r qz ts := by
  obtain ⟨ns, nb, nkk, nD⟩ := h0
  -- the stream's change
  have u1 : UpperSum A r (fun N => max K 0 * qs N) dx.toList := by
    cases dx with
    | none => exact upperSum_nil fun N hN => by simp [(hs : ∀ N : ℝ, 1 ≤ N → qs N = 0) N hN]
    | some e => exact upperSum_single (upper_const_mul (hs : Upper A r qs e) K ns)
  -- the branches' changes over depth
  have u2 : UpperSum A r (fun N => max K 0 * (kk N * D N * qb N)) (branchTerms k ods dy) := by
    cases dy with
    | none => exact upperSum_nil fun N hN => by simp [(hb : ∀ N : ℝ, 1 ≤ N → qb N = 0) N hN]
    | some b =>
      have hkb : Upper A r (fun N => max K 0 * (kk N * qb N)) (k.add b) :=
        upper_const_mul (upper_mul hkk (hb : Upper A r qb b) nkk nb) K (nonneg_mul nkk nb)
      have u := upperSum_map_add hD hkb nD (nonneg_const_mul K (nonneg_mul nkk nb)) 1 (q := fun N =>
        max K 0 * (kk N * D N * qb N)) (fun N hN => le_of_eq (by ring))
      exact upperSum_congr u (by simp [branchTerms, List.map_map, Function.comp_def]; intros; ring)
  have hsum : ∀ N : ℝ, 1 ≤ N → qz N ≤ max K 0 * qs N + max K 0 * (kk N * D N * qb N) := fun N hN => by
    have := hid N hN
    have a := mul_nonneg (mul_nonneg (nkk N hN) (nD N hN)) (nb N hN)
    have b := ns N hN
    nlinarith [le_max_left K 0, le_max_right K 0]
  by_cases hg : ctx.channel = "prop_grown" ∧ dx.isSome ∧ dy.isSome
  · -- the grown-map response: the incoming change twice (itself and its forced response), then the branches
    obtain ⟨hc, hsx, hsy⟩ := hg
    obtain ⟨e, rfl⟩ := Option.isSome_iff_exists.mp hsx
    obtain ⟨b, rfl⟩ := Option.isSome_iff_exists.mp hsy
    subst how
    rw [hc] at hsg
    have hts : ts = [e, e.add Exp.one] ++ ods.map fun g => (k.add b).add g := by
      -- the forced response: the claim's term when read coherently, the stated unit otherwise (the same exponent)
      by_cases hal : opDepthCoherencePolicy op ctx.assumptions "prop_grown" = "aligned" <;> (try rw [hal] at hsg) <;>
      simp [delta, hk, hn, hf, hd, hsg, hc, hal, nth, need, ctxFactor, Gen.residualGrownResponse,
        Gen.residualBranchFactor, Claim.exponent, Claim.termValue, FORCED_RESPONSE_NEAR_IDENTITY, requireAll_run] at h <;>
      (try split at h) <;> (try simp [requireAll_run] at h) <;>
      (first | obtain ⟨rfl, -⟩ := h | obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)) <;>
      simp
    subst hts
    have ue : Upper A r (fun N => max K 0 * qs N) e := upper_const_mul (hs : Upper A r qs e) K ns
    have u0 := upperSum_append (upperSum_single ue) (upperSum_single (upper_of_val_eq (f := e.add Exp.one) ue (by simp)))
      (q := fun N => max K 0 * qs N + max K 0 * qs N) (fun N _ => le_refl _)
    have u2' : UpperSum A r (fun N => max K 0 * (kk N * D N * qb N)) (ods.map fun g => (k.add b).add g) :=
      upperSum_congr u2 (by simp [branchTerms, List.map_map, Function.comp_def]; intros; ring)
    refine upperSum_append u0 u2' (fun N hN => ?_)
    have := hsum N hN
    have := mul_nonneg (le_max_right K 0) (ns N hN)
    linarith
  · have hts : ts = dx.toList ++ branchTerms k ods dy := by
      subst how
      cases dx <;> cases dy <;> (try simp at hg) <;>
      simp [delta, hk, hn, hf, hd, hsg, hg, nth, need, ctxFactor, residualFactor, keep, sumOpt,
        Gen.residualBranchFactor] at h <;>
      obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h) <;>
      simp [branchTerms, List.filterMap_map, Function.comp_def, ← List.map_eq_flatMap]
    subst hts
    exact upperSum_append u1 u2 hsum

end TensorEngine.Rules
