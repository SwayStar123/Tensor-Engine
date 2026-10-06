/- Soundness of the model's delta rules, continued: the linear map's shared channel (and the term it emits to the local
   channel), the depth sum (`sum_gains`) and the residual stream. -/
import TensorEngine.Proofs.RuleCheck.Delta3
import TensorEngine.Proofs.RuleCheck.Backward

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 1000000

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

theorem upper_mul {q1 q2 : ℝ → ℝ} {e1 e2 : Exp} (h1 : Upper A r q1 e1) (h2 : Upper A r q2 e2) (n1 : Nonneg q1)
    (n2 : Nonneg q2) : Upper A r (fun N => q1 N * q2 N) (e1.add e2) :=
  upper_of_le_mul h1 h2 n1 n2 1 (fun N _ => by simp)

theorem upper_const_mul {q : ℝ → ℝ} {e : Exp} (h : Upper A r q e) (c : ℝ) (n : Nonneg q) :
    Upper A r (fun N => max c 0 * q N) e := by
  obtain ⟨C, hC0, hC⟩ := upper_nonneg_const h
  exact ⟨max c 0 * C, fun N hN => by
    have := mul_le_mul_of_nonneg_left (hC N hN) (le_max_right c 0); simpa [mul_assoc] using this⟩

theorem nonneg_mul {q1 q2 : ℝ → ℝ} (n1 : Nonneg q1) (n2 : Nonneg q2) : Nonneg (fun N => q1 N * q2 N) :=
  fun N hN => mul_nonneg (n1 N hN) (n2 N hN)

theorem nonneg_const_mul {q : ℝ → ℝ} (c : ℝ) (n : Nonneg q) : Nonneg (fun N => max c 0 * q N) :=
  fun N hN => mul_nonneg (le_max_right c 0) (n N hN)

/-- Terms with the same real exponents bound alike. -/
theorem upperSum_congr {q : ℝ → ℝ} {ts ts' : List Exp} (h : UpperSum A r q ts)
    (hv : ts.map (val A r) = ts'.map (val A r)) : UpperSum A r q ts' := by
  obtain ⟨C, hC⟩ := h
  refine ⟨C, fun N hN => ?_⟩
  have : (ts'.map fun t => N ^ (2 * val A r t)) = (ts.map fun t => N ^ (2 * val A r t)) := by
    have h1 : (ts.map fun t => N ^ (2 * val A r t)) = (ts.map (val A r)).map (fun v => N ^ (2 * v)) := by
      simp [List.map_map, Function.comp_def]
    have h2 : (ts'.map fun t => N ^ (2 * val A r t)) = (ts'.map (val A r)).map (fun v => N ^ (2 * v)) := by
      simp [List.map_map, Function.comp_def]
    rw [h1, h2, hv]
  rw [this]; exact hC N hN

/-- `delta` of a linear op in the shared channel, with aligned updates (claims.ALIGNED_UPDATE_ACTION): the change
    k (dW x + G dx) of y = k W x, W = W0 + G (init part, grown part) and dW the step, has the two terms
    mu + fan_in + factor + x and grown + fan_in + factor + dx (`hsh`: its mean square is ≤ K1 (kk qmu n² qx +
    kk qG n² qdx), n = fan_in); the init part's action k W0 dx is emitted to the local channel with the scale
    sigma + propagation gain + dx + factor (`hloc`: ≤ K2 kk s2 P qdx, P of the propagation gain's scale: the
    claims.TRANSPOSE_REUSE_ACTION / LINEAR_INIT_FORWARD reading, `hpg` the model's gain). -/
theorem delta_linear_shared_aligned_sound (op : OpInfo) (hk : op.kind = "linear") (ctx : Ctx)
    (hst : structureOf op ctx.assumptions = pure "aligned") (rk : Option Exp)
    (hrank : rankOf op ctx.assumptions = pure rk) (hch : ctx.channel = "shared") (pg k : Exp)
    (hf : ctx.factor = some k) (hpg : propagationGain (fans op).1 (fans op).2 (shareOf op ctx.assumptions) = pure pg)
    (x σ μ gr d : Exp) (xr : List Exp) (dr : List (Option Exp)) (s : Effects) (ts : List Exp) (s' : Effects)
    (h : (delta op (x :: xr) (some d :: dr) (some ⟨some σ, some μ, some gr⟩) ctx).run s = .ok (ts, s'))
    (qsh qloc qx qdx qmu qG s2 kk n P : ℝ → ℝ) (hx : Upper A r qx x) (hdx : Upper A r qdx d)
    (hmu : Upper A r qmu μ) (hG : Upper A r qG gr) (hs2 : Upper A r s2 σ) (hkk : Upper A r kk k)
    (hP : Upper A r P pg) (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r (fans op).1)
    (h0 : Nonneg qx ∧ Nonneg qdx ∧ Nonneg qmu ∧ Nonneg qG ∧ Nonneg s2 ∧ Nonneg kk ∧ Nonneg P) (K1 K2 : ℝ)
    (hsh : ∀ N : ℝ, 1 ≤ N → qsh N ≤ K1 * (kk N * qmu N * n N ^ 2 * qx N + kk N * qG N * n N ^ 2 * qdx N))
    (hloc : ∀ N : ℝ, 1 ≤ N → qloc N ≤ K2 * (kk N * s2 N * P N * qdx N)) :
    UpperSum A r qsh ts ∧ ∃ e, s'.emits = s.emits ++ [("local", e)] ∧ Upper A r qloc e := by
  simp [delta, hk, hst, hrank, hch, hf, hpg, nth, need, ctxFactor, updateGains, ALIGNED_UPDATE_ACTION, Claim.coef, sumOpt,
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

/-- `sum_gains` (claims.EQUICORRELATED_SUM): K = N^size unit terms with correlation c = 1/K_eff sum to
    E[(Σ)²] ≤ K' (K²/K_eff + K) (`hid`; K_eff = N^eff the model's effective count, `heff`); the pruned terms bound it. -/
theorem sumGains_sound (hr : ∀ a, 0 ≤ r a) (size eff dil : Exp) (how : String)
    (heff : effectiveCount size how dil = pure eff) (s : Effects) (ts : List Exp) (s' : Effects)
    (h : (sumGains size how dil).run s = .ok (ts, s')) (D L Ke : ℝ → ℝ)
    (hL : ∀ N : ℝ, 1 ≤ N → L N = N ^ val A r size) (hKe : ∀ N : ℝ, 1 ≤ N → Ke N = N ^ val A r eff) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → D N ≤ K * (L N ^ 2 / Ke N + L N)) : UpperSum A r D ts := by
  have heq : (sumGains size how dil).run s
      = (prune <$> EQUICORRELATED_SUM.exponent [("size", size), ("effective", eff)]).run s := by
    simp [sumGains, heff]
  rw [heq] at h
  obtain ⟨ts0, h0', rfl⟩ := run_map_ok _ _ _ _ _ h
  let Q : String → ℝ → ℝ := fun nm => if nm = "size" then (fun N => L N ^ 2) else (fun N => Ke N ^ 2)
  refine upperSum_prune hr (exponent_sound _ _ ts0 s s' h0' Q ?_ ?_ D ⟨K, fun N hN => (hid N hN).trans_eq ?_⟩)
  · intro _ _ p _ N _; simp only [Q]; split_ifs <;> exact sq_nonneg _
  · simp only [EQUICORRELATED_SUM, List.mem_cons, List.mem_singleton, List.not_mem_nil, or_false, forall_eq_or_imp,
      forall_eq, Scaled, List.forall_mem_cons, lookupE, Q]
    simp
    exact ⟨⟨upper_count hL, fun _ => lower_count hKe⟩, upper_count hL⟩
  · have hL0 : 0 ≤ L N := by rw [hL N hN]; exact Real.rpow_nonneg (by linarith) _
    have hK0 : 0 < Ke N := by rw [hKe N hN]; exact Real.rpow_pos_of_pos (by linarith) _
    have hA : (Ke N ^ 2) ^ (-1 / 2 : ℝ) = (Ke N)⁻¹ := by
      rw [← Real.rpow_natCast, ← Real.rpow_mul hK0.le]; norm_num; exact Real.rpow_neg_one _
    have hB : (L N ^ 2) ^ (2⁻¹ : ℝ) = L N := by
      rw [← Real.rpow_natCast, ← Real.rpow_mul hL0]; norm_num
    congr 1
    simp [claimSum, termProd, EQUICORRELATED_SUM, Q]
    rw [hA, hB]
    ring

/-- The branch terms of the residual's delta: factor + depth gain + branch change, one per depth-sum term. -/
def branchTerms (k : Exp) (ods : List Exp) : Option Exp → List Exp
  | some b => ods.map fun g => (k.add g).add b
  | none => []

set_option maxHeartbeats 8000000 in
/-- `delta` of a pre-norm residual (no learned step) in any channel: the stream's change plus the L blocks' branch
    changes, summed over depth with the channel's coherence (`sum_gains`, `hsg`; `hD`: the depth sum has the scale of
    its terms, e.g. from `sumGains_sound`): ms ≤ K (qs + kk D qb). -/
theorem delta_residual_sound (op : OpInfo) (hk : op.kind = "residual") (hn : op.normalized = false) (ctx : Ctx)
    (k d ds : Exp) (hf : ctx.factor = some k) (hd : op.depth = some d) (how : String)
    (hhow : (ctx.channel = "shared" ∧ how = ctx.assumptions.depthAlignment) ∨
      (ctx.channel = "local" ∧ how = (if ctx.assumptions.depthTied.contains op.outputName then "aligned" else ctx.assumptions.localDepthAlignment)) ∨
      (ctx.channel = "prop" ∧ how = (if ctx.assumptions.depthTied.contains op.outputName then "aligned" else ctx.assumptions.propDepthAlignment)))
    (ods : List Exp) (hsg : sumGains d how (op.dilution.getD one) = pure ods)
    (x y : Exp) (xr : List Exp) (dx dy : Option Exp) (dr : List (Option Exp)) (s : Effects) (ts : List Exp)
    (s' : Effects) (h : (delta op (x :: y :: xr) (dx :: dy :: dr) none ctx).run s = .ok (ts, s'))
    (qz qs qb kk D : ℝ → ℝ) (hs : OptScale A r qs dx) (hb : OptScale A r qb dy) (hkk : Upper A r kk k)
    (hD : UpperSum A r D ods) (h0 : Nonneg qs ∧ Nonneg qb ∧ Nonneg kk ∧ Nonneg D) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → qz N ≤ K * (qs N + kk N * D N * qb N)) : UpperSum A r qz ts := by
  have hts : ts = dx.toList ++ branchTerms k ods dy := by
    rcases hhow with ⟨hc, rfl⟩ | ⟨hc, rfl⟩ | ⟨hc, rfl⟩ <;>
    (try simp only [List.contains_iff_mem] at hsg) <;>
    cases dx <;> cases dy <;>
    simp [delta, hk, hn, hf, hd, hc, hsg, nth, need, ctxFactor, residualFactor, keep, sumOpt] at h <;>
    obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h) <;> simp [branchTerms, List.filterMap_map, Function.comp_def]
  subst hts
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
  refine upperSum_append u1 u2 (fun N hN => ?_)
  have := hid N hN
  have a := mul_nonneg (mul_nonneg (nkk N hN) (nD N hN)) (nb N hN)
  have b := ns N hN
  nlinarith [le_max_left K 0, le_max_right K 0]

end TensorEngine.Rules
