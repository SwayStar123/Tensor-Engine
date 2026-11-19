/- The change rule's soundness for the normalized residual and softmax. -/
import TensorEngine.Proofs.RuleCheck.PerOp6Basic

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 4000000

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

/-! ### the normalised (nGPT) residual -/

/-- `delta` of a normalised (nGPT) residual (stream x, branch y) in any channel: the stream's change, the branch
    changes over the depth sum with the factor times the learned step (`hD`: the depth sum's quantity), and the step's
    own update times (branch - stream): ms ≤ K (qs + kk qa D qb + kk qmu D (qx + qy)). In the grown-map channel with
    both changes present the rule reads the response through the near-identity grown maps (`Gen.residualGrownResponse`),
    whose terms have the same scales; as in `delta_residual_sound`, the forced response's depth exponent comes from
    the claim's stated term and is not verified here. -/
theorem delta_residual_normalized_sound (op : OpInfo) (hk : op.kind = "residual") (hn : op.normalized = true)
    (ctx : Ctx) (k d σs : Exp) (hf : ctx.factor = some k) (hd : op.depth = some d) (how : String)
    (hhow : how = opDepthCoherencePolicy op ctx.assumptions ctx.channel)
    (ods : List Exp) (hsg : sumGains d how one = pure ods)
    (x y : Exp) (dx dy mu gr : Option Exp) (dr : List (Option Exp)) (s : Effects) (ts : List Exp) (s' : Effects)
    (h : (delta op [x, y] (dx :: dy :: dr) (some ⟨some σs, mu, gr⟩) ctx).run s = .ok (ts, s'))
    (qz qs qb qx qy qmu kk qa D : ℝ → ℝ) (hs : OptScale A r qs dx) (hb : OptScale A r qb dy)
    (hx : Upper A r qx x) (hy : Upper A r qy y) (hmu : OptScale A r qmu mu) (hkk : Upper A r kk k)
    (hqa : Upper A r qa σs) (hD : UpperSum A r D ods)
    (h0 : Nonneg qs ∧ Nonneg qb ∧ Nonneg qx ∧ Nonneg qy ∧ Nonneg qmu ∧ Nonneg kk ∧ Nonneg qa ∧ Nonneg D) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → qz N ≤ K * (qs N + kk N * qa N * D N * qb N + kk N * qmu N * D N * (qx N + qy N))) :
    UpperSum A r qz ts := by
  obtain ⟨ns, nb, nx, ny, nmu, nkk, nqa, nD⟩ := h0
  have nkqa : Nonneg (fun N => kk N * qa N) := nonneg_mul nkk nqa
  -- the stream's change
  have u1 : UpperSum A r (fun N => max K 0 * qs N) dx.toList := by
    cases dx with
    | none => exact upperSum_nil fun N hN => by simp [(hs : ∀ N : ℝ, 1 ≤ N → qs N = 0) N hN]
    | some e => exact upperSum_single (upper_const_mul (hs : Upper A r qs e) K ns)
  -- the branches' changes over depth
  have u2 : UpperSum A r (fun N => max K 0 * (kk N * qa N * D N * qb N))
      (keep (ods.map (fun gain => sumOpt [some (k.add σs), some gain, dy]))) := by
    cases dy with
    | none =>
      rw [keep_map_sumOpt_none]; exact upperSum_nil fun N hN => by simp [(hb : ∀ N : ℝ, 1 ≤ N → qb N = 0) N hN]
    | some b =>
      rw [keep_map_sumOpt_some]
      have hkb : Upper A r (fun N => max K 0 * (kk N * qa N * qb N)) ((k.add σs).add b) :=
        upper_const_mul (upper_mul (upper_mul hkk hqa nkk nqa) (hb : Upper A r qb b) nkqa nb) K (nonneg_mul nkqa nb)
      have u := upperSum_map_add hD hkb nD (nonneg_const_mul K (nonneg_mul nkqa nb)) 1 (q := fun N =>
        max K 0 * (kk N * qa N * D N * qb N)) (fun N _ => le_of_eq (by ring))
      exact upperSum_congr u (by simp [List.map_map, Function.comp_def]; intros; ring)
  -- the step's own update
  have u3 : UpperSum A r (fun N => max K 0 * (kk N * qmu N * D N * (qx N + qy N))) (keep (ownTerms k mu ods x y)) := by
    cases mu with
    | none => exact upperSum_nil fun N hN => by simp [(hmu : ∀ N : ℝ, 1 ≤ N → qmu N = 0) N hN]
    | some m =>
      rw [keep_ownTerms]
      have hm : Upper A r qmu m := hmu
      have kmx := upper_mul (upper_mul hkk hm nkk nmu) hx (nonneg_mul nkk nmu) nx
      have kmy := upper_mul (upper_mul hkk hm nkk nmu) hy (nonneg_mul nkk nmu) ny
      have ux := upperSum_congr (upperSum_map_add hD kmx nD (nonneg_mul (nonneg_mul nkk nmu) nx) 1
        (q := fun N => D N * (kk N * qmu N * qx N)) (fun N _ => le_of_eq (by ring)))
        (ts' := ods.map fun gain => ((k.add m).add gain).add x) (by simp [List.map_map, Function.comp_def]; intros; ring)
      have uy := upperSum_congr (upperSum_map_add hD kmy nD (nonneg_mul (nonneg_mul nkk nmu) ny) 1
        (q := fun N => D N * (kk N * qmu N * qy N)) (fun N _ => le_of_eq (by ring)))
        (ts' := ods.map fun gain => ((k.add m).add gain).add y) (by simp [List.map_map, Function.comp_def]; intros; ring)
      refine upperSum_of_le (upperSum_flatMap_pair ods (fun gain => ((k.add m).add gain).add x)
        (fun gain => ((k.add m).add gain).add y) ux uy (q := fun N => D N * (kk N * qmu N * qx N) + D N * (kk N * qmu N * qy N))
        (fun N _ => le_refl _)) (max K 0) (fun N hN => le_of_eq (by ring)) (fun N hN => add_nonneg
          (mul_nonneg (nD N hN) (mul_nonneg (mul_nonneg (nkk N hN) (nmu N hN)) (nx N hN)))
          (mul_nonneg (nD N hN) (mul_nonneg (mul_nonneg (nkk N hN) (nmu N hN)) (ny N hN))))
  have hsum : ∀ N : ℝ, 1 ≤ N → qz N ≤ max K 0 * qs N + (max K 0 * (kk N * qa N * D N * qb N) +
      max K 0 * (kk N * qmu N * D N * (qx N + qy N))) := fun N hN => by
    have := hid N hN
    have a1 := mul_nonneg (mul_nonneg (mul_nonneg (nkk N hN) (nqa N hN)) (nD N hN)) (nb N hN)
    have a2 := mul_nonneg (mul_nonneg (mul_nonneg (nkk N hN) (nmu N hN)) (nD N hN)) (add_nonneg (nx N hN) (ny N hN))
    have a3 := ns N hN
    nlinarith [le_max_left K 0, le_max_right K 0]
  by_cases hg : ctx.channel = "prop_grown" ∧ dx.isSome ∧ dy.isSome
  · -- the grown-map response: the incoming change twice (itself and its forced response), then the branches
    obtain ⟨hc, hsx, hsy⟩ := hg
    obtain ⟨e, rfl⟩ := Option.isSome_iff_exists.mp hsx
    obtain ⟨b, rfl⟩ := Option.isSome_iff_exists.mp hsy
    subst how
    rw [hc] at hsg
    have hts : ts = [e, e.add Exp.one] ++ (ods.map fun g => ((k.add σs).add b).add g) ++ keep (ownTerms k mu ods x y) := by
      -- the forced response: the claim's term when read coherently, the stated unit otherwise (the same exponent)
      by_cases hal : opDepthCoherencePolicy op ctx.assumptions "prop_grown" = "aligned" <;> (try rw [hal] at hsg) <;>
      simp [delta, hk, hn, hf, hd, hsg, hc, hal, nth, need, ctxFactor, Gen.residualGrownResponse,
        Gen.residualBranchFactor, Claim.exponent, Claim.termValue, FORCED_RESPONSE_NEAR_IDENTITY, requireAll_run] at h <;>
      (try split at h) <;> (try simp [requireAll_run] at h) <;>
      (first | obtain ⟨rfl, -⟩ := h | obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)) <;>
      cases mu <;> simp [keep, sumOpt, ownTerms, List.filterMap_map, ← List.map_eq_flatMap, Function.comp_def] <;>
        (rw [List.flatMap_map]; exact (keep_ownTerms k _ x y ods).symm)
    subst hts
    have ue : Upper A r (fun N => max K 0 * qs N) e := upper_const_mul (hs : Upper A r qs e) K ns
    have u0 := upperSum_append (upperSum_single ue) (upperSum_single (upper_of_val_eq (f := e.add Exp.one) ue (by simp)))
      (q := fun N => max K 0 * qs N + max K 0 * qs N) (fun N _ => le_refl _)
    have u2' : UpperSum A r (fun N => max K 0 * (kk N * qa N * D N * qb N)) (ods.map fun g => ((k.add σs).add b).add g) :=
      upperSum_congr u2 (by rw [keep_map_sumOpt_some]; simp [List.map_map, Function.comp_def]; intros; ring)
    refine upperSum_append (upperSum_append u0 u2' (fun N _ => le_refl _)) u3 (fun N hN => ?_)
    have := hsum N hN
    have := mul_nonneg (le_max_right K 0) (ns N hN)
    linarith
  have hts : ts = keep (dx :: (ods.map (fun gain => sumOpt [some (k.add σs), some gain, dy]) ++
      ownTerms k mu ods x y)) := by
    subst how
    cases dx <;> cases dy <;> (try simp at hg) <;>
    simp [delta, hk, hn, hf, hd, hsg, hg, nth, need, ctxFactor, residualFactor, Gen.residualBranchFactor] at h <;>
    obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h) <;>
    cases mu <;>
      simp [keep, sumOpt, ownTerms, List.filterMap_map, ← List.map_eq_flatMap, Function.comp_def] <;>
      (rw [List.flatMap_map]; exact (keep_ownTerms k _ x y ods).symm)
  subst hts
  rw [show keep (dx :: (ods.map (fun gain => sumOpt [some (k.add σs), some gain, dy]) ++ ownTerms k mu ods x y))
    = dx.toList ++ (keep (ods.map (fun gain => sumOpt [some (k.add σs), some gain, dy])) ++ keep (ownTerms k mu ods x y))
    by cases dx <;> simp [keep, List.filterMap_append]]
  exact upperSum_append u1 (upperSum_append u2 u3 (fun N _ => le_refl _)) hsum

/-! ### softmax delta; shape-op backward -/

/-- `delta` of the causal softmax: the weights' change d p = p (d s - <p, d s>) (claims.SOFTMAX_DERIVATIVE, the same
    map as the backward): ms ≤ K' qd / n² under spread attention (`hid` is that assumption, see
    `forward_softmax_sound`). -/
theorem delta_softmax_sound (op : OpInfo) (hk : op.kind = "softmax") (kx : Exp) (hkeys : op.keys = some kx)
    (x : Exp) (xr : List Exp) (dx : Option Exp) (dr : List (Option Exp)) (p : Option ParamScales) (ctx : Ctx)
    (s : Effects) (ts : List Exp) (s' : Effects) (h : (delta op (x :: xr) (dx :: dr) p ctx).run s = .ok (ts, s'))
    (qz qd n : ℝ → ℝ) (hd : OptScale A r qd dx) (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r kx) (h0 : Nonneg qd)
    (K : ℝ) (hid : ∀ N : ℝ, 1 ≤ N → qz N * n N ^ 2 ≤ K * qd N) : UpperSum A r qz ts := by
  cases dx with
  | none =>
    simp [delta, hk, nth, need] at h
    obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
    refine upperSum_nil fun N hN => ?_
    have hnpos : 0 < n N ^ 2 := by rw [hn N hN]; positivity
    have := hid N hN
    rw [(hd : ∀ N : ℝ, 1 ≤ N → qd N = 0) N hN, mul_zero] at this
    nlinarith
  | some d =>
    simp [delta, hk, hkeys, nth, need, requireLe, Claim.exponent, Claim.termValue, SOFTMAX_DERIVATIVE] at h
    norm_num at h
    obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
    refine upperSum_single ?_
    have hdU : Upper A r qd d := hd
    obtain ⟨C, hC0, hC⟩ := upper_nonneg_const hdU
    refine ⟨max K 0 * C, fun N hN => ?_⟩
    have hN0 : 0 < N := by linarith
    have hnpos : 0 < n N ^ 2 := by rw [hn N hN]; positivity
    have hsq : n N ^ 2 = N ^ (2 * val A r kx) := by
      rw [hn N hN, ← Real.rpow_natCast, ← Real.rpow_mul hN0.le]; norm_num; ring_nf
    have hv : 2 * val A r ((one.add d).add (kx.smul (-1))) = 2 * val A r d - 2 * val A r kx := by
      simp; ring
    rw [hv, Real.rpow_sub hN0, ← hsq, mul_div_assoc', le_div_iff₀ hnpos]
    calc qz N * n N ^ 2 ≤ K * qd N := hid N hN
      _ ≤ max K 0 * qd N := mul_le_mul_of_nonneg_right (le_max_left _ _) (h0 N hN)
      _ ≤ max K 0 * (C * N ^ (2 * val A r d)) := mul_le_mul_of_nonneg_left (hC N hN) (le_max_right _ _)
      _ = _ := by ring

end TensorEngine.Rules
