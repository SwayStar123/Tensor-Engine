/- Soundness of the remaining per-op rules: the linear map's backward at init scale and for non-aligned update
   structures; the normalised (nGPT) residual's delta and backward; the softmax delta; the backward of reshape, rope
   and stream. -/
import TensorEngine.Proofs.RuleCheck.Backward2Basic
import TensorEngine.Proofs.RuleCheck.Forward3Basic
import TensorEngine.Proofs.RuleCheck.PerOp6Basic
import TensorEngine.Rules.Backward

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 4000000

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

/-! ### backward of the linear map -/

/-- `backward` of a linear op with only its random init part acting (init scale, or no grown part):
    claims.LINEAR_BACKWARD_RANDOM, E[(Wᵀ g)_j²] = k² s² Σ_i E[g_i²] ≤ K kk s2 n qg (n = fan_out). -/
theorem backward_linear_init_sound (hr : ∀ a, 0 ≤ r a) (op : OpInfo) (hk : op.kind = "linear") (a : Assumptions)
    (st : String) (hst : structureOf op a = pure st) (xs : List Exp) (g σ k : Exp) (μ gr : Option Exp)
    (hno : a.gradientScale ≠ "training" ∨ gr = none) (s : Effects) (out : List (Option Exp)) (s' : Effects)
    (h : (ruleBackward op xs g (some ⟨some σ, μ, gr⟩) (some k) a).run s = .ok (out, s'))
    (qgx qg s2 kk n : ℝ → ℝ) (hg : Upper A r qg g) (hs2 : Upper A r s2 σ) (hkk : Upper A r kk k)
    (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r (fans op).2) (h0 : Nonneg qg ∧ Nonneg s2 ∧ Nonneg kk) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → qgx N ≤ K * (kk N * s2 N * n N * qg N)) : ∃ m, out = [some m] ∧ Upper A r qgx m := by
  have heq : (ruleBackward op xs g (some ⟨some σ, μ, gr⟩) (some k) a).run s
      = ((fun ts => [maxList ts]) <$> LINEAR_BACKWARD_RANDOM.exponent [("sigma", σ), ("fan_out", (fans op).2),
          ("g", g), ("factor", k)]).run s := by
    rcases hno with hno | rfl
    · have hb : (a.gradientScale == "training") = false := by simpa using hno
      cases gr <;> simp [ruleBackward, hk, hst, hb, hno, need]
    · simp [ruleBackward, hk, hst, need]
  rw [heq] at h
  obtain ⟨ts, h1, rfl⟩ := run_map_ok _ _ _ _ _ h
  let Q : String → ℝ → ℝ := fun nm => if nm = "sigma" then s2 else if nm = "fan_out" then (fun N => n N ^ 2)
    else if nm = "g" then qg else kk
  obtain ⟨m, hm, hU⟩ := exponent_sound_max hr _ (by simp [LINEAR_BACKWARD_RANDOM]) _ ts s s' h1 Q
    (fun _ _ p _ N hN => by
      simp only [Q]; split_ifs
      exacts [h0.2.1 N hN, sq_nonneg _, h0.1 N hN, h0.2.2 N hN])
    (by
      simp only [LINEAR_BACKWARD_RANDOM, List.mem_singleton, forall_eq, Scaled, List.forall_mem_cons, lookupE, Q]
      simp
      exact ⟨hs2, upper_count hn, hg, hkk⟩)
    qgx ⟨K, fun N hN => (hid N hN).trans_eq (by
      have hn0 : 0 ≤ n N := count_nonneg hn N hN
      congr 1
      simp [claimSum, termProd, LINEAR_BACKWARD_RANDOM, Q]
      rw [← Real.rpow_natCast, ← Real.rpow_mul hn0]
      norm_num
      ring)⟩
  exact ⟨m, by rw [hm], hU⟩

/-- `backward` of a linear op at "training" scale with a non-aligned update structure (flat / sign / independent /
    fractional): the random part (claims.LINEAR_BACKWARD_RANDOM) plus the grown part acting on g like an update
    acts on x with the fans swapped (`update_gains(fan_out, fan_in, ...)`, gains `gs` with `hGq`):
    ms ≤ K (kk s2 n qg + kk qG Gq qg). -/
theorem backward_linear_nonaligned_sound (hr : ∀ a, 0 ≤ r a) (op : OpInfo) (hk : op.kind = "linear")
    (a : Assumptions) (σ : Option Exp) (htr : a.gradientScale = "training" ∨ σ = none) (st : String)
    (hst : structureOf op a = pure st)
    (hna : st ≠ "aligned") (hroute : op.routedOutput = none) (rk : Option RankSetting) (hrank : rankOf op a = pure rk)
    (gs : List Exp) (hug : updateGains (fans op).2 (fans op).1 st (backwardPositionsOf op) rk = pure gs)
    (hne : σ = none → gs ≠ [])
    (xs : List Exp) (g gr k : Exp)
    (μ : Option Exp) (s : Effects) (out : List (Option Exp)) (s' : Effects)
    (h : (ruleBackward op xs g (some ⟨σ, μ, some gr⟩) (some k) a).run s = .ok (out, s'))
    (qgx qg s2 qG kk Gq n : ℝ → ℝ) (hg : Upper A r qg g) (hs2 : OptScale A r s2 σ) (hG : Upper A r qG gr)
    (hkk : Upper A r kk k) (hGq : UpperSum A r Gq gs) (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r (fans op).2)
    (h0 : Nonneg qg ∧ Nonneg s2 ∧ Nonneg qG ∧ Nonneg kk ∧ Nonneg Gq) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → qgx N ≤ K * (kk N * s2 N * n N * qg N + Gq N * (qg N * kk N * qG N))) :
    ∃ m, out = [some m] ∧ Upper A r qgx m := by
  obtain ⟨ng, ns2, nG, nkk, nGq⟩ := h0
  cases σ with
  | none =>
    have heq : (ruleBackward op xs g (some ⟨none, μ, some gr⟩) (some k) a).run s
        = (pure [maxList (gs.map fun gain => ((g.add k).add gr).add gain)] : RuleM _).run s := by
      simp [ruleBackward, hk, hst, hna, hroute, hrank, hug, need]
    rw [heq] at h
    obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
    have h2 : Upper A r (fun N => qg N * kk N * qG N) ((g.add k).add gr) :=
      upper_mul (upper_mul hg hkk ng nkk) hG (nonneg_mul ng nkk) nG
    have u2 := upperSum_map_add hGq h2 nGq (nonneg_mul (nonneg_mul ng nkk) nG) 1 (q := fun N =>
      Gq N * (qg N * kk N * qG N)) (fun N _ => le_of_eq (by ring))
    have u2' : UpperSum A r (fun N => Gq N * (qg N * kk N * qG N))
        (gs.map fun gain => ((g.add k).add gr).add gain) :=
      upperSum_congr u2 (by simp [List.map_map, Function.comp_def]; intros; ring)
    have u := upperSum_of_le u2' K (fun N hN => (hid N hN).trans_eq (by
      rw [(hs2 : ∀ N : ℝ, 1 ≤ N → s2 N = 0) N hN]; ring)) (fun N hN =>
        mul_nonneg (nGq N hN) (mul_nonneg (mul_nonneg (ng N hN) (nkk N hN)) (nG N hN)))
    obtain ⟨m, hm⟩ := maxList_some (ts := gs.map fun gain => ((g.add k).add gr).add gain) (by simpa using hne rfl)
    exact ⟨m, by rw [hm], upper_of_upperSum hr u hm⟩
  | some σ =>
    replace htr : a.gradientScale = "training" := htr.resolve_right (by simp)
    replace hs2 : Upper A r s2 σ := hs2
    simp [ruleBackward, hk, htr, hst, hna, hroute, hrank, hug, need] at h
    obtain ⟨ts, h1, rfl⟩ := run_map_ok' (fun ts => [maxList (ts ++ List.map (fun gain => ((g.add k).add gr).add gain) gs)])
      _ _ _ _ h
    let Q : String → ℝ → ℝ := fun nm => if nm = "sigma" then s2 else if nm = "fan_out" then (fun N => n N ^ 2)
      else if nm = "g" then qg else kk
    have u1 : UpperSum A r (fun N => kk N * s2 N * n N * qg N) ts := by
      refine exponent_sound _ _ ts s s' h1 Q (fun _ _ p _ N hN => by
        simp only [Q]; split_ifs
        exacts [ns2 N hN, sq_nonneg _, ng N hN, nkk N hN]) ?_ _ ⟨1, fun N hN => le_of_eq ?_⟩
      · simp only [LINEAR_BACKWARD_RANDOM, List.mem_singleton, forall_eq, Scaled, List.forall_mem_cons, lookupE, Q]
        simp
        exact ⟨hs2, upper_count hn, hg, hkk⟩
      · have hn0 : 0 ≤ n N := count_nonneg hn N hN
        simp [claimSum, termProd, LINEAR_BACKWARD_RANDOM, Q]
        rw [← Real.rpow_natCast, ← Real.rpow_mul hn0]
        norm_num
        ring
    have h2 : Upper A r (fun N => qg N * kk N * qG N) ((g.add k).add gr) :=
      upper_mul (upper_mul hg hkk ng nkk) hG (nonneg_mul ng nkk) nG
    have u2 := upperSum_map_add hGq h2 nGq (nonneg_mul (nonneg_mul ng nkk) nG) 1 (q := fun N =>
      Gq N * (qg N * kk N * qG N)) (fun N _ => le_of_eq (by ring))
    have u2' : UpperSum A r (fun N => Gq N * (qg N * kk N * qG N))
        (gs.map fun gain => ((g.add k).add gr).add gain) :=
      upperSum_congr u2 (by simp [List.map_map, Function.comp_def]; intros; ring)
    have u := upperSum_of_le (upperSum_append u1 u2' (q := fun N => kk N * s2 N * n N * qg N +
      Gq N * (qg N * kk N * qG N)) (fun N _ => le_refl _)) K hid (fun N hN => add_nonneg
        (mul_nonneg (mul_nonneg (mul_nonneg (nkk N hN) (ns2 N hN)) (count_nonneg hn N hN)) (ng N hN))
        (mul_nonneg (nGq N hN) (mul_nonneg (mul_nonneg (ng N hN) (nkk N hN)) (nG N hN))))
    have hlen := exponent_length _ _ ts s s' h1
    obtain ⟨m, hm⟩ := maxList_some (ts := ts ++ gs.map fun gain => ((g.add k).add gr).add gain) (by
      intro he; rw [List.append_eq_nil_iff] at he; rw [he.1] at hlen; simp [LINEAR_BACKWARD_RANDOM] at hlen)
    exact ⟨m, by rw [hm], upper_of_upperSum hr u hm⟩

/-! ### the normalised (nGPT) residual -/

/-- `backward` of a normalised residual: claims.NORMALIZED_RESIDUAL_BACKWARD, to the stream g, to the branch
    g + factor + step (`qa` the learned step's squared scale). -/
theorem backward_residual_normalized_sound (op : OpInfo) (hk : op.kind = "residual") (hn : op.normalized = true)
    (xs : List Exp) (g k σs : Exp) (μ gr : Option Exp) (a : Assumptions) (s : Effects) (out : List (Option Exp))
    (s' : Effects) (h : (ruleBackward op xs g (some ⟨some σs, μ, gr⟩) (some k) a).run s = .ok (out, s'))
    (qgs qgb qg kk qa : ℝ → ℝ) (hg : Upper A r qg g) (hkk : Upper A r kk k) (hqa : Upper A r qa σs)
    (h0 : Nonneg qg ∧ Nonneg kk ∧ Nonneg qa) (K : ℝ)
    (hids : ∀ N : ℝ, 1 ≤ N → qgs N ≤ K * qg N) (hidb : ∀ N : ℝ, 1 ≤ N → qgb N ≤ K * (kk N * qa N * qg N)) :
    ∃ ms mb, out = [some ms, some mb] ∧ Upper A r qgs ms ∧ Upper A r qgb mb := by
  simp [ruleBackward, hk, hn, need, residualFactor, Claim.exponent, Claim.termValue, ADD_BACKWARD,
    NORMALIZED_RESIDUAL_BACKWARD] at h
  obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
  refine ⟨_, _, rfl, upper_of_val_eq (upper_of_single hg K hids h0.1) (by simp), ?_⟩
  exact upper_of_val_eq (upper_of_single (upper_mul (upper_mul hkk hqa h0.2.1 h0.2.2) hg (nonneg_mul h0.2.1 h0.2.2)
    h0.1) K hidb (nonneg_mul (nonneg_mul h0.2.1 h0.2.2) h0.1)) (by simp; ring)

/-! ### softmax delta; shape-op backward -/

/-- `backward` of an injective selection scatters into the input, diluting mean square by the support ratio;
    `bwdHyp_reshape_of_claim` derives `hid` from the concrete scatter identity and cardinality scales. -/
theorem backward_reshape_sound (op : OpInfo) (hk : op.kind = "reshape") (xin : Exp)
    (hin : op.inputSizes = [xin])
    (xs : List Exp) (g : Exp) (p : Option ParamScales) (f : Option Exp) (a : Assumptions) (s : Effects)
    (out : List (Option Exp)) (s' : Effects) (h : (ruleBackward op xs g p f a).run s = .ok (out, s'))
    (qgx qg ratio : ℝ → ℝ) (hg : Upper A r qg g)
    (hratio : ∀ N : ℝ, 1 ≤ N → ratio N = N ^ val A r (op.outputSize.sub xin))
    (h0 : Nonneg qg) (K : ℝ) (hid : ∀ N : ℝ, 1 ≤ N → qgx N ≤ K * (ratio N * qg N)) :
    ∃ m, out = [some m] ∧ Upper A r qgx m := by
  have nr : Nonneg ratio := count_nonneg hratio
  by_cases hle : op.outputSize.le xin = true
  swap
  · simp [ruleBackward, hk, hin, hle, nth, need] at h
    cases h
  cases hse : op.selectsEntries <;>
    simp [ruleBackward, hk, hin, hle, hse, nth, need, Claim.exponent, Claim.termValue, RESHAPE_BACKWARD_SCATTER,
      SELECT_BACKWARD_SCATTER] at h <;>
    obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h) <;>
    refine ⟨_, rfl, upper_of_val_eq (upper_of_single (upper_mul (upper_count_half hratio) hg nr h0) K hid
      (nonneg_mul nr h0)) ?_⟩ <;>
    simp only [val_add, val_smul] <;>
    norm_num <;> ring

/-- `backward` of rope / stream preserves the gradient scale. -/
theorem backward_shape_passthrough_sound (op : OpInfo) (hk : op.kind = "rope" ∨ op.kind = "stream")
    (xs : List Exp) (g : Exp) (p : Option ParamScales) (f : Option Exp) (a : Assumptions) (s : Effects)
    (out : List (Option Exp)) (s' : Effects) (h : (ruleBackward op xs g p f a).run s = .ok (out, s'))
    (qgx qg : ℝ → ℝ) (hg : Upper A r qg g) (h0 : Nonneg qg) (K : ℝ) (hid : ∀ N : ℝ, 1 ≤ N → qgx N ≤ K * qg N) :
    ∃ m, out = [some m] ∧ Upper A r qgx m := by
  rcases hk with hk | hk <;>
  · simp [ruleBackward, hk] at h
    obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
    exact ⟨_, rfl, upper_of_val_eq (upper_of_single hg K hid h0) (by simp)⟩

end TensorEngine.Rules
