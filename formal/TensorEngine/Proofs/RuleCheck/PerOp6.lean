/- Soundness of the remaining per-op rules: the linear map's backward at init scale and for non-aligned update
   structures; the normalised (nGPT) residual's delta and backward; the softmax delta; the backward of reshape, rope
   and stream. -/
import TensorEngine.Proofs.RuleCheck.PerOp5

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 4000000

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

/-! ### backward of the linear map -/

theorem run_map_ok' {α β : Type} (F : α → β) (m : RuleM α) (s : Effects) (b : β) (s' : Effects)
    (h : (fun p => (F p.1, p.2)) <$> m.run s = .ok (b, s')) : ∃ a, m.run s = .ok (a, s') ∧ b = F a := by
  cases hm : m.run s with
  | error e => rw [hm] at h; cases h
  | ok v =>
    rw [hm] at h
    obtain ⟨a, s1⟩ := v
    have := Except.ok.inj h
    simp only [Prod.mk.injEq] at this
    obtain ⟨rfl, rfl⟩ := this
    exact ⟨a, rfl, rfl⟩

/-- `backward` of a linear op with only its random init part acting (init scale, or no grown part):
    claims.LINEAR_BACKWARD_RANDOM, E[(Wᵀ g)_j²] = k² s² Σ_i E[g_i²] ≤ K kk s2 n qg (n = fan_out). -/
theorem backward_linear_init_sound (hr : ∀ a, 0 ≤ r a) (op : OpInfo) (hk : op.kind = "linear") (a : Assumptions)
    (st : String) (hst : structureOf op a = pure st) (xs : List Exp) (g σ k : Exp) (μ gr : Option Exp)
    (hno : a.gradientScale ≠ "training" ∨ gr = none) (s : Effects) (out : List (Option Exp)) (s' : Effects)
    (h : (backward op xs g (some ⟨some σ, μ, gr⟩) (some k) a).run s = .ok (out, s'))
    (qgx qg s2 kk n : ℝ → ℝ) (hg : Upper A r qg g) (hs2 : Upper A r s2 σ) (hkk : Upper A r kk k)
    (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r (fans op).2) (h0 : Nonneg qg ∧ Nonneg s2 ∧ Nonneg kk) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → qgx N ≤ K * (kk N * s2 N * n N * qg N)) : ∃ m, out = [some m] ∧ Upper A r qgx m := by
  have heq : (backward op xs g (some ⟨some σ, μ, gr⟩) (some k) a).run s
      = ((fun ts => [maxList ts]) <$> LINEAR_BACKWARD_RANDOM.exponent [("sigma", σ), ("fan_out", (fans op).2),
          ("g", g), ("factor", k)]).run s := by
    rcases hno with hno | rfl
    · have hb : (a.gradientScale == "training") = false := by simpa using hno
      cases gr <;> simp [backward, hk, hst, hb, need]
    · simp [backward, hk, hst, need]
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
    (a : Assumptions) (htr : a.gradientScale = "training") (st : String) (hst : structureOf op a = pure st)
    (hna : st ≠ "aligned") (hroute : op.routedOutput = none) (rk : Option Exp) (hrank : rankOf op a = pure rk)
    (gs : List Exp) (hug : updateGains (fans op).2 (fans op).1 st (backwardPositionsOf op) rk = pure gs)
    (xs : List Exp) (g σ gr k : Exp)
    (μ : Option Exp) (s : Effects) (out : List (Option Exp)) (s' : Effects)
    (h : (backward op xs g (some ⟨some σ, μ, some gr⟩) (some k) a).run s = .ok (out, s'))
    (qgx qg s2 qG kk Gq n : ℝ → ℝ) (hg : Upper A r qg g) (hs2 : Upper A r s2 σ) (hG : Upper A r qG gr)
    (hkk : Upper A r kk k) (hGq : UpperSum A r Gq gs) (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r (fans op).2)
    (h0 : Nonneg qg ∧ Nonneg s2 ∧ Nonneg qG ∧ Nonneg kk ∧ Nonneg Gq) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → qgx N ≤ K * (kk N * s2 N * n N * qg N + Gq N * (qg N * kk N * qG N))) :
    ∃ m, out = [some m] ∧ Upper A r qgx m := by
  obtain ⟨ng, ns2, nG, nkk, nGq⟩ := h0
  simp [backward, hk, htr, hst, hna, hroute, hrank, hug, need] at h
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
    (s' : Effects) (h : (backward op xs g (some ⟨some σs, μ, gr⟩) (some k) a).run s = .ok (out, s'))
    (qgs qgb qg kk qa : ℝ → ℝ) (hg : Upper A r qg g) (hkk : Upper A r kk k) (hqa : Upper A r qa σs)
    (h0 : Nonneg qg ∧ Nonneg kk ∧ Nonneg qa) (K : ℝ)
    (hids : ∀ N : ℝ, 1 ≤ N → qgs N ≤ K * qg N) (hidb : ∀ N : ℝ, 1 ≤ N → qgb N ≤ K * (kk N * qa N * qg N)) :
    ∃ ms mb, out = [some ms, some mb] ∧ Upper A r qgs ms ∧ Upper A r qgb mb := by
  simp [backward, hk, hn, need, residualFactor, Claim.exponent, Claim.termValue, ADD_BACKWARD,
    NORMALIZED_RESIDUAL_BACKWARD] at h
  obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
  refine ⟨_, _, rfl, upper_of_val_eq (upper_of_single hg K hids h0.1) (by simp), ?_⟩
  exact upper_of_val_eq (upper_of_single (upper_mul (upper_mul hkk hqa h0.2.1 h0.2.2) hg (nonneg_mul h0.2.1 h0.2.2)
    h0.1) K hidb (nonneg_mul (nonneg_mul h0.2.1 h0.2.2) h0.1)) (by simp; ring)

theorem sum_map_flatMap_pair {α : Type} (l : List α) (f g : α → Exp) (w : Exp → ℝ) :
    ((l.flatMap fun x => [f x, g x]).map w).sum = (l.map (w ∘ f)).sum + (l.map (w ∘ g)).sum := by
  induction l with
  | nil => simp
  | cons a l ih => simp only [List.flatMap_cons, List.map_append, List.sum_append, List.map_cons, List.sum_cons,
      List.map_nil, List.sum_nil, Function.comp] at ih ⊢; rw [ih]; ring

theorem upperSum_flatMap_pair {α : Type} (l : List α) (f g : α → Exp) {q q1 q2 : ℝ → ℝ}
    (h1 : UpperSum A r q1 (l.map f)) (h2 : UpperSum A r q2 (l.map g)) (hq : ∀ N : ℝ, 1 ≤ N → q N ≤ q1 N + q2 N) :
    UpperSum A r q (l.flatMap fun x => [f x, g x]) := by
  obtain ⟨C, hC⟩ := upperSum_append h1 h2 hq
  refine ⟨C, fun N hN => (hC N hN).trans_eq ?_⟩
  rw [sum_map_flatMap_pair, List.map_append, List.sum_append, List.map_map, List.map_map]

/-- The own-update terms of a normalised residual's delta: the step's update times the stream and the branch. -/
def ownTerms (k : Exp) (mu : Option Exp) (ods : List Exp) (x y : Exp) : List (Option Exp) :=
  match mu with
  | none => []
  | some m => ods.flatMap fun gain =>
    [sumOpt [some k, some m, some gain, some x], sumOpt [some k, some m, some gain, some y]]

theorem keep_map_sumOpt_none (c : Exp) (l : List Exp) :
    keep (l.map (fun gain => sumOpt [some c, some gain, none])) = [] := by
  induction l with
  | nil => rfl
  | cons a l ih => exact ih

theorem keep_map_sumOpt_some (c b : Exp) (l : List Exp) :
    keep (l.map (fun gain => sumOpt [some c, some gain, some b])) = l.map fun gain => (c.add gain).add b := by
  induction l with
  | nil => rfl
  | cons a l ih => simp only [List.map_cons] at ih ⊢; rw [← ih]; rfl

theorem keep_ownTerms (k m x y : Exp) (l : List Exp) :
    keep (ownTerms k (some m) l x y) =
      l.flatMap fun gain => [((k.add m).add gain).add x, ((k.add m).add gain).add y] := by
  induction l with
  | nil => rfl
  | cons a l ih =>
    simp only [ownTerms, List.flatMap_cons] at ih ⊢
    rw [keep_append, ih]; rfl

/-- `delta` of a normalised (nGPT) residual (stream x, branch y) in any channel: the stream's change, the branch
    changes over the depth sum with the factor times the learned step (`hD`: the depth sum's quantity), and the step's
    own update times (branch - stream): ms ≤ K (qs + kk qa D qb + kk qmu D (qx + qy)). -/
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
  have hts : ts = keep (dx :: (ods.map (fun gain => sumOpt [some (k.add σs), some gain, dy]) ++
      ownTerms k mu ods x y)) := by
    subst how
    simp [delta, hk, hn, hf, hd, hsg, nth, need, ctxFactor, residualFactor] at h <;>
    obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h) <;> cases mu <;> rfl
  subst hts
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
  rw [show keep (dx :: (ods.map (fun gain => sumOpt [some (k.add σs), some gain, dy]) ++ ownTerms k mu ods x y))
    = dx.toList ++ (keep (ods.map (fun gain => sumOpt [some (k.add σs), some gain, dy])) ++ keep (ownTerms k mu ods x y))
    by cases dx <;> simp [keep, List.filterMap_append]]
  refine upperSum_append u1 (upperSum_append u2 u3 (fun N _ => le_refl _)) (fun N hN => ?_)
  have := hid N hN
  have a1 := mul_nonneg (mul_nonneg (mul_nonneg (nkk N hN) (nqa N hN)) (nD N hN)) (nb N hN)
  have a2 := mul_nonneg (mul_nonneg (mul_nonneg (nkk N hN) (nmu N hN)) (nD N hN)) (add_nonneg (nx N hN) (ny N hN))
  have a3 := ns N hN
  nlinarith [le_max_left K 0, le_max_right K 0]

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
    simp [delta, hk, hkeys, nth, need, bounded, requireLe, Claim.exponent, Claim.termValue, SOFTMAX_DERIVATIVE] at h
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

/-- `backward` of an injective selection scatters into the input, diluting mean square by the support ratio;
    `bwdHyp_reshape_of_claim` derives `hid` from the concrete scatter identity and cardinality scales. -/
theorem backward_reshape_sound (op : OpInfo) (hk : op.kind = "reshape") (xin : Exp)
    (hin : op.inputSizes = [xin])
    (xs : List Exp) (g : Exp) (p : Option ParamScales) (f : Option Exp) (a : Assumptions) (s : Effects)
    (out : List (Option Exp)) (s' : Effects) (h : (backward op xs g p f a).run s = .ok (out, s'))
    (qgx qg ratio : ℝ → ℝ) (hg : Upper A r qg g)
    (hratio : ∀ N : ℝ, 1 ≤ N → ratio N = N ^ val A r (op.outputSize.sub xin))
    (h0 : Nonneg qg) (K : ℝ) (hid : ∀ N : ℝ, 1 ≤ N → qgx N ≤ K * (ratio N * qg N)) :
    ∃ m, out = [some m] ∧ Upper A r qgx m := by
  have nr : Nonneg ratio := count_nonneg hratio
  simp [backward, hk, hin, nth, need, Claim.exponent, Claim.termValue, RESHAPE_BACKWARD_SCATTER] at h
  obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
  refine ⟨_, rfl, upper_of_val_eq (upper_of_single (upper_mul (upper_count_half hratio) hg nr h0) K hid
    (nonneg_mul nr h0)) ?_⟩
  simp only [val_add, val_smul]
  norm_num <;> ring

/-- `backward` of rope / stream preserves the gradient scale. -/
theorem backward_shape_passthrough_sound (op : OpInfo) (hk : op.kind = "rope" ∨ op.kind = "stream")
    (xs : List Exp) (g : Exp) (p : Option ParamScales) (f : Option Exp) (a : Assumptions) (s : Effects)
    (out : List (Option Exp)) (s' : Effects) (h : (backward op xs g p f a).run s = .ok (out, s'))
    (qgx qg : ℝ → ℝ) (hg : Upper A r qg g) (h0 : Nonneg qg) (K : ℝ) (hid : ∀ N : ℝ, 1 ≤ N → qgx N ≤ K * qg N) :
    ∃ m, out = [some m] ∧ Upper A r qgx m := by
  rcases hk with hk | hk <;>
  · simp [backward, hk] at h
    obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
    exact ⟨_, rfl, upper_of_val_eq (upper_of_single hg K hid h0) (by simp)⟩

end TensorEngine.Rules
