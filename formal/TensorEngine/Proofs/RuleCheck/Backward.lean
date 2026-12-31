/- Soundness of the model's backward rules (`Rules.backward`: the loss gradient's scale w.r.t. each input, given the
   output gradient's scale g), op by op. Quantities are the gradients' mean squares. -/
import TensorEngine.Proofs.RuleCheck.DeltaBasic
import TensorEngine.Proofs.RuleCheck.BackwardBasic
import TensorEngine.Proofs.RuleCheck.Forward2Basic
import TensorEngine.Proofs.RuleCheck.Forward3Basic
import TensorEngine.Proofs.RuleCheck.ForwardBasic
import TensorEngine.Proofs.RuleCheck.GenRules
import TensorEngine.Rules.Backward

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

/-- `backward` of a linear op at "training" scale with aligned updates (random init part and grown part present):
    claims.LINEAR_BACKWARD_RANDOM, E[(Wᵀ g)_j²] = k² s² Σ_i E[g_i²] = kk s2 n qg (n = fan_out), plus
    claims.LINEAR_BACKWARD_ALIGNED for the grown part, k c x_j Σ_i g_i² (squared: kk qG n² qg). -/
theorem backward_linear_sound (hr : ∀ a, 0 ≤ r a) (op : OpInfo) (hk : op.kind = "linear") (a : Assumptions)
    (σ : Option Exp) (htr : a.gradientScale = "training" ∨ σ = none) (hst : structureOf op a = pure "aligned")
    (hroute : op.routedOutput = none) (xs : List Exp) (g gr k : Exp)
    (μ : Option Exp) (s : Effects) (out : List (Option Exp)) (s' : Effects)
    (h : (ruleBackward op xs g (some ⟨σ, μ, some gr⟩) (some k) a).run s = .ok (out, s'))
    (qgx qg s2 qG kk n : ℝ → ℝ) (hg : Upper A r qg g) (hs2 : OptScale A r s2 σ) (hG : Upper A r qG gr)
    (hkk : Upper A r kk k) (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r (fans op).2)
    (h0 : Nonneg qg ∧ Nonneg s2 ∧ Nonneg qG ∧ Nonneg kk) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → qgx N ≤ K * (kk N * s2 N * n N * qg N + kk N * qG N * n N ^ 2 * qg N)) :
    ∃ m, out = [some m] ∧ Upper A r qgx m := by
  cases σ with
  | none =>
    have heq : (ruleBackward op xs g (some ⟨none, μ, some gr⟩) (some k) a).run s
        = ((fun ts => [maxList ts]) <$> LINEAR_BACKWARD_ALIGNED.exponent [("grown", gr), ("fan_out", (fans op).2),
            ("g", g), ("factor", k)]).run s := by
      simp [ruleBackward, hk, hst, hroute, need]
    rw [heq] at h
    obtain ⟨ts, h1, rfl⟩ := run_map_ok _ _ _ _ _ h
    let Q : String → ℝ → ℝ := fun nm => if nm = "grown" then qG else if nm = "fan_out" then (fun N => n N ^ 2)
      else if nm = "g" then qg else kk
    obtain ⟨m, hm, hU⟩ := exponent_sound_max hr _ (by simp [LINEAR_BACKWARD_ALIGNED]) _ ts s s' h1 Q
      (fun _ _ p _ N hN => by
        simp only [Q]; split_ifs
        exacts [h0.2.2.1 N hN, sq_nonneg _, h0.1 N hN, h0.2.2.2 N hN])
      (by
        simp only [LINEAR_BACKWARD_ALIGNED, List.mem_singleton, forall_eq, Scaled, List.forall_mem_cons, lookupE, Q]
        simp
        exact ⟨hG, upper_count hn, hg, hkk⟩)
      qgx ⟨K, fun N hN => (hid N hN).trans_eq (by
        rw [(hs2 : ∀ N : ℝ, 1 ≤ N → s2 N = 0) N hN]
        congr 1
        simp [claimSum, termProd, LINEAR_BACKWARD_ALIGNED, Q]
        ring)⟩
    exact ⟨m, by rw [hm], hU⟩
  | some σ =>
    replace htr : a.gradientScale = "training" := htr.resolve_right (by simp)
    replace hs2 : Upper A r s2 σ := hs2
    have heq : (ruleBackward op xs g (some ⟨some σ, μ, some gr⟩) (some k) a).run s
        = (LINEAR_BACKWARD_RANDOM.exponent [("sigma", σ), ("fan_out", (fans op).2), ("g", g), ("factor", k)] >>=
            fun t1 => LINEAR_BACKWARD_ALIGNED.exponent [("grown", gr), ("fan_out", (fans op).2), ("g", g),
              ("factor", k)] >>= fun t2 => pure [maxList (t1 ++ t2)]).run s := by
      simp [ruleBackward, hk, htr, hst, hroute, need]
    rw [heq] at h
    obtain ⟨t1, s1, h1, h'⟩ := run_bind_ok' _ _ _ _ _ h
    obtain ⟨t2, st2, h2, h''⟩ := run_bind_ok' _ _ _ _ _ h'
    have hout := Prod.mk.inj (ok_pure_inj h'')
    let Q1 : String → ℝ → ℝ := fun nm => if nm = "sigma" then s2 else if nm = "fan_out" then (fun N => n N ^ 2)
      else if nm = "g" then qg else kk
    let Q2 : String → ℝ → ℝ := fun nm => if nm = "grown" then qG else if nm = "fan_out" then (fun N => n N ^ 2)
      else if nm = "g" then qg else kk
    have u1 : UpperSum A r (fun N => max K 0 * (kk N * s2 N * n N * qg N)) t1 := by
      refine exponent_sound _ _ t1 s s1 h1 Q1 ?_ ?_ _ ⟨max K 0, fun N hN => le_of_eq ?_⟩
      · intro _ _ p _ N hN
        simp only [Q1]; split_ifs
        exacts [h0.2.1 N hN, sq_nonneg _, h0.1 N hN, h0.2.2.2 N hN]
      · simp only [LINEAR_BACKWARD_RANDOM, List.mem_singleton, forall_eq, Scaled, List.forall_mem_cons, lookupE, Q1]
        simp
        exact ⟨hs2, upper_count hn, hg, hkk⟩
      · have hn0 : 0 ≤ n N := count_nonneg hn N hN
        congr 1
        simp [claimSum, termProd, LINEAR_BACKWARD_RANDOM, Q1]
        rw [← Real.rpow_natCast, ← Real.rpow_mul hn0]
        norm_num
        ring
    have u2 : UpperSum A r (fun N => max K 0 * (kk N * qG N * n N ^ 2 * qg N)) t2 := by
      refine exponent_sound _ _ t2 s1 st2 h2 Q2 ?_ ?_ _ ⟨max K 0, fun N hN => le_of_eq ?_⟩
      · intro _ _ p _ N hN
        simp only [Q2]; split_ifs
        exacts [h0.2.2.1 N hN, sq_nonneg _, h0.1 N hN, h0.2.2.2 N hN]
      · simp only [LINEAR_BACKWARD_ALIGNED, List.mem_singleton, forall_eq, Scaled, List.forall_mem_cons, lookupE, Q2]
        simp
        exact ⟨hG, upper_count hn, hg, hkk⟩
      · congr 1
        simp [claimSum, termProd, LINEAR_BACKWARD_ALIGNED, Q2]
        ring
    have u := upperSum_append u1 u2 (q := qgx) (fun N hN => by
      have hn0 : 0 ≤ n N := count_nonneg hn N hN
      have p1 : 0 ≤ kk N * s2 N * n N * qg N :=
        mul_nonneg (mul_nonneg (mul_nonneg (h0.2.2.2 N hN) (h0.2.1 N hN)) hn0) (h0.1 N hN)
      have p2 : 0 ≤ kk N * qG N * n N ^ 2 * qg N :=
        mul_nonneg (mul_nonneg (mul_nonneg (h0.2.2.2 N hN) (h0.2.2.1 N hN)) (sq_nonneg _)) (h0.1 N hN)
      calc qgx N ≤ K * (kk N * s2 N * n N * qg N + kk N * qG N * n N ^ 2 * qg N) := hid N hN
        _ ≤ max K 0 * (kk N * s2 N * n N * qg N + kk N * qG N * n N ^ 2 * qg N) :=
            mul_le_mul_of_nonneg_right (le_max_left _ _) (add_nonneg p1 p2)
        _ = _ := by ring)
    have hlen1 := exponent_length _ _ t1 s s1 h1
    obtain ⟨m, hm⟩ := maxList_some (ts := t1 ++ t2) (by
      intro he; rw [List.append_eq_nil_iff] at he; rw [he.1] at hlen1; simp [LINEAR_BACKWARD_RANDOM] at hlen1)
    refine ⟨m, ?_, upper_of_upperSum hr u hm⟩
    rw [← hout.1, hm]

/-- `backward` of an RMS norm or a centred norm, read by a claim `C` of shape g + gain - x (mean(dx²) ≤
    mean(u²)/R², u = gain · dy): the gradient times the gain over the input's RMS. The input RMS enters with
    coefficient -1, so it needs a LOWER bound (`hx`: the input is at least of scale x; the engine passes the forward
    scale, which it treats as exact). -/
theorem backward_norm_ratio_sound (hr : ∀ a, 0 ≤ r a) (C : Claim)
    (hC : C.terms = [[("g", (1 : Rat)), ("gain", (1 : Rat)), ("x", (-1 : Rat))]]) (x g σ : Exp) (s : Effects)
    (out : List (Option Exp)) (s' : Effects)
    (h : ((fun ts => [maxList ts]) <$> C.exponent [("g", g), ("gain", σ), ("x", x)]).run s = .ok (out, s'))
    (qgx qg qw qx : ℝ → ℝ) (hg : Upper A r qg g) (hw : Upper A r qw σ) (hx : Lower A r qx x)
    (h0 : Nonneg qg ∧ Nonneg qw ∧ Nonneg qx) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → qgx N * qx N ≤ K * (qg N * qw N)) : ∃ m, out = [some m] ∧ Upper A r qgx m := by
  obtain ⟨ts, h1, rfl⟩ := run_map_ok _ _ _ _ _ h
  let Q : String → ℝ → ℝ := fun nm => if nm = "g" then qg else if nm = "gain" then qw else qx
  have hq : ∃ K', ∀ N : ℝ, 1 ≤ N → qgx N ≤ K' * claimSum C Q N := by
    refine ⟨K, fun N hN => ?_⟩
    obtain ⟨c, hc, hcx⟩ := hx
    have hxpos : 0 < qx N := lt_of_lt_of_le (mul_pos hc (Real.rpow_pos_of_pos (by linarith) _)) (hcx N hN)
    simp [claimSum, termProd, hC, Q]
    rw [Real.rpow_neg_one, ← div_eq_mul_inv]
    rw [show K * (qg N * (qw N / qx N)) = K * (qg N * qw N) / qx N by ring, le_div_iff₀ hxpos]
    exact hid N hN
  obtain ⟨m, hm, hU⟩ := exponent_sound_max hr _ (by simp [hC]) _ ts s s' h1 Q
    (fun _ _ p _ N hN => by
      simp only [Q]; split_ifs
      exacts [h0.1 N hN, h0.2.1 N hN, h0.2.2 N hN])
    (by
      simp only [hC, List.mem_singleton, forall_eq, Scaled, List.forall_mem_cons, lookupE, Q]
      simp
      exact ⟨hg, hw, hx⟩) qgx hq
  exact ⟨m, by rw [hm], hU⟩

/-- `backward` of an RMS norm: claims.RMS_NORM_BACKWARD (`backward_norm_ratio_sound`). -/
theorem backward_norm_rms_sound (hr : ∀ a, 0 ≤ r a) (op : OpInfo) (hk : op.kind = "norm")
    (hfb : op.floorBound = false) (hl : op.normKind ≠ "l2")
    (hll : op.normKind ≠ "layer") (x : Exp) (xr : List Exp) (g σ : Exp) (μ gr : Option Exp) (factor : Option Exp)
    (a : Assumptions) (s : Effects) (out : List (Option Exp)) (s' : Effects)
    (h : (ruleBackward op (x :: xr) g (some ⟨some σ, μ, gr⟩) factor a).run s = .ok (out, s'))
    (qgx qg qw qx : ℝ → ℝ) (hg : Upper A r qg g) (hw : Upper A r qw σ) (hx : Lower A r qx x)
    (h0 : Nonneg qg ∧ Nonneg qw ∧ Nonneg qx) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → qgx N * qx N ≤ K * (qg N * qw N)) : ∃ m, out = [some m] ∧ Upper A r qgx m := by
  have heq : (ruleBackward op (x :: xr) g (some ⟨some σ, μ, gr⟩) factor a).run s
      = ((fun ts => [maxList ts]) <$> RMS_NORM_BACKWARD.exponent [("g", g), ("gain", σ), ("x", x)]).run s := by
    simp [ruleBackward, hk, hfb, hl, hll, nth, need]
  rw [heq] at h
  exact backward_norm_ratio_sound hr _ (by simp [RMS_NORM_BACKWARD]) x g σ s out s' h qgx qg qw qx hg hw hx h0 K hid

/-- `backward` of a centred norm (LayerNorm): claims.LAYER_NORM_BACKWARD (`backward_norm_ratio_sound`, x the centred
    input's scale). -/
theorem backward_norm_layer_sound (hr : ∀ a, 0 ≤ r a) (op : OpInfo) (hk : op.kind = "norm")
    (hfb : op.floorBound = false)
    (hl : op.normKind = "layer") (x : Exp) (xr : List Exp) (g σ : Exp) (μ gr : Option Exp) (factor : Option Exp)
    (a : Assumptions) (s : Effects) (out : List (Option Exp)) (s' : Effects)
    (h : (ruleBackward op (x :: xr) g (some ⟨some σ, μ, gr⟩) factor a).run s = .ok (out, s'))
    (qgx qg qw qx : ℝ → ℝ) (hg : Upper A r qg g) (hw : Upper A r qw σ) (hx : Lower A r qx x)
    (h0 : Nonneg qg ∧ Nonneg qw ∧ Nonneg qx) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → qgx N * qx N ≤ K * (qg N * qw N)) : ∃ m, out = [some m] ∧ Upper A r qgx m := by
  have heq : (ruleBackward op (x :: xr) g (some ⟨some σ, μ, gr⟩) factor a).run s
      = ((fun ts => [maxList ts]) <$> LAYER_NORM_BACKWARD.exponent [("g", g), ("gain", σ), ("x", x)]).run s := by
    simp [ruleBackward, hk, hfb, hl, nth, need]
  rw [heq] at h
  exact backward_norm_ratio_sound hr _ (by simp [LAYER_NORM_BACKWARD]) x g σ s out s' h qgx qg qw qx hg hw hx h0 K hid

/-- `backward` of the causal softmax: claims.SOFTMAX_DERIVATIVE (spread attention: Σ_k dS_k² ≤ e^{4M} Σ_k v_k²/K²,
    so the score gradient's mean square is ≤ K' qg/n² for n = N^keys keys; `hid`). `hid` is essentially the
    conclusion: it is the claim's spread-attention bound, an assumption (bounded score range) that the rules do not
    check (see `forward_softmax_sound`). -/
theorem backward_softmax_sound (hr : ∀ a, 0 ≤ r a) (op : OpInfo) (hk : op.kind = "softmax") (kx : Exp)
    (hkeys : op.keys = some kx) (xs : List Exp) (g : Exp) (p : Option ParamScales) (factor : Option Exp)
    (a : Assumptions) (s : Effects) (out : List (Option Exp)) (s' : Effects)
    (h : (ruleBackward op xs g p factor a).run s = .ok (out, s')) (qgx qg n : ℝ → ℝ) (hg : Upper A r qg g)
    (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r kx) (h0 : Nonneg qg) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → qgx N * n N ^ 2 ≤ K * qg N) : ∃ m, out = [some m] ∧ Upper A r qgx m := by
  have heq : (ruleBackward op xs g p factor a).run s
      = ((fun ts => [Exp.maxList ts]) <$> SOFTMAX_DERIVATIVE.exponent [("v", g), ("keys", kx)]).run s := by
    simp [ruleBackward, hk, hkeys, nth, need]
  rw [heq] at h
  obtain ⟨ts, h1, rfl⟩ := run_map_ok _ _ _ _ _ h
  let Q : String → ℝ → ℝ := fun nm => if nm = "v" then qg else (fun N => n N ^ 2)
  have hq : ∃ K', ∀ N : ℝ, 1 ≤ N → qgx N ≤ K' * claimSum SOFTMAX_DERIVATIVE Q N := by
    refine ⟨K, fun N hN => ?_⟩
    have hnpos : 0 < n N := by rw [hn N hN]; exact Real.rpow_pos_of_pos (by linarith) _
    have hsq : 0 < n N ^ 2 := by positivity
    simp [claimSum, termProd, SOFTMAX_DERIVATIVE, Q]
    rw [Real.rpow_neg_one, ← div_eq_mul_inv]
    rw [show K * (qg N / n N ^ 2) = K * qg N / n N ^ 2 by ring, le_div_iff₀ hsq]
    exact hid N hN
  obtain ⟨m, hm, hU⟩ := exponent_sound_max hr _ (by simp [SOFTMAX_DERIVATIVE]) _ ts s s' h1 Q
    (fun _ _ p _ N hN => by
      simp only [Q]; split_ifs
      exacts [h0 N hN, sq_nonneg _])
    (by
      simp only [SOFTMAX_DERIVATIVE, List.mem_singleton, forall_eq, Scaled, List.forall_mem_cons, lookupE, Q]
      simp
      exact ⟨hg, lower_count hn⟩) qgx hq
  · have hlen := exponent_length _ _ ts s s' h1
    simp [SOFTMAX_DERIVATIVE] at hlen
    obtain ⟨t, rfl⟩ := List.length_eq_one_iff.mp hlen
    simp [maxList] at hm
    subst hm
    exact ⟨t, by simp [maxList], hU⟩

/-- `backward` of `mul`: claims.MUL_BACKWARD, E[(dy · other)²] = E[dy²] E[other²] (gradient independent of the
    other factor): to the first factor g + b, to the second g + a. -/
theorem backward_mul_sound (op : OpInfo) (hk : op.kind = "mul") (x y : Exp) (xr : List Exp) (g : Exp)
    (p : Option ParamScales) (factor : Option Exp) (a : Assumptions) (s : Effects) (out : List (Option Exp))
    (s' : Effects) (h : (ruleBackward op (x :: y :: xr) g p factor a).run s = .ok (out, s'))
    (qgx qgy qg qx qy : ℝ → ℝ) (hg : Upper A r qg g) (hx : Upper A r qx x) (hy : Upper A r qy y)
    (h0 : Nonneg qg ∧ Nonneg qx ∧ Nonneg qy)
    (hidx : ∀ N : ℝ, 1 ≤ N → qgx N = qg N * qy N) (hidy : ∀ N : ℝ, 1 ≤ N → qgy N = qg N * qx N) :
    ∃ mx my, out = [some mx, some my] ∧ Upper A r qgx mx ∧ Upper A r qgy my := by
  simp [ruleBackward, hk, nth, need, Claim.exponent, Claim.termValue, MUL_BACKWARD] at h
  obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
  obtain ⟨Cg, hCg0, hCg⟩ := upper_nonneg_const hg
  obtain ⟨Cx, hCx0, hCx⟩ := upper_nonneg_const hx
  obtain ⟨Cy, hCy0, hCy⟩ := upper_nonneg_const hy
  refine ⟨_, _, rfl, ⟨Cg * Cy, fun N hN => ?_⟩, ⟨Cg * Cx, fun N hN => ?_⟩⟩
  · have hN0 : 0 < N := by linarith
    rw [hidx N hN]
    simp only [List.foldl_nil, val_add, val_one, zero_add]
    calc qg N * qy N ≤ (Cg * N ^ (2 * val A r g)) * (Cy * N ^ (2 * val A r y)) :=
          mul_le_mul (hCg N hN) (hCy N hN) (h0.2.2 N hN) (mul_nonneg hCg0 (Real.rpow_nonneg hN0.le _))
      _ = _ := by rw [mul_add, Real.rpow_add hN0]; ring
  · have hN0 : 0 < N := by linarith
    rw [hidy N hN]
    simp only [List.foldl_nil, val_add, val_one, zero_add]
    calc qg N * qx N ≤ (Cg * N ^ (2 * val A r g)) * (Cx * N ^ (2 * val A r x)) :=
          mul_le_mul (hCg N hN) (hCx N hN) (h0.2.1 N hN) (mul_nonneg hCg0 (Real.rpow_nonneg hN0.le _))
      _ = _ := by rw [mul_add, Real.rpow_add hN0]; ring

/-- `backward` of a (pre-norm) residual: claims.ADD_BACKWARD to the stream (dy) and claims.RESIDUAL_BACKWARD to the
    branch (factor · dy, ms = k² ms(dy)). -/
theorem backward_residual_sound (op : OpInfo) (hk : op.kind = "residual") (hn : op.normalized = false)
    (xs : List Exp) (g k : Exp) (p : Option ParamScales) (a : Assumptions) (s : Effects) (out : List (Option Exp))
    (s' : Effects) (h : (ruleBackward op xs g p (some k) a).run s = .ok (out, s'))
    (qgs qgb qg kk : ℝ → ℝ) (hg : Upper A r qg g) (hkk : Upper A r kk k) (h0 : Nonneg qg ∧ Nonneg kk)
    (hids : ∀ N : ℝ, 1 ≤ N → qgs N = qg N) (hidb : ∀ N : ℝ, 1 ≤ N → qgb N = kk N * qg N) :
    ∃ ms mb, out = [some ms, some mb] ∧ Upper A r qgs ms ∧ Upper A r qgb mb := by
  simp [ruleBackward, hk, hn, need, residualFactor, Claim.exponent, Claim.termValue, ADD_BACKWARD,
    RESIDUAL_BACKWARD] at h
  obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
  obtain ⟨Cg, hCg0, hCg⟩ := upper_nonneg_const hg
  obtain ⟨Ck, hCk0, hCk⟩ := upper_nonneg_const hkk
  refine ⟨_, _, rfl, ⟨Cg, fun N hN => ?_⟩, ⟨Ck * Cg, fun N hN => ?_⟩⟩
  · rw [hids N hN]; simpa using hCg N hN
  · have hN0 : 0 < N := by linarith
    rw [hidb N hN]
    simp only [List.foldl_nil, val_add, val_one, zero_add]
    calc kk N * qg N ≤ (Ck * N ^ (2 * val A r k)) * (Cg * N ^ (2 * val A r g)) :=
          mul_le_mul (hCk N hN) (hCg N hN) (h0.1 N hN) (mul_nonneg hCk0 (Real.rpow_nonneg hN0.le _))
      _ = _ := by rw [mul_add, Real.rpow_add hN0]; ring

end TensorEngine.Rules
