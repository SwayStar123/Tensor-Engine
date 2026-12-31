/- Soundness of the model's forward rules (`Rules.forward`), op by op: if the op's claim holds for the real quantities
   (stated as the hypothesis `hid`, the claim's identity or bound read at every N) and the inputs have the scales the
   model is given, then the output has the scale the model computes (the max of its terms).

   Quantities are second moments (mean squares) as functions of N, or squares of sizes and multipliers; sizes are
   exact powers N^(val size). Each theorem is about the model function itself, which
   tests/test_rulecheck_differential.py shows equal to `tensor_engine/rules.py` on real derivations. -/
import TensorEngine.Proofs.RuleCheck.ForwardBasic
import TensorEngine.Proofs.RuleCheck.GenRules
import TensorEngine.Rules.Forward

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

/-! ### linear -/

/-- `forward` of a linear op at init (random part present): claims.LINEAR_INIT_FORWARD,
    E[y_i^2] = k^2 s^2 Σ_j E[x_j^2] = kk · s2 · (n · mx) with n = fan_in inputs of mean square mx. -/
theorem forward_linear_init_sound (hr : ∀ a, 0 ≤ r a) (op : OpInfo) (hk : op.kind = "linear") (x σ k : Exp)
    (rest : List Exp) (μ g : Option Exp) (ctx : Ctx) (hf : ctx.factor = some k)
    (hcoh : initCoherent op ctx.assumptions = false) (s : Effects) (ts : List Exp)
    (s' : Effects) (h : (forwardPrim op (x :: rest) (some ⟨some σ, μ, g⟩) ctx).run s = .ok (ts, s'))
    (qy s2 mx kk n : ℝ → ℝ) (hs2 : Upper A r s2 σ) (hmx : Upper A r mx x) (hkk : Upper A r kk k)
    (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r (fans op).1) (h0 : Nonneg s2 ∧ Nonneg mx ∧ Nonneg kk) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → qy N ≤ K * (kk N * s2 N * (n N * mx N))) :
    ∃ m, maxList ts = some m ∧ Upper A r qy m := by
  have heq : (forwardPrim op (x :: rest) (some ⟨some σ, μ, g⟩) ctx).run s
      = (LINEAR_INIT_FORWARD.exponent [("sigma", σ), ("fan_in", (fans op).1), ("x", x), ("factor", k)]).run s := by
    simp [forwardPrim, hk, hf, hcoh, nth, need, ctxFactor]
  rw [heq] at h
  let Q : String → ℝ → ℝ := fun nm => if nm = "sigma" then s2 else if nm = "fan_in" then (fun N => n N ^ 2)
    else if nm = "x" then mx else kk
  refine exponent_sound_max hr _ (by simp [LINEAR_INIT_FORWARD]) _ ts s s' h Q ?_ ?_ qy ?_
  · simp only [LINEAR_INIT_FORWARD, List.mem_singleton, forall_eq, List.forall_mem_cons, Q]
    simp
    exact ⟨h0.1, fun N _ => sq_nonneg _, h0.2.1, h0.2.2⟩
  · simp only [LINEAR_INIT_FORWARD, List.mem_singleton, forall_eq, Scaled, List.forall_mem_cons, lookupE, Q]
    simp
    exact ⟨hs2, upper_count hn, hmx, hkk⟩
  · refine ⟨K, fun N hN => (hid N hN).trans_eq ?_⟩
    have hn0 : 0 ≤ n N := count_nonneg hn N hN
    congr 1
    simp [claimSum, termProd, LINEAR_INIT_FORWARD, Q]
    rw [← Real.rpow_natCast, ← Real.rpow_mul hn0]
    norm_num
    ring

/-- `forward` of a linear op whose input carries the weight's own row (init-coherent under weight reuse):
    claims.LINEAR_INIT_COHERENT, E[y_i] = k c n s² and E[y_i²] = k² (c² (n m4 + n (n-1) s⁴) + s² Σ_j E[z_j²]); with
    m4 ≤ M s⁴, c² s² ≤ qx and Σ_j E[z_j²] ≤ n qx this is ≤ K kk s2 n² qx (`hid`): a coherent (LLN) sum, fan_in
    instead of fan_in/2. Coherent along its whole used fan-in, or a lookup (`hwhole`); the partial branch is not
    covered here. -/
theorem forward_linear_coherent_sound (hr : ∀ a, 0 ≤ r a) (op : OpInfo) (hk : op.kind = "linear") (x σ k : Exp)
    (rest : List Exp) (μ g : Option Exp) (ctx : Ctx) (hf : ctx.factor = some k)
    (hcoh : initCoherent op ctx.assumptions = true)
    (hwhole : op.selects = true ∨
      (if op.transpose then op.paramFanOut else op.paramFanIn).le (coherentSizeOf op ctx.assumptions) = true)
    (s : Effects) (ts : List Exp) (s' : Effects)
    (h : (forwardPrim op (x :: rest) (some ⟨some σ, μ, g⟩) ctx).run s = .ok (ts, s'))
    (qy s2 mx kk n : ℝ → ℝ) (hs2 : Upper A r s2 σ) (hmx : Upper A r mx x) (hkk : Upper A r kk k)
    (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r (fans op).1) (h0 : Nonneg s2 ∧ Nonneg mx ∧ Nonneg kk) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → qy N ≤ K * (kk N * s2 N * (n N ^ 2 * mx N))) :
    ∃ m, maxList ts = some m ∧ Upper A r qy m := by
  have heq : (forwardPrim op (x :: rest) (some ⟨some σ, μ, g⟩) ctx).run s
      = (LINEAR_INIT_COHERENT.exponent [("sigma", σ), ("fan_in", (fans op).1), ("x", x), ("factor", k)]).run s := by
    rcases hwhole with hsel | hle
    · simp [forwardPrim, hk, hf, hcoh, hsel, nth, need, ctxFactor]
    · simp [forwardPrim, hk, hf, hcoh, hle, eval_linearUsedFanIn, oneTerm, nth, need, ctxFactor]
  rw [heq] at h
  let Q : String → ℝ → ℝ := fun nm => if nm = "sigma" then s2 else if nm = "fan_in" then (fun N => n N ^ 2)
    else if nm = "x" then mx else kk
  refine exponent_sound_max hr _ (by simp [LINEAR_INIT_COHERENT]) _ ts s s' h Q ?_ ?_ qy ?_
  · simp only [LINEAR_INIT_COHERENT, List.mem_singleton, forall_eq, List.forall_mem_cons, Q]
    simp
    exact ⟨h0.1, fun N _ => sq_nonneg _, h0.2.1, h0.2.2⟩
  · simp only [LINEAR_INIT_COHERENT, List.mem_singleton, forall_eq, Scaled, List.forall_mem_cons, lookupE, Q]
    simp
    exact ⟨hs2, upper_count hn, hmx, hkk⟩
  · refine ⟨K, fun N hN => (hid N hN).trans_eq ?_⟩
    congr 1
    simp [claimSum, termProd, LINEAR_INIT_COHERENT, Q]
    ring

/-- `forward` of a zero-initialised linear op whose updates are aligned (`update_alignment` "aligned"):
    claims.LINEAR_ZERO_INIT_GROWN with the aligned gain fan_in (claims.ALIGNED_UPDATE_ACTION): the grown weight acts as
    one aligned update, y_i = k A_i ‖x‖², so E[y_i²] ≤ K · kk · qG · n² · mx with qG the grown entries' second moment
    (A_i x_j) and n = fan_in. -/
theorem forward_linear_zero_init_aligned_sound (hr : ∀ a, 0 ≤ r a) (op : OpInfo) (hk : op.kind = "linear")
    (ctx : Ctx) (hst : structureOf op ctx.assumptions = pure "aligned") (rk : Option RankSetting)
    (hrank : rankOf op ctx.assumptions = pure rk)
    (x k gr : Exp) (rest : List Exp) (μ : Option Exp) (hf : ctx.factor = some k) (s : Effects) (ts : List Exp)
    (s' : Effects) (h : (forwardPrim op (x :: rest) (some ⟨none, μ, some gr⟩) ctx).run s = .ok (ts, s'))
    (qy qG mx kk n : ℝ → ℝ) (hG : Upper A r qG gr) (hmx : Upper A r mx x) (hkk : Upper A r kk k)
    (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r (fans op).1) (h0 : Nonneg qG ∧ Nonneg mx ∧ Nonneg kk) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → qy N ≤ K * (kk N * qG N * n N ^ 2 * mx N)) :
    ∃ m, maxList ts = some m ∧ Upper A r qy m := by
  have heq : (forwardPrim op (x :: rest) (some ⟨none, μ, some gr⟩) ctx).run s
      = (LINEAR_ZERO_INIT_GROWN.exponent [("grown", gr), ("gain", (fans op).1.smul 1), ("x", x),
          ("factor", k)]).run s := by
    simp [forwardPrim, hk, hf, nth, need, ctxFactor, hst, hrank, linearUpdateGains, selectedLinearGains, updateGains,
      ALIGNED_UPDATE_ACTION, Claim.coef]
  rw [heq] at h
  let Q : String → ℝ → ℝ := fun nm => if nm = "grown" then qG else if nm = "gain" then (fun N => n N ^ 2)
    else if nm = "x" then mx else kk
  have hn' : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r ((fans op).1.smul 1) := fun N hN => by simpa using hn N hN
  refine exponent_sound_max hr _ (by simp [LINEAR_ZERO_INIT_GROWN]) _ ts s s' h Q ?_ ?_ qy ?_
  · simp only [LINEAR_ZERO_INIT_GROWN, List.mem_singleton, forall_eq, List.forall_mem_cons, Q]
    simp
    exact ⟨h0.1, fun N _ => sq_nonneg _, h0.2.1, h0.2.2⟩
  · simp only [LINEAR_ZERO_INIT_GROWN, List.mem_singleton, forall_eq, Scaled, List.forall_mem_cons, lookupE, Q]
    simp
    exact ⟨hG, upper_count hn', hmx, hkk⟩
  · refine ⟨K, fun N hN => (hid N hN).trans_eq ?_⟩
    congr 1
    simp [claimSum, termProd, LINEAR_ZERO_INIT_GROWN, Q]
    ring

/-! ### sums: bias, add, offset -/

/-- `forward` of a bias with a random init part: claims.ADD_FORWARD, E[(X + B)²] = E[X²] + E[B²] for orthogonal
    entries (or ≤ 2 (E[X²] + E[B²]) for any: claims.ADD_BOUND; either bound suffices: `hid` is ≤ K (…)). -/
theorem forward_bias_sound (hr : ∀ a, 0 ≤ r a) (op : OpInfo) (hk : op.kind = "bias") (x σ : Exp) (rest : List Exp)
    (μ g : Option Exp) (ctx : Ctx) (s : Effects) (ts : List Exp) (s' : Effects)
    (h : (forwardPrim op (x :: rest) (some ⟨some σ, μ, g⟩) ctx).run s = .ok (ts, s'))
    (qy qx qb : ℝ → ℝ) (hx : Upper A r qx x) (hb : Upper A r qb σ) (h0 : Nonneg qx ∧ Nonneg qb) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → qy N ≤ K * (qx N + qb N)) : ∃ m, maxList ts = some m ∧ Upper A r qy m := by
  have heq : (forwardPrim op (x :: rest) (some ⟨some σ, μ, g⟩) ctx).run s
      = (ADD_FORWARD.exponent [("a", x), ("b", σ)]).run s := by simp [forwardPrim, hk, nth, need]
  rw [heq] at h
  let Q : String → ℝ → ℝ := fun nm => if nm = "a" then qx else qb
  refine exponent_sound_max hr _ (by simp [ADD_FORWARD]) _ ts s s' h Q ?_ ?_ qy ?_
  · simp only [ADD_FORWARD, List.mem_cons, List.mem_singleton, forall_eq_or_imp, forall_eq, List.forall_mem_cons, Q]
    simp; exact ⟨h0.1, h0.2⟩
  · simp only [ADD_FORWARD, List.mem_cons, forall_eq_or_imp, Scaled, List.forall_mem_cons, lookupE, Q]
    simp; exact ⟨hx, hb⟩
  · exact ⟨K, fun N hN => (hid N hN).trans_eq (by simp [claimSum, termProd, ADD_FORWARD, Q])⟩

/-- `forward` of a zero-initialised bias: the downstream ops see its grown size (claims.ADD_FORWARD with b = grown). -/
theorem forward_bias_zero_sound (hr : ∀ a, 0 ≤ r a) (op : OpInfo) (hk : op.kind = "bias") (x gr : Exp)
    (rest : List Exp) (μ : Option Exp) (ctx : Ctx) (s : Effects) (ts : List Exp) (s' : Effects)
    (h : (forwardPrim op (x :: rest) (some ⟨none, μ, some gr⟩) ctx).run s = .ok (ts, s'))
    (qy qx qb : ℝ → ℝ) (hx : Upper A r qx x) (hb : Upper A r qb gr) (h0 : Nonneg qx ∧ Nonneg qb) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → qy N ≤ K * (qx N + qb N)) : ∃ m, maxList ts = some m ∧ Upper A r qy m := by
  have heq : (forwardPrim op (x :: rest) (some ⟨none, μ, some gr⟩) ctx).run s
      = (ADD_FORWARD.exponent [("a", x), ("b", gr)]).run s := by simp [forwardPrim, hk, nth, need]
  rw [heq] at h
  let Q : String → ℝ → ℝ := fun nm => if nm = "a" then qx else qb
  refine exponent_sound_max hr _ (by simp [ADD_FORWARD]) _ ts s s' h Q ?_ ?_ qy ?_
  · simp only [ADD_FORWARD, List.mem_cons, List.mem_singleton, forall_eq_or_imp, forall_eq, List.forall_mem_cons, Q]
    simp; exact ⟨h0.1, h0.2⟩
  · simp only [ADD_FORWARD, List.mem_cons, forall_eq_or_imp, Scaled, List.forall_mem_cons, lookupE, Q]
    simp; exact ⟨hx, hb⟩
  · exact ⟨K, fun N hN => (hid N hN).trans_eq (by simp [claimSum, termProd, ADD_FORWARD, Q])⟩

/-- `forward` of `add`: claims.ADD_FORWARD (orthogonal parts), or both inputs' terms where the core shows no
    orthogonality (`ctx.moment`: the joint reading, stated under `init sum separation`). -/
theorem forward_add_sound (hr : ∀ a, 0 ≤ r a) (op : OpInfo) (hk : op.kind = "add") (x y : Exp) (rest : List Exp)
    (p : Option ParamScales) (ctx : Ctx) (s : Effects) (ts : List Exp) (s' : Effects)
    (h : (forwardPrim op (x :: y :: rest) p ctx).run s = .ok (ts, s'))
    (qz qx qy : ℝ → ℝ) (hx : Upper A r qx x) (hy : Upper A r qy y) (h0 : Nonneg qx ∧ Nonneg qy) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → qz N ≤ K * (qx N + qy N)) : ∃ m, maxList ts = some m ∧ Upper A r qz m := by
  by_cases hm : ctx.moment = "orthogonal addends" ∨ ctx.moment = "unread"
  swap
  · have heq : (forwardPrim op (x :: y :: rest) p ctx).run s = (pure [x, y] : RuleM (List Exp)).run s := by
      simp [forwardPrim, hk, nth, need, if_neg hm]
    rw [heq] at h
    have hts : ts = [x, y] := by
      have h' : (Except.ok ([x, y], s) : Except String (List Exp × Effects)) = .ok (ts, s') := h
      cases h'
      rfl
    subst hts
    obtain ⟨m, hmax⟩ := maxList_some (ts := [x, y]) (by simp)
    refine ⟨m, hmax, upper_of_upperSum hr ?_ hmax⟩
    obtain ⟨Cx, hCx⟩ := hx
    obtain ⟨Cy, hCy⟩ := hy
    refine ⟨max K 0 * (max Cx 0 + max Cy 0), fun N hN => ?_⟩
    have ha : 0 ≤ N ^ (2 * val A r x) := Real.rpow_nonneg (by linarith) _
    have hb : 0 ≤ N ^ (2 * val A r y) := Real.rpow_nonneg (by linarith) _
    have hqx := h0.1 N hN
    have hqy := h0.2 N hN
    have hx' : qx N ≤ max Cx 0 * N ^ (2 * val A r x) :=
      (hCx N hN).trans (mul_le_mul_of_nonneg_right (le_max_left _ _) ha)
    have hy' : qy N ≤ max Cy 0 * N ^ (2 * val A r y) :=
      (hCy N hN).trans (mul_le_mul_of_nonneg_right (le_max_left _ _) hb)
    have hK : K * (qx N + qy N) ≤ max K 0 * (qx N + qy N) :=
      mul_le_mul_of_nonneg_right (le_max_left _ _) (by linarith)
    have hcx : 0 ≤ max Cx 0 := le_max_right _ _
    have hcy : 0 ≤ max Cy 0 := le_max_right _ _
    have hk0 : 0 ≤ max K 0 := le_max_right _ _
    simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero]
    calc qz N ≤ max K 0 * (qx N + qy N) := (hid N hN).trans hK
      _ ≤ max K 0 * (max Cx 0 * N ^ (2 * val A r x) + max Cy 0 * N ^ (2 * val A r y)) :=
          mul_le_mul_of_nonneg_left (add_le_add hx' hy') hk0
      _ ≤ max K 0 * (max Cx 0 + max Cy 0) * (N ^ (2 * val A r x) + N ^ (2 * val A r y)) := by
          rw [mul_assoc]; apply mul_le_mul_of_nonneg_left _ hk0; nlinarith
  have heq : (forwardPrim op (x :: y :: rest) p ctx).run s = (ADD_FORWARD.exponent [("a", x), ("b", y)]).run s := by
    simp [forwardPrim, hk, nth, need, if_pos hm]
  rw [heq] at h
  let Q : String → ℝ → ℝ := fun nm => if nm = "a" then qx else qy
  refine exponent_sound_max hr _ (by simp [ADD_FORWARD]) _ ts s s' h Q ?_ ?_ qz ?_
  · simp only [ADD_FORWARD, List.mem_cons, List.mem_singleton, forall_eq_or_imp, forall_eq, List.forall_mem_cons, Q]
    simp; exact ⟨h0.1, h0.2⟩
  · simp only [ADD_FORWARD, List.mem_cons, forall_eq_or_imp, Scaled, List.forall_mem_cons, lookupE, Q]
    simp; exact ⟨hx, hy⟩
  · exact ⟨K, fun N hN => (hid N hN).trans_eq (by simp [claimSum, termProd, ADD_FORWARD, Q])⟩

/-- `forward` of `offset` (x + c, c an O(1) constant): claims.ADD_FORWARD with b = ONE; `qc` is c², bounded. -/
theorem forward_offset_sound (hr : ∀ a, 0 ≤ r a) (op : OpInfo) (hk : op.kind = "offset") (x : Exp) (rest : List Exp)
    (p : Option ParamScales) (ctx : Ctx) (s : Effects) (ts : List Exp) (s' : Effects)
    (h : (forwardPrim op (x :: rest) p ctx).run s = .ok (ts, s'))
    (qy qx qc : ℝ → ℝ) (hx : Upper A r qx x) (hc : Upper A r qc Exp.one) (h0 : Nonneg qx ∧ Nonneg qc) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → qy N ≤ K * (qx N + qc N)) : ∃ m, maxList ts = some m ∧ Upper A r qy m := by
  have heq : (forwardPrim op (x :: rest) p ctx).run s = (ADD_FORWARD.exponent [("a", x), ("b", Exp.one)]).run s := by
    simp [forwardPrim, hk, nth, need]
  rw [heq] at h
  let Q : String → ℝ → ℝ := fun nm => if nm = "a" then qx else qc
  refine exponent_sound_max hr _ (by simp [ADD_FORWARD]) _ ts s s' h Q ?_ ?_ qy ?_
  · simp only [ADD_FORWARD, List.mem_cons, List.mem_singleton, forall_eq_or_imp, forall_eq, List.forall_mem_cons, Q]
    simp; exact ⟨h0.1, h0.2⟩
  · simp only [ADD_FORWARD, List.mem_cons, forall_eq_or_imp, Scaled, List.forall_mem_cons, lookupE, Q]
    simp; exact ⟨hx, hc⟩
  · exact ⟨K, fun N hN => (hid N hN).trans_eq (by simp [claimSum, termProd, ADD_FORWARD, Q])⟩

/-! ### products: gain, scale, mul -/

/-- `forward` of a learned gain: claims.GAIN_FORWARD, ms(x w) ≤ hi · ms(x) for w_i² ≤ hi (`qw` bounds the gain's
    squared entries). -/
theorem forward_gain_sound (hr : ∀ a, 0 ≤ r a) (op : OpInfo) (hk : op.kind = "gain") (x σ : Exp) (rest : List Exp)
    (μ g : Option Exp) (ctx : Ctx) (s : Effects) (ts : List Exp) (s' : Effects)
    (h : (forwardPrim op (x :: rest) (some ⟨some σ, μ, g⟩) ctx).run s = .ok (ts, s'))
    (qy qx qw : ℝ → ℝ) (hx : Upper A r qx x) (hw : Upper A r qw σ) (h0 : Nonneg qx ∧ Nonneg qw) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → qy N ≤ K * (qw N * qx N)) : ∃ m, maxList ts = some m ∧ Upper A r qy m := by
  have heq : (forwardPrim op (x :: rest) (some ⟨some σ, μ, g⟩) ctx).run s
      = (GAIN_FORWARD.exponent [("sigma", σ), ("x", x)]).run s := by simp [forwardPrim, hk, nth, need]
  rw [heq] at h
  let Q : String → ℝ → ℝ := fun nm => if nm = "sigma" then qw else qx
  refine exponent_sound_max hr _ (by simp [GAIN_FORWARD]) _ ts s s' h Q ?_ ?_ qy ?_
  · simp only [GAIN_FORWARD, List.mem_singleton, forall_eq, List.forall_mem_cons, Q]
    simp; exact ⟨h0.2, h0.1⟩
  · simp only [GAIN_FORWARD, List.mem_singleton, forall_eq, Scaled, List.forall_mem_cons, lookupE, Q]
    simp; exact ⟨hw, hx⟩
  · exact ⟨K, fun N hN => (hid N hN).trans_eq (by simp [claimSum, termProd, GAIN_FORWARD, Q])⟩

/-- `forward` of `scale` (a fixed or derived multiplier k, `kk` = k²): claims.GAIN_FORWARD, ms(c x) = c² ms(x). -/
theorem forward_scale_sound (hr : ∀ a, 0 ≤ r a) (op : OpInfo) (hk : op.kind = "scale") (x k : Exp) (rest : List Exp)
    (p : Option ParamScales) (ctx : Ctx) (hf : ctx.factor = some k) (s : Effects) (ts : List Exp) (s' : Effects)
    (h : (forwardPrim op (x :: rest) p ctx).run s = .ok (ts, s'))
    (qy qx kk : ℝ → ℝ) (hx : Upper A r qx x) (hkk : Upper A r kk k) (h0 : Nonneg qx ∧ Nonneg kk) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → qy N ≤ K * (kk N * qx N)) : ∃ m, maxList ts = some m ∧ Upper A r qy m := by
  have heq : (forwardPrim op (x :: rest) p ctx).run s = (GAIN_FORWARD.exponent [("sigma", k), ("x", x)]).run s := by
    simp [forwardPrim, hk, hf, nth, need, ctxFactor]
  rw [heq] at h
  let Q : String → ℝ → ℝ := fun nm => if nm = "sigma" then kk else qx
  refine exponent_sound_max hr _ (by simp [GAIN_FORWARD]) _ ts s s' h Q ?_ ?_ qy ?_
  · simp only [GAIN_FORWARD, List.mem_singleton, forall_eq, List.forall_mem_cons, Q]
    simp; exact ⟨h0.2, h0.1⟩
  · simp only [GAIN_FORWARD, List.mem_singleton, forall_eq, Scaled, List.forall_mem_cons, lookupE, Q]
    simp; exact ⟨hkk, hx⟩
  · exact ⟨K, fun N hN => (hid N hN).trans_eq (by simp [claimSum, termProd, GAIN_FORWARD, Q])⟩

/-- `forward` of `mul`: claims.MUL_FORWARD, or claims.MONOMIAL_EXPONENT where the core shows no independence
    (`ctx.moment`). The bound E[(XY)²] ≤ K E[X²] E[Y²] is a hypothesis: independence gives it with K = 1, the
    monomial's moment premises in general. -/
theorem forward_mul_sound (hr : ∀ a, 0 ≤ r a) (op : OpInfo) (hk : op.kind = "mul") (x y : Exp) (rest : List Exp)
    (p : Option ParamScales) (ctx : Ctx) (s : Effects) (ts : List Exp) (s' : Effects)
    (h : (forwardPrim op (x :: y :: rest) p ctx).run s = .ok (ts, s'))
    (qz qx qy : ℝ → ℝ) (hx : Upper A r qx x) (hy : Upper A r qy y) (h0 : Nonneg qx ∧ Nonneg qy)
    (K : ℝ) (hid : ∀ N : ℝ, 1 ≤ N → qz N ≤ K * (qx N * qy N)) : ∃ m, maxList ts = some m ∧ Upper A r qz m := by
  by_cases hm : ctx.moment = "independent product factors" ∨ ctx.moment = "unread"
  swap
  · have heq : (forwardPrim op (x :: y :: rest) p ctx).run s
        = (MONOMIAL_EXPONENT.exponent [("partial", x), ("factor", y)]).run s := by
      simp [forwardPrim, hk, nth, need, if_neg hm]
    rw [heq] at h
    let Q : String → ℝ → ℝ := fun nm => if nm = "partial" then qx else qy
    refine exponent_sound_max hr _ (by simp [MONOMIAL_EXPONENT]) _ ts s s' h Q ?_ ?_ qz ?_
    · simp only [MONOMIAL_EXPONENT, List.mem_singleton, forall_eq, List.forall_mem_cons, Q]
      simp; exact ⟨h0.1, h0.2⟩
    · simp only [MONOMIAL_EXPONENT, List.mem_singleton, forall_eq, Scaled, List.forall_mem_cons, lookupE, Q]
      simp; exact ⟨hx, hy⟩
    · exact ⟨K, fun N hN => (hid N hN).trans_eq (by simp [claimSum, termProd, MONOMIAL_EXPONENT, Q])⟩
  have heq : (forwardPrim op (x :: y :: rest) p ctx).run s = (MUL_FORWARD.exponent [("a", x), ("b", y)]).run s := by
    simp [forwardPrim, hk, nth, need, if_pos hm]
  rw [heq] at h
  let Q : String → ℝ → ℝ := fun nm => if nm = "a" then qx else qy
  refine exponent_sound_max hr _ (by simp [MUL_FORWARD]) _ ts s s' h Q ?_ ?_ qz ?_
  · simp only [MUL_FORWARD, List.mem_singleton, forall_eq, List.forall_mem_cons, Q]
    simp; exact ⟨h0.1, h0.2⟩
  · simp only [MUL_FORWARD, List.mem_singleton, forall_eq, Scaled, List.forall_mem_cons, lookupE, Q]
    simp; exact ⟨hx, hy⟩
  · exact ⟨K, fun N hN => (hid N hN).trans_eq (by simp [claimSum, termProd, MUL_FORWARD, Q])⟩

end TensorEngine.Rules
