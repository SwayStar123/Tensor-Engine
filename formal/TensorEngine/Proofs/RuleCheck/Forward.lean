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
    (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r (fans op).1) (h0 : Nonneg s2 ∧ Nonneg mx ∧ Nonneg kk)
    (hid : ∀ N : ℝ, 1 ≤ N → qy N = kk N * s2 N * (n N * mx N)) :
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
  · refine ⟨1, fun N hN => ?_⟩
    have hn0 : 0 ≤ n N := count_nonneg hn N hN
    simp [claimSum, termProd, LINEAR_INIT_FORWARD, Q, hid N hN]
    rw [← Real.rpow_natCast, ← Real.rpow_mul hn0]
    norm_num
    linarith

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

/-- The max of two terms bounds `K` times the sum of two quantities of their scales. -/
private theorem max2_sound (hr : ∀ a, 0 ≤ r a) {qz qx qy : ℝ → ℝ} {x y : Exp} (hx : Upper A r qx x)
    (hy : Upper A r qy y) (h0 : Nonneg qx ∧ Nonneg qy) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → qz N ≤ K * (qx N + qy N)) : ∃ m, maxList [x, y] = some m ∧ Upper A r qz m := by
  obtain ⟨C1, hC1⟩ := hx
  obtain ⟨C2, hC2⟩ := hy
  refine ⟨_, rfl, upper_of_upperSum (ts := [x, y]) hr ⟨max K 0 * (max C1 0 + max C2 0), fun N hN => ?_⟩ rfl⟩
  have p1 := Real.rpow_nonneg (show (0 : ℝ) ≤ N by linarith) (2 * val A r x)
  have p2 := Real.rpow_nonneg (show (0 : ℝ) ≤ N by linarith) (2 * val A r y)
  have e1 := (hC1 N hN).trans (mul_le_mul_of_nonneg_right (le_max_left C1 0) p1)
  have e2 := (hC2 N hN).trans (mul_le_mul_of_nonneg_right (le_max_left C2 0) p2)
  have hs : qx N + qy N ≤ (max C1 0 + max C2 0) * (N ^ (2 * val A r x) + N ^ (2 * val A r y)) := by
    nlinarith [le_max_right C1 0, le_max_right C2 0]
  simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero]
  calc qz N ≤ K * (qx N + qy N) := hid N hN
    _ ≤ max K 0 * (qx N + qy N) :=
        mul_le_mul_of_nonneg_right (le_max_left K 0) (add_nonneg (h0.1 N hN) (h0.2 N hN))
    _ ≤ max K 0 * ((max C1 0 + max C2 0) * (N ^ (2 * val A r x) + N ^ (2 * val A r y))) :=
        mul_le_mul_of_nonneg_left hs (le_max_right K 0)
    _ = _ := by ring

/-- `forward` of `add`: claims.ADD_FORWARD (orthogonal parts) or claims.ADD_BOUND (any parts); under the joint law
    (`jointLaw`) the max of the two inputs' scales. -/
theorem forward_add_sound (hr : ∀ a, 0 ≤ r a) (op : OpInfo) (hk : op.kind = "add") (x y : Exp) (rest : List Exp)
    (p : Option ParamScales) (ctx : Ctx) (s : Effects) (ts : List Exp) (s' : Effects)
    (h : (forwardPrim op (x :: y :: rest) p ctx).run s = .ok (ts, s'))
    (qz qx qy : ℝ → ℝ) (hx : Upper A r qx x) (hy : Upper A r qy y) (h0 : Nonneg qx ∧ Nonneg qy) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → qz N ≤ K * (qx N + qy N)) : ∃ m, maxList ts = some m ∧ Upper A r qz m := by
  cases hj : ctx.jointLaw
  · have heq : (forwardPrim op (x :: y :: rest) p ctx).run s = (ADD_FORWARD.exponent [("a", x), ("b", y)]).run s := by
      simp [forwardPrim, hk, hj, nth, need]
    rw [heq] at h
    let Q : String → ℝ → ℝ := fun nm => if nm = "a" then qx else qy
    refine exponent_sound_max hr _ (by simp [ADD_FORWARD]) _ ts s s' h Q ?_ ?_ qz ?_
    · simp only [ADD_FORWARD, List.mem_cons, List.mem_singleton, forall_eq_or_imp, forall_eq, List.forall_mem_cons,
        Q]
      simp; exact ⟨h0.1, h0.2⟩
    · simp only [ADD_FORWARD, List.mem_cons, forall_eq_or_imp, Scaled, List.forall_mem_cons, lookupE, Q]
      simp; exact ⟨hx, hy⟩
    · exact ⟨K, fun N hN => (hid N hN).trans_eq (by simp [claimSum, termProd, ADD_FORWARD, Q])⟩
  · simp [forwardPrim, hk, hj, nth, need] at h
    obtain ⟨rfl, -⟩ := Prod.mk.inj (Except.ok.inj h)
    exact max2_sound hr hx hy h0 K hid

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
    (qy qx kk : ℝ → ℝ) (hx : Upper A r qx x) (hkk : Upper A r kk k) (h0 : Nonneg qx ∧ Nonneg kk)
    (hid : ∀ N : ℝ, 1 ≤ N → qy N = kk N * qx N) : ∃ m, maxList ts = some m ∧ Upper A r qy m := by
  have heq : (forwardPrim op (x :: rest) p ctx).run s = (GAIN_FORWARD.exponent [("sigma", k), ("x", x)]).run s := by
    simp [forwardPrim, hk, hf, nth, need, ctxFactor]
  rw [heq] at h
  let Q : String → ℝ → ℝ := fun nm => if nm = "sigma" then kk else qx
  refine exponent_sound_max hr _ (by simp [GAIN_FORWARD]) _ ts s s' h Q ?_ ?_ qy ?_
  · simp only [GAIN_FORWARD, List.mem_singleton, forall_eq, List.forall_mem_cons, Q]
    simp; exact ⟨h0.2, h0.1⟩
  · simp only [GAIN_FORWARD, List.mem_singleton, forall_eq, Scaled, List.forall_mem_cons, lookupE, Q]
    simp; exact ⟨hkk, hx⟩
  · exact ⟨1, fun N hN => by simp [claimSum, termProd, GAIN_FORWARD, Q, hid N hN]⟩

/-- A claim of one term, the product of its two inputs (claims.MUL_FORWARD, claims.MONOMIAL_EXPONENT): `K` times
    the product of their quantities has the sum of their scales. -/
private theorem product_sound (hr : ∀ a, 0 ≤ r a) (c : Claim) (a b : String) (hab : a ≠ b)
    (hc : c.terms = [[(a, 1), (b, 1)]]) (x y : Exp) (ts : List Exp) (s s' : Effects)
    (h : (c.exponent [(a, x), (b, y)]).run s = .ok (ts, s'))
    (qz qx qy : ℝ → ℝ) (hx : Upper A r qx x) (hy : Upper A r qy y) (h0 : Nonneg qx ∧ Nonneg qy) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → qz N ≤ K * (qx N * qy N)) : ∃ m, maxList ts = some m ∧ Upper A r qz m := by
  let Q : String → ℝ → ℝ := fun nm => if nm = a then qx else qy
  refine exponent_sound_max hr c (by simp [hc]) _ ts s s' h Q ?_ ?_ qz ?_
  · simp only [hc, List.mem_singleton, forall_eq, List.forall_mem_cons, Q]
    simp [hab.symm]; exact ⟨h0.1, h0.2⟩
  · simp only [hc, List.mem_singleton, forall_eq, Scaled, List.forall_mem_cons, lookupE, Q]
    simp [hab, hab.symm]; exact ⟨hx, hy⟩
  · exact ⟨K, fun N hN => (hid N hN).trans_eq (by simp [claimSum, termProd, hc, Q, hab.symm])⟩

/-- `forward` of `mul` under the declared law: claims.MUL_FORWARD, E[(XY)²] = E[X²] E[Y²] for independent
    factors. -/
theorem forward_mul_sound (hr : ∀ a, 0 ≤ r a) (op : OpInfo) (hk : op.kind = "mul") (x y : Exp) (rest : List Exp)
    (p : Option ParamScales) (ctx : Ctx) (hj : ctx.jointLaw = false) (s : Effects) (ts : List Exp) (s' : Effects)
    (h : (forwardPrim op (x :: y :: rest) p ctx).run s = .ok (ts, s'))
    (qz qx qy : ℝ → ℝ) (hx : Upper A r qx x) (hy : Upper A r qy y) (h0 : Nonneg qx ∧ Nonneg qy)
    (hid : ∀ N : ℝ, 1 ≤ N → qz N = qx N * qy N) : ∃ m, maxList ts = some m ∧ Upper A r qz m := by
  have heq : (forwardPrim op (x :: y :: rest) p ctx).run s = (MUL_FORWARD.exponent [("a", x), ("b", y)]).run s := by
    simp [forwardPrim, hk, hj, nth, need]
  exact product_sound hr _ _ _ (by decide) rfl x y ts s s' (heq ▸ h) qz qx qy hx hy h0 1
    (fun N hN => (hid N hN).trans_le (one_mul _).ge)

/-- `forward` of `mul` under the joint law (`jointLaw`): claims.MONOMIAL_EXPONENT, from ‖XY‖₂ ≤ ‖X‖₂ ‖Y‖₂ H_X H_Y
    (claims.MONOMIAL_UPPER at k = (1, 1), any coupling; `fwdHyp_mulJoint_of_claim`), so K = (H_X H_Y)². -/
theorem forward_mul_joint_sound (hr : ∀ a, 0 ≤ r a) (op : OpInfo) (hk : op.kind = "mul") (x y : Exp)
    (rest : List Exp) (p : Option ParamScales) (ctx : Ctx) (hj : ctx.jointLaw = true) (s : Effects) (ts : List Exp)
    (s' : Effects) (h : (forwardPrim op (x :: y :: rest) p ctx).run s = .ok (ts, s'))
    (qz qx qy : ℝ → ℝ) (hx : Upper A r qx x) (hy : Upper A r qy y) (h0 : Nonneg qx ∧ Nonneg qy) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → qz N ≤ K * (qx N * qy N)) : ∃ m, maxList ts = some m ∧ Upper A r qz m := by
  have heq : (forwardPrim op (x :: y :: rest) p ctx).run s
      = (MONOMIAL_EXPONENT.exponent [("partial", x), ("factor", y)]).run s := by
    simp [forwardPrim, hk, hj, nth, need]
  exact product_sound hr _ _ _ (by decide) rfl x y ts s s' (heq ▸ h) qz qx qy hx hy h0 K hid

end TensorEngine.Rules
