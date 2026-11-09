/- Soundness of the model's forward rule for a residual of a DEPTH-TIED stream (`Assumptions.depthTied`): the L layers
   share every weight and read near-identical inputs, so the branches add coherently and the model records one
   requirement per term of the aligned depth sum, factor + gain + branch - stream <= 0 (`sumGains d "aligned"`: for
   unit terms the sum has scale N^d, claims.EQUICORRELATED_SUM with aligned_fraction = 0), instead of the independent
   reading's factor + depth/2 + branch - stream <= 0 (`Forward2.forward_residual_sound`, which is for streams that are
   not tied).

   The soundness statement takes the coherent worst case as its identity: E[out^2] <= K (x0^2 + L^2 k^2 s^2) for L
   blocks (Cauchy-Schwarz gives K = 2 for ANY correlation of the branches: (sum_l b_l)^2 <= L sum_l b_l^2), with L =
   N^depth. Under the recorded requirements the stream's scale is the returned one. The near-identical inputs enter only
   as the model's choice of the aligned reading; the bound itself holds for every coherence. -/
import TensorEngine.Proofs.RuleCheck.Delta4Basic
import TensorEngine.Proofs.RuleCheck.Delta4Rule
import TensorEngine.Proofs.RuleCheck.Forward2Basic
import TensorEngine.Proofs.RuleCheck.GenRules
import TensorEngine.Proofs.RuleCheck.Present
import TensorEngine.Rules.Forward

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 8000000

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

/-- `forward` of a tied residual: its terms and requirements, given the depth sum's terms. -/
theorem forward_residual_tied_run (op : OpInfo) (hk : op.kind = "residual") (hn : op.normalized = false)
    (x y k d : Exp) (rest : List Exp) (p : Option ParamScales) (ctx : Ctx)
    (ht : op.outputName ∈ ctx.assumptions.depthTied) (hf : ctx.factor = some k) (hd : op.depth = some d)
    (gs : List Exp) (hgs : sumGains d "aligned" one = pure gs) (s : Effects) :
    (forwardPrim op (x :: y :: rest) p ctx).run s
      = .ok ([one.add x], { requires := s.requires ++ gs.map (fun g => ((((k.add g).add y).sub x), one)),
                            emits := s.emits }) := by
  have hc : ctx.assumptions.depthTied.contains op.outputName = true := by simpa using ht
  simp [forwardPrim, hk, hn, hf, hd, hc, nth, need, ctxFactor, Claim.exponent, Claim.termValue, RESIDUAL_FORWARD, hgs, ht,
    ← List.map_eq_flatMap, List.map_map, Function.comp_def]
  split_ifs with hg
  · subst hg
    simp [StateT.run, pure, StateT.pure, Except.pure]
  · rw [StateT.run_map, requireAll_run]
    simp [Function.comp_def]

/-- **`forward` of a depth-tied residual** (`gs`: the terms of its aligned depth sum): with the requirements the rule
    records, E[out^2] <= K (x0^2 + L^2 k^2 s^2) has the stream's scale (`hid`: the coherent worst case, L = N^depth
    blocks, Cauchy-Schwarz with K = 2 for any correlation of the branches). -/
theorem forward_residual_tied_sound_from (hr : ∀ a, 0 ≤ r a) (op : OpInfo) (hk : op.kind = "residual")
    (hn : op.normalized = false) (x y k d : Exp) (rest : List Exp) (p : Option ParamScales) (ctx : Ctx)
    (ht : op.outputName ∈ ctx.assumptions.depthTied) (hf : ctx.factor = some k) (hd : op.depth = some d)
    (gs : List Exp) (hgs : sumGains d "aligned" one = pure gs) (s : Effects) (ts : List Exp) (s' : Effects)
    (h : (forwardPrim op (x :: y :: rest) p ctx).run s = .ok (ts, s'))
    (hreq : ∀ b ∈ s'.requires, b.1.le b.2 = true)
    (qz qx qy kk L : ℝ → ℝ) (hx : Upper A r qx x) (hy : Upper A r qy y) (hkk : Upper A r kk k)
    (hL : ∀ N : ℝ, 1 ≤ N → L N = N ^ val A r d) (h0 : Nonneg qx ∧ Nonneg qy ∧ Nonneg kk) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → qz N ≤ K * (qx N + kk N * L N ^ 2 * qy N)) :
    ∃ m, maxList ts = some m ∧ Upper A r qz m := by
  rw [forward_residual_tied_run op hk hn x y k d rest p ctx ht hf hd gs hgs s] at h
  obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Except.ok.inj h)
  obtain ⟨nx, ny, nk⟩ := h0
  -- the depth sum's scale: L^2 (aligned terms) is bounded by the model's terms
  have heff : effectiveCount d "aligned" one = pure (d.smul 0) := by
    simp [effectiveCount, Claim.value, EQUICORRELATED_SUM]
  have hrun : (sumGains d "aligned" one).run {} = .ok (gs, {}) := by rw [hgs]; rfl
  have nL : Nonneg L := count_nonneg hL
  have hD : UpperSum A r (fun N => L N ^ 2) gs :=
    sumGains_sound hr d (d.smul 0) one "aligned" heff {} gs {} hrun (fun N => L N ^ 2) L
      (fun _ => 1) hL (fun N hN => by simp) 1 (fun N hN => by
        have := nL N hN
        simp only [div_one, one_mul]
        linarith)
  -- the branches' terms: kk L^2 qy, one per term of the sum, each at most the stream
  have hkb : Upper A r (fun N => kk N * qy N) (k.add y) := upper_mul hkk hy nk ny
  have u := upperSum_map_add hD hkb (fun N _ => sq_nonneg _) (nonneg_mul nk ny) 1
    (q := fun N => kk N * L N ^ 2 * qy N) (fun N hN => le_of_eq (by ring))
  have hle : ∀ t ∈ gs.map (·.add (k.add y)), ∀ ax, get t ax ≤ get x ax := by
    intro t ht' ax
    obtain ⟨g, hg, rfl⟩ := List.mem_map.mp ht'
    have hb := hreq _ (List.mem_append_right _ (List.mem_map.mpr ⟨g, hg, rfl⟩))
    rw [le_true_iff] at hb
    have := hb ax
    simp at this ⊢
    linarith
  have hU := upper_of_upperSum_le hr u hle
  obtain ⟨C1, hC10, hC1⟩ := upper_nonneg_const hx
  obtain ⟨C2, hC20, hC2⟩ := upper_nonneg_const hU
  refine ⟨_, rfl, upper_of_val_eq (e := x) ?_ (by simp)⟩
  refine ⟨max K 0 * (C1 + C2), fun N hN => ?_⟩
  have h1 := hid N hN
  have a1 := hC1 N hN
  have a2 := hC2 N hN
  have a3 := mul_nonneg (mul_nonneg (nk N hN) (sq_nonneg (L N))) (ny N hN)
  have a4 := nx N hN
  have a5 : 0 ≤ N ^ (2 * val A r x) := Real.rpow_nonneg (by linarith) _
  calc qz N ≤ K * (qx N + kk N * L N ^ 2 * qy N) := h1
    _ ≤ max K 0 * (qx N + kk N * L N ^ 2 * qy N) := mul_le_mul_of_nonneg_right (le_max_left _ _) (by linarith)
    _ ≤ max K 0 * ((C1 + C2) * N ^ (2 * val A r x)) := mul_le_mul_of_nonneg_left (by linarith) (le_max_right _ _)
    _ = _ := by ring

/-- Soundness with initially empty effects. -/
theorem forward_residual_tied_sound (hr : ∀ a, 0 ≤ r a) (op : OpInfo) (hk : op.kind = "residual")
    (hn : op.normalized = false) (x y k d : Exp) (rest : List Exp) (p : Option ParamScales) (ctx : Ctx)
    (ht : op.outputName ∈ ctx.assumptions.depthTied) (hf : ctx.factor = some k) (hd : op.depth = some d)
    (gs : List Exp) (hgs : sumGains d "aligned" one = pure gs) (ts : List Exp) (s' : Effects)
    (h : (forwardPrim op (x :: y :: rest) p ctx).run {} = .ok (ts, s'))
    (hreq : ∀ b ∈ s'.requires, b.1.le b.2 = true)
    (qz qx qy kk L : ℝ → ℝ) (hx : Upper A r qx x) (hy : Upper A r qy y) (hkk : Upper A r kk k)
    (hL : ∀ N : ℝ, 1 ≤ N → L N = N ^ val A r d) (h0 : Nonneg qx ∧ Nonneg qy ∧ Nonneg kk) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → qz N ≤ K * (qx N + kk N * L N ^ 2 * qy N)) :
    ∃ m, maxList ts = some m ∧ Upper A r qz m := by
  exact forward_residual_tied_sound_from hr op hk hn x y k d rest p ctx ht hf hd gs hgs {} ts s' h hreq qz qx qy kk L hx hy hkk hL h0 K hid

end TensorEngine.Rules
