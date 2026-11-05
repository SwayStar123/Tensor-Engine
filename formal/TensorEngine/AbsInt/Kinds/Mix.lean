/- Local soundness of the convex reads at init under `Pre/Mix.lean` (`pool`, `depth_read`, `attend` over sizes of
   scale N^0), for any sub-probability weights measurable in the inputs and own draws (no Ops op is modelled;
   attend's probabilities row-stochastic by their certificate): Jensen per output entry
   (`depthmix_convex_bound_identity_holds`) and the slots' load give E ms(out) ≤ Σ_a load_a E ms(x_a), at the rule's
   exponent, which dominates every loaded input's. -/
import Mathlib.Algebra.Order.Chebyshev
import Mathlib.Data.List.GetD
import TensorEngine.AbsInt.Obligation
import TensorEngine.AbsInt.Pre.Mix
import TensorEngine.AbsInt.Terms
import TensorEngine.OpsReal.SinkhornFacts
import TensorEngine.Proofs.DepthMix

namespace TensorEngine.AbsInt

open Rules Exp MeasureTheory Pre

variable {Ω : Type*} [MeasurableSpace Ω] {A : Finset String} {r : String → ℝ} {asm : String → Prop}
  {S : String → ℝ → MeasurableSpace Ω}

/-! ### Reading the rules -/

section rules

/-- `pool`'s forward exponent dominates its values' when the block size is of scale `N^0` (the noise term
    `x − size/2` of claims.CONVEX_MEAN_PLUS_NOISE). -/
theorem pool_rule_val (hr : ∀ a, 0 ≤ r a) {op : OpInfo} (hk : op.kind = "pool") {p : Option ParamScales}
    (hng : pretrainedShape p = false) {inputs : List ℕ} {ctx : Ctx} {b x z e : Exp} (hb : op.block = some b)
    (hb0 : val A r b = 0) (h : (forwardNode op inputs p ctx).rule [x, z] = some e) : val A r x ≤ val A r e := by
  obtain ⟨ts, eff, hrun, -, hm⟩ := forwardNode_ok h
  rw [forward_of_noGrown hng] at hrun
  simp only [forwardPrim, hk, Gen.forwardRules, RuleSet.runForward] at hrun
  obtain ⟨_, s1, -, h1⟩ := eval_seq_run hrun
  obtain ⟨_, s2, -, h2⟩ := eval_seq_run h1
  obtain ⟨ts0, h3, rfl⟩ := eval_prune_run h2
  obtain ⟨vals, s3, h4, h5⟩ := eval_claim_run h3
  obtain ⟨ks, s4, vs, h6, h7, rfl⟩ := evalArgs_cons h4
  obtain ⟨xs, s5, ws, h8, h9, rfl⟩ := evalArgs_cons h7
  obtain ⟨ms, s6, us, -, h11, rfl⟩ := evalArgs_cons h9
  obtain rfl := evalArgs_nil h11
  obtain rfl := eval_pure_run (fun s => by simp [eval, Env.var, need, hb]; rfl) h6
  obtain rfl := eval_pure_run (fun s => by simp [eval, nth, need]; rfl) h8
  set t := (Exp.one.add x).add (b.smul (-1 / 2))
  have ht : [("noise", (1 : Rat)), ("size", -1 / 2)] ∈ Claims.CONVEX_MEAN_PLUS_NOISE.terms := by
    simp [Claims.CONVEX_MEAN_PLUS_NOISE]
  have hmem : t ∈ ts0 := by
    cases ms with
    | nil =>
      exact mem_claimTerms (e := [("size", b), ("noise", x)]) h5 (by simp [combinations]) ht
        (by norm_num [Claim.termValue, t]; rfl)
    | cons m ms =>
      exact mem_claimTerms (e := [("size", b), ("noise", x), ("mean", m)]) h5 (by simp [combinations]) ht
        (by norm_num [Claim.termValue, t]; rfl)
  simpa [t, hb0] using val_le_of_prune (A := A) hr hmem hm

/-- `attend`'s forward exponent dominates its noise term `keys/2 + weight + noise` (claims.ATTEND_MEAN_PLUS_NOISE,
    in either branch of its mean). -/
theorem attend_rule_val (hr : ∀ a, 0 ≤ r a) {op : OpInfo} (hk : op.kind = "attend") {p : Option ParamScales}
    (hng : pretrainedShape p = false) {inputs : List ℕ} {ctx : Ctx} {kx w v e : Exp} (hkx : op.keys = some kx)
    (h : (forwardNode op inputs p ctx).rule [w, v] = some e) :
    val A r kx / 2 + val A r w + val A r v ≤ val A r e := by
  obtain ⟨ts, eff, hrun, -, hm⟩ := forwardNode_ok h
  rw [forward_of_noGrown hng] at hrun
  simp only [forwardPrim, hk, Gen.forwardRules, RuleSet.runForward] at hrun
  obtain ⟨ts0, h3, rfl⟩ := eval_prune_run hrun
  obtain ⟨vals, s3, h4, h5⟩ := eval_claim_run h3
  obtain ⟨ks, s4, vs, h6, h7, rfl⟩ := evalArgs_cons h4
  obtain ⟨ws, s5, vs, h8, h9, rfl⟩ := evalArgs_cons h7
  obtain ⟨xs, s6, vs, h10, h11, rfl⟩ := evalArgs_cons h9
  obtain ⟨ms, s7, us, -, h13, rfl⟩ := evalArgs_cons h11
  obtain rfl := evalArgs_nil h13
  obtain rfl := eval_pure_run (fun s => by simp [eval, Env.attr, Gen.softmaxVisible, hkx]; rfl) h6
  obtain rfl := eval_pure_run (fun s => by simp [eval, nth, need]; rfl) h8
  obtain rfl := eval_pure_run (fun s => by simp [eval, nth, need]; rfl) h10
  set t := ((Exp.one.add (kx.smul (1 / 2))).add w).add v
  have ht : [("size", (1 / 2 : Rat)), ("weight", 1), ("noise", 1)] ∈ Claims.ATTEND_MEAN_PLUS_NOISE.terms := by
    simp [Claims.ATTEND_MEAN_PLUS_NOISE]
  have hmem : t ∈ ts0 := by
    cases ms with
    | nil =>
      exact mem_claimTerms (e := [("size", kx), ("weight", w), ("noise", v)]) h5 (by simp [combinations]) ht
        (by norm_num [Claim.termValue, t]; rfl)
    | cons m ms =>
      exact mem_claimTerms (e := [("size", kx), ("weight", w), ("noise", v), ("mean", m)]) h5
        (by simp [combinations]) ht (by norm_num [Claim.termValue, t]; rfl)
  have := val_le_of_prune (A := A) hr hmem hm
  simp only [t, val_add, val_smul, val_one] at this
  push_cast at this
  linarith

set_option linter.unusedSimpArgs false in
/-- `depth_read`'s forward exponent dominates each input's (its stack and partial) when the stack depth is of scale
    `N^0`, in every branch of its rule. -/
theorem depthRead_rule_val (hr : ∀ a, 0 ≤ r a) {op : OpInfo} (hk : op.kind = "depth_read") {p : Option ParamScales}
    (hng : pretrainedShape p = false) {inputs : List ℕ} {ctx : Ctx} {δ e : Exp} {xs : List Exp}
    (hδ : op.stackDepth = some δ) (hδ0 : val A r δ = 0) (hL : op.inputSizes.length = xs.length)
    (hL2 : xs.length ≤ 2) (h : (forwardNode op inputs p ctx).rule xs = some e) : ∀ t ∈ xs, val A r t ≤ val A r e := by
  obtain ⟨ts, eff, hrun, -, hm⟩ := forwardNode_ok h
  rw [forward_of_noGrown hng] at hrun
  have key : ∀ t ∈ xs, ∃ u ∈ ts, val A r u = val A r t := by
    obtain rfl | ⟨x, rfl⟩ | ⟨x, z, rfl⟩ : xs = [] ∨ (∃ x, xs = [x]) ∨ ∃ x z, xs = [x, z] := by
      match xs, hL2 with
      | [], _ => exact Or.inl rfl
      | [x], _ => exact Or.inr (Or.inl ⟨x, rfl⟩)
      | [x, z], _ => exact Or.inr (Or.inr ⟨x, z, rfl⟩)
    · simp
    all_goals
      simp [forwardPrim, hk, Gen.forwardRules, RuleSet.runForward, eval, hδ, nth, need, Env.var, holds,
        Gen.depthReadForward, Gen.depthReadWeight, Gen.depthReadSources, Gen.depthReadPartial, Gen.depthReadConvex,
        hL, Env.currentItem, Env.itemRead, claimTerms, combinations, Claim.present, Claim.exponent, Claim.termValue,
        Claims.DEPTHMIX_MEAN, Claims.DEPTHMIX_CONVEX_BOUND, Claims.DEPTHMIX_UNIFORM_WEIGHTS, List.range'] at hrun
      cases p with
      | none => simp at hrun; cases hrun
      | some q =>
        norm_num at hrun
        split_ifs at hrun
        · obtain ⟨rfl, -⟩ := Prod.mk.inj (Except.ok.inj hrun)
          norm_num [hδ0]
        · obtain ⟨rfl, -⟩ := Prod.mk.inj (Except.ok.inj hrun)
          norm_num [hδ0]
        · -- a random pseudo-query: its logits' requirement, then one convex bound per input
          obtain ⟨_, _, -, hrun⟩ := run_bind_ok' _ _ _ _ _ hrun
          obtain ⟨_, _, -, hrun⟩ := run_bind_ok' _ _ _ _ _ hrun
          rw [StateT.run_map] at hrun
          obtain ⟨_, -, hv⟩ := except_map_ok hrun
          obtain ⟨rfl, -⟩ := Prod.mk.inj hv
          norm_num
  intro t ht
  obtain ⟨u, hu, hv⟩ := key t ht
  exact hv ▸ val_le_maxList A r hr hm u hu

end rules

/-! ### Convex reads -/

section convex

/-- Jensen for sub-probability weights (`depthmix_convex_bound_identity_holds` on one feature): the executed
    `Ops.attend`'s square is at most the sum of the values' squares. -/
theorem attend_sq_le_sum_sq {K : ℕ} {w y : Fin K → ℝ} (hw : ∀ k, 0 ≤ w k) (hs : ∑ k, w k ≤ 1) :
    Ops.attend w y ^ 2 ≤ ∑ k, y k ^ 2 := by
  have hx : ∀ s, ∑ _j : Fin 1, y s ^ 2 ≤ ∑ s, y s ^ 2 := fun s => by
    simpa using Finset.single_le_sum (f := fun s => y s ^ 2) (fun _ _ => sq_nonneg _) (Finset.mem_univ s)
  have h := (depthmix_convex_bound_identity_holds K 1 w (fun s _ => y s) (∑ s, y s ^ 2) hw hs hx
    (Finset.sum_nonneg fun _ _ => sq_nonneg _)).1
  simp only [Finset.univ_unique, Finset.sum_singleton] at h
  rw [Ops.attend_eq]
  refine h.trans (Finset.sum_le_sum fun k _ => ?_)
  have hk : w k ≤ 1 := (Finset.single_le_sum (fun j _ => hw j) (Finset.mem_univ k)).trans hs
  nlinarith [sq_nonneg (y k)]

omit [MeasurableSpace Ω] in
/-- An input's entries at `N`, `ω` as the executed op reads them. -/
theorem inputs_getD_vals (ins : Inputs Ω) (N : ℝ) (ω : Ω) (a : ℕ) :
    (ins.vals.map (· N ω)).getD a 0 = (ins.vals.getD a 0) N ω := by
  simpa using List.getD_map ins.vals (0 : ℝ → Ω → ℕ → ℝ) (n := a) (fun v => v N ω)

omit [MeasurableSpace Ω] in
/-- A convex read's output mean square is at most `Σ_a load_a ms(x_a)`, every draw. -/
theorem convexExec_ms_le {od K : ℝ → ℕ} {slot : ℝ → ℕ → ℕ → Option (ℕ × ℕ)}
    {wt : ℝ → Ω → List (ℕ → ℝ) → ℕ → ℕ → ℝ} {load : ℕ → ℝ} {ins : Inputs Ω} {N : ℝ}
    (hw : SubProbAt od K wt ins N) (hL : SlotLoad od K slot load ins) (hN : 1 ≤ N) (ω : Ω) :
    ms (od N) (convexExec od K slot wt N ω (ins.vals.map (· N ω))) ≤
      ∑ a ∈ Finset.range ins.dims.length, load a * ms ((ins.dims.getD a 0) N) ((ins.vals.getD a 0) N ω) := by
  have h := (hL N hN).2 (ins.vals.map (· N ω))
  simp only [inputs_getD_vals] at h
  refine le_trans ?_ h
  rw [ms, Finset.sum_range]
  refine div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ => ?_) (Nat.cast_nonneg _)
  simp only [convexExec, i.2, ite_true]
  obtain ⟨h0, h1⟩ := hw ω i i.2
  exact attend_sq_le_sum_sq (fun k => h0 k k.2) h1

omit [MeasurableSpace Ω] in
/-- A slot reading an input entry (or nothing) is measurable where the inputs are. -/
theorem measurable_slotVal {m : MeasurableSpace Ω} {ins : Inputs Ω} {N : ℝ} {o : Option (ℕ × ℕ)}
    (ho : ∀ a j, o = some (a, j) → a < ins.dims.length ∧ j < (ins.dims.getD a 0) N)
    (hx : ∀ a < ins.dims.length, Measurable[m] fun ω (j : Fin ((ins.dims.getD a 0) N)) => (ins.vals.getD a 0) N ω j) :
    Measurable[m] fun ω => slotVal (ins.vals.map (· N ω)) o := by
  rcases o with _ | ⟨a, j⟩
  · exact measurable_const
  · obtain ⟨ha, hj⟩ := ho a j rfl
    simp only [slotVal, inputs_getD_vals]
    exact (measurable_pi_apply (⟨j, hj⟩ : Fin _)).comp (hx a ha)

omit [MeasurableSpace Ω] in
/-- A convex read's output is measurable where its weights and its inputs are. -/
theorem measurable_convexExec {m : MeasurableSpace Ω} {od K : ℝ → ℕ} {slot : ℝ → ℕ → ℕ → Option (ℕ × ℕ)}
    {wt : ℝ → Ω → List (ℕ → ℝ) → ℕ → ℕ → ℝ} {load : ℕ → ℝ} {ins : Inputs Ω} (hL : SlotLoad od K slot load ins)
    {N : ℝ} (hN : 1 ≤ N) (hW : ∀ i k, Measurable[m] fun ω => wt N ω (ins.vals.map (· N ω)) i k)
    (hx : ∀ a < ins.dims.length, Measurable[m] fun ω (j : Fin ((ins.dims.getD a 0) N)) => (ins.vals.getD a 0) N ω j) :
    Measurable[m] fun ω (i : Fin (od N)) => convexExec od K slot wt N ω (ins.vals.map (· N ω)) i := by
  refine measurable_pi_iff.mpr fun i => ?_
  simp only [convexExec, i.2, ite_true, Ops.attend_eq]
  exact Finset.measurable_sum _ fun k _ => (hW i k).mul
    (measurable_slotVal (fun a j h => (hL N hN).1 i i.2 k k.2 a j h) hx)

/-- Inputs within certificates, entry by entry. -/
theorem concF_getD {μ : Measure Ω} {ins : Inputs Ω} {cs : List Cert} (hlen : ins.dims.length = ins.vals.length)
    (h : List.Forall₂ (fun t c => ConcF A r asm S μ t.1 t.2 c) (ins.dims.zip ins.vals) cs) :
    cs.length = ins.dims.length ∧
      ∀ a (ha : a < cs.length), ConcF A r asm S μ (ins.dims.getD a 0) (ins.vals.getD a 0) cs[a] := by
  obtain ⟨hl, hg⟩ := List.forall₂_iff_get.mp h
  have hlc : cs.length = ins.dims.length := by simpa [List.length_zip, hlen] using hl.symm
  refine ⟨hlc, fun a ha => ?_⟩
  have hd : a < ins.dims.length := hlc ▸ ha
  have := hg a (by simpa [List.length_zip, ← hlen] using hd) ha
  rw [List.getD_eq_getElem _ _ hd, List.getD_eq_getElem _ _ (hlen ▸ hd)]
  simpa using this

/-- **A convex read is locally sound** wherever its weights are sub-probability beyond the inputs' thresholds (`hw`)
    and the rule's exponent dominates every loaded input's: E ms(out) ≤ Σ_a load_a E ms(x_a) ≤ (Σ_a load_a hi_a)
    N^(2 val e) beyond the inputs' thresholds (upper only, any joint law); no law fact, the sources the node's own
    draws and its inputs'. -/
theorem convexRead_localSound {load : ℕ → ℝ} {K : ℝ → ℕ} {slot : ℝ → ℕ → ℕ → Option (ℕ × ℕ)}
    {wt : ℝ → Ω → List (ℕ → ℝ) → ℕ → ℕ → ℝ} {n : Node Ω} {μ : Measure Ω} {ins : Inputs Ω} {od : ℝ → ℕ}
    (hcr : ConvexRead load K slot wt S n ins od)
    (hw : ∀ cs, List.Forall₂ (fun t c => ConcF A r asm S μ t.1 t.2 c) (ins.dims.zip ins.vals) cs →
      n.missingFact cs = none → (∀ c ∈ cs, ∀ s ∈ c.stated, asm s) → ∀ N : ℝ, 1 ≤ N →
      cs.foldr (fun (c : Cert) (t : ℝ) => max c.N0 t) 0 ≤ N → SubProbAt od K wt ins N)
    (hdom : ∀ cs e, List.Forall₂ (fun t c => ConcF A r asm S μ t.1 t.2 c) (ins.dims.zip ins.vals) cs →
      n.missingFact cs = none → (∀ c ∈ cs, ∀ s ∈ c.stated, asm s) → n.rule.rule (cs.map (·.exp)) = some e →
      ∀ a (ha : a < cs.length), load a ≠ 0 → val A r cs[a].exp ≤ val A r e) :
    n.LocalSound A r asm S μ ins od := by
  obtain ⟨-, hlen, hload, hexec, hκ, hlaw, hL, hWsrc, hWm⟩ := hcr
  intro cs c hcs hmiss hc
  obtain ⟨hlc, hin⟩ := concF_getD hlen hcs
  unfold Node.certify at hc
  split at hc
  swap
  · simp at hc
  obtain ⟨e, hrule, rfl⟩ := Option.map_eq_some_iff.mp hc
  have hst : (∀ s ∈ (Cert.of e (n.κ cs) (n.stated ++ cs.flatMap (·.stated)).eraseDups (n.law cs)
      (n.deps cs)).stated, asm s) → ∀ c ∈ cs, ∀ s ∈ c.stated, asm s := fun hasm c hc s hs => hasm s (by
    simp only [Cert.of, List.mem_eraseDups, List.mem_append, List.mem_flatMap]
    exact Or.inr ⟨c, hc, hs⟩)
  have hexec' : (fun N ω => n.exec N ω (ins.vals.map (· N ω))) =
      fun N ω => convexExec od K slot wt N ω (ins.vals.map (· N ω)) := by rw [hexec]
  rw [hexec']
  -- the inputs' facts, by index
  have hfa : (∀ c ∈ cs, ∀ s ∈ c.stated, asm s) → ∀ a < ins.dims.length,
      (∀ N : ℝ, 1 ≤ N → cs.foldr (fun (c : Cert) (t : ℝ) => max c.N0 t) 0 ≤ N →
        Integrable (fun ω => ms ((ins.dims.getD a 0) N) ((ins.vals.getD a 0) N ω)) μ) ∧
      (∃ ha : a < cs.length, Holds A r (ems μ (ins.dims.getD a 0) (ins.vals.getD a 0)) cs[a] ∧
        DepsHold S (ins.dims.getD a 0) (ins.vals.getD a 0) cs[a].deps) ∧
      VecMeas (fun _ => ‹_›) (ins.dims.getD a 0) (ins.vals.getD a 0) := fun hasm a ha => by
    have hac : a < cs.length := hlc ▸ ha
    have hs := hasm _ (List.getElem_mem hac)
    obtain ⟨hi, hh⟩ := (hin a hac).1 hs
    obtain ⟨-, hd, hm⟩ := (hin a hac).2 hs
    exact ⟨fun N hN hN0 => hi N hN (((le_foldr_max cs 0).2 _ (List.getElem_mem hac)).trans hN0), ⟨hac, hh, hd⟩,
      hm⟩
  have hmeas : (∀ c ∈ cs, ∀ s ∈ c.stated, asm s) → ∀ N : ℝ, 1 ≤ N →
      Measurable fun ω (i : Fin (od N)) => convexExec od K slot wt N ω (ins.vals.map (· N ω)) i :=
    fun hasm N hN => measurable_convexExec hL hN (hWm N _ hN (fun a ha => (hfa hasm a ha).2.2 N hN)
      fun l hl => hWsrc l hl N) fun a ha => (hfa hasm a ha).2.2 N hN
  refine ⟨fun hasm => ?_, fun hasm => ?_⟩
  · have hs := hst hasm
    have hI : ∀ N : ℝ, 1 ≤ N → cs.foldr (fun (c : Cert) (t : ℝ) => max c.N0 t) 0 ≤ N →
        Integrable (fun ω => ∑ a ∈ Finset.range ins.dims.length,
          load a * ms ((ins.dims.getD a 0) N) ((ins.vals.getD a 0) N ω)) μ := fun N hN hN0 =>
      integrable_finsetSum _ fun a ha => ((hfa hs a (Finset.mem_range.mp ha)).1 N hN hN0).const_mul _
    have hle : ∀ N : ℝ, 1 ≤ N → cs.foldr (fun (c : Cert) (t : ℝ) => max c.N0 t) 0 ≤ N → ∀ ω,
        ms (od N) (convexExec od K slot wt N ω (ins.vals.map (· N ω))) ≤
          ∑ a ∈ Finset.range ins.dims.length, load a * ms ((ins.dims.getD a 0) N) ((ins.vals.getD a 0) N ω) :=
      fun N hN hN0 ω => convexExec_ms_le (hw cs hcs hmiss hs N hN hN0) hL hN ω
    have hint : ∀ N : ℝ, 1 ≤ N → cs.foldr (fun (c : Cert) (t : ℝ) => max c.N0 t) 0 ≤ N →
        Integrable (fun ω => ms (od N) (convexExec od K slot wt N ω (ins.vals.map (· N ω)))) μ := fun N hN hN0 =>
      (hI N hN hN0).mono' (measurable_ms (hmeas hs N hN)).aestronglyMeasurable
        (Filter.Eventually.of_forall fun ω => by rw [Real.norm_of_nonneg (ms_nonneg _ _)]; exact hle N hN hN0 ω)
    have hM : ∀ N, (n.κ cs).2.2 ≤ N → cs.foldr (fun (c : Cert) (t : ℝ) => max c.N0 t) 0 ≤ N := fun N h => by
      rw [hκ] at h
      exact h
    refine ⟨fun N hN hN0 => hint N hN (hM N hN0), fun l hl => by simp [Cert.of, hκ, convexκ] at hl,
      fun N hN hN0 => ⟨?_, fun l hl => by
      simp [Cert.of, hκ, convexκ] at hl⟩⟩
    simp only [Cert.of, hκ, convexκ] at hN0 ⊢
    calc ems μ od (fun N ω => convexExec od K slot wt N ω (ins.vals.map (· N ω))) N
        ≤ ∫ ω, ∑ a ∈ Finset.range ins.dims.length, load a * ms ((ins.dims.getD a 0) N) ((ins.vals.getD a 0) N ω) ∂μ :=
          integral_mono (hint N hN hN0) (hI N hN hN0) (hle N hN hN0)
      _ = ∑ a ∈ Finset.range ins.dims.length, load a * ems μ (ins.dims.getD a 0) (ins.vals.getD a 0) N := by
          rw [integral_finsetSum _ fun a ha => ((hfa hs a (Finset.mem_range.mp ha)).1 N hN hN0).const_mul _]
          exact Finset.sum_congr rfl fun a _ => integral_const_mul _ _
      _ ≤ ∑ a ∈ Finset.range cs.length, load a * ((cs[a]?).map (·.hi)).getD 0 * N ^ (2 * val A r e) := by
          rw [hlc]
          refine Finset.sum_le_sum fun a ha => ?_
          obtain ⟨hac, hh, -⟩ := (hfa hs a (Finset.mem_range.mp ha)).2.1
          rcases eq_or_ne (load a) 0 with h0 | h0
          · simp [h0]
          rw [List.getElem?_eq_getElem hac, Option.map_some, Option.getD_some, mul_assoc]
          exact mul_le_mul_of_nonneg_left
            ((hh.2 N hN (((le_foldr_max cs 0).2 _ (List.getElem_mem hac)).trans hN0)).1.trans
            (mul_le_mul_of_nonneg_left (Real.rpow_le_rpow_of_exponent_le hN (by
              linarith [hdom cs e hcs hmiss hs hrule a hac h0])) (hh.hi_nonneg (ems_nonneg _ _ _)))) (hload a)
      _ = _ := by rw [Finset.sum_mul]
  · have hs := hst hasm
    refine ⟨by simp only [Cert.of, hlaw]; exact lawHolds_unknown _ _ _ _ _, ?_, fun N hN => hmeas hs N hN⟩
    simp only [Cert.of]
    cases hX : n.deps cs with
    | none => trivial
    | some X =>
      intro N hN
      have hsub := Node.deps_sub hX
      refine measurable_convexExec hL hN (hWm N _ hN (fun a ha => ?_) fun l hl =>
        le_iSup₂ (f := fun l (_ : l ∈ X) => S l N) l (src_sub_deps hX l hl)) fun a ha => ?_
      all_goals
        obtain ⟨hac, -, hd⟩ := (hfa hs a ha).2.1
        obtain ⟨D, hD, hDX⟩ := hsub _ (List.getElem_mem hac)
        rw [hD] at hd
        exact measurable_deps_mono hDX (hd N hN)

/-- **`pool` over blocks of scale `N^0` is sound at init** (`Pre.poolFixed load`): a convex read of its values by any
    sub-probability weights, at the rule's exponent (claims.CONVEX_MEAN_PLUS_NOISE, which dominates the values' for a
    block of value 0, in every branch), upper constant `load_0 hi_x`, any joint law of weights and values. -/
theorem pool_kindSound (load : ℕ → ℝ) : KindSound "pool" (Pre.poolFixed (Ω := Ω) load) := by
  intro A r hr asm S n μ ins od hk ⟨⟨K, slot, wt, hcr, hsub⟩, hload, hlen, b, hb, hb0⟩
  refine convexRead_localSound hcr (fun _ _ _ _ N hN _ => hsub N hN) fun cs e hcs _ _ hrule a ha hla => ?_
  obtain ⟨hlc, -⟩ := concF_getD hcr.2.1 hcs
  obtain rfl : a = 0 := by_contra fun h => hla (hload a h)
  obtain ⟨x, z, rfl⟩ : ∃ x z, cs = [x, z] := by
    match cs, hlc.trans hlen with
    | [x, z], _ => exact ⟨x, z, rfl⟩
  exact pool_rule_val hr hk hcr.1 hb hb0 hrule

/-- **`depth_read` over a stack of scale `N^0` is sound at init** (`Pre.depthReadFixed load`): a convex read of its
    stack and partial by any sub-probability weights, at the rule's exponent (it dominates every input's for a depth of value 0, in every
    branch: a coherent average, a uniform or a random pseudo-query), upper constant `Σ_a load_a hi_a`. -/
theorem depthRead_kindSound (load : ℕ → ℝ) : KindSound "depth_read" (Pre.depthReadFixed (Ω := Ω) load) := by
  intro A r hr asm S n μ ins od hk ⟨⟨K, slot, wt, hcr, hsub⟩, hsizes, hlen, δ, hδ, hδ0⟩
  refine convexRead_localSound hcr (fun _ _ _ _ N hN _ => hsub N hN) fun cs e hcs _ _ hrule a ha _ => ?_
  obtain ⟨hlc, -⟩ := concF_getD hcr.2.1 hcs
  exact depthRead_rule_val hr hk hcr.1 hδ hδ0 (by simp [hsizes, hlc]) (by simp [hlc, hlen]) hrule _
    (List.mem_map_of_mem (List.getElem_mem ha))

omit [MeasurableSpace Ω] in
/-- Rows summing to 1 over the output's (nonempty) entries have a key. -/
theorem attend_keys_pos {od K : ℝ → ℕ} {wslot : ℝ → ℕ → ℕ → ℕ} {w : ℝ → Ω → ℕ → ℝ} {N : ℝ} (hod : 0 < od N)
    (hsum : ∀ ω, ∀ i < od N, ∑ k : Fin (K N), w N ω (wslot N i k) = 1) (ω : Ω) : 0 < K N := by
  by_contra h0
  have := hsum ω 0 hod
  simp [Nat.eq_zero_of_not_pos h0] at this

omit [MeasurableSpace Ω] in
/-- The probabilities of `Pre.attendFixed`, rows summing to 1 over `K ≤ CK` keys, each read at most `Cw od / d_w`
    times: `1/CK ≤ Cw ms(w)` every draw. -/
theorem attend_weights_lower {od K : ℝ → ℕ} {wslot : ℝ → ℕ → ℕ → ℕ} {dw : ℝ → ℕ} {w : ℝ → Ω → ℕ → ℝ} {CK Cw : ℝ}
    {N : ℝ} (hod : 0 < od N) (hK : (K N : ℝ) ≤ CK)
    (hsum : ∀ ω, ∀ i < od N, ∑ k : Fin (K N), w N ω (wslot N i k) = 1)
    (hload : ∀ x : ℕ → ℝ, (∑ i : Fin (od N), ∑ k : Fin (K N), x (wslot N i k) ^ 2) / od N ≤ Cw * ms (dw N) x)
    (ω : Ω) : 1 / CK ≤ Cw * ms (dw N) (w N ω) := by
  have hKp : (0 : ℝ) < K N := Nat.cast_pos.mpr (attend_keys_pos hod hsum ω)
  have hrow : ∀ i < od N, 1 / (K N : ℝ) ≤ ∑ k : Fin (K N), w N ω (wslot N i k) ^ 2 := fun i hi => by
    have := sq_sum_le_card_mul_sum_sq (s := Finset.univ) (f := fun k : Fin (K N) => w N ω (wslot N i k))
    rw [hsum ω i hi, Finset.card_univ, Fintype.card_fin] at this
    rw [div_le_iff₀ hKp]
    linarith
  have hodp : (0 : ℝ) < od N := Nat.cast_pos.mpr hod
  refine le_trans ?_ (hload (w N ω))
  rw [le_div_iff₀ hodp]
  calc 1 / CK * od N ≤ ∑ _i : Fin (od N), 1 / (K N : ℝ) := by
        rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_comm]
        exact mul_le_mul_of_nonneg_left (one_div_le_one_div_of_le hKp hK) hodp.le
    _ ≤ _ := Finset.sum_le_sum fun i _ => hrow i i.2

/-- Probabilities certified row-stochastic as attend reads them (`RowsTie`, `Law.rows`), beyond their threshold:
    each output entry's weights are nonnegative and sum to 1, every draw. -/
theorem rowsTie_sum {od K : ℝ → ℕ} {wslot : ℝ → ℕ → ℕ → ℕ} {cw : Cert} {cs : List Cert} (hcs : cs.head? = some cw)
    (ht : RowsTie od K wslot cs) {μ : Measure Ω} {d : ℝ → ℕ} {p : ℝ → Ω → ℕ → ℝ} {e : ℝ}
    (hl : LawHolds μ d p e cw.N0 cw.law) {N : ℝ} (hN : 1 ≤ N) (hN0 : cw.N0 ≤ N) (ω : Ω) :
    ∀ i < od N, (∀ k < K N, 0 ≤ p N ω (wslot N i k)) ∧ ∑ k : Fin (K N), p N ω (wslot N i k) = 1 := by
  obtain ⟨c, w, hc, hw, htie⟩ := ht
  obtain rfl : c = cw := Option.some.inj (hc.symm.trans hcs)
  obtain ⟨hK, hrow⟩ := htie N hN
  intro i hi
  obtain ⟨ρ, hρ, hslot⟩ := hrow i hi
  obtain ⟨hnn, hsum⟩ := hl.2.2 w hw N hN hN0 ω ρ hρ
  refine ⟨fun k hk => by rw [hslot k hk]; exact (hnn k (hK ▸ hk)).2, ?_⟩
  rw [Finset.sum_congr rfl fun (k : Fin (K N)) _ => congrArg (p N ω) (hslot k k.2),
    ← Finset.sum_range fun k => p N ω (w.pos N ρ k), ← hK]
  exact hsum

/-- **`attend` over keys of scale `N^0` is sound at init** (`Pre.attendFixed CK Cw`): the convex read of the values
    by the probabilities (any joint law of the two), row-stochastic by their certificate, upper constant `CK hi_v`,
    at the rule's exponent (claims.ATTEND_MEAN_PLUS_NOISE in either branch: its noise term `keys/2 + weight + noise`
    dominates the values' since the keys' value is 0 and the probabilities' exponent is ≥ 0, their mean square being
    ≥ 1/(CK Cw)). -/
theorem attend_kindSound (CK Cw : ℝ) : KindSound "attend" (Pre.attendFixed (Ω := Ω) CK Cw) := by
  intro A r hr asm S n μ ins od hk ⟨K, slot, wslot, hcr, hlen, hμ, hmiss, kx, hkx, hkx0, hb⟩
  -- the probabilities' rows, from their certificate, beyond its threshold
  have hrows : ∀ cs, List.Forall₂ (fun t c => ConcF A r asm S μ t.1 t.2 c) (ins.dims.zip ins.vals) cs →
      n.missingFact cs = none → (∀ c ∈ cs, ∀ s ∈ c.stated, asm s) → ∃ cw cv, cs = [cw, cv] ∧
        ∀ N : ℝ, 1 ≤ N → cw.N0 ≤ N → ∀ ω, ∀ i < od N, (∀ k < K N, 0 ≤ (ins.vals.getD 0 0) N ω (wslot N i k)) ∧
          ∑ k : Fin (K N), (ins.vals.getD 0 0) N ω (wslot N i k) = 1 := fun cs hcs hm hasm => by
    obtain ⟨hlc, hin⟩ := concF_getD hcr.2.1 hcs
    obtain ⟨cw, cv, rfl⟩ : ∃ cw cv, cs = [cw, cv] := by
      match cs, hlc.trans hlen with
      | [x, z], _ => exact ⟨x, z, rfl⟩
    have ht : RowsTie od K wslot [cw, cv] := by
      rw [hmiss, rowsMissing] at hm
      by_contra h
      simp [h] at hm
    exact ⟨cw, cv, rfl, fun N hN hN0 ω => rowsTie_sum rfl ht ((hin 0 (by simp)).2 (hasm cw (by simp))).1 hN hN0 ω⟩
  refine convexRead_localSound hcr (fun cs hcs hm hasm N hN hN0 ω i hi => ?_)
    fun cs e hcs hm hasm hrule a ha hla => ?_
  · obtain ⟨cw, cv, rfl, hsum⟩ := hrows cs hcs hm hasm
    obtain ⟨h0, h1⟩ := hsum N hN (le_max_left _ _ |>.trans hN0) ω i hi
    simp only [inputs_getD_vals]
    exact ⟨h0, h1.le⟩
  obtain ⟨cw, cv, rfl, hsum⟩ := hrows cs hcs hm hasm
  obtain ⟨hlc, hin⟩ := concF_getD hcr.2.1 hcs
  obtain rfl : a = 1 := by_contra fun h => hla (ite_eq_right_iff.mpr fun h1 => absurd h1 h)
  have hv := attend_rule_val (A := A) hr hk hcr.1 hkx hrule
  obtain ⟨hint, hh⟩ := (hin 0 (by simp)).1 (hasm cw (by simp))
  have hCK : 0 < 1 / CK := by
    obtain ⟨hod, hK, -⟩ := hb (max 1 cw.N0) (le_max_left _ _)
    obtain ⟨ω⟩ : Nonempty Ω := nonempty_of_isProbabilityMeasure μ
    exact one_div_pos.mpr (lt_of_lt_of_le (Nat.cast_pos.mpr (attend_keys_pos hod
      (fun ω i hi => (hsum _ (le_max_left _ _) (le_max_right _ _) ω i hi).2) ω)) hK)
  have hw0 : 0 ≤ val A r cw.exp := by
    refine exp_nonneg_of_lower (C := Cw * cw.hi) (N0 := cw.N0) hCK fun N hN hN0 => ?_
    obtain ⟨hod, hK, hload⟩ := hb N hN
    have hlow := attend_weights_lower hod hK (fun ω i hi => (hsum N hN hN0 ω i hi).2) hload
    have hE : 1 / CK ≤ Cw * ems μ (ins.dims.getD 0 0) (ins.vals.getD 0 0) N := by
      rw [ems, ← integral_const_mul]
      calc 1 / CK = ∫ _ω, 1 / CK ∂μ := by simp
        _ ≤ _ := integral_mono (integrable_const _) ((hint N hN hN0).const_mul _) hlow
    have hCw : 0 ≤ Cw := by
      by_contra hC
      nlinarith [mul_nonpos_of_nonpos_of_nonneg (not_le.mp hC).le (ems_nonneg μ (ins.dims.getD 0 0)
        (ins.vals.getD 0 0) N)]
    exact hE.trans ((mul_le_mul_of_nonneg_left (hh.2 N hN hN0).1 hCw).trans_eq (by simp; ring))
  simp only [List.getElem_cons_succ, List.getElem_cons_zero, hkx0, zero_div, zero_add] at hv ⊢
  linarith

end convex

end TensorEngine.AbsInt
