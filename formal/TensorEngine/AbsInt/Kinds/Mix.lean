/- Local soundness of the convex reads at init under `Pre/Mix.lean` (`pool`, `depth_read`, `attend` over sizes of
   scale N^0), for any sub-probability weights measurable in the inputs and own draws (the ops' softmax weights are
   one instance; no Ops op is modelled): Jensen per output entry (`depthmix_convex_bound_identity_holds`:
   (Σ_k w_k y_k)² ≤ Σ_k y_k², any joint law of weights and values) and the slots' load give
   E ms(out) ≤ Σ_a load_a E ms(x_a), at the rule's exponent since it dominates every loaded input's (read from the
   generated rules' runs, `Reading the rules`). -/
import Mathlib.Data.List.GetD
import TensorEngine.AbsInt.Kinds.Shape
import TensorEngine.AbsInt.Law
import TensorEngine.AbsInt.Obligation
import TensorEngine.AbsInt.Pre.Mix
import TensorEngine.OpsReal.Sinkhorn
import TensorEngine.Proofs.DepthMix
import TensorEngine.Proofs.RuleCheck.BackwardBasic
import TensorEngine.Proofs.RuleCheck.ScaleRule

namespace TensorEngine.AbsInt

open Rules Exp MeasureTheory Pre

variable {Ω : Type*} [MeasurableSpace Ω] {A : Finset String} {r : String → ℝ} {asm : String → Prop}
  {S : String → ℝ → MeasurableSpace Ω}

/-! ### Reading the rules -/

section rules

/-- A claim's terms on every combination of its arguments are among `claimTerms`'. -/
theorem mem_claimTerms_aux (c : Claim) : ∀ (l : List (List (String × Exp))) (acc : List Exp) (s : Effects)
    (ts : List Exp) (s' : Effects),
    (l.foldlM (fun acc env => do let t ← c.exponent env; return acc ++ t) acc).run s = .ok (ts, s') →
      (∀ m ∈ acc, m ∈ ts) ∧ ∀ e ∈ l, ∀ t ∈ c.terms, ∀ m, c.termValue e t = .ok m → m ∈ ts := by
  intro l
  induction l with
  | nil =>
    intro acc s ts s' h
    simp only [List.foldlM_nil] at h
    obtain ⟨rfl, -⟩ := Prod.mk.inj (Except.ok.inj h)
    simp
  | cons e l ih =>
    intro acc s ts s' h
    simp only [List.foldlM_cons] at h
    obtain ⟨acc', s1, h1, h2⟩ := run_bind_ok' _ _ _ _ _ h
    obtain ⟨tsE, s2, h3, h4⟩ := run_bind_ok' _ _ _ _ _ h1
    obtain ⟨rfl, -⟩ := Prod.mk.inj (Except.ok.inj h4)
    obtain ⟨hacc, hrest⟩ := ih _ _ _ _ h2
    have hE : c.terms.mapM (c.termValue e) = .ok tsE := by
      simp only [Claim.exponent, StateT.run, StateT.lift] at h3
      cases hm : c.terms.mapM (c.termValue e) with
      | error _ => rw [hm] at h3; cases h3
      | ok v => rw [hm] at h3; cases h3; rfl
    refine ⟨fun m hm => hacc m (List.mem_append_left _ hm), fun e' he' t ht m hm => ?_⟩
    rcases List.mem_cons.mp he' with rfl | he'
    · obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem ht
      have hf := mapM_forall₂ _ _ _ hE
      have := (List.forall₂_iff_get.mp hf).2 i hi (hf.length_eq ▸ hi)
      simp only [List.get_eq_getElem] at this
      rw [hm] at this
      cases this
      exact hacc _ (List.mem_append_right _ (List.getElem_mem _))
    · exact hrest e' he' t ht m hm

/-- A claim's term on a combination of its arguments is among the terms a successful `claimTerms` returns. -/
theorem mem_claimTerms {c : Claim} {vals : List (String × List Exp)} {s s' : Effects} {ts : List Exp}
    (h : (claimTerms c vals false).run s = .ok (ts, s')) {e : List (String × Exp)} (he : e ∈ combinations vals)
    {t : List (String × Rat)} (ht : t ∈ c.terms) {m : Exp} (hm : c.termValue e t = .ok m) : m ∈ ts := by
  unfold claimTerms at h
  exact (mem_claimTerms_aux c _ [] s ts s' (by simpa using h)).2 e he t ht m hm

/-- A sequence's run: its effect's, then its value's. -/
theorem eval_seq_run {env : Env} {a b : Expr} {s s' : Effects} {ts : List Exp}
    (h : (eval env (.seq a b)).run s = .ok (ts, s')) :
    ∃ v s1, (eval env a).run s = .ok (v, s1) ∧ (eval env b).run s1 = .ok (ts, s') := by
  simp only [eval] at h
  exact run_bind_ok' _ _ _ _ _ h

/-- A pruned expression's run prunes its terms. -/
theorem eval_prune_run {env : Env} {e : Expr} {s s' : Effects} {ts : List Exp}
    (h : (eval env (.prune e)).run s = .ok (ts, s')) : ∃ ts0, (eval env e).run s = .ok (ts0, s') ∧ ts = prune ts0 := by
  simp only [eval] at h
  obtain ⟨ts0, s1, h1, h2⟩ := run_bind_ok' _ _ _ _ _ h
  obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Except.ok.inj h2)
  exact ⟨ts0, h1, rfl⟩

/-- A claim's run: its arguments', then `claimTerms`. -/
theorem eval_claim_run {env : Env} {c : Claim} {args : Args} {present : Bool} {s s' : Effects} {ts : List Exp}
    (h : (eval env (.claim c args present)).run s = .ok (ts, s')) :
    ∃ vals s1, (evalArgs env args).run s = .ok (vals, s1) ∧ (claimTerms c vals present).run s1 = .ok (ts, s') := by
  simp only [eval] at h
  exact run_bind_ok' _ _ _ _ _ h

/-- The arguments' run, one at a time. -/
theorem evalArgs_cons {env : Env} {n : String} {e : Expr} {rest : Args} {s s' : Effects}
    {vals : List (String × List Exp)} (h : (evalArgs env (.cons n e rest)).run s = .ok (vals, s')) :
    ∃ ts s1 vs, (eval env e).run s = .ok (ts, s1) ∧ (evalArgs env rest).run s1 = .ok (vs, s') ∧
      vals = (n, ts) :: vs := by
  simp only [evalArgs] at h
  obtain ⟨ts, s1, h1, h2⟩ := run_bind_ok' _ _ _ _ _ h
  obtain ⟨vs, s2, h3, h4⟩ := run_bind_ok' _ _ _ _ _ h2
  obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Except.ok.inj h4)
  exact ⟨ts, s1, vs, h1, h3, rfl⟩

theorem evalArgs_nil {env : Env} {s s' : Effects} {vals : List (String × List Exp)}
    (h : (evalArgs env .nil).run s = .ok (vals, s')) : vals = [] := by
  simp only [evalArgs] at h
  exact (Prod.mk.inj (Except.ok.inj h)).1.symm

/-- An expression whose run is pure gives its value. -/
theorem eval_pure_run {env : Env} {e : Expr} {v : List Exp} (he : ∀ s, (eval env e).run s = .ok (v, s))
    {s s' : Effects} {ts : List Exp} (h : (eval env e).run s = .ok (ts, s')) : ts = v := by
  rw [he] at h
  exact (Prod.mk.inj (Except.ok.inj h)).1.symm

/-- A term of the pruned list's max dominates every term of the list. -/
theorem val_le_of_prune (hr : ∀ a, 0 ≤ r a) {ts0 : List Exp} {t e : Exp} (ht : t ∈ ts0)
    (hm : maxList (prune ts0) = some e) : val A r t ≤ val A r e := by
  obtain ⟨u, hu, hle⟩ := prune_dominates ts0 t ht
  exact val_mono A r hr fun z => (hle z).trans (le_maxList hm u hu z)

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

theorem except_map_ok {α β : Type} {f : α → β} {E : Except String α} {b : β} (h : f <$> E = .ok b) :
    ∃ a, E = .ok a ∧ f a = b := by
  cases E with
  | error _ => cases h
  | ok a => exact ⟨a, rfl, Except.ok.inj h⟩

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

/-- The executed row softmax over ℝ is a probability vector. -/
theorem softmaxRow_prob {n : ℕ} (hn : 0 < n) (x : Fin n → ℝ) :
    (∀ j, 0 ≤ Ops.softmaxRow x j) ∧ ∑ j, Ops.softmaxRow x j = 1 := by
  simp only [Ops.softmaxRow, Ops.sumFin_eq_sum, Ops.exp_real]
  have hS : 0 < ∑ k, Real.exp (x k - Ops.maxFin n x) :=
    Finset.sum_pos (fun k _ => Real.exp_pos _) ⟨⟨0, hn⟩, Finset.mem_univ _⟩
  exact ⟨fun j => (div_pos (Real.exp_pos _) hS).le, by rw [← Finset.sum_div, div_self hS.ne']⟩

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
    {wt : ℝ → Ω → List (ℕ → ℝ) → ℕ → ℕ → ℝ} {load : ℕ → ℝ} {ins : Inputs Ω} (hw : SubProb od K wt ins)
    (hL : SlotLoad od K slot load ins) {N : ℝ} (hN : 1 ≤ N) (ω : Ω) :
    ms (od N) (convexExec od K slot wt N ω (ins.vals.map (· N ω))) ≤
      ∑ a ∈ Finset.range ins.dims.length, load a * ms ((ins.dims.getD a 0) N) ((ins.vals.getD a 0) N ω) := by
  have h := (hL N hN).2 (ins.vals.map (· N ω))
  simp only [inputs_getD_vals] at h
  refine le_trans ?_ h
  rw [ms, Finset.sum_range]
  refine div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ => ?_) (Nat.cast_nonneg _)
  simp only [convexExec, i.2, ite_true]
  obtain ⟨h0, h1⟩ := hw N hN ω i i.2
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

omit [MeasurableSpace Ω] in
/-- The node's own draws are among its tracked sources. -/
theorem src_sub_deps {n : Node Ω} {cs : List Cert} {X : List String} (h : n.deps cs = some X) :
    ∀ l ∈ n.op.src.getD [], l ∈ X := by
  cases hs : n.op.src with
  | none => simp
  | some L =>
    cases hd : cs.mapM (·.deps) with
    | none => simp [Node.deps, FOp.deps, hs, hd] at h
    | some ds =>
      simp only [Node.deps, FOp.deps, hs, List.mapM_map, CompTriple.comp_eq, hd, Option.bind_eq_bind,
        Option.bind_some, Option.pure_def, Option.some.injEq] at h
      intro l hl
      exact h ▸ List.mem_eraseDups.mpr (List.mem_append_left _ (by simpa using hl))

/-- Each input's threshold is at most `convexκ`'s. -/
theorem N0_le_foldr : ∀ (cs : List Cert), ∀ c ∈ cs, c.N0 ≤ cs.foldr (fun (c : Cert) (t : ℝ) => Max.max c.N0 t) 0
  | [], _, h => by simp at h
  | c0 :: cs, c, h => by
    rcases List.mem_cons.mp h with rfl | h
    · exact le_max_left _ _
    · exact (N0_le_foldr cs c h).trans (le_max_right _ _)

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

/-- **A convex read is locally sound** wherever the rule's exponent dominates every loaded input's:
    E ms(out) ≤ Σ_a load_a E ms(x_a) ≤ (Σ_a load_a hi_a) N^(2 val e) beyond the inputs' thresholds (upper only, any
    joint law); no law fact, the sources the node's own draws and its inputs'. -/
theorem convexRead_localSound {load : ℕ → ℝ} {K : ℝ → ℕ} {slot : ℝ → ℕ → ℕ → Option (ℕ × ℕ)}
    {wt : ℝ → Ω → List (ℕ → ℝ) → ℕ → ℕ → ℝ} {n : Node Ω} {μ : Measure Ω} {ins : Inputs Ω} {od : ℝ → ℕ}
    (hcr : ConvexRead load K slot wt S n ins od)
    (hdom : ∀ cs e, List.Forall₂ (fun t c => ConcF A r asm S μ t.1 t.2 c) (ins.dims.zip ins.vals) cs →
      (∀ c ∈ cs, ∀ s ∈ c.stated, asm s) → n.rule.rule (cs.map (·.exp)) = some e →
      ∀ a (ha : a < cs.length), load a ≠ 0 → val A r cs[a].exp ≤ val A r e) :
    n.LocalSound A r asm S μ ins od := by
  obtain ⟨-, hlen, hload, hexec, hκ, hlaw, hw, hL, hWsrc, hWm⟩ := hcr
  intro cs c hcs _ hc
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
      (∀ N : ℝ, 1 ≤ N → Integrable (fun ω => ms ((ins.dims.getD a 0) N) ((ins.vals.getD a 0) N ω)) μ) ∧
      (∃ ha : a < cs.length, Holds A r (ems μ (ins.dims.getD a 0) (ins.vals.getD a 0)) cs[a] ∧
        DepsHold S (ins.dims.getD a 0) (ins.vals.getD a 0) cs[a].deps) ∧
      VecMeas (fun _ => ‹_›) (ins.dims.getD a 0) (ins.vals.getD a 0) := fun hasm a ha => by
    have hac : a < cs.length := hlc ▸ ha
    have hs := hasm _ (List.getElem_mem hac)
    obtain ⟨hi, hh⟩ := (hin a hac).1 hs
    obtain ⟨-, hd, hm⟩ := (hin a hac).2 hs
    exact ⟨hi, ⟨hac, hh, hd⟩, hm⟩
  have hmeas : (∀ c ∈ cs, ∀ s ∈ c.stated, asm s) → ∀ N : ℝ, 1 ≤ N →
      Measurable fun ω (i : Fin (od N)) => convexExec od K slot wt N ω (ins.vals.map (· N ω)) i :=
    fun hasm N hN => measurable_convexExec hL hN (hWm N _ hN (fun a ha => (hfa hasm a ha).2.2 N hN)
      fun l hl => hWsrc l hl N) fun a ha => (hfa hasm a ha).2.2 N hN
  refine ⟨fun hasm => ?_, fun hasm => ?_⟩
  · have hs := hst hasm
    have hI : ∀ N : ℝ, 1 ≤ N → Integrable (fun ω => ∑ a ∈ Finset.range ins.dims.length,
        load a * ms ((ins.dims.getD a 0) N) ((ins.vals.getD a 0) N ω)) μ := fun N hN =>
      integrable_finsetSum _ fun a ha => ((hfa hs a (Finset.mem_range.mp ha)).1 N hN).const_mul _
    have hle : ∀ N : ℝ, 1 ≤ N → ∀ ω, ms (od N) (convexExec od K slot wt N ω (ins.vals.map (· N ω))) ≤
        ∑ a ∈ Finset.range ins.dims.length, load a * ms ((ins.dims.getD a 0) N) ((ins.vals.getD a 0) N ω) :=
      fun N hN ω => convexExec_ms_le hw hL hN ω
    have hint : ∀ N : ℝ, 1 ≤ N → Integrable (fun ω => ms (od N) (convexExec od K slot wt N ω
        (ins.vals.map (· N ω)))) μ := fun N hN =>
      (hI N hN).mono' (measurable_ms (hmeas hs N hN)).aestronglyMeasurable
        (Filter.Eventually.of_forall fun ω => by rw [Real.norm_of_nonneg (ms_nonneg _ _)]; exact hle N hN ω)
    refine ⟨hint, fun l hl => by simp [Cert.of, hκ, convexκ] at hl, fun N hN hN0 => ⟨?_, fun l hl => by
      simp [Cert.of, hκ, convexκ] at hl⟩⟩
    simp only [Cert.of, hκ, convexκ] at hN0 ⊢
    calc ems μ od (fun N ω => convexExec od K slot wt N ω (ins.vals.map (· N ω))) N
        ≤ ∫ ω, ∑ a ∈ Finset.range ins.dims.length, load a * ms ((ins.dims.getD a 0) N) ((ins.vals.getD a 0) N ω) ∂μ :=
          integral_mono (hint N hN) (hI N hN) (hle N hN)
      _ = ∑ a ∈ Finset.range ins.dims.length, load a * ems μ (ins.dims.getD a 0) (ins.vals.getD a 0) N := by
          rw [integral_finsetSum _ fun a ha => ((hfa hs a (Finset.mem_range.mp ha)).1 N hN).const_mul _]
          exact Finset.sum_congr rfl fun a _ => integral_const_mul _ _
      _ ≤ ∑ a ∈ Finset.range cs.length, load a * ((cs[a]?).map (·.hi)).getD 0 * N ^ (2 * val A r e) := by
          rw [hlc]
          refine Finset.sum_le_sum fun a ha => ?_
          obtain ⟨hac, hh, -⟩ := (hfa hs a (Finset.mem_range.mp ha)).2.1
          rcases eq_or_ne (load a) 0 with h0 | h0
          · simp [h0]
          rw [List.getElem?_eq_getElem hac, Option.map_some, Option.getD_some, mul_assoc]
          exact mul_le_mul_of_nonneg_left ((hh.2 N hN ((N0_le_foldr cs _ (List.getElem_mem hac)).trans hN0)).1.trans
            (mul_le_mul_of_nonneg_left (Real.rpow_le_rpow_of_exponent_le hN (by
              linarith [hdom cs e hcs hs hrule a hac h0])) (hh.hi_nonneg (ems_nonneg _ _ _)))) (hload a)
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
  intro A r hr asm S n μ ins od hk ⟨⟨K, slot, wt, hcr⟩, hload, hlen, b, hb, hb0⟩
  refine convexRead_localSound hcr fun cs e hcs _ hrule a ha hla => ?_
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
  intro A r hr asm S n μ ins od hk ⟨⟨K, slot, wt, hcr⟩, hsizes, hlen, δ, hδ, hδ0⟩
  refine convexRead_localSound hcr fun cs e hcs _ hrule a ha _ => ?_
  obtain ⟨hlc, -⟩ := concF_getD hcr.2.1 hcs
  exact depthRead_rule_val hr hk hcr.1 hδ hδ0 (by simp [hsizes, hlc]) (by simp [hlc, hlen]) hrule _
    (List.mem_map_of_mem (List.getElem_mem ha))

/-- A bound `m ≤ C N^(2v)` with `m > 0` along the ray beyond some threshold forces `v ≥ 0`. -/
theorem exp_nonneg_of_lower {v C m N0 : ℝ} (hm : 0 < m) (h : ∀ N : ℝ, 1 ≤ N → N0 ≤ N → m ≤ C * N ^ (2 * v)) :
    0 ≤ v := by
  by_contra hv
  replace hv := not_le.mp hv
  have hC : 0 < C := by
    have := h (max 1 N0) (le_max_left _ _) (le_max_right _ _)
    have hp : 0 < max 1 N0 ^ (2 * v) := Real.rpow_pos_of_pos (by positivity) _
    by_contra hC
    nlinarith [mul_nonpos_of_nonpos_of_nonneg (not_lt.mp hC) hp.le]
  set T := (m / (2 * C)) ^ (2 * v)⁻¹
  have hT : 0 < T := Real.rpow_pos_of_pos (by positivity) _
  set N := max (max 1 N0) T
  have hNT : N ^ (2 * v) ≤ m / (2 * C) := by
    calc N ^ (2 * v) ≤ T ^ (2 * v) := Real.rpow_le_rpow_of_nonpos hT (le_max_right _ _) (by linarith)
      _ = m / (2 * C) := Real.rpow_inv_rpow (by positivity) (by linarith)
  have := h N ((le_max_left _ _).trans (le_max_left _ _)) ((le_max_right _ _).trans (le_max_left _ _))
  have h2 : C * N ^ (2 * v) ≤ m / 2 := by
    calc C * N ^ (2 * v) ≤ C * (m / (2 * C)) := mul_le_mul_of_nonneg_left hNT hC.le
      _ = m / 2 := by field_simp
  linarith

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

omit [MeasurableSpace Ω] in
/-- `Pre.attendFixed`'s row sums for probabilities an executed `Ops.softmaxRow` produces: if input 0's entry at
    `wslot N i k` is entry `k` of the softmax of a row of `K N ≥ 1` logits, every row sums to 1 for every draw. -/
theorem attend_rows_softmax {od K : ℝ → ℕ} {wslot : ℝ → ℕ → ℕ → ℕ} {p : ℝ → Ω → ℕ → ℝ} {N : ℝ} (hK : 0 < K N)
    (z : Ω → ℕ → Fin (K N) → ℝ)
    (hp : ∀ ω, ∀ i < od N, ∀ k : Fin (K N), p N ω (wslot N i k) = Ops.softmaxRow (z ω i) k) :
    ∀ ω, ∀ i < od N, ∑ k : Fin (K N), p N ω (wslot N i k) = 1 := fun ω i hi => by
  simp only [hp ω i hi]
  exact (softmaxRow_prob hK (z ω i)).2

/-- **`attend` over keys of scale `N^0` is sound at init** (`Pre.attendFixed CK Cw`): the convex read of the values
    by the probabilities (any joint law of the two), upper constant `CK hi_v`, at the rule's exponent
    (claims.ATTEND_MEAN_PLUS_NOISE in either branch: its noise term `keys/2 + weight + noise` dominates the values'
    since the keys' value is 0 and the probabilities' exponent is ≥ 0, their mean square being ≥ 1/(CK Cw)). -/
theorem attend_kindSound (CK Cw : ℝ) : KindSound "attend" (Pre.attendFixed (Ω := Ω) CK Cw) := by
  intro A r hr asm S n μ ins od hk ⟨K, slot, wslot, hcr, hlen, hμ, kx, hkx, hkx0, hb⟩
  refine convexRead_localSound hcr fun cs e hcs hasm hrule a ha hla => ?_
  obtain ⟨hlc, hin⟩ := concF_getD hcr.2.1 hcs
  obtain rfl : a = 1 := by_contra fun h => hla (ite_eq_right_iff.mpr fun h1 => absurd h1 h)
  obtain ⟨cw, cv, rfl⟩ : ∃ cw cv, cs = [cw, cv] := by
    match cs, hlc.trans hlen with
    | [x, z], _ => exact ⟨x, z, rfl⟩
  have hv := attend_rule_val (A := A) hr hk hcr.1 hkx hrule
  obtain ⟨hint, hh⟩ := (hin 0 (by simp)).1 (hasm cw (by simp))
  have hCK : 0 < 1 / CK := by
    obtain ⟨hod, hK, hsum, -⟩ := hb 1 le_rfl
    obtain ⟨ω⟩ : Nonempty Ω := nonempty_of_isProbabilityMeasure μ
    exact one_div_pos.mpr (lt_of_lt_of_le (Nat.cast_pos.mpr (attend_keys_pos hod hsum ω)) hK)
  have hw0 : 0 ≤ val A r cw.exp := by
    refine exp_nonneg_of_lower (C := Cw * cw.hi) (N0 := cw.N0) hCK fun N hN hN0 => ?_
    obtain ⟨hod, hK, hsum, hload⟩ := hb N hN
    have hlow := attend_weights_lower hod hK hsum hload
    have hE : 1 / CK ≤ Cw * ems μ (ins.dims.getD 0 0) (ins.vals.getD 0 0) N := by
      rw [ems, ← integral_const_mul]
      calc 1 / CK = ∫ _ω, 1 / CK ∂μ := by simp
        _ ≤ _ := integral_mono (integrable_const _) ((hint N hN).const_mul _) hlow
    have hCw : 0 ≤ Cw := by
      by_contra hC
      nlinarith [mul_nonpos_of_nonpos_of_nonneg (not_le.mp hC).le (ems_nonneg μ (ins.dims.getD 0 0)
        (ins.vals.getD 0 0) N)]
    exact hE.trans ((mul_le_mul_of_nonneg_left (hh.2 N hN hN0).1 hCw).trans_eq (by simp; ring))
  simp only [List.getElem_cons_succ, List.getElem_cons_zero, hkx0, zero_div, zero_add] at hv ⊢
  linarith

end convex

/-! ### Non-vacuity -/

section witness

/-- On one point, `d N ≠ 0` entries equal to `f N` with `f N² ∈ [lo, hi] N^(2 val e)` hold `(e; lo, hi)` from 1, no
    law claimed, a function of no draw. -/
theorem fixed_concF (asm : String → Prop) (S : String → ℝ → MeasurableSpace Unit) {d : ℝ → ℕ}
    (hd : ∀ N : ℝ, 1 ≤ N → d N ≠ 0) {e : Exp} {hi lo : ℝ} (hlo : 0 < lo) (f : ℝ → ℝ)
    (hf : ∀ N : ℝ, 1 ≤ N → lo * N ^ (2 * val A r e) ≤ f N ^ 2 ∧ f N ^ 2 ≤ hi * N ^ (2 * val A r e)) :
    ConcF A r asm S (Measure.dirac ()) d (fun N _ _ => f N) ⟨e, hi, some lo, 1, [], {}, some []⟩ := by
  refine ⟨fun _ => ⟨fun N _ => Integrable.of_finite, fun l hl => by cases hl; exact hlo, fun N hN _ => ?_⟩,
    fun _ => ⟨lawHolds_unknown _ _ _ _ _, depsHold_const S _ [] fun N _ => f N, fun _ _ => measurable_const⟩⟩
  simp only [ems, integral_dirac, ms_const (hd N hN)]
  exact ⟨(hf N hN).2, fun l hl => by cases hl; exact (hf N hN).1⟩

/-- `N` (width¹, exact) on `⌈N⌉` entries. -/
theorem width_ceil_concF (asm : String → Prop) (S : String → ℝ → MeasurableSpace Unit) :
    ConcF {"width"} (fun _ => 1) asm S (Measure.dirac ()) (fun N => ⌈N⌉₊) (fun N _ _ => N)
      ⟨[("width", 1)], 1, some 1, 1, [], {}, some []⟩ :=
  fixed_concF asm S (fun N hN => (Nat.ceil_pos.mpr (by linarith)).ne') one_pos (fun N => N) fun N _ => by
    have hv : val {"width"} (fun _ => 1) [("width", 1)] = 1 := by simp [val, Exp.get]
    rw [hv, mul_one, Real.rpow_two]
    simp

/-- `q > 0` (`O(1)`, exact) on `⌈N⌉` entries. -/
theorem const_ceil_concF (asm : String → Prop) (S : String → ℝ → MeasurableSpace Unit) (q : ℝ) (hq : 0 < q) :
    ConcF {"width"} (fun _ => 1) asm S (Measure.dirac ()) (fun N => ⌈N⌉₊) (fun _ _ _ => q)
      ⟨Exp.one, q ^ 2, some (q ^ 2), 1, [], {}, some []⟩ :=
  fixed_concF asm S (fun N hN => (Nat.ceil_pos.mpr (by linarith)).ne') (by positivity) (fun _ => q) fun N _ => by simp [val_one]

/-- A witness's slots read `c` copies of each entry of one input: their squares average to `c ms(x)`. -/
theorem copies_load (d : ℕ) (c : ℝ) (x : ℕ → ℝ) : (∑ i : Fin d, c * x i ^ 2) / d = c * ms d x := by
  rw [← Finset.mul_sum, Fin.sum_univ_eq_sum_range (fun i => x i ^ 2), ms, mul_div_assoc]

/-- Pool's witness weights: the row softmax of logit `i` repeated over output entry `i`'s two slots. -/
noncomputable def poolWt : ℝ → Unit → List (ℕ → ℝ) → ℕ → ℕ → ℝ := fun _ _ xs i k =>
  if h : k < 2 then Ops.softmaxRow (n := 2) (fun _ => xs.getD 1 0 i) ⟨k, h⟩ else 0

/-- The pool witness node: `⌈N⌉` outputs, output `i` a window of 2 slots on value `i`, weights `poolWt`. -/
noncomputable def poolWitness : Node Unit :=
  { op := ⟨{ kind := "pool", block := some Exp.one }, [0, 1], none, {}⟩
    exec := convexExec (fun N => ⌈N⌉₊) (fun _ => 2) (fun _ i _ => some (0, i)) poolWt
    κ := convexκ fun a => if a = 0 then 2 else 0 }

/-- **`Pre.poolFixed` is satisfiable with a nonzero exponent**: values `N` (width¹) and logits 1 within their
    certificates, and the run computes `(width¹; hi = 2)`. -/
theorem pool_witness (asm : String → Prop) (S : String → ℝ → MeasurableSpace Unit) :
    let d : ℝ → ℕ := fun N => ⌈N⌉₊
    let ins : Inputs Unit := ⟨[d, d], [fun N _ _ => N, fun _ _ _ => 1]⟩
    let cs : List Cert := [⟨[("width", 1)], 1, some 1, 1, [], {}, some []⟩, ⟨Exp.one, 1 ^ 2, some (1 ^ 2), 1, [], {},
      some []⟩]
    Pre.poolFixed (fun a => if a = 0 then 2 else 0) {"width"} (fun _ => 1) asm S poolWitness (Measure.dirac ()) ins d ∧
      List.Forall₂ (fun t c => ConcF {"width"} (fun _ => 1) asm S (Measure.dirac ()) t.1 t.2 c) (ins.dims.zip ins.vals) cs ∧
      ∃ c, poolWitness.certify cs = some c ∧ c.exp = [("width", 1)] ∧ c.hi = 2 := by
  intro d ins cs
  refine ⟨⟨⟨fun _ => 2, fun _ i _ => some (0, i), poolWt, rfl, rfl, fun a => by positivity, rfl, rfl, rfl,
    fun N _ ω i _ => ?_, fun N _ => ⟨?_, fun xs => ?_⟩,
    fun l hl => by simp [poolWitness, FOp.src, drawOf, drawTable] at hl,
    fun N m _ _ _ i k => Subsingleton.measurable⟩, fun a ha => by simp [ha], rfl, Exp.one, rfl, by simp⟩,
    .cons (width_ceil_concF asm S) (.cons (const_ceil_concF asm S 1 one_pos) .nil), ?_⟩
  · refine ⟨fun k hk => ?_, ?_⟩
    · simp only [poolWt, hk, dite_true]
      exact (softmaxRow_prob (by norm_num) _).1 _
    · simp only [poolWt, Fin.is_lt, dite_true, Fin.eta]
      exact (softmaxRow_prob (by norm_num) _).2.le
  · intro i hi k _ a j h
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj h)
    exact ⟨by simp [ins], hi⟩
  · simp only [slotVal, Fin.sum_univ_two, ← two_mul, copies_load]
    simp [ins, d]
  have hrule : poolWitness.rule.rule [[("width", 1)], Exp.one] = some [("width", 1)] := by decide +kernel
  have hf : poolWitness.fresh cs = true := rfl
  have hmap : cs.map (·.exp) = [[("width", 1)], Exp.one] := rfl
  refine ⟨_, by rw [Node.certify]; simp only [hf, ↓reduceIte]; rw [hmap, hrule]; rfl, rfl, ?_⟩
  simp [Cert.of, poolWitness, convexκ, cs]

/-- The depth read witness node: `⌈N⌉` outputs, output `i` reading entry `i` of the stack (one source) and of the
    partial with uniform weights 1/2, no pseudo-query scale (`p = some ⟨none, none, none⟩`: the coherent branch). -/
noncomputable def depthReadWitness : Node Unit :=
  { op := ⟨{ kind := "depth_read", stackDepth := some Exp.one, inputSizes := [[("width", 1)], [("width", 1)]] },
      [0, 1], some ⟨none, none, none⟩, {}⟩
    exec := convexExec (fun N => ⌈N⌉₊) (fun _ => 2) (fun _ i k => some (k, i)) fun _ _ _ _ _ => 1 / 2
    κ := convexκ fun a => if a < 2 then 1 else 0 }

/-- **`Pre.depthReadFixed` is satisfiable with a nonzero exponent**: stack and partial `N` (width¹) within their
    certificates, and the run computes `(width¹; hi = 2)`. -/
theorem depthRead_witness (asm : String → Prop) (S : String → ℝ → MeasurableSpace Unit) :
    let d : ℝ → ℕ := fun N => ⌈N⌉₊
    let ins : Inputs Unit := ⟨[d, d], [fun N _ _ => N, fun N _ _ => N]⟩
    let cs : List Cert :=
      [⟨[("width", 1)], 1, some 1, 1, [], {}, some []⟩, ⟨[("width", 1)], 1, some 1, 1, [], {}, some []⟩]
    Pre.depthReadFixed (fun a => if a < 2 then 1 else 0) {"width"} (fun _ => 1) asm S depthReadWitness (Measure.dirac ()) ins
        d ∧
      List.Forall₂ (fun t c => ConcF {"width"} (fun _ => 1) asm S (Measure.dirac ()) t.1 t.2 c) (ins.dims.zip ins.vals) cs ∧
      ∃ c, depthReadWitness.certify cs = some c ∧ c.exp = [("width", 1)] ∧ c.hi = 2 := by
  intro d ins cs
  refine ⟨⟨⟨fun _ => 2, fun _ i k => some (k, i), fun _ _ _ _ _ => 1 / 2, rfl, rfl,
    fun a => by dsimp only; split_ifs <;> norm_num, rfl, rfl, rfl,
    fun N _ ω i _ => ⟨fun k _ => by norm_num, by simp⟩, fun N _ => ⟨?_, fun xs => ?_⟩,
    fun l hl => by simp [depthReadWitness, FOp.src, drawOf, drawTable] at hl,
    fun N m _ _ _ i k => Subsingleton.measurable⟩, rfl, le_rfl, Exp.one, rfl, by simp⟩,
    .cons (width_ceil_concF asm S) (.cons (width_ceil_concF asm S) .nil), ?_⟩
  · intro i hi k hk a j h
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj h)
    exact ⟨by simpa [ins] using hk, by interval_cases k <;> simpa [ins] using hi⟩
  · have h0 := copies_load ⌈N⌉₊ 1 (xs.getD 0 0)
    have h1 := copies_load ⌈N⌉₊ 1 (xs.getD 1 0)
    simp only [slotVal, Fin.sum_univ_two, Finset.sum_add_distrib, add_div, Fin.val_zero, Fin.val_one]
    simp only [one_mul] at h0 h1
    simp [ins, d, Finset.sum_range_succ] at h0 h1 ⊢
    linarith
  have hrule : depthReadWitness.rule.rule [[("width", 1)], [("width", 1)]] = some [("width", 1)] := by
    decide +kernel
  have hf : depthReadWitness.fresh cs = true := rfl
  have hmap : cs.map (·.exp) = [[("width", 1)], [("width", 1)]] := rfl
  refine ⟨_, by rw [Node.certify]; simp only [hf, ↓reduceIte]; rw [hmap, hrule]; rfl, rfl, ?_⟩
  simp [Cert.of, depthReadWitness, convexκ, cs, Finset.sum_range_succ]
  norm_num

/-- The attend witness node: `⌈N⌉` outputs, output `i` over 2 keys, each reading value `i` with probability entry
    `i`. -/
noncomputable def attendWitness : Node Unit :=
  { op := ⟨{ kind := "attend", keys := some Exp.one }, [0, 1], none, {}⟩
    exec := convexExec (fun N => ⌈N⌉₊) (fun _ => 2) (fun _ i _ => some (1, i)) fun _ _ xs i _ => xs.getD 0 0 i
    κ := convexκ fun a => if a = 1 then 2 else 0 }

/-- **`Pre.attendFixed` is satisfiable with a nonzero exponent** (`CK = Cw = 2`): probabilities 1/2 and values `N`
    (width¹) within their certificates, and the run computes `(width¹; hi = 2)`. -/
theorem attend_witness (asm : String → Prop) (S : String → ℝ → MeasurableSpace Unit) :
    let d : ℝ → ℕ := fun N => ⌈N⌉₊
    let ins : Inputs Unit := ⟨[d, d], [fun _ _ _ => 1 / 2, fun N _ _ => N]⟩
    let cs : List Cert := [⟨Exp.one, (1 / 2) ^ 2, some ((1 / 2) ^ 2), 1, [], {}, some []⟩,
      ⟨[("width", 1)], 1, some 1, 1, [], {}, some []⟩]
    Pre.attendFixed 2 2 {"width"} (fun _ => 1) asm S attendWitness (Measure.dirac ()) ins d ∧
      List.Forall₂ (fun t c => ConcF {"width"} (fun _ => 1) asm S (Measure.dirac ()) t.1 t.2 c) (ins.dims.zip ins.vals) cs ∧
      ∃ c, attendWitness.certify cs = some c ∧ c.exp = [("width", 1)] ∧ c.hi = 2 := by
  intro d ins cs
  refine ⟨⟨fun _ => 2, fun _ i _ => some (1, i), fun _ i _ => i, ⟨rfl, rfl,
    fun a => by dsimp only; split_ifs <;> norm_num, rfl, rfl, rfl,
    fun N _ ω i _ => ⟨fun k _ => by simp [ins], by simp [ins]⟩, fun N _ => ⟨?_, fun xs => ?_⟩,
    fun l hl => by simp [attendWitness, FOp.src, drawOf, drawTable] at hl,
    fun N m _ _ _ i k => Subsingleton.measurable⟩, rfl, inferInstance, Exp.one, rfl, by simp,
    fun N hN => ⟨Nat.ceil_pos.mpr (by linarith), by norm_num, fun ω i _ => by simp [ins], fun x => ?_⟩⟩,
    .cons (const_ceil_concF asm S (1 / 2) (by norm_num)) (.cons (width_ceil_concF asm S) .nil), ?_⟩
  · intro i hi k _ a j h
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj h)
    exact ⟨by simp [ins], hi⟩
  · simp only [slotVal, Fin.sum_univ_two, ← two_mul, copies_load]
    simp [ins, d]
  · simp only [Fin.sum_univ_two, ← two_mul, copies_load]
    rfl
  have hrule : attendWitness.rule.rule [Exp.one, [("width", 1)]] = some [("width", 1)] := by decide +kernel
  have hf : attendWitness.fresh cs = true := rfl
  have hmap : cs.map (·.exp) = [Exp.one, [("width", 1)]] := rfl
  refine ⟨_, by rw [Node.certify]; simp only [hf, ↓reduceIte]; rw [hmap, hrule]; rfl, rfl, ?_⟩
  simp [Cert.of, attendWitness, convexκ, cs]

end witness

end TensorEngine.AbsInt
