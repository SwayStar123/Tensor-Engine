/- A pretrained weight's grown part in the forward rule: the delta rule's soundness for it (`GrownDelta`, Bridge.lean),
   derived from the per-op delta theorems of the weight-reading ops (linear, bias, gain, lerp, norm, and a normalized
   residual's learned step). Concat ignores parameters, so its grown contribution is identically zero.

   `rules.forward` adds, for a weight with a random part, a grown part and no update (`Param.pretrained`), the
   primitive's change rule for a live update of the grown part's size with no input changing. The grown part G is an
   accumulated update, acting on the input as an update would, so the delta per-op theorems (aligned / flat / sign
   update actions are the hypothesis the update structure's action is, as for a live update) apply with every input
   change zero. A kind that reads no weight in its delta rule contributes no term (add, act, ...: every claim there is
   `present` on a change that is absent). -/
import TensorEngine.Proofs.RuleCheck.ChannelBridge

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 4000000

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

theorem map_none_cons {α : Type} (x : α) (xr : List α) : ((x :: xr).map fun _ => (none : Option Exp)) =
    none :: xr.map fun _ => none := rfl

/-- A `withEmits` run of a computation whose run from `s` emits nothing is the computation's run. -/
theorem withEmits_same {m : RuleM (List Exp)} {s s'' : Effects} {ts : List Exp}
    (hE : ∀ ts0 s', m.run s = .ok (ts0, s') → s'.emits = s.emits)
    (h : (withEmits m).run s = .ok (ts, s'')) : ∃ s', m.run s = .ok (ts, s') := by
  obtain ⟨ts0, s', h0, rfl, -⟩ := withEmits_run h
  exact ⟨s', by simpa [hE ts0 s' h0] using h0⟩

/-- A `withEmits` run of a kind that emits nothing (`ke_delta`) is the delta call's run. -/
theorem withEmits_delta_ke {op : OpInfo} (hk : op.kind ∉ emittingKinds) {xs : List Exp}
    {ds : List (Option Exp)} {p : Option ParamScales} {ctx : Ctx} {s s'' : Effects} {ts : List Exp}
    (h : (withEmits (delta op xs ds p ctx)).run s = .ok (ts, s'')) : ∃ s', (delta op xs ds p ctx).run s = .ok (ts, s') :=
  withEmits_same (fun ts0 s' h0 => ke_delta op hk xs ds p ctx s ts0 s' h0) h

theorem filterMap_sublist_map {α β : Type} (l : List α) (f : α → Option β) (h : α → β)
    (hf : ∀ a b, f a = some b → b = h a) : (l.filterMap f).Sublist (l.map h) := by
  induction l with
  | nil => exact .slnil
  | cons a l ih =>
    simp only [List.filterMap_cons, List.map_cons]
    cases hfa : f a with
    | none => exact ih.cons _
    | some b => rw [hf a b hfa]; exact ih.cons_cons _

theorem prune_sublist (ts : List Exp) : (prune ts).Sublist ts := by
  unfold prune
  have := filterMap_sublist_map ((List.range ts.length).zip ts) (fun (it : Nat × Exp) =>
    if ((List.range ts.length).zip ts).any (fun (ju : Nat × Exp) => ju.1 != it.1 && Exp.one.le (ju.2.sub it.2) &&
      (decide (ju.1 < it.1) || !Exp.one.le (it.2.sub ju.2))) then none else some it.2) Prod.snd (by
      intro a b hab
      split_ifs at hab
      exact (Option.some.inj hab).symm)
  have hm : List.map Prod.snd ((List.range ts.length).zip ts) = ts := List.map_snd_zip (by simp)
  rw [hm] at this
  exact this

/-- The terms `_prune` drops only add dominated scale: a bound by the pruned terms is a bound by all of them. -/
theorem upperSum_of_prune {q : ℝ → ℝ} {ts : List Exp} (h : UpperSum A r q (prune ts)) : UpperSum A r q ts := by
  obtain ⟨C, hC⟩ := h
  have hnn : ∀ (N : ℝ), 1 ≤ N → ∀ (l : List Exp), 0 ≤ (l.map fun t => N ^ (2 * val A r t)).sum := fun N hN l =>
    List.sum_nonneg fun a ha => by
      obtain ⟨t, -, rfl⟩ := List.mem_map.mp ha
      exact Real.rpow_nonneg (by linarith) _
  refine ⟨max C 0, fun N hN => ?_⟩
  calc q N ≤ C * ((prune ts).map fun t => N ^ (2 * val A r t)).sum := hC N hN
    _ ≤ max C 0 * ((prune ts).map fun t => N ^ (2 * val A r t)).sum :=
      mul_le_mul_of_nonneg_right (le_max_left _ _) (hnn N hN _)
    _ ≤ max C 0 * (ts.map fun t => N ^ (2 * val A r t)).sum :=
      mul_le_mul_of_nonneg_left (((prune_sublist ts).map fun t => N ^ (2 * val A r t)).sum_le_sum
        (fun a ha => by
          obtain ⟨t, -, rfl⟩ := List.mem_map.mp ha
          exact Real.rpow_nonneg (by linarith) _)) (le_max_right _ _)

/-- **The grown part of a linear op** (any update structure: the gains `gs` of `linearUpdateGains`), a use not under a
    route or a routed one (whose step action splits into coherent terms, kept in the shared channel, and own terms,
    emitted to the local one on a member-private input and kept in the shared channel otherwise; `forward` reads
    both, `withEmits`): the delta rule for a live update of the grown size
    `g` with the input unchanged has the terms g + gain + factor + x, one per gain (a sign update's coherent and own
    gains `t0`, `t1` are its whole gains `prune [t0, t1]` unpruned, `linearUpdateGains_split`). `qg` is the quantity of
    the grown part's action on the input, at most `K Gq kk qmu qx` (`hid`: n entries of size `qmu` summed with the
    update structure's action `Gq`, as for a live step). Instances (`WitnessGrown`): an aligned update, plain
    (`headFwdHyp`) and routed (`routedGrownDelta`); a sign update's (own terms emitted) has none. -/
theorem grownDelta_linear {op : OpInfo} {σ g : Exp} {ctx : Ctx} (hk : op.kind = "linear") {st : String}
    {rk : Option RankSetting} {gs : List Exp} {pg k : Exp} (hst : structureOf op ctx.assumptions = pure st)
    (hrank : rankOf op ctx.assumptions = pure rk)
    (hug : linearUpdateGains op st rk = pure gs) (hf : ctx.factor = some k)
    (hpg : propagationGain (fans op).1 (fans op).2 (shareOf op ctx.assumptions) = pure pg) {qx : ℝ → ℝ} {rest : List (ℝ → ℝ)}
    {qmu kk Gq qg : ℝ → ℝ} (hmu : Upper A r qmu g) (hkk : Upper A r kk k) (hGq : UpperSum A r Gq gs)
    (h0 : Nonneg qx ∧ Nonneg qmu ∧ Nonneg kk ∧ Nonneg Gq) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → qg N ≤ K * (Gq N * (kk N * qmu N * qx N))) :
    GrownDelta A r op σ g ctx (qx :: rest) qg := by
  intro es hes s ts s'' h
  obtain ⟨ts0, s', hd, rfl, -⟩ := withEmits_run h
  clear h
  cases hes with
  | @cons _ x _ xr hx _ =>
    obtain ⟨nx, nmu, nkk, nGq⟩ := h0
    rw [map_none_cons] at hd
    have nGk : Nonneg (fun N => Gq N * (kk N * qmu N * qx N)) := fun N hN =>
      mul_nonneg (nGq N hN) (mul_nonneg (mul_nonneg (nkk N hN) (nmu N hN)) (nx N hN))
    cases hso : op.supportOver with
    | none =>
      rw [delta_linear_run op hk { ctx with channel := "shared" } st hst rk hrank gs hug pg k hf hpg x σ (some g) none
        none xr _ s (.inl hso)] at hd
      simp [sumOpt_none3, linearUpdates, linearInit, linearGrown, List.map_map] at hd
      obtain ⟨rfl, rfl⟩ := hd
      simp only [List.drop_length, List.map_nil, List.append_nil]
      have uA := upperSum_keep_map gs k (some g) (some x) Gq kk qmu qx hGq hkk hmu hx nGq nkk nmu nx
      have hzero : OptScale A r (fun _ => (0 : ℝ)) (none : Option Exp) := fun _ _ => rfl
      have uC := upperSum_keep_map gs k none none Gq kk (fun _ => 0) (fun _ => 0) hGq hkk hzero hzero nGq nkk
        (fun _ _ => le_refl 0) (fun _ _ => le_refl 0)
      rw [keep_append, keep_cons_none]
      exact upperSum_of_le (upperSum_append uA uC (fun N _ => by simp)) K hid nGk
    | some e =>
      obtain ⟨cgs, ogs, hcg, hog, hsplit⟩ := linearUpdateGains_split hug
      rw [delta_linear_split_shared_run op hk e hso { ctx with channel := "shared" } rfl st hst rk hrank cgs ogs hcg hog
        pg hpg k hf x σ g xr _ s] at hd
      obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Except.ok.inj hd)
      have hGq' : UpperSum A r Gq (cgs ++ ogs) := by
        rcases hsplit with ⟨rfl, rfl⟩ | ⟨t0, t1, rfl, rfl, rfl⟩
        · simpa using hGq
        · simpa using upperSum_of_prune hGq
      have uA := upperSum_keep_map (cgs ++ ogs) k (some g) (some x) Gq kk qmu qx hGq' hkk hmu hx nGq nkk nmu nx
      rw [keep_map_some3] at uA
      refine upperSum_of_le (upperSum_congr uA ?_) K hid nGk
      cases hpv : op.privateInput <;>
        simp [List.drop_left', List.map_map, Function.comp_def, val_add, List.map_append] <;>
        (congr 1 <;> exact List.map_congr_left fun _ _ => by ring)

/-- **The grown part of a bias** (a bias with a random part and a grown part): the delta rule's term is the grown size,
    `qg ≤ K qmu`. -/
theorem grownDelta_bias {op : OpInfo} {σ g : Exp} {ctx : Ctx} (hk : op.kind = "bias") {qx : ℝ → ℝ}
    {rest : List (ℝ → ℝ)} {qmu qg : ℝ → ℝ} (hmu : Upper A r qmu g) (nmu : Nonneg qmu) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → qg N ≤ K * qmu N) (nx : Nonneg qx) :
    GrownDelta A r op σ g ctx (qx :: rest) qg := by
  intro es hes s ts s'' h
  obtain ⟨s', h⟩ := withEmits_delta_ke (by rw [hk]; decide) h
  cases hes with
  | @cons _ x _ xr hx _ =>
    rw [map_none_cons] at h
    exact delta_bias_sound op hk x xr none _ (some σ) (some g) none { ctx with channel := "shared" } s ts s' h qg (fun _ => 0) qmu
      (fun _ _ => rfl) hmu ⟨fun _ _ => le_refl 0, nmu⟩ K (fun N hN => by simpa using hid N hN)

/-- **The grown part of a learned gain**: the delta rule's term is grown size + input, `qg ≤ K qmu qx`. -/
theorem grownDelta_gain {op : OpInfo} {σ g : Exp} {ctx : Ctx} (hk : op.kind = "gain") {qx : ℝ → ℝ}
    {rest : List (ℝ → ℝ)} {qw qmu qg : ℝ → ℝ} (hw : Upper A r qw σ) (hmu : Upper A r qmu g)
    (h0 : Nonneg qw ∧ Nonneg qmu ∧ Nonneg qx) (K : ℝ) (hid : ∀ N : ℝ, 1 ≤ N → qg N ≤ K * (qmu N * qx N)) :
    GrownDelta A r op σ g ctx (qx :: rest) qg := by
  intro es hes s ts s'' h
  cases hes with
  | @cons _ x _ xr hx _ =>
    rw [map_none_cons] at h
    -- in the shared channel a gain emits nothing (its grown part goes to prop_grown only from prop)
    obtain ⟨s', h⟩ := withEmits_same (fun ts0 s' h0 => by
      rw [delta_gain_eq op hk x xr none _ (some σ) (some g) none] at h0
      rw [← (Prod.mk.inj (ok_pure_inj h0)).2]
      simp) h
    exact delta_gain_sound op hk x xr none _ (some σ) (some g) none { ctx with channel := "shared" } s ts s' h qg qw (fun _ => 0) qmu qx
      (fun _ => 0) hw (fun _ _ => rfl) hmu hx (fun _ _ => rfl)
      ⟨h0.1, fun _ _ => le_refl 0, h0.2.1, h0.2.2, fun _ _ => le_refl 0⟩ K (fun N hN => by simpa using hid N hN)

/-- **The grown part of a lerp**: grown size + either input, `qg ≤ K qmu (qa + qb)`. -/
theorem grownDelta_lerp {op : OpInfo} {σ g : Exp} {ctx : Ctx} (hk : op.kind = "lerp") {qa qb : ℝ → ℝ}
    {rest : List (ℝ → ℝ)} {qw qmu qg : ℝ → ℝ} (hw : Upper A r qw σ) (hmu : Upper A r qmu g)
    (h0 : Nonneg qw ∧ Nonneg qmu ∧ Nonneg qa ∧ Nonneg qb) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → qg N ≤ K * (qmu N * qa N + qmu N * qb N)) :
    GrownDelta A r op σ g ctx (qa :: qb :: rest) qg := by
  intro es hes s ts s'' h
  cases hes with
  | @cons _ a _ xr ha hes' =>
    cases hes' with
    | @cons _ b _ xr' hb _ =>
      rw [map_none_cons, map_none_cons] at h
      -- in the shared channel a lerp emits nothing
      obtain ⟨s', h⟩ := withEmits_same (fun ts0 s' h0 => by
        rw [delta_lerp_eq op hk a b xr' none none _ (some σ) (some g) none] at h0
        rw [← (Prod.mk.inj (ok_pure_inj h0)).2]
        simp) h
      exact delta_lerp_sound op hk a b xr' none none _ (some σ) (some g) none { ctx with channel := "shared" } s ts s' h qg (fun _ => 0)
        (fun _ => 0) qw qmu qa qb (fun _ => 0) (fun _ _ => rfl) (fun _ _ => rfl) hw hmu ha hb (fun _ _ => rfl)
        ⟨fun _ _ => le_refl 0, fun _ _ => le_refl 0, h0.1, h0.2.1, h0.2.2.1, h0.2.2.2, fun _ _ => le_refl 0⟩ K
        (fun N hN => by simpa using hid N hN)

/-- Bounds the change due to a grown norm gain on fixed input by the weighted gain contribution.
    The input lower bound and weighted contribution are hypotheses on the observed endpoints.
    A nonzero grown gain on nonzero normalised input gives a nonzero contribution. -/
theorem grownDelta_norm (hr : ∀ a, 0 ≤ r a) {op : OpInfo} {σ g : Exp} {ctx : Ctx} (hk : op.kind = "norm")
    (hfb : op.floorBound = false)
    (hzg : op.zeroGain = false)
    {gout xe shift : Exp} (hno : normOutput op (some ⟨some σ, some g, none⟩) = pure gout)
    (hshift : l2Shift op = pure shift) (hxe : ctx.exact = some xe)
    {qx : ℝ → ℝ} {rest : List (ℝ → ℝ)} {qmu qgn qg : ℝ → ℝ} (hx : Lower A r qx xe) (hgn : Upper A r qgn gout)
    (hmu : OptScale A r qmu (normGainUpdate op shift (some g))) (h0 : Nonneg qgn ∧ Nonneg qmu)
    (hid : ∀ N : ℝ, 1 ≤ N → qg N ≤ qmu N) :
    GrownDelta A r op σ g ctx (qx :: rest) qg := by
  intro es hes s ts s'' h
  obtain ⟨s', h⟩ := withEmits_delta_ke (by rw [hk]; decide) h
  cases hes with
  | @cons _ x _ xr hxu _ =>
    rw [map_none_cons] at h
    exact delta_norm_gen_sound hr op hk hfb hzg (some ⟨some σ, some g, none⟩) gout shift hno hshift x xr none _
      { ctx with channel := "shared" } xe hxe s ts s' h qg
      (fun _ => 0) qmu qgn (fun _ => 0) qx hgn (fun _ _ => rfl) hx hmu
      ⟨h0.1, fun _ _ => le_refl 0, fun _ _ => le_refl 0, h0.2⟩ 0 0 (fun N _ => by simp) (fun N _ => by simp)
      (fun N hN => by simpa using hid N hN)

/-- **The grown part of a normalized residual's learned step**: with both inputs unchanged, the rule retains only
    the step update acting on the stream and branch, summed with the shared-channel depth gains (the stated depth
    coherence). Thus
    `qg ≤ K kk qmu D (qx + qy)`. -/
theorem grownDelta_residual_normalized {op : OpInfo} {σ g : Exp} {ctx : Ctx} (hk : op.kind = "residual")
    (hn : op.normalized = true) {k d : Exp} (hf : ctx.factor = some k) (hd : op.depth = some d) {ods : List Exp}
    (hsg : sumGains d (opDepthCoherencePolicy op ctx.assumptions "shared") one = pure ods)
    {qx qy : ℝ → ℝ} {qmu kk qa D qg : ℝ → ℝ} (hmu : Upper A r qmu g) (hkk : Upper A r kk k)
    (hqa : Upper A r qa σ) (hD : UpperSum A r D ods)
    (h0 : Nonneg qx ∧ Nonneg qy ∧ Nonneg qmu ∧ Nonneg kk ∧ Nonneg qa ∧ Nonneg D) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → qg N ≤ K * (kk N * qmu N * D N * (qx N + qy N))) :
    GrownDelta A r op σ g ctx [qx, qy] qg := by
  intro es hes s ts s'' h
  obtain ⟨s', h⟩ := withEmits_delta_ke (by rw [hk]; decide) h
  cases hes with
  | @cons _ x _ xr hx hes' =>
    cases hes' with
    | @cons _ y _ yr hy hes'' =>
      cases hes''
      rw [map_none_cons, map_none_cons] at h
      obtain ⟨nx, ny, nmu, nkk, nqa, nD⟩ := h0
      exact delta_residual_normalized_sound op hk hn { ctx with channel := "shared" } k d σ hf hd
        _ rfl ods hsg x y none none (some g) none [] s ts s' h qg
        (fun _ => 0) (fun _ => 0) qx qy qmu kk qa D (fun _ _ => rfl) (fun _ _ => rfl) hx hy hmu hkk hqa hD
        ⟨fun _ _ => le_rfl, fun _ _ => le_rfl, nx, ny, nmu, nkk, nqa, nD⟩ K (fun N hN => by simpa using hid N hN)

/-- Concat ignores parameters; absent input changes give a zero grown contribution. -/
theorem grownDelta_concat {op : OpInfo} {σ g : Exp} {ctx : Ctx} (hk : op.kind = "concat") (q : ℝ → ℝ)
    (qIn : List (ℝ → ℝ)) : GrownDelta A r op σ g ctx (q :: qIn) (fun _ => 0) := by
  intro es hes s ts s'' h
  obtain ⟨s', h⟩ := withEmits_delta_ke (by rw [hk]; decide) h
  cases hes with
  | @cons _ x _ xr _ _ =>
    rw [delta_concat_eval op hk, concat_delta_absent _ (by simp)] at h
    split at h
    swap
    · cases h
    obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
    exact upperSum_nil fun _ _ => by norm_num

end TensorEngine.Rules
