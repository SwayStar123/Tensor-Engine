/- Local soundness at step t of expand, keymask, rope, spatial_transform, zero and two-part concat under
   `Pre/StepShapeMore.lean`: the init part from the kind's init theorem (`Kinds/ShapeInit.lean`, `Kinds/Concat.lean`)
   on its precondition, the change part from the generated change rules (expand, keymask, rope: their claim of the
   change, `x ↦ x`; spatial_transform: `change 0`; zero: no channel; concat: `CONCAT_FORWARD` of each changed part)
   and the same executed op acting on the change. -/
import TensorEngine.AbsInt.Pre.StepShapeMore
import TensorEngine.AbsInt.Kinds.StepAligned
import TensorEngine.AbsInt.Kinds.ShapeInit
import TensorEngine.AbsInt.Kinds.Concat

namespace TensorEngine.AbsInt

open Rules Exp MeasureTheory

variable {Ω : Type*} [MeasurableSpace Ω] {A : Finset String} {r : String → ℝ} {asm : String → Prop}
  {S : String → ℝ → MeasurableSpace Ω}

section rule

variable {op : OpInfo} {p : Option ParamScales} {ctx : Ctx}

/-- A change rule that is a claim `cl` of the change with the one term `x`: each channel `one.add` its input's. -/
theorem claimX_deltaChannels {cl : Claim} (hcl : cl.terms = [[("x", 1)]])
    (hk : ∃ rs, Gen.deltaRules op.kind = some rs ∧ rs.delta = .claim cl (.cons "x" (.change 0) .nil) true)
    (xs : List Exp) (a b c e : Option Exp) :
    (deltaChannels op xs [a] [b] [c] [e] p ctx).run {} = .ok (((a.map (one.add ·)).toList,
      (b.map (one.add ·)).toList, (c.map (one.add ·)).toList, (e.map (one.add ·)).toList), {}) := by
  obtain ⟨rs, hrs, hd⟩ := hk
  simp only [deltaChannels, delta, hrs, RuleSet.runDelta, hd]
  rcases a with _ | a <;> rcases b with _ | b <;> rcases c with _ | c <;> rcases e with _ | e <;>
    simp [hcl, eval, nth, need, evalArgs, claimTerms, combinations, Claim.present, Claim.exponent,
      Claim.termValue] <;> rfl

theorem zero_deltaChannels (hk : op.kind = "zero") (xs : List Exp) (a b c e : Option Exp) :
    (deltaChannels op xs [a] [b] [c] [e] p ctx).run {} = .ok (([], [], [], []), {}) := by
  simp [deltaChannels, delta, hk, RuleSet.runDelta, eval]
  rfl

end rule

omit [MeasurableSpace Ω] in
/-- The channels of a one-input node whose change rule is a claim of the change with the one term `x`. -/
theorem claimX_chans {n : StepNode Ω} {c0 : StepCert} {f : Exp}
    {ch : Option Exp × Option Exp × Option Exp × Option Exp} {cl : Claim} (hcl : cl.terms = [[("x", 1)]])
    (hk : ∃ rs, Gen.deltaRules n.op.op.kind = some rs ∧ rs.delta = .claim cl (.cons "x" (.change 0) .nil) true)
    (he : n.rule.rule [c0.val] = some (f, ch)) :
    ch = (c0.2.chans.1.map (one.add ·), c0.2.chans.2.1.map (one.add ·), c0.2.chans.2.2.1.map (one.add ·),
      c0.2.chans.2.2.2.map (one.add ·)) :=
  step_chans _ he fun a b c e => ⟨_, claimX_deltaChannels hcl hk _ a b c e⟩

/-- A change transfer bounded pointwise: the new moment within `[b, a]` times the input's (where a lower constant is
    asked) and measurable, the channels' scale the input's. -/
theorem dconc_le {μ : Measure Ω} {t t' : Tensor Ω} {c0 c : DCert} (a b : ℝ) (h0 : DConc A r asm μ t c0)
    (hord : c.order = c0.order) (hst : ∀ s ∈ c0.stated, s ∈ c.stated) (hN0 : c0.N0 ≤ c.N0)
    (hhi : c.hi = a * c0.hi) (ha : 0 ≤ a) (hlo : ∀ l, c.lo = some l → ∃ l0, c0.lo = some l0 ∧ l = b * l0)
    (hb : c.lo.isSome → 0 < b) (hmeas : ∀ N, AEStronglyMeasurable (dmom c0.order t' N) μ)
    (hdm : ∀ N : ℝ, 1 ≤ N → c.N0 ≤ N → ∀ ω, 0 ≤ dmom c0.order t' N ω ∧
      dmom c0.order t' N ω ≤ a * dmom c0.order t N ω ∧
      (c.lo.isSome → b * dmom c0.order t N ω ≤ dmom c0.order t' N ω))
    (hcs : ∀ N : ℝ, 1 ≤ N → chanSum A r c N = chanSum A r c0 N) : DConc A r asm μ t' c := by
  intro hasm
  obtain ⟨hi, hlo0, hh⟩ := h0 fun s hs => hasm s (hst s hs)
  rw [hord]
  have hint : ∀ N : ℝ, 1 ≤ N → c.N0 ≤ N → Integrable (dmom c0.order t' N) μ := fun N hN hN' =>
    ((hi N hN (hN0.trans hN')).const_mul a).mono' (hmeas N) (Filter.Eventually.of_forall fun ω => by
      rw [Real.norm_eq_abs, abs_of_nonneg (hdm N hN hN' ω).1]
      exact (hdm N hN hN' ω).2.1)
  refine ⟨hint, fun l hl => ?_, fun N hN hN' => ?_⟩
  · obtain ⟨l0, hl0, rfl⟩ := hlo l hl
    exact mul_pos (hb (by simp [hl])) (hlo0 l0 hl0)
  obtain ⟨hu, hd⟩ := hh N hN (hN0.trans hN')
  have hi0 := hi N hN (hN0.trans hN')
  rw [hcs N hN, hhi]
  refine ⟨?_, fun l hl => ?_⟩
  · calc ∫ ω, dmom c0.order t' N ω ∂μ ≤ ∫ ω, a * dmom c0.order t N ω ∂μ :=
          integral_mono (hint N hN hN') (hi0.const_mul a) fun ω => (hdm N hN hN' ω).2.1
      _ = a * ∫ ω, dmom c0.order t N ω ∂μ := integral_const_mul _ _
      _ ≤ a * (c0.hi * chanSum A r c0 N) := mul_le_mul_of_nonneg_left hu ha
      _ = _ := by ring
  · obtain ⟨l0, hl0, rfl⟩ := hlo l hl
    have hb0 := hb (by simp [hl])
    calc b * l0 * chanSum A r c0 N = b * (l0 * chanSum A r c0 N) := by ring
      _ ≤ b * ∫ ω, dmom c0.order t N ω ∂μ := mul_le_mul_of_nonneg_left (hd l0 hl0) hb0.le
      _ = ∫ ω, b * dmom c0.order t N ω ∂μ := (integral_const_mul _ _).symm
      _ ≤ _ := integral_mono (hi0.const_mul b) (hint N hN hN') fun ω => (hdm N hN hN' ω).2.2 (by simp [hl])

/-! ### expand -/

/-- **`expand` at step t**, executed as the copies of `Ops.expandCopies` (`Pre.expandRepeat`) at init and at step t:
    the change is copied too, so its moments are kept and the input's change certificate holds at the rule's channels
    (`EXPAND_FORWARD` of the change); the init part from `expand_kindSound`. -/
theorem expand_stepKindSound : StepKindSound "expand" (Pre.expandStep (Ω := Ω)) := by
  rintro A r hr asm S d n μ U ins od hkind ⟨j, t, rfl, hpre, hexT, hκΔ, hneeds, hpos⟩ - - cs c hcs hm hc
  obtain ⟨c0, f, ch, κ, rfl, h0, hd0, hord, he, hfr, hk, rfl⟩ := stepCertify_one hcs hm hc
  have hinit := step_init (expand_kindSound A r hr asm S n.toNode μ _ od hkind hpre)
    h0 (StepNode.missing_init hm) hfr he
  obtain ⟨dd, v, K, ix, hdd, -, -, hK, hexec, -, -⟩ := hpre
  cases hdd
  refine ⟨by simpa using hinit, dconc_pass hκΔ hk hd0 hord hneeds hpos (fun k N ω => ?_) (one.add ·)
    (fun _ => by simp) (claimX_chans rfl (by rw [hkind]; exact ⟨_, rfl, rfl⟩) he)⟩
  simp only [dmom, hexT, hexec, List.map_cons, List.map_nil, List.headD_cons]
  rw [Finset.sum_range]
  simp only [Fin.is_lt, dite_true, Fin.eta, Ops.expandCopies]
  rw [sum_expandCopies (ix N) fun j => |t.vt N ω j - t.v0 N ω j| ^ k, card_expandCopies (ix N),
    mul_comm (t.dim N : ℝ), mul_div_mul_left _ _ (Nat.cast_ne_zero.mpr (hK N).ne')]

/-! ### zero -/

/-- **`zero` at step t**, executed as the zero tensor (`Pre.zeroTensor`) at init and at step t: the change rule gives
    no channel and the change is zero, within the constants `(0, none, 0)`; the init part from `zero_kindSound`. -/
theorem zero_stepKindSound : StepKindSound "zero" (Pre.zeroStep (Ω := Ω)) := by
  rintro A r hr asm S d n μ U ins od hkind ⟨j, t, rfl, hpre, hexT, hκΔ, hneeds, hpos⟩ - - cs c hcs hm hc
  obtain ⟨c0, f, ch, κ, rfl, h0, hd0, hord, he, hfr, hk, rfl⟩ := stepCertify_one hcs hm hc
  have hinit := step_init (zero_kindSound A r hr asm S n.toNode μ _ od hkind hpre)
    h0 (StepNode.missing_init hm) hfr he
  obtain ⟨-, -, -, -, hex, -, -⟩ := hpre
  obtain ⟨-, tS, tL, tP, tG, de, hdc, rfl⟩ := changeNode_some he
  simp only [List.map_cons, List.map_nil] at hdc
  rw [zero_deltaChannels hkind] at hdc
  simp only [Except.ok.injEq, Prod.mk.injEq] at hdc
  obtain ⟨⟨rfl, rfl, rfl, rfl⟩, -⟩ := hdc
  rw [hκΔ] at hk
  cases hk
  have hz : ∀ N ω,
      dmom n.order ⟨od, fun N ω => n.exec N ω [t.v0 N ω], fun N ω => n.execT U N ω [t.vt N ω]⟩ N ω = 0 :=
    fun N ω => by
    simp [dmom, hexT, show n.exec = fun _ _ _ _ => 0 from hex, zero_pow hpos.ne']
  refine ⟨by simpa using hinit, fun _ => ⟨fun N _ _ => ?_, fun l hl => ?_, fun N _ _ => ?_⟩⟩
  · exact (integrable_zero _ _ μ).congr (Filter.Eventually.of_forall fun ω => (hz N ω).symm)
  · split_ifs at hl
  · simp [hz, chanSum]

/-! ### spatial_transform -/

/-- **`spatial_transform` at step t**, executed as constant padding and nearest resizing (`Pre.spatialPad`: the input
    with the pad constant appended, gathered, every input entry read `K` times, the copies a fraction
    `K d / od ∈ [1 − πhi, 1 − πlo]`) at init and at step t: the pad entries do not change, so the change's moment is
    exactly `K d / od` times the input's; channels the input's (`change 0`), constants `(hi_Δ, (1 − πhi) lo_Δ, N0_Δ)`;
    the init part from `spatial_kindSound`. -/
theorem spatial_stepKindSound (πlo πhi c : ℝ) :
    StepKindSound "spatial_transform" (Pre.spatialStep πlo πhi c (Ω := Ω)) := by
  rintro A r hr asm S d n μ U ins od hkind ⟨j, t, rfl, hpre, hexT, hκΔ, hneeds, hpos⟩ - - cs c' hcs hm hc
  obtain ⟨c0, f, ch, κ, rfl, h0, hd0, hord0, he, hfr, hkΔ, rfl⟩ := stepCertify_one hcs hm hc
  have hinit := step_init (spatial_kindSound πlo πhi c A r hr asm S n.toNode μ _ od hkind hpre)
    h0 (StepNode.missing_init hm) hfr he
  obtain ⟨dd, v, σ, K, hdd, -, -, hK, hexec, -, -, -, hlo0, hlohi, hhi1, -, -, hsz⟩ := hpre
  cases hdd
  have hch := step_chans id he fun a b c e =>
    ⟨_, by simpa using identity_deltaChannels (by rw [hkind]; exact ⟨_, rfl, rfl⟩) _ a b c e⟩
  refine ⟨by simpa using hinit, ?_⟩
  rw [hκΔ] at hkΔ
  cases hkΔ
  set t' : Tensor Ω := ⟨od, fun N ω => n.exec N ω ([(j, t)].map (·.2.v0 N ω)),
    fun N ω => n.execT U N ω ([(j, t)].map (·.2.vt N ω))⟩
  have hdm : ∀ k, 0 < k → ∀ N ω, dmom k t' N ω = (K N * t.dim N / od N : ℝ) * dmom k t N ω := fun k hk N ω => by
    simp only [t', dmom, hexT, hexec, List.map_cons, List.map_nil, List.headD_cons]
    rw [Finset.sum_range]
    simp only [Fin.is_lt, dite_true, Fin.eta, Ops.reindex]
    rw [sum_gather (σ N) (hK N) (fun y => |Ops.concat2 (fun t' : Fin (t.dim N) => t.vt N ω t') (fun _ => c) y -
      Ops.concat2 (fun t' : Fin (t.dim N) => t.v0 N ω t') (fun _ => c) y| ^ k)]
    simp only [Ops.concat2, Fin.addCases_left, Fin.addCases_right, sub_self, abs_zero, zero_pow hk.ne', mul_zero,
      add_zero]
    rw [← Finset.sum_range fun i => |t.vt N ω i - t.v0 N ω i| ^ k]
    rcases Nat.eq_zero_or_pos (t.dim N) with h0 | h0
    · simp [h0]
    · field_simp
  have hst := stated_sub (st := n.stated) (List.subset_append_right c0.1.stated c0.2.stated)
  refine dconc_one hd0 (fun h => (hord0 h).trans hneeds) (changed_map _ hch) hpos hst le_rfl
    (fun h l hl => ?_) (fun N ω h => by rw [hdm _ hpos, h, mul_zero]) fun hord => ?_
  · obtain ⟨l0, hl0, rfl⟩ := Option.map_eq_some_iff.mp (lo_of_ite hl)
    exact mul_pos (by linarith) (h l0 hl0)
  refine dconc_mul (fun N => (K N * t.dim N / od N : ℝ)) (fun _ => 1) 1 (1 - πhi) hd0 hord.symm hst le_rfl
    (one_mul _).symm (fun l hl => lo_map l (lo_of_ite hl)) (fun _ => by linarith) (hdm _ (hord ▸ hpos))
    (fun N hN => ?_) fun N hN _ => ?_
  · rw [chanSum_shift id 0 (fun e => by simp) hord.symm hch (by linarith)]
    simp
  · obtain ⟨hod0, h1, h2⟩ := hsz N hN
    have hpos' : (0 : ℝ) < od N := Nat.cast_pos.mpr hod0
    refine ⟨by positivity, by rw [mul_one, div_le_one hpos']; nlinarith [mul_nonneg hlo0 hpos'.le], fun _ => ?_⟩
    rw [mul_one, le_div_iff₀ hpos']
    exact h1

/-! ### keymask -/

/-- **`keymask` at step t**, its visible scores (`Pre.keymaskVisible`: `Ops.reindex` by an injection of the `od`
    visible scores into the `d`, `d ≤ a od`, a fixed visible set; the masked −inf entries are no real entries) at init
    and at step t: the visible change's moment is at most `d/od ≤ a` times the input's, so upper only, `a hi_Δ` at the
    rule's channels (`KEYMASK_RESTRICTION` of the change). No lower constant: the change can sit on the masked
    entries. The init part from `keymask_kindSound`. -/
theorem keymask_stepKindSound (a : ℝ) : StepKindSound "keymask" (Pre.keymaskStep a (Ω := Ω)) := by
  rintro A r hr asm S d n μ U ins od hkind ⟨⟨j, t, rfl, hpre, hexT, hκΔ, hneeds, hpos⟩, hmeas⟩ - - cs c hcs hm hc
  obtain ⟨c0, f, ch, κ, rfl, h0, hd0, hord0, he, hfr, hkΔ, rfl⟩ := stepCertify_one hcs hm hc
  have hinit := step_init (keymask_kindSound a A r hr asm S n.toNode μ _ od hkind hpre)
    h0 (StepNode.missing_init hm) hfr he
  obtain ⟨dd, v, ι, hdd, -, -, hι, hod, hexec, -, -⟩ := hpre
  cases hdd
  have hch := claimX_chans rfl (by rw [hkind]; exact ⟨_, rfl, rfl⟩) he
  refine ⟨by simpa using hinit, ?_⟩
  rw [hκΔ] at hkΔ
  cases hkΔ
  set t' : Tensor Ω := ⟨od, fun N ω => n.exec N ω ([(j, t)].map (·.2.v0 N ω)),
    fun N ω => n.execT U N ω ([(j, t)].map (·.2.vt N ω))⟩
  have hΔ := hmeas _ (List.mem_singleton_self _)
  have hform : ∀ k N ω, dmom k t' N ω = (∑ i, |t.vt N ω (ι N i) - t.v0 N ω (ι N i)| ^ k) / od N := fun k N ω => by
    simp only [t', dmom, hexT, hexec, List.map_cons, List.map_nil, List.headD_cons]
    rw [Finset.sum_range]
    simp only [Fin.is_lt, dite_true, Fin.eta, Ops.reindex]
  have hle : ∀ k N ω, dmom k t' N ω ≤ (t.dim N / od N : ℝ) * dmom k t N ω := fun k N ω => by
    rw [hform, dmom, Finset.sum_range, div_mul_div_comm, mul_comm (t.dim N : ℝ)]
    rcases Nat.eq_zero_or_pos (t.dim N) with h0 | h0
    · have : IsEmpty (Fin (od N)) := ⟨fun i => (h0 ▸ ι N i).elim0⟩
      simp [h0]
    rw [mul_div_mul_right _ _ (Nat.cast_ne_zero.mpr h0.ne')]
    exact div_le_div_of_nonneg_right (sum_inj_le (ι N) (hι N) (fun i => |t.vt N ω i - t.v0 N ω i| ^ k)
      fun _ => by positivity) (Nat.cast_nonneg _)
  have hst := stated_sub (st := n.stated) (List.subset_append_right c0.1.stated c0.2.stated)
  have hnone : ∀ l, (if n.twoSided d [c0] then (none : Option ℝ) else none) = some l → False := fun l hl => by
    split_ifs at hl
  refine dconc_one hd0 (fun h => (hord0 h).trans hneeds) (changed_map _ hch) hpos hst le_rfl
    (fun _ l hl => (hnone l hl).elim) (fun N ω h => le_antisymm ((hle _ N ω).trans (by rw [h, mul_zero]))
      (dmom_nonneg _ _ _ _)) fun hord => ?_
  obtain ⟨hod1, hd1⟩ := hod 1 le_rfl
  have ha : 0 ≤ a := nonneg_of_mul_nonneg_left ((Nat.cast_nonneg _).trans hd1) (Nat.cast_pos.mpr hod1)
  refine dconc_le a 1 hd0 hord.symm hst le_rfl rfl ha (fun l hl => (hnone l hl).elim) (fun _ => one_pos)
    (fun N => ?_) (fun N hN _ ω => ⟨dmom_nonneg _ _ _ _, ?_, fun h => ?_⟩) fun N hN => ?_
  · rw [show dmom c0.2.order t' N = _ from funext (hform _ N)]
    exact (Measurable.div_const (Finset.measurable_sum _ fun i _ =>
      (continuous_abs.measurable.comp ((measurable_pi_apply (ι N i)).comp (hΔ N))).pow_const _) _).aestronglyMeasurable
  · obtain ⟨hodN, hdN⟩ := hod N hN
    exact (hle _ N ω).trans (mul_le_mul_of_nonneg_right
      ((div_le_iff₀ (Nat.cast_pos.mpr hodN)).mpr hdN) (dmom_nonneg _ _ _ _))
  · simp at h
  · rw [chanSum_shift _ 0 (fun e => by simp) hord.symm hch (by linarith)]
    simp

/-! ### rope -/

/-- `(x + y)^p ≤ 2^(p − 1) (x^p + y^p)` for `x, y ≥ 0`, `p ≥ 1` (convexity). -/
theorem rpow_add_le_two {x y p : ℝ} (hx : 0 ≤ x) (hy : 0 ≤ y) (hp : 1 ≤ p) :
    (x + y) ^ p ≤ 2 ^ (p - 1) * (x ^ p + y ^ p) := by
  lift x to NNReal using hx
  lift y to NNReal using hy
  exact_mod_cast NNReal.rpow_add_le_mul_rpow_add_rpow x y hp

/-- For `k ≥ 2`, a pair of the squared norm of `(a, b)`: `|a'|^k + |b'|^k ≤ (a² + b²)^(k/2) ≤
    2^(k/2 − 1) (|a|^k + |b|^k)`. -/
theorem pair_pow_le {k : ℕ} (hk : 2 ≤ k) {a b a' b' : ℝ} (h : a' ^ 2 + b' ^ 2 = a ^ 2 + b ^ 2) :
    |a'| ^ k + |b'| ^ k ≤ 2 ^ ((k : ℝ) / 2 - 1) * (|a| ^ k + |b| ^ k) := by
  have hp : 1 ≤ (k : ℝ) / 2 := by
    rw [le_div_iff₀ two_pos, one_mul]
    exact_mod_cast hk
  simp only [abs_pow_eq_sq_rpow]
  calc (a' ^ 2) ^ ((k : ℝ) / 2) + (b' ^ 2) ^ ((k : ℝ) / 2) ≤ (a' ^ 2 + b' ^ 2) ^ ((k : ℝ) / 2) :=
        Real.add_rpow_le_rpow_add (sq_nonneg _) (sq_nonneg _) hp
    _ = (a ^ 2 + b ^ 2) ^ ((k : ℝ) / 2) := by rw [h]
    _ ≤ _ := rpow_add_le_two (sq_nonneg _) (sq_nonneg _) hp

/-- RoPE of one block keeps each pair's squared norm, so for `k ≥ 2` its k-th power sum and the input's are within
    `2^(k/2 − 1)` of each other, both ways. -/
theorem rope_pow_sum (base : ℝ) (t h : ℕ) {k : ℕ} (hk : 2 ≤ k) (y : Fin (h + h) → ℝ) :
    ∑ c, |Ops.rope base t h y c| ^ k ≤ 2 ^ ((k : ℝ) / 2 - 1) * ∑ c, |y c| ^ k ∧
      ∑ c, |y c| ^ k ≤ 2 ^ ((k : ℝ) / 2 - 1) * ∑ c, |Ops.rope base t h y c| ^ k := by
  have hn : ∀ i, Ops.rope base t h y (Fin.castAdd h i) ^ 2 + Ops.rope base t h y (Fin.natAdd h i) ^ 2 =
      y (Fin.castAdd h i) ^ 2 + y (Fin.natAdd h i) ^ 2 := fun i => by
    rw [Ops.rope_left, Ops.rope_right]
    linear_combination (y (Fin.castAdd h i) ^ 2 + y (Fin.natAdd h i) ^ 2) *
      Real.cos_sq_add_sin_sq (Ops.ropeAngle base t h i)
  simp only [Fin.sum_univ_add, ← Finset.sum_add_distrib, Finset.mul_sum]
  exact ⟨Finset.sum_le_sum fun i _ => pair_pow_le hk (hn i), Finset.sum_le_sum fun i _ => pair_pow_le hk (hn i).symm⟩

/-- RoPE is linear: the difference of two rotated vectors is the rotated difference (`rope_rotation_identity`). -/
theorem rope_sub (base : ℝ) (t h : ℕ) (x y : Fin (h + h) → ℝ) (c : Fin (h + h)) :
    Ops.rope base t h y c - Ops.rope base t h x c = Ops.rope base t h (fun j => y j - x j) c := by
  simpa using (rope_rotation_identity_holds base t h x fun j => y j - x j).2 c

/-- **`rope` at step t**, executed as `Ops.rope` of rows at fixed positions (`Pre.ropeRows`) at init and at step t,
    order `k ≥ 2`: the change is rotated too (linearity), each pair keeping its squared norm, so its k-th moment is
    within `[2^(1 − k/2), 2^(k/2 − 1)]` times the input's (exact at `k = 2`): constants `(2^(k/2−1) hi_Δ,
    2^(1−k/2) lo_Δ, N0_Δ)` at the rule's channels (`ROPE_ROTATION` of the change); the init part from
    `rope_kindSound`. -/
theorem rope_stepKindSound : StepKindSound "rope" (Pre.ropeStep (Ω := Ω)) := by
  rintro A r hr asm S d n μ U ins od hkind
    ⟨⟨j, ⟨td, t0, tt⟩, rfl, hpre, hexT, hκΔ, hneeds, hpos⟩, hk2, hmeas⟩ - - cs c hcs hm hc
  obtain ⟨c0, f, ch, κ, rfl, h0, hd0, hord0, he, hfr, hkΔ, rfl⟩ := stepCertify_one hcs hm hc
  have hinit := step_init (rope_kindSound A r hr asm S n.toNode μ _ od hkind hpre)
    h0 (StepNode.missing_init hm) hfr he
  obtain ⟨v, P, h, ix, base, pos, hdd, -, -, hexec, -, -⟩ := hpre
  simp only [List.cons.injEq, and_true] at hdd
  subst hdd
  have hch := claimX_chans rfl (by rw [hkind]; exact ⟨_, rfl, rfl⟩) he
  refine ⟨by simpa using hinit, ?_⟩
  rw [hκΔ] at hkΔ
  cases hkΔ
  set t' : Tensor Ω := ⟨td, fun N ω => n.exec N ω [t0 N ω], fun N ω => n.execT U N ω [tt N ω]⟩
  set blk : ∀ N, Ω → Fin (P N) → Fin (h N + h N) → ℝ := fun N ω p c =>
    tt N ω ((ix N).symm (p, c)) - t0 N ω ((ix N).symm (p, c))
  have hform : ∀ k N ω, dmom k t' N ω = (∑ q : Fin (P N) × Fin (h N + h N),
      |Ops.rope (base N) (pos N q.1) (h N) (blk N ω q.1) q.2| ^ k) / td N := fun k N ω => by
    simp only [t', dmom, hexT, hexec, List.headD_cons]
    rw [Finset.sum_range]
    simp only [Fin.is_lt, dite_true, Fin.eta, rope_sub]
    exact congrArg (· / _) ((ix N).sum_comp
      fun q => |Ops.rope (base N) (pos N q.1) (h N) (blk N ω q.1) q.2| ^ k)
  have hin : ∀ k N ω, dmom k ⟨td, t0, tt⟩ N ω =
      (∑ q : Fin (P N) × Fin (h N + h N), |blk N ω q.1 q.2| ^ k) / td N := fun k N ω => by
    simp only [dmom]
    rw [Finset.sum_range]
    exact congrArg (· / _) ((ix N).symm.sum_comp fun i => |tt N ω i - t0 N ω i| ^ k).symm
  have hpair : ∀ k : ℕ, 2 ≤ k → ∀ N ω,
      ∑ q : Fin (P N) × Fin (h N + h N), |Ops.rope (base N) (pos N q.1) (h N) (blk N ω q.1) q.2| ^ k ≤
        2 ^ ((k : ℝ) / 2 - 1) * ∑ q : Fin (P N) × Fin (h N + h N), |blk N ω q.1 q.2| ^ k ∧
      ∑ q : Fin (P N) × Fin (h N + h N), |blk N ω q.1 q.2| ^ k ≤
        2 ^ ((k : ℝ) / 2 - 1) * ∑ q : Fin (P N) × Fin (h N + h N),
          |Ops.rope (base N) (pos N q.1) (h N) (blk N ω q.1) q.2| ^ k := fun k hk N ω => by
    simp only [Fintype.sum_prod_type]
    rw [Finset.mul_sum, Finset.mul_sum]
    exact ⟨Finset.sum_le_sum fun p _ => (rope_pow_sum (base N) _ _ hk _).1,
      Finset.sum_le_sum fun p _ => (rope_pow_sum (base N) _ _ hk _).2⟩
  have hup : ∀ k : ℕ, 2 ≤ k → ∀ N ω,
      dmom k t' N ω ≤ 2 ^ ((k : ℝ) / 2 - 1) * dmom k ⟨td, t0, tt⟩ N ω :=
    fun k hk N ω => by
      rw [hform, hin, ← mul_div_assoc]
      exact div_le_div_of_nonneg_right (hpair k hk N ω).1 (Nat.cast_nonneg _)
  have hdown : ∀ k : ℕ, 2 ≤ k → ∀ N ω,
      2 ^ (1 - (k : ℝ) / 2) * dmom k ⟨td, t0, tt⟩ N ω ≤ dmom k t' N ω :=
    fun k hk N ω => by
      rw [hform, hin, ← mul_div_assoc]
      refine div_le_div_of_nonneg_right ?_ (Nat.cast_nonneg _)
      calc _ ≤ 2 ^ (1 - (k : ℝ) / 2) * (2 ^ ((k : ℝ) / 2 - 1) * ∑ q : Fin (P N) × Fin (h N + h N),
            |Ops.rope (base N) (pos N q.1) (h N) (blk N ω q.1) q.2| ^ k) :=
          mul_le_mul_of_nonneg_left (hpair k hk N ω).2 (by positivity)
        _ = _ := by
          rw [← mul_assoc, ← Real.rpow_add two_pos, show 1 - (k : ℝ) / 2 + ((k : ℝ) / 2 - 1) = 0 by ring,
            Real.rpow_zero, one_mul]
  have hΔ := hmeas _ (List.mem_singleton_self _)
  have hst := stated_sub (st := n.stated) (List.subset_append_right c0.1.stated c0.2.stated)
  refine dconc_one hd0 (fun h => (hord0 h).trans hneeds) (changed_map _ hch) hpos hst le_rfl
    (fun h l hl => ?_) (fun N ω h => le_antisymm ((hup _ hk2 N ω).trans (by rw [h, mul_zero]))
      (dmom_nonneg _ _ _ _)) fun hord => ?_
  · obtain ⟨l0, hl0, rfl⟩ := Option.map_eq_some_iff.mp (lo_of_ite hl)
    exact mul_pos (by positivity) (h l0 hl0)
  have hk0 : 2 ≤ c0.2.order := hord ▸ hk2
  refine dconc_le _ _ hd0 hord.symm hst le_rfl rfl (by positivity) (fun l hl => lo_map l (lo_of_ite hl))
    (fun _ => by positivity) (fun N => ?_)
    (fun N _ _ ω => ⟨dmom_nonneg _ _ _ _, hup _ hk0 N ω, fun _ => hdown _ hk0 N ω⟩) fun N hN => ?_
  · change AEStronglyMeasurable (dmom c0.2.order t' N) μ
    rw [show dmom c0.2.order t' N = _ from funext (hform _ N)]
    refine (Measurable.div_const (Finset.measurable_sum _ fun q _ => ?_) _).aestronglyMeasurable
    have hm : Measurable fun ω => blk N ω q.1 := measurable_pi_iff.mpr fun c =>
      (measurable_pi_apply ((ix N).symm (q.1, c))).comp (hΔ N)
    exact (continuous_abs.measurable.comp
      ((continuous_rope (base N) (pos N q.1) (h N) q.2).measurable.comp hm)).pow_const _
  · rw [chanSum_shift _ 0 (fun e => by simp) hord.symm hch (by linarith)]
    simp

/-! ### concat (two parts) -/

section rule

variable {op : OpInfo} {p : Option ParamScales} {ctx : Ctx}

/-- The engine's change rule of two-part `concat` (CONCAT_FORWARD of each changed part): part `i`'s channels shifted
    to `a + s_i/2 − tot/2`. -/
theorem concat_delta (hk : op.kind = "concat") {sa sb tot : Exp} (hs : op.inputSizes = [sa, sb])
    (htot : dominantInputSize op = pure tot) (xs : List Exp) (a b : Option Exp) (q : Option ParamScales) (c : Ctx) :
    delta op xs [a, b] q c = pure ((a.map (concatTerm · sa tot)).toList ++ (b.map (concatTerm · sb tot)).toList) := by
  funext st
  rcases a with _ | a <;> rcases b with _ | b <;>
    simp [delta, hk, hs, htot, RuleSet.runDelta, eval, nth, need, evalArgs, claimTerms, List.range', combinations, Claim.present, Claim.exponent, Claim.termValue, Claims.CONCAT_FORWARD, Env.itemRead, Env.var,
      Env.currentItem, concatTerm] <;> norm_num

theorem concat_deltaChannels (hk : op.kind = "concat") {sa sb tot : Exp} (hs : op.inputSizes = [sa, sb])
    (htot : dominantInputSize op = pure tot) (xs : List Exp) (a1 b1 a2 b2 a3 b3 a4 b4 : Option Exp) :
    (deltaChannels op xs [a1, b1] [a2, b2] [a3, b3] [a4, b4] p ctx).run {} =
      .ok ((((a1.map (concatTerm · sa tot)).toList ++ (b1.map (concatTerm · sb tot)).toList),
        ((a2.map (concatTerm · sa tot)).toList ++ (b2.map (concatTerm · sb tot)).toList),
        ((a3.map (concatTerm · sa tot)).toList ++ (b3.map (concatTerm · sb tot)).toList),
        ((a4.map (concatTerm · sa tot)).toList ++ (b4.map (concatTerm · sb tot)).toList)), {}) := by
  simp [deltaChannels, concat_delta hk hs htot]
  rfl

end rule

omit [MeasurableSpace Ω] in
/-- A step node's certificate from known inputs (any number): the rule's value, fresh own draws, the change
    constants, and the certificate built from them. -/
theorem stepCertify_eq {d : UpdateDecl} {n : StepNode Ω} {cs : List StepCert} {c : StepCert}
    (hc : n.certify d cs = some c) : ∃ f ch k, n.rule.rule (cs.map StepCert.val) = some (f, ch) ∧
      n.fresh (cs.map (·.1)) = true ∧ n.κΔ d cs = some k ∧
      c = (Cert.of f (n.κ (cs.map (·.1))) (n.stated ++ cs.flatMap fun c => c.1.stated ++ c.2.stated).eraseDups
          (n.law (cs.map (·.1))) (n.deps (cs.map (·.1))),
        ⟨ch, n.order, k.1, if n.twoSided d cs then k.2.1 else none, k.2.2,
          (n.stated ++ cs.flatMap fun c => c.1.stated ++ c.2.stated).eraseDups⟩) := by
  unfold StepNode.certify at hc
  split at hc
  · rename_i hf
    obtain ⟨k, hk, hk'⟩ := Option.bind_eq_some_iff.mp hc
    obtain ⟨⟨f, ch⟩, he, rfl⟩ := Option.map_eq_some_iff.mp hk'
    exact ⟨f, ch, k, he, hf, hk, rfl⟩
  · simp at hc

omit [MeasurableSpace Ω] in
/-- With no moment missing, every changed input's certificate is of order `needs`. -/
theorem order_of_missing {d : UpdateDecl} {n : StepNode Ω} {cs : List StepCert} (hm : n.missing d cs = none) :
    ∀ c ∈ cs, c.2.changed → c.2.order = n.needs := fun c hc hch => by
  by_contra hne
  have h : cs.any (fun c => c.2.changed && c.2.order != n.needs) = true :=
    List.any_eq_true.mpr ⟨c, hc, by simp [hch, hne]⟩
  simp [StepNode.missing, h] at hm

/-- Init part of a step certificate (any number of inputs) from the kind's init obligation, its stated assumptions
    widened by the changes'. -/
theorem step_init_list {n : StepNode Ω} {μ : Measure Ω} {ins : List (ℕ × Tensor Ω)} {od : ℝ → ℕ}
    {cs : List StepCert} {f : Exp} {ch : Option Exp × Option Exp × Option Exp × Option Exp}
    (hloc : n.toNode.LocalSound A r asm S μ ⟨ins.map (·.2.dim), ins.map (·.2.v0)⟩ od)
    (h0 : List.Forall₂ (fun t c => StepConc A r asm S μ t.2 (.ok c)) ins cs)
    (hm : n.toNode.missingFact (cs.map (·.1)) = none) (hfr : n.fresh (cs.map (·.1)) = true)
    (he : n.rule.rule (cs.map StepCert.val) = some (f, ch)) :
    ConcF A r asm S μ od (fun N ω => n.exec N ω (ins.map (·.2.v0 N ω)))
      (Cert.of f (n.κ (cs.map (·.1))) (n.stated ++ cs.flatMap fun c => c.1.stated ++ c.2.stated).eraseDups
        (n.law (cs.map (·.1))) (n.deps (cs.map (·.1)))) := by
  have hz : List.Forall₂ (fun t c => ConcF A r asm S μ t.1 t.2 c) ((ins.map (·.2.dim)).zip (ins.map (·.2.v0)))
      (cs.map (·.1)) := by
    clear hloc hm hfr he
    induction h0 with
    | nil => exact .nil
    | cons h _ ih => exact .cons h.1 ih
  have hf : (forwardNode n.op.op n.op.inputs n.op.p n.op.ctx).rule ((cs.map (·.1)).map (·.exp)) = some f := by
    simpa [StepCert.val, List.map_map, Function.comp_def] using (changeNode_some he).1
  have h := hloc _ (Cert.of f (n.κ (cs.map (·.1))) (n.stated ++ (cs.map (·.1)).flatMap (·.stated)).eraseDups
    (n.law (cs.map (·.1))) (n.deps (cs.map (·.1)))) hz hm
    (by simp only [Node.certify, Node.rule, hfr, ↓reduceIte]; rw [hf]; rfl)
  have hw : ∀ (hasm : ∀ s ∈ (n.stated ++ cs.flatMap fun c => c.1.stated ++ c.2.stated).eraseDups, asm s),
      ∀ s ∈ (n.stated ++ (cs.map (·.1)).flatMap (·.stated)).eraseDups, asm s := fun hasm s hs => hasm s (by
    simp only [List.flatMap_map, List.mem_eraseDups, List.mem_append, List.mem_flatMap] at hs ⊢
    rcases hs with hs | ⟨c, hc, hs⟩
    · exact .inl hs
    · exact .inr ⟨c, hc, .inl hs⟩)
  rw [show (fun N ω => n.exec N ω (ins.map (·.2.v0 N ω))) =
    fun N ω => n.exec N ω ((Inputs.mk (ins.map (·.2.dim)) (ins.map (·.2.v0))).vals.map (· N ω)) from
      funext fun N => funext fun ω => by simp [List.map_map, Function.comp_def]]
  exact ⟨fun hasm => h.1 (hw hasm), fun hasm => h.2 (hw hasm)⟩

/-- An input's change certificate read at the node's order `k`: itself when changed (of order `k`), else at order
    `k` (its change is zero beyond its threshold). -/
theorem dconc_at {μ : Measure Ω} {t : Tensor Ω} {c : DCert} {k : ℕ} (h : DConc A r asm μ t c)
    (hord : c.changed → c.order = k) (hk : 0 < k) : DConc A r asm μ t { c with order := k } := by
  cases hch : c.changed
  · exact dconc_unchanged h hch hch hk (fun _ hs => hs) le_rfl id fun _ _ h => h
  · obtain ⟨ch, o, hi, lo, N0, st⟩ := c
    obtain rfl : o = k := hord hch
    exact h

/-- One channel's scale at order `k`, `N^(k val e)` (zero if absent). -/
noncomputable def chanW (A : Finset String) (r : String → ℝ) (k : ℕ) (N : ℝ) (o : Option Exp) : ℝ :=
  (o.map fun e => N ^ ((k : ℝ) * val A r e)).getD 0

omit [MeasurableSpace Ω] in
theorem chanSum_eq (c : DCert) (N : ℝ) : chanSum A r c N = chanW A r c.order N c.chans.1 +
    chanW A r c.order N c.chans.2.1 + chanW A r c.order N c.chans.2.2.1 + chanW A r c.order N c.chans.2.2.2 := by
  rcases c with ⟨⟨a, b, c', e⟩, _, _, _, _, _⟩
  rcases a with _ | a <;> rcases b with _ | b <;> rcases c' with _ | c' <;> rcases e with _ | e <;>
    simp [chanSum, chanW, List.filterMap] <;> ring

theorem chanW_nonneg (k : ℕ) {N : ℝ} (hN : 0 ≤ N) (o : Option Exp) : 0 ≤ chanW A r k N o := by
  cases o <;> simp [chanW, Real.rpow_nonneg hN]

/-- A channel mapped by `g`, which multiplies its scale by `F`, into a list whose max is the output's: `F` times the
    channel's scale is at most the output's. -/
theorem chanW_le (hr : ∀ a, 0 ≤ r a) {k : ℕ} {N F : ℝ} (hN : 1 ≤ N) {g : Exp → Exp}
    (hg : ∀ e, F * N ^ ((k : ℝ) * val A r e) = N ^ ((k : ℝ) * val A r (g e))) {o : Option Exp} {L : List Exp}
    (hL : ∀ e ∈ o, g e ∈ L) : F * chanW A r k N o ≤ chanW A r k N (maxList L) := by
  rcases o with _ | e
  · simpa [chanW] using chanW_nonneg k (by linarith) _
  have hm := hL e rfl
  obtain ⟨m, hm'⟩ : ∃ m, maxList L = some m := by
    cases L with
    | nil => simp at hm
    | cons a L => exact ⟨_, rfl⟩
  simp only [chanW, Option.map_some, Option.getD_some, hm', hg]
  exact Real.rpow_le_rpow_of_exponent_le hN
    (mul_le_mul_of_nonneg_left (val_le_maxList A r hr hm' _ hm) (Nat.cast_nonneg _))

/-- A single channel mapped by `g`: its max is it, `F` times the channel's scale. -/
theorem chanW_map {k : ℕ} {N F : ℝ} {g : Exp → Exp}
    (hg : ∀ e, F * N ^ ((k : ℝ) * val A r e) = N ^ ((k : ℝ) * val A r (g e))) (o : Option Exp) :
    chanW A r k N (maxList (o.map g).toList) = F * chanW A r k N o := by
  rcases o with _ | e <;> simp [chanW, maxList, hg]

/-- A part of `m` of the `M` entries, `m ∈ [c, C] Ns` and `M ∈ [c', C'] NT`: its share within
    `[c/C', C/c'] Ns/NT`. -/
theorem share_bounds {m M c C c' C' Ns NT : ℝ} (hm : c * Ns ≤ m) (hm' : m ≤ C * Ns) (hM : c' * NT ≤ M)
    (hM' : M ≤ C' * NT) (hc : 0 ≤ c) (hc' : 0 < c') (hNs : 0 < Ns) (hNT : 0 < NT) :
    m / M ≤ C / c' * (Ns / NT) ∧ c / C' * (Ns / NT) ≤ m / M := by
  have hMp : 0 < M := lt_of_lt_of_le (mul_pos hc' hNT) hM
  have hC' : 0 < C' := pos_of_mul_pos_left (hMp.trans_le hM') hNT.le
  have h0m : 0 ≤ m := (mul_nonneg hc hNs.le).trans hm
  constructor
  · rw [div_mul_div_comm, div_le_div_iff₀ hMp (mul_pos hc' hNT)]
    nlinarith [mul_le_mul hm' hM (mul_pos hc' hNT).le (by nlinarith : (0 : ℝ) ≤ C * Ns)]
  · rw [div_mul_div_comm, div_le_div_iff₀ (mul_pos hC' hNT) hMp]
    nlinarith [mul_le_mul hm hM' hMp.le h0m]

omit [MeasurableSpace Ω] in
/-- Two parts concatenated (`catExec`) through a bijection: a sum over the output's entries of `F` of two such
    concatenations is the parts' sums. -/
theorem sum_catExec_two {pa pb : CatPart} {od : ℝ → ℕ}
    {σ : ∀ N, Fin (od N) → Fin ((([pa, pb].map (·.d)).map (· N)).sum)} (hσ : ∀ N, Function.Bijective (σ N)) (N : ℝ)
    (ω : Ω) (x0 x1 y0 y1 : ℕ → ℝ) (F : ℝ → ℝ → ℝ) :
    ∑ i ∈ Finset.range (od N), F (catExec ([pa, pb].map (·.d)) od σ N ω [x0, x1] i)
      (catExec ([pa, pb].map (·.d)) od σ N ω [y0, y1] i) =
      ∑ j ∈ Finset.range (pa.d N), F (x0 j) (y0 j) + ∑ j ∈ Finset.range (pb.d N), F (x1 j) (y1 j) := by
  rw [Finset.sum_range]
  simp only [catExec, Fin.is_lt, dite_true, Fin.eta]
  refine (Equiv.sum_comp (Equiv.ofBijective _ (hσ N))
    fun t => F (catN _ [x0, x1] t) (catN _ [y0, y1] t)).trans ?_
  show ∑ t : Fin (pa.d N + (pb.d N + 0)),
    F (Ops.concat2 (fun t : Fin (pa.d N) => x0 t) (Ops.concat2 (n := 0) (fun t : Fin (pb.d N) => x1 t) (catN [] [])) t)
      (Ops.concat2 (fun t : Fin (pa.d N) => y0 t) (Ops.concat2 (n := 0) (fun t : Fin (pb.d N) => y1 t) (catN [] [])) t)
    = _
  rw [Fin.sum_univ_add, Finset.sum_range, Finset.sum_range]
  simp only [Ops.concat2, Fin.addCases_left, Fin.addCases_right]
  exact congrArg₂ (· + ·) rfl (Finset.sum_congr rfl fun x _ =>
    congrArg₂ F (Fin.addCases_left (n := 0) x) (Fin.addCases_left (n := 0) x))

/-- **Two-part `concat` at step t**, executed as the concatenation of `Pre.concatParts` at init and at step t: exactly
    `dmom_k(Δ) = (m_a dmom_k(Δ_a) + m_b dmom_k(Δ_b)) / d`; part `i`'s share is `[c_i/Ct, C_i/ct] N^(s_i − tot)` (the
    init precondition's size bounds) and the rule (`CONCAT_FORWARD` of the change) scales its channels by
    `N^(k (s_i − tot)/2)`, the same when `k = 2` or `s_i = tot` (the precondition). Upper `(C_a hi_a⁺ + C_b hi_b⁺)/ct`
    (each channel's max dominates either part's term); lower `c_a lo_a / Ct` when only `a` changes (the output's
    channels are `a`'s, shifted), and symmetrically; none when both change. The init part from `concat_kindSound`. -/
theorem concat_stepKindSound (pa pb : CatPart) (tot : Exp) (ct Ct N0 : ℝ) :
    StepKindSound "concat" (Pre.concatStep pa pb tot ct Ct N0 (Ω := Ω)) := by
  rintro A r hr asm S d n μ U ins od hkind ⟨ja, ta, jb, tb, rfl, hpre, hoa, hob, hexT, hκΔ, hneeds, hpos⟩ - -
    cs c hcs hm hc
  obtain ⟨a, b, rfl, h0a, h0b⟩ : ∃ a b, cs = [a, b] ∧ StepConc A r asm S μ ta (.ok a) ∧
      StepConc A r asm S μ tb (.ok b) := by
    cases hcs with
    | cons h1 h2 => cases h2 with
      | cons h3 h4 => cases h4; exact ⟨_, _, rfl, h1, h3⟩
  have hord := order_of_missing hm
  obtain ⟨f, ch, κ, he, hfr, hk, rfl⟩ := stepCertify_eq hc
  have hinit := step_init_list (ins := [(ja, ta), (jb, tb)])
    (concat_kindSound [pa, pb] tot ct Ct N0 A r hr asm S n.toNode μ _ od hkind hpre) hcs
    (StepNode.missing_init hm) hfr he
  obtain ⟨σ, hdd, -, hsz, htot, hσ, hexec, -, -, -, hct, hc0, hbd⟩ := hpre
  simp only [List.map_cons, List.map_nil, List.cons.injEq, and_true] at hdd hsz
  obtain ⟨hda, hdb⟩ := hdd
  have hca : 0 < pa.c := hc0 pa (by simp)
  have hcb : 0 < pb.c := hc0 pb (by simp)
  have hod : ∀ N, (od N : ℝ) = ta.dim N + tb.dim N := fun N => by
    have h := catExec_size hσ N
    simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero] at h
    rw [h, hda, hdb]
    push_cast
    rfl
  obtain ⟨-, tS, tL, tP, tG, de, hdc, rfl⟩ := changeNode_some he
  simp only [List.map_cons, List.map_nil, StepCert.val] at hdc
  rw [concat_deltaChannels hkind hsz htot] at hdc
  simp only [Except.ok.injEq, Prod.mk.injEq] at hdc
  obtain ⟨⟨rfl, rfl, rfl, rfl⟩, -⟩ := hdc
  rw [hκΔ] at hk
  cases hk
  refine ⟨by simpa using hinit, fun hasm => ?_⟩
  set k := n.order
  set T := tot
  set sa := pa.s
  set sb := pb.s
  set t' : Tensor Ω := ⟨od,
    fun N ω => n.exec N ω ([(ja, ta), (jb, tb)].map (·.2.v0 N ω)),
    fun N ω => n.execT U N ω ([(ja, ta), (jb, tb)].map (·.2.vt N ω))⟩
  have hst : ∀ x ∈ [a, b], ∀ s ∈ x.2.stated, asm s := fun x hx s hs => hasm s (by
    simp only [List.flatMap_cons, List.flatMap_nil, List.append_nil, List.mem_eraseDups, List.mem_append]
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hx
    rcases hx with rfl | rfl <;> simp [hs])
  obtain ⟨ia, loa, ha⟩ := dconc_at h0a.2 (fun h => (hord a (by simp) h).trans hneeds) hpos (hst a (by simp))
  obtain ⟨ib, lob, hb⟩ := dconc_at h0b.2 (fun h => (hord b (by simp) h).trans hneeds) hpos (hst b (by simp))
  -- the exact moment of the concatenation
  have hout : ∀ N ω, dmom k t' N ω = (ta.dim N : ℝ) / (ta.dim N + tb.dim N) * dmom k ta N ω +
      (tb.dim N : ℝ) / (ta.dim N + tb.dim N) * dmom k tb N ω := fun N ω => by
    have hs := sum_catExec_two hσ N ω (ta.vt N ω) (tb.vt N ω) (ta.v0 N ω) (tb.v0 N ω) fun y x => |y - x| ^ k
    rw [← hda, ← hdb] at hs
    simp only [t', dmom, hexT, hexec, List.map_cons, List.map_nil]
    rw [hs, ← hod, div_mul_eq_mul_div, div_mul_eq_mul_div, mul_sum_div, mul_sum_div, ← add_div]
  -- the rule's channels: each part's scaled by `N^(s − T)`, as the rule's shift by `(s − T)/2` at order `k`
  have hshift : ∀ s, (k = 2 ∨ val A r s = val A r T) → ∀ N : ℝ, 0 < N → ∀ e,
      N ^ val A r s / N ^ val A r T * N ^ ((k : ℝ) * val A r e) =
        N ^ ((k : ℝ) * val A r (concatTerm e s T)) := fun s hs N hN e => by
    rw [← Real.rpow_sub hN, ← Real.rpow_add hN]
    congr 1
    simp only [concatTerm, val_add, val_one, val_smul]
    rcases hs with h | h
    · rw [h]
      push_cast
      ring
    · rw [h]
      ring
  set g := fun e => concatTerm e sa T
  set g' := fun e => concatTerm e sb T
  set SO : ℝ → ℝ := fun N =>
    chanW A r k N (maxList ((a.2.chans.1.map g).toList ++ (b.2.chans.1.map g').toList)) +
    chanW A r k N (maxList ((a.2.chans.2.1.map g).toList ++ (b.2.chans.2.1.map g').toList)) +
    chanW A r k N (maxList ((a.2.chans.2.2.1.map g).toList ++ (b.2.chans.2.2.1.map g').toList)) +
    chanW A r k N (maxList ((a.2.chans.2.2.2.map g).toList ++ (b.2.chans.2.2.2.map g').toList)) with hSO
  have hFpos : ∀ s, ∀ N : ℝ, 1 ≤ N → 0 ≤ N ^ val A r s / N ^ val A r T := fun s N hN => by positivity
  have hSa : ∀ N : ℝ, 1 ≤ N →
      N ^ val A r sa / N ^ val A r T * chanSum A r { a.2 with order := k } N ≤ SO N := fun N hN => by
    have h := fun (o : Option Exp) (L : List Exp) (hL : ∀ e ∈ o, g e ∈ L) =>
      chanW_le hr hN (hshift sa hoa N (by linarith)) hL
    rw [chanSum_eq]
    simp only [mul_add]
    exact add_le_add (add_le_add (add_le_add (h _ _ fun e he => by simp [Option.mem_def.mp he])
      (h _ _ fun e he => by simp [Option.mem_def.mp he])) (h _ _ fun e he => by simp [Option.mem_def.mp he]))
      (h _ _ fun e he => by simp [Option.mem_def.mp he])
  have hSb : ∀ N : ℝ, 1 ≤ N →
      N ^ val A r sb / N ^ val A r T * chanSum A r { b.2 with order := k } N ≤ SO N := fun N hN => by
    have h := fun (o : Option Exp) (L : List Exp) (hL : ∀ e ∈ o, g' e ∈ L) =>
      chanW_le hr hN (hshift sb hob N (by linarith)) hL
    rw [chanSum_eq]
    simp only [mul_add]
    exact add_le_add (add_le_add (add_le_add (h _ _ fun e he => by simp [Option.mem_def.mp he])
      (h _ _ fun e he => by simp [Option.mem_def.mp he])) (h _ _ fun e he => by simp [Option.mem_def.mp he]))
      (h _ _ fun e he => by simp [Option.mem_def.mp he])
  have hSa_eq : b.2.changed = false → ∀ N : ℝ, 1 ≤ N →
      SO N = N ^ val A r sa / N ^ val A r T * chanSum A r { a.2 with order := k } N := fun hb0 N hN => by
    simp only [DCert.changed, Bool.or_eq_false_iff, Option.isSome_eq_false_iff, Option.isNone_iff_eq_none] at hb0
    obtain ⟨⟨⟨h1, h2⟩, h3⟩, h4⟩ := hb0
    have h := chanW_map (A := A) (r := r) (k := k) (g := g) (hshift sa hoa N (by linarith))
    rw [hSO, chanSum_eq]
    simp only [h1, h2, h3, h4, Option.map_none, Option.toList_none, List.append_nil, h, mul_add]
  have hSb_eq : a.2.changed = false → ∀ N : ℝ, 1 ≤ N →
      SO N = N ^ val A r sb / N ^ val A r T * chanSum A r { b.2 with order := k } N := fun ha0 N hN => by
    simp only [DCert.changed, Bool.or_eq_false_iff, Option.isSome_eq_false_iff, Option.isNone_iff_eq_none] at ha0
    obtain ⟨⟨⟨h1, h2⟩, h3⟩, h4⟩ := ha0
    have h := chanW_map (A := A) (r := r) (k := k) (g := g') (hshift sb hob N (by linarith))
    rw [hSO, chanSum_eq]
    simp only [h1, h2, h3, h4, Option.map_none, Option.toList_none, List.nil_append, h, mul_add]
  -- the size bounds, from the init precondition
  have hC : ∀ N : ℝ, 1 ≤ N → N0 ≤ N →
      pa.c * N ^ val A r sa ≤ ta.dim N ∧ (ta.dim N : ℝ) ≤ pa.C * N ^ val A r sa ∧
      pb.c * N ^ val A r sb ≤ tb.dim N ∧ (tb.dim N : ℝ) ≤ pb.C * N ^ val A r sb ∧
      ct * N ^ val A r T ≤ ta.dim N + tb.dim N ∧ (ta.dim N + tb.dim N : ℝ) ≤ Ct * N ^ val A r T :=
    fun N hN hN0 => by
    obtain ⟨-, h1, h2, hq⟩ := hbd N hN hN0
    obtain ⟨ha1, ha2⟩ := hq pa (by simp)
    obtain ⟨hb1, hb2⟩ := hq pb (by simp)
    rw [← hod, hda, hdb]
    exact ⟨ha1, ha2, hb1, hb2, h1, h2⟩
  obtain ⟨hca1, hCa1, hcb1, hCb1, hct1, hCt1⟩ := hC _ (le_max_left 1 N0) (le_max_right _ _)
  have hN1 : (0 : ℝ) < max 1 N0 := lt_of_lt_of_le one_pos (le_max_left _ _)
  have hCa : 0 ≤ pa.C := nonneg_of_mul_nonneg_left
    ((mul_nonneg hca.le (Real.rpow_nonneg hN1.le _)).trans (hca1.trans hCa1)) (Real.rpow_pos_of_pos hN1 _)
  have hCb : 0 ≤ pb.C := nonneg_of_mul_nonneg_left
    ((mul_nonneg hcb.le (Real.rpow_nonneg hN1.le _)).trans (hcb1.trans hCb1)) (Real.rpow_pos_of_pos hN1 _)
  have hCt : 0 < Ct := pos_of_mul_pos_left
    ((mul_pos hct (Real.rpow_pos_of_pos hN1 _)).trans_le (hct1.trans hCt1)) (Real.rpow_nonneg hN1.le _)
  have hcs : ∀ N hi lo N0 st, chanSum A r ⟨(maxList ((a.2.chans.1.map g).toList ++ (b.2.chans.1.map g').toList),
      maxList ((a.2.chans.2.1.map g).toList ++ (b.2.chans.2.1.map g').toList),
      maxList ((a.2.chans.2.2.1.map g).toList ++ (b.2.chans.2.2.1.map g').toList),
      maxList ((a.2.chans.2.2.2.map g).toList ++ (b.2.chans.2.2.2.map g').toList)), k, hi, lo, N0, st⟩ N = SO N :=
    fun N _ _ _ _ => chanSum_eq _ N
  dsimp only
  refine ⟨fun N hN hN' => ?_, fun l hl => ?_, fun N hN hN' => ?_⟩
  · have hNa : a.2.N0 ≤ N := (le_max_left _ _).trans ((le_max_left _ _).trans hN')
    have hNb : b.2.N0 ≤ N := (le_max_right _ _).trans ((le_max_left _ _).trans hN')
    rw [show dmom k t' N = _ from funext (hout N)]
    exact ((ia N hN hNa).const_mul _).add ((ib N hN hNb).const_mul _)
  · split_ifs at hl
    · obtain ⟨la, hla, rfl⟩ := Option.map_eq_some_iff.mp hl
      exact mul_pos (div_pos hca hCt) (loa la hla)
    · obtain ⟨lb, hlb, rfl⟩ := Option.map_eq_some_iff.mp hl
      exact mul_pos (div_pos hcb hCt) (lob lb hlb)
  have hNa : a.2.N0 ≤ N := (le_max_left _ _).trans ((le_max_left _ _).trans hN')
  have hNb : b.2.N0 ≤ N := (le_max_right _ _).trans ((le_max_left _ _).trans hN')
  have hNC : N0 ≤ N := (le_max_right _ _).trans hN'
  have hNp : 0 < N := by linarith
  obtain ⟨hma, hMa, hmb, hMb, hmt, hMt⟩ := hC N hN hNC
  have hsa := share_bounds hma hMa hmt hMt hca.le hct (Real.rpow_pos_of_pos hNp _) (Real.rpow_pos_of_pos hNp _)
  have hsb : (tb.dim N : ℝ) / (ta.dim N + tb.dim N) ≤ pb.C / ct * (N ^ val A r sb / N ^ val A r T) ∧
      pb.c / Ct * (N ^ val A r sb / N ^ val A r T) ≤ (tb.dim N : ℝ) / (ta.dim N + tb.dim N) :=
    share_bounds hmb hMb hmt hMt hcb.le hct (Real.rpow_pos_of_pos hNp _) (Real.rpow_pos_of_pos hNp _)
  have hEa0 : 0 ≤ ∫ ω, dmom k ta N ω ∂μ := integral_nonneg fun ω => dmom_nonneg k ta N ω
  have hEb0 : 0 ≤ ∫ ω, dmom k tb N ω ∂μ := integral_nonneg fun ω => dmom_nonneg k tb N ω
  have hSa0 := chanSum_nonneg (A := A) (r := r) { a.2 with order := k } hNp.le
  have hSb0 := chanSum_nonneg (A := A) (r := r) { b.2 with order := k } hNp.le
  obtain ⟨hua, hla⟩ := ha N hN hNa
  obtain ⟨hub, hlb⟩ := hb N hN hNb
  have hE : ∫ ω, dmom k t' N ω ∂μ = (ta.dim N : ℝ) / (ta.dim N + tb.dim N) * ∫ ω, dmom k ta N ω ∂μ +
      (tb.dim N : ℝ) / (ta.dim N + tb.dim N) * ∫ ω, dmom k tb N ω ∂μ := by
    rw [show dmom k t' N = _ from funext (hout N), integral_add ((ia N hN hNa).const_mul _)
      ((ib N hN hNb).const_mul _), integral_const_mul, integral_const_mul]
  beta_reduce
  rw [hE, hcs]
  refine ⟨?_, fun l hl => ?_⟩
  · have hpa : (ta.dim N : ℝ) / (ta.dim N + tb.dim N) * ∫ ω, dmom k ta N ω ∂μ ≤
        pa.C * max a.2.hi 0 / ct * SO N :=
      calc _ ≤ pa.C / ct * (N ^ val A r sa / N ^ val A r T) * (max a.2.hi 0 * chanSum A r { a.2 with order := k } N) :=
            mul_le_mul hsa.1 (hua.trans (mul_le_mul_of_nonneg_right (le_max_left _ _) hSa0)) hEa0
              (mul_nonneg (div_nonneg hCa hct.le) (hFpos sa N hN))
        _ = pa.C * max a.2.hi 0 / ct * (N ^ val A r sa / N ^ val A r T * chanSum A r { a.2 with order := k } N) := by
            ring
        _ ≤ _ := mul_le_mul_of_nonneg_left (hSa N hN) (div_nonneg (mul_nonneg hCa (le_max_right _ _)) hct.le)
    have hpb : (tb.dim N : ℝ) / (ta.dim N + tb.dim N) * ∫ ω, dmom k tb N ω ∂μ ≤
        pb.C * max b.2.hi 0 / ct * SO N :=
      calc _ ≤ pb.C / ct * (N ^ val A r sb / N ^ val A r T) * (max b.2.hi 0 * chanSum A r { b.2 with order := k } N) :=
            mul_le_mul hsb.1 (hub.trans (mul_le_mul_of_nonneg_right (le_max_left _ _) hSb0)) hEb0
              (mul_nonneg (div_nonneg hCb hct.le) (hFpos sb N hN))
        _ = pb.C * max b.2.hi 0 / ct * (N ^ val A r sb / N ^ val A r T * chanSum A r { b.2 with order := k } N) := by
            ring
        _ ≤ _ := mul_le_mul_of_nonneg_left (hSb N hN) (div_nonneg (mul_nonneg hCb (le_max_right _ _)) hct.le)
    calc _ ≤ pa.C * max a.2.hi 0 / ct * SO N + pb.C * max b.2.hi 0 / ct * SO N := add_le_add hpa hpb
      _ = _ := by ring
  have hwa : ∀ x : ℝ, 0 ≤ x → 0 ≤ (tb.dim N : ℝ) / (ta.dim N + tb.dim N) * x := fun x hx => by positivity
  have hwb : ∀ x : ℝ, 0 ≤ x → 0 ≤ (ta.dim N : ℝ) / (ta.dim N + tb.dim N) * x := fun x hx => by positivity
  split_ifs at hl with h1 h2 h3
  · obtain ⟨la, hla', rfl⟩ := Option.map_eq_some_iff.mp hl
    rw [hSa_eq (by simpa using h2) N hN]
    calc pa.c / Ct * la * (N ^ val A r sa / N ^ val A r T * chanSum A r { a.2 with order := k } N) =
          pa.c / Ct * (N ^ val A r sa / N ^ val A r T) * (la * chanSum A r { a.2 with order := k } N) := by ring
      _ ≤ _ := mul_le_mul hsa.2 (hla la hla') (mul_nonneg (loa la hla').le hSa0) (by positivity)
      _ ≤ _ := le_add_of_nonneg_right (hwa _ hEb0)
  · obtain ⟨lb, hlb', rfl⟩ := Option.map_eq_some_iff.mp hl
    rw [hSb_eq (by simpa using h3) N hN]
    calc pb.c / Ct * lb * (N ^ val A r sb / N ^ val A r T * chanSum A r { b.2 with order := k } N) =
          pb.c / Ct * (N ^ val A r sb / N ^ val A r T) * (lb * chanSum A r { b.2 with order := k } N) := by ring
      _ ≤ _ := mul_le_mul hsb.2 (hlb lb hlb') (mul_nonneg (lob lb hlb').le hSb0) (by positivity)
      _ ≤ _ := le_add_of_nonneg_left (hwb _ hEa0)

/-! ### Non-vacuity -/

section witness

variable (A : Finset String) (r : String → ℝ) (asm : String → Prop) (S : String → ℝ → MeasurableSpace Ω)
  (μ : Measure Ω) [IsProbabilityMeasure μ] (d : UpdateDecl) (U : Update Ω)

/-- The witness input of `m` entries: `1` at init, at step t `2` when changed (`b`), else `1`. -/
abbrev onesStep (m : ℕ) (b : Bool) : Tensor Ω := ⟨fun _ => m, fun _ _ _ => 1, fun _ _ _ => if b then 2 else 1⟩

/-- Its certificate: init O(1), exact; change of order 2, exact, one shared O(1) channel when changed, none
    otherwise. -/
noncomputable def onesStepCert (b : Bool) : StepCert :=
  (⟨one, 1, some 1, 1, [], {}, some []⟩, ⟨(if b then some one else none, none, none, none), 2, 1, some 1, 1, []⟩)

theorem onesStep_conc {m : ℕ} (hm : 0 < m) (b : Bool) :
    StepConc A r asm S μ (onesStep m b) (.ok (onesStepCert b)) := by
  have hd : (m : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hm.ne'
  have hdm : ∀ N, dmom 2 (onesStep (Ω := Ω) m b) N = fun _ => if b then 1 else 0 := fun N => by
    funext ω
    cases b <;> norm_num [dmom, hd]
  refine ⟨⟨fun _ => ⟨fun N _ => ?_, fun l h => ?_, fun N _ _ => ⟨?_, fun l h => ?_⟩⟩, fun _ =>
    ⟨lawHolds_unknown _ _ _ _ _, depsHold_const S _ [] fun _ _ => 1, fun _ _ => measurable_const (a := fun _ => (1 : ℝ))⟩⟩,
    fun _ => ⟨fun N _ _ => ?_, fun l h => ?_, fun N _ _ => ⟨?_, fun l h => ?_⟩⟩⟩
  · simp [ms, hd]
  · simp only [onesStepCert, Option.some.injEq] at h
    simp [← h]
  · simp [ems, ms, hd, onesStepCert]
  · simp only [onesStepCert, Option.some.injEq] at h
    simp [← h, ems, ms, hd, onesStepCert]
  · simp only [onesStepCert, hdm]
    exact integrable_const _
  · simp only [onesStepCert, Option.some.injEq] at h
    simp [← h]
  · cases b <;> simp [onesStepCert, hdm, chanSum]
  · simp only [onesStepCert, Option.some.injEq] at h
    cases b <;> simp [← h, onesStepCert, hdm, chanSum]

/-- The changed input's measurability. -/
theorem onesStep_changeMeas (m : ℕ) (b : Bool) : Pre.ChangeMeas [(0, onesStep (Ω := Ω) m b)] := fun x hx N => by
  rcases List.mem_singleton.mp hx with rfl
  exact measurable_pi_iff.mpr fun _ => measurable_const (a := (if b then 2 else 1 : ℝ) - 1)

/-- `expandStep` holds (two copies of an entry `1`, changed to `2`), with a certificate. -/
theorem expand_step_witness :
    ∃ (n : StepNode Ω) (t : Tensor Ω) (c0 : StepCert), n.op.op.kind = "expand" ∧
      Pre.expandStep A r asm S d n μ U [(0, t)] (fun _ => 1 * 2) ∧ c0.2.changed ∧ StepConc A r asm S μ t (.ok c0) ∧
      n.missing d [c0] = none ∧ (n.certify d [c0]).isSome := by
  let ex : ℝ → Ω → List (ℕ → ℝ) → ℕ → ℝ := fun _ _ xs i => if h : i < 1 * 2 then
    Ops.expandCopies 2 (fun j : Fin 1 => (xs.headD fun _ => 0) j) (finProdFinEquiv.symm ⟨i, h⟩).1
      (finProdFinEquiv.symm ⟨i, h⟩).2 else 0
  refine ⟨{
      op := ⟨{ kind := "expand" }, [0], none, {}⟩, exec := ex, κ := Pre.passκ, law := Pre.passLaw,
      execT := fun _ => ex, order := 2, needs := 2, κΔ := Pre.passκΔ }, onesStep 1 true, onesStepCert true, rfl,
    ⟨0, onesStep 1 true, rfl, ⟨_, _, fun _ => 2, fun _ => finProdFinEquiv.symm, rfl, rfl, rfl, fun _ => two_pos, rfl,
      rfl, rfl⟩, rfl, rfl, rfl, two_pos⟩, rfl, onesStep_conc A r asm S μ one_pos true, ?_, ?_⟩
  · simp [StepNode.missing, StepNode.live, onesStepCert, DCert.changed]
  · simp only [StepNode.certify]
    exact (by decide : ((changeNode { kind := "expand" } [0] none {}).rule [(onesStepCert true).val]).isSome)

/-- `zeroStep` holds, with a certificate. -/
theorem zero_step_witness :
    ∃ (n : StepNode Ω) (t : Tensor Ω) (c0 : StepCert), n.op.op.kind = "zero" ∧
      Pre.zeroStep A r asm S d n μ U [(0, t)] t.dim ∧ c0.2.changed ∧ StepConc A r asm S μ t (.ok c0) ∧
      n.missing d [c0] = none ∧ (n.certify d [c0]).isSome := by
  refine ⟨{
      op := ⟨{ kind := "zero" }, [0], none, {}⟩, exec := fun _ _ _ _ => 0, κ := Pre.zeroκ, law := Pre.zeroLaw,
      execT := fun _ _ _ _ _ => 0, order := 2, needs := 2, κΔ := Pre.zeroκΔ }, onesStep 1 true, onesStepCert true,
    rfl, ⟨0, onesStep 1 true, rfl, ⟨_, _, rfl, rfl, rfl, rfl, rfl⟩, rfl, rfl, rfl, two_pos⟩, rfl,
    onesStep_conc A r asm S μ one_pos true, ?_, ?_⟩
  · simp [StepNode.missing, StepNode.live, onesStepCert, DCert.changed]
  · simp only [StepNode.certify]
    exact (by decide : ((changeNode { kind := "zero" } [0] none {}).rule [(onesStepCert true).val]).isSome)

/-- `spatialStep` holds (an entry `1`, changed to `2`, next to a pad entry `1`: `π = 1/2`, a constant inserted), with
    a certificate. -/
theorem spatial_step_witness :
    ∃ (n : StepNode Ω) (t : Tensor Ω) (c0 : StepCert), n.op.op.kind = "spatial_transform" ∧
      Pre.spatialStep (1 / 2) (1 / 2) 1 A r asm S d n μ U [(0, t)] (fun _ => 2) ∧ c0.2.changed ∧
      StepConc A r asm S μ t (.ok c0) ∧ n.missing d [c0] = none ∧ (n.certify d [c0]).isSome := by
  let ex : ℝ → Ω → List (ℕ → ℝ) → ℕ → ℝ := fun _ _ xs i => if h : i < 2 then
    Ops.reindex (fun y : Fin 2 => (y : Fin (1 + 1)))
      (Ops.concat2 (fun t : Fin 1 => (xs.headD fun _ => 0) t) fun _ : Fin 1 => 1) ⟨i, h⟩ else 0
  refine ⟨{
      op := ⟨{ kind := "spatial_transform", insertsConstant := true }, [0], none, {}⟩, exec := ex,
      κ := Pre.spatialκ (1 / 2) (1 / 2) 1 true, law := Pre.spatialLaw (1 / 2) 1, execT := fun _ => ex, order := 2,
      needs := 2, κΔ := Pre.spatialκΔ (1 / 2) }, onesStep 1 true, onesStepCert true, rfl,
    ⟨0, onesStep 1 true, rfl, ⟨_, _, fun _ y => y, fun _ => 1, rfl, rfl, rfl, fun _ j => ?_, rfl, rfl, rfl,
      inferInstance, by norm_num, le_rfl, by norm_num, fun _ => ⟨one_ne_zero, by norm_num⟩, (fun h => by cases h),
      fun _ _ => ⟨two_pos, by norm_num, by norm_num⟩⟩, rfl, rfl, rfl, two_pos⟩, rfl,
    onesStep_conc A r asm S μ one_pos true, ?_, ?_⟩
  · fin_cases j
    rfl
  · simp [StepNode.missing, StepNode.live, onesStepCert, DCert.changed]
  · simp only [StepNode.certify]
    exact (by decide : ((changeNode { kind := "spatial_transform", insertsConstant := true } [0] none {}).rule
      [(onesStepCert true).val]).isSome)

/-- `keymaskStep` holds with one of two scores masked (`a = 2`), the input `1`s changed to `2`s, with a certificate. -/
theorem keymask_step_witness :
    ∃ (n : StepNode Ω) (t : Tensor Ω) (c0 : StepCert), n.op.op.kind = "keymask" ∧
      Pre.keymaskStep 2 A r asm S d n μ U [(0, t)] (fun _ => 1) ∧ c0.2.changed ∧ StepConc A r asm S μ t (.ok c0) ∧
      n.missing d [c0] = none ∧ (n.certify d [c0]).isSome := by
  let ex : ℝ → Ω → List (ℕ → ℝ) → ℕ → ℝ := fun _ _ xs i => if h : i < 1 then
    Ops.reindex (fun _ : Fin 1 => (0 : Fin 2)) (fun t : Fin 2 => (xs.headD fun _ => 0) t) ⟨i, h⟩ else 0
  refine ⟨{
      op := ⟨{ kind := "keymask" }, [0], none, {}⟩, exec := ex, κ := Pre.keymaskκ 2, law := Pre.keymaskLaw 2,
      execT := fun _ => ex, order := 2, needs := 2, κΔ := Pre.keymaskκΔ 2 }, onesStep 2 true, onesStepCert true, rfl,
    ⟨⟨0, onesStep 2 true, rfl, ⟨_, _, fun _ _ => 0, rfl, rfl, rfl, fun _ a b _ => Subsingleton.elim a b,
      fun _ _ => ⟨one_pos, by norm_num⟩, rfl, rfl, rfl⟩, rfl, rfl, rfl, two_pos⟩, onesStep_changeMeas 2 true⟩, rfl,
    onesStep_conc A r asm S μ two_pos true, ?_, ?_⟩
  · simp [StepNode.missing, StepNode.live, onesStepCert, DCert.changed]
  · simp only [StepNode.certify]
    exact (by decide : ((changeNode { kind := "keymask" } [0] none {}).rule [(onesStepCert true).val]).isSome)

/-- `ropeStep` holds (a pair of `1`s at position 1, changed to `2`s), with a certificate. -/
theorem rope_step_witness :
    ∃ (n : StepNode Ω) (t : Tensor Ω) (c0 : StepCert), n.op.op.kind = "rope" ∧
      Pre.ropeStep A r asm S d n μ U [(0, t)] t.dim ∧ c0.2.changed ∧ StepConc A r asm S μ t (.ok c0) ∧
      n.missing d [c0] = none ∧ (n.certify d [c0]).isSome := by
  let ex : ℝ → Ω → List (ℕ → ℝ) → ℕ → ℝ := fun _ _ xs i => if hi : i < 1 * (1 + 1) then
    Ops.rope 10000 1 1 (fun f => (xs.headD fun _ => 0) (finProdFinEquiv.symm.symm ((finProdFinEquiv.symm ⟨i, hi⟩).1, f)))
      (finProdFinEquiv.symm ⟨i, hi⟩).2 else 0
  refine ⟨{
      op := ⟨{ kind := "rope" }, [0], none, {}⟩, exec := ex, κ := Pre.passκ, law := Pre.ropeLaw,
      execT := fun _ => ex, order := 2, needs := 2, κΔ := Pre.ropeκΔ }, onesStep (1 * (1 + 1)) true,
    onesStepCert true, rfl, ⟨⟨0, onesStep (1 * (1 + 1)) true, rfl, ⟨_, fun _ => 1, fun _ => 1,
      fun _ => finProdFinEquiv.symm, fun _ => 10000, fun _ _ => 1, rfl, rfl, rfl, rfl, rfl, rfl⟩, rfl, rfl, rfl,
      two_pos⟩, le_rfl, onesStep_changeMeas _ true⟩, rfl, onesStep_conc A r asm S μ (by norm_num) true, ?_, ?_⟩
  · simp [StepNode.missing, StepNode.live, onesStepCert, DCert.changed]
  · simp only [StepNode.certify]
    exact (by decide : ((changeNode { kind := "rope" } [0] none {}).rule [(onesStepCert true).val]).isSome)

/-- The witness parts: one entry each, O(1). -/
noncomputable def onePart : CatPart := ⟨fun _ => 1, one, 1, 1⟩

/-- The witness layout: two one-entry parts side by side. -/
theorem onePart_two (N : ℝ) : 2 = (([onePart, onePart].map (·.d)).map (· N)).sum := by simp [onePart]

/-- **`concatStep` holds with its lower branch firing**: an entry `1` changed to `2` next to an unchanged `1`
    (order 2, the output within `[2, 2]`): two-sided at `c_a lo_a / Ct = 1/2`. -/
theorem concat_step_witness :
    ∃ (n : StepNode Ω) (ta tb : Tensor Ω) (ca cb : StepCert), n.op.op.kind = "concat" ∧
      Pre.concatStep onePart onePart one 2 2 1 A r asm S d n μ U [(0, ta), (1, tb)] (fun _ => 2) ∧ ca.2.changed ∧
      cb.2.changed = false ∧ StepConc A r asm S μ ta (.ok ca) ∧ StepConc A r asm S μ tb (.ok cb) ∧
      n.missing d [ca, cb] = none ∧ ∃ c, n.certify d [ca, cb] = some c ∧ c.2.lo = some (1 / 2) := by
  let ex : ℝ → Ω → List (ℕ → ℝ) → ℕ → ℝ := catExec ([onePart, onePart].map (·.d)) (fun _ => 2) fun N => Fin.cast (onePart_two N)
  refine ⟨{
      op := ⟨{ kind := "concat", inputSizes := [one, one] }, [0, 1], none, {}⟩, exec := ex,
      κ := concatκ [onePart, onePart] one 2 2 1, law := fun _ => {}, execT := fun _ => ex, order := 2, needs := 2,
      κΔ := Pre.concatκΔ onePart onePart 2 2 1 }, onesStep 1 true, onesStep 1 false, onesStepCert true,
    onesStepCert false, rfl, ⟨0, onesStep 1 true, 1, onesStep 1 false, rfl, ⟨fun N => Fin.cast (onePart_two N), rfl, rfl, rfl, by rfl,
      fun N => (finCongr (onePart_two N)).bijective, rfl, rfl, rfl, rfl, two_pos, by simp [onePart], fun N hN _ => ?_⟩, .inl rfl,
      .inl rfl, rfl, rfl, rfl, two_pos⟩, rfl, rfl, onesStep_conc A r asm S μ one_pos true,
    onesStep_conc A r asm S μ one_pos false, ?_, ?_⟩
  · simp [onePart, val_one]
  · simp [StepNode.missing, StepNode.live, onesStepCert, DCert.changed]
  · have h : ((changeNode { kind := "concat", inputSizes := [one, one] } [0, 1] none {}).rule
        [(onesStepCert true).val, (onesStepCert false).val]).isSome := by
      simp [changeNode, StepCert.val, onesStepCert,
        concat_deltaChannels (op := { kind := "concat", inputSizes := [one, one] }) (p := none) (ctx := {})
        (sa := one) (sb := one) (tot := one) rfl rfl (by rfl),
        forward, forwardPrim, RuleSet.runForward, eval, evalArgs, claimTerms, List.range', maxList, combinations,
        Claim.present, Claim.exponent, Claim.termValue, Claims.CONCAT_FORWARD, dominantInputSize, maxOf,
        Env.itemRead, Env.currentItem, Gen.concatForward]
      all_goals decide
    obtain ⟨v, hv⟩ := Option.isSome_iff_exists.mp h
    simp only [StepNode.certify, StepNode.rule, Pre.concatκΔ, Node.fresh, FOp.fresh, List.map_cons, List.map_nil]
    rw [ite_eq_left_of_eq_true _ _ (eq_true (by simp [onesStepCert]))]
    simp only [Option.bind_some, hv, Option.map_some, Option.some.injEq, exists_eq_left']
    simp [StepNode.twoSided, StepNode.live, onesStepCert, onePart, DCert.changed]

end witness

end TensorEngine.AbsInt
