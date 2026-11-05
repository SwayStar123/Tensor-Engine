/- Local soundness at step t of expand, keymask, rope, spatial_transform, zero and two-part concat under
   `Pre/StepShapeMore.lean`: the init part from the kind's init obligation, the change part from the generated change
   rules (expand, keymask, rope: their claim of the change, `x ↦ x`; spatial_transform: `change 0`; zero: no channel;
   concat: `CONCAT_FORWARD` of each changed part) and the executed op acting on the change. -/
import TensorEngine.AbsInt.Pre.StepShapeMore
import TensorEngine.AbsInt.Kinds.StepAligned
import TensorEngine.Proofs.Attention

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

/-- The flattened `K` copies of each of `d` entries sum to `K` times the entries. -/
theorem sum_expand (d K : ℕ) (w : ℕ → ℝ) :
    ∑ i : Fin (d * K), w (finProdFinEquiv.symm i).1 = K * ∑ j ∈ Finset.range d, w j := by
  rw [finProdFinEquiv.symm.sum_comp (fun q => w q.1), Fintype.sum_prod_type, Finset.sum_range]
  simp [Finset.mul_sum, mul_comm]

/-- **`expand` at step t**, executed as `Ops.expandCopies` by `K N ≥ 1` copies at init and at step t: the change is
    copied too, so its moments are kept and the input's change certificate holds at the rule's channels
    (`EXPAND_FORWARD` of the change); the init part from the kind's init obligation. -/
theorem expand_stepKindSound (pre : Precond Ω) : StepKindSound "expand" (Pre.expandStep pre) := by
  rintro A r hr asm S d n μ U ins od hkind ⟨j, t, rfl, ⟨hs, hpre, hex⟩, hexT, hκΔ, hneeds, hpos⟩ - -
    cs c hcs hm hc
  obtain ⟨c0, f, ch, κ, rfl, h0, hd0, hord, he, hfr, hk, rfl⟩ := stepCertify_one hcs hm hc
  have hinit := step_init (hs A r hr asm S n.toNode μ _ od hkind hpre) h0 hfr he
  obtain ⟨dd, K, hdd, hK, rfl, hexec⟩ := hex
  cases hdd
  refine ⟨by simpa using hinit, dconc_pass hκΔ hk hd0 hord hneeds hpos (fun k N ω => ?_) (one.add ·)
    (fun _ => by simp) (claimX_chans rfl (by rw [hkind]; exact ⟨_, rfl, rfl⟩) he)⟩
  simp only [dmom, hexT, hexec, List.map_cons, List.map_nil, List.headD_cons]
  rw [Finset.sum_range]
  simp only [Fin.is_lt, dite_true, Fin.eta, Ops.expandCopies]
  rw [sum_expand _ _ fun j => |t.vt N ω j - t.v0 N ω j| ^ k, Nat.cast_mul, mul_comm (t.dim N : ℝ),
    mul_div_mul_left _ _ (Nat.cast_ne_zero.mpr (hK N).ne')]

/-! ### zero -/

/-- **`zero` at step t**, executed as the zero tensor at init and at step t: the change rule gives no channel and
    the change is zero, within the constants `(0, none, 0)`; the init part from the kind's init obligation. -/
theorem zero_stepKindSound (pre : Precond Ω) : StepKindSound "zero" (Pre.zeroStep pre) := by
  rintro A r hr asm S d n μ U ins od hkind ⟨j, t, rfl, ⟨hs, hpre, hex⟩, hexT, hκΔ, hneeds, hpos⟩ - -
    cs c hcs hm hc
  obtain ⟨c0, f, ch, κ, rfl, h0, hd0, hord, he, hfr, hk, rfl⟩ := stepCertify_one hcs hm hc
  have hinit := step_init (hs A r hr asm S n.toNode μ _ od hkind hpre) h0 hfr he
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

/-- A gather `σ` of `d` entries and one more, each of the `d` read `K` times: the sum over the gather of `w` is `K`
    times the sum of the `d` entries' when the extra one's `w` is zero. -/
theorem sum_gather {od d K : ℕ} (σ : Fin od → Fin (d + 1))
    (hK : ∀ j : Fin d, (Finset.univ.filter fun i => σ i = Fin.castAdd 1 j).card = K) (w : Fin (d + 1) → ℝ)
    (hw : w (Fin.natAdd d 0) = 0) : ∑ i, w (σ i) = K * ∑ j : Fin d, w (Fin.castAdd 1 j) := by
  rw [← Finset.sum_fiberwise' Finset.univ σ w, Fin.sum_univ_add]
  simp [Finset.sum_const, hK, hw, Finset.mul_sum]

/-- Each of the `d` entries read `K` times by a gather of `od` entries: `K d ≤ od`. -/
theorem card_gather {od d K : ℕ} (σ : Fin od → Fin (d + 1))
    (hK : ∀ j : Fin d, (Finset.univ.filter fun i => σ i = Fin.castAdd 1 j).card = K) : K * d ≤ od := by
  have h := Finset.card_eq_sum_card_fiberwise (s := Finset.univ) (t := Finset.univ) (f := σ)
    fun _ _ => Finset.mem_univ _
  rw [Finset.card_univ, Fintype.card_fin, Fin.sum_univ_add] at h
  simp only [hK, Finset.sum_const, Finset.card_univ, Fintype.card_fin, smul_eq_mul] at h
  rw [h, mul_comm]
  exact Nat.le_add_right _ _

/-- **`spatial_transform` at step t**, executed as constant padding and nearest resizing (`Ops.reindex` of the input
    with the pad constant appended, every input entry copied `K` times, the copies a fraction `ρ > 0` of the output)
    at init and at step t: the padded entries do not change, so the change's moment is exactly `K d / od ∈ [ρ, 1]`
    times the input's; channels the input's (`change 0`), constants `(hi_Δ, ρ lo_Δ, N0_Δ)`. -/
theorem spatial_stepKindSound (pre : Precond Ω) (ρ : ℝ) :
    StepKindSound "spatial_transform" (Pre.spatialStep pre ρ) := by
  rintro A r hr asm S d n μ U ins od hkind ⟨j, t, rfl, ⟨hs, hpre, hex⟩, hexT, hκΔ, hneeds, hpos⟩ - -
    cs c hcs hm hc
  obtain ⟨c0, f, ch, κ, rfl, h0, hd0, hord0, he, hfr, hkΔ, rfl⟩ := stepCertify_one hcs hm hc
  have hinit := step_init (hs A r hr asm S n.toNode μ _ od hkind hpre) h0 hfr he
  obtain ⟨dd, hdd, cst, σ, K, hK, hρ, hod, hexec⟩ := hex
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
    rw [sum_gather (σ N) (hK N) (fun y => |Ops.concat2 (fun t' : Fin (t.dim N) => t.vt N ω t') (fun _ => cst N) y -
      Ops.concat2 (fun t' : Fin (t.dim N) => t.v0 N ω t') (fun _ => cst N) y| ^ k)
      (by simp [Ops.concat2, zero_pow hk.ne'])]
    simp only [Ops.concat2, Fin.addCases_left]
    rw [← Finset.sum_range fun i => |t.vt N ω i - t.v0 N ω i| ^ k]
    rcases Nat.eq_zero_or_pos (t.dim N) with h0 | h0
    · simp [h0]
    · field_simp
  have hst := stated_sub (st := n.stated) (List.subset_append_right c0.1.stated c0.2.stated)
  refine dconc_one hd0 (fun h => (hord0 h).trans hneeds) (changed_map _ hch) hpos hst le_rfl
    (fun h l hl => ?_) (fun N ω h => by rw [hdm _ hpos, h, mul_zero]) fun hord => ?_
  · obtain ⟨l0, hl0, rfl⟩ := Option.map_eq_some_iff.mp (lo_of_ite hl)
    exact mul_pos hρ (h l0 hl0)
  refine dconc_mul (fun N => (K N * t.dim N / od N : ℝ)) (fun _ => 1) 1 ρ hd0 hord.symm hst le_rfl
    (one_mul _).symm (fun l hl => lo_map l (lo_of_ite hl)) (fun _ => hρ) (hdm _ (hord ▸ hpos))
    (fun N hN => ?_) fun N hN _ => ?_
  · rw [chanSum_shift id 0 (fun e => by simp) hord.symm hch (by linarith)]
    simp
  · obtain ⟨hod0, hρN⟩ := hod N hN
    have hpos' : (0 : ℝ) < od N := Nat.cast_pos.mpr hod0
    have hKd : (K N * t.dim N : ℝ) ≤ od N := by exact_mod_cast card_gather (σ N) (hK N)
    refine ⟨by positivity, by rw [mul_one, div_le_one hpos']; exact hKd, fun _ => ?_⟩
    rw [mul_one, le_div_iff₀ hpos']
    exact hρN

/-! ### keymask -/

/-- The entries an injection reads sum to at most all the entries (nonnegative terms). -/
theorem sum_inj_le {m d : ℕ} (ι : Fin m → Fin d) (hι : Function.Injective ι) (w : Fin d → ℝ)
    (hw : ∀ j, 0 ≤ w j) :
    ∑ i, w (ι i) ≤ ∑ j, w j := by
  rw [← Finset.sum_image fun a _ b _ h => hι h]
  exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) fun j _ _ => hw j

/-- **`keymask` at step t**, its visible set the same at init and at step t (`Ops.reindex` by an injection of the
    `od` visible scores into the `d`, `d ≤ a od`; the masked −inf entries are not real entries): the visible change's
    moment is at most `d/od ≤ a` times the input's, so upper only, `a hi_Δ` at the rule's channels
    (`KEYMASK_RESTRICTION` of the change). No lower constant: the change can sit on the masked entries. -/
theorem keymask_stepKindSound (pre : Precond Ω) (a : ℝ) : StepKindSound "keymask" (Pre.keymaskStep pre a) := by
  rintro A r hr asm S d n μ U ins od hkind ⟨⟨j, t, rfl, ⟨hs, hpre, hex⟩, hexT, hκΔ, hneeds, hpos⟩, hmeas⟩ - -
    cs c hcs hm hc
  obtain ⟨c0, f, ch, κ, rfl, h0, hd0, hord0, he, hfr, hkΔ, rfl⟩ := stepCertify_one hcs hm hc
  have hinit := step_init (hs A r hr asm S n.toNode μ _ od hkind hpre) h0 hfr he
  obtain ⟨dd, hdd, ι, hι, hod, hexec⟩ := hex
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

/-- **`rope` at step t**, executed as `Ops.rope` of blocks at fixed positions at init and at step t, order `k ≥ 2`:
    the change is rotated too (linearity), each pair keeping its squared norm, so its k-th moment is within
    `[2^(1 − k/2), 2^(k/2 − 1)]` times the input's (exact at `k = 2`): constants `(2^(k/2−1) hi_Δ, 2^(1−k/2) lo_Δ,
    N0_Δ)` at the rule's channels (`ROPE_ROTATION` of the change). -/
theorem rope_stepKindSound (pre : Precond Ω) : StepKindSound "rope" (Pre.ropeStep pre) := by
  rintro A r hr asm S d n μ U ins od hkind
    ⟨⟨j, ⟨td, t0, tt⟩, rfl, ⟨hs, hpre, hex⟩, hexT, hκΔ, hneeds, hpos⟩, hk2, hmeas⟩ - - cs c hcs hm hc
  obtain ⟨c0, f, ch, κ, rfl, h0, hd0, hord0, he, hfr, hkΔ, rfl⟩ := stepCertify_one hcs hm hc
  have hinit := step_init (hs A r hr asm S n.toNode μ _ od hkind hpre) h0 hfr he
  obtain ⟨P, h, pos, base, hdd, rfl, hexec⟩ := hex
  cases hdd
  have hch := claimX_chans rfl (by rw [hkind]; exact ⟨_, rfl, rfl⟩) he
  refine ⟨by simpa using hinit, ?_⟩
  rw [hκΔ] at hkΔ
  cases hkΔ
  set t' : Tensor Ω :=
    ⟨fun N => P N * (h N + h N), fun N ω => n.exec N ω [t0 N ω], fun N ω => n.execT U N ω [tt N ω]⟩
  set blk : ∀ N, Ω → Fin (P N) → Fin (h N + h N) → ℝ := fun N ω p c =>
    tt N ω (finProdFinEquiv (p, c)) - t0 N ω (finProdFinEquiv (p, c))
  have hform : ∀ k N ω, dmom k t' N ω = (∑ q : Fin (P N) × Fin (h N + h N),
      |Ops.rope base (pos N q.1) (h N) (blk N ω q.1) q.2| ^ k) / (P N * (h N + h N) : ℕ) := fun k N ω => by
    simp only [t', dmom, hexT, hexec, List.headD_cons]
    rw [Finset.sum_range]
    simp only [Fin.is_lt, dite_true, Fin.eta, rope_sub]
    exact congrArg (· / _) (finProdFinEquiv.symm.sum_comp
      fun q => |Ops.rope base (pos N q.1) (h N) (blk N ω q.1) q.2| ^ k)
  have hin : ∀ k N ω, dmom k ⟨fun N => P N * (h N + h N), t0, tt⟩ N ω =
      (∑ q : Fin (P N) × Fin (h N + h N), |blk N ω q.1 q.2| ^ k) / (P N * (h N + h N) : ℕ) := fun k N ω => by
    simp only [dmom]
    rw [Finset.sum_range]
    exact congrArg (· / _) (finProdFinEquiv.sum_comp fun i => |tt N ω i - t0 N ω i| ^ k).symm
  have hpair : ∀ k : ℕ, 2 ≤ k → ∀ N ω,
      ∑ q : Fin (P N) × Fin (h N + h N), |Ops.rope base (pos N q.1) (h N) (blk N ω q.1) q.2| ^ k ≤
        2 ^ ((k : ℝ) / 2 - 1) * ∑ q : Fin (P N) × Fin (h N + h N), |blk N ω q.1 q.2| ^ k ∧
      ∑ q : Fin (P N) × Fin (h N + h N), |blk N ω q.1 q.2| ^ k ≤
        2 ^ ((k : ℝ) / 2 - 1) * ∑ q : Fin (P N) × Fin (h N + h N),
          |Ops.rope base (pos N q.1) (h N) (blk N ω q.1) q.2| ^ k := fun k hk N ω => by
    simp only [Fintype.sum_prod_type]
    rw [Finset.mul_sum, Finset.mul_sum]
    exact ⟨Finset.sum_le_sum fun p _ => (rope_pow_sum base _ _ hk _).1,
      Finset.sum_le_sum fun p _ => (rope_pow_sum base _ _ hk _).2⟩
  have hup : ∀ k : ℕ, 2 ≤ k → ∀ N ω,
      dmom k t' N ω ≤ 2 ^ ((k : ℝ) / 2 - 1) * dmom k ⟨fun N => P N * (h N + h N), t0, tt⟩ N ω :=
    fun k hk N ω => by
      rw [hform, hin, ← mul_div_assoc]
      exact div_le_div_of_nonneg_right (hpair k hk N ω).1 (Nat.cast_nonneg _)
  have hdown : ∀ k : ℕ, 2 ≤ k → ∀ N ω,
      2 ^ (1 - (k : ℝ) / 2) * dmom k ⟨fun N => P N * (h N + h N), t0, tt⟩ N ω ≤ dmom k t' N ω :=
    fun k hk N ω => by
      rw [hform, hin, ← mul_div_assoc]
      refine div_le_div_of_nonneg_right ?_ (Nat.cast_nonneg _)
      calc _ ≤ 2 ^ (1 - (k : ℝ) / 2) * (2 ^ ((k : ℝ) / 2 - 1) * ∑ q : Fin (P N) × Fin (h N + h N),
            |Ops.rope base (pos N q.1) (h N) (blk N ω q.1) q.2| ^ k) :=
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
    obtain ⟨e', f', α, β, hc⟩ := rope_coord_form base (pos N q.1) (h N) q.2
    simp_rw [hc]
    have hm : ∀ c, Measurable fun ω => blk N ω q.1 c := fun c =>
      (measurable_pi_apply (finProdFinEquiv (q.1, c))).comp (hΔ N)
    exact (continuous_abs.measurable.comp (((hm e').const_mul α).add ((hm f').const_mul β))).pow_const _
  · rw [chanSum_shift _ 0 (fun e => by simp) hord.symm hch (by linarith)]
    simp

/-! ### concat (two parts) -/

section rule

variable {op : OpInfo} {p : Option ParamScales} {ctx : Ctx}

theorem concat_delta (hk : op.kind = "concat") {sa sb : Exp} (hs : op.inputSizes = [sa, sb])
    (hT : sa.max sb = sa ∨ sa.max sb = sb) (xs : List Exp) (a b : Option Exp) (q : Option ParamScales) (c : Ctx) :
    delta op xs [a, b] q c = pure ((a.map (concatTerm · sa (sa.max sb))).toList ++
      (b.map (concatTerm · sb (sa.max sb))).toList) := by
  funext st
  rcases a with _ | a <;> rcases b with _ | b <;>
    simp [delta, hk, hs, hT, RuleSet.runDelta, eval, nth, need, evalArgs, claimTerms, List.range', maxList,
      combinations, Claim.present, Claim.exponent, Claim.termValue, Claims.CONCAT_FORWARD, dominantInputSize, maxOf,
      Env.itemRead, Env.var, Env.currentItem, concatTerm] <;> norm_num

theorem concat_deltaChannels (hk : op.kind = "concat") {sa sb : Exp} (hs : op.inputSizes = [sa, sb])
    (hT : sa.max sb = sa ∨ sa.max sb = sb) (xs : List Exp) (a1 b1 a2 b2 a3 b3 a4 b4 : Option Exp) :
    (deltaChannels op xs [a1, b1] [a2, b2] [a3, b3] [a4, b4] p ctx).run {} =
      .ok ((((a1.map (concatTerm · sa (sa.max sb))).toList ++ (b1.map (concatTerm · sb (sa.max sb))).toList),
        ((a2.map (concatTerm · sa (sa.max sb))).toList ++ (b2.map (concatTerm · sb (sa.max sb))).toList),
        ((a3.map (concatTerm · sa (sa.max sb))).toList ++ (b3.map (concatTerm · sb (sa.max sb))).toList),
        ((a4.map (concatTerm · sa (sa.max sb))).toList ++ (b4.map (concatTerm · sb (sa.max sb))).toList)), {}) := by
  simp [deltaChannels, concat_delta hk hs hT]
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
    (h0 : List.Forall₂ (fun t c => StepConc A r asm S μ t.2 (.ok c)) ins cs) (hfr : n.fresh (cs.map (·.1)) = true)
    (he : n.rule.rule (cs.map StepCert.val) = some (f, ch)) :
    ConcF A r asm S μ od (fun N ω => n.exec N ω (ins.map (·.2.v0 N ω)))
      (Cert.of f (n.κ (cs.map (·.1))) (n.stated ++ cs.flatMap fun c => c.1.stated ++ c.2.stated).eraseDups
        (n.law (cs.map (·.1))) (n.deps (cs.map (·.1)))) := by
  have hz : List.Forall₂ (fun t c => ConcF A r asm S μ t.1 t.2 c) ((ins.map (·.2.dim)).zip (ins.map (·.2.v0)))
      (cs.map (·.1)) := by
    clear hloc hfr he
    induction h0 with
    | nil => exact .nil
    | cons h _ ih => exact .cons h.1 ih
  have hf : (forwardNode n.op.op n.op.inputs n.op.p n.op.ctx).rule ((cs.map (·.1)).map (·.exp)) = some f := by
    simpa [StepCert.val, List.map_map, Function.comp_def] using (changeNode_some he).1
  have h := hloc _ (Cert.of f (n.κ (cs.map (·.1))) (n.stated ++ (cs.map (·.1)).flatMap (·.stated)).eraseDups
    (n.law (cs.map (·.1))) (n.deps (cs.map (·.1)))) hz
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

/-- **Two-part `concat` at step t**, executed as `Ops.concat2` at init and at step t: exactly
    `dmom_k(Δ) = (m_a dmom_k(Δ_a) + m_b dmom_k(Δ_b)) / (m_a + m_b)`; part `i`'s share is `[c_i/C_t, C_i/c_t]
    N^(s_i − t)` and the rule (`CONCAT_FORWARD` of the change) scales its channels by `N^(k (s_i − t)/2)`, the same
    when `k = 2` or `s_i = t` (the precondition). Upper `(Ca hi_a⁺ + Cb hi_b⁺)/ct` (each channel's max dominates
    either part's term); lower `ca lo_a / Ct` when only `a` changes (the output's channels are `a`'s, shifted), and
    symmetrically; none when both change. -/
theorem concat_stepKindSound (pre : Precond Ω) (C : Pre.ConcatConsts) :
    StepKindSound "concat" (Pre.concatStep pre C) := by
  rintro A r hr asm S d n μ U ins od hkind ⟨ja, ta, jb, tb, sa, sb, rfl, ⟨hs, hpre, hex⟩, hsz, hT, hoa, hob, hca,
    hcb, hct, hC, hexT, hκΔ, hneeds, hpos⟩ - - cs c hcs hm hc
  obtain ⟨a, b, rfl, h0a, h0b⟩ : ∃ a b, cs = [a, b] ∧ StepConc A r asm S μ ta (.ok a) ∧
      StepConc A r asm S μ tb (.ok b) := by
    cases hcs with
    | cons h1 h2 => cases h2 with
      | cons h3 h4 => cases h4; exact ⟨_, _, rfl, h1, h3⟩
  have hord := order_of_missing hm
  obtain ⟨f, ch, κ, he, hfr, hk, rfl⟩ := stepCertify_eq hc
  have hinit := step_init_list (ins := [(ja, ta), (jb, tb)]) (hs A r hr asm S n.toNode μ _ od hkind hpre) hcs hfr he
  obtain ⟨ma, mb, hdd, rfl, hexec⟩ := hex
  simp only [List.cons.injEq, and_true] at hdd
  obtain ⟨rfl, rfl⟩ := hdd
  obtain ⟨-, tS, tL, tP, tG, de, hdc, rfl⟩ := changeNode_some he
  simp only [List.map_cons, List.map_nil, StepCert.val] at hdc
  rw [concat_deltaChannels hkind hsz hT] at hdc
  simp only [Except.ok.injEq, Prod.mk.injEq] at hdc
  obtain ⟨⟨rfl, rfl, rfl, rfl⟩, -⟩ := hdc
  rw [hκΔ] at hk
  cases hk
  refine ⟨by simpa using hinit, fun hasm => ?_⟩
  set k := n.order
  set T := sa.max sb
  set t' : Tensor Ω := ⟨fun N => ta.dim N + tb.dim N,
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
    simp only [t', dmom, hexT, hexec, List.map_cons, List.map_nil]
    rw [Finset.sum_range (n := ta.dim N + tb.dim N)]
    simp only [Fin.is_lt, dite_true, Fin.eta, Fin.sum_univ_add, Ops.concat2, Fin.addCases_left,
      Fin.addCases_right, List.getD_cons_zero, List.getD_cons_succ]
    rw [← Finset.sum_range fun i => |ta.vt N ω i - ta.v0 N ω i| ^ k,
      ← Finset.sum_range fun i => |tb.vt N ω i - tb.v0 N ω i| ^ k, div_mul_eq_mul_div, div_mul_eq_mul_div,
      mul_sum_div, mul_sum_div, ← add_div]
    push_cast
    rfl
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
  -- the size constants' signs
  obtain ⟨hca1, hCa1, hcb1, hCb1, hct1, hCt1⟩ := hC _ (le_max_left 1 C.N0) (le_max_right _ _)
  have hN1 : (0 : ℝ) < max 1 C.N0 := lt_of_lt_of_le one_pos (le_max_left _ _)
  have hCa : 0 ≤ C.Ca := nonneg_of_mul_nonneg_left
    ((mul_nonneg hca.le (Real.rpow_nonneg hN1.le _)).trans (hca1.trans hCa1)) (Real.rpow_pos_of_pos hN1 _)
  have hCb : 0 ≤ C.Cb := nonneg_of_mul_nonneg_left
    ((mul_nonneg hcb.le (Real.rpow_nonneg hN1.le _)).trans (hcb1.trans hCb1)) (Real.rpow_pos_of_pos hN1 _)
  have hCt : 0 < C.Ct := pos_of_mul_pos_left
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
  have hNC : C.N0 ≤ N := (le_max_right _ _).trans hN'
  have hNp : 0 < N := by linarith
  obtain ⟨hma, hMa, hmb, hMb, hmt, hMt⟩ := hC N hN hNC
  have hsa := share_bounds hma hMa hmt hMt hca.le hct (Real.rpow_pos_of_pos hNp _) (Real.rpow_pos_of_pos hNp _)
  have hsb : (tb.dim N : ℝ) / (ta.dim N + tb.dim N) ≤ C.Cb / C.ct * (N ^ val A r sb / N ^ val A r T) ∧
      C.cb / C.Ct * (N ^ val A r sb / N ^ val A r T) ≤ (tb.dim N : ℝ) / (ta.dim N + tb.dim N) :=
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
        C.Ca * max a.2.hi 0 / C.ct * SO N :=
      calc _ ≤ C.Ca / C.ct * (N ^ val A r sa / N ^ val A r T) * (max a.2.hi 0 * chanSum A r { a.2 with order := k } N) :=
            mul_le_mul hsa.1 (hua.trans (mul_le_mul_of_nonneg_right (le_max_left _ _) hSa0)) hEa0
              (mul_nonneg (div_nonneg hCa hct.le) (hFpos sa N hN))
        _ = C.Ca * max a.2.hi 0 / C.ct * (N ^ val A r sa / N ^ val A r T * chanSum A r { a.2 with order := k } N) := by
            ring
        _ ≤ _ := mul_le_mul_of_nonneg_left (hSa N hN) (div_nonneg (mul_nonneg hCa (le_max_right _ _)) hct.le)
    have hpb : (tb.dim N : ℝ) / (ta.dim N + tb.dim N) * ∫ ω, dmom k tb N ω ∂μ ≤
        C.Cb * max b.2.hi 0 / C.ct * SO N :=
      calc _ ≤ C.Cb / C.ct * (N ^ val A r sb / N ^ val A r T) * (max b.2.hi 0 * chanSum A r { b.2 with order := k } N) :=
            mul_le_mul hsb.1 (hub.trans (mul_le_mul_of_nonneg_right (le_max_left _ _) hSb0)) hEb0
              (mul_nonneg (div_nonneg hCb hct.le) (hFpos sb N hN))
        _ = C.Cb * max b.2.hi 0 / C.ct * (N ^ val A r sb / N ^ val A r T * chanSum A r { b.2 with order := k } N) := by
            ring
        _ ≤ _ := mul_le_mul_of_nonneg_left (hSb N hN) (div_nonneg (mul_nonneg hCb (le_max_right _ _)) hct.le)
    calc _ ≤ C.Ca * max a.2.hi 0 / C.ct * SO N + C.Cb * max b.2.hi 0 / C.ct * SO N := add_le_add hpa hpb
      _ = _ := by ring
  have hwa : ∀ x : ℝ, 0 ≤ x → 0 ≤ (tb.dim N : ℝ) / (ta.dim N + tb.dim N) * x := fun x hx => by positivity
  have hwb : ∀ x : ℝ, 0 ≤ x → 0 ≤ (ta.dim N : ℝ) / (ta.dim N + tb.dim N) * x := fun x hx => by positivity
  split_ifs at hl with h1 h2 h3
  · obtain ⟨la, hla', rfl⟩ := Option.map_eq_some_iff.mp hl
    rw [hSa_eq (by simpa using h2) N hN]
    calc C.ca / C.Ct * la * (N ^ val A r sa / N ^ val A r T * chanSum A r { a.2 with order := k } N) =
          C.ca / C.Ct * (N ^ val A r sa / N ^ val A r T) * (la * chanSum A r { a.2 with order := k } N) := by ring
      _ ≤ _ := mul_le_mul hsa.2 (hla la hla') (mul_nonneg (loa la hla').le hSa0) (by positivity)
      _ ≤ _ := le_add_of_nonneg_right (hwa _ hEb0)
  · obtain ⟨lb, hlb', rfl⟩ := Option.map_eq_some_iff.mp hl
    rw [hSb_eq (by simpa using h3) N hN]
    calc C.cb / C.Ct * lb * (N ^ val A r sb / N ^ val A r T * chanSum A r { b.2 with order := k } N) =
          C.cb / C.Ct * (N ^ val A r sb / N ^ val A r T) * (lb * chanSum A r { b.2 with order := k } N) := by ring
      _ ≤ _ := mul_le_mul hsb.2 (hlb lb hlb') (mul_nonneg (lob lb hlb').le hSb0) (by positivity)
      _ ≤ _ := le_add_of_nonneg_left (hwb _ hEa0)

/-! ### Non-vacuity -/

/-- The init local soundness as a precondition, sound for every kind: the witnesses' `pre`. -/
def localPre : Precond Ω := fun A r asm S n μ ins od => n.LocalSound A r asm S μ ins od

theorem localPre_sound (k : String) : KindSound k (localPre (Ω := Ω)) := fun _ _ _ _ _ _ _ _ _ _ h => h

/-- A node whose output is zero on the inputs, with constants `(0, none, 0)` and no law, is locally sound. -/
theorem localSound_zeroOut {n : Node Ω} {μ : Measure Ω} {ins : Inputs Ω} {od : ℝ → ℕ}
    (hκ : n.κ = fun _ => (0, none, 0)) (hlaw : n.law = fun _ => {})
    (hz : ∀ N ω, n.exec N ω (ins.vals.map (· N ω)) = fun _ => 0) : n.LocalSound A r asm S μ ins od := by
  intro cs c _ hc
  unfold Node.certify at hc
  split at hc
  · obtain ⟨e, -, rfl⟩ := Option.map_eq_some_iff.mp hc
    rw [show (fun N ω => n.exec N ω (ins.vals.map (· N ω))) = fun N (_ : Ω) (_ : ℕ) => (0 : ℝ) from
      funext fun N => funext (hz N)]
    refine ⟨fun _ => ⟨fun N _ => by simp [ms], fun l h => by simp [Cert.of, hκ] at h, fun N _ _ => ?_⟩,
      fun _ => ⟨by simpa [Cert.of, hlaw] using lawHolds_unknown μ od _ _ _, ?_, fun _ _ => measurable_const⟩⟩
    · exact ⟨by simp [ems, ms, Cert.of, hκ], fun l h => by simp [Cert.of, hκ] at h⟩
    · cases hd : n.deps cs with
      | none => simp [Cert.of, DepsHold]
      | some D => simpa [Cert.of, hd] using depsHold_const S od D fun _ _ => 0
  · simp at hc

/-- The witness input of two entries: `0` at init and `1` at step t. -/
abbrev pairStep : Tensor Ω := ⟨fun _ => 2, fun _ _ _ => 0, fun _ _ _ => 1⟩

theorem pairStep_conc (A : Finset String) (r : String → ℝ) (asm : String → Prop)
    (S : String → ℝ → MeasurableSpace Ω) (μ : Measure Ω) [IsProbabilityMeasure μ] :
    StepConc A r asm S μ pairStep (.ok unitStepCert) := by
  refine ⟨⟨fun _ => ⟨fun _ _ => by simp [ms], ⟨fun _ h => by simp [unitStepCert] at h,
    fun N _ _ => ⟨by simp [ems, ms, unitStepCert], fun _ h => by simp [unitStepCert] at h⟩⟩⟩,
    fun _ => ⟨lawHolds_unknown _ _ _ _ _, depsHold_const S _ [] fun _ _ => 0,
      fun _ _ => measurable_const (a := fun _ => (0 : ℝ))⟩⟩,
    fun _ => ⟨fun N _ _ => ?_, fun l h => ?_, fun N _ _ => ?_⟩⟩
  · rw [show dmom unitStepCert.2.order pairStep N = fun _ : Ω => (1 : ℝ) from funext fun _ => by
      simp [dmom, unitStepCert]]
    exact integrable_const _
  · simp only [unitStepCert, Option.some.injEq] at h
    simp [← h]
  · simp [dmom, unitStepCert, chanSum]

/-- `expandStep` holds (two copies of one entry), with a changed input and a certificate. -/
theorem expand_step_witness (A : Finset String) (r : String → ℝ) (asm : String → Prop)
    (S : String → ℝ → MeasurableSpace Ω) (μ : Measure Ω) [IsProbabilityMeasure μ] (d : UpdateDecl)
    (U : Update Ω) :
    ∃ (n : StepNode Ω) (t : Tensor Ω) (c0 : StepCert), n.op.op.kind = "expand" ∧
      Pre.expandStep localPre A r asm S d n μ U [(0, t)] (fun N => t.dim N * 2) ∧ c0.2.changed ∧
      StepConc A r asm S μ t (.ok c0) ∧ n.missing d [c0] = none ∧ (n.certify d [c0]).isSome := by
  let ex : ℝ → Ω → List (ℕ → ℝ) → ℕ → ℝ := fun _ _ xs i => if h : i < 1 * 2 then
    Ops.expandCopies 2 (fun j : Fin 1 => (xs.headD fun _ => 0) j) (finProdFinEquiv.symm ⟨i, h⟩).1
      (finProdFinEquiv.symm ⟨i, h⟩).2 else 0
  refine ⟨{
      op := ⟨{ kind := "expand" }, [0], none, {}⟩
      exec := ex
      κ := fun _ => (0, none, 0)
      law := fun _ => {}
      execT := fun _ => ex
      order := 2
      needs := 2
      κΔ := Pre.passκΔ }, unitStep, unitStepCert, rfl,
    ⟨0, unitStep, rfl, ⟨localPre_sound _, localSound_zeroOut rfl rfl fun N ω => funext fun i => ?_,
      _, fun _ => 2, rfl, fun _ => two_pos, rfl, rfl⟩, rfl, rfl, rfl, two_pos⟩, rfl, unitStep_conc A r asm S μ,
    ?_, ?_⟩
  · simp [ex, Ops.expandCopies]
  · simp [StepNode.missing, StepNode.live, unitStepCert, DCert.changed]
  · simp only [StepNode.certify]
    exact (by decide : ((changeNode { kind := "expand" } [0] none {}).rule [unitStepCert.val]).isSome)

/-- `zeroStep` holds, with a changed input and a certificate. -/
theorem zero_step_witness (A : Finset String) (r : String → ℝ) (asm : String → Prop)
    (S : String → ℝ → MeasurableSpace Ω) (μ : Measure Ω) [IsProbabilityMeasure μ] (d : UpdateDecl)
    (U : Update Ω) :
    ∃ (n : StepNode Ω) (t : Tensor Ω) (c0 : StepCert), n.op.op.kind = "zero" ∧
      Pre.zeroStep localPre A r asm S d n μ U [(0, t)] t.dim ∧ c0.2.changed ∧
      StepConc A r asm S μ t (.ok c0) ∧ n.missing d [c0] = none ∧ (n.certify d [c0]).isSome := by
  refine ⟨{
      op := ⟨{ kind := "zero" }, [0], none, {}⟩
      exec := fun _ _ _ _ => 0
      κ := fun _ => (0, none, 0)
      law := fun _ => {}
      execT := fun _ _ _ _ _ => 0
      order := 2
      needs := 2
      κΔ := Pre.zeroκΔ }, unitStep, unitStepCert, rfl,
    ⟨0, unitStep, rfl, ⟨localPre_sound _, localSound_zeroOut rfl rfl fun _ _ => rfl, rfl⟩, rfl, rfl, rfl, two_pos⟩,
    rfl, unitStep_conc A r asm S μ, ?_, ?_⟩
  · simp [StepNode.missing, StepNode.live, unitStepCert, DCert.changed]
  · simp only [StepNode.certify]
    exact (by decide : ((changeNode { kind := "zero" } [0] none {}).rule [unitStepCert.val]).isSome)

/-- `spatialStep` holds (one entry padded by one zero, `ρ = 1/2`), with a changed input and a certificate. -/
theorem spatial_step_witness (A : Finset String) (r : String → ℝ) (asm : String → Prop)
    (S : String → ℝ → MeasurableSpace Ω) (μ : Measure Ω) [IsProbabilityMeasure μ] (d : UpdateDecl)
    (U : Update Ω) :
    ∃ (n : StepNode Ω) (t : Tensor Ω) (c0 : StepCert), n.op.op.kind = "spatial_transform" ∧
      Pre.spatialStep localPre (1 / 2) A r asm S d n μ U [(0, t)] (fun _ => 2) ∧ c0.2.changed ∧
      StepConc A r asm S μ t (.ok c0) ∧ n.missing d [c0] = none ∧ (n.certify d [c0]).isSome := by
  let ex : ℝ → Ω → List (ℕ → ℝ) → ℕ → ℝ := fun _ _ xs i => if h : i < 2 then
    Ops.reindex (fun y : Fin 2 => (y : Fin (1 + 1)))
      (Ops.concat2 (fun t : Fin 1 => (xs.headD fun _ => 0) t) fun _ : Fin 1 => 0) ⟨i, h⟩ else 0
  refine ⟨{
      op := ⟨{ kind := "spatial_transform" }, [0], none, {}⟩
      exec := ex
      κ := fun _ => (0, none, 0)
      law := fun _ => {}
      execT := fun _ => ex
      order := 2
      needs := 2
      κΔ := Pre.spatialκΔ (1 / 2) }, unitStep, unitStepCert, rfl,
    ⟨0, unitStep, rfl, ⟨localPre_sound _, localSound_zeroOut rfl rfl fun N ω => funext fun i => ?_,
      _, rfl, fun _ => 0, fun _ y => y, fun _ => 1, fun _ j => ?_, by norm_num, fun _ _ => ⟨two_pos, by norm_num⟩,
      rfl⟩, rfl, rfl, rfl, two_pos⟩, rfl, unitStep_conc A r asm S μ, ?_, ?_⟩
  · simp only [ex]
    split_ifs with h
    · simp only [Ops.reindex, List.map_cons, List.map_nil, List.headD_cons]
      exact Fin.addCases (motive := fun y => Ops.concat2 (fun _ : Fin 1 => (0 : ℝ)) (fun _ : Fin 1 => 0) y = 0)
        (fun j => by unfold Ops.concat2; rw [Fin.addCases_left]) (fun j => by unfold Ops.concat2; rw [Fin.addCases_right]) _
    · rfl
  · fin_cases j
    rfl
  · simp [StepNode.missing, StepNode.live, unitStepCert, DCert.changed]
  · simp only [StepNode.certify]
    exact (by decide : ((changeNode { kind := "spatial_transform" } [0] none {}).rule [unitStepCert.val]).isSome)

/-- `keymaskStep` holds (one visible entry of one, `a = 1`), with a changed input and a certificate. -/
theorem keymask_step_witness (A : Finset String) (r : String → ℝ) (asm : String → Prop)
    (S : String → ℝ → MeasurableSpace Ω) (μ : Measure Ω) [IsProbabilityMeasure μ] (d : UpdateDecl)
    (U : Update Ω) :
    ∃ (n : StepNode Ω) (t : Tensor Ω) (c0 : StepCert), n.op.op.kind = "keymask" ∧
      Pre.keymaskStep localPre 1 A r asm S d n μ U [(0, t)] t.dim ∧ c0.2.changed ∧
      StepConc A r asm S μ t (.ok c0) ∧ n.missing d [c0] = none ∧ (n.certify d [c0]).isSome := by
  let ex : ℝ → Ω → List (ℕ → ℝ) → ℕ → ℝ := fun _ _ xs i => if h : i < 1 then
    Ops.reindex (fun y : Fin 1 => y) (fun t : Fin 1 => (xs.headD fun _ => 0) t) ⟨i, h⟩ else 0
  refine ⟨{
      op := ⟨{ kind := "keymask" }, [0], none, {}⟩
      exec := ex
      κ := fun _ => (0, none, 0)
      law := fun _ => {}
      execT := fun _ => ex
      order := 2
      needs := 2
      κΔ := Pre.keymaskκΔ 1 }, unitStep, unitStepCert, rfl,
    ⟨⟨0, unitStep, rfl, ⟨localPre_sound _, localSound_zeroOut rfl rfl fun N ω => funext fun i => ?_,
      _, rfl, fun _ y => y, fun _ => Function.injective_id, fun _ _ => ⟨one_pos, by norm_num⟩, rfl⟩,
      rfl, rfl, rfl, two_pos⟩, fun x hx N => by
        rcases List.mem_singleton.mp hx with rfl
        exact measurable_pi_iff.mpr fun _ => (measurable_const : Measurable fun _ : Ω => (1 - 0 : ℝ))⟩,
    rfl, unitStep_conc A r asm S μ, ?_, ?_⟩
  · by_cases h : i < 1 <;> simp [ex, Ops.reindex]
  · simp [StepNode.missing, StepNode.live, unitStepCert, DCert.changed]
  · simp only [StepNode.certify]
    exact (by decide : ((changeNode { kind := "keymask" } [0] none {}).rule [unitStepCert.val]).isSome)

/-- `ropeStep` holds (one pair at position 0), with a changed input and a certificate. -/
theorem rope_step_witness (A : Finset String) (r : String → ℝ) (asm : String → Prop)
    (S : String → ℝ → MeasurableSpace Ω) (μ : Measure Ω) [IsProbabilityMeasure μ] (d : UpdateDecl)
    (U : Update Ω) :
    ∃ (n : StepNode Ω) (t : Tensor Ω) (c0 : StepCert), n.op.op.kind = "rope" ∧
      Pre.ropeStep localPre A r asm S d n μ U [(0, t)] t.dim ∧ c0.2.changed ∧
      StepConc A r asm S μ t (.ok c0) ∧ n.missing d [c0] = none ∧ (n.certify d [c0]).isSome := by
  let ex : ℝ → Ω → List (ℕ → ℝ) → ℕ → ℝ := fun _ _ xs i => if hi : i < 1 * (1 + 1) then
    Ops.rope 10000 0 1 (fun c => (xs.headD fun _ => 0) (finProdFinEquiv ((finProdFinEquiv.symm ⟨i, hi⟩).1, c)))
      (finProdFinEquiv.symm ⟨i, hi⟩).2 else 0
  refine ⟨{
      op := ⟨{ kind := "rope" }, [0], none, {}⟩
      exec := ex
      κ := fun _ => (0, none, 0)
      law := fun _ => {}
      execT := fun _ => ex
      order := 2
      needs := 2
      κΔ := Pre.ropeκΔ }, pairStep, unitStepCert, rfl,
    ⟨⟨0, pairStep, rfl, ⟨localPre_sound _, localSound_zeroOut rfl rfl fun N ω => funext fun i => ?_,
      fun _ => 1, fun _ => 1, fun _ _ => 0, 10000, rfl, rfl, rfl⟩, rfl, rfl, rfl, two_pos⟩, le_rfl, fun x hx N => by
        rcases List.mem_singleton.mp hx with rfl
        exact measurable_pi_iff.mpr fun _ => (measurable_const : Measurable fun _ : Ω => (1 - 0 : ℝ))⟩,
    rfl, pairStep_conc A r asm S μ, ?_, ?_⟩
  · simp only [ex]
    split_ifs with h
    · simpa using (rope_sub 10000 0 1 (fun _ => 0) (fun _ => 0) (finProdFinEquiv.symm ⟨i, h⟩).2).symm
    · rfl
  · simp [StepNode.missing, StepNode.live, unitStepCert, DCert.changed]
  · simp only [StepNode.certify]
    exact (by decide : ((changeNode { kind := "rope" } [0] none {}).rule [unitStepCert.val]).isSome)

/-- `concatStep` holds (two parts of one entry, order 2, constants `(1, 1, 1, 1, 1, 2, 1)`), with both inputs changed
    and a certificate. -/
theorem concat_step_witness (A : Finset String) (r : String → ℝ) (asm : String → Prop)
    (S : String → ℝ → MeasurableSpace Ω) (μ : Measure Ω) [IsProbabilityMeasure μ] (d : UpdateDecl)
    (U : Update Ω) :
    ∃ (n : StepNode Ω) (t : Tensor Ω) (c0 : StepCert), n.op.op.kind = "concat" ∧
      Pre.concatStep localPre ⟨1, 1, 1, 1, 1, 2, 1⟩ A r asm S d n μ U [(0, t), (1, t)] (fun _ => 1 + 1) ∧
      c0.2.changed ∧ StepConc A r asm S μ t (.ok c0) ∧ n.missing d [c0, c0] = none ∧
      (n.certify d [c0, c0]).isSome := by
  let ex : ℝ → Ω → List (ℕ → ℝ) → ℕ → ℝ := fun _ _ xs i => if h : i < 1 + 1 then
    Ops.concat2 (fun j : Fin 1 => xs.getD 0 0 j) (fun j : Fin 1 => xs.getD 1 0 j) ⟨i, h⟩ else 0
  refine ⟨{
      op := ⟨{ kind := "concat", inputSizes := [one, one] }, [0, 1], none, {}⟩
      exec := ex
      κ := fun _ => (0, none, 0)
      law := fun _ => {}
      execT := fun _ => ex
      order := 2
      needs := 2
      κΔ := Pre.concatκΔ ⟨1, 1, 1, 1, 1, 2, 1⟩ }, unitStep, unitStepCert, rfl,
    ⟨0, unitStep, 1, unitStep, one, one, rfl, ⟨localPre_sound _,
      localSound_zeroOut rfl rfl fun N ω => funext fun i => ?_, _, _, rfl, rfl, rfl⟩, rfl, by decide, .inl rfl,
      .inl rfl, one_pos, one_pos, one_pos, fun N hN _ => ?_, rfl, rfl, rfl, two_pos⟩, rfl,
    unitStep_conc A r asm S μ, ?_, ?_⟩
  · simp only [ex]
    split_ifs with h
    · simp only [List.map_cons, List.map_nil, List.getD_cons_zero, List.getD_cons_succ]
      exact Fin.addCases (motive := fun y => Ops.concat2 (fun _ : Fin 1 => (0 : ℝ)) (fun _ : Fin 1 => 0) y = 0)
        (fun j => by unfold Ops.concat2; rw [Fin.addCases_left])
        (fun j => by unfold Ops.concat2; rw [Fin.addCases_right]) _
    · rfl
  · have h0 : Exp.max one one = one := by decide
    simp only [h0, val_one, Real.rpow_zero]
    norm_num
  · simp [StepNode.missing, StepNode.live, unitStepCert, DCert.changed]
  · have h : ((changeNode { kind := "concat", inputSizes := [one, one] } [0, 1] none {}).rule
        [unitStepCert.val, unitStepCert.val]).isSome := by
      simp [changeNode, StepCert.val, unitStepCert,
        concat_deltaChannels (op := { kind := "concat", inputSizes := [one, one] }) (p := none) (ctx := {})
        (sa := one) (sb := one) rfl rfl (.inl (by decide)),
        forward, forwardPrim, RuleSet.runForward, eval, evalArgs, claimTerms, List.range', maxList, combinations,
        Claim.present, Claim.exponent, Claim.termValue, Claims.CONCAT_FORWARD, dominantInputSize, maxOf,
        Env.itemRead, Env.currentItem, Gen.concatForward]
      all_goals decide
    obtain ⟨v, hv⟩ := Option.isSome_iff_exists.mp h
    simp only [StepNode.certify, StepNode.rule, Pre.concatκΔ, Node.fresh, FOp.fresh, List.map_cons, List.map_nil]
    rw [ite_eq_left_of_eq_true _ _ (eq_true (by simp [unitStepCert]))]
    simp [hv]

end TensorEngine.AbsInt
