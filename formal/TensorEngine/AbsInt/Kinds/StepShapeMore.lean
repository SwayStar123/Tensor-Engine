/- Local soundness at step t of expand, keymask, rope, spatial_transform, zero and concat under
   `Pre/StepShapeMore.lean`: the init part from the kind's init theorem, the change part from the generated change
   rule (expand, keymask, rope: a claim of the change `x ↦ x`; spatial_transform: `change 0`; zero: no channel;
   concat: `CONCAT_FORWARD` of each changed part) and the same executed op acting on the change. -/
import TensorEngine.AbsInt.Kinds.Concat
import TensorEngine.AbsInt.Kinds.ShapeInit
import TensorEngine.AbsInt.Pre.StepShapeMore
import TensorEngine.AbsInt.StepLocal
import TensorEngine.Proofs.RuleCheck.ChannelBridge

namespace TensorEngine.AbsInt

open Rules Exp MeasureTheory

variable {Ω : Type*} [MeasurableSpace Ω] {A : Finset String} {r : String → ℝ} {asm : String → Prop}
  {S : String → ℝ → MeasurableSpace Ω}

section rule

variable {op : OpInfo} {p : Option ParamScales} {ctx : Ctx}

theorem zero_deltaChannels (hk : op.kind = "zero") (xs : List Exp) (a b c e : Option Exp) :
    (deltaChannels op xs [a] [b] [c] [e] p ctx).run {} = .ok (([], [], [], []), {}) := by
  simp [deltaChannels, delta, hk, RuleSet.runDelta, eval]
  rfl

end rule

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
    (fun _ => by simp) (claimX_chans (by rw [hkind]; exact ⟨_, rfl, rfl⟩) (.claim rfl) he)⟩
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
    `K d / od ∈ [1 − πhi, 1 − πlo]`) at init and at step t: the pad entries do not change, so the change's
    moment is exactly `K d / od` times the input's; channels the input's (`change 0`), constants
    `(hi_Δ, (1 − πhi) lo_Δ, N0_Δ)`; the init part from `spatial_kindSound`. -/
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
  have hdm : ∀ k, 0 < k → ∀ N ω, dmom k t' N ω = (K N * t.dim N / od N : ℝ) * dmom k t N ω :=
      fun k hk N ω => by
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
    visible scores into the `d`, `d ≤ a od`, a fixed visible set; the masked −inf entries are no real entries)
    at init and at step t: the visible change's moment is at most `d/od ≤ a` times the input's, so upper only,
    `a hi_Δ` at the rule's channels (`KEYMASK_RESTRICTION` of the change). No lower constant: the change can sit on
    the masked entries. The init part from `keymask_kindSound`. -/
theorem keymask_stepKindSound (a : ℝ) : StepKindSound "keymask" (Pre.keymaskStep a (Ω := Ω)) := by
  rintro A r hr asm S d n μ U ins od hkind
      ⟨⟨j, t, rfl, hpre, hexT, hκΔ, hneeds, hpos⟩, hmeas⟩ - - cs c hcs hm hc
  obtain ⟨c0, f, ch, κ, rfl, h0, hd0, hord0, he, hfr, hkΔ, rfl⟩ := stepCertify_one hcs hm hc
  have hinit := step_init (keymask_kindSound a A r hr asm S n.toNode μ _ od hkind hpre)
    h0 (StepNode.missing_init hm) hfr he
  obtain ⟨dd, v, ι, hdd, -, -, -, hι, hod, hexec, -, -⟩ := hpre
  cases hdd
  have hch := claimX_chans (by rw [hkind]; exact ⟨_, rfl, rfl⟩) (.claim rfl) he
  refine ⟨by simpa using hinit, ?_⟩
  rw [hκΔ] at hkΔ
  cases hkΔ
  set t' : Tensor Ω := ⟨od, fun N ω => n.exec N ω ([(j, t)].map (·.2.v0 N ω)),
    fun N ω => n.execT U N ω ([(j, t)].map (·.2.vt N ω))⟩
  have hΔ := hmeas _ (List.mem_singleton_self _)
  have hform : ∀ k N ω, dmom k t' N ω = (∑ i, |t.vt N ω (ι N i) - t.v0 N ω (ι N i)| ^ k) / od N :=
      fun k N ω => by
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
      (continuous_abs.measurable.comp ((measurable_pi_apply (ι N i)).comp (hΔ N))).pow_const _)
          _).aestronglyMeasurable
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
theorem rope_pow_sum {h : ℕ} (freq : Fin h → ℝ) (scale : ℝ) (inverse : Bool) (t : ℕ) {k : ℕ} (hk : 2 ≤ k)
    (y : Fin (h + h) → ℝ) :
    ∑ c, |Ops.ropeFreq freq scale inverse t y c| ^ k ≤ 2 ^ ((k : ℝ) / 2 - 1) * ∑ c, |y c| ^ k ∧
      ∑ c, |y c| ^ k ≤ 2 ^ ((k : ℝ) / 2 - 1) * ∑ c, |Ops.ropeFreq freq scale inverse t y c| ^ k := by
  have hn : ∀ i, Ops.ropeFreq freq scale inverse t y (Fin.castAdd h i) ^ 2
      + Ops.ropeFreq freq scale inverse t y (Fin.natAdd h i) ^ 2 =
      y (Fin.castAdd h i) ^ 2 + y (Fin.natAdd h i) ^ 2 := fun i => by
    rw [Ops.ropeFreq_left, Ops.ropeFreq_right]
    linear_combination (y (Fin.castAdd h i) ^ 2 + y (Fin.natAdd h i) ^ 2) *
      Real.cos_sq_add_sin_sq (Ops.ropeTurn freq scale inverse t i)
  simp only [Fin.sum_univ_add, ← Finset.sum_add_distrib, Finset.mul_sum]
  exact ⟨Finset.sum_le_sum fun i _ => pair_pow_le hk (hn i), Finset.sum_le_sum fun i _ =>
      pair_pow_le hk (hn i).symm⟩

/-- RoPE is linear: the difference of two rotated vectors is the rotated difference (`rope_rotation_identity`). -/
theorem rope_sub {h : ℕ} (freq : Fin h → ℝ) (scale : ℝ) (inverse : Bool) (t : ℕ) (x y : Fin (h + h) → ℝ)
    (c : Fin (h + h)) :
    Ops.ropeFreq freq scale inverse t y c - Ops.ropeFreq freq scale inverse t x c
      = Ops.ropeFreq freq scale inverse t (fun j => y j - x j) c := by
  simpa using (rope_rotation_identity_holds h freq scale inverse t x fun j => y j - x j).2 c

/-- **`rope` at step t**, executed as `Ops.ropeFreq` of rows at fixed positions (`Pre.ropeRows`) at init and at step t,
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
  obtain ⟨v, P, h, ix, freq, scale, inverse, pos, hdd, -, -, hexec, -, -⟩ := hpre
  simp only [List.cons.injEq, and_true] at hdd
  subst hdd
  have hch := claimX_chans (by rw [hkind]; exact ⟨_, rfl, rfl⟩) (.claim rfl) he
  refine ⟨by simpa using hinit, ?_⟩
  rw [hκΔ] at hkΔ
  cases hkΔ
  set t' : Tensor Ω := ⟨td, fun N ω => n.exec N ω [t0 N ω], fun N ω => n.execT U N ω [tt N ω]⟩
  set blk : ∀ N, Ω → Fin (P N) → Fin (h N + h N) → ℝ := fun N ω p c =>
    tt N ω ((ix N).symm (p, c)) - t0 N ω ((ix N).symm (p, c))
  have hform : ∀ k N ω, dmom k t' N ω = (∑ q : Fin (P N) × Fin (h N + h N),
      |Ops.ropeFreq (freq N) (scale N) (inverse N) (pos N q.1) (blk N ω q.1) q.2| ^ k) / td N := fun k N ω => by
    simp only [t', dmom, hexT, hexec, List.headD_cons]
    rw [Finset.sum_range]
    simp only [Fin.is_lt, dite_true, Fin.eta, rope_sub]
    exact congrArg (· / _) ((ix N).sum_comp
      fun q => |Ops.ropeFreq (freq N) (scale N) (inverse N) (pos N q.1) (blk N ω q.1) q.2| ^ k)
  have hin : ∀ k N ω, dmom k ⟨td, t0, tt⟩ N ω =
      (∑ q : Fin (P N) × Fin (h N + h N), |blk N ω q.1 q.2| ^ k) / td N := fun k N ω => by
    simp only [dmom]
    rw [Finset.sum_range]
    exact congrArg (· / _) ((ix N).symm.sum_comp fun i => |tt N ω i - t0 N ω i| ^ k).symm
  have hpair : ∀ k : ℕ, 2 ≤ k → ∀ N ω,
      ∑ q : Fin (P N) × Fin (h N + h N),
          |Ops.ropeFreq (freq N) (scale N) (inverse N) (pos N q.1) (blk N ω q.1) q.2| ^ k ≤
        2 ^ ((k : ℝ) / 2 - 1) * ∑ q : Fin (P N) × Fin (h N + h N), |blk N ω q.1 q.2| ^ k ∧
      ∑ q : Fin (P N) × Fin (h N + h N), |blk N ω q.1 q.2| ^ k ≤
        2 ^ ((k : ℝ) / 2 - 1) * ∑ q : Fin (P N) × Fin (h N + h N),
          |Ops.ropeFreq (freq N) (scale N) (inverse N) (pos N q.1) (blk N ω q.1) q.2| ^ k := fun k hk N ω => by
    simp only [Fintype.sum_prod_type]
    rw [Finset.mul_sum, Finset.mul_sum]
    exact ⟨Finset.sum_le_sum fun p _ => (rope_pow_sum (freq N) (scale N) (inverse N) _ hk _).1,
      Finset.sum_le_sum fun p _ => (rope_pow_sum (freq N) (scale N) (inverse N) _ hk _).2⟩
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
            |Ops.ropeFreq (freq N) (scale N) (inverse N) (pos N q.1) (blk N ω q.1) q.2| ^ k) :=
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
      ((continuous_rope (freq N) (scale N) (inverse N) (pos N q.1) q.2).measurable.comp hm)).pow_const _
  · rw [chanSum_shift _ 0 (fun e => by simp) hord.symm hch (by linarith)]
    simp

/-! ### concat -/

section rule

variable {op : OpInfo} {p : Option ParamScales} {ctx : Ctx}

/-- `concat`'s change terms of one channel (`concat_eq`): one `concatTerm` per changed part. -/
def concatChan (sizes : List Exp) (tot : Exp) (dxs : List (Option Exp)) : List Exp :=
  ((dxs.zip sizes).filterMap fun (part, size) => part.map fun x => (x, size)).map fun q => concatTerm q.1 q.2 tot

/-- The engine's change rule of `concat` (CONCAT_FORWARD of each changed part, `delta_concat_run`). -/
theorem concat_deltaChannels (hk : op.kind = "concat") {tot : Exp} (htot : dominantInputSize op = pure tot)
    (xs : List Exp) {d1 d2 d3 d4 : List (Option Exp)} (h1 : op.inputSizes.length ≤ d1.length)
    (h2 : op.inputSizes.length ≤ d2.length) (h3 : op.inputSizes.length ≤ d3.length)
    (h4 : op.inputSizes.length ≤ d4.length) :
    (deltaChannels op xs d1 d2 d3 d4 p ctx).run {} = .ok ((concatChan op.inputSizes tot d1,
      concatChan op.inputSizes tot d2, concatChan op.inputSizes tot d3, concatChan op.inputSizes tot d4), {}) := by
  simp [deltaChannels, delta_concat_run op hk tot htot, h1, h2, h3, h4, concat_eq _ _ tot htot, concatChan]
  rfl

end rule

/-- `concatChan` over the parts listed with their certificates: each changed part's term. -/
theorem concatChan_parts {β : Type*} (tot : Exp) (sel : DCert → Option Exp) (L : List (CatPart × β × StepCert)) :
    concatChan (L.map fun x => x.1.s) tot (L.map fun x => sel x.2.2.2) =
      L.filterMap fun x => (sel x.2.2.2).map (concatTerm · x.1.s tot) := by
  induction L with
  | nil => rfl
  | cons x L ih =>
    simp only [concatChan] at ih ⊢
    rcases h : sel x.2.2.2 with _ | e <;> simp [h, ih]

/-- An unchanged change certificate has no channel. -/
theorem chans_of_unchanged {c : DCert} (h : c.changed = false) : c.chans = (none, none, none, none) := by
  obtain ⟨⟨a, b, c', e⟩, _⟩ := c
  simp only [DCert.changed, Bool.or_eq_false_iff, Option.isSome_eq_false_iff, Option.isNone_iff_eq_none] at h
  obtain ⟨⟨⟨rfl, rfl⟩, rfl⟩, rfl⟩ := h
  rfl

/-- When `x` is the only changed part, a channel's terms (none for unchanged parts) are `x`'s. -/
theorem filterMap_only {α β : Type*} {L : List α} {ch : α → Bool} {x : α} (hx : L.filter ch = [x])
    (g : α → Option β) (hg : ∀ y, ch y = false → g y = none) : L.filterMap g = (g x).toList := by
  calc L.filterMap g = L.filterMap fun y => if ch y then g y else none :=
        List.filterMap_congr fun y _ => by cases h : ch y <;> simp [h, hg]
    _ = (L.filter ch).filterMap g := List.filterMap_filter.symm
    _ = (g x).toList := by
        rw [hx]
        rcases h : g x <;> simp [h]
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

/-- The lower constant of `concatκΔ`: the only changed part's. -/
theorem concat_only_lo {β : Type*} {L : List (CatPart × β × StepCert)} {Ct l : ℝ}
    (h : (match ((L.map (·.1)).zip (L.map (·.2.2))).filter (·.2.2.changed) with
      | [q] => q.2.2.lo.map (q.1.c / Ct * ·)
      | _ => none) = some l) :
    ∃ x ∈ L, L.filter (·.2.2.2.changed) = [x] ∧ ∃ l0, x.2.2.2.lo = some l0 ∧ l = x.1.c / Ct * l0 := by
  split at h
  · rename_i q hq
    rw [List.zip_map', List.filter_map, List.map_eq_singleton_iff] at hq
    obtain ⟨x, hx, rfl⟩ := hq
    obtain ⟨l0, hl0, rfl⟩ := Option.map_eq_some_iff.mp h
    exact ⟨x, (List.mem_filter.mp (hx ▸ List.mem_singleton_self x)).1, hx, l0, hl0, rfl⟩
  · simp at h

/-- **`concat` at step t**, executed as the concatenation of `Pre.concatParts` at init and at step t: exactly
    `dmom_k(Δ) = Σ_i (d_i/d) dmom_k(Δ_i)` (`avg_catExec`); part `i`'s share is within
    `[c_i/Ct, C_i/ct] N^(s_i − tot)` and the rule (`CONCAT_FORWARD` of each changed part) scales its channels by
    `N^(k (s_i − tot)/2)`, the same when `k = 2` or `s_i = tot` (else `concatGap` makes the transfer UNKNOWN).
    Upper `Σ_i C_i hi_i⁺/ct` (each channel's max dominates every part's
    term); lower `c_i lo_i / Ct` when part `i` alone changes (the output's channels are its, shifted), none when two
    do. The init part from `concat_kindSound`. -/
theorem concat_stepKindSound (ps : List CatPart) (tot : Exp) (ct Ct N0 : ℝ) :
    StepKindSound "concat" (Pre.concatStep ps tot ct Ct N0 (Ω := Ω)) := by
  rintro A r hr asm S d n μ U ins od hkind ⟨hpre, hgap, hexT, hκΔ, hneeds, hpos⟩ - - cs c hcs hm hc
  have hord := order_of_missing hm
  obtain ⟨f, ch, κ, he, hfr, hk, rfl⟩ := stepCertify_eq hc
  have hinit := step_init_list (concat_kindSound ps tot ct Ct N0 A r hr asm S n.toNode μ _ od hkind hpre) hcs
    (StepNode.missing_init hm) hfr he
  obtain ⟨σ, hdd, -, hsz, htot, hσ, hexec, -, -, -, hct, hc0, hbd⟩ := hpre
  -- no order gap: order 2 or every part of the dominant size
  have hsk : ∀ q ∈ ps, n.order = 2 ∨ val A r q.s = val A r tot := fun q hq => by
    have h := StepNode.orderGap_of_missing hm
    rw [hgap, Pre.concatGap, htot] at h
    dsimp only [pure, StateT.pure, StateT.run, Except.pure] at h
    split_ifs at h with hc
    rcases hc with h2 | hall
    · exact .inl h2
    · rw [hsz, List.all_eq_true] at hall
      exact .inr (congrArg (val A r) (of_decide_eq_true (hall q.s (List.mem_map_of_mem hq))))
  -- the parts, their inputs and certificates as one list
  have hlen : ps.length = ins.length := by simpa using (congrArg List.length hdd).symm
  have hlc : ins.length = cs.length := hcs.length_eq
  obtain ⟨L, rfl, rfl, rfl, hL⟩ : ∃ L : List (CatPart × (ℕ × Tensor Ω) × StepCert), L.map (·.1) = ps ∧
      L.map (·.2.1) = ins ∧ L.map (·.2.2) = cs ∧ ∀ x ∈ L, StepConc A r asm S μ x.2.1.2 (.ok x.2.2) :=
    ⟨ps.zip (ins.zip cs), List.map_fst_zip (by simp [hlen, hlc]),
      (List.map_map ..).symm.trans ((congrArg _ (List.map_snd_zip (by simp [hlen, hlc]))).trans
        (List.map_fst_zip (by simp [hlc]))),
      (List.map_map ..).symm.trans ((congrArg _ (List.map_snd_zip (by simp [hlen, hlc]))).trans
        (List.map_snd_zip (by simp [hlc]))),
      fun x hx => (List.forall₂_iff_zip.mp hcs).2 (List.of_mem_zip hx).2⟩
  simp only [List.map_map, Function.comp_def] at hdd hsz
  have hdim : ∀ x ∈ L, x.2.1.2.dim = x.1.d := List.map_inj_left.mp hdd
  have hmem : ∀ x ∈ L, x.1 ∈ L.map (·.1) := fun x hx => List.mem_map.mpr ⟨x, hx, rfl⟩
  -- the output's channels: each changed part's, shifted (CONCAT_FORWARD)
  obtain ⟨-, tS, tL, tP, tG, de, hdc, rfl⟩ := changeNode_some he
  simp only [List.map_map, Function.comp_def, StepCert.val] at hdc
  rw [concat_deltaChannels hkind htot _ (by simp [hsz]) (by simp [hsz]) (by simp [hsz]) (by simp [hsz]), hsz,
    concatChan_parts tot (·.chans.1), concatChan_parts tot (·.chans.2.1), concatChan_parts tot (·.chans.2.2.1),
    concatChan_parts tot (·.chans.2.2.2)] at hdc
  simp only [Except.ok.injEq, Prod.mk.injEq] at hdc
  obtain ⟨⟨rfl, rfl, rfl, rfl⟩, -⟩ := hdc
  rw [hκΔ] at hk
  cases hk
  refine ⟨by simpa using hinit, fun hasm => ?_⟩
  set k := n.order
  have hst : ∀ x ∈ L, ∀ s ∈ x.2.2.2.stated, asm s := fun x hx s hs => hasm s (by
    simp only [List.mem_eraseDups, List.mem_append, List.mem_flatMap, List.mem_map]
    exact .inr ⟨x.2.2, ⟨x, hx, rfl⟩, .inr hs⟩)
  have hD : ∀ x ∈ L, (∀ N : ℝ, 1 ≤ N → x.2.2.2.N0 ≤ N → Integrable (dmom k x.2.1.2 N) μ) ∧
      Within x.2.2.2.hi x.2.2.2.lo x.2.2.2.N0 (chanSum A r { x.2.2.2 with order := k })
        fun N => ∫ ω, dmom k x.2.1.2 N ω ∂μ := fun x hx =>
    dconc_at (hL x hx).2 (fun h => (hord x.2.2 (List.mem_map.mpr ⟨x, hx, rfl⟩) h).trans hneeds) hpos (hst x hx)
  -- the exact moment of the concatenation: the parts' shares
  have hout : ∀ N ω, dmom k ⟨od, fun N ω => n.exec N ω ((L.map (·.2.1)).map (·.2.v0 N ω)),
      fun N ω => n.execT U N ω ((L.map (·.2.1)).map (·.2.vt N ω))⟩ N ω =
        (L.map fun x => (x.1.d N : ℝ) / od N * dmom k x.2.1.2 N ω).sum := fun N ω => by
    have h := avg_catExec hσ N ω (L.map fun x => (x.1.d, x.2.1.2.vt N ω, x.2.1.2.v0 N ω))
      (by simp only [List.map_map, Function.comp_def]) fun y x => |y - x| ^ k
    simp only [List.map_map, Function.comp_def] at h
    simp only [dmom, hexT, hexec, List.map_map, Function.comp_def, h]
    exact congrArg List.sum (List.map_congr_left fun x hx => by rw [hdim x hx])
  -- the rule's channels: each part's scaled by `N^(s − tot)`, as the rule's shift by `(s − tot)/2` at order `k`
  have hshift : ∀ s, (k = 2 ∨ val A r s = val A r tot) → ∀ N : ℝ, 0 < N → ∀ e,
      N ^ val A r s / N ^ val A r tot * N ^ ((k : ℝ) * val A r e) =
        N ^ ((k : ℝ) * val A r (concatTerm e s tot)) := fun s hs N hN e => by
    rw [← Real.rpow_sub hN, ← Real.rpow_add hN]
    congr 1
    simp only [concatTerm, val_add, val_one, val_smul]
    rcases hs with h | h
    · rw [h]
      push_cast
      ring
    · rw [h]
      ring
  have hslot : ∀ sel : DCert → Option Exp, (∀ c : DCert, c.changed = false → sel c = none) →
      ∀ N : ℝ, 1 ≤ N →
      (∀ x ∈ L, N ^ val A r x.1.s / N ^ val A r tot * chanW A r k N (sel x.2.2.2) ≤
        chanW A r k N (maxList (L.filterMap fun x => (sel x.2.2.2).map (concatTerm · x.1.s tot)))) ∧
      ∀ x ∈ L, L.filter (·.2.2.2.changed) = [x] →
        chanW A r k N (maxList (L.filterMap fun x => (sel x.2.2.2).map (concatTerm · x.1.s tot))) =
          N ^ val A r x.1.s / N ^ val A r tot * chanW A r k N (sel x.2.2.2) := fun sel hsel N hN =>
    ⟨fun x hx => chanW_le hr hN (hshift x.1.s (hsk x.1 (hmem x hx)) N (by linarith)) fun e he =>
        List.mem_filterMap.mpr ⟨x, hx, by simp [Option.mem_def.mp he]⟩,
      fun x hx h0 => by
        rw [filterMap_only h0 _ fun y hy => by simp [hsel _ hy]]
        exact chanW_map (hshift x.1.s (hsk x.1 (hmem x hx)) N (by linarith)) _⟩
  have hs1 := hslot (·.chans.1) fun c h => by rw [chans_of_unchanged h]
  have hs2 := hslot (·.chans.2.1) fun c h => by rw [chans_of_unchanged h]
  have hs3 := hslot (·.chans.2.2.1) fun c h => by rw [chans_of_unchanged h]
  have hs4 := hslot (·.chans.2.2.2) fun c h => by rw [chans_of_unchanged h]
  set SO : ℝ → ℝ := fun N =>
    chanW A r k N (maxList (L.filterMap fun x => (x.2.2.2.chans.1).map (concatTerm · x.1.s tot))) +
    chanW A r k N (maxList (L.filterMap fun x => (x.2.2.2.chans.2.1).map (concatTerm · x.1.s tot))) +
    chanW A r k N (maxList (L.filterMap fun x => (x.2.2.2.chans.2.2.1).map (concatTerm · x.1.s tot))) +
    chanW A r k N (maxList (L.filterMap fun x => (x.2.2.2.chans.2.2.2).map (concatTerm · x.1.s tot))) with hSO
  have hSx : ∀ N : ℝ, 1 ≤ N → ∀ x ∈ L,
      N ^ val A r x.1.s / N ^ val A r tot * chanSum A r { x.2.2.2 with order := k } N ≤ SO N := fun N hN x hx => by
    rw [chanSum_eq]
    simp only [mul_add]
    exact add_le_add (add_le_add (add_le_add ((hs1 N hN).1 x hx) ((hs2 N hN).1 x hx)) ((hs3 N hN).1 x hx))
      ((hs4 N hN).1 x hx)
  have hSeq : ∀ N : ℝ, 1 ≤ N → ∀ x ∈ L, L.filter (·.2.2.2.changed) = [x] →
      SO N = N ^ val A r x.1.s / N ^ val A r tot * chanSum A r { x.2.2.2 with order := k } N := fun N hN x hx h0 => by
    rw [chanSum_eq, hSO]
    simp only [mul_add, (hs1 N hN).2 x hx h0, (hs2 N hN).2 x hx h0, (hs3 N hN).2 x hx h0, (hs4 N hN).2 x hx h0]
  have hcs : ∀ N hi lo N0 st, chanSum A r ⟨(maxList (L.filterMap fun x =>
      (x.2.2.2.chans.1).map (concatTerm · x.1.s tot)),
      maxList (L.filterMap fun x => (x.2.2.2.chans.2.1).map (concatTerm · x.1.s tot)),
      maxList (L.filterMap fun x => (x.2.2.2.chans.2.2.1).map (concatTerm · x.1.s tot)),
      maxList (L.filterMap fun x => (x.2.2.2.chans.2.2.2).map (concatTerm · x.1.s tot))), k, hi, lo, N0, st⟩ N = SO N
          :=
    fun N _ _ _ _ => chanSum_eq _ N
  -- the thresholds and sizes
  obtain ⟨hN0, hNx⟩ := foldr_max_ge (fun c : StepCert => c.2.N0) N0 (L.map (·.2.2))
  have hCt : 0 < Ct := by
    obtain ⟨hp, hmt, hMt, -⟩ := hbd _ (le_max_left 1 N0) (le_max_right _ _)
    have hN1 : (0 : ℝ) < max 1 N0 := lt_of_lt_of_le one_pos (le_max_left _ _)
    exact pos_of_mul_pos_left ((Nat.cast_pos.mpr hp).trans_le hMt) (Real.rpow_nonneg hN1.le _)
  have hint : ∀ N : ℝ, 1 ≤ N →
      (L.map (·.2.2)).foldr (fun (c : StepCert) (m : ℝ) => max c.2.N0 m) N0 ≤ N →
      Integrable (fun ω => (L.map fun x => (x.1.d N : ℝ) / od N * dmom k x.2.1.2 N ω).sum) μ ∧
      ∫ ω, (L.map fun x => (x.1.d N : ℝ) / od N * dmom k x.2.1.2 N ω).sum ∂μ =
        (L.map fun x => (x.1.d N : ℝ) / od N * ∫ ω, dmom k x.2.1.2 N ω ∂μ).sum := fun N hN hN' => by
    obtain ⟨hI, hE⟩ := integral_list_sum L (fun x ω => (x.1.d N : ℝ) / od N * dmom k x.2.1.2 N ω) fun x hx =>
      ((hD x hx).1 N hN ((hNx _ (List.mem_map.mpr ⟨x, hx, rfl⟩)).trans hN')).const_mul _
    exact ⟨hI, hE.trans (congrArg List.sum (List.map_congr_left fun x _ => integral_const_mul _ _))⟩
  dsimp only
  refine ⟨fun N hN hN' => ?_, fun l hl => ?_, fun N hN hN' => ?_⟩
  · rw [show dmom k _ N = _ from funext (hout N)]
    exact (hint N hN hN').1
  · split_ifs at hl
    obtain ⟨x, hx, -, l0, hl0, rfl⟩ := concat_only_lo hl
    exact mul_pos (div_pos (hc0 x.1 (hmem x hx)) hCt) ((hD x hx).2.1 l0 hl0)
  have hNC : N0 ≤ N := hN0.trans hN'
  have hNp : 0 < N := by linarith
  obtain ⟨-, hmt, hMt, hq⟩ := hbd N hN hNC
  have hsh : ∀ x ∈ L, (x.1.d N : ℝ) / od N ≤ x.1.C / ct * (N ^ val A r x.1.s / N ^ val A r tot) ∧
      x.1.c / Ct * (N ^ val A r x.1.s / N ^ val A r tot) ≤ (x.1.d N : ℝ) / od N := fun x hx =>
    share_bounds (hq x.1 (hmem x hx)).1 (hq x.1 (hmem x hx)).2 hmt hMt (hc0 x.1 (hmem x hx)).le hct
      (Real.rpow_pos_of_pos hNp _) (Real.rpow_pos_of_pos hNp _)
  have hDN : ∀ x ∈ L, ∫ ω,
      dmom k x.2.1.2 N ω ∂μ ≤ x.2.2.2.hi * chanSum A r { x.2.2.2 with order := k } N ∧
      ∀ l, x.2.2.2.lo = some l →
          l * chanSum A r { x.2.2.2 with order := k } N ≤ ∫ ω, dmom k x.2.1.2 N ω ∂μ :=
    fun x hx => (hD x hx).2.2 N hN ((hNx _ (List.mem_map.mpr ⟨x, hx, rfl⟩)).trans hN')
  have hE0 : ∀ x ∈ L, 0 ≤ (x.1.d N : ℝ) / od N * ∫ ω, dmom k x.2.1.2 N ω ∂μ := fun x _ =>
    mul_nonneg (by positivity) (integral_nonneg fun ω => dmom_nonneg k _ N ω)
  beta_reduce
  simp only [hout]
  rw [(hint N hN hN').2, hcs]
  refine ⟨?_, fun l hl => ?_⟩
  · have hC : ∀ x ∈ L, 0 ≤ x.1.C := fun x hx => nonneg_of_mul_nonneg_left
      ((Nat.cast_nonneg _).trans (hq x.1 (hmem x hx)).2) (Real.rpow_pos_of_pos hNp _)
    calc (L.map fun x => (x.1.d N : ℝ) / od N * ∫ ω, dmom k x.2.1.2 N ω ∂μ).sum
        ≤ (L.map fun x => x.1.C * max x.2.2.2.hi 0 / ct * SO N).sum := List.sum_le_sum fun x hx =>
          calc (x.1.d N : ℝ) / od N * ∫ ω, dmom k x.2.1.2 N ω ∂μ
              ≤ x.1.C / ct * (N ^ val A r x.1.s / N ^ val A r tot) *
                  (max x.2.2.2.hi 0 * chanSum A r { x.2.2.2 with order := k } N) :=
                mul_le_mul (hsh x hx).1 ((hDN x hx).1.trans (mul_le_mul_of_nonneg_right (le_max_left _ _)
                  (chanSum_nonneg _ hNp.le))) (integral_nonneg fun ω => dmom_nonneg k _ N ω)
                  (mul_nonneg (div_nonneg (hC x hx) hct.le) (by positivity))
            _ = x.1.C * max x.2.2.2.hi 0 / ct *
                  (N ^ val A r x.1.s / N ^ val A r tot * chanSum A r { x.2.2.2 with order := k } N) := by ring
            _ ≤ _ := mul_le_mul_of_nonneg_left (hSx N hN x hx)
                (div_nonneg (mul_nonneg (hC x hx) (le_max_right _ _)) hct.le)
      _ = _ := by
          rw [List.zip_map', List.map_map, div_eq_mul_inv, ← List.sum_map_mul_right, ← List.sum_map_mul_right]
          simp only [Function.comp_def, div_eq_mul_inv]
  · split_ifs at hl
    obtain ⟨x, hx, h0, l0, hl0, rfl⟩ := concat_only_lo hl
    rw [hSeq N hN x hx h0]
    calc x.1.c / Ct * l0 * (N ^ val A r x.1.s / N ^ val A r tot * chanSum A r { x.2.2.2 with order := k } N)
        = x.1.c / Ct * (N ^ val A r x.1.s / N ^ val A r tot) * (l0 * chanSum A r { x.2.2.2 with order := k } N) := by
          ring
      _ ≤ (x.1.d N : ℝ) / od N * ∫ ω, dmom k x.2.1.2 N ω ∂μ :=
          mul_le_mul (hsh x hx).2 ((hDN x hx).2 l0 hl0)
            (mul_nonneg ((hD x hx).2.1 l0 hl0).le (chanSum_nonneg _ hNp.le)) (by positivity)
      _ ≤ _ := List.single_le_sum (fun _ h => by
            obtain ⟨y, hy, rfl⟩ := List.mem_map.mp h
            exact hE0 y hy) _ (List.mem_map.mpr ⟨x, hx, rfl⟩)

end TensorEngine.AbsInt
