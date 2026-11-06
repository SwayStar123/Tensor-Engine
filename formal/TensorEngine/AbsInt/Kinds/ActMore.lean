/- More `act` at init. Activations nonzero at 0 (`actOffsetExec`: sigmoid, hardsigmoid, softplus, sqrt_softplus,
   bounded_decay): the rule's exponent is 0 and it requires ξ ≤ 0, the upper constant from
   `φ² ≤ a + b|z| + c z²`, the lower one from the symmetry of Gaussian-mixture entries. Further
   `Pre.ActMoments` witnesses for `Pre.actExec`: quadratic minorants on mixing laws (`quadMoments`: relu6, sin) and
   `z²/2 ≤ φ(z)² + φ(−z)² ≤ z²` (`pairMoments`: gelu_tanh, hardswish). -/
import TensorEngine.AbsInt.Kinds.Act
import TensorEngine.AbsInt.Pre.ActMore
import TensorEngine.OpsReal.GeluTanh

namespace TensorEngine.AbsInt

open Rules Exp MeasureTheory ProbabilityTheory Pre

variable {Ω : Type*} [MeasurableSpace Ω] {A : Finset String} {r : String → ℝ}

/-! ### Activations nonzero at 0 -/

/-- Such a witness's activation is nonzero at 0 (`2 lo ≤ 2 φ(0)²`). -/
theorem Pre.ActOffsetMoments.map_zero_ne {fn : String} (w : ActOffsetMoments fn) : w.φ 0 ≠ 0 := fun h => by
  have := w.pair 0
  rw [neg_zero, h] at this
  linarith [w.lo_pos]

/-- For an executed activation (`actOp`) nonzero at 0, the act rule's output exponent is 0 and it requires
    `x ≤ 0`. -/
theorem actOffset_rule_val (hr : ∀ a, 0 ≤ r a) {op : OpInfo} {inputs : List ℕ} {p : Option ParamScales}
    {ctx : Ctx}
    {x e : Exp} {φ : ℝ → ℝ} (hk : op.kind = "act") (hng : pretrainedShape p = false)
        (hφ : actOp op.fn = some φ)
    (h0 : φ 0 ≠ 0) (h : (forwardNode op inputs p ctx).rule [x] = some e) : val A r e = 0 ∧ val A r x ≤ 0 := by
  obtain ⟨ts, eff, hrun, hreq, hm⟩ := forwardNode_ok h
  rw [forward_of_noGrown hng] at hrun
  unfold actOp at hφ
  split at hφ <;> rename_i hf
  all_goals try (simp at hφ; done)
  all_goals try (obtain rfl := Option.some.inj hφ
                 simp [Ops.silu_real, Ops.gelu_real, Ops.geluTanh_real] at h0
                 done)
  all_goals
    simp [forwardPrim, hk, hf, nth, need, requireLe, Claim.exponent, Claim.termValue, Claims.ACT_SIGMOID_FORWARD,
      Claims.ACT_HARDSIGMOID_FORWARD, Claims.ACT_SOFTPLUS_FORWARD, Claims.BOUNDED_DECAY_FORWARD,
      Claims.ACT_EXP_FORWARD] at hrun
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj (ok_pure_inj hrun)
    simp only [maxList, Option.some.injEq] at hm
    subst hm
    have h2 := val_mono A r hr ((le_true_iff _ _).mp (hreq (x.add one, one) (by simp)))
    simp at h2
    refine ⟨by simp, by linarith⟩

/-- A centred Gaussian scale mixture is symmetric. -/
theorem gaussMix_map_neg (ρ : Measure NNReal) : (gaussMix ρ).map (fun z => -z) = gaussMix ρ := by
  ext s hs
  rw [Measure.map_apply measurable_neg hs, gaussMix, Measure.bind_apply (measurable_neg hs)
    measurable_gaussianReal_var.aemeasurable, Measure.bind_apply hs measurable_gaussianReal_var.aemeasurable]
  refine lintegral_congr fun v => ?_
  rw [← Measure.map_apply measurable_neg hs, gaussianReal_map_neg, neg_zero]

/-- `φ(g z)²` is integrable where `z²` is, for `g z² = z²` (finite law). -/
theorem Pre.ActOffsetMoments.integrable_comp {fn : String} (w : ActOffsetMoments fn) {γ : Measure ℝ}
    [IsFiniteMeasure γ]
    (h2 : Integrable (fun z => z ^ 2) γ) {g : ℝ → ℝ} (hg : Measurable g) (hsq : ∀ z, g z ^ 2 = z ^ 2) :
    Integrable (fun z => w.φ (g z) ^ 2) γ := by
  refine ((integrable_const (w.a + w.b / 2)).add (h2.const_mul (w.b / 2 + w.c))).mono'
    ((w.meas.comp hg).pow_const 2).aestronglyMeasurable (Filter.Eventually.of_forall fun z => ?_)
  rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _), Pi.add_apply, ← hsq z]
  have h1 := w.sq_le (g z)
  have : |g z| ≤ (1 + g z ^ 2) / 2 := by nlinarith [sq_nonneg (|g z| - 1), sq_abs (g z)]
  nlinarith [w.b_nonneg]

/-- On a symmetric probability law with finite second moment, `lo ≤ E φ²`. -/
theorem actOffset_entry_lower {fn : String} (w : ActOffsetMoments fn) {γ : Measure ℝ} [IsProbabilityMeasure γ]
    (hsym : γ.map (fun z => -z) = γ) (h2 : Integrable (fun z => z ^ 2) γ) : w.lo ≤ ∫ z, w.φ z ^ 2 ∂γ := by
  have i1 : Integrable (fun z => w.φ z ^ 2) γ := w.integrable_comp h2 measurable_id fun _ => rfl
  have i2 := w.integrable_comp h2 measurable_neg fun z => neg_sq z
  have hneg : ∫ z, w.φ (-z) ^ 2 ∂γ = ∫ z, w.φ z ^ 2 ∂γ := by
    conv_rhs => rw [← hsym]
    rw [integral_map measurable_neg.aemeasurable (w.meas.pow_const 2).aestronglyMeasurable]
  have := integral_mono (integrable_const (2 * w.lo)) (i1.add i2) w.pair
  simp only [Pi.add_apply] at this
  rw [integral_add i1 i2, hneg] at this
  simp at this
  linarith

/-- `ms(φ ∘ x) ≤ a + b t/2 + (b/(2t) + c) ms x` for `t > 0` (`|z| ≤ t/2 + z²/(2t)`). -/
theorem ms_actOffset_le {fn : String} (w : ActOffsetMoments fn) (d : ℕ) (x : ℕ → ℝ) {t : ℝ} (ht : 0 < t) :
    ms d (fun i => w.φ (x i)) ≤ (w.a + w.b * t / 2) + (w.b / (2 * t) + w.c) * ms d x := by
  have hA : 0 ≤ w.a + w.b * t / 2 := by have := w.b_nonneg; have := w.a_nonneg; positivity
  have hpt : ∀ z, w.φ z ^ 2 ≤ (w.a + w.b * t / 2) + (w.b / (2 * t) + w.c) * z ^ 2 := fun z => by
    have h1 := w.sq_le z
    have h2 : |z| ≤ t / 2 + z ^ 2 / (2 * t) := by
      have : 0 ≤ (|z| - t) ^ 2 / (2 * t) := by positivity
      have e : (|z| - t) ^ 2 / (2 * t) = t / 2 + z ^ 2 / (2 * t) - |z| := by
        field_simp
        rw [sub_sq, sq_abs]
        ring
      linarith
    have h3 := mul_le_mul_of_nonneg_left h2 w.b_nonneg
    have e : w.b * (t / 2 + z ^ 2 / (2 * t)) = w.b * t / 2 + w.b / (2 * t) * z ^ 2 := by ring
    nlinarith
  unfold ms
  rcases Nat.eq_zero_or_pos d with rfl | hd
  · simpa using hA
  have hd' : (0 : ℝ) < d := Nat.cast_pos.mpr hd
  calc (∑ j ∈ Finset.range d, w.φ (x j) ^ 2) / d
      ≤ (∑ j ∈ Finset.range d, ((w.a + w.b * t / 2) + (w.b / (2 * t) + w.c) * x j ^ 2)) / d :=
        div_le_div_of_nonneg_right (Finset.sum_le_sum fun j _ => hpt (x j)) hd'.le
    _ = _ := by
        rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_range, nsmul_eq_mul, ← Finset.mul_sum]
        field_simp

/-- On measurable entries with an integrable mean square `H` in expectation (probability law):
    `E ms(φ ∘ x) ≤ a + b √H + c H`, integrable. -/
theorem actOffset_ems_le {fn : String} (w : ActOffsetMoments fn) {μ : Measure Ω} [IsProbabilityMeasure μ] {d : ℕ}
    {x : Ω → ℕ → ℝ} (hm : Measurable fun ω (j : Fin d) => x ω j)
        (hint : Integrable (fun ω => ms d (x ω)) μ) :
    Integrable (fun ω => ms d fun i => w.φ (x ω i)) μ ∧ ∫ ω, ms d (fun i => w.φ (x ω i)) ∂μ ≤
      w.a + w.b * Real.sqrt (∫ ω, ms d (x ω) ∂μ) + w.c * ∫ ω, ms d (x ω) ∂μ := by
  have hφ : Integrable (fun ω => ms d fun i => w.φ (x ω i)) μ :=
    ((integrable_const _).add (hint.const_mul _)).mono'
      (measurable_ms (measurable_comp_vec w.meas hm)).aestronglyMeasurable
      (Filter.Eventually.of_forall fun ω => by
        rw [Real.norm_eq_abs, abs_of_nonneg (ms_nonneg _ _)]
        exact ms_actOffset_le w d (x ω) one_pos)
  set H := ∫ ω, ms d (x ω) ∂μ
  have hH : 0 ≤ H := integral_nonneg fun _ => ms_nonneg _ _
  have ht : ∀ t, 0 < t →
      ∫ ω, ms d (fun i => w.φ (x ω i)) ∂μ ≤ (w.a + w.b * t / 2) + (w.b / (2 * t) + w.c) * H :=
    fun t ht => by
      refine (integral_mono hφ ((integrable_const _).add (hint.const_mul _))
        fun ω => ms_actOffset_le w d (x ω) ht).trans (le_of_eq ?_)
      simp only [Pi.add_apply]
      rw [integral_add (integrable_const _) (hint.const_mul _), integral_const_mul]
      simp [H]
  refine ⟨hφ, ?_⟩
  rcases hH.eq_or_lt with h0 | hpos
  · rw [← h0, Real.sqrt_zero, mul_zero, mul_zero, add_zero, add_zero]
    refine le_of_forall_pos_le_add fun ε hε => ?_
    have hb := w.b_nonneg
    refine (ht (2 * ε / (w.b + 1)) (by positivity)).trans ?_
    rw [← h0, mul_zero, add_zero, add_le_add_iff_left]
    rw [div_le_iff₀ (by norm_num : (0 : ℝ) < 2), mul_div_assoc', div_le_iff₀ (by positivity)]
    nlinarith
  · have hs := Real.sqrt_pos.mpr hpos
    refine (ht _ hs).trans (le_of_eq ?_)
    have e : w.b / (2 * Real.sqrt H) * H = w.b * Real.sqrt H / 2 := by
      rw [div_mul_eq_mul_div, div_eq_div_iff (by positivity) (by norm_num)]
      linear_combination (-2 * w.b) * Real.mul_self_sqrt hH
    rw [add_mul, e]
    ring

/-- **The activation's expected mean square within `actOffsetκ w` at scale 1**, beyond the input's threshold:
    the upper one from `E ms(x) ≤ hi_x N^(2ξ) ≤ hi_x` (`ξ ≤ 0`), the lower one, on Gaussian-mixture entries,
    from their symmetry. -/
theorem actOffset_holds {fn : String} (w : ActOffsetMoments fn) {μ : Measure Ω} [IsProbabilityMeasure μ]
    {d : ℝ → ℕ}
    {x : ℝ → Ω → ℕ → ℝ} (hm : VecMeas (fun _ => ‹_›) d x)
    (hd : ∀ N : ℝ, 1 ≤ N → 0 < d N) {c : Cert}
    (hint : ∀ N : ℝ, 1 ≤ N → c.N0 ≤ N → Integrable (fun ω => ms (d N) (x N ω)) μ)
    (hc : Holds A r (ems μ d x) c) (hlaw : LawHolds μ d x (val A r c.exp) c.N0 c.law)
    (hx : val A r c.exp ≤ 0) :
    Within (actOffsetκ w [c]).1 (actOffsetκ w [c]).2.1 (actOffsetκ w [c]).2.2 (fun _ => 1)
      (ems μ d fun N ω i => w.φ (x N ω i)) := by
  simp only [actOffsetκ]
  refine ⟨fun l hl => ?_, fun N hN hN0 => ⟨?_, fun l hl => ?_⟩⟩
  · obtain ⟨_, -, rfl⟩ := Option.map_eq_some_iff.mp hl
    exact w.lo_pos
  · obtain ⟨hu, -⟩ := hc.2 N hN hN0
    have hs0 : 0 < N ^ (2 * val A r c.exp) := Real.rpow_pos_of_pos (by linarith) _
    have hs1 : N ^ (2 * val A r c.exp) ≤ 1 := Real.rpow_le_one_of_one_le_of_nonpos hN (by linarith)
    have hH := ems_nonneg μ d x N
    have hhi : 0 ≤ c.hi := nonneg_of_mul_nonneg_left (hH.trans hu) hs0
    have hle : ems μ d x N ≤ c.hi := hu.trans (mul_le_of_le_one_right hhi hs1)
    show _ ≤ _ * 1
    rw [mul_one]
    refine (actOffset_ems_le w (hm N hN) (hint N hN hN0)).2.trans ?_
    have := w.b_nonneg
    have := w.c_nonneg
    gcongr <;> exact hle
  · obtain ⟨T, hg, rfl⟩ := Option.map_eq_some_iff.mp hl
    obtain ⟨ρ, hρ⟩ := hlaw.2.1 T hg N hN hN0
    have hd0 : (0 : ℝ) < d N := Nat.cast_pos.mpr (hd N hN)
    have hφ := fun i (hi : i < d N) => (hρ i hi).1
    have hP : ∀ i < d N, IsProbabilityMeasure (gaussMix (ρ i)) := fun i hi =>
      (hφ i hi).isProbabilityMeasure_iff.mp ‹_›
    have h2 := fun i (hi : i < d N) => sq_integrable_of_ms (hint N hN hN0) hi (hφ i hi)
    have hE := (ms_comp_laws (g := w.φ) hφ fun i hi => have := hP i hi
      w.integrable_comp (h2 i hi) measurable_id fun _ => rfl).2
    show w.lo * 1 ≤ ∫ ω, ms (d N) (fun i => w.φ (x N ω i)) ∂μ
    rw [mul_one, hE, le_div_iff₀ hd0]
    calc w.lo * d N = ∑ i ∈ Finset.range (d N), w.lo := by simp [mul_comm]
      _ ≤ _ := Finset.sum_le_sum fun i hi => by
        have hi' := Finset.mem_range.mp hi
        have := hP i hi'
        exact actOffset_entry_lower w (gaussMix_map_neg _) (h2 i hi')

/-- **`act` nonzero at 0, at init, on the node's own data**: the rule's exponent is 0 (claims ACT_SIGMOID_FORWARD,
    ACT_HARDSIGMOID_FORWARD, ACT_SOFTPLUS_FORWARD, BOUNDED_DECAY_FORWARD) and the output is within
    `Cert.of e (actOffsetκ w [c]) st {} (n.deps [c])`. -/
theorem actOffset_local (hr : ∀ a, 0 ≤ r a) {fn : String} (w : ActOffsetMoments fn) (n : Node Ω) {op : OpInfo}
    {inputs : List ℕ} {p : Option ParamScales} {ctx : Ctx} (hk : op.kind = "act") (hng : pretrainedShape p = false)
    (hf : op.fn = fn) {asm : String → Prop} {S : String → ℝ → MeasurableSpace Ω} {μ : Measure Ω}
    [IsProbabilityMeasure μ] {d : ℝ → ℕ} (hd : ∀ N : ℝ, 1 ≤ N → 0 < d N) {x : ℝ → Ω → ℕ → ℝ}
        {c : Cert}
    (hc : ConcF A r asm S μ d x c) {e : Exp} (he : (forwardNode op inputs p ctx).rule [c.exp] = some e)
    {st : List String} (hst : ∀ s ∈ c.stated, s ∈ st) :
    ConcF A r asm S μ d (fun N ω i => w.φ (x N ω i)) (Cert.of e (actOffsetκ w [c]) st {} (n.deps [c])) := by
  obtain ⟨hv, hx⟩ := actOffset_rule_val (A := A) hr hk hng (by rw [hf]; exact w.exec) w.map_zero_ne he
  have hin : (∀ s ∈ st, asm s) → ∀ s ∈ c.stated, asm s := fun h s hs => h s (hst s hs)
  refine ⟨fun h => ?_, fun h => ?_⟩
  all_goals
    obtain ⟨hint, hc0⟩ := hc.1 (hin h)
    obtain ⟨hl, hdeps, hm⟩ := hc.2 (hin h)
  · refine ⟨fun N hN hN0 => (actOffset_ems_le w (hm N hN) (hint N hN hN0)).1, ?_⟩
    show Within _ _ _ (fun N => N ^ (2 * val A r e)) _
    simp only [hv, mul_zero, Real.rpow_zero]
    exact actOffset_holds w hm hd hint hc0 hl hx
  · exact ⟨lawHolds_unknown _ _ _ _ _,
      n.facts_of_outMeas (outMeas_one fun N _ hx => measurable_comp_vec w.meas hx) (.cons ⟨hdeps, hm⟩ .nil)⟩

/-- **`act` nonzero at 0 is sound at init** (`Pre.actOffsetExec w`). -/
theorem actOffset_kindSound {fn : String} (w : ActOffsetMoments fn) : KindSound "act" (actOffsetExec (Ω := Ω) w) := by
  intro A r hr asm S n μ ins od hk ⟨d, x, hd, hx, hng, hfn, hexec, hκ, hlaw, hod, hμ, hpos⟩ cs c hcs _ hc
  subst od
  obtain ⟨c0, e, h0, he, -, rfl⟩ := certify_one hd hx hcs hc
  have hout : (fun N ω => n.exec N ω (ins.vals.map (· N ω))) = fun N ω i => w.φ (x N ω i) := by
    rw [hexec, hx]
    rfl
  rw [hout, hκ, hlaw]
  exact actOffset_local hr w n hk hng hfn hpos h0 he (stated_sub (List.Subset.refl _))

/-! ### Activations bounded only on a bounded range (exp) -/

/-- Such a witness's activation is nonzero at 0 (`0` lies in the range, `lo ≤ φ(0)²`). -/
theorem Pre.ActRangeMoments.map_zero_ne {fn : String} (w : ActRangeMoments fn) : w.φ 0 ≠ 0 := fun h => by
  have := (w.range 0 (by simpa using w.M_nonneg)).1
  rw [h] at this
  linarith [w.lo_pos]

/-- `lo ≤ ms(φ ∘ x) ≤ hi` for a nonempty vector with every entry in the range. -/
theorem ms_actRange {fn : String} (w : ActRangeMoments fn) {d : ℕ} (hd : 0 < d) {x : ℕ → ℝ}
    (hx : ∀ i < d, |x i| ≤ w.M) : w.lo ≤ ms d (fun i => w.φ (x i)) ∧ ms d (fun i => w.φ (x i)) ≤ w.hi := by
  unfold ms
  have hd' : (0 : ℝ) < d := Nat.cast_pos.mpr hd
  constructor
  · rw [le_div_iff₀ hd']
    calc w.lo * d = ∑ j ∈ Finset.range d, w.lo := by simp [mul_comm]
      _ ≤ _ := Finset.sum_le_sum fun j hj => (w.range _ (hx j (Finset.mem_range.mp hj))).1
  · rw [div_le_iff₀ hd']
    calc ∑ j ∈ Finset.range d, w.φ (x j) ^ 2 ≤ ∑ j ∈ Finset.range d, w.hi :=
          Finset.sum_le_sum fun j hj => (w.range _ (hx j (Finset.mem_range.mp hj))).2
      _ = w.hi * d := by simp [mul_comm]

/-- **The activation's mean square within `[lo, hi]` at scale 1** at every `N ≥ 1`, integrable, on an input almost
    surely in the range. -/
theorem actRange_holds {fn : String} (w : ActRangeMoments fn) {μ : Measure Ω} [IsProbabilityMeasure μ]
    {d : ℝ → ℕ} {x : ℝ → Ω → ℕ → ℝ} (hm : VecMeas (fun _ => ‹_›) d x) (hd : ∀ N : ℝ, 1 ≤ N → 0 < d N)
    (hx : ∀ N : ℝ, 1 ≤ N → ∀ᵐ ω ∂μ, ∀ i < d N, |x N ω i| ≤ w.M) (N0 : ℝ) :
    (∀ N : ℝ, 1 ≤ N → Integrable (fun ω => ms (d N) fun i => w.φ (x N ω i)) μ) ∧
      Within w.hi (some w.lo) N0 (fun _ => 1) (ems μ d fun N ω i => w.φ (x N ω i)) := by
  have hb := fun N hN => (hx N hN).mono fun ω h => ms_actRange w (hd N hN) h
  have hint : ∀ N : ℝ, 1 ≤ N → Integrable (fun ω => ms (d N) fun i => w.φ (x N ω i)) μ := fun N hN =>
    Integrable.of_bound (measurable_ms (measurable_comp_vec w.meas (hm N hN))).aestronglyMeasurable w.hi
      ((hb N hN).mono fun ω h => by rw [Real.norm_eq_abs, abs_of_nonneg (ms_nonneg _ _)]; exact h.2)
  refine ⟨hint, fun l hl => ?_, fun N hN _ => ⟨?_, fun l hl => ?_⟩⟩
  · cases hl
    exact w.lo_pos
  · show ∫ ω, ms (d N) (fun i => w.φ (x N ω i)) ∂μ ≤ w.hi * 1
    rw [mul_one]
    calc ∫ ω, ms (d N) (fun i => w.φ (x N ω i)) ∂μ ≤ ∫ _ω, w.hi ∂μ :=
          integral_mono_ae (hint N hN) (integrable_const _) ((hb N hN).mono fun ω h => h.2)
      _ = w.hi := by simp
  · cases hl
    show w.lo * 1 ≤ ∫ ω, ms (d N) (fun i => w.φ (x N ω i)) ∂μ
    rw [mul_one]
    calc w.lo = ∫ _ω, w.lo ∂μ := by simp
      _ ≤ _ := integral_mono_ae (integrable_const _) (hint N hN) ((hb N hN).mono fun ω h => h.1)

/-- **`act` bounded only on a range, at init, on the node's own data**: the rule's exponent is 0
    (claims.ACT_EXP_FORWARD) and the output is within `Cert.of e (actRangeκ w [c]) st {} (n.deps [c])`. -/
theorem actRange_local (hr : ∀ a, 0 ≤ r a) {fn : String} (w : ActRangeMoments fn) (n : Node Ω) {op : OpInfo}
    {inputs : List ℕ} {p : Option ParamScales} {ctx : Ctx} (hk : op.kind = "act") (hng : pretrainedShape p = false)
    (hf : op.fn = fn) {asm : String → Prop} {S : String → ℝ → MeasurableSpace Ω} {μ : Measure Ω}
    [IsProbabilityMeasure μ] {d : ℝ → ℕ} (hd : ∀ N : ℝ, 1 ≤ N → 0 < d N) {x : ℝ → Ω → ℕ → ℝ}
    (hx : ∀ N : ℝ, 1 ≤ N → ∀ᵐ ω ∂μ, ∀ i < d N, |x N ω i| ≤ w.M) {c : Cert}
    (hc : ConcF A r asm S μ d x c) {e : Exp} (he : (forwardNode op inputs p ctx).rule [c.exp] = some e)
    {st : List String} (hst : ∀ s ∈ c.stated, s ∈ st) :
    ConcF A r asm S μ d (fun N ω i => w.φ (x N ω i)) (Cert.of e (actRangeκ w [c]) st {} (n.deps [c])) := by
  obtain ⟨hv, -⟩ := actOffset_rule_val (A := A) hr hk hng (by rw [hf]; exact w.exec) w.map_zero_ne he
  have hin : (∀ s ∈ st, asm s) → ∀ s ∈ c.stated, asm s := fun h s hs => h s (hst s hs)
  refine ⟨fun h => ?_, fun h => ?_⟩
  all_goals
    obtain ⟨hl, hdeps, hm⟩ := hc.2 (hin h)
  · obtain ⟨hint, hw⟩ := actRange_holds w hm hd hx c.N0
    refine ⟨fun N hN _ => hint N hN, ?_⟩
    show Within _ _ _ (fun N => N ^ (2 * val A r e)) _
    simp only [hv, mul_zero, Real.rpow_zero]
    exact hw
  · exact ⟨lawHolds_unknown _ _ _ _ _,
      n.facts_of_outMeas (outMeas_one fun N _ hx => measurable_comp_vec w.meas hx) (.cons ⟨hdeps, hm⟩ .nil)⟩

/-- **`act` bounded only on a range is sound at init** (`Pre.actRangeExec w`). -/
theorem actRange_kindSound {fn : String} (w : ActRangeMoments fn) : KindSound "act" (actRangeExec (Ω := Ω) w) := by
  intro A r hr asm S n μ ins od hk ⟨d, x, hd, hx, hng, hfn, hexec, hκ, hlaw, hod, hμ, hpos, hrange⟩ cs c hcs _ hc
  subst od
  obtain ⟨c0, e, h0, he, -, rfl⟩ := certify_one hd hx hcs hc
  have hout : (fun N ω => n.exec N ω (ins.vals.map (· N ω))) = fun N ω i => w.φ (x N ω i) := by
    rw [hexec, hx]
    rfl
  rw [hout, hκ, hlaw]
  exact actRange_local hr w n hk hng hfn hpos hrange h0 he (stated_sub (List.Subset.refl _))

/-- exp on `|z| ≤ 1`: `e^(−2) ≤ exp(z)² ≤ e²` (claims.ACT_EXP_FORWARD). -/
noncomputable def expRange : ActRangeMoments "exp" where
  φ := Real.exp
  exec := by simp
  meas := Real.measurable_exp
  M := 1
  M_nonneg := zero_le_one
  lo := Real.exp (-1) ^ 2
  hi := Real.exp 1 ^ 2
  lo_pos := by positivity
  range z hz := ⟨pow_le_pow_left₀ (Real.exp_pos _).le (Real.exp_le_exp.mpr (neg_le_of_abs_le hz)) 2,
    pow_le_pow_left₀ (Real.exp_pos _).le (Real.exp_le_exp.mpr (le_of_abs_le hz)) 2⟩

/-- abs, exact: `E |Z|² = v` (claims.ACT_ABS_FORWARD). -/
noncomputable def absMoments : ActMoments "abs" where
  φ := fun z => |z|
  exec := by simp
  meas := continuous_abs.measurable
  hi := 1
  upper := gauss_sq_le continuous_abs.measurable fun z => by simp [sq_abs]
  lip := 1
  lip_nonneg := zero_le_one
  lip_sq z := by simp [sq_abs]
  lo := some fun _ => 1
  lower m hm _ _ := by
    cases hm
    exact ⟨one_pos, fun ρ _ _ => lower_of_pointwise zero_le_one
      (fun v => by simp [sq_abs, integral_sq_gaussianReal_zero]) ρ⟩

/-! ### Witnesses nonzero at 0 -/

/-- `s² + (1 − s)² ≥ 1/2`. -/
theorem half_le_sq_add_one_sub_sq (s : ℝ) : 2 * (1 / 4) ≤ s ^ 2 + (1 - s) ^ 2 := by
  nlinarith [sq_nonneg (2 * s - 1)]

/-- softplus `≤ log 2 + |z|` (`1 + e^z ≤ 2 e^|z|`; above torch's threshold `z ≤ log 2 + |z|`). -/
theorem softplus_le (z : ℝ) : Ops.softplus z ≤ Real.log 2 + |z| := by
  have hl : 0 ≤ Real.log 2 := Real.log_nonneg one_le_two
  rw [Ops.softplus_real]
  split_ifs
  · linarith [le_abs_self z]
  rw [← Real.log_exp |z|, ← Real.log_mul two_ne_zero (Real.exp_pos _).ne']
  refine Real.log_le_log (by positivity) ?_
  have h1 : 1 ≤ Real.exp |z| := Real.one_le_exp (abs_nonneg z)
  have h2 : Real.exp z ≤ Real.exp |z| := Real.exp_le_exp.mpr (le_abs_self z)
  linarith

/-- softplus(z) + softplus(−z) ≥ 2 log 2: below the threshold `log(2 + e^z + e^−z)`; above it
    `z > 20 > 2 log 2`. -/
theorem softplus_add_neg (z : ℝ) : 2 * Real.log 2 ≤ Ops.softplus z + Ops.softplus (-z) := by
  have hl : Real.log 2 ≤ 1 := by linarith [Real.log_le_sub_one_of_pos (two_pos : (0 : ℝ) < 2)]
  have hp := Ops.softplus_pos z
  have hn := Ops.softplus_pos (-z)
  rw [Ops.softplus_real] at hp ⊢
  rw [Ops.softplus_real] at hn ⊢
  split_ifs at hp hn ⊢ with h1 h2 h2
  · linarith
  · linarith
  · linarith
  rw [← Real.log_mul (by positivity) (by positivity), ← Real.log_rpow two_pos, Real.rpow_two]
  refine Real.log_le_log (by norm_num) ?_
  have h : Real.exp z * Real.exp (-z) = 1 := by rw [← Real.exp_add, add_neg_cancel, Real.exp_zero]
  nlinarith [sq_nonneg (Real.exp z - 1), Real.exp_pos z, Real.exp_pos (-z)]

theorem measurable_softplus : Measurable (Ops.softplus : ℝ → ℝ) := by
  rw [funext Ops.softplus_real]
  exact Measurable.ite measurableSet_Ioi measurable_id (by fun_prop)

/-- sigmoid: `σ² ≤ 1`, `σ(z)² + σ(−z)² ≥ 1/2` (claims.ACT_SIGMOID_FORWARD). -/
noncomputable def sigmoidOffset : ActOffsetMoments "sigmoid" where
  φ := Ops.sigmoid
  exec := rfl
  meas := by rw [funext Ops.sigmoid_real]; exact _root_.continuous_sigmoid.measurable
  a := 1
  b := 0
  c := 0
  a_nonneg := zero_le_one
  b_nonneg := le_rfl
  c_nonneg := le_rfl
  sq_le z := by
    rw [Ops.sigmoid_real]
    nlinarith [Real.sigmoid_pos z, Real.sigmoid_le_one z]
  lo := 1 / 4
  lo_pos := by norm_num
  pair z := by
    rw [Ops.sigmoid_real, Ops.sigmoid_real, Real.sigmoid_neg]
    exact half_le_sq_add_one_sub_sq _

/-- hard-sigmoid: in `[0, 1]`, `hs(z) + hs(−z) = 1` (claims.ACT_HARDSIGMOID_FORWARD). -/
noncomputable def hardsigmoidOffset : ActOffsetMoments "hardsigmoid" where
  φ := Ops.hardSigmoid
  exec := rfl
  meas := measurable_hardSigmoid
  a := 1
  b := 0
  c := 0
  a_nonneg := zero_le_one
  b_nonneg := le_rfl
  c_nonneg := le_rfl
  sq_le z := by nlinarith [hardSigmoid_bounds z]
  lo := 1 / 4
  lo_pos := by norm_num
  pair z := by
    rw [show Ops.hardSigmoid (-z) = 1 - Ops.hardSigmoid z by linarith [hardSigmoid_add_neg z]]
    exact half_le_sq_add_one_sub_sq _

/-- softplus (`Ops.softplus`, torch's threshold 20): `sp² ≤ 2 (log 2)² + 2 z²`,
    `sp(z)² + sp(−z)² ≥ (sp(z) + sp(−z))²/2 ≥ 2 (log 2)²` (claims.ACT_SOFTPLUS_FORWARD). -/
noncomputable def softplusOffset : ActOffsetMoments "softplus" where
  φ := Ops.softplus
  exec := rfl
  meas := measurable_softplus
  a := 2 * Real.log 2 ^ 2
  b := 0
  c := 2
  a_nonneg := by positivity
  b_nonneg := le_rfl
  c_nonneg := zero_le_two
  sq_le z := by
    have h0 := (Ops.softplus_pos z).le
    have h1 := softplus_le z
    have hl : 0 ≤ Real.log 2 := Real.log_nonneg one_le_two
    nlinarith [sq_nonneg (Real.log 2 - |z|), sq_abs z, abs_nonneg z]
  lo := Real.log 2 ^ 2
  lo_pos := by have := Real.log_pos one_lt_two; positivity
  pair z := by
    have h := softplus_add_neg z
    have hl : 0 ≤ Real.log 2 := Real.log_nonneg one_le_two
    nlinarith [sq_nonneg (Ops.softplus z - Ops.softplus (-z))]

/-- √softplus: `φ² = sp ≤ log 2 + |z|`, `sp(z) + sp(−z) ≥ 2 log 2` (claims.ACT_SOFTPLUS_FORWARD). -/
noncomputable def sqrtSoftplusOffset : ActOffsetMoments "sqrt_softplus" where
  φ := Ops.sqrtSoftplus
  exec := rfl
  meas := by rw [funext Ops.sqrtSoftplus_real]; exact measurable_softplus.sqrt
  a := Real.log 2
  b := 1
  c := 0
  a_nonneg := Real.log_nonneg one_le_two
  b_nonneg := zero_le_one
  c_nonneg := le_rfl
  sq_le z := by
    rw [Ops.sqrtSoftplus_real, Real.sq_sqrt (Ops.softplus_pos z).le]
    linarith [softplus_le z]
  lo := Real.log 2
  lo_pos := Real.log_pos one_lt_two
  pair z := by
    rw [Ops.sqrtSoftplus_real, Ops.sqrtSoftplus_real, Real.sq_sqrt (Ops.softplus_pos z).le,
      Real.sq_sqrt (Ops.softplus_pos (-z)).le]
    exact softplus_add_neg z

/-- bounded_decay, the executed (capped) gate `Ops.boundedDecay`: in `[min(e^-5, 1 − 2^-24), 1]`
    (claims.BOUNDED_DECAY_FORWARD on the core `exp(−5 σ)`, then the cap). -/
noncomputable def boundedDecayOffset : ActOffsetMoments "bounded_decay" where
  φ := Ops.boundedDecay
  exec := rfl
  meas := by simp only [funext Ops.boundedDecay_real, Ops.sigmoid_real]; fun_prop
  a := 1
  b := 0
  c := 0
  a_nonneg := zero_le_one
  b_nonneg := le_rfl
  c_nonneg := le_rfl
  sq_le z := by
    have h0 := (Ops.boundedDecay_pos z).le
    have h1 : Ops.boundedDecay z ≤ 1 := by rw [Ops.boundedDecay_real]; exact (min_le_right _ _).trans (by norm_num)
    nlinarith
  lo := min (Real.exp (-5)) (1 - 1 / 16777216) ^ 2
  lo_pos := by positivity
  pair z := by
    have hφ : ∀ y, min (Real.exp (-5)) (1 - 1 / 16777216) ≤ Ops.boundedDecay y := fun y => by
      rw [Ops.boundedDecay_real]
      exact min_le_min_right _ (Real.exp_le_exp.mpr (by
        rw [Ops.sigmoid_real]
        nlinarith [Real.sigmoid_le_one y]))
    have h0 : 0 ≤ min (Real.exp (-5)) (1 - 1 / 16777216) := le_min (Real.exp_pos _).le (by norm_num)
    have h1 := pow_le_pow_left₀ h0 (hφ z) 2
    have h2 := pow_le_pow_left₀ h0 (hφ (-z)) 2
    linarith

/-! ### Lower moments from quadratic minorants (bounded activations on mixing laws with `MixRatio T`) -/

/-- `a v ≤ f v + b v²` on every variance integrates to `(a − bT) E_ρ v ≤ E_ρ f` on a mixing law with
    `MixRatio T`. -/
theorem mix_lower_quad {f : NNReal → ℝ} {a b T : ℝ} (hb : 0 ≤ b) (hT : 0 ≤ T)
    (hf : ∀ v : NNReal, a * v ≤ f v + b * (v : ℝ) ^ 2) {ρ : Measure NNReal} (hmix : MixRatio T ρ)
    (hfin : ∫⁻ v, ENNReal.ofReal v ∂ρ ≠ ⊤) :
    ENNReal.ofReal (a - b * T) * ∫⁻ v, ENNReal.ofReal v ∂ρ ≤ ∫⁻ v, ENNReal.ofReal (f v) ∂ρ := by
  rcases le_or_gt (a - b * T) 0 with h | h
  · rw [ENNReal.ofReal_of_nonpos h, zero_mul]
    exact bot_le
  have hmv := measurable_coe_nnreal_real.ennreal_ofReal
  have hpt : ∀ v : NNReal, ENNReal.ofReal a * ENNReal.ofReal v ≤
      ENNReal.ofReal (f v) + ENNReal.ofReal b * ENNReal.ofReal ((v : ℝ) ^ 2) := fun v => by
    rw [← ENNReal.ofReal_mul (by linarith [mul_nonneg hb hT]), ← ENNReal.ofReal_mul hb]
    exact (ENNReal.ofReal_le_ofReal (hf v)).trans ENNReal.ofReal_add_le
  have hint := lintegral_mono (μ := ρ) hpt
  have hm2 := (measurable_coe_nnreal_real.pow_const 2).ennreal_ofReal
  rw [lintegral_const_mul _ hmv, lintegral_add_right _ (hm2.const_mul _), lintegral_const_mul _ hm2] at hint
  have hsplit : ENNReal.ofReal a = ENNReal.ofReal (a - b * T) + ENNReal.ofReal b * ENNReal.ofReal T := by
    rw [← ENNReal.ofReal_mul hb, ← ENNReal.ofReal_add h.le (mul_nonneg hb hT), sub_add_cancel]
  rw [hsplit, add_mul, mul_assoc] at hint
  exact ENNReal.le_of_add_le_add_right (ENNReal.mul_ne_top ENNReal.ofReal_ne_top
    (ENNReal.mul_ne_top ENNReal.ofReal_ne_top hfin)) (hint.trans (add_le_add le_rfl (mul_le_mul_right hmix _)))

/-- `max(a − bT, a³/(a + bT)²)`: the lower moment ratio from `λ a v ≤ f v + λ² b v²` at `λ = 1` and at
    `λ = a/(a + bT)`. -/
noncomputable def quadLo (a b T : ℝ) : ℝ := max (a - b * T) (a ^ 3 / (a + b * T) ^ 2)

theorem quadLo_pos {a b T : ℝ} (ha : 0 < a) (hb : 0 ≤ b) (hT : 0 ≤ T) : 0 < quadLo a b T :=
  lt_max_of_lt_right (by have := mul_nonneg hb hT; positivity)

/-- A family of quadratic minorants `λ a v ≤ f v + λ² b v²` (`λ ∈ [0, 1]`) integrates to
    `quadLo a b T E_ρ v ≤ E_ρ f` on a mixing law with `MixRatio T`: positive at every `T`. -/
theorem mix_lower_quadLo {f : NNReal → ℝ} {a b T : ℝ} (ha : 0 < a) (hb : 0 ≤ b) (hT : 0 ≤ T)
    (hf : ∀ l : ℝ, 0 ≤ l → l ≤ 1 → ∀ v : NNReal, l * a * v ≤ f v + l ^ 2 * b * (v : ℝ) ^ 2)
    {ρ : Measure NNReal} (hmix : MixRatio T ρ) (hfin : ∫⁻ v, ENNReal.ofReal v ∂ρ ≠ ⊤) :
    ENNReal.ofReal (quadLo a b T) * ∫⁻ v, ENNReal.ofReal v ∂ρ ≤ ∫⁻ v, ENNReal.ofReal (f v) ∂ρ := by
  have hbT := mul_nonneg hb hT
  unfold quadLo
  rcases le_total (a - b * T) (a ^ 3 / (a + b * T) ^ 2) with h | h
  · rw [max_eq_right h]
    set l := a / (a + b * T)
    have hl0 : 0 ≤ l := by positivity
    have hl1 : l ≤ 1 := (div_le_one (by positivity)).mpr (by linarith)
    have e : a ^ 3 / (a + b * T) ^ 2 = l * a - l ^ 2 * b * T := by
      simp only [l]
      field_simp
      ring
    rw [e]
    exact mix_lower_quad (mul_nonneg (sq_nonneg l) hb) hT (hf l hl0 hl1) hmix hfin
  · rw [max_eq_left h]
    exact mix_lower_quad hb hT (fun v => by simpa using hf 1 zero_le_one le_rfl v) hmix hfin

/-! ### ReLU6: a two-sided witness -/

/-- `λ relu(z)² ≤ relu6(z)² + λ² z⁴/144` for `λ ≤ 1` (above 6: `(λ z²/12 − 6)² ≥ 0`). -/
theorem relu6_quad {l : ℝ} (hl1 : l ≤ 1) (z : ℝ) :
    l * Ops.relu z ^ 2 ≤ Ops.relu6 z ^ 2 + l ^ 2 / 144 * z ^ 4 := by
  simp only [Ops.relu_real, Ops.relu6_real]
  rcases le_total z 0 with h | h
  · rw [max_eq_right h, min_eq_left (by norm_num : (0 : ℝ) ≤ 6)]
    simp only [ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, mul_zero, zero_add]
    positivity
  rw [max_eq_left h]
  rcases le_total z 6 with h6 | h6
  · rw [min_eq_left h6]
    nlinarith [mul_nonneg (sub_nonneg.mpr hl1) (sq_nonneg z), sq_nonneg l, pow_two_nonneg (z ^ 2)]
  · rw [min_eq_right h6]
    nlinarith [sq_nonneg (l * z ^ 2 / 12 - 6)]

/-- ReLU6 on `N(0, v)`: `λ v/2 ≤ E relu6(Z)² + λ² v²/48` (`E relu² = v/2`, `E Z⁴ = 3v²`). -/
theorem gauss_relu6_quad (l : ℝ) (_ : 0 ≤ l) (hl1 : l ≤ 1) (v : NNReal) :
    l * (1 / 2) * v ≤ ∫ z, Ops.relu6 z ^ 2 ∂gaussianReal 0 v + l ^ 2 * (1 / 48) * (v : ℝ) ^ 2 := by
  have h6 := (gauss_sq_le measurable_relu6 relu6_sq_le v).1
  have hr := (gauss_sq_le measurable_relu relu_sq_le v).1
  have h4 : Integrable (fun z : ℝ => z ^ 4) (gaussianReal 0 v) :=
    (memLp_id_gaussianReal (μ := 0) (v := v) 4).integrable_norm_pow (by norm_num) |>.congr
      (Filter.Eventually.of_forall fun z => by simp [Real.norm_eq_abs, Even.pow_abs ⟨2, rfl⟩])
  have := integral_mono (hr.const_mul l) (h6.add (h4.const_mul (l ^ 2 / 144))) (relu6_quad hl1)
  simp only [Pi.add_apply] at this
  rw [integral_const_mul, integral_add h6 (h4.const_mul _), integral_const_mul, gaussian_relu_sq,
    Limits.integral_pow_four_gaussianReal] at this
  linarith

theorem relu6_sq_le_relu (z : ℝ) : Ops.relu6 z ^ 2 ≤ Ops.relu z ^ 2 := by
  simp only [Ops.relu_real, Ops.relu6_real]
  exact pow_le_pow_left₀ (le_min (le_max_right _ _) (by norm_num)) (min_le_left _ _) 2

/-- A two-sided witness for a bounded activation from `φ² ≤ z²`, `E φ(Z)² ≤ hi v` and a family of quadratic
    minorants `λ a v ≤ E φ(Z_v)² + λ² b v²` (`λ ∈ [0, 1]`): lower moment `quadLo a b`. -/
noncomputable def quadMoments {fn : String} (hfn : fn ∈ actBoundedFns) {φ : ℝ → ℝ} (exec : actOp fn = some φ)
    (meas : Measurable φ) (sq_le : ∀ z, φ z ^ 2 ≤ 1 * z ^ 2) {hi : ℝ}
    (hup : ∀ v : NNReal, ∫ z, φ z ^ 2 ∂gaussianReal 0 v ≤ hi * v) {a b : ℝ} (ha : 0 < a) (hb : 0 ≤ b)
    (hquad : ∀ l : ℝ, 0 ≤ l → l ≤ 1 → ∀ v : NNReal,
      l * a * v ≤ ∫ z, φ z ^ 2 ∂gaussianReal 0 v + l ^ 2 * b * (v : ℝ) ^ 2) : ActMoments fn where
  φ := φ
  exec := exec
  meas := meas
  hi := hi
  upper v := ⟨(gauss_sq_le meas sq_le v).1, hup v⟩
  lip := 1
  lip_nonneg := zero_le_one
  lip_sq := sq_le
  lo := some (quadLo a b)
  lower m hm T hT := by
    cases hm
    exact ⟨quadLo_pos ha hb hT, fun ρ hfin hmix => mix_lower_quadLo ha hb hT hquad (hmix hfn) hfin⟩

/-- ReLU6: `E relu6(Z)² ≤ v/2` (`relu6² ≤ relu²`) on any input, `≥ quadLo(1/2, 1/48, T) E_ρ v` on mixing
    laws with `MixRatio T` (`gauss_relu6_quad`): `≥ (1/2 − T/48) E_ρ v`, positive at every `T`. -/
noncomputable def relu6Moments : ActMoments "relu6" :=
  quadMoments (by simp [actBoundedFns, Gen.act]) (by simp) measurable_relu6 relu6_sq_le
    (fun v => (integral_mono (gauss_sq_le measurable_relu6 relu6_sq_le v).1
      (gauss_sq_le measurable_relu relu_sq_le v).1 relu6_sq_le_relu).trans_eq (by rw [gaussian_relu_sq, mul_comm]))
    (by norm_num) (by norm_num) gauss_relu6_quad

/-! ### `z s(z)` activations with `s(z) + s(−z) = 1`, `s ∈ [0, 1]` -/

/-- `v/4 ≤ E φ(Z)² ≤ v/2` on `N(0, v)` when `z²/2 ≤ φ(z)² + φ(−z)² ≤ z²` (symmetry of `N(0, v)`). -/
theorem gauss_pair_sq {φ : ℝ → ℝ} (hm : Measurable φ) (hlo : ∀ z, z ^ 2 / 2 ≤ φ z ^ 2 + φ (-z) ^ 2)
    (hhi : ∀ z, φ z ^ 2 + φ (-z) ^ 2 ≤ z ^ 2) (v : NNReal) :
    (v : ℝ) / 4 ≤ ∫ z, φ z ^ 2 ∂gaussianReal 0 v ∧ ∫ z, φ z ^ 2 ∂gaussianReal 0 v ≤ (v : ℝ) / 2 :=
        by
  have hsq : ∀ z, φ z ^ 2 ≤ 1 * z ^ 2 := fun z => by nlinarith [hhi z, sq_nonneg (φ (-z))]
  have hI := (gauss_sq_le hm hsq v).1
  have hneg : Integrable (fun z => φ (-z) ^ 2) (gaussianReal 0 v) :=
    (gauss_sq_le (hm.comp measurable_neg) (fun z => by rw [← neg_sq z]; exact hsq (-z)) v).1
  have hs := ActLower.integral_symmetrize v (fun z => φ z ^ 2) (hm.pow_const 2) hI
  have hv := ActLower.integral_sq_gauss v
  have l := integral_mono ((ActLower.integrable_sq_gauss v).div_const 2) (hI.add hneg) hlo
  have u := integral_mono (hI.add hneg) (ActLower.integrable_sq_gauss v) hhi
  simp only [Pi.add_apply] at l u
  rw [integral_div, hv] at l
  rw [hv] at u
  constructor <;> linarith

/-- A two-sided witness for `φ(z) = z s(z)`-type activations: `z²/2 ≤ φ(z)² + φ(−z)² ≤ z²` gives
    `v/4 ≤ E φ(Z)² ≤ v/2` (`gauss_pair_sq`), the lower one on any mixing law. -/
noncomputable def pairMoments {fn : String} {φ : ℝ → ℝ} (exec : actOp fn = some φ) (meas : Measurable φ)
    (hlo : ∀ z, z ^ 2 / 2 ≤ φ z ^ 2 + φ (-z) ^ 2)
        (hhi : ∀ z, φ z ^ 2 + φ (-z) ^ 2 ≤ z ^ 2) : ActMoments fn where
  φ := φ
  exec := exec
  meas := meas
  hi := 1 / 2
  upper v := ⟨(gauss_sq_le meas (b := 1) (fun z => by nlinarith [hhi z, sq_nonneg (φ (-z))]) v).1,
    (gauss_pair_sq meas hlo hhi v).2.trans_eq (by ring)⟩
  lip := 1
  lip_nonneg := zero_le_one
  lip_sq z := by nlinarith [hhi z, sq_nonneg (φ (-z))]
  lo := some fun _ => 1 / 4
  lower m hm _ _ := by
    cases hm
    exact ⟨by norm_num, fun ρ _ _ => lower_of_pointwise (by norm_num)
      (fun v => (gauss_pair_sq meas hlo hhi v).1.trans_eq' (by ring)) ρ⟩

/-- `z²/2 ≤ z² (s² + (1 − s)²) ≤ z²` for `s ∈ [0, 1]`. -/
theorem pair_bounds {z s : ℝ} (h0 : 0 ≤ s) (h1 : s ≤ 1) :
    z ^ 2 / 2 ≤ (z * s) ^ 2 + (-z * (1 - s)) ^ 2 ∧ (z * s) ^ 2 + (-z * (1 - s)) ^ 2 ≤ z ^ 2 := by
  constructor <;> nlinarith [sq_nonneg (2 * s - 1), mul_nonneg h0 (sub_nonneg.mpr h1), sq_nonneg z,
    mul_nonneg (sq_nonneg z) (mul_nonneg h0 (sub_nonneg.mpr h1))]

/-- The tanh-approximated GELU is `z s(z)`, `s = (1 + tanh(β(z + κz³)))/2`, `s(−z) = 1 − s(z)`. -/
theorem geluTanh_pair (z : ℝ) :
    z ^ 2 / 2 ≤ Ops.geluTanh z ^ 2 + Ops.geluTanh (-z) ^ 2 ∧ Ops.geluTanh z ^ 2 + Ops.geluTanh (-z) ^ 2 ≤ z ^ 2 :=
        by
  set t := Real.tanh (7978845608028654 / 10000000000000000 * (z + 44715 / 1000000 * (z * z * z)))
  have hn : Ops.geluTanh (-z) = -z * (1 - (1 + t) / 2) := by
    rw [Ops.geluTanh_real, show 7978845608028654 / 10000000000000000 * (-z + 44715 / 1000000 * (-z * -z * -z)) =
      -(7978845608028654 / 10000000000000000 * (z + 44715 / 1000000 * (z * z * z))) by ring, Real.tanh_neg]
    ring
  have hp : Ops.geluTanh z = z * ((1 + t) / 2) := by
    rw [Ops.geluTanh_real]
    ring
  have ht : |t| ≤ 1 := (Real.abs_tanh_lt_one _).le
  rw [abs_le] at ht
  rw [hn, hp]
  exact pair_bounds (by linarith [ht.1]) (by linarith [ht.2])

theorem measurable_geluTanh : Measurable (Ops.geluTanh : ℝ → ℝ) := by
  rw [funext Ops.geluTanh_real]
  fun_prop

/-- tanh-approximated GELU: `v/4 ≤ E geluTanh(Z)² ≤ v/2` on any mixing law. -/
noncomputable def geluTanhMoments : ActMoments "gelu_tanh" :=
  pairMoments rfl measurable_geluTanh (fun z => (geluTanh_pair z).1) (fun z => (geluTanh_pair z).2)

/-- Hardswish `z hardsigmoid(z)` (`torch_ops`: `x * hardsigmoid(x)`), `hs(z) + hs(−z) = 1`. -/
theorem hardswish_pair (z : ℝ) :
    z ^ 2 / 2 ≤ (z * Ops.hardSigmoid z) ^ 2 + (-z * Ops.hardSigmoid (-z)) ^ 2 ∧
      (z * Ops.hardSigmoid z) ^ 2 + (-z * Ops.hardSigmoid (-z)) ^ 2 ≤ z ^ 2 := by
  rw [show Ops.hardSigmoid (-z) = 1 - Ops.hardSigmoid z by linarith [hardSigmoid_add_neg z]]
  exact pair_bounds (hardSigmoid_bounds z).1 (hardSigmoid_bounds z).2

/-- Hardswish: `v/4 ≤ E hardswish(Z)² ≤ v/2` on any mixing law. -/
noncomputable def hardswishMoments : ActMoments "hardswish" :=
  pairMoments rfl (measurable_id.mul measurable_hardSigmoid) (fun z => (hardswish_pair z).1)
    (fun z => (hardswish_pair z).2)

/-! ### sin: `E sin(Z)² = (1 − e^(−2v))/2` -/

/-- `e^(−y) ≤ 1 − y + y²/2` for `y ≥ 0` (`(1 + y + y²/2 + y³/6)(1 − y + y²/2) ≥ 1`). -/
theorem exp_neg_le_quad {y : ℝ} (hy : 0 ≤ y) : Real.exp (-y) ≤ 1 - y + y ^ 2 / 2 := by
  have h := Real.sum_le_exp_of_nonneg hy 4
  simp [Finset.sum_range_succ, Nat.factorial] at h
  rw [Real.exp_neg, inv_le_iff_one_le_mul₀ (Real.exp_pos y)]
  nlinarith [mul_le_mul_of_nonneg_right h (by nlinarith [sq_nonneg (y - 1)] : (0 : ℝ) ≤ 1 - y + y ^ 2 / 2),
    pow_nonneg hy 3, pow_nonneg hy 4, pow_nonneg hy 5]

/-- `E sin(Z)² = (1 − e^(−2v))/2` for `Z ~ N(0, v)` (`E cos 2Z = Re φ_Z(2) = e^(−2v)`). -/
theorem gauss_sin_sq (v : NNReal) : ∫ z, Real.sin z ^ 2 ∂gaussianReal 0 v = (1 - Real.exp (-2 * v)) / 2 := by
  have hc : Integrable (fun z : ℝ => Complex.exp (((2 * z : ℝ) : ℂ) * Complex.I)) (gaussianReal 0 v) :=
    (integrable_const (1 : ℝ)).mono' (by fun_prop) (Filter.Eventually.of_forall fun z => by
      rw [Complex.norm_exp_ofReal_mul_I])
  have hcf : charFun (gaussianReal 0 v) 2 = ∫ z,
      Complex.exp (((2 * z : ℝ) : ℂ) * Complex.I) ∂gaussianReal 0 v := by
    rw [charFun_apply_real]
    refine integral_congr_ae (Filter.Eventually.of_forall fun z => ?_)
    simp only
    push_cast
    ring_nf
  have hcos : ∫ z, Real.cos (2 * z) ∂gaussianReal 0 v = Real.exp (-2 * v) := by
    have hre : ∫ z, Real.cos (2 * z) ∂gaussianReal 0 v =
        (∫ z, Complex.exp (((2 * z : ℝ) : ℂ) * Complex.I) ∂gaussianReal 0 v).re := by
      rw [← RCLike.re_to_complex, ← integral_re hc]
      simp only [RCLike.re_to_complex, Complex.exp_ofReal_mul_I_re]
    rw [hre, ← hcf, charFun_gaussianReal,
      show ((2 : ℝ) : ℂ) * ((0 : ℝ) : ℂ) * Complex.I - ((v : ℝ) : ℂ) * ((2 : ℝ) : ℂ) ^ 2 / 2 =
          ((-2 * v : ℝ) : ℂ) by
        push_cast; ring, Complex.exp_ofReal_re]
  have hci : Integrable (fun z : ℝ => Real.cos (2 * z)) (gaussianReal 0 v) :=
    (integrable_const (1 : ℝ)).mono' (by fun_prop) (Filter.Eventually.of_forall fun z => by
      rw [Real.norm_eq_abs]; exact Real.abs_cos_le_one _)
  have e : ∀ z : ℝ, Real.sin z ^ 2 = 1 / 2 - Real.cos (2 * z) / 2 := fun z => by
    rw [Real.sin_sq, Real.cos_sq]
    ring
  simp_rw [e]
  rw [integral_sub (integrable_const _) (hci.div_const 2), integral_div (2 : ℝ) (fun z => Real.cos (2 * z)), hcos]
  simp
  ring

/-- sin on `N(0, v)`: `λ v ≤ E sin(Z)² + λ² v²` for `λ ∈ [0, 1]` (`e^(−2v) ≤ e^(−2λv) ≤ 1 −
    2λv + 2λ²v²`). -/
theorem gauss_sin_quad (l : ℝ) (hl0 : 0 ≤ l) (hl1 : l ≤ 1) (v : NNReal) :
    l * 1 * v ≤ ∫ z, Real.sin z ^ 2 ∂gaussianReal 0 v + l ^ 2 * 1 * (v : ℝ) ^ 2 := by
  rw [gauss_sin_sq]
  have hv : (0 : ℝ) ≤ v := v.2
  have h1 : Real.exp (-2 * v) ≤ Real.exp (-(2 * l * v)) := Real.exp_le_exp.mpr (by nlinarith)
  have h2 := exp_neg_le_quad (by positivity : 0 ≤ 2 * l * (v : ℝ))
  nlinarith

theorem sin_sq_le (z : ℝ) : Real.sin z ^ 2 ≤ 1 * z ^ 2 := by
  rw [one_mul]
  exact Real.sin_sq_le_sq

/-- sin: `E sin(Z)² ≤ v` on any input, `≥ quadLo(1, 1, T) E_ρ v = max(1 − T, 1/(1 + T)²) E_ρ v` on mixing laws
    with `MixRatio T` (`gauss_sin_quad`). -/
noncomputable def sinMoments : ActMoments "sin" :=
  quadMoments (φ := Real.sin) (by simp [actBoundedFns, Gen.act]) rfl Real.measurable_sin sin_sq_le
    (fun v => (gauss_sq_le Real.measurable_sin sin_sq_le v).2) one_pos zero_le_one gauss_sin_quad

end TensorEngine.AbsInt
