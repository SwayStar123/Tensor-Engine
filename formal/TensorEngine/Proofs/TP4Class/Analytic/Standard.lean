import TensorEngine.Proofs.TP4Class.Analytic.Witnesses

noncomputable section
namespace TensorEngine.TP4Class.Analytic

open Filter MeasureTheory ProbabilityTheory Programs
open scoped BigOperators Topology

variable {k d : ℕ}

def FiniteSecondLimit (s : Statistic k d) : Prop :=
  (∀ᶠ n in atTop, Integrable (fun z => s n z ^ 2) (drawLaw k d n)) ∧
    ∃ a : ℝ, Tendsto (fun n => ∫ z, s n z ^ 2 ∂drawLaw k d n) atTop (𝓝 a)

def PolySlope (u : Routine d) : Prop :=
  ∀ t, ∃ (C : ℝ) (m : ℕ), ∀ z, |deriv (u.loss t) z| ≤ C * (1 + |z|) ^ m

section

open Programs.NoRank.Initial

/-- A finite collection of tight coordinates stays in a common cube with high probability. -/
private theorem tight_fin_norm {m : ℕ} {v : ∀ n, Draw k d n → Fin m → ℝ}
    (h : ∀ i, Tight (drawLaw k d) (fun n z => |v n z i|)) :
    Tight (drawLaw k d) (fun n z => ‖v n z‖) := by
  classical
  refine Tight.mono (Eventually.of_forall fun n z => ?_)
    (Tight.sum Finset.univ fun i _ => h i)
  have h0 : 0 ≤ ∑ i, |v n z i| := Finset.sum_nonneg fun i _ => abs_nonneg _
  refine (pi_norm_le_iff_of_nonneg h0).2 fun i => ?_
  rw [Real.norm_eq_abs]
  exact Finset.single_le_sum (fun j _ => abs_nonneg (v n z j)) (Finset.mem_univ i)

/-- A continuous scalar read is bounded on each parameter cube. -/
private theorem tight_continuous_read {m : ℕ} {v : ∀ n, Draw k d n → Fin m → ℝ}
    (hv : Tight (drawLaw k d) (fun n z => ‖v n z‖)) {f : (Fin m → ℝ) → ℝ}
    (hf : Continuous f) : Tight (drawLaw k d) (fun n z => |f (v n z)|) := by
  intro δ hδ
  obtain ⟨R, hR⟩ := hv δ hδ
  obtain ⟨B, hB⟩ := ((isCompact_closedBall (0 : Fin m → ℝ) |R|).image hf.abs).bddAbove
  refine ⟨B, hR.mono fun n hn => (measure_mono ?_).trans hn⟩
  intro z hz
  change B < |f (v n z)| at hz
  change R < ‖v n z‖
  by_contra! h
  have hzball : v n z ∈ Metric.closedBall (0 : Fin m → ℝ) |R| := by
    rw [Metric.mem_closedBall, dist_zero_right]
    exact h.trans (le_abs_self R)
  exact (not_lt_of_ge (hB (Set.mem_image_of_mem _ hzball))) hz

/-- The executed array law is the master theorem's centred identity-covariance law. -/
private theorem drawLaw_identity (n : ℕ) :
    drawLaw k d n = IV.ivLaw k n (0 : Fin (d + 1) → ℝ) 1 := by
  have hrow : IV.ivRow (0 : Fin (d + 1) → ℝ) 1 = stdPi (d + 1) := by
    rw [IV.ivRow, WithLp.toLp_zero, multivariateGaussian_zero_one, ← map_pi_eq_stdGaussian,
      Measure.map_map (WithLp.measurable_ofLp _ _) (WithLp.measurable_toLp _ _)]
    change (stdPi (d + 1)).map (WithLp.ofLp ∘ WithLp.toLp 2) = _
    have hid : (WithLp.ofLp ∘ WithLp.toLp 2) = (id : (Fin (d + 1) → ℝ) → _) := rfl
    rw [hid, Measure.map_id]
  simp only [drawLaw, IV.ivLaw, hrow, Limits.weightLaw, stdPi]

/-- Tight inputs can be substituted into a regular readout, including continuous scalar-only moments. -/
private theorem tight_program_readout {K : ℕ} (j : ℕ) :
    ∀ {m : ℕ} (P : Program k (d + 1) m), SmoothThrough P K j →
      ∀ (a : ∀ n, Draw k d n → Fin m → ℝ),
        (∀ i, Tight (drawLaw k d) (fun n z => |a n z i|)) →
        ∀ (o : Readout m (d + 1) K), o.Regular →
          Tight (drawLaw k d) (fun n z => |P.eval o (a n z) z|) := by
  induction j with
  | zero =>
    intro m P hP a ha o ho
    have hψ (b : ℕ) (hb : b ≤ K) : Joint (P.ψ b) :=
      (hP.2 b hb).resolve_right fun h => (Nat.not_lt_zero b) h.1
    obtain ⟨hcont, hcube⟩ := iv_readout_uniform P
      (0 : Fin (d + 1) → ℝ) 1 hP.1 hψ o ho
    have ha' := tight_fin_norm ha
    have hlim := tight_continuous_read ha' hcont
    have herr : Tight (drawLaw k d) (fun n z =>
        |P.eval o (a n z) z - P.limit 0 1 o (a n z)|) := by
      intro δ hδ
      have hhalf : 0 < δ / 2 := ENNReal.half_pos hδ.ne'
      obtain ⟨R, hR⟩ := ha' (δ / 2) hhalf
      have hc := Rate.rateIdeal_summableRate.null (hcube |R| (abs_nonneg R) 1 one_pos)
      refine ⟨1, ?_⟩
      filter_upwards [hR, hc.eventually (gt_mem_nhds hhalf)] with n hn hgood
      let E : Set (Draw k d n) := {z | ∃ c : Fin m → ℝ, ‖c‖ ≤ |R| ∧
        1 < |P.eval o c z - P.limit 0 1 o c|}
      have hE : drawLaw k d n E ≤ δ / 2 := by
        rw [drawLaw_identity]
        exact hgood.le
      refine (measure_mono (t := {z | R < ‖a n z‖} ∪ E) ?_).trans
        ((measure_union_le _ _).trans ((add_le_add hn hE).trans (ENNReal.add_halves δ).le))
      intro z hz
      by_cases h : R < ‖a n z‖
      · exact Or.inl h
      · exact Or.inr ⟨a n z, (le_of_not_gt h).trans (le_abs_self R), hz⟩
    refine Tight.mono (Eventually.of_forall fun n z => ?_) (herr.add hlim)
    simpa only [sub_add_cancel] using
      abs_add_le (P.eval o (a n z) z - P.limit 0 1 o (a n z)) (P.limit 0 1 o (a n z))
  | succ j ih =>
    intro m P hP a ha o ho
    by_cases hb : j ≤ K ∧ ParameterOnly (P.ψ j)
    · obtain ⟨hfree, hreg⟩ := freeMoment_smooth P hP
      obtain ⟨F, hF, hread⟩ := hb.2
      have hsnoc (s : Statistic k d) (hs : Tight (drawLaw k d) (fun n z => |s n z|)) :
          ∀ i, Tight (drawLaw k d) (fun n z => |(Fin.snoc (α := fun _ => ℝ) (a n z) (s n z) i : ℝ)|) := by
        intro i
        refine Fin.lastCases (motive := fun i => Tight (drawLaw k d)
          (fun n z => |(Fin.snoc (α := fun _ => ℝ) (a n z) (s n z) i : ℝ)|)) ?_ (fun i => ?_) i
        · simpa only [Fin.snoc_last] using hs
        · simpa only [Fin.snoc_castSucc] using ha i
      let b (n : ℕ) (z : Draw k d n) := P.momentAt K (a n z) z
      have he (n : ℕ) (hn : 0 < n) (z : Draw k d n) :=
        freeMoment_eval P hb.1 ⟨F, hF, hread⟩ hn z (a n z)
      have hprev (i : Fin j) : Tight (drawLaw k d) (fun n z => |b n z i|) := by
        let oi : Readout m (d + 1) K := .moment ⟨i, Nat.lt_succ_of_le (i.isLt.le.trans hb.1)⟩
        refine Tight.mono ?_ (ih (P.freeMoment j) hfree (fun n z => Fin.snoc (a n z) 0)
          (hsnoc (fun _ _ => 0) (by simpa only [abs_zero] using tight_const (μ := drawLaw k d) 0))
          oi.ignoreExtra (hreg oi trivial))
        filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
        intro z
        exact le_of_eq (congrArg abs ((he n hn z).1 0 i i.isLt).symm)
      have hargs : Tight (drawLaw k d) (fun n z =>
          ‖Fin.append (a n z) (fun i : Fin j => b n z i)‖) := by
        apply tight_fin_norm
        intro i
        induction i using Fin.addCases with
        | left i => simpa only [Fin.append_left] using ha i
        | right i => simpa only [Fin.append_right] using hprev i
      have hbT : Tight (drawLaw k d) (fun n z => |b n z j|) := by
        refine Tight.mono ?_ (tight_continuous_read hargs hF)
        filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
        intro z
        have hb_eq : b n z j = F (Fin.append (a n z) (fun i : Fin j => b n z i)) := by
          change IV.momV (fixed P.ψ (a n z)) z.1 (P.rows K (a n z) z) j = _
          rw [IV.momV_eq (ψ := fixed P.ψ (a n z)) z.1 (P.rows K (a n z) z) j, dif_pos hb.1]
          simp only [fixed, hread, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
          exact mul_div_cancel_left₀ _ (Nat.cast_ne_zero.mpr hn.ne')
        exact le_of_eq (congrArg abs hb_eq)
      refine Tight.mono ?_ (ih (P.freeMoment j) hfree (fun n z => Fin.snoc (a n z) (b n z j))
        (hsnoc (fun n z => b n z j) hbT) o.ignoreExtra (hreg o ho))
      filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
      intro z
      exact le_of_eq (congrArg abs ((he n hn z).2 o).symm)
    · refine ih P ⟨hP.1, fun b hK => ?_⟩ a ha o ho
      rcases hP.2 b hK with h | ⟨hlt, h⟩
      · exact Or.inl h
      · have hne : b ≠ j := fun e => hb ⟨e ▸ hK, e ▸ h⟩
        exact Or.inr ⟨by omega, h⟩

end

/-- Weak convergence controls the tails outside sufficiently large bounded intervals. -/
private theorem tight_of_logit_law {s : Statistic k d} {law : ProbabilityMeasure (Input d → ℝ)}
    {g : (Input d → ℝ) → ℝ} (h : TendstoInDistribution s atTop g (drawLaw k d) law) :
    Tight (drawLaw k d) (fun n z => |s n z|) := by
  intro δ hδ
  let E (j : ℕ) : Set ℝ := {x | (j : ℝ) ≤ |x|}
  have hclosed (j : ℕ) : IsClosed (E j) := isClosed_le continuous_const continuous_abs
  have hanti : Antitone E := fun i j hij x hx =>
    (Nat.cast_le.mpr hij : (i : ℝ) ≤ j).trans hx
  have hEmpty : (⋂ j, E j) = ∅ := by
    ext x
    simp only [Set.mem_iInter, E, Set.mem_setOf_eq, Set.mem_empty_iff_false, iff_false]
    intro hx
    obtain ⟨j, hj⟩ := exists_nat_gt |x|
    exact (not_le_of_gt hj) (hx j)
  have htail := tendsto_measure_iInter_atTop (μ := (law : Measure (Input d → ℝ)).map g)
    (fun j => (hclosed j).measurableSet.nullMeasurableSet) hanti
  rw [hEmpty, measure_empty] at htail
  obtain ⟨j, hj⟩ := ((htail ⟨0, measure_ne_top _ _⟩).eventually (gt_mem_nhds hδ)).exists
  have hls := ProbabilityMeasure.limsup_measure_closed_le_of_tendsto h.tendsto (hclosed j)
  have hev : ∀ᶠ n in atTop, (drawLaw k d n).map (s n) (E j) < δ :=
    eventually_lt_of_limsup_lt (hls.trans_lt hj)
  refine ⟨j, hev.mono fun n hn => ?_⟩
  rw [Measure.map_apply_of_aemeasurable (h.forall_aemeasurable n) (hclosed j).measurableSet] at hn
  exact (measure_mono (fun z (hz : (j : ℝ) < |s n z|) => hz.le)).trans hn.le

/-- A positive width exponent gives a vanishing deterministic scale. -/
private theorem widthScale_tendsto {e : ℝ} (he : 0 < e) :
    Tendsto (fun n => widthScale n e) atTop (𝓝 0) :=
  (tendsto_rpow_neg_atTop he).comp tendsto_natCast_atTop_atTop

/-- Both kinds of external register are tight, including initial logits on the Gaussian face. -/
private theorem tight_register (N : Network k d) (hφ : Smooth N.act) (hi : N.param.InitStable)
    (a : Register d) : Tight (drawLaw k d) (fun n z => |a.value N n z|) := by
  cases a with
  | scale e he =>
    rcases eq_or_lt_of_le he with h | h
    · subst e
      simpa [Register.value, widthScale] using tight_const (μ := drawLaw k d) 1
    · refine Tight.mono ?_ (tight_const (μ := drawLaw k d) 1)
      have hscale : Tendsto (fun n => |widthScale n e|) atTop (𝓝 0) := by
        simpa only [abs_zero] using (widthScale_tendsto h).abs
      exact (hscale.eventually (gt_mem_nhds (zero_lt_one : (0 : ℝ) < 1))).mono
        fun _ hn _ => hn.le
  | initial ξ =>
    obtain ⟨law, h, _⟩ := initial_law N hφ hi
    exact tight_of_logit_law ((h 1 (fun _ => ξ)).continuous_comp
      (g := fun v : Fin 1 → ℝ => v 0) (continuous_apply 0))

/-- A vanishing marginal tail rules out an almost-sure eventual positive lower bound. -/
private theorem not_starLower_of_tails (N : Network k d) (s : Statistic k d)
    (h : ∀ ε : ℝ, 0 < ε → Tendsto (fun n => drawLaw k d n {z | ε ≤ |s n z|}) atTop (𝓝 0)) :
    ¬ StarLower N s := by
  rintro ⟨A, hA⟩
  let E (j m : ℕ) : Set (Samples k d) :=
    {z | ∀ n ≥ m, 1 / ((j : ℝ) + 1) ≤ |s n (z n)|}
  have hE (j m : ℕ) : widthLaw k d (E j m) = 0 := by
    let B (n : ℕ) : Set (Draw k d n) := {z | 1 / ((j : ℝ) + 1) ≤ |s n z|}
    have hB (n : ℕ) (hn : m ≤ n) : widthLaw k d (E j m) ≤ drawLaw k d n (B n) := by
      let C := toMeasurable (drawLaw k d n) (B n)
      have hC : B n ⊆ C := subset_toMeasurable _ _
      calc
        widthLaw k d (E j m) ≤ widthLaw k d ((fun z : Samples k d => z n) ⁻¹' C) :=
          measure_mono fun z hz => hC (hz n hn)
        _ = drawLaw k d n C :=
          (measurePreserving_eval_infinitePi (drawLaw k d) n).measure_preimage
            (measurableSet_toMeasurable _ _).nullMeasurableSet
        _ = drawLaw k d n (B n) := measure_toMeasurable _
    apply nonpos_iff_eq_zero.mp
    by_contra! hpos
    have hsmall := (h (1 / ((j : ℝ) + 1)) (by positivity)).eventually (gt_mem_nhds hpos)
    obtain ⟨n, hn, hsmall'⟩ := ((eventually_ge_atTop m).and hsmall).exists
    exact (not_lt_of_ge (hB n hn)) hsmall'
  have hnull : widthLaw k d (⋃ j : ℕ, ⋃ m : ℕ, E j m) = 0 :=
    measure_iUnion_null fun j => measure_iUnion_null (hE j)
  have havoid : ∀ᵐ z ∂widthLaw k d, z ∉ ⋃ j : ℕ, ⋃ m : ℕ, E j m :=
    ae_iff.2 (by simpa only [not_not, Set.setOf_mem_eq] using hnull)
  have hfalse : ∀ᵐ _z ∂widthLaw k d, False := by
    filter_upwards [hA, havoid] with z hz hno
    obtain ⟨j, hj⟩ := exists_nat_one_div_lt hz.1
    obtain ⟨m, hm⟩ := eventually_atTop.1 hz.2
    exact hno (Set.mem_iUnion.2 ⟨j, Set.mem_iUnion.2
      ⟨m, fun n hn => hj.le.trans (hm n hn)⟩⟩)
  have huniv : widthLaw k d Set.univ = 0 := by simpa using (ae_iff.1 hfalse)
  simpa [widthLaw] using huniv

/-- A positive hidden rate gives vanishing displacement in probability even on the GP boundary [MP:384–409, 612–618]. -/
theorem positive_r_no_learning (N : Network k d) (hφ : Smooth N.act) (hp : N.param.Pseudostable)
    (hr : 0 < N.param.r) :
    (∀ (kind : Feature) (u : Routine d) t l ξ (ε : ℝ), 0 < ε →
      Tendsto (fun n => drawLaw k d n {z | ε ≤ Soundness.rms (change N kind u t l ξ z)})
        atTop (𝓝 0)) ∧ ∀ l, ¬ Moves N .post .displacement l := by
  have htail (kind : Feature) (u : Routine d) (t : ℕ) (l : Layer k) (ξ : Input d)
      (ε : ℝ) (hε : 0 < ε) :
      Tendsto (fun n => drawLaw k d n {z | ε ≤ Soundness.rms (change N kind u t l ξ z)})
        atTop (𝓝 0) := by
    have hl : 0 < prefixRate N.param l := by
      change 0 < (Finset.univ.filter (· ≤ l)).inf' ⟨l, by simp⟩ N.param.layerR
      refine lt_of_lt_of_le hr ((Finset.le_inf'_iff _ _).2 fun i _ => ?_)
      exact Finset.inf'_le _ (Finset.mem_univ i)
    let e := 2 * prefixRate N.param l
    let s : Statistic k d := fun _ z => Soundness.rms (change N kind u t l ξ z) ^ 2
    obtain ⟨m, K, a, P, o, hφP, hψP, ho, heval⟩ := encode_hidden_change N hφ hp u t kind l ξ
    have ht : Tight (drawLaw k d) (fun n z => |normalized s e n z|) := by
      refine Tight.mono ?_ (tight_program_readout (K + 1) P
        ⟨fun j _ => hφP j, fun j hj => (hψP j).imp id (fun h => ⟨Nat.lt_succ_of_le hj, h⟩)⟩
        (fun n z i => (a i).value N n z) (fun i => tight_register N hφ hp.1 (a i)) o ho)
      filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
      intro z
      exact le_of_eq (congrArg abs (heval n hn z))
    apply tendsto_order.2
    refine ⟨fun δ hδ => (not_lt_zero' hδ).elim, ?_⟩
    intro δ hδ
    obtain ⟨δ', hδ', hlt⟩ := exists_between hδ
    obtain ⟨B, hB⟩ := ht δ' hδ'
    have hd : Tendsto (fun n => widthScale n e * |B|) atTop (𝓝 0) := by
      simpa only [zero_mul] using (widthScale_tendsto (mul_pos two_pos hl)).mul_const |B|
    filter_upwards [hB, hd.eventually (gt_mem_nhds (pow_pos hε 2)),
      eventually_gt_atTop (0 : ℕ)] with n hn hsmall hnpos
    refine ((measure_mono (t := {z | B < |normalized s e n z|}) ?_).trans hn).trans_lt hlt
    intro z hz
    change ε ≤ Soundness.rms (change N kind u t l ξ z) at hz
    change B < |s n z / widthScale n e|
    have hs : 0 < widthScale n e := Real.rpow_pos_of_pos (Nat.cast_pos.mpr hnpos) _
    by_contra! h
    have hdiv : s n z / widthScale n e ≤ B := (le_abs_self _).trans h
    have hcontra : ε ^ 2 < ε ^ 2 := calc
      ε ^ 2 ≤ s n z := pow_le_pow_left₀ hε.le hz 2
      _ ≤ B * widthScale n e := (div_le_iff₀ hs).mp hdiv
      _ ≤ widthScale n e * |B| := by
        rw [mul_comm (widthScale n e)]
        exact mul_le_mul_of_nonneg_right (le_abs_self B) hs.le
      _ < ε ^ 2 := hsmall
    exact (lt_irrefl _) hcontra
  refine ⟨htail, fun l hm => ?_⟩
  obtain ⟨u, t, _, ξ, hlow⟩ := hm
  refine not_starLower_of_tails N (fun _ z => Soundness.rms (change N .post u t l ξ z)) ?_ hlow
  intro ε hε
  have hrms (n : ℕ) (z : Draw k d n) : |Soundness.rms (change N .post u t l ξ z)| =
      Soundness.rms (change N .post u t l ξ z) := abs_of_nonneg (Soundness.rms_nonneg _)
  simpa only [hrms] using htail .post u t l ξ ε hε

/-- SP logit squares have convergent expectations for polynomially bounded slopes [TP4:895–898]. -/
theorem standard_poly_moments (k d : ℕ) [NeZero d] (c : ℝ) (hc : 1 ≤ c) (φ : ℝ → ℝ)
    (hφ : Smooth φ) (u : Routine d) (hu : PolySlope u) (t : ℕ) (ξ : Input d) :
    FiniteSecondLimit (logits (model (standard (k + 1) c) d φ) u t ξ) := by
  sorry

/-- A bounded-slope single-step loss already detects every supercritical SP rate [TP4:895–898]. -/
theorem standard_fast_witness (k d : ℕ) [NeZero d] (c : ℝ) (hc : c < 1) :
    ∀ᶠ φ in paperActivations, ∃ (u : Routine d) (ξ : Input d), 0 < u.η ∧ ξ ≠ 0 ∧
      (∀ t z, |deriv (u.loss t) z| ≤ 1) ∧ ¬ FiniteSecondLimit (logits (model (standard (k + 1) c) d φ) u 1 ξ) := by
  sorry

/-- TP4 Thm 4.1, the necessary rate for all C¹ routines and its kernel and feature conclusions [TP4:895–898]. -/
theorem standard_parametrization (k d : ℕ) [NeZero d] (c : ℝ) :
    ∀ᶠ φ in paperActivations, let N := model (standard (k + 1) c) d φ
      ((∀ u t ξ, FiniteSecondLimit (logits N u t ξ)) → 1 ≤ c) ∧
      ((∀ u, PolySlope u → ∀ t ξ, FiniteSecondLimit (logits N u t ξ)) ↔ 1 ≤ c) ∧
      (1 ≤ c → KernelRegime N ∧ ∀ l, ¬ Moves N .post .displacement l) := by
  by_cases hc : 1 ≤ c
  · filter_upwards [smooth_paper] with φ hφ
    have hp := (standard_stable_iff (L := k + 1) c).2 hc
    have hr := (standard_positive_rate hp).2
    exact ⟨fun _ => hc, ⟨fun _ => hc, fun _ => standard_poly_moments k d c hc φ hφ⟩,
      fun _ => ⟨⟨_, positive_r_kernel _ hφ hp hr⟩, (positive_r_no_learning _ hφ hp hr).2⟩⟩
  · filter_upwards [standard_fast_witness k d c (lt_of_not_ge hc)] with φ h
    obtain ⟨u, ξ, _, _, hb, bad⟩ := h
    have hu : PolySlope u := fun t => ⟨1, 0, fun z => by simpa using hb t z⟩
    exact ⟨fun H => (bad (H u 1 ξ)).elim,
      ⟨fun H => (bad (H u hu 1 ξ)).elim, fun h' => (hc h').elim⟩, fun h' => (hc h').elim⟩

/-- The uniform edge reaches the independent-width stability boundary at its NTP endpoint. -/
theorem uniform_stability_iff (k d : ℕ) [NeZero d] {t : ℝ} (ht : t ∈ Set.Icc (0 : ℝ) (1 / 2)) :
    ∀ᶠ φ in paperActivations, Stable (model (uniform (k + 1) t) d φ) ↔ t < 1 / 2 := by
  obtain ⟨hu, hr⟩ := uniform_spec (L := k + 1) ht
  have hs := (uniform_readout_costs hu).2.1
  filter_upwards [stability_iff (uniform (k + 1) t) d] with φ h
  rw [h, hs, hr]
  exact ⟨fun h' => by linarith [h'.2], fun h' => ⟨hu.1, by linarith⟩⟩

/-- NTP retains its Gaussian kernel dynamics on the excluded face [MP:384–409, 725–736]. -/
theorem ntp_boundary_kernel (k d : ℕ) [NeZero d] :
    ∀ᶠ φ in paperActivations, let N := model (ntp (k + 1)) d φ
      ¬ Stable N ∧ KernelRegime N := by
  have ht : (1 / 2 : ℝ) ∈ Set.Icc (0 : ℝ) (1 / 2) := ⟨by norm_num, le_rfl⟩
  obtain ⟨hu, hr⟩ := uniform_spec (L := k + 1) ht
  filter_upwards [uniform_stability_iff k d ht, smooth_paper] with φ hb hφ
  rw [← uniform_half (L := k + 1)]
  exact ⟨fun hs => (lt_irrefl _) (hb.mp hs), _, positive_r_kernel _ hφ hu.1 (by show 0 < (uniform (k + 1) (1 / 2)).r; linarith [hr])⟩

end TensorEngine.TP4Class.Analytic
