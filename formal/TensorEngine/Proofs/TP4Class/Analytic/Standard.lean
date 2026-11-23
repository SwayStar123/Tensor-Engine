import Mathlib.Analysis.Normed.Group.FunctionSeries
import TensorEngine.Proofs.CLT.GaussianMixture
import TensorEngine.Proofs.Programs.Univ.Cavity.Theta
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

/-- A represented statistic has tight marginals, including on the critical readout face. -/
theorem represented_tight (N : Network k d) (hφ : Smooth N.act) (hi : N.param.InitStable)
    {s : Statistic k d} (hs : Represented N s) : Tight (drawLaw k d) (fun n z => |s n z|) := by
  obtain ⟨m, K, a, P, o, hφP, hψP, ho, heval⟩ := hs
  refine Tight.mono ?_ (tight_program_readout (K + 1) P
    ⟨fun j _ => hφP j, fun j hj => (hψP j).imp id (fun h => ⟨Nat.lt_succ_of_le hj, h⟩)⟩
    (fun n z i => (a i).value N n z) (fun i => tight_register N hφ hi (a i)) o ho)
  filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
  intro z
  exact le_of_eq (congrArg abs (heval n hn z))

/-- A vanishing marginal tail rules out an almost-sure eventual positive lower bound. -/
private theorem not_uniformLower_of_tails (N : Network k d) (s : Statistic k d)
    (h : ∀ ε : ℝ, 0 < ε → Tendsto (fun n => drawLaw k d n {z | ε ≤ |s n z|}) atTop (𝓝 0)) :
    ¬ UniformLower N s := by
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
        atTop (𝓝 0)) ∧ ∀ l, ¬ UniformMoves N .post .displacement l := by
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
    have ht : Tight (drawLaw k d) (fun n z => |normalized s e n z|) :=
      represented_tight N hφ hp.1 (encode_hidden_change N hφ hp u t kind l ξ)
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
  refine not_uniformLower_of_tails N (fun _ z => Soundness.rms (change N .post u t l ξ z)) ?_ hlow
  intro ε hε
  have hrms (n : ℕ) (z : Draw k d n) : |Soundness.rms (change N .post u t l ξ z)| =
      Soundness.rms (change N .post u t l ξ z) := abs_of_nonneg (Soundness.rms_nonneg _)
  simpa only [hrms] using htail .post u t l ξ ε hε

/-- Clipping the square turns weak convergence into a Cauchy estimate on its expectations. -/
private theorem secondLimit_of_fourth {s : Statistic k d} {law : ProbabilityMeasure (Input d → ℝ)}
    {g : (Input d → ℝ) → ℝ} (h : TendstoInDistribution s atTop g (drawLaw k d) law)
    (h₂ : ∀ᶠ n in atTop, Integrable (fun z => s n z ^ 2) (drawLaw k d n))
    {C : ℝ} (h₄ : ∀ᶠ n in atTop, Integrable (fun z => s n z ^ 4) (drawLaw k d n) ∧
      (∫ z, s n z ^ 4 ∂drawLaw k d n) ≤ C) : FiniteSecondLimit s := by
  refine ⟨h₂, cauchySeq_tendsto_of_complete ?_⟩
  rw [Metric.cauchySeq_iff]
  intro ε hε
  let R := (|C| + 1) / (ε / 4)
  have hR : 0 < R := by
    dsimp [R]
    positivity
  have hsmall : C / R < ε / 4 := (div_lt_iff₀ hR).2 (by
    dsimp [R]
    rw [mul_comm (ε / 4), div_mul_cancel₀ (|C| + 1) (by positivity : ε / 4 ≠ 0)]
    linarith [le_abs_self C])
  let f : BoundedContinuousFunction ℝ ℝ := BoundedContinuousFunction.ofNormedAddCommGroup
    (fun x : ℝ => min (x ^ 2) R) ((continuous_id.pow 2).min continuous_const) R
    (fun x => by
      rw [Real.norm_eq_abs, abs_of_nonneg (le_min (sq_nonneg x) hR.le)]
      exact min_le_right _ _)
  let I (n : ℕ) := ∫ z, s n z ^ 2 ∂drawLaw k d n
  let J (n : ℕ) := ∫ z, f (s n z) ∂drawLaw k d n
  have hfint (n : ℕ) : Integrable (fun z => f (s n z)) (drawLaw k d n) :=
    (integrable_const R).mono' ((f.continuous.measurable.comp_aemeasurable (h.forall_aemeasurable n)).aestronglyMeasurable)
      (ae_of_all _ fun z => by
        change ‖min ((s n z) ^ 2) R‖ ≤ R
        rw [Real.norm_eq_abs, abs_of_nonneg (le_min (sq_nonneg _) hR.le)]
        exact min_le_right _ _)
  have hgap : ∀ᶠ n in atTop, 0 ≤ I n - J n ∧ I n - J n ≤ C / R := by
    filter_upwards [h₂, h₄] with n h2 h4
    refine ⟨sub_nonneg.mpr (integral_mono (hfint n) h2 (fun z => min_le_left _ _)), ?_⟩
    apply (le_div_iff₀ hR).2
    change ((∫ z, s n z ^ 2 ∂drawLaw k d n) - (∫ z, f (s n z) ∂drawLaw k d n)) * R ≤ C
    rw [← integral_sub h2 (hfint n), ← integral_mul_const]
    refine (integral_mono ((h2.sub (hfint n)).mul_const R) h4.1 fun z => ?_).trans h4.2
    change (s n z ^ 2 - min (s n z ^ 2) R) * R ≤ s n z ^ 4
    rcases le_total (s n z ^ 2) R with hx | hx
    · rw [min_eq_left hx, sub_self, zero_mul]
      positivity
    · rw [min_eq_right hx]
      nlinarith [sq_nonneg R, mul_nonneg (sq_nonneg (s n z)) (sub_nonneg.mpr hx)]
  have hJ : Tendsto J atTop (𝓝 (∫ x, f (g x) ∂law)) := by
    exact ((tendstoInDistribution_iff_forall_integral_rclike_tendsto ℝ
      h.forall_aemeasurable h.aemeasurable_limit).1 h) f
  obtain ⟨M, hM⟩ := Metric.cauchySeq_iff.1 hJ.cauchySeq (ε / 2) (by positivity)
  obtain ⟨N, hN⟩ := eventually_atTop.1 hgap
  refine ⟨max M N, fun i hi j hj => ?_⟩
  have hclose := hM i ((le_max_left M N).trans hi) j ((le_max_left M N).trans hj)
  rw [Real.dist_eq, abs_lt] at hclose
  have hi' := hN i ((le_max_right M N).trans hi)
  have hj' := hN j ((le_max_right M N).trans hj)
  change dist (I i) (I j) < ε
  rw [Real.dist_eq, abs_lt]
  constructor <;> linarith only [hclose.1, hclose.2, hi'.1, hi'.2, hj'.1, hj'.2, hsmall, hε]

/-- A prescribed gradient sequence is executed by affine losses on the same samples. -/
private def prescribedSlopes (η : ℝ) (xs : ℕ → Input d) (v : ℕ → ℝ) : Routine d where
  η := η
  sample := xs
  loss j x := v j * x
  diff j x := ((hasDerivAt_id' x).const_mul (v j)).differentiableAt
  continuousGrad j := by
    simpa only [deriv_const_mul_id'] using (continuous_const : Continuous (fun _ : ℝ => v j))

/-- Replaying the gradients observed on one draw reproduces every weight on that draw. -/
private theorem replay_slopes (N : Network k d) (u : Routine d) {n : ℕ} (z : Draw k d n) (t : ℕ) :
    let v := prescribedSlopes u.η u.sample (fun j => predictionGradient N u j n z)
    state N v t z = state N u t z := by
  let v := prescribedSlopes u.η u.sample (fun j => predictionGradient N u j n z)
  change state N v t z = state N u t z
  induction t with
  | zero => rfl
  | succ j ih =>
    change (state N v j z).step N.act N.param v j = (state N u j z).step N.act N.param u j
    rw [ih]
    simp only [Weights.step, v, prescribedSlopes, deriv_const_mul_id, predictionGradient, logits]

open private initTestMean continuous_initFeature from TensorEngine.Proofs.TP4Class.Analytic.Program
open private refresh_readout_mp refreshed_initial_logit continuous_logits from
  TensorEngine.Proofs.TP4Class.Analytic.Kernel

/-- Jensen reduces powers of the conditional readout variance to a single untrained row test. -/
private theorem initial_variance_moments (N : Network k d) (hφ : Smooth N.act)
    (hi : N.param.InitStable) (ξ : Input d) (p : ℕ) (hp : 0 < p) :
    let x (n : ℕ) (z : Draw k d n) := (initWeights N.param z).x N.act ξ (Fin.last k)
    let Q (n : ℕ) (z : Draw k d n) := (∑ i, x n z i ^ 2) / n
    ∃ B : ℝ, ∀ n > 0, Integrable (fun z => Q n z ^ p) (drawLaw k d n) ∧
      (∫ z, Q n z ^ p ∂drawLaw k d n) ≤ B := by
  let x (n : ℕ) (z : Draw k d n) := (initWeights N.param z).x N.act ξ (Fin.last k)
  let Q (n : ℕ) (z : Draw k d n) := (∑ i, x n z i ^ 2) / n
  let A (n : ℕ) (z : Draw k d n) := (∑ i, (x n z i ^ p) ^ 2) / n
  obtain ⟨_, _, hact⟩ := hφ.2 N.act (by simp)
  have htest (q : ℕ) : GenX.Plx (fun u : Fin 1 → ℝ => N.act (u 0) ^ q) := by
    induction q with
    | zero => simpa only [pow_zero] using (GenX.plx_const (m := 1) 1)
    | succ q ih => simpa only [pow_succ] using ih.mul (LocPL.of_pl hact)
  obtain ⟨b, _, hA, hlim⟩ := initTestMean N hφ hi ξ (Fin.last k) (fun a => N.act a ^ p) (htest p)
  change ∀ n, Integrable (A n) (drawLaw k d n) at hA
  change Tendsto (fun n => ∫ z, |A n z - b| ∂drawLaw k d n) atTop (𝓝 0) at hlim
  obtain ⟨D, hD⟩ := hlim.bddAbove_range
  refine ⟨D + b, fun n hn => ?_⟩
  have hJ (z : Draw k d n) : Q n z ^ p ≤ A n z := by
    have hpw (a : ℝ) : |a| ^ (2 * p) = (a ^ p) ^ 2 := by
      rw [Nat.mul_comm 2 p, pow_mul, ← abs_pow, sq_abs]
    simpa only [Q, A, ip, StableDeg.mom, hpw, pow_two] using StableDeg.ip_pow_le_mom (x n z) hp
  have hQm : Measurable (Q n) := (Finset.measurable_sum _ fun i _ =>
    (continuous_initFeature N hφ ξ n (Fin.last k) i).measurable.pow_const 2).div_const _
  have hQi : Integrable (fun z => Q n z ^ p) (drawLaw k d n) := by
    refine (hA n).mono' (hQm.pow_const p).aestronglyMeasurable (ae_of_all _ fun z => ?_)
    have hpos : 0 ≤ Q n z := div_nonneg (Finset.sum_nonneg fun i _ => sq_nonneg _) (Nat.cast_nonneg _)
    simpa only [Real.norm_eq_abs, abs_of_nonneg (pow_nonneg hpos p)] using hJ z
  refine ⟨hQi, (integral_mono hQi (hA n) hJ).trans ?_⟩
  have hsub := (hA n).sub (integrable_const b)
  have hle := integral_mono hsub hsub.abs (fun z => le_abs_self (A n z - b))
  change (∫ z, A n z - b ∂drawLaw k d n) ≤ ∫ z, |A n z - b| ∂drawLaw k d n at hle
  rw [integral_sub (hA n) (integrable_const b)] at hle
  simpa only [integral_const, probReal_univ, one_smul] using
    (sub_le_iff_le_add.mp (hle.trans (hD (Set.mem_range_self n))))

/-- Refreshing the final column bounds every initial logit moment at the critical readout scale. -/
private theorem initial_logit_even_moments (N : Network k d) (hφ : Smooth N.act)
    (hi : N.param.InitStable) (ho : N.param.initCost (Fin.last _) = 1 / 2)
    (ξ : Input d) (p : ℕ) (hp : 0 < p) :
    ∃ B : ℝ, ∀ n > 0, Integrable (fun z => |initialLogit N ξ n z| ^ (2 * p)) (drawLaw k d n) ∧
      (∫ z, |initialLogit N ξ n z| ^ (2 * p) ∂drawLaw k d n) ≤ B := by
  let x (n : ℕ) (z : Draw k d n) := (initWeights N.param z).x N.act ξ (Fin.last k)
  let Q (n : ℕ) (z : Draw k d n) := (∑ i, x n z i ^ 2) / n
  let f (a : ℝ) := |a| ^ (2 * p)
  let M := ∫ a, f a ∂gaussianReal 0 1
  have hf : Measurable f := continuous_abs.measurable.pow_const _
  have hM : 0 ≤ M := integral_nonneg fun a => pow_nonneg (abs_nonneg _) _
  obtain ⟨B, hB⟩ := initial_variance_moments N hφ hi ξ p hp
  refine ⟨B * M, fun n hn => ?_⟩
  let F (w : Draw k d n × (Fin n → ℝ)) := CLT.readout (x n w.1) w.2
  have hrefresh := refresh_readout_mp (k := k) (d := d) n
  have he (w : Draw k d n × (Fin n → ℝ)) :
      initialLogit N ξ n (snocCol (initCol w.1.1, w.2), w.1.2) = F w := by
    have hscale : widthScale n (1/2) = (Real.sqrt n)⁻¹ := by
      rw [widthScale, Real.rpow_neg (Nat.cast_nonneg n), Real.sqrt_eq_rpow]
    rw [refreshed_initial_logit, ho, hscale]
    simp only [F, CLT.readout, div_eq_mul_inv, Finset.sum_mul]
    exact Finset.sum_congr rfl fun i _ => by
      dsimp only [x]
      ring
  obtain ⟨_, _, hd⟩ := hφ.2 (deriv N.act) (by simp)
  have hX : Measurable (initialLogit N ξ n) :=
    (continuous_logits N (probe ξ 1) 0 ξ n hφ.1.continuous
      (CLT.pseudoLipschitz_scalar_continuous hd)).measurable
  have hm : Measurable (fun w => f (F w)) := by
    simpa only [Function.comp_def, he] using (hf.comp hX).comp hrefresh.measurable
  have hslice (z : Draw k d n) :
      Integrable (fun v => f (F (z, v))) (stdPi n) ∧
      (∫ v, f (F (z, v)) ∂stdPi n) = Q n z ^ p * M := by
    let q := (Q n z).toNNReal
    have hQ : 0 ≤ Q n z := div_nonneg (Finset.sum_nonneg fun i _ => sq_nonneg _) (Nat.cast_nonneg _)
    have hmap : MeasurePreserving (CLT.readout (x n z)) (stdPi n) (gaussianReal 0 q) :=
      ⟨by
        unfold CLT.readout
        fun_prop, CLT.readout_law _⟩
    refine ⟨(hmap.integrable_comp hf.aestronglyMeasurable).2 (Limits.integrable_abs_pow_gaussian _ _), ?_⟩
    change (∫ v, f (CLT.readout (x n z) v) ∂stdPi n) = _
    rw [← integral_map hmap.measurable.aemeasurable hf.aestronglyMeasurable, hmap.map_eq]
    change Limits.gaussAvg f q = _
    rw [Limits.gaussAvg_eq_std f hf]
    simp only [f, abs_mul, abs_of_nonneg (NNReal.coe_nonneg (NNReal.sqrt q)), mul_pow,
      integral_const_mul]
    rw [Real.coe_sqrt, Real.coe_toNNReal _ hQ, pow_mul, Real.sq_sqrt hQ]
  obtain ⟨hQi, hQB⟩ := hB n hn
  have hFi : Integrable (fun w => f (F w)) ((drawLaw k d n).prod (stdPi n)) := by
    apply (integrable_prod_iff hm.aestronglyMeasurable).2
    refine ⟨ae_of_all _ fun z => (hslice z).1, ?_⟩
    have hnorm (w) : ‖f (F w)‖ = f (F w) :=
      Real.norm_of_nonneg (pow_nonneg (abs_nonneg _) _)
    simp only [hnorm, fun z => (hslice z).2]
    exact hQi.mul_const M
  have hI := (hrefresh.integrable_comp (hf.comp hX).aestronglyMeasurable).1
    (by simpa only [Function.comp_def, he] using hFi)
  refine ⟨hI, ?_⟩
  change (∫ z, f (initialLogit N ξ n z) ∂drawLaw k d n) ≤ _
  rw [← hrefresh.map_eq, integral_map (f := fun z => f (initialLogit N ξ n z))
    hrefresh.measurable.aemeasurable (hf.comp hX).aestronglyMeasurable]
  simp only [he]
  rw [integral_prod _ hFi]
  simp only [fun z => (hslice z).2, integral_mul_const]
  exact mul_le_mul_of_nonneg_right hQB hM

open private widthScale_add scaled_readout_grams from TensorEngine.Proofs.TP4Class.Analytic.Program

/-- At each width the critical SP trajectory replays any SP rate after rescaling its slopes. -/
private theorem standard_rate_replay (φ : ℝ → ℝ) (η c : ℝ) (xs : ℕ → Input d) (v : ℕ → ℝ)
    {n : ℕ} (hn : 0 < n) (z : Draw k d n) (t : ℕ) :
    state (model (standard (k+1) c) d φ) (prescribedSlopes η xs v) t z =
      state (model (standard (k+1) 1) d φ)
        (prescribedSlopes η xs (fun i => widthScale n (c-1) * v i)) t z := by
  let w i := widthScale n (c-1) * v i
  let N := model (standard (k+1) c) d φ
  let C := model (standard (k+1) 1) d φ
  have hrate (i : ℕ) : η * widthScale n c * v i = η * widthScale n 1 * w i := by
    calc
      _ = η * (widthScale n 1 * widthScale n (c-1)) * v i := by
        rw [← widthScale_add hn, show 1 + (c - 1) = c by ring]
      _ = _ := by
        unfold w
        ring
  have hcost (e : ℝ) (i : Fin ((k+1)+1)) : (standard (k+1) e).stepCost i = e := by
    simp [standard, AbcParam.stepCost]
  change state N (prescribedSlopes η xs v) t z = state C (prescribedSlopes η xs w) t z
  induction t with
  | zero => rfl
  | succ t ih =>
    change (state N _ t z).step φ (standard (k+1) c) (prescribedSlopes η xs v) t =
      (state C _ t z).step φ (standard (k+1) 1) (prescribedSlopes η xs w) t
    rw [ih]
    simp only [Weights.step, prescribedSlopes, deriv_const_mul_id, hcost, hrate]

/-- Telescoping the critical readout leaves only final-layer feature Grams and the initial column. -/
private theorem standard_logit_change (φ : ℝ → ℝ) (η : ℝ) (xs : ℕ → Input d) (v : ℕ → ℝ)
    (t : ℕ) (y : Input d) {n : ℕ} (hn : 0 < n) (z : Draw k d n) :
    let N := model (standard (k+1) 1) d φ
    let u := prescribedSlopes η xs v
    let x (j : ℕ) (a : Input d) := (state N u j z).x φ a (Fin.last k)
    logits N u t y n z - initialLogit N y n z =
      -η * (∑ i ∈ Finset.range t, v i * Training.gram (x i (xs i)) (x t y)) +
        Training.gram (Training.ve z.1) (fun a => (x t y a - x 0 y a) / widthScale n (1/2)) := by
  let p := standard (k+1) 1
  let N := model p d φ
  let u := prescribedSlopes η xs v
  let w (j : ℕ) := state N u j z
  let x (j : ℕ) (a : Input d) := (w j).x φ a (Fin.last k)
  have hc : p.stepCost (Fin.last _) = 1 := by simp [p, standard, AbcParam.stepCost]
  have hw (j i) : (w (j+1)).readout i =
      (w j).readout i - η * (n : ℝ)⁻¹ * v j * x j (xs j) i := by
    change ((w j).step φ p u j).readout i = _
    simp only [Weights.step, u, prescribedSlopes, deriv_const_mul_id, hc, widthScale, Real.rpow_neg_one, x]
  have hread (j : ℕ) (b : Fin n → ℝ) :
      (∑ a, ((w j).readout a - (w 0).readout a) * b a) =
        -η * ∑ i ∈ Finset.range j, v i * Training.gram (x i (xs i)) b := by
    induction j with
    | zero => simp
    | succ j ih =>
      calc
        _ = (∑ a, ((w j).readout a - (w 0).readout a) * b a) -
            (η * (n : ℝ)⁻¹ * v j) * ∑ a, x j (xs j) a * b a := by
          rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
          exact Finset.sum_congr rfl fun a _ => by
            rw [hw]
            ring
        _ = _ := by
          rw [ih, Finset.sum_range_succ]
          simp only [Training.gram, div_eq_mul_inv]
          ring
  have ho : p.initCost (Fin.last _) = 1 / 2 := by simp [p, AbcParam.initCost, standard]
  have hlast := (scaled_readout_grams hn p z (w t) φ y (1/2)).2
  rw [ho, show (1/2 : ℝ) + 1/2 - 1 = 0 by norm_num,
    show widthScale n 0 = 1 by simp [widthScale], one_mul] at hlast
  change (w t).f φ y - (initWeights p z).f φ y = _
  rw [logit_change, ← hlast]
  exact congrArg₂ (· + ·) (hread t (x t y)) rfl

/-- Uniform raw powers for statistics on the finite-width draw laws. -/
private def WidthMoments (H : Statistic k d) : Prop :=
  ∀ p : ℕ, ∃ B : ℝ, ∀ n > 0, Integrable (fun z => H n z ^ p) (drawLaw k d n) ∧
    (∫ z, H n z ^ p ∂drawLaw k d n) ≤ B

/-- An envelope for a sum can reuse the two envelopes on the same draw. -/
private theorem widthMoments_add {F G : Statistic k d} (hF : WidthMoments F)
    (hG : WidthMoments G) (hf : ∀ n > 0, ∀ z, 0 ≤ F n z) (hg : ∀ n > 0, ∀ z, 0 ≤ G n z) :
    WidthMoments (fun n z => F n z + G n z) := by
  intro p
  obtain ⟨A, hA⟩ := hF p
  obtain ⟨B, hB⟩ := hG p
  let c : ℝ := 2 ^ (p - 1)
  refine ⟨c * (A + B), fun n hn => ?_⟩
  have hFm : AEStronglyMeasurable (F n) (drawLaw k d n) := by
    simpa only [pow_one] using ((hF 1).choose_spec n hn).1.aestronglyMeasurable
  have hGm : AEStronglyMeasurable (G n) (drawLaw k d n) := by
    simpa only [pow_one] using ((hG 1).choose_spec n hn).1.aestronglyMeasurable
  have hle (z) : (F n z + G n z) ^ p ≤ c * (F n z ^ p + G n z ^ p) :=
    add_pow_le (hf n hn z) (hg n hn z) p
  have hmajor := ((hA n hn).1.add (hB n hn).1).const_mul c
  have hi : Integrable (fun z => (F n z + G n z) ^ p) (drawLaw k d n) :=
    hmajor.mono' ((hFm.add hGm).pow p) (ae_of_all _ fun z => by
      rw [Real.norm_eq_abs, abs_of_nonneg (pow_nonneg (add_nonneg (hf n hn z) (hg n hn z)) p)]
      exact hle z)
  refine ⟨hi, (integral_mono hi hmajor fun z => by simpa only [Pi.add_apply] using hle z).trans ?_⟩
  change (∫ z, c * (F n z ^ p + G n z ^ p) ∂drawLaw k d n) ≤ _
  rw [integral_const_mul, integral_add (hA n hn).1 (hB n hn).1]
  exact mul_le_mul_of_nonneg_left (add_le_add (hA n hn).2 (hB n hn).2) (pow_nonneg (by norm_num) _)

/-- Squared initial logits give one envelope for the whole input panel, including repeated samples. -/
private theorem initial_panel_envelope (N : Network k d) (hφ : Smooth N.act)
    (hi : N.param.InitStable) (ho : N.param.initCost (Fin.last _) = 1 / 2) (s : Finset (Input d)) :
    ∃ H : Statistic k d, (∀ n > 0, ∀ z, 1 ≤ H n z) ∧ WidthMoments H ∧
      ∀ y ∈ s, ∀ n > 0, ∀ z, |initialLogit N y n z| ≤ H n z := by
  classical
  induction s using Finset.induction_on with
  | empty =>
    exact ⟨fun _ _ => 1, fun _ _ _ => le_rfl,
      fun p => ⟨1, fun n _ => ⟨integrable_const _, by simp⟩⟩, by simp⟩
  | @insert y s _ ih =>
    obtain ⟨H, hH, hM, hs⟩ := ih
    let X := initialLogit N y
    let Y : Statistic k d := fun n z => |X n z| ^ 2
    have hY : WidthMoments Y := by
      intro p
      rcases Nat.eq_zero_or_pos p with rfl | hp
      · refine ⟨1, fun n _ => ?_⟩
        simp only [pow_zero]
        exact ⟨integrable_const _, by simp⟩
      · simpa only [Y, X, ← pow_mul] using initial_logit_even_moments N hφ hi ho y p hp
    refine ⟨fun n z => H n z + Y n z, fun n hn z => (hH n hn z).trans
      (le_add_of_nonneg_right (sq_nonneg _)), widthMoments_add hM hY
      (fun n hn z => zero_le_one.trans (hH n hn z)) (fun _ _ _ => sq_nonneg _), ?_⟩
    intro a ha n hn z
    rcases Finset.mem_insert.mp ha with rfl | ha
    · change |X n z| ≤ H n z + |X n z| ^ 2
      nlinarith [sq_nonneg (|X n z| - 1 / 2), hH n hn z]
    · exact (hs a ha n hn z).trans (le_add_of_nonneg_right (sq_nonneg _))

/-- A shallow particle reads its own initial weights and the width-scaled slopes. -/
private def shallowArgs {n : ℕ} (w : Weights 0 d n) (i : Fin n) (v : ℕ → ℝ) (t : ℕ) :
    Fin ((d + 1) + t) → ℝ :=
  Fin.append (Fin.snoc (α := fun _ => ℝ) (w.input i) (w.readout i)) (fun j => (n : ℝ)⁻¹ * v j)

open private first_comp_pl from TensorEngine.Proofs.TP4Class.Analytic.FirstStep

/-- Each shallow particle's contribution is one width-independent PL function of its arguments. -/
private theorem shallow_row_read (φ : ℝ → ℝ) (hφ : Smooth φ) (η : ℝ) (xs : ℕ → Input d)
    (T : ℕ) (y : Input d) :
    let N := model (standard 1 1) d φ
    ∃ F : (Fin ((d + 1) + T) → ℝ) → ℝ, GenX.Plx F ∧
      ∀ (n : ℕ) (z : Draw 0 d n) (i : Fin n) (v : ℕ → ℝ),
        let w := state N (prescribedSlopes η xs v) T z
        F (shallowArgs (initWeights N.param z) i v T) = w.readout i * w.x φ y (Fin.last 0) i := by
  let N := model (standard 1 1) d φ
  let A := Fin ((d + 1) + T) → ℝ
  let pre (U : Fin d → A → ℝ) (x : Input d) (a : A) :=
    (∑ l, U l a * x l) * (1 / Real.sqrt d)
  have hpre {U : Fin d → A → ℝ} (hU : ∀ l, GenX.Plx (U l)) (x : Input d) :
      GenX.Plx (pre U x) :=
    (GenX.plx_sum (fun l : Fin d => fun a : A => U l a * x l)
      (fun l => (hU l).mul (GenX.plx_const (x l)))).mul (GenX.plx_const _)
  have hlast : Fin.last 0 = (0 : Layer 0) := rfl
  have hh {n} (w : Weights 0 d n) (x : Input d) (i : Fin n) :
      w.h φ x (Fin.last 0) i = (∑ l, w.input i l * x l) * (1 / Real.sqrt d) := by
    simp only [hlast, Weights.h, Fin.induction_zero, Training.hid, Ops.linear_apply]
  have hstate (j : ℕ) (hj : j ≤ T) :
      ∃ (U : Fin d → A → ℝ) (V : A → ℝ), (∀ l, GenX.Plx (U l)) ∧ GenX.Plx V ∧
        ∀ (n : ℕ) (z : Draw 0 d n) (i : Fin n) (v : ℕ → ℝ),
          let a := shallowArgs (initWeights N.param z) i v T
          let w := state N (prescribedSlopes η xs v) j z
          (∀ l, U l a = w.input i l) ∧ V a = w.readout i := by
    induction j with
    | zero =>
      refine ⟨fun l a => a (Fin.castAdd T l.castSucc), fun a => a (Fin.castAdd T (Fin.last d)),
        fun _ => GenX.plx_coord _, GenX.plx_coord _, ?_⟩
      intro n z i v
      refine ⟨fun l => ?_, ?_⟩ <;>
        simp only [shallowArgs, Fin.append_left, Fin.snoc_castSucc, Fin.snoc_last, state, trajectory]
    | succ j ih =>
      obtain ⟨U, V, hU, hV, he⟩ := ih (Nat.le_of_succ_le hj)
      let α (a : A) := η * a (Fin.natAdd (d + 1) ⟨j, Nat.lt_of_succ_le hj⟩)
      let D (a : A) := V a * deriv φ (pre U (xs j) a)
      have hα : GenX.Plx α := LocPL.mul (GenX.plx_const _) (GenX.plx_coord _)
      have hD : GenX.Plx D := hV.mul (first_comp_pl (g := deriv φ) hφ (by simp) (hpre hU _))
      refine ⟨fun l a => U l a - α a * D a * xs j l * (1 / Real.sqrt d),
        fun a => V a - α a * φ (pre U (xs j) a), fun l =>
          (hU l).sub (((hα.mul hD).mul (GenX.plx_const _)).mul (GenX.plx_const _)),
        hV.sub (hα.mul (first_comp_pl (g := φ) hφ (by simp) (hpre hU _))), ?_⟩
      intro n z i v
      let a := shallowArgs (initWeights N.param z) i v T
      let w := state N (prescribedSlopes η xs v) j z
      obtain ⟨hu, hv⟩ : (∀ l, U l a = w.input i l) ∧ V a = w.readout i := he n z i v
      have hx : pre U (xs j) a = w.h φ (xs j) (Fin.last 0) i := by
        rw [hh]
        simp only [pre, hu]
      have hb : w.back φ (xs j) 0 i = w.readout i * deriv φ (w.h φ (xs j) (Fin.last 0) i) := by
        rw [← hlast, Weights.back, Fin.reverseInduction_last]
      have ha : α a = η * ((n : ℝ)⁻¹ * v j) := by
        simp only [α, a, shallowArgs, Fin.append_right]
      change (∀ l, U l a - α a * D a * xs j l * (1 / Real.sqrt d) =
          (w.step φ (standard 1 1) (prescribedSlopes η xs v) j).input i l) ∧
        V a - α a * φ (pre U (xs j) a) =
          (w.step φ (standard 1 1) (prescribedSlopes η xs v) j).readout i
      refine ⟨fun l => ?_, ?_⟩ <;>
        simp only [D, hx, ha, hu, hv, Weights.step, prescribedSlopes, deriv_const_mul_id, Weights.x,
          AbcParam.stepCost, standard, mul_zero, zero_add, widthScale, Real.rpow_neg_one, hb, mul_assoc]
  obtain ⟨U, V, hU, hV, he⟩ := hstate T le_rfl
  refine ⟨fun a => V a * φ (pre U y a), hV.mul (first_comp_pl (g := φ) hφ (by simp) (hpre hU y)), ?_⟩
  intro n z i v
  obtain ⟨hu, hv⟩ := he n z i v
  simp only [N] at hu hv
  simp only [pre, hu, hv, Weights.x, hh]

/-- Jensen bounds a power of the empirical Gaussian row moment by one higher row moment. -/
private theorem gaussian_row_mean_moments (r : ℕ) : WidthMoments (k := k) (d := d)
    (fun n z => (∑ i, (1 + ‖z.1 i‖) ^ r) / n) := by
  let f (q : ℕ) (x : Fin (d + 1) → ℝ) := (1 + ‖x‖) ^ q
  have hf (q : ℕ) : Measurable (f q) := (measurable_const.add measurable_norm).pow_const q
  have hi (q : ℕ) : Integrable (f q) (stdPi (d + 1)) := integrable_one_add_norm_pow_stdPi _ _
  intro p
  cases p with
  | zero =>
    refine ⟨1, fun n _ => ?_⟩
    simp only [pow_zero]
    exact ⟨integrable_const _, by simp⟩
  | succ p =>
    let q := r * (p + 1)
    refine ⟨∫ x, f q x ∂stdPi (d + 1), fun n hn => ?_⟩
    have hn' : (0 : ℝ) < n := Nat.cast_pos.mpr hn
    have hrow (i : Fin n) : MeasurePreserving (fun z : Draw k d n => z.1 i)
        (drawLaw k d n) (stdPi (d + 1)) :=
      (measurePreserving_eval (fun _ : Fin n => stdPi (d + 1)) i).comp
        (measurePreserving_fst (μ := Limits.weightLaw n (d+1)) (ν := matsLaw k n))
    have hri (i : Fin n) : Integrable (fun z : Draw k d n => f q (z.1 i)) (drawLaw k d n) :=
      ((hrow i).integrable_comp (hf q).aestronglyMeasurable).2 (hi q)
    have hev (i : Fin n) : (∫ z : Draw k d n, f q (z.1 i) ∂drawLaw k d n) =
        ∫ x, f q x ∂stdPi (d + 1) := by
      rw [← (hrow i).map_eq, integral_map (hrow i).measurable.aemeasurable (hf q).aestronglyMeasurable]
    have hdom (z : Draw k d n) : ((∑ i, f r (z.1 i)) / n) ^ (p+1) ≤
        (∑ i, f q (z.1 i)) / n := by
      have hJ := pow_sum_div_card_le_sum_pow (s := (Finset.univ : Finset (Fin n)))
        (f := fun i => f r (z.1 i)) (fun _ _ => pow_nonneg (by positivity) _) p
      rw [Finset.card_univ, Fintype.card_fin] at hJ
      rw [div_pow, pow_succ (n : ℝ), ← div_div]
      exact div_le_div_of_nonneg_right (by simpa only [q, f, pow_mul] using hJ) hn'.le
    have hmajor := (integrable_finsetSum Finset.univ fun i _ => hri i).div_const (n : ℝ)
    have hm : Measurable (fun z : Draw k d n => ((∑ i, f r (z.1 i)) / n) ^ (p+1)) :=
      ((Finset.measurable_sum _ fun i _ => (hf r).comp (hrow i).measurable).div_const _).pow_const _
    have hI := hmajor.mono' hm.aestronglyMeasurable (ae_of_all _ fun z => by
      have h0 : 0 ≤ ((∑ i, f r (z.1 i)) / n) ^ (p+1) := by
        dsimp only [f]
        positivity
      simpa only [Real.norm_eq_abs, abs_of_nonneg h0] using hdom z)
    refine ⟨hI, (integral_mono hI hmajor hdom).trans ?_⟩
    simp only [integral_div, integral_finsetSum _ (fun i _ => hri i), hev, Finset.sum_const,
      Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_div_cancel_left₀ _ hn'.ne', le_refl]

/-- The PL increment between two particle runs retains the effective factor 1/n. -/
private theorem shallow_logit_change_bound (φ : ℝ → ℝ) (hφ : Smooth φ) (η : ℝ)
    (xs : ℕ → Input d) (t : ℕ) (y : Input d) :
    let N := model (standard 1 1) d φ
    ∃ (C : ℝ) (p : ℕ), 0 ≤ C ∧ ∀ (v : ℕ → ℝ) n, 0 < n → ∀ (z : Draw 0 d n) R, 0 ≤ R →
      (∀ j < t, |v j| ≤ R) →
      |logits N (prescribedSlopes η xs v) t y n z - initialLogit N y n z| ≤
        C * ((∑ i, (1 + ‖z.1 i‖) ^ p) / n) * (1 + R) ^ (p+1) := by
  let N := model (standard 1 1) d φ
  obtain ⟨F, hF, he⟩ := shallow_row_read φ hφ η xs t y
  obtain ⟨L, p, hL⟩ := hF.pl
  refine ⟨|L| * 2 ^ p, p, by positivity, ?_⟩
  intro v n hn z R hR hv
  let w := initWeights N.param z
  let a (u : ℕ → ℝ) (i : Fin n) := shallowArgs w i u t
  have hn' : (1 : ℝ) ≤ n := by exact_mod_cast (show 1 ≤ n from hn)
  have hsc : widthScale n (1/2) ≤ 1 := Real.rpow_le_one_of_one_le_of_nonpos hn' (by norm_num)
  have hinit (i : Fin n) (l : Fin (d+1)) :
      ‖Fin.snoc (α := fun _ => ℝ) (w.input i) (w.readout i) l‖ ≤ ‖z.1 i‖ := by
    induction l using Fin.lastCases with
    | last =>
      have hs : 0 ≤ widthScale n (1/2) := Real.rpow_nonneg (Nat.cast_nonneg _) _
      have hcost : N.param.initCost (Fin.last 1) = 1 / 2 := by norm_num [N, model, standard, AbcParam.initCost]
      simp only [Fin.snoc_last, w, initWeights, hcost, Training.ve, norm_mul, Real.norm_of_nonneg hs]
      exact (mul_le_of_le_one_left (norm_nonneg _) hsc).trans (norm_le_pi_norm _ _)
    | cast l =>
      have hcost : N.param.initCost 0 = 0 := by simp [N, model, standard, AbcParam.initCost]
      simpa only [Fin.snoc_castSucc, w, initWeights, hcost, widthScale, neg_zero, Real.rpow_zero,
        one_mul, Training.Ue] using norm_le_pi_norm (z.1 i) l.castSucc
  have hinv : 0 ≤ (n : ℝ)⁻¹ := inv_nonneg.mpr (Nat.cast_nonneg n)
  have hslope (u : ℕ → ℝ) (hu : ∀ j < t, |u j| ≤ R) (j : Fin t) :
      ‖(n : ℝ)⁻¹ * u j‖ ≤ (n : ℝ)⁻¹ * R := by
    rw [norm_mul, Real.norm_of_nonneg hinv, Real.norm_eq_abs]
    exact mul_le_mul_of_nonneg_left (hu _ j.isLt) hinv
  have hnorm (u : ℕ → ℝ) (hu : ∀ j < t, |u j| ≤ R) (i : Fin n) : ‖a u i‖ ≤ ‖z.1 i‖ + R := by
    apply (pi_norm_le_iff_of_nonneg (add_nonneg (norm_nonneg _) hR)).2
    intro j
    induction j using Fin.addCases with
    | left j =>
      simpa only [a, shallowArgs, Fin.append_left] using (hinit i j).trans (le_add_of_nonneg_right hR)
    | right j =>
      have h := (hslope u hu j).trans (mul_le_of_le_one_left hR (inv_le_one_of_one_le₀ hn'))
      simpa only [a, shallowArgs, Fin.append_right] using h.trans (le_add_of_nonneg_left (norm_nonneg _))
  have hzero : ∀ j < t, |(0 : ℕ → ℝ) j| ≤ R := by
    intro j _
    simpa using hR
  have hdiff (i : Fin n) : ‖a v i - a 0 i‖ ≤ (n : ℝ)⁻¹ * R := by
    apply (pi_norm_le_iff_of_nonneg (mul_nonneg hinv hR)).2
    intro j
    induction j using Fin.addCases with
    | left j => simp only [Pi.sub_apply, a, shallowArgs, Fin.append_left, sub_self, norm_zero,
        mul_nonneg hinv hR]
    | right j => simpa only [Pi.sub_apply, a, shallowArgs, Fin.append_right, Pi.zero_apply,
        mul_zero, sub_zero] using hslope v hv j
  have hrow (i : Fin n) : |F (a v i) - F (a 0 i)| ≤
      (|L| * 2 ^ p) * ((1 + ‖z.1 i‖) ^ p / n) * (1 + R) ^ (p+1) := by
    have hsize : 1 + ‖a v i‖ + ‖a 0 i‖ ≤ 2 * (1 + ‖z.1 i‖) * (1 + R) := by
      nlinarith only [hnorm v hv i, hnorm 0 hzero i, mul_nonneg (norm_nonneg (z.1 i)) hR]
    calc
      _ ≤ |L| * (2 * (1 + ‖z.1 i‖) * (1 + R)) ^ p * ((n : ℝ)⁻¹ * R) :=
        (hL.abs_const _ _).trans (mul_le_mul (mul_le_mul_of_nonneg_left
          (pow_le_pow_left₀ (by positivity) hsize p) (abs_nonneg L)) (hdiff i) (norm_nonneg _) (by positivity))
      _ ≤ |L| * (2 * (1 + ‖z.1 i‖) * (1 + R)) ^ p * ((n : ℝ)⁻¹ * (1 + R)) := by
        exact mul_le_mul_of_nonneg_left
          (mul_le_mul_of_nonneg_left (le_add_of_nonneg_left zero_le_one) hinv) (by positivity)
      _ = _ := by
        rw [pow_succ]
        simp only [mul_pow, div_eq_mul_inv]
        ring
  have hw (j : ℕ) : state N (prescribedSlopes η xs 0) j z = w := by
    induction j with
    | zero => rfl
    | succ j ih =>
      change (state N _ j z).step φ N.param _ j = _
      rw [ih]
      simp [Weights.step, prescribedSlopes, deriv_const_mul_id]
  have hsum (u : ℕ → ℝ) : (∑ i, F (a u i)) = logits N (prescribedSlopes η xs u) t y n z := by
    simp only [logits, Weights.f, Ops.linear_apply, mul_one]
    exact Finset.sum_congr rfl (fun i _ => he n z i u)
  have hz : (∑ i, F (a 0 i)) = initialLogit N y n z := by
    exact (hsum 0).trans (congrArg (fun W : Weights 0 d n => W.f φ y) (hw t))
  rw [← hsum v, ← hz, ← Finset.sum_sub_distrib]
  refine (Finset.abs_sum_le_sum_abs _ _).trans ((Finset.sum_le_sum fun i _ => hrow i).trans_eq ?_)
  rw [← Finset.sum_mul, ← Finset.mul_sum, Finset.sum_div]

/-- Multiplication by a fixed nonnegative coefficient preserves the width moment bounds. -/
private theorem widthMoments_const_mul {G : Statistic k d} (hG : WidthMoments G) {C : ℝ}
    (hC : 0 ≤ C) : WidthMoments (fun n z => C * G n z) := by
  intro p
  obtain ⟨B, hB⟩ := hG p
  refine ⟨C ^ p * B, fun n hn => ⟨?_, ?_⟩⟩
  · simpa only [mul_pow] using (hB n hn).1.const_mul (C ^ p)
  · simp only [mul_pow, integral_const_mul]
    exact mul_le_mul_of_nonneg_left (hB n hn).2 (pow_nonneg hC p)

/-- One empirical row moment covers all times and inputs in a shallow panel. -/
private theorem shallow_panel_change (φ : ℝ → ℝ) (hφ : Smooth φ) (η : ℝ) (xs : ℕ → Input d)
    (T : ℕ) (s : Finset (Input d)) :
    let N := model (standard 1 1) d φ
    ∃ (G : Statistic 0 d) (m : ℕ), (∀ n > 0, ∀ z, 0 ≤ G n z) ∧ WidthMoments G ∧
      ∀ (v : ℕ → ℝ) j, 0 < j → j ≤ T → ∀ y ∈ s, ∀ n > 0, ∀ z (R : ℝ), 0 ≤ R →
        (∀ i < j, |v i| ≤ R) →
        |logits N (prescribedSlopes η xs v) j y n z - initialLogit N y n z| ≤ G n z * (1 + R) ^ m := by
  classical
  let I := Fin (T+1) × ↥s
  choose L p hL hb using (fun a : I => shallow_logit_change_bound φ hφ η xs a.1 a.2.val)
  let C := ∑ a, L a
  let b := Finset.univ.sup p
  let Q (e n : ℕ) (z : Draw 0 d n) := (∑ i, (1 + ‖z.1 i‖) ^ e) / n
  have hC : 0 ≤ C := Finset.sum_nonneg fun a _ => hL a
  have hQ (e n : ℕ) (z : Draw 0 d n) : 0 ≤ Q e n z := by
    dsimp only [Q]
    positivity
  refine ⟨fun n z => C * Q b n z, b+1, fun n _ z => mul_nonneg hC (hQ b n z),
    widthMoments_const_mul (gaussian_row_mean_moments b) hC, ?_⟩
  intro v j _ hj y hy n hn z R hR hv
  let a : I := (⟨j, Nat.lt_succ_of_le hj⟩, ⟨y, hy⟩)
  have hp : p a ≤ b := Finset.le_sup (s := Finset.univ) (f := p) (Finset.mem_univ a)
  have hq : Q (p a) n z ≤ Q b n z :=
    div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ =>
      pow_le_pow_right₀ (by linarith [norm_nonneg (z.1 i)] : 1 ≤ 1 + ‖z.1 i‖) hp)
      (Nat.cast_nonneg n)
  have hcoef : L a ≤ C := Finset.single_le_sum (fun i _ => hL i) (Finset.mem_univ a)
  exact (hb a v n hn z R hR hv).trans (mul_le_mul
    (mul_le_mul hcoef hq (hQ _ n z) hC)
    (pow_le_pow_right₀ (by linarith : 1 ≤ 1 + R) (Nat.succ_le_succ hp))
    (pow_nonneg (by linarith) _) (mul_nonneg hC (hQ _ n z)))

/-- Powers of a nonnegative envelope can be taken before substituting the slopes. -/
private theorem widthMoments_pow {F : Statistic k d} (hf : WidthMoments F) (e : ℕ) :
    WidthMoments (fun n z => F n z ^ e) := by
  intro p
  simpa only [← pow_mul] using hf (e * p)

/-- A product on the same Gaussian draw is dominated by powers of the sum. -/
private theorem widthMoments_mul {F G : Statistic k d} (hf : WidthMoments F) (hg : WidthMoments G)
    (hF : ∀ n > 0, ∀ z, 0 ≤ F n z) (hG : ∀ n > 0, ∀ z, 0 ≤ G n z) :
    WidthMoments (fun n z => F n z * G n z) := by
  intro p
  obtain ⟨B, hB⟩ := widthMoments_add hf hg hF hG (2 * p)
  refine ⟨B, fun n hn => ?_⟩
  have hmF : AEStronglyMeasurable (F n) (drawLaw k d n) := by
    simpa only [pow_one] using ((hf 1).choose_spec n hn).1.aestronglyMeasurable
  have hmG : AEStronglyMeasurable (G n) (drawLaw k d n) := by
    simpa only [pow_one] using ((hg 1).choose_spec n hn).1.aestronglyMeasurable
  have hle (z : Draw k d n) : (F n z * G n z) ^ p ≤ (F n z + G n z) ^ (2*p) := by
    rw [pow_mul]
    refine pow_le_pow_left₀ (mul_nonneg (hF n hn z) (hG n hn z)) ?_ p
    rw [sq]
    exact mul_le_mul (le_add_of_nonneg_right (hG n hn z)) (le_add_of_nonneg_left (hF n hn z))
      (hG n hn z) (add_nonneg (hF n hn z) (hG n hn z))
  have hi := (hB n hn).1.mono' ((hmF.mul hmG).pow p) (ae_of_all _ fun z => by
    simpa only [Real.norm_eq_abs, Pi.pow_apply, Pi.mul_apply,
      abs_of_nonneg (pow_nonneg (mul_nonneg (hF n hn z) (hG n hn z)) p)] using hle z)
  exact ⟨hi, (integral_mono hi (hB n hn).1 hle).trans (hB n hn).2⟩

/-- The probability of an exceptional draw decays at every inverse power of the width. -/
private def Rapid {X : ℕ → Type*} [∀ n, MeasurableSpace (X n)] (μ : ∀ n, Measure (X n))
    (E : ∀ n, Set (X n)) : Prop :=
  ∀ s : ℕ, ∃ C : ℝ, 0 ≤ C ∧ ∀ᶠ n in atTop, μ n (E n) ≤ ENNReal.ofReal (C / (n : ℝ) ^ s)

/-- On a rapidly vanishing event a fixed power of the width has uniformly bounded moments. -/
private theorem exceptional_width_moments {E : ∀ n, Set (Draw k d n)}
    (hE : Rapid (drawLaw k d) E) (D : ℕ) :
    ∃ H : Statistic k d, (∀ n > 0, ∀ z, 0 ≤ H n z) ∧ WidthMoments H ∧
      ∀ n z, z ∈ E n → (n : ℝ) ^ D ≤ H n z := by
  classical
  let μ := drawLaw k d
  let A n := toMeasurable (μ n) (E n)
  let H : Statistic k d := fun n => (A n).indicator (fun _ => (n : ℝ) ^ D)
  have hA n : MeasurableSet (A n) := measurableSet_toMeasurable _ _
  refine ⟨H, fun n _ z => Set.indicator_nonneg (fun _ _ => pow_nonneg (Nat.cast_nonneg n) D) z,
    ?_, fun n z hz => (Set.indicator_of_mem (subset_toMeasurable (μ n) (E n) hz) (fun _ => (n : ℝ) ^ D)).ge⟩
  intro p
  rcases Nat.eq_zero_or_pos p with rfl | hp
  · exact ⟨1, fun n _ => ⟨by simp, by simp⟩⟩
  let s := D * p
  obtain ⟨C, hC, hbound⟩ := hE s
  obtain ⟨m, hm⟩ := eventually_atTop.1 hbound
  refine ⟨max C ((m : ℝ) ^ s), fun n hn => ?_⟩
  have he : (fun z => H n z ^ p) = (A n).indicator (fun _ => (n : ℝ) ^ s) := by
    funext z
    by_cases hz : z ∈ A n
    · simp only [H, Set.indicator_of_mem hz, s, pow_mul]
    · simp only [H, Set.indicator_of_notMem hz, zero_pow hp.ne']
  rw [he]
  refine ⟨(integrable_const _).indicator (hA n), ?_⟩
  rw [integral_indicator_const _ (hA n), smul_eq_mul]
  by_cases hmn : m ≤ n
  · have hb : (μ n).real (A n) ≤ C / (n : ℝ) ^ s := by
      rw [Measure.real, show μ n (A n) = μ n (E n) from measure_toMeasurable (E n)]
      exact (ENNReal.toReal_mono ENNReal.ofReal_ne_top (hm n hmn)).trans_eq
        (ENNReal.toReal_ofReal (div_nonneg hC (pow_nonneg (Nat.cast_nonneg _) _)))
    exact ((le_div_iff₀ (pow_pos (Nat.cast_pos.mpr hn) s)).1 hb).trans (le_max_left _ _)
  · exact ((mul_le_of_le_one_left (pow_nonneg (Nat.cast_nonneg n) s) (by
        simpa only [probReal_univ] using measureReal_mono (μ := μ n) (Set.subset_univ (A n)))).trans
      (pow_le_pow_left₀ (Nat.cast_nonneg _) (Nat.cast_le.mpr (le_of_not_ge hmn)) s)).trans
        (le_max_right _ _)

/-- Shrinking an exceptional event preserves its decay rate. -/
private theorem Rapid.mono {X : ℕ → Type*} [∀ n, MeasurableSpace (X n)] {μ : ∀ n, Measure (X n)}
    {E F : ∀ n, Set (X n)} (hF : Rapid μ F) (h : ∀ᶠ n in atTop, E n ⊆ F n) : Rapid μ E := by
  intro s
  obtain ⟨C, hC, hb⟩ := hF s
  exact ⟨C, hC, (h.and hb).mono fun _ hn => (measure_mono hn.1).trans hn.2⟩

/-- The same inverse power bounds either of two exceptional events. -/
private theorem Rapid.union {X : ℕ → Type*} [∀ n, MeasurableSpace (X n)] {μ : ∀ n, Measure (X n)}
    {E F : ∀ n, Set (X n)} (hE : Rapid μ E) (hF : Rapid μ F) :
    Rapid μ (fun n => E n ∪ F n) := by
  intro s
  obtain ⟨A, hA, ha⟩ := hE s
  obtain ⟨B, hB, hb⟩ := hF s
  refine ⟨A+B, add_nonneg hA hB, ?_⟩
  filter_upwards [ha, hb] with n hn hm
  exact (measure_union_le _ _).trans ((add_le_add hn hm).trans_eq (by
    rw [add_div, ENNReal.ofReal_add (by positivity) (by positivity)]))

open NoRank NoRank.Initial in
/-- Gaussian enlargement controls the supremum over a compact cube at every inverse-width power. -/
private theorem square_cube_rapid {M r : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
    (φ ψ : (j : ℕ) → (Fin r → ℝ) → (Fin j → ℝ) → (Fin j → ℝ) → ℝ) (K : ℕ)
    (f : (Fin (r+K) → ℝ) → (Fin K → ℝ) → ℝ) (hφ : ProgramsAS.JointPLS φ)
    (hψ : ProgramsAS.JointPLS ψ) {L : ℝ} {p : ℕ} (hf : Limits.PseudoLipschitz (stacked f) L p)
    {R : ℝ} (hR : 0 ≤ R) :
    ∃ B : ℝ, 0 ≤ B ∧ Rapid (matsLaw M) (fun n => {W | ∃ c : Fin r → ℝ, ‖c‖ ≤ R ∧
      B < |sampleAverage mat tr σ φ ψ K f n c W|}) := by
  classical
  let F := sampleAverage mat tr σ φ ψ K f
  let t := starAverage mat tr σ φ ψ K f
  obtain ⟨ht, hcube⟩ := average_cube_complete mat tr σ φ ψ K f hφ hψ hf
  obtain ⟨b, hb⟩ := ((isCompact_closedBall (0 : Fin r → ℝ) R).image ht.abs).bddAbove
  let B := |b| + 2
  let E (n : ℕ) : Set (Idx M n → ℝ) := {W | ∃ c : Fin r → ℝ, ‖c‖ ≤ R ∧ B < |F n c W|}
  obtain ⟨C,D,hC,hD,hs⟩ := ProgramsAS.avgS_stable (mat := mat) (tr := tr) (σ := σ)
    hφ hψ K (h := f) (abs_nonneg L) (jointPL_bound hf)
  obtain ⟨a,ha⟩ := rowMom_sup mat tr σ hφ hψ K (8*D) hR
  let U (n : ℕ) := {W | ∃ c : Fin r → ℝ, ‖c‖ ≤ R ∧ a < rowMom mat tr σ φ ψ K (8*D) c n W}
  let V (n : ℕ) := {W | ∃ c : Fin r → ℝ, ‖c‖ ≤ R ∧ 1 < |F n c W - t c|}
  let bad (n : ℕ) := (opBad M n ∪ U n) ∪ V n
  have hV : Tendsto (fun n => matsLaw M n (V n)) atTop (𝓝 0) :=
    Rate.rateIdeal_summableRate.null (hcube R hR 1 one_pos)
  have hprob : Tendsto (fun n => matsLaw M n (opBad M n) + matsLaw M n (U n) + matsLaw M n (V n))
      atTop (𝓝 0) := by simpa only [add_zero] using ((opBad_tendsto M).add ha).add hV
  have hmass : ∀ᶠ n in atTop, 1/2 ≤ (matsLaw M n).real (bad n)ᶜ := by
    filter_upwards [hprob.eventually (gt_mem_nhds (ENNReal.ofReal_pos.2 (by norm_num : (0:ℝ) < 1/2)))]
      with n hn
    have hm : matsLaw M n (bad n) ≤ ENNReal.ofReal (1/2) :=
      (measure_union_le _ _).trans ((add_le_add (measure_union_le _ _) le_rfl).trans hn.le)
    have hreal := (ENNReal.toReal_mono ENNReal.ofReal_ne_top hm).trans_eq
      (ENNReal.toReal_ofReal (by norm_num : (0:ℝ) ≤ 1/2))
    change (matsLaw M n).real (bad n) ≤ 1/2 at hreal
    have hu := measureReal_union_le (μ := matsLaw M n) (bad n) (bad n)ᶜ
    rw [Set.union_compl_self, probReal_univ] at hu
    linarith
  have hDp : (0 : ℝ) < D := by exact_mod_cast (show 0 < D from hD)
  have hr : Tendsto (fun n : ℕ => (n : ℝ) ^ (1 / (4 * D : ℝ))) atTop atTop :=
    (tendsto_rpow_atTop (by positivity)).comp tendsto_natCast_atTop_atTop
  have hB : 0 ≤ B := by
    dsimp only [B]
    positivity
  refine ⟨B, hB, fun s => ?_⟩
  let j := 2 * D * s
  refine ⟨((j : ℝ) + √2) ^ (2*j), by positivity, ?_⟩
  filter_upwards [eventually_ge_atTop 1, eventually_ge_atTop ⌈a⌉₊, hmass,
    hr.eventually_gt_atTop (C+R+1)] with n hn hna hhalf hlarge
  let ρ := (n : ℝ) ^ (1 / (4 * D : ℝ))
  have hρ : C+R+1 < ρ := hlarge
  have hρ1 : 1 ≤ ρ := by linarith
  obtain ⟨hfit,hsmall⟩ := stab_small (n := n) hD (show C < ρ by linarith) hC
  let I (W : Idx M n → ℝ) : ℝ := if W ∈ E n then 1 else 0
  have hd := ProgramsAS.deviation_le_of_typical j (T := I) (t := 0) (ε := 1)
    (zero_lt_one.trans_le hρ1) hhalf fun W hW W' hdist => by
      have hw : W ∉ (opBad M n ∪ U n) ∪ V n := hW
      rw [Set.mem_union, not_or, Set.mem_union, not_or] at hw
      suffices h : W' ∉ E n by simp [I, h]
      rintro ⟨c,hc,hbad⟩
      have hrow : rowMom mat tr σ φ ψ K (8*D) c n W ≤ n :=
        (le_of_not_gt fun h => hw.1.2 ⟨c,hc,h⟩).trans
          ((Nat.le_ceil a).trans (by exact_mod_cast hna))
      have hmove : |F n c W' - F n c W| ≤ C * ρ^D / √n :=
        hs n ρ c c W W' hρ1 hfit (opOk hw.1.1) (hc.trans (by linarith))
          (ProgramsAS.rows_le_of_rowMom (G := ProgramsAS.gS mat tr σ φ ψ c n K W) hD hn hrow)
          hdist.le (by simpa only [sub_self, norm_zero, mul_zero] using zero_le_one.trans hρ1)
      have hoff : |F n c W - t c| ≤ 1 := le_of_not_gt fun h => hw.2 ⟨c,hc,h⟩
      have ht' : |t c| ≤ b := hb (Set.mem_image_of_mem _ (mem_closedBall_zero_iff.2 hc))
      have htri (x y : ℝ) : |x| ≤ |x-y| + |y| := by
        simpa only [sub_add_cancel] using abs_add_le (x-y) y
      dsimp only [B] at hbad
      linarith only [htri (F n c W') (F n c W), htri (F n c W) (t c), hmove.trans_lt hsmall,
        hoff, ht', le_abs_self b, hbad]
  have he : {W | (1 : ℝ) ≤ |I W - 0|} = E n := by
    ext W
    by_cases h : W ∈ E n <;> simp [I, h]
  have hpow : ρ ^ (2*j) = (n : ℝ)^s := by
    have hj : 2 * j = 4 * D * s := by
      dsimp only [j]
      ring
    rw [hj, pow_mul, ProgramsAS.rpow_pow_eq hD]
  rw [he, hpow] at hd
  rw [← ofReal_measureReal]
  exact ENNReal.ofReal_le_ofReal hd

open scoped MatrixOrder in
open NoRank.Initial Matrix in
/-- The terminal feedback scalar and the final row test share the same compact-cube event. -/
private theorem iv_cube_rapid {r K : ℕ} (P : Program k (d+1) r)
    (hφ : ∀ j < K, Joint (P.input j)) (hψ : ∀ j ≤ K, Joint (P.ψ j))
    (o : Readout r (d+1) K) (ho : o.Regular) {R : ℝ} (hR : 0 ≤ R) :
    ∃ B : ℝ, 0 ≤ B ∧ Rapid (drawLaw k d)
      (fun n => {z | ∃ c : Fin r → ℝ, ‖c‖ ≤ R ∧ B < |P.eval o c z|}) := by
  let μ := (0 : Fin (d+1) → ℝ)
  let S := (1 : Matrix (Fin (d+1)) (Fin (d+1)) ℝ)
  let A := CFC.sqrt S
  let mat := IV.encMat P.matIndex (d+1)
  let tr := IV.encTr P.tr (d+1)
  let σ := IV.encSig P.σ (d+1)
  let φ := encKernel μ A K 1 P.input
  let ψ := encKernel μ A K 0 P.ψ
  let T (f : Test r (d+1) K) := sampleAverage mat tr σ φ ψ ((d+1)+K) (encTest μ A f)
  let Q (n : ℕ) (W : Idx ((k+1)+(d+1)) n → ℝ) : Draw k d n :=
    (IV.vOf μ A W, IV.restr (d := 1) (IV.restr (M := k+1) W))
  have family (f : Test r (d+1) K) (hf : Joint f) (b : ℝ) (hb : 0 ≤ b) :
      ∃ C : ℝ, 0 ≤ C ∧ Rapid (matsLaw ((k+1)+(d+1)))
        (fun n => {W | ∃ c : Fin (r+1) → ℝ, ‖c‖ ≤ b ∧ C < |T f n c W|}) := by
    obtain ⟨hφ', L, p, ht⟩ := encoding_joint μ A P.input 1 hφ hf
    have hψ' := (encoding_joint (K := K) μ A P.ψ 0 (fun j hj => hψ j hj.le) hf).1
    exact square_cube_rapid mat tr σ φ ψ _ _ hφ' hψ' ht hb
  obtain ⟨h, hh, he, _⟩ := readout_as_test P μ S o ho (hψ K le_rfl)
  obtain ⟨g, hg, gm, _⟩ := moment_as_test P μ S (Fin.last K) (hψ K le_rfl)
  obtain ⟨b, hb, eg⟩ := family g hg R hR
  obtain ⟨B, hB, eh⟩ := family h hh (R+b) (add_nonneg hR hb)
  refine ⟨B, hB, ?_⟩
  let E (n : ℕ) : Set (Draw k d n) := {z | ∃ c : Fin r → ℝ, ‖c‖ ≤ R ∧ B < |P.eval o c z|}
  have hE (n : ℕ) : MeasurableSet (E n) := by
    apply IsOpen.measurableSet
    apply isOpen_iff_forall_mem_open.2
    rintro z ⟨c, hc, hz⟩
    have hcont : Continuous (fun z' : Draw k d n => P.eval o c z') :=
      (continuous_eval P hφ (fun j hj => Or.inl (hψ j hj)) o ho n).comp
        (continuous_const.prodMk continuous_id)
    exact ⟨{z' | B < |P.eval o c z'|}, fun _ hz' => ⟨c, hc, hz'⟩, isOpen_lt continuous_const hcont.abs, hz⟩
  have hsub : Rapid (matsLaw ((k+1)+(d+1))) (fun n => Q n ⁻¹' E n) := by
    refine Rapid.mono (Rapid.union eg eh) (Eventually.of_forall fun n => ?_)
    rintro W ⟨c, hc, hz⟩
    let s := T g n (Fin.snoc c 0) W
    have hs : s = P.momentAt K c (Q n W) K :=
      ((encoded_test_eq P μ S g).1 n c 0 W).trans (gm n c 0 (Q n W)).symm
    by_cases hbig : b < |s|
    · left
      exact ⟨Fin.snoc c 0, (Limits.norm_snoc_le _ _).trans (by simpa using hc), hbig⟩
    · right
      refine ⟨Fin.snoc c s, (Limits.norm_snoc_le _ _).trans (add_le_add hc (le_of_not_gt hbig)), ?_⟩
      have e := (encoded_test_eq P μ S h).1 n c s W
      have eq : T h n (Fin.snoc c s) W = P.eval o c (Q n W) := by
        refine e.trans ?_
        rw [hs]
        exact he n c (Q n W)
      rw [eq]
      exact hz
  intro p
  obtain ⟨C, hC, hbound⟩ := hsub p
  refine ⟨C, hC, hbound.mono fun n hn => ?_⟩
  have hd : Measurable (Prod.map (id : (Fin n → Fin (d+1) → ℝ) → _)
      (IV.restr (M := k) (d := 1) (n := n))) := measurable_id.prodMap
        (measurable_pi_iff.2 fun i => measurable_pi_apply (Fin.castAdd 1 i.1, i.2))
  change drawLaw k d n (E n) ≤ _
  rw [drawLaw_identity, ← ivLaw_dropMatrix (M := k) μ S n, Measure.map_apply hd (hE n),
    IV.ivLaw_apply μ S ((hE n).preimage hd)]
  exact hn

open private sweepRow_mean
  from TensorEngine.Proofs.TP4Class.Analytic.Kernel

/-- Crude finite-width growth when the width and every scalar entry fit in the same box. -/
private def BoxBound {r : ℕ} (v : (Fin r → ℝ) → Rows k d) : Prop :=
  ∃ (C : ℝ) (e : ℕ), 2 ≤ C ∧ ∀ c n, 0 < n → ∀ (z : Draw k d n) (x : ℝ), C ≤ x →
    (n : ℝ) ≤ x → ‖c‖ ≤ x → (∀ i, ‖z.1 i‖ ≤ x) → (∀ i, |z.2 i| ≤ x) →
    ∀ i, |v c n z i| ≤ x ^ e

/-- One extra power absorbs a sum of two monomials on a box of radius at least two. -/
private theorem box_add {x a b : ℝ} {i j : ℕ} (hx : 2 ≤ x) (ha : a ≤ x^i) (hb : b ≤ x^j) :
    a + b ≤ x ^ (max i j + 1) := by
  have h₁ : 1 ≤ x := by linarith
  have hA := ha.trans (pow_le_pow_right₀ h₁ (le_max_left i j))
  have hB := hb.trans (pow_le_pow_right₀ h₁ (le_max_right i j))
  rw [pow_succ]
  nlinarith only [hA, hB, mul_nonneg (pow_nonneg (zero_le_one.trans h₁) (max i j)) (sub_nonneg.mpr hx)]

/-- A binary sum or difference of two bounded rows uses the same box enlargement. -/
private theorem box_binary {r : ℕ} {v w : (Fin r → ℝ) → Rows k d}
    (hv : BoxBound v) (hw : BoxBound w) (f : ℝ → ℝ → ℝ) (hf : ∀ a b, |f a b| ≤ |a| + |b|) :
    BoxBound (fun c n z i => f (v c n z i) (w c n z i)) := by
  obtain ⟨C,e,hC,hv⟩ := hv
  obtain ⟨D,j,_,hw⟩ := hw
  refine ⟨max C D, max e j + 1, hC.trans (le_max_left _ _), ?_⟩
  intro c n hn z x hx hnx hc hz hW i
  have hl := (le_max_left C D).trans hx
  have hr := (le_max_right C D).trans hx
  exact (hf _ _).trans (box_add (hC.trans hl) (hv c n hn z x hl hnx hc hz hW i)
    (hw c n hn z x hr hnx hc hz hW i))

/-- The exponents of two pointwise factors add. -/
private theorem box_product {r : ℕ} {v w : (Fin r → ℝ) → Rows k d}
    (hv : BoxBound v) (hw : BoxBound w) : BoxBound (fun c n z i => v c n z i * w c n z i) := by
  obtain ⟨C,e,hC,hv⟩ := hv
  obtain ⟨D,j,_,hw⟩ := hw
  refine ⟨max C D, e+j, hC.trans (le_max_left _ _), ?_⟩
  intro c n hn z x hx hnx hc hz hW i
  have hl := (le_max_left C D).trans hx
  rw [abs_mul, pow_add]
  exact mul_le_mul (hv c n hn z x hl hnx hc hz hW i)
    (hw c n hn z x ((le_max_right C D).trans hx) hnx hc hz hW i) (abs_nonneg _) (pow_nonneg (by linarith) _)

/-- A finite sweep costs only a fixed power on the exceptional Gaussian draws. -/
private theorem sweep_box {r : ℕ} {v : (Fin r → ℝ) → Rows k d} (hv : SweepRow v) : BoxBound v := by
  have grow {m : ℕ} {f : (Fin m → ℝ) → ℝ} (hf : GenX.Plx f) (e : ℕ) :
      ∃ C : ℝ, 2 ≤ C ∧ ∃ b : ℕ, ∀ x ≥ C, ∀ u, ‖u‖ ≤ x^e → |f u| ≤ x^b := by
    obtain ⟨L,p,hL⟩ := hf.pl
    refine ⟨max 2 (|f 0| + |L|), le_max_left _ _, 1 + (max 0 e + 1) * (p+1), ?_⟩
    intro x hx u hu
    have h₂ := (le_max_left (2:ℝ) (|f 0|+|L|)).trans hx
    have hsum := box_add (i := 0) h₂ (show (1:ℝ) ≤ x^0 by simp) hu
    rw [pow_add, pow_one, pow_mul]
    exact (hL.growth u).trans (mul_le_mul ((le_max_right _ _).trans hx)
      (pow_le_pow_left₀ (by positivity) hsum _) (by positivity) (by linarith))
  induction hv with
  | initial f hf =>
    obtain ⟨C,hC,e,he⟩ := grow hf 1
    exact ⟨C,e,hC,fun _ _ _ z x hx _ _ hz _ i => he x hx _ (by simpa only [pow_one] using hz i)⟩
  | scalar f hf =>
    obtain ⟨C,hC,e,he⟩ := grow hf 1
    exact ⟨C,e,hC,fun c _ _ _ x hx _ hc _ _ _ => he x hx c (by simpa only [pow_one] using hc)⟩
  | @map v hv f hf ih =>
    obtain ⟨C,e,hC,he⟩ := ih
    obtain ⟨D,_,b,hb⟩ := grow hf e
    refine ⟨max C D,b,hC.trans (le_max_left _ _), ?_⟩
    intro c n hn z x hx hn' hc hz hW i
    have hi := he c n hn z x ((le_max_left _ _).trans hx) hn' hc hz hW i
    apply hb x ((le_max_right C D).trans hx) (fun _ : Fin 1 => v c n z i)
    apply (pi_norm_le_iff_of_nonneg (pow_nonneg (by linarith [(le_max_left C D).trans hx]) _)).2
    intro t
    simpa only [Real.norm_eq_abs] using hi
  | add _ _ ih ih' => exact box_binary ih ih' (· + ·) abs_add_le
  | sub _ _ ih ih' =>
    exact box_binary ih ih' (· - ·) fun a b => by
      simpa only [sub_eq_add_neg, abs_neg] using abs_add_le a (-b)
  | mul _ _ ih ih' => exact box_product ih ih'
  | @sum p v _ ih =>
    have hs (s : Finset (Fin p)) : BoxBound (fun c n z i => ∑ j ∈ s, v j c n z i) := by
      classical
      induction s using Finset.induction_on with
      | empty =>
        refine ⟨2, 0, le_rfl, ?_⟩
        intros
        simp
      | insert j s hj prev =>
        simpa only [Finset.sum_insert hj] using box_binary (ih j) prev (· + ·) abs_add_le
    exact hs Finset.univ
  | gram _ _ ih ih' =>
    obtain ⟨C,e,hC,he⟩ := box_product ih ih'
    exact ⟨C,e,hC,fun c n hn z x hx hw hc hz hW _ =>
      Univ.abs_avg_le (pow_nonneg (by linarith) _) (he c n hn z x hx hw hc hz hW)⟩
  | @matrix v hv j tr ih =>
    obtain ⟨C,e,hC,he⟩ := ih
    refine ⟨C,e+2,hC,?_⟩
    intro c n hn z x hx hw hc hz hW i
    have hn1 : (1 : ℝ) ≤ n := by exact_mod_cast hn
    have hx₀ : 0 ≤ x := by linarith
    have hg : |1 / Real.sqrt (n:ℝ)| ≤ 1 := by
      rw [abs_of_nonneg (by positivity)]
      exact (div_le_one (Real.sqrt_pos.mpr (Nat.cast_pos.mpr hn))).2 (Real.one_le_sqrt.2 hn1)
    have hsum (w : Fin n → ℝ) (h : ∀ a, |w a| ≤ x) :
        |(∑ a, w a * v c n z a) * (1 / Real.sqrt n)| ≤ x^(e+2) := by
      rw [abs_mul]
      refine (mul_le_of_le_one_right (abs_nonneg _) hg).trans ((Finset.abs_sum_le_sum_abs _ _).trans ?_)
      calc
        _ ≤ ∑ _a : Fin n, x*x^e := Finset.sum_le_sum fun a _ => by
          rw [abs_mul]
          exact mul_le_mul (h a) (he c n hn z x hx hw hc hz hW a) (abs_nonneg _) (by linarith)
        _ = (n:ℝ)*(x*x^e) := by simp [nsmul_eq_mul]
        _ ≤ x*(x*x^e) := mul_le_mul_of_nonneg_right hw (by positivity)
        _ = _ := by ring
    cases tr with
    | false =>
      simpa only [Bool.false_eq_true, if_false, Ops.linear_apply] using
        hsum (blk z.2 j i) (fun a => hW (j,i,a))
    | true =>
      simpa only [if_true, Ops.linearT_apply, mul_comm]
        using hsum (fun a => blk z.2 j a i) (fun a => hW (j,a,i))
  | congr _ he ih =>
    obtain ⟨C,e,hC,h⟩ := ih
    exact ⟨C,e,hC,fun c n hn z x hx hw hc hz hW i =>
      (congrArg abs (he c n hn z i)).symm.le.trans (h c n hn z x hx hw hc hz hW i)⟩

/-- Constants have all their moments on every finite-width probability space. -/
private theorem widthMoments_const (a : ℝ) : WidthMoments (k := k) (d := d) (fun _ _ => a) :=
  fun p => ⟨a^p, fun _ _ => ⟨integrable_const _, by simp⟩⟩

/-- Empirical Gaussian energies pay for individual entries on the exceptional draws. -/
private theorem draw_box :
    ∃ H : Statistic k d, (∀ n > 0, ∀ z, 1 ≤ H n z) ∧ WidthMoments H ∧
      ∀ n : ℕ, n > 0 → ∀ z, (∀ i, ‖z.1 i‖ ≤ 4*(n:ℝ)^2 * H n z) ∧
        ∀ i, |z.2 i| ≤ 4*(n:ℝ)^2 * H n z := by
  let Q (n : ℕ) (z : Draw k d n) : ℝ := (∑ i, (1+‖z.1 i‖)^1) / n
  let Y (n : ℕ) (z : Draw k d n) : ℝ := Univ.Ysum z.2 / ((n:ℝ)+1)^2
  have hq (n : ℕ) (z : Draw k d n) : 0 ≤ Q n z := by
    dsimp only [Q]
    positivity
  have hy (n : ℕ) (z : Draw k d n) : 0 ≤ Y n z :=
    div_nonneg (zero_le_one.trans (Univ.one_le_Ysum _)) (sq_nonneg _)
  have hY : WidthMoments Y := by
    intro p
    cases p with
    | zero => exact ⟨1, fun _ _ => ⟨by simp, by simp⟩⟩
    | succ p =>
      obtain ⟨A,hA⟩ := Univ.integral_Ysum_pow_le (M := k) Univ.subG_gaussian p
      refine ⟨A, fun n _ => ?_⟩
      let g (W : Idx k n → ℝ) := Univ.Ysum W ^ (p+1)
      have hmp := measurePreserving_snd (μ := Limits.weightLaw n (d+1)) (ν := matsLaw k n)
      have hm : Measurable g := Univ.measurable_Ysum.pow_const _
      have hi : Integrable g (matsLaw k n) := (hA n).1
      have hi' := ((hmp.integrable_comp hm.aestronglyMeasurable).2 hi).div_const (((n:ℝ)+1)^(2*(p+1)))
      have hv (z : Draw k d n) : Y n z ^ (p+1) = g z.2 / ((n:ℝ)+1)^(2*(p+1)) := by
        simp only [Y, g, div_pow, pow_mul]
      simp only [hv]
      refine ⟨hi', ?_⟩
      rw [integral_div, ← integral_map hmp.measurable.aemeasurable hm.aestronglyMeasurable, drawLaw, hmp.map_eq]
      exact (div_le_iff₀ (by positivity)).2 (hA n).2
  let H : Statistic k d := fun n z => (1 + Q n z) + Y n z
  have hH n (z : Draw k d n) : 1 ≤ H n z := by
    dsimp only [H]
    linarith [hq n z, hy n z]
  refine ⟨H, fun n _ => hH n, widthMoments_add
    (widthMoments_add (widthMoments_const 1) (gaussian_row_mean_moments 1)
      (fun _ _ _ => zero_le_one) (fun n _ => hq n)) hY
    (fun n _ z => by linarith [hq n z]) (fun n _ => hy n), ?_⟩
  intro n hn z
  have hn1 : (1:ℝ) ≤ n := by exact_mod_cast hn
  have hsq : (n:ℝ) ≤ 4*(n:ℝ)^2 := by nlinarith [sq_nonneg ((n:ℝ)-1)]
  have hden : ((n:ℝ)+1)^2 ≤ 4*(n:ℝ)^2 := by nlinarith [sq_nonneg ((n:ℝ)-1)]
  constructor
  · intro i
    have hsum := Finset.single_le_sum (s := Finset.univ) (f := fun j => (1+‖z.1 j‖)^1)
      (fun j _ => by positivity) (Finset.mem_univ i)
    have he : Q n z * n = ∑ i, (1+‖z.1 i‖)^1 := div_mul_cancel₀ _ (Nat.cast_ne_zero.mpr hn.ne')
    have hle : Q n z ≤ H n z := by
      dsimp only [H]
      linarith [hy n z]
    calc
      ‖z.1 i‖ ≤ (1 + ‖z.1 i‖)^1 := by
        rw [pow_one]
        linarith
      _ ≤ Q n z * n := hsum.trans_eq he.symm
      _ ≤ H n z * (4*(n:ℝ)^2) := mul_le_mul hle hsq (Nat.cast_nonneg n) (zero_le_one.trans (hH n z))
      _ = _ := mul_comm _ _
  · intro i
    have hs := Finset.single_le_sum (s := Finset.univ) (f := fun j => z.2 j ^ 2)
      (fun j _ => sq_nonneg _) (Finset.mem_univ i)
    have hY0 : |z.2 i| ≤ Univ.Ysum z.2 := by
      dsimp [Univ.Ysum]
      nlinarith [sq_abs (z.2 i), sq_nonneg (|z.2 i| - 1/2)]
    have he : Y n z * ((n:ℝ)+1)^2 = Univ.Ysum z.2 := div_mul_cancel₀ _ (by positivity)
    have hle : Y n z ≤ H n z := by
      dsimp only [H]
      linarith [hq n z]
    rw [← he] at hY0
    exact hY0.trans ((mul_le_mul hle hden (sq_nonneg _) (zero_le_one.trans (hH n z))).trans_eq
      (mul_comm _ _))

/-- In readout units each prescribed slope enters a hidden sweep divided by the square root of width. -/
private theorem sweep_slope_mean {r : ℕ} {v : (Fin r → ℝ) → Rows k d} (hv : SweepRow v) :
    ∃ (H : Statistic k d) (m : ℕ), (∀ n > 0, ∀ z, 0 ≤ H n z) ∧ WidthMoments H ∧
      ∀ n > 0, ∀ (z : Draw k d n) R, 0 ≤ R → ∀ c, ‖c‖ ≤ max 1 (R / √n) →
        |(∑ i, v c n z i) / n| ≤ H n z * (1+R)^m := by
  obtain ⟨K,P,o,hP,hψ,ho,he⟩ := sweepRow_mean hv
  obtain ⟨B,hB,hr⟩ := iv_cube_rapid P hP hψ o ho (R := 1) zero_le_one
  let E (n : ℕ) : Set (Draw k d n) := {z | ∃ c, ‖c‖ ≤ 1 ∧ B < |P.eval o c z|}
  obtain ⟨C,e,hC,box⟩ := sweep_box hv
  obtain ⟨A,hA,hmA,ha⟩ := draw_box (k := k) (d := d)
  obtain ⟨J,hJ,hmJ,hj⟩ := exceptional_width_moments (E := E) hr (2*e)
  let L := max C 4
  let F : Statistic k d := fun n z => (L*A n z)^e
  have hL : 4 ≤ L := le_max_right _ _
  have hF (n) (hn : 0 < n) (z : Draw k d n) : 0 ≤ F n z :=
    pow_nonneg (mul_nonneg (by linarith) (zero_le_one.trans (hA n hn z))) _
  have hMF : WidthMoments F := widthMoments_pow (widthMoments_const_mul hmA (C := L) (by linarith)) e
  let G : Statistic k d := fun n z => (1 + J n z) * F n z
  have hG n hn (z : Draw k d n) : 0 ≤ G n z :=
    mul_nonneg (by linarith [hJ n hn z]) (hF n hn z)
  have hmG : WidthMoments G := widthMoments_mul
    (widthMoments_add (widthMoments_const 1) hmJ (fun _ _ _ => zero_le_one) hJ) hMF
    (fun n hn z => by linarith [hJ n hn z]) hF
  refine ⟨fun n z => B + G n z, 4*e + e, fun n hn z => add_nonneg hB (hG n hn z),
    widthMoments_add (widthMoments_const B) hmG (fun _ _ _ => hB) hG, ?_⟩
  intro n hn z R hR c hc
  have hn1 : (1:ℝ) ≤ n := by exact_mod_cast hn
  have hn2 : 1 ≤ (n:ℝ)^2 := one_le_pow₀ hn1
  have hR1 : 1 ≤ 1+R := by linarith
  have hR0 : 0 ≤ 1+R := zero_le_one.trans hR1
  have hs : 1 ≤ √(n:ℝ) := Real.one_le_sqrt.2 hn1
  by_cases good : z ∉ E n ∧ R ≤ √n
  · have hcube : ‖c‖ ≤ 1 := hc.trans (max_le le_rfl ((div_le_one (by linarith)).2 good.2))
    have bound : |P.eval o c z| ≤ B := le_of_not_gt fun h => good.1 ⟨c,hcube,h⟩
    rw [he c n hn z] at bound
    exact bound.trans ((le_add_of_nonneg_right (hG n hn z)).trans
      (le_mul_of_one_le_right (add_nonneg hB (hG n hn z)) (one_le_pow₀ hR1)))
  let x := L * A n z * (n:ℝ)^2 * (1+R)
  have hLA : 1 ≤ L * A n z := one_le_mul_of_one_le_of_one_le (by linarith) (hA n hn z)
  have hx₁ : L ≤ x := by
    dsimp only [x]
    calc
      L ≤ L*A n z := le_mul_of_one_le_right (by linarith) (hA n hn z)
      _ ≤ _ := (le_mul_of_one_le_right (zero_le_one.trans hLA) hn2).trans
        (le_mul_of_one_le_right (mul_nonneg (zero_le_one.trans hLA) (sq_nonneg _)) hR1)
  have hx₂ : 4*(n:ℝ)^2*A n z ≤ x := by
    dsimp only [x]
    calc
      _ = 4 * A n z * (n:ℝ)^2 := by ring
      _ ≤ L * A n z * (n:ℝ)^2 := mul_le_mul_of_nonneg_right
        (mul_le_mul_of_nonneg_right hL (zero_le_one.trans (hA n hn z))) (sq_nonneg _)
      _ ≤ _ := le_mul_of_one_le_right (mul_nonneg (zero_le_one.trans hLA) (sq_nonneg _)) hR1
  have hxR : 1+R ≤ x := le_mul_of_one_le_left hR0 (one_le_mul_of_one_le_of_one_le hLA hn2)
  have hnx : (n:ℝ) ≤ x := by
    have h : (n:ℝ) ≤ (n:ℝ)^2 := le_self_pow₀ hn1 (by norm_num)
    exact h.trans ((le_mul_of_one_le_left (sq_nonneg _) hLA).trans
      (le_mul_of_one_le_right (mul_nonneg (zero_le_one.trans hLA) (sq_nonneg _)) hR1))
  have hcx := hc.trans ((max_le hR1 (by linarith [div_le_self hR hs])).trans hxR)
  have rows := box c n hn z x ((le_max_left C 4).trans hx₁) hnx hcx
    (fun i => ((ha n hn z).1 i).trans hx₂) (fun i => ((ha n hn z).2 i).trans hx₂)
  have hmean := Univ.abs_avg_le (pow_nonneg (by linarith : 0 ≤ x) e) rows
  have hne : (n:ℝ)^(2*e) ≤ (1 + J n z)*(1+R)^(4*e) := by
    by_cases hz : z ∈ E n
    · exact (hj n z hz).trans ((le_add_of_nonneg_left zero_le_one).trans
        (le_mul_of_one_le_right (by linarith [hJ n hn z]) (one_le_pow₀ hR1)))
    · have hlt : √(n:ℝ) ≤ R := (lt_of_not_ge (fun h => good ⟨hz,h⟩)).le
      have hsq : (n:ℝ) ≤ (1+R)^2 := by
        calc (n:ℝ) = (√(n:ℝ))^2 := (Real.sq_sqrt (Nat.cast_nonneg n)).symm
             _ ≤ _ := pow_le_pow_left₀ (Real.sqrt_nonneg _) (by linarith) _
      refine (pow_le_pow_left₀ (Nat.cast_nonneg n) hsq (2*e)).trans ?_
      rw [← pow_mul, show 2*(2*e) = 4*e by omega]
      exact le_mul_of_one_le_left (pow_nonneg hR0 _) (by linarith [hJ n hn z])
  calc
    _ ≤ x ^ e := hmean
    _ = F n z * (n:ℝ)^(2*e) * (1+R)^e := by simp only [x,F,mul_pow,pow_mul]
    _ ≤ F n z * ((1 + J n z)*(1+R)^(4*e)) * (1+R)^e :=
      mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hne (hF n hn z)) (pow_nonneg hR0 _)
    _ = G n z * (1+R)^(4*e+e) := by
      rw [pow_add]
      dsimp only [G]
      ring
    _ ≤ _ := mul_le_mul_of_nonneg_right (le_add_of_nonneg_left hB) (pow_nonneg hR0 _)

open private frozenStep frozenWalk frozenGram readoutUnits back_readoutUnits
  frozenStep_live normalizedBlockGram normalizedBlockGram_eq mixedBodyGram hiddenSlopeTerm
  hiddenSlopeTerm_eq readoutGram frozenRoutine slopeWeights slopeResponse slopeResponse_hasDerivAt
  slope_error_bound frozenStep_hidden frozenStep_input
  from TensorEngine.Proofs.TP4Class.Analytic.Kernel

/-- The fixed input fan-in leaves an extra inverse-width factor in critical SP. -/
private def spBlock (u : ℝ) (l : Layer k) : ℝ := if l = 0 then u else 1

/-- Express both step and tangent coefficients in the normalized readout units. -/
private def spRates (k : ℕ) (u : ℝ) : FrozenRates k := ⟨1,1,spBlock u,1,spBlock u⟩

/-- A mixed tangent Gram of an entire prescribed history is one shared-register row expression. -/
private theorem sp_trial_row (φ : ℝ → ℝ) (hφ : Smooth φ) (u : Routine d) (t : ℕ) (y : Input d) :
    let N := model (standard (k+1) 1) d φ
    let a (c : Fin ((t+1)+1) → ℝ) (j : ℕ) := c (Fin.castSucc (⟨min j t, Nat.lt_succ_of_le
      (min_le_right j t)⟩ : Fin (t+1)))
    let b (c : Fin ((t+1)+1) → ℝ) := spRates k (c (Fin.last (t+1)))
    let W j c n (z : Draw k d n) := frozenWalk N (b c) u (a c) z j
    SweepRow (fun c n z _ => frozenGram N (b c) (W (t+1) c n z) (W t c n z) y (u.sample t)) := by
  intro N a b W
  let A := Fin ((t+1)+1) → ℝ
  have rate (l : Layer k) : GenX.Plx (fun c : A => (b c).stepH l) := by
    by_cases hl : l = 0
    · simpa only [b,spRates,spBlock,if_pos hl] using GenX.plx_coord (Fin.last (t+1))
    · simpa only [b,spRates,spBlock,if_neg hl] using (GenX.plx_const (m := (t+1)+1) 1)
  have acts (j : ℕ) : SweepActions (W j) := by
    induction j with
    | zero =>
      constructor
      · intro x
        have hf : GenX.Plx (Training.hrow x) :=
          (GenX.plx_sum _ fun i : Fin d => (GenX.plx_coord i.castSucc).mul (GenX.plx_const (x i))).mul
            (GenX.plx_const (1 / Real.sqrt d))
        apply (SweepRow.initial _ hf).congr
        intro c n hn z i
        have h₀ : N.param.initCost 0 = 0 := by simp [N,model,AbcParam.initCost,standard]
        change Training.hrow x (z.1 i) = Training.hid (initWeights N.param z).input x i
        simpa only [initWeights,h₀,widthScale,neg_zero,Real.rpow_zero,one_mul] using
          (Training.hid_Ue z.1 x i).symm
      · intro l tr v hv
        apply (hv.matrix l tr).congr
        intro c n hn z i
        have hl : N.param.initCost l.succ.castSucc = 1/2 := by
          simp [N,model,AbcParam.initCost,standard,AbcParam.firstIndicator]
        have hp : widthScale n (N.param.initCost l.succ.castSucc) = 1 / Real.sqrt n := by
          rw [hl,widthScale,Real.rpow_neg (Nat.cast_nonneg n),Real.sqrt_eq_rpow]
          exact (one_div _).symm
        cases tr <;> simp only [W,frozenWalk,initWeights,hp,Bool.false_eq_true,if_false,if_true,
          Ops.linear_apply,Ops.linearT_apply,mul_one,Finset.sum_mul] <;>
          exact Finset.sum_congr rfl fun _ _ => by ring
      · apply (SweepRow.initial Training.vrow (GenX.plx_coord _)).congr
        intro c n _ z i
        simp [W,frozenWalk,b,spRates,Training.vrow,Training.ve]
    | succ j ih =>
      let x := u.sample j
      have g : SweepRow (k := k) (d := d) (fun c _ _ _ => u.η * a c j) :=
        (SweepRow.scalar _ (GenX.plx_const _)).mul (SweepRow.scalar _ (GenX.plx_coord _))
      have rows := fun l => ih.rows N hφ x l
      constructor
      · intro y'
        let dot := (∑ p, x p * y' p) * (1 / Real.sqrt d)^2
        have corr := (((SweepRow.scalar _ (rate 0)).mul g).mul (rows 0).2).mul
          (SweepRow.scalar (fun _ => dot) (GenX.plx_const _))
        exact ((ih.input y').sub corr).congr fun c n _ z i =>
          (frozenStep_input N (b c) (W j c n z) x y' (u.η * a c j) i).symm
      · intro l tr v hv
        have coeff := (SweepRow.scalar _ (rate l.succ)).mul g
        cases tr with
        | false =>
          have corr := (coeff.mul (rows l.succ).2).mul (((rows l.castSucc).1).gram hv)
          exact ((ih.hidden l false hv).sub corr).congr fun c n _ z i =>
            (frozenStep_hidden N (b c) (W j c n z) x (u.η*a c j) l false (v c n z) i).symm
        | true =>
          have corr := (coeff.mul (rows l.castSucc).1).mul (((rows l.succ).2).gram hv)
          exact ((ih.hidden l true hv).sub corr).congr fun c n _ z i =>
            (frozenStep_hidden N (b c) (W j c n z) x (u.η*a c j) l true (v c n z) i).symm
      · exact ih.readout.sub (((SweepRow.scalar (fun _ : A => (1:ℝ)) (GenX.plx_const _)).mul g).mul
          (rows (Fin.last k)).1)
  have left := fun l => (acts (t+1)).rows N hφ y l
  have right := fun l => (acts t).rows N hφ (u.sample t) l
  apply ((SweepRow.scalar (fun _ : A => (1:ℝ)) (GenX.plx_const _)).mul
    (((left (Fin.last k)).1).gram (right (Fin.last k)).1)).add
  apply SweepRow.sum
  intro l
  apply ((SweepRow.scalar _ (rate l)).mul (((left l).2).gram (right l).2)).mul
  cases l using Fin.cases with
  | zero => exact SweepRow.scalar (fun _ => Training.gram y (u.sample t)) (GenX.plx_const _)
  | succ l => exact ((left l.castSucc).1).gram (right l.castSucc).1

/-- Replaying the normalized sweep gives the two contractions in the exact slope derivative. -/
private theorem sp_trial_read (φ : ℝ → ℝ) (u : Routine d) (v : ℕ → ℝ) (t : ℕ) (y : Input d)
    {n : ℕ} (hn : 0 < n) (z : Draw k d n) (a : ℝ) :
    let N := model (standard (k+1) 1) d φ
    let γ := widthScale n (1/2)
    let c : Fin ((t+1)+1) → ℝ := Fin.snoc (α := fun _ => ℝ)
      (fun j : Fin (t+1) => γ * (if j.val < t then v j.val else a)) ((n:ℝ)⁻¹)
    let s j := c (Fin.castSucc (⟨min j t, Nat.lt_succ_of_le (min_le_right j t)⟩ : Fin (t+1)))
    let b := spRates k (c (Fin.last (t+1)))
    let W := frozenWalk N b u s z
    let w := state N (prescribedSlopes u.η u.sample v) t z
    let w' := slopeWeights N u t w a
    frozenGram N b (W (t+1)) (W t) y (u.sample t) =
      readoutGram N w' w y (u.sample t) + mixedBodyGram N w' w y (u.sample t) := by
  intro N γ c s b W w w'
  let U := fun q : Weights k d n => readoutUnits q (widthScale n (-(1/2)))
  have hi : N.param.initCost (Fin.last _) = 1/2 := by simp [N,model,AbcParam.initCost,standard]
  have hq (i : Fin ((k+1)+1)) : N.param.stepCost i = 1 := by
    simp [N, model, AbcParam.stepCost, standard]
  have hm : (1/2 : ℝ) = min (N.param.initCost (Fin.last _)) (N.param.stepCost (Fin.last _)) := by
    rw [hi, hq]
    norm_num
  have hl (l : Layer k) : N.param.layerR l = 1/2 + AbcParam.firstIndicator l := by
    rw [AbcParam.layerR, ← hm, AbcParam.bodyCost, hq]
    ring
  have hfactor (l : Layer k) :
      widthScale n (AbcParam.firstIndicator l) = spBlock ((n:ℝ)⁻¹) l := by
    by_cases h : l = 0
    · subst l
      simp [AbcParam.firstIndicator,spBlock,widthScale,Real.rpow_neg_one]
    · have hv : l.val ≠ 0 := fun he => h (Fin.ext he)
      simp [AbcParam.firstIndicator,spBlock,h,hv,widthScale]
  have hb : b = spRates k ((n:ℝ)⁻¹) := by simp only [b,c,Fin.snoc_last]
  let live : FrozenRates k := { b with stepV := γ, stepH := fun l => γ * b.stepH l }
  have hH (l : Layer k) : live.stepH l = widthScale n (N.param.layerR l) := by
    simp only [live, hb, spRates, hl, widthScale_add hn, hfactor, γ]
  have hV : live.stepV = widthScale n (N.param.stepCost (Fin.last _) - 1/2) := by
    rw [hq,show (1:ℝ)-1/2=1/2 by norm_num]
  have step (j : ℕ) (q : Weights k d n) (x : ℝ) :
      frozenStep N b (U q) (u.sample j) (u.η*(γ*x)) = U (slopeWeights N u j q x) := by
    simp only [U]
    rw [← frozenStep_live N hn live u j x q (1/2) hm hH hV]
    simp only [live,frozenStep,hb,spRates]
    congr 1
    · funext i j
      ring
    · funext l i j
      ring
    · funext i
      ring
  let u' := prescribedSlopes u.η u.sample v
  have hinit : W 0 = U (initWeights N.param z) := by
    have hγδ : widthScale n (-(1/2)) * widthScale n (1/2) = 1 := by
      rw [← widthScale_add hn, neg_add_cancel] <;> simp [widthScale]
    simp only [W,frozenWalk,U,readoutUnits,initWeights,hi,hb,spRates,← mul_assoc,hγδ,one_mul]
  have hist (j : ℕ) (hj : j ≤ t) : W j = U (state N u' j z) := by
    induction j with
    | zero => exact hinit
    | succ j ih =>
      have hj' := Nat.lt_of_succ_le hj
      have hs : s j = γ*v j := by
        simp only [s, c, min_eq_left hj'.le, Fin.snoc_castSucc, Fin.val_mk, hj', ↓reduceIte]
      change frozenStep N b (W j) (u.sample j) (u.η * s j) = _
      rw [hs, ih hj'.le, step] <;> rfl
  have trial : W (t+1) = U w' := by
    change frozenStep N b (W t) (u.sample t) (u.η * s t) = _
    rw [hist t le_rfl, show s t = γ*a by
      simp only [s, c, min_self, Fin.snoc_castSucc, Fin.val_mk, lt_irrefl, ↓reduceIte], step]
  have hg (l : Layer k) :
      widthScale n (1/2+N.param.layerR l-1) = spBlock ((n:ℝ)⁻¹) l := by
    rw [hl,show 1/(2:ℝ)+(1/2+AbcParam.firstIndicator l)-1 = AbcParam.firstIndicator l by ring,hfactor]
  rw [trial,hist t le_rfl]
  change frozenGram N b (U w') (U w) y (u.sample t) = _
  rw [← show normalizedBlockGram N false w' w y (u.sample t) = readoutGram N w' w y (u.sample t)
    from normalizedBlockGram_eq N hn false _ _ _ _, ← show normalizedBlockGram N true w' w y (u.sample t) =
      mixedBodyGram N w' w y (u.sample t) from normalizedBlockGram_eq N hn true _ _ _ _]
  have hread : widthScale n (N.param.stepCost (Fin.last _) - 1) = 1 := by
    simp only [hq,sub_self,widthScale,neg_zero,Real.rpow_zero]
  simp only [frozenGram,normalizedBlockGram,Bool.false_eq_true,if_false,if_true,← hm,hg,
    hread,hb,spRates,back_readoutUnits,U] <;> rfl

/-- Integrating the mixed tangent along the last SGD step costs one power of its prescribed slope. -/
private theorem standard_increment_envelope (φ : ℝ → ℝ) (hφ : Smooth φ) (η : ℝ)
    (xs : ℕ → Input d) (t : ℕ) (y : Input d) :
    let N := model (standard (k+1) 1) d φ
    ∃ (H : Statistic k d) (m : ℕ), (∀ n > 0, ∀ z, 0 ≤ H n z) ∧ WidthMoments H ∧
      ∀ v n, 0 < n → ∀ (z : Draw k d n) R, 0 ≤ R → (∀ i < t+1, |v i| ≤ R) →
        let u := prescribedSlopes η xs v
        |logits N u (t+1) y n z - logits N u t y n z| ≤ H n z * (1+R)^m := by
  intro N
  let u₀ := prescribedSlopes η xs 0
  obtain ⟨J,b,hJ,hmJ,bound⟩ := sweep_slope_mean (sp_trial_row (k := k) φ hφ u₀ t y)
  refine ⟨fun n z => |η| * J n z, b+1, fun n hn z => mul_nonneg (abs_nonneg _) (hJ n hn z),
    widthMoments_const_mul hmJ (abs_nonneg η), ?_⟩
  intro v n hn z R hR hv u
  let w := state N u t z
  let F := slopeResponse N u₀ t y w
  let B := (|η| * J n z) * (1+R)^b
  have hB : 0 ≤ B := mul_nonneg (mul_nonneg (abs_nonneg _) (hJ n hn z)) (pow_nonneg (by linarith) _)
  have hD (a : ℝ) (ha : |a| ≤ R) : ∃ D, HasDerivAt F D a ∧ |D+(0:ℝ)| ≤ B := by
    let γ := widthScale n (1/2)
    let hist (j : Fin (t+1)) := γ*(if j.val < t then v j.val else a)
    let c := Fin.snoc (α := fun _ => ℝ) hist ((n:ℝ)⁻¹)
    have hn' : (1:ℝ) ≤ n := by exact_mod_cast hn
    have hγ : γ = (√(n:ℝ))⁻¹ := by
      simp only [γ, widthScale, Real.rpow_neg (Nat.cast_nonneg n), Real.sqrt_eq_rpow]
    have hc : ‖c‖ ≤ max 1 (R/√n) := by
      apply (pi_norm_le_iff_of_nonneg (zero_le_one.trans (le_max_left _ _))).2
      intro i
      induction i using Fin.lastCases with
      | last =>
        simp only [c,Fin.snoc_last,Real.norm_eq_abs,abs_of_nonneg (inv_nonneg.mpr (Nat.cast_nonneg n : (0:ℝ) ≤ n))]
        exact (inv_le_one_of_one_le₀ hn').trans (le_max_left _ _)
      | cast j =>
        have hval : |(if j.val < t then v j.val else a)| ≤ R := by
          split <;> first | exact hv _ j.isLt | exact ha
        simp only [c,Fin.snoc_castSucc,hist,Real.norm_eq_abs,abs_mul,hγ,
          abs_of_nonneg (inv_nonneg.mpr (Real.sqrt_nonneg _))]
        exact ((mul_le_mul_of_nonneg_left hval (inv_nonneg.mpr (Real.sqrt_nonneg _))).trans_eq
          (by rw [div_eq_inv_mul])).trans (le_max_right _ _)
    have he := bound n hn z R hR c hc
    let w' := slopeWeights N u₀ t w a
    let A := readoutGram N w' w y (xs t)
    let G := mixedBodyGram N w' w y (xs t)
    have hread := sp_trial_read (k := k) φ u₀ v t y hn z a
    have hgram : |A+G| ≤ J n z*(1+R)^b := by
      change |(∑ _i : Fin n, _) / (n:ℝ)| ≤ _ at he
      rw [Finset.sum_const,Finset.card_univ,Fintype.card_fin,nsmul_eq_mul,
        mul_div_cancel_left₀ _ (Nat.cast_ne_zero.mpr hn.ne')] at he
      exact (congrArg abs hread).symm.le.trans he
    refine ⟨_,slopeResponse_hasDerivAt N hφ.1 u₀ t y w a,?_⟩
    rw [add_zero,hiddenSlopeTerm_eq N hφ.1]
    change |-η*A + -η*G| ≤ B
    rw [← mul_add,abs_mul,abs_neg]
    exact (mul_le_mul_of_nonneg_left hgram (abs_nonneg η)).trans_eq (mul_assoc _ _ _).symm
  have hcur := hv t (Nat.lt_succ_self t)
  have hi := slope_error_bound (K := 0) hcur hD
  have h0 : F 0 = logits N u t y n z := by
    simp only [F,w,slopeResponse,slopeWeights,Weights.step,frozenRoutine,deriv_const_mul_id,
      deriv_const,mul_zero,zero_mul,sub_zero,logits]
  have h1 : F (v t) = logits N u (t+1) y n z := by
    change F (v t) = ((state N u t z).step N.act N.param u t).f N.act y
    simp only [F,w,slopeResponse,slopeWeights,Weights.step,frozenRoutine,u,u₀,prescribedSlopes,
      deriv_const_mul_id]
  rw [h0,h1,zero_mul,add_zero] at hi
  refine hi.trans ((mul_le_mul_of_nonneg_left (hcur.trans (by linarith : R ≤ 1+R)) hB).trans_eq ?_)
  rw [pow_succ]
  exact mul_assoc _ _ _

/-- Sum the finitely many step envelopes on the requested input panel. -/
private theorem standard_panel_change (φ : ℝ → ℝ) (hφ : Smooth φ) (η : ℝ) (xs : ℕ → Input d)
    (T : ℕ) (s : Finset (Input d)) :
    let N := model (standard (k+1) 1) d φ
    ∃ (G : Statistic k d) (m : ℕ), (∀ n > 0, ∀ z, 0 ≤ G n z) ∧ WidthMoments G ∧
      ∀ (v : ℕ → ℝ) j, 0 < j → j ≤ T → ∀ y ∈ s, ∀ n > 0, ∀ z (R : ℝ), 0 ≤ R →
        (∀ i < j, |v i| ≤ R) →
        |logits N (prescribedSlopes η xs v) j y n z - initialLogit N y n z| ≤ G n z*(1+R)^m := by
  classical
  intro N
  let I := Fin T × ↥s
  choose H b hH hm hb using (fun a : I => standard_increment_envelope (k := k) φ hφ η xs a.1 a.2.val)
  let G (n : ℕ) (z : Draw k d n) := ∑ a, H a n z
  let m := Finset.univ.sup b
  have hG n hn (z : Draw k d n) : 0 ≤ G n z := Finset.sum_nonneg fun a _ => hH a n hn z
  have hmG (S : Finset I) : WidthMoments (fun n z => ∑ a ∈ S, H a n z) := by
    induction S using Finset.induction_on with
    | empty => simpa only [Finset.sum_empty] using (widthMoments_const (k := k) (d := d) 0)
    | insert a S ha ih =>
      simpa only [Finset.sum_insert ha] using widthMoments_add (hm a) ih (hH a)
        (fun n hn z => Finset.sum_nonneg fun j _ => hH j n hn z)
  refine ⟨fun n z => (T:ℝ)*G n z,m,fun n hn z => mul_nonneg (Nat.cast_nonneg _) (hG n hn z),
    widthMoments_const_mul (hmG Finset.univ) (Nat.cast_nonneg T),?_⟩
  intro v j _ hj y hy n hn z R hR hv
  let f (i : ℕ) := logits N (prescribedSlopes η xs v) i y n z
  have hstep (i : ℕ) (hi : i < j) : |f (i+1)-f i| ≤ G n z*(1+R)^m := by
    let a : I := (⟨i,hi.trans_le hj⟩,⟨y,hy⟩)
    refine (hb a v n hn z R hR (fun l hl => hv l (lt_of_lt_of_le hl (Nat.succ_le_of_lt hi)))).trans ?_
    exact mul_le_mul (Finset.single_le_sum (fun a _ => hH a n hn z) (Finset.mem_univ a))
      (pow_le_pow_right₀ (by linarith) (Finset.le_sup (s := Finset.univ) (f := b) (Finset.mem_univ a)))
      (pow_nonneg (by linarith) _) (hG n hn z)
  have htel (i : ℕ) (hi : i ≤ j) : |f i-f 0| ≤ (i:ℝ)*(G n z*(1+R)^m) := by
    induction i with
    | zero => simp
    | succ i ih =>
      have h := abs_sub_le (f (i+1)) (f i) (f 0)
      refine h.trans ((add_le_add (hstep i (Nat.lt_of_succ_le hi)) (ih (Nat.le_of_succ_le hi))).trans_eq ?_)
      rw [Nat.cast_succ,add_mul,one_mul,add_comm]
  exact (htel j le_rfl).trans ((mul_le_mul_of_nonneg_right (Nat.cast_le.mpr hj)
    (mul_nonneg (hG n hn z) (pow_nonneg (by linarith) _))).trans_eq (mul_assoc _ _ _).symm)

/-- A single Gaussian envelope controls the finite trace on every cube of prescribed SGD slopes. -/
private theorem standard_slope_envelope [NeZero d] (c : ℝ) (hc : 1 ≤ c) (φ : ℝ → ℝ)
    (hφ : Smooth φ) (η : ℝ) (xs : ℕ → Input d) (T : ℕ) (ξ : Input d) :
    let N := model (standard (k + 1) c) d φ
    ∃ (H : Statistic k d) (m : ℕ), (∀ n > 0, ∀ z, 1 ≤ H n z) ∧
      (∀ p : ℕ, ∃ B : ℝ, ∀ n > 0, Integrable (fun z => H n z ^ p) (drawLaw k d n) ∧
        (∫ z, H n z ^ p ∂drawLaw k d n) ≤ B) ∧
      ∀ (v : ℕ → ℝ) j, j ≤ T →
        ∀ y ∈ insert ξ (xs '' Set.Iio T), ∀ n > 0, ∀ z (R : ℝ), 0 ≤ R →
          (∀ i < j, |v i| ≤ R) →
          |logits N (prescribedSlopes η xs v) j y n z| ≤ H n z * (1 + R) ^ m := by
  classical
  let C := model (standard (k+1) 1) d φ
  have hi : C.param.InitStable := ((standard_stable_iff (L := k+1) 1).2 le_rfl).1
  have ho : C.param.initCost (Fin.last _) = 1 / 2 := by simp [C, model, AbcParam.initCost, standard]
  let s := insert ξ ((Finset.range T).image xs)
  have hmem {y : Input d} (hy : y ∈ insert ξ (xs '' Set.Iio T)) : y ∈ s := by
    rcases Set.mem_insert_iff.mp hy with rfl | ⟨i, hi, rfl⟩
    · exact Finset.mem_insert_self _ _
    · exact Finset.mem_insert_of_mem (Finset.mem_image_of_mem xs (Finset.mem_range.mpr hi))
  obtain ⟨I, hI, hIm, hinit⟩ := initial_panel_envelope C hφ hi ho s
  have hchange : ∃ (G : Statistic k d) (m : ℕ), (∀ n > 0, ∀ z, 0 ≤ G n z) ∧ WidthMoments G ∧
      ∀ (v : ℕ → ℝ) j, 0 < j → j ≤ T → ∀ y ∈ s, ∀ n > 0, ∀ z (R : ℝ), 0 ≤ R →
        (∀ i < j, |v i| ≤ R) →
        |logits C (prescribedSlopes η xs v) j y n z - initialLogit C y n z| ≤ G n z * (1 + R) ^ m := by
    by_cases hk : k = 0
    · subst k
      exact shallow_panel_change φ hφ η xs T s
    by_cases h : T = 0 ∨ η = 0
    · refine ⟨fun _ _ => 1, 0, fun _ _ _ => zero_le_one,
        fun p => ⟨1, fun n _ => ⟨integrable_const _, by simp⟩⟩, ?_⟩
      intro v j hj hjT y _ n hn z R _ _
      rcases h with hT | hη
      · omega
      · subst η
        have hw (t : ℕ) : state C (prescribedSlopes 0 xs v) t z = initWeights C.param z := by
          induction t with
          | zero => rfl
          | succ t ih =>
            change (state C _ t z).step C.act C.param _ t = _
            rw [ih]
            simp [Weights.step, prescribedSlopes]
        have hzero : logits C (prescribedSlopes 0 xs v) j y n z - initialLogit C y n z = 0 := by
          have hw' := hw
          simp only [C] at hw'
          simpa only [C, hw', neg_zero, zero_mul, zero_add, sub_self, zero_div, Training.gram,
            mul_zero, Finset.sum_const_zero] using standard_logit_change φ 0 xs v j y hn z
        simp only [hzero, abs_zero, pow_zero, mul_one, zero_le_one]
    · exact standard_panel_change φ hφ η xs T s
  obtain ⟨G, m, hG, hGm, hchange⟩ := hchange
  refine ⟨fun n z => I n z + G n z, m, fun n hn z => (hI n hn z).trans
    (le_add_of_nonneg_right (hG n hn z)), widthMoments_add hIm hGm
    (fun n hn z => zero_le_one.trans (hI n hn z)) hG, ?_⟩
  intro v j hj y hy n hn z R hR hv
  let w i := widthScale n (c-1) * v i
  have he : logits (model (standard (k+1) c) d φ) (prescribedSlopes η xs v) j y n z =
      logits C (prescribedSlopes η xs w) j y n z :=
    congrArg (fun a : Weights k d n => a.f φ y) (standard_rate_replay φ η c xs v hn z j)
  rw [he]
  have hpow : 1 ≤ (1 + R) ^ m := one_le_pow₀ (by linarith)
  have hbase := (hinit y (hmem hy) n hn z).trans (le_mul_of_one_le_right
    (zero_le_one.trans (hI n hn z)) hpow)
  have hw (i : ℕ) (hij : i < j) : |w i| ≤ R := by
    have hscale : widthScale n (c-1) ≤ 1 := Real.rpow_le_one_of_one_le_of_nonpos
      (by exact_mod_cast (show 1 ≤ n from hn) : (1 : ℝ) ≤ n) (neg_nonpos.mpr (sub_nonneg.mpr hc))
    rw [show w i = widthScale n (c-1) * v i from rfl, abs_mul,
      abs_of_nonneg (show 0 ≤ widthScale n (c-1) from Real.rpow_nonneg (Nat.cast_nonneg n) _)]
    exact (mul_le_of_le_one_left (abs_nonneg _) hscale).trans (hv i hij)
  rw [add_mul]
  cases j with
  | zero =>
    exact hbase.trans (le_add_of_nonneg_right (mul_nonneg (hG n hn z) (zero_le_one.trans hpow)))
  | succ j =>
    have hd := hchange w (j+1) (Nat.succ_pos j) hj y (hmem hy) n hn z R hR hw
    have ht := abs_add_le (logits C (prescribedSlopes η xs w) (j+1) y n z - initialLogit C y n z)
      (initialLogit C y n z)
    rw [sub_add_cancel] at ht
    exact ht.trans ((add_le_add hd hbase).trans_eq (add_comm _ _))


/-- Substituting a polynomial bound into a slope estimate only changes its coefficient and degree. -/
private theorem one_add_poly_le {x C : ℝ} (hx : 1 ≤ x) (hC : 0 ≤ C) (p m : ℕ) :
    (1 + C * x ^ p) ^ m ≤ (1 + C) ^ m * x ^ (p * m) := by
  have hx₀ : 0 ≤ x := zero_le_one.trans hx
  rw [pow_mul, ← mul_pow]
  exact pow_le_pow_left₀ (by positivity : 0 ≤ 1 + C * x ^ p)
    (by nlinarith [one_le_pow₀ hx (n := p)]) m

/-- Closing polynomial slope feedback on a finite horizon preserves every logit moment. -/
private theorem standard_logit_moments [NeZero d] (c : ℝ) (hc : 1 ≤ c) (φ : ℝ → ℝ)
    (hφ : Smooth φ) (u : Routine d) (hu : PolySlope u) (T : ℕ) (ξ : Input d)
    (hm : ∀ n, AEMeasurable (logits (model (standard (k+1) c) d φ) u T ξ n) (drawLaw k d n))
    (q : ℕ) :
    let s := logits (model (standard (k+1) c) d φ) u T ξ
    ∃ B : ℝ, ∀ᶠ n in atTop, Integrable (fun z => |s n z| ^ q) (drawLaw k d n) ∧
      (∫ z, |s n z| ^ q ∂drawLaw k d n) ≤ B := by
  let N := model (standard (k+1) c) d φ
  obtain ⟨H, m, hH, hMom, hEval⟩ := standard_slope_envelope (k := k) c hc φ hφ u.η u.sample T ξ
  let P (j : ℕ) (C : ℝ) (p : ℕ) := ∀ n > 0, ∀ z, ∀ i < j,
    |predictionGradient N u i n z| ≤ C * H n z ^ p
  have hlog {j C p} (hj : j ≤ T) (hC : 0 ≤ C) (hP : P j C p)
      {y} (hy : y ∈ insert ξ (u.sample '' Set.Iio T)) (n : ℕ) (hn : 0 < n) (z : Draw k d n) :
      |logits N u j y n z| ≤ (1 + C) ^ m * H n z ^ (p * m + 1) := by
    have hx := hH n hn z
    have hx₀ := zero_le_one.trans hx
    let v i := predictionGradient N u i n z
    have he := congrArg (fun w : Weights k d n => w.f φ y) (replay_slopes N u z j)
    calc
      _ = |logits N (prescribedSlopes u.η u.sample v) j y n z| := congrArg abs he.symm
      _ ≤ H n z * (1 + C * H n z ^ p) ^ m :=
        hEval v j hj y hy n hn z _ (by positivity) (hP n hn z)
      _ ≤ H n z * ((1 + C) ^ m * H n z ^ (p * m)) :=
        mul_le_mul_of_nonneg_left (one_add_poly_le hx hC p m) hx₀
      _ = _ := by
        rw [pow_succ]
        ring
  have hprefix (j : ℕ) (hj : j ≤ T) : ∃ (C : ℝ) (p : ℕ), 0 ≤ C ∧ P j C p := by
    induction j with
    | zero => exact ⟨0, 0, le_rfl, fun _ _ _ i hi => (Nat.not_lt_zero i hi).elim⟩
    | succ j ih =>
      have hj' := Nat.lt_of_succ_le hj
      obtain ⟨C, p, hC, hP⟩ := ih hj'.le
      obtain ⟨D, r, hD⟩ := hu j
      let A := (1 + C) ^ m
      let b := p * m + 1
      let E := |D| * (1 + A) ^ r
      have hA : 0 ≤ A := by
        dsimp [A]
        positivity
      have hE : 0 ≤ E := by
        dsimp [E]
        positivity
      refine ⟨max C E, max p (b * r), hC.trans (le_max_left _ _), ?_⟩
      intro n hn z i hi
      have hx := hH n hn z
      have hx₀ := zero_le_one.trans hx
      rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ hi) with hij | hij
      · exact (hP n hn z i hij).trans (mul_le_mul (le_max_left _ _)
          (pow_le_pow_right₀ hx (le_max_left _ _)) (pow_nonneg hx₀ _) (hC.trans (le_max_left _ _)))
      · subst i
        have hy : u.sample j ∈ insert ξ (u.sample '' Set.Iio T) :=
          Set.mem_insert_of_mem _ ⟨j, hj', rfl⟩
        let f := logits N u j (u.sample j) n z
        have hf : |f| ≤ A * H n z ^ b := hlog hj'.le hC hP hy n hn z
        calc
          _ ≤ D * (1 + |f|) ^ r := hD f
          _ ≤ |D| * (1 + A * H n z ^ b) ^ r := by
            refine mul_le_mul (le_abs_self D) ?_ (by positivity) (abs_nonneg D)
            exact pow_le_pow_left₀ (by positivity) (by linarith only [hf]) r
          _ ≤ |D| * ((1 + A) ^ r * H n z ^ (b*r)) :=
            mul_le_mul_of_nonneg_left (one_add_poly_le hx hA b r) (abs_nonneg _)
          _ = E * H n z ^ (b*r) := (mul_assoc _ _ _).symm
          _ ≤ _ := mul_le_mul (le_max_right _ _) (pow_le_pow_right₀ hx (le_max_right _ _))
            (pow_nonneg hx₀ _) (hE.trans (le_max_right _ _))
  obtain ⟨C, p, hC, hP⟩ := hprefix T le_rfl
  let A := (1 + C) ^ m
  let b := p * m + 1
  have hA : 0 ≤ A := by
    dsimp [A]
    positivity
  obtain ⟨B, hB⟩ := hMom (b*q)
  refine ⟨A ^ q * B, ?_⟩
  filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
  have hdom (z : Draw k d n) : |logits N u T ξ n z| ^ q ≤ A ^ q * H n z ^ (b*q) := by
    rw [pow_mul, ← mul_pow]
    exact pow_le_pow_left₀ (abs_nonneg _) (hlog le_rfl hC hP (Set.mem_insert _ _) n hn z) q
  have hmajor := (hB n hn).1.const_mul (A ^ q)
  have hint := hmajor.mono' ((hm n).abs.pow_const q).aestronglyMeasurable
    (ae_of_all _ fun z => by simpa only [Real.norm_eq_abs, abs_pow, abs_abs] using hdom z)
  refine ⟨hint, (integral_mono hint hmajor hdom).trans ?_⟩
  rw [integral_const_mul]
  exact mul_le_mul_of_nonneg_left (hB n hn).2 (pow_nonneg hA q)

/-- SP logit squares have convergent expectations for polynomially bounded slopes [TP4:895–898]. -/
theorem standard_poly_moments (k d : ℕ) [NeZero d] (c : ℝ) (hc : 1 ≤ c) (φ : ℝ → ℝ)
    (hφ : Smooth φ) (u : Routine d) (hu : PolySlope u) (t : ℕ) (ξ : Input d) :
    FiniteSecondLimit (logits (model (standard (k + 1) c) d φ) u t ξ) := by
  let N := model (standard (k+1) c) d φ
  have hp := (standard_stable_iff (L := k+1) c).2 hc
  obtain ⟨_, law, hpanel⟩ := positive_r_kernel N hφ hp (standard_positive_rate hp).2
  let last (v : Fin (t+1) → Fin 1 → ℝ) := v (Fin.last t) 0
  have hlast : Continuous last := (continuous_apply (0 : Fin 1)).comp (continuous_apply (Fin.last t))
  have h := (hpanel u t 1 (fun _ => ξ)).continuous_comp hlast
  obtain ⟨_, h₂⟩ := standard_logit_moments c hc φ hφ u hu t ξ h.forall_aemeasurable 2
  obtain ⟨B, h₄⟩ := standard_logit_moments c hc φ hφ u hu t ξ h.forall_aemeasurable 4
  have hfour (x : ℝ) : |x| ^ 4 = x ^ 4 := (show Even (4 : ℕ) from ⟨2, rfl⟩).pow_abs x
  exact secondLimit_of_fourth h (h₂.mono fun _ hn => by simpa only [sq_abs] using hn.1)
    (C := B) (by simpa only [hfour] using h₄)

open private featureCov_diag_pos from TensorEngine.Proofs.TP4Class.Analytic.Stability
open private gaussianPair_diag_pos from TensorEngine.Proofs.TP4Class.Analytic.Witnesses

/-- On the GP face an active readout gives positive variance and a positive tangent at input one. -/
private theorem critical_panel [NeZero d] (N : Network k d) (hφ : Smooth N.act)
    (hne : (∃ x, N.act x ≠ 0) ∧ ∃ x, deriv N.act x ≠ 0) (hp : N.param.Pseudostable)
    (hr : 0 < N.param.r) (hb : N.param.initCost (Fin.last _) = 1 / 2)
    (hstep : N.param.stepCost (Fin.last _) = 1) :
    ∃ (law : ProbabilityMeasure (Input d → ℝ)) (q : NNReal), q ≠ 0 ∧
      (law : Measure (Input d → ℝ)).map (fun g => g 1) = gaussianReal 0 q ∧
      0 < tangentKernel N 1 1 ∧ GaussianInitialization N law ∧
      PanelDynamics N (tangentKernel N) law := by
  obtain ⟨law, hi, hgauss⟩ := initial_law N hφ hp.1
  obtain ⟨_, _, hdpl⟩ := hφ.2 (deriv N.act) (by simp)
  have hcov (j : ℕ) := featureCov_diag_pos hφ hne.1 (1 : Input d) one_ne_zero j
  refine ⟨law, _, (Real.toNNReal_pos.2 (hcov (k+1))).ne', ?_, ?_, hgauss,
    dynamics_of_residual N hi (positive_r_residual N hφ hp hr)⟩
  · have h := hgauss 1 (fun _ => (1 : Input d)) (fun _ => 1)
    simp only [if_pos hb, Fin.sum_univ_one, one_mul, mul_one] at h
    exact h
  · rw [tangentKernel, if_pos hstep]
    refine add_pos_of_pos_of_nonneg (hcov (k+1)) (Finset.sum_nonneg fun l _ => ?_)
    split
    · refine mul_nonneg (hcov l.val).le (Finset.prod_nonneg fun j _ => ?_)
      split
      · exact (gaussianPair_diag_pos hdpl (hcov j.val) hne.2).le
      · exact zero_le_one
    · exact le_rfl

/-- A tent localizes the initial logit to a band where the eventual loss slope will be constant. -/
private def logitTent (j : ℕ) (x : ℝ) : ℝ := max 0 (1 - |x - 4 * (j : ℝ)|)

/-- A fixed critical-rate probe can make the clipped square arbitrarily large on each fixed band. -/
private theorem critical_probe_band {N : Network k d} {law : ProbabilityMeasure (Input d → ℝ)}
    {q : NNReal} (hq : q ≠ 0)
    (hG : (law : Measure (Input d → ℝ)).map (fun g => g 1) = gaussianReal 0 q)
    (hK : 0 < tangentKernel N 1 1) (hdyn : PanelDynamics N (tangentKernel N) law) (j : ℕ) :
    ∃ a R : ℝ, 0 < a ∧ 0 < R ∧ ∀ᶠ n in atTop,
      (j : ℝ) < ∫ z, logitTent j (initialLogit N 1 n z) ^ 2 *
        min ((logits N (probe 1 a) 1 1 n z) ^ 2) R ∂drawLaw k d n := by
  let w := logitTent j
  have hw : Continuous w := by
    exact continuous_const.max (continuous_const.sub ((continuous_id.sub continuous_const).abs))
  have hw' (x : ℝ) : 0 ≤ w x ∧ w x ≤ 1 :=
    ⟨le_max_left _ _, max_le zero_le_one (by linarith [abs_nonneg (x - 4 * (j : ℝ))])⟩
  let mass := ∫ g : Input d → ℝ, w (g 1) ^ 2 ∂law
  have hmass : 0 < mass := by
    dsimp [mass]
    have hint : ∫ x, w x ^ 2 ∂(Measure.map (fun g : Input d → ℝ => g 1) (law : Measure _)) =
        ∫ g : Input d → ℝ, w (g 1) ^ 2 ∂(law : Measure _) :=
      integral_map (φ := fun g : Input d → ℝ => g 1) (f := fun x => w x ^ 2)
        (measurable_pi_apply (1 : Input d)).aemeasurable (hw.pow 2).aestronglyMeasurable
    rw [← hint, hG]
    refine Limits.gaussAvg_sq_pos hw (C := 1) (p := 0) ?_ ?_ hq
    · intro x
      rw [abs_of_nonneg (hw' x).1, pow_zero, one_mul]
      linarith [(hw' x).2]
    · exact ⟨4 * (j : ℝ), by simp [w, logitTent]⟩
  let R := ((j : ℝ) + 1) / mass
  have hR : 0 < R := by
    dsimp [R]
    positivity
  let a := (4 * (j : ℝ) + 2 + R) / tangentKernel N 1 1
  have ha : 0 < a := by
    dsimp [a]
    positivity
  have haK : a * tangentKernel N 1 1 = 4 * (j : ℝ) + 2 + R := div_mul_cancel₀ _ hK.ne'
  let F (v : Fin 2 → Fin 1 → ℝ) := w (v 0 0) ^ 2 * min (v 1 0 ^ 2) R
  have hF : Continuous F := by
    dsimp [F]
    fun_prop
  have hFb (v : Fin 2 → Fin 1 → ℝ) : ‖F v‖ ≤ R := by
    have hmin := le_min (sq_nonneg (v 1 0)) hR.le
    rw [Real.norm_eq_abs, abs_of_nonneg (mul_nonneg (sq_nonneg _) hmin : 0 ≤ F v)]
    exact (mul_le_mul_of_nonneg_right (pow_le_one₀ (n := 2) (hw' (v 0 0)).1 (hw' (v 0 0)).2) hmin).trans
      (by simpa only [one_mul] using min_le_right (v 1 0 ^ 2) R)
  let test := BoundedContinuousFunction.ofNormedAddCommGroup F hF R hFb
  have h := hdyn (probe 1 a) 1 1 (fun _ => 1)
  have hlim := ((tendstoInDistribution_iff_forall_integral_rclike_tendsto ℝ
    h.forall_aemeasurable h.aemeasurable_limit).1 h) test
  have he (x : ℝ) : w x ^ 2 * min ((x - a * tangentKernel N 1 1) ^ 2) R = w x ^ 2 * R := by
    by_cases hz : w x = 0
    · simp [hz]
    · have hwpos := lt_of_le_of_ne (hw' x).1 (Ne.symm hz)
      have hx : |x - 4 * (j : ℝ)| < 1 := by
        change 0 < max 0 (1 - |x - 4 * (j : ℝ)|) at hwpos
        exact sub_pos.mp ((lt_max_iff.mp hwpos).resolve_left (lt_irrefl _))
      rw [haK, min_eq_right]
      have hb := (abs_lt.mp hx).2
      nlinarith [sq_nonneg (x - (4 * (j : ℝ) + 2 + R) + 1), hR.le]
  have hval : (∫ g, test (fun (t : Fin 2) (_ : Fin 1) => kernelPath (tangentKernel N)
      (probe 1 a) g t.val 1) ∂law) = (j : ℝ) + 1 := by
    change (∫ g : Input d → ℝ, w (g 1) ^ 2 *
      min ((g 1 - a * tangentKernel N 1 1 * deriv id (g 1)) ^ 2) R ∂law) = _
    simp only [deriv_id, one_mul, mul_one, he, integral_mul_const]
    exact mul_div_cancel₀ _ hmass.ne'
  rw [hval] at hlim
  exact ⟨a, R, ha, hR, hlim.eventually (lt_mem_nhds (lt_add_one _))⟩

/-- Integrate disjoint plateaus to prescribe a bounded continuous derivative on all the bands. -/
private theorem band_loss (b : ℕ → ℝ) (hb : ∀ j, 0 ≤ b j ∧ b j ≤ (1 / 2 : ℝ) ^ j) :
    ∃ L : ℝ → ℝ, Differentiable ℝ L ∧ Continuous (deriv L) ∧ (∀ x, |deriv L x| ≤ 1) ∧
      ∀ (j : ℕ) x, |x - 4 * (j : ℝ)| ≤ 1 → deriv L x = b j := by
  let bump (j : ℕ) (x : ℝ) := max 0 (min 1 (2 - |x - 4 * (j : ℝ)|))
  have hbump (j : ℕ) (x : ℝ) : 0 ≤ bump j x ∧ bump j x ≤ 1 :=
    ⟨le_max_left _ _, max_le zero_le_one (min_le_left _ _)⟩
  let S (x : ℝ) := ∑' j, b j * bump j x
  have hS : Continuous S := by
    refine continuous_tsum (fun j => ?_) summable_geometric_two fun j x => ?_
    · dsimp [bump]
      fun_prop
    · rw [Real.norm_eq_abs, abs_of_nonneg (mul_nonneg (hb j).1 (hbump j x).1)]
      exact (mul_le_of_le_one_right (hb j).1 (hbump j x).2).trans (hb j).2
  let D (x : ℝ) := min 1 (max 0 (S x))
  have hD : Continuous D := continuous_const.min (continuous_const.max hS)
  let L (x : ℝ) := ∫ y in (0 : ℝ)..x, D y
  have hL (x : ℝ) : HasDerivAt L (D x) x := (hD.integral_hasStrictDerivAt 0 x).hasDerivAt
  have hdL : deriv L = D := funext fun x => (hL x).deriv
  refine ⟨L, fun x => (hL x).differentiableAt, by simpa only [hdL] using hD, ?_, ?_⟩
  · intro x
    rw [hdL, abs_of_nonneg (le_min zero_le_one (le_max_left _ _) : 0 ≤ D x)]
    exact min_le_left _ _
  · intro j x hx
    have hon : bump j x = 1 := by
      dsimp [bump]
      rw [min_eq_left (by linarith), max_eq_right zero_le_one]
    have hoff (i : ℕ) (hi : i ≠ j) : bump i x = 0 := by
      have hsep : 2 ≤ |x - 4 * (i : ℝ)| := by
        rcases lt_or_gt_of_ne hi with hij | hji
        · have h : (i : ℝ) + 1 ≤ j := by exact_mod_cast Nat.succ_le_of_lt hij
          linarith [(abs_le.mp hx).1, le_abs_self (x - 4 * (i : ℝ))]
        · have h : (j : ℝ) + 1 ≤ i := by exact_mod_cast Nat.succ_le_of_lt hji
          linarith [(abs_le.mp hx).2, neg_le_abs (x - 4 * (i : ℝ))]
      exact max_eq_left ((min_le_right _ _).trans (sub_nonpos.mpr hsep))
    have he : S x = b j := by
      dsimp [S]
      rw [tsum_eq_single j (fun i hi => by rw [hoff i hi, mul_zero]), hon, mul_one]
    have hb1 := (hb j).2.trans (pow_le_one₀ (by norm_num : (0 : ℝ) ≤ 1/2) (by norm_num) : (1/2 : ℝ)^j ≤ 1)
    rw [hdL]
    exact (show min 1 (max 0 (S x)) = b j by rw [he, max_eq_right (hb j).1, min_eq_right hb1])

/-- Matching the scalar rate times slope matches all three blocks of the executed first step. -/
private theorem standard_step_match (k : ℕ) (φ : ℝ → ℝ) (u : Routine d)
    (hη : u.η = 1) (hx : u.sample 0 = 1) (c a : ℝ) {n : ℕ} (hn : 0 < n) (z : Draw k d n)
    (hs : deriv (u.loss 0) (initialLogit (model (standard (k+1) 1) d φ) 1 n z) =
      a * widthScale n (1 - c)) :
    logits (model (standard (k+1) c) d φ) u 1 1 n z =
      logits (model (standard (k+1) 1) d φ) (probe 1 a) 1 1 n z := by
  let w := initWeights (standard (k+1) 1) z
  change deriv (u.loss 0) (w.f φ 1) = _ at hs
  have hr : widthScale n c * (a * widthScale n (1-c)) = a * widthScale n 1 := by
    rw [mul_left_comm (widthScale n c) a, ← widthScale_add hn, show c + (1 - c) = 1 by ring]
  have hcost (e : ℝ) (i : Fin ((k+1)+1)) : (standard (k+1) e).stepCost i = e := by
    simp [standard, AbcParam.stepCost]
  change ((w.step φ (standard (k+1) c) u 0).f φ 1) =
    ((w.step φ (standard (k+1) 1) (probe 1 a) 0).f φ 1)
  have he : w.step φ (standard (k+1) c) u 0 = w.step φ (standard (k+1) 1) (probe 1 a) 0 := by
    simp [Weights.step, hη, hx, probe, hcost, hs, hr]
  rw [he]

/-- A bounded-slope single-step loss already detects every supercritical SP rate [TP4:895–898]. -/
theorem standard_fast_witness (k d : ℕ) [NeZero d] (c : ℝ) (hc : c < 1) :
    ∀ᶠ φ in paperActivations, ∃ (u : Routine d) (ξ : Input d), 0 < u.η ∧ ξ ≠ 0 ∧
      (∀ t z, |deriv (u.loss t) z| ≤ 1) ∧ ¬ FiniteSecondLimit (logits (model (standard (k + 1) c) d φ) u 1 ξ) := by
  classical
  filter_upwards [smooth_paper, activation_witnesses] with φ hφ hne
  let N := model (standard (k+1) 1) d φ
  have hp := (standard_stable_iff (L := k + 1) 1).2 le_rfl
  obtain ⟨law, q, hq, hG, hK, _, hdyn⟩ := critical_panel N hφ hne hp (standard_positive_rate hp).2
    (by simp [N, model, AbcParam.initCost, standard]) (by simp [N, model, AbcParam.stepCost, standard])
  choose a R ha hR hband using critical_probe_band (N := N) hq hG hK hdyn
  -- Fix each critical multiplier first, then select a width where its matching slope is small.
  have hwidth (j : ℕ) : ∃ n : ℕ, j < n ∧
      a j * widthScale n (1-c) ≤ (1/2 : ℝ) ^ j ∧
      (j : ℝ) < ∫ z, logitTent j (initialLogit N 1 n z) ^ 2 *
        min ((logits N (probe 1 (a j)) 1 1 n z) ^ 2) (R j) ∂drawLaw k d n := by
    have hz : Tendsto (fun n => a j * widthScale n (1-c)) atTop (𝓝 0) := by
      simpa only [mul_zero] using (widthScale_tendsto (sub_pos.mpr hc)).const_mul (a j)
    have hsmall := hz.eventually (gt_mem_nhds (by positivity : 0 < (1/2 : ℝ)^j))
    exact ((eventually_gt_atTop j).and ((hsmall.mono fun _ h => h.le).and (hband j))).exists
  choose n hn hsize hband' using hwidth
  let b (j : ℕ) := a j * widthScale (n j) (1-c)
  have hb (j : ℕ) : 0 ≤ b j ∧ b j ≤ (1/2 : ℝ)^j :=
    ⟨mul_nonneg (ha j).le (Real.rpow_nonneg (Nat.cast_nonneg _) _), hsize j⟩
  obtain ⟨L, hL, hdL, hbound, hplateau⟩ := band_loss b hb
  let u : Routine d := ⟨1, fun _ => 1, fun _ => L, fun _ => hL, fun _ => hdL⟩
  refine ⟨u, 1, zero_lt_one, one_ne_zero, fun _ => hbound, ?_⟩
  rintro ⟨hint, A, hlim⟩
  let s := logits (model (standard (k+1) c) d φ) u 1 1
  obtain ⟨M, hM⟩ := eventually_atTop.1 (hint.and (hlim.eventually (gt_mem_nhds (lt_add_one A))))
  obtain ⟨j, hj⟩ := exists_nat_gt (max (M : ℝ) (A + 1))
  have hMj : M ≤ j := by exact_mod_cast ((le_max_left _ _).trans hj.le : (M : ℝ) ≤ j)
  obtain ⟨hi, hsmall⟩ := hM (n j) (hMj.trans (hn j).le)
  let Y (z : Draw k d (n j)) := logitTent j (initialLogit N 1 (n j) z) ^ 2 *
    min ((logits N (probe 1 (a j)) 1 1 (n j) z) ^ 2) (R j)
  have hbig : (j : ℝ) < ∫ z, Y z ∂drawLaw k d (n j) := hband' j
  have hY : Integrable Y (drawLaw k d (n j)) := by
    by_contra h
    rw [integral_undef h] at hbig
    exact (not_lt_of_ge (Nat.cast_nonneg j)) hbig
  have hle (z : Draw k d (n j)) : Y z ≤ s (n j) z ^ 2 := by
    let x := initialLogit N 1 (n j) z
    by_cases h : |x - 4 * (j : ℝ)| ≤ 1
    · have he := standard_step_match k φ u rfl rfl c (a j) (Nat.zero_lt_of_lt (hn j)) z (hplateau j x h)
      have hw : 0 ≤ logitTent j x ∧ logitTent j x ≤ 1 :=
        ⟨le_max_left _ _, max_le zero_le_one (by linarith [abs_nonneg (x - 4 * (j : ℝ))])⟩
      change logitTent j x ^ 2 * min _ _ ≤ _
      rw [show s (n j) z = _ from he]
      calc
        _ ≤ 1 * min _ (R j) := mul_le_mul_of_nonneg_right
          (pow_le_one₀ hw.1 hw.2) (le_min (sq_nonneg _) (hR j).le)
        _ ≤ _ := by
          rw [one_mul]
          exact min_le_left _ _
    · have hw : logitTent j x = 0 := max_eq_left (sub_nonpos.mpr (le_of_not_ge h))
      change logitTent j x ^ 2 * _ ≤ _
      simpa only [hw, zero_pow (by norm_num : 2 ≠ 0), zero_mul] using sq_nonneg (s (n j) z)
  have hlarge := hbig.trans_le (integral_mono hY hi hle)
  exact (not_lt_of_ge ((le_max_right _ _).trans hj.le)) (hlarge.trans hsmall)

/-- Above the critical SP learning-rate exponent every tangent block vanishes. -/
private theorem standard_slow_kernel (k d : ℕ) {c : ℝ} (hc : 1 < c) (φ : ℝ → ℝ) :
    tangentKernel (model (standard (k + 1) c) d φ) = 0 := by
  let N := model (standard (k + 1) c) d φ
  have hb : N.param.initCost (Fin.last _) = 1 / 2 := by simp [N, model, AbcParam.initCost, standard]
  have hs : N.param.stepCost (Fin.last _) = c := by simp [N, model, AbcParam.stepCost, standard]
  have hr : 1 / 2 < N.param.r := by
    change 1 / 2 < (standard (k + 1) c).r
    rw [standard_rate, min_eq_left (show (1 / 2 : ℝ) ≤ c by linarith)]
    split <;> linarith
  have hbody (l : Layer k) : N.param.initCost (Fin.last _) + N.param.layerR l ≠ 1 := by
    have hl : N.param.r ≤ N.param.layerR l := Finset.inf'_le _ (Finset.mem_univ l)
    linarith
  change tangentKernel N = 0
  funext ξ ζ
  simp [tangentKernel, hs, hc.ne', hbody]

/-- SP at or below the critical learning rate follows its tangent kernel [TP4:895–898]. -/
theorem standard_parametrization (k d : ℕ) [NeZero d] (c : ℝ) :
    ∀ᶠ φ in paperActivations, let N := model (standard (k + 1) c) d φ
      ((∀ u t ξ, FiniteSecondLimit (logits N u t ξ)) → 1 ≤ c) ∧
      ((∀ u, PolySlope u → ∀ t ξ, FiniteSecondLimit (logits N u t ξ)) ↔ 1 ≤ c) ∧
      (1 ≤ c → PositiveKernel (tangentKernel N) ∧ KernelDynamics N (tangentKernel N) ∧
        (c = 1 → 0 < tangentKernel N 1 1) ∧ (1 < c → tangentKernel N = 0) ∧
        ∀ (kind : Feature) (u : Routine d) t l ξ (ε : ℝ), 0 < ε →
          Tendsto (fun n => drawLaw k d n {z | ε ≤ Soundness.rms (change N kind u t l ξ z)})
            atTop (𝓝 0)) := by
  by_cases hc : 1 ≤ c
  · filter_upwards [smooth_paper, activation_witnesses] with φ hφ hne
    have hp := (standard_stable_iff (L := k + 1) c).2 hc
    have hr := (standard_positive_rate hp).2
    obtain ⟨hK, hdyn⟩ := positive_r_kernel (model (standard (k + 1) c) d φ) hφ hp hr
    refine ⟨fun _ => hc, ⟨fun _ => hc, fun _ => standard_poly_moments k d c hc φ hφ⟩,
      fun _ => ⟨hK, hdyn, ?_, fun hs => standard_slow_kernel k d hs φ,
        (positive_r_no_learning _ hφ hp hr).1⟩⟩
    rintro rfl
    obtain ⟨_, _, _, _, hpos, _⟩ := critical_panel (model (standard (k + 1) 1) d φ) hφ hne hp hr
      (by simp [model, AbcParam.initCost, standard]) (by simp [model, AbcParam.stepCost, standard])
    exact hpos
  · filter_upwards [standard_fast_witness k d c (lt_of_not_ge hc)] with φ h
    obtain ⟨u, ξ, _, _, hb, bad⟩ := h
    have hu : PolySlope u := fun t => ⟨1, 0, fun z => by simpa using hb t z⟩
    exact ⟨fun H => (bad (H u 1 ξ)).elim,
      ⟨fun H => (bad (H u hu 1 ξ)).elim, fun h' => (hc h').elim⟩, fun h' => (hc h').elim⟩

/-- NTP has a nonzero tangent kernel and a Gaussian initial law on all finite panels [MP:384–409, 725–736]. -/
theorem ntp_kernel (k d : ℕ) [NeZero d] :
    ∀ᶠ φ in paperActivations, let N := model (ntp (k + 1)) d φ
      PositiveKernel (tangentKernel N) ∧ 0 < tangentKernel N 1 1 ∧
      ∃ (law : ProbabilityMeasure (Input d → ℝ)) (q : NNReal), q ≠ 0 ∧
        (law : Measure (Input d → ℝ)).map (fun g => g 1) = gaussianReal 0 q ∧
        GaussianInitialization N law ∧ PanelDynamics N (tangentKernel N) law := by
  have ht : (1 / 2 : ℝ) ∈ Set.Icc (0 : ℝ) (1 / 2) := ⟨by norm_num, le_rfl⟩
  obtain ⟨hu, hr⟩ := uniform_spec (L := k + 1) ht
  rw [uniform_half] at hu hr
  have hcost := uniform_readout_costs hu
  filter_upwards [smooth_paper, activation_witnesses] with φ hφ hne
  let N := model (ntp (k + 1)) d φ
  have hp : 0 < N.param.r := by
    change 0 < (ntp (k + 1)).r
    linarith only [hr]
  have hb : N.param.initCost (Fin.last _) = 1 / 2 := by
    change (ntp (k + 1)).initCost (Fin.last _) = 1 / 2
    linarith only [hcost.2.1, hr]
  obtain ⟨law, q, hq, hG, hK, hi, hdyn⟩ := critical_panel N hφ hne hu.1 hp hb hcost.1
  exact ⟨tangent_positive N hφ, hK, law, q, hq, hG, hi, hdyn⟩

end TensorEngine.TP4Class.Analytic
