import TensorEngine.Proofs.ParamControlled.ExternalOsc
import TensorEngine.Proofs.ParamControlled.OffRank

open Filter MeasureTheory ProbabilityTheory Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open Rate NonSmooth

variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]
  {M l k : ℕ} {I : (ℕ → ℝ≥0∞) → Prop}

variable (d : TestData Ω k l)

private lemma readExt_diff_le (f : (Fin l → ℝ) → (Fin k → ℝ) → ℝ)
    {r : ℝ} {U : (Fin k → ℝ) → ℝ}
    (hU : ∀ θ u, ‖θ - d.center‖ < r → |f θ u - f d.center u| ≤ U u)
    (n : ℕ) (ω : Ω) (hn : ‖d.Θ n ω - d.center‖ < r) :
    |d.readExt f n ω - d.read (f d.center) n ω| ≤ d.read U n ω := by
  have hn' : (0 : ℝ) ≤ n := Nat.cast_nonneg n
  unfold TestData.readExt TestData.read
  rw [← sub_div, abs_div, abs_of_nonneg hn', ← Finset.sum_sub_distrib]
  exact div_le_div_of_nonneg_right ((Finset.abs_sum_le_sum_abs _ _).trans
    (Finset.sum_le_sum fun i _ => hU _ _ hn)) hn'

/-- Transfer via a countable family of envelopes, for either a rate ideal or pathwise convergence. -/
lemma transfer_test_envelopes (hI : RateIdeal I 2)
    (f : (Fin l → ℝ) → (Fin k → ℝ) → ℝ)
    (hF : Measurable (f d.center) ∧ RegAt (f d.center) d.limit)
    (hE : ∀ η > 0, ∃ r > 0, ∃ U : (Fin k → ℝ) → ℝ, Measurable U ∧ RegAt U d.limit ∧
      (∫ ξ, U (d.limit ξ) ∂(stdPi k)) < η ∧
      ∀ θ u, ‖θ - d.center‖ < r → |f θ u - f d.center u| ≤ U u) :
    ((∀ h, Measurable h → RegAt h d.limit → CvI I (fun _ => P) (d.read h)
        (∫ ξ, h (d.limit ξ) ∂(stdPi k))) →
      ParamCvI I P d.Θ d.center → CvI I (fun _ => P) (d.readExt f)
        (∫ ξ, f d.center (d.limit ξ) ∂(stdPi k))) ∧
    ((∀ h, Measurable h → RegAt h d.limit → ConvergesAS P (d.read h)
        (∫ ξ, h (d.limit ξ) ∂(stdPi k))) →
      ConvergesAS P d.Θ d.center → ConvergesAS P (d.readExt f)
        (∫ ξ, f d.center (d.limit ξ) ∂(stdPi k))) := by
  have hbound {ε r : ℝ} {U : (Fin k → ℝ) → ℝ}
      (hUE : (∫ ξ, U (d.limit ξ) ∂(stdPi k)) < ε/4)
      (hU : ∀ θ u, ‖θ - d.center‖ < r → |f θ u - f d.center u| ≤ U u)
      {n : ℕ} {ω : Ω} (hθ : ‖d.Θ n ω - d.center‖ < r)
      (hf : |d.read (f d.center) n ω - ∫ ξ, f d.center (d.limit ξ) ∂(stdPi k)| < ε/2)
      (hU' : |d.read U n ω - ∫ ξ, U (d.limit ξ) ∂(stdPi k)| < ε/4) :
      |d.readExt f n ω - ∫ ξ, f d.center (d.limit ξ) ∂(stdPi k)| < ε := by
    have hdiff := readExt_diff_le d f hU n ω hθ
    have htri := abs_sub_le (d.readExt f n ω) (d.read (f d.center) n ω)
      (∫ ξ, f d.center (d.limit ξ) ∂(stdPi k))
    linarith [(abs_lt.mp hU').2]
  constructor
  · intro hbase hθ ε hε
    obtain ⟨r, hr, U, hUm, hUr, hUE, hU⟩ := hE (ε/4) (by positivity)
    have h1 := hbase _ hF.1 hF.2 (ε/2) (by positivity)
    have h2 := hbase U hUm hUr (ε/4) (by positivity)
    refine hI.mono (fun n => ?_) (hI.add (hI.add (hθ r hr) h1) h2)
    refine (measure_mono (t := ({ω | r ≤ ‖d.Θ n ω - d.center‖} ∪ {ω | ε/2 ≤
      |d.read (f d.center) n ω - ∫ ξ, f d.center (d.limit ξ) ∂(stdPi k)|}) ∪
      {ω | ε/4 ≤ |d.read U n ω - ∫ ξ, U (d.limit ξ) ∂(stdPi k)|}) ?_).trans
      ((measure_union_le _ _).trans (add_le_add (measure_union_le _ _) le_rfl))
    intro ω hω
    by_contra hh
    have hn := not_or.mp hh
    have hn' := not_or.mp hn.1
    exact (not_le_of_gt (hbound hUE hU (lt_of_not_ge hn'.1) (lt_of_not_ge hn'.2) (lt_of_not_ge hn.2))) hω
  · intro hbase hθ
    have hEv (j : ℕ) : ∀ᵐ ω ∂P, ∀ᶠ n in atTop,
        |d.readExt f n ω - (∫ ξ, f d.center (d.limit ξ) ∂(stdPi k))| < 1 / ((j : ℝ)+1) := by
      let ε : ℝ := 1 / ((j : ℝ)+1)
      have hε : 0 < ε := by positivity
      obtain ⟨r, hr, U, hUm, hUr, hUE, hU⟩ := hE (ε/4) (by positivity)
      filter_upwards [hθ, hbase _ hF.1 hF.2, hbase U hUm hUr] with ω ht hf hU'
      have h1 := Metric.tendsto_nhds.1 ht r hr
      have h2 := Metric.tendsto_nhds.1 hf (ε/2) (by positivity)
      have h3 := Metric.tendsto_nhds.1 hU' (ε/4) (by positivity)
      filter_upwards [h1, h2, h3] with n hn1 hn2 hn3
      exact hbound hUE hU (by simpa only [dist_eq_norm] using hn1)
        (by simpa only [Real.dist_eq] using hn2) (by simpa only [Real.dist_eq] using hn3)
    filter_upwards [ae_all_iff.2 hEv] with ω hω
    apply Metric.tendsto_nhds.2
    intro ε hε
    obtain ⟨k, hk⟩ := exists_nat_one_div_lt hε
    filter_upwards [hω k] with n hn
    simpa only [Real.dist_eq] using hn.trans hk

lemma ext_envelopes (f : (Fin l → ℝ) → (Fin k → ℝ) → ℝ)
    (hMom : ∀ q : ℕ, Integrable (fun ξ => (1 + ‖d.limit ξ‖)^q) (stdPi k))
    (hf : (ParamControl f d.center ∧ Measurable (f d.center) ∧ RegAt (f d.center) d.limit) ∨
      LocalRegAt f d.center d.limit) :
    (Measurable (f d.center) ∧ RegAt (f d.center) d.limit) ∧
    (∀ η > 0, ∃ r > 0, ∃ U : (Fin k → ℝ) → ℝ, Measurable U ∧ RegAt U d.limit ∧
      (∫ ξ, U (d.limit ξ) ∂(stdPi k)) < η ∧
      ∀ θ u, ‖θ - d.center‖ < r → |f θ u - f d.center u| ≤ U u) := by
  rcases hf with ⟨⟨g, C, q, hg0, hg, hC, hdom⟩, hF⟩ | hF
  · refine ⟨hF, fun η hη => ?_⟩
    let B := ∫ ξ, (1 + ‖d.limit ξ‖)^q ∂(stdPi k)
    have hB : 0 ≤ B := integral_nonneg fun _ => by positivity
    let α := η / (C * B + 1)
    have hα : 0 < α := div_pos hη (by positivity)
    have hgsmall : ∀ᶠ θ in 𝓝 d.center, |g θ| < α :=
      hg.abs.eventually_lt continuousAt_const (by simpa only [hg0, abs_zero] using hα)
    obtain ⟨r, hr, hball⟩ := Metric.eventually_nhds_iff.1 (hdom.and hgsmall)
    let U (u : Fin k → ℝ) := α * C * (1 + ‖u‖)^q
    have hU : Continuous U := continuous_const.mul ((continuous_const.add continuous_norm).pow q)
    refine ⟨r, hr, U, hU.measurable, ⟨⟨α * C, q, by positivity, fun u => ?_⟩,
      ae_of_all _ fun _ => hU.continuousAt⟩, ?_, ?_⟩
    · exact le_of_eq (abs_of_nonneg (by unfold U; positivity))
    · change (∫ ξ, (α*C) * (1 + ‖d.limit ξ‖)^q ∂(stdPi k)) < η
      rw [integral_const_mul]
      change α * C * B < η
      have hmul : α * (C * B + 1) = η := div_mul_cancel₀ _ (by positivity)
      linarith [show α * C * B = α * (C * B + 1) - α by ring]
    · intro θ u hθ
      have ⟨hb, hsmall⟩ := hball (show dist θ d.center < r by rwa [dist_eq_norm])
      exact (hb u).trans (by
        unfold U
        rw [mul_assoc]
        exact mul_le_mul_of_nonneg_right ((le_abs_self _).trans hsmall.le) (by positivity))
  · obtain ⟨δ, hδ, C, q, hC, hb⟩ := hF.growth
    have hcenter : Measurable (f d.center) ∧ RegAt (f d.center) d.limit := by
      refine ⟨hF.measurable.comp (measurable_const.prodMk measurable_id),
        ⟨C, q, hC, fun u => hb d.center u (by simpa only [sub_self, norm_zero] using hδ.le)⟩, ?_⟩
      have hc : Continuous fun u : Fin k → ℝ => (d.center, u) :=
        continuous_const.prodMk continuous_id
      filter_upwards [hF.continuous] with ξ hξ
      exact hξ.comp (x := d.limit ξ) hc.continuousAt
    obtain ⟨hU, hT⟩ := cubeOsc_spec d hF hδ ⟨C, q, hC, hb⟩ hMom
    refine ⟨hcenter, fun η hη => ?_⟩
    have hnear : ∀ᶠ r in 𝓝[>] (0 : ℝ), r < δ/3 :=
      nhdsWithin_le_nhds (Iio_mem_nhds (by positivity : 0 < δ/3))
    have hpositive : ∀ᶠ r in 𝓝[>] (0 : ℝ), 0 < r := self_mem_nhdsWithin
    have hsmall := hT.eventually (Iio_mem_nhds hη)
    obtain ⟨r, ⟨hr, hrl⟩, hrs⟩ := ((hpositive.and hnear).and hsmall).exists
    obtain ⟨hc, hPB, hdom⟩ := hU r hr hrl.le
    exact ⟨r, hr, _, hPB.1, ⟨hPB.2, ae_of_all _ fun _ => hc.continuousAt⟩, hrs, hdom⟩

/-- Transfer to external-parameter tests given integrable polynomial bounds on the limiting rows. -/
theorem external_test_transfer (hI : RateIdeal I 2) (f : (Fin l → ℝ) → (Fin k → ℝ) → ℝ)
    (hMom : ∀ q : ℕ, Integrable (fun ξ => (1 + ‖d.limit ξ‖)^q) (stdPi k))
    (hf : (ParamControl f d.center ∧ Measurable (f d.center) ∧ RegAt (f d.center) d.limit) ∨
      LocalRegAt f d.center d.limit) :
    ((∀ h, Measurable h → RegAt h d.limit → CvI I (fun _ => P) (d.read h)
        (∫ ξ, h (d.limit ξ) ∂(stdPi k))) →
      ParamCvI I P d.Θ d.center → CvI I (fun _ => P) (d.readExt f)
        (∫ ξ, f d.center (d.limit ξ) ∂(stdPi k))) ∧
    ((∀ h, Measurable h → RegAt h d.limit → ConvergesAS P (d.read h)
        (∫ ξ, h (d.limit ξ) ∂(stdPi k))) →
      ConvergesAS P d.Θ d.center → ConvergesAS P (d.readExt f)
        (∫ ξ, f d.center (d.limit ξ) ∂(stdPi k))) :=
  let h := ext_envelopes d f hMom hf
  transfer_test_envelopes d hI f h.1 h.2

variable (e : ExtSpec M l) (W : Coupling M Ω P) (Θ : ℕ → Ω → Fin l → ℝ)

lemma moment_projection_local (he : ExtLocal e) (b : Fin (e.K+1)) :
    e.LocalTest (fun x _ => x.1 b) := by
  let c : (Fin (e.K+1) → ℝ) × (Fin l → ℝ) := ((fun j => e.limit.mstar j), e.center)
  have hc : Continuous (fun x : ((Fin (e.K+1) → ℝ) × (Fin l → ℝ)) × (Fin e.K → ℝ) => x.1.1 b) :=
    (continuous_apply b).comp (continuous_fst.comp continuous_fst)
  refine ⟨hc.measurable, ae_of_all _ fun _ => hc.continuousAt, 1, one_pos,
    1 + |c.1 b|, 0, by positivity, ?_⟩
  intro m u hm
  have hb := (norm_le_pi_norm (m.1-c.1) b).trans ((norm_fst_le (m-c)).trans hm)
  rw [Real.norm_eq_abs] at hb
  simp only [pow_zero, mul_one]
  have h := abs_add_le (m.1 b - c.1 b) (c.1 b)
  rw [sub_add_cancel] at h
  exact h.trans (add_le_add hb le_rfl)

/-- Rate transfer from the off-rank and off-parameter-tail estimate. -/
lemma rate_of_independent_bound (hI : RateIdeal I 2) (hΘ : ParamCvI I P Θ e.center)
    (hR : I fun n => P {ω | W.weights n ω ∈ e.badRank (Θ n ω) e.K n})
    (f : e.Test)
    (hb : ∀ ε > 0, ∃ δ > 0, ∃ C : ℝ≥0∞, C ≠ ∞ ∧ ∀ n ≥ 1,
      P ({ω | ε ≤ |e.average f (Θ n ω) n (W.weights n ω) - e.expect f|} \
        ({ω | W.weights n ω ∈ e.badRank (Θ n ω) e.K n} ∪ {ω | δ ≤ ‖Θ n ω - e.center‖}))
        ≤ C / (n : ℝ≥0∞)^2) :
    CvI I (fun _ => P) (fun n ω => e.average f (Θ n ω) n (W.weights n ω)) (e.expect f) := by
  intro ε hε
  obtain ⟨δ, hδ, C, hC, hC'⟩ := hb ε hε
  let R (n : ℕ) := {ω | W.weights n ω ∈ e.badRank (Θ n ω) e.K n}
  let T (n : ℕ) := {ω | δ ≤ ‖Θ n ω - e.center‖}
  let E (n : ℕ) := {ω | ε ≤ |e.average f (Θ n ω) n (W.weights n ω) - e.expect f|}
  have hgood : I (fun n => P (E n \ (R n ∪ T n))) :=
    hI.of_le_div_pow (fun _ => prob_le_one) hC hC'
  refine hI.mono (fun n => ?_) (hI.add (hI.add hR (hΘ δ hδ)) hgood)
  refine (measure_mono (t := (R n ∪ T n) ∪ (E n \ (R n ∪ T n))) ?_).trans
    ((measure_union_le _ _).trans (add_le_add (measure_union_le _ _) le_rfl))
  intro ω hω
  by_cases h : ω ∈ R n ∪ T n
  · exact Or.inl h
  · exact Or.inr ⟨hω, h⟩

lemma moments_of_ext_tests {J : (ℕ → ℝ≥0∞) → Prop} (hJ : RateIdeal J 2) (he : ExtLocal e)
    (h : ∀ f : e.Test, e.LocalTest f → CvI J (fun _ => P)
      (fun n ω => e.average f (Θ n ω) n (W.weights n ω)) (e.expect f)) :
    ExtConclusion e J W Θ := by
  refine ⟨?_, h⟩
  intro b hb
  let j : Fin (e.K+1) := ⟨b, Nat.lt_succ_of_le hb⟩
  let f : e.Test := fun m _ => m.1 j
  have heq : e.expect f = e.limit.mstar b := by simp [ExtSpec.expect, Spec.expect, f, j]
  have hh := (h f (moment_projection_local e he j)).congr_lim heq
  intro ε hε
  refine hJ.mono_eventually (fun _ => prob_le_one) ((eventually_ge_atTop 1).mono fun n hn =>
    measure_mono fun ω hω => ?_) (hh ε hε)
  have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast (Nat.ne_of_gt hn)
  have hK : (e.atParam (Θ n ω)).K = e.K := rfl
  simpa only [Set.mem_ofPred_eq, ExtSpec.average, Spec.average, f, j, Finset.sum_const, nsmul_eq_mul,
    Finset.card_univ, Fintype.card_fin, mul_div_cancel_left₀ _ hn', hK] using hω

/-- Rate convergence for independent parameters with a driven-program rank-failure bound. -/
theorem internal_independent_rate (he : ExtLocal e) (hI : RateIdeal I 2)
    (hm : ∀ n, Measurable (Θ n)) (hi : ∀ n, IndepFun (Θ n) (W.weights n) P)
    (hΘ : ParamCvI I P Θ e.center)
    (hR : I fun n => P {ω | W.weights n ω ∈ e.badRank (Θ n ω) e.K n}) :
    ExtConclusion e I W Θ :=
  moments_of_ext_tests e W Θ hI he fun f hf =>
    rate_of_independent_bound e W Θ hI hΘ hR f (independent_off_rank e W Θ he hm hi f hf)

/-- Insert the stage's external parameter as a continuous function of earlier moments. -/
def ExtSpec.internalize (H : (k : ℕ) → (Fin k → ℝ) → Fin l → ℝ) : Spec M :=
  { e.limit with φ := fun a m => e.φ a (m, H a m), ψ := fun a m => e.ψ a (m, H a m) }

lemma internalize_local (he : ExtLocal e) (H : (k : ℕ) → (Fin k → ℝ) → Fin l → ℝ)
    (hm : ∀ a, Measurable (H a))
    (hH : ∀ a ≤ e.K, ContinuousAt (H a) (fun b => e.limit.mstar b) ∧
      H a (fun b => e.limit.mstar b) = e.center) :
    ClassALoc (e.internalize H) ∧
    ∀ k ≤ e.K, (e.internalize H).star k = e.limit.star k ∧ (e.internalize H).row k = e.limit.row k := by
  let p := e.limit
  let q := e.internalize H
  have hφ (k a : ℕ) (ha : a ≤ k) (haK : a ≤ e.K) (v : Fin a → ℝ) :
      q.φ a (fun b => pg (p.star k) 4 b b) v = p.φ a (fun b => pg (p.star k) 4 b b) v := by
    have hm : (fun b : Fin a => pg (p.star k) 4 b b) = fun b : Fin a => p.mstar b :=
      funext fun b => pg_star4_eq p.mat p.tr p.σ p.φ p.ψ (b.isLt.trans_le ha)
    rw [hm]
    exact congrArg (fun θ => e.φ a ((fun b => p.mstar b), θ) v) (hH a haK).2
  have hψ (k a : ℕ) (ha : a ≤ k) (haK : a ≤ e.K) (v : Fin a → ℝ) :
      q.ψ a (fun b => pg (p.star k) 4 b b) v = p.ψ a (fun b => pg (p.star k) 4 b b) v := by
    have hm : (fun b : Fin a => pg (p.star k) 4 b b) = fun b : Fin a => p.mstar b :=
      funext fun b => pg_star4_eq p.mat p.tr p.σ p.φ p.ψ (b.isLt.trans_le ha)
    rw [hm]
    exact congrArg (fun θ => e.ψ a ((fun b => p.mstar b), θ) v) (hH a haK).2
  have hs (k : ℕ) (hk : k ≤ e.K) : q.star k = p.star k :=
    thetaStarG_congr_at e.mat e.tr e.σ e.K k fun a ha v =>
      ⟨(hφ a a le_rfl (ha.le.trans hk) v).symm, (hψ a a le_rfl (ha.le.trans hk) v).symm⟩
  have hz (k : ℕ) (hk : k ≤ e.K) : q.row k = p.row k := by
    change zG e.mat e.tr e.σ q.φ k (q.star k) = p.row k
    rw [hs k hk]
    exact zG_congr_phi e.mat e.tr e.σ _ fun a ha v => hφ k a ha.le (ha.le.trans hk) v
  have hmstar (a : ℕ) (ha : a ≤ e.K) : q.mstar a = p.mstar a := by
    change (∫ ξ, q.ψ a (fun b => pg (q.star a) 4 b b) (q.row a ξ) ∂(stdPi a)) =
      ∫ ξ, p.ψ a (fun b => pg (p.star a) 4 b b) (p.row a ξ) ∂(stdPi a)
    rw [hs a ha, hz a ha]
    exact integral_congr_ae (Eventually.of_forall fun ξ => hψ a a le_rfl ha _)
  let lift (a : ℕ) (x : (Fin a → ℝ) × (Fin a → ℝ)) := ((x.1, H a x.1), x.2)
  have hLift (a : ℕ) : Measurable (lift a) :=
    (measurable_fst.prodMk ((hm a).comp measurable_fst)).prodMk measurable_snd
  have hStack {a : ℕ} {f : (Fin a → ℝ) × (Fin l → ℝ) → (Fin a → ℝ) → ℝ}
      (hf : Measurable (Function.uncurry f)) :
      Measurable (stacked (fun m u => f (m, H a m) u)) := by
    let split (v : Fin (a+a) → ℝ) :=
      ((fun b : Fin a => v (Fin.castAdd a b)), (fun b : Fin a => v (Fin.natAdd a b)))
    have hS : Measurable split :=
      (measurable_pi_iff.2 fun b => measurable_pi_apply (Fin.castAdd a b)).prodMk
        (measurable_pi_iff.2 fun b => measurable_pi_apply (Fin.natAdd a b))
    change Measurable ((Function.uncurry f ∘ lift a) ∘ split)
    exact (hf.comp (hLift a)).comp hS
  have hLocal {a : ℕ} (ha : a ≤ e.K) {f : (Fin a → ℝ) × (Fin l → ℝ) → (Fin a → ℝ) → ℝ}
      (hf : LocalRegAt f ((fun b => p.mstar b), e.center) (p.row a)) :
      LocalRegAt (fun m u => f (m, H a m) u) (fun b => q.mstar b) (q.row a) := by
    have heq : (fun b : Fin a => q.mstar b) = fun b : Fin a => p.mstar b :=
      funext fun b => hmstar b (b.isLt.le.trans ha)
    rw [heq, hz a ha]
    let c (b : Fin a) := p.mstar b
    obtain ⟨δ, hδ, C, r, hC, hg⟩ := hf.growth
    obtain ⟨ρ, hρ, hball⟩ := Metric.continuousAt_iff.1 (hH a ha).1 δ hδ
    refine ⟨hf.measurable.comp (hLift a), ?_, min δ (ρ/2), lt_min hδ (by positivity), C, r, hC, ?_⟩
    · filter_upwards [hf.continuous] with ξ hξ
      have hc : ContinuousAt (lift a) (c, p.row a ξ) :=
        (continuous_fst.continuousAt.prodMk ((hH a ha).1.comp (x := (c, p.row a ξ))
          continuous_fst.continuousAt)).prodMk continuous_snd.continuousAt
      have hcenter : lift a (c, p.row a ξ) = ((c, e.center), p.row a ξ) := by
        simp only [lift, show H a c = e.center from (hH a ha).2]
      have hξ' : ContinuousAt (Function.uncurry f) (lift a (c, p.row a ξ)) := by
        rw [hcenter]
        exact hξ
      exact hξ'.comp hc
    · intro m u hmu
      have hnear : dist m c < ρ := by rw [dist_eq_norm]; linarith [hmu.trans (min_le_right _ _)]
      apply hg
      refine norm_prod_le_iff.2 ⟨hmu.trans (min_le_left _ _), ?_⟩
      change ‖H a m - e.center‖ ≤ δ
      have hh := hball hnear
      rw [(hH a ha).2, dist_eq_norm] at hh
      exact hh.le
  exact ⟨⟨fun a _ => hStack (he.measPhi a), fun a _ => hStack (he.measPsi a),
    fun a ha => hLocal ha.le (he.inputs a ha), fun a ha => hLocal ha (he.moments a ha)⟩,
    fun k hk => ⟨hs k hk, hz k hk⟩⟩

/-- Internalize the parameter by Borel stage maps continuous at the frozen center. -/
theorem internal_moments_rate (he : ExtLocal e) (hI : RateIdeal I 2)
    (H : (k : ℕ) → (Fin k → ℝ) → Fin l → ℝ) (hm : ∀ a, Measurable (H a))
    (hH : ∀ a ≤ e.K, ContinuousAt (H a) (fun b => e.limit.mstar b) ∧
      H a (fun b => e.limit.mstar b) = e.center)
    (hR : (e.internalize H).rank I) :
    LocalConclusion (e.internalize H) I :=
  local_master_rate _ hI (internalize_local e he H hm hH).1 hR

#print axioms external_test_transfer
#print axioms internal_independent_rate
#print axioms internal_moments_rate

end TensorEngine.Programs.GenX.ParamControlled
