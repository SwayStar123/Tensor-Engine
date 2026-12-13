/- Rates for independent covariates and for covariates computed from stored moments. -/
import TensorEngine.Proofs.ParamControlled.ModesDefs
import TensorEngine.Proofs.Programs.Resampling.LocalMaster
import TensorEngine.Proofs.Programs.Resampling.OffRank

open Filter MeasureTheory ProbabilityTheory Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open Rate NonSmooth

variable {order M l : ℕ} {I : (ℕ → ℝ≥0∞) → Prop}
variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]
variable (e : ExtSpec M l) (W : Coupling M Ω P) (Θ : ℕ → Ω → Fin l → ℝ)

/-- Rate transfer from the off-rank and off-parameter-tail estimate. -/
lemma rate_of_independent_bound (hI : RateIdeal I order) (hΘ : ParamCvI I P Θ e.center)
    (hR : I fun n => P {ω | W.weights n ω ∈ e.badRank (Θ n ω) e.K n})
    (f : e.Test)
    (hb : ∀ ε > 0, ∃ δ > 0, ∃ C : ℝ≥0∞, C ≠ ∞ ∧ ∀ n ≥ 1,
      P ({ω | ε ≤ |e.average f (Θ n ω) n (W.weights n ω) - e.expect f|} \
        ({ω | W.weights n ω ∈ e.badRank (Θ n ω) e.K n} ∪ {ω | δ ≤ ‖Θ n ω - e.center‖}))
        ≤ C / (n : ℝ≥0∞)^order) :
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

lemma moments_of_ext_tests {J : (ℕ → ℝ≥0∞) → Prop} (hJ : RateIdeal J order)
    (h : ∀ f : e.Test, e.LocalTest f → CvI J (fun _ => P)
      (fun n ω => e.average f (Θ n ω) n (W.weights n ω)) (e.expect f)) :
    ExtConclusion e J W Θ := by
  refine ⟨?_, h⟩
  intro b hb
  let j : Fin (e.K+1) := ⟨b, Nat.lt_succ_of_le hb⟩
  let f : e.Test := fun m _ => m.1 j
  have heq : e.expect f = e.limit.mstar b := by simp [ExtSpec.expect, Spec.expect, f, j]
  have hh := (h f (localRegAt_prod_ignore e.center (projection_local _ _ j))).congr_lim heq
  intro ε hε
  refine hJ.mono_eventually (fun _ => prob_le_one) ((eventually_ge_atTop 1).mono fun n hn =>
    measure_mono fun ω hω => ?_) (hh ε hε)
  have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast (Nat.ne_of_gt hn)
  have hK : (e.atParam (Θ n ω)).K = e.K := rfl
  simpa only [Set.mem_ofPred_eq, ExtSpec.average, Spec.average, f, j, Finset.sum_const, nsmul_eq_mul,
    Finset.card_univ, Fintype.card_fin, mul_div_cancel_left₀ _ hn', hK] using hω

/-- Rate convergence for independent parameters with a driven-program rank-failure bound. -/
theorem internal_independent_rate (he : ExtLocal e) (hI : RateIdeal I order)
    (hm : ∀ n, Measurable (Θ n)) (hi : ∀ n, IndepFun (Θ n) (W.weights n) P)
    (hΘ : ParamCvI I P Θ e.center)
    (hR : I fun n => P {ω | W.weights n ω ∈ e.badRank (Θ n ω) e.K n}) :
    ExtConclusion e I W Θ :=
  moments_of_ext_tests e W Θ hI fun f hf =>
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
theorem internal_moments_rate (he : ExtLocal e) (hI : RateIdeal I order)
    (H : (k : ℕ) → (Fin k → ℝ) → Fin l → ℝ) (hm : ∀ a, Measurable (H a))
    (hH : ∀ a ≤ e.K, ContinuousAt (H a) (fun b => e.limit.mstar b) ∧
      H a (fun b => e.limit.mstar b) = e.center)
    (hR : (e.internalize H).rank I) :
    LocalConclusion (e.internalize H) I :=
  local_master_rate _ hI (internalize_local e he H hm hH).1 hR

#print axioms internal_independent_rate
#print axioms internal_moments_rate

end TensorEngine.Programs.GenX.ParamControlled
