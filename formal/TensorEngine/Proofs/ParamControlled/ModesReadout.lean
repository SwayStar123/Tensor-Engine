-- owner: S-G5b
import TensorEngine.Proofs.ParamControlled.DrivenSplit
import TensorEngine.Proofs.ParamControlled.OffRank
import TensorEngine.Proofs.ParamControlled.External
import TensorEngine.Proofs.ProgramsAS.Coupling

open Filter MeasureTheory ProbabilityTheory Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open Rate ProgramsAS NonSmooth

variable {M l : ℕ} (p : Spec M) (e : ExtSpec M l)
  {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]
  (W : Coupling M Ω P) (Θ : ℕ → Ω → Fin l → ℝ)

/-- Convergence of all moment and local-test readouts on a fixed coupling. -/
def LocalConclusionAS : Prop :=
  (∀ b ≤ p.K, ConvergesAS P (fun n ω => p.moment p.K b n (W.weights n ω)) (p.mstar b)) ∧
  ∀ f : p.Test, p.LocalTest f →
    ConvergesAS P (fun n ω => p.average f n (W.weights n ω)) (p.expect f)

omit [IsProbabilityMeasure P] in
lemma as_of_complete (h : LocalConclusion p SummableRate) : LocalConclusionAS p W :=
  ⟨fun b hb => ae_tendsto_of_summable (h.1 b hb) P W.weights W.measurable W.marginal,
    fun f hf => ae_tendsto_of_summable (h.2 f hf) P W.weights W.measurable W.marginal⟩

/-- The original program ignoring an external parameter used only in the final readout. -/
def Spec.withReadoutParam (θ₀ : Fin l → ℝ) : ExtSpec M l :=
  ⟨p.mat, p.tr, p.σ, fun a x => p.φ a x.1, fun a x => p.ψ a x.1, p.K, θ₀⟩

lemma classA_measurable_maps (hA : ClassALoc p) :
    (∀ k, Measurable (Function.uncurry (p.φ k))) ∧
    (∀ k, Measurable (Function.uncurry (p.ψ k))) := by
  constructor
  · intro k
    by_cases hk : k < p.K
    · exact (hA.input k hk).measurable
    · exact measurable_of_stacked_joint (hA.measurablePhiTail k (le_of_not_gt hk))
  · intro k
    by_cases hk : k ≤ p.K
    · exact (hA.moment k hk).measurable
    · exact measurable_of_stacked_joint (hA.measurablePsiTail k (lt_of_not_ge hk))

lemma localRegAt_prod_ignore {a k : ℕ}
    {f : (Fin a → ℝ) → (Fin k → ℝ) → ℝ} {c : Fin a → ℝ} {z : (Fin k → ℝ) → Fin k → ℝ}
    (θ₀ : Fin l → ℝ) (hf : LocalRegAt f c z) :
    LocalRegAt (fun (x : (Fin a → ℝ) × (Fin l → ℝ)) => f x.1) (c, θ₀) z := by
  have hm : Measurable (fun x : ((Fin a → ℝ) × (Fin l → ℝ)) × (Fin k → ℝ) => (x.1.1, x.2)) :=
    (measurable_fst.comp measurable_fst).prodMk measurable_snd
  have hc : Continuous (fun x : ((Fin a → ℝ) × (Fin l → ℝ)) × (Fin k → ℝ) => (x.1.1, x.2)) :=
    (continuous_fst.comp continuous_fst).prodMk continuous_snd
  obtain ⟨δ, hδ, B, d, hB, hg⟩ := hf.growth
  refine ⟨hf.measurable.comp hm, ?_, δ, hδ, B, d, hB, ?_⟩
  · filter_upwards [hf.continuous] with ξ hξ
    exact hξ.comp (x := ((c, θ₀), z ξ)) hc.continuousAt
  · intro m u hm
    exact hg m.1 u ((norm_fst_le _).trans hm)

lemma extLocal_of_readoutOnly (θ₀ : Fin l → ℝ) (hA : ClassALoc p) :
    ExtLocal (p.withReadoutParam θ₀) := by
  obtain ⟨hφ, hψ⟩ := classA_measurable_maps p hA
  exact ⟨fun k => (hφ k).comp ((measurable_fst.comp measurable_fst).prodMk measurable_snd),
    fun k => (hψ k).comp ((measurable_fst.comp measurable_fst).prodMk measurable_snd),
    fun k hk => localRegAt_prod_ignore θ₀ (hA.input k hk),
    fun k hk => localRegAt_prod_ignore θ₀ (hA.moment k hk)⟩

lemma independent_tests_as (he : ExtLocal e) (hm : ∀ n, Measurable (Θ n))
    (hi : ∀ n, IndepFun (Θ n) (W.weights n) P) (hΘ : ConvergesAS P Θ e.center)
    (hR : EventualRank e W Θ) (f : e.Test) (hf : e.LocalTest f)
    (hbound : ∀ ε > 0, ∃ δ > 0, ∃ C : ℝ≥0∞, C ≠ ∞ ∧ ∀ n ≥ 1,
      P ({ω | ε ≤ |e.average f (Θ n ω) n (W.weights n ω) - e.expect f|} \
        ({ω | W.weights n ω ∈ e.badRank (Θ n ω) e.K n} ∪ {ω | δ ≤ ‖Θ n ω - e.center‖}))
        ≤ C / (n : ℝ≥0∞)^2) :
    ConvergesAS P (fun n ω => e.average f (Θ n ω) n (W.weights n ω)) (e.expect f) := by
  have hε (k : ℕ) : (0 : ℝ) < 1 / ((k : ℝ) + 1) := by positivity
  have hk (k : ℕ) : ∀ᵐ ω ∂P, ∀ᶠ n in atTop,
      |e.average f (Θ n ω) n (W.weights n ω) - e.expect f| < 1 / ((k : ℝ) + 1) := by
    obtain ⟨δ, hδ, C, hC, hb⟩ := hbound _ (hε k)
    let B (n : ℕ) := {ω | 1 / ((k : ℝ) + 1) ≤ |e.average f (Θ n ω) n (W.weights n ω) - e.expect f|} \
      ({ω | W.weights n ω ∈ e.badRank (Θ n ω) e.K n} ∪ {ω | δ ≤ ‖Θ n ω - e.center‖})
    have hs : SummableRate (fun n => P (B n)) :=
      invSq_summable (fun _ => prob_le_one) ⟨C, hC, hb⟩
    filter_upwards [ae_eventually_notMem (μ := P) (s := B) hs, hΘ, hR] with ω hB hθ hRω
    have hnear : ∀ᶠ n in atTop, ‖Θ n ω - e.center‖ < δ := by
      obtain ⟨N, hN⟩ := Metric.tendsto_atTop.1 hθ δ hδ
      exact eventually_atTop.2 ⟨N, fun n hn => by simpa only [dist_eq_norm] using hN n hn⟩
    filter_upwards [hB, hnear, hRω] with n hBn hn hRn
    exact lt_of_not_ge fun hbad => hBn ⟨hbad, fun h => h.elim hRn (not_le.mpr hn)⟩
  filter_upwards [ae_all_iff.2 hk] with ω hω
  rw [Metric.tendsto_atTop]
  intro ε hε'
  obtain ⟨k, h⟩ := exists_nat_one_div_lt hε'
  obtain ⟨N, hN⟩ := eventually_atTop.1 (hω k)
  exact ⟨N, fun n hn => Real.dist_eq _ _ ▸ (hN n hn).trans h⟩

lemma moments_as_of_ext_tests (he : ExtLocal e)
    (h : ∀ f : e.Test, e.LocalTest f →
      ConvergesAS P (fun n ω => e.average f (Θ n ω) n (W.weights n ω)) (e.expect f)) :
    ExtConclusionAS e W Θ := by
  refine ⟨?_, h⟩
  intro b hb
  let j : Fin (e.K+1) := ⟨b, Nat.lt_succ_of_le hb⟩
  let f : e.Test := fun m _ => m.1 j
  have heq : e.expect f = e.limit.mstar b := by
    simp [ExtSpec.expect, Spec.expect, f, j]
  have hh := h f (moment_projection_local e he j)
  rw [heq] at hh
  filter_upwards [hh] with ω hω
  apply hω.congr'
  filter_upwards [eventually_ge_atTop 1] with n hn
  have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast (Nat.ne_of_gt hn)
  simp [ExtSpec.average, Spec.average, ExtSpec.atParam, f, j, Finset.sum_const, nsmul_eq_mul, hn']

/-- P447b Thm 2.5(1) internal route and Prop 1.9(1) a.s. route, taking the eventual pivot consequence of Yang. -/
theorem internal_independent_as (he : ExtLocal e) (hm : ∀ n, Measurable (Θ n))
    (hi : ∀ n, IndepFun (Θ n) (W.weights n) P) (hΘ : ConvergesAS P Θ e.center)
    (hR : EventualRank e W Θ) : ExtConclusionAS e W Θ :=
  moments_as_of_ext_tests e W Θ he fun f hf =>
    independent_tests_as e W Θ he hm hi hΘ hR f hf (independent_off_rank e W Θ he hm hi f hf)

lemma output_envelopes_as (θ₀ : Fin l → ℝ) (hA : ClassALoc p) (hΘ : ConvergesAS P Θ θ₀)
    (hbase : LocalConclusionAS p W) : ExtConclusionAS (p.withReadoutParam θ₀) W Θ := by
  refine ⟨hbase.1, ?_⟩
  intro f hf
  let r := p.K + 1
  let m (n : ℕ) (ω : Ω) (b : Fin r) := p.moment p.K b n (W.weights n ω)
  let c (b : Fin r) := p.mstar b
  let θ (n : ℕ) (ω : Ω) := Fin.append (m n ω) (Θ n ω)
  let cθ := Fin.append c θ₀
  let split (v : Fin (r + l) → ℝ) : (Fin r → ℝ) × (Fin l → ℝ) :=
    (fun b => v (Fin.castAdd l b), fun j => v (Fin.natAdd r j))
  have hsplit : Continuous split :=
    (continuous_pi fun b => continuous_apply (Fin.castAdd l b)).prodMk
      (continuous_pi fun j => continuous_apply (Fin.natAdd r j))
  have hθ : ConvergesAS P θ cθ := by
    have hm (b : Fin r) := hbase.1 b (Nat.lt_succ_iff.mp b.isLt)
    filter_upwards [ae_all_iff.2 hm, hΘ] with ω hω hθω
    have ht : Tendsto (fun n => m n ω) atTop (𝓝 c) :=
      tendsto_pi_nhds.2 hω
    exact (Fin.continuous_append r l).continuousAt.tendsto.comp (ht.prodMk_nhds hθω)
  have hφ := (classA_measurable_maps p hA).1
  have hrow : Measurable (p.row p.K) := measurable_pi_iff.2 fun j =>
    measurable_stG p.mat p.tr p.σ p.φ
      (fun a m => (hφ a).comp (measurable_const.prodMk measurable_id)) p.K (p.star p.K) j 0
  let d : TestData Ω p.K (r+l) := ⟨fun n ω => p.rows p.K n (W.weights n ω), p.row p.K, hrow, θ, cθ⟩
  let F : (Fin (r+l) → ℝ) → (Fin p.K → ℝ) → ℝ := fun v => f (split v)
  have hc : split cθ = (c, θ₀) := by simp [split, cθ]
  have hF : LocalRegAt F d.center d.limit := by
    have hproj : Continuous (fun x : (Fin (r+l) → ℝ) × (Fin p.K → ℝ) => (split x.1, x.2)) :=
      (hsplit.comp continuous_fst).prodMk continuous_snd
    obtain ⟨δ, hδ, C, q, hC, hg⟩ := hf.growth
    refine ⟨hf.measurable.comp hproj.measurable, ?_, δ, hδ, C, q, hC, ?_⟩
    · filter_upwards [hf.continuous] with ξ hξ
      have hξ' : ContinuousAt (Function.uncurry f) (split cθ, p.row p.K ξ) := by
        rw [hc]
        exact hξ
      exact hξ'.comp (x := (cθ, p.row p.K ξ)) hproj.continuousAt
    · intro v u hv
      change |f (split v) u| ≤ _
      apply hg
      change ‖split v - (c, θ₀)‖ ≤ δ
      rw [← hc]
      refine (norm_prod_le_iff.2 ⟨?_, ?_⟩).trans hv
      · exact (pi_norm_le_iff_of_nonneg (norm_nonneg (v - cθ))).2
          fun b => norm_le_pi_norm (v - cθ) (Fin.castAdd l b)
      · exact (pi_norm_le_iff_of_nonneg (norm_nonneg (v - cθ))).2
          fun j => norm_le_pi_norm (v - cθ) (Fin.natAdd r j)
  have hbase' (g : (Fin p.K → ℝ) → ℝ) (hm : Measurable g) (hg : RegAt g d.limit) :
      ConvergesAS P (d.read g) (∫ ξ, g (d.limit ξ) ∂(stdPi p.K)) := by
    obtain ⟨⟨C, q, hC, hb⟩, hcts⟩ := hg
    apply hbase.2 (fun _ => g)
    refine ⟨hm.comp measurable_snd, ?_, 1, one_pos, C, q, hC, fun _ u _ => hb u⟩
    filter_upwards [hcts] with ξ hξ
    exact hξ.comp (x := (c, p.row p.K ξ)) continuous_snd.continuousAt
  have hMom : ∀ q : ℕ, Integrable (fun ξ => (1 + ‖d.limit ξ‖)^q) (stdPi p.K) :=
    limit_row_integrable (p.withReadoutParam θ₀) le_rfl hA
  have h := (external_test_transfer d (P := P) rateIdeal_probRate F hMom (Or.inr hF)).2 hbase' hθ
  have hsplit' (v : Fin r → ℝ) (w : Fin l → ℝ) : split (Fin.append v w) = (v, w) := by
    simp only [split, Fin.append_left, Fin.append_right]
  have hread : d.readExt F = fun n ω =>
      (∑ i, f (m n ω, Θ n ω) (p.rows p.K n (W.weights n ω) i)) / n := by
    funext n ω
    change (∑ i, f (split (Fin.append (m n ω) (Θ n ω)))
      (p.rows p.K n (W.weights n ω) i)) / n = _
    rw [hsplit'] <;> rfl
  have hlim : (∫ ξ, F d.center (d.limit ξ) ∂(stdPi p.K)) =
      ∫ ξ, f (c, θ₀) (p.row p.K ξ) ∂(stdPi p.K) := by
    change (∫ ξ, f (split (Fin.append c θ₀)) (p.row p.K ξ) ∂(stdPi p.K)) = _
    rw [hsplit'] <;> rfl
  rw [hread, hlim] at h
  exact h

lemma no_ext_as_from_off_rank (hA : ClassALoc p)
    (hR : EventualRank (p.withReadoutParam (0 : Fin 0 → ℝ)) W (fun _ _ => 0))
    (hb : ∀ (f : (p.withReadoutParam (0 : Fin 0 → ℝ)).Test),
      (p.withReadoutParam (0 : Fin 0 → ℝ)).LocalTest f → ∀ ε > 0,
      InvSqRate (fun n => matsLaw M n
        ({X | ε ≤ |(p.withReadoutParam (0 : Fin 0 → ℝ)).average f 0 n X -
          (p.withReadoutParam (0 : Fin 0 → ℝ)).expect f|} \
          (p.withReadoutParam (0 : Fin 0 → ℝ)).badRank 0 p.K n))) :
    LocalConclusionAS p W := by
  let q := p.withReadoutParam (0 : Fin 0 → ℝ)
  let Z : ℕ → Ω → Fin 0 → ℝ := fun _ _ => 0
  have he := extLocal_of_readoutOnly p (0 : Fin 0 → ℝ) hA
  have hZ : ConvergesAS P Z q.center := ae_of_all _ fun _ => tendsto_const_nhds
  have htests (f : q.Test) (hf : q.LocalTest f) :
      ConvergesAS P (fun n ω => q.average f 0 n (W.weights n ω)) (q.expect f) := by
    refine independent_tests_as q W Z he (fun _ => measurable_const)
      (fun n => indepFun_const_left _ (W.weights n)) hZ hR f hf ?_
    intro ε hε
    obtain ⟨C, hC, hC'⟩ := hb f hf ε hε
    refine ⟨1, one_pos, C, hC, fun n hn => ?_⟩
    let A := {X | ε ≤ |q.average f 0 n X - q.expect f|} \ q.badRank 0 p.K n
    have hm := Measure.le_map_apply (μ := P) (W.measurable n).aemeasurable A
    rw [W.marginal n] at hm
    have hsub : ({ω | ε ≤ |q.average f (Z n ω) n (W.weights n ω) - q.expect f|} \
        ({ω | W.weights n ω ∈ q.badRank (Z n ω) q.K n} ∪ {ω | 1 ≤ ‖Z n ω - q.center‖})) ⊆
        W.weights n ⁻¹' A := fun ω hω => ⟨hω.1, fun hb => hω.2 (Or.inl hb)⟩
    exact (measure_mono hsub).trans (hm.trans (hC' n hn))
  have hfull := moments_as_of_ext_tests q W Z he htests
  exact ⟨hfull.1, fun f hf => htests (fun m => f m.1) (localRegAt_prod_ignore 0 hf)⟩

/-- P447b Thm 2.3 at l = 0, with no parameter neighbourhood to track. -/
lemma no_ext_off_rank (hA : ClassALoc p)
    (f : (p.withReadoutParam (0 : Fin 0 → ℝ)).Test)
    (hf : (p.withReadoutParam (0 : Fin 0 → ℝ)).LocalTest f) (ε : ℝ) (hε : 0 < ε) :
    InvSqRate (fun n => matsLaw M n
      ({X | ε ≤ |(p.withReadoutParam (0 : Fin 0 → ℝ)).average f 0 n X -
        (p.withReadoutParam (0 : Fin 0 → ℝ)).expect f|} \
        (p.withReadoutParam (0 : Fin 0 → ℝ)).badRank 0 p.K n)) := by
  obtain ⟨δ, hδ, C, hC, hb⟩ := uniform_off_rank _ (extLocal_of_readoutOnly p 0 hA) f hf ε hε
  refine ⟨C, hC, hb 0 ?_⟩
  change ‖(0 : Fin 0 → ℝ) - 0‖ < δ
  simpa only [sub_self, norm_zero] using hδ

/-- P447b Thm 2.5(1) readout-only route, with arbitrary dependence of Θ on the weights. -/
theorem external_readout_as (θ₀ : Fin l → ℝ) (hA : ClassALoc p) (hΘ : ConvergesAS P Θ θ₀)
    (hR : EventualRank (p.withReadoutParam (0 : Fin 0 → ℝ)) W (fun _ _ => 0)) :
    ExtConclusionAS (p.withReadoutParam θ₀) W Θ :=
  output_envelopes_as p W Θ θ₀ hA hΘ
    (no_ext_as_from_off_rank p W hA hR (no_ext_off_rank p hA))

#print axioms internal_independent_as
#print axioms external_readout_as

end TensorEngine.Programs.GenX.ParamControlled
