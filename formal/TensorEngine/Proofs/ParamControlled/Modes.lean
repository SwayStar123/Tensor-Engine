-- owner: S-G5b
import TensorEngine.Proofs.ParamControlled.DrivenSplit
import TensorEngine.Proofs.ParamControlled.OffRank
import TensorEngine.Proofs.ParamControlled.Rank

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
  simp [ExtSpec.average, Spec.average, f, j, Finset.sum_const, nsmul_eq_mul, hn']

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
  simpa [TestData.readExt, d, F, θ, cθ, split, ExtSpec.average, ExtSpec.expect, Spec.average, Spec.expect,
    Spec.withReadoutParam, ExtSpec.atParam, m, c] using h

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

/-- Limit Gram rank unchanged on adjoining an input of zero pivot. -/
lemma limit_rank_eq_A (hA : ClassALoc p) {u : ℕ} (hu : u < p.K) (h0 : p.pivotStar u = 0) :
    (Matrix.of fun a b : (insert u (earlier p.mat p.tr u) : Finset ℕ) =>
      gramG p.mat p.tr p.σ p.φ u (p.star u) a b).rank =
    (Matrix.of fun a b : earlier p.mat p.tr u => gramG p.mat p.tr p.σ p.φ u (p.star u) a b).rank := by
  obtain ⟨β, hβ⟩ := limit_span_A p hA hu h0
  have hPB (a : ℕ) : PB (p.starInput u a) := by
    by_cases ha : a ≤ u
    · exact pb_starInput p hA hu.le ha (ha.trans_lt hu)
    · have heq : p.starInput u a = fun _ => 0 := funext fun ξ => by
        simp [Spec.starInput, inpM, ha]
      rw [heq]
      exact PB.const 0
  have hlin (a : ℕ) : gramG p.mat p.tr p.σ p.φ u (p.star u) a u =
      ∑ s ∈ earlier p.mat p.tr u, β s * gramG p.mat p.tr p.σ p.φ u (p.star u) a s := by
    change (∫ ξ, p.starInput u a ξ * p.starInput u u ξ ∂(stdPi u)) =
      ∑ s ∈ earlier p.mat p.tr u, β s * ∫ ξ, p.starInput u a ξ * p.starInput u s ξ ∂(stdPi u)
    calc
      _ = ∫ ξ, ∑ s ∈ earlier p.mat p.tr u, β s * (p.starInput u a ξ * p.starInput u s ξ) ∂(stdPi u) := by
        apply integral_congr_ae
        filter_upwards [hβ] with ξ hξ
        rw [hξ, Finset.mul_sum]
        exact Finset.sum_congr rfl fun s _ => by ring
      _ = _ := by
        rw [integral_finsetSum _ fun s _ => ((hPB a).integrable_mul (hPB s)).const_mul (β s)]
        simp_rw [integral_const_mul]
  have hsym (a b : ℕ) : gramG p.mat p.tr p.σ p.φ u (p.star u) a b =
      gramG p.mat p.tr p.σ p.φ u (p.star u) b a :=
    integral_congr_ae (Eventually.of_forall fun ξ => mul_comm _ _)
  exact rank_insert_of_rel _ _ β hlin fun b => by
    rw [hsym u b, hlin]
    exact Finset.sum_congr rfl fun s _ => congrArg (β s * ·) (hsym b s)

/-- Cor 2.4(1) pathwise consequence of the two rank equalities. -/
theorem pivot_zero_of_ranks_A (hA : ClassALoc p) {u n : ℕ} (hu : u < p.K) (h0 : p.pivotStar u = 0)
    (X : Idx M n → ℝ)
    (h₁ : (Matrix.of fun (i : Fin n) (t : (insert u (earlier p.mat p.tr u) : Finset ℕ)) =>
      p.input u t n X i).rank =
      (Matrix.of fun a b : (insert u (earlier p.mat p.tr u) : Finset ℕ) =>
        gramG p.mat p.tr p.σ p.φ u (p.star u) a b).rank)
    (h₂ : (Matrix.of fun (i : Fin n) (t : earlier p.mat p.tr u) => p.input u t n X i).rank =
      (Matrix.of fun a b : earlier p.mat p.tr u => gramG p.mat p.tr p.σ p.φ u (p.star u) a b).rank) :
    p.pivot n u X = 0 := by
  exact ProgramsAS.pivot_zero_of_executed_rank_eq p.mat p.tr p.σ X (h₁.trans ((limit_rank_eq_A p hA hu h0).trans h₂.symm))

private lemma measurableSet_pivot_ne (hA : ClassALoc p) (n u : ℕ) :
    MeasurableSet {Ws : Idx M n → ℝ | p.pivot n u Ws ≠ 0} := by
  obtain ⟨hφ, hψ⟩ := classA_measurable_maps p hA
  have hX := meas_xM_of_meas p.σ hφ hψ
  have hC := measurable_cholRec (cls p.mat p.tr)
    (Γ := fun G : Fin n → Fin u → ℝ => empGram (xM p.σ p.φ p.ψ) G)
    (fun a b => measurable_empGram_of _ hX measurable_id a b) u u
  exact (measurableSet_singleton (0 : ℝ)).compl.preimage
    (hC.comp (measurable_gvarsTM p.mat p.tr p.σ hX u))

private lemma ae_eventually_pivot_zero_A (hA : ClassALoc p)
    (hY : YangRankStable p.mat p.tr p.σ p.φ p.ψ P W.weights p.K)
    {u : ℕ} (hu : u < p.K) (hz : p.pivotStar u = 0) :
    ∀ᵐ ω ∂P, ∀ᶠ n in atTop, p.pivot n u (W.weights n ω) = 0 := by
  filter_upwards [hY u hu _ (insert_earlier_cls p.mat p.tr), hY u hu _ (earlier_cls p.mat p.tr)] with ω h1 h2
  filter_upwards [h1, h2] with n h₁ h₂
  exact pivot_zero_of_ranks_A p hA hu hz (W.weights n ω) h₁ h₂

lemma rank_of_yang_A (hA : ClassALoc p)
    (hY : YangRankStable p.mat p.tr p.σ p.φ p.ψ P W.weights p.K) : p.rank ProbRate := by
  intro u j hu hj _ hz
  exact tendsto_zero_of_ae_eventually P W.weights W.measurable W.marginal
    (fun n => measurableSet_pivot_ne p hA n u)
    (by simpa using ae_eventually_pivot_zero_A p W hA hY (hu.trans hj) hz)

/-- P447b Cor 2.4(2): Yang rank stability implies probability convergence on any coupling. -/
theorem yang_probability (hA : ClassALoc p)
    (hY : YangRankStable p.mat p.tr p.σ p.φ p.ψ P W.weights p.K) :
    p.rank ProbRate ∧ LocalConclusion p ProbRate :=
  let hr := rank_of_yang_A p W hA hY
  ⟨hr, local_master_prob p hA hr⟩

/-- Independent product measure on the width marginals. -/
abbrev productLaw (M : ℕ) := Measure.infinitePi (matsLaw M)

/-- Canonical coupling of independent widths. -/
def productCoupling (M : ℕ) : Coupling M (∀ n, Idx M n → ℝ) (productLaw M) where
  weights := fun n ω => ω n
  measurable := fun n => measurable_pi_apply n
  marginal := fun n => Measure.infinitePi_map_eval _ n

lemma rank_summable_of_yang_A (hA : ClassALoc p)
    (hY : YangRankStable p.mat p.tr p.σ p.φ p.ψ (productLaw M) (fun n ω => ω n) p.K) :
    p.rank SummableRate := by
  intro u j hu hj _ hz
  exact (summable_iff_ae_product (μ := matsLaw M) (fun n => measurableSet_pivot_ne p hA n u)).1
    (by simpa using ae_eventually_pivot_zero_A p (productCoupling M) hA hY (hu.trans hj) hz)

private lemma local_empGram_cvI {u : ℕ} (hu : u < p.K) (hA : ClassALoc p)
    (hP : p.pivots SummableRate u) {a b : ℕ} (ha : a ≤ u) (hb : b ≤ u) :
    CvI SummableRate (matsLaw M)
      (fun n X => empGram (xM p.σ p.φ p.ψ) (p.rows u n X) a b)
      (gramG p.mat p.tr p.σ p.φ u (p.star u) a b) := by
  let hI := rateIdeal_summableRate
  obtain ⟨δ, hδ, hr⟩ := exists_commonRadius p hA
  let q := p.clamped δ
  have hq := classA_clamp p hA hδ hr
  obtain ⟨hPq, hE⟩ := pivotsOKI_clamp_prefix p hI (global_stage_rate hI).1 hδ hq u hu.le hP
  have hθ := thetaHatA_cvI hI hq hu.le hPq u le_rfl
  have hC := contAt_star q.mat q.tr q.σ hq hu.le
  have hreg (t : ℕ) : LocReg (fun θ e => inpM q.σ q.φ θ u t (zG q.mat q.tr q.σ q.φ u θ e)) (q.star u) :=
    locReg_inp_zGA q.mat q.tr q.σ hq.1 (q.star u) hC t fun ht =>
      (regAt_lift q.mat q.tr q.σ u ht).2 (hq.2.2.1 t (ht.trans_lt hu))
  have hlln := lln_param_reg_I hI ((hreg a).mul (hreg b))
    (fun _ E => thetaHatG q.mat q.tr q.σ q.φ q.ψ q.K u E) (cvI_norm_parGM hI hθ)
  have hX := meas_xM_A q.σ hq.1 hq.2.1
  have hGram : CvI SummableRate (matsLaw M)
      (fun n X => empGram (xM q.σ q.φ q.ψ) (q.rows u n X) a b)
      (gramG q.mat q.tr q.σ q.φ u (q.star u) a b) := by
    refine cvI_rows_of_resample hq (fun _ => measurable_empGram_of _ hX measurable_id a b)
      (hlln.congr fun n E => ?_)
    symm
    have hrow := rowInv_all q.mat q.tr q.σ q.φ q.ψ (K := q.K) u hu.le E
    rw [hrow.1, ← empGramM_eq q.σ q.φ q.ψ _ _ hrow.2.2.2.2.2.2] <;> rfl
  intro ε hε
  have hd := (hGram.congr_lim (congrFun (congrFun (gramStar_clamp p hδ hu.le) a) b)) ε hε
  refine hI.mono (fun n => (measure_mono fun X hX => ?_).trans (measure_union_le _ _)) (hI.add hE hd)
  by_cases he : X ∈ escape p q u u δ n
  · exact Or.inl he
  · apply Or.inr
    have hs := exec_rows_clamp p hδ he
    have hval : empGram (xM q.σ q.φ q.ψ) (q.rows u n X) a b =
        empGram (xM p.σ p.φ p.ψ) (p.rows u n X) a b := by
      unfold empGram
      rw [exec_xin_clamp p hδ he hs.1 hs.2 ha, exec_xin_clamp p hδ he hs.1 hs.2 hb]
    simpa only [Set.mem_ofPred_eq, hval] using hX

lemma rank_summable_of_yangCond_A (hA : ClassALoc p)
    (hY : YangRankStableCond p.mat p.tr p.σ p.φ p.ψ (productLaw M) (fun n ω => ω n) p.K) :
    p.rank SummableRate := by
  let I := SummableRate
  let Q := productCoupling M
  have key : ∀ u ≤ p.K, p.pivots I u := by
    intro u
    induction u with
    | zero => exact fun _ _ _ _ _ h => (Nat.not_lt_zero _ h).elim
    | succ u ih =>
      intro hu a j haj hj ha hmat
      have hp := ih (Nat.le_of_succ_le hu)
      rcases Nat.lt_succ_iff_lt_or_eq.1 ha with hlt | rfl
      · exact hp a j haj hj hlt hmat
      by_cases h0 : p.pivotStar a = 0
      · apply Or.inr
        have hak := Nat.lt_of_succ_le hu
        let Γ := gramG p.mat p.tr p.σ p.φ a (p.star a)
        have hgram (T : Finset ℕ) (hT : ∀ t ∈ T, t ≤ a ∧ cls p.mat p.tr t = cls p.mat p.tr a) :
            ∀ᵐ ω ∂(productLaw M), ∀ b ∈ T, ∀ c ∈ T,
              Tendsto (fun n => empGram (xM p.σ p.φ p.ψ) (p.rows a n (ω n)) b c) atTop (𝓝 (Γ b c)) := by
          have hh (b c : T) := ae_tendsto_of_summable
            (local_empGram_cvI p hak hA hp (hT b b.2).1 (hT c c.2).1)
            (productLaw M) Q.weights Q.measurable Q.marginal
          filter_upwards [ae_all_iff.2 fun b => ae_all_iff.2 (hh b)] with ω hω b hb c hc
          exact hω ⟨b, hb⟩ ⟨c, hc⟩
        have hpiv : ∀ᵐ ω ∂(productLaw M), ∀ᶠ n in atTop, p.pivot n a (ω n) = 0 := by
          filter_upwards [hY a hak _ (insert_earlier_cls p.mat p.tr) Γ (hgram _ (insert_earlier_cls p.mat p.tr)),
            hY a hak _ (earlier_cls p.mat p.tr) Γ (hgram _ (earlier_cls p.mat p.tr))] with ω h1 h2
          filter_upwards [h1, h2] with n h₁ h₂
          exact pivot_zero_of_ranks_A p hA hak h0 (ω n) h₁ h₂
        exact (summable_iff_ae_product (μ := matsLaw M) (fun n => measurableSet_pivot_ne p hA n a)).1
          (by simpa using hpiv)
      · exact Or.inl h0
  exact rank_of_top_pivots p (key p.K le_rfl)

/-- P447b Cor 2.4(2)–(3): either Yang premise gives complete and a.s. convergence under the product coupling. -/
theorem yang_product_modes (hA : ClassALoc p)
    (hY : YangRankStable p.mat p.tr p.σ p.φ p.ψ (productLaw M) (fun n ω => ω n) p.K ∨
      YangRankStableCond p.mat p.tr p.σ p.φ p.ψ (productLaw M) (fun n ω => ω n) p.K) :
    p.rank SummableRate ∧ LocalConclusion p SummableRate ∧ LocalConclusionAS p (productCoupling M) :=
  let hr := hY.elim (rank_summable_of_yang_A p hA) (rank_summable_of_yangCond_A p hA)
  let h := local_master_rate p rateIdeal_summableRate hA hr
  ⟨hr, h, as_of_complete p (productCoupling M) h⟩

#print axioms internal_independent_as
#print axioms external_readout_as
#print axioms pivot_zero_of_ranks_A
#print axioms yang_probability
#print axioms yang_product_modes

end TensorEngine.Programs.GenX.ParamControlled
