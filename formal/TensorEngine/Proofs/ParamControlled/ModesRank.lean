import Mathlib.Probability.Independence.InfinitePi
import TensorEngine.Proofs.ParamControlled.ModesReadout
import TensorEngine.Proofs.Programs.Resampling.RankRelations
import TensorEngine.Proofs.ProgramsAS.YangDefs

open Filter MeasureTheory ProbabilityTheory Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open Rate ProgramsAS NonSmooth

variable {M l : ℕ} (p : Spec M) (e : ExtSpec M l)
  {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]
  (W : Coupling M Ω P) (Θ : ℕ → Ω → Fin l → ℝ)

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

/-- If the prefix ranks with and without the current column match their limits, a zero limit pivot is zero pathwise. -/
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

/-- Yang rank stability implies probability convergence on any coupling. -/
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
  refine (summable_iff_ae_product (μ := matsLaw M) (fun n => measurableSet_pivot_ne p hA n u)).1 ?_
  have h : ∀ᵐ ω ∂(productLaw M), ∀ᶠ n in atTop, p.pivot n u (ω n) = 0 :=
    ae_eventually_pivot_zero_A p (productCoupling M) hA hY (hu.trans hj) hz
  filter_upwards [h] with ω hw
  filter_upwards [hw] with n hn
  exact fun hne => hne hn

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
  have hθ := (master hI q (global_to_local q hq) hu.le hPq).1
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
    refine cvI_rows_of_resample (global_to_local q hq) (fun _ => measurable_empGram_of _ hX measurable_id a b)
      (hlln.congr fun n E => ?_)
    symm
    have hrow := rowInv_all q.mat q.tr q.σ q.φ q.ψ (K := q.K) u hu.le E
    let T := thetaHatG q.mat q.tr q.σ q.φ q.ψ q.K u E
    let R (i : Fin n) := zG q.mat q.tr q.σ q.φ u T (E i)
    change empGram (xM q.σ q.φ q.ψ) (resGen q.mat q.tr (xM q.σ q.φ q.ψ) u E) a b =
      empGramM q.σ q.φ T R a b
    have hR : resGen q.mat q.tr (xM q.σ q.φ q.ψ) u E = R := hrow.1
    rw [hR]
    exact congrFun (congrFun (empGramM_eq q.σ q.φ q.ψ T R hrow.2.2.2.2.2.2).symm a) b
  intro ε hε
  have hd := (hGram.congr_lim (congrFun (congrFun (gramStar_clamp p hδ hu.le) a) b)) ε hε
  refine hI.mono (fun n => (measure_mono fun X hX => ?_).trans (measure_union_le _ _)) (hI.add hE hd)
  by_cases he : X ∈ escape p q u u δ n
  · exact Or.inl he
  · apply Or.inr
    have hs := exec_rows_clamp p hδ he
    have hval : empGram (xM q.σ q.φ q.ψ) (q.rows u n X) a b =
        empGram (xM p.σ p.φ p.ψ) (p.rows u n X) a b := by
      exact congrArg₂ ip (exec_xin_clamp p hδ he hs.1 hs.2 ha)
        (exec_xin_clamp p hδ he hs.1 hs.2 hb)
    change ε ≤ |empGram (xM q.σ q.φ q.ψ) (q.rows u n X) a b -
      gramG p.mat p.tr p.σ p.φ u (p.star u) a b|
    rw [hval]
    exact hX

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
      rcases Nat.lt_succ_iff_lt_or_eq.1 ha with hlt | heq
      · exact hp a j haj hj hlt hmat
      subst a
      by_cases h0 : p.pivotStar u = 0
      · apply Or.inr
        have huk : u < p.K := Nat.lt_of_succ_le hu
        let Γ := gramG p.mat p.tr p.σ p.φ u (p.star u)
        have hgram (T : Finset ℕ) (hT : ∀ t ∈ T, t ≤ u ∧ cls p.mat p.tr t = cls p.mat p.tr u) :
            ∀ᵐ ω ∂(productLaw M), ∀ b ∈ T, ∀ c ∈ T,
              Tendsto (fun n => empGram (xM p.σ p.φ p.ψ) (p.rows u n (ω n)) b c) atTop (𝓝 (Γ b c)) := by
          have hh (b c : T) := ae_tendsto_of_summable
            (local_empGram_cvI p huk hA hp (hT b b.2).1 (hT c c.2).1)
            (productLaw M) Q.weights Q.measurable Q.marginal
          filter_upwards [ae_all_iff.2 fun b => ae_all_iff.2 (hh b)] with ω hω b hb c hc
          exact hω ⟨b, hb⟩ ⟨c, hc⟩
        have hpiv : ∀ᵐ ω ∂(productLaw M), ∀ᶠ n in atTop, p.pivot n u (ω n) = 0 := by
          filter_upwards [hY u huk _ (insert_earlier_cls p.mat p.tr) Γ (hgram _ (insert_earlier_cls p.mat p.tr)),
            hY u huk _ (earlier_cls p.mat p.tr) Γ (hgram _ (earlier_cls p.mat p.tr))] with ω h1 h2
          filter_upwards [h1, h2] with n h₁ h₂
          exact pivot_zero_of_ranks_A p hA huk h0 (ω n) h₁ h₂
        exact (summable_iff_ae_product (μ := matsLaw M) (fun n => measurableSet_pivot_ne p hA n u)).1
          (by simpa using hpiv)
      · exact Or.inl h0
  exact rank_of_top_pivots p (key p.K le_rfl)

/-- Either Yang premise gives complete and almost-sure convergence under the product coupling. -/
theorem yang_product_modes (hA : ClassALoc p)
    (hY : YangRankStable p.mat p.tr p.σ p.φ p.ψ (productLaw M) (fun n ω => ω n) p.K ∨
      YangRankStableCond p.mat p.tr p.σ p.φ p.ψ (productLaw M) (fun n ω => ω n) p.K) :
    p.rank SummableRate ∧ LocalConclusion p SummableRate ∧ LocalConclusionAS p (productCoupling M) :=
  let hr := hY.elim (rank_summable_of_yang_A p hA) (rank_summable_of_yangCond_A p hA)
  let h := local_master_rate p rateIdeal_summableRate hA hr
  ⟨hr, h, as_of_complete p (productCoupling M) h⟩

#print axioms pivot_zero_of_ranks_A
#print axioms yang_probability
#print axioms yang_product_modes

end TensorEngine.Programs.GenX.ParamControlled
