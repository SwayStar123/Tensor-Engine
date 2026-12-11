import TensorEngine.Proofs.ParamControlled.Clamp
import TensorEngine.Proofs.ParamControlled.OffRank
import TensorEngine.Proofs.ParamControlled.Rank

open Filter MeasureTheory ProbabilityTheory Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open Rate ProgramsAS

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

lemma independent_tests_as (he : ExtLocal e) (hm : ∀ n, Measurable (Θ n))
    (hi : ∀ n, IndepFun (Θ n) (W.weights n) P) (hΘ : ConvergesAS P Θ e.center)
    (hR : EventualRank e W Θ) (f : e.Test) (hf : e.LocalTest f)
    (hbound : ∀ ε > 0, ∃ δ > 0, ∃ C : ℝ≥0∞, C ≠ ∞ ∧ ∀ n ≥ 1,
      P ({ω | ε ≤ |e.average f (Θ n ω) n (W.weights n ω) - e.expect f|} \
        ({ω | W.weights n ω ∈ e.badRank (Θ n ω) e.K n} ∪ {ω | δ ≤ ‖Θ n ω - e.center‖}))
        ≤ C / (n : ℝ≥0∞)^2) :
    ConvergesAS P (fun n ω => e.average f (Θ n ω) n (W.weights n ω)) (e.expect f) := by
  sorry

lemma moments_as_of_ext_tests (he : ExtLocal e)
    (h : ∀ f : e.Test, e.LocalTest f →
      ConvergesAS P (fun n ω => e.average f (Θ n ω) n (W.weights n ω)) (e.expect f)) :
    ExtConclusionAS e W Θ := by
  sorry

/-- P447b Thm 2.5(1) internal route and Prop 1.9(1) a.s. route, taking the eventual pivot consequence of Yang. -/
theorem internal_independent_as (he : ExtLocal e) (hm : ∀ n, Measurable (Θ n))
    (hi : ∀ n, IndepFun (Θ n) (W.weights n) P) (hΘ : ConvergesAS P Θ e.center)
    (hR : EventualRank e W Θ) : ExtConclusionAS e W Θ :=
  moments_as_of_ext_tests e W Θ he fun f hf =>
    independent_tests_as e W Θ he hm hi hΘ hR f hf (independent_off_rank e W Θ he hm hi f hf)

lemma output_envelopes_as (θ₀ : Fin l → ℝ) (hA : ClassALoc p) (hΘ : ConvergesAS P Θ θ₀)
    (hbase : LocalConclusionAS p W) : ExtConclusionAS (p.withReadoutParam θ₀) W Θ := by
  sorry

lemma no_ext_as_from_off_rank (hA : ClassALoc p)
    (hR : EventualRank (p.withReadoutParam (0 : Fin 0 → ℝ)) W (fun _ _ => 0))
    (hb : ∀ (f : (p.withReadoutParam (0 : Fin 0 → ℝ)).Test),
      (p.withReadoutParam (0 : Fin 0 → ℝ)).LocalTest f → ∀ ε > 0,
      InvSqRate (fun n => matsLaw M n
        ({X | ε ≤ |(p.withReadoutParam (0 : Fin 0 → ℝ)).average f 0 n X -
          (p.withReadoutParam (0 : Fin 0 → ℝ)).expect f|} \
          (p.withReadoutParam (0 : Fin 0 → ℝ)).badRank 0 p.K n))) :
    LocalConclusionAS p W := by
  sorry

lemma extLocal_of_readoutOnly (θ₀ : Fin l → ℝ) (hA : ClassALoc p) :
    ExtLocal (p.withReadoutParam θ₀) := by
  sorry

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
  sorry

/-- The executed empirical Gram pivot vanishes when adjoining the input preserves rank. -/
lemma pivot_zero_of_executed_rank_eq {u n : ℕ} (X : Idx M n → ℝ)
    (h : (Matrix.of fun (i : Fin n) (t : (insert u (earlier p.mat p.tr u) : Finset ℕ)) =>
      p.input u t n X i).rank =
      (Matrix.of fun (i : Fin n) (t : earlier p.mat p.tr u) => p.input u t n X i).rank) :
    p.pivot n u X = 0 := by
  sorry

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
  exact pivot_zero_of_executed_rank_eq p X (h₁.trans ((limit_rank_eq_A p hA hu h0).trans h₂.symm))

lemma rank_of_yang_A (hA : ClassALoc p)
    (hY : YangRankStable p.mat p.tr p.σ p.φ p.ψ P W.weights p.K) : p.rank ProbRate := by
  sorry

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
  sorry

lemma rank_summable_of_yangCond_A (hA : ClassALoc p)
    (hY : YangRankStableCond p.mat p.tr p.σ p.φ p.ψ (productLaw M) (fun n ω => ω n) p.K) :
    p.rank SummableRate := by
  sorry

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
