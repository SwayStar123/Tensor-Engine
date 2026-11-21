import Mathlib.MeasureTheory.Function.ConvergenceInMeasure
import TensorEngine.Proofs.CLT.VaryingLimit
import TensorEngine.Proofs.NoRank.Initial.ParameterMoment
import TensorEngine.Proofs.ProgramsAS.Coupling

open MeasureTheory Filter Topology Matrix
open scoped MatrixOrder

noncomputable section

namespace TensorEngine.Programs.NoRank.Initial

/-- P67's in-probability substitution follows by extracting an a.s. subsequence of the parameters. -/
theorem cvp_of_pathwise_substitution {r : ℕ} {X : ℕ → Type*} [∀ n, MeasurableSpace (X n)]
    (ν : ∀ n, Measure (X n)) [∀ n, IsProbabilityMeasure (ν n)]
    (T : ∀ n, (Fin r → ℝ) → X n → ℝ) (t : ℝ) (c₀ : Fin r → ℝ)
    (θ : ∀ n, X n → Fin r → ℝ) (hm : ∀ n, Measurable (θ n))
    (hT : ∀ n, Measurable fun x => T n (θ n x) x)
    (hθ : CvP ν (fun n x => ‖θ n x - c₀‖) 0)
    (hpath : ∀ᵐ x ∂(Measure.infinitePi ν), ∀ c : ℕ → Fin r → ℝ, Tendsto c atTop (𝓝 c₀) →
      Tendsto (fun n => T n (c n) (x n)) atTop (𝓝 t)) :
    CvP ν (fun n x => T n (θ n x) x) t := by
  classical
  -- Use the same real-valued error for measurability and convergence at each width.
  let err : ∀ n, X n → ℝ := fun n x => ‖θ n x - c₀‖
  have hmerr (n : ℕ) : Measurable (err n) := by
    change Measurable (fun x : X n => ‖θ n x - c₀‖)
    exact ((hm n).sub_const c₀).norm
  change CvP ν err 0 at hθ
  -- Lift each error by evaluating the product draw at its own width.
  have herr : TendstoInMeasure (Measure.infinitePi ν)
      (fun n (x : ∀ k, X k) => err n (x n)) atTop (fun _ => (0 : ℝ)) :=
    CLT.infinitePi_lift_cvp (Ω := X) (μ := ν) (X := err) (c := (0 : ℝ))
      (hXm := hmerr) (hX := hθ)
  dsimp only [err] at herr
  let Y (n : ℕ) (x : ∀ k, X k) : ℝ := T n (θ n (x n)) (x n)
  have hY (n : ℕ) : AEStronglyMeasurable (Y n) (Measure.infinitePi ν) :=
    ((hT n).comp (measurable_pi_apply n)).aestronglyMeasurable
  have hout : TendstoInMeasure (Measure.infinitePi ν) Y atTop (fun _ => t) := by
    -- Each subsequence has a further subsequence with almost-sure parameter convergence.
    apply (exists_seq_tendstoInMeasure_atTop_iff hY).2
    intro ns hns
    obtain ⟨ks, hks, he⟩ := (herr.comp hns.tendsto_atTop).exists_seq_tendsto_ae
    refine ⟨ks, hks, ?_⟩
    let v := ns ∘ ks
    have hv : StrictMono v := hns.comp hks
    filter_upwards [he, hpath] with x hx hTx
    have hparam : Tendsto (fun i => θ (v i) (x (v i))) atTop (𝓝 c₀) :=
      tendsto_iff_norm_sub_tendsto_zero.2 hx
    -- Fill the omitted widths with the limit to obtain a full path for substitution.
    let c (n : ℕ) := if n ∈ Set.range v then θ n (x n) else c₀
    have hkeep (i : ℕ) : c (v i) = θ (v i) (x (v i)) :=
      if_pos (show v i ∈ Set.range v from ⟨i, rfl⟩)
    have hc : Tendsto c atTop (𝓝 c₀) := by
      apply Metric.tendsto_atTop.2
      intro ε hε
      obtain ⟨N, hN⟩ := Metric.tendsto_atTop.1 hparam ε hε
      refine ⟨v N, fun n hn => ?_⟩
      by_cases hr : n ∈ Set.range v
      · obtain ⟨i, rfl⟩ := hr
        rw [hkeep]
        exact hN i (hv.le_iff_le.mp hn)
      · simpa only [c, if_neg hr, dist_self] using hε
    -- Restrict the pathwise output limit back to the selected widths.
    have hsub := (hTx c hc).comp hv.tendsto_atTop
    change Tendsto (fun i => T (v i) (c (v i)) (x (v i))) atTop (𝓝 t) at hsub
    change Tendsto (fun i => T (v i) (θ (v i) (x (v i))) (x (v i))) atTop (𝓝 t)
    simpa only [hkeep] using hsub
  -- Project each measurable output deviation back to its original width space.
  intro ε hε
  refine ((tendstoInMeasure_iff_norm.1 hout) ε hε).congr' (Eventually.of_forall fun n => ?_)
  have hs : MeasurableSet {x : X n | ε ≤ |T n (θ n x) x - t|} :=
    measurableSet_le measurable_const (((hT n).sub_const t).abs)
  -- The preimage tests the same deviation on coordinate n of the product draw.
  simpa only [Y, Real.norm_eq_abs, Set.preimage_ofPred_eq, Function.eval_apply] using
    (measurePreserving_eval_infinitePi ν n).measure_preimage hs.nullMeasurableSet

variable {M d r K : ℕ} (P : Program M d r) (μ : Fin d → ℝ) (S : Matrix (Fin d) (Fin d) ℝ)
  (hφ : ∀ k < K, Joint (P.input k)) (hψ : ∀ b ≤ K, Joint (P.ψ b) ∨ ParameterOnly (P.ψ b))

private theorem product_draws {X : ℕ → Type*} [∀ n, MeasurableSpace (X n)]
    (ν : ∀ n, Measure (X n)) [∀ n, IsProbabilityMeasure (ν n)] (Q : ∀ n, X n → Draw M d n)
    (hS : S.PosSemidef) (hQ : ∀ n, Measurable (Q n)) (hlaw : ∀ n, (ν n).map (Q n) = IV.ivLaw M n μ S) :
    GaussianDraws (Measure.infinitePi ν) μ S (fun n x => Q n (x n)) := by
  refine ⟨hS, fun n => (hQ n).comp (measurable_pi_apply n), fun n => ?_⟩
  change (Measure.infinitePi ν).map (Q n ∘ fun x : ∀ j, X j => x n) = _
  rw [← Measure.map_map (hQ n) (measurable_pi_apply n), Measure.infinitePi_map_eval ν n, hlaw n]

include hφ hψ

private theorem smooth_horizon : SmoothThrough P K (K + 1) :=
  ⟨hφ, fun b hb => (hψ b hb).elim Or.inl fun h => Or.inr ⟨Nat.lt_succ_of_le hb, h⟩⟩

set_option maxHeartbeats 800000 in
private theorem measurable_eval_comp {X : Type*} [MeasurableSpace X] {n : ℕ}
    (o : Readout r d K) (ho : o.Regular) {θ : X → Fin r → ℝ} {Q : X → Draw M d n}
    (hm : Measurable θ) (hQ : Measurable Q) : Measurable fun x => P.eval o (θ x) (Q x) := by
  let f : (Fin r → ℝ) × Draw M d n → ℝ := fun z => P.eval o z.1 z.2
  have hc : Continuous f := continuous_eval P hφ hψ o ho n
  have hf : Measurable f := hc.measurable
  have hz : Measurable (fun x : X => (θ x, Q x)) := hm.prodMk hQ
  change Measurable (f ∘ fun x : X => (θ x, Q x))
  exact hf.comp hz

/-- Gaussian inputs and random scalars under A3 in probability (P67 Thm 2, R2a, TP4 thm:PLNetsorT+MasterTheorem [TP4:1536-1549]). -/
theorem master_initial_in_probability {X : ℕ → Type*} [∀ n, MeasurableSpace (X n)]
    (ν : ∀ n, Measure (X n)) [∀ n, IsProbabilityMeasure (ν n)] (Q : ∀ n, X n → Draw M d n)
    (hS : S.PosSemidef) (hQ : ∀ n, Measurable (Q n)) (hlaw : ∀ n, (ν n).map (Q n) = IV.ivLaw M n μ S)
    (θ : ∀ n, X n → Fin r → ℝ) (c₀ : Fin r → ℝ) (hm : ∀ n, Measurable (θ n))
    (hθ : CvP ν (fun n x => ‖θ n x - c₀‖) 0) (o : Readout r d K) (ho : o.Regular) :
    CvP ν (fun n x => P.eval o (θ n x) (Q n x)) (P.limit μ S o c₀) := by
  have hd := product_draws μ S ν Q hS hQ hlaw
  exact cvp_of_pathwise_substitution ν (fun n c x => P.eval o c (Q n x)) (P.limit μ S o c₀) c₀ θ hm
    (fun n => measurable_eval_comp P hφ hψ (n := n) o ho (θ := θ n) (Q := Q n) (hm n) (hQ n)) hθ
    (pathLimits_of_smoothThrough μ S (Measure.infinitePi ν) (fun n x => Q n (x n)) hd
      (K + 1) P c₀ (smooth_horizon P hφ hψ) o ho)

/-- Setup 7.2(3) gives the A3 limit on the given space (P68 R2, P73 §1(ii)/E1, TP4 thm:PLNetsorT+MasterTheorem [TP4:1536-1549]). -/
theorem master_initial_ae {Ω : Type*} [MeasurableSpace Ω] (ν : Measure Ω) [IsProbabilityMeasure ν]
    (Q : ∀ n, Ω → Draw M d n) (hQ : GaussianDraws ν μ S Q)
    (θ : ℕ → Ω → Fin r → ℝ) (c₀ : Fin r → ℝ)
    (hθ : ∀ᵐ ω ∂ν, Tendsto (fun n => θ n ω) atTop (𝓝 c₀)) (o : Readout r d K) (ho : o.Regular) :
    ∀ᵐ ω ∂ν, Tendsto (fun n => P.eval o (θ n ω) (Q n ω)) atTop (𝓝 (P.limit μ S o c₀)) := by
  have h := pathLimits_of_smoothThrough μ S ν Q hQ (K + 1) P c₀ (smooth_horizon P hφ hψ) o ho
  filter_upwards [h, hθ] with ω hω hc
  exact hω (fun n => θ n ω) hc

/-- TP4 [TP4:1536-1549] for a fixed list of Nonlin outputs that may read the terminal Moment. -/
theorem master_initial_vectors_ae {Ω : Type*} [MeasurableSpace Ω] (ν : Measure Ω) [IsProbabilityMeasure ν]
    (Q : ∀ n, Ω → Draw M d n) (hQ : GaussianDraws ν μ S Q)
    (θ : ℕ → Ω → Fin r → ℝ) (c₀ : Fin r → ℝ)
    (hθ : ∀ᵐ ω ∂ν, Tendsto (fun n => θ n ω) atTop (𝓝 c₀))
    {l : ℕ} (v : Fin l → Test r d K) (hv : ∀ j, Joint (v j))
    {f : (Fin l → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hf : Limits.PseudoLipschitz f L p) :
    let o : Readout r d K := .test (fun a u => f (fun j => v j a u))
    ∀ᵐ ω ∂ν, Tendsto (fun n => P.eval o (θ n ω) (Q n ω)) atTop (𝓝 (P.limit μ S o c₀)) := by
  let H : Test r d K := fun a u => f (fun j => v j a u)
  have hH : GenX.Plx (stacked H) := by
    apply LocPL.comp_pl hf (Θ := ℝ) (θ₀ := 0) (F := fun j _ x => stacked (v j) x)
    intro j
    obtain ⟨L', p', hj⟩ := hv j
    exact LocPL.of_pl hj
  exact master_initial_ae P μ S hφ hψ ν Q hQ θ c₀ hθ (.test H) (GenX.Plx.pl hH)

/-- Complete convergence of the initial scalars gives summable readout deviations (P73 E1). -/
theorem master_initial_complete {X : ℕ → Type*} [∀ n, MeasurableSpace (X n)]
    (ν : ∀ n, Measure (X n)) [∀ n, IsProbabilityMeasure (ν n)] (Q : ∀ n, X n → Draw M d n)
    (hS : S.PosSemidef) (hQ : ∀ n, Measurable (Q n)) (hlaw : ∀ n, (ν n).map (Q n) = IV.ivLaw M n μ S)
    (θ : ∀ n, X n → Fin r → ℝ) (c₀ : Fin r → ℝ) (hm : ∀ n, Measurable (θ n))
    (hθ : ∀ ε > 0, Rate.SummableRate fun n => ν n {x | ε ≤ ‖θ n x - c₀‖})
    (o : Readout r d K) (ho : o.Regular) :
    ∀ ε > 0, Rate.SummableRate fun n => ν n {x | ε ≤ |P.eval o (θ n x) (Q n x) - P.limit μ S o c₀|} := by
  -- The product-coupling equivalence uses the explicit sum of deviation probabilities on both passes.
  unfold Rate.SummableRate at hθ ⊢
  have he : ∀ n, Measurable (fun x : X n => ‖θ n x - c₀‖) := fun n => ((hm n).sub_const c₀).norm
  have hnorm := (ProgramsAS.ae_tendsto_product_iff (μ := ν) he (c := 0)).2 (by
    intro ε hε
    simpa only [sub_zero, abs_norm] using hθ ε hε)
  have hin : ∀ᵐ x ∂(Measure.infinitePi ν), Tendsto (fun n => θ n (x n)) atTop (𝓝 c₀) := by
    filter_upwards [hnorm] with x hx
    exact tendsto_iff_norm_sub_tendsto_zero.2 hx
  have hout : ∀ n, Measurable (fun x : X n => P.eval o (θ n x) (Q n x)) :=
    fun n => measurable_eval_comp P hφ hψ (n := n) o ho (θ := θ n) (Q := Q n) (hm n) (hQ n)
  apply (ProgramsAS.ae_tendsto_product_iff (μ := ν) hout (c := P.limit μ S o c₀)).1
  exact master_initial_ae P μ S hφ hψ (Measure.infinitePi ν) (fun n x => Q n (x n))
    (product_draws μ S ν Q hS hQ hlaw) (fun n x => θ n (x n)) c₀ hin o ho

#print axioms master_initial_in_probability
#print axioms master_initial_ae
#print axioms master_initial_vectors_ae
#print axioms master_initial_complete

end TensorEngine.Programs.NoRank.Initial
