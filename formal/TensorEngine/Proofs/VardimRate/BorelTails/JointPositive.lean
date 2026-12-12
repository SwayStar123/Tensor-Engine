import TensorEngine.Proofs.VardimRate.BorelTails.JointCenter
import TensorEngine.Proofs.VardimRate.BorelTails.JointLift
import TensorEngine.Proofs.VardimRate.BorelTails.JointParameters
import TensorEngine.Proofs.VardimRate.BorelTails.PositivePrefix

open Filter MeasureTheory
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.Programs.Measurable

open VardimReal.BorelTails

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ}
    {φ : (k : ℕ) → (Fin k → ℝ) → ℝ} {θ : ℕ → ℝ} {A : Design mat tr σ φ θ}
    {β : ℝ} {k : ℕ}

variable {Z : Predictor k} {D : ℕ} {d x : ℕ → ℝ} {B : ℝ}

/-- The minimum relative size of a class window on a ratio neighborhood. -/
def Wide (A : Design mat tr σ φ θ) : Prop :=
  ∀ o, ∃ η > (0:ℝ), ∀ᶠ z in A.F, A.N z*η ≤ (A.r z o:ℝ)/4

lemma prefix_radii (hI : PrefixGood A (.power β) (powerBox d) (powerBox x) k) (hd : ∀ j, 1 ≤ d j) :
    ∃ K ≥ (1:ℝ), Typical A (.power β) k fun z e =>
      ∀ i, ∀ j : Fin k, |prefixRows A k z e i j| ≤ radius K (e i) ^ d j := by
  obtain ⟨S,_,hs,_,L,_,h⟩ := hI
  let K := max 1 L
  have hk : 1 ≤ K := le_max_left _ _
  have ht : Typical A (.power β) k (fun z e => e ∈ S z) := hs
  refine ⟨K,hk,ht.mono ?_⟩
  intro z e he i j
  have hh := ((h z e he).2 i).1 j
  rw [powerBox,max_eq_right (one_le_one_add_norm _)] at hh
  exact hh.trans ((mul_le_mul_of_nonneg_right (le_max_right _ _) (by positivity)).trans
    (radius_bound (hd j) hk _))

set_option maxHeartbeats 650000 in
/-- Uniform weighted successor on the local positive-pivot chart. -/
lemma JointTests.positive (h : JointTests A β d B k Z) (hwide : Wide A)
    (hβ : (TailScale.power β).Valid) (hB : 0 ≤ B) (hbudget : B * β ≤ 2)
    (plan : DegreePlan mat tr φ D d x B) (hk : k < D) (hφ : ∀ a, Measurable (φ a))
    {Tc : (k : ℕ) → ((Fin k → ℝ) → ℝ) → Prop}
    (hT : TestClass mat tr σ φ θ Tc)
    (hI : LocalControl A (.power β) (WeightedTest d B) (powerBox d) (powerBox x) k)
    (hs : StageBudget A (.power β) (WeightedTest d B) (powerBox d) (powerBox x) k)
    (hq : 0 < qStar mat tr σ φ (limLaw mat tr σ φ θ k)) :
    ∃ Z' : Predictor (k+1), JointTests A β d B (k+1) Z' := by
  let ν := limLaw mat tr σ φ θ k
  let SU := retained mat tr σ φ ν (oppClass mat tr k)
  let G : StepTest k := fun p => averagedStep mat tr σ φ ν (predictedCoef mat tr σ φ ν Z p)
    (predictedScale mat tr σ φ ν Z p)
  obtain ⟨V,hV,hv⟩ := plan.regressors hk σ ν
  obtain ⟨ρ,hρ,S,hS,hpar⟩ := h.parameters hβ.1.le hφ hT hI hs hq
  let W := max 1 S
  have hw : 1 ≤ W := le_max_left _ _
  have hw' : S ≤ W := le_max_right _ _
  obtain ⟨K,hK,hr⟩ := prefix_radii hI.good plan.row
  obtain ⟨Ω,_,hΩ,hpos⟩ := prepare_positive_prefix A _ _ _ _ hφ hT hI
    hs.gramTests hq hs.max_leverage
  have hp : Typical A (.power β) k (fun z e => e ∈ Ω z) := hΩ
  obtain ⟨η,hη,hwid⟩ := hwide (A.oOut k)
  have he : Typical A (.power β) k (fun z _ => A.N z*η ≤ (A.r z (A.oOut k):ℝ)/4) :=
    Typical.of_eventually (hwid.mono fun _ h _ => h)
  refine ⟨advance Z G,h.lift hβ ?_⟩
  intro L hL
  obtain ⟨C,hC,hc⟩ := averaged_ball plan.row hB hL hV hw hv
  obtain ⟨T,hT,htest⟩ := kernel_pair plan.row hB hL hV hw hρ (hS.trans hw') ν hv
  obtain ⟨γ,hγ,hcost⟩ := kernel_cost A k (d k) hβ hbudget hK hT hη
  obtain ⟨H,hmH,hH,henv,hint⟩ := trial_envelope hK
    (by positivity : 0 < L * (2*(W*V))^B) hβ hB hbudget k
  refine ⟨C,hC,H,hmH,hH,hint,SU.card,η,hη,?_⟩
  have hj := JointEvent.coarse hβ.1.le ((hp.and hr).and he)
  refine ((hj.and (hpar (γ/(V+1)) (by positivity))).and hcost).mono ?_
  rintro z t ht _ e ⟨⟨⟨⟨hΩe,hrows⟩,hwidth⟩,ha⟩,hsum⟩ o f hf had hb
  have hgood := hpos z e hΩe
  obtain ⟨ha,hb',hs₁,hs₂,hab,hss⟩ := ha hgood
  let b := predictedCoef mat tr σ φ ν Z (A.factors z)
  let s' := predictedScale mat tr σ φ ν Z (A.factors z)
  let g := G (A.factors z) f
  have hgb : RowBound d B C g := hc b s' (hb'.trans hw') (by
    rw [abs_of_pos (hρ.trans_le hs₂.1)]
    exact hs₂.2.trans hw') f hb
  refine ⟨measurable_averagedStep hφ b s' hf,?_,hgb,?_⟩
  · by_cases ho : A.oOut k = o
    · subst o
      exact had.averaged b s'
    intro u v huv
    have he (y y' : ℝ) := had.off_snoc ho u v y y' huv
    unfold G averagedStep rowSmooth
    apply integral_congr_ae
    exact ae_of_all _ fun _ => he _ _
  intro hn U hU
  have hg : |winAvg (A.r z o) (fun i => g (prefixRows A k z e i)) -
      advance Z G (A.factors z) f| < 1/2*t := lt_of_not_ge hn
  by_cases ho : A.oOut k = o
  case neg =>
    refine le_trans (measure_mono (t := ∅) ?_) (by simp)
    intro w hw
    have heq (i) : f (prefixRows A (k+1) z (snocCol (e,w)) i) =
        g (prefixRows A k z e i) := by
      rw [projected_response hgood]
      have he (u : Fin k → ℝ) (y : ℝ) := had.off_snoc ho u u y 0 (fun _ _ => rfl)
      simp only [g,G,averagedStep,rowSmooth,he]
      simp
    change t ≤ |winAvg (A.r z o) (fun i => f (prefixRows A (k+1) z (snocCol (e,w)) i)) -
      advance Z G (A.factors z) f| at hw
    simp_rw [heq] at hw
    exact (hw.not_gt (hg.trans (by linarith))).elim
  subst o
  let J := fun i => kernelCost T B (d k) K (γ*t) (e i)
  have hh (i) := htest K γ t hK hγ ht _ _ _ _ (ha.trans hw') (hb'.trans hw')
    ⟨hs₁.1,hs₁.2.trans hw'⟩ ⟨hs₂.1,hs₂.2.trans hw'⟩ hab hss f hf hb _ _ (hrows i)
  exact active_response hgood hf ht hwidth hH (J := J)
    (fun i => kernelCost_nonneg hT hK (mul_pos hγ ht) _ _ _) hsum g (advance Z G)
    hU (fun i y => ((hh i).1 y).trans (henv _ _)) (fun i => (hh i).2) hg

end TensorEngine.Programs.Measurable
