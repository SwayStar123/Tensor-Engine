import TensorEngine.Proofs.Programs.Measurable.ParamEvent
import TensorEngine.Proofs.VardimRate.BorelTails.BoundedSmoothing
import TensorEngine.Proofs.VardimRate.BorelTails.ParameterStops
import TensorEngine.Proofs.VardimRate.BorelTails.RegressorMoments
import TensorEngine.Proofs.VardimRate.BorelTails.StageBudget

open Filter MeasureTheory Finset
open scoped ENNReal RealInnerProductSpace

noncomputable section

namespace TensorEngine.Programs.Measurable

open VardimReal.BorelTails

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ}
    {φ : (k : ℕ) → (Fin k → ℝ) → ℝ} {θ : ℕ → ℝ} {A : Design mat tr σ φ θ}
    {H : TailScale} {k : ℕ} {G : (k : ℕ) → ((Fin k → ℝ) → ℝ) → Prop} {R X : ℕ → ℝ → ℝ}

lemma BorelTailInvariant.bounded_test (hI : BorelTailInvariant A H G R X k)
    {f : (Fin k → ℝ) → ℝ} (hf : Measurable f) (hb : ∃ L, ∀ u, |f u| ≤ L)
    {o : A.O} (ha : A.Adm o f) {δ : ℝ} (hδ : 0 < δ) :
    Typical A H k fun z e => e ∉ devEvent A k z o f δ := by
  unfold Typical
  simp only [not_not, Set.ofPred_mem_eq]
  exact hI.bounded _ hf hb o ha δ hδ

lemma bounded_smoothing (hφ : ∀ a, Measurable (φ a))
    {f : (Fin (k+1) → ℝ) → ℝ} (hf : Measurable f) {L : ℝ} (hb : ∀ u, |f u| ≤ L) :
    let ν := limLaw mat tr σ φ θ k
    let F := smoothStar mat tr σ φ θ ν f
    Measurable F ∧ (∀ u, |F u| ≤ L) ∧ (∫ y, f y ∂limLaw mat tr σ φ θ (k+1)) = ∫ u, F u ∂ν := by
  have := isProbabilityMeasure_limLaw (mat := mat) (tr := tr) (σ := σ) (θ := θ) hφ (k+1)
  exact ⟨measurable_smoothStar hφ hf, fun u => rowSmooth_bound hb u _ _,
    integral_limLaw_succ hφ hf ((integrable_const L).mono' hf.aestronglyMeasurable
      (ae_of_all _ fun u => by
        rw [Real.norm_eq_abs]
        exact hb u))⟩

private lemma average_compare {n r : ℕ} (hr : 0 < r) (hrn : r ≤ n)
    (F K g : Fin n → ℝ) {a b η : ℝ}
    (hF : |winAvg r F - a| < η) (hg : |winAvg r g - b| < η) (hb : b < η)
    (h : ∀ i : Fin n, i.val < r → |K i - F i| ≤ g i + η) :
    |winAvg r K - a| ≤ 4*η := by
  have he : |winAvg r K - winAvg r F| ≤ winAvg r g + η := by
    rw [← winAvg_sub]
    refine (abs_winAvg_le _ _).trans ((winAvg_mono r (h := fun i => g i - -η)
      (fun i hi => by simpa only [sub_neg_eq_add] using h i hi)).trans_eq ?_)
    rw [winAvg_sub, winAvg_const hr hrn, sub_neg_eq_add]
  linarith [(abs_lt.1 hg).2,abs_sub_le (winAvg r K) (winAvg r F) a]

/-- At the active window, compare to the unprojected centre, leaving the trace bias to the tail bound. -/
lemma bounded_center (hφ : ∀ a, Measurable (φ a)) (hI : BorelTailInvariant A H G R X k)
    (hB : StageBudget A H G R X k)
    (hq : 0 < qStar mat tr σ φ (limLaw mat tr σ φ θ k))
    {f : (Fin (k+1) → ℝ) → ℝ} (hf : Measurable f) {L η : ℝ} (hL : 0 < L)
    (hb : ∀ u, |f u| ≤ L) (ha : A.Adm (A.oOut k) f) (hη : 0 < η) :
    let ν := limLaw mat tr σ φ θ k
    let SX := retained mat tr σ φ ν (cls mat tr k)
    let SU := retained mat tr σ φ ν (oppClass mat tr k)
    Typical A H k fun z e => PositivePrefix A k z e →
      let u := prefixRows A k z e
      let s := gsNrm (cls mat tr) (GenX.xin (A.X z) u) k
      let m := condMean mat tr (A.X z) SX SU e
      |winAvg (A.r z (A.oOut k)) (fun i => rowSmooth f (u i) (m i) s) -
        ∫ y, f y ∂limLaw mat tr σ φ θ (k+1)| ≤ 4*η := by
  intro ν SX SU
  by_cases hv : Cheap A H (fun _ => 1)
  · refine Cheap.mono hv fun z => ?_
    have : IsProbabilityMeasure (Limits.weightLaw (A.N z) k) := by
      unfold Limits.weightLaw
      infer_instance
    exact prob_le_one
  have : IsProbabilityMeasure ν := isProbabilityMeasure_limLaw hφ k
  let a := regCoef mat tr σ φ ν (cStar mat tr σ φ ν) (dStar mat tr σ φ θ ν)
  let v := regVec mat tr σ φ ν
  let s := Real.sqrt (qStar mat tr σ φ ν)
  obtain ⟨δ,hd,g,hg,hgL,hgc,hgη,hcomp⟩ := smoothing_exception ν hf hb hL a
    (Real.sqrt_pos.2 hq) hη v (measurable_regVec hφ)
  have had : A.Adm (A.oOut k) g := fun u w h => hgc u w (regVec_congr A ν h)
  let F := smoothStar mat tr σ φ θ ν f
  obtain ⟨hF,hFL,hμ⟩ := bounded_smoothing (mat := mat) (tr := tr) (σ := σ) (θ := θ) hφ hf hb
  have ht := hI.bounded_test hF ⟨L,hFL⟩ (ha.smoothStar ν) hη
  have ht' := hI.bounded_test hg ⟨_,hgL⟩ had hη
  have he := coefF_of_inputs hφ (hI.inputs hφ hB.grammar hv)
  refine ((ht.and ht').and (hI.parameters hφ hB.grammar hB.cross hd)).mono ?_
  intro z e h hp
  obtain ⟨hcoef,hscale,_⟩ := h.2 hp
  rw [he] at hcoef
  let u := prefixRows A k z e
  let w := A.ω z (oppClass mat tr k)
  let b := regCoefN mat tr σ φ ν (A.X z) w e
  let t := gsNrm (cls mat tr) (GenX.xin (A.X z) u) k
  let m := condMean mat tr (A.X z) SX SU e
  let K := fun i => rowSmooth f (u i) (m i) t
  dsimp only
  rw [hμ]
  refine average_compare (A.r_pos z _) (A.r_le z _) (fun i => F (u i)) K (fun i => g (u i))
    (lt_of_not_mem_devEvent h.1.1) (lt_of_not_mem_devEvent h.1.2) hgη ?_
  intro i hi
  have hmean : m i = ⟪b, v (u i)⟫ := by
    apply condMean_eq_inner
    intro j hj
    rw [xin_opp z u (mem_retained_iff.1 hj).2.1,ite_eq_left hi]
  unfold K
  rw [hmean]
  exact hcomp b t hcoef hscale (u i)

end TensorEngine.Programs.Measurable
