import TensorEngine.Proofs.Programs.Measurable.ParamEvent
import TensorEngine.Proofs.VardimRate.BorelTails.BoundedSmoothing
import TensorEngine.Proofs.VardimRate.BorelTails.ParameterStops
import TensorEngine.Proofs.VardimRate.BorelTails.StageBudget

open Filter MeasureTheory Finset
open scoped ENNReal RealInnerProductSpace Topology

noncomputable section

namespace TensorEngine.Programs.Measurable

open VardimReal.BorelTails

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ}
    {φ : (k : ℕ) → (Fin k → ℝ) → ℝ} {θ : ℕ → ℝ} {A : Design mat tr σ φ θ}
    {H : TailScale} {k : ℕ} {G : (k : ℕ) → ((Fin k → ℝ) → ℝ) → Prop} {R X : ℕ → ℝ → ℝ}

/-- Controlled tests admit a common tolerance modulus on each envelope ball. -/
def EnvelopeRate (A : Design mat tr σ φ θ) (H : TailScale) (k : ℕ) (Y : (Fin k → ℝ) → ℝ) : Prop :=
  ∀ o, ∃ c : ℝ → ℝ, ∀ t > (0:ℝ), 0 < c t ∧ ∀ z f, Measurable f → A.Adm o f →
    (∀ u, |f u| ≤ Y u) → Limits.weightLaw (A.N z) k (devEvent A k z o f t) ≤
      ENNReal.ofReal (2*Real.exp (-(c t*H.eval (A.m z))))

/-- With a common prefactor, only the exponent constant depends on tolerance. -/
lemma envelope_rate {Y : (Fin k → ℝ) → ℝ} (hall : A.F = ⊤)
    (h : ∀ o t, 0 < t → ∃ p, Cheap A H p ∧ ∀ z f, Measurable f → A.Adm o f →
      (∀ u, |f u| ≤ Y u) → Limits.weightLaw (A.N z) k (devEvent A k z o f t) ≤ p z) :
    EnvelopeRate A H k Y := by
  intro o
  suffices hh : ∀ t > (0:ℝ), ∃ c > (0:ℝ), ∀ z f, Measurable f → A.Adm o f →
      (∀ u, |f u| ≤ Y u) → Limits.weightLaw (A.N z) k (devEvent A k z o f t) ≤
        ENNReal.ofReal (2*Real.exp (-(c*H.eval (A.m z)))) by
    choose! c hc h using hh
    exact ⟨c,fun t ht => ⟨hc t ht,h t ht⟩⟩
  intro t ht
  obtain ⟨p,⟨K,hK,a,ha,he⟩,hp⟩ := h o t ht
  rw [hall,eventually_top] at he
  let c := min (a/2) (Real.log 2*a/(2*K))
  have hc : 0 < c := lt_min (by positivity) (by positivity)
  refine ⟨c,hc,fun z f hf had hb => ?_⟩
  let x := H.eval (A.m z)
  have hx : 0 ≤ x := H.nonneg (Nat.cast_nonneg _)
  by_cases hu : a*x ≤ 2*K
  · have : IsProbabilityMeasure (Limits.weightLaw (A.N z) k) := by
      unfold Limits.weightLaw
      infer_instance
    refine prob_le_one.trans ?_
    rw [← ENNReal.ofReal_one]
    apply ENNReal.ofReal_le_ofReal
    have hh : c*x ≤ Real.log 2 := (mul_le_mul_of_nonneg_right (show c ≤ Real.log 2*a/(2*K) from min_le_right _ _) hx).trans
      ((div_mul_eq_mul_div _ _ _).le.trans ((div_le_iff₀ (by positivity)).2
        (by linarith [mul_le_mul_of_nonneg_left hu (Real.log_nonneg (by norm_num : (1:ℝ) ≤ 2))])))
    change 1 ≤ 2*Real.exp (-(c*x))
    rw [Real.exp_neg,← div_eq_mul_inv,one_le_div (Real.exp_pos _)]
    exact (Real.exp_le_exp.2 hh).trans_eq (Real.exp_log (by norm_num))
  refine (hp z f hf had hb).trans ((he z).trans (ENNReal.ofReal_le_ofReal ?_))
  have hh : c*x ≤ a/2*x := mul_le_mul_of_nonneg_right (min_le_left _ _) hx
  change K*Real.exp (-(a*x)) ≤ 2*Real.exp (-(c*x))
  refine (mul_le_mul_of_nonneg_right (by linarith [Real.add_one_le_exp K] : K ≤ Real.exp K) (Real.exp_pos _).le).trans ?_
  rw [← Real.exp_add]
  exact (Real.exp_le_exp.2 (by linarith : K + -(a*x) ≤ -(c*x))).trans
    (le_mul_of_one_le_left (Real.exp_pos _).le one_le_two)

lemma EnvelopeRate.cost {Y : (Fin k → ℝ) → ℝ} (h : EnvelopeRate A H k Y)
    (o : A.O) {t : ℝ} (ht : 0 < t) :
    ∃ p, Cheap A H p ∧ ∀ z f, Measurable f → A.Adm o f →
      (∀ u, |f u| ≤ Y u) → Limits.weightLaw (A.N z) k (devEvent A k z o f t) ≤ p z := by
  obtain ⟨c,hc⟩ := h o
  exact ⟨_,⟨2,zero_lt_two,c t,(hc t ht).1,Eventually.of_forall fun _ => le_rfl⟩,(hc t ht).2⟩

/-- On logarithmic scales the cost is uniform on each test ball, with no specified power of tolerance. -/
structure EnvelopeTracking (A : Design mat tr σ φ θ) (H : TailScale)
    (G : (j : ℕ) → ((Fin j → ℝ) → ℝ) → Prop) (k : ℕ) : Prop where
  bounded : ∀ L, EnvelopeRate A H k (fun _ => L)
  growth : ∀ Y, Measurable Y → G k Y → EnvelopeRate A H k (fun u => |Y u|)

lemma EnvelopeTracking.fixed (h : EnvelopeTracking A H G k) : FixedTracking A H G k := by
  constructor
  · rintro f hf ⟨L,hl⟩ o ha t ht
    obtain ⟨p,hp,h⟩ := (h.bounded L).cost o ht
    exact (rateClosed_cheap A H).mono (fun z => h z f hf ha hl) hp
  intro f hf hg o ha t ht
  obtain ⟨p,hp,h⟩ := (h.growth f hf hg).cost o ht
  exact (rateClosed_cheap A H).mono (fun z => h z f hf ha (fun _ => le_rfl)) hp

lemma LocalControl.bounded_test (hI : LocalControl A H G R X k)
    {f : (Fin k → ℝ) → ℝ} (hf : Measurable f) (hb : ∃ L, ∀ u, |f u| ≤ L)
    {o : A.O} (ha : A.Adm o f) {δ : ℝ} (hδ : 0 < δ) :
    Typical A H k fun z e => e ∉ devEvent A k z o f δ := by
  unfold Typical
  simp only [not_not, Set.ofPred_mem_eq]
  exact hI.tests.bounded _ hf hb o ha δ hδ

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

/-- Uniform weighted Gaussian comparison, with the constant weight as the bounded-test case. -/
private lemma uniform_smoothing {ι : Type} [Fintype ι]
    (ν : Measure (Fin k → ℝ)) [IsProbabilityMeasure ν] {L η s : ℝ} (hL : 0 < L)
    (a : EuclideanSpace ℝ ι) (hs : 0 < s) (hη : 0 < η)
    (v : (Fin k → ℝ) → EuclideanSpace ℝ ι) (hv : Measurable v) :
    ∃ δ > (0:ℝ), ∃ g : (Fin k → ℝ) → ℝ, Measurable g ∧ (∃ K, ∀ u, |g u| ≤ K) ∧
      (∀ u w, v u = v w → g u = g w) ∧ (∫ u, g u ∂ν) < η ∧
      ∀ f : (Fin (k+1) → ℝ) → ℝ, Measurable f → (∀ u, |f u| ≤ L) →
      ∀ b : EuclideanSpace ℝ ι, ∀ t, ‖b-a‖ < δ → |t-s| < δ → ∀ u,
        |rowSmooth f u ⟪b,v u⟫ t - rowSmooth f u ⟪a,v u⟫ s| ≤ g u := by
  let W := ‖a‖+s+1
  have hw : s+1 ≤ W := by
    unfold W
    linarith [norm_nonneg a]
  obtain ⟨K,hK,hcomp⟩ := weighted_kernel_min 0 1 L (s/2) W le_rfl le_rfl hL (half_pos hs) (by linarith)
  let r := fun u => 1+‖v u‖
  let g := fun (n : ℕ) u => K*min 1 ((1/((n:ℝ)+1))*r u)
  have hm (n) : Measurable (g n) := by
    unfold g r
    fun_prop
  have hg (n u) : |g n u| ≤ K := by
    unfold g r
    rw [abs_of_nonneg (by positivity)]
    exact mul_le_of_le_one_right hK.le (min_le_left _ _)
  have he : Tendsto (fun n => ∫ u, g n u ∂ν) atTop (𝓝 0) := by
    rw [← integral_zero _ _ (μ := ν)]
    refine tendsto_integral_of_dominated_convergence (fun _ => K)
      (fun n => (hm n).aestronglyMeasurable) (integrable_const _)
      (fun n => ae_of_all _ fun u => by
        rw [Real.norm_eq_abs]
        exact hg n u)
      (ae_of_all _ fun u => ?_)
    have ht := (tendsto_one_div_add_atTop_nhds_zero_nat (𝕜 := ℝ)).mul_const (r u)
    simpa only [zero_mul,min_eq_right zero_le_one,mul_zero] using
      (tendsto_const_nhds (x := (1:ℝ)) |>.min ht).const_mul K
  obtain ⟨n,hn⟩ := (he.eventually_lt_const hη).exists
  let δ := min (min 1 (s/2)) (1/((n:ℝ)+1))
  have hd : 0 < δ := by
    unfold δ
    positivity
  have h₁ : δ ≤ 1 := (min_le_left _ _).trans (min_le_left _ _)
  have h₂ : δ ≤ s/2 := (min_le_left _ _).trans (min_le_right _ _)
  refine ⟨δ,hd,g n,hm n,⟨K,hg n⟩,fun u w hw => by simp only [g,r,hw],hn,?_⟩
  intro f hf hb b t ha ht u
  have hr : 1 ≤ r u := le_add_of_nonneg_right (norm_nonneg _)
  have hau : ‖b‖ ≤ W := by
    unfold W
    linarith [norm_le_norm_add_norm_sub' b a]
  have hbound (w : EuclideanSpace ℝ ι) (h : ‖w‖ ≤ W) : |⟪w,v u⟫| ≤ W*(r u)^(1:ℝ) := by
    rw [Real.rpow_one]
    exact (abs_real_inner_le_norm _ _).trans (mul_le_mul h (le_add_of_nonneg_left zero_le_one)
      (norm_nonneg _) ((norm_nonneg _).trans h))
  have hh := abs_lt.1 ht
  have hx := hcomp _ hr (1/((n:ℝ)+1)) (by positivity) _ (measurable_section hf u)
    (fun y => by simpa only [Real.rpow_zero,mul_one] using hb (Fin.snoc (α := fun _ => ℝ) u y))
    _ _ t s (hbound b hau) (hbound a (by
      unfold W
      linarith)) ⟨by linarith,by linarith⟩
    ⟨by linarith,by linarith⟩ (by
      rw [Real.rpow_one,← inner_sub_left]
      have h := (abs_real_inner_le_norm (b-a) (v u)).trans
        (mul_le_mul_of_nonneg_right ha.le (norm_nonneg _))
      refine le_trans ?_ (mul_le_mul_of_nonneg_right (show δ ≤ 1/((n:ℝ)+1) from min_le_right _ _)
        (zero_le_one.trans hr))
      unfold r
      linarith)
  simpa only [rowSmooth,g,zero_add,Real.rpow_zero,Real.rpow_one] using hx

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
lemma bounded_center (hφ : ∀ a, Measurable (φ a))
    {Tc : (k : ℕ) → ((Fin k → ℝ) → ℝ) → Prop}
    (hT : TestClass mat tr σ φ θ Tc) (hI : LocalControl A H G R X k)
    (hB : StageBudget A H G R X k)
    (hq : 0 < qStar mat tr σ φ (limLaw mat tr σ φ θ k))
    {L η : ℝ} (hL : 0 < L) (hη : 0 < η) :
    let ν := limLaw mat tr σ φ θ k
    let SX := retained mat tr σ φ ν (cls mat tr k)
    let SU := retained mat tr σ φ ν (oppClass mat tr k)
    Typical A H k fun z e => PositivePrefix A k z e →
      ∀ f : (Fin (k+1) → ℝ) → ℝ, Measurable f → (∀ u, |f u| ≤ L) →
      e ∉ devEvent A k z (A.oOut k) (smoothStar mat tr σ φ θ ν f) η →
      let u := prefixRows A k z e
      let s := gsNrm (cls mat tr) (GenX.xin (A.X z) u) k
      let m := condMean mat tr (A.X z) SX SU e
      |winAvg (A.r z (A.oOut k)) (fun i => rowSmooth f (u i) (m i) s) -
        ∫ y, f y ∂limLaw mat tr σ φ θ (k+1)| ≤ 4*η := by
  intro ν SX SU
  have : IsProbabilityMeasure ν := isProbabilityMeasure_limLaw hφ k
  let a := regCoef mat tr σ φ ν (cStar mat tr σ φ ν) (dStar mat tr σ φ θ ν)
  let v := regVec mat tr σ φ ν
  let s := Real.sqrt (qStar mat tr σ φ ν)
  obtain ⟨δ,hd,g,hg,hgL,hgc,hgη,hcomp⟩ := uniform_smoothing ν hL a
    (Real.sqrt_pos.2 hq) hη v (measurable_regVec hφ)
  have had : A.Adm (A.oOut k) g := fun u w h => hgc u w (regVec_congr A ν h)
  have ht' := hI.bounded_test hg hgL had hη
  have hi (t a : ℕ) : Integrable (fun u => eg u t * inp σ φ k a u) ν :=
    hT.integrable ((measurable_eg k t).mul (measurable_inp hφ k a)) (hT.mul_mem (hT.eg_mem t) (hT.inp_mem a))
  have he := (regCoef_star_eq_coefF (mat := mat) (tr := tr) (θ := θ) hi).symm
  refine (ht'.and (hI.parameters hφ hT hB.gramTests hB.cross hd)).mono ?_
  intro z e h hp f hf hb hF
  let F := smoothStar mat tr σ φ θ ν f
  obtain ⟨_,_,hμ⟩ := bounded_smoothing (mat := mat) (tr := tr) (σ := σ) (θ := θ) hφ hf hb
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
    (lt_of_not_mem_devEvent hF) (lt_of_not_mem_devEvent h.1) hgη ?_
  intro i hi
  have hmean : m i = ⟪b, v (u i)⟫ := by
    apply condMean_eq_inner
    intro j hj
    rw [xin_opp z u (mem_retained_iff.1 hj).2.1,ite_eq_left hi]
  unfold K
  rw [hmean]
  exact (hcomp f hf hb b t hcoef hscale (u i)).trans (le_add_of_nonneg_right hη.le)

end TensorEngine.Programs.Measurable
