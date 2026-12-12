import TensorEngine.Proofs.BorelFeedback.VarDim.ConditionalWindowKernel
import TensorEngine.Proofs.BorelFeedback.VarDim.ReferenceWindowSmooth
import TensorEngine.Proofs.BorelFeedback.VarDim.PositiveEventGeometry
import TensorEngine.Proofs.Programs.Measurable.ParamEvent

open Set Finset Filter MeasureTheory ProbabilityTheory
open scoped ENNReal Topology Classical Matrix

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k : ℕ}
variable (P : Program C M L) (v : Convention) (p : Scales) (F : Filter (PosProfile C))

variable {P v p F} {q : StagePolicy L} {D : WindowFamily C L}

/-- Six-term smoothing transfer of the conditional mean, using the class-masked oscillation bounds. -/
lemma positive_window_bias (hD : WindowRateAlgebra D) (hLift : ProfileRatesLift F D) (h : Valid P p q K) (hl : ActiveLimits P v p F K)
    (hk : k < K) (hp : 0 < P.pivot p k) (hs : FamilyInvariant (D := D) P v p (fun _ => PolyBounded) q k) (hb : FamilySeedRates P v p D q k)
    (T : FamilyPositiveWindow D P v p q k)
    {g : Row (Fintype.card ↑(classPos P p (k+1) (P.outputClass k))) → ℝ}
    (hm : Measurable g) (hg : PolyBounded g) :
    ∀ ε > (0 : ℝ), familyResRate D fun n => T.event n ∩ {E |
      ε ≤ |windowConditionalMean (D := D) (P := P) (p := p) (v := v) (P.outputClass k) g n E -
          ∫ u, g u ∂classPosLaw P p (k+1) (P.outputClass k)|} := by
  intro ε hε
  let c := P.outputClass k
  let J := sameBasis P p k
  let U := oppBasis P p k
  let c₀ := referenceRegCoef P p k
  let s₀ := √(P.pivot p k)
  have hs₀ : 0 < s₀ := Real.sqrt_pos.2 hp
  let g' := g ∘ classPositiveJoin (P := P) (p := p) hp (rfl : P.outputClass k = c)
  let f := referenceWindowTest P p k g'
  let F' (z : Row (Fintype.card ↑(featureWindow P p k)) × ℝ) := g' (Fin.snoc z.1 z.2)
  have hgm : Measurable g' := hm.comp (measurable_classPositiveJoin hp rfl)
  have hgp : PolyBounded g' := hg.comp _ (norm_classPositiveJoin_le hp rfl)
  obtain ⟨A,hA,d,hG⟩ := hgp.exists_nonneg
  have hFm : Measurable F' := hgm.comp (measurable_snoc _)
  have hF (u : Row (Fintype.card ↑(featureWindow P p k))) (z : ℝ) :
      |F' (u,z)| ≤ A*(1+‖u‖+|z|)^d :=
    (hG _).trans (mul_le_mul_of_nonneg_left
      (pow_le_pow_left₀ (by positivity) (by linarith [norm_snoc_le u z]) _) hA)
  have hf := referenceWindowTest_admitted h hk hp hgm hgp
  have hCenter := referenceWindowTest_limit (valid_jointBorel h) hk hp hm
    ((valid_polynomial_population h (Nat.succ_le_iff.2 hk)).integrable
      (hm.comp (measurable_pick _)).aestronglyMeasurable (hg.comp _ (norm_pick_le_reduced _)))
  let K₁ : ℝ := 1+(J.card : ℝ)+U.card
  let K₂ := (‖c₀‖+2)*K₁
  have hK₁ : 0 ≤ K₁ := by dsimp [K₁]; positivity
  have hK₂ : 0 ≤ K₂ := mul_nonneg (by positivity) hK₁
  let L₀ := smoothConstant A d (s₀/2) (2*s₀)*(K₁+2)*(2^d+K₂^d+K₁^d+1)
  have hL₀ : 0 ≤ L₀ := by
    dsimp only [L₀]
    exact mul_nonneg (mul_nonneg (smoothConstant_nonneg' hA (half_pos hs₀) (by positivity) _) (by positivity))
      (by positivity)
  obtain ⟨H,hH,T₀,hT₀,hT₀r,hPow⟩ := feature_energy_cutoff hD h hk hs T.event T.measurable T.subset (d+1)
  let δ := min (min 1 (s₀/4)) (ε/(4*(1+L₀)*(1+H)))
  have hδ : 0 < δ := lt_min (lt_min one_pos (by positivity)) (by positivity)
  have hδ₁ : δ ≤ 1 := (min_le_left _ _).trans (min_le_left _ _)
  have hδq : δ ≤ s₀/4 := (min_le_left _ _).trans (min_le_right _ _)
  let ℓ := min (1/2) (δ/(2+s₀))
  have hℓ : 0 < ℓ := lt_min (by norm_num) (by positivity)
  obtain ⟨S,hS⟩ := hs.1
  obtain ⟨B,hB⟩ := family_frame_window_event_of_seeds hD hLift h.facts hl hk hℓ S hS hb
  obtain ⟨T₁,hT₁,hT₁r,hRegression⟩ := family_frame_regression_cutoff hD hLift h.facts hl hk hb B δ hδ
  let R := fun z => familyRestrict (P := P) (v := v) (p := p) D q z k
  let Z (z : D.Index) (E : Fin (Width (D.profile z)) → Row k) :=
    let G := familyResampled (P := P) (v := v) D z E
    let t := P.scalarsWith (D.profile z) (D.seed z) G
    winAvg ((D.profile z).1 c) (fun i => f (P.mask c (G i),t))
  let μ := P.realLimit p c f
  have hup : familyResRate D (fun z => R z ∩ {E | ε/2 ≤ |Z z E-μ|}) :=
    family_window_transfer hD h hk.le hs c hf (ε/2) (half_pos hε)
  rw [← hCenter]
  apply family_resRate_mono hD _ (family_resRate_union hD (family_resRate_union hD
    (family_resRate_union hD B.rare hT₁r) hT₀r) hup)
  rintro z E ⟨hE,hBad⟩
  by_contra hno
  have hE_B : E ∈ B.event z := by
    by_contra hn
    exact hno (Or.inl (Or.inl (Or.inl ⟨T.subset z hE,hn⟩)))
  have hE₁ : E ∈ T₁ z := by
    by_contra hn
    exact hno (Or.inl (Or.inl (Or.inr ⟨hE_B,hn⟩)))
  have hE₀ : E ∈ T₀ z := by
    by_contra hn
    exact hno (Or.inl (Or.inr ⟨hE,hn⟩))
  have hFrozen : |Z z E-μ| < ε/2 := lt_of_not_ge fun hh => hno (Or.inr ⟨T.subset z hE,hh⟩)
  let n := D.profile z
  let X : GenX.InMap := P.paddedWith v n (D.seed z)
  let x := familyInput (P := P) (v := v) D z E
  let G := familyResampled (P := P) (v := v) D z E
  let t := P.scalarsWith n (D.seed z) G
  let a := condMean P.mat P.tr X J U E
  let σ := condScale P.mat P.tr X U E
  let a₀ (i : Fin (Width n)) := featureMean P p k (P.coef p k) (P.stein p k) (G i,t)
  let W (i : Fin (Width n)) := featureEnergy P p k (G i,t)
  obtain ⟨hRcoef,hRs⟩ := hRegression z E hE₁
  change |gsNrm (cls P.mat P.tr) x k-s₀| < δ at hRs
  have hCO : ‖familyRegCoef (D := D) (P := P) (p := p) (v := v) z E - c₀‖ ≤ δ := by
    rw [dist_eq_norm] at hRcoef
    exact hRcoef.le
  have hCN : ‖familyRegCoef (D := D) (P := P) (p := p) (v := v) z E‖ ≤ ‖c₀‖+1 :=
    (norm_le_norm_add_norm_sub' _ c₀).trans (by linarith [hCO.trans hδ₁])
  have hGs₀ : 0 ≤ gsNrm (cls P.mat P.tr) x k := Real.sqrt_nonneg _
  have hGs : gsNrm (cls P.mat P.tr) x k ≤ s₀+1 := by
    change |gsNrm (cls P.mat P.tr) x k-s₀| < δ at hRs
    linarith [le_abs_self (gsNrm (cls P.mat P.tr) x k-s₀), hRs.le.trans hδ₁]
  have hSig (i : Fin (Width n)) : |σ i-s₀| ≤ 2*δ := by
    let lev := projU x U i i
    have hlev : lev ≤ ℓ := B.leverage z E hE_B i
    have hlev₀ : 0 ≤ lev := projU_diag_nonneg (B.frame z E hE_B).oppUnit i
    have hlev₁ : lev ≤ 1 := hlev.trans ((min_le_left _ _).trans (by norm_num))
    have hσ := abs_mul_sqrt_sub_le (s₀ := s₀) hGs₀ hlev₀ hlev₁
    have hre : gsNrm (cls P.mat P.tr) x k * lev ≤ δ := by
      calc
        _ ≤ (s₀+1)*(δ/(2+s₀)) := mul_le_mul hGs (hlev.trans (min_le_right _ _)) hlev₀ (by positivity)
        _ ≤ δ := by
          have hs' : 0 < 2+s₀ := by positivity
          rw [← mul_div_assoc,div_le_iff₀ hs']
          nlinarith [hδ.le]
    change |gsNrm (cls P.mat P.tr) x k * √(1-lev)-s₀| ≤ 2*δ
    linarith
  have hScale (i : Fin (Width n)) : σ i ∈ Set.Icc (s₀/2) (2*s₀) := by
    exact ⟨by linarith [neg_abs_le (σ i-s₀),hSig i],by linarith [le_abs_self (σ i-s₀),hSig i]⟩
  have hScentre : s₀ ∈ Set.Icc (s₀/2) (2*s₀) := ⟨by linarith,by linarith⟩
  have hPt (i : Fin (Width n)) (hi : i.val < n.1 c) :
      |(∫ y, windowConditionalTest (D := D) (P := P) (p := p) (v := v) c g z E i y ∂gaussianReal 0 1) -
        f (P.mask c (G i),t)| ≤ δ*L₀*(W i)^(d+1) := by
    let u := pick (classPos P p k c) (G i)
    have h₁ : |a i-a₀ i| ≤ δ*K₁*W i :=
      (active_condMean_sub_bound (D := D) hl hk (P.coef p k) (P.stein p k) z E i hi).trans
        (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right hCO hK₁) (zero_le_one.trans (featureEnergy_one_le _)))
    have h₂ : |a₀ i| ≤ K₂*W i := by
      have ha := (active_condMean_bound (D := D) hl hk z E i hi).trans
        (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right hCN hK₁) (zero_le_one.trans (featureEnergy_one_le _)))
      have hδK : δ*K₁*W i ≤ K₁*W i := by
        exact mul_le_mul_of_nonneg_right (by simpa only [one_mul] using mul_le_mul_of_nonneg_right hδ₁ hK₁)
          (zero_le_one.trans (featureEnergy_one_le _))
      have ht := abs_sub (a i) (a i-a₀ i)
      rw [show a i-(a i-a₀ i)=a₀ i by ring] at ht
      dsimp only [K₂]
      nlinarith [ht,ha,h₁.trans hδK]
    have hL := window_smooth_error_le hFm d hA hF (half_pos hs₀) (by positivity)
      (hScale i) hScentre hK₁ hK₂ hδ.le hδ₁ (featureEnergy_one_le _)
      u (a i) (a₀ i) (featureEnergy_reduced_norm (P := P) (p := p) (G i,t)) h₂ h₁ (hSig i)
    have hEq : (∫ y, windowConditionalTest (D := D) (P := P) (p := p) (v := v) c g z E i y ∂gaussianReal 0 1) =
        smooth F' u (a i) (σ i) := by
      apply integral_congr_ae
      refine ae_of_all _ fun y => ?_
      change g (pick (classPos P p (k+1) c) (Fin.snoc (G i) (a i+σ i*y))) = _
      rw [pick_classPositive_snoc hp rfl]
      rfl
    rw [hEq,show f (P.mask c (G i),t) = f (G i,t) from referenceWindowTest_mask _ _ _]
    exact hL
  have ha : |windowConditionalMean (D := D) (P := P) (p := p) (v := v) c g z E - Z z E| ≤
      (winAvg (n.1 c) (fun i => (W i)^(d+1)))*(δ*L₀) := by
    change |winAvg (n.1 c) _ - winAvg (n.1 c) _| ≤ _
    rw [← winAvg_sub,← winAvg_mul_const]
    exact (abs_winAvg_le _ _).trans (winAvg_mono _ fun i hi => (hPt i hi).trans_eq (mul_comm _ _))
  have hSmall : |windowConditionalMean (D := D) (P := P) (p := p) (v := v) c g z E-Z z E| ≤ ε/2 := by
    refine ha.trans ((mul_le_mul_of_nonneg_right (hPow z E hE₀) (by positivity)).trans ?_)
    have hδ' := min_le_right (min 1 (s₀/4)) (ε/(4*(1+L₀)*(1+H)))
    have hF' : δ*(4*(1+L₀)*(1+H)) ≤ ε := (le_div_iff₀ (by positivity)).1 hδ'
    have hMul : H*(δ*L₀) ≤ δ*(1+L₀)*(1+H) := by
      nlinarith [mul_nonneg hδ.le hH,mul_nonneg hδ.le hL₀]
    linarith
  have hBig : ε ≤ |windowConditionalMean (D := D) (P := P) (p := p) (v := v) c g z E - μ| := hBad
  linarith [abs_sub_le (windowConditionalMean (D := D) (P := P) (p := p) (v := v) c g z E) (Z z E) μ]


end TensorEngine.BorelFeedback.VarDim
