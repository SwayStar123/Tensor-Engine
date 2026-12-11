import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.GaussianTilt
import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.LikelihoodBounds

open MeasureTheory ProbabilityTheory
open scoped Matrix ENNReal ProbabilityTheory

noncomputable section

namespace TensorEngine.Programs.OuterNG.Transcript

variable {A X : Type*} [Fintype A] [DecidableEq A] [MeasurableSpace X]

def observedScore (P : Matrix A A ℝ) (G : A → ℝ) (e : A) : ℝ := P.mulVec G e

private lemma observed_score_mgf_lintegral (q : Queries A X) (x : X) (m : A → ℝ) {b : ℝ} (hb : 0 < b)
    (k : ℕ) (e : A) (t : ℝ) :
    (∫⁻ G, let P := projection q x k (observe q x (m + b • G) k)
           ENNReal.ofReal (Real.exp (t * observedScore P G e - t^2*leverageOf P e/2))
      ∂stdG A) = 1 := by
  let s := fun G => observe q x (m+b • G) k
  let L := fun h => projection q x k h
  let a := measuredPart q x m b k
  let W := fun h => Real.exp (t * a h e - t^2 * leverageOf (L h) e / 2)
  have hs : Measurable s := (measurable_observe q k).comp (measurable_const.prodMk
    (measurable_const.add ((measurable_id : Measurable (id : (A → ℝ) → A → ℝ)).const_smul b)))
  have hP (i j) : Measurable fun G => L (s G) i j :=
    ((measurable_pi_apply j).comp ((measurable_pi_apply i).comp
      (measurable_projection q k))).comp (measurable_const.prodMk hs)
  have hAe : ∀ G, a (s G) = (L (s G)).mulVec G := fun G => measuredPart_eq q x m G hb k
  have ha : Measurable a := (measurable_measuredPart q b k).comp (measurable_const.prodMk
    (measurable_const.prodMk measurable_id))
  have hL (i j) : Measurable fun h => L h i j :=
    ((measurable_pi_apply j).comp ((measurable_pi_apply i).comp
      (measurable_projection q k))).comp (measurable_const.prodMk measurable_id)
  have hl : Measurable fun h => leverageOf (L h) e := by
    exact measurable_dot (measurable_mv hL measurable_const) (measurable_mv hL measurable_const)
  have hW : Measurable W := (((measurable_pi_apply e).comp ha).const_mul t |>.sub
    ((hl.const_mul (t^2)).div_const 2)).exp
  let F := fun z : (Fin k → ℝ) × (A → ℝ) =>
    ENNReal.ofReal (Real.exp (t*z.2 e - t^2/2))
  have hfe : Measurable fun z : (Fin k → ℝ) × (A → ℝ) => z.2 e :=
    (measurable_pi_apply e).comp measurable_snd
  have hF : Measurable F := (((hfe.const_mul t).sub_const (t^2/2)).exp).ennreal_ofReal
  have hi := adaptive_lintegral q x m hb k hF
  have hinner (h : Fin k → ℝ) :
      (∫⁻ Z, F (h, a h+(residual q x k h).mulVec Z) ∂stdG A) = ENNReal.ofReal (W h) := by
    let Q := residual q x k h
    let E : A → ℝ := Pi.single e 1
    let d := Q.mulVec E
    obtain ⟨hP',hPP,_⟩ := projection_spec q x k h
    have hPcomp := projection_complement hP' hPP e
    obtain ⟨hQ,_,_,hlq,_⟩ := hPcomp
    change Q.transpose = Q at hQ
    change dotProduct d d + leverageOf (L h) e = 1 at hlq
    have hcoord (Z : A → ℝ) : (Q.mulVec Z) e = dotProduct d Z := by
      rw [show d = Q.mulVec E from rfl,←dot_comm_mulVec hQ,single_dotProduct,one_mul]
    have hpoint (Z : A → ℝ) : F (h,a h+Q.mulVec Z) = ENNReal.ofReal (W h) *
        ENNReal.ofReal (Real.exp (t*dotProduct d Z-t^2*dotProduct d d/2)) := by
      rw [← ENNReal.ofReal_mul (Real.exp_nonneg _)]
      change ENNReal.ofReal (Real.exp (t*((a h) e+(Q.mulVec Z) e)-t^2/2)) = _
      rw [hcoord,←Real.exp_add]
      congr 2
      nlinarith [congrArg (fun y : ℝ => t^2*y) hlq]
    change (∫⁻ Z, F (h,a h+Q.mulVec Z) ∂stdG A) = _
    simp_rw [hpoint]
    rw [lintegral_const_mul' _ _ ENNReal.ofReal_ne_top,stdG_tilt_lintegral,mul_one]
  have hi' : (∫⁻ G, F (s G,G) ∂stdG A) =
      ∫⁻ h, ENNReal.ofReal (W h) ∂(stdG A).map s :=
    hi.trans (lintegral_congr hinner)
  have hleft : (∫⁻ Z, F (s Z,Z) ∂stdG A) = 1 := by
    simpa [F,s,single_dotProduct] using
      stdG_tilt_lintegral (Pi.single e 1 : A → ℝ) t
  have hlint : (∫⁻ G, ENNReal.ofReal (W (s G)) ∂stdG A) = 1 := by
    rw [← lintegral_map hW.ennreal_ofReal hs,←hi',hleft]
  simpa only [W,hAe,observedScore,L,s] using hlint

private lemma measurable_scores (q : Queries A X) (x : X) (m : A → ℝ) (b : ℝ) (k : ℕ) (e : A) :
    let s := fun G => observe q x (m+b • G) k
    Measurable s ∧
      Measurable (fun G => observedScore (projection q x k (s G)) G e) ∧
      Measurable (fun G => leverageOf (projection q x k (s G)) e) := by
  let s := fun G => observe q x (m+b • G) k
  have hs : Measurable s := (measurable_observe q k).comp (measurable_const.prodMk
    (measurable_const.add ((measurable_id : Measurable (id : (A → ℝ) → A → ℝ)).const_smul b)))
  have hP (i j) : Measurable fun G => projection q x k (s G) i j :=
    ((measurable_pi_apply j).comp ((measurable_pi_apply i).comp
      (measurable_projection q k))).comp (measurable_const.prodMk hs)
  exact ⟨hs,(measurable_pi_apply e).comp (measurable_mv hP measurable_id),
    measurable_dot (measurable_mv hP measurable_const) (measurable_mv hP measurable_const)⟩

lemma observed_score_mgf (q : Queries A X) (x : X) (m : A → ℝ) {b : ℝ} (hb : 0 < b)
    (k : ℕ) (e : A) (t : ℝ) :
    (∫ G, let P := projection q x k (observe q x (m + b • G) k)
          Real.exp (t * observedScore P G e - t^2 * leverageOf P e / 2)
      ∂stdG A) = 1 := by
  let s := fun G => observe q x (m+b • G) k
  let F := fun G => Real.exp (t * observedScore (projection q x k (s G)) G e -
    t^2 * leverageOf (projection q x k (s G)) e / 2)
  obtain ⟨_,hz,hl⟩ := measurable_scores q x m b k e
  have hf : Measurable F := (((hz.const_mul t).sub ((hl.const_mul (t^2)).div_const _)).exp)
  have hlint : (∫⁻ G, ENNReal.ofReal (F G) ∂stdG A) = 1 := observed_score_mgf_lintegral q x m hb k e t
  have hi : Integrable F (stdG A) := by
    refine ⟨hf.aestronglyMeasurable, ?_⟩
    rw [hasFiniteIntegral_iff_enorm]
    have hF0 (G : A → ℝ) : 0 ≤ F G := Real.exp_nonneg _
    simp_rw [Real.enorm_of_nonneg (hF0 _),hlint]
    exact ENNReal.one_lt_top
  have h := ofReal_integral_eq_lintegral_ofReal hi (ae_of_all _ fun _ => Real.exp_nonneg _)
  rw [hlint] at h
  exact (ENNReal.ofReal_eq_ofReal_iff (integral_nonneg (fun _ => Real.exp_nonneg _)) zero_le_one).1 (by simpa using h)

/-- Translation of the coordinate mean at fixed mark and base mean; the test uses (x₀,Y) only. -/
lemma integral_fibre_shift (q : Queries A X) (x : X) (m : A → ℝ) {b : ℝ} (hb : 0 < b)
    (k : ℕ) (e : A) (v : ℝ) {F : X × (A → ℝ) → ℝ} (hF : Measurable F)
    (hpoly : ∃ C : ℝ, ∃ d : ℕ, ∀ Y, |F (x, Y)| ≤ C * (1 + ‖Y‖)^d) :
    (∫ G, F (x, m + v • Pi.single e 1 + b • G) ∂stdG A) =
      ∫ G, let Y := m + b • G
           let h := observe q x Y k
           let P := projection q x k h
           likelihood b (observedScore P G e) (leverageOf P e) v *
             F (x, Y + v • (residual q x k h).mulVec (Pi.single e 1))
        ∂stdG A := by
  let s := fun G => observe q x (m+b • G) k
  let P := fun h => projection q x k h
  let Q := fun h => residual q x k h
  let a := measuredPart q x m b k
  let E : A → ℝ := Pi.single e 1
  let t := v/b
  let φ := fun Y => F (x,Y)
  let f := fun G => φ (m + b • G)
  let w := fun h => likelihood b (a h e) (leverageOf (P h) e) v
  obtain ⟨C,D,hCD⟩ := hpoly
  have hC : 0 ≤ C := by
    have h := hCD (0 : A → ℝ)
    simpa using (abs_nonneg _).trans h
  have hφ : Measurable φ := hF.comp (measurable_const.prodMk measurable_id)
  have hf : Measurable f := hφ.comp (measurable_const.add (measurable_id.const_smul b))
  have hft : ∀ G, |f G| ≤ (C*(1+‖m‖+|b|)^D)*(1+‖G‖)^D := by
    intro G
    simpa only [zero_smul, add_zero, abs_zero] using
      affine_poly_bound hC hCD m G 0 b 0 (by simp)
  have hσ : Measurable s := (measurable_observe q k).comp (measurable_const.prodMk
    (measurable_const.add ((measurable_id : Measurable (id : (A → ℝ) → A → ℝ)).const_smul b)))
  have hL (i j) : Measurable fun h => P h i j :=
    ((measurable_pi_apply j).comp ((measurable_pi_apply i).comp
      (measurable_projection q k))).comp (measurable_const.prodMk measurable_id)
  have hQ (i j) : Measurable fun h => Q h i j := measurable_const.sub (hL i j)
  have ha : Measurable a := (measurable_measuredPart q b k).comp (measurable_const.prodMk
    (measurable_const.prodMk measurable_id))
  have hl : Measurable fun h => leverageOf (P h) e :=
    measurable_dot (measurable_mv hL measurable_const) (measurable_mv hL measurable_const)
  have hw : Measurable w := by
    unfold w likelihood
    exact ((((measurable_pi_apply e).comp ha).const_mul v |>.div_const b).sub
      ((hl.const_mul (v^2)).div_const (2*b^2))).exp
  have hA (G : A → ℝ) : a (s G) = (P (s G)).mulVec G := measuredPart_eq q x m G hb k
  have hstep (G : A → ℝ) : m + b • (G + t • E) = m + v • E + b • G := by
    have ht : b*t = v := by dsimp [t]; field_simp
    rw [smul_add, smul_smul, ht]
    abel
  have htd : dotProduct E E = 1 := by simp [E,single_dotProduct]
  have hEt (G : A → ℝ) : dotProduct E G = G e := by simp [E,single_dotProduct]
  let F₁ := fun z : (Fin k → ℝ) × (A → ℝ) =>
    f z.2 * Real.exp (t * z.2 e - t^2 / 2)
  have hcoord : Measurable fun z : (Fin k → ℝ) × (A → ℝ) => z.2 e :=
    (measurable_pi_apply e).comp measurable_snd
  have hExp : Measurable fun z : (Fin k → ℝ) × (A → ℝ) => Real.exp (t*z.2 e - t^2/2) :=
    ((hcoord.const_mul t).sub_const (t^2/2)).exp
  have hF₁ : Measurable F₁ := (hf.comp measurable_snd).mul hExp
  have hF₁I : Integrable (fun G => F₁ (s G,G)) (stdG A) := by
    have h := integrable_gaussian_tilted hf (show 0 ≤ C*(1+‖m‖+|b|)^D by positivity) D hft E t
    rw [htd] at h
    simpa only [F₁,hEt,mul_one] using h
  let F₂ := fun z : (Fin k → ℝ) × (A → ℝ) =>
    w z.1 * φ (m+b • z.2+v • (Q z.1).mulVec E)
  have hF₂ : Measurable F₂ := (hw.comp measurable_fst).mul (hφ.comp
    ((measurable_const.add (measurable_snd.const_smul b)).add
      ((measurable_mv (fun i j => (hQ i j).comp measurable_fst) measurable_const).const_smul v)))
  have hF₂I : Integrable (fun G => F₂ (s G,G)) (stdG A) := by
    refine integrable_gaussian_growth (hF₂.comp (hσ.prodMk measurable_id)) (C*(1+‖m‖+|b|+|v|)^D)
      (|v/b| *(∑ _ : A, (1 : ℝ))) D (by positivity) (by positivity) fun G => ?_
    let L := P (s G)
    have hP := projection_spec q x k (s G)
    have hPcomp := projection_complement hP.1 hP.2.1 e
    have hl0 : 0 ≤ leverageOf L e := Finset.sum_nonneg fun _ _ => mul_self_nonneg _
    have hed : ‖(Q (s G)).mulVec E‖ ≤ 1 := hPcomp.2.2.2.2
    have hu : (L.mulVec G) e = dotProduct (L.mulVec E) G := by
      rw [← dot_comm_mulVec hP.1,show E = Pi.single e 1 from rfl,single_dotProduct,one_mul]
    have hLe : ∀ i : A, |L.mulVec E i| ≤ 1 := by
      intro i
      have hdiag := hPcomp.2.2.2.1
      have hh : (L.mulVec E i)^2 ≤ leverageOf L e := by
        unfold leverageOf dotProduct
        simpa [E,pow_two] using (Finset.single_le_sum
          (f := fun j => L.mulVec E j * L.mulVec E j) (fun j _ => mul_self_nonneg _) (Finset.mem_univ i))
      rw [←show |(1 : ℝ)| = 1 from abs_one,←sq_le_sq]
      change dotProduct ((Q (s G)).mulVec E) ((Q (s G)).mulVec E) + leverageOf L e = 1 at hdiag
      have hp0 : 0 ≤ dotProduct ((Q (s G)).mulVec E) ((Q (s G)).mulVec E) :=
        Finset.sum_nonneg fun _ _ => mul_self_nonneg _
      nlinarith
    have hα : |(L.mulVec G) e| ≤ (∑ _ : A, (1 : ℝ)) * (∑ i, |G i|) := by
      rw [hu]
      exact (dot_abs_le (L.mulVec E) G).trans
        (mul_le_mul_of_nonneg_right (Finset.sum_le_sum fun i _ => hLe i)
          (Finset.sum_nonneg fun i _ => abs_nonneg _))
    have hwt : w (s G) ≤ Real.exp ((|v/b| *(∑ _ : A, (1 : ℝ))) * (∑ i, |G i|)) := by
      apply Real.exp_le_exp.2
      change v * a (s G) e / b - v^2 * leverageOf L e / (2*b^2) ≤ _
      rw [hA, mul_div_right_comm]
      calc
        _ ≤ (v/b) * (L.mulVec G) e := sub_le_self _ (by positivity)
        _ ≤ |(v/b) * (L.mulVec G) e| := le_abs_self _
        _ ≤ _ := by rw [abs_mul,mul_assoc]; exact mul_le_mul_of_nonneg_left hα (abs_nonneg _)
    change |w (s G) * φ (m+b • G+v • (Q (s G)).mulVec E)| ≤ _
    have hw0 : 0 ≤ w (s G) := Real.exp_nonneg _
    rw [abs_mul,abs_of_nonneg hw0,mul_comm (w (s G))]
    exact mul_le_mul (affine_poly_bound hC hCD m G _ b v hed) hwt (Real.exp_nonneg _) (by positivity)
  have hi₁ := adaptive_integral q x m hb k hF₁ hF₁I
  have hi₂ := adaptive_integral q x m hb k hF₂ hF₂I
  have hinner (h : Fin k → ℝ) :
      (∫ Z, F₁ (h, a h + (Q h).mulVec Z) ∂stdG A) =
       ∫ Z, F₂ (h, a h + (Q h).mulVec Z) ∂stdG A := by
    let d := (Q h).mulVec E
    have hP := projection_spec q x k h
    obtain ⟨hQ',_,hQd,hD,_⟩ := projection_complement hP.1 hP.2.1 e
    change (Q h).transpose = Q h at hQ'
    change (Q h).mulVec d = d at hQd
    change dotProduct d d + leverageOf (P h) e = 1 at hD
    have hcoord (Z : A → ℝ) : (Q h).mulVec Z e = dotProduct d Z := by
      rw [show d = _ from rfl,←dot_comm_mulVec hQ',show E = Pi.single e 1 from rfl,single_dotProduct,one_mul]
    let f₀ := fun Z => f (a h+(Q h).mulVec Z)
    have hf₀ : Measurable f₀ := hf.comp (measurable_const.add
      (measurable_mv (fun _ _ => measurable_const) measurable_id))
    have hF₁' (Z : A → ℝ) : F₁ (h, a h + (Q h).mulVec Z) =
        w h * (f₀ Z * Real.exp (t*dotProduct d Z - t^2*dotProduct d d/2)) := by
      change f₀ Z * Real.exp (t*(a h+(Q h).mulVec Z) e - t^2/2) = _
      rw [Pi.add_apply,hcoord,show w h = Real.exp (t*a h e - t^2*leverageOf (P h) e/2) by
        simp only [w, likelihood,t]; ring,
        ← mul_assoc,mul_comm (Real.exp _) (f₀ Z),mul_assoc,←Real.exp_add]
      congr 2
      nlinarith [congrArg (fun y : ℝ => t^2*y) hD]
    have hF₂' (Z : A → ℝ) : F₂ (h,a h+(Q h).mulVec Z) = w h * f₀ (Z + t • d) := by
      change w h * φ (m+b • (a h+(Q h).mulVec Z)+v • d) =
        w h * φ (m+b • (a h+(Q h).mulVec (Z+t • d)))
      rw [Matrix.mulVec_add,Matrix.mulVec_smul,hQd]
      have ht : b*t = v := by dsimp [t]; field_simp
      congr 2
      simp only [smul_add,smul_smul,ht]
      abel
    simp_rw [hF₁',hF₂',integral_const_mul,←stdG_shift d t hf₀]
  calc
    _ = ∫ G, f (G + t • E) ∂stdG A := by simp_rw [f,hstep]; rfl
    _ = ∫ G, F₁ (s G,G) ∂stdG A := by
      rw [stdG_shift E t hf,htd]
      simp only [F₁,hEt,mul_one]
    _ = ∫ G, F₂ (s G,G) ∂stdG A := hi₁.trans ((integral_congr_ae (ae_of_all _ hinner)).trans hi₂.symm)
    _ = _ := by
      refine integral_congr_ae (ae_of_all _ fun G => ?_)
      change w (s G) * _ = _
      rw [show w (s G) = likelihood b ((P (s G)).mulVec G e) (leverageOf (P (s G)) e) v by
        dsimp only [w]; rw [hA]]
      rfl

private lemma restricted_exp (q : Queries A X) (x : X) (m : A → ℝ) {b : ℝ} (hb : 0 < b)
    (k : ℕ) (e : A) (D : Set (Fin k → ℝ)) {L : ℝ}
    (hL : ∀ s ∈ D, leverageOf (projection q x k s) e ≤ L) (a : ℝ) :
    let s := fun G => observe q x (m+b • G) k
    let z := fun G => observedScore (projection q x k (s G)) G e
    (∫⁻ G, D.indicator (fun _ => ENNReal.ofReal (Real.exp (a * |z G|))) (s G) ∂stdG A)
      ≤ ENNReal.ofReal (2 * Real.exp (a^2*L/2)) := by
  let s := fun G => observe q x (m+b • G) k
  let z := fun G => observedScore (projection q x k (s G)) G e
  let l := fun G => leverageOf (projection q x k (s G)) e
  obtain ⟨hs,hz,hl⟩ := measurable_scores q x m b k e
  let F := fun t G => ENNReal.ofReal (Real.exp (t*z G-t^2*l G/2))
  have hF (t : ℝ) : Measurable (F t) :=
    (((hz.const_mul t).sub ((hl.const_mul (t^2)).div_const _)).exp).ennreal_ofReal
  let A₀ := ENNReal.ofReal (Real.exp (a^2*L/2))
  have hpoint (G : A → ℝ) :
      D.indicator (fun _ => ENNReal.ofReal (Real.exp (a * |z G|))) (s G) ≤
        A₀ * (F a G + F (-a) G) := by
    by_cases hd : s G ∈ D
    · rw [Set.indicator_of_mem hd, mul_add]
      have hl' : l G ≤ L := hL _ hd
      rcases le_total 0 (z G) with hz' | hz'
      · refine le_add_of_le_left ?_
        rw [abs_of_nonneg hz']
        change ENNReal.ofReal _ ≤ ENNReal.ofReal _ * ENNReal.ofReal _
        rw [← ENNReal.ofReal_mul (Real.exp_nonneg _), ← Real.exp_add]
        exact ENNReal.ofReal_le_ofReal (Real.exp_le_exp.2 (by nlinarith [mul_le_mul_of_nonneg_left hl' (sq_nonneg a)]))
      · refine le_add_of_le_right ?_
        rw [abs_of_nonpos hz']
        change ENNReal.ofReal _ ≤ ENNReal.ofReal _ * ENNReal.ofReal _
        rw [← ENNReal.ofReal_mul (Real.exp_nonneg _), ← Real.exp_add]
        exact ENNReal.ofReal_le_ofReal (Real.exp_le_exp.2 (by nlinarith [mul_le_mul_of_nonneg_left hl' (sq_nonneg a)]))
    · simp [Set.indicator_of_notMem hd]
  refine (lintegral_mono hpoint).trans_eq ?_
  rw [lintegral_const_mul' _ _ ENNReal.ofReal_ne_top, lintegral_add_left (hF a),
    observed_score_mgf_lintegral q x m hb k e a, observed_score_mgf_lintegral q x m hb k e (-a),
    ENNReal.ofReal_mul (by norm_num : 0 ≤ (2:ℝ)), ENNReal.ofReal_ofNat]
  rw [show (1 : ℝ≥0∞)+1 = 2 by norm_num]
  exact mul_comm A₀ (2 : ℝ≥0∞)

def likelihoodMomentConstant (B r : ℝ) : ℝ :=
  ((B+1)^2+1) * (2*Real.exp (((B+2)*r)^2/2))^(1/r)

lemma likelihoodMomentConstant_nonneg (B r : ℝ) : 0 ≤ likelihoodMomentConstant B r := by
  unfold likelihoodMomentConstant
  positivity

/-- The constant is independent of the conditioned mark, base, leverage and noise scale. -/
lemma likelihood_derivative_lp_uniform (q : Queries A X) (x : X) (m : A → ℝ) {b B L : ℝ}
    (hb : 0 < b) (hL : 0 < L) (k : ℕ) (e : A) (D : Set (Fin k → ℝ)) (hD : MeasurableSet D)
    (hl : ∀ s ∈ D, leverageOf (projection q x k s) e ≤ L)
    {r : ℝ} (hr : 1 ≤ r) (hB : 0 ≤ B) :
    ∀ j : ℕ, j ≤ 2 → ∀ v : ℝ, |v| * (Real.sqrt L / b) ≤ B →
      eLpNorm (fun G =>
        let s := observe q x (m + b • G) k
        let P := projection q x k s
        D.indicator (fun _ => iteratedDeriv j (likelihood b (observedScore P G e) (leverageOf P e)) v) s)
        (ENNReal.ofReal r) (stdG A) ≤ ENNReal.ofReal (likelihoodMomentConstant B r * (Real.sqrt L / b)^j) := by
  let s := fun G => observe q x (m+b • G) k
  let z := fun G => observedScore (projection q x k (s G)) G e
  let l := fun G => leverageOf (projection q x k (s G)) e
  let a := Real.sqrt L/b
  let C₀ := (B+1)^2+1
  let α := (B+2)*r / Real.sqrt L
  let M₀ := 2*Real.exp (α^2*L/2)
  have ha : 0 < a := div_pos (Real.sqrt_pos.2 hL) hb
  have hC₀ : 0 ≤ C₀ := by dsimp [C₀]; positivity
  have hM₀ : 0 ≤ M₀ := by dsimp [M₀]; positivity
  have hr₀ : 0 < r := lt_of_lt_of_le zero_lt_one hr
  intro j hj v hv
  let F := fun G => D.indicator (fun _ => iteratedDeriv j (likelihood b (z G) (l G)) v) (s G)
  change eLpNorm F (ENNReal.ofReal r) (stdG A) ≤ _
  obtain ⟨hσ,hz,hl'⟩ := measurable_scores q x m b k e
  have hl0 (G : A → ℝ) : 0 ≤ l G := Finset.sum_nonneg fun _ _ => mul_self_nonneg _
  have hLf : Measurable fun G => likelihood b (z G) (l G) v := by
    dsimp only [likelihood]
    exact (((hz.const_mul v).div_const b).sub ((hl'.const_mul (v^2)).div_const _)).exp
  have hSf : Measurable fun G => scoreSlope b (z G) (l G) v := by
    dsimp only [scoreSlope]
    exact (hz.div_const _).sub ((hl'.const_mul _).div_const _)
  have dexp : Measurable fun G => iteratedDeriv j (likelihood b (z G) (l G)) v := by
    interval_cases j
    · simpa only [iteratedDeriv_zero] using hLf
    · simp only [iteratedDeriv_one,(hasDerivAt_likelihood _ _ _ _).deriv]
      exact hLf.mul hSf
    · simp only [likelihood_second]
      exact hLf.mul ((hSf.pow_const _).sub (hl'.div_const _))
  have hFm : Measurable F := by
    have he : F = (s ⁻¹' D).indicator (fun G => iteratedDeriv j (likelihood b (z G) (l G)) v) := by
      funext G
      by_cases hd : s G ∈ D <;> simp [F,hd]
    rw [he]
    exact dexp.indicator (hσ hD)
  have hpt (G : A → ℝ) : ‖F G‖ₑ^r ≤ ENNReal.ofReal ((C₀*a^j)^r) *
      D.indicator (fun _ => ENNReal.ofReal (Real.exp (α * |z G|))) (s G) := by
    by_cases hd : s G ∈ D
    · rw [Set.indicator_of_mem hd, ← ENNReal.ofReal_mul (Real.rpow_nonneg (by positivity) _),
        Real.enorm_eq_ofReal_abs, ENNReal.ofReal_rpow_of_nonneg (abs_nonneg _) hr₀.le]
      have hbound := likelihood_derivative_bound (z := z G) hb hL hB (hl0 G) (hl _ hd) hv j hj
      have hpow := Real.rpow_le_rpow (abs_nonneg _) hbound hr₀.le
      have hex : ((B+2)*(|z G|/Real.sqrt L))*r = α * |z G| := by dsimp [α]; ring
      rw [Real.mul_rpow (by positivity) (Real.exp_nonneg _), ← Real.exp_mul,hex] at hpow
      exact ENNReal.ofReal_le_ofReal (by simpa only [F,Set.indicator_of_mem hd] using hpow)
    · simp [F,Set.indicator_of_notMem hd, ENNReal.zero_rpow_of_pos hr₀]
  have hlin : (∫⁻ G, ‖F G‖ₑ^r ∂stdG A) ≤ ENNReal.ofReal ((C₀*a^j)^r * M₀) := by
    refine (lintegral_mono hpt).trans ?_
    rw [lintegral_const_mul' _ _ ENNReal.ofReal_ne_top, ENNReal.ofReal_mul (by positivity)]
    exact mul_le_mul' le_rfl (restricted_exp q x m hb k e D hl α)
  rw [eLpNorm_eq_lintegral_rpow_enorm_toReal (by simp [hr₀]) ENNReal.ofReal_ne_top hFm.aestronglyMeasurable,
    ENNReal.toReal_ofReal hr₀.le]
  refine (ENNReal.rpow_le_rpow hlin (one_div_nonneg.2 hr₀.le)).trans_eq ?_
  rw [ENNReal.ofReal_rpow_of_nonneg (by positivity) (one_div_nonneg.2 hr₀.le)]
  congr 1
  rw [Real.mul_rpow (by positivity) hM₀, ← Real.rpow_mul (by positivity),
    show r*(1/r)=1 by field_simp, Real.rpow_one]
  have hM : M₀ = 2*Real.exp (((B+2)*r)^2/2) := by
    dsimp [M₀,α]
    congr 2
    rw [div_pow, Real.sq_sqrt hL.le]
    field_simp
  rw [hM, likelihoodMomentConstant]
  dsimp only [C₀, a]
  ring

/-- At fixed mark and base mean, the restricted scores have all moments on bounded displacements. -/
lemma likelihood_derivative_lp (q : Queries A X) (x : X) (m : A → ℝ) {b B L : ℝ}
    (hb : 0 < b) (hL : 0 < L) (k : ℕ) (e : A) (D : Set (Fin k → ℝ)) (hD : MeasurableSet D)
    (hl : ∀ s ∈ D, leverageOf (projection q x k s) e ≤ L)
    {r : ℝ} (hr : 1 ≤ r) (hB : 0 ≤ B) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ j : ℕ, j ≤ 2 → ∀ v : ℝ, |v| * (Real.sqrt L / b) ≤ B →
      eLpNorm (fun G =>
        let s := observe q x (m + b • G) k
        let P := projection q x k s
        D.indicator (fun _ => iteratedDeriv j (likelihood b (observedScore P G e) (leverageOf P e)) v) s)
        (ENNReal.ofReal r) (stdG A) ≤ ENNReal.ofReal (C * (Real.sqrt L / b)^j) := by
  exact ⟨likelihoodMomentConstant B r, likelihoodMomentConstant_nonneg B r,
    likelihood_derivative_lp_uniform q x m hb hL k e D hD hl hr hB⟩

end TensorEngine.Programs.OuterNG.Transcript
