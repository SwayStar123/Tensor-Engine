import Mathlib.MeasureTheory.Function.SpecialFunctions.Inner
import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.CoordinateMean
import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.Fibre
import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.FrameAlgebra
import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.Leverage
import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.Likelihood
import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.PairingDominator

/-! Common-base frame tests and the likelihood derivative on a residual fibre. -/

open MeasureTheory Filter Set Topology
open scoped Matrix ENNReal RealInnerProductSpace ContDiff

noncomputable section

namespace TensorEngine.Programs.OuterNG.Transcript

open TensorEngine.Gaussian.AdaptiveQueries

open OuterAS OuterRate

variable {M V d n K : ℕ}

def boundedTest (φ : Inputs V n × Rows n K → EuclideanSpace ℝ (Fin n × Fin K)) : Prop :=
  Measurable φ ∧ ∃ C : ℝ, ∀ x, ‖φ x‖ ≤ C

def goodTest (P : PrimitiveProgram M V d) (c : Fin d → ℝ) (L : ℝ)
    (φ : Inputs V n × Rows n K → EuclideanSpace ℝ (Fin n × Fin K))
    (e : Idx M n) (Y : PrimitiveDraw M V n) : ℝ :=
  let s := (Y.1, matMulOutputs P K c Y)
  (goodLeverage P c L).indicator (fun _ => ⟪φ s, transcriptTangent P K c Y e⟫) s

open private measurable_scores from TensorEngine.Proofs.Programs.OuterNG.General.Transcript.Likelihood

lemma frame_at_base (P : PrimitiveProgram M V d) (c : Fin d → ℝ)
    (A : PrimitiveDraw M V n → Fin (K+1) → Idx M n → EuclideanSpace ℝ (Fin n × Fin K))
    (hA : ∀ x v e, transcriptTangent P K c (shiftedDraw P K c x e v) e = ∑ h, v^h.val • A x h e) :
    ∀ x e, transcriptTangent P K c x e = A x 0 e := by
  intro x e
  have h := hA x 0 e
  rw [show shiftedDraw P K c x e 0 = x by rcases x with ⟨x,Y⟩; simp [shiftedDraw]] at h
  refine h.trans ?_
  rw [Finset.sum_eq_single (0 : Fin (K+1))]
  · simp
  · intro j _ hj
    have hj' : j.val ≠ 0 := fun h => hj (Fin.ext h)
    simp [zero_pow hj']
  · simp

lemma goodTest_measurable_of_frame (P : PrimitiveProgram M V d) (c : Fin d → ℝ) (L : ℝ)
    (φ : Inputs V n × Rows n K → EuclideanSpace ℝ (Fin n × Fin K)) (hφ : Measurable φ)
    (e : Idx M n) {A : PrimitiveDraw M V n → Fin (K+1) → Idx M n → EuclideanSpace ℝ (Fin n × Fin K)}
    (hAm : ∀ h e, Measurable fun x => A x h e)
    (hA : ∀ x v e, transcriptTangent P K c (shiftedDraw P K c x e v) e = ∑ h, v^h.val • A x h e) :
    Measurable (goodTest P c L φ e) := by
  let s := fun x : PrimitiveDraw M V n => (x.1,matMulOutputs P K c x)
  have hs : Measurable s := measurable_fst.prodMk (measurable_matMulOutputs P K c n)
  have ht : Measurable (fun x => transcriptTangent P K c x e) := by
    simpa only [frame_at_base P c A hA] using hAm 0 e
  have hm := ((hφ.comp hs).inner (𝕜 := ℝ) ht).indicator ((measurableSet_goodLeverage P c n K L).preimage hs)
  convert hm using 1
  ext x
  by_cases hx : s x ∈ goodLeverage P c L <;> simp [goodTest,s,hx]

lemma frame_coeff_growth (P : PrimitiveProgram M V d) (c : Fin d → ℝ)
    (φ : Inputs V n × Rows n K → EuclideanSpace ℝ (Fin n × Fin K)) (hφ : boundedTest φ)
    (e : Idx M n) {A : PrimitiveDraw M V n → Fin (K+1) → Idx M n → EuclideanSpace ℝ (Fin n × Fin K)}
    {C : ℝ} {D : ℕ} (hA : ∀ x h, FrameBound (A x h) n h (C*(frameSize P K c x)^D)) :
    ∃ B : ℝ, 0 ≤ B ∧ ∃ F : ℕ, ∀ (x : PrimitiveDraw M V n) (h : Fin (K+1)),
      |⟪φ (x.1,matMulOutputs P K c x), A x h e⟫| ≤ B*(1+‖x‖)^F := by
  obtain ⟨Cφ,hCφ⟩ := hφ.2
  obtain ⟨B,hB,F,hF⟩ := frameSize_polynomial P K c n
  refine ⟨|Cφ| * |C| * B^D,by positivity,F*D,fun x h => ?_⟩
  have hn : (1:ℝ) ≤ n := by exact_mod_cast Nat.succ_le_of_lt (Fin.pos e.2.1)
  have hpow : (n:ℝ)^(-((h.val:ℝ)+1)/2) ≤ 1 :=
    Real.rpow_le_one_of_one_le_of_nonpos hn (by linarith [show 0 ≤ (h.val:ℝ) by positivity])
  have hs : 0 ≤ frameSize P K c x :=
    zero_le_one.trans ((one_le_Lambda P K c x).trans (le_add_of_nonneg_right (norm_nonneg x.1)))
  have hnonneg : 0 ≤ |C| * (frameSize P K c x)^D := by positivity
  have hcol := (hA x h).2 e
  calc
    _ ≤ ‖φ (x.1,matMulOutputs P K c x)‖*‖A x h e‖ := abs_real_inner_le_norm _ _
    _ ≤ |Cφ| * (|C| * (frameSize P K c x)^D) := by
      refine mul_le_mul ((hCφ _).trans (le_abs_self _)) (hcol.trans ?_) (norm_nonneg _) (abs_nonneg _)
      calc
        _ ≤ (|C| * (frameSize P K c x)^D)*(n:ℝ)^(-((h.val:ℝ)+1)/2) := by gcongr <;> exact le_abs_self _
        _ ≤ _ := mul_le_of_le_one_right hnonneg hpow
    _ ≤ |Cφ| * (|C| * (B*(1+‖x‖)^F)^D) := by gcongr <;> exact hF x
    _ = _ := by rw [mul_pow,←pow_mul]; ring

lemma goodTest_polynomial_of_frame (P : PrimitiveProgram M V d) (c : Fin d → ℝ) (L : ℝ)
    (φ : Inputs V n × Rows n K → EuclideanSpace ℝ (Fin n × Fin K)) (hφ : boundedTest φ)
    (e : Idx M n) (x₀ : Inputs V n)
    {A : PrimitiveDraw M V n → Fin (K+1) → Idx M n → EuclideanSpace ℝ (Fin n × Fin K)}
    (hA : ∀ x v e, transcriptTangent P K c (shiftedDraw P K c x e v) e = ∑ h, v^h.val • A x h e)
    {C : ℝ} {D : ℕ} (hAf : ∀ x h, FrameBound (A x h) n h (C*(frameSize P K c x)^D)) :
    ∃ B : ℝ, ∃ F : ℕ, ∀ Y, |goodTest P c L φ e (x₀,Y)| ≤ B*(1+‖Y‖)^F := by
  obtain ⟨B,hB,F,hF⟩ := frame_coeff_growth P c φ hφ e hAf
  refine ⟨B*(1+‖x₀‖)^F,F,fun Y => ?_⟩
  have hnorm : ‖(x₀,Y)‖ ≤ ‖x₀‖+‖Y‖ := by
    exact norm_prod_le_iff.2 ⟨le_add_of_nonneg_right (norm_nonneg _),le_add_of_nonneg_left (norm_nonneg _)⟩
  have hp : 1+‖(x₀,Y)‖ ≤ (1+‖x₀‖)*(1+‖Y‖) := by
    nlinarith [mul_nonneg (norm_nonneg x₀) (norm_nonneg Y)]
  let s := (x₀, matMulOutputs P K c (x₀,Y))
  by_cases hs : s ∈ goodLeverage P c L
  · change |(goodLeverage P c L).indicator (fun _ => _) s| ≤ _
    rw [Set.indicator_of_mem hs,frame_at_base P c A hA]
    refine (hF (x₀,Y) 0).trans ?_
    rw [mul_assoc,←mul_pow]
    exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) hp F) hB
  · change |(goodLeverage P c L).indicator (fun _ => _) s| ≤ _
    rw [Set.indicator_of_notMem hs,abs_zero]
    positivity

/-- Differentiate at the varying mean y=x+v, with the base x=m e and the common Gaussian draw held fixed. -/
lemma meanTest_fibre_second (P : PrimitiveProgram M V d) (c : Fin d → ℝ) (L : ℝ)
    (φ : Inputs V n × Rows n K → EuclideanSpace ℝ (Fin n × Fin K)) (hφ : boundedTest φ)
    (x₀ : Inputs V n) (m : Entries M n) {b : ℝ} (hb : 0 < b) (e : Idx M n) (v : ℝ)
    (A : PrimitiveDraw M V n → Fin (K + 1) → Idx M n → EuclideanSpace ℝ (Fin n × Fin K))
    (hA : ∀ h e, Measurable fun x => A x h e)
    (hframe : ∃ C : ℝ, ∃ D : ℕ, ∀ x, (∀ v e, transcriptTangent P K c (shiftedDraw P K c x e v) e =
      ∑ h, v^h.val • A x h e) ∧ ∀ h, FrameBound (A x h) n h (C * (frameSize P K c x)^D)) :
    iteratedDeriv 2 (meanTest (goodTest P c L φ e) x₀ m b e) (m e + v) =
      ∫ G, let Y : PrimitiveDraw M V n := (x₀, m + b • G)
           let s := (x₀, matMulOutputs P K c Y)
           let Pₛ := observedProjection P c s.1 s.2
           (goodLeverage P c L).indicator (fun _ => ⟪φ s,
             ∑ h, (iteratedDeriv 2 (fun w =>
               w^h.val * likelihood b (observedScore Pₛ G e) (leverageOf Pₛ e) w) v) • A Y h e⟫) s
        ∂stdG (Idx M n) := by
  obtain ⟨C,D,hframe⟩ := hframe
  have hA' x v e := (hframe x).1 v e
  have hAd x h := (hframe x).2 h
  let q := programQueries P K n c
  let Y := fun G : Entries M n => (x₀, m+b • G)
  let s := fun G => (x₀, matMulOutputs P K c (Y G))
  let R := fun G => observedProjection P c x₀ (s G).2
  let z := fun G => observedScore (R G) G e
  let l := fun G => leverageOf (R G) e
  let ζ := fun h G => (goodLeverage P c L).indicator (fun _ => ⟪φ (s G), A (Y G) h e⟫) (s G)
  let U := fun h G (w : ℝ) => w^(h : Fin (K+1)).val * likelihood b (z G) (l G) w
  let I := fun j w G => ∑ h : Fin (K+1), ζ h G * iteratedDeriv j (U h G) w
  let f := fun w => ∫ G, I 0 w G ∂stdG (Idx M n)
  have hY : Measurable Y := measurable_const.prodMk (measurable_const.add (measurable_id.const_smul b))
  have hs : Measurable s := measurable_const.prodMk ((measurable_matMulOutputs P K c n).comp hY)
  have hobs (G : Entries M n) : observe q x₀ (Y G).2 (K*n) = flattenHistory (s G).2 :=
    observe_program P K c (Y G)
  have hR (G) : R G = projection q x₀ (K*n) (observe q x₀ (Y G).2 (K*n)) := by
    rw [hobs]
    rfl
  have hz : Measurable z := by
    convert (measurable_scores q x₀ m b (K*n) e).2.1 using 1
    ext G
    rw [← hR G]
  have hl : Measurable l := by
    convert (measurable_scores q x₀ m b (K*n) e).2.2 using 1
    ext G
    rw [← hR G]
  have hζ (h : Fin (K+1)) : Measurable (ζ h) := by
    have hh := ((hφ.1.comp hs).inner (𝕜 := ℝ) ((hA h e).comp hY)).indicator
      ((measurableSet_goodLeverage P c n K L).preimage hs)
    convert hh using 1
    ext G
    by_cases hG : s G ∈ goodLeverage P c L <;> simp [ζ,hG]
  have hI (j : ℕ) (hj : j ≤ 2) (w : ℝ) : Measurable (I j w) := by
    refine Finset.measurable_sum _ fun h _ => (hζ h).mul ?_
    simp only [U,iteratedDeriv_weighted_likelihood]
    refine Finset.measurable_sum _ fun i hi => measurable_const.mul ?_
    have hi' : j-i ≤ 2 := (Nat.sub_le _ _).trans hj
    generalize j-i = k at hi' ⊢
    interval_cases k
    · simp only [iteratedDeriv_zero,likelihood]
      exact (((hz.const_mul w).div_const b).sub ((hl.const_mul (w^2)).div_const _)).exp
    · simp only [iteratedDeriv_one,(hasDerivAt_likelihood b _ _ _).deriv,likelihood,scoreSlope]
      exact ((((hz.const_mul w).div_const b).sub ((hl.const_mul (w^2)).div_const _)).exp).mul
        ((hz.div_const b).sub ((hl.const_mul w).div_const _))
    · simp only [likelihood_second,likelihood,scoreSlope]
      exact ((((hz.const_mul w).div_const b).sub ((hl.const_mul (w^2)).div_const _)).exp).mul
        ((((hz.div_const b).sub ((hl.const_mul w).div_const _)).pow_const 2).sub (hl.div_const _))
  have hcont (h G) : ContDiff ℝ ⊤ (U h G) :=
    (show ContDiff ℝ ⊤ (fun w : ℝ => w^h.val) by fun_prop).mul (contDiff_likelihood ..)
  have hder (j : ℕ) (w : ℝ) (G : Entries M n) :
      HasDerivAt (fun w => I j w G) (I (j+1) w G) w := by
    refine HasDerivAt.fun_sum fun h _ => ?_
    have hh : Differentiable ℝ (iteratedDeriv j (U h G)) :=
      (hcont h G).differentiable_iteratedDeriv _ (by simp)
    simpa only [iteratedDeriv_succ] using (hh w).hasDerivAt.const_mul (ζ h G)
  have hc (G : Entries M n) : Continuous (fun w => I 2 w G) :=
    continuous_finset_sum _ fun h _ =>
      continuous_const.mul ((hcont h G).continuous_iteratedDeriv _ (by simp))
  obtain ⟨B,hB,F,hF⟩ := frame_coeff_growth P c φ hφ e hAd
  let C₁ := B*(1+‖x₀‖+‖m‖+|b|)^F
  have hC₁ : 0 ≤ C₁ := by dsimp [C₁]; positivity
  have hζB (h : Fin (K+1)) (G : Entries M n) : |ζ h G| ≤ C₁*(1+‖G‖)^F := by
    by_cases he : s G ∈ goodLeverage P c L
    · have hnorm : ‖m+b • G‖ ≤ ‖m‖+|b| * ‖G‖ := by
        simpa only [norm_smul,Real.norm_eq_abs] using norm_add_le m (b • G)
      have hnorm' : ‖Y G‖ ≤ ‖x₀‖+‖m‖+|b| * ‖G‖ := by
        change ‖(x₀,m+b • G)‖ ≤ _
        refine norm_prod_le_iff.2 ⟨?_, hnorm.trans ?_⟩
        · linarith [norm_nonneg m, mul_nonneg (abs_nonneg b) (norm_nonneg G)]
        · linarith [norm_nonneg x₀]
      have hp : 1+‖Y G‖ ≤ (1+‖x₀‖+‖m‖+|b|)*(1+‖G‖) := by
        calc
          _ ≤ 1+(‖x₀‖+‖m‖+|b| * ‖G‖) := add_le_add le_rfl hnorm'
          _ = (1+‖x₀‖+‖m‖+|b|)*(1+‖G‖) - (|b|+(1+‖x₀‖+‖m‖)*‖G‖) := by ring
          _ ≤ _ := sub_le_self _ (by positivity)
      dsimp only [ζ]
      rw [Set.indicator_of_mem he]
      refine (hF (Y G) h).trans ?_
      dsimp only [C₁]
      rw [mul_assoc,←mul_pow]
      exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) hp F) hB
    · dsimp only [ζ]
      rw [Set.indicator_of_notMem he,abs_zero]
      positivity
  have hscore (G : Entries M n) : 0 ≤ l G ∧ l G ≤ 1 ∧ |z G| ≤ Real.sqrt (dotProduct G G) := by
    let E : Entries M n := (R G).mulVec (Pi.single e 1)
    have hP := projection_spec q x₀ (K*n) (flattenHistory (s G).2)
    have hs : (R G).transpose = R G := hP.1
    have hi : R G * R G = R G := hP.2.1
    have hdiag := (projection_complement hs hi e).2.2.2.1
    have hl₀ : 0 ≤ l G := Finset.sum_nonneg fun i _ => mul_self_nonneg _
    have hl₁ : l G ≤ 1 := by
      change _ + l G = 1 at hdiag
      linarith [show 0 ≤ dotProduct ((1-R G).mulVec (Pi.single e 1))
        ((1-R G).mulVec (Pi.single e 1)) from Finset.sum_nonneg fun i _ => mul_self_nonneg _]
    refine ⟨hl₀,hl₁,?_⟩
    have hz' : z G = dotProduct E G := by
      rw [show dotProduct E G = dotProduct ((R G).mulVec (Pi.single e 1)) G from rfl,
        ← dot_comm_mulVec hs,single_dotProduct,one_mul]
      rfl
    have hnorm' (Z : Entries M n) : ‖(WithLp.toLp 2 Z : EuclideanSpace ℝ _)‖ = Real.sqrt (dotProduct Z Z) := by
      simp [EuclideanSpace.norm_eq,dotProduct,Real.norm_eq_abs,sq_abs,pow_two]
    have hcs := abs_real_inner_le_norm (WithLp.toLp 2 G : EuclideanSpace ℝ _) (WithLp.toLp 2 E)
    rw [EuclideanSpace.inner_toLp_toLp,star_trivial,hnorm',hnorm'] at hcs
    rw [hz']
    exact hcs.trans (mul_le_of_le_one_right (Real.sqrt_nonneg _) (Real.sqrt_le_one.2 hl₁))
  have hmaj (t : ℝ) :
      ∃ B : Entries M n → ℝ, Integrable B (stdG (Idx M n)) ∧
      ∀ w ∈ Metric.ball t 1, ∀ G, |I 0 w G| ≤ B G ∧ |I 1 w G| ≤ B G ∧ |I 2 w G| ≤ B G := by
    have hh (h : Fin (K+1)) := fibre_derivative_dominator (M := M) (n := n)
      b (1+|t|) C₁ F h.val hb hC₁
    choose c' hcn hbd using hh
    let B := fun G : Entries M n => ∑ h, c' h*(1+‖G‖)^(F+2)*Real.exp (c' h*∑ e, |G e|)
    have hB : Integrable B (stdG (Idx M n)) := by
      apply integrable_finset_sum
      intro h _
      exact integrable_gaussian_growth (by fun_prop) (c' h) (c' h) _ (hcn h) (hcn h)
        (fun G => le_of_eq (abs_of_nonneg
          (mul_nonneg (mul_nonneg (hcn h) (by positivity)) (Real.exp_nonneg _))))
    refine ⟨B,hB,fun w hw G => ?_⟩
    have hw' : |w| ≤ 1+|t| := by
      have hh := abs_add_le (w-t) t
      rw [sub_add_cancel] at hh
      rw [Metric.mem_ball,Real.dist_eq] at hw
      linarith
    have hh (j : ℕ) (hj : j ≤ 2) : |I j w G| ≤ B G := by
      refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun h _ => ?_)
      rw [abs_mul]
      exact (mul_le_mul_of_nonneg_right (hζB h G) (abs_nonneg _)).trans
        (hbd h G (z G) (l G) w j (hscore G).2.2 (hscore G).1 (hscore G).2.1 hw' hj)
    exact ⟨hh 0 (by norm_num),hh 1 (by norm_num),hh 2 le_rfl⟩
  have hjet := integral_jet_two (stdG (Idx M n)) (I 0) (I 1) (I 2)
    (fun w => ⟨hI 0 (by norm_num) w,hI 1 (by norm_num) w,hI 2 le_rfl w⟩)
    (hder 0) (hder 1) hc hmaj
  have hf : (fun w => meanTest (goodTest P c L φ e) x₀ m b e (m e+w)) = f := by
    funext w
    unfold meanTest
    rw [coordinateMean_eq_add,add_sub_cancel_left]
    rw [integral_fibre_shift q x₀ m hb (K*n) e w
      (goodTest_measurable_of_frame P c L φ hφ.1 e hA hA')
      (goodTest_polynomial_of_frame P c L φ hφ e x₀ hA' hAd)]
    apply integral_congr_ae
    refine ae_of_all _ fun G => ?_
    change likelihood b (observedScore (projection q x₀ (K*n) (observe q x₀ (Y G).2 (K*n))) G e)
        (leverageOf (projection q x₀ (K*n) (observe q x₀ (Y G).2 (K*n))) e) w *
      goodTest P c L φ e (x₀, (Y G).2 + w •
        (residual q x₀ (K*n) (observe q x₀ (Y G).2 (K*n))).mulVec (Pi.single e 1)) = I 0 w G
    rw [hobs G]
    change likelihood b (z G) (l G) w * goodTest P c L φ e (shiftedDraw P K c (Y G) e w) = _
    unfold goodTest
    rw [matMulOutputs_on_fibre, hA']
    change _ * (goodLeverage P c L).indicator (fun _ => ⟪φ (s G), ∑ h, w^h.val • A (Y G) h e⟫)
      (s G) = _
    by_cases he : s G ∈ goodLeverage P c L
    · simp only [I,ζ,he,Set.indicator_of_mem,U,iteratedDeriv_zero,inner_sum,real_inner_smul_right,
        Finset.mul_sum]
      exact Finset.sum_congr rfl fun _ _ => by ring
    · simp [I,ζ,he]
  have hf₂ := congrFun (congrArg (iteratedDeriv 2) hf) v
  rw [iteratedDeriv_comp_const_add] at hf₂
  change iteratedDeriv 2 (meanTest (goodTest P c L φ e) x₀ m b e) (m e+v) = iteratedDeriv 2 f v at hf₂
  have hf₂' : iteratedDeriv 2 f = fun v => ∫ G, I 2 v G ∂stdG (Idx M n) := hjet.2.2
  change iteratedDeriv 2 (meanTest (goodTest P c L φ e) x₀ m b e) (m e+v) =
    ∫ G, (goodLeverage P c L).indicator (fun _ => ⟪φ (s G), ∑ h,
      iteratedDeriv 2 (U h G) v • A (Y G) h e⟫) (s G) ∂stdG (Idx M n)
  rw [hf₂, hf₂']
  apply integral_congr_ae
  refine ae_of_all _ fun G => ?_
  by_cases he : s G ∈ goodLeverage P c L
  · simp only [I,ζ,he,Set.indicator_of_mem,inner_sum,real_inner_smul_right]
    exact Finset.sum_congr rfl fun _ _ => mul_comm _ _
  · simp [I,ζ,he]

end TensorEngine.Programs.OuterNG.Transcript
