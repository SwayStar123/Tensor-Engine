import TensorEngine.Proofs.Programs.BPLikePlus.VarDimMaster
import TensorEngine.Proofs.TPCor.NTK.Initialization

open MeasureTheory Filter Topology

noncomputable section

namespace TensorEngine.TPCor.NTK.VariableWidth

open Programs VardimReal

/-- A read signal times a width factor. A transposed use keeps its matrix's fan-in [F:514-515], so a scaled
adjoint read through a non-square transpose carries a degree-zero width ratio; `scale` is 1 elsewhere. -/
structure Read (C : Type) (T : ℕ) where
  val : (Fin T → ℝ) → (Fin T → ℝ) → ℝ
  regular : JointRowPL val
  scale : (C → ℝ) → ℝ
  homogeneous : ∀ (t : ℝ) (r : C → ℝ), 0 < t → scale (t • r) = scale r
  continuous : ∀ r : C → ℝ, (∀ c, 0 < r c) → ContinuousAt scale r

variable {C : Type} [Fintype C] [DecidableEq C] {S : Spec C} {D T b : ℕ}
  (E : ClassSeeds S D T) (B : BackwardPass (Read C T) b)
  (A : Axes C B.matrices B.vectors)

def productTest (f g : Read C T) (m z : Fin T → ℝ) : ℝ := f.val m z * g.val m z

theorem product_regular (f g : Read C T) : JointRowPL (productTest f g) := by
  obtain ⟨Lf,pf,hf⟩ := f.regular
  obtain ⟨Lg,pg,hg⟩ := g.regular
  exact ⟨_, _, Programs.PseudoLipschitz.mul' hf hg⟩

def widths (N : C → ℕ) : C → ℝ := fun c => N c

def empirical (N : C → ℕ) (q : E.Sample N) := Axes.contraction B A (fun c f g =>
  f.scale (widths N) * g.scale (widths N) * E.average N q c (productTest f g))

def kernel (ρ : C → ℝ) := Axes.contraction B A (fun c f g => f.scale ρ * g.scale ρ *
  ∫ u, productTest f g (fun j : Fin T => E.encoded.alpha ρ j) u ∂E.rowLaw ρ c)

variable (ρ : C → ℝ) {L : ℝ} {p : ℕ} (P : FeedbackPLProgram E.body T L p)
  (hT : E.body.MomentPL T) (hρ : ∀ c, 0 < ρ c) (rd : Fin S.M → Bool) (hBP : E.BPLike rd)
  (N : ℕ → C → ℕ) (w : ℕ → ℕ) (hw : Tendsto w atTop atTop)
  (hN : ∀ c, Tendsto (fun m => (N m c : ℝ) / w m) atTop (𝓝 (ρ c)))

include hρ hw hN in
/-- The width factor is a deterministic factor converging to its value at the limiting ratios. -/
theorem scale_cvp (f : Read C T) :
    CvP (fun m => E.sampleLaw (N m)) (fun m _ => f.scale (widths (N m))) (f.scale ρ) := by
  have hr : Tendsto (fun m => fun c => (N m c : ℝ) / w m) atTop (𝓝 ρ) := tendsto_pi_nhds.2 hN
  have hs : Tendsto (fun m => f.scale (widths (N m))) atTop (𝓝 (f.scale ρ)) := by
    refine ((f.continuous ρ hρ).tendsto.comp hr).congr' ?_
    filter_upwards [hw.eventually_gt_atTop 0] with m hm
    have hr : (fun c => (N m c : ℝ) / w m) = (w m : ℝ)⁻¹ • widths (N m) := by
      funext c
      simp [widths, div_eq_inv_mul]
    simp only [Function.comp_apply, hr]
    exact f.homogeneous _ _ (by positivity)
  refine CvP.of_le (fun _ _ => 0) (fun _ _ => tendsto_const_nhds) fun ε hε => ?_
  filter_upwards [hs.eventually (Metric.ball_mem_nhds _ hε)] with m hm
  have hnull : {q : E.Sample (N m) | ε ≤ |f.scale (widths (N m)) - f.scale ρ|} = ∅ :=
    Set.eq_empty_of_forall_notMem fun _ hq => (not_le.2 (by simpa [Real.dist_eq] using hm)) hq
  simp [hnull]

include P hT hρ hBP hw hN in
/-- Classwise contraction of PL signals on positive real-ratio schedules [M:359-365,F:520-541]. -/
theorem contraction_at_real_ratios (a a' : Fin b) :
    CvP (fun m => E.sampleLaw (N m)) (fun m q => empirical E B A (N m) q a a')
      (kernel E B A ρ a a') := by
  have h := (cdc_bplike_plus_master_real_ratios E ρ P hT hρ rd hBP N w hw hN).2.2.1
  have hs := scale_cvp E ρ hρ N w hw hN
  unfold empirical kernel Axes.contraction assemble
  apply CvP.add
  · apply CvP.finset_sum
    intro s _
    apply CvP.finset_sum
    intro t _
    by_cases he : B.owner s = B.owner t
    · simp only [if_pos he]
      exact (((hs _).mul (hs _)).mul (h _ _ (product_regular _ _)).1).mul
        (((hs _).mul (hs _)).mul (h _ _ (product_regular _ _)).1)
    · simp only [if_neg he]
      exact CvP.const 0
  · apply CvP.finset_sum
    intro v _
    exact ((hs _).mul (hs _)).mul (h _ _ (product_regular _ _)).1

def signalAt (width : C → ℕ) (q : E.Sample width) (c : C) (i : Fin (width c)) (f : Read C T) : ℝ :=
  f.scale (widths width) * f.val (fun j => E.moment width q j) (history S c (E.run width q T) i)

theorem meanProd_signalAt (width : C → ℕ) (q : E.Sample width) (c : C) (f g : Read C T) :
    Rates.meanProd (width c) (fun i => signalAt E width q c i f) (fun i => signalAt E width q c i g) =
      f.scale (widths width) * g.scale (widths width) * E.average width q c (productTest f g) := by
  simp only [Rates.meanProd, signalAt, ClassSeeds.average, empiricalAverage, productTest]
  rw [mul_div_assoc', Finset.mul_sum]
  congr 1
  exact Finset.sum_congr rfl fun _ _ => by ring

include P hT hρ hBP hw hN in
/-- A represented rectangular Jacobian Gram converges in probability under the native sampling law. -/
theorem ntk_at_real_ratios
    (f : ∀ m, (A.Parameter (N m) → ℝ) → Fin b → ℝ)
    (u : ∀ m, E.Sample (N m) → A.Parameter (N m) → ℝ)
    (hgrad : ∀ m, ∀ᵐ q ∂E.sampleLaw (N m), ∀ a, HasCoordinates
      (fun w => f m w a) (u m q) (Axes.coordinate B A (N m) (signalAt E (N m) q) a))
    (a a' : Fin b) :
    CvP (fun m => E.sampleLaw (N m)) (fun m q => tangentKernel (f m) (u m q) a a')
      (kernel E B A ρ a a') := by
  refine CvP.congr_ae ?_ (contraction_at_real_ratios E B A ρ P hT hρ rd hBP N w hw hN a a')
  apply Filter.Eventually.of_forall
  intro m
  filter_upwards [hgrad m] with q hq
  have hcoord (i : Fin b) (j : A.Parameter (N m)) :
      gradient (f m) (u m q) i j = Axes.coordinate B A (N m) (signalAt E (N m) q) i j :=
    (hq i).gradient_eq j
  simp only [tangentKernel, hcoord, empirical_eq_contraction, meanProd_signalAt]
  rfl

end TensorEngine.TPCor.NTK.VariableWidth
