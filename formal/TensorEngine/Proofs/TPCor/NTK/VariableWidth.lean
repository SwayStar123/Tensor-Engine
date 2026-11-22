import TensorEngine.Proofs.Programs.BPLikePlus.VarDimMaster
import TensorEngine.Proofs.TPCor.NTK.Initialization

open MeasureTheory Filter Topology

noncomputable section

namespace TensorEngine.TPCor.NTK.VariableWidth

open Programs VardimReal

structure Read (T : ℕ) where
  val : (Fin T → ℝ) → (Fin T → ℝ) → ℝ
  regular : JointRowPL val

variable {C : Type} [Fintype C] [DecidableEq C] {S : Spec C} {D T b : ℕ}
  (E : ClassSeeds S D T) (B : BackwardPass (Read T) b)
  (A : Axes C B.matrices B.vectors)

def productTest (f g : Read T) (m z : Fin T → ℝ) : ℝ := f.val m z * g.val m z

theorem product_regular (f g : Read T) : JointRowPL (productTest f g) := by
  obtain ⟨Lf,pf,hf⟩ := f.regular
  obtain ⟨Lg,pg,hg⟩ := g.regular
  exact ⟨_, _, Programs.PseudoLipschitz.mul' hf hg⟩

def empirical (N : C → ℕ) (q : E.Sample N) := Axes.contraction B A
  (fun c f g => E.average N q c (productTest f g))

def kernel (ρ : C → ℝ) := Axes.contraction B A (fun c f g =>
  ∫ u, productTest f g (fun j : Fin T => E.encoded.alpha ρ j) u ∂E.rowLaw ρ c)

variable (ρ : C → ℝ) {L : ℝ} {p : ℕ} (P : FeedbackPLProgram E.body T L p)
  (hT : E.body.MomentPL T) (hρ : ∀ c, 0 < ρ c) (rd : Fin S.M → Bool) (hBP : E.BPLike rd)
  (N : ℕ → C → ℕ) (w : ℕ → ℕ) (hw : Tendsto w atTop atTop)
  (hN : ∀ c, Tendsto (fun m => (N m c : ℝ) / w m) atTop (𝓝 (ρ c)))

include P hT hρ hBP hw hN in
/-- Classwise contraction of PL signals on positive real-ratio schedules [M:359-365,F:520-541]. -/
theorem contraction_at_real_ratios (a a' : Fin b) :
    CvP (fun m => E.sampleLaw (N m)) (fun m q => empirical E B A (N m) q a a')
      (kernel E B A ρ a a') := by
  have h := (cdc_bplike_plus_master_real_ratios E ρ P hT hρ rd hBP N w hw hN).2.2.1
  unfold empirical kernel Axes.contraction assemble
  apply CvP.add
  · apply CvP.finset_sum
    intro s _
    apply CvP.finset_sum
    intro t _
    by_cases he : B.owner s = B.owner t
    · simp only [if_pos he]
      exact ((h _ _ (product_regular _ _)).1).mul ((h _ _ (product_regular _ _)).1)
    · simp only [if_neg he]
      exact CvP.const 0
  · apply CvP.finset_sum
    intro v _
    exact (h _ _ (product_regular _ _)).1

def signalAt (width : C → ℕ) (q : E.Sample width) (c : C) (i : Fin (width c)) (f : Read T) : ℝ :=
  f.val (fun j => E.moment width q j) (history S c (E.run width q T) i)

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
  simpa only [tangentKernel, hcoord] using
    (empirical_eq_contraction B A (N m) (signalAt E (N m) q) a a').symm

end TensorEngine.TPCor.NTK.VariableWidth
