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
  (src dst : Fin B.matrices → C) (vec : Fin B.vectors → C)

def productTest (f g : Read T) (m z : Fin T → ℝ) : ℝ := f.val m z * g.val m z

theorem product_regular (f g : Read T) : JointRowPL (productTest f g) := by
  obtain ⟨Lf,pf,hf⟩ := f.regular
  obtain ⟨Lg,pg,hg⟩ := g.regular
  exact ⟨_, _, Programs.PseudoLipschitz.mul' hf hg⟩

/-- Each factor in [M:359-365] averages over the dimension class of its own row or column. -/
def kernelFrom (pair : C → Read T → Read T → ℝ) (a a' : Fin b) : ℝ :=
  assemble B.owner
    (fun s t => pair (dst (B.owner s)) (B.adjoint a s) (B.adjoint a' t))
    (fun s t => pair (src (B.owner s)) (B.source a s) (B.source a' t))
    (fun v => pair (vec v) (B.vector a v) (B.vector a' v))

def empirical (N : C → ℕ) (q : E.Sample N) := kernelFrom B src dst vec
  (fun c f g => E.average N q c (productTest f g))

def kernel (ρ : C → ℝ) := kernelFrom B src dst vec (fun c f g =>
  ∫ u, productTest f g (fun j : Fin T => E.encoded.alpha ρ j) u ∂E.rowLaw ρ c)

variable (ρ : C → ℝ) {L : ℝ} {p : ℕ} (P : FeedbackPLProgram E.body T L p)
  (hT : E.body.MomentPL T) (hρ : ∀ c, 0 < ρ c) (rd : Fin S.M → Bool) (hBP : E.BPLike rd)
  (N : ℕ → C → ℕ) (w : ℕ → ℕ) (hw : Tendsto w atTop atTop)
  (hN : ∀ c, Tendsto (fun m => (N m c : ℝ) / w m) atTop (𝓝 (ρ c)))

include P hT hρ hBP hw hN in
/-- TP2 `cor:NTKConvergence` [M:651-660,F:520-541], in probability on positive real-ratio schedules. -/
theorem ntk_at_real_ratios (a a' : Fin b) :
    CvP (fun m => E.sampleLaw (N m)) (fun m q => empirical E B src dst vec (N m) q a a')
      (kernel E B src dst vec ρ a a') := by
  have h := (cdc_bplike_plus_master_real_ratios E ρ P hT hρ rd hBP N w hw hN).2.2.1
  unfold empirical kernel kernelFrom assemble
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

end TensorEngine.TPCor.NTK.VariableWidth
