/- The population kernel of one step, and the smoothing error between the fitted and the population kernel of a test. -/
import TensorEngine.Proofs.DyckTracking.Noise

open MeasureTheory ProbabilityTheory Finset Filter Real
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k t : ℕ} {R : WithTop ℝ} {U : Usage C M L}
local notation "outC" => U.skeleton.outputClass k

/-- The population kernel of the step from prefix `k` at a profile, applied to a test of the longer prefix. -/
def Qn (U : Usage C M L) (n : PosProfile C) (k : ℕ) (f : Row (k+1) → ℝ) : Row k → ℝ :=
  kernel (meanAt U n k) (√(pivot U n k)) f

/-- The population kernel of the step from prefix `k` at a region. -/
def Q (i : Region U K R) (f : Row (k+1) → ℝ) := Qn U i.val k f

lemma emp_mul (x : Sample U K R k) (a : C) (c : ℝ) (g : Row k → ℝ) :
    emp x a (fun u => c*g u) = c * emp x a g := winAvg_const_mul_window _ _ _

lemma emp_sub (x : Sample U K R k) (a : C) (g h : Row k → ℝ) :
    emp x a (fun u => g u - h u) = emp x a g - emp x a h := winAvg_sub _ _ _

lemma emp_le (x : Sample U K R k) (a : C) {g : Row k → ℝ} {D : ℝ} {p : ℕ} (hr : Reads U a g)
    (hg : ∀ u, |g u| ≤ D * (1+‖u‖)^p) :
    |emp x a g| ≤ D * emp x a (energy U a p) := by
  rw [← emp_mul]
  refine (abs_winAvg_le _ _).trans (winAvg_mono _ fun j _ => ?_)
  rw [← hr.mask]
  exact hg _

lemma energy_nonneg (c : C) (h : ℕ) {r : ℕ} (u : Row r) : 0 ≤ energy (k := r) U c h u := by
  unfold DyckTracking.energy
  positivity

lemma emp_energy_nonneg (y : Sample U K R k) (c : C) (h : ℕ) : 0 ≤ emp y c (energy (k := k) U c h) :=
  winAvg_nonneg _ fun _ => energy_nonneg c h _

variable {f : Row (k+1) → ℝ}

lemma pop_zero (i : Region U K R) (f : Row 0 → ℝ) : pop i f = f 0 := by
  have he : laws U K R 0 i = Measure.dirac Fin.elim0 := rfl
  rw [pop, he, integral_dirac, Subsingleton.elim (Fin.elim0 : Row 0) 0]

lemma Link.smooth_reads (ht : Link U k t) (hf : Reads U outC f) (θ : Row L) (a s : ℝ) : Reads U outC
    (smoothed U t θ a s f) :=
  hf.kernel (fun u v h => congrArg (a * ·) (ht.read θ u v h)) _

/-- The population kernel of a step keeps a test reading any class reading it. -/
lemma Link.Qn_reads {a : C} (ht : Link U k t) (h : Admissible U K) (hk : k < K) (n : PosProfile C) (hf : Reads U a f) :
    Reads U a (Qn U n k f) := by
  by_cases hc : U.skeleton.outputClass k = a
  · subst hc
    unfold Qn
    rw [ht.mean h hk]
    exact ht.smooth_reads hf _ _ _
  · intro u v huv
    unfold Qn kernel
    refine integral_congr_ae (Eventually.of_forall fun z => hf _ _ fun j hj => ?_)
    cases j using Fin.lastCases with
    | last => exact absurd hj hc
    | cast i => simpa [append] using huv i hj

end TensorEngine.DyckTracking
