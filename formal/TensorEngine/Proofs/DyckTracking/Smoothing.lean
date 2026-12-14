/- The population kernel of one step, and the smoothing error between the fitted and the population kernel of a test. -/
import TensorEngine.Proofs.DyckTracking.Avoid

open MeasureTheory ProbabilityTheory Finset Filter Real
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k t : ℕ} {R : ℝ} {U : Usage C M}
local notation "outC" => U.skeleton.outputClass k

/-- The population kernel of the step from prefix `k` at a profile, applied to a test of the longer prefix. -/
def Qn (U : Usage C M) (n : PosProfile C) (k : ℕ) (f : Row (k+1) → ℝ) : Row k → ℝ :=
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

/-- The population law of the longer prefix integrates a Borel test as its population kernel does. -/
lemma pop_Q (h : Admissible U K) (hk : k < K) (i : Region U K R) (hf : Measurable f) (hg : PolyBounded f) :
    pop i f = pop i (Q i f) := by
  obtain ⟨_,_,_,_,hs⟩ := (region_population h hk : RegionPopulation U K R (k+1)).steps k (Nat.lt_succ_self _)
  have : ∀ i : Region U K R, IsProbabilityMeasure (laws U K R k i) :=
    fun i => population_probability h.borel hk.le
  exact hs.integral i hf hg

lemma pop_zero (i : Region U K R) (f : Row 0 → ℝ) : pop i f = f 0 := by
  have he : laws U K R 0 i = Measure.dirac Fin.elim0 := rfl
  rw [pop, he, integral_dirac, Subsingleton.elim (Fin.elim0 : Row 0) 0]

lemma Link.smooth_reads (ht : Link U k t) (hf : Reads U outC f) (a s : ℝ) : Reads U outC (smoothed U t a s f) :=
  hf.kernel (fun u v h => congrArg (a * ·) (ht.read u v h)) _

/-- The population kernel of a step keeps a test reading any class reading it. -/
lemma Link.Qn_reads {a : C} (ht : Link U k t) (h : Admissible U K) (hk : k < K) (n : PosProfile C) (hf : Reads U a f) :
    Reads U a (Qn U n k f) := by
  by_cases hc : U.skeleton.outputClass k = a
  · subst hc
    unfold Qn
    rw [ht.mean h hk]
    exact ht.smooth_reads hf _ _
  · intro u v huv
    unfold Qn kernel
    refine integral_congr_ae (Eventually.of_forall fun z => hf _ _ fun j hj => ?_)
    cases j using Fin.lastCases with
    | last => exact absurd hj hc
    | cast i => simpa [append] using huv i hj

lemma Link.Q_reads (ht : Link U k t) (h : Admissible U K) (hk : k < K) (i : Region U K R) (hf : Reads U outC f) :
    Reads U outC (Q i f) :=
  ht.Qn_reads h hk i.val hf

/-- The fitted kernel against the population kernel of a test, from the slope and scale bounds of a live step and
exact zeros at a dead one. -/
lemma common_sub_Q (h : Admissible U K) (hk : k < K) (ht : Link U k t) (y : Sample U K R k) {A : ℝ} {q d : ℕ}
    (hA : 0 ≤ A) (hg : Test U outC A q f) {V α S l D : ℝ} (hd : 1 ≤ d) (hV : 0 ≤ V)
    (hv : ∀ u, |feature U k t u| ≤ V * (1 + ‖u‖)^d) (hα : |slopeHat y t| ≤ α) (hα' : |slope U k t y.i.val| ≤ α)
    (hl : 0 < l) (hS : 0 ≤ S)
    (hlive : 0 < pivot U y.i.val k → l ≤ scaleHat y ∧ l ≤ scale y.i k ∧ scaleHat y ≤ S ∧ scale y.i k ≤ S)
    (hdead : pivot U y.i.val k = 0 → scaleHat y = 0 ∧ slopeHat y t = 0)
    (hD : emp y outC (energy U outC (d * (q + 1))) ≤ D) :
    |common y t f - emp y outC (Q y.i f)| ≤
      lipRaw A α V S l q * D * (|slopeHat y t - slope U k t y.i.val| + |scaleHat y - scale y.i k|) := by
  have hD0 : 0 ≤ D := (emp_energy_nonneg y _ _).trans hD
  have hα0 : 0 ≤ α := (abs_nonneg _).trans hα
  have hL := lipRaw_nonneg (S := S) hA hV hα0 hS hl q
  have hQ : Q y.i f = smoothed U t (slope U k t y.i.val) (scale y.i k) f := by
    unfold Q Qn scale smoothed
    rw [ht.mean h hk]
  have hr : Reads U outC (fun u => smoothed U t (slopeHat y t) (scaleHat y) f u -
      smoothed U t (slope U k t y.i.val) (scale y.i k) f u) := fun u v huv =>
    congrArg₂ (· - ·) (ht.smooth_reads hg.reads _ _ u v huv) (ht.smooth_reads hg.reads _ _ u v huv)
  unfold common
  rw [hQ, ← emp_sub]
  rcases (h.pivot_nonneg hk y.i.val).lt_or_eq with hP | hP
  · obtain ⟨h1, h2, h3, h4⟩ := hlive hP
    have hb (u : Row k) : |smoothed U t (slopeHat y t) (scaleHat y) f u -
        smoothed U t (slope U k t y.i.val) (scale y.i k) f u| ≤
        lipRaw A α V S l q * (|slopeHat y t - slope U k t y.i.val| + |scaleHat y - scale y.i k|) *
          (1 + ‖u‖)^(d*(q+1)) := by
      have := smooth_gap_raw hA hg.meas hg.growth hd hV hv hα hα' hl h1 h2 h3 h4 u
      calc _ ≤ _ := this
        _ = _ := by ring
    refine (emp_le y _ hr hb).trans ?_
    have h0 : 0 ≤ lipRaw A α V S l q * (|slopeHat y t - slope U k t y.i.val| + |scaleHat y - scale y.i k|) :=
      mul_nonneg hL (by positivity)
    calc _ ≤ _ := mul_le_mul_of_nonneg_left hD h0
      _ = _ := by ring
  · obtain ⟨hs0, hl0⟩ := hdead hP.symm
    have hm : meanAt U y.i.val k = 0 := h.meanAt_zero hk _ hP.symm
    have he : smoothed U t (slopeHat y t) (scaleHat y) f = smoothed U t (slope U k t y.i.val) (scale y.i k) f := by
      rw [← hQ]
      unfold Q Qn smoothed
      rw [hm, hs0, hl0, show √(pivot U y.i.val k) = 0 by rw [← hP, sqrt_zero]]
      simp only [zero_mul]
      rfl
    rw [he, emp_sub, sub_self, abs_zero]
    exact mul_nonneg (mul_nonneg hL hD0) (by positivity)

end TensorEngine.DyckTracking
