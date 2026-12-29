/- Projected fluctuations around the row-specific conditional means on an active output window. -/
import TensorEngine.Proofs.DyckTracking.Feature
import TensorEngine.Proofs.DyckTracking.Projected

open MeasureTheory ProbabilityTheory Finset Filter Real
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k t : ℕ} {R : WithTop ℝ} {U : Usage C M L}
local notation "outC" => U.skeleton.outputClass k

open Matrix
local notation "γ" => gaussianReal 0 1

variable {p : ℕ} {A δ : ℝ} {x : Sample U K R k} {f : Row (k+1) → ℝ}

def rowScale (x : Sample U K R k) (t : ℕ) (j : Fin (width x.i outC)) :=
  scaleHat x * √(1 - proj x t j j)

def focus (x : Sample U K R k) (j : Fin (width x.i outC)) :=
  U.skeleton.mask outC (rows x (Fin.castLE (le_outerWidth _ outC) j))

def conditional (x : Sample U K R k) (t : ℕ) (f : Row (k+1) → ℝ) (j : Fin (width x.i outC)) (y : ℝ) :=
  f (append (focus x j) (slopeHat x t * feature U k t (thetaHat x) (focus x j) + rowScale x t j * y))

def predict (x : Sample U K R k) (t : ℕ) (f : Row (k+1) → ℝ) :=
  (width x.i outC : ℝ)⁻¹ * ∑ j, ∫ y, conditional x t f j y ∂γ

lemma empirical_focus (x : Sample U K R k) (f : Row k → ℝ) (hr : Reads U outC f) :
    emp x outC f = (width x.i outC : ℝ)⁻¹ * ∑ j, f (focus x j) := by
  simp only [emp,winAvg_eq (le_outerWidth _ _),focus,hr.mask]

lemma focus_energy (x : Sample U K R k) (p : ℕ) :
    emp x outC (energy U outC p) = (width x.i outC : ℝ)⁻¹ * ∑ j, (1+‖focus x j‖)^p :=
  winAvg_eq (le_outerWidth _ _) _

/-- The active row evaluated against an output-class test sees only the
masked history and the standardized residual of the fresh column. -/
lemma standardized_row (j : Fin (width x.i outC)) (e : Row (width x.i outC))
    {P : Matrix (Fin (width x.i outC)) (Fin (width x.i outC)) ℝ}
    (hlev : P j j < 1) (hr : Reads U outC f) {m : Row k → ℝ} (hm : Reads U outC m) (s : ℝ) :
    f (append (rows x (Fin.castLE (le_outerWidth _ outC) j))
      (m (rows x (Fin.castLE (le_outerWidth _ outC) j)) + s * ((1 - P) *ᵥ e) j)) =
      f (append (focus x j) (m (focus x j) + s * √(1 - P j j) * ((projStd P *ᵥ e) j))) := by
  unfold focus
  rw [hm.mask, projStd_row_scale hlev, mul_assoc]
  apply hr
  intro l
  cases l using Fin.lastCases with
  | last => simp [append]
  | cast i =>
    intro hi
    change U.skeleton.outputClass i = outC at hi
    simp [append,VarDim.Program.mask,hi]

lemma on_fiber (ht : Link U k t) (ha : Admissible U K) (hk : k < K) (h : ∀ j, proj x t j j ≤ 1/2)
    (hr : Reads U outC f) (z : Row (Width x.i.val)) (j : Fin (width x.i outC)) :
    f (rows (push x z) (Fin.castLE (le_outerWidth _ outC) j)) =
      conditional x t f j ((projStd (proj x t) *ᵥ trim (le_outerWidth _ _) z) j) := by
  erw [active_link ht ha hk x z j]
  exact standardized_row j (trim (le_outerWidth _ _) z) ((h j).trans_lt (by norm_num)) hr
    (m := fun u => slopeHat x t * feature U k t (thetaHat x) u)
    (fun u v huv => congrArg (slopeHat x t * ·) (ht.read (thetaHat x) u v huv)) (scaleHat x)

lemma centered_fiber (ht : Link U k t) (ha : Admissible U K) (hk : k < K) (h : ∀ j, proj x t j j ≤ 1/2)
    (hr : Reads U outC f) (z : Row (Width x.i.val)) :
    emp (push x z) outC f - predict x t f =
      deviation (proj x t) (conditional x t f) (trim (le_outerWidth _ _) z) := by
  unfold emp predict deviation
  erw [winAvg_eq (le_outerWidth x.i.val.val outC),sum_sub_distrib,mul_sub]
  exact congrArg (· - _) (congrArg ((width x.i outC : ℝ)⁻¹ * ·)
    (sum_congr rfl fun j _ => on_fiber ht ha hk h hr z j))

lemma conditional_meas (hf : Measurable f) (x : Sample U K R k) (t j) :
    Measurable (conditional x t f j) :=
  hf.comp ((measurable_snoc _).comp (measurable_const.prodMk (measurable_const.add
    (measurable_const.mul measurable_id))))

lemma conditional_lp (hf : Test U outC A p f) (x : Sample U K R k) (t j) (r : ℕ) :
    MemLp (conditional x t f j) r γ :=
  affine_snoc_test_memLp hf.meas ⟨_,_,hf.growth⟩ _ _ _ r

def rawMoment (A a V S : ℝ) (p r : ℕ) := A^r * (1 + a * V + S)^(r*p) * gaussAbsMoment (r*p)

/-- The conditional r-th moments on the active window, from raw bounds on the fitted shift, scale and feature. -/
lemma conditional_moment_raw {V a S : ℝ} {d : ℕ} (hA : 0 ≤ A) (hf : Test U outC A p f) (hd : 1 ≤ d) (hV : 0 ≤ V)
    (hv : ∀ u, |feature U k t (thetaHat x) u| ≤ V * (1 + ‖u‖)^d) (ha : |slopeHat x t| ≤ a)
    (hs : ∀ j, 0 ≤ rowScale x t j ∧ rowScale x t j ≤ S) (r : ℕ) {D : ℝ}
    (hD : emp x outC (energy U outC (r*d*p)) ≤ D) :
    ∑ j, ∫ y, |conditional x t f j y|^r ∂γ ≤ width x.i outC * (rawMoment A a V S p r * D) := by
  have hn := width_pos x.i outC
  have hm := gauss_moment_nonneg (r*p)
  have ha0 : 0 ≤ a := (abs_nonneg _).trans ha
  have hc' : 0 ≤ rawMoment A a V S p r := by
    have hS : 0 ≤ S := (hs ⟨0, x.i.val.property outC⟩).1.trans (hs _).2
    unfold rawMoment
    positivity
  rw [focus_energy, inv_mul_le_iff₀ hn] at hD
  rw [mul_left_comm]
  refine le_trans ?_ (mul_le_mul_of_nonneg_left hD hc')
  rw [mul_sum]
  refine sum_le_sum fun j _ => ?_
  have he := smoothing_moment_le (f := fun u y => f (append u y)) (v := feature U k t (thetaHat x))
    (growth_append hA hf.growth) hd hV (fun u => (norm_eq_abs _).trans_le (hv u))
    (a := slopeHat x t) ((norm_eq_abs _).trans_le ha) (hs j).1 (hs j).2 r (focus x j)
  simpa only [conditional, rawMoment, inner_apply] using he

/-- The Lipschitz constant of the smoothing in the fitted shift and scale, from raw bounds. -/
def lipRaw (A a V S l : ℝ) (p : ℕ) :=
  A * (1 + a * V + S)^p * (V + 1) * gaussAbsMoment (p+2) / l

lemma lipRaw_nonneg {a V S l : ℝ} (hA : 0 ≤ A) (hV : 0 ≤ V) (ha : 0 ≤ a) (hS : 0 ≤ S) (hl : 0 < l) (p) :
    0 ≤ lipRaw A a V S l p := by
  have := gauss_moment_nonneg (p+2)
  unfold lipRaw
  positivity

def smoothed (U : Usage C M L) (t : ℕ) (θ : Row L) (a s : ℝ) (f : Row (k+1) → ℝ) :=
  kernel (fun u => a * feature U k t θ u) s f

lemma smooth_gap_raw {θ : Row L} {d : ℕ} {V α S l : ℝ} (hA : 0 ≤ A) (hf : Measurable f)
    (hg : ∀ u, |f u| ≤ A * (1 + ‖u‖)^p)
    (hd : 1 ≤ d) (hV : 0 ≤ V) (hv : ∀ u, |feature U k t θ u| ≤ V * (1 + ‖u‖)^d) {a a' s s' : ℝ}
    (ha : |a| ≤ α) (ha' : |a'| ≤ α) (hl : 0 < l) (hs : l ≤ s) (hs' : l ≤ s') (hu : s ≤ S) (hu' : s' ≤ S)
    (u : Row k) :
    |smoothed U t θ a s f u - smoothed U t θ a' s' f u| ≤
      lipRaw A α V S l p * (1 + ‖u‖)^(d*(p+1)) * (|a-a'| + |s-s'|) := by
  have H := abs_smoothK_sub_le (f := fun u y => f (append u y)) (v := feature U k t θ)
    (growth_append hA hg) (fun u => hf.comp ((measurable_snoc _).comp (measurable_const.prodMk measurable_id)))
    hd hV (fun u => (norm_eq_abs _).trans_le (hv u))
    ((norm_eq_abs a).trans_le ha) ((norm_eq_abs a').trans_le ha') hl hs hu hs' hu' u
  simpa only [smoothed,kernel,smoothK,inner_apply,norm_eq_abs,lipRaw,div_mul_eq_mul_div] using H

def common (x : Sample U K R k) (t : ℕ) (f : Row (k+1) → ℝ) :=
  emp x outC (smoothed U t (thetaHat x) (slopeHat x t) (scaleHat x) f)

lemma rowScale_nonneg_le (x : Sample U K R k) (t : ℕ) (j : Fin (width x.i outC)) :
    0 ≤ rowScale x t j ∧ rowScale x t j ≤ scaleHat x := by
  have hn := proj_nonneg x t j
  have hs : 0 ≤ scaleHat x := sqrt_nonneg _
  exact ⟨mul_nonneg hs (sqrt_nonneg _), mul_le_of_le_one_right hs (sqrt_le_one.mpr (by linarith))⟩

lemma rowScale_bounds {l S ς : ℝ} (hl : 0 < l) (hsc : 2*l ≤ scaleHat x) (hS : scaleHat x ≤ S) (hς : ς ≤ 1/2)
    (hp : ∀ j, proj x t j j ≤ ς) (j) :
    l ≤ rowScale x t j ∧ rowScale x t j ≤ S ∧ |rowScale x t j - scaleHat x| ≤ S * ς := by
  have hn := proj_nonneg x t j
  have hj := (hp j).trans hς
  let y := √(1 - proj x t j j)
  have he : y^2 = 1 - proj x t j j := sq_sqrt (by linarith)
  have hy : 1/2 ≤ y := by
    have : 0 ≤ y := sqrt_nonneg _
    nlinarith
  have hy' : y ≤ 1 := by nlinarith
  have hs : 0 ≤ scaleHat x := sqrt_nonneg _
  change l ≤ scaleHat x * y ∧ scaleHat x * y ≤ S ∧ |scaleHat x * y - scaleHat x| ≤ _
  refine ⟨by nlinarith, (rowScale_nonneg_le x t j).2.trans hS, ?_⟩
  rw [abs_of_nonpos (sub_nonpos.mpr (mul_le_of_le_one_right hs hy')), neg_sub, ← mul_one_sub]
  exact mul_le_mul hS (by nlinarith [hp j]) (by linarith) (hs.trans hS)

/-- The fitted conditional law against the common scale: leverage times the smoothing Lipschitz constant, from raw
bounds. -/
lemma leverage_gap (ht : Link U k t) (hA : 0 ≤ A) (hf : Test U outC A p f) {d : ℕ} {V α S l ς D : ℝ}
    (hd : 1 ≤ d) (hV : 0 ≤ V) (hv : ∀ u, |feature U k t (thetaHat x) u| ≤ V * (1 + ‖u‖)^d) (hsl : |slopeHat x t| ≤ α)
    (hl : 0 < l) (hsc : 2*l ≤ scaleHat x) (hS : scaleHat x ≤ S) (hς : ς ≤ 1/2) (hp : ∀ j, proj x t j j ≤ ς)
    (hD : emp x outC (energy U outC (d*(p+1))) ≤ D) :
    |predict x t f - common x t f| ≤ lipRaw A α V S l p * S * D * ς := by
  have hr : Reads U outC (smoothed U t (thetaHat x) (slopeHat x t) (scaleHat x) f) :=
    hf.reads.kernel (fun u v h => congrArg (slopeHat x t * ·) (ht.read (thetaHat x) u v h)) _
  have hn := width_pos x.i outC
  have hς0 : 0 ≤ ς := (proj_nonneg x t ⟨0, x.i.val.property outC⟩).trans (hp _)
  have hS0 : 0 ≤ S := (sqrt_nonneg _).trans hS
  have hα : 0 ≤ α := (abs_nonneg _).trans hsl
  rw [predict,common,empirical_focus _ _ hr, ← mul_sub, abs_mul,abs_of_pos (inv_pos.mpr hn),
    ← sum_sub_distrib]
  rw [focus_energy] at hD
  have hL := lipRaw_nonneg (S := S) hA hV hα hS0 hl p
  refine le_trans ?_ (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hD (mul_nonneg hL hS0)) hς0)
  let c := lipRaw A α V S l p * S * ς
  have hc : ∀ j, |(∫ y, conditional x t f j y ∂γ) -
      smoothed U t (thetaHat x) (slopeHat x t) (scaleHat x) f (focus x j)| ≤ c * (1+‖focus x j‖)^(d*(p+1)) := by
    intro j
    obtain ⟨hl', hh, hj⟩ := rowScale_bounds hl hsc hS hς hp j
    have hg := smooth_gap_raw hA hf.meas hf.growth hd hV hv hsl hsl hl hl' (by linarith) hh hS (focus x j)
    rw [sub_self,abs_zero,zero_add] at hg
    refine hg.trans ((mul_le_mul_of_nonneg_left hj (by positivity)).trans_eq ?_)
    unfold c
    ring
  refine (mul_le_mul_of_nonneg_left ((abs_sum_le_sum_abs _ _).trans (sum_le_sum fun j _ => hc j))
    (inv_nonneg.mpr hn.le)).trans_eq ?_
  rw [← mul_sum]
  unfold c
  ring

lemma emp_meas (h : Admissible U K) (hk : k ≤ K) (i : Region U K R) (a : C)
    {f : Row k → ℝ} (hf : Measurable f) :
    Measurable fun e : StageSeed i k => emp ⟨i,e⟩ a f :=
  measurable_winAvg (width i a) fun j => hf.comp ((measurable_pi_apply j).comp (rows_meas h hk i))

end TensorEngine.DyckTracking
