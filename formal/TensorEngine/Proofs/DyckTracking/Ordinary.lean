/- Ordinary averages: a fixed population kernel plus an unweighted smoothing error. -/
import TensorEngine.Proofs.DyckTracking.Skip

open MeasureTheory ProbabilityTheory Finset Filter Real
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k t : ℕ} {R : ℝ} {U : Usage C M}
local notation "outC" => U.skeleton.outputClass k
local notation "inC" => U.skeleton.inputClass k

variable {I : Type} [Countable I] {v : I → ℕ} {p : ℕ} {A : ℝ} {w : ℕ → ℝ} {f : Row (k+1) → ℝ}

def Q (i : Region U K R) (f : Row (k+1) → ℝ) :=
  kernel (meanAt U i.val k) (scale i k) f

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

variable (H : Step U K R k t) (b : Band U K R k t)
include H

lemma Step.Q_reads (i : Region U K R) (hf : Reads U outC f) : Reads U outC (Q i f) := by
  unfold Q
  rw [H.link.mean H.adm H.bound]
  exact hf.kernel (fun u v h => congrArg (_ * ·) (H.link.read u v h)) _

lemma Step.smooth_reads (hf : Reads U outC f) (a s : ℝ) : Reads U outC (smoothed U t a s f) :=
  hf.kernel (fun u v h => congrArg (a * ·) (H.link.read u v h)) _

omit H in
lemma Step.mean_bound (b : Band U K R k t) (i : Region U K R) :
    |slope U k t i.val| ≤ centre b := by
  refine (b.coef i).trans (mul_le_mul (le_add_of_nonneg_right zero_le_one) ?_
    (refocus_nonneg _ _ _ _) (by linarith [b.big]))
  exact (le_add_of_nonneg_right (floor_pos i outC).le).trans (b.mass i)

include b in
private lemma ordinary_error (hA : 0 ≤ A) (p : ℕ) {ε : ℝ} (he : 0 < ε) :
    ∀ᶠ x in high U K R k, ∀ f : Row (k+1) → ℝ, Test U outC A p f →
      |common x t f - emp x outC (Q x.i f)| ≤ ε := by
  obtain ⟨D,hD,hb⟩ := H.prev.energy H.old outC (b.d*(p+1))
  obtain ⟨δ,hd,hs,hc⟩ := choose_tol (lt_min (by norm_num : (0:ℝ) < 1/2) b.low) he
    (lipCost b A p * (b.B+1) * D)
  filter_upwards [hb,H.ready hd] with x hx h g hg
  have hh := h.band b hs
  have hn := lip_nonneg b hA p
  have hB := b.big
  let c := lipCost b A p * (b.B+1) * δ
  have bound (u : Row k) : |smoothed U t (slopeHat x t) (scaleHat x) g u - Q x.i g u| ≤
      c * (1 + ‖u‖)^(b.d*(p+1)) := by
    have H' := smooth_gap b hA hg.meas hg.growth hh.1 (Step.mean_bound b x.i)
      (show b.l ≤ scaleHat x by linarith [hh.2.1,b.low])
      (show b.l ≤ scale x.i k by linarith [(b.range x.i).1,b.low]) hh.2.2 (by linarith [(b.range x.i).2]) u
    unfold Q
    rw [H.link.mean H.adm H.bound]
    refine H'.trans ((mul_le_mul_of_nonneg_left (add_le_add
      (h.1.trans (mul_le_mul_of_nonneg_left (b.mass x.i) hd.le)) h.2.1) (by positivity)).trans_eq ?_)
    unfold c
    ring
  unfold common
  rw [← emp_sub]
  have hr : Reads U outC (fun u => smoothed U t (slopeHat x t) (scaleHat x) g u - Q x.i g u) :=
    fun u v h => congrArg₂ (· - ·) (H.smooth_reads hg.reads _ _ u v h) (H.Q_reads x.i hg.reads u v h)
  refine (emp_le x _ hr bound).trans ((mul_le_mul_of_nonneg_left hx ?_).trans ?_)
  · unfold c
    have := zero_le_one.trans hB
    positivity
  · exact le_trans (le_of_eq (by
      unfold c
      ring)) hc

include b in
lemma ordinary_common (hv : Tariff I v) (hA : 0 ≤ A)
    {F : Region U K R → I → Row (k+1) → ℝ} (hf : ∀ i j, Test U outC A p (F i j)) :
    Accurate v (fun _ _ => 1) (fun x : Sample U K R k => fun j => common x t (F x.i j) - pop x.i (F x.i j)) := by
  obtain ⟨V,d,l,S,ht⟩ := H.next.steps k (Nat.lt_succ_self _)
  have hg (i j) : Test U outC (A * |kernelCost V S p|) (d*p) (Q i (F i j)) := by
    have h := ht.channel i
    refine ⟨H.Q_reads i (hf i j).reads,kernel_meas h.meas _ (hf i j).meas,fun u => ?_⟩
    exact (h.growth_kernel hA (hf i j).growth u).trans (mul_le_mul_of_nonneg_right
      (mul_le_mul_of_nonneg_left (le_abs_self _) hA) (by positivity))
  intro ε he
  filter_upwards [ordinary_error H b hA p (half_pos he),
    H.prev.plain outC v hv _ (by positivity) _ _ hg _ (half_pos he)] with x hx h j
  rw [H.pop_kernel x.i (hf x.i j).meas ⟨_,_,(hf x.i j).growth⟩]
  have h1 := (hx _ (hf x.i j)).trans (le_mul_of_one_le_right (half_pos he).le (hv.one j))
  exact (abs_sub_le _ _ _).trans ((add_le_add h1 (h j)).trans_eq (by ring))

include b in
theorem live_plain : Plain U K R (k+1) outC := by
  intro I _ v hv A hA p F hf
  exact H.advance b hv hA hf (fun i _ => floor_le _ _) (ordinary_common H b hv hA hf)

end TensorEngine.DyckTracking
