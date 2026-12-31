/- The generated product rule on rows represented in AdamNet gauge.
   The ray can rescale the executed rows; it does not change the run itself. -/
import TensorEngine.Proofs.AdamNet.ProductLimit
import TensorEngine.Proofs.RuleCheck.Exp
import TensorEngine.Rules.Backward

open MeasureTheory Filter Finset

noncomputable section

namespace TensorEngine.Programs.AdamNet

open TensorEngine.Rules

private lemma RowStats.bounded {M : ℕ} {F : (n : ℕ) → (Idx M n → ℝ) → Fin n → ℝ} {c : ℝ}
    (h : RowStats F c) :
    ∃ C : ℝ, ∀ n i, (∫ W, F n W i ∂matsLaw M n) ≤ C := by
  obtain ⟨N, hN⟩ := eventually_atTop.1 (h.entry 1 one_pos)
  let b (n : ℕ) := ∑ i, |∫ W, F n W i ∂matsLaw M n|
  refine ⟨max (∑ n ∈ range N, b n) (c + 1), fun n i => ?_⟩
  rcases lt_or_ge n N with hn | hn
  · refine le_max_of_le_left ((le_abs_self _).trans ?_)
    exact (single_le_sum (f := fun i => |∫ W, F n W i ∂matsLaw M n|) (fun _ _ => abs_nonneg _)
      (mem_univ i)).trans (single_le_sum (f := b) (fun _ _ => sum_nonneg fun _ _ => abs_nonneg _) (mem_range.mpr hn))
  · exact le_max_of_le_right (by linarith [(abs_lt.mp (hN n hn i)).2])

/-- Unscaled, uniform-in-coordinate version shared by ordinary Adam and
    scheduled AdamW. No nondegeneracy needed for the all-width upper. -/
theorem RowStats.entry_bounds {M : ℕ} {F : (n : ℕ) → (Idx M n → ℝ) → Fin n → ℝ} {c : ℝ}
    (h : RowStats F c) :
    (∃ B : ℝ, ∀ n i, (∫ W, F n W i ∂matsLaw M n) ≤ B) ∧
    ((∃ l > (0 : ℝ), ∀ᶠ n in atTop, ∀ i, l ≤ ∫ W, F n W i ∂matsLaw M n) ↔ 0 < c) := by
  refine ⟨h.bounded, ?_⟩
  constructor
  · rintro ⟨l,hl,e⟩
    obtain ⟨n,hn,hu,hc⟩ := ((eventually_gt_atTop 0).and (e.and (h.entry _ (half_pos hl)))).exists
    let i : Fin n := ⟨0,hn⟩
    linarith [hu i, (abs_lt.mp (hc i)).2]
  · intro hc
    refine ⟨c / 2, half_pos hc, ?_⟩
    filter_upwards [h.entry _ (half_pos hc)] with n hn
    intro i
    linarith [(abs_lt.mp (hn i)).1]

namespace Net

open Exp

variable {Tag Mat Vec : Type} [Fintype Tag] [Fintype Vec] [Fintype Mat]
  (net : Net Tag Mat Vec) (A : Finset String) (r : String → ℝ)

/-- The upper side holds at every width, the lower side eventually exactly for
    jointly nonzero limit rows. N sets the two multipliers; one may take N = n. -/
def ProductScale (T t : ℕ) (dy gate : RE Tag Vec) (g b m : Exp) : Prop :=
  let energy (n : ℕ) (i : Fin n) (N : ℝ) :=
    ∫ W, Ops.mulElem (N ^ val A r g * net.trained T t dy W i)
      (N ^ val A r b * net.trained T t gate W i) ^ 2 ∂matsLaw (net.nMat T) n
  (∃ C : ℝ, ∀ n i N, 1 ≤ N → energy n i N ≤ C * N ^ (2 * val A r m)) ∧
  ((∃ c > (0 : ℝ), ∀ᶠ n in atTop, ∀ i N, 1 ≤ N → c * N ^ (2 * val A r m) ≤ energy n i N) ↔
    ∃ ξ, net.productRow T t dy ξ ≠ 0 ∧ net.productRow T t gate ξ ≠ 0)

variable {net} {T t : ℕ} (hp : net.Poly) (hwf : net.WF) (ht : t ≤ T)
include hp hwf ht

private lemma productScale_of_val {dy gate : RE Tag Vec} (hd : dy.Poly) (hb : gate.Poly)
    {g b m : Exp} (hm : val A r m = val A r g + val A r b) :
    net.ProductScale A r T t dy gate g b m := by
  dsimp only [ProductScale]
  let V := fun (n : ℕ) (W : Idx (net.nMat T) n → ℝ) (i : Fin n) =>
    Ops.mulElem (net.trained T t dy W i) (net.trained T t gate W i) ^ 2
  obtain ⟨_, hs, hpos⟩ := mul_backward_limit hp hwf ht hd hb
  have he (n : ℕ) (i : Fin n) (N : ℝ) (hN : 1 ≤ N) :
      (∫ W, Ops.mulElem (N ^ val A r g * net.trained T t dy W i)
        (N ^ val A r b * net.trained T t gate W i) ^ 2 ∂matsLaw (net.nMat T) n) =
      (∫ W, V n W i ∂matsLaw (net.nMat T) n) * N ^ (2 * val A r m) := by
    rw [← integral_mul_const, two_mul, Real.rpow_add (by linarith : 0 < N), hm,
      Real.rpow_add (by linarith : 0 < N)]
    exact integral_congr_ae (ae_of_all _ fun W => by
      unfold V Ops.mulElem
      ring)
  obtain ⟨⟨C, hC⟩,hlower⟩ := hs.entry_bounds
  refine ⟨⟨C, fun n i N hN => ?_⟩, ?_⟩
  · rw [he n i N hN]
    exact mul_le_mul_of_nonneg_right (hC n i) (Real.rpow_nonneg (by linarith) _)
  rw [← hpos, ← hlower]
  constructor
  · rintro ⟨c,hc,h⟩
    refine ⟨c,hc,h.mono fun n hn i => ?_⟩
    simpa only [Real.one_rpow, one_mul, mul_one] using hn i 1 le_rfl
  · rintro ⟨c,hc,h⟩
    refine ⟨c,hc,h.mono fun n hn i N hN => ?_⟩
    rw [he n i N hN]
    exact mul_le_mul_of_nonneg_right (hn i) (Real.rpow_nonneg (by linarith) _)

/-- Both exponents returned by the shipped backward rule set (`ruleBackward`), for arbitrary ray
    multipliers on three trained rows. No premise about independence or their moments. -/
theorem mul_backward_rule {dy u v : RE Tag Vec} (hd : dy.Poly) (hu : u.Poly) (hv : v.Poly)
    (op : OpInfo) (hk : op.kind = "mul") (g x y : Exp) (p : Option ParamScales)
    (factor : Option Exp) (a : Assumptions) (s : Effects) :
    ∃ mx my, (ruleBackward op [x, y] g p factor a).run s = .ok ([some mx, some my], s) ∧
      net.ProductScale A r T t dy v g y mx ∧ net.ProductScale A r T t dy u g x my := by
  refine ⟨(Exp.one.add g).add y, (Exp.one.add g).add x, ?_,
    productScale_of_val A r hp hwf ht hd hv (by simp),
    productScale_of_val A r hp hwf ht hd hu (by simp)⟩
  simp [ruleBackward, hk, Claims.MUL_BACKWARD]
  rfl

end Net

end TensorEngine.Programs.AdamNet
