/- The kernel class, proved per registry entry once: the term chain rule (`Proofs/Core/TermEval.lean`), the NETSOR
   regularity class 𝒜 (`NetsorReg`), gates and support (`NetsorGate`, `NetsorSupport`, `NetsorRowGrowth`) read only
   these facts. -/
import TensorEngine.Core.Kernel
import TensorEngine.Proofs.Elementwise
import TensorEngine.Proofs.ActLower.Pointwise
import TensorEngine.Proofs.Gelu.Pointwise

noncomputable section

namespace TensorEngine.Core

instance : Term.Num ℝ := { decLt := Classical.decRel _ }

namespace Netsor.Kernel

open TensorEngine.Ops

def fn (k : Kernel) : ℝ → ℝ := k.apply
def vjp (k : Kernel) (dy x : ℝ) : ℝ := dy * k.slope x

theorem vjp_mul (k : Kernel) (dy x : ℝ) : k.vjp dy x = dy * k.vjp 1 x := by simp [vjp]

theorem hasDerivAt (k : Kernel) (x : ℝ) (h : k.kink → x ≠ 0) : HasDerivAt k.fn (k.slope x) x := by
  cases k <;> simp only [fn, apply, slope]
  · rcases (h rfl).lt_or_gt with hx | hx
    · simp only [reluVjp, not_lt.mpr hx.le, ↓reduceIte]
      refine (hasDerivAt_const x (0 : ℝ)).congr_of_eventuallyEq ?_
      filter_upwards [gt_mem_nhds hx] with y hy using max_eq_right (le_of_lt hy)
    · simp only [reluVjp, hx, ↓reduceIte]
      refine (hasDerivAt_id' x).congr_of_eventuallyEq ?_
      filter_upwards [lt_mem_nhds hx] with y hy using max_eq_left (le_of_lt hy)
  · exact (hasDerivAt_tanh' x).congr_deriv (by rw [tanhVjp_real, one_mul, sq])
  · have H := (hasDerivAt_id' x).mul (Real.hasDerivAt_sigmoid x)
    simp_rw [show (Ops.silu : ℝ → ℝ) = fun z => z * Real.sigmoid z from funext silu_real]
    exact H.congr_deriv (by rw [siluVjp_real]; ring)
  · rw [Gelu.geluVjp_one]
    exact Gelu.hasDerivAt_gelu x
  · exact geluTanh_hasDerivAt x
  · rw [show (Ops.sigmoid : ℝ → ℝ) = Real.sigmoid from funext sigmoid_real]
    exact (Real.hasDerivAt_sigmoid x).congr_deriv (by rw [sigmoidVjp_real]; ring)
  · exact Real.hasDerivAt_sin x
  · exact Real.hasDerivAt_cos x
  · rcases (h rfl).lt_or_gt with hx | hx
    · rw [ite_eq_left hx]
      refine (hasDerivAt_id' x).neg.congr_of_eventuallyEq ?_
      filter_upwards [gt_mem_nhds hx] with y hy using ite_eq_left hy
    · rw [ite_eq_right (not_lt.mpr hx.le), ite_eq_left hx]
      refine (hasDerivAt_id' x).congr_of_eventuallyEq ?_
      filter_upwards [lt_mem_nhds hx] with y hy using ite_eq_right (not_lt.mpr (le_of_lt hy))

theorem fn_continuous (k : Kernel) : Continuous k.fn := by
  cases k
  case relu => exact continuous_id.max continuous_const
  case abs =>
    refine continuous_id.abs.congr fun x => ?_
    simp only [fn, apply, id_eq]
    split <;> first | exact abs_of_neg ‹_› | exact abs_of_nonneg (not_lt.mp ‹_›)
  all_goals exact continuous_iff_continuousAt.2 fun x => (hasDerivAt _ x (by simp [kink])).continuousAt

theorem fn_abs (k : Kernel) (x : ℝ) : |k.fn x| ≤ 1 + |x| := by
  have hx := abs_nonneg x
  have h1 : (1 : ℝ) ≤ 1 + |x| := by linarith
  have h2 : |x| ≤ 1 + |x| := by linarith
  cases k <;> simp only [fn, apply]
  · rw [relu_real, abs_of_nonneg (le_max_right _ _)]
    exact max_le ((le_abs_self x).trans h2) (by linarith)
  · exact (Real.abs_tanh_lt_one x).le.trans h1
  · exact (abs_silu_facts x).1.trans h2
  · exact (Gelu.abs_gelu_le x).trans h2
  · rw [geluTanh_real, abs_mul, abs_div, abs_of_pos (by norm_num : (0 : ℝ) < 2)]
    refine le_trans (mul_le_mul_of_nonneg_left (abs_add_le _ _) (by positivity)) ?_
    rw [abs_one]
    apply le_trans _ h2
    exact (mul_le_mul_of_nonneg_left (add_le_add_right (Real.abs_tanh_lt_one _).le 1)
      (by positivity : 0 ≤ |x| / 2)).trans (by linarith)
  · rw [sigmoid_real, abs_of_pos (Real.sigmoid_pos x)]
    exact (Real.sigmoid_lt_one x).le.trans h1
  · exact (Real.abs_sin_le_one x).trans h1
  · exact (Real.abs_cos_le_one x).trans h1
  · split <;> simp

theorem slope_abs (k : Kernel) (x : ℝ) : |k.slope x| ≤ 2 := by
  cases k <;> simp only [slope]
  · unfold reluVjp
    split <;> norm_num
  · rw [tanhVjp_real, one_mul, ← sq, abs_of_nonneg (ActLower.sech_sq_nonneg x)]
    linarith [ActLower.sech_sq_le_one x]
  · linarith [ActLower.abs_siluVjp_le x]
  · rw [Gelu.geluVjp_one]
    linarith [Gelu.abs_geluD_le x]
  · rw [geluTanhVjp_real, one_mul]
    exact (geluTanh_deriv_abs_le x).trans (by norm_num)
  · rw [sigmoidVjp_real, one_mul, abs_le]
    constructor <;> nlinarith [Real.sigmoid_pos x, Real.sigmoid_lt_one x, sq_nonneg (Real.sigmoid x)]
  · exact (Real.abs_cos_le_one x).trans (by norm_num)
  · rw [abs_neg]
    exact (Real.abs_sin_le_one x).trans (by norm_num)
  · split_ifs <;> norm_num

theorem slope_continuousAt (k : Kernel) (x : ℝ) (h : k.kink → x ≠ 0) :
    ContinuousAt (k.slope : ℝ → ℝ) x := by
  have local_const (f : ℝ → ℝ) (h : ∀ᶠ y in nhds x, f y = f x) : ContinuousAt f x :=
    (continuousAt_const (y := f x)).congr (h.mono fun _ hy => hy.symm)
  have glob (f : Kernel) (hc : Continuous (fun z : ℝ => f.slope z)) : ContinuousAt (f.slope : ℝ → ℝ) x := hc.continuousAt
  cases k
  case relu | abs =>
    rcases (h rfl).lt_or_gt with hx | hx
    · apply local_const
      filter_upwards [gt_mem_nhds hx] with y hy
      simp [slope, reluVjp, hx, not_lt.mpr hx.le, show y < 0 from hy, not_lt.mpr (le_of_lt hy)]
    · apply local_const
      filter_upwards [lt_mem_nhds hx] with y hy
      simp [slope, reluVjp, hx, not_lt.mpr hx.le, show 0 < y from hy, not_lt.mpr (le_of_lt hy)]
  case gelu =>
    rw [show (Kernel.gelu.slope : ℝ → ℝ) = Gelu.geluD from funext Gelu.geluVjp_one]
    exact Gelu.continuous_geluD.continuousAt
  all_goals
    apply glob
    simp only [slope, tanhVjp_real, siluVjp_real, sigmoidVjp_real, geluTanhVjp_real, sin_real, cos_real]
    fun_prop

theorem slope_live (k : Kernel) : k.slope (1 : ℝ) ≠ 0 := by
  cases k <;> simp only [slope]
  · simp [reluVjp]
  · rw [tanhVjp_real, one_mul, ← sq]
    exact (sub_pos.mpr (Real.tanh_sq_lt_one 1)).ne'
  · exact (lt_of_lt_of_le (by norm_num) (ActLower.one_half_le_siluVjp zero_le_one)).ne'
  · rw [Gelu.geluVjp_one, Gelu.geluD]
    exact (add_pos (Gelu.normCdf_pos 1) (mul_pos one_pos (Gelu.normPdf_pos 1))).ne'
  · rw [geluTanhVjp_real]
    have h : ∀ t : ℝ, 0 < 1 + Real.tanh t := fun t => by linarith [(abs_lt.mp (Real.abs_tanh_lt_one t)).1]
    have h' : ∀ t : ℝ, 0 < 1 - Real.tanh t ^ 2 := fun t => sub_pos.mpr (Real.tanh_sq_lt_one t)
    exact (mul_pos one_pos (add_pos (div_pos (h _) (by norm_num))
      (mul_pos (by norm_num) (mul_pos (h' _) (by positivity))))).ne'
  · rw [sigmoidVjp_real]
    exact (mul_pos (mul_pos one_pos (sub_pos.mpr (Real.sigmoid_lt_one 1))) (Real.sigmoid_pos 1)).ne'
  · exact (Real.cos_pos_of_mem_Ioo ⟨by linarith [Real.pi_gt_three], by linarith [Real.pi_gt_three]⟩).ne'
  · exact neg_ne_zero.mpr (Real.sin_pos_of_pos_of_lt_pi one_pos (by linarith [Real.pi_gt_three])).ne'
  · norm_num

/-- A nonzero derivative anywhere rules out every constant, including a zero forward row. -/
theorem exists_ne (k : Kernel) (c : ℝ) : ∃ t, k.fn t ≠ c := by
  by_contra! h
  have hd := k.hasDerivAt 1 (fun _ => one_ne_zero)
  rw [show k.fn = fun _ => c from funext h] at hd
  exact k.slope_live (hd.unique (hasDerivAt_const 1 c))

theorem gate_open (k : Kernel) : ∃ U : Set ℝ, IsOpen U ∧ (1 : ℝ) ∈ U ∧ ∀ x ∈ U, k.vjp 1 x ≠ 0 := by
  obtain ⟨U, hU, ho, h1⟩ := mem_nhds_iff.mp
    ((k.slope_continuousAt 1 (fun _ => one_ne_zero)).eventually_ne k.slope_live)
  exact ⟨U, ho, h1, fun x hx => by simpa [vjp] using (show k.slope x ≠ 0 from hU hx)⟩

theorem vjp_measurable (k : Kernel) : Measurable (fun q : ℝ × ℝ => k.vjp q.1 q.2) := by
  have hs : Measurable (k.slope : ℝ → ℝ) :=
    measurable_of_continuousOn_compl_singleton 0 fun x hx =>
      (k.slope_continuousAt x fun _ => hx).continuousWithinAt
  exact measurable_fst.mul (hs.comp measurable_snd)

theorem vjp_continuousAt (k : Kernel) (dy x : ℝ) (h : k.kink → x ≠ 0) :
    ContinuousAt (fun q : ℝ × ℝ => k.vjp q.1 q.2) (dy, x) :=
  continuousAt_fst.mul ((k.slope_continuousAt x h).comp continuousAt_snd)

theorem vjp_abs (k : Kernel) (dy x : ℝ) : |k.vjp dy x| ≤ |dy| * 2 := by
  rw [vjp, abs_mul]
  exact mul_le_mul_of_nonneg_left (k.slope_abs x) (abs_nonneg dy)

end Netsor.Kernel
end TensorEngine.Core
