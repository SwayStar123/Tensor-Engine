import TensorEngine.Proofs.BorelFeedback.VarDim.RankSweep
import TensorEngine.Proofs.BorelFeedback.VarDim.SmoothWindowOsc

open Filter MeasureTheory ProbabilityTheory
open scoped Topology

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs.Measurable

variable {ι : Type} [TopologicalSpace ι] {d : ℕ} {a : ι} {μ : Measure (Row d)}

/-- A positive innovation smooths the last coordinate, with the old coordinates held fixed. -/
lemma Sweep.gaussian (hμ : PolyMoments μ) {m : ι → Row d → ℝ} (hm : Sweep μ a m)
    {s : ι → ℝ} (hs : ContinuousAt s a) (hp : 0 < s a)
    {g : Row (d+1) → ℝ} (hg : Measurable g) (hG : PolyBounded g) :
    Sweep μ a (fun b u => smooth (fun z => g (Fin.snoc z.1 z.2)) u (m b u) (s b)) := by
  obtain ⟨B,hB,hb⟩ := hm.bound
  obtain ⟨C,hC,p,hP⟩ := hG.exists_nonneg
  let lo := s a/2
  let hi := s a+1
  have hlo : 0 < lo := half_pos hp
  have hhi : 0 ≤ hi := by unfold hi; positivity
  have h₀ : s a ∈ Set.Icc lo hi := ⟨(half_lt_self hp).le,(lt_add_one _).le⟩
  have ht := hs.eventually (Icc_mem_nhds (half_lt_self hp) (lt_add_one _))
  let J := ∫ z : ℝ, (1+|z|)^p ∂gaussianReal 0 1
  have hJ : 0 ≤ J := integral_nonneg fun _ => by positivity
  let w (u : Row d) := 1+‖u‖
  have hw : Weight w := (Weight.const zero_le_one).add Weight.norm
  let V (u : Row d) := C * (w u + B u + hi)^p * J
  have hV : Weight V := ((Weight.const hC).mul
    (((hw.add hB).add (Weight.const hhi)).pow p)).mul (Weight.const hJ)
  refine ⟨fun b => (measurable_window_smooth hg (s b)).comp
    (measurable_id.prodMk (hm.meas b)),⟨V,hV,?_⟩,?_⟩
  · filter_upwards [ht,hb] with b ht hb u
    have hu := affine_snoc_test_moment_le hC hg hP u (m b u) (s b) 1
    simp only [pow_one,mul_one] at hu
    have hmag : conditionalMagnitude u (m b u) (s b) ≤ w u + B u + hi := by
      unfold conditionalMagnitude
      rw [abs_of_pos (hlo.trans_le ht.1)]
      exact add_le_add (add_le_add_right (hb _) _) ht.2
    exact abs_integral_le_integral_abs.trans (hu.trans (mul_le_mul_of_nonneg_right
      (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (conditionalMagnitude_nonneg _ _ _) hmag _) hC) hJ))
  let S := smoothConstant C p lo hi
  have hS : 0 ≤ S := smoothConstant_nonneg' hC hlo hhi _
  let W (u : Row d) := S * ((w u)^p + (B u)^p + (B u+B u)^p + 1)
  have hW : Weight W := (Weight.const hS).mul
    ((((hw.pow p).add (hB.pow p)).add ((hB.add hB).pow p)).add (Weight.const zero_le_one))
  have hs' : Sweep μ a (fun b _ => s b) := Sweep.parameter hs
  refine ((hm.small.add hs'.small hμ).mul hW).mono ?_
  have hF (u : Row d) (y : ℝ) : |g (Fin.snoc u y)| ≤ C * (1+‖u‖+|y|)^p := by
    refine (hP _).trans (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) ?_ _) hC)
    linarith [Limits.norm_snoc_le u y]
  filter_upwards [hb,ht] with b h ht u
  have hbase := hb.self_of_nhds u
  have hdiff := (abs_sub (m b u) (m a u)).trans (add_le_add (h u) hbase)
  refine (gaussian_density_path (hg.comp (measurable_snoc d)) p hF hlo ht h₀ u
    (m b u) (m a u)).trans ?_
  unfold W
  rw [mul_right_comm S]
  apply mul_le_mul_of_nonneg_right _ (by positivity)
  exact mul_le_mul_of_nonneg_left (add_le_add_left (add_le_add
    (add_le_add_right (pow_le_pow_left₀ (abs_nonneg _) hbase p) _)
    (pow_le_pow_left₀ (abs_nonneg _) hdiff p)) _) hS

end TensorEngine.BorelFeedback.VarDim
