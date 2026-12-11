/- Round 3, area Steps: which input changes attain the spectral gain (`transpose_reuse_mixed`) and the gain bound for
   an input change with ANY dependence on W (`transpose_reuse_upper`, in expectation; `transpose_reuse_spectral`, the
   tight form with high probability for Gaussian W, from `RectOpNorm.lean`). General lemmas in `StepsBound.lean`;
   the moments of W W^T dy in `ReuseMoments.lean`. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Generated.Steps
import TensorEngine.Proofs.Composition3.Layer
import TensorEngine.Proofs.Composition3.RectOpNorm
import TensorEngine.Proofs.Composition3.ReuseMoments
import TensorEngine.Proofs.Composition3.StepsBound
import TensorEngine.Proofs.Linear
import TensorEngine.Proofs.Gram

open MeasureTheory ProbabilityTheory

namespace TensorEngine

open Ops

/-- `transpose_reuse_mixed`: dx = Wᵀv k + e (e ⟂ W, mean zero): exact second moments, no cross terms. -/
theorem transpose_reuse_mixed_holds : transpose_reuse_mixed_identity := by
  intro Ω _ _ m p k s μ4 W v e hW hind hmean hvar h4 he2 hWe hemean
  have hmeas : ∀ i j, AEMeasurable (W i j) := fun i j => (hW i j).aestronglyMeasurable.aemeasurable
  have hW2 : ∀ i j, MemLp (W i j) 2 := fun i j => (hW i j).mono_exponent (by norm_num)
  have m2 := column_second_moment W s hind hmeas hmean hvar
  have hrow : ∀ i j j', j ≠ j' → ∫ ω, W i j ω * W i j' ω = 0 := by
    intro i j j' h
    have hne : ((i, j) : Fin p × Fin m) ≠ (i, j') := fun h' => h (congrArg Prod.snd h')
    have := indep_pair_integral W hind hmeas hne (f := fun x => x) (g := fun x => x) continuous_id
      continuous_id
    simpa [hmean] using this
  -- the backward CLT (as in `transpose_reuse_action`) and the W W^T v moment
  have hB2 : ∀ j, ∫ ω, (Ops.linearT k (fun i' j' => W i' j' ω) v j) ^ 2 = k ^ 2 * (s ^ 2 * ∑ i, v i ^ 2) := by
    intro j
    have h := second_moment_weighted_uncorr s (fun a => W a j) v (fun a => hW2 a j)
      (fun a a' h => by simp [m2 a a' j, Ne.symm h]) (fun a => hvar a j)
    simp only [linearT_apply]
    calc ∫ ω, ((∑ a, v a * W a j ω) * k) ^ 2 = ∫ ω, k ^ 2 * (∑ a, W a j ω * v a) ^ 2 := by
          congr 1; ext ω
          rw [show (∑ a, v a * W a j ω) = ∑ a, W a j ω * v a from
            Finset.sum_congr rfl fun a _ => mul_comm _ _]
          ring
      _ = k ^ 2 * (s ^ 2 * ∑ i, v i ^ 2) := by rw [integral_const_mul, h]
  have hA2 := transpose_reuse_second_moment W k s μ4 v hW hind hmean hvar h4
  -- the backprop part B_j = (Σ_a v_a W_aj) k, a function of the array W
  set WA : Ω → Fin p × Fin m → ℝ := fun ω q => W q.1 q.2 ω with hWA
  have hB : ∀ j, MemLp (fun ω => Ops.linearT k (fun i' j' => W i' j' ω) v j) 2 := fun j =>
    memLp_backward k W v j fun a => hW2 a j
  have hBe : ∀ j, Integrable (fun ω => Ops.linearT k (fun i' j' => W i' j' ω) v j * e j ω) ∧
      ∫ ω, Ops.linearT k (fun i' j' => W i' j' ω) v j * e j ω = 0 := by
    intro j
    have hg : Measurable (fun M : Fin p × Fin m → ℝ => (∑ a, v a * M (a, j)) * k) := by fun_prop
    have h := Comp3.mixed_cross_zero WA (e j) (fun M : Fin p × Fin m → ℝ => (∑ a, v a * M (a, j)) * k) hg
      (by simpa only [hWA, linearT_apply] using (hB j).integrable one_le_two) ((he2 j).integrable one_le_two)
      (hWe.comp measurable_id (measurable_pi_apply j)) (hemean j)
    simpa only [hWA, linearT_apply] using h
  refine ⟨?_, ?_⟩
  · -- (1) the input change's second moment
    have hj : ∀ j, ∫ ω, (Ops.linearT k (fun i' j' => W i' j' ω) v j + e j ω) ^ 2
        = k ^ 2 * (s ^ 2 * ∑ i, v i ^ 2) + ∫ ω, (e j ω) ^ 2 := by
      intro j
      have h1 : Integrable (fun ω => (Ops.linearT k (fun i' j' => W i' j' ω) v j) ^ 2) := (hB j).integrable_sq
      have h2 : Integrable (fun ω => 2 * (Ops.linearT k (fun i' j' => W i' j' ω) v j * e j ω)) :=
        (hBe j).1.const_mul 2
      have h3 : Integrable (fun ω => (e j ω) ^ 2) := (he2 j).integrable_sq
      have h12 : Integrable (fun ω => (Ops.linearT k (fun i' j' => W i' j' ω) v j) ^ 2
          + 2 * (Ops.linearT k (fun i' j' => W i' j' ω) v j * e j ω)) := h1.add h2
      calc ∫ ω, (Ops.linearT k (fun i' j' => W i' j' ω) v j + e j ω) ^ 2
          = ∫ ω, ((Ops.linearT k (fun i' j' => W i' j' ω) v j) ^ 2
              + 2 * (Ops.linearT k (fun i' j' => W i' j' ω) v j * e j ω)) + (e j ω) ^ 2 := by
            congr 1; ext ω; ring
        _ = _ := by
            rw [integral_add h12 h3, integral_add h1 h2, integral_const_mul, (hBe j).2, hB2 j]
            ring
    simp only [hj, Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    ring
  · -- (2) the output: A (backprop part through W again) + C (W on the independent part)
    set A : Fin p → Ω → ℝ := fun i ω =>
      Ops.linear k (fun i' j => W i' j ω) (Ops.linearT k (fun i' j => W i' j ω) v) i with hAdef
    set C : Fin p → Ω → ℝ := fun i ω => Ops.linear k (fun i' j => W i' j ω) (fun j => e j ω) i with hCdef
    have hsplit : ∀ i ω, Ops.linear k (fun i' j => W i' j ω)
        (fun j => Ops.linearT k (fun i' j' => W i' j' ω) v j + e j ω) i = A i ω + C i ω := by
      intro i ω
      simp only [hAdef, hCdef, linear_apply, mul_add, Finset.sum_add_distrib, add_mul]
    -- A_i ∈ L² (products of two L⁴ variables), C_i ∈ L² (W ⟂ e)
    have hB4 : ∀ j, MemLp (fun ω => Ops.linearT k (fun i' j' => W i' j' ω) v j) 4 := by
      intro j
      simp only [linearT_apply]
      exact (memLp_finsetSum _ fun a _ => (hW a j).const_mul (v a)).mul_const k
    have hA : ∀ i, MemLp (A i) 2 := by
      intro i
      have hj : ∀ j, MemLp (fun ω => W i j ω * Ops.linearT k (fun i' j' => W i' j' ω) v j) 2 := fun j =>
        ((hW i j).mul (hB4 j) : MemLp (W i j * fun ω => Ops.linearT k (fun i' j' => W i' j' ω) v j) 2)
      have := (memLp_finsetSum Finset.univ fun j _ => hj j).mul_const k
      simpa only [hAdef, linear_apply] using this
    have hWrow_e : ∀ i, IndepFun (fun ω j => W i j ω) (fun ω j => e j ω) := fun i =>
      hWe.comp (φ := fun M : Fin p × Fin m → ℝ => fun j => M (i, j)) (by fun_prop) measurable_id
    have hC : ∀ i, MemLp (C i) 2 := fun i => by
      simpa only [hCdef, linear_apply] using
        Comp3.layer_memLp k (fun j ω => W i j ω) e (fun j => hW2 i j) he2 (hWrow_e i)
    have hC2 : ∀ i, ∫ ω, (C i ω) ^ 2 = k ^ 2 * (s ^ 2 * ∑ j, ∫ ω, (e j ω) ^ 2) := by
      intro i
      simp only [hCdef]
      have hq : ∀ ω, (Ops.linear k (fun i' j => W i' j ω) (fun j => e j ω) i) ^ 2
          = (∑ j, k * (W i j ω * e j ω)) ^ 2 := fun ω => by
        rw [linear_apply, Finset.sum_mul]
        congr 1; exact Finset.sum_congr rfl fun j _ => by ring
      simp_rw [hq]
      exact Gram.expand_rows (W i) e k s (hWrow_e i) (fun j => hW2 i j) he2 (hrow i) fun j => hvar i j
    -- the cross term vanishes: A_i C_i = Σ_b (A_i W_ib k) e_b with e_b ⟂ W, mean zero
    have hAC : ∀ i, ∫ ω, A i ω * C i ω = 0 := by
      intro i
      have hterm : ∀ b, Integrable (fun ω => (A i ω * W i b ω * k) * e b ω) ∧
          ∫ ω, (A i ω * W i b ω * k) * e b ω = 0 := by
        intro b
        have hg : Measurable (fun M : Fin p × Fin m → ℝ =>
            ((∑ j, M (i, j) * ((∑ a, v a * M (a, j)) * k)) * k) * M (i, b) * k) := by fun_prop
        have hgi : Integrable (fun ω => A i ω * W i b ω * k) :=
          ((hA i).integrable_mul (hW2 i b)).mul_const k
        have h := Comp3.mixed_cross_zero WA (e b)
          (fun M : Fin p × Fin m → ℝ => ((∑ j, M (i, j) * ((∑ a, v a * M (a, j)) * k)) * k) * M (i, b) * k) hg
          (by simpa only [hWA, hAdef, linear_apply, linearT_apply] using hgi) ((he2 b).integrable one_le_two)
          (hWe.comp measurable_id (measurable_pi_apply b)) (hemean b)
        simpa only [hWA, hAdef, linear_apply, linearT_apply] using h
      have hexp : ∀ ω, A i ω * C i ω = ∑ b, (A i ω * W i b ω * k) * e b ω := by
        intro ω
        have hc : C i ω = (∑ b, W i b ω * e b ω) * k := by simp only [hCdef, linear_apply]
        rw [hc, Finset.sum_mul, Finset.mul_sum]
        exact Finset.sum_congr rfl fun b _ => by ring
      simp_rw [hexp]
      rw [integral_finsetSum _ fun b _ => (hterm b).1]
      exact Finset.sum_eq_zero fun b _ => (hterm b).2
    have hi : ∀ i, ∫ ω, (Ops.linear k (fun i' j => W i' j ω)
        (fun j => Ops.linearT k (fun i' j' => W i' j' ω) v j + e j ω) i) ^ 2
        = (∫ ω, (A i ω) ^ 2) + k ^ 2 * (s ^ 2 * ∑ j, ∫ ω, (e j ω) ^ 2) := by
      intro i
      simp_rw [hsplit i]
      have h1 : Integrable (fun ω => (A i ω) ^ 2) := (hA i).integrable_sq
      have h2 : Integrable (fun ω => 2 * (A i ω * C i ω)) := ((hA i).integrable_mul (hC i)).const_mul 2
      have h3 : Integrable (fun ω => (C i ω) ^ 2) := (hC i).integrable_sq
      have h12 : Integrable (fun ω => (A i ω) ^ 2 + 2 * (A i ω * C i ω)) := h1.add h2
      calc ∫ ω, (A i ω + C i ω) ^ 2 = ∫ ω, ((A i ω) ^ 2 + 2 * (A i ω * C i ω)) + (C i ω) ^ 2 := by
            congr 1; ext ω; ring
        _ = _ := by
            rw [integral_add h12 h3, integral_add h1 h2, integral_const_mul, hAC i, hC2 i]
            ring
    have hA2' : ∑ i, ∫ ω, (A i ω) ^ 2 = k ^ 4 * ((m : ℝ) * ((((m : ℝ) + p - 2) * s ^ 4 + μ4) * ∑ i, v i ^ 2)) :=
      hA2
    simp only [hi, Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    rw [hA2']
    ring

/-- E |WᵀW|_F² for independent entries: m p ((m + p − 2) s⁴ + μ4). -/
theorem gram_frob_second_moment {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    {m p : ℕ} (s μ4 : ℝ) (W : Fin p → Fin m → Ω → ℝ) (hW : ∀ i j, MemLp (W i j) 4)
    (hind : iIndepFun (fun q : Fin p × Fin m => W q.1 q.2)) (hmean : ∀ i j, ∫ ω, W i j ω = 0)
    (hvar : ∀ i j, ∫ ω, (W i j ω) ^ 2 = s ^ 2) (h4 : ∀ i j, ∫ ω, (W i j ω) ^ 4 = μ4) :
    ∫ ω, ∑ j, ∑ j', (∑ i, W i j ω * W i j' ω) ^ 2 = (m : ℝ) * p * (((m : ℝ) + p - 2) * s ^ 4 + μ4) := by
  have hmeas : ∀ i j, AEMeasurable (W i j) := fun i j => (hW i j).aestronglyMeasurable.aemeasurable
  have hexp : ∀ ω (j j' : Fin m), (∑ i, W i j ω * W i j' ω) ^ 2
      = ∑ i, ∑ a, W i j ω * W a j ω * (W i j' ω * W a j' ω) := by
    intro ω j j'
    rw [sq, Finset.sum_mul_sum]
    exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun a _ => by ring
  have hint : ∀ (i a : Fin p) (j j' : Fin m), Integrable (fun ω => W i j ω * W a j ω * (W i j' ω * W a j' ω)) :=
    fun i a j j' => integrable_mul4 (hW i j) (hW a j) (hW i j') (hW a j')
  simp_rw [hexp]
  rw [integral_finsetSum _ fun j _ => integrable_finsetSum _ fun j' _ => integrable_finsetSum _ fun i _ =>
    integrable_finsetSum _ fun a _ => hint i a j j']
  have hcell : ∀ (j j' : Fin m), ∫ ω, ∑ i, ∑ a, W i j ω * W a j ω * (W i j' ω * W a j' ω)
      = (p : ℝ) * (if j = j' then ((p : ℝ) - 1) * s ^ 4 + μ4 else s ^ 4) := by
    intro j j'
    rw [integral_finsetSum _ fun i _ => integrable_finsetSum _ fun a _ => hint i a j j']
    have hi : ∀ i, ∫ ω, ∑ a, W i j ω * W a j ω * (W i j' ω * W a j' ω)
        = if j = j' then ((p : ℝ) - 1) * s ^ 4 + μ4 else s ^ 4 := by
      intro i
      rw [integral_finsetSum _ fun a _ => hint i a j j']
      simp only [fourth_mixed_moment W s μ4 hind hmeas hmean hvar h4, ↓reduceIte]
      split_ifs with hjj
      · have : ∀ a : Fin p, (if a = i then μ4 else s ^ 4) = s ^ 4 + (if a = i then μ4 - s ^ 4 else 0) := by
          intro a; split_ifs <;> ring
        simp only [this, Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
          nsmul_eq_mul, Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
        ring
      · have : ∀ a : Fin p, (if a = i then s ^ 2 else 0) * (if a = i then s ^ 2 else 0)
            = if a = i then s ^ 4 else 0 := by
          intro a; split_ifs <;> ring
        simp only [this, Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
    simp only [hi, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  have hrow : ∀ j : Fin m, ∫ ω, ∑ j', ∑ i, ∑ a, W i j ω * W a j ω * (W i j' ω * W a j' ω)
      = (p : ℝ) * ((m : ℝ) * s ^ 4 + (((p : ℝ) - 2) * s ^ 4 + μ4)) := by
    intro j
    rw [integral_finsetSum _ fun j' _ => integrable_finsetSum _ fun i _ => integrable_finsetSum _ fun a _ =>
      hint i a j j', Finset.sum_congr rfl fun j' _ => hcell j j']
    have : ∀ j' : Fin m, (p : ℝ) * (if j = j' then ((p : ℝ) - 1) * s ^ 4 + μ4 else s ^ 4)
        = (p : ℝ) * s ^ 4 + (if j = j' then (p : ℝ) * (((p : ℝ) - 2) * s ^ 4 + μ4) else 0) := by
      intro j'; split_ifs <;> ring
    simp only [this, Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
      Finset.sum_ite_eq, Finset.mem_univ, ↓reduceIte]
    ring
  simp only [hrow, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  ring

/-- `transpose_reuse_upper`: the gain bound for an input change with any dependence on W. -/
theorem transpose_reuse_upper_holds : transpose_reuse_upper_identity := by
  intro Ω _ _ m p k s μ4 W dx hW hind hmean hvar h4 hdx
  have hW2 : ∀ i j, MemLp (W i j) 2 := fun i j => (hW i j).mono_exponent (by norm_num)
  have hEF := gram_frob_second_moment s μ4 W hW hind hmean hvar h4
  refine ⟨fun A u => Comp3.gram_quad_sq_le A u, hEF, ?_⟩
  set F : Ω → ℝ := fun ω => ∑ j, ∑ j', (∑ i, W i j ω * W i j' ω) ^ 2 with hFdef
  set G : Ω → ℝ := fun ω => ∑ j, (dx j ω) ^ 2 with hGdef
  have hF0 : ∀ ω, 0 ≤ F ω := fun ω => Finset.sum_nonneg fun j _ => Finset.sum_nonneg fun j' _ => sq_nonneg _
  have hG0 : ∀ ω, 0 ≤ G ω := fun ω => Finset.sum_nonneg fun j _ => sq_nonneg _
  have hT : ∀ j j', MemLp (fun ω => ∑ i, W i j ω * W i j' ω) 2 := fun j j' =>
    memLp_finsetSum _ fun i _ => ((hW i j).mul (hW i j') : MemLp (W i j * W i j') 2)
  have hFi : Integrable F := integrable_finsetSum _ fun j _ => integrable_finsetSum _ fun j' _ => (hT j j').integrable_sq
  have hG2 : MemLp G 2 := memLp_finsetSum _ fun j _ => by
    have := ((hdx j).mul (hdx j) : MemLp (dx j * dx j) 2)
    exact this.congr_norm (by
      exact ((hdx j).aestronglyMeasurable.pow 2)) (Filter.Eventually.of_forall fun ω => by simp [sq])
  have hsF : MemLp (fun ω => Real.sqrt (F ω)) 2 := by
    have hm : AEStronglyMeasurable (fun ω => Real.sqrt (F ω)) :=
      (Real.continuous_sqrt.measurable.comp_aemeasurable hFi.aemeasurable).aestronglyMeasurable
    refine (memLp_two_iff_integrable_sq hm).mpr ?_
    exact hFi.congr (Filter.Eventually.of_forall fun ω => (Real.sq_sqrt (hF0 ω)).symm)
  have hdom : Integrable (fun ω => k ^ 2 * (Real.sqrt (F ω) * G ω)) := (hsF.integrable_mul hG2).const_mul _
  -- pointwise: Σ_i z_i² ≤ k² √F |dx|²
  have hpt : ∀ ω, ∑ i, (Ops.linear k (fun i' j => W i' j ω) (fun j => dx j ω) i) ^ 2
      ≤ k ^ 2 * (Real.sqrt (F ω) * G ω) := by
    intro ω
    have h := Comp3.sq_sum_le_sqrt_frob (fun i j => W i j ω) (fun j => dx j ω)
    simp only [linear_apply, mul_pow, ← Finset.sum_mul]
    rw [mul_comm]
    exact mul_le_mul_of_nonneg_left h (sq_nonneg k)
  have hzm : ∀ i, AEStronglyMeasurable (fun ω => (Ops.linear k (fun i' j => W i' j ω) (fun j => dx j ω) i) ^ 2) := by
    intro i
    simp only [linear_apply]
    exact ((Finset.aestronglyMeasurable_fun_sum _ fun j _ =>
      (hW i j).aestronglyMeasurable.mul (hdx j).aestronglyMeasurable).mul_const k).pow 2
  have hzi : ∀ i, Integrable (fun ω => (Ops.linear k (fun i' j => W i' j ω) (fun j => dx j ω) i) ^ 2) := by
    intro i
    refine hdom.mono' (hzm i) (Filter.Eventually.of_forall fun ω => ?_)
    rw [Real.norm_of_nonneg (sq_nonneg _)]
    refine le_trans ?_ (hpt ω)
    exact Finset.single_le_sum (f := fun i => (Ops.linear k (fun i' j => W i' j ω) (fun j => dx j ω) i) ^ 2)
      (fun i _ => sq_nonneg _) (Finset.mem_univ i)
  rw [← integral_finsetSum _ fun i _ => hzi i]
  calc ∫ ω, ∑ i, (Ops.linear k (fun i' j => W i' j ω) (fun j => dx j ω) i) ^ 2
      ≤ ∫ ω, k ^ 2 * (Real.sqrt (F ω) * G ω) :=
        integral_mono (integrable_finsetSum _ fun i _ => hzi i) hdom hpt
    _ = k ^ 2 * ∫ ω, Real.sqrt (F ω) * G ω := integral_const_mul _ _
    _ ≤ k ^ 2 * (Real.sqrt (∫ ω, F ω) * Real.sqrt (∫ ω, G ω ^ 2)) :=
        mul_le_mul_of_nonneg_left (Comp3.integral_sqrt_mul_le F G hFi hF0 hG2 hG0) (sq_nonneg k)
    _ = _ := by rw [hFdef, hEF]

/-- `transpose_reuse_spectral`: the rectangular operator norm with high probability, for every input change. -/
theorem transpose_reuse_spectral_holds : transpose_reuse_spectral_identity := by
  intro Ω _ _ m p k W dx hind hlaw
  exact ⟨Comp3.gaussian_rect_opNorm W hind hlaw, Comp3.spectral_gain_whp k W hind hlaw dx, Comp3.nine_exp_lt_one⟩

end TensorEngine
