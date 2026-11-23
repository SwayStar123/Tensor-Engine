import TensorEngine.Proofs.CLT.GramSingle
import TensorEngine.Proofs.TPCor.NTK.MLP

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.TPCor.NTK.MLP

open Programs

private theorem quadratic_activation : Activation (fun z => z ^ 2) (fun z => 2 * z) where
  regular := by
    obtain ⟨C, p, H⟩ : ∃ C p, Limits.PseudoLipschitz (fun u : Fin 1 → ℝ => u 0 * u 0) C p :=
      ⟨_, _, Programs.PseudoLipschitz.mul' (pseudoLipschitz_coord (0 : Fin 1)) (pseudoLipschitz_coord (0 : Fin 1))⟩
    exact ⟨C, p, by simpa only [pow_two] using H⟩
  derivative := ae_of_all _ fun z => by
    simpa using hasDerivAt_pow 2 z
  borel := by fun_prop
  growth := ⟨2, 1, fun z => by
    rw [abs_mul, abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 2), pow_one]
    linarith⟩

/- TP2 eq:MLPGradKernelRec [M:254-257], verbatim from maintext.tex:
(\zeta,\bar{\zeta})&\sim\Gaus\left(0,\left(\begin{array}{cc}
    C^{l}(\xi,\xi) & C^{l}(\xi,\bar{\xi})\\
    C^{l}(\bar{\xi},\xi) & C^{l}(\bar{\xi},\bar{\xi})
    \end{array}\right)+1\right)
   Take two hidden layers, l = 2, scalar input zero, independent unit Gaussian raw weights and
   biases, and φ(z) = z² [M:165–172,242,262–267]. The independent readout enters linearly.
   Thus Var(h¹) = 1, C¹ = 3, Var(h²) = 4, C² = 48, and the incoming readout pairing is 1. -/
/-- The second hidden bias has limiting squared gradient 16 where the printed covariance predicts 196. -/
theorem quadratic_gate_covariance_index :
    let x : Fin 1 → Fin 1 → ℝ := 0
    let C₂ := cov (fun z => z ^ 2) x 2
    Rate.CvI Rate.InvSqRate (fun n => stdG (Param 1 1 n))
      (fun n w => ∑ i : Fin n, gradient (output (fun z => z ^ 2)) w (x 0) (.inr (.inr (.inl (1,i)))) ^ 2) 16 ∧
      backwardCov (fun z => z ^ 2) (fun z => 2 * z) x 1 0 0 0 = 16 ∧
      CLT.gaussMean (fun u : Fin 1 → ℝ => (2 * u 0) ^ 2) (fun a a' => C₂ a a' + 1) = 196 := by
  let x : Fin 1 → Fin 1 → ℝ := 0
  let φ := fun z : ℝ => z ^ 2
  let Dφ := fun z : ℝ => 2 * z
  have hmean (f : ℝ → ℝ) (hf : Measurable f) (v : NNReal) :
      CLT.gaussMean (fun u : Fin 1 → ℝ => f (u 0)) (fun _ _ => (v : ℝ)) = Limits.gaussAvg f v := by
    let S : Matrix (Fin 1) (Fin 1) ℝ := fun _ _ => (v : ℝ)
    have hV : S.PosSemidef := CLT.posSemidef_fin_one.2 (show (0 : ℝ) ≤ v by positivity)
    unfold CLT.gaussMean Limits.gaussAvg
    simpa only [S, Real.toNNReal_coe] using CLT.integral_eval_multivariateGaussian hV hf
  have hderiv (v : NNReal) :
      CLT.gaussMean (fun u : Fin 1 → ℝ => (2 * u 0) ^ 2) (fun _ _ => (v : ℝ)) = 4 * (v : ℝ) := by
    rw [hmean (fun z => (2 * z) ^ 2) (by fun_prop) v, Limits.gaussAvg]
    simp_rw [show ∀ z : ℝ, (2 * z) ^ 2 = 4 * z ^ 2 from fun z => by ring]
    rw [integral_const_mul]
    exact congrArg (fun t : ℝ => 4 * t) (Limits.gaussAvg_sq v)
  have hfour (v : NNReal) :
      CLT.gaussMean (fun u : Fin 1 → ℝ => u 0 ^ 2 * u 0 ^ 2) (fun _ _ => (v : ℝ)) = 3 * (v : ℝ) ^ 2 := by
    simp_rw [show ∀ z : ℝ, z ^ 2 * z ^ 2 = z ^ 4 from fun z => by ring]
    rw [hmean (fun z => z ^ 4) (by fun_prop) v]
    exact Limits.integral_pow_four_gaussianReal v
  have hzero : cov φ (0 : Fin 1 → Fin 1 → ℝ) 0 = 0 := by
    funext i j
    simp [cov, CLT.gram]
  have hone : cov φ (0 : Fin 1 → Fin 1 → ℝ) 1 = fun _ _ => 3 := by
    funext i j
    rw [Subsingleton.elim i 0, Subsingleton.elim j 0, cov, hzero]
    simpa only [φ, Matrix.zero_apply, zero_add, NNReal.coe_one, one_pow, mul_one] using hfour 1
  have htwo : cov φ (0 : Fin 1 → Fin 1 → ℝ) 2 = fun _ _ => 48 := by
    funext i j
    rw [Subsingleton.elim i 0, Subsingleton.elim j 0, cov, hone]
    have hv := hfour 4
    norm_num [φ] at hv ⊢
    exact hv
  have hd : backwardCov φ Dφ (0 : Fin 1 → Fin 1 → ℝ) 1 0 0 0 = 16 := by
    have hv := hderiv 4
    norm_num at hv
    simp only [backwardCov, Dφ, ← sq]
    rw [Fin.prod_univ_succ, Fin.prod_univ_zero, mul_one]
    rw [← hv]
    congr 1
    funext a a'
    simp only [Fin.val_zero, Nat.sub_zero, hone]
    norm_num
  refine ⟨?_, hd, ?_⟩
  · have hr := adjoint_gram_rate (L := 1) quadratic_activation x 0 (by decide) 0 0
    change Rate.CvI _ _ _ (backwardCov φ Dφ x 1 0 0 0) at hr
    rw [hd] at hr
    intro ε hε
    let X := fun n (w : Param 1 1 n → ℝ) =>
      ∑ i : Fin n, gradient (output φ) w (x 0) (.inr (.inr (.inl (1, i)))) ^ 2
    have hbad (n : ℕ) : stdG (Param 1 1 n) {w | ε ≤ |X n w - 16|} =
        stdG (Param 1 1 n) {w | ε ≤ |deltaGram φ Dφ w x 0 0 0 - 16|} := by
      apply measure_congr
      filter_upwards [gradient_coordinates_ae (L := 1) quadratic_activation x n] with w hw
      have he (i : Fin n) : gradient (output φ) w (x 0) (.inr (.inr (.inl (1, i)))) =
          delta φ Dφ w (x 0) 0 i / Real.sqrt n := (hw 0).gradient_eq _
      have hsum : (∑ i : Fin n, gradient (output φ) w (x 0) (.inr (.inr (.inl (1, i)))) ^ 2) =
          deltaGram φ Dφ w x 0 0 0 := by
        simp_rw [he, div_pow, Real.sq_sqrt (Nat.cast_nonneg n)]
        simp only [deltaGram, CLT.gram, Matrix.of_apply, Finset.sum_div, pow_two]
      simp only [X, hsum]
    change Rate.InvSqRate (fun n => stdG (Param 1 1 n) {w | ε ≤ |X n w - 16|})
    simpa only [hbad] using (show Rate.InvSqRate
      (fun n => stdG (Param 1 1 n) {w | ε ≤ |deltaGram φ Dφ w x 0 0 0 - 16|}) from hr ε hε)
  · change CLT.gaussMean _ (fun a a' => cov φ x 2 a a' + 1) = 196
    rw [htwo]
    have hv := hderiv 49
    norm_num at hv ⊢
    exact hv

end TensorEngine.TPCor.NTK.MLP
