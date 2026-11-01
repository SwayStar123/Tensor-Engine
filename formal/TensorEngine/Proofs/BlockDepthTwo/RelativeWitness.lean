/- Relative accuracy with a quantitative Taylor denominator for one updated Gaussian block. -/
import Mathlib.Analysis.Complex.ExponentialBounds
import TensorEngine.Proofs.BlockDepthTwo.LazyProbability

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.BlockDepthTwo

open Programs Programs.ResNet

variable {n L : ℕ}

/-- Squared Markov improves the finite-width bound for the first block's actual output ratio. -/
theorem probability_firstLazyRatio_sq_le {c c0 a H ε : ℝ} (hn : 0 < n) (hL : 0 < L)
    (hc : c ^ 2 * L ≤ c0 ^ 2) (_hH : 0 ≤ H) (hε : 0 < ε)
    (χ : (Idx (2 * L) n → ℝ) → ℝ) (u v : Vec n)
    (hu0 : 0 < Stab.ms u) (hχ : ∀ W, |χ W| ≤ H) :
    matsLaw (2 * L) n {W | ε ≤ firstLazyRatio c a χ u v W}
      ≤ ENNReal.ofReal (Real.exp (-(n : ℝ) / 8))
        + ENNReal.ofReal ((16 * |a| * H) ^ 2 *
          (Stab.ms u * Stab.ms v * Real.exp (c0 ^ 2) / n) / ε ^ 2) := by
  let S : (Idx (2 * L) n → ℝ) → ℝ := fun W => corr (gaussA W 0) (gaussB W 0) u
    (downstream c L (gaussA W) (gaussB W) v 0)
  let F : (Idx (2 * L) n → ℝ) → ℝ := fun W => (16 * |a| * H) ^ 2 * S W ^ 2
  have hSI : MemLp S 2 (matsLaw (2 * L) n) := gauss_corr_memLp c u v 0
  have hFint : (∫ W, F W ∂matsLaw (2 * L) n) ≤ (16 * |a| * H) ^ 2 *
      (Stab.ms u * Stab.ms v * Real.exp (c0 ^ 2) / n) := by
    rw [show F = fun W => (16 * |a| * H) ^ 2 * S W ^ 2 from rfl, integral_const_mul]
    exact mul_le_mul_of_nonneg_left (gauss_corr_sq_le hn hc u v hL) (sq_nonneg _)
  have hp := DepthRay.markov_le (fun W => show 0 ≤ F W by dsimp [F]; positivity)
    (hSI.integrable_sq.const_mul ((16 * |a| * H) ^ 2)) (sq_pos_of_pos hε) hFint
  have hsub : {W | ε ≤ firstLazyRatio c a χ u v W} ⊆
      {W | 16 * Stab.ms (mv (gaussA W 0) u) ≤ Stab.ms u} ∪ {W | ε ^ 2 ≤ F W} := by
    intro W hW
    by_cases hf : 16 * Stab.ms (mv (gaussA W 0) u) ≤ Stab.ms u
    · exact Or.inl hf
    · apply Or.inr
      have h := hW.trans (firstLazyRatio_on_forward χ u v (hχ W) (not_le.mp hf).le)
      have hs := pow_le_pow_left₀ hε.le h 2
      change ε ^ 2 ≤ F W
      simpa only [F, S, mul_pow, sq_abs] using hs
  exact (measure_mono hsub).trans ((measure_union_le _ _).trans
    (add_le_add (first_forward_lowerTail hn hL u hu0) hp))

/-- A small total residual budget gives an explicit lower bound, without invertibility assumptions. -/
lemma nrm_stack_lower {c G : ℝ} (_hG : 0 ≤ G) (hsmall : |c| * G ≤ 1)
    (F : ℕ → Vec n → Vec n) (u : Vec n) (L : ℕ)
    (hF : ∀ l < L, ∀ x, nrm (F l x) ≤ G * nrm x) :
    ∀ k ≤ L, (1 - (k : ℝ) * (|c| * G)) * nrm u ≤ nrm (stack c F u k) := by
  intro k
  induction k with
  | zero => simp [stack]
  | succ k ih =>
    intro hk
    have hprev := ih (by omega)
    let x := stack c F u k
    let y := F k x
    have he : (fun i => (x i + c * y i) + (-c) * y i) = x := by funext i; ring
    have ht := nrm_add_le (fun i => x i + c * y i) (fun i => (-c) * y i)
    rw [he, nrm_smul, abs_neg] at ht
    have hm := mul_le_mul_of_nonneg_left (hF k (by omega) x) (abs_nonneg c)
    have hl : (1 - |c| * G) * nrm x ≤ nrm (stack c F u (k + 1)) := by
      change (1 - |c| * G) * nrm x ≤ nrm (fun i => x i + c * y i)
      nlinarith
    have hi := mul_le_mul_of_nonneg_left hprev (sub_nonneg.mpr hsmall)
    have hpos : 0 ≤ (k : ℝ) * (|c| * G) ^ 2 * nrm u :=
      mul_nonneg (mul_nonneg (Nat.cast_nonneg k) (sq_nonneg _)) (nrm_nonneg u)
    push_cast
    dsimp only [x] at hl
    nlinarith only [hl, hi, hpos]

lemma nrm_netD_lower {c R : ℝ} (hR : 0 ≤ R) (hsmall : |c| * R ^ 2 ≤ 1)
    (A B : ℕ → Mat n) (v : Vec n) (L : ℕ)
    (hA : ∀ l < L, Stab.OpNormLe (A l) R) (hB : ∀ l < L, Stab.OpNormLe (B l) R) :
    ∀ k ≤ L, (1 - (k : ℝ) * (|c| * R ^ 2)) * nrm v ≤ nrm (netD c L A B v k) := by
  apply nrm_stack_lower (sq_nonneg R) hsmall
  intro k hk x
  exact nrm_branch_le hR (Stab.opNormLe_transpose (hB _ (by omega)))
    (Stab.opNormLe_transpose (hA _ (by omega))) x

private lemma unit_ms : Stab.ms (fun _ : Fin 1024 => (1 : ℝ)) = 1 := by
  simp [Stab.ms]

private lemma unit_nrm : nrm (fun _ : Fin 1024 => (1 : ℝ)) = 1 := by
  simp [nrm, unit_ms]

/-- The local derivative has the expected inverse-depth scale on two explicit initialization events. -/
theorem firstDerivative_witness_lower {W : Idx (2 * 1024) 1024 → ℝ}
    (hW : ∀ k, Stab.OpNormLe (fun i j => DepthRay.wOf W k i j / Real.sqrt 1024) 8)
    (hf : (1 : ℝ) ≤ 16 * Stab.ms (mv (gaussA W 0) (fun _ => 1))) :
    (1 / 1073741824 : ℝ) ≤
      |firstDerivative ((1 / 128) / 1024) (1 / 128) (fun _ => 1) (fun _ => 1) (fun _ => 1) W| := by
  let d := downstream ((1 / 128) / 1024) 1024 (gaussA W) (gaussB W) (fun _ => 1) 0
  have hd := nrm_netD_lower (c := (1 / 128) / 1024) (R := 8) (by norm_num)
    (by norm_num) (gaussA W) (gaussB W) (fun _ => 1) 1024
    (fun l _ => hW (2 * l)) (fun l _ => hW (2 * l + 1)) 1023 (by norm_num)
  change (1 - (1023 : ℝ) * (|((1 / 128) / 1024 : ℝ)| * 8 ^ 2)) *
    nrm (fun _ : Fin 1024 => (1 : ℝ)) ≤ nrm d at hd
  rw [unit_nrm] at hd
  have hdhalf : (1 / 2 : ℝ) ≤ nrm d := by norm_num at hd; linarith
  have hdms : (1 / 4 : ℝ) ≤ Stab.ms d := by rw [← nrm_sq]; nlinarith
  have hm : (1 / 64 : ℝ) ≤ descentMass (gaussA W 0) (gaussB W 0) (fun _ => 1) d := by
    unfold descentMass
    have hmul := mul_le_mul (show (1 / 16 : ℝ) ≤ Stab.ms (mv (gaussA W 0) (fun _ => 1)) by linarith)
      hdms (by norm_num : (0 : ℝ) ≤ 1 / 4) (ms_nonneg' _)
    nlinarith [mul_nonneg (ms_nonneg' (fun _ : Fin 1024 => (1 : ℝ)))
      (ms_nonneg' (mv (trans (gaussB W 0)) d))]
  change (1 / 1073741824 : ℝ) ≤
    |((1 / 128) / 1024) * localSlope (1 / 128) 1 (gaussA W 0) (gaussB W 0) (fun _ => 1) d|
  rw [localSlope_eq, abs_mul, abs_mul, abs_mul, abs_of_nonneg (descentMass_nonneg _ _ _ _)]
  norm_num
  linarith

private lemma relative_witness_operator_tail :
    (2048 : ℝ) * (81 * Real.exp (-8)) ^ 1024 ≤ 1 / 1000 := by
  have hq : (81 : ℝ) * Real.exp (-8) ≤ 1 / 2 := by
    have he : (256 : ℝ) ≤ Real.exp 8 := by
      calc (256 : ℝ) = 2 ^ 8 := by norm_num
        _ ≤ (Real.exp 1) ^ 8 := pow_le_pow_left₀ (by norm_num) Real.exp_one_gt_two.le 8
        _ = Real.exp 8 := by rw [← Real.exp_nat_mul]; norm_num
    rw [Real.exp_neg, ← div_eq_mul_inv]
    exact (div_le_iff₀ (Real.exp_pos 8)).mpr (by linarith)
  calc _ ≤ 2048 * (1 / 2 : ℝ) ^ 1024 := by gcongr
    _ ≤ 2048 * (1 / 2 : ℝ) ^ 24 := mul_le_mul_of_nonneg_left
      (pow_le_pow_of_le_one (by norm_num) (by norm_num) (by norm_num : 24 ≤ 1024)) (by norm_num)
    _ ≤ 1 / 1000 := by norm_num

private lemma relative_witness_forward_tail : Real.exp (-(1024 : ℝ) / 8) ≤ 1 / 1000 := by
  have he : (1024 : ℝ) ≤ Real.exp 128 := by
    calc (1024 : ℝ) = 2 ^ 10 := by norm_num
      _ ≤ (Real.exp 1) ^ 10 := pow_le_pow_left₀ (by norm_num) Real.exp_one_gt_two.le 10
      _ = Real.exp 10 := by rw [← Real.exp_nat_mul]; norm_num
      _ ≤ Real.exp 128 := Real.exp_le_exp.mpr (by norm_num)
  norm_num only [show -(1024 : ℝ) / 8 = -128 by norm_num]
  rw [Real.exp_neg]
  simpa only [one_div] using one_div_le_one_div_of_le
    (by norm_num : (0 : ℝ) < 1000) (show (1000 : ℝ) ≤ Real.exp 128 by linarith)

/-- With probability at least 99%, updating just the first parameter pair has a nonzero,
    quantitatively lower-bounded derivative and output remainder below 10% of that derivative.
    This concerns the actual output of a depth-1024 network; the other 1023 blocks stay fixed. -/
theorem gaussian_firstBlock_relative_witness :
    matsLaw (2 * 1024) 1024 {W |
      |firstDerivative ((1 / 128) / 1024) (1 / 128) (fun _ => 1) (fun _ => 1) (fun _ => 1) W|
          < (1 / 1073741824 : ℝ) ∨
      (1 / 10 : ℝ) ≤ firstLazyRatio ((1 / 128) / 1024) (1 / 128)
        (fun _ => 1) (fun _ => 1) (fun _ => 1) W} ≤ ENNReal.ofReal (1 / 100) := by
  let D := {W : Idx (2 * 1024) 1024 → ℝ |
    |firstDerivative ((1 / 128) / 1024) (1 / 128) (fun _ => 1) (fun _ => 1) (fun _ => 1) W|
      < (1 / 1073741824 : ℝ)}
  let Q := {W : Idx (2 * 1024) 1024 → ℝ |
    (1 / 10 : ℝ) ≤ firstLazyRatio ((1 / 128) / 1024) (1 / 128)
      (fun _ => 1) (fun _ => 1) (fun _ => 1) W}
  have hder : matsLaw (2 * 1024) 1024 D ≤
      ENNReal.ofReal (1 / 1000 : ℝ) + ENNReal.ofReal (1 / 1000 : ℝ) := by
    have hsub : D ⊆
        {W | ¬ ∀ k, Stab.OpNormLe (fun i j => DepthRay.wOf W k i j / Real.sqrt 1024) 8} ∪
        {W | 16 * Stab.ms (mv (gaussA W 0) (fun _ => 1)) ≤ Stab.ms (fun _ : Fin 1024 => (1 : ℝ))} := by
      intro W hW
      by_cases he : ∀ k, Stab.OpNormLe (fun i j => DepthRay.wOf W k i j / Real.sqrt 1024) 8
      · by_cases hf : 16 * Stab.ms (mv (gaussA W 0) (fun _ => 1)) ≤ 1
        · apply Or.inr
          change 16 * Stab.ms (mv (gaussA W 0) (fun _ => 1)) ≤ Stab.ms (fun _ : Fin 1024 => (1 : ℝ))
          simpa only [unit_ms] using hf
        · exact False.elim (not_lt_of_ge (firstDerivative_witness_lower he (not_le.mp hf).le) hW)
      · exact Or.inl he
    have hop : matsLaw (2 * 1024) 1024
        {W | ¬ ∀ k, Stab.OpNormLe (fun i j => DepthRay.wOf W k i j / Real.sqrt 1024) 8}
        ≤ ENNReal.ofReal (1 / 1000 : ℝ) := by
      have hp := DepthRay.event_compl_le (2 * 1024) 1024
        (a := 1 / 4) (t := 4) (by norm_num) (by norm_num) (by norm_num)
      norm_num only at hp
      exact hp.trans (ENNReal.ofReal_le_ofReal relative_witness_operator_tail)
    have hf := first_forward_lowerTail (n := 1024) (L := 1024) (by norm_num) (by norm_num)
      (fun _ => 1) (by rw [unit_ms]; norm_num)
    exact (measure_mono hsub).trans ((measure_union_le _ _).trans
      (add_le_add hop (hf.trans (ENNReal.ofReal_le_ofReal relative_witness_forward_tail))))
  have hratio : matsLaw (2 * 1024) 1024 Q ≤
      ENNReal.ofReal (1 / 1000 : ℝ) + ENNReal.ofReal (1 / 200 : ℝ) := by
    have hp := probability_firstLazyRatio_sq_le (n := 1024) (L := 1024)
      (c := (1 / 128) / 1024) (c0 := 1 / 128) (a := 1 / 128) (H := 1) (ε := 1 / 10)
      (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
      (fun _ => 1) (fun _ => 1) (fun _ => 1) (by rw [unit_ms]; norm_num) (fun _ => by norm_num)
    have he : Real.exp ((1 / 128 : ℝ) ^ 2) ≤ 3 :=
      (Real.exp_le_exp.mpr (by norm_num : (1 / 128 : ℝ) ^ 2 ≤ 1)).trans Real.exp_one_lt_three.le
    have hm : (16 * |(1 / 128 : ℝ)| * 1) ^ 2 *
        (Stab.ms (fun _ : Fin 1024 => (1 : ℝ)) * Stab.ms (fun _ : Fin 1024 => (1 : ℝ)) *
          Real.exp ((1 / 128 : ℝ) ^ 2) / 1024) / (1 / 10) ^ 2 ≤ 1 / 200 := by
      rw [unit_ms]
      norm_num
      linarith
    exact hp.trans (add_le_add (ENNReal.ofReal_le_ofReal relative_witness_forward_tail)
      (ENNReal.ofReal_le_ofReal hm))
  change matsLaw (2 * 1024) 1024 (D ∪ Q) ≤ _
  refine (measure_union_le _ _).trans ((add_le_add hder hratio).trans ?_)
  norm_num [← ENNReal.ofReal_add]

end TensorEngine.BlockDepthTwo

#print axioms TensorEngine.BlockDepthTwo.probability_firstLazyRatio_sq_le
#print axioms TensorEngine.BlockDepthTwo.firstDerivative_witness_lower
#print axioms TensorEngine.BlockDepthTwo.gaussian_firstBlock_relative_witness
