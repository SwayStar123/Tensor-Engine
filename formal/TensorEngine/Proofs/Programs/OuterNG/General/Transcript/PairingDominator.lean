import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.EndpointComparison
import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.History
import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.LikelihoodBounds

/-! Integrable majorants for differentiation and pairing with the frame. -/

open MeasureTheory Set
open scoped Matrix ContDiff

noncomputable section

namespace TensorEngine.Programs.OuterNG.Transcript

open OuterAS OuterRate

variable {M V d n K : ℕ}

lemma contDiff_likelihood (b z l : ℝ) : ContDiff ℝ ⊤ (likelihood b z l) := by
  unfold likelihood
  fun_prop

lemma iteratedDeriv_weighted_likelihood (b z l v : ℝ) (h j : ℕ) :
    iteratedDeriv j (fun v => v^h * likelihood b z l v) v =
      ∑ i ∈ Finset.range (j+1),
        (j.choose i : ℝ) * (h.descFactorial i * v^(h-i)) *
          iteratedDeriv (j-i) (likelihood b z l) v := by
  rw [iteratedDeriv_fun_mul (by fun_prop)
    ((contDiff_likelihood b z l).of_le (by exact le_top)).contDiffAt]
  simp only [iteratedDeriv_pow]

lemma sqrt_dot_le_abs_sum {A : Type*} [Fintype A] (G : A → ℝ) :
    Real.sqrt (dotProduct G G) ≤ ∑ e, |G e| := by
  apply (Real.sqrt_le_iff).2
  refine ⟨Finset.sum_nonneg fun _ _ => abs_nonneg _,?_⟩
  unfold dotProduct
  rw [pow_two,Finset.sum_mul]
  refine Finset.sum_le_sum fun i _ => ?_
  rw [← pow_two,← sq_abs,pow_two]
  exact mul_le_mul_of_nonneg_left
    (Finset.single_le_sum (fun e _ => abs_nonneg (G e)) (Finset.mem_univ i)) (abs_nonneg _)

/-- Local Gaussian majorants for all three differentiated integrands use the original G. -/
lemma fibre_derivative_dominator (b R C : ℝ) (D h : ℕ) (hb : 0 < b) (hC : 0 ≤ C) :
    ∃ C' : ℝ, 0 ≤ C' ∧ ∀ (G : Entries M n) z l v j,
      |z| ≤ Real.sqrt (dotProduct G G) → 0 ≤ l → l ≤ 1 → |v| ≤ R → j ≤ 2 →
      C * (1 + ‖G‖)^D * |iteratedDeriv j (fun v => v^h * likelihood b z l v) v|
        ≤ C' * (1 + ‖G‖)^(D + 2) * Real.exp (C' * ∑ e, |G e|) := by
  let U := max 0 R / b
  let L := ((U+1)^2+1) * (1+1/b)^2
  let H := ((h:ℝ)+1)^2 * (max 1 R)^h
  let C' := 12*C*L*H + U+2
  have hU : 0 ≤ U := by dsimp [U]; positivity
  have hL : 0 ≤ L := by dsimp [L]; positivity
  have hH : 0 ≤ H := by dsimp [H]; positivity
  refine ⟨C',by dsimp [C']; positivity, fun G z l v j hz hl h₁ hv hj => ?_⟩
  have hub : |v| * (Real.sqrt 1/b) ≤ U := by
    rw [Real.sqrt_one,mul_one_div]
    exact div_le_div_of_nonneg_right (hv.trans (le_max_right _ _)) hb.le
  have hV (k : ℕ) (hk : k ≤ 2) :
      |iteratedDeriv k (likelihood b z l) v| ≤ L * Real.exp ((U+2)*∑ e, |G e|) := by
    have h := likelihood_derivative_bound hb zero_lt_one hU (z := z) hl h₁ hub k hk
    rw [Real.sqrt_one,div_one] at h
    have hk' : (1/b)^k ≤ (1+1/b)^2 :=
      (pow_le_pow_left₀ (by positivity) (by linarith) k).trans
        (pow_le_pow_right₀ (by linarith [show 0 ≤ (1:ℝ)/b by positivity]) hk)
    exact h.trans (by dsimp only [L]; gcongr; exact hz.trans (sqrt_dot_le_abs_sum G))
  have hpow (i : ℕ) (hi : i ≤ 2) : |(h.descFactorial i : ℝ)*v^(h-i)| ≤ H := by
    rw [abs_mul,abs_of_nonneg (Nat.cast_nonneg _),abs_pow]
    dsimp only [H]
    refine mul_le_mul ?_ ?_ (by positivity) (by positivity)
    · calc
        _ ≤ (h:ℝ)^i := by exact_mod_cast h.descFactorial_le_pow i
        _ ≤ ((h:ℝ)+1)^i := by gcongr; linarith
        _ ≤ _ := pow_le_pow_right₀ (by linarith [show 0 ≤ (h:ℝ) by positivity] : 1 ≤ (h:ℝ)+1) hi
    · exact (pow_le_pow_left₀ (abs_nonneg _) (hv.trans (le_max_right _ _)) _).trans
        (pow_le_pow_right₀ (le_max_left _ _) (Nat.sub_le _ _))
  have hJ : |iteratedDeriv j (fun v => v^h*likelihood b z l v) v| ≤
      12*H*L*Real.exp ((U+2)*∑ e, |G e|) := by
    rw [iteratedDeriv_weighted_likelihood]
    refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
    calc
      _ ≤ ∑ _i ∈ Finset.range (j+1), 4*(H*(L*Real.exp ((U+2)*∑ e, |G e|))) := by
        refine Finset.sum_le_sum fun i hi => ?_
        have hi' : i ≤ j := by simpa using Finset.mem_range.1 hi
        have hc : (j.choose i : ℝ) ≤ 4 := by
          exact_mod_cast (Nat.choose_le_two_pow j i).trans (by interval_cases j <;> decide : 2^j ≤ 4)
        rw [abs_mul,abs_mul,abs_of_nonneg (show 0 ≤ (j.choose i : ℝ) by positivity),mul_assoc]
        refine mul_le_mul hc (mul_le_mul (hpow i (hi'.trans hj)) (hV (j-i) (by omega))
          (abs_nonneg _) hH) (by positivity) (by norm_num)
      _ ≤ _ := by
        rw [Finset.sum_const,Finset.card_range,nsmul_eq_mul]
        have hj' : (j:ℝ)+1 ≤ 3 := by exact_mod_cast (show j+1 ≤ 3 by omega)
        push_cast
        calc
          _ ≤ 3*(4*(H*(L*Real.exp ((U+2)*∑ e, |G e|)))) :=
            mul_le_mul_of_nonneg_right hj' (by positivity)
          _ = _ := by ring
  calc
    _ ≤ C * (1+‖G‖)^D * (12*H*L*Real.exp ((U+2)*∑ e, |G e|)) :=
      mul_le_mul_of_nonneg_left hJ (by positivity)
    _ = (12*C*L*H)*(1+‖G‖)^D*Real.exp ((U+2)*∑ e, |G e|) := by ring
    _ ≤ _ := by
      have h₁ : 12*C*L*H ≤ C' := by dsimp [C']; linarith
      have h₂ : U+2 ≤ C' := by dsimp [C']; linarith [show 0 ≤ 12*C*L*H by positivity]
      have hp : (1+‖G‖)^D ≤ (1+‖G‖)^(D+2) :=
        pow_le_pow_right₀ (le_add_of_nonneg_right (norm_nonneg G)) (Nat.le_add_right _ _)
      have hExp : Real.exp ((U+2)*∑ e, |G e|) ≤ Real.exp (C'*∑ e, |G e|) :=
        Real.exp_le_exp.2 (mul_le_mul_of_nonneg_right h₂ (Finset.sum_nonneg fun _ _ => abs_nonneg _))
      have hC' : 0 ≤ C' := by dsimp [C']; positivity
      exact mul_le_mul (mul_le_mul h₁ hp (by positivity) hC') hExp (Real.exp_nonneg _) (by positivity)

open private norm_rows_le from TensorEngine.Proofs.Programs.OuterNG.RowGrowth

/-- At fixed width the frame envelope has polynomial growth in the draw. -/
lemma frameSize_polynomial (P : PrimitiveProgram M V d) (K : ℕ)
    (c : Fin d → ℝ) (n : ℕ) :
    ∃ B : ℝ, 0 ≤ B ∧ ∃ D : ℕ, ∀ x : PrimitiveDraw M V n, (Lambda P K c x + ‖x.1‖) ≤ B*(1+‖x‖)^D := by
  obtain ⟨A,hA,D,hR⟩ := norm_rows_le P K
  let C := (1+‖c‖)*((n:ℝ)+1)
  let O := (M:ℝ)*n*n / Real.sqrt n
  refine ⟨2+O+A*C^D,by dsimp [C,O]; positivity,D+1,fun x => ?_⟩
  have hx₁ := norm_fst_le x
  have hx₂ := norm_snd_le x
  have hOp : sumOpNorm x ≤ O*‖x‖ := by
    unfold sumOpNorm
    calc
      _ ≤ ∑ _w : Fin M, ∑ _i : Fin n, ∑ _j : Fin n, ‖x‖ / Real.sqrt n := by
        refine Finset.sum_le_sum fun w _ => (opNorm_le_entry_sum _).trans ?_
        refine Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ => ?_
        rw [abs_div,abs_of_nonneg (Real.sqrt_nonneg _)]
        exact div_le_div_of_nonneg_right
          ((norm_le_pi_norm x.2 (w,i,j)).trans hx₂) (Real.sqrt_nonneg _)
      _ = _ := by simp [O,nsmul_eq_mul]; ring
  have hr := hR c x
  have hbase : (1+‖c‖+‖x‖)*((n:ℝ)+1) ≤ C*(1+‖x‖) := by
    have hh : 1+‖c‖+‖x‖ ≤ (1+‖c‖)*(1+‖x‖) := by
      nlinarith [mul_nonneg (norm_nonneg c) (norm_nonneg x)]
    exact (mul_le_mul_of_nonneg_right hh (by positivity : 0 ≤ (n:ℝ)+1)).trans_eq
      (by dsimp [C]; ring)
  have hrow : ‖P.rows K c x‖ ≤ (A*C^D)*(1+‖x‖)^(D+1) := by
    refine hr.trans ((mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) hbase D) hA).trans ?_)
    rw [mul_pow,←mul_assoc]
    exact mul_le_mul_of_nonneg_left
      (pow_le_pow_right₀ (le_add_of_nonneg_right (norm_nonneg x)) (Nat.le_succ D)) (by dsimp [C]; positivity)
  have hp : 1+‖x‖ ≤ (1+‖x‖)^(D+1) := le_self_pow₀ (le_add_of_nonneg_right (norm_nonneg x)) (by omega)
  unfold Lambda
  calc
    _ ≤ 1+O*‖x‖+(A*C^D)*(1+‖x‖)^(D+1)+‖x‖ :=
      add_le_add (add_le_add (add_le_add le_rfl hOp) hrow) hx₁
    _ = (2+O)*(1+‖x‖) + (A*C^D)*(1+‖x‖)^(D+1) - (1+O+‖x‖) := by ring
    _ ≤ (2+O)*(1+‖x‖) + (A*C^D)*(1+‖x‖)^(D+1) :=
      sub_le_self _ (by dsimp [O]; positivity)
    _ ≤ (2+O)*(1+‖x‖)^(D+1) + (A*C^D)*(1+‖x‖)^(D+1) :=
      add_le_add (mul_le_mul_of_nonneg_left hp (by dsimp [O]; positivity)) le_rfl
    _ = _ := by ring

end TensorEngine.Programs.OuterNG.Transcript
