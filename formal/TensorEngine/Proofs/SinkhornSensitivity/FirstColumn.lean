/- The one-column-normalisation case of Sinkhorn column-sum sensitivity. -/
import TensorEngine.Proofs.SinkhornSensitivity.LogSumExp
import TensorEngine.Proofs.SinkhornSensitivity.FixedRatios
import TensorEngine.Proofs.SinkhornSensitivity.Constants

namespace TensorEngine.SinkhornSensitivity

open scoped BigOperators

variable {n : ℕ} {ε H : ℝ} {Z E : Fin n → Fin n → ℝ}

/-- After the initial column step, a column sum has sensitivity at most `2 ε exp(2H)`. -/
theorem sinkhorn_one_column_sensitivity (hn : 1 ≤ n) (hε0 : 0 < ε) (hε1 : ε < 1)
    (hZ : ∀ a b, |Z a b| ≤ H) (hE : ∀ a b, |E a b| ≤ 1) (j : Fin n) :
    ∃ d, HasDerivAt (fun s => ∑ i, Ops.sinkhorn 1 ε
      (fun a b => Z a b + s * E a b) i j) d 0 ∧ |d| ≤ 2 * ε * sinkR H := by
  classical
  let A : ℝ → Fin n → ℝ := fun s i =>
    Ops.sinkhornSoftmax ε (fun a b => Z a b + s * E a b) i j
  let S : ℝ → ℝ := fun s => ∑ i, A s i
  choose b₁ b₂ hb using fun i => logInput_line ε 1 hε0.le Z E hE i j
  have hApos (s : ℝ) (i : Fin n) : 0 < A s i := by
    dsimp [A, Ops.sinkhornSoftmax]
    exact add_pos_of_nonneg_of_pos ((TensorEngine.Ops.softmaxRow_prob hn _).1 j) hε0
  have hAexp (s : ℝ) (i : Fin n) :
      Real.exp (logInput ε (fun a b => Z a b + s * E a b) i j) = A s i := by
    rw [logInput, Real.exp_log (hApos s i)]
  have hAd (i : Fin n) : HasDerivAt (fun s => A s i) (A 0 i * b₁ i 0) 0 := by
    convert (hb i 0).1.exp using 1 <;> simp only [hAexp]
  have hSd : HasDerivAt S (∑ i, A 0 i * b₁ i 0) 0 := by
    convert HasDerivAt.sum (fun i (_ : i ∈ Finset.univ) => hAd i) using 1
    ext s
    simp [S]
  let Sp : ℝ := ∑ i, A 0 i * b₁ i 0
  have hSpos : 0 < S 0 := Finset.sum_pos' (fun i _ => (hApos 0 i).le)
    ⟨⟨0, hn⟩, Finset.mem_univ _, hApos 0 ⟨0, hn⟩⟩
  have hden : S 0 + ε ≠ 0 := ne_of_gt (add_pos hSpos hε0)
  have hquot : HasDerivAt (fun s => S s / (S s + ε))
      (ε * Sp / (S 0 + ε) ^ 2) 0 := by
    convert hSd.div (hSd.add_const ε) hden using 1 <;> dsimp [Sp] <;> field_simp <;> ring
  have hfun : (fun s => ∑ i, Ops.sinkhorn 1 ε
      (fun a b => Z a b + s * E a b) i j) = fun s => S s / (S s + ε) := by
    funext s
    simp only [Ops.sinkhorn, Nat.reduceSub, Ops.sinkhornRounds, Ops.sinkhornCols_apply]
    rw [Finset.sum_div]
  have hmain : HasDerivAt (fun s => ∑ i, Ops.sinkhorn 1 ε
      (fun a b => Z a b + s * E a b) i j) (ε * Sp / (S 0 + ε) ^ 2) 0 := by
    rw [hfun]
    exact hquot
  refine ⟨ε * Sp / (S 0 + ε) ^ 2, hmain, ?_⟩
  have hSp : |Sp| ≤ 2 * S 0 := by
    calc
      |Sp| ≤ ∑ i, |A 0 i * b₁ i 0| := Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ i, 2 * A 0 i := Finset.sum_le_sum fun i _ => by
        rw [abs_mul, abs_of_pos (hApos 0 i)]
        simpa [mul_comm] using
          mul_le_mul_of_nonneg_left (by simpa using (hb i 0).2.2.1) (hApos 0 i).le
      _ = 2 * S 0 := by simp [S, Finset.mul_sum]
  have hfloor := softmax_col_floor hn ε H Z hε0.le hε1 hZ j
  have hSfloor : 1 / sinkR H ≤ S 0 := by
    have hnε : 1 ≤ 1 + (n : ℝ) * ε := by
      exact le_add_of_nonneg_right (mul_nonneg (Nat.cast_nonneg n) hε0.le)
    dsimp [sinkR]
    calc
      1 / Real.exp (2 * H) ≤ (1 + (n : ℝ) * ε) / Real.exp (2 * H) :=
        div_le_div_of_nonneg_right hnε (Real.exp_pos _).le
      _ ≤ ∑ i, Ops.sinkhornSoftmax ε Z i j := hfloor
      _ = S 0 := by simp [S, A]
  have hRpos : 0 < sinkR H := Real.exp_pos _
  have hratio : S 0 / (S 0 + ε) ^ 2 ≤ sinkR H := by
    have hsq : (S 0) ^ 2 ≤ (S 0 + ε) ^ 2 := by nlinarith
    have hrecip : 1 ≤ sinkR H * S 0 := by
      have := (div_le_iff₀ hRpos).mp hSfloor
      nlinarith
    have hdenpos : 0 < (S 0 + ε) ^ 2 := sq_pos_of_pos (add_pos hSpos hε0)
    apply (div_le_iff₀ hdenpos).2
    nlinarith
  rw [abs_div, abs_mul, abs_of_pos hε0, abs_of_pos (sq_pos_of_pos (add_pos hSpos hε0))]
  calc
    ε * |Sp| / (S 0 + ε) ^ 2 ≤ ε * (2 * S 0) / (S 0 + ε) ^ 2 :=
      div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left hSp hε0.le) (sq_nonneg _)
    _ = 2 * ε * (S 0 / (S 0 + ε) ^ 2) := by ring
    _ ≤ 2 * ε * sinkR H := mul_le_mul_of_nonneg_left hratio (by positivity)

#print axioms sinkhorn_one_column_sensitivity

end TensorEngine.SinkhornSensitivity
