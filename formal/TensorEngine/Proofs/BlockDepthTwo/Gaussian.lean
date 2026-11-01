/- Fresh Gaussian matrices in a depth-two residual block: the width gain in the SGD product. -/
import TensorEngine.Proofs.DepthRay.StreamScale

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.BlockDepthTwo

open Programs (Idx matsLaw stdG)
open Programs.Stab (ms)
open DepthRay

variable {M n : ℕ}

/-- The normalized contraction ⟨B A x,d⟩ₙ, for raw Gaussian matrices A and B. -/
def gCorr (a b : Fin M) (Ws : Idx M n → ℝ) (x d : Fin n → ℝ) : ℝ :=
  ∑ p : Fin n × Fin n, Ws (b, p.1, p.2) *
    ∑ k : Fin n, Ws (a, p.2, k) * (d p.1 * x k / (n : ℝ) ^ 2)

lemma measurable_gCorr (a b : Fin M) (x d : (Idx M n → ℝ) → Fin n → ℝ)
    (hxm : ∀ i, Measurable fun Ws => x Ws i) (hdm : ∀ i, Measurable fun Ws => d Ws i) :
    Measurable (fun Ws => gCorr a b Ws (x Ws) (d Ws)) := by
  unfold gCorr
  exact Finset.measurable_sum _ fun p _ => (measurable_pi_apply _).mul
    (Finset.measurable_sum _ fun k _ => (measurable_pi_apply _).mul
      (((hdm p.1).mul (hxm k)).div_const _))

/-- Fresh local matrices give E[corr²] = E[ms(x) ms(d)]/n, including random surrounding blocks. -/
theorem gCorr_moment_of_memLp (hn : 0 < n) (a b : Fin M) (hab : a ≠ b)
    (x d : (Idx M n → ℝ) → Fin n → ℝ)
    (hxd : ∀ i, Det {p : Idx M n | p.1 ≠ a ∧ p.1 ≠ b} (fun Ws => x Ws i))
    (hdd : ∀ i, Det {p : Idx M n | p.1 ≠ a ∧ p.1 ≠ b} (fun Ws => d Ws i))
    (hxm : ∀ i, Measurable fun Ws => x Ws i)
    (hdm : ∀ i, Measurable fun Ws => d Ws i)
    (hprod : ∀ i k, MemLp (fun Ws => d Ws i * x Ws k) 2 (matsLaw M n)) :
    MemLp (fun Ws => gCorr a b Ws (x Ws) (d Ws)) 2 (matsLaw M n) ∧
      ∫ Ws, gCorr a b Ws (x Ws) (d Ws) ^ 2 ∂matsLaw M n
        = (∫ Ws, ms (x Ws) * ms (d Ws) ∂matsLaw M n) / n := by
  let S : Set (Idx M n) := {p | p.1 ≠ a ∧ p.1 ≠ b}
  let h : Fin n → Fin n → (Idx M n → ℝ) → ℝ :=
    fun i k Ws => d Ws i * x Ws k / (n : ℝ) ^ 2
  have hm : ∀ i k, Measurable (h i k) := fun i k => ((hdm i).mul (hxm k)).div_const _
  have hdet : ∀ i k, Det S (h i k) := fun i k w w' hw => by
    simp only [h, hdd i w w' hw, hxd k w w' hw]
  have hl : ∀ i k, MemLp (h i k) 2 (stdG (Idx M n)) := by
    intro i k
    simpa only [h, div_eq_mul_inv, Programs.stdG_idx] using (hprod i k).mul_const ((n : ℝ) ^ 2)⁻¹
  let H : Fin n × Fin n → (Idx M n → ℝ) → ℝ :=
    fun p Ws => ∑ k, Ws (a, p.2, k) * h p.1 k Ws
  have Hm : ∀ p, Measurable (H p) := fun p =>
    Finset.measurable_sum _ fun k _ => (measurable_pi_apply _).mul (hm p.1 k)
  have Hl : ∀ p, MemLp (H p) 2 (stdG (Idx M n)) := fun p =>
    block_memLp (S := S) (q := fun k => (a, p.2, k)) (by intro k; simp [S])
      (hdet p.1) (hm p.1) (hl p.1)
  have He : ∀ p, (∫ Ws, H p Ws ^ 2 ∂stdG (Idx M n))
      = ∑ k, ∫ Ws, h p.1 k Ws ^ 2 ∂stdG (Idx M n) := fun p =>
    block_sq (S := S) (q := fun k => (a, p.2, k)) (by intro k k' h; simpa using h)
      (by intro k; simp [S]) (hdet p.1) (hm p.1) (hl p.1)
  have Hd : ∀ p, Det {q : Idx M n | q.1 ≠ b} (H p) := by
    intro p w w' hw
    apply Finset.sum_congr rfl
    intro k _
    rw [hw (a, p.2, k) hab, hdet p.1 k w w' (fun q hq => hw q hq.2)]
  have he := block_sq (S := {q : Idx M n | q.1 ≠ b})
    (q := fun p : Fin n × Fin n => (b, p.1, p.2))
    (by intro p p' h; simpa using h) (by intro p; simp) Hd Hm Hl
  refine ⟨block_memLp (S := {q : Idx M n | q.1 ≠ b})
    (q := fun p : Fin n × Fin n => (b, p.1, p.2)) (by intro p; simp) Hd Hm Hl, ?_⟩
  change (∫ Ws, (∑ p, Ws (b, p.1, p.2) * H p Ws) ^ 2 ∂stdG (Idx M n)) = _
  rw [he]
  simp_rw [He]
  have ei : (∑ p : Fin n × Fin n, ∑ k, ∫ Ws, h p.1 k Ws ^ 2 ∂stdG (Idx M n))
      = ∫ Ws, ∑ p : Fin n × Fin n, ∑ k, h p.1 k Ws ^ 2 ∂stdG (Idx M n) := by
    rw [integral_finsetSum _ fun p _ => integrable_finsetSum _ fun k _ => (hl p.1 k).integrable_sq]
    exact Finset.sum_congr rfl fun p _ =>
      (integral_finsetSum _ fun k _ => (hl p.1 k).integrable_sq).symm
  rw [ei]
  have e : ∀ Ws, (∑ p : Fin n × Fin n, ∑ k, h p.1 k Ws ^ 2)
      = ms (x Ws) * ms (d Ws) / n := by
    intro Ws
    simp only [h, ms, Fintype.sum_prod_type, mul_pow, div_pow, ← Finset.sum_div,
      ← Finset.mul_sum]
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
      ← Finset.sum_mul]
    have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
    field_simp
  simp_rw [e]
  exact integral_div _ _

/-- Bounded causal fields automatically satisfy the integrability needed by the exact Gaussian identity. -/
theorem gCorr_moment (hn : 0 < n) (a b : Fin M) (hab : a ≠ b)
    (x d : (Idx M n → ℝ) → Fin n → ℝ)
    (hxd : ∀ i, Det {p : Idx M n | p.1 ≠ a ∧ p.1 ≠ b} (fun Ws => x Ws i))
    (hdd : ∀ i, Det {p : Idx M n | p.1 ≠ a ∧ p.1 ≠ b} (fun Ws => d Ws i))
    (hxm : ∀ i, Measurable fun Ws => x Ws i)
    (hdm : ∀ i, Measurable fun Ws => d Ws i)
    {X D : ℝ} (hx : ∀ Ws, ms (x Ws) ≤ X) (hd : ∀ Ws, ms (d Ws) ≤ D) :
    MemLp (fun Ws => gCorr a b Ws (x Ws) (d Ws)) 2 (matsLaw M n) ∧
      ∫ Ws, gCorr a b Ws (x Ws) (d Ws) ^ 2 ∂matsLaw M n
        = (∫ Ws, ms (x Ws) * ms (d Ws) ∂matsLaw M n) / n := by
  apply gCorr_moment_of_memLp hn a b hab x d hxd hdd hxm hdm
  intro i k
  refine MemLp.of_bound ((hdm i).mul (hxm k)).aestronglyMeasurable
    (Real.sqrt (n * D) * Real.sqrt (n * X)) (ae_of_all _ fun Ws => ?_)
  rw [Real.norm_eq_abs, abs_mul]
  exact mul_le_mul (abs_le_of_ms hn (hd Ws) i) (abs_le_of_ms hn (hx Ws) k)
    (abs_nonneg _) (Real.sqrt_nonneg _)

/-- The width gain is uniform over bounded causal fields of the surrounding Gaussian blocks. -/
theorem gCorr_sq_le (hn : 0 < n) (a b : Fin M) (hab : a ≠ b)
    (x d : (Idx M n → ℝ) → Fin n → ℝ)
    (hxd : ∀ i, Det {p : Idx M n | p.1 ≠ a ∧ p.1 ≠ b} (fun Ws => x Ws i))
    (hdd : ∀ i, Det {p : Idx M n | p.1 ≠ a ∧ p.1 ≠ b} (fun Ws => d Ws i))
    (hxm : ∀ i, Measurable fun Ws => x Ws i)
    (hdm : ∀ i, Measurable fun Ws => d Ws i)
    {X D : ℝ} (hx : ∀ Ws, ms (x Ws) ≤ X) (hd : ∀ Ws, ms (d Ws) ≤ D) :
    ∫ Ws, gCorr a b Ws (x Ws) (d Ws) ^ 2 ∂matsLaw M n ≤ X * D / n := by
  rw [(gCorr_moment hn a b hab x d hxd hdd hxm hdm hx hd).2]
  apply div_le_div_of_nonneg_right _ (Nat.cast_nonneg n)
  have hb : (∫ Ws, ms (x Ws) * ms (d Ws) ∂matsLaw M n)
      ≤ ∫ _ : Idx M n → ℝ, X * D ∂matsLaw M n := by
    refine integral_mono_of_nonneg (ae_of_all _ fun Ws => ?_) (integrable_const _) (ae_of_all _ fun Ws => ?_)
    · exact mul_nonneg (by unfold ms; positivity) (by unfold ms; positivity)
    · exact mul_le_mul (hx Ws) (hd Ws) (by unfold ms; positivity)
        ((show 0 ≤ ms (x Ws) by unfold ms; positivity).trans (hx Ws))
  simpa using hb

/-- Cauchy–Schwarz converts the computed second moment to the average absolute contraction. -/
theorem integral_abs_le_sqrt_sq {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]
    {f : Ω → ℝ} (hf : MemLp f 2 μ) :
    ∫ w, |f w| ∂μ ≤ Real.sqrt (∫ w, f w ^ 2 ∂μ) := by
  apply Real.le_sqrt_of_sq_le
  have h := variance_nonneg (fun w => ‖f w‖) μ
  rw [variance_eq_sub hf.norm] at h
  simpa only [Real.norm_eq_abs, sq_abs, Pi.pow_apply] using (sub_nonneg.mp h)

theorem gCorr_abs_le (hn : 0 < n) (a b : Fin M) (hab : a ≠ b)
    (x d : (Idx M n → ℝ) → Fin n → ℝ)
    (hxd : ∀ i, Det {p : Idx M n | p.1 ≠ a ∧ p.1 ≠ b} (fun Ws => x Ws i))
    (hdd : ∀ i, Det {p : Idx M n | p.1 ≠ a ∧ p.1 ≠ b} (fun Ws => d Ws i))
    (hxm : ∀ i, Measurable fun Ws => x Ws i)
    (hdm : ∀ i, Measurable fun Ws => d Ws i)
    {X D : ℝ} (hx : ∀ Ws, ms (x Ws) ≤ X) (hd : ∀ Ws, ms (d Ws) ≤ D) :
    ∫ Ws, |gCorr a b Ws (x Ws) (d Ws)| ∂matsLaw M n ≤ Real.sqrt (X * D / n) :=
  (integral_abs_le_sqrt_sq (gCorr_moment hn a b hab x d hxd hdd hxm hdm hx hd).1).trans
    (Real.sqrt_le_sqrt (gCorr_sq_le hn a b hab x d hxd hdd hxm hdm hx hd))

end TensorEngine.BlockDepthTwo

#print axioms TensorEngine.BlockDepthTwo.gCorr_moment
#print axioms TensorEngine.BlockDepthTwo.gCorr_abs_le
