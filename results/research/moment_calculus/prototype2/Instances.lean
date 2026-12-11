/- Instances of the Gram calculus: each theorem states EXACTLY the Prop of the generated claim (`TensorEngine/Generated`)
   and proves it as (reflection step: the executed op unfolds to a linear form) + (Gram theorem) + (ring). -/
import TensorEngine.GramProto.Gram
import TensorEngine.Generated.Elementwise
import TensorEngine.Generated.Linear
import TensorEngine.Generated.Attention
import TensorEngine.Generated.StreamMix
import TensorEngine.Generated.Sums
import TensorEngine.Generated.Positivity
import TensorEngine.Generated.Recurrence
import TensorEngine.Generated.Updates
import TensorEngine.Generated.Dropout
import Mathlib.Algebra.Order.Chebyshev
import TensorEngine.OpsReal.Elementwise
import TensorEngine.OpsReal.Attention

open MeasureTheory ProbabilityTheory Finset

namespace TensorEngine.GramInst

open Ops

theorem weighted_sum_orthogonal : weighted_sum_orthogonal_identity := by
  intro Ω _ _ n s u hu horth
  have e : ∀ ω, s * ∑ i, u i ω = ∑ i, s * u i ω := fun ω => Finset.mul_sum ..
  simp_rw [e]
  rw [Gram.expand_orth u (fun _ => s) (Gram.pairInt_of_memLp hu) horth, Finset.mul_sum]

theorem add_forward : add_forward_identity := by
  intro Ω _ _ X Y c
  constructor
  · intro hX hY hXY
    let Z : Fin 2 → Ω → ℝ := ![X, Y]
    have hZ : ∀ i, MemLp (Z i) 2 := fun i => by fin_cases i <;> simpa [Z]
    have hO : ∀ i j, i ≠ j → ∫ ω, Z i ω * Z j ω = 0 := fun i j hij => by
      fin_cases i <;> fin_cases j <;>
        first | exact absurd rfl hij | simpa [Z] using hXY | simpa [Z, mul_comm] using hXY
    have h := Gram.expand_orth Z (fun _ => 1) (Gram.pairInt_of_memLp hZ) hO
    simpa [Z, Ops.biasAdd, Fin.sum_univ_two] using h
  · intro hX hmean
    have h := Gram.expand_affine_orth (fun _ : Unit => X) (fun _ => 1) c (Gram.pairInt_of_memLp fun _ => hX)
      (fun _ => hX.integrable one_le_two) (fun i j hij => absurd (Subsingleton.elim i j) hij) fun _ => hmean
    simpa [Ops.offsetBy, add_comm] using h

theorem residual_forward : residual_forward_identity := by
  intro Ω _ _ L a x0 b hb horth hmean
  have e : ∀ ω, Ops.residualStack a x0 (fun l => b l ω) = x0 + ∑ l, a * b l ω := fun ω => by
    rw [Ops.residualStack_eq]; simp [mul_comm]
  simp_rw [e]
  rw [Gram.expand_affine_orth b (fun _ => a) x0 (Gram.pairInt_of_memLp hb)
    (fun l => (hb l).integrable one_le_two) horth hmean, Finset.mul_sum]

theorem sum_of_mean_plus_noise : sum_of_mean_plus_noise_identity := by
  intro Ω _ _ K m s ξ hξ horth hmean hvar
  have e : ∀ ω, Ops.sumFin K (fun j => m + ξ j ω) = ∑ j, 1 * (m + ξ j ω) := fun ω => by
    simp [Ops.sumFin_eq_sum]
  simp_rw [e]
  rw [Gram.expand_mean_noise (fun _ => 1) (fun _ => m) ξ (Gram.pairInt_of_memLp hξ)
    (fun i => (hξ i).integrable one_le_two) horth hmean]
  simp [hvar] <;> ring

theorem attend_mean_plus_noise : attend_mean_plus_noise_identity := by
  intro Ω _ _ T p m s ξ hξ horth hmean hvar
  have e : ∀ ω, Ops.attend p (fun k => m + ξ k ω) = ∑ k, p k * (m + ξ k ω) := fun ω => by
    simp [Ops.attend_eq]
  simp_rw [e]
  rw [Gram.expand_mean_noise p (fun _ => m) ξ (Gram.pairInt_of_memLp hξ)
    (fun i => (hξ i).integrable one_le_two) horth hmean]
  simp only [hvar]
  rw [← Finset.sum_mul, ← Finset.sum_mul]; ring

theorem grouped_member_sum : grouped_member_sum_identity := by
  intro Ω _ _ G m n k μ W g j hL2 horth hmean
  let Y : Fin G → Ω → ℝ := fun c ω => Ops.linearT k (fun i j' => W c i j' ω) (fun i => g c i ω) j - μ
  have e : ∀ ω, ∑ c, Ops.linearT k (fun i j' => W c i j' ω) (fun i => g c i ω) j
      = (G : ℝ) * μ + ∑ c, 1 * Y c ω := fun ω => by
    simp only [Y, one_mul, Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
      nsmul_eq_mul]
    ring
  simp_rw [e]
  rw [Gram.expand_affine_orth Y (fun _ => 1) _ (Gram.pairInt_of_memLp hL2)
    (fun c => (hL2 c).integrable one_le_two) horth hmean]
  simp [mul_pow, Y]

theorem linear_init_forward : linear_init_forward_identity := by
  intro Ω _ _ m n k s W x i hW hx horth hvar hind
  have e : ∀ ω, (Ops.linear k (fun i' j => W i' j ω) (fun j => x j ω) i) ^ 2
      = (∑ j, k * (W i j ω * x j ω)) ^ 2 := fun ω => by
    rw [linear_apply, Finset.sum_mul]
    congr 1; exact sum_congr rfl fun j _ => by ring
  simp_rw [e]
  exact Gram.expand_rows (W i) x k s hind hW hx horth hvar

theorem linear_backward_random : linear_backward_random_identity := by
  intro Ω _ _ m n k s W g j hW hg horth hvar hind
  have e : ∀ ω, (Ops.linearT k (fun i' j' => W i' j' ω) (fun i => g i ω) j) ^ 2
      = (∑ i, k * (W i j ω * g i ω)) ^ 2 := fun ω => by
    rw [linearT_apply, Finset.sum_mul]
    congr 1; exact sum_congr rfl fun i _ => by ring
  simp_rw [e]
  exact Gram.expand_rows (fun i => W i j) g k s hind hW hg horth hvar

theorem independent_update_action : independent_update_action_identity := by
  intro Ω _ _ m n k s D X i hD hX hiid hind hmean hvar
  have e : ∀ ω, (Ops.linear k (fun i' j => D i' j ω) (fun j => X j ω) i) ^ 2
      = (∑ j, k * (D i j ω * X j ω)) ^ 2 := fun ω => by
    rw [linear_apply, Finset.sum_mul]
    congr 1; exact sum_congr rfl fun j _ => by ring
  simp_rw [e]
  exact Gram.expand_rows (D i) X k s hind hD hX (fun j j' hjj' =>
    Gram.entry_orth_of_indep_centred (hiid.indepFun hjj') (hD j) (hD j') (hmean j)) hvar

theorem dropout_noise_sum : dropout_noise_sum_identity := by
  intro Ω _ _ n q m w x hq hq1 hmm hwm hxm hL2 hbool hmean hpair hind
  have hM := fun i => Gram.mask_moments hq (hmm i) (hbool i) (hmean i)
  have hνL : ∀ i, MemLp (fun ω => m i ω / q - 1) 2 := fun i => (hM i).1
  have hν0 : ∀ i, ∫ ω, (m i ω / q - 1) = 0 := fun i => (hM i).2.1
  have hν2 : ∀ i, ∫ ω, (m i ω / q - 1) ^ 2 = (1 - q) / q := fun i => (hM i).2.2
  have hνind : IndepFun (fun ω i => m i ω / q - 1) (fun ω i => w i ω * x i ω) :=
    hind.comp (φ := fun v : Fin n → ℝ => fun i => v i / q - 1)
      (ψ := fun p : Fin n → ℝ × ℝ => fun i => (p i).1 * (p i).2)
      (measurable_pi_lambda _ fun i => by fun_prop) (measurable_pi_lambda _ fun i => by fun_prop)
  have hE := fun i j => Gram.entry_vec_indep (fun i ω => m i ω / q - 1) (fun i ω => w i ω * x i ω)
    hνind hνL hL2 i j
  have e : ∀ ω, ∑ i, w i ω * (m i ω * x i ω / q - x i ω)
      = ∑ i, 1 * ((m i ω / q - 1) * (w i ω * x i ω)) := fun ω =>
    sum_congr rfl fun i _ => by ring
  simp_rw [e]
  have hdiag : ∀ i, ∫ ω, ((m i ω / q - 1) * (w i ω * x i ω)) ^ 2
      = (1 - q) / q * ∫ ω, (w i ω * x i ω) ^ 2 := fun i => by
    have h := hE i i
    have e1 : ∀ ω, ((m i ω / q - 1) * (w i ω * x i ω)) ^ 2
        = ((m i ω / q - 1) * (w i ω * x i ω)) * ((m i ω / q - 1) * (w i ω * x i ω)) := fun ω => sq _
    have e2 : ∀ ω, (m i ω / q - 1) * (m i ω / q - 1) = (m i ω / q - 1) ^ 2 := fun ω => (sq _).symm
    have e3 : ∀ ω, (w i ω * x i ω) * (w i ω * x i ω) = (w i ω * x i ω) ^ 2 := fun ω => (sq _).symm
    simp_rw [e1]
    rw [h]
    simp_rw [e2, e3]
    rw [hν2 i]
  have hO : ∀ i j, i ≠ j → ∫ ω, (m i ω / q - 1) * (m j ω / q - 1) = 0 := fun i j hij => by
    have hp : IndepFun (fun ω => m i ω / q - 1) (fun ω => m j ω / q - 1) :=
      (hpair i j hij).comp (φ := fun t : ℝ => t / q - 1) (ψ := fun t : ℝ => t / q - 1)
        (by fun_prop) (by fun_prop)
    rw [Gram.entry_indep hp (hνL i).aestronglyMeasurable (hνL j).aestronglyMeasurable, hν0 i, zero_mul]
  rw [Gram.expand_orth (fun i ω => (m i ω / q - 1) * (w i ω * x i ω)) (fun _ => 1)
    (Gram.pairInt_vec_indep (fun i ω => m i ω / q - 1) (fun i ω => w i ω * x i ω) hνind hνL hL2)
    (fun i j hij => by rw [hE i j, hO i j hij, zero_mul])]
  simp_rw [hdiag]
  simp [Finset.mul_sum]

theorem attend_backward_values : attend_backward_values_identity := by
  intro Ω _ _ Tq Tk d s p μ ξ k c hξ horth hmean hvar
  have e : ∀ ω, Ops.attendBackV p (fun q c' => μ q c' + ξ q c' ω) k c
      = ∑ q, p q k * (μ q c + ξ q c ω) := fun ω => by
    rw [Ops.attendBackV_apply]; exact sum_congr rfl fun q _ => mul_comm _ _
  simp_rw [e]
  exact Gram.mean_noise_moment (fun q => p q k) (fun q => μ q c) (fun q ω => ξ q c ω) s
    (Gram.pairInt_of_memLp hξ) (fun i => (hξ i).integrable one_le_two) horth hmean hvar

theorem attend_backward_probs : attend_backward_probs_identity := by
  intro Ω _ _ Tq Tk d s g μ ξ q k hξ horth hmean hvar
  have e : ∀ ω, Ops.attendBackP g (fun k' c => μ k' c + ξ k' c ω) q k
      = ∑ c, g q c * (μ k c + ξ k c ω) := fun ω => by simp
  simp_rw [e]
  exact Gram.mean_noise_moment (fun c => g q c) (fun c => μ k c) (fun c ω => ξ k c ω) s
    (Gram.pairInt_of_memLp hξ) (fun i => (hξ i).integrable one_le_two) horth hmean hvar

theorem contract_backward_keys : contract_backward_keys_identity := by
  intro Ω _ _ Tq Tk d factor s dS μ ξ q c hξ horth hmean hvar
  have e : ∀ ω, Ops.contractBackA factor dS (fun k c' => μ k c' + ξ k c' ω) q c
      = ∑ k, (factor * dS q k) * (μ k c + ξ k c ω) := fun ω => by
    simp only [contractBackA_apply]; exact sum_congr rfl fun k _ => by ring
  simp_rw [e]
  obtain ⟨h1, -⟩ := Gram.mean_noise_moment (fun k => factor * dS q k) (fun k => μ k c) (fun k ω => ξ k c ω) s
    (Gram.pairInt_of_memLp hξ) (fun i => (hξ i).integrable one_le_two) horth hmean hvar
  refine ⟨?_, by simpa using Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun k => dS q k) (fun k => μ k c)⟩
  have a : ∑ k, factor * dS q k * μ k c = factor * ∑ k, dS q k * μ k c := by
    rw [Finset.mul_sum]; exact sum_congr rfl fun k _ => by ring
  have b : ∑ k, (factor * dS q k) ^ 2 = factor ^ 2 * ∑ k, dS q k ^ 2 := by
    rw [Finset.mul_sum]; exact sum_congr rfl fun k _ => by ring
  rw [h1, a, b]; ring

theorem contract_backward_queries : contract_backward_queries_identity := by
  intro Ω _ _ Tq Tk d factor s dS μ ξ k c hξ horth hmean hvar
  have e : ∀ ω, Ops.contractBackB factor dS (fun q c' => μ q c' + ξ q c' ω) k c
      = ∑ q, (factor * dS q k) * (μ q c + ξ q c ω) := fun ω => by
    simp only [contractBackB_apply]; exact sum_congr rfl fun q _ => by ring
  simp_rw [e]
  obtain ⟨h1, -⟩ := Gram.mean_noise_moment (fun q => factor * dS q k) (fun q => μ q c) (fun q ω => ξ q c ω) s
    (Gram.pairInt_of_memLp hξ) (fun i => (hξ i).integrable one_le_two) horth hmean hvar
  refine ⟨?_, by simpa using Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun q => dS q k) (fun q => μ q c)⟩
  have a : ∑ q, factor * dS q k * μ q c = factor * ∑ q, dS q k * μ q c := by
    rw [Finset.mul_sum]; exact sum_congr rfl fun q _ => by ring
  have b : ∑ q, (factor * dS q k) ^ 2 = factor ^ 2 * ∑ q, dS q k ^ 2 := by
    rw [Finset.mul_sum]; exact sum_congr rfl fun q _ => by ring
  rw [h1, a, b]; ring

theorem noncancel_sum : noncancel_sum_identity := by
  intro Ω _ _ K X hX hP
  have e : ∀ ω, Ops.sumFin K (fun j => X j ω) = ∑ j, 1 * X j ω := fun ω => by simp [Ops.sumFin_eq_sum]
  simp_rw [e]
  simpa using Gram.expand_ge_diag X (fun _ => 1) (Gram.pairInt_of_memLp hX) (fun _ => zero_le_one) hP

theorem mul_forward : mul_forward_identity := by
  intro Ω _ _ X Y hX hY hind
  have hind2 : IndepFun (fun ω => X ω ^ 2) (fun ω => Y ω ^ 2) :=
    hind.comp (φ := fun t : ℝ => t ^ 2) (ψ := fun t : ℝ => t ^ 2) (by fun_prop) (by fun_prop)
  simp only [Ops.mulElem, mul_pow]
  exact Gram.entry_indep hind2 hX.integrable_sq.aestronglyMeasurable hY.integrable_sq.aestronglyMeasurable

theorem delta_rule_readout_moment : delta_rule_readout_moment_identity := by
  intro Ω _ _ T a v ha horth
  refine ⟨?_, fun ω => ?_⟩
  · have e : ∀ ω, ∑ s, a s ω * v s = ∑ s, v s * a s ω := fun ω => sum_congr rfl fun s _ => mul_comm _ _
    simp_rw [e]
    exact Gram.expand_orth a v (Gram.pairInt_of_memLp ha) horth
  · simpa using sq_sum_le_card_mul_sum_sq (s := Finset.univ) (f := fun s => a s ω * v s)

theorem coefficient_gradient : coefficient_gradient_identity := by
  intro Ω _ _ K s σ g μ ξ hξ horth hmean hvar
  refine ⟨?_, by simpa using Finset.sum_mul_sq_le_sq_mul_sq Finset.univ g μ⟩
  have e : ∀ ω, s * ∑ c, g c * (μ c + ξ c ω) = ∑ c, (s * g c) * (μ c + ξ c ω) := fun ω => by
    rw [Finset.mul_sum]; exact sum_congr rfl fun c _ => by ring
  simp_rw [e]
  obtain ⟨h1, -⟩ := Gram.mean_noise_moment (fun c => s * g c) μ ξ σ (Gram.pairInt_of_memLp hξ)
    (fun i => (hξ i).integrable one_le_two) horth hmean hvar
  have a : ∑ c, s * g c * μ c = s * ∑ c, g c * μ c := by
    rw [Finset.mul_sum]; exact sum_congr rfl fun c _ => by ring
  have b : ∑ c, (s * g c) ^ 2 = s ^ 2 * ∑ c, g c ^ 2 := by
    rw [Finset.mul_sum]; exact sum_congr rfl fun c _ => by ring
  rw [h1, a, b]; ring

theorem gain_param_gradient : gain_param_gradient_identity := by
  intro Ω _ _ K n m ξ x j hξ horth hmean
  have e : ∀ ω, Ops.gainVjpW (fun c _ => m + ξ c ω) x j = ∑ c, x c j * (m + ξ c ω) := fun ω => by
    rw [Ops.gainVjpW_eq]; exact sum_congr rfl fun c _ => mul_comm _ _
  simp_rw [e]
  rw [Gram.expand_mean_noise (fun c => x c j) (fun _ => m) ξ (Gram.pairInt_of_memLp hξ)
    (fun i => (hξ i).integrable one_le_two) horth hmean, ← Finset.sum_mul]
  ring

theorem broadcast_backward_sum : broadcast_backward_sum_identity := by
  intro Ω _ _ K n m ξ j hξ horth hmean
  have key : ∫ ω, (∑ c, 1 * (m + ξ c ω)) ^ 2 = (K : ℝ) ^ 2 * m ^ 2 + ∑ c, ∫ ω, (ξ c ω) ^ 2 := by
    rw [Gram.expand_mean_noise (fun _ => 1) (fun _ => m) ξ (Gram.pairInt_of_memLp hξ)
      (fun i => (hξ i).integrable one_le_two) horth hmean]
    simp [mul_pow]
  refine ⟨?_, ?_⟩ <;> simpa [Ops.biasVjpB_eq, Ops.expandVjp_eq] using key

end TensorEngine.GramInst
