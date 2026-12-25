/- The copy-sum and depth-sum readings two-sided at unequal noise moments: with every term's second moment in
   [s_min², s_max²] the executed sum's mean square lies between the reading at s_min and the reading at s_max
   (`broadcast_backward_sum`, `residual_forward`, `grouped_member_sum`; `gain_param_gradient`: its noise term, the
   coherent (∑ x)² m² exact, and the whole reading for entries of one sign and scale). Corollaries of the
   claims' identities; the moment bounds are hypotheses, not derived. -/
import TensorEngine.Proofs.Elementwise
import TensorEngine.Proofs.Linear

open MeasureTheory ProbabilityTheory

namespace TensorEngine

/-- A weighted sum of terms in [lo, hi] with nonnegative weights lies in (∑ w) [lo, hi]. -/
private theorem weighted_sandwich {K : ℕ} (w v : Fin K → ℝ) (lo hi : ℝ) (hw : ∀ c, 0 ≤ w c)
    (hlo : ∀ c, lo ≤ v c) (hhi : ∀ c, v c ≤ hi) :
    (∑ c, w c) * lo ≤ ∑ c, w c * v c ∧ ∑ c, w c * v c ≤ (∑ c, w c) * hi := by
  rw [Finset.sum_mul, Finset.sum_mul]
  exact ⟨Finset.sum_le_sum fun c _ => mul_le_mul_of_nonneg_left (hlo c) (hw c),
    Finset.sum_le_sum fun c _ => mul_le_mul_of_nonneg_left (hhi c) (hw c)⟩

private theorem sandwich {K : ℕ} (v : Fin K → ℝ) (lo hi : ℝ) (hlo : ∀ c, lo ≤ v c) (hhi : ∀ c, v c ≤ hi) :
    (K : ℝ) * lo ≤ ∑ c, v c ∧ ∑ c, v c ≤ (K : ℝ) * hi := by
  simpa using weighted_sandwich (fun _ => 1) v lo hi (fun _ => zero_le_one) hlo hhi

/-- `broadcast_backward_sum`'s reading K² m² + K s², two-sided for copy moments in [smin², smax²]. -/
theorem broadcast_backward_sum_two_sided {Ω : Type*} [MeasureSpace Ω]
    [IsProbabilityMeasure (volume : Measure Ω)]
    (K n : ℕ) (m smin smax : ℝ) (ξ : Fin K → Ω → ℝ) (j : Fin n)
    (hL2 : ∀ c, MemLp (ξ c) 2) (horth : ∀ c c', c ≠ c' → ∫ ω, ξ c ω * ξ c' ω = 0)
    (hmean : ∀ c, ∫ ω, ξ c ω = 0)
    (hlo : ∀ c, smin ^ 2 ≤ ∫ ω, (ξ c ω) ^ 2) (hhi : ∀ c, ∫ ω, (ξ c ω) ^ 2 ≤ smax ^ 2) :
    ((K : ℝ) ^ 2 * m ^ 2 + (K : ℝ) * smin ^ 2 ≤ ∫ ω, (Ops.biasVjpB (fun c _ => m + ξ c ω) j) ^ 2 ∧
      ∫ ω, (Ops.biasVjpB (fun c _ => m + ξ c ω) j) ^ 2 ≤ (K : ℝ) ^ 2 * m ^ 2 + (K : ℝ) * smax ^ 2) ∧
    ((K : ℝ) ^ 2 * m ^ 2 + (K : ℝ) * smin ^ 2 ≤ ∫ ω, (Ops.expandVjp (fun _ c => m + ξ c ω) j) ^ 2 ∧
      ∫ ω, (Ops.expandVjp (fun _ c => m + ξ c ω) j) ^ 2 ≤ (K : ℝ) ^ 2 * m ^ 2 + (K : ℝ) * smax ^ 2) := by
  obtain ⟨hb, he⟩ := broadcast_backward_sum_identity_holds K n m ξ j hL2 horth hmean
  obtain ⟨lo, hi⟩ := sandwich (fun c => ∫ ω, (ξ c ω) ^ 2) _ _ hlo hhi
  rw [hb, he]
  exact ⟨⟨by linarith, by linarith⟩, by linarith, by linarith⟩

/-- `gain_param_gradient`'s noise term (∑ x²) s², two-sided for copy moments in [smin², smax²]; the coherent term
    (∑ x)² m² is kept exact. -/
theorem gain_param_gradient_two_sided {Ω : Type*} [MeasureSpace Ω]
    [IsProbabilityMeasure (volume : Measure Ω)]
    (K n : ℕ) (m smin smax : ℝ) (ξ : Fin K → Ω → ℝ) (x : Fin K → Fin n → ℝ) (j : Fin n)
    (hL2 : ∀ c, MemLp (ξ c) 2) (horth : ∀ c c', c ≠ c' → ∫ ω, ξ c ω * ξ c' ω = 0)
    (hmean : ∀ c, ∫ ω, ξ c ω = 0)
    (hlo : ∀ c, smin ^ 2 ≤ ∫ ω, (ξ c ω) ^ 2) (hhi : ∀ c, ∫ ω, (ξ c ω) ^ 2 ≤ smax ^ 2) :
    (∑ c, x c j) ^ 2 * m ^ 2 + (∑ c, x c j ^ 2) * smin ^ 2
        ≤ ∫ ω, (Ops.gainVjpW (fun c _ => m + ξ c ω) x j) ^ 2 ∧
      ∫ ω, (Ops.gainVjpW (fun c _ => m + ξ c ω) x j) ^ 2
        ≤ (∑ c, x c j) ^ 2 * m ^ 2 + (∑ c, x c j ^ 2) * smax ^ 2 := by
  obtain ⟨lo, hi⟩ := weighted_sandwich (fun c => x c j ^ 2) (fun c => ∫ ω, (ξ c ω) ^ 2) _ _
    (fun c => sq_nonneg _) hlo hhi
  rw [gain_param_gradient_identity_holds K n m ξ x j hL2 horth hmean]
  exact ⟨by linarith, by linarith⟩

/-- `gain_param_gradient`'s whole reading K² x² m² + K x² s², two-sided where also the fixed entries are of one sign
    and scale, 0 ≤ xmin ≤ x_c ≤ xmax (so ∑ x does not cancel). -/
theorem gain_param_gradient_two_sided_one_sign {Ω : Type*} [MeasureSpace Ω]
    [IsProbabilityMeasure (volume : Measure Ω)]
    (K n : ℕ) (m smin smax xmin xmax : ℝ) (ξ : Fin K → Ω → ℝ) (x : Fin K → Fin n → ℝ) (j : Fin n)
    (hL2 : ∀ c, MemLp (ξ c) 2) (horth : ∀ c c', c ≠ c' → ∫ ω, ξ c ω * ξ c' ω = 0)
    (hmean : ∀ c, ∫ ω, ξ c ω = 0)
    (hlo : ∀ c, smin ^ 2 ≤ ∫ ω, (ξ c ω) ^ 2) (hhi : ∀ c, ∫ ω, (ξ c ω) ^ 2 ≤ smax ^ 2)
    (hx0 : 0 ≤ xmin) (hxlo : ∀ c, xmin ≤ x c j) (hxhi : ∀ c, x c j ≤ xmax) :
    ((K : ℝ) * xmin) ^ 2 * m ^ 2 + ((K : ℝ) * xmin ^ 2) * smin ^ 2
        ≤ ∫ ω, (Ops.gainVjpW (fun c _ => m + ξ c ω) x j) ^ 2 ∧
      ∫ ω, (Ops.gainVjpW (fun c _ => m + ξ c ω) x j) ^ 2
        ≤ ((K : ℝ) * xmax) ^ 2 * m ^ 2 + ((K : ℝ) * xmax ^ 2) * smax ^ 2 := by
  obtain ⟨lo, hi⟩ := gain_param_gradient_two_sided K n m smin smax ξ x j hL2 horth hmean hlo hhi
  obtain ⟨s1lo, s1hi⟩ := sandwich (fun c => x c j) _ _ hxlo hxhi
  obtain ⟨s2lo, s2hi⟩ := sandwich (fun c => x c j ^ 2) (xmin ^ 2) (xmax ^ 2)
    (fun c => pow_le_pow_left₀ hx0 (hxlo c) 2)
    (fun c => pow_le_pow_left₀ (hx0.trans (hxlo c)) (hxhi c) 2)
  have hK : (0 : ℝ) ≤ K := Nat.cast_nonneg K
  have hsmin : 0 ≤ smin ^ 2 := sq_nonneg _
  have hsmax : 0 ≤ smax ^ 2 := sq_nonneg _
  have hm : 0 ≤ m ^ 2 := sq_nonneg _
  have q1lo : ((K : ℝ) * xmin) ^ 2 ≤ (∑ c, x c j) ^ 2 := pow_le_pow_left₀ (mul_nonneg hK hx0) s1lo 2
  have q1hi : (∑ c, x c j) ^ 2 ≤ ((K : ℝ) * xmax) ^ 2 :=
    pow_le_pow_left₀ ((mul_nonneg hK hx0).trans s1lo) s1hi 2
  refine ⟨le_trans (add_le_add (mul_le_mul_of_nonneg_right q1lo hm) (mul_le_mul_of_nonneg_right s2lo hsmin)) lo,
    le_trans hi (add_le_add (mul_le_mul_of_nonneg_right q1hi hm) (mul_le_mul_of_nonneg_right s2hi hsmax))⟩

/-- `residual_forward`'s reading x0² + L a² s², two-sided for branch moments in [smin², smax²]. -/
theorem residual_forward_two_sided {Ω : Type*} [MeasureSpace Ω]
    [IsProbabilityMeasure (volume : Measure Ω)]
    (L : ℕ) (a x0 smin smax : ℝ) (b : Fin L → Ω → ℝ)
    (hL2 : ∀ l, MemLp (b l) 2) (horth : ∀ l l', l ≠ l' → ∫ ω, b l ω * b l' ω = 0)
    (hmean : ∀ l, ∫ ω, b l ω = 0)
    (hlo : ∀ l, smin ^ 2 ≤ ∫ ω, (b l ω) ^ 2) (hhi : ∀ l, ∫ ω, (b l ω) ^ 2 ≤ smax ^ 2) :
    x0 ^ 2 + (L : ℝ) * (a ^ 2 * smin ^ 2) ≤ ∫ ω, (Ops.residualStack a x0 (fun l => b l ω)) ^ 2 ∧
      ∫ ω, (Ops.residualStack a x0 (fun l => b l ω)) ^ 2 ≤ x0 ^ 2 + (L : ℝ) * (a ^ 2 * smax ^ 2) := by
  obtain ⟨lo, hi⟩ := sandwich (fun l => ∫ ω, (b l ω) ^ 2) _ _ hlo hhi
  have ha : 0 ≤ a ^ 2 := sq_nonneg _
  rw [residual_forward_identity_holds L a x0 b hL2 horth hmean]
  exact ⟨by nlinarith [mul_le_mul_of_nonneg_left lo ha], by nlinarith [mul_le_mul_of_nonneg_left hi ha]⟩

/-- `grouped_member_sum`'s reading G² μ² + G s², two-sided for member noise moments in [smin², smax²]. -/
theorem grouped_member_sum_two_sided {Ω : Type*} [MeasureSpace Ω]
    [IsProbabilityMeasure (volume : Measure Ω)]
    (G m n : ℕ) (k μ smin smax : ℝ) (W : Fin G → Fin m → Fin n → Ω → ℝ) (g : Fin G → Fin m → Ω → ℝ) (j : Fin n)
    (hL2 : ∀ c, MemLp (fun ω => Ops.linearT k (fun i j' => W c i j' ω) (fun i => g c i ω) j - μ) 2 volume)
    (horth : ∀ c c', c ≠ c' →
      ∫ ω, (Ops.linearT k (fun i j' => W c i j' ω) (fun i => g c i ω) j - μ)
        * (Ops.linearT k (fun i j' => W c' i j' ω) (fun i => g c' i ω) j - μ) = 0)
    (hmean : ∀ c, ∫ ω, (Ops.linearT k (fun i j' => W c i j' ω) (fun i => g c i ω) j - μ) = 0)
    (hlo : ∀ c, smin ^ 2 ≤ ∫ ω, (Ops.linearT k (fun i j' => W c i j' ω) (fun i => g c i ω) j - μ) ^ 2)
    (hhi : ∀ c, ∫ ω, (Ops.linearT k (fun i j' => W c i j' ω) (fun i => g c i ω) j - μ) ^ 2 ≤ smax ^ 2) :
    (G : ℝ) ^ 2 * μ ^ 2 + (G : ℝ) * smin ^ 2
        ≤ ∫ ω, (∑ c, Ops.linearT k (fun i j' => W c i j' ω) (fun i => g c i ω) j) ^ 2 ∧
      ∫ ω, (∑ c, Ops.linearT k (fun i j' => W c i j' ω) (fun i => g c i ω) j) ^ 2
        ≤ (G : ℝ) ^ 2 * μ ^ 2 + (G : ℝ) * smax ^ 2 := by
  obtain ⟨lo, hi⟩ := sandwich
    (fun c => ∫ ω, (Ops.linearT k (fun i j' => W c i j' ω) (fun i => g c i ω) j - μ) ^ 2) _ _ hlo hhi
  rw [grouped_member_sum_identity_holds G m n k μ W g j hL2 horth hmean]
  exact ⟨by linarith, by linarith⟩

end TensorEngine
