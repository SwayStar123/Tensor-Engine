/- A finite probability bound for the actual one-step block-product error at alpha = 1/2. -/
import TensorEngine.Proofs.BlockDepthTwo.HalfNetwork
import TensorEngine.Proofs.BlockDepthTwo.HalfMoment

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.BlockDepthTwo

open Programs Programs.ResNet

variable {n L : ℕ}

/-- The square-root depth factor has exactly the depth-uniform Gaussian energy budget. -/
lemma half_depth_budget (hL : 0 < L) (c0 : ℝ) :
    (c0 / Real.sqrt (L : ℝ)) ^ 2 * L = c0 ^ 2 := by
  rw [div_pow, Real.sq_sqrt (Nat.cast_nonneg L)]
  field_simp

/-- Both Gaussian event errors and the finite trained-output remainder have explicit rates. -/
theorem half_probability_gap_le {c0 η H K anet t s ε : ℝ} (hn : 0 < n) (hL : 0 < L)
    (hc0 : 0 < c0) (hK : 0 ≤ K) (hH : 0 ≤ H)
    (hnet : 0 < anet) (hnet2 : 2 * anet < 1) (ht : 0 < t) (hs : 0 ≤ s) (hε : 0 < ε)
    (χ : (Idx (2 * L) n → ℝ) → ℝ) (u v : Vec n) (hu : nrm u ≤ K) (hv : nrm v ≤ K)
    (hχ : ∀ W, |χ W| ≤ H) :
    let R := t / (1 - 2 * anet)
    let M := intervalGain c0 R s
    matsLaw (2 * L) n {W | ε ≤ outputGap (c0 / Real.sqrt L) (η * c0 / Real.sqrt L) χ u v W}
      ≤ ENNReal.ofReal (2 * (L : ℝ) * ((1 + 2 / anet) ^ 2 * Real.exp (-(t ^ 2 / 2))) ^ n)
        + ENNReal.ofReal (intervalTail c0 R s L n)
        + ENNReal.ofReal ((halfGapConstant c0 η H R M K * Real.sqrt (K ^ 4 * Real.exp (c0 ^ 2)) / ε) /
          Real.sqrt ((n : ℝ) * L)) := by
  dsimp only
  set R := t / (1 - 2 * anet)
  set M := intervalGain c0 R s
  set C := halfGapConstant c0 η H R M K
  have hR : 0 < R := div_pos ht (by linarith)
  have hM : 0 ≤ M := by unfold M intervalGain; positivity
  have hC : 0 ≤ C := by unfold C halfGapConstant; positivity
  have hc : (c0 / Real.sqrt (L : ℝ)) ^ 2 * L ≤ c0 ^ 2 := (half_depth_budget hL c0).le
  have hmu : Stab.ms u ≤ K ^ 2 := by
    rw [← nrm_sq]
    exact (sq_le_sq₀ (nrm_nonneg _) hK).mpr hu
  have hmv : Stab.ms v ≤ K ^ 2 := by
    rw [← nrm_sq]
    exact (sq_le_sq₀ (nrm_nonneg _) hK).mpr hv
  have hprod : Stab.ms u * Stab.ms v * Real.exp (c0 ^ 2) ≤ K ^ 4 * Real.exp (c0 ^ 2) := by
    calc Stab.ms u * Stab.ms v * Real.exp (c0 ^ 2)
        ≤ (K ^ 2 * K ^ 2) * Real.exp (c0 ^ 2) := by
          apply mul_le_mul_of_nonneg_right _ (Real.exp_pos _).le
          exact mul_le_mul hmu hmv (by unfold Stab.ms; positivity) (sq_nonneg K)
      _ = _ := by ring
  have hmarkov : matsLaw (2 * L) n
      {W | ε ≤ C / ((L : ℝ) * Real.sqrt L) * rawCorrSum (c0 / Real.sqrt L) u v W}
      ≤ ENNReal.ofReal ((C * Real.sqrt (K ^ 4 * Real.exp (c0 ^ 2)) / ε) /
          Real.sqrt ((n : ℝ) * L)) := by
    refine (rawCorrSum_markov hn hL hC hε hc u v).trans (ENNReal.ofReal_le_ofReal ?_)
    apply div_le_div_of_nonneg_right _ (Real.sqrt_nonneg _)
    apply div_le_div_of_nonneg_right _ hε.le
    exact mul_le_mul_of_nonneg_left (Real.sqrt_le_sqrt hprod) hC
  have hsub : {W | ε ≤ outputGap (c0 / Real.sqrt L) (η * c0 / Real.sqrt L) χ u v W} ⊆
      {W | (¬ ∀ k, Stab.OpNormLe (fun i j => DepthRay.wOf W k i j / Real.sqrt n) R) ∨
        W ∈ intervalBad (initBlockOp (c0 / Real.sqrt L)) M L} ∪
      {W | ε ≤ C / ((L : ℝ) * Real.sqrt L) * rawCorrSum (c0 / Real.sqrt L) u v W} := by
    intro W hgap
    by_cases hb : (¬ ∀ k, Stab.OpNormLe (fun i j => DepthRay.wOf W k i j / Real.sqrt n) R) ∨
        W ∈ intervalBad (initBlockOp (c0 / Real.sqrt L)) M L
    · exact Or.inl hb
    · have hW : ∀ k, Stab.OpNormLe (fun i j => DepthRay.wOf W k i j / Real.sqrt n) R :=
        not_not.mp (not_or.mp hb).1
      have hphi : ∀ m ≤ L, ∀ j ≤ m,
          ‖HDepth.phi (initBlockOp (c0 / Real.sqrt L) W) m j‖ ≤ M := by
        intro m hm j hj
        exact le_of_not_gt fun he => (not_or.mp hb).2 ⟨j, m, hj, hm, he⟩
      apply Or.inr
      change ε ≤ C / ((L : ℝ) * Real.sqrt L) * rawCorrSum (c0 / Real.sqrt L) u v W
      change ε ≤ outputGap (c0 / Real.sqrt L) (η * c0 / Real.sqrt L) χ u v W at hgap
      refine hgap.trans ?_
      simpa only [rawCorrSum] using
        outputGap_half_on_event hn hL hc0.le hR.le hM hK hH χ u v hu hv (hχ W) hW hphi
  refine (measure_mono hsub).trans ((measure_union_le _ _).trans (add_le_add ?_ hmarkov))
  exact gaussian_intervals_and_op_bound hn hL hc0 hnet hnet2 ht hs

/-- Coordinate-gradient SGD at the square-root depth scale and normalized rate η. -/
def halfLossSGDGap (c0 η : ℝ) (ℓ : ℝ → ℝ) (u v : Vec n) (W : Idx (2 * L) n → ℝ) : ℝ :=
  |dot v (actualSGD (c0 / Real.sqrt L) η L ℓ (gaussA W) (gaussB W) u v)
    - dot v (tangent (c0 / Real.sqrt L) (η * c0 / Real.sqrt L)
      (deriv ℓ (netOut (c0 / Real.sqrt L) L (gaussA W) (gaussB W) u v))
      L (gaussA W) (gaussB W) u v L)|

lemma halfLossSGDGap_eq_outputGap (c0 η : ℝ) (ℓ : ℝ → ℝ) (u v : Vec n)
    (W : Idx (2 * L) n → ℝ)
    (hℓ : DifferentiableAt ℝ ℓ (netOut (c0 / Real.sqrt L) L (gaussA W) (gaussB W) u v)) :
    halfLossSGDGap c0 η ℓ u v W = outputGap (c0 / Real.sqrt L) (η * c0 / Real.sqrt L)
      (fun W => deriv ℓ (netOut (c0 / Real.sqrt L) L (gaussA W) (gaussB W) u v)) u v W := by
  unfold halfLossSGDGap outputGap
  rw [actualSGD_eq_trained _ _ _ _ _ _ _ _ hℓ, ← mul_div_assoc]

/-- The alpha-half tail bound for a genuine finite step on any differentiable scalar loss. -/
theorem half_actualSGD_probability_le {c0 η H K anet t s ε : ℝ} (hn : 0 < n) (hL : 0 < L)
    (hc0 : 0 < c0) (hK : 0 ≤ K) (hH : 0 ≤ H)
    (hnet : 0 < anet) (hnet2 : 2 * anet < 1) (ht : 0 < t) (hs : 0 ≤ s) (hε : 0 < ε)
    (ℓ : ℝ → ℝ) (hℓ : Differentiable ℝ ℓ) (hderiv : ∀ f, |deriv ℓ f| ≤ H)
    (u v : Vec n) (hu : nrm u ≤ K) (hv : nrm v ≤ K) :
    let R := t / (1 - 2 * anet)
    let M := intervalGain c0 R s
    matsLaw (2 * L) n {W | ε ≤ halfLossSGDGap c0 η ℓ u v W}
      ≤ ENNReal.ofReal (2 * (L : ℝ) * ((1 + 2 / anet) ^ 2 * Real.exp (-(t ^ 2 / 2))) ^ n)
        + ENNReal.ofReal (intervalTail c0 R s L n)
        + ENNReal.ofReal ((halfGapConstant c0 η H R M K * Real.sqrt (K ^ 4 * Real.exp (c0 ^ 2)) / ε) /
          Real.sqrt ((n : ℝ) * L)) := by
  have he : ∀ W, halfLossSGDGap c0 η ℓ u v W = outputGap (c0 / Real.sqrt L) (η * c0 / Real.sqrt L)
      (fun W => deriv ℓ (netOut (c0 / Real.sqrt L) L (gaussA W) (gaussB W) u v)) u v W :=
    fun W => halfLossSGDGap_eq_outputGap c0 η ℓ u v W (hℓ _)
  simp only [he]
  exact half_probability_gap_le hn hL hc0 hK hH hnet hnet2 ht hs hε _ u v hu hv (fun W => hderiv _)

#print axioms half_probability_gap_le
#print axioms half_actualSGD_probability_le

end TensorEngine.BlockDepthTwo
