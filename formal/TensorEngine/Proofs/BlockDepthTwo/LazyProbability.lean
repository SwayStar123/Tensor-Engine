/- The genuine first-block output linearization ratio at Gaussian initialization. -/
import TensorEngine.Proofs.BlockDepthTwo.Init
import TensorEngine.Proofs.BlockDepthTwo.Laziness
import TensorEngine.Proofs.BlockDepthTwo.Nonaffine
import TensorEngine.Proofs.DepthRay.AvgEvent
import TensorEngine.Proofs.DepthRay.ReluTail
import TensorEngine.Proofs.DepthRay.SuffixBound

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.BlockDepthTwo

open Programs Programs.ResNet

variable {n L : ℕ}

def firstLazyRatio (c a : ℝ) (χ : (Idx (2 * L) n → ℝ) → ℝ) (u v : Vec n)
    (W : Idx (2 * L) n → ℝ) : ℝ :=
  localLazyRatio a (χ W) (gaussA W 0) (gaussB W 0) u
    (downstream c L (gaussA W) (gaussB W) v 0)

def firstDerivative (c a : ℝ) (χ : (Idx (2 * L) n → ℝ) → ℝ) (u v : Vec n)
    (W : Idx (2 * L) n → ℝ) : ℝ :=
  c * localSlope a (χ W) (gaussA W 0) (gaussB W 0) u
    (downstream c L (gaussA W) (gaussB W) v 0)

/-- The ratio's denominator is nonzero on the operator and forward-norm events. -/
lemma firstDerivative_ne_zero_on_event {R c a : ℝ} (hR : 0 ≤ R) (hc : c ≠ 0) (ha : a ≠ 0)
    (hsmall : |c| * R ^ 2 < 1) (χ : (Idx (2 * L) n → ℝ) → ℝ) (u v : Vec n)
    (hu : 0 < Stab.ms u) (hv : 0 < nrm v) {W : Idx (2 * L) n → ℝ} (hχ : χ W ≠ 0)
    (hW : ∀ k, Stab.OpNormLe (fun i j => DepthRay.wOf W k i j / Real.sqrt n) R)
    (hforward : Stab.ms u ≤ 16 * Stab.ms (mv (gaussA W 0) u)) :
    firstDerivative c a χ u v W ≠ 0 := by
  have hy : 0 < Stab.ms (mv (gaussA W 0) u) := by linarith
  have hd := nrm_netD_pos hR hsmall (gaussA W) (gaussB W) v L hv
    (fun l _ => hW (2 * l)) (fun l _ => hW (2 * l + 1)) (L - (0 + 1)) (by omega)
  have hd' : 0 < Stab.ms (downstream c L (gaussA W) (gaussB W) v 0) := by
    rw [← nrm_sq]
    exact sq_pos_of_pos hd
  exact mul_ne_zero hc (localSlope_ne_zero a (χ W) (gaussA W 0) (gaussB W 0) u
    (downstream c L (gaussA W) (gaussB W) v 0) ha hχ hy hd')

/-- A square Gaussian matrix preserves a fixed nonzero input norm from below with exponential probability. -/
lemma first_forward_lowerTail (hn : 0 < n) (hL : 0 < L) (u : Vec n) (hu : 0 < Stab.ms u) :
    matsLaw (2 * L) n {W | 16 * Stab.ms (mv (gaussA W 0) u) ≤ Stab.ms u}
      ≤ ENNReal.ofReal (Real.exp (-(n : ℝ) / 8)) := by
  let E : Set (Mat n) := {W | 16 * Stab.ms (mv (fun i j => W i j / Real.sqrt n) u) ≤ Stab.ms u}
  have hlower : DepthRay.νb n E ≤ ENNReal.ofReal (Real.exp (-(n : ℝ) / 8)) := by
    refine (measure_mono ?_).trans (DepthRay.lowerTail_relu_sq (p := n) hn u hu)
    intro W hW
    have hlin : Ops.linear (1 / Real.sqrt n) W u = mv (fun i j => W i j / Real.sqrt n) u := by
      funext i
      simp only [Ops.linear_apply, mv, Finset.sum_mul]
      exact Finset.sum_congr rfl fun j _ => by ring
    have hsum : (∑ i, Ops.relu (Ops.linear (1 / Real.sqrt n) W u i) ^ 2) ≤
        ∑ i, (Ops.linear (1 / Real.sqrt n) W u i) ^ 2 := by
      apply Finset.sum_le_sum
      intro i _
      simp only [Ops.relu_real]
      rcases le_total 0 (Ops.linear (1 / Real.sqrt n) W u i) with hi | hi
      · rw [max_eq_left hi]
      · rw [max_eq_right hi]
        simpa only [zero_pow, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true] using
          (sq_nonneg (Ops.linear (1 / Real.sqrt n) W u i))
    rw [hlin] at hsum
    have hraw := DepthRay.sum_sq_eq hn (mv (fun i j => W i j / Real.sqrt n) u)
    have hm := mul_le_mul_of_nonneg_left hW (Nat.cast_nonneg n : (0 : ℝ) ≤ n)
    change 16 * Stab.ms (mv (fun i j => W i j / Real.sqrt n) u) ≤ Stab.ms u at hW
    change (∑ i, Ops.relu (Ops.linear (1 / Real.sqrt n) W u i) ^ 2) ≤ (n : ℝ) * Stab.ms u / 16
    rw [hlin]
    nlinarith [hsum, hm, hraw]
  let k : Fin (2 * L) := ⟨0, by omega⟩
  have hset : {W : Idx (2 * L) n → ℝ | 16 * Stab.ms (mv (gaussA W 0) u) ≤ Stab.ms u} =
      (fun W => blk W k) ⁻¹' E := by
    ext W
    have hg : gaussA W 0 = fun i j => blk W k i j / Real.sqrt n := by
      funext i j
      simp [gaussA, DepthRay.wOf, k, blk, show 0 < 2 * L by omega]
    change (16 * Stab.ms (mv (gaussA W 0) u) ≤ Stab.ms u) ↔ _
    rw [hg]
    rfl
  rw [hset]
  have hm : Measurable fun W : Idx (2 * L) n → ℝ => blk W k := by
    unfold blk
    fun_prop
  refine (Measure.le_map_apply hm.aemeasurable E).trans ?_
  rw [DepthRay.law_blk]
  exact hlower

lemma firstLazyRatio_on_forward {c a H : ℝ}
    (χ : (Idx (2 * L) n → ℝ) → ℝ) (u v : Vec n) {W : Idx (2 * L) n → ℝ}
    (hχ : |χ W| ≤ H) (hforward : Stab.ms u ≤ 16 * Stab.ms (mv (gaussA W 0) u)) :
    firstLazyRatio c a χ u v W ≤ 16 * |a| * H *
      |corr (gaussA W 0) (gaussB W 0) u (downstream c L (gaussA W) (gaussB W) v 0)| := by
  have h := localLazyRatio_le_corr_total a (χ W) 16 (gaussA W 0) (gaussB W 0) u
    (downstream c L (gaussA W) (gaussB W) v 0) (by norm_num) hforward
  change firstLazyRatio c a χ u v W ≤ _ at h
  rw [abs_mul] at h
  refine h.trans ?_
  have hmul := mul_le_mul_of_nonneg_left hχ (show 0 ≤ 16 * |a| *
    |corr (gaussA W 0) (gaussB W 0) u (downstream c L (gaussA W) (gaussB W) v 0)| by positivity)
  nlinarith only [hmul]

/-- An untruncated Gaussian-network bound for the actual first-block output ratio.
    The depth budget holds for every alpha ≥ 1/2; no operator event or gradient-rate assumption is used. -/
theorem probability_firstLazyRatio_le {c c0 a H ε : ℝ} (hn : 0 < n) (hL : 0 < L)
    (hc : c ^ 2 * L ≤ c0 ^ 2) (hH : 0 ≤ H) (hε : 0 < ε)
    (χ : (Idx (2 * L) n → ℝ) → ℝ) (u v : Vec n)
    (hu0 : 0 < Stab.ms u) (hχ : ∀ W, |χ W| ≤ H) :
    matsLaw (2 * L) n {W | ε ≤ firstLazyRatio c a χ u v W}
      ≤ ENNReal.ofReal (Real.exp (-(n : ℝ) / 8))
        + ENNReal.ofReal (16 * |a| * H / ε *
          Real.sqrt (Stab.ms u * Stab.ms v * Real.exp (c0 ^ 2) / n)) := by
  let S : (Idx (2 * L) n → ℝ) → ℝ := fun W => corr (gaussA W 0) (gaussB W 0) u
    (downstream c L (gaussA W) (gaussB W) v 0)
  let F : (Idx (2 * L) n → ℝ) → ℝ := fun W => 16 * |a| * H * |S W|
  have hSI : MemLp S 2 (matsLaw (2 * L) n) := gauss_corr_memLp c u v 0
  have hSint : (∫ W, |S W| ∂matsLaw (2 * L) n) ≤
      Real.sqrt (Stab.ms u * Stab.ms v * Real.exp (c0 ^ 2) / n) := gauss_corr_abs_le hn hc u v hL
  have hFI : Integrable F (matsLaw (2 * L) n) := (hSI.integrable (by norm_num)).abs.const_mul _
  have hF0 : ∀ W, 0 ≤ F W := fun W => by dsimp only [F]; positivity
  have hFint : (∫ W, F W ∂matsLaw (2 * L) n) ≤ 16 * |a| * H *
      Real.sqrt (Stab.ms u * Stab.ms v * Real.exp (c0 ^ 2) / n) := by
    rw [show F = fun W => 16 * |a| * H * |S W| from rfl, integral_const_mul]
    exact mul_le_mul_of_nonneg_left hSint (by positivity)
  have hmk := mul_meas_ge_le_integral_of_nonneg (μ := matsLaw (2 * L) n) (f := F)
    (Filter.Eventually.of_forall hF0) hFI ε
  have hreal : (matsLaw (2 * L) n).real {W | ε ≤ F W} ≤ 16 * |a| * H / ε *
      Real.sqrt (Stab.ms u * Stab.ms v * Real.exp (c0 ^ 2) / n) := by
    apply (mul_le_mul_iff_right₀ hε).mp
    refine (hmk.trans hFint).trans_eq ?_
    field_simp
  have hprob : matsLaw (2 * L) n {W | ε ≤ F W} ≤ ENNReal.ofReal (16 * |a| * H / ε *
      Real.sqrt (Stab.ms u * Stab.ms v * Real.exp (c0 ^ 2) / n)) := by
    rw [← ofReal_measureReal]
    exact ENNReal.ofReal_le_ofReal hreal
  have hsub : {W | ε ≤ firstLazyRatio c a χ u v W} ⊆
      {W | 16 * Stab.ms (mv (gaussA W 0) u) ≤ Stab.ms u} ∪ {W | ε ≤ F W} := by
    intro W hW
    by_cases hf : 16 * Stab.ms (mv (gaussA W 0) u) ≤ Stab.ms u
    · exact Or.inl hf
    · exact Or.inr (hW.trans (firstLazyRatio_on_forward χ u v (hχ W) (not_le.mp hf).le))
  exact (measure_mono hsub).trans ((measure_union_le _ _).trans
    (add_le_add (first_forward_lowerTail hn hL u hu0) hprob))

/-- The Gaussian ratio describes a genuine Taylor denominator with high probability, rather than `0 / 0`. -/
theorem probability_firstDerivative_zero_le {c a anet t : ℝ} (hn : 0 < n) (hL : 0 < L)
    (hc : c ≠ 0) (ha : a ≠ 0) (hnet : 0 < anet) (hnet2 : 2 * anet < 1) (ht : 0 ≤ t)
    (hsmall : |c| * (t / (1 - 2 * anet)) ^ 2 < 1)
    (χ : (Idx (2 * L) n → ℝ) → ℝ) (u v : Vec n) (hu : 0 < Stab.ms u) (hv : 0 < nrm v) :
    matsLaw (2 * L) n {W | firstDerivative c a χ u v W = 0}
      ≤ ENNReal.ofReal (2 * (L : ℝ) * ((1 + 2 / anet) ^ 2 * Real.exp (-(t ^ 2 / 2))) ^ n)
        + ENNReal.ofReal (Real.exp (-(n : ℝ) / 8)) + matsLaw (2 * L) n {W | χ W = 0} := by
  let R := t / (1 - 2 * anet)
  have hR : 0 ≤ R := div_nonneg ht (by linarith)
  have hsub : {W | firstDerivative c a χ u v W = 0} ⊆
      ({W | ¬ ∀ k, Stab.OpNormLe (fun i j => DepthRay.wOf W k i j / Real.sqrt n) R} ∪
        {W | 16 * Stab.ms (mv (gaussA W 0) u) ≤ Stab.ms u}) ∪ {W | χ W = 0} := by
    intro W hzero
    by_cases hχ : χ W = 0
    · exact Or.inr hχ
    apply Or.inl
    by_cases he : ∀ k, Stab.OpNormLe (fun i j => DepthRay.wOf W k i j / Real.sqrt n) R
    · by_cases hf : 16 * Stab.ms (mv (gaussA W 0) u) ≤ Stab.ms u
      · exact Or.inr hf
      · exact False.elim ((firstDerivative_ne_zero_on_event hR hc ha hsmall χ u v hu hv
          hχ he (not_le.mp hf).le) hzero)
    · exact Or.inl he
  refine (measure_mono hsub).trans ((measure_union_le _ _).trans (add_le_add ?_ le_rfl))
  refine (measure_union_le _ _).trans (add_le_add ?_ (first_forward_lowerTail hn hL u hu))
  simpa only [Nat.cast_mul, Nat.cast_ofNat] using DepthRay.event_compl_le (2 * L) n hnet hnet2 ht

/-- A nonzero actual derivative also certifies the finite parameter map's nonlinearity required by CompleteP. -/
theorem firstDerivative_ne_zero_implies_nonaffine (hn : 0 < n) (hL : 0 < L) (c a : ℝ)
    (χ : (Idx (2 * L) n → ℝ) → ℝ) (u v : Vec n) (W : Idx (2 * L) n → ℝ)
    (hu : 0 < Stab.ms u) (hder : firstDerivative c a χ u v W ≠ 0) :
    let d := downstream c L (gaussA W) (gaussB W) v 0
    ¬ ∃ p q : ℝ, ∀ t : ℝ,
      netOut c L (vary (gaussA W) 0 (rank 1 u u) t)
        (vary (gaussB W) 0 (rank 1 d u) t) u v = p + t * q := by
  have hc : c ≠ 0 := by
    intro hz
    apply hder
    simp [firstDerivative, hz]
  let d := downstream c L (gaussA W) (gaussB W) v 0
  have hd : Stab.ms d ≠ 0 := by
    intro hz
    have hd0 : d = fun _ => 0 := by
      funext i
      have hb := DepthRay.abs_le_of_ms hn (v := d) (Y := 0) (le_of_eq hz) i
      simpa using hb
    apply hder
    change c * localSlope a (χ W) (gaussA W 0) (gaussB W 0) u d = 0
    rw [hd0]
    simp [localSlope, ip]
  exact netOut_pair_nonaffine c L (gaussA W) (gaussB W) u v hL hc hu
    (lt_of_le_of_ne (ms_nonneg' d) (Ne.symm hd))

end TensorEngine.BlockDepthTwo

#print axioms TensorEngine.BlockDepthTwo.probability_firstLazyRatio_le
#print axioms TensorEngine.BlockDepthTwo.firstDerivative_ne_zero_on_event
#print axioms TensorEngine.BlockDepthTwo.probability_firstDerivative_zero_le
#print axioms TensorEngine.BlockDepthTwo.firstDerivative_ne_zero_implies_nonaffine
