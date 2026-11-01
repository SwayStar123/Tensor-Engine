/- Joint-width/depth probability control of the finite SGD block-product remainder. -/
import TensorEngine.Proofs.BlockDepthTwo.Moment
import TensorEngine.Proofs.BlockDepthTwo.Gradient
import TensorEngine.Proofs.DepthRay.OneStepJoint

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.BlockDepthTwo

open Programs Programs.ResNet

variable {n L : ℕ}

def signalBound (c0 R K : ℝ) : ℝ := Real.exp (c0 * R ^ 2) * K

def gapConstant (c0 a H R K : ℝ) : ℝ :=
  K ^ 2 * c0 * a ^ 2 * H ^ 2 * (signalBound c0 R K) ^ 2 *
    Real.exp (2 * c0 * (R + |a| * H * R * (signalBound c0 R K) ^ 2) ^ 2)

def outputGap (c a : ℝ) (χ : (Idx (2 * L) n → ℝ) → ℝ) (u v : Vec n)
    (W : Idx (2 * L) n → ℝ) : ℝ :=
  |dot v (trained c a (χ W) L (gaussA W) (gaussB W) u v L)
    - dot v (tangent c a (χ W) L (gaussA W) (gaussB W) u v L)|

lemma trunc_eq_on_event {R : ℝ} {W : Idx (2 * L) n → ℝ}
    (hW : ∀ k, Stab.OpNormLe (fun i j => DepthRay.wOf W k i j / Real.sqrt n) R) :
    truncA R W = gaussA W ∧ truncB R W = gaussB W := by
  constructor <;> funext l i j
  · unfold truncA gaussA
    rw [DepthRay.tW_empty_eq hW]
  · unfold truncB gaussB
    rw [DepthRay.tW_empty_eq hW]

lemma depth_factor (hL : 0 < L) {c0 : ℝ} (hc0 : 0 ≤ c0) :
    |c0 / (L : ℝ)| * L = c0 := by
  rw [abs_of_nonneg (div_nonneg hc0 (Nat.cast_nonneg _))]
  exact div_mul_cancel₀ c0 (Nat.cast_ne_zero.mpr hL.ne')

/-- On the all-operator-norm event, the executed finite-step gap is bounded by local contractions. -/
lemma outputGap_on_event {c0 a H R K : ℝ} (hn : 0 < n) (hL : 0 < L)
    (hc0 : 0 ≤ c0) (hR : 0 ≤ R) (hK : 0 ≤ K) (hH : 0 ≤ H)
    (χ : (Idx (2 * L) n → ℝ) → ℝ) (u v : Vec n) (hu : nrm u ≤ K) (hv : nrm v ≤ K)
    {W : Idx (2 * L) n → ℝ} (hχ : |χ W| ≤ H)
    (hW : ∀ k, Stab.OpNormLe (fun i j => DepthRay.wOf W k i j / Real.sqrt n) R) :
    outputGap (c0 / L) a χ u v W ≤ gapConstant c0 a H R K / L *
      ∑ l ∈ range L, |localCorr R (c0 / L) u v W l| := by
  have hA : ∀ l < L, Stab.OpNormLe (gaussA W l) R := fun l _ => hW (2 * l)
  have hB : ∀ l < L, Stab.OpNormLe (gaussB W l) R := fun l _ => hW (2 * l + 1)
  have ht := trunc_eq_on_event hW
  have hcorr : ∀ l, localCorr R (c0 / L) u v W l =
      corr (gaussA W l) (gaussB W l) (netX (c0 / L) (gaussA W) (gaussB W) u l)
        (downstream (c0 / L) L (gaussA W) (gaussB W) v l) := by
    intro l
    simp only [localCorr, ht.1, ht.2]
  have hfactor := depth_factor hL hc0
  have hexp : |c0 / (L : ℝ)| * R ^ 2 * L = c0 * R ^ 2 := by nlinarith [hfactor]
  have h := trained_tangent_output_bound (c := c0 / L) (a := a) (χ := χ W) hn hR hK
    (gaussA W) (gaussB W) u v v L hA hB hu hv
  dsimp only at h
  rw [hexp] at h
  simp only [← hcorr] at h
  change outputGap (c0 / L) a χ u v W ≤ _ at h
  refine h.trans ?_
  have hχ2 : (χ W) ^ 2 ≤ H ^ 2 := by
    simpa only [sq_abs] using (sq_le_sq₀ (abs_nonneg (χ W)) hH).mpr hχ
  have hach : |a * χ W| ≤ |a| * H := by rw [abs_mul]; gcongr
  have hD : 0 ≤ signalBound c0 R K := by unfold signalBound; positivity
  have hexp' : |c0 / (L : ℝ)| *
      (R + |a * χ W| * R * (signalBound c0 R K) ^ 2) ^ 2 * L
      ≤ c0 * (R + |a| * H * R * (signalBound c0 R K) ^ 2) ^ 2 := by
    calc _ = (|c0 / (L : ℝ)| * L) *
        (R + |a * χ W| * R * (signalBound c0 R K) ^ 2) ^ 2 := by ring
      _ ≤ _ := by rw [hfactor]; gcongr
  have hsum : 0 ≤ ∑ l ∈ range L, |localCorr R (c0 / L) u v W l| :=
    sum_nonneg fun l _ => abs_nonneg _
  calc nrm v * (Real.exp (2 * (|c0 / (L : ℝ)| *
        (R + |a * χ W| * R * (Real.exp (c0 * R ^ 2) * K) ^ 2) ^ 2 * L)) *
        nrm u * |c0 / (L : ℝ)| * (a ^ 2 * (χ W) ^ 2 * (Real.exp (c0 * R ^ 2) * K) ^ 2) *
        ∑ l ∈ range L, |localCorr R (c0 / L) u v W l|)
      ≤ K * (Real.exp (2 * c0 * (R + |a| * H * R * (signalBound c0 R K) ^ 2) ^ 2) *
        K * |c0 / (L : ℝ)| * (a ^ 2 * H ^ 2 * (signalBound c0 R K) ^ 2) *
        ∑ l ∈ range L, |localCorr R (c0 / L) u v W l|) := by
          change nrm v * (Real.exp (2 * (|c0 / (L : ℝ)| *
            (R + |a * χ W| * R * (signalBound c0 R K) ^ 2) ^ 2 * L)) *
            nrm u * |c0 / (L : ℝ)| * (a ^ 2 * (χ W) ^ 2 * (signalBound c0 R K) ^ 2) * _) ≤ _
          have hu0 := nrm_nonneg u
          have hv0 := nrm_nonneg v
          have hE : Real.exp (2 * (|c0 / (L : ℝ)| *
              (R + |a * χ W| * R * (signalBound c0 R K) ^ 2) ^ 2 * L)) ≤
              Real.exp (2 * c0 * (R + |a| * H * R * (signalBound c0 R K) ^ 2) ^ 2) := by
            apply Real.exp_le_exp.mpr
            nlinarith [hexp']
          exact mul_le_mul hv
            (mul_le_mul_of_nonneg_right
              (mul_le_mul
                (mul_le_mul_of_nonneg_right
                  (mul_le_mul hE hu hu0 (Real.exp_pos _).le) (abs_nonneg _))
                (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hχ2 (sq_nonneg a)) (sq_nonneg _))
                (by positivity) (by positivity)) hsum)
            (by positivity) hK
    _ = _ := by
      rw [abs_of_nonneg (div_nonneg hc0 (Nat.cast_nonneg _))]
      unfold gapConstant
      ring

/-- A finite Gaussian-network tail bound; no output-limit or gradient-independence premise is used. -/
theorem probability_gap_le {c0 a H K anet t ε : ℝ} (hn : 0 < n) (hL : 0 < L)
    (hc0 : 0 ≤ c0) (hK : 0 ≤ K) (hH : 0 ≤ H)
    (hnet : 0 < anet) (hnet2 : 2 * anet < 1) (ht : 0 ≤ t) (hε : 0 < ε)
    (χ : (Idx (2 * L) n → ℝ) → ℝ) (u v : Vec n) (hu : nrm u ≤ K) (hv : nrm v ≤ K)
    (hχ : ∀ W, |χ W| ≤ H) :
    let R := t / (1 - 2 * anet)
    matsLaw (2 * L) n {W | ε ≤ outputGap (c0 / L) a χ u v W}
      ≤ ENNReal.ofReal (2 * (L : ℝ) * ((1 + 2 / anet) ^ 2 * Real.exp (-(t ^ 2 / 2))) ^ n)
        + ENNReal.ofReal (gapConstant c0 a H R K / ε *
          Real.sqrt ((signalBound c0 R K) ^ 2 * (signalBound c0 R K) ^ 2 / n)) := by
  dsimp only
  set R := t / (1 - 2 * anet)
  set C := gapConstant c0 a H R K
  set D := signalBound c0 R K
  set S : (Idx (2 * L) n → ℝ) → ℝ := fun W =>
    ∑ l ∈ range L, |localCorr R (c0 / L) u v W l|
  set F : (Idx (2 * L) n → ℝ) → ℝ := fun W => C / L * S W
  have hR : 0 ≤ R := div_nonneg ht (by linarith)
  have hC : 0 ≤ C := by unfold C gapConstant; positivity
  have hLr : (0 : ℝ) < L := Nat.cast_pos.mpr hL
  have hfactor : |c0 / (L : ℝ)| * L ≤ c0 := (depth_factor hL hc0).le
  have hlocal := fun l (hl : l < L) => localCorr_bound hn hR hfactor u v hu hv hl
  have hSI : Integrable S (matsLaw (2 * L) n) :=
    integrable_finsetSum _ fun l hl => ((hlocal l (mem_range.mp hl)).1.integrable (by norm_num)).abs
  have hFI : Integrable F (matsLaw (2 * L) n) := hSI.const_mul _
  have hS0 : ∀ W, 0 ≤ S W := fun W => sum_nonneg fun l _ => abs_nonneg _
  have hF0 : ∀ W, 0 ≤ F W := fun W => mul_nonneg (div_nonneg hC hLr.le) (hS0 W)
  have hSint : (∫ W, S W ∂matsLaw (2 * L) n) ≤ L * Real.sqrt (D ^ 2 * D ^ 2 / n) := by
    rw [show S = fun W => ∑ l ∈ range L, |localCorr R (c0 / L) u v W l| from rfl]
    rw [integral_finsetSum _ fun l hl => ((hlocal l (mem_range.mp hl)).1.integrable (by norm_num)).abs]
    calc (∑ l ∈ range L, ∫ W, |localCorr R (c0 / L) u v W l| ∂matsLaw (2 * L) n)
        ≤ ∑ _l ∈ range L, Real.sqrt (D ^ 2 * D ^ 2 / n) :=
          sum_le_sum fun l hl => (hlocal l (mem_range.mp hl)).2
      _ = _ := by simp
  have hFint : (∫ W, F W ∂matsLaw (2 * L) n) ≤ C * Real.sqrt (D ^ 2 * D ^ 2 / n) := by
    rw [show F = fun W => C / L * S W from rfl, integral_const_mul]
    refine (mul_le_mul_of_nonneg_left hSint (div_nonneg hC hLr.le)).trans_eq ?_
    field_simp
  have hmk := mul_meas_ge_le_integral_of_nonneg (μ := matsLaw (2 * L) n) (f := F)
    (Filter.Eventually.of_forall hF0) hFI ε
  have hreal : (matsLaw (2 * L) n).real {W | ε ≤ F W} ≤ C / ε * Real.sqrt (D ^ 2 * D ^ 2 / n) := by
    apply (mul_le_mul_iff_right₀ hε).mp
    calc ε * (matsLaw (2 * L) n).real {W | ε ≤ F W}
        ≤ C * Real.sqrt (D ^ 2 * D ^ 2 / n) := hmk.trans hFint
      _ = ε * (C / ε * Real.sqrt (D ^ 2 * D ^ 2 / n)) := by field_simp
  have hprob : matsLaw (2 * L) n {W | ε ≤ F W} ≤
      ENNReal.ofReal (C / ε * Real.sqrt (D ^ 2 * D ^ 2 / n)) := by
    rw [← ofReal_measureReal]
    exact ENNReal.ofReal_le_ofReal hreal
  have hsub : {W | ε ≤ outputGap (c0 / L) a χ u v W} ⊆
      {W | ¬ ∀ k, Stab.OpNormLe (fun i j => DepthRay.wOf W k i j / Real.sqrt n) R}
        ∪ {W | ε ≤ F W} := by
    intro W hW
    by_cases he : ∀ k, Stab.OpNormLe (fun i j => DepthRay.wOf W k i j / Real.sqrt n) R
    · exact Or.inr (hW.trans (outputGap_on_event hn hL hc0 hR hK hH χ u v hu hv (hχ W) he))
    · exact Or.inl he
  refine (measure_mono hsub).trans ((measure_union_le _ _).trans (add_le_add ?_ hprob))
  simpa only [Nat.cast_mul, Nat.cast_ofNat] using DepthRay.event_compl_le (2 * L) n hnet hnet2 ht

/-- Finite coordinate-gradient SGD at the α = 1 normalized learning rate η L. -/
def lossSGDGap (c0 η : ℝ) (ℓ : ℝ → ℝ) (u v : Vec n) (W : Idx (2 * L) n → ℝ) : ℝ :=
  |dot v (actualSGD (c0 / L) (η * L) L ℓ (gaussA W) (gaussB W) u v)
    - dot v (tangent (c0 / L) (η * c0)
      (deriv ℓ (netOut (c0 / L) L (gaussA W) (gaussB W) u v))
      L (gaussA W) (gaussB W) u v L)|

lemma lossSGDGap_eq_outputGap (hL : 0 < L) (c0 η : ℝ) (ℓ : ℝ → ℝ) (u v : Vec n)
    (W : Idx (2 * L) n → ℝ)
    (hℓ : DifferentiableAt ℝ ℓ (netOut (c0 / L) L (gaussA W) (gaussB W) u v)) :
    lossSGDGap c0 η ℓ u v W = outputGap (c0 / L) (η * c0)
      (fun W => deriv ℓ (netOut (c0 / L) L (gaussA W) (gaussB W) u v)) u v W := by
  have hrate : η * (L : ℝ) * (c0 / L) = η * c0 := by field_simp
  unfold lossSGDGap outputGap
  rw [actualSGD_eq_trained _ _ _ _ _ _ _ _ hℓ, hrate]

/-- The Gaussian tail estimate for SGD defined by derivatives, with a general differentiable loss. -/
theorem actualSGD_probability_le {c0 η H K anet t ε : ℝ} (hn : 0 < n) (hL : 0 < L)
    (hc0 : 0 ≤ c0) (hK : 0 ≤ K) (hH : 0 ≤ H)
    (hnet : 0 < anet) (hnet2 : 2 * anet < 1) (ht : 0 ≤ t) (hε : 0 < ε)
    (ℓ : ℝ → ℝ) (hℓ : Differentiable ℝ ℓ) (hderiv : ∀ f, |deriv ℓ f| ≤ H)
    (u v : Vec n) (hu : nrm u ≤ K) (hv : nrm v ≤ K) :
    let R := t / (1 - 2 * anet)
    matsLaw (2 * L) n {W | ε ≤ lossSGDGap c0 η ℓ u v W}
      ≤ ENNReal.ofReal (2 * (L : ℝ) * ((1 + 2 / anet) ^ 2 * Real.exp (-(t ^ 2 / 2))) ^ n)
        + ENNReal.ofReal (gapConstant c0 (η * c0) H R K / ε *
          Real.sqrt ((signalBound c0 R K) ^ 2 * (signalBound c0 R K) ^ 2 / n)) := by
  have he : ∀ W, lossSGDGap c0 η ℓ u v W = outputGap (c0 / L) (η * c0)
      (fun W => deriv ℓ (netOut (c0 / L) L (gaussA W) (gaussB W) u v)) u v W :=
    fun W => lossSGDGap_eq_outputGap hL c0 η ℓ u v W (hℓ _)
  simp only [he]
  exact probability_gap_le hn hL hc0 hK hH hnet hnet2 ht hε _ u v hu hv (fun W => hderiv _)

#print axioms probability_gap_le
#print axioms actualSGD_probability_le

end TensorEngine.BlockDepthTwo
