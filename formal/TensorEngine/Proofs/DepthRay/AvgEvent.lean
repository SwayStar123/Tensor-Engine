/- The depth-averaged operator-norm event for L independent Gaussian blocks. -/
import TensorEngine.Proofs.Programs.Gauss
import TensorEngine.Proofs.Programs.Stability.OpNorm

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.DepthRay

open TensorEngine.Programs TensorEngine.Programs.Stab

/-- The Frobenius norm bounds the operator norm. -/
lemma opNormLe_frobenius {n : ℕ} (A : Fin n → Fin n → ℝ) :
    OpNormLe A (Real.sqrt (∑ i, ∑ j, A i j ^ 2)) := by
  intro y
  rw [Real.sq_sqrt (sum_nonneg fun i _ => sum_nonneg fun j _ => sq_nonneg _), Finset.sum_mul]
  refine Finset.sum_le_sum fun i _ => ?_
  exact Finset.sum_mul_sq_le_sq_mul_sq _ _ _

/-- The mean square of the entries of block w: Σ_ij blk² / n. -/
def fsq {L n : ℕ} (Ws : Idx L n → ℝ) (w : Fin L) : ℝ := (∑ i, ∑ j, blk Ws w i j ^ 2) / n

lemma fsq_nonneg {L n : ℕ} (Ws : Idx L n → ℝ) (w : Fin L) : 0 ≤ fsq Ws w := by
  unfold fsq
  positivity

lemma opNormLe_fsq {L n : ℕ} (Ws : Idx L n → ℝ) (w : Fin L) :
    OpNormLe (fun i j => blk Ws w i j / Real.sqrt n) (Real.sqrt (fsq Ws w)) := by
  have h := opNormLe_frobenius (fun i j => blk Ws w i j / Real.sqrt n)
  have e : ∑ i, ∑ j, (blk Ws w i j / Real.sqrt n) ^ 2 = fsq Ws w := by
    unfold fsq
    simp only [div_pow, Real.sq_sqrt (Nat.cast_nonneg n), ← Finset.sum_div]
  rwa [e] at h

lemma map_coord' {L n : ℕ} (a : Idx L n) :
    (matsLaw L n).map (fun x : Idx L n → ℝ => x a) = gaussianReal 0 1 := map_coord a

lemma memLp_coord' {L n : ℕ} (a : Idx L n) : MemLp (fun x : Idx L n → ℝ => x a) 2 (matsLaw L n) :=
  memLp_coord a

lemma integral_mats_coord_sq {L n : ℕ} (a : Idx L n) : ∫ Ws : Idx L n → ℝ, Ws a ^ 2 ∂(matsLaw L n) = 1 := by
  have h := variance_eq_integral (μ := gaussianReal 0 1) (X := fun x : ℝ => x) measurable_id.aemeasurable
  rw [variance_fun_id_gaussianReal, integral_id_gaussianReal] at h
  have h2 : ∫ z, z ^ 2 ∂gaussianReal 0 1 = 1 := by simpa using h.symm
  rw [← h2, ← map_coord' a, integral_map (measurable_pi_apply a).aemeasurable (by fun_prop)]

lemma integrable_fsq {L n : ℕ} (w : Fin L) : Integrable (fun Ws : Idx L n → ℝ => fsq Ws w) (matsLaw L n) := by
  unfold fsq blk
  refine Integrable.div_const (integrable_finsetSum _ fun i _ => integrable_finsetSum _ fun j _ => ?_) _
  exact (memLp_coord' (w, i, j)).integrable_sq

lemma integral_fsq {L n : ℕ} (hn : 0 < n) (w : Fin L) :
    ∫ Ws : Idx L n → ℝ, fsq Ws w ∂(matsLaw L n) = n := by
  unfold fsq blk
  rw [integral_div, integral_finsetSum _ fun i _ => integrable_finsetSum _ fun j _ =>
    (memLp_coord' (w, i, j)).integrable_sq]
  simp only [integral_finsetSum _ fun j _ => (memLp_coord' _).integrable_sq, integral_mats_coord_sq]
  have : (n : ℝ) ≠ 0 := by positivity
  simp

lemma measurable_fsq {L n : ℕ} (w : Fin L) : Measurable (fun Ws : Idx L n → ℝ => fsq Ws w) := by
  unfold fsq blk
  fun_prop

/-- The bad set of block w (operator norm of blk/√n above 8) is closed, hence measurable. -/
lemma measurableSet_bad {L n : ℕ} (w : Fin L) :
    MeasurableSet {Ws : Idx L n → ℝ | ¬ OpNormLe (fun i j => blk Ws w i j / Real.sqrt n) 8} := by
  have e : {Ws : Idx L n → ℝ | ¬ OpNormLe (fun i j => blk Ws w i j / Real.sqrt n) 8}
      = (⋂ y : Fin n → ℝ, {Ws : Idx L n → ℝ |
          ∑ i, (∑ j, blk Ws w i j / Real.sqrt n * y j) ^ 2 ≤ 8 ^ 2 * ∑ j, y j ^ 2})ᶜ := by
    ext Ws
    simp [OpNormLe]
  rw [e]
  refine (isClosed_iInter fun y => isClosed_le ?_ continuous_const).measurableSet.compl
  unfold blk
  fun_prop

/-- The part of the Frobenius norm of block w on the bad set. -/
def badF {L n : ℕ} (w : Fin L) (Ws : Idx L n → ℝ) : ℝ :=
  {Ws : Idx L n → ℝ | ¬ OpNormLe (fun i j => blk Ws w i j / Real.sqrt n) 8}.indicator
    (fun Ws => Real.sqrt (fsq Ws w)) Ws

lemma badF_nonneg {L n : ℕ} (w : Fin L) (Ws : Idx L n → ℝ) : 0 ≤ badF w Ws :=
  Set.indicator_nonneg (fun _ _ => Real.sqrt_nonneg _) Ws

lemma measurable_badF {L n : ℕ} (w : Fin L) : Measurable (badF (n := n) (L := L) w) :=
  (measurable_fsq w).sqrt.indicator (measurableSet_bad w)

/-- E[F 1_bad] ≤ √n √q for q ≥ P(bad) > 0: AM-GM, E F² = n. -/
lemma integral_badF_le {L n : ℕ} (hn : 0 < n) (w : Fin L) {q : ℝ} (hq : 0 < q)
    (hp : (matsLaw L n).real {Ws | ¬ OpNormLe (fun i j => blk Ws w i j / Real.sqrt n) 8} ≤ q) :
    ∫ Ws, badF w Ws ∂(matsLaw L n) ≤ Real.sqrt n * Real.sqrt q := by
  set B := {Ws : Idx L n → ℝ | ¬ OpNormLe (fun i j => blk Ws w i j / Real.sqrt n) 8} with hB
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  set lam := Real.sqrt (q / n) with hlam
  have hlam0 : 0 < lam := Real.sqrt_pos.2 (by positivity)
  have hlam2 : lam ^ 2 = q / n := Real.sq_sqrt (by positivity)
  set g : (Idx L n → ℝ) → ℝ := fun Ws => (lam * fsq Ws w + B.indicator (fun _ => (1 : ℝ)) Ws / lam) / 2 with hg
  have hgint : Integrable g (matsLaw L n) := by
    refine Integrable.div_const (Integrable.add ((integrable_fsq w).const_mul lam) ?_) _
    exact (integrable_const (1 : ℝ)).indicator (measurableSet_bad w) |>.div_const _
  have hle : badF w ≤ g := by
    intro Ws
    simp only [hg, badF]
    by_cases hW : Ws ∈ B
    · rw [Set.indicator_of_mem hW, Set.indicator_of_mem hW]
      have hF := Real.sq_sqrt (fsq_nonneg Ws w)
      set F := Real.sqrt (fsq Ws w)
      have : 2 * F ≤ lam * fsq Ws w + 1 / lam := by
        rw [← hF, ← sub_nonneg]
        have : lam * F ^ 2 + 1 / lam - 2 * F = (lam * F - 1) ^ 2 / lam := by
          field_simp
          ring
        rw [this]
        positivity
      linarith
    · rw [Set.indicator_of_notMem hW, Set.indicator_of_notMem hW]
      have := fsq_nonneg Ws w
      positivity
  have hint : ∫ Ws, g Ws ∂(matsLaw L n) = (lam * n + (matsLaw L n).real B / lam) / 2 := by
    simp only [hg]
    rw [integral_div, integral_add ((integrable_fsq w).const_mul lam)
      ((integrable_const (1 : ℝ)).indicator (measurableSet_bad w) |>.div_const _), integral_const_mul, integral_fsq hn,
      integral_div, integral_indicator_const _ (measurableSet_bad w)]
    simp [hB]
  calc ∫ Ws, badF w Ws ∂(matsLaw L n) ≤ ∫ Ws, g Ws ∂(matsLaw L n) :=
        integral_mono_of_nonneg (Filter.Eventually.of_forall (badF_nonneg w)) hgint (Filter.Eventually.of_forall hle)
    _ = (lam * n + (matsLaw L n).real B / lam) / 2 := hint
    _ ≤ (lam * n + q / lam) / 2 := by gcongr
    _ = n * lam := by
        have : q = n * lam ^ 2 := by rw [hlam2]; field_simp
        rw [this]
        field_simp
        ring
    _ = Real.sqrt n * Real.sqrt q := by
        have : q = n * lam ^ 2 := by rw [hlam2]; field_simp
        rw [this, Real.sqrt_mul hn'.le, Real.sqrt_sq hlam0.le]
        rw [← mul_assoc, Real.mul_self_sqrt hn'.le]

lemma integrable_badF {L n : ℕ} (w : Fin L) : Integrable (badF (n := n) (L := L) w) (matsLaw L n) := by
  refine Integrable.mono' ((integrable_fsq w).add (integrable_const (1 : ℝ))) (measurable_badF w).aestronglyMeasurable
    (Filter.Eventually.of_forall fun Ws => ?_)
  rw [Real.norm_of_nonneg (badF_nonneg w Ws)]
  have h0 := fsq_nonneg Ws w
  have hF := Real.sq_sqrt h0
  set F := Real.sqrt (fsq Ws w)
  have : F ≤ fsq Ws w + 1 := by nlinarith [sq_nonneg (F - 1)]
  by_cases hW : Ws ∈ {Ws : Idx L n → ℝ | ¬ OpNormLe (fun i j => blk Ws w i j / Real.sqrt n) 8}
  · simpa [badF, hW] using this
  · simp only [badF, Set.indicator_of_notMem hW, Pi.add_apply]
    linarith

/-- **The depth-averaged operator-norm event.** With probability ≥ 1 − √n √((81 e^-8)^n), independently of L, block w
    has ‖blk_w/√n‖ ≤ R_w with Σ_{l<L} R_l ≤ 9 L: blocks above 8 contribute their Frobenius norm √(Σ blk²/n), whose
    first moment on the bad event is ≤ √n √P(bad) (Cauchy-Schwarz, `opNorm_bad_le`), and Markov. -/
theorem avg_opnorm_event (L n : ℕ) (hn : 0 < n) :
    matsLaw L n {Ws | ¬ ∃ R : ℕ → ℝ, (∀ l, 0 ≤ R l) ∧
        (∀ w : Fin L, OpNormLe (fun i j => blk Ws w i j / Real.sqrt n) (R w)) ∧
        ∑ l ∈ Finset.range L, R l ≤ 9 * L}
      ≤ ENNReal.ofReal (Real.sqrt n * Real.sqrt ((81 * Real.exp (-8)) ^ n)) := by
  classical
  set q := (81 * Real.exp (-8)) ^ n with hqdef
  have hq : 0 < q := by positivity
  set S : (Idx L n → ℝ) → ℝ := fun Ws => ∑ w : Fin L, badF w Ws with hS
  have hsub : {Ws : Idx L n → ℝ | ¬ ∃ R : ℕ → ℝ, (∀ l, 0 ≤ R l) ∧
        (∀ w : Fin L, OpNormLe (fun i j => blk Ws w i j / Real.sqrt n) (R w)) ∧
        ∑ l ∈ Finset.range L, R l ≤ 9 * L} ⊆ {Ws | (L : ℝ) < S Ws} := by
    intro Ws hWs
    by_contra hlt
    apply hWs
    have hlt' : ∑ w : Fin L, badF w Ws ≤ L := not_lt.1 hlt
    have hr : ∀ w : Fin L, 0 ≤ (if OpNormLe (fun i j => blk Ws w i j / Real.sqrt n) 8 then (8 : ℝ)
        else Real.sqrt (fsq Ws w)) := fun w => by
      split_ifs <;> positivity
    refine ⟨fun l => if h : l < L then (if OpNormLe (fun i j => blk Ws ⟨l, h⟩ i j / Real.sqrt n) 8 then (8 : ℝ)
        else Real.sqrt (fsq Ws ⟨l, h⟩)) else 0, fun l => ?_, fun w => ?_, ?_⟩
    · by_cases h : l < L
      · simpa [h] using hr ⟨l, h⟩
      · simp [h]
    · simp only [w.2, ↓reduceDIte, Fin.eta]
      split_ifs with h
      · exact h
      · exact opNormLe_fsq Ws w
    · rw [← Fin.sum_univ_eq_sum_range]
      simp only [Fin.is_lt, ↓reduceDIte, Fin.eta]
      calc _ ≤ ∑ w : Fin L, (8 + badF w Ws) := by
            refine Finset.sum_le_sum fun w _ => ?_
            split_ifs with h
            · linarith [badF_nonneg w Ws]
            · have : badF w Ws = Real.sqrt (fsq Ws w) := by simp [badF, h]
              linarith
        _ ≤ 9 * L := by
            rw [Finset.sum_add_distrib]
            simp
            linarith [hlt']
  rcases Nat.eq_zero_or_pos L with hL | hL
  · subst hL
    have : {Ws : Idx 0 n → ℝ | (((0 : ℕ) : ℝ)) < S Ws} = ∅ := by
      ext Ws
      simp [hS]
    exact (measure_mono_null (hsub.trans this.le) (by rw [measure_empty])).le.trans bot_le
  have hLpos : (0 : ℝ) < L := by exact_mod_cast hL
  have hpB : ∀ w : Fin L, (matsLaw L n).real {Ws | ¬ OpNormLe (fun i j => blk Ws w i j / Real.sqrt n) 8} ≤ q :=
    fun w => ENNReal.toReal_le_of_le_ofReal hq.le (opNorm_bad_le L w n)
  have hint : ∫ Ws, S Ws ∂(matsLaw L n) ≤ L * (Real.sqrt n * Real.sqrt q) := by
    rw [hS]
    simp only
    rw [integral_finsetSum _ fun w _ => integrable_badF w]
    calc ∑ w : Fin L, ∫ Ws, badF w Ws ∂(matsLaw L n) ≤ ∑ w : Fin L, Real.sqrt n * Real.sqrt q :=
          Finset.sum_le_sum fun w _ => integral_badF_le hn w hq (hpB w)
      _ = L * (Real.sqrt n * Real.sqrt q) := by simp
  have hSint : Integrable S (matsLaw L n) := integrable_finsetSum _ fun w _ => integrable_badF w
  have hmk := mul_meas_ge_le_integral_of_nonneg (μ := matsLaw L n) (f := S)
    (Filter.Eventually.of_forall fun Ws => sum_nonneg fun w _ => badF_nonneg w Ws) hSint L
  have hreal : (matsLaw L n).real {Ws | (L : ℝ) ≤ S Ws} ≤ Real.sqrt n * Real.sqrt q := by
    by_contra hcon
    rw [not_le] at hcon
    nlinarith [mul_lt_mul_of_pos_left hcon hLpos]
  calc _ ≤ matsLaw L n {Ws | (L : ℝ) ≤ S Ws} :=
        measure_mono (hsub.trans fun Ws h => show (L : ℝ) ≤ S Ws from le_of_lt h)
    _ = ENNReal.ofReal ((matsLaw L n).real {Ws | (L : ℝ) ≤ S Ws}) := (ofReal_measureReal).symm
    _ ≤ _ := ENNReal.ofReal_le_ofReal hreal

end TensorEngine.DepthRay
