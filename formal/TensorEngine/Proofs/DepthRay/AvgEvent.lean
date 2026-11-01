/- The operator-norm events for L independent Gaussian blocks: depth-averaged at any level of the net argument, and
   for all blocks at once (`event_compl_le`, a union bound). -/
import TensorEngine.Proofs.DepthRay.OpNorm
import TensorEngine.Proofs.DepthRay.StreamScale
import TensorEngine.Proofs.Programs.Stability.Net
import TensorEngine.Proofs.Programs.Stability.Reduce
import TensorEngine.Proofs.Programs.Stability.Tail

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

lemma integrable_fsq {L n : ℕ} (w : Fin L) : Integrable (fun Ws : Idx L n → ℝ => fsq Ws w) (matsLaw L n) := by
  unfold fsq blk
  refine Integrable.div_const (integrable_finsetSum _ fun i _ => integrable_finsetSum _ fun j _ => ?_) _
  exact (memLp_coord (w, i, j)).integrable_sq

lemma integral_fsq {L n : ℕ} (hn : 0 < n) (w : Fin L) :
    ∫ Ws : Idx L n → ℝ, fsq Ws w ∂(matsLaw L n) = n := by
  unfold fsq blk
  rw [← stdG_idx, integral_div, integral_finsetSum _ fun i _ => integrable_finsetSum _ fun j _ =>
    (memLp_coord (w, i, j)).integrable_sq]
  simp only [integral_finsetSum _ fun j _ => (memLp_coord _).integrable_sq, integral_coord_sq]
  have : (n : ℝ) ≠ 0 := by positivity
  simp

lemma measurable_fsq {L n : ℕ} (w : Fin L) : Measurable (fun Ws : Idx L n → ℝ => fsq Ws w) := by
  unfold fsq blk
  fun_prop

/-- The bad event at level t/(1 − 2a), from an a-net (|N| ≤ (1 + 2/a)^n, `exists_net`) and the Gaussian tail of uᵀWv
    (`bilinear_tail`): P(‖W/√n‖ > t/(1 − 2a)) ≤ ((1 + 2/a)² e^(−t²/2))^n (`opNorm_bad_le` is a = 1/4, t = 4). -/
lemma opNorm_bad_le_net (M : ℕ) (w : Fin M) (n : ℕ) {a t : ℝ} (ha : 0 < a) (ha2 : 2 * a < 1) (ht : 0 ≤ t) :
    matsLaw M n {Ws | ¬ OpNormLe (fun i j => blk Ws w i j / Real.sqrt n) (t / (1 - 2 * a))}
      ≤ ENNReal.ofReal (((1 + 2 / a) ^ 2 * Real.exp (-(t ^ 2 / 2))) ^ n) := by
  obtain ⟨N, hN1, hcov, hcard⟩ := exists_net (n := n) ha
  have hsub : {Ws : Idx M n → ℝ | ¬ OpNormLe (fun i j => blk Ws w i j / Real.sqrt n) (t / (1 - 2 * a))}
      ⊆ ⋃ p ∈ N ×ˢ N, {Ws | t * Real.sqrt n ≤ ∑ i, ∑ j, p.1 i * Ws (w, i, j) * p.2 j} := by
    intro Ws hW
    by_contra hcon
    simp only [Set.mem_iUnion, not_exists, Set.mem_ofPred_eq, not_le] at hcon
    refine hW (opNormLe_of_net (fun i j => blk Ws w i j / Real.sqrt n) ha.le ha2 ht N hN1 hcov fun u hu v hv => ?_)
    have hlt := hcon (u, v) (mem_product.2 ⟨hu, hv⟩)
    rcases Nat.eq_zero_or_pos n with hn | hn
    · subst hn
      simpa using ht
    have hs : 0 < Real.sqrt n := Real.sqrt_pos.2 (Nat.cast_pos.2 hn)
    have he : ∑ i, ∑ j, u i * (blk Ws w i j / Real.sqrt n) * v j
        = (∑ i, ∑ j, u i * Ws (w, i, j) * v j) / Real.sqrt n := by
      rw [sum_div]
      refine sum_congr rfl fun i _ => ?_
      rw [sum_div]
      refine sum_congr rfl fun j _ => ?_
      simp only [blk]
      ring
    rw [he, div_le_iff₀ hs]
    exact hlt.le
  have hnorm : ∀ x ∈ N, ∑ i, x i ^ 2 ≤ 1 := by
    intro x hx
    rw [← EuclideanSpace.real_norm_sq_eq]
    have := hN1 x hx
    have h0 := norm_nonneg x
    nlinarith
  have hexp : Real.exp (-((t * Real.sqrt n) ^ 2) / 2) = Real.exp (-(t ^ 2 / 2)) ^ n := by
    rw [← Real.exp_nat_mul, mul_pow, Real.sq_sqrt (Nat.cast_nonneg n)]
    congr 1
    ring
  calc matsLaw M n {Ws | ¬ OpNormLe (fun i j => blk Ws w i j / Real.sqrt n) (t / (1 - 2 * a))}
      ≤ matsLaw M n (⋃ p ∈ N ×ˢ N, {Ws | t * Real.sqrt n ≤ ∑ i, ∑ j, p.1 i * Ws (w, i, j) * p.2 j}) :=
        measure_mono hsub
    _ ≤ ∑ p ∈ N ×ˢ N, matsLaw M n {Ws | t * Real.sqrt n ≤ ∑ i, ∑ j, p.1 i * Ws (w, i, j) * p.2 j} :=
        measure_biUnion_finset_le _ _
    _ ≤ ∑ p ∈ N ×ˢ N, ENNReal.ofReal (Real.exp (-(t ^ 2 / 2)) ^ n) := by
        refine sum_le_sum fun p hp => ?_
        obtain ⟨hp1, hp2⟩ := mem_product.1 hp
        rw [← hexp]
        exact bilinear_tail w (fun i => p.1 i) (fun j => p.2 j)
          (by
            have := mul_le_mul (hnorm _ hp1) (hnorm _ hp2) (sum_nonneg fun _ _ => sq_nonneg _) zero_le_one
            linarith) (by positivity)
    _ = ENNReal.ofReal ((N.card : ℝ) * N.card * Real.exp (-(t ^ 2 / 2)) ^ n) := by
        rw [sum_const, card_product, nsmul_eq_mul, ENNReal.ofReal_mul (by positivity),
          ENNReal.ofReal_mul (by positivity), ENNReal.ofReal_natCast, Nat.cast_mul]
    _ ≤ ENNReal.ofReal (((1 + 2 / a) ^ 2 * Real.exp (-(t ^ 2 / 2))) ^ n) := by
        refine ENNReal.ofReal_le_ofReal ?_
        have e : ((1 + 2 / a) ^ 2 * Real.exp (-(t ^ 2 / 2))) ^ n
            = (1 + 2 / a) ^ n * (1 + 2 / a) ^ n * Real.exp (-(t ^ 2 / 2)) ^ n := by
          rw [mul_pow, ← pow_mul, mul_comm 2 n, pow_mul, pow_two ((1 + 2 / a) ^ n)]
        rw [e]
        have h0 : (0 : ℝ) ≤ N.card := Nat.cast_nonneg _
        exact mul_le_mul_of_nonneg_right (mul_le_mul hcard hcard h0 (by positivity)) (by positivity)

/-- The bad set of block w (operator norm of blk/√n above r) is measurable. -/
lemma measurableSet_bad {L n : ℕ} (r : ℝ) (w : Fin L) :
    MeasurableSet {Ws : Idx L n → ℝ | ¬ OpNormLe (fun i j => blk Ws w i j / Real.sqrt n) r} :=
  isClosed_opNormLe.measurableSet.compl.preimage (by unfold blk; fun_prop)

/-- The part of the Frobenius norm of block w on its bad set at level r. -/
def badF {L n : ℕ} (r : ℝ) (w : Fin L) (Ws : Idx L n → ℝ) : ℝ :=
  {Ws : Idx L n → ℝ | ¬ OpNormLe (fun i j => blk Ws w i j / Real.sqrt n) r}.indicator
    (fun Ws => Real.sqrt (fsq Ws w)) Ws

lemma badF_nonneg {L n : ℕ} (r : ℝ) (w : Fin L) (Ws : Idx L n → ℝ) : 0 ≤ badF r w Ws :=
  Set.indicator_nonneg (fun _ _ => Real.sqrt_nonneg _) Ws

lemma measurable_badF {L n : ℕ} (r : ℝ) (w : Fin L) : Measurable (badF (n := n) (L := L) r w) :=
  (measurable_fsq w).sqrt.indicator (measurableSet_bad r w)

/-- E[F 1_bad] ≤ √n √q for q ≥ P(bad) > 0: AM-GM, E F² = n. -/
lemma integral_badF_le {L n : ℕ} (hn : 0 < n) (r : ℝ) (w : Fin L) {q : ℝ} (hq : 0 < q)
    (hp : (matsLaw L n).real {Ws | ¬ OpNormLe (fun i j => blk Ws w i j / Real.sqrt n) r} ≤ q) :
    ∫ Ws, badF r w Ws ∂(matsLaw L n) ≤ Real.sqrt n * Real.sqrt q := by
  set B := {Ws : Idx L n → ℝ | ¬ OpNormLe (fun i j => blk Ws w i j / Real.sqrt n) r} with hB
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  set lam := Real.sqrt (q / n) with hlam
  have hlam0 : 0 < lam := Real.sqrt_pos.2 (by positivity)
  have hlam2 : lam ^ 2 = q / n := Real.sq_sqrt (by positivity)
  set g : (Idx L n → ℝ) → ℝ := fun Ws => (lam * fsq Ws w + B.indicator (fun _ => (1 : ℝ)) Ws / lam) / 2 with hg
  have hgint : Integrable g (matsLaw L n) := by
    refine Integrable.div_const (Integrable.add ((integrable_fsq w).const_mul lam) ?_) _
    exact (integrable_const (1 : ℝ)).indicator (measurableSet_bad r w) |>.div_const _
  have hle : badF r w ≤ g := by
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
      ((integrable_const (1 : ℝ)).indicator (measurableSet_bad r w) |>.div_const _), integral_const_mul, integral_fsq hn,
      integral_div, integral_indicator_const _ (measurableSet_bad r w)]
    simp [hB]
  calc ∫ Ws, badF r w Ws ∂(matsLaw L n) ≤ ∫ Ws, g Ws ∂(matsLaw L n) :=
        integral_mono_of_nonneg (Filter.Eventually.of_forall (badF_nonneg r w)) hgint (Filter.Eventually.of_forall hle)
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

lemma integrable_badF {L n : ℕ} (r : ℝ) (w : Fin L) : Integrable (badF (n := n) (L := L) r w) (matsLaw L n) := by
  refine Integrable.mono' ((integrable_fsq w).add (integrable_const (1 : ℝ))) (measurable_badF r w).aestronglyMeasurable
    (Filter.Eventually.of_forall fun Ws => ?_)
  rw [Real.norm_of_nonneg (badF_nonneg r w Ws)]
  have h0 := fsq_nonneg Ws w
  have hF := Real.sq_sqrt h0
  set F := Real.sqrt (fsq Ws w)
  have : F ≤ fsq Ws w + 1 := by nlinarith [sq_nonneg (F - 1)]
  by_cases hW : Ws ∈ {Ws : Idx L n → ℝ | ¬ OpNormLe (fun i j => blk Ws w i j / Real.sqrt n) r}
  · simpa [badF, hW] using this
  · simp only [badF, Set.indicator_of_notMem hW, Pi.add_apply]
    linarith

/-- **The depth-averaged operator-norm event.** For every level r = t/(1 − 2a) of the net argument
    (`opNorm_bad_le_net`, q = (1 + 2/a)² e^(−t²/2)) and δ > 0: with probability ≥ 1 − √n √(q^n)/δ, independently of L,
    block w has ‖blk_w/√n‖ ≤ R_w with Σ_{l<L} R_l ≤ (r + δ) L: blocks above r contribute their Frobenius norm
    √(Σ blk²/n), whose first moment on the bad event is ≤ √n √P(bad) (Cauchy-Schwarz), and Markov. -/
theorem avg_opnorm_event (L n : ℕ) (hn : 0 < n) {a t δ : ℝ} (ha : 0 < a) (ha2 : 2 * a < 1) (ht : 0 ≤ t)
    (hδ : 0 < δ) :
    matsLaw L n {Ws | ¬ ∃ R : ℕ → ℝ, (∀ l, 0 ≤ R l) ∧
        (∀ w : Fin L, OpNormLe (fun i j => blk Ws w i j / Real.sqrt n) (R w)) ∧
        ∑ l ∈ Finset.range L, R l ≤ (t / (1 - 2 * a) + δ) * L}
      ≤ ENNReal.ofReal (Real.sqrt n * Real.sqrt (((1 + 2 / a) ^ 2 * Real.exp (-(t ^ 2 / 2))) ^ n) / δ) := by
  classical
  set r := t / (1 - 2 * a) with hr
  have hr0 : 0 ≤ r := div_nonneg ht (by linarith)
  set q := ((1 + 2 / a) ^ 2 * Real.exp (-(t ^ 2 / 2))) ^ n with hqdef
  have hq : 0 < q := by positivity
  set S : (Idx L n → ℝ) → ℝ := fun Ws => ∑ w : Fin L, badF r w Ws with hS
  have hsub : {Ws : Idx L n → ℝ | ¬ ∃ R : ℕ → ℝ, (∀ l, 0 ≤ R l) ∧
        (∀ w : Fin L, OpNormLe (fun i j => blk Ws w i j / Real.sqrt n) (R w)) ∧
        ∑ l ∈ Finset.range L, R l ≤ (r + δ) * L} ⊆ {Ws | δ * L < S Ws} := by
    intro Ws hWs
    by_contra hlt
    apply hWs
    have hlt' : ∑ w : Fin L, badF r w Ws ≤ δ * L := not_lt.1 hlt
    have hR : ∀ w : Fin L, 0 ≤ (if OpNormLe (fun i j => blk Ws w i j / Real.sqrt n) r then r
        else Real.sqrt (fsq Ws w)) := fun w => by
      split_ifs <;> positivity
    refine ⟨fun l => if h : l < L then (if OpNormLe (fun i j => blk Ws ⟨l, h⟩ i j / Real.sqrt n) r then r
        else Real.sqrt (fsq Ws ⟨l, h⟩)) else 0, fun l => ?_, fun w => ?_, ?_⟩
    · by_cases h : l < L
      · simpa [h] using hR ⟨l, h⟩
      · simp [h]
    · simp only [w.2, ↓reduceDIte, Fin.eta]
      split_ifs with h
      · exact h
      · exact opNormLe_fsq Ws w
    · rw [← Fin.sum_univ_eq_sum_range]
      simp only [Fin.is_lt, ↓reduceDIte, Fin.eta]
      calc _ ≤ ∑ w : Fin L, (r + badF r w Ws) := by
            refine Finset.sum_le_sum fun w _ => ?_
            split_ifs with h
            · linarith [badF_nonneg r w Ws]
            · have : badF r w Ws = Real.sqrt (fsq Ws w) := by simp [badF, h]
              linarith
        _ ≤ (r + δ) * L := by
            rw [Finset.sum_add_distrib]
            simp
            linarith [hlt']
  rcases Nat.eq_zero_or_pos L with hL | hL
  · subst hL
    have : {Ws : Idx 0 n → ℝ | δ * ((0 : ℕ) : ℝ) < S Ws} = ∅ := by
      ext Ws
      simp [hS]
    exact (measure_mono_null (hsub.trans this.le) (by rw [measure_empty])).le.trans bot_le
  have hLpos : (0 : ℝ) < L := by exact_mod_cast hL
  have hpB : ∀ w : Fin L, (matsLaw L n).real {Ws | ¬ OpNormLe (fun i j => blk Ws w i j / Real.sqrt n) r} ≤ q :=
    fun w => ENNReal.toReal_le_of_le_ofReal hq.le (opNorm_bad_le_net L w n ha ha2 ht)
  have hint : ∫ Ws, S Ws ∂(matsLaw L n) ≤ L * (Real.sqrt n * Real.sqrt q) := by
    rw [hS]
    simp only
    rw [integral_finsetSum _ fun w _ => integrable_badF r w]
    calc ∑ w : Fin L, ∫ Ws, badF r w Ws ∂(matsLaw L n) ≤ ∑ w : Fin L, Real.sqrt n * Real.sqrt q :=
          Finset.sum_le_sum fun w _ => integral_badF_le hn r w hq (hpB w)
      _ = L * (Real.sqrt n * Real.sqrt q) := by simp
  have hSint : Integrable S (matsLaw L n) := integrable_finsetSum _ fun w _ => integrable_badF r w
  have hmk := mul_meas_ge_le_integral_of_nonneg (μ := matsLaw L n) (f := S)
    (Filter.Eventually.of_forall fun Ws => sum_nonneg fun w _ => badF_nonneg r w Ws) hSint (δ * L)
  have hreal : (matsLaw L n).real {Ws | δ * L ≤ S Ws} ≤ Real.sqrt n * Real.sqrt q / δ := by
    rw [le_div_iff₀ hδ]
    by_contra hcon
    rw [not_le] at hcon
    nlinarith [mul_lt_mul_of_pos_left hcon hLpos]
  calc _ ≤ matsLaw L n {Ws | δ * L ≤ S Ws} :=
        measure_mono (hsub.trans fun Ws h => show δ * L ≤ S Ws from le_of_lt h)
    _ = ENNReal.ofReal ((matsLaw L n).real {Ws | δ * L ≤ S Ws}) := (ofReal_measureReal).symm
    _ ≤ _ := ENNReal.ofReal_le_ofReal hreal

lemma markov_le {α : Type*} [MeasurableSpace α] {μ : Measure α} [IsProbabilityMeasure μ] {f : α → ℝ}
    (hf0 : ∀ x, 0 ≤ f x) (hi : Integrable f μ) {s a : ℝ} (hs : 0 < s) (ha : ∫ x, f x ∂μ ≤ a) :
    μ {x | s ≤ f x} ≤ ENNReal.ofReal (a / s) := by
  have h := mul_meas_ge_le_integral_of_nonneg (ae_of_all _ hf0) hi s
  rw [← ENNReal.ofReal_toReal (measure_ne_top μ {x | s ≤ f x})]
  refine ENNReal.ofReal_le_ofReal ?_
  rw [le_div_iff₀ hs, mul_comm]
  exact h.trans ha

/-- All L blocks have ‖W_k/√n‖ ≤ t/(1 − 2a) except with probability ≤ L ((1 + 2/a)² e^(−t²/2))^n
    (`opNorm_bad_le_net` and a union bound over the blocks). -/
lemma event_compl_le (L n : ℕ) {a t : ℝ} (ha : 0 < a) (ha2 : 2 * a < 1) (ht : 0 ≤ t) :
    matsLaw L n {Ws | ¬ ∀ k, Programs.Stab.OpNormLe (fun i j => wOf Ws k i j / Real.sqrt n) (t / (1 - 2 * a))}
      ≤ ENNReal.ofReal (L * ((1 + 2 / a) ^ 2 * Real.exp (-(t ^ 2 / 2))) ^ n) := by
  have hsub : {Ws : Idx L n → ℝ | ¬ ∀ k, Programs.Stab.OpNormLe (fun i j => wOf Ws k i j / Real.sqrt n)
      (t / (1 - 2 * a))} ⊆ ⋃ k : Fin L, {Ws | ¬ Programs.Stab.OpNormLe (fun i j => Programs.blk Ws k i j
        / Real.sqrt n) (t / (1 - 2 * a))} := by
    intro Ws hWs
    simp only [Set.mem_iUnion, Set.mem_ofPred_eq]
    by_contra hcon
    push Not at hcon
    refine hWs fun k => ?_
    by_cases hk : k < L
    · have := hcon ⟨k, hk⟩
      simpa [wOf, hk] using this
    · have e : (fun i j => wOf Ws k i j / Real.sqrt n) = fun _ _ : Fin n => (0 : ℝ) := by
        funext i j
        simp [wOf, hk]
      rw [e]
      exact opNormLe_zero
  refine (measure_mono hsub).trans ((measure_iUnion_fintype_le _ _).trans ?_)
  refine (Finset.sum_le_sum fun k _ => opNorm_bad_le_net L k n ha ha2 ht).trans (le_of_eq ?_)
  rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, ← ENNReal.ofReal_natCast,
    ← ENNReal.ofReal_mul (Nat.cast_nonneg L)]

end TensorEngine.DepthRay
