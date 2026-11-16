/- p7c §7 (7.3) / p7 `execution_clip_l1`: a pseudo-Lipschitz test on a pseudo-Lipschitz program differs from its
   `K`-clipped version by `O(1/K)` in `L¹`, uniformly in width (test tail against moments, program via `clipGap`). -/
import TensorEngine.Proofs.VardimPL.Moments
import TensorEngine.Proofs.VardimReal.Coupled

open MeasureTheory Finset
open scoped ENNReal

noncomputable section

namespace TensorEngine.VardimReal

open TensorEngine.Limits (clip clip_of_abs_le abs_clip_le_abs abs_sub_clip_le)

/-- The test with clipped arguments, ψ^K = ψ ∘ clip_K. -/
def clipTest {T : ℕ} (K : ℝ) (ψ : (Fin T → ℝ) → ℝ) : (Fin T → ℝ) → ℝ :=
    fun u => ψ fun j => clip K (u j)

/-! ### The test -/

/-- Clipping the argument costs nothing inside `[-K, K]` and `O(‖u‖^{p+2} / K)` outside. -/
theorem clipTest_tail_le {T : ℕ} {Lψ : ℝ} {pψ : ℕ} {ψ : (Fin T → ℝ) → ℝ}
    (hψ : Limits.PseudoLipschitz ψ Lψ pψ)
    {K : ℝ} (hK : 1 ≤ K) (u : Fin T → ℝ) :
    |ψ u - ψ fun j => clip K (u j)| ≤ |Lψ| * 2 ^ pψ * (1 + ∑ j, |u j|) ^ (pψ + 2) / K := by
  have hK0 : 0 < K := by linarith
  have hs : 0 ≤ ∑ j, |u j| := sum_nonneg fun j _ => abs_nonneg _
  by_cases h : ‖u‖ ≤ K
  · have : (fun j => clip K (u j)) = u := funext fun j =>
      clip_of_abs_le (by simpa [Real.norm_eq_abs] using (norm_le_pi_norm u j).trans h)
    rw [this, sub_self, abs_zero]
    positivity
  · push Not at h
    set v : Fin T → ℝ := fun j => clip K (u j)
    set s := ∑ j, |u j|
    have hx : ‖u‖ ≤ s := Limits.pi_norm_le_sum_abs u
    have hv : ‖v‖ ≤ ‖u‖ := (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun j => by
      simpa [Real.norm_eq_abs, v] using (abs_clip_le_abs hK0.le (u j)).trans (norm_le_pi_norm u j)
    have hd : ‖u - v‖ ≤ ‖u‖ := (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun j => by
      simpa [Real.norm_eq_abs, v, clip] using (abs_sub_clip_le K (u j) hK0.le).trans (norm_le_pi_norm u j)
    have h1 : (1 + ‖u‖ + ‖v‖) ^ pψ ≤ (2 * (1 + s)) ^ pψ :=
      pow_le_pow_left₀ (by positivity) (by linarith [norm_nonneg v]) pψ
    have h2 : ‖u - v‖ ≤ (1 + s) ^ 2 / K := by
      have : 1 ≤ ‖u‖ / K := (one_le_div hK0).2 h.le
      calc ‖u - v‖ ≤ ‖u‖ := hd
        _ ≤ ‖u‖ * (‖u‖ / K) := by nlinarith [norm_nonneg u]
        _ = ‖u‖ ^ 2 / K := by ring
        _ ≤ (1 + s) ^ 2 / K := by gcongr; linarith
    calc |ψ u - ψ v| ≤ |Lψ| * (1 + ‖u‖ + ‖v‖) ^ pψ * ‖u - v‖ := hψ.abs_const u v
      _ ≤ |Lψ| * (2 * (1 + s)) ^ pψ * ((1 + s) ^ 2 / K) := by gcongr
      _ = _ := by rw [mul_pow]; ring

/-- The clipped test is Lipschitz in the `ℓ¹` norm with constant `|Lψ| (1 + 2K)^pψ`. -/
theorem clipTest_sub_le {T : ℕ} {Lψ : ℝ} {pψ : ℕ} {ψ : (Fin T → ℝ) → ℝ}
    (hψ : Limits.PseudoLipschitz ψ Lψ pψ)
    {K : ℝ} (hK : 0 ≤ K) (u v : Fin T → ℝ) :
    |clipTest K ψ u - clipTest K ψ v| ≤ |Lψ| * (1 + 2 * K) ^ pψ * ∑ j, |u j - v j| :=
  Limits.PseudoLipschitz.clip_l1 hψ hK u v

/-! ### Rows of the execution -/

variable {C : Type} [DecidableEq C] (S : Spec C) {T : ℕ} {N : C → ℕ}

/-- The `m`-th power class average of a history column is at most the instruction's empirical moment. -/
theorem pow_avg_le (W : WIdx S N → ℝ) (c : C) (j : Fin T) {m : ℕ} (hm : m ≠ 0) :
    (∑ i : Fin (N c), |history S c (execute S N W T) i j| ^ m) / N c ≤ empMoment S N W j m := by
  by_cases hc : S.outputClass j = c
  · subst hc
    refine le_of_eq (congrArg (· / (N (S.outputClass j) : ℝ)) (sum_congr rfl fun i _ => ?_))
    simp [history, execute_eq_outVec, Programs.eg, outVec]
  · simp [history, hc, hm, empMoment_nonneg]

/-- The `ℓ¹` class average of a history column's clipping gap is at most `clipGap`. -/
private theorem gap_avg_le (W : WIdx S N → ℝ) (K : ℝ) (c : C) (j : Fin T) :
    (∑ i : Fin (N c), |history S c (execute S N W T) i j -
      history (S.clipped K) c (execute (S.clipped K) N W T) i j|) / N c ≤ clipGap S N K W j := by
  have hg : 0 ≤ clipGap S N K W j := by unfold clipGap; positivity
  have hcl : (S.clipped K).outputClass = S.outputClass := rfl
  have e1 : execute S N W T j = Programs.eg (outVec S N W j) := execute_eq_outVec S W j
  have e2 : execute (S.clipped K) N W T j = Programs.eg (outVec (S.clipped K) N W j) :=
    execute_eq_outVec (S.clipped K) W j
  by_cases hc : S.outputClass j = c
  · subst hc
    set n := N (S.outputClass j)
    rcases Nat.eq_zero_or_pos n with h0 | hn
    · simp [h0, hg]
    · have hn' : (0 : ℝ) < n := by exact_mod_cast hn
      set d : Vec n := outVec S N W j - (show Vec n from outVec (S.clipped K) N W j)
      have h := sum_abs_le_sqrt_mul_norm d
      have hsum : ∑ i : Fin n, |history S (S.outputClass j) (execute S N W T) i j -
          history (S.clipped K) (S.outputClass j) (execute (S.clipped K) N W T) i j| = ∑ i, |d i| :=
        sum_congr rfl fun i _ => by
          have hi : (i : ℕ) < N (S.outputClass j) := i.isLt
          simp [history, d, e1, e2, Programs.eg, outVec, hcl, hi]
          rfl
      rw [hsum, div_le_iff₀ hn']
      calc _ ≤ Real.sqrt n * ‖d‖ := h
        _ = clipGap S N K W j * n := by
          show _ = ‖d‖ / Real.sqrt n * n
          rw [div_mul_eq_mul_div, eq_div_iff (Real.sqrt_pos.2 hn').ne']
          linear_combination ‖d‖ * Real.mul_self_sqrt hn'.le
  · simpa [history, hc, hcl] using hg

variable {L Lψ R ν : ℝ} {p pψ : ℕ}

/-- Pathwise: tail of the test against the instructions' empirical moments, plus clipped part against `clipGap`. -/
private theorem abs_sub_le_majorant {ψ : (Fin T → ℝ) → ℝ} (hψ : Limits.PseudoLipschitz ψ Lψ pψ) {c : C}
    (hn : 0 < N c) {K : ℝ} (hK : 1 ≤ K) (W : WIdx S N → ℝ) :
    |empiricalAverage S N (execute S N W T) c ψ -
        empiricalAverage (S.clipped K) N (execute (S.clipped K) N W T) c (clipTest K ψ)| ≤
      |Lψ| * 2 ^ pψ * ((T : ℝ) + 1) ^ (pψ + 1) / K * (1 + ∑ j : Fin T, empMoment S N W j (pψ + 2)) +
        |Lψ| * (1 + 2 * K) ^ pψ * ∑ j : Fin T, clipGap S N K W j := by
  have hn' : (0 : ℝ) < N c := by exact_mod_cast hn
  set n : ℝ := (N c : ℝ)
  set h : ℕ → Fin T → ℝ := fun i => history S c (execute S N W T) i
  set h' : ℕ → Fin T → ℝ := fun i => history (S.clipped K) c (execute (S.clipped K) N W T) i
  set A0 := |Lψ| * 2 ^ pψ * ((T : ℝ) + 1) ^ (pψ + 1) / K
  set B0 := |Lψ| * (1 + 2 * K) ^ pψ
  have hpt : ∀ i : Fin (N c), |ψ (h i) - clipTest K ψ (h' i)| ≤
      A0 * (1 + ∑ j, |h i j| ^ (pψ + 2)) + B0 * ∑ j, |h i j - h' i j| := fun i => by
    have h1 := clipTest_tail_le hψ hK (h i)
    have h2 := clipTest_sub_le hψ (by linarith : 0 ≤ K) (h i) (h' i)
    have h3 := one_add_sum_pow_le (x := fun l => |h i l|) (fun l => abs_nonneg _) (pψ + 1)
    have h4 : |ψ (h i) - clipTest K ψ (h i)| ≤ A0 * (1 + ∑ j, |h i j| ^ (pψ + 2)) :=
      h1.trans (by
        calc _ ≤ |Lψ| * 2 ^ pψ * (((T : ℝ) + 1) ^ (pψ + 1) * (1 + ∑ j, |h i j| ^ (pψ + 2))) / K := by gcongr
          _ = _ := by ring)
    calc _ = |(ψ (h i) - clipTest K ψ (h i)) + (clipTest K ψ (h i) - clipTest K ψ (h' i))| := by ring_nf
      _ ≤ _ := (abs_add_le _ _).trans (add_le_add h4 h2)
  have e1 : ∀ j : Fin T, ∑ i : Fin (N c), |h i j| ^ (pψ + 2) ≤ n * empMoment S N W j (pψ + 2) := fun j => by
    have := pow_avg_le S W c j (m := pψ + 2) (by omega)
    rwa [div_le_iff₀ hn', mul_comm] at this
  have e2 : ∀ j : Fin T, ∑ i : Fin (N c), |h i j - h' i j| ≤ n * clipGap S N K W j := fun j => by
    have := gap_avg_le S W K c j
    rwa [div_le_iff₀ hn', mul_comm] at this
  unfold empiricalAverage
  rw [← sub_div, abs_div, abs_of_pos hn', div_le_iff₀ hn', ← sum_sub_distrib]
  refine (abs_sum_le_sum_abs _ _).trans ?_
  calc ∑ i : Fin (N c), |ψ (h i) - clipTest K ψ (h' i)|
      ≤ ∑ i : Fin (N c), (A0 * (1 + ∑ j, |h i j| ^ (pψ + 2)) + B0 * ∑ j, |h i j - h' i j|) :=
        sum_le_sum fun i _ => hpt i
    _ = A0 * (n + ∑ j, ∑ i : Fin (N c), |h i j| ^ (pψ + 2)) + B0 * ∑ j, ∑ i : Fin (N c), |h i j - h' i j| := by
        have c1 : ∑ i : Fin (N c), ∑ j : Fin T, |h i j| ^ (pψ + 2) =
            ∑ j : Fin T, ∑ i : Fin (N c), |h i j| ^ (pψ + 2) := sum_comm
        have c2 : ∑ i : Fin (N c), ∑ j : Fin T, |h i j - h' i j| =
            ∑ j : Fin T, ∑ i : Fin (N c), |h i j - h' i j| := sum_comm
        simp only [mul_add, sum_add_distrib, ← mul_sum, c1, c2]
        simp [n]
    _ ≤ A0 * (n + ∑ j : Fin T, n * empMoment S N W j (pψ + 2)) + B0 * ∑ j : Fin T, n * clipGap S N K W j := by
        have hA : 0 ≤ A0 := by positivity
        have hB : 0 ≤ B0 := by positivity
        have s1 : ∑ j : Fin T, ∑ i : Fin (N c), |h i j| ^ (pψ + 2) ≤ ∑ j : Fin T, n * empMoment S N W j
            (pψ + 2) :=
          sum_le_sum fun j _ => e1 j
        have s2 : ∑ j : Fin T, ∑ i : Fin (N c), |h i j - h' i j| ≤ ∑ j : Fin T, n * clipGap S N K W j :=
          sum_le_sum fun j _ => e2 j
        exact add_le_add (mul_le_mul_of_nonneg_left (by linarith) hA) (mul_le_mul_of_nonneg_left s2 hB)
    _ = _ := by
        rw [← mul_sum, ← mul_sum]
        ring

/-! ### Integration -/

variable {S} in
/-- With jointly pseudo-Lipschitz feedback, a class average of a continuous test is continuous in the weights. -/
theorem FeedbackPLProgram.continuous_empiricalAverage (P : FeedbackPLProgram S T L p) (N : C → ℕ)
    {f : (Fin T → ℝ) → ℝ} (hf : Continuous f) (c : C) :
    Continuous fun W : WIdx S N → ℝ => empiricalAverage S N (execute S N W T) c f :=
  (continuous_finsetSum _ fun i _ => hf.comp (continuous_pi fun t => by
    unfold history
    split_ifs
    · exact continuous_execute_feedback S N (fun _ hj => P.continuous_input hj)
        (fun _ hb => P.continuous_moment hb) T le_rfl t i
    · exact continuous_const)).div_const _

/-- A class average of a continuous test is continuous in the weights. -/
theorem continuous_empiricalAverage (P : PLProgram S T L p) {f : (Fin T → ℝ) → ℝ} (hf : Continuous f) (c : C) :
    Continuous fun W : WIdx S N → ℝ => empiricalAverage S N (execute S N W T) c f :=
  (P.dropMoments.continuous_empiricalAverage N hf c).congr fun W =>
    congrArg (fun H => empiricalAverage S N H c f) (execute_dropMoments S P.momentFree N W le_rfl)

private theorem continuous_clipGap (P : PLProgram S T L p) {K : ℝ} (hK : 0 ≤ K) {k : ℕ} (hk : k < T) :
    Continuous fun W : WIdx S N → ℝ => clipGap S N K W k := by
  have h1 := P.continuous_outVec N hk
  have h2 := (P.clipped hK).toPL.continuous_outVec N hk
  unfold clipGap
  refine Continuous.div_const ?_ _
  simp only [EuclideanSpace.norm_eq, Real.norm_eq_abs, sq_abs]
  exact (continuous_finsetSum _ fun i _ => ((h1 i).sub (h2 i)).pow 2).sqrt

private theorem clipErr_nonneg (hL : 0 ≤ L) (R J : ℝ) (Mo Ms : ℕ → ℕ → ℝ) (k β : ℕ) :
    0 ≤ clipErr R J L p Mo Ms k β := by
  have := Kstar_nonneg R J
  unfold clipErr budgetBound
  positivity

variable {S} in
/-- A moment-free program's clipping gap is that without its moment maps. -/
private theorem PLProgram.clipGap_dropMoments (P : PLProgram S T L p) {K : ℝ} (hK : 0 ≤ K) {k : ℕ} (hk : k < T)
    (W : WIdx S N → ℝ) : clipGap S.dropMoments N K W k = clipGap S N K W k := by
  have e : outVec (S.dropMoments.clipped K) N W k = outVec (S.clipped K) N W k :=
    outVec_dropMoments (S.clipped K) (P.clipped hK).momentFree N W hk
  unfold clipGap
  rw [outVec_dropMoments S P.momentFree N W hk, e]
  rfl

/-- Without its moment maps a program's moments vanish. -/
private theorem outMoment_dropMoments (W : WIdx S.dropMoments N → ℝ) (b : ℕ) :
    outMoment S.dropMoments N W b = 0 :=
  (outMoment_eq S.dropMoments N W b).trans (by simp [Spec.dropMoments])

/-- `L¹` bound of the clipping gap by AM-GM against its second moment (p7c (5.7)). -/
private theorem integral_clipGap_le (P : PLProgram S T L p) (hB : Balanced N R ν) {J : ℝ}
    (hJ : (S.M : ℝ) ≤ J) (hJ1 : 1 ≤ J) {k : ℕ} (hk : k < T) {Mo : ℕ → ℕ → ℝ}
    (hMo : ∀ j < k, ∀ r : ℕ, ∫⁻ W, ENNReal.ofReal (empMoment S N W j r) ∂law S N ≤
        ENNReal.ofReal (Mo j r))
    (β : ℕ) {K : ℝ} (hK : 1 ≤ K) :
    Integrable (fun W => clipGap S N K W k) (law S N) ∧
      ∫ W, clipGap S N K W k ∂law S N ≤
        (1 + clipErr R J L p Mo (fun _ _ => 1) k β) / 2 * (K ^ ((k + 1) * p) / K ^ β) := by
  have hK0 : 0 < K := by linarith
  set t := K ^ ((k + 1) * p) / K ^ β with ht
  have ht0 : 0 < t := by positivity
  have hL := P.L_nonneg
  have hE := clipErr_nonneg (p := p) hL R J Mo (fun _ _ => 1) k β
  set E := clipErr R J L p Mo (fun _ _ => 1) k β
  have hg0 : ∀ W, 0 ≤ clipGap S N K W k := fun W => by unfold clipGap; positivity
  have hgc := continuous_clipGap S (N := N) P (by linarith : 0 ≤ K) hk
  have hgm := hgc.measurable
  have hMs : ∀ b < k, ∀ r : ℕ, ∫⁻ W, ENNReal.ofReal (|outMoment S.dropMoments N W b| ^ r)
      ∂law S.dropMoments N ≤ ENNReal.ofReal 1 := fun b _ r => by
    refine (lintegral_mono fun W => ENNReal.ofReal_le_ofReal (show |outMoment S.dropMoments N W b| ^ r ≤ 1 by
      rw [outMoment_dropMoments, abs_zero]
      exact pow_le_one₀ le_rfl zero_le_one)).trans ?_
    rw [lintegral_const, measure_univ, mul_one]
  have h2 : ∫⁻ W, ENNReal.ofReal (clipGap S N K W k ^ 2) ∂law S N ≤
      ENNReal.ofReal (E * K ^ (2 * ((k + 1) * p)) / K ^ (2 * β)) :=
    (lintegral_congr fun W => by rw [P.clipGap_dropMoments hK0.le hk W]).trans_le
      (prefix_clipping_error_from_predecessor_moments N P.dropMoments hB hJ hJ1 hk
        (fun j hj r => (lintegral_congr fun W => by
          rw [empMoment_dropMoments S P.momentFree N W (hj.trans hk) r]).trans_le (hMo j hj r)) hMs β hK)
  have hEt : E * K ^ (2 * ((k + 1) * p)) / K ^ (2 * β) = E * t ^ 2 := by
    rw [ht, div_pow, ← pow_mul, ← pow_mul, mul_div_assoc, mul_comm 2 ((k + 1) * p), mul_comm 2 β]
  rw [hEt] at h2
  have hm2 : Measurable fun W : WIdx S N → ℝ => clipGap S N K W k ^ 2 := (hgc.pow 2).measurable
  have hc2 : 0 ≤ E * t ^ 2 := by positivity
  obtain ⟨hi2, hv2⟩ := integrable_integral_le (μ := law S N) hm2 (fun W => sq_nonneg _) hc2 h2
  have hdom : ∀ W, clipGap S N K W k ≤ (t + clipGap S N K W k ^ 2 / t) / 2 := fun W => by
    have : 2 * clipGap S N K W k - t ≤ clipGap S N K W k ^ 2 / t := by
      rw [le_div_iff₀ ht0]
      nlinarith [sq_nonneg (clipGap S N K W k - t)]
    linarith
  have hr : Integrable (fun W => (t + clipGap S N K W k ^ 2 / t) / 2) (law S N) :=
    ((integrable_const t).add (hi2.div_const t)).div_const 2
  have hi : Integrable (fun W => clipGap S N K W k) (law S N) :=
    hr.mono' hgm.aestronglyMeasurable (ae_of_all _ fun W => by
      rw [Real.norm_eq_abs, abs_of_nonneg (hg0 W)]
      exact hdom W)
  refine ⟨hi, (integral_mono hi hr hdom).trans ?_⟩
  rw [integral_div, integral_add (integrable_const t) (hi2.div_const t), integral_div]
  rw [integral_const, probReal_univ, one_smul]
  have : (∫ W, clipGap S N K W k ^ 2 ∂law S N) / t ≤ E * t := by
    rw [div_le_iff₀ ht0]
    nlinarith
  have e : ∫ W, clipGap S N K W k ^ 2 / t ∂law S N = (∫ W, clipGap S N K W k ^ 2 ∂law S N) / t :=
    integral_div _ _
  linarith [ht, e]

/-- p7c Lemma `whole_program_and_test_clipping_L1` (7.3) / p7 `execution_clip_l1` (3.5). -/
theorem truncation_l1 (S : Spec C) {T : ℕ} {L Lψ R : ℝ} {p pψ : ℕ} (P : PLProgram S T L p)
    {ψ : (Fin T → ℝ) → ℝ} (hψ : Limits.PseudoLipschitz ψ Lψ pψ) :
    ∃ Ctr : ℝ, ∀ (N : C → ℕ) (ν : ℝ), Balanced N R ν → ∀ (c : C) {K : ℝ}, 1 ≤ K →
      Integrable (fun W => |empiricalAverage S N (execute S N W T) c ψ -
        empiricalAverage (S.clipped K) N (execute (S.clipped K) N W T) c (clipTest K ψ)|) (law S N) ∧
      ∫ W, |empiricalAverage S N (execute S N W T) c ψ -
        empiricalAverage (S.clipped K) N (execute (S.clipped K) N W T) c (clipTest K ψ)| ∂law S N ≤ Ctr / K := by
  obtain ⟨M, hM⟩ := uniform_moments_pl (R := R) S P
  refine ⟨|Lψ| * 2 ^ pψ * ((T : ℝ) + 1) ^ (pψ + 1) * (1 + ∑ j : Fin T, M j (pψ + 2)) +
    |Lψ| * 3 ^ pψ * ∑ j : Fin T, (1 + clipErr R ((S.M : ℝ) + 1) L p M (fun _ _ => 1) j (T * p + pψ + 1)) / 2,
    fun N ν hB c K hK => ?_⟩
  have hK0 : 0 < K := by linarith
  have hL := P.L_nonneg
  have hJ : (S.M : ℝ) ≤ S.M + 1 := by linarith
  have hJ1 : (1 : ℝ) ≤ S.M + 1 := by linarith [Nat.cast_nonneg (α := ℝ) S.M]
  have hMo : ∀ j < T, ∀ r : ℕ,
      ∫⁻ W, ENNReal.ofReal (empMoment S N W j r) ∂law S N ≤ ENNReal.ofReal (M j r) := fun j hj r => by
    obtain ⟨hi, hv⟩ := hM N ν hB j hj r
    rw [← ofReal_integral_eq_lintegral_ofReal hi (ae_of_all _ fun W => empMoment_nonneg N W j r)]
    exact ENNReal.ofReal_le_ofReal hv
  have hgap := fun j : Fin T => integral_clipGap_le S P hB hJ hJ1 j.isLt
    (fun i hi r => hMo i (hi.trans j.isLt) r) (T * p + pψ + 1) hK
  have hmom := fun j : Fin T => hM N ν hB j j.isLt (pψ + 2)
  set A := |Lψ| * 2 ^ pψ * ((T : ℝ) + 1) ^ (pψ + 1) / K with hA
  set B0 := |Lψ| * (1 + 2 * K) ^ pψ with hB0
  have hG1 : Integrable (fun W => A * (1 + ∑ j : Fin T, empMoment S N W j (pψ + 2))) (law S N) :=
    ((integrable_const 1).add (integrable_finsetSum _ fun j _ => (hmom j).1)).const_mul _
  have hG2 : Integrable (fun W => B0 * ∑ j : Fin T, clipGap S N K W j) (law S N) :=
    (integrable_finsetSum _ fun j _ => (hgap j).1).const_mul _
  have hDc : Continuous fun W : WIdx S N → ℝ => |empiricalAverage S N (execute S N W T) c ψ -
      empiricalAverage (S.clipped K) N (execute (S.clipped K) N W T) c (clipTest K ψ)| := by
    have h1 := (P.clipped hK0.le).toPL
    have hct : Continuous (clipTest K ψ) := hψ.continuous.comp
      (continuous_pi fun j => continuous_const.max (continuous_const.min (continuous_apply j)))
    have hc1 := continuous_empiricalAverage S (N := N) P hψ.continuous c
    have hc2 := continuous_empiricalAverage (S.clipped K) (N := N) h1 hct c
    exact (hc1.sub hc2).abs
  have hG : Integrable (fun W => A * (1 + ∑ j : Fin T, empMoment S N W j (pψ + 2)) +
      B0 * ∑ j : Fin T, clipGap S N K W j) (law S N) := hG1.add hG2
  have hDi : Integrable (fun W => |empiricalAverage S N (execute S N W T) c ψ -
      empiricalAverage (S.clipped K) N (execute (S.clipped K) N W T) c (clipTest K ψ)|) (law S N) :=
    hG.mono' hDc.aestronglyMeasurable (ae_of_all _ fun W => by
      rw [Real.norm_eq_abs, abs_abs]
      exact abs_sub_le_majorant S hψ (hB.pos c) hK W)
  refine ⟨hDi, (integral_mono hDi hG fun W => abs_sub_le_majorant S hψ (hB.pos c) hK W).trans ?_⟩
  have hA0 : 0 ≤ A := by positivity
  have hterm : ∀ j : Fin T, B0 * ∫ W, clipGap S N K W j ∂law S N ≤
      |Lψ| * 3 ^ pψ * ((1 + clipErr R ((S.M : ℝ) + 1) L p M (fun _ _ => 1) j (T * p + pψ + 1)) / 2) / K := fun j => by
    have hE := clipErr_nonneg (p := p) hL R ((S.M : ℝ) + 1) M (fun _ _ => 1) j (T * p + pψ + 1)
    have hKb : K ^ pψ * (K ^ ((j + 1) * p) / K ^ (T * p + pψ + 1)) ≤ 1 / K := by
      rw [← mul_div_assoc, ← pow_add, div_le_div_iff₀ (by positivity) hK0]
      calc K ^ (pψ + (j + 1) * p) * K = K ^ (pψ + (j + 1) * p + 1) := (pow_succ _ _).symm
        _ ≤ 1 * K ^ (T * p + pψ + 1) := by
          rw [one_mul]
          have : (j + 1) * p ≤ T * p := Nat.mul_le_mul_right _ j.isLt
          exact pow_le_pow_right₀ hK (by omega)
    have hB1 : B0 ≤ |Lψ| * 3 ^ pψ * K ^ pψ := by
      rw [hB0, mul_assoc, ← mul_pow]
      gcongr
      linarith
    calc B0 * ∫ W, clipGap S N K W j ∂law S N ≤ B0 *
        ((1 + clipErr R ((S.M : ℝ) + 1) L p M (fun _ _ => 1) j (T * p + pψ + 1)) / 2 *
          (K ^ ((j + 1) * p) / K ^ (T * p + pψ + 1))) := mul_le_mul_of_nonneg_left (hgap j).2 (by positivity)
      _ ≤ (|Lψ| * 3 ^ pψ * K ^ pψ) * ((1 + clipErr R ((S.M : ℝ) + 1) L p M (fun _ _ => 1) j (T * p + pψ + 1)) / 2 *
          (K ^ ((j + 1) * p) / K ^ (T * p + pψ + 1))) := mul_le_mul_of_nonneg_right hB1 (by positivity)
      _ = |Lψ| * 3 ^ pψ * ((1 + clipErr R ((S.M : ℝ) + 1) L p M (fun _ _ => 1) j (T * p + pψ + 1)) / 2) *
          (K ^ pψ * (K ^ ((j + 1) * p) / K ^ (T * p + pψ + 1))) := by ring
      _ ≤ |Lψ| * 3 ^ pψ * ((1 + clipErr R ((S.M : ℝ) + 1) L p M (fun _ _ => 1) j (T * p + pψ + 1)) / 2) * (1 / K) :=
          mul_le_mul_of_nonneg_left hKb (by positivity)
      _ = _ := by ring
  rw [integral_add hG1 hG2, integral_const_mul, integral_const_mul, integral_add (integrable_const 1)
    (integrable_finsetSum _ fun j _ => (hmom j).1), integral_finsetSum _ fun j _ => (hgap j).1,
    integral_finsetSum _ fun j _ => (hmom j).1]
  simp only [integral_const, probReal_univ, one_smul, mul_sum]
  calc _ ≤ A * (1 + ∑ j : Fin T, M j (pψ + 2)) + ∑ j : Fin T, |Lψ| * 3 ^ pψ *
        ((1 + clipErr R ((S.M : ℝ) + 1) L p M (fun _ _ => 1) j (T * p + pψ + 1)) / 2) / K := by
        refine add_le_add (mul_le_mul_of_nonneg_left ?_ hA0) (sum_le_sum fun j _ => hterm j)
        have := sum_le_sum (s := (univ : Finset (Fin T))) fun j _ => (hmom j).2
        linarith
    _ = _ := by
      rw [hA, ← sum_div, ← mul_sum]
      ring

#print axioms clipTest_tail_le
#print axioms clipTest_sub_le
#print axioms truncation_l1

end TensorEngine.VardimReal
