/- Deterministic vector and order facts for the soundness proof: fourth-moment bounds (`kurt`, `adamL`), Adam's
   direction on a normalised input, RMS under scaling, sums and matrix-vector products, the oddness step, `Opt.dir`
   scaling, and the engine's order (`rank`, `LexMax` from a rejection property). No probability. -/
import Mathlib.Algebra.Order.Chebyshev
import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Topology.Order.Compact
import TensorEngine.Proofs.Programs.Stability.Defs
import TensorEngine.Proofs.UpdateActions.Core
import TensorEngine.Soundness.Basic

open Finset

noncomputable section

namespace TensorEngine.Soundness

open Programs.Training (adamDir)

section Rms

lemma rms_sq {w : ℕ} (v : Fin w → ℝ) : rms v ^ 2 = (∑ i, v i ^ 2) / w :=
  Real.sq_sqrt (div_nonneg (sum_nonneg fun _ _ => sq_nonneg _) (Nat.cast_nonneg w))

lemma rms_nonneg {w : ℕ} (v : Fin w → ℝ) : 0 ≤ rms v := Real.sqrt_nonneg _

lemma rms_smul {w : ℕ} (c : ℝ) (v : Fin w → ℝ) : rms (fun i => c * v i) = |c| * rms v := by
  unfold rms
  rw [← Real.sqrt_sq_eq_abs, ← Real.sqrt_mul (sq_nonneg c)]
  congr 1
  simp only [mul_pow, ← mul_sum]
  ring

lemma rms_mono {w : ℕ} {u v : Fin w → ℝ} (h : ∀ i, |u i| ≤ |v i|) : rms u ≤ rms v :=
  Real.sqrt_le_sqrt (div_le_div_of_nonneg_right
    (sum_le_sum fun i _ => sq_le_sq.2 (h i)) (Nat.cast_nonneg w))

lemma rms_le_of_abs_le {w : ℕ} (v : Fin w → ℝ) {M : ℝ} (hM : 0 ≤ M) (h : ∀ i, |v i| ≤ M) : rms v ≤ M := by
  refine Real.sqrt_le_iff.2 ⟨hM, ?_⟩
  rcases Nat.eq_zero_or_pos w with rfl | hw
  · simp [sq_nonneg]
  · rw [div_le_iff₀ (Nat.cast_pos.2 hw)]
    calc ∑ i, v i ^ 2 ≤ ∑ _i : Fin w, M ^ 2 :=
          sum_le_sum fun i _ => sq_le_sq' (by linarith [h i, abs_le.1 (h i)]) (by linarith [abs_le.1 (h i)])
      _ = M ^ 2 * w := by simp [mul_comm]

lemma sum_sq_eq_rms {w : ℕ} (v : Fin w → ℝ) : ∑ i, v i ^ 2 = rms v ^ 2 * w := by
  rcases Nat.eq_zero_or_pos w with rfl | hw
  · simp
  · rw [rms_sq, div_mul_cancel₀ _ (Nat.cast_pos.2 hw).ne']

lemma sqrt_mul_rms {w : ℕ} (v : Fin w → ℝ) : Real.sqrt w * rms v = Real.sqrt (∑ j, v j ^ 2) := by
  rcases Nat.eq_zero_or_pos w with rfl | hw
  · simp [rms]
  · rw [rms, ← Real.sqrt_mul (Nat.cast_nonneg w), mul_div_cancel₀ _ (Nat.cast_pos.2 hw).ne']

lemma rms_normalise {w : ℕ} {v : Fin w → ℝ} (hv : rms v ≠ 0) : rms (fun i => v i / rms v) = 1 := by
  have : (fun i => v i / rms v) = fun i => (rms v)⁻¹ * v i := funext fun i => by ring
  rw [this, rms_smul, abs_inv, abs_of_nonneg (rms_nonneg v), inv_mul_cancel₀ hv]

/-- A nonzero vector has nonzero RMS. -/
lemma rms_ne_zero {w : ℕ} {v : Fin w → ℝ} (hv : v ≠ 0) : rms v ≠ 0 := by
  obtain ⟨i, hi⟩ : ∃ i, v i ≠ 0 := by simpa [funext_iff] using hv
  have hpos : 0 < ∑ i, v i ^ 2 :=
    lt_of_lt_of_le (by positivity)
      (single_le_sum (f := fun i => v i ^ 2) (fun i _ => sq_nonneg _) (mem_univ i))
  have hw : (0 : ℝ) < w := Nat.cast_pos.2 (Fin.pos i)
  exact (Real.sqrt_pos.2 (div_pos hpos hw)).ne'

lemma rms_pos_of_ne {w : ℕ} {v : Fin w → ℝ} (hv : v ≠ 0) : 0 < rms v :=
  lt_of_le_of_ne (rms_nonneg v) (rms_ne_zero hv).symm

lemma kurt_const_mul {w : ℕ} {a : ℝ} (ha : a ≠ 0) (v : Fin w → ℝ) : kurt (fun i => a * v i) = kurt v := by
  have h4 : ∑ i, (a * v i) ^ 4 = a ^ 4 * ∑ i, v i ^ 4 := by
    rw [mul_sum]
    exact sum_congr rfl fun i _ => by ring
  rw [kurt, kurt, rms_smul, h4, mul_pow, Even.pow_abs (by decide), mul_div_assoc,
    mul_div_mul_left _ _ (pow_ne_zero 4 ha)]

lemma rms_matVec_le {a b : ℕ} (ha : 0 < a) (A : Fin a → Fin b → ℝ) (v : Fin b → ℝ) :
    rms (fun i => ∑ j, A i j * v j) ≤ Real.sqrt ((∑ i, ∑ j, A i j ^ 2) * b / a) * rms v := by
  have hF : 0 ≤ (∑ i, ∑ j, A i j ^ 2) * b / a :=
    div_nonneg (mul_nonneg (sum_nonneg fun _ _ => sum_nonneg fun _ _ => sq_nonneg _) (Nat.cast_nonneg b))
      (Nat.cast_nonneg a)
  have hop := Rules.Actions.opBound_frobenius A v
  unfold rms
  rw [← Real.sqrt_mul hF]
  refine Real.sqrt_le_sqrt ?_
  rcases Nat.eq_zero_or_pos b with rfl | hb
  · have h0 : ∑ j : Fin 0, v j ^ 2 = 0 := Finset.sum_empty
    rw [h0, mul_zero] at hop
    simp
  · have hb' : (0 : ℝ) < b := Nat.cast_pos.2 hb
    rw [div_le_iff₀ (Nat.cast_pos.2 ha)]
    refine hop.trans (le_of_eq ?_)
    field_simp


variable {w : ℕ}

lemma rms_add_le (u v : Fin w → ℝ) : rms (fun i => u i + v i) ≤ rms u + rms v := by
  have key : ∀ v : Fin w → ℝ,
      rms v = ‖(WithLp.toLp 2 v : EuclideanSpace ℝ (Fin w))‖ / Real.sqrt w := by
    intro v
    rw [EuclideanSpace.norm_eq, rms, Real.sqrt_div (sum_nonneg fun _ _ => sq_nonneg _)]
    simp only [Real.norm_eq_abs, sq_abs]
  rw [key, key, key, ← add_div]
  refine div_le_div_of_nonneg_right ?_ (Real.sqrt_nonneg _)
  exact norm_add_le (WithLp.toLp 2 u : EuclideanSpace ℝ (Fin w)) (WithLp.toLp 2 v)

lemma rms_le_mul_rms {u v : Fin w → ℝ} {M : ℝ} (hM : 0 ≤ M) (h : ∀ i, |u i| ≤ M * |v i|) :
    rms u ≤ M * rms v := by
  have := rms_mono (u := u) (v := fun i => M * v i) fun i => by simpa [abs_mul, abs_of_nonneg hM] using h i
  rwa [rms_smul, abs_of_nonneg hM] at this

lemma rms_width_zero (v : Fin 0 → ℝ) : rms v = 0 := by
  simp [rms]

lemma rms_fin_one (v : Fin 1 → ℝ) : rms v = |v 0| := by
  simp [rms, Real.sqrt_sq_eq_abs]

/-- A matrix of operator norm ≤ C scales RMS by at most C. -/
lemma rms_op_le {A : Fin w → Fin w → ℝ} {C : ℝ} (hC : 0 ≤ C) (h : Programs.Stab.OpNormLe A C)
    (v : Fin w → ℝ) : rms (fun i => ∑ j, A i j * v j) ≤ C * rms v := by
  calc rms (fun i => ∑ j, A i j * v j) ≤ rms (fun i => C * v i) :=
        Real.sqrt_le_sqrt (div_le_div_of_nonneg_right (by simpa [mul_pow, ← mul_sum] using h v)
          (Nat.cast_nonneg w))
    _ = C * rms v := by rw [rms_smul, abs_of_nonneg hC]

/-- Frobenius bound: Σ A² ≤ M² a b gives RMS gain ≤ M b. -/
lemma rms_frob_le {a b : ℕ} (ha : 0 < a) (A : Fin a → Fin b → ℝ) (v : Fin b → ℝ) {M : ℝ} (hM : 0 ≤ M)
    (hA : ∑ i, ∑ j, A i j ^ 2 ≤ M ^ 2 * (a * b)) : rms (fun i => ∑ j, A i j * v j) ≤ M * b * rms v := by
  refine (rms_matVec_le ha A v).trans (mul_le_mul_of_nonneg_right ?_ (rms_nonneg v))
  have ha' : (0 : ℝ) < a := Nat.cast_pos.2 ha
  refine Real.sqrt_le_iff.2 ⟨by positivity, ?_⟩
  rw [div_le_iff₀ ha']
  have hb : (0 : ℝ) ≤ b := Nat.cast_nonneg b
  calc (∑ i, ∑ j, A i j ^ 2) * b ≤ M ^ 2 * (a * b) * b := mul_le_mul_of_nonneg_right hA hb
    _ = (M * b) ^ 2 * a := by ring

/-- Cauchy–Schwarz for a dot product. -/
lemma abs_dot_le (a u : Fin w → ℝ) {M : ℝ} (hM : 0 ≤ M) (ha : ∑ j, a j ^ 2 ≤ M ^ 2 * (1 * w)) :
    |∑ j, a j * u j| ≤ M * w * rms u := by
  have := rms_frob_le (a := 1) one_pos (fun _ j => a j) u hM (by simpa using ha)
  simpa [rms_fin_one] using this

end Rms

section Kurt

lemma kurt_ge_one {w : ℕ} (v : Fin w → ℝ) (hv : rms v ≠ 0) : 1 ≤ kurt v := by
  have hr : 0 < rms v := lt_of_le_of_ne (rms_nonneg v) (Ne.symm hv)
  have hw : 0 < w := by
    rcases Nat.eq_zero_or_pos w with rfl | h
    · simp [rms] at hv
    · exact h
  have hw' : (0 : ℝ) < w := Nat.cast_pos.2 hw
  have h4 : rms v ^ 4 = ((∑ i, v i ^ 2) / w) ^ 2 := by
    rw [← rms_sq]
    ring
  have hpos : 0 < rms v ^ 4 := by positivity
  have hcs := sq_sum_le_card_mul_sum_sq (s := (univ : Finset (Fin w))) (f := fun i => v i ^ 2)
  simp only [card_univ, Fintype.card_fin, ← pow_mul] at hcs
  unfold kurt
  rw [le_div_iff₀ hpos, one_mul, h4, div_pow, div_le_div_iff₀ (by positivity) hw']
  norm_num at hcs
  nlinarith

lemma sum_sq_of_rms {w : ℕ} (hw : 0 < w) {v : Fin w → ℝ} (hv : rms v = 1) : ∑ i, v i ^ 2 = w := by
  have := rms_sq v
  rw [hv, eq_div_iff (Nat.cast_pos.2 hw).ne'] at this
  linarith

lemma sum_pow4_of_kurt {w : ℕ} {v : Fin w → ℝ} (hv : rms v = 1) {K : ℝ} (hK : kurt v ≤ K) :
    ∑ i, v i ^ 4 ≤ K * w := by
  have hw : 0 < w := by
    rcases Nat.eq_zero_or_pos w with rfl | h
    · simp [rms] at hv
    · exact h
  rw [kurt, hv, one_pow, div_one, div_le_iff₀ (Nat.cast_pos.2 hw)] at hK
  linarith

lemma one_le_of_kurt {w : ℕ} {v : Fin w → ℝ} (hv : rms v = 1) {K : ℝ} (hK : kurt v ≤ K) : 1 ≤ K :=
  (kurt_ge_one v (by
    rw [hv]
    norm_num)).trans hK

lemma sum_min_sq_ge {w : ℕ} (hw : 0 < w) (v : Fin w → ℝ) (hv : rms v = 1) {K : ℝ} (hK : kurt v ≤ K) :
    1 / (4 * K) ≤ (∑ i, min (v i ^ 2) 1) / w := by
  have hK1 := one_le_of_kurt hv hK
  have hK0 : 0 < K := by linarith
  have h2 := sum_sq_of_rms hw hv
  have h4 := sum_pow4_of_kurt hv hK
  have hw' : (0 : ℝ) < w := Nat.cast_pos.2 hw
  set u : ℝ := 1 / K with hu
  have huK : u * K = 1 := by
    rw [hu]
    field_simp
  have hu1 : u ≤ 1 := by
    rw [hu, div_le_one hK0]
    exact hK1
  have hu0 : 0 < u := by positivity
  have pt : ∀ i, u * v i ^ 2 - u ^ 2 / 4 * v i ^ 4 ≤ min (v i ^ 2) 1 := by
    intro i
    have ha : 0 ≤ v i ^ 2 := sq_nonneg _
    have hp : v i ^ 4 = (v i ^ 2) ^ 2 := by ring
    rw [hp]
    rcases le_total (v i ^ 2) 1 with h | h
    · rw [min_eq_left h]
      nlinarith [mul_nonneg ha (sub_nonneg.2 hu1), sq_nonneg (u * v i ^ 2)]
    · rw [min_eq_right h]
      nlinarith [sq_nonneg (1 - u * v i ^ 2 / 2)]
  have hsum : u * ∑ i, v i ^ 2 - u ^ 2 / 4 * ∑ i, v i ^ 4 ≤ ∑ i, min (v i ^ 2) 1 := by
    rw [mul_sum, mul_sum, ← sum_sub_distrib]
    exact sum_le_sum fun i _ => pt i
  rw [le_div_iff₀ hw']
  have hu2 : 0 ≤ u ^ 2 / 4 := by positivity
  have hq : u ^ 2 / 4 * ∑ i, v i ^ 4 ≤ u ^ 2 / 4 * (K * w) := mul_le_mul_of_nonneg_left h4 hu2
  have : 1 / (4 * K) = u / 4 := by
    rw [hu]
    field_simp
  rw [this]
  nlinarith [mul_pos hu0 hw']

lemma adamL_ge {w : ℕ} (hw : 0 < w) (y : Fin w → ℝ) (hy : rms y = 1) {K ε : ℝ} (hε : 0 < ε)
    (hK : kurt y ≤ K) : 1 / (2 * (Real.sqrt (2 * K) + ε)) ≤ adamL ε y := by
  have hK1 := one_le_of_kurt hy hK
  have hK0 : 0 < 2 * K := by linarith
  have h2 := sum_sq_of_rms hw hy
  have h4 := sum_pow4_of_kurt hy hK
  have hw' : (0 : ℝ) < w := Nat.cast_pos.2 hw
  set T : ℝ := Real.sqrt (2 * K) with hT
  have hT0 : 0 < T := Real.sqrt_pos.2 hK0
  have hTε : 0 < T + ε := by positivity
  have pt : ∀ j, (y j ^ 2 - y j ^ 4 / (2 * K)) / (T + ε) ≤ y j ^ 2 / (|y j| + ε) := by
    intro j
    have hj : 0 < |y j| + ε := by positivity
    rcases le_or_gt (y j ^ 2) (2 * K) with h | h
    · have hle : |y j| ≤ T := Real.abs_le_sqrt h
      calc (y j ^ 2 - y j ^ 4 / (2 * K)) / (T + ε) ≤ y j ^ 2 / (T + ε) :=
            div_le_div_of_nonneg_right (by have : 0 ≤ y j ^ 4 / (2 * K) := by positivity
                                           linarith) hTε.le
        _ ≤ y j ^ 2 / (|y j| + ε) := div_le_div_of_nonneg_left (sq_nonneg _) hj (by linarith)
    · have : y j ^ 2 - y j ^ 4 / (2 * K) ≤ 0 := by
        rw [sub_nonpos, le_div_iff₀ hK0]
        nlinarith [sq_nonneg (y j)]
      exact (div_nonpos_of_nonpos_of_nonneg this hTε.le).trans (by positivity)
  have hsum : ∑ j, (y j ^ 2 - y j ^ 4 / (2 * K)) / (T + ε) ≤ ∑ j, y j ^ 2 / (|y j| + ε) :=
    sum_le_sum fun j _ => pt j
  have e : ∑ j, (y j ^ 2 - y j ^ 4 / (2 * K)) / (T + ε) = (w - (∑ j, y j ^ 4) / (2 * K)) / (T + ε) := by
    rw [← sum_div, sum_sub_distrib, ← sum_div, h2]
  have hhalf : (w : ℝ) / 2 ≤ w - (∑ j, y j ^ 4) / (2 * K) := by
    have : (∑ j, y j ^ 4) / (2 * K) ≤ w / 2 := by
      rw [div_le_iff₀ hK0]
      nlinarith
    linarith
  have hlow : (w : ℝ) / 2 / (T + ε) ≤ ∑ j, y j ^ 2 / (|y j| + ε) :=
    (div_le_div_of_nonneg_right hhalf hTε.le).trans (e ▸ hsum)
  unfold adamL
  rw [le_div_iff₀ hw']
  calc 1 / (2 * (T + ε)) * w = w / 2 / (T + ε) := by
        field_simp
    _ ≤ _ := hlow

end Kurt

section Dphi

/-- Markov for the fourth power: entries above `M` are few. -/
lemma pow4_mul_card_le {w : ℕ} (h : Fin w → ℝ) {M : ℝ} (hM : 0 ≤ M) :
    M ^ 4 * ((univ.filter fun i => M < |h i|).card : ℝ) ≤ ∑ i, h i ^ 4 := by
  calc M ^ 4 * ((univ.filter fun i => M < |h i|).card : ℝ)
      = ∑ _i ∈ univ.filter fun i => M < |h i|, M ^ 4 := by simp [mul_comm]
    _ ≤ ∑ i ∈ univ.filter fun i => M < |h i|, h i ^ 4 := by
        refine sum_le_sum fun i hi => ?_
        have hi' : M < |h i| := (mem_filter.1 hi).2
        calc M ^ 4 ≤ |h i| ^ 4 := pow_le_pow_left₀ hM hi'.le 4
          _ = h i ^ 4 := by rw [pow_abs, abs_of_nonneg (by positivity)]
    _ ≤ ∑ i, h i ^ 4 :=
        sum_le_sum_of_subset_of_nonneg (filter_subset _ _) fun i _ _ => by positivity

/-- A vector with RMS at least `b` and fourth moment at most `K` has a fraction `b⁴ / (4K)` of entries with
    `b² / 2 ≤ Δᵢ²`. -/
lemma card_large_le {w : ℕ} (hw : 0 < w) {b K : ℝ} (hb0 : 0 < b) (hK : 0 < K) (Δ : Fin w → ℝ)
    (hb : b ≤ rms Δ) (h4 : (∑ i, Δ i ^ 4) / w ≤ K) :
    b ^ 4 / (4 * K) * w ≤ ((univ.filter fun i => b ^ 2 / 2 ≤ Δ i ^ 2).card : ℝ) := by
  have hw' : (0 : ℝ) < w := Nat.cast_pos.2 hw
  set G := univ.filter fun i => b ^ 2 / 2 ≤ Δ i ^ 2 with hG
  have hS2 : b ^ 2 * w ≤ ∑ i, Δ i ^ 2 := by
    have := pow_le_pow_left₀ hb0.le hb 2
    rw [rms_sq, le_div_iff₀ hw'] at this
    exact this
  have hnot : ∑ i ∈ univ.filter fun i => ¬ b ^ 2 / 2 ≤ Δ i ^ 2, Δ i ^ 2 ≤ w * (b ^ 2 / 2) := by
    refine (sum_le_card_nsmul _ _ (b ^ 2 / 2) fun i hi => (not_le.1 (mem_filter.1 hi).2).le).trans ?_
    rw [nsmul_eq_mul]
    refine mul_le_mul_of_nonneg_right ?_ (by positivity)
    exact_mod_cast (card_filter_le _ _).trans (by simp)
  have hGsum : w * (b ^ 2 / 2) ≤ ∑ i ∈ G, Δ i ^ 2 := by
    have := sum_filter_add_sum_filter_not univ (fun i => b ^ 2 / 2 ≤ Δ i ^ 2) fun i => Δ i ^ 2
    linarith
  have hcs := sq_sum_le_card_mul_sum_sq (s := G) (f := fun i => Δ i ^ 2)
  have h4G : ∑ i ∈ G, (Δ i ^ 2) ^ 2 ≤ K * w := by
    calc ∑ i ∈ G, (Δ i ^ 2) ^ 2 ≤ ∑ i, (Δ i ^ 2) ^ 2 :=
          sum_le_sum_of_subset_of_nonneg (filter_subset _ _) fun i _ _ => by positivity
      _ = ∑ i, Δ i ^ 4 := by simp only [← pow_mul]
      _ ≤ K * w := by rwa [div_le_iff₀ hw'] at h4
  have hlow : (w * (b ^ 2 / 2)) ^ 2 ≤ (∑ i ∈ G, Δ i ^ 2) ^ 2 :=
    pow_le_pow_left₀ (by positivity) hGsum 2
  have hcard : (0 : ℝ) ≤ G.card := Nat.cast_nonneg _
  rw [div_mul_eq_mul_div, div_le_iff₀ (by positivity)]
  have : w * (b ^ 4 * w) ≤ w * (G.card * (4 * K)) := by
    nlinarith [mul_le_mul_of_nonneg_left h4G hcard]
  exact le_of_mul_le_mul_left this hw'

/-- The positive gap of a strictly increasing continuous `φ` across a window `[x, x + δ]` or `[x - δ, x]`, uniformly
    for `x` in a compact interval. -/
lemma exists_gap {φ : ℝ → ℝ} (hφ : StrictMono φ) (hc : Continuous φ) {δ : ℝ} (hδ : 0 < δ) (M : ℝ) (hM : 0 ≤ M) :
    ∃ η > 0, ∀ x, |x| ≤ M → η ≤ φ (x + δ) - φ x ∧ η ≤ φ x - φ (x - δ) := by
  let m : ℝ → ℝ := fun x => min (φ (x + δ) - φ x) (φ x - φ (x - δ))
  have hm : Continuous m := by
    unfold m
    fun_prop
  obtain ⟨x₀, hx₀, hmin⟩ := (isCompact_Icc (a := -M) (b := M)).exists_isMinOn
    ⟨0, by constructor <;> linarith⟩ hm.continuousOn
  have hpos : 0 < m x₀ :=
    lt_min (sub_pos.2 (hφ (by linarith))) (sub_pos.2 (hφ (by linarith)))
  refine ⟨m x₀, hpos, fun x hx => ?_⟩
  have := hmin (show x ∈ Set.Icc (-M) M from abs_le.1 hx)
  exact ⟨this.trans (min_le_left _ _), this.trans (min_le_right _ _)⟩

private lemma rms_dphi_ge_aux {φ : ℝ → ℝ} (hφ : StrictMono φ) (hc : Continuous φ) {b K : ℝ} (hb : 0 < b)
    (hK : 0 < K) :
    ∃ c > 0, ∀ (w : ℕ) (h Δ : Fin w → ℝ), 0 < w → b ≤ rms Δ → (∑ i, h i ^ 4) / w ≤ K →
      (∑ i, Δ i ^ 4) / w ≤ K → c ≤ rms fun i => φ (h i + Δ i) - φ (h i) := by
  set β : ℝ := b ^ 4 / (4 * K) with hβ
  have hβ0 : 0 < β := by positivity
  set M : ℝ := 2 * K / β + 1 with hM
  have hM1 : 1 ≤ M := by
    have : 0 ≤ 2 * K / β := by positivity
    linarith
  have hM4 : 2 * K / β ≤ M ^ 4 := by
    have : M ≤ M ^ 4 := by
      calc M = M * 1 * 1 * 1 := by ring
        _ ≤ M * M * M * M := by gcongr
        _ = M ^ 4 := by ring
    linarith
  obtain ⟨η, hη, hgap⟩ := exists_gap hφ hc (half_pos hb) M (by linarith)
  refine ⟨Real.sqrt (β / 2 * η ^ 2), Real.sqrt_pos.2 (by positivity), fun w h Δ hw hΔ hh hΔ4 => ?_⟩
  have hw' : (0 : ℝ) < w := Nat.cast_pos.2 hw
  set G := univ.filter fun i => b ^ 2 / 2 ≤ Δ i ^ 2 with hG
  set good := G.filter fun i => |h i| ≤ M with hgood
  have hGc : β * w ≤ G.card := card_large_le hw hb hK Δ hΔ hΔ4
  have hbad : (G.filter fun i => ¬ |h i| ≤ M).card ≤ β * w / 2 := by
    have hsub : (G.filter fun i => ¬ |h i| ≤ M) ⊆ univ.filter fun i => M < |h i| := fun i hi => by
      simp only [mem_filter, mem_univ, true_and, not_le] at hi ⊢
      exact hi.2
    have h1 : ((G.filter fun i => ¬ |h i| ≤ M).card : ℝ) ≤ (univ.filter fun i => M < |h i|).card := by
      exact_mod_cast card_le_card hsub
    have h2 := pow4_mul_card_le h (M := M) (by linarith)
    rw [div_le_iff₀ hw'] at hh
    have hM4' : 2 * K ≤ M ^ 4 * β := by
      rwa [div_le_iff₀ hβ0] at hM4
    have hM0 : 0 < M ^ 4 := by positivity
    have : M ^ 4 * ((G.filter fun i => ¬ |h i| ≤ M).card : ℝ) ≤ M ^ 4 * (β * w / 2) := by
      nlinarith [mul_le_mul_of_nonneg_left h1 hM0.le]
    exact le_of_mul_le_mul_left this hM0
  have hcount : β * w / 2 ≤ good.card := by
    have := card_filter_add_card_filter_not (s := G) fun i => |h i| ≤ M
    have : (good.card : ℝ) + (G.filter fun i => ¬ |h i| ≤ M).card = G.card := by exact_mod_cast this
    linarith
  have hgoodη : ∀ i ∈ good, η ^ 2 ≤ (φ (h i + Δ i) - φ (h i)) ^ 2 := by
    intro i hi
    obtain ⟨hiG, hiM⟩ := mem_filter.1 hi
    have hΔi : b / 2 ≤ |Δ i| := by
      by_contra hlt
      have habs : |Δ i| < b / 2 := not_le.1 hlt
      have := (mem_filter.1 hiG).2
      nlinarith [abs_nonneg (Δ i), sq_abs (Δ i)]
    obtain ⟨g1, g2⟩ := hgap (h i) hiM
    rcases le_abs'.1 hΔi with hneg | hpos
    · have := hφ.monotone (show h i + Δ i ≤ h i - b / 2 by linarith)
      have h3 : η ≤ -(φ (h i + Δ i) - φ (h i)) := by linarith
      nlinarith
    · have := hφ.monotone (show h i + b / 2 ≤ h i + Δ i by linarith)
      have h3 : η ≤ φ (h i + Δ i) - φ (h i) := by linarith
      nlinarith
  have hX : (good.card : ℝ) * η ^ 2 ≤ ∑ i, (φ (h i + Δ i) - φ (h i)) ^ 2 := by
    calc (good.card : ℝ) * η ^ 2 = ∑ _i ∈ good, η ^ 2 := by simp
      _ ≤ ∑ i ∈ good, (φ (h i + Δ i) - φ (h i)) ^ 2 := sum_le_sum hgoodη
      _ ≤ _ := sum_le_sum_of_subset_of_nonneg (subset_univ _) fun i _ _ => sq_nonneg _
  unfold rms
  refine Real.sqrt_le_sqrt ?_
  rw [le_div_iff₀ hw']
  nlinarith [mul_le_mul_of_nonneg_right hcount (sq_nonneg η)]

lemma rms_dphi_ge {φ : ℝ → ℝ} (hφ : StrictMono φ) (hc : Continuous φ) {b K : ℝ} (hb : 0 < b) :
    ∃ c > 0, ∀ (w : ℕ) (h Δ : Fin w → ℝ), 0 < w → b ≤ rms Δ → (∑ i, h i ^ 4) / w ≤ K →
      (∑ i, Δ i ^ 4) / w ≤ K → c ≤ rms fun i => φ (h i + Δ i) - φ (h i) := by
  obtain ⟨c, hc0, hcK⟩ := rms_dphi_ge_aux hφ hc hb (K := max K 1) (by positivity)
  exact ⟨c, hc0, fun w h Δ hw hΔ hh hΔ4 =>
    hcK w h Δ hw hΔ (hh.trans (le_max_left _ _)) (hΔ4.trans (le_max_left _ _))⟩

end Dphi


section Adam

lemma adamDir_mul_self {ε : ℝ} (t y : ℝ) : adamDir ε (t * y) * y = t * (y ^ 2 / (|t * y| + ε)) := by
  unfold adamDir
  ring

lemma abs_sum_adamDir_ge {w : ℕ} {ε : ℝ} (hε : 0 < ε) (t : ℝ) (y : Fin w → ℝ) :
    min |t| 1 * ∑ j, y j ^ 2 / (|y j| + ε) ≤ |∑ j, adamDir ε (t * y j) * y j| := by
  simp only [adamDir_mul_self, ← mul_sum, abs_mul]
  have hS : 0 ≤ ∑ j, y j ^ 2 / (|t| * |y j| + ε) :=
    sum_nonneg fun j _ => div_nonneg (sq_nonneg _) (by positivity)
  rw [abs_of_nonneg hS, mul_sum, mul_sum]
  refine sum_le_sum fun j _ => ?_
  have hj : 0 < |y j| + ε := by positivity
  have hj' : 0 < |t| * |y j| + ε := by positivity
  rw [← mul_div_assoc, ← mul_div_assoc, div_le_div_iff₀ hj hj']
  have key : min |t| 1 * (|t| * |y j| + ε) ≤ |t| * (|y j| + ε) := by
    rcases le_total |t| 1 with h | h
    · rw [min_eq_left h]
      nlinarith [mul_nonneg (mul_nonneg (abs_nonneg t) (sub_nonneg.2 h)) (abs_nonneg (y j))]
    · rw [min_eq_right h]
      nlinarith [mul_nonneg (sub_nonneg.2 h) hε.le]
  nlinarith [mul_le_mul_of_nonneg_left key (sq_nonneg (y j))]

lemma abs_sum_adamDir_le {w : ℕ} {ε : ℝ} (hε : 0 < ε) (t : ℝ) (y : Fin w → ℝ) :
    |∑ j, adamDir ε (t * y j) * y j| ≤ ∑ j, |y j| := by
  refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun j _ => ?_)
  have hd : |adamDir ε (t * y j)| ≤ 1 := by
    unfold adamDir
    rw [abs_div, abs_of_pos (by positivity : 0 < |t * y j| + ε), div_le_one (by positivity)]
    linarith
  rw [abs_mul]
  exact mul_le_of_le_one_left (abs_nonneg _) hd

lemma Opt.dir_smul (o : Opt) {κ : ℝ} (hκ : 0 < κ) (ε₀ r g : ℝ) : o.dir ε₀ (κ * r) (κ * g) = o.dir ε₀ r g := by
  cases o
  · simp [Opt.dir, mul_div_mul_left _ _ hκ.ne']
  · simp only [Opt.dir, adamDir]
    rw [abs_mul, abs_of_pos hκ, ← mul_assoc, mul_comm ε₀ κ, mul_assoc, ← mul_add, mul_div_mul_left _ _ hκ.ne']

end Adam

section Order

lemma lexMax_of_reject {ι : Type*} {A B : Set (ι → ℝ)} {o : List ι} {y : ι → ℝ} (hAB : A ⊆ B) (hy : y ∈ A)
    (hrej : ∀ (j : ℕ) (hj : j < o.length), ∀ p ∈ B, (∀ i ∈ o.take j, p i = y i) → p o[j] ≤ y o[j]) :
    LexMax A o y ∧ LexMax B o y :=
  ⟨⟨hy, fun j hj p hp => hrej j hj p (hAB hp)⟩, ⟨hAB hy, hrej⟩⟩

lemma half_lt_length_flatMap {α β : Type*} {f g : α → β} {L : List α} {j : ℕ}
    (hj : j < (L.flatMap fun a => [f a, g a]).length) : j / 2 < L.length := by
  simp at hj
  omega

lemma getElem_flatMap_pair {α β : Type*} (f g : α → β) (L : List α) (j : ℕ)
    (hj : j < (L.flatMap fun a => [f a, g a]).length) :
    (L.flatMap fun a => [f a, g a])[j] =
      if j % 2 = 0 then f (L[j / 2]'(half_lt_length_flatMap hj)) else g (L[j / 2]'(half_lt_length_flatMap hj)) := by
  induction L generalizing j with
  | nil => simp at hj
  | cons a t ih =>
    match j, hj with
    | 0, _ => simp
    | 1, _ => simp
    | j + 2, hj =>
      have hj' : j < (t.flatMap fun a => [f a, g a]).length := by
        simp at hj ⊢
        omega
      simp only [List.flatMap_cons, List.cons_append, List.nil_append, List.getElem_cons_succ]
      rw [ih j hj']
      have : (j + 2) / 2 = j / 2 + 1 := by omega
      simp [this, Nat.add_mod_right]

lemma length_order (k : ℕ) : (order k).length = 2 * (k + 1) := by
  simp [order, List.length_flatMap]
  omega

lemma half_lt_order {k j : ℕ} (hj : j < (order k).length) : j / 2 < k + 1 := by
  rw [length_order] at hj
  omega

lemma order_getElem {k j : ℕ} (hj : j < (order k).length) :
    (order k)[j] = (⟨j / 2, half_lt_order hj⟩, if j % 2 = 0 then Kind.sigma else Kind.mu) := by
  refine (getElem_flatMap_pair (fun l : Fin (k + 1) => ((l, Kind.sigma) : Coord k))
    (fun l => (l, Kind.mu)) (List.finRange (k + 1)) j hj).trans ?_
  split_ifs <;> simp [List.getElem_finRange]

lemma rank_getElem {k j : ℕ} (hj : j < (order k).length) : rank (order k)[j] = j := by
  rw [order_getElem hj]
  unfold rank
  split_ifs <;> simp_all <;> omega

lemma mem_take_of_rank_lt {k j : ℕ} (_hj : j ≤ (order k).length) {i : Coord k} (hi : rank i < j) :
    i ∈ (order k).take j := by
  obtain ⟨l, c⟩ := i
  have hr : rank (l, c) < (order k).length := by
    have := l.isLt
    rw [length_order]
    unfold rank
    split_ifs <;> omega
  have hi' : (order k)[rank (l, c)] = (l, c) := by
    rw [order_getElem hr]
    cases c
    · simp [rank]
    · simp [rank, Prod.ext_iff, Fin.ext_iff]
      omega
  rw [List.mem_iff_getElem]
  exact ⟨rank (l, c), by
    simp [List.length_take]
    omega, by rw [List.getElem_take, hi']⟩

end Order

end TensorEngine.Soundness
