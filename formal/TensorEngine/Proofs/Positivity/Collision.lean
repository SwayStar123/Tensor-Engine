/- P519: the collision mass C = Σ p² of a causal softmax row of K = q + 1 visible keys, for any scores (no
   independence among them): 1/K ≤ C ≤ 1, C ≤ 1/K + (centred score energy)/log²(K+1), C ≤ (centred tilt)/K². With
   values independent of the scores, orthogonal of second moment τ², E attend² = τ² E C; so the effective count
   1/E C is Θ(K) for bounded K, for centred score RMS O(log(K+1)/K), or for a bounded average centred exponential
   moment, and there the output's mean square is Θ(the values' / K). -/
import Mathlib.Analysis.Convex.SpecificFunctions.Basic
import TensorEngine.Proofs.Common
import TensorEngine.Proofs.Linear
import TensorEngine.Proofs.Positivity.Attention
import TensorEngine.Proofs.RuleBundles.AttendSpread

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Positivity.Collision

open Ops TensorEngine.Rules.Bundles

variable {T n : ℕ}

/-- The visible-key count K = q + 1. -/
def count (q : Fin T) : ℝ := ((q : ℕ) : ℝ) + 1

/-- The sum over visible keys. -/
def vsum (q : Fin T) (s : Fin T → ℝ) : ℝ := ∑ i, if i ≤ q then s i else 0

/-- The score centred at its visible mean. -/
def centered (q : Fin T) (s : Fin T → ℝ) (i : Fin T) : ℝ := s i - vsum q s / count q

/-- Σ_visible x², the centred scores' energy (K times the row's variance). -/
def energy (q : Fin T) (s : Fin T → ℝ) : ℝ := vsum q fun i => centered q s i ^ 2

/-- Σ_visible e^{2x}, the centred scores' exponential tilt. -/
def tilt (q : Fin T) (s : Fin T → ℝ) : ℝ := vsum q fun i => Real.exp (centered q s i) ^ 2

/-- C = Σ p², the row's collision mass. -/
def collision (q : Fin T) (s : Fin T → ℝ) : ℝ := ∑ i, causalSoftmaxRow q s i ^ 2

theorem count_pos (q : Fin T) : 0 < count q := by
  unfold count
  positivity

/-- The centred energy is at most the raw visible second moment: a bound on the uncentred scores suffices. -/
theorem energy_le_raw (q : Fin T) (s : Fin T → ℝ) : energy q s ≤ vsum q fun i => s i ^ 2 := by
  have hd := masked_sq_dev q s 0
  simp only [sub_zero] at hd
  have e : energy q s = ∑ k, (if k ≤ q then (s k - (∑ j, if j ≤ q then s j else 0) / (((q : ℕ) : ℝ) + 1)) ^ 2
      else 0) := by
    unfold energy centered vsum count
    rfl
  rw [e]
  unfold vsum
  rw [hd]
  exact le_add_of_nonneg_right (by positivity)

/-- |e^x - 1| / D ≤ |x| / log(K+1) where e^x ≤ D and K ≤ D. -/
private lemma chord {K D x : ℝ} (hk : 0 < K) (hd : K ≤ D) (he : Real.exp x ≤ D) :
    ((Real.exp x - 1) / D) ^ 2 ≤ x ^ 2 / Real.log (K + 1) ^ 2 := by
  set L := Real.log (K + 1) with hLdef
  have hl : 0 < L := Real.log_pos (by linarith)
  have hd' : 0 < D := hk.trans_le hd
  suffices h : |Real.exp x - 1| * L ≤ |x| * D by
    rw [div_pow, div_le_div_iff₀ (by positivity) (pow_pos hl 2)]
    have h2 := pow_le_pow_left₀ (by positivity) h 2
    simpa only [mul_pow, sq_abs] using h2
  rcases le_total x 0 with hx | hx
  · have hL : L ≤ K := by
      have h := Real.log_le_sub_one_of_pos (show 0 < K + 1 by linarith)
      linarith
    rw [abs_of_nonpos (sub_nonpos.mpr (Real.exp_le_one_iff.mpr hx)), abs_of_nonpos hx]
    have h1 : -(Real.exp x - 1) ≤ -x := by linarith [Real.add_one_le_exp x]
    exact mul_le_mul h1 (hL.trans hd) hl.le (neg_nonneg.mpr hx)
  rw [abs_of_nonneg (sub_nonneg.mpr (Real.one_le_exp_iff.mpr hx)), abs_of_nonneg hx]
  rcases le_total L x with h | h
  · rw [mul_comm x]
    exact mul_le_mul (by linarith) h hl.le hd'.le
  -- convexity of exp on [0, L]: e^x ≤ (x/L) e^L + (1 - x/L)
  have hj := convexOn_exp.2 (Set.mem_univ L) (Set.mem_univ (0 : ℝ))
    (div_nonneg hx hl.le) (sub_nonneg.mpr ((div_le_one hl).mpr h)) (by ring)
  have hL : Real.exp L = K + 1 := Real.exp_log (by linarith)
  simp only [smul_eq_mul, mul_zero, add_zero, div_mul_cancel₀ _ hl.ne', Real.exp_zero, hL, mul_one] at hj
  have hu : (Real.exp x - 1) * L ≤ x * K := by
    have e : x / L * (K + 1) + (1 - x / L) = 1 + x / L * K := by ring
    rw [e] at hj
    have : (Real.exp x - 1) ≤ x / L * K := by linarith
    calc (Real.exp x - 1) * L ≤ x / L * K * L := mul_le_mul_of_nonneg_right this hl.le
      _ = x * K := by field_simp
  exact hu.trans (mul_le_mul_of_nonneg_left hd hx)

private lemma centered_den (q : Fin T) (s : Fin T → ℝ) :
    count q ≤ vsum q (fun i => Real.exp (centered q s i)) ∧
      ∀ i, i ≤ q → causalSoftmaxRow q s i = Real.exp (centered q s i) / vsum q (fun j => Real.exp (centered q s j)) := by
  set m := vsum q s / count q with hm
  have hk := count_pos q
  have hsum : vsum q (centered q s) = 0 := by
    have e : vsum q (centered q s) = vsum q s - (∑ i : Fin T, if i ≤ q then (1 : ℝ) else 0) * m := by
      unfold vsum
      rw [sum_mul, ← sum_sub_distrib]
      refine sum_congr rfl fun i _ => ?_
      by_cases hi : i ≤ q <;> simp [hi, centered, hm, vsum]
    rw [e, sum_ite_le_one]
    change vsum q s - count q * (vsum q s / count q) = 0
    rw [mul_div_cancel₀ _ hk.ne', sub_self]
  constructor
  · calc count q = vsum q (centered q s) + ∑ i : Fin T, (if i ≤ q then (1 : ℝ) else 0) := by
          rw [hsum, zero_add, sum_ite_le_one]
          rfl
      _ ≤ vsum q (fun i => Real.exp (centered q s i)) := by
          unfold vsum
          rw [← sum_add_distrib]
          refine sum_le_sum fun i _ => ?_
          by_cases hi : i ≤ q
          · simpa [hi, add_comm] using Real.add_one_le_exp (centered q s i)
          · simp [hi]
  · intro i hi
    have hD : vsum q (fun j => Real.exp (centered q s j)) = vsum q (fun j => Real.exp (s j)) / Real.exp m := by
      unfold vsum
      rw [sum_div]
      refine sum_congr rfl fun j _ => ?_
      by_cases hj : j ≤ q <;> simp [hj, centered, hm, Real.exp_sub]
    rw [causalSoftmaxRow_eq, ite_eq_left_of_eq_true _ _ (eq_true hi), hD]
    change Real.exp (s i) / vsum q (fun j => Real.exp (s j)) = _
    rw [centered, ← hm, Real.exp_sub, div_div_div_cancel_right₀ (Real.exp_pos m).ne']

/-- **Collision bounds**, for any scores: 1/K ≤ C ≤ 1, C ≤ 1/K + energy / log²(K+1), C ≤ tilt / K². -/
theorem collision_bounds (q : Fin T) (s : Fin T → ℝ) :
    1 / count q ≤ collision q s ∧ collision q s ≤ 1 ∧
      collision q s ≤ 1 / count q + energy q s / Real.log (count q + 1) ^ 2 ∧
      collision q s ≤ tilt q s / count q ^ 2 := by
  set K := count q with hKdef
  set p := causalSoftmaxRow q s with hpdef
  set D := vsum q fun i => Real.exp (centered q s i) with hDdef
  set a := 1 / D with hadef
  have hk : 0 < K := count_pos q
  obtain ⟨hd, he⟩ := centered_den q s
  have hs : ∑ i, p i = 1 := causalSoftmaxRow_sum q s
  have hp : ∀ i, 0 ≤ p i := (causalSoftmaxRow_prob q s).1
  have hmasked : ∀ i, ¬ i ≤ q → p i = 0 := fun i hi => causalSoftmaxRow_masked q s i hi
  refine ⟨softmax_sum_sq_lower q s, ?_, ?_, ?_⟩
  · refine le_trans (sum_le_sum fun i _ => ?_) hs.le
    have h1 := prob_le_one p hp hs i
    nlinarith [hp i]
  · have hcount : ∑ i : Fin T, (if i ≤ q then (1 : ℝ) else 0) = K := sum_ite_le_one q
    have hlin : ∑ i, 2 * a * p i = 2 * a := by rw [← mul_sum, hs, mul_one]
    have hdev : collision q s - 2 * a + K * a ^ 2 ≤ energy q s / Real.log (K + 1) ^ 2 := by
      have e : collision q s - 2 * a + K * a ^ 2 =
          ∑ i, (p i ^ 2 - 2 * a * p i + (if i ≤ q then (1 : ℝ) else 0) * a ^ 2) := by
        rw [sum_add_distrib, sum_sub_distrib, ← sum_mul, hlin, hcount]
        rfl
      rw [e]
      unfold energy vsum
      rw [sum_div]
      refine sum_le_sum fun i _ => ?_
      by_cases hi : i ≤ q
      · have hm : Real.exp (centered q s i) ≤ D := by
          have hf : ∀ j ∈ univ, 0 ≤ (if j ≤ q then Real.exp (centered q s j) else 0) := fun j _ => by
            split <;> positivity
          have := single_le_sum hf (mem_univ i)
          simp only [hi, ↓reduceIte] at this
          exact this
        rw [ite_eq_left_of_eq_true _ _ (eq_true hi), ite_eq_left_of_eq_true _ _ (eq_true hi), show p i ^ 2 - 2 * a * p i + 1 * a ^ 2 = (p i - a) ^ 2 by ring]
        have hpi : p i - a = (Real.exp (centered q s i) - 1) / D := by
          rw [sub_div, hadef, ← he i hi]
        rw [hpi]
        exact chord hk hd hm
      · simp [hi, hmasked i hi]
    have hmin : 2 * a - K * a ^ 2 ≤ 1 / K := by
      rw [le_div_iff₀ hk]
      nlinarith [sq_nonneg (K * a - 1)]
    linarith
  · unfold collision tilt vsum
    rw [sum_div]
    refine sum_le_sum fun i _ => ?_
    by_cases hi : i ≤ q
    · rw [ite_eq_left_of_eq_true _ _ (eq_true hi), he i hi, div_pow]
      exact div_le_div_of_nonneg_left (sq_nonneg _) (pow_pos hk 2) (pow_le_pow_left₀ hk.le hd 2)
    · simp [hi, causalSoftmaxRow_masked q s i hi]

variable {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]

/-- E C, the expected collision mass of row q of the scores z. -/
def mass (q : Fin T) (z : Ω → Fin T → ℝ) : ℝ := ∫ ω, collision q (z ω)

private lemma weightLp (q : Fin T) {z : Ω → Fin T → ℝ} (hz : AEMeasurable z volume) (j : Fin T) :
    MemLp (fun ω => causalSoftmaxRow q (z ω) j) 2 := by
  have hm := (measurable_causalSoftmaxRow q).comp_aemeasurable hz
  refine MemLp.of_bound ((measurable_pi_apply j).comp_aemeasurable hm).aestronglyMeasurable 1
    (ae_of_all _ fun ω => ?_)
  obtain ⟨h₀, h₁⟩ := causalSoftmaxRow_prob q (z ω)
  rw [Real.norm_eq_abs, abs_of_nonneg (h₀ j)]
  exact prob_le_one _ h₀ h₁ j

private lemma mass_int (q : Fin T) {z : Ω → Fin T → ℝ} (hz : AEMeasurable z volume) :
    Integrable fun ω => collision q (z ω) := by
  unfold collision
  exact integrable_finsetSum univ fun j _ => (weightLp q hz j).integrable_sq

theorem mass_bounds (q : Fin T) {z : Ω → Fin T → ℝ} (hz : AEMeasurable z volume) :
    1 / count q ≤ mass q z ∧ mass q z ≤ 1 := by
  constructor
  · simpa [mass] using integral_mono (integrable_const (1 / count q)) (mass_int q hz)
      fun ω => (collision_bounds q (z ω)).1
  · simpa [mass] using integral_mono (mass_int q hz) (integrable_const (1 : ℝ))
      fun ω => (collision_bounds q (z ω)).2.1

/-- E C ≤ 1/K + E[energy] / log²(K+1): no independence among the scores. -/
theorem mass_le_energy (q : Fin T) {z : Ω → Fin T → ℝ} (hz : AEMeasurable z volume)
    (hr : Integrable fun ω => energy q (z ω)) :
    mass q z ≤ 1 / count q + (∫ ω, energy q (z ω)) / Real.log (count q + 1) ^ 2 := by
  have h : mass q z ≤ ∫ ω, (1 / count q + energy q (z ω) / Real.log (count q + 1) ^ 2) :=
    integral_mono (mass_int q hz) ((integrable_const (1 / count q)).add
      (hr.div_const (Real.log (count q + 1) ^ 2))) fun ω => (collision_bounds q (z ω)).2.2.1
  rw [integral_add (integrable_const _) (hr.div_const _), integral_div (Real.log (count q + 1) ^ 2)] at h
  simpa using h

/-- E C ≤ E[tilt] / K². -/
theorem mass_le_tilt (q : Fin T) {z : Ω → Fin T → ℝ} (hz : AEMeasurable z volume)
    (ht : Integrable fun ω => tilt q (z ω)) : mass q z ≤ (∫ ω, tilt q (z ω)) / count q ^ 2 := by
  have h := integral_mono (mass_int q hz) (ht.div_const (count q ^ 2)) fun ω => (collision_bounds q (z ω)).2.2.2
  rwa [integral_div] at h

/-- **The output law**: values independent of the scores, orthogonal in L² with second moment τ², times a constant
    a: E attend(p, a v)² = (a τ)² E C. -/
theorem fresh_moment (q : Fin T) {z : Ω → Fin T → ℝ} (hz : AEMeasurable z volume) (v : Fin T → Ω → ℝ) (a τ : ℝ)
    (hr_v : ∀ i, MemLp (v i) 2) (hp_orth : ∀ i j, i ≠ j → ∫ ω, v i ω * v j ω = 0)
    (hp_var : ∀ i, ∫ ω, v i ω ^ 2 = τ ^ 2) (hp_fresh : IndepFun z (fun ω j => v j ω)) :
    (∫ ω, attend (causalSoftmaxRow q (z ω)) (fun j => a * v j ω) ^ 2) = (a * τ) ^ 2 * mass q z := by
  set P := fun j ω => causalSoftmaxRow q (z ω) j with hP
  set V : Fin 1 → Fin T → Ω → ℝ := fun _ => v with hV
  have hmeas : Measurable fun s : Fin T → ℝ => fun j => causalSoftmaxRow q s j := measurable_causalSoftmaxRow q
  have hi : IndepFun (fun ω j => V 0 j ω) (fun ω j => P j ω) :=
    (hp_fresh.symm.comp measurable_id hmeas : _)
  have h := linear_init_forward_identity_holds (Ω := Ω) 1 T a τ V P 0 hr_v (weightLp q hz) hp_orth hp_var hi
  have he : ∀ ω, attend (causalSoftmaxRow q (z ω)) (fun j => a * v j ω) =
      Ops.linear a (fun i j => V i j ω) (fun j => P j ω) 0 := fun ω => by
    rw [attend_eq, linear_apply, sum_mul]
    exact sum_congr rfl fun j _ => by simp only [hP, hV]; ring
  simp_rw [he]
  rw [h, mass]
  unfold collision
  rw [integral_finsetSum _ fun j _ => (weightLp q hz j).integrable_sq]
  simp only [hP]
  ring

/-- **Position-table values**: a lookup `Ops.linear a W e_{ids j}` of one row W of a table with iid centred entries of
    variance τ², at injective ids (no collision), independent of the scores: E attend² = (a τ)² E C. -/
theorem lookup_moment (q : Fin T) {z : Ω → Fin T → ℝ} (hz : AEMeasurable z volume) (W : Ω → Fin n → ℝ)
    (ids : Fin T → Fin n) (hd_ids : Function.Injective ids) (a τ : ℝ) (hr_W : ∀ i, MemLp (fun ω => W ω i) 2)
    (hp_iid : iIndepFun (fun i ω => W ω i)) (hp_mean : ∀ i, ∫ ω, W ω i = 0)
    (hp_var : ∀ i, ∫ ω, W ω i ^ 2 = τ ^ 2) (hp_fresh : IndepFun z W) :
    (∫ ω, attend (causalSoftmaxRow q (z ω))
      (fun j => Ops.linear a (fun _ : Fin 1 => W ω) (Pi.single (ids j) (1 : ℝ)) 0) ^ 2) =
      (a * τ) ^ 2 * mass q z := by
  have hi : IndepFun z (fun ω j => W ω (ids j)) :=
    hp_fresh.comp measurable_id (measurable_pi_iff.mpr fun j => measurable_pi_apply (ids j))
  have ho := uncorrelated_of_iIndepFun (fun i ω => W ω i) hr_W hp_iid hp_mean
  have e : ∀ ω j, Ops.linear a (fun _ : Fin 1 => W ω) (Pi.single (ids j) (1 : ℝ)) 0 = a * W ω (ids j) :=
    fun ω j => ((linear_lookup_identity_holds 1 n a (fun _ => W ω) 0 0 (ids j)).2.2 0).1
  simp_rw [e]
  exact fresh_moment q hz (fun j ω => W ω (ids j)) a τ (fun j => hr_W (ids j))
    (fun i j hij => ho _ _ (hd_ids.ne hij)) (fun j => hp_var (ids j)) hi

/-! ### The effective count along a ray: K ≤ B N^k, k the key-count exponent. -/

/-- The constant of the effective count's upper side. -/
def factor (B : ℝ) : ℝ := max B (1 + B ^ 2)

/-- The score regime: width-free keys (k = 0), centred score RMS O(log(K+1)/K)
    (E energy ≤ K (B log(K+1) / K)²), or a bounded average centred exponential moment (E tilt ≤ B K). -/
def Regime (k : ℚ) (B : ℝ) (q : Fin T) (z : Ω → Fin T → ℝ) : Prop :=
  k = 0 ∨
    ((Integrable fun ω => energy q (z ω)) ∧
      (∫ ω, energy q (z ω)) ≤ count q * (B * Real.log (count q + 1) / count q) ^ 2) ∨
    ((Integrable fun ω => tilt q (z ω)) ∧ (∫ ω, tilt q (z ω)) ≤ B * count q)

/-- **Effective count Θ(K)**: under any of the regimes, 1/K ≤ E C ≤ factor B / K. -/
theorem effective {k : ℚ} {N B : ℝ} (hB : 0 < B) (q : Fin T) {z : Ω → Fin T → ℝ}
    (hz : AEMeasurable z volume) (hd_K : count q ≤ B * N ^ (k : ℝ)) (hp_score : Regime k B q z) :
    1 / count q ≤ mass q z ∧ mass q z ≤ factor B / count q := by
  set K := count q with hKdef
  have hk : 0 < K := count_pos q
  have hf : B ≤ factor B := le_max_left _ _
  refine ⟨(mass_bounds q hz).1, ?_⟩
  rcases hp_score with h0 | ⟨hi, hs⟩ | ⟨hi, hs⟩
  · have hKB : K ≤ B := by simpa [h0] using hd_K
    exact (mass_bounds q hz).2.trans ((le_div_iff₀ hk).mpr (by linarith))
  · have hK1 : 1 ≤ K := by
      rw [hKdef, count]
      linarith [(Nat.cast_nonneg (q : ℕ) : (0 : ℝ) ≤ _)]
    have hl : 0 < Real.log (K + 1) := Real.log_pos (by linarith)
    have hE : (∫ ω, energy q (z ω)) / Real.log (K + 1) ^ 2 ≤ B ^ 2 / K := by
      rw [div_le_div_iff₀ (pow_pos hl 2) hk]
      calc (∫ ω, energy q (z ω)) * K ≤ K * (B * Real.log (K + 1) / K) ^ 2 * K := mul_le_mul_of_nonneg_right hs hk.le
        _ = B ^ 2 * Real.log (K + 1) ^ 2 := by field_simp
    refine (mass_le_energy q hz hi).trans ?_
    calc 1 / K + (∫ ω, energy q (z ω)) / Real.log (K + 1) ^ 2 ≤ 1 / K + B ^ 2 / K := by linarith
      _ = (1 + B ^ 2) / K := by ring
      _ ≤ factor B / K := div_le_div_of_nonneg_right (le_max_right _ _) hk.le
  · refine (mass_le_tilt q hz hi).trans ((div_le_div_of_nonneg_right hs (sq_nonneg _)).trans ?_)
    calc B * K / K ^ 2 = B / K := by field_simp
      _ ≤ factor B / K := div_le_div_of_nonneg_right hf hk.le

/-- **The attained attention output** of one channel of a position-table lookup fed directly to `attend` (one query
    row, no value or output projection): K = Θ(N^k), table value scale Θ(N^v) at injective ids, the scores
    independent of the table, and a score regime: E out² is Θ(N^(2 (v - k/2))) with explicit constants. -/
theorem attained {k v : ℚ} {N A B : ℝ} (hN : 0 < N) (hA : 0 < A) (hB : 0 < B) (q : Fin T)
    {z : Ω → Fin T → ℝ} (hz : AEMeasurable z volume)
    (hd_K : A * N ^ (k : ℝ) ≤ count q ∧ count q ≤ B * N ^ (k : ℝ)) (hp_score : Regime k B q z)
    (W : Ω → Fin n → ℝ) (ids : Fin T → Fin n) (hd_ids : Function.Injective ids) (a τ : ℝ)
    (hr_W : ∀ i, MemLp (fun ω => W ω i) 2) (hp_iid : iIndepFun (fun i ω => W ω i))
    (hp_mean : ∀ i, ∫ ω, W ω i = 0) (hp_var : ∀ i, ∫ ω, W ω i ^ 2 = τ ^ 2) (hp_fresh : IndepFun z W)
    (hd_v : A * (N ^ (v : ℝ)) ^ 2 ≤ (a * τ) ^ 2 ∧ (a * τ) ^ 2 ≤ B * (N ^ (v : ℝ)) ^ 2) :
    let E := ∫ ω, attend (causalSoftmaxRow q (z ω))
      (fun j => Ops.linear a (fun _ : Fin 1 => W ω) (Pi.single (ids j) (1 : ℝ)) 0) ^ 2
    A / B * (N ^ ((v - k / 2 : ℚ) : ℝ)) ^ 2 ≤ E ∧ E ≤ B * factor B / A * (N ^ ((v - k / 2 : ℚ) : ℝ)) ^ 2 := by
  have hN' : 0 < N := hN
  have hk : 0 < count q := count_pos q
  have hf : 0 < factor B := hB.trans_le (le_max_left _ _)
  have he := effective hB q hz hd_K.2 hp_score
  have hr : (N ^ ((v - k / 2 : ℚ) : ℝ)) ^ 2 = (N ^ (v : ℝ)) ^ 2 / N ^ (k : ℝ) := by
    rw [rpow_sq_eq hN', rpow_sq_eq hN', ← Real.rpow_sub hN']
    push_cast
    congr 1
    ring
  have hNk : 0 < N ^ (k : ℝ) := Real.rpow_pos_of_pos hN' _
  have hNv : 0 < (N ^ (v : ℝ)) ^ 2 := pow_pos (Real.rpow_pos_of_pos hN' _) 2
  dsimp only
  rw [lookup_moment q hz W ids hd_ids a τ hr_W hp_iid hp_mean hp_var hp_fresh, hr]
  constructor
  · calc A / B * ((N ^ (v : ℝ)) ^ 2 / N ^ (k : ℝ))
          = (A * (N ^ (v : ℝ)) ^ 2) * (1 / (B * N ^ (k : ℝ))) := by field_simp
      _ ≤ (a * τ) ^ 2 * mass q z :=
          mul_le_mul hd_v.1 ((div_le_div_of_nonneg_left zero_le_one hk hd_K.2).trans he.1)
            (by positivity) (sq_nonneg _)
  · calc (a * τ) ^ 2 * mass q z ≤ (B * (N ^ (v : ℝ)) ^ 2) * (factor B / (A * N ^ (k : ℝ))) :=
          mul_le_mul hd_v.2 (he.2.trans (div_le_div_of_nonneg_left hf.le (by positivity) hd_K.1))
            ((div_pos zero_lt_one hk).le.trans he.1) (by positivity)
      _ = B * factor B / A * ((N ^ (v : ℝ)) ^ 2 / N ^ (k : ℝ)) := by field_simp

end TensorEngine.Positivity.Collision
