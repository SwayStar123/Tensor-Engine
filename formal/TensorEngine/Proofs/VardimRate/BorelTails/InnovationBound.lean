import TensorEngine.Proofs.VardimRate.BorelTails.ClipTail
import TensorEngine.Proofs.VardimRate.BorelTails.LinearTest
import TensorEngine.Proofs.VardimRate.BorelTails.MaxLeverage
import TensorEngine.Proofs.VardimRate.BorelTails.Typical

open MeasureTheory Finset Filter Matrix
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.Measurable

open VardimReal.BorelTails

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ}
    {φ : (k : ℕ) → (Fin k → ℝ) → ℝ} {θ : ℕ → ℝ} (A : Design mat tr σ φ θ)
    {H : TailScale} {k : ℕ}

/-- Only an active opposite block needs a uniform unpadded-to-padded weight comparison. -/
lemma opp_weight_bound (S : Finset ℕ) (hs : ∀ j ∈ S, j < k ∧ cls mat tr j = oppClass mat tr k) :
    ∃ C > (0:ℝ), ∀ᶠ z in A.F, ∀ j ∈ S, |A.ω z (oppClass mat tr k)| ≤ C := by
  rcases S.eq_empty_or_nonempty with rfl | ⟨j,hj⟩
  · exact ⟨1,one_pos,by simp⟩
  obtain ⟨ht,he⟩ := hs j hj
  obtain ⟨K,hK⟩ := A.width k ⟨j,ht,he⟩
  refine ⟨Real.sqrt (2*max 1 K), Real.sqrt_pos.2
    (mul_pos zero_lt_two (zero_lt_one.trans_le (le_max_left _ _))), ?_⟩
  filter_upwards [hK,A.eventually_κ k one_pos] with z hz hκ _ _
  have hn : (0:ℝ) < A.N z := Nat.cast_pos.2 (A.N_pos z)
  have hr : (0:ℝ) < A.r z (A.oOut k) := Nat.cast_pos.2 (A.r_pos _ _)
  have h : A.κ z j ≤ 2 := by linarith [(abs_lt.1 (hκ j (mem_range.2 ht))).2]
  rw [Design.κ, A.oIn_opp he, he, div_le_iff₀ hn] at h
  refine Real.le_sqrt_of_sq_le ?_
  rw [sq_abs]
  apply le_of_mul_le_mul_right _ hr
  change (A.N z : ℝ) ≤ K * A.r z (A.oOut k) at hz
  linarith [mul_le_mul_of_nonneg_right (le_max_right 1 K) hr.le]

/-- Every last-column sum of squares is bounded by the energy of the full iid seed rows. -/
lemma innovation_energy (hH : H.Valid) (k : ℕ) :
    ∃ D > (0:ℝ), Typical A H (k+1) fun z E => ∑ i, E i (Fin.last k)^2 ≤ D*A.N z := by
  let Y := fun e : Fin (k+1) → ℝ => (1+‖e‖)^2
  have hm : Measurable Y := by
    unfold Y
    fun_prop
  have hn (e) : 0 ≤ Y e := sq_nonneg _
  obtain ⟨B,hB,hs⟩ := H.slope hH
  have hp := H.nonneg (zero_le_one : (0:ℝ) ≤ 1)
  have hc (z) : H.eval (Y z) ≤ (B * H.eval 1 + 1)*(1+‖z‖)^2 := by
    have hu := hs (Y z) (one_le_pow₀ (le_add_of_nonneg_right (norm_nonneg _))) 1 zero_le_one
      (one_le_pow₀ (le_add_of_nonneg_right (norm_nonneg _)))
    change _ ≤ _ * Y z
    linarith [hn z]
  obtain ⟨_,ht⟩ := gaussian_cost hH hm hn (by positivity) hc
  let D := (∫ e, Y e ∂stdPi (k+1)) + 1
  have hd : 0 < D := add_pos_of_nonneg_of_pos (integral_nonneg hn) one_pos
  refine ⟨D,hd,?_⟩
  have h := cheap_window_tail (A := A) hH A.N
    (fun z => (A.m_le z (A.oOut k)).trans (A.r_le z _)) (fun _ => le_rfl)
    Y hm hn ht Y hm (fun e => ⟨hn e,le_rfl⟩) 1 one_pos le_rfl
  refine (rateClosed_cheap A H).subset (fun z E he => ?_) h
  have hsum : (∑ i, E i (Fin.last k)^2) ≤ ∑ i, Y (E i) := by
    refine sum_le_sum fun i _ => ?_
    have hb := norm_le_pi_norm (E i) (Fin.last k)
    rw [Real.norm_eq_abs] at hb
    rw [← sq_abs]
    exact pow_le_pow_left₀ (abs_nonneg _) (hb.trans (le_add_of_nonneg_left zero_le_one)) _
  change D < winAvg (A.N z) (fun i => Y (E i))
  rw [winAvg_self, ← div_eq_inv_mul,lt_div_iff₀ (Nat.cast_pos.2 (A.N_pos z))]
  exact (not_le.1 he).trans_le hsum

/-- A deterministic rowwise bound for the projected part of one fresh innovation. -/
lemma projected_row_bound {n : ℕ} (x : ℕ → Fin n → ℝ) (S : Finset ℕ) {L D b : ℝ}
    (hL : 0 < L) (hb : 0 ≤ b) (hd : 0 < D)
    (hinv : invNormF S (fun a b => ip (x a) (x b)) ≤ 2*L)
    (hdet : IsUnit (gramOn x S).det)
    (e : Fin n → ℝ) (he : ∑ i, e i ^ 2 ≤ D*n)
    (i : Fin n) (hi : ∀ j ∈ S, |x j i| ≤ b) :
    |(projU x S *ᵥ e) i| ≤ Real.sqrt (2 * L * S.card * D) * b := by
  have hn : (0:ℝ) < n := Nat.cast_pos.2 (Fin.pos i)
  have hP := leverage_of_row x S hL hinv i (a := b^2/n) (fun j hj => by
    rw [div_mul_cancel₀ _ hn.ne', ← sq_abs]
    exact pow_le_pow_left₀ (abs_nonneg _) (hi j hj) _)
  have hsq : ∑ j, projU x S i j ^ 2 = projU x S i i := by
    calc
      _ = (projU x S * (projU x S)ᵀ) i i := by simp [mul_apply,sq]
      _ = _ := by rw [projU_transpose,projU_mul_self x S hdet]
  apply le_of_sq_le_sq _ (mul_nonneg (Real.sqrt_nonneg _) hb)
  rw [sq_abs,mul_pow,Real.sq_sqrt (by positivity)]
  refine (sum_mul_sq_le_sq_mul_sq univ (projU x S i) e).trans ?_
  rw [hsq]
  refine (mul_le_mul hP he (sum_nonneg fun _ _ => sq_nonneg _) (by positivity)).trans_eq ?_
  field_simp

end TensorEngine.Programs.Measurable
