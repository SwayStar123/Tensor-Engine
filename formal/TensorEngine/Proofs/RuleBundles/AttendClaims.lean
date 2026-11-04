/- `AttendClaims` for a real attention row with random weights (see AttendBundle.lean for the semantics and the
   hypotheses). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Common
import TensorEngine.Proofs.RuleBundles.AttendBundle
import TensorEngine.Proofs.RuleBundles.AttendW
import TensorEngine.Proofs.RuleCheck.ConcreteAttnBasic
import TensorEngine.Proofs.RuleCheck.Sizes

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option linter.unusedVariables false
set_option maxHeartbeats 4000000

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Bundles

open Exp

variable {A : Finset String} {r : String → ℝ}

section Forward

variable {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]

/-- The forward bound for one query row, all features: E ms Z ≤ (Σ_j ρ_j⁺)/d + ((Σ_j σ_j²)/d) E Σ_k P_k². -/
theorem attend_forward_bound {T d : ℕ} (hd : 0 < d) (P : Fin T → Ω → ℝ) (V : Fin T → Fin d → Ω → ℝ)
    (s2 rho : Fin d → ℝ) (hP0 : ∀ k ω, 0 ≤ P k ω) (hP1 : ∀ ω, ∑ k, P k ω = 1)
    (hPm : ∀ k, AEStronglyMeasurable (P k) volume) (hV2 : ∀ k j, MemLp (V k j) 2)
    (hind : ∀ j, IndepFun (fun ω k => P k ω) (fun ω k => V k j ω))
    (hdiag : ∀ k j, ∫ ω, (V k j ω) ^ 2 = s2 j)
    (hoff : ∀ j, ∑ k, ∑ k', (if k = k' then 0 else (∫ ω, P k ω * P k' ω) * ∫ ω, V k j ω * V k' j ω) ≤ rho j) :
    ∫ ω, Ops.meanSquare d (fun j => Ops.attend (fun k => P k ω) fun k => V k j ω)
      ≤ (∑ j, max (rho j) 0) / d + ((∑ j, s2 j) / d) * ∫ ω, ∑ k, P k ω ^ 2 := by
  have hd' : (0 : ℝ) < d := by exact_mod_cast hd
  have hz2 : ∀ j, MemLp (fun ω => ∑ k, P k ω * V k j ω) 2 := fun j =>
    memLp_attend P (fun k ω => V k j ω) hP0 hP1 hPm (fun k => hV2 k j)
  have hz : ∀ ω j, Ops.attend (fun k => P k ω) (fun k => V k j ω) = ∑ k, P k ω * V k j ω := fun ω j => by
    simp [Ops.attend, Ops.sumFin_eq_sum]
  have e : (fun ω => Ops.meanSquare d (fun j => Ops.attend (fun k => P k ω) fun k => V k j ω))
      = fun ω => (∑ j, (∑ k, P k ω * V k j ω) ^ 2) / d := by
    funext ω; rw [Ops.meanSquare_eq]; simp only [hz]
  rw [e, integral_div, integral_finset_sum _ fun j _ => (hz2 j).integrable_sq]
  have hb : ∀ j, ∫ ω, (∑ k, P k ω * V k j ω) ^ 2 ≤ max (rho j) 0 + s2 j * ∫ ω, ∑ k, P k ω ^ 2 := fun j =>
    (attend_second_moment_weighted P (fun k ω => V k j ω) (s2 j) (rho j) hP0 hP1 hPm (fun k => hV2 k j) (hind j)
      (fun k => hdiag k j) (hoff j)).trans (by linarith [le_max_left (rho j) 0])
  calc (∑ j, ∫ ω, (∑ k, P k ω * V k j ω) ^ 2) / d
      ≤ (∑ j, (max (rho j) 0 + s2 j * ∫ ω, ∑ k, P k ω ^ 2)) / d :=
        div_le_div_of_nonneg_right (Finset.sum_le_sum fun j _ => hb j) hd'.le
    _ = (∑ j, max (rho j) 0) / d + ((∑ j, s2 j) / d) * ∫ ω, ∑ k, P k ω ^ 2 := by
        rw [Finset.sum_add_distrib, ← Finset.sum_mul]; ring

/-- The values' quantity: E avgMs V = (Σ_j σ_j²) / d when every entry of feature j has second moment σ_j². -/
theorem avgMs_integral {T d : ℕ} (hT : 0 < T) (hd : 0 < d) (V : Fin T → Fin d → Ω → ℝ) (s2 : Fin d → ℝ)
    (hV2 : ∀ k j, MemLp (V k j) 2) (hdiag : ∀ k j, ∫ ω, (V k j ω) ^ 2 = s2 j) :
    ∫ ω, avgMs (fun k j => V k j ω) = (∑ j, s2 j) / d := by
  have hT' : (0 : ℝ) < T := by exact_mod_cast hT
  have hd' : (0 : ℝ) < d := by exact_mod_cast hd
  unfold avgMs
  simp only [Ops.meanSquare_eq]
  rw [integral_div, integral_finset_sum _ fun k _ => (integrable_finset_sum _ fun j _ => (hV2 k j).integrable_sq).div_const _]
  have : ∀ k, ∫ ω, (∑ j, V k j ω ^ 2) / d = (∑ j, s2 j) / d := fun k => by
    rw [integral_div, integral_finset_sum _ fun j _ => (hV2 k j).integrable_sq]
    simp [hdiag]
  simp only [this, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  field_simp

end Forward

section Main

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]

/-- **`AttendClaims` for a real attention row with random weights**: forward from claims.ATTEND_MEAN_PLUS_NOISE
    (random weights independent of the values; value-independence `hoff` / `hcommon`), change per channel from the
    product rule, Cauchy–Schwarz for every draw (the aligned gain T²) and the expectation of the products of the two
    random mean squares (`ProdBound`). -/
theorem attendClaims_of_real {keys eff ag : Exp} (hag : ag = keys) {T d : ℝ → ℕ} (D : AttendData Ω T d)
    (hT : SizeTheta A r T keys) (hdpos : ∀ N : ℝ, 1 ≤ N → 0 < d N)
    -- the weights: a random probability row
    (hP0 : ∀ N ω k, 0 ≤ D.P N ω k) (hP1 : ∀ N ω, ∑ k, D.P N ω k = 1)
    (hPm : ∀ N k, AEStronglyMeasurable (fun ω => D.P N ω k) volume)
    -- the forward: values in L² with a key-independent second moment, cross products at most ρ, weights independent
    (hV2 : ∀ N k j, MemLp (fun ω => D.V N ω k j) 2)
    (hind : ∀ N j, IndepFun (fun ω k => D.P N ω k) (fun ω k => D.V N ω k j))
    (s2 rho : ∀ N, Fin (d N) → ℝ) (hdiag : ∀ N k j, ∫ ω, (D.V N ω k j) ^ 2 = s2 N j)
    (hoff : ∀ N j, ∑ k, ∑ k', (if k = k' then 0 else
      (∫ ω, D.P N ω k * D.P N ω k') * ∫ ω, D.V N ω k j * D.V N ω k' j) ≤ rho N j)
    (Km : ℝ) (hcommon : ∀ N : ℝ, 1 ≤ N →
      (∑ j, max (rho N j) 0) / d N * N ^ val A r eff ≤ Km * EQK Ω T d D.V N)
    -- the change: the products of the random mean squares
    (K1 K2 K3 : ℝ)
    (p1 : ∀ c N, ProdBound (fun ω => Ops.meanSquare (T N) (D.DP c N ω)) (fun ω => avgMs (D.V N ω)) K1)
    (p2 : ∀ c N, ProdBound (fun ω => Ops.meanSquare (T N) (D.P N ω)) (fun ω => avgMs (D.DV c N ω)) K2)
    (p3 : ∀ c N, ProdBound (fun ω => Ops.meanSquare (T N) (D.DP c N ω)) (fun ω => avgMs (D.DV c N ω)) K3) :
    AttendClaims A r D.qP D.qV D.qZ keys eff ag := by
  subst hag
  obtain ⟨c1, cT, hc1, hcT, hTb⟩ := hT
  have hTpos : ∀ N : ℝ, 1 ≤ N → 0 < T N := fun N hN => by
    have h := (hTb N hN).1
    have : (0 : ℝ) < T N := lt_of_lt_of_le (mul_pos hc1 (Real.rpow_pos_of_pos (by linarith) _)) h
    exact_mod_cast this
  set M : ℝ := max (max K1 K2) (max K3 0) with hM
  set K : ℝ := max (cT ^ 2 + cT) (3 * M) with hK
  have hK1 : cT ^ 2 + cT ≤ K := le_max_left _ _
  have hK2 : 3 * M ≤ K := le_max_right _ _
  have hM0 : 0 ≤ M := (le_max_right _ _).trans' (le_max_right _ _)
  have hTpos' : ∀ N : ℝ, 1 ≤ N → (0 : ℝ) < T N := fun N hN => by exact_mod_cast hTpos N hN
  have hG : Upper A r (fun N => (T N : ℝ) ^ 2) ag := ⟨cT ^ 2, fun N hN => by
    show (T N : ℝ) ^ 2 ≤ _
    have h0 : (0 : ℝ) ≤ T N := Nat.cast_nonneg _
    have h1 := (hTb N hN).2
    calc (T N : ℝ) ^ 2 ≤ (cT * N ^ val A r ag) ^ 2 := pow_le_pow_left₀ h0 h1 2
      _ = cT ^ 2 * N ^ (2 * val A r ag) := by rw [mul_pow, rpow_sq_eq (by linarith : (0 : ℝ) < N)]⟩
  have hqm0 : Nonneg fun N => (∑ j, max (rho N j) 0) / d N := fun N _ =>
    div_nonneg (Finset.sum_nonneg fun j _ => le_max_right _ _) (Nat.cast_nonneg _)
  refine ⟨fun N => N ^ val A r ag, fun N => (∑ j, max (rho N j) 0) / d N, fun N => (T N : ℝ) ^ 2, Km, K,
    fun N _ => rfl, hG, ⟨EQ_nonneg T D.P, hqm0, EQK_nonneg Ω T d D.V, fun N _ => sq_nonneg _, fun c => ⟨?_, ?_⟩⟩,
    ⟨EQ_nonneg d _, EQ_nonneg d _, EQ_nonneg d _, EQ_nonneg d _⟩, hcommon, fun N hN => ?_, fun c N hN => ?_⟩
  · rw [AttendData.qP, chq_CQ]; exact EQ_nonneg T _
  · rw [AttendData.chq_qV]; exact EQK_nonneg Ω T d _
  · -- the forward
    show EQ Ω d D.out N ≤ K * (_ * EQ Ω T D.P N * _ + _ * EQ Ω T D.P N * EQK Ω T d D.V N)
    have hTN := hTpos' N hN
    have hF := attend_forward_bound (hdpos N hN) (fun k ω => D.P N ω k) (fun k j ω => D.V N ω k j) (s2 N) (rho N)
      (fun k ω => hP0 N ω k) (hP1 N) (hPm N) (hV2 N) (hind N) (hdiag N) (hoff N)
    have hqv : EQK Ω T d D.V N = (∑ j, s2 N j) / d N :=
      avgMs_integral (hTpos N hN) (hdpos N hN) (fun k j ω => D.V N ω k j) (s2 N) (hV2 N) (hdiag N)
    have hPP := integrable_pair (fun k ω => D.P N ω k) (fun k ω => hP0 N ω k) (hP1 N) (hPm N)
    have hE2 : Integrable (fun ω => ∑ k, D.P N ω k ^ 2) := by
      simp_rw [sq]; exact integrable_finset_sum _ fun k _ => hPP k k
    have hqw : EQ Ω T D.P N = (∫ ω, ∑ k, D.P N ω k ^ 2) / T N := by
      unfold EQ; simp only [Ops.meanSquare_eq]; rw [integral_div]
    have hge : 1 ≤ (T N : ℝ) * ∫ ω, ∑ k, D.P N ω k ^ 2 := by
      rw [← integral_const_mul]
      have := integral_mono (integrable_const (μ := (volume : Measure (Ω N))) (1 : ℝ)) (hE2.const_mul (T N : ℝ))
        (fun ω => sum_sq_ge (fun k => D.P N ω k) (hP1 N ω))
      simpa using this
    set E2 := ∫ ω, ∑ k, D.P N ω k ^ 2 with hE2def
    have hqw' : E2 = T N * EQ Ω T D.P N := by rw [hqw]; field_simp
    have hqm := hqm0 N hN
    have hqvn : 0 ≤ EQK Ω T d D.V N := EQK_nonneg Ω T d D.V N hN
    have hqwn : 0 ≤ EQ Ω T D.P N := EQ_nonneg T D.P N hN
    have hout : EQ Ω d D.out N ≤ (∑ j, max (rho N j) 0) / d N + EQK Ω T d D.V N * E2 := by
      rw [hqv]; exact hF
    set qm := (∑ j, max (rho N j) 0) / d N
    set n := N ^ val A r ag
    have hn : 0 ≤ n := Real.rpow_nonneg (by linarith) _
    have hTn : (T N : ℝ) ≤ cT * n := (hTb N hN).2
    have h1 : qm ≤ qm * ((T N : ℝ) * E2) := by nlinarith
    have hT2n : (T N : ℝ) ^ 2 ≤ cT ^ 2 * n ^ 2 := by
      calc (T N : ℝ) ^ 2 ≤ (cT * n) ^ 2 := pow_le_pow_left₀ hTN.le hTn 2
        _ = cT ^ 2 * n ^ 2 := by ring
    have h2 : qm * ((T N : ℝ) * E2) ≤ cT ^ 2 * (n ^ 2 * EQ Ω T D.P N * qm) := by
      have e : qm * ((T N : ℝ) * E2) = qm * EQ Ω T D.P N * (T N : ℝ) ^ 2 := by rw [hqw']; ring
      rw [e]
      have := mul_le_mul_of_nonneg_left hT2n (mul_nonneg hqm hqwn)
      nlinarith
    have h3 : EQK Ω T d D.V N * E2 ≤ cT * (n * EQ Ω T D.P N * EQK Ω T d D.V N) := by
      have e : EQK Ω T d D.V N * E2 = EQK Ω T d D.V N * EQ Ω T D.P N * (T N : ℝ) := by rw [hqw']; ring
      rw [e]
      have := mul_le_mul_of_nonneg_left hTn (mul_nonneg hqvn hqwn)
      nlinarith
    have a1 : 0 ≤ n ^ 2 * EQ Ω T D.P N * qm := by positivity
    have a2 : 0 ≤ n * EQ Ω T D.P N * EQK Ω T d D.V N := by positivity
    have hc2 : cT ^ 2 ≤ K := by nlinarith [hK1]
    have hc1 : cT ≤ K := by nlinarith [hK1, sq_nonneg cT]
    calc EQ Ω d D.out N ≤ qm + EQK Ω T d D.V N * E2 := hout
      _ ≤ cT ^ 2 * (n ^ 2 * EQ Ω T D.P N * qm) + cT * (n * EQ Ω T D.P N * EQK Ω T d D.V N) := by
          nlinarith [h1, h2, h3]
      _ ≤ K * (n ^ 2 * EQ Ω T D.P N * qm + n * EQ Ω T D.P N * EQK Ω T d D.V N) := by
          nlinarith [mul_le_mul_of_nonneg_right hc2 a1, mul_le_mul_of_nonneg_right hc1 a2]
  · -- the change in channel c
    have q1 : chq D.qP c N = ∫ ω, Ops.meanSquare (T N) (D.DP c N ω) := by rw [AttendData.qP, chq_CQ]; rfl
    have q2 : D.qV.1 N = ∫ ω, avgMs (D.V N ω) := rfl
    have q3 : D.qP.1 N = ∫ ω, Ops.meanSquare (T N) (D.P N ω) := rfl
    have q4 : chq D.qV c N = ∫ ω, avgMs (D.DV c N ω) := by rw [AttendData.chq_qV]; rfl
    have q5 : chq D.qZ c N = ∫ ω, Ops.meanSquare (d N) (D.chg c N ω) := by rw [AttendData.qZ, chq_CQ]; rfl
    rw [q1, q2, q3, q4, q5]
    show _ ≤ K * ((T N : ℝ) ^ 2 * _)
    have hTN := hTpos' N hN
    set X1 : Ω N → ℝ := fun ω => Ops.meanSquare (T N) (D.DP c N ω) * avgMs (D.V N ω) with hX1
    set X2 : Ω N → ℝ := fun ω => Ops.meanSquare (T N) (D.P N ω) * avgMs (D.DV c N ω) with hX2
    set X3 : Ω N → ℝ := fun ω => Ops.meanSquare (T N) (D.DP c N ω) * avgMs (D.DV c N ω) with hX3
    have hpt : ∀ ω, Ops.meanSquare (d N) (D.chg c N ω)
        ≤ 3 * ((T N : ℝ) ^ 2 * (X1 ω + X2 ω + X3 ω)) := by
      intro ω
      have e : D.chg c N ω = fun j => Ops.attend (D.DP c N ω) (fun k => D.V N ω k j)
          + Ops.attend (D.P N ω) (fun k => D.DV c N ω k j) + Ops.attend (D.DP c N ω) (fun k => D.DV c N ω k j) := by
        funext j; exact attend_change _ _ _ _
      rw [e]
      refine (ms_add3_le _ _ _).trans ?_
      have b1 := attend_ms_le (hTpos N hN) (hdpos N hN) (D.DP c N ω) (D.V N ω)
      have b2 := attend_ms_le (hTpos N hN) (hdpos N hN) (D.P N ω) (D.DV c N ω)
      have b3 := attend_ms_le (hTpos N hN) (hdpos N hN) (D.DP c N ω) (D.DV c N ω)
      simp only [hX1, hX2, hX3]
      nlinarith [b1, b2, b3]
    have hint : Integrable (fun ω => 3 * ((T N : ℝ) ^ 2 * (X1 ω + X2 ω + X3 ω))) :=
      ((((p1 c N).1.add (p2 c N).1).add (p3 c N).1).const_mul _).const_mul _
    have hle := E_le (fun ω => Ops.meanSquare_nonneg _ _) hint hpt
    have hI : ∫ ω, 3 * ((T N : ℝ) ^ 2 * (X1 ω + X2 ω + X3 ω))
        = 3 * ((T N : ℝ) ^ 2 * ((∫ ω, X1 ω) + (∫ ω, X2 ω) + ∫ ω, X3 ω)) := by
      have i1 : Integrable X1 := (p1 c N).1
      have i2 : Integrable X2 := (p2 c N).1
      have i3 : Integrable X3 := (p3 c N).1
      have i12 : Integrable (fun ω => X1 ω + X2 ω) := i1.add i2
      rw [integral_const_mul, integral_const_mul, integral_add i12 i3, integral_add i1 i2]
    set a := ∫ ω, Ops.meanSquare (T N) (D.DP c N ω) with ha
    set b := ∫ ω, avgMs (D.V N ω) with hb
    set c' := ∫ ω, Ops.meanSquare (T N) (D.P N ω) with hc'
    set d1 := ∫ ω, avgMs (D.DV c N ω) with hd1
    have e1 : ∫ ω, X1 ω ≤ K1 * (a * b) := (p1 c N).2
    have e2 : ∫ ω, X2 ω ≤ K2 * (c' * d1) := (p2 c N).2
    have e3 : ∫ ω, X3 ω ≤ K3 * (a * d1) := (p3 c N).2
    have a1 : 0 ≤ a * b := mul_nonneg (integral_nonneg fun ω => Ops.meanSquare_nonneg _ _)
      (integral_nonneg fun ω => avgMs_nonneg _)
    have a2 : 0 ≤ c' * d1 := mul_nonneg (integral_nonneg fun ω => Ops.meanSquare_nonneg _ _)
      (integral_nonneg fun ω => avgMs_nonneg _)
    have a3 : 0 ≤ a * d1 := mul_nonneg (integral_nonneg fun ω => Ops.meanSquare_nonneg _ _)
      (integral_nonneg fun ω => avgMs_nonneg _)
    have hK1' := mul_le_mul_of_nonneg_right (((le_max_left K1 K2).trans (le_max_left _ (max K3 0)) : K1 ≤ M)) a1
    have hK2' := mul_le_mul_of_nonneg_right (((le_max_right K1 K2).trans (le_max_left _ (max K3 0)) : K2 ≤ M)) a2
    have hK3' := mul_le_mul_of_nonneg_right (((le_max_left K3 0).trans (le_max_right (max K1 K2) _) : K3 ≤ M)) a3
    have hsum : (∫ ω, X1 ω) + (∫ ω, X2 ω) + ∫ ω, X3 ω ≤ M * (a * b + c' * d1 + a * d1) := by
      nlinarith [hK1', hK2', hK3', e1, e2, e3]
    refine hle.trans ?_
    rw [hI]
    have hT2 : 0 ≤ (T N : ℝ) ^ 2 := sq_nonneg _
    have hS0 : 0 ≤ a * b + c' * d1 + a * d1 := by linarith
    calc 3 * ((T N : ℝ) ^ 2 * ((∫ ω, X1 ω) + (∫ ω, X2 ω) + ∫ ω, X3 ω))
        ≤ 3 * ((T N : ℝ) ^ 2 * (M * (a * b + c' * d1 + a * d1))) := by gcongr
      _ = (3 * M) * ((T N : ℝ) ^ 2 * (a * b + c' * d1 + a * d1)) := by ring
      _ ≤ K * ((T N : ℝ) ^ 2 * (a * b + c' * d1 + a * d1)) := mul_le_mul_of_nonneg_right hK2 (by positivity)

end Main

end TensorEngine.Rules.Bundles
