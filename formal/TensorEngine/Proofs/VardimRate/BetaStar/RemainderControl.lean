import Mathlib.Analysis.SpecialFunctions.Pow.Asymptotics
import TensorEngine.Proofs.VardimRate.BetaStar.RemainderStep

open MeasureTheory Filter Finset
open scoped InnerProductSpace Topology

noncomputable section

namespace TensorEngine.VardimReal.BetaStar.Program

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (P : Program C)

/-- Row fit with the additional normalized estimates needed by output comparisons. -/
structure Fitted (n : C → ℕ) (x : P.Sample n) (p : ℕ) (K : P.Radii R) (B δ Y β : ℝ)
    extends P.RawFit n x p K B Y P.T where
  g_normalized : ∀ t : Fin P.T,
    ‖P.gError n x θ t‖ / Real.sqrt (n (P.spec.outputClass t)) ≤ δ
  g_moment : ∀ (r : ℕ), 2 ≤ r → ∀ t : Fin P.T,
    (r : ℝ) * ((p+1 : ℕ) ^ (P.rank t / 2) : ℝ) * β ≤ 2 →
    lpAvg r (fun i => (P.gError n x θ t).ofLp ⟨P.spec.outputClass t, i⟩) ≤ δ
  h_normalized : ∀ t : Fin P.T, ‖P.hError n x θ t‖ / Real.sqrt (n (P.spec.inputClass t)) ≤ δ

set_option maxHeartbeats 1000000 in
/-- Pick the small constant in the width scale to obtain all normalized errors. -/
theorem normalized_fit_cutoff (p q : ℕ) (hp : P.Valid p q) (hD : 1 ≤ P.depth)
    (R : ℝ) (K : P.Radii R) (B : ℝ) (hB : 0 < B) (δ : ℝ) (hδ : 0 < δ) (γ : ℝ) (hγ : 0 < γ) :
    let β := exponent P.depth p (P.outDegree p q)
    ∃ c₀ > (0 : ℝ), c₀ ≤ 1 ∧ c₀ ≤ γ ∧ ∃ N : ℕ, ∀ (n : C → ℕ),
      Balanced n R (minDim n) → N ≤ minDim n →
      let Y := c₀ * (minDim n : ℝ) ^ β
      1 ≤ Y ∧ ∀ (x : P.Sample n), P.RawFit n x p K B Y P.T → Nonempty (P.Fitted n x p K B δ Y β) := by
  let β := exponent P.depth p (P.outDegree p q)
  let c₀ := min γ (min 1 ((δ/B)^2))
  have hδB : 0 < δ/B := div_pos hδ hB
  have hc₀ : 0 < c₀ := lt_min hγ (lt_min zero_lt_one (sq_pos_of_pos hδB))
  have hc₁ : c₀ ≤ 1 := (min_le_right _ _).trans (min_le_left _ _)
  have hβ : 0 < β := lt_min zero_lt_one (lt_min (by positivity) (by positivity))
  have hcs : B * c₀^(1/2:ℝ) ≤ δ := by
    have hc_le : c₀ ≤ (δ/B)^2 := (min_le_right _ _).trans (min_le_right _ _)
    have hroot := Real.sqrt_le_sqrt hc_le
    rw [Real.sqrt_eq_rpow, Real.sqrt_sq hδB.le] at hroot
    calc
      _ ≤ B*(δ/B) := mul_le_mul_of_nonneg_left hroot hB.le
      _ = _ := by field_simp
  have hlimit : Tendsto (fun N : ℕ => c₀*(N:ℝ)^β) atTop atTop :=
    ((tendsto_rpow_atTop hβ).comp tendsto_natCast_atTop_atTop).const_mul_atTop hc₀
  obtain ⟨N,hN⟩ := eventually_atTop.1 (hlimit.eventually (eventually_ge_atTop (1:ℝ)))
  refine ⟨c₀,hc₀,hc₁,min_le_left _ _,N,?_⟩
  intro n hn hmin
  let Y := c₀*(minDim n:ℝ)^β
  have hY : 1 ≤ Y := hN _ hmin
  have small (d : ℕ) (hd : 1 ≤ d) (r : ℝ) (hr : 0 < r)
      (hexp : β*((d:ℝ)/2) ≤ 1/r) (b : C) :
      (n b : ℝ)^(-(1/r)) * (B*Y^((d:ℝ)/2)) ≤ δ :=
    normalized_error_budget (minDim n) (n b) Y β c₀ B δ d r hn.one_le
      (hn.lower b) hY le_rfl hc₀ hc₁ hB.le hd hr hexp
      (by simpa only [← Real.sqrt_eq_rpow] using hcs)
  have small₂ (d : ℕ) (hd : 1 ≤ d) (hexp : β*((d:ℝ)/2) ≤ 1/2) (b : C) :
      (B*Y^((d:ℝ)/2)) / Real.sqrt (n b) ≤ δ := by
    rw [div_eq_mul_inv, mul_comm, Real.sqrt_eq_rpow, ← Real.rpow_neg (Nat.cast_nonneg _)]
    exact small d hd 2 two_pos hexp b
  have hRank (t : Fin P.T) (ht : t.val ∈ P.steps) : P.rank t < P.depth := by
    have h := P.rank_lt t P.T ht t.isLt
    simpa only [rank, Program.depth,
      Finset.filter_true_of_mem (fun _ h' => hp.steps_lt _ h')] using h
  have hpow (t : Fin P.T) (ht : t.val ∈ P.steps) :
      β*(((p+1:ℕ)^((P.rank t+1)/2):ℝ)/2) ≤ 1/2 := by
    have h := hRank t ht
    have hle : (p+1)^((P.rank t+1)/2) ≤ (p+1)^(P.depth/2) :=
      Nat.pow_le_pow_right (Nat.succ_pos p) (by omega)
    have hcast : (((p+1:ℕ)^((P.rank t+1)/2):ℝ)) ≤ ((p:ℝ)+1)^(P.depth/2) := by exact_mod_cast hle
    have hβle : β ≤ 1 / ((p:ℝ)+1)^(P.depth/2) := by
      unfold β exponent
      exact (min_le_right _ _).trans (min_le_left _ _)
    have h' := mul_le_mul hβle hcast (by positivity) (by positivity)
    rw [one_div_mul_cancel (by positivity : ((p:ℝ)+1)^(P.depth/2) ≠ 0)] at h'
    linarith only [h']
  have hpow' (t : Fin P.T) (ht : t.val ∈ P.steps) :
      β*(((p+1:ℕ)^(P.rank t/2):ℝ)/2) ≤ 1/2 := by
    refine (mul_le_mul_of_nonneg_left (div_le_div_of_nonneg_right ?_ (by positivity)) hβ.le).trans (hpow t ht)
    exact_mod_cast (Nat.pow_le_pow_right (Nat.succ_pos p) (by omega :
      P.rank t/2 ≤ (P.rank t+1)/2))
  refine ⟨hY, ?_⟩
  intro x J
  refine ⟨{ toRawFit := J, g_normalized := ?_, g_moment := ?_, h_normalized := ?_ }⟩
  · intro t
    by_cases ht : t.val ∈ P.steps
    · let d := (p+1)^(P.rank t/2)
      let c := P.spec.outputClass t
      have hd : 1 ≤ d := Nat.one_le_pow' _ _
      have hg : ‖P.gError n x J.θ t‖ ≤ B*Y^((d:ℝ)/2) :=
        by simpa only [d, Nat.cast_pow] using J.g_error t t.isLt
      exact (div_le_div_of_nonneg_right hg (Real.sqrt_nonneg (n c))).trans
        (small₂ d hd (by simpa only [d, Nat.cast_pow] using hpow' t ht) c)
    · rw [J.padding_g t t.isLt ht, norm_zero, zero_div]
      exact hδ.le
  · intro r hr t he
    have he' : β*(((p+1:ℕ)^(P.rank t/2):ℝ)/2) ≤ 1/(r:ℝ) := by
      have hr' : (0:ℝ) < r := by exact_mod_cast (by omega : 0 < r)
      apply (le_div_iff₀ hr').2
      linarith only [he]
    have hnrm := class_rowL2_le n (P.spec.outputClass t) (P.gError n x J.θ t)
    let d := (p+1)^(P.rank t/2)
    let c := P.spec.outputClass t
    have hd : 1 ≤ d := Nat.one_le_pow' _ _
    have hr' : (0:ℝ) < r := by exact_mod_cast (by omega : 0 < r)
    have hg : ‖P.gError n x J.θ t‖ ≤ B*Y^((d:ℝ)/2) :=
        by simpa only [d, Nat.cast_pow] using J.g_error t t.isLt
    have hA : 0 ≤ (n c : ℝ)^(-(1/(r:ℝ))) := by positivity
    refine (lpAvg_le_euclidean _ r hr).trans (le_trans
      (mul_le_mul_of_nonneg_left hnrm hA) ?_)
    exact (mul_le_mul_of_nonneg_left hg hA).trans (small d hd r hr' (by simpa only [d, Nat.cast_pow] using he') c)
  · intro t
    by_cases ht : t.val ∈ P.steps
    · let d := (p+1)^((P.rank t+1)/2)
      let c := P.spec.inputClass t
      have hd : 1 ≤ d := Nat.one_le_pow' _ _
      have hh : ‖P.hError n x J.θ t‖ ≤ B*Y^((d:ℝ)/2) :=
        by simpa only [d, Nat.cast_pow] using J.h_error t t.isLt ht
      exact (div_le_div_of_nonneg_right hh (Real.sqrt_nonneg (n c))).trans
        (small₂ d hd (by simpa only [d, Nat.cast_pow] using hpow t ht) c)
    · rw [J.padding_h t t.isLt ht, norm_zero, zero_div]
      exact hδ.le

/-- The inductive row fit before the final population comparisons. -/
theorem fit_remainder (p q : ℕ) (hp : P.Valid p q) (hD : 1 ≤ P.depth)
    (R : ℝ) (hR : 1 ≤ R) (K : P.Radii R) (M : ℝ) (hM : 0 < M) :
    ∃ B > (0 : ℝ), ∀ δ : ℝ, 0 < δ → δ ≤ 1 →
    ∃ c₀ > (0 : ℝ), c₀ ≤ 1 ∧ ∃ N : ℕ, ∀ n, Balanced n R (minDim n) → N ≤ minDim n →
    ∀ x, let Y := c₀ * (minDim n : ℝ) ^ exponent P.depth p (P.outDegree p q)
    P.Good n x p q (K.radius P.T) M δ Y → Nonempty (P.Fitted n x p K B δ Y (exponent P.depth p (P.outDegree p q))) := by
  obtain ⟨B, hB, γ, hγ, hraw⟩ := P.fit_raw p q hp hD R hR K M hM
  refine ⟨B, hB, ?_⟩
  intro δ hδ hδ1
  obtain ⟨c₀, hc₀, hc₁, hcγ, N, hcut⟩ := P.normalized_fit_cutoff p q hp hD R K B hB δ hδ γ hγ
  refine ⟨c₀, hc₀, hc₁, N, ?_⟩
  intro n hn hN x
  dsimp only
  intro hg
  obtain ⟨hY, h⟩ := hcut n hn hN
  obtain ⟨J⟩ := hraw n hn x δ _ hδ hδ1 hY
    (mul_le_mul_of_nonneg_right hcγ (Real.rpow_nonneg (by positivity) _)) hg
  exact h x J

end TensorEngine.VardimReal.BetaStar.Program
