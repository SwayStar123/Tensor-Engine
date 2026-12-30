import TensorEngine.Proofs.HyperDepth.Executed
import TensorEngine.Proofs.HyperDepth.StackSup

/-! A witness for `sinkhorn_stack_disagreement` on the executed op: at zero logits every `Ops.sinkhorn` entry is
equal, so the mixer annihilates zero-sum vectors (any contraction holds), its column defect is at least
`eps/(n+eps) > 0`, and with a centred nonzero write the forcing `√n √d · 4 eps · R` is positive. -/

open Finset

namespace TensorEngine.HyperDepth

variable {n d : ℕ}

/-- Each row/column round maps a constant matrix to a constant matrix. -/
private lemma sinkhornRounds_const (eps : ℝ) (r : ℕ) (a : ℝ) :
    ∃ b, Ops.sinkhornRounds (n := n) eps r (fun _ _ => a) = fun _ _ => b := by
  induction r generalizing a with
  | zero => exact ⟨a, rfl⟩
  | succ r ih =>
    obtain ⟨b, hb⟩ := ih ((a / (Ops.sumFin n (fun _ => a) + eps)) /
      (Ops.sumFin n (fun _ => a / (Ops.sumFin n (fun _ => a) + eps)) + eps))
    exact ⟨b, hb⟩

/-- At zero logits the executed mixer is a constant matrix. -/
theorem sinkhorn_zero_const (iters : ℕ) (eps : ℝ) :
    ∃ a, Ops.sinkhorn (n := n) iters eps (fun _ _ => 0) = fun _ _ => a :=
  sinkhornRounds_const eps (iters - 1)
    ((Real.exp (0 - Ops.maxFin n (fun _ => (0 : ℝ))) /
        Ops.sumFin n (fun _ => Real.exp (0 - Ops.maxFin n (fun _ => (0 : ℝ)))) + eps) /
      (Ops.sumFin n (fun _ => Real.exp (0 - Ops.maxFin n (fun _ => (0 : ℝ))) /
        Ops.sumFin n (fun _ => Real.exp (0 - Ops.maxFin n (fun _ => (0 : ℝ)))) + eps) + eps))

/-- Zero logits, `eps > 0`, `iters ≥ 2` and a centred nonzero write: the mixer has equal entries and annihilates
zero-sum vectors, its column defect is at least `eps/(n+eps)`, the streams stay within the radius
`R = ‖X 0‖ + ‖write‖ (n+eps)/eps` (`sinkhorn_stack_mass_geom`'s, relaxed), the write forcing and the defect forcing
`√n √d · 4 eps · R` are positive, and `sinkhorn_stack_disagreement`'s bounds hold for every `g hβ ≤ 1`. -/
theorem sinkhorn_zero_logit_witness (L : ℕ) {iters : ℕ} {eps : ℝ} (hiters : 2 ≤ iters) (heps : 0 < eps)
    (hsmall : 4 * eps ≤ 1) (X : ℕ → Fin n → Fin d → ℝ) (c : Fin n → ℝ) (b : Fin d → ℝ) (σ g hβ : ℝ)
    (hσ : σ ≠ 0) (k₀ k₁ : Fin n) (hc : c k₀ ≠ c k₁) (r₀ : Fin d) (hb : b r₀ ≠ 0) (hg : 0 < g)
    (hβpos : 0 < hβ) (hgβ : g * hβ ≤ 1)
    (hX : ∀ l, X (l + 1) = Ops.hyperUpdate σ (X l) (Ops.sinkhorn iters eps (fun _ _ => 0)) c b) :
    (∀ i j i' j' : Fin n,
        Ops.sinkhorn iters eps (fun _ _ => 0) i j = Ops.sinkhorn iters eps (fun _ _ => 0) i' j') ∧
      (∀ v : Fin n → ℝ, ∑ j, v j = 0 → ∀ k, ∑ j, Ops.sinkhorn iters eps (fun _ _ => 0) j k * v j = 0) ∧
      (∀ k : Fin n, eps / (n + eps) ≤ |∑ j, Ops.sinkhorn iters eps (fun _ _ => 0) j k - 1|) ∧
      (∀ l, ‖X l‖ ≤ ‖X 0‖ + ‖fun k r => σ * (c k * b r)‖ * ((n + eps) / eps)) ∧
      0 < |σ| * Real.sqrt (∑ k, (c k - (n : ℝ)⁻¹ * ∑ j, c j) ^ 2) * Real.sqrt (∑ r, b r ^ 2) ∧
      0 < Real.sqrt n * Real.sqrt d *
        (4 * eps * (‖X 0‖ + ‖fun k r => σ * (c k * b r)‖ * ((n + eps) / eps))) ∧
      (∀ l ≤ L, frob (dev (X l)) ≤ (1 - g * hβ) ^ l * frob (dev (X 0)) +
        (|σ| * Real.sqrt (∑ k, (c k - (n : ℝ)⁻¹ * ∑ j, c j) ^ 2) * Real.sqrt (∑ r, b r ^ 2) +
          Real.sqrt n * Real.sqrt d *
            (4 * eps * (‖X 0‖ + ‖fun k r => σ * (c k * b r)‖ * ((n + eps) / eps)))) / (g * hβ)) := by
  obtain ⟨a, ha⟩ := sinkhorn_zero_const (n := n) iters eps
  have hn : 1 ≤ n := Fin.pos k₀
  have hd : 1 ≤ d := Fin.pos r₀
  set W := ‖fun k r => σ * (c k * b r)‖ with hWdef
  set R := ‖X 0‖ + W * ((n + eps) / eps) with hRdef
  set W0 := |σ| * Real.sqrt (∑ k, (c k - (n : ℝ)⁻¹ * ∑ j, c j) ^ 2) * Real.sqrt (∑ r, b r ^ 2) with hW0def
  have hann : ∀ v : Fin n → ℝ, ∑ j, v j = 0 →
      ∀ k, ∑ j, Ops.sinkhorn iters eps (fun _ _ => 0) j k * v j = 0 := by
    intro v hv k
    simp only [ha, ← mul_sum, hv, mul_zero]
  have hdef : ∀ k : Fin n, eps / (n + eps) ≤ |∑ j, Ops.sinkhorn iters eps (fun _ _ => 0) j k - 1| := by
    intro k
    have hle := sinkhorn_column_sum_le hn heps hiters (fun _ _ => 0) k
    have hq : (n : ℝ) / (n + eps) = 1 - eps / (n + eps) := by
      have : (0 : ℝ) < n + eps := by positivity
      field_simp
      ring
    rw [abs_sub_comm]
    exact le_trans (by linarith) (le_abs_self _)
  have hR : ∀ l, ‖X l‖ ≤ R := by
    intro l
    have hgeom := sinkhorn_stack_mass_geom heps hiters (fun _ _ _ => 0) X (fun _ => c) (fun _ => b) W hX
      (fun _ => le_rfl) l
    have hn' : (0 : ℝ) < n := by exact_mod_cast hn
    have hen : 0 < eps / n := by positivity
    have hq1 : (1 / (1 + eps / n + eps ^ 2)) ^ l ≤ 1 :=
      pow_le_one₀ (by positivity) ((div_le_one (by positivity)).2 (by nlinarith [sq_nonneg eps]))
    have hmem : (1 + eps / n + eps ^ 2) / (eps / n + eps ^ 2) ≤ (n + eps) / eps := by
      rw [div_le_div_iff₀ (by positivity) heps]
      have hng : (n : ℝ) * (eps / n + eps ^ 2) = eps + n * eps ^ 2 := by field_simp
      nlinarith [hng, mul_nonneg hn'.le (sq_nonneg eps)]
    have := mul_le_of_le_one_left (norm_nonneg (X 0)) hq1
    have := mul_le_mul_of_nonneg_left hmem (norm_nonneg (fun k r => σ * (c k * b r)))
    linarith
  have hcen : 0 < ∑ k, (c k - (n : ℝ)⁻¹ * ∑ j, c j) ^ 2 := by
    by_contra h
    have hz : ∀ k ∈ univ, (c k - (n : ℝ)⁻¹ * ∑ j, c j) ^ 2 = 0 :=
      (sum_eq_zero_iff_of_nonneg fun k _ => sq_nonneg _).1 (le_antisymm (not_lt.1 h) (by positivity))
    have h0 := pow_eq_zero_iff (n := 2) two_ne_zero |>.1 (hz k₀ (mem_univ _))
    have h1 := pow_eq_zero_iff (n := 2) two_ne_zero |>.1 (hz k₁ (mem_univ _))
    exact hc (by linarith)
  have hbsq : 0 < ∑ r, b r ^ 2 :=
    lt_of_lt_of_le (pow_pos (abs_pos.2 hb) 2 |>.trans_eq (sq_abs _))
      (single_le_sum (f := fun r => b r ^ 2) (fun r _ => sq_nonneg _) (mem_univ r₀))
  have hW0 : 0 < W0 := by
    simp only [hW0def]
    have := abs_pos.2 hσ
    have := Real.sqrt_pos.2 hcen
    have := Real.sqrt_pos.2 hbsq
    positivity
  have hWpos : 0 < W := by
    obtain ⟨k, hk⟩ : ∃ k, c k ≠ 0 := by
      by_contra h
      push Not at h
      exact hc (by rw [h k₀, h k₁])
    have hentry : |σ * (c k * b r₀)| ≤ W :=
      (Real.norm_eq_abs _).symm.le.trans
        ((norm_le_pi_norm (fun r => σ * (c k * b r)) r₀).trans
          (norm_le_pi_norm (fun k r => σ * (c k * b r)) k))
    exact lt_of_lt_of_le (abs_pos.2 (mul_ne_zero hσ (mul_ne_zero hk hb))) hentry
  have hRpos : 0 < R := by
    have : 0 < W * ((n + eps) / eps) := by positivity
    have := norm_nonneg (X 0)
    linarith
  have hforce : 0 < Real.sqrt n * Real.sqrt d * (4 * eps * R) := by
    have := Real.sqrt_pos.2 (show (0 : ℝ) < n by exact_mod_cast hn)
    have := Real.sqrt_pos.2 (show (0 : ℝ) < d by exact_mod_cast hd)
    positivity
  have hcontr : ∀ (_ : ℕ) (v : Fin n → ℝ), ∑ j, v j = 0 →
      ∑ k, (∑ j, Ops.sinkhorn iters eps (fun _ _ => (0 : ℝ)) j k * v j) ^ 2 ≤
        (1 - g * hβ) ^ 2 * ∑ j, v j ^ 2 := by
    intro _ v hv
    simp only [hann v hv, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, sum_const_zero]
    positivity
  have hexp : 4 * Real.exp (8 * 0) * eps = 4 * eps := by simp
  have hbound := (sinkhorn_stack_disagreement L hn hiters heps.le (by rw [hexp]; exact hsmall)
    (fun _ _ _ => 0) X (fun _ => c) (fun _ => b) σ g hβ 1 W0 R (by simp) hg hβpos hgβ hW0.le zero_le_one hR hX
    hcontr (fun _ => (one_mul W0).ge)).1
  rw [hexp, one_mul] at hbound
  refine ⟨fun i j i' j' => by simp [ha], hann, hdef, hR, hW0, hforce, hbound⟩

end TensorEngine.HyperDepth
