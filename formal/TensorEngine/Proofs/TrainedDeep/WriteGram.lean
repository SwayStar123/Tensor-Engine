/- The Gram of the blocks' writes, in the repo's metric (`ms`, `crossN`), tied to what `rules.depth_coherence` computes.
   A depth sum of K vectors has Q = ms(Σ v_l), D = Σ ms(v_l) and Q - D = the off-diagonal cross sum, at one draw and
   pooled over an event (`poolQ`, `poolD`, `poolX`). Verified here:
   * claims.EQUICORRELATED_SUM (`rules._effective_count`'s source) at the level of mean squares (`equicorrelated_ms`,
     proved by applying the generated statement per coordinate), so the pooled Gram is the claim's K v + K (K - 1) c
     with v = D / K and c = ρ v, ρ = `gramRho` the only such value; ρ = K^-β is K_eff = K^β (β = 0 aligned,
     ρ = 0 the exact orthogonal sum);
   * `assumptions.DEPTH_COHERENCE`'s HDEPTH (`PNHalf0.hdepth`) is the off-diagonal sum of the prop channel being at most
     (κ - 1) times its diagonal at every prefix, i.e. (j - 1) ρ ≤ κ - 1 (`hdepth_iff_off`, `hdepth_iff_rho`); at one
     width it always holds with κ = L (`pool_gram`), so its content is that κ does not depend on the size;
   * HORTH (`PNHalf0.horth`) is the base stream's Pythagoras identity over depth (`horth_iff_pythagoras`), not the
     orthogonality of the branches to each other (`horth_off`);
   * a split v = a + b whose a-parts have zero pooled off-diagonal sums against themselves and against b has the
     excess Q - D of b alone (`pool_split`), the diagonal cross free; an off-diagonal floor bounds the ratio below and
     the multiplier above (`pool_floor`).
   Everything about `db`, `ss` is the engine's channel decomposition of the change, not the executed trained network;
   `xs`, `b` are the executed network at its init weights. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Sums
import TensorEngine.Proofs.TrainedDeep.ThmHalf

set_option linter.unusedSimpArgs false
set_option linter.unusedSectionVars false

open MeasureTheory ProbabilityTheory Finset

namespace TensorEngine.Rules.TrainedDeep

/-! ### one draw -/

theorem crossN_self {n : ℕ} (u : Fin n → ℝ) : crossN u u = ms n u := by
  simp only [crossN, ms, Ops.meanSquare_eq, sq]

theorem crossN_comm {n : ℕ} (u w : Fin n → ℝ) : crossN u w = crossN w u := by
  simp only [crossN, mul_comm]

theorem crossN_add_left {n : ℕ} (u u' w : Fin n → ℝ) :
    crossN (fun i => u i + u' i) w = crossN u w + crossN u' w := by
  simp only [crossN, add_mul, Finset.sum_add_distrib, add_div]

theorem crossN_add_right {n : ℕ} (u w w' : Fin n → ℝ) :
    crossN u (fun i => w i + w' i) = crossN u w + crossN u w' := by
  simp only [crossN, mul_add, Finset.sum_add_distrib, add_div]

/-- The off-diagonal part of a double sum over `range j`. -/
theorem sum_offdiag_range (j : ℕ) (f : ℕ → ℕ → ℝ) :
    ∑ l ∈ range j, ∑ l' ∈ range j, (if l = l' then 0 else f l l')
      = ∑ l ∈ range j, ∑ l' ∈ range j, f l l' - ∑ l ∈ range j, f l l := by
  rw [← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun l hl => ?_
  have hpt : ∀ l', (if l = l' then 0 else f l l') = f l l' - (if l = l' then f l l' else 0) := fun l' => by
    split_ifs with h
    · subst h; ring
    · ring
  simp only [hpt, Finset.sum_sub_distrib, Finset.sum_ite_eq, hl, ite_true]

/-- Q = Σ_l Σ_l' cross. -/
theorem ms_sum_range_cross (n j : ℕ) (v : ℕ → Fin n → ℝ) :
    ms n (fun i => ∑ l ∈ range j, v l i) = ∑ l ∈ range j, ∑ l' ∈ range j, crossN (v l) (v l') := by
  have e : ∀ i, (∑ l ∈ range j, v l i) ^ 2 = ∑ l ∈ range j, ∑ l' ∈ range j, v l i * v l' i := fun i => by
    rw [sq, Finset.sum_mul_sum]
  have hc : ∀ l l', crossN (v l) (v l') = (∑ i, v l i * v l' i) / n := fun _ _ => rfl
  simp only [ms, Ops.meanSquare_eq, hc, e, ← Finset.sum_div]
  congr 1
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun l _ => Finset.sum_comm

/-- **The Gram identity at one draw**: Q = D + the off-diagonal cross sum. -/
theorem ms_sum_range_eq (n j : ℕ) (v : ℕ → Fin n → ℝ) :
    ms n (fun i => ∑ l ∈ range j, v l i) = ∑ l ∈ range j, ms n (v l)
      + ∑ l ∈ range j, ∑ l' ∈ range j, (if l = l' then 0 else crossN (v l) (v l')) := by
  rw [sum_offdiag_range, ms_sum_range_cross]
  simp only [crossN_self]
  ring

/-! ### the equicorrelation value -/

/-- The equicorrelation value of a sum of K terms with Q = the mean square of the sum and D = the sum of the mean
    squares: (Q / D - 1) / (K - 1). Junk at D = 0 and at K = 1; the theorems carry 0 < D and 2 ≤ K. -/
noncomputable def gramRho (K : ℕ) (Q D : ℝ) : ℝ := (Q / D - 1) / ((K : ℝ) - 1)

section Rho

variable {K : ℕ} {Q D : ℝ}

theorem cast_sub_one_pos (hK : 2 ≤ K) : (0 : ℝ) < (K : ℝ) - 1 := by
  have : (2 : ℝ) ≤ K := by exact_mod_cast hK
  linarith

theorem gramRho_mul (hK : 2 ≤ K) (hD : 0 < D) : ((K : ℝ) - 1) * gramRho K Q D * D = Q - D := by
  have h1 := (cast_sub_one_pos hK).ne'
  unfold gramRho
  field_simp

/-- J = Q / D = 1 + (K - 1) ρ. -/
theorem gramRho_ratio (hK : 2 ≤ K) (hD : 0 < D) : Q / D = 1 + ((K : ℝ) - 1) * gramRho K Q D := by
  have h := gramRho_mul (Q := Q) hK hD
  rw [div_eq_iff hD.ne']
  linarith

/-- claims.EQUICORRELATED_SUM's formula K v + K (K - 1) c holds at v = D / K, c = ρ v. -/
theorem gramRho_spec (hK : 2 ≤ K) (hD : 0 < D) :
    Q = (K : ℝ) * (D / K) + (K : ℝ) * ((K : ℝ) - 1) * (gramRho K Q D * (D / K)) := by
  have h1 := cast_sub_one_pos hK
  have hK0 : (K : ℝ) ≠ 0 := by linarith
  have h := gramRho_mul (Q := Q) hK hD
  field_simp
  linarith

/-- ρ is the only relative correlation that reproduces the sum. -/
theorem gramRho_unique (hK : 2 ≤ K) (hD : 0 < D) {c : ℝ}
    (h : Q = (K : ℝ) * (D / K) + (K : ℝ) * ((K : ℝ) - 1) * (c * (D / K))) : c = gramRho K Q D := by
  have h1 := cast_sub_one_pos hK
  have hK0 : (K : ℝ) ≠ 0 := by linarith
  have h2 := gramRho_spec (Q := Q) hK hD
  have h3 : (K : ℝ) * ((K : ℝ) - 1) * (D / K) * (c - gramRho K Q D) = 0 := by linarith
  have h4 : (K : ℝ) * ((K : ℝ) - 1) * (D / K) ≠ 0 := by positivity
  exact sub_eq_zero.1 ((mul_eq_zero.1 h3).resolve_left h4)

theorem gramRho_bounds (hK : 2 ≤ K) (hD : 0 < D) (h0 : 0 ≤ Q) (h1 : Q ≤ K * D) :
    -(1 / ((K : ℝ) - 1)) ≤ gramRho K Q D ∧ gramRho K Q D ≤ 1 := by
  have hK1 := cast_sub_one_pos hK
  have h := gramRho_mul (Q := Q) hK hD
  have hpos : 0 < ((K : ℝ) - 1) * D := mul_pos hK1 hD
  constructor
  · rw [← neg_div, div_le_iff₀ hK1]
    by_contra hc
    rw [not_le] at hc
    nlinarith
  · by_contra hc
    rw [not_le] at hc
    nlinarith

/-- `Coherence.ALIGNED` (K_eff = 1): ρ = 1 iff the sum is the coherent one, Q = K D. -/
theorem gramRho_eq_one_iff (hK : 2 ≤ K) (hD : 0 < D) : gramRho K Q D = 1 ↔ Q = K * D := by
  have hK1 := cast_sub_one_pos hK
  have h := gramRho_mul (Q := Q) hK hD
  have hpos : ((K : ℝ) - 1) * D ≠ 0 := (mul_pos hK1 hD).ne'
  constructor
  · intro e
    rw [e] at h
    linarith
  · intro e
    have : ((K : ℝ) - 1) * D * (gramRho K Q D - 1) = 0 := by linarith
    exact sub_eq_zero.1 ((mul_eq_zero.1 this).resolve_left hpos)

/-- The exact orthogonal sum: ρ = 0 iff Q = D. -/
theorem gramRho_eq_zero_iff (hK : 2 ≤ K) (hD : 0 < D) : gramRho K Q D = 0 ↔ Q = D := by
  have hK1 := cast_sub_one_pos hK
  have h := gramRho_mul (Q := Q) hK hD
  have hpos : ((K : ℝ) - 1) * D ≠ 0 := (mul_pos hK1 hD).ne'
  constructor
  · intro e
    rw [e] at h
    linarith
  · intro e
    have : ((K : ℝ) - 1) * D * gramRho K Q D = 0 := by linarith
    exact (mul_eq_zero.1 this).resolve_left hpos

/-- `rules._effective_count` at a fraction β (K_eff = K^β, relative correlation K^-β): ρ = K^-β iff
    Q = D (1 + (K - 1) K^-β). β = 0 is the aligned sum K D; β = 1, the engine's reading of an independent sum, is
    D (2 - 1/K), within a factor 2 of the exact orthogonal D. -/
theorem gramRho_eq_rpow_iff (hK : 2 ≤ K) (hD : 0 < D) (β : ℝ) :
    gramRho K Q D = (K : ℝ) ^ (-β) ↔ Q = D * (1 + ((K : ℝ) - 1) * (K : ℝ) ^ (-β)) := by
  have hK1 := cast_sub_one_pos hK
  have h := gramRho_mul (Q := Q) hK hD
  have hpos : ((K : ℝ) - 1) * D ≠ 0 := (mul_pos hK1 hD).ne'
  constructor
  · intro e
    rw [e] at h
    linarith
  · intro e
    have : ((K : ℝ) - 1) * D * (gramRho K Q D - (K : ℝ) ^ (-β)) = 0 := by linarith
    exact sub_eq_zero.1 ((mul_eq_zero.1 this).resolve_left hpos)

/-- The engine's reading K v + K² c of claims.EQUICORRELATED_SUM (v = D / K, c = ρ v ≥ 0) is within a factor 2. -/
theorem gramRho_reading (hK : 2 ≤ K) (hD : 0 < D) (hρ : 0 ≤ gramRho K Q D) :
    (D + K * D * gramRho K Q D) / 2 ≤ Q ∧ Q ≤ D + K * D * gramRho K Q D := by
  have hK1 := cast_sub_one_pos hK
  have h := gramRho_mul (Q := Q) hK hD
  have h2 : 0 ≤ D * gramRho K Q D := mul_nonneg hD.le hρ
  have hK2 : (0 : ℝ) ≤ (K : ℝ) - 2 := by
    have : (2 : ℝ) ≤ K := by exact_mod_cast hK
    linarith
  have h3 := mul_nonneg hK2 h2
  constructor <;> nlinarith

/-- HDEPTH's inequality in ρ: Q ≤ κ D iff (K - 1) ρ ≤ κ - 1. -/
theorem le_kappa_iff_rho (hK : 2 ≤ K) (hD : 0 < D) (κ : ℝ) :
    Q ≤ κ * D ↔ ((K : ℝ) - 1) * gramRho K Q D ≤ κ - 1 := by
  have h := gramRho_mul (Q := Q) hK hD
  constructor
  · intro hq
    by_contra hc
    rw [not_le] at hc
    nlinarith
  · intro hq
    nlinarith

end Rho

/-- Nondegenerate at every K ≥ 2: the scalars 2, 1, ..., 1 have D = K + 3, Q = (K + 1)², ρ = (K + 2) / (K + 3),
    strictly inside (0, 1). -/
theorem gramRho_witness (K : ℕ) (hK : 2 ≤ K) :
    ∃ v : ℕ → Fin 1 → ℝ, ∑ l ∈ range K, ms 1 (v l) = (K : ℝ) + 3 ∧
      ms 1 (fun i => ∑ l ∈ range K, v l i) = ((K : ℝ) + 1) ^ 2 ∧
      gramRho K (((K : ℝ) + 1) ^ 2) ((K : ℝ) + 3) = ((K : ℝ) + 2) / ((K : ℝ) + 3) := by
  refine ⟨fun l _ => if l = 0 then 2 else 1, ?_⟩
  set v : ℕ → Fin 1 → ℝ := fun l _ => if l = 0 then 2 else 1 with hv
  obtain ⟨k, rfl⟩ : ∃ k, K = k + 1 := ⟨K - 1, by omega⟩
  have hs : ∀ i : Fin 1, ∑ l ∈ range (k + 1), v l i = (k : ℝ) + 2 := fun i => by
    rw [Finset.sum_range_succ']
    simp [v]
  have hd : ∑ l ∈ range (k + 1), ms 1 (v l) = (k : ℝ) + 4 := by
    rw [Finset.sum_range_succ']
    simp [v, ms, Ops.meanSquare_eq]
    ring
  refine ⟨by rw [hd]; push_cast; ring, ?_, ?_⟩
  · simp only [hs, ms, Ops.meanSquare_eq]
    simp
    ring
  · have h1 := cast_sub_one_pos hK
    unfold gramRho
    push_cast at h1 ⊢
    have h3 : (0 : ℝ) < (k : ℝ) + 1 + 3 := by positivity
    field_simp
    ring

/-! ### claims.EQUICORRELATED_SUM at the level of mean squares -/

section Claim

variable {α : Type*} [MeasureSpace α] [IsProbabilityMeasure (volume : Measure α)]

/-- The generated statement `equicorrelated_sum_identity` with its v and c eliminated. -/
theorem equicorrelated_coord {K : ℕ} (X : Fin K → α → ℝ) (hX : ∀ l, MemLp (X l) 2) :
    (∫ ω, (∑ l, X l ω) ^ 2 = (∑ l, ∫ ω, X l ω ^ 2)
        + ∑ l, ∑ l', (if l = l' then 0 else ∫ ω, X l ω * X l' ω)) ∧
      ∑ l, ∑ l', (if l = l' then 0 else ∫ ω, X l ω * X l' ω) ≤ ((K : ℝ) - 1) * ∑ l, ∫ ω, X l ω ^ 2 := by
  rcases Nat.lt_or_ge K 2 with hK | hK
  · have hO : ∑ l : Fin K, ∑ l' : Fin K, (if l = l' then 0 else ∫ ω, X l ω * X l' ω) = 0 := by
      have : Subsingleton (Fin K) := Fin.subsingleton_iff_le_one.2 (by omega)
      exact Finset.sum_eq_zero fun l _ => Finset.sum_eq_zero fun l' _ => by
        rw [Subsingleton.elim l l']
        simp
    obtain ⟨h1, -⟩ := equicorrelated_sum_identity_holds K (∑ l, ∫ ω, X l ω ^ 2) 0 X hX
      (by
        obtain rfl | rfl : K = 0 ∨ K = 1 := by omega
        · simp
        · simp)
      (by rw [hO]; ring)
    simp only [Ops.sumFin_eq_sum] at h1
    rw [hO, h1]
    obtain rfl | rfl : K = 0 ∨ K = 1 := by omega
    · simp
    · simp
  · have hK1 := cast_sub_one_pos hK
    have hK0 : (K : ℝ) ≠ 0 := by linarith
    obtain ⟨h1, h2, -⟩ := equicorrelated_sum_identity_holds K ((∑ l, ∫ ω, X l ω ^ 2) / K)
      ((∑ l, ∑ l', (if l = l' then 0 else ∫ ω, X l ω * X l' ω)) / (K * ((K : ℝ) - 1))) X hX
      (by field_simp) (by field_simp)
    simp only [Ops.sumFin_eq_sum] at h1
    have e1 : (K : ℝ) * ((K : ℝ) - 1)
        * ((∑ l, ∑ l', (if l = l' then 0 else ∫ ω, X l ω * X l' ω)) / (K * ((K : ℝ) - 1)))
        = ∑ l, ∑ l', (if l = l' then 0 else ∫ ω, X l ω * X l' ω) := by field_simp
    have e2 : (K : ℝ) * ((K : ℝ) - 1) * ((∑ l, ∫ ω, X l ω ^ 2) / K)
        = ((K : ℝ) - 1) * ∑ l, ∫ ω, X l ω ^ 2 := by field_simp
    have e3 : (K : ℝ) * ((∑ l, ∫ ω, X l ω ^ 2) / K) = ∑ l, ∫ ω, X l ω ^ 2 := by field_simp
    exact ⟨by rw [h1, e1, e3], by rw [← e1, ← e2]; exact h2⟩

/-- **claims.EQUICORRELATED_SUM for K random vectors with L² entries**: E ms(Σ_l Y_l) = Σ_l E ms(Y_l) + the
    off-diagonal cross sum, which is at most (K - 1) times the diagonal (relative correlation ≤ 1). -/
theorem equicorrelated_ms {n K : ℕ} (Y : Fin K → α → Fin n → ℝ) (hY : ∀ l i, MemLp (fun ω => Y l ω i) 2) :
    (∫ ω, ms n (fun i => ∑ l, Y l ω i) = (∑ l, ∫ ω, ms n (Y l ω))
        + ∑ l, ∑ l', (if l = l' then 0 else ∫ ω, crossN (Y l ω) (Y l' ω))) ∧
      ∑ l, ∑ l', (if l = l' then 0 else ∫ ω, crossN (Y l ω) (Y l' ω))
        ≤ ((K : ℝ) - 1) * ∑ l, ∫ ω, ms n (Y l ω) := by
  have hsq : ∀ i, Integrable (fun ω => (∑ l, Y l ω i) ^ 2) := fun i =>
    (memLp_finsetSum _ fun l _ => hY l i).integrable_sq
  have hsq1 : ∀ l i, Integrable (fun ω => Y l ω i ^ 2) := fun l i => (hY l i).integrable_sq
  have hpr : ∀ l l' i, Integrable (fun ω => Y l ω i * Y l' ω i) := fun l l' i => (hY l i).integrable_mul (hY l' i)
  have eQ : ∫ ω, ms n (fun i => ∑ l, Y l ω i) = (∑ i, ∫ ω, (∑ l, Y l ω i) ^ 2) / n := by
    simp only [ms, Ops.meanSquare_eq]
    rw [integral_div, integral_finsetSum _ fun i _ => hsq i]
  have eD : ∀ l, ∫ ω, ms n (Y l ω) = (∑ i, ∫ ω, Y l ω i ^ 2) / n := fun l => by
    simp only [ms, Ops.meanSquare_eq]
    rw [integral_div, integral_finsetSum _ fun i _ => hsq1 l i]
  have eX : ∀ l l', ∫ ω, crossN (Y l ω) (Y l' ω) = (∑ i, ∫ ω, Y l ω i * Y l' ω i) / n := fun l l' => by
    simp only [crossN]
    rw [integral_div, integral_finsetSum _ fun i _ => hpr l l' i]
  have eDs : ∑ l, ∫ ω, ms n (Y l ω) = (∑ i, ∑ l, ∫ ω, Y l ω i ^ 2) / n := by
    simp only [eD]
    rw [← Finset.sum_div, Finset.sum_comm]
  have eXs : ∑ l, ∑ l', (if l = l' then 0 else ∫ ω, crossN (Y l ω) (Y l' ω))
      = (∑ i, ∑ l, ∑ l', (if l = l' then 0 else ∫ ω, Y l ω i * Y l' ω i)) / n := by
    have hpt : ∀ l l', (if l = l' then 0 else ∫ ω, crossN (Y l ω) (Y l' ω))
        = (∑ i, (if l = l' then 0 else ∫ ω, Y l ω i * Y l' ω i)) / n := fun l l' => by
      split_ifs
      · simp
      · exact eX l l'
    simp only [hpt, ← Finset.sum_div]
    congr 1
    symm
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun l _ => Finset.sum_comm
  have h1 := fun i => equicorrelated_coord (fun l ω => Y l ω i) (fun l => hY l i)
  rw [eQ, eDs, eXs]
  constructor
  · rw [← add_div, ← Finset.sum_add_distrib]
    congr 1
    exact Finset.sum_congr rfl fun i _ => (h1 i).1
  · rw [← mul_div_assoc, Finset.mul_sum]
    exact div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ => (h1 i).2) (Nat.cast_nonneg n)

end Claim

/-! ### pooled over an event -/

section Pooled

variable {α : Type*} [MeasureSpace α]

/-- Q pooled: E[1_E ms(Σ_(l<j) v_l)]. -/
noncomputable def poolQ (E : Set α) {n : ℕ} (j : ℕ) (v : ℕ → α → Fin n → ℝ) : ℝ :=
  ∫ ω, E.indicator (fun ω => ms n (fun i => ∑ l ∈ range j, v l ω i)) ω

/-- D pooled: Σ_(l<j) E[1_E ms v_l]. -/
noncomputable def poolD (E : Set α) {n : ℕ} (j : ℕ) (v : ℕ → α → Fin n → ℝ) : ℝ :=
  ∑ l ∈ range j, ∫ ω, E.indicator (fun ω => ms n (v l ω)) ω

/-- The pooled off-diagonal cross sum of two families: Σ_(l ≠ l' < j) E[1_E cross(u_l, w_l')]. -/
noncomputable def poolX (E : Set α) {n : ℕ} (j : ℕ) (u w : ℕ → α → Fin n → ℝ) : ℝ :=
  ∑ l ∈ range j, ∑ l' ∈ range j, (if l = l' then 0 else ∫ ω, E.indicator (fun ω => crossN (u l ω) (w l' ω)) ω)

/-- The first j vectors' entries, truncated to E, are in L². -/
def PoolReg (E : Set α) {n : ℕ} (j : ℕ) (v : ℕ → α → Fin n → ℝ) : Prop :=
  ∀ l < j, ∀ i, MemLp (E.indicator fun ω => v l ω i) 2

variable {E : Set α} {n j : ℕ} {u v w : ℕ → α → Fin n → ℝ}

theorem PoolReg.mono (h : PoolReg E j v) {j' : ℕ} (hj : j' ≤ j) : PoolReg E j' v :=
  fun l hl i => h l (by omega) i

theorem PoolReg.add (hu : PoolReg E j u) (hw : PoolReg E j w) :
    PoolReg E j (fun l ω i => u l ω i + w l ω i) := fun l hl i => by
  have e : (E.indicator fun ω => u l ω i + w l ω i)
      = fun ω => E.indicator (fun ω => u l ω i) ω + E.indicator (fun ω => w l ω i) ω := by
    funext ω
    by_cases h : ω ∈ E
    · simp only [Set.indicator_of_mem h]
    · simp only [Set.indicator_of_notMem h, add_zero]
  rw [e]
  exact (hu l hl i).add (hw l hl i)

/-- Vectors measurable and bounded in mean square on a measurable event are regular. -/
theorem poolReg_of_bound [IsFiniteMeasure (volume : Measure α)] (hE : MeasurableSet E)
    (hm : ∀ l < j, AEStronglyMeasurable (v l) volume) {B : ℝ} (hB : ∀ ω ∈ E, ∀ l < j, ms n (v l ω) ≤ B) :
    PoolReg E j v := fun l hl i => by
  have hc : AEStronglyMeasurable (fun ω => v l ω i) volume := (continuous_apply i).comp_aestronglyMeasurable (hm l hl)
  refine MemLp.of_bound (hc.indicator hE) (Real.sqrt (n * B)) (ae_of_all _ fun ω => ?_)
  by_cases h : ω ∈ E
  · rw [Set.indicator_of_mem h, Real.norm_eq_abs]
    refine Real.abs_le_sqrt ?_
    have hn : (0 : ℝ) < n := by exact_mod_cast i.pos
    have h1 : v l ω i ^ 2 ≤ ∑ k, v l ω k ^ 2 :=
      Finset.single_le_sum (f := fun k => v l ω k ^ 2) (fun k _ => sq_nonneg _) (Finset.mem_univ i)
    have h2 : (∑ k, v l ω k ^ 2) = n * ms n (v l ω) := by
      simp only [ms, Ops.meanSquare_eq]
      field_simp
    have h3 := hB ω h l hl
    nlinarith
  · rw [Set.indicator_of_notMem h, norm_zero]
    exact Real.sqrt_nonneg _

theorem ind_ms (E : Set α) (f : α → Fin n → ℝ) (ω : α) :
    ms n (fun i => E.indicator (fun ω => f ω i) ω) = E.indicator (fun ω => ms n (f ω)) ω := by
  by_cases h : ω ∈ E
  · simp only [Set.indicator_of_mem h]
  · simp only [Set.indicator_of_notMem h]
    exact ms_zero' n

theorem ind_crossN (E : Set α) (f g : α → Fin n → ℝ) (ω : α) :
    crossN (fun i => E.indicator (fun ω => f ω i) ω) (fun i => E.indicator (fun ω => g ω i) ω)
      = E.indicator (fun ω => crossN (f ω) (g ω)) ω := by
  by_cases h : ω ∈ E
  · simp only [Set.indicator_of_mem h]
  · simp only [Set.indicator_of_notMem h, crossN, mul_zero, Finset.sum_const_zero, zero_div]

theorem integrable_ind_crossN {f g : α → Fin n → ℝ} (hf : ∀ i, MemLp (E.indicator fun ω => f ω i) 2)
    (hg : ∀ i, MemLp (E.indicator fun ω => g ω i) 2) :
    Integrable (E.indicator fun ω => crossN (f ω) (g ω)) := by
  have e : (E.indicator fun ω => crossN (f ω) (g ω))
      = fun ω => (∑ i, E.indicator (fun ω => f ω i) ω * E.indicator (fun ω => g ω i) ω) / n := by
    funext ω
    rw [← ind_crossN]
    rfl
  rw [e]
  exact (integrable_finsetSum _ fun i _ => (hf i).integrable_mul (hg i)).div_const _

theorem poolD_nonneg (E : Set α) (j : ℕ) (v : ℕ → α → Fin n → ℝ) : 0 ≤ poolD E j v :=
  Finset.sum_nonneg fun _ _ => integral_nonneg fun _ => Set.indicator_nonneg (fun _ _ => ms_nonneg _ _) _

theorem poolQ_nonneg (E : Set α) (j : ℕ) (v : ℕ → α → Fin n → ℝ) : 0 ≤ poolQ E j v :=
  integral_nonneg fun _ => Set.indicator_nonneg (fun _ _ => ms_nonneg _ _) _

/-- **The pooled Gram identity, from claims.EQUICORRELATED_SUM**: Q = D + X, and X ≤ (j - 1) D. -/
theorem pool_gram [IsProbabilityMeasure (volume : Measure α)] (hv : PoolReg E j v) :
    poolQ E j v = poolD E j v + poolX E j v v ∧ poolX E j v v ≤ ((j : ℝ) - 1) * poolD E j v := by
  have h := equicorrelated_ms (fun (l : Fin j) ω i => E.indicator (fun ω => v l ω i) ω) fun l i => hv l l.2 i
  have eQ : (fun ω => ms n (fun i => ∑ l : Fin j, E.indicator (fun ω => v l ω i) ω))
      = E.indicator (fun ω => ms n (fun i => ∑ l ∈ range j, v l ω i)) := by
    funext ω
    by_cases hω : ω ∈ E
    · simp only [Set.indicator_of_mem hω]
      congr 1
      funext i
      exact Fin.sum_univ_eq_sum_range (fun l => v l ω i) j
    · simp only [Set.indicator_of_notMem hω, Finset.sum_const_zero]
      exact ms_zero' n
  have eD : ∑ l : Fin j, ∫ ω, ms n (fun i => E.indicator (fun ω => v l ω i) ω) = poolD E j v := by
    simp only [ind_ms]
    exact Fin.sum_univ_eq_sum_range (fun l => ∫ ω, E.indicator (fun ω => ms n (v l ω)) ω) j
  have eX : ∑ l : Fin j, ∑ l' : Fin j, (if l = l' then 0 else
      ∫ ω, crossN (fun i => E.indicator (fun ω => v l ω i) ω) (fun i => E.indicator (fun ω => v l' ω i) ω))
      = poolX E j v v := by
    simp only [ind_crossN, Fin.ext_iff]
    rw [poolX, ← Fin.sum_univ_eq_sum_range (fun l => ∑ l' ∈ range j,
      (if l = l' then 0 else ∫ ω, E.indicator (fun ω => crossN (v l ω) (v l' ω)) ω)) j]
    refine Finset.sum_congr rfl fun l _ => ?_
    exact Fin.sum_univ_eq_sum_range (fun l' => if (l : ℕ) = l' then 0 else
      ∫ ω, E.indicator (fun ω => crossN (v l ω) (v l' ω)) ω) j
  rw [eD, eX, eQ] at h
  exact h

/-- Cauchy–Schwarz, pooled: 0 ≤ Q ≤ j D, i.e. ρ ∈ [-1/(j - 1), 1]. -/
theorem poolQ_le [IsProbabilityMeasure (volume : Measure α)] (hv : PoolReg E j v) :
    poolQ E j v ≤ j * poolD E j v := by
  obtain ⟨h1, h2⟩ := pool_gram hv
  linarith

theorem poolX_one (E : Set α) (u w : ℕ → α → Fin n → ℝ) : poolX E 1 u w = 0 := by
  simp [poolX]

/-- The pooled HDEPTH inequality at one prefix is a bound on the off-diagonal sum. -/
theorem pool_le_kappa_iff_off [IsProbabilityMeasure (volume : Measure α)] (hv : PoolReg E j v) (κ : ℝ) :
    poolQ E j v ≤ κ * poolD E j v ↔ poolX E j v v ≤ (κ - 1) * poolD E j v := by
  rw [(pool_gram hv).1]
  constructor <;> intro h <;> linarith

/-- The same in ρ. A prefix with no energy (D = 0, then Q = 0) satisfies it for every κ. -/
theorem pool_le_kappa_iff_rho [IsProbabilityMeasure (volume : Measure α)] (hv : PoolReg E j v) (κ : ℝ) :
    poolQ E j v ≤ κ * poolD E j v
      ↔ poolD E j v = 0 ∨ ((j : ℝ) - 1) * gramRho j (poolQ E j v) (poolD E j v) ≤ κ - 1 := by
  obtain ⟨h1, h2⟩ := pool_gram hv
  have hD := poolD_nonneg E j v
  have hQ := poolQ_nonneg E j v
  rcases hD.eq_or_lt with h0 | hpos
  · have hQ0 : poolQ E j v = 0 := by
      rw [← h0] at h2
      nlinarith
    simp [← h0, hQ0]
  · have hne : poolD E j v ≠ 0 := hpos.ne'
    rcases Nat.lt_or_ge j 2 with hj | hj
    · obtain rfl | rfl : j = 0 ∨ j = 1 := by omega
      · simp [poolD] at hpos
      · rw [poolX_one] at h1
        simp only [hne, false_or, Nat.cast_one, sub_self, zero_mul]
        rw [h1, add_zero]
        constructor <;> intro h <;> nlinarith
    · simp only [hne, false_or]
      exact le_kappa_iff_rho hj hpos κ

/-- κ < 1 is impossible once the first vector has energy. -/
theorem one_le_kappa [IsProbabilityMeasure (volume : Measure α)] (hv : PoolReg E 1 v) (hD : 0 < poolD E 1 v)
    {κ : ℝ} (h : poolQ E 1 v ≤ κ * poolD E 1 v) : 1 ≤ κ := by
  rw [(pool_gram hv).1, poolX_one, add_zero] at h
  by_contra hc
  rw [not_le] at hc
  nlinarith

theorem poolX_comm (E : Set α) (j : ℕ) (u w : ℕ → α → Fin n → ℝ) : poolX E j u w = poolX E j w u := by
  unfold poolX
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun l _ => Finset.sum_congr rfl fun l' _ => ?_
  have e : ∀ a b, (fun ω => crossN (u a ω) (w b ω)) = fun ω => crossN (w b ω) (u a ω) := fun a b =>
    funext fun ω => crossN_comm _ _
  rw [e l' l]
  simp only [eq_comm (a := l')]

theorem poolX_add_left (hu : PoolReg E j u) (hv : PoolReg E j v) (hw : PoolReg E j w) :
    poolX E j (fun l ω i => u l ω i + v l ω i) w = poolX E j u w + poolX E j v w := by
  unfold poolX
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun l hl => ?_
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun l' hl' => ?_
  have hl := Finset.mem_range.1 hl
  have hl' := Finset.mem_range.1 hl'
  split_ifs
  · simp
  · have e : (E.indicator fun ω => crossN (fun i => u l ω i + v l ω i) (w l' ω))
        = fun ω => E.indicator (fun ω => crossN (u l ω) (w l' ω)) ω
          + E.indicator (fun ω => crossN (v l ω) (w l' ω)) ω := by
      funext ω
      by_cases h : ω ∈ E
      · simp only [Set.indicator_of_mem h, crossN_add_left]
      · simp only [Set.indicator_of_notMem h, add_zero]
    rw [e]
    exact integral_add (integrable_ind_crossN (hu l hl) (hw l' hl')) (integrable_ind_crossN (hv l hl) (hw l' hl'))

/-- **The split**: v = a + b with the a-parts' pooled off-diagonal sums zero against themselves and against b has
    the excess Q - D of b alone. The diagonal cross Σ_l E cross(a_l, b_l) is free: it moves Q and D equally. -/
theorem pool_split [IsProbabilityMeasure (volume : Measure α)] {a b : ℕ → α → Fin n → ℝ} (ha : PoolReg E j a)
    (hb : PoolReg E j b) (haa : poolX E j a a = 0) (hab : poolX E j a b = 0) :
    poolQ E j (fun l ω i => a l ω i + b l ω i) - poolD E j (fun l ω i => a l ω i + b l ω i)
      = poolQ E j b - poolD E j b := by
  have hs := ha.add hb
  rw [(pool_gram hs).1, (pool_gram hb).1, poolX_add_left ha hb hs, poolX_comm E j a, poolX_comm E j b,
    poolX_add_left ha hb ha, poolX_add_left ha hb hb, haa, poolX_comm E j b a, hab]
  ring

/-- **An off-diagonal floor**: if the pooled off-diagonal sum of L ≥ 2 vectors is at least k L (L - 1), k > 0, then
    (i) with D ≤ L B the ratio has Q / D - 1 ≥ k (L - 1) / B, and (ii) a multiplier c whose scaled sum stays bounded,
    c² Q ≤ s², is at most s / √(k L (L - 1)). The floor is a hypothesis: nothing here proves it for a trained network. -/
theorem pool_floor [IsProbabilityMeasure (volume : Measure α)] {L : ℕ} (hv : PoolReg E L v) (hL : 2 ≤ L) {k : ℝ}
    (hk : 0 < k) (hpos : k * L * ((L : ℝ) - 1) ≤ poolX E L v v) :
    (∀ B : ℝ, 0 < poolD E L v → poolD E L v ≤ L * B → k * ((L : ℝ) - 1) / B ≤ poolQ E L v / poolD E L v - 1) ∧
      ∀ c s : ℝ, 0 ≤ s → c ^ 2 * poolQ E L v ≤ s ^ 2 → |c| ≤ s / Real.sqrt (k * L * ((L : ℝ) - 1)) := by
  have hL1 := cast_sub_one_pos hL
  have hL0 : (0 : ℝ) < L := by linarith
  have hg := (pool_gram hv).1
  have hD := poolD_nonneg E L v
  refine ⟨fun B hD0 hB => ?_, fun c s hs hmk => ?_⟩
  · have hBpos : 0 < B := by
      by_contra hc
      rw [not_lt] at hc
      nlinarith
    have e : poolQ E L v / poolD E L v - 1 = poolX E L v v / poolD E L v := by
      rw [hg]
      field_simp
      ring
    rw [e, div_le_div_iff₀ hBpos hD0]
    have h1 : k * ((L : ℝ) - 1) * poolD E L v ≤ k * ((L : ℝ) - 1) * (L * B) :=
      mul_le_mul_of_nonneg_left hB (by positivity)
    nlinarith
  · have hr : 0 < k * L * ((L : ℝ) - 1) := by positivity
    have hsq := Real.sqrt_pos.2 hr
    have h1 : (|c| * Real.sqrt (k * L * ((L : ℝ) - 1))) ^ 2 ≤ s ^ 2 := by
      rw [mul_pow, sq_abs, Real.sq_sqrt hr.le]
      have : c ^ 2 * (k * L * ((L : ℝ) - 1)) ≤ c ^ 2 * poolQ E L v :=
        mul_le_mul_of_nonneg_left (by linarith) (sq_nonneg c)
      linarith
    rw [le_div_iff₀ hsq]
    exact (abs_le_of_sq_le_sq' h1 hs).2

end Pooled

/-! ### the pre-norm stack -/

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
variable {d0 n m d3 : ℝ → ℕ}

namespace PNNet

variable (M : PNNet Ω d0 n m d3)

/-- The base point's branches b_l (the executed network at its init weights). -/
noncomputable def branchFam (N : ℝ) : ℕ → Ω N → Fin (n N) → ℝ := fun l ω => M.b N ω l

/-- The blocks' changes through their init maps (channel prop): the family HDEPTH is about. -/
noncomputable def propFam (N : ℝ) : ℕ → Ω N → Fin (n N) → ℝ := fun l ω => M.db N ω l 2

/-- The blocks' other changes: their own updates and the grown maps' parts (shared + local + prop_grown), which
    `rules.depth_coherence` reads aligned. -/
noncomputable def ownFam (N : ℝ) : ℕ → Ω N → Fin (n N) → ℝ := fun l ω i => M.db N ω l 0 i + M.db N ω l 1 i + M.db N ω l 3 i

/-- **The base stream's Gram at one draw**: ms(x_j - x_0) = k² (Σ ms b_l + the off-diagonal cross sum). -/
theorem ms_xs_sub (N : ℝ) (ω : Ω N) (j : ℕ) :
    ms (n N) (fun i => M.xs N ω j i - M.xs N ω 0 i) = M.kres N ^ 2 * (∑ l ∈ range j, ms (n N) (M.b N ω l)
      + ∑ l ∈ range j, ∑ l' ∈ range j, (if l = l' then 0 else crossN (M.b N ω l) (M.b N ω l'))) := by
  rw [← ms_sum_range_eq, ← ms_smul, M.xs_eq N ω j]
  congr 1
  funext i
  ring

/-- The model's stream change at one draw: s_j - s_0 = k Σ_(l<j) (prop + own)_l. -/
theorem ss_sub (N : ℝ) (ω : Ω N) (j : ℕ) :
    (fun i => M.ss N ω j i - M.ss N ω 0 i)
      = fun i => M.kres N * ∑ l ∈ range j, (M.propFam N l ω i + M.ownFam N l ω i) := by
  rw [M.ss_eq N ω j]
  funext i
  simp only [propFam, ownFam, propSum, Finset.sum_add_distrib]
  ring

/-- Pythagoras with its cross terms: ms x_j = ms x_0 + k² Σ ms b_l + 2 k Σ cross(x_l, b_l). -/
theorem ms_xs_eq (N : ℝ) (ω : Ω N) (j : ℕ) :
    ms (n N) (M.xs N ω j) = ms (n N) (M.xs N ω 0) + M.kres N ^ 2 * ∑ l ∈ range j, ms (n N) (M.b N ω l)
      + 2 * M.kres N * ∑ l ∈ range j, crossN (M.xs N ω l) (M.b N ω l) := by
  induction j with
  | zero => simp
  | succ j ih =>
    rw [M.xs_succ N ω j, ms_add_smul, ih, Finset.sum_range_succ, Finset.sum_range_succ]
    ring

/-- The cross term HORTH kills, in the Gram's terms: cross(x_l, b_l) = cross(x_0, b_l) + k Σ_(l'<l) cross(b_l', b_l). -/
theorem crossN_xs_b (N : ℝ) (ω : Ω N) (l : ℕ) :
    crossN (M.xs N ω l) (M.b N ω l)
      = crossN (M.xs N ω 0) (M.b N ω l) + M.kres N * ∑ l' ∈ range l, crossN (M.b N ω l') (M.b N ω l) := by
  rw [M.xs_eq N ω l, crossN_add_left]
  congr 1
  simp only [crossN]
  rw [← Finset.sum_div, ← mul_div_assoc]
  congr 1
  rw [Finset.sum_comm, Finset.mul_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [← Finset.sum_mul]
  ring

end PNNet

section Bridge

variable {M : PNNet Ω d0 n m d3} {Lb : ℝ → ℕ} {E : ∀ N, Set (Ω N)}

/-- The prop family is regular on an event where its mean squares are bounded (as on the theorems' operator-norm
    event, `dbW_le`). -/
theorem propFam_reg (H : PNMeas M) (heps : 0 < M.eps) {N : ℝ} (hE : MeasurableSet (E N)) {j : ℕ} {B : ℝ}
    (hB : ∀ ω ∈ E N, ∀ l < j, ms (n N) (M.db N ω l 2) ≤ B) : PoolReg (E N) j (M.propFam N) :=
  poolReg_of_bound hE (fun l _ => (continuous_apply 2).comp_aestronglyMeasurable (M.aesm_db H heps N l)) hB

theorem branchFam_reg (H : PNMeas M) (heps : 0 < M.eps) {N : ℝ} (hE : MeasurableSet (E N)) {j : ℕ} {B : ℝ}
    (hB : ∀ ω ∈ E N, ∀ l < j, ms (n N) (M.b N ω l) ≤ B) : PoolReg (E N) j (M.branchFam N) :=
  poolReg_of_bound hE (fun l _ => M.aesm_b H heps N l) hB

/-- **HDEPTH is a bound on the prop channel's off-diagonal Gram sum**: the hypothesis `PNHalf0.hdepth` holds iff the
    pooled cross terms of the blocks' prop changes are at most (κ - 1) times the diagonal at every prefix. -/
theorem hdepth_iff_off (hreg : ∀ N : ℝ, 1 ≤ N → PoolReg (E N) (Lb N) (M.propFam N)) :
    (∃ κ : ℝ, 0 ≤ κ ∧ ∀ N : ℝ, 1 ≤ N → ∀ j ≤ Lb N,
      ∫ ω, (E N).indicator (fun ω => ms (n N) (fun i => ∑ l ∈ range j, M.db N ω l 2 i)) ω
        ≤ κ * ∑ l ∈ range j, ∫ ω, (E N).indicator (fun ω => ms (n N) (M.db N ω l 2)) ω)
      ↔ ∃ κ : ℝ, 0 ≤ κ ∧ ∀ N : ℝ, 1 ≤ N → ∀ j ≤ Lb N,
        poolX (E N) j (M.propFam N) (M.propFam N) ≤ (κ - 1) * poolD (E N) j (M.propFam N) := by
  refine exists_congr fun κ => and_congr_right fun _ => forall_congr' fun N => forall_congr' fun hN =>
    forall_congr' fun j => forall_congr' fun hj => ?_
  exact pool_le_kappa_iff_off ((hreg N hN).mono hj) κ

/-- **HDEPTH in ρ**: at every prefix with energy, (j - 1) ρ_prop ≤ κ - 1 (J_prop ≤ κ). -/
theorem hdepth_iff_rho (hreg : ∀ N : ℝ, 1 ≤ N → PoolReg (E N) (Lb N) (M.propFam N)) :
    (∃ κ : ℝ, 0 ≤ κ ∧ ∀ N : ℝ, 1 ≤ N → ∀ j ≤ Lb N,
      ∫ ω, (E N).indicator (fun ω => ms (n N) (fun i => ∑ l ∈ range j, M.db N ω l 2 i)) ω
        ≤ κ * ∑ l ∈ range j, ∫ ω, (E N).indicator (fun ω => ms (n N) (M.db N ω l 2)) ω)
      ↔ ∃ κ : ℝ, 0 ≤ κ ∧ ∀ N : ℝ, 1 ≤ N → ∀ j ≤ Lb N, poolD (E N) j (M.propFam N) = 0 ∨
        ((j : ℝ) - 1) * gramRho j (poolQ (E N) j (M.propFam N)) (poolD (E N) j (M.propFam N)) ≤ κ - 1 := by
  refine exists_congr fun κ => and_congr_right fun _ => forall_congr' fun N => forall_congr' fun hN =>
    forall_congr' fun j => forall_congr' fun hj => ?_
  exact pool_le_kappa_iff_rho ((hreg N hN).mono hj) κ

/-- At one width HDEPTH's inequality holds with κ = the depth, for any network and any training: the hypothesis says
    that κ does not grow with the size. -/
theorem hdepth_at_width {N : ℝ} {j : ℕ} (hreg : PoolReg (E N) j (M.propFam N)) :
    ∫ ω, (E N).indicator (fun ω => ms (n N) (fun i => ∑ l ∈ range j, M.db N ω l 2 i)) ω
      ≤ j * ∑ l ∈ range j, ∫ ω, (E N).indicator (fun ω => ms (n N) (M.db N ω l 2)) ω :=
  poolQ_le hreg

/-- **The base stream's pooled Gram**: E[1_E ms(x_j - x_0)] = k² (D + X) of the branches. -/
theorem pool_xs_sub {N : ℝ} {j : ℕ} (hreg : PoolReg (E N) j (M.branchFam N)) :
    ∫ ω, (E N).indicator (fun ω => ms (n N) (fun i => M.xs N ω j i - M.xs N ω 0 i)) ω
      = M.kres N ^ 2 * (poolD (E N) j (M.branchFam N) + poolX (E N) j (M.branchFam N) (M.branchFam N)) := by
  rw [← (pool_gram hreg).1, poolQ, ← integral_const_mul]
  congr 1
  funext ω
  by_cases h : ω ∈ E N
  · simp only [Set.indicator_of_mem h, ← ms_smul, M.xs_eq N ω j, PNNet.branchFam]
    congr 1
    funext i
    ring
  · simp only [Set.indicator_of_notMem h, mul_zero]

/-- The base stream's mean square over depth: E[1_E ms x_j] = E[1_E ms x_0] + k² Σ_(l<j) E[1_E ms b_l] at every prefix
    iff every k E[1_E cross(x_l, b_l)] vanishes. -/
theorem pythagoras_iff {N : ℝ} {L : ℕ}
    (hIx : ∀ l ≤ L, Integrable ((E N).indicator fun ω => ms (n N) (M.xs N ω l)))
    (hIb : ∀ l < L, Integrable ((E N).indicator fun ω => ms (n N) (M.b N ω l)))
    (hIc : ∀ l < L, Integrable ((E N).indicator fun ω => crossN (M.xs N ω l) (M.b N ω l))) :
    (∀ l < L, M.kres N * ∫ ω, (E N).indicator (fun ω => crossN (M.xs N ω l) (M.b N ω l)) ω = 0)
      ↔ ∀ j ≤ L, ∫ ω, (E N).indicator (fun ω => ms (n N) (M.xs N ω j)) ω
        = (∫ ω, (E N).indicator (fun ω => ms (n N) (M.xs N ω 0)) ω)
          + M.kres N ^ 2 * ∑ l ∈ range j, ∫ ω, (E N).indicator (fun ω => ms (n N) (M.b N ω l)) ω := by
  have step : ∀ l < L, ∫ ω, (E N).indicator (fun ω => ms (n N) (M.xs N ω (l + 1))) ω
      = (∫ ω, (E N).indicator (fun ω => ms (n N) (M.xs N ω l)) ω)
        + M.kres N ^ 2 * (∫ ω, (E N).indicator (fun ω => ms (n N) (M.b N ω l)) ω)
        + 2 * (M.kres N * ∫ ω, (E N).indicator (fun ω => crossN (M.xs N ω l) (M.b N ω l)) ω) := by
    intro l hl
    have e : ∀ ω, (E N).indicator (fun ω => ms (n N) (M.xs N ω (l + 1))) ω
        = (E N).indicator (fun ω => ms (n N) (M.xs N ω l)) ω
          + M.kres N ^ 2 * (E N).indicator (fun ω => ms (n N) (M.b N ω l)) ω
          + 2 * M.kres N * (E N).indicator (fun ω => crossN (M.xs N ω l) (M.b N ω l)) ω := fun ω => by
      by_cases h : ω ∈ E N
      · simp only [Set.indicator_of_mem h, M.xs_succ N ω l, ms_add_smul]
      · simp only [Set.indicator_of_notMem h, mul_zero, add_zero]
    have i1 : Integrable fun ω => M.kres N ^ 2 * (E N).indicator (fun ω => ms (n N) (M.b N ω l)) ω :=
      (hIb l hl).const_mul _
    have i2 : Integrable fun ω => (E N).indicator (fun ω => ms (n N) (M.xs N ω l)) ω
        + M.kres N ^ 2 * (E N).indicator (fun ω => ms (n N) (M.b N ω l)) ω := (hIx l hl.le).add i1
    have i3 : Integrable fun ω => 2 * M.kres N * (E N).indicator (fun ω => crossN (M.xs N ω l) (M.b N ω l)) ω :=
      (hIc l hl).const_mul _
    rw [integral_congr_ae (ae_of_all _ e), integral_add i2 i3, integral_add (hIx l hl.le) i1, integral_const_mul,
      integral_const_mul]
    ring
  constructor
  · intro h j
    induction j with
    | zero => intro _; simp
    | succ j ih =>
      intro hj
      rw [step j (by omega), ih (by omega), h j (by omega), Finset.sum_range_succ]
      ring
  · intro h l hl
    have h1 := h (l + 1) (by omega)
    have h0 := h l (by omega)
    rw [step l hl, h0, Finset.sum_range_succ] at h1
    linarith

/-- **HORTH is the base stream's Pythagoras identity over depth**: with k ≠ 0, the branches are orthogonal on E to
    the stream they are added to iff E[1_E ms x_j] = E[1_E ms x_0] + k² Σ_(l<j) E[1_E ms b_l] at every prefix. -/
theorem horth_iff_pythagoras {N : ℝ} {L : ℕ} (hk : M.kres N ≠ 0)
    (hIx : ∀ l ≤ L, Integrable ((E N).indicator fun ω => ms (n N) (M.xs N ω l)))
    (hIb : ∀ l < L, Integrable ((E N).indicator fun ω => ms (n N) (M.b N ω l)))
    (hIc : ∀ l < L, Integrable ((E N).indicator fun ω => crossN (M.xs N ω l) (M.b N ω l))) :
    (∀ l < L, ∫ ω, (E N).indicator (fun ω => crossN (M.xs N ω l) (M.b N ω l)) ω = 0)
      ↔ ∀ j ≤ L, ∫ ω, (E N).indicator (fun ω => ms (n N) (M.xs N ω j)) ω
        = (∫ ω, (E N).indicator (fun ω => ms (n N) (M.xs N ω 0)) ω)
          + M.kres N ^ 2 * ∑ l ∈ range j, ∫ ω, (E N).indicator (fun ω => ms (n N) (M.b N ω l)) ω := by
  rw [← pythagoras_iff hIx hIb hIc]
  exact forall_congr' fun l => forall_congr' fun _ => ⟨fun h => by rw [h, mul_zero],
    fun h => (mul_eq_zero.1 h).resolve_left hk⟩

/-- **What HORTH leaves of the branches' Gram**: under the Pythagoras identity at a prefix, the branches' pooled
    off-diagonal sum is not zero but cancels the embedding's cross term, k² X + 2 E[1_E cross(x_0, x_j - x_0)] = 0. -/
theorem horth_off {N : ℝ} {j : ℕ} (hreg : PoolReg (E N) j (M.branchFam N))
    (hI0 : Integrable ((E N).indicator fun ω => ms (n N) (M.xs N ω 0)))
    (hId : Integrable ((E N).indicator fun ω => ms (n N) (fun i => M.xs N ω j i - M.xs N ω 0 i)))
    (hIc : Integrable ((E N).indicator fun ω => crossN (M.xs N ω 0) (fun i => M.xs N ω j i - M.xs N ω 0 i)))
    (hP : ∫ ω, (E N).indicator (fun ω => ms (n N) (M.xs N ω j)) ω
      = (∫ ω, (E N).indicator (fun ω => ms (n N) (M.xs N ω 0)) ω) + M.kres N ^ 2 * poolD (E N) j (M.branchFam N)) :
    M.kres N ^ 2 * poolX (E N) j (M.branchFam N) (M.branchFam N)
      + 2 * ∫ ω, (E N).indicator (fun ω => crossN (M.xs N ω 0) (fun i => M.xs N ω j i - M.xs N ω 0 i)) ω = 0 := by
  have e : ∀ ω, (E N).indicator (fun ω => ms (n N) (M.xs N ω j)) ω
      = (E N).indicator (fun ω => ms (n N) (M.xs N ω 0)) ω
        + (E N).indicator (fun ω => ms (n N) (fun i => M.xs N ω j i - M.xs N ω 0 i)) ω
        + 2 * (E N).indicator (fun ω => crossN (M.xs N ω 0) (fun i => M.xs N ω j i - M.xs N ω 0 i)) ω := fun ω => by
    by_cases h : ω ∈ E N
    · simp only [Set.indicator_of_mem h]
      have h1 := ms_add_smul (n N) 1 (M.xs N ω 0) (fun i => M.xs N ω j i - M.xs N ω 0 i)
      have h2 : (fun i => M.xs N ω 0 i + 1 * (M.xs N ω j i - M.xs N ω 0 i)) = M.xs N ω j := by
        funext i
        ring
      rw [h2] at h1
      rw [h1]
      ring
    · simp only [Set.indicator_of_notMem h, mul_zero, add_zero]
  have i3 : Integrable fun ω =>
      2 * (E N).indicator (fun ω => crossN (M.xs N ω 0) (fun i => M.xs N ω j i - M.xs N ω 0 i)) ω := hIc.const_mul _
  have i2 : Integrable fun ω => (E N).indicator (fun ω => ms (n N) (M.xs N ω 0)) ω
      + (E N).indicator (fun ω => ms (n N) (fun i => M.xs N ω j i - M.xs N ω 0 i)) ω := hI0.add hId
  rw [integral_congr_ae (ae_of_all _ e), integral_add i2 i3, integral_add hI0 hId, integral_const_mul,
    pool_xs_sub hreg] at hP
  linarith

/-- **The model's stream change under the split**: if the prop changes' pooled off-diagonal sums vanish against
    themselves (HDEPTH with equality at κ = 1, `E_ms_Sw`) and against the own changes, the excess of
    E[1_E ms(s_j - s_0)] over its diagonal is the own changes' off-diagonal sum alone. -/
theorem pool_ss_sub_split {N : ℝ} {j : ℕ} (hp : PoolReg (E N) j (M.propFam N)) (ho : PoolReg (E N) j (M.ownFam N))
    (hpp : poolX (E N) j (M.propFam N) (M.propFam N) = 0) (hpo : poolX (E N) j (M.propFam N) (M.ownFam N) = 0) :
    ∫ ω, (E N).indicator (fun ω => ms (n N) (fun i => M.ss N ω j i - M.ss N ω 0 i)) ω
      = M.kres N ^ 2 * (poolD (E N) j (fun l ω i => M.propFam N l ω i + M.ownFam N l ω i)
        + poolX (E N) j (M.ownFam N) (M.ownFam N)) := by
  have hs := pool_split hp ho hpp hpo
  have hg := (pool_gram ho).1
  have e : ∫ ω, (E N).indicator (fun ω => ms (n N) (fun i => M.ss N ω j i - M.ss N ω 0 i)) ω
      = M.kres N ^ 2 * poolQ (E N) j (fun l ω i => M.propFam N l ω i + M.ownFam N l ω i) := by
    rw [poolQ, ← integral_const_mul]
    congr 1
    funext ω
    by_cases h : ω ∈ E N
    · simp only [Set.indicator_of_mem h, ← ms_smul, M.ss_sub N ω j]
    · simp only [Set.indicator_of_notMem h, mul_zero]
  rw [e]
  congr 1
  linarith

/-- **The multiplier under an off-diagonal floor**, for the model's stream change: if the pooled off-diagonal sum of
    the L ≥ 2 blocks' total changes per unit multiplier is at least κ₀ L (L - 1) and E[1_E ms(s_L - s_0)] ≤ s², then
    |k| ≤ s / √(κ₀ L (L - 1)). -/
theorem kres_le_of_floor {N : ℝ} {L : ℕ} (hp : PoolReg (E N) L (M.propFam N)) (ho : PoolReg (E N) L (M.ownFam N))
    (hL : 2 ≤ L) {k s : ℝ} (hk : 0 < k) (hs : 0 ≤ s)
    (hpos : k * L * ((L : ℝ) - 1) ≤ poolX (E N) L (fun l ω i => M.propFam N l ω i + M.ownFam N l ω i)
      (fun l ω i => M.propFam N l ω i + M.ownFam N l ω i))
    (hmk : ∫ ω, (E N).indicator (fun ω => ms (n N) (fun i => M.ss N ω L i - M.ss N ω 0 i)) ω ≤ s ^ 2) :
    |M.kres N| ≤ s / Real.sqrt (k * L * ((L : ℝ) - 1)) := by
  refine (pool_floor (hp.add ho) hL hk hpos).2 (M.kres N) s hs ?_
  have e : ∫ ω, (E N).indicator (fun ω => ms (n N) (fun i => M.ss N ω L i - M.ss N ω 0 i)) ω
      = M.kres N ^ 2 * poolQ (E N) L (fun l ω i => M.propFam N l ω i + M.ownFam N l ω i) := by
    rw [poolQ, ← integral_const_mul]
    congr 1
    funext ω
    by_cases h : ω ∈ E N
    · simp only [Set.indicator_of_mem h, ← ms_smul, M.ss_sub N ω L]
    · simp only [Set.indicator_of_notMem h, mul_zero]
  rw [← e]
  exact hmk

/-- `PNHalf0`'s HDEPTH as the off-diagonal bound. -/
theorem PNHalf0.off_le (Hh : PNHalf0 M Lb E) (hreg : ∀ N : ℝ, 1 ≤ N → PoolReg (E N) (Lb N) (M.propFam N)) :
    ∃ κ : ℝ, 0 ≤ κ ∧ ∀ N : ℝ, 1 ≤ N → ∀ j ≤ Lb N,
      poolX (E N) j (M.propFam N) (M.propFam N) ≤ (κ - 1) * poolD (E N) j (M.propFam N) :=
  (hdepth_iff_off hreg).1 Hh.hdepth

/-- `PNHalf0`'s HDEPTH in ρ. -/
theorem PNHalf0.rho_le (Hh : PNHalf0 M Lb E) (hreg : ∀ N : ℝ, 1 ≤ N → PoolReg (E N) (Lb N) (M.propFam N)) :
    ∃ κ : ℝ, 0 ≤ κ ∧ ∀ N : ℝ, 1 ≤ N → ∀ j ≤ Lb N, poolD (E N) j (M.propFam N) = 0 ∨
      ((j : ℝ) - 1) * gramRho j (poolQ (E N) j (M.propFam N)) (poolD (E N) j (M.propFam N)) ≤ κ - 1 :=
  (hdepth_iff_rho hreg).1 Hh.hdepth

/-- `PNHalf0`'s HORTH as the base stream's Pythagoras identity. -/
theorem PNHalf0.pythagoras (Hh : PNHalf0 M Lb E) {N : ℝ}
    (hIx : ∀ l ≤ Lb N, Integrable ((E N).indicator fun ω => ms (n N) (M.xs N ω l)))
    (hIb : ∀ l < Lb N, Integrable ((E N).indicator fun ω => ms (n N) (M.b N ω l)))
    (hIc : ∀ l < Lb N, Integrable ((E N).indicator fun ω => crossN (M.xs N ω l) (M.b N ω l))) :
    ∀ j ≤ Lb N, ∫ ω, (E N).indicator (fun ω => ms (n N) (M.xs N ω j)) ω
      = (∫ ω, (E N).indicator (fun ω => ms (n N) (M.xs N ω 0)) ω)
        + M.kres N ^ 2 * ∑ l ∈ range j, ∫ ω, (E N).indicator (fun ω => ms (n N) (M.b N ω l)) ω :=
  (pythagoras_iff hIx hIb hIc).1 fun l hl => by rw [Hh.horth N l hl, mul_zero]

end Bridge

end TensorEngine.Rules.TrainedDeep
