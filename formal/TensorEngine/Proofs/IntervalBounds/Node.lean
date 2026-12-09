/- One node of the interval recurrence (T3 (6)), deterministic "eventually" form: a nonnegative quantity bounded by a
   max-plus rule in real powers of its inputs is O(n^box) when its positive-slope inputs are O(n^u) and its
   negative-slope inputs are eventually at least c₀ n^l. -/
import Mathlib.Analysis.Asymptotics.Defs
import TensorEngine.Proofs.IntervalBounds.Defs

open Filter Asymptotics

namespace TensorEngine.IntervalBounds

variable {ι κ : Type*} [Fintype ι]

/-- Per term j: r_i^{a_ji} ≤ (K_i n^{u_i})^{a_ji} for a_ji > 0 (`Real.rpow_le_rpow`), ≤ (c₀ n^{l_i})^{a_ji} for
    a_ji < 0 (antitone in the base), = 1 for a_ji = 0; so n^{c_j} Π_i r_i^{a_ji} ≤ K_j n^{box_j} ≤ K_j n^{box} for
    n ≥ 1. A negative C forces rv = 0 eventually (rv ≥ 0, the sum ≥ 0). -/
theorem isBigO_box (J : Finset κ) (hJ : J.Nonempty) (C : ℝ) (c : κ → ℝ) (a : κ → ι → ℝ) (u l : ι → ℝ)
    (r : ι → ℕ → ℝ) (rv : ℕ → ℝ) (hv : ∀ᶠ n : ℕ in atTop, 0 ≤ rv n) (hr : ∀ i, ∀ᶠ n : ℕ in atTop, 0 ≤ r i n)
    (hrule : ∀ᶠ n : ℕ in atTop, rv n ≤ C * ∑ j ∈ J, (n : ℝ) ^ c j * ∏ i, r i n ^ a j i)
    (hpos : ∀ i, (∃ j ∈ J, 0 < a j i) → r i =O[atTop] fun n => (n : ℝ) ^ u i)
    (hneg : ∀ i, (∃ j ∈ J, a j i < 0) → ∃ c₀ > 0, ∀ᶠ n : ℕ in atTop, c₀ * (n : ℝ) ^ l i ≤ r i n) :
    rv =O[atTop] fun n => (n : ℝ) ^ box J hJ c a u l := by
  have hpos' : ∀ i, ∃ K : ℝ, 0 < K ∧
      ∀ᶠ n : ℕ in atTop, (∃ j ∈ J, 0 < a j i) → r i n ≤ K * (n : ℝ) ^ u i := by
    intro i
    by_cases hi : ∃ j ∈ J, 0 < a j i
    · obtain ⟨K, hKpos, hK⟩ := isBigO_iff'.1 (hpos i hi)
      refine ⟨K, hKpos, ?_⟩
      filter_upwards [hK, hr i] with n hn hri
      intro _
      have hnu : 0 ≤ (n : ℝ) ^ u i := Real.rpow_nonneg (Nat.cast_nonneg n) (u i)
      rw [Real.norm_of_nonneg hri, Real.norm_of_nonneg hnu] at hn
      exact hn
    · exact ⟨1, zero_lt_one, Eventually.of_forall fun _ h => absurd h hi⟩
  let Ku : ι → ℝ := fun i => Classical.choose (hpos' i)
  have hKu_pos : ∀ i, 0 < Ku i := fun i => (Classical.choose_spec (hpos' i)).1
  have hKu : ∀ i, ∀ᶠ n : ℕ in atTop, (∃ j ∈ J, 0 < a j i) → r i n ≤ Ku i * (n : ℝ) ^ u i :=
    fun i => (Classical.choose_spec (hpos' i)).2
  have hneg' : ∀ i, ∃ c₀ : ℝ, 0 < c₀ ∧
      ∀ᶠ n : ℕ in atTop, (∃ j ∈ J, a j i < 0) → c₀ * (n : ℝ) ^ l i ≤ r i n := by
    intro i
    by_cases hi : ∃ j ∈ J, a j i < 0
    · obtain ⟨c₀, hc₀, hle⟩ := hneg i hi
      exact ⟨c₀, hc₀, hle.mono fun _ hn _ => hn⟩
    · exact ⟨1, zero_lt_one, Eventually.of_forall fun _ h => absurd h hi⟩
  let Kl : ι → ℝ := fun i => Classical.choose (hneg' i)
  have hKl_pos : ∀ i, 0 < Kl i := fun i => (Classical.choose_spec (hneg' i)).1
  have hKl : ∀ i, ∀ᶠ n : ℕ in atTop, (∃ j ∈ J, a j i < 0) → Kl i * (n : ℝ) ^ l i ≤ r i n :=
    fun i => (Classical.choose_spec (hneg' i)).2
  let e : κ → ι → ℝ := fun j i => max (a j i) 0 * u i + min (a j i) 0 * l i
  let M : κ → ι → ℝ := fun j i => Ku i ^ max (a j i) 0 * Kl i ^ min (a j i) 0
  let Kterm : κ → ℝ := fun j => ∏ i, M j i
  have hM_nonneg : ∀ j i, 0 ≤ M j i := fun j i =>
    mul_nonneg (Real.rpow_nonneg (hKu_pos i).le (max (a j i) 0))
      (Real.rpow_nonneg (hKl_pos i).le (min (a j i) 0))
  have hKterm_nonneg : ∀ j, 0 ≤ Kterm j := fun j =>
    Finset.prod_nonneg fun i _ => hM_nonneg j i
  refine IsBigO.of_bound (max C 0 * ∑ j ∈ J, Kterm j) ?_
  filter_upwards [hv, hrule, eventually_all.2 hr, eventually_all.2 hKu, eventually_all.2 hKl,
    eventually_ge_atTop (1 : ℕ)] with n hvn hrulen hr_n hKu_n hKl_n hn
  have hn1 : (1 : ℝ) ≤ (n : ℝ) := Nat.one_le_cast.2 hn
  have hn0 : (0 : ℝ) < (n : ℝ) := zero_lt_one.trans_le hn1
  have hterm : ∀ j ∈ J,
      (n : ℝ) ^ c j * ∏ i, r i n ^ a j i ≤ Kterm j * (n : ℝ) ^ box J hJ c a u l := by
    intro j hj
    have hfactor : ∀ i : ι, r i n ^ a j i ≤ M j i * (n : ℝ) ^ e j i := by
      intro i
      rcases lt_trichotomy (a j i) 0 with ha | ha | ha
      · have ha_le : a j i ≤ 0 := ha.le
        have hnl_pos : 0 < (n : ℝ) ^ l i := Real.rpow_pos_of_pos hn0 (l i)
        have hbase_pos : 0 < Kl i * (n : ℝ) ^ l i := mul_pos (hKl_pos i) hnl_pos
        have hle : Kl i * (n : ℝ) ^ l i ≤ r i n := hKl_n i ⟨j, hj, ha⟩
        calc
          r i n ^ a j i ≤ (Kl i * (n : ℝ) ^ l i) ^ a j i :=
            Real.rpow_le_rpow_of_nonpos hbase_pos hle ha_le
          _ = Kl i ^ a j i * ((n : ℝ) ^ l i) ^ a j i :=
            Real.mul_rpow (hKl_pos i).le hnl_pos.le
          _ = Kl i ^ a j i * (n : ℝ) ^ (l i * a j i) := by
            rw [← Real.rpow_mul hn0.le (l i) (a j i)]
          _ = Kl i ^ a j i * (n : ℝ) ^ (a j i * l i) := by
            rw [mul_comm (l i) (a j i)]
          _ = M j i * (n : ℝ) ^ e j i := by
            dsimp only [M, e]
            rw [max_eq_right ha_le, min_eq_left ha_le, Real.rpow_zero, one_mul, zero_mul, zero_add]
      · dsimp only [M, e]
        simp only [ha, max_self, min_self, zero_mul, add_zero, Real.rpow_zero, mul_one]
        try exact le_rfl
      · have ha_le : 0 ≤ a j i := ha.le
        have hnu_nonneg : 0 ≤ (n : ℝ) ^ u i := Real.rpow_nonneg hn0.le (u i)
        have hle : r i n ≤ Ku i * (n : ℝ) ^ u i := hKu_n i ⟨j, hj, ha⟩
        calc
          r i n ^ a j i ≤ (Ku i * (n : ℝ) ^ u i) ^ a j i :=
            Real.rpow_le_rpow (hr_n i) hle ha_le
          _ = Ku i ^ a j i * ((n : ℝ) ^ u i) ^ a j i :=
            Real.mul_rpow (hKu_pos i).le hnu_nonneg
          _ = Ku i ^ a j i * (n : ℝ) ^ (u i * a j i) := by
            rw [← Real.rpow_mul hn0.le (u i) (a j i)]
          _ = Ku i ^ a j i * (n : ℝ) ^ (a j i * u i) := by
            rw [mul_comm (u i) (a j i)]
          _ = M j i * (n : ℝ) ^ e j i := by
            dsimp only [M, e]
            rw [max_eq_left ha_le, min_eq_right ha_le, Real.rpow_zero, mul_one, zero_mul, add_zero]
    have hprod : ∏ i, r i n ^ a j i ≤ Kterm j * (n : ℝ) ^ (∑ i, e j i) := by
      calc
        ∏ i, r i n ^ a j i ≤ ∏ i, (M j i * (n : ℝ) ^ e j i) :=
          Finset.prod_le_prod₀ (fun i _ => Real.rpow_nonneg (hr_n i) (a j i)) (fun i _ => hfactor i)
        _ = (∏ i, M j i) * ∏ i, (n : ℝ) ^ e j i := Finset.prod_mul_distrib
        _ = Kterm j * (n : ℝ) ^ (∑ i, e j i) := by
          dsimp only [Kterm]
          rw [Real.rpow_sum_of_pos hn0 (e j) Finset.univ]
    have hexp : c j + ∑ i, e j i ≤ box J hJ c a u l :=
      Finset.le_sup' (fun k => c k + ∑ i, e k i) hj
    calc
      (n : ℝ) ^ c j * ∏ i, r i n ^ a j i
          ≤ (n : ℝ) ^ c j * (Kterm j * (n : ℝ) ^ (∑ i, e j i)) :=
        mul_le_mul_of_nonneg_left hprod (Real.rpow_nonneg hn0.le (c j))
      _ = Kterm j * ((n : ℝ) ^ c j * (n : ℝ) ^ (∑ i, e j i)) :=
        mul_left_comm ((n : ℝ) ^ c j) (Kterm j) ((n : ℝ) ^ (∑ i, e j i))
      _ = Kterm j * (n : ℝ) ^ (c j + ∑ i, e j i) := by
        rw [← Real.rpow_add hn0 (c j) (∑ i, e j i)]
      _ ≤ Kterm j * (n : ℝ) ^ box J hJ c a u l :=
        mul_le_mul_of_nonneg_left (Real.rpow_le_rpow_of_exponent_le hn1 hexp) (hKterm_nonneg j)
  have hS_nonneg : 0 ≤ ∑ j ∈ J, (n : ℝ) ^ c j * ∏ i, r i n ^ a j i :=
    Finset.sum_nonneg fun j _ =>
      mul_nonneg (Real.rpow_nonneg hn0.le (c j))
        (Finset.prod_nonneg fun i _ => Real.rpow_nonneg (hr_n i) (a j i))
  have hS_le : ∑ j ∈ J, (n : ℝ) ^ c j * ∏ i, r i n ^ a j i ≤
      (∑ j ∈ J, Kterm j) * (n : ℝ) ^ box J hJ c a u l := by
    calc
      ∑ j ∈ J, (n : ℝ) ^ c j * ∏ i, r i n ^ a j i
          ≤ ∑ j ∈ J, Kterm j * (n : ℝ) ^ box J hJ c a u l :=
        Finset.sum_le_sum fun j hj => hterm j hj
      _ = (∑ j ∈ J, Kterm j) * (n : ℝ) ^ box J hJ c a u l :=
        (Finset.sum_mul J Kterm ((n : ℝ) ^ box J hJ c a u l)).symm
  rw [Real.norm_of_nonneg hvn, Real.norm_of_nonneg (Real.rpow_nonneg hn0.le (box J hJ c a u l))]
  calc
    rv n ≤ C * ∑ j ∈ J, (n : ℝ) ^ c j * ∏ i, r i n ^ a j i := hrulen
    _ ≤ max C 0 * ∑ j ∈ J, (n : ℝ) ^ c j * ∏ i, r i n ^ a j i :=
      mul_le_mul_of_nonneg_right (le_max_left C 0) hS_nonneg
    _ ≤ max C 0 * ((∑ j ∈ J, Kterm j) * (n : ℝ) ^ box J hJ c a u l) :=
      mul_le_mul_of_nonneg_left hS_le (le_max_right C 0)
    _ = (max C 0 * ∑ j ∈ J, Kterm j) * (n : ℝ) ^ box J hJ c a u l :=
      (mul_assoc (max C 0) (∑ j ∈ J, Kterm j) ((n : ℝ) ^ box J hJ c a u l)).symm

end TensorEngine.IntervalBounds
