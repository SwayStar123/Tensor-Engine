import TensorEngine.Proofs.ProgramsAS.Coupling
import TensorEngine.Proofs.VardimRate.Forward
import TensorEngine.Proofs.VardimRate.RateSummability

open MeasureTheory Filter
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.VardimReal

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (S : Spec C)
variable {T : ℕ} {L Lψ : ℝ} {p pψ : ℕ}

/-- The rate `K ν^(-s)` in the extended reals. -/
theorem ofReal_mul_zpow_neg {K ν : ℝ} (hK : 0 ≤ K) (hν : 0 < ν) (s : ℕ) :
    ENNReal.ofReal (K * ν ^ (-(s : ℤ))) = ENNReal.ofReal K * ((ENNReal.ofReal ν)⁻¹) ^ s := by
  rw [ENNReal.ofReal_mul hK, zpow_neg, zpow_natCast, ← inv_pow, ENNReal.ofReal_pow (inv_nonneg.mpr hν.le),
    ENNReal.ofReal_inv_of_pos hν]

/-- P72 Theorem 1(3), complete convergence along the schedule correcting TP1 [L:3811]. -/
theorem vardim_complete_of_summable (P : PLProgram S T L p) (hf : S.Forward T) (c : C)
    (ψ : (Fin T → ℝ) → ℝ) (hψ : Limits.PseudoLipschitz ψ Lψ pψ)
    (n : ℕ → C → ℕ) (hn : ∀ m b, 0 < n m b) {s : ℕ}
    (hs : (∑' m, ((minDim (n m) : ℝ≥0∞)⁻¹) ^ s) ≠ ∞) (ε : ℝ) (hε : 0 < ε) :
    (∑' m, law S (n m) {W | ε ≤ |empiricalAverage S (n m) (execute S (n m) W T) c ψ -
      S.realLimit (fun _ => 1) c ψ|}) ≠ ∞ := by
  exact ProfileBound.tsum_ne_top (bad := fun m => law S m {W |
    ε ≤ |empiricalAverage S m (execute S m W T) c ψ - S.realLimit (fun _ => 1) c ψ|})
    (vardim_forward_rate S P hf c ψ hψ ε hε s) n hn hs

/-- P72 Theorem 1(3), the every-coupling a.s. correction to TP1 [L:3771], [L:3811]. -/
theorem vardim_as_of_summable (P : PLProgram S T L p) (hf : S.Forward T) (c : C)
    (ψ : (Fin T → ℝ) → ℝ) (hψ : Limits.PseudoLipschitz ψ Lψ pψ)
    (n : ℕ → C → ℕ) (hn : ∀ m b, 0 < n m b) {s : ℕ}
    (hs : (∑' m, ((minDim (n m) : ℝ≥0∞)⁻¹) ^ s) ≠ ∞)
    {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) (W : ∀ m, Ω → WIdx S (n m) → ℝ)
    (hW : ∀ m, Measurable (W m)) (hlaw : ∀ m, μ.map (W m) = law S (n m)) :
    ∀ᵐ ω ∂μ, Tendsto (fun m => empiricalAverage S (n m) (execute S (n m) (W m ω) T) c ψ)
      atTop (𝓝 (S.realLimit (fun _ => 1) c ψ)) :=
  ProgramsAS.ae_tendsto_of_summable (X := fun m w => empiricalAverage S (n m) (execute S (n m) w T) c ψ)
    (vardim_complete_of_summable S P hf c ψ hψ n hn hs) μ W hW hlaw

private lemma balanced_shell_weight_le (A j e s : ℕ) (hs : e + 2 ≤ s) :
    ((A * (j + 1) ^ e : ℕ) : ℝ≥0∞) * (((j + 1 : ℕ) : ℝ≥0∞)⁻¹) ^ s ≤
      (A : ℝ≥0∞) / ((j : ℝ≥0∞) + 1) ^ 2 := by
  let x : ℝ≥0∞ := (j : ℝ≥0∞) + 1
  have hinv : x⁻¹ ≤ 1 := ENNReal.inv_le_one.2 (show 1 ≤ (j : ℝ≥0∞) + 1 from le_add_self)
  -- The shell width is finite and positive, so its counting power cancels.
  have hcancel : x ^ e * (x⁻¹) ^ e = 1 := by
    rw [← mul_pow, ENNReal.mul_inv_cancel (a := x) (by simp [x]) (by simp [x]), one_pow]
  simp only [Nat.cast_mul, Nat.cast_pow, Nat.cast_add_one]
  calc
    (A : ℝ≥0∞) * x ^ e * (x⁻¹) ^ s ≤ (A : ℝ≥0∞) * x ^ e * (x⁻¹) ^ (e + 2) :=
      mul_le_mul_right (pow_le_pow_right_of_le_one' hinv hs) _
    _ = (A : ℝ≥0∞) * (x ^ e * (x⁻¹) ^ e) * (x⁻¹) ^ 2 := by
      rw [pow_add (x⁻¹) e 2]
      ac_rfl
    _ = (A : ℝ≥0∞) / x ^ 2 := by rw [hcancel, mul_one, div_eq_mul_inv, ENNReal.inv_pow]

/-- P72 Proposition 19 uses the shell count with one class fixed at the minimum width. -/
theorem balanced_profile_sum (R : ℝ) (hR : 1 ≤ R) (s : ℕ) (hs : Fintype.card C < s) :
    (∑' n : {n : C → ℕ // Balanced n R (minDim n)},
      ((minDim n.val : ℝ≥0∞)⁻¹) ^ s) ≠ ∞ := by
  classical
  let d := Fintype.card C
  let B := {n : C → ℕ // Balanced n R (minDim n)}
  obtain ⟨K, hK⟩ := exists_nat_gt R
  have hK₁ : 1 < K := by exact_mod_cast hR.trans_lt hK
  -- Index positive minimum widths by j + 1, as in the inverse-square series.
  let index (n : B) := minDim n.val - 1
  have hwidth (n : B) : index n + 1 = minDim n.val :=
    Nat.sub_add_cancel (by exact_mod_cast n.property.one_le)
  let slice (j : ℕ) (c : C) : Finset (C → ℕ) :=
    (Fintype.piFinset (fun _ : C => Finset.range (K * (j + 1)))).filter (fun n => n c = j + 1)
  let shell (j : ℕ) := Finset.univ.biUnion (slice j)
  -- An attaining class puts every balanced profile in its assigned shell.
  have hmem (n : B) : n.val ∈ shell (index n) := by
    obtain ⟨c, _, hc⟩ := Finset.exists_mem_eq_inf' Finset.univ_nonempty n.val
    apply Finset.mem_biUnion.mpr
    refine ⟨c, Finset.mem_univ c, Finset.mem_filter.mpr ⟨?_, hc.symm.trans (hwidth n).symm⟩⟩
    apply Fintype.mem_piFinset.mpr
    intro b
    apply Finset.mem_range.mpr
    rw [hwidth n]
    have hpos : (0 : ℝ) < minDim n.val := zero_lt_one.trans_le n.property.one_le
    exact_mod_cast (n.property.upper b).trans_lt (mul_lt_mul_of_pos_right hK hpos)
  -- Fixing one coordinate leaves d - 1 free coordinates, even when minima tie.
  have hslice (j : ℕ) (c : C) : (slice j c).card = (K * (j + 1)) ^ (d - 1) := by
    have hj : j + 1 ∈ Finset.range (K * (j + 1)) := by
      apply Finset.mem_range.mpr
      simpa only [one_mul] using mul_lt_mul_of_pos_right hK₁ (Nat.zero_lt_succ j)
    simpa only [slice, d, Finset.card_range] using
      Fintype.card_filter_piFinset_const_eq_of_mem (Finset.range (K * (j + 1))) c hj
  have hcard (j : ℕ) : (shell j).card ≤ (d * K ^ (d - 1)) * (j + 1) ^ (d - 1) := by
    calc
      _ ≤ ∑ c : C, (slice j c).card := Finset.card_biUnion_le
      _ = _ := by
        simp only [hslice, Finset.sum_const, Finset.card_univ, nsmul_eq_mul, Nat.cast_id,
          d, mul_pow, mul_assoc]
  -- Summing over the finite covers can only increase the total profile weight.
  let encode (n : B) : Σ j : ℕ, ↥(shell j) := ⟨index n, ⟨n.val, hmem n⟩⟩
  have hinj : Function.Injective encode := by
    intro n m h
    exact Subtype.ext (congrArg (fun u : Σ j : ℕ, ↥(shell j) => u.2.val) h)
  let weight (u : Σ j : ℕ, ↥(shell j)) : ℝ≥0∞ := (((u.1 + 1 : ℕ) : ℝ≥0∞)⁻¹) ^ s
  have hweight (n : B) : ((minDim n.val : ℝ≥0∞)⁻¹) ^ s = weight (encode n) := by
    change _ = (((index n + 1 : ℕ) : ℝ≥0∞)⁻¹) ^ s
    rw [hwidth n]
  rw [tsum_congr hweight]
  refine ne_top_of_le_ne_top ?_ (ENNReal.tsum_comp_le_tsum_of_injective hinj weight)
  rw [ENNReal.tsum_sigma' weight]
  -- The hypothesis s > d leaves at least two inverse powers after the shell count.
  have hd : 0 < d := Fintype.card_pos
  have hexp : d - 1 + 2 ≤ s := by
    change d < s at hs
    omega
  refine ne_top_of_le_ne_top (Rate.tsum_inv_sq_ne_top (ENNReal.natCast_ne_top (d * K ^ (d - 1)))) ?_
  apply ENNReal.tsum_le_tsum
  intro j
  simp only [weight, tsum_fintype, Finset.sum_const, Finset.card_univ, Fintype.card_coe, nsmul_eq_mul]
  refine le_trans ?_ (balanced_shell_weight_le (d * K ^ (d - 1)) j (d - 1) s hexp)
  exact mul_le_mul_left (Nat.cast_le.mpr (hcard j)) _

omit [DecidableEq C] in
/-- One draw per box profile: tails `O(minDim^(-(|C|+1)))` at every tolerance give a.s. convergence uniform in the
    minimum width (P72 Proposition 19). -/
theorem ae_uniform_of_balanced_tails {R : ℝ} (hR : 1 ≤ R) {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω)
    (error : {n : C → ℕ // Balanced n R (minDim n)} → Ω → ℝ)
    (h : ∀ ε > (0 : ℝ), ∃ K : ℝ≥0∞, K ≠ ∞ ∧
      ∀ n, μ {ω | ε ≤ error n ω} ≤ K * ((minDim n.val : ℝ≥0∞)⁻¹) ^ (Fintype.card C + 1)) :
    ∀ᵐ ω ∂μ, ∀ ε > (0 : ℝ), ∃ N : ℕ, ∀ n : {n : C → ℕ // Balanced n R (minDim n)},
      N ≤ minDim n.val → error n ω < ε := by
  classical
  let B := {n : C → ℕ // Balanced n R (minDim n)}
  let height (n : B) := minDim n.val
  have hfin (k : ℕ) : ∀ᵐ ω ∂μ, {n : B | 1 / ((k : ℝ) + 1) ≤ error n ω}.Finite := by
    obtain ⟨K, hK, hle⟩ := h (1 / ((k : ℝ) + 1)) (by positivity)
    apply ae_finite_setOfPred_mem (s := fun n : B => {ω | 1 / ((k : ℝ) + 1) ≤ error n ω})
    exact tsum_ne_top_of_mul_bound hK
      (balanced_profile_sum (C := C) R hR _ (Nat.lt_succ_self (Fintype.card C))) hle
  filter_upwards [ae_all_iff.2 hfin] with ω hω
  intro ε hε
  obtain ⟨k, hk⟩ := exists_nat_one_div_lt hε
  obtain ⟨N, hN⟩ := ((hω k).image height).bddAbove
  refine ⟨N + 1, fun n hn => ?_⟩
  by_contra! hbad
  -- A deviation at ε also belongs to the finite set for the smaller threshold.
  have hmem : n ∈ {b : B | 1 / ((k : ℝ) + 1) ≤ error b ω} := hk.le.trans hbad
  exact (Nat.not_succ_le_self N) (hn.trans (hN ⟨n, hmem, rfl⟩))

/-- P72 Proposition 19 for forward programs, with one coupled experiment per profile (TP1 [L:3811]). -/
theorem vardim_as_balanced_profiles (P : PLProgram S T L p) (hf : S.Forward T) (c : C)
    (ψ : (Fin T → ℝ) → ℝ) (hψ : Limits.PseudoLipschitz ψ Lψ pψ) (R : ℝ) (hR : 1 ≤ R)
    {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω)
    (W : ∀ n : {n : C → ℕ // Balanced n R (minDim n)}, Ω → WIdx S n.val → ℝ)
    (hW : ∀ n, Measurable (W n)) (hlaw : ∀ n, μ.map (W n) = law S n.val) :
    ∀ᵐ ω ∂μ, ∀ ε > (0 : ℝ), ∃ N : ℕ, ∀ n : {n : C → ℕ // Balanced n R (minDim n)},
      N ≤ minDim n.val →
        |empiricalAverage S n.val (execute S n.val (W n ω) T) c ψ - S.realLimit (fun _ => 1) c ψ| < ε := by
  let error (n : C → ℕ) (w : WIdx S n → ℝ) :=
    |empiricalAverage S n (execute S n w T) c ψ - S.realLimit (fun _ => 1) c ψ|
  refine ae_uniform_of_balanced_tails hR μ (fun n ω => error n.val (W n ω)) fun ε hε => ?_
  obtain ⟨K, hK⟩ := vardim_forward_rate S P hf c ψ hψ ε hε (Fintype.card C + 1)
  refine ⟨K, ENNReal.coe_ne_top, fun n => ?_⟩
  exact ((Measure.le_map_apply (hW n).aemeasurable {w | ε ≤ error n.val w}).trans_eq (by rw [hlaw n])).trans
    (hK n.val n.property.pos)

#print axioms vardim_complete_of_summable
#print axioms vardim_as_of_summable
#print axioms ofReal_mul_zpow_neg
#print axioms ae_uniform_of_balanced_tails
#print axioms vardim_as_balanced_profiles

end TensorEngine.VardimReal
