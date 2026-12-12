import TensorEngine.Proofs.Blocks.MqaG
import TensorEngine.Proofs.Programs.Outer.Vstat
import TensorEngine.Proofs.Programs.Rate.MomentLLN
import TensorEngine.Proofs.VardimRate.Defs
import TensorEngine.Proofs.VardimRate.Resampling

open MeasureTheory Finset
open scoped NNReal ENNReal

noncomputable section

namespace TensorEngine.VardimReal.Forward

open Programs

variable {C : Type} [Fintype C] [Nonempty C] {T : ℕ}

/-- All fixed-threshold errors of a statistic on the innovation space have the profile rate. -/
def Tracks {V : Type*} [SeminormedAddCommGroup V] (T : ℕ)
    (X : (n : C → ℕ) → Seeds n T → V) (x : V) : Prop :=
  ∀ ε > (0 : ℝ), ∀ s : ℕ, ProfileBound s fun n =>
    Limits.weightLaw (outerWidth n) T {E | ε ≤ ‖X n E - x‖}

def linearAverage {k : ℕ} (n : C → ℕ) (c : C) (f : (Fin k → ℝ) → ℝ)
    (A : Fin k → Fin k → ℝ) (E : Seeds n T) : ℝ :=
  (∑ i : Fin (n c), f (mv A (prefixRows (n := n) k E (rowIndex n c i)))) / n c

/-- The class average of a fixed test of the first k innovation columns. -/
def rowAverage {k : ℕ} (n : C → ℕ) (c : C) (g : (Fin k → ℝ) → ℝ) (E : Seeds n T) : ℝ :=
  (∑ i : Fin (n c), g (prefixRows (n := n) k E (rowIndex n c i))) / n c

omit [Fintype C] [Nonempty C] in
/-- The first k innovation columns of one N(0, I_T) row are N(0, I_k). -/
theorem prefix_measurePreserving {k : ℕ} (hk : k ≤ T) :
    MeasurePreserving (fun (x : Fin T → ℝ) (j : Fin k) => eg x j) (stdPi T) (stdPi k) := by
  -- On the selected columns, the zero-extended lookup agrees with ordinary restriction.
  have heq : (fun (x : Fin T → ℝ) (j : Fin k) => eg x j) = fun x j => x (Fin.castLE hk j) := by
    funext x j
    exact eg_of_lt x (Fin.castLE hk j)
  rw [heq]
  exact ⟨measurable_restrict_castLE hk, stdPi_map_castLE T k hk⟩

lemma classPrefix_measurePreserving {k : ℕ} (hk : k ≤ T) (n : C → ℕ) (c : C) :
    MeasurePreserving (fun (E : Seeds n T) (i : Fin (n c)) => prefixRows (n := n) k E (rowIndex n c i))
      (Limits.weightLaw (outerWidth n) T) (Limits.weightLaw (n c) k) := by
  -- Selecting distinct rows preserves their product law.
  have hwidth : n c ≤ outerWidth n := Finset.le_sup (mem_univ c)
  have hrows : MeasurePreserving (fun (E : Seeds n T) (i : Fin (n c)) => E (rowIndex n c i))
      (Limits.weightLaw (outerWidth n) T) (Limits.weightLaw (n c) T) :=
    ⟨measurable_pi_iff.2 fun i => measurable_pi_apply (rowIndex n c i),
      Blocks.pi_map_inj (stdPi T) (e := rowIndex n c) (Fin.castLE_injective hwidth)⟩
  exact (measurePreserving_pi (fun _ : Fin (n c) => stdPi T) (fun _ => stdPi k)
    (f := fun _ x j => eg x j) (fun _ => prefix_measurePreserving hk)).comp hrows

/-- P72 (16) for one fixed PL witness on the rows of its own class. -/
theorem fixed_class_average_tracks {k : ℕ} (hk : k ≤ T) (c : C) (f : (Fin k → ℝ) → ℝ)
    {L : ℝ} {p : ℕ} (hf : Limits.PseudoLipschitz f L p) :
    Tracks T (fun n E => (∑ i : Fin (n c), f (prefixRows (n := n) k E (rowIndex n c i))) / n c)
      (∫ ξ, f ξ ∂stdPi k) := by
  classical
  intro ε hε s
  obtain ⟨D, hD, htail⟩ := Rate.avg_tail_pow hf.continuous.measurable hf.growth s hε
  refine ⟨D.toNNReal, fun n hn => ?_⟩
  let bad := {X : Fin (n c) → Fin k → ℝ | ε ≤ |(∑ i, f (X i)) / n c - ∫ ξ, f ξ ∂stdPi k|}
  have hm : Measurable (fun X : Fin (n c) → Fin k → ℝ => ∑ i, f (X i)) :=
    Finset.measurable_sum univ fun i _ => hf.continuous.measurable.comp (measurable_pi_apply i)
  have hbad : MeasurableSet bad := measurableSet_le measurable_const (((hm.div_const _).sub_const _).abs)
  -- Transport the deviation event to an iid sample of exactly the class width.
  simp only [Real.norm_eq_abs]
  change Limits.weightLaw (outerWidth n) T
    ((fun (E : Seeds n T) i => prefixRows (n := n) k E (rowIndex n c i)) ⁻¹' bad) ≤ _
  rw [(classPrefix_measurePreserving hk n c).measure_preimage hbad.nullMeasurableSet]
  refine (htail (n c) (hn c)).trans ?_
  rw [ENNReal.coe_toNNReal hD, div_eq_mul_inv, ENNReal.inv_pow]
  have hmin : minDim n ≤ n c := Finset.inf'_le n (mem_univ c)
  exact mul_le_mul_right (pow_le_pow_left' (ENNReal.inv_le_inv.2 (Nat.cast_le.2 hmin)) s) _

/-- A fixed polynomial envelope controls coefficient perturbations on the reference unit ball. -/
lemma linear_test_envelope {k : ℕ} (A₀ : Fin k → Fin k → ℝ)
    {f : (Fin k → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hf : Limits.PseudoLipschitz f L p) :
    ∃ (w : (Fin k → ℝ) → ℝ) (Lw : ℝ), Limits.PseudoLipschitz w Lw p ∧
      ∀ (D : Fin k → Fin k → ℝ) (u : Fin k → ℝ), ‖D - A₀‖ ≤ 1 →
        |f (mv D u) - f (mv A₀ u)| ≤ ‖D - A₀‖ * w u := by
  -- Bound the sup norm of any matrix-vector product by k times the matrix and vector norms.
  have hmv (Λ : Fin k → Fin k → ℝ) (u : Fin k → ℝ) : ‖mv Λ u‖ ≤ k * ‖Λ‖ * ‖u‖ := by
    refine (pi_norm_le_iff_of_nonneg (by positivity)).2 fun a => ?_
    calc
      ‖mv Λ u a‖ ≤ ∑ b, ‖Λ a b * u b‖ := norm_sum_le _ _
      _ ≤ ∑ _b : Fin k, ‖Λ‖ * ‖u‖ := sum_le_sum fun b _ => by
        rw [norm_mul]
        exact mul_le_mul ((norm_le_pi_norm (Λ a) b).trans (norm_le_pi_norm Λ a)) (norm_le_pi_norm u b)
          (norm_nonneg _) (norm_nonneg _)
      _ = k * ‖Λ‖ * ‖u‖ := by
        rw [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, mul_assoc]
  let R : ℝ := k * (‖A₀‖ + 1)
  have hR : 0 ≤ R := mul_nonneg (Nat.cast_nonneg k) (by positivity)
  let H : ℝ := |L| * k * (1 + 2 * R) ^ p
  let w (u : Fin k → ℝ) : ℝ := H * (1 + ‖u‖) ^ (p + 1)
  refine ⟨w, _, (Limits.pseudoLipschitz_one_add_norm_pow (k := k) p).const_mul H, fun D u hD => ?_⟩
  have hDn : ‖D‖ ≤ ‖A₀‖ + 1 := by linarith [norm_sub_norm_le D A₀]
  have h1 : ‖mv D u‖ ≤ R * ‖u‖ :=
    (hmv D u).trans (mul_le_mul_of_nonneg_right
      (mul_le_mul_of_nonneg_left hDn (Nat.cast_nonneg k)) (norm_nonneg u))
  have h2 : ‖mv A₀ u‖ ≤ R * ‖u‖ :=
    (hmv A₀ u).trans (mul_le_mul_of_nonneg_right
      (mul_le_mul_of_nonneg_left (by linarith : ‖A₀‖ ≤ ‖A₀‖ + 1) (Nat.cast_nonneg k)) (norm_nonneg u))
  have h3 : ‖mv D u - mv A₀ u‖ ≤ k * ‖D - A₀‖ * (1 + ‖u‖) := by
    rw [mv_sub_left]
    exact (hmv (D - A₀) u).trans (mul_le_mul_of_nonneg_left (by linarith) (by positivity))
  have hb1 : 1 + ‖mv D u‖ + ‖mv A₀ u‖ ≤ (1 + 2 * R) * (1 + ‖u‖) := by
    nlinarith [norm_nonneg u]
  calc
    |f (mv D u) - f (mv A₀ u)| ≤ |L| * (1 + ‖mv D u‖ + ‖mv A₀ u‖) ^ p * ‖mv D u - mv A₀ u‖ :=
      hf.abs_const (mv D u) (mv A₀ u)
    _ ≤ |L| * ((1 + 2 * R) * (1 + ‖u‖)) ^ p * (k * ‖D - A₀‖ * (1 + ‖u‖)) := by gcongr
    _ = ‖D - A₀‖ * w u := by
      dsimp only [w, H]
      rw [mul_pow]
      ring

open Filter Topology

omit [Nonempty C] in
/-- Pathwise step for linear row coefficients: converging coefficients and two fixed averages, any filter. -/
theorem linearAverage_tendsto {ι : Type*} {l : Filter ι} {k : ℕ} (c : C) (n : ι → C → ℕ)
    (E : (z : ι) → Seeds (n z) T) {Λ : ι → Fin k → Fin k → ℝ} {A₀ : Fin k → Fin k → ℝ}
    {f w : (Fin k → ℝ) → ℝ} {a b : ℝ}
    (hrow : ∀ D u, ‖D - A₀‖ ≤ 1 → |f (mv D u) - f (mv A₀ u)| ≤ ‖D - A₀‖ * w u)
    (hΛ : Tendsto Λ l (𝓝 A₀)) (hw : Tendsto (fun z => rowAverage (n z) c w (E z)) l (𝓝 b))
    (hf : Tendsto (fun z => rowAverage (n z) c (fun u => f (mv A₀ u)) (E z)) l (𝓝 a)) :
    Tendsto (fun z => linearAverage (n z) c f (Λ z) (E z)) l (𝓝 a) := by
  refine Metric.tendsto_nhds.2 fun ε hε => ?_
  -- Reserve half the tolerance for moving the coefficients while the envelope average is bounded.
  let δ := min 1 ((ε / 2) / (|b| + 1))
  have hb : 0 < |b| + 1 := by positivity
  have hδ : 0 < δ := lt_min one_pos (div_pos (half_pos hε) hb)
  have hbudget : δ * (|b| + 1) ≤ ε / 2 := (le_div_iff₀ hb).mp (min_le_right _ _)
  filter_upwards [Metric.tendsto_nhds.1 hΛ δ hδ, Metric.tendsto_nhds.1 hw 1 one_pos,
    Metric.tendsto_nhds.1 hf (ε / 2) (half_pos hε)] with z hcoeff hwavg hfavg
  rw [dist_eq_norm] at hcoeff
  rw [Real.dist_eq] at hwavg hfavg ⊢
  let row (i : Fin (n z c)) := prefixRows (n := n z) k (E z) (rowIndex (n z) c i)
  have hupper : rowAverage (n z) c w (E z) ≤ |b| + 1 := by linarith [(abs_lt.mp hwavg).2, le_abs_self b]
  have hdiff : |linearAverage (n z) c f (Λ z) (E z) - rowAverage (n z) c (fun u => f (mv A₀ u)) (E z)| ≤
      ε / 2 := by
    calc
      _ ≤ ‖Λ z - A₀‖ * rowAverage (n z) c w (E z) :=
        Outer.avg_sub_le_mul (fun i => f (mv (Λ z) (row i))) (fun i => f (mv A₀ (row i)))
          (fun i => w (row i)) (fun i => hrow _ _ (hcoeff.le.trans (min_le_left _ _)))
      _ ≤ ‖Λ z - A₀‖ * (|b| + 1) := mul_le_mul_of_nonneg_left hupper (norm_nonneg _)
      _ ≤ δ * (|b| + 1) := mul_le_mul_of_nonneg_right hcoeff.le hb.le
      _ ≤ ε / 2 := hbudget
  have h1 := abs_sub_lt_iff.mp hfavg
  have h2 := abs_le.mp hdiff
  rw [abs_sub_lt_iff]
  constructor <;> linarith [h1.1, h1.2, h2.1, h2.2]

/-- Events whose complements' masses obey one bound up to a constant form a filter. -/
theorem exists_bound_filter {Z J : Type*} (valid : J → Prop) (w : J → ℝ≥0∞) (mass : J → Set Z → ℝ≥0∞)
    (hempty : ∀ j, mass j ∅ = 0) (hmono : ∀ j ⦃U V : Set Z⦄, U ⊆ V → mass j U ≤ mass j V)
    (hunion : ∀ j U V, mass j (U ∪ V) ≤ mass j U + mass j V) :
    ∃ l : Filter Z, ∀ p : Z → Prop,
      (∀ᶠ z in l, p z) ↔ ∃ K : ℝ≥0, ∀ j, valid j → mass j {z | ¬ p z} ≤ K * w j := by
  refine ⟨Filter.comk (fun U => ∃ K : ℝ≥0, ∀ j, valid j → mass j U ≤ K * w j) ⟨0, fun j _ => by simp [hempty j]⟩
    (fun V ⟨K, hK⟩ U hUV => ⟨K, fun j hj => (hmono j hUV).trans (hK j hj)⟩) (fun U ⟨K, hK⟩ V ⟨K', hK'⟩ => ?_),
    fun _ => Iff.rfl⟩
  -- The same weight multiplies both constants in the union bound.
  exact ⟨K + K', fun j hj => (hunion j U V).trans
    (by simpa only [ENNReal.coe_add, add_mul] using add_le_add (hK j hj) (hK' j hj))⟩

/-- At fixed order, events whose complements have the profile bound form a filter. -/
private lemma exists_profile_filter (s : ℕ) :
    ∃ l : Filter (Σ n : C → ℕ, Seeds n T), ∀ p : (Σ n : C → ℕ, Seeds n T) → Prop,
      (∀ᶠ z in l, p z) ↔ ProfileBound s (fun n =>
        Limits.weightLaw (outerWidth n) T {E | ¬ p ⟨n, E⟩}) := by
  refine exists_bound_filter (fun n : C → ℕ => ∀ c, 0 < n c) (fun n => ((minDim n : ℝ≥0∞)⁻¹) ^ s)
    (fun n (U : Set (Σ n : C → ℕ, Seeds n T)) => Limits.weightLaw (outerWidth n) T {E : Seeds n T | Sigma.mk n E ∈ U})
    (fun _ => by simp) (fun _ _ _ h => measure_mono fun _ hE => ?_) (fun _ _ _ => measure_union_le _ _)
  exact h hE

/-- A tracked statistic converges along each fixed-order profile filter. -/
theorem Tracks.tendsto {V : Type*} [SeminormedAddCommGroup V] {X : (n : C → ℕ) → Seeds n T → V} {x : V}
    (hX : Tracks T X x) {s : ℕ} {l : Filter (Σ n : C → ℕ, Seeds n T)}
    (hl : ∀ p : (Σ n : C → ℕ, Seeds n T) → Prop,
      (∀ᶠ z in l, p z) ↔ ProfileBound s (fun n => Limits.weightLaw (outerWidth n) T {E | ¬ p ⟨n, E⟩})) :
    Tendsto (fun z => X z.1 z.2) l (𝓝 x) :=
  Metric.tendsto_nhds.mpr fun δ hδ => (hl _).2 (by simpa only [dist_eq_norm, not_lt] using hX δ hδ s)

/-- Convergence along every fixed-order profile filter is profile tracking. -/
theorem tracks_of_tendsto {V : Type*} [SeminormedAddCommGroup V] {X : (n : C → ℕ) → Seeds n T → V} {x : V}
    (h : ∀ (s : ℕ) (l : Filter (Σ n : C → ℕ, Seeds n T)), (∀ p : (Σ n : C → ℕ, Seeds n T) → Prop,
      (∀ᶠ z in l, p z) ↔ ProfileBound s (fun n => Limits.weightLaw (outerWidth n) T {E | ¬ p ⟨n, E⟩})) →
        Tendsto (fun z => X z.1 z.2) l (𝓝 x)) :
    Tracks T X x := by
  intro ε hε s
  obtain ⟨l, hl⟩ := exists_profile_filter (C := C) (T := T) s
  simpa only [dist_eq_norm, not_lt] using (hl _).1 (Metric.tendsto_nhds.mp (h s l hl) ε hε)

/-- One class average with random linear row coefficients tracks its Gaussian limit. -/
theorem class_average_tracks {k : ℕ} (hk : k ≤ T) (c : C)
    (A : (n : C → ℕ) → Seeds n T → Fin k → Fin k → ℝ) (A₀ : Fin k → Fin k → ℝ)
    (hA : Tracks T A A₀) (f : (Fin k → ℝ) → ℝ) {L : ℝ} {p : ℕ}
    (hf : Limits.PseudoLipschitz f L p) :
    Tracks T (fun n E => linearAverage n c f (A n E) E)
      (∫ ξ, f (mv A₀ ξ) ∂stdPi k) := by
  obtain ⟨w, Lw, hw, hrow⟩ := linear_test_envelope A₀ hf
  refine tracks_of_tendsto fun s l hl => ?_
  have hw' : Tendsto (fun z : Σ n : C → ℕ, Seeds n T => rowAverage z.1 c w z.2) l
      (𝓝 (∫ ξ, w ξ ∂stdPi k)) := (fixed_class_average_tracks hk c w hw).tendsto hl
  have hf' : Tendsto (fun z : Σ n : C → ℕ, Seeds n T => rowAverage z.1 c (fun u => f (mv A₀ u)) z.2) l
      (𝓝 (∫ ξ, f (mv A₀ ξ) ∂stdPi k)) :=
    (fixed_class_average_tracks hk c _ (Programs.PseudoLipschitz.comp_mv hf A₀)).tendsto hl
  exact linearAverage_tendsto (ι := Σ n : C → ℕ, Seeds n T) (Λ := fun z => A z.1 z.2) c (fun z => z.1)
    (fun z => z.2) hrow (hA.tendsto hl) hw' hf'

/-- Local continuity of the singular Cholesky recursion on its exact zero-pivot branch, along any filter. -/
theorem cholRec_tendsto {M : ℕ} (mat : ℕ → Fin M) (k : ℕ) {ι : Type*} {l : Filter ι}
    (G : ι → ℕ → ℕ → ℝ) (Γ₀ : ℕ → ℕ → ℝ)
    (gram : ∀ a ≤ k, ∀ b ≤ k, mat a = mat b → Tendsto (fun z => G z a b) l (𝓝 (Γ₀ a b)))
    (pivot : ∀ u < k, mat u = mat k → cholRec mat Γ₀ u u = 0 → ∀ᶠ z in l, cholRec mat (G z) u u = 0)
    (t : ℕ) : Tendsto (fun z => cholRec mat (G z) k t) l (𝓝 (cholRec mat Γ₀ k t)) := by
  classical
  -- Earlier rows are needed only for the queried matrix, earlier columns within each row.
  have row : ∀ a, a ≤ k → mat a = mat k → ∀ b,
      Tendsto (fun z => cholRec mat (G z) a b) l (𝓝 (cholRec mat Γ₀ a b)) := by
    intro a
    induction a using Nat.strong_induction_on with
    | _ a iha =>
    intro ha hma b
    induction b using Nat.strong_induction_on with
    | _ b ihb =>
    rcases lt_trichotomy b a with hba | heq | hab
    · by_cases hm : mat b = mat a
      · have hbk : b < k := lt_of_lt_of_le hba ha
        have hmb : mat b = mat k := hm.trans hma
        simp only [fun B => cholRec_lt_same mat B hba hm]
        by_cases h0 : cholRec mat Γ₀ b b = 0
        · -- On the exact zero-pivot event, the entire quotient vanishes.
          rw [h0, div_zero]
          apply tendsto_const_nhds.congr'
          filter_upwards [pivot b hbk hmb h0] with z hz'
          rw [hz', div_zero]
        · -- Division is continuous at the nonzero reference pivot.
          refine ((gram a ha b hbk.le hm.symm).sub ?_).div (iha b hba hbk.le hmb b) h0
          refine tendsto_finsetSum (f := fun (j : Fin b) z => if mat j = mat a then
            cholRec mat (G z) b j * cholRec mat (G z) a j else 0) univ fun j _ => ?_
          by_cases hj : mat (j : ℕ) = mat a
          · simp only [hj, ite_true]
            exact (iha b hba hbk.le hmb j).mul (ihb j j.isLt)
          · simp only [hj, ite_false]
            exact tendsto_const_nhds
      · simp only [fun B => cholRec_lt_ne mat B hba hm]
        exact tendsto_const_nhds
    · subst b
      -- The diagonal uses the continuous real square root, including at zero.
      simp only [fun B => cholRec_diag mat B a]
      refine ((gram a ha a ha rfl).sub ?_).sqrt
      refine tendsto_finsetSum (f := fun (j : Fin a) z => if mat j = mat a then
        cholRec mat (G z) a j ^ 2 else 0) univ fun j _ => ?_
      by_cases hj : mat (j : ℕ) = mat a
      · simp only [hj, ite_true]
        exact (ihb j j.isLt).pow 2
      · simp only [hj, ite_false]
        exact tendsto_const_nhds
    · simp only [fun B => cholRec_gt mat B hab]
      exact tendsto_const_nhds
  exact row k le_rfl rfl t

end TensorEngine.VardimReal.Forward
