import TensorEngine.Proofs.Limits.PLMono
import TensorEngine.Proofs.Programs.Outer.Vstat
import TensorEngine.Proofs.Programs.Rate.Rows
import TensorEngine.Proofs.VardimRate.Resampling

open MeasureTheory Finset
open scoped ENNReal

noncomputable section

namespace TensorEngine.VardimReal.Forward

open Programs

/-- P72 Lemma 2 counts words in which every used sample index occurs at least twice. -/
theorem card_words_without_singletons (n s : ℕ) (hs : 0 < s) :
    (univ.filter (fun a : Fin (2 * s) → Fin n =>
      ∀ t, ∃ u, u ≠ t ∧ a u = a t)).card ≤ (2 * s) ^ (2 * s) * n ^ s := by
  sorry

/-- P72 (4), the centered even-moment estimate before applying Markov's inequality. -/
theorem iid_centered_sum_even {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
    (f : Ω → ℝ) {s : ℕ} (hs : 0 < s) (hf : Measurable f) (hL : MemLp f (2 * (s : ℝ≥0∞)) μ)
    (n : ℕ) :
    (∫ x : Fin n → Ω, (∑ i, (f (x i) - ∫ y, f y ∂μ)) ^ (2 * s) ∂(Measure.pi fun _ => μ)) ≤
      (4 * (s : ℝ)) ^ (2 * s) * (n : ℝ) ^ s * ∫ y, |f y| ^ (2 * s) ∂μ := by
  sorry

/-- P72 Lemma 2, with the sample-size-independent constant in (4). -/
theorem iid_average_tail_even {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
    (f : Ω → ℝ) {s : ℕ} (hs : 0 < s) (hf : Measurable f) (hL : MemLp f (2 * (s : ℝ≥0∞)) μ)
    {t : ℝ} (ht : 0 < t) {n : ℕ} (hn : 0 < n) :
    (Measure.pi fun _ : Fin n => μ) {x | t ≤ |(∑ i, f (x i)) / n - ∫ y, f y ∂μ|} ≤
      ENNReal.ofReal (((4 * (s : ℝ)) ^ (2 * s) * ∫ y, |f y| ^ (2 * s) ∂μ) /
        (t ^ (2 * s) * (n : ℝ) ^ s)) := by
  sorry

variable {C : Type} [Fintype C] [Nonempty C] {T : ℕ}

/-- All fixed-threshold errors of a statistic on the innovation space have the profile rate. -/
def Tracks {V : Type*} [SeminormedAddCommGroup V] (T : ℕ)
    (X : (n : C → ℕ) → Seeds n T → V) (x : V) : Prop :=
  ∀ ε > (0 : ℝ), ∀ s : ℕ, ProfileBound s fun n =>
    Limits.weightLaw (outerWidth n) T {E | ε ≤ ‖X n E - x‖}

def linearAverage {k : ℕ} (n : C → ℕ) (c : C) (f : (Fin k → ℝ) → ℝ)
    (A : Fin k → Fin k → ℝ) (E : Seeds n T) : ℝ :=
  (∑ i : Fin (n c), f (mv A (prefixRows (n := n) k E (rowIndex n c i)))) / n c

/-- P72 (16) for one fixed PL witness on the rows of its own class. -/
theorem fixed_class_average_tracks {k : ℕ} (hk : k ≤ T) (c : C) (f : (Fin k → ℝ) → ℝ)
    {L : ℝ} {p : ℕ} (hf : Limits.PseudoLipschitz f L p) :
    Tracks T (fun n E => (∑ i : Fin (n c), f (prefixRows (n := n) k E (rowIndex n c i))) / n c)
      (∫ ξ, f ξ ∂stdPi k) := by
  sorry

/-- A fixed polynomial envelope controls coefficient perturbations on the reference unit ball. -/
private lemma linear_test_envelope {k : ℕ} (A₀ : Fin k → Fin k → ℝ)
    {f : (Fin k → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hf : Limits.PseudoLipschitz f L p) :
    ∃ (w : (Fin k → ℝ) → ℝ) (Lw : ℝ) (q : ℕ), Limits.PseudoLipschitz w Lw q ∧
      ∀ (D : Fin k → Fin k → ℝ) (u : Fin k → ℝ), ‖D - A₀‖ ≤ 1 →
        |f (mv D u) - f (mv A₀ u)| ≤ ‖D - A₀‖ * w u := by
  -- Each output coordinate is a sum of products of a matrix entry and a row entry.
  have hloc : LocPL (fun D u => f (mv D u)) A₀ := by
    refine LocPL.comp_pl hf (F := fun a D u => mv D u a) fun a => ?_
    refine LocPL.finset_sum univ
      (F := fun (b : Fin k) (D : Fin k → Fin k → ℝ) (u : Fin k → ℝ) => D a b * u b) fun b _ => ?_
    refine LocPL.mul (F := fun (D : Fin k → Fin k → ℝ) (_ : Fin k → ℝ) => D a b)
      (G := fun _ u => u b) ?_ (LocPL.of_pl (pseudoLipschitz_coord b))
    refine LocPL.param (f := fun D => D a b) ?_
    intro D D'
    simpa only [Pi.sub_apply, Real.norm_eq_abs] using
      (norm_le_pi_norm ((D - D') a) b).trans (norm_le_pi_norm (D - D') a)
  obtain ⟨H, q, hH, hloc'⟩ := hloc.abs
  let w (u : Fin k → ℝ) := H * 2 ^ q * (1 + ‖u‖) ^ (q + 1)
  refine ⟨w, _, q, (Limits.pseudoLipschitz_one_add_norm_pow (k := k) q).const_mul (H * 2 ^ q), ?_⟩
  intro D u hD
  -- With the row held fixed, only the coefficient distance survives in the local PL bound.
  have h := hloc' D A₀ u u hD (by simp)
  simp only [sub_self, norm_zero, add_zero] at h
  have hbase : 1 + ‖u‖ + ‖u‖ ≤ 2 * (1 + ‖u‖) := by linarith
  have hpow : (1 + ‖u‖ + ‖u‖) ^ q ≤ 2 ^ q * (1 + ‖u‖) ^ (q + 1) := by
    calc
      _ ≤ (2 * (1 + ‖u‖)) ^ q := pow_le_pow_left₀ (by positivity) hbase q
      _ = (2 : ℝ) ^ q * (1 + ‖u‖) ^ q := mul_pow _ _ _
      _ ≤ _ := mul_le_mul_of_nonneg_left
        (pow_le_pow_right₀ (by linarith [norm_nonneg u]) (Nat.le_succ q)) (by positivity)
  calc
    |f (mv D u) - f (mv A₀ u)| ≤ H * (1 + ‖u‖ + ‖u‖) ^ q * ‖D - A₀‖ := h
    _ ≤ H * (2 ^ q * (1 + ‖u‖) ^ (q + 1)) * ‖D - A₀‖ :=
      mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hpow hH) (norm_nonneg _)
    _ = ‖D - A₀‖ * w u := by
      dsimp only [w]
      ring

/-- P72 Lemma 5, one class average with random linear row coefficients as in (22). -/
theorem class_average_tracks {k : ℕ} (hk : k ≤ T) (c : C)
    (A : (n : C → ℕ) → Seeds n T → Fin k → Fin k → ℝ) (A₀ : Fin k → Fin k → ℝ)
    (hA : Tracks T A A₀) (f : (Fin k → ℝ) → ℝ) {L : ℝ} {p : ℕ}
    (hf : Limits.PseudoLipschitz f L p) :
    Tracks T (fun n E => linearAverage n c f (A n E) E)
      (∫ ξ, f (mv A₀ ξ) ∂stdPi k) := by
  intro ε hε s
  obtain ⟨w, Lw, q, hw, hrow⟩ := linear_test_envelope A₀ hf
  let a := ∫ ξ, f (mv A₀ ξ) ∂stdPi k
  let b := ∫ ξ, w ξ ∂stdPi k
  -- Reserve half the tolerance for moving the coefficients while the envelope average is bounded.
  let δ := min 1 ((ε / 2) / (|b| + 1))
  have hb : 0 < |b| + 1 := by positivity
  have hδ : 0 < δ := lt_min one_pos (div_pos (half_pos hε) hb)
  have hbudget : δ * (|b| + 1) ≤ ε / 2 := (le_div_iff₀ hb).mp (min_le_right _ _)
  obtain ⟨KA, hKA⟩ := hA δ hδ s
  obtain ⟨Kw, hKw⟩ := fixed_class_average_tracks hk c w hw 1 one_pos s
  obtain ⟨Kf, hKf⟩ := fixed_class_average_tracks hk c (fun u => f (mv A₀ u))
    (Programs.PseudoLipschitz.comp_mv hf A₀) (ε / 2) (half_pos hε) s
  refine ⟨KA + Kw + Kf, fun n hn => ?_⟩
  let row (E : Seeds n T) (i : Fin (n c)) := prefixRows (n := n) k E (rowIndex n c i)
  let wAvg (E : Seeds n T) := (∑ i, w (row E i)) / n c
  let badA : Set (Seeds n T) := {E | δ ≤ ‖A n E - A₀‖}
  let badW : Set (Seeds n T) := {E | 1 ≤ ‖wAvg E - b‖}
  let badF : Set (Seeds n T) := {E | ε / 2 ≤ ‖linearAverage n c f A₀ E - a‖}
  -- Outside these three events, average the rowwise bound over exactly the rows of class c.
  have hsub : {E : Seeds n T | ε ≤ ‖linearAverage n c f (A n E) E - a‖} ⊆
      (badA ∪ badW) ∪ badF := by
    intro E hE
    by_contra hout
    simp only [badA, badW, badF, Set.mem_union, Set.mem_ofPred_eq, not_or, not_le, Real.norm_eq_abs] at hout
    obtain ⟨⟨hcoeff, hwavg⟩, hfavg⟩ := hout
    have hupper : wAvg E ≤ |b| + 1 := by linarith [(abs_lt.mp hwavg).2, le_abs_self b]
    have hdiff : |linearAverage n c f (A n E) E - linearAverage n c f A₀ E| ≤ ε / 2 := by
      calc
        _ ≤ ‖A n E - A₀‖ * wAvg E :=
          Outer.avg_sub_le_mul (fun i => f (mv (A n E) (row E i))) (fun i => f (mv A₀ (row E i)))
            (fun i => w (row E i)) (fun i => hrow _ _ (hcoeff.le.trans (min_le_left _ _)))
        _ ≤ ‖A n E - A₀‖ * (|b| + 1) := mul_le_mul_of_nonneg_left hupper (norm_nonneg _)
        _ ≤ δ * (|b| + 1) := mul_le_mul_of_nonneg_right hcoeff.le hb.le
        _ ≤ ε / 2 := hbudget
    change ε ≤ |linearAverage n c f (A n E) E - a| at hE
    linarith only [hE, hdiff, hfavg, abs_sub_le (linearAverage n c f (A n E) E) (linearAverage n c f A₀ E) a]
  -- Finite subadditivity adds the three constants at the same profile and order.
  let μ := Limits.weightLaw (outerWidth n) T
  calc
    _ ≤ μ ((badA ∪ badW) ∪ badF) := measure_mono hsub
    _ ≤ (μ badA + μ badW) + μ badF :=
      (measure_union_le _ _).trans (add_le_add (measure_union_le _ _) le_rfl)
    _ ≤ _ := by
      simp only [ENNReal.coe_add, add_mul]
      exact add_le_add (add_le_add (hKA n hn) (hKw n hn)) (hKf n hn)

/-- Local continuity of the singular Cholesky recursion on its exact zero-pivot branch. -/
theorem chol_tracks {M : ℕ} (mat : ℕ → Fin M) (k : ℕ)
    (Γ : (n : C → ℕ) → Seeds n T → ℕ → ℕ → ℝ) (Γ₀ : ℕ → ℕ → ℝ)
    (hΓ : ∀ a ≤ k, ∀ b ≤ k, mat a = mat b →
      Tracks T (fun n E => Γ n E a b) (Γ₀ a b))
    (hz : ∀ u < k, mat u = mat k → cholRec mat Γ₀ u u = 0 →
      ∀ n : C → ℕ, (∀ c, 0 < n c) → ∀ᵐ E ∂Limits.weightLaw (outerWidth n) T,
        cholRec mat (Γ n E) u u = 0) (t : ℕ) :
    Tracks T (fun n E => cholRec mat (Γ n E) k t) (cholRec mat Γ₀ k t) := by
  sorry

end TensorEngine.VardimReal.Forward
