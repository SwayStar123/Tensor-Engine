/- From smooth to pseudo-Lipschitz test functions (task 41, G13). `exists_polySmooth_approx`: a pseudo-Lipschitz ψ is
   within δ + (polynomial)/R of a compactly supported C^∞ function. `master_of_polySmooth`: if the master conclusion
   holds for every PolySmooth test function and every row moment (1 + ‖G^K_α‖)^q is bounded uniformly in n, α under
   the law family P and under the Gaussian law, it holds for every pseudo-Lipschitz ψ of any degree. -/
import TensorEngine.Proofs.Programs.Univ.Apriori.PolyOps
import TensorEngine.Proofs.Programs.Univ.Lindeberg.Approx
import TensorEngine.Proofs.Programs.Univ.Lindeberg.Limit
import TensorEngine.Proofs.Programs.Univ.Markov

open MeasureTheory ProbabilityTheory Filter Topology
open scoped ContDiff ENNReal

noncomputable section

namespace TensorEngine.Programs.Univ

open Limits (PseudoLipschitz)

variable {K : ℕ} {ψ : (Fin K → ℝ) → ℝ} {L : ℝ} {p : ℕ}

theorem exists_polySmooth_approx (hψ : PseudoLipschitz ψ L p) {δ R : ℝ} (hδ : 0 < δ) (hR : 1 ≤ R) :
    ∃ ψ' : (Fin K → ℝ) → ℝ, PolySmooth ψ' ∧
      ∀ u, |ψ u - ψ' u| ≤ δ + 2 * (|ψ 0| + |L|) * (1 + ‖u‖) ^ (p + 2) / R := by
  have hR0 : 0 < R := by linarith
  set c := |L| * (2 + 4 * R) ^ p with hc
  have hc0 : 0 ≤ c := by positivity
  set ε₀ := min 1 (δ / (c + 1))
  have hε₀ : 0 < ε₀ := lt_min one_pos (by positivity)
  obtain ⟨g, hg, hdist⟩ := hψ.continuous.exists_contDiff_dist_le_of_forall_mem_ball_dist_le hε₀
  have hclose : ∀ a : Fin K → ℝ, ‖a‖ ≤ 2 * R → |g a - ψ a| ≤ δ := fun a ha => by
    have := hdist a δ fun x hx => by
      rw [Metric.mem_ball, dist_eq_norm] at hx
      rw [Real.dist_eq]
      refine (pl_local_bound hψ (hx.le.trans (min_le_left _ _))).trans ?_
      have h1 : (2 + 2 * ‖a‖) ^ p ≤ (2 + 4 * R) ^ p := pow_le_pow_left₀ (by positivity) (by linarith) p
      have h2 : ‖x - a‖ ≤ δ / (c + 1) := hx.le.trans (min_le_right _ _)
      calc ‖x - a‖ * (|L| * (2 + 2 * ‖a‖) ^ p) ≤ δ / (c + 1) * c := by
            gcongr
            exact mul_le_mul_of_nonneg_left h1 (abs_nonneg L)
        _ ≤ δ := by
            rw [div_mul_eq_mul_div, div_le_iff₀ (by positivity)]
            nlinarith
    simpa [Real.dist_eq] using this
  set χ : ContDiffBump (0 : Fin K → ℝ) := ⟨R, 2 * R, hR0, by linarith⟩
  refine ⟨fun u => χ u * g u, polySmooth_of_hasCompactSupport (χ.contDiff.mul hg) χ.hasCompactSupport.mul_right,
    fun u => ?_⟩
  have ht : 0 ≤ ‖u‖ := norm_nonneg u
  have hχ1 : 1 - χ u ≤ ‖u‖ / R := by
    by_cases h : ‖u‖ ≤ R
    · rw [χ.one_of_mem_closedBall (by simpa using h), sub_self]
      positivity
    · calc 1 - χ u ≤ 1 := by linarith [χ.nonneg' u]
        _ ≤ ‖u‖ / R := (one_le_div hR0).2 (not_le.1 h).le
  have hχ0 : 0 ≤ 1 - χ u := by linarith [χ.le_one (x := u)]
  have hcut : χ u * |ψ u - g u| ≤ δ := by
    by_cases h : ‖u‖ < 2 * R
    · calc χ u * |ψ u - g u| ≤ 1 * δ := by
            rw [abs_sub_comm]
            exact mul_le_mul (χ.le_one) (hclose u h.le) (abs_nonneg _) zero_le_one
        _ = δ := one_mul δ
    · rw [χ.zero_of_le_dist (by simpa using not_lt.1 h), zero_mul]
      exact hδ.le
  have hA : 0 ≤ |ψ 0| + |L| := by positivity
  have hgrow := hψ.growth u
  have hsplit : ψ u - χ u * g u = (1 - χ u) * ψ u + χ u * (ψ u - g u) := by ring
  rw [hsplit]
  refine (abs_add_le _ _).trans ?_
  rw [abs_mul, abs_mul, abs_of_nonneg hχ0, abs_of_nonneg (χ.nonneg' u)]
  have h1 : (1 - χ u) * |ψ u| ≤ 2 * (|ψ 0| + |L|) * (1 + ‖u‖) ^ (p + 2) / R := by
    calc (1 - χ u) * |ψ u| ≤ (‖u‖ / R) * ((|ψ 0| + |L|) * (1 + ‖u‖) ^ (p + 1)) := by gcongr
      _ = (|ψ 0| + |L|) * (‖u‖ * (1 + ‖u‖) ^ (p + 1)) / R := by ring
      _ ≤ (|ψ 0| + |L|) * (2 * (1 + ‖u‖) ^ (p + 2)) / R := by
          have h : ‖u‖ * (1 + ‖u‖) ^ (p + 1) ≤ 2 * (1 + ‖u‖) ^ (p + 2) := by
            calc ‖u‖ * (1 + ‖u‖) ^ (p + 1) ≤ (1 + ‖u‖) * (1 + ‖u‖) ^ (p + 1) := by gcongr; linarith
              _ = (1 + ‖u‖) ^ (p + 2) := by ring
              _ ≤ 2 * (1 + ‖u‖) ^ (p + 2) := by nlinarith [pow_nonneg (by linarith : 0 ≤ 1 + ‖u‖) (p + 2)]
          exact div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left h hA) hR0.le
      _ = _ := by ring
  linarith

/-- Every row moment (1 + ‖G^K_α‖)^q is integrable, with a bound uniform in n and α, under the matrix laws P. -/
def RowMom {M : ℕ} (P : (n : ℕ) → Measure (Idx M n → ℝ)) (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
    (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) (K : ℕ) : Prop :=
  ∀ q : ℕ, ∃ B : ℝ, ∀ (n : ℕ) (α : Fin n),
    Integrable (fun W => (1 + ‖gvarsT mat tr σ φ n K W α‖) ^ q) (P n)
      ∧ ∫ W, (1 + ‖gvarsT mat tr σ φ n K W α‖) ^ q ∂P n ≤ B

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ} {φ : (k : ℕ) → (Fin k → ℝ) → ℝ}

lemma abs_testAvg_sub_le {ψ' : (Fin K → ℝ) → ℝ} (n : ℕ) (W : Idx M n → ℝ) :
    |testAvg mat tr σ φ K ψ n W - testAvg mat tr σ φ K ψ' n W|
      ≤ testAvg mat tr σ φ K (fun u => |ψ u - ψ' u|) n W := by
  simp only [testAvg, ← sub_div, ← Finset.sum_sub_distrib]
  rw [abs_div, Nat.abs_cast]
  exact div_le_div_of_nonneg_right (Finset.abs_sum_le_sum_abs _ _) (Nat.cast_nonneg n)

/-- The test average of a nonnegative f below δ + c (1 + ‖u‖)^q has mean below δ + c B under a law with row moments
    below B. -/
lemma integral_testAvg_le {n : ℕ} {P : Measure (Idx M n → ℝ)} [IsProbabilityMeasure P]
    (hφ : ∀ k, Measurable (φ k)) {f : (Fin K → ℝ) → ℝ} (hf : Continuous f) (h0 : ∀ u, 0 ≤ f u)
    {δ c B : ℝ} {q : ℕ} (hδ : 0 ≤ δ) (hc : 0 ≤ c) (hB : 0 ≤ B) (hbd : ∀ u, f u ≤ δ + c * (1 + ‖u‖) ^ q)
    (hrow : ∀ α : Fin n, Integrable (fun W => (1 + ‖gvarsT mat tr σ φ n K W α‖) ^ q) P
      ∧ ∫ W, (1 + ‖gvarsT mat tr σ φ n K W α‖) ^ q ∂P ≤ B) :
    Integrable (testAvg mat tr σ φ K f n) P ∧ ∫ W, testAvg mat tr σ φ K f n W ∂P ≤ δ + c * B := by
  have hrowint : ∀ α : Fin n, Integrable (fun W => f (gvarsT mat tr σ φ n K W α)) P := fun α =>
    Integrable.mono' (integrable_const δ |>.add ((hrow α).1.const_mul c))
      (hf.measurable.comp ((measurable_pi_apply α).comp (measurable_gvarsT hφ K))).aestronglyMeasurable
      (Eventually.of_forall fun W => by
        rw [Real.norm_eq_abs, abs_of_nonneg (h0 _)]
        exact hbd _)
  have hrowle : ∀ α : Fin n, ∫ W, f (gvarsT mat tr σ φ n K W α) ∂P ≤ δ + c * B := fun α => by
    calc ∫ W, f (gvarsT mat tr σ φ n K W α) ∂P
        ≤ ∫ W, (δ + c * (1 + ‖gvarsT mat tr σ φ n K W α‖) ^ q) ∂P :=
          integral_mono (hrowint α) (integrable_const δ |>.add ((hrow α).1.const_mul c)) fun W => hbd _
      _ = δ + c * ∫ W, (1 + ‖gvarsT mat tr σ φ n K W α‖) ^ q ∂P := by
          rw [integral_add (integrable_const δ) ((hrow α).1.const_mul c), integral_const_mul]
          simp
      _ ≤ δ + c * B := by gcongr; exact (hrow α).2
  refine ⟨(integrable_finsetSum _ fun α _ => hrowint α).div_const _, ?_⟩
  simp only [testAvg]
  rw [integral_div, integral_finsetSum _ fun α _ => hrowint α]
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · simp only [Finset.univ_eq_empty, Finset.sum_empty, zero_div]
    positivity
  · rw [div_le_iff₀ (by exact_mod_cast hn)]
    calc ∑ α, ∫ W, f (gvarsT mat tr σ φ n K W α) ∂P ≤ ∑ _α : Fin n, (δ + c * B) :=
          Finset.sum_le_sum fun α _ => hrowle α
      _ = (δ + c * B) * n := by rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_comm]

/-- Convergence in probability and a mean bound on a dominating variable bound the limit. -/
theorem abs_le_of_inProb {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {P : ∀ n, Measure (Ω n)}
    [∀ n, IsProbabilityMeasure (P n)] {Y X : ∀ n, Ω n → ℝ} {y b : ℝ} (hb : 0 ≤ b) (hX0 : ∀ n w, 0 ≤ X n w)
    (hYX : ∀ n w, |Y n w| ≤ X n w) (hX : ∀ n, Integrable (X n) (P n) ∧ ∫ w, X n w ∂P n ≤ b)
    (hY : ∀ s > 0, Tendsto (fun n => P n {w | s ≤ |Y n w - y|}) atTop (𝓝 0)) : |y| ≤ b := by
  by_contra hlt
  rw [not_le] at hlt
  set s := (|y| - b) / 4
  have hs : 0 < s := by simp only [s]; linarith
  have ht : 0 < b + s := by linarith
  have h1 : ∀ n, 1 ≤ P n {w | s ≤ |Y n w - y|} + ENNReal.ofReal (b / (b + s)) := fun n => by
    calc (1 : ℝ≥0∞) = P n Set.univ := measure_univ.symm
      _ ≤ P n {w | s ≤ |Y n w - y|} + P n {w | s ≤ |Y n w - y|}ᶜ := measure_univ_le_add_compl _
      _ ≤ _ := by
        refine add_le_add_right ?_ _
        calc P n {w | s ≤ |Y n w - y|}ᶜ ≤ P n {w | b + s ≤ X n w} := by
              refine measure_mono fun w hw => ?_
              have hw' : |Y n w - y| < s := not_le.1 hw
              have h1 := hYX n w
              have h2 := abs_sub_abs_le_abs_sub y (Y n w)
              rw [abs_sub_comm] at h2
              show b + s ≤ X n w
              simp only [s] at hw' ⊢
              linarith
          _ ≤ ENNReal.ofReal ((∫ w, X n w ∂P n) / (b + s)) := meas_ge_le_ofReal_integral (hX n).1 (hX0 n) ht
          _ ≤ _ := ENNReal.ofReal_le_ofReal (div_le_div_of_nonneg_right (hX n).2 ht.le)
  have h2 : 1 ≤ ENNReal.ofReal (b / (b + s)) :=
    ge_of_tendsto' (by simpa using (hY s hs).add_const (ENNReal.ofReal (b / (b + s)))) h1
  rw [ENNReal.one_le_ofReal, le_div_iff₀ ht] at h2
  linarith

theorem master_of_polySmooth {P : (n : ℕ) → Measure (Idx M n → ℝ)} [∀ n, IsProbabilityMeasure (P n)]
    (hφ : ∀ k, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (φ k) L p)
    (hpoly : ∀ ψ' : (Fin K → ℝ) → ℝ, PolySmooth ψ' → MasterConcl P mat tr σ φ K ψ')
    (hμ : RowMom P mat tr σ φ K) (hγ : RowMom (matsLaw M) mat tr σ φ K)
    (hψ : PseudoLipschitz ψ L p) : MasterConcl P mat tr σ φ K ψ := by
  intro ε hε
  have hφm := measurable_nonlin hφ
  obtain ⟨Bμ, hBμ⟩ := hμ (p + 2)
  obtain ⟨BG, hBG⟩ := hγ (p + 2)
  set B := |Bμ| + |BG|
  have hB : 0 ≤ B := by positivity
  set A := |ψ 0| + |L|
  have hA : 0 ≤ A := by positivity
  rw [ENNReal.tendsto_nhds_zero]
  intro η hη
  obtain ⟨r, -, hr, hrη⟩ := ENNReal.lt_iff_exists_real_btwn.1 hη
  have hr0 : 0 < r := ENNReal.ofReal_pos.1 hr
  set β := min (ε / 4) (r * ε / 8) with hβdef
  have hβ : 0 < β := lt_min (by positivity) (by positivity)
  set R := max 1 (4 * A * B / β)
  have hR : 0 < R := lt_of_lt_of_le one_pos (le_max_left _ _)
  obtain ⟨ψ', hψ'p, hψ'⟩ := exists_polySmooth_approx hψ (half_pos hβ) (le_max_left 1 (4 * A * B / β))
  have hbd : ∀ u, |ψ u - ψ' u| ≤ β / 2 + 2 * A / R * (1 + ‖u‖) ^ (p + 2) := fun u => by
    refine (hψ' u).trans (le_of_eq ?_)
    ring
  have hcB : 2 * A / R * B ≤ β / 2 := by
    rw [div_mul_eq_mul_div, div_le_iff₀ hR]
    have : 4 * A * B / β ≤ R := le_max_right _ _
    rw [div_le_iff₀ hβ] at this
    nlinarith
  have hψc := hψ.continuous
  have hψ'c := (polySmooth_pseudoLipschitz hψ'p).elim fun L' h => h.elim fun p' h => h.continuous
  set X := fun n => testAvg mat tr σ φ K (fun u => |ψ u - ψ' u|) n
  have hXc : Continuous fun u => |ψ u - ψ' u| := (hψc.sub hψ'c).abs
  have hXlaw : ∀ (Q : (n : ℕ) → Measure (Idx M n → ℝ)) [∀ n, IsProbabilityMeasure (Q n)] (b : ℝ), b ≤ B →
      (∀ (n : ℕ) (α : Fin n), Integrable (fun W => (1 + ‖gvarsT mat tr σ φ n K W α‖) ^ (p + 2)) (Q n)
        ∧ ∫ W, (1 + ‖gvarsT mat tr σ φ n K W α‖) ^ (p + 2) ∂Q n ≤ b) →
      ∀ n, Integrable (X n) (Q n) ∧ ∫ W, X n W ∂Q n ≤ β := fun Q _ b hb hrow n => by
    have := integral_testAvg_le (P := Q n) hφm hXc (fun u => abs_nonneg _) (half_pos hβ).le
      (by positivity : 0 ≤ 2 * A / R) hB hbd fun α => ⟨(hrow n α).1, (hrow n α).2.trans hb⟩
    exact ⟨this.1, this.2.trans (by linarith)⟩
  have hXμ := hXlaw P Bμ (by linarith [le_abs_self Bμ, abs_nonneg BG]) hBμ
  have hXG := hXlaw (matsLaw M) BG (by linarith [le_abs_self BG, abs_nonneg Bμ]) hBG
  obtain ⟨L', p', hψ'L⟩ := polySmooth_pseudoLipschitz hψ'p
  set c₀ := ∫ ξ, ψ (zG mat tr σ φ K (thetaStarG mat tr σ φ K K) ξ) ∂(stdPi K)
  set c₀' := ∫ ξ, ψ' (zG mat tr σ φ K (thetaStarG mat tr σ φ K K) ξ) ∂(stdPi K)
  have hlim : |c₀ - c₀'| ≤ β := by
    refine abs_le_of_inProb (P := matsLaw M) (Y := fun n W => testAvg mat tr σ φ K ψ n W - testAvg mat tr σ φ K ψ' n W)
      (X := X) hβ.le (fun n W => div_nonneg (Finset.sum_nonneg fun _ _ => abs_nonneg _) (Nat.cast_nonneg _))
      (fun n W => abs_testAvg_sub_le n W) hXG fun s hs => ?_
    have h1 := netsorGen_master_free mat tr σ φ hφ K ψ L p hψ (s / 2) (half_pos hs)
    have h2 := netsorGen_master_free mat tr σ φ hφ K ψ' L' p' hψ'L (s / 2) (half_pos hs)
    refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds (by simpa using h1.add h2)
      (fun _ => zero_le) fun n => (measure_mono fun W hW => ?_).trans (measure_union_le _ _)
    by_contra hnot
    simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_le] at hnot
    have : s ≤ |testAvg mat tr σ φ K ψ n W - testAvg mat tr σ φ K ψ' n W - (c₀ - c₀')| := hW
    have := abs_sub (testAvg mat tr σ φ K ψ n W - c₀) (testAvg mat tr σ φ K ψ' n W - c₀')
    have e : testAvg mat tr σ φ K ψ n W - c₀ - (testAvg mat tr σ φ K ψ' n W - c₀')
        = testAvg mat tr σ φ K ψ n W - testAvg mat tr σ φ K ψ' n W - (c₀ - c₀') := by ring
    rw [e] at this
    linarith [hnot.1, hnot.2]
  have hev := ENNReal.tendsto_nhds_zero.1 (hpoly ψ' hψ'p (ε / 2) (half_pos hε)) (ENNReal.ofReal (r / 2))
    (ENNReal.ofReal_pos.2 (half_pos hr0))
  filter_upwards [hev] with n hn
  have hsub : {W | ε ≤ |testAvg mat tr σ φ K ψ n W - c₀|} ⊆ {W | ε / 4 ≤ X n W}
      ∪ {W | ε / 2 ≤ |testAvg mat tr σ φ K ψ' n W - c₀'|} := fun W hW => by
    by_contra hnot
    simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_le] at hnot hW
    have h1 := abs_testAvg_sub_le (ψ := ψ) (ψ' := ψ') (mat := mat) (tr := tr) (σ := σ) (φ := φ) n W
    have h2 := abs_sub_le (testAvg mat tr σ φ K ψ n W) (testAvg mat tr σ φ K ψ' n W) c₀
    have h3 := abs_sub_le (testAvg mat tr σ φ K ψ' n W) c₀' c₀
    have h5 : β ≤ ε / 4 := min_le_left _ _
    have hX' : X n W = testAvg mat tr σ φ K (fun u => |ψ u - ψ' u|) n W := rfl
    linarith [hnot.1, hnot.2, abs_sub_comm c₀' c₀, abs_sub_comm c₀ c₀']
  have hmk : P n {W | ε / 4 ≤ X n W} ≤ ENNReal.ofReal (r / 2) := by
    refine (meas_ge_le_ofReal_integral (hXμ n).1 (fun W => div_nonneg (Finset.sum_nonneg fun _ _ => abs_nonneg _)
      (Nat.cast_nonneg _)) (by positivity)).trans (ENNReal.ofReal_le_ofReal ?_)
    rw [div_le_iff₀ (by positivity)]
    have : β ≤ r * ε / 8 := min_le_right _ _
    linarith [(hXμ n).2]
  calc P n {W | ε ≤ |testAvg mat tr σ φ K ψ n W - c₀|}
      ≤ P n ({W | ε / 4 ≤ X n W} ∪ {W | ε / 2 ≤ |testAvg mat tr σ φ K ψ' n W - c₀'|}) := measure_mono hsub
    _ ≤ ENNReal.ofReal (r / 2) + ENNReal.ofReal (r / 2) := (measure_union_le _ _).trans (add_le_add hmk hn)
    _ = ENNReal.ofReal r := by rw [← ENNReal.ofReal_add (by positivity) (by positivity)]; ring_nf
    _ ≤ η := hrη.le

end TensorEngine.Programs.Univ
