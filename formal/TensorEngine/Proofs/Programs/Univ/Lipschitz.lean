/- Universality of the Tensor Programs master theorem for Lipschitz nonlinearities (task 41, a2; Golikov–Yang Thm D.2).
   `netsor_general_master_univ_lip`: every general NETSOR⊤ program (transposes, reuse) whose nonlinearities are Lipschitz
   (relu, leaky relu, hard tanh, ...) converges, under iid sub-Gaussian standardised entries, to the Gaussian limit, for
   degree-1 pseudo-Lipschitz test functions. Three-term argument: mollify each φ_k to a PolySmooth φ^δ within δ
   (`Lipschitz/Mollify`); the two programs' test averages differ by `O(δ) + o(1)` under the entry law AND under the
   Gaussian law (`Lipschitz/Close`, from `Stab.gvars_msApprox` with the operator-norm bounds `opNorm_tendsto_subG` and
   `opNormBoundC_eight`); `netsor_general_master_univ_subG` (φ^δ, entry law) and `netsorGen_master_free` (Gaussian) then
   give the limits, so the limits of φ and φ^δ differ by `O(δ)` and the claim follows as δ → 0. -/
import TensorEngine.Proofs.Programs.Univ.General
import TensorEngine.Proofs.Programs.Univ.OpNorm
import TensorEngine.Proofs.Programs.Univ.Lipschitz.Close
import TensorEngine.Proofs.Programs.Univ.Lipschitz.Mollify

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Programs.Univ

open Limits (PseudoLipschitz)

variable {M : ℕ} {P : (n : ℕ) → Measure (Idx M n → ℝ)}

/-- The Gaussian limit of the test average. -/
def limVal (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) (K : ℕ)
    (ψ : (Fin K → ℝ) → ℝ) : ℝ :=
  ∫ ξ, ψ (zG mat tr σ φ K (thetaStarG mat tr σ φ K K) ξ) ∂(stdPi K)

/-! ### Real-number lemmas -/

lemma opNormBoundC_mono {C₁ C₂ : ℝ} (h : Stab.OpNormBoundC M C₁ P) (h1 : 0 ≤ C₁) (h12 : C₁ ≤ C₂) :
    Stab.OpNormBoundC M C₂ P := fun w => by
  refine Stab.tendsto_measure_zero_of_subset' (fun n Ws hbad => ?_) (h w)
  intro hle
  exact hbad fun v => (hle v).trans
    (mul_le_mul_of_nonneg_right (pow_le_pow_left₀ h1 h12 2) (Finset.sum_nonneg fun _ _ => sq_nonneg _))

/-- δ and τ small enough that `(δ² T + τ) (Kc + 1) ≤ ¾ ε²`. -/
lemma exists_regime {T Kc ε : ℝ} (hT : 0 ≤ T) (hKc : 0 ≤ Kc) (hε : 0 < ε) :
    ∃ δ τ : ℝ, 0 < δ ∧ δ ≤ 1 ∧ 0 < τ ∧ τ ≤ 1 ∧ (δ ^ 2 * T + τ) * (Kc + 1) ≤ 3 / 4 * ε ^ 2 := by
  have hq : 0 < Kc + 1 := by linarith
  have hε2 : 0 < ε ^ 2 := by positivity
  refine ⟨min 1 (ε ^ 2 / (4 * (Kc + 1) * (T + 1))), min 1 (ε ^ 2 / (2 * (Kc + 1))), lt_min one_pos (by positivity),
    min_le_left _ _, lt_min one_pos (by positivity), min_le_left _ _, ?_⟩
  set δ := min 1 (ε ^ 2 / (4 * (Kc + 1) * (T + 1))) with hδ
  set τ := min 1 (ε ^ 2 / (2 * (Kc + 1))) with hτ
  have hδ0 : 0 ≤ δ := (lt_min one_pos (by positivity)).le
  have hδ1 : δ ≤ 1 := min_le_left _ _
  have h1 : δ ^ 2 ≤ ε ^ 2 / (4 * (Kc + 1) * (T + 1)) :=
    calc δ ^ 2 ≤ δ := by nlinarith
      _ ≤ _ := min_le_right _ _
  have h2 : δ ^ 2 * T ≤ ε ^ 2 / (4 * (Kc + 1)) := by
    calc δ ^ 2 * T ≤ ε ^ 2 / (4 * (Kc + 1) * (T + 1)) * (T + 1) := by
          nlinarith [mul_le_mul_of_nonneg_right h1 (by linarith : 0 ≤ T + 1)]
      _ = ε ^ 2 / (4 * (Kc + 1)) := by field_simp
  have h3 : τ ≤ ε ^ 2 / (2 * (Kc + 1)) := min_le_right _ _
  calc (δ ^ 2 * T + τ) * (Kc + 1) ≤ (ε ^ 2 / (4 * (Kc + 1)) + ε ^ 2 / (2 * (Kc + 1))) * (Kc + 1) :=
        mul_le_mul_of_nonneg_right (add_le_add h2 h3) hq.le
    _ = 3 / 4 * ε ^ 2 := by field_simp; ring

/-- The error regime: with δ, τ ≤ 1 small, the cubic bound of `avg_diff_lt` is below ε². -/
lemma regime_lt {L B T δ τ ε : ℝ} (hT : 0 ≤ T) (hδ0 : 0 ≤ δ) (hδ : δ ≤ 1) (hτ0 : 0 ≤ τ) (hτ : τ ≤ 1)
    (hsmall : (δ ^ 2 * T + τ) * (3 * L ^ 2 * (2 + 4 * B + T) + 1) ≤ 3 / 4 * ε ^ 2) (hε : 0 < ε) :
    L ^ 2 * (3 * (1 + 4 * B + δ ^ 2 * T + τ)) * (δ ^ 2 * T + τ) < ε ^ 2 := by
  have hD : 0 ≤ δ ^ 2 * T + τ := by positivity
  have hδ2 : δ ^ 2 * T ≤ T := mul_le_of_le_one_left hT (by nlinarith)
  have h1 : L ^ 2 * (3 * (1 + 4 * B + δ ^ 2 * T + τ)) ≤ 3 * L ^ 2 * (2 + 4 * B + T) := by nlinarith [sq_nonneg L]
  have h2 := mul_le_mul_of_nonneg_right h1 hD
  nlinarith [sq_nonneg ε]

/-! ### Limits -/

/-- Three events of probability → 0 leave room for a point: the three limits are then close. -/
lemma abs_sub_lt_of_tendsto [∀ n, IsProbabilityMeasure (P n)] {a b : (n : ℕ) → (Idx M n → ℝ) → ℝ} {X Y ε : ℝ}
    (ha : Tendsto (fun n => P n {Ws | ε ≤ |a n Ws - X|}) atTop (𝓝 0))
    (hb : Tendsto (fun n => P n {Ws | ε ≤ |b n Ws - Y|}) atTop (𝓝 0))
    (hab : Tendsto (fun n => P n {Ws | ε ≤ |b n Ws - a n Ws|}) atTop (𝓝 0)) : |X - Y| < 3 * ε := by
  have hsum : Tendsto (fun n => P n {Ws | ε ≤ |a n Ws - X|} + P n {Ws | ε ≤ |b n Ws - Y|}
      + P n {Ws | ε ≤ |b n Ws - a n Ws|}) atTop (𝓝 0) := by
    simpa using (ha.add hb).add hab
  obtain ⟨n, hn⟩ := (hsum.eventually (gt_mem_nhds (zero_lt_one : (0 : ENNReal) < 1))).exists
  have hlt : P n ({Ws | ε ≤ |a n Ws - X|} ∪ {Ws | ε ≤ |b n Ws - Y|} ∪ {Ws | ε ≤ |b n Ws - a n Ws|}) < 1 :=
    lt_of_le_of_lt ((measure_union_le _ _).trans (add_le_add (measure_union_le _ _) le_rfl)) hn
  have hne : ({Ws | ε ≤ |a n Ws - X|} ∪ {Ws | ε ≤ |b n Ws - Y|} ∪ {Ws | ε ≤ |b n Ws - a n Ws|}) ≠ Set.univ := by
    intro h
    rw [h, measure_univ] at hlt
    exact lt_irrefl _ hlt
  obtain ⟨Ws, hWs⟩ := Set.ne_univ_iff_exists_notMem _ |>.1 hne
  simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_le] at hWs
  obtain ⟨⟨h1, h2⟩, h3⟩ := hWs
  have := abs_sub_le X (a n Ws) (b n Ws)
  have := abs_sub_le (a n Ws) (b n Ws) Y
  have := abs_sub_comm X (a n Ws)
  rw [abs_lt] at h1 h2 h3
  rw [abs_lt]
  constructor <;> linarith

variable (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) {φ : (k : ℕ) → (Fin k → ℝ) → ℝ} {K : ℕ}
  {ψ : (Fin K → ℝ) → ℝ}

/-- The test averages of the program and of a program within δ are within ε₁, given the mean squared norm bound. -/
lemma avg_close_tendsto {C : ℝ} (hC : Stab.OpNormBoundC M C P) {L : ℕ → ℝ}
    (hL : ∀ k u v, |φ k u - φ k v| ≤ L k * ‖u - v‖) {φ' : (k : ℕ) → (Fin k → ℝ) → ℝ} {δ : ℝ}
    (hδ : ∀ k u, |φ k u - φ' k u| ≤ δ) {Lψ : ℝ} (hψ : PseudoLipschitz ψ Lψ 1) {B ε τ : ℝ} (hε : 0 ≤ ε) (hτ : 0 < τ)
    (hlt : Lψ ^ 2 * (3 * (1 + 4 * B + δ ^ 2 * closeT σ L C K + τ)) * (δ ^ 2 * closeT σ L C K + τ) < ε ^ 2)
    (hB : Tendsto (fun n => P n {Ws | B < testAvg mat tr σ φ K (fun u => ‖u‖ ^ 2) n Ws}) atTop (𝓝 0)) :
    Tendsto (fun n => P n {Ws | ε ≤ |testAvg mat tr σ φ' K ψ n Ws - testAvg mat tr σ φ K ψ n Ws|}) atTop (𝓝 0) := by
  refine Stab.tendsto_measure_zero_of_subset (fun n Ws hw => ?_) hB
    (gvars_close_sum mat tr σ φ φ' L hC hL hδ K hτ)
  by_contra hcon
  simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_lt, not_le] at hcon
  obtain ⟨hS, hΔ⟩ := hcon
  have h := avg_diff_lt (fun i => gvarsT mat tr σ φ n K Ws i) (fun i => gvarsT mat tr σ φ' n K Ws i) hψ hε hlt hS hΔ
  exact absurd hw (not_le.2 h)

/-- **The general NETSOR⊤ master theorem for Lipschitz nonlinearities under non-Gaussian entries.** Every program
    with Lipschitz φ_k (transposes, reuse), every standardised sub-Gaussian entry law and every degree-1
    pseudo-Lipschitz test function: the test average converges in probability to the Gaussian limit. -/
theorem netsor_general_master_univ_lip {μ : Measure ℝ} (hμ : Std μ) (hs : SubG μ)
    (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ)
    (hφ : ∀ k, ∃ L : ℝ, ∀ u v, |φ k u - φ k v| ≤ L * ‖u - v‖) (K : ℕ) (ψ : (Fin K → ℝ) → ℝ) (L : ℝ)
    (hψ : PseudoLipschitz ψ L 1) : MasterConcl (iidLaw μ M) mat tr σ φ K ψ := by
  have := hμ.prob
  obtain ⟨c, hc⟩ := hs
  choose Lφ hLφ using hφ
  -- the operator-norm constant, common to both laws
  set C : ℝ := max 8 (8 * Real.sqrt c) with hCdef
  have hC1 : Stab.OpNormBoundC M C (iidLaw μ M) :=
    opNormBoundC_mono (fun w => opNorm_tendsto_subG hc w) (by positivity) (le_max_right _ _)
  have hC0 : Stab.OpNormBoundC M C (fun n => matsLaw M n) :=
    opNormBoundC_mono (Stab.opNormBoundC_eight M) (by norm_num) (le_max_left _ _)
  have hPL : ∀ k, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (φ k) L p := fun k =>
    ⟨Lφ k, 0, fun u v => by simpa using hLφ k u v⟩
  -- the anchor program, within 1 of φ, and the bound on the mean squared norm under both laws
  choose g1 hg1 using fun k => exists_polySmooth_close (hLφ k) (one_pos : (0 : ℝ) < 1)
  have hM1 : ∀ (φ' : (k : ℕ) → (Fin k → ℝ) → ℝ), (∀ k, PolySmooth (φ' k)) →
      ∀ ε : ℝ, 0 < ε → Tendsto (fun n => iidLaw μ M n {Ws | ε ≤ |testAvg mat tr σ φ' K ψ n Ws
        - limVal mat tr σ φ' K ψ|}) atTop (𝓝 0) := fun φ' hφ' =>
    netsor_general_master_univ_subG hμ ⟨c, hc⟩ mat tr σ φ' hφ' K ψ L 1 hψ
  have hM0 : ∀ (φ' : (k : ℕ) → (Fin k → ℝ) → ℝ), (∀ k, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (φ' k) L p) →
      ∀ ε : ℝ, 0 < ε → Tendsto (fun n => matsLaw M n {Ws | ε ≤ |testAvg mat tr σ φ' K ψ n Ws
        - limVal mat tr σ φ' K ψ|}) atTop (𝓝 0) := fun φ' hφ' =>
    netsorGen_master_free mat tr σ φ' hφ' K ψ L 1 hψ
  set T : ℝ := closeT σ Lφ C K with hT
  set c2 : ℝ := limVal mat tr σ g1 K (fun u => ‖u‖ ^ 2) with hc2
  set B : ℝ := 2 * (|c2| + 1) + 2 * (T + 1) with hBdef
  have hB0 : 0 ≤ B := by
    have := closeT_nonneg σ Lφ C K
    rw [hBdef]
    linarith [abs_nonneg c2]
  have hBsub : ∀ n (Ws : Idx M n → ℝ), B < testAvg mat tr σ φ K (fun u => ‖u‖ ^ 2) n Ws →
      2 * (c2 + 1) + 2 * (T + 1) < testAvg mat tr σ φ K (fun u => ‖u‖ ^ 2) n Ws := fun n Ws h => by
    refine lt_of_le_of_lt ?_ h
    have := le_abs_self c2
    linarith
  have hB1 : Tendsto (fun n => iidLaw μ M n {Ws | B < testAvg mat tr σ φ K (fun u => ‖u‖ ^ 2) n Ws}) atTop (𝓝 0) :=
    Stab.tendsto_measure_zero_of_subset' (fun n Ws h => hBsub n Ws h)
      (tight_msNorm mat tr σ φ g1 Lφ hC1 hLφ (fun k u => (hg1 k).2 u) K fun ε hε => by
        have := netsor_general_master_univ_subG hμ ⟨c, hc⟩ mat tr σ g1 (fun k => (hg1 k).1) K
          (fun u => ‖u‖ ^ 2) 1 1 Stab.pseudoLipschitz_normSq ε hε
        exact this)
  have hB0' : Tendsto (fun n => matsLaw M n {Ws | B < testAvg mat tr σ φ K (fun u => ‖u‖ ^ 2) n Ws}) atTop (𝓝 0) :=
    Stab.tendsto_measure_zero_of_subset' (fun n Ws h => hBsub n Ws h)
      (tight_msNorm mat tr σ φ g1 Lφ hC0 hLφ (fun k u => (hg1 k).2 u) K fun ε hε => by
        have := netsorGen_master_free mat tr σ g1 (fun k => polySmooth_pseudoLipschitz (hg1 k).1) K
          (fun u => ‖u‖ ^ 2) 1 1 Stab.pseudoLipschitz_normSq ε hε
        exact this)
  have hT0 : 0 ≤ T := closeT_nonneg σ Lφ C K
  intro ε hε
  set ε1 : ℝ := ε / 6 with hε1def
  have hε1 : 0 < ε1 := by positivity
  obtain ⟨δ, τ, hδ0, hδ1, hτ0, hτ1, hsmall⟩ :=
    exists_regime hT0 (by positivity : 0 ≤ 3 * L ^ 2 * (2 + 4 * B + T)) hε1
  have hlt := regime_lt hT0 hδ0.le hδ1 hτ0.le hτ1 hsmall hε1
  choose gδ hgδ using fun k => exists_polySmooth_close (hLφ k) hδ0
  have hδsup : ∀ k u, |φ k u - gδ k u| ≤ δ := fun k u => (hgδ k).2 u
  have hPSδ : ∀ k, PolySmooth (gδ k) := fun k => (hgδ k).1
  have hcl1 := avg_close_tendsto mat tr σ hC1 hLφ hδsup hψ hε1.le hτ0 hlt hB1
  have hcl0 := avg_close_tendsto mat tr σ hC0 hLφ hδsup hψ hε1.le hτ0 hlt hB0'
  have hlim : |limVal mat tr σ φ K ψ - limVal mat tr σ gδ K ψ| < 3 * ε1 :=
    abs_sub_lt_of_tendsto (P := fun n => matsLaw M n) (hM0 φ hPL ε1 hε1)
      (hM0 gδ (fun k => polySmooth_pseudoLipschitz (hPSδ k)) ε1 hε1) hcl0
  refine Stab.tendsto_measure_zero_of_subset (fun n Ws hw => ?_) hcl1 (hM1 gδ hPSδ ε1 hε1)
  by_contra hcon
  simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_le] at hcon
  obtain ⟨h1, h2⟩ := hcon
  have hw' : ε ≤ |testAvg mat tr σ φ K ψ n Ws - limVal mat tr σ φ K ψ| := hw
  have e1 := abs_sub_le (testAvg mat tr σ φ K ψ n Ws) (testAvg mat tr σ gδ K ψ n Ws) (limVal mat tr σ φ K ψ)
  have e2 := abs_sub_le (testAvg mat tr σ gδ K ψ n Ws) (limVal mat tr σ gδ K ψ) (limVal mat tr σ φ K ψ)
  have e3 := abs_sub_comm (testAvg mat tr σ φ K ψ n Ws) (testAvg mat tr σ gδ K ψ n Ws)
  have e4 := abs_sub_comm (limVal mat tr σ gδ K ψ) (limVal mat tr σ φ K ψ)
  rw [abs_sub_comm (limVal mat tr σ φ K ψ)] at hlim
  linarith

end TensorEngine.Programs.Univ
