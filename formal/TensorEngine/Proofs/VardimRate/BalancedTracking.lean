import TensorEngine.Proofs.ProgramsAS.Coupling
import TensorEngine.Proofs.VardimRate.BalancedBias
import TensorEngine.Proofs.VardimRate.BalancedConcentration

open Filter MeasureTheory Topology

noncomputable section

namespace TensorEngine.VardimRate

open VardimReal

variable {C : Type} [Fintype C] [Nonempty C]

/-- Taking a minimizing class converts the pairwise balance condition into the evaluator's box. -/
theorem balanced_at_profileMinimum {n : C → ℕ} {R : ℝ} (hR : 1 ≤ R)
    (hN : 1 ≤ profileMinimum n) (hbox : ∀ c c', (n c : ℝ) ≤ R * n c') :
    Balanced n R (profileMinimum n) := by
  obtain ⟨b, _, hb⟩ := Finset.exists_mem_eq_inf' Finset.univ_nonempty n
  change profileMinimum n = n b at hb
  refine ⟨by exact_mod_cast hN, hR, fun c => ?_, fun c => ?_⟩
  · exact_mod_cast (Finset.inf'_le n (Finset.mem_univ c) : profileMinimum n ≤ n c)
  · rw [hb]
    exact hbox c b

/-- Summable inverse powers pay for all bad events, including visits below a non-explicit onset. -/
theorem tsum_ne_top_of_width_rate {N : ℕ → ℕ} (hN : ∀ m, 0 < N m) {s : ℕ}
    (hs : Summable fun m => (N m : ℝ) ^ (-(s : ℤ))) {b : ℕ → ENNReal} (hb : ∀ m, b m ≤ 1)
    {K : ℝ} (hK : 0 ≤ K) {N₀ : ℕ}
    (hrate : ∀ m, N₀ ≤ N m → b m ≤ ENNReal.ofReal (K * (N m : ℝ) ^ (-(s : ℤ)))) :
    ∑' m, b m ≠ ⊤ := by
  sorry

end TensorEngine.VardimRate

namespace TensorEngine.VardimReal

open VardimRate

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (S : Spec C)
    {T p pψ : ℕ} {L Lψ R : ℝ} {ψ : (Fin T → ℝ) → ℝ}

/-- P72 Theorem 1(1) with R1 tracks the TP3 [A:356-364] real-ratio law uniformly on each balanced box. -/
theorem vardim_balanced_rate (P : PLProgram S T L p) (hψ : Limits.PseudoLipschitz ψ Lψ pψ)
    (hR : 1 ≤ R) (c : C) {ε : ℝ} (hε : 0 < ε) (s : ℕ) :
    ∃ K : ℝ, 0 ≤ K ∧ ∃ N₀ : ℕ, 1 ≤ N₀ ∧ ∀ n : C → ℕ,
      (∀ a b, (n a : ℝ) ≤ R * n b) → N₀ ≤ profileMinimum n →
      law S n {W | ε ≤ |executedAverage S n c ψ W - S.realLimit (minimumRatios n) c ψ|} ≤
        ENNReal.ofReal (K * (profileMinimum n : ℝ) ^ (-(s : ℤ))) := by
  obtain ⟨K, hK, htail⟩ := balanced_centered_rate S P hψ hR c (half_pos hε) s
  obtain ⟨N₁, hbias⟩ := balanced_mean_bias S P hψ hR c (half_pos hε)
  refine ⟨K, hK, max 1 N₁, le_max_left _ _, fun n hpair hn => ?_⟩
  have hbox := balanced_at_profileMinimum hR ((le_max_left _ _).trans hn) hpair
  have hb := hbias n hbox ((le_max_right _ _).trans hn)
  refine (measure_mono ?_).trans (htail n (profileMinimum n) hbox)
  intro W hW
  let m := ∫ W', executedAverage S n c ψ W' ∂law S n
  change ε ≤ |executedAverage S n c ψ W - S.realLimit (minimumRatios n) c ψ| at hW
  change ε / 2 ≤ |executedAverage S n c ψ W - m|
  change |m - S.realLimit (minimumRatios n) c ψ| < ε / 2 at hb
  linarith [abs_sub_le (executedAverage S n c ψ W) m (S.realLimit (minimumRatios n) c ψ)]

/-- P72 Theorem 1(3) gives complete convergence to the moving TP3 [A:356-364] law on summable schedules. -/
theorem vardim_balanced_complete (P : PLProgram S T L p) (hψ : Limits.PseudoLipschitz ψ Lψ pψ)
    (hR : 1 ≤ R) (c : C) (n : ℕ → C → ℕ) (hN : ∀ m, 0 < profileMinimum (n m))
    (hbox : ∀ m a b, (n m a : ℝ) ≤ R * n m b) {s : ℕ}
    (hs : Summable fun m => (profileMinimum (n m) : ℝ) ^ (-(s : ℤ))) {ε : ℝ} (hε : 0 < ε) :
    (∑' m, law S (n m)
      {W | ε ≤ |executedAverage S (n m) c ψ W - S.realLimit (minimumRatios (n m)) c ψ|}) ≠ ⊤ := by
  obtain ⟨K, hK, N₀, _, htail⟩ := vardim_balanced_rate S P hψ hR c hε s
  exact tsum_ne_top_of_width_rate hN hs (fun _ => prob_le_one) hK
    (fun m hm => htail (n m) (hbox m) hm)

/-- P72 Theorem 1(3) and Proposition 17 give a.s. tracking of TP3 [A:356-364] under every coupling. -/
theorem vardim_balanced_as_of_summable (P : PLProgram S T L p) (hψ : Limits.PseudoLipschitz ψ Lψ pψ)
    (hR : 1 ≤ R) (c : C) (n : ℕ → C → ℕ) (hN : ∀ m, 0 < profileMinimum (n m))
    (hbox : ∀ m a b, (n m a : ℝ) ≤ R * n m b) {s : ℕ}
    (hs : Summable fun m => (profileMinimum (n m) : ℝ) ^ (-(s : ℤ)))
    {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) (W : ∀ m, Ω → WIdx S (n m) → ℝ)
    (hW : ∀ m, Measurable (W m)) (hlaw : ∀ m, μ.map (W m) = law S (n m)) :
    ∀ᵐ ω ∂μ, Tendsto (fun m => executedAverage S (n m) c ψ (W m ω) -
      S.realLimit (minimumRatios (n m)) c ψ) atTop (𝓝 0) := by
  refine ProgramsAS.ae_tendsto_of_summable (μ := fun m => law S (n m))
    (X := fun m w => executedAverage S (n m) c ψ w - S.realLimit (minimumRatios (n m)) c ψ)
    (c := 0) ?_ μ W hW hlaw
  intro ε hε
  simpa only [sub_zero] using vardim_balanced_complete S P hψ hR c n hN hbox hs hε

#print axioms vardim_balanced_rate
#print axioms vardim_balanced_complete
#print axioms vardim_balanced_as_of_summable

end TensorEngine.VardimReal
