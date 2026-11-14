/- TP3's conditional means (`eqn:condmeanconvergence`, docs/papers/tp3.md [X:11-32]) under any coupling of the widths:
   for every sub-σ-algebra B, E[avg | B] → E ψ(Z) in L¹ for pseudo-Lipschitz ψ (`cond_l1`: L¹ contraction of the
   conditional expectation and `master_lr`) and a.s. for bounded pseudo-Lipschitz ψ (`cond_ae`: conditional dominated
   convergence through the tail suprema D_n = sup_(m ≥ n) |avg_m − E ψ(Z)|, whose conditional means are null in the
   limit by Markov, from the a.s. theorem `netsor_general_master_as`). -/
import TensorEngine.Proofs.ProgramsModes.Mean
import TensorEngine.Proofs.ProgramsAS.Cor

open MeasureTheory ProbabilityTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.ProgramsModes

open Programs

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ} {φ : (k : ℕ) → (Fin k → ℝ) → ℝ} {K : ℕ}

lemma measurable_avgT (hφ : ∀ k, ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (φ k) L p) {ψ : (Fin K → ℝ) → ℝ}
    (hψ : Continuous ψ) (n : ℕ) : Measurable (avgT mat tr σ φ K ψ n) :=
  (Finset.measurable_sum _ fun i _ => hψ.measurable.comp ((measurable_pi_apply i).comp
    (measurable_gvarsT (mat := mat) (tr := tr) (σ := σ) (measurable_phi hφ) (n := n) K))).div_const _

variable {Ω : Type*} {B : MeasurableSpace Ω} [mΩ : MeasurableSpace Ω] {P : Measure Ω} {W : ∀ n, Ω → Idx M n → ℝ}

lemma isProbabilityMeasure_coupling (hW : ∀ n, Measurable (W n)) (hlaw : ∀ n, P.map (W n) = matsLaw M n) :
    IsProbabilityMeasure P :=
  haveI : IsProbabilityMeasure (P.map (W 0)) := hlaw 0 ▸ inferInstance
  Measure.isProbabilityMeasure_of_map (hW 0).aemeasurable

lemma integral_coupling (hW : ∀ n, Measurable (W n)) (hlaw : ∀ n, P.map (W n) = matsLaw M n) {n : ℕ}
    {F : (Idx M n → ℝ) → ℝ} (hF : Measurable F) : ∫ ω, F (W n ω) ∂P = ∫ Ws, F Ws ∂matsLaw M n := by
  rw [← hlaw n, integral_map (hW n).aemeasurable hF.aestronglyMeasurable]

lemma integrable_coupling (hW : ∀ n, Measurable (W n)) (hlaw : ∀ n, P.map (W n) = matsLaw M n) {n : ℕ}
    {F : (Idx M n → ℝ) → ℝ} (hF : Measurable F) (h : Integrable F (matsLaw M n)) :
    Integrable (fun ω => F (W n ω)) P := by
  rw [← hlaw n] at h
  exact (integrable_map_measure hF.aestronglyMeasurable (hW n).aemeasurable).1 h

/-- **Conditional means in L¹.** -/
theorem cond_l1 (hφ : ∀ k, ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (φ k) L p) {ψ : (Fin K → ℝ) → ℝ}
    {Lψ : ℝ} {pψ : ℕ} (hψ : Limits.PseudoLipschitz ψ Lψ pψ) (hW : ∀ n, Measurable (W n))
    (hlaw : ∀ n, P.map (W n) = matsLaw M n) (hB : B ≤ mΩ) :
    Tendsto (fun n => ∫ ω, |condExp B P (fun ω => avgT mat tr σ φ K ψ n (W n ω)) ω - limT mat tr σ φ K ψ| ∂P)
      atTop (𝓝 0) := by
  have := isProbabilityMeasure_coupling hW hlaw
  set c := limT mat tr σ φ K ψ
  have h1 := (master_lr (mat := mat) (tr := tr) (σ := σ) hφ hψ).2 1 le_rfl
  simp only [pow_one] at h1
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds h1.2
    (Eventually.of_forall fun n => integral_nonneg fun ω => abs_nonneg _) (h1.1.mono fun n hn => ?_)
  have hm := measurable_avgT (mat := mat) (tr := tr) (σ := σ) hφ hψ.continuous n
  have hX : Integrable (fun ω => avgT mat tr σ φ K ψ n (W n ω) - c) P :=
    integrable_coupling hW hlaw (hm.sub measurable_const)
      ((integrable_norm_iff (hm.sub measurable_const).aestronglyMeasurable).1 hn)
  have hXc : Integrable (fun ω => avgT mat tr σ φ K ψ n (W n ω)) P := by
    refine (hX.add (integrable_const c)).congr (Eventually.of_forall fun ω => ?_)
    simp
  have hs := condExp_sub hXc (integrable_const c) B
  rw [condExp_const hB c] at hs
  calc ∫ ω, |condExp B P (fun ω => avgT mat tr σ φ K ψ n (W n ω)) ω - c| ∂P
      = ∫ ω, |condExp B P (fun ω => avgT mat tr σ φ K ψ n (W n ω) - c) ω| ∂P :=
        integral_congr_ae (hs.mono fun ω h => by
          change _ = |condExp B P ((fun ω => avgT mat tr σ φ K ψ n (W n ω)) - fun _ => c) ω|
          rw [h]
          rfl)
    _ ≤ ∫ ω, |avgT mat tr σ φ K ψ n (W n ω) - c| ∂P := integral_abs_condExp_le _
    _ = _ := integral_coupling hW hlaw ((hm.sub measurable_const).abs)

/-- **Conditional means a.s.** for bounded pseudo-Lipschitz ψ, one sub-σ-algebra B for all n (TP3 [X:24] takes a
   B_n per n; that form is not covered). -/
theorem cond_ae (hφ : ∀ k, ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (φ k) L p) {ψ : (Fin K → ℝ) → ℝ}
    {Lψ : ℝ} {pψ : ℕ} (hψ : Limits.PseudoLipschitz ψ Lψ pψ) {Cψ : ℝ} (hb : ∀ x, |ψ x| ≤ Cψ)
    (hW : ∀ n, Measurable (W n)) (hlaw : ∀ n, P.map (W n) = matsLaw M n) (hB : B ≤ mΩ) :
    ∀ᵐ ω ∂P, Tendsto (fun n => condExp B P (fun ω => avgT mat tr σ φ K ψ n (W n ω)) ω) atTop
      (𝓝 (limT mat tr σ φ K ψ)) := by
  have := isProbabilityMeasure_coupling hW hlaw
  set c := limT mat tr σ φ K ψ
  set X : ℕ → Ω → ℝ := fun n ω => avgT mat tr σ φ K ψ n (W n ω) with hXdef
  have hmX : ∀ n, Measurable (X n) := fun n => (measurable_avgT hφ hψ.continuous n).comp (hW n)
  have hXb : ∀ n ω, |X n ω| ≤ Cψ := by
    intro n ω
    simp only [hXdef, avgT]
    rcases Nat.eq_zero_or_pos n with rfl | hn
    · simpa using (abs_nonneg _).trans (hb 0)
    · rw [abs_div, Nat.abs_cast, div_le_iff₀ (Nat.cast_pos.2 hn)]
      calc |∑ i, ψ (gvarsT mat tr σ φ n K (W n ω) i)| ≤ ∑ i, |ψ (gvarsT mat tr σ φ n K (W n ω) i)| :=
            abs_sum_le_sum_abs _ _
        _ ≤ ∑ _i : Fin n, Cψ := sum_le_sum fun i _ => hb _
        _ = Cψ * n := by simp [mul_comm]
  set C0 := Cψ + |c|
  set Y : ℕ → Ω → ℝ := fun n ω => |X n ω - c|
  have hYb : ∀ n ω, Y n ω ≤ C0 := fun n ω => (abs_sub _ _).trans (by linarith [hXb n ω])
  set D : ℕ → Ω → ℝ := fun n ω => ⨆ j : ℕ, Y (n + j) ω
  have hbdd : ∀ n ω, BddAbove (Set.range fun j => Y (n + j) ω) :=
    fun n ω => ⟨C0, by rintro _ ⟨j, rfl⟩; exact hYb _ _⟩
  have hYD : ∀ n m, n ≤ m → ∀ ω, Y m ω ≤ D n ω := fun n m h ω => by
    have := le_ciSup (hbdd n ω) (m - n)
    rwa [Nat.add_sub_cancel' h] at this
  have hD0 : ∀ n ω, 0 ≤ D n ω := fun n ω => (abs_nonneg _).trans (hYD n n le_rfl ω)
  have hDb : ∀ n ω, D n ω ≤ C0 := fun n ω => ciSup_le fun j => hYb _ _
  have hmD : ∀ n, Measurable (D n) := fun n => Measurable.iSup fun j => ((hmX (n + j)).sub measurable_const).abs
  have hXi : ∀ m, Integrable (X m) P := fun m => (integrable_const Cψ).mono' (hmX m).aestronglyMeasurable
    (Eventually.of_forall fun ω => by rw [Real.norm_eq_abs]; exact hXb m ω)
  have hDi : ∀ n, Integrable (D n) P := fun n => (integrable_const C0).mono' (hmD n).aestronglyMeasurable
    (Eventually.of_forall fun ω => by rw [Real.norm_eq_abs, abs_of_nonneg (hD0 n ω)]; exact hDb n ω)
  -- the tail suprema vanish a.s. and in mean
  obtain ⟨-, has⟩ := ProgramsAS.netsor_general_master_as mat tr σ φ hφ K ψ Lψ pψ hψ
  have hXas : ∀ᵐ ω ∂P, Tendsto (fun n => X n ω) atTop (𝓝 c) := has P W hW hlaw
  have hDlim : ∀ᵐ ω ∂P, Tendsto (fun n => D n ω) atTop (𝓝 0) := by
    filter_upwards [hXas] with ω hω
    rw [Metric.tendsto_atTop] at hω ⊢
    intro ε hε
    obtain ⟨N, hN⟩ := hω (ε / 2) (half_pos hε)
    refine ⟨N, fun n hn => ?_⟩
    rw [Real.dist_eq, sub_zero, abs_of_nonneg (hD0 n ω)]
    refine lt_of_le_of_lt (ciSup_le fun j => ?_) (half_lt_self hε)
    have := hN (n + j) (by omega)
    rw [Real.dist_eq] at this
    exact this.le
  have hint : Tendsto (fun n => ∫ ω, D n ω ∂P) atTop (𝓝 0) := by
    have := tendsto_integral_of_dominated_convergence (fun _ => C0) (fun n => (hmD n).aestronglyMeasurable)
      (integrable_const C0) (fun n => Eventually.of_forall fun ω => by
        rw [Real.norm_eq_abs, abs_of_nonneg (hD0 n ω)]; exact hDb n ω) hDlim
    simpa using this
  -- their conditional means dominate and vanish a.s.
  set E : ℕ → Ω → ℝ := fun n => condExp B P (D n)
  have bound : ∀ n m, n ≤ m → ∀ᵐ ω ∂P, |condExp B P (X m) ω - c| ≤ E n ω := by
    intro n m h
    set f : Ω → ℝ := fun ω => X m ω - c
    have hfi : Integrable f P := (hXi m).sub (integrable_const c)
    have hs := condExp_sub (hXi m) (integrable_const c) B
    rw [condExp_const hB c] at hs
    have habs := abs_condExp_ae_le_condExp_abs (μ := P) (m := B) f
    have hmono := condExp_mono (m := B) hfi.abs (hDi n) (Eventually.of_forall fun ω => hYD n m h ω)
    filter_upwards [hs, habs, hmono] with ω h1 h2 h3
    calc |condExp B P (X m) ω - c| = |condExp B P f ω| := by
          change _ = |condExp B P (X m - fun _ => c) ω|
          rw [h1]
          rfl
      _ ≤ condExp B P |f| ω := h2
      _ ≤ E n ω := h3
  have hnull : ∀ k : ℕ, P {ω | ∀ n, 1 / ((k : ℝ) + 1) ≤ E n ω} = 0 := by
    intro k
    have hle : ∀ n, P.real {ω | ∀ n, 1 / ((k : ℝ) + 1) ≤ E n ω} ≤ ((k : ℝ) + 1) * ∫ ω, D n ω ∂P := by
      intro n
      have hm := mul_meas_ge_le_integral_of_nonneg (μ := P) (f := E n) (condExp_nonneg (m := B) (μ := P)
        (Eventually.of_forall (hD0 n))) integrable_condExp (1 / ((k : ℝ) + 1))
      rw [integral_condExp hB] at hm
      have hsub : P.real {ω | ∀ n, 1 / ((k : ℝ) + 1) ≤ E n ω} ≤ P.real {ω | 1 / ((k : ℝ) + 1) ≤ E n ω} :=
        measureReal_mono fun ω h => h n
      calc _ ≤ P.real {ω | 1 / ((k : ℝ) + 1) ≤ E n ω} := hsub
        _ = ((k : ℝ) + 1) * (1 / ((k : ℝ) + 1) * P.real {ω | 1 / ((k : ℝ) + 1) ≤ E n ω}) := by field_simp
        _ ≤ _ := mul_le_mul_of_nonneg_left hm (by positivity)
    have h0 := ge_of_tendsto' (by simpa using hint.const_mul ((k : ℝ) + 1)) hle
    exact (measureReal_eq_zero_iff).1 (le_antisymm h0 measureReal_nonneg)
  have hbd : ∀ᵐ ω ∂P, ∀ n m, n ≤ m → |condExp B P (X m) ω - c| ≤ E n ω := by
    refine ae_all_iff.2 fun n => ae_all_iff.2 fun m => ?_
    by_cases h : n ≤ m
    · filter_upwards [bound n m h] with ω hω using fun _ => hω
    · exact Eventually.of_forall fun ω h' => absurd h' h
  have hnot : ∀ᵐ ω ∂P, ∀ k : ℕ, ¬ ∀ n, 1 / ((k : ℝ) + 1) ≤ E n ω :=
    ae_all_iff.2 fun k => measure_eq_zero_iff_ae_notMem.1 (hnull k)
  filter_upwards [hbd, hnot] with ω h1 h2
  rw [Metric.tendsto_atTop]
  intro ε hε
  obtain ⟨k, hk⟩ := exists_nat_one_div_lt hε
  obtain ⟨n, hn⟩ := not_forall.1 (h2 k)
  refine ⟨n, fun m hm => ?_⟩
  rw [Real.dist_eq]
  exact (h1 n m hm).trans_lt ((not_le.1 hn).trans hk)

end TensorEngine.ProgramsModes
