-- owner: S-G9
import TensorEngine.Proofs.VardimRate.BetaStar.Main
import TensorEngine.Proofs.VardimRate.StretchedWitness
import TensorEngine.Proofs.ProgramsModes.ClassRows

open MeasureTheory Filter
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.VardimReal.BetaStar

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C]

/-- All couplings of the finite-width laws, for the paper's moving deviation. -/
def AllCouplings (P : Program C) (n : ℕ → C → ℕ) : Prop :=
  ∀ {Ω : Type} [MeasurableSpace Ω] (μ : Measure Ω) (W : ∀ m, Ω → WIdx P.spec (n m) → ℝ),
    (∀ m, Measurable (W m)) → (∀ m, μ.map (W m) = law P.spec (n m)) →
    ∀ᵐ ω ∂μ, Tendsto (fun m => P.deviation (n m) (W m ω)) atTop (𝓝 0)

/-- Specialize the existing ratio-summation machinery to an eventual balanced-box bound. -/
theorem box_tail_summable {β : ℝ} (hβ : 0 < β) {ρ : C → ℝ} (hρ : ∀ c, 0 < ρ c)
    (n : ℕ → C → ℕ) {w : ℕ → ℝ}
    (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / w m) atTop (𝓝 (ρ c)))
    (hw : ∀ a > (0 : ℝ), Summable fun m => Real.exp (-(a * w m ^ β)))
    (bad : (C → ℕ) → ℝ≥0∞) (hf : ∀ k, bad k ≠ ∞)
    (hb : ∀ R ≥ (1 : ℝ), ∃ K > (0 : ℝ), ∃ a > (0 : ℝ), ∃ N : ℕ, ∀ k,
      Balanced k R (minDim k) → N ≤ minDim k →
      bad k ≤ ENNReal.ofReal (K * Real.exp (-(a * (minDim k : ℝ) ^ β)))) :
    (∑' m, bad (n m)) ≠ ∞ := by
  sorry

/-- Finite-width PL execution and the centered readout are measurable. -/
theorem deviation_measurable (P : Program C) {p q : ℕ} (hp : P.Valid p q) (n : C → ℕ) :
    Measurable (P.deviation n) := by
  obtain ⟨L, hL⟩ := hp.regularity
  obtain ⟨Lψ, _, hψ⟩ := hp.test_regularity
  exact (ProgramsModes.continuous_classAverage P.testClass
    (fun _ h => hL.continuous_input h) (fun _ h => hL.continuous_moment h) n
      hψ.continuous).measurable.sub measurable_const

/-- Normalize a local lower bound to the unit-prefactor interface of the existing converse. -/
theorem normalize_lower (P : Program C) {ε β a : ℝ} (n : ℕ → C → ℕ)
    (h : LocalLower P β a ε) (hf : (∑' m, P.tail ε (n m)) ≠ ∞) :
    ∃ (bad : (C → ℕ) → ℝ≥0∞) (N : ℕ), (∑' m, bad (n m)) ≠ ∞ ∧
      ∀ k, (∀ c, 0 < k c) → N ≤ k P.testClass →
        ENNReal.ofReal (Real.exp (-(a * (k P.testClass : ℝ) ^ β))) ≤ bad k := by
  sorry

/-- P445b T3; the equivalence is for the moving deviation, using the existing product-coupling criterion. -/
theorem vardim_beta_star_stretched_iff (D p q out : ℕ) (hD : 1 ≤ D) (hout : OutputLabel p q out)
    {ρ : C → ℝ} (hρ : ∀ c, 0 < ρ c) (n : ℕ → C → ℕ) {w : ℕ → ℝ}
    (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / w m) atTop (𝓝 (ρ c))) :
    (∀ a > (0 : ℝ), Summable fun m => Real.exp (-(a * w m ^ exponent D p out))) ↔
      ∀ P : Program C, P.Valid p q → P.depth = D → P.outDegree p q = out → AllCouplings P n := by
  let β := exponent D p out
  have hb : 0 < β := exponent_pos D p out
  constructor
  · intro hw P hp hPD hPO Ω _ μ W hW hlaw
    refine ProgramsAS.ae_tendsto_of_summable (X := fun m => P.deviation (n m)) ?_ μ W hW hlaw
    intro ε hε
    let e := min ε 1
    have he : 0 < e := lt_min hε zero_lt_one
    have hsum := box_tail_summable hb hρ n hn hw (P.tail e)
      (fun k => measure_ne_top (law P.spec k) _) (fun R hR => by
        have hdepth : 1 ≤ P.depth := by rw [hPD]; exact hD
        have hU := vardim_beta_star_rate P hp hdepth hR he (min_le_right _ _)
        simpa only [Upper, hPD, hPO, β] using hU)
    refine ne_top_of_le_ne_top hsum ?_
    apply ENNReal.tsum_le_tsum
    intro m
    simp only [sub_zero]
    exact measure_mono (fun _ hx => (min_le_left ε 1).trans hx)
  · intro hAS a ha
    let c := Classical.arbitrary C
    have hsum : ∀ (P : Program C), P.Valid p q → P.depth = D → P.outDegree p q = out →
        ∀ ε > (0 : ℝ), (∑' m, P.tail ε (n m)) ≠ ∞ := by
      intro P hp hd ho ε hε
      simpa only [Program.tail, sub_zero] using
        complete_of_ae_all_couplings (fun m => law P.spec (n m))
          (fun m => deviation_measurable P hp (n m)) (hAS P hp hd ho) ε hε
    obtain ⟨hv, hd, ho, hbd⟩ := bounded_witness c D p q out hD hout
    refine summable_exp_rpow_of_lower hρ n hn c hb ha hbd
      (hsum (linear c D (out != q)) hv hd ho 1 zero_lt_one) ?_
    intro a' ha'
    obtain ⟨P, hc, hp, hdepth, hout', ε, hε, _, hl⟩ := local_sharp c D p q out hD hout ha'
    simpa only [hc] using normalize_lower P n hl (hsum P hp hdepth hout' ε hε)

/-- A legal upper-bound program with a nonconstant linear test. -/
theorem rate_instance :
    let P := linear (C := Unit) () 1 false
    P.Valid 0 0 ∧ 1 ≤ P.depth ∧ P.test 0 ≠ P.test (fun _ => 1) := by
  obtain ⟨hv, hd, _⟩ := linear_valid () 1 0 0 0 le_rfl (Or.inl rfl)
  refine ⟨hv, ?_, ?_⟩
  · change 1 ≤ (linear (C := Unit) () 1 (0 != 0)).depth
    rw [hd]
  · change (0 : ℝ) ≠ 1
    norm_num

/-- A degree-one program and test inhabit the three-query class. -/
theorem three_instance :
    let P := linear (C := Unit) () 3 false
    P.Valid 1 1 ∧ P.depth = 3 ∧ P.outDegree 1 1 = 1 := by
  exact linear_valid () 3 1 1 1 (by decide) (Or.inl rfl)

/-- The variance witness is a legal sharpness candidate with nonzero test. -/
theorem sharp_instance :
    let P := varianceWitness (C := Unit) () 3 1 1 false
    P.Valid 1 0 ∧ P.depth = 3 ∧ P.outDegree 1 0 = 0 ∧ P.test 0 ≠ P.test (fun _ => 1) := by
  obtain ⟨hv, hd, ho⟩ := variance_valid () 3 1 0 0 (by decide) le_rfl (Or.inl rfl) 1
  refine ⟨hv, hd, ho, ?_⟩
  change min |(0 : ℝ)| 1 ≠ min |(1 : ℝ)| 1
  norm_num

/-- A concrete ratio-one schedule, using the same nonconstant linear test. -/
theorem schedule_instance :
    let P := linear (C := Unit) () 1 false
    P.Valid 0 0 ∧ P.depth = 1 ∧ P.outDegree 0 0 = 0 ∧
      Tendsto (fun m : ℕ => ((m+1 : ℕ) : ℝ) / (m+1 : ℝ)) atTop (𝓝 1) := by
  obtain ⟨hv, hd, ho⟩ := linear_valid () 1 0 0 0 le_rfl (Or.inl rfl)
  refine ⟨hv, hd, ho, ?_⟩
  have he : (fun m : ℕ => ((m+1 : ℕ) : ℝ) / (m+1 : ℝ)) = fun _ => 1 := by
    funext m
    push_cast
    exact div_self (by positivity)
  rw [he]
  exact tendsto_const_nhds

#print axioms vardim_beta_star_rate
#print axioms vardim_beta_star_sharp
#print axioms vardim_beta_star_three
#print axioms vardim_beta_star_stretched_iff

end TensorEngine.VardimReal.BetaStar
