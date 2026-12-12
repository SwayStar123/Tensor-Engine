import TensorEngine.Proofs.VardimRate.BetaStar.Main
import TensorEngine.Proofs.VardimRate.BetaStar.ScheduleBounds

open MeasureTheory Filter
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.VardimReal.BetaStar

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C]

/-- Almost-sure convergence to the moving center under every coupling of the finite-width laws. -/
def AllCouplings (P : Program C) (n : ℕ → C → ℕ) : Prop :=
  ∀ {Ω : Type} [MeasurableSpace Ω] (μ : Measure Ω) (W : ∀ m, Ω → WIdx P.spec (n m) → ℝ),
    (∀ m, Measurable (W m)) → (∀ m, μ.map (W m) = law P.spec (n m)) →
    ∀ᵐ ω ∂μ, Tendsto (fun m => P.deviation (n m) (W m ω)) atTop (𝓝 0)

/-- Exact summability criterion for almost-sure convergence of the moving deviation under every coupling. -/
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
    have hsum := box_tail_summable hb hρ n hn hw (P.tail ε)
      (fun k => measure_ne_top (law P.spec k) _) (fun R hR => by
        have hdepth : 1 ≤ P.depth := hPD.symm ▸ hD
        simpa only [Upper, hPD, hPO, β] using vardim_beta_star_rate P hp hdepth hR hε)
    simpa only [Program.tail, sub_zero] using hsum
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

#print axioms vardim_beta_star_rate
#print axioms vardim_beta_star_sharp
#print axioms vardim_beta_star_three
#print axioms vardim_beta_star_stretched_iff

end TensorEngine.VardimReal.BetaStar
