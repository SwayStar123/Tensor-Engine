/- At the cube centre, the fitted chain is the population: its laws are the Convention II population laws. -/
import TensorEngine.Proofs.DyckTracking.ChainLaw
import TensorEngine.Proofs.DyckTracking.Population

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward

variable {ι C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M k p : ℕ} {U : Usage C M} {N : ι → PosProfile C}
  {ρ : ι → ℝ} {Mn : ∀ k : ℕ, ι → Row k → Jet p} {Sd : ℕ → ι → Jet p}

/-- A parameter giving every step the population mean and std makes the chain the population law. -/
theorem chainLaw_centre {z : Param p} (hpop : ∀ j < k, BoundedStep U N ρ j)
    (hmean : ∀ j < k, ∀ i u, Mn j i u (base p) z = meanAt U (N i) j u)
    (hstd : ∀ j < k, ∀ i, Sd j i (base p) z = √(pivot U (N i) j)) (i : ι) :
    chainLaw Mn Sd k i z = lawAt U (N i) k := by
  induction k with
  | zero =>
    rw [chainLaw]
    exact congrArg Measure.dirac (Subsingleton.elim _ _)
  | succ k ih =>
    have hlt (j : ℕ) (hj : j < k) : j < k + 1 := hj.trans (Nat.lt_succ_self k)
    obtain ⟨d, V, l, S, -, -, -, -, H⟩ := hpop k (Nat.lt_succ_self k)
    have e := H.next i 0 inside_zero
    simp only [popLaws, popMean, popStd] at e
    rw [chainLaw, ih (fun j hj => hpop j (hlt j hj)) (fun j hj => hmean j (hlt j hj))
      (fun j hj => hstd j (hlt j hj)), e]
    have hm : (fun u => Mn k i u (base p) z) = fun u => meanAt U (N i) k u := funext (hmean k (Nat.lt_succ_self k) i)
    rw [hm, hstd k (Nat.lt_succ_self k) i]

end TensorEngine.DyckTracking
