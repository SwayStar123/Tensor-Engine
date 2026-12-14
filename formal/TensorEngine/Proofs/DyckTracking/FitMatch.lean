/- A cube parameter that reproduces the fitted shift and scale of every prefix of a sample makes the chain of
   kernel steps fit the sample (the hypothesis `Fits` of the telescoping lemma). -/
import TensorEngine.Proofs.DyckTracking.FitStep
import TensorEngine.Proofs.DyckTracking.Telescope

open MeasureTheory

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K p : ℕ} {R : ℝ} {U : Usage C M}

/-- The cube parameter `z` gives every step the empirical slope and scale of the sample's prefix. -/
def Matches (tt : ℕ → ℕ) (Mn : ∀ k : ℕ, PosProfile C → Row k → Jet p) (Sd : ℕ → PosProfile C → Jet p)
    (z : Param p) : ∀ {k}, Sample U K R k → Prop
  | 0, _ => True
  | k+1, x => (∀ u, Mn k x.i.val u (base p) z = slopeHat x.prev (tt k) * feature U k (tt k) u) ∧
      Sd k x.i.val (base p) z = scaleHat x.prev ∧ Matches tt Mn Sd z x.prev

/-- The chain of kernel steps at a matching parameter is the empirical fitted kernel of every prefix. -/
theorem fits_of_chain {tt : ℕ → ℕ} {Mn : ∀ k : ℕ, PosProfile C → Row k → Jet p} {Sd : ℕ → PosProfile C → Jet p}
    {z : Param p} {G : ∀ j, Row j → Jet p} :
    ∀ {k} (x : Sample U K R k), (∀ j < k, ∀ u, G j u (base p) z =
      kernel (fun y => Mn j x.i.val y (base p) z) (Sd j x.i.val (base p) z) (fun w => G (j+1) w (base p) z) u) →
      Matches tt Mn Sd z x → Fits tt (fun j u => G j u (base p) z) x
  | 0, _, _, _ => trivial
  | k+1, x, hrel, hm => by
    refine ⟨funext fun u => ?_, fits_of_chain x.prev (fun j hj => hrel j (hj.trans (Nat.lt_succ_self k))) hm.2.2⟩
    beta_reduce
    rw [hrel k (Nat.lt_succ_self k) u]
    simp only [smoothed, kernel, ← hm.1, ← hm.2.1]

end TensorEngine.DyckTracking
