import TensorEngine.Proofs.CLT.GramPositive
import TensorEngine.Proofs.NoRank.Initial.Master
import TensorEngine.Proofs.Programs.Rate.CvI

open MeasureTheory Matrix Filter Topology

noncomputable section

namespace TensorEngine.TPCor.TP2b

open Programs Programs.NoRank.Initial

variable {ι : ℕ → Type} [∀ n, Fintype (ι n)]

/-- An initialization observable computed by a Moment or averaged terminal test [T:1014-1027]. -/
structure MomentEncoding (Y : ∀ n, (ι n → ℝ) → ℝ) where
  matrices : ℕ
  seeds : ℕ
  horizon : ℕ
  prog : Program matrices seeds 0
  μ : Fin seeds → ℝ
  S : Matrix (Fin seeds) (Fin seeds) ℝ
  q : ∀ n, (ι n → ℝ) → Draw matrices seeds n
  sampling : GaussianDraws (fun n => stdG (ι n)) μ S q
  inputs : ∀ k < horizon, Joint (prog.input k)
  moments : ∀ k ≤ horizon, Joint (prog.ψ k) ∨ ParameterOnly (prog.ψ k)
  read : Readout 0 seeds horizon
  regular : read.Regular
  execution : ∀ n w, prog.eval read 0 (q n w) = Y n w

def CompleteLimit (Y : ∀ n, (ι n → ℝ) → ℝ) (c : ℝ) : Prop :=
  Rate.CvI Rate.SummableRate (fun n => stdG (ι n)) Y c

/-- TP2b [T:1014-1027] applied to an executed statistic through the existing rank-free IV Master Theorem. -/
theorem encoded_moment_limit {Y : ∀ n, (ι n → ℝ) → ℝ} (E : MomentEncoding Y) :
    CompleteLimit Y (E.prog.limit E.μ E.S E.read 0) := by
  have h := master_initial_complete E.prog E.μ E.S E.inputs E.moments (fun n => stdG (ι n)) E.q E.sampling
    (fun _ _ => 0) 0 (fun _ => measurable_const) (fun ε hε => by
      have h0 : ∀ v : Fin 0 → ℝ, ‖v‖ = 0 := fun v => by
        rw [Subsingleton.elim v 0]
        simp
      simp [Rate.SummableRate, h0, hε.not_ge]) E.read E.regular
  unfold CompleteLimit Rate.CvI
  simpa only [E.execution] using h

/-- A finite Gram of compiled statistics has a PSD deterministic kernel even when the limit is singular. -/
theorem encoded_gram_limit {b : ℕ} (Y : ∀ n, (ι n → ℝ) → Matrix (Fin b) (Fin b) ℝ)
    (hp : ∀ n w, (Y n w).PosSemidef)
    (he : ∀ a a', Nonempty (MomentEncoding (fun n w => Y n w a a'))) :
    ∃ G : Matrix (Fin b) (Fin b) ℝ, G.PosSemidef ∧
      ∀ a a', CompleteLimit (fun n w => Y n w a a') (G a a') := by
  classical
  let E := fun a a' => Classical.choice (he a a')
  let G : Matrix (Fin b) (Fin b) ℝ := fun a a' =>
    (E a a').prog.limit (E a a').μ (E a a').S (E a a').read 0
  have h (a a') : CompleteLimit (fun n w => Y n w a a') (G a a') := encoded_moment_limit (E a a')
  exact ⟨G, CLT.posSemidef_of_cvp hp
    (fun a a' ε hε => Rate.rateIdeal_summableRate.null (h a a' ε hε)), h⟩

end TensorEngine.TPCor.TP2b
