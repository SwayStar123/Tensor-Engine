/- Tests of a prefix: the classes they read, polynomial growth, and the empirical tracking error. -/
import TensorEngine.Proofs.DyckTracking.High

open MeasureTheory ProbabilityTheory Finset Filter Real
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k t : ℕ} {R : WithTop ℝ} {U : Usage C M L}

variable {I : Type} {v : I → ℕ} {a : C} {p : ℕ} {A : ℝ} {w : ℕ → ℝ} {f : Row k → ℝ}

def Reads (U : Usage C M L) (a : C) (f : Row k → ℝ) :=
  ∀ u v, (∀ j : Fin k, U.skeleton.outputClass j = a → u j = v j) → f u = f v

omit [Fintype C] [Nonempty C] in
lemma Reads.mask (hf : Reads U a f) (u) : f (U.skeleton.mask a u) = f u :=
  hf _ _ fun j hj => by simp [VarDim.Program.mask, hj]

omit [DecidableEq C] [Fintype C] [Nonempty C] in
lemma Reads.kernel {f : Row (k+1) → ℝ} {m : Row k → ℝ} (hf : Reads U a f) (hm : Reads U a m) (s) :
    Reads U a (kernel m s f) := by
  intro u v huv
  unfold DyckTracking.kernel
  rw [hm u v huv]
  refine integral_congr_ae (ae_of_all _ fun z => hf _ _ fun j => ?_)
  cases j using Fin.lastCases with
  | last => simp [append]
  | cast j => simpa [append] using huv j

omit [Fintype C] [Nonempty C] in
lemma gate_reads (U : Usage C M L) (k) (θ : Row L) : Reads U (U.skeleton.inputClass k) fun u => gate U k u θ := by
  intro u v huv
  have he : U.skeleton.mask (U.skeleton.inputClass k) u = U.skeleton.mask (U.skeleton.inputClass k) v := by
    funext j
    simp only [VarDim.Program.mask]
    split_ifs with hj
    exacts [huv j hj,rfl]
  unfold gate VarDim.Program.gate
  simp only
  rw [he]

structure Test (U : Usage C M L) (a : C) (A : ℝ) (p : ℕ) (f : Row k → ℝ) : Prop where
  reads : Reads U a f
  meas : Measurable f
  growth : ∀ u, |f u| ≤ A * (1 + ‖u‖)^p

def tag (t : ℕ) (f : Row k → ℝ) := fun u => eg u t * f u

def follows (x : Sample U K R k) (a : C) (f : Row k → ℝ) := emp x a f - pop x.i f

def energy (U : Usage C M L) (a : C) (p : ℕ) (u : Row k) := (1 + ‖U.skeleton.mask a u‖)^p

end TensorEngine.DyckTracking
