import TensorEngine.Proofs.VardimRate.BorelTails.JointRate
import TensorEngine.Proofs.VardimRate.BorelTails.Typical

open Filter MeasureTheory
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.Programs.Measurable

open VardimReal.BorelTails

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ}
    {φ : (k : ℕ) → (Fin k → ℝ) → ℝ} {θ : ℕ → ℝ} {A : Design mat tr σ φ θ}
    {β : ℝ} {k : ℕ}

/-- Stopped events with one two-scale estimate for all requested accuracies. -/
def JointEvent (A : Design mat tr σ φ θ) (β : ℝ) (k : ℕ)
    (P : ∀ z, ℝ → (Fin (A.N z) → Fin k → ℝ) → Prop) : Prop :=
  JointRate A β fun z t => Limits.weightLaw (A.N z) k {e | ¬ P z t e}

namespace JointEvent

variable {P Q : ∀ z, ℝ → (Fin (A.N z) → Fin k → ℝ) → Prop}

lemma mono (hp : JointEvent A β k P)
    (h : ∀ z t, 0 < t → t ≤ 1 → ∀ e, P z t e → Q z t e) : JointEvent A β k Q :=
  JointRate.mono hp <| Eventually.of_forall fun z t ht hu =>
    measure_mono fun e => mt (h z t ht hu e)

lemma and (hp : JointEvent A β k P) (hq : JointEvent A β k Q) :
    JointEvent A β k fun z t e => P z t e ∧ Q z t e := by
  refine (JointRate.add hp hq).mono <| Eventually.of_forall fun z t _ _ =>
    le_trans (measure_mono ?_) (measure_union_le _ _)
  exact fun _ h => not_and_or.mp h

lemma of_eventually (h : ∀ᶠ z in A.F, ∀ t, 0 < t → t ≤ 1 → ∀ e, P z t e) :
    JointEvent A β k P :=
  JointRate.zero.mono (h.mono fun z hz t ht hu => by simp [hz t ht hu])

lemma coarse {R : ∀ z, (Fin (A.N z) → Fin k → ℝ) → Prop}
    (hβ : 0 ≤ β) (h : Typical A (.power β) k R) :
    JointEvent A β k (fun z _ => R z) :=
  JointRate.of_fixed hβ h

end JointEvent

end TensorEngine.Programs.Measurable
