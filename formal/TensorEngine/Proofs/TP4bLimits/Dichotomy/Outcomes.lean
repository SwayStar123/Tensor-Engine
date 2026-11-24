import TensorEngine.Proofs.TP4bLimits.Dichotomy.Regimes

open MeasureTheory ProbabilityTheory Filter Topology
open scoped BigOperators ENNReal

noncomputable section
namespace TensorEngine.TP4bLimits

open Programs.OuterAS

variable {H d B : ℕ}

namespace Experiment

variable (E : Experiment H d B) (p : AbcdParam (H+1))

def featureSize (post : Bool) (S : Schedule B) (t : ℕ) (l : Fin (H+1)) : Observable H d :=
  fun _ z => E.featureEnergy post l (E.weights p S t z)

def Nontrivial : Prop :=
  ∃ S t, ¬ Vanishes (fun _ z => ‖E.f p S t z - E.f p S 0 z‖)

def Learns (post kernel : Bool) (l : Fin (H+1)) : Prop :=
  ∃ S t, Lower (E.movement p post kernel S t l)

/-- Memoryless Q sees only the current error, with a common operator across times for stationary Q. -/
def RespectsMemory (Q : Optimizer H) (K : (t : ℕ) → (Fin (t+1) → Rows B) → Rows B) : Prop :=
  (∀ q : Layer H → ℕ → ℝ → ℝ, (∀ l t (g : Rows (t+1)), Q l t g = q l t (g (Fin.last t))) →
    ∀ t χ, K t χ = K t (fun _ => χ (Fin.last t))) ∧
  (∀ q : ℝ → ℝ, (∀ l t (g : Rows (t+1)), Q l t g = q (g (Fin.last t))) →
    ∀ t χ, K t χ = K 0 (fun _ => χ (Fin.last t)))

def OperatorRegime : Prop :=
  ∃ K : (t : ℕ) → (Fin (t+1) → Rows B) → Rows B, RespectsMemory E.Q K ∧ ∀ (S : Schedule B) (t : ℕ),
    Vanishes (fun _ z => ‖E.f p S (t+1) z - E.f p S t z +
      S.η • K t (fun u => S.error u.val (E.f p S u.val z))‖)

/-- In the operator regime a single probe's first-step logit limit is linear in the rate. -/
theorem operator_first_step_linear (hop : E.OperatorRegime p) (a : Fin B) {F : ℝ → ℝ}
    (hF : ∀ η : ℝ, 0 < η → Vanishes (fun _ z =>
      E.f p (singleProbe a η) 1 z a - E.f p (singleProbe a η) 0 z a - F η)) :
    ∃ k : ℝ, ∀ η : ℝ, 0 < η → F η = η * k := by
  obtain ⟨K, _, hK⟩ := hop
  let χ : Fin 1 → Rows B := fun _ b => if b = a then -1 else 0
  refine ⟨-(K 0 χ a), fun η hη => ?_⟩
  have hFη := hF η hη
  have hKη : Vanishes (fun _ z =>
      ‖E.f p (singleProbe a η) 1 z - E.f p (singleProbe a η) 0 z + η • K 0 χ‖) :=
    hK (singleProbe a η) 0
  unfold Vanishes at hFη hKη
  apply of_ae_widthLaw (H := H) (d := d)
  filter_upwards [hFη, hKη] with z hzF hzK
  let D : ℕ → ℝ := fun n =>
    E.f p (singleProbe a η) 1 (z n) a - E.f p (singleProbe a η) 0 (z n) a
  have hv : Tendsto (fun n =>
      E.f p (singleProbe a η) 1 (z n) - E.f p (singleProbe a η) 0 (z n) + η • K 0 χ)
      atTop (𝓝 0) :=
    tendsto_zero_iff_norm_tendsto_zero.mpr hzK
  have hcoord : Tendsto (fun n => D n + η * K 0 χ a) atTop (𝓝 0) :=
    ((continuous_apply a).tendsto (0 : Rows B)).comp hv
  have hsum : Tendsto (fun n => (D n - F η) + (F η + η * K 0 χ a)) atTop
      (𝓝 (0 + (F η + η * K 0 χ a))) :=
    hzF.add tendsto_const_nhds
  rw [zero_add] at hsum
  have hshift : Tendsto (fun n => D n + η * K 0 χ a) atTop (𝓝 (F η + η * K 0 χ a)) :=
    hsum.congr fun n => by ring
  have hzero := tendsto_nhds_unique hshift hcoord
  calc
    F η = (F η + η * K 0 χ a) - η * K 0 χ a := by ring
    _ = η * -(K 0 χ a) := by simp only [hzero, zero_sub, mul_neg]

end Experiment
end TensorEngine.TP4bLimits
