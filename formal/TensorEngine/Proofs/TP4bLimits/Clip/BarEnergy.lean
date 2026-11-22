import TensorEngine.Proofs.TP4bLimits.Clip.Maximal

open MeasureTheory
open scoped BigOperators

noncomputable section
namespace TensorEngine.TP4bLimits.Clip

open NT
variable {H d B T : ℕ}

/-- Characterize a joint row ket by all PL readings of the supplied execution [defn:ket]. -/
def RowKet (rows : (n : ℕ) → Draw H d n → Fin n → SiteValues T B)
    (m : Measure (SiteValues T B)) : Prop :=
  IsProbabilityMeasure m ∧ ∀ F : SiteValues T B → ℝ, SitePL F → ∃ A : Readout H d,
    (∀ n, 0 < n → ∀ z : Draw H d n, A.eval z = (∑ i, F (rows n z i)) / n) ∧
      A.ket = ∫ v, F v ∂m

def trainedRow (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B) (ρ : ℝ)
    (γ : Gains H) (l : Fin (H+1)) (back : Bool) (n : ℕ)
    (z : Draw H d n) (j : Fin n) (i : Site T B) : ℝ :=
  let W := trained (AbcdParam.mup (H+1)) φ ξ R (1-ρ)
    (fun _ s _ _ k => (γ s k)⁻¹) i.1.val z
  if back then (n : ℝ) * sensitivity φ ξ W l.val i.2 j
  else φ (preact φ ξ W l.val i.2 j)

/-- A joint history at each neuron uses one draw across all steps [eqn:muP_op_update_wd]. -/
theorem trained_row_kets (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B)
    (hs : Smooth φ R) (ρ : ℝ) (γ : Gains H) (T : ℕ) :
    ∃ m : Fin (H+1) → Bool → Measure (SiteValues T B), ∀ l back,
      RowKet (trainedRow φ ξ R ρ γ l back) (m l back) := by
  sorry

/-- Input coordinates are counted; hidden gradient and activation histories use independent copies. -/
def barLaw (m : Fin (H+1) → Bool → Measure (SiteValues T B)) (ξ : Fin B → Fin d → ℝ)
    (l : Layer H) : Measure (SiteValues T B) :=
  if h₀ : l.val = 0 then
    ∑ j : Fin d, (m 0 true).map (fun g i => g i * ξ i.2 j)
  else if h : l.val ≤ H then
    let g := m ⟨l.val, by omega⟩ true
    let x := m ⟨l.val-1, by omega⟩ false
    (g.prod x).map (fun z i => z.1 i * z.2 i)
  else m (Fin.last H) false

/-- Def 2.10.7 normalizes the actual history-dependent bar by its population energy [eqn:muP_op_update_gclip]. -/
theorem mu_bar_energy (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B)
    (hs : Smooth φ R) (ρ : ℝ) (γ : Gains H) (t : ℕ) (l : Layer H)
    (A : KetTable H d B) (hA : Represents A φ ξ R ρ)
    (m : Fin (H+1) → Bool → Measure (SiteValues t B))
    (hm : ∀ k b, RowKet (trainedRow φ ξ R ρ γ k b) (m k b)) :
    let χ := fun s : Fin (t+1) => R.error s.val (fun a => (A γ s.val (.logit a)).ket)
    (A γ t (.updateEnergy l)).ket =
      ∫ v, response R.Q l t χ v ^ 2 ∂barLaw m ξ l := by
  sorry

end TensorEngine.TP4bLimits.Clip
