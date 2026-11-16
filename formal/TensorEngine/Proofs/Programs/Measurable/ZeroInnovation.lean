/- Exact zero relations and the zero-innovation branch (P76 §5.3; gap G5a).

   Restricted absolute continuity (5.2) of the rows on an event A makes every finite family of μ-null Borel
   relations hold at every row on A almost surely ((5.7), `relations_hold_on_event`), and pushes forward along a
   measurable map ((5.9), `restricted_ac_map`). When the input is a combination of earlier same-class inputs
   (x = X c_* at every row, as on A minus the relation-failure event when q_* = 0), the new resampled G-var is
   exactly Y c_* ((5.8), `resGen_zero_innovation`); `zero_innovation_exact_on_event` combines the two. -/
import TensorEngine.Proofs.Programs.Measurable.BasisEvent
import Mathlib.Probability.Moments.Basic

open Finset MeasureTheory

noncomputable section

namespace TensorEngine.Programs.Measurable

open TensorEngine.Programs

section Measure

variable {Ω α β ι κ : Type*} [MeasurableSpace Ω] [MeasurableSpace α] [MeasurableSpace β]
  {P : Measure Ω}

/-- Restricted absolute continuity (5.2): every ν-null Borel set is hit by no row on A, almost surely. -/
def RestrictedAC (P : Measure Ω) (ν : Measure α) (A : Set Ω) (u : ι → Ω → α) : Prop :=
  ∀ B, MeasurableSet B → ν B = 0 → ∀ i, P (A ∩ u i ⁻¹' B) = 0

/-- (5.7): finitely many Borel relations ρ_l = 0 holding ν-a.e. hold at every row on A, almost surely. -/
theorem relations_hold_on_event [Fintype ι] [Fintype κ] {ν : Measure α} {A : Set Ω} {u : ι → Ω → α}
    (hac : RestrictedAC P ν A u) {ρ : κ → α → ℝ} (hρm : ∀ l, Measurable (ρ l)) (hρ : ∀ l, ρ l =ᵐ[ν] 0) :
    P (A ∩ {ω | ∃ i l, ρ l (u i ω) ≠ 0}) = 0 := by
  have hset : A ∩ {ω | ∃ i l, ρ l (u i ω) ≠ 0} = ⋃ i, ⋃ l, A ∩ u i ⁻¹' {a | ρ l a ≠ 0} := by
    ext ω
    simp only [Set.mem_inter_iff, Set.mem_ofPred_eq, Set.mem_iUnion, Set.mem_preimage]
    exact ⟨fun ⟨hA, i, l, h⟩ => ⟨i, l, hA, h⟩, fun ⟨i, l, hA, h⟩ => ⟨hA, i, l, h⟩⟩
  rw [hset, measure_iUnion_null_iff]
  exact fun i => measure_iUnion_null_iff.2 fun l =>
    hac _ ((hρm l) (MeasurableSet.singleton 0).compl) (ae_iff.1 (hρ l)) i

/-- Restricted absolute continuity pushes forward: if the rows on A' ⊆ A are L of the rows on A, it holds for
    ν.map L. -/
theorem restricted_ac_map {ν : Measure α} {A A' : Set Ω} {u : ι → Ω → α} {u' : ι → Ω → β}
    (hac : RestrictedAC P ν A u) {L : α → β} (hL : Measurable L) (hA : A' ⊆ A)
    (hu : ∀ i, ∀ ω ∈ A', u' i ω = L (u i ω)) : RestrictedAC P (ν.map L) A' u' := by
  intro B hB hν i
  rw [Measure.map_apply hL hB] at hν
  refine measure_mono_null ?_ (hac _ (hL hB) hν i)
  intro ω hω
  refine ⟨hA hω.1, ?_⟩
  rw [Set.mem_preimage, Set.mem_preimage, ← hu i ω hω.1]
  exact hω.2

end Measure

variable {M n k : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (X : GenX.InMap)

/-- (5.8): if the input of instruction k is Σ_{j∈T} α_j x_j over earlier same-class inputs, the new resampled G-var
    is Σ_{j∈T} α_j G_j. -/
theorem resGen_zero_innovation (E : Fin n → Fin (k + 1) → ℝ) {G : Fin n → Fin k → ℝ}
    (hGE : GenX.resGen mat tr X k (fun i => Fin.init (E i)) = G) {T : Finset ℕ}
    (hT : ∀ j ∈ T, j < k ∧ cls mat tr j = cls mat tr k) {α : ℕ → ℝ}
    (hx : GenX.xin X G k = ∑ j ∈ T, α j • GenX.xin X G j) :
    GenX.colOf (GenX.resGen mat tr X (k + 1) E) k = ∑ j ∈ T, α j • GenX.colOf G j := by
  subst hGE
  set A := GenX.ansS mat tr X k fun i => Fin.init (E i)
  set G := GenX.resGen mat tr X k fun i => Fin.init (E i)
  set a := GenX.ansStepS mat tr X G fun i => E i (Fin.last k)
  set ans := GenX.colOf fun i => Fin.snoc (α := fun _ => ℝ) (A i) (a i)
  set y := GenX.gam mat tr X G ans
  set V : ℕ → Fin n → ℝ := fun j => ∑ s ∈ range (j + 1), gsL (cls mat tr) (GenX.xin X G) j s • y s
  have hcol := colOf_Fprog mat tr X k A ans fun s hs => GenX.colOf_snoc_lt A a hs
  have hres : GenX.resGen mat tr X (k + 1) E = GenX.Fprog mat tr X (k + 1)
      (fun i => Fin.snoc (α := fun _ => ℝ) (A i) (a i)) := rfl
  have hVk : GenX.colOf (GenX.resGen mat tr X (k + 1) E) k = V k := by
    rw [hres, GenX.Fprog_snoc, GenX.colOf_snoc_last]
    unfold GenX.newCoord
    exact Fin.sum_univ_eq_sum_range (fun s => gsL (cls mat tr) (GenX.xin X G) k s • y s) (k + 1)
  rw [hVk, transport_comb (cls mat tr) (GenX.xin X G) y V hT hx fun _ _ => rfl]
  exact sum_congr rfl fun j hj => congrArg _ (hcol j (hT j hj).1).symm

/-- **The zero-innovation branch on the event** (P76 §5.3): if, whenever the Borel residuals ρ_l vanish at every
    row, the input is Σ_{j∈T} α_j x_j over earlier same-class inputs, and the residuals are ν-null with the rows
    restrictedly absolutely continuous on A, then the new resampled G-var equals Σ_{j∈T} α_j G_j on A almost
    surely. -/
theorem zero_innovation_exact_on_event {Ω α ι κ : Type*} [MeasurableSpace Ω] [MeasurableSpace α] [Fintype ι]
    [Fintype κ] {P : Measure Ω} {ν : Measure α} {A : Set Ω} {u : ι → Ω → α} (hac : RestrictedAC P ν A u)
    {ρ : κ → α → ℝ} (hρm : ∀ l, Measurable (ρ l)) (hρ : ∀ l, ρ l =ᵐ[ν] 0) (E : Ω → Fin n → Fin (k + 1) → ℝ)
    {T : Finset ℕ} (hT : ∀ j ∈ T, j < k ∧ cls mat tr j = cls mat tr k) {α : ℕ → ℝ}
    (hrel : ∀ ω, (∀ i l, ρ l (u i ω) = 0) →
      GenX.xin X (GenX.resGen mat tr X k fun i => Fin.init (E ω i)) k
        = ∑ j ∈ T, α j • GenX.xin X (GenX.resGen mat tr X k fun i => Fin.init (E ω i)) j) :
    P (A ∩ {ω | GenX.colOf (GenX.resGen mat tr X (k + 1) (E ω)) k
      ≠ ∑ j ∈ T, α j • GenX.colOf (GenX.resGen mat tr X k fun i => Fin.init (E ω i)) j}) = 0 := by
  refine measure_mono_null ?_ (relations_hold_on_event hac hρm hρ)
  intro ω hω
  refine ⟨hω.1, ?_⟩
  by_contra hall
  exact hω.2 (resGen_zero_innovation mat tr X (E ω) rfl hT (hrel ω fun i l => by_contra fun h => hall ⟨i, l, h⟩))

end TensorEngine.Programs.Measurable
