/- Causality of the NETSOR⊤+ limit in the nonlinearities: the stage-k limit parameters and the stage-k limit row map
   depend only on φ_j, ψ_j for j < k (`thetaStarG_congr`, `stG_congrφ`), and the coordinates s < k of the
   stage-K row map depend only on φ_(<k) and on the parameters of the first k instructions (`zG_lt_congr`).
   Generic (any program); used to define the limit outer functions of the Adam program recursively. -/
import TensorEngine.Proofs.Programs.General.X.MPivot

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.GenX

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
  {φ φ' ψ ψ' : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ}

lemma inpM_congrφ {m : ℕ} (θ : ParG m) (k : ℕ) (h : ∀ j ≤ k, φ j = φ' j) : inpM σ φ θ k = inpM σ φ' θ k := by
  funext a u
  unfold inpM
  split_ifs with ha
  · rw [h a ha]
  · rfl

lemma stG_congrφ : ∀ k, (∀ j < k, φ j = φ' j) → stG mat tr σ φ k = stG mat tr σ φ' k
  | 0, _ => rfl
  | k + 1, h => by
      have ih := stG_congrφ k (fun j hj => h j (by omega))
      funext θ e
      simp only [stG, ih]
      unfold newD
      rw [inpM_congrφ σ θ k fun j hj => h j (by omega)]

lemma zG_congrφ (k : ℕ) (h : ∀ j < k, φ j = φ' j) : zG mat tr σ φ k = zG mat tr σ φ' k := by
  funext θ e
  unfold zG
  rw [stG_congrφ mat tr σ k h]

lemma gramG_congrφ (k : ℕ) (h : ∀ j ≤ k, φ j = φ' j) : gramG mat tr σ φ k = gramG mat tr σ φ' k := by
  funext θ a b
  unfold gramG
  rw [inpM_congrφ σ θ k h, zG_congrφ mat tr σ k fun j hj => h j hj.le]

lemma newRowStar_congr (K k : ℕ) (h : ∀ j ≤ k, φ j = φ' j) (hψ : ψ k = ψ' k) :
    newRowStar mat tr σ φ ψ K k = newRowStar mat tr σ φ' ψ' K k := by
  funext θ
  have hs := stG_congrφ mat tr σ (φ := φ) (φ' := φ') k fun j hj => h j hj.le
  have hz := zG_congrφ mat tr σ (φ := φ) (φ' := φ') k fun j hj => h j hj.le
  have hg := gramG_congrφ mat tr σ k h
  have hi := inpM_congrφ σ θ k h
  unfold newRowStar
  rw [hs, hz, hg, hi, hψ]

/-- The stage-k limit parameters depend only on φ_(<k), ψ_(<k). -/
lemma thetaStarG_congr (K : ℕ) : ∀ k, (∀ j < k, φ j = φ' j) → (∀ j < k, ψ j = ψ' j) →
    thetaStarG mat tr σ φ ψ K k = thetaStarG mat tr σ φ' ψ' K k
  | 0, _, _ => rfl
  | k + 1, h, hψ => by
      have ih := thetaStarG_congr K k (fun j hj => h j (by omega)) (fun j hj => hψ j (by omega))
      show growP (thetaStarG mat tr σ φ ψ K k) (newRowStar mat tr σ φ ψ K k (thetaStarG mat tr σ φ ψ K k))
        = growP (thetaStarG mat tr σ φ' ψ' K k) (newRowStar mat tr σ φ' ψ' K k (thetaStarG mat tr σ φ' ψ' K k))
      rw [ih, newRowStar_congr mat tr σ K k (fun j hj => h j (by omega)) (hψ k (by omega))]

/-- The coordinates s < k of the stage-K row map depend only on φ_(<k) and on the parameters of the first k
    instructions. -/
lemma zG_lt_congr {K k : ℕ} (hk : k ≤ K) (h : ∀ j < k, φ j = φ' j) (θ θ' : ParG K)
    (hθ : ∀ (s t : Fin K), (s : ℕ) < k → (t : ℕ) < k → θ s t = θ' s t) (e : Fin K → ℝ) (s : Fin K)
    (hs : (s : ℕ) < k) : zG mat tr σ φ K θ e s = zG mat tr σ φ' K θ' e s := by
  rcases hk.lt_or_eq with hlt | rfl
  · have h1 := stG_lt_eq mat tr σ φ hlt θ e ⟨s, hs⟩ 0
    have h2 := stG_lt_eq mat tr σ φ' hlt θ' e ⟨s, hs⟩ 0
    have hr : restP (restrP (Nat.succ_le_of_lt hlt) θ) = restP (restrP (Nat.succ_le_of_lt hlt) θ') := by
      funext a b
      exact hθ _ _ a.isLt b.isLt
    unfold zG
    rw [show s = ⟨(⟨s, hs⟩ : Fin k), (⟨s, hs⟩ : Fin k).isLt.trans hlt⟩ from rfl, ← h1, ← h2, hr,
      stG_congrφ mat tr σ k h]
  · have : θ = θ' := by funext a b; exact hθ a b a.isLt b.isLt
    rw [this, zG_congrφ mat tr σ k h]

end TensorEngine.Programs.GenX
