/- Congruence of the NETSOR⊤+ LIMIT objects: two programs (same matrices, transposes, σ) whose input and moment maps
   agree at the limit moments of the first have the same limit row map and limit parameters (`thetaStarG_congr`).
   Used to show that the clipped Muon program (a proof device) and the executed one have the same limit when the
   clip is inactive at the limit moments. Pure algebra on the definitions of `MDefs.lean`. -/
import TensorEngine.Proofs.Programs.General.X.MRowCvp

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.GenX.Muon

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
  {φ ψ φ' ψ' : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ}

/-- φ and φ' agree at the moments stored in θ, for the instructions a ≤ k. -/
def AgreeAt (φ φ' : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) {m : ℕ} (θ : ParG m) (k : ℕ) : Prop :=
  ∀ a ≤ k, ∀ u : Fin a → ℝ, φ a (fun b : Fin a => pg θ 4 b b) u = φ' a (fun b : Fin a => pg θ 4 b b) u

lemma inpM_congr_phi {m : ℕ} (θ : ParG m) {k : ℕ} (h : AgreeAt φ φ' θ k) (a : ℕ) (u : Fin k → ℝ) :
    inpM σ φ θ k a u = inpM σ φ' θ k a u := by
  unfold inpM
  split_ifs with ha
  · rw [h a ha]
  · rfl

lemma stG_congr_phi : ∀ (k : ℕ) (θ : ParG k), (∀ a < k, ∀ u : Fin a → ℝ,
    φ a (fun b : Fin a => pg θ 4 b b) u = φ' a (fun b : Fin a => pg θ 4 b b) u) →
      stG mat tr σ φ k θ = stG mat tr σ φ' k θ
  | 0, _, _ => by funext e s; exact s.elim0
  | k + 1, θ, h => by
      have hr : stG mat tr σ φ k (restP θ) = stG mat tr σ φ' k (restP θ) :=
        stG_congr_phi k (restP θ) fun a ha u => by
          have hm : (fun b : Fin a => pg (restP θ) 4 b b) = fun b : Fin a => pg θ 4 b b :=
            funext fun b => pg_restP θ 4 (b.isLt.trans ha) (b.isLt.trans ha)
          rw [hm]
          exact h a (ha.trans (Nat.lt_succ_self k)) u
      funext e
      simp only [stG]
      rw [hr]
      congr 2
      unfold newD
      rw [inpM_congr_phi σ θ (k := k) (fun a ha u => h a (Nat.lt_succ_of_le ha) u)]

lemma zG_congr_phi {k : ℕ} (θ : ParG k) (h : ∀ a < k, ∀ u : Fin a → ℝ,
    φ a (fun b : Fin a => pg θ 4 b b) u = φ' a (fun b : Fin a => pg θ 4 b b) u) :
    zG mat tr σ φ k θ = zG mat tr σ φ' k θ := by
  unfold zG
  rw [stG_congr_phi mat tr σ k θ h]

lemma gramG_congr_phi {k : ℕ} (θ : ParG k) (h : AgreeAt φ φ' θ k) :
    gramG mat tr σ φ k θ = gramG mat tr σ φ' k θ := by
  funext a b
  unfold gramG
  rw [zG_congr_phi mat tr σ θ fun a ha u => h a ha.le u]
  simp only [inpM_congr_phi σ θ h]

lemma newRowStar_congr {K k : ℕ} (θ : ParG k) (h : AgreeAt φ φ' θ k)
    (hψ : ∀ u : Fin k → ℝ, ψ k (fun b : Fin k => pg θ 4 b b) u = ψ' k (fun b : Fin k => pg θ 4 b b) u) :
    newRowStar mat tr σ φ ψ K k θ = newRowStar mat tr σ φ' ψ' K k θ := by
  have hs : stG mat tr σ φ k θ = stG mat tr σ φ' k θ := stG_congr_phi mat tr σ k θ fun a ha u => h a ha.le u
  have hz : zG mat tr σ φ k θ = zG mat tr σ φ' k θ := zG_congr_phi mat tr σ θ fun a ha u => h a ha.le u
  have hg := gramG_congr_phi mat tr σ θ h
  funext t
  unfold newRowStar
  simp only [hs, hz, hg, inpM_congr_phi σ θ h, hψ]

/-- **Limit congruence.** If φ' and ψ' agree with φ and ψ at the limit moments of the first program at every stage
    a < k, the two programs have the same limit parameters at stage k. -/
theorem thetaStarG_congr (K : ℕ) : ∀ k, (∀ a < k, ∀ u : Fin a → ℝ,
      φ a (fun b : Fin a => pg (thetaStarG mat tr σ φ ψ K a) 4 b b) u
          = φ' a (fun b : Fin a => pg (thetaStarG mat tr σ φ ψ K a) 4 b b) u ∧
        ψ a (fun b : Fin a => pg (thetaStarG mat tr σ φ ψ K a) 4 b b) u
          = ψ' a (fun b : Fin a => pg (thetaStarG mat tr σ φ ψ K a) 4 b b) u) →
    thetaStarG mat tr σ φ' ψ' K k = thetaStarG mat tr σ φ ψ K k
  | 0, _ => rfl
  | k + 1, h => by
      have ih := thetaStarG_congr K k fun a ha u => h a (ha.trans (Nat.lt_succ_self k)) u
      show growP (thetaStarG mat tr σ φ' ψ' K k) (newRowStar mat tr σ φ' ψ' K k (thetaStarG mat tr σ φ' ψ' K k))
        = growP (thetaStarG mat tr σ φ ψ K k) (newRowStar mat tr σ φ ψ K k (thetaStarG mat tr σ φ ψ K k))
      rw [ih]
      have hstage : ∀ a ≤ k, (fun b : Fin a => pg (thetaStarG mat tr σ φ ψ K k) 4 b b)
          = fun b : Fin a => pg (thetaStarG mat tr σ φ ψ K a) 4 b b := fun a ha =>
        funext fun b => pg_thetaStarGM_stage mat tr σ φ ψ ha 4 b.isLt b.isLt
      have hA : AgreeAt φ φ' (thetaStarG mat tr σ φ ψ K k) k := fun a ha u => by
        rw [hstage a ha]
        exact (h a (Nat.lt_succ_of_le ha) u).1
      have hN : newRowStar mat tr σ φ ψ K k (thetaStarG mat tr σ φ ψ K k)
          = newRowStar mat tr σ φ' ψ' K k (thetaStarG mat tr σ φ ψ K k) :=
        newRowStar_congr (φ' := φ') (ψ' := ψ') mat tr σ (K := K) _ hA fun u => by
          rw [hstage k le_rfl]
          exact (h k (Nat.lt_succ_self k) u).2
      rw [hN]

end TensorEngine.Programs.GenX.Muon
