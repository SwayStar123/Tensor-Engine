/- The limit row and pivot at a stage, for any NETSOR⊤+ program: shared by the pivot files of every Adam-family program. -/
import TensorEngine.Proofs.Programs.General.X.MPivot

namespace TensorEngine.Programs.GenX

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
  {φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ} (ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)

/-- The pivot of an earlier instruction at a later stage is its pivot at its own stage. -/
lemma chol_stage (hφ : JointPL φ) {K s u : ℕ} (hsu : s < u) :
    cholRec (cls mat tr) (gramG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u)) s s
      = cholRec (cls mat tr) (gramG mat tr σ φ s (thetaStarG mat tr σ φ ψ K s)) s s :=
  cholRec_congr (cls mat tr) s (fun _ _ hc hd => gramGM_stage mat tr σ hφ hsu.le hc hd) s

/-- The stored slope of an instruction whose pivot at its own stage is nonzero is nonzero at every later stage. -/
lemma slope_ne (hφ : JointPL φ) {K j u : ℕ} (hju : j < u)
    (hp : cholRec (cls mat tr) (gramG mat tr σ φ j (thetaStarG mat tr σ φ ψ K j)) j j ≠ 0) :
    pg (thetaStarG mat tr σ φ ψ K u) 0 j j ≠ 0 := by
  rw [pg_star_chol mat tr σ ψ hφ hju le_rfl, chol_stage mat tr σ ψ hφ hju]
  exact hp

/-- A row entry does not read the Gaussian coordinates after its own index. -/
lemma eg_zG_update_lt {u : ℕ} (θ : ParG u) (ξ : Fin u → ℝ) (j : Fin u) (x : ℝ) {i : ℕ} (hi : i < j) :
    eg (zG mat tr σ φ u θ (Function.update ξ j x)) i = eg (zG mat tr σ φ u θ ξ) i := by
  have hiu : i < u := hi.trans j.isLt
  simp only [eg, dite_eq_left hiu]
  exact stG_update_lt mat tr σ φ θ ξ j x ⟨i, hiu⟩ hi 0

/-- A row entry is affine in its own Gaussian coordinate, with slope its pivot. -/
lemma eg_zG_update_self {u : ℕ} (θ : ParG u) (ξ : Fin u → ℝ) (j : Fin u) (x : ℝ) :
    eg (zG mat tr σ φ u θ (Function.update ξ j x)) j
      = eg (zG mat tr σ φ u θ ξ) j + pg θ 0 j j * (x - ξ j) := by
  simp only [eg, dite_eq_left j.isLt]
  exact zG_update_self mat tr σ φ θ ξ j x

end TensorEngine.Programs.GenX
