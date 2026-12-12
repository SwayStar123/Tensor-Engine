/- Moment-free inputs ignore the stored moments. The other four parameter slots and the
   limit row therefore do not depend on the choice of moment map. -/
import TensorEngine.Proofs.Programs.General.Instance
import TensorEngine.Proofs.Programs.General.X.MRowBasic

noncomputable section

namespace TensorEngine.Programs.GenX

/-- Agreement of the Cholesky, projection, Ż and inverse-pivot slots. -/
def RelP {k : ℕ} (θ η : ParG k) : Prop :=
  ∀ s t q, q ≠ 4 → θ s t q = η s t q

lemma RelP.lookup {k : ℕ} {θ η : ParG k} (h : RelP θ η) (q : Fin 5) (hq : q ≠ 4) (s t : ℕ) :
    pg θ q s t = pg η q s t := by
  unfold pg
  split_ifs <;> first | rfl | exact h _ _ q hq

lemma RelP.grow {k : ℕ} {θ η : ParG k} (h : RelP θ η) {r r' : Fin (k+1) → Fin 5 → ℝ}
    (hr : ∀ t q, q ≠ 4 → r t q = r' t q) : RelP (growP θ r) (growP η r') := by
  intro s t q hq
  refine Fin.lastCases ?_ (fun i => ?_) s
  · simp only [growP, Fin.snoc_last, hr t q hq]
  · refine Fin.lastCases ?_ (fun j => ?_) t
    · simp only [growP, Fin.snoc_castSucc, Fin.snoc_last]
    · simp only [growP, Fin.snoc_castSucc, h i j q hq]

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
  (φ : (k : ℕ) → (Fin k → ℝ) → ℝ)

/-- The limit state is unchanged if only the moment slot differs. -/
lemma stG_phiMF_congr {k : ℕ} {θ η : ParG k} (h : RelP θ η) (ξ : Fin k → ℝ) :
    stG mat tr σ (phiMF φ) k θ ξ = stG mat tr σ (phiMF φ) k η ξ := by
  induction k with
  | zero => rfl
  | succ k ih =>
    have hr : RelP (restP θ) (restP η) := fun _ _ => h _ _
    simp only [stG, ih hr, newG, newD, gamRow, aRow, ← inp_eq_inpM σ φ,
      h.lookup 0 (by decide), h.lookup 1 (by decide), h.lookup 2 (by decide), h.lookup 3 (by decide)]

private lemma newRowStar_phiMF_congr {k : ℕ} {θ η : ParG k} (h : RelP θ η)
    (ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) (K : ℕ) (t : Fin (k+1)) (q : Fin 5) (hq : q ≠ 4) :
    newRowStar mat tr σ (phiMF φ) psi0 K k θ t q = newRowStar mat tr σ (phiMF φ) ψ K k η t q := by
  have hs := stG_phiMF_congr mat tr σ φ h
  have hz : zG mat tr σ (phiMF φ) k θ = zG mat tr σ (phiMF φ) k η :=
    funext fun ξ => funext fun i => congrFun (congrFun (hs ξ) i) 0
  have hg : gramG mat tr σ (phiMF φ) k θ = gramG mat tr σ (phiMF φ) k η := by
    funext i j
    simp only [gramG, hz, ← inp_eq_inpM σ φ]
  simp only [newRowStar, hg, hz, hs, ← inp_eq_inpM σ φ, aRow, h.lookup 1 (by decide)]
  fin_cases q <;> first | exact (hq rfl).elim | rfl

theorem rel_thetaStarG_gen (ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) (K k : ℕ) :
    RelP (Programs.thetaStarG mat tr σ φ K k) (thetaStarG mat tr σ (phiMF φ) ψ K k) := by
  unfold Programs.thetaStarG
  induction k with
  | zero => exact fun s => s.elim0
  | succ k ih =>
    rw [thetaStarG, thetaStarG]
    exact ih.grow (newRowStar_phiMF_congr mat tr σ φ ih ψ K)

end TensorEngine.Programs.GenX
