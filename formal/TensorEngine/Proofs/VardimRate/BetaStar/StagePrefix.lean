-- owner: S-G9
import TensorEngine.Proofs.VardimRate.BetaStar.HatLaw
import TensorEngine.Proofs.Programs.BPLikePlus.Yang
import TensorEngine.Proofs.VardimReal.RealRecursionStep

open MeasureTheory ProbabilityTheory Finset
open scoped Matrix MatrixOrder

noncomputable section

namespace TensorEngine.VardimReal.BetaStar.Program

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (P : Program C)

/-- Shipped stage, with the program frozen at the model's autoregressive scalar limits. -/
abbrev frozen (ρ : C → ℝ) : Spec C := P.spec.freeze (P.spec.alpha ρ)

/-- Extend the finite candidate hats by zero for the shipped stage API. -/
def hatAt (θ : P.Params) (z : Fin P.T → ℝ) (j : ℕ) : ℝ :=
  if hj : j < P.T then P.hats θ z ⟨j,hj⟩ else 0

/-- Candidate row agreement with the shipped prefix recursion on the same hats. -/
def RowsAgree (ρ : C → ℝ) (θ : P.Params) (k : ℕ) (hk : k ≤ P.T) (z : Fin P.T → ℝ) : Prop :=
  ∀ i : Fin k, P.rowG θ z (Fin.castLE hk i) =
    (P.frozen ρ).row ((P.frozen ρ).stage ρ k).coef (P.hatAt θ z) k i

/-- Candidate scalar agreement at the registers actually read by the model. -/
def ScalarsAgree (ρ : C → ℝ) (θ : P.Params) (k : ℕ) : Prop :=
  ∀ i : Fin P.T, i.val < k → P.keptMoment i → θ.mu i = P.spec.alpha ρ i

theorem canonical_row_prefix (ρ : C → ℝ) (θ : P.Params) (z : Fin P.T → ℝ)
    {j k : ℕ} (hjk : j ≤ k) (i : Fin j) :
    (P.frozen ρ).row ((P.frozen ρ).stage ρ k).coef (P.hatAt θ z) k (Fin.castLE hjk i) =
      (P.frozen ρ).row ((P.frozen ρ).stage ρ j).coef (P.hatAt θ z) j i := by
  rw [(P.frozen ρ).row_castLE _ _ hjk]
  rw [(P.frozen ρ).row_congr (a' := ((P.frozen ρ).stage ρ j).coef) (h' := P.hatAt θ z)
    (fun a ha b => (P.frozen ρ).stage_coef_of_le ρ hjk ha b) (fun _ _ => rfl)]

/-- Once earlier rows and live scalars agree, the next input agrees without an invertibility premise. -/
theorem input_of_prefix_agreement (p q : ℕ) (hp : P.Valid p q)
    (ρ : C → ℝ) (θ : P.Params) {k : ℕ} (hk : k ≤ P.T) (z : Fin P.T → ℝ)
    (hr : P.RowsAgree ρ θ k hk z) (hμ : P.ScalarsAgree ρ θ k)
    (i : Fin P.T) (hi : i.val ≤ k) :
    P.rowH θ z i = ((P.frozen ρ).stage ρ k).input (P.frozen ρ) k i (P.hatAt θ z) := by
  let S := P.frozen ρ
  have hrow (s : Fin i.val) :
      P.rowG θ z (Fin.castLE i.isLt.le s) =
        S.row (S.stage ρ k).coef (P.hatAt θ z) i (Fin.castLE le_rfl s) := by
    have h := hr (Fin.castLE hi s)
    rw [S.row_castLE _ _ hi] at h
    exact h
  rw [(S.stage ρ k).input_eq S hi]
  unfold rowH rowInput Spec.rowInput
  simp only [show (P.frozen ρ).σ = P.spec.σ from rfl,show (P.frozen ρ).inputClass = P.spec.inputClass from rfl,
    show (P.frozen ρ).outputClass = P.spec.outputClass from rfl]
  change P.spec.σ i*P.spec.φ i (P.momPrefix θ i) _ = P.spec.σ i*P.spec.φ i (fun s => P.spec.alpha ρ s) _
  by_cases hStep : i.val ∈ P.steps
  · refine hp.input i i.isLt _ _ _ _ ?_ ?_
    · intro j hj
      have hj₁ := hp.input_scalar i i.isLt j hj
      have hj₂ := (P.kept_moment_closed p q hp).1 i hStep j hj
      simpa only [momPrefix,dif_pos (j.isLt.trans i.isLt)] using hμ ⟨j,j.isLt.trans i.isLt⟩
        (hj₁.trans_le hi) hj₂
    · intro s hs
      have hc := (hp.input_vec i i.isLt s hs).2.2
      have hc' : S.outputClass s = S.inputClass i := hc
      simp only [if_pos hc,if_pos hc',dif_pos s.isLt]
      exact hrow s
  · rw [hp.padding i i.isLt hStep _ _,hp.padding i i.isLt hStep _ _]

/-- A live moment computed on the candidate agrees with the corresponding canonical prefix observation. -/
theorem moment_of_prefix_agreement (p q : ℕ) (hp : P.Valid p q)
    (ρ : C → ℝ) (θ : P.Params) (j : Fin P.T) (z : Fin P.T → ℝ)
    (hkeep : P.keptMoment j)
    (hr : P.RowsAgree ρ θ j.val j.isLt.le z) (hμ : P.ScalarsAgree ρ θ j.val) :
    P.rowMoment θ z j = P.spec.ψ j (fun t => P.spec.alpha ρ t)
      (fun t : Fin j.val => if P.spec.outputClass t = P.spec.momentClass j then
        (P.frozen ρ).row ((P.frozen ρ).stage ρ j.val).coef (P.hatAt θ z) j.val t else 0) := by
  unfold rowMoment
  refine hp.moment j j.isLt _ _ _ _ ?_ ?_
  · intro i hi
    have hh := (P.kept_moment_closed p q hp).2.1 j j.isLt hkeep i hi
    simpa only [momPrefix,dif_pos (i.isLt.trans j.isLt)] using
      hμ ⟨i,i.isLt.trans j.isLt⟩ i.isLt hh
  · intro i hi
    simp only [if_pos (hp.moment_vec j j.isLt i hi).2.2]
    exact hr i

/-- The test sees only the live scalars and the corresponding class coordinates. -/
theorem test_of_full_agreement (p q : ℕ) (hp : P.Valid p q)
    (ρ : C → ℝ) (θ : P.Params) (z : Fin P.T → ℝ)
    (hr : P.RowsAgree ρ θ P.T le_rfl z) (hμ : P.ScalarsAgree ρ θ P.T) :
    P.rowTest θ z =
      P.test (Fin.append (fun t => P.spec.alpha ρ t)
        ((P.frozen ρ).realRow ρ P.T P.testClass (WithLp.toLp 2 (P.hats θ z)))) := by
  unfold rowTest
  refine hp.test _ _ _ _ (fun s hs => hμ s s.isLt ((P.kept_moment_closed p q hp).2.2 s hs)) ?_
  intro s hs
  have hc := (hp.test_vec s hs).2
  simp only [if_pos hc,Spec.realRow,show (P.frozen ρ).outputClass = P.spec.outputClass from rfl]
  have he : padHats (WithLp.toLp 2 (P.hats θ z)) = P.hatAt θ z := by
    funext j
    by_cases hj : j < P.T <;> simp [padHats,hatAt,hj]
  simp only [if_pos hc,he]
  exact hr s

end TensorEngine.VardimReal.BetaStar.Program
