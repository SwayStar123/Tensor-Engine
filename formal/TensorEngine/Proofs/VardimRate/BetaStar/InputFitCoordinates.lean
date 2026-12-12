-- owner: S-G9
import TensorEngine.Proofs.VardimRate.BetaStar.FitPrefix
import TensorEngine.Proofs.VardimRate.BetaStar.RemainderWeighted

open MeasureTheory Finset
open scoped InnerProductSpace

noncomputable section

namespace TensorEngine.VardimReal.BetaStar.Program

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (P : Program C)

/-- The nonlinear map for the current input, written on its joint finite registers. -/
def inputGate (t : Fin P.T) (v : Fin (t.val+t.val) → ℝ) : ℝ :=
  P.spec.σ t * P.spec.φ t (fun j => v (Fin.castAdd t.val j)) (fun j => v (Fin.natAdd t.val j))

/-- Already fitted scalar values and predicted vector reads for one input row. -/
def inputPred (n : C → ℕ) (x : P.Sample n) (θ : P.Params) (t : Fin P.T)
    (i : Fin (n (P.spec.inputClass t))) : Fin (t.val+t.val) → ℝ :=
  Fin.append (P.momPrefix θ t) (fun j : Fin t.val =>
    if j.val ∈ (P.inputReads t).vec then
      P.rowG θ (P.gaussianRow n x (P.spec.inputClass t) i) (Fin.castLE t.isLt.le j) else 0)

/-- In the input discrepancy, only the actual vector reads contribute; scalar errors are zero. -/
def inputErr (n : C → ℕ) (x : P.Sample n) (θ : P.Params) (t : Fin P.T)
    (i : Fin (n (P.spec.inputClass t))) : Fin (t.val+t.val) → ℝ :=
  Fin.append (0 : Fin t.val → ℝ) (fun j : Fin t.val =>
    if j.val ∈ (P.inputReads t).vec then
      (P.gError n x θ (Fin.castLE t.isLt.le j)).ofLp ⟨P.spec.inputClass t,i⟩
    else 0)

/-- Exact gate-error representation at the first slot not yet fitted. -/
theorem hError_eq_inputGate (p q : ℕ) (hp : P.Valid p q) (n : C → ℕ) (x : P.Sample n)
    (R : ℝ) (K : P.Radii R) (B Y : ℝ) (t : Fin P.T) (ht : t.val ∈ P.steps)
    (J : P.RawFit n x p K B Y t.val) :
    P.hError n x J.θ t =
      embed n (P.spec.inputClass t) (fun i =>
        P.inputGate t (P.inputPred n x J.θ t i+P.inputErr n x J.θ t i) -
          P.inputGate t (P.inputPred n x J.θ t i)) := by
  let c := P.spec.inputClass t
  let θ := J.θ
  have hPred (i : Fin (n c)) : P.rowH θ (P.gaussianRow n x c i) t =
      P.inputGate t (P.inputPred n x θ t i) := by
    unfold rowH rowInput inputGate inputPred
    simp only [Fin.append_left,Fin.append_right]
    refine hp.input t t.isLt _ _ _ _ (fun _ _ => rfl) ?_
    intro j hj
    have hcl := (hp.input_vec t t.isLt j hj).2.2
    simp only [if_pos hj,if_pos hcl] <;> rfl
  have hAct (i : Fin (n c)) : input P.spec n (execute P.spec n x.1 t.val) i =
      P.inputGate t (P.inputPred n x θ t i+P.inputErr n x θ t i) := by
    rw [input_execute]
    unfold inputGate inputPred inputErr
    simp only [Pi.add_apply,Fin.append_left,Fin.append_right,Pi.zero_apply,add_zero]
    refine hp.input t t.isLt _ _ _ _ ?_ ?_
    · intro j hj
      have hkeep := (P.kept_moment_closed p q hp).1 t ht j hj
      have hμ := (J.actual_mu (Fin.castLE t.isLt.le j) j.isLt hkeep).symm
      change outMoment P.spec n x.1 j = θ.mu (Fin.castLE t.isLt.le j) at hμ
      simp only [momPrefix,dif_pos (j.isLt.trans t.isLt)]
      exact hμ
    · intro j hj
      have hc : P.spec.outputClass j = c := (hp.input_vec t t.isLt j hj).2.2
      rw [if_pos hj,if_pos hj,P.fitted_gError_coord n x θ t.isLt.le j c hc i]
      ring
  unfold hError inputs
  apply WithLp.ofLp_injective 2
  funext i
  simp only [WithLp.ofLp_sub,Pi.sub_apply,embed,WithLp.ofLp_toLp]
  by_cases hi : i.1 = c
  · have hi' : i.1 = P.spec.inputClass t := hi
    simp only [dif_pos hi']
    exact congrArg₂ (· - ·) (hAct _) (hPred _)
  · simp [c,hi]

/-- Zero padding gives zero input error independently of any fit assumptions. -/
theorem padding_hError_zero (p q : ℕ) (hp : P.Valid p q) (n : C → ℕ) (x : P.Sample n)
    (θ : P.Params) (t : Fin P.T) (ht : t.val ∉ P.steps) : P.hError n x θ t = 0 := by
  unfold hError inputs
  have h (i : ℕ) : input P.spec n (execute P.spec n x.1 t.val) i = 0 := hp.padding t t.isLt ht _ _
  simp_rw [h,P.rowH_padding p q hp θ _ t ht,sub_self]

/-- The first real query reads no vector errors. -/
theorem first_hError_zero (p q : ℕ) (hp : P.Valid p q) (n : C → ℕ) (x : P.Sample n)
    (R : ℝ) (K : P.Radii R) (B Y : ℝ) (t : Fin P.T) (ht : t.val ∈ P.steps)
    (J : P.RawFit n x p K B Y t.val) (hr : P.rank t = 0) : P.hError n x J.θ t = 0 := by
  have hno (j : Fin t.val) : j.val ∉ (P.inputReads t).vec := by
    intro hj
    have h := P.rank_lt j t (hp.input_vec t t.isLt j hj).1 j.isLt
    omega
  have hErr (i : Fin (n (P.spec.inputClass t))) : P.inputErr n x J.θ t i = 0 := by
    unfold inputErr
    simp only [if_neg (hno _)]
    funext j
    exact Fin.addCases (fun l => Fin.append_left _ _ l)
      (fun l => Fin.append_right _ _ l) j
  rw [P.hError_eq_inputGate p q hp n x R K B Y t ht J]
  simp_rw [hErr,add_zero,sub_self]
  apply WithLp.ofLp_injective 2
  funext i
  simp [embed]

end TensorEngine.VardimReal.BetaStar.Program
