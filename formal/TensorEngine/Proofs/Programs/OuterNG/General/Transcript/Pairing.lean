import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.Frame
import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.PairingCore
import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.PairingCancel

/-! Truncated entry pairing with the common-base frame. -/

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.OuterNG.Transcript

open OuterAS OuterRate

variable {M V d n K : ℕ}

/-- Centre only the terms of order zero and one in H, with the e-th mean removed from both terms. -/
lemma truncated_pairing_from_frame (P : PrimitiveProgram M V d) (hs : SmoothPrefix P.encoded K) (c : Fin d → ℝ)
    (E : EntryLaws M) (n : ℕ) (θ L : ℝ) (hb : 0 < Real.cos θ)
    (φ : Inputs V n × Rows n K → EuclideanSpace ℝ (Fin n × Fin K)) (hφ : boundedTest φ) :
    let μ := mixLaw E V n
    let a := Real.sin θ
    let b := Real.cos θ
    (∫ z, ∑ e, (b * z.1.2 e - a * z.2 e) * goodTest P c L φ e (mixDraw θ z) ∂μ) =
      b * ∫ r in (0 : ℝ)..1, ∑ e, ∫ z,
        let u := z.2 e
        let x := a * u
        (u * x^2 * (1 - r) - a * x) *
          iteratedDeriv 2 (meanTest (goodTest P c L φ e) z.1 (a • z.2) b e) (r * x)
        ∂drawLaw E V n := by
  dsimp only
  by_cases hn : n = 0
  · subst n
    simp
  obtain ⟨C,D,hC,hAf⟩ := transcript_fibre_frame P hs c
  obtain ⟨A,hAm,hAf⟩ := hAf n (Nat.pos_of_ne_zero hn)
  have hAP y v e := (hAf y).1 v e
  have hAB y h := (hAf y).2 h
  let a := Real.sin θ
  let b := Real.cos θ
  let test := goodTest P c L φ
  have hOne (e : Idx M n) :=
    coordinate_taylor_cancel (F := test e)
      (goodTest_measurable_of_frame P c L φ hφ.1 e hAm hAP)
      (by
        obtain ⟨B,hB,F,hF⟩ := frame_coeff_growth P c φ hφ e hAB
        refine ⟨B,hB,F,fun y => ?_⟩
        let s := (y.1,matMulOutputs P K c y)
        by_cases h : s ∈ goodLeverage P c L
        · change |(goodLeverage P c L).indicator (fun _ => _) s| ≤ _
          rw [Set.indicator_of_mem h,frame_at_base P c A hAP]
          exact hF y 0
        · change |(goodLeverage P c L).indicator (fun _ => _) s| ≤ _
          rw [Set.indicator_of_notMem h,abs_zero]
          positivity)
      E (Real.abs_sin_le_one θ) hb (Real.abs_cos_le_one θ) e
  let F := fun (e : Idx M n) (z : MixDraw M V n) =>
    (b*z.1.2 e-a*z.2 e)*test e (mixDraw θ z)
  let J := fun (e : Idx M n) (r : ℝ) => ∫ z, let u := z.2 e
    let x := a*u
    (u*x^2*(1-r)-a*x)*iteratedDeriv 2 (meanTest (test e) z.1 (a • z.2) b e) (r*x)
    ∂drawLaw E V n
  have hFi (e : Idx M n) : Integrable (F e) (mixLaw E V n) := (hOne e).1
  have hJi (e : Idx M n) : IntervalIntegrable (J e) volume 0 1 := (hOne e).2.1
  change (∫ z, ∑ e, F e z ∂mixLaw E V n) = b*∫ r in (0:ℝ)..1, ∑ e, J e r
  calc
    _ = ∑ e, ∫ z, F e z ∂mixLaw E V n := integral_finsetSum _ fun e _ => hFi e
    _ = ∑ e, b*∫ r in (0:ℝ)..1, J e r :=
      Finset.sum_congr rfl fun e _ => (hOne e).2.2
    _ = _ := by rw [intervalIntegral.integral_finsetSum (fun e _ => hJi e),Finset.mul_sum]

end TensorEngine.Programs.OuterNG.Transcript
