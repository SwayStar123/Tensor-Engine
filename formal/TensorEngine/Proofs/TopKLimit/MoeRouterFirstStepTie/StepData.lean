import TensorEngine.Proofs.TopKLimit.MoeRouterFirstStepTie.Backward
import TensorEngine.Proofs.TopKLimit.MoeRouterFirstStepTie.Coefficients
import TensorEngine.Proofs.TopKLimit.MoeRouterFirstStepTie.Comparison

open MeasureTheory ProbabilityTheory Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.TopKLimit.FirstStepTie

variable {B N n : ℕ}

theorem rms_combination_le {ι : Type*} (s : Finset ι) (c : ι → ℝ) (v : ι → Fin n → ℝ) :
    rms (fun i => ∑ j ∈ s, c j * v j i) ≤ ∑ j ∈ s, |c j| * rms (v j) := by
  simpa only [rms_smul] using rms_sum_le s (fun j i => c j * v j i)

variable {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {P : ∀ n, Measure (Ω n)}

theorem small_rms_combination {ι : Type*} (s : Finset ι)
    {c : ι → ∀ n, Ω n → ℝ} {v : ι → ∀ n, Ω n → Fin n → ℝ}
    (hc : ∀ j ∈ s, Programs.CvP P (c j) 0) (hv : ∀ j ∈ s, Tight P (fun n x => rms (v j n x))) :
    Programs.CvP P (fun n x => rms (fun i => ∑ j ∈ s, c j n x * v j n x i)) 0 := by
  have hh (j) (hj : j ∈ s) : Programs.CvP P (fun n x => |c j n x| * rms (v j n x)) 0 :=
    small_mul_tight (small_mono (hc j hj) (.of_forall fun _ _ => by rw [abs_abs])) (hv j hj)
  apply small_mono (small_sum s hh)
  refine .of_forall fun n x => ?_
  rw [abs_of_nonneg (rms_nonneg _), abs_of_nonneg (Finset.sum_nonneg fun _ _ =>
    mul_nonneg (abs_nonneg _) (rms_nonneg _))]
  exact rms_combination_le _ _ _

theorem tight_rms_combination {ι : Type*} (s : Finset ι)
    {c : ι → ∀ n, Ω n → ℝ} {v : ι → ∀ n, Ω n → Fin n → ℝ}
    (hc : ∀ j ∈ s, Tight P (c j)) (hv : ∀ j ∈ s, Tight P (fun n x => rms (v j n x))) :
    Tight P (fun n x => rms (fun i => ∑ j ∈ s, c j n x * v j n x i)) := by
  have hh (j) (hj : j ∈ s) : Tight P (fun n x => |c j n x| * rms (v j n x)) :=
    tight_mul ((hc j hj).mono (.of_forall fun _ _ => by rw [abs_abs])) (hv j hj)
  apply Tight.mono (tight_sum s hh)
  refine .of_forall fun n x => ?_
  rw [abs_of_nonneg (rms_nonneg _), abs_of_nonneg (Finset.sum_nonneg fun _ _ =>
    mul_nonneg (abs_nonneg _) (rms_nonneg _))]
  exact rms_combination_le _ _ _

theorem router_row_tight (e : Fin N) : Tight (moeLaw N) (fun n θ => rms (wQ θ e)) := by
  apply tight_rms
  apply tight_of_moment (C := 1) (fun _ => by fun_prop)
  filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
  have hnE : (n : ℝ≥0∞) ≠ 0 := by exact_mod_cast hn.ne'
  simp_rw [abs_of_nonneg (energy_nonneg _)]
  rw [lintegral_energy (by fun_prop)]
  have he (i : Fin n) : (∫⁻ θ, ENNReal.ofReal (wQ θ e i ^ 2) ∂moeLaw N n) = 1 := by
    have hQ' : MeasurePreserving (@wQ N n) (moeLaw N n) (Limits.weightLaw N n) :=
      measurePreserving_snd.comp (router_proj_preserving N n)
    have hQ : MeasurePreserving (fun θ : MoeW N n => wQ θ e i) (moeLaw N n) (gaussianReal 0 1) :=
      (measurePreserving_eval (fun _ : Fin n => gaussianReal 0 1) i).comp
        ((measurePreserving_eval (fun _ : Fin N => Programs.stdPi n) e).comp hQ')
    rw [hQ.lintegral_comp (f := fun z : ℝ => ENNReal.ofReal (z ^ 2)) (by fun_prop),
      gaussian_lintegral_sq] <;> norm_num
  simp_rw [he]
  simp [ENNReal.div_self, hnE]

/-- Multiplication of a tight vector by uniformly bounded coordinate factors. -/
theorem tight_rms_bdd_mul {a b : ∀ n, Ω n → Fin n → ℝ} {C : ℝ} (hC : 0 ≤ C)
    (hb : ∀ n x i, |b n x i| ≤ C) (ha : Tight P (fun n x => rms (a n x))) :
    Tight P (fun n x => rms (fun i => a n x i * b n x i)) := by
  apply Tight.mono (tight_mul (tight_const C) ha)
  exact .of_forall fun n x => by
    have hh := rms_mono (a := fun i => a n x i * b n x i) (b := fun i => C * a n x i)
      (fun i => by
        rw [abs_mul, abs_mul, abs_of_nonneg hC, mul_comm C]
        exact mul_le_mul_of_nonneg_left (hb n x i) (abs_nonneg _))
    simpa only [rms_smul, abs_of_nonneg (rms_nonneg _), abs_of_nonneg hC,
      abs_of_nonneg (mul_nonneg hC (rms_nonneg _))] using hh

-- All coefficients refer to the same frozen selection tuple.
variable (act dact φ dφ : ℝ → ℝ) (dl : Fin B → ℝ → ℝ) (xs : Fin B → Fin 2 → ℝ)
  (S : Fin B → Finset (Fin N)) (θ : MoeW N n)

def preFactor (b : Fin B) (j : Fin n) (l : Fin 2) : ℝ :=
  dact (moeH1 θ (xs b) j) * xs b l

def u0Grad (j : Fin n) (l : Fin 2) : ℝ :=
  ∑ b, ∑ e, (dl b 0 * gateZero (S b) e) *
    (backward act dact θ (xs b) e j * preFactor dact xs θ b j l)

def uGrad (j : Fin n) (l : Fin 2) : ℝ :=
  ∑ b, ∑ e, (routerCoeff act φ dφ (dl b) (S b) θ (xs b) e *
      (wQ θ e j * preFactor dact xs θ b j l) +
    expertCoeff act φ (dl b) (S b) θ (xs b) e *
      (backward act dact θ (xs b) e j * preFactor dact xs θ b j l))

def qGrad (e : Fin N) (j : Fin n) : ℝ :=
  ∑ b, routerCoeff act φ dφ (dl b) (S b) θ (xs b) e * moeH act θ (xs b) j

theorem qGrad_eq (hn : 0 < n) (e : Fin N) (j : Fin n) :
    (n : ℝ) * wQ (moeBatchGrad act dact φ dφ (1 / (n : ℝ)) dl xs S θ) e j =
      qGrad act φ dφ dl xs S θ e j := by
  have hne : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  simp only [moeBatchGrad, moeGrad, wQ, Finset.mul_sum, qGrad, routerCoeff]
  apply Finset.sum_congr rfl
  intro b _
  field_simp <;> ring

theorem uGrad_eq (hn : 0 < n) (j : Fin n) (l : Fin 2) :
    (n : ℝ) * wU (moeBatchGrad act dact φ dφ (1 / (n : ℝ)) dl xs S θ) j l =
      uGrad act dact φ dφ dl xs S θ j l := by
  have hne : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  simp only [moeBatchGrad, moeGrad, wU, Finset.mul_sum, uGrad, preFactor]
  apply Finset.sum_congr rfl
  intro b _
  have hn' : (n : ℝ) * (1 / (n : ℝ)) = 1 := by field_simp
  rw [mul_div_cancel₀ _ hne]
  let χ := dl b (moeOut act φ (1 / (n : ℝ)) (S b) θ (xs b))
  have hd (e : Fin N) : moeDelta2 act dact φ (1 / (n : ℝ)) (S b) θ (xs b) χ e =
      fun i => expertCoeff act φ (dl b) (S b) θ (xs b) e *
        (Ops.linearT (1 / Real.sqrt n) (wW2 θ e) (wv θ) i * dact (moeH2 act θ (xs b) e i)) := by
    funext i
    simp only [moeDelta2, Ops.linearT_smul, expertCoeff, χ]
    ring
  change moeDeltaH act dact φ dφ (1 / (n : ℝ)) (S b) θ (xs b) χ j *
      dact (moeH1 θ (xs b) j) * xs b l = _
  simp only [moeDeltaH, hn', one_mul]
  simp_rw [hd, Ops.linearT_smul]
  simp only [backward]
  simp only [Finset.sum_mul, add_mul, routerCoeff, χ]
  exact Finset.sum_congr rfl fun _ _ => by ring


abbrev Core (N n : ℕ) :=
  Input n × (Fin N → Mat n) × (Fin N → Mat n) × (Fin n → ℝ)

def coreLaw (N n : ℕ) : Measure (Core N n) :=
  (Limits.weightLaw n 2).prod ((Measure.pi fun _ : Fin N => Limits.weightLaw n n).prod
      ((Measure.pi fun _ : Fin N => Limits.weightLaw n n).prod (Programs.stdPi n)))

instance (N n : ℕ) : IsProbabilityMeasure (coreLaw N n) := by
  unfold coreLaw
  infer_instance

theorem router_last_preserving (N n : ℕ) :
    MeasurePreserving (fun θ : MoeW N n => ((θ.1, θ.2.2), θ.2.1))
      (moeLaw N n) ((coreLaw N n).prod (Limits.weightLaw N n)) := by
  let U := Limits.weightLaw n 2
  let Q := Limits.weightLaw N n
  let C := (Measure.pi fun _ : Fin N => Limits.weightLaw n n).prod
      ((Measure.pi fun _ : Fin N => Limits.weightLaw n n).prod (Programs.stdPi n))
  change MeasurePreserving (fun θ : MoeW N n => ((θ.1, θ.2.2), θ.2.1))
    (U.prod (Q.prod C)) ((U.prod C).prod Q)
  exact ((measurePreserving_prodAssoc U C Q).symm MeasurableEquiv.prodAssoc).comp
    ((MeasurePreserving.id U).prod (Measure.measurePreserving_swap (μ := Q) (ν := C)))

end TensorEngine.TopKLimit.FirstStepTie
