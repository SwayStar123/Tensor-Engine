import TensorEngine.Proofs.Programs.Measurable.IdentifyHat
import TensorEngine.Proofs.Programs.Measurable.ParamError

open MeasureTheory Finset Filter

noncomputable section

namespace TensorEngine.Programs.Measurable

open GenX (restrRow)

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ}
    {φ : (k : ℕ) → (Fin k → ℝ) → ℝ} {θ : ℕ → ℝ} {k : ℕ}

/-- At fixed horizon, triangularity transfers the input second moments to every regressor. -/
lemma eg_memLp_of_inputs (hφ : ∀ a, Measurable (φ a))
    (hi : ∀ a, MemLp (inp σ φ k a) 2 (limLaw mat tr σ φ θ k)) (j : ℕ) :
    MemLp (fun u => eg u j) 2 (limLaw mat tr σ φ θ k) := by
  let Z := zRow mat tr σ φ θ k
  have hm : Measurable Z := measurable_zRow hφ k
  have hx (a) : MemLp (fun e => inp σ φ k a (Z e)) 2 (stdPi k) := by
    have hh := hi a
    rw [limLaw_eq_map_zRow hφ] at hh
    exact (memLp_map_measure_iff hh.aestronglyMeasurable hm.aemeasurable).1 hh
  rw [limLaw_eq_map_zRow hφ, memLp_map_measure_iff (measurable_eg k j).aestronglyMeasurable hm.aemeasurable]
  change MemLp (fun e => eg (Z e) j) 2 (stdPi k)
  induction j using Nat.strong_induction_on with
  | h j ih =>
    by_cases hj : j < k
    case neg =>
      simp only [eg,dite_eq_right hj]
      exact MemLp.zero
    let ν := limLaw mat tr σ φ θ j
    let S := retained mat tr σ φ ν (cls mat tr j)
    let T := retained mat tr σ φ ν (oppClass mat tr j)
    have h₁ : MemLp (fun e => ∑ t ∈ S, cStar mat tr σ φ ν t * eg (restrRow hj.le (Z e)) t)
        2 (stdPi k) := by
      refine memLp_finsetSum _ fun t ht => ?_
      have ht' := (mem_retained_iff.1 ht).1
      simp only [eg_restrRow hj.le ht']
      exact (ih t ht').const_mul _
    have h₂ : MemLp (fun e => ∑ t ∈ T, dStar mat tr σ φ θ ν t * inp σ φ j t (restrRow hj.le (Z e)))
        2 (stdPi k) := by
      refine memLp_finsetSum _ fun t ht => ?_
      have ht' := (mem_retained_iff.1 ht).1
      simp only [← inp_restrRow hj.le ht'.le]
      exact (hx t).const_mul _
    have h₃ := (memLp_coord (⟨j,hj⟩ : Fin k)).const_mul (Real.sqrt (qStar mat tr σ φ ν))
    convert (h₁.add h₂).add h₃ using 1
    funext e
    rw [eg,dite_eq_left hj]
    exact zRow_apply e ⟨j,hj⟩

/-- Pair a square-integrable row test with the residual without any higher-moment closure. -/
private lemma integral_mul_residual {ν : Measure (Fin k → ℝ)}
    (hi : ∀ a, MemLp (inp σ φ k a) 2 ν)
    {g : (Fin k → ℝ) → ℝ} (hg : MemLp g 2 ν) (s : ℝ) :
    s * (∫ u, g u * resStar mat tr σ φ ν u ∂ν) =
      s * (∫ u, g u * inp σ φ k k u ∂ν) -
        ∑ j ∈ range k, cStar mat tr σ φ ν j * (s * ∫ u, g u * inp σ φ k j u ∂ν) := by
  let c := cStar mat tr σ φ ν
  have he (u) : g u * resStar mat tr σ φ ν u = g u * inp σ φ k k u -
      ∑ j ∈ range k, c j * (g u * inp σ φ k j u) := by
    rw [resStar,mul_sub,mul_sum]
    congr 1
    rw [sum_subset (retained_subset_range (σ := σ) (φ := φ) (ν := ν) (cls mat tr k))
      (fun j _ hj => by rw [cStar,solveMat_of_not_mem hj,zero_mul,mul_zero])]
    exact sum_congr rfl fun j _ => mul_left_comm _ _ _
  have hh (j) : Integrable (fun u => g u * inp σ φ k j u) ν := hg.integrable_mul (hi j)
  simp_rw [he]
  rw [integral_sub (hh k) (integrable_finsetSum _ fun j _ => (hh j).const_mul _),
    integral_finsetSum _ (fun j _ => (hh j).const_mul _), mul_sub, mul_sum]
  congr 1
  refine sum_congr rfl fun j _ => ?_
  rw [integral_const_mul]
  exact mul_left_comm _ _ _

/-- The seed limit is the smoothing parameter under the Gram hypotheses alone. -/
lemma coefF_of_inputs (hφ : ∀ a, Measurable (φ a))
    (hi : ∀ a, MemLp (inp σ φ k a) 2 (limLaw mat tr σ φ θ k)) :
    let ν := limLaw mat tr σ φ θ k
    coefF mat tr σ φ ν (popGram σ φ ν) (fun t a => θ k * crossGram σ φ ν t a) =
      regCoef mat tr σ φ ν (cStar mat tr σ φ ν) (dStar mat tr σ φ θ ν) := by
  intro ν
  have he (t) := integral_mul_residual (mat := mat) (tr := tr) hi (eg_memLp_of_inputs hφ hi t) (θ k)
  unfold coefF dF dStar
  congr 1
  exact congrArg (solveMat _ _) (funext fun t => (he t).symm)

end TensorEngine.Programs.Measurable
