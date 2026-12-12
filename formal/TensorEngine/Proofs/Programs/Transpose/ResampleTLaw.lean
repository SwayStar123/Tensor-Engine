/- Exact resampling for one forward and one transposed use per matrix. -/
import TensorEngine.Proofs.Programs.General.X.FwdThenBwd

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) {n : ℕ}

variable {mat tr σ φ}
variable (hφ : ∀ k, Measurable (φ k))
include hφ

lemma measurable_partIn (k : ℕ) : Measurable (partIn mat σ φ k) := by
  unfold partIn
  refine Finset.measurable_sum (f := fun (s : Fin k) (u : Fin k → ℝ) => if mat s = mat k then inp σ φ k s u else 0)
    _ fun s _ => ?_
  by_cases h : mat (s : ℕ) = mat k
  · simp only [h, ite_true]
    exact measurable_inp σ hφ k s
  · simp only [h, ite_false]
    exact measurable_const

omit hφ in
lemma measurable_partOut (k : ℕ) : Measurable (partOut mat k) := by
  unfold partOut
  refine Finset.measurable_sum (f := fun (s : Fin k) (u : Fin k → ℝ) => if mat s = mat k then u s else 0)
    _ fun s _ => ?_
  by_cases h : mat (s : ℕ) = mat k
  · simp only [h, ite_true]
    exact measurable_pi_apply s
  · simp only [h, ite_false]
    exact measurable_const

lemma measurable_aHat_of {Ω : Type*} [MeasurableSpace Ω] {k : ℕ} {G : Ω → Fin n → Fin k → ℝ}
    (hG : Measurable G) : Measurable fun ω => aHat σ φ (G ω) := by
  unfold aHat
  exact ((Finset.measurable_sum (f := fun i ω => inp σ φ k k (G ω i) ^ 2) _ fun i _ =>
    ((measurable_inp σ hφ k k).comp ((measurable_pi_apply i).comp hG)).pow_const 2).div_const _).sqrt

lemma measurable_bHat_of {Ω : Type*} [MeasurableSpace Ω] {k : ℕ} {G : Ω → Fin n → Fin k → ℝ}
    {e : Ω → Fin n → ℝ} (hG : Measurable G) (he : Measurable e) :
    Measurable fun ω => bHat mat tr σ φ (G ω) (e ω) := by
  unfold bHat
  by_cases h : tr k = true
  · simp only [h, ite_true]
    have hGi : ∀ i, Measurable fun ω => G ω i := fun i => (measurable_pi_apply i).comp hG
    refine ((((Finset.measurable_sum (f := fun i ω => partOut mat k (G ω i) * inp σ φ k k (G ω i)) _ fun i _ =>
      ((measurable_partOut k).comp (hGi i)).mul ((measurable_inp σ hφ k k).comp (hGi i))).div_const _).sub
      ((measurable_aHat_of hφ hG).mul ((Finset.measurable_sum (f := fun i ω => partIn mat σ φ k (G ω i) * e ω i) _
        fun i _ => ((measurable_partIn hφ k).comp (hGi i)).mul ((measurable_pi_apply i).comp he)).div_const _))).div
      ((Finset.measurable_sum (f := fun i ω => partIn mat σ φ k (G ω i) ^ 2) _ fun i _ =>
        ((measurable_partIn hφ k).comp (hGi i)).pow_const 2).div_const _))
  · simp only [h]
    exact measurable_const

lemma measurable_resT : ∀ k, Measurable (resT mat tr σ φ n k)
  | 0 => measurable_const
  | k + 1 => by
      have hG : Measurable fun E : Fin n → Fin (k + 1) → ℝ => resT mat tr σ φ n k (initCol E) :=
        (measurable_resT k).comp (measurable_initCol n k)
      have hlast : Measurable fun E : Fin n → Fin (k + 1) → ℝ => fun i' => E i' (Fin.last k) :=
        measurable_pi_iff.2 fun i => (measurable_pi_apply _).comp (measurable_pi_apply i)
      have hb := measurable_bHat_of (mat := mat) (tr := tr) (σ := σ) hφ hG hlast
      have ha := measurable_aHat_of (σ := σ) hφ hG
      rw [measurable_pi_iff]
      intro i
      have hsnd : Measurable fun E : Fin n → Fin (k + 1) → ℝ =>
          bHat mat tr σ φ (resT mat tr σ φ n k (initCol E)) (fun i' => E i' (Fin.last k))
            * partIn mat σ φ k (resT mat tr σ φ n k (initCol E) i)
          + aHat σ φ (resT mat tr σ φ n k (initCol E)) * E i (Fin.last k) :=
        (hb.mul ((measurable_partIn hφ k).comp ((measurable_pi_apply i).comp hG))).add
          (ha.mul ((measurable_pi_apply _).comp (measurable_pi_apply i)))
      have hfst : Measurable fun E : Fin n → Fin (k + 1) → ℝ => resT mat tr σ φ n k (initCol E) i :=
        (measurable_pi_apply i).comp hG
      exact (Continuous.finSnoc (A := fun _ => ℝ) continuous_fst continuous_snd).measurable.comp
        (hfst.prodMk hsnd)

/-- **Exact resampling with transposes.** For programs in which every matrix is used at most once forward and at
    most once transposed (forward first), the law of the G-vars at every width n is the law of the resampled
    program `resT`. -/
theorem resampleT_law (k : ℕ) (hFB : FwdThenBwd mat tr k) :
    (matsLaw M n).map (gvarsT mat tr σ φ n k) = (Limits.weightLaw n k).map (resT mat tr σ φ n k) := by
  rw [gvarsT_eq_rowX, ← funext (resGen_fwdThenBwd mat tr σ k hFB)]
  exact GenX.resampleGen_law mat tr _ (meas_rowX hφ) k

end TensorEngine.Programs
