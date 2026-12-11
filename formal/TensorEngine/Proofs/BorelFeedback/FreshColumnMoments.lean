-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.Stage
import TensorEngine.Proofs.Programs.Measurable.CondFluct
import TensorEngine.Proofs.Programs.Measurable.Design
import TensorEngine.Proofs.Programs.Measurable.PolyClass

open Finset MeasureTheory ProbabilityTheory
open scoped ENNReal Matrix

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs
open TensorEngine.Programs.Measurable

/-- A fixed power of the fresh iid Gaussian column has a uniform empirical moment cutoff. -/
lemma iid_gaussian_power_cutoff (p : ℕ) :
    ∃ C : ℝ, 0 ≤ C ∧ Rate.FastRate fun n => stdPi n {e | C ≤ avg (fun i => |e i|^p)} := by
  let μ := ∫ z : ℝ, |z|^p ∂gaussianReal 0 1
  have hμ : 0 ≤ μ := integral_nonneg fun _ => by positivity
  refine ⟨μ+1,by linarith,fun s => ?_⟩
  let M := ∫ z : ℝ, |(|z|^p)|^(4*s+4) ∂gaussianReal 0 1
  refine ⟨ENNReal.ofReal (concG s M 1),ENNReal.ofReal_ne_top,fun n hn => ?_⟩
  let G : Fin n → ℝ → ℝ := fun _ z => |z|^p
  have hG (i : Fin n) : Measurable (G i) := by dsimp [G]; fun_prop
  have hLp (i : Fin n) : MemLp (G i) (4*s+4 : ℕ) (gaussianReal 0 1) := by
    apply memLp_of_le (hG i) (C := 1) (p := p)
    intro z
    change |(|z|^p)| ≤ 1*(1+|z|)^p
    rw [abs_of_nonneg (pow_nonneg (abs_nonneg z) p), one_mul]
    exact pow_le_pow_left₀ (abs_nonneg z) (by linarith) p
  have hM : avg (fun i => ∫ x, |G i x|^(4*s+4) ∂gaussianReal 0 1) ≤ M := by
    change winAvg n (fun _ : Fin n => M) ≤ M
    rw [winAvg_const (by omega) le_rfl]
  have h' := stdPi_projected_le (P := (0 : Matrix (Fin n) (Fin n) ℝ)) (by simp) (by simp)
    (fun _ => by norm_num) s hG hLp one_pos (le_refl n) hM
  have hId : projStd (0 : Matrix (Fin n) (Fin n) ℝ) = 1 := by
    have hs : projScale (0 : Matrix (Fin n) (Fin n) ℝ) = 1 := by
      funext i
      simp [projScale]
    simp [projStd,hs]
  rw [hId] at h'
  have hsub : {e : Row n | μ+1 ≤ avg (fun i => |e i|^p)} ⊆
      {e | 1 ≤ |avg (fun i => G i (((1 : Matrix (Fin n) (Fin n) ℝ) *ᵥ e) i) -
        ∫ x, G i x ∂gaussianReal 0 1)|} := by
    intro e he
    simp only [Set.mem_setOf_eq, Matrix.one_mulVec, G]
    change 1 ≤ |winAvg n (fun i => |e i|^p - μ)|
    rw [winAvg_sub, winAvg_const (by omega : 0 < n) le_rfl]
    have hdev : μ+1 ≤ winAvg n (fun i => |e i|^p) := he
    exact (by linarith : 1 ≤ winAvg n (fun i => |e i|^p)-μ).trans (le_abs_self _)
  exact ((measure_mono hsub).trans h').trans_eq (Rate.ofReal_div_pow _ (by omega) _)

/-- The fresh last column of a standard Gaussian prefix array has the standard column law. -/
lemma weightLaw_map_last_column (n k : ℕ) :
    (Limits.weightLaw n (k+1)).map (fun E i => E i (Fin.last k)) = stdPi n := by
  have hm : Measurable (fun E : Fin n → Row (k+1) => fun i => E i (Fin.last k)) :=
    measurable_pi_iff.2 fun i => (measurable_pi_apply _).comp (measurable_pi_apply i)
  rw [weightLaw_eq_snocCol,Measure.map_map hm (measurable_snocCol n k)]
  rw [show (fun E : Fin n → Row (k+1) => fun i => E i (Fin.last k)) ∘ snocCol =
      (Prod.snd : (Fin n → Row k) × Row n → Row n) by
    funext p i
    simp [snocCol],Measure.map_snd_prod,measure_univ,one_smul]

lemma fresh_column_power_cutoff (k p : ℕ) :
    ∃ C : ℝ, 0 ≤ C ∧ resRate (k := k+1) fun n => {E |
      C ≤ avg (fun i => |E i (Fin.last k)|^p)} := by
  obtain ⟨C,hC,h⟩ := iid_gaussian_power_cutoff p
  refine ⟨C,hC,Rate.FastRate.mono ?_ h⟩
  intro n _
  let F (E : Fin n → Row (k+1)) : Row n := fun i => E i (Fin.last k)
  have hm : Measurable F :=
    measurable_pi_iff.2 fun i => (measurable_pi_apply _).comp (measurable_pi_apply i)
  have hle := Measure.le_map_apply (μ := Limits.weightLaw n (k+1)) hm.aemeasurable
    {e : Row n | C ≤ avg (fun i => |e i|^p)}
  rwa [show (Limits.weightLaw n (k+1)).map F = stdPi n from weightLaw_map_last_column n k] at hle

end TensorEngine.BorelFeedback
