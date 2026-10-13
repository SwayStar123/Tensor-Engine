/- An RMS norm after a Gaussian projection keeps the query row's conditional second-moment matrix scalar (claim
   `contract_init_forward`, the query row's hypothesis).

   Given the input x, the row z = W x of a Gaussian projection has iid N(0, v) coordinates (v = k² |x|²): its law is
   invariant under every coordinate sign flip and every coordinate permutation. A map y of the row that commutes with
   those (the RMS norm with a uniform gain does: its mean square is invariant) therefore has second-moment matrix
   E[y y^T] = m I:

   * a sign flip of coordinate c negates y_c and fixes the others, so E[y_c y_c'] = -E[y_c y_c'] = 0 for c ≠ c';
   * the swap of c and c' exchanges y_c and y_c', so E[y_c²] = E[y_c'²] (= m).

   A per-coordinate gain commutes with sign flips but not with permutations: its diagonal need not be constant. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.AttnCond.Gaussian

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false

open MeasureTheory ProbabilityTheory Finset

namespace TensorEngine

open Ops

/-- Negate coordinate c. -/
def flipCoord {d : ℕ} (c : Fin d) (z : Fin d → ℝ) : Fin d → ℝ := fun i => if i = c then -z i else z i

/-- iid centred Gaussian coordinates: the law is invariant under a sign flip of one coordinate. -/
theorem map_flipCoord {d : ℕ} (v : NNReal) (c : Fin d) :
    (Measure.pi fun _ : Fin d => gaussianReal 0 v).map (flipCoord c)
      = Measure.pi fun _ : Fin d => gaussianReal 0 v := by
  have h := Measure.pi_map_pi (μ := fun _ : Fin d => gaussianReal 0 v)
    (f := fun i (x : ℝ) => if i = c then -x else x)
    (fun i => by
      by_cases h : i = c <;> simp [h] <;> first | exact measurable_neg.aemeasurable | exact aemeasurable_id)
  refine h.trans ?_
  congr 1
  funext i
  by_cases hi : i = c
  · simp [hi, gaussianReal_map_neg]
  · simp [hi]

/-- iid coordinates: the law is invariant under a permutation of the coordinates. -/
theorem map_permCoord {d : ℕ} (v : NNReal) (σ : Equiv.Perm (Fin d)) :
    (Measure.pi fun _ : Fin d => gaussianReal 0 v).map (fun z i => z (σ i))
      = Measure.pi fun _ : Fin d => gaussianReal 0 v := by
  have hmp := measurePreserving_piCongrLeft (fun _ : Fin d => gaussianReal 0 v) σ.symm
  have hfun : (fun (z : Fin d → ℝ) i => z (σ i)) = MeasurableEquiv.piCongrLeft (fun _ : Fin d => ℝ) σ.symm := by
    funext z i
    rw [MeasurableEquiv.coe_piCongrLeft]
    have := Equiv.piCongrLeft_apply_apply (fun _ : Fin d => ℝ) σ.symm z (σ i)
    simpa using this.symm
  rw [hfun]
  exact hmp.map_eq

/-- **A flip-and-permutation-equivariant map of an iid centred Gaussian row has a scalar second-moment matrix.** -/
theorem gaussian_equivariant_isotropy {d : ℕ} (v : NNReal) (y : (Fin d → ℝ) → Fin d → ℝ)
    (hy : ∀ c, Measurable fun z => y z c)
    (yflip : ∀ c z, y (flipCoord c z) = flipCoord c (y z))
    (yperm : ∀ (σ : Equiv.Perm (Fin d)) z, y (fun i => z (σ i)) = fun i => y z (σ i)) (c c' : Fin d) :
    ∫ z, y z c * y z c' ∂(Measure.pi fun _ : Fin d => gaussianReal 0 v)
      = if c = c' then (∑ c'', ∫ z, y z c'' ^ 2 ∂(Measure.pi fun _ : Fin d => gaussianReal 0 v)) / d else 0 := by
  set μ := Measure.pi fun _ : Fin d => gaussianReal 0 v with hμ
  have coord : ∀ i : Fin d, Measurable fun z : Fin d → ℝ => z i := fun i => measurable_pi_apply i
  have hflipm : ∀ c, Measurable (flipCoord (d := d) c) := fun c => by
    unfold flipCoord
    refine measurable_pi_iff.2 fun i => ?_
    by_cases h : i = c
    · simpa [h] using coord c
    · simpa [h] using coord i
  have hpermm : ∀ σ : Equiv.Perm (Fin d), Measurable fun (z : Fin d → ℝ) i => z (σ i) := fun σ =>
    measurable_pi_iff.2 fun i => coord (σ i)
  have hdiag : ∀ c c', ∫ z, y z c ^ 2 ∂μ = ∫ z, y z c' ^ 2 ∂μ := by
    intro c c'
    have h := integral_map (μ := μ) (hpermm (Equiv.swap c c')).aemeasurable
      (f := fun z => y z c ^ 2) (((hy c).pow_const 2).aestronglyMeasurable)
    rw [hμ, map_permCoord] at h
    rw [h]
    refine integral_congr_ae (ae_of_all _ fun z => ?_)
    simp only [yperm, Equiv.swap_apply_left]
  by_cases hcc : c = c'
  · subst hcc
    simp only [if_true]
    have hd : 0 < d := Fin.pos c
    have : ∀ c'', ∫ z, y z c'' ^ 2 ∂μ = ∫ z, y z c ^ 2 ∂μ := fun c'' => hdiag c'' c
    simp only [this, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    have : (d : ℝ) ≠ 0 := by exact_mod_cast hd.ne'
    field_simp
  · simp only [hcc, if_false]
    have h := integral_map (μ := μ) (hflipm c).aemeasurable
      (f := fun z => y z c * y z c') ((hy c).mul (hy c')).aestronglyMeasurable
    rw [hμ, map_flipCoord] at h
    have h2 : ∫ z, y (flipCoord c z) c * y (flipCoord c z) c' ∂μ = -∫ z, y z c * y z c' ∂μ := by
      rw [← integral_neg]
      refine integral_congr_ae (ae_of_all _ fun z => ?_)
      simp only [yflip, flipCoord]
      simp [Ne.symm hcc]
    rw [hμ] at h2
    linarith

/-- The RMS norm with a uniform gain commutes with sign flips and coordinate permutations. -/
theorem rmsnormGain_equivariant {d : ℕ} (eps γ : ℝ) :
    (∀ (c : Fin d) z, Ops.rmsnormGain eps (fun _ => γ) (flipCoord c z) = flipCoord c (Ops.rmsnormGain eps (fun _ => γ) z)) ∧
    (∀ (σ : Equiv.Perm (Fin d)) z, Ops.rmsnormGain eps (fun _ => γ) (fun i => z (σ i))
        = fun i => Ops.rmsnormGain eps (fun _ => γ) z (σ i)) := by
  constructor
  · intro c z
    funext i
    have hms : meanSquare d (flipCoord c z) = meanSquare d z := by
      rw [meanSquare_eq, meanSquare_eq]
      congr 1
      refine Finset.sum_congr rfl fun j _ => ?_
      unfold flipCoord
      split_ifs <;> ring
    rw [rmsnormGain_apply, hms]
    have hr : flipCoord c (Ops.rmsnormGain eps (fun _ => γ) z) i
        = if i = c then -(Ops.rmsnormGain eps (fun _ => γ) z i) else Ops.rmsnormGain eps (fun _ => γ) z i := rfl
    rw [hr, rmsnormGain_apply]
    unfold flipCoord
    split_ifs <;> ring
  · intro σ z
    funext i
    have hms : meanSquare d (fun i => z (σ i)) = meanSquare d z := by
      rw [meanSquare_eq, meanSquare_eq]
      congr 1
      exact Equiv.sum_comp σ (fun j => z j ^ 2)
    rw [rmsnormGain_apply, rmsnormGain_apply, hms]

/-- **A Gaussian row through an RMS norm with a uniform gain has second-moment matrix m I** (the query row of the
    score claim after a qk-norm), with m = (1/d) Σ_c E y_c². -/
theorem rms_gaussian_row_isotropy {d : ℕ} (v : NNReal) (eps γ : ℝ) (c c' : Fin d) :
    ∫ z, Ops.rmsnormGain eps (fun _ => γ) z c * Ops.rmsnormGain eps (fun _ => γ) z c'
        ∂(Measure.pi fun _ : Fin d => gaussianReal 0 v)
      = if c = c' then (∑ c'', ∫ z, Ops.rmsnormGain eps (fun _ => γ) z c'' ^ 2
          ∂(Measure.pi fun _ : Fin d => gaussianReal 0 v)) / d else 0 := by
  have hy : ∀ c : Fin d, Measurable fun z : Fin d → ℝ => Ops.rmsnormGain eps (fun _ => γ) z c := fun c => by
    have : (fun z : Fin d → ℝ => Ops.rmsnormGain eps (fun _ => γ) z c)
        = fun z => z c / Real.sqrt ((∑ j, z j ^ 2) / d + eps) * γ := by
      funext z; rw [rmsnormGain_apply, meanSquare_eq]
    rw [this]
    refine ((measurable_pi_apply c).div ?_).mul_const _
    exact (Finset.measurable_sum _ fun j _ => (measurable_pi_apply j).pow_const 2).div_const _ |>.add_const _ |>.sqrt
  obtain ⟨hf, hp⟩ := rmsnormGain_equivariant (d := d) eps γ
  exact gaussian_equivariant_isotropy v _ hy hf hp c c'

/-- The Gaussian projection of a fixed input u followed by the RMS norm (uniform gain): the row's second-moment matrix
    over the weights is (m I) with m = (1/d) Σ_c E y_c² ≤ γ². This is the query row's hypothesis of
    `contract_init_forward` at a qk-normed query, for every input (v = kq² |u|²). -/
theorem qknorm_row_isotropy (d n : ℕ) (kq eps γ : ℝ) (u : Fin n → ℝ) (c c' : Fin d) :
    ∫ W, Ops.rmsnormGain eps (fun _ => γ) (Ops.linear kq W u) c * Ops.rmsnormGain eps (fun _ => γ) (Ops.linear kq W u) c'
        ∂(Limits.weightLaw d n)
      = if c = c' then (∑ c'', ∫ W, Ops.rmsnormGain eps (fun _ => γ) (Ops.linear kq W u) c'' ^ 2
          ∂(Limits.weightLaw d n)) / d else 0 := by
  set v : NNReal := (kq ^ 2 * ∑ l, u l ^ 2).toNNReal with hvdef
  have hmap := Limits.map_linear_gaussian (m := d) kq u
  rw [← hvdef] at hmap
  have hmeas : Measurable (fun W : Fin d → Fin n → ℝ => Ops.linear kq W u) := by
    have : (fun W : Fin d → Fin n → ℝ => Ops.linear kq W u) = fun W i => (∑ j, W i j * u j) * kq := by
      funext W i; simp [linear_apply]
    rw [this]; fun_prop
  have hyc : ∀ c : Fin d, Measurable fun z : Fin d → ℝ => Ops.rmsnormGain eps (fun _ => γ) z c := fun c => by
    have : (fun z : Fin d → ℝ => Ops.rmsnormGain eps (fun _ => γ) z c)
        = fun z => z c / Real.sqrt ((∑ j, z j ^ 2) / d + eps) * γ := by
      funext z; rw [rmsnormGain_apply, meanSquare_eq]
    rw [this]
    refine ((measurable_pi_apply c).div ?_).mul_const _
    exact (Finset.measurable_sum _ fun j _ => (measurable_pi_apply j).pow_const 2).div_const _ |>.add_const _ |>.sqrt
  have transfer : ∀ f : (Fin d → ℝ) → ℝ, Measurable f →
      ∫ W, f (Ops.linear kq W u) ∂(Limits.weightLaw d n)
        = ∫ z, f z ∂(Measure.pi fun _ : Fin d => gaussianReal 0 v) := by
    intro f hf
    have h := integral_map (μ := Limits.weightLaw d n) hmeas.aemeasurable (f := f) hf.aestronglyMeasurable
    rw [hmap] at h
    exact h.symm
  have e1 := transfer (fun z => Ops.rmsnormGain eps (fun _ => γ) z c * Ops.rmsnormGain eps (fun _ => γ) z c')
    ((hyc c).mul (hyc c'))
  have e2 : ∀ c'', ∫ W, Ops.rmsnormGain eps (fun _ => γ) (Ops.linear kq W u) c'' ^ 2 ∂(Limits.weightLaw d n)
      = ∫ z, Ops.rmsnormGain eps (fun _ => γ) z c'' ^ 2 ∂(Measure.pi fun _ : Fin d => gaussianReal 0 v) :=
    fun c'' => transfer (fun z => Ops.rmsnormGain eps (fun _ => γ) z c'' ^ 2) ((hyc c'').pow_const 2)
  simp only at e1
  rw [e1]
  simp_rw [e2]
  exact rms_gaussian_row_isotropy v eps γ c c'

end TensorEngine
