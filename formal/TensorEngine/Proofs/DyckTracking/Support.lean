/- A common Gaussian reference for each positive one-dimensional section propagates exact null relations. -/
import TensorEngine.Proofs.DyckTracking.Noise

open MeasureTheory ProbabilityTheory Finset Filter Real Matrix
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k t : ℕ} {R : WithTop ℝ} {U : Usage C M L}
local notation "outC" => U.skeleton.outputClass k

local notation "γ" => gaussianReal 0 1

def nullProbe (f : Row (k+1) → ℝ) (u : Row k) : ℝ := (γ {z | f (append u z) ≠ 0}).toReal

lemma nullProbe_meas {f : Row (k+1) → ℝ} (hf : Measurable f) : Measurable (nullProbe f) :=
  (measurable_measure_prodMk_left (ν := γ) (measurableSet_snocSet
    (hf (MeasurableSet.singleton 0).compl))).ennreal_toReal

omit [Fintype C] [DecidableEq C] [Nonempty C] in
lemma nullProbe_reads {f : Row (k+1) → ℝ} (hf : Reads U outC f) : Reads U outC (nullProbe f) := by
  intro u v huv
  have he (z) : f (append u z) = f (append v z) := by
    refine hf _ _ fun i => ?_
    cases i using Fin.lastCases with
    | last => simp [append]
    | cast j => simpa [append] using huv j
  simp only [nullProbe,he]

lemma volume_null {u : Row k} {a s : ℝ} {f : Row (k+1) → ℝ} (hf : Measurable f) (hs : 0 < s)
    (hz : ∀ᵐ z ∂γ, f (append u (a+s*z)) = 0) : volume {y | f (append u y) ≠ 0} = 0 := by
  have hm : Measurable fun y => f (append u y) :=
    hf.comp ((measurable_snoc _).comp (measurable_const.prodMk measurable_id))
  apply gaussianReal_absolutelyContinuous' a (v := (s^2).toNNReal) (by simp [hs.ne'])
  rw [← map_affine_gaussianReal, Measure.map_apply (by fun_prop) (show MeasurableSet {y | f (append u y) ≠ 0} from
    hm (MeasurableSet.singleton 0).compl)]
  exact ae_iff.mp hz

lemma rowScale_pos {x : Sample U K R k} (hs : 0 < scaleHat x) (hh : ∀ j, proj x t j j ≤ 1/2) (j) :
    0 < rowScale x t j :=
  mul_pos hs (sqrt_pos.mpr (by linarith [hh j]))

/-- A positive affine image of a standardized projected innovation avoids
any null section, also when the active window is padded with more normals. -/
lemma standardized_null {n r : ℕ} (hN : r ≤ n) {P : Matrix (Fin r) (Fin r) ℝ}
    (hs : Pᵀ = P) (hp : P * P = P) (hh : ∀ j, P j j ≤ 1/2)
    (j : Fin r) {u : Row k} {a s : ℝ} (hl : 0 < s) {f : Row (k+1) → ℝ}
    (hz : nullProbe f u = 0) :
    ∀ᵐ z ∂stdPi n, f (append u (a + s * (projStd P *ᵥ trim hN z) j)) = 0 := by
  have he := (innovation_law hs hp hh).2 j
  have hz' := gaussianReal_absolutelyContinuous' 0 one_ne_zero
    (((ENNReal.toReal_eq_zero_iff _).mp hz).resolve_right (measure_ne_top _ _))
  have h0 : ∀ᵐ y ∂γ, f (append u (a + s * y)) = 0 :=
    ae_iff.mpr (gaussian_affine_preimage_null hl.ne' hz')
  rw [← he] at h0
  have h1 := ae_of_ae_map (measurable_coord j).aemeasurable h0
  have h2 := ae_of_ae_map (measurable_innovation _).aemeasurable h1
  rw [← stdPi_map_castLE _ _ hN] at h2
  exact ae_of_ae_map (measurable_pi_iff.mpr fun _ => measurable_pi_apply _).aemeasurable h2

/-- On a good prefix, a null section at a row of the input remains null for the next fresh Gaussian column. -/
lemma conditional_null {x : Sample U K R k} {f : Row (k+1) → ℝ} (ht : Link U k t) (ha : Admissible U K)
    (hk : k < K) (hh : ∀ j, proj x t j j ≤ 1/2) (hs : 0 < scaleHat x) (hr : Reads U outC f)
    (j : Fin (width x.i outC)) (hz : nullProbe f (focus x j) = 0) :
    ∀ᵐ z ∂stdPi (Width x.i.val), f (rows (push x z) (Fin.castLE (le_outerWidth _ outC) j)) = 0 := by
  have hn := standardized_null (le_outerWidth x.i.val.val outC) (project_symm _) (project_idem _) hh j
    (a := slopeHat x t * feature U k t (thetaHat x) (focus x j)) (rowScale_pos hs hh j) hz
  exact hn.mono fun z h => (on_fiber ht ha hk hh hr z j).trans h

end TensorEngine.DyckTracking
