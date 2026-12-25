/- P484 (48): the local sampling event, uniform over the whole parameter cube of a parametrised test. -/
import TensorEngine.Proofs.DyckTracking.Fluctuation
import TensorEngine.Proofs.DyckTracking.Noise

open MeasureTheory ProbabilityTheory Finset Filter Real
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward Matrix

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k t : ℕ} {R : WithTop ℝ} {U : Usage C M L}
local notation "outC" => U.skeleton.outputClass k
local notation "γ" => gaussianReal 0 1

variable {p q : ℕ} {A : ℝ} {F : Row (k+1) → Jet p}

/-- The test jet on the fresh Gaussian of one active row, at the fitted mean and the row scale. -/
def branch (x : Sample U K R k) (t : ℕ) (F : Row (k+1) → Jet p) (j : Fin (width x.i outC)) (y : ℝ) : Jet p :=
  F (append (focus x j) (slopeHat x t * feature U k t (thetaHat x) (focus x j) + rowScale x t j * y))

/-- The pointwise majorant of every mask of a parametrised test reading class `a`. -/
def dom (U : Usage C M L) (a : C) (A : ℝ) (q : ℕ) (u : Row k) : ℝ := A * energy U a q u

lemma dom_test {r : ℕ} (hA : 0 ≤ A) : Test (k := r) U outC A q (dom (k := r) U outC A q) := by
  refine ⟨fun u v h => ?_, ?_, fun u => ?_⟩
  · have e : U.skeleton.mask outC u = U.skeleton.mask outC v := by
      funext i
      unfold VarDim.Program.mask
      split_ifs with hi
      exacts [h i hi, rfl]
    simp only [dom, DyckTracking.energy, e]
  · exact measurable_const.mul ((measurable_const.add (measurable_mask (P := U.skeleton) outC).norm).pow_const _)
  · unfold dom DyckTracking.energy
    rw [abs_of_nonneg (by positivity)]
    exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity)
      (add_le_add le_rfl (norm_window_mask_le _ _)) _) hA

lemma family_branch (x : Sample U K R k) (hF : PFam A q F) (hr : ∀ a y, inside y → Reads U outC fun u => F u a y)
    (j : Fin (width x.i outC)) :
    Family (branch x t F j) (conditional x t (dom U outC A q) j) where
  meas a := by
    have h1 : Measurable fun z : ℝ × Param p => append (focus x j)
        (slopeHat x t * feature U k t (thetaHat x) (focus x j) + rowScale x t j * z.1) :=
      (measurable_snoc k).comp ((measurable_const (a := focus x j)).prodMk
        ((measurable_const (a := slopeHat x t * feature U k t (thetaHat x) (focus x j))).add
          ((measurable_const (a := rowScale x t j)).mul measurable_fst)))
    exact (hF.meas a).comp (h1.prodMk measurable_snd)
  ac y := (hF.reg _).along
  bound y a z hz := by
    have h := hF.growth (U.skeleton.mask outC
        (append (focus x j) (slopeHat x t * feature U k t (thetaHat x) (focus x j) +
      rowScale x t j * y))) a z hz
    rw [(hr a z hz).mask] at h
    exact h

/-- The projected average of a cube family is bounded on the cube for every fixed noise. -/
lemma fieldAvg_bdd {n : ℕ} {P : Matrix (Fin n) (Fin n) ℝ} {G : Fin n → ℝ → Jet p} {D : Fin n → ℝ → ℝ}
    (h : ∀ i, Family (G i) (D i)) (hi : ∀ i, Integrable (D i) γ) (e : Fin n → ℝ) :
    BddAbove (Set.range fun w : {w : Param p // inside w} => |fieldAvg P G e (base p) w|) := by
  refine ⟨(n : ℝ)⁻¹ * ∑ i, (D i ((projStd P *ᵥ e) i) + ∫ y, D i y ∂γ), ?_⟩
  rintro _ ⟨w, rfl⟩
  have hb (i) : |G i ((projStd P *ᵥ e) i) (base p) w.1 - ∫ y, G i y (base p) w.1 ∂γ| ≤
      D i ((projStd P *ᵥ e) i) + ∫ y, D i y ∂γ := by
    refine (abs_sub _ _).trans (add_le_add ((h i).bound _ _ _ w.2) ?_)
    exact (abs_integral_le_integral_abs).trans
      (integral_mono_of_nonneg (Filter.Eventually.of_forall fun _ => abs_nonneg _)
      (hi i) (Filter.Eventually.of_forall fun y => (h i).bound y _ _ w.2))
  show |(n : ℝ)⁻¹ * ∑ i, (G i ((projStd P *ᵥ e) i) (base p) w.1 - ∫ y, G i y (base p) w.1 ∂γ)| ≤ _
  rw [abs_mul, abs_of_nonneg (inv_nonneg.mpr (Nat.cast_nonneg n))]
  exact mul_le_mul_of_nonneg_left ((abs_sum_le_sum_abs _ _).trans (sum_le_sum fun i _ => hb i))
    (inv_nonneg.mpr (Nat.cast_nonneg n))

/-- (48) at one step: the empirical step error of a parametrised test is at most `η` times the CLT floor,
uniformly on the cube, off an event of probability `(boundedCost/η^(4s) + tailCost M/η²)/m^s`. -/
theorem local_floor (ht : Link U k t) (ha : Admissible U K) (hk : k < K) {x : Sample U K R k}
    (hF : PFam A q F) (hr : ∀ a y, inside y → Reads U outC fun u => F u a y) (hlev : ∀ j, proj x t j j ≤ 1/2)
    {s m : ℕ} (hm : 0 < m) {η Mo : ℝ} (hη : 0 < η)
    (hM : ∑ j, ∫ y, conditional x t (dom U outC A q) j y ^ (4*s+4) ∂γ ≤ width x.i outC * Mo) :
    stdPi (Width x.i.val) {z | η * √((m : ℝ) / width x.i outC) ≤
        ⨆ y : {y : Param p // inside y}, |emp (push x z) outC (fun u => F u (base p) y) -
          predict x t (fun u => F u (base p) y)|} ≤
      ENNReal.ofReal ((boundedCost p (2*s) / η^(4*s) + tailCost p * Mo / η^2) / m^s) := by
  have hn : 0 < width x.i outC := x.i.val.property outC
  have hN := le_outerWidth x.i.val.val outC
  have hA := hF.nonneg
  have fam := fun j => family_branch (t := t) x hF hr j
  have H := projected_floor (P := proj x t) (project_symm _) (project_idem _) hlev hn hm
    (G := branch x t F) (D := conditional x t (dom U outC A q)) (M := Mo)
    fam (fun j => conditional_meas (dom_test hA).meas x t j) s
    (fun j => conditional_lp (dom_test hA) x t j _) hM hη
  have hset : {z | η * √((m : ℝ) / width x.i outC) ≤
        ⨆ y : {y : Param p // inside y}, |emp (push x z) outC (fun u => F u (base p) y) -
          predict x t (fun u => F u (base p) y)|} =
      (fun z i => z (Fin.castLE hN i)) ⁻¹' {e | η * √((m : ℝ) / width x.i outC) ≤
        ⨆ y : {y : Param p // inside y}, |fieldAvg (proj x t) (branch x t F) e (base p) y|} := by
    ext z
    simp only [Set.mem_setOf_eq, Set.mem_preimage]
    refine Iff.of_eq (congrArg _ (congrArg iSup (funext fun y => ?_)))
    exact congrArg abs (centered_fiber ht ha hk hlev (hr (base p) y y.2) z)
  rw [hset]
  refine (Measure.le_map_apply (measurable_pi_iff.mpr fun _ => measurable_pi_apply _).aemeasurable _).trans ?_
  rw [stdPi_map_castLE]
  exact H

/-- `local_floor` with its moment input supplied by raw bounds on the fitted shift and scale and the empirical
energy. -/
theorem local_floor_energy (ht : Link U k t) (ha : Admissible U K) (hk : k < K) {x : Sample U K R k}
    (hF : PFam A q F) (hr : ∀ a y, inside y → Reads U outC fun u => F u a y) (hlev : ∀ j, proj x t j j ≤ 1/2)
    {s m d : ℕ} (hm : 0 < m) {η V a S E : ℝ} (hη : 0 < η) (hd : 1 ≤ d) (hV : 0 ≤ V)
    (hv : ∀ u, |feature U k t (thetaHat x) u| ≤ V * (1 + ‖u‖)^d) (hsl : |slopeHat x t| ≤ a)
    (hs : ∀ j, 0 ≤ rowScale x t j ∧ rowScale x t j ≤ S)
    (hE : emp x outC (energy U outC ((4*s+4)*d*q)) ≤ E) :
    stdPi (Width x.i.val) {z | η * √((m : ℝ) / width x.i outC) ≤
        ⨆ y : {y : Param p // inside y}, |emp (push x z) outC (fun u => F u (base p) y) -
          predict x t (fun u => F u (base p) y)|} ≤
      ENNReal.ofReal ((boundedCost p (2*s) / η^(4*s) +
        tailCost p * (rawMoment A a V S q (4*s+4) * E) / η^2) / m^s) := by
  have hA := hF.nonneg
  refine local_floor ht ha hk hF hr hlev hm hη ?_
  refine le_trans (le_of_eq (sum_congr rfl fun j _ => integral_congr_ae (Filter.Eventually.of_forall fun y => ?_)))
    (conditional_moment_raw (p := q) hA (dom_test hA) hd hV hv hsl hs (4*s+4) hE)
  have h0 : 0 ≤ conditional x t (dom U outC A q) j y := by
    unfold conditional dom DyckTracking.energy
    positivity
  show conditional x t (dom U outC A q) j y ^ (4*s+4) = _
  rw [abs_of_nonneg h0]

end TensorEngine.DyckTracking
