/- The actual population law in the full-dimensional lift. Positivity of its density
   turns the row relations into compatibility identities on the fixed support. -/
import TensorEngine.Proofs.DyckTracking.PopGaussian
import TensorEngine.Proofs.DyckTracking.PopProjection
import TensorEngine.Proofs.DyckTracking.PathBorel

open MeasureTheory Finset Filter
open scoped ENNReal Matrix

noncomputable section

namespace TensorEngine.DyckTracking.AllRoots

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward PathJet

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k : ℕ}
  {U : Usage C M 0} {n m : PosProfile C}

abbrev Entries (k : ℕ) := Fin k × Fin k → ℝ

def entry (a : Entries k) (j r : ℕ) : ℝ :=
  if hj : j < k then if hr : r < k then a (⟨j, hj⟩, ⟨r, hr⟩) else 0 else 0

def induced (U : Usage C M 0) (a : Entries k) (x : Row k) : Row k :=
  fun j => ∑ r ∈ U.partners j, entry a j r * xg U k r x

def pulls (U : Usage C M 0) (R : Row k →L[ℝ] Row k) (a : Entries k) (z : Row k) :=
  induced U a (R z)

def Fits (U : Usage C M 0) (n : PosProfile C) (a : Entries k) : Prop :=
  ∀ j < k, Normal U n j j (entry a j)

/-- Compatible tables form a fixed linear space. -/
def Respects (U : Usage C M 0) (R : Row k →L[ℝ] Row k) (a : Entries k) : Prop :=
  ∀ᵐ z ∂volume, R (pulls U R a z) = pulls U R a z

def lifted (U : Usage C M 0) (n : PosProfile C) (k : ℕ) (x : Row k) :=
  rowAt U n k x + dummy U n k x

variable {a : Entries k}

lemma map_shear {f : Row k → Row k} (hs : StrictPast f) (hm : Measurable f)
    {μ : Measure (Row k)} {w : Row k → ℝ≥0∞} (hw : Measurable w)
    (he : μ.map (fun x => x - f x) = volume.withDensity w) :
    μ = volume.withDensity (fun x => w (x - f x)) := by
  let Y := fun x => x - f x
  let Z := fun x => forward f x k
  have hY := hs.preserve hm
  have hZ (j) : Measurable (fun x => forward f x j) := by
    induction j with
    | zero => exact measurable_id
    | succ j ih => exact measurable_id.add (hm.comp ih)
  have eq (ν : Measure (Row k)) : (ν.map Y).map Z = ν := by
    rw [Measure.map_map (hZ k) hY.measurable,
      show Z ∘ Y = id from funext (hs.forward_sub), Measure.map_id]
  refine (eq μ).symm.trans (Eq.trans ?_ (eq (volume.withDensity (w ∘ Y))))
  rw [density_map volume hY.measurable hw, hY.map_eq, he]

variable (h : FreeReusable U K)
include h

lemma pulls_strict (hk : k < K) (m : PosProfile C) (a : Entries k) :
    StrictPast (pulls U (project U m k) a) := by
  intro i x y hxy
  unfold pulls induced
  refine sum_congr rfl fun r hr => congrArg _ ?_
  have hri := (U.mem_partners.mp hr).1
  refine reads_xg (prefix_free h hk) r (hri.trans i.isLt).le _ _ fun j hj => project_past j _ _ ?_
  exact fun t ht => hxy t (ht.trans_lt ((U.causal _ _ hj).1.trans hri))

lemma meas_pulls (hk : k < K) (R : Row k →L[ℝ] Row k) (a : Entries k) :
    Measurable (pulls U R a) := by
  unfold pulls induced
  refine measurable_pi_iff.mpr fun j => Finset.measurable_sum _ fun r hr => measurable_const.mul ?_
  exact (regular_xg (prefix_free h hk) R).meas r ((U.mem_partners.mp hr).1.trans j.isLt).le

lemma measurable_lifted (hk : k ≤ K) (n : PosProfile C) : Measurable (lifted U n k) := by
  have hm : Measurable (dummy U n k) := measurable_pi_iff.mpr fun j => by
    unfold dummy
    split
    exacts [measurable_pi_apply _, measurable_const]
  exact (measurable_rowAt h hk n).add hm

lemma project_lifted (hk : k ≤ K) (m n : PosProfile C) (x : Row k) :
    project U m k (lifted U n k x) = rowAt U n k x := by
  rw [project_fixed h hk m n, lifted, map_add, project_row h hk, project_dummy h hk, add_zero]

lemma Fits.form (hk : k < K) (ha : Fits U n a) :
    ∀ᵐ ξ ∂stdPi k, rowAt U n k ξ = hatMat U n k *ᵥ ξ + induced U a (rowAt U n k ξ) := by
  have hv (j : Fin k) := ((normal_stage (n := n) h hk.le j.isLt.le (j.isLt.trans hk) _).mpr
    (ha j j.isLt)).row_ae (prefix_free h hk.le) j.isLt
  filter_upwards [ae_all_iff.mpr hv] with ξ hξ
  funext j
  exact (hξ j).trans (congrArg _ (sum_congr rfl fun r _ =>
    congrArg (entry a j r * ·) (congrFun (inpAt_eq_xg (U := U) (n := n) k r) _)))

lemma Fits.inverse (hk : k < K) (ha : Fits U n a) (m : PosProfile C) :
    ∀ᵐ ξ ∂stdPi k, lifted U n k ξ - pulls U (project U m k) a (lifted U n k ξ) = liftEquiv h hk.le n ξ := by
  filter_upwards [ha.form h hk] with ξ hξ
  rw [pulls, project_lifted h hk.le, lifted, lift_apply]
  conv_lhs =>
    lhs
    lhs
    rw [hξ]
  abel

lemma Fits.law (hk : k < K) (ha : Fits U n a) (m : PosProfile C) :
    (stdPi k).map (lifted U n k) = volume.withDensity fun z =>
      ENNReal.ofReal (density (liftEquiv h hk.le n) (z - pulls U (project U m k) a z)) := by
  have hm := meas_pulls h hk (project U m k) a
  refine map_shear (μ := (stdPi k).map (lifted U n k)) (w := fun z => ENNReal.ofReal
    (density (liftEquiv h hk.le n) z)) (pulls_strict h hk m a) hm
    (density_meas (liftEquiv h hk.le n)).ennreal_ofReal ?_
  have hY : Measurable (fun z => z - pulls U (project U m k) a z) := measurable_id.sub hm
  rw [Measure.map_map hY (measurable_lifted h hk.le n)]
  exact (Measure.map_congr (ha.inverse h hk m)).trans (density_law _)

lemma Fits.respects (hk : k < K) (ha : Fits U n a) (m : PosProfile C) :
    Respects U (project U m k) a := by
  let R := project U m k
  have hm := meas_pulls h hk R a
  have hac : (volume : Measure (Row k)) ≪ (stdPi k).map (lifted U n k) := by
    rw [ha.law h hk m]
    exact withDensity_absolutelyContinuous'
      (((density_meas _).comp (measurable_id.sub hm)).ennreal_ofReal.aemeasurable)
      (ae_of_all _ fun z => (ENNReal.ofReal_pos.mpr (density_pos _ _)).ne')
  refine hac.ae_le ((ae_map_iff (measurable_lifted h hk.le n).aemeasurable
    (measurableSet_eq_fun (R.measurable.comp hm) hm)).mpr ?_)
  filter_upwards [ha.inverse h hk m] with ξ hξ
  have he : pulls U R a (lifted U n k ξ) = lifted U n k ξ - liftEquiv h hk.le n ξ := by
    rw [← hξ]
    exact (sub_sub_cancel _ _).symm
  change R (pulls U R a (lifted U n k ξ)) = _
  rw [he, map_sub]
  dsimp only [R]
  rw [project_lifted h hk.le, project_fixed h hk.le m n, project_lift h hk.le, lifted, lift_apply]
  abel

lemma lawAt_lifted (hk : k < K) (m n : PosProfile C) :
    ((stdPi k).map (lifted U n k)).map (project U m k) = lawAt U n k := by
  rw [Measure.map_map (project U m k).measurable (measurable_lifted h hk.le n),
    show project U m k ∘ lifted U n k = rowAt U n k from funext (project_lifted h hk.le m n), lawAt_map h hk.le]

end TensorEngine.DyckTracking.AllRoots
