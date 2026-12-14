/- A common Gaussian reference for each positive one-dimensional section propagates exact null relations. -/
import TensorEngine.Proofs.DyckTracking.Noise
import TensorEngine.Proofs.DyckTracking.Skip

open MeasureTheory ProbabilityTheory Finset Filter Real
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k t : ℕ} {R : WithTop ℝ} {U : Usage C M}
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

/-- On a good prefix, a null section at a row of the input remains null for the next fresh Gaussian column. -/
lemma conditional_null {x : Sample U K R k} {f : Row (k+1) → ℝ} (ht : Link U k t) (ha : Admissible U K)
    (hk : k < K) (hh : ∀ j, proj x t j j ≤ 1/2) (hs : 0 < scaleHat x) (hr : Reads U outC f)
    (j : Fin (width x.i outC)) (hz : nullProbe f (focus x j) = 0) :
    ∀ᵐ z ∂stdPi (Width x.i.val), f (rows (push x z) (Fin.castLE (le_outerWidth _ outC) j)) = 0 := by
  have he := (innovation_law (P := proj x t) (project_symm _) (project_idem _) hh).2 j
  have hl := rowScale_pos hs hh j
  have hz' := gaussianReal_absolutelyContinuous' 0 one_ne_zero
    (((ENNReal.toReal_eq_zero_iff _).mp hz).resolve_right (measure_ne_top _ _))
  have h0 : ∀ᵐ y ∂γ, conditional x t f j y = 0 :=
    ae_iff.mpr (gaussian_affine_preimage_null hl.ne' hz')
  rw [← he] at h0
  have h1 := ae_of_ae_map (measurable_coord j).aemeasurable h0
  have h2 := ae_of_ae_map (measurable_innovation _).aemeasurable h1
  rw [← stdPi_map_castLE _ _ (le_outerWidth x.i.val.val outC)] at h2
  filter_upwards [ae_of_ae_map (measurable_pi_iff.mpr fun _ => measurable_pi_apply _).aemeasurable h2] with z h
  exact (on_fiber ht ha hk hh hr z j).trans h

lemma live_avoid {R : ℝ} (H : Step U K R k t) (b : Band U K R k t) : Avoids U K R (k+1) outC := by
  intro F hm hr hz
  have hn (i) : nullProbe (F i) =ᵐ[laws U K R k i] 0 := by
    filter_upwards [null_fiber H.adm H.bound i (hz i)] with u h
    have hs : 0 < scale i k := (mul_pos (by norm_num) b.low).trans_le (b.range i).1
    have h' := volume_null (u := u) (a := meanAt U i.val k u) (hm i) hs h
    unfold nullProbe
    rw [gaussianReal_absolutelyContinuous 0 one_ne_zero h']
    rfl
  have ha := H.prev.avoids outC _ (fun i => nullProbe_meas (hm i)) (fun i => nullProbe_reads (hr i)) hn
  apply high_cond
  · intro i
    apply MeasurableSet.compl
    change MeasurableSet {e : StageSeed i (k+1) | ∀ j : Fin (Width i.val), j.val < width i outC →
      F i (rows ⟨i,e⟩ j) = 0}
    rw [Set.ofPred_forall]
    refine MeasurableSet.iInter fun j => ?_
    by_cases hj : j.val < width i outC
    · simp only [hj,true_implies]
      exact ((hm i).comp ((measurable_pi_apply j).comp
        (rows_meas H.adm H.bound i))) (MeasurableSet.singleton 0)
    · simp [hj]
  intro s
  refine ⟨0,by simp,?_⟩
  filter_upwards [ha,H.ready (lt_min (by norm_num : (0:ℝ) < 1/2) b.low)] with x hy hx
  rw [ENNReal.zero_div]
  apply le_of_eq
  apply ae_iff.mp
  apply ae_all_iff.mpr
  intro j
  by_cases hj : j.val < width x.i outC
  · let i : Fin (width x.i outC) := ⟨j,hj⟩
    have hu : nullProbe (F x.i) (focus x i) = 0 :=
      ((nullProbe_reads (hr x.i)).mask _).trans (hy j hj)
    exact (conditional_null H.link H.adm H.bound (hx.half (min_le_left _ _))
      (lt_of_lt_of_le (by linarith [b.low]) (hx.band b le_rfl).2.1) (hr x.i) i hu).mono fun _ he _ => he
  · exact ae_of_all _ fun _ h => (hj h).elim

end TensorEngine.DyckTracking
