/- Positive pivots stay separated from zero on each finite region. The minorant is
   on the completed row space, before projection onto the singular support. -/
import TensorEngine.Proofs.DyckTracking.PopShear

open MeasureTheory Finset Metric
open scoped ENNReal Matrix Classical

noncomputable section

namespace TensorEngine.DyckTracking.AllRoots

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward PathJet

variable {C ι : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k : ℕ}
  {U : Usage C M 0} {n : PosProfile C} {N : ι → PosProfile C} {a : ι → Entries k}
  {R : Row k →L[ℝ] Row k} {A D : ℝ} {W : ι → Row k ≃L[ℝ] Row k}

/-- All three controls supplied by the earlier equations. -/
structure Ready (U : Usage C M 0) (N : ι → PosProfile C) (a : ι → Entries k) (D : ℝ) : Prop where
  pos : 0 < D
  fits : ∀ i, Fits U (N i) (a i)
  box : ∀ i j r, |entry (a i) j r| ≤ D
  price : ∀ i j r, |entry (a i) j r| ≤ D * U.refocusSum (N i) j r

def predicted (U : Usage C M 0) (R : Row k →L[ℝ] Row k) (W : Row k ≃L[ℝ] Row k)
    (a : Entries k) (x : Row k) := xg U k k (R (forward (pulls U R a) (W x) k))

section Growth

variable (h : FreeReusable U K)
include h

lemma predicted_meas (hk : k < K) (R : Row k →L[ℝ] Row k) (W : Row k ≃L[ℝ] Row k) (b : Entries k) :
    Measurable (predicted U R W b) := by
  have hm (j) : Measurable (fun x => forward (pulls U R b) (W x) j) := by
    induction j with
    | zero => exact W.continuous.measurable
    | succ j ih => exact W.continuous.measurable.add ((meas_pulls h hk R b).comp ih)
  exact ((regular_xg (prefix_free h hk) R).meas k le_rfl).comp (hm k)

lemma predict_growth (hk : k < K) (hb : ∀ i j r, |entry (a i) j r| ≤ D) (hw : Envelope W A)
    (R : Row k →L[ℝ] Row k) :
    ∃ B : ℝ, 0 ≤ B ∧ ∃ p : ℕ, ∀ i x, |predicted U R (W i) (a i) x| ≤ B * (1 + ‖x‖)^p := by
  let s (ix : ι × Row k) := 1 + ‖ix.2‖
  have h1 ix : 1 ≤ s ix := one_le_one_add_norm _
  have hx : Ctl s (fun ix => ‖W ix.1 ix.2‖) := by
    refine ⟨A, 1, hw.pos.le, fun ix => ?_⟩
    rw [abs_norm, pow_one]
    exact (hw.upper _ _).trans (mul_le_mul_of_nonneg_left (le_add_of_nonneg_left zero_le_one) hw.pos.le)
  let Z (m : ℕ) (ix : ι × Row k) := forward (pulls U R (a ix.1)) (W ix.1 ix.2) m
  have hg := polynomial_xg (prefix_free h hk) R
  have hz (m) : Ctl s fun ix => ‖Z m ix‖ := by
    induction m with
    | zero => exact hx
    | succ m ih =>
      have hf : Ctl s fun ix => ‖pulls U R (a ix.1) (Z m ix)‖ := by
        refine ctl_norm_pi h1 fun j => ?_
        have hle (r) (hr : r ∈ U.partners j) :=
          (show Ctl s (fun ix => entry (a ix.1) j r) from
            (Ctl.const s D).mono fun ix => (hb _ _ _).trans (le_abs_self _)).mul h1
            (ctl_gate h1 hg ih ((U.mem_partners.mp hr).1.trans j.isLt).le)
        refine (Ctl.sum h1 _ hle).mono fun ix => ?_
        rw [abs_norm, Real.norm_eq_abs]
        exact le_rfl
      refine (hx.add h1 hf).mono fun ix => ?_
      rw [abs_norm]
      exact (norm_add_le (W ix.1 ix.2) (pulls U R (a ix.1) (Z m ix))).trans (le_abs_self _)
  obtain ⟨B, p, hB, hb⟩ := ctl_gate h1 hg (hz k) le_rfl
  exact ⟨B, hB, p, fun i x => hb (i, x)⟩

lemma Fits.predict (hk : k < K) {b : Entries k} (hb : Fits U n b) (m : PosProfile C) :
    predicted U (project U m k) (liftEquiv h hk.le n) b =ᵐ[stdPi k] xAt U n k k := by
  filter_upwards [hb.inverse h hk m] with ξ hξ
  change xg U k k (project U m k (forward (pulls U (project U m k) b) (liftEquiv h hk.le n ξ) k)) =
    inpAt U n k k (rowAt U n k ξ)
  rw [← hξ, (pulls_strict h hk m b).forward_sub, project_lifted h hk.le, inpAt_eq_xg]

lemma Ready.upper (hk : k < K) (ha : Ready U N a D)
    (hw : Envelope (fun i => liftEquiv h hk.le (N i)) A) (m : PosProfile C) :
    ∃ E, ∀ i, gramAt U (N i) k k k ≤ E := by
  obtain ⟨B, hB, p, hf⟩ := predict_growth h hk ha.box hw (project U m k)
  refine ⟨∫ x : Row k, B^2 * (1 + ‖x‖)^(p*2) ∂stdPi k, fun i => ?_⟩
  have hm : Measurable (inpAt U (N i) k k) := by
    have e : inpAt U (N i) k k = gate₀ U k := funext (inpAt_eq le_rfl)
    rw [e]
    exact h.gate_meas hk 0
  change (∫ x, inpAt U (N i) k k x * inpAt U (N i) k k x ∂lawAt U (N i) k) ≤ _
  rw [lawAt_map h hk.le, integral_map (f := fun x => inpAt U (N i) k k x * inpAt U (N i) k k x)
    (measurable_rowAt h hk.le _).aemeasurable (hm.mul hm).aestronglyMeasurable]
  refine integral_mono_of_nonneg (ae_of_all _ fun _ => mul_self_nonneg _)
    ((integrable_one_add_norm_pow_stdPi k _).const_mul _) ?_
  filter_upwards [(ha.fits i).predict h hk m] with x hx
  change xAt U (N i) k k x * xAt U (N i) k k x ≤ B^2 * (1 + ‖x‖)^(p*2)
  rw [← hx, ← sq, pow_mul, ← mul_pow]
  exact sq_le_sq.mpr ((hf i x).trans (le_abs_self _))

end Growth

section Minorant

variable (h : FreeReusable U K)
include h

omit h [Fintype C] [Nonempty C] in
private lemma positive_inf (ha : Ready U N a D) (hw : Envelope W A) (R : Row k →L[ℝ] Row k) (z : Row k) :
    0 < ⨅ i, ENNReal.ofReal (density (W i) (z - pulls U R (a i) z)) := by
  let L (j : Fin k) := ∑ r ∈ U.partners j, D * |xg U k r (R z)|
  have hL (j) : 0 ≤ L j := sum_nonneg fun _ _ => mul_nonneg ha.pos.le (abs_nonneg _)
  let T := ∑ j, L j
  have ht : 0 ≤ T := sum_nonneg fun _ _ => hL _
  have hb (i) : ‖pulls U R (a i) z‖ ≤ T := by
    refine (pi_norm_le_iff_of_nonneg ht).mpr fun j => ?_
    rw [Real.norm_eq_abs]
    unfold pulls induced
    refine (abs_sum_le_sum_abs _ _).trans (le_trans ?_ (single_le_sum (f := L) (fun _ _ => hL _) (mem_univ j)))
    exact sum_le_sum fun r _ => by
      rw [abs_mul]
      exact mul_le_mul_of_nonneg_right (ha.box _ _ _) (abs_nonneg _)
  have hA := hw.pos
  have hnn : 0 ≤ A * (‖z‖+T) := by positivity
  obtain ⟨x, _, hx⟩ := (isCompact_closedBall (0 : Row k) _).exists_isMinOn
    ⟨0, mem_closedBall_self hnn⟩ (smooth_white k).continuous.continuousOn
  refine lt_of_lt_of_le (ENNReal.ofReal_pos.mpr (mul_pos (inv_pos.mpr hA) (raw_pos k x))) (le_iInf fun i => ?_)
  refine ENNReal.ofReal_le_ofReal (mul_le_mul (hw.scale i).1 (isMinOn_iff.mp hx _ ?_) (raw_pos _ _).le
    (jac_pos _).le)
  rw [mem_closedBall_zero_iff]
  exact (hw.inv _ _).trans (mul_le_mul_of_nonneg_left
    ((norm_sub_le _ _).trans (add_le_add le_rfl (hb i))) hw.pos.le)

private lemma minorant [Countable ι] (hk : k < K) (ha : Ready U N a D)
    (hw : Envelope (fun i => liftEquiv h hk.le (N i)) A) (m : PosProfile C) :
    ∃ β : Measure (Row k), (∀ i, β ≤ lawAt U (N i) k) ∧ (∀ i, lawAt U (N i) k ≪ β) := by
  let R := project U m k
  let w (i : ι) (z : Row k) := ENNReal.ofReal (density (liftEquiv h hk.le (N i)) (z - pulls U R (a i) z))
  have hm (i) : Measurable (w i) :=
    ((density_meas _).comp (measurable_id.sub (meas_pulls h hk R (a i)))).ennreal_ofReal
  let v (z : Row k) := ⨅ i, w i z
  have he (i) : lawAt U (N i) k = (volume.withDensity (w i)).map R := by
    rw [← lawAt_lifted h hk m, (ha.fits i).law h hk m]
  refine ⟨(volume.withDensity v).map R, fun i => ?_, fun i => ?_⟩
  · rw [he]
    exact Measure.map_mono (withDensity_mono (ae_of_all _ fun z => iInf_le (fun j => w j z) i)) R.measurable
  · rw [he]
    exact ((withDensity_absolutelyContinuous _ _).trans
      (withDensity_absolutelyContinuous' (Measurable.iInf hm).aemeasurable
        (ae_of_all _ fun z => (positive_inf ha hw R z).ne'))).map R.measurable

/-- The common density minorant controls every independent block, not only
the newest residual direction. -/
lemma Ready.block [Countable ι] (hk : k < K) (ha : Ready U N a D)
    (hw : Envelope (fun i => liftEquiv h hk.le (N i)) A) (o : ι) (S : Finset ℕ) (w : Fin (2 * M))
    (hs : ∀ j ∈ S, j ≤ k ∧ cls U.skeleton.mat U.skeleton.tr j = w ∧ 0 < pivot U (N o) j) :
    ∃ δ : ℝ, 0 < δ ∧ ∀ i, ∀ v : ℕ → ℝ, δ * ∑ j ∈ S, v j ^ 2 ≤
      ∫ x, (∑ j ∈ S, v j * inpAt U (N i) k j x) ^ 2 ∂lawAt U (N i) k := by
  obtain ⟨β, hle, hac⟩ := minorant h hk ha hw (N o)
  have hint (i j l) : Integrable (fun x => xg U k j x * xg U k l x) (lawAt U (N i) k) := by
    simpa only [inpAt_eq_xg] using integrable_inp_mul (n := N i) h hk j l
  obtain ⟨δ, hδ, hd⟩ := gram_floor (s := S) (F := xg U k) (μ := fun i => lawAt U (N i) k)
    hle (fun j _ l _ => (hint o j l).mono_measure (hle o))
    (fun v hv => positive_indep (n := N o) h hk S (fun j hj => (hs j hj).1)
      (fun j hj l hl => (hs j hj).2.1.trans (hs l hl).2.1.symm)
      (fun j hj => (hs j hj).2.2) v (by
        simp only [inpAt_eq_xg]
        exact (hac o).ae_le hv))
    (fun i v => integrable_sq_sum (fun j _ l _ => hint i j l) v)
  exact ⟨δ, hδ, fun i v => by simpa only [inpAt_eq_xg] using hd i v⟩

lemma Ready.lower [Countable ι] (hk : k < K) (ha : Ready U N a D)
    (hw : Envelope (fun i => liftEquiv h hk.le (N i)) A) :
    ∃ δ : ℝ, 0 < δ ∧ ∀ i, 0 < pivot U (N i) k → δ ≤ pivot U (N i) k := by
  by_cases hh : ∃ i, 0 < pivot U (N i) k
  swap
  · exact ⟨1, one_pos, fun i hi => (hh ⟨i, hi⟩).elim⟩
  obtain ⟨o, ho⟩ := hh
  let S := insert k (prev U (N o) k)
  have hs (j) (hj : j ∈ S) : j ≤ k ∧ cls U.skeleton.mat U.skeleton.tr j =
      cls U.skeleton.mat U.skeleton.tr k ∧ 0 < pivot U (N o) j := by
    rcases mem_insert.mp hj with rfl | hj
    · exact ⟨le_rfl, rfl, ho⟩
    · obtain ⟨hlt, he, hp⟩ := (mem_keep_iff_positive h.borel (h.growth (N o)) hk).mp hj
      exact ⟨hlt.le, he, hp⟩
  obtain ⟨δ, hδ, hd⟩ := ha.block h hk hw o S _ hs
  refine ⟨δ, hδ, fun i _ => ?_⟩
  have hsum : 1 ≤ ∑ j ∈ S, resVec U (N i) k j ^ 2 := by
    simpa [resVec] using single_le_sum (f := fun j => resVec U (N i) k j ^ 2)
      (fun _ _ => sq_nonneg _) (show k ∈ S from mem_insert_self _ _)
  have hsub : insert k (prev U (N i) k) ⊆ S := by
    unfold S prev
    rw [(rigid_step h hk (N i) (N o)).2.1]
  refine (le_mul_of_one_le_right hδ.le hsum).trans ((hd i _).trans_eq ?_)
  refine integral_congr_ae (ae_of_all _ fun x => ?_)
  exact congrArg (· ^ 2) (resStar_eq_sum hsub x).symm

end Minorant
end TensorEngine.DyckTracking.AllRoots
