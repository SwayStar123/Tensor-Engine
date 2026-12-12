import TensorEngine.Proofs.RankFree.SpikeWitness
import TensorEngine.Proofs.RankFree.AdmissionDefs
import TensorEngine.Proofs.RankFree.ThresholdTails
import TensorEngine.Proofs.NetLaw.Lemmas

open MeasureTheory Filter Finset Topology
open scoped ENNReal Classical

noncomputable section

namespace TensorEngine.Programs.RankFree

open StableDeg (mom)
open private movingGate_plateau_band plateau_variance from TensorEngine.Proofs.RankFree.SpikeWitness

private abbrev separatingProgram := spikeProgram false 1

private lemma separating_gate (u : Row 2) (a : Row (count 1 separatingProgram.stage 2)) :
    separatingProgram.φ 2 (u,a) = u 1 := by
  change Real.sign (u 1) * |u 1| ^ (1 : ℝ) = u 1
  rw [Real.rpow_one]
  rcases lt_trichotomy (u 1) 0 with h | h | h
  · rw [Real.sign_of_neg h, abs_of_neg h]
    ring
  · simp [h]
  · simp [Real.sign_of_pos h, abs_of_pos h]

private lemma separating_inputs {n : ℕ} (W : Draw 2 n) :
    let P := separatingProgram
    let x := GenX.xin P.input (P.rows 3 n W)
    let z := GenX.gaussianColumn W 0
    x 0 = (fun _ => 1) ∧ x 1 = fun i => movingGate (z i) (avg z) := by
  dsimp only
  let P := separatingProgram
  let z := GenX.gaussianColumn W 0
  have hrows : P.rows 1 n W = fun i _ => z i := by
    funext i j
    rw [Fin.fin_one_eq_zero j]
    exact congrFun (ClipMom.gvarsT_last (mat := P.mat) (tr := P.tr) P.input (k := 0) W) i
  have hemp : P.emp (P.rows 1 n W) 0 = avg z := by
    rw [emp_eq_of_lt P _ (by decide : 0 < count 1 P.stage 1), hrows]
    rfl
  refine ⟨rfl, ?_⟩
  rw [GenX.xin, dite_eq_left (by decide : 1 ≤ 3),
    GenX.gvarsT_restrictD P.mat P.tr P.input (by decide : 1 ≤ 3) W]
  funext i
  change movingGate (P.rows 1 n W i 0) (P.emp (P.rows 1 n W) 0) = _
  rw [hemp, hrows]

private lemma separating_flat_zero : separatingProgram.dirFlat 0 := by
  intro r hr
  refine ⟨1, Rate.FastRate.mono (fun n hn => ?_) Rate.FastRate.zero⟩
  have he : {W : Draw 2 n | 1 < mom (2*r) (gsDir (cls separatingProgram.mat separatingProgram.tr)
      (GenX.xin separatingProgram.input (separatingProgram.rows 3 n W)) 0)} = ∅ := by
    apply Set.eq_empty_iff_forall_notMem.mpr
    intro W hW
    let P := separatingProgram
    let x := GenX.xin P.input (P.rows 3 n W)
    have hx : x 0 = fun _ => 1 := (separating_inputs W).1
    have hd := (replay_dir_zero (cls P.mat P.tr) x (by omega : n ≠ 0) hx).2
    have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast (show n ≠ 0 by omega)
    change 1 < mom (2*r) (gsDir (cls P.mat P.tr) x 0) at hW
    rw [hd] at hW
    simp [mom, nsmul_eq_mul, hn'] at hW
  change matsLaw 2 n {W : Draw 2 n | 1 < mom (2*r) (gsDir (cls separatingProgram.mat separatingProgram.tr)
    (GenX.xin separatingProgram.input (separatingProgram.rows 3 n W)) 0)} ≤ 0
  rw [he, measure_empty]

private lemma separating_single_pivot : separatingProgram.SinglePivot Set.univ 1 2 := by
  refine ⟨?_, ?_, ?_, Set.mem_univ _, ?_, ?_, ?_, ?_⟩
  · exact ⟨by decide, by decide⟩
  · intro j hj _
    have he : j = 0 := by omega
    exact he ▸ separating_flat_zero
  · intro j hj hj'
    omega
  · refine ⟨1, zero_lt_one, 1, zero_le_one, 0, fun u a _ => ?_⟩
    change |movingGate (eg u 0) (eg a 0)| ≤ _
    simpa only [pow_zero, mul_one, abs_of_nonneg (movingGate_bounds _ _).1] using (movingGate_bounds (eg u 0) (eg a 0)).2
  · intro j hj hj'
    omega
  · intro j l hj hj' hEdge
    have he : j = 2 := by omega
    subst j
    obtain ⟨i, _, u, θ, v, hv⟩ := hEdge
    exact (hv ((separating_gate u θ).trans (separating_gate u (Function.update θ i v)).symm)).elim
  · intro ht
    refine ⟨1, zero_lt_one, 1, zero_le_one, 0, fun u v θ _ => ?_⟩
    have hu (w : Row 2) : separatingProgram.φ 2 (w, θ) = w ⟨1,ht⟩ :=
      (separating_gate w θ).trans (by congr 1)
    simp only [hu, Function.update_self, pow_zero, one_mul]
    nlinarith [abs_nonneg (u ⟨1, ht⟩ - v)]

private lemma centered_plateau_moment {n : ℕ} {s : ℝ} (hs : 0 < s) (hs₁ : s ≤ 1/2)
    (w : Row n) (hw : ∀ i, 0 ≤ w i ∧ w i ≤ 1) (hm : avg w ≤ s^999)
    (hL : s^1001 ≤ avg (fun i => if w i = 1 then (1 : ℝ) else 0)) :
    let v : Row n := fun i => w i - avg w
    let π := √(ip v v)
    (s^991)⁻¹ ≤ mom 4 (fun i => (w i - avg w) / π) := by
  dsimp only
  let v : Row n := fun i => w i - avg w
  let π := √(ip v v)
  have hsle : s ≤ 1 := by linarith
  have hp (k : ℕ) : 0 < s^k := pow_pos hs _
  have hhalf : avg w ≤ 1/2 := hm.trans ((pow_le_pow_of_le_one hs.le hsle
    (by decide : 1 ≤ 999)).trans (by simpa only [pow_one] using hs₁))
  obtain ⟨hvar₀,hvar₁⟩ := plateau_variance w hw hhalf
  change _ ≤ ip v v at hvar₀
  change ip v v ≤ _ at hvar₁
  have hπ : 0 < π := Real.sqrt_pos.2 ((div_pos (hp 1001) (by norm_num)).trans_le (div_le_div_of_nonneg_right hL (by norm_num) |>.trans hvar₀))
  have hπ₁ : π ≤ s^499 := by
    apply le_of_pow_le_pow_left₀ (by decide : (2 : ℕ) ≠ 0) (hp _).le
    rw [show π^2 = ip v v from Real.sq_sqrt (ip_self_nonneg _), ← pow_mul]
    exact hvar₁.trans (hm.trans (pow_le_pow_of_le_one hs.le hsle (by decide : 998 ≤ 999)))
  have hq (i : Fin n) (hi : w i = 1) : (s^498)⁻¹ ≤ |v i / π| := by
    apply le_trans ?_ (le_abs_self _)
    apply (le_div_iff₀ hπ).2
    have h := mul_le_mul_of_nonneg_left hπ₁ (inv_nonneg.mpr (hp 498).le)
    have he : (s^498)⁻¹ * s^499 = s := by
      calc
        _ = (s^498)⁻¹ * (s^498 * s) := congrArg ((s^498)⁻¹ * ·) (pow_succ s 498)
        _ = _ := by rw [← mul_assoc, inv_mul_cancel₀ (hp _).ne', one_mul]
    rw [he] at h
    change _ ≤ w i - avg w
    rw [hi]
    linarith only [h, hs₁, hhalf]
  let J := avg (fun i => if w i = 1 then (1 : ℝ) else 0)
  have h : (s^1992)⁻¹ * J ≤ mom 4 (fun i => v i / π) := by
    change (s^1992)⁻¹ * J ≤ avg (fun i => |v i / π|^4)
    unfold J
    rw [← avg_mul_const]
    refine avg_le_avg fun i => ?_
    by_cases hi : w i = 1
    · rw [if_pos hi, mul_one, show 1992 = 498*4 by decide, pow_mul, ← inv_pow]
      exact pow_le_pow_left₀ (inv_nonneg.mpr (hp _).le) (hq i hi) _
    · simp [hi]
  refine le_trans ?_ ((mul_le_mul_of_nonneg_left hL (inv_nonneg.mpr (hp _).le)).trans h)
  rw [show 1992 = 1001+991 by decide, pow_add, mul_inv, mul_comm ((s^1001)⁻¹),
    mul_assoc, inv_mul_cancel₀ (hp _).ne', mul_one]

private lemma separating_flat_tail (B : ℝ) :
    Rate.ProbRate fun n => matsLaw 2 n {W | mom 4 (gsDir (cls separatingProgram.mat separatingProgram.tr)
      (GenX.xin separatingProgram.input (separatingProgram.rows 3 n W)) 1) ≤ B} := by
  let δ : ℝ := 1/2000
  let P := separatingProgram
  let z (n : ℕ) (W : Draw 2 n) := GenX.gaussianColumn W 0
  let w {n : ℕ} (v : Row n) (i : Fin n) := movingGate (v i) (avg v)
  let H (n : ℕ) : Set (Row n) := {v | (n : ℝ)^(-1/2+δ) < avg (w v) ∨
      (avg fun i => if w v i = 1 then (1 : ℝ) else 0) < (n : ℝ)^(-1/2-δ)}
  have hH (n : ℕ) : MeasurableSet (H n) := by
    have ha : Measurable (avg (n := n)) := by unfold avg; fun_prop
    have hw (i : Fin n) : Measurable (fun v : Row n => w v i) :=
      movingGate_measurable.comp ((measurable_pi_apply i).prodMk ha)
    apply MeasurableSet.union
    · exact measurableSet_lt measurable_const ((Finset.measurable_sum _ fun i _ => hw i).div_const _)
    · have hsat (i : Fin n) : Measurable (fun v : Row n => if w v i = 1 then (1 : ℝ) else 0) :=
        Measurable.ite (measurableSet_eq_fun (hw i) measurable_const) measurable_const measurable_const
      exact measurableSet_lt ((Finset.measurable_sum _ fun i _ => hsat i).div_const _) measurable_const
  have hi : Rate.ProbRate (fun n => stdPi n (H n)) :=
    movingGate_plateau_band (by norm_num [δ]) (by norm_num [δ])
  have hB : Tendsto (fun n : ℕ => (n : ℝ)^(991/2000 : ℝ)) atTop atTop :=
    (tendsto_rpow_atTop (by norm_num : (0 : ℝ) < 991/2000)).comp tendsto_natCast_atTop_atTop
  refine Rate.rateIdeal_probRate.mono_eventually (fun _ => prob_le_one) ?_ hi
  filter_upwards [eventually_gt_atTop 0,
    thresholdScale_zero.eventually (Iic_mem_nhds (by norm_num : (0 : ℝ) < 1/2)),
    hB.eventually_gt_atTop B] with n hn hs hB
  have hmp : MeasurePreserving (z n) (matsLaw 2 n) (stdPi n) :=
    ⟨GenX.measurable_gaussianColumn (0 : Fin 2), GenX.matsLaw_map_gaussianColumn (0 : Fin 2)⟩
  rw [← hmp.measure_preimage (hH n).nullMeasurableSet]
  apply measure_mono
  intro W hW
  by_contra hgood
  change z n W ∉ H n at hgood
  let s := thresholdScale n
  let y := w (z n W)
  let v : Row n := fun i => y i - avg y
  let π := √(ip v v)
  let x := GenX.xin P.input (P.rows 3 n W)
  have hM : avg y ≤ s^999 := by
    rw [thresholdScale_pow]
    have h := not_lt.mp (fun h => hgood (Or.inl h))
    norm_num [δ] at h ⊢
    exact h
  have hL : s^1001 ≤ avg (fun i => if y i = 1 then (1 : ℝ) else 0) := by
    rw [thresholdScale_pow]
    have h := not_lt.mp (fun h => hgood (Or.inr h))
    norm_num [δ] at h ⊢
    exact h
  obtain ⟨hx₀,hx₁⟩ := separating_inputs W
  have hc : cls P.mat P.tr 0 = cls P.mat P.tr 1 := by decide
  have hd₀ := (replay_dir_zero (cls P.mat P.tr) x hn.ne' hx₀).2
  have hx₁' : x 1 = y := hx₁
  have hres : gsRes (cls P.mat P.tr) x 1 = v := by
    funext i
    simp [gsRes, gsCoef, hc, hd₀, hx₁', ip, v, avg, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
  have hd : gsDir (cls P.mat P.tr) x 1 = fun i => v i / π := by
    rw [gsDir_eq, gsNrm, hres]
    funext i
    simp [π, Pi.smul_apply, smul_eq_mul, div_eq_mul_inv, mul_comm]
  have hout := centered_plateau_moment (thresholdScale_pos hn) hs y
     (fun i => movingGate_bounds _ _) hM hL
  dsimp only at hout
  rw [thresholdScale_pow, ← Real.rpow_neg (Nat.cast_nonneg n),
    show -(-(↑(991 : ℕ) : ℝ)/2000)=991/2000 by norm_num] at hout
  change mom 4 (gsDir (cls P.mat P.tr) x 1) ≤ B at hW
  rw [hd] at hW
  exact (not_lt_of_ge (hout.trans hW)) hB

/-- Single-pivot admission can hold even when an opposite direction is not flat. -/
lemma single_pivot_not_flat_instance :
    separatingProgram.SinglePivot Set.univ 1 2 ∧ ¬ separatingProgram.dirFlat 1 := by
  refine ⟨separating_single_pivot, fun h => ?_⟩
  obtain ⟨B, hB⟩ := h 2 (by decide)
  have hrate := Rate.rateIdeal_probRate.add (separating_flat_tail B) (Rate.rateIdeal_invSqRate.null hB.invSqRate)
  have hh := hrate.eventually (Iio_mem_nhds (by norm_num : (0 : ℝ≥0∞) < 1))
  obtain ⟨n,hn⟩ := hh.exists
  have he : {W : Draw 2 n | mom 4 (gsDir (cls separatingProgram.mat separatingProgram.tr)
      (GenX.xin separatingProgram.input (separatingProgram.rows 3 n W)) 1) ≤ B} ∪
      {W | B < mom 4 (gsDir (cls separatingProgram.mat separatingProgram.tr)
        (GenX.xin separatingProgram.input (separatingProgram.rows 3 n W)) 1)} = Set.univ := by
    ext W
    simp [le_or_gt]
  have hbad := measure_union_le (μ := matsLaw 2 n)
      {W : Draw 2 n | mom 4 (gsDir (cls separatingProgram.mat separatingProgram.tr)
        (GenX.xin separatingProgram.input (separatingProgram.rows 3 n W)) 1) ≤ B}
      {W | B < mom 4 (gsDir (cls separatingProgram.mat separatingProgram.tr)
        (GenX.xin separatingProgram.input (separatingProgram.rows 3 n W)) 1)}
  rw [he, measure_univ] at hbad
  exact (not_lt_of_ge hbad) hn

end TensorEngine.Programs.RankFree
