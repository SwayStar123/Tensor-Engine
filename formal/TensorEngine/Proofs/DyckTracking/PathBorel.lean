/- The mixed support lemma at rapidly decaying hat densities. Compact cutoffs are removed
   using inverse coordinates, so the estimates never involve derivatives of the gates. -/
import TensorEngine.Proofs.DyckTracking.PathDensity
import TensorEngine.Proofs.DyckTracking.PathTail
import TensorEngine.Proofs.DyckTracking.ReuseLeast

open Finset MeasureTheory Real Filter Metric
open scoped ContDiff Topology

noncomputable section

namespace TensorEngine.DyckTracking.PathJet

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward

variable {K L M : ℕ} {C ι : Type} {U : Usage C M 0} {B : Table L} {d : Row K}
  {R : Row K →L[ℝ] Row K} {g : ℕ → Row K → ℝ} {Q : ι → Row K → ℝ} {q : Row K → ℝ}
  {α : List (Fin L)} {p : Knobs L}

private def kernelJet (U : Usage C M 0) (B : Table L) (d : Row K) (R : Row K →L[ℝ] Row K)
    (g : ℕ → Row K → ℝ) (q : Row K → ℝ) (vs : List (Knobs L)) (p : Knobs L) (z : Row K) :=
  mixed vs (fun t => integrand d q (t,encode U B R g z)) p

private lemma kernelJet_eq (hq : ContDiff ℝ ∞ q) (vs : List (Knobs L)) (p : Knobs L) (z : Row K) :
    kernelJet U B d R g q vs p z = mixed vs (q ∘ arg U B d R g z) p * g K (R z) := by
  have he : (fun t => integrand d q (t,encode U B R g z)) =
      fun t => (q ∘ arg U B d R g z) t * g K (R z) := funext fun _ => mul_comm _ _
  rw [kernelJet, he, mixed_mul_const (hq.comp (smooth_arg _ _ _ _ _ _))]

private lemma kernelJet_meas (hg : Regular R g) (hq : ContDiff ℝ ∞ q) (vs : List (Knobs L)) (p : Knobs L) :
    Measurable (kernelJet U B d R g q vs p) := by
  unfold kernelJet
  simp_rw [mixed_data]
  exact (smooth_mixed (smooth_integrand hq d) _).continuous.measurable.comp
    (measurable_const.prodMk (meas_encode hg.meas))

/-- All the listed partials are genuine derivatives, not default values at nonsmooth functions. -/
def HasJets (f : Knobs L → ℝ) : Prop :=
  ∀ (vs : List (Knobs L)) v p, HasLineDerivAt ℝ (mixed vs f) (mixed (vs ++ [v]) f p) p v

private lemma mixed_snoc (f : Knobs L → ℝ) (ls : List (Knobs L)) (v : Knobs L) :
    mixed (ls ++ [v]) f = D v (mixed ls f) := by
  induction ls generalizing f with
  | nil => rfl
  | cons a ls ih => exact ih (D a f)

section Majorant

variable (hq : Rapid Q) (hc : Compatible U B d R g) (hr : Reads U g) (hp : polynomial R g)
include hq hc hr hp

private lemma majorant (c : ℝ) (vs : List (Knobs L)) :
    ∃ b : Row K → ℝ, Integrable b volume ∧
      ∀ i p z, ‖p‖ ≤ c → ‖kernelJet U B d R g (Q i) vs p z‖ ≤ b z := by
  let n := Module.finrank ℝ (Row K) + 1
  obtain ⟨T,_,ht⟩ := tail hq hc hr hp c vs n
  have hi : Integrable (fun z : Row K => (1 + ‖z‖) ^ (-(n:ℝ))) volume :=
    integrable_one_add_norm (by simp [n])
  refine ⟨_,hi.const_mul T,fun i p z h => ?_⟩
  rw [Real.norm_eq_abs, kernelJet_eq (hq.smooth i), Real.rpow_neg (by positivity), Real.rpow_natCast,
    ← div_eq_mul_inv, le_div_iff₀ (by positivity)]
  exact ht i p z h

private lemma kernelJet_step (hg : Regular R g) (i : ι) (us : List (Knobs L)) (v t : Knobs L) :
    HasLineDerivAt ℝ (fun a => ∫ z, kernelJet U B d R g (Q i) us a z)
      (∫ z, kernelJet U B d R g (Q i) (us ++ [v]) t z) t v := by
  let J := kernelJet U B d R g (Q i)
  let T (r : ℝ) := t + r • v
  have hm (w) (a) : AEStronglyMeasurable (J w a) volume :=
    (kernelJet_meas hg (hq.smooth i) w a).aestronglyMeasurable
  obtain ⟨b,hb,hb'⟩ := majorant hq hc hr hp ‖T 0‖ us
  have hi : Integrable (J us (T 0)) volume :=
    Integrable.mono' hb (hm _ _) (ae_of_all _ fun z => hb' i _ z le_rfl)
  obtain ⟨b',hb₁,hb₁'⟩ := majorant hq hc hr hp (‖t‖+‖v‖) (us ++ [v])
  have hd (z : Row K) (r : ℝ) : HasDerivAt (fun s => J us (T s) z)
      (J (us ++ [v]) (T r) z) r := by
    let F := fun a => integrand d (Q i) (a,encode U B R g z)
    have hs : ContDiff ℝ ∞ F :=
      (smooth_integrand (hq.smooth i) d).comp (contDiff_id.prodMk contDiff_const)
    have ht : HasDerivAt T v r := by simpa [T] using ((hasDerivAt_id' r).smul_const v).const_add t
    change HasDerivAt (fun s => mixed us F (T s)) (mixed (us ++ [v]) F (T r)) r
    rw [mixed_snoc, D_eq (smooth_mixed hs us)]
    exact ((smooth_mixed hs us).differentiable (by simp) _).hasFDerivAt.comp_hasDerivAt r ht
  have hh := hasDerivAt_integral_of_dominated_loc_of_deriv_le
    (μ := (volume : Measure (Row K))) (F := fun r => J us (T r)) (F' := fun r => J (us ++ [v]) (T r))
    (closedBall_mem_nhds (0:ℝ) one_pos) (Eventually.of_forall fun _ => hm _ _) hi (hm _ _)
    (ae_of_all _ fun z r hu => hb₁' i (T r) z (by
      have h1 : ‖r‖ ≤ 1 := by simpa using hu
      exact (norm_add_le _ _).trans (add_le_add le_rfl (by
        rw [norm_smul]
        exact mul_le_of_le_one_left (norm_nonneg _) h1)))) hb₁ (ae_of_all _ fun z r _ => hd z r)
  simpa only [HasLineDerivAt, T, zero_smul, add_zero] using hh.2

private lemma mixed_mean (hg : Regular R g) (i : ι) (vs : List (Knobs L)) (p : Knobs L) :
    mixed vs (mean U B d R g (Q i)) p = ∫ z, kernelJet U B d R g (Q i) vs p z := by
  induction vs using List.reverseRecOn generalizing p with
  | nil => rfl
  | append_singleton us v ih =>
    rw [mixed_snoc, funext ih]
    exact (kernelJet_step hq hc hr hp hg i us v p).lineDeriv

/-- Absolute integrability in the inverse coordinates, including for signed weights. -/
lemma mean_integrable (hg : Regular R g) (i : ι) (p : Knobs L) :
    Integrable (fun z => g K (R z) * Q i (z - drift U B d R g p z)) volume := by
  obtain ⟨b, hb, hb'⟩ := majorant hq hc hr hp ‖p‖ []
  exact Integrable.mono' hb (kernelJet_meas hg (hq.smooth i) [] p).aestronglyMeasurable
    (ae_of_all _ fun z => hb' i p z le_rfl)

theorem hasJets_mean (hg : Regular R g) (i : ι) : HasJets (mean U B d R g (Q i)) := by
  intro vs v p
  rw [mixed_mean hq hc hr hp hg i (vs ++ [v]), funext (mixed_mean hq hc hr hp hg i vs)]
  exact kernelJet_step hq hc hr hp hg i vs v p

/-- A common jet bound on every bounded parameter set for the whole family of densities. -/
theorem response_bound (hg : Regular R g) (c : ℝ) (α : List (Fin L)) :
    ∃ T : ℝ, 0 ≤ T ∧ ∀ i p, ‖p‖ ≤ c → |response α (mean U B d R g (Q i)) p| ≤ T := by
  obtain ⟨b,hb,hb'⟩ := majorant hq hc hr hp c (source :: α.map axis)
  refine ⟨|∫ z, b z|, abs_nonneg _, fun i p h => ?_⟩
  rw [response, mixed_mean hq hc hr hp hg i, ← Real.norm_eq_abs]
  exact (norm_integral_le_of_norm_le hb (ae_of_all _ fun z => hb' i p z h)).trans (le_abs_self _)

end Majorant

/-- Borel path jets at a rapidly decaying density. -/
theorem borel_vanish (hc : Compatible U B d R g) (hr : Reads U g) (hg : Regular R g)
    (hp : polynomial R g) (hq : Rapid (fun _ : Unit => q))
    (hn : ¬ ∃ ls, Path U B d K ls ∧ ∀ i, p.2 i = 0 → ls.count i ≤ α.count i) :
    response α (mean U B d R g q) p = 0 := by
  let c (n : ℕ) : ℝ := 1 / (n+1 : ℝ)
  have hc' (n) : |c n| ≤ 1 := by
    unfold c
    rw [abs_of_pos (by positivity)]
    exact div_le_self zero_le_one (by simp)
  have hQ := rapid_trunc hq hc'
  let vs := source :: α.map axis
  obtain ⟨b,hb,hb'⟩ := majorant hQ hc hr hp ‖p‖ vs
  have ht (z : Row K) : Tendsto (fun n => kernelJet U B d R g (trunc q (c n)) vs p z) atTop
      (𝓝 (kernelJet U B d R g q vs p z)) := by
    have hlim : Tendsto (fun n => c n • arg U B d R g z p) atTop (𝓝 0) := by
      simpa using (show Tendsto c atTop (𝓝 0) from tendsto_one_div_add_atTop_nhds_zero_nat).smul
        (tendsto_const_nhds (x := arg U B d R g z p))
    apply tendsto_const_nhds.congr'
    filter_upwards [hlim.eventually (ball_mem_nhds 0 (cutoff K).rIn_pos)] with n hn
    refine mixed_congr ?_ vs
    have hu : Continuous (fun t => c n • arg U B d R g z t) := by
      have hcont := (smooth_arg U B d R g z).continuous
      fun_prop
    filter_upwards [hu.continuousAt.eventually (isOpen_ball.mem_nhds hn)] with t ht
    change g K (R z) * q (arg U B d R g z t) = g K (R z) * trunc q (c n) (arg U B d R g z t)
    rw [trunc, (cutoff K).one_of_mem_closedBall (ball_subset_closedBall ht), mul_one]
  have hlim := tendsto_integral_of_dominated_convergence b
    (fun n => (kernelJet_meas (U := U) (B := B) (d := d) hg (hQ.smooth n) vs p).aestronglyMeasurable)
    hb (fun n => ae_of_all _ fun z => hb' n _ z le_rfl) (ae_of_all _ ht)
  rw [response, mixed_mean hq hc hr hp hg ()]
  refine tendsto_nhds_unique hlim (tendsto_const_nhds.congr fun n => ?_)
  exact (borel_compact hc hr hg (hQ.smooth n) (trunc_support (by
    unfold c
    positivity))
    hn).symm.trans (mixed_mean hQ hc hr hp hg n vs p)

section Usage

variable [Fintype C] [DecidableEq C] [Nonempty C] (h : FreeReusable U (K+1))
include h

lemma reads_xg : Reads U (xg U K) := by
  intro j hj x y hxy
  rw [xg, xg, dite_eq_left hj, dite_eq_left hj]
  exact h.reads j (Nat.lt_succ_of_le hj) 0 _ _ fun i hi => hxy (Fin.castLE hj i) hi

lemma polynomial_xg (R : Row K →L[ℝ] Row K) : polynomial R (xg U K) := by
  intro j hj
  have hs : PolyBounded fun z => ‖R z‖ := by
    refine ⟨‖R‖,1,fun z => ?_⟩
    rw [abs_norm,pow_one]
    exact (R.le_opNorm _).trans (mul_le_mul_of_nonneg_left (le_add_of_nonneg_left zero_le_one) (norm_nonneg _))
  simp only [xg, dite_eq_left hj]
  exact ((h.poly j (Nat.lt_succ_of_le hj)).comp _ (norm_restrRow_le hj)).comp_norm hs

lemma regular_xg (R : Row K →L[ℝ] Row K) : Regular R (xg U K) := by
  refine ⟨fun j hj => ?_, fun b => ?_⟩
  · simp only [xg, dite_eq_left hj]
    exact ((h.gate_meas (Nat.lt_succ_of_le hj) 0).comp (GenX.measurable_restrRow hj)).comp R.measurable
  · have hb (j) (hj : j ≤ K) : ∃ A : ℝ, 0 ≤ A ∧ ∀ z, ‖z‖ ≤ b → |xg U K j (R z)| ≤ A := by
      obtain ⟨A,hA,r,hr⟩ := (polynomial_xg h R j hj).exists_nonneg
      refine ⟨A * (1 + max b 0) ^ r, by positivity, fun z hz => (hr z).trans ?_⟩
      exact mul_le_mul_of_nonneg_left
        (pow_le_pow_left₀ (by positivity) (add_le_add le_rfl (hz.trans (le_max_left _ _))) _) hA
    choose! A hA ha using hb
    refine ⟨∑ j ∈ range (K+1), A j, sum_nonneg fun j hj => hA j (Nat.le_of_lt_succ (mem_range.mp hj)),
      fun j hj z hz => (ha j hj z hz).trans ?_⟩
    exact single_le_sum (f := A) (fun l hl => hA l (Nat.le_of_lt_succ (mem_range.mp hl)))
      (mem_range.mpr (Nat.lt_succ_of_le hj))

omit h [Fintype C] [Nonempty C] in
/-- Gaussian-weighted integral of the next input for the supplied shifts. The multiplier
`c` need not normalize the weight; coordinates in the kernel of `R` are dummy slots. -/
def inputMean (U : Usage C M 0) (B : Table L) (d : Row K) (R : Row K →L[ℝ] Row K)
    (A : Row K ≃L[ℝ] Row K) (c : ℝ) (p : Knobs L) : ℝ :=
  ∫ x, xg U K K (R (forward (drift U B d R (xg U K) p) x K)) * gaussian A c x

/-- For a compatible table, a nonzero mixed derivative of the weighted input integral requires
an original read path. Every zero label on the path consumes a matching derivative. -/
theorem usage_path_jets (hc : Compatible U B d R (xg U K)) (A : Row K ≃L[ℝ] Row K) (c : ℝ) :
    HasJets (inputMean U B d R A c) ∧
    ∀ (α : List (Fin L)) (p : Knobs L),
      response α (inputMean U B d R A c) p ≠ 0 →
      ∃ ls, Path U B d K ls ∧ ∀ i, p.2 i = 0 → ls.count i ≤ α.count i := by
  have hg := regular_xg h R
  have hp := polynomial_xg h R
  have hr := reads_xg h
  have hq := rapid_gaussian A c
  have he : inputMean U B d R A c = mean U B d R (xg U K) (gaussian A c) :=
    funext fun p => (mean_eq hc hr hg.meas (hq.smooth ()).continuous.measurable p).symm
  rw [he]
  refine ⟨hasJets_mean hq hc hr hp hg (), fun α p hne => ?_⟩
  by_contra hn
  exact hne (borel_vanish hc hr hg hp hq hn)

/-- On the Taylor faces, the derivative counts bound the entire path, including repetitions. -/
theorem usage_face (hc : Compatible U B d R (xg U K)) (A : Row K ≃L[ℝ] Row K) (c : ℝ)
    (hf : Face K p α) (hn : ¬ ∃ ls, Path U B d K ls ∧ ∀ i, ls.count i ≤ α.count i) :
    response α (inputMean U B d R A c) p = 0 := by
  by_contra hne
  obtain ⟨ls,hp,hb⟩ := (usage_path_jets h hc A c).2 α p hne
  exact hn ⟨ls,hp,fun i => (hf i).elim (hb i) fun h =>
    (List.count_le_length (a := i) (l := ls)).trans (hp.length_lt.le.trans h)⟩

end Usage
end TensorEngine.DyckTracking.PathJet
