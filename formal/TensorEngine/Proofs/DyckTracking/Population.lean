/- P479 Lemma 2: induction on the executed prefix, at the exact moving Convention II parameters, with constants
   polynomial in the size of each profile, and Lemma 2(3), the conditional expectation specified by its pairing with
   every polynomially bounded prefix test. -/
import TensorEngine.Proofs.DyckTracking.Bounds
import TensorEngine.Proofs.DyckTracking.Size

open MeasureTheory ProbabilityTheory Finset Real
open scoped Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward

variable {ι C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k t : ℕ} {U : Usage C M L}
  {N : ι → PosProfile C} {ρ : ι → ℝ}

/-- One Gaussian step whose channel constants are controlled by the size: the parametrised step with no parameters. -/
abbrev BoundedStep (U : Usage C M L) (N : ι → PosProfile C) (ρ : ι → ℝ) (k : ℕ) : Prop :=
  PStep U ρ (popW U N) (popLaws U N) (popMean U N) (popStd U N) k

/-- Population invariants, indexed by the prefix length. -/
structure Population (U : Usage C M L) (N : ι → PosProfile C) (ρ : ι → ℝ) (k : ℕ) : Prop where
  regular : RegularLaws ρ (lawsAt U N k)
  theta : Ctl ρ fun i => ‖thetaStar U (N i) k‖
  cancel : PCancellation U ρ (popW U N) (popLaws U N) k
  pivots : ∀ j < k, PivotBounds U N ρ j
  steins : ∀ j < k, ∀ t, U.Opp t j → SteinBound U N ρ j t
  steps : ∀ j < k, BoundedStep U N ρ j

/-- The inverse square root of the pivot floor is controlled by the size. -/
lemma ctl_inv_sqrt_pivotFloor {k : ℕ} (h1 : ∀ i, 1 ≤ ρ i) (hρ : ∀ i, size U k (N i) ≤ ρ i) :
    Ctl ρ fun i => (√(pivotFloor U k (N i)))⁻¹ :=
  (Ctl.size ρ fun i => zero_le_one.trans (h1 i)).mono fun i => by
    rw [abs_of_nonneg (inv_nonneg.mpr (sqrt_nonneg _)), abs_of_nonneg (zero_le_one.trans (h1 i))]
    exact inv_sqrt_pivotFloor_le_size.trans (hρ i)

variable (h : Admissible U K) (hJ : Jetted U K N)
include h hJ

omit hJ in
/-- A dead gate has zero conditional mean. -/
lemma Admissible.meanAt_zero (hk : k < K) (n : PosProfile C)
    (hg : ∀ j < K, PolyBounded (U.skeleton.freeze (moving U n) j)) (hn : pivot U n k = 0) : meanAt U n k = 0 := by
  rcases (U.partners k).eq_empty_or_nonempty with he | ⟨t,ht⟩
  · exact h.first_mean n hk he
  · have ht' := U.mem_partners.mp ht
    funext u
    rw [h.return_mean n hk ht', zero_stein h hk ht' n hg hn, zero_mul]
    rfl

omit h hJ in
/-- A vector of controlled coordinates has controlled norm. -/
lemma ctl_norm_pi (h1 : ∀ i, 1 ≤ ρ i) {n : ℕ} {x : ι → Row n} (hx : ∀ l, Ctl ρ fun i => ‖x i l‖) :
    Ctl ρ fun i => ‖x i‖ :=
  (Ctl.sum h1 univ fun l _ => hx l).mono fun i => by
    rw [abs_of_nonneg (norm_nonneg _), abs_of_nonneg (sum_nonneg fun _ _ => norm_nonneg _)]
    exact (pi_norm_le_iff_of_nonneg (sum_nonneg fun _ _ => norm_nonneg _)).mpr fun l =>
      single_le_sum (f := fun l => ‖x i l‖) (fun _ _ => norm_nonneg _) (mem_univ l)

omit h hJ in
private lemma norm_mask_le (c : C) {n : ℕ} (u : Row n) : ‖U.skeleton.mask c u‖ ≤ ‖u‖ :=
  (pi_norm_le_iff_of_nonneg (norm_nonneg _)).mpr fun j => by
    unfold VarDim.Program.mask
    split_ifs
    exacts [norm_le_pi_norm u j, by simp]

/-- The scalars written at time `k` are controlled by the size, given the earlier ones and regular laws at `k`. -/
private lemma ctl_theta_at (hg : PolyMaps U ∨ ∃ s, ∀ i, ρ i ≤ s) (h1 : ∀ i, 1 ≤ ρ i) (hreg : RegularLaws ρ (lawsAt U N k))
    (hprev : ∀ j : Fin L, U.skeleton.time j < k → Ctl ρ fun i => ‖thetaStar U (N i) k j‖) :
    Ctl ρ fun i => ‖thetaStar U (N i) k‖ := by
  refine ctl_norm_pi h1 fun j => ?_
  suffices H : ∀ m (j : Fin L), j.val = m → Ctl ρ fun i => ‖thetaStar U (N i) k j‖ from H _ j rfl
  intro m
  induction m using Nat.strong_induction_on with | _ m ih =>
  intro j hj
  rcases lt_trichotomy (U.skeleton.time j) k with hlt | heq | hgt
  · exact hprev j hlt
  · subst heq
    have hprior : Ctl ρ fun i => ‖prior j (thetaStar U (N i) (U.skeleton.time j))‖ :=
      ctl_norm_pi h1 fun l => ih l.val (hj ▸ l.isLt) (Fin.castLT l (l.isLt.trans j.isLt)) rfl
    have hI i : thetaStar U (N i) (U.skeleton.time j) j = _ := windowPopulation_instruction (moving U (N i)) j rfl
    cases hs : U.skeleton.scalar j with
    | map Φ =>
      simp only [hs] at hI
      rcases hg with hp | ⟨s, hs'⟩
      · obtain ⟨A, e, hA, hb, -⟩ := hp j Φ hs
        refine ((Ctl.const ρ A).mul h1 (((Ctl.const ρ 1).add h1 hprior).pow h1 e)).mono fun i => ?_
        rw [abs_norm, Real.norm_eq_abs, hI i]
        exact (hb _).trans (le_abs_self _)
      · obtain ⟨B, -, hB⟩ := hprior.bdd hs' h1
        obtain ⟨B', hB'⟩ := (h.map_bdd j Φ hs).bddOn (isCompact_closedBall (0 : Row j.val) B)
        refine (Ctl.const ρ B').mono fun i => ?_
        rw [abs_norm, Real.norm_eq_abs, hI i]
        exact (hB' _ (by simpa using (le_abs_self _).trans (hB i))).trans (le_abs_self _)
    | moment ψ =>
      obtain ⟨A, d, e, hA, hb⟩ := hJ.moment_bound hs
      refine ((ctl_amp h1 hprior A e).mul h1 (hreg.moments d)).mono fun i => ?_
      simp only [hs] at hI
      rw [abs_norm, Real.norm_eq_abs, hI i]
      refine le_trans ?_ (le_abs_self _)
      calc |∫ u, ψ (GenX.restrRow le_rfl (U.skeleton.mask (U.skeleton.momentClass j) u),
              prior j (thetaStar U (N i) (U.skeleton.time j))) ∂lawsAt U N (U.skeleton.time j) i|
          ≤ ∫ u, A * (2 + ‖prior j (thetaStar U (N i) (U.skeleton.time j))‖) ^ e * (1 + ‖u‖) ^ d ∂lawsAt U N (U.skeleton.time j) i := by
            refine abs_integral_le_integral_abs.trans (integral_mono_of_nonneg (ae_of_all _ fun _ => abs_nonneg _)
              ((hreg.poly i d).const_mul _) (ae_of_all _ fun u => (hb i _).trans ?_))
            refine mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) (add_le_add_right
              ((norm_restrRow_le _ _).trans (norm_mask_le _ _)) 1) d) (by positivity)
        _ = _ := integral_const_mul _ _
  · refine (Ctl.const ρ 0).mono fun i => ?_
    have hz : thetaStar U (N i) k j = 0 := windowPopulation_future_zero (moving U (N i)) j hgt
    simp [hz]

private lemma bounded_step (hk : k < K) (h1 : ∀ i, 1 ≤ ρ i) (hθ : Ctl ρ fun i => ‖thetaStar U (N i) k‖) (hρ : ∀ i, size U (k+1) (N i) ≤ ρ i)
    (hq : PivotBounds U N ρ k) (hd : ∀ t, U.Opp t k → SteinBound U N ρ k t) :
    BoundedStep U N ρ k := by
  have H : ∃ (d : ℕ) (V : ι → ℝ), 1 ≤ d ∧ Ctl ρ V ∧
      ∀ i, Osc (V i) d (transfer U (N i) k) (meanAt U (N i) k) := by
    rcases (U.partners k).eq_empty_or_nonempty with he | ⟨t,ht⟩
    · refine ⟨1, fun _ => 0, le_rfl, Ctl.const ρ 0, fun i => ?_⟩
      rw [h.first_mean (N i) hk he]
      exact ⟨measurable_const, le_rfl, fun j => by simp [transfer, transferWith, he], fun u => by simp,
        fun _ _ _ _ _ => by simp⟩
    · have ht' := U.mem_partners.mp ht
      exact return_osc h hJ hk ht' h1 hθ (fun i => (refocusSum_le_size (Nat.lt_succ_self k) ht'.1).trans (hρ i))
        (hd t ht')
  obtain ⟨d,V,hd1,hV,ho⟩ := H
  obtain ⟨hz,hpc⟩ := hq
  have hp0 (i) : 0 ≤ pivot U (N i) k := by
    rw [h.simple.pivot_eq (N i) hk]
    exact integral_nonneg fun _ => sq_nonneg _
  have hS := Ctl.sqrt h1 hpc fun i => hp0 i
  have hl := ctl_inv_sqrt_pivotFloor (U := U) (k := k+1) h1 hρ
  refine ⟨d, V, fun i => √(pivotFloor U (k+1) (N i)), fun i => √(pivot U (N i) k), hV, hS, hl,
    fun he i u a x => by simp [popMean, congrFun (h.first_mean (N i) hk he) u],
    ⟨fun i => (ho i).toPOsc fun _ => rfl, hd1, fun i => sqrt_pos.mpr pivotFloor_pos, fun i => sqrt_nonneg _,
      ?_, fun i x _ => population_step_law (P := U.skeleton) (p := moving U (N i)),
      fun i x _ => polynomial_population h.borel (hJ.growth i) hk⟩⟩
  exact hz.symm.imp (fun hp i => ⟨sqrt_pos.mpr pivotFloor_pos, fun _ _ _ => (abs_of_nonneg (sqrt_nonneg _)).le,
      fun _ _ => sqrt_le_sqrt (pivotFloor_le_pivot (Nat.lt_succ_self k) (hp i)), trivial, fun _ => measurable_const⟩)
    fun hp => ⟨fun i u a x => by simp [popMean, h.meanAt_zero hk (N i) (hJ.growth i) (hp i)], fun i a x => by simp [popStd, hp i]⟩

/-- Population cancellation, nondegeneracy and relative coefficient bounds, including the null-pivot branch. The
scalar maps either have polynomial growth or the sizes are bounded, where local boundedness controls them. -/
theorem dyck_population (hg : PolyMaps U ∨ ∃ s, ∀ i, ρ i ≤ s) (hbr : ∀ j < k, Branched U N ρ j) (hk : k ≤ K)
    (hρ : ∀ i, size U k (N i) ≤ ρ i) :
    Population U N ρ k := by
  induction k with
  | zero =>
    have he (i : ι) : lawsAt U N 0 i = Measure.dirac Fin.elim0 := rfl
    have hreg : RegularLaws ρ (lawsAt U N 0) := by
      refine ⟨fun i => polynomial_population h.borel (hJ.growth i) (Nat.zero_le K), fun p => ?_,
        fun i j => by rw [he i, he j]⟩
      refine ⟨1,0,zero_le_one,fun i => ?_⟩
      beta_reduce
      rw [he, integral_dirac, Subsingleton.elim (Fin.elim0 : Row 0) 0,
        norm_zero, add_zero, one_pow]
      simp
    exact ⟨hreg, ctl_theta_at h hJ hg (fun i => one_le_size.trans (hρ i)) hreg fun j hj => (Nat.not_lt_zero _ hj).elim,
      fun _ => ⟨0, 0, le_rfl, fun _ ht => (Nat.not_lt_zero _ ht).elim⟩,
      fun _ hj => (Nat.not_lt_zero _ hj).elim, fun _ hj => (Nat.not_lt_zero _ hj).elim,
      fun _ hj => (Nat.not_lt_zero _ hj).elim⟩
  | succ k ih =>
    have h1 i : 1 ≤ ρ i := one_le_size.trans (hρ i)
    have H := ih (fun j hj => hbr j (hj.trans (Nat.lt_succ_self k))) (Nat.le_of_succ_le hk)
      (fun i => (size_mono (Nat.le_succ k)).trans (hρ i))
    have hq := pivot_bounds h hJ hk h1 H.theta H.regular (hbr k (Nat.lt_succ_self k))
    have hd (t) (ht : U.Opp t k) := relative_bound h hJ hk ht h1 H.theta H.cancel fun i hp =>
      (one_le_size_mul_pivot (ht.1.trans (Nat.lt_succ_self k)) hp).trans
        (mul_le_mul_of_nonneg_right (hρ i) hp.le)
    have hs := bounded_step h hJ hk h1 H.theta hρ hq hd
    have hsteps : ∀ j < k + 1, BoundedStep U N ρ j := fun j hj => by
      rcases Nat.lt_succ_iff_lt_or_eq.mp hj with hj | rfl
      exacts [H.steps j hj, hs]
    have hp : ∀ j ≤ k + 1, ∀ i (x : Param 0), inside x → IsProbabilityMeasure (popLaws U N j i x) :=
      fun j hj i _ _ => population_probability h.borel (hj.trans hk)
    obtain ⟨d,V,l,S,hV,hS,hl,-,ht⟩ := id hs
    have hp' : ∀ i, IsProbabilityMeasure (lawsAt U N k i) :=
      fun i => population_probability h.borel (Nat.le_of_succ_le hk)
    have hreg := ht.regular inside_zero h1 hV hS H.regular
    refine ⟨hreg, ctl_theta_at h hJ hg h1 hreg fun j hj => ?_, pcancellation h1 hsteps hp (fun _ _ => rfl),
      fun j hj => ?_, fun j hj => ?_, hsteps⟩
    · refine H.theta.mono fun i => ?_
      rw [abs_of_nonneg (norm_nonneg _), abs_of_nonneg (norm_nonneg _)]
      have e : thetaStar U (N i) (k+1) j = thetaStar U (N i) k j :=
        windowPopulation_earlier_slot (moving U (N i)) j (Nat.lt_succ_iff.mp hj)
      rw [e]
      exact norm_le_pi_norm (thetaStar U (N i) k) j
    · rcases Nat.lt_succ_iff_lt_or_eq.mp hj with hj | rfl
      exacts [H.pivots j hj, hq]
    · rcases Nat.lt_succ_iff_lt_or_eq.mp hj with hj | rfl
      exacts [H.steins j hj, hd]

omit h hJ in
variable (U N ρ) in
/-- Backward on the whole prefix down to coordinate `t`, with oscillation at `t` bounded by the path budget. -/
abbrev Backward (k t : ℕ) (ht : t < k) : Prop := PBackward ρ (popW U N) (popLaws U N) k (t+1) ht

/-- Iterating the transition estimate costs exactly the read-path weights. -/
theorem dyck_backward (hg : PolyMaps U ∨ ∃ s, ∀ i, ρ i ≤ s) (hbr : ∀ j < k, Branched U N ρ j) (hk : k ≤ K)
    (ht : t < k) (hρ : ∀ i, size U k (N i) ≤ ρ i) :
    Backward U N ρ k t ht :=
  pbackward (fun i => one_le_size.trans (hρ i)) ht (fun _ hj => (dyck_population h hJ hg hbr hk hρ).steps _ hj)
    fun _ hj _ _ _ => population_probability h.borel (hj.trans hk)

end TensorEngine.DyckTracking
