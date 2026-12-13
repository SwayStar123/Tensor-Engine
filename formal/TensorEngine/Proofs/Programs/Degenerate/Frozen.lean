/- The NETSOR⊤+ master theorem WITHOUT any rank or nondegeneracy hypothesis, for mean-square stable
   nonlinearities, via the frozen program (round 3).

   The frozen program reads limit moments, has the same limit and is moment-free
   (`FrozenLimit`), hence satisfies the master theorem (`Rate.Frozen` at `ProbRate`).
   On the same matrices, `Rate.frozen_feedback_prefix` accumulates column errors and
   refreshes the empirical moments. Stability along the frozen arrays suffices, under
   any matrix law with the operator-norm bound and the frozen LLN. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.Degenerate.FrozenStab
import TensorEngine.Proofs.Programs.Rate.Frozen
import TensorEngine.Proofs.Programs.Stability.OpNorm
import TensorEngine.Proofs.ProgramsAS.ExecArrays
import TensorEngine.Proofs.RankFree.RateAdapter

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.GenX

open Limits (PseudoLipschitz)

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) {φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ}

/-! ### The frozen program obeys the master theorem at every stage -/

/-- **The frozen program obeys the master theorem at every stage**, for any jointly pseudo-Lipschitz frozen program. -/
theorem good_frozen_of_jointPL (hψ : JointPL ψ) {K : ℕ} (hφF : JointPL (phiFrozen mat tr σ φ ψ K)) {k : ℕ}
    (hk : k ≤ K) :
    Good (fun n Ws => gvarsT mat tr (xM σ (phiFrozen mat tr σ φ ψ K) ψ) n k Ws)
      (zG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k)) :=
  Rate.good_frozen_I_of_jointPL mat tr σ Rate.rateIdeal_probRate hψ hφF hk

/-- The frozen program obeys the master theorem at every stage, for stable inputs and moment maps
    pseudo-Lipschitz in the row at the limit moments (no joint regularity in the moments). -/
theorem good_frozen {K : ℕ} (hφS : ∀ k < K, MsStab (φ k) (fun c : Fin k => momStar mat tr σ φ ψ K c))
    (hψS : ∀ b ≤ K, AvgStab (ψ b) (fun c : Fin b => momStar mat tr σ φ ψ K c)) {k : ℕ} (hk : k ≤ K) :
    Good (fun n Ws => gvarsT mat tr (xM σ (phiFrozen mat tr σ φ ψ K) ψ) n k Ws)
      (zG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k)) :=
  Rate.good_frozen_I mat tr σ Rate.rateIdeal_probRate (fun a ha => (hφS a ha).1)
    (fun b hb => (hψS b hb).1) hk

/-! ### Closeness to the frozen program -/

/-- The inputs at stage k < K are close in mean square when φ_k at the empirical moments on the executed rows is
    close to φ_k at the limit moments on the frozen rows; the executed program (φn, ψn) may depend on the matrices. -/
lemma msToZero_xin_close (φn ψn : ∀ n, (Idx M n → ℝ) → (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) {K k : ℕ}
    {P : (n : ℕ) → Measure (Idx M n → ℝ)} (hk : k < K)
    (h : Stab.MsToZero (fun n Ws i => φn n Ws k
      (fun c : Fin k => momF (ψn n Ws) (gvarsT mat tr (xM σ (φn n Ws) (ψn n Ws)) n k Ws) c)
      (gvarsT mat tr (xM σ (φn n Ws) (ψn n Ws)) n k Ws i) - φ k (fun c : Fin k => momStar mat tr σ φ ψ K c)
        (gvarsT mat tr (xM σ (phiFrozen mat tr σ φ ψ K) ψ) n k Ws i)) P) :
    Stab.MsToZero (fun n Ws => xin (xM σ (phiFrozen mat tr σ φ ψ K) ψ)
      (gvarsT mat tr (xM σ (phiFrozen mat tr σ φ ψ K) ψ) n k Ws) k
      - xin (xM σ (φn n Ws) (ψn n Ws)) (gvarsT mat tr (xM σ (φn n Ws) (ψn n Ws)) n k Ws) k) P := by
  refine Stab.msToZero_of_le (c := σ k ^ 2) (fun n Ws => le_of_eq ?_) h
  unfold Stab.ms
  rw [mul_div_assoc', mul_sum]
  congr 1
  refine sum_congr rfl fun j _ => ?_
  simp only [Pi.sub_apply, ProgramsAS.xin_self, phiFrozen, ite_eq_left hk]
  unfold ProgramsAS.momV
  ring

/-- **The program stays close to its frozen program up to a stage k0 ≤ K**, under any law `P` of the matrices with
    the operator-norm bound, with stability required only along the executed arrays: every G-var column below k0 is
    close in mean square and every moment below k0 converges. The executed program (φn n Ws, ψn n Ws) may depend on
    the matrices (e.g. read random scalars θ_n(Ws) → θ°); the frozen program is that of the limit (φ, ψ). -/
theorem frozen_close_upto (φn ψn : ∀ n, (Idx M n → ℝ) → (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) {K k0 : ℕ}
    {P : (n : ℕ) → Measure (Idx M n → ℝ)} (hM : Stab.OpNormBound M P) (hk0 : k0 ≤ K)
    (hψL : ∀ b ≤ k0, CvP P (fun n Ws => (∑ i, ψ b (fun c : Fin b => momStar mat tr σ φ ψ K c)
      (gvarsT mat tr (xM σ (phiFrozen mat tr σ φ ψ K) ψ) n b Ws i)) / n) (momStar mat tr σ φ ψ K b))
    (hφS : ∀ k < k0, ∀ m : (n : ℕ) → (Idx M n → ℝ) → Fin k → ℝ,
      (∀ s : Fin k, Stab.MsToZero (fun n Ws i => gvarsT mat tr (xM σ (phiFrozen mat tr σ φ ψ K) ψ) n k Ws i s
        - gvarsT mat tr (xM σ (φn n Ws) (ψn n Ws)) n k Ws i s) P) →
      (∀ b, CvP P (fun n Ws => m n Ws b) (momStar mat tr σ φ ψ K b)) →
      Stab.MsToZero (fun n Ws i => φn n Ws k (m n Ws) (gvarsT mat tr (xM σ (φn n Ws) (ψn n Ws)) n k Ws i)
        - φ k (fun c : Fin k => momStar mat tr σ φ ψ K c)
          (gvarsT mat tr (xM σ (phiFrozen mat tr σ φ ψ K) ψ) n k Ws i)) P)
    (hψS : ∀ b ≤ k0, ∀ m : (n : ℕ) → (Idx M n → ℝ) → Fin b → ℝ,
      (∀ s : Fin b, Stab.MsToZero (fun n Ws i => gvarsT mat tr (xM σ (phiFrozen mat tr σ φ ψ K) ψ) n b Ws i s
        - gvarsT mat tr (xM σ (φn n Ws) (ψn n Ws)) n b Ws i s) P) →
      (∀ c, CvP P (fun n Ws => m n Ws c) (momStar mat tr σ φ ψ K c)) →
      CvP P (fun n Ws => (∑ i, ψn n Ws b (m n Ws) (gvarsT mat tr (xM σ (φn n Ws) (ψn n Ws)) n b Ws i)) / n
        - (∑ i, ψ b (fun c : Fin b => momStar mat tr σ φ ψ K c)
          (gvarsT mat tr (xM σ (phiFrozen mat tr σ φ ψ K) ψ) n b Ws i)) / n) 0) :
    (∀ c : Fin k0, Stab.MsToZero (fun n Ws i => gvarsT mat tr (xM σ (phiFrozen mat tr σ φ ψ K) ψ) n k0 Ws i c
      - gvarsT mat tr (xM σ (φn n Ws) (ψn n Ws)) n k0 Ws i c) P) ∧
    ∀ b ≤ k0, CvP P (fun n Ws => momF (ψn n Ws) (gvarsT mat tr (xM σ (φn n Ws) (ψn n Ws)) n k0 Ws) b)
      (momStar mat tr σ φ ψ K b) := by
  let XF : InMap := xM σ (phiFrozen mat tr σ φ ψ K) ψ
  let XP : ∀ n, (Idx M n → ℝ) → InMap := fun n W => xM σ (φn n W) (ψn n W)
  let d (k n : ℕ) (W : Idx M n → ℝ) (s : Fin k) :=
    Stab.ms fun i => gvarsT mat tr XF n k W i s - gvarsT mat tr (XP n W) n k W i s
  let D (k n : ℕ) (W : Idx M n → ℝ) := ∑ s, d k n W s
  let scalars (k : ℕ) := ∀ b ≤ k, CvP P (fun n W => momF (ψn n W) (gvarsT mat tr (XP n W) n k W) b)
    (momStar mat tr σ φ ψ K b)
  have cols {k} (h : CvP P (D k) 0) (s : Fin k) : Stab.MsToZero (fun n W i =>
      gvarsT mat tr XF n k W i s - gvarsT mat tr (XP n W) n k W i s) P := by
    intro ε hε
    refine Stab.tendsto_measure_zero_of_subset' (fun n W hw => ?_) (h ε hε)
    have hle : d k n W s ≤ D k n W := single_le_sum (f := d k n W) (fun _ _ => Stab.ms_nonneg _) (mem_univ s)
    simpa only [Set.mem_ofPred_eq, sub_zero] using (le_trans hw (hle.trans (le_abs_self _)))
  suffices (∀ _ : ℕ, CvP P (D k0) 0) ∧ scalars k0 ∧ True from ⟨cols (this.1 0), this.2.1⟩
  refine Rate.frozen_feedback_prefix Rate.rateIdeal_probRate (fun _ => P) D (scalars := scalars)
    (extra := fun _ => True) (input := fun _ => True) (fun _ _ => by simp [D]) trivial ?_
    (fun _ _ _ _ _ _ _ => trivial) ?_
  · intro k hk he hm _
    obtain ⟨C, hC⟩ := hM
    have hx := msToZero_xin_close mat tr σ φn ψn (hk.trans_le hk0)
      (hφS k hk _ (cols (he 0)) fun c => hm c c.isLt.le)
    have hc := Stab.gvar_step_msApprox mat tr (fun _ _ => XF) XP (Nat.lt_succ_self k) hC
      (Stab.msApprox_zero_iff.mpr hx)
    rw [mul_zero, Stab.msApprox_zero_iff] at hc
    refine ⟨fun _ ε hε => ?_, trivial⟩
    simpa only [Rate.ProbRate, D, d, Fin.sum_univ_castSucc, gvarsT, Fin.snoc_castSucc, Fin.last, add_sub_cancel_left,
      sub_zero, abs_of_nonneg (Stab.ms_nonneg _)] using hc ε hε
  · intro k hk hs he _
    have prev (b : ℕ) (hb : b < k) := CvP.congr (fun n W =>
      ProgramsAS.momF_gvarsT_restrict mat tr σ (φn n W) (ψn n W) hb.le W b le_rfl) (hs b hb b le_rfl)
    intro b hb
    rcases hb.lt_or_eq with hb | e
    · exact prev b hb
    subst b
    have hA := hψS k hk (fun n W => ProgramsAS.momV (ψn n W) (gvarsT mat tr (XP n W) n k W))
      (cols (he 0)) fun c => prev c c.isLt
    refine CvP.congr_lim (zero_add _) (CvP.congr (fun n W => ?_) (hA.add (hψL k hk)))
    rw [sub_add_cancel, ProgramsAS.momF_self]

/-- **The program stays close to its frozen program** under any law `P` of the matrices with the operator-norm bound
    when, along the frozen program's arrays, the inputs are stable and the moments have stable averages, and the
    frozen moment averages converge to the limit moments: every G-var column is close in mean square, and every
    moment converges. -/
theorem frozen_close {K : ℕ} {P : (n : ℕ) → Measure (Idx M n → ℝ)}
    (hM : Stab.OpNormBound M P)
    (hψL : ∀ b ≤ K, CvP P (fun n Ws => (∑ i, ψ b (fun c : Fin b => momStar mat tr σ φ ψ K c)
      (gvarsT mat tr (xM σ (phiFrozen mat tr σ φ ψ K) ψ) n b Ws i)) / n) (momStar mat tr σ φ ψ K b))
    (hφS : ∀ k < K, StabAlong (fun n Ws => gvarsT mat tr (xM σ (phiFrozen mat tr σ φ ψ K) ψ) n k Ws) (φ k)
      (fun c : Fin k => momStar mat tr σ φ ψ K c) P)
    (hψS : ∀ b ≤ K, AvgStabAlong (fun n Ws => gvarsT mat tr (xM σ (phiFrozen mat tr σ φ ψ K) ψ) n b Ws) (ψ b)
      (fun c : Fin b => momStar mat tr σ φ ψ K c) P) :
    (∀ c : Fin K, Stab.MsToZero (fun n Ws i =>
      gvarsT mat tr (xM σ (phiFrozen mat tr σ φ ψ K) ψ) n K Ws i c - gvarsT mat tr (xM σ φ ψ) n K Ws i c) P) ∧
    ∀ b ≤ K, CvP P (fun n Ws => momF ψ (gvarsT mat tr (xM σ φ ψ) n K Ws) b)
      (momStar mat tr σ φ ψ K b) :=
  frozen_close_upto mat tr σ (fun _ _ => φ) (fun _ _ => ψ) hM le_rfl hψL
    (fun k hk m cols hm => hφS k hk _ m cols hm) fun b hb m cols hm => hψS b hb _ m cols hm

/-- The frozen moment averages converge to the limit moments when the frozen arrays are good and the moment
    integrands are pseudo-Lipschitz at the limit moments. -/
lemma frozen_mom_lln {K b : ℕ} {P : (n : ℕ) → Measure (Idx M n → ℝ)}
    (hG : Good (fun n Ws => gvarsT mat tr (xM σ (phiFrozen mat tr σ φ ψ K) ψ) n b Ws)
      (zG mat tr σ φ b (thetaStarG mat tr σ φ ψ K b)) P)
    (hψ : Plx (ψ b (fun c : Fin b => momStar mat tr σ φ ψ K c))) :
    CvP P (fun n Ws => (∑ i, ψ b (fun c : Fin b => momStar mat tr σ φ ψ K c)
      (gvarsT mat tr (xM σ (phiFrozen mat tr σ φ ψ K) ψ) n b Ws i)) / n) (momStar mat tr σ φ ψ K b) :=
  Rate.frozen_mom_I (I := Rate.ProbRate) mat tr σ hG hψ.pl

/-- `frozen_close` for stable nonlinearities: the frozen arrays are good under `P`, so the stability along them holds. -/
lemma frozen_close_stab {K : ℕ} {P : (n : ℕ) → Measure (Idx M n → ℝ)} [∀ n, IsProbabilityMeasure (P n)]
    (hM : Stab.OpNormBound M P)
    (hφS : ∀ k < K, MsStab (φ k) (fun c : Fin k => momStar mat tr σ φ ψ K c))
    (hψS : ∀ b ≤ K, AvgStab (ψ b) (fun c : Fin b => momStar mat tr σ φ ψ K c))
    (hG : ∀ k ≤ K, Good (fun n Ws => gvarsT mat tr (xM σ (phiFrozen mat tr σ φ ψ K) ψ) n k Ws)
      (zG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k)) P) :
    (∀ c : Fin K, Stab.MsToZero (fun n Ws i =>
      gvarsT mat tr (xM σ (phiFrozen mat tr σ φ ψ K) ψ) n K Ws i c - gvarsT mat tr (xM σ φ ψ) n K Ws i c) P) ∧
    ∀ b ≤ K, CvP P (fun n Ws => momF ψ (gvarsT mat tr (xM σ φ ψ) n K Ws) b)
      (momStar mat tr σ φ ψ K b) :=
  frozen_close mat tr σ hM
    (fun b hb => frozen_mom_lln mat tr σ (hG b hb) (LocPL.of_pl (hψS b hb).1.choose_spec.choose_spec))
    (fun k hk => (hφS k hk).2 _ _ (hG k hk.le))
    fun b hb => (hψS b hb).2 _ _ (hG b hb)

/-! ### The main theorem -/

/-- **Master theorem for NETSOR⊤+ with mean-square stable nonlinearities, no rank hypothesis, under any probability law `P` of
    the matrices** with the operator-norm bound, given that the frozen program obeys the master theorem under `P` at
    every stage. Test functions of degree 1 (pseudo-Lipschitz with p = 1) and every moment. -/
theorem master_frozen_of_good {K : ℕ} (P : (n : ℕ) → Measure (Idx M n → ℝ)) [∀ n, IsProbabilityMeasure (P n)]
    (hM : Stab.OpNormBound M P)
    (hφS : ∀ k < K, MsStab (φ k) (fun c : Fin k => momStar mat tr σ φ ψ K c))
    (hψS : ∀ b ≤ K, AvgStab (ψ b) (fun c : Fin b => momStar mat tr σ φ ψ K c))
    (hG : ∀ k ≤ K, Good (fun n Ws => gvarsT mat tr (xM σ (phiFrozen mat tr σ φ ψ K) ψ) n k Ws)
      (zG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k)) P) :
    (∀ (f : (Fin K → ℝ) → ℝ) (L : ℝ), PseudoLipschitz f L 1 → ∀ ε : ℝ, 0 < ε →
      Tendsto (fun n => P n {Ws | ε ≤ |(∑ i, f (gvarsT mat tr (xM σ φ ψ) n K Ws i)) / n
          - ∫ ξ, f (zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) ξ) ∂(stdPi K)|}) atTop (𝓝 0)) ∧
    (∀ b ≤ K, ∀ ε : ℝ, 0 < ε →
      Tendsto (fun n => P n {Ws | ε ≤ |momF ψ (gvarsT mat tr (xM σ φ ψ) n K Ws) b
          - momStar mat tr σ φ ψ K b|}) atTop (𝓝 0)) := by
  obtain ⟨hcl, hm⟩ := frozen_close_stab mat tr σ hM hφS hψS hG
  refine ⟨fun f L hf ε hε => ?_, fun b hb ε hε => hm b hb ε hε⟩
  exact Stab.avg_limit_transfer (fun n Ws => gvarsT mat tr (xM σ (phiFrozen mat tr σ φ ψ K) ψ) n K Ws) (fun n Ws => gvarsT mat tr (xM σ φ ψ) n K Ws) hcl
    _ ((hG K le_rfl).2 (fun u => ‖u‖ ^ 2) 1 1 Stab.pseudoLipschitz_normSq) hf _ ((hG K le_rfl).2 f L 1 hf) ε hε

/-- **Master theorem for NETSOR⊤+ with mean-square stable nonlinearities, no rank hypothesis.** Test functions of
    degree 1 (pseudo-Lipschitz with p = 1) and every moment. -/
theorem netsorGenM_master_frozen {K : ℕ}
    (hφS : ∀ k < K, MsStab (φ k) (fun c : Fin k => momStar mat tr σ φ ψ K c))
    (hψS : ∀ b ≤ K, AvgStab (ψ b) (fun c : Fin b => momStar mat tr σ φ ψ K c)) :
    (∀ (f : (Fin K → ℝ) → ℝ) (L : ℝ), PseudoLipschitz f L 1 → ∀ ε : ℝ, 0 < ε →
      Tendsto (fun n => matsLaw M n {Ws | ε ≤ |(∑ i, f (gvarsT mat tr (xM σ φ ψ) n K Ws i)) / n
          - ∫ ξ, f (zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) ξ) ∂(stdPi K)|}) atTop (𝓝 0)) ∧
    (∀ b ≤ K, ∀ ε : ℝ, 0 < ε →
      Tendsto (fun n => matsLaw M n {Ws | ε ≤ |momF ψ (gvarsT mat tr (xM σ φ ψ) n K Ws) b
          - momStar mat tr σ φ ψ K b|}) atTop (𝓝 0)) :=
  master_frozen_of_good mat tr σ (fun n => matsLaw M n) (Stab.opNormBound_holds M) hφS hψS fun _ hk =>
    good_frozen mat tr σ hφS hψS hk

/-- **Averages of nonlinearities of the moments and the row**: for F with stable averages at the limit moments,
    (1/n) Σ_i F(m; g_i) → E F(m*; Z) in probability, m the empirical moments. -/
theorem master_frozen_avg {K : ℕ}
    (hφS : ∀ k < K, MsStab (φ k) (fun c : Fin k => momStar mat tr σ φ ψ K c))
    (hψS : ∀ b ≤ K, AvgStab (ψ b) (fun c : Fin b => momStar mat tr σ φ ψ K c))
    {F : (Fin K → ℝ) → (Fin K → ℝ) → ℝ} (hF : AvgStab F (fun c : Fin K => momStar mat tr σ φ ψ K c)) :
    ∀ ε : ℝ, 0 < ε → Tendsto (fun n => matsLaw M n {Ws | ε ≤ |(∑ i, F
        (fun c : Fin K => momF ψ (gvarsT mat tr (xM σ φ ψ) n K Ws) c) (gvarsT mat tr (xM σ φ ψ) n K Ws i)) / n
      - ∫ ξ, F (fun c : Fin K => momStar mat tr σ φ ψ K c)
          (zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) ξ) ∂(stdPi K)|}) atTop (𝓝 0) := by
  obtain ⟨hcl, hm⟩ := frozen_close_stab mat tr σ (Stab.opNormBound_holds M) hφS hψS fun _ hk =>
    good_frozen mat tr σ hφS hψS hk
  have hG := good_frozen mat tr σ hφS hψS (le_refl K)
  have hA := hF.2 _ _ hG (fun n Ws => gvarsT mat tr (xM σ φ ψ) n K Ws)
    (fun n Ws (c : Fin K) => momF ψ (gvarsT mat tr (xM σ φ ψ) n K Ws) c) hcl fun c => hm c c.isLt.le
  exact CvP.congr_lim (zero_add _) (CvP.congr (fun n Ws => sub_add_cancel _ _)
    (hA.add (hG.cvp (LocPL.of_pl hF.1.choose_spec.choose_spec))))

/-! ### Moment maps cut at the horizon

The moment map at the horizon K (and beyond) is read by no instruction; cutting it to 0 changes no G-var, no moment
below K and no limit, so the master theorems hold without its stability. -/

/-- The moment maps cut to 0 from the horizon K on. -/
def psiCut (ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) (K : ℕ) : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ :=
  fun b m u => if b < K then ψ b m u else 0

section Cut

variable {K : ℕ}

lemma thetaStar_psiCut {k : ℕ} (hk : k ≤ K) :
    thetaStarG mat tr σ φ (psiCut ψ K) K k = thetaStarG mat tr σ φ ψ K k :=
  thetaStarG_congr_at mat tr σ K k fun a ha _ => ⟨rfl, (if_pos (lt_of_lt_of_le ha hk)).symm⟩

lemma momStar_psiCut {b : ℕ} (hb : b < K) : momStar mat tr σ φ (psiCut ψ K) K b = momStar mat tr σ φ ψ K b := by
  unfold momStar
  rw [thetaStar_psiCut mat tr σ hb.le]
  simp only [psiCut, if_pos hb]

lemma momStar_psiCut_vec {k : ℕ} (hk : k ≤ K) :
    (fun c : Fin k => momStar mat tr σ φ (psiCut ψ K) K c) = fun c : Fin k => momStar mat tr σ φ ψ K c :=
  funext fun c => momStar_psiCut mat tr σ (lt_of_lt_of_le c.isLt hk)

lemma gvarsT_psiCut {n : ℕ} (Ws : Idx M n → ℝ) :
    gvarsT mat tr (xM σ φ (psiCut ψ K)) n K Ws = gvarsT mat tr (xM σ φ ψ) n K Ws ∧
      ∀ b < K, momF (psiCut ψ K) (gvarsT mat tr (xM σ φ (psiCut ψ K)) n K Ws) b
        = momF ψ (gvarsT mat tr (xM σ φ ψ) n K Ws) b :=
  gvarsT_moment_congr mat tr σ φ ψ φ (psiCut ψ K) K Ws fun _ hk _ => ⟨rfl, (if_pos hk).symm⟩

lemma avgStab_psiCut (hψS : ∀ b < K, AvgStab (ψ b) (fun c : Fin b => momStar mat tr σ φ ψ K c)) :
    ∀ b ≤ K, AvgStab (psiCut ψ K b) (fun c : Fin b => momStar mat tr σ φ (psiCut ψ K) K c) := by
  intro b hb
  rcases hb.lt_or_eq with hb | rfl
  · rw [momStar_psiCut_vec mat tr σ hb.le]
    exact avgStab_congr (hψS b hb) fun _ _ => (if_pos hb).symm
  · exact avgStab_congr avgStab_const_zero fun _ _ => (if_neg (lt_irrefl _)).symm

lemma phiS_psiCut (hφS : ∀ k < K, MsStab (φ k) (fun c : Fin k => momStar mat tr σ φ ψ K c)) :
    ∀ k < K, MsStab (φ k) (fun c : Fin k => momStar mat tr σ φ (psiCut ψ K) K c) := fun k hk => by
  simpa only [momStar_psiCut_vec mat tr σ hk.le] using hφS k hk

/-- `netsorGenM_master_frozen` with no condition on the moment map at the horizon; moments below it. -/
theorem netsorGenM_master_frozen_lt
    (hφS : ∀ k < K, MsStab (φ k) (fun c : Fin k => momStar mat tr σ φ ψ K c))
    (hψS : ∀ b < K, AvgStab (ψ b) (fun c : Fin b => momStar mat tr σ φ ψ K c)) :
    (∀ (f : (Fin K → ℝ) → ℝ) (L : ℝ), PseudoLipschitz f L 1 → ∀ ε : ℝ, 0 < ε →
      Tendsto (fun n => matsLaw M n {Ws | ε ≤ |(∑ i, f (gvarsT mat tr (xM σ φ ψ) n K Ws i)) / n
          - ∫ ξ, f (zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) ξ) ∂(stdPi K)|}) atTop (𝓝 0)) ∧
    (∀ b < K, ∀ ε : ℝ, 0 < ε →
      Tendsto (fun n => matsLaw M n {Ws | ε ≤ |momF ψ (gvarsT mat tr (xM σ φ ψ) n K Ws) b
          - momStar mat tr σ φ ψ K b|}) atTop (𝓝 0)) := by
  have h := netsorGenM_master_frozen mat tr σ (ψ := psiCut ψ K) (phiS_psiCut mat tr σ hφS)
    (avgStab_psiCut mat tr σ hψS)
  have hg : ∀ n (Ws : Idx M n → ℝ), gvarsT mat tr (xM σ φ (psiCut ψ K)) n K Ws = gvarsT mat tr (xM σ φ ψ) n K Ws :=
    fun n Ws => (gvarsT_psiCut mat tr σ Ws).1
  refine ⟨fun f L hf ε hε => ?_, fun b hb ε hε => ?_⟩
  · have h1 := h.1 f L hf ε hε
    simp only [hg, thetaStar_psiCut mat tr σ (le_refl K)] at h1
    exact h1
  · rw [← momStar_psiCut mat tr σ hb]
    refine (h.2 b hb.le ε hε).congr' (Eventually.of_forall fun n => ?_)
    congr 1
    ext Ws
    simp only [Set.mem_setOf_eq]
    rw [(gvarsT_psiCut mat tr σ Ws).2 b hb]

/-- `master_frozen_avg` with no condition on the moment map at the horizon. -/
theorem master_frozen_avg_lt
    (hφS : ∀ k < K, MsStab (φ k) (fun c : Fin k => momStar mat tr σ φ ψ K c))
    (hψS : ∀ b < K, AvgStab (ψ b) (fun c : Fin b => momStar mat tr σ φ ψ K c))
    {F : (Fin K → ℝ) → (Fin K → ℝ) → ℝ} (hF : AvgStab F (fun c : Fin K => momStar mat tr σ φ ψ K c)) :
    ∀ ε : ℝ, 0 < ε → Tendsto (fun n => matsLaw M n {Ws | ε ≤ |(∑ i, F
        (fun c : Fin K => momF ψ (gvarsT mat tr (xM σ φ ψ) n K Ws) c) (gvarsT mat tr (xM σ φ ψ) n K Ws i)) / n
      - ∫ ξ, F (fun c : Fin K => momStar mat tr σ φ ψ K c)
          (zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) ξ) ∂(stdPi K)|}) atTop (𝓝 0) := by
  intro ε hε
  have h := master_frozen_avg mat tr σ (ψ := psiCut ψ K) (phiS_psiCut mat tr σ hφS) (avgStab_psiCut mat tr σ hψS)
    (F := F) (by simpa only [momStar_psiCut_vec mat tr σ (le_refl K)] using hF) ε hε
  rw [momStar_psiCut_vec mat tr σ (le_refl K), thetaStar_psiCut mat tr σ (le_refl K)] at h
  refine h.congr' (Eventually.of_forall fun n => ?_)
  congr 1
  ext Ws
  simp only [Set.mem_setOf_eq]
  have hm : (fun c : Fin K => momF (psiCut ψ K) (gvarsT mat tr (xM σ φ (psiCut ψ K)) n K Ws) c)
      = fun c : Fin K => momF ψ (gvarsT mat tr (xM σ φ ψ) n K Ws) c :=
    funext fun c => (gvarsT_psiCut mat tr σ Ws).2 c c.isLt
  rw [hm, (gvarsT_psiCut mat tr σ Ws).1]

end Cut

end TensorEngine.Programs.GenX
