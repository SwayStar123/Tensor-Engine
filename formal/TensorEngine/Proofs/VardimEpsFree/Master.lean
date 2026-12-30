import TensorEngine.Proofs.VardimEpsFree.Localization
import TensorEngine.Proofs.VardimEpsFree.Vectors
import TensorEngine.Proofs.Programs.Muon.Limit
import TensorEngine.Proofs.Programs.Univ.Layered.Tail

open MeasureTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.VardimReal

open Programs

variable {C : Type} [DecidableEq C] {T : ℕ}

/-- P71 (6.4) permits any positive real power of the executed vector. -/
def empiricalAbsPower (S : Spec C) (N : C → ℕ) (W : WIdx S N → ℝ) (k : ℕ) (q : ℝ) : ℝ :=
  (∑ i, |outVec S N W k i| ^ q) / N (S.outputClass k)

/-- The power uses the scaled nonlinear vector actually passed to the matrix. -/
def empiricalInputAbsPower (S : Spec C) (N : C → ℕ) (W : WIdx S N → ℝ) (k : ℕ) (q : ℝ) : ℝ :=
  (∑ i : Fin (N (S.inputClass k)), |input S N (execute S N W k) i| ^ q) / N (S.inputClass k)

theorem empiricalAbsPower_le_stackedAverage (S : Spec C) (N : C → ℕ) (W : WIdx S N → ℝ)
    (k : Fin T) {q : ℝ} (hq : 0 < q) :
    empiricalAbsPower S N W k q ≤ stackedAverage (T := T) S N W (S.outputClass k)
      (fun u => (1 + ‖u‖) ^ (⌈q⌉₊ + 1)) ∧
    empiricalInputAbsPower S N W k q ≤ stackedAverage (T := T) S N W (S.inputClass k)
      (fun u => (1 + ‖u‖) ^ (⌈q⌉₊ + 1)) := by
  let row (c : C) (i : ℕ) := stackedRow S c (outMoment S N W) (history S c (execute S N W T) i)
  have hpow (u : Fin (T + T) → ℝ) (j : Fin (T + T)) : |u j| ^ q ≤ (1 + ‖u‖) ^ (⌈q⌉₊ + 1) := by
    have hj : |u j| ≤ ‖u‖ := by simpa only [Real.norm_eq_abs] using norm_le_pi_norm u j
    -- The enlarged base is at least one, so rounding the exponent up gives an upper bound.
    have hceil : q ≤ ((⌈q⌉₊ + 1 : ℕ) : ℝ) :=
      (Nat.le_ceil q).trans (Nat.cast_le.mpr (Nat.le_succ _))
    calc
      |u j| ^ q ≤ (1 + ‖u‖) ^ q :=
        Real.rpow_le_rpow (abs_nonneg _) (hj.trans (le_add_of_nonneg_left zero_le_one)) hq.le
      _ ≤ (1 + ‖u‖) ^ ((⌈q⌉₊ + 1 : ℕ) : ℝ) :=
        Real.rpow_le_rpow_of_exponent_le (le_add_of_nonneg_right (norm_nonneg u)) hceil
      _ = _ := Real.rpow_natCast _ _
  constructor
  · unfold empiricalAbsPower stackedAverage empiricalAverage
    refine div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ => ?_) (Nat.cast_nonneg _)
    -- In the output's own class the history mask selects the executed coordinate.
    have hout : row (S.outputClass k) i (Fin.castAdd T k) = outVec S N W k i := by
      simp only [row, stackedRow, Fin.append_left, history, ite_true]
      exact (outVec_apply S W k.isLt i).symm
    rw [← hout]
    exact hpow (row (S.outputClass k) i) (Fin.castAdd T k)
  · unfold empiricalInputAbsPower stackedAverage empiricalAverage
    refine div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ => ?_) (Nat.cast_nonneg _)
    -- The second half uses the executed scalar prefix and the history at the input's own horizon.
    have hin : row (S.inputClass k) i (Fin.natAdd T k) = input S N (execute S N W k) i := by
      simp only [row, stackedRow, Fin.append_right, if_pos rfl, Spec.rowInput, Spec.freeze, input_execute]
      refine congrArg (fun u : Fin k.val → ℝ => S.σ k * S.φ k (fun b => outMoment S N W b) u) ?_
      funext t
      have ht : t.val < T := t.isLt.trans k.isLt
      -- Both histories read the same earlier instruction when its class survives the mask.
      rw [dif_pos ht]
      change (if S.outputClass t = S.inputClass k then
        history S (S.inputClass k) (execute S N W T) i ⟨t, ht⟩ else 0) =
          history S (S.inputClass k) (execute S N W k) i t
      by_cases hc : S.outputClass t = S.inputClass k
      · simp only [history, if_pos hc]
        exact congrFun ((execute_at S N W (⟨t, ht⟩ : Fin T)).trans (execute_at S N W t).symm) i
      · simp only [history, if_neg hc]
    rw [← hin]
    exact hpow (row (S.inputClass k) i) (Fin.natAdd T k)

/-- P71 Thm 2 tests the executed CDC rows against the original program frozen at its own scalar limits. -/
structure FixedRatioFeedbackLimit (S : Spec C) (T : ℕ) (ρ : C → ℝ) (n : ℕ → C → ℕ) : Prop where
  average : ∀ (c : C) (ψ : (Fin (T + T) → ℝ) → ℝ) {Lψ : ℝ} {pψ : ℕ}, Limits.PseudoLipschitz ψ Lψ pψ →
    CvP (fun m => law S (n m)) (fun m W => stackedAverage S (n m) W c ψ)
      ((S.freeze (S.alpha ρ)).realLimit ρ c (fun u => ψ (stackedRow S c (S.alpha ρ) u)))
  moment : ∀ b < T, CvP (fun m => law S (n m)) (fun m W => outMoment S (n m) W b) (S.alpha ρ b)
  tight : ∀ k < T, ∀ q : ℝ, 0 < q →
    Tight (fun m => law S (n m)) (fun m W => empiricalAbsPower S (n m) W k q) ∧
    Tight (fun m => law S (n m)) (fun m W => empiricalInputAbsPower S (n m) W k q)

variable [Fintype C] {S : Spec C} {ρ : C → ℝ} {r L : ℝ} {p : ℕ} {ν : ℕ → ℕ} {n : ℕ → C → ℕ}

/-- P71 Thm 2 gives PL-test convergence in probability for the Gaussian `Spec` with G9a's frozen limit.
    See TP III `setup:netsortVarDim` [A:311] and [A:366–379]. Identification with `defn:ZVarDim` [A:321] is open in G3. -/
theorem local_feedback_master_real_ratios (P : LocalFeedbackPLProgram S T (S.alpha ρ) r L p)
    (hρ : ∀ c, 0 < ρ c) (hν : Tendsto ν atTop atTop)
    (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / ν m) atTop (𝓝 (ρ c))) :
    FixedRatioFeedbackLimit S T ρ n := by
  let α := S.alpha ρ
  let Q := S.projectMoments α r
  obtain ⟨hQ, hexit, heq⟩ := localize_moment_feedback (T := T) (n := n) P hρ hν hn
  -- At the limiting centre, projection leaves every scalar read fixed.
  have hcenter (b : ℕ) : projectMoment (α b) r (Q.alpha ρ b) = α b := by
    have hc : Q.alpha ρ b = α b := alpha_projectMoments S ρ P.radius_pos.le b
    rw [hc]
    apply projectMoment_of_mem
    simpa only [sub_self, abs_zero] using P.radius_pos.le
  have havg (c : C) (ψ : (Fin (T + T) → ℝ) → ℝ) {Lψ : ℝ} {pψ : ℕ}
      (hψ : Limits.PseudoLipschitz ψ Lψ pψ) :
      CvP (fun m => law S (n m)) (fun m W => stackedAverage S (n m) W c ψ)
        ((S.freeze α).realLimit ρ c (fun u => ψ (stackedRow S c α u))) := by
    let test (u : Fin T → ℝ) := ψ (stackedRow Q c (Q.alpha ρ) u)
    -- Both programs use the same weight law at each reference width.
    have hstar : CvP (fun m => law S (n m)) (fun m W => stackedAverage (T := T) Q (n m) W c ψ)
        ((Q.freeze (Q.alpha ρ)).realLimit ρ c test) :=
      cvp_of_reference_width Q (fun N W => stackedAverage (T := T) Q N W c ψ)
        ((Q.freeze (Q.alpha ρ)).realLimit ρ c test) hρ
        (fun N hN => stackedAverage_cvp (T := T) hQ ρ hρ c hψ N hN) hν hn
    have htest : test = (fun u : Fin T → ℝ => ψ (stackedRow S c α u)) :=
      funext fun u => congrArg ψ (stackedRow_projectMoments (T := T) S α (Q.alpha ρ) α r
        (fun b _ => hcenter b) c u)
    -- Identify the frozen law first and then its test.
    have hlim : (Q.freeze (Q.alpha ρ)).realLimit ρ c test =
        (S.freeze α).realLimit ρ c (fun u : Fin T → ℝ => ψ (stackedRow S c α u)) := by
      calc
        _ = (S.freeze α).realLimit ρ c test :=
          realLimit_projectMoments_freeze (T := T) S α (Q.alpha ρ) α r ρ (fun b _ => hcenter b) c test
        _ = _ := congrArg (fun f : (Fin T → ℝ) → ℝ => (S.freeze α).realLimit ρ c f) htest
    refine Rate.CvI.congr_off Rate.rateClosed_probRate (B := fun m => (staysInMomentBox Q T α r (n m))ᶜ) hexit ?_
      (hstar.congr_lim hlim)
    intro m W hW
    replace hW := of_not_not hW
    obtain ⟨hG, hm⟩ := heq m W hW
    have hread : ∀ b < T, projectMoment (α b) r (outMoment Q (n m) W b) = outMoment S (n m) W b :=
      fun b hb => (projectMoment_of_mem (hW b hb).le).trans (hm b hb).symm
    -- The same execution and scalar reads give the same stacked test on the box.
    have htestW : (fun u : Fin T → ℝ => ψ (stackedRow Q c (outMoment Q (n m) W) u)) =
        (fun u : Fin T → ℝ => ψ (stackedRow S c (outMoment S (n m) W) u)) :=
      funext fun u => congrArg ψ (stackedRow_projectMoments (T := T) S α
        (outMoment Q (n m) W) (outMoment S (n m) W) r hread c u)
    change empiricalAverage S (n m) (execute S (n m) W T) c
        (fun u : Fin T → ℝ => ψ (stackedRow S c (outMoment S (n m) W) u)) =
      empiricalAverage S (n m) (execute Q (n m) W T) c
        (fun u : Fin T → ℝ => ψ (stackedRow Q c (outMoment Q (n m) W) u))
    rw [hG, htestW]
  refine ⟨havg, fun b hb => ?_, fun k hk q hq => ?_⟩
  · have hm : CvP (fun m => law S (n m)) (fun m W => outMoment Q (n m) W b) (α b) :=
      projected_outMoment_cvp (T := T) (n := n) P hρ hν hn b hb
    exact Rate.CvI.congr_off Rate.rateClosed_probRate (B := fun m => (staysInMomentBox Q T α r (n m))ᶜ) hexit
      (fun m W hW => (heq m W (of_not_not hW)).2 b hb) hm
  · have h (c : C) := Programs.Tight.of_tendsto _
      (havg c _ (Limits.pseudoLipschitz_one_add_norm_pow (k := T + T) ⌈q⌉₊))
    have hle (m : ℕ) (W : WIdx S (n m) → ℝ) := empiricalAbsPower_le_stackedAverage S (n m) W ⟨k, hk⟩ hq
    exact ⟨Tight.mono (Eventually.of_forall fun m W => (hle m W).1) (h (S.outputClass k)),
      Tight.mono (Eventually.of_forall fun m W => (hle m W).2) (h (S.inputClass k))⟩

#print axioms local_feedback_master_real_ratios

end TensorEngine.VardimReal
