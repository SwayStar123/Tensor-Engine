import TensorEngine.Proofs.Blocks.RectZdot.RayTransfer
import TensorEngine.Proofs.VardimEpsFree.Projection
import TensorEngine.Proofs.VardimPL.FrozenGap

open MeasureTheory Filter Topology

noncomputable section

namespace TensorEngine.VardimReal

open Programs

variable {C : Type} [DecidableEq C] {S : Spec C} {T : ℕ} {α : ℕ → ℝ} {r L : ℝ} {p : ℕ}

/-- Matching frozen reads give identical rows even for externally supplied hat and coefficient arrays. -/
theorem row_projectMoments_freeze (S : Spec C) (α β γ : ℕ → ℝ) (r : ℝ)
    (h : ∀ b < T, projectMoment (α b) r (β b) = γ b) (a : ℕ → ℕ → ℝ) (z : ℕ → ℝ) :
    ((S.projectMoments α r).freeze β).row a z T = (S.freeze γ).row a z T := by
  induction T with
  | zero => rfl
  | succ k ih =>
    have hrow : ((S.projectMoments α r).freeze β).row a z k = (S.freeze γ).row a z k :=
      ih (fun b hb => h b (Nat.lt_succ_of_lt hb))
    -- Each correction reads a frozen scalar prefix strictly before its input instruction.
    have hφ (i : Fin k) :
        ((S.projectMoments α r).freeze β).φ i 0 = (S.freeze γ).φ i 0 :=
      congrArg (S.φ i) (funext fun b : Fin (i : ℕ) =>
        h b (lt_trans b.isLt (Nat.lt_succ_of_lt i.isLt)))
    have hinput (u : Fin k → ℝ) (i : Fin k) :
        ((S.projectMoments α r).freeze β).rowInput u i = (S.freeze γ).rowInput u i := by
      unfold Spec.rowInput
      -- Projection and freezing preserve the scale and both class masks definitionally.
      rw [hφ i] <;> rfl
    -- Append the same hat and correction sum to the common prefix.
    simp only [Spec.row, hrow, hinput]

/-- Projecting the moments preserves the Gaussian covariance and transpose corrections at every frozen stage. -/
theorem stage_projectMoments_freeze (S : Spec C) (α β γ : ℕ → ℝ) (r : ℝ) (ρ : C → ℝ)
    (h : ∀ b < T, projectMoment (α b) r (β b) = γ b) :
    ((S.projectMoments α r).freeze β).stage ρ T = (S.freeze γ).stage ρ T := by
  let P := (S.projectMoments α r).freeze β
  let Q := S.freeze γ
  change P.stage ρ T = Q.stage ρ T
  revert h
  induction T with
  | zero => exact fun _ => rfl
  | succ k ih =>
    intro h
    have hprev : ∀ b < k, projectMoment (α b) r (β b) = γ b :=
      fun b hb => h b (Nat.lt_succ_of_lt hb)
    let st := Q.stage ρ k
    -- Each input through k reads a common frozen scalar prefix and a common row.
    have hinput (i : ℕ) (hi : i ≤ k) : st.input P k i = st.input Q k i := by
      funext z
      have hφ : P.φ i 0 = Q.φ i 0 :=
        congrArg (S.φ i) (funext fun b : Fin i => hprev b (b.isLt.trans_le hi))
      have hrow : P.row st.coef z k = Q.row st.coef z k :=
        row_projectMoments_freeze S α β γ r hprev st.coef z
      unfold Stage.input
      rw [hrow]
      unfold Spec.rowInput
      rw [hφ] <;> rfl
    -- Covariance entries and reverse Gram entries use the same pair expectations.
    have hpair (i j : ℕ) (hi : i ≤ k) (hj : j ≤ k) :
        st.expect k (fun z => st.input P k i z * st.input P k j z) =
          st.expect k (fun z => st.input Q k i z * st.input Q k j z) := by
      rw [hinput i hi, hinput j hj]
    have hgram : st.gram P k = st.gram Q k := by
      funext i j
      exact congrArg (fun v : ℝ => if S.reverse k i ∧ S.reverse k j then v else 0)
        (hpair i j i.isLt.le j.isLt.le)
    have hcross : st.cross P k = st.cross Q k := by
      funext i
      exact congrArg (fun f : (ℕ → ℝ) → ℝ =>
        if S.reverse k i then st.expect k (fun z => z i * f z) else 0) (hinput k le_rfl)
    -- Equal Gram matrices give equal pseudoinverses, including at singular stages.
    have hcoef : st.coefVec P ρ k = st.coefVec Q ρ k := by
      unfold Stage.coefVec
      rw [hgram, hcross, show P.aspect ρ k = Q.aspect ρ k from rfl]
    refine (congrArg (fun s : Stage => s.step P ρ k) (ih hprev)).trans ?_
    change st.step P ρ k = st.step Q ρ k
    unfold Stage.step
    refine congr_arg₂ Stage.mk ?_ ?_
    · funext i j
      -- Only the new covariance row and column read inputs, both at indices at most k.
      by_cases hij : (i = k ∧ j ≤ k) ∨ (j = k ∧ i ≤ k)
      · have hi : i ≤ k := by omega
        have hj : j ≤ k := by omega
        simp only [if_pos hij]
        exact congrArg (fun v : ℝ => if S.sameClass i j then S.hatScale ρ i * v else 0)
          (hpair i j hi hj)
      · simp only [if_neg hij]
    · rw [hcoef]

/-- A frozen row law only reads the scalar prefix used by its input maps. -/
theorem realLimit_projectMoments_freeze (S : Spec C) (α β γ : ℕ → ℝ) (r : ℝ) (ρ : C → ℝ)
    (h : ∀ b < T, projectMoment (α b) r (β b) = γ b) (c : C) (ψ : (Fin T → ℝ) → ℝ) :
    ((S.projectMoments α r).freeze β).realLimit ρ c ψ = (S.freeze γ).realLimit ρ c ψ := by
  have hstage : ((S.projectMoments α r).freeze β).stage ρ T = (S.freeze γ).stage ρ T :=
    stage_projectMoments_freeze S α β γ r ρ h
  -- With the same stage coefficients, the two class-masked rows agree at every hat vector.
  have hrow (z : EuclideanSpace ℝ (Fin T)) :
      ((S.projectMoments α r).freeze β).realRow ρ T c z = (S.freeze γ).realRow ρ T c z := by
    funext k
    have hclass : ((S.projectMoments α r).freeze β).outputClass (k : ℕ) =
        (S.freeze γ).outputClass (k : ℕ) := rfl
    unfold Spec.realRow
    rw [hclass, hstage, row_projectMoments_freeze S α β γ r h ((S.freeze γ).stage ρ T).coef (padHats z)]
  -- The common stage also fixes the Gaussian measure in both integrals.
  unfold Spec.realLimit
  rw [hstage]
  exact integral_congr_ae (Eventually.of_forall fun z => congrArg ψ (hrow z))

/-- Projecting the moments fixes the causally computed scalar centres at the chosen ratio. -/
theorem alpha_projectMoments (S : Spec C) (ρ : C → ℝ) (hr : 0 ≤ r) (b : ℕ) :
    (S.projectMoments (S.alpha ρ) r).alpha ρ b = S.alpha ρ b := by
  let Q := S.projectMoments (S.alpha ρ) r
  change Q.alpha ρ b = S.alpha ρ b
  induction b using Nat.strong_induction_on with
  | _ b ih =>
    -- Every earlier projected centre lies at the centre of its own interval.
    have hcentre (t : ℕ) (ht : t < b) :
        projectMoment (S.alpha ρ t) r (Q.alpha ρ t) = S.alpha ρ t := by
      rw [ih t ht]
      exact projectMoment_of_mem (by simpa only [sub_self, abs_zero] using hr)
    let β := fun t : ℕ => if t < b then Q.alpha ρ t else 0
    let γ := fun t : ℕ => if t < b then S.alpha ρ t else 0
    -- The partial freezes and the moment test both read only indices below b.
    have hfreeze (t : ℕ) (ht : t < b) : projectMoment (S.alpha ρ t) r (β t) = γ t := by
      simpa only [β, γ, if_pos ht] using hcentre t ht
    have htest : Q.ψ b (fun t : Fin b => Q.alpha ρ t) = S.ψ b (fun t : Fin b => S.alpha ρ t) :=
      congrArg (S.ψ b) (funext fun t : Fin b => hcentre t t.isLt)
    calc
      Q.alpha ρ b = (Q.freeze β).realLimit ρ (S.momentClass b) (Q.ψ b (fun t => Q.alpha ρ t)) :=
        Spec.alpha.eq_1 Q ρ b
      _ = (S.freeze γ).realLimit ρ (S.momentClass b) (S.ψ b (fun t => S.alpha ρ t)) := by
        rw [htest]
        exact realLimit_projectMoments_freeze S (S.alpha ρ) β γ r ρ hfreeze (S.momentClass b) _
      _ = S.alpha ρ b := (Spec.alpha.eq_1 S ρ b).symm

/-- The projected execution stays in the open moment box; the complement is its exit. -/
def staysInMomentBox (S : Spec C) (T : ℕ) (α : ℕ → ℝ) (r : ℝ) (N : C → ℕ) : Set (WIdx S N → ℝ) :=
  {W | ∀ b < T, |outMoment S N W b - α b| < r}

theorem execute_eq_on_momentBox (S : Spec C) (T : ℕ) (α : ℕ → ℝ) (r : ℝ)
    (N : C → ℕ) (W : WIdx S N → ℝ)
    (hW : W ∈ staysInMomentBox (S.projectMoments α r) T α r N) :
    execute S N W T = execute (S.projectMoments α r) N W T ∧
      ∀ b < T, outMoment S N W b = outMoment (S.projectMoments α r) N W b := by
  let Q := S.projectMoments α r
  change ∀ b < T, |outMoment Q N W b - α b| < r at hW
  induction T with
  | zero => exact ⟨rfl, fun b hb => (Nat.not_lt_zero b hb).elim⟩
  | succ k ih =>
    have hbox : ∀ b < k, |outMoment Q N W b - α b| < r :=
      fun b hb => hW b (Nat.lt_succ_of_lt hb)
    obtain ⟨hG, hm⟩ := ih hbox
    -- Both instruction maps read this prefix, and projection fixes every entry.
    have hμ : (fun b : Fin k => outMoment S N W b) =
        fun b : Fin k => projectMoment (α b) r (outMoment Q N W b) := by
      funext b
      exact (hm b b.isLt).trans (projectMoment_of_mem (hbox b b.isLt).le).symm
    have hin : input S N (execute S N W k) = input Q N (execute Q N W k) := by
      funext i
      rw [input_execute S N W k i, hμ, hG]
      exact (input_execute Q N W k i).symm
    -- The moment average uses the same scalar prefix and the same history rows.
    have hlast : outMoment S N W k = outMoment Q N W k := by
      rw [outMoment_eq S N W k, hμ, hG]
      exact (outMoment_eq Q N W k).symm
    constructor
    · -- Both matrix orientations apply the same weights to the common input.
      simp only [execute, next]
      rw [hin, hG] <;> rfl
    · intro b hb
      rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ hb) with hlt | rfl
      · exact hm b hlt
      · exact hlast

theorem momentBox_exit_tendsto {n : ℕ → C → ℕ} (hr : 0 < r)
    (h : ∀ b < T, CvP (fun m => law S (n m)) (fun m W => outMoment S (n m) W b) (α b)) :
    Tendsto (fun m => law S (n m) (staysInMomentBox S T α r (n m))ᶜ) atTop (𝓝 0) := by
  let deviation (m : ℕ) (b : Fin T) : Set (WIdx S (n m) → ℝ) :=
    {W | r ≤ |outMoment S (n m) W b - α b|}
  -- An exit from the open box witnesses a deviation of at least r in some coordinate.
  have hsub (m : ℕ) : (staysInMomentBox S T α r (n m))ᶜ ⊆ ⋃ b : Fin T, deviation m b := by
    intro W hW
    change ¬ (∀ b < T, |outMoment S (n m) W b - α b| < r) at hW
    push Not at hW
    obtain ⟨b, hb, hbad⟩ := hW
    exact Set.mem_iUnion_of_mem (⟨b, hb⟩ : Fin T) hbad
  -- Coordinatewise convergence makes the finite sum of deviation probabilities vanish.
  have hdev (b : Fin T) : Tendsto (fun m => law S (n m) (deviation m b)) atTop (𝓝 0) :=
    h b b.isLt r hr
  have hsum : Tendsto (fun m => ∑ b : Fin T, law S (n m) (deviation m b)) atTop (𝓝 0) := by
    simpa only [Finset.sum_const_zero] using
      tendsto_finsetSum (Finset.univ : Finset (Fin T)) (fun b _ => hdev b)
  -- The union bound squeezes the exit probability between zero and this sum.
  exact tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds hsum (fun _ => zero_le)
    fun m => (measure_mono (hsub m)).trans (measure_iUnion_fintype_le (law S (n m)) (deviation m))

variable [Fintype C] {ρ : C → ℝ} {ν : ℕ → ℕ} {n : ℕ → C → ℕ}

/-- A profile-indexed observable can use any diverging integer reference width in the ratio limit. -/
theorem cvp_of_reference_width (S : Spec C) (Y : ∀ N : C → ℕ, (WIdx S N → ℝ) → ℝ) (a : ℝ)
    (hρ : ∀ c, 0 < ρ c)
    (h : ∀ N : ℕ → C → ℕ, (∀ c, Tendsto (fun m => (N m c : ℝ) / m) atTop (𝓝 (ρ c))) →
      CvP (fun m => law S (N m)) (fun m => Y (N m)) a)
    (hν : Tendsto ν atTop atTop) (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / ν m) atTop (𝓝 (ρ c))) :
    CvP (fun m => law S (n m)) (fun m => Y (n m)) a := by
  classical
  intro ε hε
  -- Every subsequence has a further subsequence with distinct, increasing reference widths.
  refine tendsto_of_subseq_tendsto fun s hs => ?_
  obtain ⟨g, hg, hstrict⟩ := Blocks.exists_strictMono_comp (hν.comp hs)
  let idx (j : ℕ) := s (g j)
  let w (j : ℕ) := ν (idx j)
  have hi : Tendsto idx atTop atTop := hs.comp hg.tendsto_atTop
  have hw : StrictMono w := hstrict
  -- Use the selected profiles at their widths and round the target ratios up elsewhere.
  let N (m : ℕ) : C → ℕ :=
    if hm : ∃ j, w j = m then n (idx hm.choose) else fun c => ⌈ρ c * m⌉₊
  have hN (c : C) : Tendsto (fun m => (N m c : ℝ) / m) atTop (𝓝 (ρ c)) := by
    have hceil : Tendsto (fun m : ℕ => (⌈ρ c * m⌉₊ : ℝ) / m) atTop (𝓝 (ρ c)) :=
      (tendsto_nat_ceil_mul_div_atTop (hρ c).le).comp tendsto_natCast_atTop_atTop
    have hsel : Tendsto (fun j => (n (idx j) c : ℝ) / w j) atTop (𝓝 (ρ c)) :=
      (hn c).comp hi
    refine (Blocks.tendsto_extend hw hceil hsel).congr fun m => ?_
    by_cases hm : ∃ j, w j = m
    · simp only [N, dif_pos hm, hm.choose_spec]
    · simp only [N, dif_neg hm]
  -- Pull back the deviation probabilities along the increasing widths.
  refine ⟨g, ((h N hN ε hε).comp hw.tendsto_atTop).congr fun j => ?_⟩
  have hm : ∃ l, w l = w j := ⟨j, rfl⟩
  have heq : hm.choose = j := hw.injective hm.choose_spec
  have hprofile : N (w j) = n (idx j) := by simp only [N, dif_pos hm, heq]
  exact congrArg (fun p : C → ℕ => law S p {x | ε ≤ |Y p x - a|}) hprofile

theorem projected_outMoment_cvp (P : LocalFeedbackPLProgram S T (S.alpha ρ) r L p)
    (hρ : ∀ c, 0 < ρ c) (hν : Tendsto ν atTop atTop)
    (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / ν m) atTop (𝓝 (ρ c))) (b : ℕ) (hb : b < T) :
    CvP (fun m => law S (n m)) (fun m W => outMoment (S.projectMoments (S.alpha ρ) r) (n m) W b)
      (S.alpha ρ b) := by
  let Q := S.projectMoments (S.alpha ρ) r
  refine cvp_of_reference_width Q (fun N W => outMoment Q N W b) _ hρ (fun N hN => ?_) hν hn
  exact ((executed_frozen_gap_tendsto P.project ρ hρ hN).2 b hb).congr_lim
    (alpha_projectMoments S ρ P.radius_pos.le b)

/-- Localisation (TP III [A:366-379]): feedback is localised with exact same-weight agreement off a vanishing exit. -/
theorem localize_moment_feedback (P : LocalFeedbackPLProgram S T (S.alpha ρ) r L p)
    (hρ : ∀ c, 0 < ρ c) (hν : Tendsto ν atTop atTop)
    (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / ν m) atTop (𝓝 (ρ c))) :
    let α := S.alpha ρ
    let Q := S.projectMoments α r
    FeedbackPLProgram Q T (projectedPLConst α T r L p) p ∧
      Tendsto (fun m => law S (n m) (staysInMomentBox Q T α r (n m))ᶜ) atTop (𝓝 0) ∧
      ∀ m W, W ∈ staysInMomentBox Q T α r (n m) →
        execute S (n m) W T = execute Q (n m) W T ∧
          ∀ b < T, outMoment S (n m) W b = outMoment Q (n m) W b := by
  intro α Q
  have hP : FeedbackPLProgram Q T (projectedPLConst α T r L p) p := P.project
  -- Projection preserves the weight indices and their Gaussian law.
  have hmom : ∀ b < T, CvP (fun m => law Q (n m)) (fun m W => outMoment Q (n m) W b) (α b) := by
    intro b hb
    exact projected_outMoment_cvp (S := S) (T := T) (ρ := ρ) (r := r) (ν := ν) (n := n)
      P hρ hν hn b hb
  have hexit : Tendsto (fun m => law Q (n m) (staysInMomentBox Q T α r (n m))ᶜ) atTop (𝓝 0) :=
    momentBox_exit_tendsto (S := Q) (T := T) (α := α) (r := r) (n := n) P.radius_pos hmom
  refine ⟨hP, hexit, ?_⟩
  -- On the box, every projected prefix agrees with the original execution on the same seed.
  intro m W hW
  exact execute_eq_on_momentBox S T α r (n m) W hW

#print axioms localize_moment_feedback

end TensorEngine.VardimReal
