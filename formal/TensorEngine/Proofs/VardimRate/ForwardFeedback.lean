/- Forward programs with moment feedback (gap G9): the limit scalars and the class-row limit do not depend on the
   ratios (`classRowLimit_eq_one`), so the moving centre of `vardim_feedback_balanced_rate` is constant. -/
import TensorEngine.Proofs.Programs.BPLikePlus.Yang
import TensorEngine.Proofs.VardimRate.BalancedTracking

open MeasureTheory

noncomputable section

namespace TensorEngine.VardimReal

open VardimRate ProgramsModes

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (S : Spec C) {T : ℕ}

namespace Forward

/-- The limit scalars of a forward program do not depend on the ratios. -/
theorem alpha_eq_one (hf : S.Forward T) {ρ : C → ℝ} (hρ : ∀ c, 0 < ρ c) :
    ∀ b < T, S.alpha ρ b = S.alpha (fun _ => 1) b := by
  intro b
  induction b using Nat.strong_induction_on with
  | _ b ih =>
    intro hb
    have hβ : (fun t => if t < b then S.alpha ρ t else 0) = fun t => if t < b then S.alpha (fun _ => 1) t else 0 :=
      funext fun t => by
        split_ifs with ht
        · exact ih t ht (ht.trans hb)
        · rfl
    have hμ : (fun t : Fin b => S.alpha ρ t) = fun t : Fin b => S.alpha (fun _ => 1) t :=
      funext fun t => ih t t.isLt (t.isLt.trans hb)
    rw [Spec.alpha.eq_1, Spec.alpha.eq_1 S (fun _ => 1), hβ, hμ]
    -- The frozen program has the matrix data of S, so it is forward below b.
    exact realLimit_eq_one (S.freeze _) (fun k hk => hf k (hk.trans hb)) hρ _ _

/-- With moment feedback, a forward program's class-row limit does not depend on the ratios (our derivation). -/
theorem classRowLimit_eq_one (hf : S.Forward T) {ρ : C → ℝ} (hρ : ∀ c, 0 < ρ c) (c : C)
    (f : (Fin (T + T) → ℝ) → ℝ) : S.classRowLimit T ρ c f = S.classRowLimit T (fun _ => 1) c f := by
  have hα : (fun b : Fin T => S.alpha ρ b) = fun b : Fin T => S.alpha (fun _ => 1) b :=
    funext fun b => alpha_eq_one S hf hρ b b.isLt
  unfold Spec.classRowLimit
  rw [hα, realLimit_eq_one (S.freeze (S.alpha ρ)) hf hρ]
  exact freeze_realLimit_congr S _ (fun i hi => alpha_eq_one S hf hρ i hi) c _

end Forward

variable {L R : ℝ} {p : ℕ} {pf : ℕ} {Lf : ℝ} {f : (Fin (T + T) → ℝ) → ℝ}

/-- `vardim_feedback_balanced_rate` for forward programs: the centre is the ratio-free `classRowLimit T 1`. -/
theorem vardim_feedback_forward_rate (P : FeedbackPLProgram S T L p) (hfw : S.Forward T)
    (hf : Limits.PseudoLipschitz f Lf pf) (c : C) {ε : ℝ} (hε : 0 < ε) (s : ℕ) :
    ∃ K : ℝ, 0 ≤ K ∧ ∀ n : C → ℕ, Balanced n R (minDim n) →
      law S n {W | ε ≤ |classAverage S T c n f W - S.classRowLimit T (fun _ => 1) c f|} ≤
        ENNReal.ofReal (K * (minDim n : ℝ) ^ (-(s : ℤ))) := by
  obtain ⟨K, hK, h⟩ := vardim_feedback_balanced_rate (R := R) S P hf c hε s
  refine ⟨K, hK, fun n hn => ?_⟩
  have hρ (b : C) : 0 < minimumRatios n b := div_pos (Nat.cast_pos.2 (hn.pos b)) (zero_lt_one.trans_le hn.one_le)
  rw [← Forward.classRowLimit_eq_one S hfw hρ c f]
  exact h n hn

#print axioms Forward.classRowLimit_eq_one
#print axioms vardim_feedback_forward_rate

end TensorEngine.VardimReal
