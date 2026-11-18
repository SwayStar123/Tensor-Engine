/- Frozen-program stability with a sample-dependent external scalar parameter. -/
import TensorEngine.Proofs.Programs.Degenerate.Frozen

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.LearningRateTransfer

open Programs Programs.GenX Programs.Stab

private lemma cvp_cons {M k : ℕ} {P : ∀ n, Measure (Idx M n → ℝ)} {η : ∀ n, (Idx M n → ℝ) → ℝ}
    {η0 : ℝ} {m : ∀ n, (Idx M n → ℝ) → Fin k → ℝ} {m0 : Fin k → ℝ}
    (hη : CvP P η η0) (hm : ∀ c, CvP P (fun n Ws => m n Ws c) (m0 c)) :
    ∀ c : Fin (k + 1), CvP P
      (fun n Ws => Fin.cons (α := fun _ => ℝ) (η n Ws) (m n Ws) c)
      (Fin.cons (α := fun _ => ℝ) η0 m0 c) := by
  intro c
  refine Fin.cases ?_ (fun c => ?_) c
  · simpa using hη
  · simpa using hm c

lemma msStab_external_slice {k : ℕ} {φ : ℝ → (Fin k → ℝ) → (Fin k → ℝ) → ℝ}
    {η0 : ℝ} {m0 : Fin k → ℝ}
    (h : MsStab (fun q u => φ (q 0) (fun j => q j.succ) u) (Fin.cons η0 m0)) :
    MsStab (φ η0) m0 := by
  refine ⟨by simpa using h.1, ?_⟩
  intro M j P _ G Z hG G' m hcols hm
  have hq := cvp_cons (η0 := η0) (CvP.const η0) hm
  simpa using h.2 G Z hG G' (fun n Ws => Fin.cons η0 (m n Ws)) hcols hq

lemma avgStab_external_slice {k : ℕ} {ψ : ℝ → (Fin k → ℝ) → (Fin k → ℝ) → ℝ}
    {η0 : ℝ} {m0 : Fin k → ℝ}
    (h : AvgStab (fun q u => ψ (q 0) (fun j => q j.succ) u) (Fin.cons η0 m0)) :
    AvgStab (ψ η0) m0 := by
  refine ⟨by simpa using h.1, ?_⟩
  intro M j P _ G Z hG G' m hcols hm
  have hq := cvp_cons (η0 := η0) (CvP.const η0) hm
  simpa using h.2 G Z hG G' (fun n Ws => Fin.cons η0 (m n Ws)) hcols hq

section Frozen

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
    (φ ψ : ℝ → (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)
    (ηn : ∀ n, (Idx M n → ℝ) → ℝ) (η0 : ℝ)

/-- A random external parameter converging to η0 may be substituted into the
    executed program. No independence between the parameter and its matrices is needed. -/
theorem random_lr_frozen_moments {K : ℕ}
    (hη : CvP (matsLaw M) ηn η0)
    (hφ : ∀ k < K, MsStab (fun q u => φ (q 0) k (fun j => q j.succ) u)
      (Fin.cons η0 (fun c : Fin k => momStar mat tr σ (φ η0) (ψ η0) K c)))
    (hψ : ∀ b ≤ K, AvgStab (fun q u => ψ (q 0) b (fun j => q j.succ) u)
      (Fin.cons η0 (fun c : Fin b => momStar mat tr σ (φ η0) (ψ η0) K c))) :
    ∀ b ≤ K, CvP (matsLaw M)
      (fun n Ws => momF (ψ (ηn n Ws))
        (gvarsT mat tr (xM σ (φ (ηn n Ws)) (ψ (ηn n Ws))) n K Ws) b)
      (momStar mat tr σ (φ η0) (ψ η0) K b) := by
  have hGF : ∀ k ≤ K, Good (fun n Ws => gvarsT mat tr (xM σ (phiFrozen mat tr σ (φ η0) (ψ η0) K) (ψ η0)) n k Ws)
      (zG mat tr σ (φ η0) k (thetaStarG mat tr σ (φ η0) (ψ η0) K k)) :=
    fun k hk => good_frozen mat tr σ (fun k hk => msStab_external_slice (φ := fun η => φ η k) (hφ k hk))
      (fun b hb => avgStab_external_slice (ψ := fun η => ψ η b) (hψ b hb)) hk
  refine (frozen_close_upto mat tr σ (fun n Ws => φ (ηn n Ws)) (fun n Ws => ψ (ηn n Ws))
    (opNormBound_holds M) le_rfl
    (fun b hb => frozen_mom_lln mat tr σ (hGF b hb)
      (LocPL.of_pl (avgStab_external_slice (ψ := fun η => ψ η b) (hψ b hb)).1.choose_spec.choose_spec))
    (fun k hk m cols hm => ?_) fun b hb m cols hm => ?_).2
  · have h := (hφ k hk).2 _ _ (hGF k hk.le) _ (fun n Ws => Fin.cons (ηn n Ws) (m n Ws)) cols (cvp_cons hη hm)
    simpa only [Fin.cons_zero, Fin.cons_succ] using h
  · have h := (hψ b hb).2 _ _ (hGF b hb) _ (fun n Ws => Fin.cons (ηn n Ws) (m n Ws)) cols (cvp_cons hη hm)
    simpa only [Fin.cons_zero, Fin.cons_succ] using h

end Frozen

end TensorEngine.LearningRateTransfer

#print axioms TensorEngine.LearningRateTransfer.random_lr_frozen_moments
