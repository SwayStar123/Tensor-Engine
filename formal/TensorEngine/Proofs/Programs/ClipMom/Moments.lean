/- P71 expectation bounds and tight empirical moments for clippable square programs. -/
import TensorEngine.Proofs.Programs.ClipMom.Lip
import TensorEngine.Proofs.Programs.ClipMom.ProfileMoments
import TensorEngine.Proofs.Programs.NoRank.Zdot
import TensorEngine.Proofs.Programs.Univ.Markov

open MeasureTheory ProbabilityTheory Filter Finset
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.ClipMom

open VardimReal

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {X : GenX.InMap} {Xc : ℝ → GenX.InMap} {T : ℕ} {Λ : ℝ}
  {P : ℕ}

/-- Specializing the profile moment table to one class makes the bound uniform over positive widths. -/
theorem moment_tables (h : Clippable X Xc T Λ P) : ∀ k < T, ∀ q, ∃ B : ℝ, ∀ n, 1 ≤ n →
    ∫⁻ W, ENNReal.ofReal ((∑ i, |col mat tr X n W k i| ^ q) / n) ∂sLaw mat tr n ≤ ENNReal.ofReal B := by
  obtain ⟨D, m, hc⟩ := squareRun_clipping mat tr h
  intro k hk q
  obtain ⟨B, hB⟩ := profile_moment_tables
    (S := fun _ : {n : ℕ // 1 ≤ n} => S0 mat tr) (N := fun t => wd t.val)
    (fun t => Balanced.const t.property) (fun _ => Nat.le_refl M) (fun t => hc t.val t.property) k hk q
  exact ⟨B, fun n hn => hB ⟨n, hn⟩⟩

/-- Markov transfers the square expectation bounds to `MomBdd` without a rank hypothesis. -/
theorem momBdd_of_clippable (h : Clippable X Xc T Λ P) :
    NoRank.MomBdd fun n Ws => GenX.gvarsT mat tr X n T Ws := by
  intro q
  refine Tight.mono (Eventually.of_forall fun n Ws => NoRank.avg_norm_pow_le _ q)
    ((tight_const 1).add (Tight.sum _ fun k _ => ?_))
  obtain ⟨B, hB⟩ := moment_tables (mat := mat) (tr := tr) h k k.isLt (2 * (q + 1))
  refine NoRank.tight_of_integral_le (B := max B 0) (fun n Ws => StableDeg.mom_nonneg _ _)
    ((eventually_ge_atTop 1).mono fun n hn => ?_)
  refine integrable_integral_le ?_ (fun _ => StableDeg.mom_nonneg _ _) (le_max_right B 0) ?_
  · exact (Finset.measurable_sum _ fun i _ => ((measurable_pi_apply k).comp ((measurable_pi_apply i).comp
      (GenX.measurable_gvarsX mat tr h.meas T))).abs.pow_const _).div_const _
  · have hT : MeasurePreserving (toIdx (S0 mat tr) n) (law (S0 mat tr) (wd n)) (matsLaw M n) :=
      toIdx_measurePreserving (S0 mat tr) n
    refine le_trans ?_ (ENNReal.ofReal_le_ofReal (le_max_left B 0))
    refine le_trans (le_of_eq (hT.lintegral_comp_emb (toIdx_measurableEmbedding (S0 mat tr) n) _).symm) ?_
    refine (le_of_eq (lintegral_congr fun W => ?_)).trans (hB n hn)
    simp only [StableDeg.mom, stage_col]

end TensorEngine.Programs.ClipMom
