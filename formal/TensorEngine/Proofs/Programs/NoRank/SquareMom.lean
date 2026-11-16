/- NETSOR⊤+ bounded moments from the VarDim moment bound. The square program is the one-class spec `sqSpec`
   (`VardimReal/Square.lean`); jointly pseudo-Lipschitz nonlinearities and moments make it a feedback PL program
   (`feedbackPL_sq`); width-uniform bounds on its executed moments bound E (1/n) Σ_i ‖row_i‖^q at every width
   (`integral_rowMom_le`), hence `MomBdd` by Markov (`netsor_moment_mom_bdd_jointPL`), the hypothesis of the
   master theorem `master_of_momBdd`. -/
import TensorEngine.Proofs.Limits.PLMono
import TensorEngine.Proofs.Programs.Gauss
import TensorEngine.Proofs.Programs.General.X.MRowCvp
import TensorEngine.Proofs.Programs.NoRank.Defs
import TensorEngine.Proofs.Programs.Univ.Markov
import TensorEngine.Proofs.VardimReal.Square
import TensorEngine.Proofs.VardimReal.UniformNet

open MeasureTheory ProbabilityTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.VardimReal

variable {C : Type} (S : Spec C)

/-- Stand-in for the feedback pseudo-Lipschitz program hypothesis of the VarDim moment bound. -/
private structure FeedbackPLProgram (T : ℕ) (L : ℝ) (p : ℕ) : Prop where
  L_nonneg : 0 ≤ L
  input_pl : ∀ k < T, Limits.PseudoLipschitz (fun v : Fin (k + k) → ℝ =>
    S.σ k * S.φ k (fun b => v (Fin.castAdd k b)) (fun c => v (Fin.natAdd k c))) L p
  moment_pl : ∀ b < T, Limits.PseudoLipschitz (fun v : Fin (b + b) → ℝ =>
    S.ψ b (fun a => v (Fin.castAdd b a)) (fun c => v (Fin.natAdd b c))) L p

end TensorEngine.VardimReal

namespace TensorEngine.Programs.NoRank

open VardimReal (sqSpec wd toIdx colMom)

/-- Markov: uniformly bounded expectations of nonnegative variables give boundedness in probability. -/
lemma tight_of_integral_le {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}
    [∀ n, IsFiniteMeasure (μ n)] {Y : ∀ n, Ω n → ℝ} {B : ℝ} (h0 : ∀ n ω, 0 ≤ Y n ω)
    (hY : ∀ᶠ n in atTop, Integrable (Y n) (μ n) ∧ ∫ ω, Y n ω ∂μ n ≤ B) : Tight μ Y := by
  refine tight_of_tail fun ε hε => ⟨(|B| + 1) / ε, hY.mono fun n hn => ?_⟩
  have ht : 0 < (|B| + 1) / ε := by positivity
  refine (measure_mono fun ω (hω : (|B| + 1) / ε < Y n ω) => hω.le).trans
    ((Univ.meas_ge_le_ofReal_integral hn.1 (h0 n) ht).trans (ENNReal.ofReal_le_ofReal ?_))
  rw [div_le_iff₀ ht, mul_div_cancel₀ _ hε.ne']
  linarith [le_abs_self B, hn.2]

/-- The sup norm of a row to the q is at most 1 plus the sum of the q-th powers of its entries. -/
lemma norm_pow_le_one_add {K : ℕ} (x : Fin K → ℝ) (q : ℕ) : ‖x‖ ^ q ≤ 1 + ∑ k, |x k| ^ q := by
  have hs : 0 ≤ ∑ k, |x k| ^ q := sum_nonneg fun _ _ => by positivity
  rcases isEmpty_or_nonempty (Fin K) with hK | hK
  · rw [show ‖x‖ = 0 by rw [Subsingleton.elim x 0, norm_zero]]
    linarith [pow_le_one₀ (le_refl (0 : ℝ)) zero_le_one (n := q)]
  · obtain ⟨k, hk⟩ := Finite.exists_max fun k => |x k|
    have hx : ‖x‖ ≤ |x k| := (pi_norm_le_iff_of_nonneg (abs_nonneg _)).2 fun j => by
      rw [Real.norm_eq_abs]
      exact hk j
    calc ‖x‖ ^ q ≤ |x k| ^ q := pow_le_pow_left₀ (norm_nonneg x) hx q
      _ ≤ ∑ j, |x j| ^ q := single_le_sum (f := fun j => |x j| ^ q) (fun _ _ => by positivity) (mem_univ k)
      _ ≤ 1 + ∑ j, |x j| ^ q := by linarith

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)

/-- **Joint pseudo-Lipschitz regularity makes the square program a feedback PL program** (common constants over
    the horizon). -/
theorem feedbackPL_sq (hφ : GenX.JointPL φ) (hψ : GenX.JointPL ψ) (K : ℕ) :
    ∃ L p, VardimReal.FeedbackPLProgram (sqSpec mat tr σ φ ψ) K L p := by
  choose Lφ pφ hLφ using hφ
  choose Lψ pψ hLψ using hψ
  have hL : ∀ k ∈ range K, 0 ≤ |σ k| * |Lφ k| + |Lψ k| := fun _ _ => by positivity
  have hle : ∀ k < K, |σ k| * |Lφ k| + |Lψ k| ≤ ∑ j ∈ range K, (|σ j| * |Lφ j| + |Lψ j|) := fun k hk =>
    single_le_sum hL (mem_range.2 hk)
  have hp : ∀ k < K, pφ k + pψ k ≤ ∑ j ∈ range K, (pφ j + pψ j) := fun k hk =>
    single_le_sum (f := fun j => pφ j + pψ j) (fun _ _ => Nat.zero_le _) (mem_range.2 hk)
  refine ⟨_, ∑ j ∈ range K, (pφ j + pψ j), ⟨sum_nonneg hL, fun k hk => ?_, fun b hb => ?_⟩⟩
  · exact ((hLφ k).const_mul (σ k)).mono ((abs_of_nonneg (by positivity)).le.trans
      ((le_add_of_nonneg_right (abs_nonneg _)).trans (hle k hk))) ((Nat.le_add_right _ _).trans (hp k hk))
  · exact (hLψ b).mono ((le_add_of_nonneg_left (by positivity)).trans (hle b hb))
      ((Nat.le_add_left _ _).trans (hp b hb))

/-- The row moment is at most 1 plus the column moments. -/
lemma rowMom_le {n K : ℕ} (hn : 1 ≤ n) (Ws : Idx M n → ℝ) (q : ℕ) :
    (∑ i, ‖GenX.gvarsT mat tr (GenX.xM σ φ ψ) n K Ws i‖ ^ q) / n ≤ 1 + ∑ k, colMom mat tr σ φ ψ n K Ws k q := by
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  calc (∑ i, ‖GenX.gvarsT mat tr (GenX.xM σ φ ψ) n K Ws i‖ ^ q) / n
      ≤ (∑ i, (1 + ∑ k, |GenX.gvarsT mat tr (GenX.xM σ φ ψ) n K Ws i k| ^ q)) / n :=
        div_le_div_of_nonneg_right (sum_le_sum fun i _ => norm_pow_le_one_add _ q) hn'.le
    _ = 1 + ∑ k, colMom mat tr σ φ ψ n K Ws k q := by
        rw [sum_add_distrib, sum_comm, add_div, sum_div]
        simp only [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, colMom]
        rw [mul_one_div_cancel hn'.ne', sum_div]

/-- **Bounded moments in expectation**: width-uniform bounds on the executed moments of the one-class spec bound
    E (1/n) Σ_i ‖row_i‖^q at every width n ≥ 1. -/
theorem integral_rowMom_le (hφ : GenX.JointPL φ) (hψ : GenX.JointPL ψ) {K : ℕ}
    (hU : ∃ Mb : ℕ → ℕ → ℝ, ∀ (N : Unit → ℕ) (ν : ℝ), VardimReal.Balanced N 1 ν → ∀ k < K, ∀ q : ℕ,
      Integrable (fun W => VardimReal.empMoment (sqSpec mat tr σ φ ψ) N W k q)
          (VardimReal.law (sqSpec mat tr σ φ ψ) N) ∧
        ∫ W, VardimReal.empMoment (sqSpec mat tr σ φ ψ) N W k q ∂VardimReal.law (sqSpec mat tr σ φ ψ) N ≤ Mb k q)
    (q : ℕ) : ∃ B : ℝ, ∀ n, 1 ≤ n →
      Integrable (fun Ws => (∑ i, ‖GenX.gvarsT mat tr (GenX.xM σ φ ψ) n K Ws i‖ ^ q) / n) (matsLaw M n) ∧
      ∫ Ws, (∑ i, ‖GenX.gvarsT mat tr (GenX.xM σ φ ψ) n K Ws i‖ ^ q) / n ∂matsLaw M n ≤ B := by
  obtain ⟨Mb, hMb⟩ := hU
  refine ⟨1 + ∑ k : Fin K, Mb k q, fun n hn => ?_⟩
  have hk : ∀ k : Fin K, Integrable (fun Ws => colMom mat tr σ φ ψ n K Ws k q) (matsLaw M n) ∧
      ∫ Ws, colMom mat tr σ φ ψ n K Ws k q ∂matsLaw M n ≤ Mb k q := fun k => by
    obtain ⟨hi, he⟩ := VardimReal.integral_empMoment mat tr σ φ ψ n k q
    obtain ⟨h1, h2⟩ := hMb (wd n) n (VardimReal.Balanced.const hn) k k.isLt q
    exact ⟨hi.1 h1, he ▸ h2⟩
  have hg : Integrable (fun Ws => 1 + ∑ k, colMom mat tr σ φ ψ n K Ws k q) (matsLaw M n) :=
    (integrable_const 1).add (integrable_finsetSum _ fun k _ => (hk k).1)
  have hm : Measurable fun Ws => (∑ i, ‖GenX.gvarsT mat tr (GenX.xM σ φ ψ) n K Ws i‖ ^ q) / n :=
    (measurable_sum _ fun i _ => ((measurable_pi_apply i).comp
      (GenX.measurable_gvarsTM mat tr σ (GenX.meas_xM σ hφ hψ) K)).norm.pow_const q).div_const _
  have hf : Integrable (fun Ws => (∑ i, ‖GenX.gvarsT mat tr (GenX.xM σ φ ψ) n K Ws i‖ ^ q) / n) (matsLaw M n) :=
    hg.mono' hm.aestronglyMeasurable (ae_of_all _ fun Ws => by
      rw [Real.norm_of_nonneg (by positivity)]
      exact rowMom_le mat tr σ φ ψ hn Ws q)
  refine ⟨hf, (integral_mono hf hg fun Ws => rowMom_le mat tr σ φ ψ hn Ws q).trans ?_⟩
  rw [integral_add (integrable_const 1) (integrable_finsetSum _ fun k _ => (hk k).1),
    integral_finsetSum _ fun k _ => (hk k).1]
  simp only [integral_const, probReal_univ, smul_eq_mul, one_mul]
  exact add_le_add le_rfl (sum_le_sum fun k _ => (hk k).2)

/-- **NETSOR⊤+ bounded moments, no rank hypothesis** (jointly pseudo-Lipschitz nonlinearities and moments), given
    the VarDim moment bound `hU` for feedback PL programs. -/
theorem netsor_moment_mom_bdd_jointPL (hφ : GenX.JointPL φ) (hψ : GenX.JointPL ψ) (K : ℕ)
    (hU : ∀ {L : ℝ} {p : ℕ}, VardimReal.FeedbackPLProgram (sqSpec mat tr σ φ ψ) K L p →
      ∃ Mb : ℕ → ℕ → ℝ, ∀ (N : Unit → ℕ) (ν : ℝ), VardimReal.Balanced N 1 ν → ∀ k < K, ∀ q : ℕ,
        Integrable (fun W => VardimReal.empMoment (sqSpec mat tr σ φ ψ) N W k q)
            (VardimReal.law (sqSpec mat tr σ φ ψ) N) ∧
          ∫ W, VardimReal.empMoment (sqSpec mat tr σ φ ψ) N W k q ∂VardimReal.law (sqSpec mat tr σ φ ψ) N ≤
            Mb k q) :
    MomBdd (fun n Ws => GenX.gvarsT mat tr (GenX.xM σ φ ψ) n K Ws) := fun q => by
  obtain ⟨L, p, hP⟩ := feedbackPL_sq mat tr σ φ ψ hφ hψ K
  obtain ⟨B, hB⟩ := integral_rowMom_le mat tr σ φ ψ hφ hψ (hU hP) q
  exact tight_of_integral_le (fun n Ws => by positivity) ((eventually_ge_atTop 1).mono hB)

#print axioms feedbackPL_sq
#print axioms integral_rowMom_le
#print axioms netsor_moment_mom_bdd_jointPL

end TensorEngine.Programs.NoRank
