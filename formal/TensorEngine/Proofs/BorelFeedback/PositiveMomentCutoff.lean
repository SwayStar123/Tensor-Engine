import TensorEngine.Proofs.BorelFeedback.PositiveMagnitude
import TensorEngine.Proofs.BorelFeedback.ReducedPositive

open Finset MeasureTheory ProbabilityTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs
open TensorEngine.Programs.Measurable (PolyBounded RestrictedAC retained)

variable {M L K k : ℕ} {P : Program M L} {q : StagePolicy L}

open TensorEngine.Programs.Measurable (GoodPrefix projU condF condK)

/-- Lift a reduced test to the full next-stage row for the Gaussian conditioning calculus. -/
def reducedTest (P : Program M L) {k : ℕ} (g : Row (Fintype.card ↑(P.pos k)) → ℝ) : Row k → ℝ :=
  fun u => g (pick (P.pos k) u)

/-- Moment cutoff data for a fixed test and exponent on a positive structural event. -/
def ConditionalMomentCutoff (P : Program M L) (T : PositivePrefix P q k)
    (g : Row (Fintype.card ↑(P.pos (k+1))) → ℝ) (s : ℕ) : Prop :=
    ∃ C : ℝ, ∃ U : ∀ n, Set (Fin n → Row k),
      (∀ n, MeasurableSet (U n) ∧ U n ⊆ T.event n) ∧
      resRate (k := k) (fun n => T.event n \ U n) ∧
      (∀ n E, E ∈ U n →
        (∀ i : Fin n, MemLp (condF P.mat P.tr P.X (P.same k) (P.opposite k) (reducedTest P g) E i)
          (4*s+4 : ℕ) (gaussianReal 0 1)) ∧
        avg (fun i => ∫ z, |condF P.mat P.tr P.X (P.same k) (P.opposite k)
          (reducedTest P g) E i z|^(4*s+4) ∂gaussianReal 0 1) ≤ C)

/-- Only a polynomial empirical moment of the conditional row sizes remains to be cut off. -/
lemma conditional_moments_from_magnitude (hp : 0 < P.pivot k) (T : PositivePrefix P q k)
    {g : Row (Fintype.card ↑(P.pos (k+1))) → ℝ} (hm : Measurable g) (hg : PolyBounded g)
    (s : ℕ)
    (hmag : ∀ p : ℕ, ∃ M₀ : ℝ, ∃ U : ∀ n, Set (Fin n → Row k),
      (∀ n, MeasurableSet (U n) ∧ U n ⊆ T.event n) ∧
      resRate (k := k) (fun n => T.event n \ U n) ∧
      ∀ n E, E ∈ U n → avg (fun i => (positiveConditionalMagnitude P E i)^p) ≤ M₀) :
    ConditionalMomentCutoff P T g s := by
  let d := Fintype.card ↑(P.pos k)
  let f (w : Row (d+1)) := g ((positiveSplit P k hp).symm (Fin.init w,w (Fin.last d)))
  have hF : Measurable f := hm.comp ((positiveSplit P k hp).symm.measurable.comp
    ((measurable_pi_iff.2 fun _ => measurable_pi_apply _).prodMk (measurable_pi_apply _)))
  have hgF : PolyBounded f := by
    obtain ⟨C,hC,p,h⟩ := hg.exists_nonneg
    refine ⟨C*2^p,p,fun w => (h _).trans ?_⟩
    have h₁ : ‖Fin.init w‖ ≤ ‖w‖ :=
      (pi_norm_le_iff_of_nonneg (norm_nonneg w)).2 fun _ => norm_le_pi_norm w _
    have h₂ : |w (Fin.last d)| ≤ ‖w‖ := norm_le_pi_norm w _
    have hB := norm_positiveSplit_symm_le (P := P) hp (Fin.init w) (w (Fin.last d))
    calc
      _ ≤ C * (2*(1+‖w‖))^p :=
        mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) (by linarith) p) hC
      _ = _ := by rw [mul_pow,mul_assoc]
  have hModel {n : ℕ} (E : Fin n → Row k) (i : Fin n) (z : ℝ) :
      condF P.mat P.tr P.X (P.same k) (P.opposite k) (reducedTest P g) E i z =
        f (Fin.snoc (α := fun _ => ℝ) (pick (P.pos k) (P.resampled E i))
          (Programs.Measurable.condMean P.mat P.tr P.X (P.same k) (P.opposite k) E i +
           Programs.Measurable.condScale P.mat P.tr P.X (P.opposite k) E i * z)) := by
    let y := Programs.Measurable.condMean P.mat P.tr P.X (P.same k) (P.opposite k) E i +
      Programs.Measurable.condScale P.mat P.tr P.X (P.opposite k) E i * z
    have he := positiveSplit_pick (P := P) hp
      (Fin.snoc (α := fun _ => ℝ) (P.resampled E i) y)
    simp only [Fin.init_snoc,Fin.snoc_last] at he
    have he' := congrArg (positiveSplit P k hp).symm he
    simp only [MeasurableEquiv.symm_apply_apply] at he'
    unfold f
    simp only [Fin.init_snoc,Fin.snoc_last]
    exact congrArg g he'
  obtain ⟨C,hC,p,hg'⟩ := hgF.exists_nonneg
  let e := 4*s+4
  obtain ⟨M₀,U,hU,hRate,hAvg⟩ := hmag (p*e)
  let J := C^e * ∫ z : ℝ, (1+|z|)^(p*e) ∂gaussianReal 0 1
  have hJ : 0 ≤ J := mul_nonneg (pow_nonneg hC _) (integral_nonneg fun _ => by positivity)
  refine ⟨M₀*J,U,hU,hRate,fun n E hE => ⟨?_,?_⟩⟩
  · intro i
    rw [funext (hModel E i)]
    exact affine_snoc_test_memLp hF hgF _ _ _ e
  · have hrow (i : Fin n) :
        (∫ z, |condF P.mat P.tr P.X (P.same k) (P.opposite k) (reducedTest P g) E i z|^e
          ∂gaussianReal 0 1) ≤ (positiveConditionalMagnitude P E i)^(p*e) * J := by
      simp_rw [hModel]
      have h := affine_snoc_test_moment_le hC hF hg' (pick (P.pos k) (P.resampled E i))
        (Programs.Measurable.condMean P.mat P.tr P.X (P.same k) (P.opposite k) E i)
        (Programs.Measurable.condScale P.mat P.tr P.X (P.opposite k) E i) e
      refine h.trans_eq ?_
      dsimp [positiveConditionalMagnitude,J]
      ring
    calc
      _ ≤ avg (fun i => (positiveConditionalMagnitude P E i)^(p*e)*J) :=
        Programs.Measurable.winAvg_mono _ fun i _ => hrow i
      _ = avg (fun i => (positiveConditionalMagnitude P E i)^(p*e))*J :=
        Programs.Measurable.winAvg_mul_const _ _ _
      _ ≤ M₀*J := mul_le_mul_of_nonneg_right (hAvg n E hE) hJ

/-- Truncate to a further high-probability prefix event so conditional test moments are uniformly bounded. -/
lemma positive_conditional_moments (h : q.Valid P K) (hk : k < K) (hp : 0 < P.pivot k)
    (hs : q.Invariant P k) (hseed : SeedRates P q k) (T : PositivePrefix P q k)
    (hT : ∀ n, T.event n ⊆ P.resampled ⁻¹' q.event P)
    {g : Row (Fintype.card ↑(P.pos (k+1))) → ℝ} (hm : Measurable g) (hg : PolyBounded g)
    (s : ℕ) :
    ConditionalMomentCutoff P T g s :=
  conditional_moments_from_magnitude hp T hm hg s
    (positive_magnitude_cutoff h hk hp hs hseed T hT)

end TensorEngine.BorelFeedback
