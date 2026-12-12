import TensorEngine.Proofs.VardimRate.BorelTails.BoundedSection
import TensorEngine.Proofs.VardimRate.BorelTails.JointTests
import TensorEngine.Proofs.VardimRate.BorelTails.WindowError

open Filter MeasureTheory
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.Programs.Measurable

open VardimReal.BorelTails

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ}
    {φ : (k : ℕ) → (Fin k → ℝ) → ℝ} {θ : ℕ → ℝ} {A : Design mat tr σ φ θ}
    {β : ℝ} {k : ℕ}

open ProbabilityTheory Matrix
open scoped RealInnerProductSpace

/-- Uniform conditional bound for a single past. -/
def TrialBound {n : ℕ} (H : (Fin k → ℝ) × ℝ → ℝ) (D δ : ℝ)
    (e : Fin n → Fin k → ℝ) (U : ℝ≥0∞) : Prop :=
  ∀ P : Matrix (Fin n) (Fin n) ℝ, P.transpose = P → P * P = P →
    (∀ i, P i i ≤ 1/4) → P.trace ≤ D →
    ∀ F : Fin n → ℝ → ℝ, (∀ i, Measurable (F i)) → (∀ i y, |F i y| ≤ H (e i,y)) →
      stdPi n {w | δ ≤ |(∑ i, (F i (w i - (P *ᵥ w) i) -
        ∫ y, F i y ∂gaussianReal 0 1)) / n|} ≤ U

variable {z : A.ι} {e : Fin (A.N z) → Fin k → ℝ}

/-- The trial functions are evaluated on every fresh normal, without imposing the next stopping event. -/
lemma active_response (hp : PositivePrefix A k z e) {f : (Fin (k+1) → ℝ) → ℝ} (hf : Measurable f)
    {t η : ℝ} (ht : 0 < t) (hη : A.N z*η ≤ (A.r z (A.oOut k):ℝ)/4)
    {H : (Fin k → ℝ) × ℝ → ℝ} (hH : ∀ x, 0 ≤ H x) {U : ℝ≥0∞}
    {J : Fin (A.N z) → ℝ} (hj : ∀ i, 0 ≤ J i) (hs : ∑ i, J i ≤ A.N z*(η*t))
    (G : (Fin k → ℝ) → ℝ) (Z : Predictor (k+1)) :
    let ν := limLaw mat tr σ φ θ k
    let SU := retained mat tr σ φ ν (oppClass mat tr k)
    let u := prefixRows A k z e
    let a := regCoefN mat tr σ φ ν (A.X z) (A.ω z (oppClass mat tr k)) e
    let m := fun i => ⟪a,regVec mat tr σ φ ν (u i)⟫
    let s := gsNrm (cls mat tr) (GenX.xin (A.X z) u) k
    TrialBound H SU.card (η*t) e U →
    (∀ i y, |f (Fin.snoc (α := fun _ => ℝ) (u i) (m i + s*y))| ≤ H (e i,y)) →
    (∀ i, |rowSmooth f (u i) (m i) s - G (u i)| ≤ J i) →
    |winAvg (A.r z (A.oOut k)) (fun i => G (u i)) - Z (A.factors z) f| < 1/2*t →
    stdPi (A.N z) {w | snocCol (e,w) ∈ movingEvent A (k+1) Z z (A.oOut k) f t} ≤ U := by
  intro ν SU u a m s hb hdom hc hg
  let SX := retained mat tr σ φ ν (cls mat tr k)
  let r := A.r z (A.oOut k)
  let x := GenX.xin (A.X z) u
  let P := projU x SU
  let F := fun i y => f (Fin.snoc (α := fun _ => ℝ) (u i) (m i+s*y))
  let T := fun (i : Fin (A.N z)) y => if i.val < r then F i y else 0
  have hm (i) : Measurable (T i) := by
    unfold T
    split
    · exact (measurable_section hf _).comp (measurable_const.add (measurable_const.mul measurable_id))
    exact measurable_const
  have hd (i y) : |T i y| ≤ H (e i,y) := by
    unfold T
    split
    · exact hdom _ _
    rw [abs_zero]
    exact hH _
  obtain ⟨_,_,_,hu,_,_⟩ := hp.1
  refine le_trans (measure_mono ?_) (hb P (projU_transpose x SU)
    (projU_mul_self x SU hu) hp.2 (projU_trace x SU hu).le T hm hd)
  intro w hw
  let Y := fun i => f (prefixRows A (k+1) z (snocCol (e,w)) i)
  let K := fun i => rowSmooth f (u i) (m i) s
  have hY : t ≤ |winAvg r Y - Z (A.factors z) f| := hw
  have he (i : Fin (A.N z)) :
      T i (w i - (P *ᵥ w) i) - (∫ y, T i y ∂gaussianReal 0 1) =
      if i.val < r then Y i - K i else 0 := by
    by_cases hi : i.val < r
    · have hmean : condMean mat tr (A.X z) SX SU e i = m i := by
        apply condMean_eq_inner
        intro j hj
        rw [xin_opp z u (mem_retained_iff.1 hj).2.1,ite_eq_left hi]
      simp only [T,ite_eq_left hi,Y,projected_response hp]
      rw [hmean]
      rfl
    simp [T,hi]
  change η*t ≤ |(∑ i, (T i (w i - (P *ᵥ w) i) - ∫ y, T i y ∂gaussianReal 0 1)) / A.N z|
  simp_rw [he]
  exact window_error (A.N_pos z) (A.r_pos z _) ht hη Y K _ J hj hs (fun i _ => hc i) hg hY

end TensorEngine.Programs.Measurable
