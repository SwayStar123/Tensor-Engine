import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.PairingCore
import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.SynthesisNorm
import Mathlib.Analysis.Calculus.IteratedDeriv.Lemmas

open MeasureTheory Filter Set
open scoped ENNReal Matrix RealInnerProductSpace

noncomputable section

namespace TensorEngine.Programs.OuterNG.Transcript

open OuterAS OuterRate

variable {M V d n K : ℕ}

private lemma weighted_likelihood_second (b z l v : ℝ) (h : ℕ) :
    iteratedDeriv 2 (fun w => w^h * likelihood b z l w) v =
      ∑ i : Fin 3, (Nat.choose 2 i.val : ℝ) * ((h.descFactorial i.val : ℝ) * v^(h-i.val)) *
        iteratedDeriv (2-i.val) (likelihood b z l) v := by
  have hs : ContDiff ℝ 2 (likelihood b z l) := by
    unfold likelihood
    fun_prop
  have hp : ContDiffAt ℝ 2 (fun w : ℝ => w^h) v := (contDiff_id.pow h).contDiffAt
  rw [Fin.sum_univ_eq_sum_range (f := fun i : ℕ => (Nat.choose 2 i : ℝ) *
    ((h.descFactorial i : ℝ) * v^(h-i)) * iteratedDeriv (2-i) (likelihood b z l) v),
    iteratedDeriv_fun_mul hp hs.contDiffAt]
  simp only [iteratedDeriv_pow]

/-- The conditional likelihood identity puts every tested vector on the same draw. -/
lemma common_base_pairing_eq (P : PrimitiveProgram M V d) (c : Fin d → ℝ)
    (E : EntryLaws M) (L θ r : ℝ) (hb : 0 < Real.cos θ)
    (φ : Inputs V n × Rows n K → EuclideanSpace ℝ (Fin n × Fin K)) (hφ : boundedTest φ)
    (A : PrimitiveDraw M V n → Fin (K+1) → Idx M n → EuclideanSpace ℝ (Fin n × Fin K))
    (hA : ∀ h e, Measurable fun y => A y h e)
    (hframe : ∃ B : ℝ, ∃ D : ℕ, ∀ y,
      (∀ v e, transcriptTangent P K c (shiftedDraw P K c y e v) e = ∑ h, v^h.val • A y h e) ∧
      ∀ h, FrameBound (A y h) n h (B * (frameSize P K c y)^D))
    (hI : ∀ (e : Idx M n) (h : Fin (K+1)) (i : Fin 3),
      Integrable (fun z =>
        let Y := mixDraw θ z
        weightedScore (K := K) P c L θ r h.val i.val e z * ⟪φ (Y.1, matMulOutputs P K c Y), A Y h e⟫)
        (mixLaw E V n)) :
    let a := Real.sin θ
    let b := Real.cos θ
    (∑ e, ∫ t, let u := t.2 e
                let x := a*u
                (u * x^2 * (1-r) - a*x) *
                  iteratedDeriv 2 (meanTest (goodTest P c L φ e) t.1 (a • t.2) b e) (r*x)
        ∂drawLaw E V n) =
      ∫ z, let Y := mixDraw θ z
           ⟪φ (Y.1, matMulOutputs P K c Y),
             ∑ h : Fin (K+1), ∑ i : Fin 3, ∑ e : Idx M n, weightedScore (K := K) P c L θ r h.val i.val e z • A Y h e⟫
        ∂mixLaw E V n := by
  classical
  dsimp only
  let a := Real.sin θ
  let b := Real.cos θ
  let μ := drawLaw E V n
  let ν := stdG (Idx M n)
  let f := fun (e : Idx M n) (z : MixDraw M V n) =>
    let Y := mixDraw θ z
    ∑ h : Fin (K+1), ∑ i : Fin 3,
      weightedScore (K := K) P c L θ r h.val i.val e z * ⟪φ (Y.1, matMulOutputs P K c Y), A Y h e⟫
  have hf (e : Idx M n) : Integrable (f e) (μ.prod ν) := by
    apply integrable_finsetSum
    intro h _
    exact integrable_finsetSum _ (fun i _ => hI e h i)
  have hpoint (e : Idx M n) (t : PrimitiveDraw M V n) :
      (t.2 e * (a*t.2 e)^2 * (1-r) - a*(a*t.2 e)) *
        iteratedDeriv 2 (meanTest (goodTest P c L φ e) t.1 (a • t.2) b e) (r*(a*t.2 e)) =
          ∫ G, f e (t,G) ∂ν := by
    let u := t.2 e
    let x := a*u
    let v := (r-1)*x
    let q := u*x^2*(1-r)-a*x
    have hm : (a • t.2) e + v = r*x := by
      change x + (r-1)*x = _
      ring
    have he := meanTest_fibre_second P c L φ hφ t.1 (a • t.2) hb e v A hA hframe
    rw [hm] at he
    change q * iteratedDeriv 2 (meanTest (goodTest P c L φ e) t.1 (a • t.2) b e) (r*x) = _
    rw [he, ← integral_const_mul]
    apply integral_congr_ae
    refine ae_of_all _ fun G => ?_
    let Y : PrimitiveDraw M V n := mixDraw θ (t,G)
    let s := (Y.1, matMulOutputs P K c Y)
    let Q := observedProjection P c s.1 s.2
    by_cases hs : s ∈ goodLeverage P c L
    · change q * (goodLeverage P c L).indicator (fun _ => ⟪φ s,
        ∑ h : Fin (K+1), (iteratedDeriv 2
          (fun w => w^h.val * likelihood b (observedScore Q G e) (leverageOf Q e) w) v) • A Y h e⟫) s =
        f e (t,G)
      rw [Set.indicator_of_mem hs]
      have hw (h : Fin (K+1)) (i : Fin 3) :
          weightedScore (K := K) P c L θ r h.val i.val e (t,G) =
            taylorWeight a r u h.val i.val *
              iteratedDeriv (2-i.val) (likelihood b (observedScore Q G e) (leverageOf Q e)) v := by
        change (goodLeverage P c L).indicator (fun _ => taylorWeight a r u h.val i.val *
          iteratedDeriv (2-i.val) (likelihood b (observedScore Q G e) (leverageOf Q e)) v) s = _
        exact Set.indicator_of_mem hs _
      simp only [f, hw, inner_sum, real_inner_smul_right, weighted_likelihood_second,
        Finset.sum_mul, Finset.mul_sum]
      refine Finset.sum_congr rfl fun h _ => ?_
      refine Finset.sum_congr rfl fun i _ => ?_
      change q * ((Nat.choose 2 i.val : ℝ) * ((h.val.descFactorial i.val : ℝ) * v^(h.val-i.val)) *
          iteratedDeriv (2-i.val) (likelihood b (observedScore Q G e) (leverageOf Q e)) v *
          ⟪φ s, A Y h e⟫) =
        (taylorWeight a r u h.val i.val
          * iteratedDeriv (2-i.val) (likelihood b (observedScore Q G e) (leverageOf Q e)) v) * ⟪φ s, A Y h e⟫
      unfold taylorWeight q v x
      ring
    · change q * (goodLeverage P c L).indicator _ s = f e (t,G)
      rw [Set.indicator_of_notMem hs, mul_zero]
      have hw (h : Fin (K+1)) (i : Fin 3) :
          weightedScore (K := K) P c L θ r h.val i.val e (t,G) = 0 := by
        change (goodLeverage P c L).indicator (fun _ => taylorWeight a r u h.val i.val *
          iteratedDeriv (2-i.val) (likelihood b (observedScore Q G e) (leverageOf Q e)) v) s = 0
        exact Set.indicator_of_notMem hs _
      simp only [f, hw, zero_mul, Finset.sum_const_zero]
  calc
    _ = ∑ e, ∫ t, ∫ G, f e (t,G) ∂ν ∂μ := by
      refine Finset.sum_congr rfl fun e _ => ?_
      exact integral_congr_ae (ae_of_all _ (hpoint e))
    _ = ∑ e, ∫ z, f e z ∂mixLaw E V n :=
      Finset.sum_congr rfl fun e _ => (integral_prod _ (hf e)).symm
    _ = ∫ z, ∑ e, f e z ∂mixLaw E V n :=
      (integral_finsetSum _ fun e _ => hf e).symm
    _ = _ := by
      apply integral_congr_ae
      refine ae_of_all _ fun z => ?_
      simp only [f, inner_sum, real_inner_smul_right]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun h _ => ?_
      rw [Finset.sum_comm]

end TensorEngine.Programs.OuterNG.Transcript
