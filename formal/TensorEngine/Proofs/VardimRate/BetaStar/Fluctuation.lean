import TensorEngine.Proofs.VardimRate.BetaStar.EventRates
import TensorEngine.Proofs.VardimRate.BetaStar.ProjectionFluctuation
import TensorEngine.Proofs.VardimRate.BetaStar.UniformRoot

open MeasureTheory ProbabilityTheory Finset
open scoped ENNReal InnerProductSpace

noncomputable section

namespace TensorEngine.VardimReal.BetaStar.Program

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (P : Program C)

/-- Root-width Stein fluctuations and the innovation projections. -/
theorem fluctuation_probability (p q : ℕ) (hp : P.Valid p q) (hD : 1 ≤ P.depth)
    (R K : ℝ) (hR : 1 ≤ R) (hK : 0 < K) :
    let β := exponent P.depth p (P.outDegree p q)
    ∃ M₀ > (0 : ℝ), ∀ M ≥ M₀, ∀ δ c₀ : ℝ, 0 < δ → δ ≤ 1 → 0 < c₀ → c₀ ≤ 1 →
      P.EventRate R β (fun n => {x | ¬ P.FluctuationGood n x p q K M δ
        (c₀ * (minDim n : ℝ) ^ β)}) := by
  classical
  let β := exponent P.depth p (P.outDegree p q)
  let r := 1+(p+1)^(P.depth/2)
  let J := Fin P.T × Fin P.T
  have hb : 0 < β := lt_min zero_lt_one (lt_min (by positivity) (by positivity))
  have hr : 2 ≤ r := by
    unfold r
    have h : 1 ≤ (p+1)^(P.depth/2) := Nat.one_le_pow' _ _
    omega
  have hβ : β ≤ 1/((r:ℝ)-1) := by
    have h : (r:ℝ)-1 = ((p:ℝ)+1)^(P.depth/2) := by
      unfold r
      push_cast
      ring
    rw [h]
    exact (min_le_right _ _).trans (min_le_left _ _)
  have bound (u : J) :
      ∃ A > (0 : ℝ), ∀ c₀ > (0 : ℝ), c₀ ≤ 1 →
        P.EventRate R β (fun n => {x | ∃ θ : P.Params, θ.Bounded K ∧
          A*Real.sqrt (c₀*(minDim n:ℝ)^β) <
            |Real.sqrt (n (P.spec.inputClass u.1))*
              (P.rowAverage n x (P.spec.inputClass u.1) (fun z => z u.2*P.rowH θ z u.1) -
               P.rowMean (P.spec.inputClass u.1) (fun z => z u.2*P.rowH θ z u.1))|}) := by
    obtain ⟨H⟩ := P.hObservable p q hp K hK u.1
    exact P.uniformRoot_rate p q hp hR hK.le hb (P.spec.inputClass u.1)
      r hr hβ _ ((P.coordObservable K u.2).mul P H)
  choose m hm hmR using bound
  let M₀ := 1+Real.sqrt R*∑ u : J, m u
  have hM₀ : 0 < M₀ := by
    unfold M₀
    positivity [sum_nonneg (s := (univ : Finset J)) (fun i _ => (hm i).le)]
  refine ⟨M₀,hM₀,?_⟩
  intro M hM δ c₀ _ _ hc₀ hc₁
  let Y (n : C → ℕ) := c₀*(minDim n:ℝ)^β
  let E (u : J) (n : C → ℕ) : Set (P.Sample n) := {x | ∃ θ : P.Params, θ.Bounded K ∧
    m u*Real.sqrt (Y n) <
     |Real.sqrt (n (P.spec.inputClass u.1))*
       (P.rowAverage n x (P.spec.inputClass u.1) (fun z => z u.2*P.rowH θ z u.1) -
        P.rowMean (P.spec.inputClass u.1) (fun z => z u.2*P.rowH θ z u.1))|}
  let J' := {u : J // u.1 < u.2}
  let F (u : J') (n : C → ℕ) : Set (P.Sample n) :=
    {x | Real.sqrt (Y n) ≤ |⟪(P.queries n).unit (P.inputs n x.1) u.val.1, P.G n x u.val.2⟫_ℝ|}
  have hF (u : J') : P.EventRate R β (F u) := by
    refine ⟨2,by positivity,c₀/2,by positivity,0,fun n hn _ => ?_⟩
    have H := P.innovation_projection_tail n p q hp hn.pos u.val.1 u.val.2 u.property
      (Real.sqrt (Y n)) (Real.sqrt_nonneg _)
    refine H.trans_eq ?_
    rw [Real.sq_sqrt (by
      unfold Y
      positivity)]
    congr 1
    unfold Y
    ring
  let Eall (n : C → ℕ) := ⋃ u ∈ (univ : Finset J), E u n
  let Fall (n : C → ℕ) := ⋃ u ∈ (univ : Finset J'), F u n
  have hEF := P.eventRate_union
    (P.eventRate_finite_union univ E (fun i _ => hmR i c₀ hc₀ hc₁))
    (P.eventRate_finite_union univ F (fun i _ => hF i))
  obtain ⟨A,hA,b,hb',N,hN⟩ := hEF
  refine ⟨A,hA,b,hb',N,fun n hn hnN => ?_⟩
  refine (measure_mono (show {x | ¬P.FluctuationGood n x p q K M δ (Y n)} ⊆ Eall n ∪ Fall n from ?_)).trans
    (hN n hn hnN)
  intro x hx
  by_contra Hx
  have hM₀₁ : 1 ≤ M₀ := by
    unfold M₀
    exact le_add_of_nonneg_right (mul_nonneg (Real.sqrt_nonneg R) (sum_nonneg fun u _ => (hm u).le))
  have hM1 : 1 ≤ M := hM₀₁.trans hM
  have hboundM (u : J) : Real.sqrt R*m u ≤ M := by
    have hh : m u ≤ ∑ i : J, m i := single_le_sum (fun j _ => (hm j).le) (mem_univ u)
    exact ((mul_le_mul_of_nonneg_left hh (Real.sqrt_nonneg _)).trans
      (le_add_of_nonneg_left zero_le_one)).trans hM
  have hE (u : J) : x ∉ E u n := fun h =>
    Hx (Or.inl (Set.mem_iUnion.2 ⟨u,Set.mem_iUnion.2 ⟨mem_univ _,h⟩⟩))
  have hF (u : J') : x ∉ F u n := fun h =>
    Hx (Or.inr (Set.mem_iUnion.2 ⟨u,Set.mem_iUnion.2 ⟨mem_univ _,h⟩⟩))
  have hOld (r t : Fin P.T) (hrt : r < t) :
      |⟪(P.queries n).unit (P.inputs n x.1) r,P.G n x t⟫_ℝ| ≤ M*Real.sqrt (Y n) := by
    exact (le_of_not_ge (hF ⟨(r,t),hrt⟩)).trans
      (le_mul_of_one_le_left (Real.sqrt_nonneg _) hM1)
  apply hx
  refine ⟨?_,fun t s hs r hr => hOld r s (mem_filter.mp hr).2.1,
    fun t s hs r hr hsr => hOld s r hsr⟩
  intro θ hθ t s hs
  let c := P.spec.inputClass t
  let w := n (P.spec.source (P.spec.mat t))
  let v := P.rowAverage n x c (fun z => z s*P.rowH θ z t)-P.rowMean c (fun z => z s*P.rowH θ z t)
  have h0 : |Real.sqrt (n c)*v| ≤ m (t,s)*Real.sqrt (Y n) := by
    by_contra! h
    exact hE (t,s) ⟨θ,hθ,h⟩
  have hp : (0:ℝ) < w := by exact_mod_cast hn.pos (P.spec.source (P.spec.mat t))
  have hsqrt : Real.sqrt (n c) / Real.sqrt w ≤ Real.sqrt R := by
    rw [← Real.sqrt_div (Nat.cast_nonneg _)]
    apply Real.sqrt_le_sqrt
    apply (div_le_iff₀ hp).2
    exact (hn.upper c).trans (mul_le_mul_of_nonneg_left
      (hn.lower (P.spec.source (P.spec.mat t))) (zero_le_one.trans hR))
  have he : (n c:ℝ)/Real.sqrt w*v = (Real.sqrt (n c)/Real.sqrt w)*(Real.sqrt (n c)*v) := by
    have hh := Real.sq_sqrt (Nat.cast_nonneg (α := ℝ) (n c))
    calc
      _ = (Real.sqrt (n c))^2 / Real.sqrt w * v := congrArg (fun y : ℝ => y / Real.sqrt w*v) hh.symm
      _ = _ := by ring
  change |(n c:ℝ)/Real.sqrt w*v| ≤ M*Real.sqrt (Y n)
  rw [he,abs_mul,abs_of_nonneg (by positivity)]
  exact (mul_le_mul hsqrt h0 (abs_nonneg _) (Real.sqrt_nonneg _)).trans
    (by
      rw [← mul_assoc]
      exact mul_le_mul_of_nonneg_right (hboundM _) (Real.sqrt_nonneg _))

end TensorEngine.VardimReal.BetaStar.Program
