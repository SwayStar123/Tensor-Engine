import TensorEngine.Proofs.VardimRate.BetaStar.EventRates
import TensorEngine.Proofs.VardimRate.BetaStar.GateObservables
import TensorEngine.Proofs.VardimRate.BetaStar.GaussianAverage
import TensorEngine.Proofs.VardimRate.BetaStar.GaussianRows
import TensorEngine.Proofs.VardimRate.BetaStar.NetBound
import TensorEngine.Proofs.VardimRate.BetaStar.ParameterNet

open MeasureTheory ProbabilityTheory Finset
open scoped ENNReal InnerProductSpace

noncomputable section

namespace TensorEngine.VardimReal.BetaStar.Program

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (P : Program C)

/-- A single family of controlled observables obeys a width-uniform sample-mean bound. -/
theorem uniformObservable_rate (p q : ℕ) (hp : P.Valid p q) {R β K : ℝ} (hK : 0 ≤ K)
    (c : C) (r : ℕ) (hr : 0 < r) (hβ : β ≤ min 1 (2/(r:ℝ)))
    (F : P.Params → (Fin P.T → ℝ) → ℝ) (H : P.ObservableControl K r F)
    (δ : ℝ) (hδ : 0 < δ) (hδ₁ : δ ≤ 1) :
    P.EventRate R β (fun n => {x | ∃ θ : P.Params, θ.Bounded K ∧
      δ < |P.rowAverage n x c (F θ)-P.rowMean c (F θ)|}) := by
  let W (z : Fin P.T → ℝ) := 1+‖z‖^r
  let I := ∫ z, W z ∂Programs.stdPi P.T
  let M := I+1
  have hI : 0 ≤ I := integral_nonneg fun _ => by positivity
  let L := 1+H.lip*(M+I)
  have hL : 0 < L := by unfold L M; positivity [H.lip_nonneg]
  let ε := δ/(2*L)
  have hε : 0 < ε := div_pos hδ (by positivity)
  obtain ⟨S,_,hS,hcover⟩ := P.params_grid K ε hK hε
  let HM := H.masked P c
  obtain ⟨A,hA,b,hb,N,hconc⟩ := gaussian_average P.T r hr H.growth (δ/2)
    (by positivity) (by linarith)
  obtain ⟨A',hA',b',hb',N',henv⟩ := gaussian_average P.T r hr 1 1 zero_lt_one le_rfl
  let a := min b b'
  let B := A'+(S.card:ℝ)*A
  have ha : 0 < a := lt_min hb hb'
  have hB : 0 < B := by unfold B; positivity
  refine ⟨B,hB,a,ha,max N N',?_⟩
  intro n hn hN
  let ν := minDim n
  let m := n c
  let P₀ := P.sampleLaw n
  let Q₀ := Measure.pi fun _ : Fin m => Programs.stdPi P.T
  have hν₁ : (1:ℝ) ≤ ν := by exact_mod_cast hn.one_le
  have hm₁ : (1:ℝ) ≤ m := hν₁.trans (hn.lower c)
  have hm : (0:ℝ) < m := zero_lt_one.trans_le hm₁
  have hnm : max N N' ≤ m := hN.trans (by exact_mod_cast hn.lower c)
  let U (z : Fin m → Fin P.T → ℝ) := (∑ i, W (z i))/m
  let D (z : Fin m → Fin P.T → ℝ) (θ : P.Params) :=
    (∑ i, F θ (z i))/m-P.rowMean c (F θ)
  let Z (x : P.Sample n) := P.gaussianRow n x c
  let E := Z ⁻¹' {z | M < U z}
  have hbudget : L*ε+δ/2 ≤ δ := by
    have he : L*ε = δ/2 := by unfold ε; field_simp
    rw [he]
    linarith
  have hLip (x : P.Sample n) (hx : x ∉ E) (θ ψ : P.Params) (hθ : θ.Bounded K) (hψ : ψ.Bounded K) :
      |D (Z x) θ-D (Z x) ψ| ≤ L*θ.gap ψ := by
    have hx' : U (Z x) ≤ M := le_of_not_gt hx
    have hgap : 0 ≤ θ.gap ψ := le_trans (norm_nonneg _) (le_max_left _ _)
    have hsample : |(∑ i, F θ (Z x i))/m-(∑ i, F ψ (Z x i))/m| ≤ H.lip*θ.gap ψ*M := by
      rw [← sub_div,← sum_sub_distrib,abs_div,abs_of_pos hm]
      calc
        _ ≤ (∑ i, |F θ (Z x i)-F ψ (Z x i)|)/m :=
          div_le_div_of_nonneg_right (abs_sum_le_sum_abs _ _) hm.le
        _ ≤ (∑ i, H.lip*θ.gap ψ*W (Z x i))/m :=
          div_le_div_of_nonneg_right (sum_le_sum fun i _ => H.difference θ ψ hθ hψ (Z x i)) hm.le
        _ ≤ _ := by
          rw [← mul_sum,mul_div_assoc]
          exact mul_le_mul_of_nonneg_left hx' (mul_nonneg H.lip_nonneg hgap)
    have hmean : |P.rowMean c (F θ)-P.rowMean c (F ψ)| ≤ (H.lip*I)*θ.gap ψ :=
      P.observable_mean_lip HM θ ψ hθ hψ
    unfold D
    rw [sub_sub_sub_comm]
    have htriangle (x y : ℝ) : |x-y| ≤ |x| +|y| := by
      simpa only [sub_eq_add_neg,abs_neg] using abs_add_le x (-y)
    exact ((htriangle _ _).trans (add_le_add hsample hmean)).trans
      (by unfold L; nlinarith only [hgap])
  let α : ℝ := min 1 (2/(r:ℝ))
  let ef := Real.exp (-(a*(ν:ℝ)^β))
  have hpow : (ν:ℝ)^β ≤ (m:ℝ)^α :=
    (Real.rpow_le_rpow_of_exponent_le hν₁ hβ).trans
      (Real.rpow_le_rpow (by positivity) (hn.lower c) (le_min zero_le_one (by positivity)))
  have rexp (u : ℝ) (hu : a ≤ u) (h₀ : 0 ≤ u) : Real.exp (-(u*(m:ℝ)^α)) ≤ ef :=
    Real.exp_le_exp.mpr (neg_le_neg (mul_le_mul hu hpow (Real.rpow_nonneg (by positivity) _) h₀))
  have hE : P₀ E ≤ ENNReal.ofReal (A'*ef) := by
    have hU : Measurable U := (measurable_sum _ fun i _ =>
      (((measurable_pi_apply i).norm.pow_const r).const_add 1)).div_const _
    change P₀ (Z ⁻¹' {z | M < U z}) ≤ _
    rw [P.gaussian_row_event n p q hp hn.pos c _ (measurableSet_lt measurable_const hU)]
    have hsub : (fun (z : Fin m → Fin P.T → ℝ) (i : Fin m) => P.mask c (z i)) ⁻¹' {z | M < U z} ⊆
        {z : Fin m → Fin P.T → ℝ | 1 ≤ |(∑ i, (W (z i)-I))/m|} := by
      intro z hz
      change M < U (fun i => P.mask c (z i)) at hz
      have hx : U (fun i => P.mask c (z i)) ≤ U z :=
        div_le_div_of_nonneg_right (sum_le_sum fun i _ => add_le_add_right
          (pow_le_pow_left₀ (norm_nonneg _) (P.norm_mask_le c (z i)) _) _) hm.le
      rw [Set.mem_setOf_eq,sum_sub_distrib,sum_const,card_univ,Fintype.card_fin,nsmul_eq_mul,
        sub_div,mul_div_cancel_left₀ _ hm.ne']
      exact (show 1 ≤ U z-I by unfold M at hz; linarith only [hz,hx]).trans (le_abs_self _)
    refine (measure_mono hsub).trans ((henv m ((le_max_right _ _).trans hnm) W (by fun_prop)
      (fun z => by unfold W; rw [abs_of_nonneg (by positivity),one_mul])).trans ?_)
    exact ENNReal.ofReal_le_ofReal (mul_le_mul_of_nonneg_left (rexp b' (min_le_right _ _) hb'.le) hA'.le)
  have htail (θ : P.Params) (ht : θ ∈ S) :
      P₀ {x | δ/2 ≤ |D (Z x) θ|} ≤ ENNReal.ofReal (A*ef) := by
    have hmD : Measurable fun z => D z θ :=
      ((measurable_sum _ fun i _ => (H.measurable θ (hS θ ht)).comp (measurable_pi_apply i)).div_const _).sub_const _
    change P₀ (Z ⁻¹' {z | δ/2 ≤ |D z θ|}) ≤ _
    rw [P.gaussian_row_event n p q hp hn.pos c _ (measurableSet_le measurable_const hmD.abs)]
    change Q₀ {z | δ/2 ≤ |D (fun i => P.mask c (z i)) θ|} ≤ _
    have he (z : Fin m → Fin P.T → ℝ) :
        D (fun i => P.mask c (z i)) θ =
          (∑ i, (F θ (P.mask c (z i))-P.rowMean c (F θ)))/m := by
      unfold D
      rw [sum_sub_distrib,sum_const,card_univ,Fintype.card_fin,nsmul_eq_mul,sub_div,
        mul_div_cancel_left₀ _ hm.ne']
    simp only [he]
    refine (hconc m ((le_max_left _ _).trans hnm) (fun z => F θ (P.mask c z))
      (HM.measurable θ (hS θ ht)) (HM.envelope θ (hS θ ht))).trans ?_
    exact ENNReal.ofReal_le_ofReal (mul_le_mul_of_nonneg_left (rexp b (min_le_left _ _) hb.le) hA.le)
  refine (P.measure_uniform_of_net P₀ (fun x θ => D (Z x) θ) E S hL.le hbudget hS hcover hLip
    (ENNReal.ofReal (A*ef)) htail).trans ?_
  refine (add_le_add hE le_rfl).trans_eq ?_
  rw [← ENNReal.ofReal_natCast,← ENNReal.ofReal_mul (Nat.cast_nonneg S.card),
    ← ENNReal.ofReal_add (by positivity) (by positivity)]
  congr 1
  unfold B
  ring

/-- Uniform sample means via finite parameter nets. -/
theorem uniformAverage_probability (p q : ℕ) (hp : P.Valid p q) (hD : 1 ≤ P.depth)
    (R K : ℝ) (hR : 1 ≤ R) (hK : 0 < K) :
    let β := exponent P.depth p (P.outDegree p q)
    ∃ M₀ > (0 : ℝ), ∀ M ≥ M₀, ∀ δ c₀ : ℝ, 0 < δ → δ ≤ 1 → 0 < c₀ → c₀ ≤ 1 →
      P.EventRate R β (fun n => {x | ¬ P.UniformAverageGood n x p q K M δ
        (c₀ * (minDim n : ℝ) ^ β)}) := by
  let D := P.depth
  let β := exponent D p (P.outDegree p q)
  let r₁ := 2*(p+1)^(D/2)
  let r₂ := (P.outDegree p q+1)*(p+1)^((D-1)/2)
  let r := max r₁ r₂
  have h₁ : 0 < r₁ := by unfold r₁; positivity
  have h₂ : 0 < r₂ := by unfold r₂; positivity
  have hmax : 0 < r := h₁.trans_le (le_max_left _ _)
  have hβ₁ : β ≤ min 1 (2/(r₁:ℝ)) := by
    have he : 2/(r₁:ℝ) = 1/((p:ℝ)+1)^(D/2) := by
      push_cast [r₁]
      field_simp
    rw [he]
    exact le_min (min_le_left _ _) ((min_le_right _ _).trans (min_le_left _ _))
  have hβ₂ : β ≤ min 1 (2/(r₂:ℝ)) := by
    have he : 2/(r₂:ℝ) = 2/(((P.outDegree p q:ℕ):ℝ)+1)/((p:ℝ)+1)^((D-1)/2) := by
      push_cast [r₂]
      rw [div_div]
    rw [he,div_div]
    exact le_min (min_le_left _ _) ((min_le_right _ _).trans (min_le_right _ _))
  have hβ : β ≤ min 1 (2/(r:ℝ)) := by
    rcases le_total r₁ r₂ with h|h
    · simpa only [r,max_eq_right h] using hβ₂
    · simpa only [r,max_eq_left h] using hβ₁
  refine ⟨1,zero_lt_one,?_⟩
  intro M hM δ c₀ hδ hδ₁ _
  intro _
  classical
  let I := Fin P.T × Fin P.T
  let J := {t : Fin P.T // P.keptMoment t}
  let G (u : I) := fun θ z => P.rowH θ z u.1 * P.rowH θ z u.2
  let E (u : I) (n : C → ℕ) : Set (P.Sample n) := {x | ∃ θ : P.Params, θ.Bounded K ∧
    δ < |P.rowAverage n x (P.spec.inputClass u.2) (G u θ)-P.rowMean (P.spec.inputClass u.2) (G u θ)|}
  let T (u : J) := fun θ z => P.rowMoment θ z u
  let F (u : J) (n : C → ℕ) : Set (P.Sample n) := {x | ∃ θ : P.Params, θ.Bounded K ∧
    δ < |P.rowAverage n x (P.spec.momentClass u) (T u θ)-P.rowMean (P.spec.momentClass u) (T u θ)|}
  let U (n : C → ℕ) : Set (P.Sample n) := {x | ∃ θ : P.Params, θ.Bounded K ∧
    δ < |P.rowAverage n x P.testClass (P.rowTest θ)-P.rowMean P.testClass (P.rowTest θ)|}
  have hE (u : I) : P.EventRate R β (E u) := by
    obtain ⟨Ha⟩ := P.hObservable p q hp K hK u.1
    obtain ⟨Hb⟩ := P.hObservable p q hp K hK u.2
    have hC : P.ObservableControl K r₁ (G u) := by
      simpa only [r₁,two_mul,G] using Ha.mul P Hb
    exact P.uniformObservable_rate p q hp hK.le _ r₁ h₁ hβ₁ _ hC δ hδ hδ₁
  have hF (u : J) : P.EventRate R β (F u) := by
    obtain ⟨hC⟩ := P.momentObservable p q hp K hK (u : Fin P.T) u.property
    exact P.uniformObservable_rate p q hp hK.le _ r hmax hβ _ hC δ hδ hδ₁
  have hU : P.EventRate R β U := by
    obtain ⟨hC⟩ := P.testObservable p q hp K hK
    exact P.uniformObservable_rate p q hp hK.le _ r₂ h₂ hβ₂ _ hC δ hδ hδ₁
  have hEF := P.eventRate_union (P.eventRate_finite_union univ E (fun i _ => hE i))
    (P.eventRate_finite_union univ F (fun i _ => hF i))
  refine P.eventRate_mono (P.eventRate_union hEF hU) fun n x hx => ?_
  by_contra Hx
  apply hx
  constructor
  · intro θ hθ t j hj
    apply le_of_not_gt
    intro hh
    have hh' : x ∈ E (j,t) n := ⟨θ,hθ,hh⟩
    exact Hx (Or.inl (Or.inl (Set.mem_iUnion.2 ⟨(j,t),Set.mem_iUnion.2 ⟨mem_univ _,hh'⟩⟩)))
  · intro θ hθ t ht
    apply le_of_not_gt
    intro hh
    have hh' : x ∈ F ⟨t,ht⟩ n := ⟨θ,hθ,hh⟩
    exact Hx (Or.inl (Or.inr (Set.mem_iUnion.2 ⟨⟨t,ht⟩,Set.mem_iUnion.2 ⟨mem_univ _,hh'⟩⟩)))
  · intro θ hθ
    apply le_of_not_gt
    intro hh
    exact Hx (Or.inr (show x ∈ U n from ⟨θ,hθ,hh⟩))

end TensorEngine.VardimReal.BetaStar.Program
