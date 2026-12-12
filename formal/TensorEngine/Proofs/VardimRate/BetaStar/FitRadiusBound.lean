import TensorEngine.Proofs.VardimRate.BetaStar.FitQueryIndices
import TensorEngine.Proofs.VardimRate.BetaStar.InputFitEnvelope

open MeasureTheory Finset
open scoped InnerProductSpace

noncomputable section

namespace TensorEngine.VardimReal.BetaStar.Program

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (P : Program C)

/-- The realized Gram coefficients are bounded by the normalized input norm, including zero pivots. -/
theorem query_entry_le_input (n : C → ℕ) (hn : ∀ c, 0 < n c) (x : P.Sample n)
    (t s : Fin P.T) :
    |(P.queries n).entry (P.inputs n x.1) t s| ≤
      ‖P.inputs n x.1 t‖/Real.sqrt (n (P.spec.source (P.spec.mat t))) := by
  let Q := P.queries n
  let h := P.inputs n x.1
  let w := n (P.spec.source (P.spec.mat t))
  have hw : (0:ℝ) < w := by exact_mod_cast hn _
  let S := insert t.val (Q.prev t false)
  change |Q.entry h t s| ≤ ‖h t‖ / Real.sqrt w
  by_cases hs : s.val ∈ S
  · have hh : (∑ r ∈ S, Q.entry h t r * Q.entry h t r) = ⟪h t,h t⟫_ℝ / (w:ℝ) :=
      Q.query_gram h t t t (mem_insert_self _ _) (mem_insert_self _ _) (hn _)
    apply le_of_sq_le_sq _ (by positivity)
    rw [sq_abs,div_pow,Real.sq_sqrt hw.le,← real_inner_self_eq_norm_sq,← hh]
    have hle := single_le_sum (f := fun r => Q.entry h t r * Q.entry h t r)
      (fun r _ => mul_self_nonneg (Q.entry h t r)) hs
    simpa only [pow_two] using hle
  · have hne : t.val ≠ s.val := fun h => hs (h ▸ mem_insert_self _ _)
    have hnot : s.val ∉ Q.prev t false := fun h => hs (mem_insert_of_mem h)
    simp only [Queries.entry,if_neg hne,if_neg hnot,abs_zero]
    exact div_nonneg (norm_nonneg _) (Real.sqrt_nonneg _)

/-- Squared-input budget on the good event, with a sufficiently small stretched width constant. -/
theorem fit_input_radius (p q : ℕ) (hp : P.Valid p q) (R : ℝ) (hR : 1 ≤ R) (K : P.Radii R)
    (M B : ℝ) (hB : 0 < B) (t : Fin P.T) :
    let β := exponent P.depth p (P.outDegree p q)
    ∃ γ > (0 : ℝ), γ ≤ 1 ∧ ∀ n, Balanced n R (minDim n) →
      ∀ (x : P.Sample n) (δ Y : ℝ), δ ≤ 1 → 1 ≤ Y → Y ≤ γ*(minDim n:ℝ)^β →
      P.Good n x p q (K.radius P.T) M δ Y →
      ∀ J : P.RawFit n x p K B Y t.val,
      ∀ s : Fin P.T,
       |(P.queries n).entry (P.inputs n x.1) t s| ≤
        Real.sqrt (R*(2+P.rowMean (P.spec.inputClass t) (fun z => P.rowH J.θ z t^2))) := by
  by_cases ht : t.val ∈ P.steps
  · obtain ⟨A,hA,hErr⟩ := P.fit_input_l2 p q hp R K M B hB t ht
    obtain ⟨H⟩ := P.hObservable p q hp (K.radius P.T) (K.positive P.T) t
    let d := (p+1)^(P.depth/2)
    let θ₀ := Real.sqrt (4*H.growth^2*(2:ℝ)^(2*d)*|M|)
    let η := min 1 ((2*θ₀+1)⁻¹)
    let γ := min 1 ((η/A)^2)
    have hθ₀ : 0 ≤ θ₀ := Real.sqrt_nonneg _
    have hη : 0 < η := lt_min zero_lt_one (by positivity)
    have hγ : 0 < γ := lt_min zero_lt_one (by positivity)
    have hη₁ : η ≤ 1 := min_le_left _ _
    refine ⟨γ,hγ,min_le_left _ _,?_⟩
    intro n hn x δ Y hδ hY hYb hg J s
    let c := P.spec.inputClass t
    let v := P.inputs n x.1 t
    let z (i : Fin (n c)) := P.gaussianRow n x c i
    let a := embed n c (fun i => P.rowH J.θ (z i) t)
    have hc : (0:ℝ) < n c := by exact_mod_cast hn.pos c
    have hnorm : ‖a‖/Real.sqrt (n c) ≤ θ₀ := by
      have hh : ‖a‖^2 = ∑ i : Fin (n c), P.rowH J.θ (z i) t^2 := by
        rw [← real_inner_self_eq_norm_sq]
        simp only [a,inner_embed,sq]
      apply Real.le_sqrt_of_sq_le
      rw [div_pow,Real.sq_sqrt hc.le,hh]
      calc
        _ ≤ (∑ i : Fin (n c), (4*H.growth^2*(2:ℝ)^(2*d))*(1+‖z i‖^(2*d)))/(n c:ℝ) := by
          refine div_le_div_of_nonneg_right (sum_le_sum fun i _ => ?_) hc.le
          have he := (H.envelope J.θ J.bound (z i)).trans
            (mul_le_mul_of_nonneg_left (P.rowWeight_enlarge d (z i)) H.growth_nonneg)
          rw [← sq_abs]
          refine (pow_le_pow_left₀ (abs_nonneg _) he 2).trans ?_
          have hEq : (H.growth * (2 * (1 + ‖z i‖)^d))^2 =
              (4 * H.growth^2) * (1+‖z i‖)^(2*d) := by
            rw [mul_pow,mul_pow,← pow_mul,Nat.mul_comm d 2]
            ring
          rw [hEq]
          have hCmp := mul_le_mul_of_nonneg_left (P.rowWeight_compare (2*d) (2*d) le_rfl (z i))
            (show 0 ≤ (4:ℝ) * H.growth^2 by positivity)
          exact hCmp.trans_eq (by ring)
        _ ≤ _ := by
          rw [← mul_sum,mul_div_assoc]
          exact mul_le_mul_of_nonneg_left ((hg.1.gram_envelope c).trans (le_abs_self _)) (by positivity)
    have hes : ‖v-a‖/Real.sqrt (n c) ≤ η := by
      have h := hErr n x δ Y hY hg.1 J
      have hν := hn.one_le
      have hγ' : A*Real.sqrt γ ≤ η := by
        have h := Real.sqrt_le_sqrt (min_le_right (1:ℝ) ((η/A)^2))
        rw [Real.sqrt_sq (div_nonneg hη.le hA.le)] at h
        exact (mul_le_mul_of_nonneg_left h hA.le).trans_eq (by field_simp)
      have hβD : exponent P.depth p (P.outDegree p q) ≤ 1/((p:ℝ)+1)^(P.depth/2) :=
        (min_le_right _ _).trans (min_le_left _ _)
      have hrd : (p+1)^((P.rank t+1)/2) ≤ d :=
        Nat.pow_le_pow_right (Nat.succ_pos p) (by
          have := P.rank_lt_depth p q hp ht
          omega)
      have hrd' : ((p+1:ℕ)^((P.rank t+1)/2):ℝ) ≤ ((p:ℝ)+1)^(P.depth/2) := by exact_mod_cast hrd
      have hb := mul_le_mul hβD hrd' (by positivity) (by positivity)
      rw [one_div_mul_cancel (by positivity : ((p:ℝ)+1)^(P.depth/2) ≠ 0)] at hb
      have hb' : exponent P.depth p (P.outDegree p q) * (↑((p+1)^((P.rank t+1)/2):ℕ):ℝ) ≤ 1 := by
        simpa only [Nat.cast_pow] using hb
      have hPb := normalized_error_budget (minDim n) (n c) Y _ γ A η
        ((p+1)^((P.rank t+1)/2)) 2 hν (hn.lower c) hY hYb hγ (min_le_left _ _) hA.le
        (Nat.one_le_pow' _ _) two_pos (by linarith only [hb']) hγ'
      rw [Real.rpow_neg (Nat.cast_nonneg _),← Real.sqrt_eq_rpow,mul_comm,← div_eq_mul_inv] at hPb
      exact (div_le_div_of_nonneg_right h (Real.sqrt_nonneg _)).trans
        (by simpa only [Nat.cast_pow] using hPb)
    have hh := inner_transfer v v a a η θ₀ (n c) hc hη.le hes hes hnorm hnorm
    have hEmp : ⟪a,a⟫_ℝ/n c = P.rowAverage n x c (fun z => P.rowH J.θ z t ^ 2) := by
      unfold a rowAverage
      rw [inner_embed]
      simp [sq,z]
    have hη' : η*(2*θ₀+η) ≤ 1 := by
      have h := (mul_le_mul_of_nonneg_left (show 2*θ₀+η ≤ 2*θ₀+1 by linarith) hη.le).trans
        (mul_le_mul_of_nonneg_right (min_le_right _ _) (by positivity))
      rw [inv_mul_cancel₀ (by positivity : 2*θ₀+1 ≠ 0)] at h
      exact h
    rw [real_inner_self_eq_norm_sq v,hEmp] at hh
    have hDiff : ‖v‖^2/n c-P.rowAverage n x c (fun z => P.rowH J.θ z t ^ 2) ≤ 1 :=
      (le_abs_self _).trans (hh.trans hη')
    have hpop := hg.2.1.gram J.θ J.bound t t (mem_insert_self _ _)
    have hpop' := (le_abs_self _).trans (hpop.trans hδ)
    simp only [← sq] at hpop'
    have hfinal : ‖v‖^2/n c ≤ 2+P.rowMean c (fun z => P.rowH J.θ z t^2) := by
      linarith only [hDiff,hpop']
    let w := n (P.spec.source (P.spec.mat t))
    have hw : (0:ℝ) < w := by exact_mod_cast hn.pos (P.spec.source (P.spec.mat t))
    have hwc : (n c:ℝ)/w ≤ R := (div_le_iff₀ hw).2
      ((hn.upper c).trans (mul_le_mul_of_nonneg_left (hn.lower _) (zero_le_one.trans hR)))
    refine (P.query_entry_le_input n hn.pos x t s).trans ?_
    apply Real.le_sqrt_of_sq_le
    rw [div_pow,Real.sq_sqrt hw.le]
    have hf : 0 ≤ 2+P.rowMean c (fun z => P.rowH J.θ z t^2) := (by positivity : 0 ≤ ‖v‖^2/n c).trans hfinal
    calc
      ‖v‖^2/w = ((n c:ℝ)/w)*(‖v‖^2/n c) := by field_simp [hc.ne',hw.ne']
      _ ≤ _ := mul_le_mul hwc hfinal (by positivity) (zero_le_one.trans hR)
  · refine ⟨1,one_pos,le_rfl,fun n hn x δ Y _ _ _ _ J s => ?_⟩
    have hz : P.inputs n x.1 t = 0 := by
      unfold inputs
      have he (i : ℕ) : input P.spec n (execute P.spec n x.1 t.val) i = 0 := hp.padding t t.isLt ht _ _
      simp_rw [he]
      apply WithLp.ofLp_injective 2
      funext i
      simp [embed]
    refine (P.query_entry_le_input n hn.pos x t s).trans ?_
    rw [hz,norm_zero,zero_div]
    exact Real.sqrt_nonneg _

end TensorEngine.VardimReal.BetaStar.Program
