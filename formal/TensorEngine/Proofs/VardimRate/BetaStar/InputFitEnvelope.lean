import TensorEngine.Proofs.VardimRate.BetaStar.InputFitCoordinates
import TensorEngine.Proofs.VardimRate.BetaStar.ObservableControl
import TensorEngine.Proofs.VardimRate.BetaStar.RemainderWeighted
import TensorEngine.Proofs.VardimRate.BetaStar.StepPower

open MeasureTheory Finset
open scoped InnerProductSpace

noncomputable section

namespace TensorEngine.VardimReal.BetaStar.Program

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (P : Program C)

/-- All input registers share the incoming degree; the error columns cost only an unnormalized L² norm. -/
theorem input_register_envelopes (p q : ℕ) (hp : P.Valid p q) (R : ℝ) (K : P.Radii R)
    (B : ℝ) (hB : 0 < B) (t : Fin P.T) :
    ∃ A > (0 : ℝ), ∀ n (x : P.Sample n) (Y : ℝ), 1 ≤ Y →
      ∀ J : P.RawFit n x p K B Y t.val,
      let c := P.spec.inputClass t
      let e := P.incomingDegree p t
      (∀ (i : Fin (n c)) (j : Fin (t.val+t.val)),
        |P.inputPred n x J.θ t i j| ≤ A*(1+‖P.gaussianRow n x c i‖)^e) ∧
      ∀ j : Fin (t.val+t.val),
        rowL2 (fun i => P.inputErr n x J.θ t i j) ≤ B*Y^((e:ℝ)/2) := by
  obtain ⟨M,hM,hm⟩ := P.row_growth p q hp (K.radius P.T) (K.positive P.T)
  let e := P.incomingDegree p t
  let A := 1+K.radius P.T+2*M
  have hK := K.positive P.T
  refine ⟨A,by
    unfold A
    positivity,?_⟩
  intro n x Y hY J
  let c := P.spec.inputClass t
  have hY₀ : 0 ≤ Y := zero_le_one.trans hY
  constructor
  · intro i j
    let z := P.gaussianRow n x c i
    have hW : 1 ≤ 1+‖z‖ := le_add_of_nonneg_right (norm_nonneg _)
    refine Fin.addCases (fun j => ?_) (fun j => ?_) j
    · simp only [inputPred,Fin.append_left,momPrefix,dif_pos (j.isLt.trans t.isLt)]
      exact (J.bound.2 _).trans ((by
        unfold A
        linarith [hM] : K.radius P.T ≤ A).trans
        (le_mul_of_one_le_right (by
          unfold A
          positivity) (one_le_pow₀ hW)))
    · simp only [inputPred,Fin.append_right]
      by_cases hj : j.val ∈ (P.inputReads t).vec
      · rw [if_pos hj]
        have hs := (hp.input_vec t t.isLt j hj).1
        have hd := P.incoming_degree_le p q hp t j hj
        have hh := (hm J.θ J.bound z (Fin.castLE t.isLt.le j) hs).1
        refine hh.trans ((mul_le_mul_of_nonneg_left
          (P.rowWeight_enlarge _ z) hM.le).trans ?_)
        rw [← mul_assoc]
        exact mul_le_mul (by
          unfold A
          linarith [hK])
          (pow_le_pow_right₀ hW hd) (by positivity) (by
            unfold A
            positivity)
      · simp only [if_neg hj,abs_zero]
        unfold A
        positivity
  · intro j
    refine Fin.addCases (fun j => ?_) (fun j => ?_) j
    · simp only [inputErr,Fin.append_left,Pi.zero_apply,rowL2,WithLp.toLp_zero,norm_zero]
      change ‖WithLp.toLp 2 (0 : Fin (n c) → ℝ)‖ ≤ _
      rw [WithLp.toLp_zero,norm_zero]
      positivity
    · simp only [inputErr,Fin.append_right]
      by_cases hj : j.val ∈ (P.inputReads t).vec
      · simp only [if_pos hj]
        let s : Fin P.T := Fin.castLE t.isLt.le j
        have hc : P.spec.outputClass s = c := (hp.input_vec t t.isLt j hj).2.2
        have hr := J.g_error s j.isLt
        refine (class_rowL2_le n c _).trans (hr.trans (mul_le_mul_of_nonneg_left ?_ hB.le))
        apply Real.rpow_le_rpow_of_exponent_le hY
        have hd : ((p+1 : ℕ)^(P.rank j.val/2):ℝ) ≤ e := by
          exact_mod_cast P.incoming_degree_le p q hp t j hj
        change ((p+1 : ℕ)^(P.rank j.val/2):ℝ)/2 ≤ (e:ℝ)/2
        exact div_le_div_of_nonneg_right hd (by norm_num)
      · simp only [if_neg hj,rowL2,WithLp.toLp_zero,norm_zero]
        change ‖WithLp.toLp 2 (0 : Fin (n c) → ℝ)‖ ≤ _
        rw [WithLp.toLp_zero,norm_zero]
        positivity

/-- For the current real query, the finite-width input difference has the H-degree. -/
theorem fit_input_l2 (p q : ℕ) (hp : P.Valid p q) (R : ℝ) (K : P.Radii R) (M B : ℝ)
    (hB : 0 < B) (t : Fin P.T) (ht : t.val ∈ P.steps) :
    ∃ A > (0 : ℝ), ∀ n (x : P.Sample n) (δ Y : ℝ), 1 ≤ Y →
      P.EnvelopeGood n x p q (K.radius P.T) M δ Y →
      ∀ J : P.RawFit n x p K B Y t.val,
        ‖P.hError n x J.θ t‖ ≤ A*Y^(((p+1:ℕ)^((P.rank t+1)/2):ℝ)/2) := by
  obtain ⟨C₀,hC₀,hC⟩ := P.input_register_envelopes p q hp R K B hB t
  obtain ⟨L,hL⟩ := hp.regularity
  let d := t.val+t.val
  let e := P.incomingDegree p t
  let C₁ := C₀*(1+|M|)^e
  let A := 1+|L| *(1+C₁+C₁+B)^p*d*B
  refine ⟨A,by
    unfold A C₁
    positivity,?_⟩
  intro n x δ Y hY hEnv J
  by_cases ht0 : P.rank t = 0
  · rw [P.first_hError_zero p q hp n x R K B Y t ht J ht0,norm_zero]
    unfold A C₁
    positivity
  let w := Y^((e:ℝ)/2)
  have hw : 1 ≤ w := Real.one_le_rpow hY (by positivity)
  have hY₀ : 0 < Y := zero_lt_one.trans_le hY
  let c := P.spec.inputClass t
  let g := P.inputPred n x J.θ t
  let r := P.inputErr n x J.θ t
  obtain ⟨hg,hr⟩ := hC n x Y hY J
  have hgn (i : Fin (n c)) : ‖g i‖ ≤ C₁*w := by
    apply (pi_norm_le_iff_of_nonneg (by positivity)).2
    intro j
    rw [Real.norm_eq_abs]
    refine (hg i j).trans ?_
    have hMax := hEnv.max_row c i
    have hs : 1 ≤ Real.sqrt Y := by simpa using Real.sqrt_le_sqrt hY
    have hb : 1+‖P.gaussianRow n x c i‖ ≤ (1+|M|)*Real.sqrt Y := by
      nlinarith only [hMax,hs,mul_le_mul_of_nonneg_right (le_abs_self M) (Real.sqrt_nonneg Y)]
    refine (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) hb _) hC₀.le).trans_eq ?_
    unfold C₁ w
    rw [mul_pow,Real.sqrt_eq_rpow,← Real.rpow_mul_natCast hY₀.le]
    have he : (1/2:ℝ)*(e:ℝ) = (e:ℝ)/2 := by ring
    rw [he,mul_assoc]
  have hrn (i : Fin (n c)) : ‖r i‖ ≤ B*w := by
    refine (pi_norm_le_iff_of_nonneg (by positivity)).2 fun j => ?_
    have h := PiLp.norm_apply_le (WithLp.toLp 2 (fun i => r i j) : Vec (Fin (n c))) i
    exact h.trans (hr j)
  let W := |L| *(1+C₁+C₁+B)^p*Y^(((p:ℝ)*e)/2)
  have hPoint (i : Fin (n c)) :
      |P.inputGate t (g i+r i)-P.inputGate t (g i)| ≤ W*∑ j, |r i j| := by
    have h := (hL.input_pl t t.isLt).abs_const (g i+r i) (g i)
    rw [add_sub_cancel_left] at h
    have hs : 1+‖g i+r i‖+‖g i‖ ≤ (1+C₁+C₁+B)*w := by
      have ht := norm_add_le (g i) (r i)
      nlinarith only [ht,hgn i,hrn i,hw]
    refine h.trans ((mul_le_mul
      (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) hs _) (abs_nonneg L))
      (Limits.pi_norm_le_sum_abs _) (norm_nonneg _) (by positivity)).trans_eq ?_)
    unfold W w
    rw [mul_pow,← Real.rpow_mul_natCast hY₀.le]
    have he : ((e:ℝ)/2)*(p:ℝ)=(p:ℝ)*e/2 := by ring
    rw [he]
    ring
  have hL2 := rowL2_le_sum_of_pointwise r (by
    unfold W
    positivity) hPoint
  have hiso (u : Fin (n c) → ℝ) : ‖embed n c u‖ = rowL2 u := by
    have he : ‖embed n c u‖^2 = rowL2 u^2 := by
      rw [← real_inner_self_eq_norm_sq (embed n c u),inner_embed,rowL2_sq]
      simp only [pow_two]
    exact le_antisymm (le_of_sq_le_sq he.le (rowL2_nonneg u))
      (le_of_sq_le_sq he.ge (norm_nonneg _))
  rw [P.hError_eq_inputGate p q hp n x R K B Y t ht J,hiso]
  refine hL2.trans ?_
  have hSum : (∑ j, rowL2 (fun i => r i j)) ≤ (d:ℝ)*(B*w) := by
    refine (sum_le_sum fun j _ => hr j).trans_eq ?_
    simp only [sum_const,card_univ,Fintype.card_fin,nsmul_eq_mul,d,e,w]
  refine (mul_le_mul_of_nonneg_left hSum (by
    unfold W
    positivity)).trans ?_
  unfold W w
  have he : (p:ℝ)*e/2+(e:ℝ)/2 = ((p:ℝ)+1)*(e:ℝ)/2 := by ring
  have heq : |L| *(1+C₁+C₁+B)^p*Y^((p:ℝ)*e/2)*(↑d*(B*Y^((e:ℝ)/2))) =
      (|L| *(1+C₁+C₁+B)^p*d*B)*Y^(((p:ℝ)+1)*(e:ℝ)/2) := by
    rw [← he,Real.rpow_add hY₀]
    ring
  rw [heq]
  have hd : (p+1)*e ≤ (p+1)^((P.rank t+1)/2) :=
    P.incoming_degree_h_le p t (Nat.pos_of_ne_zero ht0)
  have hd' : (↑((p+1)*e):ℝ) ≤ ↑((p+1)^((P.rank t+1)/2):ℕ) := by exact_mod_cast hd
  apply mul_le_mul
  · unfold A
    linarith
  · have hdd : ((p:ℝ)+1)*(e:ℝ) ≤ (↑((p+1)^((P.rank t+1)/2):ℕ):ℝ) := by
      exact_mod_cast hd
    push_cast at hdd
    simpa only [Nat.cast_add,Nat.cast_one] using
      Real.rpow_le_rpow_of_exponent_le (x := Y) hY (div_le_div_of_nonneg_right hdd (by norm_num : (0:ℝ) ≤ 2))
  · positivity
  · unfold A C₁
    positivity

end TensorEngine.VardimReal.BetaStar.Program
