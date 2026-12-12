import TensorEngine.Proofs.VardimRate.BetaStar.InputFitEnvelope

open MeasureTheory Finset
open scoped InnerProductSpace

noncomputable section

namespace TensorEngine.VardimReal.BetaStar.Program

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (P : Program C)

/-- A zero-padded comparison vector restricts the inner product to its own class. -/
theorem inner_right_embed (n : C → ℕ) (c : C) (v : Vec (Coord n)) (u : Fin (n c) → ℝ) :
    ⟪v,embed n c u⟫_ℝ = ∑ i, v.ofLp ⟨c,i⟩*u i := by
  simp only [PiLp.inner_apply,RCLike.inner_apply,conj_trivial,embed,WithLp.ofLp_toLp]
  rw [Fintype.sum_sigma,sum_eq_single c]
  · exact sum_congr rfl fun _ _ => by simp [mul_comm]
  · intro d _ hd
    simp [hd]
  · simp

/-- The weighted input error costs only the largest incoming G degree, not the H degree. -/
theorem fit_input_cross (p q : ℕ) (hp : P.Valid p q) (R : ℝ) (hR : 1 ≤ R) (K : P.Radii R)
    (M B : ℝ) (hB : 0 < B) (t : Fin P.T) (ht : t.val ∈ P.steps) :
    let β := exponent P.depth p (P.outDegree p q)
    ∃ A > (0 : ℝ), ∀ n, Balanced n R (minDim n) →
      ∀ (x : P.Sample n) (δ Y : ℝ), 1 ≤ Y → Y ≤ (minDim n:ℝ)^β →
      P.EnvelopeGood n x p q (K.radius P.T) M δ Y →
      ∀ (J : P.RawFit n x p K B Y t.val) (s : Fin P.T),
        |⟪P.G n x s,P.hError n x J.θ t⟫_ℝ| /Real.sqrt (n (P.spec.source (P.spec.mat t))) ≤
          A*Y^(((p+1:ℕ)^(P.rank t/2):ℝ)/2) := by
  obtain ⟨A,hA,hpred⟩ := P.input_register_envelopes p q hp R K B hB t
  obtain ⟨L,hL⟩ := hp.regularity
  let d := t.val+t.val
  let e := P.incomingDegree p t
  let k := 2*(1+p*e)
  let C₀ := 1+(d:ℝ)*A^p
  let C₁ := Real.sqrt (R*(C₀^2*(2:ℝ)^k*|M|))
  let C₂ := 1+(6:ℝ)^p*|L| *(C₁*d*B+2*(d:ℝ)^2*|M| *B^(p+1))
  have hC : 0 < C₂ := by
    unfold C₂
    positivity
  refine ⟨C₂,hC,?_⟩
  intro n hn x δ Y hY hYb hg J s
  by_cases h0 : P.rank t = 0
  · rw [P.first_hError_zero p q hp n x R K B Y t ht J h0,inner_zero_right,abs_zero,zero_div]
    positivity
  let c := P.spec.inputClass t
  let w0 := n (P.spec.source (P.spec.mat t))
  let g := P.inputPred n x J.θ t
  let r := P.inputErr n x J.θ t
  let f := P.inputGate t
  let w (i : Fin (n c)) := P.gaussianRow n x c i s
  let u (i : Fin (n c)) := |w i| *(1+∑ j : Fin d, |g i j| ^p)
  let Y₀ := Y^((e:ℝ)/2)
  let β := exponent P.depth p (P.outDegree p q)
  have hY₀ : 0 ≤ Y₀ := by
    unfold Y₀
    positivity
  have hYp : 0 ≤ Y := zero_le_one.trans hY
  have hwm (i : Fin (n c)) : |w i| ≤ |M| *Real.sqrt Y := by
    have hh : |w i| ≤ ‖P.gaussianRow n x c i‖ := by
      simpa only [Real.norm_eq_abs,w] using norm_le_pi_norm (P.gaussianRow n x c i) s
    exact (hh.trans (hg.max_row c i)).trans
      (mul_le_mul_of_nonneg_right (le_abs_self M) (Real.sqrt_nonneg _))
  obtain ⟨hG,hR'⟩ := hpred n x Y hY J
  have hS (z : Fin (n c)) : u z ≤ C₀*(1+‖P.gaussianRow n x c z‖)^(1+p*e) := by
    let v := P.gaussianRow n x c z
    let W := 1+‖v‖
    have hW : 1 ≤ W := le_add_of_nonneg_right (norm_nonneg _)
    have hw₀ : |w z| ≤ ‖v‖ := by simpa only [w,v,Real.norm_eq_abs] using norm_le_pi_norm v s
    have hw : |w z| ≤ W := hw₀.trans (le_add_of_nonneg_left zero_le_one)
    have hpow (j : Fin d) : |g z j| ^p ≤ A^p*W^(p*e) := by
      refine (pow_le_pow_left₀ (abs_nonneg _) (hG z j) _).trans_eq ?_
      rw [mul_pow,← pow_mul,Nat.mul_comm e p]
    have hsum : ∑ j : Fin d, |g z j| ^p ≤ (d:ℝ)*(A^p*W^(p*e)) := by
      exact (sum_le_sum fun j _ => hpow j).trans_eq (by simp)
    have he : 1+∑ j : Fin d, |g z j| ^p ≤ C₀*W^(p*e) := by
      unfold C₀
      rw [add_mul,one_mul,mul_assoc]
      linarith only [hsum,one_le_pow₀ (n := p*e) hW]
    exact (mul_le_mul hw he (by positivity) (by
      unfold W
      positivity)).trans_eq (by
      change W * (C₀ * W^(p*e)) = C₀ * W^(1+p*e)
      rw [pow_add,pow_one]
      ring)
  have heK : (p+1)*e ≤ (p+1)^(P.depth/2) := by
    have hr := P.rank_lt_depth p q hp ht
    refine (P.incoming_degree_h_le p t (Nat.pos_of_ne_zero h0)).trans ?_
    exact Nat.pow_le_pow_right (Nat.succ_pos p) (by omega)
  have hek : k ≤ 2*(p+1)^(P.depth/2) := by
    have he1 : 1 ≤ e := Nat.one_le_pow' _ _
    have h2 : 1+p*e ≤ (p+1)*e := by
      rw [add_mul,one_mul]
      omega
    exact Nat.mul_le_mul_left 2 (h2.trans heK)
  have hBulk (i : Fin (n c)) : u i^2 ≤ C₀^2*(2:ℝ)^k*
      (1+‖P.gaussianRow n x c i‖^(2*(p+1)^(P.depth/2))) := by
    have hu : 0 ≤ u i := by
      unfold u
      positivity
    refine (pow_le_pow_left₀ hu (hS i) 2).trans ?_
    rw [mul_pow,← pow_mul,Nat.mul_comm (1+p*e) 2]
    exact (mul_le_mul_of_nonneg_left (P.rowWeight_compare k _ hek _) (sq_nonneg C₀)).trans_eq (by ring)
  have hNC : (0:ℝ) < n c := by exact_mod_cast hn.pos c
  have hNW : (0:ℝ) < w0 := by exact_mod_cast hn.pos (P.spec.source (P.spec.mat t))
  have hR₀ : 0 ≤ R := zero_le_one.trans hR
  have hcn : (n c:ℝ) ≤ R*w0 :=
    (hn.upper c).trans (mul_le_mul_of_nonneg_left (hn.lower _) hR₀)
  have hBulk2 : rowL2 u^2 ≤ (C₀^2*(2:ℝ)^k*|M|)*(n c:ℝ) := by
    rw [rowL2_sq]
    refine (sum_le_sum fun i _ => hBulk i).trans ?_
    rw [← mul_sum]
    have hE := hg.gram_envelope c
    have hh := (div_le_iff₀ hNC).mp (hE.trans (le_abs_self _))
    exact (mul_le_mul_of_nonneg_left hh (by positivity)).trans_eq (by ring)
  have hBulkN : rowL2 u/Real.sqrt w0 ≤ C₁ := by
    apply Real.le_sqrt_of_sq_le
    rw [div_pow,Real.sq_sqrt hNW.le]
    refine (div_le_iff₀ hNW).mpr (hBulk2.trans ?_)
    exact (mul_le_mul_of_nonneg_left hcn (by positivity)).trans_eq (by ring)
  have hSum : ∑ j : Fin d, rowL2 (fun i => r i j) ≤ (d:ℝ)*B*Y₀ :=
    (sum_le_sum fun j _ => hR' j).trans_eq (by
      simp only [sum_const,card_univ,Fintype.card_fin,nsmul_eq_mul]
      change (d:ℝ) * (B*Y₀) = _
      ring)
  have hsPow : ∑ j : Fin d, rowL2 (fun i => r i j)^(p+1) ≤ (d:ℝ)*(B*Y₀)^(p+1) :=
    (sum_le_sum fun j _ => pow_le_pow_left₀ (rowL2_nonneg _) (hR' j) _).trans_eq (by
      simp only [sum_const,card_univ,Fintype.card_fin,nsmul_eq_mul]
      rfl)
  have hv : (1:ℝ) ≤ minDim n := hn.one_le
  have hPower : Real.sqrt Y*Y₀^(p+1)/Real.sqrt w0 ≤ Y₀ := by
    have hβ₀ : 0 ≤ β := by
      unfold β exponent
      positivity
    have hbound : β*(1+(p:ℝ)*e) ≤ 1 := by
      have hh : 1+p*e ≤ (p+1)*e := by
        have he1 : 1 ≤ e := Nat.one_le_pow' _ _
        rw [add_mul,one_mul]
        omega
      have hb : ((1+p*e:ℕ):ℝ) ≤ ((p:ℝ)+1)^(P.depth/2) := by exact_mod_cast hh.trans heK
      have hx : β ≤ 1/((p:ℝ)+1)^(P.depth/2) := (min_le_right _ _).trans (min_le_left _ _)
      have hu := mul_le_mul hx hb (Nat.cast_nonneg _) (by positivity)
      rw [one_div_mul_cancel (by positivity : ((p:ℝ)+1)^(P.depth/2) ≠ 0)] at hu
      simpa only [Nat.cast_add,Nat.cast_mul,Nat.cast_one] using hu
    exact (div_le_div_of_nonneg_left (by positivity) (Real.sqrt_pos.2 (zero_lt_one.trans_le hv))
      (Real.sqrt_le_sqrt (hn.lower _))).trans
      (weighted_power_budget (minDim n) Y β e p hv hY hβ₀ hYb hbound)
  have hcap : Y₀ ≤ Y^(((p+1:ℕ)^(P.rank t/2):ℝ)/2) := by
    have h := P.incoming_degree_g_le p t
    apply Real.rpow_le_rpow_of_exponent_le hY
    exact div_le_div_of_nonneg_right (by exact_mod_cast h) (by positivity)
  rw [P.hError_eq_inputGate p q hp n x R K B Y t ht J,inner_right_embed]
  refine (div_le_div_of_nonneg_right (abs_sum_le_sum_abs _ _) (Real.sqrt_nonneg _)).trans ?_
  simp_rw [abs_mul]
  change (∑ i, |w i| *|f (g i+r i)-f (g i)|)/Real.sqrt w0 ≤ _
  by_cases hp0 : p=0
  · subst p
    have hCL : rowL2 w ≤ rowL2 u := by
      apply le_of_sq_le_sq _ (rowL2_nonneg _)
      simp only [rowL2_sq]
      exact sum_le_sum fun i _ => by
        rw [← sq_abs (w i)]
        exact pow_le_pow_left₀ (abs_nonneg _) (le_mul_of_one_le_right (abs_nonneg _)
          (le_add_of_nonneg_right (sum_nonneg fun _ _ => by positivity))) _
    have hh := weighted_lipschitz_error f hL.L_nonneg (hL.input_pl t t.isLt) g r w
    refine (div_le_div_of_nonneg_right hh (Real.sqrt_nonneg _)).trans ?_
    have hCN := (div_le_div_of_nonneg_right hCL (Real.sqrt_nonneg _)).trans hBulkN
    have he : L*rowL2 w*(∑ j, rowL2 (fun i => r i j))/Real.sqrt w0 =
        (L*(rowL2 w/Real.sqrt w0))*(∑ j, rowL2 (fun i => r i j)) := by ring
    rw [he]
    refine (mul_le_mul (mul_le_mul_of_nonneg_left hCN hL.L_nonneg) hSum
      (sum_nonneg fun _ _ => rowL2_nonneg _) (mul_nonneg hL.L_nonneg (Real.sqrt_nonneg _))).trans ?_
    have hCoeff : L*C₁*(d:ℝ)*B ≤ C₂ := by
      unfold C₂
      simp only [pow_zero,one_mul,abs_of_nonneg hL.L_nonneg]
      nlinarith [mul_nonneg hL.L_nonneg (show 0 ≤ 2*(d:ℝ)^2*|M| *B^(0+1) by positivity)]
    exact (show L*C₁*(↑d*B*Y₀) ≤ C₂*Y₀ by
      simpa only [mul_assoc] using mul_le_mul_of_nonneg_right hCoeff hY₀).trans
      (mul_le_mul_of_nonneg_left hcap hC.le)
  · have hp1 : 1 ≤ p := Nat.pos_of_ne_zero hp0
    have h := weighted_pl_error hp1 (abs_nonneg L) (hL.input_pl t t.isLt).abs_const
      g r w (|M| *Real.sqrt Y) (by positivity) hwm
    refine (div_le_div_of_nonneg_right h (Real.sqrt_nonneg _)).trans ?_
    rw [mul_div_assoc,add_div]
    have h1 : rowL2 u*(∑ j, rowL2 (fun i => r i j))/Real.sqrt w0 ≤ C₁*d*B*Y₀ := by
      rw [mul_comm, mul_div_assoc]
      exact (mul_le_mul hSum hBulkN (div_nonneg (rowL2_nonneg _) (Real.sqrt_nonneg _))
        (by positivity)).trans_eq (by ring)
    have h2 : 2*(d:ℝ)*(|M| *Real.sqrt Y)*(∑ j, rowL2 (fun i => r i j)^(p+1))/Real.sqrt w0 ≤
        2*(d:ℝ)^2*|M| *B^(p+1)*Y₀ := by
      refine (div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left hsPow (by positivity))
        (Real.sqrt_nonneg _)).trans ?_
      rw [mul_pow,show (2*(d:ℝ)*(|M| *Real.sqrt Y)*((d:ℝ)*(B^(p+1)*Y₀^(p+1)))) / Real.sqrt w0 =
          (2*(d:ℝ)^2*|M| *B^(p+1))*(Real.sqrt Y*Y₀^(p+1)/Real.sqrt w0) by ring]
      exact mul_le_mul_of_nonneg_left hPower (by positivity)
    refine (mul_le_mul_of_nonneg_left (add_le_add h1 h2) (by positivity)).trans ?_
    calc
      _ = ((6:ℝ)^p*|L| *(C₁*d*B+2*(d:ℝ)^2*|M| *B^(p+1)))*Y₀ := by ring
      _ ≤ C₂*Y₀ := mul_le_mul_of_nonneg_right (le_add_of_nonneg_left zero_le_one) hY₀
      _ ≤ _ := mul_le_mul_of_nonneg_left hcap hC.le

end TensorEngine.VardimReal.BetaStar.Program
