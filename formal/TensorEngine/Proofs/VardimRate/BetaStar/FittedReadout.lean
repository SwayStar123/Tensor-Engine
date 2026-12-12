import TensorEngine.Proofs.VardimRate.BetaStar.RemainderGram
import TensorEngine.Proofs.VardimRate.BetaStar.ObservableDegrees
import TensorEngine.Proofs.VardimRate.BetaStar.PLTransferUniform

open MeasureTheory Finset
open scoped InnerProductSpace

noncomputable section

namespace TensorEngine.VardimReal.BetaStar

namespace Program

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (P : Program C)

/-- Common Lᵣ control for the predicted row coordinates and their fitted errors. -/
theorem fitted_field_control (p q d : ℕ) (hp : P.Valid p q) (R : ℝ) (K : P.Radii R) (M : ℝ) :
    ∃ L > (0 : ℝ), ∀ n, Balanced n R (minDim n) → ∀ (x : P.Sample n) (B δ Y : ℝ), 0 < δ →
      P.Good n x p q (K.radius P.T) M δ Y →
      ∀ J : P.Fitted n x p K B δ Y (exponent P.depth p (P.outDegree p q)),
      ∀ t : Fin P.T, t.val ∈ P.steps →
      (d+1)*(p+1)^(P.rank t/2) ≤ max (2*(p+1)^(P.depth/2))
        ((P.outDegree p q+1)*(p+1)^((P.depth-1)/2)) →
      ((d+1:ℕ):ℝ)*(((p+1:ℕ)^(P.rank t/2):ℕ):ℝ)*exponent P.depth p (P.outDegree p q) ≤ 2 →
      let c := P.spec.outputClass t
      lpAvg (d+1) (fun i => P.rowG J.θ (P.gaussianRow n x c i) t) ≤ L ∧
      lpAvg (d+1) (fun i => (P.gError n x J.θ t).ofLp ⟨c,i⟩) ≤ δ := by
  obtain ⟨A,hA,hAenv⟩ := P.row_growth p q hp (K.radius P.T) (K.positive P.T)
  let r := d+1
  let L := ((2*A)^r*(2*|M| +2))^(1/(r:ℝ))
  refine ⟨L,Real.rpow_pos_of_pos (by positivity) _,?_⟩
  intro n hn x B δ Y hδ hg J t ht he heβ
  let c := P.spec.outputClass t
  let e := (p+1)^(P.rank t/2)
  let a := 2*(p+1)^(P.depth/2)
  let b := (P.outDegree p q+1)*(p+1)^((P.depth-1)/2)
  let k := max a b
  have heK : r*e ≤ k := he
  have hE (z : Fin P.T → ℝ) :
      |P.rowG J.θ z t| ^r ≤ (2*A)^r*(2+‖z‖^k) := by
    have h : |P.rowG J.θ z t| ≤ A*(1+‖z‖^e) := (hAenv J.θ J.bound z t ht).1
    by_cases hz : ‖z‖ ≤ 1
    · have hu : ‖z‖^e ≤ 1 := pow_le_one₀ (norm_nonneg _) hz
      have hbase : |P.rowG J.θ z t| ≤ 2*A := h.trans (by
        nlinarith only [mul_le_mul_of_nonneg_left hu hA.le])
      refine (pow_le_pow_left₀ (abs_nonneg _) hbase r).trans ?_
      exact le_mul_of_one_le_right (by positivity) (by linarith [pow_nonneg (norm_nonneg z) k])
    · have hb : 1 ≤ ‖z‖^e := one_le_pow₀ (le_of_not_ge hz)
      have hu : |P.rowG J.θ z t| ≤ (2*A)*‖z‖^e := h.trans (by
        nlinarith only [mul_le_mul_of_nonneg_left hb hA.le])
      refine (pow_le_pow_left₀ (abs_nonneg _) hu _).trans ?_
      rw [mul_pow,← pow_mul,Nat.mul_comm e r]
      exact mul_le_mul_of_nonneg_left ((pow_le_pow_right₀ (le_of_not_ge hz) heK).trans
        (le_add_of_nonneg_left (by norm_num))) (by positivity)
  have hn₀ : 0 < (n c:ℝ) := by exact_mod_cast hn.pos c
  have hM' : (∑ i : Fin (n c), (1+‖P.gaussianRow n x c i‖^k))/n c ≤ M := by
    rcases le_total a b with h|h
    · simpa only [k,max_eq_right h,b,rowAverage] using hg.1.output_envelope c
    · simpa only [k,max_eq_left h,a,rowAverage] using hg.1.gram_envelope c
  constructor
  · unfold lpAvg L
    refine Real.rpow_le_rpow (by positivity) ?_ (by positivity)
    calc
      _ ≤ (∑ i : Fin (n c), (2*A)^r*(2+‖P.gaussianRow n x c i‖^k))/(n c : ℝ) :=
        div_le_div_of_nonneg_right (sum_le_sum fun i _ => hE _) hn₀.le
      _ = (2*A)^r*((∑ i : Fin (n c), (1+‖P.gaussianRow n x c i‖^k))/n c+1) := by
        rw [← mul_sum,mul_div_assoc]
        congr 1
        simp only [show (2:ℝ) = 1+1 by norm_num,add_assoc,sum_add_distrib,sum_const,card_univ,
          Fintype.card_fin,nsmul_eq_mul,mul_one,add_div,div_self hn₀.ne']
        ring
      _ ≤ _ := mul_le_mul_of_nonneg_left (by linarith [le_abs_self M,abs_nonneg M]) (by positivity)
  · by_cases hd : 2 ≤ d+1
    · exact J.g_moment (d+1) hd t (by simpa only [Nat.cast_pow] using heβ)
    · have he₁ : d+1 = 1 := by omega
      rw [he₁]
      refine (lpAvg_one_le_rms (hn.pos c) _).trans ?_
      exact (div_le_div_of_nonneg_right (class_rowL2_le n c _) (Real.sqrt_nonneg _)).trans
        (J.g_normalized t)

/-- Same fitted parameters and read supports let a joint PL gate transfer the empirical error. -/
theorem fitted_readout_transfer (p q d : ℕ) (hp : P.Valid p q) (R : ℝ) (K : P.Radii R) (M : ℝ) :
    ∀ L ≥ (0 : ℝ), ∃ B₀ > (0 : ℝ), ∀ n, Balanced n R (minDim n) →
      ∀ (x : P.Sample n) (B δ Y : ℝ), 0 < δ → δ ≤ 1 →
      P.Good n x p q (K.radius P.T) M δ Y →
      ∀ J : P.Fitted n x p K B δ Y (exponent P.depth p (P.outDegree p q)),
      ∀ (c : C) (k : ℕ), k ≤ P.T → ∀ (ι : Fin k → Fin P.T) (a : Reads),
      ∀ (f : (Fin k → ℝ) → (Fin k → ℝ) → ℝ), a.Respects f →
      Limits.PseudoLipschitz (fun v : Fin (k+k) → ℝ =>
        f (fun i => v (Fin.castAdd k i)) (fun i => v (Fin.natAdd k i))) L d →
      ∀ (b b' : Fin k → ℝ) (v v' : Fin (n c) → Fin k → ℝ),
      (∀ j, |b' j| ≤ K.radius P.T) →
      (∀ j : Fin k, j.val ∈ a.scalar → b j = b' j) →
      (∀ j : Fin k, j.val ∈ a.vec →
        (ι j).val ∈ P.steps ∧ P.spec.outputClass (ι j) = c ∧
        (d+1)*(p+1)^(P.rank (ι j)/2) ≤ max (2*(p+1)^(P.depth/2))
          ((P.outDegree p q+1)*(p+1)^((P.depth-1)/2)) ∧
        ((d+1:ℕ):ℝ)*(((p+1:ℕ)^(P.rank (ι j)/2):ℕ):ℝ)*exponent P.depth p (P.outDegree p q) ≤ 2) →
      (∀ i (j : Fin k), j.val ∈ a.vec →
        v' i j = P.rowG J.θ (P.gaussianRow n x c i) (ι j)) →
      (∀ i (j : Fin k) (hj : j.val ∈ a.vec)
        (hc : P.spec.outputClass (ι j) = c),
        v i j - v' i j = (P.gError n x J.θ (ι j)).ofLp ⟨c,i⟩) →
      |(∑ i, f b (v i))/n c-(∑ i, f b' (v' i))/n c| ≤ B₀*δ := by
  intro L hL
  obtain ⟨A,hA,hfield⟩ := P.fitted_field_control p q d hp R K M
  let M₀ := max A (K.radius P.T)
  let m := (2:ℝ)*P.T
  let B₀ := 1+(6:ℝ)^d*L*m*(1+m*M₀^d+m)
  have hM₀ : 0 ≤ M₀ := hA.le.trans (le_max_left _ _)
  refine ⟨B₀,by unfold B₀ m; positivity,?_⟩
  intro n hn x B δ Y hδ hδ₁ hg J c k hk ι a f ha hf b b' v v' hb hmatch hvcond hv' hv
  let F (u : Fin (k+k) → ℝ) := f (fun i => u (Fin.castAdd k i)) (fun i => u (Fin.natAdd k i))
  let v₀ (i : Fin (n c)) (j : Fin k) := if j.val ∈ a.vec then v' i j else 0
  let e (i : Fin (n c)) (j : Fin k) := if j.val ∈ a.vec then v i j-v' i j else 0
  let g (i : Fin (n c)) := Fin.append b' (v₀ i)
  let r (i : Fin (n c)) := Fin.append (0 : Fin k → ℝ) (e i)
  have hconst (z : ℝ) : lpAvg (d+1) (fun _ : Fin (n c) => z) = |z| := by
    unfold lpAvg
    rw [sum_const,card_univ,Fintype.card_fin,nsmul_eq_mul,mul_div_cancel_left₀ _
      (Nat.cast_ne_zero.mpr (hn.pos c).ne'),one_div,
      Real.pow_rpow_inv_natCast (abs_nonneg _) (Nat.succ_ne_zero _)]
  have hBg (j : Fin (k+k)) : lpAvg (d+1) (fun i => g i j) ≤ M₀ := by
    refine Fin.addCases (fun j => ?_) (fun j => ?_) j
    · simp only [g,Fin.append_left,hconst]
      exact (hb j).trans (le_max_right _ _)
    · simp only [g,Fin.append_right,v₀]
      by_cases hj : j.val ∈ a.vec
      · obtain ⟨hs,hc,hd,hβ⟩ := hvcond j hj
        have hF := (hfield n hn x B δ Y hδ hg J (ι j) hs hd hβ).1
        simp_rw [if_pos hj,hv' _ j hj]
        rw [hc] at hF
        exact hF.trans (le_max_left _ _)
      · simp only [if_neg hj,hconst,abs_zero]
        exact hM₀
  have hBr (j : Fin (k+k)) : lpAvg (d+1) (fun i => r i j) ≤ δ := by
    refine Fin.addCases (fun j => ?_) (fun j => ?_) j
    · simpa only [r,Fin.append_left,Pi.zero_apply,hconst,abs_zero] using hδ.le
    · simp only [r,Fin.append_right,e]
      by_cases hj : j.val ∈ a.vec
      · obtain ⟨hs,hc,hd,hβ⟩ := hvcond j hj
        have hF := (hfield n hn x B δ Y hδ hg J (ι j) hs hd hβ).2
        simp_rw [if_pos hj,hv _ j hj hc]
        let E (b : C) := lpAvg (d+1) (fun i : Fin (n b) =>
          (P.gError n x J.θ (ι j)).ofLp ⟨b,i⟩)
        change E (P.spec.outputClass (ι j)) ≤ δ at hF
        rw [hc] at hF
        exact hF
      · simpa only [if_neg hj,hconst,abs_zero] using hδ.le
  have hAct (i : Fin (n c)) : f b (v i) = F (g i+r i) := by
    unfold F g r
    simp only [Pi.add_apply,Fin.append_left,Fin.append_right,Pi.zero_apply,add_zero]
    refine ha _ _ _ _ hmatch (fun j hj => ?_)
    simp only [v₀,e,if_pos hj,add_sub_cancel]
  have hPred (i : Fin (n c)) : f b' (v' i) = F (g i) := by
    unfold F g
    simp only [Fin.append_left,Fin.append_right]
    exact ha _ _ _ _ (fun _ _ => rfl) (fun j hj => by simp only [v₀,if_pos hj])
  simp_rw [hAct,hPred]
  refine (pl_average_uniform (hn.pos c) hL hM₀ hδ.le hδ₁ hf g r hBg hBr).trans ?_
  have hmk : ((k+k:ℕ):ℝ) ≤ m := by
    unfold m
    push_cast
    linarith only [show (k:ℝ) ≤ P.T by exact_mod_cast hk]
  have hd0 : 0 ≤ ((k+k:ℕ):ℝ) := Nat.cast_nonneg _
  have ht : ((6:ℝ)^d*L*((k+k:ℕ):ℝ)*(1+((k+k:ℕ):ℝ)*M₀^d+((k+k:ℕ):ℝ))) ≤ B₀ := by
    unfold B₀
    have hP : 1+((k+k:ℕ):ℝ)*M₀^d+((k+k:ℕ):ℝ) ≤ 1+m*M₀^d+m :=
      add_le_add (add_le_add_right (mul_le_mul_of_nonneg_right hmk (pow_nonneg hM₀ _)) 1) hmk
    have hA : 0 ≤ (6:ℝ)^d*L := by positivity
    exact (mul_le_mul (mul_le_mul_of_nonneg_left hmk hA) hP (by positivity) (by positivity)).trans
      (le_add_of_nonneg_left zero_le_one)
  exact mul_le_mul_of_nonneg_right ht hδ.le

end Program
end TensorEngine.VardimReal.BetaStar
