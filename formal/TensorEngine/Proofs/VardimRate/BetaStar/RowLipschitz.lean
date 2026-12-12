import TensorEngine.Proofs.VardimRate.BetaStar.RowGrowth

open Finset

noncomputable section

namespace TensorEngine.VardimReal.BetaStar

/-- A joint PL map on two registers inherits the polynomial degree of the largest read. -/
theorem pl_append_lip {k p e : ℕ} {F : (Fin (k+k) → ℝ) → ℝ} {L K A J W δ : ℝ}
    (hF : Limits.PseudoLipschitz F L p) (hK : 0 ≤ K) (hA : 0 ≤ A) (hJ : 0 ≤ J)
    (hW : 1 ≤ W) (hδ : 0 ≤ δ) (m m' u u' : Fin k → ℝ)
    (hm : ‖m‖ ≤ K) (hm' : ‖m'‖ ≤ K) (hu : ‖u‖ ≤ A*W^e) (hu' : ‖u'‖ ≤ A*W^e)
    (hmd : ‖m-m'‖ ≤ δ) (hud : ‖u-u'‖ ≤ J*δ*W^e) :
    |F (Fin.append m u) - F (Fin.append m' u')| ≤
      (|L| *(1+2*(K+A))^p*(1+J))*δ*W^((p+1)*e) := by
  have hW₀ : 0 ≤ W := zero_le_one.trans hW
  have hWe : 1 ≤ W^e := one_le_pow₀ hW
  have hb (a b : Fin k → ℝ) {B : ℝ} (hB : 0 ≤ B) (ha : ‖a‖ ≤ B) (hb : ‖b‖ ≤ B) :
      ‖Fin.append a b‖ ≤ B := by
    refine (pi_norm_le_iff_of_nonneg hB).2 fun i => ?_
    refine Fin.addCases (fun j => ?_) (fun j => ?_) i
    · simpa only [Fin.append_left] using (norm_le_pi_norm a j).trans ha
    · simpa only [Fin.append_right] using (norm_le_pi_norm b j).trans hb
  have hbound (x y : Fin k → ℝ) (hx : ‖x‖ ≤ K) (hy : ‖y‖ ≤ A*W^e) :
      ‖Fin.append x y‖ ≤ (K+A)*W^e :=
    hb x y (by positivity)
      (hx.trans ((le_mul_of_one_le_right hK hWe).trans
        (mul_le_mul_of_nonneg_right (le_add_of_nonneg_right hA) (by positivity))))
      (hy.trans (mul_le_mul_of_nonneg_right (le_add_of_nonneg_left hK) (by positivity)))
  have hwd : δ ≤ (1+J)*δ*W^e := by
    calc
      _ ≤ δ*W^e := le_mul_of_one_le_right hδ hWe
      _ ≤ _ := by
        rw [mul_assoc]
        exact le_mul_of_one_le_left (by positivity) (le_add_of_nonneg_right hJ)
  have hue : J*δ*W^e ≤ (1+J)*δ*W^e :=
    mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right
      (le_add_of_nonneg_left zero_le_one) hδ) (by positivity)
  have heq : Fin.append m u - Fin.append m' u' = Fin.append (m-m') (u-u') :=
    Programs.NoRank.append_sub m m' u u'
  have hdiff : ‖Fin.append m u - Fin.append m' u'‖ ≤ (1+J)*δ*W^e := by
    rw [heq]
    exact hb _ _ (by positivity) (hmd.trans hwd) (hud.trans hue)
  have hg : 1+‖Fin.append m u‖+‖Fin.append m' u'‖ ≤ (1+2*(K+A))*W^e := by
    rw [add_mul,one_mul,mul_assoc]
    linarith only [hWe,hbound m u hm hu,hbound m' u' hm' hu']
  have hL := hF.abs_const
  calc
    _ ≤ |L| *(1+‖Fin.append m u‖+‖Fin.append m' u'‖)^p*‖Fin.append m u-Fin.append m' u'‖ := hL _ _
    _ ≤ |L| *((1+2*(K+A))*W^e)^p*((1+J)*δ*W^e) :=
      mul_le_mul (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) hg _) (abs_nonneg _))
        hdiff (norm_nonneg _) (by positivity)
    _ = _ := by
      rw [mul_pow,← pow_mul,Nat.add_mul,one_mul,Nat.mul_comm e p,pow_add]
      ring

namespace Program

variable {C : Type} [DecidableEq C] (P : Program C)

/-- Parameter coordinate differences are dominated by the sup norm on all three arrays. -/
theorem coord_le_gap (θ θ' : P.Params) (r s : Fin P.T) :
    |θ.a r s-θ'.a r s| ≤ θ.gap θ' ∧ |θ.gamma r s-θ'.gamma r s| ≤ θ.gap θ' ∧
      |θ.mu r-θ'.mu r| ≤ θ.gap θ' := by
  have h₁ : |θ.a r s-θ'.a r s| ≤ ‖θ.a-θ'.a‖ := by
    simpa only [Real.norm_eq_abs,Pi.sub_apply] using
      (norm_le_pi_norm ((θ.a-θ'.a) r) s).trans (norm_le_pi_norm (θ.a-θ'.a) r)
  have h₂ : |θ.gamma r s-θ'.gamma r s| ≤ ‖θ.gamma-θ'.gamma‖ := by
    simpa only [Real.norm_eq_abs,Pi.sub_apply] using
      (norm_le_pi_norm ((θ.gamma-θ'.gamma) r) s).trans (norm_le_pi_norm (θ.gamma-θ'.gamma) r)
  have h₃ : |θ.mu r-θ'.mu r| ≤ ‖θ.mu-θ'.mu‖ := by
    simpa only [Real.norm_eq_abs,Pi.sub_apply] using norm_le_pi_norm (θ.mu-θ'.mu) r
  exact ⟨h₁.trans (le_max_left _ _), h₂.trans ((le_max_left _ _).trans (le_max_right _ _)),
    h₃.trans ((le_max_right _ _).trans (le_max_right _ _))⟩

/-- Transfer the PL estimate through precisely the declared vector reads. -/
theorem rowH_parameter_step (p q : ℕ) (hp : P.Valid p q) (t : Fin P.T)
    (K A J : ℝ) (e : ℕ) (hK : 0 ≤ K) (hA : 0 ≤ A) (hJ : 0 ≤ J) :
    ∃ B > (0 : ℝ), ∀ θ θ' : P.Params, θ.Bounded K → θ'.Bounded K → ∀ z : Fin P.T → ℝ,
      (∀ s : Fin P.T, s.val ∈ (P.inputReads t).vec →
        |P.rowG θ z s| ≤ A*(1+‖z‖)^e ∧ |P.rowG θ' z s| ≤ A*(1+‖z‖)^e ∧
        |P.rowG θ z s - P.rowG θ' z s| ≤ J*θ.gap θ'*(1+‖z‖)^e) →
      |P.rowH θ z t - P.rowH θ' z t| ≤ B*θ.gap θ'*(1+‖z‖)^((p+1)*e) := by
  obtain ⟨L,hL⟩ := hp.regularity
  let F (v : Fin (t.val+t.val) → ℝ) :=
    P.spec.σ t * P.spec.φ t (fun b => v (Fin.castAdd t.val b)) (fun c => v (Fin.natAdd t.val c))
  have hF : Limits.PseudoLipschitz F L p := hL.input_pl t t.isLt
  let B := |L| *(1+2*(K+A))^p*(1+J)
  have hB : 0 ≤ B := by
    unfold B
    positivity
  refine ⟨B+1, by positivity, ?_⟩
  intro θ θ' hθ hθ' z hz
  let W := 1+‖z‖
  let δ := θ.gap θ'
  have hW : 1 ≤ W := le_add_of_nonneg_right (norm_nonneg _)
  have hδ : 0 ≤ δ := le_trans (norm_nonneg _) (le_max_left _ _)
  let v (ψ : P.Params) (s : Fin t.val) := if s.val ∈ (P.inputReads t).vec then
    P.rowG ψ z (Fin.castLE t.isLt.le s) else 0
  have heq (ψ : P.Params) : P.rowH ψ z t = F (Fin.append (P.momPrefix ψ t) (v ψ)) := by
    unfold rowH rowInput
    simp only [F, Fin.append_left, Fin.append_right]
    refine hp.input t t.isLt _ _ _ _ (fun _ _ => rfl) ?_
    intro s hs
    simp only [v, ite_eq_left hs, ite_eq_left (hp.input_vec t t.isLt s hs).2.2]
  have hμ (ψ : P.Params) (hψ : ψ.Bounded K) : ‖P.momPrefix ψ t‖ ≤ K := by
    refine (pi_norm_le_iff_of_nonneg hK).2 fun s => ?_
    simp only [momPrefix,dite_eq_left (s.isLt.trans t.isLt),Real.norm_eq_abs]
    exact hψ.2 _
  have hμd : ‖P.momPrefix θ t - P.momPrefix θ' t‖ ≤ δ := by
    refine (pi_norm_le_iff_of_nonneg hδ).2 fun s => ?_
    simp only [Pi.sub_apply,momPrefix,dite_eq_left (s.isLt.trans t.isLt),Real.norm_eq_abs]
    exact (P.coord_le_gap θ θ' ⟨s,s.isLt.trans t.isLt⟩ t).2.2
  have hv : ‖v θ‖ ≤ A*W^e ∧ ‖v θ'‖ ≤ A*W^e ∧ ‖v θ-v θ'‖ ≤ J*δ*W^e := by
    have h (s : Fin t.val) :
        ‖v θ s‖ ≤ A*W^e ∧ ‖v θ' s‖ ≤ A*W^e ∧ ‖v θ s-v θ' s‖ ≤ J*δ*W^e := by
      by_cases hs : s.val ∈ (P.inputReads t).vec
      · simpa only [v,ite_eq_left hs,Real.norm_eq_abs] using hz (Fin.castLE t.isLt.le s) hs
      · simp only [v,ite_eq_right hs,norm_zero,sub_zero]
        exact ⟨by positivity,by positivity,by positivity⟩
    exact ⟨(pi_norm_le_iff_of_nonneg (by positivity)).2 fun s => (h s).1,
      (pi_norm_le_iff_of_nonneg (by positivity)).2 fun s => (h s).2.1,
      (pi_norm_le_iff_of_nonneg (by positivity)).2 fun s => (h s).2.2⟩
  rw [heq θ,heq θ']
  have hb := pl_append_lip hF hK hA hJ hW hδ _ _ _ _ (hμ θ hθ) (hμ θ' hθ')
    hv.1 hv.2.1 hμd hv.2.2
  exact hb.trans (mul_le_mul_of_nonneg_right
    (mul_le_mul_of_nonneg_right (le_add_of_nonneg_right zero_le_one) hδ) (by positivity))

/-- Parameter sensitivities obey the same alternating causal degrees as the rows. -/
theorem row_parameter_lip (p q : ℕ) (hp : P.Valid p q) (K : ℝ) (hK : 0 < K) :
    ∃ B > (0 : ℝ), ∀ (θ θ' : P.Params), θ.Bounded K → θ'.Bounded K → ∀ z (t : Fin P.T),
      t.val ∈ P.steps →
      |P.rowG θ z t - P.rowG θ' z t| ≤ B * θ.gap θ' * (1 + ‖z‖ ^ ((p+1) ^ (P.rank t / 2))) ∧
      |P.rowH θ z t - P.rowH θ' z t| ≤ B * θ.gap θ' * (1 + ‖z‖ ^ ((p+1) ^ ((P.rank t + 1) / 2))) := by
  let dg (t : ℕ) := (p+1)^(P.rank t/2)
  let dh (t : ℕ) := (p+1)^((P.rank t+1)/2)
  obtain ⟨A,hA,hgrowth⟩ := P.row_growth p q hp K hK
  have hw (z : Fin P.T → ℝ) : 1 ≤ 1+‖z‖ := le_add_of_nonneg_right (norm_nonneg _)
  have env (z : Fin P.T → ℝ) (e : ℕ) : 1+‖z‖^e ≤ 2*(1+‖z‖)^e := by
    have h₁ : 1 ≤ (1+‖z‖)^e := one_le_pow₀ (hw z)
    have h₂ := pow_le_pow_left₀ (norm_nonneg z) (show ‖z‖ ≤ 1+‖z‖ by linarith) e
    linarith only [h₁,h₂]
  have upper (z : Fin P.T → ℝ) (e : ℕ) : (1+‖z‖)^e ≤ (2:ℝ)^e*(1+‖z‖^e) := by
    rcases le_total ‖z‖ 1 with h | h
    · have h' := pow_le_pow_left₀ (show 0 ≤ 1+‖z‖ by positivity) (by linarith : 1+‖z‖ ≤ 2) e
      exact h'.trans (le_mul_of_one_le_right (by positivity) (le_add_of_nonneg_right (by positivity)))
    · have he := pow_le_pow_left₀ (show 0 ≤ 1+‖z‖ by positivity)
        (by linarith : 1+‖z‖ ≤ 2*‖z‖) e
      rw [mul_pow] at he
      exact he.trans (mul_le_mul_of_nonneg_left (le_add_of_nonneg_left zero_le_one) (by positivity))
  have growth (θ : P.Params) (hθ : θ.Bounded K) (z : Fin P.T → ℝ) (t : Fin P.T) (ht : t.val ∈ P.steps) :
      |P.rowG θ z t| ≤ (2*A)*(1+‖z‖)^dg t ∧ |P.rowH θ z t| ≤ (2*A)*(1+‖z‖)^dh t := by
    obtain ⟨h₁,h₂⟩ := hgrowth θ hθ z t ht
    exact ⟨h₁.trans ((mul_le_mul_of_nonneg_left (env z _) hA.le).trans_eq (by ring)),
      h₂.trans ((mul_le_mul_of_nonneg_left (env z _) hA.le).trans_eq (by ring))⟩
  let Q (t : Fin P.T) (B : ℝ) :=
    ∀ θ θ' : P.Params, θ.Bounded K → θ'.Bounded K → ∀ z : Fin P.T → ℝ, t.val ∈ P.steps →
      |P.rowG θ z t - P.rowG θ' z t| ≤ B*θ.gap θ'*(1+‖z‖)^dg t ∧
      |P.rowH θ z t - P.rowH θ' z t| ≤ B*θ.gap θ'*(1+‖z‖)^dh t
  have step (k : ℕ) : ∀ t : Fin P.T, t.val = k → ∃ B > (0 : ℝ), Q t B := by
    induction k using Nat.strong_induction_on with
    | _ k ih =>
      intro t ht
      subst k
      have hb (s : Fin P.T) : ∃ B > (0 : ℝ), s < t → Q s B := by
        by_cases h : s < t
        · obtain ⟨B,hB,hQ⟩ := ih s.val h s rfl
          exact ⟨B,hB,fun _ => hQ⟩
        · exact ⟨1,zero_lt_one,fun hs => (h hs).elim⟩
      choose b hb hQ using hb
      let J := ∑ s : Fin P.T, b s
      have hJ : 0 ≤ J := sum_nonneg fun s _ => (hb s).le
      have hJb (s : Fin P.T) : b s ≤ J := single_le_sum (fun j _ => (hb j).le) (mem_univ s)
      let m := if P.rank t = 0 then 0 else (p+1)^((P.rank t-1)/2)
      have hm : (p+1)*m ≤ dh t := by
        by_cases h : P.rank t = 0
        · simp [m,h]
        · simp only [m,ite_eq_right h,dh,← pow_succ']
          rw [show (P.rank t-1)/2+1 = (P.rank t+1)/2 by omega]
      obtain ⟨B,hB,hH⟩ := P.rowH_parameter_step p q hp t K (2*A) J m hK.le (by positivity) hJ
      let C₀ : ℝ := 1 + B + (P.T:ℝ)*(1+2*A+K*J)
      refine ⟨C₀, by
        unfold C₀
        positivity, ?_⟩
      intro θ θ' hθ hθ' z ht
      let W := 1+‖z‖
      let δ := θ.gap θ'
      have hδ : 0 ≤ δ := le_trans (norm_nonneg _) (le_max_left _ _)
      have hpw (e : ℕ) : 0 ≤ W^e := pow_nonneg (zero_le_one.trans (hw z)) _
      have hc : 0 ≤ 1+2*A+K*J := by positivity
      have hB₀ : B ≤ C₀ := by
        unfold C₀
        linarith only [mul_nonneg (Nat.cast_nonneg P.T) hc]
      have hH' : |P.rowH θ z t-P.rowH θ' z t| ≤ B*δ*W^dh t := by
        refine (hH θ θ' hθ hθ' z ?_).trans
          (mul_le_mul_of_nonneg_left (pow_le_pow_right₀ (hw z) hm) (mul_nonneg hB.le hδ))
        intro s hread
        obtain ⟨hsteps,hst,_⟩ := hp.input_vec t t.isLt s hread
        have hr := P.rank_lt s t hsteps hst
        have hsm : dg s ≤ m := by
          have hn : P.rank t ≠ 0 := by omega
          simp only [dg,m,ite_eq_right hn]
          exact Nat.pow_le_pow_right (Nat.succ_pos p) (by omega)
        have he := pow_le_pow_right₀ (hw z) hsm
        exact ⟨(growth θ hθ z s hsteps).1.trans (mul_le_mul_of_nonneg_left he (by positivity)),
          (growth θ' hθ' z s hsteps).1.trans (mul_le_mul_of_nonneg_left he (by positivity)),
          ((hQ s hst θ θ' hθ hθ' z hsteps).1.trans
            (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right (hJb s) hδ) (hpw _))).trans
            (mul_le_mul_of_nonneg_left he (mul_nonneg hJ hδ))⟩
      refine ⟨?_,hH'.trans (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right hB₀ hδ) (hpw _))⟩
      have hhat : |P.hats θ z t-P.hats θ' z t| ≤ (P.T:ℝ)*δ*W^dg t := by
        unfold hats
        rw [← sum_sub_distrib]
        refine (abs_sum_le_sum_abs _ _).trans ?_
        have hz : ‖z‖ ≤ W^dg t :=
          (le_add_of_nonneg_left zero_le_one).trans (by
            simpa only [pow_one] using pow_le_pow_right₀ (hw z) (Nat.one_le_pow' (P.rank t/2) p : 1 ≤ dg t))
        calc
          _ ≤ ∑ _s ∈ insert t (P.same t), δ*W^dg t := by
            refine sum_le_sum fun s _ => ?_
            rw [← sub_mul,abs_mul]
            have hz' : |z s| ≤ ‖z‖ := by simpa only [Real.norm_eq_abs] using norm_le_pi_norm z s
            exact mul_le_mul (P.coord_le_gap θ θ' t s).1 (hz'.trans hz) (abs_nonneg _) hδ
          _ = ((insert t (P.same t)).card:ℝ)*(δ*W^dg t) := by rw [sum_const,nsmul_eq_mul]
          _ ≤ _ := by
            rw [mul_assoc]
            exact mul_le_mul_of_nonneg_right
              (by exact_mod_cast ((card_le_univ _).trans_eq (Fintype.card_fin P.T))) (mul_nonneg hδ (hpw _))
      have hcorr : |(∑ r ∈ P.opposite t, θ.gamma t r * P.rowH θ z r)-
          ∑ r ∈ P.opposite t, θ'.gamma t r * P.rowH θ' z r| ≤
          ((P.T:ℝ)*(2*A+K*J))*δ*W^dg t := by
        rw [← sum_sub_distrib]
        refine (abs_sum_le_sum_abs _ _).trans ?_
        calc
          _ ≤ ∑ _r ∈ P.opposite t, (2*A+K*J)*δ*W^dg t := by
            refine sum_le_sum fun r hr => ?_
            by_cases hsteps : r.val ∈ P.steps
            · have hrt := (mem_filter.mp hr).2.1
              have hrs := P.rank_lt r t hsteps hrt
              have hdeg : dh r ≤ dg t := Nat.pow_le_pow_right (Nat.succ_pos p) (by omega)
              have he := pow_le_pow_right₀ (hw z) hdeg
              have hg := (growth θ hθ z r hsteps).2.trans (mul_le_mul_of_nonneg_left he (by positivity))
              have hL := (((hQ r hrt θ θ' hθ hθ' z hsteps).2).trans
                (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right (hJb r) hδ) (hpw _))).trans
                (mul_le_mul_of_nonneg_left he (mul_nonneg hJ hδ))
              rw [show θ.gamma t r * P.rowH θ z r-θ'.gamma t r * P.rowH θ' z r =
                (θ.gamma t r-θ'.gamma t r)*P.rowH θ z r +
                  θ'.gamma t r*(P.rowH θ z r-P.rowH θ' z r) by ring]
              refine (abs_add_le _ _).trans ?_
              rw [abs_mul,abs_mul]
              exact (add_le_add (mul_le_mul (P.coord_le_gap θ θ' t r).2.1 hg (abs_nonneg _) hδ)
                (mul_le_mul (hθ'.1 t r).2 hL (abs_nonneg _) hK.le)).trans_eq (by ring)
            · rw [P.rowH_padding p q hp θ z r hsteps,P.rowH_padding p q hp θ' z r hsteps]
              simp only [mul_zero,sub_zero,abs_zero]
              positivity
          _ = ((P.opposite t).card:ℝ)*((2*A+K*J)*δ*W^dg t) := by rw [sum_const,nsmul_eq_mul]
          _ ≤ _ := by
            rw [mul_assoc (P.T:ℝ) (2*A+K*J)]
            simp only [mul_assoc]
            exact mul_le_mul_of_nonneg_right
              (by exact_mod_cast ((card_le_univ _).trans_eq (Fintype.card_fin P.T))) (by positivity)
      rw [P.rowG_eq θ z t,P.rowG_eq θ' z t,add_sub_add_comm]
      refine ((abs_add_le _ _).trans (add_le_add hhat hcorr)).trans ?_
      rw [← add_mul,← add_mul]
      refine mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right ?_ hδ) (hpw _)
      unfold C₀
      linarith only [hB]
  choose b hb hQ using fun t : Fin P.T => step t.val t rfl
  let B := 1 + ∑ t : Fin P.T, b t*((2:ℝ)^dg t+(2:ℝ)^dh t)
  have hB : 0 < B := by
    unfold B
    apply add_pos_of_pos_of_nonneg zero_lt_one
    exact sum_nonneg fun t _ => mul_nonneg (hb t).le (by positivity)
  refine ⟨B,hB,fun θ θ' hθ hθ' z t ht => ?_⟩
  have hδ : 0 ≤ θ.gap θ' := le_trans (norm_nonneg _) (le_max_left _ _)
  have hBt : b t*((2:ℝ)^dg t+(2:ℝ)^dh t) ≤ B :=
    (single_le_sum (s := (univ : Finset (Fin P.T)))
      (f := fun j => b j*((2:ℝ)^dg j+(2:ℝ)^dh j)) (fun j _ => by
        have := hb j
        positivity) (mem_univ t)).trans (le_add_of_nonneg_left zero_le_one)
  obtain ⟨hg,hh⟩ := hQ t θ θ' hθ hθ' z ht
  have combine (e : ℕ) (he : e = dg t ∨ e = dh t) :
      b t*θ.gap θ'*(1+‖z‖)^e ≤ B*θ.gap θ'*(1+‖z‖^e) := by
    refine (mul_le_mul_of_nonneg_left (upper z e) (mul_nonneg (hb t).le hδ)).trans ?_
    rw [show b t*θ.gap θ'*((2:ℝ)^e*(1+‖z‖^e)) =
      (b t*(2:ℝ)^e)*θ.gap θ'*(1+‖z‖^e) by ring]
    have hsum : (2:ℝ)^e ≤ (2:ℝ)^dg t+(2:ℝ)^dh t := by
      rcases he with h | h
      · rw [h]
        exact le_add_of_nonneg_right (by positivity)
      · rw [h]
        exact le_add_of_nonneg_left (by positivity)
    exact mul_le_mul_of_nonneg_right
      (mul_le_mul_of_nonneg_right ((mul_le_mul_of_nonneg_left hsum (hb t).le).trans hBt) hδ) (by positivity)
  exact ⟨hg.trans (combine _ (Or.inl rfl)),hh.trans (combine _ (Or.inr rfl))⟩

end Program
end TensorEngine.VardimReal.BetaStar
