import TensorEngine.Proofs.VardimRate.BetaStar.Rows

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.VardimReal.BetaStar.Program

variable {C : Type} [DecidableEq C] (P : Program C)

/-- The uniform-class row-degree bound on compact MatMul rank. -/
theorem row_growth (p q : ℕ) (hp : P.Valid p q) (K : ℝ) (hK : 0 < K) :
    ∃ B > (0 : ℝ), ∀ (θ : P.Params), θ.Bounded K → ∀ z (t : Fin P.T), t.val ∈ P.steps →
      |P.rowG θ z t| ≤ B * (1 + ‖z‖ ^ ((p+1) ^ (P.rank t / 2))) ∧
      |P.rowH θ z t| ≤ B * (1 + ‖z‖ ^ ((p+1) ^ ((P.rank t + 1) / 2))) := by
  let dg (t : ℕ) := (p+1)^(P.rank t/2)
  let dh (t : ℕ) := (p+1)^((P.rank t+1)/2)
  have one_dg (t) : 1 ≤ dg t := Nat.one_le_pow' _ _
  have step : ∀ k : ℕ, ∀ t : Fin P.T, t.val = k → t.val ∈ P.steps →
      ∃ B ≥ (1 : ℝ), ∀ (θ : P.Params), θ.Bounded K → ∀ z : Fin P.T → ℝ,
        |P.rowG θ z t| ≤ B*(1+‖z‖)^dg t ∧ |P.rowH θ z t| ≤ B*(1+‖z‖)^dh t := by
    intro k
    induction k using Nat.strong_induction_on with
    | _ k ih =>
      intro t ht hsteps
      subst k
      have prev (s : Fin P.T) : ∃ B ≥ (1 : ℝ), ∀ θ : P.Params, θ.Bounded K → ∀ z : Fin P.T → ℝ,
          s.val < t.val → s.val ∈ P.steps →
          |P.rowG θ z s| ≤ B*(1+‖z‖)^dg s ∧ |P.rowH θ z s| ≤ B*(1+‖z‖)^dh s := by
        by_cases h : s.val < t.val ∧ s.val ∈ P.steps
        · obtain ⟨B,hB,hb⟩ := ih s.val h.1 s rfl h.2
          exact ⟨B,hB,fun θ hθ z _ _ => hb θ hθ z⟩
        · exact ⟨1,le_rfl,fun _ _ _ hs ht' => (h ⟨hs,ht'⟩).elim⟩
      choose b hb hbnd using prev
      let A := ∑ s : Fin P.T, b s
      have hA : 0 ≤ A := sum_nonneg fun s _ => zero_le_one.trans (hb s)
      have hAb (s : Fin P.T) : b s ≤ A :=
        single_le_sum (fun a _ => zero_le_one.trans (hb a)) (mem_univ s)
      let m := if P.rank t = 0 then 0 else (p+1)^((P.rank t-1)/2)
      have hmdiv : (p+1)*m ≤ dh t := by
        by_cases h0 : P.rank t = 0
        · simp [m,h0]
        · simp only [m,ite_eq_right h0,dh,← pow_succ']
          rw [show (P.rank t-1)/2+1 = (P.rank t+1)/2 by omega]
      obtain ⟨BH,hBH,hH⟩ := P.rowH_envelope p q hp t K A m hK.le hA
      let T₀ : ℝ := P.T
      let B := T₀*K + T₀*(K*A) + BH + 1
      have hT₀ : 0 ≤ T₀ := by
        dsimp [T₀]
        positivity
      have hB : 1 ≤ B := by
        unfold B
        linarith [mul_nonneg hT₀ hK.le, mul_nonneg hT₀ (mul_nonneg hK.le hA)]
      refine ⟨B,hB,?_⟩
      intro θ hθ z
      let W := 1+‖z‖
      have hW : 1 ≤ W := le_add_of_nonneg_right (norm_nonneg _)
      have hW0 : 0 ≤ W := zero_le_one.trans hW
      have hH' : |P.rowH θ z t| ≤ BH * W^dh t := by
        refine (hH θ hθ z ?_).trans (mul_le_mul_of_nonneg_left
          (pow_le_pow_right₀ hW hmdiv) hBH.le)
        intro s hs
        obtain ⟨hsstep,hst,_⟩ := hp.input_vec t t.isLt s hs
        have hRank := P.rank_lt s t hsstep hst
        have hdm : dg s ≤ m := by
          have h0 : P.rank t ≠ 0 := by omega
          simp only [dg,m,ite_eq_right h0]
          exact Nat.pow_le_pow_right (Nat.succ_pos p) (by omega)
        exact ((hbnd s θ hθ z hst hsstep).1.trans
          (mul_le_mul_of_nonneg_right (hAb s) (pow_nonneg hW0 _))).trans
          (mul_le_mul_of_nonneg_left (pow_le_pow_right₀ hW hdm) hA)
      have hhat : |P.hats θ z t| ≤ (T₀*K)*W^dg t := by
        unfold hats
        refine (abs_sum_le_sum_abs _ _).trans ?_
        have hw : ‖z‖ ≤ W^dg t :=
          (le_add_of_nonneg_left zero_le_one).trans (by
            simpa only [pow_one] using pow_le_pow_right₀ hW (one_dg t))
        calc
          _ ≤ ∑ _s ∈ insert t (P.same t), K * W^dg t := by
            refine sum_le_sum fun s _ => ?_
            rw [abs_mul]
            have hz : |z s| ≤ ‖z‖ := by simpa only [Real.norm_eq_abs] using norm_le_pi_norm z s
            exact mul_le_mul (hθ.1 t s).1 (hz.trans hw) (abs_nonneg _) hK.le
          _ = ((insert t (P.same t)).card:ℝ)*(K*W^dg t) := by rw [sum_const,nsmul_eq_mul]
          _ ≤ (T₀*K)*W^dg t := by
            rw [mul_assoc]
            exact mul_le_mul_of_nonneg_right (by
              dsimp [T₀]
              exact_mod_cast ((card_le_univ _).trans_eq (Fintype.card_fin P.T)))
              (mul_nonneg hK.le (pow_nonneg hW0 _))
      have hdot : |∑ r ∈ P.opposite t, θ.gamma t r * P.rowH θ z r| ≤ (T₀*(K*A))*W^dg t := by
        refine (abs_sum_le_sum_abs _ _).trans ?_
        calc
          _ ≤ ∑ _r ∈ P.opposite t, K*(A*W^dg t) := by
            refine sum_le_sum fun r hr => ?_
            have hrt : r.val < t.val := ((mem_filter.mp hr).2).1
            have hHr : |P.rowH θ z r| ≤ A*W^dg t := by
              by_cases hs : r.val ∈ P.steps
              · have hRank := P.rank_lt r t hs hrt
                have hde : dh r ≤ dg t := Nat.pow_le_pow_right (Nat.succ_pos p) (by omega)
                exact ((hbnd r θ hθ z hrt hs).2.trans
                  (mul_le_mul_of_nonneg_right (hAb r) (pow_nonneg hW0 _))).trans
                  (mul_le_mul_of_nonneg_left (pow_le_pow_right₀ hW hde) hA)
              · rw [P.rowH_padding p q hp θ z r hs, abs_zero]
                positivity
            rw [abs_mul]
            exact mul_le_mul (hθ.1 t r).2 hHr (abs_nonneg _) hK.le
          _ = ((P.opposite t).card:ℝ)*(K*(A*W^dg t)) := by rw [sum_const,nsmul_eq_mul]
          _ ≤ (T₀*(K*A))*W^dg t := by
            rw [mul_assoc, mul_assoc]
            exact mul_le_mul_of_nonneg_right (by
              dsimp [T₀]
              exact_mod_cast ((card_le_univ _).trans_eq (Fintype.card_fin P.T)))
              (by positivity)
      rw [P.rowG_eq]
      have hG := (abs_add_le _ _).trans (add_le_add hhat hdot)
      exact ⟨hG.trans (by
        rw [← add_mul]
        apply mul_le_mul_of_nonneg_right _ (pow_nonneg hW0 _)
        unfold B
        linarith), hH'.trans (mul_le_mul_of_nonneg_right
          (by
            unfold B
            linarith [mul_nonneg hT₀ hK.le, mul_nonneg hT₀ (mul_nonneg hK.le hA)])
          (pow_nonneg hW0 _))⟩
  have all (t : Fin P.T) : ∃ B ≥ (1 : ℝ),
      ∀ θ : P.Params, θ.Bounded K → ∀ z : Fin P.T → ℝ, t.val ∈ P.steps →
        |P.rowG θ z t| ≤ B*(1+‖z‖)^dg t ∧ |P.rowH θ z t| ≤ B*(1+‖z‖)^dh t := by
    by_cases ht : t.val ∈ P.steps
    · obtain ⟨B,hB,h⟩ := step t.val t rfl ht
      exact ⟨B,hB,fun θ hθ z _ => h θ hθ z⟩
    · exact ⟨1,le_rfl,fun _ _ _ hh => (ht hh).elim⟩
  choose b hb hbound using all
  let M := 1 + ∑ t : Fin P.T, b t * ((2:ℝ)^dg t + (2:ℝ)^dh t)
  have hMb (t : Fin P.T) : b t * ((2:ℝ)^dg t + (2:ℝ)^dh t) ≤ M := by
    unfold M
    refine (single_le_sum (s := (univ : Finset (Fin P.T)))
      (f := fun t => b t * ((2:ℝ)^dg t + (2:ℝ)^dh t)) (fun s _ => by
        have := hb s
        positivity) (mem_univ t)).trans ?_
    linarith
  have hM : 0 < M := by
    unfold M
    apply add_pos_of_pos_of_nonneg zero_lt_one
    exact sum_nonneg fun t _ => mul_nonneg (zero_le_one.trans (hb t)) (by positivity)
  refine ⟨M,hM,?_⟩
  intro θ hθ z t ht
  have env (e : ℕ) : (1+‖z‖)^e ≤ (2:ℝ)^e*(1+‖z‖^e) := by
    rcases le_total ‖z‖ 1 with h | h
    · have h' := pow_le_pow_left₀ (show 0 ≤ 1+‖z‖ by positivity) (by linarith : 1+‖z‖ ≤ 2) e
      exact h'.trans (le_mul_of_one_le_right (by positivity)
        (le_add_of_nonneg_right (by positivity)))
    · have he := pow_le_pow_left₀ (show 0 ≤ 1+‖z‖ by positivity)
        (by linarith : 1+‖z‖ ≤ 2*‖z‖) e
      rw [mul_pow] at he
      exact he.trans (mul_le_mul_of_nonneg_left (le_add_of_nonneg_left zero_le_one) (by positivity))
  have hb₀ := zero_le_one.trans (hb t)
  obtain ⟨hg,hh⟩ := hbound t θ hθ z ht
  refine ⟨?_,?_⟩
  · exact (hg.trans ((mul_le_mul_of_nonneg_left (env (dg t)) hb₀).trans_eq
      (mul_assoc _ _ _).symm)).trans
      (mul_le_mul_of_nonneg_right ((mul_le_mul_of_nonneg_left
        (le_add_of_nonneg_right (by positivity)) hb₀).trans (hMb t)) (by positivity))
  · exact (hh.trans ((mul_le_mul_of_nonneg_left (env (dh t)) hb₀).trans_eq
      (mul_assoc _ _ _).symm)).trans
      (mul_le_mul_of_nonneg_right ((mul_le_mul_of_nonneg_left
        (le_add_of_nonneg_left (by positivity)) hb₀).trans (hMb t)) (by positivity))

end TensorEngine.VardimReal.BetaStar.Program
