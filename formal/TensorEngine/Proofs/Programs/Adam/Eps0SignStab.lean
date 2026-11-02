/- The sign program (`Eps0SignDefs.lean`) is stable along its frozen program: the hypotheses of
   `NonSmooth.netsorPW_master_frozen` and `NonSmooth.netsorPW_avg_frozen`.

   As in `BatchLimit/ReluStab.lean`: Lipschitz functions of the row, coefficients continuous in the moments, bounded
   (act') times regular factors, and the unit steps of sign = heav(κ) − heav(−κ), stable because the limit of κ has no
   atom at 0 (`sg_heav`, from `stabAlong_heav_expr`); regularity of every factor from the frozen master theorem
   (`sg_reg`, from `regAlong_frozen`). Every no-atom fact is read at the horizon limit point (`Eps0SignProg.lean`) and
   moved to stage k by `kink_lift`. Averages of a degree-1 pseudo-Lipschitz function of stable regular functions are
   stable (`avgStabAlong_pl`, Cauchy–Schwarz). -/
import TensorEngine.Proofs.Programs.Adam.Eps0SignProg
import TensorEngine.Proofs.Programs.General.RowBasic

open MeasureTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.AdamMlp

open GenX GenX.NonSmooth
open Limits (PseudoLipschitz)

/-! ### Degree-1 pseudo-Lipschitz averages of stable functions -/

section PL

variable {M a k : ℕ} {m0 : Fin a → ℝ} {G : (n : ℕ) → (Idx M n → ℝ) → Fin n → Fin k → ℝ}

lemma toZeroAbove_sum {ι : Type*} (S : Finset ι) {Y : ι → (n : ℕ) → (Idx M n → ℝ) → ℝ}
    (h : ∀ i ∈ S, ToZeroAbove (Y i)) : ToZeroAbove fun n Ws => ∑ i ∈ S, Y i n Ws := by
  classical
  induction S using Finset.induction_on with
  | empty => exact fun ε hε => by simp [not_le.mpr hε]
  | insert j S hj ih =>
      simp_rw [sum_insert hj]
      exact toZeroAbove_add (h j (mem_insert_self j S)) (ih fun i hi => h i (mem_insert_of_mem hi))

lemma norm_sq_le_sum {D : ℕ} (v : Fin D → ℝ) : ‖v‖ ^ 2 ≤ ∑ d, v d ^ 2 := by
  have h : ‖v‖ ≤ Real.sqrt (∑ d, v d ^ 2) := (pi_norm_le_iff_of_nonneg (Real.sqrt_nonneg _)).2 fun d => by
    rw [Real.norm_eq_abs, ← Real.sqrt_sq_eq_abs]
    exact Real.sqrt_le_sqrt (single_le_sum (f := fun d => v d ^ 2) (fun _ _ => sq_nonneg _) (mem_univ d))
  calc ‖v‖ ^ 2 ≤ Real.sqrt (∑ d, v d ^ 2) ^ 2 := pow_le_pow_left₀ (norm_nonneg v) h 2
    _ = ∑ d, v d ^ 2 := Real.sq_sqrt (sum_nonneg fun _ _ => sq_nonneg _)

lemma ms_norm_le {n D : ℕ} (x : Fin n → Fin D → ℝ) :
    Stab.ms (fun i => ‖x i‖) ≤ ∑ d, Stab.ms fun i => x i d := by
  unfold Stab.ms
  rw [← sum_div, sum_comm]
  exact div_le_div_of_nonneg_right (sum_le_sum fun i _ => by simpa using norm_sq_le_sum (x i)) (Nat.cast_nonneg n)

/-- The deterministic bound behind `avgStabAlong_pl`. -/
lemma avg_pl_sq_le {n D : ℕ} {f : (Fin D → ℝ) → ℝ} {L : ℝ} (hf : PseudoLipschitz f L 1) (x y : Fin n → Fin D → ℝ) :
    ((∑ i, f (x i)) / n - (∑ i, f (y i)) / n) ^ 2
      ≤ L ^ 2 * (3 * (∑ d, Stab.ms fun i => x i d - y i d)
        + 3 * ((∑ d, Stab.ms fun i => x i d - y i d) * ∑ d, Stab.ms fun i => x i d - y i d)
        + 12 * ((∑ d, Stab.ms fun i => y i d) * ∑ d, Stab.ms fun i => x i d - y i d)) := by
  set Δ := ∑ d, Stab.ms fun i => x i d - y i d
  set Y := ∑ d, Stab.ms fun i => y i d
  have hΔ : 0 ≤ Δ := sum_nonneg fun _ _ => Stab.ms_nonneg _
  have hY : 0 ≤ Y := sum_nonneg fun _ _ => Stab.ms_nonneg _
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · simp only [Nat.cast_zero, div_zero, sub_zero]
    norm_num
    positivity
  set A := fun i => 1 + ‖x i‖ + ‖y i‖
  set B := fun i => ‖x i - y i‖
  have hb : Stab.ms B ≤ Δ := ms_norm_le (fun i d => x i d - y i d)
  have hy : Stab.ms (fun i => ‖y i‖) ≤ Y := ms_norm_le y
  have hpt : ∀ i, A i ^ 2 ≤ 3 + 3 * B i ^ 2 + 12 * ‖y i‖ ^ 2 := fun i => by
    have h1 := norm_sub_norm_le (x i) (y i)
    have h0 : 0 ≤ A i := by positivity
    have h2 : A i ≤ 1 + B i + 2 * ‖y i‖ := by
      simp only [A, B]
      linarith
    have h3 : A i ^ 2 ≤ (1 + B i + 2 * ‖y i‖) ^ 2 := pow_le_pow_left₀ h0 h2 2
    nlinarith [sq_nonneg (1 - B i), sq_nonneg (1 - 2 * ‖y i‖), sq_nonneg (B i - 2 * ‖y i‖)]
  have hn' : (n : ℝ) ≠ 0 := (Nat.cast_pos.2 hn).ne'
  have ha : Stab.ms A ≤ 3 + 3 * Δ + 12 * Y := by
    have hs : Stab.ms A ≤ (∑ i, (3 + 3 * B i ^ 2 + 12 * ‖y i‖ ^ 2)) / n :=
      div_le_div_of_nonneg_right (sum_le_sum fun i _ => hpt i) (Nat.cast_nonneg n)
    have he : (∑ i, (3 + 3 * B i ^ 2 + 12 * ‖y i‖ ^ 2)) / n
        = 3 + 3 * Stab.ms B + 12 * Stab.ms fun i => ‖y i‖ := by
      unfold Stab.ms
      rw [sum_add_distrib, sum_add_distrib, ← mul_sum, ← mul_sum]
      simp only [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
      field_simp
    linarith
  have hd : |(∑ i, f (x i)) / n - (∑ i, f (y i)) / n| ≤ |L| * ((∑ i, A i * B i) / n) := by
    rw [← sub_div, ← sum_sub_distrib, abs_div, Nat.abs_cast, mul_div_assoc', mul_sum]
    refine div_le_div_of_nonneg_right ((abs_sum_le_sum_abs _ _).trans (sum_le_sum fun i _ => ?_))
      (Nat.cast_nonneg n)
    refine (hf (x i) (y i)).trans ?_
    rw [pow_one]
    have := mul_nonneg (by positivity : (0 : ℝ) ≤ A i) (norm_nonneg (x i - y i))
    calc L * A i * B i = L * (A i * B i) := by ring
      _ ≤ |L| * (A i * B i) := mul_le_mul_of_nonneg_right (le_abs_self L) this
  have hcs := Stab.avg_mul_sq_le A B
  calc ((∑ i, f (x i)) / n - (∑ i, f (y i)) / n) ^ 2
      ≤ (|L| * ((∑ i, A i * B i) / n)) ^ 2 := by
        rw [← sq_abs]
        exact pow_le_pow_left₀ (abs_nonneg _) hd 2
    _ = L ^ 2 * ((∑ i, A i * B i) / n) ^ 2 := by rw [mul_pow, sq_abs]
    _ ≤ L ^ 2 * (Stab.ms A * Stab.ms B) := by gcongr
    _ ≤ L ^ 2 * ((3 + 3 * Δ + 12 * Y) * Δ) :=
        mul_le_mul_of_nonneg_left (mul_le_mul ha hb (Stab.ms_nonneg _) (by linarith)) (sq_nonneg L)
    _ = _ := by ring

/-- **Averages of a degree-1 pseudo-Lipschitz function of stable functions with regular values are stable.** -/
theorem avgStabAlong_pl {D : ℕ} {Q : Fin D → (Fin a → ℝ) → (Fin k → ℝ) → ℝ} (sQ : ∀ d, StabAlong G (Q d) m0)
    (rQ : ∀ d, RegAlong G (Q d m0)) {f : (Fin D → ℝ) → ℝ} {L : ℝ} (hf : PseudoLipschitz f L 1) :
    AvgStabAlong G (fun m u => f fun d => Q d m u) m0 := fun G' m hd hm => by
  refine cvp_zero_of_toZeroAbove_sq ?_
  set Δ : (n : ℕ) → (Idx M n → ℝ) → ℝ := fun n Ws =>
    ∑ d, Stab.ms fun i => Q d (m n Ws) (G' n Ws i) - Q d m0 (G n Ws i)
  have hΔ0 : ∀ n Ws, 0 ≤ Δ n Ws := fun _ _ => sum_nonneg fun _ _ => Stab.ms_nonneg _
  have tΔ : ToZeroAbove Δ := toZeroAbove_sum _ fun d _ => fun ε hε => sQ d G' m hd hm ε hε
  have t2 : ToZeroAbove fun n Ws => Δ n Ws * Δ n Ws := toZeroAbove_mul_bdd tΔ hΔ0 (bdd_of_toZeroAbove tΔ)
  have t3 : ToZeroAbove fun n Ws => (∑ d, Stab.ms fun i => Q d m0 (G n Ws i)) * Δ n Ws := by
    simp_rw [sum_mul]
    exact toZeroAbove_sum _ fun d _ => toZeroAbove_bdd_mul (rQ d).1 tΔ hΔ0
  have tsum := toZeroAbove_add (toZeroAbove_add tΔ t2) t3
  refine toZeroAbove_of_le tsum (fun n Ws => ?_) (L ^ 2 * 12) fun n Ws => ?_
  · have := hΔ0 n Ws
    have : 0 ≤ ∑ d, Stab.ms fun i => Q d m0 (G n Ws i) := sum_nonneg fun _ _ => Stab.ms_nonneg _
    positivity
  · have h := avg_pl_sq_le hf (fun i d => Q d (m n Ws) (G' n Ws i)) (fun i d => Q d m0 (G n Ws i))
    have := hΔ0 n Ws
    have hY : 0 ≤ ∑ d, Stab.ms fun i => Q d m0 (G n Ws i) := sum_nonneg fun _ _ => Stab.ms_nonneg _
    have hL := sq_nonneg L
    refine h.trans ?_
    nlinarith [mul_nonneg hL this, mul_nonneg hL (mul_nonneg this this), mul_nonneg hL (mul_nonneg hY this)]

end PL

/-! ### The frozen sign program -/

variable {c : Cfg} (hc : SgReg c)

/-- The frozen sign program's G-vars at stage k. -/
abbrev sgFrz (c : Cfg) (k : ℕ) : (n : ℕ) → (Idx (K 1 + 1) n → ℝ) → Fin n → Fin k → ℝ := fun n Ws =>
  GenX.gvarsT (aMat 1) aTr (xM (fun _ => 1) (phiFrozen (aMat 1) aTr (fun _ => 1) (sgPhi c) (sgPsi c) (K 1))
    (sgPsi c)) n k Ws

/-- The limit moments read at stage k. -/
abbrev sgMst (c : Cfg) (k : ℕ) : Fin k → ℝ := fun b => GenX.momStar (aMat 1) aTr (fun _ => 1) (sgPhi c) (sgPsi c) (K 1) b

include hc

/-- A no-kink condition at the horizon limit point holds at the stage-a limit point of the chosen expressions. -/
lemma sg_lift {a : ℕ} (ha : a ≤ K 1) {e : PExpr (a + a)} (he : e.WF) (hk : e.NoKinkAtom (stdPi (K 1)) (sgPt c a ha)) :
    e.NoKinkAtom (stdPi a) (limPt (aMat 1) aTr (fun _ => 1) (eφ (sgPW hc)) (eψ (sgPW hc)) (K 1) a) := by
  rw [← kink_lift (aMat 1) aTr (fun _ => 1) (eψ := eψ (sgPW hc)) (pwf_eφ (sgPW hc)) he (K 1) ha, ptAt_eφ (sgPW hc) ha]
  exact hk

/-- Regular frozen values of a function piecewise at the horizon limit point. -/
lemma sg_reg {k : ℕ} (hk : k ≤ K 1) {q : (Fin k → ℝ) → (Fin k → ℝ) → ℝ}
    (hq : PW (stdPi (K 1)) (sgPt c k hk) (atV q)) : RegAlong (sgFrz c k) (q (sgMst c k)) := by
  obtain ⟨e, hwf, hnk, heq⟩ := hq
  have h := regAlong_frozen (pwf_eφ (sgPW hc)) (pwf_eψ (sgPW hc)) (kinksOK_eφ (sgPW hc)) hk e hwf (sg_lift hc hk hwf hnk)
  rw [pwFun_eφ, pwFun_eψ] at h
  have he : (fun u => e.eval (Fin.append (sgMst c k) u)) = q (sgMst c k) := funext fun u => by
    rw [heq, atV_append]
  rwa [he] at h

/-- The unit step of a stable function piecewise at the horizon limit point whose limit has no atom at 0. -/
lemma sg_heav {k : ℕ} (hk : k ≤ K 1) {κ : (Fin k → ℝ) → (Fin k → ℝ) → ℝ}
    (hq : PW (stdPi (K 1)) (sgPt c k hk) (atV κ)) (h0 : stdPi (K 1) {ξ | atV κ (sgPt c k hk ξ) = 0} = 0)
    (s : StabAlong (sgFrz c k) κ (sgMst c k)) : StabAlong (sgFrz c k) (fun m u => heav (κ m u)) (sgMst c k) := by
  obtain ⟨e, hwf, hnk, heq⟩ := hq
  have hstep : (PExpr.step e).NoKinkAtom (stdPi (K 1)) (sgPt c k hk) := ⟨hnk, by simpa only [heq] using h0⟩
  have h0' := (sg_lift hc hk (e := PExpr.step e) hwf hstep).2
  have h := stabAlong_heav_expr (pwf_eφ (sgPW hc)) (pwf_eψ (sgPW hc)) (kinksOK_eφ (sgPW hc)) hk e hwf
    (sg_lift hc hk hwf hnk) h0' (κ := κ) (fun m u => by rw [heq, atV_append])
  rw [pwFun_eφ, pwFun_eψ] at h
  exact h s

lemma sg_sign {k : ℕ} (hk : k ≤ K 1) {κ : (Fin k → ℝ) → (Fin k → ℝ) → ℝ}
    (hq : PW (stdPi (K 1)) (sgPt c k hk) (atV κ)) (h0 : stdPi (K 1) {ξ | atV κ (sgPt c k hk ξ) = 0} = 0)
    (s : StabAlong (sgFrz c k) κ (sgMst c k)) :
    StabAlong (sgFrz c k) (fun m u => Real.sign (κ m u)) (sgMst c k) := by
  have hn : PW (stdPi (K 1)) (sgPt c k hk) (atV fun m u => -κ m u) := ((PW.const 0).sub hq).congr fun v => zero_sub _
  have h0' : stdPi (K 1) {ξ | atV (fun m u => -κ m u) (sgPt c k hk ξ) = 0} = 0 := by
    simpa only [atV, neg_eq_zero] using h0
  have s' : StabAlong (sgFrz c k) (fun m u => -κ m u) (sgMst c k) :=
    stabAlong_congr (stabAlong_smulc (-1) s) fun m u => by ring
  exact stabAlong_congr (stabAlong_sub (sg_heav hc hk hq h0 s) (sg_heav hc hk hn h0' s')) fun m u =>
    (sign_eq_heav _).symm

/-! ### The blocks -/

variable {k : ℕ} (hk : k ≤ K 1)
include hk

omit hc hk in
lemma ss_row (b : ℕ) : StabAlong (sgFrz c k) (fun (_ u : Fin k → ℝ) => eg u b) (sgMst c k) :=
  stabAlong_lip (eg_lip b)

omit hc hk in
lemma ss_fn {g : ℝ → ℝ} (hg : Lip g) (b : ℕ) :
    StabAlong (sgFrz c k) (fun (_ u : Fin k → ℝ) => g (eg u b)) (sgMst c k) :=
  stabAlong_comp hg (ss_row b)

lemma sr_row (b : ℕ) : RegAlong (sgFrz c k) fun u => eg u b :=
  sg_reg hc hk (q := fun _ u => eg u b) (pw_rowV b)

lemma sr_fn {g : ℝ → ℝ} (hg : Lip g) (b : ℕ) : RegAlong (sgFrz c k) fun u => g (eg u b) :=
  sg_reg hc hk (q := fun _ u => g (eg u b)) ((pw_rowV b).fn hg)

lemma ss_bmul {g : ℝ → ℝ} (hg : Lip g) (hB : ∃ B, ∀ x, |g x| ≤ B) (b b' : ℕ) :
    StabAlong (sgFrz c k) (fun (_ u : Fin k → ℝ) => g (eg u b) * eg u b') (sgMst c k) := by
  obtain ⟨B, hB⟩ := hB
  exact stabAlong_mul_bdd (β := fun _ u => g (eg u b)) (h := fun _ u => eg u b') (ss_fn hg b) (fun _ _ => hB _) (sr_row hc hk b') (ss_row b')

lemma ss_D0 : StabAlong (sgFrz c k) (fun m u => sgD0 c (eg u) (eg m)) (sgMst c k) := by
  have hr := sg_reg hc hk (q := fun _ u => c.dact (eg u 2) * eg u 1) (((pw_rowV 2).fn hc.dact).mul (pw_rowV 1))
  have h := stabAlong_smul (c := fun m : Fin k → ℝ => c.dl (eg m 3)) (h := fun _ u => c.dact (eg u 2) * eg u 1)
    ((hc.dl.continuous.comp (continuous_eg 3)).continuousAt) hr (ss_bmul hc hk hc.dact hc.dactB 2 1)
  exact stabAlong_congr h fun m u => by rw [sgD0, mul_comm (c.dact _), mul_assoc]

lemma sp_D0 : PW (stdPi (K 1)) (sgPt c k hk) (atV fun m u => sgD0 c (eg u) (eg m)) := pwb_D0 hc

lemma ss_H1 (h5 : 5 ≤ k) : StabAlong (sgFrz c k) (fun (_ u : Fin k → ℝ) => sgH1 c (eg u)) (sgMst c k) := by
  have hκ : StabAlong (sgFrz c k) (fun (_ u : Fin k → ℝ) => kH1 c (eg u)) (sgMst c k) :=
    stabAlong_congr (ss_bmul hc hk hc.dact hc.dactB 0 4) fun m u => mul_comm _ _
  have hs := sg_sign hc hk (κ := fun _ u => kH1 c (eg u)) ((pw_rowV 4).mul ((pw_rowV 0).fn hc.dact))
    (nullPt_H1 hc hk h5) hκ
  exact stabAlong_congr (stabAlong_sub (ss_row 0) (stabAlong_smulc c.η hs)) fun m u => (sgH1_eq c _).symm

lemma sp_H1 (h5 : 5 ≤ k) : PW (stdPi (K 1)) (sgPt c k hk) (atV fun (_ u : Fin k → ℝ) => sgH1 c (eg u)) :=
  pwb_H1 hc (nullPt_H1 hc hk h5)

lemma ss_V1 (h4 : 4 ≤ k) : StabAlong (sgFrz c k) (fun m u => sgV1 c (eg u) (eg m)) (sgMst c k) := by
  have hκ : StabAlong (sgFrz c k) (fun m u => kV1 c (eg u) (eg m)) (sgMst c k) :=
    stabAlong_smul (c := fun m : Fin k → ℝ => c.dl (eg m 3)) ((hc.dl.continuous.comp (continuous_eg 3)).continuousAt)
      (sr_fn hc hk hc.act 2) (ss_fn hc.act 2)
  have hs := sg_sign hc hk (κ := fun m u => kV1 c (eg u) (eg m)) (((pw_momV 3).fn hc.dl).mul ((pw_rowV 2).fn hc.act))
    (nullPt_V1 hc hk h4) hκ
  exact stabAlong_congr (stabAlong_sub (ss_row 1) (stabAlong_smulc c.η hs)) fun m u => (sgV1_eq c _ _).symm

lemma sp_V1 (h4 : 4 ≤ k) : PW (stdPi (K 1)) (sgPt c k hk) (atV fun m u => sgV1 c (eg u) (eg m)) :=
  pwb_V1 hc (nullPt_V1 hc hk h4)

lemma ss_H2 (h6 : 6 ≤ k) : StabAlong (sgFrz c k) (fun m u => sgH2 c (eg u) (eg m)) (sgMst c k) := by
  have hs := sg_sign hc hk (sp_D0 hc hk) (nullPt_D0 hc hk (by omega)) (ss_D0 hc hk)
  have hr := sg_reg hc hk (q := fun m u => Real.sign (sgD0 c (eg u) (eg m))) (pw_sign (pwb_D0 hc) (nullPt_D0 hc hk (by omega)))
  have h := stabAlong_smul (c := fun m : Fin k → ℝ => c.η * eg m 5)
    (h := fun m u => Real.sign (sgD0 c (eg u) (eg m))) ((continuous_const.mul (continuous_eg 5)).continuousAt)
    hr hs
  exact stabAlong_congr (stabAlong_sub (ss_row 5) h) fun m u => by rw [sgH2, mul_comm (Real.sign _), mul_assoc]

lemma sp_H2 (h6 : 6 ≤ k) : PW (stdPi (K 1)) (sgPt c k hk) (atV fun m u => sgH2 c (eg u) (eg m)) :=
  pwb_H2 hc (nullPt_D0 hc hk (by omega))

/-! ### The inputs and the moments -/

omit hk

/-- **The inputs of the sign program are stable along the frozen arrays.** -/
theorem sg_stabPhi {k : ℕ} (hk : k < K 1) : StabAlong (sgFrz c k) (sgPhi c k) (sgMst c k) := by
  have hk' := hk.le
  unfold sgPhi
  by_cases h2 : k = 2
  · simp only [h2, ite_true]
    subst h2
    exact ss_fn hc.act 0
  by_cases h4 : k = 4
  · simp only [h4, ite_true, show (4 : ℕ) ≠ 2 by norm_num, ite_false]
    subst h4
    exact ss_D0 hc hk'
  by_cases h5 : k = 5
  · simp only [h5, ite_true, show (5 : ℕ) ≠ 2 by norm_num, show (5 : ℕ) ≠ 4 by norm_num, ite_false]
    subst h5
    exact stabAlong_comp hc.act (ss_H1 hc hk' le_rfl)
  simp only [h2, h4, h5, ite_false]
  exact stabAlong_lip (r := fun _ => (1 : ℝ)) (L := 0) fun u v => by simp

/-- **The moments of the sign program have stable averages along the frozen arrays.** -/
theorem sg_avgPsi {b : ℕ} (hb : b ≤ K 1) : AvgStabAlong (sgFrz c b) (sgPsi c b) (sgMst c b) := by
  unfold sgPsi
  by_cases h3 : b = 3
  · simp only [h3, ite_true]
    subst h3
    exact avgStabAlong_mul (ss_row 1) (ss_fn hc.act 2) (sr_row hc hb 1) (sr_fn hc hb hc.act 2)
  by_cases h5 : b = 5
  · simp only [h5, ite_true, show (5 : ℕ) ≠ 3 by norm_num, ite_false]
    subst h5
    have hs := sg_sign hc hb (κ := fun _ u => c.act (eg u 0)) (pwb_x0 hc) (nullPt_U0 hc hb le_rfl)
      (ss_fn hc.act 0)
    have hr := sg_reg hc hb (q := fun _ u => Real.sign (c.act (eg u 0))) (pwb_sx0 hc (nullPt_U0 hc hb le_rfl))
    have hr' := sg_reg hc hb (q := fun _ u => c.act (sgH1 c (eg u))) ((sp_H1 hc hb le_rfl).fn hc.act)
    exact avgStabAlong_mul hs (stabAlong_comp hc.act (ss_H1 hc hb le_rfl)) hr hr'
  by_cases h6 : b = 6
  · simp only [h6, ite_true, show (6 : ℕ) ≠ 3 by norm_num, show (6 : ℕ) ≠ 5 by norm_num, ite_false]
    subst h6
    have hr := sg_reg hc hb (sp_V1 hc hb (by norm_num))
    have hr' := sg_reg hc hb (q := fun m u => c.act (sgH2 c (eg u) (eg m))) ((sp_H2 hc hb le_rfl).fn hc.act)
    exact avgStabAlong_mul (ss_V1 hc hb (by norm_num)) (stabAlong_comp hc.act (ss_H2 hc hb le_rfl)) hr hr'
  simp only [h3, h5, h6, ite_false]
  exact avgStabAlong_const_zero

/-! ### The trained quantities -/

/-- The trained quantity k after t steps as a function of (moments, row) at the horizon. -/
abbrev sgQF (c : Cfg) (q : Fin 5 × ℕ) (m u : Fin (K 1) → ℝ) : ℝ := sgQ c q.1 q.2 (eg u) (eg m)

omit hc in
lemma tr_of {q : Fin 5 × ℕ} {g : (Fin (K 1) → ℝ) → (Fin (K 1) → ℝ) → ℝ}
    (hs : StabAlong (sgFrz c (K 1)) g (sgMst c (K 1))) (hp : PW (stdPi (K 1)) (sgPt c (K 1) le_rfl) (atV g))
    (he : ∀ m u, g m u = sgQF c q m u) :
    StabAlong (sgFrz c (K 1)) (sgQF c q) (sgMst c (K 1)) ∧ PW (stdPi (K 1)) (sgPt c (K 1) le_rfl) (atV (sgQF c q)) :=
  ⟨stabAlong_congr hs he, hp.congr fun _ => he _ _⟩

/-- **The trained quantities after t ≤ 1 steps are stable and piecewise at the horizon limit point.** -/
lemma sg_trained (q : Fin 5 × ℕ) (hq : q.2 ≤ 1) :
    StabAlong (sgFrz c (K 1)) (sgQF c q) (sgMst c (K 1)) ∧ PW (stdPi (K 1)) (sgPt c (K 1) le_rfl) (atV (sgQF c q)) := by
  have hK : K 1 ≤ K 1 := le_rfl
  have h7 : 7 ≤ K 1 := by norm_num [K]
  obtain ⟨k, t⟩ := q
  simp only at hq
  interval_cases t
  · fin_cases k
    · exact tr_of (ss_row 0) (pw_rowV 0) fun m u => by simp [sgQF, sgQ]
    · exact tr_of (ss_fn hc.act 0) (pwb_x0 hc) fun m u => by simp [sgQF, sgQ]
    · exact tr_of (ss_row 2) (pw_rowV 2) fun m u => by simp [sgQF, sgQ]
    · exact tr_of (ss_row 1) (pw_rowV 1) fun m u => by simp [sgQF, sgQ]
    · exact tr_of (ss_D0 hc hK) (sp_D0 hc hK) fun m u => by simp [sgQF, sgQ]
  · fin_cases k
    · exact tr_of (ss_H1 hc hK (by omega)) (sp_H1 hc hK (by omega)) fun m u => by simp [sgQF, sgQ]
    · exact tr_of (stabAlong_comp hc.act (ss_H1 hc hK (by omega))) ((sp_H1 hc hK (by omega)).fn hc.act)
        fun m u => by simp [sgQF, sgQ]
    · exact tr_of (ss_H2 hc hK (by omega)) (sp_H2 hc hK (by omega)) fun m u => by simp [sgQF, sgQ]
    · exact tr_of (ss_V1 hc hK (by omega)) (sp_V1 hc hK (by omega)) fun m u => by simp [sgQF, sgQ]
    · obtain ⟨B, hB⟩ := hc.dactB
      have hr := sg_reg hc hK (q := fun m u => sgV1 c (eg u) (eg m)) (sp_V1 hc hK (by omega))
      have hm := stabAlong_mul_bdd (β := fun m u => c.dact (sgH2 c (eg u) (eg m)))
        (h := fun m u => sgV1 c (eg u) (eg m)) (stabAlong_comp hc.dact (ss_H2 hc hK (by omega))) (fun _ _ => hB _) hr
        (ss_V1 hc hK (by omega))
      have hp := ((sp_H2 hc hK (by omega)).fn hc.dact).mul (sp_V1 hc hK (by omega))
      have hr' := sg_reg hc hK (q := fun m u => c.dact (sgH2 c (eg u) (eg m)) * sgV1 c (eg u) (eg m)) hp
      exact tr_of (stabAlong_smul (c := fun m : Fin (K 1) → ℝ => c.dl (eg m 6))
        (h := fun m u => c.dact (sgH2 c (eg u) (eg m)) * sgV1 c (eg u) (eg m))
        ((hc.dl.continuous.comp (continuous_eg 6)).continuousAt) hr' hm) (((pw_momV 6).fn hc.dl).mul hp)
        fun m u => by
          simp [sgQF, sgQ]
          ring

end TensorEngine.Programs.AdamMlp
