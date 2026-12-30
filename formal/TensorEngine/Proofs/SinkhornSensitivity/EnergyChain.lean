/- Frobenius sensitivity of the executed `Ops.sinkhorn K ε` on logits bounded by H, uniform in K ≥ 1 and n: a JVP,
   the adjoint (VJP) and finite-difference forms share the constant `gain n ε H` = exp(`budget`) exp(2H)² / n. The
   potential increments are summed as a chain (`budget`) and each round decreases the relative-velocity energy.
   `HyperDepth.sinkhorn_stack_response` reads the last round's column mass n/(n+ε) as a depth chain. -/
import TensorEngine.Proofs.SinkhornSensitivity.Contraction
import TensorEngine.Proofs.SinkhornSensitivity.Uniform
import TensorEngine.Proofs.HyperFeedback.Sinkhorn
import TensorEngine.Proofs.HyperDepth.StackSup

open Finset

namespace TensorEngine.SinkhornSensitivity

noncomputable section

variable {n : ℕ} {ε H : ℝ}

abbrev Grid (n : ℕ) := Fin n → Fin n → ℝ

def massSq (W : Grid n) := ∑ i, ∑ j, W i j ^ 2
def dotGrid (U V : Grid n) := ∑ i, ∑ j, U i j * V i j
def budget (ε H : ℝ) : ℝ :=
  if ε = 0 then sinkTau H * (2*H) / (1 - sinkTau H)
  else if ε < 1 then (1 + sinkQ ε H) * sinkD ε H / sinkGap ε H else 0
def gain (n : ℕ) (ε H : ℝ) := Real.exp (budget ε H) * (sinkR H ^ 2 / n)

private lemma mass_nonneg (W : Grid n) : 0 ≤ massSq W :=
  sum_nonneg fun _ _ => sum_nonneg fun _ _ => sq_nonneg _

private lemma chain_cost {q C : ℝ} (hq : 0 ≤ q) (hq1 : q < 1)
    (hC : 0 ≤ C) (N : ℕ) :
    ∑ k ∈ range N, C * q^k ≤ C / (1-q) := by
  let e := fun t => ∑ k ∈ range t, C * q^k
  have hs (t : ℕ) : e (t+1) ≤ q * e t + C := by
    dsimp only [e]
    rw [sum_range_succ', mul_sum, pow_zero, mul_one]
    refine add_le_add (sum_le_sum fun k _ => le_of_eq ?_) le_rfl
    rw [pow_succ]
    ring
  exact (Chain.chain_bound (ρ := fun _ => q) (a := fun _ => C)
    (e := e) (fun _ => hq) (by simpa [e] using hC) (T := N) fun t _ => hs t).trans
      (Chain.contractive (r := q) (fun _ => ⟨hq,le_rfl⟩) hq1 (fun _ => ⟨hC,le_rfl⟩))

private lemma zero_sweep (hn : 1 ≤ n) (Z : Grid n)
    (hz : ∀ i j, |Z i j| ≤ H) (u v : State n) (d : ℝ)
    (hy : ∀ j l, |(u.2 j - v.2 j) - (u.2 l - v.2 l)| ≤ d) :
    OscLe (sweep 0 (logInput 0 Z) u - sweep 0 (logInput 0 Z) v) (sinkTau H * d) := by
  have : Nonempty (Fin n) := ⟨⟨0,hn⟩⟩
  let B := logInput 0 Z
  let x := fun (s : ℝ) i => v.1 i + s * (u.1 i - v.1 i)
  let y := fun (s : ℝ) j => v.2 j + s * (u.2 j - v.2 j)
  let w := fun j => u.2 j - v.2 j
  let X := fun s => scaled B (x s,y s)
  let Y := fun s => scaled B (rowPot 0 B (x s) (y s), y s)
  let P := fun s i j => X s i j / ∑ l, X s i l
  let Q := fun s j i => Y s i j / ∑ l, Y s l j
  let F := fun (r : Fin n ⊕ Fin n) s =>
    Sum.elim (sweep 0 B (x s,y s)).1 (sweep 0 B (x s,y s)).2 r
  let D := fun (r : Fin n ⊕ Fin n) s =>
    Sum.elim (Chain.act (P s) w) (Chain.act (Q s) (Chain.act (P s) w)) r
  have hd : ∀ r s, s ∈ Set.Icc (0:ℝ) 1 → HasDerivAt (F r) (D r s) s := by
    intro r s _
    have h := sweep_state_osc 0 le_rfl s B x y
      (fun i => u.1 i - v.1 i) w
      (fun i => by
        convert (hasDerivAt_const s (v.1 i)).add
          ((hasDerivAt_id s).mul_const (u.1 i - v.1 i)) using 1
        · funext a
          rfl
        · simp)
      (fun j => by
        convert (hasDerivAt_const s (v.2 j)).add
          ((hasDerivAt_id s).mul_const (u.2 j - v.2 j)) using 1
        · funext a
          rfl
        · simp [w])
    cases r with
    | inl i => simpa [F,D,Chain.act,P,X] using h.1 i
    | inr j => simpa [F,D,Chain.act,P,Q,X,Y] using h.2 j
  have hH : 0 ≤ H := (abs_nonneg _).trans (hz ⟨0,hn⟩ ⟨0,hn⟩)
  have hb : ∀ s ∈ Set.Icc (0:ℝ) 1, ∀ r r', |D r s - D r' s| ≤ sinkTau H * d := by
    intro s _
    have hp (i) : 0 < ∑ j, X s i j :=
      sum_pos (fun _ _ => Real.exp_pos _) univ_nonempty
    have hq (j) : 0 < ∑ i, Y s i j :=
      sum_pos (fun _ _ => Real.exp_pos _) univ_nonempty
    have hP : (∀ i j, 0 ≤ P s i j) ∧ (∀ i, ∑ j, P s i j = 1) := by
      refine ⟨fun i j => div_nonneg (Real.exp_pos _).le (hp i).le, ?_⟩
      intro i
      dsimp only [P]
      rw [← sum_div, div_self (hp i).ne']
    have hQ : (∀ j i, 0 ≤ Q s j i) ∧ (∀ j, ∑ i, Q s j i = 1) := by
      refine ⟨fun j i => div_nonneg (Real.exp_pos _).le (hq j).le, ?_⟩
      intro j
      dsimp only [Q]
      rw [← sum_div, div_self (hq j).ne']
    have hv : OscLe (w,w) d := by
      intro i j
      cases i <;> cases j <;> exact hy _ _
    have h := block_jacobian_osc (sinkTau H) 0 d (P s) (Q s) (fun _ => 0)
      (fun _ => 0) w w (sinkTau_bounds hH).2.1.le le_rfl zero_le_one hP.1 hP.2
      (state_row_tv 0 H Z hn le_rfl hz (x s,y s)) hQ.1 hQ.2
      (fun _ => ⟨le_rfl,le_rfl⟩) (fun _ => ⟨le_rfl,le_rfl⟩) hv
    simpa [OscLe,D,Chain.act] using h
  apply (oscLe_of_pairs _ _ _).mp
  intro i j
  have hx1 : x 1 = u.1 := by
    funext k
    dsimp only [x]
    ring
  have hy1 : y 1 = u.2 := by
    funext k
    dsimp only [y]
    ring
  have hx0 : x 0 = v.1 := by
    funext k
    simp [x]
  have hy0 : y 0 = v.2 := by
    funext k
    simp [y]
  simpa only [F,hx1,hy1,hx0,hy0,Prod.mk.eta,B] using
    pair_mvt F D _ hd hb i j

private lemma zero_increments (hn : 1 ≤ n) (Z : Grid n)
    (hz : ∀ i j, |Z i j| ≤ H) :
    ∀ k, OscLe (pot 0 (logInput 0 Z) (k+1) - pot 0 (logInput 0 Z) k)
      ((sinkTau H * (2*H)) * sinkTau H ^ k) := by
  let B := logInput 0 Z
  let z := initPot 0 B
  let S := fun j => ∑ i, Real.exp (B i j)
  have hexp (i j) : Real.exp (B i j) = Ops.sinkhornSoftmax 0 Z i j :=
    Real.exp_log (sinkhornSoftmax_pos 0 le_rfl Z i j)
  have h0 : sweep 0 B (0,0) = z := by
    have hr : rowPot 0 B 0 0 = 0 := by
      funext i
      simp only [rowPot,Pi.zero_apply,add_zero,zero_mul,hexp,sinkhornSoftmax_row_sum]
      simp
    rw [sweep,hr]
    refine Prod.ext rfl ?_
    funext j
    simp [z,initPot,colPot]
  have hr (j l) : Real.log (S j) ≤ 2 * H + Real.log (S l) := by
    have hp (k) : 0 < S k :=
      sum_pos (fun _ _ => Real.exp_pos _) ⟨k,mem_univ _⟩
    have h : S j ≤ Real.exp (2*H) * S l := by
      dsimp only [S]
      rw [mul_sum]
      exact sum_le_sum fun i _ => by
        rw [hexp,hexp]
        exact sinkhornSoftmax_row_ratio 0 H Z le_rfl hz i l j
    simpa only [Real.log_mul (Real.exp_ne_zero _) (hp l).ne',Real.log_exp]
      using Real.log_le_log (hp j) h
  intro k
  induction k with
  | zero =>
    have h := zero_sweep hn Z hz z (0,0) (2*H) (by
      intro j l
      change |(z.2 j - (0 : Fin n → ℝ) j) - (z.2 l - (0 : Fin n → ℝ) l)| ≤ _
      simp only [z,initPot,Pi.zero_apply,sub_zero,add_zero]
      rw [abs_le]
      have h1 := hr j l
      have h2 := hr l j
      dsimp only [S] at h1 h2
      constructor <;> linarith)
    change OscLe (sweep 0 B z - sweep 0 B (0,0)) _ at h
    rw [h0] at h
    simpa [pot,z,B] using h
  | succ k ih =>
    have h := zero_sweep hn Z hz (pot 0 B (k+1)) (pot 0 B k)
      ((sinkTau H * (2*H)) * sinkTau H ^ k)
      (fun j l => ih (Sum.inr j) (Sum.inr l))
    simpa [pot,B,Function.iterate_succ_apply',pow_succ,mul_assoc,mul_left_comm,
      mul_comm] using h

private lemma budget_of_increments {Z : Grid n} {q C : ℝ}
    (he : 0 ≤ ε) (hq : 0 ≤ q ∧ q < 1) (hC : 0 ≤ C)
    (hc : ∀ k, OscLe (pot ε (logInput ε Z) (k+1) - pot ε (logInput ε Z) k)
      (C * q^k)) (hb : C / (1-q) = budget ε H) :
    ∃ d : ℕ → ℝ, (∀ K, ∑ k ∈ range K, d k ≤ budget ε H) ∧
      ∀ k i j, Ops.sinkhorn (k+1+1) ε Z i j ≤
        Real.exp (d k) * Ops.sinkhorn (k+1) ε Z i j := by
  refine ⟨fun k => C * q^k, fun K => (chain_cost hq.1 hq.2 hC K).trans_eq hb, ?_⟩
  intro k i j
  rw [sinkhorn_eq_scaled (k+1) ε he, sinkhorn_eq_scaled k ε he]
  simp only [scaled, ← Real.exp_add, Real.exp_le_exp]
  have h := (le_abs_self _).trans (hc k (Sum.inr j) (Sum.inl i))
  simp only [Sum.elim_inl, Sum.elim_inr, Prod.snd_sub, Prod.fst_sub,
    Pi.sub_apply] at h
  linarith

private lemma round_cost (hn : 1 ≤ n) (he : 0 ≤ ε) (Z : Grid n)
    (hz : ∀ i j, |Z i j| ≤ H) :
    ∃ d : ℕ → ℝ, (∀ K, ∑ k ∈ range K, d k ≤ budget ε H) ∧
      ∀ k i j, Ops.sinkhorn (k+1+1) ε Z i j ≤
        Real.exp (d k) * Ops.sinkhorn (k+1) ε Z i j := by
  have hH : 0 ≤ H := (abs_nonneg _).trans (hz ⟨0,hn⟩ ⟨0,hn⟩)
  rcases he.eq_or_lt with h0 | he0
  · subst ε
    have hτ := sinkTau_bounds hH
    exact budget_of_increments (Z := Z) (H := H) (ε := 0)
      (q := sinkTau H) (C := sinkTau H * (2*H)) le_rfl ⟨hτ.1,hτ.2.1⟩
      (mul_nonneg hτ.1 (by positivity)) (zero_increments hn Z hz) (by simp [budget])
  by_cases he1 : ε < 1
  · have hq := sinkQ_general he0 he1 hH
    obtain ⟨w,a,b,hab,ha,hb,hw,hfix,hrow,hinit,hpots,_,hm⟩ :=
      executed_interval hn ε H Z he0 he1 hz
    have hstar : InInterval w a b w := by
      constructor <;> intro i <;> constructor <;> linarith
    have hcon := (pot_contract hn ε H Z he0 he1 hz w a b hw hfix
      (Prod.ext hrow rfl) hinit hstar hpots
      (fun u hu => ⟨(hm u hu).1, (hm u hu).2.1⟩)).2
    have hD : 0 ≤ sinkD ε H := (sub_nonneg.mpr hab).trans hw
    exact budget_of_increments (Z := Z) (H := H) (C := (1+sinkQ ε H)*sinkD ε H) he hq
      (mul_nonneg (by linarith [hq.1]) hD) hcon
      (by simp only [budget, ite_eq_right he0.ne', ite_eq_left he1, sinkQ, sub_sub_cancel])
  · refine ⟨fun _ => 0, by simp [budget, he0.ne', he1], ?_⟩
    intro k i j
    let X := Ops.sinkhorn (k+1) ε Z
    have hp : ∀ i j, 0 < X i j := (sinkhorn_exec_defect ε he (k+1) Z).1
    have hr := rows_step ε he X hp
    have hs : Ops.sinkhorn (k+1+1) ε Z =
        Ops.sinkhornCols ε (Ops.sinkhornRows ε X) := by
      simp only [X, Ops.sinkhorn, Nat.add_sub_cancel, sinkhornRounds_succ_last]
    rw [hs, Real.exp_zero, one_mul, Ops.sinkhornCols_apply]
    apply le_trans (div_le_self (hr.1 i j).le
      ((le_of_not_gt he1).trans (le_add_of_nonneg_left
        (sum_nonneg fun a _ => (hr.1 a j).le))))
    rw [Ops.sinkhornRows_apply]
    exact div_le_self (hp i j).le ((le_of_not_gt he1).trans
      (le_add_of_nonneg_left (sum_nonneg fun b _ => (hp i b).le)))

/-- Positive entries at most U, with relative velocity W of energy ∑ F W² at most U L. -/
private def Controlled (F : ℝ → Grid n) (t U L : ℝ) : Prop :=
  (∀ i j, 0 < F t i j) ∧ (∀ i j, F t i j ≤ U) ∧
    ∃ W : Grid n, (∀ i j, HasDerivAt (fun s => F s i j) (F t i j * W i j) t) ∧
      ∑ i, ∑ j, F t i j * W i j ^ 2 ≤ U * L

variable {F G : ℝ → Grid n} {t U L r : ℝ}

private lemma increase (h : Controlled F t U L) (hL : 0 ≤ L) (hr : U ≤ r) :
    Controlled F t r L := by
  obtain ⟨hp,hu,W,hd,he⟩ := h
  exact ⟨hp,fun i j => (hu i j).trans hr,W,hd,
    he.trans (mul_le_mul_of_nonneg_right hr hL)⟩

private lemma transfer (h : Controlled F t U L) (hr : 0 ≤ r)
    (hs : ∀ i j, G t i j ≤ r * F t i j)
    (step : ∀ W : Grid n,
      (∀ i j, HasDerivAt (fun s => F s i j) (F t i j * W i j) t) →
      ∃ V : Grid n, (∀ i j, 0 < G t i j ∧
          HasDerivAt (fun s => G s i j) (G t i j * V i j) t) ∧
        ∑ i, ∑ j, F t i j * V i j ^ 2 ≤ ∑ i, ∑ j, F t i j * W i j ^ 2) :
    Controlled G t (r*U) L := by
  obtain ⟨_,hu,W,hd,he⟩ := h
  obtain ⟨V,hv,hdec⟩ := step W hd
  refine ⟨fun i j => (hv i j).1,fun i j => (hs i j).trans
    (mul_le_mul_of_nonneg_left (hu i j) hr),V,fun i j => (hv i j).2,?_⟩
  rw [mul_assoc]
  apply le_trans _ (mul_le_mul_of_nonneg_left (hdec.trans he) hr)
  simp only [Finset.mul_sum]
  refine sum_le_sum fun i _ => sum_le_sum fun j _ => ?_
  rw [← mul_assoc]
  exact mul_le_mul_of_nonneg_right (hs i j) (sq_nonneg _)

private lemma rows_control (h : Controlled F t U L) (he : 0 ≤ ε)
    (hr : 0 ≤ r) (hs : ∀ i j, Ops.sinkhornRows ε (F t) i j ≤ r * F t i j) :
    Controlled (fun s => Ops.sinkhornRows ε (F s)) t (r*U) L := by
  refine transfer (G := fun s => Ops.sinkhornRows ε (F s)) h hr hs fun W hd => ?_
  exact ⟨fun i j => W i j - (∑ b, F t i b * W i b) / ((∑ b, F t i b) + ε),
    (sinkhorn_eps_step_hasDerivAt ε t he F W h.1 hd).1,
    (sinkhorn_step_weighted_contraction ε he (F t) W fun i j => (h.1 i j).le).1⟩

private lemma cols_control (h : Controlled F t U L) (he : 0 ≤ ε)
    (hr : 0 ≤ r) (hs : ∀ i j, Ops.sinkhornCols ε (F t) i j ≤ r * F t i j) :
    Controlled (fun s => Ops.sinkhornCols ε (F s)) t (r*U) L := by
  refine transfer (G := fun s => Ops.sinkhornCols ε (F s)) h hr hs fun W hd => ?_
  exact ⟨fun i j => W i j - (∑ a, F t a j * W a j) / ((∑ a, F t a j) + ε),
    (sinkhorn_eps_step_hasDerivAt ε t he F W h.1 hd).2,
    (sinkhorn_step_weighted_contraction ε he (F t) W fun i j => (h.1 i j).le).2⟩

private lemma round_control [Nonempty (Fin n)] (h : Controlled F t U L)
    (he : 0 ≤ ε) (hL : 0 ≤ L)
    (hs : ∀ i j, Ops.sinkhornCols ε (Ops.sinkhornRows ε (F t)) i j ≤ r * F t i j) :
    Controlled (fun s => Ops.sinkhornCols ε (Ops.sinkhornRows ε (F s))) t (r*U) L := by
  let X := F t
  let Y := Ops.sinkhornRows ε X
  let a := fun i => 1 / ((∑ j, X i j) + ε)
  let b := fun j => 1 / ((∑ i, Y i j) + ε)
  obtain ⟨i,hi⟩ := Finite.exists_max a
  obtain ⟨j,hj⟩ := Finite.exists_max b
  have hp : ∀ i j, 0 < X i j := h.1
  have hy : ∀ i j, 0 < Y i j := (rows_step ε he X hp).1
  have ha : 0 ≤ a i := div_nonneg zero_le_one
    (add_nonneg (sum_nonneg fun l _ => (hp i l).le) he)
  have hb : 0 ≤ b j := div_nonneg zero_le_one
    (add_nonneg (sum_nonneg fun l _ => (hy l j).le) he)
  have hx (k l) : Y k l = a k * X k l := by
    simp only [Y, Ops.sinkhornRows_apply, a, div_eq_mul_inv]
    ring
  have hz (k l) : Ops.sinkhornCols ε Y k l = b l * Y k l := by
    rw [Ops.sinkhornCols_apply]
    dsimp only [b]
    ring
  have hh := rows_control h he ha (fun k l =>
    (hx k l).le.trans (mul_le_mul_of_nonneg_right (hi k) (hp k l).le))
  have hg := cols_control hh he hb (fun k l =>
    (hz k l).le.trans (mul_le_mul_of_nonneg_right (hj l) (hy k l).le))
  have hab : b j * a i ≤ r := by
    apply le_of_mul_le_mul_right _ (hp i j)
    rw [mul_assoc, ← hx, ← hz]
    exact hs i j
  apply increase hg hL
  rw [← mul_assoc]
  exact mul_le_mul_of_nonneg_right hab ((hp i j).le.trans (h.2.1 i j))

private lemma initial_control (hn : 1 ≤ n) (he : 0 ≤ ε)
    (hz : ∀ i j, |F t i j| ≤ H) (E : Grid n)
    (hd : ∀ i j, HasDerivAt (fun s => F s i j) (E i j) t) :
    Controlled (fun s => Ops.sinkhorn 1 ε (F s)) t (sinkR H ^ 2 / n) (massSq E) := by
  let P : Grid n := fun i => Ops.softmaxRow (F t i)
  let A := fun s => Ops.sinkhornSoftmax ε (F s)
  let R := sinkR H
  let m := 1 + (n : ℝ) * ε
  have hm : 0 < m := by
    dsimp [m]
    positivity
  have hR : 0 < R := Real.exp_pos _
  have hn' : 0 < (n : ℝ) := by exact_mod_cast hn
  have hp (i j) : 0 < P i j := by
    simpa only [Ops.sinkhornSoftmax,add_zero] using
      sinkhornSoftmax_pos 0 le_rfl (F t) i j
  have hp1 (i) : ∑ j, P i j = 1 := by
    simpa [P, Ops.sinkhornSoftmax] using sinkhornSoftmax_row_sum 0 (F t) i
  have ha (i j) : 0 < A t i j := sinkhornSoftmax_pos ε he (F t) i j
  have hpa (i j) : P i j ≤ A t i j := le_add_of_nonneg_right he
  have hu (i j) : A t i j ≤ R*m/n := by
    have hsum : ∑ _ : Fin n, A t i j ≤ ∑ k, R * A t i k :=
      sum_le_sum fun k _ => sinkhornSoftmax_row_ratio ε H (F t) he hz i k j
    rw [← mul_sum] at hsum
    rw [le_div_iff₀ hn',mul_comm]
    simpa only [A, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul,
      sinkhornSoftmax_row_sum,m] using hsum
  let W := fun i j => E i j - ∑ l, P i l * E i l
  have hdp (i j) :
      HasDerivAt (fun s => Ops.softmaxRow (F s i) j) (P i j * W i j) t := by
    have h := sinkhorn_step_derivative_identity_holds.1 n 0 t
      (fun s l => Real.exp (F s i l)) (E i) j le_rfl (fun l => Real.exp_pos _)
      (fun l => (hd i l).exp)
    simpa only [P,W,HyperFeedback.softmaxRow_eq_exp_div,add_zero,
      div_mul_eq_mul_div,← sum_div] using h
  have hdec : ∑ i, ∑ j, P i j * W i j ^ 2 ≤ ∑ i, ∑ j, P i j * E i j ^ 2 := by
    simpa only [W,hp1,add_zero,div_one] using
      (sinkhorn_step_weighted_contraction 0 le_rfl P E fun i j => (hp i j).le).1
  let V := fun i j => P i j * W i j / A t i j
  have hc : Controlled A t (R*m/n) (massSq E) := by
    refine ⟨ha,hu,V,?_,?_⟩
    · intro i j
      rw [show A t i j * V i j = P i j * W i j by
        dsimp only [V]
        field_simp [(ha i j).ne']]
      exact (hdp i j).add_const ε
    · apply le_trans _ (hdec.trans (show (∑ i, ∑ j, P i j * E i j ^ 2) ≤
          R*m/n * massSq E from by
        simp only [massSq,mul_sum]
        exact sum_le_sum fun i _ => sum_le_sum fun j _ =>
          mul_le_mul_of_nonneg_right ((hpa i j).trans (hu i j)) (sq_nonneg _)))
      refine sum_le_sum fun i _ => sum_le_sum fun j _ => ?_
      calc
        A t i j * V i j ^ 2 = P i j * W i j ^ 2 * (P i j / A t i j) := by
          dsimp only [V]
          field_simp [(ha i j).ne']
        _ ≤ _ := mul_le_of_le_one_right (mul_nonneg (hp i j).le (sq_nonneg _))
          ((div_le_one (ha i j)).mpr (hpa i j))
  have hcol (i j) : Ops.sinkhornCols ε (A t) i j ≤ R/m * A t i j := by
    rw [Ops.sinkhornCols_apply]
    have hl : m/R ≤ (∑ k, A t k j) + ε :=
      (softmax_col_floor hn ε H (F t) he hz j).trans (le_add_of_nonneg_right he)
    apply le_trans (div_le_div_of_nonneg_left (ha i j).le (div_pos hm hR) hl)
    exact le_of_eq (by field_simp)
  have h := cols_control hc he (div_nonneg hR.le hm.le) hcol
  rw [show R/m*(R*m/n) = R^2/n by field_simp] at h
  exact h

/-- Frobenius sensitivity at any point of a differentiable logit curve. -/
theorem sinkhorn_chain_jvp (hn : 1 ≤ n) (he : 0 ≤ ε) (K : ℕ) (hK : 1 ≤ K)
    (hz : ∀ i j, |F t i j| ≤ H) (E : Grid n)
    (hd : ∀ i j, HasDerivAt (fun s => F s i j) (E i j) t) :
    ∃ J : Grid n, (∀ i j, HasDerivAt
      (fun s => Ops.sinkhorn K ε (F s) i j) (J i j) t) ∧
      massSq J ≤ gain n ε H ^ 2 * massSq E := by
  have : Nonempty (Fin n) := ⟨⟨0,hn⟩⟩
  obtain ⟨d,hB,hstep⟩ := round_cost hn he (F t) hz
  let M := fun (k : ℕ) (s : ℝ) => Ops.sinkhorn (k+1) ε (F s)
  let U := fun k => Real.exp (∑ j ∈ range k, d j) * (sinkR H^2/n)
  have hc : ∀ k, Controlled (M k) t (U k) (massSq E) := by
    intro k
    induction k with
    | zero =>
      simpa only [M,U,sum_range_zero,Real.exp_zero,one_mul,Nat.zero_add] using
        initial_control hn he hz E hd
    | succ k ih =>
      have heq (s : ℝ) : M (k+1) s =
          Ops.sinkhornCols ε (Ops.sinkhornRows ε (M k s)) := by
        simp only [M,Ops.sinkhorn,Nat.add_sub_cancel,sinkhornRounds_succ_last]
      have hsc (i j) := hstep k i j
      change ∀ i j, M (k+1) t i j ≤ Real.exp (d k) * M k t i j at hsc
      simp only [heq] at hsc
      have h := round_control ih he (mass_nonneg E) hsc
      rw [funext heq,
        show U (k+1) = Real.exp (d k) * U k by
          dsimp only [U]
          rw [sum_range_succ,Real.exp_add]
          ring]
      exact h
  let k := K - 1
  have hu : U k ≤ gain n ε H :=
    mul_le_mul_of_nonneg_right (Real.exp_le_exp.mpr (hB k)) (by positivity)
  obtain ⟨hp,hmax,W,hW,hE⟩ := increase (hc k) (mass_nonneg E) hu
  refine ⟨fun i j => M k t i j * W i j,?_,?_⟩
  · have hK' : k+1 = K := by omega
    simpa only [M,hK'] using hW
  · have hg : 0 ≤ gain n ε H := by
      unfold gain
      positivity
    rw [pow_two, mul_assoc]
    apply le_trans _ (mul_le_mul_of_nonneg_left hE hg)
    simp only [massSq, mul_sum]
    refine sum_le_sum fun i _ => sum_le_sum fun j _ => ?_
    rw [mul_pow,pow_two (M k t i j), ← mul_assoc]
    exact mul_le_mul_of_nonneg_right
      (mul_le_mul_of_nonneg_right (hmax i j) (hp i j).le) (sq_nonneg _)

private lemma pair_deriv {J : Grid n} (G : Grid n)
    (h : ∀ i j, HasDerivAt (fun s => F s i j) (J i j) t) :
    HasDerivAt (fun s => dotGrid G (F s)) (dotGrid G J) t :=
  HasDerivAt.fun_sum (u := univ) fun i _ =>
    HasDerivAt.fun_sum (u := univ) fun j _ => (h i j).const_mul (G i j)

private lemma dot_cs (V W : Grid n) : dotGrid V W ^ 2 ≤ massSq V * massSq W := by
  simpa only [dotGrid, massSq, Fintype.sum_prod_type] using
    sum_mul_sq_le_sq_mul_sq univ (fun p : Fin n × Fin n => V p.1 p.2)
      (fun p => W p.1 p.2)

private lemma cancel_sq {a b : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) (h : a^2 ≤ a*b) :
    a ≤ b := by
  rcases ha.eq_or_lt with h0 | hp
  · exact h0.ge.trans hb
  · exact le_of_mul_le_mul_left (by simpa only [pow_two] using h) hp

private lemma line_deriv (Z E : Grid n) (s : ℝ) (i j : Fin n) :
    HasDerivAt (fun u => Z i j + u * E i j) (E i j) s := by
  convert (hasDerivAt_const s (Z i j)).add
    ((hasDerivAt_id s).mul_const (E i j)) using 1
  · funext u
    rfl
  · simp

/-- The standard adjoint specification is enough. No norm bound on Y is assumed. -/
theorem sinkhorn_chain_vjp (hn : 1 ≤ n) (he : 0 ≤ ε) (K : ℕ) (hK : 1 ≤ K)
    (Z G Y : Grid n) (hz : ∀ i j, |Z i j| ≤ H)
    (hadj : ∀ E : Grid n, HasDerivAt (fun s => dotGrid G
      (Ops.sinkhorn K ε (fun i j => Z i j + s * E i j))) (dotGrid Y E) 0) :
    massSq Y ≤ gain n ε H ^ 2 * massSq G := by
  obtain ⟨J,hJ,hb⟩ := sinkhorn_chain_jvp
    (F := fun s i j => Z i j + s * Y i j) (t := 0) (H := H)
    hn he K hK (by simpa using hz) Y (line_deriv Z Y 0)
  have heq : massSq Y = dotGrid G J := by
    simpa only [dotGrid, massSq, pow_two] using (hadj Y).unique (pair_deriv
      (F := fun s => Ops.sinkhorn K ε (fun i j => Z i j + s * Y i j)) G hJ)
  apply cancel_sq (mass_nonneg _) (mul_nonneg (sq_nonneg _) (mass_nonneg _))
  calc
    massSq Y ^ 2 = dotGrid G J ^ 2 := congrArg (fun x : ℝ => x^2) heq
    _ ≤ massSq G * massSq J := dot_cs G J
    _ ≤ massSq G * (gain n ε H ^ 2 * massSq Y) :=
      mul_le_mul_of_nonneg_left hb (mass_nonneg G)
    _ = _ := by ring

/-- Finite changes between two bounded logits, with exactly the JVP constant. -/
theorem sinkhorn_chain_delta (hn : 1 ≤ n) (he : 0 ≤ ε) (K : ℕ) (hK : 1 ≤ K)
    (Z Z' : Grid n) (hz : ∀ i j, |Z i j| ≤ H) (hz' : ∀ i j, |Z' i j| ≤ H) :
    massSq (Ops.sinkhorn K ε Z' - Ops.sinkhorn K ε Z) ≤
      gain n ε H ^ 2 * massSq (Z' - Z) := by
  let E := Z' - Z
  let V := Ops.sinkhorn K ε Z' - Ops.sinkhorn K ε Z
  let L : ℝ → Grid n := fun s i j => Z i j + s * E i j
  let f := fun s => dotGrid V (Ops.sinkhorn K ε (L s))
  have hl (s : ℝ) (hs : s ∈ Set.Icc (0 : ℝ) 1) (i j) : |L s i j| ≤ H := by
    simp only [L,E,Pi.sub_apply]
    rw [abs_le]
    have h1 := abs_le.mp (hz i j)
    have h2 := abs_le.mp (hz' i j)
    constructor <;> nlinarith [hs.1, hs.2,
      mul_le_mul_of_nonneg_left h1.1 (sub_nonneg.mpr hs.2),
      mul_le_mul_of_nonneg_left h1.2 (sub_nonneg.mpr hs.2),
      mul_le_mul_of_nonneg_left h2.1 hs.1, mul_le_mul_of_nonneg_left h2.2 hs.1]
  have hd (s : ℝ) (hs : s ∈ Set.Icc (0 : ℝ) 1) :
      HasDerivAt f (deriv f s) s ∧
      (deriv f s)^2 ≤ massSq V * (gain n ε H ^ 2 * massSq E) := by
    obtain ⟨J,hJ,hb⟩ := sinkhorn_chain_jvp (F := L) (t := s)
      hn he K hK (hl s hs) E (line_deriv Z E s)
    have h : HasDerivAt f (dotGrid V J) s :=
      pair_deriv (F := fun u => Ops.sinkhorn K ε (L u)) V hJ
    rw [h.deriv]
    exact ⟨h, (dot_cs V J).trans (mul_le_mul_of_nonneg_left hb (mass_nonneg V))⟩
  obtain ⟨s,hs,hm⟩ := exists_hasDerivAt_eq_slope f (deriv f) zero_lt_one
    (fun u hu => (hd u hu).1.continuousAt.continuousWithinAt)
    (fun u hu => (hd u (Set.Ioo_subset_Icc_self hu)).1)
  have hid : deriv f s = massSq V := by
    have h0 : L 0 = Z := by
      funext i j
      simp [L]
    have h1 : L 1 = Z' := by
      funext i j
      simp only [L,E,Pi.sub_apply,one_mul]
      ring
    have h : deriv f s = f 1 - f 0 := by simpa using hm
    rw [h]
    simp only [f,h1,h0,dotGrid,← sum_sub_distrib,← mul_sub,massSq,pow_two,V,Pi.sub_apply]
  have h := (hd s (Set.Ioo_subset_Icc_self hs)).2
  rw [hid] at h
  exact cancel_sq (mass_nonneg V) (mul_nonneg (sq_nonneg _) (mass_nonneg E)) h

end

end TensorEngine.SinkhornSensitivity

namespace TensorEngine.HyperDepth

/-- Leak-controlled response with independently varying sweep counts and regularizers. -/
theorem sinkhorn_stack_response {n d : ℕ} (σ : ℝ) (ε : ℕ → ℝ) (K : ℕ → ℕ)
    (he : ∀ l, 0 < ε l) (hK : ∀ l, 2 ≤ K l)
    (Z : ℕ → Fin n → Fin n → ℝ) (X : ℕ → Fin n → Fin d → ℝ)
    (c : ℕ → Fin n → ℝ) (b : ℕ → Fin d → ℝ)
    (hx : ∀ l, X (l+1) = Ops.hyperUpdate σ (X l) (Ops.sinkhorn (K l) (ε l) (Z l))
      (c l) (b l)) (T : ℕ) :
    ‖X T‖ ≤ Chain.response (fun l => (n:ℝ)/(n+ε l))
      (fun t => if t = 0 then ‖X 0‖ else
        ‖fun k r => σ * (c (t-1) k * b (t-1) r)‖) T := by
  refine Chain.chain_bound (e := fun l => ‖X l‖)
    (ρ := fun l => (n:ℝ)/(n+ε l))
    (a := fun t => if t = 0 then ‖X 0‖ else
      ‖fun k r => σ * (c (t-1) k * b (t-1) r)‖)
    (fun l => div_nonneg (by positivity) (add_nonneg (by positivity) (he l).le))
    (by simp) (T := T) ?_
  intro l _
  have h := hyperUpdate_sup_le σ ((n:ℝ)/(n+ε l))
    (div_nonneg (by positivity) (add_nonneg (by positivity) (he l).le))
    (X l) (Ops.sinkhorn (K l) (ε l) (Z l)) (c l) (b l)
    (fun i j => ((sinkhorn_exec_defect _ (he l).le _ (Z l)).1 i j).le)
    (fun j => sinkhorn_column_sum_le (Fin.pos j) (he l) (hK l) (Z l) j)
  rw [hx]
  simpa only [Nat.add_one_ne_zero, ite_false, Nat.add_sub_cancel] using h

end TensorEngine.HyperDepth
