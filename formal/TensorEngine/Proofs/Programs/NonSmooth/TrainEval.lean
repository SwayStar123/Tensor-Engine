/- The piecewise expressions of the relu T-step program evaluate to round 2's row functions (`pwFun tPhiE =
   tPhi Ops.relu heav`, `pwFun tPsiE = tPsi Ops.relu heav`), are well formed when ℓ' is Lipschitz, and their kinks
   are exactly relu'(h1_s) and relu'(h2_r) (`noKink_*`). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.General.X.MlpT
import TensorEngine.Proofs.Programs.NonSmooth.MlpInitThm
import TensorEngine.Proofs.Programs.NonSmooth.TrainDefs

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.GenX.NonSmooth

open Limits (PseudoLipschitz)

/-! ### Evaluation -/

section Eval

variable {d : ℕ} (x : Fin d → ℝ)

lemma eval_sub2E (e1 e2 : PExpr d) : (sub2E e1 e2).eval x = e1.eval x - e2.eval x := by
  simp [sub2E, PExpr.eval]

lemma eval_mul2E (e1 e2 : PExpr d) : (mul2E e1 e2).eval x = e1.eval x * e2.eval x := by
  simp [mul2E, PExpr.eval]

lemma eval_smulE (c : ℝ) (e : PExpr d) : (smulE c e).eval x = c * e.eval x := by
  simp [smulE, PExpr.eval]

lemma eval_sumE {n : ℕ} (f : Fin n → PExpr d) : (sumE f).eval x = ∑ i, (f i).eval x := by
  simp [sumE, PExpr.eval]

lemma eval_fnE (g : ℝ → ℝ) (e : PExpr d) : (fnE g e).eval x = g (e.eval x) := by
  simp [fnE, PExpr.eval]

lemma eval_step (e : PExpr d) : (PExpr.step e).eval x = heav (e.eval x) := rfl

end Eval

/-- relu' = 1[· > 0] is the expression step(var 0). -/
lemma eval_step_var {f : ℝ → ℝ} (hf : f = heav) (x : ℝ) : (PExpr.step (.var 0) : PExpr 1).eval ![x] = f x := by
  rw [hf]
  rfl

lemma eval_rowE_eg {a : ℕ} (c : ℕ) (m u : Fin a → ℝ) : (rowE a c).eval (Fin.append m u) = eg u c := by
  by_cases h : c < a
  · rw [eval_rowE h]
    simp [eg, dif_pos h]
  · simp only [rowE, dif_neg h, eval_cstE, eg]

lemma eval_momE_eg {a : ℕ} (b : ℕ) (m u : Fin a → ℝ) : (momE a b).eval (Fin.append m u) = eg m b := by
  by_cases h : b < a
  · simp only [momE, dif_pos h, PExpr.eval, eg]
    exact Fin.append_left m u ⟨b, h⟩
  · simp only [momE, dif_neg h, eval_cstE, eg]

section Row

variable (dl : ℝ → ℝ) (η : ℝ) (T a : ℕ) (m u : Fin a → ℝ)

lemma eval_h1E : ∀ t, (h1E η T a t).eval (Fin.append m u) = h1F Ops.relu heav η T (eg u) (eg m) t := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  cases t with
  | zero => rw [h1E, h1F_zero, eval_rowE_eg]
  | succ t =>
      have ih' : ∀ r : Fin t, (h1E η T a r).eval (Fin.append m u) = h1F Ops.relu heav η T (eg u) (eg m) r :=
        fun r => ih r (Nat.lt_succ_of_lt r.isLt)
      rw [h1E, h1F_succ]
      simp only [eval_sub2E, eval_mul2E, eval_smulE, eval_sumE, eval_step, eval_rowE_eg, eval_momE_eg, eval_reluE,
        ih', ih t (Nat.lt_succ_self t)]

lemma eval_h2E : ∀ t, (h2E dl η T a t).eval (Fin.append m u) = h2F Ops.relu heav dl η T (eg u) (eg m) t := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  have ih' : ∀ r : Fin t, (h2E dl η T a r).eval (Fin.append m u) = h2F Ops.relu heav dl η T (eg u) (eg m) r :=
    fun r => ih r r.isLt
  have ih'' : ∀ (r : Fin t) (s : Fin (r : ℕ)), (h2E dl η T a s).eval (Fin.append m u)
      = h2F Ops.relu heav dl η T (eg u) (eg m) s := fun r s => ih s (s.isLt.trans r.isLt)
  rw [h2E, h2F_eq]
  unfold d2F vF
  simp only [eval_sub2E, eval_mul2E, eval_smulE, eval_sumE, eval_step, eval_rowE_eg, eval_momE_eg, eval_reluE,
    eval_fnE, ih', ih'']

lemma eval_vE (t : ℕ) : (vE dl η T a t).eval (Fin.append m u) = vF Ops.relu heav dl η T (eg u) (eg m) t := by
  rw [vE, eval_sub2E, eval_rowE_eg, eval_smulE, eval_sumE]
  unfold vF
  congr 2
  refine Finset.sum_congr rfl fun s _ => ?_
  rw [eval_mul2E, eval_fnE, eval_momE_eg, eval_reluE, eval_h2E]

lemma eval_d2E (t : ℕ) : (d2E dl η T a t).eval (Fin.append m u) = d2F Ops.relu heav dl η T (eg u) (eg m) t := by
  rw [d2E, eval_mul2E, eval_mul2E, eval_fnE, eval_momE_eg, eval_vE, eval_step, eval_h2E]
  rfl

end Row

lemma pwFun_tPhiE (dl : ℝ → ℝ) (η : ℝ) (T : ℕ) : pwFun (tPhiE dl η T) = tPhi Ops.relu heav dl η T := by
  funext a m u
  unfold pwFun tPhiE tPhi
  split_ifs
  · rw [eval_reluE, eval_h1E]
  · rw [eval_d2E]
  · rfl

lemma pwFun_tPsiE (dl : ℝ → ℝ) (η : ℝ) (T : ℕ) : pwFun (tPsiE dl η T) = tPsi Ops.relu heav dl η T := by
  funext a m u
  unfold pwFun tPsiE tPsi
  split_ifs
  · rw [eval_mul2E, eval_reluE, eval_reluE, eval_h1E, eval_h1E]
  · rw [eval_mul2E, eval_vE, eval_reluE, eval_h2E]
  · rw [eval_mul2E, eval_d2E, eval_d2E]
  · rfl

/-! ### Well formed -/

section WF

lemma pl_sub2 : PseudoLipschitz (fun v : Fin 2 → ℝ => v 0 - v 1) 2 0 := by
  intro u u'
  simp only [pow_zero, mul_one]
  have h0 : |u 0 - u' 0| ≤ ‖u - u'‖ := by
    simpa [Real.norm_eq_abs] using norm_le_pi_norm (u - u') 0
  have h1 : |u 1 - u' 1| ≤ ‖u - u'‖ := by
    simpa [Real.norm_eq_abs] using norm_le_pi_norm (u - u') 1
  calc |u 0 - u 1 - (u' 0 - u' 1)| = |(u 0 - u' 0) - (u 1 - u' 1)| := by ring_nf
    _ ≤ |u 0 - u' 0| + |u 1 - u' 1| := abs_sub _ _
    _ ≤ 2 * ‖u - u'‖ := by linarith

lemma pl_smul (c : ℝ) : PseudoLipschitz (fun v : Fin 1 → ℝ => c * v 0) |c| 0 := by
  intro u u'
  simp only [pow_zero, mul_one]
  rw [← mul_sub, abs_mul]
  gcongr
  simpa [Real.norm_eq_abs] using norm_le_pi_norm (u - u') 0

lemma pl_sum (n : ℕ) : PseudoLipschitz (fun v : Fin n → ℝ => ∑ i, v i) n 0 := by
  intro u u'
  simp only [pow_zero, mul_one]
  rw [← Finset.sum_sub_distrib]
  refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
  calc ∑ i, |u i - u' i| ≤ ∑ _i : Fin n, ‖u - u'‖ :=
        Finset.sum_le_sum fun i _ => by simpa [Real.norm_eq_abs] using norm_le_pi_norm (u - u') i
    _ = n * ‖u - u'‖ := by simp

lemma lip_relu : Lip Ops.relu :=
  ⟨1, zero_le_one, fun x y => by
    simpa [Ops.relu_real] using abs_max_sub_max_le_abs x y 0⟩

lemma pl_fn {g : ℝ → ℝ} (hg : Lip g) : ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (fun v : Fin 1 → ℝ => g (v 0)) L p := by
  obtain ⟨L, hL, h⟩ := hg
  refine ⟨L, 0, fun u u' => ?_⟩
  simp only [pow_zero, mul_one]
  refine (h _ _).trans ?_
  gcongr
  simpa [Real.norm_eq_abs] using norm_le_pi_norm (u - u') 0

variable {d : ℕ}

lemma wf_sub2E {x y : PExpr d} (hx : x.WF) (hy : y.WF) : (sub2E x y).WF :=
  ⟨⟨_, _, pl_sub2⟩, fun i => by fin_cases i; exacts [hx, hy]⟩

lemma wf_mul2E {x y : PExpr d} (hx : x.WF) (hy : y.WF) : (mul2E x y).WF :=
  ⟨pl_mul2, fun i => by fin_cases i; exacts [hx, hy]⟩

lemma wf_smulE (c : ℝ) {x : PExpr d} (hx : x.WF) : (smulE c x).WF :=
  ⟨⟨_, _, pl_smul c⟩, fun i => by fin_cases i; exact hx⟩

lemma wf_sumE {n : ℕ} {f : Fin n → PExpr d} (hf : ∀ i, (f i).WF) : (sumE f).WF :=
  ⟨⟨_, _, pl_sum n⟩, hf⟩

lemma wf_fnE {g : ℝ → ℝ} (hg : Lip g) {x : PExpr d} (hx : x.WF) : (fnE g x).WF :=
  ⟨pl_fn hg, fun i => by fin_cases i; exact hx⟩

lemma wf_momE (a b : ℕ) : (momE a b).WF := by
  unfold momE
  split_ifs
  · trivial
  · exact wf_cstE 0

variable {dl : ℝ → ℝ} (hl : Lip dl) (η : ℝ) (T a : ℕ)

lemma wf_h1E : ∀ t, (h1E η T a t).WF := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  cases t with
  | zero => rw [h1E]; exact wf_rowE _ _
  | succ t =>
      rw [h1E]
      exact wf_sub2E (ih t (Nat.lt_succ_self t)) (wf_mul2E (wf_smulE η (wf_sub2E (wf_rowE _ _) (wf_smulE η
        (wf_sumE fun r => wf_mul2E (wf_momE _ _) (wf_reluE (ih r (Nat.lt_succ_of_lt r.isLt)))))))
        (ih t (Nat.lt_succ_self t)))

include hl

lemma wf_h2E : ∀ t, (h2E dl η T a t).WF := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  rw [h2E]
  exact wf_sub2E (wf_rowE _ _) (wf_smulE η (wf_sumE fun r => wf_mul2E (wf_momE _ _) (wf_mul2E (wf_mul2E
    (wf_fnE hl (wf_momE _ _)) (wf_sub2E (wf_rowE _ _) (wf_smulE η (wf_sumE fun s => wf_mul2E
      (wf_fnE hl (wf_momE _ _)) (wf_reluE (ih s (s.isLt.trans r.isLt))))))) (ih r r.isLt))))

lemma wf_vE (t : ℕ) : (vE dl η T a t).WF :=
  wf_sub2E (wf_rowE _ _) (wf_smulE η (wf_sumE fun s => wf_mul2E (wf_fnE hl (wf_momE _ _))
    (wf_reluE (wf_h2E hl η T a s))))

lemma wf_d2E (t : ℕ) : (d2E dl η T a t).WF :=
  wf_mul2E (wf_mul2E (wf_fnE hl (wf_momE _ _)) (wf_vE hl η T a t)) (wf_h2E hl η T a t)

omit hl in
lemma tPhiE_wf_of (hl : Lip dl) : PWF (tPhiE dl η T) := by
  intro a
  unfold tPhiE
  split_ifs
  · exact wf_reluE (wf_h1E η T a _)
  · exact wf_d2E hl η T a _
  · exact wf_cstE 1

omit hl in
lemma tPsiE_wf_of (hl : Lip dl) : PWF (tPsiE dl η T) := by
  intro a
  unfold tPsiE
  split_ifs
  · exact wf_mul2E (wf_reluE (wf_h1E η T a _)) (wf_reluE (wf_h1E η T a _))
  · exact wf_mul2E (wf_vE hl η T a _) (wf_reluE (wf_h2E hl η T a _))
  · exact wf_mul2E (wf_d2E hl η T a _) (wf_d2E hl η T a _)
  · exact wf_cstE 0

end WF

/-! ### The kinks -/

section Kinks

variable {d : ℕ} {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {u : Ω → Fin d → ℝ}

lemma nk_sub2E {x y : PExpr d} (hx : x.NoKinkAtom μ u) (hy : y.NoKinkAtom μ u) : (sub2E x y).NoKinkAtom μ u := by
  intro i; fin_cases i; exacts [hx, hy]

lemma nk_mul2E {x y : PExpr d} (hx : x.NoKinkAtom μ u) (hy : y.NoKinkAtom μ u) : (mul2E x y).NoKinkAtom μ u := by
  intro i; fin_cases i; exacts [hx, hy]

lemma nk_smulE (c : ℝ) {x : PExpr d} (hx : x.NoKinkAtom μ u) : (smulE c x).NoKinkAtom μ u := by
  intro i; fin_cases i; exact hx

lemma nk_fnE (g : ℝ → ℝ) {x : PExpr d} (hx : x.NoKinkAtom μ u) : (fnE g x).NoKinkAtom μ u := by
  intro i; fin_cases i; exact hx

lemma nk_reluE {x : PExpr d} (hx : x.NoKinkAtom μ u) : (reluE x).NoKinkAtom μ u := by
  intro i; fin_cases i; exact hx

lemma nk_sumE {n : ℕ} {f : Fin n → PExpr d} (hf : ∀ i, (f i).NoKinkAtom μ u) : (sumE f).NoKinkAtom μ u := hf

lemma nk_step {x : PExpr d} (hx : x.NoKinkAtom μ u) (h0 : μ {ω | x.eval (u ω) = 0} = 0) :
    (PExpr.step x).NoKinkAtom μ u := ⟨hx, h0⟩

variable {a : ℕ} {v : Ω → Fin (a + a) → ℝ}

lemma nk_rowE (c : ℕ) : (rowE a c).NoKinkAtom μ v := noKink_rowE μ v c

lemma nk_momE (b : ℕ) : (momE a b).NoKinkAtom μ v := by
  unfold momE
  split_ifs
  · trivial
  · exact noKink_cstE μ v 0

variable (dl : ℝ → ℝ) (η : ℝ) (T : ℕ)

/-- The kinks of h1_t are relu'(h1_s), s < t. -/
lemma nk_h1E : ∀ t, (∀ s < t, μ {ω | (h1E η T a s).eval (v ω) = 0} = 0) → (h1E η T a t).NoKinkAtom μ v := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  intro h0
  cases t with
  | zero => rw [h1E]; exact nk_rowE 0
  | succ t =>
      have ih' : ∀ s, s ≤ t → (h1E η T a s).NoKinkAtom μ v := fun s hs =>
        ih s (Nat.lt_succ_of_le hs) fun s' hs' => h0 s' (hs'.trans_le (Nat.le_succ_of_le hs))
      rw [h1E]
      exact nk_sub2E (ih' t le_rfl) (nk_mul2E (nk_smulE η (nk_sub2E (nk_rowE _) (nk_smulE η (nk_sumE fun r =>
        nk_mul2E (nk_momE _) (nk_reluE (ih' r r.isLt.le)))))) (nk_step (ih' t le_rfl) (h0 t (Nat.lt_succ_self t))))

/-- The kinks of h2_t are relu'(h2_r), r < t. -/
lemma nk_h2E : ∀ t, (∀ r < t, μ {ω | (h2E dl η T a r).eval (v ω) = 0} = 0) → (h2E dl η T a t).NoKinkAtom μ v := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  intro h0
  rw [h2E]
  refine nk_sub2E (nk_rowE _) (nk_smulE η (nk_sumE fun r => nk_mul2E (nk_momE _) (nk_mul2E (nk_mul2E
    (nk_fnE dl (nk_momE _)) (nk_sub2E (nk_rowE _) (nk_smulE η (nk_sumE fun s => nk_mul2E (nk_fnE dl (nk_momE _))
      (nk_reluE (ih s (s.isLt.trans r.isLt) fun r' hr' => h0 r' (hr'.trans (s.isLt.trans r.isLt))))))))
    (nk_step (ih r r.isLt fun r' hr' => h0 r' (hr'.trans r.isLt)) (h0 r r.isLt)))))

lemma nk_vE (t : ℕ) (h0 : ∀ r < t, μ {ω | (h2E dl η T a r).eval (v ω) = 0} = 0) : (vE dl η T a t).NoKinkAtom μ v :=
  nk_sub2E (nk_rowE _) (nk_smulE η (nk_sumE fun s => nk_mul2E (nk_fnE dl (nk_momE _))
    (nk_reluE (nk_h2E dl η T s fun r hr => h0 r (hr.trans s.isLt)))))

lemma nk_d2E (t : ℕ) (h0 : ∀ r ≤ t, μ {ω | (h2E dl η T a r).eval (v ω) = 0} = 0) : (d2E dl η T a t).NoKinkAtom μ v :=
  nk_mul2E (nk_mul2E (nk_fnE dl (nk_momE _)) (nk_vE dl η T t fun r hr => h0 r hr.le))
    (nk_step (nk_h2E dl η T t fun r hr => h0 r hr.le) (h0 t le_rfl))

end Kinks

end TensorEngine.Programs.GenX.NonSmooth
