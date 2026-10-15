/- Proofs of the generated claim statements of area Coefficients (`TensorEngine/Generated/Coefficients.lean`, generated
   from `tensor_engine/claims/coefficients.py`). One `<claim>_identity_holds` per claim;
   `TensorEngine/Axioms/Coefficients.lean` checks they use no `sorry`.

   `coefficient_certificate_identity_holds`: soundness of the exact interval checker `Coefficients.check`
   (Proofs/Coefficients/Check.lean). Then, per certified derivation (data GENERATED into
   Proofs/Coefficients/<Name>.lean by `python -m tensor_engine.claims.coefficient_certificates --write`, checked there
   by kernel evaluation), `Coefficients.<Name>.nonzero`: every certified coefficient is nonzero, in its enclosure, at
   every configuration in the certificate's box. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Generated.Coefficients
import TensorEngine.Proofs.Common
import TensorEngine.Proofs.Coefficients.Readout
import TensorEngine.Proofs.Coefficients.FixedNorm
import TensorEngine.Proofs.Coefficients.SmoothShift
import TensorEngine.Proofs.Coefficients.ActSups
import TensorEngine.Proofs.Coefficients.ShiftBracket
import TensorEngine.Proofs.Coefficients.MlpSgd
import TensorEngine.Proofs.Coefficients.MlpAdam
import TensorEngine.Proofs.Coefficients.MlpMuon
import TensorEngine.Proofs.Coefficients.DeepTransformerAdam
import TensorEngine.Proofs.Coefficients.MlpTanhAdam
import TensorEngine.Proofs.Coefficients.MlpSiluSgd
import TensorEngine.Proofs.Coefficients.MlpSigmoidMuon
import TensorEngine.Proofs.Coefficients.MlpGeluAdam

open MeasureTheory ProbabilityTheory

namespace TensorEngine

namespace Coefficients

/-! ### Interval arithmetic is sound -/

lemma mem_add {a b : Interval} {x y : ℝ} (hx : a.Mem x) (hy : b.Mem y) : (a.add b).Mem (x + y) := by
  obtain ⟨hx1, hx2⟩ := hx
  obtain ⟨hy1, hy2⟩ := hy
  simp only [Interval.Mem, Interval.add]
  push_cast
  constructor <;> linarith

lemma mem_neg {a : Interval} {x : ℝ} (hx : a.Mem x) : a.neg.Mem (-x) := by
  obtain ⟨hx1, hx2⟩ := hx
  simp only [Interval.Mem, Interval.neg]
  push_cast
  constructor <;> linarith

/-- For `x ∈ [a, b]`, `x y` lies between `a y` and `b y`. -/
lemma mul_between (x a b y : ℝ) (h1 : a ≤ x) (h2 : x ≤ b) :
    min (a * y) (b * y) ≤ x * y ∧ x * y ≤ max (a * y) (b * y) := by
  rcases le_total 0 y with hy | hy
  · exact ⟨min_le_of_left_le (by nlinarith), le_max_of_le_right (by nlinarith)⟩
  · exact ⟨min_le_of_right_le (by nlinarith), le_max_of_le_left (by nlinarith)⟩

lemma mem_mul {a b : Interval} {x y : ℝ} (hx : a.Mem x) (hy : b.Mem y) : (a.mul b).Mem (x * y) := by
  obtain ⟨hx1, hx2⟩ := hx
  obtain ⟨hy1, hy2⟩ := hy
  obtain ⟨l1, u1⟩ := mul_between x a.lo a.hi y hx1 hx2
  obtain ⟨la, ua⟩ := mul_between y b.lo b.hi a.lo hy1 hy2
  obtain ⟨lb, ub⟩ := mul_between y b.lo b.hi a.hi hy1 hy2
  simp only [Interval.Mem, Interval.mul]
  push_cast [Rat.cast_min, Rat.cast_max]
  refine ⟨?_, ?_⟩
  · rcases min_choice ((a.lo : ℝ) * y) ((a.hi : ℝ) * y) with h | h <;> rw [h] at l1
    · refine le_trans (min_le_left _ _) (le_trans ?_ l1)
      rw [mul_comm (a.lo : ℝ) y, mul_comm (a.lo : ℝ), mul_comm (a.lo : ℝ)]
      exact la
    · refine le_trans (min_le_right _ _) (le_trans ?_ l1)
      rw [mul_comm (a.hi : ℝ) y, mul_comm (a.hi : ℝ), mul_comm (a.hi : ℝ)]
      exact lb
  · rcases max_choice ((a.lo : ℝ) * y) ((a.hi : ℝ) * y) with h | h <;> rw [h] at u1
    · refine le_trans u1 (le_trans ?_ (le_max_left _ _))
      rw [mul_comm (a.lo : ℝ) y, mul_comm (a.lo : ℝ), mul_comm (a.lo : ℝ)]
      exact ua
    · refine le_trans u1 (le_trans ?_ (le_max_right _ _))
      rw [mul_comm (a.hi : ℝ) y, mul_comm (a.hi : ℝ), mul_comm (a.hi : ℝ)]
      exact ub

/-- A real in an interval that excludes 0 is nonzero. -/
lemma ne_zero_of_excludesZero {a : Interval} {x : ℝ} (hx : a.Mem x) (h : a.excludesZero = true) : x ≠ 0 := by
  obtain ⟨hx1, hx2⟩ := hx
  simp only [Interval.excludesZero, Bool.or_eq_true, decide_eq_true_eq] at h
  rcases h with h | h
  · have : (0 : ℝ) < a.lo := by exact_mod_cast h
    exact ne_of_gt (lt_of_lt_of_le this hx1)
  · have : (a.hi : ℝ) < 0 := by exact_mod_cast h
    exact ne_of_lt (lt_of_le_of_lt hx2 this)

lemma mem_inv {a b : Interval} {x : ℝ} (hx : a.Mem x) (h : a.inv = some b) : b.Mem x⁻¹ := by
  simp only [Interval.inv] at h
  split_ifs at h with hz
  cases h
  obtain ⟨hx1, hx2⟩ := hx
  simp only [Interval.excludesZero, Bool.or_eq_true, decide_eq_true_eq] at hz
  simp only [Interval.Mem]
  push_cast
  rcases hz with hz | hz
  · have h0 : (0 : ℝ) < a.lo := by exact_mod_cast hz
    have hxp : 0 < x := lt_of_lt_of_le h0 hx1
    exact ⟨inv_anti₀ hxp hx2, inv_anti₀ h0 hx1⟩
  · have h0 : (a.hi : ℝ) < 0 := by exact_mod_cast hz
    have hxn : x < 0 := lt_of_le_of_lt hx2 h0
    have hlo : (a.lo : ℝ) < 0 := lt_of_le_of_lt hx1 hxn
    exact ⟨(inv_le_inv_of_neg h0 hxn).mpr hx2, (inv_le_inv_of_neg hxn hlo).mpr hx1⟩

lemma subset_mem {a b : Interval} {x : ℝ} (hx : a.Mem x) (h : a.subset b = true) : b.Mem x := by
  obtain ⟨hx1, hx2⟩ := hx
  simp only [Interval.subset, Bool.and_eq_true, decide_eq_true_eq] at h
  have h1 : (b.lo : ℝ) ≤ a.lo := by exact_mod_cast h.1
  have h2 : (a.hi : ℝ) ≤ b.hi := by exact_mod_cast h.2
  exact ⟨h1.trans hx1, hx2.trans h2⟩

/-- Interval evaluation encloses the real value at every point of the box. -/
theorem evalI_sound (box : List Interval) (θ : ℕ → ℝ) (hθ : InBox box θ) :
    ∀ (e : Expr) (a : Interval), evalI box e = some a → a.Mem (e.eval θ) := by
  intro e
  induction e with
  | lit q =>
    intro a h
    simp only [evalI, Option.some.injEq] at h
    subst h
    exact ⟨le_refl _, le_refl _⟩
  | theta i =>
    intro a h
    simp only [evalI] at h
    rw [List.getElem?_eq_some_iff] at h
    obtain ⟨hi, rfl⟩ := h
    exact hθ i hi
  | add x y ihx ihy =>
    intro a h
    simp only [evalI, Option.bind_eq_bind] at h
    cases hx : evalI box x with
    | none => simp [hx] at h
    | some u =>
      cases hy : evalI box y with
      | none => simp [hx, hy] at h
      | some v =>
        simp only [hx, hy, Option.bind_some] at h
        have h' : u.add v = a := Option.some.inj h
        subst h'
        exact mem_add (ihx u hx) (ihy v hy)
  | mul x y ihx ihy =>
    intro a h
    simp only [evalI, Option.bind_eq_bind] at h
    cases hx : evalI box x with
    | none => simp [hx] at h
    | some u =>
      cases hy : evalI box y with
      | none => simp [hx, hy] at h
      | some v =>
        simp only [hx, hy, Option.bind_some] at h
        have h' : u.mul v = a := Option.some.inj h
        subst h'
        exact mem_mul (ihx u hx) (ihy v hy)
  | neg x ihx =>
    intro a h
    simp only [evalI] at h
    cases hx : evalI box x with
    | none => simp [hx] at h
    | some u =>
      simp only [hx, Option.map_some, Option.some.injEq] at h
      subst h
      exact mem_neg (ihx u hx)
  | inv x ihx =>
    intro a h
    simp only [evalI] at h
    cases hx : evalI box x with
    | none => simp [hx] at h
    | some u =>
      simp only [hx, Option.bind_some] at h
      exact mem_inv (ihx u hx) h
  | pi =>
    intro a h
    simp only [evalI, Option.some.injEq] at h
    subst h
    exact pi_mem
  | atom k x out ihx =>
    intro a h
    simp only [evalI] at h
    cases hx : evalI box x with
    | none => simp [hx] at h
    | some u =>
      simp only [hx, Option.bind_some] at h
      split_ifs at h with hok
      cases h
      exact atomOk_sound k u out hok _ (ihx u hx)

/-! ### Analyticity (explanatory) -/

/-- sqrt is analytic at every positive point: near it, sqrt y = exp (log y * (1/2)). -/
lemma analyticAt_sqrt {y : ℝ} (hy : 0 < y) : AnalyticAt ℝ Real.sqrt y := by
  have h : AnalyticAt ℝ (fun z => Real.exp (Real.log z * (1 / 2))) y :=
    analyticAt_rexp.comp ((analyticAt_log hy).mul analyticAt_const)
  refine h.congr ?_
  filter_upwards [lt_mem_nhds hy] with z hz
  rw [Real.sqrt_eq_rpow, Real.rpow_def_of_pos hz]

lemma analytic_of_regular (k : ℕ) (θ0 : Fin k → ℝ) :
    ∀ e : Expr, e.Regular k (extend θ0) → AnalyticAt ℝ (fun θ : Fin k → ℝ => e.eval (extend θ)) θ0 := by
  intro e
  induction e with
  | lit q => intro _; exact analyticAt_const
  | theta i =>
    intro h
    have hi : i < k := h
    have : (fun θ : Fin k → ℝ => (Expr.theta i).eval (extend θ)) = fun θ => θ ⟨i, hi⟩ := by
      funext θ
      simp [Expr.eval, extend, hi]
    rw [this]
    exact (ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin k => ℝ) ⟨i, hi⟩).analyticAt θ0
  | add x y ihx ihy => intro h; exact (ihx h.1).add (ihy h.2)
  | mul x y ihx ihy => intro h; exact (ihx h.1).mul (ihy h.2)
  | neg x ihx => intro h; exact (ihx h).neg
  | inv x ihx => intro h; exact (ihx h.1).inv h.2
  | pi => intro _; exact analyticAt_const
  | atom k' x out ihx =>
    cases k' with
    | sqrt =>
      intro h
      exact AnalyticAt.comp (g := Real.sqrt) (f := fun θ : Fin k → ℝ => x.eval (extend θ))
        (analyticAt_sqrt h.2) (ihx h.1)
    | gauss _ => intro h; exact h.elim
    | cdf _ => intro h; exact h.elim
    | arctan => intro h; exact h.elim

end Coefficients

theorem coefficient_certificate_identity_holds : coefficient_certificate_identity := by
  intro c hc
  simp only [Coefficients.check, Bool.and_eq_true, List.all_eq_true] at hc
  obtain ⟨hbox, hc⟩ := hc
  refine ⟨⟨fun i => ((c.box.getD i ⟨0, 0⟩).lo : ℝ), fun i hi => ?_⟩, fun θ hθ k hk => ?_⟩
  · have hne := hbox c.box[i] (List.getElem_mem hi)
    simp only [Coefficients.Interval.nonempty, decide_eq_true_eq] at hne
    simp only [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hi, Option.getD_some]
    exact ⟨le_refl _, by exact_mod_cast hne⟩
  · have h := hc k hk
    cases he : Coefficients.evalI c.box k.expr with
    | none => rw [he] at h; simp at h
    | some a =>
      rw [he] at h
      simp only [Bool.and_eq_true] at h
      have hm := Coefficients.subset_mem (Coefficients.evalI_sound c.box θ hθ k.expr a he) h.1
      exact ⟨hm, Coefficients.ne_zero_of_excludesZero hm h.2⟩

theorem atom_sqrt_enclosure_identity_holds : atom_sqrt_enclosure_identity :=
  fun arg out h x hx => Coefficients.atomOk_sound .sqrt arg out h x hx

theorem atom_gauss_enclosure_identity_holds : atom_gauss_enclosure_identity :=
  fun m arg out h x hx => Coefficients.atomOk_sound (.gauss m) arg out h x hx

theorem atom_cdf_enclosure_identity_holds : atom_cdf_enclosure_identity :=
  fun m arg out h x hx => Coefficients.atomOk_sound (.cdf m) arg out h x hx

theorem atom_arctan_enclosure_identity_holds : atom_arctan_enclosure_identity :=
  fun arg out h x hx => Coefficients.atomOk_sound .arctan arg out h x hx

theorem atom_pi_enclosure_identity_holds : atom_pi_enclosure_identity := Coefficients.pi_mem

theorem coef_algebraic_analytic_identity_holds : coef_algebraic_analytic_identity :=
  fun k e θ0 h => Coefficients.analytic_of_regular k θ0 e h

/-- A function of the uniform cross-entropy gradient's entries, summed: the label's entry and V - 1 others. -/
lemma sum_uniform_gradient (V : ℕ) (y : Fin V) (hV : 0 < V) (f : ℝ → ℝ) :
    ∑ i : Fin V, f ((1 : ℝ) / V - if i = y then 1 else 0) = f (1 / V - 1) + ((V : ℝ) - 1) * f (1 / V) := by
  rw [← Finset.add_sum_erase _ _ (Finset.mem_univ y)]
  have h : ∀ i ∈ Finset.univ.erase y, f ((1 : ℝ) / V - if i = y then 1 else 0) = f (1 / V) := by
    intro i hi
    simp [Finset.ne_of_mem_erase hi]
  rw [Finset.sum_congr rfl h, Finset.sum_const, Finset.card_erase_of_mem (Finset.mem_univ y), Finset.card_univ,
    Fintype.card_fin, nsmul_eq_mul]
  simp only [↓reduceIte]
  push_cast [Nat.cast_sub (show 1 ≤ V by omega)]
  ring

theorem cross_entropy_uniform_gradient_identity_holds : cross_entropy_uniform_gradient_identity := by
  intro V y hV
  have hV' : (0 : ℝ) < V := by exact_mod_cast hV
  have hV1 : (1 : ℝ) ≤ V := by exact_mod_cast hV
  have hinv : 1 / (V : ℝ) ≤ 1 := by rw [div_le_one hV']; exact hV1
  refine ⟨?_, ?_, ?_⟩
  · have h := sum_uniform_gradient V y hV (fun t => t ^ 2)
    rw [h]
    field_simp
    ring
  · have h := sum_uniform_gradient V y hV (fun t => |t|)
    rw [h, abs_of_nonpos (by linarith), abs_of_pos (by positivity)]
    field_simp
    ring
  · intro h2 i
    have hV2 : (2 : ℝ) ≤ V := by exact_mod_cast h2
    have hlt : 1 / (V : ℝ) < 1 := by rw [div_lt_one hV']; linarith
    split_ifs
    · linarith
    · simp only [sub_zero]
      positivity

/-! ### The readout lemmas (Proofs/Coefficients/Readout.lean) -/

theorem relu_shift_tail_lower_identity_holds : relu_shift_tail_lower_identity :=
  Coefficients.relu_shift_tail_lower

theorem gaussian_regression_identity_holds : gaussian_regression_identity :=
  fun _ _ _ _ _ _ _ _ _ _ _ _ _ hXY hX hY hvar g hg hgi hXg hYg =>
    Coefficients.gaussian_regression_prod hXY hX hY hvar g hg hgi hXg hYg

theorem adam_step_lower_identity_holds : adam_step_lower_identity := Coefficients.adam_step_lower

theorem adam_step_half_identity_holds : adam_step_half_identity := Coefficients.adam_step_half

/-! ### The smooth-shift lemma (Proofs/Coefficients/SmoothShift.lean) -/

theorem smooth_shift_lower_identity_holds : smooth_shift_lower_identity :=
  fun F F' S2 hF hL =>
    ⟨Coefficients.taylor_second_order F F' S2 hF hL, Coefficients.sgd_shift_lower hF hL,
      fun s u k η ε hη hε => Coefficients.adam_shift_lower hF hL s u k η ε hη hε⟩

/-! ### The fixed-dimension norm lemma (Proofs/Coefficients/FixedNorm.lean) -/

/-! ### The activations' derivative suprema (Proofs/Coefficients/ActSups.lean) -/

theorem activation_derivative_sups_identity_holds : activation_derivative_sups_identity :=
  ⟨Coefficients.tanh_sups, Coefficients.sigmoid_sups, Coefficients.silu_sups, Coefficients.gelu_sups⟩

theorem fixed_norm_output_lower_identity_holds : fixed_norm_output_lower_identity :=
  fun _ _ _ _ d hd v ε δ x hv hε hδ0 hδ1 hx h0 =>
    Coefficients.fixed_norm_output_lower d hd v ε δ hv hε hδ0 hδ1 x hx h0

/-! ### The certified derivations (`claims.coefficient_certificates.CERTIFIED`) -/

theorem Coefficients.MlpSgd.nonzero : ∀ θ : ℕ → ℝ, Coefficients.InBox Coefficients.MlpSgd.certificate.box θ →
    ∀ k ∈ Coefficients.MlpSgd.certificate.coefs, k.bound.Mem (k.expr.eval θ) ∧ k.expr.eval θ ≠ 0 :=
  (coefficient_certificate_identity_holds _ Coefficients.MlpSgd.checks).2

theorem Coefficients.MlpAdam.nonzero : ∀ θ : ℕ → ℝ, Coefficients.InBox Coefficients.MlpAdam.certificate.box θ →
    ∀ k ∈ Coefficients.MlpAdam.certificate.coefs, k.bound.Mem (k.expr.eval θ) ∧ k.expr.eval θ ≠ 0 :=
  (coefficient_certificate_identity_holds _ Coefficients.MlpAdam.checks).2

theorem Coefficients.MlpMuon.nonzero : ∀ θ : ℕ → ℝ, Coefficients.InBox Coefficients.MlpMuon.certificate.box θ →
    ∀ k ∈ Coefficients.MlpMuon.certificate.coefs, k.bound.Mem (k.expr.eval θ) ∧ k.expr.eval θ ≠ 0 :=
  (coefficient_certificate_identity_holds _ Coefficients.MlpMuon.checks).2

theorem Coefficients.DeepTransformerAdam.nonzero :
    ∀ θ : ℕ → ℝ, Coefficients.InBox Coefficients.DeepTransformerAdam.certificate.box θ →
      ∀ k ∈ Coefficients.DeepTransformerAdam.certificate.coefs, k.bound.Mem (k.expr.eval θ) ∧ k.expr.eval θ ≠ 0 :=
  (coefficient_certificate_identity_holds _ Coefficients.DeepTransformerAdam.checks).2

theorem Coefficients.MlpTanhAdam.nonzero : ∀ θ : ℕ → ℝ, Coefficients.InBox Coefficients.MlpTanhAdam.certificate.box θ →
    ∀ k ∈ Coefficients.MlpTanhAdam.certificate.coefs, k.bound.Mem (k.expr.eval θ) ∧ k.expr.eval θ ≠ 0 :=
  (coefficient_certificate_identity_holds _ Coefficients.MlpTanhAdam.checks).2

theorem Coefficients.MlpSiluSgd.nonzero : ∀ θ : ℕ → ℝ, Coefficients.InBox Coefficients.MlpSiluSgd.certificate.box θ →
    ∀ k ∈ Coefficients.MlpSiluSgd.certificate.coefs, k.bound.Mem (k.expr.eval θ) ∧ k.expr.eval θ ≠ 0 :=
  (coefficient_certificate_identity_holds _ Coefficients.MlpSiluSgd.checks).2

theorem Coefficients.MlpSigmoidMuon.nonzero : ∀ θ : ℕ → ℝ, Coefficients.InBox Coefficients.MlpSigmoidMuon.certificate.box θ →
    ∀ k ∈ Coefficients.MlpSigmoidMuon.certificate.coefs, k.bound.Mem (k.expr.eval θ) ∧ k.expr.eval θ ≠ 0 :=
  (coefficient_certificate_identity_holds _ Coefficients.MlpSigmoidMuon.checks).2

theorem Coefficients.MlpGeluAdam.nonzero : ∀ θ : ℕ → ℝ, Coefficients.InBox Coefficients.MlpGeluAdam.certificate.box θ →
    ∀ k ∈ Coefficients.MlpGeluAdam.certificate.coefs, k.bound.Mem (k.expr.eval θ) ∧ k.expr.eval θ ≠ 0 :=
  (coefficient_certificate_identity_holds _ Coefficients.MlpGeluAdam.checks).2

theorem smooth_readout_bracket_identity_holds : smooth_readout_bracket_identity := by
  exact ⟨Coefficients.silu_readout_bracket_lower, Coefficients.gelu_readout_bracket_lower⟩

theorem shift_bracket_groundwork_identity_holds : shift_bracket_groundwork_identity := by
  exact ⟨⟨Coefficients.siluD_neg, fun _ => Coefficients.siluD_ge_half, Coefficients.siluD_le_five_quarters⟩,
    ⟨Coefficients.geluD_neg, fun _ => Coefficients.geluD_ge_half, Coefficients.geluD_le_five_quarters⟩,
    fun _ _ _ => Coefficients.gaussianPDFReal_reflect_le,
    fun _ _ _ => Coefficients.reflected_shift_pair_lower⟩

end TensorEngine
