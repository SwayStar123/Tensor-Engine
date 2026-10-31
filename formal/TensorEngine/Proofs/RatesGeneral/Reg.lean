/- The calculus of `QPL` (regularity of F(θ, e) in a parameter and a Gaussian row, with explicit constants): each
   combinator of `Defs.lean` (`qAdd`, `qMul`, `qSum`, `qSmul`, `qComp`, ...) is the constant its lemma proves, and each
   is monotone, so every def is an upper bound the proofs may use through `QPL.mono`. Template: `LocPL`. -/
import TensorEngine.Proofs.RatesGeneral.Defs
import TensorEngine.Proofs.Programs.General.Defs
import TensorEngine.Proofs.Programs.Transpose.LocPL

noncomputable section

namespace TensorEngine.RatesGen

open Limits (PseudoLipschitz)

/-! ### Order and monotonicity of the constants -/

/-- Componentwise order of regularity constants. -/
instance : LE QC := ⟨fun x y => x.L ≤ y.L ∧ x.p ≤ y.p ∧ x.g ≤ y.g⟩

lemma QC.le_def {x y : QC} : x ≤ y ↔ x.L ≤ y.L ∧ x.p ≤ y.p ∧ x.g ≤ y.g := Iff.rfl

lemma QC.le_trans {x y z : QC} (h1 : x ≤ y) (h2 : y ≤ z) : x ≤ z :=
  ⟨h1.1.trans h2.1, h1.2.1.trans h2.2.1, h1.2.2.trans h2.2.2⟩

lemma le_qMax_left (x y : QC) : x ≤ qMax x y := ⟨le_max_left _ _, le_max_left _ _, le_max_left _ _⟩

lemma le_qMax_right (x y : QC) : y ≤ qMax x y := ⟨le_max_right _ _, le_max_right _ _, le_max_right _ _⟩

lemma qMax_mono {x x' y y' : QC} (hx : x ≤ x') (hy : y ≤ y') : qMax x y ≤ qMax x' y' :=
  ⟨max_le_max hx.1 hy.1, max_le_max hx.2.1 hy.2.1, max_le_max hx.2.2 hy.2.2⟩

lemma qAdd_mono {x x' y y' : QC} (hx : x ≤ x') (hy : y ≤ y') : qAdd x y ≤ qAdd x' y' :=
  ⟨add_le_add hx.1 hy.1, max_le_max hx.2.1 hy.2.1, max_le_max hx.2.2 hy.2.2⟩

lemma qMul_mono {x x' y y' : QC} (hx0 : 0 ≤ x.L) (hy0 : 0 ≤ y.L) (hx : x ≤ x') (hy : y ≤ y') :
    qMul x y ≤ qMul x' y' := by
  refine ⟨?_, max_le_max (add_le_add hx.2.2 hy.2.1) (add_le_add hy.2.2 hx.2.1), add_le_add hx.2.2 hy.2.2⟩
  have := mul_le_mul hx.1 hy.1 hy0 (hx0.trans hx.1)
  unfold qMul
  dsimp only
  linarith

lemma qSum_mono (m : ℕ) {x x' : QC} (hx : x ≤ x') : qSum m x ≤ qSum m x' :=
  ⟨mul_le_mul_of_nonneg_left hx.1 (Nat.cast_nonneg m), hx.2.1, hx.2.2⟩

lemma qSmul_mono (c : ℝ) {x x' : QC} (hx : x ≤ x') : qSmul c x ≤ qSmul c x' :=
  ⟨mul_le_mul_of_nonneg_left hx.1 (abs_nonneg c), hx.2.1, hx.2.2⟩

lemma qComp_mono {Lψ Lψ' : ℝ} {pψ pψ' : ℕ} {x x' : QC} (h0 : 0 ≤ Lψ) (hx0 : 0 ≤ x.L) (hL : Lψ ≤ Lψ')
    (hp : pψ ≤ pψ') (hx : x ≤ x') : qComp Lψ pψ x ≤ qComp Lψ' pψ' x' := by
  refine ⟨?_, Nat.add_le_add (Nat.mul_le_mul hx.2.2 hp) hx.2.1, Nat.mul_le_mul hx.2.2 (by omega)⟩
  have h1 : 1 ≤ 1 + 2 * x'.L := by linarith [hx.1]
  have h2 : (1 + 2 * x.L) ^ (pψ + 1) ≤ (1 + 2 * x'.L) ^ (pψ' + 1) :=
    (pow_le_pow_left₀ (by linarith) (by linarith [hx.1]) _).trans (pow_le_pow_right₀ h1 (by omega))
  exact mul_le_mul hL h2 (by positivity) (h0.trans hL)

lemma qLip_mono {κ κ' : ℝ} {x x' : QC} (h0 : 0 ≤ κ) (hx0 : 0 ≤ x.L) (hκ : κ ≤ κ') (hx : x ≤ x') :
    qLip κ x ≤ qLip κ' x' :=
  qComp_mono h0 hx0 hκ le_rfl hx

/-! ### The calculus -/

section Calculus

variable {Θ : Type*} [SeminormedAddCommGroup Θ] {m : ℕ} {θ₀ : Θ} {c : QC}

lemma QPL.L_nonneg {F : Θ → (Fin m → ℝ) → ℝ} (hF : QPL F θ₀ c) : 0 ≤ c.L := by
  have := hF.1 θ₀ 0 (by simp)
  simp only [norm_zero, add_zero, one_pow, mul_one] at this
  exact (abs_nonneg _).trans this

lemma QPL.mono {F : Θ → (Fin m → ℝ) → ℝ} {c' : QC} (hF : QPL F θ₀ c) (hc : c ≤ c') : QPL F θ₀ c' := by
  obtain ⟨hL, hp, hg⟩ := hc
  have h0 := hF.L_nonneg
  refine ⟨fun θ e hθ => (hF.1 θ e hθ).trans ?_, fun θ θ' e e' hθ hθ' => (hF.2 θ θ' e e' hθ hθ').trans ?_⟩
  · exact mul_le_mul hL (pow_le_pow_right₀ (by linarith [norm_nonneg e]) hg) (by positivity) (h0.trans hL)
  · have hd : 0 ≤ ‖θ - θ'‖ + ‖e - e'‖ := by positivity
    exact mul_le_mul_of_nonneg_right
      (mul_le_mul hL (pow_le_pow_right₀ (Programs.one_le_s e e') hp) (by positivity) (h0.trans hL)) hd

lemma QPL.congr {F G : Θ → (Fin m → ℝ) → ℝ} (h : ∀ θ e, F θ e = G θ e) (hF : QPL F θ₀ c) : QPL G θ₀ c := by
  have : F = G := funext fun θ => funext fun e => h θ e
  rwa [← this]

/-- The growth bound in the variable s = 1 + ‖e‖ + ‖e'‖ of two rows. -/
lemma QPL.growth_s {F : Θ → (Fin m → ℝ) → ℝ} (hF : QPL F θ₀ c) {θ : Θ} (hθ : ‖θ - θ₀‖ ≤ 1) (e e' : Fin m → ℝ) :
    |F θ e| ≤ c.L * (1 + ‖e‖ + ‖e'‖) ^ c.g :=
  (hF.1 θ e hθ).trans (mul_le_mul_of_nonneg_left
    (pow_le_pow_left₀ (by linarith [norm_nonneg e]) (by linarith [norm_nonneg e']) _) hF.L_nonneg)

lemma QPL.const {L : ℝ} {x : ℝ} (hx : |x| ≤ L) (p g : ℕ) : QPL (fun (_ : Θ) (_ : Fin m → ℝ) => x) θ₀ ⟨L, p, g⟩ := by
  have hL : 0 ≤ L := (abs_nonneg _).trans hx
  refine ⟨fun θ e _ => hx.trans ?_, fun θ θ' e e' _ _ => ?_⟩
  · exact le_mul_of_one_le_right hL (one_le_pow₀ (by linarith [norm_nonneg e]))
  · simp only [sub_self, abs_zero]
    positivity

lemma QPL.coord (j : Fin m) : QPL (fun (_ : Θ) (e : Fin m → ℝ) => e j) θ₀ qCoord := by
  refine ⟨fun θ e _ => ?_, fun θ θ' e e' _ _ => ?_⟩
  · have := norm_le_pi_norm e j
    rw [Real.norm_eq_abs] at this
    simp only [qCoord, pow_one, one_mul]
    linarith [norm_nonneg e]
  · simp only [qCoord, pow_zero, one_mul]
    have := norm_le_pi_norm (e - e') j
    rw [Pi.sub_apply, Real.norm_eq_abs] at this
    linarith [norm_nonneg (θ - θ')]

lemma QPL.eg (s : ℕ) : QPL (fun (_ : Θ) (e : Fin m → ℝ) => Programs.eg e s) θ₀ qCoord := by
  by_cases hs : s < m
  · exact QPL.congr (fun θ e => by simp [Programs.eg, hs]) (QPL.coord ⟨s, hs⟩)
  · exact QPL.congr (fun θ e => by simp [Programs.eg, hs])
      (QPL.const (Θ := Θ) (m := m) (θ₀ := θ₀) (x := 0) (L := 1) (by simp) 0 1)

lemma QPL.param {f : Θ → ℝ} {b : ℝ} (hf : ∀ θ θ', |f θ - f θ'| ≤ ‖θ - θ'‖) (hb : |f θ₀| ≤ b) :
    QPL (m := m) (fun θ _ => f θ) θ₀ (qPar b) := by
  have hb0 : 0 ≤ b := (abs_nonneg _).trans hb
  refine ⟨fun θ e hθ => ?_, fun θ θ' e e' _ _ => ?_⟩
  · simp only [qPar, pow_zero, mul_one]
    have := hf θ θ₀
    have := abs_sub_abs_le_abs_sub (f θ) (f θ₀)
    linarith
  · simp only [qPar, pow_zero, mul_one]
    nlinarith [hf θ θ', norm_nonneg (e - e'), norm_nonneg (θ - θ')]

lemma QPL.smul {F : Θ → (Fin m → ℝ) → ℝ} (a : ℝ) (hF : QPL F θ₀ c) :
    QPL (fun θ e => a * F θ e) θ₀ (qSmul a c) := by
  refine ⟨fun θ e hθ => ?_, fun θ θ' e e' hθ hθ' => ?_⟩
  · rw [abs_mul]
    refine (mul_le_mul_of_nonneg_left (hF.1 θ e hθ) (abs_nonneg a)).trans_eq ?_
    simp only [qSmul]
    ring
  · rw [← mul_sub, abs_mul]
    refine (mul_le_mul_of_nonneg_left (hF.2 θ θ' e e' hθ hθ') (abs_nonneg a)).trans_eq ?_
    simp only [qSmul]
    ring

lemma QPL.add {F G : Θ → (Fin m → ℝ) → ℝ} {d : QC} (hF : QPL F θ₀ c) (hG : QPL G θ₀ d) :
    QPL (fun θ e => F θ e + G θ e) θ₀ (qAdd c d) := by
  have h1 := hF.L_nonneg
  have h2 := hG.L_nonneg
  refine ⟨fun θ e hθ => ?_, fun θ θ' e e' hθ hθ' => ?_⟩
  · have a1 := hF.1 θ e hθ
    have a2 := hG.1 θ e hθ
    have s1 : (1 + ‖e‖) ^ c.g ≤ (1 + ‖e‖) ^ (max c.g d.g) :=
      pow_le_pow_right₀ (by linarith [norm_nonneg e]) (le_max_left _ _)
    have s2 : (1 + ‖e‖) ^ d.g ≤ (1 + ‖e‖) ^ (max c.g d.g) :=
      pow_le_pow_right₀ (by linarith [norm_nonneg e]) (le_max_right _ _)
    refine (abs_add_le _ _).trans ?_
    simp only [qAdd, add_mul]
    exact add_le_add (a1.trans (mul_le_mul_of_nonneg_left s1 h1)) (a2.trans (mul_le_mul_of_nonneg_left s2 h2))
  · have a1 := hF.2 θ θ' e e' hθ hθ'
    have a2 := hG.2 θ θ' e e' hθ hθ'
    have s1 := Programs.s_pow_le e e' (le_max_left c.p d.p)
    have s2 := Programs.s_pow_le e e' (le_max_right c.p d.p)
    have hd : 0 ≤ ‖θ - θ'‖ + ‖e - e'‖ := by positivity
    calc |F θ e + G θ e - (F θ' e' + G θ' e')| ≤ |F θ e - F θ' e'| + |G θ e - G θ' e'| := by
          rw [show F θ e + G θ e - (F θ' e' + G θ' e') = (F θ e - F θ' e') + (G θ e - G θ' e') by ring]
          exact abs_add_le _ _
      _ ≤ c.L * (1 + ‖e‖ + ‖e'‖) ^ max c.p d.p * (‖θ - θ'‖ + ‖e - e'‖)
          + d.L * (1 + ‖e‖ + ‖e'‖) ^ max c.p d.p * (‖θ - θ'‖ + ‖e - e'‖) := by
          gcongr
          · exact a1.trans (by gcongr)
          · exact a2.trans (by gcongr)
      _ = (c.L + d.L) * (1 + ‖e‖ + ‖e'‖) ^ max c.p d.p * (‖θ - θ'‖ + ‖e - e'‖) := by ring

lemma QPL.sub {F G : Θ → (Fin m → ℝ) → ℝ} {d : QC} (hF : QPL F θ₀ c) (hG : QPL G θ₀ d) :
    QPL (fun θ e => F θ e - G θ e) θ₀ (qAdd c d) := by
  have := hF.add (hG.smul (-1))
  have e : qAdd c (qSmul (-1) d) = qAdd c d := by simp [qAdd, qSmul]
  rw [e] at this
  exact this.congr (fun θ e => by ring)

lemma QPL.mul {F G : Θ → (Fin m → ℝ) → ℝ} {d : QC} (hF : QPL F θ₀ c) (hG : QPL G θ₀ d) :
    QPL (fun θ e => F θ e * G θ e) θ₀ (qMul c d) := by
  have h1 := hF.L_nonneg
  have h2 := hG.L_nonneg
  refine ⟨fun θ e hθ => ?_, fun θ θ' e e' hθ hθ' => ?_⟩
  · rw [abs_mul]
    calc |F θ e| * |G θ e| ≤ (c.L * (1 + ‖e‖) ^ c.g) * (d.L * (1 + ‖e‖) ^ d.g) :=
          mul_le_mul (hF.1 θ e hθ) (hG.1 θ e hθ) (abs_nonneg _) (by positivity)
      _ = c.L * d.L * (1 + ‖e‖) ^ (c.g + d.g) := by
        rw [pow_add]
        ring
      _ ≤ 2 * c.L * d.L * (1 + ‖e‖) ^ (c.g + d.g) := by
          have : 0 ≤ c.L * d.L * (1 + ‖e‖) ^ (c.g + d.g) := by positivity
          linarith
  · set s := 1 + ‖e‖ + ‖e'‖
    set P := max (c.g + d.p) (d.g + c.p)
    have hs : 1 ≤ s := Programs.one_le_s e e'
    have hd : 0 ≤ ‖θ - θ'‖ + ‖e - e'‖ := by positivity
    have b1 : |F θ e| ≤ c.L * s ^ c.g := hF.growth_s hθ e e'
    have b2 : |G θ' e'| ≤ d.L * s ^ d.g := by
      refine (hG.1 θ' e' hθ').trans (mul_le_mul_of_nonneg_left ?_ h2)
      exact pow_le_pow_left₀ (by linarith [norm_nonneg e']) (by linarith [norm_nonneg e]) _
    have hP1 : s ^ (c.g + d.p) ≤ s ^ P := pow_le_pow_right₀ hs (le_max_left _ _)
    have hP2 : s ^ (d.g + c.p) ≤ s ^ P := pow_le_pow_right₀ hs (le_max_right _ _)
    calc |F θ e * G θ e - F θ' e' * G θ' e'|
        = |F θ e * (G θ e - G θ' e') + G θ' e' * (F θ e - F θ' e')| := by ring_nf
      _ ≤ |F θ e| * |G θ e - G θ' e'| + |G θ' e'| * |F θ e - F θ' e'| := by
          refine (abs_add_le _ _).trans ?_
          rw [abs_mul, abs_mul]
      _ ≤ (c.L * s ^ c.g) * (d.L * s ^ d.p * (‖θ - θ'‖ + ‖e - e'‖))
          + (d.L * s ^ d.g) * (c.L * s ^ c.p * (‖θ - θ'‖ + ‖e - e'‖)) := by
          gcongr
          · exact hG.2 θ θ' e e' hθ hθ'
          · exact hF.2 θ θ' e e' hθ hθ'
      _ = c.L * d.L * (s ^ (c.g + d.p) + s ^ (d.g + c.p)) * (‖θ - θ'‖ + ‖e - e'‖) := by
          rw [pow_add, pow_add]
          ring
      _ ≤ c.L * d.L * (2 * s ^ P) * (‖θ - θ'‖ + ‖e - e'‖) := by
          gcongr
          linarith
      _ = 2 * c.L * d.L * s ^ P * (‖θ - θ'‖ + ‖e - e'‖) := by ring

lemma QPL.finset_sum {k : ℕ} {F : Fin k → Θ → (Fin m → ℝ) → ℝ} (hF : ∀ i, QPL (F i) θ₀ c) :
    QPL (fun θ e => ∑ i, F i θ e) θ₀ (qSum k c) := by
  refine ⟨fun θ e hθ => ?_, fun θ θ' e e' hθ hθ' => ?_⟩
  · calc |∑ i, F i θ e| ≤ ∑ i, |F i θ e| := Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ _i : Fin k, c.L * (1 + ‖e‖) ^ c.g := Finset.sum_le_sum fun i _ => (hF i).1 θ e hθ
      _ = (k : ℝ) * c.L * (1 + ‖e‖) ^ c.g := by simp [mul_assoc]
  · calc |∑ i, F i θ e - ∑ i, F i θ' e'| = |∑ i, (F i θ e - F i θ' e')| := by rw [Finset.sum_sub_distrib]
      _ ≤ ∑ i, |F i θ e - F i θ' e'| := Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ _i : Fin k, c.L * (1 + ‖e‖ + ‖e'‖) ^ c.p * (‖θ - θ'‖ + ‖e - e'‖) :=
          Finset.sum_le_sum fun i _ => (hF i).2 θ θ' e e' hθ hθ'
      _ = (k : ℝ) * c.L * (1 + ‖e‖ + ‖e'‖) ^ c.p * (‖θ - θ'‖ + ‖e - e'‖) := by simp [mul_assoc]

lemma QPL.ite_const (P : Prop) [Decidable P] {F : Θ → (Fin m → ℝ) → ℝ} (hF : QPL F θ₀ c) :
    QPL (fun θ e => if P then F θ e else 0) θ₀ c := by
  by_cases h : P
  · simpa only [h, ite_true] using hF
  · simp only [h, ite_false]
    exact QPL.const (by simpa using hF.L_nonneg) c.p c.g

/-- Reparametrisation by 1-Lipschitz maps of the parameter and of the row, same constants. -/
lemma QPL.comp_lip {Θ' : Type*} [SeminormedAddCommGroup Θ'] {m' : ℕ} {F : Θ → (Fin m → ℝ) → ℝ}
    (hF : QPL F θ₀ c) {g : Θ' → Θ} {θ₀' : Θ'} (hg0 : g θ₀' = θ₀) (hg : ∀ a b, ‖g a - g b‖ ≤ ‖a - b‖)
    {r : (Fin m' → ℝ) → (Fin m → ℝ)} (hr : ∀ a b, ‖r a - r b‖ ≤ ‖a - b‖) (hr0 : ∀ a, ‖r a‖ ≤ ‖a‖) :
    QPL (fun θ e => F (g θ) (r e)) θ₀' c := by
  have h0 := hF.L_nonneg
  have hb : ∀ θ, ‖θ - θ₀'‖ ≤ 1 → ‖g θ - θ₀‖ ≤ 1 := fun θ hθ => by
    rw [← hg0]
    exact (hg θ θ₀').trans hθ
  refine ⟨fun θ e hθ => (hF.1 _ _ (hb θ hθ)).trans ?_, fun θ θ' e e' hθ hθ' => ?_⟩
  · gcongr
    exact hr0 e
  · refine (hF.2 _ _ _ _ (hb θ hθ) (hb θ' hθ')).trans ?_
    gcongr
    · exact hr0 e
    · exact hr0 e'
    · exact hg θ θ'
    · exact hr e e'

/-- A pseudo-Lipschitz function of components with the same constants (`0 ≤ c.L` matters only for J = 0). -/
lemma QPL.comp_pl {J : ℕ} {ψ : (Fin J → ℝ) → ℝ} {Lψ : ℝ} {pψ : ℕ} (hψ : PseudoLipschitz ψ Lψ pψ)
    (h0 : |ψ 0| ≤ Lψ) {F : Fin J → Θ → (Fin m → ℝ) → ℝ} (hc : 0 ≤ c.L) (hF : ∀ j, QPL (F j) θ₀ c) :
    QPL (fun θ e => ψ (fun j => F j θ e)) θ₀ (qComp Lψ pψ c) := by
  have hLψ : 0 ≤ Lψ := (abs_nonneg _).trans h0
  have hnorm : ∀ {θ : Θ}, ‖θ - θ₀‖ ≤ 1 → ∀ e e' : Fin m → ℝ,
      ‖fun j => F j θ e‖ ≤ c.L * (1 + ‖e‖ + ‖e'‖) ^ c.g := fun hθ e e' =>
    (pi_norm_le_iff_of_nonneg (by positivity)).2 fun j => by
      rw [Real.norm_eq_abs]
      exact (hF j).growth_s hθ e e'
  refine ⟨fun θ e hθ => ?_, fun θ θ' e e' hθ hθ' => ?_⟩
  · set P := (1 + ‖e‖) ^ c.g
    set V : Fin J → ℝ := fun j => F j θ e
    have hP : 1 ≤ P := one_le_pow₀ (by linarith [norm_nonneg e])
    have hV : ‖V‖ ≤ c.L * P := by
      have := hnorm hθ e 0
      simpa only [norm_zero, add_zero] using this
    set w := c.L * P
    have hw : 0 ≤ w := by positivity
    have h1 := hψ V 0
    simp only [norm_zero, add_zero, sub_zero] at h1
    have h1' : |ψ V - ψ 0| ≤ Lψ * (1 + w) ^ pψ * w := by
      refine h1.trans ?_
      gcongr
    have hbase : 1 + w ≤ (1 + 2 * c.L) * P := by nlinarith
    calc |ψ V| ≤ |ψ 0| + |ψ V - ψ 0| := by simpa using abs_add_le (ψ 0) (ψ V - ψ 0)
      _ ≤ Lψ * (1 + (1 + w) ^ pψ * w) := by nlinarith
      _ ≤ Lψ * (1 + w) ^ (pψ + 1) := by
          gcongr
          have : (1 : ℝ) ≤ (1 + w) ^ pψ := one_le_pow₀ (by linarith)
          rw [pow_succ]
          nlinarith
      _ ≤ Lψ * ((1 + 2 * c.L) * P) ^ (pψ + 1) := by gcongr
      _ = Lψ * (1 + 2 * c.L) ^ (pψ + 1) * (1 + ‖e‖) ^ (c.g * (pψ + 1)) := by
          rw [mul_pow, ← pow_mul]
          ring
  · set s := 1 + ‖e‖ + ‖e'‖
    have hs : 1 ≤ s := Programs.one_le_s e e'
    have hd : 0 ≤ ‖θ - θ'‖ + ‖e - e'‖ := by positivity
    set V : Fin J → ℝ := fun j => F j θ e
    set V' : Fin J → ℝ := fun j => F j θ' e'
    have hsg : 1 ≤ s ^ c.g := one_le_pow₀ hs
    have hdiff : ‖V - V'‖ ≤ c.L * s ^ c.p * (‖θ - θ'‖ + ‖e - e'‖) :=
      (pi_norm_le_iff_of_nonneg (by positivity)).2 fun j => by
        rw [Pi.sub_apply, Real.norm_eq_abs]
        exact (hF j).2 θ θ' e e' hθ hθ'
    have hV := hnorm hθ e e'
    have hV' : ‖V'‖ ≤ c.L * s ^ c.g := by
      have := hnorm hθ' e' e
      rwa [show 1 + ‖e'‖ + ‖e‖ = s by ring] at this
    have hbase : 1 + ‖V‖ + ‖V'‖ ≤ (1 + 2 * c.L) * s ^ c.g := by nlinarith
    calc |ψ V - ψ V'| ≤ Lψ * (1 + ‖V‖ + ‖V'‖) ^ pψ * ‖V - V'‖ := hψ V V'
      _ ≤ Lψ * ((1 + 2 * c.L) * s ^ c.g) ^ pψ * (c.L * s ^ c.p * (‖θ - θ'‖ + ‖e - e'‖)) := by
          gcongr
      _ = (Lψ * (1 + 2 * c.L) ^ pψ * c.L) * s ^ (c.g * pψ + c.p) * (‖θ - θ'‖ + ‖e - e'‖) := by
          rw [mul_pow, ← pow_mul, pow_add]
          ring
      _ ≤ (Lψ * (1 + 2 * c.L) ^ pψ * (1 + 2 * c.L)) * s ^ (c.g * pψ + c.p) * (‖θ - θ'‖ + ‖e - e'‖) := by
          gcongr
          linarith
      _ = Lψ * (1 + 2 * c.L) ^ (pψ + 1) * s ^ (c.g * pψ + c.p) * (‖θ - θ'‖ + ‖e - e'‖) := by
          rw [pow_succ]
          ring

/-- A Lipschitz function g (|g 0| ≤ κ) of F. -/
lemma QPL.comp_lip1 {g : ℝ → ℝ} {κ : ℝ} (hg : ∀ x y, |g x - g y| ≤ κ * |x - y|) (h0 : |g 0| ≤ κ)
    {F : Θ → (Fin m → ℝ) → ℝ} (hF : QPL F θ₀ c) : QPL (fun θ e => g (F θ e)) θ₀ (qLip κ c) := by
  have hκ : 0 ≤ κ := (abs_nonneg _).trans h0
  have hψ : PseudoLipschitz (fun v : Fin 1 → ℝ => g (v 0)) κ 0 := fun u u' => by
    simp only [pow_zero, mul_one]
    refine (hg _ _).trans (mul_le_mul_of_nonneg_left ?_ hκ)
    have := norm_le_pi_norm (u - u') 0
    rwa [Pi.sub_apply, Real.norm_eq_abs] at this
  exact QPL.comp_pl hψ h0 (F := fun _ => F) hF.L_nonneg fun _ => hF

end Calculus

end TensorEngine.RatesGen
