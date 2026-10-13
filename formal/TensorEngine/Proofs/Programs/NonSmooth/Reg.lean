/- Local regularity (`LocReg`): the weakening of `LocPL` (pseudo-Lipschitz in (parameter, row) near θ₀) that
   survives unit steps. F(θ, e) is LocReg at θ₀ when F(θ₀, ·) is measurable, F has polynomial growth near θ₀, and
   |F(θ, e) − F(θ₀, e)| ≤ D_j(e) whenever ‖θ − θ₀‖ ≤ 1/(j + 1), with envelopes D_j measurable, polynomially bounded
   and → 0 for a.e. row under N(0, I). Pseudo-Lipschitz (LocPL) functions are LocReg (`LocReg.of_locPL`); LocReg is
   closed under pseudo-Lipschitz maps (`LocReg.comp_pl`) and under the unit step of a function whose value at θ₀ has
   no atom at 0 (`LocReg.step`: |1[F > 0] − 1[F₀ > 0]| ≤ 1[|F₀| ≤ D_j] → 0 a.e.), hence under the evaluation of a
   piecewise expression whose kinks have no atom (`LocReg.eval`). The law of large numbers with a random parameter
   holds for LocReg functions (`RegLLN.lean`). -/
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.NonSmooth.Defs
import TensorEngine.Proofs.Programs.General.X.MRowCvp
import TensorEngine.Proofs.Programs.Kernel

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.GenX.NonSmooth

open Limits (PseudoLipschitz)

variable {Θ : Type*} [SeminormedAddCommGroup Θ]

/-- **Local regularity at θ₀** (relative to the standard Gaussian law of the row). -/
def LocReg {K : ℕ} (F : Θ → (Fin K → ℝ) → ℝ) (θ₀ : Θ) : Prop :=
  Measurable (F θ₀) ∧ ∃ (C : ℝ) (p : ℕ) (D : ℕ → (Fin K → ℝ) → ℝ), 0 ≤ C ∧
    (∀ θ e, ‖θ - θ₀‖ ≤ 1 → |F θ e| ≤ C * (1 + ‖e‖) ^ p) ∧
    (∀ j, Measurable (D j)) ∧
    (∀ j e, |D j e| ≤ C * (1 + ‖e‖) ^ p) ∧
    (∀ (j : ℕ) θ e, ‖θ - θ₀‖ ≤ 1 / ((j : ℝ) + 1) → |F θ e - F θ₀ e| ≤ D j e) ∧
    (∀ᵐ e ∂(stdPi K), Tendsto (fun j => D j e) atTop (𝓝 0))

section Basic

variable {K : ℕ} {θ₀ : Θ}

lemma one_le_one_add_norm (e : Fin K → ℝ) : (1 : ℝ) ≤ 1 + ‖e‖ := by linarith [norm_nonneg e]

/-- Monotonicity of the polynomial bound in its constant and its degree. -/
lemma bnd_mono (e : Fin K → ℝ) {C C' : ℝ} {p p' : ℕ} (h0 : 0 ≤ C) (hC : C ≤ C') (hp : p ≤ p') :
    C * (1 + ‖e‖) ^ p ≤ C' * (1 + ‖e‖) ^ p' :=
  mul_le_mul hC (pow_le_pow_right₀ (one_le_one_add_norm e) hp) (by positivity) (h0.trans hC)

lemma inv_succ_le_one (j : ℕ) : 1 / ((j : ℝ) + 1) ≤ 1 := by
  rw [div_le_one (by positivity)]
  linarith [Nat.cast_nonneg (α := ℝ) j]

/-- Constructor with separate constants for the growth and for the envelopes. -/
lemma LocReg.mk' {F : Θ → (Fin K → ℝ) → ℝ} (hm : Measurable (F θ₀)) {C1 C2 : ℝ} {p1 p2 : ℕ}
    (D : ℕ → (Fin K → ℝ) → ℝ) (hC1 : 0 ≤ C1) (hC2 : 0 ≤ C2)
    (hg : ∀ θ e, ‖θ - θ₀‖ ≤ 1 → |F θ e| ≤ C1 * (1 + ‖e‖) ^ p1)
    (hDm : ∀ j, Measurable (D j)) (hDb : ∀ j e, |D j e| ≤ C2 * (1 + ‖e‖) ^ p2)
    (hD : ∀ (j : ℕ) θ e, ‖θ - θ₀‖ ≤ 1 / ((j : ℝ) + 1) → |F θ e - F θ₀ e| ≤ D j e)
    (hlim : ∀ᵐ e ∂(stdPi K), Tendsto (fun j => D j e) atTop (𝓝 0)) : LocReg F θ₀ :=
  ⟨hm, C1 + C2, p1 + p2, D, by positivity,
    fun θ e hθ => (hg θ e hθ).trans (bnd_mono e hC1 (by linarith) (Nat.le_add_right _ _)), hDm,
    fun j e => (hDb j e).trans (bnd_mono e hC2 (by linarith) (Nat.le_add_left _ _)), hD, hlim⟩

lemma LocReg.congr {F G : Θ → (Fin K → ℝ) → ℝ} (h : ∀ θ e, F θ e = G θ e) (hF : LocReg F θ₀) :
    LocReg G θ₀ := by
  have : F = G := funext fun θ => funext fun e => h θ e
  exact this ▸ hF

/-- Pseudo-Lipschitz in (parameter, row) near θ₀ implies locally regular. -/
lemma LocReg.of_locPL {F : Θ → (Fin K → ℝ) → ℝ} (hF : Programs.LocPL F θ₀) : LocReg F θ₀ := by
  obtain ⟨L, p, hL, h⟩ := hF.abs
  obtain ⟨C, q, hC, hg⟩ := hF.growth
  refine LocReg.mk' (Programs.LocPL.continuous_at₀ hF).measurable
    (fun j e => L * 2 ^ p * (1 + ‖e‖) ^ p * (1 / ((j : ℝ) + 1))) hC (C2 := L * 2 ^ p) (p2 := p)
    (by positivity) hg (fun j => by fun_prop) (fun j e => ?_) (fun (j : ℕ) θ e hθ => ?_) (ae_of_all _ fun e => ?_)
  · rw [abs_of_nonneg (by positivity)]
    calc L * 2 ^ p * (1 + ‖e‖) ^ p * (1 / ((j : ℝ) + 1)) ≤ L * 2 ^ p * (1 + ‖e‖) ^ p * 1 := by
          gcongr
          exact inv_succ_le_one j
      _ = L * 2 ^ p * (1 + ‖e‖) ^ p := mul_one _
  · have h1 := h θ θ₀ e e (hθ.trans (inv_succ_le_one j)) (by simp)
    simp only [sub_self, norm_zero, add_zero] at h1
    refine h1.trans ?_
    have hs : 1 + ‖e‖ + ‖e‖ ≤ 2 * (1 + ‖e‖) := by linarith
    calc L * (1 + ‖e‖ + ‖e‖) ^ p * ‖θ - θ₀‖ ≤ L * (2 * (1 + ‖e‖)) ^ p * (1 / ((j : ℝ) + 1)) := by
          gcongr
      _ = L * 2 ^ p * (1 + ‖e‖) ^ p * (1 / ((j : ℝ) + 1)) := by rw [mul_pow]; ring
  · have : Tendsto (fun j : ℕ => 1 / ((j : ℝ) + 1)) atTop (𝓝 0) := tendsto_one_div_add_atTop_nhds_zero_nat
    simpa using this.const_mul (L * 2 ^ p * (1 + ‖e‖) ^ p)

lemma LocReg.const (c : ℝ) : LocReg (K := K) (fun (_ : Θ) _ => c) θ₀ :=
  LocReg.of_locPL (Programs.LocPL.const c)

lemma LocReg.param {f : Θ → ℝ} (hf : ∀ θ θ', |f θ - f θ'| ≤ ‖θ - θ'‖) :
    LocReg (K := K) (fun θ _ => f θ) θ₀ :=
  LocReg.of_locPL (Programs.LocPL.param hf)

lemma LocReg.of_pl {ψ : (Fin K → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hψ : PseudoLipschitz ψ L p) :
    LocReg (fun (_ : Θ) e => ψ e) θ₀ :=
  LocReg.of_locPL (Programs.LocPL.of_pl hψ)

lemma LocReg.ite_const (P : Prop) [Decidable P] {F : Θ → (Fin K → ℝ) → ℝ} (hF : LocReg F θ₀) :
    LocReg (fun θ e => if P then F θ e else 0) θ₀ := by
  by_cases h : P
  · simp only [h, if_true]
    exact hF
  · simp only [h, if_false]
    exact LocReg.const 0

end Basic

/-! ### Pseudo-Lipschitz maps of LocReg functions -/

section CompPL

variable {K : ℕ} {θ₀ : Θ}

lemma norm_le_sum_abs {r : ℕ} (v : Fin r → ℝ) : ‖v‖ ≤ ∑ i, |v i| :=
  (pi_norm_le_iff_of_nonneg (by positivity)).2 fun i => by
    rw [Real.norm_eq_abs]
    exact single_le_sum (f := fun i => |v i|) (fun i _ => abs_nonneg _) (mem_univ i)

/-- **A pseudo-Lipschitz function of finitely many LocReg functions is LocReg.** -/
lemma LocReg.comp_pl {r : ℕ} {g : (Fin r → ℝ) → ℝ} {Lg : ℝ} {pg : ℕ} (hg : PseudoLipschitz g Lg pg)
    {F : Fin r → Θ → (Fin K → ℝ) → ℝ} (hF : ∀ i, LocReg (F i) θ₀) :
    LocReg (fun θ e => g (fun i => F i θ e)) θ₀ := by
  choose hm C p D hC hgr hDm hDb hD hlim using hF
  set Ca := ∑ i, C i with hCa
  set P := ∑ i, p i with hP
  have hCa0 : 0 ≤ Ca := sum_nonneg fun i _ => hC i
  have hCi : ∀ i, C i ≤ Ca := fun i => single_le_sum (f := C) (fun i _ => hC i) (mem_univ i)
  have hpi : ∀ i, p i ≤ P := fun i => single_le_sum (f := p) (fun _ _ => Nat.zero_le _) (mem_univ i)
  -- the vector of values is polynomially bounded near θ₀
  have hV : ∀ θ e, ‖θ - θ₀‖ ≤ 1 → ‖fun i => F i θ e‖ ≤ Ca * (1 + ‖e‖) ^ P := fun θ e hθ =>
    (pi_norm_le_iff_of_nonneg (by positivity)).2 fun i => by
      rw [Real.norm_eq_abs]
      exact (hgr i θ e hθ).trans (bnd_mono e (hC i) (hCi i) (hpi i))
  set A : ℝ := |Lg| * (1 + 2 * Ca) ^ pg with hA
  have hA0 : 0 ≤ A := by positivity
  set D' : ℕ → (Fin K → ℝ) → ℝ := fun j e => A * (1 + ‖e‖) ^ (P * pg) * ∑ i, |D i j e| with hD'
  refine LocReg.mk' (C1 := (|g 0| + |Lg|) * (1 + Ca) ^ (pg + 1)) (p1 := P * (pg + 1))
    (C2 := A * Ca * r) (p2 := P * pg + P) ?_ D' (by positivity) (by positivity) ?_ ?_ ?_ ?_ ?_
  · exact hg.continuous.measurable.comp (measurable_pi_iff.2 hm)
  · intro θ e hθ
    have h1 : 1 + ‖fun i => F i θ e‖ ≤ (1 + Ca) * (1 + ‖e‖) ^ P := by
      have := hV θ e hθ
      have : (1 : ℝ) ≤ (1 + ‖e‖) ^ P := one_le_pow₀ (one_le_one_add_norm e)
      nlinarith
    calc |g (fun i => F i θ e)| ≤ (|g 0| + |Lg|) * (1 + ‖fun i => F i θ e‖) ^ (pg + 1) := hg.growth _
      _ ≤ (|g 0| + |Lg|) * ((1 + Ca) * (1 + ‖e‖) ^ P) ^ (pg + 1) := by gcongr
      _ = (|g 0| + |Lg|) * (1 + Ca) ^ (pg + 1) * (1 + ‖e‖) ^ (P * (pg + 1)) := by
          rw [mul_pow, ← pow_mul]; ring
  · intro j
    exact measurable_const.mul (by fun_prop) |>.mul (Finset.measurable_sum _ fun i _ => (hDm i j).abs)
  · intro j e
    have hsum : ∑ i, |D i j e| ≤ Ca * r * (1 + ‖e‖) ^ P := by
      calc ∑ i, |D i j e| ≤ ∑ _i : Fin r, Ca * (1 + ‖e‖) ^ P :=
            sum_le_sum fun i _ => (hDb i j e).trans (bnd_mono e (hC i) (hCi i) (hpi i))
        _ = Ca * r * (1 + ‖e‖) ^ P := by simp; ring
    rw [hD', abs_of_nonneg (by positivity)]
    calc A * (1 + ‖e‖) ^ (P * pg) * ∑ i, |D i j e| ≤ A * (1 + ‖e‖) ^ (P * pg) * (Ca * r * (1 + ‖e‖) ^ P) := by
          gcongr
      _ = A * Ca * r * (1 + ‖e‖) ^ (P * pg + P) := by rw [pow_add]; ring
  · intro (j : ℕ) θ e hθ
    have hθ1 : ‖θ - θ₀‖ ≤ 1 := hθ.trans (inv_succ_le_one j)
    have hb : 1 + ‖fun i => F i θ e‖ + ‖fun i => F i θ₀ e‖ ≤ (1 + 2 * Ca) * (1 + ‖e‖) ^ P := by
      have := hV θ e hθ1
      have := hV θ₀ e (by simp)
      have : (1 : ℝ) ≤ (1 + ‖e‖) ^ P := one_le_pow₀ (one_le_one_add_norm e)
      nlinarith
    have hd : ‖(fun i => F i θ e) - fun i => F i θ₀ e‖ ≤ ∑ i, |D i j e| :=
      (norm_le_sum_abs _).trans (sum_le_sum fun i _ => (hD i j θ e hθ).trans (le_abs_self _))
    calc |g (fun i => F i θ e) - g (fun i => F i θ₀ e)|
        ≤ |Lg| * (1 + ‖fun i => F i θ e‖ + ‖fun i => F i θ₀ e‖) ^ pg
            * ‖(fun i => F i θ e) - fun i => F i θ₀ e‖ := hg.abs_const _ _
      _ ≤ |Lg| * ((1 + 2 * Ca) * (1 + ‖e‖) ^ P) ^ pg * ∑ i, |D i j e| := by gcongr
      _ = D' j e := by rw [hD', hA, mul_pow, ← pow_mul]; ring
  · have hall : ∀ᵐ e ∂(stdPi K), ∀ i, Tendsto (fun j => D i j e) atTop (𝓝 0) := ae_all_iff.2 hlim
    filter_upwards [hall] with e he
    have hs : Tendsto (fun j => ∑ i, |D i j e|) atTop (𝓝 (∑ _i : Fin r, |(0 : ℝ)|)) :=
      tendsto_finset_sum _ fun i _ => (he i).abs
    simp only [abs_zero, sum_const_zero] at hs
    simpa using hs.const_mul (A * (1 + ‖e‖) ^ (P * pg))

lemma pl_add2 : PseudoLipschitz (fun v : Fin 2 → ℝ => v 0 + v 1) 2 0 := by
  intro u u'
  simp only [pow_zero, mul_one]
  have h0 : |u 0 - u' 0| ≤ ‖u - u'‖ := by
    simpa [Real.norm_eq_abs] using norm_le_pi_norm (u - u') 0
  have h1 : |u 1 - u' 1| ≤ ‖u - u'‖ := by
    simpa [Real.norm_eq_abs] using norm_le_pi_norm (u - u') 1
  calc |u 0 + u 1 - (u' 0 + u' 1)| = |(u 0 - u' 0) + (u 1 - u' 1)| := by ring_nf
    _ ≤ |u 0 - u' 0| + |u 1 - u' 1| := abs_add_le _ _
    _ ≤ 2 * ‖u - u'‖ := by linarith

lemma pl_mul2 : ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (fun v : Fin 2 → ℝ => v 0 * v 1) L p :=
  ⟨_, _, Programs.PseudoLipschitz.mul' (pseudoLipschitz_coord 0) (pseudoLipschitz_coord 1)⟩

lemma LocReg.add {F G : Θ → (Fin K → ℝ) → ℝ} (hF : LocReg F θ₀) (hG : LocReg G θ₀) :
    LocReg (fun θ e => F θ e + G θ e) θ₀ := by
  have h := LocReg.comp_pl pl_add2 (F := ![F, G]) (fun i => by fin_cases i <;> assumption)
  exact h.congr fun θ e => by simp

lemma LocReg.mul {F G : Θ → (Fin K → ℝ) → ℝ} (hF : LocReg F θ₀) (hG : LocReg G θ₀) :
    LocReg (fun θ e => F θ e * G θ e) θ₀ := by
  obtain ⟨L, p, hp⟩ := pl_mul2
  have h := LocReg.comp_pl hp (F := ![F, G]) (fun i => by fin_cases i <;> assumption)
  exact h.congr fun θ e => by simp

lemma LocReg.sub {F G : Θ → (Fin K → ℝ) → ℝ} (hF : LocReg F θ₀) (hG : LocReg G θ₀) :
    LocReg (fun θ e => F θ e - G θ e) θ₀ :=
  (hF.add ((LocReg.const (-1)).mul hG)).congr fun θ e => by ring

lemma LocReg.finset_sum {ι : Type*} (S : Finset ι) {F : ι → Θ → (Fin K → ℝ) → ℝ}
    (hF : ∀ i ∈ S, LocReg (F i) θ₀) : LocReg (fun θ e => ∑ i ∈ S, F i θ e) θ₀ := by
  classical
  induction S using Finset.induction_on with
  | empty => simpa using LocReg.const (K := K) (θ₀ := θ₀) 0
  | insert j S hj ih =>
      simp_rw [Finset.sum_insert hj]
      exact (hF j (Finset.mem_insert_self j S)).add (ih fun i hi => hF i (Finset.mem_insert_of_mem hi))

end CompPL

/-! ### Unit steps -/

section Step

variable {K : ℕ} {θ₀ : Θ}

lemma measurable_heav : Measurable heav := by
  unfold heav
  exact Measurable.ite measurableSet_Ioi measurable_const measurable_const

lemma abs_heav_le (x : ℝ) : |heav x| ≤ 1 := by
  unfold heav
  split_ifs <;> simp

lemma abs_heav_sub_le (x y : ℝ) : |heav x - heav y| ≤ 1 := by
  unfold heav
  split_ifs <;> simp

/-- The step does not change between two points closer to each other than the second is to 0. -/
lemma heav_eq_of_lt {x y : ℝ} (h : |x - y| < |y|) : heav x = heav y := by
  unfold heav
  rcases lt_trichotomy y 0 with hy | hy | hy
  · rw [abs_of_neg hy] at h
    have : x < 0 := by
      have := le_abs_self (x - y)
      linarith
    rw [if_neg (by linarith), if_neg (by linarith)]
  · rw [hy, abs_zero] at h
    exact absurd h (not_lt.mpr (abs_nonneg _))
  · rw [abs_of_pos hy] at h
    have : 0 < x := by
      have := neg_abs_le (x - y)
      linarith
    rw [if_pos this, if_pos hy]

/-- **The unit step of a LocReg function whose value at θ₀ has no atom at 0 is LocReg.** -/
lemma LocReg.step {F : Θ → (Fin K → ℝ) → ℝ} (hF : LocReg F θ₀) (h0 : stdPi K {e | F θ₀ e = 0} = 0) :
    LocReg (fun θ e => heav (F θ e)) θ₀ := by
  obtain ⟨hm, C, p, D, hC, hgr, hDm, hDb, hD, hlim⟩ := hF
  refine LocReg.mk' (C1 := 1) (p1 := 0) (C2 := 1) (p2 := 0) (measurable_heav.comp hm)
    (fun j e => if |F θ₀ e| ≤ D j e then 1 else 0) zero_le_one zero_le_one
    (fun θ e _ => by simpa using abs_heav_le (F θ e)) (fun j => ?_) (fun j e => ?_) (fun (j : ℕ) θ e hθ => ?_) ?_
  · exact Measurable.ite (measurableSet_le hm.abs (hDm j)) measurable_const measurable_const
  · simp only [pow_zero, mul_one]
    split_ifs <;> simp
  · split_ifs with h
    · exact abs_heav_sub_le _ _
    · have hlt : |F θ e - F θ₀ e| < |F θ₀ e| := (hD j θ e hθ).trans_lt (not_le.mp h)
      rw [heav_eq_of_lt hlt, sub_self, abs_zero]
  · have hne : ∀ᵐ e ∂(stdPi K), F θ₀ e ≠ 0 := by
      rw [ae_iff]
      simpa using h0
    filter_upwards [hne, hlim] with e he hl
    have hpos : 0 < |F θ₀ e| := abs_pos.mpr he
    have hev : ∀ᶠ j in atTop, D j e < |F θ₀ e| := hl.eventually (gt_mem_nhds hpos)
    refine tendsto_const_nhds.congr' (hev.mono fun j hj => ?_)
    exact (if_neg (not_le.mpr hj)).symm

end Step

/-! ### Reparametrisation -/

/-- Reparametrise the parameter by a 1-Lipschitz map and the row by a measurable norm-nonincreasing map that
    carries the standard Gaussian law to the standard Gaussian law (e.g. dropping the last coordinate). -/
lemma LocReg.comp_map {Θ' : Type*} [SeminormedAddCommGroup Θ'] {K K' : ℕ} {F : Θ → (Fin K → ℝ) → ℝ} {θ₀ : Θ}
    (hF : LocReg F θ₀) {g : Θ' → Θ} {θ₀' : Θ'} (hg0 : g θ₀' = θ₀) (hg : ∀ a b, ‖g a - g b‖ ≤ ‖a - b‖)
    {r : (Fin K' → ℝ) → (Fin K → ℝ)} (hr : Measurable r) (hr0 : ∀ a, ‖r a‖ ≤ ‖a‖)
    (hmap : (stdPi K').map r = stdPi K) : LocReg (fun θ e => F (g θ) (r e)) θ₀' := by
  obtain ⟨hm, C, p, D, hC, hgr, hDm, hDb, hD, hlim⟩ := hF
  have hball : ∀ θ, ‖g θ - θ₀‖ ≤ ‖θ - θ₀'‖ := fun θ => by rw [← hg0]; exact hg θ θ₀'
  have hpow : ∀ e, C * (1 + ‖r e‖) ^ p ≤ C * (1 + ‖e‖) ^ p := fun e => by
    gcongr
    exact hr0 e
  refine ⟨?_, C, p, fun j e => D j (r e), hC, fun θ e hθ => (hgr _ _ ((hball θ).trans hθ)).trans (hpow e),
    fun j => (hDm j).comp hr, fun j e => (hDb j (r e)).trans (hpow e), fun j θ e hθ => ?_, ?_⟩
  · show Measurable fun e => F (g θ₀') (r e)
    rw [hg0]
    exact hm.comp hr
  · have := hD j (g θ) (r e) ((hball θ).trans hθ)
    simpa [hg0] using this
  · rw [← hmap] at hlim
    exact ae_of_ae_map hr.aemeasurable hlim

/-! ### Piecewise expressions -/

section Eval

variable {K : ℕ} {θ₀ : Θ} {d : ℕ}

lemma PExpr.measurable_eval : ∀ (e : PExpr d), e.WF → Measurable e.eval
  | .var j, _ => measurable_pi_apply j
  | .comp g args, h => by
      obtain ⟨⟨L, p, hg⟩, ha⟩ := h
      exact hg.continuous.measurable.comp (measurable_pi_iff.2 fun i => PExpr.measurable_eval (args i) (ha i))
  | .step κ, h => measurable_heav.comp (PExpr.measurable_eval κ h)

/-- **Evaluating a well-formed piecewise expression at LocReg arguments is LocReg** when its kinks have no atom at
    θ₀. -/
theorem LocReg.eval {u : Fin d → Θ → (Fin K → ℝ) → ℝ} (hu : ∀ i, LocReg (u i) θ₀) :
    ∀ (ex : PExpr d), ex.WF → ex.NoKinkAtom (stdPi K) (fun e i => u i θ₀ e) →
      LocReg (fun θ e => ex.eval (fun i => u i θ e)) θ₀
  | .var j, _, _ => hu j
  | .comp g args, h, hk => by
      obtain ⟨⟨L, p, hg⟩, ha⟩ := h
      exact LocReg.comp_pl hg (F := fun i θ e => (args i).eval (fun i' => u i' θ e))
        fun i => LocReg.eval hu (args i) (ha i) (hk i)
  | .step κ, h, hk => LocReg.step (LocReg.eval hu κ h hk.1) hk.2

/-- Transport of the no-atom condition along a measure-preserving map. -/
theorem PExpr.noKinkAtom_comp {Ω Ω' : Type*} [MeasurableSpace Ω] [MeasurableSpace Ω'] {μ : Measure Ω}
    {μ' : Measure Ω'} {f : Ω' → Ω} (hf : Measurable f) (hmap : μ'.map f = μ) {u : Ω → Fin d → ℝ}
    (hu : Measurable u) : ∀ (ex : PExpr d), ex.WF → (ex.NoKinkAtom μ' (u ∘ f) ↔ ex.NoKinkAtom μ u)
  | .var _, _ => Iff.rfl
  | .comp _ args, h => forall_congr' fun i => PExpr.noKinkAtom_comp hf hmap hu (args i) (h.2 i)
  | .step κ, h => by
      have hS : MeasurableSet {ω | κ.eval (u ω) = 0} :=
        (PExpr.measurable_eval κ h).comp hu (measurableSet_singleton 0)
      have e : μ' {ω | κ.eval ((u ∘ f) ω) = 0} = μ {ω | κ.eval (u ω) = 0} := by
        rw [← hmap, Measure.map_apply hf hS]
        rfl
      exact and_congr (PExpr.noKinkAtom_comp hf hmap hu κ h) (by rw [e])

end Eval

end TensorEngine.Programs.GenX.NonSmooth
