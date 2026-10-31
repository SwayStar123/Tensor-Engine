/- Further `QPL` combinators of `Defs.lean`: a function regular in moments (the parameter) and row composed with
   row components (`qCompQ`), a bounded Lipschitz function (`qBdd`), and a sum over a subset of bounded size. -/
import TensorEngine.Proofs.RatesGeneral.Reg

noncomputable section

namespace TensorEngine.RatesGen

lemma qCompQ_mono {c c' x x' : QC} (hc0 : 0 ≤ c.L) (hx0 : 0 ≤ x.L) (hc : c ≤ c') (hx : x ≤ x') :
    qCompQ c x ≤ qCompQ c' x' := by
  have hx0' : 0 ≤ x'.L := hx0.trans hx.1
  refine ⟨?_, Nat.add_le_add (Nat.mul_le_mul hx.2.2 hc.2.1) hx.2.1, Nat.mul_le_mul hx.2.2 hc.2.2⟩
  have h1 : 1 ≤ 1 + 2 * x'.L := by linarith
  have hE : max (c.p + 1) c.g ≤ max (c'.p + 1) c'.g := max_le_max (by have := hc.2.1; omega) hc.2.2
  have h2 : (1 + 2 * x.L) ^ max (c.p + 1) c.g ≤ (1 + 2 * x'.L) ^ max (c'.p + 1) c'.g :=
    (pow_le_pow_left₀ (by linarith) (by linarith [hx.1]) _).trans (pow_le_pow_right₀ h1 hE)
  exact mul_le_mul hc.1 h2 (by positivity) (hc0.trans hc.1)

lemma qBdd_mono {κ κ' : ℝ} {x x' : QC} (h0 : 0 ≤ κ) (hx0 : 0 ≤ x.L) (hκ : κ ≤ κ') (hx : x ≤ x') :
    qBdd κ x ≤ qBdd κ' x' :=
  ⟨mul_le_mul hκ (by linarith [hx.1]) (by linarith) (h0.trans hκ), hx.2.1, le_rfl⟩

section Calculus

variable {Θ : Type*} [SeminormedAddCommGroup Θ] {m : ℕ} {θ₀ : Θ}

/-- φ(m(θ), (F_j(θ, e))_j) for φ regular (constants c) in the moments m, within 1 of m₀ = m(θ₀), and in the
    row u, every component F_j with constants x, m 1-Lipschitz in θ. -/
lemma QPL.comp_qpl {a J : ℕ} {φ : (Fin a → ℝ) → (Fin J → ℝ) → ℝ} {m₀ : Fin a → ℝ} {c x : QC}
    (hφ : QPL φ m₀ c) (hx : 0 ≤ x.L) {F : Fin J → Θ → (Fin m → ℝ) → ℝ} (hF : ∀ j, QPL (F j) θ₀ x)
    {mf : Θ → (Fin a → ℝ)} (hmf : ∀ θ θ', ‖mf θ - mf θ'‖ ≤ ‖θ - θ'‖) (hm0 : mf θ₀ = m₀) :
    QPL (fun θ e => φ (mf θ) (fun j => F j θ e)) θ₀ (qCompQ c x) := by
  have hc : 0 ≤ c.L := hφ.L_nonneg
  have hb : ∀ θ, ‖θ - θ₀‖ ≤ 1 → ‖mf θ - m₀‖ ≤ 1 := fun θ hθ => by
    rw [← hm0]
    exact (hmf θ θ₀).trans hθ
  have hnorm : ∀ {θ : Θ}, ‖θ - θ₀‖ ≤ 1 → ∀ e e' : Fin m → ℝ,
      ‖fun j => F j θ e‖ ≤ x.L * (1 + ‖e‖ + ‖e'‖) ^ x.g := fun hθ e e' =>
    (pi_norm_le_iff_of_nonneg (by positivity)).2 fun j => by
      rw [Real.norm_eq_abs]
      exact (hF j).growth_s hθ e e'
  refine ⟨fun θ e hθ => ?_, fun θ θ' e e' hθ hθ' => ?_⟩
  · set P := (1 + ‖e‖) ^ x.g
    set V : Fin J → ℝ := fun j => F j θ e
    have hP : 1 ≤ P := one_le_pow₀ (by linarith [norm_nonneg e])
    have hV : ‖V‖ ≤ x.L * P := by
      have := hnorm hθ e 0
      simpa only [norm_zero, add_zero] using this
    have hbase : 1 + ‖V‖ ≤ (1 + 2 * x.L) * P := by nlinarith
    have hbase0 : 0 ≤ 1 + ‖V‖ := by positivity
    have hE : (1 + 2 * x.L) ^ c.g ≤ (1 + 2 * x.L) ^ max (c.p + 1) c.g :=
      pow_le_pow_right₀ (by linarith) (le_max_right _ _)
    calc |φ (mf θ) V| ≤ c.L * (1 + ‖V‖) ^ c.g := hφ.1 _ _ (hb θ hθ)
      _ ≤ c.L * ((1 + 2 * x.L) * P) ^ c.g := by gcongr
      _ = c.L * (1 + 2 * x.L) ^ c.g * (1 + ‖e‖) ^ (x.g * c.g) := by
          rw [mul_pow, ← pow_mul]
          ring
      _ ≤ c.L * (1 + 2 * x.L) ^ max (c.p + 1) c.g * (1 + ‖e‖) ^ (x.g * c.g) := by gcongr
  · set s := 1 + ‖e‖ + ‖e'‖
    have hs : 1 ≤ s := Programs.one_le_s e e'
    have hd : 0 ≤ ‖θ - θ'‖ + ‖e - e'‖ := by positivity
    set V : Fin J → ℝ := fun j => F j θ e
    set V' : Fin J → ℝ := fun j => F j θ' e'
    have hdiff : ‖V - V'‖ ≤ x.L * s ^ x.p * (‖θ - θ'‖ + ‖e - e'‖) :=
      (pi_norm_le_iff_of_nonneg (by positivity)).2 fun j => by
        rw [Pi.sub_apply, Real.norm_eq_abs]
        exact (hF j).2 θ θ' e e' hθ hθ'
    have hV := hnorm hθ e e'
    have hV' : ‖V'‖ ≤ x.L * s ^ x.g := by
      have := hnorm hθ' e' e
      rwa [show 1 + ‖e'‖ + ‖e‖ = s by ring] at this
    have hsg : 1 ≤ s ^ x.g := one_le_pow₀ hs
    have hsp : 1 ≤ s ^ x.p := one_le_pow₀ hs
    have hbase : 1 + ‖V‖ + ‖V'‖ ≤ (1 + 2 * x.L) * s ^ x.g := by nlinarith
    have hsum : ‖mf θ - mf θ'‖ + ‖V - V'‖ ≤ (1 + 2 * x.L) * s ^ x.p * (‖θ - θ'‖ + ‖e - e'‖) := by
      have h1 := hmf θ θ'
      nlinarith [norm_nonneg (θ - θ'), norm_nonneg (e - e'), mul_nonneg hx (norm_nonneg (θ - θ')),
        mul_nonneg hx (norm_nonneg (e - e')), mul_nonneg (mul_nonneg hx (sub_nonneg.2 hsp)) hd]
    have hE : (1 + 2 * x.L) ^ (c.p + 1) ≤ (1 + 2 * x.L) ^ max (c.p + 1) c.g :=
      pow_le_pow_right₀ (by linarith) (le_max_left _ _)
    calc |φ (mf θ) V - φ (mf θ') V'|
        ≤ c.L * (1 + ‖V‖ + ‖V'‖) ^ c.p * (‖mf θ - mf θ'‖ + ‖V - V'‖) := hφ.2 _ _ _ _ (hb θ hθ) (hb θ' hθ')
      _ ≤ c.L * ((1 + 2 * x.L) * s ^ x.g) ^ c.p * ((1 + 2 * x.L) * s ^ x.p * (‖θ - θ'‖ + ‖e - e'‖)) := by
          gcongr
      _ = c.L * (1 + 2 * x.L) ^ (c.p + 1) * s ^ (x.g * c.p + x.p) * (‖θ - θ'‖ + ‖e - e'‖) := by
          rw [mul_pow, ← pow_mul, pow_add, pow_succ]
          ring
      _ ≤ c.L * (1 + 2 * x.L) ^ max (c.p + 1) c.g * s ^ (x.g * c.p + x.p) * (‖θ - θ'‖ + ‖e - e'‖) := by
          gcongr

/-- A bounded Lipschitz function of F (growth degree 0). -/
lemma QPL.comp_bdd {g : ℝ → ℝ} {κ : ℝ} (hg : ∀ x y, |g x - g y| ≤ κ * |x - y|) (hb : ∀ x, |g x| ≤ κ)
    {c : QC} {F : Θ → (Fin m → ℝ) → ℝ} (hF : QPL F θ₀ c) :
    QPL (fun θ e => g (F θ e)) θ₀ (qBdd κ c) := by
  have hκ : 0 ≤ κ := (abs_nonneg _).trans (hb 0)
  have h0 := hF.L_nonneg
  refine ⟨fun θ e hθ => ?_, fun θ θ' e e' hθ hθ' => ?_⟩
  · simp only [qBdd, pow_zero, mul_one]
    nlinarith [hb (F θ e)]
  · have hs : 1 ≤ (1 + ‖e‖ + ‖e'‖) ^ c.p := one_le_pow₀ (Programs.one_le_s e e')
    have hd : 0 ≤ ‖θ - θ'‖ + ‖e - e'‖ := by positivity
    calc |g (F θ e) - g (F θ' e')| ≤ κ * |F θ e - F θ' e'| := hg _ _
      _ ≤ κ * (c.L * (1 + ‖e‖ + ‖e'‖) ^ c.p * (‖θ - θ'‖ + ‖e - e'‖)) := by
          gcongr
          exact hF.2 θ θ' e e' hθ hθ'
      _ ≤ κ * (1 + c.L) * (1 + ‖e‖ + ‖e'‖) ^ c.p * (‖θ - θ'‖ + ‖e - e'‖) := by
          have : 0 ≤ (1 + ‖e‖ + ‖e'‖) ^ c.p * (‖θ - θ'‖ + ‖e - e'‖) := by positivity
          nlinarith

/-- A sum over the indices satisfying P, at most m' of them. -/
lemma QPL.sum_ite {s m' : ℕ} (P : Fin s → Prop) [DecidablePred P] {c : QC} (hc : 0 ≤ c.L)
    {F : Fin s → Θ → (Fin m → ℝ) → ℝ} (hF : ∀ i, P i → QPL (F i) θ₀ c)
    (hcard : (Finset.univ.filter P).card ≤ m') :
    QPL (fun θ e => ∑ i, if P i then F i θ e else 0) θ₀ (qSum m' c) := by
  have hm : (Finset.univ.filter P).card ≤ (m' : ℝ) := by exact_mod_cast hcard
  refine ⟨fun θ e hθ => ?_, fun θ θ' e e' hθ hθ' => ?_⟩
  · beta_reduce
    rw [← Finset.sum_filter]
    have hp : 0 ≤ c.L * (1 + ‖e‖) ^ c.g := by positivity
    calc |∑ i ∈ Finset.univ.filter P, F i θ e| ≤ ∑ i ∈ Finset.univ.filter P, |F i θ e| :=
          Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ _i ∈ Finset.univ.filter P, c.L * (1 + ‖e‖) ^ c.g :=
          Finset.sum_le_sum fun i hi => (hF i (Finset.mem_filter.1 hi).2).1 θ e hθ
      _ = (Finset.univ.filter P).card * (c.L * (1 + ‖e‖) ^ c.g) := by simp
      _ ≤ m' * (c.L * (1 + ‖e‖) ^ c.g) := mul_le_mul_of_nonneg_right hm hp
      _ = (m' : ℝ) * c.L * (1 + ‖e‖) ^ c.g := by ring
  · beta_reduce
    rw [← Finset.sum_filter, ← Finset.sum_filter, ← Finset.sum_sub_distrib]
    have hp : 0 ≤ c.L * (1 + ‖e‖ + ‖e'‖) ^ c.p * (‖θ - θ'‖ + ‖e - e'‖) := by positivity
    calc |∑ i ∈ Finset.univ.filter P, (F i θ e - F i θ' e')|
        ≤ ∑ i ∈ Finset.univ.filter P, |F i θ e - F i θ' e'| := Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ _i ∈ Finset.univ.filter P, c.L * (1 + ‖e‖ + ‖e'‖) ^ c.p * (‖θ - θ'‖ + ‖e - e'‖) :=
          Finset.sum_le_sum fun i hi => (hF i (Finset.mem_filter.1 hi).2).2 θ θ' e e' hθ hθ'
      _ = (Finset.univ.filter P).card * (c.L * (1 + ‖e‖ + ‖e'‖) ^ c.p * (‖θ - θ'‖ + ‖e - e'‖)) := by simp
      _ ≤ m' * (c.L * (1 + ‖e‖ + ‖e'‖) ^ c.p * (‖θ - θ'‖ + ‖e - e'‖)) := mul_le_mul_of_nonneg_right hm hp
      _ = (m' : ℝ) * c.L * (1 + ‖e‖ + ‖e'‖) ^ c.p * (‖θ - θ'‖ + ‖e - e'‖) := by ring

end Calculus

end TensorEngine.RatesGen
