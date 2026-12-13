import TensorEngine.Proofs.DyckConverse.Stein

open MeasureTheory ProbabilityTheory
open scoped Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim.PosPoly

open Programs

variable {ι : Type} [Fintype ι] {d e j k : ℕ} {f g u v : (ι → ℝ) → ℝ}

private lemma wickInduction (P : ∀ {d : ℕ} {f : (ι → ℝ) → ℝ}, PosPoly d f → Prop)
    (hz : ∀ d, P (.zero d)) (ho : P .one)
    (ha : ∀ {d f g} (h : PosPoly d f) (k : PosPoly d g), P h → P k → P (.add h k))
    (hs : ∀ {d f c} (h : PosPoly d f) (hc : 0 ≤ c), P h → P (.scale hc h))
    (hx : ∀ {d f} i (h : PosPoly d f), P (h.entryD_poly i) → P (.step i h)) (hf : PosPoly d f) : P hf := by
  suffices ∀ n : ℕ, ∀ {d f} (h : PosPoly d f), d < n → P h from this (d+1) hf (Nat.lt_succ_self _)
  intro n
  induction n with
  | zero =>
    intro d f _
    omega
  | succ n ih =>
    intro d f h
    induction h with
    | zero => exact fun _ => hz _
    | one => exact fun _ => ho
    | step i h => exact fun hl => hx i h (ih (h.entryD_poly i) (by omega))
    | scale h g ih => exact fun hl => hs g h (ih hl)
    | add h g ih ik => exact fun hl => ha h g (ih hl) (ik hl)

lemma cov_nonneg (hf : PosPoly d f) (hg : PosPoly e g) : 0 ≤ cov[f, g; stdG ι] := by
  induction hf using wickInduction with
  | hz | ho => simp [covariance_const_left]
  | @ha _ f₁ g₁ a b h k =>
    rw [show (fun x => f₁ x + g₁ x : (ι → ℝ) → ℝ) = f₁ + g₁ from rfl,
      covariance_add_left a.memLp_two b.memLp_two hg.memLp_two]
    exact add_nonneg h k
  | hs _ hc h =>
    rw [covariance_const_mul_left]
    exact mul_nonneg hc h
  | hx i h ih =>
    rw [h.cov_step hg]
    exact add_nonneg ih (h.mul (hg.entryD_poly i)).integral_nonneg

lemma product_le (hf : PosPoly d f) (hg : PosPoly e g) :
    (∫ x, f x ∂stdG ι) * (∫ x, g x ∂stdG ι) ≤ ∫ x, f x * g x ∂stdG ι := by
  have h := hf.cov_nonneg hg
  rw [covariance_eq_sub hf.memLp_two hg.memLp_two] at h
  exact sub_nonneg.mp h

/-- Count Wick pairings by the first of three blocks reached from the distinguished factor. -/
private lemma cov_three (hf : PosPoly d f) (hg : PosPoly e g) (hu : PosPoly j u) (hv : PosPoly k v) :
    cov[f, g; stdG ι] * (∫ x, u x * v x ∂stdG ι) +
    cov[f, u; stdG ι] * (∫ x, g x * v x ∂stdG ι) +
    cov[f, v; stdG ι] * (∫ x, g x * u x ∂stdG ι) ≤
    cov[f, fun x => g x * (u x * v x); stdG ι] := by
  have ht := hg.mul (hu.mul hv)
  induction hf using wickInduction with
  | hz | ho => simp [covariance_const_left]
  | @ha _ f₁ g₁ a b ih ik =>
    rw [show (fun x => f₁ x + g₁ x : (ι → ℝ) → ℝ) = f₁ + g₁ from rfl,
      covariance_add_left a.memLp_two b.memLp_two hg.memLp_two,
      covariance_add_left a.memLp_two b.memLp_two hu.memLp_two,
      covariance_add_left a.memLp_two b.memLp_two hv.memLp_two,
      covariance_add_left a.memLp_two b.memLp_two ht.memLp_two]
    linarith only [ih,ik]
  | hs h hc ih =>
    simp only [covariance_const_mul_left, mul_assoc, ← mul_add]
    exact mul_le_mul_of_nonneg_left ih hc
  | @hx d f i h ih =>
    have h₁ := (h.mul (hg.entryD_poly i)).product_le (hu.mul hv)
    have h₂ := (h.mul (hu.entryD_poly i)).product_le (hg.mul hv)
    have h₃ := (h.mul (hv.entryD_poly i)).product_le (hg.mul hu)
    have he : (∫ x, f x * entryD i (fun x => g x * (u x * v x)) x ∂stdG ι) =
        (∫ x, f x * entryD i g x * (u x * v x) ∂stdG ι) +
        ((∫ x, f x * entryD i u x * (g x * v x) ∂stdG ι) +
         (∫ x, f x * entryD i v x * (g x * u x) ∂stdG ι)) := by
      have a := ((h.mul (hg.entryD_poly i)).mul (hu.mul hv)).integrable
      have b := ((h.mul (hu.entryD_poly i)).mul (hg.mul hv)).integrable
      have c := ((h.mul (hv.entryD_poly i)).mul (hg.mul hu)).integrable
      erw [← integral_add b c, ← integral_add a (b.add c), hg.entryD_mul (hu.mul hv), hu.entryD_mul hv]
      exact integral_congr_ae (ae_of_all _ fun x => by
        simp only [Pi.add_apply]
        ring)
    rw [h.cov_step hg, h.cov_step hu, h.cov_step hv, h.cov_step ht, he]
    linarith only [ih,h₁,h₂,h₃]

/-- Two disjoint ways for a pairing to cross between two products. -/
lemma cov_products (hf : PosPoly d f) (hg : PosPoly e g) (hu : PosPoly j u) (hv : PosPoly k v) :
    cov[f, u; stdG ι] * (∫ x, g x * v x ∂stdG ι) +
    cov[f, v; stdG ι] * (∫ x, g x * u x ∂stdG ι) ≤
    cov[fun x => f x * g x, fun x => u x * v x; stdG ι] := by
  have h := hf.cov_three hg hu hv
  have h' := mul_nonneg hf.integral_nonneg (hg.cov_nonneg (hu.mul hv))
  rw [covariance_eq_sub hf.memLp_two hg.memLp_two, covariance_eq_sub hf.memLp_two (hg.mul (hu.mul hv)).memLp_two] at h
  rw [covariance_eq_sub hg.memLp_two (hu.mul hv).memLp_two] at h'
  rw [covariance_eq_sub (hf.mul hg).memLp_two (hu.mul hv).memLp_two]
  simp only [Pi.mul_apply, mul_assoc] at h h' ⊢
  linarith only [h,h']

lemma cov_products_one (hf : PosPoly d f) (hg : PosPoly e g) (hu : PosPoly j u) (hv : PosPoly k v) :
    cov[f, u; stdG ι] * (∫ x, g x * v x ∂stdG ι) ≤
    cov[fun x => f x * g x, fun x => u x * v x; stdG ι] :=
  (le_add_of_nonneg_right (mul_nonneg (hf.cov_nonneg hv) (hg.mul hu).integral_nonneg)).trans
    (hf.cov_products hg hu hv)

end TensorEngine.BorelFeedback.VarDim.PosPoly
