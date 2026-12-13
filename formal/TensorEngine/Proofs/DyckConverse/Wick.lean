import TensorEngine.Proofs.DyckConverse.Stein

open MeasureTheory ProbabilityTheory
open scoped Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim.PosPoly

open Programs

variable {ι : Type} [Fintype ι] {d e j k : ℕ} {f g u v : (ι → ℝ) → ℝ}

private lemma wickInduction (hf : PosPoly d f) (P : ((ι → ℝ) → ℝ) → Prop)
    (hc : ∀ c, P (fun _ => c))
    (ha : ∀ {d f g}, PosPoly d f → PosPoly d g → P f → P g → P (fun x => f x + g x))
    (hs : ∀ {d f c}, PosPoly d f → 0 ≤ c → P f → P (fun x => c * f x))
    (hx : ∀ {d f} i, PosPoly d f → P (entryD i f) → P (fun x => x i * f x)) : P f := by
  suffices ∀ n : ℕ, ∀ {d f}, PosPoly d f → d ≤ n → P f from this d hf le_rfl
  intro n
  induction n with
  | zero =>
    intro d f h
    induction h with
    | zero => exact fun _ => hc _
    | one => exact fun _ => hc _
    | step => omega
    | scale h g ih => exact fun hl => hs g h (ih hl)
    | add h g ih ik => exact fun hl => ha h g (ih hl) (ik hl)
  | succ n ih =>
    intro d f h
    induction h with
    | zero => exact fun _ => hc _
    | one => exact fun _ => hc _
    | step i h => exact fun hl => hx i h (ih (h.deriv i) (by omega))
    | scale h g ih => exact fun hl => hs g h (ih hl)
    | add h g ih ik => exact fun hl => ha h g (ih hl) (ik hl)

lemma cov_nonneg (hf : PosPoly d f) (hg : PosPoly e g) : 0 ≤ cov[f, g; stdG ι] := by
  apply hf.wickInduction (fun a => 0 ≤ cov[a, g; stdG ι])
  · simp [covariance_const_left]
  · intro _ _ _ a b h k
    erw [covariance_add_left a.lp b.lp hg.lp]
    exact add_nonneg h k
  · intro _ _ _ _ hc h
    rw [covariance_const_mul_left]
    exact mul_nonneg hc h
  · intro _ _ i h ih
    rw [h.cov_step hg]
    exact add_nonneg ih (h.mul (hg.deriv i)).integral_nonneg

lemma product_le (hf : PosPoly d f) (hg : PosPoly e g) :
    (∫ x, f x ∂stdG ι) * (∫ x, g x ∂stdG ι) ≤ ∫ x, f x * g x ∂stdG ι := by
  have h := hf.cov_nonneg hg
  rw [covariance_eq_sub hf.lp hg.lp] at h
  exact sub_nonneg.mp h

/-- Count Wick pairings by the first of three blocks reached from the distinguished factor. -/
private lemma cov_three (hf : PosPoly d f) (hg : PosPoly e g) (hu : PosPoly j u) (hv : PosPoly k v) :
    cov[f, g; stdG ι] * (∫ x, u x * v x ∂stdG ι) +
    cov[f, u; stdG ι] * (∫ x, g x * v x ∂stdG ι) +
    cov[f, v; stdG ι] * (∫ x, g x * u x ∂stdG ι) ≤
    cov[f, fun x => g x * (u x * v x); stdG ι] := by
  have ht := hg.mul (hu.mul hv)
  apply hf.wickInduction (fun a =>
    cov[a, g; stdG ι] * (∫ x, u x * v x ∂stdG ι) +
    cov[a, u; stdG ι] * (∫ x, g x * v x ∂stdG ι) +
    cov[a, v; stdG ι] * (∫ x, g x * u x ∂stdG ι) ≤
    cov[a, fun x => g x * (u x * v x); stdG ι])
  · simp [covariance_const_left]
  · intro _ _ _ a b ih ik
    erw [covariance_add_left a.lp b.lp hg.lp, covariance_add_left a.lp b.lp hu.lp,
      covariance_add_left a.lp b.lp hv.lp, covariance_add_left a.lp b.lp ht.lp]
    linarith only [ih,ik]
  · intro _ _ _ h hc ih
    simp only [covariance_const_mul_left, mul_assoc, ← mul_add]
    exact mul_le_mul_of_nonneg_left ih hc
  · intro d f i h ih
    have h₁ := (h.mul (hg.deriv i)).product_le (hu.mul hv)
    have h₂ := (h.mul (hu.deriv i)).product_le (hg.mul hv)
    have h₃ := (h.mul (hv.deriv i)).product_le (hg.mul hu)
    have he : (∫ x, f x * entryD i (fun x => g x * (u x * v x)) x ∂stdG ι) =
        (∫ x, f x * entryD i g x * (u x * v x) ∂stdG ι) +
        ((∫ x, f x * entryD i u x * (g x * v x) ∂stdG ι) +
         (∫ x, f x * entryD i v x * (g x * u x) ∂stdG ι)) := by
      have a := ((h.mul (hg.deriv i)).mul (hu.mul hv)).integrable
      have b := ((h.mul (hu.deriv i)).mul (hg.mul hv)).integrable
      have c := ((h.mul (hv.deriv i)).mul (hg.mul hu)).integrable
      erw [← integral_add b c, ← integral_add a (b.add c), hg.entryD_mul (hu.mul hv), hu.entryD_mul hv]
      exact integral_congr_ae (ae_of_all _ fun x => by
        simp only [Pi.add_apply]
        ring)
    rw [h.cov_step hg, h.cov_step hu, h.cov_step hv, h.cov_step ht, he]
    linarith only [ih,h₁,h₂,h₃]

/-- Two disjoint ways for a pairing to cross between two products. -/
lemma cross (hf : PosPoly d f) (hg : PosPoly e g) (hu : PosPoly j u) (hv : PosPoly k v) :
    cov[f, u; stdG ι] * (∫ x, g x * v x ∂stdG ι) +
    cov[f, v; stdG ι] * (∫ x, g x * u x ∂stdG ι) ≤
    cov[fun x => f x * g x, fun x => u x * v x; stdG ι] := by
  have h := hf.cov_three hg hu hv
  have h' := mul_nonneg hf.integral_nonneg (hg.cov_nonneg (hu.mul hv))
  rw [covariance_eq_sub hf.lp hg.lp, covariance_eq_sub hf.lp (hg.mul (hu.mul hv)).lp] at h
  rw [covariance_eq_sub hg.lp (hu.mul hv).lp] at h'
  rw [covariance_eq_sub (hf.mul hg).lp (hu.mul hv).lp]
  simp only [Pi.mul_apply, mul_assoc] at h h' ⊢
  linarith only [h,h']

lemma cross_one (hf : PosPoly d f) (hg : PosPoly e g) (hu : PosPoly j u) (hv : PosPoly k v) :
    cov[f, u; stdG ι] * (∫ x, g x * v x ∂stdG ι) ≤
    cov[fun x => f x * g x, fun x => u x * v x; stdG ι] :=
  (le_add_of_nonneg_right (mul_nonneg (hf.cov_nonneg hv) (hg.mul hu).integral_nonneg)).trans
    (hf.cross hg hu hv)

end TensorEngine.BorelFeedback.VarDim.PosPoly
