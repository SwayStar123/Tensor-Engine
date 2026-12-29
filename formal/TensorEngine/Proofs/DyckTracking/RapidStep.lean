/- Bootstrap uniform decay through a first-order linear differential identity.
   This also applies to signed, normalized differences of Gaussian densities. -/
import TensorEngine.Proofs.DyckTracking.PathDecay

open MeasureTheory
open scoped ContDiff

noncomputable section

namespace TensorEngine.DyckTracking.PathJet

open BorelFeedback

variable {k m : ℕ} {ι : Type} {Q P : ι → Row k → ℝ}

/-- Rapid decrease of function values, with the same bound on the entire family. -/
def Falls (Q : ι → Row k → ℝ) : Prop :=
  ∀ n : ℕ, ∃ A : ℝ, 0 ≤ A ∧ ∀ i x, |Q i x| * (1 + ‖x‖)^n ≤ A

lemma Falls.add (h : Falls Q) (g : Falls P) : Falls (fun i x => Q i x + P i x) := by
  intro n
  obtain ⟨A, hA, ha⟩ := h n
  obtain ⟨B, hB, hb⟩ := g n
  refine ⟨A + B, by positivity, fun i x => ?_⟩
  refine (mul_le_mul_of_nonneg_right (abs_add_le _ _) (by positivity)).trans ?_
  rw [add_mul]
  exact add_le_add (ha i x) (hb i x)

lemma Falls.mul_bound (h : Falls Q) {D : ℝ} (hd : 0 ≤ D) (p : ℕ)
    (hp : ∀ i x, |P i x| ≤ D * (1 + ‖x‖)^p) : Falls (fun i x => Q i x * P i x) := by
  intro n
  obtain ⟨A, hA, ha⟩ := h (p+n)
  refine ⟨A * D, by positivity, fun i x => ?_⟩
  rw [abs_mul]
  refine (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left (hp i x) (abs_nonneg _))
    (by positivity)).trans ?_
  refine le_trans (le_of_eq ?_) (mul_le_mul_of_nonneg_right (ha i x) hd)
  rw [pow_add]
  ring

lemma Falls.mono (h : Falls Q) (hp : ∀ i x, |P i x| ≤ |Q i x|) : Falls P := by
  intro n
  obtain ⟨A, hA, ha⟩ := h n
  exact ⟨A, hA, fun i x => (mul_le_mul_of_nonneg_right (hp i x) (by positivity)).trans (ha i x)⟩

private def UpTo (Q : ι → Row k → ℝ) (m : ℕ) :=
  ∀ vs : List (Row k), vs.length ≤ m → Falls fun i => mixed vs (Q i)

private lemma linear_product (hq : ∀ i, ContDiff ℝ ∞ (Q i)) (hu : UpTo Q m)
    (L : ι → Row k →L[ℝ] ℝ) {B : ℝ} (hb : 0 ≤ B) (hl : ∀ i x, |L i x| ≤ B * ‖x‖) :
    UpTo (fun i x => Q i x * L i x) m := by
  intro vs
  induction vs generalizing Q m with
  | nil =>
    intro _
    refine (hu [] (Nat.zero_le _)).mul_bound hb 1 fun i x => ?_
    rw [pow_one]
    exact (hl i x).trans (mul_le_mul_of_nonneg_left (le_add_of_nonneg_left zero_le_one) hb)
  | cons v vs ih =>
    intro hm
    have hm' := Nat.succ_le_iff.mp hm
    have hd (i) : D v (L i) = fun _ => L i v := by
      ext x
      rw [D_eq (L i).contDiff, (L i).fderiv]
    have he (i) : mixed (v::vs) (fun x => Q i x * L i x) =
        fun x => mixed vs (Q i) x * L i v + mixed vs (fun z => D v (Q i) z * L i z) x := by
      funext x
      rw [mixed, D_mul (hq i) (L i).contDiff, hd]
      beta_reduce
      rw [mixed_add
        ((hq i).mul contDiff_const) ((smooth_D (hq i) _).mul (L i).contDiff), mixed_mul_const (hq i)]
    simp_rw [he]
    refine Falls.add ((hu vs hm'.le).mul_bound (mul_nonneg hb (norm_nonneg v)) 0 ?_) ?_
    · exact fun i x => by simpa using hl i v
    · exact ih (m := vs.length) (fun i => smooth_D (hq i) v)
        (fun us h => hu (v::us) (by simpa using Nat.succ_le_of_lt (h.trans_lt hm'))) le_rfl

/-- A rapidly decreasing family with a linear logarithmic derivative, plus
a rapidly decreasing forcing term with linear coefficient, has rapid jets. -/
theorem rapid_step (hq : ∀ i, ContDiff ℝ ∞ (Q i)) (hf : Falls Q) (hp : Rapid P)
    (hd : ∀ v, ∃ (L M : ι → Row k →L[ℝ] ℝ) (B : ℝ), 0 ≤ B ∧
      (∀ i x, |L i x| ≤ B * ‖x‖) ∧ (∀ i x, |M i x| ≤ B * ‖x‖) ∧
      ∀ i, D v (Q i) = fun x => Q i x * L i x + P i x * M i x) : Rapid Q := by
  have hh (n : ℕ) : UpTo Q n := by
    induction n with
    | zero =>
      intro vs hv
      have : vs = [] := by simpa using hv
      subst vs
      exact hf
    | succ n ih =>
      rintro (_ | ⟨v, vs⟩) hvs
      · exact hf
      obtain ⟨L, M, B, hB, hl, hm, he⟩ := hd v
      have hn : vs.length ≤ n := Nat.succ_le_succ_iff.mp hvs
      have h (i) : mixed (v::vs) (Q i) = fun x =>
          mixed vs (fun z => Q i z * L i z) x + mixed vs (fun z => P i z * M i z) x := by
        funext x
        rw [mixed, he, mixed_add ((hq i).mul (L i).contDiff) ((hp.smooth i).mul (M i).contDiff)]
      simp_rw [h]
      exact (linear_product hq ih L hB hl vs hn).add
        (linear_product hp.smooth (fun us _ => hp.bound us) M hB hm vs hn)
  exact ⟨hq, fun vs => hh vs.length vs le_rfl⟩

end TensorEngine.DyckTracking.PathJet
