import TensorEngine.Proofs.VardimRate.BorelTails.JointTests
import TensorEngine.Proofs.VardimRate.BorelTails.WeightedBudget

open Filter MeasureTheory
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.Programs.Measurable

open VardimReal.BorelTails

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ}
    {φ : (k : ℕ) → (Fin k → ℝ) → ℝ} {θ : ℕ → ℝ} {A : Design mat tr σ φ θ}
    {β : ℝ} {k : ℕ}

open Finset

variable {B L : ℝ} {d x : ℕ → ℝ} {D : ℕ} {f : (Fin (k+1) → ℝ) → ℝ}

/-- The regression vector has the new coordinate's weight, including the opposite-class inputs. -/
lemma DegreePlan.regressors (h : DegreePlan mat tr φ D d x B) (hk : k < D)
    (σ : ℕ → ℝ) (ν : Measure (Fin k → ℝ)) :
    ∃ V ≥ (1:ℝ), ∀ r ≥ (1:ℝ), ∀ u, (∀ j : Fin k, |u j| ≤ r ^ d j) →
      ‖regVec mat tr σ φ ν u‖ ≤ V*r^d k := by
  let v := regVec mat tr σ φ ν
  have hw (i : RegIdx mat tr σ φ ν) : WeightedTest d (d k) k (fun u => v u i) := by
    cases i with
    | inl j =>
      obtain ⟨hj,he,_⟩ := mem_retained_iff.1 j.2
      exact (weighted_coordinate hj).mono (h.same k hk j hj he)
    | inr j =>
      obtain ⟨hj,he,_⟩ := mem_retained_iff.1 j.2
      exact (weighted_input σ hj.le (h.gate j (hj.trans hk).le)).mono (h.opp k hk j hj he)
  choose C hC hb using hw
  refine ⟨1+∑ i, C i,le_add_of_nonneg_right (sum_nonneg fun i _ => (hC i).le),fun r hr u hu => ?_⟩
  rw [add_mul,one_mul,sum_mul]
  exact (norm_le_sum_abs _).trans ((sum_le_sum fun i _ => hb i r hr u hu).trans
    (le_add_of_nonneg_left (Real.rpow_nonneg (zero_le_one.trans hr) _)))

lemma RowBound.section (h : RowBound d B L f) (hd : ∀ j, 1 ≤ d j) {r : ℝ} (hr : 1 ≤ r)
    {u : Fin k → ℝ} (hu : ∀ j : Fin k, |u j| ≤ r ^ d j) (y : ℝ) :
    |f (Fin.snoc (α := fun _ => ℝ) u y)| ≤ L*(r+|y|^(1/d k))^B := by
  have h₀ := zero_lt_one.trans_le (hd k)
  have he : |y| = (|y|^(1/d k))^(d k) := by
    rw [← Real.rpow_mul (abs_nonneg _),div_mul_cancel₀ _ h₀.ne',Real.rpow_one]
  refine h _ (hr.trans (le_add_of_nonneg_right (by positivity))) _ ?_
  intro i
  induction i using Fin.lastCases with
  | cast j =>
    rw [Fin.snoc_castSucc]
    exact (hu j).trans (Real.rpow_le_rpow (zero_le_one.trans hr)
      (le_add_of_nonneg_right (by positivity)) (zero_le_one.trans (hd j)))
  | last =>
    rw [Fin.snoc_last,Fin.val_last]
    exact he.le.trans (Real.rpow_le_rpow (by positivity) (le_add_of_nonneg_left (zero_le_one.trans hr)) h₀.le)

lemma RowBound.trial (h : RowBound d B L f) (hd : ∀ j, 1 ≤ d j) {r W : ℝ}
    (hr : 1 ≤ r) (hW : 1 ≤ W) {u : Fin k → ℝ} (hu : ∀ j : Fin k, |u j| ≤ r ^ d j)
    {a s : ℝ} (ha : |a| ≤ W*r^d k) (hs : |s| ≤ W) (z : ℝ) :
    |f (Fin.snoc (α := fun _ => ℝ) u (a+s*z))| ≤ L*(2*W)^B*(r+|z|)^B := by
  have hr₀ := zero_lt_one.trans_le hr
  have hw := zero_lt_one.trans_le hW
  have hb : 1 ≤ 2*W := by linarith
  have hg (j) := zero_le_one.trans (hd j)
  have hR : 1 ≤ r+|z| := hr.trans (le_add_of_nonneg_right (abs_nonneg _))
  rw [mul_assoc, ← Real.mul_rpow (by positivity) (by positivity)]
  refine h _ (one_le_mul_of_one_le_of_one_le hb hR) _ ?_
  intro i
  induction i using Fin.lastCases with
  | cast j =>
    rw [Fin.snoc_castSucc]
    exact (hu j).trans (Real.rpow_le_rpow hr₀.le
      ((le_add_of_nonneg_right (abs_nonneg z)).trans (le_mul_of_one_le_left (by positivity) hb)) (hg j))
  | last =>
    rw [Fin.snoc_last,Fin.val_last,Real.mul_rpow (by positivity) (by positivity)]
    have hl := Real.rpow_le_rpow_of_exponent_le hb (hd k)
    rw [Real.rpow_one] at hl
    have hz : |z| ≤ (r+|z|)^d k := by
      have hh := Real.rpow_le_rpow_of_exponent_le hR (hd k)
      rw [Real.rpow_one] at hh
      exact (le_add_of_nonneg_left hr₀.le).trans hh
    refine (abs_add_le _ _).trans ?_
    rw [abs_mul]
    have hx := Real.rpow_le_rpow hr₀.le (le_add_of_nonneg_right (abs_nonneg z)) (hg k)
    refine le_trans ?_ (mul_le_mul_of_nonneg_right hl (by positivity))
    nlinarith [mul_le_mul_of_nonneg_left hx hw.le,mul_le_mul hs hz (abs_nonneg _) hw.le]

end TensorEngine.Programs.Measurable
