/- The designs of the measurable induction (P76 §5, run at input widths that differ per class; gaps G5a, G9).

   A design indexes the experiments by z: a width N_z and a row-weighted input map X_z whose class-a weights
   average over the first r_z(o_a) rows ((1/N) Σ_i w_a(i)² g_i = winAvg; opposite-class pairs unweighted), and
   averaging windows m_z ≤ r_z(o) ≤ N_z. The induction proves every window average of a test at rate m_z⁻ˢ for
   every s (`Design.Rate`); the square design (width n, unit weights, one window) is P76's setting (`squareDesign`). -/
import TensorEngine.Proofs.Programs.Measurable.Limit
import TensorEngine.Proofs.Programs.Measurable.RowConcentration

open Finset MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.Measurable

open TensorEngine.Programs

section WinAvg

variable {n : ℕ}

lemma winAvg_self (g : Fin n → ℝ) : winAvg n g = (n : ℝ)⁻¹ * ∑ i, g i := by
  simp only [winAvg, Fin.is_lt, ite_true]

lemma winAvg_const {r : ℕ} (h0 : 0 < r) (hr : r ≤ n) (c : ℝ) : winAvg r (fun _ : Fin n => c) = c := by
  rw [winAvg_eq hr, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, ← mul_assoc,
    inv_mul_cancel₀ (Nat.cast_ne_zero.2 h0.ne'), one_mul]

lemma winAvg_mono (r : ℕ) {g h : Fin n → ℝ} (hgh : ∀ i, g i ≤ h i) : winAvg r g ≤ winAvg r h :=
  mul_le_mul_of_nonneg_left (sum_le_sum fun i _ => by split_ifs <;> simp [hgh i]) (by positivity)

lemma winAvg_sub (r : ℕ) (g h : Fin n → ℝ) : winAvg r (fun i => g i - h i) = winAvg r g - winAvg r h := by
  simp only [winAvg, ← mul_sub, ← sum_sub_distrib]
  exact congrArg _ (sum_congr rfl fun i _ => by split_ifs <;> ring)

lemma winAvg_mul_const (r : ℕ) (g : Fin n → ℝ) (c : ℝ) : winAvg r (fun i => g i * c) = winAvg r g * c := by
  simp only [winAvg, mul_assoc, sum_mul]
  exact congrArg _ (sum_congr rfl fun i _ => by split_ifs <;> ring)

lemma abs_winAvg_le (r : ℕ) (g : Fin n → ℝ) : |winAvg r g| ≤ winAvg r fun i => |g i| := by
  simp only [winAvg, abs_mul, abs_inv, Nat.abs_cast]
  exact mul_le_mul_of_nonneg_left ((abs_sum_le_sum_abs _ _).trans_eq
    (sum_congr rfl fun i _ => by split_ifs <;> simp)) (by positivity)

end WinAvg

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ)

/-- Widths N_z, row-weighted inputs X_z with per-class windows r_z(o_a), and the rate width m_z ≤ every window. -/
structure Design where
  ι : Type
  O : Type
  N : ι → ℕ
  m : ι → ℕ
  r : ι → O → ℕ
  full : O
  oIn : ℕ → O
  wt : ι → ℕ → ℕ → ℝ
  X : ι → GenX.InMap
  meas : ∀ z, GenX.Meas (X z)
  weighted : ∀ z, RowWeighted mat tr σ φ (X z) (N z) (wt z)
  wt_sq : ∀ z a (g : Fin (N z) → ℝ), (N z : ℝ)⁻¹ * ∑ i : Fin (N z), wt z a i ^ 2 * g i = winAvg (r z (oIn a)) g
  opp : ∀ z a t, cls mat tr t = oppClass mat tr a → ∀ i, wt z a i = 1 ∧ wt z t i = 1
  r_full : ∀ z, r z full = N z
  m_pos : ∀ z, 0 < m z
  m_le : ∀ z o, m z ≤ r z o
  r_le : ∀ z o, r z o ≤ N z

variable {mat tr σ φ}

/-- P76's design: one width n, unit weights, every window the full width. -/
def squareDesign (hφ : ∀ a, Measurable (φ a)) : Design mat tr σ φ where
  ι := {n : ℕ // 0 < n}
  O := Unit
  N z := z
  m z := z
  r z _ := z
  full := ()
  oIn _ := ()
  wt _ _ _ := 1
  X _ := rowX σ φ
  meas _ := meas_rowX hφ
  weighted z := rowWeighted_rowX z
  wt_sq z _ g := by simp only [one_pow, one_mul, winAvg_self]
  opp _ _ _ _ _ := ⟨rfl, rfl⟩
  r_full _ := rfl
  m_pos z := z.2
  m_le _ _ := le_rfl
  r_le _ _ := le_rfl

variable (D : Design mat tr σ φ)

/-- Failure probabilities bounded by C/m_zˢ. -/
def Design.RateAt (s : ℕ) (bad : D.ι → ℝ≥0∞) : Prop := ∃ C : ℝ≥0∞, C ≠ ∞ ∧ ∀ z, bad z ≤ C / (D.m z : ℝ≥0∞) ^ s

/-- Failure probabilities O(m_z⁻ˢ) for every s. -/
def Design.Rate (bad : D.ι → ℝ≥0∞) : Prop := ∀ s, D.RateAt s bad

variable {D}

lemma Design.RateAt.mono {s : ℕ} {a b : D.ι → ℝ≥0∞} (h : ∀ z, a z ≤ b z) (hb : D.RateAt s b) : D.RateAt s a :=
  let ⟨C, hC, hb⟩ := hb
  ⟨C, hC, fun z => (h z).trans (hb z)⟩

lemma Design.RateAt.add {s : ℕ} {a b : D.ι → ℝ≥0∞} (ha : D.RateAt s a) (hb : D.RateAt s b) :
    D.RateAt s fun z => a z + b z :=
  let ⟨A, hA, ha⟩ := ha
  let ⟨B, hB, hb⟩ := hb
  ⟨A + B, ENNReal.add_ne_top.2 ⟨hA, hB⟩, fun z => (add_le_add (ha z) (hb z)).trans_eq ENNReal.add_div.symm⟩

lemma Design.Rate.mono {a b : D.ι → ℝ≥0∞} (h : ∀ z, a z ≤ b z) (hb : D.Rate b) : D.Rate a :=
  fun s => (hb s).mono h

lemma Design.Rate.add {a b : D.ι → ℝ≥0∞} (ha : D.Rate a) (hb : D.Rate b) : D.Rate fun z => a z + b z :=
  fun s => (ha s).add (hb s)

lemma Design.Rate.sum {κ : Type*} (Q : Finset κ) {a : κ → D.ι → ℝ≥0∞} (h : ∀ j ∈ Q, D.Rate (a j)) :
    D.Rate fun z => ∑ j ∈ Q, a j z := by
  classical
  induction Q using Finset.induction_on with
  | empty => exact fun s => ⟨0, ENNReal.zero_ne_top, fun z => by simp⟩
  | insert j Q hj ih =>
    simp only [sum_insert hj]
    exact (h j (mem_insert_self j Q)).add (ih fun i hi => h i (mem_insert_of_mem hi))

lemma Design.rateAt_ofReal (s : ℕ) (c : ℝ) {r : D.ι → ℕ} (hr : ∀ z, D.m z ≤ r z) :
    D.RateAt s fun z => ENNReal.ofReal (c / r z ^ s) := by
  refine ⟨ENNReal.ofReal c, ENNReal.ofReal_ne_top, fun z => ?_⟩
  have hr0 : (0 : ℝ) < r z := Nat.cast_pos.2 ((D.m_pos z).trans_le (hr z))
  dsimp only
  rw [ENNReal.ofReal_div_of_pos (by positivity), ENNReal.ofReal_pow hr0.le, ENNReal.ofReal_natCast]
  exact ENNReal.div_le_div_left (pow_le_pow_left₀ (Nat.cast_nonneg _) (Nat.cast_le.2 (hr z)) s) _

/-- Probabilities that vanish once m_z ≥ N₀ cost N₀ˢ/m_zˢ. -/
lemma Design.rate_of_ge (N₀ : ℕ) {a : D.ι → ℝ≥0∞} (h1 : ∀ z, a z ≤ 1) (h0 : ∀ z, N₀ ≤ D.m z → a z = 0) :
    D.Rate a := fun s => by
  refine ⟨(N₀ : ℝ≥0∞) ^ s, by simp, fun z => ?_⟩
  by_cases hz : N₀ ≤ D.m z
  · simp [h0 z hz]
  · refine (h1 z).trans ((ENNReal.le_div_iff_mul_le (by simp [(D.m_pos z).ne']) (by simp)).2 ?_)
    rw [one_mul]
    exact_mod_cast pow_le_pow_left₀ (Nat.zero_le _) (not_le.1 hz).le s

variable (D)

/-- Same-class inputs: ip(x_a, x_b) is the window average of x̃_a x̃_b over a's class window. -/
lemma Design.ip_xin (z : D.ι) {k : ℕ} (G : Fin (D.N z) → Fin k → ℝ) {a b : ℕ} (hab : cls mat tr a = cls mat tr b) :
    ip (GenX.xin (D.X z) G a) (GenX.xin (D.X z) G b)
      = winAvg (D.r z (D.oIn a)) fun i => inp σ φ k a (G i) * inp σ φ k b (G i) := by
  rw [ip, div_eq_inv_mul, ← D.wt_sq z a]
  refine congrArg _ (sum_congr rfl fun i _ => ?_)
  rw [(D.weighted z).1, (D.weighted z).1, ← (D.weighted z).2 a b hab]
  ring

/-- Inputs of an opposite-class pair, and of k's class when such a pair exists, are unweighted. -/
lemma Design.xin_unit (z : D.ι) {k : ℕ} (G : Fin (D.N z) → Fin k → ℝ) {a t : ℕ}
    (ht : cls mat tr t = oppClass mat tr a) {b : ℕ} (hb : cls mat tr b = cls mat tr a ∨ b = t) (i : Fin (D.N z)) :
    GenX.xin (D.X z) G b i = inp σ φ k b (G i) := by
  rw [(D.weighted z).1]
  rcases hb with hb | rfl
  · rw [(D.weighted z).2 b a hb, (D.opp z a t ht i).1, one_mul]
  · rw [(D.opp z a b ht i).2, one_mul]

lemma Design.winAvg_full (z : D.ι) (g : Fin (D.N z) → ℝ) : winAvg (D.r z D.full) g = (D.N z : ℝ)⁻¹ * ∑ i, g i := by
  rw [D.r_full, winAvg_self]

end TensorEngine.Programs.Measurable
