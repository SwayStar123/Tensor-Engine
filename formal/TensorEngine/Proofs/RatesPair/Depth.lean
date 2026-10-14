/- The induction over depth for K inputs through the same weights of the MLP at init (`Limits.pre`, `Limits.law`):
   E ‖empG_l − P_l‖²_F ≤ C_l(n)/n for the empirical Gram data of the K inputs of layer l + 1
   (`gram_mse`), each step being `layer_entry` with the entry functions φ(y_a) φ(y_b) of the Lipschitz φ
   (unbounded allowed), conditionally on the previous layers. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.RatesPair.Layer
import TensorEngine.Proofs.Rates.MLP

open MeasureTheory ProbabilityTheory Matrix
open scoped MatrixOrder

noncomputable section

namespace TensorEngine.RatesPair

open Limits
open Programs (stdG coefOf)

variable {K : ℕ}

/-- The hypothesis on the limit kernel at depth k: S_k ≥ lam_k I with lam_k > 0. -/
def KPD (σ : ℝ) (φ : ℝ → ℝ) {d0 : ℕ} (x : Fin K → Fin d0 → ℝ) (lam : ℕ → ℝ) (k : ℕ) : Prop :=
  0 < lam k ∧ ∀ v : Fin K → ℝ, lam k * ∑ a, v a ^ 2 ≤ quad (kernelK σ φ x k) v

lemma postKernelK_symm (σ : ℝ) (φ : ℝ → ℝ) {d0 : ℕ} (x : Fin K → Fin d0 → ℝ) :
    ∀ (l : ℕ) (a b : Fin K), postKernelK σ φ x l a b = postKernelK σ φ x l b a
  | 0, a, b => by
      simp only [postKernelK, meanGram, Rates.meanProd]
      congr 1
      exact Finset.sum_congr rfl fun j _ => mul_comm _ _
  | l + 1, a, b => by
      simp only [postKernelK]
      congr 1
      funext y
      ring

lemma kernelK_symm (σ : ℝ) (φ : ℝ → ℝ) {d0 : ℕ} (x : Fin K → Fin d0 → ℝ) (l : ℕ) (a b : Fin K) :
    kernelK σ φ x l a b = kernelK σ φ x l b a := by
  simp only [kernelK, Matrix.smul_apply, postKernelK_symm σ φ x l a b]

lemma kernelK_psd {σ : ℝ} {φ : ℝ → ℝ} {d0 : ℕ} {x : Fin K → Fin d0 → ℝ} {lam : ℕ → ℝ} {k : ℕ}
    (h : KPD σ φ x lam k) : (kernelK σ φ x k).PosSemidef := by
  refine psd_of_quad (kernelK_symm σ φ x k) fun v => ?_
  have := h.2 v
  have h0 : 0 ≤ lam k * ∑ a, v a ^ 2 := mul_nonneg h.1.le (Finset.sum_nonneg fun a _ => sq_nonneg _)
  linarith

lemma fro2_smul (c : ℝ) (A : Mat K) : fro2 (c • A) = c ^ 2 * fro2 A := by
  unfold fro2
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun a _ => ?_
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun b _ => ?_
  simp only [Matrix.smul_apply, smul_eq_mul]
  ring

lemma fro2_zero : fro2 (0 : Mat K) = 0 := by simp [fro2]

lemma gramM_scaled (σ : ℝ) {d : ℕ} (a : Fin K → Fin d → ℝ) :
    gramM (fun i => (σ / Real.sqrt d) • a i) = σ ^ 2 • meanGram d a := by
  ext i j
  simp only [gramM, meanGram, Rates.meanProd, Matrix.smul_apply, Pi.smul_apply, smul_eq_mul]
  have hk : (σ / Real.sqrt d) ^ 2 = σ ^ 2 / d := by rw [div_pow, Real.sq_sqrt (Nat.cast_nonneg _)]
  calc ∑ x, σ / Real.sqrt d * a i x * (σ / Real.sqrt d * a j x)
      = (σ / Real.sqrt d) ^ 2 * ∑ x, a i x * a j x := by
        rw [Finset.mul_sum]
        exact Finset.sum_congr rfl fun x _ => by ring
    _ = σ ^ 2 * ((∑ x, a i x * a j x) / d) := by rw [hk]; ring

lemma empG_succ (d0 n : ℕ) (σ : ℝ) (φ : ℝ → ℝ) (x : Fin K → Fin d0 → ℝ) (l : ℕ) (ω : Space d0 n l)
    (W : Fin n → Fin (fanIn d0 n l) → ℝ) (a b : Fin K) :
    empG d0 n σ φ x (l + 1) (ω, W) a b
      = (∑ i, (fun y : Fin K → ℝ => φ (y a) * φ (y b))
          (fun c => W i ⬝ᵥ ((σ / Real.sqrt (fanIn d0 n l)) • post d0 n σ φ (x c) l ω))) / n := by
  show (∑ i, φ (Ops.linear (σ / Real.sqrt (fanIn d0 n l)) W (post d0 n σ φ (x a) l ω) i)
      * φ (Ops.linear (σ / Real.sqrt (fanIn d0 n l)) W (post d0 n σ φ (x b) l ω) i)) / n = _
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Rates.linear_row, Rates.linear_row]

lemma ofReal_fro2 (M : Mat K) :
    ENNReal.ofReal (fro2 M) = ∑ a, ∑ b, ENNReal.ofReal (M a b ^ 2) := by
  have h1 : ∀ a ∈ (Finset.univ : Finset (Fin K)), 0 ≤ ∑ b, M a b ^ 2 :=
    fun a _ => Finset.sum_nonneg fun b _ => sq_nonneg _
  have h := ENNReal.ofReal_sum_of_nonneg (f := fun a => ∑ b, M a b ^ 2) h1
  unfold fro2
  refine h.trans ?_
  refine Finset.sum_congr rfl fun a _ => ?_
  exact ENNReal.ofReal_sum_of_nonneg (f := fun b => M a b ^ 2) (fun b _ => sq_nonneg _)

lemma measurable_rowAvg {n d : ℕ} (u : Fin K → Fin d → ℝ) {f : (Fin K → ℝ) → ℝ} (hc : Continuous f)
    (c : ℝ) :
    Measurable fun W : Fin n → Fin d → ℝ =>
      ENNReal.ofReal (((∑ i, f (fun a => W i ⬝ᵥ u a)) / n - c) ^ 2) :=
  ENNReal.measurable_ofReal.comp ((((Finset.measurable_sum _ fun i _ => hc.measurable.comp
    (measurable_pi_iff.mpr fun a => Rates.measurable_rowdot i (u a))).div_const _).sub_const _).pow_const 2)

/-- The entry test functions φ(y_a) φ(y_b) of an L-Lipschitz φ are `PL1` with A = 2 L |φ 0|, B = L². -/
lemma entry_pl1 {φ : ℝ → ℝ} {L : ℝ} (hφ : ∀ y y', |φ y - φ y'| ≤ L * |y - y'|) (a b : Fin K) :
    PL1 (fun y : Fin K → ℝ => φ (y a) * φ (y b)) (2 * L * |φ 0|) (L ^ 2) := by
  have hL := Rates.lip_nonneg hφ
  intro y y'
  have hga := Rates.lip_growth hφ (y b)
  have hgb := Rates.lip_growth hφ (y' a)
  have ha : |y a - y' a| ≤ l1 (y - y') := by
    unfold l1
    exact Finset.single_le_sum (f := fun c => |(y - y') c|) (fun c _ => abs_nonneg _) (Finset.mem_univ a)
  have hb : |y b - y' b| ≤ l1 (y - y') := by
    unfold l1
    exact Finset.single_le_sum (f := fun c => |(y - y') c|) (fun c _ => abs_nonneg _) (Finset.mem_univ b)
  have hya : |y' a| ≤ l1 y' := by
    unfold l1
    exact Finset.single_le_sum (f := fun c => |y' c|) (fun c _ => abs_nonneg _) (Finset.mem_univ a)
  have hyb : |y b| ≤ l1 y := by
    unfold l1
    exact Finset.single_le_sum (f := fun c => |y c|) (fun c _ => abs_nonneg _) (Finset.mem_univ b)
  have hl0 := l1_nonneg (y - y')
  have e : φ (y a) * φ (y b) - φ (y' a) * φ (y' b)
      = (φ (y a) - φ (y' a)) * φ (y b) + φ (y' a) * (φ (y b) - φ (y' b)) := by ring
  rw [e]
  refine (abs_add_le _ _).trans ?_
  rw [abs_mul, abs_mul]
  have h1 : |φ (y a) - φ (y' a)| * |φ (y b)| ≤ (L * l1 (y - y')) * (|φ 0| + L * l1 y) := by
    refine mul_le_mul ((hφ _ _).trans (mul_le_mul_of_nonneg_left ha hL)) ?_ (abs_nonneg _) (mul_nonneg hL hl0)
    have := mul_le_mul_of_nonneg_left hyb hL
    linarith
  have h2 : |φ (y' a)| * |φ (y b) - φ (y' b)| ≤ (|φ 0| + L * l1 y') * (L * l1 (y - y')) := by
    refine mul_le_mul ?_ ((hφ _ _).trans (mul_le_mul_of_nonneg_left hb hL)) (abs_nonneg _)
      (add_nonneg (abs_nonneg _) (mul_nonneg hL (l1_nonneg _)))
    have := mul_le_mul_of_nonneg_left hya hL
    have h' := Rates.lip_growth hφ (y' a)
    linarith
  nlinarith

lemma entry_continuous {φ : ℝ → ℝ} {L : ℝ} (hφ : ∀ y y', |φ y - φ y'| ≤ L * |y - y'|) (a b : Fin K) :
    Continuous fun y : Fin K → ℝ => φ (y a) * φ (y b) := by
  have hc := Rates.lip_continuous hφ
  exact (hc.comp (continuous_apply a)).mul (hc.comp (continuous_apply b))

lemma varC0_nonneg (A B : ℝ) {tS : ℝ} (ht : 0 ≤ tS) : 0 ≤ varC0 A B K tS := by
  unfold varC0
  positivity

lemma varC1_nonneg (A B : ℝ) {tS : ℝ} (ht : 0 < tS) : 0 ≤ varC1 A B K tS := by
  unfold varC1
  positivity

lemma meanC_nonneg (A B tS : ℝ) {lam : ℝ} (hA : 0 ≤ A) (hB : 0 ≤ B) (hlam : 0 < lam) :
    0 ≤ meanC A B K tS lam := by
  unfold meanC
  positivity

lemma gramConst_nonneg (σ : ℝ) (φ : ℝ → ℝ) {L : ℝ} (hL : 0 ≤ L) {d0 : ℕ} (x : Fin K → Fin d0 → ℝ)
    (hK : 0 < K) (lam : ℕ → ℝ) {n : ℕ} :
    ∀ l, (∀ k < l, KPD σ φ x lam k) → 0 ≤ gramConst σ φ L x lam n l
  | 0, _ => le_rfl
  | l + 1, hS => by
      have ih := gramConst_nonneg σ φ hL x hK lam (n := n) l fun k hk => hS k (Nat.lt_succ_of_lt hk)
      obtain ⟨hlam, hq⟩ := hS l (Nat.lt_succ_self l)
      have htS := trK_pos hK hlam hq
      have hA : 0 ≤ 2 * L * |φ 0| := by positivity
      have hB : 0 ≤ L ^ 2 := sq_nonneg _
      have h0 := varC0_nonneg (K := K) (2 * L * |φ 0|) (L ^ 2) htS.le
      have h1 := varC1_nonneg (K := K) (2 * L * |φ 0|) (L ^ 2) htS
      have h2 := meanC_nonneg (K := K) _ _ (trK (kernelK σ φ x l)) hA hB hlam
      simp only [gramConst]
      positivity

/-- **Induction over depth.** E ‖empG_l − P_l‖²_F ≤ C_l(n)/n, for φ L-Lipschitz (unbounded allowed), K inputs,
    every width n ≥ 1, as long as the limit kernels Σ_k, k < l, are positive definite (S_k ≥ lam_k I). -/
theorem gram_mse (d0 : ℕ) (hK : 0 < K) (x : Fin K → Fin d0 → ℝ) (σ : ℝ) {φ : ℝ → ℝ} {L : ℝ}
    (hφ : ∀ y y', |φ y - φ y'| ≤ L * |y - y'|) (lam : ℕ → ℝ) {n : ℕ} (hn : 0 < n) :
    ∀ l, (∀ k < l, KPD σ φ x lam k) →
      ∫⁻ ω, ENNReal.ofReal (fro2 (empG d0 n σ φ x l ω - postKernelK σ φ x l)) ∂(law d0 n l)
        ≤ ENNReal.ofReal (gramConst σ φ L x lam n l / n)
  | 0, _ => by
      have h0 : ∀ ω : Space d0 n 0, fro2 (empG d0 n σ φ x 0 ω - postKernelK σ φ x 0) = 0 := by
        intro ω
        have : empG d0 n σ φ x 0 ω - postKernelK σ φ x 0 = 0 := by
          ext a b
          simp [empG, postKernelK, meanGram, post, fanIn]
        rw [this, fro2_zero]
      simp only [h0, ENNReal.ofReal_zero, lintegral_zero]
      exact zero_le
  | l + 1, hS => by
      have ih := gram_mse d0 hK x σ hφ lam hn l fun k hk => hS k (Nat.lt_succ_of_lt hk)
      obtain ⟨hlam, hq⟩ := hS l (Nat.lt_succ_self l)
      have hSpsd := kernelK_psd (hS l (Nat.lt_succ_self l))
      have hL := Rates.lip_nonneg hφ
      have hnpos : (0 : ℝ) < n := by exact_mod_cast hn
      have htS := trK_pos hK hlam hq
      have hA : 0 ≤ 2 * L * |φ 0| := by positivity
      have hB : 0 ≤ L ^ 2 := sq_nonneg _
      have hC0 := gramConst_nonneg σ φ hL x hK lam (n := n) l fun k hk => hS k (Nat.lt_succ_of_lt hk)
      set S := kernelK σ φ x l with hSdef
      set tS := trK S with htSdef
      refine (lintegral_prod_le _).trans ?_
      -- the per-draw bound
      have hstep : ∀ ω : Space d0 n l,
          ∫⁻ W, ENNReal.ofReal (fro2 (empG d0 n σ φ x (l + 1) (ω, W) - postKernelK σ φ x (l + 1)))
              ∂(weightLaw n (fanIn d0 n l))
            ≤ ENNReal.ofReal (K ^ 2 * ((varC0 (2 * L * |φ 0|) (L ^ 2) K tS
                  + varC1 (2 * L * |φ 0|) (L ^ 2) K tS
                    * (σ ^ 4 * fro2 (empG d0 n σ φ x l ω - postKernelK σ φ x l))) / n
                + meanC (2 * L * |φ 0|) (L ^ 2) K tS (lam l)
                    * (σ ^ 4 * fro2 (empG d0 n σ φ x l ω - postKernelK σ φ x l)))) := by
        intro ω
        set u : Fin K → Fin (fanIn d0 n l) → ℝ :=
          fun c => (σ / Real.sqrt (fanIn d0 n l)) • post d0 n σ φ (x c) l ω with hu
        have hδ : fro2 (gramM u - S) = σ ^ 4 * fro2 (empG d0 n σ φ x l ω - postKernelK σ φ x l) := by
          have h1 : gramM u = σ ^ 2 • empG d0 n σ φ x l ω := gramM_scaled σ _
          have h2 : S = σ ^ 2 • postKernelK σ φ x l := rfl
          rw [h1, h2, ← smul_sub, fro2_smul]
          ring
        have hent : ∀ a b : Fin K, ∫⁻ W, ENNReal.ofReal
              (((empG d0 n σ φ x (l + 1) (ω, W) a b) - postKernelK σ φ x (l + 1) a b) ^ 2)
              ∂(weightLaw n (fanIn d0 n l))
            ≤ ENNReal.ofReal ((varC0 (2 * L * |φ 0|) (L ^ 2) K tS
                  + varC1 (2 * L * |φ 0|) (L ^ 2) K tS
                    * (σ ^ 4 * fro2 (empG d0 n σ φ x l ω - postKernelK σ φ x l))) / n
                + meanC (2 * L * |φ 0|) (L ^ 2) K tS (lam l)
                    * (σ ^ 4 * fro2 (empG d0 n σ φ x l ω - postKernelK σ φ x l))) := by
          intro a b
          have h := layer_entry (n := n) hn hK u hA hB (entry_pl1 hφ a b) (entry_continuous hφ a b)
            hSpsd hlam hq
          rw [hδ] at h
          have e : ∀ W : Fin n → Fin (fanIn d0 n l) → ℝ,
              ENNReal.ofReal (((empG d0 n σ φ x (l + 1) (ω, W) a b) - postKernelK σ φ x (l + 1) a b) ^ 2)
              = ENNReal.ofReal (((∑ i, (fun y : Fin K → ℝ => φ (y a) * φ (y b))
                  (fun c => W i ⬝ᵥ u c)) / n - gaussK S (fun y : Fin K → ℝ => φ (y a) * φ (y b))) ^ 2) := by
            intro W
            rw [empG_succ]
            rfl
          simp_rw [e]
          exact h
        have hsum : ∀ W : Fin n → Fin (fanIn d0 n l) → ℝ,
            ENNReal.ofReal (fro2 (empG d0 n σ φ x (l + 1) (ω, W) - postKernelK σ φ x (l + 1)))
              = ∑ a, ∑ b, ENNReal.ofReal
                  (((empG d0 n σ φ x (l + 1) (ω, W) a b) - postKernelK σ φ x (l + 1) a b) ^ 2) := by
          intro W
          rw [ofReal_fro2]
          simp only [Matrix.sub_apply]

        have hmeas : ∀ a b : Fin K, Measurable fun W : Fin n → Fin (fanIn d0 n l) → ℝ =>
            ENNReal.ofReal (((empG d0 n σ φ x (l + 1) (ω, W) a b) - postKernelK σ φ x (l + 1) a b) ^ 2) := by
          intro a b
          have : (fun W : Fin n → Fin (fanIn d0 n l) → ℝ =>
              ENNReal.ofReal (((empG d0 n σ φ x (l + 1) (ω, W) a b) - postKernelK σ φ x (l + 1) a b) ^ 2))
              = fun W => ENNReal.ofReal (((∑ i, (fun y : Fin K → ℝ => φ (y a) * φ (y b))
                  (fun c => W i ⬝ᵥ u c)) / n - gaussK S (fun y : Fin K → ℝ => φ (y a) * φ (y b))) ^ 2) := by
            funext W
            rw [empG_succ]
            rfl
          rw [this]
          exact measurable_rowAvg u (entry_continuous hφ a b) _
        simp_rw [hsum]
        rw [lintegral_finset_sum _ fun a _ => Finset.measurable_sum _ fun b _ => hmeas a b]
        calc ∑ a, ∫⁻ W, ∑ b, ENNReal.ofReal
                (((empG d0 n σ φ x (l + 1) (ω, W) a b) - postKernelK σ φ x (l + 1) a b) ^ 2)
                ∂(weightLaw n (fanIn d0 n l))
            = ∑ a, ∑ b, ∫⁻ W, ENNReal.ofReal
                (((empG d0 n σ φ x (l + 1) (ω, W) a b) - postKernelK σ φ x (l + 1) a b) ^ 2)
                ∂(weightLaw n (fanIn d0 n l)) := by
              refine Finset.sum_congr rfl fun a _ => ?_
              rw [lintegral_finset_sum _ fun b _ => hmeas a b]
          _ ≤ ∑ _a : Fin K, ∑ _b : Fin K, ENNReal.ofReal ((varC0 (2 * L * |φ 0|) (L ^ 2) K tS
                  + varC1 (2 * L * |φ 0|) (L ^ 2) K tS
                    * (σ ^ 4 * fro2 (empG d0 n σ φ x l ω - postKernelK σ φ x l))) / n
                + meanC (2 * L * |φ 0|) (L ^ 2) K tS (lam l)
                    * (σ ^ 4 * fro2 (empG d0 n σ φ x l ω - postKernelK σ φ x l))) :=
              Finset.sum_le_sum fun a _ => Finset.sum_le_sum fun b _ => hent a b
          _ = ENNReal.ofReal (K ^ 2 * ((varC0 (2 * L * |φ 0|) (L ^ 2) K tS
                  + varC1 (2 * L * |φ 0|) (L ^ 2) K tS
                    * (σ ^ 4 * fro2 (empG d0 n σ φ x l ω - postKernelK σ φ x l))) / n
                + meanC (2 * L * |φ 0|) (L ^ 2) K tS (lam l)
                    * (σ ^ 4 * fro2 (empG d0 n σ φ x l ω - postKernelK σ φ x l)))) := by
              have hnn : 0 ≤ (varC0 (2 * L * |φ 0|) (L ^ 2) K tS
                  + varC1 (2 * L * |φ 0|) (L ^ 2) K tS
                    * (σ ^ 4 * fro2 (empG d0 n σ φ x l ω - postKernelK σ φ x l))) / n
                + meanC (2 * L * |φ 0|) (L ^ 2) K tS (lam l)
                    * (σ ^ 4 * fro2 (empG d0 n σ φ x l ω - postKernelK σ φ x l)) := by
                have h0 := varC0_nonneg (K := K) (2 * L * |φ 0|) (L ^ 2) htS.le
                have h1 := varC1_nonneg (K := K) (2 * L * |φ 0|) (L ^ 2) htS
                have h2 := meanC_nonneg (K := K) _ _ tS hA hB hlam
                have h3 := fro2_nonneg (empG d0 n σ φ x l ω - postKernelK σ φ x l)
                positivity
              have e1 : ∑ _a : Fin K, ∑ _b : Fin K, ENNReal.ofReal ((varC0 (2 * L * |φ 0|) (L ^ 2) K tS
                  + varC1 (2 * L * |φ 0|) (L ^ 2) K tS
                    * (σ ^ 4 * fro2 (empG d0 n σ φ x l ω - postKernelK σ φ x l))) / n
                + meanC (2 * L * |φ 0|) (L ^ 2) K tS (lam l)
                    * (σ ^ 4 * fro2 (empG d0 n σ φ x l ω - postKernelK σ φ x l)))
                  = ENNReal.ofReal (∑ _a : Fin K, ∑ _b : Fin K, ((varC0 (2 * L * |φ 0|) (L ^ 2) K tS
                  + varC1 (2 * L * |φ 0|) (L ^ 2) K tS
                    * (σ ^ 4 * fro2 (empG d0 n σ φ x l ω - postKernelK σ φ x l))) / n
                + meanC (2 * L * |φ 0|) (L ^ 2) K tS (lam l)
                    * (σ ^ 4 * fro2 (empG d0 n σ φ x l ω - postKernelK σ φ x l)))) := by
                rw [ENNReal.ofReal_sum_of_nonneg (fun a _ => Finset.sum_nonneg fun b _ => hnn)]
                refine Finset.sum_congr rfl fun a _ => ?_
                rw [ENNReal.ofReal_sum_of_nonneg (fun b _ => hnn)]
              rw [e1]
              congr 1
              simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
              ring
      refine (lintegral_mono fun ω => hstep ω).trans ?_
      -- integrate the affine bound
      have h0 := varC0_nonneg (K := K) (2 * L * |φ 0|) (L ^ 2) htS.le
      have h1 := varC1_nonneg (K := K) (2 * L * |φ 0|) (L ^ 2) htS
      have h2 := meanC_nonneg (K := K) _ _ tS hA hB hlam
      refine (Rates.lintegral_affine_le (law d0 n l)
        (fun ω => K ^ 2 * ((varC0 (2 * L * |φ 0|) (L ^ 2) K tS
                  + varC1 (2 * L * |φ 0|) (L ^ 2) K tS
                    * (σ ^ 4 * fro2 (empG d0 n σ φ x l ω - postKernelK σ φ x l))) / n
                + meanC (2 * L * |φ 0|) (L ^ 2) K tS (lam l)
                    * (σ ^ 4 * fro2 (empG d0 n σ φ x l ω - postKernelK σ φ x l))))
        (fun ω => fro2 (empG d0 n σ φ x l ω - postKernelK σ φ x l))
        (α := K ^ 2 * (varC0 (2 * L * |φ 0|) (L ^ 2) K tS / n))
        (β := K ^ 2 * (varC1 (2 * L * |φ 0|) (L ^ 2) K tS / n + meanC (2 * L * |φ 0|) (L ^ 2) K tS (lam l))
          * σ ^ 4)
        (B := gramConst σ φ L x lam n l / n)
        (by positivity) (by positivity) (div_nonneg hC0 hnpos.le) (fun ω => fro2_nonneg _)
        (fun ω => le_of_eq (by ring)) ih).trans (le_of_eq ?_)
      congr 1
      have hn0 : (n : ℝ) ≠ 0 := hnpos.ne'
      simp only [gramConst, ← hSdef, ← htSdef]
      field_simp

end TensorEngine.RatesPair
