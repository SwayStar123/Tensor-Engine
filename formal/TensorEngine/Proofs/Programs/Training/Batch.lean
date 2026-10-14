/- T μP SGD steps on a fixed finite batch ξ_0, ..., ξ_(B-1) (one loss gradient per (step, sample)), including
   relu by the sandwich argument.

   * `trajB_rows` (exact, every width): after t steps every row (U_i, v_i) is the per-row recursion `rsB t` of
     the initial row at the realised loss gradients χ_(s,b) = `chiHatB` (s B + b); `chiHatB_eq`: χ_p is ℓ'_b of a
     row average, so batch SGD is a row program (`rowProg_limit`).
   * `batchSGD_limit_of_rule`: χ_p → χ̊_p = `thetaStarB p`, and the test output and feature change after t
     steps converge, for any φ' for which φ'(pre-activation) is `LPS`:
       - `batchSGD_limit`: φ' Lipschitz (tanh, sigmoid, gelu, silu);
       - `batchSGD_limit_jump`: φ' bounded, measurable, Lipschitz on each side of 0 (relu' with any value at 0),
         under `NoAtom`: the limit pre-activations of the training inputs have no atom at 0 at every step;
         `noAtom_zero`: at step 0 they have none (a nonzero linear functional of a Gaussian row). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.Training.Limit
import TensorEngine.Proofs.Programs.Training.RowProg

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.Training

variable {d : ℕ}

lemma hid_eq_hu {n : ℕ} (U : Fin n → Fin d → ℝ) (x : Fin d → ℝ) (i : Fin n) : hid U x i = hu (U i) x := by
  rw [hid_apply]
  rfl

lemma mul_add_div_self {B t b : ℕ} (hb : b < B) : (t * B + b) / B = t := by
  have hB : 0 < B := lt_of_le_of_lt (Nat.zero_le b) hb
  rw [Nat.add_comm, Nat.add_mul_div_right _ _ hB, Nat.div_eq_of_lt hb, zero_add]

lemma mul_add_mod_self {B t b : ℕ} (hb : b < B) : (t * B + b) % B = b := by
  rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hb]

/-- `rsB t` reads θ_0, ..., θ_(tB-1) only. -/
lemma rsB_congr (φ φ' : ℝ → ℝ) (η : ℝ) (B : ℕ) (ξs : ℕ → Fin d → ℝ) :
    ∀ (t : ℕ) (θ θ' : ℕ → ℝ), (∀ s < t * B, θ s = θ' s) → ∀ r, rsB φ φ' η B ξs t θ r = rsB φ φ' η B ξs t θ' r
  | 0 => fun _ _ _ _ => rfl
  | t + 1 => fun θ θ' h r => by
      have ih := rsB_congr φ φ' η B ξs t θ θ' (fun s hs => h s (by nlinarith)) r
      have hθ : ∀ b ∈ Finset.range B, θ (t * B + b) = θ' (t * B + b) := fun b hb =>
        h _ (by rw [Finset.mem_range] at hb; nlinarith)
      simp only [rsB, ih]
      congr 1
      · funext j
        congr 3
        exact Finset.sum_congr rfl fun b hb => by rw [hθ b hb]
      · congr 3
        exact Finset.sum_congr rfl fun b hb => by rw [hθ b hb]

lemma fRowB_congr (φ φ' : ℝ → ℝ) (η : ℝ) (B : ℕ) (ξs : ℕ → Fin d → ℝ) (p : ℕ) (θ θ' : ℕ → ℝ)
    (h : ∀ s < p, θ s = θ' s) (r : Fin (d + 1) → ℝ) : fRowB φ φ' η B ξs p θ r = fRowB φ φ' η B ξs p θ' r := by
  unfold fRowB
  rw [rsB_congr φ φ' η B ξs (p / B) θ θ' (fun s hs => h s (lt_of_lt_of_le hs (Nat.div_mul_le_self p B))) r]

/-! ### Exactly at every width -/

theorem trajB_rows {n : ℕ} (φ φ' : ℝ → ℝ) (dloss : ℕ → ℝ → ℝ) (η : ℝ) {B : ℕ} (ξs : ℕ → Fin d → ℝ)
    (E : Fin n → Fin (d + 1) → ℝ) :
    ∀ (t : ℕ) (i : Fin n), (trajB φ φ' dloss η B ξs E t).1 i = (rsB φ φ' η B ξs t (chiHatB φ φ' dloss η B ξs E) (E i)).1 ∧
      (trajB φ φ' dloss η B ξs E t).2 i = (rsB φ φ' η B ξs t (chiHatB φ φ' dloss η B ξs E) (E i)).2
  | 0 => fun i => ⟨rfl, rfl⟩
  | t + 1 => fun i => by
      obtain ⟨h1, h2⟩ := trajB_rows φ φ' dloss η ξs E t i
      have hn : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 (Fin.pos i).ne'
      have hχ : ∀ b ∈ Finset.range B, dloss b (out φ (1 / n) (trajB φ φ' dloss η B ξs E t).1
          (trajB φ φ' dloss η B ξs E t).2 (ξs b)) = chiHatB φ φ' dloss η B ξs E (t * B + b) := by
        intro b hb
        rw [Finset.mem_range] at hb
        simp only [chiHatB, mul_add_div_self hb, mul_add_mod_self hb]
      have hh : ∀ b, hid (trajB φ φ' dloss η B ξs E t).1 (ξs b) i
          = hu (rsB φ φ' η B ξs t (chiHatB φ φ' dloss η B ξs E) (E i)).1 (ξs b) := by
        intro b
        rw [hid_eq_hu, h1]
      have key : ∀ S : ℝ, η * n * (S * (1 / n) / B) = η * (S / B) := fun S => by field_simp
      simp only [trajB]
      refine ⟨?_, ?_⟩
      · funext j
        simp only [stepUB, rsB, gradU]
        rw [h1]
        have hs : ∑ b ∈ Finset.range B, dloss b (out φ (1 / n) (trajB φ φ' dloss η B ξs E t).1
              (trajB φ φ' dloss η B ξs E t).2 (ξs b)) * (1 / n) * (trajB φ φ' dloss η B ξs E t).2 i
              * φ' (hid (trajB φ φ' dloss η B ξs E t).1 (ξs b) i) * ξs b j * (1 / Real.sqrt d)
            = (∑ b ∈ Finset.range B, chiHatB φ φ' dloss η B ξs E (t * B + b)
              * ((rsB φ φ' η B ξs t (chiHatB φ φ' dloss η B ξs E) (E i)).2
                * φ' (hu (rsB φ φ' η B ξs t (chiHatB φ φ' dloss η B ξs E) (E i)).1 (ξs b)))
              * (ξs b j * (1 / Real.sqrt d))) * (1 / n) := by
          rw [Finset.sum_mul]
          refine Finset.sum_congr rfl fun b hb => ?_
          rw [hχ b hb, hh b, h2]
          ring
        rw [hs, key]
      · simp only [stepVB, rsB, gradV]
        rw [h2]
        have hs : ∑ b ∈ Finset.range B, dloss b (out φ (1 / n) (trajB φ φ' dloss η B ξs E t).1
              (trajB φ φ' dloss η B ξs E t).2 (ξs b)) * (1 / n) * φ (hid (trajB φ φ' dloss η B ξs E t).1 (ξs b) i)
            = (∑ b ∈ Finset.range B, chiHatB φ φ' dloss η B ξs E (t * B + b)
              * φ (hu (rsB φ φ' η B ξs t (chiHatB φ φ' dloss η B ξs E) (E i)).1 (ξs b))) * (1 / n) := by
          rw [Finset.sum_mul]
          refine Finset.sum_congr rfl fun b hb => ?_
          rw [hχ b hb, hh b]
          ring
        rw [hs, key]

/-- The output after t steps on any input x: (1/n) Σ_i v^t_i φ(⟨u^t_i, x⟩/√d). -/
theorem out_trajB_eq {n : ℕ} (φ φ' : ℝ → ℝ) (dloss : ℕ → ℝ → ℝ) (η : ℝ) {B : ℕ} (ξs : ℕ → Fin d → ℝ)
    (E : Fin n → Fin (d + 1) → ℝ) (t : ℕ) (x : Fin d → ℝ) :
    out φ (1 / n) (trajB φ φ' dloss η B ξs E t).1 (trajB φ φ' dloss η B ξs E t).2 x
      = (∑ i, (rsB φ φ' η B ξs t (chiHatB φ φ' dloss η B ξs E) (E i)).2
          * φ (hu (rsB φ φ' η B ξs t (chiHatB φ φ' dloss η B ξs E) (E i)).1 x)) / n := by
  rw [out_eq, ← div_eq_mul_one_div]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  obtain ⟨h1, h2⟩ := trajB_rows φ φ' dloss η ξs E t i
  rw [hid_eq_hu, h1, h2]

theorem chiHatB_eq {n : ℕ} (φ φ' : ℝ → ℝ) (dloss : ℕ → ℝ → ℝ) (η : ℝ) {B : ℕ} (ξs : ℕ → Fin d → ℝ)
    (E : Fin n → Fin (d + 1) → ℝ) (p : ℕ) :
    chiHatB φ φ' dloss η B ξs E p
      = dloss (p % B) ((∑ i, fRowB φ φ' η B ξs p (chiHatB φ φ' dloss η B ξs E) (E i)) / n) := by
  conv_lhs => unfold chiHatB
  rw [out_trajB_eq]
  rfl

/-! ### The rows are `LPS` -/

lemma LPS.hu {T : ℕ} {θ0 : ℕ → ℝ} {u : (ℕ → ℝ) → (Fin (d + 1) → ℝ) → Fin d → ℝ}
    (hu' : ∀ j, LPS T (fun θ r => u θ r j) θ0) (x : Fin d → ℝ) :
    LPS T (fun θ r => hu (u θ r) x) θ0 :=
  ((LPS.sum Finset.univ fun j _ => (hu' j).mul (LPS.const (x j))).mul (LPS.const (1 / Real.sqrt d))).congr
    fun _ _ => rfl

theorem rsB_LPS {φ φ' : ℝ → ℝ} {Lφ : ℝ} (hφ : ∀ x y, |φ x - φ y| ≤ Lφ * |x - y|) (η : ℝ) (B : ℕ)
    (ξs : ℕ → Fin d → ℝ) (T : ℕ) (θ0 : ℕ → ℝ) (P : ((ℕ → ℝ) → (Fin (d + 1) → ℝ) → ℝ) → Prop)
    (hrule : ∀ F, LPS T F θ0 → P F → LPS T (fun θ r => φ' (F θ r)) θ0)
    (hP : ∀ s b, b < B → P (fun θ r => hu (rsB φ φ' η B ξs s θ r).1 (ξs b))) :
    ∀ t, t * B ≤ T → (∀ j, LPS T (fun θ r => (rsB φ φ' η B ξs t θ r).1 j) θ0) ∧
      LPS T (fun θ r => (rsB φ φ' η B ξs t θ r).2) θ0
  | 0, _ => ⟨fun j => LPS.of_row (measurable_pi_apply _) zero_le_one 1 fun r => by
        rw [pow_one, one_mul]
        exact (show |r j.castSucc| ≤ ‖r‖ by simpa [Real.norm_eq_abs] using norm_le_pi_norm r j.castSucc).trans (le_one_add_norm r),
      LPS.of_row measurable_vrow zero_le_one 1 fun r => by
        rw [pow_one, one_mul]
        exact (abs_vrow_le r).trans (le_one_add_norm r)⟩
  | t + 1, ht => by
      obtain ⟨hu', hv⟩ := rsB_LPS hφ η B ξs T θ0 P hrule hP t (by nlinarith)
      have hh : ∀ b, LPS T (fun θ r => hu (rsB φ φ' η B ξs t θ r).1 (ξs b)) θ0 := fun b => LPS.hu hu' (ξs b)
      have hc : ∀ b ∈ Finset.range B, LPS (k := d + 1) T (fun θ _ => θ (t * B + b)) θ0 := fun b hb =>
        LPS.coord (by rw [Finset.mem_range] at hb; nlinarith)
      refine ⟨fun j => ?_, ?_⟩
      · have hs := LPS.sum (Finset.range B) fun b hb =>
          ((hc b hb).mul (hv.mul (hrule _ (hh b) (hP t b (Finset.mem_range.1 hb))))).mul
            (LPS.const (k := d + 1) (T := T) (θ0 := θ0) (ξs b j * (1 / Real.sqrt d)))
        exact ((hu' j).sub ((hs.mul (LPS.const (1 / (B : ℝ)))).const_mul η)).congr fun θ r => by
          simp only [rsB]
          ring
      · have hs := LPS.sum (Finset.range B) fun b hb => (hc b hb).mul ((hh b).comp hφ)
        exact (hv.sub ((hs.mul (LPS.const (1 / (B : ℝ)))).const_mul η)).congr fun θ r => by
          simp only [rsB]
          ring

/-! ### The limit -/

/-- **Batch SGD, T steps, any admissible φ'.** -/
theorem batchSGD_limit_of_rule {φ φ' : ℝ → ℝ} {dloss : ℕ → ℝ → ℝ} {Lφ : ℝ}
    (hφ : ∀ x y, |φ x - φ y| ≤ Lφ * |x - y|) (hℓ : ∀ b, Continuous (dloss b)) (η : ℝ) {B : ℕ}
    (ξs : ℕ → Fin d → ℝ) (P : ((ℕ → ℝ) → (Fin (d + 1) → ℝ) → ℝ) → Prop)
    (hrule : ∀ T F, LPS T F (thetaStarB φ φ' dloss η B ξs) → P F →
      LPS T (fun θ r => φ' (F θ r)) (thetaStarB φ φ' dloss η B ξs))
    (hP : ∀ s b, b < B → P (fun θ r => hu (rsB φ φ' η B ξs s θ r).1 (ξs b))) :
    (∀ p, CvP (fun n => Limits.weightLaw n (d + 1)) (fun _ E => chiHatB φ φ' dloss η B ξs E p)
        (thetaStarB φ φ' dloss η B ξs p)) ∧
    (∀ (t : ℕ) (x : Fin d → ℝ), CvP (fun n => Limits.weightLaw n (d + 1))
        (fun n E => out φ (1 / n) (trajB φ φ' dloss η B ξs E t).1 (trajB φ φ' dloss η B ξs E t).2 x)
        (∫ r, (rsB φ φ' η B ξs t (thetaStarB φ φ' dloss η B ξs) r).2
          * φ (hu (rsB φ φ' η B ξs t (thetaStarB φ φ' dloss η B ξs) r).1 x) ∂(stdPi (d + 1)))) ∧
    (∀ (t : ℕ) (x : Fin d → ℝ), CvP (fun n => Limits.weightLaw n (d + 1))
        (fun n E => Ops.meanSquare n (fun i => hid (trajB φ φ' dloss η B ξs E t).1 x i - hid (Ue E) x i))
        (∫ r, (hu (rsB φ φ' η B ξs t (thetaStarB φ φ' dloss η B ξs) r).1 x - hu (Fin.init r) x) ^ 2
          ∂(stdPi (d + 1)))) := by
  set θs := thetaStarB φ φ' dloss η B ξs
  have hrows : ∀ T t, t * B ≤ T → (∀ j, LPS T (fun θ r => (rsB φ φ' η B ξs t θ r).1 j) θs) ∧
      LPS T (fun θ r => (rsB φ φ' η B ξs t θ r).2) θs := fun T =>
    rsB_LPS hφ η B ξs T θs P (hrule T) hP
  have hchi : ∀ p, CvP (fun n => Limits.weightLaw n (d + 1)) (fun _ E => chiHatB φ φ' dloss η B ξs E p) (θs p) := by
    refine rowProg_limit (fun p => dloss (p % B)) (fRowB φ φ' η B ξs) (fun p => hℓ _)
      (fRowB_congr φ φ' η B ξs) (fun p => ?_) (fun n E p => chiHatB_eq φ φ' dloss η ξs E p)
    obtain ⟨hu', hv⟩ := hrows p (p / B) (Nat.div_mul_le_self p B)
    exact hv.mul ((LPS.hu hu' _).comp hφ)
  refine ⟨hchi, fun t x => ?_, fun t x => ?_⟩
  · obtain ⟨hu', hv⟩ := hrows (t * B) t le_rfl
    have hL := lln_LPS (hv.mul ((LPS.hu hu' x).comp hφ)) (θ := fun n E => chiHatB φ φ' dloss η B ξs E)
      (fun s _ => hchi s)
    exact CvP.congr (fun n E => (out_trajB_eq φ φ' dloss η ξs E t x).symm) hL
  · obtain ⟨hu', -⟩ := hrows (t * B) t le_rfl
    have h0 : LPS (t * B) (fun _ r => hu (Fin.init r) x) θs :=
      LPS.hu (fun j => LPS.of_row (measurable_pi_apply _) zero_le_one 1 fun r => by
        rw [pow_one, one_mul]
        exact (show |r j.castSucc| ≤ ‖r‖ by simpa [Real.norm_eq_abs] using norm_le_pi_norm r j.castSucc).trans (le_one_add_norm r)) x
    have hF : LPS (t * B) (fun θ r => (hu (rsB φ φ' η B ξs t θ r).1 x - hu (Fin.init r) x) ^ 2) θs :=
      (((LPS.hu hu' x).sub h0).mul ((LPS.hu hu' x).sub h0)).congr fun θ r => by ring
    have hL := lln_LPS hF (θ := fun n E => chiHatB φ φ' dloss η B ξs E) (fun s _ => hchi s)
    refine CvP.congr (fun n E => ?_) hL
    rw [Ops.meanSquare_eq]
    congr 1
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [hid_eq_hu, hid_eq_hu, (trajB_rows φ φ' dloss η ξs E t i).1]
    rfl

/-- **Batch SGD, T steps, φ' Lipschitz** (tanh, sigmoid, gelu, silu). -/
theorem batchSGD_limit {φ φ' : ℝ → ℝ} {dloss : ℕ → ℝ → ℝ} {Lφ Lφ' : ℝ}
    (hφ : ∀ x y, |φ x - φ y| ≤ Lφ * |x - y|) (hφ' : ∀ x y, |φ' x - φ' y| ≤ Lφ' * |x - y|)
    (hℓ : ∀ b, Continuous (dloss b)) (η : ℝ) {B : ℕ} (ξs : ℕ → Fin d → ℝ) :
    (∀ p, CvP (fun n => Limits.weightLaw n (d + 1)) (fun _ E => chiHatB φ φ' dloss η B ξs E p)
        (thetaStarB φ φ' dloss η B ξs p)) ∧
    (∀ (t : ℕ) (x : Fin d → ℝ), CvP (fun n => Limits.weightLaw n (d + 1))
        (fun n E => out φ (1 / n) (trajB φ φ' dloss η B ξs E t).1 (trajB φ φ' dloss η B ξs E t).2 x)
        (∫ r, (rsB φ φ' η B ξs t (thetaStarB φ φ' dloss η B ξs) r).2
          * φ (hu (rsB φ φ' η B ξs t (thetaStarB φ φ' dloss η B ξs) r).1 x) ∂(stdPi (d + 1)))) ∧
    (∀ (t : ℕ) (x : Fin d → ℝ), CvP (fun n => Limits.weightLaw n (d + 1))
        (fun n E => Ops.meanSquare n (fun i => hid (trajB φ φ' dloss η B ξs E t).1 x i - hid (Ue E) x i))
        (∫ r, (hu (rsB φ φ' η B ξs t (thetaStarB φ φ' dloss η B ξs) r).1 x - hu (Fin.init r) x) ^ 2
          ∂(stdPi (d + 1)))) :=
  batchSGD_limit_of_rule hφ hℓ η ξs (fun _ => True) (fun _ _ hF _ => hF.comp hφ') (fun _ _ _ => trivial)

/-- **Batch SGD, T steps, relu-type φ'** (bounded, measurable, Lipschitz on each side of 0; relu' = 1[x > 0]
    with any value at 0), assuming the limit pre-activations of the training inputs have no atom at 0. -/
theorem batchSGD_limit_jump {φ φ' : ℝ → ℝ} {dloss : ℕ → ℝ → ℝ} {Lφ M L' : ℝ}
    (hφ : ∀ x y, |φ x - φ y| ≤ Lφ * |x - y|) (hφ'm : Measurable φ') (hM : ∀ x, |φ' x| ≤ M) (hL' : 0 ≤ L')
    (hpos : ∀ x y, 0 < x → 0 < y → |φ' x - φ' y| ≤ L' * |x - y|)
    (hneg : ∀ x y, x < 0 → y < 0 → |φ' x - φ' y| ≤ L' * |x - y|)
    (hℓ : ∀ b, Continuous (dloss b)) (η : ℝ) {B : ℕ} (ξs : ℕ → Fin d → ℝ)
    (hatom : ∀ s b, b < B →
      stdPi (d + 1) {r | hu (rsB φ φ' η B ξs s (thetaStarB φ φ' dloss η B ξs) r).1 (ξs b) = 0} = 0) :
    (∀ p, CvP (fun n => Limits.weightLaw n (d + 1)) (fun _ E => chiHatB φ φ' dloss η B ξs E p)
        (thetaStarB φ φ' dloss η B ξs p)) ∧
    (∀ (t : ℕ) (x : Fin d → ℝ), CvP (fun n => Limits.weightLaw n (d + 1))
        (fun n E => out φ (1 / n) (trajB φ φ' dloss η B ξs E t).1 (trajB φ φ' dloss η B ξs E t).2 x)
        (∫ r, (rsB φ φ' η B ξs t (thetaStarB φ φ' dloss η B ξs) r).2
          * φ (hu (rsB φ φ' η B ξs t (thetaStarB φ φ' dloss η B ξs) r).1 x) ∂(stdPi (d + 1)))) ∧
    (∀ (t : ℕ) (x : Fin d → ℝ), CvP (fun n => Limits.weightLaw n (d + 1))
        (fun n E => Ops.meanSquare n (fun i => hid (trajB φ φ' dloss η B ξs E t).1 x i - hid (Ue E) x i))
        (∫ r, (hu (rsB φ φ' η B ξs t (thetaStarB φ φ' dloss η B ξs) r).1 x - hu (Fin.init r) x) ^ 2
          ∂(stdPi (d + 1)))) :=
  batchSGD_limit_of_rule hφ hℓ η ξs
    (fun F => stdPi (d + 1) {r | F (thetaStarB φ φ' dloss η B ξs) r = 0} = 0)
    (fun _ _ hF h => hF.jump hφ'm hM hL' hpos hneg h) hatom

end TensorEngine.Programs.Training
