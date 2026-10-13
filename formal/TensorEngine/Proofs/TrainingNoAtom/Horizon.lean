/- Finite-horizon versions of the batch SGD / Adam limit theorems (area TrainingNoAtom).

   The relu-type branches of `batchSGD_limit_jump` / `adamT_limit_jump` assume the no-atom hypothesis at EVERY step s.
   Their proofs only use it for steps s < T when the conclusion concerns T steps (the row `rsB t` / `rsA t` reads
   the nonlinearity at steps < t, and χ_p reads steps < p / B). Here the same proofs are restated with the hypothesis
   (and the conclusions) restricted to a horizon of T steps (H = T B loss gradients): χ_p for p ≤ H, outputs and
   feature changes after t steps with t B ≤ H. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.Training.AdamT

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.TrainNoAtom

open Training

variable {d : ℕ}

section
variable {k : ℕ}

theorem rowProg_limit_le (g : ℕ → ℝ → ℝ) (F : ℕ → (ℕ → ℝ) → (Fin k → ℝ) → ℝ) (hg : ∀ p, Continuous (g p))
    (hF : ∀ p (θ θ' : ℕ → ℝ), (∀ s < p, θ s = θ' s) → ∀ r, F p θ r = F p θ' r)
    (H : ℕ) (hL : ∀ p ≤ H, LPS p (F p) (progStar g F)) {θ : ∀ n, (Fin n → Fin k → ℝ) → ℕ → ℝ}
    (hid : ∀ n E p, θ n E p = g p ((∑ i, F p (θ n E) (E i)) / n)) (p : ℕ) (hp : p ≤ H) :
    CvP (fun n => Limits.weightLaw n k) (fun n E => θ n E p) (progStar g F p) := by
  induction p using Nat.strong_induction_on with
  | _ p ih =>
    have hc := (lln_LPS (hL p hp) (θ := θ) fun s hs => ih s hs (by omega)).comp (g p) (hg p).continuousAt
    exact CvP.congr_lim (progStar_eq g F hF p).symm (CvP.congr (fun n E => (hid n E p).symm) hc)


end

theorem rsB_LPS_le {φ φ' : ℝ → ℝ} {Lφ : ℝ} (hφ : ∀ x y, |φ x - φ y| ≤ Lφ * |x - y|) (η : ℝ) (B : ℕ)
    (ξs : ℕ → Fin d → ℝ) (T : ℕ) (θ0 : ℕ → ℝ) (P : ((ℕ → ℝ) → (Fin (d + 1) → ℝ) → ℝ) → Prop)
    (hrule : ∀ F, LPS T F θ0 → P F → LPS T (fun θ r => φ' (F θ r)) θ0)
    (hP : ∀ s b, b < B → (s + 1) * B ≤ T → P (fun θ r => hu (rsB φ φ' η B ξs s θ r).1 (ξs b))) :
    ∀ t, t * B ≤ T → (∀ j, LPS T (fun θ r => (rsB φ φ' η B ξs t θ r).1 j) θ0) ∧
      LPS T (fun θ r => (rsB φ φ' η B ξs t θ r).2) θ0
  | 0, _ => ⟨fun j => LPS.of_row (measurable_pi_apply _) zero_le_one 1 fun r => by
        rw [pow_one, one_mul]
        exact (show |r j.castSucc| ≤ ‖r‖ by simpa [Real.norm_eq_abs] using norm_le_pi_norm r j.castSucc).trans (le_one_add_norm r),
      LPS.of_row measurable_vrow zero_le_one 1 fun r => by
        rw [pow_one, one_mul]
        exact (abs_vrow_le r).trans (le_one_add_norm r)⟩
  | t + 1, ht => by
      obtain ⟨hu', hv⟩ := rsB_LPS_le hφ η B ξs T θ0 P hrule hP t (by nlinarith)
      have hh : ∀ b, LPS T (fun θ r => hu (rsB φ φ' η B ξs t θ r).1 (ξs b)) θ0 := fun b => LPS.hu hu' (ξs b)
      have hc : ∀ b ∈ Finset.range B, LPS (k := d + 1) T (fun θ _ => θ (t * B + b)) θ0 := fun b hb =>
        LPS.coord (by rw [Finset.mem_range] at hb; nlinarith)
      refine ⟨fun j => ?_, ?_⟩
      · have hs := LPS.sum (Finset.range B) fun b hb =>
          ((hc b hb).mul (hv.mul (hrule _ (hh b) (hP t b (Finset.mem_range.1 hb) ht)))).mul
            (LPS.const (k := d + 1) (T := T) (θ0 := θ0) (ξs b j * (1 / Real.sqrt d)))
        exact ((hu' j).sub ((hs.mul (LPS.const (1 / (B : ℝ)))).const_mul η)).congr fun θ r => by
          simp only [rsB]
          ring
      · have hs := LPS.sum (Finset.range B) fun b hb => (hc b hb).mul ((hh b).comp hφ)
        exact (hv.sub ((hs.mul (LPS.const (1 / (B : ℝ)))).const_mul η)).congr fun θ r => by
          simp only [rsB]
          ring

theorem batchSGD_limit_of_rule_le {φ φ' : ℝ → ℝ} {dloss : ℕ → ℝ → ℝ} {Lφ : ℝ}
    (hφ : ∀ x y, |φ x - φ y| ≤ Lφ * |x - y|) (hℓ : ∀ b, Continuous (dloss b)) (η : ℝ) {B : ℕ}
    (ξs : ℕ → Fin d → ℝ) (H : ℕ) (P : ((ℕ → ℝ) → (Fin (d + 1) → ℝ) → ℝ) → Prop)
    (hrule : ∀ T F, LPS T F (thetaStarB φ φ' dloss η B ξs) → P F →
      LPS T (fun θ r => φ' (F θ r)) (thetaStarB φ φ' dloss η B ξs))
    (hP : ∀ s b, b < B → (s + 1) * B ≤ H → P (fun θ r => hu (rsB φ φ' η B ξs s θ r).1 (ξs b))) :
    (∀ p, p ≤ H → CvP (fun n => Limits.weightLaw n (d + 1)) (fun _ E => chiHatB φ φ' dloss η B ξs E p)
        (thetaStarB φ φ' dloss η B ξs p)) ∧
    (∀ (t : ℕ) (x : Fin d → ℝ), t * B ≤ H → CvP (fun n => Limits.weightLaw n (d + 1))
        (fun n E => out φ (1 / n) (trajB φ φ' dloss η B ξs E t).1 (trajB φ φ' dloss η B ξs E t).2 x)
        (∫ r, (rsB φ φ' η B ξs t (thetaStarB φ φ' dloss η B ξs) r).2
          * φ (hu (rsB φ φ' η B ξs t (thetaStarB φ φ' dloss η B ξs) r).1 x) ∂(stdPi (d + 1)))) ∧
    (∀ (t : ℕ) (x : Fin d → ℝ), t * B ≤ H → CvP (fun n => Limits.weightLaw n (d + 1))
        (fun n E => Ops.meanSquare n (fun i => hid (trajB φ φ' dloss η B ξs E t).1 x i - hid (Ue E) x i))
        (∫ r, (hu (rsB φ φ' η B ξs t (thetaStarB φ φ' dloss η B ξs) r).1 x - hu (Fin.init r) x) ^ 2
          ∂(stdPi (d + 1)))) := by
  set θs := thetaStarB φ φ' dloss η B ξs
  have hrows : ∀ T t, t * B ≤ T → T ≤ H → (∀ j, LPS T (fun θ r => (rsB φ φ' η B ξs t θ r).1 j) θs) ∧
      LPS T (fun θ r => (rsB φ φ' η B ξs t θ r).2) θs := fun T t ht hT =>
    rsB_LPS_le hφ η B ξs T θs P (hrule T) (fun s b hb hs => hP s b hb (hs.trans hT)) t ht
  have hchi : ∀ p, p ≤ H → CvP (fun n => Limits.weightLaw n (d + 1)) (fun _ E => chiHatB φ φ' dloss η B ξs E p) (θs p) := by
    intro p hp
    refine rowProg_limit_le (fun p => dloss (p % B)) (fRowB φ φ' η B ξs) (fun p => hℓ _)
      (fRowB_congr φ φ' η B ξs) H (fun p hp => ?_) (fun n E p => chiHatB_eq φ φ' dloss η ξs E p) p hp
    obtain ⟨hu', hv⟩ := hrows p (p / B) (Nat.div_mul_le_self p B) hp
    exact hv.mul ((LPS.hu hu' _).comp hφ)
  refine ⟨hchi, fun t x ht => ?_, fun t x ht => ?_⟩
  · obtain ⟨hu', hv⟩ := hrows (t * B) t le_rfl ht
    have hL := lln_LPS (hv.mul ((LPS.hu hu' x).comp hφ)) (θ := fun n E => chiHatB φ φ' dloss η B ξs E)
      (fun s hs => hchi s (by omega))
    exact CvP.congr (fun n E => (out_trajB_eq φ φ' dloss η ξs E t x).symm) hL
  · obtain ⟨hu', -⟩ := hrows (t * B) t le_rfl ht
    have h0 : LPS (t * B) (fun _ r => hu (Fin.init r) x) θs :=
      LPS.hu (fun j => LPS.of_row (measurable_pi_apply _) zero_le_one 1 fun r => by
        rw [pow_one, one_mul]
        exact (show |r j.castSucc| ≤ ‖r‖ by simpa [Real.norm_eq_abs] using norm_le_pi_norm r j.castSucc).trans (le_one_add_norm r)) x
    have hF : LPS (t * B) (fun θ r => (hu (rsB φ φ' η B ξs t θ r).1 x - hu (Fin.init r) x) ^ 2) θs :=
      (((LPS.hu hu' x).sub h0).mul ((LPS.hu hu' x).sub h0)).congr fun θ r => by ring
    have hL := lln_LPS hF (θ := fun n E => chiHatB φ φ' dloss η B ξs E) (fun s hs => hchi s (by omega))
    refine CvP.congr (fun n E => ?_) hL
    rw [Ops.meanSquare_eq]
    congr 1
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [hid_eq_hu, hid_eq_hu, (trajB_rows φ φ' dloss η ξs E t i).1]
    rfl

/-- **Batch SGD, relu-type φ', T steps (H = T B).** -/
theorem batchSGD_limit_jump_le {φ φ' : ℝ → ℝ} {dloss : ℕ → ℝ → ℝ} {Lφ M L' : ℝ}
    (hφ : ∀ x y, |φ x - φ y| ≤ Lφ * |x - y|) (hφ'm : Measurable φ') (hM : ∀ x, |φ' x| ≤ M) (hL' : 0 ≤ L')
    (hpos : ∀ x y, 0 < x → 0 < y → |φ' x - φ' y| ≤ L' * |x - y|)
    (hneg : ∀ x y, x < 0 → y < 0 → |φ' x - φ' y| ≤ L' * |x - y|)
    (hℓ : ∀ b, Continuous (dloss b)) (η : ℝ) {B : ℕ} (ξs : ℕ → Fin d → ℝ) (H : ℕ)
    (hatom : ∀ s b, b < B → (s + 1) * B ≤ H →
      stdPi (d + 1) {r | hu (rsB φ φ' η B ξs s (thetaStarB φ φ' dloss η B ξs) r).1 (ξs b) = 0} = 0) :
    (∀ p, p ≤ H → CvP (fun n => Limits.weightLaw n (d + 1)) (fun _ E => chiHatB φ φ' dloss η B ξs E p)
        (thetaStarB φ φ' dloss η B ξs p)) ∧
    (∀ (t : ℕ) (x : Fin d → ℝ), t * B ≤ H → CvP (fun n => Limits.weightLaw n (d + 1))
        (fun n E => out φ (1 / n) (trajB φ φ' dloss η B ξs E t).1 (trajB φ φ' dloss η B ξs E t).2 x)
        (∫ r, (rsB φ φ' η B ξs t (thetaStarB φ φ' dloss η B ξs) r).2
          * φ (hu (rsB φ φ' η B ξs t (thetaStarB φ φ' dloss η B ξs) r).1 x) ∂(stdPi (d + 1)))) ∧
    (∀ (t : ℕ) (x : Fin d → ℝ), t * B ≤ H → CvP (fun n => Limits.weightLaw n (d + 1))
        (fun n E => Ops.meanSquare n (fun i => hid (trajB φ φ' dloss η B ξs E t).1 x i - hid (Ue E) x i))
        (∫ r, (hu (rsB φ φ' η B ξs t (thetaStarB φ φ' dloss η B ξs) r).1 x - hu (Fin.init r) x) ^ 2
          ∂(stdPi (d + 1)))) :=
  batchSGD_limit_of_rule_le hφ hℓ η ξs H
    (fun F => stdPi (d + 1) {r | F (thetaStarB φ φ' dloss η B ξs) r = 0} = 0)
    (fun _ _ hF h => hF.jump hφ'm hM hL' hpos hneg h) hatom

theorem rsA_LPS_le {φ φ' : ℝ → ℝ} {Lφ : ℝ} (hφ : ∀ x y, |φ x - φ y| ≤ Lφ * |x - y|) {η ε β₁ β₂ : ℝ}
    (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ ≤ 1) (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) (hε : 0 < ε) (B : ℕ) (ξs : ℕ → Fin d → ℝ)
    (T : ℕ) (θ0 : ℕ → ℝ) (P : ((ℕ → ℝ) → (Fin (d + 1) → ℝ) → ℝ) → Prop)
    (hrule : ∀ F, LPS T F θ0 → P F → LPS T (fun θ r => φ' (F θ r)) θ0)
    (hP : ∀ s b, b < B → (s + 1) * B ≤ T → P (fun θ r => hu (rsA φ φ' η ε β₁ β₂ B ξs s θ r).u (ξs b))) :
    ∀ t, t * B ≤ T →
      (∀ j, LPS T (fun θ r => (rsA φ φ' η ε β₁ β₂ B ξs t θ r).u j) θ0 ∧
        LPS T (fun θ r => (rsA φ φ' η ε β₁ β₂ B ξs t θ r).m j) θ0 ∧
        LPS T (fun θ r => (rsA φ φ' η ε β₁ β₂ B ξs t θ r).N j) θ0) ∧
      LPS T (fun θ r => (rsA φ φ' η ε β₁ β₂ B ξs t θ r).v) θ0 ∧
      LPS T (fun θ r => (rsA φ φ' η ε β₁ β₂ B ξs t θ r).mv) θ0 ∧
      LPS T (fun θ r => (rsA φ φ' η ε β₁ β₂ B ξs t θ r).Nv) θ0
  | 0, _ => ⟨fun j => ⟨LPS.of_row (measurable_pi_apply _) zero_le_one 1 fun r => by
        rw [pow_one, one_mul]
        exact (show |r j.castSucc| ≤ ‖r‖ by simpa [Real.norm_eq_abs] using norm_le_pi_norm r j.castSucc).trans
          (le_one_add_norm r), LPS.const 0, LPS.const 0⟩,
      LPS.of_row measurable_vrow zero_le_one 1 fun r => by
        rw [pow_one, one_mul]
        exact (abs_vrow_le r).trans (le_one_add_norm r), LPS.const 0, LPS.const 0⟩
  | t + 1, ht => by
      obtain ⟨hj, hv, hmv, hNv⟩ := rsA_LPS_le hφ hβ₁ hβ₁' hβ₂ hβ₂' hε B ξs T θ0 P hrule hP t (by nlinarith)
      set S := fun θ r => rsA φ φ' η ε β₁ β₂ B ξs t θ r
      have hh : ∀ b, LPS T (fun θ r => hu (S θ r).u (ξs b)) θ0 := fun b => LPS.hu (fun j => (hj j).1) (ξs b)
      have hc : ∀ b ∈ Finset.range B, LPS (k := d + 1) T (fun θ _ => θ (t * B + b)) θ0 := fun b hb =>
        LPS.coord (by rw [Finset.mem_range] at hb; nlinarith)
      have hgu : ∀ j, LPS T (fun θ r => (∑ b ∈ Finset.range B, θ (t * B + b) * ((S θ r).v
          * φ' (hu (S θ r).u (ξs b))) * (ξs b j * (1 / Real.sqrt d))) / B) θ0 := fun j =>
        ((LPS.sum (Finset.range B) fun b hb =>
          ((hc b hb).mul (hv.mul (hrule _ (hh b) (hP t b (Finset.mem_range.1 hb) ht)))).mul
            (LPS.const (ξs b j * (1 / Real.sqrt d)))).mul (LPS.const (1 / (B : ℝ)))).congr fun θ r => by ring
      have hgv : LPS T (fun θ r => (∑ b ∈ Finset.range B, θ (t * B + b) * φ (hu (S θ r).u (ξs b))) / B) θ0 :=
        ((LPS.sum (Finset.range B) fun b hb => (hc b hb).mul ((hh b).comp hφ)).mul
          (LPS.const (1 / (B : ℝ)))).congr fun θ r => by ring
      have hs2 : 0 < Real.sqrt (1 - β₂ ^ (t + 1)) := by
        apply Real.sqrt_pos.2
        have : β₂ ^ (t + 1) < 1 := pow_lt_one₀ hβ₂.le hβ₂' (Nat.succ_ne_zero t)
        linarith
      have hεs : 0 < ε * Real.sqrt (1 - β₂ ^ (t + 1)) := mul_pos hε hs2
      have hKs : 0 ≤ momK β₁ β₂ (t + 1) * (Real.sqrt (1 - β₂ ^ (t + 1)) / |1 - β₁ ^ (t + 1)|) :=
        mul_nonneg (momK_nonneg hβ₁ hβ₁' _) (by positivity)
      -- one coordinate: given LPS of (m, N, g), the new (m', N', update) are LPS
      have step : ∀ (mF NF gF uF : (ℕ → ℝ) → (Fin (d + 1) → ℝ) → ℝ),
          LPS T mF θ0 → LPS T NF θ0 → LPS T gF θ0 → LPS T uF θ0 →
          (∀ θ r, 0 ≤ NF θ r ∧ |mF θ r| ≤ momK β₁ β₂ t * NF θ r) →
          LPS T (fun θ r => β₁ * mF θ r + (1 - β₁) * gF θ r) θ0 ∧
          LPS T (fun θ r => Real.sqrt (β₂ * NF θ r ^ 2 + (1 - β₂) * gF θ r ^ 2)) θ0 ∧
          LPS T (fun θ r => uF θ r - η * ((β₁ * mF θ r + (1 - β₁) * gF θ r) / (1 - β₁ ^ (t + 1))
            / (Real.sqrt (β₂ * NF θ r ^ 2 + (1 - β₂) * gF θ r ^ 2) / Real.sqrt (1 - β₂ ^ (t + 1)) + ε))) θ0 := by
        intro mF NF gF uF hm hN hg hu' hinv
        have hm' := (hm.const_mul β₁).add (hg.const_mul (1 - β₁))
        have hN' := hN.comp₂ hg (emaN_lip hβ₂.le hβ₂'.le)
        refine ⟨hm', hN', ?_⟩
        have hr := (hm'.mul (LPS.const (Real.sqrt (1 - β₂ ^ (t + 1)) / (1 - β₁ ^ (t + 1))))).ratio hN'
          (fun θ r => Real.sqrt_nonneg _) hKs (fun r => ?_) hεs
        · exact (hu'.sub (hr.const_mul η)).congr fun θ r => by
            rw [adam_ratio_form _ _ _ _ hs2 (Real.sqrt_nonneg _) hε]
        · obtain ⟨hN0, hmb⟩ := hinv θ0 r
          have hb := ema_bound (g := gF θ0 r) hβ₁ hβ₁' hβ₂ hβ₂' (momK_nonneg hβ₁ hβ₁' t) hN0 hmb
          rw [abs_mul, abs_div, abs_of_nonneg (Real.sqrt_nonneg _)]
          calc |β₁ * mF θ0 r + (1 - β₁) * gF θ0 r| * (Real.sqrt (1 - β₂ ^ (t + 1)) / |1 - β₁ ^ (t + 1)|)
              ≤ momK β₁ β₂ (t + 1) * Real.sqrt (β₂ * NF θ0 r ^ 2 + (1 - β₂) * gF θ0 r ^ 2)
                  * (Real.sqrt (1 - β₂ ^ (t + 1)) / |1 - β₁ ^ (t + 1)|) :=
                mul_le_mul_of_nonneg_right hb (by positivity)
            _ = _ := by ring
      have hinv := rsA_moment_bound φ φ' (η := η) (ε := ε) hβ₁ hβ₁' hβ₂ hβ₂' B ξs t
      refine ⟨fun j => ?_, ?_⟩
      · obtain ⟨h1, h2, h3⟩ := step _ _ _ _ (hj j).2.1 (hj j).2.2 (hgu j) (hj j).1
          (fun θ r => (hinv θ r).1 j)
        exact ⟨h3.congr fun θ r => by simp only [rsA, S], h1.congr fun θ r => by simp only [rsA, S],
          h2.congr fun θ r => by simp only [rsA, S]⟩
      · obtain ⟨h1, h2, h3⟩ := step _ _ _ _ hmv hNv hgv hv (fun θ r => (hinv θ r).2)
        exact ⟨h3.congr fun θ r => by simp only [rsA, S], h1.congr fun θ r => by simp only [rsA, S],
          h2.congr fun θ r => by simp only [rsA, S]⟩

theorem adamT_limit_of_rule_le {φ φ' : ℝ → ℝ} {dloss : ℕ → ℝ → ℝ} {Lφ : ℝ}
    (hφ : ∀ x y, |φ x - φ y| ≤ Lφ * |x - y|) (hℓ : ∀ b, Continuous (dloss b)) {η ε β₁ β₂ : ℝ}
    (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ ≤ 1) (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) (hε : 0 < ε) {B : ℕ} (ξs : ℕ → Fin d → ℝ) (H : ℕ)
    (P : ((ℕ → ℝ) → (Fin (d + 1) → ℝ) → ℝ) → Prop)
    (hrule : ∀ T F, LPS T F (thetaStarA φ φ' dloss η ε β₁ β₂ B ξs) → P F →
      LPS T (fun θ r => φ' (F θ r)) (thetaStarA φ φ' dloss η ε β₁ β₂ B ξs))
    (hP : ∀ s b, b < B → (s + 1) * B ≤ H → P (fun θ r => hu (rsA φ φ' η ε β₁ β₂ B ξs s θ r).u (ξs b))) :
    (∀ p, p ≤ H → CvP (fun n => Limits.weightLaw n (d + 1)) (fun _ E => chiHatA φ φ' dloss η ε β₁ β₂ B ξs E p)
        (thetaStarA φ φ' dloss η ε β₁ β₂ B ξs p)) ∧
    (∀ (t : ℕ) (x : Fin d → ℝ), t * B ≤ H → CvP (fun n => Limits.weightLaw n (d + 1))
        (fun n E => out φ (1 / n) (trajA φ φ' dloss η ε β₁ β₂ B ξs E t).U (trajA φ φ' dloss η ε β₁ β₂ B ξs E t).v x)
        (∫ r, (rsA φ φ' η ε β₁ β₂ B ξs t (thetaStarA φ φ' dloss η ε β₁ β₂ B ξs) r).v
          * φ (hu (rsA φ φ' η ε β₁ β₂ B ξs t (thetaStarA φ φ' dloss η ε β₁ β₂ B ξs) r).u x) ∂(stdPi (d + 1)))) ∧
    (∀ (t : ℕ) (x : Fin d → ℝ), t * B ≤ H → CvP (fun n => Limits.weightLaw n (d + 1))
        (fun n E => Ops.meanSquare n (fun i => hid (trajA φ φ' dloss η ε β₁ β₂ B ξs E t).U x i - hid (Ue E) x i))
        (∫ r, (hu (rsA φ φ' η ε β₁ β₂ B ξs t (thetaStarA φ φ' dloss η ε β₁ β₂ B ξs) r).u x
          - hu (Fin.init r) x) ^ 2 ∂(stdPi (d + 1)))) := by
  set θs := thetaStarA φ φ' dloss η ε β₁ β₂ B ξs
  have hrows := fun T (hT : T ≤ H) => rsA_LPS_le hφ hβ₁ hβ₁' hβ₂ hβ₂' hε B ξs T θs P (hrule T)
    (fun s b hb hs => hP s b hb (hs.trans hT))
  have hchi : ∀ p, p ≤ H → CvP (fun n => Limits.weightLaw n (d + 1)) (fun _ E => chiHatA φ φ' dloss η ε β₁ β₂ B ξs E p)
      (θs p) := by
    intro p hp
    refine rowProg_limit_le (fun p => dloss (p % B)) (fRowA φ φ' η ε β₁ β₂ B ξs) (fun p => hℓ _)
      (fRowA_congr φ φ' η ε β₁ β₂ B ξs) H (fun p hp => ?_)
      (fun n E p => chiHatA_eq φ φ' dloss η ε β₁ β₂ hβ₂.le hβ₂'.le ξs E p) p hp
    obtain ⟨hj, hv, -⟩ := hrows p hp (p / B) (Nat.div_mul_le_self p B)
    exact hv.mul ((LPS.hu (fun j => (hj j).1) _).comp hφ)
  refine ⟨hchi, fun t x ht => ?_, fun t x ht => ?_⟩
  · obtain ⟨hj, hv, -⟩ := hrows (t * B) ht t le_rfl
    have hL := lln_LPS (hv.mul ((LPS.hu (fun j => (hj j).1) x).comp hφ))
      (θ := fun n E => chiHatA φ φ' dloss η ε β₁ β₂ B ξs E) (fun s hs => hchi s (by omega))
    exact CvP.congr (fun n E => (out_trajA_eq φ φ' dloss η ε β₁ β₂ hβ₂.le hβ₂'.le ξs E t x).symm) hL
  · obtain ⟨hj, -⟩ := hrows (t * B) ht t le_rfl
    have h0 : LPS (t * B) (fun _ r => hu (Fin.init r) x) θs :=
      LPS.hu (fun j => LPS.of_row (measurable_pi_apply _) zero_le_one 1 fun r => by
        rw [pow_one, one_mul]
        exact (show |r j.castSucc| ≤ ‖r‖ by simpa [Real.norm_eq_abs] using norm_le_pi_norm r j.castSucc).trans
          (le_one_add_norm r)) x
    have hu' := LPS.hu (fun j => (hj j).1) x
    have hF : LPS (t * B) (fun θ r => (hu (rsA φ φ' η ε β₁ β₂ B ξs t θ r).u x - hu (Fin.init r) x) ^ 2) θs :=
      ((hu'.sub h0).mul (hu'.sub h0)).congr fun θ r => by ring
    have hL := lln_LPS hF (θ := fun n E => chiHatA φ φ' dloss η ε β₁ β₂ B ξs E) (fun s hs => hchi s (by omega))
    refine CvP.congr (fun n E => ?_) hL
    rw [Ops.meanSquare_eq]
    congr 1
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [hid_eq_hu, hid_eq_hu, (trajA_rows φ φ' dloss η ε β₁ β₂ hβ₂.le hβ₂'.le ξs E t i).1]
    rfl

/-- **T μP Adam steps, relu-type φ', horizon H = T B.** -/
theorem adamT_limit_jump_le {φ φ' : ℝ → ℝ} {dloss : ℕ → ℝ → ℝ} {Lφ M L' : ℝ}
    (hφ : ∀ x y, |φ x - φ y| ≤ Lφ * |x - y|) (hφ'm : Measurable φ') (hM : ∀ x, |φ' x| ≤ M) (hL' : 0 ≤ L')
    (hpos : ∀ x y, 0 < x → 0 < y → |φ' x - φ' y| ≤ L' * |x - y|)
    (hneg : ∀ x y, x < 0 → y < 0 → |φ' x - φ' y| ≤ L' * |x - y|)
    (hℓ : ∀ b, Continuous (dloss b)) {η ε β₁ β₂ : ℝ}
    (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ ≤ 1) (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) (hε : 0 < ε) {B : ℕ} (ξs : ℕ → Fin d → ℝ)
    (H : ℕ)
    (hatom : ∀ s b, b < B → (s + 1) * B ≤ H → stdPi (d + 1)
      {r | hu (rsA φ φ' η ε β₁ β₂ B ξs s (thetaStarA φ φ' dloss η ε β₁ β₂ B ξs) r).u (ξs b) = 0} = 0) :
    (∀ p, p ≤ H → CvP (fun n => Limits.weightLaw n (d + 1)) (fun _ E => chiHatA φ φ' dloss η ε β₁ β₂ B ξs E p)
        (thetaStarA φ φ' dloss η ε β₁ β₂ B ξs p)) ∧
    (∀ (t : ℕ) (x : Fin d → ℝ), t * B ≤ H → CvP (fun n => Limits.weightLaw n (d + 1))
        (fun n E => out φ (1 / n) (trajA φ φ' dloss η ε β₁ β₂ B ξs E t).U (trajA φ φ' dloss η ε β₁ β₂ B ξs E t).v x)
        (∫ r, (rsA φ φ' η ε β₁ β₂ B ξs t (thetaStarA φ φ' dloss η ε β₁ β₂ B ξs) r).v
          * φ (hu (rsA φ φ' η ε β₁ β₂ B ξs t (thetaStarA φ φ' dloss η ε β₁ β₂ B ξs) r).u x) ∂(stdPi (d + 1)))) ∧
    (∀ (t : ℕ) (x : Fin d → ℝ), t * B ≤ H → CvP (fun n => Limits.weightLaw n (d + 1))
        (fun n E => Ops.meanSquare n (fun i => hid (trajA φ φ' dloss η ε β₁ β₂ B ξs E t).U x i - hid (Ue E) x i))
        (∫ r, (hu (rsA φ φ' η ε β₁ β₂ B ξs t (thetaStarA φ φ' dloss η ε β₁ β₂ B ξs) r).u x
          - hu (Fin.init r) x) ^ 2 ∂(stdPi (d + 1)))) :=
  adamT_limit_of_rule_le hφ hℓ hβ₁ hβ₁' hβ₂ hβ₂' hε ξs H
    (fun F => stdPi (d + 1) {r | F (thetaStarA φ φ' dloss η ε β₁ β₂ B ξs) r = 0} = 0)
    (fun _ _ hF h => hF.jump hφ'm hM hL' hpos hneg h) hatom

end TensorEngine.Programs.TrainNoAtom
