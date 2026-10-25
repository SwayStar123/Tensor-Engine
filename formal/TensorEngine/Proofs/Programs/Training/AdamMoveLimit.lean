/- Executed μP Adam run's hidden features move Θ(1) at every fixed step (`B = d = 1`): verifies the engine's Adam
   hidden-layer lr assumption that hidden features keep moving at every step (feature learning), now for the
   executed run `trajA`: the per-step mean-square feature movement converges in probability to a positive
   constant. Nondegeneracy only: no lower bound uniform in the step. -/
import TensorEngine.Proofs.Coefficients.ActSups
import TensorEngine.Proofs.Programs.Training.AdamMove
import TensorEngine.Proofs.TrainingNoAtom.HLimit

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.Training

variable {d : ℕ}

/-- Every field of the row state is a measurable function of the initial row. -/
theorem rsA_measurable {φ φ' : ℝ → ℝ} (hφ : Measurable φ) (hφ' : Measurable φ') (η ε β₁ β₂ : ℝ) (B : ℕ)
    (ξs : ℕ → Fin d → ℝ) (θ : ℕ → ℝ) :
    ∀ t, (∀ j, Measurable (fun r => (rsA φ φ' η ε β₁ β₂ B ξs t θ r).u j) ∧
        Measurable (fun r => (rsA φ φ' η ε β₁ β₂ B ξs t θ r).m j) ∧
        Measurable (fun r => (rsA φ φ' η ε β₁ β₂ B ξs t θ r).N j)) ∧
      Measurable (fun r => (rsA φ φ' η ε β₁ β₂ B ξs t θ r).v) ∧
      Measurable (fun r => (rsA φ φ' η ε β₁ β₂ B ξs t θ r).mv) ∧
      Measurable (fun r => (rsA φ φ' η ε β₁ β₂ B ξs t θ r).Nv)
  | 0 => ⟨fun j => ⟨measurable_pi_apply _, measurable_const, measurable_const⟩, measurable_vrow,
      measurable_const, measurable_const⟩
  | t + 1 => by
      obtain ⟨hj, hv, hmv, hNv⟩ := rsA_measurable hφ hφ' η ε β₁ β₂ B ξs θ t
      have hh : ∀ b, Measurable fun r => hu (rsA φ φ' η ε β₁ β₂ B ξs t θ r).u (ξs b) := fun b => by
        unfold hu
        exact (Finset.measurable_sum _ fun j _ => (hj j).1.mul_const _).mul_const _
      have hgu : ∀ j, Measurable fun r => (∑ b ∈ range B, θ (t * B + b) * ((rsA φ φ' η ε β₁ β₂ B ξs t θ r).v
          * φ' (hu (rsA φ φ' η ε β₁ β₂ B ξs t θ r).u (ξs b))) * (ξs b j * (1 / Real.sqrt d))) / B := fun j =>
        (Finset.measurable_sum _ fun b _ =>
          ((hv.mul (hφ'.comp (hh b))).const_mul _).mul_const _).div_const _
      have hgv : Measurable fun r =>
          (∑ b ∈ range B, θ (t * B + b) * φ (hu (rsA φ φ' η ε β₁ β₂ B ξs t θ r).u (ξs b))) / B :=
        (Finset.measurable_sum _ fun b _ => (hφ.comp (hh b)).const_mul _).div_const _
      refine ⟨fun j => ⟨?_, ?_, ?_⟩, ?_, ?_, ?_⟩ <;> simp only [rsA]
      · exact (hj j).1.sub ((((((hj j).2.1.const_mul _).add ((hgu j).const_mul _)).div_const _).div
          (((((hj j).2.2.pow_const 2).const_mul _).add (((hgu j).pow_const 2).const_mul _)).sqrt.div_const _
            |>.add_const _)).const_mul _)
      · exact ((hj j).2.1.const_mul _).add ((hgu j).const_mul _)
      · exact ((((hj j).2.2.pow_const 2).const_mul _).add (((hgu j).pow_const 2).const_mul _)).sqrt
      · exact hv.sub (((((hmv.const_mul _).add (hgv.const_mul _)).div_const _).div
          ((((hNv.pow_const 2).const_mul _).add ((hgv.pow_const 2).const_mul _)).sqrt.div_const _
            |>.add_const _)).const_mul _)
      · exact (hmv.const_mul _).add (hgv.const_mul _)
      · exact (((hNv.pow_const 2).const_mul _).add ((hgv.pow_const 2).const_mul _)).sqrt

/-- The limit loss gradient at step 0 is `ℓ'_0(0)`: the limit output at init is `E[Z^v φ(Z^h)] = 0`. -/
theorem thetaStarA_zero {φ φ' : ℝ → ℝ} {Lφ : ℝ} (hφ : ∀ x y, |φ x - φ y| ≤ Lφ * |x - y|) (dloss : ℕ → ℝ → ℝ)
    (η ε β₁ β₂ : ℝ) (B : ℕ) (ξs : ℕ → Fin d → ℝ) : thetaStarA φ φ' dloss η ε β₁ β₂ B ξs 0 = dloss 0 0 := by
  rw [thetaStarA, progStar_eq _ _ (fRowA_congr φ φ' η ε β₁ β₂ B ξs)]
  simp only [Nat.zero_mod, fRowA, Nat.zero_div, rsA]
  congr 1
  have hrow : ∀ j, LPS (k := d + 1) 0 (fun _ r => Fin.init r j) (fun _ => 0) := fun j =>
    LPS.of_row (measurable_pi_apply _) zero_le_one 1 fun r => by
      rw [pow_one, one_mul]
      exact (show |r j.castSucc| ≤ ‖r‖ by simpa [Real.norm_eq_abs] using norm_le_pi_norm r j.castSucc).trans
        (le_one_add_norm r)
  obtain ⟨_, _, hm, C, hC, q, hb⟩ := (LPS.of_row (T := 0) (θ0 := fun _ => 0) measurable_vrow zero_le_one 1
    fun r => by rw [pow_one, one_mul]; exact (abs_vrow_le r).trans (le_one_add_norm r)).mul
      ((LPS.hu hrow (ξs 0)).comp hφ)
  have h0 : pd 0 (fun _ => (0 : ℝ)) (fun _ => 0) ≤ 1 := by rw [pd_self]; exact zero_le_one
  exact integral_vrow_mul (fun u => φ (hu u (ξs 0)))
    ((memLp_of_pow_bound (hm fun _ => 0).aestronglyMeasurable hC q fun r => (hb _ r h0).1).integrable one_le_two)

/-- **Per-step feature movement of the executed Adam run** (horizon `H`, a rule for φ'): the mean square of
    `φ(h^(t+1)(x)) − φ(h^t(x))` over the width converges to its row-program limit at `thetaStarA`. -/
theorem adamT_featureStep_limit_of_rule_le {φ φ' : ℝ → ℝ} {dloss : ℕ → ℝ → ℝ} {Lφ : ℝ}
    (hφ : ∀ x y, |φ x - φ y| ≤ Lφ * |x - y|) (hℓ : ∀ b, Continuous (dloss b)) {η ε β₁ β₂ : ℝ}
    (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ ≤ 1) (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) (hε : 0 < ε) {B : ℕ} (ξs : ℕ → Fin d → ℝ)
    (H : ℕ) (P : ((ℕ → ℝ) → (Fin (d + 1) → ℝ) → ℝ) → Prop)
    (hrule : ∀ T F, LPS T F (thetaStarA φ φ' dloss η ε β₁ β₂ B ξs) → P F →
      LPS T (fun θ r => φ' (F θ r)) (thetaStarA φ φ' dloss η ε β₁ β₂ B ξs))
    (hP : ∀ s b, b < B → (s + 1) * B ≤ H → P (fun θ r => hu (rsA φ φ' η ε β₁ β₂ B ξs s θ r).u (ξs b)))
    (t : ℕ) (x : Fin d → ℝ) (ht : (t + 1) * B ≤ H) :
    CvP (fun n => Limits.weightLaw n (d + 1))
      (fun n E => Ops.meanSquare n (fun i => φ (hid (trajA φ φ' dloss η ε β₁ β₂ B ξs E (t + 1)).U x i)
        - φ (hid (trajA φ φ' dloss η ε β₁ β₂ B ξs E t).U x i)))
      (∫ r, (φ (hu (rsA φ φ' η ε β₁ β₂ B ξs (t + 1) (thetaStarA φ φ' dloss η ε β₁ β₂ B ξs) r).u x)
        - φ (hu (rsA φ φ' η ε β₁ β₂ B ξs t (thetaStarA φ φ' dloss η ε β₁ β₂ B ξs) r).u x)) ^ 2
        ∂(stdPi (d + 1))) := by
  set θs := thetaStarA φ φ' dloss η ε β₁ β₂ B ξs
  have hchi := (TrainNoAtom.adamT_limit_of_rule_le hφ hℓ hβ₁ hβ₁' hβ₂ hβ₂' hε ξs H P hrule hP).1
  have hrows := TrainNoAtom.rsA_LPS_le hφ hβ₁ hβ₁' hβ₂ hβ₂' hε B ξs ((t + 1) * B) θs P (hrule _)
    (fun s b hb hs => hP s b hb (hs.trans ht))
  have h1 := (LPS.hu (fun j => ((hrows (t + 1) le_rfl).1 j).1) x).comp hφ
  have h0 := (LPS.hu (fun j => ((hrows t (by nlinarith)).1 j).1) x).comp hφ
  have hL := lln_LPS (((h1.sub h0).mul (h1.sub h0)).congr fun θ r => (sq _).symm)
    (θ := fun n E => chiHatA φ φ' dloss η ε β₁ β₂ B ξs E) (fun s hs => hchi s (by omega))
  refine CvP.congr (fun n E => ?_) hL
  rw [Ops.meanSquare_eq]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [hid_eq_hu, hid_eq_hu, (trajA_rows φ φ' dloss η ε β₁ β₂ hβ₂.le hβ₂'.le ξs E (t + 1) i).1,
    (trajA_rows φ φ' dloss η ε β₁ β₂ hβ₂.le hβ₂'.le ξs E t i).1]

/-- With `θ 0 ≠ 0` and `β₁ > 0` or `θ t ≠ 0`, the limit mean-square movement of the hidden feature at step `t+1` is
    positive. -/
theorem adam_moving_meanSquare_pos {φ φ' : ℝ → ℝ} {Lφ η ε β₁ β₂ x : ℝ} (hφ : TailAct φ φ')
    (hlip : ∀ a b, |φ a - φ b| ≤ Lφ * |a - b|) (hφ' : Measurable φ') (hx : x ≠ 0) (hη : 0 < η) (hε : 0 < ε)
    (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) (θ : ℕ → ℝ) (t : ℕ) (h₀ : θ 0 ≠ 0)
    (ht : 0 < β₁ ∨ θ t ≠ 0) :
    let ξ : ℕ → Fin 1 → ℝ := fun _ _ => x
    0 < ∫ r, (φ (hu (rsA φ φ' η ε β₁ β₂ 1 ξ (t + 1) θ r).u (ξ 0))
      - φ (hu (rsA φ φ' η ε β₁ β₂ 1 ξ t θ r).u (ξ 0))) ^ 2 ∂(stdPi 2) := by
  intro ξ
  set Z := fun s (r : Fin 2 → ℝ) => hu (rsA φ φ' η ε β₁ β₂ 1 ξ s θ r).u (ξ 0) with hZ
  have hZm : ∀ s, Measurable (φ ∘ Z s) := fun s => by
    have h := ((rsA_measurable hφ.cont.measurable hφ' η ε β₁ β₂ 1 ξ θ s).1 0).1
    refine hφ.cont.measurable.comp ?_
    simp only [hZ, hu, Fin.sum_univ_one]
    exact (h.mul_const _).mul_const _
  -- the step is bounded by the drift bound of `Z_t` and `Z_{t+1}`
  set D := fun s => η * |x| * ∑ q ∈ range s, adamC β₁ β₂ (q + 1)
  have hstep : ∀ r, |Z (t + 1) r - Z t r| ≤ D (t + 1) + D t := fun r =>
    (abs_sub_le _ (Z 0 r) _).trans (by
      rw [abs_sub_comm (Z 0 r)]
      exact add_le_add (rsA_scalar_drift φ φ' x hβ₁ hβ₁' hβ₂ hβ₂' hε.le hη.le (t + 1) θ r).1
        (rsA_scalar_drift φ φ' x hβ₁ hβ₁' hβ₂ hβ₂' hε.le hη.le t θ r).1)
  have hint : Integrable (fun r => (φ (Z (t + 1) r) - φ (Z t r)) ^ 2) (stdPi 2) := by
    refine Integrable.of_bound (((hZm _).sub (hZm _)).pow_const 2).aestronglyMeasurable
      ((Lφ * (D (t + 1) + D t)) ^ 2) (Eventually.of_forall fun r => ?_)
    rw [Real.norm_eq_abs, abs_pow]
    exact pow_le_pow_left₀ (abs_nonneg _)
      ((hlip _ _).trans (mul_le_mul_of_nonneg_left (hstep r) (lip_nonneg hlip))) 2
  rw [integral_pos_iff_support_of_nonneg (fun r => sq_nonneg _) hint]
  convert adam_moving_event hφ hx hη hε hβ₁ hβ₁' hβ₂ hβ₂' θ t h₀ ht using 2
  ext r
  simp [Function.support, sub_eq_zero, Z, ξ]

/-- **The executed Adam run's hidden features move at step `t+1`** (`B = d = 1`, a rule for φ' along the first
    `t+1` steps): `ℓ'_0(0) ≠ 0` and `β₁ > 0` or `χ̊_t ≠ 0` make the per-step mean-square feature movement converge
    in probability to a positive constant. -/
theorem adam_feature_moves_of_rule {φ φ' : ℝ → ℝ} {dloss : ℕ → ℝ → ℝ} {Lφ η ε β₁ β₂ x : ℝ} (hφ : TailAct φ φ')
    (hlip : ∀ a b, |φ a - φ b| ≤ Lφ * |a - b|) (hφ' : Measurable φ') (hℓ : ∀ b, Continuous (dloss b))
    (hd : dloss 0 0 ≠ 0) (hx : x ≠ 0) (hη : 0 < η) (hε : 0 < ε) (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (hβ₂ : 0 < β₂)
    (hβ₂' : β₂ < 1) (t : ℕ) (P : ((ℕ → ℝ) → (Fin 2 → ℝ) → ℝ) → Prop)
    (hrule : ∀ T F, LPS T F (thetaStarA φ φ' dloss η ε β₁ β₂ 1 fun _ (_ : Fin 1) => x) → P F →
      LPS T (fun θ r => φ' (F θ r)) (thetaStarA φ φ' dloss η ε β₁ β₂ 1 fun _ (_ : Fin 1) => x))
    (hP : ∀ s ≤ t, P (fun θ r => hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ (_ : Fin 1) => x) s θ r).u fun _ => x))
    (ht : 0 < β₁ ∨ thetaStarA φ φ' dloss η ε β₁ β₂ 1 (fun _ (_ : Fin 1) => x) t ≠ 0) :
    ∃ c > 0, CvP (fun n => Limits.weightLaw n 2)
      (fun n E => Ops.meanSquare n (fun i =>
        φ (hid (trajA φ φ' dloss η ε β₁ β₂ 1 (fun _ (_ : Fin 1) => x) E (t + 1)).U (fun _ => x) i)
          - φ (hid (trajA φ φ' dloss η ε β₁ β₂ 1 (fun _ (_ : Fin 1) => x) E t).U (fun _ => x) i))) c := by
  have h₀ : thetaStarA φ φ' dloss η ε β₁ β₂ 1 (fun _ (_ : Fin 1) => x) 0 ≠ 0 := by rwa [thetaStarA_zero hlip]
  exact ⟨_, adam_moving_meanSquare_pos hφ hlip hφ' hx hη hε hβ₁ hβ₁' hβ₂ hβ₂' _ t h₀ ht,
    adamT_featureStep_limit_of_rule_le hlip hℓ hβ₁ hβ₁'.le hβ₂ hβ₂' hε (fun _ (_ : Fin 1) => x) ((t + 1) * 1) P hrule
      (fun s _ _ hs => hP s (by omega)) t (fun _ => x) le_rfl⟩

/-- SiLU: the executed Adam run's hidden features move at step `t+1`. -/
theorem silu_adam_feature_moves {dloss : ℕ → ℝ → ℝ} {η ε β₁ β₂ x : ℝ} (hℓ : ∀ b, Continuous (dloss b))
    (hd : dloss 0 0 ≠ 0) (hx : x ≠ 0) (hη : 0 < η) (hε : 0 < ε) (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (hβ₂ : 0 < β₂)
    (hβ₂' : β₂ < 1) (t : ℕ)
    (ht : 0 < β₁ ∨ thetaStarA Ops.silu (Ops.siluVjp 1) dloss η ε β₁ β₂ 1 (fun _ (_ : Fin 1) => x) t ≠ 0) :
    ∃ c > 0, CvP (fun n => Limits.weightLaw n 2)
      (fun n E => Ops.meanSquare n (fun i =>
        Ops.silu (hid (trajA Ops.silu (Ops.siluVjp 1) dloss η ε β₁ β₂ 1 (fun _ (_ : Fin 1) => x) E (t + 1)).U (fun _ => x) i)
          - Ops.silu (hid (trajA Ops.silu (Ops.siluVjp 1) dloss η ε β₁ β₂ 1 (fun _ (_ : Fin 1) => x) E t).U
            (fun _ => x) i))) c := by
  have hm : Measurable fun z : ℝ => Ops.siluVjp 1 z := by simp only [ActLower.siluVjp_one]; fun_prop
  exact adam_feature_moves_of_rule tailAct_silu
    (abs_sub_le_of_deriv Coefficients.silu_sups.1 Coefficients.silu_sups.2.1) hm hℓ hd hx hη hε hβ₁ hβ₁' hβ₂
    hβ₂' t (fun _ => True) (fun _ _ hF _ => hF.comp Coefficients.silu_sups.2.2) (fun _ _ => trivial) ht

/-- Exact GELU: the executed Adam run's hidden features move at step `t+1`. -/
theorem gelu_adam_feature_moves {dloss : ℕ → ℝ → ℝ} {η ε β₁ β₂ x : ℝ} (hℓ : ∀ b, Continuous (dloss b))
    (hd : dloss 0 0 ≠ 0) (hx : x ≠ 0) (hη : 0 < η) (hε : 0 < ε) (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (hβ₂ : 0 < β₂)
    (hβ₂' : β₂ < 1) (t : ℕ)
    (ht : 0 < β₁ ∨ thetaStarA Ops.gelu Gelu.geluD dloss η ε β₁ β₂ 1 (fun _ (_ : Fin 1) => x) t ≠ 0) :
    ∃ c > 0, CvP (fun n => Limits.weightLaw n 2)
      (fun n E => Ops.meanSquare n (fun i =>
        Ops.gelu (hid (trajA Ops.gelu Gelu.geluD dloss η ε β₁ β₂ 1 (fun _ (_ : Fin 1) => x) E (t + 1)).U (fun _ => x) i)
          - Ops.gelu (hid (trajA Ops.gelu Gelu.geluD dloss η ε β₁ β₂ 1 (fun _ (_ : Fin 1) => x) E t).U (fun _ => x) i)))
      c :=
  adam_feature_moves_of_rule tailAct_gelu Gelu.gelu_lipschitz Gelu.measurable_geluD hℓ hd hx hη hε hβ₁ hβ₁' hβ₂
    hβ₂' t (fun _ => True)
    (fun _ _ hF _ => hF.comp fun a b => by simpa only [Gelu.geluVjp_one] using Coefficients.gelu_sups.2.2 a b)
    (fun _ _ => trivial) ht

/-- ReLU (bounded loss derivative, learning rate below the no-atom threshold `a_(t+1) < 1` of
    `adamT_limit_twoSlope_le`): the executed Adam run's hidden features move at step `t+1`. -/
theorem relu_adam_feature_moves {dloss : ℕ → ℝ → ℝ} {M η ε β₁ β₂ x : ℝ} (hℓ : ∀ b, Continuous (dloss b))
    (hM : ∀ b z, |dloss b z| ≤ M) (hd : dloss 0 0 ≠ 0) (hx : x ≠ 0) (hη : 0 < η) (hε : 0 < ε) (hβ₁ : 0 ≤ β₁)
    (hβ₁' : β₁ < 1) (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) (t : ℕ)
    (hlip : (TrainNoAtom.lipSeq (TrainNoAtom.wBound 1 0 M 1 fun _ (_ : Fin 1) => x) η β₁ β₂ ε (t + 1)).1 < 1)
    (ht : 0 < β₁ ∨ thetaStarA Ops.relu (Ops.reluVjp 1) dloss η ε β₁ β₂ 1 (fun _ (_ : Fin 1) => x) t ≠ 0) :
    ∃ c > 0, CvP (fun n => Limits.weightLaw n 2)
      (fun n E => Ops.meanSquare n (fun i =>
        Ops.relu (hid (trajA Ops.relu (Ops.reluVjp 1) dloss η ε β₁ β₂ 1 (fun _ (_ : Fin 1) => x) E (t + 1)).U (fun _ => x) i)
          - Ops.relu (hid (trajA Ops.relu (Ops.reluVjp 1) dloss η ε β₁ β₂ 1 (fun _ (_ : Fin 1) => x) E t).U
            (fun _ => x) i))) c := by
  have e1 : (Ops.relu : ℝ → ℝ) = TrainNoAtom.twoSlope 1 0 := funext fun z => by
    unfold Ops.relu TrainNoAtom.twoSlope TrainNoAtom.slope
    split_ifs with h
    · simp [max_eq_left h.le]
    · simp [max_eq_right (not_lt.1 h)]
  have e2 : (Ops.reluVjp 1 : ℝ → ℝ) = TrainNoAtom.slope 1 0 := funext fun z => by
    simp [Ops.reluVjp, TrainNoAtom.slope]
  rw [e1, e2] at ht ⊢
  have hatom := (TrainNoAtom.adamT_limit_twoSlope_le 1 0 η ε β₁ β₂ M dloss 1 (fun _ (_ : Fin 1) => x) (t + 1) one_pos hℓ
    ((abs_nonneg _).trans (hM 0 0)) (fun p _ => TrainNoAtom.thetaStarA_bound hM p)
    (fun _ _ h => hx (congrFun h 0)) hβ₁ hβ₁' hβ₂ hβ₂' hε hlip).1
  exact adam_feature_moves_of_rule (e1 ▸ e2 ▸ tailAct_relu) (TrainNoAtom.twoSlope_lipschitz 1 0)
    (TrainNoAtom.slope_measurable 1 0) hℓ hd hx hη hε hβ₁ hβ₁' hβ₂ hβ₂' t
    (fun F => stdPi 2 {r | F (thetaStarA (TrainNoAtom.twoSlope 1 0) (TrainNoAtom.slope 1 0) dloss η ε β₁ β₂ 1
      fun _ (_ : Fin 1) => x) r = 0} = 0)
    (fun _ _ hF h => hF.jump (TrainNoAtom.slope_measurable 1 0) (TrainNoAtom.slope_bound 1 0) le_rfl
      (fun a b ha hb => by simp [TrainNoAtom.slope, ha, hb])
      (fun a b ha hb => by simp [TrainNoAtom.slope, not_lt.2 ha.le, not_lt.2 hb.le]) h)
    (fun s hs => hatom s 0 one_pos (by omega)) ht

end TensorEngine.Programs.Training
