/- The executed μP Adam run `trajA` (batch 1, one input `x ∈ ℝ^d, x ≠ 0` repeated, any `d`): its per-step mean-square
   hidden-feature movement converges in probability to a constant `c ≥ 0`, positive exactly when
   `θ*_t ≠ 0 ∨ (β₁ > 0 ∧ ∃ q < t, θ*_q ≠ 0)` (θ* = `thetaStarA`, `θ*_0 = ℓ'_0(0)`) and otherwise 0; its movement from
   initialisation after `t` steps converges to `c ≥ 0`, positive exactly when some `θ*_q ≠ 0`, `q < t` (ReLU also:
   bounded ℓ' and the small-lr no-atom condition). For bounded activations (`SlowTail`) the per-step iff holds as
   stated; the cumulative iff needs an exponential tail of φ' (`ExpTail`, tanh and sigmoid) or a flat edge
   (`FlatEdge`, relu6 and hardsigmoid; limit side only). A
   nondegeneracy witness for the `non-lazy tensors` desideratum on a hidden layer under Adam; no lower bound uniform in
   the step. -/
import TensorEngine.Proofs.Programs.Training.ExpTail
import TensorEngine.Proofs.Programs.Training.FlatEdge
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

/-- **Feature movement of the executed Adam run** (horizon `H`, a rule for φ'): for steps `a ≤ t`, the mean square of
    `φ(h^t(x)) − φ(h^a(x))` over the width converges to its row-program limit at `thetaStarA`. -/
theorem adamT_featureMove_limit_of_rule_le {φ φ' : ℝ → ℝ} {dloss : ℕ → ℝ → ℝ} {Lφ : ℝ}
    (hφ : ∀ x y, |φ x - φ y| ≤ Lφ * |x - y|) (hℓ : ∀ b, Continuous (dloss b)) {η ε β₁ β₂ : ℝ}
    (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ ≤ 1) (hβ₂ : 0 ≤ β₂) (hβ₂' : β₂ < 1) (hε : 0 < ε) {B : ℕ} (ξs : ℕ → Fin d → ℝ)
    (H : ℕ) (P : ((ℕ → ℝ) → (Fin (d + 1) → ℝ) → ℝ) → Prop)
    (hrule : ∀ T F, LPS T F (thetaStarA φ φ' dloss η ε β₁ β₂ B ξs) → P F →
      LPS T (fun θ r => φ' (F θ r)) (thetaStarA φ φ' dloss η ε β₁ β₂ B ξs))
    (hP : ∀ s b, b < B → (s + 1) * B ≤ H → P (fun θ r => hu (rsA φ φ' η ε β₁ β₂ B ξs s θ r).u (ξs b)))
    {a t : ℕ} (ha : a ≤ t) (x : Fin d → ℝ) (ht : t * B ≤ H) :
    CvP (fun n => Limits.weightLaw n (d + 1))
      (fun n E => Ops.meanSquare n (fun i => φ (hid (trajA φ φ' dloss η ε β₁ β₂ B ξs E t).U x i)
        - φ (hid (trajA φ φ' dloss η ε β₁ β₂ B ξs E a).U x i)))
      (∫ r, (φ (hu (rsA φ φ' η ε β₁ β₂ B ξs t (thetaStarA φ φ' dloss η ε β₁ β₂ B ξs) r).u x)
        - φ (hu (rsA φ φ' η ε β₁ β₂ B ξs a (thetaStarA φ φ' dloss η ε β₁ β₂ B ξs) r).u x)) ^ 2
        ∂(stdPi (d + 1))) := by
  set θs := thetaStarA φ φ' dloss η ε β₁ β₂ B ξs
  have hchi := (TrainNoAtom.adamT_limit_of_rule_le hφ hℓ hβ₁ hβ₁' hβ₂ hβ₂' hε ξs H P hrule hP).1
  have hrows := TrainNoAtom.rsA_LPS_le hφ hβ₁ hβ₁' hβ₂ hβ₂' hε B ξs (t * B) θs P (hrule _)
    (fun s b hb hs => hP s b hb (hs.trans ht))
  have h1 := (LPS.hu (fun j => ((hrows t le_rfl).1 j).1) x).comp hφ
  have h0 := (LPS.hu (fun j => ((hrows a (Nat.mul_le_mul_right B ha)).1 j).1) x).comp hφ
  have hL := lln_LPS (((h1.sub h0).mul (h1.sub h0)).congr fun θ r => (sq _).symm)
    (θ := fun n E => chiHatA φ φ' dloss η ε β₁ β₂ B ξs E) (fun s hs => hchi s (hs.le.trans ht))
  refine CvP.congr (fun n E => ?_) hL
  rw [Ops.meanSquare_eq]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [hid_eq_hu, hid_eq_hu, (trajA_rows φ φ' dloss η ε β₁ β₂ hβ₂ hβ₂'.le ξs E t i).1,
    (trajA_rows φ φ' dloss η ε β₁ β₂ hβ₂ hβ₂'.le ξs E a i).1]

/-- The mean square of `φ(Z_a) − φ(Z_b)` is positive iff they differ on a set of positive measure (given a uniform
    bound on the integrand). -/
private lemma integral_sq_pos_iff {φ φ' : ℝ → ℝ} {η ε β₁ β₂ : ℝ} {x : Fin d → ℝ} (hφ : Continuous φ)
    (hφ' : Measurable φ') (θ : ℕ → ℝ) (a b : ℕ)
    (hbd : ∃ C, ∀ r, |φ (hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) a θ r).u x)
      - φ (hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) b θ r).u x)| ≤ C) :
    0 < ∫ r, (φ (hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) a θ r).u x)
      - φ (hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) b θ r).u x)) ^ 2 ∂(stdPi (d + 1)) ↔
      0 < stdPi (d + 1) {r | φ (hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) a θ r).u x) ≠
        φ (hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) b θ r).u x)} := by
  set Z := fun s (r : Fin (d + 1) → ℝ) => hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) s θ r).u x with hZ
  obtain ⟨C, hC⟩ := hbd
  have hZm : ∀ s, Measurable (φ ∘ Z s) := fun s =>
    hφ.measurable.comp ((hu_continuous x).measurable.comp (measurable_pi_iff.2 fun j =>
      ((rsA_measurable hφ.measurable hφ' η ε β₁ β₂ 1 (fun _ => x) θ s).1 j).1))
  have hint : Integrable (fun r => (φ (Z a r) - φ (Z b r)) ^ 2) (stdPi (d + 1)) := by
    refine Integrable.of_bound (((hZm _).sub (hZm _)).pow_const 2).aestronglyMeasurable (C ^ 2)
      (Eventually.of_forall fun r => ?_)
    rw [Real.norm_eq_abs, abs_pow]
    exact pow_le_pow_left₀ (abs_nonneg _) (hC r) 2
  rw [integral_pos_iff_support_of_nonneg (fun r => sq_nonneg _) hint]
  convert Iff.rfl using 3
  ext r
  simp [Function.support, sub_eq_zero, Z]

/-- A Lipschitz φ moves by at most `Lφ` times the drift bound `rsA_one_drift` (β₁ = 0 if β₂ = 0). -/
private lemma feature_diff_le_of_lip {φ φ' : ℝ → ℝ} {Lφ η ε β₁ β₂ : ℝ} {x : Fin d → ℝ}
    (hlip : ∀ a b, |φ a - φ b| ≤ Lφ * |a - b|) (hη : 0 ≤ η) (hε : 0 ≤ ε) (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1)
    (hβ₂ : 0 ≤ β₂) (hβ₂' : β₂ < 1) (hβ₁₂ : β₂ = 0 → β₁ = 0) (θ : ℕ → ℝ) (a b : ℕ) :
    ∃ C, ∀ r, |φ (hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) a θ r).u x)
      - φ (hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) b θ r).u x)| ≤ C := by
  set D := fun s => η * (∑ j, |x j * (1 / Real.sqrt d)|) * ∑ q ∈ range s, adamC β₁ β₂ (q + 1)
  refine ⟨Lφ * (D a + D b), fun r => (hlip _ _).trans (mul_le_mul_of_nonneg_left ?_ (lip_nonneg hlip))⟩
  refine (abs_sub_le _ (hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) 0 θ r).u x) _).trans ?_
  rw [abs_sub_comm (hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) 0 θ r).u x)]
  exact add_le_add (rsA_one_drift φ φ' x hβ₁ hβ₁' hβ₂ hβ₂' hβ₁₂ hε hη a θ r).1
    (rsA_one_drift φ φ' x hβ₁ hβ₁' hβ₂ hβ₂' hβ₁₂ hε hη b θ r).1

/-- A bounded φ moves by at most twice its bound. -/
private lemma feature_diff_le_of_bdd {φ φ' : ℝ → ℝ} {B η ε β₁ β₂ : ℝ} {x : Fin d → ℝ} (hB : ∀ z, |φ z| ≤ B)
    (θ : ℕ → ℝ) (a b : ℕ) :
    ∃ C, ∀ r, |φ (hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) a θ r).u x)
      - φ (hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) b θ r).u x)| ≤ C :=
  ⟨B + B, fun _ => (abs_sub _ _).trans (add_le_add (hB _) (hB _))⟩

/-- The limit mean-square movement of the hidden feature at step `t+1` (batch 1, one repeated input `x ≠ 0`, any
    `d`, β₁ = 0 if β₂ = 0) is positive exactly when `θ t ≠ 0` or (`β₁ > 0` and an earlier `θ q ≠ 0`). -/
theorem adam_moving_meanSquare_pos_iff {φ φ' : ℝ → ℝ} {Lφ η ε β₁ β₂ : ℝ} {x : Fin d → ℝ} (hφ : TailAct φ φ')
    (hlip : ∀ a b, |φ a - φ b| ≤ Lφ * |a - b|) (hφ' : Measurable φ') (hx : x ≠ 0) (hη : 0 < η) (hε : 0 < ε)
    (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (hβ₂ : 0 ≤ β₂) (hβ₂' : β₂ < 1) (hβ₁₂ : β₂ = 0 → β₁ = 0) (θ : ℕ → ℝ) (t : ℕ) :
    0 < ∫ r, (φ (hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) (t + 1) θ r).u x)
      - φ (hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) t θ r).u x)) ^ 2 ∂(stdPi (d + 1)) ↔
      (θ t ≠ 0 ∨ (0 < β₁ ∧ ∃ q < t, θ q ≠ 0)) :=
  (integral_sq_pos_iff hφ.cont hφ' θ (t + 1) t
    (feature_diff_le_of_lip hlip hη.le hε.le hβ₁ hβ₁' hβ₂ hβ₂' hβ₁₂ θ (t + 1) t)).trans
    (adam_moving_event_iff hφ hx hη hε hβ₁ hβ₁' hβ₂ hβ₂' hβ₁₂ θ t)

/-- The limit mean-square cumulative movement `φ(Z_t) − φ(Z_0)` of the hidden feature (batch 1, one repeated input
    `x ≠ 0`, any `d`) is positive exactly when some `θ q ≠ 0`, `q < t`. -/
theorem adam_cumulative_meanSquare_pos_iff {φ φ' : ℝ → ℝ} {Lφ η ε β₁ β₂ : ℝ} {x : Fin d → ℝ} (hφ : TailAct φ φ')
    (hlip : ∀ a b, |φ a - φ b| ≤ Lφ * |a - b|) (hφ' : Measurable φ') (hx : x ≠ 0) (hη : 0 < η) (hε : 0 < ε)
    (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) (θ : ℕ → ℝ) (t : ℕ) :
    0 < ∫ r, (φ (hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) t θ r).u x)
      - φ (hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) 0 θ r).u x)) ^ 2 ∂(stdPi (d + 1)) ↔ ∃ q < t, θ q ≠ 0 :=
  (integral_sq_pos_iff hφ.cont hφ' θ t 0
    (feature_diff_le_of_lip hlip hη.le hε.le hβ₁ hβ₁' hβ₂.le hβ₂' (fun h => absurd h hβ₂.ne') θ t 0)).trans
    (adam_cumulative_moving_event_iff hφ hx hη hε hβ₁ hβ₁' hβ₂ hβ₂' θ t)

/-- Bounded activations (`SlowTail`): the limit mean-square movement of the hidden feature at step `t+1` (batch 1,
    one repeated input `x ≠ 0`, any `d`, 0 ≤ β₂ < 1) is positive exactly when `θ t ≠ 0` or (`β₁ > 0` and an earlier
    `θ q ≠ 0`). -/
theorem adam_moving_meanSquare_pos_iff_slow {φ φ' : ℝ → ℝ} {η ε β₁ β₂ : ℝ} {x : Fin d → ℝ}
    (hφ : SlowTail φ φ') (hφ' : Measurable φ') (hx : x ≠ 0) (hη : 0 < η) (hε : 0 < ε) (hβ₁ : 0 ≤ β₁)
    (hβ₁' : β₁ < 1) (hβ₂ : 0 ≤ β₂) (hβ₂' : β₂ < 1) (θ : ℕ → ℝ) (t : ℕ) :
    0 < ∫ r, (φ (hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) (t + 1) θ r).u x)
      - φ (hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) t θ r).u x)) ^ 2 ∂(stdPi (d + 1)) ↔
      (θ t ≠ 0 ∨ (0 < β₁ ∧ ∃ q < t, θ q ≠ 0)) :=
  (integral_sq_pos_iff hφ.cont hφ' θ (t + 1) t
    (feature_diff_le_of_bdd (fun z => (hφ.bdd.choose_spec z).1) θ (t + 1) t)).trans
    (adam_moving_event_iff_slow hφ hx hη hε hβ₁ hβ₁' hβ₂ hβ₂' θ t)

/-- Bounded activations with an exponential tail (`SlowTail`, `ExpTail φ' ν`, ν ≠ 0): the limit mean-square cumulative
    movement `φ(Z_t) − φ(Z_0)` of the hidden feature (batch 1, one repeated input `x ≠ 0`, any `d`, 0 ≤ β₂ < 1) is
    positive exactly when some `θ q ≠ 0`, `q < t`. -/
theorem adam_cumulative_meanSquare_pos_iff_exp {φ φ' : ℝ → ℝ} {η ε β₁ β₂ ν : ℝ} {x : Fin d → ℝ}
    (hφ : SlowTail φ φ') (he : ExpTail φ' ν) (hν : ν ≠ 0) (hφ' : Measurable φ') (hx : x ≠ 0) (hη : 0 < η)
    (hε : 0 < ε) (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (hβ₂ : 0 ≤ β₂) (hβ₂' : β₂ < 1) (θ : ℕ → ℝ) (t : ℕ) :
    0 < ∫ r, (φ (hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) t θ r).u x)
      - φ (hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) 0 θ r).u x)) ^ 2 ∂(stdPi (d + 1)) ↔ ∃ q < t, θ q ≠ 0 :=
  (integral_sq_pos_iff hφ.cont hφ' θ t 0 (feature_diff_le_of_bdd (fun z => (hφ.bdd.choose_spec z).1) θ t 0)).trans
    (adam_cumulative_moving_event_iff_exp hφ he hν hx hη hε hβ₁ hβ₁' hβ₂ hβ₂' θ t)

/-- Bounded flat-edged activations (`FlatEdge`, |φ| ≤ B: relu6, hardsigmoid): the limit mean-square cumulative
    movement `φ(Z_t) − φ(Z_0)` of the hidden feature (batch 1, one repeated input `x ≠ 0`, any `d`, all η, ε > 0,
    0 ≤ β₁ < 1, 0 ≤ β₂ < 1) is positive exactly when some `θ q ≠ 0`, `q < t`. -/
theorem adam_cumulative_meanSquare_pos_iff_flat {φ φ' : ℝ → ℝ} {e w B η ε β₁ β₂ : ℝ} {x : Fin d → ℝ}
    (hφ : FlatEdge φ φ' e w) (hB : ∀ z, |φ z| ≤ B) (hφ' : Measurable φ') (hx : x ≠ 0) (hη : 0 < η) (hε : 0 < ε)
    (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (hβ₂ : 0 ≤ β₂) (hβ₂' : β₂ < 1) (θ : ℕ → ℝ) (t : ℕ) :
    0 < ∫ r, (φ (hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) t θ r).u x)
      - φ (hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) 0 θ r).u x)) ^ 2 ∂(stdPi (d + 1)) ↔ ∃ q < t, θ q ≠ 0 :=
  (integral_sq_pos_iff hφ.cont hφ' θ t 0 (feature_diff_le_of_bdd hB θ t 0)).trans
    (adam_cumulative_moving_event_iff_flat hφ hx hη hε hβ₁ hβ₁' hβ₂ hβ₂' θ t)

/-- relu6: the limit mean-square cumulative movement `relu6(Z_t) − relu6(Z_0)` of the hidden feature (batch 1, one
    repeated input `x ≠ 0`, any `d`, all η, ε > 0, 0 ≤ β₁ < 1, 0 ≤ β₂ < 1) is positive exactly when some `θ q ≠ 0`,
    `q < t`. -/
theorem relu6_adam_cumulative_meanSquare_pos_iff {η ε β₁ β₂ : ℝ} {x : Fin d → ℝ} (hx : x ≠ 0) (hη : 0 < η)
    (hε : 0 < ε) (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (hβ₂ : 0 ≤ β₂) (hβ₂' : β₂ < 1) (θ : ℕ → ℝ) (t : ℕ) :
    0 < ∫ r, (Ops.relu6 (hu (rsA Ops.relu6 (Ops.relu6Vjp 1) η ε β₁ β₂ 1 (fun _ => x) t θ r).u x)
      - Ops.relu6 (hu (rsA Ops.relu6 (Ops.relu6Vjp 1) η ε β₁ β₂ 1 (fun _ => x) 0 θ r).u x)) ^ 2 ∂(stdPi (d + 1)) ↔
      ∃ q < t, θ q ≠ 0 := by
  have hB : ∀ z : ℝ, |Ops.relu6 z| ≤ 6 := fun z => by
    rw [Ops.relu6_real, abs_le]
    exact ⟨by linarith [le_max_right z 0, le_min (le_max_right z 0) (by norm_num : (0 : ℝ) ≤ 6)], min_le_right _ _⟩
  have hφ' : Measurable (Ops.relu6Vjp 1 : ℝ → ℝ) := by
    rw [show (Ops.relu6Vjp 1 : ℝ → ℝ) = fun z => if 0 < z ∧ z < 6 then 1 else 0 from funext (Ops.relu6Vjp_real 1)]
    exact Measurable.ite ((measurableSet_lt measurable_const measurable_id).inter
      (measurableSet_lt measurable_id measurable_const)) measurable_const measurable_const
  exact adam_cumulative_meanSquare_pos_iff_flat flatEdge_relu6 hB hφ' hx hη hε hβ₁ hβ₁' hβ₂ hβ₂' θ t

/-- `adam_cumulative_meanSquare_pos_iff_flat` for hardsigmoid with its shipped backward. -/
theorem hardSigmoid_adam_cumulative_meanSquare_pos_iff {η ε β₁ β₂ : ℝ} {x : Fin d → ℝ} (hx : x ≠ 0) (hη : 0 < η)
    (hε : 0 < ε) (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (hβ₂ : 0 ≤ β₂) (hβ₂' : β₂ < 1) (θ : ℕ → ℝ) (t : ℕ) :
    0 < ∫ r, (Ops.hardSigmoid (hu (rsA Ops.hardSigmoid (Ops.hardSigmoidVjp 1) η ε β₁ β₂ 1 (fun _ => x) t θ r).u x)
      - Ops.hardSigmoid (hu (rsA Ops.hardSigmoid (Ops.hardSigmoidVjp 1) η ε β₁ β₂ 1 (fun _ => x) 0 θ r).u x)) ^ 2
      ∂(stdPi (d + 1)) ↔ ∃ q < t, θ q ≠ 0 := by
  have hB : ∀ z : ℝ, |Ops.hardSigmoid z| ≤ 1 := fun z => by
    rw [Ops.hardSigmoid_real, abs_le]
    exact ⟨by linarith [le_min (le_max_right (z / 6 + 1 / 2) 0) (zero_le_one' ℝ)], min_le_right _ _⟩
  have hφ' : Measurable (Ops.hardSigmoidVjp 1 : ℝ → ℝ) := by
    rw [show (Ops.hardSigmoidVjp 1 : ℝ → ℝ) = fun z => if -3 < z ∧ z < 3 then 1 * (11184811 / 67108864) else 0 from
      funext (Ops.hardSigmoidVjp_real 1)]
    exact Measurable.ite ((measurableSet_lt measurable_const measurable_id).inter
      (measurableSet_lt measurable_id measurable_const)) measurable_const measurable_const
  exact adam_cumulative_meanSquare_pos_iff_flat flatEdge_hardSigmoid hB hφ' hx hη hε hβ₁ hβ₁' hβ₂ hβ₂' θ t

/-- **The executed Adam run's hidden features move exactly when the limit loss derivatives allow it** (batch 1, one
    repeated input `x ≠ 0`, any `d`, a rule for φ' along the first `t+1` steps). Per step: the mean-square movement of
    `φ(h^(t+1)(x)) − φ(h^t(x))` over the width converges in probability to some `c ≥ 0`, and `c > 0` iff
    `θ*_t ≠ 0 ∨ (β₁ > 0 ∧ ∃ q < t, θ*_q ≠ 0)` (θ* = `thetaStarA`, `θ*_0 = ℓ'_0(0)` by `thetaStarA_zero`).
    Cumulatively: the mean square of `φ(h^(t+1)(x)) − φ(h^0(x))` converges to some `c ≥ 0`, and `c > 0` iff some
    `θ*_q ≠ 0`, `q ≤ t` (so whenever `ℓ'_0(0) ≠ 0`). Verifies the `non-lazy tensors` desideratum's nondegeneracy
    witness on the executed run; no lower bound uniform in `t`. -/
theorem adam_feature_moves_of_rule {φ φ' : ℝ → ℝ} {dloss : ℕ → ℝ → ℝ} {Lφ η ε β₁ β₂ : ℝ} {x : Fin d → ℝ}
    (hφ : TailAct φ φ') (hlip : ∀ a b, |φ a - φ b| ≤ Lφ * |a - b|) (hφ' : Measurable φ')
    (hℓ : ∀ b, Continuous (dloss b)) (hx : x ≠ 0) (hη : 0 < η) (hε : 0 < ε) (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1)
    (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) (t : ℕ) (P : ((ℕ → ℝ) → (Fin (d + 1) → ℝ) → ℝ) → Prop)
    (hrule : ∀ T F, LPS T F (thetaStarA φ φ' dloss η ε β₁ β₂ 1 fun _ => x) → P F →
      LPS T (fun θ r => φ' (F θ r)) (thetaStarA φ φ' dloss η ε β₁ β₂ 1 fun _ => x))
    (hP : ∀ s ≤ t, P (fun θ r => hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) s θ r).u x)) :
    (∃ c ≥ 0, CvP (fun n => Limits.weightLaw n (d + 1))
      (fun n E => Ops.meanSquare n (fun i =>
        φ (hid (trajA φ φ' dloss η ε β₁ β₂ 1 (fun _ => x) E (t + 1)).U x i)
          - φ (hid (trajA φ φ' dloss η ε β₁ β₂ 1 (fun _ => x) E t).U x i))) c ∧
      (0 < c ↔ (thetaStarA φ φ' dloss η ε β₁ β₂ 1 (fun _ => x) t ≠ 0 ∨
        (0 < β₁ ∧ ∃ q < t, thetaStarA φ φ' dloss η ε β₁ β₂ 1 (fun _ => x) q ≠ 0)))) ∧
    ∃ c ≥ 0, CvP (fun n => Limits.weightLaw n (d + 1))
      (fun n E => Ops.meanSquare n (fun i =>
        φ (hid (trajA φ φ' dloss η ε β₁ β₂ 1 (fun _ => x) E (t + 1)).U x i)
          - φ (hid (trajA φ φ' dloss η ε β₁ β₂ 1 (fun _ => x) E 0).U x i))) c ∧
      (0 < c ↔ ∃ q ≤ t, thetaStarA φ φ' dloss η ε β₁ β₂ 1 (fun _ => x) q ≠ 0) :=
  ⟨⟨_, integral_nonneg fun _ => sq_nonneg _,
    adamT_featureMove_limit_of_rule_le hlip hℓ hβ₁ hβ₁'.le hβ₂.le hβ₂' hε (fun _ => x) ((t + 1) * 1) P hrule
      (fun s _ _ hs => hP s (by omega)) t.le_succ x le_rfl,
    adam_moving_meanSquare_pos_iff hφ hlip hφ' hx hη hε hβ₁ hβ₁' hβ₂.le hβ₂' (fun h => absurd h hβ₂.ne') _ t⟩,
   ⟨_, integral_nonneg fun _ => sq_nonneg _,
    adamT_featureMove_limit_of_rule_le hlip hℓ hβ₁ hβ₁'.le hβ₂.le hβ₂' hε (fun _ => x) ((t + 1) * 1) P hrule
      (fun s _ _ hs => hP s (by omega)) (Nat.zero_le _) x le_rfl,
    (adam_cumulative_meanSquare_pos_iff hφ hlip hφ' hx hη hε hβ₁ hβ₁' hβ₂ hβ₂' _ (t + 1)).trans
      (by simp only [Nat.lt_succ_iff])⟩⟩

/-- From the iff form of `adam_feature_moves_of_rule` with `θ 0 ≠ 0`: the cumulative limit is positive, and with
    `β₁ > 0` so is the per-step one. -/
private lemma moves_pos_of_iff {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}
    {X Y : ∀ n, Ω n → ℝ} {θ : ℕ → ℝ} {β₁ : ℝ} {t : ℕ} (h0 : θ 0 ≠ 0)
    (h : (∃ c ≥ 0, CvP μ X c ∧ (0 < c ↔ (θ t ≠ 0 ∨ (0 < β₁ ∧ ∃ q < t, θ q ≠ 0)))) ∧
      ∃ c ≥ 0, CvP μ Y c ∧ (0 < c ↔ ∃ q ≤ t, θ q ≠ 0)) :
    (∃ c > 0, CvP μ Y c) ∧ (0 < β₁ → ∃ c > 0, CvP μ X c) := by
  obtain ⟨⟨c, -, hX, hc⟩, c', -, hY, hc'⟩ := h
  refine ⟨⟨c', hc'.2 ⟨0, t.zero_le, h0⟩, hY⟩, fun hβ => ⟨c, hc.2 ?_, hX⟩⟩
  rcases t.eq_zero_or_pos with rfl | ht
  · exact Or.inl h0
  · exact Or.inr ⟨hβ, 0, ht, h0⟩

/-- **The executed Adam run's hidden features move when `ℓ'_0(0) ≠ 0`** (batch 1, one repeated input `x ≠ 0`, any
    `d`, a rule for φ' along the first `t+1` steps): the mean square of `φ(h^(t+1)(x)) − φ(h^0(x))` over the width
    converges in probability to a positive constant, and with `β₁ > 0` so does that of `φ(h^(t+1)(x)) − φ(h^t(x))`.
    `adam_feature_moves_of_rule` with `θ*_0 = ℓ'_0(0)` (`thetaStarA_zero`), in terms of the loss alone; no lower
    bound uniform in `t`. -/
theorem adam_feature_moves_pos_of_rule {φ φ' : ℝ → ℝ} {dloss : ℕ → ℝ → ℝ} {Lφ η ε β₁ β₂ : ℝ} {x : Fin d → ℝ}
    (hφ : TailAct φ φ') (hlip : ∀ a b, |φ a - φ b| ≤ Lφ * |a - b|) (hφ' : Measurable φ')
    (hℓ : ∀ b, Continuous (dloss b)) (h0 : dloss 0 0 ≠ 0) (hx : x ≠ 0) (hη : 0 < η) (hε : 0 < ε) (hβ₁ : 0 ≤ β₁)
    (hβ₁' : β₁ < 1) (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) (t : ℕ) (P : ((ℕ → ℝ) → (Fin (d + 1) → ℝ) → ℝ) → Prop)
    (hrule : ∀ T F, LPS T F (thetaStarA φ φ' dloss η ε β₁ β₂ 1 fun _ => x) → P F →
      LPS T (fun θ r => φ' (F θ r)) (thetaStarA φ φ' dloss η ε β₁ β₂ 1 fun _ => x))
    (hP : ∀ s ≤ t, P (fun θ r => hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) s θ r).u x)) :
    (∃ c > 0, CvP (fun n => Limits.weightLaw n (d + 1))
      (fun n E => Ops.meanSquare n (fun i =>
        φ (hid (trajA φ φ' dloss η ε β₁ β₂ 1 (fun _ => x) E (t + 1)).U x i)
          - φ (hid (trajA φ φ' dloss η ε β₁ β₂ 1 (fun _ => x) E 0).U x i))) c) ∧
    (0 < β₁ → ∃ c > 0, CvP (fun n => Limits.weightLaw n (d + 1))
      (fun n E => Ops.meanSquare n (fun i =>
        φ (hid (trajA φ φ' dloss η ε β₁ β₂ 1 (fun _ => x) E (t + 1)).U x i)
          - φ (hid (trajA φ φ' dloss η ε β₁ β₂ 1 (fun _ => x) E t).U x i))) c) :=
  moves_pos_of_iff (by rwa [thetaStarA_zero hlip])
    (adam_feature_moves_of_rule hφ hlip hφ' hℓ hx hη hε hβ₁ hβ₁' hβ₂ hβ₂' t P hrule hP)

/-- **Bounded activations: the executed Adam run's hidden features move per step exactly when the limit loss
    derivatives allow it** (`SlowTail`; batch 1, one repeated input `x ≠ 0`, any `d`, 0 ≤ β₂ < 1, a rule for φ' along
    the first `t+1` steps). The mean square of `φ(h^(t+1)(x)) − φ(h^t(x))` over the width converges in probability to
    some `c ≥ 0`, and `c > 0` iff `θ*_t ≠ 0 ∨ (β₁ > 0 ∧ ∃ q < t, θ*_q ≠ 0)` (θ* = `thetaStarA`). No cumulative
    statement without an exponential tail (`adam_feature_moves_of_rule_exp`). Verifies the `non-lazy tensors`
    desideratum's nondegeneracy witness on the executed run for bounded activations; no lower bound uniform in `t`. -/
theorem adam_feature_moves_of_rule_slow {φ φ' : ℝ → ℝ} {dloss : ℕ → ℝ → ℝ} {Lφ η ε β₁ β₂ : ℝ} {x : Fin d → ℝ}
    (hφ : SlowTail φ φ') (hlip : ∀ a b, |φ a - φ b| ≤ Lφ * |a - b|) (hφ' : Measurable φ')
    (hℓ : ∀ b, Continuous (dloss b)) (hx : x ≠ 0) (hη : 0 < η) (hε : 0 < ε) (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1)
    (hβ₂ : 0 ≤ β₂) (hβ₂' : β₂ < 1) (t : ℕ) (P : ((ℕ → ℝ) → (Fin (d + 1) → ℝ) → ℝ) → Prop)
    (hrule : ∀ T F, LPS T F (thetaStarA φ φ' dloss η ε β₁ β₂ 1 fun _ => x) → P F →
      LPS T (fun θ r => φ' (F θ r)) (thetaStarA φ φ' dloss η ε β₁ β₂ 1 fun _ => x))
    (hP : ∀ s ≤ t, P (fun θ r => hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) s θ r).u x)) :
    ∃ c ≥ 0, CvP (fun n => Limits.weightLaw n (d + 1))
      (fun n E => Ops.meanSquare n (fun i =>
        φ (hid (trajA φ φ' dloss η ε β₁ β₂ 1 (fun _ => x) E (t + 1)).U x i)
          - φ (hid (trajA φ φ' dloss η ε β₁ β₂ 1 (fun _ => x) E t).U x i))) c ∧
      (0 < c ↔ (thetaStarA φ φ' dloss η ε β₁ β₂ 1 (fun _ => x) t ≠ 0 ∨
        (0 < β₁ ∧ ∃ q < t, thetaStarA φ φ' dloss η ε β₁ β₂ 1 (fun _ => x) q ≠ 0))) :=
  ⟨_, integral_nonneg fun _ => sq_nonneg _,
    adamT_featureMove_limit_of_rule_le hlip hℓ hβ₁ hβ₁'.le hβ₂ hβ₂' hε (fun _ => x) ((t + 1) * 1) P hrule
      (fun s _ _ hs => hP s (by omega)) t.le_succ x le_rfl,
    adam_moving_meanSquare_pos_iff_slow hφ hφ' hx hη hε hβ₁ hβ₁' hβ₂ hβ₂' _ t⟩

/-- **Bounded activations with an exponential tail: the executed Adam run's hidden features move exactly when the
    limit loss derivatives allow it** (`SlowTail`, `ExpTail φ' ν`, ν ≠ 0, e.g. tanh, sigmoid; batch 1, one repeated
    input `x ≠ 0`, any `d`, 0 ≤ β₂ < 1, a rule for φ' along the first `t+1` steps). Per step as in
    `adam_feature_moves_of_rule_slow`. Cumulatively: the mean square of `φ(h^(t+1)(x)) − φ(h^0(x))` converges in
    probability to some `c ≥ 0`, and `c > 0` iff some `θ*_q ≠ 0`, `q ≤ t` (so whenever `ℓ'_0(0) ≠ 0`). Verifies the
    `non-lazy tensors` desideratum's nondegeneracy witness on the executed run for bounded activations; no lower bound
    uniform in `t`. -/
theorem adam_feature_moves_of_rule_exp {φ φ' : ℝ → ℝ} {dloss : ℕ → ℝ → ℝ} {Lφ η ε β₁ β₂ ν : ℝ} {x : Fin d → ℝ}
    (hφ : SlowTail φ φ') (he : ExpTail φ' ν) (hν : ν ≠ 0) (hlip : ∀ a b, |φ a - φ b| ≤ Lφ * |a - b|)
    (hφ' : Measurable φ') (hℓ : ∀ b, Continuous (dloss b)) (hx : x ≠ 0) (hη : 0 < η) (hε : 0 < ε) (hβ₁ : 0 ≤ β₁)
    (hβ₁' : β₁ < 1) (hβ₂ : 0 ≤ β₂) (hβ₂' : β₂ < 1) (t : ℕ) (P : ((ℕ → ℝ) → (Fin (d + 1) → ℝ) → ℝ) → Prop)
    (hrule : ∀ T F, LPS T F (thetaStarA φ φ' dloss η ε β₁ β₂ 1 fun _ => x) → P F →
      LPS T (fun θ r => φ' (F θ r)) (thetaStarA φ φ' dloss η ε β₁ β₂ 1 fun _ => x))
    (hP : ∀ s ≤ t, P (fun θ r => hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) s θ r).u x)) :
    (∃ c ≥ 0, CvP (fun n => Limits.weightLaw n (d + 1))
      (fun n E => Ops.meanSquare n (fun i =>
        φ (hid (trajA φ φ' dloss η ε β₁ β₂ 1 (fun _ => x) E (t + 1)).U x i)
          - φ (hid (trajA φ φ' dloss η ε β₁ β₂ 1 (fun _ => x) E t).U x i))) c ∧
      (0 < c ↔ (thetaStarA φ φ' dloss η ε β₁ β₂ 1 (fun _ => x) t ≠ 0 ∨
        (0 < β₁ ∧ ∃ q < t, thetaStarA φ φ' dloss η ε β₁ β₂ 1 (fun _ => x) q ≠ 0)))) ∧
    ∃ c ≥ 0, CvP (fun n => Limits.weightLaw n (d + 1))
      (fun n E => Ops.meanSquare n (fun i =>
        φ (hid (trajA φ φ' dloss η ε β₁ β₂ 1 (fun _ => x) E (t + 1)).U x i)
          - φ (hid (trajA φ φ' dloss η ε β₁ β₂ 1 (fun _ => x) E 0).U x i))) c ∧
      (0 < c ↔ ∃ q ≤ t, thetaStarA φ φ' dloss η ε β₁ β₂ 1 (fun _ => x) q ≠ 0) :=
  ⟨adam_feature_moves_of_rule_slow hφ hlip hφ' hℓ hx hη hε hβ₁ hβ₁' hβ₂ hβ₂' t P hrule hP,
   ⟨_, integral_nonneg fun _ => sq_nonneg _,
    adamT_featureMove_limit_of_rule_le hlip hℓ hβ₁ hβ₁'.le hβ₂ hβ₂' hε (fun _ => x) ((t + 1) * 1) P hrule
      (fun s _ _ hs => hP s (by omega)) (Nat.zero_le _) x le_rfl,
    (adam_cumulative_meanSquare_pos_iff_exp hφ he hν hφ' hx hη hε hβ₁ hβ₁' hβ₂ hβ₂' _ (t + 1)).trans
      (by simp only [Nat.lt_succ_iff])⟩⟩

/-- SiLU is 5/4-Lipschitz. -/
private lemma silu_lip : ∀ a b : ℝ, |Ops.silu a - Ops.silu b| ≤ 5 / 4 * |a - b| :=
  abs_sub_le_of_deriv Coefficients.silu_sups.1 Coefficients.silu_sups.2.1

/-- ReLU and its shipped derivative are the two-slope pair `(1, 0)`. -/
private lemma relu_eq : (Ops.relu : ℝ → ℝ) = TrainNoAtom.twoSlope 1 0 := funext fun z => by
  unfold Ops.relu TrainNoAtom.twoSlope TrainNoAtom.slope
  split_ifs with h
  · simp [max_eq_left h.le]
  · simp [max_eq_right (not_lt.1 h)]

private lemma reluVjp_eq : (Ops.reluVjp 1 : ℝ → ℝ) = TrainNoAtom.slope 1 0 := funext fun z => by
  simp [Ops.reluVjp, TrainNoAtom.slope]

/-- SiLU: the executed Adam run's hidden-feature movement at step `t+1` converges to `c ≥ 0`, positive exactly under
    the `thetaStarA` condition (batch 1, one repeated input, any `d`); the movement from initialisation after `t+1`
    steps converges to `c ≥ 0`, positive iff some `θ*_q ≠ 0`, `q ≤ t`. No bound uniform in `t`. -/
theorem silu_adam_feature_moves {dloss : ℕ → ℝ → ℝ} {η ε β₁ β₂ : ℝ} {x : Fin d → ℝ}
    (hℓ : ∀ b, Continuous (dloss b)) (hx : x ≠ 0) (hη : 0 < η) (hε : 0 < ε) (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1)
    (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) (t : ℕ) :
    (∃ c ≥ 0, CvP (fun n => Limits.weightLaw n (d + 1))
      (fun n E => Ops.meanSquare n (fun i =>
        Ops.silu (hid (trajA Ops.silu (Ops.siluVjp 1) dloss η ε β₁ β₂ 1 (fun _ => x) E (t + 1)).U x i)
          - Ops.silu (hid (trajA Ops.silu (Ops.siluVjp 1) dloss η ε β₁ β₂ 1 (fun _ => x) E t).U x i))) c ∧
      (0 < c ↔ (thetaStarA Ops.silu (Ops.siluVjp 1) dloss η ε β₁ β₂ 1 (fun _ => x) t ≠ 0 ∨
        (0 < β₁ ∧ ∃ q < t, thetaStarA Ops.silu (Ops.siluVjp 1) dloss η ε β₁ β₂ 1 (fun _ => x) q ≠ 0)))) ∧
    ∃ c ≥ 0, CvP (fun n => Limits.weightLaw n (d + 1))
      (fun n E => Ops.meanSquare n (fun i =>
        Ops.silu (hid (trajA Ops.silu (Ops.siluVjp 1) dloss η ε β₁ β₂ 1 (fun _ => x) E (t + 1)).U x i)
          - Ops.silu (hid (trajA Ops.silu (Ops.siluVjp 1) dloss η ε β₁ β₂ 1 (fun _ => x) E 0).U x i))) c ∧
      (0 < c ↔ ∃ q ≤ t, thetaStarA Ops.silu (Ops.siluVjp 1) dloss η ε β₁ β₂ 1 (fun _ => x) q ≠ 0) := by
  have hm : Measurable fun z : ℝ => Ops.siluVjp 1 z := by simp only [ActLower.siluVjp_one]; fun_prop
  exact adam_feature_moves_of_rule tailAct_silu silu_lip hm hℓ hx hη hε hβ₁ hβ₁' hβ₂
    hβ₂' t (fun _ => True) (fun _ _ hF _ => hF.comp Coefficients.silu_sups.2.2) (fun _ _ => trivial)

/-- Exact GELU: the executed Adam run's hidden-feature movement at step `t+1` converges to `c ≥ 0`, positive exactly
    under the `thetaStarA` condition (batch 1, one repeated input, any `d`); the movement from initialisation after
    `t+1` steps converges to `c ≥ 0`, positive iff some `θ*_q ≠ 0`, `q ≤ t`. No bound uniform in `t`. -/
theorem gelu_adam_feature_moves {dloss : ℕ → ℝ → ℝ} {η ε β₁ β₂ : ℝ} {x : Fin d → ℝ}
    (hℓ : ∀ b, Continuous (dloss b)) (hx : x ≠ 0) (hη : 0 < η) (hε : 0 < ε) (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1)
    (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) (t : ℕ) :
    (∃ c ≥ 0, CvP (fun n => Limits.weightLaw n (d + 1))
      (fun n E => Ops.meanSquare n (fun i =>
        Ops.gelu (hid (trajA Ops.gelu Gelu.geluD dloss η ε β₁ β₂ 1 (fun _ => x) E (t + 1)).U x i)
          - Ops.gelu (hid (trajA Ops.gelu Gelu.geluD dloss η ε β₁ β₂ 1 (fun _ => x) E t).U x i))) c ∧
      (0 < c ↔ (thetaStarA Ops.gelu Gelu.geluD dloss η ε β₁ β₂ 1 (fun _ => x) t ≠ 0 ∨
        (0 < β₁ ∧ ∃ q < t, thetaStarA Ops.gelu Gelu.geluD dloss η ε β₁ β₂ 1 (fun _ => x) q ≠ 0)))) ∧
    ∃ c ≥ 0, CvP (fun n => Limits.weightLaw n (d + 1))
      (fun n E => Ops.meanSquare n (fun i =>
        Ops.gelu (hid (trajA Ops.gelu Gelu.geluD dloss η ε β₁ β₂ 1 (fun _ => x) E (t + 1)).U x i)
          - Ops.gelu (hid (trajA Ops.gelu Gelu.geluD dloss η ε β₁ β₂ 1 (fun _ => x) E 0).U x i))) c ∧
      (0 < c ↔ ∃ q ≤ t, thetaStarA Ops.gelu Gelu.geluD dloss η ε β₁ β₂ 1 (fun _ => x) q ≠ 0) :=
  adam_feature_moves_of_rule tailAct_gelu Gelu.gelu_lipschitz Gelu.measurable_geluD hℓ hx hη hε hβ₁ hβ₁' hβ₂
    hβ₂' t (fun _ => True)
    (fun _ _ hF _ => hF.comp fun a b => by simpa only [Gelu.geluVjp_one] using Coefficients.gelu_sups.2.2 a b)
    (fun _ _ => trivial)

/-- ReLU (bounded loss derivative, learning rate below the no-atom threshold `a_(t+1) < 1` of
    `adamT_limit_twoSlope_le`; `lipSeq … < 1` is the ε-dominated regime, η ≲ ε / poly): the executed Adam run's
    hidden-feature movement at step `t+1` converges to `c ≥ 0`, positive exactly under the `thetaStarA` condition
    (batch 1, one repeated input, any `d`); the movement from initialisation after `t+1` steps converges to `c ≥ 0`,
    positive iff some `θ*_q ≠ 0`, `q ≤ t`. No bound uniform in `t`. -/
theorem relu_adam_feature_moves {dloss : ℕ → ℝ → ℝ} {M η ε β₁ β₂ : ℝ} {x : Fin d → ℝ}
    (hℓ : ∀ b, Continuous (dloss b)) (hM : ∀ b z, |dloss b z| ≤ M) (hx : x ≠ 0) (hη : 0 < η) (hε : 0 < ε)
    (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) (t : ℕ)
    (hlip : (TrainNoAtom.lipSeq (TrainNoAtom.wBound 1 0 M 1 fun _ => x) η β₁ β₂ ε (t + 1)).1 < 1) :
    (∃ c ≥ 0, CvP (fun n => Limits.weightLaw n (d + 1))
      (fun n E => Ops.meanSquare n (fun i =>
        Ops.relu (hid (trajA Ops.relu (Ops.reluVjp 1) dloss η ε β₁ β₂ 1 (fun _ => x) E (t + 1)).U x i)
          - Ops.relu (hid (trajA Ops.relu (Ops.reluVjp 1) dloss η ε β₁ β₂ 1 (fun _ => x) E t).U x i))) c ∧
      (0 < c ↔ (thetaStarA Ops.relu (Ops.reluVjp 1) dloss η ε β₁ β₂ 1 (fun _ => x) t ≠ 0 ∨
        (0 < β₁ ∧ ∃ q < t, thetaStarA Ops.relu (Ops.reluVjp 1) dloss η ε β₁ β₂ 1 (fun _ => x) q ≠ 0)))) ∧
    ∃ c ≥ 0, CvP (fun n => Limits.weightLaw n (d + 1))
      (fun n E => Ops.meanSquare n (fun i =>
        Ops.relu (hid (trajA Ops.relu (Ops.reluVjp 1) dloss η ε β₁ β₂ 1 (fun _ => x) E (t + 1)).U x i)
          - Ops.relu (hid (trajA Ops.relu (Ops.reluVjp 1) dloss η ε β₁ β₂ 1 (fun _ => x) E 0).U x i))) c ∧
      (0 < c ↔ ∃ q ≤ t, thetaStarA Ops.relu (Ops.reluVjp 1) dloss η ε β₁ β₂ 1 (fun _ => x) q ≠ 0) := by
  rw [relu_eq, reluVjp_eq]
  have hatom := (TrainNoAtom.adamT_limit_twoSlope_le 1 0 η ε β₁ β₂ M dloss 1 (fun _ => x) (t + 1) one_pos hℓ
    ((abs_nonneg _).trans (hM 0 0)) (fun p _ => TrainNoAtom.thetaStarA_bound hM p)
    (fun _ _ => hx) hβ₁ hβ₁' hβ₂ hβ₂' hε hlip).1
  exact adam_feature_moves_of_rule (relu_eq ▸ reluVjp_eq ▸ tailAct_relu) (TrainNoAtom.twoSlope_lipschitz 1 0)
    (TrainNoAtom.slope_measurable 1 0) hℓ hx hη hε hβ₁ hβ₁' hβ₂ hβ₂' t
    (fun F => stdPi (d + 1) {r | F (thetaStarA (TrainNoAtom.twoSlope 1 0) (TrainNoAtom.slope 1 0) dloss η ε β₁ β₂ 1
      fun _ => x) r = 0} = 0)
    (fun _ _ hF h => hF.jump (TrainNoAtom.slope_measurable 1 0) (TrainNoAtom.slope_bound 1 0) le_rfl
      (fun a b ha hb => by simp [TrainNoAtom.slope, ha, hb])
      (fun a b ha hb => by simp [TrainNoAtom.slope, not_lt.2 ha.le, not_lt.2 hb.le]) h)
    (fun s hs => hatom s 0 one_pos (by omega))

/-- SiLU: the executed Adam run's hidden features move when `ℓ'_0(0) ≠ 0`: the mean square of
    `φ(h^(t+1)(x)) − φ(h^0(x))` converges in probability to a positive constant, and with `β₁ > 0` so does that of
    `φ(h^(t+1)(x)) − φ(h^t(x))` (batch 1, one repeated input, any `d`; no bound uniform in `t`). -/
theorem silu_adam_feature_moves_pos {dloss : ℕ → ℝ → ℝ} {η ε β₁ β₂ : ℝ} {x : Fin d → ℝ}
    (hℓ : ∀ b, Continuous (dloss b)) (h0 : dloss 0 0 ≠ 0) (hx : x ≠ 0) (hη : 0 < η) (hε : 0 < ε)
    (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) (t : ℕ) :
    (∃ c > 0, CvP (fun n => Limits.weightLaw n (d + 1))
      (fun n E => Ops.meanSquare n (fun i =>
        Ops.silu (hid (trajA Ops.silu (Ops.siluVjp 1) dloss η ε β₁ β₂ 1 (fun _ => x) E (t + 1)).U x i)
          - Ops.silu (hid (trajA Ops.silu (Ops.siluVjp 1) dloss η ε β₁ β₂ 1 (fun _ => x) E 0).U x i))) c) ∧
    (0 < β₁ → ∃ c > 0, CvP (fun n => Limits.weightLaw n (d + 1))
      (fun n E => Ops.meanSquare n (fun i =>
        Ops.silu (hid (trajA Ops.silu (Ops.siluVjp 1) dloss η ε β₁ β₂ 1 (fun _ => x) E (t + 1)).U x i)
          - Ops.silu (hid (trajA Ops.silu (Ops.siluVjp 1) dloss η ε β₁ β₂ 1 (fun _ => x) E t).U x i))) c) :=
  moves_pos_of_iff (by rwa [thetaStarA_zero silu_lip])
    (silu_adam_feature_moves hℓ hx hη hε hβ₁ hβ₁' hβ₂ hβ₂' t)

/-- Exact GELU: the executed Adam run's hidden features move when `ℓ'_0(0) ≠ 0`: the mean square of
    `φ(h^(t+1)(x)) − φ(h^0(x))` converges in probability to a positive constant, and with `β₁ > 0` so does that of
    `φ(h^(t+1)(x)) − φ(h^t(x))` (batch 1, one repeated input, any `d`; no bound uniform in `t`). -/
theorem gelu_adam_feature_moves_pos {dloss : ℕ → ℝ → ℝ} {η ε β₁ β₂ : ℝ} {x : Fin d → ℝ}
    (hℓ : ∀ b, Continuous (dloss b)) (h0 : dloss 0 0 ≠ 0) (hx : x ≠ 0) (hη : 0 < η) (hε : 0 < ε)
    (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) (t : ℕ) :
    (∃ c > 0, CvP (fun n => Limits.weightLaw n (d + 1))
      (fun n E => Ops.meanSquare n (fun i =>
        Ops.gelu (hid (trajA Ops.gelu Gelu.geluD dloss η ε β₁ β₂ 1 (fun _ => x) E (t + 1)).U x i)
          - Ops.gelu (hid (trajA Ops.gelu Gelu.geluD dloss η ε β₁ β₂ 1 (fun _ => x) E 0).U x i))) c) ∧
    (0 < β₁ → ∃ c > 0, CvP (fun n => Limits.weightLaw n (d + 1))
      (fun n E => Ops.meanSquare n (fun i =>
        Ops.gelu (hid (trajA Ops.gelu Gelu.geluD dloss η ε β₁ β₂ 1 (fun _ => x) E (t + 1)).U x i)
          - Ops.gelu (hid (trajA Ops.gelu Gelu.geluD dloss η ε β₁ β₂ 1 (fun _ => x) E t).U x i))) c) :=
  moves_pos_of_iff (by rwa [thetaStarA_zero Gelu.gelu_lipschitz])
    (gelu_adam_feature_moves hℓ hx hη hε hβ₁ hβ₁' hβ₂ hβ₂' t)

/-- ReLU (bounded loss derivative, learning rate below the no-atom threshold of `relu_adam_feature_moves`, the
    ε-dominated regime η ≲ ε / poly): the
    executed Adam run's hidden features move when `ℓ'_0(0) ≠ 0`: the mean square of `φ(h^(t+1)(x)) − φ(h^0(x))`
    converges in probability to a positive constant, and with `β₁ > 0` so does that of `φ(h^(t+1)(x)) − φ(h^t(x))`
    (batch 1, one repeated input, any `d`; no bound uniform in `t`). -/
theorem relu_adam_feature_moves_pos {dloss : ℕ → ℝ → ℝ} {M η ε β₁ β₂ : ℝ} {x : Fin d → ℝ}
    (hℓ : ∀ b, Continuous (dloss b)) (hM : ∀ b z, |dloss b z| ≤ M) (h0 : dloss 0 0 ≠ 0) (hx : x ≠ 0)
    (hη : 0 < η) (hε : 0 < ε) (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) (t : ℕ)
    (hlip : (TrainNoAtom.lipSeq (TrainNoAtom.wBound 1 0 M 1 fun _ => x) η β₁ β₂ ε (t + 1)).1 < 1) :
    (∃ c > 0, CvP (fun n => Limits.weightLaw n (d + 1))
      (fun n E => Ops.meanSquare n (fun i =>
        Ops.relu (hid (trajA Ops.relu (Ops.reluVjp 1) dloss η ε β₁ β₂ 1 (fun _ => x) E (t + 1)).U x i)
          - Ops.relu (hid (trajA Ops.relu (Ops.reluVjp 1) dloss η ε β₁ β₂ 1 (fun _ => x) E 0).U x i))) c) ∧
    (0 < β₁ → ∃ c > 0, CvP (fun n => Limits.weightLaw n (d + 1))
      (fun n E => Ops.meanSquare n (fun i =>
        Ops.relu (hid (trajA Ops.relu (Ops.reluVjp 1) dloss η ε β₁ β₂ 1 (fun _ => x) E (t + 1)).U x i)
          - Ops.relu (hid (trajA Ops.relu (Ops.reluVjp 1) dloss η ε β₁ β₂ 1 (fun _ => x) E t).U x i))) c) :=
  moves_pos_of_iff (by rwa [thetaStarA_zero (relu_eq ▸ TrainNoAtom.twoSlope_lipschitz 1 0)])
    (relu_adam_feature_moves hℓ hM hx hη hε hβ₁ hβ₁' hβ₂ hβ₂' t hlip)

/-- tanh is 1-Lipschitz. -/
private lemma tanh_lip : ∀ a b : ℝ, |Ops.tanhAct a - Ops.tanhAct b| ≤ 1 * |a - b| :=
  abs_sub_le_of_deriv Coefficients.tanh_sups.1 Coefficients.tanh_sups.2.1

/-- sigmoid is 1/4-Lipschitz. -/
private lemma sigmoid_lip : ∀ a b : ℝ, |Ops.sigmoid a - Ops.sigmoid b| ≤ 1 / 4 * |a - b| :=
  abs_sub_le_of_deriv Coefficients.sigmoid_sups.1 Coefficients.sigmoid_sups.2.1

/-- tanh: the executed Adam run's hidden-feature movement at step `t+1` converges to `c ≥ 0`, positive exactly under
    the `thetaStarA` condition (batch 1, one repeated input, any `d`, 0 ≤ β₂ < 1); the movement from
    initialisation after `t+1` steps converges to `c ≥ 0`, positive iff some `θ*_q ≠ 0`, `q ≤ t`. No bound uniform
    in `t`. -/
theorem tanh_adam_feature_moves {dloss : ℕ → ℝ → ℝ} {η ε β₁ β₂ : ℝ} {x : Fin d → ℝ}
    (hℓ : ∀ b, Continuous (dloss b)) (hx : x ≠ 0) (hη : 0 < η) (hε : 0 < ε) (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1)
    (hβ₂ : 0 ≤ β₂) (hβ₂' : β₂ < 1) (t : ℕ) :
    (∃ c ≥ 0, CvP (fun n => Limits.weightLaw n (d + 1))
      (fun n E => Ops.meanSquare n (fun i =>
        Ops.tanhAct (hid (trajA Ops.tanhAct (Ops.tanhVjp 1) dloss η ε β₁ β₂ 1 (fun _ => x) E (t + 1)).U x i)
          - Ops.tanhAct (hid (trajA Ops.tanhAct (Ops.tanhVjp 1) dloss η ε β₁ β₂ 1 (fun _ => x) E t).U x i))) c ∧
      (0 < c ↔ (thetaStarA Ops.tanhAct (Ops.tanhVjp 1) dloss η ε β₁ β₂ 1 (fun _ => x) t ≠ 0 ∨
        (0 < β₁ ∧ ∃ q < t, thetaStarA Ops.tanhAct (Ops.tanhVjp 1) dloss η ε β₁ β₂ 1 (fun _ => x) q ≠ 0)))) ∧
    ∃ c ≥ 0, CvP (fun n => Limits.weightLaw n (d + 1))
      (fun n E => Ops.meanSquare n (fun i =>
        Ops.tanhAct (hid (trajA Ops.tanhAct (Ops.tanhVjp 1) dloss η ε β₁ β₂ 1 (fun _ => x) E (t + 1)).U x i)
          - Ops.tanhAct (hid (trajA Ops.tanhAct (Ops.tanhVjp 1) dloss η ε β₁ β₂ 1 (fun _ => x) E 0).U x i))) c ∧
      (0 < c ↔ ∃ q ≤ t, thetaStarA Ops.tanhAct (Ops.tanhVjp 1) dloss η ε β₁ β₂ 1 (fun _ => x) q ≠ 0) := by
  have hm : Measurable fun z : ℝ => Ops.tanhVjp 1 z := by simp only [Ops.tanhVjp_real]; fun_prop
  exact adam_feature_moves_of_rule_exp slowTail_tanh expTail_tanh two_ne_zero tanh_lip hm hℓ hx hη hε hβ₁ hβ₁' hβ₂
    hβ₂' t
    (fun _ => True) (fun _ _ hF _ => hF.comp Coefficients.tanh_sups.2.2) (fun _ _ => trivial)

/-- sigmoid: the executed Adam run's hidden-feature movement at step `t+1` converges to `c ≥ 0`, positive exactly
    under the `thetaStarA` condition (batch 1, one repeated input, any `d`, 0 ≤ β₂ < 1); the movement from
    initialisation after `t+1` steps converges to `c ≥ 0`, positive iff some `θ*_q ≠ 0`, `q ≤ t`. No bound uniform
    in `t`. -/
theorem sigmoid_adam_feature_moves {dloss : ℕ → ℝ → ℝ} {η ε β₁ β₂ : ℝ} {x : Fin d → ℝ}
    (hℓ : ∀ b, Continuous (dloss b)) (hx : x ≠ 0) (hη : 0 < η) (hε : 0 < ε) (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1)
    (hβ₂ : 0 ≤ β₂) (hβ₂' : β₂ < 1) (t : ℕ) :
    (∃ c ≥ 0, CvP (fun n => Limits.weightLaw n (d + 1))
      (fun n E => Ops.meanSquare n (fun i =>
        Ops.sigmoid (hid (trajA Ops.sigmoid (Ops.sigmoidVjp 1) dloss η ε β₁ β₂ 1 (fun _ => x) E (t + 1)).U x i)
          - Ops.sigmoid (hid (trajA Ops.sigmoid (Ops.sigmoidVjp 1) dloss η ε β₁ β₂ 1 (fun _ => x) E t).U x i))) c ∧
      (0 < c ↔ (thetaStarA Ops.sigmoid (Ops.sigmoidVjp 1) dloss η ε β₁ β₂ 1 (fun _ => x) t ≠ 0 ∨
        (0 < β₁ ∧ ∃ q < t, thetaStarA Ops.sigmoid (Ops.sigmoidVjp 1) dloss η ε β₁ β₂ 1 (fun _ => x) q ≠ 0)))) ∧
    ∃ c ≥ 0, CvP (fun n => Limits.weightLaw n (d + 1))
      (fun n E => Ops.meanSquare n (fun i =>
        Ops.sigmoid (hid (trajA Ops.sigmoid (Ops.sigmoidVjp 1) dloss η ε β₁ β₂ 1 (fun _ => x) E (t + 1)).U x i)
          - Ops.sigmoid (hid (trajA Ops.sigmoid (Ops.sigmoidVjp 1) dloss η ε β₁ β₂ 1 (fun _ => x) E 0).U x i))) c ∧
      (0 < c ↔ ∃ q ≤ t, thetaStarA Ops.sigmoid (Ops.sigmoidVjp 1) dloss η ε β₁ β₂ 1 (fun _ => x) q ≠ 0) := by
  have hm : Measurable fun z : ℝ => Ops.sigmoidVjp 1 z := by simp only [Ops.sigmoidVjp_real]; fun_prop
  exact adam_feature_moves_of_rule_exp slowTail_sigmoid expTail_sigmoid one_ne_zero sigmoid_lip hm hℓ hx hη hε hβ₁
    hβ₁' hβ₂ hβ₂' t
    (fun _ => True) (fun _ _ hF _ => hF.comp Coefficients.sigmoid_sups.2.2) (fun _ _ => trivial)

/-- tanh: the executed Adam run's hidden features move when `ℓ'_0(0) ≠ 0`: the mean square of
    `φ(h^(t+1)(x)) − φ(h^0(x))` converges in probability to a positive constant, and with `β₁ > 0` so does that of
    `φ(h^(t+1)(x)) − φ(h^t(x))` (batch 1, one repeated input, any `d`, 0 ≤ β₂ < 1; no bound uniform in `t`). -/
theorem tanh_adam_feature_moves_pos {dloss : ℕ → ℝ → ℝ} {η ε β₁ β₂ : ℝ} {x : Fin d → ℝ}
    (hℓ : ∀ b, Continuous (dloss b)) (h0 : dloss 0 0 ≠ 0) (hx : x ≠ 0) (hη : 0 < η) (hε : 0 < ε)
    (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (hβ₂ : 0 ≤ β₂) (hβ₂' : β₂ < 1) (t : ℕ) :
    (∃ c > 0, CvP (fun n => Limits.weightLaw n (d + 1))
      (fun n E => Ops.meanSquare n (fun i =>
        Ops.tanhAct (hid (trajA Ops.tanhAct (Ops.tanhVjp 1) dloss η ε β₁ β₂ 1 (fun _ => x) E (t + 1)).U x i)
          - Ops.tanhAct (hid (trajA Ops.tanhAct (Ops.tanhVjp 1) dloss η ε β₁ β₂ 1 (fun _ => x) E 0).U x i))) c) ∧
    (0 < β₁ → ∃ c > 0, CvP (fun n => Limits.weightLaw n (d + 1))
      (fun n E => Ops.meanSquare n (fun i =>
        Ops.tanhAct (hid (trajA Ops.tanhAct (Ops.tanhVjp 1) dloss η ε β₁ β₂ 1 (fun _ => x) E (t + 1)).U x i)
          - Ops.tanhAct (hid (trajA Ops.tanhAct (Ops.tanhVjp 1) dloss η ε β₁ β₂ 1 (fun _ => x) E t).U x i))) c) :=
  moves_pos_of_iff (by rwa [thetaStarA_zero tanh_lip])
    (tanh_adam_feature_moves hℓ hx hη hε hβ₁ hβ₁' hβ₂ hβ₂' t)

/-- sigmoid: the executed Adam run's hidden features move when `ℓ'_0(0) ≠ 0`: the mean square of
    `φ(h^(t+1)(x)) − φ(h^0(x))` converges in probability to a positive constant, and with `β₁ > 0` so does that of
    `φ(h^(t+1)(x)) − φ(h^t(x))` (batch 1, one repeated input, any `d`, 0 ≤ β₂ < 1; no bound uniform in `t`). -/
theorem sigmoid_adam_feature_moves_pos {dloss : ℕ → ℝ → ℝ} {η ε β₁ β₂ : ℝ} {x : Fin d → ℝ}
    (hℓ : ∀ b, Continuous (dloss b)) (h0 : dloss 0 0 ≠ 0) (hx : x ≠ 0) (hη : 0 < η) (hε : 0 < ε)
    (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (hβ₂ : 0 ≤ β₂) (hβ₂' : β₂ < 1) (t : ℕ) :
    (∃ c > 0, CvP (fun n => Limits.weightLaw n (d + 1))
      (fun n E => Ops.meanSquare n (fun i =>
        Ops.sigmoid (hid (trajA Ops.sigmoid (Ops.sigmoidVjp 1) dloss η ε β₁ β₂ 1 (fun _ => x) E (t + 1)).U x i)
          - Ops.sigmoid (hid (trajA Ops.sigmoid (Ops.sigmoidVjp 1) dloss η ε β₁ β₂ 1 (fun _ => x) E 0).U x i))) c) ∧
    (0 < β₁ → ∃ c > 0, CvP (fun n => Limits.weightLaw n (d + 1))
      (fun n E => Ops.meanSquare n (fun i =>
        Ops.sigmoid (hid (trajA Ops.sigmoid (Ops.sigmoidVjp 1) dloss η ε β₁ β₂ 1 (fun _ => x) E (t + 1)).U x i)
          - Ops.sigmoid (hid (trajA Ops.sigmoid (Ops.sigmoidVjp 1) dloss η ε β₁ β₂ 1 (fun _ => x) E t).U x i))) c) :=
  moves_pos_of_iff (by rwa [thetaStarA_zero sigmoid_lip])
    (sigmoid_adam_feature_moves hℓ hx hη hε hβ₁ hβ₁' hβ₂ hβ₂' t)

end TensorEngine.Programs.Training
