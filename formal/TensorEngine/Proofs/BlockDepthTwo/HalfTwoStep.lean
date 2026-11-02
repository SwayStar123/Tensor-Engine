/- Two genuine SGD steps at alpha = 1/2, controlled by the initialization interval event. -/
import TensorEngine.Proofs.BlockDepthTwo.HalfNetwork
import TensorEngine.Proofs.BlockDepthTwo.TwoStep

open Finset MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.BlockDepthTwo

open Programs Programs.ResNet
open DepthRay (E)

variable {n L : ℕ}

/-- Perturbation size with the square-root depth denominator removed. -/
def halfUpdateSize (c0 η H R M K : ℝ) : ℝ := |η| * c0 * H * R * (M * K) ^ 2

/-- Every interval after one step is bounded by this depth-independent constant. -/
def halfNextGain (c0 η H R M K : ℝ) : ℝ :=
  let J := halfUpdateSize c0 η H R M K
  M * Real.exp (M * (2 * c0 * R * J + c0 * J ^ 2))

/-- A coarse block-product remainder constant, requiring no fresh independence after training. -/
def halfCoarseConstant (c0 η H R M K : ℝ) : ℝ :=
  let J := halfUpdateSize c0 η H R M K
  K ^ 2 * M ^ 2 * Real.exp (M * (4 * c0 * R * J + c0 * J ^ 2)) * c0 * J ^ 2

lemma half_perturbation_budget {c0 R J b : ℝ} (hL : 0 < L)
    (hc0 : 0 ≤ c0) :
    (b * |c0 / Real.sqrt L| * R * (J / Real.sqrt L) +
      |c0 / Real.sqrt L| * (J / Real.sqrt L) ^ 2) * L
      ≤ b * c0 * R * J + c0 * J ^ 2 := by
  let s := Real.sqrt (L : ℝ)
  have hs : 0 < s := Real.sqrt_pos.mpr (Nat.cast_pos.mpr hL)
  have hs1 : 1 ≤ s := Real.one_le_sqrt.mpr (by exact_mod_cast hL)
  have hs2 : s ^ 2 = (L : ℝ) := Real.sq_sqrt (Nat.cast_nonneg _)
  change (b * |c0 / s| * R * (J / s) + |c0 / s| * (J / s) ^ 2) * L ≤ _
  rw [abs_of_nonneg (div_nonneg hc0 hs.le)]
  have he : (b * (c0 / s) * R * (J / s) + (c0 / s) * (J / s) ^ 2) * L =
      b * c0 * R * J + c0 * J ^ 2 / s := by
    rw [← hs2]
    field_simp
  rw [he]
  exact add_le_add_right (div_le_self (by positivity : 0 ≤ c0 * J ^ 2) hs1) _

lemma half_cross_budget {c0 J : ℝ} (hL : 0 < L) (hc0 : 0 ≤ c0) :
    (|c0 / Real.sqrt L| * (J / Real.sqrt L) ^ 2) * L = c0 * J ^ 2 / Real.sqrt L := by
  have hs : 0 < Real.sqrt (L : ℝ) := Real.sqrt_pos.mpr (Nat.cast_pos.mpr hL)
  rw [abs_of_nonneg (div_nonneg hc0 hs.le)]
  have hs2 := Real.sq_sqrt (Nat.cast_nonneg L)
  field_simp
  rw [hs2]
  ring

lemma updated_blockOp_eq (c a χ : ℝ) (A B : Mat n) (x d : Vec n) :
    1 + c • (matOp (fun i j => B i j + deltaB a χ A x d i j) *
      matOp (fun i j => A i j + deltaA a χ B x d i j)) =
      1 + c • (matOp B * matOp A) + (firstOp c a χ A B x d + crossOp c a χ A B x d) := by
  apply ContinuousLinearMap.ext
  intro y
  have hb := blockOp_toLp c (fun i j => A i j + deltaA a χ B x d i j)
    (fun i j => B i j + deltaB a χ A x d i j) (WithLp.ofLp y)
  rw [block_eq] at hb
  exact hb.trans (trainedOp_toLp c a χ A B x d (WithLp.ofLp y)).symm

/-- Updated matrix intervals follow from a bound on the actual two rank-one updates. -/
lemma updated_interval_bounds {c a χ R M U : ℝ} (hR : 0 ≤ R) (hM : 0 ≤ M) (hU : 0 ≤ U)
    (A B A' B' : ℕ → Mat n) (x d : ℕ → Vec n)
    (hA : ∀ l < L, Stab.OpNormLe (A l) R) (hB : ∀ l < L, Stab.OpNormLe (B l) R)
    (hda : ∀ l < L, Stab.OpNormLe (deltaA a χ (B l) (x l) (d l)) U)
    (hdb : ∀ l < L, Stab.OpNormLe (deltaB a χ (A l) (x l) (d l)) U)
    (hupdate : ∀ l < L,
      A' l = (fun i j => A l i j + deltaA a χ (B l) (x l) (d l) i j) ∧
      B' l = (fun i j => B l i j + deltaB a χ (A l) (x l) (d l) i j))
    (hphi : ∀ m ≤ L, ∀ j ≤ m,
      ‖HDepth.phi (fun l => 1 + c • (matOp (B l) * matOp (A l))) m j‖ ≤ M) :
    ∀ m ≤ L, ∀ j ≤ m,
      ‖HDepth.phi (fun l => 1 + c • (matOp (B' l) * matOp (A' l))) m j‖
        ≤ M * Real.exp (M * ((2 * |c| * R * U + |c| * U ^ 2) * L)) := by
  let F := fun l => (1 : E n →L[ℝ] E n) + c • (matOp (B l) * matOp (A l))
  let T := fun l => firstOp c a χ (A l) (B l) (x l) (d l)
  let Q := fun l => crossOp c a χ (A l) (B l) (x l) (d l)
  have hT : ∀ l < L, ‖T l‖ ≤ 2 * |c| * R * U := fun l hl =>
    firstOp_norm_le hR hU (hA l hl) (hB l hl) (hda l hl) (hdb l hl)
  have hQ : ∀ l < L, ‖Q l‖ ≤ |c| * U ^ 2 := fun l hl =>
    crossOp_norm_coarse hU (hda l hl) (hdb l hl)
  have hp := norm_phi_perturbation F (fun l => T l + Q l)
    (fun _ => 2 * |c| * R * U + |c| * U ^ 2) L hM (fun _ => by positivity) hphi
    (fun l hl => (norm_add_le _ _).trans (add_le_add (hT l hl) (hQ l hl)))
  intro m hm j hj
  rw [DepthRay.phi_congr (B := fun l => F l + (T l + Q l)) j m (fun l hl => by
    rw [(hupdate l (by omega)).1, (hupdate l (by omega)).2]
    exact updated_blockOp_eq c a χ (A l) (B l) (x l) (d l))]
  simpa only [sum_const, card_range, nsmul_eq_mul, mul_comm (L : ℝ)] using hp m hm j hj

/-- A full-output coarse gap bound on any interval-controlled base network. -/
lemma trained_tangent_coarse_interval {c a χ R M U K : ℝ}
    (hn : 0 < n) (hR : 0 ≤ R) (hM : 0 ≤ M) (hU : 0 ≤ U) (hK : 0 ≤ K)
    (A B : ℕ → Mat n) (u v : Vec n) (hu : nrm u ≤ K) (hv : nrm v ≤ K)
    (hA : ∀ l < L, Stab.OpNormLe (A l) R) (hB : ∀ l < L, Stab.OpNormLe (B l) R)
    (hda : ∀ l < L, Stab.OpNormLe
      (deltaA a χ (B l) (netX c A B u l) (downstream c L A B v l)) U)
    (hdb : ∀ l < L, Stab.OpNormLe
      (deltaB a χ (A l) (netX c A B u l) (downstream c L A B v l)) U)
    (hphi : ∀ m ≤ L, ∀ j ≤ m,
      ‖HDepth.phi (fun l => 1 + c • (matOp (B l) * matOp (A l))) m j‖ ≤ M) :
    |dot v (trained c a χ L A B u v L) - dot v (tangent c a χ L A B u v L)|
      ≤ K ^ 2 * M ^ 2 * Real.exp (M * ((4 * |c| * R * U + |c| * U ^ 2) * L)) *
        ((|c| * U ^ 2) * L) := by
  let x := netX c A B u
  let d := downstream c L A B v
  let F := fun l => (1 : E n →L[ℝ] E n) + c • (matOp (B l) * matOp (A l))
  let T := fun l => firstOp c a χ (A l) (B l) (x l) (d l)
  let Q := fun l => crossOp c a χ (A l) (B l) (x l) (d l)
  have hT : ∀ l < L, ‖T l‖ ≤ 2 * |c| * R * U := fun l hl =>
    firstOp_norm_le hR hU (hA l hl) (hB l hl) (hda l hl) (hdb l hl)
  have hQ : ∀ l < L, ‖Q l‖ ≤ |c| * U ^ 2 := fun l hl =>
    crossOp_norm_coarse hU (hda l hl) (hdb l hl)
  have hop := norm_phi_add_remainder F T Q (fun _ => 2 * |c| * R * U) (fun _ => |c| * U ^ 2)
    L hM (fun _ => by positivity) (fun _ => by positivity) hphi hT hQ
  have hleft := phi_toLp_stack c (fun l => F l + (T l + Q l))
    (fun l => trainedBranch a χ (A l) (B l) (x l) (d l))
    (fun l y => trainedOp_toLp c a χ (A l) (B l) (x l) (d l) y) u L
  have hright := phi_toLp_stack c (fun l => F l + T l)
    (fun l => tangentBranch a χ (A l) (B l) (x l) (d l))
    (fun l y => tangentOp_toLp c a χ (A l) (B l) (x l) (d l) y) u L
  have hnorm := nrm_op_apply_le hn
    (HDepth.phi (fun l => F l + (T l + Q l)) L 0 - HDepth.phi (fun l => F l + T l) L 0) u
    (fun i => trained c a χ L A B u v L i - tangent c a χ L A B u v L i)
    (by rw [sub_apply, hleft, hright]; rfl)
  rw [dot_sub_right]
  have hout := (abs_avg_le v _).trans (mul_le_mul_of_nonneg_left
    (hnorm.trans (mul_le_mul_of_nonneg_right hop (nrm_nonneg u))) (nrm_nonneg v))
  simp only [sum_const, card_range, nsmul_eq_mul] at hout
  have he : 2 * ((L : ℝ) * (2 * |c| * R * U)) + L * (|c| * U ^ 2) =
      (4 * |c| * R * U + |c| * U ^ 2) * L := by ring
  rw [he] at hout
  refine hout.trans ?_
  calc nrm v * (M ^ 2 * Real.exp _ * ((L : ℝ) * (|c| * U ^ 2)) * nrm u)
      ≤ K * (M ^ 2 * Real.exp _ * ((L : ℝ) * (|c| * U ^ 2)) * K) := by
        gcongr
        have := nrm_nonneg u
        positivity
    _ = _ := by ring

/-- Both rank-one updates inherit their depth scale from the actual forward and backward signals. -/
lemma half_delta_bounds {c0 η χ H R M K : ℝ}
    (hn : 0 < n) (hL : 0 < L) (hc0 : 0 ≤ c0) (hR : 0 ≤ R) (hM : 0 ≤ M)
    (hK : 0 ≤ K) (_hH : 0 ≤ H) (hχ : |χ| ≤ H)
    (A B : ℕ → Mat n) (u v : Vec n) (hu : nrm u ≤ K) (hv : nrm v ≤ K)
    (hA : ∀ l < L, Stab.OpNormLe (A l) R) (hB : ∀ l < L, Stab.OpNormLe (B l) R)
    (hphi : ∀ m ≤ L, ∀ j ≤ m,
      ‖HDepth.phi (fun l => 1 + (c0 / Real.sqrt L) • (matOp (B l) * matOp (A l))) m j‖ ≤ M) :
    let c := c0 / Real.sqrt L
    let U := halfUpdateSize c0 η H R M K / Real.sqrt L
    (∀ l < L, Stab.OpNormLe (deltaA (η * c) χ (B l) (netX c A B u l) (downstream c L A B v l)) U) ∧
    (∀ l < L, Stab.OpNormLe (deltaB (η * c) χ (A l) (netX c A B u l) (downstream c L A B v l)) U) := by
  dsimp only
  have hs : 0 < Real.sqrt (L : ℝ) := Real.sqrt_pos.mpr (Nat.cast_pos.mpr hL)
  have hsignals := interval_signal_bounds hn hM A B u v hu hv hphi
  have hscale : |η * (c0 / Real.sqrt L) * χ| * R * (M * K) ^ 2 ≤
      halfUpdateSize c0 η H R M K / Real.sqrt L := by
    rw [abs_mul, abs_mul, abs_of_nonneg (div_nonneg hc0 hs.le)]
    calc |η| * (c0 / Real.sqrt L) * |χ| * R * (M * K) ^ 2
        ≤ |η| * (c0 / Real.sqrt L) * H * R * (M * K) ^ 2 := by gcongr
      _ = _ := by unfold halfUpdateSize; ring
  constructor
  · intro l hl
    exact DepthRay.opNormLe_mono
      (opNorm_deltaA hn hR (mul_nonneg hM hK) (hB l hl) (hsignals.1 l (by omega)) (hsignals.2 l hl))
      (by positivity) hscale
  · intro l hl
    exact DepthRay.opNormLe_mono
      (opNorm_deltaB hn hR (mul_nonneg hM hK) (hA l hl) (hsignals.1 l (by omega)) (hsignals.2 l hl))
      (by positivity) hscale

/-- Coarse alpha-half gap for an interval-controlled network, including one already trained. -/
theorem half_coarse_gap {c0 η χ H R M K : ℝ}
    (hn : 0 < n) (hL : 0 < L) (hc0 : 0 ≤ c0) (hR : 0 ≤ R) (hM : 0 ≤ M)
    (hK : 0 ≤ K) (hH : 0 ≤ H) (hχ : |χ| ≤ H)
    (A B : ℕ → Mat n) (u v : Vec n) (hu : nrm u ≤ K) (hv : nrm v ≤ K)
    (hA : ∀ l < L, Stab.OpNormLe (A l) R) (hB : ∀ l < L, Stab.OpNormLe (B l) R)
    (hphi : ∀ m ≤ L, ∀ j ≤ m,
      ‖HDepth.phi (fun l => 1 + (c0 / Real.sqrt L) • (matOp (B l) * matOp (A l))) m j‖ ≤ M) :
    let c := c0 / Real.sqrt L
    |dot v (trained c (η * c) χ L A B u v L) - dot v (tangent c (η * c) χ L A B u v L)|
      ≤ halfCoarseConstant c0 η H R M K / Real.sqrt L := by
  dsimp only
  let J := halfUpdateSize c0 η H R M K
  have hJ : 0 ≤ J := by unfold J halfUpdateSize; positivity
  have hd := half_delta_bounds (η := η) hn hL hc0 hR hM hK hH hχ A B u v hu hv hA hB hphi
  have hg := trained_tangent_coarse_interval hn hR hM
    (div_nonneg hJ (Real.sqrt_nonneg _)) hK A B u v hu hv hA hB hd.1 hd.2 hphi
  rw [half_cross_budget hL hc0] at hg
  refine hg.trans ?_
  have he := half_perturbation_budget (R := R) (J := J) (b := 4) hL hc0
  calc K ^ 2 * M ^ 2 * Real.exp (M * ((4 * |c0 / Real.sqrt L| * R * (J / Real.sqrt L) +
        |c0 / Real.sqrt L| * (J / Real.sqrt L) ^ 2) * L)) * (c0 * J ^ 2 / Real.sqrt L)
      ≤ K ^ 2 * M ^ 2 * Real.exp (M * (4 * c0 * R * J + c0 * J ^ 2)) *
        (c0 * J ^ 2 / Real.sqrt L) := by gcongr
    _ = _ := by unfold halfCoarseConstant; dsimp only [J]; ring

/-- One executed SGD step preserves matrix and all-interval bounds, derived solely from initialization. -/
theorem first_half_sgd_bounds {c0 η H R M K : ℝ}
    (hn : 0 < n) (hL : 0 < L) (hc0 : 0 ≤ c0) (hR : 0 ≤ R) (hM : 0 ≤ M)
    (hK : 0 ≤ K) (hH : 0 ≤ H)
    (ℓ : ℝ → ℝ) (hℓ : Differentiable ℝ ℓ) (hderiv : ∀ f, |deriv ℓ f| ≤ H)
    (A B : ℕ → Mat n) (u v : Vec n) (hu : nrm u ≤ K) (hv : nrm v ≤ K)
    (hA : ∀ l < L, Stab.OpNormLe (A l) R) (hB : ∀ l < L, Stab.OpNormLe (B l) R)
    (hphi : ∀ m ≤ L, ∀ j ≤ m,
      ‖HDepth.phi (fun l => 1 + (c0 / Real.sqrt L) • (matOp (B l) * matOp (A l))) m j‖ ≤ M) :
    let c := c0 / Real.sqrt L
    let A₁ := sgdMatricesA c η L ℓ A B u v
    let B₁ := sgdMatricesB c η L ℓ A B u v
    let R₁ := R + halfUpdateSize c0 η H R M K
    (∀ l < L, Stab.OpNormLe (A₁ l) R₁) ∧
    (∀ l < L, Stab.OpNormLe (B₁ l) R₁) ∧
    (∀ m ≤ L, ∀ j ≤ m, ‖HDepth.phi (fun l => 1 + c • (matOp (B₁ l) * matOp (A₁ l))) m j‖
      ≤ halfNextGain c0 η H R M K) := by
  dsimp only
  let c := c0 / Real.sqrt L
  let J := halfUpdateSize c0 η H R M K
  let χ := deriv ℓ (netOut c L A B u v)
  have hJ : 0 ≤ J := by unfold J halfUpdateSize; positivity
  have hU : 0 ≤ J / Real.sqrt L := div_nonneg hJ (Real.sqrt_nonneg _)
  have hs1 : 1 ≤ Real.sqrt (L : ℝ) := Real.one_le_sqrt.mpr (by exact_mod_cast hL)
  have hUJ : J / Real.sqrt L ≤ J := div_le_self hJ hs1
  have hd := half_delta_bounds (η := η) hn hL hc0 hR hM hK hH (hderiv (netOut c L A B u v))
    A B u v hu hv hA hB hphi
  have hupdate : ∀ l < L,
      sgdMatricesA c η L ℓ A B u v l = (fun i j => A l i j + deltaA (η * c) χ (B l)
        (netX c A B u l) (downstream c L A B v l) i j) ∧
      sgdMatricesB c η L ℓ A B u v l = (fun i j => B l i j + deltaB (η * c) χ (A l)
        (netX c A B u l) (downstream c L A B v l) i j) := by
    intro l hl
    exact ⟨sgdMatricesA_eq_updated c η L ℓ A B u v (hℓ _) hl,
      sgdMatricesB_eq_updated c η L ℓ A B u v (hℓ _) hl⟩
  refine ⟨?_, ?_, ?_⟩
  · intro l hl
    rw [(hupdate l hl).1]
    exact DepthRay.opNormLe_mono (DepthRay.opNormLe_add hn (hA l hl) (hd.1 l hl) hR hU)
      (add_nonneg hR hU) (add_le_add_right hUJ R)
  · intro l hl
    rw [(hupdate l hl).2]
    exact DepthRay.opNormLe_mono (DepthRay.opNormLe_add hn (hB l hl) (hd.2 l hl) hR hU)
      (add_nonneg hR hU) (add_le_add_right hUJ R)
  · have hp := updated_interval_bounds hR hM hU A B
      (sgdMatricesA c η L ℓ A B u v) (sgdMatricesB c η L ℓ A B u v)
      (netX c A B u) (downstream c L A B v) hA hB hd.1 hd.2 hupdate hphi
    intro m hm j hj
    refine (hp m hm j hj).trans ?_
    unfold halfNextGain
    dsimp only
    have he := half_perturbation_budget (R := R) (J := J) (b := 2) hL hc0
    change M * Real.exp (M * ((2 * |c0 / Real.sqrt L| * R * (J / Real.sqrt L) +
      |c0 / Real.sqrt L| * (J / Real.sqrt L) ^ 2) * L)) ≤
      M * Real.exp (M * (2 * c0 * R * J + c0 * J ^ 2))
    gcongr

/-- The second-step constant depends only on the initial bounds and the loss's derivative bound. -/
def halfSecondConstant (c0 η H R M K : ℝ) : ℝ :=
  halfCoarseConstant c0 η H (R + halfUpdateSize c0 η H R M K) (halfNextGain c0 η H R M K) K

/-- The second exact SGD network versus its blockwise linearization at the executed first step. -/
def halfSecondGap (c0 η : ℝ) (ℓ : ℝ → ℝ) (u v : Vec n) (W : Idx (2 * L) n → ℝ) : ℝ :=
  |dot v (secondSGD (c0 / Real.sqrt L) η L ℓ (gaussA W) (gaussB W) u v) -
    dot v (secondTangent (c0 / Real.sqrt L) η L ℓ (gaussA W) (gaussB W) u v)|

/-- A finite second-step full-output bound; no hypothesis is placed on posttraining matrices or signals. -/
theorem half_secondSGD_gap_on_event {c0 η H R M K : ℝ}
    (hn : 0 < n) (hL : 0 < L) (hc0 : 0 ≤ c0) (hR : 0 ≤ R) (hM : 0 ≤ M)
    (hK : 0 ≤ K) (hH : 0 ≤ H)
    (ℓ : ℝ → ℝ) (hℓ : Differentiable ℝ ℓ) (hderiv : ∀ f, |deriv ℓ f| ≤ H)
    (A B : ℕ → Mat n) (u v : Vec n) (hu : nrm u ≤ K) (hv : nrm v ≤ K)
    (hA : ∀ l < L, Stab.OpNormLe (A l) R) (hB : ∀ l < L, Stab.OpNormLe (B l) R)
    (hphi : ∀ m ≤ L, ∀ j ≤ m,
      ‖HDepth.phi (fun l => 1 + (c0 / Real.sqrt L) • (matOp (B l) * matOp (A l))) m j‖ ≤ M) :
    |dot v (secondSGD (c0 / Real.sqrt L) η L ℓ A B u v) -
      dot v (secondTangent (c0 / Real.sqrt L) η L ℓ A B u v)|
      ≤ halfSecondConstant c0 η H R M K / Real.sqrt L := by
  let c := c0 / Real.sqrt L
  let A₁ := sgdMatricesA c η L ℓ A B u v
  let B₁ := sgdMatricesB c η L ℓ A B u v
  have hR1 : 0 ≤ R + halfUpdateSize c0 η H R M K := by unfold halfUpdateSize; positivity
  have hM1 : 0 ≤ halfNextGain c0 η H R M K := by unfold halfNextGain; positivity
  have hfirst := first_half_sgd_bounds (η := η) hn hL hc0 hR hM hK hH
    ℓ hℓ hderiv A B u v hu hv hA hB hphi
  rw [secondSGD_eq_trained _ _ _ _ _ _ _ _ (hℓ _)]
  exact half_coarse_gap hn hL hc0 hR1 hM1 hK hH
    (hderiv (netOut c L A₁ B₁ u v)) A₁ B₁ u v hu hv hfirst.1 hfirst.2.1 hfirst.2.2

/-- Outside the original Gaussian initialization tails, the executed second-step gap is O(L⁻¹ᐟ²). -/
theorem half_secondSGD_probability_le {c0 η H K anet t s : ℝ}
    (hn : 0 < n) (hL : 0 < L) (hc0 : 0 < c0) (hK : 0 ≤ K) (hH : 0 ≤ H)
    (hnet : 0 < anet) (hnet2 : 2 * anet < 1) (ht : 0 < t) (hs : 0 ≤ s)
    (ℓ : ℝ → ℝ) (hℓ : Differentiable ℝ ℓ) (hderiv : ∀ f, |deriv ℓ f| ≤ H)
    (u v : Vec n) (hu : nrm u ≤ K) (hv : nrm v ≤ K) :
    let R := t / (1 - 2 * anet)
    let M := intervalGain c0 R s
    matsLaw (2 * L) n {W | halfSecondConstant c0 η H R M K / Real.sqrt L < halfSecondGap c0 η ℓ u v W}
      ≤ ENNReal.ofReal (2 * (L : ℝ) * ((1 + 2 / anet) ^ 2 * Real.exp (-(t ^ 2 / 2))) ^ n)
        + ENNReal.ofReal (intervalTail c0 R s L n) := by
  dsimp only
  let R := t / (1 - 2 * anet)
  let M := intervalGain c0 R s
  have hR : 0 ≤ R := le_of_lt (div_pos ht (by linarith))
  have hM : 0 ≤ M := by unfold M intervalGain; positivity
  have hsub : {W : Idx (2 * L) n → ℝ | halfSecondConstant c0 η H R M K / Real.sqrt L < halfSecondGap c0 η ℓ u v W} ⊆
      {W | (¬ ∀ k, Stab.OpNormLe (fun i j => DepthRay.wOf W k i j / Real.sqrt n) R) ∨
        W ∈ intervalBad (initBlockOp (c0 / Real.sqrt L)) M L} := by
    intro W hgap
    by_contra hb
    have hW := not_not.mp (not_or.mp hb).1
    have hphi : ∀ m ≤ L, ∀ j ≤ m,
        ‖HDepth.phi (initBlockOp (c0 / Real.sqrt L) W) m j‖ ≤ M := by
      intro m hm j hj
      exact le_of_not_gt fun he => (not_or.mp hb).2 ⟨j, m, hj, hm, he⟩
    exact (not_lt_of_ge (half_secondSGD_gap_on_event hn hL hc0.le hR hM hK hH ℓ hℓ hderiv
      (gaussA W) (gaussB W) u v hu hv (fun l _ => hW (2 * l)) (fun l _ => hW (2 * l + 1)) hphi)) hgap
  exact (measure_mono hsub).trans (gaussian_intervals_and_op_bound hn hL hc0 hnet hnet2 ht hs)

#print axioms first_half_sgd_bounds
#print axioms half_secondSGD_gap_on_event
#print axioms half_secondSGD_probability_le
#print axioms updated_interval_bounds
#print axioms trained_tangent_coarse_interval
#print axioms half_coarse_gap

end TensorEngine.BlockDepthTwo
