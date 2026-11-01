/- A depth-independent lower bound on the alpha = 1/2 second-step first-order output change. -/
import TensorEngine.Proofs.BlockDepthTwo.BackCorr
import TensorEngine.Proofs.BlockDepthTwo.HalfMoment
import TensorEngine.Proofs.BlockDepthTwo.HalfTwoStep
import TensorEngine.Proofs.BlockDepthTwo.TwoStepLinear
import TensorEngine.Proofs.BlockDepthTwo.TwoStepNetwork
import TensorEngine.Proofs.BlockDepthTwo.Witness

open Finset

noncomputable section

namespace TensorEngine.BlockDepthTwo

open Programs Programs.ResNet
open DepthRay (E norm_adjoint_eq nrm_le_add_sub)

variable {n L : ℕ}

/-- The simultaneous first-order output change in the actual second SGD direction, at alpha = 1/2. -/
def halfSecondLinear (c0 η : ℝ) (ℓ : ℝ → ℝ) (u v : Vec n) (W : Idx (2 * L) n → ℝ) : ℝ :=
  secondSGDLinear (c0 / Real.sqrt L) η L ℓ (gaussA W) (gaussB W) u v

/-- The composed blockwise-linearization error relative to the true simultaneous first-order term. -/
def halfSecondRelativeGap (c0 η : ℝ) (ℓ : ℝ → ℝ) (u v : Vec n) (W : Idx (2 * L) n → ℝ) : ℝ :=
  halfSecondGap c0 η ℓ u v W / |halfSecondLinear c0 η ℓ u v W|

/-- The derivative of the executed two-step output along the actual second gradient: this is what makes
    halfSecondLinear the true first-order term. -/
theorem halfSecondLinear_hasDerivAt (c0 η : ℝ) (ℓ : ℝ → ℝ) (u v : Vec n)
    (W : Idx (2 * L) n → ℝ) (hℓ : Differentiable ℝ ℓ) :
    let c := c0 / Real.sqrt L
    let A₁ := sgdMatricesA c η L ℓ (gaussA W) (gaussB W) u v
    let B₁ := sgdMatricesB c η L ℓ (gaussA W) (gaussB W) u v
    HasDerivAt (fun t => netOut c L
      (matrixLine A₁ (fun l i j => -(η * coordinateGradA c L ℓ A₁ B₁ u v l i j)) t)
      (matrixLine B₁ (fun l i j => -(η * coordinateGradB c L ℓ A₁ B₁ u v l i j)) t) u v)
      (halfSecondLinear c0 η ℓ u v W) 0 :=
  secondSGDLinear_hasDerivAt _ η L ℓ _ _ u v hℓ

/-- The drift of every trained forward and backward signal from its initial value. -/
def halfDrift (c0 η R M : ℝ) : ℝ :=
  let J := halfUpdateSize c0 η 1 R M 1
  halfNextGain c0 η 1 R M 1 * M * (2 * c0 * R * J + c0 * J ^ 2)

/-- The zero-step stack is the input at every block. -/
lemma stack_zero (c : ℝ) (u : Vec n) : ∀ l, stack c (fun _ _ => 0) u l = u
  | 0 => rfl
  | l + 1 => by
    change (fun i => stack c (fun _ _ => 0) u l i + c * (0 : Vec n) i) = u
    rw [stack_zero c u l]
    simp

/-- The readout leaves the input energy by the backward contractions against the input. -/
lemma netOut_sub_dot (c : ℝ) (A B : ℕ → Mat n) (u v : Vec n) :
    netOut c L A B u v - dot v u =
      ∑ l ∈ range L, c * corr (A l) (B l) u (downstream c L A B v l) := by
  have h := stack_readout_difference c L A B (fun _ _ => 0) u v
  simp only [stack_zero, Pi.zero_apply, sub_zero] at h
  rw [netOut, h]
  simp only [corr_eq_readout]

/-- Pairing the input and output adjoint of one block misses only that block's contraction. -/
lemma dot_netX_downstream (c : ℝ) (A B : ℕ → Mat n) (u v : Vec n) {l : ℕ} (hl : l < L) :
    dot (netX c A B u l) (downstream c L A B v l) =
      netOut c L A B u v - c * corr (A l) (B l) (netX c A B u l) (downstream c L A B v l) := by
  have h := netOut_pairing c L A B u v (L - l) (by omega)
  rw [Nat.sub_sub_self hl.le, netD_reverse_succ c L A B v hl, ← dot_block_adjoint,
    dot_block_expand, ← corr_eq_readout] at h
  rw [dot_comm, h]
  ring

/-- The backward signal against any direction telescopes over the later blocks. -/
lemma dot_downstream (c : ℝ) (A B : ℕ → Mat n) (v z : Vec n) :
    ∀ m l, l + 1 + m = L → dot (downstream c L A B v l) z =
      dot v z + ∑ k ∈ Ico (l + 1) L, c * corr (A k) (B k) z (downstream c L A B v k)
  | 0, l, h => by
    have hd : downstream c L A B v l = v := by
      unfold downstream
      rw [show L - (l + 1) = 0 by omega]
      rfl
    rw [hd, show l + 1 = L by omega, Ico_self, sum_empty, add_zero]
  | m + 1, l, h => by
    have hd : downstream c L A B v l =
        block c (trans (B (l + 1))) (trans (A (l + 1))) (downstream c L A B v (l + 1)) :=
      netD_reverse_succ c L A B v (by omega : l + 1 < L)
    rw [hd, ← dot_block_adjoint, dot_block_expand, ← corr_eq_readout,
      dot_downstream c A B v z m (l + 1) (by omega), sum_eq_sum_Ico_succ_bot (by omega : l + 1 < L)]
    ring

/-- A constant factor passes through the absolute value of a sum. -/
lemma abs_sum_mul_le {c : ℝ} (hc : 0 ≤ c) (s : Finset ℕ) (f : ℕ → ℝ) :
    |∑ k ∈ s, c * f k| ≤ c * ∑ k ∈ s, |f k| := by
  rw [← mul_sum, abs_mul, abs_of_nonneg hc]
  exact mul_le_mul_of_nonneg_left (abs_sum_le_sum_abs _ _) hc

/-- Small contraction sums keep every initial input and backward Gram signal away from zero. -/
lemma half_initial_lower {c R M : ℝ} (hc : 0 ≤ c) (hR : 0 ≤ R)
    (A B : ℕ → Mat n) (u : Vec n) (hu : nrm u = 1)
    (hB : ∀ l < L, Stab.OpNormLe (B l) R)
    (hd : ∀ l < L, nrm (downstream c L A B u l) ≤ M)
    (hgram : ∀ l < L, Stab.ms u ≤ 2 * Stab.ms (mv (trans (B l)) u))
    (hinput : c * ∑ k ∈ range L, |corr (A k) (B k) u (downstream c L A B u k)| ≤ 1 / 8)
    (hfwd : c * ∑ l ∈ range L,
      |corr (A l) (B l) (netX c A B u l) (downstream c L A B u l)| ≤ 1 / 8)
    (hback : ∀ l < L, c * ∑ k ∈ Ico (l + 1) L, |corr (A k) (B k)
      (mv (B l) (mv (trans (B l)) u)) (downstream c L A B u k)| ≤ 1 / 8) :
    ∀ l < L, 3 / 4 ≤ M * nrm (netX c A B u l) ∧
      3 / 8 ≤ R * nrm (mv (trans (B l)) (downstream c L A B u l)) := by
  intro l hl
  have hms : Stab.ms u = 1 := by
    rw [← nrm_sq, hu]
    norm_num
  have huu : dot u u = 1 := by rw [dot_self, hms]
  have hf := netOut_sub_dot (L := L) c A B u u
  have hfs := abs_sum_mul_le hc (range L) fun k => corr (A k) (B k) u (downstream c L A B u k)
  have hcl : c * |corr (A l) (B l) (netX c A B u l) (downstream c L A B u l)| ≤ 1 / 8 :=
    (mul_le_mul_of_nonneg_left (single_le_sum (f := fun l =>
      |corr (A l) (B l) (netX c A B u l) (downstream c L A B u l)|)
      (fun _ _ => abs_nonneg _) (mem_range.mpr hl)) hc).trans hfwd
  constructor
  · have hxd := dot_netX_downstream c A B u u hl
    have hab := abs_avg_le (netX c A B u l) (downstream c L A B u l)
    change |dot _ _| ≤ _ at hab
    have hm := mul_le_mul_of_nonneg_left (hd l hl) (nrm_nonneg (netX c A B u l))
    have h1 := le_abs_self (dot (netX c A B u l) (downstream c L A B u l))
    have h2 := neg_abs_le (∑ k ∈ range L, c * corr (A k) (B k) u (downstream c L A B u k))
    have h3 := le_abs_self (corr (A l) (B l) (netX c A B u l) (downstream c L A B u l))
    have h4 := mul_le_mul_of_nonneg_left h3 hc
    nlinarith
  · let z := mv (B l) (mv (trans (B l)) u)
    have hz : dot u z = Stab.ms (mv (trans (B l)) u) := by
      rw [dot_mv_adjoint, dot_self]
    have hdz := dot_downstream (L := L) c A B u z (L - (l + 1)) l (by omega)
    have hbs := (abs_sum_mul_le hc (Ico (l + 1) L) fun k =>
      corr (A k) (B k) z (downstream c L A B u k)).trans (hback l hl)
    have hadj : dot (downstream c L A B u l) z =
        dot (mv (trans (B l)) (downstream c L A B u l)) (mv (trans (B l)) u) := dot_mv_adjoint _ _ _
    have hab := abs_avg_le (mv (trans (B l)) (downstream c L A B u l)) (mv (trans (B l)) u)
    change |dot _ _| ≤ _ at hab
    have hBu := DepthRay.nrm_mv_le (Stab.opNormLe_transpose (hB l hl)) u
    rw [abs_of_nonneg hR, hu, mul_one] at hBu
    change nrm (mv (trans (B l)) u) ≤ R at hBu
    have hm := mul_le_mul_of_nonneg_left hBu (nrm_nonneg (mv (trans (B l)) (downstream c L A B u l)))
    have h1 := neg_abs_le (∑ k ∈ Ico (l + 1) L, c * corr (A k) (B k) z (downstream c L A B u k))
    have h2 := le_abs_self (dot (mv (trans (B l)) (downstream c L A B u l)) (mv (trans (B l)) u))
    have hg := hgram l hl
    nlinarith

/-- Interval bounds for two products compare every interval by the summed local discrepancy. -/
lemma phi_interval_compare (F G : ℕ → E n →L[ℝ] E n) {P Q r : ℝ}
    (hP : 0 ≤ P) (hQ : 0 ≤ Q) (hr : 0 ≤ r)
    (hF : ∀ m ≤ L, ∀ j ≤ m, ‖HDepth.phi F m j‖ ≤ P)
    (hG : ∀ m ≤ L, ∀ j ≤ m, ‖HDepth.phi G m j‖ ≤ Q)
    (hFG : ∀ k < L, ‖F k - G k‖ ≤ r) {m j : ℕ} (hm : m ≤ L) (hj : j ≤ m) :
    ‖HDepth.phi F m j - HDepth.phi G m j‖ ≤ P * Q * (L * r) := by
  have h := norm_phi_compare (fun k => F (j + k)) (fun k => G (j + k)) (fun _ => r) (m - j)
    hP hQ (fun _ => hr)
    (fun i hi => by
      rw [phi_shift F j _ _ hi]
      exact hF _ (by omega) _ (by omega))
    (fun k hk => by
      rw [phi_shift G j _ _ (Nat.zero_le k)]
      exact hG _ (by omega) _ (by omega))
    (fun k hk => hFG _ (by omega))
  rw [phi_shift F j _ _ (Nat.zero_le _), phi_shift G j _ _ (Nat.zero_le _), Nat.add_zero,
    Nat.add_sub_of_le hj] at h
  refine h.trans ?_
  simp only [sum_const, card_range, nsmul_eq_mul]
  gcongr
  exact_mod_cast (show m - j ≤ L by omega)

/-- With ℓ = id and v = u, initial interval control and small contraction sums give a depth-independent
    second-step slope. -/
theorem half_secondSGDLinear_lower {c0 η R M a b : ℝ}
    (hn : 0 < n) (hL : 0 < L) (hc0 : 0 < c0) (hη : 0 ≤ η) (hR : 0 < R) (hM : 0 < M)
    (ha : 0 ≤ a) (hb : 0 ≤ b) (A B : ℕ → Mat n) (u : Vec n) (hu : nrm u = 1)
    (hA : ∀ l < L, Stab.OpNormLe (A l) R) (hB : ∀ l < L, Stab.OpNormLe (B l) R)
    (hphi : ∀ m ≤ L, ∀ j ≤ m,
      ‖HDepth.phi (fun l => 1 + (c0 / Real.sqrt L) • (matOp (B l) * matOp (A l))) m j‖ ≤ M)
    (hgram : ∀ l < L, Stab.ms u ≤ 2 * Stab.ms (mv (trans (B l)) u))
    (hinput : c0 / Real.sqrt L * ∑ k ∈ range L,
      |corr (A k) (B k) u (downstream (c0 / Real.sqrt L) L A B u k)| ≤ 1 / 8)
    (hfwd : c0 / Real.sqrt L * ∑ l ∈ range L, |corr (A l) (B l)
      (netX (c0 / Real.sqrt L) A B u l) (downstream (c0 / Real.sqrt L) L A B u l)| ≤ 1 / 8)
    (hback : ∀ l < L, c0 / Real.sqrt L * ∑ k ∈ Ico (l + 1) L, |corr (A k) (B k)
      (mv (B l) (mv (trans (B l)) u)) (downstream (c0 / Real.sqrt L) L A B u k)| ≤ 1 / 8)
    (hxbudget : 4 * M * (a + halfDrift c0 η R M) ≤ 3)
    (hdbudget : 8 * R * (b + R * halfDrift c0 η R M + halfNextGain c0 η 1 R M 1 *
      (halfUpdateSize c0 η 1 R M 1 / Real.sqrt L)) ≤ 3) :
    a ^ 2 * b ^ 2 * (η * c0 ^ 2) ≤ |secondSGDLinear (c0 / Real.sqrt L) η L id A B u u| := by
  let c := c0 / Real.sqrt L
  let J := halfUpdateSize c0 η 1 R M 1
  let U := J / Real.sqrt L
  let M' := halfNextGain c0 η 1 R M 1
  let e := halfDrift c0 η R M
  let A₁ := sgdMatricesA c η L id A B u u
  let B₁ := sgdMatricesB c η L id A B u u
  let x := netX c A B u
  let d := downstream c L A B u
  let x₁ := netX c A₁ B₁ u
  let d₁ := downstream c L A₁ B₁ u
  let F := fun l => (1 : E n →L[ℝ] E n) + c • (matOp (B l) * matOp (A l))
  let F₁ := fun l => (1 : E n →L[ℝ] E n) + c • (matOp (B₁ l) * matOp (A₁ l))
  have hs : 0 < Real.sqrt (L : ℝ) := Real.sqrt_pos.mpr (Nat.cast_pos.mpr hL)
  have hc : 0 ≤ c := div_nonneg hc0.le hs.le
  have hJ : 0 ≤ J := by
    unfold J halfUpdateSize
    positivity
  have hU : 0 ≤ U := div_nonneg hJ hs.le
  have hM' : 0 ≤ M' := by
    unfold M' halfNextGain
    positivity
  have hu1 : nrm u ≤ 1 := hu.le
  have hderiv : ∀ f, |deriv (id : ℝ → ℝ) f| ≤ 1 := fun _ => by simp
  have hfirst := first_half_sgd_bounds (η := η) hn hL hc0.le hR.le hM.le zero_le_one zero_le_one
    id differentiable_id hderiv A B u u hu1 hu1 hA hB hphi
  have hdelta := half_delta_bounds (η := η) hn hL hc0.le hR.le hM.le zero_le_one zero_le_one
    (hderiv (netOut c L A B u u)) A B u u hu1 hu1 hA hB hphi
  have hupdate : ∀ l < L,
      A₁ l = updatedA (η * c) (deriv id (netOut c L A B u u)) (A l) (B l) (x l) (d l) ∧
      B₁ l = updatedB (η * c) (deriv id (netOut c L A B u u)) (A l) (B l) (x l) (d l) :=
    fun l hl => ⟨sgdMatricesA_eq_updated c η L id A B u u (differentiable_id _) hl,
      sgdMatricesB_eq_updated c η L id A B u u (differentiable_id _) hl⟩
  have hFG : ∀ k < L, ‖F₁ k - F k‖ ≤ 2 * |c| * R * U + |c| * U ^ 2 := by
    intro k hk
    change ‖(1 + c • (matOp (B₁ k) * matOp (A₁ k))) - F k‖ ≤ _
    rw [(hupdate k hk).1, (hupdate k hk).2]
    unfold updatedA updatedB
    rw [updated_blockOp_eq,
      add_sub_cancel_left]
    exact (norm_add_le _ _).trans (add_le_add
      (firstOp_norm_le hR.le hU (hA k hk) (hB k hk) (hdelta.1 k hk) (hdelta.2 k hk))
      (crossOp_norm_coarse hU (hdelta.1 k hk) (hdelta.2 k hk)))
  have hbudget := half_perturbation_budget (R := R) (J := J) (b := 2) hL hc0.le
  have hcmp : ∀ m ≤ L, ∀ j ≤ m, ‖HDepth.phi F₁ m j - HDepth.phi F m j‖ ≤ e := by
    intro m hm j hj
    refine (phi_interval_compare F₁ F hM' hM.le (by positivity) hfirst.2.2 hphi hFG hm hj).trans ?_
    change M' * M * (L * (2 * |c| * R * U + |c| * U ^ 2)) ≤
      M' * M * (2 * c0 * R * J + c0 * J ^ 2)
    exact mul_le_mul_of_nonneg_left (by linarith) (mul_nonneg hM' hM.le)
  have hxe : ∀ l ≤ L, nrm (fun i => x₁ l i - x l i) ≤ e := by
    intro l hl
    have h := nrm_op_apply_le hn (HDepth.phi F₁ l 0 - HDepth.phi F l 0) u (fun i => x₁ l i - x l i)
      (by
        rw [sub_apply, ← netX_eq_phi, ← netX_eq_phi]
        rfl)
    rw [hu, mul_one] at h
    exact h.trans (hcmp l hl 0 (Nat.zero_le _))
  have hde : ∀ l < L, nrm (fun i => d₁ l i - d l i) ≤ e := by
    intro l hl
    have hk : L - (l + 1) ≤ L := Nat.sub_le _ _
    have h := nrm_op_apply_le hn (ContinuousLinearMap.adjoint (HDepth.phi F₁ L (L - (L - (l + 1)))) -
      ContinuousLinearMap.adjoint (HDepth.phi F L (L - (L - (l + 1))))) u (fun i => d₁ l i - d l i)
      (by
        rw [sub_apply, ← netD_eq_phi c A₁ B₁ u _ hk, ← netD_eq_phi c A B u _ hk]
        rfl)
    rw [hu, mul_one, ← map_sub, norm_adjoint_eq] at h
    exact h.trans (hcmp L le_rfl _ (Nat.sub_le _ _))
  have hsig := interval_signal_bounds hn hM.le A B u u hu1 hu1 hphi
  have hsig₁ := interval_signal_bounds hn hM' A₁ B₁ u u hu1 hu1 hfirst.2.2
  have hinit := half_initial_lower hc hR.le A B u hu hB (fun l hl => by simpa using hsig.2 l hl)
    hgram hinput hfwd hback
  have hmass : ∀ l < L, a ^ 2 * b ^ 2 ≤ descentMass (A₁ l) (B₁ l) (x₁ l) (d₁ l) := by
    intro l hl
    have hxl : a ≤ nrm (x₁ l) := by
      have h1 := (hinit l hl).1
      have h2 := nrm_le_add_sub (x l) (x₁ l)
      have h3 := mul_le_mul_of_nonneg_left (h2.trans (add_le_add le_rfl (hxe l hl.le))) hM.le
      have h4 : 4 * M * a ≤ 4 * M * nrm (x₁ l) := by nlinarith
      exact le_of_mul_le_mul_left h4 (by positivity)
    have hdl : b ≤ nrm (mv (trans (B₁ l)) (d₁ l)) := by
      let Δ := deltaB (η * c) (deriv id (netOut c L A B u u)) (A l) (x l) (d l)
      have hsplit : (fun i => mv (trans (B₁ l)) (d₁ l) i - mv (trans (B l)) (d l) i) =
          fun i => mv (trans (B l)) (fun j => d₁ l j - d l j) i + mv (trans Δ) (d₁ l) i := by
        rw [(hupdate l hl).2]
        funext i
        simp only [mv, trans, updatedB, Δ, add_mul, mul_sub, sum_add_distrib, sum_sub_distrib]
        ring
      have hB1 := DepthRay.nrm_mv_le (Stab.opNormLe_transpose (hB l hl)) (fun j => d₁ l j - d l j)
      have hΔ := DepthRay.nrm_mv_le (Stab.opNormLe_transpose (hdelta.2 l hl)) (d₁ l)
      rw [abs_of_nonneg hR.le] at hB1
      rw [abs_of_nonneg hU] at hΔ
      have hd₁ : nrm (d₁ l) ≤ M' := by simpa using hsig₁.2 l hl
      have hdiff : nrm (fun i => mv (trans (B₁ l)) (d₁ l) i - mv (trans (B l)) (d l) i) ≤
          R * e + U * M' := by
        rw [hsplit]
        refine (nrm_add_le _ _).trans (add_le_add (hB1.trans ?_) (hΔ.trans ?_))
        · exact mul_le_mul_of_nonneg_left (hde l hl) hR.le
        · exact mul_le_mul_of_nonneg_left hd₁ hU
      have h1 := (hinit l hl).2
      have h2 := (nrm_le_add_sub (mv (trans (B l)) (d l)) (mv (trans (B₁ l)) (d₁ l))).trans
        (add_le_add le_rfl hdiff)
      have h3 := mul_le_mul_of_nonneg_left h2 hR.le
      have h4 : 8 * R * b ≤ 8 * R * nrm (mv (trans (B₁ l)) (d₁ l)) := by
        change 8 * R * (b + R * e + M' * U) ≤ 3 at hdbudget
        nlinarith
      exact le_of_mul_le_mul_left h4 (by positivity)
    have hx2 := pow_le_pow_left₀ ha hxl 2
    have hd2 := pow_le_pow_left₀ hb hdl 2
    rw [nrm_sq] at hx2 hd2
    unfold descentMass
    nlinarith [mul_le_mul hx2 hd2 (sq_nonneg b) (ms_nonneg' (x₁ l)),
      mul_nonneg (ms_nonneg' (mv (A₁ l) (x₁ l))) (ms_nonneg' (d₁ l))]
  have hsum : (L : ℝ) * (a ^ 2 * b ^ 2) ≤
      ∑ l ∈ range L, descentMass (A₁ l) (B₁ l) (x₁ l) (d₁ l) := by
    calc (L : ℝ) * (a ^ 2 * b ^ 2) = ∑ _l ∈ range L, a ^ 2 * b ^ 2 := by simp
      _ ≤ _ := sum_le_sum fun l hl => hmass l (mem_range.mp hl)
  have hS : 0 ≤ ∑ l ∈ range L, descentMass (A₁ l) (B₁ l) (x₁ l) (d₁ l) :=
    sum_nonneg fun l _ => descentMass_nonneg _ _ _ _
  have he : secondSGDLinear c η L id A B u u =
      -(c * (η * c) * 1) * ∑ l ∈ range L, descentMass (A₁ l) (B₁ l) (x₁ l) (d₁ l) := by
    change globalFirstOrder c (η * c) (deriv id (netOut c L A₁ B₁ u u)) L A₁ B₁ u u = _
    rw [deriv_id, globalFirstOrder_eq_descentMass]
  have hcL : c ^ 2 * L = c0 ^ 2 := by
    change (c0 / Real.sqrt L) ^ 2 * L = c0 ^ 2
    rw [div_pow, Real.sq_sqrt (Nat.cast_nonneg _)]
    field_simp
  change a ^ 2 * b ^ 2 * (η * c0 ^ 2) ≤ |secondSGDLinear c η L id A B u u|
  rw [he, mul_one, abs_mul, abs_neg, abs_of_nonneg (by positivity), abs_of_nonneg hS, ← hcL]
  calc a ^ 2 * b ^ 2 * (η * (c ^ 2 * L)) = η * c ^ 2 * (L * (a ^ 2 * b ^ 2)) := by ring
    _ ≤ η * c ^ 2 * ∑ l ∈ range L, descentMass (A₁ l) (B₁ l) (x₁ l) (d₁ l) :=
      mul_le_mul_of_nonneg_left hsum (by positivity)
    _ = _ := by ring

/-- The interval gain at the matched constants is at most 2.01. -/
lemma matched_gain_le : intervalGain (1 / 68719476736) 8 (8 * (1 / 68719476736) * 8) ≤ 201 / 100 := by
  unfold intervalGain
  have h := Real.exp_bound_div_one_sub_of_interval
    (x := (1 / 68719476736 : ℝ) ^ 2 * 8 ^ 2 + 8 * (1 / 68719476736) * 8 / 2) (by norm_num) (by norm_num)
  have h2 : 1 / (1 - ((1 / 68719476736 : ℝ) ^ 2 * 8 ^ 2 + 8 * (1 / 68719476736) * 8 / 2)) ≤
      201 / 200 := by norm_num
  linarith

/-- The matched constants meet both budgets with a = 1/3, b = 3/128 once √L ≥ 4096. -/
lemma half_matched_budget {M s : ℝ} (hM0 : 0 ≤ M) (hM : M ≤ 201 / 100) (hs : 4096 ≤ s) :
    4 * M * (1 / 3 + halfDrift (1 / 68719476736) 68719476736 8 M) ≤ 3 ∧
    8 * 8 * (3 / 128 + 8 * halfDrift (1 / 68719476736) 68719476736 8 M +
      halfNextGain (1 / 68719476736) 68719476736 1 8 M 1 *
        (halfUpdateSize (1 / 68719476736) 68719476736 1 8 M 1 / s)) ≤ 3 := by
  have hJ : halfUpdateSize (1 / 68719476736) 68719476736 1 8 M 1 = 8 * M ^ 2 := by
    unfold halfUpdateSize
    rw [abs_of_pos (by norm_num)]
    ring
  have hJ1 : 8 * M ^ 2 ≤ 33 := by nlinarith
  simp only [halfDrift, halfNextGain, hJ]
  have hδ : 2 * (1 / 68719476736) * 8 * (8 * M ^ 2) + 1 / 68719476736 * (8 * M ^ 2) ^ 2 ≤
      (1617 / 68719476736 : ℝ) := by nlinarith
  have hδ0 : 0 ≤ 2 * (1 / 68719476736) * 8 * (8 * M ^ 2) + 1 / 68719476736 * (8 * M ^ 2) ^ 2 := by
    positivity
  have hJ0 : 0 ≤ 8 * M ^ 2 := by positivity
  generalize 2 * (1 / 68719476736) * 8 * (8 * M ^ 2) + 1 / 68719476736 * (8 * M ^ 2) ^ 2 = δ
    at hδ hδ0 ⊢
  generalize 8 * M ^ 2 = J at hJ0 hJ1 ⊢
  have hy : M * δ ≤ 1 / 1000 := by nlinarith
  have hexp : Real.exp (M * δ) ≤ 1000 / 999 :=
    (Real.exp_bound_div_one_sub_of_interval (by positivity) (by linarith)).trans
      (by
        rw [div_le_div_iff₀ (by linarith) (by norm_num)]
        linarith)
  have hE0 := (Real.exp_pos (M * δ)).le
  have hME : M * Real.exp (M * δ) ≤ 2013 / 1000 :=
    (mul_le_mul hM hexp hE0 (by norm_num)).trans (by norm_num)
  have hMEM : M * Real.exp (M * δ) * M ≤ 2013 / 1000 * (201 / 100) :=
    mul_le_mul hME hM hM0 (by norm_num)
  have hD : M * Real.exp (M * δ) * M * δ ≤ 1 / 1000000 :=
    (mul_le_mul hMEM hδ hδ0 (by norm_num)).trans (by norm_num)
  have hD0 : 0 ≤ M * Real.exp (M * δ) * M * δ := by positivity
  have hMD := mul_le_mul hM hD hD0 (by norm_num)
  have hMEJ : M * Real.exp (M * δ) * J ≤ 2013 / 1000 * 33 := mul_le_mul hME hJ1 hJ0 (by norm_num)
  have hdiv : M * Real.exp (M * δ) * (J / s) ≤ 2013 / 1000 * 33 / 4096 := by
    rw [← mul_div_assoc]
    exact div_le_div₀ (by norm_num) hMEJ (by norm_num) hs
  constructor
  · nlinarith
  · nlinarith

/-- At the matched constants and depth at least 2^24 the second-step slope has absolute value at least 2^-14 · η c0². -/
theorem half_secondSGDLinear_matched (hn : 0 < n) (hL : 16777216 ≤ L) (A B : ℕ → Mat n)
    (hA : ∀ l < L, Stab.OpNormLe (A l) 8) (hB : ∀ l < L, Stab.OpNormLe (B l) 8)
    (hphi : ∀ m ≤ L, ∀ j ≤ m, ‖HDepth.phi (fun l => 1 + (1 / 68719476736 / Real.sqrt L) •
      (matOp (B l) * matOp (A l))) m j‖ ≤ intervalGain (1 / 68719476736) 8 (8 * (1 / 68719476736) * 8))
    (hgram : ∀ l < L, Stab.ms (fun _ : Fin n => (1 : ℝ)) ≤
      2 * Stab.ms (mv (trans (B l)) fun _ => 1))
    (hinput : 1 / 68719476736 / Real.sqrt L * ∑ k ∈ range L, |corr (A k) (B k) (fun _ => 1)
      (downstream (1 / 68719476736 / Real.sqrt L) L A B (fun _ => 1) k)| ≤ 1 / 8)
    (hfwd : 1 / 68719476736 / Real.sqrt L * ∑ l ∈ range L, |corr (A l) (B l)
      (netX (1 / 68719476736 / Real.sqrt L) A B (fun _ => 1) l)
      (downstream (1 / 68719476736 / Real.sqrt L) L A B (fun _ => 1) l)| ≤ 1 / 8)
    (hback : ∀ l < L, 1 / 68719476736 / Real.sqrt L * ∑ k ∈ Ico (l + 1) L, |corr (A k) (B k)
      (mv (B l) (mv (trans (B l)) fun _ => 1))
      (downstream (1 / 68719476736 / Real.sqrt L) L A B (fun _ => 1) k)| ≤ 1 / 8) :
    1 / 16384 * (1 / 68719476736) ≤ |secondSGDLinear (1 / 68719476736 / Real.sqrt L) 68719476736 L
      id A B (fun _ => 1) (fun _ => 1)| := by
  have hs : (4096 : ℝ) ≤ Real.sqrt L := by
    rw [show (4096 : ℝ) = Real.sqrt 16777216 by
      rw [show (16777216 : ℝ) = 4096 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]]
    exact Real.sqrt_le_sqrt (by exact_mod_cast hL)
  have hM : 0 < intervalGain (1 / 68719476736) 8 (8 * (1 / 68719476736) * 8) := by
    unfold intervalGain
    positivity
  have hb := half_matched_budget hM.le matched_gain_le hs
  have h := half_secondSGDLinear_lower (a := 1 / 3) (b := 3 / 128) hn (by omega) (by norm_num)
    (by norm_num) (by norm_num) hM (by norm_num) (by norm_num) A B (fun _ => 1) (ones_nrm hn)
    hA hB hphi hgram hinput hfwd hback hb.1 hb.2
  refine le_of_eq_of_le ?_ h
  norm_num

/-- The matched lower bound on the Gaussian weights: outside the operator and interval tails, and given the Gram
    and the three contraction-sum events. -/
theorem halfSecondLinear_matched (hn : 0 < n) (hL : 16777216 ≤ L) {W : Idx (2 * L) n → ℝ}
    (hW : ∀ k, Stab.OpNormLe (fun i j => DepthRay.wOf W k i j / Real.sqrt n) 8)
    (hgood : W ∉ intervalBad (initBlockOp (1 / 68719476736 / Real.sqrt L))
      (intervalGain (1 / 68719476736) 8 (8 * (1 / 68719476736) * 8)) L)
    (hgram : ∀ l < L, Stab.ms (fun _ : Fin n => (1 : ℝ)) ≤
      2 * Stab.ms (mv (trans (gaussB W l)) fun _ => 1))
    (hinput : 1 / 68719476736 / Real.sqrt L *
      uBackCorrSum (1 / 68719476736 / Real.sqrt L) (fun _ => 1) W ≤ 1 / 8)
    (hfwd : 1 / 68719476736 / Real.sqrt L *
      rawCorrSum (1 / 68719476736 / Real.sqrt L) (fun _ => 1) (fun _ => 1) W ≤ 1 / 8)
    (hback : ∀ l < L, 1 / 68719476736 / Real.sqrt L *
      backCorrSum (1 / 68719476736 / Real.sqrt L) (fun _ => 1) W l ≤ 1 / 8) :
    1 / 16384 * (1 / 68719476736) ≤
      |halfSecondLinear (1 / 68719476736) 68719476736 id (fun _ => 1) (fun _ => 1) W| :=
  half_secondSGDLinear_matched hn hL (gaussA W) (gaussB W) (fun l _ => hW (2 * l))
    (fun l _ => hW (2 * l + 1)) (fun m hm j hj => le_of_not_gt fun he => hgood ⟨j, m, hj, hm, he⟩)
    hgram hinput hfwd hback

end TensorEngine.BlockDepthTwo

#print axioms TensorEngine.BlockDepthTwo.halfSecondLinear_hasDerivAt
#print axioms TensorEngine.BlockDepthTwo.half_secondSGDLinear_lower
#print axioms TensorEngine.BlockDepthTwo.half_secondSGDLinear_matched
#print axioms TensorEngine.BlockDepthTwo.halfSecondLinear_matched
