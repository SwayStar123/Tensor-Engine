/- A nonlinear rectangular MLP and its reused down-matrix backward action, as a CDC program.
   Stored matrices retain their forward fan-in normalization: for m → d*m → m, the down
   matrix has rho=1/d, so the hidden cotangent for loss sum(y) has energy 1/d. -/
import TensorEngine.Proofs.Blocks.CDCMaster
import TensorEngine.Proofs.ElementwiseBasic
import TensorEngine.Proofs.Linear

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Blocks.CDC.Backprop

open Programs Programs.GenX

/-- A: m→d*m, B: d*m→m, then Bᵀ applied to the output cotangent 1. -/
abbrev spec (d : ℕ) (hd : 0 < d) : CDC.Spec Bool d where
  M := 2
  size c := if c then d else 1
  source w := if w = 0 then false else true
  target w := if w = 0 then true else false
  mat k := if k = 0 then 0 else 1
  tr k := decide (k = 2)
  σ _ := 1
  φ k _ u := if k = 0 then 1 else if k = 1 then
    Ops.relu (if h : 0 < k then u ⟨0, h⟩ else 0) else if k = 2 then 1 else 0
  ψ _ _ _ := 0
  momentClass _ := false
  hD := hd
  size_pos c := by cases c <;> simp [hd]
  size_le c := by cases c <;> simp only [Bool.false_eq_true, ite_false, ite_true] <;> omega

variable (d : ℕ) (hd : 0 < d)

lemma jointPL : JointPL (spec d hd).φ ∧ JointPL (spec d hd).ψ := by
  constructor
  · intro k
    by_cases h0 : k = 0
    · exact ⟨0, 0, by simpa [spec, h0] using pl_const (n := k + k) 1⟩
    · by_cases h1 : k = 1
      · subst k
        refine ⟨1, 0, ?_⟩
        change Limits.PseudoLipschitz (fun v : Fin 2 → ℝ => Ops.relu (v 1)) 1 0
        intro u v
        simp only [pow_zero, mul_one, one_mul, Ops.relu_real]
        exact (abs_max_sub_max_le_abs (u 1) (v 1) 0).trans (by
          simpa only [Pi.sub_apply, Real.norm_eq_abs] using norm_le_pi_norm (u - v) (1 : Fin 2))
      · by_cases h2 : k = 2
        · exact ⟨0, 0, by simpa [spec, h0, h1, h2] using pl_const (n := k + k) 1⟩
        · exact ⟨0, 0, by simpa [spec, h0, h1, h2] using pl_const (n := k + k) 0⟩
  · intro k
    exact ⟨0, 0, pl_const 0⟩

lemma momentFree : MomentFree (spec d hd).φ := fun _ _ _ _ => rfl

lemma regular : BlockPL (spec d hd).blocks :=
  blockPL_of_jointPL (jointPL d hd).1 (jointPL d hd).2

lemma blockMomentFree : BlockMomentFree (spec d hd).blocks := momentFree_blocks (momentFree d hd)

/-- Forward preactivation of the growing hidden layer. -/
def hidden (m : ℕ) (W : DIdx (spec d hd).blocks m → ℝ) : Fin (m * d) → ℝ :=
  Ops.linear (1 / Real.sqrt (m * 1 : ℕ)) (wblk W 0) (fun _ => 1)

/-- Both dense layers and the actual ReLU are executed. -/
def forward (m : ℕ) (W : DIdx (spec d hd).blocks m → ℝ) : Fin (m * 1) → ℝ :=
  Ops.linear (1 / Real.sqrt (m * d : ℕ)) (wblk W 1) (fun p => Ops.relu (hidden d hd m W p))

/-- Cotangent at the ReLU output for the objective sum(y), before the ReLU derivative. -/
def backward (m : ℕ) (W : DIdx (spec d hd).blocks m → ℝ) : Fin (m * d) → ℝ :=
  Ops.linearT (1 / Real.sqrt (m * d : ℕ)) (wblk W 1) (fun _ => 1)

lemma executed_hidden (m : ℕ) (W : DIdx (spec d hd).blocks m → ℝ) (j : Fin m) (a : Fin d) :
    bvars (spec d hd).blocks m W 1 j 0 a = hidden d hd m W (finProdFinEquiv (j, a)) := by
  change bnext (spec d hd).blocks m W (bvars (spec d hd).blocks m W 0) j a = _
  have hi : binp (spec d hd).blocks m (bvars (spec d hd).blocks m W 0) = fun _ _ => 1 := by
    funext j b
    simp [binp, CDC.Spec.input]
  change readOut m d (Ops.linear (1 / Real.sqrt (m * 1 : ℕ)) (wblk W 0)
    (flatIn m 1 (binp (spec d hd).blocks m (bvars (spec d hd).blocks m W 0)))) j a = _
  rw [hi, flatIn_const m d hd]
  simp only [readOut, dite_true, a.isLt, Fin.eta]
  rfl

theorem executed_forward (m : ℕ) (W : DIdx (spec d hd).blocks m → ℝ) (j : Fin m) :
    bvars (spec d hd).blocks m W 2 j 1 ⟨0, hd⟩ =
      forward d hd m W (finProdFinEquiv (j, (0 : Fin 1))) := by
  change bnext (spec d hd).blocks m W (bvars (spec d hd).blocks m W 1) j ⟨0, hd⟩ = _
  have hi : flatIn m d (binp (spec d hd).blocks m (bvars (spec d hd).blocks m W 1)) =
      fun p => Ops.relu (hidden d hd m W p) := by
    funext p
    obtain ⟨⟨j, a⟩, rfl⟩ := finProdFinEquiv.surjective p
    rw [flatIn_flat le_rfl]
    change 1 * Ops.relu (bvars (spec d hd).blocks m W 1 j 0 a) = _
    rw [one_mul, executed_hidden]
  change readOut m 1 (Ops.linear (1 / Real.sqrt (m * d : ℕ)) (wblk W 1)
    (flatIn m d (binp (spec d hd).blocks m (bvars (spec d hd).blocks m W 1)))) j ⟨0, hd⟩ = _
  rw [hi]
  rfl

theorem executed_backward (m : ℕ) (W : DIdx (spec d hd).blocks m → ℝ) (j : Fin m) (a : Fin d) :
    bvars (spec d hd).blocks m W 3 j 2 a = backward d hd m W (finProdFinEquiv (j, a)) := by
  change bnext (spec d hd).blocks m W (bvars (spec d hd).blocks m W 2) j a = _
  have hi : binp (spec d hd).blocks m (bvars (spec d hd).blocks m W 2) = fun _ _ => 1 := by
    funext j b
    simp [binp, CDC.Spec.input]
  change readOut m d (Ops.linearT (1 / Real.sqrt (m * d : ℕ)) (wblk W 1)
    (flatIn m 1 (binp (spec d hd).blocks m (bvars (spec d hd).blocks m W 2)))) j a = _
  rw [hi, flatIn_const m d hd]
  simp only [readOut, dite_true, a.isLt, Fin.eta]
  rfl

/-- The backward vector is the exact cotangent of sum(y) with respect to the ReLU output. -/
theorem backward_loss_derivative (m : ℕ) (W : DIdx (spec d hd).blocks m → ℝ)
    (v : Fin (m * d) → ℝ) :
    HasDerivAt (fun t : ℝ => ∑ i, Ops.linear (1 / Real.sqrt (m * d : ℕ)) (wblk W 1)
      (fun p => Ops.relu (hidden d hd m W p) + t * v p) i)
      (∑ p, backward d hd m W p * v p) 0 := by
  convert (linear_backward_adjoint_identity_holds (m * 1) (m * d) (1 / Real.sqrt (m * d : ℕ))
      (wblk W 1) (fun _ => 1) (fun p => Ops.relu (hidden d hd m W p)) v).2 using 1 <;>
    simp only [one_mul, backward]
  all_goals rfl

lemma backward_input (b : Fin d) (ξ : Fin (3 * (d * d)) → ℝ) :
    scalarInputAt (spec d hd) (2 : Fin 3) b ξ = 1 / Real.sqrt d := by
  simp [scalarInputAt, scalarInput, inputTest]

lemma backward_cxU (t : Fin 3) (a b c e : Fin d)
    (ha : a.val < (spec d hd).blocks.outD 2) (hb : b.val < (spec d hd).blocks.inD 2) :
    cxU (eMat (spec d hd).blocks) (eTr (spec d hd).blocks) (eσ (spec d hd).blocks)
      (eφ (spec d hd).blocks) (eψ (spec d hd).blocks)
      (3 * (d * d)) (3 * (d * d)) (subIndex 2 a b) (subIndex t c e) = 0 := by
  calc
    _ = ∫ ξ, ξ ⟨subIndex t c e, subIndex_lt t.isLt c e⟩ *
        scalarInputAt (spec d hd) (2 : Fin 3) b ξ ∂stdPi (3 * (d * d)) :=
      cxU_eq_scalarInputAt (spec d hd) (blockMomentFree d hd) (2 : Fin 3) t a b c e ha hb
    _ = 0 := by
      simp_rw [backward_input]
      rw [integral_mul_const, integral_coord, zero_mul]

lemma backward_dot_zero (a : Fin d) (ξ : Fin (3 * (d * d)) → ℝ) :
    blockDot (spec d hd) (2 : Fin 3) a ξ = 0 := by
  have ha : a.val < (spec d hd).blocks.outD 2 := by simp [Blocks.Spec.outD]
  rw [blockDot_eq_directions (spec d hd) (regular d hd) (blockMomentFree d hd) _ a ha]
  apply sum_eq_zero
  intro t _
  split_ifs
  · have hc : directionCoeff (spec d hd) (2 : Fin 3) a t = 0 := by
      unfold directionCoeff
      apply sum_eq_zero
      intro b hb
      exact backward_cxU d hd ⟨t, by omega⟩ a b b a ha ((mem_inputChannels _ _ _).mp hb)
    rw [hc, zero_mul]
  · rfl

lemma backward_is_hat (a : Fin d) (ξ : Fin (3 * (d * d)) → ℝ) :
    blockZ (spec d hd).blocks 3 ξ 2 a = blockHat (spec d hd) (2 : Fin 3) a ξ := by
  rw [blockZ_eq_hat_add_dot (spec d hd) (regular d hd), backward_dot_zero, add_zero]

lemma backward_inputCov : inputCov (spec d hd) 2 2 (by omega : 2 ≤ 3) (by omega : 2 ≤ 3) = 1 := by
  unfold inputCov
  have he : (fun r : Fin 3 → ℝ => inputTest (spec d hd) 2 (by omega) r *
      inputTest (spec d hd) 2 (by omega) r) = fun _ => 1 := by
    funext r
    simp [inputTest]
  rw [he, classLimit_of_channel (regular d hd) (blockMomentFree d hd) 3 _
    ⟨0, (spec d hd).size_pos _⟩ _ (PLx.const 1)]
  simp [blockLimit, channelTest]

/-- The stored down matrix has target/source ratio 1/d, retained by its transpose. -/
lemma backward_energy (a : Fin d) :
    (∫ ξ, blockZ (spec d hd).blocks 3 ξ 2 a ^ 2 ∂stdPi (3 * (d * d))) = 1 / (d : ℝ) := by
  simp_rw [backward_is_hat, pow_two]
  have ha : a.val < (spec d hd).blocks.outD 2 := by simp [Blocks.Spec.outD]
  have h := blockHat_kernel_transpose (spec d hd) (regular d hd) (blockMomentFree d hd)
    (2 : Fin 3) (2 : Fin 3) a ha ha rfl (by simp) (by simp)
  calc
    _ = (1 / (d : ℝ)) * inputCov (spec d hd) 2 2 (by omega : 2 ≤ 3) (by omega : 2 ≤ 3) := by
      simpa [spec] using h
    _ = _ := by rw [backward_inputCov, mul_one]

lemma square_pl : PLx (fun r : Fin 3 → ℝ => r 2 ^ 2) := by
  simpa only [pow_two] using (PLx.coord (2 : Fin 3)).mul (PLx.coord (2 : Fin 3))

lemma classLimit_backward : classLimit (spec d hd) 3 true (fun r => r 2 ^ 2) = 1 / (d : ℝ) := by
  rw [classLimit_of_channel (regular d hd) (blockMomentFree d hd) 3 true ⟨0, hd⟩ _ square_pl]
  change (∫ ξ, blockZ (spec d hd).blocks 3 ξ 2 ⟨0, hd⟩ ^ 2 ∂stdPi _) = _
  exact backward_energy d hd _

/-- The backward statistic is an instance of the identified variable-dimension master theorem. -/
theorem master :
    CvP (fun m => (denseLaw (spec d hd).blocks m).map (classRows (spec d hd) m 3 true))
      (fun m x => (∑ q : Fin (m * (spec d hd).size true), x q 2 ^ 2) /
        (m * (spec d hd).size true : ℕ)) (1 / (d : ℝ)) := by
  have h := netsor_master_vardim_commensurate (spec d hd) (jointPL d hd).1 (jointPL d hd).2
    (momentFree d hd) 3 true (fun r => r 2 ^ 2) square_pl
  have hlim := (classLimit_eq_canonical (spec d hd) (regular d hd) (blockMomentFree d hd)
    3 true (fun r => r 2 ^ 2) square_pl).symm.trans (classLimit_backward d hd)
  exact h.congr_lim hlim

/-- The same VarDim conclusion for the executed transposed dense operation. -/
theorem master_executed : CvP (fun m => denseLaw (spec d hd).blocks m)
    (fun m W => Ops.meanSquare (m * d) (backward d hd m W)) (1 / (d : ℝ)) := by
  have h := CvP.transport (fun m => measurable_classRows (regular d hd) m 3 true)
    (fun _ => rfl) (master d hd)
  apply CvP.congr _ h
  intro m W
  rw [Ops.meanSquare_eq]
  congr 1
  apply sum_congr rfl
  intro q _
  obtain ⟨⟨j, a⟩, rfl⟩ := finProdFinEquiv.surjective q
  simp only [classRows, flatHistory, CDC.Spec.history, Equiv.symm_apply_apply]
  have hcast : Fin.castLE ((spec d hd).size_le true) a = a := Fin.ext rfl
  rw [hcast]
  change bvars (spec d hd).blocks m W 3 j 2 a ^ 2 = _
  rw [executed_backward]

/-- Multiplying the hidden-cotangent energy by the expansion factor gives limit one. -/
theorem master_scaled : CvP (fun m => denseLaw (spec d hd).blocks m)
    (fun m W => (d : ℝ) * Ops.meanSquare (m * d) (backward d hd m W)) 1 := by
  have h := (master_executed d hd).comp (fun x => (d : ℝ) * x) (by fun_prop)
  have hd' : (d : ℝ) ≠ 0 := by positivity
  simpa only [one_div, mul_inv_cancel₀ hd'] using h

/-- These are the stored forward target/source ratios used by `GrownMatrix.gauss.rho`. -/
theorem stored_aspect_ratios :
    ((spec d hd).size ((spec d hd).target 0) : ℝ) / (spec d hd).size ((spec d hd).source 0) = d ∧
    ((spec d hd).size ((spec d hd).target 1) : ℝ) / (spec d hd).size ((spec d hd).source 1) = 1 / (d : ℝ) := by
  simp

/-- The requested fourfold expansion has backward hidden-cotangent energy one quarter. -/
theorem master_four : CvP (fun m => denseLaw (spec 4 (by decide)).blocks m)
    (fun m W => Ops.meanSquare (m * 4) (backward 4 (by decide) m W)) (1 / 4 : ℝ) :=
  master_executed 4 (by decide)

#print axioms executed_forward
#print axioms executed_backward
#print axioms backward_loss_derivative
#print axioms master_executed
#print axioms master_scaled
#print axioms master_four

end TensorEngine.Blocks.CDC.Backprop
