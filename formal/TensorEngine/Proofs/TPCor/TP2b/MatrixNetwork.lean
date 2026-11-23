import TensorEngine.Proofs.TPCor.TP2b.ProductWidths

open MeasureTheory Filter Topology Matrix
open scoped MatrixOrder

noncomputable section

namespace TensorEngine.TPCor.TP2b

open Programs Programs.NoRank.Initial

section Readout

variable {d s e v M K b : ℕ} (N : Network d s e v M K)

private theorem feature_shift {n : ℕ} (w : Parameters d e v M n → ℝ) (y : Input s d) (i : Fin n) (t : ℝ) :
    feature N (w + t • Pi.single (.inr (.inr (.inr i))) 1) y = feature N w y := by
  have h : bodyDraw N (w + t • Pi.single (.inr (.inr (.inr i))) 1) y = bodyDraw N w y := by
    refine Prod.ext (funext fun i' => funext fun a => ?_) (funext fun j => ?_)
    · refine Fin.addCases (fun a => ?_) (fun a => ?_) a <;> simp [bodyDraw, Training.hid, Pi.single_apply]
    · simp [bodyDraw, Pi.single_apply]
  unfold feature
  rw [h]

/-- The readout gradient is the normalized feature, whatever the body. -/
theorem readout_gradient (hN : N.Regular) {n : ℕ} (w : Parameters d e v M n → ℝ) (y : Input s d) (i : Fin n) :
    NTK.gradient (output N) w y (.inr (.inr (.inr i))) = feature N w y i / Real.sqrt n := by
  classical
  let e : Parameters d e v M n → ℝ := Pi.single (.inr (.inr (.inr i))) 1
  have hl : HasDerivAt (fun t : ℝ => w + t • e) e 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).smul_const e).const_add w
  have hD : HasDerivAt (fun t : ℝ => output N (w + t • e) y) (fderiv ℝ (fun u => output N u y) w e) 0 :=
    ((output_differentiable N hN y) w).hasFDerivAt.comp_hasDerivAt_of_eq 0 hl (by simp)
  have hw (t : ℝ) (j : Fin n) : (w + t • e) (.inr (.inr (.inr j))) =
      w (.inr (.inr (.inr j))) + if j = i then t else 0 := by
    by_cases hj : j = i <;> simp [e, hj, Pi.single_apply]
  have hline (t : ℝ) : output N (w + t • e) y = output N w y + t * (feature N w y i / Real.sqrt n) := by
    have hf : feature N (w + t • e) y = feature N w y := feature_shift N w y i t
    unfold output CLT.readout
    rw [hf]
    simp only [hw, add_mul, Finset.sum_add_distrib, add_div, ite_mul, zero_mul, Finset.sum_ite_eq',
      Finset.mem_univ, if_true]
    ring
  have hA : HasDerivAt (fun t : ℝ => output N w y + t * (feature N w y i / Real.sqrt n))
      (1 * (feature N w y i / Real.sqrt n)) 0 :=
    ((hasDerivAt_id (0 : ℝ)).mul_const _).const_add _
  rw [one_mul] at hA
  show fderiv ℝ (fun u => output N u y) w e = _
  exact hD.unique (by simpa only [hline] using hA)

/-- The trained readout contributes the feature Gram to the diagonal NTK. -/
theorem featureGram_le_initNTK (hN : N.Regular) {b : ℕ} (x : Fin b → Input s d) {n : ℕ}
    (w : Parameters d e v M n → ℝ) (a : Fin b) : featureGram N x w a a ≤ initNTK N w (x a) (x a) := by
  have hread : featureGram N x w a a = ∑ i : Fin n,
      direction N w (x a) (.inr (.inr (.inr i))) * direction N w (x a) (.inr (.inr (.inr i))) := by
    simp only [featureGram, CLT.gram, Matrix.of_apply, direction, trainable, if_true,
      readout_gradient N hN, Finset.sum_div]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [div_mul_div_comm, Real.mul_self_sqrt (Nat.cast_nonneg n)]
  rw [hread, initNTK, Fintype.sum_sum_type, Fintype.sum_sum_type, Fintype.sum_sum_type]
  have h (S : Finset (Parameters d e v M n)) (f : Parameters d e v M n → ℝ) :
      0 ≤ ∑ j ∈ S, f j * f j := Finset.sum_nonneg fun j _ => mul_self_nonneg _
  linarith [h Finset.univ (fun j => direction N w (x a) j),
    Finset.sum_nonneg (fun j (_ : j ∈ Finset.univ) => mul_self_nonneg (direction N w (x a) (.inl j))),
    Finset.sum_nonneg (fun j (_ : j ∈ Finset.univ) => mul_self_nonneg (direction N w (x a) (.inr (.inl j)))),
    Finset.sum_nonneg (fun j (_ : j ∈ Finset.univ) =>
      mul_self_nonneg (direction N w (x a) (.inr (.inr (.inl j)))))]

private theorem complete_cvp {n : ℕ → Type} [∀ m, Fintype (n m)] {Y : ∀ m, (n m → ℝ) → ℝ} {c : ℝ}
    (h : CompleteLimit Y c) : CvP (fun m => stdG (n m)) Y c :=
  fun ε hε => Rate.rateIdeal_summableRate.null (h ε hε)

/-- The limiting NTK diagonal dominates the GP variance. -/
theorem gp_le_ntk (hN : N.Regular) {b : ℕ} {x : Fin b → Input s d} {G Θ : Matrix (Fin b) (Fin b) ℝ}
    (h : InitialLimits N x G Θ) (a : Fin b) : G a a ≤ Θ a a := by
  have := ((complete_cvp (h.tangent_limit a a)).sub (complete_cvp (h.feature_limit a a))).nonneg
    fun n w => sub_nonneg.2 (featureGram_le_initNTK N hN x w a)
  linarith

end Readout

private theorem coordinate_gate {p q : ℕ} (f : (Fin p → ℝ) → (Fin q → ℝ) → ℝ) (c : Fin (p + q))
    (hf : NoRank.stacked f = fun z => z c) : RegularGate f := by
  refine ⟨?_, ⟨1, 0, by rw [hf]; exact pseudoLipschitz_coord c⟩, fun i => ⟨1, 0, ?_⟩⟩ <;> rw [hf]
  · exact differentiable_apply c
  · intro u u'
    show |fderiv ℝ (fun z : Fin (p + q) → ℝ => z c) u (Pi.single i 1) -
      fderiv ℝ (fun z : Fin (p + q) → ℝ => z c) u' (Pi.single i 1)| ≤ _
    rw [(hasFDerivAt_apply (𝕜 := ℝ) c u).fderiv, (hasFDerivAt_apply (𝕜 := ℝ) c u').fderiv, sub_self, abs_zero]
    positivity

private theorem zero_gate {p q : ℕ} : RegularGate (fun (_ : Fin p → ℝ) (_ : Fin q → ℝ) => (0 : ℝ)) := by
  refine ⟨differentiable_const _, ⟨1, 0, fun u u' => ?_⟩, fun i => ⟨1, 0, fun u u' => ?_⟩⟩
  · simp only [NoRank.stacked, sub_self, abs_zero]
    positivity
  · show |fderiv ℝ (fun _ : Fin (p + q) → ℝ => (0 : ℝ)) u (Pi.single i 1) -
      fderiv ℝ (fun _ : Fin (p + q) → ℝ => (0 : ℝ)) u' (Pi.single i 1)| ≤ _
    rw [(hasFDerivAt_const (0 : ℝ) u).fderiv, (hasFDerivAt_const (0 : ℝ) u').fderiv, sub_self, abs_zero]
    positivity

private theorem square_gate {p q : ℕ} (f : (Fin p → ℝ) → (Fin q → ℝ) → ℝ) (c : Fin (p + q))
    (hf : NoRank.stacked f = fun z => 1 + z c ^ 2) : RegularGate f := by
  have hD (z : Fin (p + q) → ℝ) : HasFDerivAt (fun z : Fin (p + q) → ℝ => 1 + z c ^ 2)
      ((2 • z c ^ (2 - 1)) • ContinuousLinearMap.proj c) z :=
    ((hasFDerivAt_apply (𝕜 := ℝ) c z).pow 2).const_add 1
  have hm := Programs.PseudoLipschitz.mul' (pseudoLipschitz_coord c) (pseudoLipschitz_coord c)
  have hJ : Limits.PseudoLipschitz (fun z : Fin (p + q) → ℝ => 1 + z c ^ 2) _ _ := fun u u' => by
    simpa only [add_sub_add_left_eq_sub, pow_two] using hm u u'
  refine ⟨?_, ⟨_, _, by rw [hf]; exact hJ⟩, fun i => ⟨2, 0, ?_⟩⟩ <;> rw [hf]
  · exact fun z => (hD z).differentiableAt
  · intro u u'
    show |fderiv ℝ (fun z : Fin (p + q) → ℝ => 1 + z c ^ 2) u (Pi.single i 1) -
      fderiv ℝ (fun z : Fin (p + q) → ℝ => 1 + z c ^ 2) u' (Pi.single i 1)| ≤ _
    simp only [(hD _).fderiv, ContinuousLinearMap.smul_apply, ContinuousLinearMap.proj_apply, smul_eq_mul,
      nsmul_eq_mul, Nat.cast_ofNat, Nat.add_one_sub_one, pow_one]
    have hs : |Pi.single (M := fun _ => ℝ) i 1 c| ≤ 1 := by
      rw [Pi.single_apply]
      split_ifs <;> norm_num
    calc |2 * u c * Pi.single (M := fun _ => ℝ) i 1 c - 2 * u' c * Pi.single (M := fun _ => ℝ) i 1 c|
        = 2 * |u c - u' c| * |Pi.single (M := fun _ => ℝ) i 1 c| := by
          rw [← sub_mul, ← mul_sub, abs_mul, abs_mul, abs_two]
      _ ≤ 2 * ‖u - u'‖ * 1 := by
          gcongr
          exact (Real.norm_eq_abs _).symm.le.trans (norm_le_pi_norm (u - u') c)
      _ = 2 * (1 + ‖u‖ + ‖u'‖) ^ 0 * ‖u - u'‖ := by ring

/-- Embedding U, one trained square matrix W and the feature 1 + (W U x / √n)² before a trained readout
[T:581-588]. -/
def matrixNetwork : Network 1 1 1 0 1 1 where
  embed := id
  body := {
    mat := fun _ => some 0
    tr := fun _ => false
    σ := fun _ => 1
    φ := fun k _ u => u ⟨0, by omega⟩
    ψ := fun _ _ _ => 0 }
  last := fun _ u => 1 + u ⟨1, by omega⟩ ^ 2
  trainVector := Fin.elim0

def unitInput : Fin 1 → Input 1 1 := fun _ _ _ => 1

theorem matrixNetwork_regular : matrixNetwork.Regular where
  inputGate j hj := by
    obtain rfl : j = 0 := by omega
    exact coordinate_gate _ ⟨0, by omega⟩ rfl
  momentGate _ _ := zero_gate
  outputGate := square_gate _ ⟨3, by omega⟩ rfl

private theorem one_le_featureGram {n : ℕ} (hn : 0 < n) (w : Parameters 1 1 0 1 n → ℝ) :
    1 ≤ featureGram matrixNetwork unitInput w 0 0 := by
  have hf (i : Fin n) : 1 ≤ feature matrixNetwork w (unitInput 0) i :=
    le_add_of_nonneg_right (sq_nonneg _)
  simp only [featureGram, CLT.gram, Matrix.of_apply]
  rw [le_div_iff₀ (by exact_mod_cast hn)]
  calc (1 : ℝ) * n = ∑ _i : Fin n, (1 : ℝ) := by simp
    _ ≤ _ := Finset.sum_le_sum fun i _ => by nlinarith [hf i]

/-- The matrix network has GP variance at least one and an NTK diagonal at least its GP variance. -/
theorem matrixNetwork_limits {G Θ : Matrix (Fin 1) (Fin 1) ℝ}
    (h : InitialLimits matrixNetwork unitInput G Θ) : 1 ≤ G 0 0 ∧ G 0 0 ≤ Θ 0 0 := by
  refine ⟨?_, gp_le_ntk _ matrixNetwork_regular h 0⟩
  let Y := fun n (w : Parameters 1 1 0 1 n → ℝ) => if n = 0 then 1 else featureGram matrixNetwork unitInput w 0 0
  have hY : CvP (fun n => stdG (Parameters 1 1 0 1 n)) Y (G 0 0) :=
    (complete_cvp (h.feature_limit 0 0)).congr_ae ((eventually_gt_atTop 0).mono fun n hn =>
      ae_of_all _ fun w => (if_neg hn.ne').symm)
  have := (hY.sub (CvP.const 1)).nonneg fun n w => by
    by_cases hn : n = 0
    · simp [Y, hn]
    · simpa [Y, hn] using one_le_featureGram (Nat.pos_of_ne_zero hn) w
  linarith

/-- TP2b `thm:main` [T:593-602] instantiated end to end on a matrix-bearing regular network, and its
failure on TP1's independent-width product [L:4104] (tp2b §9a#7). -/
theorem matrixNetwork_dynamics :
    matrixNetwork.Regular ∧
    (∃ G Θ : Matrix (Fin 1) (Fin 1) ℝ, InitialLimits matrixNetwork unitInput G Θ ∧ 1 ≤ G 0 0 ∧ G 0 0 ≤ Θ 0 0 ∧
      ∃ u : ∀ n, Noise 1 1 0 1 1 → Parameters 1 1 0 1 n → ℝ,
        (∀ n, MeasurePreserving (u n) (noiseLaw 1 1 0 1 1) (stdG (Parameters 1 1 0 1 n))) ∧
        ∀ᵐ ω ∂(noiseLaw 1 1 0 1 1), ∀ (sample : ℕ → Fin 1) (loss : ℕ → ℝ → ℝ), (∀ t, ContDiff ℝ 1 (loss t)) →
          ∀ t a, Tendsto
            (fun n => output matrixNetwork (iterate matrixNetwork (u n ω) (unitInput ∘ sample)
              (fun j => deriv (loss j)) t) (unitInput a))
            atTop (𝓝 (kernelIterate Θ sample (fun j => deriv (loss j)) (CFC.sqrt G *ᵥ ω.2) t a))) ∧
    ∀ᵐ ω ∂Measure.infinitePi (fun n => stdG (Parameters 1 1 0 1 n)), ¬ ∃ z : ℝ,
      Tendsto (fun n => output matrixNetwork (ω n) (unitInput 0)) atTop (𝓝 z) := by
  obtain ⟨G, Θ, hi, u, hu, ht⟩ := ntk_training_dynamics matrixNetwork unitInput matrixNetwork_regular
  obtain ⟨hG, hΘ⟩ := matrixNetwork_limits hi
  exact ⟨matrixNetwork_regular, ⟨G, Θ, hi, hG, hΘ, u, hu, ht⟩,
    independent_widths_no_limit_of_pos_variance matrixNetwork unitInput matrixNetwork_regular
      hi.feature_limit 0 (by linarith)⟩

end TensorEngine.TPCor.TP2b
