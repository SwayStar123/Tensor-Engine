import TensorEngine.Proofs.Limits.MLP
import TensorEngine.Proofs.TPCor.TP2b.ProductWidths

open MeasureTheory ProbabilityTheory Filter Topology Matrix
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

/-- The embedding and the matrix as the two layers of `Limits.pre` with identity gate. -/
private def toSpace {n : ℕ} (w : Parameters 1 1 0 1 n → ℝ) : Limits.Space 1 n 2 :=
  (((), fun i k => w (.inl (0, i, k))), fun i j => w (.inr (.inl (0, i, j))))

private theorem toSpace_law (n : ℕ) :
    MeasurePreserving (toSpace (n := n)) (stdG (Parameters 1 1 0 1 n)) (Limits.law 1 n 2) := by
  let entry : (Σ _ : Fin n, Fin 1) ⊕ (Σ _ : Fin n, Fin n) → Parameters 1 1 0 1 n :=
    Sum.elim (fun p => .inl (0, p.1, p.2)) (fun p => .inr (.inl (0, p.1, p.2)))
  have hinj : Function.Injective entry := by
    rintro (⟨i, k⟩ | ⟨i, j⟩) (⟨i', k'⟩ | ⟨i', j'⟩) h <;> simp_all [entry]
  have hres : MeasurePreserving (fun w : Parameters 1 1 0 1 n → ℝ => fun x => w (entry x))
      (stdG _) (stdG _) :=
    ⟨measurable_pi_iff.2 fun x => measurable_pi_apply (entry x), stdG_map_comp hinj⟩
  have hsplit := measurePreserving_sumPiEquivProdPi
    (X := fun _ : (Σ _ : Fin n, Fin 1) ⊕ (Σ _ : Fin n, Fin n) => ℝ) (fun _ => gaussianReal 0 1)
  have hcurry (m k : ℕ) : MeasurePreserving (MeasurableEquiv.piCurry (fun (_ : Fin m) (_ : Fin k) => ℝ))
      (Measure.pi fun _ : (Σ _ : Fin m, Fin k) => gaussianReal 0 1) (Limits.weightLaw m k) := by
    refine ⟨MeasurableEquiv.measurable _, ?_⟩
    simpa only [Limits.weightLaw, Measure.infinitePi_eq_pi] using
      Measure.infinitePi_map_piCurry (fun (_ : Fin m) (_ : Fin k) => gaussianReal 0 1)
  have hdirac : MeasurePreserving (Prod.mk ()) (Limits.weightLaw n 1)
      ((Measure.dirac ()).prod (Limits.weightLaw n 1)) :=
    ⟨measurable_prodMk_left, (Measure.dirac_prod ()).symm⟩
  unfold stdG at hres
  exact ((hdirac.comp (hcurry n 1)).prod (hcurry n n)).comp (hsplit.comp hres)

private theorem feature_pre {n : ℕ} (w : Parameters 1 1 0 1 n → ℝ) (i : Fin n) :
    feature matrixNetwork w (unitInput 0) i = 1 + Limits.pre 1 n 1 id (fun _ => 1) 1 (toSpace w) i ^ 2 := by
  change 1 + matrixNetwork.body.rows 1 Fin.elim0 (bodyDraw matrixNetwork w (unitInput 0)) i (Fin.last 0) ^ 2 = _
  congr 2
  simp only [Program.rows, IV.gvarsV, Fin.snoc_last]
  rw [if_neg (show ¬ matrixNetwork.body.tr 0 = true from Bool.false_ne_true)]
  simp only [Ops.linear_apply, Limits.pre, Limits.post, IV.inpV, fixed, Program.input, matrixNetwork, one_mul, id]
  rfl

private def square (z : ℝ) : ℝ := (1 + z ^ 2) * (1 + z ^ 2)

private theorem gauss_square : Limits.gaussAvg square 1 = 6 := by
  have g2 : ∀ z : ℝ, |z ^ 2| ≤ 1 * (1 + |z| ^ 2) := fun z => by
    rw [abs_pow, one_mul]
    linarith
  have g4 : ∀ z : ℝ, |z ^ 4| ≤ 1 * (1 + |z| ^ 4) := fun z => by
    rw [abs_pow, one_mul]
    linarith
  have i2 := Limits.integrable_of_growth (f := fun z : ℝ => z ^ 2) (by fun_prop) g2 1
  have i4 := Limits.integrable_of_growth (f := fun z : ℝ => z ^ 4) (by fun_prop) g4 1
  have e2 : ∫ z, z ^ 2 ∂gaussianReal 0 1 = 1 := Limits.gaussAvg_sq 1
  have e4 : ∫ z, z ^ 4 ∂gaussianReal 0 1 = 3 := by simpa using Limits.integral_pow_four_gaussianReal 1
  have hA : Integrable (fun z : ℝ => 1 + 2 * z ^ 2) (gaussianReal 0 1) := (integrable_const 1).add (i2.const_mul 2)
  have s1 := integral_add hA i4
  have s2 := integral_add (integrable_const (1 : ℝ)) (i2.const_mul 2)
  show ∫ z, (1 + z ^ 2) * (1 + z ^ 2) ∂gaussianReal 0 1 = 6
  have hs : (fun z : ℝ => (1 + z ^ 2) * (1 + z ^ 2)) = fun z => 1 + 2 * z ^ 2 + z ^ 4 := funext fun z => by ring
  rw [hs, s1, s2, integral_const_mul, e2, e4]
  simp
  norm_num

/-- The executed feature Gram tends to E(1+Z²)² = 6 in probability: the GP limit of `Limits.mlp_limit`. -/
private theorem featureGram_cvp :
    CvP (fun n => stdG (Parameters 1 1 0 1 n)) (fun _ w => featureGram matrixNetwork unitInput w 0 0) 6 := by
  have hk0 : Limits.kernel 1 id (Ops.meanSquare 1 (fun _ => 1)) 0 = 1 := by
    simp [Limits.kernel, Ops.meanSquare_eq]
  have hk : Limits.kernel 1 id (Ops.meanSquare 1 (fun _ => 1)) 1 = 1 := by
    rw [Limits.kernel, hk0]
    simpa using Limits.gaussAvg_sq 1
  have hψ (y : ℝ) : |square y| ≤ 2 * (1 + |y| ^ 4) := by
    have h4 : |y| ^ 4 = y ^ 4 := by
      rw [pow_abs]
      exact abs_of_nonneg (by positivity)
    unfold square
    rw [abs_of_nonneg (by positivity), h4]
    nlinarith [sq_nonneg (y ^ 2 - 1)]
  have hc : CvP (fun n => Limits.law 1 n (1 + 1))
      (fun n z => (∑ i, square (Limits.pre 1 n 1 id (fun _ => 1) 1 z i)) / n) 6 :=
    CvP.congr_lim (by rw [hk, Real.toNNReal_one, gauss_square]) fun ε hε =>
      Limits.mlp_limit 1 (fun _ => 1) 1 continuous_id (Cφ := 1) (pφ := 1)
        (fun y => by simp only [id, pow_one, one_mul]; linarith [abs_nonneg y]) 1
        (by unfold square; fun_prop) hψ hε
  refine (hc.transport (fun n => (toSpace_law n).measurable) (fun n => (toSpace_law n).map_eq)).congr
    fun n w => ?_
  simp only [featureGram, CLT.gram, Matrix.of_apply, feature_pre, square]

/-- The matrix network has GP variance 6 and an NTK diagonal at least its GP variance. -/
theorem matrixNetwork_limits {G Θ : Matrix (Fin 1) (Fin 1) ℝ}
    (h : InitialLimits matrixNetwork unitInput G Θ) : G 0 0 = 6 ∧ 6 ≤ Θ 0 0 := by
  have hG : G 0 0 = 6 := CvP.unique (complete_cvp (h.feature_limit 0 0)) featureGram_cvp
  exact ⟨hG, hG ▸ gp_le_ntk _ matrixNetwork_regular h 0⟩

/-- TP2b `thm:main` [T:593-602] instantiated end to end on a matrix-bearing regular network, and its
failure on TP1's independent-width product [L:4104] (tp2b §9a#7). -/
theorem matrixNetwork_dynamics :
    matrixNetwork.Regular ∧
    (∃ G Θ : Matrix (Fin 1) (Fin 1) ℝ, InitialLimits matrixNetwork unitInput G Θ ∧ G 0 0 = 6 ∧ 6 ≤ Θ 0 0 ∧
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
      hi.feature_limit 0 (by rw [hG]; norm_num)⟩

end TensorEngine.TPCor.TP2b
