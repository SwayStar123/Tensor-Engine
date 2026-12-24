/- Yang's Z-dot term of one transposed reuse at finite width (`transpose_reuse_stein`): for Gaussian W and fixed u,
   E[(Wᵀ F(W u))_j] = k k' s² u_j ∑_i E[∂_i F_i(h)], by Stein's lemma (`Programs.stein_stdPi`) in each entry W_ij. -/
import TensorEngine.OpsReal
import TensorEngine.Proofs.Programs.GaussianGrowth
import TensorEngine.Proofs.Programs.Stein

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.TransposeStein

open Programs

variable {n p m : ℕ}

/-- h = k' W u with W_il = s η_(idx i l), as a continuous linear map of η. -/
def rowMap (idx : Fin p → Fin m → Fin n) (k' s : ℝ) (u : Fin m → ℝ) : (Fin n → ℝ) →L[ℝ] (Fin p → ℝ) :=
  ContinuousLinearMap.pi fun a => ∑ l, (k' * s * u l) • ContinuousLinearMap.proj (idx a l)

lemma rowMap_apply (idx : Fin p → Fin m → Fin n) (k' s : ℝ) (u : Fin m → ℝ) (η : Fin n → ℝ) :
    rowMap idx k' s u η = Ops.linear k' (fun i l => s * η (idx i l)) u := by
  funext a
  simp only [rowMap, ContinuousLinearMap.pi_apply, FunLike.coe_sum, Finset.sum_apply,
    FunLike.coe_smul, Pi.smul_apply, ContinuousLinearMap.proj_apply, smul_eq_mul, Ops.linear_apply,
    Finset.sum_mul]
  exact Finset.sum_congr rfl fun l _ => by ring

lemma rowMap_single {idx : Fin p → Fin m → Fin n} (hidx : ∀ i l i' l', idx i l = idx i' l' → i = i' ∧ l = l')
    (k' s : ℝ) (u : Fin m → ℝ) (i : Fin p) (j : Fin m) :
    rowMap idx k' s u (Pi.single (idx i j) 1) = (k' * s * u j) • Pi.single i 1 := by
  funext a
  simp only [rowMap, ContinuousLinearMap.pi_apply, FunLike.coe_sum, Finset.sum_apply,
    FunLike.coe_smul, Pi.smul_apply, ContinuousLinearMap.proj_apply, smul_eq_mul]
  by_cases ha : a = i
  · subst ha
    rw [Finset.sum_eq_single j]
    · simp
    · intro l _ hl
      simp [show idx a l ≠ idx a j from fun h => hl (hidx _ _ _ _ h).2]
    · simp
  · rw [Finset.sum_eq_zero fun l _ => by simp [show idx a l ≠ idx i j from fun h => ha (hidx _ _ _ _ h).1]]
    simp [ha]

/-- Stein's lemma in the entry (i, j): E[η_(idx i j) F_i(h)] = k' s u_j E[∂_i F_i(h)]. -/
lemma entry_stein {idx : Fin p → Fin m → Fin n} (hidx : ∀ i l i' l', idx i l = idx i' l' → i = i' ∧ l = l')
    (k' s C : ℝ) (q : ℕ) (u : Fin m → ℝ) (F : Fin p → (Fin p → ℝ) → ℝ)
    (F' : Fin p → (Fin p → ℝ) → (Fin p → ℝ) →L[ℝ] ℝ) (hF : ∀ i h, HasFDerivAt (F i) (F' i h) h)
    (hb : ∀ i h, |F i h| ≤ C * (1 + ‖h‖) ^ q) (hb' : ∀ i h, |F' i h (Pi.single i 1)| ≤ C * (1 + ‖h‖) ^ q)
    (i : Fin p) (j : Fin m) :
    Integrable (fun η => η (idx i j) * F i (rowMap idx k' s u η)) (stdPi n) ∧
    ∫ η, η (idx i j) * F i (rowMap idx k' s u η) ∂(stdPi n)
      = k' * s * u j * ∫ η, F' i (rowMap idx k' s u η) (Pi.single i 1) ∂(stdPi n) := by
  set L := rowMap idx k' s u
  have hC : 0 ≤ C := nonneg_of_mul_nonneg_left ((abs_nonneg _).trans (hb i 0)) (by positivity)
  -- (1 + ‖L η‖)^q ≤ (1 + ‖L‖)^q (1 + ‖η‖)^q
  have hgrow : ∀ η : Fin n → ℝ, (1 + ‖L η‖) ^ q ≤ (1 + ‖L‖) ^ q * (1 + ‖η‖) ^ q := fun η => by
    rw [← mul_pow]
    refine pow_le_pow_left₀ (by positivity) ?_ q
    nlinarith [L.le_opNorm η, norm_nonneg L, norm_nonneg η]
  set C' := C * (1 + ‖L‖) ^ q * (1 + |k' * s * u j|)
  have hfb : ∀ η, |F i (L η)| ≤ C' * (1 + ‖η‖) ^ q := fun η => by
    calc |F i (L η)| ≤ C * ((1 + ‖L‖) ^ q * (1 + ‖η‖) ^ q) := (hb i _).trans (by gcongr; exact hgrow η)
      _ ≤ C' * (1 + ‖η‖) ^ q := by
        have : 1 ≤ 1 + |k' * s * u j| := by linarith [abs_nonneg (k' * s * u j)]
        have h0 : 0 ≤ C * ((1 + ‖L‖) ^ q * (1 + ‖η‖) ^ q) := by positivity
        nlinarith
  have hpart : ∀ η, ((F' i (L η)).comp L) (Pi.single (idx i j) 1)
      = k' * s * u j * F' i (L η) (Pi.single i 1) := fun η => by
    rw [ContinuousLinearMap.comp_apply, rowMap_single hidx, map_smul, smul_eq_mul]
  have hpb : ∀ η, |((F' i (L η)).comp L) (Pi.single (idx i j) 1)| ≤ C' * (1 + ‖η‖) ^ q := fun η => by
    rw [hpart, abs_mul]
    calc |k' * s * u j| * |F' i (L η) (Pi.single i 1)|
        ≤ |k' * s * u j| * (C * ((1 + ‖L‖) ^ q * (1 + ‖η‖) ^ q)) :=
          mul_le_mul_of_nonneg_left ((hb' i _).trans (by gcongr; exact hgrow η)) (abs_nonneg _)
      _ ≤ C' * (1 + ‖η‖) ^ q := by
        have h0 : 0 ≤ C * ((1 + ‖L‖) ^ q * (1 + ‖η‖) ^ q) := by positivity
        have : C' * (1 + ‖η‖) ^ q = (1 + |k' * s * u j|) * (C * ((1 + ‖L‖) ^ q * (1 + ‖η‖) ^ q)) := by ring
        rw [this]
        nlinarith
  have hd : ∀ η, HasFDerivAt (fun η => F i (L η)) ((F' i (L η)).comp L) η :=
    fun η => (hF i (L η)).comp η L.hasFDerivAt
  have hcont : Continuous fun η => F i (L η) :=
    continuous_iff_continuousAt.2 fun η => (hd η).continuousAt
  refine ⟨integrable_stdPi_of_growth ((continuous_apply _).mul hcont).aestronglyMeasurable
    (C := C') (r := q + 1) fun η => ?_, ?_⟩
  · rw [abs_mul, pow_succ]
    have h1 : |η (idx i j)| ≤ 1 + ‖η‖ := by
      have := norm_le_pi_norm η (idx i j)
      rw [Real.norm_eq_abs] at this
      linarith
    calc |η (idx i j)| * |F i (L η)| ≤ (1 + ‖η‖) * (C' * (1 + ‖η‖) ^ q) :=
          mul_le_mul h1 (hfb η) (abs_nonneg _) (by positivity)
      _ = C' * ((1 + ‖η‖) ^ q * (1 + ‖η‖)) := by ring
  · rw [stein_stdPi (idx i j) hd hfb hpb]
    simp only [hpart]
    exact integral_const_mul _ _

/-- The Z-dot term on N(0, I_n) with W_il = s η_(idx i l), idx injective. -/
lemma zdot_stdPi {idx : Fin p → Fin m → Fin n} (hidx : ∀ i l i' l', idx i l = idx i' l' → i = i' ∧ l = l')
    (k k' s C : ℝ) (q : ℕ) (u : Fin m → ℝ) (F : Fin p → (Fin p → ℝ) → ℝ)
    (F' : Fin p → (Fin p → ℝ) → (Fin p → ℝ) →L[ℝ] ℝ) (hF : ∀ i h, HasFDerivAt (F i) (F' i h) h)
    (hb : ∀ i h, |F i h| ≤ C * (1 + ‖h‖) ^ q) (hb' : ∀ i h, |F' i h (Pi.single i 1)| ≤ C * (1 + ‖h‖) ^ q)
    (j : Fin m) :
    ∫ η, Ops.linearT k (fun i l => s * η (idx i l)) (fun i => F i (Ops.linear k' (fun i l => s * η (idx i l)) u)) j
        ∂(stdPi n)
      = k * k' * s ^ 2 * u j
        * ∑ i, ∫ η, F' i (Ops.linear k' (fun i l => s * η (idx i l)) u) (Pi.single i 1) ∂(stdPi n) := by
  have h := fun i => entry_stein hidx k' s C q u F F' hF hb hb' i j
  simp only [← rowMap_apply idx k' s u, Ops.linearT_apply]
  have heq : ∀ η : Fin n → ℝ, (∑ i, F i (rowMap idx k' s u η) * (s * η (idx i j))) * k
      = ∑ i, k * s * (η (idx i j) * F i (rowMap idx k' s u η)) := fun η => by
    rw [Finset.sum_mul]
    exact Finset.sum_congr rfl fun i _ => by ring
  simp only [heq]
  rw [integral_finsetSum _ fun i _ => (h i).1.const_mul (k * s)]
  simp only [integral_const_mul, (h _).2, Finset.mul_sum]
  exact Finset.sum_congr rfl fun i _ => by ring

end TensorEngine.TransposeStein

namespace TensorEngine

open TransposeStein Programs

/-- `transpose_reuse_stein`'s identity, on the entries' law `Measure.pi` over Fin p × Fin m. -/
theorem transpose_reuse_stein_pi (p m q : ℕ) (k k' s C : ℝ) (u : Fin m → ℝ) (F : Fin p → (Fin p → ℝ) → ℝ)
    (F' : Fin p → (Fin p → ℝ) → (Fin p → ℝ) →L[ℝ] ℝ) (hF : ∀ i h, HasFDerivAt (F i) (F' i h) h)
    (hb : ∀ i h, |F i h| ≤ C * (1 + ‖h‖) ^ q) (hb' : ∀ i h, |F' i h (Pi.single i 1)| ≤ C * (1 + ‖h‖) ^ q)
    (j : Fin m) :
    ∫ ξ, Ops.linearT k (fun i l => s * ξ (i, l)) (fun i => F i (Ops.linear k' (fun i l => s * ξ (i, l)) u)) j
        ∂(Measure.pi fun _ : Fin p × Fin m => gaussianReal 0 1)
      = k * k' * s ^ 2 * u j * ∑ i, ∫ ξ, F' i (Ops.linear k' (fun i l => s * ξ (i, l)) u) (Pi.single i 1)
        ∂(Measure.pi fun _ : Fin p × Fin m => gaussianReal 0 1) := by
  set e : Fin p × Fin m ≃ Fin (p * m) := finProdFinEquiv
  have hmp : MeasurePreserving (MeasurableEquiv.piCongrLeft (fun _ => ℝ) e.symm) (stdPi (p * m))
      (Measure.pi fun _ : Fin p × Fin m => gaussianReal 0 1) :=
    measurePreserving_piCongrLeft (fun _ : Fin p × Fin m => gaussianReal 0 1) e.symm
  have happ : ∀ (η : Fin (p * m) → ℝ) (a : Fin p × Fin m),
      MeasurableEquiv.piCongrLeft (fun _ => ℝ) e.symm η a = η (e a) := fun η a => by
    conv_lhs => rw [show a = e.symm (e a) from (e.symm_apply_apply a).symm]
    exact Equiv.piCongrLeft_apply_apply (fun _ => ℝ) e.symm η (e a)
  have hidx : ∀ i l i' l', e (i, l) = e (i', l') → i = i' ∧ l = l' := fun i l i' l' h => by
    simpa using e.injective h
  rw [← hmp.integral_comp' (fun ξ => Ops.linearT k (fun i l => s * ξ (i, l))
    (fun i => F i (Ops.linear k' (fun i l => s * ξ (i, l)) u)) j)]
  rw [Finset.sum_congr rfl fun i _ =>
    (hmp.integral_comp' (fun ξ => F' i (Ops.linear k' (fun i l => s * ξ (i, l)) u) (Pi.single i 1))).symm]
  simp only [happ]
  exact zdot_stdPi (idx := fun i l => e (i, l)) hidx k k' s C q u F F' hF hb hb' j

end TensorEngine
