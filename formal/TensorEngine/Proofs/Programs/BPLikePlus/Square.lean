import Mathlib.Probability.HasLaw
import TensorEngine.Proofs.Blocks.GaussRows
import TensorEngine.Proofs.CLT.GaussianMatrix
import TensorEngine.Proofs.ProgramsAS.Initial
import TensorEngine.Proofs.Programs.General.X.MZdotId
import TensorEngine.Proofs.Programs.BPLikePlus.Parity

open MeasureTheory ProbabilityTheory Filter Topology Finset
open scoped MatrixOrder Matrix

noncomputable section

namespace TensorEngine.Programs.IV

variable {M d : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
  (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin (d + k) → ℝ) → ℝ)

/-- TP2 defn:BPlike [F:157-165] on executed inputs, recomputing every scalar on the flipped run. -/
def BPLikeFeedback (μ : Fin d → ℝ) (S : Matrix (Fin d) (Fin d) ℝ) (ro : Fin d → Bool) (K : ℕ) : Prop :=
  ∀ k < K, ∀ n, ∀ᵐ q ∂(ivLaw M n μ S),
    let V := q.1
    let W := q.2
    let V' := fun j i => if ro i then -V j i else V j i
    ∀ j, inpV σ φ ψ V' (gvarsV mat tr σ φ ψ n V' k W) j =
      pm (tr k) * inpV σ φ ψ V (gvarsV mat tr σ φ ψ n V k W) j

/-- Signed Nonlin⁺ and Moment maps give the semantic parity on the actual run. -/
theorem bplikeFeedback_of_signed (μ : Fin d → ℝ) (S : Matrix (Fin d) (Fin d) ℝ)
    (ro : Fin d → Bool) (scalarOdd : ℕ → Bool) (K : ℕ)
    (hp : SignedMomentFeedback (width := fun k => d + k) φ ψ (oddV ro tr) scalarOdd tr K) :
    BPLikeFeedback mat tr σ φ ψ μ S ro K := by
  sorry

variable (μ : Fin d → ℝ) (S : Matrix (Fin d) (Fin d) ℝ) (K : ℕ)

local notation "Z" => zV mat tr σ φ ψ μ (CFC.sqrt S) K
local notation "α" => momLimV mat tr σ φ ψ μ (CFC.sqrt S) K

/-- Restrict a full user row to the Gaussian inputs and the first b matrix outputs. -/
def rowPrefix {K b : ℕ} (hb : b ≤ K) (u : Fin (d + K) → ℝ) : Fin (d + b) → ℝ :=
  fun i => u (Fin.castLE (Nat.add_le_add_left hb d) i)

/-- The input of a multiplication in TP2's covariance recursion, including its per-use scale. -/
def populationInput (a : ℕ → ℝ) (k : Fin K) (u : Fin (d + K) → ℝ) : ℝ :=
  σ k * φ k (fun b => a b) (rowPrefix k.isLt.le u)

local notation "X" => populationInput σ φ K α

/-- The readout reflection preserves the joint sampling law, including correlated readouts. -/
theorem ivLaw_readout_reflection (ro : Fin d → Bool) (hμ : ∀ i, ro i = true → μ i = 0)
    (hS : ∀ i j, ro i ≠ ro j → S i j = 0) (n : ℕ) :
    MeasurePreserving (fun q : (Fin n → Fin d → ℝ) × (Idx M n → ℝ) =>
      ((fun j i => if ro i then -(q.1 j i) else q.1 j i), q.2))
      (ivLaw M n μ S) (ivLaw M n μ S) := by
  sorry

/-- A matrix output acquires its orientation sign when the sampled readouts are reflected. -/
theorem gvarsV_readout_reflection (ro : Fin d → Bool) (hBP : BPLikeFeedback mat tr σ φ ψ μ S ro K)
    (n : ℕ) : ∀ᵐ q ∂(ivLaw M n μ S), ∀ j,
      gvarsV mat tr σ φ ψ n (fun l i => if ro i then -(q.1 l i) else q.1 l i) K q.2 j =
        flipB tr (gvarsV mat tr σ φ ψ n q.1 K q.2 j) := by
  sorry

/-- ZMoment expressed on the full row, including a terminal moment after the last multiplication. -/
theorem momLimV_eq_row_expect (hφ : JointPLV φ) (hψ : JointPLV ψ) {b : ℕ} (hb : b ≤ K) :
    α b = ∫ ξ, ψ b (fun t => α t) (rowPrefix hb (Z ξ)) ∂(stdPi (d + K)) := by
  sorry

/-- Every earlier opposite output has zero mixed moment with the new input under the limiting row law. -/
theorem opposite_output_input_zero (ro : Fin d → Bool) (hμ : ∀ i, ro i = true → μ i = 0)
    (hS : ∀ i j, ro i ≠ ro j → S i j = 0) (hφ : JointPLV φ) (hψ : JointPLV ψ)
    (hBP : BPLikeFeedback mat tr σ φ ψ μ S ro K) (i k : Fin K) (hik : i < k)
    (hm : mat i = mat k) (ht : tr i ≠ tr k) :
    (∫ ξ, Z ξ (Fin.natAdd d i) * X k (Z ξ) ∂(stdPi (d + K))) = 0 := by
  sorry

/-- The centered Gaussian hat of an original multiplication in the initial-vector encoding. -/
abbrev outputHat (k : Fin K) :=
  GenX.zHat (encMat mat d) (encTr tr d) (encSig σ d) (encPhi μ (CFC.sqrt S) φ)
    (encPsi μ (CFC.sqrt S) ψ) (d + K) (d + k.val)

/-- The scaled input used in the encoded normal equations is the user's Nonlin⁺ at its moment limits. -/
theorem encoded_xStar_eq (k : Fin K) (ξ : Fin (d + K) → ℝ) :
    GenX.xStar (encMat mat d) (encTr tr d) (encSig σ d) (encPsi μ (CFC.sqrt S) ψ)
      (φ := encPhi μ (CFC.sqrt S) φ) (d + K) (d + k.val) ξ = X k (Z ξ) := by
  sorry

local notation "H" => outputHat mat tr σ φ ψ μ S K

/-- The zero fit solves the square normal equations inductively, including at zero pivots. -/
theorem output_eq_hat_of_orthogonal (hφ : JointPLV φ)
    (hz : ∀ i k : Fin K, i < k → mat i = mat k → tr i ≠ tr k →
      (∫ ξ, Z ξ (Fin.natAdd d i) * X k (Z ξ) ∂(stdPi (d + K))) = 0) :
    ∀ (k : Fin K) ξ, Z ξ (Fin.natAdd d k) = H k ξ := by
  sorry

/-- The covariance cases of eqn:selfParamExtendedMuSigma [F:316-331] in the user's row coordinates. -/
structure ExtendedCovariance (a : ℕ → ℝ) (cov : Matrix (Fin (d + K)) (Fin (d + K)) ℝ) : Prop where
  psd : cov.PosSemidef
  inputs : ∀ i j : Fin d, cov (Fin.castAdd K i) (Fin.castAdd K j) = S i j
  mixed : ∀ (i : Fin d) (t : Fin K), cov (Fin.castAdd K i) (Fin.natAdd d t) = 0
  matmuls : ∀ i j : Fin K, cov (Fin.natAdd d i) (Fin.natAdd d j) = if mat i = mat j ∧ tr i = tr j then
    ∫ u, populationInput σ φ K a i u * populationInput σ φ K a j u ∂(ivRow (Fin.append μ 0) cov) else 0

private lemma output_hats_affine
    (hh : ∀ (k : Fin K) ξ, Z ξ (Fin.natAdd d k) = H k ξ) :
    ∃ B : Matrix (Fin (d + K)) (Fin (d + K)) ℝ,
      (∀ ξ, Z ξ = Fin.append μ 0 + B *ᵥ ξ) ∧
      (∀ i : Fin d, B (Fin.castAdd K i) = Fin.append ((CFC.sqrt S) i) (0 : Fin K → ℝ)) ∧
      ∀ (t : Fin K) (l : Fin d), B (Fin.natAdd d t) (Fin.castAdd K l) = 0 := by
  classical
  let c := cls (encMat mat d) (encTr tr d)
  let L := GenX.cholK (encMat mat d) (encTr tr d) (encSig σ d) (encPhi μ (CFC.sqrt S) φ)
    (encPsi μ (CFC.sqrt S) ψ) (d + K) (d + K)
  let P (t : Fin K) (s : Fin (d + K)) := if c s = c (d + t.val) then L (d + t.val) s else 0
  -- Stack the padded input square root above the class-restricted hat coefficients.
  let B : Matrix (Fin (d + K)) (Fin (d + K)) ℝ :=
    Fin.append (fun i : Fin d => Fin.append ((CFC.sqrt S) i) (0 : Fin K → ℝ)) P
  have hin (i : Fin d) : B (Fin.castAdd K i) = Fin.append ((CFC.sqrt S) i) (0 : Fin K → ℝ) :=
    Fin.append_left _ _ i
  have hout (t : Fin K) : B (Fin.natAdd d t) = P t := Fin.append_right _ _ t
  refine ⟨B, ?_, hin, ?_⟩
  · intro ξ
    funext a
    refine Fin.addCases (fun i => ?_) (fun t => ?_) a
    · simp only [zV_init, Pi.add_apply, Fin.append_left, Matrix.mulVec, dotProduct, hin,
        Fin.sum_univ_add, Fin.append_right, Pi.zero_apply, zero_mul, Finset.sum_const_zero, add_zero]
    · simpa only [hh, Pi.add_apply, Fin.append_right, Pi.zero_apply, zero_add, Matrix.mulVec,
        dotProduct, hout] using (show H t ξ = ∑ s, P t s * ξ s from rfl)
  · intro t l
    rw [hout]
    -- A seed label never occurs in the oriented class of a program output.
    exact if_neg (cls_fresh_ne mat tr l.isLt (Nat.le_add_right d t.val))

/-- An affine row of initial inputs and Gaussian hats has TP2's possibly singular Gaussian law. -/
theorem gaussian_law_of_output_hats
    (hh : ∀ (k : Fin K) ξ, Z ξ (Fin.natAdd d k) = H k ξ) :
    ∃ cov : Matrix (Fin (d + K)) (Fin (d + K)) ℝ, cov.PosSemidef ∧
      HasLaw Z (ivRow (Fin.append μ 0) cov) (stdPi (d + K)) := by
  obtain ⟨B, hB, _, _⟩ := output_hats_affine mat tr σ φ ψ μ S K hh
  let C := B * B.transpose
  have hC : C.PosSemidef := Blocks.posSemidef_mul_transpose B
  -- The factor B and the PSD square root of its Gram matrix induce the same centered law.
  have hlin : (stdPi (d + K)).map (fun ξ => B *ᵥ ξ) =
      (stdPi (d + K)).map (fun ξ => CFC.sqrt C *ᵥ ξ) :=
    Blocks.map_rows_eq B (CFC.sqrt C) (CLT.sqrt_mul_transpose hC).symm
  refine ⟨C, hC, ?_⟩
  rw [funext hB]
  refine ⟨(measurable_mulVec_add _ B).aemeasurable, ?_⟩
  rw [ivRow_eq]
  -- Translate both pushforwards by the prescribed mean, including the zero output means.
  let m := Fin.append μ (0 : Fin K → ℝ)
  have hshift := congrArg (fun ν : Measure (Fin (d + K) → ℝ) => ν.map (fun u => m + u)) hlin
  rw [Measure.map_map (measurable_const_add m) (Blocks.measurable_mulVec B),
    Measure.map_map (measurable_const_add m) (Blocks.measurable_mulVec (CFC.sqrt C))] at hshift
  exact hshift

/-- The encoded hat covariance gives exactly the input, mixed and same-orientation covariance blocks. -/
theorem extendedCovariance_of_output_hats (hS : S.PosSemidef) (hφ : JointPLV φ)
    (hh : ∀ (k : Fin K) ξ, Z ξ (Fin.natAdd d k) = H k ξ)
    {cov : Matrix (Fin (d + K)) (Fin (d + K)) ℝ} (hcov : cov.PosSemidef)
    (hlaw : HasLaw Z (ivRow (Fin.append μ 0) cov) (stdPi (d + K))) :
    ExtendedCovariance mat tr σ φ μ S K α cov := by
  classical
  let m := Fin.append μ (0 : Fin K → ℝ)
  -- Read the supplied covariance by testing the same centered product under both Gaussian laws.
  have hentry (a b : Fin (d + K)) :
      (∫ ξ, (Z ξ a - m a) * (Z ξ b - m b) ∂(stdPi (d + K))) = cov a b := by
    let f (u : Fin (d + K) → ℝ) := (u a - m a) * (u b - m b)
    have hf : Measurable f :=
      ((measurable_pi_apply a).sub_const (m a)).mul ((measurable_pi_apply b).sub_const (m b))
    calc
      _ = ∫ u, f u ∂(ivRow m cov) := hlaw.integral_comp hf.aestronglyMeasurable
      _ = ∫ ξ, (CFC.sqrt cov *ᵥ ξ) a * (CFC.sqrt cov *ᵥ ξ) b ∂(stdPi (d + K)) := by
        rw [ivRow_eq, integral_map (measurable_mulVec_add m _).aemeasurable hf.aestronglyMeasurable]
        simp only [f, Pi.add_apply, add_sub_cancel_left]
      _ = (CFC.sqrt cov * (CFC.sqrt cov).transpose) a b := integral_mv_mul (CFC.sqrt cov) a b
      _ = cov a b := congrArg (fun A : Matrix (Fin (d + K)) (Fin (d + K)) ℝ => A a b)
        (CLT.sqrt_mul_transpose hcov)
  obtain ⟨B, hB, hin, hzero⟩ := output_hats_affine mat tr σ φ ψ μ S K hh
  have hgram (a b : Fin (d + K)) : cov a b = ∑ s, B a s * B b s := by
    calc
      _ = ∫ ξ, (B *ᵥ ξ) a * (B *ᵥ ξ) b ∂(stdPi (d + K)) := by
        simpa only [m, hB, Pi.add_apply, add_sub_cancel_left] using (hentry a b).symm
      _ = _ := integral_mv_mul B a b
  refine ⟨hcov, ?_, ?_, ?_⟩
  · intro i j
    -- Only the first d columns contribute to the input Gram block.
    rw [hgram, Fin.sum_univ_add]
    simpa only [hin, Fin.append_left, Fin.append_right, Pi.zero_apply, mul_zero,
      Finset.sum_const_zero, add_zero, Matrix.mul_apply, Matrix.transpose_apply] using
      congrArg (fun A : Matrix (Fin d) (Fin d) ℝ => A i j) (CLT.sqrt_mul_transpose hS)
  · intro i t
    rw [hgram, Fin.sum_univ_add]
    simp only [hin, Fin.append_left, Fin.append_right, hzero, Pi.zero_apply, mul_zero,
      zero_mul, Finset.sum_const_zero, add_zero]
  · intro i j
    -- Removing the seed offset preserves equality of oriented matrix labels.
    have hclass : cls (encMat mat d) (encTr tr d) (d + i.val) =
        cls (encMat mat d) (encTr tr d) (d + j.val) ↔ mat i = mat j ∧ tr i = tr j := by
      rw [cls_eq_iff]
      simp only [encMat_ge mat (Nat.le_add_right d _), encTr_ge tr (Nat.le_add_right d _),
        Nat.add_sub_cancel_left, Fin.castAdd_inj]
    have hhat := GenX.zHat_cov (encMat mat d) (encTr tr d) (encSig σ d) (encPsi μ (CFC.sqrt S) ψ)
      (jointPL_encPhi μ (CFC.sqrt S) hφ) (Nat.add_lt_add_left i.isLt d)
      (Nat.add_lt_add_left j.isLt d)
    calc
      _ = ∫ ξ, H i ξ * H j ξ ∂(stdPi (d + K)) := by
        simpa only [m, Fin.append_right, Pi.zero_apply, sub_zero, hh] using
          (hentry (Fin.natAdd d i) (Fin.natAdd d j)).symm
      _ = _ := by
        apply hhat.trans
        by_cases h : mat i = mat j ∧ tr i = tr j
        · rw [if_pos (hclass.2 h), if_pos h]
          -- Decode the two frozen inputs before changing variables to the user row law.
          have hX (t : Fin K) : Measurable (X t) := by
            have hr : Measurable (rowPrefix (d := d) t.isLt.le) :=
              measurable_pi_iff.2 fun l =>
                measurable_pi_apply (Fin.castLE (Nat.add_le_add_left t.isLt.le d) l)
            have hm : Measurable (fun _ : Fin (d + K) → ℝ => fun b : Fin t.val => α b) := measurable_const
            exact ((measurable_of_jointPLV hφ t).comp (hm.prodMk hr)).const_mul (σ t)
          calc
            _ = ∫ ξ, X i (Z ξ) * X j (Z ξ) ∂(stdPi (d + K)) := by
              unfold GenX.gramG
              apply integral_congr_ae
              exact Filter.Eventually.of_forall fun ξ => congrArg₂ (· * ·)
                (encoded_xStar_eq mat tr σ φ ψ μ S K i ξ) (encoded_xStar_eq mat tr σ φ ψ μ S K j ξ)
            _ = _ := hlaw.integral_comp ((hX i).mul (hX j)).aestronglyMeasurable
        · rw [if_neg (mt hclass.1 h), if_neg h]

end TensorEngine.Programs.IV
