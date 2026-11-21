import Mathlib.Probability.HasLaw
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
  classical
  let reflect (u : Fin d → ℝ) (i : Fin d) := if ro i then -u i else u i
  let affine (u : Fin d → ℝ) := μ + CFC.sqrt S *ᵥ u
  have hstd : MeasurePreserving reflect (stdPi d) (stdPi d) := by
    simpa [reflect, flipA] using
      flipA_measurePreserving (univ.filter fun i : Fin d => ro i = true)
  have ha : Measurable affine := measurable_mulVec_add μ (CFC.sqrt S)
  -- At the empty program prefix, the encoded row is exactly the affine input row.
  have hcomm : reflect ∘ affine = affine ∘ reflect := by
    funext u i
    have h := congrFun (encRow_flip (fun _ => false) μ hμ (sqrt_block ro hS) u 0)
      (Fin.castAdd 0 i)
    simpa [reflect, affine, Function.comp_apply, encRow, flipB, oddV, eg, Matrix.mulVec,
      dotProduct] using h.symm
  -- Push the standard Gaussian reflection through the affine map.
  have hrow : MeasurePreserving reflect (ivRow μ S) (ivRow μ S) := by
    refine ⟨hstd.measurable, ?_⟩
    rw [ivRow_eq]
    change ((stdPi d).map affine).map reflect = (stdPi d).map affine
    rw [Measure.map_map hstd.measurable ha, hcomm, ← Measure.map_map ha hstd.measurable, hstd.map_eq]
  -- Take the product over the sampled rows and the identity on the weights.
  letI : IsProbabilityMeasure (ivRow μ S) := by
    unfold ivRow
    infer_instance
  have hrows := measurePreserving_pi (fun _ : Fin n => ivRow μ S) (fun _ : Fin n => ivRow μ S)
    (fun _ : Fin n => hrow)
  exact hrows.prod (MeasurePreserving.id (matsLaw M n))

/-- A matrix output acquires its orientation sign when the sampled readouts are reflected. -/
theorem gvarsV_readout_reflection (ro : Fin d → Bool) (hBP : BPLikeFeedback mat tr σ φ ψ μ S ro K)
    (n : ℕ) : ∀ᵐ q ∂(ivLaw M n μ S), ∀ j,
      gvarsV mat tr σ φ ψ n (fun l i => if ro i then -(q.1 l i) else q.1 l i) K q.2 j =
        flipB tr (gvarsV mat tr σ φ ψ n q.1 K q.2 j) := by
  induction K with
  | zero => exact Filter.Eventually.of_forall fun _ _ => funext fun i => Fin.elim0 i
  | succ k ih =>
    -- Intersect the prefix event with parity of the input to this multiplication.
    have hprev := ih (fun t ht => hBP t (Nat.lt_succ_of_lt ht))
    filter_upwards [hprev, hBP k (Nat.lt_succ_self k) n] with q hrow hin
    dsimp only at hin
    intro j
    funext s
    refine Fin.lastCases ?_ (fun t => ?_) s
    · -- The forward input is fixed, and the negative transposed input negates the sum.
      simp only [gvarsV, flipB, Fin.snoc_last, Fin.val_last]
      cases ht : tr k with
      | false => simp [ht, Ops.linear_apply, hin, pm]
      | true => simp [ht, Ops.linearT_apply, hin, pm, Finset.sum_neg_distrib]
    · simpa only [gvarsV, flipB, Fin.snoc_castSucc, Fin.val_castSucc] using congrFun (hrow j) t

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

/-- An affine row of initial inputs and Gaussian hats has TP2's possibly singular Gaussian law. -/
theorem gaussian_law_of_output_hats
    (hh : ∀ (k : Fin K) ξ, Z ξ (Fin.natAdd d k) = H k ξ) :
    ∃ cov : Matrix (Fin (d + K)) (Fin (d + K)) ℝ, cov.PosSemidef ∧
      HasLaw Z (ivRow (Fin.append μ 0) cov) (stdPi (d + K)) := by
  sorry

/-- The encoded hat covariance gives exactly the input, mixed and same-orientation covariance blocks. -/
theorem extendedCovariance_of_output_hats (hS : S.PosSemidef) (hφ : JointPLV φ)
    (hh : ∀ (k : Fin K) ξ, Z ξ (Fin.natAdd d k) = H k ξ)
    {cov : Matrix (Fin (d + K)) (Fin (d + K)) ℝ} (hcov : cov.PosSemidef)
    (hlaw : HasLaw Z (ivRow (Fin.append μ 0) cov) (stdPi (d + K))) :
    ExtendedCovariance mat tr σ φ μ S K α cov := by
  sorry

end TensorEngine.Programs.IV
