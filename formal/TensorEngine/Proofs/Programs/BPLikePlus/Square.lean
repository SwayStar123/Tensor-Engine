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

private lemma inpV_signed {ro : Fin d → Bool} {scalarOdd : ℕ → Bool} {K k n : ℕ}
    (hp : SignedMomentFeedback (width := fun a => d + a) φ ψ (oddV ro tr) scalarOdd tr K)
    (hk : k < K) {V V' : Fin n → Fin d → ℝ} {G G' : Fin n → Fin k → ℝ}
    (hV : ∀ j i, V' j i = if ro i then -V j i else V j i)
    (hG : ∀ j (t : Fin k), G' j t = pm (tr t) * G j t) (j : Fin n) :
    inpV σ φ ψ V' G' j = pm (tr k) * inpV σ φ ψ V G j := by
  -- An appended prefix flips its initial coordinates by ro and its outputs by tr.
  have hrow (b : ℕ) (hb : b ≤ k) (l : Fin n) :
      Fin.append (V' l) (fun t : Fin b => G' l (Fin.castLE hb t)) =
        flipB (oddV ro tr) (Fin.append (V l) (fun t : Fin b => G l (Fin.castLE hb t))) := by
    funext i
    refine Fin.addCases (fun u => ?_) (fun t => ?_) i
    · simpa [flipB, oddV, u.isLt] using hV l u
    · have hodd : oddV ro tr (d + (t : ℕ)) = tr t := by
        rw [oddV, dif_neg (by omega), Nat.add_sub_cancel_left]
      simpa only [Fin.append_right, flipB_apply, Fin.val_natAdd, hodd] using hG l (Fin.castLE hb t)
  -- Recompute each scalar from its signed predecessors on the same fixed history.
  have hm (b : ℕ) : b < k → momV ψ V' G' b = pm (scalarOdd b) * momV ψ V G b := by
    induction b using Nat.strong_induction_on with
    | _ b ih =>
      intro hb
      have hprev : (fun t : Fin b => momV ψ V' G' t) =
          flipB scalarOdd (fun t : Fin b => momV ψ V G t) := by
        funext t
        rw [flipB_apply]
        exact ih t t.isLt (t.isLt.trans hb)
      rw [momV_eq V' G' b, momV_eq V G b, dif_pos hb.le, dif_pos hb.le]
      simp only [hprev, hrow b hb.le, hp.2 b (hb.trans hk), ← Finset.mul_sum, mul_div_assoc]
  have hregs : (fun b : Fin k => momV ψ V' G' b) = flipB scalarOdd (fun b : Fin k => momV ψ V G b) := by
    funext b
    rw [flipB_apply]
    exact hm b b.isLt
  have hfull : Fin.append (V' j) (G' j) = flipB (oddV ro tr) (Fin.append (V j) (G j)) :=
    hrow k le_rfl j
  unfold inpV
  rw [hregs, hfull, hp.1 k hk]
  exact mul_left_comm _ _ _

/-- Signed Nonlin⁺ and Moment maps give the semantic parity on the actual run. -/
theorem bplikeFeedback_of_signed (μ : Fin d → ℝ) (S : Matrix (Fin d) (Fin d) ℝ)
    (ro : Fin d → Bool) (scalarOdd : ℕ → Bool) (K : ℕ)
    (hp : SignedMomentFeedback (width := fun k => d + k) φ ψ (oddV ro tr) scalarOdd tr K) :
    BPLikeFeedback mat tr σ φ ψ μ S ro K := by
  intro k hk n
  apply Filter.Eventually.of_forall
  intro q
  let V' (j : Fin n) (i : Fin d) := if ro i then -(q.1 j i) else q.1 j i
  have hV (j : Fin n) (i : Fin d) : V' j i = if ro i then -(q.1 j i) else q.1 j i := rfl
  have hrun (a : ℕ) : a ≤ k → ∀ (j : Fin n) (t : Fin a),
      gvarsV mat tr σ φ ψ n V' a q.2 j t = pm (tr t) * gvarsV mat tr σ φ ψ n q.1 a q.2 j t := by
    induction a with
    | zero => exact fun _ _ t => t.elim0
    | succ a ih =>
      intro ha j t
      have ha' : a < k := ha
      have hprefix := ih ha'.le
      refine Fin.lastCases ?_ (fun u => ?_) t
      · -- The same matrix acts on the signed input in both runs.
        have hx := funext (inpV_signed tr σ φ ψ hp (ha'.trans hk) hV hprefix)
        simp only [gvarsV, Fin.snoc_last, Fin.val_last]
        rw [hx]
        cases ht : tr a with
        | false => simp [pm]
        | true => exact Ops.linearT_smul _ _ _ _ j
      · simpa only [gvarsV, Fin.snoc_castSucc, Fin.val_castSucc] using hprefix j u
  exact inpV_signed tr σ φ ψ hp hk hV (hrun k le_rfl)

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
  have hk : d + k.val ≤ d + K := Nat.add_le_add_left k.isLt.le d
  let θ := thetaV mat tr σ φ ψ μ (CFC.sqrt S) K (d + K)
  -- Register d + b stores the Gaussian expectation defining the user's b-th moment.
  have hm : (fun b : Fin k.val => eg (fun i : Fin (d + k.val) => GenX.pg θ 4 i i) (d + b.val)) =
      fun b : Fin k.val => α b := by
    funext b
    have hb : d + b.val < d + k.val := Nat.add_lt_add_left b.isLt d
    rw [eg, dif_pos hb]
    exact GenX.momStar_eq (encMat mat d) (encTr tr d) (encSig σ d)
      (encPhi μ (CFC.sqrt S) φ) (encPsi μ (CFC.sqrt S) ψ) (K := d + K) (hb.trans_le hk)
  -- Restricting the affine row commutes with reading the first d + k coordinates.
  unfold populationInput rowPrefix zV
  rw [GenX.xStar, GenX.inpM, dif_pos hk, encSig_add, encPhi_add, encRow_castLE, hm]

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
