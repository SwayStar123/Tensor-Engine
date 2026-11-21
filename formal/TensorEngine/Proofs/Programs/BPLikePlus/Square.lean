import Mathlib.Probability.HasLaw
import TensorEngine.Proofs.Blocks.GaussRows
import TensorEngine.Proofs.CLT.GaussianMatrix
import TensorEngine.Proofs.ProgramsAS.Initial
import TensorEngine.Proofs.Programs.General.X.MZdotId
import TensorEngine.Proofs.Programs.Muon.TauGen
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
  let A := CFC.sqrt S
  let m : Fin (d + b) → ℝ :=
    fun c => GenX.pg (thetaV mat tr σ φ ψ μ A K (d + b)) 4 c c
  -- Encoding shifts each earlier scalar t to register d + t.
  have hm : (fun t : Fin b => eg m (d + t.val)) = fun t : Fin b => α t := by
    funext t
    have ht : d + t.val < d + b := Nat.add_lt_add_left t.isLt d
    rw [eg, dif_pos ht]
    exact GenX.momStar_eq (encMat mat d) (encTr tr d) (encSig σ d)
      (encPhi μ A φ) (encPsi μ A ψ) (K := d + K) ht
  -- With m fixed, the encoded moment is a continuous test of the stage row.
  obtain ⟨L, p, htest⟩ := (jointPL_encPsi μ A hψ).pl_moments (d + b) m
  have hle : d + b ≤ d + K := Nat.add_le_add_left hb d
  -- The stage integral equals the full-row prefix integral, including at b = K.
  have hstage := GenX.Muon.integral_stage (encMat mat d) (encTr tr d) (encSig σ d)
    (encPsi μ A ψ) (jointPL_encPhi μ A hφ) (d + K) (d + b)
    (encPsi μ A ψ (d + b) m) htest.continuous (d + K) hle
  refine hstage.symm.trans ?_
  -- Decoding the restricted row gives the prefix of the decoded row.
  apply integral_congr_ae
  refine Filter.Eventually.of_forall fun ξ => ?_
  rw [encPsi_add, hm, encRow_castLE]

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
