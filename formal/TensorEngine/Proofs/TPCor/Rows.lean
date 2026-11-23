import TensorEngine.Proofs.TPCor.GaussianInnovation
import TensorEngine.Proofs.NoRank.Initial.Program
import TensorEngine.Proofs.Programs.Initial.BPLike
import TensorEngine.Proofs.Programs.Measurable.Master
import TensorEngine.Proofs.Programs.Rate.CvI
import TensorEngine.Proofs.ProgramsAS.Coupling

open MeasureTheory Filter Topology
open scoped MatrixOrder

noncomputable section

namespace TensorEngine.TPCor

open Programs
open Programs.NoRank.Initial (Draw GaussianDraws)

/-- Moment-free instructions after inlining LinComb, with the joint Gaussian input row of TP1 [L:403]. -/
structure RowProgram (M d : ℕ) where
  /-- The last index is the virtual zero matrix of the IV evaluator. -/
  mat : ℕ → Fin (M + 1)
  tr : ℕ → Bool
  σ : ℕ → ℝ
  φ : (k : ℕ) → (Fin (d + k) → ℝ) → ℝ
  borel : ∀ k, Measurable (φ k)
  μ : Fin d → ℝ
  S : Matrix (Fin d) (Fin d) ℝ
  psd : S.PosSemidef

namespace RowProgram

variable {M d : ℕ} (P : RowProgram M d)

def scale (j : ℕ) : ℝ := if P.mat j = Fin.last M then 0 else P.σ j

abbrev row (k : ℕ) {n : ℕ} (q : Draw M d n) (i : Fin n) : Fin (d + k) → ℝ :=
  Fin.append (q.1 i) (IV.gvarsV P.mat P.tr P.scale (IV.liftV P.φ) IV.zeroV n q.1 k (NoRank.Initial.zeroExtend q.2) i)

abbrev gaussianRow (k : ℕ) :=
  IV.zBP P.mat P.tr P.scale P.φ P.μ (CFC.sqrt P.S) k

def meanTest {k : ℕ} (f : (Fin (d + k) → ℝ) → ℝ) : ℝ :=
  ∫ z, f (P.gaussianRow k z) ∂stdPi (d + k)

abbrev encodedLaw (k : ℕ) :=
  Programs.Measurable.limLaw (IV.encMat P.mat d) (IV.encTr P.tr d) (IV.encSig P.scale d)
    (IV.encPhiP P.μ (CFC.sqrt P.S) P.φ) (d + k)

def regressionMean {k : ℕ} (f : (Fin (d + k) → ℝ) → ℝ) : ℝ :=
  ∫ u, f (IV.encRow P.μ (CFC.sqrt P.S) u k) ∂P.encodedLaw k

def TestRate {k : ℕ} (f : (Fin (d + k) → ℝ) → ℝ) (c : ℝ) : Prop :=
  Rate.CvI Rate.InvSqRate (fun n => IV.ivLaw M n P.μ P.S) (fun n q => (∑ i, f (P.row k q i)) / n) c

/-- The fresh-matrix input encoding transports P76 Thm B to TP1's correlated initial vectors [L:403,490]. -/
theorem controlled_test_rate {k : ℕ} (htr : ∀ j < k, P.tr j = false)
    (hφ : ∀ j < k, Programs.Measurable.Controlled (P.φ j))
    {f : (Fin (d + k) → ℝ) → ℝ} (hm : Measurable f) (hf : Programs.Measurable.Controlled f) :
    P.TestRate f (P.regressionMean f) := by
  sorry

/-- P76 Thm A with the input-vector encoding of TP2 [F:191-214]. -/
theorem polynomial_test_rate {k : ℕ} (hφ : ∀ j < k, Programs.Measurable.PolyBounded (P.φ j))
    {f : (Fin (d + k) → ℝ) → ℝ} (hm : Measurable f) (hf : Programs.Measurable.PolyBounded f) :
    P.TestRate f (P.regressionMean f) := by
  sorry

/-- TP2 [F:157-165] with joint-flip parity and a centred readout block independent of the other inputs. -/
structure BackpropLike (ro : Fin d → Bool) (k : ℕ) : Prop where
  centered : ∀ i, ro i = true → P.μ i = 0
  independent : ∀ i j, ro i ≠ ro j → P.S i j = 0
  parity : IV.BPLikeV P.tr P.φ ro k

abbrev encMat := IV.encMat P.mat d
abbrev encTr := IV.encTr P.tr d
abbrev encScale := IV.encSig P.scale d
abbrev encGate := IV.encPhiP P.μ (CFC.sqrt P.S) P.φ

/-- Pulling a Borel gate back through the input factor preserves subquadratic growth (P76 (6.1)-(6.5)). -/
theorem encoded_moments {k : ℕ} (hφ : ∀ j < k, Programs.Measurable.Controlled (P.φ j)) :
    (∀ j, Measurable (P.encGate j)) ∧ ∀ j < d + k, ∀ t ≤ j,
      MemLp (inp P.encScale P.encGate j t) 2 (choleskyLaw P.encMat P.encTr P.encScale P.encGate j) := by
  sorry

theorem decode_measurable (k : ℕ) :
    Measurable (fun u : Fin (d + k) → ℝ => IV.encRow P.μ (CFC.sqrt P.S) u k) := by
  refine measurable_pi_iff.2 fun i => ?_
  obtain ⟨_, _, hpl⟩ := (IV.plx_encRow_self P.μ (CFC.sqrt P.S) k i).pl
  exact hpl.continuous.measurable

theorem decoded_gaussian (k : ℕ) (hm : ∀ j, Measurable (P.encGate j))
    (h₂ : ∀ j < d + k, ∀ t ≤ j,
      MemLp (inp P.encScale P.encGate j t) 2 (choleskyLaw P.encMat P.encTr P.encScale P.encGate j))
    (ho : ∀ j < d + k, OppositeOrthogonal P.encMat P.encTr P.encScale P.encGate j) :
    (P.encodedLaw k).map (fun u => IV.encRow P.μ (CFC.sqrt P.S) u k) =
      (stdPi (d + k)).map (P.gaussianRow k) := by
  have h := regression_law_eq_cholesky P.encMat P.encTr P.encScale P.encGate hm (d + k)
    h₂ ho
  unfold encodedLaw
  rw [h]
  unfold choleskyLaw
  exact Measure.map_map (P.decode_measurable k) (continuous_mv _).measurable

/-- The forward regression recursion is the Cholesky Gaussian recursion, including zero pivots (P76 (6.6), TP1 [L:466]). -/
theorem forward_row_law {k : ℕ} (htr : ∀ j < k, P.tr j = false)
    (hφ : ∀ j < k, Programs.Measurable.Controlled (P.φ j)) :
    (P.encodedLaw k).map (fun u => IV.encRow P.μ (CFC.sqrt P.S) u k) =
      (stdPi (d + k)).map (P.gaussianRow k) := by
  obtain ⟨hm, h₂⟩ := P.encoded_moments hφ
  apply P.decoded_gaussian k hm h₂
  have htr' (j : ℕ) (hj : j < d + k) : P.encTr j = false := by
    by_cases h : j < d
    · exact IV.encTr_lt P.tr h
    · exact (IV.encTr_ge P.tr (show d ≤ j by omega)).trans (htr _ (by omega))
  intro j hj t ht
  obtain ⟨htj, he, _⟩ := Programs.Measurable.mem_retained_iff.mp ht
  rw [cls_fwd P.encMat P.encTr (htr' t (htj.trans hj))] at he
  have hop : oppClass P.encMat P.encTr j = bClass (P.encMat j) := by simp [oppClass, htr' j hj]
  exact (fClass_ne_bClass _ _ (he.trans hop)).elim

theorem polynomial_controlled {j : ℕ} {f : (Fin j → ℝ) → ℝ} (hf : Programs.Measurable.PolyBounded f) :
    Programs.Measurable.Controlled f := by
  obtain ⟨A, hA, p, hp⟩ := hf.exists_nonneg
  refine ⟨A, (p : ℝ), 1, zero_lt_one, one_lt_two, fun u => ?_⟩
  rw [Real.rpow_one]
  have hexp : 1 + ‖u‖ ≤ Real.exp ‖u‖ := by linarith only [Real.add_one_le_exp ‖u‖]
  calc
    |f u| ≤ A * (1 + ‖u‖) ^ p := hp u
    _ ≤ A * (Real.exp ‖u‖) ^ p :=
      mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (add_nonneg zero_le_one (norm_nonneg u)) hexp p) hA
    _ = A * Real.exp ((p : ℝ) * ‖u‖) := by rw [Real.exp_nat_mul]

/-- The affine input decoding has a uniform linear growth bound. -/
private lemma encRow_one_add_norm_bound (μ : Fin d → ℝ) (A : Matrix (Fin d) (Fin d) ℝ) (j : ℕ) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ u : Fin (d + j) → ℝ, 1 + ‖IV.encRow μ A u j‖ ≤ C * (1 + ‖u‖) := by
  let B : ℝ := ∑ i : Fin d, ∑ l : Fin d, |A i l|
  have hB : 0 ≤ B := Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun l _ => abs_nonneg (A i l)
  refine ⟨2 + ‖μ‖ + B, by linarith only [norm_nonneg μ, hB], fun u => ?_⟩
  have hr : 0 ≤ ‖u‖ := norm_nonneg u
  have heg (s : ℕ) : ‖eg u s‖ ≤ ‖u‖ := by
    unfold eg
    split_ifs
    · exact norm_le_pi_norm u _
    · rw [norm_zero]
      exact hr
  let v : Fin d → ℝ := fun l => eg u l
  have hv : ‖v‖ ≤ ‖u‖ := (pi_norm_le_iff_of_nonneg hr).2 fun l => heg l
  have hmv : ‖mv A v‖ ≤ B * ‖u‖ := (norm_mv_le A v).trans (mul_le_mul_of_nonneg_left hv hB)
  have hdecode : ‖IV.encRow μ A u j‖ ≤ ‖μ‖ + B * ‖u‖ + ‖u‖ := by
    have hBr : 0 ≤ B * ‖u‖ := mul_nonneg hB hr
    refine (pi_norm_le_iff_of_nonneg (add_nonneg (add_nonneg (norm_nonneg μ) hBr) hr)).2 fun i => ?_
    by_cases hi : (i : ℕ) < d
    · rw [IV.encRow, dif_pos hi]
      change ‖μ ⟨i, hi⟩ + mv A v ⟨i, hi⟩‖ ≤ _
      calc
        ‖μ ⟨i, hi⟩ + mv A v ⟨i, hi⟩‖ ≤ ‖μ ⟨i, hi⟩‖ + ‖mv A v ⟨i, hi⟩‖ := norm_add_le _ _
        _ ≤ ‖μ‖ + B * ‖u‖ :=
          add_le_add (norm_le_pi_norm μ _) ((norm_le_pi_norm (mv A v) _).trans hmv)
        _ ≤ ‖μ‖ + B * ‖u‖ + ‖u‖ := le_add_of_nonneg_right hr
    · rw [IV.encRow, dif_neg hi]
      exact (heg i).trans (le_add_of_nonneg_left (add_nonneg (norm_nonneg μ) hBr))
  nlinarith only [hdecode, hB, hr, mul_nonneg (norm_nonneg μ) hr]

theorem encoded_polynomial {k : ℕ} (hφ : ∀ j < k, Programs.Measurable.PolyBounded (P.φ j)) :
    ∀ j < d + k, Programs.Measurable.PolyBounded (P.encGate j) := by
  intro j hj
  by_cases hd : d ≤ j
  · obtain ⟨t, rfl⟩ := Nat.exists_eq_add_of_le hd
    obtain ⟨A, hA, p, hp⟩ := (hφ t (by omega)).exists_nonneg
    obtain ⟨C, _, hC⟩ := encRow_one_add_norm_bound P.μ (CFC.sqrt P.S) t
    refine ⟨A * C ^ p, p, fun u => ?_⟩
    change |IV.encPhiP P.μ (CFC.sqrt P.S) P.φ (d + t) u| ≤ _
    rw [IV.encPhiP_add]
    calc
      |P.φ t (IV.encRow P.μ (CFC.sqrt P.S) u t)| ≤ A * (1 + ‖IV.encRow P.μ (CFC.sqrt P.S) u t‖) ^ p := hp _
      _ ≤ A * (C * (1 + ‖u‖)) ^ p :=
        mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (add_nonneg zero_le_one (norm_nonneg _)) (hC u) p) hA
      _ = (A * C ^ p) * (1 + ‖u‖) ^ p := by rw [mul_pow, mul_assoc]
  · simpa only [encGate, IV.encPhiP, if_neg hd] using
      (Programs.Measurable.PolyBounded.const (k := j) (1 : ℝ))

/-- Joint sign symmetry kills the opposite-orientation regression in TP2's Gaussian recursion [F:179-189]. -/
theorem backprop_row_law {k : ℕ} (hφ : ∀ j < k, Programs.Measurable.PolyBounded (P.φ j))
    {ro : Fin d → Bool} (hb : P.BackpropLike ro k) :
    (P.encodedLaw k).map (fun u => IV.encRow P.μ (CFC.sqrt P.S) u k) =
      (stdPi (d + k)).map (P.gaussianRow k) := by
  obtain ⟨hm, h₂⟩ := P.encoded_moments (fun j hj => polynomial_controlled (hφ j hj))
  have hB := IV.bplike_enc P.mat P.tr P.φ hb.centered (IV.sqrt_block ro hb.independent) hb.parity
  apply P.decoded_gaussian k hm h₂
  intro j hj
  exact opposite_orthogonal_of_parity P.encMat P.encTr P.encScale P.encGate hm
    (fun t ht => P.encoded_polynomial hφ t (ht.trans_lt hj)) (IV.encRd ro) (fun t ht => hB t (lt_of_lt_of_le ht hj))

theorem regressionMean_eq {k : ℕ} {f : (Fin (d + k) → ℝ) → ℝ} (hf : Measurable f)
    (h : (P.encodedLaw k).map (fun u => IV.encRow P.μ (CFC.sqrt P.S) u k) =
      (stdPi (d + k)).map (P.gaussianRow k)) : P.regressionMean f = P.meanTest f := by
  have hm : Measurable (P.gaussianRow k) := (P.decode_measurable k).comp (continuous_mv _).measurable
  unfold regressionMean meanTest
  rw [← integral_map (P.decode_measurable k).aemeasurable hf.aestronglyMeasurable, h,
    integral_map hm.aemeasurable hf.aestronglyMeasurable]

theorem testRate_ae {k : ℕ} {f : (Fin (d + k) → ℝ) → ℝ} {c : ℝ} (h : P.TestRate f c)
    {Ω : Type*} [MeasurableSpace Ω] (ν : Measure Ω) (q : ∀ n, Ω → Draw M d n)
    (hq : GaussianDraws (fun _ => ν) P.μ P.S q) :
    ∀ᵐ ω ∂ν, Tendsto (fun n => (∑ i, f (P.row k (q n ω) i)) / n) atTop (𝓝 c) :=
  ProgramsAS.ae_tendsto_of_summable (fun ε hε =>
    Rate.invSq_summable (fun _ => prob_le_one) (h ε hε)) ν q hq.measurable hq.law

end RowProgram

end TensorEngine.TPCor
