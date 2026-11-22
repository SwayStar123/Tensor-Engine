import Mathlib.Algebra.MvPolynomial.PDeriv
import Mathlib.MeasureTheory.Function.LpSeminorm.LpNorm
import Mathlib.Probability.Distributions.Gaussian.Multivariate
import TensorEngine.Proofs.Poincare.Smooth
import TensorEngine.Proofs.Programs.ClipMom.Seed
import TensorEngine.Proofs.Programs.Measurable.Moments
import TensorEngine.Proofs.Programs.Stein
import TensorEngine.Proofs.Programs.Training.LocPoly
import Mathlib.Analysis.Convex.Integral
import Mathlib.Analysis.Convex.SpecificFunctions.Basic
import Mathlib.Probability.Distributions.Gaussian.Fernique
import Mathlib.Probability.Moments.SubGaussian
import TensorEngine.Proofs.Poincare.Mollify
import TensorEngine.Proofs.Poincare.StdGaussian
import TensorEngine.Proofs.Programs.Stability.Basic
import TensorEngine.Proofs.Programs.Stability.Defs
import TensorEngine.Proofs.Programs.Stability.OpNorm
import TensorEngine.Proofs.Programs.Univ.Cavity.Defs
import TensorEngine.Proofs.ProgramsAS.DistMoment
import TensorEngine.Proofs.ReadoutL2.SharedMatrix
import Mathlib.Analysis.CStarAlgebra.Matrix
import Mathlib.Analysis.SpecificLimits.Basic
import TensorEngine.Proofs.DepthRay.DriftHalf
import TensorEngine.Proofs.Programs.Rate.Ideal
import TensorEngine.Proofs.ProgramsAS.Coupling
import TensorEngine.Proofs.TPCor.RMT.Moments
import TensorEngine.Proofs.UniformInTime.Event
import TensorEngine.Proofs.VardimReal.UniformMoments

open MeasureTheory Filter
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.TPCor.RMT

open DepthRay.DriftHalf (Mom MomM)

/-- A real Gaussian generator in either orientation, or a member of one external algebra. -/
inductive Letter (M D : ℕ) where
  | weight (w : Fin M) (transpose : Bool)
  | external (d : Fin D)
  deriving DecidableEq

def Letter.eval {M D n : ℕ} (W : Fin M → Square n) (B : Fin D → Square n) :
    Letter M D → Square n
  | .weight w tr => if tr then (W w).conjTranspose else W w
  | .external d => B d

def wordTrace {M D n : ℕ} (v : List (Letter M D)) (W : Fin M → Square n)
    (B : Fin D → Square n) : ℝ := normalizedTrace ((v.map (Letter.eval W B)).prod)

private def opposite {M D : ℕ} (w : Fin M) (tr : Bool) : Letter M D → Bool
  | .weight w' tr' => decide (w = w' ∧ tr ≠ tr')
  | .external _ => false

/-- A matched circular pair splits a trace in two. External letters retain their order on each face. -/
def planar {M D n : ℕ} (B : Fin D → Square n) :
    ℕ → Square n → List (Letter M D) → ℝ
  | 0, A, [] => normalizedTrace A
  | 0, _, _ :: _ => 0
  | t + 1, A, [] => normalizedTrace A
  | t + 1, A, .external d :: v => planar B t (A * B d) v
  | t + 1, A, .weight w tr :: v =>
    ∑ j : Fin v.length, if opposite w tr (v.get j) then
      planar B t 1 (v.take j.val) * planar B t A (v.drop (j.val + 1)) else 0

def planarTrace {M D n : ℕ} (v : List (Letter M D)) (B : Fin D → Square n) : ℝ :=
  planar B v.length 1 v

variable {M D : ℕ}

def wordMean {n : ℕ} (v : List (Letter M D)) (B : Fin D → Square n) : ℝ :=
  ∫ G, wordTrace v (gaussianFamily G) B ∂(Programs.matsLaw M n)

/-- Polynomials in the flattened standard Gaussian coordinates. -/
private abbrev EntryPoly (q : ℕ) := MvPolynomial (Fin q) ℝ

/-- Polynomial tests and their formal partials lie in the domain of Gaussian Poincaré. -/
private lemma entryPoly_regular {q : ℕ} (p : EntryPoly q) :
    ContDiff ℝ 1 (fun x => MvPolynomial.eval x p) ∧
      Programs.Measurable.PolyBounded (fun x => MvPolynomial.eval x p) := by
  induction p using MvPolynomial.induction_on with
  | C a =>
    simpa using And.intro (contDiff_const (c := a) (E := Fin q → ℝ) (𝕜 := ℝ) (n := 1))
      (Programs.Measurable.PolyBounded.const (k := q) a)
  | add p r hp hr => simpa using And.intro (hp.1.add hr.1) (hp.2.add hr.2)
  | mul_X p j hp =>
    have hj : Programs.Measurable.PolyBounded (fun x : Fin q → ℝ => x j) :=
      ⟨1, 1, fun x => by
        simpa [Real.norm_eq_abs] using (norm_le_pi_norm x j).trans (le_add_of_nonneg_left zero_le_one)⟩
    simpa using And.intro (hp.1.mul (contDiff_apply ℝ ℝ j)) (hp.2.mul hj)

/-- Coordinate differentiation commutes with evaluation of a matrix-entry polynomial. -/
private lemma entryPoly_partial {q : ℕ} (p : EntryPoly q) (j : Fin q) (x : Fin q → ℝ) :
    Poincare.coordPartial (fun y => MvPolynomial.eval y p) j x =
      MvPolynomial.eval x (MvPolynomial.pderiv j p) := by
  classical
  unfold Poincare.coordPartial
  induction p using MvPolynomial.induction_on with
  | C a => simp [MvPolynomial.pderiv_C]
  | add p r hp hr =>
    simp only [map_add, fderiv_fun_add ((entryPoly_regular p).1.differentiable_one x)
      ((entryPoly_regular r).1.differentiable_one x), ContinuousLinearMap.add_apply, hp, hr]
  | mul_X p i hp =>
    simp only [MvPolynomial.pderiv_mul, map_add, map_mul, MvPolynomial.eval_X,
      fderiv_fun_mul ((entryPoly_regular p).1.differentiable_one x)
        (hasFDerivAt_apply (𝕜 := ℝ) i x).differentiableAt,
      (hasFDerivAt_apply (𝕜 := ℝ) i x).fderiv, ContinuousLinearMap.add_apply,
      ContinuousLinearMap.smul_apply, ContinuousLinearMap.proj_apply, smul_eq_mul, hp]
    by_cases h : j = i <;> simp [h, Pi.single_apply, eq_comm, mul_comm, add_comm]

/-- All polynomial coordinates have a Gaussian second moment. -/
private lemma entryPoly_memLp {q : ℕ} (p : EntryPoly q) :
    MemLp (fun x => MvPolynomial.eval x p) 2 (Programs.stdPi q) := by
  obtain ⟨hc, hp⟩ := entryPoly_regular p
  obtain ⟨C, hC, d, hd⟩ := hp.exists_nonneg
  exact Programs.Training.memLp_of_pow_bound hc.continuous.measurable.aestronglyMeasurable hC d hd

/-- Reindexing the raw triples puts the independent entries in the standard Gaussian chart. -/
private def entryChart (M n : ℕ) :=
  MeasurableEquiv.piCongrLeft (fun _ : Programs.Idx M n => ℝ) (Fintype.equivFin _).symm

/-- A raw coordinate reads its flattened Gaussian entry. -/
private lemma entryChart_apply {n : ℕ} (x) (i : Programs.Idx M n) :
    entryChart M n x i = x (Fintype.equivFin _ i) := by
  rw [entryChart, MeasurableEquiv.coe_piCongrLeft]
  simp [Equiv.piCongrLeft_apply_eq_cast]

/-- Relabeling entries preserves their joint product law. -/
private lemma entryChart_law (M n : ℕ) : MeasurePreserving (entryChart M n)
    (Programs.stdPi (Fintype.card (Programs.Idx M n))) (Programs.matsLaw M n) :=
  measurePreserving_piCongrLeft (fun _ : Programs.Idx M n => ProbabilityTheory.gaussianReal 0 1)
    (Fintype.equivFin _).symm

/-- Work in the polynomial ring before substituting a Gaussian draw. -/
private def polyLetter {n : ℕ} (B : Fin D → Square n) (l : Letter M D) :
    Matrix (Fin n) (Fin n) (EntryPoly (Fintype.card (Programs.Idx M n))) :=
  match l with
  | .external d => (B d).map MvPolynomial.C
  | .weight w t => Matrix.of fun i j => MvPolynomial.C ((Real.sqrt n)⁻¹) *
      MvPolynomial.X (Fintype.equivFin _ (if t then (w, j, i) else (w, i, j)))

/-- Multiply symbolic letters in their original order. -/
private abbrev polyProduct {n : ℕ} (B : Fin D → Square n) (v : List (Letter M D)) :=
  (v.map (polyLetter B)).prod

/-- Include the width normalization before integrating. -/
private abbrev polyTrace {n : ℕ} (B : Fin D → Square n) (v : List (Letter M D)) :=
  MvPolynomial.C ((n : ℝ)⁻¹) * (polyProduct B v).trace

/-- Substitution recovers the matrix product on the same draw. -/
private lemma eval_polyProduct {n : ℕ} (B : Fin D → Square n) (v : List (Letter M D)) (x) :
    (MvPolynomial.eval x).mapMatrix (polyProduct B v) =
      (v.map (Letter.eval (gaussianFamily (entryChart M n x)) B)).prod := by
  induction v with
  | nil => simp [polyProduct]
  | cons l v ih =>
    change (MvPolynomial.eval x).mapMatrix (polyLetter B l * polyProduct B v) = _
    rw [map_mul, ih, List.map_cons, List.prod_cons]
    congr 1
    ext i j
    cases l with
    | external d => simp [polyLetter, Letter.eval]
    | weight w t =>
      cases t <;> simp [polyLetter, Letter.eval, gaussianFamily, Programs.blk, entryChart_apply]

/-- The symbolic trace evaluates to the trace used in the limit statement. -/
private lemma eval_polyTrace {n : ℕ} (B : Fin D → Square n) (v : List (Letter M D)) (x) :
    MvPolynomial.eval x (polyTrace B v) = wordTrace v (gaussianFamily (entryChart M n x)) B := by
  rw [polyTrace, map_mul, MvPolynomial.eval_C, AddMonoidHom.map_trace]
  unfold wordTrace normalizedTrace
  change (n : ℝ)⁻¹ * ((MvPolynomial.eval x).mapMatrix (polyProduct B v)).trace = _
  rw [eval_polyProduct, div_eq_inv_mul]

/-- A matrix product has one insertion term for each differentiated letter. -/
private lemma partial_polyProduct {n : ℕ} (B : Fin D → Square n) (v : List (Letter M D)) (h) :
    (polyProduct B v).map (MvPolynomial.pderiv h) =
      ∑ j : Fin v.length, polyProduct B (v.take j.val) *
        (polyLetter B (v.get j)).map (MvPolynomial.pderiv h) *
        polyProduct B (v.drop (j.val + 1)) := by
  classical
  induction v with
  | nil =>
    apply Matrix.ext
    intro i j
    by_cases hij : i = j <;> simp [polyProduct, Matrix.one_apply, hij, MvPolynomial.pderiv_one]
  | cons l v ih =>
    have prodRule (A T : Matrix (Fin n) (Fin n) (EntryPoly (Fintype.card (Programs.Idx M n)))) :
        (A * T).map (MvPolynomial.pderiv h) =
          A.map (MvPolynomial.pderiv h) * T + A * T.map (MvPolynomial.pderiv h) := by
      apply Matrix.ext
      intro i j
      simp [Matrix.mul_apply, MvPolynomial.pderiv_mul, Finset.sum_add_distrib]
      rw [add_comm]
      congr 1
      exact Finset.sum_congr rfl fun _ _ => mul_comm _ _
    rw [show polyProduct B (l :: v) = polyLetter B l * polyProduct B v from rfl, prodRule, ih,
      Finset.mul_sum]
    erw [Fin.sum_univ_succ]
    simp [polyProduct, mul_assoc]

open scoped Matrix.Norms.L2Operator

/-- Transfer the common Gaussian operator moment bound to the raw square matrix law. -/
private lemma operator_majorant (M : ℕ) (R : ℝ) (k : ℕ) :
    ∃ K : ℝ, ∀ n : ℕ, ∃ H : (Programs.Idx M (n + 1) → ℝ) → ℝ,
      (∀ G, 1 ≤ H G ∧ |R| ≤ H G ∧ ∀ w, ‖gaussianFamily G w‖ ≤ H G) ∧
      Integrable (fun G => H G ^ (2 * (k + 1))) (Programs.matsLaw M (n + 1)) ∧
      (∫ G, H G ^ (2 * (k + 1)) ∂Programs.matsLaw M (n + 1)) ≤ K := by
  classical
  let c := 1 + |R|
  have hc : 0 ≤ c := add_nonneg zero_le_one (abs_nonneg _)
  cases M with
  | zero =>
    refine ⟨c ^ (2 * (k + 1)), fun n => ⟨fun _ => c, fun _ =>
      ⟨le_add_of_nonneg_right (abs_nonneg _), le_add_of_nonneg_left zero_le_one, fun w => w.elim0⟩, ?_, ?_⟩⟩
    · unfold Programs.matsLaw
      exact integrable_const _
    · simp [Programs.matsLaw]
  | succ m =>
    let S := Programs.ClipMom.S0 (fun _ => (0 : Fin (m + 1))) (fun _ => false)
    let J : ℝ := m + 1
    let T := c + VardimReal.Kstar 1 J + 2 * Real.sqrt (2 * ((k + 1 : ℕ) : ℝ))
    have hT : 0 ≤ T := by
      dsimp only [T]
      linarith [VardimReal.Kstar_nonneg 1 J, Real.sqrt_nonneg (2 * ((k + 1 : ℕ) : ℝ))]
    refine ⟨T ^ (2 * (k + 1)), fun n => ?_⟩
    let N := VardimReal.wd (n + 1)
    let e := MeasurableEquiv.piCongrLeft (fun _ : Programs.Idx (m + 1) (n + 1) => ℝ)
      (VardimReal.idxEquiv S (n + 1))
    have he : MeasurePreserving e (VardimReal.law S N) (Programs.matsLaw _ _) := by
      rw [show (⇑e) = VardimReal.toIdx S (n + 1) from VardimReal.toIdx_eq S (n + 1)]
      exact VardimReal.toIdx_measurePreserving S (n + 1)
    let f := fun W => c + VardimReal.opNormMax S N W
    have hf0 (W) : 0 ≤ f W := add_nonneg hc (VardimReal.opNormMax_nonneg S N W)
    have hfm : Measurable f := measurable_const.add (VardimReal.measurable_opNormMax S N)
    have hJ : 1 ≤ J := by
      dsimp [J]
      linarith [Nat.cast_nonneg (α := ℝ) m]
    have hLp : eLpNorm f (2 * (k + 1) : ℕ) (VardimReal.law S N) ≤ ENNReal.ofReal T := by
      have hM : (S.M : ℝ) ≤ J := by
        change ((m + 1 : ℕ) : ℝ) ≤ (m : ℝ) + 1
        simp
      simpa [f, T] using VardimReal.eLpNorm_add_opNormMax_le S N
        (VardimReal.Balanced.const (Nat.succ_pos n)) hM hJ (Nat.succ_pos k) hc
    have hmem : MemLp f (2 * (k + 1) : ℕ) (VardimReal.law S N) :=
      hLp.trans_lt ENNReal.ofReal_lt_top
    have hint : Integrable (fun W => f W ^ (2 * (k + 1))) (VardimReal.law S N) := by
      simpa only [Real.norm_of_nonneg (hf0 _)] using hmem.integrable_norm_pow'
    refine ⟨fun G => f (e.symm G), ?_, (he.symm e).integrable_comp_of_integrable hint, ?_⟩
    · intro G
      let W := e.symm G
      have hV := VardimReal.opNormMax_nonneg S N W
      change 1 ≤ c + VardimReal.opNormMax S N W ∧ |R| ≤ c + VardimReal.opNormMax S N W ∧ _
      refine ⟨by dsimp [c]; linarith [abs_nonneg R], by dsimp [c]; linarith, fun w => ?_⟩
      have hnorm : ‖gaussianFamily G w‖ = VardimReal.matrixNorm S N W w := by
        have hG : G = VardimReal.toIdx S (n + 1) W := by
          rw [← VardimReal.toIdx_eq]
          exact (e.apply_symm_apply G).symm
        conv_lhs => rw [hG]
        unfold gaussianFamily VardimReal.matrixNorm VardimReal.factor
        rw [norm_smul, Real.norm_of_nonneg (by positivity), one_div, Matrix.cstar_norm_def]
        congr 1
      exact hnorm.le.trans (((VardimReal.opNormMax_le_iff S N hV).1 le_rfl w).trans
        (le_add_of_nonneg_left hc))
    · rw [(he.symm e).integral_comp' (fun W => f W ^ (2 * (k + 1)))]
      have hnorm := ENNReal.toReal_mono ENNReal.ofReal_ne_top hLp
      rw [ENNReal.toReal_ofReal hT, toReal_eLpNorm] at hnorm
      have hm := pow_le_pow_left₀ lpNorm_nonneg hnorm (2 * (k + 1))
      rw [lpNorm_eq_integral_norm_rpow_toReal (p := (2 * (k + 1) : ℕ))
        (by positivity) (ENNReal.natCast_ne_top _) hfm.aestronglyMeasurable] at hm
      simpa only [ENNReal.toReal_natCast, Real.rpow_natCast, Real.norm_of_nonneg (hf0 _),
        Real.rpow_inv_natCast_pow (integral_nonneg fun W => pow_nonneg (hf0 W) _) (by omega :
          2 * (k + 1) ≠ 0)] using hm

/-- Differentiating one Gaussian letter inserts a scaled matrix unit. -/
private def unitSlope {S : Type*} [Zero S] {n : ℕ} (s : S) (h : Programs.Idx M n) :
    Letter M D → Matrix (Fin n) (Fin n) S
  | .external _ => 0
  | .weight w t => if h.1 = w then
      if t then Matrix.single h.2.2 h.2.1 s
      else Matrix.single h.2.1 h.2.2 s else 0

/-- The derivative in a raw real coordinate includes the fan-in factor. -/
private abbrev entrySlope {n : ℕ} (h : Programs.Idx M n) (l : Letter M D) : Square n :=
  unitSlope (Real.sqrt n)⁻¹ h l

/-- Distinct colors have zero partial derivative. -/
private lemma partial_polyLetter {n : ℕ} (B : Fin D → Square n) (l : Letter M D)
    (h : Programs.Idx M n) :
    (polyLetter B l).map (MvPolynomial.pderiv (Fintype.equivFin _ h)) =
      unitSlope (MvPolynomial.C ((Real.sqrt n)⁻¹)) h l := by
  classical
  obtain ⟨w, a, b⟩ := h
  apply Matrix.ext
  intro i j
  cases l with
  | external d => simp [polyLetter, unitSlope, MvPolynomial.pderiv_C]
  | weight w' t =>
    cases t <;> by_cases hw : w = w' <;>
      simp [polyLetter, unitSlope, hw, MvPolynomial.pderiv_C_mul, Pi.single_apply,
        Matrix.single_apply, Prod.ext_iff, eq_comm] <;>
      split_ifs <;> simp_all

/-- Substitution sends the symbolic insertion to the real matrix unit. -/
private lemma eval_partial_letter {n : ℕ} (B : Fin D → Square n) (l : Letter M D)
    (h : Programs.Idx M n) (x) :
    (MvPolynomial.eval x).mapMatrix ((polyLetter B l).map
      (MvPolynomial.pderiv (Fintype.equivFin _ h))) = entrySlope h l := by
  rw [partial_polyLetter]
  ext i j
  cases l with
  | external d => simp [entrySlope, unitSlope]
  | weight w t =>
    cases t <;> by_cases hw : h.1 = w <;>
      simp [entrySlope, unitSlope, hw, Matrix.single_apply, apply_ite (MvPolynomial.eval x)]

/-- The evaluated product retains both Gaussian orientations. -/
private abbrev drawProduct {n : ℕ} (B : Fin D → Square n) (G : Programs.Idx M n → ℝ)
    (v : List (Letter M D)) := (v.map (Letter.eval (gaussianFamily G) B)).prod

/-- Evaluate the whole Leibniz sum after inserting the unit at each occurrence. -/
private lemma eval_partial_product {n : ℕ} (B : Fin D → Square n) (v : List (Letter M D))
    (h : Programs.Idx M n) (x) :
    (MvPolynomial.eval x).mapMatrix ((polyProduct B v).map
      (MvPolynomial.pderiv (Fintype.equivFin _ h))) =
      ∑ j : Fin v.length, drawProduct B (entryChart M n x) (v.take j.val) *
        entrySlope h (v.get j) * drawProduct B (entryChart M n x) (v.drop (j.val + 1)) := by
  rw [partial_polyProduct, map_sum]
  simp only [map_mul, eval_polyProduct, eval_partial_letter, drawProduct]

/-- The common operator bound controls any contiguous product, including the empty word. -/
private lemma drawProduct_norm {n : ℕ} (v : List (Letter M D)) (B : Fin D → Square (n + 1))
    (G : Programs.Idx M (n + 1) → ℝ) {H R : ℝ} (hH : 1 ≤ H) (hR : |R| ≤ H)
    (hG : ∀ w, ‖gaussianFamily G w‖ ≤ H) (hB : ∀ d, Programs.Stab.OpNormLe (B d) R) :
    ‖drawProduct B G v‖ ≤ H ^ v.length := by
  induction v with
  | nil => simp [drawProduct]
  | cons l v ih =>
    have hl : ‖Letter.eval (gaussianFamily G) B l‖ ≤ H := by
      cases l with
      | weight w t =>
        cases t <;> simpa only [Letter.eval, Bool.false_eq_true, if_true, if_false, ↓reduceIte,
          Matrix.l2_opNorm_conjTranspose] using hG w
      | external d =>
        apply le_trans _ hR
        apply (UniformInTime.Tanh.opNormLe_iff_norm_le (B d) (abs_nonneg R)).1
        simpa only [Programs.Stab.OpNormLe, sq_abs] using hB d
    change ‖Letter.eval (gaussianFamily G) B l * drawProduct B G v‖ ≤ H ^ (v.length + 1)
    rw [pow_succ']
    exact (norm_mul_le _ _).trans (mul_le_mul hl ih (norm_nonneg _) (zero_le_one.trans hH))

/-- A coordinate vector exposes the Euclidean norm of one column. -/
private lemma column_sq_bound {n : ℕ} (A : Square n) (j : Fin n) :
    ∑ i, (A i j) ^ 2 ≤ ‖A‖ ^ 2 := by
  classical
  have hA := (UniformInTime.Tanh.opNormLe_iff_norm_le A (norm_nonneg A)).2 le_rfl
  have h := hA (Pi.single j 1)
  change ∑ i, (A.mulVec (Pi.single j 1) i) ^ 2 ≤ _ at h
  simpa [Matrix.mulVec_single_one, Matrix.col_apply, Pi.single_apply, ite_pow] using h

/-- Sum the squared column estimates for a complementary product. -/
private lemma frobenius_sq_bound {n : ℕ} (A : Square n) :
    ∑ i, ∑ j, (A i j) ^ 2 ≤ n * ‖A‖ ^ 2 := by
  rw [Finset.sum_comm]
  exact (Finset.sum_le_sum fun j _ => column_sq_bound A j).trans_eq (by simp)

/-- Cyclically move the derivative to the front to read one entry of the complementary product. -/
private lemma slope_energy {n : ℕ} (hn : 0 < n) (l : Letter M D) (A T : Square n) :
    ∑ h : Programs.Idx M n, ((n : ℝ)⁻¹ * (A * entrySlope h l * T).trace) ^ 2 ≤
      (n : ℝ)⁻¹ ^ 2 * ‖T * A‖ ^ 2 := by
  classical
  have hr : 0 < (n : ℝ) := Nat.cast_pos.mpr hn
  let c := (n : ℝ)⁻¹ * (Real.sqrt n)⁻¹
  have hb : c ^ 2 * (∑ i, ∑ j, ((T * A) i j) ^ 2) ≤ (n : ℝ)⁻¹ ^ 2 * ‖T * A‖ ^ 2 := by
    calc
      _ ≤ c ^ 2 * (n * ‖T * A‖ ^ 2) := mul_le_mul_of_nonneg_left (frobenius_sq_bound _) (sq_nonneg _)
      _ = _ := by
        simp only [c, mul_pow, inv_pow, Real.sq_sqrt hr.le]
        field_simp [hr.ne'] <;> ring
  have entry (i j : Fin n) :
      ((n : ℝ)⁻¹ * (A * Matrix.single i j ((Real.sqrt n)⁻¹) * T).trace) ^ 2 =
        c ^ 2 * ((T * A) j i) ^ 2 := by
    rw [Matrix.trace_mul_cycle, Matrix.trace_mul_comm (T * A), Matrix.trace_single_mul, smul_eq_mul]
    dsimp only [c]
    ring
  cases l with
  | external d =>
    simp [entrySlope, unitSlope]
    positivity
  | weight w t =>
    rw [Fintype.sum_prod_type]
    simp_rw [Fintype.sum_prod_type]
    rw [Finset.sum_eq_single w]
    · cases t <;> simp only [entrySlope, unitSlope, if_pos rfl, Bool.false_eq_true, if_false, if_true, entry,
        ← Finset.mul_sum]
      · rw [Finset.sum_comm]
        exact hb
      · exact hb
    · intro w' _ hne
      simp [entrySlope, unitSlope, hne]
    · simp

/-- Each trace gradient has one complementary matrix product per Gaussian occurrence. -/
private lemma trace_gradient_bound {n : ℕ} (v : List (Letter M D)) (B : Fin D → Square (n + 1))
    (x) {R H : ℝ} (hH : 1 ≤ H) (hR : |R| ≤ H)
    (hG : ∀ w, ‖gaussianFamily (entryChart M (n + 1) x) w‖ ≤ H)
    (hB : ∀ d, Programs.Stab.OpNormLe (B d) R) :
    ∑ i, MvPolynomial.eval x (MvPolynomial.pderiv i (polyTrace B v)) ^ 2 ≤
      ((v.length : ℝ) ^ 2 / (n + 1 : ℝ) ^ 2) * H ^ (2 * (v.length + 1)) := by
  classical
  let N := n + 1
  let G := entryChart M N x
  have hH0 : 0 ≤ H := zero_le_one.trans hH
  let L (j : Fin v.length) := drawProduct B G (v.take j.val)
  let T (j : Fin v.length) := drawProduct B G (v.drop (j.val + 1))
  let z (h : Programs.Idx M N) (j : Fin v.length) :=
    (N : ℝ)⁻¹ * (L j * entrySlope h (v.get j) * T j).trace
  have deriv (h : Programs.Idx M N) :
      MvPolynomial.eval x (MvPolynomial.pderiv (Fintype.equivFin _ h) (polyTrace B v)) = ∑ j, z h j := by
    simp only [polyTrace, MvPolynomial.pderiv_C_mul, map_mul, MvPolynomial.eval_C]
    rw [AddMonoidHom.map_trace, AddMonoidHom.map_trace]
    change (N : ℝ)⁻¹ * ((MvPolynomial.eval x).mapMatrix
      ((polyProduct B v).map (MvPolynomial.pderiv (Fintype.equivFin _ h)))).trace = _
    rw [eval_partial_product, Matrix.trace_sum, Finset.mul_sum]
  have hc (j : Fin v.length) : ‖T j * L j‖ ≤ H ^ (v.length + 1) := by
    refine (norm_mul_le _ _).trans ((mul_le_mul
      (drawProduct_norm _ B G hH hR hG hB) (drawProduct_norm _ B G hH hR hG hB)
      (norm_nonneg (L j)) (by positivity)).trans ?_)
    rw [← pow_add]
    apply pow_le_pow_right₀ hH
    simp only [List.length_drop, List.length_take]
    omega
  let b := (N : ℝ)⁻¹ ^ 2 * H ^ (2 * (v.length + 1))
  have hz (j : Fin v.length) : ∑ h, z h j ^ 2 ≤ b := by
    refine (slope_energy (Nat.succ_pos n) (v.get j) (L j) (T j)).trans ?_
    dsimp only [b]
    rw [Nat.mul_comm 2, pow_mul]
    exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (norm_nonneg _) (hc j) 2) (sq_nonneg _)
  rw [← (Fintype.equivFin (Programs.Idx M N)).sum_comp]
  refine (Finset.sum_congr rfl fun h _ => congrArg (· ^ 2) (deriv h)).trans_le ?_
  calc
    _ ≤ ∑ h, (v.length : ℝ) * ∑ j, z h j ^ 2 := Finset.sum_le_sum fun h _ => by
      simpa using Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun _ : Fin v.length => (1 : ℝ)) (z h)
    _ = (v.length : ℝ) * ∑ j, ∑ h, z h j ^ 2 := by rw [← Finset.mul_sum, Finset.sum_comm]
    _ ≤ (v.length : ℝ) * ∑ _j : Fin v.length, b :=
      mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun j _ => hz j) (Nat.cast_nonneg _)
    _ = _ := by
      simp [b, N, div_eq_mul_inv, inv_pow] <;> ring

/-- Integrate the squared trace gradient in raw Gaussian coordinates. -/
private lemma word_variance_bound (v : List (Letter M D)) (R : ℝ) :
    ∃ C : ℝ, ∀ (n : ℕ) (B : Fin D → Square (n + 1)), (∀ d, Programs.Stab.OpNormLe (B d) R) →
      let Z := fun G => (wordTrace v (gaussianFamily G) B - wordMean v B) ^ 2
      Integrable Z (Programs.matsLaw M (n + 1)) ∧
        (∫ G, Z G ∂Programs.matsLaw M (n + 1)) ≤ C / (n + 1 : ℝ) ^ 2 := by
  classical
  obtain ⟨K, hK⟩ := operator_majorant M R v.length
  refine ⟨(v.length : ℝ) ^ 2 * K, fun n B hB => ?_⟩
  let e := entryChart M (n + 1)
  let μ := Programs.stdPi (Fintype.card (Programs.Idx M (n + 1)))
  let p := polyTrace B v
  let F := fun x => MvPolynomial.eval x p
  have he := entryChart_law M (n + 1)
  have hmean : (∫ x, F x ∂μ) = wordMean v B := by
    calc
      _ = ∫ x, wordTrace v (gaussianFamily (e x)) B ∂μ :=
        integral_congr_ae (ae_of_all _ fun x => eval_polyTrace B v x)
      _ = _ := he.integral_comp' (fun G => wordTrace v (gaussianFamily G) B)
  have h2 := entryPoly_memLp p
  have hsq := (h2.sub (memLp_const (μ := μ) (p := 2) (wordMean v B))).integrable_sq
  have hpartial (i) : MemLp (Poincare.coordPartial F i) 2 μ := by
    have h := entryPoly_memLp (MvPolynomial.pderiv i p)
    rw [show Poincare.coordPartial F i = (fun x => MvPolynomial.eval x (MvPolynomial.pderiv i p))
      from funext (entryPoly_partial p i)]
    exact h
  have hvar := Poincare.poincare_smooth (entryPoly_regular p).1 h2 hpartial
  rw [ProbabilityTheory.variance_eq_integral h2.aemeasurable,
    ← integral_finsetSum _ (fun i _ => (hpartial i).integrable_sq)] at hvar
  obtain ⟨H, hH, hI, hE⟩ := hK n
  let a := (v.length : ℝ) ^ 2 / (n + 1 : ℝ) ^ 2
  have ha : 0 ≤ a := div_nonneg (sq_nonneg _) (sq_nonneg _)
  constructor
  · apply (he.integrable_comp_emb e.measurableEmbedding).1
    have h : Integrable (fun x => (MvPolynomial.eval x p - wordMean v B) ^ 2) μ := hsq
    simpa only [Function.comp_def, p, eval_polyTrace] using h
  · rw [← he.integral_comp' (fun G => (wordTrace v (gaussianFamily G) B - wordMean v B) ^ 2)]
    calc
      _ = ∫ x, (F x - ∫ y, F y ∂μ) ^ 2 ∂μ := by
        rw [hmean]
        simp only [F, p, eval_polyTrace, μ]
      _ ≤ ∫ x, ∑ i, Poincare.coordPartial F i x ^ 2 ∂μ := hvar
      _ ≤ ∫ x, a * H (e x) ^ (2 * (v.length + 1)) ∂μ := by
        apply integral_mono (integrable_finsetSum _ fun i _ => (hpartial i).integrable_sq)
          ((he.integrable_comp_of_integrable hI).const_mul a)
        intro x
        simp only [F, entryPoly_partial]
        exact trace_gradient_bound v B x (hH (e x)).1 (hH (e x)).2.1 (hH (e x)).2.2 hB
      _ = a * ∫ G, H G ^ (2 * (v.length + 1)) ∂Programs.matsLaw M (n + 1) := by
        rw [integral_const_mul, he.integral_comp' (fun G => H G ^ (2 * (v.length + 1)))]
      _ ≤ a * K := mul_le_mul_of_nonneg_left hE ha
      _ = _ := by
        dsimp [a]
        ring

/-- The two-boundary error in a Gaussian trace contraction is uniformly O(n⁻²). -/
theorem word_covariance_bound (u v : List (Letter M D)) (R : ℝ) :
    ∃ C : ℝ, ∀ (n : ℕ) (B : Fin D → Square (n + 1)),
      (∀ d, Programs.Stab.OpNormLe (B d) R) →
      |∫ G, (wordTrace u (gaussianFamily G) B - wordMean u B) *
        (wordTrace v (gaussianFamily G) B - wordMean v B) ∂(Programs.matsLaw M (n + 1))| ≤
        C / (n + 1 : ℝ) ^ 2 := by
  obtain ⟨A, hA⟩ := word_variance_bound u R
  obtain ⟨C, hC⟩ := word_variance_bound v R
  refine ⟨A + C, fun n B hB => ?_⟩
  obtain ⟨hu, hU⟩ := hA n B hB
  obtain ⟨hv, hV⟩ := hC n B hB
  refine abs_integral_le_integral_abs.trans ?_
  calc
    _ ≤ ∫ G, (wordTrace u (gaussianFamily G) B - wordMean u B) ^ 2 +
        (wordTrace v (gaussianFamily G) B - wordMean v B) ^ 2 ∂Programs.matsLaw M (n + 1) := by
      have bound (x y : ℝ) : |x * y| ≤ x ^ 2 + y ^ 2 := by
        rw [abs_le]
        constructor <;> nlinarith [sq_nonneg (x - y), sq_nonneg (x + y), sq_nonneg x, sq_nonneg y]
      exact integral_mono_of_nonneg (ae_of_all _ fun _ => abs_nonneg _) (hu.add hv)
        (ae_of_all _ fun G => bound _ _)
    _ ≤ _ := by
      rw [integral_add hu hv, add_div]
      exact add_le_add hU hV

/-- Integration is linear on polynomials since every polynomial is Gaussian integrable. -/
private def gaussianAverage (q : ℕ) : EntryPoly q →ₗ[ℝ] ℝ where
  toFun p := ∫ x, MvPolynomial.eval x p ∂Programs.stdPi q
  map_add' p r := by
    simp only [map_add]
    exact integral_add ((entryPoly_memLp p).integrable (by norm_num))
      ((entryPoly_memLp r).integrable (by norm_num))
  map_smul' c p := by
    simp [← MvPolynomial.C_mul', smul_eq_mul, integral_const_mul]

/-- A deterministic coefficient passes through Gaussian integration. -/
private lemma average_C_mul {q : ℕ} (c : ℝ) (p : EntryPoly q) :
    gaussianAverage q (MvPolynomial.C c * p) = c * gaussianAverage q p := by
  rw [MvPolynomial.C_mul', map_smul, smul_eq_mul]

/-- Remove the head entry by Gaussian integration by parts in its raw coordinate. -/
private lemma average_X_mul {q : ℕ} (i : Fin q) (p : EntryPoly q) :
    gaussianAverage q (MvPolynomial.X i * p) = gaussianAverage q (MvPolynomial.pderiv i p) := by
  let F := fun x => MvPolynomial.eval x p
  obtain ⟨hd, hb⟩ := entryPoly_regular p
  obtain ⟨A, hA, a, h⟩ := hb.exists_nonneg
  obtain ⟨B, hB, b, h'⟩ := (entryPoly_regular (MvPolynomial.pderiv i p)).2.exists_nonneg
  have h1 (x) : |F x| ≤ (A + B) * (1 + ‖x‖) ^ (a + b) := by
    exact (Programs.Measurable.bound_mono_pow hA h (Nat.le_add_right a b) x).trans
      (mul_le_mul_of_nonneg_right (le_add_of_nonneg_right hB) (by positivity))
  have h2 (x) : |fderiv ℝ F x (Pi.single i 1)| ≤ (A + B) * (1 + ‖x‖) ^ (a + b) := by
    change |Poincare.coordPartial F i x| ≤ _
    rw [entryPoly_partial]
    exact (Programs.Measurable.bound_mono_pow hB h' (Nat.le_add_left b a) x).trans
      (mul_le_mul_of_nonneg_right (le_add_of_nonneg_left hA) (by positivity))
  have hs := Programs.stein_stdPi i (fun x => (hd.differentiable_one x).hasFDerivAt) h1 h2
  change (∫ x, MvPolynomial.eval x (MvPolynomial.X i * p) ∂Programs.stdPi q) = _
  simp only [map_mul, MvPolynomial.eval_X]
  refine hs.trans (integral_congr_ae (ae_of_all _ fun x => entryPoly_partial p i x))

/-- The square seed law evaluates the symbolic mean. -/
private lemma wordMean_poly {n : ℕ} (v : List (Letter M D)) (B : Fin D → Square n) :
    wordMean v B = gaussianAverage _ (polyTrace B v) := by
  rw [wordMean, ← (entryChart_law M n).integral_comp' (fun G => wordTrace v (gaussianFamily G) B)]
  exact integral_congr_ae (ae_of_all _ fun x => (eval_polyTrace B v x).symm)

/-- The exterior deterministic letters form a constant polynomial matrix. -/
private lemma poly_prefix {n : ℕ} (u : List (Fin D)) (B : Fin D → Square n) (v : List (Letter M D)) :
    polyProduct B (u.map Letter.external ++ v) =
      ((u.map B).prod.map MvPolynomial.C) * polyProduct B v := by
  induction u with
  | nil => simp [polyProduct, Matrix.map_one _ (map_zero MvPolynomial.C) (map_one MvPolynomial.C)]
  | cons d u ih =>
    change (B d).map MvPolynomial.C * polyProduct B (u.map Letter.external ++ v) = _
    simp only [ih, List.map_cons, List.prod_cons, Matrix.map_mul, mul_assoc]

/-- The opposite orientation samples diagonal entries on two different faces. -/
private def readEntry {S : Type*} {n : ℕ} (t : Bool) (A : Matrix (Fin n) (Fin n) S)
    (a b : Fin n) : S := if t then A a b else A b a

/-- A single matrix unit selects one column and one row. -/
private lemma sandwich_single {S : Type*} [CommSemiring S] {n : ℕ}
    (A T : Matrix (Fin n) (Fin n) S) (i j a b : Fin n) (s : S) :
    (A * Matrix.single a b s * T) i j = A i a * s * T b j := by
  classical
  rw [Matrix.mul_apply, Finset.sum_eq_single b]
  · rw [Matrix.mul_single_apply_same]
  · intro k _ hk
    rw [Matrix.mul_single_apply_of_ne s a b i k hk A]
    simp
  · simp

/-- Summing the two raw indices distinguishes a split trace from a twisted trace. -/
private lemma sum_contractions {S : Type*} [CommSemiring S] {n : ℕ} (w : Fin M) (t : Bool)
    (l : Letter M D) (A T : Matrix (Fin n) (Fin n) S) (s : S) :
    (∑ a, ∑ b, readEntry t (A * unitSlope s (w, a, b) l * T) a b) = s *
      (if opposite w t l then A.trace * T.trace else
        if l = .weight w t then (A.transpose * T).trace else 0) := by
  classical
  have splitTrace : (∑ a, ∑ b, A a a * s * T b b) = s * (A.trace * T.trace) := by
    calc
      _ = ∑ a, (A a a * s) * T.trace :=
        Finset.sum_congr rfl fun a _ => (Finset.mul_sum ..).symm
      _ = ∑ a, A a a * (s * T.trace) := Finset.sum_congr rfl fun a _ => mul_assoc _ _ _
      _ = A.trace * (s * T.trace) := (Finset.sum_mul ..).symm
      _ = _ := by ring
  have twist : (∑ a, ∑ b, A b a * s * T b a) = s * (A.transpose * T).trace := by
    simp only [Matrix.trace, Matrix.diag, Matrix.mul_apply, Matrix.transpose_apply, Finset.mul_sum]
    exact Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun b _ => by ring
  cases l with
  | external d => cases t <;> simp [unitSlope, readEntry, opposite]
  | weight w' t' =>
    by_cases hw : w = w'
    · subst w'
      cases t <;> cases t' <;> simp [unitSlope, readEntry, opposite, sandwich_single] <;>
        first | exact twist | exact splitTrace | exact (Finset.sum_comm).trans twist
              | exact (Finset.sum_comm).trans splitTrace
    · cases t <;> cases t' <;> simp [unitSlope, readEntry, opposite, hw, Ne.symm hw]

/-- A surviving contraction records either two traces or one twisted trace. -/
private abbrev facePolynomial {n : ℕ} (u : List (Fin D)) (w : Fin M) (t : Bool)
    (v : List (Letter M D)) (B : Fin D → Square n) (j : Fin v.length) :=
  let L := polyProduct B (v.take j.val)
  let T := polyProduct B (v.drop (j.val + 1)) * ((u.map B).prod.map MvPolynomial.C)
  if opposite w t (v.get j) then L.trace * T.trace
  else if v.get j = .weight w t then (L.transpose * T).trace else 0

/-- The finite-width loop equation keeps both orientations and the joint split moment. -/
private lemma gaussian_loop {n : ℕ} (u : List (Fin D)) (w : Fin M) (t : Bool)
    (v : List (Letter M D)) (B : Fin D → Square n) :
    wordMean (u.map Letter.external ++ (.weight w t :: v)) B =
      ∑ j : Fin v.length, (n : ℝ)⁻¹ ^ 2 * gaussianAverage _ (facePolynomial u w t v B j) := by
  classical
  let q := Fintype.card (Programs.Idx M n)
  let s := (Real.sqrt n)⁻¹
  let e := Fintype.equivFin (Programs.Idx M n)
  let A : Matrix (Fin n) (Fin n) (EntryPoly q) := (u.map B).prod.map MvPolynomial.C
  let Z := polyProduct B v * A
  let L (j : Fin v.length) := polyProduct B (v.take j.val)
  let T (j : Fin v.length) := polyProduct B (v.drop (j.val + 1)) * A
  have head : polyTrace B (u.map Letter.external ++ (.weight w t :: v)) =
      MvPolynomial.C ((n : ℝ)⁻¹) * (MvPolynomial.C s *
        ∑ a, ∑ b, MvPolynomial.X (e (w, a, b)) * readEntry t Z a b) := by
    unfold polyTrace
    rw [poly_prefix]
    change MvPolynomial.C ((n : ℝ)⁻¹) * (A * (polyLetter B (.weight w t) * polyProduct B v)).trace = _
    rw [Matrix.trace_mul_comm A, Matrix.mul_assoc]
    congr 1
    change (polyLetter B (.weight w t) * Z).trace = _
    cases t <;> simp only [Matrix.trace, Matrix.diag, Matrix.mul_apply, polyLetter, Matrix.of_apply,
      Bool.false_eq_true, if_false, if_true, readEntry, Finset.mul_sum, mul_assoc]
    · rfl
    · exact Finset.sum_comm
  let z (a b : Fin n) (j : Fin v.length) :=
    readEntry t (L j * unitSlope (MvPolynomial.C s) (w, a, b) (v.get j) * T j) a b
  have entryDerivative (a b : Fin n) :
      MvPolynomial.pderiv (e (w, a, b)) (readEntry t Z a b) = ∑ j, z a b j := by
    let δ := MvPolynomial.pderiv (R := ℝ) (e (w, a, b))
    have hZ : Z.map δ = (polyProduct B v).map δ * A := by
      apply Matrix.ext
      intro i j
      simp [Z, A, δ, Matrix.mul_apply, MvPolynomial.pderiv_mul, MvPolynomial.pderiv_C]
      exact Finset.sum_congr rfl fun _ _ => mul_comm _ _
    rw [partial_polyProduct, Finset.sum_mul] at hZ
    simp only [δ, e, partial_polyLetter, Matrix.mul_assoc] at hZ
    cases t
    · simpa only [z, readEntry, if_false, Bool.false_eq_true, Matrix.sum_apply, Matrix.map_apply,
        L, T, s, δ, e, Matrix.mul_assoc] using congrArg (fun Y => Y b a) hZ
    · simpa only [z, readEntry, if_true, Matrix.sum_apply, Matrix.map_apply,
        L, T, s, δ, e, Matrix.mul_assoc] using congrArg (fun Y => Y a b) hZ
  have hsums : (∑ a, ∑ b, ∑ j, z a b j) = MvPolynomial.C s * ∑ j, facePolynomial u w t v B j := by
    calc
      _ = ∑ a, ∑ j, ∑ b, z a b j := Finset.sum_congr rfl fun _ _ => Finset.sum_comm
      _ = ∑ j, ∑ a, ∑ b, z a b j := Finset.sum_comm
      _ = _ := by
        rw [Finset.mul_sum]
        exact Finset.sum_congr rfl fun j _ =>
          sum_contractions w t (v.get j) (L j) (T j) (MvPolynomial.C s)
  have hstein :
      (∑ a, ∑ b, gaussianAverage q (MvPolynomial.X (e (w, a, b)) * readEntry t Z a b)) =
        s * ∑ j, gaussianAverage q (facePolynomial u w t v B j) := by
    simp_rw [average_X_mul, entryDerivative]
    calc
      _ = gaussianAverage q (∑ a, ∑ b, ∑ j, z a b j) := by simp only [map_sum]
      _ = _ := by rw [hsums, average_C_mul, map_sum]
  rw [wordMean_poly, head, average_C_mul, average_C_mul]
  simp only [map_sum]
  rw [hstein, ← Finset.mul_sum]
  have hs : s * s = (n : ℝ)⁻¹ := by
    dsimp only [s]
    rw [← sq, inv_pow, Real.sq_sqrt (Nat.cast_nonneg _)]
  calc
    _ = ((n : ℝ)⁻¹ * (s * s)) * ∑ j, gaussianAverage q (facePolynomial u w t v B j) := by ring
    _ = _ := by rw [hs, pow_two]

/-- Centering a pair of polynomials subtracts the product of their Gaussian means. -/
private lemma average_mul_sub_means {n : ℕ} (u v : List (Letter M D)) (B : Fin D → Square n) :
    gaussianAverage _ (polyTrace B u * polyTrace B v) - wordMean u B * wordMean v B =
      ∫ G, (wordTrace u (gaussianFamily G) B - wordMean u B) *
        (wordTrace v (gaussianFamily G) B - wordMean v B) ∂Programs.matsLaw M n := by
  let p := polyTrace B u
  let r := polyTrace B v
  let a := wordMean u B
  let b := wordMean v B
  let E := gaussianAverage (Fintype.card (Programs.Idx M n))
  have hc : E (MvPolynomial.C (a * b)) = a * b := by simp [E, gaussianAverage, Programs.stdPi]
  have h : (p - MvPolynomial.C a) * (r - MvPolynomial.C b) =
      p * r - MvPolynomial.C a * r - MvPolynomial.C b * p + MvPolynomial.C (a * b) := by
    rw [map_mul]
    ring
  calc
    _ = E ((p - MvPolynomial.C a) * (r - MvPolynomial.C b)) := by
      rw [h, map_add, map_sub, map_sub, average_C_mul a r, average_C_mul b p, hc]
      change E (p * r) - a * b = E (p * r) - a * E r - b * E p + a * b
      rw [show E r = b from (wordMean_poly v B).symm, show E p = a from (wordMean_poly u B).symm]
      ring
    _ = _ := by
      rw [← (entryChart_law M n).integral_comp' (fun G =>
        (wordTrace u (gaussianFamily G) B - wordMean u B) * (wordTrace v (gaussianFamily G) B - wordMean v B))]
      exact integral_congr_ae (ae_of_all _ fun x => by
        simp [p, r, a, b, eval_polyTrace])

/-- A normalized trace costs at most one operator norm, even for a nonsymmetric product. -/
private lemma abs_trace_le_width {n : ℕ} (A : Square n) : |A.trace| ≤ n * ‖A‖ := by
  classical
  have hd (i : Fin n) : |A i i| ≤ ‖A‖ :=
    abs_le_of_sq_le_sq ((Finset.single_le_sum (f := fun j => (A j i) ^ 2)
      (fun j _ => sq_nonneg _) (Finset.mem_univ i)).trans (column_sq_bound A i)) (norm_nonneg _)
  exact (Finset.abs_sum_le_sum_abs _ _).trans ((Finset.sum_le_sum fun i _ => hd i).trans_eq (by simp))

/-- The same-orientation gluing has only one free trace. -/
private lemma twisted_face_bound {n : ℕ} (u : List (Fin D)) (v : List (Letter M D))
    (w : Fin M) (t : Bool) (B : Fin D → Square (n + 1)) (j : Fin v.length)
    (hj : opposite w t (v.get j) ≠ true) {H : (Programs.Idx M (n + 1) → ℝ) → ℝ}
    {R : ℝ} (hB : ∀ d, Programs.Stab.OpNormLe (B d) R)
    (hH : ∀ G, 1 ≤ H G ∧ |R| ≤ H G ∧ ∀ w, ‖gaussianFamily G w‖ ≤ H G)
    (hI : Integrable (fun G => H G ^ (2 * (u.length + v.length + 1))) (Programs.matsLaw M (n + 1))) :
    |gaussianAverage _ (facePolynomial u w t v B j)| ≤ (n + 1 : ℝ) *
      ∫ G, H G ^ (2 * (u.length + v.length + 1)) ∂Programs.matsLaw M (n + 1) := by
  let e := entryChart M (n + 1)
  have he := entryChart_law M (n + 1)
  unfold gaussianAverage
  refine abs_integral_le_integral_abs.trans ?_
  rw [← he.integral_comp' (fun G => H G ^ (2 * (u.length + v.length + 1))), ← integral_const_mul]
  apply integral_mono_of_nonneg (ae_of_all _ fun _ => abs_nonneg _)
    ((he.integrable_comp_of_integrable hI).const_mul _)
  refine ae_of_all _ fun x => ?_
  dsimp only
  let G := e x
  have hH0 : 0 ≤ H G := zero_le_one.trans (hH G).1
  have cap (l : List (Letter M D)) := drawProduct_norm l B G (hH G).1 (hH G).2.1 (hH G).2.2 hB
  let A := (u.map B).prod
  let L := drawProduct B G (v.take j.val)
  let T := drawProduct B G (v.drop (j.val + 1))
  have hA : ‖A‖ ≤ H G ^ u.length := by
    simpa [A, drawProduct, List.map_map, Function.comp_def, Letter.eval] using
      cap (u.map Letter.external)
  by_cases hm : v.get j = .weight w t
  · have hface : MvPolynomial.eval x (facePolynomial u w t v B j) = (L.transpose * (T * A)).trace := by
      simp only [facePolynomial, if_neg hj, if_pos hm, AddMonoidHom.map_trace]
      change ((MvPolynomial.eval x).mapMatrix _).trace = _
      simp only [map_mul]
      change (((MvPolynomial.eval x).mapMatrix (polyProduct B (v.take j.val))).transpose *
        ((MvPolynomial.eval x).mapMatrix (polyProduct B (v.drop (j.val + 1))) *
          ((A.map MvPolynomial.C).map (MvPolynomial.eval x)))).trace = _
      rw [eval_polyProduct, eval_polyProduct]
      have h : (A.map MvPolynomial.C).map (MvPolynomial.eval x) = A := by
        ext i j
        simp
      rw [h]
    rw [hface]
    refine (abs_trace_le_width _).trans ?_
    rw [Nat.cast_add, Nat.cast_one]
    apply mul_le_mul_of_nonneg_left _ (by positivity)
    have hL : ‖L.transpose‖ ≤ H G ^ (v.take j.val).length := by
      rw [← Matrix.conjTranspose_eq_transpose_of_trivial, Matrix.l2_opNorm_conjTranspose]
      exact cap _
    refine (norm_mul_le _ _).trans ((mul_le_mul hL
      ((norm_mul_le _ _).trans (mul_le_mul (cap _) hA (norm_nonneg _) (by positivity)))
      (norm_nonneg _) (by positivity)).trans ?_)
    rw [← pow_add, ← pow_add]
    apply pow_le_pow_right₀ (hH G).1
    simp only [List.length_drop, List.length_take]
    omega
  · simp only [facePolynomial, if_neg hj, if_neg hm, map_zero, abs_zero]
    exact mul_nonneg (by positivity) (pow_nonneg hH0 _)

/-- One Gaussian integration by parts splits the head from an oppositely oriented occurrence. -/
theorem word_mean_cut (u : List (Fin D)) (w : Fin M) (t : Bool) (v : List (Letter M D)) (R : ℝ) :
    ∃ C : ℝ, ∀ (n : ℕ) (B : Fin D → Square (n + 1)),
      (∀ d, Programs.Stab.OpNormLe (B d) R) →
      let prefixLetters := u.map (Letter.external (M := M))
      |wordMean (prefixLetters ++ (.weight w t :: v)) B -
        ∑ j : Fin v.length, if opposite w t (v.get j) then
          wordMean (v.take j.val) B * wordMean (prefixLetters ++ v.drop (j.val + 1)) B
        else 0| ≤ C / (n + 1 : ℝ) := by
  classical
  let p := u.map (Letter.external (M := M))
  have cov (j : Fin v.length) := word_covariance_bound (v.take j.val) (p ++ v.drop (j.val + 1)) R
  choose C hC using cov
  obtain ⟨K, hK⟩ := operator_majorant M R (u.length + v.length)
  refine ⟨∑ j, (|C j| + |K|), fun n B hB => ?_⟩
  let N : ℝ := n + 1
  have hN : 0 < N := add_pos_of_nonneg_of_pos (Nat.cast_nonneg _) zero_lt_one
  have hN1 : 1 ≤ N := le_add_of_nonneg_left (Nat.cast_nonneg _)
  let E := gaussianAverage (Fintype.card (Programs.Idx M (n + 1)))
  obtain ⟨H, hH, hI, hE⟩ := hK n
  let actual (j : Fin v.length) := N⁻¹ ^ 2 * E (facePolynomial u w t v B j)
  let cut (j : Fin v.length) := if opposite w t (v.get j) then
    wordMean (v.take j.val) B * wordMean (p ++ v.drop (j.val + 1)) B else 0
  have term (j : Fin v.length) : |actual j - cut j| ≤ (|C j| + |K|) / N := by
    by_cases hj : opposite w t (v.get j) = true
    · have hpair :
          MvPolynomial.C (N⁻¹ ^ 2) * facePolynomial u w t v B j =
            polyTrace B (v.take j.val) * polyTrace B (p ++ v.drop (j.val + 1)) := by
        simp only [facePolynomial, if_pos hj, polyTrace, p, poly_prefix, Nat.cast_add_one]
        rw [Matrix.trace_mul_comm (polyProduct B (v.drop (j.val + 1)))]
        simp only [map_pow, N]
        ring
      have ha : actual j = E (polyTrace B (v.take j.val) * polyTrace B (p ++ v.drop (j.val + 1))) := by
        rw [← hpair, average_C_mul]
      rw [ha]
      simp only [cut, if_pos hj]
      rw [average_mul_sub_means]
      refine (hC j n B hB).trans ?_
      change C j / N ^ 2 ≤ (|C j| + |K|) / N
      apply (div_le_div_iff₀ (sq_pos_of_pos hN) hN).2
      calc
        C j * N ≤ (|C j| + |K|) * N := mul_le_mul_of_nonneg_right
          ((le_abs_self _).trans (le_add_of_nonneg_right (abs_nonneg _))) hN.le
        _ ≤ _ := mul_le_mul_of_nonneg_left (by nlinarith only [mul_le_mul_of_nonneg_right hN1 hN.le])
          (add_nonneg (abs_nonneg _) (abs_nonneg _))
    · have ht := twisted_face_bound u v w t B j hj hB hH hI
      have hf : |E (facePolynomial u w t v B j)| ≤ N * K :=
        ht.trans (mul_le_mul_of_nonneg_left hE hN.le)
      simp only [actual, cut, if_neg hj, sub_zero, abs_mul, abs_of_nonneg (sq_nonneg N⁻¹)]
      calc
        _ ≤ N⁻¹ ^ 2 * (N * K) := mul_le_mul_of_nonneg_left hf (sq_nonneg _)
        _ = K / N := by field_simp [hN.ne'] <;> ring
        _ ≤ _ := div_le_div_of_nonneg_right
          ((le_abs_self _).trans (le_add_of_nonneg_left (abs_nonneg _))) hN.le
  have hloop : wordMean (p ++ (.weight w t :: v)) B = ∑ j, actual j := by
    simpa only [p, actual, E, N, Nat.cast_add_one] using gaussian_loop u w t v B
  change |wordMean (p ++ (.weight w t :: v)) B - ∑ j, cut j| ≤ _
  rw [hloop, ← Finset.sum_sub_distrib]
  exact (Finset.abs_sum_le_sum_abs _ _).trans ((Finset.sum_le_sum fun j _ => term j).trans_eq
    (by rw [Finset.sum_div]))

/-- Deterministic prefixes use the same operator cap at every positive width. -/
private lemma external_trace_bound {n : ℕ} (u : List (Fin D)) (B : Fin D → Square (n + 1))
    {R : ℝ} (hB : ∀ d, Programs.Stab.OpNormLe (B d) R) :
    |normalizedTrace (u.map B).prod| ≤ |R| ^ u.length := by
  have hp : ‖(u.map B).prod‖ ≤ |R| ^ u.length := by
    induction u with
    | nil => simp
    | cons d u ih =>
      have hd := (UniformInTime.Tanh.opNormLe_iff_norm_le (B d) (abs_nonneg R)).1
        (by simpa only [Programs.Stab.OpNormLe, sq_abs] using hB d)
      simp only [List.map_cons, List.prod_cons, List.length_cons, pow_succ']
      exact (norm_mul_le _ _).trans (mul_le_mul hd ih (norm_nonneg _) (abs_nonneg _))
  rw [normalizedTrace, abs_div, abs_of_nonneg (Nat.cast_nonneg (α := ℝ) (n + 1))]
  apply (div_le_iff₀ (by positivity)).2
  exact (abs_trace_le_width _).trans ((mul_le_mul_of_nonneg_left hp (Nat.cast_nonneg _)).trans_eq
    (mul_comm _ _))

/-- Bounds on both the planar value and its width-scaled error compose under a cut. -/
private def TraceEstimate (N C a p : ℝ) : Prop := |p| ≤ C ∧ |a - p| * N ≤ C

/-- Expand the difference of products before bounding the two errors separately. -/
private lemma TraceEstimate.mul {N C E a b p q : ℝ} (hN : 1 ≤ N)
    (ha : TraceEstimate N C a p) (hb : TraceEstimate N E b q) :
    TraceEstimate N (3 * C * E) (a * b) (p * q) := by
  have hC := (abs_nonneg _).trans ha.1
  have hE := (abs_nonneg _).trans hb.1
  have hN' : 0 ≤ N := zero_le_one.trans hN
  have hbq := (le_mul_of_one_le_right (abs_nonneg (b - q)) hN).trans hb.2
  have hbb : |b| ≤ 2 * E := by
    calc |b| = |(b - q) + q| := by ring_nf
         _ ≤ |b - q| + |q| := abs_add_le _ _
         _ ≤ _ := by linarith [hb.1]
  constructor
  · rw [abs_mul]
    exact (mul_le_mul ha.1 hb.1 (abs_nonneg _) hC).trans (by nlinarith [mul_nonneg hC hE])
  · calc
      |a * b - p * q| * N = |(a - p) * b + p * (b - q)| * N := by ring_nf
      _ ≤ (|(a - p) * b| + |p * (b - q)|) * N :=
        mul_le_mul_of_nonneg_right (abs_add_le _ _) (by linarith)
      _ = (|a - p| * N) * |b| + |p| * (|b - q| * N) := by
        simp only [abs_mul]
        ring
      _ ≤ C * (2 * E) + C * E := add_le_add
        (mul_le_mul ha.2 hbb (abs_nonneg _) hC)
        (mul_le_mul ha.1 hb.2 (by positivity) hC)
      _ = _ := by ring

/-- Sum the retained cuts, charging the one-step bias once at the head. -/
private lemma traceEstimate_cuts {ι : Type*} [Fintype ι] {N c a : ℝ}
    (hN : 0 < N) (s p C : ι → ℝ) (hcut : |a - ∑ j, s j| ≤ c / N)
    (hs : ∀ j, TraceEstimate N (C j) (s j) (p j)) :
    TraceEstimate N (|c| + ∑ j, C j) a (∑ j, p j) := by
  constructor
  · exact ((Finset.abs_sum_le_sum_abs _ _).trans
      (Finset.sum_le_sum fun i _ => (hs i).1)).trans (le_add_of_nonneg_left (abs_nonneg _))
  · calc
      |a - ∑ j, p j| * N = |(a - ∑ j, s j) + ∑ j, (s j - p j)| * N := by
        rw [Finset.sum_sub_distrib]
        ring_nf
      _ ≤ (|a - ∑ j, s j| + |∑ j, (s j - p j)|) * N :=
        mul_le_mul_of_nonneg_right (abs_add_le _ _) hN.le
      _ ≤ |c| + (∑ j, |s j - p j|) * N := by
        rw [add_mul]
        exact add_le_add (((le_div_iff₀ hN).1 hcut).trans (le_abs_self _))
          (mul_le_mul_of_nonneg_right (Finset.abs_sum_le_sum_abs _ _) hN.le)
      _ ≤ _ := by
        rw [Finset.sum_mul]
        exact add_le_add le_rfl (Finset.sum_le_sum fun i _ => (hs i).2)

/-- Carry the exterior deterministic product and allow spare fuel on both subwords. -/
private lemma planar_estimate (R : ℝ) (k : ℕ) (v : List (Letter M D)) (hv : v.length ≤ k)
    (u : List (Fin D)) :
    ∃ C : ℝ, ∀ (n : ℕ) (B : Fin D → Square (n + 1)), (∀ d, Programs.Stab.OpNormLe (B d) R) →
      TraceEstimate (n + 1 : ℝ) C (wordMean (u.map Letter.external ++ v) B)
        (planar B k (u.map B).prod v) := by
  classical
  have base (t : ℕ) (l : List (Fin D)) :
      ∃ C : ℝ, ∀ (n : ℕ) (B : Fin D → Square (n + 1)), (∀ d, Programs.Stab.OpNormLe (B d) R) →
        TraceEstimate (n + 1 : ℝ) C (wordMean (M := M) (l.map Letter.external ++ []) B)
          (planar (M := M) B t (l.map B).prod []) := by
    refine ⟨|R| ^ l.length, fun n B hB => ?_⟩
    have he : wordMean (M := M) (l.map Letter.external ++ []) B = normalizedTrace (l.map B).prod := by
      simp [wordMean, wordTrace, List.map_map, Function.comp_def, Letter.eval, Programs.matsLaw]
    rw [he]
    cases t <;> simpa [TraceEstimate, planar, abs_nonneg, pow_nonneg (abs_nonneg R)] using
      external_trace_bound l B hB
  induction k generalizing u v with
  | zero =>
    have : v = [] := List.eq_nil_of_length_eq_zero (by omega)
    subst v
    exact base 0 u
  | succ k ih =>
    cases v with
    | nil => exact base (k + 1) u
    | cons l v =>
      have hv' : v.length ≤ k := Nat.le_of_succ_le_succ hv
      cases l with
      | external d =>
        simpa [List.map_append, List.prod_append, List.append_assoc, planar] using
          ih v hv' (u ++ [d])
      | weight w t =>
        obtain ⟨c, hcut⟩ := word_mean_cut u w t v R
        let I := Fin v.length
        have inside (j : I) := ih (v.take j.val) (by
          rw [List.length_take]
          exact (min_le_right _ _).trans hv') []
        have outside (j : I) := ih (v.drop (j.val + 1)) (by
          rw [List.length_drop]
          exact (Nat.sub_le _ _).trans hv') u
        choose L hL using inside
        choose U hU using outside
        let C (j : I) : ℝ := if opposite w t (v.get j) then 3 * L j * U j else 0
        refine ⟨|c| + ∑ j, C j, fun n B hB => ?_⟩
        simp only [planar]
        apply traceEstimate_cuts (by positivity : 0 < (n + 1 : ℝ)) _ _ C (hcut n B hB)
        intro j
        by_cases hj : opposite w t (v.get j) = true <;> rw [List.get_eq_getElem] at hj
        · simpa [C, hj] using (TraceEstimate.mul (by linarith [Nat.cast_nonneg (α := ℝ) n] :
              1 ≤ (n + 1 : ℝ))
            (hL j n B hB) (hU j n B hB))
        · simp [hj, C, TraceEstimate]

/-- Gaussian integration by parts leaves the opposite-orientation planar cuts at leading order. -/
theorem word_mean_planar (v : List (Letter M D)) (R : ℝ) :
    ∃ C : ℝ, ∀ (n : ℕ) (B : Fin D → Square (n + 1)),
      (∀ d, Programs.Stab.OpNormLe (B d) R) →
      |wordMean v B - planarTrace v B| ≤ C / (n + 1 : ℝ) := by
  obtain ⟨C, hC⟩ := planar_estimate R v.length v le_rfl []
  refine ⟨C, fun n B hB => (le_div_iff₀ (by positivity)).2 ?_⟩
  simpa [planarTrace] using (hC n B hB).2

#print axioms word_covariance_bound
#print axioms word_mean_cut
#print axioms word_mean_planar

open ProbabilityTheory

/-- Jensen for the exponential also allows an infinite exponential moment. -/
private lemma exp_integral_le_lintegral {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}
    [IsProbabilityMeasure μ] {f : Ω → ℝ} (hf : Integrable f μ) :
    ENNReal.ofReal (Real.exp (∫ x, f x ∂μ)) ≤ ∫⁻ x, ENNReal.ofReal (Real.exp (f x)) ∂μ := by
  by_cases hi : Integrable (fun x => Real.exp (f x)) μ
  · rw [← ofReal_integral_eq_lintegral_ofReal hi (ae_of_all _ fun x => (Real.exp_pos _).le)]
    exact ENNReal.ofReal_le_ofReal (convexOn_exp.map_integral_le Real.continuous_exp.continuousOn
      isClosed_univ (ae_of_all _ fun _ => Set.mem_univ _) hf hi)
  · have hm := Real.continuous_exp.comp_aestronglyMeasurable hf.aestronglyMeasurable
    have ht : (∫⁻ x, ENNReal.ofReal (Real.exp (f x)) ∂μ) = ⊤ := by
      by_contra h
      exact hi ((lintegral_ofReal_ne_top_iff_integrable hm (ae_of_all μ fun x => (Real.exp_pos _).le)).mp h)
    rw [ht]
    exact le_top

/-- Rotation makes the directional derivative conditionally a one-dimensional Gaussian. -/
private lemma smooth_gaussian_pair {q : ℕ} {F : EuclideanSpace ℝ (Fin q) → ℝ} {K : NNReal}
    (hF : LipschitzWith K F) (hs : ContDiff ℝ 1 F) (s : ℝ) :
    let γ := stdGaussian (EuclideanSpace ℝ (Fin q))
    (∫⁻ z, ENNReal.ofReal (Real.exp (s * (F z.2 - F z.1))) ∂γ.prod γ) ≤
      ENNReal.ofReal (Real.exp ((s * (Real.pi / 2)) ^ 2 * (K : ℝ) ^ 2 / 2)) := by
  let E := EuclideanSpace ℝ (Fin q)
  let γ := stdGaussian E
  let a := Real.pi / 2
  let Z (u : ℝ) (z : E × E) := Real.cos (a * u) • z.1 + Real.sin (a * u) • z.2
  let V (u : ℝ) (z : E × E) := -Real.sin (a * u) • z.1 + Real.cos (a * u) • z.2
  let L := fderiv ℝ F
  let J (u : ℝ) (z : E × E) := (s * a) * L (Z u z) (V u z)
  have hL : Continuous (fun z : E × E => L z.1 z.2) := hs.continuous_fderiv_apply one_ne_zero
  have hJ : Continuous (fun p : ℝ × (E × E) => J p.1 p.2) := by
    have hp : Continuous (fun p : ℝ × (E × E) => (Z p.1 p.2, V p.1 p.2)) := by
      dsimp [Z, V]
      fun_prop
    exact continuous_const.mul (hL.comp hp)
  let ν : Measure ℝ := volume.restrict (Set.Ioc 0 1)
  letI : IsProbabilityMeasure ν := ⟨by simp [ν, Real.volume_Ioc]⟩
  have hpath (z : E × E) : s * (F z.2 - F z.1) = ∫ u, J u z ∂ν := by
    have hu (u : ℝ) : HasDerivAt (fun t => Z t z) (a • V u z) u := by
      have hd : HasDerivAt (fun t : ℝ => a * t) a u := by
        simpa using (hasDerivAt_id u).const_mul a
      convert (hd.cos.smul_const z.1).add (hd.sin.smul_const z.2) using 1 <;>
        simp [Z, V, smul_add, smul_smul, mul_comm]
    have hd (u : ℝ) : HasDerivAt (fun t => s * F (Z t z)) (J u z) u := by
      have h := hs.differentiable_one.differentiableAt.hasFDerivAt.comp_hasDerivAt u (hu u)
      refine (h.const_mul s).congr_deriv ?_
      simp only [J, L, ContinuousLinearMap.map_smul, smul_eq_mul]
      ring
    have hc : Continuous (fun u => J u z) := by
      have h1 : Continuous (fun u : ℝ => ((u, z) : ℝ × (E × E))) :=
        continuous_id.prodMk continuous_const
      have h2 := hJ.comp h1
      simp only [Function.comp_def] at h2
      exact h2
    have hft := intervalIntegral.integral_eq_sub_of_hasDerivAt (a := 0) (b := 1)
      (fun u _ => hd u) (hc.intervalIntegrable 0 1)
    rw [intervalIntegral.integral_of_le zero_le_one] at hft
    simpa [ν, Z, a, mul_sub] using hft.symm
  let H (z : E × E) := ENNReal.ofReal (Real.exp ((s * a) * L z.1 z.2))
  have hH : Measurable H :=
    ENNReal.measurable_ofReal.comp (Real.continuous_exp.comp (continuous_const.mul hL)).measurable
  have hfixed (u : ℝ) : (∫⁻ z, ENNReal.ofReal (Real.exp (J u z)) ∂γ.prod γ) =
      ∫⁻ z, H z ∂γ.prod γ := by
    have hrot : (γ.prod γ).map (fun z => (Z u z, V u z)) = γ.prod γ :=
      IsGaussian.map_rotation_eq_self (μ := γ) (by simp [γ, id_def]) (a * u)
    calc
      _ = ∫⁻ z, H z ∂(γ.prod γ).map (fun z => (Z u z, V u z)) :=
        (lintegral_map hH (by
          dsimp [Z, V]
          fun_prop)).symm
      _ = _ := by rw [hrot]
  have hslice (x : E) :
      (∫⁻ y, H (x, y) ∂γ) ≤ ENNReal.ofReal (Real.exp ((s * a) ^ 2 * (K : ℝ) ^ 2 / 2)) := by
    let v := (‖L x‖ ^ 2).toNNReal
    have hlaw : HasLaw (L x) (gaussianReal 0 v) γ := ⟨(L x).continuous.aemeasurable, by
      simp only [γ, v, IsGaussian.map_eq_gaussianReal]
      rw [integral_strongDual_stdGaussian (L x), variance_dual_stdGaussian (L x)]⟩
    have hi : Integrable (fun y => Real.exp ((s * a) * L x y)) γ :=
      hlaw.integrable_comp (integrable_exp_mul_gaussianReal (s * a))
    rw [show (fun y => H (x, y)) = (fun y => ENNReal.ofReal (Real.exp ((s * a) * L x y))) from rfl,
      ← ofReal_integral_eq_lintegral_ofReal hi (ae_of_all _ fun _ => (Real.exp_pos _).le)]
    apply ENNReal.ofReal_le_ofReal
    change mgf (L x) γ (s * a) ≤ _
    rw [mgf_gaussianReal hlaw]
    apply Real.exp_le_exp.mpr
    rw [zero_mul, zero_add, show (v : ℝ) = ‖L x‖ ^ 2 from Real.coe_toNNReal _ (sq_nonneg _)]
    have hn : ‖L x‖ ≤ K := norm_fderiv_le_of_lipschitz ℝ hF
    nlinarith [mul_le_mul_of_nonneg_right (pow_le_pow_left₀ (norm_nonneg (L x)) hn 2)
      (sq_nonneg (s * a))]
  calc
    _ ≤ ∫⁻ z, ∫⁻ u, ENNReal.ofReal (Real.exp (J u z)) ∂ν ∂γ.prod γ := by
      refine lintegral_mono fun z => ?_
      rw [hpath]
      exact exp_integral_le_lintegral
        ((hJ.comp (continuous_id.prodMk continuous_const)).integrableOn_Icc.mono_set Set.Ioc_subset_Icc_self)
    _ = ∫⁻ u, ∫⁻ z, ENNReal.ofReal (Real.exp (J u z)) ∂γ.prod γ ∂ν := by
      apply lintegral_lintegral_swap
      exact (ENNReal.continuous_ofReal.comp (Real.continuous_exp.comp (hJ.comp continuous_swap))).aemeasurable
    _ = ∫⁻ z, H z ∂γ.prod γ := by simp only [hfixed, lintegral_const, measure_univ, mul_one]
    _ ≤ _ := by
      rw [lintegral_prod _ hH.aemeasurable]
      simpa using lintegral_mono (μ := γ) hslice

/-- The Gaussian rotation bound has a dimension-independent exponent for Euclidean Lipschitz tests. -/
theorem gaussian_lipschitz_tail {q : ℕ} (F : EuclideanSpace ℝ (Fin q) → ℝ) (K : NNReal)
    (hK : 0 < K) (hF : LipschitzWith K F) (t : ℝ) (ht : 0 < t) :
    let γ := ProbabilityTheory.stdGaussian (EuclideanSpace ℝ (Fin q))
    γ {x | t ≤ |F x - ∫ y, F y ∂γ|} ≤
      ENNReal.ofReal (2 * Real.exp (-(2 * t ^ 2) / (Real.pi ^ 2 * (K : ℝ) ^ 2))) := by
  classical
  let E := EuclideanSpace ℝ (Fin q)
  let γ := stdGaussian E
  let X (x : E) := F x - ∫ y, F y ∂γ
  let a := Real.pi / 2
  let c : NNReal := ⟨(a * (K : ℝ)) ^ 2, sq_nonneg _⟩
  have hiF : Integrable F γ := by
    apply (integrable_norm_iff hF.continuous.aestronglyMeasurable).mp
    simpa [γ, Real.norm_eq_abs] using Poincare.integrable_abs_pow hF 0 1
  have hpair (s : ℝ) :
      (∫⁻ z, ENNReal.ofReal (Real.exp (s * (F z.2 - F z.1))) ∂γ.prod γ) ≤
        ENNReal.ofReal (Real.exp ((s * a) ^ 2 * (K : ℝ) ^ 2 / 2)) := by
    let e := PiLp.continuousLinearEquiv 2 ℝ (fun _ : Fin q => ℝ)
    have hcoord : Poincare.EuclLip (K : ℝ) (F ∘ e.symm) := by
      intro x y
      simpa [e, EuclideanSpace.dist_eq, Real.dist_eq, sq_abs] using hF.dist_le_mul (e.symm x) (e.symm y)
    let b := (s * a) ^ 2 * (K : ℝ) ^ 2 / 2
    have hlim : Tendsto (fun δ : ℝ => ENNReal.ofReal (Real.exp (2 * |s| * δ + b)))
        (𝓝[>] 0) (𝓝 (ENNReal.ofReal (Real.exp b))) := by
      have hc : Continuous (fun δ : ℝ => ENNReal.ofReal (Real.exp (2 * |s| * δ + b))) :=
        ENNReal.continuous_ofReal.comp
          (Real.continuous_exp.comp ((continuous_const.mul continuous_id).add continuous_const))
      simpa using (hc.continuousAt (x := 0)).tendsto.mono_left (nhdsWithin_le_nhds (s := Set.Ioi 0))
    apply le_of_tendsto_of_tendsto tendsto_const_nhds hlim
    filter_upwards [self_mem_nhdsWithin] with δ hδ
    obtain ⟨g, hgs, hgl, hgδ⟩ := Poincare.exists_smooth_euclLip hcoord (show 0 < δ from hδ)
    let G := g ∘ e
    have hG : LipschitzWith K G := LipschitzWith.of_dist_le_mul fun x y => by
      simpa [G, e, EuclideanSpace.dist_eq, Real.dist_eq, sq_abs] using hgl (e x) (e y)
    have hsG : ContDiff ℝ 1 G := (hgs.of_le (by exact_mod_cast le_top) : ContDiff ℝ 1 g).comp e.contDiff
    have hclose (x : E) : |g (e x) - F x| ≤ δ := by simpa using hgδ (e x)
    calc
      _ ≤ ∫⁻ z : E × E, ENNReal.ofReal (Real.exp (2 * |s| * δ)) *
          ENNReal.ofReal (Real.exp (s * (G z.2 - G z.1))) ∂γ.prod γ := by
        refine lintegral_mono fun z => ?_
        rw [← ENNReal.ofReal_mul (Real.exp_pos _).le, ← Real.exp_add]
        apply ENNReal.ofReal_le_ofReal
        apply Real.exp_le_exp.mpr
        have hx : |s * (g (e z.1) - F z.1)| ≤ |s| * δ := by
          rw [abs_mul]
          exact mul_le_mul_of_nonneg_left (hclose _) (abs_nonneg _)
        have hy : |s * (g (e z.2) - F z.2)| ≤ |s| * δ := by
          rw [abs_mul]
          exact mul_le_mul_of_nonneg_left (hclose _) (abs_nonneg _)
        dsimp only [G, Function.comp_apply]
        nlinarith only [(abs_le.mp hx).2, (abs_le.mp hy).1]
      _ ≤ ENNReal.ofReal (Real.exp (2 * |s| * δ)) * ENNReal.ofReal (Real.exp b) := by
        rw [lintegral_const_mul' _ _ ENNReal.ofReal_ne_top]
        exact mul_le_mul_right (smooth_gaussian_pair hG hsG s) _
      _ = _ := by rw [← ENNReal.ofReal_mul (Real.exp_pos _).le, ← Real.exp_add]
  have hFc := hF.continuous
  have hbound (s : ℝ) : (∫⁻ x, ENNReal.ofReal (Real.exp (s * X x)) ∂γ) ≤
      ENNReal.ofReal (Real.exp ((c : ℝ) * s ^ 2 / 2)) := by
    calc
      _ ≤ ∫⁻ y, ∫⁻ x, ENNReal.ofReal (Real.exp (s * (F y - F x))) ∂γ ∂γ := by
        refine lintegral_mono fun y => ?_
        have he : (∫ x, s * (F y - F x) ∂γ) = s * X y := by
          rw [integral_const_mul, integral_sub (integrable_const _) hiF]
          simp [X]
          exact Or.inl rfl
        rw [← he]
        exact exp_integral_le_lintegral (((integrable_const (F y)).sub hiF).const_mul s)
      _ = ∫⁻ z, ENNReal.ofReal (Real.exp (s * (F z.2 - F z.1))) ∂γ.prod γ :=
        (lintegral_prod_symm (fun z : E × E => ENNReal.ofReal (Real.exp (s * (F z.2 - F z.1))))
          (ENNReal.continuous_ofReal.comp (Real.continuous_exp.comp (continuous_const.mul
            ((hFc.comp continuous_snd).sub (hFc.comp continuous_fst))))).aemeasurable).symm
      _ ≤ _ := by
        have heq : (s * a) ^ 2 * (K : ℝ) ^ 2 / 2 = (c : ℝ) * s ^ 2 / 2 := by
          show (s * a) ^ 2 * (K : ℝ) ^ 2 / 2 = (a * (K : ℝ)) ^ 2 * s ^ 2 / 2
          ring
        rw [← heq]
        exact hpair s
  have hm (s : ℝ) : AEStronglyMeasurable (fun x => Real.exp (s * X x)) γ := by
    exact (Real.continuous_exp.comp (continuous_const.mul (hFc.sub continuous_const))).aestronglyMeasurable
  have hi (s : ℝ) : Integrable (fun x => Real.exp (s * X x)) γ :=
    (lintegral_ofReal_ne_top_iff_integrable (hm s) (ae_of_all _ fun _ => (Real.exp_pos _).le)).mp
      (ne_top_of_le_ne_top ENNReal.ofReal_ne_top (hbound s))
  have hsub : HasSubgaussianMGF X c γ := ⟨hi, fun s => by
    have h := hbound s
    rw [← ofReal_integral_eq_lintegral_ofReal (hi s) (ae_of_all _ fun _ => (Real.exp_pos _).le)] at h
    exact (ENNReal.ofReal_le_ofReal_iff (Real.exp_pos _).le).mp h⟩
  have hc : -(t ^ 2) / (2 * (c : ℝ)) = -(2 * t ^ 2) / (Real.pi ^ 2 * (K : ℝ) ^ 2) := by
    have hc' : (c : ℝ) = (Real.pi / 2 * (K : ℝ)) ^ 2 := rfl
    have hK' : (K : ℝ) ≠ 0 := by exact_mod_cast hK.ne'
    have hpi := Real.pi_ne_zero
    rw [hc']
    field_simp
  let b := Real.exp (-(2 * t ^ 2) / (Real.pi ^ 2 * (K : ℝ) ^ 2))
  have htail {Y : E → ℝ} (hY : HasSubgaussianMGF Y c γ) :
      γ {x | t ≤ Y x} ≤ ENNReal.ofReal b := by
    rw [← ENNReal.ofReal_toReal (measure_ne_top γ _)]
    have h := hY.measure_ge_le ht.le
    rw [hc] at h
    exact ENNReal.ofReal_le_ofReal h
  calc
    _ ≤ γ ({x | t ≤ X x} ∪ {x | t ≤ (-X) x}) := measure_mono fun x hx => by
      change t ≤ |X x| at hx
      by_cases h : 0 ≤ X x
      · exact Or.inl (by simpa [abs_of_nonneg h] using hx)
      · exact Or.inr (by simpa [abs_of_neg (lt_of_not_ge h)] using hx)
    _ ≤ _ := measure_union_le _ _
    _ ≤ ENNReal.ofReal b + ENNReal.ofReal b := add_le_add (htail hsub) (htail hsub.neg)
    _ = _ := by rw [← ENNReal.ofReal_add (Real.exp_pos _).le (Real.exp_pos _).le, ← two_mul]

/-- Compose two Euclidean operator bounds in the coordinates used by the engine. -/
private lemma word_op_mul {n : ℕ} {A B : Square n} {a b : ℝ}
    (hA : Programs.Stab.OpNormLe A a) (hB : Programs.Stab.OpNormLe B b) :
    Programs.Stab.OpNormLe (A * B) (a * b) := by
  intro x
  change ∑ i, ((A * B).mulVec x i) ^ 2 ≤ _
  rw [← Matrix.mulVec_mulVec]
  calc
    _ ≤ a ^ 2 * ∑ j, (B.mulVec x j) ^ 2 := hA (B.mulVec x)
    _ ≤ a ^ 2 * (b ^ 2 * ∑ j, x j ^ 2) := mul_le_mul_of_nonneg_left (hB x) (sq_nonneg _)
    _ = _ := by ring

/-- A single raw-entry perturbation costs one factor of the Euclidean distance in the unscaled trace. -/
private lemma word_letter_perturb {n : ℕ} (hn : 0 < n) (l : Letter M D)
    (x y : EuclideanSpace ℝ (Programs.Idx M n)) (B : Fin D → Square n)
    (Q : Square n) {b : ℝ} (hb : 0 ≤ b) (hQ : Programs.Stab.OpNormLe Q b) :
    |((l.eval (gaussianFamily x.ofLp) B) * Q).trace -
      ((l.eval (gaussianFamily y.ofLp) B) * Q).trace| ≤ b * dist x y := by
  classical
  cases l with
  | external d => simpa [Letter.eval] using mul_nonneg hb (dist_nonneg : 0 ≤ dist x y)
  | weight w tr =>
    let U (i j : Fin n) := x (w, i, j) - y (w, i, j)
    let A (i j : Fin n) := if tr then U j i else U i j
    let z (ij : Fin n × Fin n) := A ij.1 ij.2
    let q (ij : Fin n × Fin n) := Q ij.2 ij.1
    have hu : (∑ i, ∑ j, U i j ^ 2) ≤ dist x y ^ 2 := by
      rw [EuclideanSpace.dist_eq, Real.sq_sqrt (by positivity)]
      simp only [Real.dist_eq, sq_abs, Fintype.sum_prod_type]
      exact Finset.single_le_sum (f := fun m : Fin M => ∑ i : Fin n, ∑ j : Fin n,
        (x (m, i, j) - y (m, i, j)) ^ 2) (fun _ _ => by positivity) (Finset.mem_univ w)
    have hz : ∑ ij, z ij ^ 2 ≤ dist x y ^ 2 := by
      rw [Fintype.sum_prod_type]
      cases tr with
      | false => exact hu
      | true =>
        change (∑ i, ∑ j, U j i ^ 2) ≤ _
        rw [Finset.sum_comm]
        exact hu
    have hq : ∑ ij, q ij ^ 2 ≤ n * b ^ 2 := by
      rw [Fintype.sum_prod_type]
      calc
        _ ≤ ∑ _ : Fin n, b ^ 2 := Finset.sum_le_sum fun i _ => Programs.Univ.sum_sq_col_le hQ i
        _ = _ := by simp
    have hcs := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ z q
    have hscaled : |∑ ij, z ij * q ij| ≤ Real.sqrt n * (b * dist x y) := by
      refine abs_le_of_sq_le_sq ?_ (by positivity)
      rw [mul_pow, Real.sq_sqrt (Nat.cast_nonneg _)]
      have hprod := mul_le_mul hz hq (by positivity) (sq_nonneg _)
      nlinarith only [hcs.trans hprod]
    have htrace : ((Letter.weight w tr).eval (gaussianFamily x.ofLp) B * Q).trace -
          ((Letter.weight w tr).eval (gaussianFamily y.ofLp) B * Q).trace =
          (∑ ij, z ij * q ij) / Real.sqrt n := by
      cases tr <;>
        simp [Letter.eval, gaussianFamily, Programs.blk, Matrix.trace, Matrix.mul_apply,
          Fintype.sum_prod_type, z, q, A, U, ← Finset.sum_sub_distrib, div_eq_inv_mul,
          Finset.mul_sum, sub_mul, mul_sub, mul_assoc]
    rw [htrace, abs_div, abs_of_nonneg (Real.sqrt_nonneg _)]
    exact (div_le_iff₀ (Real.sqrt_pos.2 (Nat.cast_pos.2 hn))).2 (by simpa only [mul_comm (Real.sqrt n)] using hscaled)

/-- Telescoping with a cyclic prefix gives the raw-entry Lipschitz constant on the common ball. -/
private lemma word_ball_dist {n : ℕ} (hn : 0 < n) (v : List (Letter M D))
    (R : ℝ) (B : Fin D → Square n) (hB : ∀ d, Programs.Stab.OpNormLe (B d) R)
    (x y : EuclideanSpace ℝ (Programs.Idx M n))
    (hx : ∀ w, Programs.Stab.OpNormLe (gaussianFamily x.ofLp w) 8)
    (hy : ∀ w, Programs.Stab.OpNormLe (gaussianFamily y.ofLp w) 8) :
    |wordTrace v (gaussianFamily x.ofLp) B - wordTrace v (gaussianFamily y.ofLp) B| ≤
      ((|R| + 8) + 1) ^ v.length * dist x y / n := by
  let C := |R| + 8
  have hC : 0 ≤ C := by
    dsimp [C]
    positivity
  let E (z : EuclideanSpace ℝ (Programs.Idx M n)) := Letter.eval (gaussianFamily z.ofLp) B
  let P (z : EuclideanSpace ℝ (Programs.Idx M n)) (u : List (Letter M D)) := (u.map (E z)).prod
  have he (z : EuclideanSpace ℝ (Programs.Idx M n))
      (hz : ∀ w, Programs.Stab.OpNormLe (gaussianFamily z.ofLp w) 8) (l : Letter M D) :
      Programs.Stab.OpNormLe (E z l) C := by
    have mono {T : Square n} {k : ℝ} (hT : Programs.Stab.OpNormLe T k) (hk : k ^ 2 ≤ C ^ 2) :
        Programs.Stab.OpNormLe T C := fun u => (hT u).trans (mul_le_mul_of_nonneg_right hk (by positivity))
    cases l with
    | external d =>
      apply mono (hB d)
      dsimp [C]
      exact sq_le_sq' (by linarith [neg_abs_le R]) (by linarith [le_abs_self R])
    | weight w tr =>
      have hk : (8 : ℝ) ^ 2 ≤ C ^ 2 :=
        pow_le_pow_left₀ (by norm_num) (le_add_of_nonneg_left (abs_nonneg R)) 2
      cases tr with
      | false => exact mono (hz w) hk
      | true => exact Programs.Stab.opNormLe_transpose (mono (hz w) hk)
  have hI : Programs.Stab.OpNormLe (1 : Square n) 1 := by
    intro u
    change ∑ i, ((1 : Square n).mulVec u i) ^ 2 ≤ _
    simp
  have hp (u : List (Letter M D)) : Programs.Stab.OpNormLe (P y u) (C ^ u.length) := by
    induction u with
    | nil => simpa [P] using hI
    | cons l u ih => simpa [P, pow_succ, mul_comm (C ^ u.length) C] using word_op_mul (he y hy l) ih
  have htel (u : List (Letter M D)) (S : Square n) (b : ℝ) (hb : 0 ≤ b)
      (hS : Programs.Stab.OpNormLe S b) :
      |(S * P x u).trace - (S * P y u).trace| ≤ (C + 1) ^ u.length * b * dist x y := by
    induction u generalizing S b with
    | nil => simpa [P] using mul_nonneg hb (dist_nonneg : 0 ≤ dist x y)
    | cons l u ih =>
      have h₁ := ih (S * E x l) (b * C) (mul_nonneg hb hC) (word_op_mul hS (he x hx l))
      have h₂ := word_letter_perturb hn l x y B (P y u * S) (mul_nonneg (pow_nonneg hC _) hb)
        (word_op_mul (hp u) hS)
      have hcyc (A T : Square n) : (S * A * T).trace = (A * (T * S)).trace := by
        rw [mul_assoc, Matrix.trace_mul_comm S, mul_assoc]
      change |(S * (E x l * P x u)).trace - (S * (E y l * P y u)).trace| ≤ _
      have hdiff : (S * (E x l * P x u)).trace - (S * (E y l * P y u)).trace =
          ((S * E x l * P x u).trace - (S * E x l * P y u).trace) +
          ((E x l * (P y u * S)).trace - (E y l * (P y u * S)).trace) := by
        rw [← hcyc (E x l) (P y u), ← hcyc (E y l) (P y u)]
        simp only [mul_assoc]
        ring
      have hpow := pow_le_pow_left₀ hC (show C ≤ C + 1 by linarith) u.length
      rw [hdiff]
      refine (abs_add_le _ _).trans ((add_le_add h₁ h₂).trans ?_)
      simp only [List.length_cons, pow_succ]
      nlinarith only [mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right hpow hb)
        (show 0 ≤ dist x y from dist_nonneg)]
  have h := htel v 1 1 zero_le_one hI
  simpa [wordTrace, normalizedTrace, P, E, ← sub_div, abs_div, abs_of_nonneg (Nat.cast_nonneg (α := ℝ) n),
    C] using (div_le_div_of_nonneg_right (by simpa only [one_mul, mul_one] using h :
      |(P x v).trace - (P y v).trace| ≤ (C + 1) ^ v.length * dist x y) (Nat.cast_nonneg n))

/-- Gaussian coordinate moments control the entries of each partial product and its trace. -/
private lemma word_trace_allLp {n : ℕ} (v : List (Letter M D)) (B : Fin D → Square n) :
    ReadoutL2.AllLp (Programs.matsLaw M n) (fun G => wordTrace v (gaussianFamily G) B) := by
  let μ := Programs.matsLaw M n
  have hcoord (e : Programs.Idx M n) : ReadoutL2.AllLp μ (fun G => G e) :=
    ReadoutL2.allLp_gaussian.comp (measurePreserving_eval (fun _ => gaussianReal 0 1) e)
  have hl (l : Letter M D) (i j : Fin n) :
      ReadoutL2.AllLp μ (fun G => l.eval (gaussianFamily G) B i j) := by
    cases l with
    | external d => exact ReadoutL2.AllLp.const _
    | weight w tr =>
      cases tr with
      | false => exact (hcoord (w, i, j)).const_mul _
      | true => exact (hcoord (w, j, i)).const_mul _
  have hp (u : List (Letter M D)) (i j : Fin n) :
      ReadoutL2.AllLp μ (fun G => (u.map (Letter.eval (gaussianFamily G) B)).prod i j) := by
    induction u generalizing i j with
    | nil => exact ReadoutL2.AllLp.const _
    | cons l u ih =>
      exact ReadoutL2.AllLp.sum Finset.univ fun k _ => (hl l i k).mul (ih k j)
  simpa only [wordTrace, normalizedTrace, Matrix.trace, Matrix.diag_apply, div_eq_inv_mul] using
    (ReadoutL2.AllLp.sum Finset.univ fun i _ => hp v i i).const_mul (n : ℝ)⁻¹

/-- On a common Gaussian operator ball the fixed-test fluctuation tail has speed n². -/
theorem word_localized_tail (v : List (Letter M D)) (R ε : ℝ) (hε : 0 < ε) :
    ∃ c : ℝ, 0 < c ∧ ∀ᶠ n : ℕ in atTop, ∀ (B : Fin D → Square (n + 1)),
      (∀ d, Programs.Stab.OpNormLe (B d) R) →
      (Programs.matsLaw M (n + 1))
        {G | (∀ w, Programs.Stab.OpNormLe (gaussianFamily G w) 8) ∧
          ε ≤ |wordTrace v (gaussianFamily G) B - wordMean v B|} ≤
        ENNReal.ofReal (Real.exp (-c * (n + 1 : ℝ) ^ 2)) := by
  classical
  let L := ((|R| + 8) + 1) ^ v.length
  let d := ε / (4 * L)
  let c := d ^ 2 / Real.pi ^ 2
  have hL : 0 < L := by
    dsimp [L]
    positivity
  have hd : 0 < d := div_pos hε (by positivity)
  have hc : 0 < c := div_pos (sq_pos_of_pos hd) (sq_pos_of_pos Real.pi_pos)
  have hdL : d * (4 * L) = ε := div_mul_cancel₀ _ (by positivity)
  obtain ⟨C, hcov⟩ := word_covariance_bound v v R
  let bad (k : ℕ) := {G : Programs.Idx M k → ℝ | ¬ ∀ w, Programs.Stab.OpNormLe (gaussianFamily G w) 8}
  have hob : ∀ᶠ n : ℕ in atTop, (Programs.matsLaw M (n + 1)).real (bad (n + 1)) ≤ 1 / 4 := by
    let U (k : ℕ) (w : Fin M) := {G : Programs.Idx M k → ℝ |
      ¬ Programs.Stab.OpNormLe (fun i j => Programs.blk G w i j / Real.sqrt k) 8}
    have ht : Tendsto (fun k => ∑ w, Programs.matsLaw M k (U k w)) atTop (𝓝 0) := by
      simpa [U] using tendsto_finsetSum (Finset.univ : Finset (Fin M))
        (fun w _ => Programs.Stab.opNormBoundC_eight M w)
    have hsmall := (ht.comp (tendsto_add_atTop_nat 1)).eventually
      (gt_mem_nhds (show 0 < ENNReal.ofReal (1 / 4 : ℝ) by positivity))
    filter_upwards [hsmall] with n hn
    let k := n + 1
    have heq : bad k = ⋃ w, U k w := by
      ext G
      simp [bad, U, gaussianFamily, Programs.Stab.OpNormLe, div_eq_inv_mul]
    have hle : Programs.matsLaw M k (bad k) ≤ ENNReal.ofReal (1 / 4 : ℝ) := by
      rw [heq]
      exact (measure_iUnion_fintype_le _ _).trans (le_of_lt hn)
    simpa only [measureReal_def, ENNReal.toReal_ofReal (by norm_num : (0 : ℝ) ≤ 1 / 4)]
      using ENNReal.toReal_mono ENNReal.ofReal_ne_top hle
  have hlarge (b : ℝ) : ∀ᶠ n : ℕ in atTop, b ≤ (n : ℝ) := tendsto_natCast_atTop_atTop.eventually_ge_atTop b
  refine ⟨c, hc, ?_⟩
  filter_upwards [hob, hlarge (4 * |C| / (ε / 2) ^ 2), hlarge (Real.sqrt 2 / d), hlarge (1 / c)]
    with n hop hnC hnd hnc
  intro B hB
  let k := n + 1
  let N : ℝ := k
  have hN : (n : ℝ) ≤ N := by
    dsimp [N, k]
    push_cast
    linarith
  have hN0 : 0 < N := Nat.cast_pos.mpr (Nat.succ_pos n)
  have hN₂ : (n : ℝ) ≤ N ^ 2 := by
    dsimp [N, k]
    push_cast
    nlinarith [sq_nonneg (n : ℝ)]
  have hmean := (div_le_iff₀ hd).mp (hnd.trans hN)
  have hcoef := (div_le_iff₀ hc).mp (hnc.trans hN₂)
  let μ := Programs.matsLaw M k
  change μ.real (bad k) ≤ 1 / 4 at hop
  let T (G : Programs.Idx M k → ℝ) := wordTrace v (gaussianFamily G) B
  let m := wordMean v B
  let W := {G | ε / 2 ≤ |T G - m|}
  have hw : μ.real W ≤ 1 / 4 := by
    have hi : Integrable (fun G => (T G - m) ^ 2) μ :=
      ((word_trace_allLp v B).memLp_two.sub (memLp_const m)).integrable_sq
    have hM := mul_meas_ge_le_integral_of_nonneg (ae_of_all μ fun G => sq_nonneg (T G - m)) hi ((ε / 2) ^ 2)
    have hsub : W ⊆ {G | (ε / 2) ^ 2 ≤ (T G - m) ^ 2} := fun G hG => by
      simpa only [Set.mem_setOf_eq, sq_abs] using pow_le_pow_left₀ (by positivity : 0 ≤ ε / 2) hG 2
    have hvar : (∫ G, (T G - m) ^ 2 ∂μ) ≤ C / N ^ 2 := by
      have h := (le_abs_self _).trans (hcov n B hB)
      simpa only [T, m, μ, N, k, Nat.cast_succ, sq] using h
    have hp := ((mul_le_mul_of_nonneg_left (measureReal_mono (μ := μ) hsub)
      (sq_nonneg (ε / 2))).trans hM).trans hvar
    have hC := (div_le_iff₀ (sq_pos_of_pos (half_pos hε))).mp (hnC.trans hN₂)
    have hfrac : C / N ^ 2 ≤ (ε / 2) ^ 2 * (1 / 4) := by
      apply (div_le_iff₀ (sq_pos_of_pos hN0)).2
      nlinarith only [hC, le_abs_self C]
    exact le_of_mul_le_mul_left (hp.trans hfrac) (sq_pos_of_pos (half_pos hε))
  let E := EuclideanSpace ℝ (Programs.Idx M k)
  let q := Module.finrank ℝ E
  let F := EuclideanSpace ℝ (Fin q)
  let e := (stdOrthonormalBasis ℝ E).repr
  let f (G : Programs.Idx M k → ℝ) : F := e (WithLp.toLp 2 G)
  let g (x : F) := (e.symm x).ofLp
  let γ := stdGaussian F
  have hf : Measurable f := e.continuous.measurable.comp (PiLp.continuous_toLp 2 _).measurable
  have hmap : μ.map f = γ := by
    change μ.map (e ∘ WithLp.toLp 2) = γ
    rw [← Measure.map_map e.continuous.measurable (PiLp.continuous_toLp 2 _).measurable,
      show μ.map (WithLp.toLp 2) = stdGaussian E from map_pi_eq_stdGaussian, stdGaussian_map]
  have hgf (G : Programs.Idx M k → ℝ) : g (f G) = G := by simp [g, f]
  -- Distance to this set localizes concentration around the original Gaussian mean.
  let A := {x : F | g x ∉ bad k ∧ |T (g x) - m| < ε / 2}
  have hA : 1 / 2 ≤ γ.real A := by
    have hu : (Set.univ : Set (Programs.Idx M k → ℝ)) ⊆
        (f ⁻¹' A) ∪ (bad k ∪ W) := by
      intro G _
      by_cases h : G ∈ bad k
      · exact Or.inr (Or.inl h)
      by_cases h' : G ∈ W
      · exact Or.inr (Or.inr h')
      · have hdev : |T G - m| < ε / 2 := lt_of_not_ge h'
        exact Or.inl (by simpa [A, hgf] using And.intro h hdev)
    have hmass := (measureReal_mono (μ := μ) hu).trans (measureReal_union_le _ _)
    rw [probReal_univ] at hmass
    have hraw : 1 / 2 ≤ μ.real (f ⁻¹' A) := by linarith [measureReal_union_le (μ := μ) (bad k) W]
    refine hraw.trans (ENNReal.toReal_mono (measure_ne_top _ _) ?_)
    rw [← hmap]
    exact Measure.le_map_apply hf.aemeasurable A
  have hne : A.Nonempty := Set.nonempty_iff_ne_empty.mpr fun h => by
    rw [h, measureReal_empty] at hA
    norm_num at hA
  let D₀ (x : F) := Metric.infDist x A
  let a := ∫ x, D₀ x ∂γ
  have ha : a ≤ Real.sqrt 2 := ProgramsAS.integral_infDist_le_sqrt_two hA
  let S := {x : F | d * N ≤ |D₀ x - a|}
  have hS : MeasurableSet S :=
    measurableSet_le measurable_const (((Metric.continuous_infDist_pt A).sub continuous_const).abs.measurable)
  have hdist (G : Programs.Idx M k → ℝ) (hG : ∀ w, Programs.Stab.OpNormLe (gaussianFamily G w) 8)
      (hdev : ε ≤ |T G - m|) : 2 * d * N ≤ D₀ (f G) := by
    apply (Metric.le_infDist hne).2
    intro y hy
    have hy' : g y ∉ bad k ∧ |T (g y) - m| < ε / 2 := hy
    have hyball : ∀ w, Programs.Stab.OpNormLe (gaussianFamily (g y) w) 8 := not_not.mp hy'.1
    have hwrd := word_ball_dist (Nat.succ_pos n) v R B hB (WithLp.toLp 2 G) (e.symm y) hG hyball
    have he : dist (WithLp.toLp 2 G : E) (e.symm y) = dist (f G) y := by
      simpa [f] using (e.isometry.dist_eq (WithLp.toLp 2 G) (e.symm y)).symm
    change |T G - T (g y)| ≤ L * dist (WithLp.toLp 2 G : E) (e.symm y) / N at hwrd
    rw [he] at hwrd
    have hsep : ε / 2 ≤ |T G - T (g y)| := by
      linarith [abs_sub_le (T G) (T (g y)) m, hy'.2]
    have hgap := (le_div_iff₀ hN0).mp (hsep.trans hwrd)
    apply (mul_le_mul_iff_right₀ hL).mp
    have hscale : (d * (4 * L)) * N = ε * N := congrArg (fun z : ℝ => z * N) hdL
    nlinarith only [hgap, hscale]
  calc
    _ ≤ μ (f ⁻¹' S) := measure_mono fun G hG => by
      change d * N ≤ |D₀ (f G) - a|
      have h := hdist G hG.1 hG.2
      exact (show d * N ≤ D₀ (f G) - a by nlinarith only [h, ha, hmean]).trans (le_abs_self _)
    _ = γ S := by rw [← hmap, Measure.map_apply hf hS]
    _ ≤ ENNReal.ofReal (2 * Real.exp (-(2 * (d * N) ^ 2) / (Real.pi ^ 2 * (1 : ℝ) ^ 2))) :=
      gaussian_lipschitz_tail D₀ 1 zero_lt_one (Metric.lipschitz_infDist_pt A) (d * N) (mul_pos hd hN0)
    _ ≤ _ := by
      apply ENNReal.ofReal_le_ofReal
      have h2 : 2 ≤ Real.exp (c * N ^ 2) := by
        nlinarith only [hcoef, Real.add_one_le_exp (c * N ^ 2)]
      have heq : -(2 * (d * N) ^ 2) / (Real.pi ^ 2 * (1 : ℝ) ^ 2) = -(2 * c * N ^ 2) := by
        dsimp [c]
        ring
      rw [heq]
      calc
        _ ≤ Real.exp (c * N ^ 2) * Real.exp (-(2 * c * N ^ 2)) :=
          mul_le_mul_of_nonneg_right h2 (Real.exp_pos _).le
        _ = _ := by
          rw [← Real.exp_add]
          congr 1
          dsimp [N, k]
          push_cast
          ring

variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]

def PlanarAS (P : Measure Ω) (W : (n : ℕ) → Ω → Fin M → Square (n + 1))
    (B : (n : ℕ) → Ω → Fin D → Square (n + 1)) : Prop :=
  ∀ v, ASLimit P (fun n ω => wordTrace v (W n ω) (B n ω) - planarTrace v (B n ω)) 0

/-- Gaussian word traces have every finite polynomial moment. -/
private lemma wordTrace_mom {n : ℕ} (v : List (Letter M D)) (B : Fin D → Square n) :
    Mom (fun G => wordTrace v (gaussianFamily G) B) := by
  have hweight (w : Fin M) (i j : Fin n) :
      Mom (fun G => gaussianFamily G w i j) := by
    simpa [gaussianFamily, Programs.blk] using
      (Mom.coord (w, i, j)).const_mul (Real.sqrt n)⁻¹
  have hletter (l : Letter M D) (i j : Fin n) :
      Mom (fun G => Letter.eval (gaussianFamily G) B l i j) := by
    cases l with
    | external d => exact Mom.const (B d i j)
    | weight w tr =>
      cases tr with
      | false => exact hweight w i j
      | true =>
        change Mom (fun G => (gaussianFamily G w).conjTranspose i j)
        simpa only [Matrix.conjTranspose_eq_transpose_of_trivial, Matrix.transpose_apply] using
          hweight w j i
  have hprod (u : List (Letter M D)) :
      MomM (fun G => (u.map (Letter.eval (gaussianFamily G) B)).prod) := by
    induction u with
    | nil => exact MomM.const (1 : Square n)
    | cons l u ih =>
      simpa only [List.map_cons, List.prod_cons] using MomM.mul (hletter l) ih
  exact ((Mom.sum Finset.univ (fun i _ => hprod v i i)).const_mul (n : ℝ)⁻¹).congr fun G => by
    simp only [wordTrace, normalizedTrace, Matrix.trace, Matrix.diag_apply, div_eq_mul_inv, mul_comm]

/-- A fixed inverse-width error is eventually below any positive tolerance. -/
private lemma eventually_width_div_lt (C : ℝ) {ε : ℝ} (hε : 0 < ε) :
    ∀ᶠ n : ℕ in atTop, C / (n + 1 : ℝ) < ε := by
  obtain ⟨N, hN⟩ := exists_nat_gt (C / ε)
  filter_upwards [eventually_ge_atTop N] with n hn
  have hn' : (N : ℝ) ≤ n := by exact_mod_cast hn
  apply (div_lt_iff₀ (by positivity)).2
  calc
    C < (N : ℝ) * ε := (div_lt_iff₀ hε).1 hN
    _ = ε * (N : ℝ) := mul_comm _ _
    _ ≤ ε * (n + 1 : ℝ) := mul_le_mul_of_nonneg_left (by linarith) hε.le

/-- The external algebra can contain arbitrary uniformly operator-bounded deterministic matrices. -/
theorem deterministic_planarAS (X : SquareDraw P M) (B : (n : ℕ) → Fin D → Square (n + 1))
    (R : ℝ) (hB : ∀ n d, Programs.Stab.OpNormLe (B n d) R) :
    PlanarAS P X.weight (fun n _ => B n) := by
  intro v
  obtain ⟨C, hC⟩ := word_covariance_bound v v R
  obtain ⟨C', hC'⟩ := word_mean_planar v R
  let F (n : ℕ) (G : Programs.Idx M (n + 1) → ℝ) :=
    wordTrace v (gaussianFamily G) (B n) - wordMean v (B n)
  have htail (ε : ℝ) (hε : 0 < ε) :
      ∑' n, Programs.matsLaw M (n + 1) {G | ε ≤ |F n G|} ≠ ∞ := by
    have hsum := Rate.tsum_inv_sq_ne_top (C := ENNReal.ofReal (C / ε ^ 2)) ENNReal.ofReal_ne_top
    refine ne_top_of_le_ne_top hsum (ENNReal.tsum_le_tsum fun n => ?_)
    have hi : Integrable (fun G => F n G ^ 2) (Programs.matsLaw M (n + 1)) :=
      ((wordTrace_mom v (B n)).sub (Mom.const (wordMean v (B n)))).memLp_two.integrable_sq
    have hm := mul_meas_ge_le_integral_of_nonneg (ae_of_all _ fun G => sq_nonneg (F n G)) hi (ε ^ 2)
    have hsets : {G | ε ^ 2 ≤ F n G ^ 2} = {G | ε ≤ |F n G|} := by
      ext G
      change ε ^ 2 ≤ F n G ^ 2 ↔ ε ≤ |F n G|
      rw [← sq_abs (F n G)]
      exact sq_le_sq₀ hε.le (abs_nonneg _)
    rw [hsets] at hm
    have hv : (∫ G, F n G ^ 2 ∂(Programs.matsLaw M (n + 1))) ≤ C / (n + 1 : ℝ) ^ 2 := by
      simp only [F, pow_two]
      exact (le_abs_self _).trans (by simpa only [pow_two] using hC n (B n) (hB n))
    have hreal : ((Programs.matsLaw M (n + 1)) {G | ε ≤ |F n G|}).toReal ≤
        (C / ε ^ 2) / (n + 1 : ℝ) ^ 2 := by
      calc
        _ ≤ (C / (n + 1 : ℝ) ^ 2) / ε ^ 2 :=
          (le_div_iff₀ (sq_pos_of_pos hε)).2 (by simpa only [measureReal_def, mul_comm] using hm.trans hv)
        _ = (C / ε ^ 2) / (n + 1 : ℝ) ^ 2 := by ring
    calc
      _ = ENNReal.ofReal (((Programs.matsLaw M (n + 1)) {G | ε ≤ |F n G|}).toReal) :=
        (ENNReal.ofReal_toReal (measure_ne_top _ _)).symm
      _ ≤ ENNReal.ofReal ((C / ε ^ 2) / (n + 1 : ℝ) ^ 2) := ENNReal.ofReal_le_ofReal hreal
      _ = _ := by
        simpa only [Nat.cast_succ] using Rate.ofReal_div_sq (C / ε ^ 2) (Nat.succ_ne_zero n)
  have hcenter := ProgramsAS.ae_tendsto_of_summable (X := F) (c := 0)
    (fun ε hε => by simpa only [sub_zero] using htail ε hε)
    P X.raw (fun n => (X.law n).measurable) (fun n => (X.law n).map_eq)
  have hbias : Tendsto (fun n => wordMean v (B n) - planarTrace v (B n)) atTop (𝓝 0) := by
    apply Metric.tendsto_atTop.2
    intro ε hε
    apply eventually_atTop.1
    filter_upwards [eventually_width_div_lt C' hε] with n hn
    simpa only [Real.dist_eq, sub_zero] using (hC' n (B n) (hB n)).trans_lt hn
  filter_upwards [hcenter] with ω hω
  have hsum := hω.add hbias
  rw [zero_add] at hsum
  exact hsum.congr' (Eventually.of_forall fun n => by
    dsimp [F, SquareDraw.weight]
    ring)

open scoped Matrix.Norms.L2Operator

/-- The square-sum stability bound is the Euclidean operator-norm bound. -/
private lemma opNormLe_iff_l2 {n : ℕ} (A : Square n) {C : ℝ} (hC : 0 ≤ C) :
    Programs.Stab.OpNormLe A C ↔ ‖A‖ ≤ C := by
  let L := Matrix.toEuclideanCLM (n := Fin n) (𝕜 := ℝ) A
  change Programs.Stab.OpNormLe A C ↔ ‖L‖ ≤ C
  constructor
  · intro h
    refine L.opNorm_le_bound hC fun x => ?_
    apply (sq_le_sq₀ (norm_nonneg _) (mul_nonneg hC (norm_nonneg x))).1
    rw [mul_pow, EuclideanSpace.real_norm_sq_eq, EuclideanSpace.real_norm_sq_eq]
    exact h (WithLp.ofLp x)
  · intro h x
    let y : EuclideanSpace ℝ (Fin n) := WithLp.toLp 2 x
    have hy : ‖L y‖ ≤ C * ‖y‖ :=
      (L.le_opNorm y).trans (mul_le_mul_of_nonneg_right h (norm_nonneg y))
    have hsq := (sq_le_sq₀ (norm_nonneg _) (mul_nonneg hC (norm_nonneg y))).2 hy
    rw [mul_pow, EuclideanSpace.real_norm_sq_eq, EuclideanSpace.real_norm_sq_eq] at hsq
    exact hsq

/-- The normalized trace has operator-norm bound one. -/
private lemma abs_normalizedTrace_le {n : ℕ} (A : Square (n + 1)) :
    |normalizedTrace A| ≤ ‖A‖ := by
  have hdiag (i : Fin (n + 1)) : |A i i| ≤ ‖A‖ := by
    let e : Fin (n + 1) → ℝ := Pi.single i 1
    have hentry (j : Fin (n + 1)) : (∑ k, A j k * e k) = A j i := by
      rw [Finset.sum_eq_single i]
      · simp [e]
      · intro k _ hk
        simp [e, Pi.single_apply, hk, Ne.symm hk]
      · simp
    have he : (∑ j, e j ^ 2) = 1 := by
      rw [Finset.sum_eq_single i]
      · simp [e]
      · intro j _ hj
        simp [e, Pi.single_apply, hj, Ne.symm hj]
      · simp
    have h := (opNormLe_iff_l2 A (norm_nonneg A)).2 le_rfl e
    simp only [hentry, he, mul_one] at h
    apply (sq_le_sq₀ (abs_nonneg _) (norm_nonneg A)).1
    rw [sq_abs]
    exact (Finset.single_le_sum (fun j _ => sq_nonneg (A j i)) (Finset.mem_univ i)).trans h
  rw [normalizedTrace, abs_div, abs_of_nonneg (Nat.cast_nonneg (α := ℝ) (n + 1))]
  apply (div_le_iff₀ (by positivity)).2
  calc
    |A.trace| ≤ ∑ i, |A i i| := by
      simpa only [Matrix.trace, Matrix.diag_apply] using Finset.abs_sum_le_sum_abs (fun i => A i i) Finset.univ
    _ ≤ ∑ _i : Fin (n + 1), ‖A‖ := Finset.sum_le_sum fun i _ => hdiag i
    _ = ‖A‖ * ((n + 1 : ℕ) : ℝ) := by
      simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_comm]

/-- Telescoping a word on an operator ball gives a width-independent modulus. -/
private lemma wordTrace_sub_le {n : ℕ} (v : List (Letter M D))
    (W : Fin M → Square (n + 1)) (B B' : Fin D → Square (n + 1))
    {K δ : ℝ} (hK : 1 ≤ K) (hδ : 0 ≤ δ)
    (hW : ∀ w, ‖W w‖ ≤ K) (hB : ∀ d, ‖B d‖ ≤ K) (hB' : ∀ d, ‖B' d‖ ≤ K)
    (hclose : ∀ d, ‖B d - B' d‖ ≤ δ) :
    |wordTrace v W B - wordTrace v W B'| ≤ (2 * K) ^ v.length * δ := by
  have hK₀ : 0 ≤ K := zero_le_one.trans hK
  have hletter (l : Letter M D) :
      ‖l.eval W B‖ ≤ K ∧ ‖l.eval W B'‖ ≤ K ∧ ‖l.eval W B - l.eval W B'‖ ≤ K * δ := by
    cases l with
    | external d =>
      exact ⟨hB d, hB' d, (hclose d).trans (by simpa using mul_le_mul_of_nonneg_right hK hδ)⟩
    | weight w tr =>
      cases tr
      · simp [Letter.eval, hW w, mul_nonneg hK₀ hδ]
      · have h : ‖(W w).conjTranspose‖ ≤ K := by
          rw [Matrix.l2_opNorm_conjTranspose]
          exact hW w
        simp only [Letter.eval, ↓reduceIte, sub_self, norm_zero]
        exact ⟨h, h, mul_nonneg hK₀ hδ⟩
  let U (B : Fin D → Square (n + 1)) (u : List (Letter M D)) := (u.map (Letter.eval W B)).prod
  have hprod (u : List (Letter M D)) :
      ‖U B u‖ ≤ (2 * K) ^ u.length ∧ ‖U B' u‖ ≤ (2 * K) ^ u.length ∧
        ‖U B u - U B' u‖ ≤ (2 * K) ^ u.length * δ := by
    induction u with
    | nil =>
      have h1 : ‖(1 : Square (n + 1))‖ ≤ 1 := by
        rw [← Matrix.diagonal_one, Matrix.l2_opNorm_diagonal]
        exact (pi_norm_le_iff_of_nonneg zero_le_one).2 fun i => by simp
      simp [U, h1, hδ]
    | cons l u ih =>
      let A := l.eval W B
      let A' := l.eval W B'
      let C := (2 * K) ^ u.length
      have hC : 0 ≤ C := by
        dsimp [C]
        positivity
      have ha : ‖A‖ ≤ K ∧ ‖A'‖ ≤ K ∧ ‖A - A'‖ ≤ K * δ := hletter l
      have hmul : A * U B u - A' * U B' u = (A - A') * U B u + A' * (U B u - U B' u) := by
        rw [sub_mul, mul_sub]
        abel
      rw [List.length_cons, pow_succ']
      change ‖A * U B u‖ ≤ 2 * K * C ∧ ‖A' * U B' u‖ ≤ 2 * K * C ∧
        ‖A * U B u - A' * U B' u‖ ≤ 2 * K * C * δ
      have hbound : K * C ≤ 2 * K * C := by
        exact mul_le_mul_of_nonneg_right (by linarith) hC
      refine ⟨(Matrix.l2_opNorm_mul _ _).trans ((mul_le_mul ha.1 ih.1 (norm_nonneg _) hK₀).trans hbound),
        (Matrix.l2_opNorm_mul _ _).trans ((mul_le_mul ha.2.1 ih.2.1 (norm_nonneg _) hK₀).trans hbound), ?_⟩
      rw [hmul]
      calc
        _ ≤ ‖(A - A') * U B u‖ + ‖A' * (U B u - U B' u)‖ := norm_add_le _ _
        _ ≤ (K * δ) * C + K * (C * δ) := add_le_add
          ((Matrix.l2_opNorm_mul _ _).trans (mul_le_mul ha.2.2 ih.1 (norm_nonneg _) (mul_nonneg hK₀ hδ)))
          ((Matrix.l2_opNorm_mul _ _).trans (mul_le_mul ha.2.1 ih.2.2 (norm_nonneg _) hK₀))
        _ = 2 * K * C * δ := by ring
  change |normalizedTrace (U B v) - normalizedTrace (U B' v)| ≤ _
  have hsub : normalizedTrace (U B v - U B' v) =
      normalizedTrace (U B v) - normalizedTrace (U B' v) := by
    simp only [normalizedTrace, Matrix.trace_sub, sub_div]
  rw [← hsub]
  exact (abs_normalizedTrace_le _).trans (hprod v).2.2

/-- All weights share the same operator ball. -/
private def OnGaussianBall {n : ℕ} (G : Programs.Idx M n → ℝ) : Prop :=
  ∀ w, Programs.Stab.OpNormLe (gaussianFamily G w) 8

/-- The operator-ball complement is summable over positive widths. -/
private lemma gaussianBall_bad_summable (M : ℕ) :
    ∑' n : ℕ, Programs.matsLaw M (n + 1) {G | ¬ OnGaussianBall G} ≠ ∞ := by
  let q := ENNReal.ofReal (81 * Real.exp (-8))
  have hq : q < 1 := ENNReal.ofReal_lt_one.2 Programs.Stab.eighty_one_exp_lt_one
  let A (w : Fin M) (n : ℕ) : Set (Programs.Idx M (n + 1) → ℝ) :=
    {G | ¬ Programs.Stab.OpNormLe (gaussianFamily G w) 8}
  have hA (w : Fin M) : Rate.SummableRate (fun n => Programs.matsLaw M (n + 1) (A w n)) := by
    refine ne_top_of_le_ne_top ((tsum_geometric_lt_top.2 hq).ne) (ENNReal.tsum_le_tsum fun n => ?_)
    have hscale (G : Programs.Idx M (n + 1) → ℝ) :
        gaussianFamily G w = fun i j => Programs.blk G w i j / Real.sqrt (n + 1 : ℝ) := by
      funext i j
      simp [gaussianFamily, div_eq_mul_inv, mul_comm]
    calc
      Programs.matsLaw M (n + 1) (A w n) ≤ ENNReal.ofReal ((81 * Real.exp (-8)) ^ (n + 1)) := by
        simpa only [A, hscale, Nat.cast_succ] using Programs.Stab.opNorm_bad_le M w (n + 1)
      _ = q ^ (n + 1) := by rw [ENNReal.ofReal_pow (by positivity)]
      _ = q ^ n * q := pow_succ q n
      _ ≤ q ^ n := by simpa only [mul_one] using mul_le_mul_right hq.le (q ^ n)
  refine Rate.rateIdeal_summableRate.mono (fun n => ?_)
    (Rate.rateIdeal_summableRate.finset_sum Finset.univ fun w _ => hA w)
  rw [show {G | ¬ OnGaussianBall G} = ⋃ w, A w n by
    ext G
    simp only [OnGaussianBall, A, Set.mem_setOf_eq, Set.mem_iUnion, not_forall]]
  exact measure_iUnion_fintype_le _ _

/-- A planar deviation is counted only inside the common operator ball. -/
private def planarBad {n : ℕ} (v : List (Letter M D)) (t : ℝ) (B : Fin D → Square n) :
    Set (Programs.Idx M n → ℝ) :=
  {G | OnGaussianBall G ∧ t ≤ |wordTrace v (gaussianFamily G) B - planarTrace v B|}

/-- The uniformly vanishing bias preserves the localized Gaussian tail. -/
private lemma planar_localized_tail (v : List (Letter M D)) (R t : ℝ) (ht : 0 < t) :
    ∃ c : ℝ, 0 < c ∧ ∀ᶠ n : ℕ in atTop, ∀ (B : Fin D → Square (n + 1)),
      (∀ d, Programs.Stab.OpNormLe (B d) R) →
      Programs.matsLaw M (n + 1) (planarBad v t B) ≤
        ENNReal.ofReal (Real.exp (-c * (n + 1 : ℝ) ^ 2)) := by
  obtain ⟨c, hc, htail⟩ := word_localized_tail v R (t / 2) (half_pos ht)
  obtain ⟨C, hC⟩ := word_mean_planar v R
  refine ⟨c, hc, ?_⟩
  filter_upwards [htail, eventually_width_div_lt C (half_pos ht)] with n hn hε
  intro B hB
  refine (measure_mono ?_).trans (hn B hB)
  intro G hG
  refine ⟨hG.1, ?_⟩
  have hb := (hC n B hB).trans hε.le
  have htri := abs_sub_le (wordTrace v (gaussianFamily G) B) (wordMean v B) (planarTrace v B)
  linarith [hG.2]

/-- Quadratic exponential decay absorbs any fixed exponential growth in the number of tests. -/
private lemma eventual_mesh_decay {c : ℝ} (hc : 0 < c) (a : ℝ) :
    ∀ᶠ n : ℕ in atTop, ENNReal.ofReal (Real.exp (a * (n + 1 : ℝ) + -c * (n + 1 : ℝ) ^ 2)) ≤
      ENNReal.ofReal (Real.exp (-1)) ^ n := by
  filter_upwards [eventually_width_div_lt (a + 1) hc] with n hn
  rw [← ENNReal.ofReal_pow (Real.exp_nonneg _), ← Real.exp_nat_mul]
  apply ENNReal.ofReal_le_ofReal
  apply Real.exp_le_exp.mpr
  have hn' := (div_lt_iff₀ (show 0 < (n + 1 : ℝ) by positivity)).1 hn
  have hmul := mul_le_mul_of_nonneg_right hn'.le (show 0 ≤ (n + 1 : ℝ) by positivity)
  nlinarith only [hmul]

/-- For each word one Gaussian event works for all sequences in the bounded diagonal cube. -/
theorem diagonal_planar_uniform (X : SquareDraw P M) (v : List (Letter M D)) (R : ℝ) :
    ∀ᵐ ω ∂P, ∀ b : (n : ℕ) → Fin D → Fin (n + 1) → ℝ, (∀ n d i, |b n d i| ≤ R) →
      Tendsto (fun n =>
        let B := fun d => Matrix.diagonal (b n d)
        wordTrace v (X.weight n ω) B - planarTrace v B) atTop (𝓝 0) := by
  classical
  let S := max 1 R
  let K := max 8 S
  let L := (2 * K) ^ v.length
  have hS : 0 ≤ S := zero_le_one.trans (le_max_left _ _)
  have hK : 1 ≤ K := (by norm_num : (1 : ℝ) ≤ 8).trans (le_max_left _ _)
  have hL : 0 < L := pow_pos (mul_pos (by norm_num) (zero_lt_one.trans_le hK)) _
  let B {n : ℕ} (b : Fin D → Fin (n + 1) → ℝ) := fun d => Matrix.diagonal (b d)
  have hdiag {n : ℕ} (b : Fin D → Fin (n + 1) → ℝ) (hb : ∀ d i, |b d i| ≤ S) (d : Fin D) :
      ‖B b d‖ ≤ S := by
    change ‖Matrix.diagonal (b d)‖ ≤ S
    rw [Matrix.l2_opNorm_diagonal]
    exact (pi_norm_le_iff_of_nonneg hS).2 fun i => by simpa only [Real.norm_eq_abs] using hb d i
  have hmod {n : ℕ} (G : Programs.Idx M (n + 1) → ℝ) (hG : OnGaussianBall G)
      (b b' : Fin D → Fin (n + 1) → ℝ) (hb : ∀ d i, |b d i| ≤ S) (hb' : ∀ d i, |b' d i| ≤ S)
      {δ : ℝ} (hδ : 0 ≤ δ) (hclose : ∀ d i, |b d i - b' d i| ≤ δ) :
      |wordTrace v (gaussianFamily G) (B b) - wordTrace v (gaussianFamily G) (B b')| ≤ L * δ := by
    refine wordTrace_sub_le v _ _ _ hK hδ
      (fun w => ((opNormLe_iff_l2 _ (by norm_num)).1 (hG w)).trans (le_max_left _ _))
      (fun d => (hdiag b hb d).trans (le_max_right _ _))
      (fun d => (hdiag b' hb' d).trans (le_max_right _ _)) (fun d => ?_)
    have hsub : B b d - B b' d = Matrix.diagonal (b d - b' d) := by
      ext i j
      by_cases hij : i = j <;> simp [B, Matrix.diagonal, hij]
    rw [hsub, Matrix.l2_opNorm_diagonal]
    exact (pi_norm_le_iff_of_nonneg hδ).2 fun i => by
      simpa only [Pi.sub_apply, Real.norm_eq_abs] using hclose d i
  have hc (t : ℝ) (ht : 0 < t) :
      ∀ᵐ ω ∂P, ∀ᶠ n : ℕ in atTop, ∀ b : Fin D → Fin (n + 1) → ℝ,
        (∀ d i, |b d i| ≤ S) →
        |wordTrace v (X.weight n ω) (B b) - planarTrace v (B b)| ≤ 5 * t := by
    let δ := t / L
    have hδ : 0 < δ := div_pos ht hL
    have hIcc : IsCompact (Set.Icc (-S) S) := isCompact_Icc
    obtain ⟨s, hs, hfinite, hcover⟩ := Metric.finite_approx_of_totallyBounded hIcc.totallyBounded δ hδ
    letI : Fintype s := hfinite.fintype
    let Grid (n : ℕ) := Fin D → Fin (n + 1) → s
    let grid {n : ℕ} (j : Grid n) (d : Fin D) (i : Fin (n + 1)) : ℝ := j d i
    have hgrid {n : ℕ} (j : Grid n) (d : Fin D) (i : Fin (n + 1)) : |grid j d i| ≤ S :=
      abs_le.2 (hs (j d i).property)
    let a := (D : ℝ) * Real.log ((Fintype.card s : ℝ) + 1)
    have hcard (n : ℕ) : (Fintype.card (Grid n) : ℝ) ≤ Real.exp (a * (n + 1 : ℝ)) := by
      have he : Fintype.card (Grid n) = (Fintype.card s) ^ ((n + 1) * D) := by
        simp only [Grid, Fintype.card_fun, Fintype.card_fin, ← pow_mul]
      rw [he, Nat.cast_pow]
      calc
        _ ≤ ((Fintype.card s : ℝ) + 1) ^ ((n + 1) * D) :=
          pow_le_pow_left₀ (by positivity) (by linarith) _
        _ = (Real.exp (Real.log ((Fintype.card s : ℝ) + 1))) ^ ((n + 1) * D) := by
          rw [Real.exp_log (by positivity)]
        _ = _ := by
          rw [← Real.exp_nat_mul]
          congr 1
          dsimp [a]
          push_cast
          ring
    obtain ⟨c, hc, htail⟩ := planar_localized_tail v S t ht
    let r := ENNReal.ofReal (Real.exp (-1))
    have hr : r < 1 := ENNReal.ofReal_lt_one.2 (by
      calc
        Real.exp (-1) < Real.exp 0 := Real.exp_lt_exp.mpr (by norm_num)
        _ = 1 := Real.exp_zero)
    let μ (n : ℕ) := Programs.matsLaw M (n + 1)
    let E (n : ℕ) := {G : Programs.Idx M (n + 1) → ℝ | ¬ OnGaussianBall G} ∪
      ⋃ j : Grid n, planarBad v t (B (grid j))
    have hnet : ∀ᶠ n : ℕ in atTop,
        μ n (⋃ j : Grid n, planarBad v t (B (grid j))) ≤ r ^ n := by
      filter_upwards [htail, eventual_mesh_decay hc a] with n hn hd
      let p := Real.exp (-c * (n + 1 : ℝ) ^ 2)
      calc
        _ ≤ ∑ j : Grid n, μ n (planarBad v t (B (grid j))) := measure_iUnion_fintype_le _ _
        _ ≤ ∑ _j : Grid n, ENNReal.ofReal p := Finset.sum_le_sum fun j _ =>
          hn _ (fun d => (opNormLe_iff_l2 _ hS).2 (hdiag _ (hgrid j) d))
        _ = ENNReal.ofReal ((Fintype.card (Grid n) : ℝ) * p) := by
          rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul, ENNReal.ofReal_mul (Nat.cast_nonneg _),
            ENNReal.ofReal_natCast]
        _ ≤ r ^ n := by
          refine (ENNReal.ofReal_le_ofReal (mul_le_mul_of_nonneg_right (hcard n) (Real.exp_nonneg _))).trans ?_
          change ENNReal.ofReal (Real.exp _ * Real.exp _) ≤ r ^ n
          rw [← Real.exp_add]
          exact hd
    have hrSum := (tsum_geometric_lt_top.2 hr).ne
    have hnetSum := Rate.rateIdeal_summableRate.mono_eventually (fun _ => prob_le_one) hnet hrSum
    have hESum : Rate.SummableRate (fun n => μ n (E n)) :=
      Rate.rateIdeal_summableRate.mono (fun _ => measure_union_le _ _)
        (Rate.rateIdeal_summableRate.add (gaussianBall_bad_summable M) hnetSum)
    let q := ENNReal.ofReal (1 / 4)
    have hsmall {f : ℕ → ℝ≥0∞} (hf : Rate.SummableRate f) :
        ∀ᶠ n in atTop, f n < q :=
      (ENNReal.tendsto_atTop_zero_of_tsum_ne_top hf).eventually
        (gt_mem_nhds (ENNReal.ofReal_pos.2 (by norm_num)))
    have hsingle : ∀ᶠ n : ℕ in atTop, ∀ b : Fin D → Fin (n + 1) → ℝ,
        (∀ d i, |b d i| ≤ S) → μ n (planarBad v t (B b)) < q := by
      filter_upwards [htail, eventual_mesh_decay hc 0, hsmall hrSum] with n hn hd hh
      intro b hb
      have hd' : ENNReal.ofReal (Real.exp (-c * (n + 1 : ℝ) ^ 2)) ≤ r ^ n := by
        simpa only [zero_mul, zero_add] using hd
      exact (hn _ (fun d => (opNormLe_iff_l2 _ hS).2 (hdiag b hb d))).trans_lt (hd'.trans_lt hh)
    have havoid := ProgramsAS.ae_eventually_of_summable (A := E) hESum P X.raw
      (fun n => (X.law n).measurable) (fun n => (X.law n).map_eq)
    filter_upwards [havoid] with ω hω
    filter_upwards [hω, hsmall hESum, hsingle] with n hn hE hbSingle
    intro b hb
    have hmesh (G : Programs.Idx M (n + 1) → ℝ) (hG : G ∉ E n) :
        OnGaussianBall G ∧ ∀ j : Grid n,
          |wordTrace v (gaussianFamily G) (B (grid j)) - planarTrace v (B (grid j))| < t := by
      have hball : OnGaussianBall G := by
        by_contra hbad
        exact hG (Or.inl hbad)
      exact ⟨hball, fun j => lt_of_not_ge fun hj => hG
        (Or.inr (Set.mem_iUnion.2 ⟨j, hball, hj⟩))⟩
    have hround (d : Fin D) (i : Fin (n + 1)) : ∃ z : s, |b d i - (z : ℝ)| < δ := by
      have hi := hcover (abs_le.1 (hb d i))
      obtain ⟨z, hz, hi⟩ := Set.mem_iUnion₂.1 hi
      exact ⟨⟨z, hz⟩, by simpa only [Metric.mem_ball, Real.dist_eq] using hi⟩
    choose j hj using hround
    -- A second draw that works at both diagonal choices transfers the trace modulus to the planar values.
    have hsample : ∃ G, G ∉ E n ∧ G ∉ planarBad v t (B b) := by
      by_contra hnone
      have hu : E n ∪ planarBad v t (B b) = Set.univ := by
        apply Set.eq_univ_of_forall
        intro G
        by_cases hG : G ∈ E n
        · exact Or.inl hG
        · by_cases hG' : G ∈ planarBad v t (B b)
          · exact Or.inr hG'
          · exact (hnone ⟨G, hG, hG'⟩).elim
      have hprob : μ n (E n ∪ planarBad v t (B b)) < 1 := by
        calc
          _ ≤ μ n (E n) + μ n (planarBad v t (B b)) := measure_union_le _ _
          _ ≤ q + q := add_le_add hE.le (hbSingle b hb).le
          _ < 1 := by
            dsimp [q]
            rw [← ENNReal.ofReal_add (by norm_num) (by norm_num)]
            exact ENNReal.ofReal_lt_one.2 (by norm_num)
      rw [hu, measure_univ] at hprob
      exact (lt_irrefl 1) hprob
    obtain ⟨G, hG, hGb⟩ := hsample
    have hGmesh := hmesh G hG
    have hωmesh := hmesh (X.raw n ω) hn
    have hGtest : |wordTrace v (gaussianFamily G) (B b) - planarTrace v (B b)| < t :=
      lt_of_not_ge fun ht' => hGb ⟨hGmesh.1, ht'⟩
    have hmod' (G' : Programs.Idx M (n + 1) → ℝ) (hG' : OnGaussianBall G') :
        |wordTrace v (gaussianFamily G') (B b) - wordTrace v (gaussianFamily G') (B (grid j))| ≤ t := by
      have h := hmod G' hG' b (grid j) hb (hgrid j) hδ.le (fun d i => (hj d i).le)
      have he : L * δ = t := by
        calc
          L * δ = t * (L / L) := by
            dsimp [δ]
            ring
          _ = t := by rw [div_self hL.ne', mul_one]
      simpa only [he] using h
    have hplanar : |planarTrace v (B (grid j)) - planarTrace v (B b)| ≤ 3 * t := by
      have h1 := abs_sub_le (planarTrace v (B (grid j))) (wordTrace v (gaussianFamily G) (B (grid j)))
        (planarTrace v (B b))
      have h2 := abs_sub_le (wordTrace v (gaussianFamily G) (B (grid j))) (wordTrace v (gaussianFamily G) (B b))
        (planarTrace v (B b))
      have hm := hGmesh.2 j
      have hmove := hmod' G hGmesh.1
      rw [abs_sub_comm] at hm hmove
      linarith only [h1, h2, hm, hmove, hGtest]
    change |wordTrace v (gaussianFamily (X.raw n ω)) (B b) - planarTrace v (B b)| ≤ 5 * t
    have h1 := abs_sub_le (wordTrace v (gaussianFamily (X.raw n ω)) (B b))
      (wordTrace v (gaussianFamily (X.raw n ω)) (B (grid j))) (planarTrace v (B b))
    have h2 := abs_sub_le (wordTrace v (gaussianFamily (X.raw n ω)) (B (grid j)))
      (planarTrace v (B (grid j))) (planarTrace v (B b))
    linarith only [h1, h2, hplanar, hmod' _ hωmesh.1, hωmesh.2 j]
  filter_upwards [ae_all_iff.2 (fun k : ℕ => hc (1 / ((k : ℝ) + 1)) (by positivity))] with ω hω
  intro b hb
  apply Metric.tendsto_atTop.2
  intro ε hε
  obtain ⟨k, hk⟩ := exists_nat_one_div_lt (div_pos hε (by norm_num : (0 : ℝ) < 5))
  apply eventually_atTop.1
  filter_upwards [hω k] with n hn
  have ht := hn (b n) (fun d i => (hb n d i).trans (le_max_right _ _))
  simpa only [B, Real.dist_eq, sub_zero] using ht.trans_lt (by linarith)

/-- Specialize the common event to diagonals read from the same draw as the weights. -/
theorem diagonal_planarAS (X : SquareDraw P M) (b : (n : ℕ) → Ω → Fin D → Fin (n + 1) → ℝ)
    (R : ℝ) (hb : ∀ n ω d i, |b n ω d i| ≤ R) :
    PlanarAS P X.weight (fun n ω d => Matrix.diagonal (b n ω d)) := by
  intro v
  exact (diagonal_planar_uniform X v R).mono fun ω hω =>
    hω (fun n => b n ω) (fun n d i => hb n ω d i)

end TensorEngine.TPCor.RMT
