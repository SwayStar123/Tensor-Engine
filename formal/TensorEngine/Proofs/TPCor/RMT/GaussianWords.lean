import Mathlib.Algebra.MvPolynomial.PDeriv
import Mathlib.MeasureTheory.Function.LpSeminorm.LpNorm
import Mathlib.Probability.Distributions.Gaussian.Multivariate
import TensorEngine.Proofs.Poincare.Smooth
import TensorEngine.Proofs.Programs.ClipMom.Seed
import TensorEngine.Proofs.Programs.Measurable.Moments
import TensorEngine.Proofs.Programs.Stein
import TensorEngine.Proofs.Programs.Training.LocPoly
import TensorEngine.Proofs.Programs.Stability.Defs
import TensorEngine.Proofs.TPCor.RMT.Moments
import TensorEngine.Proofs.UniformInTime.Event
import TensorEngine.Proofs.VardimReal.UniformMoments

open MeasureTheory Filter
open scoped Topology

noncomputable section

namespace TensorEngine.TPCor.RMT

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
  | C a => simpa using And.intro (contDiff_const (c := a) (E := Fin q → ℝ) (𝕜 := ℝ) (n := 1))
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
    rw [show polyProduct B (l :: v) = polyLetter B l * polyProduct B v from rfl, prodRule, ih,
      Finset.mul_sum, Fin.sum_univ_succ]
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
      ⟨le_add_of_nonneg_right (abs_nonneg _), le_add_of_nonneg_left zero_le_one, Fin.elim0⟩, ?_, ?_⟩⟩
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
      ⟨hfm.aestronglyMeasurable, hLp.trans_lt ENNReal.ofReal_lt_top⟩
    have hint : Integrable (fun W => f W ^ (2 * (k + 1))) (VardimReal.law S N) := by
      simpa only [Real.norm_of_nonneg (hf0 _)] using hmem.integrable_norm_pow'
    refine ⟨fun G => f (e.symm G), ?_, hint.comp_measurePreserving (he.symm e), ?_⟩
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
        rw [gaussianFamily, norm_smul, Real.norm_of_nonneg (by positivity),
          VardimReal.matrixNorm, VardimReal.factor, one_div, Matrix.cstar_norm_def] <;> rfl
      exact hnorm.le.trans (((VardimReal.opNormMax_le_iff S N hV).1 le_rfl w).trans
        (le_add_of_nonneg_left hc))
    · rw [(he.symm e).integral_comp' (fun W => f W ^ (2 * (k + 1)))]
      have hnorm := ENNReal.toReal_mono ENNReal.ofReal_ne_top hLp
      rw [ENNReal.toReal_ofReal hT, toReal_eLpNorm] at hnorm
      have hm := pow_le_pow_left₀ lpNorm_nonneg hnorm (2 * (k + 1))
      rw [lpNorm_eq_integral_norm_rpow_toReal (p := (2 * (k + 1) : ℕ))
        (by positivity) (by simp) hfm.aestronglyMeasurable] at hm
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
      | weight w t => cases t <;> simpa [Letter.eval, Matrix.l2_opNorm_conjTranspose] using hG w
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
  | external d => simp [entrySlope, unitSlope, mul_nonneg (sq_nonneg _) (sq_nonneg _)]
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
  simp_rw [deriv]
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
      _ = ∫ x, (F x - ∫ y, F y ∂μ) ^ 2 ∂μ := by simp only [hmean, F, p, eval_polyTrace, μ]
      _ ≤ ∫ x, ∑ i, Poincare.coordPartial F i x ^ 2 ∂μ := hvar
      _ ≤ ∫ x, a * H (e x) ^ (2 * (v.length + 1)) ∂μ := by
        apply integral_mono (integrable_finsetSum _ fun i _ => (hpartial i).integrable_sq)
          ((hI.comp_measurePreserving he).const_mul a)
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
  | nil => simp [polyProduct]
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
    exact Finset.sum_comm
  let z (a b : Fin n) (j : Fin v.length) :=
    readEntry t (L j * unitSlope (MvPolynomial.C s) (w, a, b) (v.get j) * T j) a b
  have entryDerivative (a b : Fin n) :
      MvPolynomial.pderiv (e (w, a, b)) (readEntry t Z a b) = ∑ j, z a b j := by
    let δ := MvPolynomial.pderiv (e (w, a, b))
    have hZ : Z.map δ = (polyProduct B v).map δ * A := by
      apply Matrix.ext
      intro i j
      simp [Z, A, δ, Matrix.mul_apply, MvPolynomial.pderiv_mul, MvPolynomial.pderiv_C]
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
      rw [h, map_add, map_sub, map_sub, average_C_mul, average_C_mul, hc]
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
  apply integral_mono_of_nonneg (ae_of_all _ fun _ => abs_nonneg _) ((hI.comp_measurePreserving he).const_mul _)
  refine ae_of_all _ fun x => ?_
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
    positivity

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
      simp only [actual, cut, if_neg hj, sub_zero, abs_mul, abs_of_nonneg (sq_nonneg _)]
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
  rw [normalizedTrace, abs_div, abs_of_nonneg (Nat.cast_nonneg _)]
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
        exact add_le_add_left (Finset.sum_le_sum fun i _ => (hs i).2) _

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
        by_cases hj : opposite w t (v.get j) = true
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

/-- The Gaussian rotation bound has a dimension-independent exponent for Euclidean Lipschitz tests. -/
theorem gaussian_lipschitz_tail {q : ℕ} (F : EuclideanSpace ℝ (Fin q) → ℝ) (K : NNReal)
    (hK : 0 < K) (hF : LipschitzWith K F) (t : ℝ) (ht : 0 < t) :
    let γ := ProbabilityTheory.stdGaussian (EuclideanSpace ℝ (Fin q))
    γ {x | t ≤ |F x - ∫ y, F y ∂γ|} ≤
      ENNReal.ofReal (2 * Real.exp (-(2 * t ^ 2) / (Real.pi ^ 2 * (K : ℝ) ^ 2))) := by
  sorry

/-- On a common Gaussian operator ball the fixed-test fluctuation tail has speed n². -/
theorem word_localized_tail (v : List (Letter M D)) (R ε : ℝ) (hε : 0 < ε) :
    ∃ c : ℝ, 0 < c ∧ ∀ᶠ n : ℕ in atTop, ∀ (B : Fin D → Square (n + 1)),
      (∀ d, Programs.Stab.OpNormLe (B d) R) →
      (Programs.matsLaw M (n + 1))
        {G | (∀ w, Programs.Stab.OpNormLe (gaussianFamily G w) 8) ∧
          ε ≤ |wordTrace v (gaussianFamily G) B - wordMean v B|} ≤
        ENNReal.ofReal (Real.exp (-c * (n + 1 : ℝ) ^ 2)) := by
  sorry

variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]

def PlanarAS (P : Measure Ω) (W : (n : ℕ) → Ω → Fin M → Square (n + 1))
    (B : (n : ℕ) → Ω → Fin D → Square (n + 1)) : Prop :=
  ∀ v, ASLimit P (fun n ω => wordTrace v (W n ω) (B n ω) - planarTrace v (B n ω)) 0

/-- The external algebra can contain arbitrary uniformly operator-bounded deterministic matrices. -/
theorem deterministic_planarAS (X : SquareDraw P M) (B : (n : ℕ) → Fin D → Square (n + 1))
    (R : ℝ) (hB : ∀ n d, Programs.Stab.OpNormLe (B n d) R) :
    PlanarAS P X.weight (fun n _ => B n) := by
  sorry

/-- For each word one Gaussian event works for all sequences in the bounded diagonal cube. -/
theorem diagonal_planar_uniform (X : SquareDraw P M) (v : List (Letter M D)) (R : ℝ) :
    ∀ᵐ ω ∂P, ∀ b : (n : ℕ) → Fin D → Fin (n + 1) → ℝ, (∀ n d i, |b n d i| ≤ R) →
      Tendsto (fun n =>
        let B := fun d => Matrix.diagonal (b n d)
        wordTrace v (X.weight n ω) B - planarTrace v B) atTop (𝓝 0) := by
  sorry

/-- Specialize the common event to diagonals read from the same draw as the weights. -/
theorem diagonal_planarAS (X : SquareDraw P M) (b : (n : ℕ) → Ω → Fin D → Fin (n + 1) → ℝ)
    (R : ℝ) (hb : ∀ n ω d i, |b n ω d i| ≤ R) :
    PlanarAS P X.weight (fun n ω d => Matrix.diagonal (b n ω d)) := by
  intro v
  exact (diagonal_planar_uniform X v R).mono fun ω hω =>
    hω (fun n => b n ω) (fun n d i => hb n ω d i)

end TensorEngine.TPCor.RMT
