import TensorEngine.Proofs.Blocks.RectZdot.Orth
import TensorEngine.Proofs.NoRank.Initial.Encoding
import TensorEngine.Proofs.Programs.Initial.BPLike
import TensorEngine.Proofs.Programs.Measurable.Master
import TensorEngine.Proofs.ProgramsAS.Initial
import TensorEngine.Proofs.TPCor.GaussianInnovation

open MeasureTheory Filter Topology Matrix ProbabilityTheory
open scoped MatrixOrder

noncomputable section

namespace TensorEngine.TPCor

open Programs
open Programs.NoRank.Initial (Draw GaussianDraws)
open Programs.Measurable (limLaw popGram retained mem_retained_iff stepRow meanStar qStar dStar resStar cStar)

section Encoding

variable {M d k : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) {φ : (k : ℕ) → (Fin (d + k) → ℝ) → ℝ}
  (hφ : ∀ k, Measurable (φ k)) {f : (Fin (d + k) → ℝ) → ℝ} (hm : Measurable f)
include hφ hm

/-- The test average of a moment-free program with initial vectors is measurable in (initial vectors, matrices). -/
theorem measurable_ivAvg (n : ℕ) : Measurable fun q : (Fin n → Fin d → ℝ) × (Idx M n → ℝ) =>
    (∑ i, f (Fin.append (q.1 i) (IV.gvarsV mat tr σ (IV.liftV φ) IV.zeroV n q.1 k q.2 i))) / n := by
  have hg : Measurable fun q : (Fin n → Fin d → ℝ) × (Idx M n → ℝ) =>
      IV.gvarsV mat tr σ (IV.liftV φ) IV.zeroV n q.1 k q.2 :=
    IV.measurable_gvarsV mat tr σ (fun _ => measurable_const) (fun j => (hφ j).comp measurable_snd) k
  exact (Finset.measurable_sum _ fun i _ => hm.comp ((Fin.continuous_append _ _).measurable.comp
    (((measurable_pi_apply i).comp measurable_fst).prodMk ((measurable_pi_apply i).comp hg)))).div_const _

/-- A rate of a Borel test on the encoding (initial vectors as G-vars of fresh matrices, A = √S) is its rate on
    the program with initial vectors (`IV.avg_enc`). -/
theorem cvI_ivLaw_of_enc (μ : Fin d → ℝ) (S : Matrix (Fin d) (Fin d) ℝ) {c : ℝ}
    (h : Rate.CvI Rate.InvSqRate (fun n => matsLaw (M + d) n)
      (fun n W => (∑ i, f (IV.encRow μ (CFC.sqrt S)
        (gvarsT (IV.encMat mat d) (IV.encTr tr d) (IV.encSig σ d) (IV.encPhiP μ (CFC.sqrt S) φ) n (d + k) W i) k))
          / n) c) :
    Rate.CvI Rate.InvSqRate (fun n => IV.ivLaw M n μ S)
      (fun n q => (∑ i, f (Fin.append (q.1 i) (IV.gvarsV mat tr σ (IV.liftV φ) IV.zeroV n q.1 k q.2 i))) / n) c :=
  ProgramsAS.cvI_ivLaw (measurable_ivAvg mat tr σ hφ hm) (h.congr fun n W => by
    have he := IV.avg_enc mat tr σ (IV.liftV φ) IV.zeroV μ (CFC.sqrt S) k f W
    simpa only [IV.encX, IV.encPhi_liftV, IV.encPsi_zeroV, ← Programs.gvarsT_eq_genX] using he)

end Encoding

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

abbrev encMat := IV.encMat P.mat d
abbrev encTr := IV.encTr P.tr d
abbrev encScale := IV.encSig P.scale d
abbrev encGate := IV.encPhiP P.μ (CFC.sqrt P.S) P.φ

theorem decode_measurable (k : ℕ) :
    Measurable (fun u : Fin (d + k) → ℝ => IV.encRow P.μ (CFC.sqrt P.S) u k) := by
  refine measurable_pi_iff.2 fun i => ?_
  obtain ⟨_, _, hpl⟩ := (IV.plx_encRow_self P.μ (CFC.sqrt P.S) k i).pl
  exact hpl.continuous.measurable

/-- The inverse encoding is affine, including when the seed covariance is singular. -/
theorem decode_growth (k : ℕ) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ u : Fin (d + k) → ℝ,
      ‖IV.encRow P.μ (CFC.sqrt P.S) u k‖ ≤ C * (1 + ‖u‖) := by
  let A := CFC.sqrt P.S
  let B : ℝ := ∑ i : Fin d, ∑ j : Fin d, |A i j|
  have hB : 0 ≤ B := by
    dsimp [B]
    positivity
  refine ⟨‖P.μ‖ + B + 1, by positivity, fun u => ?_⟩
  let ξ (i : Fin d) := u (Fin.castAdd k i)
  let g (i : Fin k) := u (Fin.natAdd d i)
  have hsplit : Fin.append ξ g = u := by
    funext i
    refine Fin.addCases (fun j => ?_) (fun j => ?_) i
    · exact Fin.append_left ξ g j
    · exact Fin.append_right ξ g j
  have hrow : IV.encRow P.μ A u k = Fin.append (P.μ + A *ᵥ ξ) g :=
    (congrArg (fun w => IV.encRow P.μ A w k) hsplit.symm).trans (IV.encRow_append P.μ A ξ g)
  have hξ : ‖ξ‖ ≤ ‖u‖ :=
    (pi_norm_le_iff_of_nonneg (norm_nonneg u)).2 fun i => norm_le_pi_norm u _
  have hg : ‖g‖ ≤ ‖u‖ :=
    (pi_norm_le_iff_of_nonneg (norm_nonneg u)).2 fun i => norm_le_pi_norm u _
  have hlin : ‖A *ᵥ ξ‖ ≤ B * ‖ξ‖ := Programs.norm_mv_le A ξ
  change ‖IV.encRow P.μ A u k‖ ≤ _
  rw [hrow]
  calc
    ‖Fin.append (P.μ + A *ᵥ ξ) g‖ ≤ ‖P.μ + A *ᵥ ξ‖ + ‖g‖ := Programs.norm_append_le _ _
    _ ≤ (‖P.μ‖ + B * ‖u‖) + ‖u‖ :=
      add_le_add ((norm_add_le _ _).trans
        (add_le_add le_rfl (hlin.trans (mul_le_mul_of_nonneg_left hξ hB)))) hg
    _ ≤ (‖P.μ‖ + B + 1) * (1 + ‖u‖) := by
      nlinarith [norm_nonneg P.μ, norm_nonneg u, mul_nonneg (norm_nonneg P.μ) (norm_nonneg u)]

/-- A linear growth bound on the argument preserves the subquadratic exponent. -/
theorem controlled_comp_of_growth {a b : ℕ} {f : (Fin b → ℝ) → ℝ} {r : (Fin a → ℝ) → Fin b → ℝ}
    (hf : Programs.Measurable.Controlled f) {C : ℝ} (hC : 0 ≤ C)
    (hr : ∀ u, ‖r u‖ ≤ C * (1 + ‖u‖)) :
    Programs.Measurable.Controlled (fun u => f (r u)) := by
  obtain ⟨β, h0, h2, hbound⟩ := hf.exists_bound
  obtain ⟨A, B, hA, hB, hb⟩ := hbound β le_rfl
  let D := B * C ^ β * Programs.Measurable.cBeta β
  refine ⟨A * Real.exp D, D, β, h0, h2, fun u => ?_⟩
  have hp : ‖r u‖ ^ β ≤ C ^ β * (Programs.Measurable.cBeta β * (1 + ‖u‖ ^ β)) := by
    calc
      ‖r u‖ ^ β ≤ (C * (1 + ‖u‖)) ^ β := Real.rpow_le_rpow (norm_nonneg _) (hr u) h0.le
      _ = C ^ β * (1 + ‖u‖) ^ β := Real.mul_rpow hC (by positivity)
      _ ≤ _ := mul_le_mul_of_nonneg_left
        (by simpa only [Real.one_rpow] using
          Programs.Measurable.add_rpow_le_cBeta zero_le_one (norm_nonneg u) h0.le)
        (Real.rpow_nonneg hC β)
  calc
    |f (r u)| ≤ A * Real.exp (B * ‖r u‖ ^ β) := hb _
    _ ≤ A * Real.exp (D + D * ‖u‖ ^ β) := by
      apply mul_le_mul_of_nonneg_left _ hA
      apply Real.exp_le_exp.2
      apply (mul_le_mul_of_nonneg_left hp hB).trans_eq
      dsimp [D]
      ring
    _ = A * Real.exp D * Real.exp (D * ‖u‖ ^ β) := by
      rw [Real.exp_add]
      ring

/-- Encoding the seed coordinates preserves Borel measurability at every stage. -/
theorem encGate_measurable (j : ℕ) : Measurable (P.encGate j) := by
  by_cases hd : j < d
  · have e : P.encGate j = fun _ => 1 := funext fun u => if_neg (not_le.mpr hd)
    rw [e]
    exact measurable_const
  · obtain ⟨a, rfl⟩ := Nat.exists_eq_add_of_le (not_lt.mp hd)
    have e := funext (IV.encPhiP_add P.φ P.μ (CFC.sqrt P.S) a)
    change Measurable (IV.encPhiP P.μ (CFC.sqrt P.S) P.φ (d + a))
    rw [e]
    exact (P.borel a).comp (P.decode_measurable a)

/-- The seed instructions and the executed gates retain controlled growth. -/
private theorem encoded_controlled {k : ℕ} (hφ : ∀ j < k, Programs.Measurable.Controlled (P.φ j))
    (j : ℕ) (hj : j < d + k) : Programs.Measurable.Controlled (P.encGate j) := by
  by_cases hd : j < d
  · have e : P.encGate j = fun _ => 1 := funext fun u => if_neg (not_le.mpr hd)
    rw [e]
    exact Programs.Measurable.controlled_const (k := j) 1
  · obtain ⟨a, rfl⟩ := Nat.exists_eq_add_of_le (not_lt.mp hd)
    have e := funext (IV.encPhiP_add P.φ P.μ (CFC.sqrt P.S) a)
    change Programs.Measurable.Controlled (IV.encPhiP P.μ (CFC.sqrt P.S) P.φ (d + a))
    rw [e]
    obtain ⟨C, hC, hrow⟩ := P.decode_growth a
    exact controlled_comp_of_growth (hφ a (by omega)) hC hrow

/-- A linear growth bound on the argument preserves polynomial growth. -/
theorem polynomial_comp_of_growth {a b : ℕ} {f : (Fin b → ℝ) → ℝ} {r : (Fin a → ℝ) → Fin b → ℝ}
    (hf : Programs.Measurable.PolyBounded f) {C : ℝ} (hC : 0 ≤ C)
    (hr : ∀ u, ‖r u‖ ≤ C * (1 + ‖u‖)) :
    Programs.Measurable.PolyBounded (fun u => f (r u)) := by
  obtain ⟨A, hA, p, hb⟩ := hf.exists_nonneg
  refine ⟨A * (1 + C) ^ p, p, fun u => ?_⟩
  have hbase : 1 + ‖r u‖ ≤ (1 + C) * (1 + ‖u‖) := by
    nlinarith [hr u, norm_nonneg u]
  calc
    |f (r u)| ≤ A * (1 + ‖r u‖) ^ p := hb _
    _ ≤ A * ((1 + C) * (1 + ‖u‖)) ^ p :=
      mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) hbase p) hA
    _ = A * (1 + C) ^ p * (1 + ‖u‖) ^ p := by rw [mul_pow, mul_assoc]

/-- Unexecuted gates can be padded by zero to satisfy the global growth hypothesis. -/
private def prefixGate (K : ℕ) (φ : (j : ℕ) → (Fin j → ℝ) → ℝ) (j : ℕ) (u : Fin j → ℝ) : ℝ :=
  if j < K then φ j u else 0

/-- Zero padding preserves measurability of the instruction family. -/
private theorem prefixGate_measurable {K : ℕ} {φ : (j : ℕ) → (Fin j → ℝ) → ℝ}
    (hm : ∀ j, Measurable (φ j)) (j : ℕ) : Measurable (prefixGate K φ j) := by
  by_cases hj : j < K
  · have e : prefixGate K φ j = φ j := funext fun u => if_pos hj
    rw [e]
    exact hm j
  · have e : prefixGate K φ j = fun _ => 0 := funext fun u => if_neg hj
    rw [e]
    exact measurable_const

/-- The zero-padded encoded gates are controlled. -/
private theorem prefixGate_controlled {k : ℕ} (hφ : ∀ j < k, Programs.Measurable.Controlled (P.φ j)) (j : ℕ) :
    Programs.Measurable.Controlled (prefixGate (d + k) P.encGate j) := by
  by_cases hj : j < d + k
  · rw [show prefixGate (d + k) P.encGate j = P.encGate j from funext fun _ => ite_eq_left hj]
    exact P.encoded_controlled hφ j hj
  · rw [show prefixGate (d + k) P.encGate j = fun _ => 0 from funext fun _ => ite_eq_right hj]
    exact Programs.Measurable.controlled_const (k := j) 0

/-- Padding the program leaves its population regression law at the horizon unchanged. -/
private theorem limLaw_prefix {m K : ℕ} (mat : ℕ → Fin m) (σ : ℕ → ℝ) {tr tr' : ℕ → Bool}
    {φ φ' : (j : ℕ) → (Fin j → ℝ) → ℝ}
    (htr : ∀ j < K, tr' j = tr j) (hφ : ∀ j < K, φ' j = φ j) :
    Programs.Measurable.limLaw mat tr' σ φ' K = Programs.Measurable.limLaw mat tr σ φ K := by
  induction K with
  | zero => rfl
  | succ j ih =>
    have hprev := ih (fun t ht => htr t (Nat.lt_succ_of_lt ht)) (fun t ht => hφ t (Nat.lt_succ_of_lt ht))
    let ν := limLaw mat tr σ φ j
    have hinp (t : ℕ) : inp σ φ' j t = inp σ φ j t := by
      by_cases ht : t ≤ j
      · funext u
        simp only [inp, dif_pos ht, hφ t (Nat.lt_succ_of_le ht)]
      · funext u
        simp only [inp, dif_neg ht]
    have hgram : popGram σ φ' ν = popGram σ φ ν := by
      funext a b
      simp only [popGram, hinp]
    have hcls (t : ℕ) (ht : t < j + 1) : cls mat tr' t = cls mat tr t := by
      simp only [cls, htr t ht]
    have hopp : oppClass mat tr' j = oppClass mat tr j := by
      simp only [oppClass, htr j (Nat.lt_succ_self j)]
    have hret (w : Fin (2 * m)) : retained mat tr' σ φ' ν w = retained mat tr σ φ ν w := by
      ext t
      simp only [mem_retained_iff]
      by_cases ht : t < j
      · have ht' := Nat.lt_succ_of_lt ht
        rw [hcls t ht', hgram, TensorEngine.Blocks.cholRec_congr_below _ hcls t t ht' ht']
      · simp only [ht, false_and]
    have hstep : stepRow mat tr' σ φ' ν = stepRow mat tr σ φ ν := by
      funext u
      simp only [stepRow, meanStar, qStar, dStar, resStar, cStar, hret, hgram, hinp,
        hcls j (Nat.lt_succ_self j), hopp]
    simp only [limLaw, hprev]
    change (ν.prod _).map (stepRow mat tr' σ φ' ν) = (ν.prod _).map (stepRow mat tr σ φ ν)
    rw [hstep]

/-- Replacing the extra Gaussian block by zero leaves every executed row unchanged. -/
private theorem gvarsV_restrict {n : ℕ} (V : Fin n → Fin d → ℝ) (W : Idx (M + 1) n → ℝ) (k : ℕ) :
    IV.gvarsV P.mat P.tr P.scale (IV.liftV P.φ) IV.zeroV n V k W =
      IV.gvarsV P.mat P.tr P.scale (IV.liftV P.φ) IV.zeroV n V k
        (NoRank.Initial.zeroExtend (IV.restr (d := 1) W)) := by
  induction k with
  | zero => rfl
  | succ k ih =>
    funext i
    simp only [IV.gvarsV]
    rw [ih]
    by_cases hm : P.mat k = Fin.last M
    · cases ht : P.tr k <;>
        simp [ht, IV.inpV, scale, hm, Ops.linear_apply, Ops.linearT_apply]
    · let w := (P.mat k).castPred hm
      have hw : w.castSucc = P.mat k := Fin.castSucc_castPred _ _
      have hcast : Fin.castAdd 1 w = w.castSucc := Fin.ext rfl
      have hb : blk W (P.mat k) =
          blk (NoRank.Initial.zeroExtend (IV.restr (d := 1) W)) (P.mat k) := by
        rw [← hw]
        funext i j
        simp only [blk, NoRank.Initial.zeroExtend, Fin.snoc_castSucc, IV.restr, hcast]
      rw [hb]

/-- Transport the encoded average through the Gaussian seed law and forget the unused block. -/
private theorem testRate_of_encoded {k : ℕ} {f : (Fin (d + k) → ℝ) → ℝ} {c : ℝ} (hm : Measurable f)
    (h : Rate.CvI Rate.InvSqRate (fun n => matsLaw ((M + 1) + d) n)
      (fun n W => (∑ i, f (IV.encRow P.μ (CFC.sqrt P.S)
        (gvarsT P.encMat P.encTr P.encScale P.encGate n (d + k) W i) k)) / n) c) :
    P.TestRate f c := by
  let G (n : ℕ) (q : Draw (M + 1) d n) :=
    (∑ i, f (Fin.append (q.1 i) (IV.gvarsV P.mat P.tr P.scale (IV.liftV P.φ) IV.zeroV n q.1 k q.2 i))) / n
  have hG (n : ℕ) : Measurable (G n) := measurable_ivAvg P.mat P.tr P.scale P.borel hm n
  have hv : Rate.CvI Rate.InvSqRate (fun n => IV.ivLaw (M + 1) n P.μ P.S) G c :=
    cvI_ivLaw_of_enc P.mat P.tr P.scale P.borel hm P.μ P.S h
  let X (n : ℕ) (q : Draw M d n) := (∑ i, f (P.row k q i)) / n
  have hX (n : ℕ) : Measurable (X n) := by
    have hz : Measurable (NoRank.Initial.zeroExtend (M := M) (n := n)) := by
      refine measurable_pi_iff.2 ?_
      rintro ⟨w, ij⟩
      refine Fin.lastCases ?_ (fun a => ?_) w
      · simpa only [NoRank.Initial.zeroExtend, Fin.snoc_last] using
          (measurable_const : Measurable (fun _ : Idx M n → ℝ => (0 : ℝ)))
      · simpa only [NoRank.Initial.zeroExtend, Fin.snoc_castSucc] using
          (measurable_pi_apply (a, ij) : Measurable (fun W : Idx M n → ℝ => W (a, ij)))
    exact (hG n).comp (measurable_id.prodMap hz)
  change Rate.CvI Rate.InvSqRate (fun n => IV.ivLaw M n P.μ P.S) X c
  intro ε hε
  refine (congrArg Rate.InvSqRate (funext fun n => ?_)).mpr (hv ε hε)
  beta_reduce
  have hdrop : Measurable
      (Prod.map id (IV.restr (d := 1)) : Draw (M + 1) d n → Draw M d n) :=
    measurable_id.prodMap (measurable_pi_iff.2 fun i => measurable_pi_apply (Fin.castAdd 1 i.1, i.2))
  rw [← NoRank.Initial.ivLaw_dropMatrix (M := M) P.μ P.S n,
    Measure.map_apply hdrop (measurableSet_le measurable_const ((hX n).sub_const c).abs)]
  apply congrArg (IV.ivLaw (M + 1) n P.μ P.S)
  ext q
  change (ε ≤ |X n (q.1, IV.restr (d := 1) q.2) - c|) ↔ ε ≤ |G n q - c|
  have hrow := P.gvarsV_restrict q.1 q.2 k
  simp only [X, G, row, ← hrow]

/-- Agreement below the horizon identifies both the padded program and its regression expectation. -/
private theorem testRate_of_prefix {k : ℕ} {f : (Fin (d + k) → ℝ) → ℝ} {tr' : ℕ → Bool}
    (hm : Measurable f) (htr : ∀ j < d + k, tr' j = P.encTr j)
    (h : Rate.CvI Rate.InvSqRate (fun n => matsLaw ((M + 1) + d) n)
      (fun n W => (∑ i, f (IV.encRow P.μ (CFC.sqrt P.S)
        (gvarsT P.encMat tr' P.encScale (prefixGate (d + k) P.encGate) n (d + k) W i) k)) / n)
      (∫ u, f (IV.encRow P.μ (CFC.sqrt P.S) u k)
        ∂limLaw P.encMat tr' P.encScale (prefixGate (d + k) P.encGate) (d + k))) :
    P.TestRate f (P.regressionMean f) := by
  have hφ (j : ℕ) (hj : j < d + k) : prefixGate (d + k) P.encGate j = P.encGate j :=
    funext fun u => if_pos hj
  have hg (n : ℕ) :
      gvarsT P.encMat tr' P.encScale (prefixGate (d + k) P.encGate) n (d + k) =
        gvarsT P.encMat P.encTr P.encScale P.encGate n (d + k) :=
    Programs.Univ.gvarsT_congr fun j hj => ⟨rfl, htr j hj, rfl, hφ j hj⟩
  have hlim := limLaw_prefix P.encMat P.encScale htr hφ
  apply P.testRate_of_encoded hm
  intro ε hε
  have hr := h ε hε
  simp only [hg, hlim] at hr
  exact hr

/-- Forward uses below the horizon stay forward in the encoding. -/
theorem encTr_forward {k : ℕ} (htr : ∀ j < k, P.tr j = false) (j : ℕ) (hj : j < d + k) : P.encTr j = false := by
  by_cases hd : j < d
  · exact IV.encTr_lt P.tr hd
  · exact (IV.encTr_ge P.tr (not_lt.mp hd)).trans (htr (j - d) (by omega))

/-- One orientation per matrix below the horizon survives the encoding, whose fresh matrices are forward. -/
theorem encOriented {k : ℕ} (h1 : ∀ i < k, ∀ j < k, P.mat i = P.mat j → P.tr i = P.tr j) :
    ∀ i < d + k, ∀ j < d + k, P.encMat i = P.encMat j → P.encTr i = P.encTr j := by
  intro i hi j hj h
  have hv := congrArg Fin.val h
  have hi' := (P.mat (i - d)).isLt
  have hj' := (P.mat (j - d)).isLt
  simp only [IV.encMat, IV.encTr] at hv ⊢
  split_ifs at hv ⊢ with hid hjd hjd
  · rfl
  · exact absurd hv (by simp only [Fin.val_castAdd]; omega)
  · exact absurd hv (by simp only [Fin.val_castAdd]; omega)
  · exact h1 _ (by omega) _ (by omega) (Fin.ext (by simpa only [Fin.val_castAdd] using hv))

/-- The fresh-matrix input encoding transports P76 Thm B to TP1's correlated initial vectors [L:403,490], for any
    orientation `tr'` of the encoded matrices (one per matrix) that the program follows below the horizon. -/
theorem controlled_test_rate {k : ℕ} {tr' : ℕ → Bool} (h1 : Programs.Measurable.OneOrientation P.encMat tr')
    (htr : ∀ j < d + k, tr' j = P.encTr j) (hφ : ∀ j < k, Programs.Measurable.Controlled (P.φ j))
    {f : (Fin (d + k) → ℝ) → ℝ} (hm : Measurable f) (hf : Programs.Measurable.Controlled f) :
    P.TestRate f (P.regressionMean f) := by
  obtain ⟨C, hC, hrow⟩ := P.decode_growth k
  exact P.testRate_of_prefix hm htr fun ε hε =>
    Programs.Measurable.netsor_controlled_master_rate (mat := P.encMat) (σ := P.encScale) h1
      (prefixGate_measurable P.encGate_measurable) (P.prefixGate_controlled hφ) (hm.comp (P.decode_measurable k))
      (controlled_comp_of_growth (r := fun u => IV.encRow P.μ (CFC.sqrt P.S) u k) hf hC hrow) hε

/-- TP2 [F:157-165] with joint-flip parity and a centred readout block independent of the other inputs. -/
structure BackpropLike (ro : Fin d → Bool) (k : ℕ) : Prop where
  centered : ∀ i, ro i = true → P.μ i = 0
  independent : ∀ i j, ro i ≠ ro j → P.S i j = 0
  parity : IV.BPLikeV P.tr P.φ ro k

/-- Subquadratic exponential growth is integrable under a finite standard Gaussian product. -/
theorem controlled_integrable_stdPi {j : ℕ} {f : (Fin j → ℝ) → ℝ} (hm : Measurable f)
    (hf : Programs.Measurable.Controlled f) : Integrable f (stdPi j) := by
  classical
  obtain ⟨β, h0, h2, hbound⟩ := hf.exists_bound
  obtain ⟨A, B, hA, hB, hb⟩ := hbound β le_rfl
  let e (x : ℝ) := Real.exp (B * |x| ^ β)
  have he : Integrable e (gaussianReal 0 1) := by
    simpa only [e, pow_zero, one_mul] using Programs.Measurable.integrable_subquad 0 hB h0 h2
  have heval (i : Fin j) : Integrable (fun z : Fin j → ℝ => e (z i)) (stdPi j) :=
    (measurePreserving_eval (fun _ : Fin j => gaussianReal 0 1) i).integrable_comp_of_integrable he
  have hsum : Integrable (fun z : Fin j → ℝ => 1 + ∑ i, e (z i)) (stdPi j) :=
    (integrable_const 1).add (integrable_finset_sum _ fun i _ => heval i)
  refine (hsum.const_mul A).mono' hm.aestronglyMeasurable (Eventually.of_forall fun z => ?_)
  rw [Real.norm_eq_abs]
  refine (hb z).trans (mul_le_mul_of_nonneg_left ?_ hA)
  by_cases hj : Nonempty (Fin j)
  · letI := hj
    obtain ⟨i, hi⟩ := (IsGreatest.pi_norm z).1
    have hei : Real.exp (B * ‖z‖ ^ β) = e (z i) := by
      simpa only [e, Real.norm_eq_abs] using congrArg (fun r : ℝ => Real.exp (B * r ^ β)) hi.symm
    rw [hei]
    exact (Finset.single_le_sum (f := fun t => e (z t)) (fun t _ => (Real.exp_pos _).le)
      (Finset.mem_univ i)).trans (le_add_of_nonneg_left zero_le_one)
  · have hz : z = 0 := funext fun i => (hj ⟨i⟩).elim
    rw [hz, norm_zero, Real.zero_rpow h0.ne', mul_zero, Real.exp_zero]
    exact le_add_of_nonneg_right (Finset.sum_nonneg fun i _ => (Real.exp_pos _).le)

/-- Pulling a Borel gate back through the input factor preserves subquadratic growth (P76 (6.1)-(6.5)). -/
theorem encoded_moments {k : ℕ} (hφ : ∀ j < k, Programs.Measurable.Controlled (P.φ j)) :
    (∀ j, Measurable (P.encGate j)) ∧ ∀ j < d + k, ∀ t ≤ j,
      MemLp (inp P.encScale P.encGate j t) 2 (choleskyLaw P.encMat P.encTr P.encScale P.encGate j) := by
  refine ⟨P.encGate_measurable, fun j hj t ht => ?_⟩
  let L := limStage (cls P.encMat P.encTr) P.encScale P.encGate j
  have hm := Programs.Measurable.measurable_inp (σ := P.encScale) P.encGate_measurable j t
  have hL := (continuous_mv L).measurable
  change MemLp (inp P.encScale P.encGate j t) 2 ((stdPi j).map (mv L))
  refine (memLp_map_measure_iff hm.aestronglyMeasurable hL.aemeasurable).2 ?_
  refine (memLp_two_iff_integrable_sq (hm.comp hL).aestronglyMeasurable).2 ?_
  have hnorm (u : Fin j → ℝ) : ‖fun i : Fin t => u (Fin.castLE ht i)‖ ≤ ‖u‖ :=
    (pi_norm_le_iff_of_nonneg (norm_nonneg u)).2 fun i => norm_le_pi_norm u _
  have hinp : Programs.Measurable.Controlled (inp P.encScale P.encGate j t) := by
    have e : inp P.encScale P.encGate j t =
        fun u => P.encScale t * P.encGate t fun i => u (Fin.castLE ht i) :=
      funext fun u => dif_pos ht
    rw [e]
    exact (Programs.Measurable.controlled_const (k := j) (P.encScale t)).mul
      ((P.encoded_controlled hφ t (ht.trans_lt hj)).comp _ hnorm)
  let C : ℝ := ∑ a : Fin j, ∑ b : Fin j, |L a b|
  have hC : 0 ≤ C := by
    dsimp [C]
    positivity
  have hrow (z : Fin j → ℝ) : ‖mv L z‖ ≤ C * (1 + ‖z‖) :=
    (Programs.norm_mv_le L z).trans (by nlinarith)
  have hf := controlled_comp_of_growth hinp hC hrow
  exact controlled_integrable_stdPi ((hm.comp hL).pow_const 2)
    (by
      have h := hf.mul hf
      simp only [pow_two]
      exact h)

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
theorem forward_row_law {k : ℕ} (h1 : ∀ i < k, ∀ j < k, P.mat i = P.mat j → P.tr i = P.tr j)
    (hφ : ∀ j < k, Programs.Measurable.Controlled (P.φ j)) :
    (P.encodedLaw k).map (fun u => IV.encRow P.μ (CFC.sqrt P.S) u k) =
      (stdPi (d + k)).map (P.gaussianRow k) := by
  obtain ⟨hm, h₂⟩ := P.encoded_moments hφ
  refine P.decoded_gaussian k hm h₂ fun j hj t ht => ?_
  obtain ⟨htj, he, -⟩ := Programs.Measurable.mem_retained_iff.mp ht
  obtain ⟨hmat, hne⟩ := (cls_eq_opp_iff _ _).1 he
  exact (hne (P.encOriented h1 t (htj.trans hj) j hj hmat)).elim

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
  · have e : P.encGate j = fun _ => 1 := funext fun u => if_neg hd
    rw [e]
    exact Programs.Measurable.PolyBounded.const (k := j) (1 : ℝ)

/-- The zero-padded encoded gates are polynomially bounded. -/
private theorem prefixGate_polyBounded {k : ℕ} (hφ : ∀ j < k, Programs.Measurable.PolyBounded (P.φ j)) (j : ℕ) :
    Programs.Measurable.PolyBounded (prefixGate (d + k) P.encGate j) := by
  by_cases hj : j < d + k
  · rw [show prefixGate (d + k) P.encGate j = P.encGate j from funext fun _ => ite_eq_left hj]
    exact P.encoded_polynomial hφ j hj
  · rw [show prefixGate (d + k) P.encGate j = fun _ => 0 from funext fun _ => ite_eq_right hj]
    exact Programs.Measurable.PolyBounded.const (k := j) 0

/-- P76 Thm A with the input-vector encoding of TP2 [F:191-214]. -/
theorem polynomial_test_rate {k : ℕ} (hφ : ∀ j < k, Programs.Measurable.PolyBounded (P.φ j))
    {f : (Fin (d + k) → ℝ) → ℝ} (hm : Measurable f) (hf : Programs.Measurable.PolyBounded f) :
    P.TestRate f (P.regressionMean f) := by
  obtain ⟨C, hC, hrow⟩ := P.decode_growth k
  exact P.testRate_of_prefix (tr' := P.encTr) hm (fun _ _ => rfl) fun ε hε =>
    Programs.Measurable.netsor_measurable_master_rate (mat := P.encMat) (tr := P.encTr) (σ := P.encScale)
      (prefixGate_measurable P.encGate_measurable) (P.prefixGate_polyBounded hφ)
      (hm.comp (P.decode_measurable k)) (polynomial_comp_of_growth (r := fun u => IV.encRow P.μ (CFC.sqrt P.S) u k) hf hC hrow) hε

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
