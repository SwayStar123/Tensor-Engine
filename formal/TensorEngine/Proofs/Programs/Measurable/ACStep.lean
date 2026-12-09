/- Restricted absolute continuity through one instruction of the resampled program (P76 §5.6; gap G5a).

   On a measurable set S of prefixes (first k columns of the iid array) on which the basis event holds
   (`resGen_basis_event`), s_n ≠ 0 and every leverage is < 1, the new row of `resGen` is
   (u_i, a_i + σ_i ζ_i) with a_i = (Y c_n + U d_n)_i, σ_i = s_n √(1 − ℓ_i) ≠ 0 and ζ_i = (D^{-1/2}(I − P_U)e)_i,
   N(0, 1) and independent of the prefix (`indep_unit_functional`). So restricted absolute continuity of the
   prefix rows on S w.r.t. ν passes to the new rows w.r.t. ν ⊗ N(m(u), q), q > 0 (`resGen_restricted_ac_succ`),
   and in particular w.r.t. the limit law μ_(k+1) (`resGen_restricted_ac_limLaw`). The regression parameters are
   measurable functions of the prefix (`measurable_condMean`, ...). -/
import TensorEngine.Proofs.Programs.Measurable.CondStep
import TensorEngine.Proofs.Programs.Measurable.Limit
import TensorEngine.Proofs.Programs.Measurable.RestrictedStep

open Finset Matrix MeasureTheory ProbabilityTheory
open scoped NNReal

noncomputable section

namespace TensorEngine.Programs.Measurable

open TensorEngine.Programs

section MatMeas

variable {β ι κ : Type*} [MeasurableSpace β] [Fintype ι] [DecidableEq ι] [Fintype κ]

/-- Entries of a matrix-valued map, measurable. -/
def MeasEntries {ι' κ' : Type*} (A : β → Matrix ι' κ' ℝ) : Prop := ∀ i j, Measurable fun f => A f i j

omit [Fintype ι] [DecidableEq ι] [Fintype κ] in
lemma MeasEntries.mul {ι₁ κ₁ ι₂ : Type*} [Fintype κ₁] {A : β → Matrix ι₁ κ₁ ℝ} {B : β → Matrix κ₁ ι₂ ℝ}
    (hA : MeasEntries A) (hB : MeasEntries B) :
    MeasEntries fun f => A f * B f := fun i j => by
  simp only [mul_apply]
  exact Finset.measurable_sum _ fun l _ => (hA i l).mul (hB l j)

omit [Fintype ι] [DecidableEq ι] [Fintype κ] in
lemma MeasEntries.transpose {A : β → Matrix ι κ ℝ} (hA : MeasEntries A) : MeasEntries fun f => (A f)ᵀ :=
  fun i j => hA j i

lemma measurable_det_of {A : β → Matrix ι ι ℝ} (hA : MeasEntries A) : Measurable fun f => (A f).det := by
  simp_rw [det_apply']
  exact Finset.measurable_sum _ fun σ _ => measurable_const.mul (Finset.measurable_prod _ fun i _ => hA _ _)

lemma MeasEntries.inv {A : β → Matrix ι ι ℝ} (hA : MeasEntries A) : MeasEntries fun f => (A f)⁻¹ := fun i j => by
  have h : (fun f => (A f)⁻¹ i j) = fun f => ((A f).det)⁻¹ * ((A f).updateRow j (Pi.single i 1)).det :=
    funext fun f => by rw [Matrix.inv_def, Matrix.smul_apply, smul_eq_mul, adjugate_apply, Ring.inverse_eq_inv']
  rw [h]
  refine (measurable_det_of hA).inv.mul (measurable_det_of fun a b => ?_)
  by_cases h : a = j
  · simp only [updateRow_apply, h, ite_true]
    exact measurable_const
  · simp only [updateRow_apply, h, ite_false]
    exact hA a b

omit [Fintype ι] [DecidableEq ι] in
lemma measurable_mulVec_of {A : β → Matrix ι κ ℝ} {v : β → κ → ℝ} (hA : MeasEntries A)
    (hv : ∀ l, Measurable fun f => v f l) (i : ι) : Measurable fun f => (A f *ᵥ v f) i := by
  simp only [mulVec, dotProduct]
  exact Finset.measurable_sum _ fun l _ => (hA i l).mul (hv l)

end MatMeas

variable {β : Type*} [MeasurableSpace β] {n : ℕ} {x : β → ℕ → Fin n → ℝ}
  (hx : ∀ j, Measurable fun f => x f j)
include hx

lemma measEntries_colMat (S : Finset ℕ) : MeasEntries fun f => colMat (x f) S := fun i j =>
  (measurable_pi_apply i).comp (hx j)

lemma measEntries_gramOn (S : Finset ℕ) : MeasEntries fun f => gramOn (x f) S := fun i j =>
  measurable_ip (hx i) (hx j)

lemma measurable_solveOn {b : β → ℕ → ℝ} (hb : ∀ i, Measurable fun f => b f i) (S : Finset ℕ) (j : ℕ) :
    Measurable fun f => solveOn (x f) S (b f) j := by
  unfold solveOn solveMat
  by_cases h : j ∈ S
  · simp only [h, ↓reduceDIte]
    exact measurable_mulVec_of (measEntries_gramOn hx S).inv (fun l => hb l) _
  · simp only [h, ↓reduceDIte]
    exact measurable_const

lemma measEntries_projU (S : Finset ℕ) : MeasEntries fun f => projU (x f) S :=
  show MeasEntries fun f => colMat (x f) S * ((colMat (x f) S)ᵀ * colMat (x f) S)⁻¹ * (colMat (x f) S)ᵀ from
  (((measEntries_colMat hx S).mul ((measEntries_colMat hx S).transpose.mul (measEntries_colMat hx S)).inv).mul
    (measEntries_colMat hx S).transpose)

lemma measEntries_projStd (S : Finset ℕ) : MeasEntries fun f => projStd (projU (x f) S) := fun i l => by
  simp only [projStd, diagonal_mul, projScale, Matrix.sub_apply]
  exact (measurable_const.sub (measEntries_projU hx S i i)).sqrt.inv.mul
    (measurable_const.sub (measEntries_projU hx S i l))

omit hx

variable {M k : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (X : GenX.InMap) (SX SU : Finset ℕ)

/-- The conditional mean a_i = (Y c_n + U d_n)_i of the new coordinate given the prefix f. -/
def condMean (f : Fin n → Fin k → ℝ) (i : Fin n) : ℝ :=
  (∑ j ∈ SX, cReg (GenX.xin X (GenX.resGen mat tr X k f)) SX k j • GenX.colOf (GenX.resGen mat tr X k f) j
    + ∑ t ∈ SU, dReg (GenX.xin X (GenX.resGen mat tr X k f)) (GenX.colOf (GenX.resGen mat tr X k f)) SX SU k t
      • GenX.xin X (GenX.resGen mat tr X k f) t) i

/-- The conditional scale σ_i = s_n √(1 − ℓ_i). -/
def condScale (f : Fin n → Fin k → ℝ) (i : Fin n) : ℝ :=
  gsNrm (cls mat tr) (GenX.xin X (GenX.resGen mat tr X k f)) k
    * √(1 - projU (GenX.xin X (GenX.resGen mat tr X k f)) SU i i)

open Classical in
/-- The innovation weights: row i of D^{-1/2}(I − P_U) on S, the unit vector e_i off S. -/
def condWeight (S : Set (Fin n → Fin k → ℝ)) (i : Fin n) (f : Fin n → Fin k → ℝ) : Fin n → ℝ :=
  if f ∈ S then fun l => projStd (projU (GenX.xin X (GenX.resGen mat tr X k f)) SU) i l else Pi.single i 1

variable {mat tr X} (hX : GenX.Meas X)
include hX

lemma measurable_xin_resGen (j : ℕ) : Measurable fun f : Fin n → Fin k → ℝ => GenX.xin X (GenX.resGen mat tr X k f) j :=
  GenX.measurable_xin_of hX (GenX.measurable_resGen mat tr X hX k) j

lemma measurable_condMean (i : Fin n) : Measurable fun f => condMean (k := k) mat tr X SX SU f i := by
  have hx := measurable_xin_resGen (mat := mat) (tr := tr) (n := n) (k := k) hX
  have hG := GenX.measurable_colOf_of (GenX.measurable_resGen mat tr X hX (n := n) k)
  have hc : ∀ j, Measurable fun f : Fin n → Fin k → ℝ => cReg (GenX.xin X (GenX.resGen mat tr X k f)) SX k j :=
    measurable_solveOn hx (fun j => measurable_ip (hx j) (hx k)) SX
  have hr : Measurable fun f : Fin n → Fin k → ℝ => GenX.xin X (GenX.resGen mat tr X k f) k
      - ∑ j ∈ range k, cReg (GenX.xin X (GenX.resGen mat tr X k f)) SX k j • GenX.xin X (GenX.resGen mat tr X k f) j :=
    (hx k).sub (Finset.measurable_sum _ fun j _ => (hc j).smul (hx j))
  have hd : ∀ t, Measurable fun f : Fin n → Fin k → ℝ =>
      dReg (GenX.xin X (GenX.resGen mat tr X k f)) (GenX.colOf (GenX.resGen mat tr X k f)) SX SU k t :=
    measurable_solveOn hx (fun t => measurable_ip (hG t) hr) SU
  unfold condMean
  simp only [Pi.add_apply, Finset.sum_apply, Pi.smul_apply, smul_eq_mul]
  exact (Finset.measurable_sum _ fun j _ => (hc j).mul ((measurable_pi_apply i).comp (hG j))).add
    (Finset.measurable_sum _ fun t _ => (hd t).mul ((measurable_pi_apply i).comp (hx t)))

lemma measurable_condScale (i : Fin n) : Measurable fun f => condScale (k := k) mat tr X SU f i :=
  (GenX.measurable_gsNrm_of mat tr X hX (GenX.measurable_resGen mat tr X hX k)).mul
    (measurable_const.sub (measEntries_projU (measurable_xin_resGen hX) SU i i)).sqrt

lemma measurable_condWeight {S : Set (Fin n → Fin k → ℝ)} (hS : MeasurableSet S) (i : Fin n) :
    Measurable (condWeight (k := k) mat tr X SU S i) :=
  Measurable.ite hS (measurable_pi_iff.2 fun l => measEntries_projStd (measurable_xin_resGen hX) SU i l)
    measurable_const

omit hX

/-- The first k G-vars of `resGen` at stage k + 1 are `resGen` at stage k of the first k columns. -/
lemma resGen_init (E : Fin n → Fin (k + 1) → ℝ) (i : Fin n) :
    Fin.init (GenX.resGen mat tr X (k + 1) E i) = GenX.resGen mat tr X k (initCol E) i := by
  simp [GenX.resGen, GenX.Fprog, GenX.ansS, Fin.init_snoc]
  rfl

/-- A row of `resGen` at stage k + 1 is the prefix row with the new coordinate appended. -/
lemma resGen_succ_row (E : Fin n → Fin (k + 1) → ℝ) (i : Fin n) :
    GenX.resGen mat tr X (k + 1) E i
      = Fin.snoc (α := fun _ => ℝ) (GenX.resGen mat tr X k (initCol E) i)
          (GenX.colOf (GenX.resGen mat tr X (k + 1) E) k i) := by
  rw [← resGen_init]
  simp only [GenX.colOf, Nat.lt_succ_self k, ↓reduceDIte]
  exact (Fin.snoc_init_self _).symm

variable (mat tr X) in
/-- The basis event with a nonzero innovation scale and leverages < 1, at the prefix f. -/
def GoodPrefix (f : Fin n → Fin k → ℝ) : Prop :=
  (∀ s < k, cls mat tr s = cls mat tr k →
      ∃ α : ℕ → ℝ, GenX.xin X (GenX.resGen mat tr X k f) s = ∑ j ∈ SX, α j • GenX.xin X (GenX.resGen mat tr X k f) j) ∧
    (∀ t < k, cls mat tr t = oppClass mat tr k → t ∉ SU → ∃ α : ℕ → ℝ,
      GenX.xin X (GenX.resGen mat tr X k f) t = ∑ j ∈ SU with j < t, α j • GenX.xin X (GenX.resGen mat tr X k f) j) ∧
    IsUnit (gramOn (GenX.xin X (GenX.resGen mat tr X k f)) SX).det ∧
    IsUnit (gramOn (GenX.xin X (GenX.resGen mat tr X k f)) SU).det ∧
    gsNrm (cls mat tr) (GenX.xin X (GenX.resGen mat tr X k f)) k ≠ 0 ∧
    ∀ i, projU (GenX.xin X (GenX.resGen mat tr X k f)) SU i i < 1

variable {SX SU}

lemma sum_condWeight_sq {S : Set (Fin n → Fin k → ℝ)} (hgood : ∀ f ∈ S, GoodPrefix (k := k) mat tr X SX SU f)
    (i : Fin n) (f : Fin n → Fin k → ℝ) : ∑ l, condWeight mat tr X SU S i f l ^ 2 = 1 := by
  by_cases hf : f ∈ S
  · obtain ⟨-, -, -, hD, -, hlev⟩ := hgood f hf
    simp only [condWeight, hf, ↓reduceIte]
    exact sum_projStd_sq (projU_transpose _ _) (projU_mul_self _ _ hD) (hlev i)
  · simp [condWeight, hf, Pi.single_apply]

/-- On a good prefix, the new coordinate of row i is a_i + σ_i ζ_i. -/
lemma resGen_snocCol_good {S : Set (Fin n → Fin k → ℝ)} (hSX : ∀ j ∈ SX, j < k ∧ cls mat tr j = cls mat tr k)
    (hSU : ∀ t ∈ SU, t < k ∧ cls mat tr t = oppClass mat tr k) {p : (Fin n → Fin k → ℝ) × (Fin n → ℝ)}
    (hp : p.1 ∈ S) (hg : GoodPrefix (k := k) mat tr X SX SU p.1) (i : Fin n) :
    GenX.colOf (GenX.resGen mat tr X (k + 1) (snocCol p)) k i
      = condMean mat tr X SX SU p.1 i + condScale mat tr X SU p.1 i * unitFun (condWeight mat tr X SU S i) p := by
  obtain ⟨hspanX, hspanU, hC, hD, -, hlev⟩ := hg
  have hGE : GenX.resGen mat tr X k (fun i => Fin.init (snocCol p i)) = GenX.resGen mat tr X k p.1 :=
    congrArg _ (initCol_snocCol p.1 p.2)
  have he : (fun l => snocCol p l (Fin.last k)) = p.2 := funext fun l => by simp [snocCol]
  rw [resGen_row_basis_event mat tr X (snocCol p) hGE hSX hSU hspanX hspanU hC hD (hlev i), he]
  simp [condMean, condScale, unitFun, condWeight, hp, mulVec, dotProduct, mul_comm]

include hX

/-- **Restricted absolute continuity through one instruction** (P76 §5.6): if the prefix rows are restrictedly
    absolutely continuous w.r.t. ν on a measurable set S of good prefixes, every Borel set B whose sections are
    null for ν ⊗ N(m(u), q), q > 0, is hit by no new row on S, almost surely. -/
theorem resGen_restricted_ac_succ {ν : Measure (Fin k → ℝ)} {S : Set (Fin n → Fin k → ℝ)} (hS : MeasurableSet S)
    (hSX : ∀ j ∈ SX, j < k ∧ cls mat tr j = cls mat tr k)
    (hSU : ∀ t ∈ SU, t < k ∧ cls mat tr t = oppClass mat tr k)
    (hgood : ∀ f ∈ S, GoodPrefix (k := k) mat tr X SX SU f)
    (hac : RestrictedAC (Limits.weightLaw n k) ν S fun i f => GenX.resGen mat tr X k f i)
    {m : (Fin k → ℝ) → ℝ} (hm : Measurable m) {q : ℝ≥0} (hq : q ≠ 0) {B : Set (Fin (k + 1) → ℝ)}
    (hB : MeasurableSet B) (hnull : ∫⁻ v, gaussianReal (m v) q (Prod.mk v ⁻¹' snocSet B) ∂ν = 0) (i : Fin n) :
    Limits.weightLaw n (k + 1) (initCol ⁻¹' S ∩ {E | GenX.resGen mat tr X (k + 1) E i ∈ B}) = 0 := by
  set P := (Limits.weightLaw n k).prod (stdPi n)
  have hR := GenX.measurable_resGen mat tr X hX (n := n) k
  have hset : MeasurableSet (initCol ⁻¹' S ∩ {E | GenX.resGen mat tr X (k + 1) E i ∈ B}) :=
    ((measurable_initCol n k) hS).inter
      (hB.preimage ((measurable_pi_apply i).comp (GenX.measurable_resGen mat tr X hX (k + 1))))
  rw [weightLaw_eq_snocCol, Measure.map_apply (measurable_snocCol n k) hset]
  have hw := fun j => measurable_condWeight (mat := mat) (tr := tr) (k := k) SU hX hS j
  have hacP : RestrictedAC P ν (Prod.fst ⁻¹' S) fun j p => GenX.resGen mat tr X k p.1 j := fun B' _ hν j => by
    have h : Prod.fst ⁻¹' S ∩ (fun p : (Fin n → Fin k → ℝ) × (Fin n → ℝ) => GenX.resGen mat tr X k p.1 j) ⁻¹' B'
        = (S ∩ (fun f => GenX.resGen mat tr X k f j) ⁻¹' B') ×ˢ Set.univ := by
      ext p
      simp
    rw [h, Measure.prod_prod, hac B' ‹_› hν j, zero_mul]
  have hstep := restricted_ac_step (P := P) measurable_fst hS
    (fun j => (measurable_pi_apply j).comp hR) hacP (a := fun j f => condMean mat tr X SX SU f j)
    (σ := fun j f => condScale mat tr X SU f j) (fun j => measurable_condMean SX SU hX j)
    (fun j => measurable_condScale SU hX j)
    (fun j f hf => mul_ne_zero (hgood f hf).2.2.2.2.1 (Real.sqrt_pos.2 (sub_pos.2 ((hgood f hf).2.2.2.2.2 j))).ne')
    (fun j => measurable_unitFun (hw j))
    (fun j => (indep_unit_functional _ (hw j) (sum_condWeight_sq hgood j)).1)
    (fun j => (indep_unit_functional _ (hw j) (sum_condWeight_sq hgood j)).2) hm hq
    (measurableSet_snocSet hB) hnull i
  refine measure_mono_null (fun p hp => ?_) hstep
  obtain ⟨hp1, hp2⟩ := hp
  have hpS : p.1 ∈ S := by
    rw [← initCol_snocCol p.1 p.2]
    exact hp1
  refine ⟨hpS, ?_⟩
  change Fin.snoc (α := fun _ => ℝ) (GenX.resGen mat tr X k p.1 i) _ ∈ B
  rw [← resGen_snocCol_good hSX hSU hpS (hgood _ hpS) i, ← initCol_snocCol p.1 p.2, ← resGen_succ_row]
  exact hp2

/-- **Restricted absolute continuity w.r.t. the limit law** (P76 (5.2) at m + 1 on the positive-innovation branch):
    rows restrictedly absolutely continuous w.r.t. μ_k on a measurable set of good prefixes, and q_* > 0, give
    restricted absolute continuity of the new rows w.r.t. μ_(k+1) there. -/
theorem resGen_restricted_ac_limLaw {σ : ℕ → ℝ} {φ : (k : ℕ) → (Fin k → ℝ) → ℝ} {θ : ℕ → ℝ} (hφ : ∀ a, Measurable (φ a))
    {S : Set (Fin n → Fin k → ℝ)} (hS : MeasurableSet S)
    (hSX : ∀ j ∈ SX, j < k ∧ cls mat tr j = cls mat tr k)
    (hSU : ∀ t ∈ SU, t < k ∧ cls mat tr t = oppClass mat tr k)
    (hgood : ∀ f ∈ S, GoodPrefix (k := k) mat tr X SX SU f)
    (hac : RestrictedAC (Limits.weightLaw n k) (limLaw mat tr σ φ θ k) S fun i f => GenX.resGen mat tr X k f i)
    (hq : 0 < qStar mat tr σ φ (limLaw mat tr σ φ θ k)) :
    RestrictedAC (Limits.weightLaw n (k + 1)) (limLaw mat tr σ φ θ (k + 1)) (initCol ⁻¹' S)
      fun i E => GenX.resGen mat tr X (k + 1) E i := fun _ hB h0 i =>
  resGen_restricted_ac_succ hX hS hSX hSU hgood hac (measurable_meanStar hφ _) (Real.toNNReal_pos.2 hq).ne' hB
    (limLaw_hnull hφ hB h0) i

end TensorEngine.Programs.Measurable
