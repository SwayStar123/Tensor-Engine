/- The limit row law of a row-wise measurable NETSOR⊤ program (P76 §2, (2.2)–(2.4); gap G5a).

   Instruction k reads x_k = σ_k φ_k(u_(<k)) from the prefix row u. Under the prefix law ν the retained earlier
   inputs of a class are those with a nonzero population Gram–Schmidt pivot (P76 §2: bases chosen from the
   population law); c_* = C_*⁻¹b_*, R = x − c_*ᵀX, q_* = E R², d_* = D_*⁻¹θ_k E[V R] ((2.2)–(2.3) at θ ≡ 1; at
   unequal widths θ_k = √(ρ_in/ρ_out) scales the d-term). The limit law is defined by (2.4): μ_0 = δ,
   μ_(k+1) = law of (u, c_*ᵀY(u) + d_*ᵀU(u) + √q_* N), u ~ μ_k, N ~ N(0, 1) independent (q_* = 0 gives the
   zero-innovation branch). For pseudo-Lipschitz φ it is the law of the PL theory's limit row
   (`limLaw_eq_map_zG`). `limLaw_hnull` turns μ_(k+1)(B) = 0 into the section-null input of `restricted_ac_step`. -/
import TensorEngine.Proofs.Programs.Measurable.BasisEvent
import TensorEngine.Proofs.Programs.Measurable.GaussShift

open Finset MeasureTheory ProbabilityTheory
open scoped NNReal ENNReal

noncomputable section

namespace TensorEngine.Programs.Measurable

open TensorEngine.Programs

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) (θ : ℕ → ℝ)

/-- The row-wise input map x̃^a_j = σ_a φ_a(g_j^(<a)). -/
def rowX : GenX.InMap := fun a G j => σ a * φ a (G j)

variable {σ φ} in
lemma xin_rowX {n k : ℕ} (G : Fin n → Fin k → ℝ) (a : ℕ) : GenX.xin (rowX σ φ) G a = fun i => inp σ φ k a (G i) := by
  unfold GenX.xin inp rowX
  split_ifs <;> rfl

variable {σ φ} in
lemma meas_rowX (hφ : ∀ a, Measurable (φ a)) : GenX.Meas (rowX σ φ) := fun _ a =>
  measurable_pi_iff.2 fun j => measurable_const.mul ((hφ a).comp (measurable_pi_apply j))

/-- At width n, X is the row-wise input weighted per row, x_a(i) = w_a(i)·x̃_a(u_i), one weight per class. -/
def RowWeighted (X : GenX.InMap) (n : ℕ) (w : ℕ → ℕ → ℝ) : Prop :=
  (∀ k (G : Fin n → Fin k → ℝ) a (i : Fin n), GenX.xin X G a i = w a i * inp σ φ k a (G i)) ∧
    ∀ a b, cls mat tr a = cls mat tr b → w a = w b

variable {mat tr σ φ} in
lemma rowWeighted_rowX (n : ℕ) : RowWeighted mat tr σ φ (rowX σ φ) n fun _ _ => 1 :=
  ⟨fun _ G a i => by rw [one_mul, xin_rowX], fun _ _ _ => rfl⟩

variable {mat tr σ φ} in
/-- A row-wise relation among same-class inputs is a relation among the weighted input vectors. -/
lemma RowWeighted.xin_comb {X : GenX.InMap} {n : ℕ} {w : ℕ → ℕ → ℝ} (hW : RowWeighted mat tr σ φ X n w)
    {k s : ℕ} {G : Fin n → Fin k → ℝ} {T : Finset ℕ} (hT : ∀ j ∈ T, cls mat tr j = cls mat tr s) {β : ℕ → ℝ}
    (h : ∀ i, inp σ φ k s (G i) = ∑ j ∈ T, β j * inp σ φ k j (G i)) :
    GenX.xin X G s = ∑ j ∈ T, β j • GenX.xin X G j := by
  funext i
  simp only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul, hW.1, h i, Finset.mul_sum]
  refine Finset.sum_congr rfl fun j hj => ?_
  rw [hW.2 j s (hT j hj)]
  ring

section Pop

variable {k : ℕ} (ν : Measure (Fin k → ℝ))

/-- The population Gram matrix E[x_a x_b] of the inputs under the prefix law ν. -/
def popGram (a b : ℕ) : ℝ := ∫ u, inp σ φ k a u * inp σ φ k b u ∂ν

/-- The retained earlier inputs of class w: those with a nonzero population Gram–Schmidt pivot. -/
def retained (w : Fin (2 * M)) : Finset ℕ :=
  (range k).filter fun j => cls mat tr j = w ∧ cholRec (cls mat tr) (popGram σ φ ν) j j ≠ 0

/-- c_* = C_*⁻¹ b_* on the retained same-class inputs. -/
def cStar : ℕ → ℝ :=
  solveMat (popGram σ φ ν) (retained mat tr σ φ ν (cls mat tr k)) fun j => popGram σ φ ν j k

/-- The population residual R(u) = x(u) − c_*ᵀX(u). -/
def resStar (u : Fin k → ℝ) : ℝ :=
  inp σ φ k k u - ∑ j ∈ retained mat tr σ φ ν (cls mat tr k), cStar mat tr σ φ ν j * inp σ φ k j u

/-- q_* = E R². -/
def qStar : ℝ := ∫ u, resStar mat tr σ φ ν u ^ 2 ∂ν

/-- d_* = D_*⁻¹ θ_k E[V R] on the retained opposite-class inputs (θ ≡ 1: P76). -/
def dStar : ℕ → ℝ :=
  solveMat (popGram σ φ ν) (retained mat tr σ φ ν (oppClass mat tr k)) fun t =>
    θ k * ∫ u, eg u t * resStar mat tr σ φ ν u ∂ν

/-- The conditional mean c_*ᵀY(u) + d_*ᵀU(u) of the new G-var. -/
def meanStar (u : Fin k → ℝ) : ℝ :=
  ∑ j ∈ retained mat tr σ φ ν (cls mat tr k), cStar mat tr σ φ ν j * eg u j
    + ∑ t ∈ retained mat tr σ φ ν (oppClass mat tr k), dStar mat tr σ φ θ ν t * inp σ φ k t u

/-- The new row (u, m_*(u) + √q_* z). -/
def stepRow (p : (Fin k → ℝ) × ℝ) : Fin (k + 1) → ℝ :=
  Fin.snoc (α := fun _ => ℝ) p.1 (meanStar mat tr σ φ θ ν p.1 + √(qStar mat tr σ φ ν) * p.2)

end Pop

/-- **The limit row law** ((2.4)): μ_(k+1) is the law of (u, m_*(u) + √q_* N) for u ~ μ_k, N ~ N(0, 1). -/
def limLaw : (k : ℕ) → Measure (Fin k → ℝ)
  | 0 => Measure.dirac Fin.elim0
  | k + 1 => ((limLaw k).prod (gaussianReal 0 1)).map (stepRow mat tr σ φ θ (limLaw k))

variable {mat tr σ φ θ}

lemma mem_retained_iff {k : ℕ} {ν : Measure (Fin k → ℝ)} {w : Fin (2 * M)} {j : ℕ} :
    j ∈ retained mat tr σ φ ν w ↔ j < k ∧ cls mat tr j = w ∧ cholRec (cls mat tr) (popGram σ φ ν) j j ≠ 0 := by
  simp [retained]

lemma measurable_inp (hφ : ∀ a, Measurable (φ a)) (k a : ℕ) : Measurable (inp σ φ k a) := by
  unfold inp
  split_ifs
  · exact ((hφ a).comp (Measurable.of_eval fun i => measurable_pi_apply _)).const_mul _
  · exact measurable_const

lemma measurable_eg (k s : ℕ) : Measurable fun u : Fin k → ℝ => eg u s := by
  unfold eg
  split_ifs
  · exact measurable_pi_apply _
  · exact measurable_const

lemma measurable_meanStar (hφ : ∀ a, Measurable (φ a)) {k : ℕ} (ν : Measure (Fin k → ℝ)) :
    Measurable (meanStar mat tr σ φ θ ν) :=
  (Finset.measurable_sum _ fun j _ => (measurable_eg k j).const_mul _).add
    (Finset.measurable_sum _ fun t _ => (measurable_inp hφ k t).const_mul _)

/-- (u, y) ↦ (u, y) as a row of length k + 1. -/
lemma measurable_snoc (k : ℕ) : Measurable fun p : (Fin k → ℝ) × ℝ => Fin.snoc (α := fun _ => ℝ) p.1 p.2 := by
  refine Measurable.of_eval fun i => ?_
  refine Fin.lastCases ?_ (fun j => ?_) i
  · simp only [Fin.snoc_last]
    exact measurable_snd
  · simp only [Fin.snoc_castSucc]
    exact (measurable_pi_apply j).comp measurable_fst

lemma measurable_stepRow (hφ : ∀ a, Measurable (φ a)) {k : ℕ} (ν : Measure (Fin k → ℝ)) :
    Measurable (stepRow mat tr σ φ θ ν) := by
  have hm := measurable_meanStar (mat := mat) (tr := tr) (σ := σ) (θ := θ) hφ ν
  exact (measurable_snoc k).comp (measurable_fst.prodMk (by fun_prop))

theorem isProbabilityMeasure_limLaw (hφ : ∀ a, Measurable (φ a)) :
    ∀ k, IsProbabilityMeasure (limLaw mat tr σ φ θ k)
  | 0 => by
    rw [limLaw]
    infer_instance
  | k + 1 => by
    have := isProbabilityMeasure_limLaw hφ k
    rw [limLaw]
    exact (Measure.isProbabilityMeasure_map_iff (measurable_stepRow hφ _).aemeasurable).2 inferInstance

/-- The section of a set of rows of length k + 1 at a prefix u. -/
def snocSet {k : ℕ} (B : Set (Fin (k + 1) → ℝ)) : Set ((Fin k → ℝ) × ℝ) :=
  {p | Fin.snoc (α := fun _ => ℝ) p.1 p.2 ∈ B}

lemma measurableSet_snocSet {k : ℕ} {B : Set (Fin (k + 1) → ℝ)} (hB : MeasurableSet B) :
    MeasurableSet (snocSet B) :=
  hB.preimage (measurable_snoc k)

/-- **The section-null input of `restricted_ac_step`**: a μ_(k+1)-null Borel set of rows has N(m_*(u), q_*)-null
    sections, integrated against μ_k. -/
theorem limLaw_hnull (hφ : ∀ a, Measurable (φ a)) {k : ℕ} {B : Set (Fin (k + 1) → ℝ)} (hB : MeasurableSet B)
    (h0 : limLaw mat tr σ φ θ (k + 1) B = 0) :
    ∫⁻ v, gaussianReal (meanStar mat tr σ φ θ (limLaw mat tr σ φ θ k) v)
      (qStar mat tr σ φ (limLaw mat tr σ φ θ k)).toNNReal (Prod.mk v ⁻¹' snocSet B) ∂(limLaw mat tr σ φ θ k) = 0 := by
  set ν := limLaw mat tr σ φ θ k
  have hq : 0 ≤ qStar mat tr σ φ ν := integral_nonneg fun _ => sq_nonneg _
  have hT : MeasurableSet (stepRow mat tr σ φ θ ν ⁻¹' B) := (measurable_stepRow hφ ν) hB
  rw [limLaw, Measure.map_apply (measurable_stepRow hφ ν) hB, Measure.prod_apply hT] at h0
  refine (lintegral_congr fun v => ?_).trans h0
  rw [← Real.sq_sqrt hq, ← map_affine_gaussianReal,
    Measure.map_apply (by fun_prop) ((measurableSet_snocSet hB).preimage measurable_prodMk_left)]
  rfl

end TensorEngine.Programs.Measurable
