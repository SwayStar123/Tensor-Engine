/- TP3's Z for Borel nonlinearities: the limit row of Theorem A as a map of a standard Gaussian row (gap G5a).

   `zRow K ξ` reads the recursion (2.4) on ξ ~ N(0, I_K): Z_k = m_*(Z_<k) + √q_* ξ_k, so μ_K is the law of `zRow K`
   (`limLaw_eq_map_zRow`) and the first k coordinates of `zRow K ξ` are `zRow k` of the first k coordinates of ξ
   (`restrRow_zRow`). `xRow K a` is the input x_a = σ_a φ_a(Z_<a), `zHat K j` is Ẑ_j = Σ_s L_js ξ_s with L the
   population Cholesky factor of the inputs at stage K (`cholStar`), and `oppIdx k` indexes the earlier uses of the
   class opposite to k (TP3's W^⊤y^i introduced before x [N:222-231]). Stage-k population objects are read at stage K
   (`integral_restrRow_zRow`, `popGram_eq_integral`, `cholRec_stage`, `mem_retained_stage`). -/
import TensorEngine.Proofs.Programs.Measurable.Limit
import TensorEngine.Proofs.Programs.General.X.MCalc

open Finset MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Programs.Measurable

open TensorEngine.Programs
open TensorEngine.Programs.GenX (restrRow measurable_restrRow stdPi_map_restr)

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ)

/-- The limit row as a map of a standard Gaussian row: Z_k = m_*(Z_<k) + √q_* ξ_k ((2.4)). -/
def zRow : (k : ℕ) → (Fin k → ℝ) → Fin k → ℝ
  | 0 => fun _ => Fin.elim0
  | k + 1 => fun ξ => stepRow mat tr σ φ (limLaw mat tr σ φ k) (zRow k (Fin.init ξ), ξ (Fin.last k))

/-- The input x_a = σ_a φ_a(Z_<a) of instruction a in the limit row. -/
abbrev xRow (K a : ℕ) (ξ : Fin K → ℝ) : ℝ := inp σ φ K a (zRow mat tr σ φ K ξ)

/-- The population Cholesky factor of the inputs at stage K. -/
abbrev cholStar (K : ℕ) : ℕ → ℕ → ℝ := cholRec (cls mat tr) (popGram σ φ (limLaw mat tr σ φ K))

/-- Ẑ_j = Σ_s L_js ξ_s, the Gaussian part of G-var j. -/
def zHat (K j : ℕ) (ξ : Fin K → ℝ) : ℝ := ∑ s : Fin K, cholStar mat tr σ φ K j s * ξ s

/-- The earlier uses of the class opposite to k. -/
abbrev oppIdx (k : ℕ) : Type := {t : Fin k // cls mat tr t = oppClass mat tr k}

variable {mat tr σ φ}

lemma cholStar_gt {K a s : ℕ} (h : a < s) : cholStar mat tr σ φ K a s = 0 := cholRec_gt _ _ h

lemma cholStar_of_ne {K a s : ℕ} (h : cls mat tr s ≠ cls mat tr a) : cholStar mat tr σ φ K a s = 0 :=
  cholRec_eq_zero_of_ne _ _ h

lemma zRow_snoc (k : ℕ) (v : Fin k → ℝ) (z : ℝ) :
    zRow mat tr σ φ (k + 1) (Fin.snoc (α := fun _ => ℝ) v z)
      = stepRow mat tr σ φ (limLaw mat tr σ φ k) (zRow mat tr σ φ k v, z) := by
  simp only [zRow, Fin.init_snoc, Fin.snoc_last]

lemma init_zRow (k : ℕ) (ξ : Fin (k + 1) → ℝ) :
    Fin.init (zRow mat tr σ φ (k + 1) ξ) = zRow mat tr σ φ k (Fin.init ξ) := by
  simp only [zRow, stepRow, Fin.init_snoc]

lemma measurable_zRow (hφ : ∀ a, Measurable (φ a)) : ∀ k, Measurable (zRow mat tr σ φ k)
  | 0 => measurable_const
  | k + 1 => (measurable_stepRow hφ _).comp
      (((measurable_zRow hφ k).comp (measurable_init k)).prodMk (measurable_pi_apply _))

/-- **μ_K is the law of `zRow K`** under N(0, I_K). -/
theorem limLaw_eq_map_zRow (hφ : ∀ a, Measurable (φ a)) :
    ∀ k, limLaw mat tr σ φ k = (stdPi k).map (zRow mat tr σ φ k)
  | 0 => by
    rw [show zRow mat tr σ φ 0 = fun _ => Fin.elim0 from rfl, Measure.map_const, measure_univ, one_smul]
    rfl
  | k + 1 => by
    have hz := measurable_zRow (mat := mat) (tr := tr) (σ := σ) hφ k
    have hsnoc := measurePreserving_snocRow k
    have e : (limLaw mat tr σ φ k).prod (gaussianReal 0 1)
        = ((stdPi k).prod (gaussianReal 0 1)).map (Prod.map (zRow mat tr σ φ k) id) := by
      rw [← prod_map_left _ _ hz, ← limLaw_eq_map_zRow hφ k]
    rw [show limLaw mat tr σ φ (k + 1) = ((limLaw mat tr σ φ k).prod (gaussianReal 0 1)).map
      (stepRow mat tr σ φ (limLaw mat tr σ φ k)) from rfl, e,
      Measure.map_map (measurable_stepRow hφ _) (hz.prodMap measurable_id), ← hsnoc.map_eq,
      Measure.map_map (measurable_zRow (mat := mat) (tr := tr) (σ := σ) hφ (k + 1)) hsnoc.measurable]
    congr 1
    funext p
    exact (zRow_snoc k p.1 p.2).symm

/-- The first k coordinates of the stage-K row are the stage-k row of the first k coordinates of ξ. -/
lemma restrRow_zRow {k K : ℕ} (h : k ≤ K) :
    ∀ ξ : Fin K → ℝ, restrRow h (zRow mat tr σ φ K ξ) = zRow mat tr σ φ k (restrRow h ξ) := by
  induction K, h using Nat.le_induction with
  | base => exact fun _ => rfl
  | succ K hk ih =>
    intro ξ
    have e (h' : k ≤ K + 1) (v : Fin (K + 1) → ℝ) : restrRow h' v = restrRow hk (Fin.init v) := rfl
    rw [e, e, init_zRow, ih]

/-- Coordinate j of the limit row: Z_j = m_*(Z_<j) + √q_* ξ_j. -/
lemma zRow_apply {K : ℕ} (ξ : Fin K → ℝ) (j : Fin K) :
    zRow mat tr σ φ K ξ j = meanStar mat tr σ φ (limLaw mat tr σ φ j) (restrRow j.isLt.le (zRow mat tr σ φ K ξ))
      + √(qStar mat tr σ φ (limLaw mat tr σ φ j)) * ξ j := by
  have hj : (j : ℕ) + 1 ≤ K := j.isLt
  have h := congrFun (restrRow_zRow (mat := mat) (tr := tr) (σ := σ) (φ := φ) hj ξ) (Fin.last j)
  rw [restrRow_zRow]
  simp only [restrRow, zRow, stepRow, Fin.snoc_last] at h
  exact h

/-- Integrals of functions of the first k coordinates of the stage-K row are stage-k integrals. -/
lemma integral_restrRow_zRow (hφ : ∀ a, Measurable (φ a)) {k K : ℕ} (h : k ≤ K) {f : (Fin k → ℝ) → ℝ}
    (hf : Measurable f) :
    ∫ ξ, f (restrRow h (zRow mat tr σ φ K ξ)) ∂(stdPi K) = ∫ u, f u ∂(limLaw mat tr σ φ k) := by
  simp_rw [restrRow_zRow h]
  rw [limLaw_eq_map_zRow hφ k, integral_map (measurable_zRow hφ k).aemeasurable hf.aestronglyMeasurable,
    ← stdPi_map_restr h]
  exact (integral_map (measurable_restrRow h).aemeasurable
    (hf.comp (measurable_zRow hφ k)).aestronglyMeasurable).symm

lemma inp_restrRow {k K a : ℕ} (h : k ≤ K) (ha : a ≤ k) (v : Fin K → ℝ) :
    inp σ φ K a v = inp σ φ k a (restrRow h v) := by
  simp only [inp, dite_eq_left ha, dite_eq_left (ha.trans h)]
  rfl

/-- The stage-k population Gram matrix, read on the stage-K limit row. -/
lemma popGram_eq_integral (hφ : ∀ a, Measurable (φ a)) {k K a b : ℕ} (h : k ≤ K) (ha : a ≤ k) (hb : b ≤ k) :
    popGram σ φ (limLaw mat tr σ φ k) a b = ∫ ξ, xRow mat tr σ φ K a ξ * xRow mat tr σ φ K b ξ ∂(stdPi K) := by
  simp_rw [xRow, inp_restrRow h ha, inp_restrRow h hb]
  exact (integral_restrRow_zRow hφ h ((measurable_inp hφ k a).mul (measurable_inp hφ k b))).symm

lemma popGram_stage (hφ : ∀ a, Measurable (φ a)) {k K a b : ℕ} (h : k ≤ K) (ha : a ≤ k) (hb : b ≤ k) :
    popGram σ φ (limLaw mat tr σ φ k) a b = popGram σ φ (limLaw mat tr σ φ K) a b := by
  rw [popGram_eq_integral hφ h ha hb, popGram_eq_integral hφ le_rfl (ha.trans h) (hb.trans h)]

/-- Rows a ≤ k of the stage-k Cholesky factor are rows of the stage-K one. -/
lemma cholRec_stage (hφ : ∀ a, Measurable (φ a)) {k K a : ℕ} (h : k ≤ K) (ha : a ≤ k) (s : ℕ) :
    cholRec (cls mat tr) (popGram σ φ (limLaw mat tr σ φ k)) a s = cholStar mat tr σ φ K a s :=
  cholRec_congr (cls mat tr) a (fun _ _ hc hd => popGram_stage hφ h (hc.trans ha) (hd.trans ha)) s

lemma mem_retained_stage (hφ : ∀ a, Measurable (φ a)) {k K : ℕ} (h : k ≤ K) {w : Fin (2 * M)} {j : ℕ} :
    j ∈ retained mat tr σ φ (limLaw mat tr σ φ k) w ↔ j < k ∧ cls mat tr j = w ∧ cholStar mat tr σ φ K j j ≠ 0 := by
  rw [mem_retained_iff]
  refine ⟨fun ⟨hj, hc, hp⟩ => ⟨hj, hc, ?_⟩, fun ⟨hj, hc, hp⟩ => ⟨hj, hc, ?_⟩⟩
  · rwa [← cholRec_stage hφ h hj.le]
  · rwa [cholRec_stage hφ h hj.le]

end TensorEngine.Programs.Measurable
