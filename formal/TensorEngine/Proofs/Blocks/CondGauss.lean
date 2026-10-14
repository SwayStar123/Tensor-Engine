/- Fresh Gaussian rows on d vectors, conditionally on the vectors, for any d and any Gram matrix (singular included):
   * `cond_rows`: Y(r, c) = (1/√n) Σ_i Z(r, i) X(c, i) with Z iid N(0, 1) has the law of the Cholesky mix
     (L ζ)(r, c) = Σ_s L_cs ζ(r, s), ζ iid N(0, 1), L the Cholesky coefficients of the Gram of the rows of X
     (`map_rows_eq`, `gram_chol`).
   * `cond_rows_limit`: when X is itself iid N(0, 1) (n = m dh coordinates), its Gram tends to the identity, the
     Cholesky coefficients to the identity (`cholRec_cvp`, nonzero pivots at the identity), and by bounded convergence
     E H(Y) → E H(ζ) for every bounded continuous H. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Blocks.GaussRows
import TensorEngine.Proofs.Blocks.RandStream

open MeasureTheory ProbabilityTheory Filter Topology Matrix

noncomputable section

namespace TensorEngine.Blocks

open Programs
open Limits (PseudoLipschitz)

/-! ### Continuous mapping in probability for finitely many variables -/

lemma CvP.comp_pi {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)} {κ : Type*} [Fintype κ]
    {X : κ → ∀ n, Ω n → ℝ} {a : κ → ℝ} (h : ∀ k, CvP μ (X k) (a k)) (F : (κ → ℝ) → ℝ) (hF : ContinuousAt F a) :
    CvP μ (fun n ω => F (fun k => X k n ω)) (F a) := by
  intro ε hε
  obtain ⟨δ, hδ, hball⟩ := Metric.continuousAt_iff.mp hF ε hε
  have hsub : ∀ n, {ω : Ω n | ε ≤ |F (fun k => X k n ω) - F a|} ⊆ ⋃ k, {ω | δ ≤ |X k n ω - a k|} := by
    intro n ω hω
    by_contra hc
    simp only [Set.mem_iUnion, Set.mem_setOf_eq, not_exists, not_le] at hc
    have hd : dist (fun k => X k n ω) a < δ := by
      rw [dist_pi_lt_iff hδ]
      intro k
      rw [Real.dist_eq]
      exact hc k
    have := hball hd
    rw [Real.dist_eq] at this
    exact absurd hω (not_le.mpr this)
  have hsum : Tendsto (fun n => ∑ k, μ n {ω | δ ≤ |X k n ω - a k|}) atTop (𝓝 0) := by
    have := tendsto_finset_sum (Finset.univ : Finset κ) fun k _ => h k δ hδ
    simpa using this
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hsum
    (Eventually.of_forall fun n => zero_le) (Eventually.of_forall fun n => ?_)
  exact (measure_mono (hsub n)).trans (measure_iUnion_fintype_le _ _)

/-- Continuous mapping within a set: if the vector X n ω stays in s and tends to a coordinatewise in probability, and F
    is continuous within s at a, then F(X) tends to F(a) in probability. -/
lemma CvP.comp_within {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)} {κ : Type*} [Fintype κ]
    {X : κ → ∀ n, Ω n → ℝ} {a : κ → ℝ} (h : ∀ k, CvP μ (X k) (a k)) {s : Set (κ → ℝ)}
    (hs : ∀ n ω, (fun k => X k n ω) ∈ s) (F : (κ → ℝ) → ℝ) (hF : ContinuousWithinAt F s a) :
    CvP μ (fun n ω => F (fun k => X k n ω)) (F a) := by
  intro ε hε
  obtain ⟨δ, hδ, hball⟩ := Metric.continuousWithinAt_iff.mp hF ε hε
  have hsub : ∀ n, {ω : Ω n | ε ≤ |F (fun k => X k n ω) - F a|} ⊆ ⋃ k, {ω | δ ≤ |X k n ω - a k|} := by
    intro n ω hω
    by_contra hc
    simp only [Set.mem_iUnion, Set.mem_setOf_eq, not_exists, not_le] at hc
    have hd : dist (fun k => X k n ω) a < δ := by
      rw [dist_pi_lt_iff hδ]
      intro k
      rw [Real.dist_eq]
      exact hc k
    have := hball (hs n ω) hd
    rw [Real.dist_eq] at this
    exact absurd hω (not_le.mpr this)
  have hsum : Tendsto (fun n => ∑ k, μ n {ω | δ ≤ |X k n ω - a k|}) atTop (𝓝 0) := by
    have := tendsto_finset_sum (Finset.univ : Finset κ) fun k _ => h k δ hδ
    simpa using this
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hsum
    (Eventually.of_forall fun n => zero_le) (Eventually.of_forall fun n => ?_)
  exact (measure_mono (hsub n)).trans (measure_iUnion_fintype_le _ _)

/-- Continuity within a set from sequences. -/
lemma continuousWithinAt_of_seq {κ : Type*} [Fintype κ] {F : (κ → ℝ) → ℝ} {s : Set (κ → ℝ)} {a : κ → ℝ}
    (h : ∀ x : ℕ → κ → ℝ, (∀ n, x n ∈ s) → Tendsto x atTop (𝓝 a) → Tendsto (fun n => F (x n)) atTop (𝓝 (F a))) :
    ContinuousWithinAt F s a := by
  unfold ContinuousWithinAt
  rw [tendsto_iff_seq_tendsto]
  intro x hx
  rw [tendsto_nhdsWithin_iff] at hx
  obtain ⟨hx1, hx2⟩ := hx
  obtain ⟨N, hN⟩ := eventually_atTop.1 hx2
  have h2 := h (fun n => x (n + N)) (fun n => hN _ (by omega)) (hx1.comp (tendsto_add_atTop_nat N))
  exact (tendsto_add_atTop_iff_nat N).1 h2

/-- A limit in probability of nonnegative variables is nonnegative. -/
lemma CvP.nonneg {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)} [∀ n, IsProbabilityMeasure (μ n)]
    {X : ∀ n, Ω n → ℝ} {a : ℝ} (h : CvP μ X a) (hX : ∀ n ω, 0 ≤ X n ω) : 0 ≤ a := by
  by_contra ha
  have ha := not_le.mp ha
  have h1 := h (-a / 2) (by linarith)
  have e : ∀ n, {ω : Ω n | -a / 2 ≤ |X n ω - a|} = Set.univ := by
    intro n
    ext ω
    simp only [Set.mem_setOf_eq, Set.mem_univ, iff_true]
    have := hX n ω
    rw [abs_of_nonneg (by linarith)]
    linarith
  simp_rw [e, measure_univ] at h1
  exact one_ne_zero (tendsto_nhds_unique tendsto_const_nhds h1)

/-! ### The conditional law of fresh rows on fixed vectors -/

section Cond

variable {ι : Type*} [Fintype ι] [DecidableEq ι] {d n : ℕ}

/-- The block-diagonal kernel I ⊗ K: entry ((r, p), (r', q)) is [r = r'] K_pq. -/
def kronK {S : ℕ} (K : Matrix (Fin S) (Fin S) ℝ) : Matrix (ι × Fin S) (ι × Fin S) ℝ :=
  fun x y => if x.1 = y.1 then K x.2 y.2 else 0

/-- Fresh rows on d vectors: Y(r, c) = (1/√n) Σ_i Z(r, i) X(c, i). -/
def yRows (Z : ι × Fin n → ℝ) (X : Fin d × Fin n → ℝ) : ι × Fin d → ℝ :=
  fun rc => (∑ i, Z (rc.1, i) * X (rc.2, i)) / Real.sqrt n

/-- The vectors of X as a ℕ-indexed family (0 beyond d). -/
def xFam (X : Fin d × Fin n → ℝ) : ℕ → Fin n → ℝ := fun c i => if h : c < d then X (⟨c, h⟩, i) else 0

/-- The Cholesky coefficients of the Gram of the vectors of X. -/
def cholX (X : Fin d × Fin n → ℝ) : Fin d → Fin d → ℝ := fun c s => cholG (xFam X) c s

/-- The Cholesky mix of iid coordinates: (L ζ)(r, c) = Σ_s L_cs ζ(r, s). -/
def lmix (L : Fin d → Fin d → ℝ) (ζ : ι × Fin d → ℝ) : ι × Fin d → ℝ := fun rc => ∑ s, L rc.2 s * ζ (rc.1, s)

/-- A block-diagonal matrix with the same block f on every row index r. -/
def bdMat {κ : Type*} (f : Fin d → κ → ℝ) : Matrix (ι × Fin d) (ι × κ) ℝ :=
  fun rc rk => if rc.1 = rk.1 then f rc.2 rk.2 else 0

lemma bdMat_mulVec {κ : Type*} [Fintype κ] (f : Fin d → κ → ℝ) (v : ι × κ → ℝ) (rc : ι × Fin d) :
    (bdMat f *ᵥ v) rc = ∑ k, f rc.2 k * v (rc.1, k) := by
  simp only [bdMat, mulVec, dotProduct, Fintype.sum_prod_type, ite_mul, zero_mul]
  rw [Finset.sum_eq_single rc.1]
  · simp
  · intro r _ hr
    exact Finset.sum_eq_zero fun k _ => if_neg (Ne.symm hr)
  · intro h
    exact absurd (Finset.mem_univ _) h

lemma bdMat_gram {κ : Type*} [Fintype κ] (f : Fin d → κ → ℝ) (rc rc' : ι × Fin d) :
    (bdMat (ι := ι) f * (bdMat (ι := ι) f).transpose) rc rc' = if rc.1 = rc'.1 then ∑ k, f rc.2 k * f rc'.2 k else 0 := by
  rw [mul_apply]
  simp only [transpose_apply, bdMat, Fintype.sum_prod_type, ite_mul, zero_mul, mul_ite, mul_zero]
  rw [Finset.sum_eq_single rc.1]
  · by_cases h : rc.1 = rc'.1
    · simp [h]
    · simp [h, Ne.symm h]
  · intro r _ hr
    exact Finset.sum_eq_zero fun k _ => by simp [Ne.symm hr]
  · intro h
    exact absurd (Finset.mem_univ _) h

lemma yRows_eq (Z : ι × Fin n → ℝ) (X : Fin d × Fin n → ℝ) :
    yRows Z X = bdMat (ι := ι) (fun c i => X (c, i) / Real.sqrt n) *ᵥ Z := by
  funext rc
  rw [bdMat_mulVec]
  unfold yRows
  rw [Finset.sum_div]
  exact Finset.sum_congr rfl fun i _ => by ring

lemma lmix_eq (L : Fin d → Fin d → ℝ) (ζ : ι × Fin d → ℝ) : lmix L ζ = bdMat (ι := ι) L *ᵥ ζ := by
  funext rc
  rw [bdMat_mulVec]
  rfl

lemma ip_xFam (X : Fin d × Fin n → ℝ) (c c' : Fin d) :
    ip (xFam X c) (xFam X c') = ∑ i, X (c, i) / Real.sqrt n * (X (c', i) / Real.sqrt n) := by
  unfold ip xFam
  simp only [dif_pos c.isLt, dif_pos c'.isLt]
  rw [Finset.sum_div]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [div_mul_div_comm, Real.mul_self_sqrt (Nat.cast_nonneg n)]

lemma gram_cholX (X : Fin d × Fin n → ℝ) (c c' : Fin d) :
    ∑ i, X (c, i) / Real.sqrt n * (X (c', i) / Real.sqrt n) = ∑ s, cholX X c s * cholX X c' s := by
  rw [← ip_xFam, gram_chol (xFam X) c.isLt c'.isLt, Finset.sum_range (fun s => cholG (xFam X) c s * cholG (xFam X) c' s)]
  rfl

/-- The Gaussian integral of G at the Cholesky mix L. -/
def PsiG (G : (ι × Fin d → ℝ) → ℝ) (L : Fin d → Fin d → ℝ) : ℝ := ∫ ζ, G (lmix L ζ) ∂(stdG (ι × Fin d))

/-- **Conditional law of fresh rows**: the Gaussian integral over the rows at fixed vectors X is the Cholesky-mixed
    Gaussian integral (any Gram, no nondegeneracy). -/
theorem cond_rows (X : Fin d × Fin n → ℝ) (G : (ι × Fin d → ℝ) → ℝ) (hG : Measurable G) :
    ∫ Z, G (yRows Z X) ∂(stdG (ι × Fin n)) = PsiG G (cholX X) := by
  set A : Matrix (ι × Fin d) (ι × Fin n) ℝ := bdMat (ι := ι) (fun c i => X (c, i) / Real.sqrt n) with hA
  set B : Matrix (ι × Fin d) (ι × Fin d) ℝ := bdMat (ι := ι) (cholX X) with hB
  have hgram : A * A.transpose = B * B.transpose := by
    funext rc rc'
    rw [bdMat_gram, bdMat_gram, gram_cholX]
  have hlaw := map_rows_eq _ _ hgram
  unfold PsiG
  simp_rw [yRows_eq, lmix_eq]
  rw [← integral_map (measurable_mulVec _).aemeasurable hG.aestronglyMeasurable, hlaw,
    integral_map (measurable_mulVec _).aemeasurable hG.aestronglyMeasurable]

lemma continuous_lmix : Continuous (fun x : (Fin d → Fin d → ℝ) × (ι × Fin d → ℝ) => lmix x.1 x.2) := by
  refine continuous_pi fun rc => continuous_finsetSum _ fun s _ => Continuous.mul ?_ ?_
  · exact (continuous_apply s).comp ((continuous_apply rc.2).comp continuous_fst)
  · exact (continuous_apply _).comp continuous_snd

lemma continuous_PsiG {G : (ι × Fin d → ℝ) → ℝ} (hG : Continuous G) {B : ℝ} (hB : ∀ y, |G y| ≤ B) :
    Continuous (PsiG G) := by
  unfold PsiG
  refine continuous_of_dominated (bound := fun _ => B) (fun L => ?_) (fun L => ?_) (by
      haveI : IsProbabilityMeasure (stdG (ι × Fin d)) := by unfold stdG; infer_instance
      exact integrable_const _) (Eventually.of_forall fun ζ => ?_)
  · exact (hG.comp (continuous_lmix.comp ((continuous_const (y := L)).prodMk continuous_id))).aestronglyMeasurable
  · exact Eventually.of_forall fun ζ => by rw [Real.norm_eq_abs]; exact hB _
  · exact hG.comp (continuous_lmix.comp (continuous_id.prodMk (continuous_const (y := ζ))))

lemma abs_PsiG_le {G : (ι × Fin d → ℝ) → ℝ} {B : ℝ} (hB : ∀ y, |G y| ≤ B) (L : Fin d → Fin d → ℝ) :
    |PsiG G L| ≤ B := by
  haveI : IsProbabilityMeasure (stdG (ι × Fin d)) := by unfold stdG; infer_instance
  unfold PsiG
  have := norm_integral_le_of_norm_le_const (μ := stdG (ι × Fin d)) (f := fun ζ => G (lmix L ζ)) (C := B)
    (Eventually.of_forall fun ζ => by rw [Real.norm_eq_abs]; exact hB _)
  simpa using this

lemma lmix_id (ζ : ι × Fin d → ℝ) : lmix (fun c s => if c = s then (1 : ℝ) else 0) ζ = ζ := by
  funext rc
  unfold lmix
  simp

end Cond

/-! ### Gram → identity and Cholesky → identity for iid vectors -/

section Limit

variable {d : ℕ}

/-- The limit Gram of d iid vectors, as a ℕ-indexed matrix. -/
def idG (d : ℕ) (a b : ℕ) : ℝ := if a = b ∧ a < d then 1 else 0

lemma chol_idG (k s : ℕ) : cholRec oneMat (idG d) k s = idG d k s := by
  induction k using Nat.strong_induction_on generalizing s with
  | _ k ihk =>
  induction s using Nat.strong_induction_on with
  | _ s ihs =>
  rcases lt_trichotomy s k with h | rfl | h
  · rw [cholRec_lt_same oneMat _ h rfl]
    have h0 : ∀ t : Fin s, (if oneMat (t : ℕ) = oneMat k then cholRec oneMat (idG d) s t * cholRec oneMat (idG d) k t
        else 0) = 0 := by
      intro t
      rw [if_pos rfl, ihk s h t]
      unfold idG
      rw [if_neg (by omega), zero_mul]
    rw [Finset.sum_eq_zero (fun t _ => h0 t), sub_zero]
    have e1 : idG d k s = 0 := by unfold idG; rw [if_neg (by omega)]
    rw [e1, zero_div]
  · rw [cholRec_diag]
    have h0 : ∀ t : Fin s, (if oneMat (t : ℕ) = oneMat s then cholRec oneMat (idG d) s t ^ 2 else 0) = 0 := by
      intro t
      rw [if_pos rfl, ihs t t.isLt]
      unfold idG
      rw [if_neg (by omega)]
      ring
    rw [Finset.sum_eq_zero (fun t _ => h0 t), sub_zero]
    unfold idG
    split_ifs <;> simp
  · rw [cholRec_gt oneMat _ h]
    unfold idG
    rw [if_neg (by omega)]

/-- The rows of an iid array, transposed. -/
lemma array_law (d n : ℕ) :
    (stdG (Fin d × Fin n)).map (fun (X : Fin d × Fin n → ℝ) (i : Fin n) (l : Fin d) => X (l, i))
      = Limits.weightLaw n d := by
  have h1 : (stdG (Fin d × Fin n)).map (fun (X : Fin d × Fin n → ℝ) (a : Fin n × Fin d) => X (a.2, a.1))
      = stdG (Fin n × Fin d) :=
    stdG_map_comp (g := fun a : Fin n × Fin d => (a.2, a.1)) (fun a b h => by
      simp only [Prod.mk.injEq] at h
      exact Prod.ext h.2 h.1)
  have hm1 : Measurable (fun (X : Fin d × Fin n → ℝ) (a : Fin n × Fin d) => X (a.2, a.1)) :=
    measurable_pi_iff.2 fun a => measurable_pi_apply _
  have hm2 : Measurable (fun (x : Fin n × Fin d → ℝ) (i : Fin n) (l : Fin d) => x (i, l)) :=
    measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun l => measurable_pi_apply _
  have := Measure.map_map hm2 hm1 (μ := stdG (Fin d × Fin n))
  rw [h1, stdG_nested] at this
  exact this.symm

variable {dh : ℕ}

/-- **The Gram of d iid N(0, 1) vectors of m dh coordinates tends to the identity.** -/
theorem gramX_cvp (hdh : 0 < dh) (a b : ℕ) :
    CvP (fun m : ℕ => stdG (Fin d × Fin (m * dh))) (fun m X => ip (xFam X a) (xFam X b)) (idG d a b) := by
  by_cases ha : a < d
  · by_cases hb : b < d
    · have hf : PseudoLipschitz (fun u : Fin d → ℝ => u ⟨a, ha⟩ * u ⟨b, hb⟩) _ _ :=
        PseudoLipschitz.mul' (pseudoLipschitz_coord _) (pseudoLipschitz_coord _)
      have hl := lln_rows hf
      rw [integral_coord_mul] at hl
      have ht := CvP.transport (μ' := fun n => stdG (Fin d × Fin n))
        (f := fun n (X : Fin d × Fin n → ℝ) (i : Fin n) (l : Fin d) => X (l, i))
        (fun n => measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun l => measurable_pi_apply _)
        (fun n => array_law d n) hl
      have hn : Tendsto (fun m : ℕ => m * dh) atTop atTop :=
        tendsto_atTop_mono (fun m => Nat.le_mul_of_pos_right m hdh) tendsto_id
      intro ε hε
      have h2 := (ht ε hε).comp hn
      have hlim : (if (⟨a, ha⟩ : Fin d) = ⟨b, hb⟩ then (1 : ℝ) else 0) = idG d a b := by
        unfold idG
        by_cases hab : a = b
        · subst hab
          simp [ha]
        · rw [if_neg (fun h => hab (Fin.mk.inj h)), if_neg (fun h => hab h.1)]
      rw [hlim] at h2
      refine h2.congr' (Eventually.of_forall fun m => ?_)
      simp only [Function.comp]
      congr 1
      ext X
      simp only [Set.mem_setOf_eq]
      unfold ip xFam
      simp only [dif_pos ha, dif_pos hb]
    · have e : ∀ m (X : Fin d × Fin (m * dh) → ℝ), ip (xFam X a) (xFam X b) = idG d a b := by
        intro m X
        have : xFam X b = 0 := funext fun i => by simp [xFam, hb]
        rw [this, ip_zero_right]
        unfold idG
        rw [if_neg (by rintro ⟨rfl, h⟩; exact hb h)]
      exact CvP.congr (fun m X => (e m X).symm) (CvP.const _)
  · have e : ∀ m (X : Fin d × Fin (m * dh) → ℝ), ip (xFam X a) (xFam X b) = idG d a b := by
      intro m X
      have : xFam X a = 0 := funext fun i => by simp [xFam, ha]
      rw [this, ip_zero_left]
      unfold idG
      rw [if_neg (fun h => ha h.2)]
    exact CvP.congr (fun m X => (e m X).symm) (CvP.const _)

/-- The Cholesky coefficients of d iid vectors tend to the identity. -/
theorem cholX_cvp (hdh : 0 < dh) (c s : Fin d) :
    CvP (fun m : ℕ => stdG (Fin d × Fin (m * dh))) (fun m X => cholX X c s) (if c = s then 1 else 0) := by
  have h := cholRec_cvp (mat := oneMat) (fun m (X : Fin d × Fin (m * dh) → ℝ) a b => ip (xFam X a) (xFam X b))
    (idG d) (gramX_cvp hdh) c (fun u hu _ => by
      rw [chol_idG]
      unfold idG
      rw [if_pos ⟨rfl, by omega⟩]
      exact one_ne_zero) s
  rw [chol_idG] at h
  have e : idG d c s = if c = s then 1 else 0 := by
    unfold idG
    by_cases hcs : c = s
    · subst hcs
      simp
    · rw [if_neg hcs, if_neg (fun h => hcs (Fin.ext h.1))]
  rw [e] at h
  exact h

lemma measurable_cholX {n : ℕ} (c s : Fin d) : Measurable (fun X : Fin d × Fin n → ℝ => cholX X c s) := by
  refine measurable_cholRec oneMat (Γ := fun (X : Fin d × Fin n → ℝ) a b => ip (xFam X a) (xFam X b))
    (fun a b => ?_) c s
  unfold ip xFam
  refine (Finset.measurable_sum _ fun i _ => Measurable.mul ?_ ?_).div_const _
  · split_ifs
    · exact measurable_pi_apply _
    · exact measurable_const
  · split_ifs
    · exact measurable_pi_apply _
    · exact measurable_const

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- **Fresh rows on iid vectors**: E H(Y) over the vectors and the rows tends to E H(ζ), ζ iid N(0, 1), for every
    bounded continuous H. -/
theorem cond_rows_limit (hdh : 0 < dh) (G : (ι × Fin d → ℝ) → ℝ) (hG : Continuous G) {B : ℝ} (hB0 : 0 ≤ B)
    (hB : ∀ y, |G y| ≤ B) :
    Tendsto (fun m : ℕ => ∫ X, ∫ Z, G (yRows Z X) ∂(stdG (ι × Fin (m * dh))) ∂(stdG (Fin d × Fin (m * dh))))
      atTop (𝓝 (∫ ζ, G ζ ∂(stdG (ι × Fin d)))) := by
  have hprob : ∀ m : ℕ, IsProbabilityMeasure (stdG (Fin d × Fin (m * dh))) := fun m => by
    unfold stdG; infer_instance
  have e : ∀ m : ℕ, ∀ X : Fin d × Fin (m * dh) → ℝ, ∫ Z, G (yRows Z X) ∂(stdG (ι × Fin (m * dh)))
      = PsiG G (cholX X) := fun m X => cond_rows X G hG.measurable
  simp_rw [e]
  have hlim : PsiG G (fun c s => if c = s then (1 : ℝ) else 0) = ∫ ζ, G ζ ∂(stdG (ι × Fin d)) := by
    unfold PsiG
    simp_rw [lmix_id]
  rw [← hlim]
  have hcont := continuous_PsiG hG hB
  have hcvp := CvP.comp_pi (κ := Fin d × Fin d) (X := fun cs m (X : Fin d × Fin (m * dh) → ℝ) => cholX X cs.1 cs.2)
    (a := fun cs => if cs.1 = cs.2 then (1 : ℝ) else 0) (fun cs => cholX_cvp hdh cs.1 cs.2)
    (fun v => PsiG G (fun c s => v (c, s)))
    (hcont.comp (continuous_pi fun c => continuous_pi fun s => continuous_apply (c, s))).continuousAt
  refine integral_tendsto_of_cvp (fun m : ℕ => stdG (Fin d × Fin (m * dh))) (fun m X => PsiG G (cholX X))
    (fun m => hcont.measurable.comp (measurable_pi_iff.2 fun c => measurable_pi_iff.2 fun s => measurable_cholX c s))
    hB0 (fun m X => abs_PsiG_le hB _) ?_
  exact hcvp

end Limit

end TensorEngine.Blocks
