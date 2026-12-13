/- Good prefixes from the seeds (P76 §5.3–§5.5, (5.16)–(5.21); gap G5a).

   Population side: q_* = Γ_kk − Σ_j c_*j Γ_jk (`qStar_eq_qF`), and for q_* > 0 there are δ > 0 and H such that every
   Gram function δ-close to the population one below k + 1 has invertible retained Grams, positive innovation
   variance and ‖D⁻¹‖ ≤ 2H (`exists_seed_tol`, continuity in place of Lemma 3.1's explicit constants). Finite-width
   side: a prefix whose rows satisfy the population zero-pivot relations (`relRes`), with invertible retained Grams,
   q_n > 0 and leverages < 1, is a `GoodPrefix` (`goodPrefix_of_seeds`); leverages are ≤ ½ once ‖D_n⁻¹‖ ≤ 2H, the
   average fourth moment of U is ≤ M and n ≥ N_str (`projU_le_half`, P76 Lemma 3.2). -/
import TensorEngine.Proofs.Programs.Measurable.ACStep
import TensorEngine.Proofs.Programs.Measurable.PopGS
import TensorEngine.Proofs.Programs.Measurable.SeedCont

open Finset Matrix MeasureTheory
open scoped Ring

noncomputable section

namespace TensorEngine.Programs.Measurable

open TensorEngine.Programs

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) {k : ℕ}
  (ν : Measure (Fin k → ℝ))

/-- The population coefficients of input s on the retained inputs of its class before s. -/
def relCoef (s : ℕ) : ℕ → ℝ :=
  solveMat (popGram σ φ ν) ((retained mat tr σ φ ν (cls mat tr s)).filter (· < s)) fun j => popGram σ φ ν j s

/-- The population relation residual x_s − Σ_(j retained, j < s) β_j x_j. -/
def relRes (s : ℕ) (u : Fin k → ℝ) : ℝ :=
  inp σ φ k s u - ∑ j ∈ (retained mat tr σ φ ν (cls mat tr s)).filter (· < s), relCoef mat tr σ φ ν s j * inp σ φ k j u

variable {mat tr σ φ ν}

lemma relRes_ae_zero (hL2 : ∀ a, MemLp (inp σ φ k a) 2 ν) {s : ℕ} (hs : s < k)
    (h0 : cholRec (cls mat tr) (popGram σ φ ν) s s = 0) : relRes mat tr σ φ ν s =ᵐ[ν] 0 := by
  filter_upwards [inp_ae_eq_of_pivot_zero hL2 hs h0] with u hu
  rw [relRes, Pi.zero_apply, sub_eq_zero, hu]
  rfl

lemma measurable_relRes (hφ : ∀ a, Measurable (φ a)) (s : ℕ) : Measurable (relRes mat tr σ φ ν s) :=
  (measurable_inp hφ k s).sub (Finset.measurable_sum _ fun j _ => (measurable_inp hφ k j).const_mul _)

lemma retained_subset_range (w : Fin (2 * M)) : retained mat tr σ φ ν w ⊆ range k := filter_subset _ _

/-- **q_* = Γ_kk − Σ_j c_*j Γ_jk**. -/
lemma qStar_eq_qF (hL2 : ∀ a, MemLp (inp σ φ k a) 2 ν) :
    qStar mat tr σ φ ν = qF (retained mat tr σ φ ν (cls mat tr k)) k (popGram σ φ ν) := by
  set SX := retained mat tr σ φ ν (cls mat tr k)
  rw [qStar, show (fun u => resStar mat tr σ φ ν u ^ 2) = fun u => (inp σ φ k k u - ∑ j ∈ SX,
    solveMat (popGram σ φ ν) SX (fun j => popGram σ φ ν j k) j * inp σ φ k j u) ^ 2 from rfl,
    integral_resid_sq hL2 (isUnit_det_gramMat_retained hL2 subset_rfl) k, qF]
  congr 1
  refine (sum_subset (f := fun j => solveMat (popGram σ φ ν) SX (fun j => popGram σ φ ν j k) j * popGram σ φ ν j k)
    (retained_subset_range (cls mat tr k)) fun j _ hj => ?_)
  rw [solveMat_of_not_mem hj, zero_mul]

/-- Nearby Grams preserve both retained bases and preserve any positive residual. -/
theorem exists_seed_tol (hL2 : ∀ a, MemLp (inp σ φ k a) 2 ν) :
    ∃ δ > 0, ∃ H : ℝ, 0 ≤ H ∧ ∀ Γ : ℕ → ℕ → ℝ, (∀ a < k + 1, ∀ b < k + 1, |Γ a b - popGram σ φ ν a b| < δ) →
      IsUnit (gramMat Γ (retained mat tr σ φ ν (cls mat tr k))).det ∧
      IsUnit (gramMat Γ (retained mat tr σ φ ν (oppClass mat tr k))).det ∧
      (0 < qStar mat tr σ φ ν → 0 < qF (retained mat tr σ φ ν (cls mat tr k)) k Γ) ∧
      invNormF (retained mat tr σ φ ν (oppClass mat tr k)) Γ ≤ 2 * H := by
  set SX := retained mat tr σ φ ν (cls mat tr k)
  set SU := retained mat tr σ φ ν (oppClass mat tr k)
  set Γ₀ := popGram σ φ ν
  have hk : ∀ w, retained mat tr σ φ ν w ⊆ range (k + 1) := fun w =>
    (retained_subset_range w).trans (range_subset_range.2 k.le_succ)
  have hdet : ∀ w, detF (retained mat tr σ φ ν w) Γ₀ ≠ 0 := fun w =>
    (isUnit_det_gramMat_retained hL2 subset_rfl).ne_zero
  have hdet' : ∀ w, detF (retained mat tr σ φ ν w) (gramExt (k + 1) (gramRestr (k + 1) Γ₀)) ≠ 0 := fun w => by
    rw [detF, gramMat_ext_restr _ (hk w)]
    exact hdet w
  have hrd : ∀ w, ReadsBelow (k + 1) (detF (retained mat tr σ φ ν w)) := fun w =>
    readsBelow_gramMat _ (hk w) (F := Matrix.det)
  obtain ⟨δ₁, hδ₁, h₁⟩ := exists_delta_of_continuousAt (hrd _) (continuous_detF SX).continuousAt
    (abs_pos.2 (hdet (cls mat tr k)))
  obtain ⟨δ₂, hδ₂, h₂⟩ := exists_delta_of_continuousAt (hrd _) (continuous_detF SU).continuousAt
    (abs_pos.2 (hdet (oppClass mat tr k)))
  obtain ⟨δ₃, hδ₃, h₃⟩ : ∃ δ > 0, ∀ Γ : ℕ → ℕ → ℝ,
      (∀ a < k+1, ∀ b < k+1, |Γ a b - Γ₀ a b| < δ) →
      0 < qStar mat tr σ φ ν → 0 < qF SX k Γ := by
    by_cases hq : 0 < qStar mat tr σ φ ν
    · have hq' : 0 < qF SX k Γ₀ := by rwa [← qStar_eq_qF hL2]
      obtain ⟨δ, hd, he⟩ := exists_delta_of_continuousAt (readsBelow_qF SX (retained_subset_range _))
        (continuousAt_qF SX (hdet' _) k) hq'
      refine ⟨δ, hd, fun Γ hΓ _ => ?_⟩
      linarith [he Γ hΓ, neg_abs_le (qF SX k Γ - qF SX k Γ₀)]
    exact ⟨1, one_pos, fun _ _ h => (hq h).elim⟩
  obtain ⟨δ₄, hδ₄, h₄⟩ := exists_delta_of_continuousAt (readsBelow_gramMat SU (hk _) (F := fun A =>
    ‖(toEuclideanCLM (𝕜 := ℝ) A)⁻¹ʳ‖)) (continuousAt_invNormF SU (hdet' _)) one_pos
  refine ⟨min (min δ₁ δ₂) (min δ₃ δ₄), by positivity, (invNormF SU Γ₀ + 1) / 2,
    by unfold invNormF; positivity, fun Γ hΓ => ?_⟩
  have hc : ∀ δ', min (min δ₁ δ₂) (min δ₃ δ₄) ≤ δ' → ∀ a < k + 1, ∀ b < k + 1, |Γ a b - Γ₀ a b| < δ' :=
    fun δ' hle a ha b hb => (hΓ a ha b hb).trans_le hle
  have e1 := h₁ Γ (hc δ₁ (by simp))
  have e2 := h₂ Γ (hc δ₂ (by simp))
  have e3 := h₃ Γ (hc δ₃ (by simp))
  have e4 := h₄ Γ (hc δ₄ (by simp))
  refine ⟨isUnit_iff_ne_zero.2 fun h0 => ?_, isUnit_iff_ne_zero.2 fun h0 => ?_, ?_, ?_⟩
  · rw [detF, h0, zero_sub, abs_neg] at e1
    exact lt_irrefl _ e1
  · rw [detF, h0, zero_sub, abs_neg] at e2
    exact lt_irrefl _ e2
  · exact e3
  · have := le_abs_self (invNormF SU Γ - invNormF SU Γ₀)
    unfold invNormF at this e4 ⊢
    linarith

variable (mat tr σ φ ν) in
/-- The seed Gram of M1: the empirical Γ on same-class pairs, the population Gram elsewhere. -/
def blockGram (Γ : ℕ → ℕ → ℝ) (a b : ℕ) : ℝ := if cls mat tr a = cls mat tr b then Γ a b else popGram σ φ ν a b

/-- Each retained Gram reads only same-class pairs. -/
lemma gramMat_blockGram (Γ : ℕ → ℕ → ℝ) (w : Fin (2 * M)) :
    gramMat (blockGram mat tr σ φ ν Γ) (retained mat tr σ φ ν w) = gramMat Γ (retained mat tr σ φ ν w) :=
  Matrix.ext fun a b => if_pos ((mem_retained_iff.1 a.2).2.1.trans (mem_retained_iff.1 b.2).2.1.symm)

lemma invNormF_blockGram (Γ : ℕ → ℕ → ℝ) (w : Fin (2 * M)) :
    invNormF (retained mat tr σ φ ν w) (blockGram mat tr σ φ ν Γ) = invNormF (retained mat tr σ φ ν w) Γ := by
  rw [invNormF, invNormF, gramMat_blockGram]

/-- q(Γ) reads only the pairs of k's class. -/
lemma qF_blockGram (Γ : ℕ → ℕ → ℝ) :
    qF (retained mat tr σ φ ν (cls mat tr k)) k (blockGram mat tr σ φ ν Γ)
      = qF (retained mat tr σ φ ν (cls mat tr k)) k Γ := by
  set SX := retained mat tr σ φ ν (cls mat tr k)
  have hSX : ∀ j ∈ SX, blockGram mat tr σ φ ν Γ j k = Γ j k := fun j hj => if_pos (mem_retained_iff.1 hj).2.1
  have hsol : solveMat (blockGram mat tr σ φ ν Γ) SX (fun j => blockGram mat tr σ φ ν Γ j k)
      = solveMat Γ SX fun j => Γ j k := by
    unfold solveMat
    funext j
    split_ifs
    · rw [gramMat_blockGram]
      congr 1
      exact funext fun i => hSX i i.2
    · rfl
  unfold qF
  rw [hsol, show blockGram mat tr σ φ ν Γ k k = Γ k k from if_pos rfl]
  congr 1
  refine sum_congr rfl fun j _ => ?_
  by_cases hj : j ∈ SX
  · rw [hSX j hj]
  · rw [solveMat_of_not_mem hj, zero_mul, zero_mul]

section Leverage

variable {n : ℕ} (x : ℕ → Fin n → ℝ) (S : Finset ℕ) {H Mf : ℝ}
  (hinv : invNormF S (fun a b => ip (x a) (x b)) ≤ 2 * H) (hM : (n : ℝ)⁻¹ * ∑ i, (∑ j ∈ S, x j i ^ 2) ^ 2 ≤ Mf)

include hinv in
lemma invNorm_colMat_le : ‖(toEuclideanCLM (𝕜 := ℝ) ((n : ℝ)⁻¹ • ((colMat x S)ᵀ * colMat x S)))⁻¹ʳ‖ ≤ 2 * H := by
  rw [← gramOn_eq_smul]
  exact hinv

include hM in
lemma rowMoment_colMat_le : (n : ℝ)⁻¹ * ∑ i, (∑ j, colMat x S i j ^ 2) ^ 2 ≤ Mf := by
  simp only [colMat, of_apply]
  convert hM using 4 with i
  exact sum_coe_sort S fun j => x j i ^ 2

include hinv hM

/-- **Leverages from the seeds** (P76 Lemma 3.2): ‖D_n⁻¹‖ ≤ 2H and average fourth moment of U at most M give every
    leverage ≤ J₀/√n, J₀ = 2H√M. -/
lemma projU_le (i : Fin n) : projU x S i i ≤ 2 * H * √Mf / √n :=
  leverage_le (colMat x S) (invNorm_colMat_le x S hinv) (rowMoment_colMat_le x S hM) i

/-- P76 (3.15): every leverage is ≤ ½ once n ≥ N_str. -/
lemma projU_le_half (hn : max 1 ⌈4 * (2 * H * √Mf) ^ 2⌉₊ ≤ n) (i : Fin n) : projU x S i i ≤ 1 / 2 :=
  leverage_le_half (colMat x S) (invNorm_colMat_le x S hinv) (rowMoment_colMat_le x S hM) hn i

end Leverage

/-- Leverages are nonnegative: (P_U)_ii = Σ_l (P_U)_il². -/
lemma projU_diag_nonneg {n : ℕ} {x : ℕ → Fin n → ℝ} {S : Finset ℕ} (hD : IsUnit (gramOn x S).det) (i : Fin n) :
    0 ≤ projU x S i i := by
  have h := congrFun (congrFun (projU_mul_self x S hD) i) i
  rw [← h, mul_apply]
  refine sum_nonneg fun l _ => ?_
  rw [show projU x S l i = projU x S i l from by
    rw [← transpose_apply (projU x S), projU_transpose]]
  exact mul_self_nonneg _

/-- s_n² = q(Γ_n) when the same-class inputs lie in the span of S_X with invertible Gram. -/
lemma gsNrm_sq_eq_qF {N n : ℕ} (c : ℕ → Fin N) (x : ℕ → Fin n → ℝ) {SX : Finset ℕ}
    (hSX : ∀ j ∈ SX, j < k ∧ c j = c k) (hspanX : ∀ s < k, c s = c k → ∃ α : ℕ → ℝ, x s = ∑ j ∈ SX, α j • x j)
    (hC : IsUnit (gramOn x SX).det) : gsNrm c x k ^ 2 = qF SX k fun a b => ip (x a) (x b) := by
  refine gsNrm_sq_eq c x (fun j _ hj => ?_) fun s hs hc => ?_
  · by_contra hc
    exact hj (solveMat_of_not_mem fun hm => hc (hSX j hm).2)
  · obtain ⟨α, hx⟩ := hspanX s hs hc
    rw [ip_sub_left, sum_range_solveMat (fun j hj => mem_range.2 (hSX j hj).1),
      ip_solveOn_span (v := x) hC (x k) ⟨α, hx, hx⟩, ip_comm, sub_self]

/-- **A good prefix from the seeds** (P76 (5.16)–(5.21)): rows of a row-weighted program satisfying the population
    zero-pivot relations, invertible retained Grams, q_n > 0 and leverages < 1. -/
theorem goodPrefix_of_seeds {n : ℕ} {X : GenX.InMap} {w : ℕ → ℕ → ℝ} (hW : RowWeighted mat tr σ φ X n w)
    {f : Fin n → Fin k → ℝ}
    (hrel : ∀ s < k, cholRec (cls mat tr) (popGram σ φ ν) s s = 0 → ∀ i,
      relRes mat tr σ φ ν s (GenX.resGen mat tr X k f i) = 0)
    (hC : IsUnit (gramOn (GenX.xin X (GenX.resGen mat tr X k f)) (retained mat tr σ φ ν (cls mat tr k))).det)
    (hD : IsUnit (gramOn (GenX.xin X (GenX.resGen mat tr X k f)) (retained mat tr σ φ ν (oppClass mat tr k))).det)
    (hq : 0 < qF (retained mat tr σ φ ν (cls mat tr k)) k
      fun a b => ip (GenX.xin X (GenX.resGen mat tr X k f) a) (GenX.xin X (GenX.resGen mat tr X k f) b))
    (hlev : ∀ i, projU (GenX.xin X (GenX.resGen mat tr X k f)) (retained mat tr σ φ ν (oppClass mat tr k)) i i < 1) :
    GoodPrefix mat tr X (retained mat tr σ φ ν (cls mat tr k)) (retained mat tr σ φ ν (oppClass mat tr k)) f := by
  set G := GenX.resGen mat tr X k f
  set x := GenX.xin X G
  set SX := retained mat tr σ φ ν (cls mat tr k)
  set SU := retained mat tr σ φ ν (oppClass mat tr k)
  have hzero : ∀ s < k, s ∉ retained mat tr σ φ ν (cls mat tr s) →
      x s = ∑ j ∈ (retained mat tr σ φ ν (cls mat tr s)).filter (· < s), relCoef mat tr σ φ ν s j • x j := by
    intro s hs hn
    have h0 : cholRec (cls mat tr) (popGram σ φ ν) s s = 0 := by
      by_contra h
      exact hn (mem_retained_iff.2 ⟨hs, rfl, h⟩)
    refine hW.xin_comb (fun j hj => (mem_retained_iff.1 (mem_filter.1 hj).1).2.1) fun i => ?_
    have h := hrel s hs h0 i
    rwa [relRes, sub_eq_zero] at h
  have hspanX : ∀ s < k, cls mat tr s = cls mat tr k → ∃ α : ℕ → ℝ, x s = ∑ j ∈ SX, α j • x j := by
    intro s hs hc
    by_cases hm : s ∈ SX
    · exact ⟨fun j => if j = s then 1 else 0, by simp [ite_smul, hm]⟩
    refine ⟨relCoef mat tr σ φ ν s, ?_⟩
    have h := hzero s hs (by rwa [hc])
    rw [h, hc]
    refine sum_subset (filter_subset _ _) fun j _ hj => ?_
    rw [relCoef, hc, solveMat_of_not_mem hj, zero_smul]
  have hspanU : ∀ t < k, cls mat tr t = oppClass mat tr k → t ∉ SU →
      ∃ α : ℕ → ℝ, x t = ∑ j ∈ SU with j < t, α j • x j := fun t ht hc hm =>
    ⟨relCoef mat tr σ φ ν t, by
      rw [hzero t ht (by rwa [hc]), hc]⟩
  have hSX : ∀ j ∈ SX, j < k ∧ cls mat tr j = cls mat tr k := fun j hj =>
    (mem_retained_iff.1 hj).imp_right And.left
  have hs := gsNrm_sq_eq_qF (cls mat tr) x hSX hspanX hC
  refine ⟨hspanX, hspanU, hC, hD, fun h0 => ?_, hlev⟩
  rw [h0, zero_pow two_ne_zero] at hs
  exact hq.ne' hs.symm

end TensorEngine.Programs.Measurable
