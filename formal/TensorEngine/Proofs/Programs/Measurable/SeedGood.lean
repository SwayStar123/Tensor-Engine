/- Good prefixes from the seeds (P76 §5.3–§5.5, (5.16)–(5.21); gap G5a).

   Population side: q_* = Γ_kk − Σ_j c_*j Γ_jk (`qStar_eq_qF`), and for q_* > 0 there are δ > 0 and H such that every
   Gram function δ-close to the population one below k + 1 has invertible retained Grams, positive innovation
   variance and ‖D⁻¹‖ ≤ 2H (`exists_seed_tol`, continuity in place of Lemma 3.1's explicit constants). Finite-width
   side: a prefix whose rows satisfy the population zero-pivot relations (`relRes`), with invertible retained Grams,
   q_n > 0 and leverages < 1, is a `GoodPrefix` (`goodPrefix_of_seeds`); leverages are ≤ ½ once ‖D_n⁻¹‖ ≤ 2H, the
   average fourth moment of U is ≤ M and n ≥ N_str (`projU_le_half`, P76 Lemma 3.2). -/
import TensorEngine.Proofs.Programs.Measurable.SeedCont
import TensorEngine.Proofs.Programs.Measurable.Moments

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

lemma mem_retained_iff {w : Fin (2 * M)} {j : ℕ} :
    j ∈ retained mat tr σ φ ν w ↔ j < k ∧ cls mat tr j = w ∧ cholRec (cls mat tr) (popGram σ φ ν) j j ≠ 0 := by
  simp [retained]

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

/-- **The seed tolerance** (P76 (5.17), (5.19), (5.20) by continuity): for q_* > 0, Gram functions δ-close to the
    population one below k + 1 have invertible retained Grams, q > 0 and ‖D⁻¹‖ ≤ 2H. -/
theorem exists_seed_tol (hL2 : ∀ a, MemLp (inp σ φ k a) 2 ν) (hq : 0 < qStar mat tr σ φ ν) :
    ∃ δ > 0, ∃ H : ℝ, ∀ Γ : ℕ → ℕ → ℝ, (∀ a < k + 1, ∀ b < k + 1, |Γ a b - popGram σ φ ν a b| < δ) →
      IsUnit (gramMat Γ (retained mat tr σ φ ν (cls mat tr k))).det ∧
      IsUnit (gramMat Γ (retained mat tr σ φ ν (oppClass mat tr k))).det ∧
      0 < qF (retained mat tr σ φ ν (cls mat tr k)) k Γ ∧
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
  have hq' : 0 < qF SX k Γ₀ := by rwa [← qStar_eq_qF hL2]
  obtain ⟨δ₃, hδ₃, h₃⟩ := exists_delta_of_continuousAt (readsBelow_qF SX (retained_subset_range _))
    (continuousAt_qF SX (hdet' _) k) hq'
  obtain ⟨δ₄, hδ₄, h₄⟩ := exists_delta_of_continuousAt (readsBelow_gramMat SU (hk _) (F := fun A =>
    ‖(toEuclideanCLM (𝕜 := ℝ) A)⁻¹ʳ‖)) (continuousAt_invNormF SU (hdet' _)) one_pos
  refine ⟨min (min δ₁ δ₂) (min δ₃ δ₄), by positivity, (invNormF SU Γ₀ + 1) / 2, fun Γ hΓ => ?_⟩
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
  · linarith [neg_abs_le (qF SX k Γ - qF SX k Γ₀)]
  · have := le_abs_self (invNormF SU Γ - invNormF SU Γ₀)
    unfold invNormF at this e4 ⊢
    linarith

/-- **Leverages from the seeds** (P76 Lemma 3.2): ‖D_n⁻¹‖ ≤ 2H, average fourth moment of U at most M and
    n ≥ N_str give every leverage ≤ ½. -/
lemma projU_le_half {n : ℕ} (x : ℕ → Fin n → ℝ) (S : Finset ℕ) {H Mf : ℝ}
    (hinv : invNormF S (fun a b => ip (x a) (x b)) ≤ 2 * H)
    (hM : (n : ℝ)⁻¹ * ∑ i, (∑ j ∈ S, x j i ^ 2) ^ 2 ≤ Mf) (hn : max 1 ⌈4 * (2 * H * √Mf) ^ 2⌉₊ ≤ n)
    (i : Fin n) : projU x S i i ≤ 1 / 2 := by
  refine leverage_le_half (colMat x S) (M := Mf) ?_ ?_ hn i
  · rw [← gramOn_eq_smul]
    exact hinv
  · simp only [colMat, of_apply]
    convert hM using 4 with i
    exact sum_coe_sort S fun j => x j i ^ 2

variable (hφ : ∀ a, Measurable (φ a))

/-- **A good prefix from the seeds** (P76 (5.16)–(5.21)): rows satisfying the population zero-pivot relations,
    invertible retained Grams, q_n > 0 and leverages < 1. -/
theorem goodPrefix_of_seeds {n : ℕ} {f : Fin n → Fin k → ℝ}
    (hrel : ∀ s < k, cholRec (cls mat tr) (popGram σ φ ν) s s = 0 → ∀ i,
      relRes mat tr σ φ ν s (GenX.resGen mat tr (rowX σ φ) k f i) = 0)
    (hC : IsUnit (gramOn (GenX.xin (rowX σ φ) (GenX.resGen mat tr (rowX σ φ) k f))
      (retained mat tr σ φ ν (cls mat tr k))).det)
    (hD : IsUnit (gramOn (GenX.xin (rowX σ φ) (GenX.resGen mat tr (rowX σ φ) k f))
      (retained mat tr σ φ ν (oppClass mat tr k))).det)
    (hq : 0 < qF (retained mat tr σ φ ν (cls mat tr k)) k
      fun a b => ip (GenX.xin (rowX σ φ) (GenX.resGen mat tr (rowX σ φ) k f) a)
        (GenX.xin (rowX σ φ) (GenX.resGen mat tr (rowX σ φ) k f) b))
    (hlev : ∀ i, projU (GenX.xin (rowX σ φ) (GenX.resGen mat tr (rowX σ φ) k f))
      (retained mat tr σ φ ν (oppClass mat tr k)) i i < 1) :
    GoodPrefix mat tr (rowX σ φ) (retained mat tr σ φ ν (cls mat tr k))
      (retained mat tr σ φ ν (oppClass mat tr k)) f := by
  set G := GenX.resGen mat tr (rowX σ φ) k f
  set x := GenX.xin (rowX σ φ) G
  set SX := retained mat tr σ φ ν (cls mat tr k)
  set SU := retained mat tr σ φ ν (oppClass mat tr k)
  have hzero : ∀ s < k, s ∉ retained mat tr σ φ ν (cls mat tr s) →
      x s = ∑ j ∈ (retained mat tr σ φ ν (cls mat tr s)).filter (· < s), relCoef mat tr σ φ ν s j • x j := by
    intro s hs hn
    have h0 : cholRec (cls mat tr) (popGram σ φ ν) s s = 0 := by
      by_contra h
      exact hn (mem_retained_iff.2 ⟨hs, rfl, h⟩)
    funext i
    have h := hrel s hs h0 i
    rw [relRes, sub_eq_zero] at h
    simpa only [x, xin_rowX, Finset.sum_apply, Pi.smul_apply, smul_eq_mul] using h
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
  have hSX : ∀ j ∈ SX, j < k ∧ cls mat tr j = cls mat tr k := fun j hj => (mem_retained_iff.1 hj).imp_right And.left
  have hSU : ∀ t ∈ SU, t < k ∧ cls mat tr t = oppClass mat tr k := fun t ht =>
    (mem_retained_iff.1 ht).imp_right And.left
  obtain ⟨hcf, horth, -, -⟩ := regression_hyps_of_basis_event (cls mat tr) x (fun _ => 0)
    (V := fun j => ∑ s ∈ range (j + 1), gsL (cls mat tr) x j s • (0 : Fin n → ℝ)) (fun _ _ => rfl) hSX hSU hspanX
    hspanU hC hD
  have hs := gsNrm_sq_eq (cls mat tr) x hcf horth
  refine ⟨hspanX, hspanU, hC, hD, fun h0 => ?_, hlev⟩
  rw [h0, zero_pow two_ne_zero] at hs
  refine hq.ne' (Eq.trans ?_ hs.symm)
  rfl

end TensorEngine.Programs.Measurable
