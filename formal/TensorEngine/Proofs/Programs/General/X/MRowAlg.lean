/- NETSOR⊤+ (programs with scalar moments), part (II), finite-n algebra: the resampled program is the row map
   applied to the rows of the driving array with the empirical parameters (`resGenM_eq_rowmap`), and the stored
   moments are the empirical moments of the row map's G-vars (`rowInvM_all`): every width n, every array E, no
   nondegeneracy. (Copy of `General/RowAlg.lean` with the moment invariant added.) -/
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.General.X.Answers
import TensorEngine.Proofs.Programs.General.X.MMom
import TensorEngine.Proofs.Programs.General.X.MRowBasic
import TensorEngine.Proofs.Programs.Kernel

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs.GenX

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)
  (ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) {n : ℕ}

lemma usedLater_of {K s j : ℕ} (hsj : s < j) (hj : j < K) (hm : mat j = mat s) : usedLater mat K s :=
  ⟨j, Finset.mem_Ioo.2 ⟨hsj, hj⟩, hm⟩

lemma nrm_eq_chol {k : ℕ} (G : Fin n → Fin k → ℝ) (s : ℕ) :
    gsNrm (cls mat tr) (xin (xM σ φ ψ) G) s = cholRec (cls mat tr) (empGram (xM σ φ ψ) G) s s :=
  (gs_chol (cls mat tr) (xin (xM σ φ ψ) G) s).2

/-- The invariant at stage k: the resampled program is the row map's G-var coordinates; the row map's
    direction coordinates are the Gram-Schmidt directions (for uses whose matrix is used again before K); the
    answers are the row map's answer coordinates (when the residual is nonzero); and the stored parameters are
    the current empirical Cholesky / Gram-Schmidt quantities. -/
def RowInv (K k : ℕ) (E : Fin n → Fin k → ℝ) : Prop :=
  resGen mat tr (xM σ φ ψ) k E = (fun i => zG mat tr σ φ k (thetaHatG mat tr σ φ ψ K k E) (E i)) ∧
  (∀ t < k, usedLater mat K t → ∀ i, sg (stG mat tr σ φ k (thetaHatG mat tr σ φ ψ K k E) (E i)) 1 t
      = gsDir (cls mat tr) (xin (xM σ φ ψ) (fun i => zG mat tr σ φ k (thetaHatG mat tr σ φ ψ K k E) (E i))) t i) ∧
  (∀ t < k, ∀ i, colOf (ansS mat tr (xM σ φ ψ) k E) t i
      = if gsNrm (cls mat tr) (xin (xM σ φ ψ) (fun i => zG mat tr σ φ k (thetaHatG mat tr σ φ ψ K k E) (E i))) t = 0
        then 0
        else aRow mat tr (thetaHatG mat tr σ φ ψ K k E) (stG mat tr σ φ k (thetaHatG mat tr σ φ ψ K k E) (E i))
          (eg (E i)) t) ∧
  (∀ s < k, pg (thetaHatG mat tr σ φ ψ K k E) 0 s s
      = cholRec (cls mat tr) (empGram (xM σ φ ψ) (fun i => zG mat tr σ φ k (thetaHatG mat tr σ φ ψ K k E) (E i))) s s) ∧
  (∀ s < k, pg (thetaHatG mat tr σ φ ψ K k E) 3 s s = if usedLater mat K s then
      (cholRec (cls mat tr) (empGram (xM σ φ ψ) (fun i => zG mat tr σ φ k (thetaHatG mat tr σ φ ψ K k E) (E i))) s s)⁻¹
      else 0) ∧
  (∀ s < k, ∀ t < s, pg (thetaHatG mat tr σ φ ψ K k E) 2 s t = if cls mat tr t = oppClass mat tr s then
      (∑ j, aRow mat tr (thetaHatG mat tr σ φ ψ K k E) (stG mat tr σ φ k (thetaHatG mat tr σ φ ψ K k E) (E j))
          (eg (E j)) t * xin (xM σ φ ψ) (fun i => zG mat tr σ φ k (thetaHatG mat tr σ φ ψ K k E) (E i)) s j) / n
        - ∑ u : Fin s, if cls mat tr u = cls mat tr s then
            cholRec (cls mat tr) (empGram (xM σ φ ψ) (fun i => zG mat tr σ φ k (thetaHatG mat tr σ φ ψ K k E) (E i))) s u
              * ((∑ j, aRow mat tr (thetaHatG mat tr σ φ ψ K k E)
                    (stG mat tr σ φ k (thetaHatG mat tr σ φ ψ K k E) (E j)) (eg (E j)) t
                  * gsDir (cls mat tr) (xin (xM σ φ ψ) (fun i => zG mat tr σ φ k (thetaHatG mat tr σ φ ψ K k E) (E i)))
                      u j) / n)
          else 0
      else 0) ∧
  (∀ b < k, pg (thetaHatG mat tr σ φ ψ K k E) 4 b b
      = momF ψ (fun i => zG mat tr σ φ k (thetaHatG mat tr σ φ ψ K k E) (E i)) b)

lemma rowInv_zero (K : ℕ) (E : Fin n → Fin 0 → ℝ) : RowInv mat tr σ φ ψ K 0 E := by
  refine ⟨?_, fun t ht => absurd ht (Nat.not_lt_zero t), fun t ht => absurd ht (Nat.not_lt_zero t),
    fun s hs => absurd hs (Nat.not_lt_zero s), fun s hs => absurd hs (Nat.not_lt_zero s),
    fun s hs => absurd hs (Nat.not_lt_zero s), fun s hs => absurd hs (Nat.not_lt_zero s)⟩
  funext i j
  exact j.elim0

set_option maxHeartbeats 4000000 in
theorem rowInv_succ {K k : ℕ} (hk : k < K) (E : Fin n → Fin (k + 1) → ℝ)
    (ih : RowInv mat tr σ φ ψ K k (fun i => Fin.init (E i))) : RowInv mat tr σ φ ψ K (k + 1) E := by
  obtain ⟨h1, h2, h3, h4, h5, h6, h7⟩ := ih
  set E' : Fin n → Fin k → ℝ := fun i => Fin.init (E i) with hE'
  set θ := thetaHatG mat tr σ φ ψ K k E' with hθ
  set r := newRowHat mat tr σ φ ψ K k θ E with hr
  have hθ' : thetaHatG mat tr σ φ ψ K (k + 1) E = growP θ r := rfl
  set S : Fin n → Fin k → Fin 2 → ℝ := fun i => stG mat tr σ φ k θ (E' i) with hS
  set G : Fin n → Fin k → ℝ := fun i => zG mat tr σ φ k θ (E' i) with hG
  set x := xin (xM σ φ ψ) G with hx
  set D := gsDir (cls mat tr) x with hD
  set Nr := gsNrm (cls mat tr) x with hNr
  set L := cholRec (cls mat tr) (empGram (xM σ φ ψ) G) with hL
  set θ' := growP θ r with hθ'def
  set ek : Fin n → ℝ := fun i => E i (Fin.last k) with hek
  -- the row state after the step
  have hS' : ∀ i, stG mat tr σ φ (k + 1) θ' (E i) = Fin.snoc (α := fun _ => Fin 2 → ℝ) (S i)
      ![newG mat tr θ' (S i) (eg (E i)), newD mat tr σ φ θ' (S i)] := by
    intro i
    show Fin.snoc (α := fun _ => Fin 2 → ℝ) (stG mat tr σ φ k (restP θ') (Fin.init (E i))) _ = _
    rw [hθ'def, restP_growP]
  set S' : Fin n → Fin (k + 1) → Fin 2 → ℝ := fun i => stG mat tr σ φ (k + 1) θ' (E i) with hS'def
  set G' : Fin n → Fin (k + 1) → ℝ := fun i => zG mat tr σ φ (k + 1) θ' (E i) with hG'def
  have hG'snoc : G' = fun i => Fin.snoc (α := fun _ => ℝ) (G i) (newG mat tr θ' (S i) (eg (E i))) := by
    funext i c
    refine Fin.lastCases ?_ (fun c' => ?_) c
    · simp only [hG'def, zG, hS' i, Fin.snoc_last]
      rfl
    · simp only [hG'def, zG, hS' i, Fin.snoc_castSucc]
      rfl
  have hx' : ∀ a ≤ k, xin (xM σ φ ψ) G' a = x a := by
    intro a ha
    rw [hG'snoc]
    exact xin_snoc (xM σ φ ψ) G _ ha
  have hgs : ∀ t ≤ k, gsDir (cls mat tr) (xin (xM σ φ ψ) G') t = D t ∧ gsRes (cls mat tr) (xin (xM σ φ ψ) G') t
      = gsRes (cls mat tr) x t ∧ gsNrm (cls mat tr) (xin (xM σ φ ψ) G') t = Nr t ∧
      ∀ s, gsCoef (cls mat tr) (xin (xM σ φ ψ) G') t s = gsCoef (cls mat tr) x t s :=
    fun t ht => gs_congr (cls mat tr) (x := xin (xM σ φ ψ) G') (x' := x) t fun a ha => hx' a (ha.trans ht)
  have hL' : ∀ s ≤ k, ∀ t, cholRec (cls mat tr) (empGram (xM σ φ ψ) G') s t = L s t := by
    intro s hs t
    refine cholRec_congr (cls mat tr) s (fun c d hc hd => ?_) t
    show ip (xin (xM σ φ ψ) G' c) (xin (xM σ φ ψ) G' d) = ip (x c) (x d)
    rw [hx' c (hc.trans hs), hx' d (hd.trans hs)]
  -- parameters
  have hpo : ∀ q {s t : ℕ}, s < k → t < k → pg θ' q s t = pg θ q s t := fun q s t hs ht =>
    pg_growP_old θ r q hs ht
  have hGM : empGramM σ φ θ G = empGram (xM σ φ ψ) G := empGramM_eq σ φ ψ θ G h7
  have hinM : ∀ i, inpM σ φ θ k k (G i) = x k i := fun i => inpM_eq_xin σ φ ψ θ G h7 k i
  have hr0 : ∀ t (ht : t < k + 1), pg θ' 0 k t = L k t := by
    intro t ht
    rw [pg_growP_new θ r 0 ht]
    show cholRec (cls mat tr) (empGramM σ φ θ G) k t = _
    rw [hGM]
  have hr1 : ∀ t (ht : t < k + 1), pg θ' 1 k t = if cls mat tr t = oppClass mat tr k then
      (∑ i, sg (S i) 1 t * ek i) / n else 0 := fun t ht => pg_growP_new θ r 1 ht
  have hr2 : ∀ t (ht : t < k + 1), pg θ' 2 k t = if cls mat tr t = oppClass mat tr k then
      (∑ i, aRow mat tr θ (S i) (eg (E' i)) t * x k i) / n
        - ∑ u : Fin k, if cls mat tr u = cls mat tr k then
            L k u * ((∑ i, aRow mat tr θ (S i) (eg (E' i)) t * sg (S i) 1 u) / n) else 0
      else 0 := by
    intro t ht
    rw [pg_growP_new θ r 2 ht]
    show (if cls mat tr t = oppClass mat tr k then
      (∑ i, aRow mat tr θ (S i) (eg (E' i)) t * inpM σ φ θ k k (G i)) / n
        - ∑ u : Fin k, if cls mat tr u = cls mat tr k then
            cholRec (cls mat tr) (empGramM σ φ θ G) k u
              * ((∑ i, aRow mat tr θ (S i) (eg (E' i)) t * sg (S i) 1 u) / n) else 0
      else 0) = _
    simp_rw [hinM, hGM]
    rfl
  have hr3 : pg θ' 3 k k = if usedLater mat K k then (L k k)⁻¹ else 0 := by
    rw [pg_growP_new θ r 3 (Nat.lt_succ_self k)]
    show (if k = k ∧ usedLater mat K k then (cholRec (cls mat tr) (empGramM σ φ θ G) k k)⁻¹ else 0) = _
    simp only [true_and, hGM]
    try rfl
  have hm' : ∀ b < k, pg θ' 4 b b = momF ψ G b := fun b hb => (hpo 4 hb hb).trans (h7 b hb)
  have hinD : ∀ i, inpM σ φ θ' k k (fun s => S i s 0) = x k i := fun i => inpM_eq_xin σ φ ψ θ' G hm' k i
  -- facts on classes
  have hmat_cls : ∀ {s t : ℕ}, cls mat tr s = cls mat tr t → mat s = mat t := fun h => ((cls_eq_iff mat tr).1 h).1
  have hmat_opp : ∀ {s t : ℕ}, cls mat tr t = oppClass mat tr s → mat t = mat s :=
    fun h => ((cls_eq_opp_iff mat tr).1 h).1
  have hNL : ∀ s, Nr s = L s s := fun s => nrm_eq_chol mat tr σ φ ψ G s
  have hDzero : ∀ {t : ℕ}, Nr t = 0 → ∀ i, D t i = 0 := fun h i => gsDir_zero_of_nrm (cls mat tr) x h i
  -- the answers before the step, and the directions of the earlier uses
  have hA : ansS mat tr (xM σ φ ψ) (k + 1) E = fun i => Fin.snoc (α := fun _ => ℝ) (ansS mat tr (xM σ φ ψ) k E' i)
      (ansStepS mat tr (xM σ φ ψ) G ek i) := by
    show (fun i => Fin.snoc (α := fun _ => ℝ) (ansS mat tr (xM σ φ ψ) k E' i)
      (ansStepS mat tr (xM σ φ ψ) (Fprog mat tr (xM σ φ ψ) k (ansS mat tr (xM σ φ ψ) k E')) ek i)) = _
    have : Fprog mat tr (xM σ φ ψ) k (ansS mat tr (xM σ φ ψ) k E') = G := h1
    rw [this]
  have hcolA : ∀ t < k, colOf (ansS mat tr (xM σ φ ψ) (k + 1) E) t = colOf (ansS mat tr (xM σ φ ψ) k E') t := by
    intro t ht
    rw [hA]
    exact colOf_snoc_lt _ _ ht
  have hcolAk : colOf (ansS mat tr (xM σ φ ψ) (k + 1) E) k = ansStepS mat tr (xM σ φ ψ) G ek := by
    rw [hA]
    exact colOf_snoc_last _ _
  -- answers of earlier uses in row form
  have haR : ∀ t < k, Nr t ≠ 0 → ∀ j, colOf (ansS mat tr (xM σ φ ψ) (k + 1) E) t j = aRow mat tr θ (S j) (eg (E' j)) t := by
    intro t ht hN j
    rw [hcolA t ht, h3 t ht j, if_neg hN]
  -- the row answer of earlier uses does not change
  have haR_old : ∀ t < k, ∀ j, aRow mat tr θ' (S' j) (eg (E j)) t = aRow mat tr θ (S j) (eg (E' j)) t := by
    intro t ht j
    refine aRow_congr mat tr (fun u hu => hpo 1 ht (hu.trans ht)) (fun u hu => ?_) ?_
    · show sg (stG mat tr σ φ (k + 1) θ' (E j)) 1 u = _
      rw [hS' j, sg_snoc_lt _ _ _ (hu.trans ht)]
    · exact (eg_init (E j) ht).symm
  have haR_k : ∀ j, aRow mat tr θ' (S' j) (eg (E j)) k = aRow mat tr θ' (S j) (eg (E j)) k := by
    intro j
    refine aRow_congr mat tr (fun u _ => rfl) (fun u hu => ?_) rfl
    show sg (stG mat tr σ φ (k + 1) θ' (E j)) 1 u = _
    rw [hS' j, sg_snoc_lt _ _ _ hu]
  -- the direction coordinates of the uses that matter are the Gram-Schmidt directions
  have hdir : ∀ t < k, usedLater mat K t → ∀ i, sg (S i) 1 t = D t i := h2
  -- the new answer
  have hansk : Nr k ≠ 0 → ∀ i, ansStepS mat tr (xM σ φ ψ) G ek i = aRow mat tr θ' (S i) (eg (E i)) k := by
    intro hN i
    unfold ansStepS
    rw [if_neg hN, projOut_apply]
    unfold aRow
    rw [eg_last]
    congr 1
    refine sum_congr rfl fun t _ => ?_
    by_cases hc : cls mat tr t = oppClass mat tr k
    · rw [if_pos hc, if_pos hc, hr1 t (t.isLt.trans (Nat.lt_succ_self k)), if_pos hc,
        hdir t t.isLt (usedLater_of mat t.isLt hk (hmat_opp hc).symm) i]
      congr 2
      refine sum_congr rfl fun j _ => ?_
      rw [hdir t t.isLt (usedLater_of mat t.isLt hk (hmat_opp hc).symm) j]
    · rw [if_neg hc, if_neg hc]
  -- the correction terms: (1/n) Σ_j a_t,j res_s,j · dir_t,i, with the stored form
  have hcorr : ∀ s ≤ k, ∀ t < s, cls mat tr t = oppClass mat tr s → ∀ i,
      (∑ j, colOf (ansS mat tr (xM σ φ ψ) (k + 1) E) t j * gsRes (cls mat tr) x s j) / n * D t i
        = ((∑ j, aRow mat tr θ (S j) (eg (E' j)) t * x s j) / n
            - ∑ u : Fin s, if cls mat tr u = cls mat tr s then
                L s u * ((∑ j, aRow mat tr θ (S j) (eg (E' j)) t * D u j) / n) else 0) * D t i := by
    intro s hs t hts hc i
    by_cases hNt : Nr t = 0
    · rw [hDzero hNt i, mul_zero, mul_zero]
    · have hts' : t < k := lt_of_lt_of_le hts hs
      have : ∀ j, colOf (ansS mat tr (xM σ φ ψ) (k + 1) E) t j = aRow mat tr θ (S j) (eg (E' j)) t :=
        haR t hts' hNt
      simp_rw [this]
      rw [avg_res (cls mat tr) x s]
      rfl
  -- G-var: the term of an earlier use s of the same class
  have hterm : ∀ s : Fin k, ∀ i, L k s * (colOf (ansS mat tr (xM σ φ ψ) (k + 1) E) s i
      + ∑ t : Fin s, if cls mat tr t = oppClass mat tr s then
          (∑ j, colOf (ansS mat tr (xM σ φ ψ) (k + 1) E) t j * D s j) / n * D t i else 0)
      = if cls mat tr s = cls mat tr k then pg θ' 0 k s * gamRow mat tr θ' (S i) (eg (E i)) s else 0 := by
    intro s i
    by_cases hcs : cls mat tr s = cls mat tr k
    · rw [if_pos hcs, hr0 s (s.isLt.trans (Nat.lt_succ_self k))]
      have hgr : gamRow mat tr θ' (S i) (eg (E i)) s = gamRow mat tr θ (S i) (eg (E' i)) s :=
        gamRow_congr mat tr (fun t ht q => hpo q s.isLt (lt_of_le_of_lt ht s.isLt)) (fun t _ => rfl)
          (eg_init (E i) s.isLt).symm
      rw [hgr]
      by_cases hNs : Nr s = 0
      · have hz : cholRec (cls mat tr) (empGram (xM σ φ ψ) G) s s = 0 := by
          rw [← nrm_eq_chol]
          exact hNs
        have h0 : L k s = 0 := by
          show cholRec (cls mat tr) (empGram (xM σ φ ψ) G) k s = 0
          rw [cholRec_lt_same (cls mat tr) _ s.isLt hcs, hz, div_zero]
        rw [h0, zero_mul, zero_mul]
      · have hU : usedLater mat K s := usedLater_of mat s.isLt hk (hmat_cls hcs).symm
        have hLs : L s s ≠ 0 := by rw [← hNL s]; exact hNs
        unfold gamRow
        rw [h4 s s.isLt, h5 s s.isLt, if_pos hU, haR s s.isLt hNs i]
        congr 1
        rw [mul_add, ← mul_assoc, inv_mul_cancel₀ hLs, one_mul]
        congr 1
        rw [mul_sum]
        refine sum_congr rfl fun t _ => ?_
        by_cases hc : cls mat tr t = oppClass mat tr s
        · rw [if_pos hc, if_pos hc, h6 s s.isLt t t.isLt, if_pos hc,
            hdir t (t.isLt.trans s.isLt) (usedLater_of mat (t.isLt.trans s.isLt) hk
              ((hmat_opp hc).trans (hmat_cls hcs)).symm) i]
          have hDs : ∀ j, D s j = (L s s)⁻¹ * gsRes (cls mat tr) x s j := fun j =>
            gsDir_apply_eq (cls mat tr) x s j
          have e1 : (∑ j, colOf (ansS mat tr (xM σ φ ψ) (k + 1) E) t j * D s j) / n
              = (L s s)⁻¹ * ((∑ j, colOf (ansS mat tr (xM σ φ ψ) (k + 1) E) t j * gsRes (cls mat tr) x s j) / n) := by
            simp_rw [hDs]
            rw [mul_div_assoc', mul_sum]
            congr 1
            exact sum_congr rfl fun j _ => by ring
          rw [e1, mul_assoc, hcorr s s.isLt.le t t.isLt hc i]
        · rw [if_neg hc, if_neg hc, mul_zero]
    · rw [if_neg hcs, hL, cholRec_lt_ne (cls mat tr) _ s.isLt hcs, zero_mul]
  -- G-var: the term of the new use
  have hlast : ∀ i, L k k * (colOf (ansS mat tr (xM σ φ ψ) (k + 1) E) k i
      + ∑ t : Fin k, if cls mat tr t = oppClass mat tr k then
          (∑ j, colOf (ansS mat tr (xM σ φ ψ) (k + 1) E) t j * D k j) / n * D t i else 0)
      = pg θ' 0 k k * aRow mat tr θ' (S i) (eg (E i)) k
        + ∑ t : Fin k, if cls mat tr t = oppClass mat tr k then pg θ' 2 k t * sg (S i) 1 t else 0 := by
    intro i
    rw [hr0 k (Nat.lt_succ_self k), mul_add]
    congr 1
    · rw [hcolAk]
      by_cases hNk : Nr k = 0
      · rw [← hNL k, hNk, zero_mul, zero_mul]
      · rw [hansk hNk i]
    · rw [mul_sum]
      refine sum_congr rfl fun t _ => ?_
      by_cases hc : cls mat tr t = oppClass mat tr k
      · rw [if_pos hc, if_pos hc, hr2 t (t.isLt.trans (Nat.lt_succ_self k)), if_pos hc]
        have hUt : usedLater mat K t := usedLater_of mat t.isLt hk (hmat_opp hc).symm
        have e1 : L k k * ((∑ j, colOf (ansS mat tr (xM σ φ ψ) (k + 1) E) t j * D k j) / n * D t i)
            = (∑ j, colOf (ansS mat tr (xM σ φ ψ) (k + 1) E) t j * gsRes (cls mat tr) x k j) / n * D t i := by
          have hres : ∀ j, gsRes (cls mat tr) x k j = L k k * D k j := fun j =>
            gsRes_eq_mul (cls mat tr) x k j
          simp_rw [hres, mul_left_comm _ (L k k), ← mul_sum]
          ring
        have hsum : (∑ u : Fin k, if cls mat tr u = cls mat tr k then
              L k u * ((∑ j, aRow mat tr θ (S j) (eg (E' j)) t * D u j) / n) else 0)
            = ∑ u : Fin k, if cls mat tr u = cls mat tr k then
              L k u * ((∑ j, aRow mat tr θ (S j) (eg (E' j)) t * sg (S j) 1 u) / n) else 0 := by
          refine sum_congr rfl fun u _ => ?_
          by_cases hu : cls mat tr u = cls mat tr k
          · rw [if_pos hu, if_pos hu]
            congr 2
            refine sum_congr rfl fun j _ => ?_
            rw [hdir u u.isLt (usedLater_of mat u.isLt hk (hmat_cls hu).symm) j]
          · rw [if_neg hu, if_neg hu]
        rw [e1, hcorr k le_rfl t t.isLt hc i, hdir t t.isLt hUt i, hsum]
      · rw [if_neg hc, if_neg hc, mul_zero]
  -- the new G-var
  have hnew : ∀ i, newCoord mat tr (xM σ φ ψ) G (colOf (ansS mat tr (xM σ φ ψ) (k + 1) E)) i
      = newG mat tr θ' (S i) (eg (E i)) := by
    intro i
    rw [newCoord_apply, Fin.sum_univ_castSucc]
    unfold newG
    simp only [Fin.coe_castSucc, Fin.val_last]
    rw [add_assoc]
    congr 1
    · exact sum_congr rfl fun s _ => hterm s i
    · exact hlast i
  -- assemble
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · -- the G-vars
    show Fprog mat tr (xM σ φ ψ) (k + 1) (ansS mat tr (xM σ φ ψ) (k + 1) E) = G'
    have hinit : (fun i' => Fin.init (ansS mat tr (xM σ φ ψ) (k + 1) E i')) = ansS mat tr (xM σ φ ψ) k E' := by
      rw [hA]
      funext i'
      exact Fin.init_snoc _ _
    show (fun i => Fin.snoc (α := fun _ => ℝ)
      (Fprog mat tr (xM σ φ ψ) k (fun i' => Fin.init (ansS mat tr (xM σ φ ψ) (k + 1) E i')) i)
      (newCoord mat tr (xM σ φ ψ) (Fprog mat tr (xM σ φ ψ) k (fun i' => Fin.init (ansS mat tr (xM σ φ ψ) (k + 1) E i')))
        (colOf (ansS mat tr (xM σ φ ψ) (k + 1) E)) i)) = G'
    rw [hinit]
    have : Fprog mat tr (xM σ φ ψ) k (ansS mat tr (xM σ φ ψ) k E') = G := h1
    rw [this, hG'snoc]
    funext i
    rw [hnew i]
  · -- directions
    intro t ht hU i
    show sg (S' i) 1 t = gsDir (cls mat tr) (xin (xM σ φ ψ) G') t i
    rw [(hgs t (Nat.lt_succ_iff.1 ht)).1]
    show sg (stG mat tr σ φ (k + 1) θ' (E i)) 1 t = D t i
    rw [hS' i]
    rcases Nat.lt_succ_iff_lt_or_eq.1 ht with ht' | rfl
    · rw [sg_snoc_lt _ _ _ ht']
      exact hdir t ht' hU i
    · rw [sg_snoc_last]
      show newD mat tr σ φ θ' (S i) = D t i
      unfold newD
      show _ = gsDir (cls mat tr) x t i
      rw [hinD i, hr3, if_pos hU, gsDir_apply_eq (cls mat tr) x t i, gsRes_apply_eq (cls mat tr) x t i]
      congr 2
      refine sum_congr rfl fun u _ => ?_
      by_cases hu : cls mat tr u = cls mat tr t
      · rw [if_pos hu, if_pos hu, hr0 u (u.isLt.trans (Nat.lt_succ_self t)),
          hdir u u.isLt (usedLater_of mat u.isLt hk (hmat_cls hu).symm) i]
        rfl
      · rw [if_neg hu, if_neg hu]
  · -- answers
    intro t ht i
    show colOf (ansS mat tr (xM σ φ ψ) (k + 1) E) t i = if gsNrm (cls mat tr) (xin (xM σ φ ψ) G') t = 0 then 0
      else aRow mat tr θ' (S' i) (eg (E i)) t
    rw [(hgs t (Nat.lt_succ_iff.1 ht)).2.2.1]
    rcases Nat.lt_succ_iff_lt_or_eq.1 ht with ht' | rfl
    · rw [hcolA t ht', h3 t ht' i, haR_old t ht' i]
    · rw [hcolAk, haR_k i]
      by_cases hNk : Nr t = 0
      · rw [if_pos hNk]
        unfold ansStepS
        rw [if_pos hNk]
        rfl
      · rw [if_neg hNk, hansk hNk i]
  · -- pivots
    intro s hs
    show pg θ' 0 s s = cholRec (cls mat tr) (empGram (xM σ φ ψ) G') s s
    rw [hL' s (Nat.lt_succ_iff.1 hs)]
    rcases Nat.lt_succ_iff_lt_or_eq.1 hs with hs' | rfl
    · rw [hpo 0 hs' hs', h4 s hs']
    · exact hr0 s (Nat.lt_succ_self s)
  · -- inverse pivots
    intro s hs
    show pg θ' 3 s s = if usedLater mat K s then (cholRec (cls mat tr) (empGram (xM σ φ ψ) G') s s)⁻¹ else 0
    rw [hL' s (Nat.lt_succ_iff.1 hs)]
    rcases Nat.lt_succ_iff_lt_or_eq.1 hs with hs' | rfl
    · rw [hpo 3 hs' hs', h5 s hs']
    · exact hr3
  · -- correction coefficients
    intro s hs t hts
    show pg θ' 2 s t = if cls mat tr t = oppClass mat tr s then
      (∑ j, aRow mat tr θ' (S' j) (eg (E j)) t * xin (xM σ φ ψ) G' s j) / n
        - ∑ u : Fin s, if cls mat tr u = cls mat tr s then
            cholRec (cls mat tr) (empGram (xM σ φ ψ) G') s u
              * ((∑ j, aRow mat tr θ' (S' j) (eg (E j)) t * gsDir (cls mat tr) (xin (xM σ φ ψ) G') u j) / n)
          else 0
      else 0
    have hsk : s ≤ k := Nat.lt_succ_iff.1 hs
    have htk : t < k := lt_of_lt_of_le hts hsk
    simp_rw [haR_old t htk, hx' s hsk, hL' s hsk]
    have hD' : ∀ u : Fin s, gsDir (cls mat tr) (xin (xM σ φ ψ) G') u = D u := fun u =>
      (hgs u (u.isLt.le.trans hsk)).1
    simp_rw [hD']
    rcases Nat.lt_succ_iff_lt_or_eq.1 hs with hs' | rfl
    · rw [hpo 2 hs' htk, h6 s hs' t hts]
    · rw [hr2 t (htk.trans (Nat.lt_succ_self s))]
      by_cases hc : cls mat tr t = oppClass mat tr s
      · rw [if_pos hc, if_pos hc]
        congr 1
        refine sum_congr rfl fun u _ => ?_
        by_cases hu : cls mat tr u = cls mat tr s
        · rw [if_pos hu, if_pos hu]
          congr 2
          refine sum_congr rfl fun j _ => ?_
          rw [hdir u u.isLt (usedLater_of mat u.isLt hk (hmat_cls hu).symm) j]
        · rw [if_neg hu, if_neg hu]
      · rw [if_neg hc, if_neg hc]
  · -- moments
    intro b hb
    show pg θ' 4 b b = momF ψ G' b
    rw [hG'snoc, momF_snoc ψ G _ b (Nat.lt_succ_iff.1 hb)]
    rcases Nat.lt_succ_iff_lt_or_eq.1 hb with hb' | rfl
    · rw [hpo 4 hb' hb', h7 b hb']
    · rw [pg_growP_new θ r 4 (Nat.lt_succ_self b)]
      show (if b = b then (∑ i, ψ b (fun c : Fin b => pg θ 4 c c) (G i)) / n else 0) = _
      rw [if_pos rfl, momF_eq, dif_pos le_rfl]
      congr 1
      refine sum_congr rfl fun i _ => ?_
      congr 1
      funext c
      exact h7 c c.isLt

/-- **The resampled program is the row map with the empirical parameters, and the stored moments are the
    empirical moments**, up to the horizon K, at every n. -/
theorem rowInv_all {K : ℕ} : ∀ k, k ≤ K → ∀ E : Fin n → Fin k → ℝ, RowInv mat tr σ φ ψ K k E
  | 0, _, E => rowInv_zero mat tr σ φ ψ K E
  | k + 1, hk, E => rowInv_succ mat tr σ φ ψ (Nat.lt_of_succ_le hk) E (rowInv_all k (Nat.le_of_succ_le hk) _)

theorem resGenM_eq_rowmap (K : ℕ) (E : Fin n → Fin K → ℝ) (i : Fin n) :
    resGen mat tr (xM σ φ ψ) K E i = zG mat tr σ φ K (thetaHatG mat tr σ φ ψ K K E) (E i) := by
  have := (rowInv_all mat tr σ φ ψ (n := n) (K := K) K le_rfl E).1
  rw [this]

/-- The stored moments are the empirical moments of the resampled program. -/
theorem momF_resGenM (K : ℕ) (E : Fin n → Fin K → ℝ) {b : ℕ} (hb : b < K) :
    momF ψ (resGen mat tr (xM σ φ ψ) K E) b = pg (thetaHatG mat tr σ φ ψ K K E) 4 b b := by
  have h := rowInv_all mat tr σ φ ψ (n := n) (K := K) K le_rfl E
  rw [h.1, h.2.2.2.2.2.2 b hb]

/-- The moment of the last stage (b = K, using all K G-vars) is a row average of the row map. -/
theorem momF_top_resGenM (K : ℕ) (E : Fin n → Fin K → ℝ) :
    momF ψ (resGen mat tr (xM σ φ ψ) K E) K
      = (∑ i, ψ K (fun c : Fin K => pg (thetaHatG mat tr σ φ ψ K K E) 4 c c)
          (zG mat tr σ φ K (thetaHatG mat tr σ φ ψ K K E) (E i))) / n := by
  have h := rowInv_all mat tr σ φ ψ (n := n) (K := K) K le_rfl E
  rw [h.1, momF_eq, dif_pos le_rfl]
  congr 1
  refine sum_congr rfl fun i _ => ?_
  congr 1
  funext c
  exact (h.2.2.2.2.2.2 c c.isLt).symm

end TensorEngine.Programs.GenX
