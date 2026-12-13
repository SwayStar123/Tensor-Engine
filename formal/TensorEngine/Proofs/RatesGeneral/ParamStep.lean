/- One instruction of the parameter induction: from the tail constants `rPar k` of ‖θ̂_k − θ*_k‖ to `rPar (k + 1)`
   (`param_step`; the proof of `thetaHatGM_cvp` with each in-probability step replaced by its tail-constant
   version). The pivot of a last use (limit 0) enters as a hypothesis, supplied by `diag_cvr`. -/
import TensorEngine.Proofs.RatesGeneral.Param
import TensorEngine.Proofs.RatesGeneral.TailRank

open MeasureTheory

noncomputable section

namespace TensorEngine.RatesGen

open TensorEngine.Programs.GenX
open TensorEngine.Programs (cls oppClass sg eg usedLater cholRec cholRec_congr cholRec_lt_ne initCol stdPi
  measurable_initCol weightLaw_map_initCol integral_init_mul_last)

/-! ### Constants -/

lemma rDiag_nonneg (m : ℕ) (c : QC) {R0 : RC} (lam : ℝ) (h : R0.Nn) : (rDiag m c R0 lam).Nn := by
  have := gm_nonneg m (2 * c.p)
  have := gm_nonneg m (4 * c.g)
  have := gm_nonneg m (4 * c.p)
  have := h.1
  have := h.2
  unfold rDiag
  constructor <;> positivity

lemma rPar_nonneg (σ : ℕ → ℝ) (cφ cψ : ℕ → QC) (lam Θ : ℝ) (cm : ℕ) (k : ℕ) : (rPar σ cφ cψ lam Θ cm k).Nn := by
  induction k with
  | zero => simp [rPar, RC.Nn]
  | succ k ih =>
    set L := rChol (rLLN (k + 1) (qGram σ cφ Θ cm k) (rPar σ cφ cψ lam Θ cm k)) lam Θ (min (k + 1) cm)
    have hg := rLLN_nonneg (k + 1) (qGram σ cφ Θ cm k) ih
    have hL : L.Nn := rChol_nonneg _ lam Θ _
    have hz := rLLN_nonneg (k + 1) (qZd σ cφ Θ cm k) ih
    have hD := rDiag_nonneg (k + 1) (qRes σ cφ Θ cm k (qSt σ cφ Θ cm k)) lam
      (⟨add_nonneg ih.1 (rScale_nonneg (min k cm) hL).1, add_nonneg ih.2 (rScale_nonneg (min k cm) hL).2⟩ :
        (rUnion (rPar σ cφ cψ lam Θ cm k) (rScale (min k cm) L)).Nn)
    have hzs := rSum_nonneg (min k cm) (rMul_nonneg Θ (iBd k (qZd σ cφ Θ cm k)) hL hz)
    unfold rPar
    simp only
    have hq := rLLN_nonneg (k + 1) (qHs σ cφ Θ cm k) ih
    have hm := rLLN_nonneg (k + 1) (qMom σ cφ Θ cm cψ k) ih
    have hi := rInv_nonneg lam hL
    have hx := rScale_nonneg (min (k + 1) cm) (x := rUnion (rMax L (rDiag (k + 1) (qRes σ cφ Θ cm k (qSt σ cφ Θ cm k))
      (rUnion (rPar σ cφ cψ lam Θ cm k) (rScale (min k cm) L)) lam))
      (rUnion (rLLN (k + 1) (qHs σ cφ Θ cm k) (rPar σ cφ cψ lam Θ cm k))
        (rAdd (rLLN (k + 1) (qZd σ cφ Θ cm k) (rPar σ cφ cψ lam Θ cm k))
          (rSum (min k cm) (rMul L (rLLN (k + 1) (qZd σ cφ Θ cm k) (rPar σ cφ cψ lam Θ cm k)) Θ
            (iBd k (qZd σ cφ Θ cm k))))))) ⟨add_nonneg (rMax_nonneg hL).1 (add_nonneg hq.1 (rAdd_nonneg hz hzs).1),
              add_nonneg (rMax_nonneg hL).2 (add_nonneg hq.2 (rAdd_nonneg hz hzs).2)⟩
    exact ⟨add_nonneg ih.1 (add_nonneg hx.1 (add_nonneg hi.1 hm.1)), add_nonneg ih.2 (add_nonneg hx.2 (add_nonneg hi.2 hm.2))⟩


/-! ### Averages over the rows of the stage-k array -/

section Avg

variable {Ξ : Type*} [SeminormedAddCommGroup Ξ] {k : ℕ} {θ₀ : Ξ} {R : RC}

/-- A statement about the first k columns of a (k + 1)-column array. -/
lemma cvr_init {X : ∀ n, (Fin n → Fin k → ℝ) → ℝ} {c : ℝ}
    (h : CvR (fun n => Limits.weightLaw n k) X c R) :
    CvR (fun n => Limits.weightLaw n (k + 1)) (fun n E => X n (initCol E)) c R :=
  CvR.transport (f := fun _ => initCol) (fun n => measurable_initCol n k) (fun n => weightLaw_map_initCol n k) h

/-- A row average at stage k, with the constants of its (k + 1)-column version (`rLLN` grows with the width). -/
lemma avg_k {F : Ξ → (Fin k → ℝ) → ℝ} {c : QC} (hF : QPL F θ₀ c) {θ : ∀ n, (Fin n → Fin k → ℝ) → Ξ}
    (hR : R.Nn) (hθ : CvR (fun n => Limits.weightLaw n k) (fun n E => ‖θ n E - θ₀‖) 0 R) :
    CvR (fun n => Limits.weightLaw n k) (fun n E => (∑ i, F (θ n E) (E i)) / n)
      (∫ ξ, F θ₀ ξ ∂(stdPi k)) (rLLN (k + 1) c R) :=
  have h := rLLN_mono (Nat.le_succ k) hF.L_nonneg le_rfl le_rfl le_rfl hR.1 le_rfl le_rfl (R := R) (R' := R)
  (lln_rate hF θ hR hθ).mono h.1 h.2

lemma avg_init {F : Ξ → (Fin k → ℝ) → ℝ} {c : QC} (hF : QPL F θ₀ c) {θ : ∀ n, (Fin n → Fin k → ℝ) → Ξ}
    (hR : R.Nn) (hθ : CvR (fun n => Limits.weightLaw n k) (fun n E => ‖θ n E - θ₀‖) 0 R) :
    CvR (fun n => Limits.weightLaw n (k + 1)) (fun n E => (∑ i, F (θ n (initCol E)) (Fin.init (E i))) / n)
      (∫ ξ, F θ₀ ξ ∂(stdPi k)) (rLLN (k + 1) c R) :=
  cvr_init (avg_k hF hR hθ)

end Avg


lemma fin5_cases (q : Fin 5) : q = 0 ∨ q = 1 ∨ q = 2 ∨ q = 3 ∨ q = 4 := by
  fin_cases q <;> simp

/-! ### The slots of row k -/

section Slots

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)

/-- The stage-k empirical parameters of a driving array with k + 1 columns. -/
abbrev thk {n : ℕ} (K k : ℕ) (E : Fin n → Fin (k + 1) → ℝ) : ParG k := thetaHatG mat tr σ φ ψ K k (initCol E)

/-- The empirical Gram matrix of the inputs at the stage-k empirical parameters. -/
abbrev gamN {n : ℕ} (K k : ℕ) (E : Fin n → Fin k → ℝ) : ℕ → ℕ → ℝ :=
  empGramM σ φ (thetaHatG mat tr σ φ ψ K k E) (fun i => zG mat tr σ φ k (thetaHatG mat tr σ φ ψ K k E) (E i))

/-- The same, from a driving array with k + 1 columns. -/
abbrev gamK {n : ℕ} (K k : ℕ) (E : Fin n → Fin (k + 1) → ℝ) : ℕ → ℕ → ℝ := gamN mat tr σ φ ψ K k (initCol E)

variable {mat tr σ φ ψ} {K : ℕ} {cφ cψ : ℕ → QC} {lam Θ : ℝ} {cm : ℕ}
  (hφ : PhiReg φ cφ Θ K) (hψ : PhiReg ψ cψ Θ K) (hlam : 0 < lam)
  (hpiv : ∀ u < K, PivotOK lam (cholRec (cls mat tr) (gramG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u)) u u)
    (usedLater mat K u))
  (hΘ0 : 0 ≤ Θ) (hΘ : ∀ s t q, |thetaStarG mat tr σ φ ψ K K s t q| ≤ Θ)
  (hcont : GramCont mat tr σ φ ψ K K)
  (hcm : ∀ k < K, ((Finset.range K).filter fun u => cls mat tr u = cls mat tr k).card ≤ cm)
  (hrk : ∀ k < K, rk (cls mat tr) k + 1 ≤ cm) {k : ℕ} (hk : k < K)
  (ih : CvR (fun n => Limits.weightLaw n k)
    (fun _ E => ‖thetaHatG mat tr σ φ ψ K k E - thetaStarG mat tr σ φ ψ K k‖) 0 (rPar σ cφ cψ lam Θ cm k))

include hφ hΘ0 hΘ hcm hk ih

lemma gram_cvr (a b : ℕ) :
    CvR (fun n => Limits.weightLaw n k) (fun _ E => gamN mat tr σ φ ψ K k E a b)
      (gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k) a b)
      (rLLN (k + 1) (qGram σ cφ Θ cm k) (rPar σ cφ cψ lam Θ cm k)) :=
  avg_k (F := fun θ e => inpM σ φ θ k a (zG mat tr σ φ k θ e) * inpM σ φ θ k b (zG mat tr σ φ k θ e))
    (qpl_gram mat tr σ φ hΘ0 hφ hcm hk.le (star_abs_le mat tr σ φ ψ hΘ0 hΘ hk.le) a b)
    (rPar_nonneg σ cφ cψ lam Θ cm k) ih


include hlam hpiv hcont hrk in
/-- The off-diagonal entries of the Cholesky row k. -/
lemma chol_lt {t : ℕ} (ht : t < k) :
    CvR (fun n => Limits.weightLaw n k) (fun _ E => cholRec (cls mat tr) (gamN mat tr σ φ ψ K k E) k t)
      (cholRec (cls mat tr) (gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k)) k t)
      (rChol (rLLN (k + 1) (qGram σ cφ Θ cm k) (rPar σ cφ cψ lam Θ cm k)) lam Θ (min (k + 1) cm)) := by
  have hg := rLLN_nonneg (k + 1) (qGram σ cφ Θ cm k) (rPar_nonneg σ cφ cψ lam Θ cm k)
  have h := cholRec_cvr_rank_lt (cls mat tr) (μ := fun n => Limits.weightLaw n k)
    (Γ := fun n E => gamN mat tr σ φ ψ K k E) hg (gram_cvr hφ hΘ0 hΘ hcm hk ih) k hlam
    (pivot_ge hcont hpiv hk) (fun a ha b hb _ => chol_star_abs_le hΘ0 hΘ hcont hk a ha b hb) t ht
  have hle : rk (cls mat tr) k ≤ min (k + 1) cm :=
    le_min ((rk_le _ k).trans k.le_succ) (by have := hrk k hk; omega)
  exact h.mono (rChol_mono_j _ lam Θ hle).1 (rChol_mono_j _ lam Θ hle).2

include hlam hpiv hcont hrk in
/-- The pivot of use k when its limit is at least lam. -/
lemma chol_diag (h : lam ≤ cholRec (cls mat tr) (gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k)) k k) :
    CvR (fun n => Limits.weightLaw n k) (fun _ E => cholRec (cls mat tr) (gamN mat tr σ φ ψ K k E) k k)
      (cholRec (cls mat tr) (gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k)) k k)
      (rChol (rLLN (k + 1) (qGram σ cφ Θ cm k) (rPar σ cφ cψ lam Θ cm k)) lam Θ (min (k + 1) cm)) := by
  have hg := rLLN_nonneg (k + 1) (qGram σ cφ Θ cm k) (rPar_nonneg σ cφ cψ lam Θ cm k)
  have hpv : ∀ u ≤ k, cls mat tr u = cls mat tr k →
      lam ≤ cholRec (cls mat tr) (gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k)) u u := by
    intro u hu hc
    rcases hu.lt_or_eq with h' | rfl
    · exact pivot_ge hcont hpiv hk u h' hc
    · exact h
  have h := cholRec_cvr_rank (cls mat tr) (μ := fun n => Limits.weightLaw n k)
    (Γ := fun n E => gamN mat tr σ φ ψ K k E) hg (gram_cvr hφ hΘ0 hΘ hcm hk ih) k hlam hpv
    (fun a ha b hb => chol_star_abs_le hΘ0 hΘ hcont hk a ha b hb) k
  have hle : rk (cls mat tr) k + 1 ≤ min (k + 1) cm :=
    le_min (Nat.succ_le_succ (rk_le _ k)) (hrk k hk)
  exact h.mono (rChol_mono_j _ lam Θ hle).1 (rChol_mono_j _ lam Θ hle).2


omit hΘ0 hΘ hcm in
/-- The h entries: E dir_t e_k = 0. -/
lemma hs_cvr (hΘ0 : 0 ≤ Θ) (hΘ : ∀ s t q, |thetaStarG mat tr σ φ ψ K K s t q| ≤ Θ)
    (hcm : ∀ k < K, ((Finset.range K).filter fun u => cls mat tr u = cls mat tr k).card ≤ cm) (t : ℕ) :
    CvR (fun n => Limits.weightLaw n (k + 1))
      (fun n E => (∑ i, sg (stG mat tr σ φ k (thk mat tr σ φ ψ K k E) (Fin.init (E i))) 1 t * E i (Fin.last k)) / n)
      0 (rLLN (k + 1) (qHs σ cφ Θ cm k) (rPar σ cφ cψ lam Θ cm k)) := by
  have hb := star_abs_le mat tr σ φ ψ hΘ0 hΘ hk.le
  have hS := qpl_stG mat tr σ φ hφ hcm k hk.le _ hb
  have hcf : Continuous fun u => sg (stG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k) u) 1 t :=
    (qpl_sg (qSt_L_nonneg σ cφ Θ cm k) (S := fun θ e => stG mat tr σ φ k θ e) hS 1 t).continuous
  have h := lln_rate (qpl_hs mat tr σ φ hφ hcm hk.le hb t) (fun n E => thk mat tr σ φ ψ K k E)
    (rPar_nonneg σ cφ cψ lam Θ cm k) (cvr_init ih)
  rwa [integral_init_mul_last hcf.measurable] at h

include hlam hpiv hcont hrk in
/-- The Ż entries of row k (opposite class). -/
lemma zd_cvr {t : ℕ} (ht : t ≤ k) :
    CvR (fun n => Limits.weightLaw n (k + 1))
      (fun n E => (∑ i, aRow mat tr (thk mat tr σ φ ψ K k E) (stG mat tr σ φ k (thk mat tr σ φ ψ K k E) (Fin.init (E i)))
          (eg (Fin.init (E i))) t * inpM σ φ (thk mat tr σ φ ψ K k E) k k
            (zG mat tr σ φ k (thk mat tr σ φ ψ K k E) (Fin.init (E i)))) / n
        - ∑ u : Fin k, if cls mat tr u = cls mat tr k then
            cholRec (cls mat tr) (gamK mat tr σ φ ψ K k E) k u
              * ((∑ i, aRow mat tr (thk mat tr σ φ ψ K k E)
                  (stG mat tr σ φ k (thk mat tr σ φ ψ K k E) (Fin.init (E i))) (eg (Fin.init (E i))) t
                  * sg (stG mat tr σ φ k (thk mat tr σ φ ψ K k E) (Fin.init (E i))) 1 u) / n) else 0)
      ((∫ ξ, aRow mat tr (thetaStarG mat tr σ φ ψ K k) (stG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k) ξ) (eg ξ) t
          * inpM σ φ (thetaStarG mat tr σ φ ψ K k) k k (zG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k) ξ) ∂(stdPi k))
        - ∑ u : Fin k, if cls mat tr u = cls mat tr k then
            cholRec (cls mat tr) (gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k)) k u
              * ∫ ξ, aRow mat tr (thetaStarG mat tr σ φ ψ K k) (stG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k) ξ)
                  (eg ξ) t * sg (stG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k) ξ) 1 u ∂(stdPi k) else 0)
      (rAdd (rLLN (k + 1) (qZd σ cφ Θ cm k) (rPar σ cφ cψ lam Θ cm k))
        (rSum (min k cm) (rMul (rChol (rLLN (k + 1) (qGram σ cφ Θ cm k) (rPar σ cφ cψ lam Θ cm k)) lam Θ (min (k + 1) cm))
          (rLLN (k + 1) (qZd σ cφ Θ cm k) (rPar σ cφ cψ lam Θ cm k)) Θ (iBd k (qZd σ cφ Θ cm k))))) := by
  have hb := star_abs_le mat tr σ φ ψ hΘ0 hΘ hk.le
  have hR := rPar_nonneg σ cφ cψ lam Θ cm k
  have hz := rLLN_nonneg (k + 1) (qZd σ cφ Θ cm k) hR
  have hL := rChol_nonneg (rLLN (k + 1) (qGram σ cφ Θ cm k) (rPar σ cφ cψ lam Θ cm k)) lam Θ (min (k + 1) cm)
  refine CvR.sub (avg_init (F := fun θ e => aRow mat tr θ (stG mat tr σ φ k θ e) (eg e) t
      * inpM σ φ θ k k (zG mat tr σ φ k θ e)) (qpl_zd_inp mat tr σ φ hΘ0 hφ hcm hk.le hb ht) hR ih) ?_
    hz (rSum_nonneg _ (rMul_nonneg _ _ hL hz))
  refine CvR.sum_ite (m' := min k cm) (fun u : Fin k => cls mat tr (u : ℕ) = cls mat tr k) (fun u _ => ?_)
    (rMul_nonneg _ _ hL hz) (card_le_min le_rfl _ (card_cls_le mat tr hcm hk.le _))
  have hqz := qpl_zd_sg mat tr σ φ hΘ0 hφ hcm hk.le hb ht u
  refine CvR.mul (cvr_init (chol_lt hφ hlam hpiv hΘ0 hΘ hcont hcm hrk hk ih u.isLt)) (avg_init hqz hR ih)
    (chol_star_abs_le hΘ0 hΘ hcont hk k le_rfl u u.isLt.le) hqz.abs_integral_le hL hz


include hlam hpiv hcont hrk in
/-- The inverse pivot of a use whose limit pivot is at least lam. -/
lemma inv_cvr (h : lam ≤ cholRec (cls mat tr) (gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k)) k k) :
    CvR (fun n => Limits.weightLaw n (k + 1))
      (fun _ E => (cholRec (cls mat tr) (gamK mat tr σ φ ψ K k E) k k)⁻¹)
      (cholRec (cls mat tr) (gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k)) k k)⁻¹
      (rInv (rChol (rLLN (k + 1) (qGram σ cφ Θ cm k) (rPar σ cφ cψ lam Θ cm k)) lam Θ (min (k + 1) cm)) lam) :=
  CvR.inv (cvr_init (chol_diag hφ hlam hpiv hΘ0 hΘ hcont hcm hrk hk ih h)) hlam (by rwa [abs_of_pos (hlam.trans_le h)])
    (rChol_nonneg _ lam Θ _)

include hψ in
/-- The moment entry. -/
lemma mom_cvr :
    CvR (fun n => Limits.weightLaw n (k + 1))
      (fun n E => (∑ i, ψ k (fun b : Fin k => pg (thk mat tr σ φ ψ K k E) 4 b b)
        (zG mat tr σ φ k (thk mat tr σ φ ψ K k E) (Fin.init (E i)))) / n)
      (∫ ξ, ψ k (fun b : Fin k => pg (thetaStarG mat tr σ φ ψ K k) 4 b b)
        (zG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k) ξ) ∂(stdPi k))
      (rLLN (k + 1) (qMom σ cφ Θ cm cψ k) (rPar σ cφ cψ lam Θ cm k)) :=
  avg_init (F := fun θ e => ψ k (fun b : Fin k => pg θ 4 b b) (zG mat tr σ φ k θ e))
    (qpl_mom mat tr σ φ hΘ0 hφ hcm hk.le (star_abs_le mat tr σ φ ψ hΘ0 hΘ hk.le) hψ)
    (rPar_nonneg σ cφ cψ lam Θ cm k) ih


include hψ hlam hpiv hcont hrk in
/-- **One instruction of the parameter induction.** ‖θ̂_(k+1) − θ*_(k+1)‖ has tail constants `rPar (k + 1)` if
    ‖θ̂_k − θ*_k‖ has `rPar k` and the empirical pivot of use k (limit 0 or ≥ lam) has the constants D of `rDiag`
    (a hypothesis, from `pivot_cvr_last`). -/
theorem param_step
    (hdiag : CvR (fun n => Limits.weightLaw n (k + 1))
        (fun _ E => cholRec (cls mat tr) (gamK mat tr σ φ ψ K k E) k k)
        (cholRec (cls mat tr) (gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k)) k k)
        (rDiag (k + 1) (qRes σ cφ Θ cm k (qSt σ cφ Θ cm k))
          (rUnion (rPar σ cφ cψ lam Θ cm k) (rScale (min k cm)
            (rChol (rLLN (k + 1) (qGram σ cφ Θ cm k) (rPar σ cφ cψ lam Θ cm k)) lam Θ (min (k + 1) cm))))
          lam)) :
    CvR (fun n => Limits.weightLaw n (k + 1))
      (fun _ E => ‖thetaHatG mat tr σ φ ψ K (k + 1) E - thetaStarG mat tr σ φ ψ K (k + 1)‖) 0
      (rPar σ cφ cψ lam Θ cm (k + 1)) := by
  classical
  have hR := rPar_nonneg σ cφ cψ lam Θ cm k
  have hL := rChol_nonneg (rLLN (k + 1) (qGram σ cφ Θ cm k) (rPar σ cφ cψ lam Θ cm k)) lam Θ (min (k + 1) cm)
  have hD := rDiag_nonneg (k + 1) (qRes σ cφ Θ cm k (qSt σ cφ Θ cm k)) lam
    (⟨add_nonneg hR.1 (rScale_nonneg (min k cm) hL).1, add_nonneg hR.2 (rScale_nonneg (min k cm) hL).2⟩ :
      (rUnion (rPar σ cφ cψ lam Θ cm k) (rScale (min k cm)
        (rChol (rLLN (k + 1) (qGram σ cφ Θ cm k) (rPar σ cφ cψ lam Θ cm k)) lam Θ (min (k + 1) cm))
        )).Nn)
  have hz := rLLN_nonneg (k + 1) (qZd σ cφ Θ cm k) hR
  have hzs := rAdd_nonneg hz (rSum_nonneg (min k cm) (rMul_nonneg Θ (iBd k (qZd σ cφ Θ cm k)) hL hz))
  have hq := rLLN_nonneg (k + 1) (qHs σ cφ Θ cm k) hR
  have hm := rLLN_nonneg (k + 1) (qMom σ cφ Θ cm cψ k) hR
  let x : Fin 5 → RC := ![rMax (rChol (rLLN (k + 1) (qGram σ cφ Θ cm k) (rPar σ cφ cψ lam Θ cm k)) lam Θ (min (k + 1) cm))
      (rDiag (k + 1) (qRes σ cφ Θ cm k (qSt σ cφ Θ cm k))
        (rUnion (rPar σ cφ cψ lam Θ cm k) (rScale (min k cm)
          (rChol (rLLN (k + 1) (qGram σ cφ Θ cm k) (rPar σ cφ cψ lam Θ cm k)) lam Θ (min (k + 1) cm)))) lam),
    rLLN (k + 1) (qHs σ cφ Θ cm k) (rPar σ cφ cψ lam Θ cm k),
    rAdd (rLLN (k + 1) (qZd σ cφ Θ cm k) (rPar σ cφ cψ lam Θ cm k))
      (rSum (min k cm) (rMul (rChol (rLLN (k + 1) (qGram σ cφ Θ cm k) (rPar σ cφ cψ lam Θ cm k)) lam Θ (min (k + 1) cm))
        (rLLN (k + 1) (qZd σ cφ Θ cm k) (rPar σ cφ cψ lam Θ cm k)) Θ (iBd k (qZd σ cφ Θ cm k)))),
    rInv (rChol (rLLN (k + 1) (qGram σ cφ Θ cm k) (rPar σ cφ cψ lam Θ cm k)) lam Θ (min (k + 1) cm)) lam,
    rLLN (k + 1) (qMom σ cφ Θ cm cψ k) (rPar σ cφ cψ lam Θ cm k)]
  have hx : ∀ q, (x q).Nn := by
    intro q
    fin_cases q
    · exact rMax_nonneg hL
    · exact hq
    · exact hzs
    · exact rInv_nonneg lam hL
    · exact hm
  set θs := thetaStarG mat tr σ φ ψ K k with hθs
  let P : Fin 5 → Fin (k + 1) → Prop := ![fun t => cls mat tr t = cls mat tr k,
    fun t => cls mat tr t = oppClass mat tr k, fun t => cls mat tr t = oppClass mat tr k,
    fun t => (t : ℕ) = k ∧ usedLater mat K k, fun t => (t : ℕ) = k]
  have hr : ∀ q t, P q t → CvR (fun n => Limits.weightLaw n (k + 1))
      (fun n E => newRowHat mat tr σ φ ψ K k (thk mat tr σ φ ψ K k E) E t q)
      (newRowStar mat tr σ φ ψ K k θs t q) (x q) := by
    intro q t hP
    rcases fin5_cases q with rfl | rfl | rfl | rfl | rfl
    · rcases lt_trichotomy (t : ℕ) k with ht | ht | ht
      · exact (cvr_init (chol_lt hφ hlam hpiv hΘ0 hΘ hcont hcm hrk hk ih ht)).mono (rMax_left _ _).1 (rMax_left _ _).2
      · obtain rfl : t = Fin.last k := Fin.ext ht
        exact hdiag.mono (rMax_right _ _).1 (rMax_right _ _).2
      · exact absurd t.isLt (by omega)
    · have hP' : cls mat tr t = oppClass mat tr k := hP
      refine CvR.congr (fun n E => ?_) (hs_cvr hφ hk ih hΘ0 hΘ hcm t)
      exact (if_pos hP').symm
    · have hP' : cls mat tr t = oppClass mat tr k := hP
      rw [show newRowStar mat tr σ φ ψ K k θs t 2 = _ from if_pos hP']
      refine CvR.congr (fun n E => ?_) (zd_cvr hφ hlam hpiv hΘ0 hΘ hcont hcm hrk hk ih (t := (t : ℕ)) (by omega))
      exact (if_pos hP').symm
    · rw [show newRowStar mat tr σ φ ψ K k θs t 3 = _ from if_pos (show (t : ℕ) = k ∧ usedLater mat K k from hP)]
      refine CvR.congr (fun n E => ?_) (inv_cvr hφ hlam hpiv hΘ0 hΘ hcont hcm hrk hk ih ((hpiv k hk).1 hP.2))
      exact (if_pos (show (t : ℕ) = k ∧ usedLater mat K k from hP)).symm
    · rw [show newRowStar mat tr σ φ ψ K k θs t 4 = _ from if_pos (show (t : ℕ) = k from hP)]
      refine CvR.congr (fun n E => ?_) (mom_cvr hφ hψ hΘ0 hΘ hcm hk ih)
      exact (if_pos (show (t : ℕ) = k from hP)).symm
  have hfix : ∀ q t, ¬ P q t → ∀ n (E : Fin n → Fin (k + 1) → ℝ),
      newRowHat mat tr σ φ ψ K k (thk mat tr σ φ ψ K k E) E t q = newRowStar mat tr σ φ ψ K k θs t q := by
    intro q t hP n E
    rcases fin5_cases q with rfl | rfl | rfl | rfl | rfl
    · have ht : (t : ℕ) < k := lt_of_le_of_ne (Nat.lt_succ_iff.1 t.isLt) fun h => hP (by simp [P, h])
      show cholRec (cls mat tr) (gamK mat tr σ φ ψ K k E) k t = cholRec (cls mat tr) (gramG mat tr σ φ k θs) k t
      rw [cholRec_lt_ne _ _ ht (fun h => hP (by simpa [P] using h)),
        cholRec_lt_ne _ _ ht (fun h => hP (by simpa [P] using h))]
    · exact if_neg (show ¬ cls mat tr t = oppClass mat tr k from hP)
    · have hP' : ¬ cls mat tr t = oppClass mat tr k := hP
      rw [show newRowHat mat tr σ φ ψ K k (thk mat tr σ φ ψ K k E) E t 2 = 0 from if_neg hP',
        show newRowStar mat tr σ φ ψ K k θs t 2 = 0 from if_neg hP']
    · have hP' : ¬ ((t : ℕ) = k ∧ usedLater mat K k) := hP
      rw [show newRowHat mat tr σ φ ψ K k (thk mat tr σ φ ψ K k E) E t 3 = 0 from if_neg hP',
        show newRowStar mat tr σ φ ψ K k θs t 3 = 0 from if_neg hP']
    · have hP' : ¬ ((t : ℕ) = k) := hP
      rw [show newRowHat mat tr σ φ ψ K k (thk mat tr σ φ ψ K k E) E t 4 = 0 from if_neg hP',
        show newRowStar mat tr σ φ ψ K k θs t 4 = 0 from if_neg hP']
  have hcard : ∀ c : Fin (2 * M), (Finset.univ.filter fun t : Fin (k + 1) => cls mat tr (t : ℕ) = c).card
      ≤ min (k + 1) cm := fun c => card_le_min le_rfl _ (card_cls_le mat tr hcm hk c)
  have hsub : ∀ (Q : Fin (k + 1) → Prop) [DecidablePred Q] (c : Fin (2 * M)),
      (∀ t, Q t → cls mat tr (t : ℕ) = c) → (Finset.univ.filter Q).card ≤ min (k + 1) cm :=
    fun Q _ c hQ => (Finset.card_le_card fun t ht => by
      simp only [Finset.mem_filter, Finset.mem_univ, true_and] at ht ⊢
      exact hQ t ht).trans (hcard c)
  have hone : ∀ Q : Fin (k + 1) → Prop, (∀ t, Q t → (t : ℕ) = k) →
      (Finset.univ.filter Q).card ≤ 1 := fun Q hQ =>
    Finset.card_le_one.2 fun a ha b hb =>
      Fin.ext (((hQ a (Finset.mem_filter.1 ha).2).trans (hQ b (Finset.mem_filter.1 hb).2).symm))
  have h := CvR.union_norm (μ := fun n => Limits.weightLaw n (k + 1))
    (θ := fun n E => thk mat tr σ φ ψ K k E) (θ₀ := θs)
    (r := fun n E => newRowHat mat tr σ φ ψ K k (thk mat tr σ φ ψ K k E) E) (r₀ := newRowStar mat tr σ φ ψ K k θs)
    (x := x) (m := min (k + 1) cm) P hR hx (cvr_init ih) hr hfix
    (hsub _ _ fun t ht => ht) (hsub _ _ fun t ht => ht) (hsub _ _ fun t ht => ht) (hone _ fun t ht => ht.1)
    (hone _ fun t ht => ht)
  exact h

end Slots

end TensorEngine.RatesGen
