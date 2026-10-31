/- One instruction of the parameter induction: from the tail constants `rPar k` of ‖θ̂_k − θ*_k‖ to `rPar (k + 1)`
   (`param_step`; the proof of `thetaHatGM_cvp` with each in-probability step replaced by its tail-constant
   version). The pivot of a last use (limit 0) enters as a hypothesis, supplied by `diag_cvr`. -/
import TensorEngine.Proofs.RatesGeneral.Param

open MeasureTheory

noncomputable section

namespace TensorEngine.RatesGen

open TensorEngine.Programs.GenX
open TensorEngine.Programs (cls oppClass sg eg usedLater cholRec cholRec_congr cholRec_lt_ne initCol stdPi
  measurable_initCol weightLaw_map_initCol integral_init_mul_last)

/-! ### Constants -/

lemma rPar_nonneg (σ : ℕ → ℝ) (cφ cψ : ℕ → QC) (lam Θ : ℝ) (cm : ℕ) (k : ℕ) : (rPar σ cφ cψ lam Θ cm k).Nn := by
  induction k with
  | zero => simp [rPar, RC.Nn]
  | succ k ih =>
    set L := rChol (rLLN (k + 1) (qGram σ cφ Θ cm k) (rPar σ cφ cψ lam Θ cm k)) lam Θ (min (k + 1) cm)
    have hg := rLLN_nonneg (k + 1) (qGram σ cφ Θ cm k) ih
    have hL : L.Nn := rChol_nonneg _ lam Θ _
    have hz := rLLN_nonneg (k + 1) (qZd σ cφ Θ cm k) ih
    have hD : (rDiag (k + 1) (qRes σ cφ Θ cm k (qSt σ cφ Θ cm k))
        (rUnion (rPar σ cφ cψ lam Θ cm k) (rScale (min k cm) L)) lam).Nn := by
      have h1 := rScale_nonneg (min k cm) hL
      have h2 := gm_nonneg (k + 1) (2 * (qRes σ cφ Θ cm k (qSt σ cφ Θ cm k)).p)
      have h3 := gm_nonneg (k + 1) (4 * (qRes σ cφ Θ cm k (qSt σ cφ Θ cm k)).g)
      have h4 := gm_nonneg (k + 1) (4 * (qRes σ cφ Θ cm k (qSt σ cφ Θ cm k)).p)
      unfold rDiag rUnion
      dsimp only
      have := ih.1
      have := ih.2
      have := h1.1
      have := h1.2
      constructor <;> positivity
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

lemma norm_init {θ : ∀ n, (Fin n → Fin k → ℝ) → Ξ}
    (hθ : CvR (fun n => Limits.weightLaw n k) (fun n E => ‖θ n E - θ₀‖) 0 R) :
    CvR (fun n => Limits.weightLaw n (k + 1)) (fun n E => ‖θ n (initCol E) - θ₀‖) 0 R :=
  CvR.transport (f := fun _ => initCol) (fun n => measurable_initCol n k) (fun n => weightLaw_map_initCol n k) hθ

/-- A row average at stage k, over the first k columns of a (k + 1)-column array. -/
lemma avg_init {F : Ξ → (Fin k → ℝ) → ℝ} {c : QC} (hF : QPL F θ₀ c) {θ : ∀ n, (Fin n → Fin k → ℝ) → Ξ}
    (hR : R.Nn) (hθ : CvR (fun n => Limits.weightLaw n k) (fun n E => ‖θ n E - θ₀‖) 0 R) :
    CvR (fun n => Limits.weightLaw n (k + 1)) (fun n E => (∑ i, F (θ n (initCol E)) (Fin.init (E i))) / n)
      (∫ ξ, F θ₀ ξ ∂(stdPi k)) (rLLN (k + 1) c R) :=
  have h := rLLN_mono (Nat.le_succ k) hF.L_nonneg le_rfl le_rfl le_rfl hR.1 le_rfl le_rfl (R := R) (R' := R)
  (CvR.transport (f := fun _ => initCol) (fun n => measurable_initCol n k) (fun n => weightLaw_map_initCol n k)
    (lln_rate hF θ hR hθ)).mono h.1 h.2

end Avg


/-! ### The slots of row k -/

section Slots

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)

/-- The stage-k empirical parameters of a driving array with k + 1 columns. -/
abbrev thk {n : ℕ} (K k : ℕ) (E : Fin n → Fin (k + 1) → ℝ) : ParG k := thetaHatG mat tr σ φ ψ K k (initCol E)

/-- The empirical Gram matrix of the inputs at those parameters. -/
abbrev gamK {n : ℕ} (K k : ℕ) (E : Fin n → Fin (k + 1) → ℝ) : ℕ → ℕ → ℝ :=
  empGramM σ φ (thk mat tr σ φ ψ K k E) (fun i => zG mat tr σ φ k (thk mat tr σ φ ψ K k E) (Fin.init (E i)))

variable {mat tr σ φ ψ} {K : ℕ} {cφ cψ : ℕ → QC} {lam Θ : ℝ} {cm : ℕ}
  (hφ : PhiReg φ cφ Θ K) (hψ : PhiReg ψ cψ Θ K) (hlam : 0 < lam)
  (hpiv : ∀ u < K, PivotOK lam (cholRec (cls mat tr) (gramG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u)) u u)
    (usedLater mat K u))
  (hΘ0 : 0 ≤ Θ) (hΘ : ∀ s t q, |thetaStarG mat tr σ φ ψ K K s t q| ≤ Θ)
  (hcont : ∀ j < K, ∀ a ≤ j, Continuous fun η => inpM σ φ (thetaStarG mat tr σ φ ψ K j) j a
    (zG mat tr σ φ j (thetaStarG mat tr σ φ ψ K j) η))
  (hcm : ∀ k < K, ((Finset.range K).filter fun u => cls mat tr u = cls mat tr k).card ≤ cm)
  (hrk : ∀ k < K, rk (cls mat tr) k + 1 ≤ cm) {k : ℕ} (hk : k < K)
  (ih : CvR (fun n => Limits.weightLaw n k)
    (fun n E => ‖thetaHatG mat tr σ φ ψ K k E - thetaStarG mat tr σ φ ψ K k‖) 0 (rPar σ cφ cψ lam Θ cm k))

include hφ hΘ0 hΘ hcm hk ih

lemma gram_cvr (a b : ℕ) :
    CvR (fun n => Limits.weightLaw n (k + 1)) (fun n E => gamK mat tr σ φ ψ K k E a b)
      (gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k) a b)
      (rLLN (k + 1) (qGram σ cφ Θ cm k) (rPar σ cφ cψ lam Θ cm k)) :=
  avg_init (F := fun θ e => inpM σ φ θ k a (zG mat tr σ φ k θ e) * inpM σ φ θ k b (zG mat tr σ φ k θ e))
    (qpl_gram mat tr σ φ hΘ0 hφ hcm hk.le (star_abs_le mat tr σ φ ψ hΘ0 hΘ hk.le) a b)
    (rPar_nonneg σ cφ cψ lam Θ cm k) ih


include hlam hpiv hcont hrk in
/-- The off-diagonal entries of the Cholesky row k. -/
lemma chol_lt {t : ℕ} (ht : t < k) :
    CvR (fun n => Limits.weightLaw n (k + 1)) (fun n E => cholRec (cls mat tr) (gamK mat tr σ φ ψ K k E) k t)
      (cholRec (cls mat tr) (gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k)) k t)
      (rChol (rLLN (k + 1) (qGram σ cφ Θ cm k) (rPar σ cφ cψ lam Θ cm k)) lam Θ (min (k + 1) cm)) := by
  have hg := rLLN_nonneg (k + 1) (qGram σ cφ Θ cm k) (rPar_nonneg σ cφ cψ lam Θ cm k)
  have h := cholRec_cvr_rank_lt (cls mat tr) (μ := fun n => Limits.weightLaw n (k + 1))
    (Γ := fun n E => gamK mat tr σ φ ψ K k E) hg (gram_cvr hφ hΘ0 hΘ hcm hk ih) k hlam
    (pivot_ge hcont hpiv hk) (fun a ha b hb _ => chol_star_abs_le hΘ0 hΘ hcont hk a ha b hb) t ht
  have hle : rk (cls mat tr) k ≤ min (k + 1) cm :=
    le_min ((rk_le _ k).trans k.le_succ) (by have := hrk k hk; omega)
  exact h.mono (rChol_mono_j _ lam Θ hle).1 (rChol_mono_j _ lam Θ hle).2

include hlam hpiv hcont hrk in
/-- The pivot of use k when its limit is at least lam. -/
lemma chol_diag (h : lam ≤ cholRec (cls mat tr) (gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k)) k k) :
    CvR (fun n => Limits.weightLaw n (k + 1)) (fun n E => cholRec (cls mat tr) (gamK mat tr σ φ ψ K k E) k k)
      (cholRec (cls mat tr) (gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k)) k k)
      (rChol (rLLN (k + 1) (qGram σ cφ Θ cm k) (rPar σ cφ cψ lam Θ cm k)) lam Θ (min (k + 1) cm)) := by
  have hg := rLLN_nonneg (k + 1) (qGram σ cφ Θ cm k) (rPar_nonneg σ cφ cψ lam Θ cm k)
  have hpv : ∀ u ≤ k, cls mat tr u = cls mat tr k →
      lam ≤ cholRec (cls mat tr) (gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k)) u u := by
    intro u hu hc
    rcases hu.lt_or_eq with h' | rfl
    · exact pivot_ge hcont hpiv hk u h' hc
    · exact h
  have h := cholRec_cvr_rank (cls mat tr) (μ := fun n => Limits.weightLaw n (k + 1))
    (Γ := fun n E => gamK mat tr σ φ ψ K k E) hg (gram_cvr hφ hΘ0 hΘ hcm hk ih) k hlam hpv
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
    (rPar_nonneg σ cφ cψ lam Θ cm k) (norm_init ih)
  rwa [integral_init_mul_last hcf] at h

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
  refine CvR.mul (chol_lt hφ hlam hpiv hΘ0 hΘ hcont hcm hrk hk ih u.isLt) (avg_init hqz hR ih)
    (chol_star_abs_le hΘ0 hΘ hcont hk k le_rfl u u.isLt.le) hqz.abs_integral_le hL hz


include hlam hpiv hcont hrk in
/-- The inverse pivot of a use whose limit pivot is at least lam. -/
lemma inv_cvr (h : lam ≤ cholRec (cls mat tr) (gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k)) k k) :
    CvR (fun n => Limits.weightLaw n (k + 1))
      (fun n E => (cholRec (cls mat tr) (gamK mat tr σ φ ψ K k E) k k)⁻¹)
      (cholRec (cls mat tr) (gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k)) k k)⁻¹
      (rInv (rChol (rLLN (k + 1) (qGram σ cφ Θ cm k) (rPar σ cφ cψ lam Θ cm k)) lam Θ (min (k + 1) cm)) lam) :=
  CvR.inv (chol_diag hφ hlam hpiv hΘ0 hΘ hcont hcm hrk hk ih h) hlam (by rwa [abs_of_pos (hlam.trans_le h)])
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

end Slots

end TensorEngine.RatesGen
