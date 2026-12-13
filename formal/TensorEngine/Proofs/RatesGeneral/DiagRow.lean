/- The Gram-Schmidt residual of the k-th input as a function of (parameters, row): the empirical pivot is its row
   root-mean-square at the empirical parameters (`rowPivot_sq`, every n and E), and the residual is `QPL`
   with the constants `qRes` (`qpl_res`). These are the two inputs of `diag_cvr` for the diagonal pivot of
   `GenX.newRowHat`. -/
import TensorEngine.Proofs.RatesGeneral.RowReg
import TensorEngine.Proofs.Programs.General.X.MRowAlg

open Finset

noncomputable section

namespace TensorEngine.RatesGen

open TensorEngine.Programs.GenX
open TensorEngine.Programs (cls cls_eq_iff sg cholRec ip gsDir gsRes gsCoef gs_chol ip_res_self gsCoef_of_ne)

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
  (φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)

/-- The residual x̃^k − Σ_(u<k, same class) L_ku dir_u of instruction k, the coefficients L_ku read from row k of
    the parameters (slot 0), the directions from the row map at the earlier parameters. -/
def resK (k : ℕ) (θ : ParG (k + 1)) (e : Fin k → ℝ) : ℝ :=
  inpM σ φ θ k k (zG mat tr σ φ k (restP θ) e)
    - ∑ u : Fin k, if cls mat tr u = cls mat tr k then pg θ 0 k u * sg (stG mat tr σ φ k (restP θ) e) 1 u else 0

/-- The parameters θ with a new row whose slot 0 holds L_kt (t < k) and which is zero elsewhere (the diagonal
    L_kk is not read by the residual). -/
def thetaOff {k : ℕ} (θ : ParG k) (L : ℕ → ℝ) : ParG (k + 1) :=
  growP θ fun t q => if q = 0 ∧ (t : ℕ) < k then L t else 0

lemma restP_thetaOff {k : ℕ} (θ : ParG k) (L : ℕ → ℝ) : restP (thetaOff θ L) = θ := restP_growP _ _

lemma pg_thetaOff_new {k : ℕ} (θ : ParG k) (L : ℕ → ℝ) {u : ℕ} (hu : u < k) : pg (thetaOff θ L) 0 k u = L u := by
  rw [thetaOff, pg_growP_new _ _ 0 (hu.trans (Nat.lt_succ_self k))]
  simp [hu]

lemma pg_thetaOff_old {k : ℕ} (θ : ParG k) (L : ℕ → ℝ) (q : Fin 5) {s t : ℕ} (hs : s < k) (ht : t < k) :
    pg (thetaOff θ L) q s t = pg θ q s t := pg_growP_old _ _ q hs ht

variable {ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ}

/-- **The empirical pivot is a row root-mean-square.** At every n and E, with θ̂ the empirical parameters of
    stage k and Γ̂ the empirical Gram matrix, L̂_kk² = (1/n) Σ_i R(θ̂'', e_i)², θ̂'' = θ̂ with the new row holding
    the empirical off-diagonal Cholesky entries (`RowInv`: the directions of the earlier uses of k's class are
    Gram-Schmidt directions, since k itself uses their matrix later). -/
theorem rowPivot_sq {K k n : ℕ} (hk : k < K) (E : Fin n → Fin k → ℝ) :
    cholRec (cls mat tr) (empGramM σ φ (thetaHatG mat tr σ φ ψ K k E)
        (fun i => zG mat tr σ φ k (thetaHatG mat tr σ φ ψ K k E) (E i))) k k ^ 2
      = (∑ i, resK mat tr σ φ k (thetaOff (thetaHatG mat tr σ φ ψ K k E) (cholRec (cls mat tr)
          (empGramM σ φ (thetaHatG mat tr σ φ ψ K k E)
            (fun i => zG mat tr σ φ k (thetaHatG mat tr σ φ ψ K k E) (E i))) k)) (E i) ^ 2) / n := by
  obtain ⟨-, h2, -, -, -, -, h7⟩ := rowInv_all mat tr σ φ ψ (n := n) (K := K) k hk.le E
  set θ := thetaHatG mat tr σ φ ψ K k E with hθ
  set G : Fin n → Fin k → ℝ := fun i => zG mat tr σ φ k θ (E i) with hG
  set x := xin (xM σ φ ψ) G with hx
  set L := cholRec (cls mat tr) (empGramM σ φ θ G) k with hL
  have hGM : empGramM σ φ θ G = empGram (xM σ φ ψ) G := empGramM_eq σ φ ψ θ G h7
  obtain ⟨hco, hnrm⟩ := gs_chol (cls mat tr) x k
  have hΓ : (fun a b => ip (x a) (x b)) = empGram (xM σ φ ψ) G := rfl
  rw [hΓ] at hco hnrm
  have hres : ∀ i, resK mat tr σ φ k (thetaOff θ L) (E i) = gsRes (cls mat tr) x k i := by
    intro i
    have hm : ∀ b < k, pg (thetaOff θ L) 4 b b = momF ψ G b := fun b hb => by
      rw [pg_thetaOff_old θ L 4 hb hb, h7 b hb]
    unfold resK gsRes
    rw [restP_thetaOff, inpM_eq_xin σ φ ψ _ G hm k i, Pi.sub_apply, Finset.sum_apply,
      Finset.sum_range (fun s => (gsCoef (cls mat tr) x k s • gsDir (cls mat tr) x s) i)]
    congr 1
    refine Finset.sum_congr rfl fun u _ => ?_
    simp only [Pi.smul_apply, smul_eq_mul]
    by_cases hc : cls mat tr u = cls mat tr k
    · simp only [hc, ite_true]
      rw [pg_thetaOff_new θ L u.isLt, h2 u u.isLt (usedLater_of mat u.isLt hk
        ((cls_eq_iff mat tr).1 hc).1.symm) i, hco u u.isLt, hL, hGM]
    · simp only [hc, ite_false]
      rw [gsCoef_of_ne _ _ hc, zero_mul]
  have e : ∀ i, resK mat tr σ φ k (thetaOff θ L) (E i) ^ 2 = gsRes (cls mat tr) x k i * gsRes (cls mat tr) x k i :=
    fun i => by rw [hres i, sq]
  simp_rw [e]
  rw [hL, hGM, ← hnrm, ← ip_res_self (cls mat tr) x k]
  rfl

/-! ### Regularity of the residual -/

/-- **The residual is `QPL` with constants `qRes`** at every θ₀ bounded by Θ (the limit θ*'' of `diag_cvr`). -/
theorem qpl_res {K cm k : ℕ} {cφ : ℕ → QC} {Θ : ℝ} (hφ : PhiReg φ cφ Θ K)
    (hcm : ∀ k < K, ((Finset.range K).filter fun u => cls mat tr u = cls mat tr k).card ≤ cm) (hk : k ≤ K)
    {θ₀ : ParG (k + 1)} (hb : ∀ s t q, |θ₀ s t q| ≤ Θ) :
    QPL (fun θ e => resK mat tr σ φ k θ e) θ₀ (qRes σ cφ Θ cm k (qSt σ cφ Θ cm k)) := by
  have hΘ : 0 ≤ Θ := (abs_nonneg _).trans (hb 0 0 0)
  have hx := qSt_L_nonneg σ cφ Θ cm k
  have hS : ∀ (s : Fin k) (q : Fin 2), QPL (fun (θ : ParG (k + 1)) (e : Fin k → ℝ) =>
      stG mat tr σ φ k (restP θ) e s q) θ₀ (qSt σ cφ Θ cm k) := fun s q =>
    (qpl_stG mat tr σ φ hφ hcm k hk (restP θ₀) (fun s t q => hb _ _ q) s q).comp_lip (g := restP) rfl restP_lipM
      (r := id) (fun a b => le_rfl) (fun a => le_rfl)
  have hPa := parReg_id hΘ hb
  have hc : 0 ≤ (qMul (qPar Θ) (qSt σ cφ Θ cm k)).L := by
    unfold qMul qPar
    dsimp only
    positivity
  have hcmc : ∀ c : Fin (2 * M),
      ((Finset.univ : Finset (Fin k)).filter fun t : Fin k => cls mat tr (t : ℕ) = c).card ≤ cm :=
    card_cls_le mat tr hcm hk
  unfold resK
  exact (qpl_inpM σ φ hφ hk hΘ hPa hx (u := fun θ e j => stG mat tr σ φ k (restP θ) e j 0) (fun j => hS j 0) k).sub
    (QPL.sum_ite (F := fun (u : Fin k) θ e => pg θ 0 k u * sg (stG mat tr σ φ k (restP θ) e) 1 u) _ hc
      (fun u _ => (hPa.qpl 0 k u).mul (qpl_sg hx hS 1 u))
      (card_le_min le_rfl _ (hcmc _)))

end TensorEngine.RatesGen
