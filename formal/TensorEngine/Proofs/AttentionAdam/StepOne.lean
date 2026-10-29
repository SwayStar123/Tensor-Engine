/- The limit step-1 inputs of the forward uses of W_O in the attention Adam program, any S.

   The step-0 gradient of W_V is rank one: every position's backward signal gA_0p = ℓ'_p(f_0p) v̂_0 is a multiple of
   the Gaussian G-var v̂_0 = W_Oᵀ v_0/√n of the transposed use of W_O at step 0 (its event is 0: no Adam history). So
   the step-1 W_V event at q is G_q(κ v̂_0) (`z_zf21`), with κ_q' = Σ_p P_0,pq' ℓ'_p(f_0p) (`kapW`) and
   G_q(a) = E[ψ(Σ_p a_p H_p) H_q] (`Ostar_fwd`), ψ Adam's first step and H_p = Σ_b x_pb ξ_(emb b) the limit tokens
   (`hTok`); and A_1p = Σ_q P_1,pq (V_0q − η G_q(κ v̂_0)) (`inp_fo1`). -/
import TensorEngine.Proofs.AttentionAdam.PivotInit

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.AttentionAdam.Prog

open GenX Ops

variable {S d : ℕ}

lemma emb_lt_K (T : ℕ) (b : Fin d) : idx (.emb b : Slot S d) < K S d T := idx_lt_base_of (by simp [Slot.major])

variable (S) in
/-- v·ξ on the embedding coordinates of the Gaussian row. -/
def eTok (T : ℕ) (v : Fin d → ℝ) (ξ : Fin (K S d T) → ℝ) : ℝ := ∑ b, v b * ξ ⟨idx (.emb b : Slot S d), emb_lt_K T b⟩

variable (S) in
lemma plx_eTok (T : ℕ) (v : Fin d → ℝ) : Plx (eTok S T v) :=
  LocPL.finset_sum (F := fun b _ ξ => v b * ξ ⟨_, emb_lt_K T b⟩) _ fun _ _ => (plx_const _).mul (plx_coord _)

variable (c : Cfg S d) (T : ℕ)

/-- The limit token at p on the Gaussian row: H_p = x_p·ξ. -/
def hTok (p : Fin S) : (Fin (K S d T) → ℝ) → ℝ := eTok S T (c.x p)

lemma plx_hTok (p : Fin S) : Plx (hTok c T p) := plx_eTok S T _

/-- **The W_V outer functions**: G_q,t(a) = E[Uf_t(a ⊙ H) H_q], Uf_t the accumulated Adam update of the history
    a_(r,p) H_p. -/
lemma Ostar_fwd_t (q : Fin S) (t : ℕ) (a : Fin (t * S) → ℝ) :
    Ostar c T (.fwd 2 q) t a
      = ∫ ξ, Uf c t (fun k => a k * hTok c T (unflat k).2 ξ) * hTok c T q ξ ∂(stdPi (K S d T)) := by
  rw [consistent_star c T]
  unfold Form Outer.outerLim
  refine integral_congr_ae (Filter.Eventually.of_forall fun ξ => ?_)
  have hh : ∀ p, hR c (uStar c T (Ostar c T) ξ) p = hTok c T p ξ := fun p => by
    unfold hR hTok eTok
    refine sum_congr rfl fun b _ => ?_
    rw [show uStar c T (Ostar c T) ξ = pRow c T (K S d T) ξ from rfl, row_init (s0 := .emb b) rfl (emb_lt_K T b)]
  simp only [Q, PhiRow, embA_iA, oRow_iB, oRow_iC, sHist, sCur, rgt_two, hh]

/-- **The step-1 W_V outer function**: G_q(a) = E[ψ(Σ_p a_p H_p) H_q], ψ Adam's first step. -/
lemma Ostar_fwd (q : Fin S) (a : Fin (1 * S) → ℝ) :
    Ostar c T (.fwd 2 q) 1 a = ∫ ξ, AdamMlp.adS c.adam (fun _ : Fin 1 =>
      ∑ p, a (finProdFinEquiv (0, p)) * hTok c T p ξ) * hTok c T q ξ ∂(stdPi (K S d T)) := by
  rw [Ostar_fwd_t]
  refine integral_congr_ae (Filter.Eventually.of_forall fun ξ => ?_)
  simp only [Uf, Fin.sum_univ_one, rankSMap, blockOf, unflat_pair]
  congr 2
  funext r
  rw [Subsingleton.elim (⟨r, _⟩ : Fin 1) 0]

/-- The attention weights P_t,pq read from the moments m. -/
def attnW (m : ℕ → ℝ) (t : ℕ) (p q : Fin S) : ℝ := causalSoftmaxRow p (fun k => m (idx (.sc t p k : Slot S d))) q

/-- κ_r,q = Σ_p P_r,pq ℓ'_p(f_rp): the step-r W_V gradient at position q is κ_r,q (W_O,rᵀ v_r/√n) (times H_q). -/
def kapW (m : ℕ → ℝ) (r : ℕ) (q : Fin S) : ℝ := ∑ p, attnW (d := d) m r p q * c.dl p (m (idx (.fm r p : Slot S d)))

lemma attnW_congr {m m' : ℕ → ℝ} {e t : ℕ} (h : Agree (base S d e) m m') (ht : 7 + 10 * t < e) :
    attnW (S := S) (d := d) m t = attnW (S := S) (d := d) m' t := by
  funext p q
  unfold attnW
  congr 1
  funext k
  exact h.slot _ (by simp only [Slot.major]; omega)

lemma kapW_congr {m m' : ℕ → ℝ} {e r : ℕ} (h : Agree (base S d e) m m') (hr : 10 + 10 * r < e) :
    kapW c m r = kapW c m' r := by
  funext q
  unfold kapW
  rw [attnW_congr h (by omega)]
  exact sum_congr rfl fun p _ => by rw [h.slot (.fm r p) (by simp only [Slot.major]; omega)]

lemma z_fm {m : ℕ → ℝ} {t : ℕ} (v : ℕ → ℝ) (p : Fin S) :
    idealZ c (Ostar c T) v m (idx (.fm t p : Slot S d)) = m (idx (.fm t p : Slot S d)) := by
  rw [idealZ_eq]
  simp only [evIdeal, dec_idx, evIdealSlot]

lemma z_zf {m : ℕ → ℝ} (v : ℕ → ℝ) (μ : Fin 4) (t : ℕ) (p : Fin S) :
    idealZ c (Ostar c T) v m (idx (.zf μ t p : Slot S d))
      = Ostar c T (.fwd μ p) t (oHist c (.fwd μ p) t v (idealZ c (Ostar c T) v m)) := by
  rw [idealZ_eq]
  simp only [evIdeal, dec_idx, evIdealSlot]

lemma z_za {m : ℕ → ℝ} (v : ℕ → ℝ) (t : ℕ) :
    idealZ c (Ostar c T) v m (idx (.za t : Slot S d))
      = Ostar c T .bwd t (oHist c .bwd t v (idealZ c (Ostar c T) v m)) := by
  rw [idealZ_eq]
  simp only [evIdeal, dec_idx, evIdealSlot]

lemma z_za0 {u : ℕ} (v : ℕ → ℝ) : idealZ c (Ostar c T) v (pMom c T u) (idx (.za 0 : Slot S d)) = 0 := by
  rw [z_za]
  exact Ostar_zero c T _ _

/-- The step-1 W_V event at q is G_q(κ v̂_0). -/
lemma z_zf21 {u : ℕ} (v : ℕ → ℝ) (q : Fin S) :
    idealZ c (Ostar c T) v (pMom c T u) (idx (.zf 2 1 q : Slot S d))
      = Ostar c T (.fwd 2 q) 1 (fun k => kapW c (pMom c T u) 0 (unflat k).2 * v (idx (.bo 0 : Slot S d))) := by
  rw [z_zf]
  congr 1
  funext k
  have h1 : ((unflat k).1 : ℕ) = 0 := by simp
  simp only [oHist, lft_two, gVR, gAR, fR, pR, scR, h1, z_fm, z_sc, z_za0, mul_zero, sub_zero, kapW, attnW, sum_mul]
  exact sum_congr rfl fun p _ => by ring

/-- **The step-1 limit input of W_O at p**: A_1p = Σ_q P_1,pq (V_0q − η G_q(κ v̂_0)). -/
lemma inp_fo1 {u : ℕ} (p : Fin S) (hs : idx (.fo 1 p : Slot S d) ≤ u) (ξ : Fin u → ℝ) :
    GenX.inpM (fun _ => 1) (idealPhi c (Ostar c T)) (pTh c T u) u (idx (.fo 1 p : Slot S d))
        (GenX.zG (aMat S d T) (aTr S d) (fun _ => 1) (idealPhi c (Ostar c T)) u (pTh c T u) ξ)
      = ∑ q, causalSoftmaxRow p (fun k => pMom c T u (idx (.sc 1 p k : Slot S d))) q
        * (pRow c T u ξ (idx (.fw 2 q : Slot S d)) - c.adam.η * Ostar c T (.fwd 2 q) 1
          (fun k => kapW c (pMom c T u) 0 (unflat k).2 * pRow c T u ξ (idx (.bo 0 : Slot S d)))) := by
  rw [inp_stage c T hs]
  simp only [phiRow, dec_idx, phiSlot, aR, pR, scR, xR]
  refine sum_congr rfl fun q _ => ?_
  rw [show (Fin.castSucc (2 : Fin 3)) = (2 : Fin 4) from rfl, z_zf21]
  simp only [z_sc]

variable {c T}

lemma row_update_lt {u : ℕ} (ξ : Fin u → ℝ) (j : Fin u) (x : ℝ) {i : ℕ} (hi : i < j) :
    pRow c T u (Function.update ξ j x) i = pRow c T u ξ i := by
  have hiu : i < u := hi.trans j.isLt
  simp only [eg, hiu, ↓reduceDIte]
  exact stG_update_lt _ _ _ _ _ ξ j x ⟨i, hiu⟩ hi 0

lemma row_update_self {u : ℕ} (ξ : Fin u → ℝ) (j : Fin u) (x : ℝ) :
    pRow c T u (Function.update ξ j x) j = pRow c T u ξ j + GenX.pg (pTh c T u) 0 j j * (x - ξ j) := by
  simp only [eg, j.isLt, ↓reduceDIte]
  exact zG_update_self _ _ _ _ _ ξ j x

end TensorEngine.Programs.AttentionAdam.Prog
