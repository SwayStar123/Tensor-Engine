/- The step-1 limit output at position 0. -/
import TensorEngine.Proofs.AttentionAdam.MomLim
import TensorEngine.Proofs.AttentionAdam.PivotVanish
import TensorEngine.Proofs.Programs.Adam.Pivots
import TensorEngine.Proofs.Programs.General.X.YLogistic

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.AttentionAdam.Prog

open GenX Ops

/-- **Adam's update moves with the sign of the newest gradient entry**: b (adS(…, b) − adS(…, −b)) > 0. -/
lemma adS_flip_pos (a : AdamMlp.Cfg) (hβ0 : 0 ≤ a.β₁) (hβ1 : a.β₁ < 1) (hε : 0 < a.ε) {t : ℕ}
    (g : Fin (t + 1) → ℝ) {b : ℝ} (hb : b ≠ 0) :
    0 < b * (AdamMlp.adS a (fun r => if (r : ℕ) = t then b else g r)
      - AdamMlp.adS a (fun r => if (r : ℕ) = t then -b else g r)) := by
  unfold AdamMlp.adS Training.adamUpd
  rw [AdamMlp.piv_ema_split, AdamMlp.piv_ema_split, AdamMlp.piv_ema_split, AdamMlp.piv_ema_split]
  have hlt : ∀ r : Fin t, ((r : ℕ) = t) = False := fun r => by simp [Nat.ne_of_lt r.isLt]
  simp only [Fin.val_castSucc, Fin.val_last, hlt, ↓reduceIte, neg_mul_neg]
  set A := ∑ r : Fin t, (1 - a.β₁) * a.β₁ ^ (t - (r : ℕ)) * g (Fin.castSucc r)
  set D := Real.sqrt ((∑ r : Fin t, (1 - a.β₂) * a.β₂ ^ (t - (r : ℕ)) * (g (Fin.castSucc r) * g (Fin.castSucc r))
    + (1 - a.β₂) * (b * b)) / (1 - a.β₂ ^ (t + 1))) + a.ε
  have hD : 0 < D := add_pos_of_nonneg_of_pos (Real.sqrt_nonneg _) hε
  have hp : 0 < 1 - a.β₁ ^ (t + 1) := by
    have := pow_lt_one₀ hβ0 hβ1 (n := t + 1) (by omega)
    linarith
  have h : b * ((A + (1 - a.β₁) * b) / (1 - a.β₁ ^ (t + 1)) / D - (A + (1 - a.β₁) * -b) / (1 - a.β₁ ^ (t + 1)) / D)
      = 2 * (1 - a.β₁) * (b * b) / ((1 - a.β₁ ^ (t + 1)) * D) := by
    field_simp
    ring
  rw [h]
  have := mul_self_pos.2 hb
  have : 0 < 1 - a.β₁ := by linarith
  positivity

/-- A nonnegative pseudo-Lipschitz function nonzero at one point has a positive Gaussian mean. -/
lemma integral_plx_pos {N : ℕ} {F : (Fin N → ℝ) → ℝ} (hF : Plx F) (hnn : ∀ ξ, 0 ≤ F ξ) {ξ₀ : Fin N → ℝ}
    (hne : F ξ₀ ≠ 0) : 0 < ∫ ξ, F ξ ∂(stdPi N) := by
  have := isOpenPosMeasure_stdPi N
  obtain ⟨_, _, hpl⟩ := hF.pl
  exact integral_pos_of_integrable_nonneg_nonzero hpl.continuous (by simpa using integrable_mul_plx hF (plx_const 1))
    hnn hne

variable {S d : ℕ} {c : Cfg S d} {T : ℕ}

variable (c T)

/-- The Cholesky factor L of the limit Gram matrix of the inputs. -/
abbrev cK : ℕ → ℕ → ℝ := cholRec (cls (aMat S d T) (aTr S d))
  (GenX.gramG (aMat S d T) (aTr S d) (fun _ => 1) (idealPhi c (Ostar c T)) (K S d T) (pTh c T (K S d T)))

/-- The covariance E[ξ_t x̃^k] of a coordinate with a limit input. -/
abbrev cxK (k t : ℕ) : ℝ :=
  GenX.cxU (aMat S d T) (aTr S d) (fun _ => 1) (idealPhi c (Ostar c T)) (idealPsi c (Ostar c T)) (K S d T) (K S d T) k t

/-- The Gram-Schmidt direction dir_t of the limit row. -/
abbrev dirK (ξ : Fin (K S d T) → ℝ) (t : ℕ) : ℝ :=
  sg (GenX.stG (aMat S d T) (aTr S d) (fun _ => 1) (idealPhi c (Ostar c T)) (K S d T) (pTh c T (K S d T)) ξ) 1 t

variable {c T}

/-- **The limit G-var row**: Z_k = Σ_j L_kj ξ_j + Σ_(t<k, opposite class) E[ξ_t x̃^k] dir_t. -/
lemma row_chol (hc : Reg c) {k : ℕ} (hk : k < K S d T) (ξ : Fin (K S d T) → ℝ) :
    pRow c T (K S d T) ξ k = ∑ j : Fin (K S d T), cK c T k j * ξ j
      + ∑ t : Fin k, if cls (aMat S d T) (aTr S d) t = oppClass (aMat S d T) (aTr S d) k then
          cxK c T k t * dirK c T ξ t else 0 := by
  have hφ := jointPL_idealPhi hc (outerPL_star T hc)
  have hpg : ∀ s ≤ k, GenX.pg (pTh c T (K S d T)) 0 k s = cK c T k s := fun s hs => GenX.pg_star_chol _ _ _ _ (GenX.GramCont.of_jointPL hφ) hk hs
  simp only [eg, hk, ↓reduceDIte]
  rw [GenX.zG_decomp _ _ _ _ _ hφ le_rfl hk]
  congr 1
  rw [GenX.sum_fin_lt hk.le (fun s => if cls (aMat S d T) (aTr S d) s = cls (aMat S d T) (aTr S d) k then
    GenX.pg (pTh c T (K S d T)) 0 k s * eg ξ s else 0), hpg k le_rfl]
  have hdiag : cK c T k k * eg ξ k = ∑ j : Fin (K S d T), if (j : ℕ) = k then cK c T k j * ξ j else 0 := by
    rw [sum_eq_single ⟨k, hk⟩ (fun j _ hj => ite_eq_right fun h => hj (Fin.ext h)) (by simp)]
    simp [eg, hk]
  rw [hdiag, ← sum_add_distrib]
  refine sum_congr rfl fun j _ => ?_
  rcases lt_trichotomy (j : ℕ) k with h | h | h
  · simp only [h, ↓reduceIte, h.ne, add_zero, eg, j.isLt, ↓reduceDIte, Fin.eta]
    split_ifs with hcl
    · rw [hpg j h.le]
    · rw [show cK c T k j = 0 from cholRec_lt_ne _ _ h hcl, zero_mul]
  · simp only [h, lt_irrefl, ↓reduceIte, zero_add]
  · simp only [not_lt.2 h.le, h.ne', ↓reduceIte, add_zero, show cK c T k j = 0 from cholRec_gt _ _ h, zero_mul]

/-! ### The opposite classes -/

lemma opp_fw {t : ℕ} (ht : t < K S d T) (μ : Fin 3) (q : Fin S) :
    ¬ cls (aMat S d T) (aTr S d) t = oppClass (aMat S d T) (aTr S d) (idx (.fw μ q : Slot S d)) := fun h => by
  obtain ⟨hm, htr⟩ := (cls_eq_opp_iff _ _).1 h
  rw [aMat_fw] at hm
  obtain ⟨μ', p, rfl⟩ := fw_of_aMat ht (by rw [hm]; exact μ.isLt)
  exact htr (by rw [aTr_fw, aTr_fw])

lemma opp_fo {t t' : ℕ} {p : Fin S} (ht : t < K S d T)
    (h : cls (aMat S d T) (aTr S d) t = oppClass (aMat S d T) (aTr S d) (idx (.fo t' p : Slot S d))) :
    ∃ r, t = idx (.bo r : Slot S d) := by
  obtain ⟨hm, htr⟩ := (cls_eq_opp_iff _ _).1 h
  rw [aMat_fo] at hm
  rcases WO_of_aMat ht (congrArg Fin.val hm) with ⟨r, q, rfl⟩ | h'
  · exact absurd (by rw [aTr_fo, aTr_fo]) htr
  · exact h'

lemma opp_bo {t r : ℕ} (ht : t < K S d T)
    (h : cls (aMat S d T) (aTr S d) t = oppClass (aMat S d T) (aTr S d) (idx (.bo r : Slot S d))) :
    ∃ (t' : ℕ) (p : Fin S), t = idx (.fo t' p : Slot S d) := by
  obtain ⟨hm, htr⟩ := (cls_eq_opp_iff _ _).1 h
  rw [aMat_bo] at hm
  rcases WO_of_aMat ht (congrArg Fin.val hm) with h' | ⟨r', rfl⟩
  · exact h'
  · exact absurd (by rw [aTr_bo, aTr_bo]) htr

/-! ### The rows of the first uses -/

lemma bo0_lt (hT : 1 ≤ T) : idx (.bo 0 : Slot S d) < K S d T := idx_lt_base_of (by simp only [Slot.major]; omega)

lemma fo0_lt (p : Fin S) : idx (.fo 0 p : Slot S d) < K S d T := idx_lt_base_of (by simp only [Slot.major]; omega)

lemma fo10_lt [NeZero S] (hT : 1 ≤ T) : idx (.fo 1 0 : Slot S d) < K S d T :=
  idx_lt_base_of (by simp only [Slot.major]; omega)

/-- The limit input of the transposed use at step 0 is the readout coordinate: v_0 = ξ_rd. -/
lemma inp_bo0 {u : ℕ} (hu : idx (.bo 0 : Slot S d) ≤ u) (ξ : Fin u → ℝ) :
    inpM (fun _ => 1) (idealPhi c (Ostar c T)) (pTh c T u) u (idx (.bo 0 : Slot S d))
      (GenX.zG (aMat S d T) (aTr S d) (fun _ => 1) (idealPhi c (Ostar c T)) u (pTh c T u) ξ)
      = ξ ⟨idx (.rd : Slot S d), (idx_lt_idx (by simp [Slot.major])).trans_le hu⟩ := by
  rw [inp_stage c T hu]
  simp only [phiRow, dec_idx, phiSlot, vR, Finset.univ_eq_empty, Finset.sum_empty, mul_zero, sub_zero]
  exact row_init (s0 := .rd) rfl _ ξ

variable (T) in
/-- The readout coordinate of the limit row. -/
abbrev rdK : Fin (K S d T) := ⟨idx (.rd : Slot S d), idx_lt_base_of (by simp [Slot.major])⟩

lemma fw_lt (μ : Fin 3) (q : Fin S) : idx (.fw μ q : Slot S d) < K S d T :=
  idx_lt_base_of (by simp only [Slot.major]; omega)

/-- The W_Q, W_K, W_V rows are linear: Z = Σ_j L_kj ξ_j. -/
lemma row_fw (hc : Reg c) (μ : Fin 3) (q : Fin S) (ξ : Fin (K S d T) → ℝ) :
    pRow c T (K S d T) ξ (idx (.fw μ q : Slot S d))
      = ∑ j : Fin (K S d T), cK c T (idx (.fw μ q : Slot S d)) j * ξ j := by
  rw [row_chol hc (fw_lt μ q), add_eq_left]
  exact sum_eq_zero fun t _ => ite_eq_right (opp_fw (t.isLt.trans (fw_lt μ q)) μ q)

/-- The step-0 W_O rows are linear. -/
lemma row_fo0 (hc : Reg c) (p : Fin S) (ξ : Fin (K S d T) → ℝ) :
    pRow c T (K S d T) ξ (idx (.fo 0 p : Slot S d))
      = ∑ j : Fin (K S d T), cK c T (idx (.fo 0 p : Slot S d)) j * ξ j := by
  have hk := fo0_lt (d := d) (T := T) p
  rw [row_chol hc hk, add_eq_left]
  refine sum_eq_zero fun t _ => ite_eq_right fun h => ?_
  obtain ⟨r, hr⟩ := opp_fo (t.isLt.trans hk) h
  exact absurd (hr ▸ t.isLt) (not_lt.2 (idx_lt_idx (by simp only [Slot.major]; omega)).le)

/-- E[ξ_j v_0] = 0 off the readout coordinate. -/
lemma cxK_bo0 (hT : 1 ≤ T) {j : ℕ} (hj : j < K S d T) (hne : j ≠ idx (.rd : Slot S d)) :
    cxK c T (idx (.bo 0 : Slot S d)) j = 0 := by
  unfold cxK GenX.cxU
  simp_rw [inp_bo0 (bo0_lt hT).le, eg_fin _ hj]
  rw [integral_coord_mul, ite_eq_right fun h => hne (congrArg Fin.val h)]

/-- dir_(bo 0) = λ v_0. -/
lemma dir_bo0 (hc : Reg c) (hT : 1 ≤ T) (ξ : Fin (K S d T) → ℝ) :
    dirK c T ξ (idx (.bo 0 : Slot S d))
      = GenX.pg (pTh c T (K S d T)) 3 (idx (.bo 0 : Slot S d)) (idx (.bo 0 : Slot S d))
      * ξ (rdK T) := by
  unfold dirK
  rw [sg_eq_lam_resU _ _ _ _ _ (jointPL_idealPhi hc (outerPL_star T hc)) (bo0_lt hT)]
  unfold resU
  rw [inp_bo0 (bo0_lt hT).le]
  congr 1
  rw [sub_eq_self]
  refine sum_eq_zero fun v _ => ite_eq_right fun h => ?_
  obtain ⟨r, hr, -⟩ := cls_bo (bo0_lt hT) v.isLt h
  omega

/-- **The step-0 transposed row is its own coordinate**: v̂_0 = L ξ_(bo 0) (E[ξ_(fo 0 p) v_0] = 0). -/
lemma row_bo0 (hc : Reg c) (hT : 1 ≤ T) (ξ : Fin (K S d T) → ℝ) :
    pRow c T (K S d T) ξ (idx (.bo 0 : Slot S d))
      = cK c T (idx (.bo 0 : Slot S d)) (idx (.bo 0 : Slot S d)) * ξ ⟨_, bo0_lt hT⟩ := by
  rw [row_chol hc (bo0_lt hT)]
  have h2 : (∑ t : Fin (idx (.bo 0 : Slot S d)), if cls (aMat S d T) (aTr S d) t
      = oppClass (aMat S d T) (aTr S d) (idx (.bo 0 : Slot S d)) then cxK c T (idx (.bo 0 : Slot S d)) t
        * dirK c T ξ t else 0) = 0 := sum_eq_zero fun t _ => by
    split_ifs with h
    · obtain ⟨t', p, ht⟩ := opp_bo (t.isLt.trans (bo0_lt hT)) h
      rw [cxK_bo0 hT (t.isLt.trans (bo0_lt hT)) (by rw [ht]; exact fun e => by simpa using idx_inj e), zero_mul]
    · rfl
  rw [h2, add_zero, sum_eq_single (⟨_, bo0_lt hT⟩ : Fin (K S d T)) (fun j _ hj => ?_) (by simp)]
  have hj' : (j : ℕ) ≠ idx (.bo 0 : Slot S d) := fun e => hj (Fin.ext e)
  rcases lt_or_gt_of_ne hj' with h | h
  · by_cases hcl : cls (aMat S d T) (aTr S d) j = cls (aMat S d T) (aTr S d) (idx (.bo 0 : Slot S d))
    · obtain ⟨r, hr, -⟩ := cls_bo (bo0_lt hT) h hcl
      omega
    · rw [show cK c T _ j = 0 from cholRec_lt_ne _ _ h hcl, zero_mul]
  · rw [show cK c T _ j = 0 from cholRec_gt _ _ h, zero_mul]

/-- **The step-1 forward row at position 0**: Ŷ_10 = Σ_j L_j ξ_j + E[ξ_(bo 0) A_10] λ v_0 (one Onsager term). -/
lemma row_fo10 [NeZero S] (hc : Reg c) (hT : 1 ≤ T) (ξ : Fin (K S d T) → ℝ) :
    pRow c T (K S d T) ξ (idx (.fo 1 0 : Slot S d)) = ∑ j : Fin (K S d T), cK c T (idx (.fo 1 0 : Slot S d)) j * ξ j
      + cxK c T (idx (.fo 1 0 : Slot S d)) (idx (.bo 0 : Slot S d))
        * GenX.pg (pTh c T (K S d T)) 3 (idx (.bo 0 : Slot S d)) (idx (.bo 0 : Slot S d)) * ξ (rdK T) := by
  have hlt : idx (.bo 0 : Slot S d) < idx (.fo 1 0 : Slot S d) := idx_lt_idx (by simp only [Slot.major]; omega)
  rw [row_chol hc (fo10_lt hT), sum_eq_single (⟨_, hlt⟩ : Fin (idx (.fo 1 0 : Slot S d))) (fun t _ ht => ?_) (by simp),
    ite_eq_left (by rw [cls_eq_opp_iff, aMat_bo, aMat_fo, aTr_bo, aTr_fo]; simp), dir_bo0 hc hT, mul_assoc]
  refine ite_eq_right fun h => ht (Fin.ext ?_)
  obtain ⟨r, hr⟩ := opp_fo (t.isLt.trans (fo10_lt hT)) h
  have := t.isLt
  rw [hr] at this ⊢
  obtain rfl : r = 0 := by
    by_contra h0
    exact absurd this (not_lt.2 (idx_lt_idx (by simp only [Slot.major]; omega)).le)
  rfl

/-! ### The limit inputs and their Gram matrix -/

/-- Row 0 of a causal softmax attends to itself only. -/
lemma causalSoftmaxRow_zero_self {p₀ : Fin S} (h₀ : (p₀ : ℕ) = 0) (s : Fin S → ℝ) : causalSoftmaxRow p₀ s p₀ = 1 := by
  have h := sum_causal_zero h₀ s fun _ => 1
  simp only [mul_one, causalSoftmaxRow_sum] at h
  exact h.symm

variable (c T) in
/-- The step-0 limit W_V coefficients κ_q = Σ_p P_0,pq ℓ'_p(f_0p). -/
abbrev kap0 : Fin S → ℝ := kapW c (pMom c T (K S d T)) 0

/-- **The limit input A_10 = V_00 − η λ_0 g(v̂_0)**. -/
lemma inp_fo10 [NeZero S] (hc : Reg c) (hT : 1 ≤ T) (ξ : Fin (K S d T) → ℝ) :
    inpM (fun _ => 1) (idealPhi c (Ostar c T)) (pTh c T (K S d T)) (K S d T) (idx (.fo 1 0 : Slot S d))
      (GenX.zG (aMat S d T) (aTr S d) (fun _ => 1) (idealPhi c (Ostar c T)) (K S d T) (pTh c T (K S d T)) ξ)
      = pRow c T (K S d T) ξ (idx (.fw 2 0 : Slot S d)) - c.adam.η * (lam c (kap0 c T) 0
        * gStep c T (kap0 c T) (pRow c T (K S d T) ξ (idx (.bo 0 : Slot S d)))) := by
  rw [inp_fo1 c T 0 (fo10_lt hT).le, sum_causal_zero (Fin.val_zero S), causalSoftmaxRow_zero_self (Fin.val_zero S),
    one_mul, Ostar_prop hc]

variable (c T) in
/-- The limit Gram matrix of the inputs. -/
abbrev gK : ℕ → ℕ → ℝ :=
  GenX.gramG (aMat S d T) (aTr S d) (fun _ => 1) (idealPhi c (Ostar c T)) (K S d T) (pTh c T (K S d T))

lemma cK_diag_ne (hc : Reg c) {a : ℕ} (ha : a < K S d T) (hp : pPiv c T a) : cK c T a a ≠ 0 := by
  have hφ := jointPL_idealPhi hc (outerPL_star T hc)
  unfold cK
  rw [← GenX.pg_star_chol _ _ _ _ (GenX.GramCont.of_jointPL hφ) ha le_rfl]
  exact slope_ne hφ ha hp

/-- **The Cholesky identity** Σ_j L_aj L_bj = Γ_ab within a class of nonzero pivots. -/
lemma cK_inner (hc : Reg c) {a b : ℕ} (ha : a < K S d T) (hb : b < K S d T)
    (hcl : cls (aMat S d T) (aTr S d) a = cls (aMat S d T) (aTr S d) b) (hp : pPiv c T (min a b)) :
    ∑ j : Fin (K S d T), cK c T a j * cK c T b j = gK c T a b := by
  have hsym : gK c T b a = gK c T a b := by
    unfold gK GenX.gramG
    simp_rw [mul_comm]
  unfold cK gK at *
  rcases lt_trichotomy a b with h | rfl | h
  · rw [min_eq_left h.le] at hp
    rw [← hsym, ← cholRec_inner_offdiag _ _ h hb hcl (cK_diag_ne hc ha hp)]
    exact sum_congr rfl fun _ _ => mul_comm _ _
  · refine cholRec_inner_diag _ _ ha ?_
    by_contra hr
    refine cK_diag_ne hc ha (by rwa [min_self] at hp) ?_
    unfold cK
    rw [cholRec_diag, Real.sqrt_eq_zero'.2 (not_le.1 hr).le]
  · rw [min_eq_right h.le] at hp
    exact cholRec_inner_offdiag _ _ h ha hcl.symm (cK_diag_ne hc hb hp)

/-- The limit input of the W_μ use at q is the token H_q. -/
lemma inp_fw (μ : Fin 3) (q : Fin S) (ξ : Fin (K S d T) → ℝ) :
    inpM (fun _ => 1) (idealPhi c (Ostar c T)) (pTh c T (K S d T)) (K S d T) (idx (.fw μ q : Slot S d))
      (GenX.zG (aMat S d T) (aTr S d) (fun _ => 1) (idealPhi c (Ostar c T)) (K S d T) (pTh c T (K S d T)) ξ)
      = hTok c T q ξ := by
  rw [inp_stage c T (fw_lt μ q).le]
  simp only [phiRow, dec_idx, phiSlot, hR, hTok, eTok]
  exact sum_congr rfl fun b _ => by rw [row_init (s0 := .emb b) rfl]

/-- **The W_V rows have the token Gram matrix**: Σ_j L_(V_a) j L_(V_b) j = ⟨x_a, x_b⟩. -/
lemma inner_fw (hc : Reg c) (hx : LinearIndependent ℝ c.x) (a b : Fin S) :
    ∑ j : Fin (K S d T), cK c T (idx (.fw 2 a : Slot S d)) j * cK c T (idx (.fw 2 b : Slot S d)) j
      = ∑ e, c.x a e * c.x b e := by
  rw [cK_inner hc (fw_lt 2 a) (fw_lt 2 b) ((cls_eq_iff _ _).2 ⟨by rw [aMat_fw, aMat_fw], by rw [aTr_fw, aTr_fw]⟩)
    (by rcases min_choice (idx (.fw 2 a : Slot S d)) (idx (.fw 2 b : Slot S d)) with h | h <;> rw [h] <;>
      exact pivot_fw T hc hx 2 _)]
  unfold gK GenX.gramG
  simp_rw [inp_fw]
  exact integral_lin_mul_lin (emb_inj T) _ _

/-! ### Odd functions of the transposed coordinate -/

lemma gStep_neg (κ : Fin S → ℝ) (y : ℝ) : gStep c T κ (-y) = -gStep c T κ y := by
  unfold gStep
  rw [← integral_neg]
  refine integral_congr_ae (Filter.Eventually.of_forall fun ξ => ?_)
  simp only [neg_mul]
  rw [AdamMlp.adS_neg c.adam (fun _ : Fin 1 => y * cTok c T κ ξ), neg_mul]

lemma plx_inpK (hc : Reg c) (a : ℕ) : Plx fun ξ => inpM (fun _ => 1) (idealPhi c (Ostar c T)) (pTh c T (K S d T))
    (K S d T) a
    (GenX.zG (aMat S d T) (aTr S d) (fun _ => 1) (idealPhi c (Ostar c T)) (K S d T) (pTh c T (K S d T)) ξ) := by
  obtain ⟨L, p, hpl⟩ := LocPL.pl_at
    (GenX.locPL_inp_zGM _ _ _ _ (jointPL_idealPhi hc (outerPL_star T hc)) (pTh c T (K S d T)) a)
  exact LocPL.of_pl hpl

/-- The W_V rows do not read the transposed coordinate. -/
lemma row_fw_flip (hc : Reg c) (hT : 1 ≤ T) (μ : Fin 3) (q : Fin S) (ξ : Fin (K S d T) → ℝ) :
    pRow c T (K S d T) (flipA {⟨_, bo0_lt hT⟩} ξ) (idx (.fw μ q : Slot S d))
      = pRow c T (K S d T) ξ (idx (.fw μ q : Slot S d)) := by
  rw [row_fw hc, row_fw hc]
  exact lin_flipA _ (cholRec_gt _ _ (idx_lt_idx (by simp only [Slot.major]; omega))) ξ

/-- **The W_V correction of A_10 is odd in the transposed coordinate**: E[F (V_00 − A_10)] = 0 for F even in it. -/
lemma int_corr_zero [NeZero S] (hc : Reg c) (hT : 1 ≤ T) {F : (Fin (K S d T) → ℝ) → ℝ} (hF : Continuous F)
    (hev : ∀ ξ, F (flipA {⟨_, bo0_lt hT⟩} ξ) = F ξ) :
    ∫ ξ, F ξ * (pRow c T (K S d T) ξ (idx (.fw 2 0 : Slot S d)) - inpM (fun _ => 1) (idealPhi c (Ostar c T))
      (pTh c T (K S d T)) (K S d T) (idx (.fo 1 0 : Slot S d))
      (GenX.zG (aMat S d T) (aTr S d) (fun _ => 1) (idealPhi c (Ostar c T)) (K S d T) (pTh c T (K S d T)) ξ))
      ∂(stdPi (K S d T)) = 0 := by
  obtain ⟨_, _, hV⟩ := (plx_pRow hc (T := T) (K S d T) (idx (.fw 2 0 : Slot S d))).pl
  obtain ⟨_, _, hA⟩ := (plx_inpK hc (T := T) (idx (.fo 1 0 : Slot S d))).pl
  refine integral_odd_zero {⟨_, bo0_lt hT⟩} (hF.mul (hV.continuous.sub hA.continuous)) fun ξ => ?_
  rw [hev, inp_fo10 hc hT, inp_fo10 hc hT, row_fw_flip hc hT, row_bo0 hc hT, row_bo0 hc hT]
  simp only [flipA, mem_singleton, ↓reduceIte, mul_neg, gStep_neg]
  ring

/-- E[V_0a V_0b] = ⟨x_a, x_b⟩. -/
lemma int_fw_fw (hc : Reg c) (hx : LinearIndependent ℝ c.x) (a b : Fin S) :
    ∫ ξ, pRow c T (K S d T) ξ (idx (.fw 2 a : Slot S d)) * pRow c T (K S d T) ξ (idx (.fw 2 b : Slot S d))
      ∂(stdPi (K S d T)) = ∑ e, c.x a e * c.x b e := by
  simp_rw [row_fw hc]
  exact (integral_lin_mul_lin (e := id) Function.injective_id _ _).trans (inner_fw hc hx a b)

/-- **The Gram entry of A_10 with A_0p**: E[A_10 A_0p] = Σ_q P_0,pq ⟨x_0, x_q⟩. -/
lemma gK_fo10_fo0 [NeZero S] (hc : Reg c) (hx : LinearIndependent ℝ c.x) (hT : 1 ≤ T) (p : Fin S) :
    gK c T (idx (.fo 1 0 : Slot S d)) (idx (.fo 0 p : Slot S d)) = ∑ q, causalSoftmaxRow p
      (fun k => pMom c T (K S d T) (idx (.sc 0 p k : Slot S d))) q * ∑ e, c.x 0 e * c.x q e := by
  set A : (Fin (K S d T) → ℝ) → ℝ := fun ξ => inpM (fun _ => 1) (idealPhi c (Ostar c T)) (pTh c T (K S d T)) (K S d T)
    (idx (.fo 1 0 : Slot S d)) (GenX.zG (aMat S d T) (aTr S d) (fun _ => 1) (idealPhi c (Ostar c T)) (K S d T)
      (pTh c T (K S d T)) ξ)
  set V : Fin S → (Fin (K S d T) → ℝ) → ℝ := fun q ξ => pRow c T (K S d T) ξ (idx (.fw 2 q : Slot S d))
  have hA : Plx A := plx_inpK hc _
  have hV : ∀ q, Plx (V q) := fun q => plx_pRow hc _ _
  have hAV : ∀ q, ∫ ξ, A ξ * V q ξ ∂(stdPi (K S d T)) = ∑ e, c.x 0 e * c.x q e := fun q => by
    have h0 := int_corr_zero hc hT (F := V q) ((hV q).pl.choose_spec.choose_spec.continuous)
      fun ξ => row_fw_flip hc hT 2 q ξ
    have hs : ∀ ξ, A ξ * V q ξ = V 0 ξ * V q ξ - V q ξ * (V 0 ξ - A ξ) := fun ξ => by ring
    simp_rw [hs]
    rw [integral_sub (integrable_mul_plx (hV 0) (hV q)) (integrable_mul_plx (hV q) ((hV 0).sub hA)), h0, sub_zero,
      int_fw_fw hc hx]
  unfold gK GenX.gramG
  simp_rw [inp_fo0_rows c T p (fo0_lt p).le]
  have hs : ∀ ξ, A ξ * ∑ q, causalSoftmaxRow p (fun k => pMom c T (K S d T) (idx (.sc 0 p k : Slot S d))) q * V q ξ
      = ∑ q, causalSoftmaxRow p (fun k => pMom c T (K S d T) (idx (.sc 0 p k : Slot S d))) q * (A ξ * V q ξ) :=
    fun ξ => by
      rw [mul_sum]
      exact sum_congr rfl fun _ _ => by ring
  change ∫ ξ, A ξ * ∑ q, _ * V q ξ ∂(stdPi (K S d T)) = _
  rw [integral_congr_ae (Filter.Eventually.of_forall hs),
    integral_finsetSum _ fun q _ => (integrable_mul_plx hA (hV q)).const_mul _]
  exact sum_congr rfl fun q _ => by rw [integral_const_mul, hAV q]

/-! ### The step-1 W_O event at position 0 -/

variable (c T) in
lemma mStar_eq : mStar c T (Ostar c T) = pMom c T (K S d T) := funext fun b => by
  by_cases hb : b < K S d T
  · exact (pMom_mStar le_rfl b hb).symm
  · simp [mStar, pMom, eg, hb, GenX.pg]

variable (c T) in
/-- **The step-1 W_O outer functions**: G_q(a) = E[ψ(Σ_p a_p A_0p) A_1q]. -/
lemma Ostar_fwdO (q : Fin S) (a : Fin (1 * S) → ℝ) :
    Ostar c T (.fwd 3 q) 1 a = ∫ ξ, AdamMlp.adS c.adam (fun _ : Fin 1 =>
      ∑ p, a (finProdFinEquiv (0, p)) * aR c (uStar c T (Ostar c T) ξ) (zStar c T (Ostar c T) ξ) 0 p)
        * aR c (uStar c T (Ostar c T) ξ) (zStar c T (Ostar c T) ξ) 1 q ∂(stdPi (K S d T)) := by
  rw [consistent_star c T]
  unfold Form Outer.outerLim
  refine integral_congr_ae (Filter.Eventually.of_forall fun ξ => ?_)
  simp only [Q, PhiRow, embA_iA, oRow_iB, oRow_iC, sHist, sCur, rgt_three, Uf, Fin.sum_univ_one, rankSMap, blockOf,
    unflat_pair]
  congr 2
  funext r
  obtain ⟨_ | r, hr⟩ := r
  · rfl
  · simp at hr

/-- The limit inputs of the W_O uses on the limit row. -/
lemma aR_star {t : ℕ} (p : Fin S) (ht : idx (.fo t p : Slot S d) ≤ K S d T) (ξ : Fin (K S d T) → ℝ) :
    aR c (uStar c T (Ostar c T) ξ) (zStar c T (Ostar c T) ξ) t p = inpM (fun _ => 1) (idealPhi c (Ostar c T))
      (pTh c T (K S d T)) (K S d T) (idx (.fo t p : Slot S d))
      (GenX.zG (aMat S d T) (aTr S d) (fun _ => 1) (idealPhi c (Ostar c T)) (K S d T) (pTh c T (K S d T)) ξ) := by
  rw [inp_stage c T ht, zStar, mStar_eq]
  simp only [phiRow, dec_idx, phiSlot]
  rfl

/-- The coefficients of Σ_q α_q V_0q. -/
def cV (α : Fin S → ℝ) (j : ℕ) : ℝ := ∑ q, α q * cK c T (idx (.fw 2 q : Slot S d)) j

lemma row_fw_comb (hc : Reg c) (α : Fin S → ℝ) (ξ : Fin (K S d T) → ℝ) :
    ∑ q, α q * pRow c T (K S d T) ξ (idx (.fw 2 q : Slot S d))
      = ∑ j : Fin (K S d T), cV (c := c) (T := T) α j * ξ j := by
  simp only [row_fw hc, cV, mul_sum, sum_mul]
  rw [sum_comm]
  exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring

/-- ⟨Σ_q α_q V_0q, Σ_q β_q V_0q⟩ = ⟨k_α, k_β⟩ on the coefficients. -/
lemma inner_cV (hc : Reg c) (hx : LinearIndependent ℝ c.x) (α β : Fin S → ℝ) :
    ∑ j : Fin (K S d T), cV (c := c) (T := T) α j * cV (c := c) (T := T) β j = ∑ e, kTok c α e * kTok c β e := by
  have h : ∀ j : Fin (K S d T), cV (c := c) (T := T) α j * cV (c := c) (T := T) β j = ∑ q, ∑ q', α q * β q'
      * (cK c T (idx (.fw 2 q : Slot S d)) j * cK c T (idx (.fw 2 q' : Slot S d)) j) := fun j => by
    rw [cV, cV, sum_mul_sum]
    exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring
  have e1 : ∑ j : Fin (K S d T), cV (c := c) (T := T) α j * cV (c := c) (T := T) β j = ∑ q, ∑ q', α q * β q'
      * ∑ j : Fin (K S d T), cK c T (idx (.fw 2 q : Slot S d)) j * cK c T (idx (.fw 2 q' : Slot S d)) j := by
    simp_rw [h, mul_sum]
    rw [Finset.sum_comm]
    exact sum_congr rfl fun _ _ => Finset.sum_comm
  have e2 : ∑ e, kTok c α e * kTok c β e = ∑ q, ∑ q', α q * β q' * ∑ e, c.x q e * c.x q' e := by
    simp_rw [kTok, sum_mul_sum, mul_sum]
    rw [Finset.sum_comm]
    refine sum_congr rfl fun _ _ => ?_
    rw [Finset.sum_comm]
    exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring
  rw [e1, e2]
  simp_rw [inner_fw hc hx]

variable (c T) in
/-- The step-0 limit loss derivatives ℓ'_p(f_0p). -/
abbrev dl0 (p : Fin S) : ℝ := c.dl p (pMom c T (K S d T) (idx (.fm 0 p : Slot S d)))

/-- Σ_p ℓ'_p(f_0p) A_0p = Σ_q κ_q V_0q. -/
lemma sum_inp_fo0 (ξ : Fin (K S d T) → ℝ) :
    ∑ p, dl0 c T p * inpM (fun _ => 1) (idealPhi c (Ostar c T)) (pTh c T (K S d T)) (K S d T) (idx (.fo 0 p : Slot S d))
      (GenX.zG (aMat S d T) (aTr S d) (fun _ => 1) (idealPhi c (Ostar c T)) (K S d T) (pTh c T (K S d T)) ξ)
      = ∑ q, kap0 c T q * pRow c T (K S d T) ξ (idx (.fw 2 q : Slot S d)) := by
  simp_rw [inp_fo0_rows c T _ (fo0_lt _).le, kapW, attnW, mul_sum, sum_mul]
  rw [sum_comm]
  exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring

lemma inner_cV_fw (hc : Reg c) (hx : LinearIndependent ℝ c.x) (α : Fin S → ℝ) (b : Fin S) :
    ∑ j : Fin (K S d T), cV (c := c) (T := T) α j * cK c T (idx (.fw 2 b : Slot S d)) j
      = ∑ e, kTok c α e * c.x b e := by
  have h1 : ∀ j : ℕ, cK c T (idx (.fw 2 b : Slot S d)) j = cV (c := c) (T := T) (Pi.single b 1) j := fun j => by
    simp [cV, Pi.single_apply]
  have h2 : ∀ e, c.x b e = kTok c (Pi.single b 1) e := fun e => by simp [kTok, Pi.single_apply]
  simp_rw [h1, h2]
  exact inner_cV hc hx α _

variable (c T) in
/-- U = Σ_q κ_q V_0q on the limit row. -/
abbrev uV (ξ : Fin (K S d T) → ℝ) : ℝ := ∑ q, kap0 c T q * pRow c T (K S d T) ξ (idx (.fw 2 q : Slot S d))

variable (c T) in
/-- g_V(y) = E[ψ(y U) U]. -/
def gV (y : ℝ) : ℝ := ∫ ξ, AdamMlp.adS c.adam (fun _ : Fin 1 => y * uV c T ξ) * uV c T ξ ∂(stdPi (K S d T))

lemma plx_uV (hc : Reg c) : Plx (uV c T) :=
  LocPL.finset_sum (F := fun q _ ξ => kap0 c T q * pRow c T (K S d T) ξ (idx (.fw 2 q : Slot S d))) _
    fun _ _ => (plx_const _).mul (plx_pRow hc _ _)

lemma plx_adS1 (hc : Reg c) {N : ℕ} {F : (Fin N → ℝ) → ℝ} (hF : Plx F) :
    Plx fun ξ => AdamMlp.adS c.adam (fun _ : Fin 1 => F ξ) := by
  obtain ⟨L, hL⟩ := adS_pl hc 1
  exact LocPL.comp_pl hL (F := fun _ _ ξ => F ξ) fun _ => hF

lemma continuous_adS1 (hc : Reg c) : Continuous fun x : ℝ => AdamMlp.adS c.adam (fun _ : Fin 1 => x) := by
  obtain ⟨L, hL⟩ := adS_pl hc 1
  exact hL.continuous.comp (continuous_pi fun _ => continuous_id)

/-- **The step-1 W_O event at position 0 reads the readout coordinate through g_V**:
    G_0((ℓ'_p(f_0p) y)_p) = λ_0 g_V(y). -/
lemma Ostar_fwdO_eq [NeZero S] (hc : Reg c) (hx : LinearIndependent ℝ c.x) (hT : 1 ≤ T) (y : ℝ) :
    Ostar c T (.fwd 3 0) 1 (fun k => dl0 c T (unflat k).2 * y) = lam c (kap0 c T) 0 * gV c T y := by
  set A : (Fin (K S d T) → ℝ) → ℝ := fun ξ => inpM (fun _ => 1) (idealPhi c (Ostar c T)) (pTh c T (K S d T)) (K S d T)
    (idx (.fo 1 0 : Slot S d)) (GenX.zG (aMat S d T) (aTr S d) (fun _ => 1) (idealPhi c (Ostar c T)) (K S d T)
      (pTh c T (K S d T)) ξ)
  set F : (Fin (K S d T) → ℝ) → ℝ := fun ξ => AdamMlp.adS c.adam (fun _ : Fin 1 => y * uV c T ξ)
  have hF : Plx F := plx_adS1 hc ((plx_const y).mul (plx_uV hc))
  have hA : Plx A := plx_inpK hc _
  have hV : Plx fun ξ => pRow c T (K S d T) ξ (idx (.fw 2 0 : Slot S d)) := plx_pRow hc _ _
  have h1 : ∀ ξ, AdamMlp.adS c.adam (fun _ : Fin 1 => ∑ p, dl0 c T p * y
      * aR c (uStar c T (Ostar c T) ξ) (zStar c T (Ostar c T) ξ) 0 p)
      * aR c (uStar c T (Ostar c T) ξ) (zStar c T (Ostar c T) ξ) 1 0
      = F ξ * pRow c T (K S d T) ξ (idx (.fw 2 0 : Slot S d))
        - F ξ * (pRow c T (K S d T) ξ (idx (.fw 2 0 : Slot S d)) - A ξ) := fun ξ => by
    have hU : ∑ p, dl0 c T p * y * aR c (uStar c T (Ostar c T) ξ) (zStar c T (Ostar c T) ξ) 0 p = y * uV c T ξ := by
      have hA0 := fun p => aR_star (c := c) p (fo0_lt p).le ξ
      simp_rw [hA0]
      rw [uV, ← sum_inp_fo0, mul_sum]
      exact sum_congr rfl fun _ _ => by ring
    rw [hU, aR_star _ (fo10_lt hT).le]
    ring
  rw [Ostar_fwdO]
  simp only [unflat_pair]
  simp_rw [h1]
  rw [integral_sub (integrable_mul_plx hF hV) (integrable_mul_plx hF (hV.sub hA)),
    int_corr_zero hc hT hF.pl.choose_spec.choose_spec.continuous fun ξ => by
      change AdamMlp.adS c.adam (fun _ : Fin 1 => y * uV c T (flipA _ ξ))
        = AdamMlp.adS c.adam (fun _ : Fin 1 => y * uV c T ξ)
      simp only [uV, row_fw_flip hc hT], sub_zero]
  have hlin : ∀ ξ, uV c T ξ = ∑ j : Fin (K S d T), cV (c := c) (T := T) (kap0 c T) j * ξ (id j) :=
    row_fw_comb hc (kap0 c T)
  simp_rw [F, hlin, row_fw hc 2 0]
  rw [gV]
  simp_rw [hlin]
  refine integral_proj_lin Function.injective_id ![fun j => cV (c := c) (T := T) (kap0 c T) j]
    (fun v => AdamMlp.adS c.adam (fun _ : Fin 1 => y * v 0))
    ((continuous_adS1 hc).comp (continuous_const.mul (continuous_apply 0))).measurable
    (by simpa only [Matrix.cons_val_zero, ← hlin] using hF) _ fun i => ?_
  rw [Subsingleton.elim i 0, Matrix.cons_val_zero, sum_mul_sub_smul, inner_cV_fw hc hx, inner_cV hc hx,
    ← sum_mul_sub_smul]
  exact kTok_perp (kap0 c T) 0

/-! ### The step-1 output at position 0 -/

lemma vR_one (u z : ℕ → ℝ) :
    vR c u z 1 = u (idx (.rd : Slot S d)) - c.adam.η * AdamMlp.adS c.adam (fun _ : Fin 1 => gvR c u z 0) := by
  simp only [vR, Fin.sum_univ_one]
  congr 2

variable (c T) in
/-- The coefficients of the step-0 readout gradient Σ_p ℓ'_p(f_0p) Ŷ_0p. -/
def cG (j : ℕ) : ℝ := ∑ p, dl0 c T p * cK c T (idx (.fo 0 p : Slot S d)) j

variable (c T) in
/-- The step-1 W_O event at position 0 as a function of the readout coordinate. -/
abbrev evO [NeZero S] (y : ℝ) : ℝ := Ostar c T (.fwd 3 0) 1 (fun k => dl0 c T (unflat k).2 * y)

/-- **The integrand of f*_10**: v_1 Y_10 = (v_0 − η ψ(G)) (Ŷ_10 − η G_0(v_0)), with v_0 = ξ_rd, G = Σ_j cG_j ξ_j
    and Ŷ_10 = Σ_j L_j ξ_j + C v_0. -/
lemma psi_fm10 [NeZero S] (hc : Reg c) (hT : 1 ≤ T) (ξ : Fin (K S d T) → ℝ) :
    psiSlot c (.fm 1 0) (uStar c T (Ostar c T) ξ) (zStar c T (Ostar c T) ξ)
      = (ξ (rdK T) - c.adam.η * AdamMlp.adS c.adam (fun _ : Fin 1 => ∑ j : Fin (K S d T), cG c T j * ξ j))
        * (∑ j : Fin (K S d T), cK c T (idx (.fo 1 0 : Slot S d)) j * ξ j
          + cxK c T (idx (.fo 1 0 : Slot S d)) (idx (.bo 0 : Slot S d))
            * GenX.pg (pTh c T (K S d T)) 3 (idx (.bo 0 : Slot S d)) (idx (.bo 0 : Slot S d)) * ξ (rdK T)
          - c.adam.η * evO c T (ξ (rdK T))) := by
  have hrd : pRow c T (K S d T) ξ (idx (.rd : Slot S d)) = ξ (rdK T) := row_init (s0 := .rd) rfl _ ξ
  have hv0 : vR c (pRow c T (K S d T) ξ) (idealZ c (Ostar c T) (pRow c T (K S d T) ξ) (pMom c T (K S d T))) 0
      = ξ (rdK T) := by
    simp [vR, hrd]
  have hg : gvR c (pRow c T (K S d T) ξ) (idealZ c (Ostar c T) (pRow c T (K S d T) ξ) (pMom c T (K S d T))) 0
      = ∑ j : Fin (K S d T), cG c T j * ξ j := by
    simp only [gvR, fR, yR, z_fm, z_zf0, mul_zero, sub_zero, row_fo0 hc, cG, sum_mul, mul_sum]
    rw [Finset.sum_comm]
    exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring
  have hz : idealZ c (Ostar c T) (pRow c T (K S d T) ξ) (pMom c T (K S d T)) (idx (.zf 3 1 0 : Slot S d))
      = evO c T (ξ (rdK T)) := by
    rw [z_zf]
    congr 1
    funext k
    simp only [oHist, lft_three, gyR, fR, z_fm, Fin.val_eq_zero, hv0]
  simp only [psiSlot, zStar, mStar_eq]
  rw [show uStar c T (Ostar c T) ξ = pRow c T (K S d T) ξ from rfl]
  simp only [yR, vR_one, hz, row_fo10 hc hT, hrd, hg]

/-! ### Signs -/

/-- x ψ(x) > 0 for x ≠ 0, ψ Adam's first step. -/
lemma adS1_mul_pos (hc : Reg c) (hβ0 : 0 ≤ c.adam.β₁) (hβ1 : c.adam.β₁ < 1) {x : ℝ} (hx : x ≠ 0) :
    0 < x * AdamMlp.adS c.adam (fun _ : Fin 1 => x) := by
  have e : ∀ b : ℝ, (fun r : Fin (0 + 1) => if (r : ℕ) = 0 then b else 0) = fun _ => b :=
    fun b => funext fun r => by simp
  have h := adS_flip_pos (t := 0) c.adam hβ0 hβ1 hc.εpos (fun _ => 0) hx
  rw [e, e, AdamMlp.adS_neg c.adam (fun _ : Fin 1 => x)] at h
  linarith

lemma adS1_mul_nonneg (hc : Reg c) (hβ0 : 0 ≤ c.adam.β₁) (hβ1 : c.adam.β₁ < 1) (x : ℝ) :
    0 ≤ x * AdamMlp.adS c.adam (fun _ : Fin 1 => x) := by
  rcases eq_or_ne x 0 with rfl | hx
  · rw [zero_mul]
  · exact (adS1_mul_pos hc hβ0 hβ1 hx).le

/-- E[ψ(y X) y X] ≥ 0. -/
lemma integral_adS1_mul_nonneg (hc : Reg c) (hβ0 : 0 ≤ c.adam.β₁) (hβ1 : c.adam.β₁ < 1) (y : ℝ)
    (X : (Fin (K S d T) → ℝ) → ℝ) :
    0 ≤ y * ∫ ξ, AdamMlp.adS c.adam (fun _ : Fin 1 => y * X ξ) * X ξ ∂(stdPi (K S d T)) := by
  rw [← integral_const_mul]
  refine integral_nonneg fun ξ => ?_
  rw [Pi.zero_apply, show y * (AdamMlp.adS c.adam (fun _ : Fin 1 => y * X ξ) * X ξ)
    = y * X ξ * AdamMlp.adS c.adam (fun _ : Fin 1 => y * X ξ) by ring]
  exact adS1_mul_nonneg hc hβ0 hβ1 _

lemma gV_neg (y : ℝ) : gV c T (-y) = -gV c T y := by
  unfold gV
  rw [← integral_neg]
  refine integral_congr_ae (Filter.Eventually.of_forall fun ξ => ?_)
  simp only [neg_mul]
  rw [AdamMlp.adS_neg c.adam (fun _ : Fin 1 => y * uV c T ξ), neg_mul]

/-! ### The vanishing cross terms -/

lemma cK_fo_rd (t : ℕ) (p : Fin S) : cK c T (idx (.fo t p : Slot S d)) (idx (.rd : Slot S d)) = 0 :=
  cholRec_lt_ne _ _ (idx_lt_idx (by simp only [Slot.major]; omega)) fun h => by
    have := congrArg Fin.val ((cls_eq_iff _ _).1 h).1
    rw [aMat_init T (s0 := .rd) rfl, aMat_fo, Fin.val_mk] at this
    omega

lemma cG_rd : cG c T (idx (.rd : Slot S d)) = 0 := sum_eq_zero fun p _ => by rw [cK_fo_rd, mul_zero]

/-! ### The Onsager coefficient and the Gaussian part of Ŷ_10 -/

/-- **The Onsager coefficient**: E[ξ_(bo 0) A_10] = −η λ_0 E[ξ_(bo 0) g(L ξ_(bo 0))]. -/
lemma cxK_fo10 [NeZero S] (hc : Reg c) (hT : 1 ≤ T) :
    cxK c T (idx (.fo 1 0 : Slot S d)) (idx (.bo 0 : Slot S d)) = -(c.adam.η * lam c (kap0 c T) 0
      * ∫ ξ, ξ ⟨_, bo0_lt hT⟩ * gStep c T (kap0 c T) (cK c T (idx (.bo 0 : Slot S d)) (idx (.bo 0 : Slot S d))
        * ξ ⟨_, bo0_lt hT⟩) ∂(stdPi (K S d T))) := by
  set A : (Fin (K S d T) → ℝ) → ℝ := fun ξ => inpM (fun _ => 1) (idealPhi c (Ostar c T)) (pTh c T (K S d T)) (K S d T)
    (idx (.fo 1 0 : Slot S d)) (GenX.zG (aMat S d T) (aTr S d) (fun _ => 1) (idealPhi c (Ostar c T)) (K S d T)
      (pTh c T (K S d T)) ξ)
  set V : (Fin (K S d T) → ℝ) → ℝ := fun ξ => pRow c T (K S d T) ξ (idx (.fw 2 0 : Slot S d))
  have hA : Plx A := plx_inpK hc _
  have hV : Plx V := plx_pRow hc _ _
  have hb : Plx fun ξ : Fin (K S d T) → ℝ => ξ ⟨_, bo0_lt hT⟩ := plx_coord _
  have h0 : ∫ ξ, ξ ⟨_, bo0_lt hT⟩ * V ξ ∂(stdPi (K S d T)) = 0 := by
    obtain ⟨_, _, hpl⟩ := hV.pl
    exact integral_coord_mul_eq_zero _ hpl fun ξ x =>
      row_update_lt ξ ⟨_, bo0_lt hT⟩ x (idx_lt_idx (by simp only [Slot.major]; omega))
  have hs : ∀ ξ, ξ ⟨_, bo0_lt hT⟩ * A ξ = ξ ⟨_, bo0_lt hT⟩ * V ξ - ξ ⟨_, bo0_lt hT⟩ * (V ξ - A ξ) := fun ξ => by ring
  have hd : ∀ ξ, ξ ⟨_, bo0_lt hT⟩ * (V ξ - A ξ) = c.adam.η * lam c (kap0 c T) 0 * (ξ ⟨_, bo0_lt hT⟩
      * gStep c T (kap0 c T) (cK c T (idx (.bo 0 : Slot S d)) (idx (.bo 0 : Slot S d)) * ξ ⟨_, bo0_lt hT⟩)) :=
    fun ξ => by
      simp only [A, V, inp_fo10 hc hT, row_bo0 hc hT]
      ring
  unfold cxK GenX.cxU
  simp_rw [eg_fin _ (bo0_lt hT)]
  change ∫ ξ, ξ ⟨_, bo0_lt hT⟩ * A ξ ∂(stdPi (K S d T)) = _
  simp_rw [hs]
  rw [integral_sub (integrable_mul_plx hb hV) (integrable_mul_plx hb (hV.sub hA)), h0, zero_sub]
  simp_rw [hd]
  rw [integral_const_mul]

/-- λ_(bo 0) = 1/L_(bo 0). -/
lemma lam_bo0 [NeZero S] (hc : Reg c) (hT : 1 ≤ T) :
    GenX.pg (pTh c T (K S d T)) 3 (idx (.bo 0 : Slot S d)) (idx (.bo 0 : Slot S d))
      = (cK c T (idx (.bo 0 : Slot S d)) (idx (.bo 0 : Slot S d)))⁻¹ := by
  have hφ := jointPL_idealPhi hc (outerPL_star T hc)
  rw [GenX.pg_star_lam _ _ _ _ _ hφ (bo0_lt hT), ite_eq_left ⟨idx (.fo 1 0 : Slot S d),
    mem_Ioo.2 ⟨idx_lt_idx (by simp only [Slot.major]; omega), fo10_lt hT⟩, by rw [aMat_fo, aMat_bo]⟩,
    GenX.pg_star_chol _ _ _ _ (GenX.GramCont.of_jointPL hφ) (bo0_lt hT) le_rfl]

/-- **The Gaussian part of Ŷ_10 against the step-0 readout gradient**: ⟨L_(fo 1 0), cG⟩ = ⟨x_0, k_0⟩. -/
lemma inner_cG [NeZero S] (hc : Reg c) (hx : LinearIndependent ℝ c.x) (hT : 1 ≤ T) :
    ∑ j : Fin (K S d T), cG c T j * cK c T (idx (.fo 1 0 : Slot S d)) j = ∑ e, c.x 0 e * kTok c (kap0 c T) e := by
  have h1 : ∀ p : Fin S, ∑ j : Fin (K S d T), cK c T (idx (.fo 1 0 : Slot S d)) j * cK c T (idx (.fo 0 p : Slot S d)) j
      = ∑ q, causalSoftmaxRow p (fun k => pMom c T (K S d T) (idx (.sc 0 p k : Slot S d))) q
        * ∑ e, c.x 0 e * c.x q e := fun p => by
    rw [cK_inner hc (fo10_lt hT) (fo0_lt p) (cls_fo_fo T 1 0 0 p)
      (by rw [min_eq_right (idx_lt_idx (by simp only [Slot.major]; omega)).le]; exact pivot_fo_init T hc hx p),
      gK_fo10_fo0 hc hx hT]
  calc ∑ j : Fin (K S d T), cG c T j * cK c T (idx (.fo 1 0 : Slot S d)) j
      = ∑ p, dl0 c T p * ∑ j : Fin (K S d T), cK c T (idx (.fo 1 0 : Slot S d)) j
          * cK c T (idx (.fo 0 p : Slot S d)) j := by
        simp only [cG, sum_mul, mul_sum]
        rw [Finset.sum_comm]
        exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring
    _ = ∑ p, dl0 c T p * ∑ q, causalSoftmaxRow p (fun k => pMom c T (K S d T) (idx (.sc 0 p k : Slot S d))) q
          * ∑ e, c.x 0 e * c.x q e := by simp_rw [h1]
    _ = _ := by
        simp only [kTok, kap0, kapW, attnW, mul_sum, sum_mul]
        conv_rhs => rw [Finset.sum_comm]
        conv_rhs => arg 2; ext q; rw [Finset.sum_comm]
        conv_lhs => rw [Finset.sum_comm]
        exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring

/-! ### The sign of f*_10 -/

/-- **The step-1 limit output at position 0 has the sign of −η⟨x_0, k_0⟩**, for every loss and every S ≥ 1:
    f*_10 = −η λ_0 (E[ξ g(L ξ)]/L + E[v_0 g_V(v_0)]) − η ⟨x_0, k_0⟩ E[ψ(G) G]/‖G‖², G = Σ_p ℓ'_p(f_0p) Ŷ_0p,
    from the Onsager term of Ŷ_10 (through the step-0 transposed use), the step-1 W_O event and the step-0 readout
    update; each term has the sign of −η⟨x_0, k_0⟩. -/
theorem out10_sign [NeZero S] (hc : Reg c) (hx : LinearIndependent ℝ c.x) (hβ0 : 0 ≤ c.adam.β₁)
    (hβ1 : c.adam.β₁ < 1) (hT : 1 ≤ T)
    (h : c.adam.η * ∑ b, c.x 0 b * kTok c (kapW c (mStar c T (Ostar c T)) 0) b ≠ 0) :
    c.adam.η * (∑ b, c.x 0 b * kTok c (kapW c (mStar c T (Ostar c T)) 0) b) * momLim c T (.fm 1 0) < 0 := by
  rw [mStar_eq] at h ⊢
  change c.adam.η * ∑ b, c.x 0 b * kTok c (kap0 c T) b ≠ 0 at h
  change c.adam.η * (∑ b, c.x 0 b * kTok c (kap0 c T) b) * momLim c T (.fm 1 0) < 0
  set X := ∑ b, c.x 0 b * kTok c (kap0 c T) b with hXdef
  set N := ∑ b, kTok c (kap0 c T) b * kTok c (kap0 c T) b
  set η := c.adam.η
  set bo : Fin (K S d T) := ⟨_, bo0_lt hT⟩
  set L := cK c T (idx (.bo 0 : Slot S d)) (idx (.bo 0 : Slot S d))
  set Q := ∑ j : Fin (K S d T), cG c T j * cG c T j
  set v : (Fin (K S d T) → ℝ) → ℝ := fun ξ => ξ (rdK T)
  set G : (Fin (K S d T) → ℝ) → ℝ := fun ξ => ∑ j : Fin (K S d T), cG c T j * ξ j
  set A : (Fin (K S d T) → ℝ) → ℝ := fun ξ => AdamMlp.adS c.adam (fun _ : Fin 1 => G ξ)
  set Lin : (Fin (K S d T) → ℝ) → ℝ := fun ξ => ∑ j : Fin (K S d T), cK c T (idx (.fo 1 0 : Slot S d)) j * ξ j
  set C := cxK c T (idx (.fo 1 0 : Slot S d)) (idx (.bo 0 : Slot S d))
    * GenX.pg (pTh c T (K S d T)) 3 (idx (.bo 0 : Slot S d)) (idx (.bo 0 : Slot S d))
  set Φ : (Fin (K S d T) → ℝ) → ℝ := fun ξ => evO c T (v ξ)
  have hv : Plx v := plx_coord _
  have hG : Plx G := plx_lin _
  have hA : Plx A := plx_adS1 hc hG
  have hLin : Plx Lin := plx_lin _
  have hΦ : Plx Φ := by
    obtain ⟨LΦ, hLΦ⟩ := outerPL_star T hc (.fwd 3 0) 1
    exact LocPL.comp_pl hLΦ (F := fun k _ ξ => dl0 c T (unflat k).2 * ξ (rdK T)) fun _ =>
      (plx_const _).mul (plx_coord _)
  -- the integrand
  have hf : momLim c T (.fm 1 0) = ∫ ξ, (v ξ * Lin ξ + C * (v ξ * v ξ) - η * (v ξ * Φ ξ) - η * (A ξ * Lin ξ)
      - η * C * (v ξ * A ξ) + η ^ 2 * (A ξ * Φ ξ)) ∂(stdPi (K S d T)) := by
    unfold momLim
    refine integral_congr_ae (Filter.Eventually.of_forall fun ξ => ?_)
    dsimp only
    rw [psi_fm10 hc hT]
    ring
  have j1 : Integrable (fun ξ => v ξ * Lin ξ) (stdPi (K S d T)) := integrable_mul_plx hv hLin
  have j2 : Integrable (fun ξ => v ξ * Lin ξ + C * (v ξ * v ξ)) (stdPi (K S d T)) :=
    j1.add ((integrable_mul_plx hv hv).const_mul C)
  have j3 : Integrable (fun ξ => v ξ * Lin ξ + C * (v ξ * v ξ) - η * (v ξ * Φ ξ)) (stdPi (K S d T)) :=
    j2.sub ((integrable_mul_plx hv hΦ).const_mul η)
  have j4 : Integrable (fun ξ => v ξ * Lin ξ + C * (v ξ * v ξ) - η * (v ξ * Φ ξ) - η * (A ξ * Lin ξ))
      (stdPi (K S d T)) := j3.sub ((integrable_mul_plx hA hLin).const_mul η)
  have j5 : Integrable (fun ξ => v ξ * Lin ξ + C * (v ξ * v ξ) - η * (v ξ * Φ ξ) - η * (A ξ * Lin ξ)
      - η * C * (v ξ * A ξ)) (stdPi (K S d T)) := j4.sub ((integrable_mul_plx hv hA).const_mul (η * C))
  rw [hf, integral_add j5 ((integrable_mul_plx hA hΦ).const_mul _),
    integral_sub j4 ((integrable_mul_plx hv hA).const_mul _),
    integral_sub j3 ((integrable_mul_plx hA hLin).const_mul _),
    integral_sub j2 ((integrable_mul_plx hv hΦ).const_mul _), integral_add j1 ((integrable_mul_plx hv hv).const_mul _),
    integral_const_mul, integral_const_mul, integral_const_mul, integral_const_mul, integral_const_mul]
  -- the vanishing terms
  have i1 : ∫ ξ, v ξ * Lin ξ ∂(stdPi (K S d T)) = 0 :=
    integral_coord_lin _ (cK_fo_rd 1 0) id hLin
  have i5 : ∫ ξ, v ξ * A ξ ∂(stdPi (K S d T)) = 0 :=
    integral_coord_lin _ cG_rd (fun x => AdamMlp.adS c.adam (fun _ : Fin 1 => x)) hA
  have i6 : ∫ ξ, A ξ * Φ ξ ∂(stdPi (K S d T)) = 0 := by
    obtain ⟨_, _, hpl⟩ := (hA.mul hΦ).pl
    refine integral_odd_zero {rdK T} hpl.continuous fun ξ => ?_
    have hG' : G (flipA {rdK T} ξ) = G ξ := lin_flipA _ cG_rd ξ
    simp only [A, Φ, v, hG', evO]
    rw [show flipA {rdK T} ξ (rdK T) = -ξ (rdK T) by simp [flipA], Ostar_fwdO_eq hc hx hT, Ostar_fwdO_eq hc hx hT,
      gV_neg]
    ring
  have i2 : ∫ ξ, v ξ * v ξ ∂(stdPi (K S d T)) = 1 := by
    rw [integral_coord_mul, ite_eq_left rfl]
  -- the surviving terms
  set E2 := ∫ ξ, v ξ * gV c T (v ξ) ∂(stdPi (K S d T))
  set E3 := ∫ ξ, A ξ * G ξ ∂(stdPi (K S d T))
  set E1 := ∫ ξ, ξ bo * gStep c T (kap0 c T) (L * ξ bo) ∂(stdPi (K S d T))
  have i3 : ∫ ξ, v ξ * Φ ξ ∂(stdPi (K S d T)) = lam c (kap0 c T) 0 * E2 := by
    simp only [Φ, evO, Ostar_fwdO_eq hc hx hT, E2]
    rw [← integral_const_mul]
    exact integral_congr_ae (Filter.Eventually.of_forall fun ξ => by ring)
  have hXG : ∑ j : Fin (K S d T), cG c T j * cK c T (idx (.fo 1 0 : Slot S d)) j = X := inner_cG hc hx hT
  have hX : X ≠ 0 := right_ne_zero_of_mul h
  have hQ : Q ≠ 0 := fun h0 => hX (by
    have hcG : ∀ j : Fin (K S d T), cG c T j = 0 := fun j => mul_self_eq_zero.1
      ((sum_eq_zero_iff_of_nonneg fun (i : Fin (K S d T)) _ => mul_self_nonneg (cG c T i)).1 h0 j (mem_univ _))
    rw [← hXG]
    exact sum_eq_zero fun j _ => by rw [hcG j, zero_mul])
  have i4 : ∫ ξ, A ξ * Lin ξ ∂(stdPi (K S d T)) = X / Q * E3 :=
    integral_proj_lin Function.injective_id ![fun j => cG c T j] (fun v => AdamMlp.adS c.adam (fun _ : Fin 1 => v 0))
      ((continuous_adS1 hc).comp (continuous_apply 0)).measurable hA _ fun i => by
        rw [Subsingleton.elim i 0, Matrix.cons_val_zero, sum_mul_sub_smul, hXG, div_mul_cancel₀ _ hQ, sub_self]
  have hC : C = -(η * lam c (kap0 c T) 0 * (L⁻¹ * E1)) := by
    simp only [C, cxK_fo10 hc hT, lam_bo0 hc hT]
    ring
  rw [i1, i2, i3, i4, i5, i6]
  -- the signs
  have hL : L ≠ 0 := cK_diag_ne hc (bo0_lt hT) (pivot_bo0 T hc hT)
  have hE1 : 0 ≤ L⁻¹ * E1 := by
    rw [← integral_const_mul]
    refine integral_nonneg fun ξ => ?_
    rw [Pi.zero_apply, show L⁻¹ * (ξ bo * gStep c T (kap0 c T) (L * ξ bo))
      = L⁻¹ ^ 2 * (L * ξ bo * gStep c T (kap0 c T) (L * ξ bo)) by field_simp]
    exact mul_nonneg (sq_nonneg _) (integral_adS1_mul_nonneg hc hβ0 hβ1 _ _)
  have hE2 : 0 ≤ E2 := integral_nonneg fun ξ => integral_adS1_mul_nonneg hc hβ0 hβ1 _ _
  have hE3 : 0 < E3 := by
    refine integral_plx_pos (hA.mul hG) (fun ξ => ?_) (ξ₀ := fun j => cG c T j) ?_
    · rw [mul_comm]
      exact adS1_mul_nonneg hc hβ0 hβ1 _
    · rw [mul_comm]
      exact (adS1_mul_pos hc hβ0 hβ1 hQ).ne'
  have hN : 0 ≤ N := sum_nonneg fun b _ => mul_self_nonneg _
  have hQp : 0 < Q := lt_of_le_of_ne (sum_nonneg fun j _ => mul_self_nonneg _) (Ne.symm hQ)
  have hlam : lam c (kap0 c T) 0 = X / N := rfl
  have key : η * X * (0 + C * 1 - η * (lam c (kap0 c T) 0 * E2) - η * (X / Q * E3) - η * C * 0 + η ^ 2 * 0)
      = -((η * X) ^ 2 * ((L⁻¹ * E1 + E2) / N + E3 / Q)) := by
    rw [hC, hlam]
    ring
  rw [key, neg_lt_zero]
  exact mul_pos (sq_pos_of_ne_zero h) (add_pos_of_nonneg_of_pos (div_nonneg (add_nonneg hE1 hE2) hN)
    (div_pos hE3 hQp))

/-- The Adam constants of the witness: η = 1, β = (0.9, 0.999), ε = 10⁻³. -/
def witAdam : AdamMlp.Cfg where
  act := id
  dact := fun _ => 1
  dl := id
  η := 1
  β₁ := 9 / 10
  β₂ := 999 / 1000
  ε := 1 / 1000

lemma ylogistic_one_neg (f : ℝ) : GenX.ylogistic 1 f < 0 := by
  simp only [GenX.ylogistic, GenX.dlogistic, one_mul, neg_lt_zero, inv_pos]
  positivity

/-- **The hypotheses of `out10_sign` are satisfiable at every S ≥ 1 with loss at every position**: d = S, the
    standard-basis tokens, the logistic loss with label 1 at every position, the constants `witAdam`. Then
    ⟨x_0, k_0⟩ = κ_0,0 = Σ_p P_0,p0 ℓ'_p(f_0p) < 0: every term is ≤ 0, the p = 0 term < 0. -/
theorem out10_witness (S : ℕ) [NeZero S] : ∃ c : Cfg S S, (∀ p, c.dl p = GenX.ylogistic 1) ∧ Reg c ∧
    LinearIndependent ℝ c.x ∧ 0 ≤ c.adam.β₁ ∧ c.adam.β₁ < 1 ∧ c.adam.η ≠ 0 ∧
    ∀ T, c.adam.η * ∑ b, c.x 0 b * kTok c (kapW c (mStar c T (Ostar c T)) 0) b ≠ 0 := by
  refine ⟨{ adam := witAdam, dl := fun _ => GenX.ylogistic 1, x := Pi.basisFun ℝ (Fin S) }, fun _ => rfl,
    ⟨fun _ => GenX.lip_ylogistic 1, by norm_num [witAdam], by norm_num [witAdam], by norm_num [witAdam]⟩,
    (Pi.basisFun ℝ (Fin S)).linearIndependent, by norm_num [witAdam], by norm_num [witAdam], by norm_num [witAdam],
    fun T => mul_ne_zero (by norm_num [witAdam]) ?_⟩
  simp only [kTok, Pi.basisFun_apply, Pi.single_apply, mul_ite, mul_one, mul_zero, sum_ite_eq', mem_univ,
    ↓reduceIte, ite_mul, one_mul, zero_mul, sum_ite_eq]
  unfold kapW attnW
  refine (sum_neg' (fun p _ => mul_nonpos_of_nonneg_of_nonpos (causalSoftmaxRow_nonneg _ _ _)
    (ylogistic_one_neg _).le) ⟨0, mem_univ _, mul_neg_of_pos_of_neg ?_ (ylogistic_one_neg _)⟩).ne
  exact softmax_diag_pos (0 : Fin S) _

end TensorEngine.Programs.AttentionAdam.Prog
