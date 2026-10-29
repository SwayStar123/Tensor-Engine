/- Nonzero limit pivots of the W_O uses of the attention Adam program when only position 0 carries loss
   (ℓ'_p = 0 for p ≠ 0), at every S and every step (`pivots_pos0`); with one position that is every loss.

   Row 0 of a causal softmax attends to itself only, so the W_V history at q is δ_q0 P_r,00 gA_r0 (`gVR_pos0`) and
   the readout gradient is ℓ'_0(f_r0) Y_r0 (`gvR_pos0`): the one-position computation with token x_0. A zero pivot
   makes the limit input of a use a fixed combination of the earlier inputs of its class
   (`limit_span_of_pivot_zero`), which moving one Gaussian coordinate that none of them reads contradicts
   (`pPiv_of_move`); the earlier pivots of the class (those at p ≠ 0 may vanish) play no role.
   * Forward at t + 1, position 0: the newest W_V history entry is affine in the G-var v̂_t of the transposed use at
     t, which comes after every earlier forward use. Flipping its sign changes Adam's update by a term of the sign of
     the entry (`adS_flip_pos`), so G_(t+1) changes (`Ostar_newest_ne`).
   * Transposed at t + 1 (any loss, `pivot_bo_succ`): v_(t+1) reads the forward G-var Ŷ_tp through its newest readout
     gradient Σ_p ℓ'_p(f_tp) Ŷ_tp, which none of v_0, ..., v_t reads; at the last p with ℓ'_p(f_tp) ≠ 0 moving Ŷ_tp
     moves no other term.

   For any loss the step-1 forward pivot at position 0 is nonzero when ⟨x_0, k_0⟩ ≠ 0 (`pivot_fo1_pos0`):
   A_10 = P_1,00 (V_00 − η G_0(κ_0 v̂_0)) with G_0(κ y) = λ_0 g(y) (`Ostar_prop`), λ_0 = ⟨x_0, k_0⟩/‖k_0‖² and
   g(1) − g(−1) = E[(ψ(c) − ψ(−c)) c] > 0 (`gStep_flip_pos`), so moving v̂_0 moves A_10. -/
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


variable {S d : ℕ} {c : Cfg S d} {T : ℕ}

variable (S T) in
/-- The Gaussian row carrying w on the embedding coordinates and 0 elsewhere. -/
def embPt (w : Fin d → ℝ) : Fin (K S d T) → ℝ := fun j => ∑ b, if (j : ℕ) = idx (.emb b : Slot S d) then w b else 0

lemma embPt_tok (v w : Fin d → ℝ) :
    ∑ b, v b * embPt S T w ⟨idx (.emb b : Slot S d), emb_lt_K T b⟩ = ∑ b, v b * w b := by
  refine sum_congr rfl fun b _ => ?_
  congr 1
  simp only [embPt]
  rw [sum_eq_single b (fun b' _ hb' => ite_eq_right_iff.2 fun h => (hb' (by
    have := idx_inj h; simp only [Slot.emb.injEq] at this; exact this.symm)).elim) (by simp)]
  simp

lemma sum_mul_self_ne {w : Fin d → ℝ} (hw : w ≠ 0) : ∑ b, w b * w b ≠ 0 := fun h =>
  hw (funext fun b => (sum_mul_self_eq_zero_iff _ _).1 h b (mem_univ b))

/-- A nonnegative pseudo-Lipschitz function nonzero at one point has a positive Gaussian mean. -/
lemma integral_plx_pos {N : ℕ} {F : (Fin N → ℝ) → ℝ} (hF : Plx F) (hnn : ∀ ξ, 0 ≤ F ξ) {ξ₀ : Fin N → ℝ}
    (hne : F ξ₀ ≠ 0) : 0 < ∫ ξ, F ξ ∂(stdPi N) := by
  have := isOpenPosMeasure_stdPi N
  obtain ⟨_, _, hpl⟩ := hF.pl
  exact integral_pos_of_integrable_nonneg_nonzero hpl.continuous (by simpa using integrable_mul_plx hF (plx_const 1))
    hnn hne

/-- **The W_V outer function at q sees the sign of a newest history entry on position q**: histories h, h' equal
    before step t, with newest entries a ≠ 0 at q, 0 elsewhere, and their negatives, give different G_q,(t+1). -/
lemma Ostar_newest_ne (hc : Reg c) (hβ0 : 0 ≤ c.adam.β₁) (hβ1 : c.adam.β₁ < 1) {q : Fin S} (hx : c.x q ≠ 0)
    {t : ℕ} {h h' : Fin ((t + 1) * S) → ℝ} {a : ℝ} (ha : a ≠ 0) (hold : ∀ k, ((unflat k).1 : ℕ) < t → h k = h' k)
    (hnew : ∀ k, ((unflat k).1 : ℕ) = t → h k = (if (unflat k).2 = q then a else 0) ∧ h' k = -h k) :
    Ostar c T (.fwd 2 q) (t + 1) h ≠ Ostar c T (.fwd 2 q) (t + 1) h' := by
  set H := hTok c T
  set x : (Fin (K S d T) → ℝ) → Fin ((t + 1) * S) → ℝ := fun ξ k => h k * H (unflat k).2 ξ
  set x' : (Fin (K S d T) → ℝ) → Fin ((t + 1) * S) → ℝ := fun ξ k => h' k * H (unflat k).2 ξ
  rw [Ostar_fwd_t, Ostar_fwd_t]
  -- only the newest block of Uf differs
  set g : (Fin (K S d T) → ℝ) → Fin (t + 1) → ℝ := fun ξ r => ∑ p, h (finProdFinEquiv (r, p)) * H p ξ
  have hblk : ∀ ξ, (fun r : Fin (t + 1) => ∑ p, x ξ (finProdFinEquiv (⟨r, by omega⟩, p)))
      = fun r : Fin (t + 1) => if (r : ℕ) = t then a * H q ξ else g ξ r := fun ξ => by
    funext r
    simp only [x, g, unflat_pair, Fin.eta]
    split_ifs with hr
    · have hn := fun p => hnew (finProdFinEquiv (r, p)) (by rw [unflat_pair]; exact hr)
      simp only [unflat_pair] at hn
      simp only [fun p => (hn p).1, ite_mul, zero_mul, sum_ite_eq', mem_univ, ↓reduceIte]
    · rfl
  have hblk' : ∀ ξ, (fun r : Fin (t + 1) => ∑ p, x' ξ (finProdFinEquiv (⟨r, by omega⟩, p)))
      = fun r : Fin (t + 1) => if (r : ℕ) = t then -(a * H q ξ) else g ξ r := fun ξ => by
    funext r
    simp only [x', g, unflat_pair, Fin.eta]
    split_ifs with hr
    · have hn := fun p => hnew (finProdFinEquiv (r, p)) (by rw [unflat_pair]; exact hr)
      simp only [unflat_pair] at hn
      simp only [fun p => (hn p).2, fun p => (hn p).1, ite_mul, zero_mul, neg_mul, sum_neg_distrib, sum_ite_eq',
        mem_univ, ↓reduceIte]
    · refine sum_congr rfl fun p _ => ?_
      rw [hold _ (by rw [unflat_pair]; exact lt_of_le_of_ne (Nat.lt_succ_iff.1 r.isLt) hr)]
  have hD : ∀ ξ, Uf c (t + 1) (x ξ) - Uf c (t + 1) (x' ξ)
      = AdamMlp.adS c.adam (fun r => if (r : ℕ) = t then a * H q ξ else g ξ r)
        - AdamMlp.adS c.adam (fun r => if (r : ℕ) = t then -(a * H q ξ) else g ξ r) := fun ξ => by
    unfold Uf
    rw [Fin.sum_univ_castSucc, Fin.sum_univ_castSucc]
    have hold' : ∀ s : Fin t, rankSMap c.adam (blockOf (Fin.castSucc s).isLt (x ξ))
        = rankSMap c.adam (blockOf (Fin.castSucc s).isLt (x' ξ)) := fun s => by
      unfold blockOf
      congr 1
      funext r p
      simp only [x, x']
      rw [hold _ (by rw [unflat_pair]; have := r.isLt; have := s.isLt; simp only [Fin.val_castSucc] at *; omega)]
    rw [sum_congr rfl fun s _ => hold' s]
    simp only [rankSMap, blockOf, Fin.val_last]
    rw [hblk ξ, hblk' ξ]
    ring
  -- a (Uf − Uf') H_q = (a H_q)(adS⁺ − adS⁻) is nonnegative, and positive where H_q ≠ 0
  obtain ⟨L, -, hL⟩ := Uf_lip hc (t + 1)
  have hUpl : Limits.PseudoLipschitz (Uf c (t + 1)) L 0 := fun z z' => by simpa using hL z z'
  have hX : Plx fun ξ => Uf c (t + 1) (x ξ) :=
    LocPL.comp_pl hUpl (F := fun k _ ξ => h k * H (unflat k).2 ξ) fun _ => (plx_const _).mul (plx_hTok c T _)
  have hX' : Plx fun ξ => Uf c (t + 1) (x' ξ) :=
    LocPL.comp_pl hUpl (F := fun k _ ξ => h' k * H (unflat k).2 ξ) fun _ => (plx_const _).mul (plx_hTok c T _)
  have hHq : Plx (H q) := plx_hTok c T q
  have hflip : ∀ ξ, a * ((Uf c (t + 1) (x ξ) - Uf c (t + 1) (x' ξ)) * H q ξ)
      = a * H q ξ * (AdamMlp.adS c.adam (fun r => if (r : ℕ) = t then a * H q ξ else g ξ r)
        - AdamMlp.adS c.adam (fun r => if (r : ℕ) = t then -(a * H q ξ) else g ξ r)) := fun ξ => by
    rw [hD]
    ring
  have hnn : ∀ ξ, 0 ≤ a * ((Uf c (t + 1) (x ξ) - Uf c (t + 1) (x' ξ)) * H q ξ) := fun ξ => by
    rw [hflip]
    by_cases hH0 : a * H q ξ = 0
    · rw [hH0, zero_mul]
    · exact (adS_flip_pos c.adam hβ0 hβ1 hc.εpos (g ξ) hH0).le
  have hHne : H q (embPt S T (c.x q)) ≠ 0 := by
    simp only [H, hTok, eTok, embPt_tok]
    exact sum_mul_self_ne hx
  have hpos := integral_plx_pos ((plx_const a).mul ((hX.sub hX').mul hHq)) hnn (ξ₀ := embPt S T (c.x q)) (by
    rw [hflip]
    exact (adS_flip_pos c.adam hβ0 hβ1 hc.εpos _ (mul_ne_zero ha hHne)).ne')
  intro heq
  rw [integral_const_mul] at hpos
  simp only [sub_mul] at hpos
  rw [integral_sub (integrable_mul_plx hX hHq) (integrable_mul_plx hX' hHq), heq, sub_self, mul_zero] at hpos
  exact lt_irrefl _ hpos

/-- **Flipping along a nonzero direction**: E[(F(v·ξ) − F(−v·ξ)) v·ξ] > 0 when y (F(y) − F(−y)) > 0 for y ≠ 0. -/
lemma integral_flip_pos {F : ℝ → ℝ} {v : Fin d → ℝ} (hv : v ≠ 0) (hF : Plx fun ξ => F (eTok S T v ξ))
    (hF' : Plx fun ξ => F (-eTok S T v ξ)) (hpos : ∀ y, y ≠ 0 → 0 < y * (F y - F (-y))) :
    0 < ∫ ξ, (F (eTok S T v ξ) - F (-eTok S T v ξ)) * eTok S T v ξ ∂(stdPi (K S d T)) := by
  refine integral_plx_pos ((hF.sub hF').mul (plx_eTok S T v)) (fun ξ => ?_) (ξ₀ := embPt S T v) ?_
  · by_cases h : eTok S T v ξ = 0
    · rw [h, mul_zero]
    · rw [mul_comm]
      exact (hpos _ h).le
  · rw [mul_comm]
    exact (hpos _ (by simpa only [eTok, embPt_tok] using sum_mul_self_ne hv)).ne'

/-- **g(1) > g(−1)**: E[(ψ(c) − ψ(−c)) c] > 0 for c = Σ_p κ_p H_p ≠ 0, ψ Adam's first step. -/
lemma gStep_flip_pos (hc : Reg c) (hβ0 : 0 ≤ c.adam.β₁) (hβ1 : c.adam.β₁ < 1) {κ : Fin S → ℝ}
    (hk : kTok c κ ≠ 0) : gStep c T κ (-1) < gStep c T κ 1 := by
  obtain ⟨L, hL⟩ := adS_pl hc 1
  have hP : ∀ s : ℝ, Plx fun ξ => AdamMlp.adS c.adam (fun _ : Fin 1 => s * eTok S T (kTok c κ) ξ) := fun s =>
    LocPL.comp_pl hL (F := fun _ _ ξ => s * eTok S T (kTok c κ) ξ) fun _ => (plx_const _).mul (plx_eTok S T _)
  have e : ∀ b : ℝ, (fun r : Fin (0 + 1) => if (r : ℕ) = 0 then b else 0) = fun _ => b :=
    fun b => funext fun r => by simp
  have h := integral_flip_pos (T := T) hk (F := fun z => AdamMlp.adS c.adam fun _ : Fin 1 => z)
    (by simpa only [one_mul] using hP 1) (by simpa only [neg_one_mul] using hP (-1)) fun y hy => by
      simpa only [e] using adS_flip_pos (t := 0) c.adam hβ0 hβ1 hc.εpos (fun _ => 0) hy
  rw [← sub_pos, gStep, gStep]
  simp only [cTok]
  rw [← integral_sub (integrable_mul_plx (hP 1) (plx_eTok S T _))
    (integrable_mul_plx (hP (-1)) (plx_eTok S T _))]
  simpa only [one_mul, neg_one_mul, sub_mul] using h

/-! ### Moving a fresh coordinate -/

/-- **A pivot is nonzero when two Gaussian rows move its limit input but no earlier input of its class.** -/
lemma pPiv_of_move (hc : Reg c) {u : ℕ} (hK : u < K S d T) (ξ ξ' : Fin u → ℝ)
    (hX : ∀ s : Fin u, cls (aMat S d T) (aTr S d) s = cls (aMat S d T) (aTr S d) u →
      GenX.inpM (fun _ => 1) (idealPhi c (Ostar c T)) (pTh c T u) u s
        (GenX.zG (aMat S d T) (aTr S d) (fun _ => 1) (idealPhi c (Ostar c T)) u (pTh c T u) ξ)
      = GenX.inpM (fun _ => 1) (idealPhi c (Ostar c T)) (pTh c T u) u s
        (GenX.zG (aMat S d T) (aTr S d) (fun _ => 1) (idealPhi c (Ostar c T)) u (pTh c T u) ξ'))
    (hne : GenX.inpM (fun _ => 1) (idealPhi c (Ostar c T)) (pTh c T u) u u
        (GenX.zG (aMat S d T) (aTr S d) (fun _ => 1) (idealPhi c (Ostar c T)) u (pTh c T u) ξ)
      ≠ GenX.inpM (fun _ => 1) (idealPhi c (Ostar c T)) (pTh c T u) u u
        (GenX.zG (aMat S d T) (aTr S d) (fun _ => 1) (idealPhi c (Ostar c T)) u (pTh c T u) ξ')) :
    pPiv c T u := by
  intro h0
  obtain ⟨β, hβ⟩ := GenX.limit_span_of_pivot_zero _ _ _ _ (jointPL_idealPhi hc (outerPL_star T hc)) hK h0
  refine hne ?_
  rw [hβ ξ, hβ ξ']
  refine sum_congr rfl fun s _ => ?_
  split_ifs with hs
  · rw [hX s hs]
  · rfl

/-- Moving coordinate j of the Gaussian row leaves the rows below j unchanged. -/
lemma row_agree {u : ℕ} (ξ : Fin u → ℝ) (j : Fin u) (x : ℝ) :
    Agree j (pRow c T u (Function.update ξ j x)) (pRow c T u ξ) := fun _ hi => row_update_lt ξ j x hi

/-- … and the events below j. -/
lemma z_agree {u : ℕ} (ξ : Fin u → ℝ) (j : Fin u) (x : ℝ) :
    Agree j (idealZ c (Ostar c T) (pRow c T u (Function.update ξ j x)) (pMom c T u))
      (idealZ c (Ostar c T) (pRow c T u ξ) (pMom c T u)) :=
  fun e he => idealZ_congr _ e ((row_agree ξ j x).mono he.le) fun _ _ => rfl

/-- … and the limit inputs of the instructions up to j. -/
lemma inp_update_le {u s : ℕ} (hs : s ≤ u) (ξ : Fin u → ℝ) (j : Fin u) (x : ℝ) (hsj : s ≤ j) :
    GenX.inpM (fun _ => 1) (idealPhi c (Ostar c T)) (pTh c T u) u s
        (GenX.zG (aMat S d T) (aTr S d) (fun _ => 1) (idealPhi c (Ostar c T)) u (pTh c T u) (Function.update ξ j x))
      = GenX.inpM (fun _ => 1) (idealPhi c (Ostar c T)) (pTh c T u) u s
        (GenX.zG (aMat S d T) (aTr S d) (fun _ => 1) (idealPhi c (Ostar c T)) u (pTh c T u) ξ) := by
  rw [inp_stage c T hs, inp_stage c T hs]
  exact phiRow_congr c s ((row_agree ξ j x).mono hsj) ((z_agree ξ j x).mono hsj)

lemma base_le_fo (t : ℕ) {m : ℕ} (hm : m ≤ 8 + 10 * t) (p : Fin S) : base S d m ≤ idx (.fo t p : Slot S d) :=
  (base_mono hm).trans (base_le_idx (.fo t p : Slot S d))

lemma base_le_bo (t : ℕ) {m : ℕ} (hm : m ≤ 11 + 10 * t) : base S d m ≤ idx (.bo t : Slot S d) :=
  (base_mono hm).trans (base_le_idx (.bo t : Slot S d))

/-! ### The transposed pivots -/

/-- Moving a row coordinate from base(8 + 10 t) on moves the step-t readout gradient by Σ_p ℓ'_p(f_tp) ΔŶ_tp. -/
lemma gvR_update {u : ℕ} (t : ℕ) (ξ : Fin u → ℝ) (j : Fin u) (hj : base S d (8 + 10 * t) ≤ j) (x : ℝ) :
    gvR c (pRow c T u (Function.update ξ j x))
        (idealZ c (Ostar c T) (pRow c T u (Function.update ξ j x)) (pMom c T u)) t
      = gvR c (pRow c T u ξ) (idealZ c (Ostar c T) (pRow c T u ξ) (pMom c T u)) t
        + ∑ p, c.dl p (pMom c T u (idx (.fm t p : Slot S d)))
          * (pRow c T u (Function.update ξ j x) (idx (.fo t p : Slot S d)) - pRow c T u ξ (idx (.fo t p : Slot S d))) := by
  have hA := (row_agree (c := c) (T := T) ξ j x).mono hj
  have hZ := (z_agree (c := c) (T := T) ξ j x).mono hj
  simp only [gvR, fR, yR, z_fm, ← sum_add_distrib]
  refine sum_congr rfl fun p _ => ?_
  rw [z_zf, z_zf, oHist_congr (.fwd 3 p) t (hA.mono (base_mono (by omega))) (hZ.mono (base_mono (by omega)))]
  ring

/-- **The transposed pivot of W_O at step t + 1 is nonzero when the step-t readout gradient moves**: some row ξ and
    coordinate j from base(8 + 10 t) on with x ↦ gvR(ξ[j ↦ x]) t affine of nonzero slope (η ≠ 0, 0 ≤ β₁ < 1). The
    transposed inputs v_0, ..., v_t do not read j, and v_(t+1) = v_0 − η (C + adS(g_0, ..., g_t)) moves with the sign
    of the newest entry g_t. -/
lemma pivot_bo_move (hc : Reg c) (hη : c.adam.η ≠ 0) (hβ0 : 0 ≤ c.adam.β₁) (hβ1 : c.adam.β₁ < 1) {t : ℕ}
    {u : ℕ} (hu : idx (.bo (t + 1) : Slot S d) = u) (hK : u < K S d T) (ξ : Fin u → ℝ) (j : Fin u)
    (hj : base S d (8 + 10 * t) ≤ j) {sl : ℝ} (hsl : sl ≠ 0)
    (hg : ∀ x, gvR c (pRow c T u (Function.update ξ j x))
        (idealZ c (Ostar c T) (pRow c T u (Function.update ξ j x)) (pMom c T u)) t
      = gvR c (pRow c T u ξ) (idealZ c (Ostar c T) (pRow c T u ξ) (pMom c T u)) t + sl * (x - ξ j)) :
    pPiv c T u := by
  set R₀ := pRow c T u ξ
  set Z₀ := idealZ c (Ostar c T) R₀ (pMom c T u)
  set ξ' : ℝ → Fin u → ℝ := fun x => Function.update ξ j x
  have hA : ∀ x, Agree (base S d (8 + 10 * t)) (pRow c T u (ξ' x)) R₀ := fun x => (row_agree ξ j x).mono hj
  have hZ : ∀ x, Agree (base S d (8 + 10 * t)) (idealZ c (Ostar c T) (pRow c T u (ξ' x)) (pMom c T u)) Z₀ :=
    fun x => (z_agree ξ j x).mono hj
  -- the earlier transposed inputs v_0, ..., v_t do not move
  have hX : ∀ x x' (s : Fin u), cls (aMat S d T) (aTr S d) s = cls (aMat S d T) (aTr S d) u →
      GenX.inpM (fun _ => 1) (idealPhi c (Ostar c T)) (pTh c T u) u s
        (GenX.zG (aMat S d T) (aTr S d) (fun _ => 1) (idealPhi c (Ostar c T)) u (pTh c T u) (ξ' x))
      = GenX.inpM (fun _ => 1) (idealPhi c (Ostar c T)) (pTh c T u) u s
        (GenX.zG (aMat S d T) (aTr S d) (fun _ => 1) (idealPhi c (Ostar c T)) u (pTh c T u) (ξ' x')) := by
    intro x x' s hs
    subst hu
    obtain ⟨r, hr, hsr⟩ := cls_bo hK s.isLt hs
    rw [inp_stage c T s.isLt.le, inp_stage c T s.isLt.le, hsr]
    simp only [phiRow, dec_idx, phiSlot]
    have hm : base S d (4 + 10 * r) ≤ base S d (8 + 10 * t) := base_mono (by omega)
    rw [vR_congr c r ((hA x).mono hm) ((hZ x).mono hm), vR_congr c r ((hA x').mono hm) ((hZ x').mono hm)]
  -- v_(t+1) = v_0 − η (C + adS(g_0, ..., g_(t−1), g_t(x)))
  set C := ∑ s : Fin t, AdamMlp.adS c.adam (fun r : Fin (s + 1) => gvR c R₀ Z₀ r)
  have hg' : ∀ x (r : ℕ), r < t →
      gvR c (pRow c T u (ξ' x)) (idealZ c (Ostar c T) (pRow c T u (ξ' x)) (pMom c T u)) r = gvR c R₀ Z₀ r :=
    fun x r hr => gvR_congr c r ((hA x).mono (base_mono (by omega))) ((hZ x).mono (base_mono (by omega)))
  have hv : ∀ x, GenX.inpM (fun _ => 1) (idealPhi c (Ostar c T)) (pTh c T u) u u
      (GenX.zG (aMat S d T) (aTr S d) (fun _ => 1) (idealPhi c (Ostar c T)) u (pTh c T u) (ξ' x))
      = R₀ (idx (.rd : Slot S d)) - c.adam.η * (C + AdamMlp.adS c.adam (fun r : Fin (t + 1) =>
        if (r : ℕ) = t then gvR c R₀ Z₀ t + sl * (x - ξ j) else gvR c R₀ Z₀ r)) := fun x => by
    rw [inp_stage c T le_rfl, show phiRow c u = phiRow c (idx (.bo (t + 1) : Slot S d)) by rw [hu]]
    simp only [phiRow, dec_idx, phiSlot]
    unfold vR
    rw [Fin.sum_univ_castSucc, (hA x).slot .rd (by simp only [Slot.major]; omega)]
    have hl : (fun r : Fin (t + 1) =>
        gvR c (pRow c T u (ξ' x)) (idealZ c (Ostar c T) (pRow c T u (ξ' x)) (pMom c T u)) r)
        = fun r : Fin (t + 1) => if (r : ℕ) = t then gvR c R₀ Z₀ t + sl * (x - ξ j) else gvR c R₀ Z₀ r := by
      funext r
      split_ifs with hrt
      · rw [hrt]
        exact hg x
      · exact hg' x r (by have := r.isLt; omega)
    have hC : (∑ s : Fin t, AdamMlp.adS c.adam (fun r : Fin (s + 1) =>
        gvR c (pRow c T u (ξ' x)) (idealZ c (Ostar c T) (pRow c T u (ξ' x)) (pMom c T u)) r)) = C :=
      sum_congr rfl fun s _ => congrArg _ (funext fun r => hg' x r (by have := r.isLt; have := s.isLt; omega))
    erw [hC, hl]
  -- x = ξ_j + (±1 − g_t)/sl makes the newest entry ±1
  have hx : ∀ e, gvR c R₀ Z₀ t + sl * (ξ j + (e - gvR c R₀ Z₀ t) / sl - ξ j) = e := fun e => by
    rw [add_sub_cancel_left, mul_div_cancel₀ _ hsl]
    ring
  refine pPiv_of_move hc hK (ξ' (ξ j + (1 - gvR c R₀ Z₀ t) / sl)) (ξ' (ξ j + (-1 - gvR c R₀ Z₀ t) / sl))
    (hX _ _) fun h => ?_
  rw [hv, hv, sub_right_inj, hx, hx] at h
  exact (adS_flip_pos c.adam hβ0 hβ1 hc.εpos _ one_ne_zero).ne' (by
    rw [add_left_cancel (mul_left_cancel₀ hη h), sub_self, mul_zero])

/-- **The transposed pivot of W_O at step t + 1 is nonzero** when ℓ'_p(f_tp) ≠ 0 at the last position p with
    ℓ'_p(f_tp) ≠ 0, given the forward pivot at (t, p): moving Ŷ_tp moves no other term of g_t (`pivot_bo_move`). -/
lemma pivot_bo_succ (hc : Reg c) (hη : c.adam.η ≠ 0) (hβ0 : 0 ≤ c.adam.β₁) (hβ1 : c.adam.β₁ < 1) {t : ℕ}
    {p : Fin S} (hdl : c.dl p (momLim c T (.fm t p)) ≠ 0) (hlast : ∀ p', p < p' → c.dl p' (momLim c T (.fm t p')) = 0)
    (hK : idx (.bo (t + 1) : Slot S d) < K S d T) (hfo : pPiv c T (idx (.fo t p : Slot S d))) :
    pPiv c T (idx (.bo (t + 1) : Slot S d)) := by
  set u := idx (.bo (t + 1) : Slot S d)
  have hju : idx (.fo t p : Slot S d) < u := idx_lt_idx (by simp only [Slot.major]; omega)
  set j : Fin u := ⟨_, hju⟩
  set L := GenX.pg (pTh c T u) 0 j j
  have hL : L ≠ 0 := slope_ne (jointPL_idealPhi hc (outerPL_star T hc)) hju hfo
  have hfm : ∀ p', pMom c T u (idx (.fm t p' : Slot S d)) = momLim c T (.fm t p') := fun p' =>
    pMom_eq hc hK.le _ (idx_lt_idx (by simp only [Slot.major]; omega))
  refine pivot_bo_move hc hη hβ0 hβ1 rfl hK 0 j (base_le_fo t le_rfl p) (mul_ne_zero hdl hL) fun x => ?_
  rw [gvR_update t 0 j (base_le_fo t le_rfl p) x]
  congr 1
  rw [Fintype.sum_eq_single p fun p' hp' => ?_]
  · rw [show idx (.fo t p : Slot S d) = j from rfl, row_update_self, hfm]
    simp only [L, Pi.zero_apply, sub_zero]
    ring
  · rcases lt_or_gt_of_ne hp' with h | h
    · rw [row_update_lt _ _ _ (show idx (.fo t p' : Slot S d) < j from
        Nat.add_lt_add_left (Fin.lt_def.1 h) _), sub_self, mul_zero]
    · rw [hfm, hlast p' h, zero_mul]

/-! ### Only position 0 carries loss -/

section Pos0

variable [NeZero S]

/-- The W_V history at q under position-0 loss: δ_q0 P_r,00 gA_r0. -/
lemma gVR_pos0 (h0 : ∀ p : Fin S, p ≠ 0 → c.dl p = 0) (u z : ℕ → ℝ) (r : ℕ) (q : Fin S) :
    gVR c u z r q = if q = 0 then pR (S := S) (d := d) z r 0 0 * gAR c u z r 0 else 0 := by
  unfold gVR
  rw [Fintype.sum_eq_single 0 fun p hp => by simp [gAR, h0 p hp]]
  split_ifs with hq
  · rw [hq]
  · unfold pR
    rw [causalSoftmaxRow_masked _ _ _ fun h => hq (le_antisymm h (Fin.zero_le q)), zero_mul]

/-- The readout gradient under position-0 loss: ℓ'_0(f_r0) Y_r0. -/
lemma gvR_pos0 (h0 : ∀ p : Fin S, p ≠ 0 → c.dl p = 0) (u z : ℕ → ℝ) (r : ℕ) :
    gvR c u z r = c.dl 0 (fR (S := S) (d := d) z r 0) * yR c u z r 0 := by
  unfold gvR
  exact Fintype.sum_eq_single 0 fun p hp => by simp [h0 p hp]

variable (c T) in
/-- The limit input of the forward W_O use at (t, 0): A_t0 = P_t,00 (V_00 − η G_0,t(h)). -/
lemma inp_fo_pos0 {u t : ℕ} (hs : idx (.fo t 0 : Slot S d) ≤ u) (ξ : Fin u → ℝ) :
    GenX.inpM (fun _ => 1) (idealPhi c (Ostar c T)) (pTh c T u) u (idx (.fo t 0 : Slot S d))
        (GenX.zG (aMat S d T) (aTr S d) (fun _ => 1) (idealPhi c (Ostar c T)) u (pTh c T u) ξ)
      = causalSoftmaxRow 0 (fun k => pMom c T u (idx (.sc t 0 k : Slot S d))) 0
        * (pRow c T u ξ (idx (.fw 2 0 : Slot S d)) - c.adam.η * Ostar c T (.fwd 2 0) t
          (oHist c (.fwd 2 0) t (pRow c T u ξ) (idealZ c (Ostar c T) (pRow c T u ξ) (pMom c T u)))) := by
  rw [inp_stage c T hs]
  simp only [phiRow, dec_idx, phiSlot, aR, pR, scR, xR, z_sc]
  rw [sum_causal_zero (by simp), show (Fin.castSucc (2 : Fin 3)) = (2 : Fin 4) from rfl, z_zf]

/-- **The forward pivot of W_O at (t + 1, 0) is nonzero** under position-0 loss, given the transposed pivot at t. -/
lemma pivot_fo_succ (h0 : ∀ p : Fin S, p ≠ 0 → c.dl p = 0) (hc : Reg c) (hη : c.adam.η ≠ 0)
    (hβ0 : 0 ≤ c.adam.β₁) (hβ1 : c.adam.β₁ < 1) (hx : c.x 0 ≠ 0) {t : ℕ}
    (hdl : c.dl 0 (momLim c T (.fm t 0)) ≠ 0) (hK : idx (.fo (t + 1) 0 : Slot S d) < K S d T)
    (hbo : pPiv c T (idx (.bo t : Slot S d))) : pPiv c T (idx (.fo (t + 1) 0 : Slot S d)) := by
  have hφ := jointPL_idealPhi hc (outerPL_star T hc)
  set u := idx (.fo (t + 1) 0 : Slot S d)
  have hju : idx (.bo t : Slot S d) < u := idx_lt_idx (by simp only [Slot.major]; omega)
  -- moving the G-var v̂_t to η W ± 1 makes the newest W_V history entry ±κ at position 0
  set j : Fin u := ⟨_, hju⟩
  set L := GenX.pg (pTh c T u) 0 j j
  have hL : L ≠ 0 := slope_ne hφ hju hbo
  set z₀ : Fin u → ℝ := 0
  set R₀ := pRow c T u z₀
  set Z₀ := idealZ c (Ostar c T) R₀ (pMom c T u)
  set W := Z₀ (idx (.za t : Slot S d))
  set κ := pR (S := S) (d := d) Z₀ t 0 0 * c.dl 0 (Z₀ (idx (.fm t 0 : Slot S d)))
  have hκ : κ ≠ 0 := by
    refine mul_ne_zero (softmax_diag_pos _ _).ne' ?_
    rwa [show Z₀ (idx (.fm t 0 : Slot S d)) = momLim c T (.fm t 0) from (z_fm c T R₀ 0).trans
      (pMom_eq hc hK.le _ (idx_lt_idx (by simp only [Slot.major]; omega)))]
  set ξ : ℝ → Fin u → ℝ := fun σ => Function.update z₀ j ((c.adam.η * W + σ - R₀ j) / L)
  have hR : ∀ σ, pRow c T u (ξ σ) j = c.adam.η * W + σ := fun σ => by
    simp only [ξ]
    rw [row_update_self, show z₀ j = 0 from rfl, sub_zero, mul_div_cancel₀ _ hL]
    ring
  have hA : ∀ σ, Agree (base S d (11 + 10 * t)) (pRow c T u (ξ σ)) R₀ := fun σ =>
    (row_agree z₀ j _).mono (base_le_bo t le_rfl)
  have hZ : ∀ σ, Agree (base S d (11 + 10 * t)) (idealZ c (Ostar c T) (pRow c T u (ξ σ)) (pMom c T u)) Z₀ :=
    fun σ => (z_agree z₀ j _).mono (base_le_bo t le_rfl)
  set hist : ℝ → Fin ((t + 1) * S) → ℝ := fun σ =>
    oHist c (.fwd 2 0) (t + 1) (pRow c T u (ξ σ)) (idealZ c (Ostar c T) (pRow c T u (ξ σ)) (pMom c T u))
  have hold : ∀ σ σ' k, ((unflat k).1 : ℕ) < t → hist σ k = hist σ' k := fun σ σ' k hk => by
    simp only [hist, oHist, lft_two]
    rw [gVR_congr c _ ((hA σ).mono (base_mono (by omega))) ((hZ σ).mono (base_mono (by omega))),
      gVR_congr c _ ((hA σ').mono (base_mono (by omega))) ((hZ σ').mono (base_mono (by omega)))]
  have hnew : ∀ σ k, ((unflat k).1 : ℕ) = t → hist σ k = if (unflat k).2 = 0 then κ * σ else 0 := fun σ k hk => by
    simp only [hist, oHist, lft_two, gVR_pos0 h0, hk]
    split_ifs
    · simp only [gAR]
      rw [pR_congr t ((hZ σ).mono (base_mono (by omega))), fR_congr t (hZ σ), z_za,
        oHist_congr .bwd t ((hA σ).mono (base_mono (by omega))) ((hZ σ).mono (base_mono (by omega)))]
      change pR (S := S) (d := d) Z₀ t 0 0 * (c.dl 0 (fR (S := S) (d := d) Z₀ t 0) * (pRow c T u (ξ σ) j - _)) = _
      rw [hR, show Ostar c T .bwd t (oHist c .bwd t R₀ Z₀) = W from (z_za c T R₀ t).symm]
      simp only [κ, fR]
      ring
    · rfl
  have hne := Ostar_newest_ne (T := T) hc hβ0 hβ1 hx (h := hist 1) (h' := hist (-1)) hκ
    (fun k hk => hold 1 (-1) k hk) fun k hk => ⟨by rw [hnew 1 k hk, mul_one], by
      rw [hnew 1 k hk, hnew (-1) k hk]
      split_ifs <;> ring⟩
  refine pPiv_of_move hc hK (ξ 1) (ξ (-1)) (fun s hs => ?_) fun h => hne ?_
  · obtain ⟨t', r, hsr, h1 | ⟨-, hr⟩⟩ := cls_fo hK s.isLt hs
    · have hsj : (s : ℕ) ≤ j := by
        rw [hsr]
        exact (idx_lt_idx (by simp only [Slot.major]; omega)).le
      rw [inp_update_le s.isLt.le z₀ j _ hsj, inp_update_le s.isLt.le z₀ j _ hsj]
    · exact absurd hr (not_lt.2 (Fin.zero_le r))
  rw [inp_fo_pos0 c T le_rfl, inp_fo_pos0 c T le_rfl,
    row_update_lt _ j _ (i := idx (.fw 2 0 : Slot S d)) (idx_lt_idx (by simp only [Slot.major]; omega)),
    row_update_lt _ j _ (i := idx (.fw 2 0 : Slot S d)) (idx_lt_idx (by simp only [Slot.major]; omega))] at h
  have h' := mul_left_cancel₀ (softmax_diag_pos _ _).ne' h
  rw [sub_right_inj] at h'
  exact mul_left_cancel₀ hη h'

/-- **Every W_O pivot of the uses on position 0 and of the transposed uses is nonzero when only position 0 carries
    loss**, at every S and step, when the token inputs are linearly independent, η ≠ 0, 0 ≤ β₁ < 1 and ℓ'_0 is
    nonzero at the limit outputs f_t0, t < T. -/
theorem pivots_pos0 (h0 : ∀ p : Fin S, p ≠ 0 → c.dl p = 0) (hc : Reg c) (hx : LinearIndependent ℝ c.x)
    (hη : c.adam.η ≠ 0) (hβ0 : 0 ≤ c.adam.β₁) (hβ1 : c.adam.β₁ < 1)
    (hdl : ∀ t < T, c.dl 0 (momLim c T (.fm t 0)) ≠ 0) :
    ∀ t, (idx (.fo t 0 : Slot S d) < K S d T → pPiv c T (idx (.fo t 0 : Slot S d))) ∧
      (idx (.bo t : Slot S d) < K S d T → pPiv c T (idx (.bo t : Slot S d))) := by
  intro t
  induction t with
  | zero =>
      refine ⟨fun _ => pivot_fo_init T hc hx 0, fun h => pivot_bo0 T hc (Nat.pos_of_ne_zero fun hT => ?_)⟩
      subst hT
      exact lt_irrefl _ h
  | succ t ih =>
      have hlt : ∀ {s s' : Slot S d}, s.major < s'.major → idx s' < K S d T → idx s < K S d T :=
        fun h hK => (idx_lt_idx h).trans hK
      have Kt : idx (.fo (t + 1) 0 : Slot S d) < K S d T → t < T := fun hK => by
        by_contra h
        exact absurd hK (not_lt.2 (base_le_fo (t + 1) (by omega) 0))
      refine ⟨fun hK => pivot_fo_succ h0 hc hη hβ0 hβ1 (hx.ne_zero 0) (hdl t (Kt hK)) hK
          (ih.2 (hlt (by simp only [Slot.major]; omega) hK)),
        fun hK => pivot_bo_succ hc hη hβ0 hβ1 (hdl t (Kt (hlt (by simp only [Slot.major]; omega) hK)))
          (fun p' hp' => by simp [h0 p' (ne_of_gt hp')]) hK
          (ih.1 (hlt (by simp only [Slot.major]; omega) hK))⟩

/-- The Adam constants of the witnesses: η = 1, β₁ = 9/10, β₂ = 999/1000, ε = 1/1000. -/
def witAdam : AdamMlp.Cfg where
  act := id
  dact := fun _ => 1
  dl := id
  η := 1
  β₁ := 9 / 10
  β₂ := 999 / 1000
  ε := 1 / 1000

variable (S) in
/-- The witness configuration of position-0 loss: d = S, the standard-basis tokens, the logistic loss with label 1
    at position 0 and no loss elsewhere, the constants `witAdam`. -/
def pos0Cfg : Cfg S S where
  adam := witAdam
  dl := fun p => if p = 0 then GenX.ylogistic 1 else 0
  x := Pi.basisFun ℝ (Fin S)

lemma pos0Cfg_reg : Reg (pos0Cfg S) :=
  ⟨fun p => by
    by_cases hp : p = 0
    · simpa only [pos0Cfg, hp, ↓reduceIte] using GenX.lip_ylogistic 1
    · simp only [pos0Cfg, hp, ↓reduceIte]
      exact ⟨0, le_rfl, fun _ _ => by simp⟩,
    by norm_num [pos0Cfg, witAdam], by norm_num [pos0Cfg, witAdam], by norm_num [pos0Cfg, witAdam]⟩

/-- **The hypotheses of `pivots_pos0` (and `limits_pos0`) are satisfiable at every S ≥ 1** (`pos0Cfg`). -/
theorem pos0_witness (S : ℕ) [NeZero S] : ∃ c : Cfg S S, (∀ p : Fin S, p ≠ 0 → c.dl p = 0) ∧ Reg c ∧
    LinearIndependent ℝ c.x ∧ c.adam.η ≠ 0 ∧ 0 ≤ c.adam.β₁ ∧ c.adam.β₁ < 1 ∧
    ∀ T, ∀ t < T, c.dl 0 (momLim c T (.fm t 0)) ≠ 0 :=
  ⟨pos0Cfg S, fun p hp => by simp [pos0Cfg, hp], pos0Cfg_reg, (Pi.basisFun ℝ (Fin S)).linearIndependent,
    by norm_num [pos0Cfg, witAdam], by norm_num [pos0Cfg, witAdam], by norm_num [pos0Cfg, witAdam],
    fun _ _ _ => by simpa only [pos0Cfg, ↓reduceIte] using GenX.ylogistic_ne_zero one_ne_zero _⟩

end Pos0

/-! ### Step 1, any loss -/

section Step1

variable [NeZero S]

/-- **The forward pivot of W_O at (1, 0) is nonzero for every loss**, when ⟨x_0, k_0⟩ ≠ 0 for
    k_0 = Σ_q κ_0 q x_q (`kTok`, `kapW` at the limit moments `mStar`), η ≠ 0 and 0 ≤ β₁ < 1. -/
theorem pivot_fo1_pos0 (hc : Reg c) (hη : c.adam.η ≠ 0) (hβ0 : 0 ≤ c.adam.β₁) (hβ1 : c.adam.β₁ < 1)
    (hT : 1 ≤ T) (hk : ∑ b, c.x 0 b * kTok c (kapW c (mStar c T (Ostar c T)) 0) b ≠ 0) :
    pPiv c T (idx (.fo 1 0 : Slot S d)) := by
  have hφ := jointPL_idealPhi hc (outerPL_star T hc)
  set u := idx (.fo 1 0 : Slot S d)
  have hK : u < K S d T := idx_lt_base_of (by simp only [Slot.major]; omega)
  have hju : idx (.bo 0 : Slot S d) < u := idx_lt_idx (by simp only [Slot.major]; omega)
  set j : Fin u := ⟨_, hju⟩
  set L := GenX.pg (pTh c T u) 0 j j
  have hL : L ≠ 0 := slope_ne hφ hju (pivot_bo0 T hc hT)
  set z₀ : Fin u → ℝ := 0
  -- moving the G-var v̂_0 to σ
  set ξ : ℝ → Fin u → ℝ := fun σ => Function.update z₀ j ((σ - pRow c T u z₀ j) / L)
  have hR : ∀ σ, pRow c T u (ξ σ) (idx (.bo 0 : Slot S d)) = σ := fun σ => by
    change pRow c T u (ξ σ) j = σ
    simp only [ξ]
    rw [row_update_self, show z₀ j = 0 from rfl, sub_zero, mul_div_cancel₀ _ hL]
    ring
  set κ := kapW c (mStar c T (Ostar c T)) 0
  have hκ : kapW c (pMom c T u) 0 = κ :=
    kapW_congr c ((pMom_mStar hK.le).mono (base_le_fo 1 (m := 18) (by omega) 0)) (by omega)
  have hk0 : kTok c κ ≠ 0 := fun h => hk (by simp [h])
  have hl : lam c κ 0 ≠ 0 := div_ne_zero hk (sum_mul_self_ne hk0)
  -- A_10 = P_1,00 (V_00 − η λ_0 g(σ))
  have hinp : ∀ σ, GenX.inpM (fun _ => 1) (idealPhi c (Ostar c T)) (pTh c T u) u u
      (GenX.zG (aMat S d T) (aTr S d) (fun _ => 1) (idealPhi c (Ostar c T)) u (pTh c T u) (ξ σ))
      = causalSoftmaxRow 0 (fun k => pMom c T u (idx (.sc 1 0 k : Slot S d))) 0
        * (pRow c T u z₀ (idx (.fw 2 0 : Slot S d)) - c.adam.η * (lam c κ 0 * gStep c T κ σ)) :=
    fun σ => by
      rw [inp_fo1 c T 0 le_rfl, sum_causal_zero (by simp), hR, hκ, Ostar_prop hc,
        row_update_lt _ j _ (i := idx (.fw 2 0 : Slot S d)) (idx_lt_idx (by simp only [Slot.major]; omega))]
  refine pPiv_of_move hc hK (ξ 1) (ξ (-1)) (fun s hs => ?_) fun h => ?_
  · obtain ⟨t', r, hsr, h1 | ⟨-, hr⟩⟩ := cls_fo hK s.isLt hs
    · have hsj : (s : ℕ) ≤ j := by
        rw [hsr]
        exact (idx_lt_idx (by simp only [Slot.major]; omega)).le
      rw [inp_update_le s.isLt.le z₀ j _ hsj, inp_update_le s.isLt.le z₀ j _ hsj]
    · exact absurd hr (not_lt.2 (Fin.zero_le r))
  rw [hinp, hinp] at h
  have h' := mul_left_cancel₀ (softmax_diag_pos _ _).ne' h
  rw [sub_right_inj] at h'
  exact (gStep_flip_pos (T := T) hc hβ0 hβ1 hk0).ne' (mul_left_cancel₀ hl (mul_left_cancel₀ hη h'))

/-- **The transposed pivot of W_O at step 1 is nonzero** when ⟨x_0, k_0⟩ ≠ 0 at the limit moments: then some
    ℓ'_p(f_0p) ≠ 0, and `pivot_bo_succ` moves Ŷ_0p at the last such p. -/
lemma pivot_bo1 (hc : Reg c) (hx : LinearIndependent ℝ c.x) (hη : c.adam.η ≠ 0)
    (hβ0 : 0 ≤ c.adam.β₁) (hβ1 : c.adam.β₁ < 1) (hK : idx (.bo 1 : Slot S d) < K S d T)
    (hk : ∑ b, c.x 0 b * kTok c (kapW c (mStar c T (Ostar c T)) 0) b ≠ 0) : pPiv c T (idx (.bo 1 : Slot S d)) := by
  set F := univ.filter fun p : Fin S => c.dl p (momLim c T (.fm 0 p)) ≠ 0
  have hne : F.Nonempty := by
    by_contra h
    rw [Finset.not_nonempty_iff_eq_empty, Finset.filter_eq_empty_iff] at h
    have hκ : kapW c (mStar c T (Ostar c T)) 0 = 0 := funext fun q => sum_eq_zero fun p _ => by
      rw [mStar_momLim hc ((idx_lt_idx (by simp only [Slot.major]; omega)).trans hK), not_not.1 (h (mem_univ p)),
        mul_zero]
    exact hk (by simp [hκ, kTok])
  obtain ⟨p, hp, hmax⟩ := F.exists_max_image id hne
  exact pivot_bo_succ hc hη hβ0 hβ1 (mem_filter.1 hp).2 (fun p' hp' => by_contra fun h =>
    absurd (hmax p' (mem_filter.2 ⟨mem_univ _, h⟩)) (not_le.2 hp')) hK (pivot_fo_init T hc hx p)

lemma ylogistic_one_neg (f : ℝ) : GenX.ylogistic 1 f < 0 := by
  simp only [GenX.ylogistic, GenX.dlogistic, one_mul, neg_lt_zero, inv_pos]
  positivity

/-- **The hypotheses of `pivot_fo1_pos0` (and `limits_step1`) are satisfiable at every S ≥ 1 with loss at every
    position**: d = S, the tokens the standard basis, the logistic loss with label 1 at every position, the constants
    `witAdam`. Then ⟨x_0, k_0⟩ = κ_0 0 = Σ_p P_0,p0 ℓ'_p(f_0p) < 0: every term is ≤ 0, the p = 0 term < 0. -/
theorem step1_witness (S : ℕ) [NeZero S] : ∃ c : Cfg S S, (∀ p, c.dl p = GenX.ylogistic 1) ∧ Reg c ∧
    LinearIndependent ℝ c.x ∧ c.adam.η ≠ 0 ∧ 0 ≤ c.adam.β₁ ∧ c.adam.β₁ < 1 ∧
    ∀ T, ∑ b, c.x 0 b * kTok c (kapW c (mStar c T (Ostar c T)) 0) b ≠ 0 := by
  refine ⟨{ adam := witAdam, dl := fun _ => GenX.ylogistic 1, x := Pi.basisFun ℝ (Fin S) }, fun _ => rfl,
    ⟨fun _ => GenX.lip_ylogistic 1, by norm_num [witAdam], by norm_num [witAdam], by norm_num [witAdam]⟩,
    (Pi.basisFun ℝ (Fin S)).linearIndependent, by norm_num [witAdam], by norm_num [witAdam], by norm_num [witAdam], fun T => ?_⟩
  simp only [kTok, Pi.basisFun_apply, Pi.single_apply, mul_ite, mul_one, mul_zero, sum_ite_eq', mem_univ,
    ↓reduceIte, ite_mul, one_mul, zero_mul, sum_ite_eq]
  unfold kapW attnW
  refine (sum_neg' (fun p _ => mul_nonpos_of_nonneg_of_nonpos (causalSoftmaxRow_nonneg _ _ _)
    (ylogistic_one_neg _).le) ⟨0, mem_univ _, mul_neg_of_pos_of_neg ?_ (ylogistic_one_neg _)⟩).ne
  exact softmax_diag_pos (0 : Fin S) _

end Step1

end TensorEngine.Programs.AttentionAdam.Prog
