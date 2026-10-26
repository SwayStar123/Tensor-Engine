/- The limit pivots of every W_O use of the attention Adam program with one position (S = 1), at every step.

   With S = 1 the attention weights are 1 and the inputs of W_O are A_t = V_t (forward) and v_t (transposed).
   * Forward at t + 1: A_(t+1) = V_0 − η G_(t+1)(h), G_(t+1)(h) = E[Uf_(t+1)(h H) H] (`Ostar_fwd_t`), whose newest
     history entry h_t = P ℓ'(f_t) (v̂_t − η ·) is affine in the Gaussian G-var v̂_t of the transposed use at t, which
     comes after every earlier forward use. Flipping its sign changes Adam's update by a term of the sign of h_t H
     (`adS_flip_pos`), so G changes (`Ostar_newest_ne`) and `GenX.pivot_ne_of_dep` applies.
   * Transposed at t + 1: v_(t+1) reads the forward G-var Ŷ_t (through the newest readout gradient ℓ'(f_t) y_t),
     which comes after no earlier transposed use but is read by none of them: a zero pivot would make v_(t+1) a
     fixed combination of v_0, ..., v_t (`limit_span_of_pivot_zero`), which flipping Ŷ_t contradicts. -/
import TensorEngine.Proofs.AttentionAdam.MomLim
import TensorEngine.Proofs.AttentionAdam.StepOne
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

variable {d : ℕ} {c : Cfg 1 d} {T : ℕ}

lemma unflat_one {t : ℕ} (k : Fin (t * 1)) : (unflat k).2 = 0 := Subsingleton.elim _ _

/-- **The W_V outer function at one position sees the sign of the newest history entry**: histories h, h' equal
    before step t and with newest entries a ≠ 0 and −a give different G_(t+1). -/
lemma Ostar_newest_ne (hc : Reg c) (hβ0 : 0 ≤ c.adam.β₁) (hβ1 : c.adam.β₁ < 1) (hx : c.x 0 ≠ 0) {t : ℕ}
    {h h' : Fin ((t + 1) * 1) → ℝ} {a : ℝ} (ha : a ≠ 0) (hold : ∀ k, ((unflat k).1 : ℕ) < t → h k = h' k)
    (hnew : ∀ k, ((unflat k).1 : ℕ) = t → h k = a ∧ h' k = -a) :
    Ostar c T (.fwd 2 0) (t + 1) h ≠ Ostar c T (.fwd 2 0) (t + 1) h' := by
  set H := hTok c T 0
  set x : (Fin (K 1 d T) → ℝ) → Fin ((t + 1) * 1) → ℝ := fun ξ k => h k * H ξ
  set x' : (Fin (K 1 d T) → ℝ) → Fin ((t + 1) * 1) → ℝ := fun ξ k => h' k * H ξ
  simp only [Ostar_fwd_t, unflat_one]
  -- only the newest block of Uf differs
  set g : (Fin (K 1 d T) → ℝ) → Fin (t + 1) → ℝ := fun ξ r => h (finProdFinEquiv (r, 0)) * H ξ
  have hblk : ∀ ξ, (fun r : Fin (t + 1) => ∑ p : Fin 1, x ξ (finProdFinEquiv (⟨r, by omega⟩, p)))
      = fun r : Fin (t + 1) => if (r : ℕ) = t then a * H ξ else g ξ r := fun ξ => by
    funext r
    simp only [Fin.sum_univ_one, x, g]
    split_ifs with hr
    · rw [(hnew _ (by rw [unflat_pair]; exact hr)).1]
    · rfl
  have hblk' : ∀ ξ, (fun r : Fin (t + 1) => ∑ p : Fin 1, x' ξ (finProdFinEquiv (⟨r, by omega⟩, p)))
      = fun r : Fin (t + 1) => if (r : ℕ) = t then -(a * H ξ) else g ξ r := fun ξ => by
    funext r
    simp only [Fin.sum_univ_one, x', g]
    split_ifs with hr
    · rw [(hnew _ (by rw [unflat_pair]; exact hr)).2, neg_mul]
    · rw [hold _ (by rw [unflat_pair]; exact lt_of_le_of_ne (Nat.lt_succ_iff.1 r.isLt) hr)]
  have hD : ∀ ξ, Uf c (t + 1) (x ξ) - Uf c (t + 1) (x' ξ)
      = AdamMlp.adS c.adam (fun r => if (r : ℕ) = t then a * H ξ else g ξ r)
        - AdamMlp.adS c.adam (fun r => if (r : ℕ) = t then -(a * H ξ) else g ξ r) := fun ξ => by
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
  -- the integrands are integrable
  obtain ⟨L, -, hL⟩ := Uf_lip hc (t + 1)
  have hUpl : Limits.PseudoLipschitz (Uf c (t + 1)) L 0 := fun z z' => by simpa using hL z z'
  have hH : Plx H := plx_hTok c T 0
  have hX : Plx fun ξ => Uf c (t + 1) (x ξ) :=
    LocPL.comp_pl hUpl (F := fun k _ ξ => h k * H ξ) fun _ => (plx_const _).mul hH
  have hX' : Plx fun ξ => Uf c (t + 1) (x' ξ) :=
    LocPL.comp_pl hUpl (F := fun k _ ξ => h' k * H ξ) fun _ => (plx_const _).mul hH
  intro heq
  have hI : Plx fun ξ => a * ((Uf c (t + 1) (x ξ) - Uf c (t + 1) (x' ξ)) * H ξ) :=
    (plx_const a).mul ((hX.sub hX').mul hH)
  have h0 : ∫ ξ, a * ((Uf c (t + 1) (x ξ) - Uf c (t + 1) (x' ξ)) * H ξ) ∂(stdPi (K 1 d T)) = 0 := by
    rw [integral_const_mul]
    simp only [sub_mul]
    rw [integral_sub (integrable_mul_plx hX hH) (integrable_mul_plx hX' hH), heq, sub_self, mul_zero]
  -- a (Uf − Uf') H = (a H)(adS⁺ − adS⁻) is nonnegative, and positive where H ≠ 0
  have hflip : ∀ ξ, a * ((Uf c (t + 1) (x ξ) - Uf c (t + 1) (x' ξ)) * H ξ)
      = a * H ξ * (AdamMlp.adS c.adam (fun r => if (r : ℕ) = t then a * H ξ else g ξ r)
        - AdamMlp.adS c.adam (fun r => if (r : ℕ) = t then -(a * H ξ) else g ξ r)) := fun ξ => by
    rw [hD]
    ring
  have hnn : ∀ ξ, 0 ≤ a * ((Uf c (t + 1) (x ξ) - Uf c (t + 1) (x' ξ)) * H ξ) := fun ξ => by
    rw [hflip]
    by_cases hH0 : a * H ξ = 0
    · rw [hH0, zero_mul]
    · exact (adS_flip_pos c.adam hβ0 hβ1 hc.εpos (g ξ) hH0).le
  set ξ₀ : Fin (K 1 d T) → ℝ := fun j => ∑ b, if (j : ℕ) = idx (.emb b : Slot 1 d) then c.x 0 b else 0
  have hξ₀ : H ξ₀ = ∑ b, c.x 0 b * c.x 0 b := by
    refine sum_congr rfl fun b _ => ?_
    congr 1
    simp only [ξ₀]
    rw [sum_eq_single b (fun b' _ hb' => ite_eq_right_iff.2 fun h => (hb' (by
      have := idx_inj h; simp only [Slot.emb.injEq] at this; exact this.symm)).elim) (by simp)]
    simp
  have hHne : H ξ₀ ≠ 0 := by
    rw [hξ₀]
    obtain ⟨b, hb⟩ := Function.ne_iff.1 hx
    exact (sum_pos' (fun b _ => mul_self_nonneg _) ⟨b, mem_univ _, mul_self_pos.2 hb⟩).ne'
  have hne : a * ((Uf c (t + 1) (x ξ₀) - Uf c (t + 1) (x' ξ₀)) * H ξ₀) ≠ 0 := by
    rw [hflip]
    exact (adS_flip_pos c.adam hβ0 hβ1 hc.εpos (g ξ₀) (mul_ne_zero ha hHne)).ne'
  have := isOpenPosMeasure_stdPi (K 1 d T)
  obtain ⟨_, _, hpl⟩ := hI.pl
  have hint : Integrable (fun ξ => a * ((Uf c (t + 1) (x ξ) - Uf c (t + 1) (x' ξ)) * H ξ)) (stdPi (K 1 d T)) := by
    simpa using integrable_mul_plx hI (plx_const 1)
  exact (integral_pos_of_integrable_nonneg_nonzero hpl.continuous hint hnn hne).ne' h0

/-! ### The pivots -/

variable (c T) in
/-- The limit input of the forward W_O use at step t at one position: A_t = P_t (V_0 − η G_t(h)). -/
lemma inp_fo_one {u t : ℕ} (hs : idx (.fo t 0 : Slot 1 d) ≤ u) (ξ : Fin u → ℝ) :
    GenX.inpM (fun _ => 1) (idealPhi c (Ostar c T)) (pTh c T u) u (idx (.fo t 0 : Slot 1 d))
        (GenX.zG (aMat 1 d T) (aTr 1 d) (fun _ => 1) (idealPhi c (Ostar c T)) u (pTh c T u) ξ)
      = causalSoftmaxRow 0 (fun k => pMom c T u (idx (.sc t 0 k : Slot 1 d))) 0
        * (pRow c T u ξ (idx (.fw 2 0 : Slot 1 d)) - c.adam.η * Ostar c T (.fwd 2 0) t
          (oHist c (.fwd 2 0) t (pRow c T u ξ) (idealZ c (Ostar c T) (pRow c T u ξ) (pMom c T u)))) := by
  rw [inp_stage c T hs]
  simp only [phiRow, dec_idx, phiSlot, aR, pR, scR, xR, Fin.sum_univ_one, z_sc]
  rw [show (Fin.castSucc (2 : Fin 3)) = (2 : Fin 4) from rfl, z_zf]

/-- Moving coordinate j of the Gaussian row leaves the rows below j unchanged. -/
lemma row_agree {u : ℕ} (ξ : Fin u → ℝ) (j : Fin u) (x : ℝ) :
    Agree j (pRow c T u (Function.update ξ j x)) (pRow c T u ξ) := fun _ hi => row_update_lt ξ j x hi

/-- … and the events below j. -/
lemma z_agree {u : ℕ} (ξ : Fin u → ℝ) (j : Fin u) (x : ℝ) :
    Agree j (idealZ c (Ostar c T) (pRow c T u (Function.update ξ j x)) (pMom c T u))
      (idealZ c (Ostar c T) (pRow c T u ξ) (pMom c T u)) :=
  fun e he => idealZ_congr _ e ((row_agree ξ j x).mono he.le) fun _ _ => rfl

lemma base_le_fo (t : ℕ) {m : ℕ} (hm : m ≤ 8 + 10 * t) : base 1 d m ≤ idx (.fo t 0 : Slot 1 d) :=
  (base_mono hm).trans (base_le_idx (.fo t 0 : Slot 1 d))

lemma base_le_bo (t : ℕ) {m : ℕ} (hm : m ≤ 11 + 10 * t) : base 1 d m ≤ idx (.bo t : Slot 1 d) :=
  (base_mono hm).trans (base_le_idx (.bo t : Slot 1 d))

/-- **The forward pivot of W_O at step t + 1 is nonzero** (one position), given the earlier forward pivots and the
    transposed pivot at step t. -/
lemma pivot_fo_succ (hc : Reg c) (hη : c.adam.η ≠ 0) (hβ0 : 0 ≤ c.adam.β₁) (hβ1 : c.adam.β₁ < 1)
    (hx : c.x 0 ≠ 0) {t : ℕ} (hdl : c.dl 0 (momLim c T (.fm t 0)) ≠ 0) (hK : idx (.fo (t + 1) 0 : Slot 1 d) < K 1 d T)
    (hfo : ∀ s ≤ t, pPiv c T (idx (.fo s 0 : Slot 1 d))) (hbo : pPiv c T (idx (.bo t : Slot 1 d))) :
    pPiv c T (idx (.fo (t + 1) 0 : Slot 1 d)) := by
  have hφ := jointPL_idealPhi hc (outerPL_star T hc)
  set u := idx (.fo (t + 1) 0 : Slot 1 d)
  have hju : idx (.bo t : Slot 1 d) < u := idx_lt_idx (by simp only [Slot.major]; omega)
  have hcls : ∀ s < u, cls (aMat 1 d T) (aTr 1 d) s = cls (aMat 1 d T) (aTr 1 d) u →
      ∃ s' ≤ t, s = idx (.fo s' 0 : Slot 1 d) := by
    intro s hs h
    obtain ⟨t', r, rfl, h1 | ⟨-, hr⟩⟩ := cls_fo hK hs h
    · exact ⟨t', by omega, by rw [Subsingleton.elim r 0]⟩
    · exact absurd hr (Fin.not_lt_zero _)
  refine GenX.pivot_ne_of_dep _ _ _ _ hφ hK hju (fun s hs h => ?_) (fun s hs h => ?_) ?_
  · obtain ⟨s', hs', rfl⟩ := hcls s hs h
    rw [stage_piv hφ hs]
    exact hfo s' hs'
  · obtain ⟨s', hs', rfl⟩ := hcls s hs h
    exact idx_lt_idx (by simp only [Slot.major]; omega)
  -- moving the G-var v̂_t to η W ± 1 makes the newest W_V history entry ±κ
  set j : Fin u := ⟨_, hju⟩
  set L := GenX.pg (pTh c T u) 0 j j
  have hL : L ≠ 0 := slope_ne hφ hju hbo
  set z₀ : Fin u → ℝ := 0
  set R₀ := pRow c T u z₀
  set Z₀ := idealZ c (Ostar c T) R₀ (pMom c T u)
  set W := Z₀ (idx (.za t : Slot 1 d))
  set κ := pR (S := 1) (d := d) Z₀ t 0 0 * c.dl 0 (Z₀ (idx (.fm t 0 : Slot 1 d)))
  have hκ : κ ≠ 0 := by
    refine mul_ne_zero (softmax_diag_pos _ _).ne' ?_
    rwa [show Z₀ (idx (.fm t 0 : Slot 1 d)) = momLim c T (.fm t 0) from (z_fm c T R₀ 0).trans
      (pMom_eq hc hK.le _ (idx_lt_idx (by simp only [Slot.major]; omega)))]
  set ξ : ℝ → Fin u → ℝ := fun σ => Function.update z₀ j ((c.adam.η * W + σ - R₀ j) / L)
  have hR : ∀ σ, pRow c T u (ξ σ) j = c.adam.η * W + σ := fun σ => by
    simp only [ξ]
    rw [row_update_self, show z₀ j = 0 from rfl, sub_zero, mul_div_cancel₀ _ hL]
    ring
  have hA : ∀ σ, Agree (base 1 d (11 + 10 * t)) (pRow c T u (ξ σ)) R₀ := fun σ =>
    (row_agree z₀ j _).mono (base_le_bo t le_rfl)
  have hZ : ∀ σ, Agree (base 1 d (11 + 10 * t)) (idealZ c (Ostar c T) (pRow c T u (ξ σ)) (pMom c T u)) Z₀ :=
    fun σ => (z_agree z₀ j _).mono (base_le_bo t le_rfl)
  set hist : ℝ → Fin ((t + 1) * 1) → ℝ := fun σ =>
    oHist c (.fwd 2 0) (t + 1) (pRow c T u (ξ σ)) (idealZ c (Ostar c T) (pRow c T u (ξ σ)) (pMom c T u))
  have hold : ∀ σ σ' k, ((unflat k).1 : ℕ) < t → hist σ k = hist σ' k := fun σ σ' k hk => by
    simp only [hist, oHist, lft_two, unflat_one]
    rw [gVR_congr c _ ((hA σ).mono (base_mono (by omega))) ((hZ σ).mono (base_mono (by omega))),
      gVR_congr c _ ((hA σ').mono (base_mono (by omega))) ((hZ σ').mono (base_mono (by omega)))]
  have hnew : ∀ σ k, ((unflat k).1 : ℕ) = t → hist σ k = κ * σ := fun σ k hk => by
    simp only [hist, oHist, lft_two, unflat_one, gVR, gAR, Fin.sum_univ_one, hk]
    rw [pR_congr t ((hZ σ).mono (base_mono (by omega))), fR_congr t (hZ σ), z_za,
      oHist_congr .bwd t ((hA σ).mono (base_mono (by omega))) ((hZ σ).mono (base_mono (by omega)))]
    change pR (S := 1) (d := d) Z₀ t 0 0 * (c.dl 0 (fR (S := 1) (d := d) Z₀ t 0) * (pRow c T u (ξ σ) j - _)) = _
    rw [hR, show Ostar c T .bwd t (oHist c .bwd t R₀ Z₀) = W from (z_za c T R₀ t).symm]
    simp only [κ, fR]
    ring
  have hne := Ostar_newest_ne (T := T) hc hβ0 hβ1 hx (h := hist 1) (h' := hist (-1)) hκ
    (fun k hk => hold 1 (-1) k hk) fun k hk => ⟨by rw [hnew 1 k hk, mul_one], by rw [hnew (-1) k hk]; ring⟩
  refine ⟨ξ 1, (c.adam.η * W + -1 - R₀ j) / L, fun h => hne ?_⟩
  rw [Function.update_idem, inp_fo_one c T le_rfl, inp_fo_one c T le_rfl,
    row_update_lt _ j _ (i := idx (.fw 2 0 : Slot 1 d)) (idx_lt_idx (by simp only [Slot.major]; omega)),
    row_update_lt _ j _ (i := idx (.fw 2 0 : Slot 1 d)) (idx_lt_idx (by simp only [Slot.major]; omega))] at h
  have h' := mul_left_cancel₀ (softmax_diag_pos _ _).ne' h
  rw [sub_right_inj] at h'
  exact (mul_left_cancel₀ hη h').symm

/-- **The transposed pivot of W_O at step t + 1 is nonzero** (one position), given the forward pivot at step t. -/
lemma pivot_bo_succ (hc : Reg c) (hη : c.adam.η ≠ 0) (hβ0 : 0 ≤ c.adam.β₁) (hβ1 : c.adam.β₁ < 1)
    {t : ℕ} (hdl : c.dl 0 (momLim c T (.fm t 0)) ≠ 0) (hK : idx (.bo (t + 1) : Slot 1 d) < K 1 d T)
    (hfo : pPiv c T (idx (.fo t 0 : Slot 1 d))) : pPiv c T (idx (.bo (t + 1) : Slot 1 d)) := by
  have hφ := jointPL_idealPhi hc (outerPL_star T hc)
  set u := idx (.bo (t + 1) : Slot 1 d)
  intro h0
  obtain ⟨β, hβ⟩ := GenX.limit_span_of_pivot_zero _ _ _ _ hφ hK h0
  have hju : idx (.fo t 0 : Slot 1 d) < u := idx_lt_idx (by simp only [Slot.major]; omega)
  set j : Fin u := ⟨_, hju⟩
  set L := GenX.pg (pTh c T u) 0 j j
  have hL : L ≠ 0 := slope_ne hφ hju hfo
  set z₀ : Fin u → ℝ := 0
  set R₀ := pRow c T u z₀
  set Z₀ := idealZ c (Ostar c T) R₀ (pMom c T u)
  set W := Z₀ (idx (.zf 3 t 0 : Slot 1 d))
  set b := c.dl 0 (pMom c T u (idx (.fm t 0 : Slot 1 d)))
  -- moving the G-var Ŷ_t to η W ± 1 makes the newest readout gradient ±b
  set ξ : ℝ → Fin u → ℝ := fun σ => Function.update z₀ j ((c.adam.η * W + σ - R₀ j) / L)
  have hR : ∀ σ, pRow c T u (ξ σ) j = c.adam.η * W + σ := fun σ => by
    simp only [ξ]
    rw [row_update_self, show z₀ j = 0 from rfl, sub_zero, mul_div_cancel₀ _ hL]
    ring
  have hA : ∀ σ, Agree (base 1 d (8 + 10 * t)) (pRow c T u (ξ σ)) R₀ := fun σ =>
    (row_agree z₀ j _).mono (base_le_fo t le_rfl)
  have hZ : ∀ σ, Agree (base 1 d (8 + 10 * t)) (idealZ c (Ostar c T) (pRow c T u (ξ σ)) (pMom c T u)) Z₀ :=
    fun σ => (z_agree z₀ j _).mono (base_le_fo t le_rfl)
  -- the earlier transposed inputs v_0, ..., v_t do not move
  have hX : ∀ σ σ' (s : Fin u), cls (aMat 1 d T) (aTr 1 d) s = cls (aMat 1 d T) (aTr 1 d) u →
      GenX.inpM (fun _ => 1) (idealPhi c (Ostar c T)) (pTh c T u) u s
        (GenX.zG (aMat 1 d T) (aTr 1 d) (fun _ => 1) (idealPhi c (Ostar c T)) u (pTh c T u) (ξ σ))
      = GenX.inpM (fun _ => 1) (idealPhi c (Ostar c T)) (pTh c T u) u s
        (GenX.zG (aMat 1 d T) (aTr 1 d) (fun _ => 1) (idealPhi c (Ostar c T)) u (pTh c T u) (ξ σ')) := by
    intro σ σ' s hs
    obtain ⟨r, hr, hsr⟩ := cls_bo hK s.isLt hs
    rw [inp_stage c T s.isLt.le, inp_stage c T s.isLt.le, hsr]
    simp only [phiRow, dec_idx, phiSlot]
    have hm : base 1 d (4 + 10 * r) ≤ base 1 d (8 + 10 * t) := base_mono (by omega)
    rw [vR_congr c r ((hA σ).mono hm) ((hZ σ).mono hm), vR_congr c r ((hA σ').mono hm) ((hZ σ').mono hm)]
  -- v_(t+1) = v_0 − η (C + adS(g_0, ..., g_(t−1), b σ))
  set C := ∑ s : Fin t, AdamMlp.adS c.adam (fun r : Fin (s + 1) => gvR c R₀ Z₀ r)
  have hg : ∀ σ (r : ℕ), r < t →
      gvR c (pRow c T u (ξ σ)) (idealZ c (Ostar c T) (pRow c T u (ξ σ)) (pMom c T u)) r = gvR c R₀ Z₀ r :=
    fun σ r hr => gvR_congr c r ((hA σ).mono (base_mono (by omega))) ((hZ σ).mono (base_mono (by omega)))
  have hgt : ∀ σ, gvR c (pRow c T u (ξ σ)) (idealZ c (Ostar c T) (pRow c T u (ξ σ)) (pMom c T u)) t = b * σ := by
    intro σ
    simp only [gvR, Fin.sum_univ_one, fR, yR, z_fm, z_zf]
    rw [oHist_congr (.fwd 3 0) t ((hA σ).mono (base_mono (by omega))) ((hZ σ).mono (base_mono (by omega))),
      ← z_zf c T R₀ 3 t 0]
    change b * (pRow c T u (ξ σ) j - c.adam.η * W) = b * σ
    rw [hR]
    ring
  have hv : ∀ σ, GenX.inpM (fun _ => 1) (idealPhi c (Ostar c T)) (pTh c T u) u u
      (GenX.zG (aMat 1 d T) (aTr 1 d) (fun _ => 1) (idealPhi c (Ostar c T)) u (pTh c T u) (ξ σ))
      = R₀ (idx (.rd : Slot 1 d)) - c.adam.η * (C + AdamMlp.adS c.adam
        (fun r : Fin (t + 1) => if (r : ℕ) = t then b * σ else gvR c R₀ Z₀ r)) := fun σ => by
    rw [inp_stage c T le_rfl]
    simp only [u, phiRow, dec_idx, phiSlot]
    unfold vR
    rw [Fin.sum_univ_castSucc, (hA σ).slot .rd (by simp only [Slot.major]; omega)]
    have hl : (fun r : Fin (t + 1) =>
        gvR c (pRow c T u (ξ σ)) (idealZ c (Ostar c T) (pRow c T u (ξ σ)) (pMom c T u)) r)
        = fun r : Fin (t + 1) => if (r : ℕ) = t then b * σ else gvR c R₀ Z₀ r := by
      funext r
      split_ifs with hrt
      · rw [hrt, hgt]
      · exact hg σ r (by have := r.isLt; omega)
    have hC : (∑ s : Fin t, AdamMlp.adS c.adam (fun r : Fin (s + 1) =>
        gvR c (pRow c T u (ξ σ)) (idealZ c (Ostar c T) (pRow c T u (ξ σ)) (pMom c T u)) r)) = C :=
      sum_congr rfl fun s _ => congrArg _ (funext fun r => hg σ r (by have := r.isLt; have := s.isLt; omega))
    erw [hC, hl]
  have h1 := hβ (ξ 1)
  have h2 := hβ (ξ (-1))
  rw [hv] at h1 h2
  have hsum : (∑ s : Fin u, if cls (aMat 1 d T) (aTr 1 d) s = cls (aMat 1 d T) (aTr 1 d) u then
      β s * GenX.inpM (fun _ => 1) (idealPhi c (Ostar c T)) (pTh c T u) u s
        (GenX.zG (aMat 1 d T) (aTr 1 d) (fun _ => 1) (idealPhi c (Ostar c T)) u (pTh c T u) (ξ 1)) else 0)
      = ∑ s : Fin u, if cls (aMat 1 d T) (aTr 1 d) s = cls (aMat 1 d T) (aTr 1 d) u then
      β s * GenX.inpM (fun _ => 1) (idealPhi c (Ostar c T)) (pTh c T u) u s
        (GenX.zG (aMat 1 d T) (aTr 1 d) (fun _ => 1) (idealPhi c (Ostar c T)) u (pTh c T u) (ξ (-1))) else 0 :=
    sum_congr rfl fun s _ => by
      split_ifs with hs
      · rw [hX 1 (-1) s hs]
      · rfl
  rw [hsum, ← h2, sub_right_inj] at h1
  have h3 := add_left_cancel (mul_left_cancel₀ hη h1)
  simp only [mul_one, mul_neg] at h3
  have hb : b ≠ 0 := by
    simp only [b]
    rwa [pMom_eq hc hK.le _ (idx_lt_idx (by simp only [Slot.major]; omega))]
  exact (adS_flip_pos c.adam hβ0 hβ1 hc.εpos _ hb).ne' (by rw [h3, sub_self, mul_zero])

/-- **Every W_O pivot is nonzero at one position**, at every step, when x ≠ 0, η ≠ 0, 0 ≤ β₁ < 1 and ℓ' is
    nonzero at the limit outputs f_t, t < T. -/
theorem pivots_one (hc : Reg c) (hx : LinearIndependent ℝ c.x) (hη : c.adam.η ≠ 0) (hβ0 : 0 ≤ c.adam.β₁)
    (hβ1 : c.adam.β₁ < 1) (hdl : ∀ t < T, c.dl 0 (momLim c T (.fm t 0)) ≠ 0) :
    ∀ t, (idx (.fo t 0 : Slot 1 d) < K 1 d T → pPiv c T (idx (.fo t 0 : Slot 1 d))) ∧
      (idx (.bo t : Slot 1 d) < K 1 d T → pPiv c T (idx (.bo t : Slot 1 d))) := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  cases t with
  | zero =>
      refine ⟨fun _ => pivot_fo_init T hc hx 0, fun h => pivot_bo0 T hc (Nat.pos_of_ne_zero fun hT => ?_)⟩
      subst hT
      exact lt_irrefl _ h
  | succ t =>
      have hlt : ∀ {s s' : Slot 1 d}, s.major < s'.major → idx s' < K 1 d T → idx s < K 1 d T :=
        fun h hK => (idx_lt_idx h).trans hK
      have Kt : idx (.fo (t + 1) 0 : Slot 1 d) < K 1 d T → t < T := fun hK => by
        by_contra h
        exact absurd hK (not_lt.2 (base_le_fo (t + 1) (by omega)))
      refine ⟨fun hK => pivot_fo_succ hc hη hβ0 hβ1 (hx.ne_zero 0) (hdl t (Kt hK)) hK
          (fun s hs => (ih s (by omega)).1 (hlt (by simp only [Slot.major]; omega) hK))
          ((ih t (by omega)).2 (hlt (by simp only [Slot.major]; omega) hK)),
        fun hK => pivot_bo_succ hc hη hβ0 hβ1 (hdl t (Kt (hlt (by simp only [Slot.major]; omega) hK))) hK
          ((ih t (by omega)).1 (hlt (by simp only [Slot.major]; omega) hK))⟩

/-- **The hypotheses of `pivots_one` are satisfiable**: one token x = 1 (d = 1), the logistic loss with label 1,
    η = 1, β₁ = 9/10, β₂ = 999/1000, ε = 1/1000. -/
theorem one_position_witness : ∃ c : Cfg 1 1, Reg c ∧ LinearIndependent ℝ c.x ∧ c.adam.η ≠ 0 ∧ 0 ≤ c.adam.β₁ ∧
    c.adam.β₁ < 1 ∧ ∀ T, ∀ t < T, c.dl 0 (momLim c T (.fm t 0)) ≠ 0 :=
  ⟨{ adam := { act := id, dact := fun _ => 1, dl := id, η := 1, β₁ := 9 / 10, β₂ := 999 / 1000, ε := 1 / 1000 }
     dl := fun _ => GenX.ylogistic 1
     x := fun _ _ => 1 },
    ⟨fun _ => GenX.lip_ylogistic 1, by norm_num, by norm_num, by norm_num⟩,
    linearIndependent_unique_iff.2 fun h => one_ne_zero (congrFun h 0), one_ne_zero, by norm_num, by norm_num,
    fun _ _ _ => GenX.ylogistic_ne_zero one_ne_zero _⟩

end TensorEngine.Programs.AttentionAdam.Prog
