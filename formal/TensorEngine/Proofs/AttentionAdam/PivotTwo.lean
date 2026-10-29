/- Nonzero limit pivots of the step-2 forward uses of W_O, for every loss (`pivot_fo2`).

   The step-2 W_V event at q reads the history κ_r,q' Y_r, Y_r = v̂_r − η za_r, so Σ_q a_q N_2q
   = E[(adS(Y_0 c_0) + adS(Y_0 c_0, Y_1 c_1)) w·ξ] with c_r = k_r·ξ and w = Σ_q a_q x_q (`sum_Ostar_fwd`). A zero
   pivot at (2, p) makes A_2p a fixed combination of the earlier inputs of its class at every Gaussian row
   (`GenX.limit_span_of_pivot_zero`). Moving the G-vars v̂_0, v̂_1 of the transposed uses at steps 0 and 1 (nonzero
   pivots) sets Y_0 = y_0, Y_1 = y_1 and leaves A_0·, A_1· fixed, so for a = P_2p − Σ_(p'<p) γ_p' P_2p' the map
   y_1 ↦ E[adS(y_0 c_0, y_1 c_1) w·ξ] is constant for every y_0. If `StructRel c 2 p` fails at the limit moments,
   w is not orthogonal to both k_0, k_1, and `newDir` says it is not constant. -/
import TensorEngine.Proofs.AttentionAdam.NewDir
import TensorEngine.Proofs.AttentionAdam.Relation

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.AttentionAdam.Prog

open GenX Ops

variable {S d : ℕ} {c : Cfg S d} {T : ℕ}

/-- The step-2 W_V events of the history κ_0 y_0, κ_1 σ, against a: the one- and two-entry Adam terms. -/
lemma sum_Ostar_two (hc : Reg c) (κ : ℕ → Fin S → ℝ) (y0 σ : ℝ) (a : Fin S → ℝ) :
    ∑ q, a q * Ostar c T (.fwd 2 q) 2
        (fun k => κ (unflat k).1 (unflat k).2 * (fun r : ℕ => if r = 0 then y0 else σ) (unflat k).1)
      = ∫ ζ, AdamMlp.adS c.adam (fun _ : Fin 1 => y0 * cTok c T (κ 0) ζ) * cTok c T a ζ ∂(stdPi (K S d T))
        + ∫ ζ, AdamMlp.adS c.adam ![y0 * cTok c T (κ 0) ζ, σ * cTok c T (κ 1) ζ] * cTok c T a ζ
          ∂(stdPi (K S d T)) := by
  obtain ⟨L, hL⟩ := adS_pl hc 1
  have h1 : Plx fun ζ => AdamMlp.adS c.adam (fun _ : Fin 1 => y0 * cTok c T (κ 0) ζ) :=
    LocPL.comp_pl hL (F := fun _ _ ζ => y0 * cTok c T (κ 0) ζ) fun _ => (plx_const _).mul (plx_eTok S T _)
  have h2 : Plx fun ζ => AdamMlp.adS c.adam ![y0 * cTok c T (κ 0) ζ, σ * cTok c T (κ 1) ζ] :=
    plx_adS2 hc ((plx_const y0).mul (plx_eTok S T _)) ((plx_const σ).mul (plx_eTok S T _))
  have ha : Plx (cTok c T a) := plx_eTok S T _
  rw [sum_Ostar_fwd T hc 2 κ (fun r : ℕ => if r = 0 then y0 else σ) a, ← integral_add (integrable_mul_plx h1 ha)
    (integrable_mul_plx h2 ha)]
  refine integral_congr_ae (Filter.Eventually.of_forall fun ζ => ?_)
  have e1 : (fun r : Fin ((0 : Fin 2) + 1) => (if (r : ℕ) = 0 then y0 else σ) * cTok c T (κ r) ζ)
      = fun _ : Fin 1 => y0 * cTok c T (κ 0) ζ := by
    funext r
    simp [Fin.fin_one_eq_zero r]
  have e2 : (fun r : Fin ((1 : Fin 2) + 1) => (if (r : ℕ) = 0 then y0 else σ) * cTok c T (κ r) ζ)
      = ![y0 * cTok c T (κ 0) ζ, σ * cTok c T (κ 1) ζ] := by
    funext r
    fin_cases r <;> simp
  simp only [Fin.sum_univ_two, add_mul]
  rw [e1, e2]

/-- **The step-2 forward pivot of W_O at p is nonzero** when `StructRel c 2 p` fails at the limit moments, given
    0 ≤ β₁ < 1 with β₁ > 0 or ⟨k_0, k_1⟩ ≠ 0, η ≠ 0, k_1 ≠ 0 at the limit moments and the transposed pivot at
    step 1. -/
theorem pivot_fo2 (hc : Reg c) (hη : c.adam.η ≠ 0) (hb0 : 0 ≤ c.adam.β₁) (hb1 : c.adam.β₁ < 1)
    (hβk : 0 < c.adam.β₁ ∨ ∑ b, kTok c (kapW c (mStar c T (Ostar c T)) 0) b
      * kTok c (kapW c (mStar c T (Ostar c T)) 1) b ≠ 0) {p : Fin S}
    (hK : idx (.fo 2 p : Slot S d) < K S d T) (hbo : pPiv c T (idx (.bo 1 : Slot S d)))
    (hk1 : kTok c (kapW c (mStar c T (Ostar c T)) 1) ≠ 0) (hrel : ¬ StructRel c 2 p (mStar c T (Ostar c T))) :
    pPiv c T (idx (.fo 2 p : Slot S d)) := by
  have hφ := jointPL_idealPhi hc (outerPL_star T hc)
  set u := idx (.fo 2 p : Slot S d)
  have hT : 0 < T := Nat.pos_of_ne_zero fun h => by
    subst h
    exact absurd hK (not_lt.2 (base_le_fo 2 (m := 11 + 10 * 0) (by omega) p))
  have h0u : idx (.bo 0 : Slot S d) < u := idx_lt_idx (by simp only [Slot.major]; omega)
  have h1u : idx (.bo 1 : Slot S d) < u := idx_lt_idx (by simp only [Slot.major]; omega)
  set j0 : Fin u := ⟨_, h0u⟩
  set j1 : Fin u := ⟨_, h1u⟩
  have hj : (j0 : ℕ) < j1 := idx_lt_idx (by simp only [Slot.major]; omega)
  set L0 := GenX.pg (pTh c T u) 0 j0 j0
  set L1 := GenX.pg (pTh c T u) 0 j1 j1
  have hL0 : L0 ≠ 0 := slope_ne hφ h0u (pivot_bo0 T hc hT)
  have hL1 : L1 ≠ 0 := slope_ne hφ h1u hbo
  set M := pMom c T u
  set R : (Fin u → ℝ) → ℕ → ℝ := pRow c T u
  set Z : (Fin u → ℝ) → ℕ → ℝ := fun ζ => idealZ c (Ostar c T) (R ζ) M
  -- the rows with Y_0 = y_0 (moving v̂_0) and then Y_1 = σ (moving v̂_1)
  set ξ0 : ℝ → Fin u → ℝ := fun y0 => Function.update 0 j0 ((y0 - R 0 j0) / L0)
  set ξ : ℝ → ℝ → Fin u → ℝ := fun y0 σ => Function.update (ξ0 y0) j1
    ((c.adam.η * Z (ξ0 y0) (idx (.za 1 : Slot S d)) + σ - R (ξ0 y0) j1) / L1)
  have hA : ∀ y0 σ, Agree j1 (R (ξ y0 σ)) (R (ξ0 y0)) := fun y0 σ => row_agree (ξ0 y0) j1 _
  have hZ : ∀ y0 σ, Agree j1 (Z (ξ y0 σ)) (Z (ξ0 y0)) := fun y0 σ => z_agree (ξ0 y0) j1 _
  have hY0 : ∀ y0 σ, R (ξ y0 σ) (idx (.bo 0 : Slot S d)) - c.adam.η * Z (ξ y0 σ) (idx (.za 0 : Slot S d)) = y0 := by
    intro y0 σ
    rw [show Z (ξ y0 σ) (idx (.za 0 : Slot S d)) = 0 from z_za0 c T _, mul_zero, sub_zero,
      show R (ξ y0 σ) (idx (.bo 0 : Slot S d)) = R (ξ0 y0) j0 from hA y0 σ _ hj]
    simp only [ξ0, R]
    rw [row_update_self, show (0 : Fin u → ℝ) j0 = 0 from rfl, sub_zero, mul_div_cancel₀ _ hL0]
    ring
  have hY1 : ∀ y0 σ, R (ξ y0 σ) (idx (.bo 1 : Slot S d)) - c.adam.η * Z (ξ y0 σ) (idx (.za 1 : Slot S d)) = σ := by
    intro y0 σ
    have hm : base S d (4 + 10 * 1) ≤ j1 := base_le_bo 1 (by omega)
    have hW : Z (ξ y0 σ) (idx (.za 1 : Slot S d)) = Z (ξ0 y0) (idx (.za 1 : Slot S d)) := by
      simp only [Z]
      rw [z_za, z_za, oHist_congr .bwd 1 ((hA y0 σ).mono hm) ((hZ y0 σ).mono hm)]
    have hne : j1 ≠ j0 := fun h => absurd (congrArg Fin.val h) (Nat.ne_of_gt hj)
    have hz : ξ0 y0 j1 = 0 := Function.update_of_ne hne _ _
    rw [hW, show R (ξ y0 σ) (idx (.bo 1 : Slot S d)) = R (ξ y0 σ) j1 from rfl]
    simp only [ξ, R]
    rw [row_update_self, hz, sub_zero, mul_div_cancel₀ _ hL1]
    ring
  -- κ_0, κ_1 and P_2 at the stage moments are the limit ones
  have hM : Agree u M (mStar c T (Ostar c T)) := pMom_mStar hK.le
  have hκ : ∀ r ≤ 1, kapW c M r = kapW c (mStar c T (Ostar c T)) r := fun r hr =>
    kapW_congr c (hM.mono (base_le_fo 2 (m := 21) (by omega) p)) (by omega)
  have hP : attnW (d := d) M 2 = attnW (d := d) (mStar c T (Ostar c T)) 2 :=
    attnW_congr (hM.mono (base_le_fo 2 le_rfl p)) (by omega)
  -- the step-2 W_V events read Y_0 = y_0, Y_1 = σ
  set Yv : ℝ → ℝ → ℕ → ℝ := fun y0 σ r => if r = 0 then y0 else σ
  have hN : ∀ y0 σ q, Z (ξ y0 σ) (idx (.zf 2 2 q : Slot S d))
      = Ostar c T (.fwd 2 q) 2 (fun k => kapW c M (unflat k).1 (unflat k).2 * Yv y0 σ (unflat k).1) := by
    intro y0 σ q
    simp only [Z]
    rw [z_zf]
    congr 1
    funext k
    simp only [oHist, lft_two, gVR_ideal, Yv]
    congr 1
    obtain ⟨r, hr⟩ := (unflat k).1
    interval_cases r
    · exact hY0 y0 σ
    · exact hY1 y0 σ
  -- the inputs of the class
  set I : ℕ → (Fin u → ℝ) → ℝ := fun s ζ => GenX.inpM (fun _ => 1) (idealPhi c (Ostar c T)) (pTh c T u) u s
    (GenX.zG (aMat S d T) (aTr S d) (fun _ => 1) (idealPhi c (Ostar c T)) u (pTh c T u) ζ)
  have hIfo : ∀ r : Fin S, idx (.fo 2 r : Slot S d) ≤ u → ∀ ζ, I (idx (.fo 2 r : Slot S d)) ζ
      = ∑ q, attnW (d := d) M 2 r q * (R ζ (idx (.fw 2 q : Slot S d)) - c.adam.η * Z ζ (idx (.zf 2 2 q : Slot S d))) :=
    fun r hr ζ => by
      simp only [I]
      rw [inp_stage c T hr]
      simp only [phiRow, dec_idx, phiSlot]
      exact aR_ideal T 2 r
  have hV : ∀ y0 σ q, R (ξ y0 σ) (idx (.fw 2 q : Slot S d)) = R (ξ0 y0) (idx (.fw 2 q : Slot S d)) :=
    fun y0 σ q => hA y0 σ _ (idx_lt_idx (by simp only [Slot.major]; omega))
  -- a zero pivot: A_2p is a fixed combination of the earlier inputs of its class
  intro h0
  obtain ⟨β, hβ⟩ := GenX.limit_span_of_pivot_zero _ _ _ _ hφ hK h0
  have hβ' : ∀ ζ, I u ζ = ∑ s : Fin u, if cls (aMat S d T) (aTr S d) s = cls (aMat S d T) (aTr S d) u then
      β s * I s ζ else 0 := hβ
  set γ : Fin S → ℝ := fun r => if r < p then β (idx (.fo 2 r : Slot S d)) else 0
  set a : Fin S → ℝ := fun q => attnW (d := d) M 2 p q - ∑ r, γ r * attnW (d := d) M 2 r q
  -- so Σ_q a_q N_2q does not move with Y_1
  have hcomb : ∀ y0 σ σ', ∑ q, a q * Z (ξ y0 σ) (idx (.zf 2 2 q : Slot S d))
      = ∑ q, a q * Z (ξ y0 σ') (idx (.zf 2 2 q : Slot S d)) := by
    intro y0 σ σ'
    set D : ℕ → ℝ := fun s => I s (ξ y0 σ) - I s (ξ y0 σ')
    set Dq : Fin S → ℝ := fun r => -c.adam.η * ∑ q, attnW (d := d) M 2 r q
      * (Z (ξ y0 σ) (idx (.zf 2 2 q : Slot S d)) - Z (ξ y0 σ') (idx (.zf 2 2 q : Slot S d)))
    have hD : ∀ r : Fin S, idx (.fo 2 r : Slot S d) ≤ u → D (idx (.fo 2 r : Slot S d)) = Dq r := fun r hr => by
      simp only [D, Dq, hIfo r hr, hV, ← sum_sub_distrib, mul_sum]
      exact sum_congr rfl fun _ _ => by ring
    have hterm : ∀ s : Fin u, (if cls (aMat S d T) (aTr S d) s = cls (aMat S d T) (aTr S d) u then β s * D s else 0)
        = ∑ r, if (s : ℕ) = idx (.fo 2 r : Slot S d) then γ r * D s else 0 := fun s => by
      split_ifs with hcl
      · obtain ⟨t', r, hsr, h1 | ⟨rfl, hr⟩⟩ := cls_fo hK s.isLt hcl
        · have hsj : (s : ℕ) ≤ j1 := by
            rw [hsr]
            exact (idx_lt_idx (by simp only [Slot.major]; omega)).le
          have h0' : D s = 0 := by
            simp only [D, I]
            rw [inp_update_le s.isLt.le (ξ0 y0) j1 _ hsj, inp_update_le s.isLt.le (ξ0 y0) j1 _ hsj, sub_self]
          rw [h0', mul_zero]
          exact (sum_eq_zero fun r' _ => by rw [mul_zero, ite_self]).symm
        · rw [sum_eq_single (f := fun r' => if (s : ℕ) = idx (.fo 2 r' : Slot S d) then γ r' * D s else 0) r
            (fun r' _ hr' => ite_eq_right_iff.2 fun h => absurd (by
              have := idx_inj (hsr.symm.trans h)
              simp only [Slot.fo.injEq, true_and] at this
              exact this.symm) hr') (by simp)]
          simp only [hsr, ↓reduceIte, γ, hr]
      · exact (sum_eq_zero fun r' _ => ite_eq_right_iff.2 fun h => absurd (by
          rw [h]
          exact cls_fo_fo T 2 2 r' p) hcl).symm
    have hsum : D u = ∑ r, γ r * Dq r := by
      have e : D u = ∑ s : Fin u, (if cls (aMat S d T) (aTr S d) s = cls (aMat S d T) (aTr S d) u then
          β s * D s else 0) := by
        simp only [D]
        rw [hβ' (ξ y0 σ), hβ' (ξ y0 σ'), ← sum_sub_distrib]
        exact sum_congr rfl fun s _ => by split_ifs <;> ring
      rw [e]
      simp only [hterm]
      rw [sum_comm]
      refine sum_congr rfl fun r _ => ?_
      rw [sum_fin_ite (fun s => γ r * D s)]
      split_ifs with hr
      · rw [hD r hr.le]
      · have : ¬ r < p := fun h => hr (by simp only [idx, Slot.minor]; exact Nat.add_lt_add_left (Fin.lt_def.1 h) _)
        simp only [γ, this, ↓reduceIte, zero_mul]
    rw [hD p le_rfl] at hsum
    set ΔN : Fin S → ℝ := fun q => Z (ξ y0 σ) (idx (.zf 2 2 q : Slot S d)) - Z (ξ y0 σ') (idx (.zf 2 2 q : Slot S d))
    have hs : ∑ q, attnW (d := d) M 2 p q * ΔN q = ∑ r, γ r * ∑ q, attnW (d := d) M 2 r q * ΔN q := by
      simp only [Dq, mul_left_comm (γ _) (-c.adam.η), ← mul_sum] at hsum
      exact mul_left_cancel₀ (neg_ne_zero.2 hη) hsum
    have key : ∑ q, a q * ΔN q = 0 := by
      simp only [a, sub_mul, sum_sub_distrib, sum_mul]
      rw [sum_comm (s := univ) (t := univ)]
      simp only [mul_assoc, ← mul_sum]
      rw [hs, sub_self]
    rw [← sub_eq_zero, ← sum_sub_distrib]
    simpa only [ΔN, mul_sub] using key
  -- the contradiction with `newDir`
  set κ := kapW c M
  have hF : ∀ y0 σ, ∑ q, a q * Z (ξ y0 σ) (idx (.zf 2 2 q : Slot S d))
      = ∫ ζ, AdamMlp.adS c.adam (fun _ : Fin 1 => y0 * cTok c T (κ 0) ζ) * cTok c T a ζ ∂(stdPi (K S d T))
        + ∫ ζ, AdamMlp.adS c.adam ![y0 * cTok c T (κ 0) ζ, σ * cTok c T (κ 1) ζ] * cTok c T a ζ
          ∂(stdPi (K S d T)) := fun y0 σ => by
    simp only [hN]
    exact sum_Ostar_two hc κ y0 σ a
  have hk1' : kTok c (κ 1) ≠ 0 := by rwa [hκ 1 le_rfl]
  have hw : ∀ b, kTok c a b = kTok c (attnW (d := d) M 2 p) b - ∑ p', γ p' * kTok c (attnW (d := d) M 2 p') b :=
    fun b => by
      simp only [kTok, a, sub_mul, sum_sub_distrib, sum_mul, mul_sum]
      rw [sum_comm (s := univ) (t := univ)]
      exact congrArg _ (sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring)
  have hdir : ∑ b, kTok c a b * kTok c (κ 0) b ≠ 0 ∨ ∑ b, kTok c a b * kTok c (κ 1) b ≠ 0 := by
    by_contra hn
    simp only [not_or, not_not] at hn
    refine hrel ⟨γ, fun p' hp' => by simp only [γ, not_lt.2 hp', ↓reduceIte], fun r hr => ?_⟩
    rw [← hP, ← hκ r (by omega)]
    simp only [← hw]
    interval_cases r
    exacts [hn.1, hn.2]
  obtain ⟨y0, y1, y1', hne⟩ := newDir (T := T) hc hb0 hb1 (by rwa [hκ 0 (by omega), hκ 1 le_rfl]) hk1' hdir
  have := hcomb y0 y1 y1'
  rw [hF, hF, add_right_inj] at this
  exact hne this

end TensorEngine.Programs.AttentionAdam.Prog
