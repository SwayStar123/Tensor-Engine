/- The step-2 forward uses of W_O: nonzero pivots (`pivot_fo2`) and the step-2 relation (`perpRel_of_structRel_two`,
   `structRel_corner`).

   The step-2 W_V event of a is E[(adS(Y_0 c_0) + adS(Y_0 c_0, Y_1 c_1)) w·ξ] with c_r = k_r·ξ and w = Σ_q a_q x_q
   (`evt_two`). A zero pivot at (2, p) makes A_2p a fixed combination of the earlier inputs of its class at every
   Gaussian row (`GenX.limit_span_of_pivot_zero`). Moving the G-vars v̂_0, v̂_1 of the transposed uses at steps 0 and
   1 (nonzero pivots) sets Y_0 = y_0, Y_1 = y_1 and leaves the V_0q fixed; against the row with Y = 0 (no event) the
   combination is the event identity of `StructRel c 2 p` at every history, so `pivot_fo2`. For β₁ > 0 or
   ⟨k_0, k_1⟩ ≠ 0 and k_1 ≠ 0 the identity forces y_1 ↦ E[adS(y_0 c_0, y_1 c_1) w·ξ] constant, so w ⊥ k_0, k_1
   (`newDir`): `StructRel` is `PerpRel`. At β₁ = 0 with k_0 ⊥ k_1 the second update is odd in c_1, so w ⊥ k_1 suffices
   and A_2p − Σ γ_p' A_2p' is a combination of A_10 and the V_0q (`structRel_corner`). -/
import TensorEngine.Proofs.AttentionAdam.NewDir
import TensorEngine.Proofs.AttentionAdam.Relation

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.AttentionAdam.Prog

open GenX Ops

variable {S d : ℕ} {c : Cfg S d} {T : ℕ}

variable (T) in
/-- The step-1 W_V event: the one-entry Adam term. -/
lemma evt_one (hc : Reg c) (m : ℕ → ℝ) (y : ℕ → ℝ) (a : Fin S → ℝ) :
    evt c m 1 y a = ∫ ζ, AdamMlp.adS c.adam (fun _ : Fin 1 => y 0 * cTok c T (kapW c m 0) ζ) * cTok c T a ζ
      ∂(stdPi (K S d T)) := by
  rw [evt_eq T hc]
  refine integral_congr_ae (Filter.Eventually.of_forall fun ζ => ?_)
  simp only [Fin.sum_univ_one]
  congr 2
  funext r
  simp [Fin.fin_one_eq_zero r]

variable (T) in
/-- The step-2 W_V event: the one- and two-entry Adam terms. -/
lemma evt_two (hc : Reg c) (m : ℕ → ℝ) (y : ℕ → ℝ) (a : Fin S → ℝ) :
    evt c m 2 y a = ∫ ζ, AdamMlp.adS c.adam (fun _ : Fin 1 => y 0 * cTok c T (kapW c m 0) ζ) * cTok c T a ζ
        ∂(stdPi (K S d T))
      + ∫ ζ, AdamMlp.adS c.adam ![y 0 * cTok c T (kapW c m 0) ζ, y 1 * cTok c T (kapW c m 1) ζ] * cTok c T a ζ
        ∂(stdPi (K S d T)) := by
  obtain ⟨L, hL⟩ := adS_pl hc 1
  have h1 : Plx fun ζ => AdamMlp.adS c.adam (fun _ : Fin 1 => y 0 * cTok c T (kapW c m 0) ζ) :=
    LocPL.comp_pl hL (F := fun _ _ ζ => y 0 * cTok c T (kapW c m 0) ζ) fun _ => (plx_const _).mul (plx_eTok S T _)
  have h2 : Plx fun ζ => AdamMlp.adS c.adam ![y 0 * cTok c T (kapW c m 0) ζ, y 1 * cTok c T (kapW c m 1) ζ] :=
    plx_adS2 hc ((plx_const _).mul (plx_eTok S T _)) ((plx_const _).mul (plx_eTok S T _))
  have ha : Plx (cTok c T a) := plx_eTok S T _
  rw [evt_eq T hc, ← integral_add (integrable_mul_plx h1 ha) (integrable_mul_plx h2 ha)]
  refine integral_congr_ae (Filter.Eventually.of_forall fun ζ => ?_)
  have e1 : (fun r : Fin ((0 : Fin 2) + 1) => y r * cTok c T (kapW c m r) ζ)
      = fun _ : Fin 1 => y 0 * cTok c T (kapW c m 0) ζ := by
    funext r
    simp [Fin.fin_one_eq_zero r]
  have e2 : (fun r : Fin ((1 : Fin 2) + 1) => y r * cTok c T (kapW c m r) ζ)
      = ![y 0 * cTok c T (kapW c m 0) ζ, y 1 * cTok c T (kapW c m 1) ζ] := by
    funext r
    fin_cases r <;> simp
  simp only [Fin.sum_univ_two, add_mul]
  rw [e1, e2]

/-- **The step-2 forward pivot of W_O at p is nonzero when `StructRel c 2 p` fails at the limit moments**, given
    η ≠ 0 and the transposed pivot at step 1. -/
theorem pivot_fo2 (hc : Reg c) (hη : c.adam.η ≠ 0) {p : Fin S} (hK : idx (.fo 2 p : Slot S d) < K S d T)
    (hbo : pPiv c T (idx (.bo 1 : Slot S d))) (hrel : ¬ StructRel c 2 p (mStar c T (Ostar c T))) :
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
  -- κ_0, κ_1 and P_0, P_1, P_2 at the stage moments are the limit ones
  have hM : Agree u M (mStar c T (Ostar c T)) := pMom_mStar hK.le
  have hκ : ∀ r ≤ 1, kapW c M r = kapW c (mStar c T (Ostar c T)) r := fun r hr =>
    kapW_congr c (hM.mono (base_le_fo 2 (m := 21) (by omega) p)) (by omega)
  have hP : ∀ t' ≤ 2, attnW (d := d) M t' = attnW (d := d) (mStar c T (Ostar c T)) t' := fun t' ht' =>
    attnW_congr (hM.mono (base_le_fo 2 le_rfl p)) (by omega)
  -- the W_V events of the steps t' ≤ 2 read Y_0 = y_0, Y_1 = σ
  set Yv : ℝ → ℝ → ℕ → ℝ := fun y0 σ r => if r = 0 then y0 else σ
  have hN : ∀ t' ≤ 2, ∀ y0 σ (a : Fin S → ℝ),
      ∑ q, a q * Z (ξ y0 σ) (idx (.zf 2 t' q : Slot S d)) = evt c M t' (Yv y0 σ) a := by
    intro t' ht' y0 σ a
    rw [← sum_Ostar_evt T hc]
    refine sum_congr rfl fun q _ => congrArg _ ?_
    simp only [Z]
    rw [z_zf]
    congr 1
    funext k
    simp only [oHist, lft_two, gVR_ideal, Yv]
    congr 1
    obtain ⟨r, hr⟩ := (unflat k).1
    have hr2 : r < 2 := by omega
    interval_cases r
    · exact hY0 y0 σ
    · exact hY1 y0 σ
  -- the inputs of the class
  set I : ℕ → (Fin u → ℝ) → ℝ := fun s ζ => GenX.inpM (fun _ => 1) (idealPhi c (Ostar c T)) (pTh c T u) u s
    (GenX.zG (aMat S d T) (aTr S d) (fun _ => 1) (idealPhi c (Ostar c T)) u (pTh c T u) ζ)
  have hIfo : ∀ t' (r : Fin S), idx (.fo t' r : Slot S d) ≤ u → ∀ ζ, I (idx (.fo t' r : Slot S d)) ζ
      = ∑ q, attnW (d := d) M t' r q * (R ζ (idx (.fw 2 q : Slot S d)) - c.adam.η * Z ζ (idx (.zf 2 t' q : Slot S d))) :=
    fun t' r hr ζ => by
      simp only [I]
      rw [inp_stage c T hr]
      simp only [phiRow, dec_idx, phiSlot]
      exact aR_ideal T t' r
  have hV : ∀ y0 σ q, R (ξ y0 σ) (idx (.fw 2 q : Slot S d)) = R 0 (idx (.fw 2 q : Slot S d)) := fun y0 σ q => by
    rw [hA y0 σ _ (idx_lt_idx (by simp only [Slot.major]; omega))]
    exact row_agree (0 : Fin u → ℝ) j0 _ _ (idx_lt_idx (by simp only [Slot.major]; omega))
  -- an input moves with the history by −η times its event difference
  set ΔN : ℕ → ℝ → ℝ → Fin S → ℝ := fun t' y0 σ q =>
    Z (ξ y0 σ) (idx (.zf 2 t' q : Slot S d)) - Z (ξ 0 0) (idx (.zf 2 t' q : Slot S d))
  set D : ℝ → ℝ → ℕ → ℝ := fun y0 σ s => I s (ξ y0 σ) - I s (ξ 0 0)
  have hD : ∀ y0 σ t' (r : Fin S), idx (.fo t' r : Slot S d) ≤ u →
      D y0 σ (idx (.fo t' r : Slot S d)) = -c.adam.η * ∑ q, attnW (d := d) M t' r q * ΔN t' y0 σ q := by
    intro y0 σ t' r hr
    simp only [D, ΔN, hIfo t' r hr, hV, ← sum_sub_distrib, mul_sum]
    exact sum_congr rfl fun _ _ => by ring
  -- a zero pivot: A_2p is a fixed combination of the earlier inputs of its class
  intro h0
  obtain ⟨β, hβ⟩ := GenX.limit_span_of_pivot_zero _ _ _ _ hφ hK h0
  have hβ' : ∀ ζ, I u ζ = ∑ s : Fin u, if cls (aMat S d T) (aTr S d) s = cls (aMat S d T) (aTr S d) u then
      β s * I s ζ else 0 := hβ
  set γ : Fin S → ℝ := fun r => if r < p then β (idx (.fo 2 r : Slot S d)) else 0
  set δ : ℕ → Fin S → ℝ := fun t' r => β (idx (.fo t' r : Slot S d))
  -- every earlier use of the class is a step-t' use, t' ≤ 2
  have hterm : ∀ y0 σ (s : Fin u), (if cls (aMat S d T) (aTr S d) s = cls (aMat S d T) (aTr S d) u then
      β s * D y0 σ s else 0) = ∑ x : Fin 3 × Fin S, if (s : ℕ) = idx (.fo x.1 x.2 : Slot S d) then
        β s * D y0 σ s else 0 := fun y0 σ s => by
    split_ifs with hcl
    · obtain ⟨t', r, hsr, ht'⟩ := cls_fo hK s.isLt hcl
      have h3 : t' < 3 := by rcases ht' with h | ⟨rfl, -⟩ <;> omega
      rw [Fintype.sum_eq_single ((⟨t', h3⟩ : Fin 3), r) fun x hx => ite_eq_right fun h => hx ?_]
      · simp only [hsr, ↓reduceIte]
      · have hx' := idx_inj (hsr.symm.trans h)
        simp only [Slot.fo.injEq] at hx'
        exact Prod.ext (Fin.ext hx'.1.symm) hx'.2.symm
    · exact (sum_eq_zero fun x _ => ite_eq_right fun h => absurd (by
        rw [h]
        exact cls_fo_fo T _ 2 _ p) hcl).symm
  have hcomb : ∀ y0 σ, ∑ q, attnW (d := d) M 2 p q * ΔN 2 y0 σ q
      = ∑ r, γ r * ∑ q, attnW (d := d) M 2 r q * ΔN 2 y0 σ q
        + ∑ t' : Fin 2, ∑ r, δ t' r * ∑ q, attnW (d := d) M t' r q * ΔN t' y0 σ q := by
    intro y0 σ
    have e : D y0 σ u = ∑ s : Fin u, (if cls (aMat S d T) (aTr S d) s = cls (aMat S d T) (aTr S d) u then
        β s * D y0 σ s else 0) := by
      simp only [D]
      rw [hβ' (ξ y0 σ), hβ' (ξ 0 0), ← sum_sub_distrib]
      exact sum_congr rfl fun s _ => by split_ifs <;> ring
    simp only [hterm] at e
    rw [sum_comm, Fintype.sum_prod_type, Fin.sum_univ_castSucc] at e
    simp only [sum_fin_ite (fun s => β s * D y0 σ s)] at e
    have hlt : ∀ (t' : Fin 2) (r : Fin S), idx (.fo t' r : Slot S d) < u :=
      fun t' r => idx_lt_idx (by simp only [Slot.major]; omega)
    have hlast : ∀ r : Fin S, (if idx (.fo 2 r : Slot S d) < u then
        β (idx (.fo 2 r : Slot S d)) * D y0 σ (idx (.fo 2 r : Slot S d)) else 0)
        = γ r * (-c.adam.η * ∑ q, attnW (d := d) M 2 r q * ΔN 2 y0 σ q) := fun r => by
      by_cases hr : r < p
      · have h' : idx (.fo 2 r : Slot S d) < u := Nat.add_lt_add_left (Fin.lt_def.1 hr) _
        rw [ite_eq_left h', hD y0 σ 2 r h'.le]
        simp only [γ, hr, ↓reduceIte]
      · rw [ite_eq_right (fun h => hr (by
          simp only [u, idx, Slot.minor, Slot.major] at h
          exact Fin.lt_def.2 (by omega)))]
        simp only [γ, hr, ↓reduceIte, zero_mul]
    simp only [Fin.val_castSucc, Fin.val_last, ite_eq_left (hlt _ _), hlast, hD y0 σ _ _ (hlt _ _).le] at e
    rw [hD y0 σ 2 p le_rfl] at e
    have e' : -c.adam.η * ∑ q, attnW (d := d) M 2 p q * ΔN 2 y0 σ q = -c.adam.η * (∑ r, γ r * ∑ q,
        attnW (d := d) M 2 r q * ΔN 2 y0 σ q + ∑ t' : Fin 2, ∑ r, δ t' r * ∑ q, attnW (d := d) M t' r q * ΔN t' y0 σ q) := by
      rw [e, mul_add, add_comm, mul_sum, mul_sum]
      congr 1
      · exact sum_congr rfl fun _ _ => by ring
      · refine sum_congr rfl fun _ _ => ?_
        rw [mul_sum]
        exact sum_congr rfl fun _ _ => by ring
    exact mul_left_cancel₀ (neg_ne_zero.2 hη) e'
  -- so `StructRel` holds at the limit moments
  have hY00 : Yv 0 0 = 0 := funext fun r => by simp [Yv]
  have hΔ : ∀ t' ≤ 2, ∀ y0 σ (a : Fin S → ℝ), ∑ q, a q * ΔN t' y0 σ q = evt c M t' (Yv y0 σ) a :=
    fun t' ht' y0 σ a => by
      simp only [ΔN, mul_sub, sum_sub_distrib, hN t' ht', hY00, evt_zero, sub_zero]
  refine hrel ⟨γ, fun p' hp' => by simp only [γ, not_lt.2 hp', ↓reduceIte], δ, fun y => ?_⟩
  have hyv : ∀ t' ≤ 2, ∀ a, evt c (mStar c T (Ostar c T)) t' y a = evt c M t' (Yv (y 0) (y 1)) a :=
    fun t' ht' a => by
      rw [evt_congr c (fun r hr => (hκ r (by omega)).symm)]
      refine evt_hist c (fun r hr => ?_) a
      have hr2 : r < 2 := by omega
      interval_cases r <;> simp [Yv]
  rw [← hP 2 le_rfl, hyv 2 le_rfl]
  rw [sum_congr rfl fun (t' : Fin 2) _ => by rw [← hP t' (by omega), hyv t' (by omega)]]
  rw [← hΔ 2 le_rfl, sum_congr rfl fun (t' : Fin 2) _ => (hΔ t' (by omega) _ _ _).symm]
  have hL : ∑ q, (attnW (d := d) M 2 p q - ∑ r, γ r * attnW (d := d) M 2 r q) * ΔN 2 (y 0) (y 1) q
      = ∑ q, attnW (d := d) M 2 p q * ΔN 2 (y 0) (y 1) q
        - ∑ r, γ r * ∑ q, attnW (d := d) M 2 r q * ΔN 2 (y 0) (y 1) q := by
    simp only [sub_mul, sum_sub_distrib, sum_mul]
    rw [sum_comm]
    simp only [mul_sum, mul_assoc]
  have hR : ∀ t' : Fin 2, ∑ q, (∑ r, δ t' r * attnW (d := d) M t' r q) * ΔN t' (y 0) (y 1) q
      = ∑ r, δ t' r * ∑ q, attnW (d := d) M t' r q * ΔN t' (y 0) (y 1) q := fun t' => by
    simp only [sum_mul]
    rw [sum_comm]
    simp only [mul_sum, mul_assoc]
  rw [hL, hcomb, sum_congr rfl fun t' _ => hR t', add_sub_cancel_left]

/-! ### The step-2 relation and the orthogonality relation -/

variable (T) in
/-- The events of a history y_0, y_1 at steps 0 and 1: 0 and the one-entry term. -/
lemma sum_evt_two (hc : Reg c) (m : ℕ → ℝ) (y : ℕ → ℝ) (δ : ℕ → Fin S → ℝ) :
    ∑ t' : Fin 2, evt c m t' y (fun q => ∑ p', δ t' p' * attnW (d := d) m t' p' q)
      = ∫ ζ, AdamMlp.adS c.adam (fun _ : Fin 1 => y 0 * cTok c T (kapW c m 0) ζ)
        * cTok c T (fun q => ∑ p', δ 1 p' * attnW (d := d) m 1 p' q) ζ ∂(stdPi (K S d T)) := by
  simp only [Fin.sum_univ_two, Fin.val_zero, Fin.val_one, evt_one T hc]
  simp [evt]

/-- **Outside the β₁ = 0 corner the step-2 relation is the orthogonality relation**: for 0 ≤ β₁ < 1 with β₁ > 0
    or ⟨k_0, k_1⟩ ≠ 0, and k_1 ≠ 0 at m, `StructRel c 2 p m` gives `PerpRel c 2 p m` (`newDir`). -/
theorem perpRel_of_structRel_two (hc : Reg c) (hb0 : 0 ≤ c.adam.β₁) (hb1 : c.adam.β₁ < 1) {p : Fin S}
    {m : ℕ → ℝ} (hβk : 0 < c.adam.β₁ ∨ ∑ b, kTok c (kapW c m 0) b * kTok c (kapW c m 1) b ≠ 0)
    (hk1 : kTok c (kapW c m 1) ≠ 0) (h : StructRel c 2 p m) : PerpRel c 2 p m := by
  obtain ⟨γ, hγ0, δ, hγ⟩ := h
  set a : Fin S → ℝ := fun q => attnW (d := d) m 2 p q - ∑ p', γ p' * attnW (d := d) m 2 p' q
  -- the two-entry term does not move with y_1
  have hconst : ∀ y0 y1 y1', ∫ ξ, AdamMlp.adS c.adam ![y0 * eTok S 0 (kTok c (kapW c m 0)) ξ,
      y1 * eTok S 0 (kTok c (kapW c m 1)) ξ] * eTok S 0 (kTok c a) ξ ∂(stdPi (K S d 0))
      = ∫ ξ, AdamMlp.adS c.adam ![y0 * eTok S 0 (kTok c (kapW c m 0)) ξ, y1' * eTok S 0 (kTok c (kapW c m 1)) ξ]
        * eTok S 0 (kTok c a) ξ ∂(stdPi (K S d 0)) := fun y0 y1 y1' => by
    have e := fun σ => hγ fun r => if r = 0 then y0 else σ
    have e1 := e y1
    have e2 := e y1'
    rw [evt_two 0 hc, sum_evt_two 0 hc] at e1 e2
    simp only [↓reduceIte, Nat.one_ne_zero] at e1 e2
    exact add_left_cancel (e1.trans e2.symm)
  refine ⟨γ, hγ0, fun r hr => ?_⟩
  by_contra hne
  have hw : ∑ b, kTok c a b * kTok c (kapW c m 0) b ≠ 0 ∨ ∑ b, kTok c a b * kTok c (kapW c m 1) b ≠ 0 := by
    simp only [a, kTok_sub]
    interval_cases r
    exacts [Or.inl hne, Or.inr hne]
  obtain ⟨y0, y1, y1', hne'⟩ := newDir (T := 0) hc hb0 hb1 hβk hk1 hw
  exact hne' (hconst y0 y1 y1')

/-- Without momentum, Adam's second update is odd in the newest gradient. -/
lemma adS_neg_two {a : AdamMlp.Cfg} (hβ : a.β₁ = 0) (x y : ℝ) : AdamMlp.adS a ![x, -y] = -AdamMlp.adS a ![x, y] := by
  rw [adS_two, adS_two, show adD a x (-y) = adD a x y by simp [adD], hβ]
  ring

/-- **The β₁ = 0 corner**: for β₁ = 0, ⟨k_0, k_1⟩ = 0 and ⟨x_0, k_0⟩ ≠ 0 at m, every w = w_p − Σ_(p'<p) γ_p' w_p'
    ⊥ k_1 gives `StructRel c 2 p m`. Adam's second update is odd in k_1·g, so the step-2 event of w is its one-entry
    term, the step-1 event of (⟨w, k_0⟩/⟨x_0, k_0⟩) x_0, x_0 = w_1,0: A_2p − Σ γ_p' A_2p' is a combination of A_10 and
    the V_0q. -/
theorem structRel_corner [NeZero S] (hc : Reg c) (hβ : c.adam.β₁ = 0) {p : Fin S} {m : ℕ → ℝ}
    (h01 : ∑ b, kTok c (kapW c m 0) b * kTok c (kapW c m 1) b = 0)
    (hk : ∑ b, c.x 0 b * kTok c (kapW c m 0) b ≠ 0) (γ : Fin S → ℝ) (hγ0 : ∀ p', p ≤ p' → γ p' = 0)
    (hw : ∑ b, (kTok c (attnW (d := d) m 2 p) b - ∑ p', γ p' * kTok c (attnW (d := d) m 2 p') b)
      * kTok c (kapW c m 1) b = 0) :
    StructRel c 2 p m := by
  set k0 := kTok c (kapW c m 0)
  set k1 := kTok c (kapW c m 1)
  set a : Fin S → ℝ := fun q => attnW (d := d) m 2 p q - ∑ p', γ p' * attnW (d := d) m 2 p' q
  set w := kTok c a
  have hw1 : ∑ b, w b * k1 b = 0 := by simpa only [w, a, kTok_sub] using hw
  set lam := (∑ b, w b * k0 b) / ∑ b, c.x 0 b * k0 b
  have hk0 : ∑ b, k0 b * k0 b ≠ 0 := fun h => hk (by
    have hz := (sum_mul_self_eq_zero_iff _ _).1 h
    exact sum_eq_zero fun b _ => by rw [hz b (mem_univ b), mul_zero])
  set μ := (∑ b, w b * k0 b) / ∑ b, k0 b * k0 b
  refine ⟨γ, hγ0, fun t' p' => if t' = 1 ∧ p' = 0 then lam else 0, fun y => ?_⟩
  set b1 : Fin S → ℝ := fun q => ∑ p', (if 1 = 1 ∧ p' = 0 then lam else 0) * attnW (d := d) m 1 p' q
  have hb1 : kTok c b1 = fun b => lam * c.x 0 b := by
    have e : b1 = fun q => lam * attnW (d := d) m 1 0 q := funext fun q => by simp [b1]
    rw [e]
    funext b
    simp only [kTok, mul_assoc, ← mul_sum]
    rw [show ∑ q, attnW (d := d) m 1 0 q * c.x q b = kTok c (attnW (d := d) m 1 0) b from rfl,
      kTok_attnW_zero c (Fin.val_zero S)]
  rw [evt_two 0 hc, sum_evt_two 0 hc m y (fun t' p' => if t' = 1 ∧ p' = 0 then lam else 0)]
  -- the one-entry term is the step-1 event of b_1
  have hA := continuous_adS2 hc
  obtain ⟨L, hL⟩ := adS_pl hc 1
  have h1 := integral_proj (S := S) (T := 0) (k := ![k0]) (f := fun v => AdamMlp.adS c.adam (fun _ : Fin 1 => y 0 * v 0))
    (hL.continuous.comp (continuous_pi fun _ => continuous_const.mul (continuous_apply 0))).measurable
    (LocPL.comp_pl hL (F := fun _ _ ζ => y 0 * eTok S 0 k0 ζ) fun _ => (plx_const _).mul (plx_eTok S 0 _)) 1
    (v := kTok c b1) (w := w) fun i => by
      fin_cases i
      simp only [Fin.zero_eta, Fin.isValue, Matrix.cons_val_zero, hb1, one_mul, mul_sub, sum_sub_distrib,
        mul_left_comm _ lam, ← mul_sum]
      rw [show lam * ∑ b, k0 b * c.x 0 b = ∑ b, k0 b * w b from by
        rw [show ∑ b, k0 b * c.x 0 b = ∑ b, c.x 0 b * k0 b from sum_congr rfl fun _ _ => mul_comm _ _,
          div_mul_cancel₀ _ hk]
        exact sum_congr rfl fun _ _ => mul_comm _ _, sub_self]
  -- the two-entry term vanishes: project w onto k_0, then reflect along k_1
  have h2 := integral_proj (S := S) (T := 0) (k := ![k0, k1])
    (f := fun v => AdamMlp.adS c.adam ![y 0 * v 0, y 1 * v 1])
    (hA.comp (continuous_vec2 (continuous_const.mul (continuous_apply 0))
      (continuous_const.mul (continuous_apply 1)))).measurable
    (by simpa using plx_adS2 hc ((plx_const (y 0)).mul (plx_eTok S 0 k0)) ((plx_const (y 1)).mul (plx_eTok S 0 k1)))
    μ (v := k0) (w := w) fun i => by
      fin_cases i
      · show ∑ b, k0 b * (w b - μ * k0 b) = 0
        simp only [mul_sub, sum_sub_distrib, mul_left_comm _ μ, ← mul_sum]
        rw [show μ * ∑ b, k0 b * k0 b = ∑ b, w b * k0 b from div_mul_cancel₀ _ hk0, sub_eq_zero]
        exact sum_congr rfl fun _ _ => mul_comm _ _
      · show ∑ b, k1 b * (w b - μ * k0 b) = 0
        simp only [mul_sub, sum_sub_distrib, mul_left_comm _ μ, ← mul_sum]
        rw [(sum_congr rfl fun _ _ => mul_comm _ _).trans hw1,
          (sum_congr rfl fun _ _ => mul_comm _ _).trans h01, mul_zero, sub_zero]
  set f : (Fin 2 → ℝ) → ℝ := fun v => AdamMlp.adS c.adam ![y 0 * v 0, y 1 * v 1] * v 0
  have hfl := integral_flip (S := S) 0 h01 f
    ((hA.comp (continuous_vec2 (continuous_const.mul (continuous_apply 0))
      (continuous_const.mul (continuous_apply 1)))).mul (continuous_apply 0)).measurable
  have hodd : ∀ ξ, f ![eTok S 0 k0 ξ, -eTok S 0 k1 ξ] = -f ![eTok S 0 k0 ξ, eTok S 0 k1 ξ] := fun ξ => by
    simp only [f, Matrix.cons_val_zero, Matrix.cons_val_one, mul_neg, adS_neg_two hβ, neg_mul]
  simp only [hodd, integral_neg] at hfl
  have h0 : ∫ ξ, f ![eTok S 0 k0 ξ, eTok S 0 k1 ξ] ∂(stdPi (K S d 0)) = 0 := by linarith
  simp only [f, Matrix.cons_val_zero, Matrix.cons_val_one] at h0
  simp only [Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_fin_one] at h1 h2
  change _ + _ = ∫ ξ, AdamMlp.adS c.adam (fun _ : Fin 1 => y 0 * eTok S 0 k0 ξ) * eTok S 0 (kTok c b1) ξ
    ∂(stdPi (K S d 0))
  rw [show cTok c 0 a = eTok S 0 w from rfl, show cTok c 0 (kapW c m 0) = eTok S 0 k0 from rfl,
    show cTok c 0 (kapW c m 1) = eTok S 0 k1 from rfl, h1, h2, h0, mul_zero, add_zero, one_mul]

end TensorEngine.Programs.AttentionAdam.Prog
