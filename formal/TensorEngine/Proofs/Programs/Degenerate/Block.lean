/- Degenerate NETSOR⊤+ programs, part 5: frozen combinations of a block of uses.

   Moving the row coordinate of an earlier use s of k's class moves the G-var of k by L_ks λ_s L_ss per unit when no
   use of the opposite class lies between them (`zG_update_cls`). So if a combination Σ_k b_k Z^k of the G-vars of a
   block [B, a] of one class does not move with any row coordinate of the block, Σ_k b_k L_kj = 0 for every j in the
   block, and Gram-Schmidt in L² makes Σ_k b_k x̃^k a fixed combination of the inputs of the class before B, at every
   Gaussian row (`limit_span_of_frozen`; one use with a zero pivot is `limit_span_of_pivot_zero`). -/
import TensorEngine.Proofs.Programs.Degenerate.Rank

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.GenX

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) {φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ}

lemma cls_ne_opp (k : ℕ) : cls mat tr k ≠ oppClass mat tr k := fun h => ((cls_eq_opp_iff mat tr).1 h).2 rfl

variable (φ) in
/-- **Moving the row coordinate of an earlier use of the class**: with no use of the opposite class strictly between
    s and k, Z^k moves by L_ks λ_s L_ss (x − e_s). -/
lemma zG_update_cls {u : ℕ} (θ : ParG u) (e : Fin u → ℝ) {s k : Fin u} (hsk : s < k) (x : ℝ)
    (hc : cls mat tr s = cls mat tr k) (hopp : ∀ i : ℕ, (s : ℕ) < i → i < k → cls mat tr i ≠ oppClass mat tr k) :
    zG mat tr σ φ u θ (Function.update e s x) k
      = zG mat tr σ φ u θ e k + pg θ 0 k s * (pg θ 3 s s * (pg θ 0 s s * (x - e s))) := by
  have h : (k : ℕ) + 1 ≤ u := k.isLt
  have hcs : k = Fin.castLE h (Fin.last k) := rfl
  unfold zG
  rw [hcs, stG_castLE, stG_castLE]
  set θ' := restrP h θ
  set e₁ : Fin (k + 1) → ℝ := fun i => Function.update e s x (Fin.castLE h i)
  set e₀ : Fin (k + 1) → ℝ := fun i => e (Fin.castLE h i)
  set s' : Fin k := ⟨s, hsk⟩
  have hs1 : (s : ℕ) < k + 1 := Nat.lt_succ_of_lt hsk
  have hinit : (Fin.init e₁ : Fin k → ℝ) = Function.update (Fin.init e₀) s' x := by
    funext i
    simp only [Fin.init, e₁, e₀]
    by_cases hi : i = s'
    · subst hi
      simp only [Function.update_self]
      rw [show (Fin.castLE h (Fin.castSucc s') : Fin u) = s from Fin.ext rfl, Function.update_self]
    · rw [Function.update_of_ne hi, Function.update_of_ne
        (show (Fin.castLE h i.castSucc : Fin u) ≠ s from fun h' => hi (Fin.ext (by simpa [s'] using congrArg Fin.val h')))]
      rfl
  have hst : ∀ e' : Fin (k + 1) → ℝ, stG mat tr σ φ (k + 1) θ' e' (Fin.last k) 0
      = newG mat tr θ' (stG mat tr σ φ k (restP θ') (Fin.init e')) (eg e') := fun e' => by
    simp only [stG, Fin.snoc_last]
    rfl
  rw [hst, hst, hinit]
  set S₁ := stG mat tr σ φ k (restP θ') (Function.update (Fin.init e₀) s' x)
  set S₀ := stG mat tr σ φ k (restP θ') (Fin.init e₀)
  -- the opposite-class directions below k do not move
  have hS : ∀ (t : ℕ), t < k → cls mat tr t = oppClass mat tr k → sg S₁ 1 t = sg S₀ 1 t := by
    intro t htk ho
    have hts : t < s := by
      by_contra hn
      rcases (not_lt.1 hn).lt_or_eq with hlt | heq
      · exact hopp t hlt htk ho
      · exact cls_ne_opp mat tr k (by rw [← hc, heq]; exact ho)
    rw [sg_of_lt _ _ ⟨t, htk⟩, sg_of_lt _ _ ⟨t, htk⟩]
    exact stG_update_lt mat tr σ φ _ _ s' x ⟨t, htk⟩ hts 1
  have hsum : ∀ (r : ℕ) (w : ℕ → ℝ), r ≤ k → cls mat tr r = cls mat tr k →
      (∑ t : Fin r, if cls mat tr t = oppClass mat tr r then w t * sg S₁ 1 t else 0)
        = ∑ t : Fin r, if cls mat tr t = oppClass mat tr r then w t * sg S₀ 1 t else 0 := by
    intro r w hr hrc
    have ho : oppClass mat tr r = oppClass mat tr k := by
      obtain ⟨h1, h2⟩ := (cls_eq_iff mat tr).1 hrc
      simp only [oppClass, h1, h2]
    refine sum_congr rfl fun t _ => ?_
    split_ifs with htc
    · rw [hS t (lt_of_lt_of_le t.isLt hr) (htc.trans ho)]
    · rfl
  have heg : ∀ r : ℕ, r ≠ s → eg e₁ r = eg e₀ r := fun r hr => by
    unfold eg
    split_ifs with hrk
    · exact Function.update_of_ne (fun h' => hr (congrArg Fin.val h')) _ _
    · rfl
  have hgam : ∀ (r : Fin k) (ev : ℕ → ℝ), cls mat tr r = cls mat tr k →
      gamRow mat tr θ' S₁ ev r = gamRow mat tr θ' S₀ ev r := fun r ev hrc => by
    unfold gamRow aRow
    rw [hsum r _ r.isLt.le hrc, hsum r _ r.isLt.le hrc]
  have hgs : gamRow mat tr θ' S₀ (eg e₁) s' = gamRow mat tr θ' S₀ (eg e₀) s'
      + pg θ 3 s s * (pg θ 0 s s * (x - e s)) := by
    unfold gamRow aRow
    rw [pg_restrP h θ 3 hs1 hs1,
      pg_restrP h θ 0 hs1 hs1]
    have h1 : eg e₁ s' = x := by
      rw [show ((s' : Fin k) : ℕ) = s from rfl, eg, dite_eq_left_of_eq_true (eq_true hs1)]
      show Function.update e s x (Fin.castLE h ⟨s, hs1⟩) = x
      rw [show (Fin.castLE h ⟨(s : ℕ), hs1⟩ : Fin u) = s from Fin.ext rfl, Function.update_self]
    have h0 : eg e₀ s' = e s := by
      rw [show ((s' : Fin k) : ℕ) = s from rfl, eg, dite_eq_left_of_eq_true (eq_true hs1)]
      rfl
    rw [h1, h0]
    ring
  unfold newG
  have hsplit : (∑ r : Fin k, if cls mat tr r = cls mat tr k then pg θ' 0 k r * gamRow mat tr θ' S₁ (eg e₁) r else 0)
      = (∑ r : Fin k, if cls mat tr r = cls mat tr k then pg θ' 0 k r * gamRow mat tr θ' S₀ (eg e₀) r else 0)
        + pg θ 0 k s * (pg θ 3 s s * (pg θ 0 s s * (x - e s))) := by
    rw [← Fintype.sum_ite_eq' s' (fun _ => pg θ 0 k s * (pg θ 3 s s * (pg θ 0 s s * (x - e s)))),
      ← sum_add_distrib]
    refine sum_congr rfl fun r _ => ?_
    split_ifs with hrc hrs hrs
    · subst hrs
      rw [hgam _ _ hrc, hgs, pg_restrP h θ 0 (Nat.lt_succ_self k) hs1]
      ring
    · rw [hgam _ _ hrc, add_zero]
      congr 1
      unfold gamRow aRow
      rw [heg r fun h' => hrs (Fin.ext h')]
    · exact absurd (hrs ▸ hc) hrc
    · rw [add_zero]
  rw [hsplit]
  have haRow : aRow mat tr θ' S₁ (eg e₁) k = aRow mat tr θ' S₀ (eg e₀) k := by
    unfold aRow
    rw [heg k (Nat.ne_of_gt hsk), hsum k _ le_rfl rfl]
  rw [haRow, hsum k _ le_rfl rfl]
  simp only [Fin.val_castLE, Fin.val_last]
  ring

/-- The slope of Z^k in the row coordinate j: 0 before j, L_jj at j, L_kj λ_j L_jj after it. -/
def blkSlope {u : ℕ} (θ : ParG u) (k j : ℕ) : ℝ :=
  if k < j then 0 else if k = j then pg θ 0 j j else pg θ 0 k j * (pg θ 3 j j * pg θ 0 j j)

variable (φ) in
/-- **A combination of a block's G-vars is affine in each row coordinate of the block**, with slope
    Σ_k b_k `blkSlope` k j (b supported in a block [B, a] of one class). -/
lemma sum_zG_update {u a B : ℕ} (θ : ParG u) (hblk : ∀ i, B ≤ i → i ≤ a → cls mat tr i = cls mat tr a)
    (b : ℕ → ℝ) (hb : ∀ k, b k ≠ 0 → B ≤ k ∧ k ≤ a) (e : Fin u → ℝ) (j : Fin u) (hBj : B ≤ (j : ℕ))
    (hja : (j : ℕ) ≤ a) (x : ℝ) :
    ∑ k : Fin u, b k * zG mat tr σ φ u θ (Function.update e j x) k
      = ∑ k : Fin u, b k * zG mat tr σ φ u θ e k + (∑ k : Fin u, b k * blkSlope θ k j) * (x - e j) := by
  rw [sum_mul, ← sum_add_distrib]
  refine sum_congr rfl fun k _ => ?_
  by_cases hk : b k = 0
  · simp [hk]
  obtain ⟨hBk, hka⟩ := hb k hk
  rw [mul_assoc, ← mul_add]
  congr 1
  unfold blkSlope
  rcases lt_trichotomy k j with hkj | rfl | hkj
  · rw [show zG mat tr σ φ u θ (Function.update e j x) k = zG mat tr σ φ u θ e k from
      stG_update_lt mat tr σ φ θ e j x k hkj 0, ite_eq_left (Fin.lt_def.1 hkj), zero_mul, add_zero]
  · rw [zG_update_self, ite_eq_right (lt_irrefl _), ite_eq_left rfl]
  · rw [zG_update_cls mat tr σ φ θ e hkj x ((hblk j hBj hja).trans (hblk k hBk hka).symm) fun i hji hik => by
        rw [hblk i (hBj.trans hji.le) (hik.le.trans hka), ← hblk k hBk hka]
        exact cls_ne_opp mat tr k, ite_eq_right (not_lt.2 (Fin.le_def.1 hkj.le)),
      ite_eq_right (Nat.ne_of_gt (Fin.lt_def.1 hkj))]
    ring

variable (ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)

/-- **A combination of a block's G-vars that no row coordinate of the block moves is an L² relation of its inputs**:
    for a block [B, a] of one class, a later use u (u < K) of the same matrix and coefficients b supported in the
    block with zero slope in every row coordinate of the block (`sum_zG_update`), Σ_k b_k x̃^k is a fixed combination
    of the inputs of the class before B, at every Gaussian row. -/
theorem limit_span_of_frozen (hφ : JointPL φ) {K u a B : ℕ} (hu : u < K) (hau : a < u) (hBa : B ≤ a)
    (hmat : mat u = mat a) (hblk : ∀ i, B ≤ i → i ≤ a → cls mat tr i = cls mat tr a) (b : ℕ → ℝ)
    (hb : ∀ k, b k ≠ 0 → B ≤ k ∧ k ≤ a)
    (hfz : ∀ j, B ≤ j → j ≤ a → ∑ k : Fin u, b k * blkSlope (thetaStarG mat tr σ φ ψ K u) k j = 0) :
    ∃ β : ℕ → ℝ, ∀ ξ : Fin u → ℝ,
      ∑ k : Fin u, b k * inpM σ φ (thetaStarG mat tr σ φ ψ K u) u k (zG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u) ξ)
        = ∑ s : Fin B, if cls mat tr s = cls mat tr a then
            β s * inpM σ φ (thetaStarG mat tr σ φ ψ K u) u s (zG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u) ξ)
          else 0 := by
  set θ := thetaStarG mat tr σ φ ψ K u with hθ
  set L := cholRec (cls mat tr) (gramG mat tr σ φ u θ) with hL
  have hpL : ∀ k j : ℕ, k < u → j ≤ k → pg θ 0 k j = L k j := fun k j hk hj => pg_star_chol mat tr σ ψ hφ hk hj
  have hLz : ∀ j k : ℕ, j < k → L j j = 0 → L k j = 0 := fun j k hjk h0 => by
    by_cases hc : cls mat tr j = cls mat tr k
    · rw [hL, cholRec_lt_same _ _ hjk hc, ← hL, h0, div_zero]
    · exact cholRec_lt_ne _ _ hjk hc
  -- 1. zero slopes: Σ_k b_k L_kj = 0 for every j of the block
  have h0 : ∀ j : ℕ, B ≤ j → j ≤ a → ∑ k : Fin u, b k * L k j = 0 := by
    intro j hBj hja
    have hju : j < u := lt_of_le_of_lt hja hau
    set lamL := pg θ 3 j j * pg θ 0 j j
    have hΔ : ∀ k : Fin u, blkSlope θ k j = L k j * if (k : ℕ) = j then 1 else lamL := fun k => by
      unfold blkSlope
      rcases lt_trichotomy (k : ℕ) j with hkj | hkj | hkj
      · rw [ite_eq_left hkj, hL, cholRec_gt _ _ hkj, zero_mul]
      · rw [ite_eq_right (not_lt.2 hkj.ge), ite_eq_left hkj, ite_eq_left hkj, hpL j j hju le_rfl, hkj, mul_one]
      · rw [ite_eq_right (not_lt.2 hkj.le), ite_eq_right (Nat.ne_of_gt hkj), ite_eq_right (Nat.ne_of_gt hkj),
          hpL k j k.isLt hkj.le]
    have hsum : ∑ k : Fin u, b k * (L k j * if (k : ℕ) = j then 1 else lamL) = 0 := by
      rw [← hfz j hBj hja]
      exact sum_congr rfl fun k _ => by rw [hΔ k]
    by_cases hjj : L j j = 0
    · exact sum_eq_zero fun k _ => by
        rcases lt_trichotomy (k : ℕ) j with hkj | hkj | hkj
        · rw [hL, cholRec_gt _ _ hkj, mul_zero]
        · rw [hkj, hjj, mul_zero]
        · rw [hLz j k hkj hjj, mul_zero]
    · have hl : lamL = 1 := by
        show pg θ 3 j j * pg θ 0 j j = 1
        rw [show pg θ 3 j j = _ from pg_star_inv mat tr σ ψ hφ hju hu (hmat.trans ((cls_eq_iff mat tr).1 (hblk j hBj hja)).1.symm),
          hpL j j hju le_rfl, ← hL, inv_mul_cancel₀ hjj]
      rw [← hsum]
      refine sum_congr rfl fun k _ => ?_
      split_ifs <;> simp [hl]
  -- 2. Gram-Schmidt in L²
  have hXpl : ∀ a', Plx fun ξ => inpM σ φ θ u a' (zG mat tr σ φ u θ ξ) := fun a' => by
    obtain ⟨L', p, h⟩ := (locPL_inp_zGM mat tr σ φ hφ θ a').pl_at
    exact LocPL.of_pl h
  have hDpl : ∀ s, Plx fun ξ => sg (stG mat tr σ φ u θ ξ) 1 s := fun s => by
    obtain ⟨L', p, h⟩ := (locPL_sg (locPL_stGM mat tr σ φ hφ u θ) 1 s).pl_at
    exact LocPL.of_pl h
  let X : ℕ → plSub u := fun a' => ⟨fun ξ => inpM σ φ θ u a' (zG mat tr σ φ u θ ξ), hXpl a'⟩
  let D : ℕ → plSub u := fun s => ⟨fun ξ => sg (stG mat tr σ φ u θ ξ) 1 s, hDpl s⟩
  have hΓ : gramB (l2Form u) X = gramG mat tr σ φ u θ := rfl
  have hD : ∀ s < u, cls mat tr s = cls mat tr a → D s = (L s s)⁻¹ •
      (X s - ∑ t : Fin s, if cls mat tr t = cls mat tr a then L s t • D t else 0) := by
    intro s hs hc
    apply Subtype.ext
    funext ξ
    simp only [X, D, Submodule.coe_smul, Submodule.coe_sub, Submodule.coe_sum, Pi.smul_apply, Pi.sub_apply,
      Finset.sum_apply, smul_eq_mul]
    rw [sg_dir_rec mat tr σ φ hs θ ξ, pg_star_inv mat tr σ ψ hφ hs hu (hmat.trans ((cls_eq_iff mat tr).1 hc).1.symm)]
    congr 2
    refine Finset.sum_congr rfl fun t _ => ?_
    rw [hc]
    split_ifs with htc
    · rw [pg_star_chol mat tr σ ψ hφ hs t.isLt.le]
      simp [hθ, hL]
    · simp
  have hsymm : ∀ f g, l2Form u f g = l2Form u g f := fun f g => by
    simp only [l2Form_apply]
    congr 1
    funext ξ
    ring
  have hpos : ∀ f, 0 ≤ l2Form u f f := fun f => by
    rw [l2Form_apply]
    exact integral_nonneg fun ξ => mul_self_nonneg _
  obtain ⟨-, -, hR, -⟩ := gs_bilin0 (l2Form u) (cls mat tr) X hsymm hpos D
    (fun s hs hc => by rw [hΓ]; exact hD s (hs.trans hau) hc)
  rw [hΓ] at hR
  -- the null part of each input of the block
  set N : ℕ → plSub u := fun k => X k - ∑ t : Fin k, (if cls mat tr t = cls mat tr a then L k t • D t else 0)
    - L k k • D k
  have hN : ∀ k, B ≤ k → k ≤ a → l2Form u (N k) (N k) = 0 := by
    intro k hBk hka
    have hc := hblk k hBk hka
    have hDk := hD k (lt_of_le_of_lt hka hau) hc
    by_cases hkk : L k k = 0
    · have : N k = X k - ∑ t : Fin k, (if cls mat tr t = cls mat tr a then L k t • D t else 0) := by
        simp only [N, hkk, zero_smul, sub_zero]
      have h := hR k hka hc
      simp only [← hL, hkk, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow] at h
      rw [this]
      exact h
    · have : N k = 0 := by
        simp only [N]
        rw [hDk, smul_smul, mul_inv_cancel₀ hkk, one_smul, sub_self]
      simp [this]
  -- Σ_k b_k x̃^k − Σ_(t<B) e_t dir_t is null
  set e : ℕ → ℝ := fun t => ∑ k : Fin u, b k * L k t
  have hrow : ∀ k : Fin u, B ≤ (k : ℕ) → (k : ℕ) ≤ a →
      X k = ∑ t : Fin u, (if cls mat tr t = cls mat tr a then L k t • D t else 0) + N k := by
    intro k hBk hka
    set F : ℕ → plSub u := fun t => if cls mat tr t = cls mat tr a then L k t • D t else 0
    have hsplit : ∑ t : Fin u, F t = ∑ t : Fin k, F t + L k k • D k := by
      rw [Fin.sum_univ_eq_sum_range F u, Fin.sum_univ_eq_sum_range F k, ← sum_range_add_sum_Ico _ k.isLt.le]
      congr 1
      rw [Finset.sum_eq_single_of_mem (k : ℕ) (by simp)]
      · simp only [F, ite_eq_left (hblk k hBk hka)]
      · intro t ht htk
        rw [Finset.mem_Ico] at ht
        simp only [F]
        rw [hL, cholRec_gt _ _ (lt_of_le_of_ne ht.1 (Ne.symm htk)), zero_smul, ite_self]
    change X k = ∑ t : Fin u, F t + N k
    rw [hsplit]
    simp only [N, F]
    abel
  set Z : plSub u := ∑ k : Fin u, b k • X k
    - ∑ t : Fin B, if cls mat tr t = cls mat tr a then e t • D t else 0
  have hZ : Z = ∑ k : Fin u, b k • N k := by
    have h1 : ∑ k : Fin u, b k • X k = ∑ t : Fin u, (if cls mat tr t = cls mat tr a then e t • D t else 0)
        + ∑ k : Fin u, b k • N k := by
      have : ∀ k : Fin u, b k • X k = b k • ∑ t : Fin u, (if cls mat tr t = cls mat tr a then L k t • D t else 0)
          + b k • N k := fun k => by
        by_cases hk : b k = 0
        · simp [hk]
        · obtain ⟨hBk, hka⟩ := hb k hk
          rw [hrow k hBk hka, smul_add]
      rw [sum_congr rfl fun k _ => this k, sum_add_distrib]
      congr 1
      simp only [smul_sum, e, sum_smul]
      rw [sum_comm]
      refine sum_congr rfl fun t _ => ?_
      split_ifs
      · exact sum_congr rfl fun k _ => by rw [smul_smul]
      · simp
    have h2 : ∑ t : Fin u, (if cls mat tr t = cls mat tr a then e t • D t else 0)
        = ∑ t : Fin B, if cls mat tr t = cls mat tr a then e t • D t else 0 := by
      rw [Fin.sum_univ_eq_sum_range (fun t => if cls mat tr t = cls mat tr a then e t • D t else 0),
        Fin.sum_univ_eq_sum_range (fun t => if cls mat tr t = cls mat tr a then e t • D t else 0),
        ← sum_range_add_sum_Ico _ (hBa.trans hau.le)]
      refine (add_eq_left.2 (sum_eq_zero fun t ht => ?_))
      rw [Finset.mem_Ico] at ht
      have het : e t = 0 := by
        by_cases hta : t ≤ a
        · exact h0 t ht.1 hta
        · refine sum_eq_zero fun k _ => ?_
          by_cases hk : b k = 0
          · rw [hk, zero_mul]
          · rw [hL, cholRec_gt _ _ (lt_of_le_of_lt (hb k hk).2 (not_le.1 hta)), mul_zero]
      rw [het, zero_smul, ite_self]
    simp only [Z, h1, h2, add_sub_cancel_left]
  have hZZ : l2Form u Z Z = 0 := by
    rw [show l2Form u Z Z = l2Form u Z (∑ k : Fin u, b k • N k) by rw [← hZ], map_sum]
    refine sum_eq_zero fun k _ => ?_
    by_cases hk : b k = 0
    · rw [hk, zero_smul, map_zero]
    · obtain ⟨hBk, hka⟩ := hb k hk
      rw [map_smul, psd_orth (l2Form u) hsymm hpos (hN k hBk hka), smul_zero]
  -- 3. a null pseudo-Lipschitz function vanishes everywhere
  have hZ0 : ∀ ξ, (Z : (Fin u → ℝ) → ℝ) ξ = 0 := by
    obtain ⟨Lr, p, hpl⟩ := Z.2.pl
    by_contra hne
    obtain ⟨y, hy⟩ := not_forall.1 hne
    have := isOpenPosMeasure_stdPi u
    have hp := integral_pos_of_integrable_nonneg_nonzero (μ := stdPi u) (x := y)
      (hpl.continuous.mul hpl.continuous) (integrable_sq_of_pl hpl) (fun ξ => mul_self_nonneg _) (mul_ne_zero hy hy)
    rw [l2Form_apply] at hZZ
    simp only [Pi.mul_apply] at hp
    linarith
  -- 4. the directions before B are combinations of the inputs before B
  have hcB : cls mat tr B = cls mat tr a := hblk B le_rfl hBa
  have hdir : ∀ t < B, cls mat tr t = cls mat tr B →
      D t ∈ Submodule.span ℝ (Set.range fun t : Fin B => if cls mat tr t = cls mat tr B then X t else 0) :=
    dir_mem_span (c := cls mat tr) X L (fun s => (L s s)⁻¹) D fun s hs hc => by
      rw [hcB]
      exact hD s (hs.trans (lt_of_le_of_lt hBa hau)) (hc.trans hcB)
  have hmem : (∑ t : Fin B, if cls mat tr t = cls mat tr a then e t • D t else 0)
      ∈ Submodule.span ℝ (Set.range fun t : Fin B => if cls mat tr t = cls mat tr B then X t else 0) := by
    refine Submodule.sum_mem _ fun t _ => ?_
    split_ifs with htc
    · exact Submodule.smul_mem _ _ (hdir t t.isLt (htc.trans hcB.symm))
    · exact Submodule.zero_mem _
  obtain ⟨f, hf⟩ := (Submodule.mem_span_range_iff_exists_fun ℝ).1 hmem
  refine ⟨fun s => if h : s < B then f ⟨s, h⟩ else 0, fun ξ => ?_⟩
  have hev := congrArg (fun F : plSub u => (F : (Fin u → ℝ) → ℝ) ξ) hf
  have hz := hZ0 ξ
  simp only [Z, Submodule.coe_sub, Submodule.coe_sum, Submodule.coe_smul, Pi.sub_apply, Finset.sum_apply,
    Pi.smul_apply, smul_eq_mul, sub_eq_zero] at hz
  simp only [Submodule.coe_sum, Submodule.coe_smul, Finset.sum_apply, Pi.smul_apply, smul_eq_mul] at hev
  change ∑ k : Fin u, b k * (X k : (Fin u → ℝ) → ℝ) ξ = _
  rw [hz, ← hev]
  refine Finset.sum_congr rfl fun t _ => ?_
  simp only [Fin.is_lt, ↓reduceDIte, Fin.eta, hcB]
  split_ifs <;> simp [X]

end TensorEngine.Programs.GenX
