/- The W_O pivots of the attention Adam program at every step.

   Moving the transposed G-vars v̂_0, ..., v̂_(t−1) in turn sets the W_V history Y_r = v̂_r − η za_r to any y
   (`hRow_hist`), so an identity between forward inputs of W_O of steps ≤ t at every Gaussian row is an identity between
   their W_V events along every history (`evt_of_inp`). Hence:
   * a zero forward pivot at (t, p) forces `StructRel c t p` at the limit moments (`pivot_fo`);
   * a zero transposed pivot at t + 1 forces `EvtRel c t κ_t` at the limit moments (`pivot_bo`): v_(t+1) reads the
     step-t forward G-vars through Σ_p ℓ'_p(f_tp) Ŷ_tp only, which either moves with a row coordinate of their block
     (then v_(t+1) moves, `pivot_bo_move`) or is frozen, and then Σ_p ℓ'_p A_tp is a combination of the inputs of the
     earlier steps (`GenX.limit_span_of_frozen`);
   * `EvtRel c t a` fails when ⟨Σ_q a_q x_q, k_(t−1)⟩ ≠ 0 (`not_evtRel`): along the history (0, ..., 0, σ) only the
     newest Adam entry is nonzero, and Adam's update moves with its sign. -/
import TensorEngine.Proofs.AttentionAdam.PivotTwo
import TensorEngine.Proofs.Programs.Degenerate.Block

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.AttentionAdam.Prog

open GenX Ops

variable {S d : ℕ} {c : Cfg S d} {T : ℕ}

variable (c T) in
/-- The limit input of instruction s at the Gaussian row ξ of stage u. -/
abbrev pInp (u s : ℕ) (ξ : Fin u → ℝ) : ℝ :=
  GenX.inpM (fun _ => 1) (idealPhi c (Ostar c T)) (pTh c T u) u s
    (GenX.zG (aMat S d T) (aTr S d) (fun _ => 1) (idealPhi c (Ostar c T)) u (pTh c T u) ξ)

variable (c T) in
/-- The W_V history at the row ξ: Y_r = v̂_r − η za_r. -/
def hist (u : ℕ) (ξ : Fin u → ℝ) (r : ℕ) : ℝ :=
  pRow c T u ξ (idx (.bo r : Slot S d))
    - c.adam.η * idealZ c (Ostar c T) (pRow c T u ξ) (pMom c T u) (idx (.za r : Slot S d))

variable (c T) in
/-- The row with history y_0, ..., y_(n−1): v̂_0, ..., v̂_(n−1) moved in turn. -/
def hRow (u : ℕ) (y : ℕ → ℝ) : ℕ → Fin u → ℝ
  | 0 => 0
  | n + 1 => if h : idx (.bo n : Slot S d) < u then
      Function.update (hRow u y n) ⟨_, h⟩ (hRow u y n ⟨_, h⟩ + (y n - hist c T u (hRow u y n) n)
        / GenX.pg (pTh c T u) 0 (idx (.bo n : Slot S d)) (idx (.bo n : Slot S d)))
    else hRow u y n

/-- Moving a row coordinate from base(4 + 10 r) on leaves za_r. -/
lemma za_update {u r : ℕ} (ξ : Fin u → ℝ) (j : Fin u) (x : ℝ) (hj : base S d (4 + 10 * r) ≤ j) :
    idealZ c (Ostar c T) (pRow c T u (Function.update ξ j x)) (pMom c T u) (idx (.za r : Slot S d))
      = idealZ c (Ostar c T) (pRow c T u ξ) (pMom c T u) (idx (.za r : Slot S d)) := by
  rw [z_za, z_za, oHist_congr .bwd r ((row_agree ξ j x).mono hj) ((z_agree ξ j x).mono hj)]

/-- `hRow` moves no row coordinate below v̂_0. -/
lemma hRow_low (u : ℕ) (y : ℕ → ℝ) : ∀ n, Agree (idx (.bo 0 : Slot S d)) (pRow c T u (hRow c T u y n)) (pRow c T u 0)
  | 0 => fun _ _ => rfl
  | n + 1 => fun i hi => by
    simp only [hRow]
    split_ifs with h
    · have h0 : idx (.bo 0 : Slot S d) ≤ idx (.bo n : Slot S d) := by
        simp only [idx, Slot.major, Slot.minor]
        exact Nat.add_le_add_right (base_mono (by omega)) 0
      rw [row_agree _ _ _ i (hi.trans_le h0)]
      exact hRow_low u y n i hi
    · exact hRow_low u y n i hi

/-- **The row `hRow` has history y** at the steps r < n, when v̂_0, ..., v̂_(n−1) have nonzero slopes. -/
lemma hRow_hist {u : ℕ} (y : ℕ → ℝ) : ∀ n, (∀ r < n, idx (.bo r : Slot S d) < u) →
    (∀ r < n, GenX.pg (pTh c T u) 0 (idx (.bo r : Slot S d)) (idx (.bo r : Slot S d)) ≠ 0) →
    ∀ r < n, hist c T u (hRow c T u y n) r = y r
  | 0 => fun _ _ r hr => absurd hr (Nat.not_lt_zero r)
  | n + 1 => fun hu hL r hr => by
    have h := hu n (Nat.lt_succ_self n)
    set j : Fin u := ⟨_, h⟩
    set ξ := hRow c T u y n
    have hst : hRow c T u y (n + 1) = Function.update ξ j (ξ j + (y n - hist c T u ξ n)
        / GenX.pg (pTh c T u) 0 (idx (.bo n : Slot S d)) (idx (.bo n : Slot S d))) := by
      simp only [hRow, h, ↓reduceDIte, ξ, j]
    rw [hst]
    rcases (Nat.lt_succ_iff_lt_or_eq.1 hr) with hr | rfl
    · have hrj : idx (.bo r : Slot S d) < j := idx_lt_idx (by simp only [Slot.major]; omega)
      unfold hist
      rw [row_update_lt _ _ _ hrj, za_update _ _ _ (base_le_bo n (by omega))]
      exact hRow_hist y n (fun r' hr' => hu r' (hr'.trans (Nat.lt_succ_self n)))
        (fun r' hr' => hL r' (hr'.trans (Nat.lt_succ_self n))) r hr
    · unfold hist
      rw [show idx (.bo r : Slot S d) = j from rfl, row_update_self, za_update _ _ _ (base_le_bo r (by omega)),
        add_sub_cancel_left, mul_div_cancel₀ _ (hL r (Nat.lt_succ_self r))]
      ring

/-- The forward input of W_O at (t', r) at stage u: Σ_q P_t'rq (V_0q − η N_t'q). -/
lemma pInp_fo (t' : ℕ) (r : Fin S) {u : ℕ} (hr : idx (.fo t' r : Slot S d) ≤ u) (ξ : Fin u → ℝ) :
    pInp c T u (idx (.fo t' r : Slot S d)) ξ = ∑ q, attnW (d := d) (pMom c T u) t' r q
      * (pRow c T u ξ (idx (.fw 2 q : Slot S d))
        - c.adam.η * idealZ c (Ostar c T) (pRow c T u ξ) (pMom c T u) (idx (.zf 2 t' q : Slot S d))) := by
  unfold pInp
  rw [inp_stage c T hr]
  simp only [phiRow, dec_idx, phiSlot]
  exact aR_ideal T t' r

/-- **An identity of forward inputs of W_O at every Gaussian row is an identity of W_V events along every
    history**: if Σ_r α_r A_tr = Σ_(t'<t) Σ_r δ_t'r A_t'r at every row of stage u (u < K, base(8 + 10 t) ≤ u, the
    transposed pivots of the steps 1, ..., t − 1 nonzero, η ≠ 0), the step-t event of Σ_r α_r P_tr is the sum of the
    step-t' events of Σ_r δ_t'r P_t'r at the limit moments, along every history y. -/
theorem evt_of_inp (hc : Reg c) (hη : c.adam.η ≠ 0) {t u : ℕ} (hK : u < K S d T) (htu : base S d (8 + 10 * t) ≤ u)
    (hbo : ∀ r, 1 ≤ r → r < t → pPiv c T (idx (.bo r : Slot S d))) (α : Fin S → ℝ)
    (hα : ∀ r, α r ≠ 0 → idx (.fo t r : Slot S d) ≤ u) (δ : ℕ → Fin S → ℝ)
    (h : ∀ ξ : Fin u → ℝ, ∑ r, α r * pInp c T u (idx (.fo t r : Slot S d)) ξ
      = ∑ t' : Fin t, ∑ r, δ t' r * pInp c T u (idx (.fo t' r : Slot S d)) ξ) (y : ℕ → ℝ) :
    evt c (mStar c T (Ostar c T)) t y (fun q => ∑ r, α r * attnW (d := d) (mStar c T (Ostar c T)) t r q)
      = ∑ t' : Fin t, evt c (mStar c T (Ostar c T)) t' y
          (fun q => ∑ r, δ t' r * attnW (d := d) (mStar c T (Ostar c T)) t' r q) := by
  have hφ := jointPL_idealPhi hc (outerPL_star T hc)
  set M := pMom c T u
  set R := pRow c T u
  set Z : (Fin u → ℝ) → ℕ → ℝ := fun ξ => idealZ c (Ostar c T) (R ξ) M
  set A : Fin S → ℝ := fun q => ∑ r, α r * attnW (d := d) M t r q
  set B : ℕ → Fin S → ℝ := fun t' q => ∑ r, δ t' r * attnW (d := d) M t' r q
  -- the transposed uses of the steps r < t come before u, with nonzero slopes
  have hu : ∀ r < t, idx (.bo r : Slot S d) < u := fun r hr =>
    (idx_lt_base_of (by simp only [Slot.major]; omega)).trans_le htu
  have hL : ∀ r < t, GenX.pg (pTh c T u) 0 (idx (.bo r : Slot S d)) (idx (.bo r : Slot S d)) ≠ 0 := by
    intro r hr
    rcases Nat.eq_zero_or_pos r with rfl | hr1
    · refine slope_ne hφ (hu 0 hr) (pivot_bo0 T hc (Nat.pos_of_ne_zero fun hT => ?_))
      subst hT
      exact absurd (htu.trans_lt hK) (not_lt.2 (base_mono (by omega)))
    · exact slope_ne hφ (hu r hr) (hbo r hr1 hr)
  -- the identity at a row: the V part equals η times the event part
  have hrow : ∀ ξ, ∑ q, (A q - ∑ t' : Fin t, B t' q) * R ξ (idx (.fw 2 q : Slot S d))
      = c.adam.η * (evt c M t (hist c T u ξ) A - ∑ t' : Fin t, evt c M t' (hist c T u ξ) (B t')) := by
    intro ξ
    have hl : ∀ t' (Γ : Fin S → ℝ), (∀ r, Γ r ≠ 0 → idx (.fo t' r : Slot S d) ≤ u) →
        ∑ r, Γ r * pInp c T u (idx (.fo t' r : Slot S d)) ξ
          = ∑ q, (∑ r, Γ r * attnW (d := d) M t' r q) * R ξ (idx (.fw 2 q : Slot S d))
            - c.adam.η * evt c M t' (hist c T u ξ) (fun q => ∑ r, Γ r * attnW (d := d) M t' r q) := by
      intro t' Γ hΓ
      have hz : ∀ a : Fin S → ℝ, ∑ q, a q * Z ξ (idx (.zf 2 t' q : Slot S d)) = evt c M t' (hist c T u ξ) a :=
        fun a => sum_zf2_evt T hc t' a
      rw [← hz]
      have e : ∀ r, Γ r * pInp c T u (idx (.fo t' r : Slot S d)) ξ = ∑ q, Γ r * attnW (d := d) M t' r q
          * (R ξ (idx (.fw 2 q : Slot S d)) - c.adam.η * Z ξ (idx (.zf 2 t' q : Slot S d))) := fun r => by
        by_cases hr : Γ r = 0
        · simp [hr]
        · rw [pInp_fo t' r (hΓ r hr), mul_sum]
          exact sum_congr rfl fun _ _ => by ring
      simp only [e, mul_sum, sum_mul]
      rw [sum_comm, ← sum_sub_distrib]
      exact sum_congr rfl fun _ _ => by rw [← sum_sub_distrib]; exact sum_congr rfl fun _ _ => by ring
    have h1 := hl t α hα
    have h2 : ∀ t' : Fin t, ∑ r, δ t' r * pInp c T u (idx (.fo t' r : Slot S d)) ξ
        = ∑ q, B t' q * R ξ (idx (.fw 2 q : Slot S d)) - c.adam.η * evt c M t' (hist c T u ξ) (B t') :=
      fun t' => hl t' (δ t') fun r _ => (idx_lt_base_of (m := 8 + 10 * t)
        (by have := t'.isLt; simp only [Slot.major]; omega)).le.trans htu
    rw [h ξ, sum_congr rfl fun t' _ => h2 t', sum_sub_distrib, ← mul_sum] at h1
    simp only [sum_mul] at h1
    simp only [A, sub_mul, sum_sub_distrib, sum_mul]
    rw [sum_comm (s := univ) (t := univ) (f := fun q (t' : Fin t) => B t' q * R ξ (idx (.fw 2 q : Slot S d)))]
    linear_combination -h1
  -- at the row with history y versus the zero history
  have hV : ∀ y' q, R (hRow c T u y' t) (idx (.fw 2 q : Slot S d)) = R 0 (idx (.fw 2 q : Slot S d)) :=
    fun y' q => hRow_low u y' t _ (idx_lt_idx (by simp only [Slot.major]; omega))
  have hE : ∀ y', ∀ t' ≤ t, ∀ a, evt c M t' (hist c T u (hRow c T u y' t)) a = evt c M t' y' a :=
    fun y' t' ht' a => evt_congr c (fun _ _ => rfl) (fun r hr => hRow_hist y' t hu hL r (by omega)) a
  have hy := hrow (hRow c T u y t)
  have h0 := hrow (hRow c T u 0 t)
  simp only [hV] at hy h0
  rw [hE y t le_rfl, sum_congr rfl fun (t' : Fin t) _ => hE y t' t'.isLt.le _] at hy
  rw [hE 0 t le_rfl, sum_congr rfl fun (t' : Fin t) _ => hE 0 t' t'.isLt.le _, evt_zero,
    sum_congr rfl fun t' _ => evt_zero _ _ _, sum_const_zero, sub_zero, mul_zero] at h0
  have hM : Agree (base S d (8 + 10 * t)) M (mStar c T (Ostar c T)) := (pMom_mStar hK.le).mono htu
  have hP : ∀ t' ≤ t, attnW (d := d) M t' = attnW (d := d) (mStar c T (Ostar c T)) t' :=
    fun t' ht' => attnW_congr hM (by omega)
  have hκ : ∀ t' ≤ t, ∀ a, evt c M t' y a = evt c (mStar c T (Ostar c T)) t' y a :=
    fun t' ht' a => evt_congr c (fun r hr => kapW_congr c hM (by omega)) (fun _ _ => rfl) a
  have key := sub_eq_zero.1 ((mul_eq_zero.1 (hy.symm.trans h0)).resolve_left hη)
  rw [hκ t le_rfl, sum_congr rfl fun (t' : Fin t) _ => hκ t' t'.isLt.le _] at key
  simp only [A, B, hP t le_rfl] at key
  rw [key]
  exact sum_congr rfl fun (t' : Fin t) _ => by rw [hP t' t'.isLt.le]

/-- **A zero forward pivot of W_O at (t, p) forces `StructRel c t p` at the limit moments**, given η ≠ 0 and the
    transposed pivots of the steps 1, ..., t − 1. -/
theorem pivot_fo (hc : Reg c) (hη : c.adam.η ≠ 0) {t : ℕ} {p : Fin S} (hK : idx (.fo t p : Slot S d) < K S d T)
    (hbo : ∀ r, 1 ≤ r → r < t → pPiv c T (idx (.bo r : Slot S d)))
    (hrel : ¬ StructRel c t p (mStar c T (Ostar c T))) : pPiv c T (idx (.fo t p : Slot S d)) := by
  set u := idx (.fo t p : Slot S d)
  intro h0
  obtain ⟨β, hβ⟩ := GenX.limit_span_of_pivot_zero _ _ _ _ (jointPL_idealPhi hc (outerPL_star T hc)) hK h0
  set γ : Fin S → ℝ := fun r => if r < p then β (idx (.fo t r : Slot S d)) else 0
  set δ : ℕ → Fin S → ℝ := fun t' r => β (idx (.fo t' r : Slot S d))
  -- every earlier use of the class is a W_O use (t', r) before (t, p)
  have hterm : ∀ ξ (s : Fin u), (if cls (aMat S d T) (aTr S d) s = cls (aMat S d T) (aTr S d) u then
      β s * pInp c T u s ξ else 0) = ∑ x : Fin (t + 1) × Fin S, if (s : ℕ) = idx (.fo x.1 x.2 : Slot S d) then
        β s * pInp c T u s ξ else 0 := fun ξ s => by
    split_ifs with hcl
    · obtain ⟨t', r, hsr, ht'⟩ := cls_fo hK s.isLt hcl
      have ht1 : t' < t + 1 := by rcases ht' with h | ⟨rfl, -⟩ <;> omega
      rw [Fintype.sum_eq_single ((⟨t', ht1⟩ : Fin (t + 1)), r) fun x hx => ite_eq_right fun h => hx ?_]
      · simp only [hsr, ↓reduceIte]
      · have hx' := idx_inj (hsr.symm.trans h)
        simp only [Slot.fo.injEq] at hx'
        exact Prod.ext (Fin.ext hx'.1.symm) hx'.2.symm
    · exact (sum_eq_zero fun x _ => ite_eq_right fun h => absurd (by
        rw [h]
        exact cls_fo_fo T _ t _ p) hcl).symm
  have hsum : ∀ ξ, pInp c T u u ξ = ∑ r, γ r * pInp c T u (idx (.fo t r : Slot S d)) ξ
      + ∑ t' : Fin t, ∑ r, δ t' r * pInp c T u (idx (.fo t' r : Slot S d)) ξ := by
    intro ξ
    have e := hβ ξ
    simp only [hterm ξ] at e
    rw [sum_comm, Fintype.sum_prod_type, Fin.sum_univ_castSucc] at e
    simp only [sum_fin_ite (fun s => β s * pInp c T u s ξ)] at e
    have hlt : ∀ (t' : Fin t) (r : Fin S), idx (.fo t' r : Slot S d) < u :=
      fun t' r => idx_lt_idx (by have := t'.isLt; simp only [Slot.major]; omega)
    have hlast : ∀ r : Fin S, (if idx (.fo t r : Slot S d) < u then
        β (idx (.fo t r : Slot S d)) * pInp c T u (idx (.fo t r : Slot S d)) ξ else 0)
        = γ r * pInp c T u (idx (.fo t r : Slot S d)) ξ := fun r => by
      by_cases hr : r < p
      · have h' : idx (.fo t r : Slot S d) < u := Nat.add_lt_add_left (Fin.lt_def.1 hr) _
        rw [ite_eq_left h']
        simp only [γ, hr, ↓reduceIte]
      · rw [ite_eq_right fun h => hr (by
          simp only [u, idx, Slot.minor, Slot.major] at h
          exact Fin.lt_def.2 (by omega))]
        simp only [γ, hr, ↓reduceIte, zero_mul]
    simp only [Fin.val_castSucc, Fin.val_last, ite_eq_left (hlt _ _), hlast] at e
    change pInp c T u u ξ = _ at e
    rw [e, add_comm]
  set α : Fin S → ℝ := fun r => (if r = p then 1 else 0) - γ r
  have hα : ∀ r, α r ≠ 0 → idx (.fo t r : Slot S d) ≤ u := fun r hr => by
    by_contra h
    have hpr : p < r := Fin.lt_def.2 (by simp only [u, idx, Slot.minor, Slot.major] at h; omega)
    exact hr (by simp only [α, γ, hpr.ne', not_lt.2 hpr.le, ↓reduceIte, sub_zero])
  have hin : ∀ ξ, ∑ r, α r * pInp c T u (idx (.fo t r : Slot S d)) ξ
      = ∑ t' : Fin t, ∑ r, δ t' r * pInp c T u (idx (.fo t' r : Slot S d)) ξ := fun ξ => by
    simp only [α, sub_mul, ite_mul, one_mul, zero_mul, sum_sub_distrib, sum_ite_eq', mem_univ, ↓reduceIte]
    rw [hsum ξ, add_sub_cancel_left]
  have he := evt_of_inp hc hη hK (base_le_fo t le_rfl p) hbo α hα δ hin
  refine hrel ⟨γ, fun p' hp' => by simp only [γ, not_lt.2 hp', ↓reduceIte], δ, fun y => ?_⟩
  rw [← he y]
  congr 1
  funext q
  simp only [α, sub_mul, ite_mul, one_mul, zero_mul, sum_sub_distrib, sum_ite_eq', mem_univ, ↓reduceIte]

variable (c) in
/-- **The event relation at step t** for the token combination a: the step-t W_V event of a is a sum of step-t'
    events (t' < t) of combinations of the rows of P_t', along every history y. `StructRel c t p` is this relation for
    a = P_tp − Σ_(p'<p) γ_p' P_tp'. -/
def EvtRel (t : ℕ) (a : Fin S → ℝ) (m : ℕ → ℝ) : Prop :=
  ∃ δ : ℕ → Fin S → ℝ, ∀ y : ℕ → ℝ,
    evt c m t y a = ∑ t' : Fin t, evt c m t' y (fun q => ∑ p', δ t' p' * attnW (d := d) m t' p' q)

/-- The class members before the step-t forward W_O uses are the forward uses of the steps t' < t. -/
lemma sum_cls_fo [NeZero S] {t : ℕ} (hK : idx (.fo t 0 : Slot S d) < K S d T) (f : ℕ → ℝ) :
    ∑ s : Fin (idx (.fo t 0 : Slot S d)), (if cls (aMat S d T) (aTr S d) s
        = cls (aMat S d T) (aTr S d) (idx (.fo t 0 : Slot S d)) then f s else 0)
      = ∑ t' : Fin t, ∑ r : Fin S, f (idx (.fo t' r : Slot S d)) := by
  have hterm : ∀ s : Fin (idx (.fo t 0 : Slot S d)), (if cls (aMat S d T) (aTr S d) s
      = cls (aMat S d T) (aTr S d) (idx (.fo t 0 : Slot S d)) then f s else 0)
      = ∑ x : Fin t × Fin S, if (s : ℕ) = idx (.fo x.1 x.2 : Slot S d) then f s else 0 := fun s => by
    split_ifs with hcl
    · obtain ⟨t', r, hsr, ht'⟩ := cls_fo hK s.isLt hcl
      have ht1 : t' < t := by rcases ht' with h | ⟨-, hr⟩ <;> [exact h; exact absurd hr (not_lt.2 (Fin.zero_le r))]
      rw [Fintype.sum_eq_single ((⟨t', ht1⟩ : Fin t), r) fun x hx => ite_eq_right fun h => hx ?_]
      · simp only [hsr, ↓reduceIte]
      · have hx' := idx_inj (hsr.symm.trans h)
        simp only [Slot.fo.injEq] at hx'
        exact Prod.ext (Fin.ext hx'.1.symm) hx'.2.symm
    · exact (sum_eq_zero fun x _ => ite_eq_right fun h => absurd (by
        rw [h]
        exact cls_fo_fo T _ t _ 0) hcl).symm
  rw [sum_congr rfl fun s _ => hterm s, sum_comm, Fintype.sum_prod_type]
  refine sum_congr rfl fun t' _ => sum_congr rfl fun r _ => ?_
  rw [sum_fin_ite f, ite_eq_left (idx_lt_idx (by have := t'.isLt; simp only [Slot.major]; omega))]

/-- **A zero transposed pivot of W_O at step t + 1 forces `EvtRel c t κ_t` at the limit moments** (κ_t = `kapW`),
    given η ≠ 0, 0 ≤ β₁ < 1 and the transposed pivots of the steps 1, ..., t − 1. -/
theorem pivot_bo [NeZero S] (hc : Reg c) (hη : c.adam.η ≠ 0) (hβ0 : 0 ≤ c.adam.β₁) (hβ1 : c.adam.β₁ < 1) {t : ℕ}
    (hK : idx (.bo (t + 1) : Slot S d) < K S d T) (hbo : ∀ r, 1 ≤ r → r < t → pPiv c T (idx (.bo r : Slot S d)))
    (hrel : ¬ EvtRel c t (kapW c (mStar c T (Ostar c T)) t) (mStar c T (Ostar c T))) :
    pPiv c T (idx (.bo (t + 1) : Slot S d)) := by
  set u := idx (.bo (t + 1) : Slot S d)
  set B := idx (.fo t 0 : Slot S d)
  have hS : S - 1 < S := Nat.sub_lt (Nat.pos_of_neZero S) one_pos
  set a := idx (.fo t ⟨S - 1, hS⟩ : Slot S d)
  have hBa : B ≤ a := Nat.add_le_add_left (Nat.zero_le _) _
  have hau : a < u := idx_lt_idx (by simp only [Slot.major]; omega)
  have hfo : ∀ i, B ≤ i → i ≤ a → ∃ p : Fin S, i = idx (.fo t p : Slot S d) := fun i hBi hia =>
    ⟨⟨i - B, by simp only [B, a, idx, Slot.minor, Slot.major, Fin.val_zero] at hBi hia ⊢; omega⟩, by
      simp only [B, idx, Slot.minor, Slot.major, Fin.val_zero] at hBi ⊢
      omega⟩
  have hblk : ∀ i, B ≤ i → i ≤ a → cls (aMat S d T) (aTr S d) i = cls (aMat S d T) (aTr S d) a := fun i hBi hia => by
    obtain ⟨p, rfl⟩ := hfo i hBi hia
    exact cls_fo_fo T t t p _
  -- the newest readout gradient reads the block through b = Σ_p ℓ'_p(f_tp) δ_(fo t p)
  set ℓ : Fin S → ℝ := fun p => c.dl p (pMom c T u (idx (.fm t p : Slot S d)))
  set b : ℕ → ℝ := fun k => ∑ p, if k = idx (.fo t p : Slot S d) then ℓ p else 0
  have hb : ∀ k, b k ≠ 0 → B ≤ k ∧ k ≤ a := fun k hk => by
    obtain ⟨p, -, hp⟩ := exists_ne_zero_of_sum_ne_zero hk
    have hkp : k = idx (.fo t p : Slot S d) := by_contra fun h => hp (ite_eq_right h)
    subst hkp
    exact ⟨Nat.add_le_add_left (Nat.zero_le _) _, Nat.add_le_add_left (Nat.le_sub_one_of_lt p.isLt) _⟩
  have hsumb : ∀ F : ℕ → ℝ, ∑ k : Fin u, b k * F k = ∑ p, ℓ p * F (idx (.fo t p : Slot S d)) := fun F => by
    simp only [b, sum_mul, ite_mul, zero_mul]
    rw [sum_comm]
    refine sum_congr rfl fun p _ => ?_
    rw [sum_fin_ite (fun k => ℓ p * F k), ite_eq_left (idx_lt_idx (by simp only [Slot.major]; omega))]
  by_cases hs : ∃ j, B ≤ j ∧ j ≤ a ∧ ∑ k : Fin u, b k * GenX.blkSlope (pTh c T u) k j ≠ 0
  · -- the readout gradient moves with a coordinate of the block
    obtain ⟨j, hBj, hja, hsl⟩ := hs
    set jf : Fin u := ⟨j, hja.trans_lt hau⟩
    have hj : base S d (8 + 10 * t) ≤ jf := (Nat.le_add_right _ _).trans hBj
    refine pivot_bo_move hc hη hβ0 hβ1 rfl hK 0 jf hj hsl fun x => ?_
    rw [gvR_update t 0 jf hj x]
    congr 1
    have h := GenX.sum_zG_update (aMat S d T) (aTr S d) (fun _ => 1) (idealPhi c (Ostar c T)) (pTh c T u) hblk b hb 0
      jf hBj hja x
    have hR : ∀ ξ : Fin u → ℝ, ∑ k : Fin u, b k * GenX.zG (aMat S d T) (aTr S d) (fun _ => 1)
        (idealPhi c (Ostar c T)) u (pTh c T u) ξ k = ∑ p, ℓ p * pRow c T u ξ (idx (.fo t p : Slot S d)) := fun ξ => by
      rw [← hsumb]
      refine sum_congr rfl fun k _ => ?_
      simp only [eg, k.isLt, ↓reduceDIte, Fin.eta]
    rw [hR, hR] at h
    simp only [mul_sub, sum_sub_distrib]
    rw [h, Pi.zero_apply]
    ring
  · -- the readout gradient is frozen on the block: Σ_p ℓ'_p A_tp is a combination of earlier inputs
    push Not at hs
    obtain ⟨β, hβ⟩ := GenX.limit_span_of_frozen (aMat S d T) (aTr S d) (fun _ => 1) (idealPsi c (Ostar c T))
      (jointPL_idealPhi hc (outerPL_star T hc)) hK hau hBa (by rw [aMat_bo, aMat_fo]) hblk b hb hs
    have hin : ∀ ξ, ∑ r, ℓ r * pInp c T u (idx (.fo t r : Slot S d)) ξ
        = ∑ t' : Fin t, ∑ r, β (idx (.fo t' r : Slot S d)) * pInp c T u (idx (.fo t' r : Slot S d)) ξ := fun ξ => by
      rw [← hsumb (fun k => pInp c T u k ξ), hβ ξ, show cls (aMat S d T) (aTr S d) a = cls (aMat S d T) (aTr S d) B from cls_fo_fo T t t _ 0]
      exact sum_cls_fo (hK.trans' (idx_lt_idx (s := (.fo t 0 : Slot S d)) (s' := .bo (t + 1))
        (by simp only [Slot.major]; omega))) (fun s => β s * pInp c T u s ξ)
    have he := evt_of_inp hc hη hK (base_le_bo (t + 1) (m := 8 + 10 * t) (by omega)) hbo ℓ
      (fun r _ => (idx_lt_idx (by simp only [Slot.major]; omega)).le) (fun t' r => β (idx (.fo t' r : Slot S d))) hin
    refine (hrel ⟨fun t' r => β (idx (.fo t' r : Slot S d)), fun y => ?_⟩).elim
    rw [← he y]
    congr 1
    funext q
    simp only [kapW, ℓ]
    refine sum_congr rfl fun p _ => ?_
    rw [pMom_mStar hK.le _ (idx_lt_idx (by simp only [Slot.major]; omega)), mul_comm]

/-- **`EvtRel c t a` fails when ⟨Σ_q a_q x_q, k_(t−1)⟩ ≠ 0** (t ≥ 1, 0 ≤ β₁ < 1): along the history
    (0, ..., 0, σ) the earlier events vanish and the step-t event is E[G(σ k_(t−1)·g) w·g], G Adam's update with only
    the newest entry nonzero; σ = ±1 gives E[(G(k·g) − G(−k·g)) w·g] = 0, which is ⟨w, k⟩/‖k‖² times a positive
    number. -/
theorem not_evtRel (hc : Reg c) (hβ0 : 0 ≤ c.adam.β₁) (hβ1 : c.adam.β₁ < 1) {t : ℕ} (ht : 1 ≤ t) {a : Fin S → ℝ}
    {m : ℕ → ℝ} (hw : ∑ b, kTok c a b * kTok c (kapW c m (t - 1)) b ≠ 0) : ¬ EvtRel c t a m := by
  obtain ⟨n, rfl⟩ : ∃ n, t = n + 1 := ⟨t - 1, by omega⟩
  rintro ⟨δ, h⟩
  rw [Nat.add_sub_cancel] at hw
  set k := kTok c (kapW c m n)
  set w := kTok c a
  have hk : k ≠ 0 := fun h0 => hw (by simp [h0])
  set G : ℝ → ℝ := fun z => AdamMlp.adS c.adam fun r : Fin (n + 1) => if (r : ℕ) = n then z else 0
  obtain ⟨L, hL⟩ := adS_pl hc (n + 1)
  have hGc : Continuous G := hL.continuous.comp (continuous_pi fun r => by
    by_cases hr : (r : ℕ) = n
    · simp only [hr, ↓reduceIte]
      exact continuous_id
    · simp only [hr, ↓reduceIte]
      exact continuous_const)
  have hGp : ∀ (s : ℝ), Plx fun ξ => G (s * eTok S 0 k ξ) := fun s =>
    LocPL.comp_pl hL (F := fun r _ ξ => if (r : ℕ) = n then s * eTok S 0 k ξ else 0) fun r => by
      by_cases hr : (r : ℕ) = n
      · simp only [hr, ↓reduceIte]
        exact (plx_const s).mul (plx_eTok S 0 k)
      · simp only [hr, ↓reduceIte]
        exact plx_const 0
  -- along y_σ = (0, ..., 0, σ) the relation reads E[G(σ k·g) w·g] = 0
  have hσ : ∀ σ : ℝ, ∫ ξ, G (σ * eTok S 0 k ξ) * eTok S 0 w ξ ∂(stdPi (K S d 0)) = 0 := by
    intro σ
    set y : ℕ → ℝ := fun r => if r = n then σ else 0
    have hR : ∀ t' : Fin (n + 1), evt c m t' y (fun q => ∑ p', δ t' p' * attnW (d := d) m t' p' q) = 0 :=
      fun t' => by
        rw [evt_congr c (fun _ _ => rfl) (y' := 0) (fun r hr => by
          simp only [y, Pi.zero_apply, ite_eq_right_iff]
          intro h
          have := t'.isLt
          omega), evt_zero]
    have hL' := h y
    rw [sum_eq_zero fun t' _ => hR t', evt_eq 0 hc] at hL'
    rw [← hL']
    refine integral_congr_ae (Filter.Eventually.of_forall fun ξ => ?_)
    dsimp only
    rw [Fin.sum_univ_castSucc, sum_eq_zero fun s _ => ?_, zero_add]
    · simp only [G, Fin.val_last]
      congr 2
      funext r
      simp only [y]
      split_ifs <;> simp [cTok, k, *]
    · simp only [Fin.val_castSucc]
      rw [show (fun r : Fin (s + 1) => y r * cTok c 0 (kapW c m r) ξ) = fun _ => 0 from funext fun r => by
        rw [show y r = 0 from ite_eq_right (by have := r.isLt; have := s.isLt; omega), zero_mul]]
      simp [AdamMlp.adS, AdamMlp.ema, Training.adamUpd]
  -- project w on k and flip
  have hkk : ∑ b, k b * k b ≠ 0 := sum_mul_self_ne hk
  set l := (∑ b, k b * w b) / ∑ b, k b * k b
  have hl : l ≠ 0 := div_ne_zero (by simpa only [mul_comm] using hw) hkk
  have hproj := integral_proj (S := S) (T := 0) (k := ![k]) (f := fun v => G (v 0) - G (-v 0))
    ((hGc.comp (continuous_apply 0)).sub (hGc.comp (continuous_apply 0).neg)).measurable
    (by simpa only [Matrix.cons_val_zero, one_mul, neg_one_mul] using (hGp 1).sub (hGp (-1))) l (v := k) (w := w)
    fun i => by
      fin_cases i
      simp only [Fin.zero_eta, Fin.isValue, Matrix.cons_val_zero, mul_sub, sum_sub_distrib, mul_left_comm _ l,
        ← mul_sum, l]
      rw [div_mul_cancel₀ _ hkk, sub_self]
  simp only [Matrix.cons_val_zero] at hproj
  have h0 : ∫ ξ, (G (eTok S 0 k ξ) - G (-eTok S 0 k ξ)) * eTok S 0 w ξ ∂(stdPi (K S d 0)) = 0 := by
    have h1 := hσ 1
    have h2 := hσ (-1)
    simp only [one_mul, neg_one_mul] at h1 h2
    rw [← sub_self (0 : ℝ)]
    nth_rw 1 [← h1]
    rw [← h2, ← integral_sub]
    · exact integral_congr_ae (Filter.Eventually.of_forall fun ξ => by ring)
    · simpa only [one_mul] using integrable_mul_plx (hGp 1) (plx_eTok S 0 w)
    · simpa only [neg_one_mul] using integrable_mul_plx (hGp (-1)) (plx_eTok S 0 w)
  have hpos := integral_flip_pos (T := 0) hk (F := G) (by simpa only [one_mul] using hGp 1)
    (by simpa only [neg_one_mul] using hGp (-1)) fun z hz => by
      simpa only [G] using adS_flip_pos (t := n) c.adam hβ0 hβ1 hc.εpos (fun _ => 0) hz
  rw [hproj] at h0
  exact mul_ne_zero hl hpos.ne' h0

/-- **`StructRel` fails at position 0 when ⟨x_0, k_(t−1)⟩ ≠ 0** (t ≥ 1, 0 ≤ β₁ < 1): w_0 = x_0 and no earlier
    position (`not_evtRel`). -/
theorem not_structRel_zero [NeZero S] (hc : Reg c) (hβ0 : 0 ≤ c.adam.β₁) (hβ1 : c.adam.β₁ < 1) {t : ℕ}
    (ht : 1 ≤ t) {m : ℕ → ℝ} (hk : ∑ b, c.x 0 b * kTok c (kapW c m (t - 1)) b ≠ 0) : ¬ StructRel c t 0 m := by
  rintro ⟨γ, hγ0, δ, h⟩
  refine not_evtRel hc hβ0 hβ1 ht ?_ ⟨δ, h⟩
  have hz : ∀ p', γ p' = 0 := fun p' => hγ0 p' (Fin.zero_le _)
  simpa only [kTok_sub, hz, zero_mul, sum_const_zero, sub_zero, kTok_attnW_zero c (Fin.val_zero S)] using hk

end TensorEngine.Programs.AttentionAdam.Prog
