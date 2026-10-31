/- The row map `GenX.stG` is `QPL` in (parameters, row) with the explicit constants `qSt` of `Defs.lean`
   (`qpl_stG`, induction as `locPL_stGM`), and the stage-k integrands of the parameter recursion carry `qGram`,
   `qZd`, `qHs`, `qMom` (test function: `qComp Lf pf (qSt K)`). -/
import TensorEngine.Proofs.RatesGeneral.RegQ
import TensorEngine.Proofs.Programs.General.X.MRowLoc

noncomputable section

namespace TensorEngine.RatesGen

open TensorEngine.Programs.GenX
open TensorEngine.Programs (cls oppClass sg eg norm_init_le norm_init_sub_le)
open Limits (PseudoLipschitz)

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)

/-! ### Running maxima and class counts -/

lemma QC.le_trans {x y z : QC} (h1 : x ≤ y) (h2 : y ≤ z) : x ≤ z :=
  ⟨h1.1.trans h2.1, h1.2.1.trans h2.2.1, h1.2.2.trans h2.2.2⟩

lemma le_upTo (f : ℕ → ℝ) {a k : ℕ} (h : a ≤ k) : f a ≤ upTo f k := by
  induction k with
  | zero => simp [Nat.le_zero.1 h, upTo]
  | succ k ih =>
    rcases Nat.lt_or_ge a (k + 1) with h' | h'
    · exact (ih (by omega)).trans (le_max_left _ _)
    · rw [show a = k + 1 by omega]
      exact le_max_right _ _

lemma le_qUpTo (c : ℕ → QC) {a k : ℕ} (h : a ≤ k) : c a ≤ qUpTo c k := by
  induction k with
  | zero => simp [Nat.le_zero.1 h, qUpTo, QC.le_def]
  | succ k ih =>
    rcases Nat.lt_or_ge a (k + 1) with h' | h'
    · exact QC.le_trans (ih (by omega)) (le_qMax_left _ _)
    · rw [show a = k + 1 by omega]
      exact le_qMax_right _ _

/-- Every class has at most cm uses among the first s ≤ K instructions. -/
lemma card_cls_le {K cm : ℕ}
    (hcm : ∀ k < K, ((Finset.range K).filter fun u => cls mat tr u = cls mat tr k).card ≤ cm)
    {s : ℕ} (hs : s ≤ K) (c : Fin (2 * M)) :
    ((Finset.univ : Finset (Fin s)).filter fun t : Fin s => cls mat tr (t : ℕ) = c).card ≤ cm := by
  by_cases h : ∃ t : Fin s, cls mat tr (t : ℕ) = c
  · obtain ⟨t₀, ht₀⟩ := h
    refine le_trans (Finset.card_le_card_of_injOn (fun t : Fin s => (t : ℕ)) ?_ ?_) (ht₀ ▸ hcm t₀ (by omega))
    · intro t ht
      simp only [Finset.coe_filter, Finset.mem_univ, true_and, Set.mem_setOf_eq] at ht
      simp only [Finset.coe_filter, Finset.mem_range, Set.mem_setOf_eq]
      exact ⟨by omega, ht⟩
    · intro a _ b _ hab
      exact Fin.ext hab
  · rw [Finset.card_eq_zero.2 (Finset.filter_eq_empty_iff.2 fun t _ => fun ht => h ⟨t, ht⟩)]
    exact Nat.zero_le _

lemma card_le_min {s k cm : ℕ} (hs : s ≤ k) (P : Fin s → Prop) [DecidablePred P]
    (h : (Finset.univ.filter P).card ≤ cm) : (Finset.univ.filter P).card ≤ min k cm :=
  le_min ((Finset.card_filter_le _ _).trans (by simp [hs])) h

lemma qSt_L_nonneg (σ : ℕ → ℝ) (cφ : ℕ → QC) (Θ : ℝ) (cm k : ℕ) : 0 ≤ (qSt σ cφ Θ cm k).L := by
  induction k with
  | zero => simp [qSt]
  | succ k ih => exact ih.trans (le_max_left _ _)

/-! ### Parameters: Lipschitz, bounded at θ₀ -/

section Param

variable {Ξ : Type*} [SeminormedAddCommGroup Ξ] {m : ℕ} {θ₀ : Ξ} {k k' : ℕ} {Θ : ℝ}

/-- The parameter array P θ is 1-Lipschitz in θ coordinatewise and bounded by Θ at θ₀. -/
def ParReg (Θ : ℝ) {k' : ℕ} (P : Ξ → ParG k') (θ₀ : Ξ) : Prop :=
  (∀ θ θ' q s t, |pg (P θ) q s t - pg (P θ') q s t| ≤ ‖θ - θ'‖) ∧ ∀ q s t, |pg (P θ₀) q s t| ≤ Θ

lemma ParReg.qpl {P : Ξ → ParG k'} (hPa : ParReg Θ P θ₀) (q : Fin 5) (s t : ℕ) :
    QPL (m := m) (fun θ _ => pg (P θ) q s t) θ₀ (qPar Θ) :=
  QPL.param (fun θ θ' => hPa.1 θ θ' q s t) (hPa.2 q s t)

lemma pg_abs_le (hΘ : 0 ≤ Θ) {θ : ParG k'} (h : ∀ s t q, |θ s t q| ≤ Θ) (q : Fin 5) (s t : ℕ) :
    |pg θ q s t| ≤ Θ := by
  unfold pg
  split_ifs
  · exact h _ _ _
  · simpa using hΘ
  · simpa using hΘ

lemma parReg_id (hΘ : 0 ≤ Θ) {θ₀ : ParG k'} (h : ∀ s t q, |θ₀ s t q| ≤ Θ) :
    ParReg Θ (id : ParG k' → ParG k') θ₀ :=
  ⟨fun θ θ' q s t => pg_lipM q s t θ θ', pg_abs_le hΘ h⟩

/-- The moments read from the parameters are 1-Lipschitz, bounded by Θ at θ₀. -/
lemma ParReg.moments {P : Ξ → ParG k'} (hΘ : 0 ≤ Θ) (hPa : ParReg Θ P θ₀) (a : ℕ) :
    (∀ θ θ', ‖(fun b : Fin a => pg (P θ) 4 b b) - (fun b : Fin a => pg (P θ') 4 b b)‖ ≤ ‖θ - θ'‖) ∧
      ‖fun b : Fin a => pg (P θ₀) 4 b b‖ ≤ Θ :=
  ⟨fun θ θ' => (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun b => by
      rw [Pi.sub_apply, Real.norm_eq_abs]
      exact hPa.1 θ θ' 4 b b,
    (pi_norm_le_iff_of_nonneg hΘ).2 fun b => by
      rw [Real.norm_eq_abs]
      exact hPa.2 4 b b⟩

lemma qpl_sg {S : Ξ → (Fin m → ℝ) → Fin k → Fin 2 → ℝ} {x : QC} (hx : 0 ≤ x.L)
    (hS : ∀ s q, QPL (fun θ e => S θ e s q) θ₀ x) (q : Fin 2) (t : ℕ) :
    QPL (fun θ e => sg (S θ e) q t) θ₀ x := by
  by_cases ht : t < k
  · exact QPL.congr (fun θ e => by simp only [sg, dif_pos ht]) (hS ⟨t, ht⟩ q)
  · exact QPL.congr (fun θ e => by simp only [sg, dif_neg ht])
      (QPL.const (Θ := Ξ) (m := m) (θ₀ := θ₀) (x := 0) (L := x.L) (by simpa using hx) x.p x.g)

lemma qRowA_L_nonneg (hΘ : 0 ≤ Θ) (cm k : ℕ) {x : QC} (hx : 0 ≤ x.L) : 0 ≤ (qRowA Θ cm k x).L := by
  unfold qRowA qAdd qSum qMul qCoord qPar
  dsimp only
  positivity

lemma qRowGam_L_nonneg (hΘ : 0 ≤ Θ) (cm k : ℕ) {x : QC} (hx : 0 ≤ x.L) : 0 ≤ (qRowGam Θ cm k x).L := by
  have := qRowA_L_nonneg hΘ cm k hx
  unfold qRowGam qAdd qSum qMul qPar
  unfold qRowA qAdd qSum qMul qCoord qPar at this ⊢
  dsimp only at this ⊢
  positivity

/-- The input x̃^a of a stage-k array with G-var coordinates u (moments from the parameters). -/
lemma qpl_inpM {K : ℕ} {cφ : ℕ → QC} (hφ : PhiReg φ cφ Θ K) (hk : k ≤ K) (hΘ : 0 ≤ Θ) {P : Ξ → ParG k'}
    (hPa : ParReg Θ P θ₀) {x : QC} (hx : 0 ≤ x.L) {u : Ξ → (Fin m → ℝ) → Fin k → ℝ}
    (hu : ∀ j, QPL (fun θ e => u θ e j) θ₀ x) (a : ℕ) :
    QPL (fun θ e => inpM σ φ (P θ) k a (u θ e)) θ₀ (qInp σ cφ k x) := by
  by_cases h : a ≤ k
  · have hc := hφ a (h.trans hk) _ (hPa.moments hΘ a).2
    have hq := QPL.comp_qpl hc hx (F := fun (c : Fin a) θ e => u θ e (Fin.castLE h c)) (fun c => hu _)
      (mf := fun θ => fun b : Fin a => pg (P θ) 4 b b) (hPa.moments hΘ a).1 rfl
    have h2 : |σ a| ≤ |upTo (fun a => |σ a|) k| := (le_upTo (fun a => |σ a|) h).trans (le_abs_self _)
    have h1 := qCompQ_mono hc.L_nonneg hx (le_qUpTo cφ h) ⟨le_rfl, le_rfl, le_rfl⟩
    have hle : qSmul (σ a) (qCompQ (cφ a) x) ≤ qInp σ cφ k x :=
      ⟨mul_le_mul h2 h1.1 hq.L_nonneg (abs_nonneg _), h1.2.1, h1.2.2⟩
    exact QPL.congr (fun θ e => by simp only [inpM, dif_pos h]) ((hq.smul (σ a)).mono hle)
  · have h0 := (hφ 0 (Nat.zero_le _) 0 ((pi_norm_le_iff_of_nonneg hΘ).2 fun i => i.elim0)).L_nonneg
    have hL : 0 ≤ (qInp σ cφ k x).L := by
      have := (le_qUpTo cφ (Nat.zero_le k)).1
      unfold qInp qSmul qCompQ
      dsimp only
      have : 0 ≤ (qUpTo cφ k).L := h0.trans this
      positivity
    exact QPL.congr (fun θ e => by simp only [inpM, dif_neg h])
      (QPL.const (Θ := Ξ) (m := m) (θ₀ := θ₀) (x := 0) (L := (qInp σ cφ k x).L) (by simpa using hL) _ _)

end Param

/-! ### The row-map pieces -/

section Pieces

variable {Ξ : Type*} [SeminormedAddCommGroup Ξ] {m : ℕ} {θ₀ : Ξ} {k k' : ℕ} {Θ : ℝ} (cm : ℕ)
  {P : Ξ → ParG k'} {S : Ξ → (Fin m → ℝ) → Fin k → Fin 2 → ℝ} {x : QC}
  (hΘ : 0 ≤ Θ) (hPa : ParReg Θ P θ₀) (hx : 0 ≤ x.L) (hS : ∀ s q, QPL (fun θ e => S θ e s q) θ₀ x)
  (hcmc : ∀ s ≤ k, ∀ c : Fin (2 * M),
    ((Finset.univ : Finset (Fin s)).filter fun t : Fin s => cls mat tr (t : ℕ) = c).card ≤ cm)
include hΘ hPa hx hS hcmc

lemma qpl_aRow {s : ℕ} (hs : s ≤ k) :
    QPL (fun θ e => aRow mat tr (P θ) (S θ e) (eg e) s) θ₀ (qRowA Θ cm k x) := by
  have hc : 0 ≤ (qMul (qPar Θ) x).L := by
    unfold qMul qPar
    dsimp only
    positivity
  unfold aRow
  exact (QPL.eg (m := m) (θ₀ := θ₀) s).sub
    (QPL.sum_ite (F := fun (t : Fin s) θ e => pg (P θ) 1 s t * sg (S θ e) 1 t) _ hc
      (fun t _ => (hPa.qpl 1 s t).mul (qpl_sg hx hS 1 t))
      (card_le_min hs _ (hcmc s hs _)))

lemma qpl_gamRow {s : ℕ} (hs : s ≤ k) :
    QPL (fun θ e => gamRow mat tr (P θ) (S θ e) (eg e) s) θ₀ (qRowGam Θ cm k x) := by
  have hc : 0 ≤ (qMul (qPar Θ) x).L := by
    unfold qMul qPar
    dsimp only
    positivity
  unfold gamRow
  exact (hPa.qpl 3 s s).mul (((hPa.qpl 0 s s).mul (qpl_aRow mat tr cm hΘ hPa hx hS hcmc hs)).add
    (QPL.sum_ite (F := fun (t : Fin s) θ e => pg (P θ) 2 s t * sg (S θ e) 1 t) _ hc
      (fun t _ => (hPa.qpl 2 s t).mul (qpl_sg hx hS 1 t))
      (card_le_min hs _ (hcmc s hs _))))

omit hPa in
lemma qpl_newG {P : Ξ → ParG (k + 1)} (hPa : ParReg Θ P θ₀) :
    QPL (fun θ e => newG mat tr (P θ) (S θ e) (eg e)) θ₀ (qNewG Θ cm k x) := by
  have hc : 0 ≤ (qMul (qPar Θ) x).L := by
    unfold qMul qPar
    dsimp only
    positivity
  have hg : 0 ≤ (qMul (qPar Θ) (qRowGam Θ cm k x)).L := by
    have := qRowGam_L_nonneg hΘ cm k hx
    unfold qMul qPar
    dsimp only
    positivity
  unfold newG
  exact (((QPL.sum_ite (F := fun (s : Fin k) θ e => pg (P θ) 0 k s * gamRow mat tr (P θ) (S θ e) (eg e) s) _ hg
      (fun s _ => (hPa.qpl 0 k s).mul (qpl_gamRow mat tr cm hΘ hPa hx hS hcmc s.isLt.le))
      (card_le_min le_rfl _ (hcmc k le_rfl _))).add
    ((hPa.qpl 0 k k).mul (qpl_aRow mat tr cm hΘ hPa hx hS hcmc le_rfl))).add
    (QPL.sum_ite (F := fun (t : Fin k) θ e => pg (P θ) 2 k t * sg (S θ e) 1 t) _ hc
      (fun t _ => (hPa.qpl 2 k t).mul (qpl_sg hx hS 1 t))
      (card_le_min le_rfl _ (hcmc k le_rfl _))))

omit hPa in
lemma qpl_newD {K : ℕ} {cφ : ℕ → QC} (hφ : PhiReg φ cφ Θ K) (hk : k ≤ K) {P : Ξ → ParG (k + 1)}
    (hPa : ParReg Θ P θ₀) :
    QPL (fun θ e => newD mat tr σ φ (P θ) (S θ e)) θ₀ (qNewD σ cφ Θ cm k x) := by
  have hc : 0 ≤ (qMul (qPar Θ) x).L := by
    unfold qMul qPar
    dsimp only
    positivity
  unfold newD
  exact (hPa.qpl 3 k k).mul ((qpl_inpM σ φ hφ hk hΘ hPa hx (u := fun θ e j => S θ e j 0) (fun j => hS j 0) k).sub
    (QPL.sum_ite (F := fun (u : Fin k) θ e => pg (P θ) 0 k u * sg (S θ e) 1 u) _ hc
      (fun u _ => (hPa.qpl 0 k u).mul (qpl_sg hx hS 1 u))
      (card_le_min le_rfl _ (hcmc k le_rfl _))))

end Pieces

/-! ### The row map -/

/-- **Every coordinate of the row map is `QPL` with constants `qSt`**, for parameters within 1 of any θ₀ bounded
    by Θ. -/
theorem qpl_stG {K cm : ℕ} {cφ : ℕ → QC} {Θ : ℝ} (hφ : PhiReg φ cφ Θ K)
    (hcm : ∀ k < K, ((Finset.range K).filter fun u => cls mat tr u = cls mat tr k).card ≤ cm) :
    ∀ k ≤ K, ∀ θ₀ : ParG k, (∀ s t q, |θ₀ s t q| ≤ Θ) → ∀ (s : Fin k) (q : Fin 2),
      QPL (fun θ e => stG mat tr σ φ k θ e s q) θ₀ (qSt σ cφ Θ cm k) := by
  intro k
  induction k with
  | zero => exact fun _ _ _ s => s.elim0
  | succ k ih =>
    intro hk θ₀ hb s q
    have hΘ : 0 ≤ Θ := (abs_nonneg _).trans (hb 0 0 0)
    have hx := qSt_L_nonneg σ cφ Θ cm k
    have hS : ∀ (s : Fin k) (q : Fin 2), QPL (fun (θ : ParG (k + 1)) (e : Fin (k + 1) → ℝ) =>
        stG mat tr σ φ k (restP θ) (Fin.init e) s q) θ₀ (qSt σ cφ Θ cm k) := fun s q =>
      (ih (by omega) (restP θ₀) (fun s t q => hb _ _ q) s q).comp_lip (g := restP) rfl restP_lipM
        (r := fun (e : Fin (k + 1) → ℝ) => Fin.init e) (fun a b => norm_init_sub_le a b) (fun a => norm_init_le a)
    have hPa := parReg_id hΘ hb
    have hcmc : ∀ s ≤ k, ∀ c : Fin (2 * M),
        ((Finset.univ : Finset (Fin s)).filter fun t : Fin s => cls mat tr (t : ℕ) = c).card ≤ cm :=
      fun s hs c => card_cls_le mat tr hcm (by omega) c
    refine Fin.lastCases ?_ (fun s' => ?_) s
    · have hG := qpl_newG mat tr cm hΘ hx hS hcmc hPa
      have hD := qpl_newD mat tr σ φ cm hΘ hx hS hcmc hφ (by omega) hPa
      have hle : qNewG Θ cm k (qSt σ cφ Θ cm k) ≤ qSt σ cφ Θ cm (k + 1) :=
        QC.le_trans (le_qMax_left _ _) (le_qMax_right _ _)
      have hle' : qNewD σ cφ Θ cm k (qSt σ cφ Θ cm k) ≤ qSt σ cφ Θ cm (k + 1) :=
        QC.le_trans (le_qMax_right _ _) (le_qMax_right _ _)
      fin_cases q
      · exact QPL.congr (fun θ e => by simp [stG]) (hG.mono hle)
      · exact QPL.congr (fun θ e => by simp [stG]) (hD.mono hle')
    · exact QPL.congr (fun θ e => by simp only [stG, Fin.snoc_castSucc]) ((hS s' q).mono (le_qMax_left _ _))

/-! ### The stage-k integrands -/

section Stage

variable {K cm k : ℕ} {cφ cψ : ℕ → QC} {Θ : ℝ} (hΘ : 0 ≤ Θ) (hφ : PhiReg φ cφ Θ K)
  (hcm : ∀ k < K, ((Finset.range K).filter fun u => cls mat tr u = cls mat tr k).card ≤ cm) (hk : k ≤ K)
  {θ₀ : ParG k} (hb : ∀ s t q, |θ₀ s t q| ≤ Θ)

include hΘ hφ hcm hk hb

lemma qpl_gram (a b : ℕ) :
    QPL (fun θ e => inpM σ φ θ k a (zG mat tr σ φ k θ e) * inpM σ φ θ k b (zG mat tr σ φ k θ e)) θ₀
      (qGram σ cφ Θ cm k) := by
  have hS := qpl_stG mat tr σ φ hφ hcm k hk θ₀ hb
  have h := fun a => qpl_inpM σ φ hφ hk hΘ (parReg_id hΘ hb) (qSt_L_nonneg σ cφ Θ cm k)
    (u := fun θ e j => stG mat tr σ φ k θ e j 0) (fun j => hS j 0) a
  exact (h a).mul (h b)

lemma qpl_zd_inp {t : ℕ} (ht : t ≤ k) :
    QPL (fun θ e => aRow mat tr θ (stG mat tr σ φ k θ e) (eg e) t * inpM σ φ θ k k (zG mat tr σ φ k θ e)) θ₀
      (qZd σ cφ Θ cm k) := by
  have hS := qpl_stG mat tr σ φ hφ hcm k hk θ₀ hb
  have hx := qSt_L_nonneg σ cφ Θ cm k
  have hcmc : ∀ s ≤ k, ∀ c : Fin (2 * M),
      ((Finset.univ : Finset (Fin s)).filter fun t : Fin s => cls mat tr (t : ℕ) = c).card ≤ cm :=
    fun s hs c => card_cls_le mat tr hcm (hs.trans hk) c
  have hPa := parReg_id hΘ hb
  exact ((qpl_aRow mat tr cm hΘ hPa hx (S := fun θ e => stG mat tr σ φ k θ e) hS hcmc ht).mul
    (qpl_inpM σ φ hφ hk hΘ hPa hx (u := fun θ e j => stG mat tr σ φ k θ e j 0) (fun j => hS j 0) k)).mono
    (le_qMax_left _ _)

lemma qpl_zd_sg {t : ℕ} (ht : t ≤ k) (u : ℕ) :
    QPL (fun θ e => aRow mat tr θ (stG mat tr σ φ k θ e) (eg e) t * sg (stG mat tr σ φ k θ e) 1 u) θ₀
      (qZd σ cφ Θ cm k) := by
  have hS := qpl_stG mat tr σ φ hφ hcm k hk θ₀ hb
  have hx := qSt_L_nonneg σ cφ Θ cm k
  have hcmc : ∀ s ≤ k, ∀ c : Fin (2 * M),
      ((Finset.univ : Finset (Fin s)).filter fun t : Fin s => cls mat tr (t : ℕ) = c).card ≤ cm :=
    fun s hs c => card_cls_le mat tr hcm (hs.trans hk) c
  have hPa := parReg_id hΘ hb
  exact ((qpl_aRow mat tr cm hΘ hPa hx (S := fun θ e => stG mat tr σ φ k θ e) hS hcmc ht).mul
    (qpl_sg hx (S := fun θ e => stG mat tr σ φ k θ e) hS 1 u)).mono (le_qMax_right _ _)

omit hΘ in
lemma qpl_hs (t : ℕ) :
    QPL (fun θ (e : Fin (k + 1) → ℝ) => sg (stG mat tr σ φ k θ (Fin.init e)) 1 t * e (Fin.last k)) θ₀
      (qHs σ cφ Θ cm k) := by
  have hS := qpl_stG mat tr σ φ hφ hcm k hk θ₀ hb
  have hx := qSt_L_nonneg σ cφ Θ cm k
  have hS' : ∀ (s : Fin k) (q : Fin 2), QPL (fun (θ : ParG k) (e : Fin (k + 1) → ℝ) =>
      stG mat tr σ φ k θ (Fin.init e) s q) θ₀ (qSt σ cφ Θ cm k) := fun s q =>
    (hS s q).comp_lip (g := id) rfl (fun a b => le_rfl)
      (r := fun (e : Fin (k + 1) → ℝ) => Fin.init e) (fun a b => norm_init_sub_le a b) (fun a => norm_init_le a)
  exact (qpl_sg hx hS' 1 t).mul (QPL.coord (Fin.last k))

/-- The stage-k moment integrand ψ_k(m; z). -/
lemma qpl_mom {ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ} (hψ : PhiReg ψ cψ Θ K) :
    QPL (fun θ e => ψ k (fun b : Fin k => pg θ 4 b b) (zG mat tr σ φ k θ e)) θ₀ (qMom σ cφ Θ cm cψ k) := by
  have hS := qpl_stG mat tr σ φ hφ hcm k hk θ₀ hb
  have hPa := parReg_id hΘ hb
  exact QPL.comp_qpl (hψ k hk _ (hPa.moments hΘ k).2) (qSt_L_nonneg σ cφ Θ cm k)
    (F := fun j θ e => stG mat tr σ φ k θ e j 0) (fun j => hS j 0) (hPa.moments hΘ k).1 rfl

end Stage

/-- A pseudo-Lipschitz test function of the K G-var coordinates. -/
lemma qpl_test {K cm : ℕ} {cφ : ℕ → QC} {Θ : ℝ} (hφ : PhiReg φ cφ Θ K)
    (hcm : ∀ k < K, ((Finset.range K).filter fun u => cls mat tr u = cls mat tr k).card ≤ cm)
    {θ₀ : ParG K} (hb : ∀ s t q, |θ₀ s t q| ≤ Θ) {f : (Fin K → ℝ) → ℝ} {Lf : ℝ} {pf : ℕ}
    (hf : PseudoLipschitz f Lf pf) (h0 : |f 0| ≤ Lf) :
    QPL (fun θ e => f (zG mat tr σ φ K θ e)) θ₀ (qComp Lf pf (qSt σ cφ Θ cm K)) :=
  QPL.comp_pl hf h0 (qSt_L_nonneg σ cφ Θ cm K) fun j => qpl_stG mat tr σ φ hφ hcm K le_rfl θ₀ hb j 0

end TensorEngine.RatesGen
