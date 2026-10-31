/- Support of the frozen limit row map, and independence of a limit row from a Gaussian coordinate.

   GenX (`zG_support`): the limit G-var of slot k is Σ_(s ≤ k, class) L_ks γ_s (each γ_s reads ξ_s and the directions
   of the opposite class) plus the Ż terms Σ_(t<k, opposite class) c_kt dir_t, and dir_k reads the input of k and the
   directions of its class. So if the G-vars of a set Zi of slots read no ξ_v syntactically (no class member is v, the
   opposite-class directions are in Di) and the directions of a set Di read only Zi G-vars (through the input) and Di
   directions, these G-vars and directions do not move with ξ_v.
   AdamNet at zero lr (`reR0_indep`): a step-0 row reads the G-vars of the uses it reaches through row instructions and
   the vector parameters (the moments are constants). Given a row-closed tag set P reading no v, and a set Dt of uses
   whose inputs are read in P, the step-0 rows of P do not move with v's free init ξ_v (`reR0_indep`), so
   E[ξ_v F(rows)] = 0 (`integral_vslot_mul_reR0`). A free init's G-var is its coordinate (`uStar_vslot`); a step-0 row
   reading ranks below a reads the coordinates below a's slot only (`reR0_prefix`). -/
import TensorEngine.Proofs.AdamNet.Zero
import TensorEngine.Proofs.AdamNet.Close
import TensorEngine.Proofs.AdamNet.Parity
import TensorEngine.Proofs.Programs.General.X.MCalc
import TensorEngine.Proofs.Programs.General.X.MlpStep

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.GenX

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)

section Support

variable {k m : ℕ} {θ : ParG m} {S S' : Fin k → Fin 2 → ℝ} {e e' : ℕ → ℝ} {s : ℕ}

lemma aRow_congr_opp (hS : ∀ t < s, cls mat tr t = oppClass mat tr s → sg S 1 t = sg S' 1 t) (he : e s = e' s) :
    aRow mat tr θ S e s = aRow mat tr θ S' e' s := by
  unfold aRow
  rw [he]
  congr 1
  refine sum_congr rfl fun t _ => ?_
  split_ifs with hc
  · rw [hS t t.isLt hc]
  · rfl

lemma gamRow_congr_opp (hS : ∀ t < s, cls mat tr t = oppClass mat tr s → sg S 1 t = sg S' 1 t) (he : e s = e' s) :
    gamRow mat tr θ S e s = gamRow mat tr θ S' e' s := by
  unfold gamRow
  rw [aRow_congr_opp mat tr hS he]
  congr 2
  refine sum_congr rfl fun t _ => ?_
  split_ifs with hc
  · rw [hS t t.isLt hc]
  · rfl

lemma oppClass_congr {s k : ℕ} (h : cls mat tr s = cls mat tr k) : oppClass mat tr s = oppClass mat tr k := by
  obtain ⟨hm, ht⟩ := (cls_eq_iff mat tr).1 h
  unfold oppClass
  rw [hm, ht]

/-- **Support of the limit row map.** Let ξ, ξ' agree off coordinate v. The G-vars of the slots Zi and the
    directions of the slots Di agree, if: no class member at or below a Zi slot is v, and the opposite-class slots below
    it are in Di; the class members below a Di slot are in Di, and its input reads Zi G-vars only. -/
theorem zG_support {u : ℕ} (θ : ParG u) (v : ℕ) {Zi Di : ℕ → Prop}
    (hZ : ∀ k < u, Zi k → (∀ s ≤ k, cls mat tr s = cls mat tr k → s ≠ v) ∧
      ∀ t < k, cls mat tr t = oppClass mat tr k → Di t)
    (hD : ∀ k < u, Di k → (∀ s < k, cls mat tr s = cls mat tr k → Di s) ∧
      ∀ z z' : Fin u → ℝ, (∀ s : Fin u, (s : ℕ) < k → Zi s → z s = z' s) → inpM σ φ θ u k z = inpM σ φ θ u k z')
    {ξ ξ' : Fin u → ℝ} (hξ : ∀ j : Fin u, (j : ℕ) ≠ v → ξ j = ξ' j) :
    ∀ k (hk : k < u), (Zi k → zG mat tr σ φ u θ ξ ⟨k, hk⟩ = zG mat tr σ φ u θ ξ' ⟨k, hk⟩) ∧
      (Di k → sg (stG mat tr σ φ u θ ξ) 1 k = sg (stG mat tr σ φ u θ ξ') 1 k) := by
  have heg : ∀ j, j ≠ v → eg ξ j = eg ξ' j := fun j hj => by
    unfold eg
    split_ifs with h
    · exact hξ _ hj
    · rfl
  intro k
  induction k using Nat.strong_induction_on with
  | _ k ih =>
  intro hk
  have hdir : ∀ t < k, Di t → sg (stG mat tr σ φ u θ ξ) 1 t = sg (stG mat tr σ φ u θ ξ') 1 t :=
    fun t ht hDt => (ih t ht (ht.trans hk)).2 hDt
  refine ⟨fun hZk => ?_, fun hDk => ?_⟩
  · obtain ⟨hv, hopp⟩ := hZ k hk hZk
    rw [zG_rec mat tr σ φ hk, zG_rec mat tr σ φ hk]
    have hS : ∀ t < k, cls mat tr t = oppClass mat tr k →
        sg (stG mat tr σ φ u θ ξ) 1 t = sg (stG mat tr σ φ u θ ξ') 1 t :=
      fun t ht hc => hdir t ht (hopp t ht hc)
    congr 1
    · congr 1
      · refine sum_congr rfl fun s _ => ?_
        split_ifs with hc
        · rw [gamRow_congr_opp mat tr (fun t ht hct => hS t (ht.trans s.isLt) (hct.trans (oppClass_congr mat tr hc)))
            (heg s (hv s s.isLt.le hc))]
        · rfl
      · rw [aRow_congr_opp mat tr hS (heg k (hv k le_rfl rfl))]
    · refine sum_congr rfl fun t _ => ?_
      split_ifs with hc
      · rw [hS t t.isLt hc]
      · rfl
  · obtain ⟨hcls, hin⟩ := hD k hk hDk
    rw [sg_dir_rec mat tr σ φ hk, sg_dir_rec mat tr σ φ hk,
      hin _ _ fun s hs hZs => (ih s hs (s.isLt)).1 hZs]
    congr 2
    refine sum_congr rfl fun t _ => ?_
    split_ifs with hc
    · rw [hdir t t.isLt (hcls t t.isLt hc)]
    · rfl

end Support

end TensorEngine.Programs.GenX

namespace TensorEngine.Programs.AdamNet

open GenX
open Limits (PseudoLipschitz)

variable {Tag Mat Vec : Type}

namespace RE

/-- Every vector parameter read (`vpar`, `vmul`) satisfies Q. -/
def ReadsV (Q : Vec → Prop) : RE Tag Vec → Prop
  | row _ => True
  | vpar v => Q v
  | cst _ => True
  | sum es => ∀ i, (es i).ReadsV Q
  | scl _ _ e => e.ReadsV Q
  | lip _ e => e.ReadsV Q
  | bmul _ e e' => e.ReadsV Q ∧ e'.ReadsV Q
  | vmul v e => Q v ∧ e.ReadsV Q

lemma eval_congr_V {P : Tag → Prop} {Q : Vec → Prop} {u u' m m' : Tag → ℝ} {w w' : Vec → ℝ}
    (hu : ∀ b, P b → u b = u' b) (hm : ∀ b, P b → m b = m' b) (hw : ∀ v, Q v → w v = w' v) :
    ∀ e : RE Tag Vec, e.Reads P → e.ReadsV Q → e.eval u m w = e.eval u' m' w'
  | row a, h, _ => hu a h
  | vpar v, _, hv => hw v hv
  | cst _, _, _ => rfl
  | sum es, h, hv => Finset.sum_congr rfl fun i _ => eval_congr_V hu hm hw (es i) (h i) (hv i)
  | scl σ ms e, h, hv => by
      simp only [eval, eval_congr_V hu hm hw e h.2 hv, funext fun j => hm (ms j) (h.1 j)]
  | lip g e, h, hv => by simp only [eval, eval_congr_V hu hm hw e h hv]
  | bmul g e e', h, hv => by
      simp only [eval, eval_congr_V hu hm hw e h.1 hv.1, eval_congr_V hu hm hw e' h.2 hv.2]
  | vmul v e, h, hv => by simp only [eval, eval_congr_V hu hm hw e h hv.2, hw v hv.1]

end RE

variable [Fintype Tag]

namespace Net

/-- The row instructions of the tags P read tags in P and vector parameters in Q only. -/
def RowClosed (net : Net Tag Mat Vec) (P : Tag → Prop) (Q : Vec → Prop) : Prop :=
  ∀ b e, P b → net.ins b = .row e → e.Reads P ∧ e.ReadsV Q

variable {net : Net Tag Mat Vec} {P : Tag → Prop} {Q : Vec → Prop}

/-- The rows of a row-closed set read the matrix-use outputs and moments of the set and the parameters in Q only. -/
lemma rowVal_congr_P (hP : net.RowClosed P Q) {fb fb' m m' : Tag → ℝ} {w w' : Vec → ℝ}
    (hfb : ∀ b, P b → fb b = fb' b) (hm : ∀ b, P b → m b = m' b) (hw : ∀ v, Q v → w v = w' v) :
    ∀ a, P a → net.rowVal fb m w a = net.rowVal fb' m' w' a := by
  intro a
  induction h : net.N.rk a using Nat.strong_induction_on generalizing a with
  | _ r ih =>
  intro ha
  rw [rowVal, rowVal]
  split
  · next e he =>
      obtain ⟨hR, hV⟩ := hP a e ha he
      refine RE.eval_congr_V (fun b hb => ?_) hm hw e hR hV
      split_ifs with hlt
      · exact ih _ (h ▸ hlt) b rfl hb
      · rfl
  · rfl
  · exact hfb a ha
  · exact hfb a ha

variable [Fintype Vec]

omit [Fintype Tag] in
lemma accUpd_zero (c : AdamMlp.Cfg) (g : ℕ → ℝ) : accUpd c 0 g = 0 := by
  simp [accUpd]

/-- A vector parameter at step 0 is its init. -/
lemma vparR_zero (u z : ℕ → ℝ) (v : Vec) : net.vparR u z v 0 = net.initR u v := by
  rw [vparR_eq, accUpd_zero, mul_zero, sub_zero]

/-- **A step-0 row of a row-closed set** reads the G-vars of the set's slots, the moments of its moment instructions
    and the inits of the parameters in Q only (zero lr). -/
lemma reR0_congr (hz : net.ZeroLr) (hP : net.RowClosed P Q) {u u' z z' : ℕ → ℝ}
    (hu : ∀ b, P b → u (net.slot b 0) = u' (net.slot b 0))
    (hm : ∀ b e e', P b → net.ins b = .mom e e' → z (net.slot b 0) = z' (net.slot b 0))
    (hw : ∀ v, Q v → net.initR u v = net.initR u' v) {e : RE Tag Vec} (he : e.Reads P) (heV : e.ReadsV Q) :
    net.reR u z 0 e = net.reR u' z' 0 e := by
  have hfb : ∀ b, P b → net.fbR u z 0 b = net.fbR u' z' 0 b := fun b hb => by
    unfold fbR
    split
    · next k _ _ => rw [hz.mat k, zero_mul, zero_mul, sub_zero, sub_zero, hu b hb]
    · next k _ _ => rw [hz.mat k, zero_mul, zero_mul, sub_zero, sub_zero, hu b hb]
    · rfl
  have hmo : ∀ b, P b → net.momR z 0 b = net.momR z' 0 b := fun b hb => by
    unfold momR
    split
    · next e e' h => exact hm b e e' hb h
    · rfl
  have hv : ∀ v, Q v → net.vparR u z v 0 = net.vparR u' z' v 0 := fun v hv => by
    rw [vparR_zero, vparR_zero, hw v hv]
  unfold reR ev
  exact RE.eval_congr_V (rowVal_congr_P hP hfb hmo hv) hmo hv e he heV

/-! ### Evaluating a row expression -/

section Eval

variable (net) (u z : ℕ → ℝ) (t : ℕ)

lemma reR_sum {k : ℕ} (es : Fin k → RE Tag Vec) : net.reR u z t (.sum es) = ∑ i, net.reR u z t (es i) := rfl

lemma reR_scl {k : ℕ} (σ : (Fin k → ℝ) → ℝ) (ms : Fin k → Tag) (e : RE Tag Vec) :
    net.reR u z t (.scl σ ms e) = σ (fun j => net.momR z t (ms j)) * net.reR u z t e := rfl

lemma reR_lip (g : ℝ → ℝ) (e : RE Tag Vec) : net.reR u z t (.lip g e) = g (net.reR u z t e) := rfl

lemma reR_bmul (g : ℝ → ℝ) (e e' : RE Tag Vec) :
    net.reR u z t (.bmul g e e') = g (net.reR u z t e) * net.reR u z t e' := rfl

lemma reR_vmul (v : Vec) (e : RE Tag Vec) : net.reR u z t (.vmul v e) = net.vparR u z v t * net.reR u z t e := rfl

lemma reR_vpar (v : Vec) : net.reR u z t (.vpar v) = net.vparR u z v t := rfl

lemma reR_cst (c : ℝ) : net.reR u z t (.cst c) = c := rfl

variable {net}

/-- The row of a row instruction is its expression. -/
lemma reR_row_row (hwf : net.WF) {b : Tag} {e : RE Tag Vec} (h : net.ins b = .row e) :
    net.reR u z t (.row b) = net.reR u z t e :=
  rowVal_row hwf h _ _ _

end Eval

/-! ### Slot classes of the program -/

/-- Slot j is a matrix use. -/
def useAt (net : Net Tag Mat Vec) (j : ℕ) : Prop :=
  ∃ a t k e, net.lab j = some (a, t) ∧ (net.ins a = .fwd k e ∨ net.ins a = .bwd k e)

lemma useAt_slot {b : Tag} {t : ℕ} : net.useAt (net.slot b t) ↔ ∃ k e, net.ins b = .fwd k e ∨ net.ins b = .bwd k e := by
  unfold useAt
  simp only [lab_slot, Option.some.injEq, Prod.mk.injEq]
  constructor
  · rintro ⟨a, t', k, e, ⟨rfl, -⟩, h⟩
    exact ⟨k, e, h⟩
  · rintro ⟨k, e, h⟩
    exact ⟨b, t, k, e, ⟨rfl, rfl⟩, h⟩

lemma not_useAt_vslot (v : Vec) : ¬ net.useAt (net.vslot v) := by
  rintro ⟨a, t, k, e, h, -⟩
  rw [lab_vslot] at h
  exact absurd h (by simp)

variable [Fintype Mat] {T : ℕ}

lemma pMat_not_use {j : ℕ} (h : ¬ net.useAt j) : net.pMat T j = net.freshIdx T j := by
  unfold pMat
  rcases hl : net.lab j with _ | ⟨a, t⟩
  · rfl
  · simp only
    rcases hi : net.ins a with ⟨k, e⟩ | ⟨k, e⟩ | e | ⟨e, e'⟩
    · exact absurd ⟨a, t, k, e, hl, Or.inl hi⟩ h
    · exact absurd ⟨a, t, k, e, hl, Or.inr hi⟩ h
    · rfl
    · rfl

lemma pMat_use {j : ℕ} (h : net.useAt j) : ∃ a t k e, net.slot a t = j ∧ net.pMat T j = net.matIdx T k ∧
    (net.ins a = .fwd k e ∧ net.pTr j = false ∨ net.ins a = .bwd k e ∧ net.pTr j = true) := by
  obtain ⟨a, t, k, e, hl, hi⟩ := h
  obtain rfl := slot_of_lab hl
  rcases hi with hi | hi
  · exact ⟨a, t, k, e, rfl, pMat_fwd T hi, Or.inl ⟨hi, pTr_fwd hi⟩⟩
  · exact ⟨a, t, k, e, rfl, pMat_bwd T hi, Or.inr ⟨hi, pTr_bwd hi⟩⟩

lemma matIdx_val (k : Mat) : (net.matIdx T k : ℕ) < Fintype.card Mat := (Fintype.equivFin Mat k).isLt

/-- A placeholder slot is the only slot of its matrix. -/
lemma eq_of_pMat_not_use {j j' : ℕ} (hj : j < net.K T) (hj' : j' < net.K T) (h : ¬ net.useAt j)
    (hm : net.pMat T j' = net.pMat T j) : j' = j := by
  rw [pMat_not_use h] at hm
  by_cases h' : net.useAt j'
  · obtain ⟨a, t, k, e, -, hk, -⟩ := pMat_use (T := T) h'
    have := congrArg Fin.val (hk.symm.trans hm)
    have := matIdx_val (net := net) (T := T) k
    simp only [freshIdx] at *
    omega
  · rw [pMat_not_use h'] at hm
    have := congrArg Fin.val hm
    simp only [freshIdx] at this
    omega

omit [Fintype Mat] in
/-- A slot below a step-0 slot is a step-0 slot of a smaller index. -/
lemma slot_lt_slot0 {a b : Tag} {r : ℕ} (h : net.slot a r < net.slot b 0) : r = 0 ∧ net.N.idx a < net.N.idx b := by
  have hb := net.N.lt_card b
  rcases r with _ | r
  · unfold slot at h
    exact ⟨rfl, by omega⟩
  · have : Fintype.card Tag ≤ (r + 1) * Fintype.card Tag := Nat.le_mul_of_pos_left _ (Nat.succ_pos r)
    unfold slot at h
    omega

/-- A slot of matrix k below a step-0 slot is a step-0 use of k of a smaller index. -/
lemma cls_use_below {b : Tag} {k : Mat} {t : ℕ} (ht : t < net.slot b 0) (htK : t < net.K T)
    (hm : net.pMat T t = net.matIdx T k) :
    ∃ a e', net.slot a 0 = t ∧ net.N.idx a < net.N.idx b ∧
      (net.ins a = .fwd k e' ∧ net.pTr t = false ∨ net.ins a = .bwd k e' ∧ net.pTr t = true) := by
  by_cases hu : net.useAt t
  · obtain ⟨a, r, k', e', rfl, hk', hi⟩ := pMat_use (T := T) hu
    obtain rfl := matIdx_inj (hk'.symm.trans hm)
    obtain ⟨rfl, hidx⟩ := slot_lt_slot0 ht
    exact ⟨a, e', rfl, hidx, hi⟩
  · rw [pMat_not_use hu] at hm
    have := matIdx_val (net := net) (T := T) k
    have := congrArg Fin.val hm
    simp only [freshIdx] at this
    omega

lemma pMat_slot_use {b : Tag} {k : Mat} {e : RE Tag Vec} (hb : net.ins b = .fwd k e ∨ net.ins b = .bwd k e) (t : ℕ) :
    net.pMat T (net.slot b t) = net.matIdx T k := by
  rcases hb with hb | hb
  · exact pMat_fwd T hb
  · exact pMat_bwd T hb

/-! ### Independence of the step-0 limit rows from a free vector init -/

variable {Of : net.OuterFns}

omit [Fintype Mat] in
/-- An ideal event at a step-0 moment slot is the stored moment. -/
lemma idealZ_mom0 {b : Tag} {e e' : RE Tag Vec} (h : net.ins b = .mom e e') (u m : ℕ → ℝ) :
    net.idealZ Of u m (net.slot b 0) = m (net.slot b 0) := by
  rw [idealZ_eq]
  simp only [evIdeal, lab_slot, h]

omit [Fintype Mat] in
/-- The input of a placeholder slot is 1. -/
lemma phiR_not_use {j : ℕ} (h : ¬ net.useAt j) (u z : ℕ → ℝ) : net.phiR u z j = 1 := by
  unfold phiR
  rcases hl : net.lab j with _ | ⟨a, t⟩
  · rfl
  · simp only
    rcases hi : net.ins a with ⟨k, e⟩ | ⟨k, e⟩ | e | ⟨e, e'⟩
    · exact absurd ⟨a, t, k, e, hl, Or.inl hi⟩ h
    · exact absurd ⟨a, t, k, e, hl, Or.inr hi⟩ h
    · rfl
    · rfl

/-- **The step-0 limit rows of a row-closed set P that reads no v do not move with v's free init ξ_v** (zero lr).
    Dt is a set of uses whose inputs are rows of P, closed under the earlier step-0 uses of the same matrix and
    orientation; every earlier step-0 use of the opposite orientation of a use in P is in Dt. -/
theorem reR0_indep (hz : net.ZeroLr) (v : Vec) {P Dt : Tag → Prop} (hP : net.RowClosed P (· ≠ v))
    (hDt : ∀ b k e, Dt b → (net.ins b = .fwd k e ∨ net.ins b = .bwd k e) → P b ∧ e.Reads P ∧ e.ReadsV (· ≠ v))
    (hDc : ∀ b b' k e e', Dt b → (net.ins b = .fwd k e ∧ net.ins b' = .fwd k e' ∨
      net.ins b = .bwd k e ∧ net.ins b' = .bwd k e') → net.N.idx b' < net.N.idx b → Dt b')
    (hZo : ∀ b b' k e e', P b → (net.ins b = .fwd k e ∧ net.ins b' = .bwd k e' ∨
      net.ins b = .bwd k e ∧ net.ins b' = .fwd k e') → net.N.idx b' < net.N.idx b → Dt b')
    {e : RE Tag Vec} (he : e.Reads P) (heV : e.ReadsV (· ≠ v)) {ξ ξ' : Fin (net.K T) → ℝ}
    (hξ : ∀ j : Fin (net.K T), (j : ℕ) ≠ net.vslot v → ξ j = ξ' j) :
    net.reR (net.uStar T Of ξ) (net.zStar T Of ξ) 0 e = net.reR (net.uStar T Of ξ') (net.zStar T Of ξ') 0 e := by
  set Zi : ℕ → Prop := fun j => (¬ net.useAt j ∧ j ≠ net.vslot v) ∨ ∃ b, P b ∧ j = net.slot b 0
  set Di : ℕ → Prop := fun j => ¬ net.useAt j ∨ ∃ b, Dt b ∧ j = net.slot b 0
  have hvK := vslot_lt_K (net := net) T v
  have hZv : ∀ w, w ≠ v → Zi (net.vslot w) := fun w hw =>
    Or.inl ⟨not_useAt_vslot w, fun h => hw ((Fintype.equivFin Vec).injective (Fin.ext h))⟩
  have hZb : ∀ b, P b → Zi (net.slot b 0) := fun b hb => Or.inr ⟨b, hb, rfl⟩
  have hZ : ∀ k < net.K T, Zi k → (∀ s ≤ k, cls (net.pMat T) net.pTr s = cls (net.pMat T) net.pTr k →
      s ≠ net.vslot v) ∧ ∀ t < k, cls (net.pMat T) net.pTr t = oppClass (net.pMat T) net.pTr k → Di t := by
    intro k hk hZk
    refine ⟨fun s hs hc hsv => ?_, fun t ht hc => ?_⟩
    · -- no class member of a Zi slot is v's placeholder
      subst hsv
      have hk' := eq_of_pMat_not_use hvK hk (not_useAt_vslot v) ((cls_eq_iff _ _).1 hc).1.symm
      subst hk'
      rcases hZk with ⟨-, hne⟩ | ⟨b, -, hb⟩
      · exact hne rfl
      · exact absurd hb (vslot_lt_slot v b 0).ne
    · -- the opposite-class slots below a Zi slot are in Di
      obtain ⟨hm, htr⟩ := (cls_eq_opp_iff _ _).1 hc
      rcases hZk with ⟨hnu, -⟩ | ⟨b, hPb, rfl⟩
      · exact absurd (eq_of_pMat_not_use hk (ht.trans hk) hnu hm) ht.ne
      by_cases hu : net.useAt (net.slot b 0)
      · obtain ⟨kk, e₀, hb⟩ := useAt_slot.1 hu
        obtain ⟨a, e', rfl, hidx, ha⟩ := cls_use_below ht (ht.trans hk) (hm.trans (pMat_slot_use hb 0))
        refine Or.inr ⟨a, hZo b a kk e₀ e' hPb ?_ hidx, rfl⟩
        rcases hb with hb | hb <;> rcases ha with ⟨ha, hat⟩ | ⟨ha, hat⟩
        · exact absurd (hat.trans (pTr_fwd hb).symm) htr
        · exact Or.inl ⟨hb, ha⟩
        · exact Or.inr ⟨hb, ha⟩
        · exact absurd (hat.trans (pTr_bwd hb).symm) htr
      · exact absurd (eq_of_pMat_not_use hk (ht.trans hk) hu hm) ht.ne
  have hD : ∀ k < net.K T, Di k → (∀ s < k, cls (net.pMat T) net.pTr s = cls (net.pMat T) net.pTr k → Di s) ∧
      ∀ z z' : Fin (net.K T) → ℝ, (∀ s : Fin (net.K T), (s : ℕ) < k → Zi s → z s = z' s) →
        inpM (fun _ => 1) (net.idealPhi Of) (net.thStar T Of) (net.K T) k z =
          inpM (fun _ => 1) (net.idealPhi Of) (net.thStar T Of) (net.K T) k z' := by
    intro k hk hDk
    refine ⟨fun s hs hc => ?_, fun z z' hzz => ?_⟩
    · -- the class members below a Di slot are in Di
      obtain ⟨hm, htr⟩ := (cls_eq_iff _ _).1 hc
      rcases hDk with hnu | ⟨b, hDb, rfl⟩
      · exact absurd (eq_of_pMat_not_use hk (hs.trans hk) hnu hm) hs.ne
      by_cases hu : net.useAt (net.slot b 0)
      · obtain ⟨kk, e₀, hb⟩ := useAt_slot.1 hu
        obtain ⟨a, e', rfl, hidx, ha⟩ := cls_use_below hs (hs.trans hk) (hm.trans (pMat_slot_use hb 0))
        refine Or.inr ⟨a, hDc b a kk e₀ e' hDb ?_ hidx, rfl⟩
        rcases hb with hb | hb <;> rcases ha with ⟨ha, hat⟩ | ⟨ha, hat⟩
        · exact Or.inl ⟨hb, ha⟩
        · exact absurd (htr.symm.trans hat) (by simp [pTr_fwd hb])
        · exact absurd (htr.symm.trans hat) (by simp [pTr_bwd hb])
        · exact Or.inr ⟨hb, ha⟩
      · exact absurd (eq_of_pMat_not_use hk (hs.trans hk) hu hm) hs.ne
    · -- the input of a Di slot reads Zi G-vars only
      have hcong : ∀ j, Zi j → eg (fun c : Fin k => z (Fin.castLE hk.le c)) j =
          eg (fun c : Fin k => z' (Fin.castLE hk.le c)) j := fun j hj => by
        unfold eg
        split_ifs with h
        · exact hzz ⟨j, h.trans hk⟩ h hj
        · rfl
      unfold inpM
      simp only [hk.le, ↓reduceDIte, one_mul]
      unfold idealPhi
      by_cases hu : net.useAt k
      · rcases hDk with hnu | ⟨b, hDb, rfl⟩
        · exact absurd hu hnu
        obtain ⟨kk, e₀, hb⟩ := useAt_slot.1 hu
        obtain ⟨-, hR, hV⟩ := hDt b kk e₀ hDb hb
        have hphi : ∀ u z, net.phiR u z (net.slot b 0) = net.reR u z 0 e₀ := fun u z => by
          rcases hb with hb | hb
          · exact phiR_fwd hb
          · exact phiR_bwd hb
        rw [hphi, hphi]
        refine reR0_congr hz hP (fun c hc => hcong _ (hZb c hc))
          (fun c e₁ e₂ _ hcm => by rw [idealZ_mom0 hcm, idealZ_mom0 hcm]) (fun w hw => ?_) hR hV
        unfold initR
        split
        · rfl
        · exact hcong _ (hZv w hw)
      · rw [phiR_not_use hu, phiR_not_use hu]
  have hsupp := zG_support (net.pMat T) net.pTr (fun _ => 1) (net.idealPhi Of) (net.thStar T Of) (net.vslot v)
    hZ hD hξ
  -- the rows
  have hU : ∀ j, Zi j → net.uStar T Of ξ j = net.uStar T Of ξ' j := fun j hj => by
    unfold uStar eg
    split_ifs with h
    · exact (hsupp j h).1 hj
    · rfl
  refine reR0_congr (u := net.uStar T Of ξ) (z := net.zStar T Of ξ) (u' := net.uStar T Of ξ')
    (z' := net.zStar T Of ξ') hz hP (fun c hc => hU _ (hZb c hc))
    (fun c e₁ e₂ _ hcm => by rw [zStar_mom hcm, zStar_mom hcm]) (fun w hw => ?_) he heV
  unfold initR
  split
  · rfl
  · exact hU _ (hZv w hw)

/-- The step-0 limit row of a regular expression is pseudo-Lipschitz in ξ. -/
lemma pl_reR0 (hreg : net.Reg) (hO : net.OuterPL Of) {e : RE Tag Vec} (he : e.Reg net.Bdd) :
    ∃ L p, PseudoLipschitz (fun ξ => net.reR (net.uStar T Of ξ) (net.zStar T Of ξ) 0 e) L p :=
  (net.genPL_reR hreg 0 he _ _ _ (plx_uStar hreg T hO) (plx_zStar hreg T hO)).pl

/-- **E[ξ_v · row] = 0** for a step-0 row of a set as in `reR0_indep`. -/
theorem integral_vslot_mul_reR0 (hreg : net.Reg) (hO : net.OuterPL Of) (hz : net.ZeroLr) (v : Vec)
    {P Dt : Tag → Prop} (hP : net.RowClosed P (· ≠ v))
    (hDt : ∀ b k e, Dt b → (net.ins b = .fwd k e ∨ net.ins b = .bwd k e) → P b ∧ e.Reads P ∧ e.ReadsV (· ≠ v))
    (hDc : ∀ b b' k e e', Dt b → (net.ins b = .fwd k e ∧ net.ins b' = .fwd k e' ∨
      net.ins b = .bwd k e ∧ net.ins b' = .bwd k e') → net.N.idx b' < net.N.idx b → Dt b')
    (hZo : ∀ b b' k e e', P b → (net.ins b = .fwd k e ∧ net.ins b' = .bwd k e' ∨
      net.ins b = .bwd k e ∧ net.ins b' = .fwd k e') → net.N.idx b' < net.N.idx b → Dt b')
    {e : RE Tag Vec} (he : e.Reads P) (heV : e.ReadsV (· ≠ v)) (hreg_e : e.Reg net.Bdd) :
    ∫ ξ, ξ ⟨net.vslot v, vslot_lt_K T v⟩ * net.reR (net.uStar T Of ξ) (net.zStar T Of ξ) 0 e
      ∂(stdPi (net.K T)) = 0 := by
  obtain ⟨L, p, hpl⟩ := pl_reR0 hreg hO hreg_e
  refine integral_coord_mul_eq_zero _ hpl fun ξ x => reR0_indep hz v hP hDt hDc hZo he heV fun j hj => ?_
  rw [Function.update_of_ne (fun h => hj (congrArg Fin.val h))]

omit [Fintype Mat] in
lemma lab_vslot_lt {j : ℕ} (h : j < Fintype.card Vec) : net.lab j = none := by
  unfold lab
  simp only [show ¬ Fintype.card Vec ≤ j by omega, ↓reduceIte]

/-- **The limit G-var of a vector parameter's free init is its Gaussian coordinate** (a placeholder of input 1). -/
lemma uStar_vslot (v : Vec) (ξ : Fin (net.K T) → ℝ) :
    net.uStar T Of ξ (net.vslot v) = ξ ⟨net.vslot v, vslot_lt_K T v⟩ := by
  have hvK := vslot_lt_K (net := net) T v
  have hnu := not_useAt_vslot (net := net) v
  have hfirst : ∀ s < net.vslot v, net.pMat T s ≠ net.pMat T (net.vslot v) := fun s hs hm =>
    hs.ne (eq_of_pMat_not_use hvK (hs.trans hvK) hnu hm)
  have hcls : ∀ s < net.vslot v, cls (net.pMat T) net.pTr s ≠ cls (net.pMat T) net.pTr (net.vslot v) :=
    fun s hs hc => hfirst s hs ((cls_eq_iff _ _).1 hc).1
  have hgram : GenX.gramG (net.pMat T) net.pTr (fun _ => 1) (net.idealPhi Of) (net.vslot v)
      (GenX.thetaStarG (net.pMat T) net.pTr (fun _ => 1) (net.idealPhi Of) (net.idealPsi Of) (net.K T) (net.vslot v))
      (net.vslot v) (net.vslot v) = 1 := by
    unfold GenX.gramG inpM
    simp only [le_refl, ↓reduceDIte, idealPhi, phiR_not_use hnu, mul_one]
    simp
  unfold uStar eg
  simp only [hvK, ↓reduceDIte]
  rw [show (⟨net.vslot v, hvK⟩ : Fin (net.K T)) = ⟨net.vslot v, Nat.succ_le_of_lt hvK⟩ from rfl,
    zG_first_use (net.pMat T) net.pTr (fun _ => 1) (net.idealPhi Of) hfirst _ (Nat.succ_le_of_lt hvK)]
  unfold thStar
  rw [pivotStar_first _ _ _ _ _ hvK hcls, hgram, Real.sqrt_one, one_mul]

/-- The limit G-vars below m read the coordinates below m only. -/
lemma uStar_prefix {m : ℕ} {ξ ξ' : Fin (net.K T) → ℝ} (h : ∀ j : Fin (net.K T), (j : ℕ) < m → ξ j = ξ' j) {i : ℕ}
    (hi : i < m) : net.uStar T Of ξ i = net.uStar T Of ξ' i := by
  unfold uStar eg
  split_ifs with hiK
  · have hle : i + 1 ≤ net.K T := hiK
    have hc : (⟨i, hiK⟩ : Fin (net.K T)) = Fin.castLE hle (Fin.last i) := rfl
    unfold GenX.zG
    rw [hc, stG_castLE _ _ _ _ _ hle, stG_castLE _ _ _ _ _ hle]
    congr 2
    funext c
    exact h _ (lt_of_le_of_lt (Nat.lt_succ_iff.1 c.isLt) hi)
  · rfl

/-- **A step-0 row reading ranks below a reads the coordinates below a's step-0 slot only.** -/
lemma reR0_prefix (hwf : net.WF) {a : Tag} {e : RE Tag Vec} (he : e.Reads fun b => net.N.rk b < net.N.rk a)
    {ξ ξ' : Fin (net.K T) → ℝ} (h : ∀ j : Fin (net.K T), (j : ℕ) < net.slot a 0 → ξ j = ξ' j) :
    net.reR (net.uStar T Of ξ) (net.zStar T Of ξ) 0 e = net.reR (net.uStar T Of ξ') (net.zStar T Of ξ') 0 e :=
  reR_congr hwf (fun _ hi => uStar_prefix h hi)
    (fun _ hi => idealZ_congr _ (fun _ hi' => uStar_prefix h (hi'.trans hi)) fun _ _ => rfl) he

end Net

end TensorEngine.Programs.AdamNet
