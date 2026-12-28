/- The master theorem's two premises for a compiled program (`Core/Netsor.lean`'s `unshared`, `gaussFwd`, `kinkFree`
   checks): the pivots (`Prog.pivots`) and no relu VJP at a kink (`Prog.noKink`). With no earlier use of its matrix,
   a vector or forward matrix stage's limit row is its pivot times its own Gaussian coordinate, so the pivot is positive, a
   Gaussian pre-activation is a nonzero linear form of the row (null at 0) and a moment stage's input is 0. -/
import TensorEngine.Proofs.Core.NetsorProg
import TensorEngine.Proofs.Core.NetsorSupport

open MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Core.Netsor

open TensorEngine.Programs TensorEngine.Programs.GenX TensorEngine.Programs.GenX.ParamControlled TensorEngine.Rate

variable {p : Prog} {μ : Model}

theorem Prog.unshared_wf (h : p.unshared = true) : p.Wf := Prog.wf_sound (Bool.and_eq_true_iff.mp h).1

theorem Prog.unshared_forward (h : p.unshared = true) : p.forward ≤ p.instrs.length :=
  (Prog.unshared_wf h).fwd

theorem Prog.unshared_mat (h : p.unshared = true) (k : ℕ) (hk : k < p.instrs.length)
    (hm : p.instrs[k].mom = false) : p.instrs[k].mat < p.mats.length := by
  obtain ⟨i, hi, -, ht⟩ := (Prog.unshared_wf h).instr k hk
  rw [List.getElem?_eq_getElem hk, Option.some.injEq] at hi
  subst i
  exact (ht hm).2

theorem Prog.plain_matrix (h : p.plain = true) {k : ℕ} (hk : k < p.instrs.length) :
    p.instrs[k].mom = false := (Prog.plain_instr h (List.getElem?_eq_getElem hk)).1

theorem Prog.unshared_sep (h : p.unshared = true) {i j : ℕ} (hi : i < p.instrs.length) (hj : j < p.instrs.length)
    (hij : i < j) (hm : p.instrs[i].mat = p.instrs[j].mat) (hi' : p.instrs[i].mom = false)
    (hj' : p.instrs[j].mom = false) : i < p.forward ∧ p.forward ≤ j := by
  have key : ∀ k (hl : k < p.instrs.length), p.instrs[k].mom = false →
      p.uses[if k < p.forward then p.instrs[k].mat else p.mats.length + p.instrs[k].mat]? = some k := by
    intro k hl hk
    have := List.all_eq_true.mp (Bool.and_eq_true_iff.mp h).2 (p.instrs[k], k)
      (List.mem_zipIdx_iff_getElem?.mpr (List.getElem?_eq_getElem hl))
    simpa [hk] using this
  have x := key i hi hi'
  have y := key j hj hj'
  rw [hm] at x
  by_cases hjf : j < p.forward
  · rw [ite_eq_left hjf] at y
    rw [ite_eq_left (hij.trans hjf), y] at x
    exact absurd (Option.some.inj x).symm hij.ne
  · refine ⟨?_, not_lt.mp hjf⟩
    by_contra hif
    rw [ite_eq_right hjf] at y
    rw [ite_eq_right hif, y] at x
    exact absurd (Option.some.inj x).symm hij.ne

@[simp] theorem Prog.init_slot (j : ℕ) : p.atInit.gSlot j = p.gSlot j := by
  simp only [Prog.gSlot, Prog.atInit, List.getElem?_toArray, List.getElem?_map]
  cases p.instrs[j]? <;> rfl

theorem Prog.gSlot_iff {k : ℕ} (hl : k < p.instrs.length) :
    p.gSlot k = true ↔ p.instrs[k].mom = false := by simp [Prog.gSlot, hl]

/-- Initial-vector or matrix coordinate in the forward prefix, excluding moment slots. -/
def Prog.IsG (p : Prog) (μ : Model) (s : ℕ) : Prop :=
  s < p.vectors μ ∨ p.gSlot (s - p.vectors μ) = true

theorem Prog.plain_isG (h : p.Good) {s : ℕ} (hs : s < p.vectors μ + p.forward) : p.IsG μ s := by
  by_cases hv : s < p.vectors μ
  · exact Or.inl hv
  · have hl : s - p.vectors μ < p.instrs.length := by have := h.fwd; omega
    exact Or.inr ((Prog.gSlot_iff hl).2 (Prog.plain_matrix h.plain hl))

theorem Expr.reluAll_of_vjpFree {ok : Expr → Bool} : ∀ {e : Expr}, e.vjpFree = true → e.reluAll ok = true
  | .g _, _ | .v _, _ | .c _, _ | .lit _, _ | .mom _, _ | .seed, _ => rfl
  | .act _ e, h | .map _ e, h => by
    simp only [Expr.reluAll, Expr.fold, Expr.vjpFree] at h ⊢
    exact Expr.reluAll_of_vjpFree h
  | .add x y, h | .mul x y, h => by
    simp only [Expr.reluAll, Expr.fold, Expr.vjpFree, Bool.and_eq_true] at h ⊢
    exact ⟨Expr.reluAll_of_vjpFree h.1, Expr.reluAll_of_vjpFree h.2⟩
  | .vjp .., h => absurd h (by simp [Expr.vjpFree, Expr.fold])

theorem Prog.reluAll_iff {ok : ℕ → Expr → Bool} : p.reluAll ok = true ↔
    (∀ k (i : Instr), p.instrs[k]? = some i → i.input.reluAll (ok (min k p.forward)) = true) ∧
      ∀ r ∈ p.rows, r.expr.reluAll (ok p.forward) = true := by
  simp only [Prog.reluAll, List.getElem_toArray, Bool.and_eq_true, List.all_eq_true, List.mem_finRange, true_implies]
  refine and_congr_left' ⟨fun h k i hi => ?_, fun h k => h k _ (List.getElem?_eq_getElem k.2)⟩
  obtain ⟨hk, rfl⟩ := List.getElem?_eq_some_iff.1 hi
  exact h ⟨k, hk⟩

theorem Prog.kinkFree_iff : p.kinkFree = true ↔ p.gaussFwd = true ∧ p.readout.vjpFree = true ∧
    (∀ k (i : Instr), p.instrs[k]? = some i →
      i.input.reluAll (fun x => (p.support (min k p.forward) x).ae) = true) ∧
      ∀ r ∈ p.rows, r.expr.reluAll (fun x => (p.support p.forward x).ae) = true := by
  rw [Prog.kinkFree, Bool.and_eq_true, Bool.and_eq_true, Prog.reluAll_iff, and_assoc]

theorem Tape.denote_gvar {t : Tape} {a m sc : ℕ} {tr : Bool} {e : Term} (h : t.stages[a]? = some (.gvar m tr sc e)) :
    (t.denote μ).σ a = μ.κ sc ∧ (∀ mm u : Fin a → ℝ, (t.denote μ).φ a mm u = e.eval μ (coord u) (coord mm) 0) ∧
      ((t.denote μ).mat a : ℕ) = m % (t.mats + 1) := by
  simp [Tape.denote, h, Stage.mat]

theorem Tape.denote_vec {t : Tape} {a m : ℕ} (h : t.stages[a]? = some (.vec m)) :
    (t.denote μ).σ a = 1 ∧ (∀ mm u : Fin a → ℝ, (t.denote μ).φ a mm u = 1) ∧
      ((t.denote μ).mat a : ℕ) = m % (t.mats + 1) := by
  simp [Tape.denote, h, Stage.mat]

theorem Tape.denote_mom {t : Tape} {a m : ℕ} {e : Term} (h : t.stages[a]? = some (.mom m e)) :
    ∀ mm u : Fin a → ℝ, (t.denote μ).φ a mm u = 0 := by
  intro mm u
  simp [Tape.denote, h]

theorem Prog.denote_gvar {a m sc : ℕ} {tr : Bool} {e : Term} (h : (p.tape p.zeroVec μ.dOut).stages[a]? = some (.gvar m tr sc e)) :
    (p.denote p.zeroVec μ).σ a = μ.κ sc ∧ (∀ mm u : Fin a → ℝ, (p.denote p.zeroVec μ).φ a mm u = e.eval μ (coord u) (coord mm) 0) ∧
      ((p.denote p.zeroVec μ).mat a : ℕ) = m % p.matrices μ :=
  Tape.denote_gvar h

theorem Prog.denote_vec {a m : ℕ} (h : (p.tape p.zeroVec μ.dOut).stages[a]? = some (.vec m)) :
    (p.denote p.zeroVec μ).σ a = 1 ∧ (∀ mm u : Fin a → ℝ, (p.denote p.zeroVec μ).φ a mm u = 1) ∧
      ((p.denote p.zeroVec μ).mat a : ℕ) = m % p.matrices μ :=
  Tape.denote_vec h

theorem Prog.matrices_gt : p.mats.length < p.matrices μ := by
  unfold Prog.matrices
  omega

theorem Prog.instr_mat (hU : p.unshared = true) {k : ℕ} (hl : k < p.instrs.length) :
    ((p.denote p.zeroVec μ).mat (p.gStage μ.dOut k) : ℕ) =
      if p.instrs[k].mom then p.mats.length + p.vectors μ else p.instrs[k].mat := by
  have hs := p.stage_instr (z := p.zeroVec) μ (Prog.unshared_forward hU) (List.getElem?_eq_getElem hl)
  cases hm : p.instrs[k].mom
  · simp only [hm, Bool.false_eq_true, ↓reduceIte] at hs ⊢
    rw [(Prog.denote_gvar hs).2.2]
    exact Nat.mod_eq_of_lt ((Prog.unshared_mat hU k hl hm).trans Prog.matrices_gt)
  · simp only [hm, ↓reduceIte] at hs ⊢
    simp only [Prog.denote, Tape.denote, hs, Option.map_some, Option.getD_some, Stage.mat]
    apply Nat.mod_eq_of_lt
    change p.mats.length + p.vectors μ < p.matrices μ
    unfold Prog.vectors Prog.matrices
    omega

theorem Prog.fwd_stage (hU : p.unshared = true) {k : ℕ} (hk : k < p.forward) (hg : p.gSlot k = true) :
    ∃ hl : k < p.instrs.length, (p.tape p.zeroVec μ.dOut).stages[p.vectors μ + k]? =
        some (.gvar p.instrs[k].mat p.instrs[k].tr p.instrs[k].scale (p.lower μ.dOut p.instrs[k].input)) ∧
      ((p.denote p.zeroVec μ).mat (p.vectors μ + k) : ℕ) = p.instrs[k].mat := by
  have hl := hk.trans_le (Prog.unshared_forward hU)
  have hn := (Prog.gSlot_iff hl).1 hg
  have hst := p.stage_gvar (z := p.zeroVec) μ (Prog.unshared_forward hU) (List.getElem?_eq_getElem hl) hn
  have hm := Prog.instr_mat (μ := μ) hU hl
  rw [show p.gStage μ.dOut k = p.vectors μ + k by simp [Prog.gStage, Prog.vectors, hk]] at hst hm
  exact ⟨hl, hst, by simpa [hn] using hm⟩

theorem Prog.Good.slot (h : p.Good) {k : ℕ} (hk : k < p.forward) : p.gSlot k = true :=
  (Prog.gSlot_iff (hk.trans_le h.fwd)).2 (Prog.plain_matrix h.plain _)

theorem Prog.vec_mat {a : ℕ} (ha : a < p.vectors μ) : ((p.denote p.zeroVec μ).mat a : ℕ) = p.mats.length + a := by
  have hm : p.matrices μ = p.mats.length + (p.vecs.length + μ.dOut) + p.biasRows μ.dOut + 1 := rfl
  have h3 : ((p.denote p.zeroVec μ).mat a : ℕ) = (p.mats.length + a) % p.matrices μ := by
    have hs := p.stage_vecs (z := p.zeroVec) μ.dOut ha
    unfold Prog.vecStage at hs
    split at hs
    · exact (Prog.denote_gvar hs).2.2
    · exact (Prog.denote_vec hs).2.2
  rw [h3]
  exact Nat.mod_eq_of_lt (by unfold Prog.vectors at ha <;> omega)

theorem Prog.vec_stage {a : ℕ} (ha : a < p.vectors μ) (hz : p.zeroVec a = false) :
    (p.denote p.zeroVec μ).σ a = 1 ∧ ∀ m u : Fin a → ℝ, (p.denote p.zeroVec μ).φ a m u = 1 := by
  obtain ⟨h1, h2, -⟩ := Prog.denote_vec (μ := μ) (p.stage_vec (z := p.zeroVec) μ.dOut ha hz)
  exact ⟨h1, h2⟩

/-- A zero initial vector's stage reads 0. -/
theorem Prog.zero_phi {a : ℕ} (hz : p.zeroVec a = true) : ∀ m u : Fin a → ℝ, (p.denote p.zeroVec μ).φ a m u = 0 := by
  have hs := p.stage_zero (z := p.zeroVec) μ.dOut (show a < p.vecs.length + μ.dOut from (p.zeroVec_lt hz).trans_le (by omega)) hz
  simp [(Prog.denote_gvar hs).2.1, Term.eval]

/-- No earlier stage shares the matrix of a vector or forward stage. -/
theorem Prog.fresh (hU : p.unshared = true) {s : ℕ} (hs : s < p.vectors μ + p.forward) (hg : p.IsG μ s) :
    ∀ t < s, (p.denote p.zeroVec μ).mat t ≠ (p.denote p.zeroVec μ).mat s := by
  intro t ht h
  have h' := congrArg Fin.val h
  by_cases hsv : s < p.vectors μ
  · rw [Prog.vec_mat hsv, Prog.vec_mat (ht.trans hsv)] at h'
    omega
  · obtain ⟨k, rfl⟩ : ∃ k, s = p.vectors μ + k := ⟨s - p.vectors μ, by omega⟩
    have hk : p.gSlot k = true := by simpa using Or.resolve_left hg hsv
    obtain ⟨hl, -, hm⟩ := Prog.fwd_stage (μ := μ) hU (show k < p.forward by omega) hk
    rw [hm] at h'
    have hlt := Prog.unshared_mat hU k hl ((Prog.gSlot_iff hl).1 hk)
    by_cases htv : t < p.vectors μ
    · rw [Prog.vec_mat htv] at h'
      omega
    · obtain ⟨k', rfl⟩ : ∃ k', t = p.vectors μ + k' := ⟨t - p.vectors μ, by omega⟩
      have hk' : k' < p.forward := by omega
      have hl' := hk'.trans_le (Prog.unshared_forward hU)
      have hm' := Prog.instr_mat (μ := μ) hU hl'
      rw [show p.gStage μ.dOut k' = p.vectors μ + k' by simp [Prog.gStage, Prog.vectors, hk']] at hm'
      rw [hm'] at h'
      split at h'
      · omega
      · rename_i hnm
        have := Prog.unshared_sep hU hl' hl (by omega) h' (by simpa using hnm) ((Prog.gSlot_iff hl).1 hk)
        omega

/-- A zero initial vector's pivot is 0: it reads 0 and no earlier stage shares its matrix. -/
theorem Prog.pivotStar_zero (hU : p.unshared = true) {a : ℕ} (hz : p.zeroVec a = true) :
    (p.denote p.zeroVec μ).pivotStar a = 0 := by
  have ha : a < p.vectors μ + p.forward := by
    have := p.zeroVec_lt hz
    unfold Prog.vectors
    omega
  have hf := Prog.fresh (μ := μ) hU ha (Or.inl (Prog.vecs_lt_vectors (p.zeroVec_lt hz)))
  have hpiv : (p.denote p.zeroVec μ).pivotStar a = √(gramG (p.denote p.zeroVec μ).mat (p.denote p.zeroVec μ).tr (p.denote p.zeroVec μ).σ (p.denote p.zeroVec μ).φ a
      ((p.denote p.zeroVec μ).star a) a a) := cholRec_first _ _ fun t ht h => hf t ht ((cls_eq_iff _ _).1 h).1
  rw [hpiv]
  simp [gramG, inpM, Prog.zero_phi hz]

theorem Expr.leaves_valid {np nv b : ℕ} {e : Expr} {l : List Expr} (h : e.leaves np nv b = some l) :
    l ≠ [] ∧ ∀ x ∈ l, (∃ j < b, x = .g j) ∨ ∃ q < np, ∃ i < nv, x = .mul (.c q) (.v i) := by
  fun_induction Expr.leaves np nv b e generalizing l with
  | case1 j hj =>
    cases h
    simp [hj]
  | case3 q i hq =>
    cases h
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hq
    simp [hq]
  | case5 x y l1 l2 h1 h2 ih1 ih2 =>
    cases h
    obtain ⟨n1, v1⟩ := ih1 h2
    obtain ⟨-, v2⟩ := ih2 h1
    refine ⟨by simp [n1], fun z hz => ?_⟩
    rcases List.mem_append.1 hz with hz | hz
    exacts [v1 z hz, v2 z hz]
  | _ => simp at h

/-- A zero-free expression's leaves read no zero column. -/
theorem Expr.leaves_zfree {z : ℕ → Bool} {np nv b : ℕ} {e : Expr} {l : List Expr} (h0 : e.ZFree z)
    (h : e.leaves np nv b = some l) : ∀ x ∈ l, x.zcol z = false := by
  fun_induction Expr.leaves np nv b e generalizing l with
  | case1 j hj =>
    cases h
    simp [Expr.zcol]
  | case3 q i hq =>
    cases h
    simpa [Expr.ZFree] using h0
  | case5 x y l1 l2 h1 h2 ih1 ih2 =>
    cases h
    simp only [Expr.ZFree] at h0
    intro w hw
    rcases List.mem_append.1 hw with hw | hw
    exacts [ih1 h0.1 h2 w hw, ih2 h0.2 h1 w hw]
  | _ => simp at h

theorem Prog.leaves_eval (d : ℕ) {np nv b : ℕ} {e : Expr} {l : List Expr} (h : e.leaves np nv b = some l)
    (u m : ℕ → ℝ) (r : ℕ) :
    (p.lower d e).eval μ u m r = (l.map fun x => (p.lower d x).eval μ u m r).sum := by
  fun_induction Expr.leaves np nv b e generalizing l with
  | case1 j hj =>
    cases h
    simp [Prog.lower, Term.eval]
  | case3 q i hq =>
    cases h
    simp [Prog.lower, Term.eval]
  | case5 x y l1 l2 h1 h2 ih1 ih2 =>
    cases h
    simp [Prog.lower, Term.eval, ih1 h2, ih2 h1]
  | _ => simp at h

/-- The coordinate a leaf reads. -/
def Expr.crd (g : ℕ → ℕ) : Expr → ℕ
  | .g j => g j
  | .mul _ (.v i) => i
  | _ => 0

/-- The coefficient of a leaf's coordinate in its Gaussian limit. -/
def Expr.coef (g : ℕ → ℕ) (ℓ κ : ℕ → ℝ) : Expr → ℝ
  | .g j => ℓ (g j)
  | .mul (.c q) (.v i) => κ q * ℓ i
  | _ => 0

theorem sum_coord_mul {a : ℕ} (ξ : Fin a → ℝ) {α : Type*} (l : List α) (c : α → ℕ) (r : α → ℝ)
    (hc : ∀ x ∈ l, c x < a) :
    ∑ k : Fin a, (l.map fun x => if c x = k.val then r x else 0).sum * ξ k =
      (l.map fun x => r x * coord ξ (c x)).sum := by
  induction l with
  | nil => simp
  | cons x t ih =>
    have hx := hc x (by simp)
    simp only [List.map_cons, List.sum_cons, add_mul, Finset.sum_add_distrib]
    rw [ih fun y hy => hc y (by simp [hy])]
    congr 1
    rw [Finset.sum_eq_single ⟨c x, hx⟩]
    · simp [coord, hx]
    · intro k _ hk
      simp [Ne.symm (Fin.val_ne_of_ne hk)]
    · simp

/-- A zero-free Gaussian expression (`Expr.gauss`) read at a row map linear in its leaves' coordinates is a nonzero
    linear form. -/
theorem Prog.gauss_lin (d : ℕ) {a np nv b : ℕ} {e : Expr} (he : e.gauss np nv b = true) (h0 : e.ZFree p.zeroVec)
    (ok : ℕ → Prop) (hread : ∀ l, e.leaves np nv b = some l → ∀ j, Expr.g j ∈ l → ok j)
    (ℓ : ℕ → ℝ)
    (hκ : ∀ q < np, μ.κ q ≠ 0) (hj : ∀ j < b, ok j → p.gStage d j < a ∧ ℓ (p.gStage d j) ≠ 0)
    (hi : ∀ i < nv, p.zeroVec i = false → i < a ∧ ℓ i ≠ 0)
    (hgg : ∀ j < b, ∀ j' < b, p.gStage d j = p.gStage d j' → j = j')
    (hgi : ∀ j < b, ∀ i < nv, p.gStage d j ≠ i) (U : (Fin a → ℝ) → ℕ → ℝ)
    (hU : ∀ ξ c, (c < nv ∨ ∃ j < b, ok j ∧ p.gStage d j = c) → U ξ c = ℓ c * coord ξ c) :
    ∃ w : Fin a → ℝ, (∃ k, w k ≠ 0) ∧
      ∀ (ξ : Fin a → ℝ) (m : ℕ → ℝ) (s : ℕ), (p.lower d e).eval μ (U ξ) m s = ∑ k, w k * ξ k := by
  unfold Expr.gauss at he
  split at he
  · rename_i l hl
    obtain ⟨hne, hv⟩ := Expr.leaves_valid hl
    have hz := Expr.leaves_zfree h0 hl
    have hkey := of_decide_eq_true he
    have hcrd : ∀ x ∈ l, Expr.crd (p.gStage d) x < a ∧ Expr.coef (p.gStage d) ℓ μ.κ x ≠ 0 := by
      intro x hx
      rcases hv x hx with ⟨j, hjb, rfl⟩ | ⟨q, hq, i, hiv, rfl⟩
      · exact hj j hjb (hread l hl j hx)
      · have hi' := hi i hiv (hz _ hx)
        exact ⟨hi'.1, mul_ne_zero (hκ q hq) hi'.2⟩
    have hinj : (l.map (Expr.crd (p.gStage d))).Nodup := by
      rw [List.Nodup, List.pairwise_map] at hkey ⊢
      refine hkey.imp_of_mem fun {x y} hx hy hxy h => hxy ?_
      rcases hv x hx with ⟨j, hjb, rfl⟩ | ⟨q, hq, i, hiv, rfl⟩
      · rcases hv y hy with ⟨j', hjb', rfl⟩ | ⟨q', hq', i', hiv', rfl⟩
        · simp [Expr.crd] at h
          simp [Expr.key, hgg j hjb j' hjb' h]
        · exact absurd h (hgi j hjb i' hiv')
      · rcases hv y hy with ⟨j', hjb', rfl⟩ | ⟨q', hq', i', hiv', rfl⟩
        · exact absurd h.symm (hgi j' hjb' i hiv)
        · simp [Expr.crd] at h
          simp [Expr.key, h]
    have hev : ∀ ξ m s, ∀ x ∈ l, (p.lower d x).eval μ (U ξ) m s =
        Expr.coef (p.gStage d) ℓ μ.κ x * coord ξ (Expr.crd (p.gStage d) x) := by
      intro ξ m s x hx
      rcases hv x hx with ⟨j, hjb, rfl⟩ | ⟨q, hq, i, hiv, rfl⟩
      · simp [Prog.lower, Term.eval, Expr.crd, Expr.coef, hU ξ (p.gStage d j) (Or.inr ⟨j, hjb, hread l hl j hx, rfl⟩)]
      · simp [Prog.lower, Term.eval, Expr.crd, Expr.coef, hU ξ i (Or.inl hiv), mul_assoc]
    refine ⟨fun k => (l.map fun x =>
      if Expr.crd (p.gStage d) x = k.val then Expr.coef (p.gStage d) ℓ μ.κ x else 0).sum, ?_, fun ξ m s => ?_⟩
    · obtain ⟨x0, t, rfl⟩ := List.exists_cons_of_ne_nil hne
      obtain ⟨hlt, hc0⟩ := hcrd x0 (by simp)
      refine ⟨⟨Expr.crd (p.gStage d) x0, hlt⟩, ?_⟩
      have ht : ∀ y ∈ t, Expr.crd (p.gStage d) y ≠ Expr.crd (p.gStage d) x0 := fun y hy =>
        fun h => (List.nodup_cons.1 hinj).1 (List.mem_map.2 ⟨y, hy, h⟩)
      simp only [List.map_cons, List.sum_cons, ite_true]
      rw [List.sum_eq_zero fun z hz => ?_, add_zero]
      · exact hc0
      · obtain ⟨y, hy, rfl⟩ := List.mem_map.1 hz
        simp [ht y hy]
    · rw [Prog.leaves_eval d hl, sum_coord_mul ξ l (Expr.crd (p.gStage d)) (Expr.coef (p.gStage d) ℓ μ.κ)
        fun x hx => (hcrd x hx).1]
      exact congrArg List.sum (List.map_congr_left fun x hx => hev ξ m s x hx)
  · exact absurd he (by simp)

theorem Prog.lower_not_kinked_of_vjpFree (d : ℕ) {u m : ℕ → ℝ} {r : ℕ} :
    ∀ {e : Expr}, e.vjpFree = true → ¬ (p.lower d e).Kinked μ u m r
  | .g _, _ => id
  | .v _, _ => id
  | .c _, _ => id
  | .lit _, _ => id
  | .mom _, _ => id
  | .seed, _ => by simp [Prog.lower, Term.Kinked]
  | .map f e, h => Prog.lower_not_kinked_of_vjpFree d (e := e) (by simpa [Expr.vjpFree, Expr.fold] using h)
  | .act _ e, h => Prog.lower_not_kinked_of_vjpFree d (e := e) (by simpa [Expr.vjpFree, Expr.fold] using h)
  | .add x y, h => by
    simp only [Expr.vjpFree, Expr.fold, Bool.and_eq_true] at h
    simp [Prog.lower, Term.Kinked, Prog.lower_not_kinked_of_vjpFree d h.1, Prog.lower_not_kinked_of_vjpFree d h.2]
  | .mul x y, h => by
    simp only [Expr.vjpFree, Expr.fold, Bool.and_eq_true] at h
    simp [Prog.lower, Term.Kinked, Prog.lower_not_kinked_of_vjpFree d h.1, Prog.lower_not_kinked_of_vjpFree d h.2]
  | .vjp .., h => by simp [Expr.vjpFree, Expr.fold] at h

theorem Expr.zcol_vjpFree {z : ℕ → Bool} {e : Expr} (h : e.zcol z = true) : e.vjpFree = true := by
  match e, h with
  | .mul (.c _) (.v _), _ => rfl

/-- What the init view drops reads no VJP. -/
theorem Expr.vjpFree_init {z : ℕ → Bool} : ∀ {e : Expr}, (e.init z).vjpFree = true → e.vjpFree = true
  | .add a b, h => by
    simp only [Expr.init] at h
    split_ifs at h with h1 h2
    · exact Bool.and_eq_true_iff.mpr ⟨Expr.vjpFree_init h, Expr.zcol_vjpFree h1⟩
    · exact Bool.and_eq_true_iff.mpr ⟨Expr.zcol_vjpFree h2, Expr.vjpFree_init h⟩
    · simp only [Expr.vjpFree, Expr.fold, Bool.and_eq_true] at h ⊢
      exact ⟨Expr.vjpFree_init h.1, Expr.vjpFree_init h.2⟩
  | .mul a b, h => by
    have key : (a.init z).vjpFree = true ∧ (b.init z).vjpFree = true := by
      simp only [Expr.init] at h
      split_ifs at h with h0
      · generalize a.init z = A at h0 ⊢
        generalize b.init z = B at h0 ⊢
        cases A <;> cases B <;> simp_all [Expr.zcol, Expr.vjpFree, Expr.fold]
      · simpa [Expr.vjpFree, Expr.fold] using h
    simp only [Expr.vjpFree, Expr.fold, Bool.and_eq_true]
    exact ⟨Expr.vjpFree_init key.1, Expr.vjpFree_init key.2⟩
  | .act _ e, h | .map _ e, h => by
    simp only [Expr.init, Expr.vjpFree, Expr.fold] at h ⊢
    exact Expr.vjpFree_init h
  | .vjp .., h => by simp [Expr.init, Expr.vjpFree, Expr.fold] at h
  | .g _, _ | .v _, _ | .c _, _ | .seed, _ | .lit _, _ | .mom _, _ => rfl

/-- A row reads no kink where its init view reads none and the zero vectors' coordinates are 0. -/
theorem Prog.not_kinked_init (d : ℕ) {u m : ℕ → ℝ} {r : ℕ} (hz : ∀ i, p.zeroVec i = true → u i = 0) :
    ∀ e : Expr, ¬ (p.lower d (e.init p.zeroVec)).Kinked μ u m r → ¬ (p.lower d e).Kinked μ u m r
  | .add a b, h => by
    simp only [Expr.init] at h
    simp only [Prog.lower, Term.Kinked, not_or]
    split_ifs at h with h1 h2
    · exact ⟨Prog.not_kinked_init d hz a h, Prog.lower_not_kinked_of_vjpFree d (Expr.zcol_vjpFree h1)⟩
    · exact ⟨Prog.lower_not_kinked_of_vjpFree d (Expr.zcol_vjpFree h2), Prog.not_kinked_init d hz b h⟩
    · simp only [Prog.lower, Term.Kinked, not_or] at h
      exact ⟨Prog.not_kinked_init d hz a h.1, Prog.not_kinked_init d hz b h.2⟩
  | .mul a b, h => by
    by_cases h0 : (Expr.mul (a.init p.zeroVec) (b.init p.zeroVec)).zcol p.zeroVec = true
    · exact Prog.lower_not_kinked_of_vjpFree d (Expr.vjpFree_init (z := p.zeroVec) (e := .mul a b)
        (by simp [Expr.init, h0, Expr.vjpFree, Expr.fold]))
    · rw [Bool.not_eq_true] at h0
      simp only [Expr.init, h0, Bool.false_eq_true, ↓reduceIte, Prog.lower, Term.Kinked, not_or] at h ⊢
      exact ⟨Prog.not_kinked_init d hz a h.1, Prog.not_kinked_init d hz b h.2⟩
  | .act _ e, h | .map _ e, h => by
    simp only [Expr.init, Prog.lower, Term.Kinked] at h ⊢
    exact Prog.not_kinked_init d hz e h
  | .vjp k dy x, h => by
    simp only [Expr.init, Prog.lower, Term.Kinked, not_or, Prog.lower_init μ d hz] at h ⊢
    exact ⟨Prog.not_kinked_init d hz dy h.1, Prog.not_kinked_init d hz x h.2.1, h.2.2⟩
  | .g _, h | .v _, h | .c _, h | .seed, h | .lit _, h | .mom _, h => h

/-- It suffices that each relu VJP's argument is almost surely nonzero. -/
theorem Prog.ae_not_kinked_expr (d : ℕ) {a : ℕ} {z : ℕ → Bool} (U : (Fin a → ℝ) → ℕ → ℝ) (M : ℕ → ℝ)
    (r : ℕ) {ok : Expr → Bool}
    (hne : ∀ x : Expr, ok x = true → x.ZFree z →
      ∀ᵐ ξ ∂(stdPi a), (p.lower d x).eval μ (U ξ) M r ≠ 0) :
    ∀ e : Expr, e.ZFree z → e.reluAll ok = true →
      ∀ᵐ ξ ∂(stdPi a), ¬ (p.lower d e).Kinked μ (U ξ) M r := by
  intro e
  induction e with
  | g j | v i | c q | seed | lit q | mom b =>
    exact fun _ _ => ae_of_all _ fun ξ => Prog.lower_not_kinked_of_vjpFree d rfl
  | act k e ih => exact fun h0 h => ih h0 (by simpa [Expr.reluAll, Expr.fold] using h)
  | map f e ih => exact fun h0 h => ih h0 (by simpa [Expr.reluAll, Expr.fold] using h)
  | add x y ihx ihy =>
    intro h0 h
    simp only [Expr.ZFree] at h0
    simp only [Expr.reluAll, Expr.fold, Bool.and_eq_true] at h
    filter_upwards [ihx h0.1 h.1, ihy h0.2 h.2] with ξ h1 h2
    simp [Prog.lower, Term.Kinked, h1, h2]
  | mul x y ihx ihy =>
    intro h0 h
    simp only [Expr.ZFree] at h0
    simp only [Expr.reluAll, Expr.fold, Bool.and_eq_true] at h
    filter_upwards [ihx h0.2.1 h.1, ihy h0.2.2 h.2] with ξ h1 h2
    simp [Prog.lower, Term.Kinked, h1, h2]
  | vjp k dy x ihd ihx =>
    intro h0 h
    simp only [Expr.ZFree] at h0
    simp only [Expr.reluAll, Expr.fold, Bool.and_eq_true] at h
    obtain ⟨⟨hd, hx⟩, hk⟩ := h
    have h3 : ∀ᵐ ξ ∂(stdPi a), k = .relu → (p.lower d x).eval μ (U ξ) M r ≠ 0 := by
      cases k with
      | relu =>
        exact (hne x hk h0.2).mono fun _ h _ => h
      | tanh => exact ae_of_all _ fun ξ h => absurd h (by simp)
      | silu => exact ae_of_all _ fun ξ h => absurd h (by simp)
    filter_upwards [ihd h0.1 hd, ihx h0.2 hx, h3] with ξ h1 h2 h4
    simp only [Prog.lower, Term.Kinked, not_or]
    exact ⟨h1, h2, fun h5 => h4 h5.1 h5.2⟩

/-- The G-var coordinate, at any parameter point, of a stage with no earlier use of its matrix is its pivot there times
    its own coordinate. -/
theorem Spec.coord_zG {M : ℕ} (S : Spec M) {s : ℕ} (hf : ∀ t < s, S.mat t ≠ S.mat s) (a : ℕ) (θ : ParG a)
    (ξ : Fin a → ℝ) : coord (zG S.mat S.tr S.σ S.φ a θ ξ) s = pg θ 0 s s * coord ξ s := by
  by_cases hs : s < a
  · simp only [coord, hs, dite_true, zG_first_use S.mat S.tr S.σ S.φ hf a hs]
  · simp [coord, hs]

/-- The limit row of a stage with no earlier use of its matrix: its G-var is its pivot times its own coordinate. -/
theorem Spec.coord_row {M : ℕ} (S : Spec M) {s : ℕ} (hf : ∀ t < s, S.mat t ≠ S.mat s) (a : ℕ) (ξ : Fin a → ℝ) :
    coord (S.row a ξ) s = S.pivotStar s * coord ξ s := by
  by_cases hs : s < a
  · simp only [Spec.row, Spec.coord_zG S hf, pg_star_own_chol S.mat S.tr S.σ S.ψ hs le_rfl]
  · simp [coord, hs]

/-- An initial vector's or forward G-var's coordinate of the init limit row is its pivot times its own coordinate. -/
theorem Prog.denote_own (hU : p.unshared = true) {a c : ℕ} (hc : c < p.vectors μ + p.forward) (hg : p.IsG μ c) (ξ : Fin a → ℝ) :
    coord ((p.denote p.zeroVec μ).row a ξ) c = (p.denote p.zeroVec μ).pivotStar c * coord ξ c :=
  Spec.coord_row _ (fun t ht => Prog.fresh (μ := μ) hU hc hg t ht) a ξ

/-- A zero initial vector's coordinate of the limit row is 0. -/
theorem Prog.row_zero (hU : p.unshared = true) {a i : ℕ} (hz : p.zeroVec i = true) (ξ : Fin a → ℝ) :
    coord ((p.denote p.zeroVec μ).row a ξ) i = 0 := by
  have := p.zeroVec_lt hz
  rw [p.denote_own hU (by unfold Prog.vectors; omega) (Or.inl (Prog.vecs_lt_vectors this)) ξ, Prog.pivotStar_zero hU hz, zero_mul]

/-- A Gaussian pre-activation read at a row map whose vector and forward coordinates are their pivots times their own
    coordinates is a nonzero linear form of ξ, given positive pivots below. -/
theorem Prog.lin (good : p.Good) (hκ : ∀ q < p.params.length, μ.κ q ≠ 0) {a b : ℕ}
    (hb : b ≤ p.forward) (hba : ∀ j < b, p.gStage μ.dOut j < a) (hva : p.vecs.length ≤ a)
    (hpos : ∀ t < p.vectors μ + b, p.IsG μ t → p.zeroVec t = false → 0 < (p.denote p.zeroVec μ).pivotStar t)
    (R : (Fin a → ℝ) → ℕ → ℝ)
    (hR : ∀ ξ c, c < p.vectors μ + b → p.IsG μ c → R ξ c = (p.denote p.zeroVec μ).pivotStar c * coord ξ c) {e : Expr}
    (he : e.gauss p.params.length p.vecs.length b = true) (h0 : e.ZFree p.zeroVec) :
    ∃ w : Fin a → ℝ, (∃ j, w j ≠ 0) ∧ ∀ (ξ : Fin a → ℝ) (m : ℕ → ℝ) (s : ℕ),
      (p.lower μ.dOut e).eval μ (R ξ) m s = ∑ j, w j * ξ j := by
  have hV : p.vecs.length ≤ p.vectors μ := by simp [Prog.vectors]
  have hg : ∀ j < b, p.gStage μ.dOut j = p.vectors μ + j := fun j hj => by
    simp [Prog.gStage, Prog.vectors, show j < p.forward by omega]
  have hgj : ∀ j < b, True → p.IsG μ (p.gStage μ.dOut j) := by
    intro j hj hs
    rw [hg j hj]
    exact Or.inr (by simpa using good.slot (hj.trans_le hb))
  refine Prog.gauss_lin μ.dOut he h0 (fun _ => True) (fun _ _ _ _ => trivial) (p.denote p.zeroVec μ).pivotStar hκ
    (fun j hj hs => ⟨hba j hj, (hpos _ (by rw [hg j hj] <;> omega) (hgj j hj hs)
      (p.zeroVec_ge (by rw [hg j hj] <;> omega))).ne'⟩)
    (fun i hi hz => ⟨by omega, (hpos i (by omega) (Or.inl (by omega)) hz).ne'⟩)
    (fun j hj j' hj' h => by
      rw [hg j hj, hg j' hj'] at h
      omega)
    (fun j hj i hi => by
      rw [hg j hj]
      omega)
    R (fun ξ c hc => ?_)
  rcases hc with hc | ⟨j, hj, hs, rfl⟩
  · exact hR _ _ (by omega) (Or.inl (by omega))
  · exact hR _ _ (by rw [hg j hj]; omega) (hgj j hj hs)

/-- The diagonal part of the limit row, with the readout coordinates removed from its ordering. -/
theorem Prog.support_sound (hκ : ∀ q < p.params.length, μ.κ q ≠ 0) {a b : ℕ}
    (hb : b ≤ p.forward) (hba : ∀ j < b, p.gStage μ.dOut j < a) (hva : p.vecs.length ≤ a)
    (hpos : ∀ t < p.vectors μ + b, p.IsG μ t → p.zeroVec t = false → 0 < (p.denote p.zeroVec μ).pivotStar t)
    (U : (Fin a → ℝ) → ℕ → ℝ)
    (hU : ∀ ξ c, c < p.vectors μ + b → p.IsG μ c → U ξ c = (p.denote p.zeroVec μ).pivotStar c * coord ξ c)
    (M : ℕ → ℝ) (r : ℕ) (e : Expr) :
    Support.Holds (p.atInit.support b e) (fun j : Fin a => if j.val < p.vecs.length then j.val else j.val - μ.dOut)
      (fun ξ => (p.lower μ.dOut e).eval μ (U ξ) M r) := by
  let rank := fun j : Fin a => if j.val < p.vecs.length then j.val else j.val - μ.dOut
  have coord_ok : ∀ i (hi : i < a), i < p.vectors μ + b → p.IsG μ i → p.zeroVec i = false →
      Support.Holds (.affine (rank ⟨i, hi⟩)) rank (fun ξ => U ξ i) := by
    intro i hi hlt hg hz
    simp only [hU _ i hlt hg, coord, hi, dite_true]
    exact (Support.coord_holds rank ⟨i, hi⟩).scale (hpos i hlt hg hz).ne'
  unfold Prog.support
  refine Prog.support_with_seed hκ U M r Support.unknown_holds (fun j => ?_) (fun i => ?_) e
  · split
    · rename_i h
      simp only [Bool.and_eq_true, decide_eq_true_eq, Prog.init_slot] at h
      have hj := hba j h.1
      have st : p.gStage μ.dOut j = p.vectors μ + j := by
        simp [Prog.gStage, h.1.trans_le hb, Prog.vectors]
      have key : rank ⟨_, hj⟩ = p.atInit.vecs.length + j := by
        simp only [rank, st, Prog.atInit_vecs, Prog.vectors]
        split <;> omega
      rw [← key]
      exact coord_ok _ hj (by rw [st]; omega) (Or.inr (by simpa [st] using h.2))
        (p.zeroVec_ge (by rw [st]; unfold Prog.vectors; omega))
    · exact Support.unknown_holds
  · split
    · rename_i h
      have hlive : i < p.vecs.length ∧ p.zeroVec i = false := by
        simpa [Prog.atInit, Prog.zeroVec] using h
      have hi := hlive.1.trans_le hva
      have hvi : i < p.vectors μ := Prog.vecs_lt_vectors hlive.1
      simpa only [rank, hlive.1, ite_true] using coord_ok i hi (by omega) (Or.inl hvi) hlive.2
    · exact Support.unknown_holds

/-- The forward matrix and live vector pivots are positive: their inputs have positive support. -/
theorem Prog.pivot_pos (hU : p.unshared = true) (hG : p.atInit.gaussFwd = true)
    (hκ : ∀ q < p.params.length, μ.κ q ≠ 0) :
    ∀ s, s < p.vectors μ + p.forward → p.IsG μ s → p.zeroVec s = false → 0 < (p.denote p.zeroVec μ).pivotStar s := by
  intro s
  induction s using Nat.strong_induction_on with
  | _ s ih =>
  intro hs hactive hz
  have hf := Prog.fresh (μ := μ) hU hs hactive
  have hcls : ∀ t < s, cls (p.denote p.zeroVec μ).mat (p.denote p.zeroVec μ).tr t ≠ cls (p.denote p.zeroVec μ).mat (p.denote p.zeroVec μ).tr s :=
    fun t ht h => hf t ht ((cls_eq_iff _ _).1 h).1
  have hpiv : (p.denote p.zeroVec μ).pivotStar s = √(gramG (p.denote p.zeroVec μ).mat (p.denote p.zeroVec μ).tr (p.denote p.zeroVec μ).σ (p.denote p.zeroVec μ).φ s
      ((p.denote p.zeroVec μ).star s) s s) := cholRec_first _ _ hcls
  rw [hpiv]
  refine Real.sqrt_pos.2 ?_
  unfold gramG
  by_cases hsv : s < p.vectors μ
  · obtain ⟨h1, h2⟩ := Prog.vec_stage hsv hz
    have : ∀ ξ : Fin s → ℝ, inpM (p.denote p.zeroVec μ).σ (p.denote p.zeroVec μ).φ ((p.denote p.zeroVec μ).star s) s s
        (zG (p.denote p.zeroVec μ).mat (p.denote p.zeroVec μ).tr (p.denote p.zeroVec μ).σ (p.denote p.zeroVec μ).φ s ((p.denote p.zeroVec μ).star s) ξ) = 1 := by
      intro ξ
      simp [inpM, h1, h2]
    simp [this]
  · obtain ⟨k, rfl⟩ : ∃ k, s = p.vectors μ + k := ⟨s - p.vectors μ, by omega⟩
    have hk : k < p.forward := by omega
    have hslot : p.gSlot k = true := by simpa using Or.resolve_left hactive hsv
    obtain ⟨hl, hst, -⟩ := Prog.fwd_stage (μ := μ) hU hk hslot
    obtain ⟨hσ, hφ, -⟩ := Prog.denote_gvar hst
    have hpre : p.instrs[k].scale < p.params.length ∧
        (p.atInit.support k (p.instrs[k].input.init p.zeroVec)).positive = true := by
      have h := List.all_eq_true.mp hG ⟨k, by simpa [Prog.atInit] using hl⟩ (List.mem_finRange _)
      simpa [Prog.forwardOk, Prog.atInit, not_le.2 hk, (Prog.gSlot_iff hl).1 hslot] using h
    have hc : μ.κ p.instrs[k].scale ≠ 0 := hκ _ hpre.1
    have hba : ∀ j < k, p.gStage μ.dOut j < p.vectors μ + k := fun j hj => by
      simp [Prog.gStage, Prog.vectors, show j < p.forward by omega]
      omega
    let s := p.vectors μ + k
    let U := fun ξ : Fin s → ℝ => coord ((p.denote p.zeroVec μ).row s ξ)
    let M := coord fun c : Fin s => pg ((p.denote p.zeroVec μ).star s) 4 c c
    have hp := Prog.support_sound hκ hk.le hba
      (Nat.le_add_right_of_le (Nat.le_add_right _ _)) (fun t ht => ih t ht (by omega))
      U (fun ξ c hlt hg => p.denote_own hU (by omega) hg ξ) M 0 (p.instrs[k].input.init p.zeroVec)
    refine lt_of_lt_of_eq (hp.integral_pos hpre.2 hc) (integral_congr_ae (ae_of_all _ fun ξ => ?_))
    dsimp only
    rw [Prog.lower_init (u := U ξ) μ μ.dOut (fun i hi => Prog.row_zero hU hi ξ)]
    simp only [inpM, le_refl, ↓reduceDIte, hσ, hφ]
    rfl

/-- The kink-free expressions read no kink at almost every row of a stage that has all the stages they read, at any row
    map whose vector and forward coordinates are their pivots times their own coordinates. -/
theorem Prog.ae_not_kinked (hU : p.unshared = true) (hG : p.atInit.gaussFwd = true)
    (hκ : ∀ q < p.params.length, μ.κ q ≠ 0)
    {a b : ℕ} (hb : b ≤ p.forward) (hba : ∀ j < b, p.gStage μ.dOut j < a) (hva : p.vecs.length ≤ a)
    (U : (Fin a → ℝ) → ℕ → ℝ)
    (hU' : ∀ ξ c, c < p.vectors μ + p.forward → p.IsG μ c →
      U ξ c = (p.denote p.zeroVec μ).pivotStar c * coord ξ c) {e : Expr}
    (he : e.reluAll (fun x => (p.atInit.support b x).ae) = true) (h0 : e.ZFree p.zeroVec) (M : ℕ → ℝ)
    (r : ℕ) : ∀ᵐ ξ ∂(stdPi a), ¬ (p.lower μ.dOut e).Kinked μ (U ξ) M r := by
  refine Prog.ae_not_kinked_expr μ.dOut U M r (fun x hx hx0 => ?_) e h0 he
  exact (Prog.support_sound hκ hb hba hva (fun t ht => Prog.pivot_pos hU hG hκ t (by omega))
    U (fun ξ c hc => hU' ξ c (by omega)) M r x).nz hx

/-- A backward stage is its instruction's G-var. -/
theorem Prog.bwd_stage (hU : p.unshared = true) (hp : p.plain = true) {a : ℕ} (h1 : p.vectors μ + p.forward + μ.dOut ≤ a)
    (h2 : a < (p.denote p.zeroVec μ).K) :
    ∃ hl : a - p.vectors μ - μ.dOut < p.instrs.length,
      (p.tape p.zeroVec μ.dOut).stages[a]? = some (.gvar p.instrs[a - p.vectors μ - μ.dOut].mat
        p.instrs[a - p.vectors μ - μ.dOut].tr p.instrs[a - p.vectors μ - μ.dOut].scale
        (p.lower μ.dOut p.instrs[a - p.vectors μ - μ.dOut].input)) ∧
      ((p.denote p.zeroVec μ).mat a : ℕ) = p.instrs[a - p.vectors μ - μ.dOut].mat := by
  have hfl := Prog.unshared_forward hU
  have hKl : (p.denote p.zeroVec μ).K = p.vecs.length + μ.dOut + p.instrs.length + μ.dOut := p.tape_length (z := p.zeroVec) μ.dOut hfl
  have hl : a - p.vectors μ - μ.dOut < p.instrs.length := by
    simp only [Prog.vectors] at h1 ⊢
    omega
  have hst := p.stage_gvar (z := p.zeroVec) μ hfl (List.getElem?_eq_getElem hl) (Prog.plain_matrix hp hl)
  have hk : ¬ a - p.vectors μ - μ.dOut < p.forward := by
    unfold Prog.vectors at *
    omega
  rw [show p.gStage μ.dOut (a - p.vectors μ - μ.dOut) = a by
    rw [Prog.gStage, if_neg hk]
    unfold Prog.vectors at *
    omega] at hst
  refine ⟨hl, hst, ?_⟩
  rw [(Prog.denote_gvar hst).2.2]
  exact Nat.mod_eq_of_lt ((Prog.unshared_mat hU _ hl (Prog.plain_matrix hp hl)).trans Prog.matrices_gt)

/-- A readout moment stage. -/
theorem Prog.mom_stage_eq (hF : p.forward ≤ p.instrs.length) {a : ℕ} (h1 : p.vectors μ + p.forward ≤ a)
    (h2 : a < p.vectors μ + p.forward + μ.dOut) :
    (p.tape p.zeroVec μ.dOut).stages[a]? = some (.mom (p.mats.length + p.vectors μ)
      (.mul (.row (p.vecs.length + (a - p.vectors μ - p.forward))) (p.lower μ.dOut p.readout))) := by
  have hy := p.stage_y (z := p.zeroVec) μ (r := a - p.vectors μ - p.forward) (by omega) hF
  rwa [show p.yStage μ.dOut (a - p.vectors μ - p.forward) = a by
    simp only [Prog.yStage, Prog.vectors] at h1 ⊢
    omega] at hy

/-- The only term of an instruction stage is its input, whether matrix or moment. -/
theorem Prog.instr_term {a k : ℕ} (hF : p.forward ≤ p.instrs.length) (hl : k < p.instrs.length)
    (ha : p.gStage μ.dOut k = a) {s : Stage} (hs : (p.tape p.zeroVec μ.dOut).stages[a]? = some s)
    {e : Term} (he : e ∈ s.terms) : e = p.lower μ.dOut p.instrs[k].input := by
  subst a
  rw [p.stage_instr μ hF (List.getElem?_eq_getElem hl)] at hs
  split at hs <;> cases hs <;> simpa [Stage.terms] using he

/-- An init-tape stage's terms read no kink at fixed limit moments and diagonal vector and forward G-var rows. -/
theorem Prog.noKink_stage (hU : p.unshared = true) (hK : p.atInit.kinkFree = true)
    (hκ : ∀ q < p.params.length, μ.κ q ≠ 0)
    (U : ∀ a, (Fin a → ℝ) → ℕ → ℝ)
    (hU' : ∀ a ξ c, c < p.vectors μ + p.forward → p.IsG μ c →
      U a ξ c = (p.denote p.zeroVec μ).pivotStar c * coord ξ c)
    (M : ℕ → ℕ → ℝ) {a : ℕ} (ha : a < (p.denote p.zeroVec μ).K) {s : Stage}
    (hs : (p.tape p.zeroVec μ.dOut).stages[a]? = some s) {e : Term} (he : e ∈ s.terms) :
    ∀ᵐ ξ ∂(stdPi a), ¬ e.Kinked μ (U a ξ) (M a) 0 := by
  obtain ⟨hG, hro, hins, -⟩ := Prog.kinkFree_iff.1 hK
  have hz0 : ∀ ξ i, p.zeroVec i = true → U a ξ i = 0 := fun ξ i hi => by
    have := p.zeroVec_lt hi
    rw [hU' a ξ i (by unfold Prog.vectors; omega) (Or.inl (Prog.vecs_lt_vectors this)),
      Prog.pivotStar_zero hU hi, zero_mul]
  have hfl := Prog.unshared_forward hU
  have hKl : (p.denote p.zeroVec μ).K = p.vecs.length + μ.dOut + p.instrs.length + μ.dOut :=
    p.tape_length (z := p.zeroVec) μ.dOut hfl
  have hv : p.vectors μ = p.vecs.length + μ.dOut := rfl
  by_cases hav : a < p.vectors μ
  · rw [p.stage_vecs (z := p.zeroVec) μ.dOut hav, Prog.vecStage] at hs
    split at hs <;> cases hs <;> simp [Stage.terms] at he
    subst he
    exact ae_of_all _ fun ξ h => by simp [Term.Kinked] at h
  by_cases hm : p.vectors μ + p.forward ≤ a ∧ a < p.vectors μ + p.forward + μ.dOut
  · rw [Prog.mom_stage_eq hfl hm.1 hm.2] at hs
    cases hs
    simp only [Stage.terms, List.mem_singleton] at he
    subst he
    exact ae_of_all _ fun ξ h => h.elim id (Prog.lower_not_kinked_of_vjpFree μ.dOut (Expr.vjpFree_init hro))
  obtain ⟨k, hl, hk⟩ : ∃ k < p.instrs.length, p.gStage μ.dOut k = a := by
    by_cases hf : a < p.vectors μ + p.forward
    · exact ⟨a - p.vectors μ, by omega, by rw [Prog.gStage, if_pos (by omega)]; omega⟩
    · exact ⟨a - p.vectors μ - μ.dOut, by omega, by rw [Prog.gStage, if_neg (by omega)]; omega⟩
  rw [Prog.instr_term hfl hl hk hs he]
  have h1 := hins _ _ (p.atInit_instr (List.getElem?_eq_getElem hl))
  refine (Prog.ae_not_kinked hU hG hκ (b := min k p.forward) (min_le_right _ _) (fun j hj => ?_)
    (by omega) _ (hU' _) h1 (Expr.zfree_init _ _) (M _) 0).mono fun ξ h =>
      Prog.not_kinked_init μ.dOut (hz0 ξ) _ h
  rw [Prog.gStage, if_pos (by omega)]
  unfold Prog.gStage at hk
  split at hk <;> omega

/-- Every checked relu VJP reads a row that is almost surely nonzero at the limit moments. -/
theorem Prog.noKink (hU : p.unshared = true) (hK : p.atInit.kinkFree = true) (hκ : ∀ q < p.params.length, μ.κ q ≠ 0) :
    p.NoKink μ := by
  refine ⟨fun a ha s hs e he => p.noKink_stage hU hK hκ (fun a ξ => coord ((p.denote p.zeroVec μ).row a ξ))
    (fun a ξ c hc hg => p.denote_own hU hc hg ξ) (fun a => coord fun b : Fin a => (p.denote p.zeroVec μ).mstar b) ha hs he,
    fun r hr => ?_⟩
  obtain ⟨hG, -, -, hrows⟩ := Prog.kinkFree_iff.1 hK
  have hfl := Prog.unshared_forward hU
  have hKl : (p.denote p.zeroVec μ).K = p.vecs.length + μ.dOut + p.instrs.length + μ.dOut := p.tape_length (z := p.zeroVec) μ.dOut hfl
  refine (Prog.ae_not_kinked hU hG hκ le_rfl (fun j hj => ?_) (by omega) _ (fun ξ c hc hg => p.denote_own hU hc hg ξ)
    (hrows _ (List.mem_map_of_mem hr)) (Expr.zfree_init _ _)
    (coord fun b : Fin ((p.denote p.zeroVec μ).K + 1) => (p.denote p.zeroVec μ).mstar b) 0).mono fun ξ h =>
      Prog.not_kinked_init μ.dOut (fun i hi => Prog.row_zero hU hi ξ) _ h
  simp [Prog.gStage, hj]
  omega

/-- A stage whose input is zero (a moment's, a zero vector's) has a zero empirical pivot. -/
theorem Tape.empPivot_zero {tp : Tape} {a : ℕ} (hφ : ∀ mm u : Fin a → ℝ, (tp.denote μ).φ a mm u = 0) (n : ℕ)
    (Ws : Idx (tp.mats + 1) n → ℝ) : (tp.denote μ).pivot n a Ws = 0 := by
  refine cholRec_row_zero _ _ a fun t => ?_
  have hx : xin (xM (tp.denote μ).σ (tp.denote μ).φ (tp.denote μ).ψ) (gvarsT (tp.denote μ).mat (tp.denote μ).tr
      (xM (tp.denote μ).σ (tp.denote μ).φ (tp.denote μ).ψ) n a Ws) a = 0 := by
    unfold xin
    simp only [le_refl, ↓reduceDIte]
    funext j
    simp [xM, hφ]
  simp only [empGram_eq_ip, hx, ip_zero_left]

/-- A stage whose input is zero has a null pivot event at every width. -/
theorem Tape.pivot_null {tp : Tape} {a : ℕ} (hφ : ∀ mm u : Fin a → ℝ, (tp.denote μ).φ a mm u = 0)
    {I : (ℕ → ℝ≥0∞) → Prop} {s : ℕ} (hI : RateIdeal I s) :
    I fun n => matsLaw (tp.mats + 1) n {Ws | (tp.denote μ).pivot n a Ws ≠ 0} := by
  have : (fun n => matsLaw (tp.mats + 1) n {Ws | (tp.denote μ).pivot n a Ws ≠ 0}) = fun _ => 0 := by
    funext n
    simp [Tape.empPivot_zero (μ := μ) hφ n]
  rw [this]
  exact hI.zero

/-- **The pivots premise of the master theorem for a compiled program**: every pivot a later use of the same matrix
    divides by is nonzero in the limit, or (a moment's or zero vector's stage) zero at every width. -/
theorem Prog.pivots (hU : p.unshared = true) (hG : p.atInit.gaussFwd = true)
    (hκ : ∀ q < p.params.length, μ.κ q ≠ 0) {I : (ℕ → ℝ≥0∞) → Prop} {s : ℕ} (hI : RateIdeal I s) :
    (p.denote p.zeroVec μ).pivots I (p.denote p.zeroVec μ).K := by
  intro u j huj hjK hu hmat
  have hf := Prog.unshared_forward hU
  have hv : p.vectors μ = p.vecs.length + μ.dOut := rfl
  have hKl : (p.denote p.zeroVec μ).K = p.vecs.length + μ.dOut + p.instrs.length + μ.dOut :=
    p.tape_length (z := p.zeroVec) μ.dOut hf
  by_cases huf : u < p.vectors μ + p.forward
  · by_cases hg : p.IsG μ u
    · cases hz : p.zeroVec u
      · exact Or.inl (Prog.pivot_pos hU hG hκ u huf hg hz).ne'
      · exact Or.inr (Tape.pivot_null (Prog.zero_phi hz) hI)
    · unfold Prog.IsG at hg
      push Not at hg
      have hl : u - p.vectors μ < p.instrs.length := by omega
      have hm : p.instrs[u - p.vectors μ].mom = true := by
        simpa [Prog.gSlot_iff hl] using hg.2
      have hs := p.stage_mom (z := p.zeroVec) μ hf (List.getElem?_eq_getElem hl) hm
      rw [show p.gStage μ.dOut (u - p.vectors μ) = u by rw [Prog.gStage, if_pos (by omega)]; omega] at hs
      exact Or.inr (Tape.pivot_null (Tape.denote_mom hs) hI)
  by_cases hum : u < p.vectors μ + p.forward + μ.dOut
  · exact Or.inr (Tape.pivot_null (Tape.denote_mom (Prog.mom_stage_eq hf (by omega) hum)) hI)
  obtain ⟨k, hk, hkl, rfl⟩ : ∃ k, p.forward ≤ k ∧ k < p.instrs.length ∧ u = p.gStage μ.dOut k := by
    exact ⟨u - p.vectors μ - μ.dOut, by omega, by omega, by rw [Prog.gStage, if_neg (by omega)]; omega⟩
  have he : p.gStage μ.dOut k = p.vectors μ + μ.dOut + k := by simp [Prog.gStage, not_lt.mpr hk, Prog.vectors]
  obtain ⟨l, hl, hll, rfl⟩ : ∃ l, p.forward ≤ l ∧ l < p.instrs.length ∧ j = p.gStage μ.dOut l := by
    exact ⟨j - p.vectors μ - μ.dOut, by omega, by omega, by rw [Prog.gStage, if_neg (by omega)]; omega⟩
  cases hkm : p.instrs[k].mom with
  | true =>
    exact Or.inr (Tape.pivot_null (Tape.denote_mom (p.stage_mom μ hf (List.getElem?_eq_getElem hkl) hkm)) hI)
  | false =>
    exfalso
    have he' : p.gStage μ.dOut l = p.vectors μ + μ.dOut + l := by simp [Prog.gStage, not_lt.mpr hl, Prog.vectors]
    have h' := congrArg Fin.val hmat
    rw [Prog.instr_mat hU hkl, Prog.instr_mat hU hll, hkm, if_neg (by decide)] at h'
    split at h'
    · have := Prog.unshared_mat hU _ hkl hkm
      omega
    · rename_i hnm
      have := Prog.unshared_sep hU hkl hll (by omega) h' hkm (by simpa using hnm)
      omega

end TensorEngine.Core.Netsor
