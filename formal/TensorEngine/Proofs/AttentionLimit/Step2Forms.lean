/- The forms of blocks 0 and 1 of the attention program (any S, d; T = 2 for the named blocks), for an arbitrary
   moment array m: `sdF η dl m t` unfolded for t = 0 (no earlier block) and t = 1 (one earlier block, r = 0). -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.AttentionLimit.Forms

open Finset

noncomputable section

namespace TensorEngine.Programs.AttnNet

section Gen

variable {S d T : ℕ}

lemma sum_fin_zero' {β : Type*} [AddCommMonoid β] (t : Fin (T + 1)) (ht : t.val = 0) (f : Fin t.val → β) :
    ∑ r, f r = 0 :=
  Finset.sum_eq_zero (fun r _ => absurd r.isLt (by omega))

lemma sum_fin_one' {β : Type*} [AddCommMonoid β] (t : Fin (T + 1)) (ht : t.val = 1) (f : Fin t.val → β) :
    ∑ r, f r = f ⟨0, by omega⟩ := by
  rw [Finset.sum_eq_single (⟨0, by omega⟩ : Fin t.val)]
  · intro r _ hr
    exfalso
    apply hr
    ext
    have := r.isLt
    simp only
    omega
  · intro h
    exact absurd (Finset.mem_univ _) h

lemma stp_one' (t t' : Fin (T + 1)) (ht : t.val = 1) (ht' : t'.val = 0) :
    stp t ⟨0, by omega⟩ = t' := Fin.ext ht'.symm

variable (η : ℝ) (dl : Fin S → ℝ → ℝ) (m : Tag S d T → ℝ) (t t' : Fin (T + 1))

section B0
variable (ht : t.val = 0)
include ht

lemma g0_Q (p : Fin S) : (sdF η dl m t).Q p = bs (Tag.fq p) := by
  unfold sdF
  rw [sdF_eqWith]; simp [locOfWith, Training.uniform, filterForm_sgd, qFWith, sum_fin_zero' t ht]
lemma g0_K (p : Fin S) : (sdF η dl m t).K p = bs (Tag.fk p) := by
  unfold sdF
  rw [sdF_eqWith]; simp [locOfWith, Training.uniform, filterForm_sgd, kFWith, sum_fin_zero' t ht]
lemma g0_V (p : Fin S) : (sdF η dl m t).V p = bs (Tag.fv p) := by
  unfold sdF
  rw [sdF_eqWith]; simp [locOfWith, Training.uniform, filterForm_sgd, vvFWith, sum_fin_zero' t ht]
lemma g0_A (p : Fin S) : (sdF η dl m t).A p = ∑ q, pw m t p q • bs (Tag.fv q) := by
  unfold sdF
  rw [sdF_eqWith]; simp [locOfWith, Training.uniform, filterForm_sgd, aFWith, vvFWith, sum_fin_zero' t ht]
lemma g0_Y (p : Fin S) : (sdF η dl m t).Y p = bs (Tag.fo t p) := by
  unfold sdF
  rw [sdF_eqWith]; simp [locOfWith, Training.uniform, filterForm_sgd, yFWith, sum_fin_zero' t ht]
lemma g0_v : (sdF η dl m t).v = bs Tag.rd := by
  unfold sdF
  rw [sdF_eqWith]; simp [locOfWith, Training.uniform, filterForm_sgd, rdFWith, sum_fin_zero' t ht]
lemma g0_gy (p : Fin S) : (sdF η dl m t).gy p = dl p (m (Tag.fm t p)) • bs (Tag.rd : Tag S d T) := by
  unfold sdF
  rw [sdF_eqWith]; simp [locOfWith, Training.uniform, filterForm_sgd, gyFWith, rdFWith, sum_fin_zero' t ht]
lemma g0_gA (p : Fin S) : (sdF η dl m t).gA p = bs (Tag.bo t p) := by
  unfold sdF
  rw [sdF_eqWith]; simp [locOfWith, Training.uniform, filterForm_sgd, gAFWith, sum_fin_zero' t ht]
lemma g0_gV (q : Fin S) : (sdF η dl m t).gV q = ∑ p, pw m t p q • bs (Tag.bo t p) := by
  unfold sdF
  rw [sdF_eqWith]; simp [locOfWith, Training.uniform, filterForm_sgd, gVFWith, gAFWith, sum_fin_zero' t ht]
lemma g0_gQ (p : Fin S) : (sdF η dl m t).gQ p = ∑ q, dSF m t p q • bs (Tag.fk q) := by
  unfold sdF
  rw [sdF_eqWith]; simp [locOfWith, Training.uniform, filterForm_sgd, gQFWith, kFWith, sum_fin_zero' t ht]
lemma g0_gK (q : Fin S) : (sdF η dl m t).gK q = ∑ p, dSF m t p q • bs (Tag.fq p) := by
  unfold sdF
  rw [sdF_eqWith]; simp [locOfWith, Training.uniform, filterForm_sgd, gKFWith, qFWith, sum_fin_zero' t ht]

end B0

section B1
variable (ht : t.val = 1) (ht' : t'.val = 0)
include ht ht'

lemma g1_Q (p : Fin S) :
    (sdF η dl m t).Q p = bs (Tag.fq p) - η • ∑ p', m (Tag.gh p' p) • (sdF η dl m t').gQ p' := by
  unfold sdF
  rw [sdF_eqWith]; simp only [locOfWith, Training.uniform, filterForm_sgd, qFWith, sum_fin_one' t ht, stp_one' t t' ht ht']
lemma g1_K (p : Fin S) :
    (sdF η dl m t).K p = bs (Tag.fk p) - η • ∑ p', m (Tag.gh p' p) • (sdF η dl m t').gK p' := by
  unfold sdF
  rw [sdF_eqWith]; simp only [locOfWith, Training.uniform, filterForm_sgd, kFWith, sum_fin_one' t ht, stp_one' t t' ht ht']
lemma g1_V (p : Fin S) :
    (sdF η dl m t).V p = bs (Tag.fv p) - η • ∑ p', m (Tag.gh p' p) • (sdF η dl m t').gV p' := by
  unfold sdF
  rw [sdF_eqWith]; simp only [locOfWith, Training.uniform, filterForm_sgd, vvFWith, sum_fin_one' t ht, stp_one' t t' ht ht']
lemma g1_A (p : Fin S) : (sdF η dl m t).A p = ∑ q, pw m t p q • (sdF η dl m t).V q := by
  unfold sdF
  rw [sdF_eqWith]; simp only [locOfWith, Training.uniform, filterForm_sgd, aFWith, vvFWith, sum_fin_one' t ht, stp_one' t t' ht ht']
lemma g1_Y (p : Fin S) :
    (sdF η dl m t).Y p
      = bs (Tag.fo t p) - η • ∑ p', m (Tag.aa t t' p' p) • (sdF η dl m t').gy p' := by
  unfold sdF
  rw [sdF_eqWith]; simp only [locOfWith, Training.uniform, filterForm_sgd, yFWith, sum_fin_one' t ht, stp_one' t t' ht ht']
lemma g1_v :
    (sdF η dl m t).v
      = bs (Tag.rd : Tag S d T) - η • ∑ p', dl p' (m (Tag.fm t' p')) • (sdF η dl m t').Y p' := by
  unfold sdF
  rw [sdF_eqWith]; simp only [locOfWith, Training.uniform, filterForm_sgd, rdFWith, sum_fin_one' t ht, stp_one' t t' ht ht']
omit ht ht' in
lemma g1_gy (p : Fin S) : (sdF η dl m t).gy p = dl p (m (Tag.fm t p)) • (sdF η dl m t).v := by
  unfold sdF
  rw [sdF_eqWith]; simp only [locOfWith, Training.uniform, gyFWith]
lemma g1_gA (p : Fin S) :
    (sdF η dl m t).gA p
      = bs (Tag.bo t p) - η • ∑ p', m (Tag.yy t t' p' p) • (sdF η dl m t').A p' := by
  unfold sdF
  rw [sdF_eqWith]; simp only [locOfWith, Training.uniform, filterForm_sgd, gAFWith, sum_fin_one' t ht, stp_one' t t' ht ht']
lemma g1_gV (q : Fin S) : (sdF η dl m t).gV q = ∑ p, pw m t p q • (sdF η dl m t).gA p := by
  unfold sdF
  rw [sdF_eqWith]; simp only [locOfWith, Training.uniform, filterForm_sgd, gVFWith, gAFWith, sum_fin_one' t ht, stp_one' t t' ht ht']
lemma g1_gQ (p : Fin S) : (sdF η dl m t).gQ p = ∑ q, dSF m t p q • (sdF η dl m t).K q := by
  unfold sdF
  rw [sdF_eqWith]; simp only [locOfWith, Training.uniform, filterForm_sgd, gQFWith, kFWith, sum_fin_one' t ht, stp_one' t t' ht ht']
lemma g1_gK (q : Fin S) : (sdF η dl m t).gK q = ∑ p, dSF m t p q • (sdF η dl m t).Q p := by
  unfold sdF
  rw [sdF_eqWith]; simp only [locOfWith, Training.uniform, filterForm_sgd, gKFWith, qFWith, sum_fin_one' t ht, stp_one' t t' ht ht']

end B1

end Gen

variable {S d : ℕ} (η : ℝ) (dl : Fin S → ℝ → ℝ) (m : Tag S d 2 → ℝ)

/-! ### Block 0 -/

lemma sd0_Q (p : Fin S) : (sdF η dl m 0).Q p = bs (Tag.fq p) := g0_Q η dl m 0 rfl p
lemma sd0_K (p : Fin S) : (sdF η dl m 0).K p = bs (Tag.fk p) := g0_K η dl m 0 rfl p
lemma sd0_V (p : Fin S) : (sdF η dl m 0).V p = bs (Tag.fv p) := g0_V η dl m 0 rfl p
lemma sd0_A (p : Fin S) : (sdF η dl m 0).A p = ∑ q, pw m 0 p q • bs (Tag.fv q) := g0_A η dl m 0 rfl p
lemma sd0_Y (p : Fin S) : (sdF η dl m 0).Y p = bs (Tag.fo 0 p) := g0_Y η dl m 0 rfl p
lemma sd0_v : (sdF η dl m 0).v = bs Tag.rd := g0_v η dl m 0 rfl
lemma sd0_gy (p : Fin S) : (sdF η dl m 0).gy p = dl p (m (Tag.fm 0 p)) • bs (Tag.rd : Tag S d 2) :=
  g0_gy η dl m 0 rfl p
lemma sd0_gA (p : Fin S) : (sdF η dl m 0).gA p = bs (Tag.bo 0 p) := g0_gA η dl m 0 rfl p
lemma sd0_gV (q : Fin S) : (sdF η dl m 0).gV q = ∑ p, pw m 0 p q • bs (Tag.bo 0 p) := g0_gV η dl m 0 rfl q
lemma sd0_gQ (p : Fin S) : (sdF η dl m 0).gQ p = ∑ q, dSF m 0 p q • bs (Tag.fk q) := g0_gQ η dl m 0 rfl p
lemma sd0_gK (q : Fin S) : (sdF η dl m 0).gK q = ∑ p, dSF m 0 p q • bs (Tag.fq p) := g0_gK η dl m 0 rfl q

/-! ### Block 1, in terms of block 0 -/

lemma sd1_Q (p : Fin S) :
    (sdF η dl m 1).Q p = bs (Tag.fq p) - η • ∑ p', m (Tag.gh p' p) • (sdF η dl m 0).gQ p' :=
  g1_Q η dl m 1 0 rfl rfl p
lemma sd1_K (p : Fin S) :
    (sdF η dl m 1).K p = bs (Tag.fk p) - η • ∑ p', m (Tag.gh p' p) • (sdF η dl m 0).gK p' :=
  g1_K η dl m 1 0 rfl rfl p
lemma sd1_V (p : Fin S) :
    (sdF η dl m 1).V p = bs (Tag.fv p) - η • ∑ p', m (Tag.gh p' p) • (sdF η dl m 0).gV p' :=
  g1_V η dl m 1 0 rfl rfl p
lemma sd1_A (p : Fin S) : (sdF η dl m 1).A p = ∑ q, pw m 1 p q • (sdF η dl m 1).V q :=
  g1_A η dl m 1 0 rfl rfl p
lemma sd1_Y (p : Fin S) :
    (sdF η dl m 1).Y p
      = bs (Tag.fo 1 p) - η • ∑ p', m (Tag.aa 1 0 p' p) • (sdF η dl m 0).gy p' :=
  g1_Y η dl m 1 0 rfl rfl p
lemma sd1_v :
    (sdF η dl m 1).v = bs (Tag.rd : Tag S d 2) - η • ∑ p', dl p' (m (Tag.fm 0 p')) • (sdF η dl m 0).Y p' :=
  g1_v η dl m 1 0 rfl rfl
lemma sd1_gy (p : Fin S) : (sdF η dl m 1).gy p = dl p (m (Tag.fm 1 p)) • (sdF η dl m 1).v :=
  g1_gy η dl m 1 p
lemma sd1_gA (p : Fin S) :
    (sdF η dl m 1).gA p
      = bs (Tag.bo 1 p) - η • ∑ p', m (Tag.yy 1 0 p' p) • (sdF η dl m 0).A p' :=
  g1_gA η dl m 1 0 rfl rfl p
lemma sd1_gQ (p : Fin S) : (sdF η dl m 1).gQ p = ∑ q, dSF m 1 p q • (sdF η dl m 1).K q :=
  g1_gQ η dl m 1 0 rfl rfl p
lemma sd1_gK (q : Fin S) : (sdF η dl m 1).gK q = ∑ p, dSF m 1 p q • (sdF η dl m 1).Q p :=
  g1_gK η dl m 1 0 rfl rfl q

/-! ### Block 2, in terms of blocks 0 and 1 -/

lemma sum_fin_two_val {M : Type*} [AddCommMonoid M] (f : Fin (2 : Fin (2 + 1)).val → M) :
    ∑ r, f r = f ⟨0, by decide⟩ + f ⟨1, by decide⟩ := Fin.sum_univ_two f

lemma sd2_Q (p : Fin S) :
    (sdF η dl m 2).Q p = bs (Tag.fq p)
      - η • (∑ p', m (Tag.gh p' p) • (sdF η dl m 0).gQ p' + ∑ p', m (Tag.gh p' p) • (sdF η dl m 1).gQ p') := by
  unfold sdF
  rw [sdF_eqWith]
  simp only [locOfWith, Training.uniform, filterForm_sgd, qFWith]
  rw [sum_fin_two_val]
  rfl

lemma sd2_K (p : Fin S) :
    (sdF η dl m 2).K p = bs (Tag.fk p)
      - η • (∑ p', m (Tag.gh p' p) • (sdF η dl m 0).gK p' + ∑ p', m (Tag.gh p' p) • (sdF η dl m 1).gK p') := by
  unfold sdF
  rw [sdF_eqWith]
  simp only [locOfWith, Training.uniform, filterForm_sgd, kFWith]
  rw [sum_fin_two_val]
  rfl

end TensorEngine.Programs.AttnNet

end
