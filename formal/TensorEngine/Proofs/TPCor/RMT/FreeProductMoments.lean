import Mathlib.Data.ZMod.Basic
import Mathlib.GroupTheory.Perm.Cycle.Type
import Mathlib.Logic.Equiv.Fin.Rotate
import Mathlib.Logic.Equiv.Option
import Mathlib.Tactic.Abel
import Mathlib.Tactic.LinearCombination
import TensorEngine.Proofs.TPCor.RMT.GaussianWords
import TensorEngine.Proofs.TPCor.RMT.MarchenkoPastur

noncomputable section

namespace TensorEngine.TPCor.RMT

private def betweenEnds (a b t : ℕ) : Prop := min a b < t ∧ t < max a b

/-- The positive occurrence in slot i is paired with the negative occurrence in slot π(i). -/
def NoncrossingPairs {k : ℕ} (π : Equiv.Perm (Fin k)) : Prop :=
  ∀ i j : Fin k, i ≠ j →
    (betweenEnds (2 * i.val + 1) (2 * (π i).val) (2 * j.val + 1) ↔
      betweenEnds (2 * i.val + 1) (2 * (π i).val) (2 * (π j).val))

/-- Boundary labels that descend to the cycles of a permutation. -/
private abbrev CycleLabels {k : ℕ} (p : Equiv.Perm (Fin k)) :=
  {u : Fin k → ZMod 2 // ∀ i, u (p i) = u i}

/-- Each cycle, including each fixed point, carries one independent face label. -/
private lemma card_cycleLabels {k : ℕ} (p : Equiv.Perm (Fin k)) :
    Nat.card (CycleLabels p) = 2 ^ p.partition.parts.card := by
  classical
  let C := p.cycleFactorsFinset ⊕ Function.fixedPoints p
  let face (i : Fin k) : C := if h : p i = i then .inr ⟨i, h⟩ else
    .inl ⟨p.cycleOf i, Equiv.Perm.cycleOf_mem_cycleFactorsFinset_iff.2 (Equiv.Perm.mem_support.2 h)⟩
  have step (i) : face (p i) = face i := by
    by_cases h : p i = i
    · rw [h]
    · simp [face, h, p.injective.ne h]
  have onto : Function.Surjective face := by
    rintro (c | x)
    · obtain ⟨i, hi⟩ := (Equiv.Perm.mem_cycleFactorsFinset_iff.mp c.property).1.nonempty_support
      have hn := Equiv.Perm.mem_support.1 (Equiv.Perm.mem_cycleFactorsFinset_support_le c.property hi)
      have hc := Equiv.Perm.cycle_is_cycleOf hi c.property
      refine ⟨i, ?_⟩
      dsimp only [face]
      rw [dif_neg hn]
      exact congrArg Sum.inl (Subtype.ext hc.symm)
    · exact ⟨x.val, by simp [face, (show p x.val = x.val from x.property)]⟩
  let restrict (g : C → ZMod 2) : CycleLabels p :=
    ⟨fun i => g (face i), fun i => congrArg g (step i)⟩
  have inj : Function.Injective restrict := by
    intro g h e
    funext c
    obtain ⟨i, rfl⟩ := onto c
    exact congrFun (congrArg Subtype.val e) i
  have surj : Function.Surjective restrict := by
    intro u
    have descend {i j} (e : face i = face j) : u.val i = u.val j := by
      by_cases hi : p i = i <;> by_cases hj : p j = j
      · simp only [face, dif_pos hi, dif_pos hj] at e
        have he : i = j := congrArg Subtype.val (Sum.inr_injective e)
        rw [he]
      · simp [face, hi, hj] at e
      · simp [face, hi, hj] at e
      · simp only [face, dif_neg hi, dif_neg hj] at e
        have he : p.cycleOf i = p.cycleOf j := congrArg Subtype.val (Sum.inl_injective e)
        have hs := (Equiv.Perm.sameCycle_iff_cycleOf_eq_of_mem_support
          (Equiv.Perm.mem_support.2 hi) (Equiv.Perm.mem_support.2 hj)).2 he
        obtain ⟨m, hm⟩ := hs.exists_nat_pow_eq
        have iter (s : ℕ) : u.val ((p ^ s) i) = u.val i := by
          induction s with
          | zero => simp
          | succ s ih => simpa only [pow_succ', Equiv.Perm.mul_apply, u.property] using ih
        rw [← hm]
        exact (iter m).symm
    exact ⟨fun c => u.val (onto c).choose, Subtype.ext (funext fun i =>
      descend (onto (face i)).choose_spec)⟩
  have cardC : Fintype.card C = p.partition.parts.card := by
    change Fintype.card (p.cycleFactorsFinset ⊕ Function.fixedPoints p) = _
    rw [Fintype.card_sum, Equiv.Perm.card_fixedPoints, Equiv.Perm.sum_cycleType,
      Equiv.Perm.parts_partition]
    simp [Equiv.Perm.cycleType_def]
  rw [Nat.card_eq_fintype_card, ← Fintype.card_congr (Equiv.ofBijective restrict ⟨inj, surj⟩),
    Fintype.card_fun, ZMod.card, cardC]

/-- Signed contribution of one chord just before the positive endpoint in slot t. -/
private def cutEntry (a b t : ℕ) (x : ZMod 2) : ZMod 2 :=
  (if a < t then x else 0) - (if b ≤ t then x else 0)

/-- Summing the signed jumps integrates edge differences around the polygon. -/
private def faceHeight {k : ℕ} (p : Equiv.Perm (Fin k)) (d : Fin k → ZMod 2) (i : Fin k) :
    ZMod 2 := ∑ j, cutEntry j.val (p j).val i.val (d j)

/-- From one slot to the next the walk crosses one positive and one negative endpoint. -/
private lemma faceHeight_step {n : ℕ} (p : Equiv.Perm (Fin (n + 1))) (d : Fin (n + 1) → ZMod 2)
    (i : Fin (n + 1)) :
    faceHeight p d (finRotate _ i) + d (p.symm (finRotate _ i)) = faceHeight p d i + d i := by
  classical
  have step (j : Fin (n + 1)) :
      cutEntry j.val (p j).val (finRotate _ i).val (d j) + (if p j = finRotate _ i then d j else 0) =
      cutEntry j.val (p j).val i.val (d j) + (if j = i then d j else 0) := by
    by_cases h : i = Fin.last n
    · subst i
      simp only [cutEntry, finRotate_last, Fin.ext_iff, Fin.val_last, Fin.val_zero]
      split_ifs <;> first | omega | abel
    · simp only [cutEntry, Fin.ext_iff, coe_finRotate_of_ne_last h]
      split_ifs <;> first | omega | abel
  have e := Finset.sum_congr (rfl : (Finset.univ : Finset (Fin (n + 1))) = Finset.univ)
    (fun j _ => step j)
  have eqv (j : Fin (n + 1)) : p j = finRotate _ i ↔ j = p.symm (finRotate _ i) :=
    ⟨fun h => p.injective (h.trans (p.apply_symm_apply _).symm), fun h => by rw [h, p.apply_symm_apply]⟩
  simp only [Finset.sum_add_distrib, eqv] at e
  simpa [faceHeight] using e

/-- The initial label and the chord differences recover every label around the boundary. -/
private lemma recover_faceHeight {n : ℕ} (p : Equiv.Perm (Fin (n + 1)))
    (u : CycleLabels p) (v : CycleLabels (p⁻¹ * finRotate _)) (i : Fin (n + 1)) :
    let d := fun j => v.val j - u.val j
    u.val i = u.val 0 - faceHeight p d 0 + faceHeight p d i := by
  let d := fun j => v.val j - u.val j
  change u.val i = u.val 0 - faceHeight p d 0 + faceHeight p d i
  have walk (j : Fin (n + 1)) :
      u.val (finRotate _ j) + d (p.symm (finRotate _ j)) = u.val j + d j := by
    have hu : u.val (finRotate _ j) = u.val (p.symm (finRotate _ j)) := by
      simpa only [Equiv.apply_symm_apply] using u.property (p.symm (finRotate _ j))
    have hv : v.val (p.symm (finRotate _ j)) = v.val j := v.property j
    dsimp [d]
    rw [hu, hv]
    abel
  induction i using Fin.induction with
  | zero => abel
  | succ j ih =>
    have hr : finRotate (n + 1) j.castSucc = j.succ := finRotate_of_lt j.isLt
    have h := walk j.castSucc
    have e := faceHeight_step p d j.castSucc
    rw [hr, ih] at h
    rw [hr] at e
    linear_combination h - e

/-- With noncrossing chords the two inner sides of each glued edge have the same height. -/
private lemma faceHeight_glue {k : ℕ} (p : Equiv.Perm (Fin k)) (h : NoncrossingPairs p)
    (d : Fin k → ZMod 2) (i : Fin k) : faceHeight p d (p i) = faceHeight p d i := by
  unfold faceHeight
  apply Finset.sum_congr rfl
  intro j _
  by_cases e : i = j
  · subst j
    unfold cutEntry
    split_ifs <;> first | omega | abel
  · have ha : j.val ≠ i.val := fun he => e (Fin.ext he).symm
    have hb : (p j).val ≠ (p i).val := fun he => e (p.injective (Fin.ext he)).symm
    have hc := h j i (Ne.symm e)
    unfold betweenEnds at hc
    unfold cutEntry
    split_ifs <;> first | omega | abel

/-- A jump on just one chord detects whether another chord crosses it. -/
private lemma noncrossing_of_faceHeight {k : ℕ} (p : Equiv.Perm (Fin k))
    (h : ∀ (d : Fin k → ZMod 2) i, faceHeight p d (p i) = faceHeight p d i) : NoncrossingPairs p := by
  classical
  intro j i hji
  let d (l : Fin k) : ZMod 2 := if l = j then 1 else 0
  have single (t : Fin k) : faceHeight p d t = cutEntry j.val (p j).val t.val 1 := by
    unfold faceHeight
    calc
      _ = cutEntry j.val (p j).val t.val (d j) := Finset.sum_eq_single j
        (fun l _ hl => by simp [d, hl, cutEntry]) (by simp)
      _ = _ := by simp [d]
  have e := h d i
  rw [single (p i), single i] at e
  have ha : j.val ≠ i.val := fun he => hji (Fin.ext he)
  have hb : (p j).val ≠ (p i).val := fun he => hji (p.injective (Fin.ext he))
  unfold betweenEnds
  unfold cutEntry at e
  split_ifs at e <;> (try norm_num at e) <;> omega

theorem noncrossing_iff_cycle_count {k : ℕ} (hk : 0 < k) (π : Equiv.Perm (Fin k)) :
    NoncrossingPairs π ↔ π.partition.parts.card + (π⁻¹ * finRotate k).partition.parts.card = k + 1 := by
  classical
  obtain ⟨n, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hk.ne'
  let q := π⁻¹ * finRotate (n + 1)
  let F := CycleLabels π × CycleLabels q
  let E := ZMod 2 × (Fin (n + 1) → ZMod 2)
  let data (x : F) : E := (x.1.val 0, fun i => x.2.val i - x.1.val i)
  have read (x : F) (i) : x.1.val i =
      (data x).1 - faceHeight π (data x).2 0 + faceHeight π (data x).2 i :=
    recover_faceHeight π x.1 x.2 i
  have inj : Function.Injective data := by
    intro x y e
    have hu (i) : x.1.val i = y.1.val i := by rw [read x i, read y i, e]
    refine Prod.ext (Subtype.ext (funext hu)) (Subtype.ext (funext fun i => ?_))
    have hd := congrFun (congrArg Prod.snd e) i
    change x.2.val i - x.1.val i = y.2.val i - y.1.val i at hd
    rw [hu] at hd
    simpa only [sub_add_cancel] using congrArg (· + y.1.val i) hd
  have char : NoncrossingPairs π ↔ Function.Surjective data := by
    constructor
    · intro h
      rintro ⟨c, d⟩
      let u (i) := c - faceHeight π d 0 + faceHeight π d i
      have hu (i) : u (π i) = u i :=
        congrArg (fun v => c - faceHeight π d 0 + v) (faceHeight_glue π h d i)
      have hv (i) : u (q i) + d (q i) = u i + d i := by
        have he : u (q i) = u (finRotate _ i) := by
          change u (π.symm (finRotate _ i)) = u (finRotate _ i)
          simpa only [Equiv.apply_symm_apply] using (hu (π.symm (finRotate _ i))).symm
        rw [he]
        change (c - faceHeight π d 0 + faceHeight π d (finRotate _ i)) + d (π.symm (finRotate _ i)) =
          (c - faceHeight π d 0 + faceHeight π d i) + d i
        simpa only [add_assoc] using congrArg (fun z => c - faceHeight π d 0 + z)
          (faceHeight_step π d i)
      refine ⟨(⟨u, hu⟩, ⟨fun i => u i + d i, hv⟩), Prod.ext ?_ ?_⟩
      · change c - faceHeight π d 0 + faceHeight π d 0 = c
        abel
      · funext i
        change u i + d i - u i = d i
        abel
    · intro onto
      apply noncrossing_of_faceHeight
      intro d i
      obtain ⟨x, hx⟩ := onto (0, d)
      have he := x.1.property i
      rw [read x (π i), read x i, hx] at he
      exact add_left_cancel he
  have cardF : Fintype.card F = 2 ^ (π.partition.parts.card + q.partition.parts.card) := by
    change Fintype.card (CycleLabels π × CycleLabels q) = _
    have cp := card_cycleLabels π
    have cq := card_cycleLabels q
    simp only [Nat.card_eq_fintype_card] at cp cq
    rw [Fintype.card_prod, cp, cq, pow_add]
  have cardE : Fintype.card E = 2 ^ ((n + 1) + 1) := by
    simp [E, Fintype.card_prod, Fintype.card_fun, ZMod.card, pow_succ, Nat.mul_comm]
  rw [char]
  constructor
  · intro onto
    apply Nat.pow_right_injective (a := 2) le_rfl
    exact cardF.symm.trans ((Fintype.card_congr (Equiv.ofBijective data ⟨inj, onto⟩)).trans cardE)
  · intro h
    refine ((Fintype.bijective_iff_injective_and_card data).2 ⟨inj, ?_⟩).2
    exact cardF.trans ((congrArg (fun m : ℕ => 2 ^ m) h).trans cardE.symm)

def noncrossingPerms (k : ℕ) : Finset (Equiv.Perm (Fin k)) := by
  classical
  exact Finset.univ.filter NoncrossingPairs

/-- The noncrossing moment formula for one transition, classically the moments of a ⊠ MP(1) ⊠ b [J:46–57]. -/
def freeWishart (a b : ℕ → ℝ) (k : ℕ) : ℝ :=
  if k = 0 then 1 else
    ∑ π : Equiv.Perm (Fin k),
      let p := π.partition.parts
      let q := (π⁻¹ * finRotate k).partition.parts
      if p.card + q.card = k + 1 then (p.map b).prod * (q.map a).prod else 0

/-- A permutation together with its noncrossing endpoint matching. -/
private abbrev Matching (k : ℕ) := {π : Equiv.Perm (Fin k) // NoncrossingPairs π}

/-- The root chord separates an inside interval of size r from an outside interval. -/
private abbrev ChordSlot {n : ℕ} (r : Fin (n + 1)) :=
  Option (Fin r.val ⊕ Fin (n - r.val))

/-- On the positive side the distinguished endpoint is r, and on the negative side it is zero. -/
private def slotIndex {n : ℕ} (r : Fin (n + 1)) (positive : Bool) :
    ChordSlot r → Fin (n + 1)
  | none => if positive then r else 0
  | some (.inl i) => ⟨i.val + (if positive then 0 else 1), by
      have := i.isLt
      have := r.isLt
      cases positive <;> simp <;> omega⟩
  | some (.inr i) => ⟨r.val + 1 + i.val, by
      have := i.isLt
      omega⟩

/-- Both endpoint numberings exhaust the polygon. -/
private def slotEquiv {n : ℕ} (r : Fin (n + 1)) (b : Bool) : ChordSlot r ≃ Fin (n + 1) := by
  apply Equiv.ofBijective (slotIndex r b)
  constructor
  · intro x y h
    have e := congrArg Fin.val h
    rcases x with _ | (i | i) <;> rcases y with _ | (j | j) <;> cases b <;>
      (try simp only [slotIndex, Bool.false_eq_true, ↓reduceIte, Fin.val_zero, add_zero] at e) <;>
      first
      | rfl
      | (exfalso; omega)
      | (congr 2; exact Fin.ext (by omega))
  · intro x
    have hr := r.isLt
    have hx := x.isLt
    by_cases h : r.val < x.val
    · refine ⟨some (.inr ⟨x.val - (r.val + 1), by omega⟩), Fin.ext ?_⟩
      change r.val + 1 + (x.val - (r.val + 1)) = x.val
      omega
    cases b
    · by_cases hz : x.val = 0
      · exact ⟨none, Fin.ext (by simpa [slotIndex] using hz.symm)⟩
      · refine ⟨some (.inl ⟨x.val - 1, by omega⟩), Fin.ext ?_⟩
        change x.val - 1 + 1 = x.val
        omega
    · by_cases he : x.val = r.val
      · exact ⟨none, Fin.ext he.symm⟩
      · exact ⟨some (.inl ⟨x.val, by omega⟩), Fin.ext (Nat.add_zero _)⟩

/-- Reversing the orientations inside the root chord restores the alternating endpoint order. -/
private def joinChords {n : ℕ} (r : Fin (n + 1)) (a : Equiv.Perm (Fin r.val))
    (b : Equiv.Perm (Fin (n - r.val))) : Equiv.Perm (Fin (n + 1)) :=
  (slotEquiv r true).symm.trans
    (((Equiv.sumCongr a.symm b).optionCongr).trans (slotEquiv r false))

/-- Read a glued matching at either interval or at the root. -/
private lemma joinChords_slot {n : ℕ} (r : Fin (n + 1)) (a : Equiv.Perm (Fin r.val))
    (b : Equiv.Perm (Fin (n - r.val))) (x : ChordSlot r) :
    joinChords r a b (slotIndex r true x) =
      slotIndex r false ((Equiv.sumCongr a.symm b).optionCongr x) := by
  change joinChords r a b (slotEquiv r true x) =
    slotEquiv r false ((Equiv.sumCongr a.symm b).optionCongr x)
  simp only [joinChords, Equiv.trans_apply, Equiv.symm_apply_apply]

/-- Inspecting two endpoints suffices even when both belong to the same chord. -/
private lemma pairs_all {n : ℕ} (p : Equiv.Perm (Fin n)) :
    NoncrossingPairs p ↔ ∀ i j : Fin n,
      (betweenEnds (2 * i.val + 1) (2 * (p i).val) (2 * j.val + 1) ↔
       betweenEnds (2 * i.val + 1) (2 * (p i).val) (2 * (p j).val)) := by
  constructor
  · intro h i j
    by_cases e : i = j
    · subst j
      unfold betweenEnds
      omega
    exact h i j e
  · exact fun h i j _ => h i j

/-- Chords in different intervals cannot cross, and each interval retains its own crossings. -/
private lemma joinChords_noncrossing {n : ℕ} (r : Fin (n + 1)) (a : Equiv.Perm (Fin r.val))
    (b : Equiv.Perm (Fin (n - r.val))) :
    NoncrossingPairs (joinChords r a b) ↔ NoncrossingPairs a ∧ NoncrossingPairs b := by
  rw [pairs_all, pairs_all a, pairs_all b]
  constructor
  · intro h
    constructor
    · intro i j
      have e := h (slotIndex r true (some (.inl (a i)))) (slotIndex r true (some (.inl (a j))))
      simp only [joinChords_slot] at e
      simp [Equiv.optionCongr, Equiv.sumCongr, slotIndex, betweenEnds] at e ⊢ <;> omega
    · intro i j
      have e := h (slotIndex r true (some (.inr i))) (slotIndex r true (some (.inr j)))
      simp only [joinChords_slot] at e
      simp [Equiv.optionCongr, Equiv.sumCongr, slotIndex, betweenEnds] at e ⊢ <;> omega
  · rintro ⟨ha, hb⟩ i j
    obtain ⟨x, rfl⟩ := (slotEquiv r true).surjective i
    obtain ⟨y, rfl⟩ := (slotEquiv r true).surjective j
    change betweenEnds (2 * (slotIndex r true x).val + 1) (2 * (joinChords r a b (slotIndex r true x)).val)
      (2 * (slotIndex r true y).val + 1) ↔
      betweenEnds (2 * (slotIndex r true x).val + 1) (2 * (joinChords r a b (slotIndex r true x)).val)
        (2 * (joinChords r a b (slotIndex r true y)).val)
    simp only [joinChords_slot]
    rcases x with _ | (u | v) <;> rcases y with _ | (w | z)
    all_goals try have e := ha (a.symm u) (a.symm w)
    all_goals try have e := hb v z
    all_goals simp [Equiv.optionCongr, Equiv.sumCongr, slotIndex, betweenEnds] at * <;> omega

/-- Cutting at the partner of zero recovers the two permutations uniquely. -/
private lemma exists_joinChords {n : ℕ} (p : Matching (n + 1)) :
    ∃ (r : Fin (n + 1)) (a : Matching r.val) (b : Matching (n - r.val)),
      joinChords r a.val b.val = p.val := by
  let r := p.val.symm 0
  have hr : p.val r = 0 := p.val.apply_symm_apply 0
  have edge (i : Fin (n + 1)) : i.val < r.val ↔ 0 < (p.val i).val ∧ (p.val i).val ≤ r.val := by
    have e := (pairs_all p.val).1 p.property r i
    simp only [betweenEnds, hr, Fin.val_zero, mul_zero] at e
    omega
  let l (i : Fin r.val) := slotIndex r true (some (.inl i))
  let t (i : Fin (n - r.val)) := slotIndex r true (some (.inr i))
  have hl (i : Fin r.val) := (edge (l i)).1 (by simpa [l, slotIndex] using i.isLt)
  have ht (i : Fin (n - r.val)) : r.val < (p.val (t i)).val := by
    have hn : t i ≠ r := by
      intro e
      have := congrArg Fin.val e
      dsimp [t, slotIndex] at this
      omega
    have hp : p.val (t i) ≠ 0 := fun e => hn (p.val.injective (e.trans hr.symm))
    have hz : (p.val (t i)).val ≠ 0 := fun e => hp (Fin.ext e)
    have e := edge (t i)
    have hbound : ¬ (t i).val < r.val := by
      dsimp [t, slotIndex]
      omega
    omega
  let f (i : Fin r.val) : Fin r.val := ⟨(p.val (l i)).val - 1, by
    have := hl i
    omega⟩
  let g (i : Fin (n - r.val)) : Fin (n - r.val) :=
    ⟨(p.val (t i)).val - (r.val + 1), by
      have := ht i
      have := (p.val (t i)).isLt
      omega⟩
  have lf (i : Fin r.val) : slotIndex r false (some (.inl (f i))) = p.val (l i) := by
    apply Fin.ext
    have := hl i
    dsimp [slotIndex, f]
    omega
  have tg (i : Fin (n - r.val)) : slotIndex r false (some (.inr (g i))) = p.val (t i) := by
    apply Fin.ext
    have := ht i
    dsimp [slotIndex, g]
    omega
  have injf : Function.Injective f := by
    intro i j e
    have h := (lf i).symm.trans ((congrArg (fun v => slotIndex r false (some (.inl v))) e).trans (lf j))
    have := congrArg Fin.val (p.val.injective h)
    exact Fin.ext (by simpa [l, slotIndex] using this)
  have injg : Function.Injective g := by
    intro i j e
    have h := (tg i).symm.trans ((congrArg (fun v => slotIndex r false (some (.inr v))) e).trans (tg j))
    have := congrArg Fin.val (p.val.injective h)
    exact Fin.ext (by simpa [t, slotIndex] using this)
  let a := (Equiv.ofBijective f ((Fintype.bijective_iff_injective_and_card f).2 ⟨injf, rfl⟩)).symm
  let b := Equiv.ofBijective g ((Fintype.bijective_iff_injective_and_card g).2 ⟨injg, rfl⟩)
  have he : joinChords r a b = p.val := by
    apply Equiv.ext
    intro i
    obtain ⟨x, rfl⟩ := (slotEquiv r true).surjective i
    change joinChords r a b (slotIndex r true x) = p.val (slotIndex r true x)
    rw [joinChords_slot]
    rcases x with _ | (i | i)
    · exact hr.symm
    · exact lf i
    · exact tg i
  have hnc := (joinChords_noncrossing r a b).1 (by
    rw [he]
    exact p.property)
  exact ⟨r, ⟨a, hnc.1⟩, ⟨b, hnc.2⟩, he⟩

/-- The first chord gives the Catalan convolution, including empty inside or outside intervals. -/
private lemma card_matching_succ (n : ℕ) :
    Nat.card (Matching (n + 1)) = ∑ r : Fin (n + 1),
      Nat.card (Matching r.val) * Nat.card (Matching (n - r.val)) := by
  classical
  let pack (x : Σ r : Fin (n + 1), Matching r.val × Matching (n - r.val)) : Matching (n + 1) :=
    ⟨joinChords x.1 x.2.1.val x.2.2.val,
      (joinChords_noncrossing ..).2 ⟨x.2.1.property, x.2.2.property⟩⟩
  have inj : Function.Injective pack := by
    rintro ⟨r, a, b⟩ ⟨s, c, d⟩ h
    have e := congrArg Subtype.val h
    change joinChords r a.val b.val = joinChords s c.val d.val at e
    have root (u : Fin (n + 1)) (v : Matching u.val) (w : Matching (n - u.val)) :
        joinChords u v.val w.val u = 0 := joinChords_slot u v.val w.val none
    have hz : joinChords s c.val d.val r = 0 := by
      rw [← e]
      exact root r a b
    have hrs := (joinChords s c.val d.val).injective (hz.trans (root s c d).symm)
    subst s
    have hac : a = c := by
      apply Subtype.ext
      suffices he : a.val.symm = c.val.symm from congrArg Equiv.symm he
      apply Equiv.ext
      intro i
      have h := congrArg (fun q : Equiv.Perm (Fin (n + 1)) =>
        (q (slotIndex r true (some (.inl i)))).val) e
      simp only [joinChords_slot] at h
      exact Fin.ext (by simpa [Equiv.optionCongr, Equiv.sumCongr, slotIndex] using h)
    have hbd : b = d := by
      apply Subtype.ext
      apply Equiv.ext
      intro i
      have h := congrArg (fun q : Equiv.Perm (Fin (n + 1)) =>
        (q (slotIndex r true (some (.inr i)))).val) e
      simp only [joinChords_slot] at h
      exact Fin.ext (by simpa [Equiv.optionCongr, Equiv.sumCongr, slotIndex] using h)
    cases hac
    cases hbd
    rfl
  have surj : Function.Surjective pack := by
    intro p
    obtain ⟨r, a, b, he⟩ := exists_joinChords p
    exact ⟨⟨r, a, b⟩, Subtype.ext he⟩
  simpa only [Nat.card_sigma, Nat.card_prod] using
    (Nat.card_congr (Equiv.ofBijective pack ⟨inj, surj⟩)).symm

/-- At unit aspect the Narayana recurrence counts these same rooted matchings. -/
private lemma card_matching_mp (k : ℕ) : (Nat.card (Matching k) : ℝ) = narayanaMoment 1 k := by
  classical
  induction k using Nat.strong_induction_on with
  | h k ih =>
    cases k with
    | zero =>
      let e : Matching 0 ≃ Unit :=
        { toFun := fun _ => ()
          invFun := fun _ => ⟨1, fun i => i.elim0⟩
          left_inv := fun _ => Subtype.ext (Equiv.ext fun i => i.elim0)
          right_inv := fun _ => Subsingleton.elim _ _ }
      rw [Nat.card_congr e, Nat.card_unique]
      simp [narayanaMoment]
    | succ n =>
      rw [card_matching_succ, Nat.cast_sum, narayana_convolution]
      apply Finset.sum_congr rfl
      intro r _
      rw [Nat.cast_mul, ih r.val r.isLt, ih (n - r.val) (by omega)]
      by_cases h : n = r.val
      · simp only [if_pos h, show n - r.val = 0 by omega, show narayanaMoment 1 0 = 1 from rfl]
      · simp [h]

/-- Two unit point masses give the MP(1) moments in the noncrossing formula [J:79–81]. -/
theorem freeWishart_unit_mp (k : ℕ) :
    freeWishart (fun _ => 1) (fun _ => 1) k = moment (marchenkoPastur 1) k := by
  classical
  rw [(marchenkoPastur_density_moments (ρ := 1) zero_lt_one).2 k]
  by_cases hk : k = 0
  · simp [hk, freeWishart, narayanaMoment]
  rw [← card_matching_mp, freeWishart, if_neg hk]
  simp only [Multiset.prod_map_one, one_mul, ← noncrossing_iff_cycle_count (Nat.pos_of_ne_zero hk)]
  simp [Matching, Nat.card_eq_fintype_card, Fintype.card_subtype, Finset.sum_boole]

/-- Iterate the noncrossing moment formula over the squared gates, with one MP(1) factor per transition. -/
def productMoments {s : ℕ} (g : Fin s → ℕ → ℝ) : ℕ → ℝ :=
  (List.ofFn g).foldr freeWishart (fun _ => 1)

def bodyWord (s : ℕ) : List (Letter s s) :=
  ((List.ofFn fun j : Fin s => [Letter.weight j false, Letter.external j]).reverse).flatten

private def adjoint {s : ℕ} : Letter s s → Letter s s
  | .weight j t => .weight j (!t)
  | .external j => .external j

def gramWord (s k : ℕ) : List (Letter s s) :=
  let v := bodyWord s
  (List.replicate k ((v.reverse.map adjoint) ++ v)).flatten

/-- Embed the inner colours above the new colour zero. -/
private def succLetter {s : ℕ} : Letter s s → Letter (s + 1) (s + 1)
  | .weight j t => .weight j.succ t
  | .external j => .external j.succ

/-- The new input transition acts on the right of the inner body. -/
private theorem bodyWord_succ (s : ℕ) :
    bodyWord (s + 1) = (bodyWord s).map succLetter ++ [.weight 0 false, .external 0] := by
  simp [bodyWord, List.ofFn_succ, List.map_ofFn, Function.comp_def, succLetter]

/-- The two outer weights flank exactly one copy of the inner Gram word. -/
private theorem gramWord_succ_succ (s k : ℕ) :
    gramWord (s + 1) (k + 1) = .external 0 :: .weight 0 true ::
      ((gramWord s 1).map succLetter ++ .weight 0 false :: .external 0 :: gramWord (s + 1) k) := by
  have hcomm : adjoint ∘ succLetter (s := s) = succLetter ∘ adjoint := by
    funext x
    cases x <;> rfl
  have hinner : gramWord s 1 = (bodyWord s).reverse.map adjoint ++ bodyWord s := by
    simp [gramWord]
  change (((bodyWord (s + 1)).reverse.map adjoint ++ bodyWord (s + 1)) ++
    gramWord (s + 1) k) = _
  simp [bodyWord_succ, hinner, List.append_assoc, hcomm, adjoint]

/-- Shifting every colour preserves the cuts and their accumulated matrix products. -/
private theorem planar_succLetter {s n : ℕ} (B : Fin (s + 1) → Square n) (t : ℕ)
    (A : Square n) (v : List (Letter s s)) :
    planar B t A (v.map succLetter) = planar (fun i => B i.succ) t A v := by
  induction t generalizing A v with
  | zero => cases v <;> rfl
  | succ t ih =>
    cases v with
    | nil => rfl
    | cons x v =>
      cases x with
      | external i => exact ih (A * B i.succ) v
      | weight w tr =>
        simp only [List.map_cons, succLetter, planar]
        let e : Fin (v.map succLetter).length ≃ Fin v.length := finCongr (by simp)
        refine Fintype.sum_equiv e _ _ ?_
        intro j
        have hj : (v.map succLetter).get j = succLetter (v.get (e j)) := by
          simp [e, List.get_eq_getElem, finCongr]
        rw [hj, ← List.map_take, ← List.map_drop, ih, ih]
        apply congrArg (fun b : Bool => if b then
          planar (fun i => B i.succ) t 1 (v.take j.val) *
            planar (fun i => B i.succ) t A (v.drop (j.val + 1)) else 0)
        cases v.get (e j) with
        | external _ => rfl
        | weight i tag =>
          change decide (w.succ = i.succ ∧ tr ≠ tag) = decide (w = i ∧ tr ≠ tag)
          simp only [Fin.succ_inj]

/-- Sum over marked letters, retaining the two ordered intervals on their sides. -/
private def faceCuts {α : Type*} (v : List α) (f : List α → α → List α → ℝ) : ℝ :=
  ∑ i : Fin v.length, f (v.take i.val) (v.get i) (v.drop (i.val + 1))

/-- A cut of a nonempty word marks its head or lies in its tail. -/
private lemma faceCuts_cons {α : Type*} (x : α) (v : List α) (f : List α → α → List α → ℝ) :
    faceCuts (x :: v) f = f [] x v + faceCuts v (fun l y r => f (x :: l) y r) := by
  unfold faceCuts
  exact Fin.sum_univ_succ (n := v.length)
    (fun i => f ((x :: v).take i.val) ((x :: v).get i) ((x :: v).drop (i.val + 1)))

/-- Cuts of a concatenation retain the untouched interval on the proper side. -/
private lemma faceCuts_append {α : Type*} (u v : List α) (f : List α → α → List α → ℝ) :
    faceCuts (u ++ v) f = faceCuts u (fun l x r => f l x (r ++ v)) +
      faceCuts v (fun l x r => f (u ++ l) x r) := by
  induction u generalizing f with
  | nil => simp [faceCuts]
  | cons x u ih =>
    simp only [List.cons_append, faceCuts_cons, ih]
    ring

/-- Both orders of selecting two increasing positions give the same three intervals. -/
private lemma faceCuts_ordered {α : Type*} (v : List α)
    (f : List α → α → List α → α → List α → ℝ) :
    faceCuts v (fun u y t => faceCuts u (fun l x r => f l x r y t)) =
      faceCuts v (fun l x u => faceCuts u (fun r y t => f l x r y t)) := by
  induction v generalizing f with
  | nil => simp [faceCuts]
  | cons a v ih =>
    simp only [faceCuts_cons]
    have hz (g : List α → α → List α → ℝ) : faceCuts [] g = 0 := by simp [faceCuts]
    rw [hz, zero_add]
    have hadd (g h : List α → α → List α → ℝ) :
        faceCuts v (fun l x r => g l x r + h l x r) = faceCuts v g + faceCuts v h :=
      Finset.sum_add_distrib
    rw [hadd, ih (fun l x r y t => f (a :: l) x r y t)]

/-- Normalize the recursion fuel after passing to a subinterval. -/
private lemma planar_full_fuel {M D n : ℕ} (B : Fin D → Square n) (t : ℕ)
    (v : List (Letter M D)) (h : v.length ≤ t) (A : Square n) :
    planar B t A v = planar B v.length A v := by
  suffices hstep : ∀ m (l : List (Letter M D)) (U : Square n), l.length ≤ m →
      planar B (m + 1) U l = planar B m U l by
    induction t, h using Nat.le_induction with
    | base => rfl
    | succ m hm ih => exact (hstep m v A hm).trans ih
  intro m
  induction m with
  | zero =>
    intro l U hl
    cases l <;> simp_all [planar]
  | succ m ih =>
    intro l U hl
    cases l with
    | nil => rfl
    | cons a l =>
      have hl' : l.length ≤ m := Nat.succ_le_succ_iff.mp hl
      cases a with
      | external j => exact ih l (U * B j) hl'
      | weight j b =>
        simp only [planar]
        apply Finset.sum_congr rfl
        intro i _
        rw [ih (l.take i.val) 1 (by simp <;> omega),
          ih (l.drop (i.val + 1)) U (by simp <;> omega)]

/-- Read a complete interval with its current external product. -/
private abbrev faceEval {M D n : ℕ} (B : Fin D → Square n) (A : Square n)
    (v : List (Letter M D)) := planar B v.length A v

/-- Indicator for the prescribed orientation and colour of a closing letter. -/
private def faceMatch {M D : ℕ} (j : Fin M) (b : Bool) (x : Letter M D) : ℝ :=
  if x = .weight j (!b) then 1 else 0

/-- The first Gaussian fixes the inside and outside intervals of its chord. -/
private lemma faceEval_weight {M D n : ℕ} (B : Fin D → Square n) (A : Square n)
    (j : Fin M) (b : Bool) (v : List (Letter M D)) :
    faceEval B A (.weight j b :: v) =
      faceCuts v (fun l x r => faceMatch j b x * faceEval B 1 l * faceEval B A r) := by
  change planar B (v.length + 1) A (.weight j b :: v) = _
  simp only [planar, faceCuts]
  apply Finset.sum_congr rfl
  intro i _
  rw [planar_full_fuel B v.length (v.take i.val) (by simp) 1,
    planar_full_fuel B v.length (v.drop (i.val + 1)) (by simp) A]
  cases hx : v.get i with
  | external d =>
    change (if false = true then _ else 0) = _
    simp [faceMatch]
  | weight h c =>
    change (if decide (j = h ∧ b ≠ c) = true then _ else _) = _
    by_cases e : j = h
    · subst e
      cases b <;> cases c <;> simp [faceMatch, faceEval]
    · simp [faceMatch, e, Ne.symm e]

/-- Deterministic letters act on the current face before the next cut. -/
private lemma faceEval_external {M D n : ℕ} (B : Fin D → Square n) (A : Square n)
    (j : Fin D) (v : List (Letter M D)) :
    faceEval B A (.external j :: v) = faceEval B (A * B j) v := rfl

/-- Pointwise replacement at a marked position may use its actual prefix and suffix. -/
private lemma faceCuts_congr {α : Type*} (v : List α) (f g : List α → α → List α → ℝ)
    (h : ∀ l x r, v = l ++ x :: r → f l x r = g l x r) : faceCuts v f = faceCuts v g := by
  induction v generalizing f g with
  | nil => simp [faceCuts]
  | cons a v ih =>
    rw [faceCuts_cons, faceCuts_cons, h [] a v rfl]
    apply congrArg (_ + ·)
    apply ih
    intro l x r e
    exact h (a :: l) x r (congrArg (a :: ·) e)

/-- A prefix avoids both orientations of the selected Gaussian colour. -/
private def faceFresh {M D : ℕ} (j : Fin M) (v : List (Letter M D)) : Prop :=
  ∀ b, Letter.weight j b ∉ v

/-- A Gaussian chord can be cut past a prefix which uses other colours. -/
private lemma faceEval_cut {M D n : ℕ} (B : Fin D → Square n) (j : Fin M) (b : Bool)
    (u v : List (Letter M D)) (hu : faceFresh j u) (A : Square n) :
    faceEval B A (u ++ .weight j b :: v) = faceCuts v (fun l x r =>
      faceMatch j b x * faceEval B 1 l * faceEval B A (u ++ r)) := by
  classical
  suffices aux : ∀ m (u v : List (Letter M D)), faceFresh j u → ∀ A : Square n, u.length = m →
      faceEval B A (u ++ .weight j b :: v) = faceCuts v (fun l x r =>
        faceMatch j b x * faceEval B 1 l * faceEval B A (u ++ r)) from
    aux u.length u v hu A rfl
  intro m
  induction m using Nat.strong_induction_on with
  | h m ih =>
    intro u v hu A hm
    cases u with
    | nil => simpa only [List.nil_append] using faceEval_weight B A j b v
    | cons a u =>
      have ht : faceFresh j u := fun c hc => hu c (List.mem_cons_of_mem _ hc)
      have lt : u.length < m := by
        simp only [List.length_cons] at hm
        omega
      cases a with
      | external d =>
        simpa only [List.cons_append, faceEval_external] using
          ih u.length lt u v ht (A * B d) rfl
      | weight w c =>
        have hw : w ≠ j := by
          rintro rfl
          exact hu c List.mem_cons_self
        let z := Letter.weight (D := D) j b
        let f (l : List (Letter M D)) (x : Letter M D) (r s : List (Letter M D))
            (y : Letter M D) (t : List (Letter M D)) :=
          faceMatch j b y * faceEval B 1 s *
            (faceMatch w c x * faceEval B 1 l * faceEval B A (r ++ t))
        let g (s : List (Letter M D)) (y : Letter M D) (l : List (Letter M D))
            (x : Letter M D) (t : List (Letter M D)) :=
          faceMatch j b y * faceEval B 1 s *
            (faceMatch w c x * faceEval B 1 (u ++ l) * faceEval B A t)
        have firstCut :
            faceCuts u (fun l x r => faceMatch w c x * faceEval B 1 l *
              faceEval B A (r ++ z :: v)) =
            faceCuts u (fun l x r => faceCuts v (f l x r)) := by
          apply faceCuts_congr
          intro l x r e
          have hr : faceFresh j r := fun k hk => ht k (by simp [e, hk])
          have len := congrArg List.length e
          simp only [List.length_append, List.length_cons] at len
          rw [show faceEval B A (r ++ z :: v) = _ from
            ih r.length (by omega) r v hr A rfl]
          simp only [faceCuts, f, Finset.mul_sum]
          apply Finset.sum_congr rfl
          intro i _
          ring
        have secondCut :
            faceCuts v (fun s x t => faceMatch w c x *
              faceEval B 1 (u ++ z :: s) * faceEval B A t) =
            faceCuts v (fun s x t => faceCuts s (fun l y r => g l y r x t)) := by
          apply faceCuts_congr
          intro s x t _
          rw [show faceEval B 1 (u ++ z :: s) = _ from ih u.length lt u s ht 1 rfl]
          simp only [faceCuts, g, Finset.mul_sum, Finset.sum_mul]
          apply Finset.sum_congr rfl
          intro i _
          ring
        have commute : faceCuts u (fun l x r => faceCuts v (f l x r)) =
            faceCuts v (fun s y t => faceCuts u (fun l x r => f l x r s y t)) :=
          Finset.sum_comm
        change faceEval B A (.weight w c :: (u ++ z :: v)) = _
        rw [faceEval_weight, faceCuts_append, faceCuts_cons]
        simp only [show faceMatch w c z = 0 by simp [faceMatch, z, Ne.symm hw],
          zero_mul, zero_add, firstCut, secondCut, commute, faceCuts_ordered]
        unfold faceCuts
        rw [← Finset.sum_add_distrib]
        apply Finset.sum_congr rfl
        intro i _
        simp only [List.cons_append, faceEval_weight, faceCuts_append, f, g]
        simp only [faceCuts, mul_add, Finset.mul_sum]

/-- Copy a boundary segment without changing its traversal order. -/
private abbrev faceCopies {α : Type*} (u : List α) (k : ℕ) := (List.replicate k u).flatten

/-- Starting a new copy at either end gives the same periodic boundary. -/
private lemma faceCopies_snoc {α : Type*} (u : List α) (k : ℕ) :
    faceCopies u (k + 1) = faceCopies u k ++ u := by
  simp [faceCopies, List.replicate_succ']

/-- List membership in repeated boundary segments preserves freshness. -/
private lemma faceFresh_copies {M D : ℕ} {j : Fin M} {u : List (Letter M D)} (h : faceFresh j u)
    (k : ℕ) : faceFresh j (faceCopies u k) := by
  intro b
  induction k with
  | zero => simp [faceCopies]
  | succ k ih => simp [faceCopies_snoc, h b, ih]

/-- One alternating Gaussian block starts at its first Gaussian endpoint. -/
private abbrev faceBlock {M D : ℕ} (j : Fin M) (b : Bool) (u v : List (Letter M D)) :=
  .weight j b :: (u ++ .weight j (!b) :: v)

/-- Retain only occurrences of a specified letter in an interval sum. -/
private def faceMarks {α : Type*} [DecidableEq α] (q : α) (v : List α)
    (f : List α → List α → ℝ) : ℝ :=
  faceCuts v (fun l x r => if x = q then f l r else 0)

/-- An interval without the marked letter contributes nothing. -/
private lemma faceMarks_zero {α : Type*} [DecidableEq α] (q : α) (v : List α) (hv : q ∉ v)
    (f : List α → List α → ℝ) : faceMarks q v f = 0 := by
  unfold faceMarks faceCuts
  apply Finset.sum_eq_zero
  intro i _
  have hi : v[i.val] ≠ q := fun e => hv (e ▸ List.getElem_mem _)
  simp [hi]

/-- A prefix with no marked occurrences is carried past every cut. -/
private lemma faceMarks_skip {α : Type*} [DecidableEq α] (q : α) (u v : List α) (hu : q ∉ u)
    (f : List α → List α → ℝ) :
    faceMarks q (u ++ v) f = faceMarks q v (fun l r => f (u ++ l) r) := by
  unfold faceMarks
  rw [faceCuts_append]
  rw [show faceCuts u (fun l x r => if x = q then f l (r ++ v) else 0) = 0 from
    faceMarks_zero q u hu _, zero_add]

/-- Marking the head contributes one term before the remaining positions. -/
private lemma faceMarks_head {α : Type*} [DecidableEq α] (q : α) (v : List α)
    (f : List α → List α → ℝ) :
    faceMarks q (q :: v) f = f [] v + faceMarks q v (fun l r => f (q :: l) r) := by
  simp only [faceMarks, faceCuts_cons, ↓reduceIte]

/-- The closing Gaussian can occur once in each remaining period. -/
private lemma faceMarks_period {M D : ℕ} (j : Fin M) (b : Bool) (u v : List (Letter M D))
    (hu : faceFresh j u) (hv : faceFresh j v) (k : ℕ) (f : List (Letter M D) → List (Letter M D) → ℝ) :
    faceMarks (.weight j (!b)) (u ++ .weight j (!b) :: (v ++ faceCopies (faceBlock j b u v) k)) f =
      ∑ i : Fin (k + 1), f (u ++ faceCopies (faceBlock j (!b) v u) i.val)
        (v ++ faceCopies (faceBlock j b u v) (k - i.val)) := by
  have skip : Letter.weight (D := D) j (!b) ∉ v ++ [.weight j b] := by
    cases b <;> simp [hv true, hv false]
  have empty (g : List (Letter M D) → List (Letter M D) → ℝ) :
      faceMarks (.weight j (!b)) v g = 0 :=
    faceMarks_zero _ v (hv _) g
  induction k generalizing f with
  | zero =>
    rw [faceMarks_skip _ _ _ (hu _) _, faceMarks_head]
    simpa [faceCopies, empty]
  | succ k ih =>
    rw [faceMarks_skip _ _ _ (hu _) _, faceMarks_head, Fin.sum_univ_succ]
    apply congrArg₂ (· + ·)
    · simp [faceCopies]
    · have he : v ++ faceCopies (faceBlock j b u v) (k + 1) =
          (v ++ [.weight j b]) ++ (u ++ .weight j (!b) :: (v ++ faceCopies (faceBlock j b u v) k)) := by
        simp [faceCopies, List.replicate_succ, faceBlock, List.append_assoc]
      rw [he, faceMarks_skip _ _ _ skip, ih]
      apply Finset.sum_congr rfl
      intro i _
      simp [faceCopies, List.replicate_succ, faceBlock, List.append_assoc]

/-- The initial face has accumulated t copies of its boundary segment. -/
private def faceMoment {M D n : ℕ} (B : Fin D → Square n) (j : Fin M) (b : Bool)
    (u v : List (Letter M D)) (k t : ℕ) :=
  faceEval B 1 (faceCopies v t ++ faceCopies (faceBlock j b u v) k)

/-- Cutting the root adds one segment to each of the two exposed faces. -/
private lemma faceMoment_succ {M D n : ℕ} (B : Fin D → Square n) (j : Fin M) (b : Bool)
    (u v : List (Letter M D)) (hu : faceFresh j u) (hv : faceFresh j v) (k t : ℕ) :
    faceMoment B j b u v (k + 1) t =
      ∑ i : Fin (k + 1), faceMoment B j (!b) v u i.val 1 *
        faceMoment B j b u v (k - i.val) (t + 1) := by
  let tail := u ++ .weight j (!b) :: (v ++ faceCopies (faceBlock j b u v) k)
  have expand : faceCopies (faceBlock j b u v) (k + 1) = .weight j b :: tail := by
    simp [faceCopies, List.replicate_succ, faceBlock, tail, List.append_assoc]
  rw [faceMoment, expand, faceEval_cut B j b _ _ (faceFresh_copies hv t)]
  let f (l r : List (Letter M D)) := faceEval B 1 l * faceEval B 1 (faceCopies v t ++ r)
  calc
    _ = faceMarks (.weight j (!b)) tail f := by
      apply faceCuts_congr
      intro l x r _
      by_cases e : x = .weight j (!b) <;> simp [faceMatch, e, f]
    _ = _ := by
      rw [faceMarks_period j b u v hu hv k f]
      apply Finset.sum_congr rfl
      intro i _
      simp only [f, faceMoment, faceCopies_snoc v t, List.append_assoc]
      simp [faceCopies]

/-- Inner slots and gate gaps carry labels, including the open exterior gap. -/
private structure GramFaces (k : ℕ) where
  I : Type
  G : Type
  [finiteI : Fintype I]
  [finiteG : Fintype G]
  inner : Fin k → I
  gate : Fin k → G
  root : G

attribute [instance] GramFaces.finiteI GramFaces.finiteG

/-- The final gate gap returns to the root. -/
private abbrev GramFaces.gap {k : ℕ} (F : GramFaces k) : Fin (k + 1) → F.G :=
  Fin.lastCases F.root F.gate

/-- Glued labels are constant on faces and exhaust the disk's k+1 regions. -/
private structure GramFaces.Valid {k : ℕ} (F : GramFaces k) (p : Equiv.Perm (Fin k)) : Prop where
  inside : ∀ i, F.inner (p i) = F.inner i
  outside : ∀ i, F.gate (p i) = F.gap i.succ
  start : F.gap 0 = F.root
  innerOnto : Function.Surjective F.inner
  gateOnto : ∀ x, x = F.root ∨ ∃ i, F.gate i = x
  count : Fintype.card F.I + Fintype.card F.G = k + 1

/-- Read a function specified in the coordinates on one side of a chord. -/
private def slotRead {n : ℕ} {X : Type*} (r : Fin (n + 1)) (b : Bool) (f : ChordSlot r → X)
    (i : Fin (n + 1)) := f ((slotEquiv r b).symm i)

/-- A glued slot reads back the local label. -/
private lemma slotRead_at {n : ℕ} {X : Type*} (r : Fin (n + 1)) (b : Bool) (f : ChordSlot r → X)
    (x : ChordSlot r) : slotRead r b f (slotIndex r b x) = f x :=
  congrArg f ((slotEquiv r b).symm_apply_apply x)

/-- Inside the first chord the two sorts of faces exchange roles. -/
private def joinFaces {n : ℕ} (r : Fin (n + 1)) (a : GramFaces r.val)
    (b : GramFaces (n - r.val)) : GramFaces (n + 1) where
  I := a.G ⊕ b.I
  G := a.I ⊕ b.G
  inner := slotRead r true fun
    | none => .inl a.root
    | some (.inl i) => .inl (a.gate i)
    | some (.inr i) => .inr (b.inner i)
  gate := slotRead r false fun
    | none => .inr b.root
    | some (.inl i) => .inl (a.inner i)
    | some (.inr i) => .inr (b.gate i)
  root := .inr b.root

/-- Following the boundary of the two subintervals preserves every glued label. -/
private lemma joinFaces_valid {n : ℕ} (r : Fin (n + 1)) {p : Equiv.Perm (Fin r.val)}
    {q : Equiv.Perm (Fin (n - r.val))} {a : GramFaces r.val} {b : GramFaces (n - r.val)}
    (ha : a.Valid p) (hb : b.Valid q) : (joinFaces r a b).Valid (joinChords r p q) := by
  have bound := r.isLt
  let F := joinFaces r a b
  let left (j : Fin (r.val + 1)) : Fin (n + 1) := ⟨j.val, by have := j.isLt; omega⟩
  let right (j : Fin (n - r.val + 1)) : Fin (n + 2) := ⟨r.val + 1 + j.val, by
    have := j.isLt
    omega⟩
  have hl (j : Fin (r.val + 1)) : F.inner (left j) = Sum.inl (a.gap j) := by
    refine Fin.lastCases ?_ (fun i => ?_) j
    · change F.inner (slotIndex r true none) = _
      simp [F, joinFaces, slotRead_at, GramFaces.gap]
    · change F.inner (slotIndex r true (some (.inl i))) = _
      simp [F, joinFaces, slotRead_at, GramFaces.gap]
  have hr (j : Fin (n - r.val + 1)) : F.gap (right j) = Sum.inr (b.gap j) := by
    refine Fin.lastCases ?_ (fun i => ?_) j
    · have e : right (Fin.last _) = Fin.last (n + 1) := Fin.ext (by
        dsimp [right]
        omega)
      simp [e, F, joinFaces, GramFaces.gap]
    · change F.gap (slotIndex r false (some (.inr i))).castSucc = _
      simp [GramFaces.gap, F, joinFaces, slotRead_at]
  have h0 : F.gate (slotIndex r false none) = Sum.inr b.root := by
    simp [F, joinFaces, slotRead_at]
  constructor
  · intro i
    obtain ⟨x, rfl⟩ := (slotEquiv r true).surjective i
    change F.inner (joinChords r p q (slotIndex r true x)) = F.inner (slotIndex r true x)
    rw [joinChords_slot]
    rcases x with _ | (i | i)
    · change F.inner (left 0) = F.inner (slotIndex r true none)
      rw [hl, ha.start]
      simp [F, joinFaces, slotRead_at]
    · change F.inner (left (p.symm i).succ) = F.inner (slotIndex r true (some (.inl i)))
      rw [hl, ← ha.outside]
      simp [F, joinFaces, slotRead_at]
    · change F.inner (slotIndex r true (some (.inr (q i)))) = F.inner (slotIndex r true (some (.inr i)))
      simp [F, joinFaces, slotRead_at, hb.inside]
  · intro i
    obtain ⟨x, rfl⟩ := (slotEquiv r true).surjective i
    change F.gate (joinChords r p q (slotIndex r true x)) = F.gap (slotIndex r true x).succ
    rw [joinChords_slot]
    rcases x with _ | (i | i)
    · change F.gate (slotIndex r false none) = F.gap (right 0)
      rw [h0, hr, hb.start]
    · change F.gate (slotIndex r false (some (.inl (p.symm i)))) =
        F.gap (slotIndex r false (some (.inl i))).castSucc
      have e := ha.inside (p.symm i)
      simp only [Equiv.apply_symm_apply] at e
      simp [GramFaces.gap, F, joinFaces, slotRead_at, e]
    · change F.gate (slotIndex r false (some (.inr (q i)))) = F.gap (right i.succ)
      rw [hr]
      simp [F, joinFaces, slotRead_at, hb.outside]
  · change F.gap (slotIndex r false none).castSucc = _
    simp only [GramFaces.gap, Fin.lastCases_castSucc]
    exact h0
  · rintro (x | x)
    · rcases ha.gateOnto x with e | ⟨i, e⟩
      · exact ⟨slotIndex r true none, by simp [joinFaces, slotRead_at, e]⟩
      · exact ⟨slotIndex r true (some (.inl i)), by simp [joinFaces, slotRead_at, e]⟩
    · obtain ⟨i, e⟩ := hb.innerOnto x
      exact ⟨slotIndex r true (some (.inr i)), by simp [joinFaces, slotRead_at, e]⟩
  · rintro (x | x)
    · obtain ⟨i, e⟩ := ha.innerOnto x
      exact Or.inr ⟨slotIndex r false (some (.inl i)), by simp [joinFaces, slotRead_at, e]⟩
    · rcases hb.gateOnto x with e | ⟨i, e⟩
      · exact Or.inl (congrArg Sum.inr e)
      · exact Or.inr ⟨slotIndex r false (some (.inr i)), by simp [joinFaces, slotRead_at, e]⟩
  · change Fintype.card (a.G ⊕ b.I) + Fintype.card (a.I ⊕ b.G) = _
    rw [Fintype.card_sum, Fintype.card_sum]
    have := ha.count
    have := hb.count
    omega

/-- Count the slots assigned to one face. -/
private def faceDegree {k : ℕ} {X : Type*} (l : Fin k → X) (x : X) : ℕ := by
  classical
  exact ∑ i, if l i = x then 1 else 0

/-- The open face receives the boundary copies accumulated before the first chord. -/
private def GramFaces.weight {k : ℕ} (F : GramFaces k) (u v : ℕ → ℝ) (t : ℕ) : ℝ := by
  classical
  exact (∏ x, u (faceDegree F.inner x)) *
    ∏ x, v (faceDegree F.gate x + if F.root = x then t else 0)

/-- Sum over the distinguished endpoint and the two intervals it separates. -/
private lemma sum_chord_slots {n : ℕ} (r : Fin (n + 1)) (b : Bool) (f : Fin (n + 1) → ℕ) :
    ∑ i, f i = f (slotIndex r b none) + ((∑ i, f (slotIndex r b (some (.inl i)))) +
      ∑ i, f (slotIndex r b (some (.inr i)))) := by
  rw [← (slotEquiv r b).sum_comp f]
  simp only [ChordSlot, Fintype.sum_option, Fintype.sum_sum_type] <;> ac_rfl

/-- The root contributes one incident slot to each exposed face, including an empty interval. -/
private lemma joinFaces_weight {n : ℕ} (r : Fin (n + 1)) (a : GramFaces r.val)
    (b : GramFaces (n - r.val)) (u v : ℕ → ℝ) (t : ℕ) :
    (joinFaces r a b).weight u v t = a.weight v u 1 * b.weight u v (t + 1) := by
  classical
  let F := joinFaces r a b
  have di (x : F.I) : faceDegree F.inner x = match x with
      | Sum.inl z => faceDegree a.gate z + if a.root = z then 1 else 0
      | Sum.inr z => faceDegree b.inner z := by
    unfold faceDegree
    rw [sum_chord_slots r true]
    cases x <;> simp [F, joinFaces, slotRead_at, Nat.add_comm]
  have dg (x : F.G) : faceDegree F.gate x + (if F.root = x then t else 0) = match x with
      | Sum.inl z => faceDegree a.inner z
      | Sum.inr z => faceDegree b.gate z + if b.root = z then t + 1 else 0 := by
    unfold faceDegree
    rw [sum_chord_slots r false]
    rcases x with z | z
    · simp [F, joinFaces, slotRead_at]
    · by_cases e : b.root = z <;> simp [F, joinFaces, slotRead_at, e] <;> omega
  change F.weight u v t = _
  unfold GramFaces.weight
  simp_rw [di, dg]
  change (∏ x : a.G ⊕ b.I, _) * (∏ x : a.I ⊕ b.G, _) = _
  rw [Fintype.prod_sum_type, Fintype.prod_sum_type]
  ac_rfl

/-- Root cutting is bijective since every matching splits and the finite counts agree. -/
private def splitMatching (n : ℕ) :
    (Σ r : Fin (n + 1), Matching r.val × Matching (n - r.val)) ≃ Matching (n + 1) := by
  classical
  let pack (x : Σ r : Fin (n + 1), Matching r.val × Matching (n - r.val)) : Matching (n + 1) :=
    ⟨joinChords x.1 x.2.1.val x.2.2.val, (joinChords_noncrossing ..).2
      ⟨x.2.1.property, x.2.2.property⟩⟩
  apply Equiv.ofBijective pack
  apply (Fintype.bijective_iff_surjective_and_card pack).2
  constructor
  · intro p
    obtain ⟨r, a, b, e⟩ := exists_joinChords p
    exact ⟨⟨r, a, b⟩, Subtype.ext e⟩
  · simpa only [Fintype.card_sigma, Fintype.card_prod, Nat.card_eq_fintype_card] using
      (card_matching_succ n).symm

open scoped Classical in
/-- Every matching has a face labelling whose weight is the corresponding planar summand. -/
private lemma exists_gramFaces (k : ℕ) :
    ∃ L : Matching k → GramFaces k, (∀ p, (L p).Valid p.val) ∧
      ∀ {M D n : ℕ} (B : Fin D → Square n) (j : Fin M) (b : Bool) (u v : List (Letter M D)),
        faceFresh j u → faceFresh j v → ∀ t, faceMoment B j b u v k t =
          ∑ p, (L p).weight (fun m => faceEval B 1 (faceCopies u m))
            (fun m => faceEval B 1 (faceCopies v m)) t := by
  classical
  induction k using Nat.strong_induction_on with
  | h k ih =>
    cases k with
    | zero =>
      let F : GramFaces 0 :=
        { I := Empty, G := Unit, inner := Fin.elim0, gate := Fin.elim0, root := () }
      refine ⟨fun _ => F, ?_, ?_⟩
      · intro p
        refine ⟨fun i => i.elim0, fun i => i.elim0, ?_, fun x => x.elim,
          fun x => Or.inl (Subsingleton.elim ..), ?_⟩
        · exact Subsingleton.elim _ _
        · simp [F]
      · intro M D n B j b u v _ _ t
        letI : Unique (Matching 0) :=
          { default := ⟨1, fun i => i.elim0⟩
            uniq := fun x => Subtype.ext (Equiv.ext fun i => i.elim0) }
        rw [Fintype.sum_unique]
        simp [F, GramFaces.weight, faceDegree, faceMoment, faceCopies]
    | succ n =>
      choose L valid eval using ih
      let E := splitMatching n
      let build (x : Σ r : Fin (n + 1), Matching r.val × Matching (n - r.val)) :=
        joinFaces x.1 (L x.1.val x.1.isLt x.2.1) (L (n - x.1.val) (by omega) x.2.2)
      refine ⟨fun p => build (E.symm p), ?_, ?_⟩
      · intro p
        obtain ⟨⟨r, a, b⟩, rfl⟩ := E.surjective p
        dsimp only
        rw [Equiv.symm_apply_apply]
        exact joinFaces_valid r (valid r.val r.isLt a) (valid (n - r.val) (by omega) b)
      · intro M D w B j tag u v hu hv t
        rw [faceMoment_succ B j tag u v hu hv]
        rw [← E.sum_comp (fun p => (build (E.symm p)).weight
          (fun h => faceEval B 1 (faceCopies u h)) (fun h => faceEval B 1 (faceCopies v h)) t)]
        simp only [Equiv.symm_apply_apply, Fintype.sum_sigma, Fintype.sum_prod_type]
        apply Finset.sum_congr rfl
        intro r _
        rw [eval r.val r.isLt B j (!tag) v u hv hu 1,
          eval (n - r.val) (by omega) B j tag u v hu hv (t + 1), Finset.sum_mul]
        apply Finset.sum_congr rfl
        intro a _
        rw [Finset.mul_sum]
        apply Finset.sum_congr rfl
        intro b _
        exact (joinFaces_weight r _ _ _ _ t).symm

/-- An onto invariant labelling with as many labels as cycles recovers every cycle length. -/
private lemma cycle_face_degrees {k : ℕ} (p : Equiv.Perm (Fin k)) {X : Type} [Fintype X]
    (l : Fin k → X) (step : ∀ i, l (p i) = l i) (onto : Function.Surjective l) :
    Fintype.card X ≤ p.partition.parts.card ∧ (Fintype.card X = p.partition.parts.card →
      ∀ f : ℕ → ℝ, (∏ x, f (faceDegree l x)) = (p.partition.parts.map f).prod) := by
  classical
  let C := p.cycleFactorsFinset ⊕ Function.fixedPoints p
  let vertices : C → Finset (Fin k) := Sum.elim (fun c => c.val.support) (fun x => {x.val})
  have nonempty (c : C) : (vertices c).Nonempty := by
    rcases c with c | x
    · exact (Equiv.Perm.mem_cycleFactorsFinset_iff.mp c.property).1.nonempty_support
    · exact Finset.singleton_nonempty _
  have cover (i : Fin k) : ∃ c, i ∈ vertices c := by
    by_cases h : p i = i
    · exact ⟨.inr ⟨i, h⟩, Finset.mem_singleton_self i⟩
    · refine ⟨.inl ⟨p.cycleOf i, Equiv.Perm.cycleOf_mem_cycleFactorsFinset_iff.2
        (Equiv.Perm.mem_support.2 h)⟩, ?_⟩
      exact (Equiv.Perm.mem_support_cycleOf_iff' h).2 (Equiv.Perm.SameCycle.refl p i)
  let rep (c : C) := (nonempty c).choose
  let label (c : C) := l (rep c)
  have same (c : C) (i : Fin k) (hi : i ∈ vertices c) : l i = label c := by
    have hr : rep c ∈ vertices c := (nonempty c).choose_spec
    rcases c with c | x
    · change i ∈ c.val.support at hi
      change rep (.inl c) ∈ c.val.support at hr
      have he := Equiv.Perm.cycle_is_cycleOf hi c.property
      rw [he] at hr
      have hcy := (Equiv.Perm.mem_support_cycleOf_iff.mp hr).1
      have stable {y z : Fin k} (hyz : p.SameCycle y z) : l y = l z := by
        obtain ⟨m, hm⟩ := hyz.exists_nat_pow_eq
        have iter (a : ℕ) : l ((p ^ a) y) = l y := by
          induction a with
          | zero => simp
          | succ a ih => simpa only [pow_succ', Equiv.Perm.mul_apply, step] using ih
        rw [← hm, iter]
      exact stable hcy
    · exact congrArg l ((Finset.mem_singleton.mp hi).trans (Finset.mem_singleton.mp hr).symm)
  have sur : Function.Surjective label := by
    intro x
    obtain ⟨i, rfl⟩ := onto x
    obtain ⟨c, hc⟩ := cover i
    exact ⟨c, (same c i hc).symm⟩
  have hc : Fintype.card C = p.partition.parts.card := by
    change Fintype.card (p.cycleFactorsFinset ⊕ Function.fixedPoints p) = _
    rw [Fintype.card_sum, Equiv.Perm.card_fixedPoints, Equiv.Perm.sum_cycleType,
      Equiv.Perm.parts_partition]
    simp [Equiv.Perm.cycleType_def]
  refine ⟨(Fintype.card_le_of_surjective label sur).trans_eq hc, ?_⟩
  intro eq f
  let e := Equiv.ofBijective label ((Fintype.bijective_iff_surjective_and_card label).2
    ⟨sur, hc.trans eq.symm⟩)
  have deg (c : C) : faceDegree l (e c) = (vertices c).card := by
    have iff_mem (i : Fin k) : l i = e c ↔ i ∈ vertices c := by
      refine ⟨fun h => ?_, same c i⟩
      obtain ⟨d, hd⟩ := cover i
      have he : e d = e c := (same d i hd).symm.trans h
      rwa [← e.injective he]
    simp [faceDegree, iff_mem]
  rw [← e.prod_comp (fun x => f (faceDegree l x))]
  simp_rw [deg]
  change (∏ c : p.cycleFactorsFinset ⊕ Function.fixedPoints p, f (vertices c).card) = _
  have cycles : (∏ c : p.cycleFactorsFinset, f c.val.support.card) = (p.cycleType.map f).prod := by
    calc
      _ = ∏ c ∈ p.cycleFactorsFinset, f c.support.card :=
        Finset.prod_coe_sort _ (fun c : Equiv.Perm (Fin k) => f c.support.card)
      _ = _ := by
        rw [Equiv.Perm.cycleType_def, Multiset.map_map] <;> rfl
  rw [Fintype.prod_sum_type, Equiv.Perm.parts_partition, Multiset.map_add, Multiset.prod_add,
    Multiset.map_replicate, Multiset.prod_replicate]
  congr 1
  simp only [vertices, Sum.elim_inr, Finset.card_singleton, Finset.prod_const, Finset.card_univ,
    Equiv.Perm.card_fixedPoints, Equiv.Perm.sum_cycleType]

/-- Closing the root identifies the two label sets with the permutation and complement cycles. -/
private lemma gramFaces_closed {m : ℕ} (p : Matching (m + 1)) (F : GramFaces (m + 1))
    (hF : F.Valid p.val) (u v : ℕ → ℝ) : F.weight u v 0 =
      (p.val.partition.parts.map u).prod * ((p.val⁻¹ * finRotate _).partition.parts.map v).prod := by
  classical
  let q := p.val⁻¹ * finRotate (m + 1)
  let g (i : Fin (m + 1)) := F.gate (p.val i)
  have firstGate : F.gate 0 = F.root := by
    have e : (0 : Fin (m + 1)).castSucc = (0 : Fin (m + 2)) := rfl
    simpa only [← e, GramFaces.gap, Fin.lastCases_castSucc] using hF.start
  have after (i : Fin (m + 1)) : F.gate (finRotate _ i) = F.gap i.succ := by
    refine Fin.lastCases ?_ (fun i => ?_) i
    · simpa [GramFaces.gap, finRotate_last] using firstGate
    · have e : finRotate (m + 1) i.castSucc = i.succ := Fin.ext (by
        rw [coe_finRotate_of_ne_last (Fin.castSucc_ne_last i)]
        simp)
      rw [e]
      change F.gate i.succ = F.gap i.succ.castSucc
      simp only [GramFaces.gap, Fin.lastCases_castSucc]
  have step (i : Fin (m + 1)) : g (q i) = g i := by
    change F.gate (p.val (p.val.symm (finRotate _ i))) = F.gate (p.val i)
    rw [Equiv.apply_symm_apply, after, hF.outside]
  have sur : Function.Surjective g := by
    intro x
    rcases hF.gateOnto x with h | ⟨i, h⟩
    · exact ⟨p.val.symm 0, by simpa [g, h] using firstGate⟩
    · exact ⟨p.val.symm i, by simpa [g] using h⟩
  obtain ⟨hi, inner⟩ := cycle_face_degrees p.val F.inner hF.inside hF.innerOnto
  obtain ⟨hg, gate⟩ := cycle_face_degrees q g step sur
  have count : p.val.partition.parts.card + q.partition.parts.card = m + 1 + 1 :=
    (noncrossing_iff_cycle_count (Nat.succ_pos m) p.val).1 p.property
  have total := hF.count
  have dg (x : F.G) : faceDegree g x = faceDegree F.gate x := by
    unfold faceDegree
    exact Equiv.sum_comp p.val (fun i => if F.gate i = x then 1 else 0)
  have e := gate (by omega) v
  simp_rw [dg] at e
  simpa only [GramFaces.weight, ite_self, Nat.add_zero] using
    congrArg₂ (· * ·) (inner (by omega) u) e

/-- A final deterministic letter lies on the exterior face of every cut. -/
private lemma faceEval_terminal {M D n : ℕ} (B : Fin D → Square n) (d : Fin D)
    (A : Square n) (v : List (Letter M D)) :
    faceEval B A (v ++ [.external d]) = faceEval B (B d * A) v := by
  cases v with
  | nil => exact congrArg (· / (n : ℝ)) (Matrix.trace_mul_comm A (B d))
  | cons x v =>
    cases x with
    | external j =>
      simpa only [List.cons_append, faceEval_external, mul_assoc] using
        faceEval_terminal B d (A * B j) v
    | weight j b =>
      simp only [List.cons_append, faceEval_weight, faceCuts_append, faceCuts_cons]
      have hz (g : List (Letter M D) → Letter M D → List (Letter M D) → ℝ) :
          faceCuts [] g = 0 := by simp [faceCuts]
      simp only [faceMatch, reduceCtorEq, if_false, zero_mul, hz, add_zero]
      apply faceCuts_congr
      intro l x r e
      rw [faceEval_terminal B d A r]
termination_by v.length
decreasing_by
  all_goals simp_all only [List.length_cons, List.length_append] <;> omega

/-- Moving the initial gate to the end of the periodic Gram word joins each pair of gates. -/
private lemma faceCopies_shift {α : Type*} (x : α) (v : List α) (k : ℕ) :
    faceCopies (x :: v) k ++ [x] = x :: faceCopies (v ++ [x]) k := by
  induction k with
  | zero => rfl
  | succ k ih =>
    simpa only [faceCopies, List.replicate_succ, List.flatten_cons, List.cons_append,
      List.append_assoc, List.singleton_append, List.nil_append] using
      congrArg (fun z => x :: (v ++ z)) ih

/-- Repeated gate segments give the normalized trace of the even diagonal power. -/
private lemma faceEval_gates {M D n : ℕ} (B : Fin D → Square n) (d : Fin D) (r : ℕ)
    (A : Square n) : faceEval (M := M) B A (faceCopies [.external d, .external d] r) =
      normalizedTrace (A * (B d) ^ (2 * r)) := by
  induction r generalizing A with
  | zero => simp [faceCopies, faceEval, planar]
  | succ r ih =>
    change faceEval B ((A * B d) * B d) (faceCopies [.external d, .external d] r) = _
    rw [ih, show 2 * (r + 1) = 1 + (1 + 2 * r) by omega, pow_add, pow_add, pow_one]
    simp only [mul_assoc]

/-- The faces cut out by one colour contain either only gates or powers of the remaining Gram word. -/
theorem planar_gram_faces (s n k : ℕ) (hn : 0 < n) (hk : 0 < k) (d : Fin (s + 1) → Fin n → ℝ) :
    let a := fun r : ℕ => (∑ i, (d 0 i) ^ (2 * r)) / n
    let b := fun r => planarTrace (gramWord s r) (fun j => Matrix.diagonal (d j.succ))
    planarTrace (gramWord (s + 1) k) (fun j => Matrix.diagonal (d j)) =
      ∑ π ∈ noncrossingPerms k,
        (π.partition.parts.map b).prod * ((π⁻¹ * finRotate k).partition.parts.map a).prod := by
  classical
  dsimp only
  have hgate (r : ℕ) : normalizedTrace ((Matrix.diagonal (d 0)) ^ (2 * r)) =
      (∑ i, (d 0 i) ^ (2 * r)) / n := by
    simp only [normalizedTrace, Matrix.diagonal_pow, Matrix.trace_diagonal, Pi.pow_apply]
  have hinner (r : ℕ) :
      planarTrace (List.replicate r ((gramWord s 1).map succLetter)).flatten
          (fun j => Matrix.diagonal (d j)) =
        planarTrace (gramWord s r) (fun j => Matrix.diagonal (d j.succ)) := by
    have hword : (gramWord s r).map succLetter =
        (List.replicate r ((gramWord s 1).map succLetter)).flatten := by
      simp [gramWord]
    rw [← hword]
    simp only [planarTrace, List.length_map, planar_succLetter]
  cases k with
  | zero => exact (Nat.lt_irrefl 0 hk).elim
  | succ k =>
    let B (j : Fin (s + 1)) := Matrix.diagonal (d j)
    let u := (gramWord s 1).map succLetter
    let D : Letter (s + 1) (s + 1) := .external 0
    let v := [D, D]
    let c : List (Letter (s + 1) (s + 1)) := .weight 0 true :: (u ++ [.weight 0 false, D])
    have hu : faceFresh 0 u := by
      intro tag h
      obtain ⟨x, _, hx⟩ := List.mem_map.mp h
      cases x <;> simp [succLetter] at hx
    have hv : faceFresh 0 v := by intro tag; simp [v, D]
    have word (m : ℕ) : gramWord (s + 1) m = faceCopies (D :: c) m := by
      induction m with
      | zero => rfl
      | succ m ih =>
        rw [gramWord_succ_succ, ih]
        simp [faceCopies, List.replicate_succ, D, c, u, List.append_assoc]
    have rotate : planarTrace (gramWord (s + 1) (k + 1)) B =
        faceMoment B 0 true u v (k + 1) 0 := by
      let rest := c ++ faceCopies (D :: c) k
      have hl : gramWord (s + 1) (k + 1) = D :: rest := by
        rw [word] <;> rfl
      have hr : faceCopies (faceBlock 0 true u v) (k + 1) = rest ++ [D] := by
        have block : faceBlock 0 true u v = c ++ [D] := by
          simp [faceBlock, c, v, List.append_assoc]
        change faceCopies (faceBlock 0 true u v) (k + 1) = (c ++ faceCopies (D :: c) k) ++ [D]
        rw [block, List.append_assoc c, faceCopies_shift]
        simp [faceCopies, List.replicate_succ, List.append_assoc]
      rw [hl]
      change faceEval B (1 * B 0) rest = faceEval B 1 (faceCopies (faceBlock 0 true u v) (k + 1))
      rw [hr, faceEval_terminal B 0, mul_one, one_mul]
    obtain ⟨L, valid, eval⟩ := exists_gramFaces (k + 1)
    let U (r : ℕ) := faceEval B 1 (faceCopies u r)
    let V (r : ℕ) := faceEval B 1 (faceCopies v r)
    have hU (r : ℕ) : U r = planarTrace (gramWord s r) (fun j => Matrix.diagonal (d j.succ)) :=
      hinner r
    have hV (r : ℕ) : V r = (∑ i, (d 0 i) ^ (2 * r)) / n := by
      change faceEval B 1 (faceCopies [.external 0, .external 0] r) = _
      rw [faceEval_gates, one_mul]
      exact hgate r
    rw [rotate, eval B 0 true u v hu hv]
    change (∑ p : Matching (k + 1), (L p).weight U V 0) = _
    simp_rw [fun p => gramFaces_closed p (L p) (valid p) U V]
    rw [show U = _ from funext hU, show V = _ from funext hV]
    symm
    rw [Finset.sum_subtype (noncrossingPerms (k + 1)) (p := NoncrossingPairs)
      (fun π => by simp [noncrossingPerms])]

/-- At positive width the empty boundary carries unit mass. -/
private theorem normalizedTrace_one_of_pos {n : ℕ} (hn : 0 < n) :
    normalizedTrace (1 : Square n) = 1 := by
  rw [normalizedTrace, Matrix.trace_one, Fintype.card_fin]
  exact div_self (Nat.cast_ne_zero.mpr hn.ne')

/-- Contraction of the outermost Gaussian colour separates the two population traces [J:46–57]. -/
theorem planar_gram_peel (s n k : ℕ) (hn : 0 < n) (d : Fin (s + 1) → Fin n → ℝ) :
    planarTrace (gramWord (s + 1) k) (fun j => Matrix.diagonal (d j)) =
      freeWishart (fun r => (∑ i, (d 0 i) ^ (2 * r)) / n)
        (fun r => planarTrace (gramWord s r) (fun j => Matrix.diagonal (d j.succ))) k := by
  classical
  by_cases hk : k = 0
  · subst k
    exact normalizedTrace_one_of_pos hn
  · have hpos := Nat.pos_of_ne_zero hk
    simpa only [noncrossingPerms, Finset.sum_filter, noncrossing_iff_cycle_count hpos,
      freeWishart, if_neg hk] using planar_gram_faces s n k hn hpos d

/-- Exact planar evaluation only uses single-layer gate moments [J:52–57 corrected]. -/
theorem planar_gram_moments (s n k : ℕ) (hn : 0 < n) (d : Fin s → Fin n → ℝ) :
    planarTrace (gramWord s k) (fun j => Matrix.diagonal (d j)) =
      productMoments (fun j r => (∑ i, (d j i) ^ (2 * r)) / n) k := by
  induction s generalizing k with
  | zero =>
    have hword : gramWord 0 k = [] := by simp [gramWord, bodyWord]
    rw [hword]
    exact normalizedTrace_one_of_pos hn
  | succ s ih =>
    rw [planar_gram_peel s n k hn d]
    have htail :
        (fun r => planarTrace (gramWord s r) (fun j => Matrix.diagonal (d j.succ))) =
          productMoments (fun (j : Fin s) r => (∑ i, (d j.succ i) ^ (2 * r)) / n) := by
      funext r
      exact ih r (fun j => d j.succ)
    simpa only [productMoments, List.ofFn_succ, List.foldr_cons] using
      congrArg (fun b => freeWishart (fun r => (∑ i, (d 0 i) ^ (2 * r)) / n) b k) htail

end TensorEngine.TPCor.RMT
