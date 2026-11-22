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

/-- Moments of a ⊠ MP(1) ⊠ b via noncrossing permutations and their Kreweras complements [J:46–57]. -/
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

/-- With both population laws δ₁, the free-product factor is exactly the MP(1) law of [J:79–81]. -/
theorem freeWishart_unit_mp (k : ℕ) :
    freeWishart (fun _ => 1) (fun _ => 1) k = moment (marchenkoPastur 1) k := by
  classical
  rw [(marchenkoPastur_density_moments (ρ := 1) zero_lt_one).2 k]
  by_cases hk : k = 0
  · simp [hk, freeWishart, narayanaMoment]
  rw [← card_matching_mp, freeWishart, if_neg hk]
  simp only [Multiset.prod_map_one, one_mul, ← noncrossing_iff_cycle_count (Nat.pos_of_ne_zero hk)]
  simp [Matching, Nat.card_eq_fintype_card, Fintype.card_subtype, Finset.sum_boole]

/-- Each hidden transition contributes its squared gate law and one unit-aspect MP factor. -/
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

/-- The faces cut out by one colour contain either only gates or powers of the remaining Gram word. -/
theorem planar_gram_faces (s n k : ℕ) (hn : 0 < n) (hk : 0 < k) (d : Fin (s + 1) → Fin n → ℝ) :
    let a := fun r : ℕ => (∑ i, (d 0 i) ^ (2 * r)) / n
    let b := fun r => planarTrace (gramWord s r) (fun j => Matrix.diagonal (d j.succ))
    planarTrace (gramWord (s + 1) k) (fun j => Matrix.diagonal (d j)) =
      ∑ π ∈ noncrossingPerms k,
        (π.partition.parts.map b).prod * ((π⁻¹ * finRotate k).partition.parts.map a).prod := by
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
  simp_rw [← hgate, ← hinner]
  cases k with
  | zero => exact (Nat.lt_irrefl 0 hk).elim
  | succ k =>
    rw [gramWord_succ_succ]
    conv_lhs => simp only [planarTrace, List.length_cons, planar, one_mul]
    sorry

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
