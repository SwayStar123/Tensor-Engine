/- The index instructions' meaning (`Ix.eval`, `Core/Ix.lean`) and its extent theorems: the output domain `Ix.outExts`
   gives, evaluated at a build, is exactly the coordinates `eval` is defined on, and every read is in bounds.

   `window_count` is the counting argument behind conv / pool / unfold / slice / pad extents. Coordinates are
   `List Nat`; a box is the coordinates below the extents. -/
import Mathlib.Data.List.Forall2
import Mathlib.Data.Set.Card
import Mathlib.Tactic.Ring
import TensorEngine.Core.Ix
import TensorEngine.Proofs.Core.Ext

namespace TensorEngine.Core.Ix

open TensorEngine.Core.Ext

/-- The coordinates below the extents. -/
def Box (ext c : List Nat) : Prop := List.Forall₂ (· < ·) c ext

/-- The window extent's value. -/
theorem Window.ext_eval (w : Window) (v : Ext) (ρ : String → Int) :
    (w.ext v).eval ρ =
      Int.fdiv (v.eval ρ + w.lo.eval ρ + w.hi.eval ρ - ((w.dilation * (w.kernel - 1) + 1 : Nat) : Int)) w.stride + 1 := by
  simp only [Window.ext, Ext.sub, Ext.eval]
  rw [Int.neg_mul, Int.one_mul, ← Int.sub_eq_add_neg]

/-- Verifies `Window.ext`: the windows `o` that fit the frame `M = v + lo + hi` (`stride·o + dilation·(kernel-1) + 1 ≤ M`)
    are exactly the `o` below the extent. -/
theorem window_count {w : Window} (hw : w.wf = true) (v : Ext) (ρ : String → Int) (o : Nat) :
    o < ((w.ext v).eval ρ).toNat ↔
      ((w.stride * o + w.dilation * (w.kernel - 1) + 1 : Nat) : Int) ≤ v.eval ρ + w.lo.eval ρ + w.hi.eval ρ := by
  simp only [Window.wf, Bool.and_eq_true, decide_eq_true_eq] at hw
  rw [Window.ext_eval, fdiv_nat]
  have hs : (0 : Int) < w.stride := by exact_mod_cast hw.1.1
  generalize v.eval ρ + w.lo.eval ρ + w.hi.eval ρ = M
  generalize w.dilation * (w.kernel - 1) = D
  rw [Int.lt_toNat, Int.lt_add_one_iff, Int.le_ediv_iff_mul_le hs]
  have : (o : Int) * w.stride = w.stride * o := Int.mul_comm _ _
  push_cast
  omega

theorem window_ext_nonneg {w : Window} (v : Ext) (ρ : String → Int)
    (h : ((w.dilation * (w.kernel - 1) + 1 : Nat) : Int) ≤ v.eval ρ + w.lo.eval ρ + w.hi.eval ρ) (hw : w.wf = true) :
    0 ≤ (w.ext v).eval ρ := by
  simp only [Window.wf, Bool.and_eq_true, decide_eq_true_eq] at hw
  rw [Window.ext_eval, fdiv_nat]
  have hs : (0 : Int) < w.stride := by exact_mod_cast hw.1.1
  have := Int.ediv_nonneg (a := v.eval ρ + w.lo.eval ρ + w.hi.eval ρ - ((w.dilation * (w.kernel - 1) + 1 : Nat) : Int))
    (b := w.stride) (by omega) hs.le
  omega

/-- The number of windows that fit is the extent. -/
theorem window_ncard {w : Window} (hw : w.wf = true) (v : Ext) (ρ : String → Int) :
    {o : Nat | ((w.stride * o + w.dilation * (w.kernel - 1) + 1 : Nat) : Int) ≤
      v.eval ρ + w.lo.eval ρ + w.hi.eval ρ}.ncard = ((w.ext v).eval ρ).toNat := by
  have : {o : Nat | ((w.stride * o + w.dilation * (w.kernel - 1) + 1 : Nat) : Int) ≤
      v.eval ρ + w.lo.eval ρ + w.hi.eval ρ} = ↑(Finset.range ((w.ext v).eval ρ).toNat) := by
    ext o
    simp [window_count hw]
  rw [this, Set.ncard_coe_finset, Finset.card_range]

/-- Every tap of a window that fits lies in the frame `[0, v + lo + hi)`. -/
theorem window_tap_in_frame {w : Window} (hw : w.wf = true) (v : Ext) (ρ : String → Int) {o t : Nat}
    (ho : o < ((w.ext v).eval ρ).toNat) (ht : t < w.kernel) :
    ((w.stride * o + w.dilation * t : Nat) : Int) < v.eval ρ + w.lo.eval ρ + w.hi.eval ρ := by
  have h := (window_count hw v ρ o).1 ho
  have : w.dilation * t ≤ w.dilation * (w.kernel - 1) := Nat.mul_le_mul_left _ (by omega)
  omega

theorem Box.length_eq {e c : List Nat} (h : Box e c) : c.length = e.length := List.Forall₂.length_eq h

theorem Box.append {e₁ e₂ c₁ c₂ : List Nat} (h₁ : Box e₁ c₁) (h₂ : Box e₂ c₂) : Box (e₁ ++ e₂) (c₁ ++ c₂) :=
  List.rel_append h₁ h₂

theorem Box.split {e₁ e₂ c : List Nat} (h : Box (e₁ ++ e₂) c) :
    ∃ c₁ c₂, c = c₁ ++ c₂ ∧ Box e₁ c₁ ∧ Box e₂ c₂ :=
  ⟨c.take e₁.length, c.drop e₁.length, (List.take_append_drop _ _).symm, List.forall₂_take_append c e₁ e₂ h,
    List.forall₂_drop_append c e₁ e₂ h⟩

theorem box_cons {e c : List Nat} {m n : Nat} : Box (m :: e) (n :: c) ↔ n < m ∧ Box e c := by
  simp [Box]

/-! ### radix -/

theorem flatten_lt {e c : List Nat} (h : Box e c) : flatten e c < e.prod := by
  induction h with
  | nil => simp [flatten]
  | @cons n m c e hn _ ih =>
    simp only [flatten, List.prod_cons]
    have := Nat.mul_le_mul_right e.prod (Nat.succ_le_of_lt hn)
    rw [Nat.succ_mul] at this
    omega

theorem unflatten_box {e : List Nat} {n : Nat} (h : n < e.prod) : Box e (unflatten e n) := by
  induction e generalizing n with
  | nil => exact List.Forall₂.nil
  | cons m e ih =>
    have hP : 0 < e.prod := by
      rcases Nat.eq_zero_or_pos e.prod with h0 | h0
      · simp [h0] at h
      · exact h0
    refine List.Forall₂.cons ?_ (ih (Nat.mod_lt _ hP))
    exact (Nat.div_lt_iff_lt_mul hP).2 (by simpa [Nat.mul_comm] using h)

theorem flatten_unflatten {e : List Nat} {n : Nat} (h : n < e.prod) : flatten e (unflatten e n) = n := by
  induction e generalizing n with
  | nil => simp at h; simp [flatten, h]
  | cons m e ih =>
    have hP : 0 < e.prod := by
      rcases Nat.eq_zero_or_pos e.prod with h0 | h0
      · simp [h0] at h
      · exact h0
    simp only [unflatten, flatten, ih (Nat.mod_lt _ hP)]
    exact Nat.div_add_mod' n e.prod

theorem unflatten_flatten {e c : List Nat} (h : Box e c) : unflatten e (flatten e c) = c := by
  induction h with
  | nil => rfl
  | @cons n m c e hn hr ih =>
    have hf := flatten_lt hr
    have hP : 0 < e.prod := by omega
    simp only [flatten, unflatten]
    rw [Nat.mul_comm, Nat.mul_add_div hP, Nat.mul_add_mod, Nat.div_eq_of_lt hf, Nat.mod_eq_of_lt hf, ih]
    simp

/-- A map is a bijection from the box `src` onto the targets satisfying `tgt`. -/
structure Bij (src : List Nat → Prop) (tgt : Nat × List Nat → Prop) (f : List Nat → Option (Nat × List Nat)) : Prop where
  maps : ∀ c, src c → ∃ t, f c = some t ∧ tgt t
  inj : ∀ c c', src c → src c' → f c = f c' → c = c'
  onto : ∀ t, tgt t → ∃ c, src c ∧ f c = some t

/-- Verifies `Ix.radix`: with the equal products `radix` is certified by, the row-major reshape is a bijection of the
    coordinate boxes. -/
theorem radix_bijective (ρ : String → Int) (ids : List Nat) (outs : List Ext) (xs : List Nat)
    (h : (dom ρ outs).prod = xs.prod) :
    Bij (Box (dom ρ outs)) (fun t => t.1 = 0 ∧ Box xs t.2) (Ix.eval ρ ids (.radix outs) [xs]) where
  maps c hc := ⟨_, rfl, rfl, unflatten_box (h ▸ flatten_lt hc)⟩
  inj c c' hc hc' he := by
    simp only [Ix.eval, Option.some.injEq, Prod.mk.injEq, true_and] at he
    have := congrArg (flatten xs) he
    rw [flatten_unflatten (h ▸ flatten_lt hc), flatten_unflatten (h ▸ flatten_lt hc')] at this
    rw [← unflatten_flatten hc, ← unflatten_flatten hc', this]
  onto t ht := by
    obtain ⟨i, x⟩ := t
    obtain ⟨rfl, hx⟩ := ht
    refine ⟨unflatten (dom ρ outs) (flatten xs x), unflatten_box (h ▸ flatten_lt hx), ?_⟩
    simp only [Ix.eval]
    rw [flatten_unflatten (h ▸ flatten_lt hx), unflatten_flatten hx]

/-! ### cat -/

theorem catPick_spec {ns : List Nat} {k i j : Nat} (h : catPick ns k = some (i, j)) :
    i < ns.length ∧ j < ns.getD i 0 ∧ k = (ns.take i).sum + j := by
  induction ns generalizing k i with
  | nil => simp [catPick] at h
  | cons n ns ih =>
    simp only [catPick] at h
    split at h
    · simp only [Option.some.injEq, Prod.mk.injEq] at h
      obtain ⟨rfl, rfl⟩ := h
      simp [*]
    · rename_i hk
      obtain ⟨⟨i', j'⟩, hp, he⟩ := Option.map_eq_some_iff.1 h
      simp only [Prod.mk.injEq] at he
      obtain ⟨rfl, rfl⟩ := he
      obtain ⟨h1, h2, h3⟩ := ih hp
      refine ⟨by simpa using h1, by simpa using h2, ?_⟩
      simp only [List.take_succ_cons, List.sum_cons]
      omega

theorem catPick_of_lt {ns : List Nat} {i j : Nat} (hi : i < ns.length) (hj : j < ns.getD i 0) :
    catPick ns ((ns.take i).sum + j) = some (i, j) := by
  induction ns generalizing i with
  | nil => simp at hi
  | cons n ns ih =>
    cases i with
    | zero => simpa [catPick] using hj
    | succ i =>
      have := ih (i := i) (by simpa using hi) (by simpa using hj)
      rw [List.take_succ_cons, List.sum_cons, Nat.add_assoc]
      simp only [catPick]
      split
      · omega
      · rw [Nat.add_sub_cancel_left, this]
        rfl

theorem take_sum_add_lt {ns : List Nat} {i j : Nat} (hi : i < ns.length) (hj : j < ns.getD i 0) :
    (ns.take i).sum + j < ns.sum := by
  induction ns generalizing i with
  | nil => simp at hi
  | cons n ns ih =>
    cases i with
    | zero => simp at hj ⊢; omega
    | succ i =>
      have := ih (i := i) (by simpa using hi) (by simpa using hj)
      simp only [List.take_succ_cons, List.sum_cons]
      omega

theorem catPick_total {ns : List Nat} {k : Nat} (h : k < ns.sum) : ∃ i j, catPick ns k = some (i, j) := by
  induction ns generalizing k with
  | nil => simp at h
  | cons n ns ih =>
    simp only [catPick]
    split
    · exact ⟨0, k, rfl⟩
    · obtain ⟨i, j, hp⟩ := ih (k := k - n) (by simp at h; omega)
      exact ⟨i + 1, j, by simp [hp]⟩

theorem set_at {n : Nat} {c₁ : List Nat} (h : n = c₁.length) (c₃ : List Nat) (k j : Nat) :
    (c₁ ++ k :: c₃).set n j = c₁ ++ j :: c₃ := by
  subst h
  induction c₁ with
  | nil => rfl
  | cons x c₁ ih => simp [ih]

theorem getD_at {n : Nat} {c₁ : List Nat} (h : n = c₁.length) (c₃ : List Nat) (k : Nat) :
    (c₁ ++ k :: c₃).getD n 0 = k := by
  subst h
  induction c₁ with
  | nil => rfl
  | cons x c₁ ih => simp

theorem eval_cat {ρ : String → Int} {ids e₁ e₃ ns c₁ c₃ : List Nat} (h : e₁.length = c₁.length) (k : Nat) :
    Ix.eval ρ ids (.cat e₁.length) (ns.map fun n => e₁ ++ n :: e₃) (c₁ ++ k :: c₃) =
      (catPick ns k).map fun (i, j) => (i, c₁ ++ j :: c₃) := by
  have hns : (ns.map fun n => e₁ ++ n :: e₃).map (·.getD e₁.length 0) = ns := by
    simp [List.map_map, Function.comp_def]
  simp only [Ix.eval, hns, getD_at h, set_at h]

/-- Verifies `Ix.cat` (the `Ext.sum` extent in `outExts`): the piecewise-offset map is a bijection from `[0, Σ nᵢ)` along
    the axis onto the disjoint union of the operands' boxes. The axis is `e₁.length`, after the shared prefix `e₁`. -/
theorem cat_bijective (ρ : String → Int) (ids : List Nat) (e₁ e₃ ns : List Nat) :
    Bij (Box (e₁ ++ ns.sum :: e₃)) (fun t => t.1 < ns.length ∧ Box (e₁ ++ ns.getD t.1 0 :: e₃) t.2)
      (Ix.eval ρ ids (.cat e₁.length) (ns.map fun n => e₁ ++ n :: e₃)) where
  maps c hc := by
    obtain ⟨c₁, c₂, rfl, h₁, h₂⟩ := hc.split
    obtain ⟨k, c₃, hk, h₃, rfl⟩ := List.forall₂_cons_right_iff.1 h₂
    obtain ⟨i, j, hp⟩ := catPick_total hk
    obtain ⟨hi, hj, -⟩ := catPick_spec hp
    exact ⟨_, by rw [eval_cat h₁.length_eq.symm, hp]; rfl, hi, h₁.append (box_cons.2 ⟨hj, h₃⟩)⟩
  inj c c' hc hc' he := by
    obtain ⟨c₁, c₂, rfl, h₁, h₂⟩ := hc.split
    obtain ⟨k, c₃, hk, h₃, rfl⟩ := List.forall₂_cons_right_iff.1 h₂
    obtain ⟨c₁', c₂', rfl, h₁', h₂'⟩ := hc'.split
    obtain ⟨k', c₃', hk', h₃', rfl⟩ := List.forall₂_cons_right_iff.1 h₂'
    obtain ⟨i, j, hp⟩ := catPick_total hk
    obtain ⟨i', j', hp'⟩ := catPick_total hk'
    rw [eval_cat h₁.length_eq.symm, eval_cat h₁'.length_eq.symm, hp, hp'] at he
    simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at he
    obtain ⟨rfl, he⟩ := he
    obtain ⟨-, -, e1⟩ := catPick_spec hp
    obtain ⟨-, -, e2⟩ := catPick_spec hp'
    obtain ⟨rfl, he'⟩ := List.append_inj he (h₁.length_eq.trans h₁'.length_eq.symm)
    obtain ⟨rfl, rfl⟩ := List.cons.inj he'
    rw [e1, e2]
  onto t ht := by
    obtain ⟨i, x⟩ := t
    obtain ⟨hi, hx⟩ := ht
    obtain ⟨x₁, x₂, rfl, h₁, h₂⟩ := hx.split
    obtain ⟨j, x₃, hj, h₃, rfl⟩ := List.forall₂_cons_right_iff.1 h₂
    refine ⟨x₁ ++ ((ns.take i).sum + j) :: x₃, ?_, ?_⟩
    · exact h₁.append (box_cons.2 ⟨take_sum_add_lt hi hj, h₃⟩)
    · rw [eval_cat h₁.length_eq.symm, catPick_of_lt hi hj]
      rfl

/-! ### aff -/

theorem eval_aff {ρ : String → Int} {ids e₁ e₃ c₁ c₃ : List Nat} (w : Window) (v o t : Nat)
    (h : e₁.length = c₁.length) :
    Ix.eval ρ ids (.aff e₁.length w) [e₁ ++ v :: e₃] (c₁ ++ o :: t :: c₃) =
      if 0 ≤ ((w.stride * o + w.dilation * t : Nat) : Int) - w.lo.eval ρ ∧
          ((w.stride * o + w.dilation * t : Nat) : Int) - w.lo.eval ρ < v then
        some (0, c₁ ++ (((w.stride * o + w.dilation * t : Nat) : Int) - w.lo.eval ρ).toNat :: c₃)
      else none := by
  have h₂ : e₁.length + 1 = (c₁ ++ [o]).length := by simp [h]
  have ht : (c₁ ++ o :: t :: c₃).getD (e₁.length + 1) 0 = t := by
    rw [show c₁ ++ o :: t :: c₃ = (c₁ ++ [o]) ++ t :: c₃ by simp]
    exact getD_at h₂ c₃ t
  have hd : (c₁ ++ o :: t :: c₃).drop (e₁.length + 2) = c₃ := by
    rw [show c₁ ++ o :: t :: c₃ = (c₁ ++ [o, t]) ++ c₃ by simp]
    exact List.drop_left' (by simp [h])
  simp only [Ix.eval, getD_at h, ht, hd, getD_at (rfl : e₁.length = e₁.length), List.take_left' h.symm]
  push_cast
  rfl

/-- Verifies `Ix.aff`: a tap of a window reads the input coordinate `stride·o + dilation·t - lo` and is a fill exactly
    when that is outside `[0, v)`; every coordinate it reads is in bounds. -/
theorem aff_reads {ρ : String → Int} {ids e₁ e₃ c₁ c₃ : List Nat} (w : Window) {v o t : Nat}
    (h₁ : Box e₁ c₁) (h₃ : Box e₃ c₃) :
    (Ix.eval ρ ids (.aff e₁.length w) [e₁ ++ v :: e₃] (c₁ ++ o :: t :: c₃) = none ↔
      ¬ (0 ≤ ((w.stride * o + w.dilation * t : Nat) : Int) - w.lo.eval ρ ∧
        ((w.stride * o + w.dilation * t : Nat) : Int) - w.lo.eval ρ < v)) ∧
    ∀ r, Ix.eval ρ ids (.aff e₁.length w) [e₁ ++ v :: e₃] (c₁ ++ o :: t :: c₃) = some r →
      r.1 = 0 ∧ Box (e₁ ++ v :: e₃) r.2 := by
  rw [eval_aff w v o t h₁.length_eq.symm]
  constructor
  · split <;> simp_all
  · intro r hr
    split at hr
    · rename_i hp
      cases hr
      refine ⟨rfl, h₁.append (box_cons.2 ⟨?_, h₃⟩)⟩
      omega
    · cases hr

/-! ### gat, mod, bc, drop -/

/-- Verifies `Ix.gat`: coordinate `k` reads `ids[k]`, in bounds when every id is below the input extent. -/
theorem gat_reads {ρ : String → Int} {ids e₁ e₃ c₁ c₃ : List Nat} {n v k : Nat} (hids : ∀ i ∈ ids, i < v)
    (hn : ids.length = n) (h₁ : Box e₁ c₁) (h₃ : Box e₃ c₃) (hk : k < n) :
    Ix.eval ρ ids (.gat e₁.length (.lit n)) [e₁ ++ v :: e₃] (c₁ ++ k :: c₃) = some (0, c₁ ++ ids.getD k 0 :: c₃) ∧
      Box (e₁ ++ v :: e₃) (c₁ ++ ids.getD k 0 :: c₃) := by
  refine ⟨by simp only [Ix.eval, getD_at h₁.length_eq.symm, set_at h₁.length_eq.symm], ?_⟩
  refine h₁.append (box_cons.2 ⟨?_, h₃⟩)
  have hk' : k < ids.length := by omega
  apply hids
  simp [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hk']

theorem eval_mod {ρ : String → Int} {ids e₁ e₃ c₁ c₃ : List Nat} (n : Ext) (s : Int) (v k : Nat)
    (h : e₁.length = c₁.length) :
    Ix.eval ρ ids (.mod e₁.length n s) [e₁ ++ v :: e₃] (c₁ ++ k :: c₃) =
      some (0, c₁ ++ ((((k : Nat) : Int) - s) % (v : Int)).toNat :: c₃) := by
  simp only [Ix.eval, getD_at h, set_at h, getD_at (rfl : e₁.length = e₁.length)]

/-- Verifies `Ix.mod` (tile): with a positive input extent, coordinate `c` reads `(c - shift) mod v`, in bounds. -/
theorem mod_reads {ρ : String → Int} {ids e₁ e₃ c₁ c₃ : List Nat} {n : Ext} {s : Int} {v k : Nat} (hv : 0 < v)
    (h₁ : Box e₁ c₁) (h₃ : Box e₃ c₃) :
    ∃ x, Ix.eval ρ ids (.mod e₁.length n s) [e₁ ++ v :: e₃] (c₁ ++ k :: c₃) = some (0, x) ∧ Box (e₁ ++ v :: e₃) x := by
  have hv' : (0 : Int) < v := by exact_mod_cast hv
  refine ⟨_, eval_mod n s v k h₁.length_eq.symm, h₁.append (box_cons.2 ⟨?_, h₃⟩)⟩
  have h0 := Int.emod_nonneg (((k : Nat) : Int) - s) hv'.ne'
  have h1 := Int.emod_lt_of_pos (((k : Nat) : Int) - s) hv'
  omega

theorem mod_inj {s : Int} {v k k' : Nat} (hk : k < v) (hk' : k' < v)
    (h : ((((k : Nat) : Int) - s) % (v : Int)).toNat = ((((k' : Nat) : Int) - s) % (v : Int)).toNat) : k = k' := by
  have hv' : (0 : Int) < v := by omega
  have h0 := Int.emod_nonneg (((k : Nat) : Int) - s) hv'.ne'
  have h0' := Int.emod_nonneg (((k' : Nat) : Int) - s) hv'.ne'
  have he : (((k : Nat) : Int) - s) % (v : Int) = (((k' : Nat) : Int) - s) % (v : Int) := by omega
  have hd := Int.emod_emod_of_dvd
  rw [Int.emod_eq_emod_iff_emod_sub_eq_zero] at he
  have := Int.eq_zero_of_abs_lt_dvd (Int.dvd_of_emod_eq_zero he) (by rw [abs_lt]; constructor <;> omega)
  omega

theorem mod_onto {s : Int} {v y : Nat} (hy : y < v) :
    ∃ k, k < v ∧ ((((k : Nat) : Int) - s) % (v : Int)).toNat = y := by
  have hv' : (0 : Int) < v := by omega
  refine ⟨((y : Int) + s) % (v : Int) |>.toNat, ?_, ?_⟩
  · have h0 := Int.emod_nonneg ((y : Int) + s) hv'.ne'
    have h1 := Int.emod_lt_of_pos ((y : Int) + s) hv'
    omega
  · have h0 := Int.emod_nonneg ((y : Int) + s) hv'.ne'
    have e : ((y : Int) + s) % v - s = y + v * (-((y + s) / v)) := by
      rw [Int.emod_def]
      ring
    rw [Int.toNat_of_nonneg h0, e, Int.add_mul_emod_self_left, Int.emod_eq_of_lt (by omega) (by omega)]
    simp

/-- Verifies `Ix.mod` (roll, `n = v`): the cyclic shift is a bijection of the box. -/
theorem roll_bijective (ρ : String → Int) (ids e₁ e₃ : List Nat) (n : Ext) (s : Int) (v : Nat) :
    Bij (Box (e₁ ++ v :: e₃)) (fun t => t.1 = 0 ∧ Box (e₁ ++ v :: e₃) t.2)
      (Ix.eval ρ ids (.mod e₁.length n s) [e₁ ++ v :: e₃]) where
  maps c hc := by
    obtain ⟨c₁, c₂, rfl, h₁, h₂⟩ := hc.split
    obtain ⟨k, c₃, hk, h₃, rfl⟩ := List.forall₂_cons_right_iff.1 h₂
    obtain ⟨x, hx, hb⟩ := mod_reads (ρ := ρ) (ids := ids) (n := n) (s := s) (k := k) (v := v) (by omega) h₁ h₃
    exact ⟨(0, x), hx, rfl, hb⟩
  inj c c' hc hc' he := by
    obtain ⟨c₁, c₂, rfl, h₁, h₂⟩ := hc.split
    obtain ⟨k, c₃, hk, h₃, rfl⟩ := List.forall₂_cons_right_iff.1 h₂
    obtain ⟨c₁', c₂', rfl, h₁', h₂'⟩ := hc'.split
    obtain ⟨k', c₃', hk', h₃', rfl⟩ := List.forall₂_cons_right_iff.1 h₂'
    rw [eval_mod n s v k h₁.length_eq.symm, eval_mod n s v k' h₁'.length_eq.symm] at he
    simp only [Option.some.injEq, Prod.mk.injEq, true_and] at he
    obtain ⟨rfl, he'⟩ := List.append_inj he (h₁.length_eq.trans h₁'.length_eq.symm)
    obtain ⟨he1, rfl⟩ := List.cons.inj he'
    rw [mod_inj hk hk' he1]
  onto t ht := by
    obtain ⟨i, x⟩ := t
    obtain ⟨rfl, hx⟩ := ht
    obtain ⟨x₁, x₂, rfl, h₁, h₂⟩ := hx.split
    obtain ⟨y, x₃, hy, h₃, rfl⟩ := List.forall₂_cons_right_iff.1 h₂
    obtain ⟨k, hk, hky⟩ := mod_onto (s := s) hy
    refine ⟨x₁ ++ k :: x₃, h₁.append (box_cons.2 ⟨hk, h₃⟩), ?_⟩
    rw [eval_mod n s v k h₁.length_eq.symm, hky]

theorem erase_at {n : Nat} {c₁ : List Nat} (h : n = c₁.length) (c₃ : List Nat) (k : Nat) :
    (c₁ ++ k :: c₃).eraseIdx n = c₁ ++ c₃ := by
  subst h
  induction c₁ with
  | nil => rfl
  | cons x c₁ ih => simp [ih]

theorem insert_at {n : Nat} {c₁ : List Nat} (h : n = c₁.length) (c₃ : List Nat) (k : Nat) :
    (c₁ ++ c₃).insertIdx n k = c₁ ++ k :: c₃ := by
  subst h
  induction c₁ with
  | nil => rfl
  | cons x c₁ ih => simp [ih]

/-- Verifies `Ix.bc`: every coordinate of the broadcast axis reads the input with that axis deleted, whatever the
    extent. -/
theorem bc_reads {ρ : String → Int} {ids e₁ e₃ c₁ c₃ : List Nat} {e : Ext} {k : Nat} (h₁ : Box e₁ c₁)
    (h₃ : Box e₃ c₃) :
    Ix.eval ρ ids (.bc e₁.length e) [e₁ ++ e₃] (c₁ ++ k :: c₃) = some (0, c₁ ++ c₃) ∧ Box (e₁ ++ e₃) (c₁ ++ c₃) :=
  ⟨by simp only [Ix.eval, erase_at h₁.length_eq.symm], h₁.append h₃⟩

/-- Verifies `Ix.drop`: dropping an axis of extent 1 is a bijection of the boxes. -/
theorem drop_bijective (ρ : String → Int) (ids e₁ e₃ : List Nat) :
    Bij (Box (e₁ ++ e₃)) (fun t => t.1 = 0 ∧ Box (e₁ ++ 1 :: e₃) t.2) (Ix.eval ρ ids (.drop e₁.length) [e₁ ++ 1 :: e₃]) where
  maps c hc := by
    obtain ⟨c₁, c₃, rfl, h₁, h₃⟩ := hc.split
    exact ⟨(0, c₁ ++ 0 :: c₃), by simp only [Ix.eval, insert_at h₁.length_eq.symm], rfl, h₁.append (box_cons.2 ⟨Nat.zero_lt_one, h₃⟩)⟩
  inj c c' hc hc' he := by
    obtain ⟨c₁, c₃, rfl, h₁, h₃⟩ := hc.split
    obtain ⟨c₁', c₃', rfl, h₁', h₃'⟩ := hc'.split
    simp only [Ix.eval, insert_at h₁.length_eq.symm, insert_at h₁'.length_eq.symm, Option.some.injEq,
      Prod.mk.injEq, true_and] at he
    obtain ⟨rfl, he'⟩ := List.append_inj he (h₁.length_eq.trans h₁'.length_eq.symm)
    rw [(List.cons.inj he').2]
  onto t ht := by
    obtain ⟨i, x⟩ := t
    obtain ⟨rfl, hx⟩ := ht
    obtain ⟨x₁, x₂, rfl, h₁, h₂⟩ := hx.split
    obtain ⟨y, x₃, hy, h₃, rfl⟩ := List.forall₂_cons_right_iff.1 h₂
    have : y = 0 := by omega
    subst this
    exact ⟨x₁ ++ x₃, h₁.append h₃, by simp only [Ix.eval, insert_at h₁.length_eq.symm]⟩

end TensorEngine.Core.Ix
