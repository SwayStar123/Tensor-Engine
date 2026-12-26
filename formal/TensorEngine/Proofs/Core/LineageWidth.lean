/- Soundness of the width-generic lineage check (`Core/LineageWidth.lean`). `all_widths`: a template passing `test`
   gives the row check of its instance at every block count `n > 0`, fan-in and layout (`par_inst`: the lifted mask's
   parity at block `j` is the template's under `s` at `j = i`, under no mask elsewhere). `graph_value`: the instance's
   summands are the template graph's cells at actual `Ops.linear` projections. `physical_check`: the same in any key
   space the bank is injected into, with pool-free coefficient terms over other keys (shared inputs), given the cells'
   syntax (`hb`). Instance: packed projection with rotate-half on both sides (`two_ok`; `gaussian_score`: the score's
   second moment is the sum of its fixed blocks' at standard Gaussian init, through `Ops.ropeFreq` and `Ops.contract`).
   Layouts: packed, per-slot and global permutations, positive-stride slices. -/
import Mathlib.Data.Nat.Pairing
import Mathlib.Logic.Equiv.Fin.Basic
import Mathlib.Tactic.NormNum
import TensorEngine.Core.LineageWidth
import TensorEngine.Proofs.Core.Lineage
import TensorEngine.Proofs.AttnCond.Rope

noncomputable section

namespace TensorEngine.Core.Lineage.Width

open TensorEngine.Core.Interval (Parity)
open MeasureTheory ProbabilityTheory TensorEngine.Programs Finset

variable {b n M d : ℕ}

def packed (b n : ℕ) : Layout b n (b * n) where
  row := finProdFinEquiv
  inj := fun h => finProdFinEquiv.injective h

theorem packed_index (p : Fin b) (i : Fin n) :
    ((packed b n).row (p, i)).val = p.val * n + i.val := by
  simp [packed, finProdFinEquiv_apply_val, Nat.add_comm, Nat.mul_comm]

def rearrange (L : Layout b n M) (π : Fin b → Equiv.Perm (Fin n))
    (ρ : Equiv.Perm (Fin M)) : Layout b n M where
  row x := ρ (L.row (x.1, π x.1 x.2))
  inj := by
    rintro ⟨p, i⟩ ⟨q, j⟩ h
    have he : (p, π p i) = (q, π q j) := L.inj (ρ.injective h)
    have hp : p = q := congrArg Prod.fst he
    subst q
    have hij : i = j := (π p).injective (congrArg Prod.snd he)
    rw [hij]

def embedRows {R : ℕ} (L : Layout b n M) (f : Fin M ↪ Fin R) :
    Layout b n R where
  row x := f (L.row x)
  inj := fun h => L.inj (f.injective h)

def sliceRows {R : ℕ} (L : Layout b n M) (off step : ℕ)
    (hs : 0 < step) (hb : off + step * (M - 1) < R) : Layout b n R :=
  embedRows L
    ⟨fun k => ⟨off + step * k.val, by
      have hk : k.val ≤ M - 1 := by omega
      exact lt_of_le_of_lt (Nat.add_le_add_left (Nat.mul_le_mul_left step hk) off) hb⟩,
     by
      intro x y h
      have he : step * x.val = step * y.val := Nat.add_left_cancel (congrArg Fin.val h)
      apply Fin.ext
      rcases lt_trichotomy x.val y.val with hl | heq | hg
      · exact False.elim ((Nat.mul_lt_mul_of_pos_left hl hs).ne he)
      · exact heq
      · exact False.elim ((Nat.mul_lt_mul_of_pos_left hg hs).ne he.symm)⟩

variable {L : Layout b n M} {c : Codes n d} {t : Form b} {s : List (Fin b)}
variable {src : Source} {data : Bool} {cap : ℕ}

lemma mask_iff (i j : Fin n) (p : Fin b) (k : Fin (d + 1)) :
    (L.row (p, j), k) ∈ liftMask L d s i ↔ i = j ∧ p ∈ s := by
  simp only [liftMask, List.mem_flatMap, List.mem_map]
  constructor
  · rintro ⟨q, hq, l, _, he⟩
    have h : (q, i) = (p, j) := L.inj (congrArg Prod.fst he)
    have hqp : q = p := congrArg Prod.fst h
    exact ⟨congrArg Prod.snd h, hqp ▸ hq⟩
  · rintro ⟨rfl, hp⟩
    exact ⟨p, hp, k, List.mem_finRange _, rfl⟩

lemma total_par {A : Type} [DecidableEq A] (m : ℕ) (a : List A)
    (f : Fin (d + 1) → Term A) (P : Parity) (hp : P = .even ∨ P = .odd)
    (hf : ∀ j, (f j).par m a = P) : (total d f).par m a = P := by
  induction d with
  | zero => exact hf 0
  | succ d ih =>
    rw [total, Term.par, hf, ih (fun j => f j.succ) (fun j => hf j.succ)]
    rcases hp with rfl | rfl <;> rfl

lemma fan_iff (hn : 0 < n) (a f : ℕ) :
    (0 < a * n ∧ a * n ≤ f * n) ↔ (0 < a ∧ a ≤ f) := by
  constructor
  · rintro ⟨h, hle⟩
    refine ⟨Nat.pos_of_ne_zero (fun he => by simp [he] at h), ?_⟩
    exact le_of_not_gt fun hgt => (Nat.mul_lt_mul_of_pos_right hgt hn).not_ge hle
  · rintro ⟨h, hle⟩
    exact ⟨Nat.mul_pos h hn, Nat.mul_le_mul_right n hle⟩

theorem par_inst (hn : 0 < n) (i j : Fin n) (t : Form b) :
    (inst L c j t).par (cap * n) (liftMask L d s i) =
      (shape t).par cap (if i = j then s else []) := by
  unfold shape
  induction t with
  | key a =>
    rw [inst, Term.bind, Term.par]
    apply total_par
    · by_cases h : i = j <;> by_cases ha : a.1 ∈ s <;> simp [h, ha]
    · intro k
      by_cases h : i = j
      · by_cases ha : a.1 ∈ s <;>
          simp [Term.par, mask_iff, h, ha, Parity.mul]
      · simp [Term.par, mask_iff, h, Parity.mul]
  | fixed k => rfl
  | pool k f => simp only [inst, Term.bind, Term.par, fan_iff hn]
  | add x y hx hy => simp only [inst, Term.bind, Term.par, hx, hy]
  | mul x y hx hy => simp only [inst, Term.bind, Term.par, hx, hy]
  | oddFn k x hx => simp only [inst, Term.bind, Term.par, hx]
  | anyFn k x hx => simp only [inst, Term.bind, Term.par, hx]

theorem all_widths (ht : test t s src data cap = true) (hn : 0 < n)
    (L : Layout b n M) (c : Codes n d) :
    (rows L c t s src).check data (cap * n) = true := by
  simp only [test, Bool.and_eq_true, decide_eq_true_eq] at ht
  obtain ⟨ha, hodd, heven⟩ := ht
  have hm : cap * n = 0 ∨ n ≤ cap * n := by
    rcases Nat.eq_zero_or_pos cap with h | h
    · exact Or.inl (by rw [h, zero_mul])
    · exact Or.inr (by simpa using Nat.mul_le_mul_right n (show 1 ≤ cap from h))
  refine masks.mpr ⟨⟨hn, hm⟩, fun i => ⟨liftMask L d s i, ?_, ?_⟩⟩
  · simp [Row.candidates, rows]
  · simp only [Row.pass, Bool.and_eq_true, List.all_eq_true, List.mem_finRange,
      true_implies, decide_eq_true_eq]
    refine ⟨fun _ _ => ha, ?_⟩
    intro j
    change (inst L c j t).par (cap * n) (liftMask L d s i) = _
    rw [par_inst hn]
    by_cases h : i = j
    · simpa only [h, ↓reduceIte] using hodd
    · simpa only [h, ↓reduceIte] using heven

theorem all_sites {g : Graph (Fin b × ℕ)} {r : ℕ}
    (hg : site g r s src data cap = true) (hn : 0 < n)
    (L : Layout b n M) (c : Codes n d) :
    g.closed = true ∧ r < g.length ∧
    (rows L c (g.expand r) s src).check data (cap * n) = true := by
  simp only [site, Bool.and_eq_true, decide_eq_true_eq] at hg
  exact ⟨hg.1.1, hg.1.2, all_widths hg.2 hn L c⟩

lemma total_val {A : Type} (e : Env) (z : ℕ → ℝ) (w : A → ℝ)
    (f : Fin (d + 1) → Term A) :
    (total d f).val e z w = ∑ j, (f j).val e z w := by
  induction d with
  | zero => simp [total]
  | succ d ih =>
    rw [total, Term.val, Fin.sum_univ_succ, ih (fun j => f j.succ)]

def localEnv (e : Env) (c : Codes n d) (i : Fin n) : Env :=
  { e with fixed := fun k => e.fixed (c.lit i k) }

def projection (L : Layout b n M) (X : ℕ → Fin (d + 1) → ℝ)
    (w : Entry M d → ℝ) (i : Fin n) (a : Fin b × ℕ) : ℝ :=
  Ops.linear 1 (fun r j => w (r, j)) (X a.2) (L.row (a.1, i))

theorem inst_value (L : Layout b n M) (c : Codes n d) (i : Fin n)
    (t : Form b) (e : Env) (z : ℕ → ℝ) (w : Entry M d → ℝ) :
    (inst L c i t).val e z w =
      t.val (localEnv e c i) (fun k => z (c.pool i k))
        (projection L (fun a j => e.fixed (c.coef a j)) w i) := by
  induction t with
  | key a => simp only [inst, total_val, Term.val, projection, Ops.linear_apply, mul_one]
  | fixed k => rfl
  | pool k f => rfl
  | add x y hx hy => simp only [inst, Term.val, hx, hy]
  | mul x y hx hy => simp only [inst, Term.val, hx, hy]
  | oddFn k x hx => simp only [inst, Term.val, hx, localEnv]
  | anyFn k x hx => simp only [inst, Term.val, hx, localEnv]

theorem graph_value (g : Graph (Fin b × ℕ)) (r : ℕ)
    (L : Layout b n M) (c : Codes n d) (s : List (Fin b)) (src : Source)
    (e : Env) (z : (Entry M d → ℝ) → ℕ → ℝ) (i : Fin n) (w : Entry M d → ℝ) :
    (rows L c (g.expand r) s src).out e z i w =
      g.eval (localEnv e c i) (fun k => z w (c.pool i k))
        (projection L (fun a j => e.fixed (c.coef a j)) w i) r := by
  unfold Row.out
  change (inst L c i (g.expand r)).val e (z w) w = _
  rw [inst_value, expand_val]

theorem strict (ht : test t s src data 0 = true) (hn : 0 < n)
    {μ : Measure (Entry M d → ℝ)} (hl : (rows L c t s src).Law data μ)
    (e : Env) (z : (Entry M d → ℝ) → ℕ → ℝ)
    (hL : ∀ i, MemLp ((rows L c t s src).out e z i) 2 μ) :
    ∫ w, (∑ i, (rows L c t s src).out e z i w)^2 ∂μ =
      ∑ i, ∫ w, ((rows L c t s src).out e z i w)^2 ∂μ := by
  have hc := all_widths ht hn L c
  rw [zero_mul] at hc
  exact strict_sound hc hl e z hL

theorem diluted (ht : test t s src data cap = true) (hn : 0 < n) (hm : 0 < cap)
    {μ : Measure (Entry M d → ℝ)} (hl : (rows L c t s src).Law data μ)
    (e : Env) (z : (Entry M d → ℝ) → ℕ → ℝ) {V C : ℝ} (hC : 0 ≤ C)
    (hL : ∀ i, MemLp ((rows L c t s src).out e z i) 2 μ)
    (hV : ∀ i, ∫ w, ((rows L c t s src).out e z i w)^2 ∂μ ≤ V)
    (hcut : ∀ i a, a ∈ (rows L c t s src).candidates i →
      (rows L c t s src).pass data (cap * n) i a = true →
      ∀ j, ∫ w, ((rows L c t s src).change e z a j w)^2 ∂μ ≤ C / ((cap * n : ℕ) : ℝ)) :
    (∫ w, (∑ i, (rows L c t s src).out e z i w)^2 ∂μ) ≤
      2 * (n : ℝ) * V + 4 * (n : ℝ)^2 * (C / ((cap * n : ℕ) : ℝ)) :=
  (diluted_sound (all_widths ht hn L c) (Nat.mul_pos hm hn) hl e z hC hL hV hcut).2


section Physical

variable {A G K : Type} [DecidableEq K]

lemma right_even (f : A ⊕ G → K) (hf : Function.Injective f) (m : ℕ) (a : List A)
    (x : Term G) (hx : poolFree x = true) :
    (x.bind fun u => .key (f (.inr u))).par m (sendMask f a) = .even := by
  induction x with
  | key u =>
    have h : f (.inr u) ∉ sendMask f a := by
      intro h
      obtain ⟨v, _, he⟩ := List.mem_map.mp h
      cases (hf he)
    simp [Term.bind, Term.par, h]
  | fixed k => rfl
  | pool k c' => simp [poolFree] at hx
  | add x y ix iy =>
    simp only [poolFree, Bool.and_eq_true] at hx
    rw [Term.bind, Term.par, ix hx.1, iy hx.2]
    rfl
  | mul x y ix iy =>
    simp only [poolFree, Bool.and_eq_true] at hx
    rw [Term.bind, Term.par, ix hx.1, iy hx.2]
    rfl
  | oddFn k x ix => exact ix hx
  | anyFn k x ix =>
    rw [Term.bind, Term.par, ix hx]
    rfl

lemma par_plug [DecidableEq A] (f : A ⊕ G → K) (hf : Function.Injective f)
    (F : ℕ → Term G) (hF : ∀ k, poolFree (F k) = true) (m : ℕ)
    (a : List A) (x : Term A) :
    (plug f F x).par m (sendMask f a) = x.par m a := by
  induction x with
  | key u =>
    have h : f (.inl u) ∈ sendMask f a ↔ u ∈ a := by
      constructor
      · intro h
        obtain ⟨v, hv, he⟩ := List.mem_map.mp h
        have hvu : v = u := Sum.inl.inj (hf he)
        exact hvu ▸ hv
      · intro hu
        exact List.mem_map.mpr ⟨u, hu, rfl⟩
    simp only [plug, Term.par, h]
  | fixed k => exact right_even f hf m a (F k) (hF k)
  | pool k c' => rfl
  | add x y ix iy => simp only [plug, Term.par, ix, iy]
  | mul x y ix iy => simp only [plug, Term.par, ix, iy]
  | oddFn k x ix => exact ix
  | anyFn k x ix => simp only [plug, Term.par, ix]

theorem physical_check (ht : test t s src data cap = true) (hn : 0 < n)
    (L : Layout b n M) (c : Codes n d)
    (f : Entry M d ⊕ G → K) (hf : Function.Injective f)
    (F : ℕ → Term G) (hF : ∀ k, poolFree (F k) = true)
    (kind : K → Source) (hk : ∀ a, kind (f (.inl a)) = src)
    (g : Graph K) (cells : Fin n → ℕ)
    (hb : ∀ i, g.expand (cells i) = plug f F (inst L c i t)) :
    (marked g cells kind L s f).check data (cap * n) = true := by
  have hsize := (masks.mp (all_widths ht hn L c)).1
  simp only [test, Bool.and_eq_true, decide_eq_true_eq] at ht
  obtain ⟨ha, hodd, heven⟩ := ht
  refine masks.mpr ⟨hsize, fun i => ⟨sendMask f (liftMask L d s i), ?_, ?_⟩⟩
  · simp [Row.candidates, marked]
  · simp only [Row.pass, Bool.and_eq_true, List.all_eq_true, List.mem_finRange,
      true_implies, decide_eq_true_eq]
    constructor
    · intro k h
      change k ∈ sendMask f (liftMask L d s i) at h
      obtain ⟨a, _, rfl⟩ := List.mem_map.mp h
      change allowed data (kind (f (.inl a))) = true
      rw [hk]
      exact ha
    · intro j
      change (g.expand (cells j)).par (cap * n) (sendMask f (liftMask L d s i)) = _
      rw [hb, par_plug f hf F hF, par_inst hn]
      by_cases h : i = j
      · simpa only [h, ↓reduceIte] using hodd
      · simpa only [h, ↓reduceIte] using heven

theorem physical_strict (ht : test t s src data 0 = true) (hn : 0 < n)
    (L : Layout b n M) (c : Codes n d)
    (f : Entry M d ⊕ G → K) (hf : Function.Injective f)
    (F : ℕ → Term G) (hF : ∀ k, poolFree (F k) = true)
    (kind : K → Source) (hk : ∀ a, kind (f (.inl a)) = src)
    (g : Graph K) (cells : Fin n → ℕ)
    (hb : ∀ i, g.expand (cells i) = plug f F (inst L c i t))
    {ν : Measure (K → ℝ)} (hl : (marked g cells kind L s f).Law data ν)
    (e : Env) (z : (K → ℝ) → ℕ → ℝ)
    (hL : ∀ i, MemLp (fun w => g.eval e (z w) w (cells i)) 2 ν) :
    ∫ w, (∑ i, g.eval e (z w) w (cells i))^2 ∂ν =
      ∑ i, ∫ w, (g.eval e (z w) w (cells i))^2 ∂ν := by
  have hc := physical_check ht hn L c f hf F hF kind hk g cells hb
  rw [zero_mul] at hc
  have he (i : Fin n) (w : K → ℝ) :
      (marked g cells kind L s f).out e z i w = g.eval e (z w) w (cells i) :=
    expand_val (g := g) e (z w) w (cells i)
  have h := strict_sound hc hl e z (fun i => by
    rw [funext (he i)]
    exact hL i)
  simp_rw [he] at h
  exact h

end Physical

def left (p q : Fin 4) (u k : ℕ) : Form 4 :=
  .add (.mul (.key (p, u)) (.fixed k))
       (.mul (.key (q, u)) (.fixed (k + 1)))

def right (p q : Fin 4) (u k : ℕ) : Form 4 :=
  .add (.mul (.key (p, u)) (.fixed (k + 2)))
       (.mul (.key (q, u)) (.fixed k))

def twoProducts : Form 4 :=
  .add (.mul (left 0 1 0 0) (left 2 3 1 3))
       (.mul (right 0 1 0 0) (right 2 3 1 3))

theorem two_ok : test twoProducts [0, 1] .draw false 0 = true := by decide

theorem alias_bad (p : Fin b) (u v : ℕ) (s : List (Fin b)) (src : Source)
    (data : Bool) (cap : ℕ) :
    test (.mul (.key (p, u)) (.key (p, v)) : Form b) s src data cap = false := by
  by_cases h : p ∈ s <;> simp [test, shape, Term.bind, Term.par, h, Parity.mul]

def tags (n d : ℕ) : Codes n d where
  coef u j := Nat.pair 0 (Nat.pair u j.val)
  lit i k := Nat.pair 1 (Nat.pair i.val k)
  pool i k := Nat.pair i.val k

def readFin {k : ℕ} (x : Fin k → ℝ) (j : ℕ) : ℝ :=
  if h : j < k then x ⟨j, h⟩ else 0

@[simp] lemma read_at {k : ℕ} (x : Fin k → ℝ) (j : Fin k) :
    readFin x j.val = x j := by simp [readFin, j.isLt]

def table (X : ℕ → Fin (d + 1) → ℝ) (F : Fin n → ℕ → ℝ) : Env :=
  { plain with fixed := fun a =>
      let p := Nat.unpair a
      let q := Nat.unpair p.2
      if p.1 = 0 then readFin (X q.1) q.2 else readFin (fun i => F i q.2) q.1 }

lemma table_coef (X : ℕ → Fin (d + 1) → ℝ) (F : Fin n → ℕ → ℝ) (u : ℕ)
    (j : Fin (d + 1)) :
    (table X F).fixed ((tags n d).coef u j) = X u j := by
  simp [table, tags, Nat.unpair_pair]

lemma table_lit (X : ℕ → Fin (d + 1) → ℝ) (F : Fin n → ℕ → ℝ)
    (i : Fin n) (k : ℕ) :
    (localEnv (table X F) (tags n d) i).fixed k = F i k := by
  simp [localEnv, table, tags, Nat.unpair_pair]

structure Turn (n : ℕ) where
  freq : Fin n → ℝ
  scale : ℝ
  inverse : Bool
  pos : ℕ

def Turn.angle (a : Turn n) := Ops.ropeTurn a.freq a.scale a.inverse a.pos

def Turn.run (a : Turn n) := Ops.ropeFreq a.freq a.scale a.inverse a.pos

def trig (a b' : Turn n) (i : Fin n) : ℕ → ℝ
  | 0 => Real.cos (a.angle i)
  | 1 => -Real.sin (a.angle i)
  | 2 => Real.sin (a.angle i)
  | 3 => Real.cos (b'.angle i)
  | 4 => -Real.sin (b'.angle i)
  | _ => Real.sin (b'.angle i)

def inputs (x y : Fin (d + 1) → ℝ) (u : ℕ) := if u = 0 then x else y

def side (L : Layout 4 n M) (p q : Fin 4) (x : Fin (d + 1) → ℝ)
    (a : Turn n) (w : Entry M d → ℝ) : Fin (n + n) → ℝ :=
  let v := Ops.linear 1 (fun r j => w (r, j)) x
  a.run (Fin.append (fun i => v (L.row (p, i))) (fun i => v (L.row (q, i))))

def block (L : Layout 4 n M) (x y : Fin (d + 1) → ℝ) (a b' : Turn n)
    (i : Fin n) (w : Entry M d → ℝ) : ℝ :=
  let f := side L 0 1 x a w
  let g := side L 2 3 y b' w
  f (Fin.castAdd n i) * g (Fin.castAdd n i) +
    f (Fin.natAdd n i) * g (Fin.natAdd n i)

def score (L : Layout 4 n M) (x y : Fin (d + 1) → ℝ) (a b' : Turn n)
    (k : ℝ) (w : Entry M d → ℝ) : ℝ :=
  Ops.contract k (fun _ : Fin 1 => side L 0 1 x a w)
    (fun _ : Fin 1 => side L 2 3 y b' w) 0 0

lemma block_value (L : Layout 4 n M) (x y : Fin (d + 1) → ℝ)
    (a b' : Turn n) (i : Fin n) (w : Entry M d → ℝ) :
    (rows L (tags n d) twoProducts [0, 1] .draw).out
      (table (inputs x y) (trig a b')) (fun _ _ => 0) i w =
        block L x y a b' i w := by
  change (inst L (tags n d) i twoProducts).val
    (table (inputs x y) (trig a b')) (fun _ => 0) w = _
  rw [inst_value]
  simp only [twoProducts, left, right, Term.val, table_coef, table_lit,
    projection, block, side, Turn.run, Ops.ropeFreq_left, Ops.ropeFreq_right,
    Fin.append_left, Fin.append_right, inputs, trig, Turn.angle]
  simp [sub_eq_add_neg]

lemma score_sum (L : Layout 4 n M) (x y : Fin (d + 1) → ℝ)
    (a b' : Turn n) (k : ℝ) (w : Entry M d → ℝ) :
    score L x y a b' k w = (∑ i, block L x y a b' i w) * k := by
  rw [score, Ops.contract_apply, Fin.sum_univ_add, ← Finset.sum_add_distrib]
  rfl

theorem score_moment (hn : 0 < n) (L : Layout 4 n M) (x y : Fin (d + 1) → ℝ)
    (a b' : Turn n) (k : ℝ) {μ : Measure (Entry M d → ℝ)}
    (hl : (rows L (tags n d) twoProducts [0, 1] .draw).Law false μ)
    (hL : ∀ i, MemLp (block L x y a b' i) 2 μ) :
    ∫ w, (score L x y a b' k w)^2 ∂μ =
      (∑ i, ∫ w, (block L x y a b' i w)^2 ∂μ) * k^2 := by
  have h := strict two_ok hn hl (table (inputs x y) (trig a b')) (fun _ _ => 0)
    (fun i => by
      rw [funext (block_value L x y a b' i)]
      exact hL i)
  simp_rw [block_value] at h
  simp_rw [score_sum, mul_pow]
  rw [integral_mul_const, h]

private instance : ENNReal.HolderTriple 4 4 2 := ⟨by
  rw [show (4 : ENNReal) = 2 * 2 by norm_num, ENNReal.mul_inv (by simp) (by simp),
    ← two_mul, ← mul_assoc, ENNReal.mul_inv_cancel (by simp) (by simp), one_mul]⟩

variable {μ : Measure (Entry M d → ℝ)}

lemma side_four (L : Layout 4 n M) (p q : Fin 4) (x : Fin (d + 1) → ℝ)
    (a : Turn n) (hw : ∀ u, MemLp (fun w => w u) 4 μ) (j : Fin (n + n)) :
    MemLp (fun w => side L p q x a w j) 4 μ := by
  let v := fun (w : Entry M d → ℝ) => Ops.linear 1 (fun r l => w (r, l)) x
  have hv (r : Fin M) : MemLp (fun w => v w r) 4 μ := by
    simp only [v, Ops.linear_apply, mul_one]
    exact memLp_finsetSum (f := fun l (w : Entry M d → ℝ) => w (r, l) * x l)
      _ fun l _ => (hw (r, l)).mul_const (x l)
  let u := fun w => Fin.append (fun i => v w (L.row (p, i)))
    (fun i => v w (L.row (q, i)))
  have hu (l : Fin (n + n)) : MemLp (fun w => u w l) 4 μ := by
    refine Fin.addCases (fun i => ?_) (fun i => ?_) l
    · simp only [u, Fin.append_left]
      exact hv _
    · simp only [u, Fin.append_right]
      exact hv _
  obtain ⟨r, s', α, β, h⟩ :=
    TensorEngine.rope_coord_form a.freq a.scale a.inverse a.pos j
  change MemLp (fun w => Ops.ropeFreq a.freq a.scale a.inverse a.pos (u w) j) 4 μ
  simp_rw [h]
  exact ((hu r).const_mul α).add ((hu s').const_mul β)

def productAt (L : Layout 4 n M) (x y : Fin (d + 1) → ℝ) (a b' : Turn n)
    (j : Fin (n + n)) (w : Entry M d → ℝ) : ℝ :=
  side L 0 1 x a w j * side L 2 3 y b' w j

lemma product_two (L : Layout 4 n M) (x y : Fin (d + 1) → ℝ)
    (a b' : Turn n) (hw : ∀ u, MemLp (fun w => w u) 4 μ) (j : Fin (n + n)) :
    MemLp (productAt L x y a b' j) 2 μ :=
  (side_four L 0 1 x a hw j).fun_mul (side_four L 2 3 y b' hw j)

theorem score_four (hn : 0 < n) (L : Layout 4 n M) (x y : Fin (d + 1) → ℝ)
    (a b' : Turn n) (k : ℝ)
    (hl : (rows L (tags n d) twoProducts [0, 1] .draw).Law false μ)
    (hw : ∀ u, MemLp (fun w => w u) 4 μ) :
    ∫ w, (score L x y a b' k w)^2 ∂μ =
      (∑ i, ∫ w, (block L x y a b' i w)^2 ∂μ) * k^2 := by
  apply score_moment hn L x y a b' k hl
  intro i
  have hp := product_two L x y a b' hw
  exact (hp (Fin.castAdd n i)).add (hp (Fin.natAdd n i))

theorem gaussian_score (hn : 0 < n) (L : Layout 4 n M) (x y : Fin (d + 1) → ℝ)
    (a b' : Turn n) (k : ℝ) :
    ∫ w, (score L x y a b' k w)^2 ∂stdG (Entry M d) =
      (∑ i, ∫ w, (block L x y a b' i w)^2 ∂stdG (Entry M d)) * k^2 := by
  apply score_four hn L x y a b' k (gaussian_law _ _)
  intro u
  exact (memLp_id_gaussianReal (μ := 0) (v := 1) 4).comp_measurePreserving
    (measurePreserving_eval (fun _ : Entry M d => gaussianReal 0 1) u)

theorem score_upper (hn : 0 < n) (L : Layout 4 n M) (x y : Fin (d + 1) → ℝ)
    (a b' : Turn n) (k : ℝ)
    (hl : (rows L (tags n d) twoProducts [0, 1] .draw).Law false μ)
    (hp : ∀ j, MemLp (productAt L x y a b' j) 2 μ) :
    (∫ w, (score L x y a b' k w)^2 ∂μ) ≤
      (2 * ∑ j, ∫ w, (productAt L x y a b' j w)^2 ∂μ) * k^2 := by
  have hb (i : Fin n) : MemLp (block L x y a b' i) 2 μ :=
    (hp (Fin.castAdd n i)).add (hp (Fin.natAdd n i))
  rw [score_moment hn L x y a b' k hl hb, Fin.sum_univ_add,
    ← Finset.sum_add_distrib, Finset.mul_sum]
  apply mul_le_mul_of_nonneg_right _ (sq_nonneg k)
  apply Finset.sum_le_sum
  intro i _
  let f := productAt L x y a b' (Fin.castAdd n i)
  let g := productAt L x y a b' (Fin.natAdd n i)
  have hf : MemLp f 2 μ := hp _
  have hg : MemLp g 2 μ := hp _
  change (∫ w, (f w + g w)^2 ∂μ) ≤ 2 * ((∫ w, (f w)^2 ∂μ) + ∫ w, (g w)^2 ∂μ)
  rw [← integral_add hf.integrable_sq hg.integrable_sq, ← integral_const_mul]
  refine integral_mono (hb i).integrable_sq
    ((hf.integrable_sq.add hg.integrable_sq).const_mul _) ?_
  intro w
  change (f w + g w)^2 ≤ 2 * ((f w)^2 + (g w)^2)
  nlinarith [sq_nonneg (f w - g w)]

end TensorEngine.Core.Lineage.Width
end
