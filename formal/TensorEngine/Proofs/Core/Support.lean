/- Soundness of the C2 checker (`Core/Support.lean`, P450 T2 §4(d) C2).

   The model. A flip is a sign per generator (`Signs`); character `χ` (a bit set of generators) is the product of
   the signs of its generators (`sgn`). A program's values lie in a commutative ℚ-algebra `R` (tensors of one shape,
   entrywise ops as its ring ops; a broadcast or contraction is a `bil`); `values` runs the program at a flip:
   generator `p`'s instruction is `σ p` times its init value, constants are unchanged, bilinear ops and maps are any
   (`Interp`), an `odd` (`even`) map's interpretation is odd (even) under negating its whole argument list
   (`Interp.Parity`). A function of the flip `Has` support `T` when it is a combination of `T`'s characters,
   coefficients independent of the flip.

   Theorems, exact at every size: `check_sound` (a certified ⟨a, b⟩, under any bilinear pairing, is a combination of
   nontrivial characters only), `check_average` (its average over the flips is zero; this, not `check_sound` alone,
   carries the content where the pairing's values have 2-torsion), `values_flip` (flipping the init is flipping the
   signs) and `check_expectation` (so its expectation is zero under any flip-invariant init law). Not covered:
   P450's limit step (a deterministic limit of a flip-symmetric statistic is 0, P450 Lemma 3.9; in law, T2 Lemma
   5.2(i) with T1b's joint convergence), that the emitted program is the engine's, and the text protocol. -/
import Mathlib.Data.LawfulXor.Basic
import Mathlib.Data.Nat.Bitwise
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Tactic.Module
import TensorEngine.Core.Support

namespace TensorEngine.Core.Support

open Finset

/-! ### Characters -/

/-- A flip: a sign per generator. -/
def Signs (σ : ℕ → ℤ) : Prop := ∀ i, σ i = 1 ∨ σ i = -1

/-- The generators character `χ` reads. -/
def bits (χ : ℕ) : Finset ℕ := (range χ).filter fun i => χ.testBit i

/-- Character `χ` at flip `σ`. -/
def sgn (σ : ℕ → ℤ) (χ : ℕ) : ℤ := ∏ i ∈ bits χ, σ i

/-- The flip of the generators in `A`. -/
def flipSet (A : Finset ℕ) (i : ℕ) : ℤ := if i ∈ A then -1 else 1

/-- The flip of the generators `s`'s bits name. -/
def flipOf (s : ℕ) (i : ℕ) : ℤ := if s.testBit i then -1 else 1

lemma lt_of_testBit {χ i : ℕ} (h : χ.testBit i = true) : i < χ := by
  by_contra hi
  have : χ < 2 ^ i := lt_of_lt_of_le Nat.lt_two_pow_self (Nat.pow_le_pow_right (by norm_num) (not_lt.mp hi))
  simp [Nat.testBit_eq_false_of_lt this] at h

lemma mem_bits {χ i : ℕ} : i ∈ bits χ ↔ χ.testBit i = true := by
  simp only [bits, mem_filter, mem_range]
  exact ⟨fun h => h.2, fun h => ⟨lt_of_testBit h, h⟩⟩

lemma sgn_eq_prod (σ : ℕ → ℤ) (χ N : ℕ) (h : χ ≤ N) :
    sgn σ χ = ∏ i ∈ range N, if χ.testBit i then σ i else 1 := by
  rw [prod_ite, prod_const_one, mul_one, sgn]
  congr 1
  ext i
  simp only [mem_bits, mem_filter, mem_range]
  exact ⟨fun hb => ⟨by have := lt_of_testBit hb; omega, hb⟩, fun h => h.2⟩

lemma signs_flipSet (A : Finset ℕ) : Signs (flipSet A) := fun i => by unfold flipSet; split_ifs <;> simp

lemma signs_flipOf (s : ℕ) : Signs (flipOf s) := fun i => by unfold flipOf; split_ifs <;> simp

lemma signs_mul {σ τ : ℕ → ℤ} (hσ : Signs σ) (hτ : Signs τ) : Signs fun i => σ i * τ i := fun i => by
  rcases hσ i with h | h <;> rcases hτ i with h' | h' <;> simp [h, h']

lemma sgn_zero (σ : ℕ → ℤ) : sgn σ 0 = 1 := by simp [sgn, bits]

lemma sgn_gen (σ : ℕ → ℤ) (p : ℕ) : sgn σ (1 <<< p) = σ p := by
  have : bits (1 <<< p) = {p} := by
    ext i
    simp [mem_bits, Nat.shiftLeft_eq, Nat.testBit_two_pow, eq_comm]
  simp [sgn, this]

lemma sgn_signs {σ : ℕ → ℤ} (hσ : Signs σ) (χ : ℕ) : sgn σ χ = 1 ∨ sgn σ χ = -1 :=
  prod_induction _ (fun x => x = 1 ∨ x = -1)
    (fun a b ha hb => by rcases ha with rfl | rfl <;> rcases hb with rfl | rfl <;> simp) (Or.inl rfl)
    fun i _ => hσ i

lemma sgn_mul_flip (σ τ : ℕ → ℤ) (χ : ℕ) : sgn (fun i => σ i * τ i) χ = sgn σ χ * sgn τ χ :=
  prod_mul_distrib

lemma sgn_xor {σ : ℕ → ℤ} (hσ : Signs σ) (a b : ℕ) : sgn σ (a ^^^ b) = sgn σ a * sgn σ b := by
  have le : ∀ x : ℕ, x ≤ x + a + b ∧ a ≤ x + a + b ∧ b ≤ x + a + b := fun x => ⟨by omega, by omega, by omega⟩
  rw [sgn_eq_prod σ _ _ (le _).1, sgn_eq_prod σ a _ (le (a ^^^ b)).2.1, sgn_eq_prod σ b _ (le (a ^^^ b)).2.2,
    ← prod_mul_distrib]
  refine prod_congr rfl fun i _ => ?_
  rw [Nat.testBit_xor]
  rcases hσ i with h | h <;> cases a.testBit i <;> cases b.testBit i <;> simp [h]

lemma sgn_flipOf (s χ : ℕ) : sgn (flipOf s) χ = -1 ↔ par (χ &&& s) = true := by
  have hb : (bits χ).filter (fun i => s.testBit i) = bits (χ &&& s) := by
    ext i; simp [mem_bits]
  have hl : bits (χ &&& s) = (range ((χ &&& s).log2 + 1)).filter fun i => (χ &&& s).testBit i := by
    ext i
    simp only [mem_bits, mem_filter, mem_range]
    refine ⟨fun h => ⟨?_, h⟩, fun h => h.2⟩
    by_contra hi
    have : χ &&& s < 2 ^ i :=
      lt_of_lt_of_le Nat.lt_log2_self (Nat.pow_le_pow_right (by norm_num) (not_lt.mp hi))
    simp [Nat.testBit_eq_false_of_lt this] at h
  have hsgn : sgn (flipOf s) χ = (-1) ^ (bits (χ &&& s)).card := by
    rw [sgn]
    simp only [flipOf]
    rw [prod_ite, prod_const, prod_const_one, mul_one, hb]
  have hc : (bits (χ &&& s)).card = ((List.range ((χ &&& s).log2 + 1)).filter
      fun i => (χ &&& s).testBit i).length := by
    rw [hl, card_def, filter_val, range_val, Multiset.range, Multiset.filter_coe, Multiset.coe_card]
    simp
  rw [hsgn, par, hc]
  generalize List.length _ = L
  rcases Nat.even_or_odd L with h | h
  · rw [h.neg_one_pow, Nat.even_iff.mp h]; decide
  · rw [h.neg_one_pow, Nat.odd_iff.mp h]; decide

/-! ### Fourier support -/

section Has

variable {M : Type*} [AddCommGroup M]

/-- `f`, a function of the flip, is a combination of `T`'s characters. -/
def Has (T : Finset ℕ) (f : (ℕ → ℤ) → M) : Prop :=
  ∃ c : ℕ → M, ∀ σ, Signs σ → f σ = ∑ χ ∈ T, sgn σ χ • c χ

lemma Has.congr {T : Finset ℕ} {f g : (ℕ → ℤ) → M} (h : Has T f) (e : ∀ σ, Signs σ → f σ = g σ) : Has T g := by
  obtain ⟨c, hc⟩ := h
  exact ⟨c, fun σ hσ => (e σ hσ).symm.trans (hc σ hσ)⟩

lemma Has.mono {T U : Finset ℕ} {f : (ℕ → ℤ) → M} (h : Has T f) (hTU : T ⊆ U) : Has U f := by
  obtain ⟨c, hc⟩ := h
  refine ⟨fun χ => if χ ∈ T then c χ else 0, fun σ hσ => ?_⟩
  rw [hc σ hσ]
  calc ∑ χ ∈ T, sgn σ χ • c χ = ∑ χ ∈ T, sgn σ χ • (if χ ∈ T then c χ else 0) :=
        sum_congr rfl fun χ hχ => by simp [hχ]
    _ = _ := sum_subset hTU fun χ _ hχ => by simp [hχ]

lemma has_const (x : M) : Has {0} fun _ => x := ⟨fun _ => x, fun σ _ => by simp [sgn_zero]⟩

lemma has_zero : Has (∅ : Finset ℕ) fun _ => (0 : M) := ⟨fun _ => 0, fun _ _ => by simp⟩

lemma Has.add {T U : Finset ℕ} {f g : (ℕ → ℤ) → M} (hf : Has T f) (hg : Has U g) :
    Has (T ∪ U) fun σ => f σ + g σ := by
  obtain ⟨c, hc⟩ := hf.mono (show T ⊆ T ∪ U from subset_union_left)
  obtain ⟨d, hd⟩ := hg.mono (show U ⊆ T ∪ U from subset_union_right)
  exact ⟨c + d, fun σ hσ => by simp [hc σ hσ, hd σ hσ, smul_add, sum_add_distrib]⟩

lemma Has.neg {T : Finset ℕ} {f : (ℕ → ℤ) → M} (hf : Has T f) : Has T fun σ => -f σ := by
  obtain ⟨c, hc⟩ := hf
  exact ⟨-c, fun σ hσ => by simp [hc σ hσ, sum_neg_distrib]⟩

lemma Has.smul [Module ℚ M] {T : Finset ℕ} {f : (ℕ → ℤ) → M} (q : ℚ) (hf : Has T f) :
    Has T fun σ => q • f σ := by
  obtain ⟨c, hc⟩ := hf
  exact ⟨fun χ => q • c χ, fun σ hσ => by simp [hc σ hσ, smul_sum, smul_comm q]⟩

lemma has_sum {ι : Type*} (l : List ι) (T : ι → Finset ℕ) (f : ι → (ℕ → ℤ) → M) (h : ∀ i ∈ l, Has (T i) (f i)) :
    Has (l.foldr (fun i acc => T i ∪ acc) ∅) fun σ => (l.map fun i => f i σ).sum := by
  induction l with
  | nil => exact has_zero.congr fun _ _ => by simp
  | cons i l ih =>
    exact ((h i (by simp)).add (ih fun j hj => h j (by simp [hj]))).congr fun _ _ => by simp

/-- Multiplying by character `u` shifts a support by `u`. -/
lemma Has.shift {T : Finset ℕ} {f : (ℕ → ℤ) → M} (u : ℕ) (hf : Has T f) :
    Has (T.image (· ^^^ u)) fun σ => sgn σ u • f σ := by
  obtain ⟨c, hc⟩ := hf
  refine ⟨fun χ => c (χ ^^^ u), fun σ hσ => ?_⟩
  show sgn σ u • f σ = _
  rw [hc σ hσ, smul_sum, sum_image fun x _ y _ h => by simpa using congrArg (· ^^^ u) h]
  refine sum_congr rfl fun χ _ => ?_
  rw [smul_smul, sgn_xor hσ]
  simp only [Nat.xor_assoc, Nat.xor_self, Nat.xor_zero, mul_comm]

/-- The characters `x ^^^ y`, `x ∈ T`, `y ∈ U`. -/
def sumsetF (T U : Finset ℕ) : Finset ℕ := (T ×ˢ U).image fun p => p.1 ^^^ p.2

lemma has_bil {N P : Type*} [AddCommGroup N] [AddCommGroup P] (B : M →+ N →+ P) {T U : Finset ℕ}
    {f : (ℕ → ℤ) → M} {g : (ℕ → ℤ) → N} (hf : Has T f) (hg : Has U g) :
    Has (sumsetF T U) fun σ => B (f σ) (g σ) := by
  obtain ⟨c, hc⟩ := hf
  obtain ⟨d, hd⟩ := hg
  refine ⟨fun χ => ∑ p ∈ (T ×ˢ U).filter (fun p => p.1 ^^^ p.2 = χ), B (c p.1) (d p.2), fun σ hσ => ?_⟩
  have expand : B (f σ) (g σ) = ∑ p ∈ T ×ˢ U, sgn σ (p.1 ^^^ p.2) • B (c p.1) (d p.2) := by
    rw [hc σ hσ, hd σ hσ, sum_product]
    simp only [map_sum, map_zsmul, AddMonoidHom.finsetSum_apply, AddMonoidHom.smul_apply, smul_sum, smul_smul,
      sgn_xor hσ]
    rw [sum_comm]
    exact sum_congr rfl fun x _ => sum_congr rfl fun y _ => by rw [mul_comm]
  show B (f σ) (g σ) = _
  rw [expand, sumsetF, ← sum_fiberwise_of_maps_to (g := fun p : ℕ × ℕ => p.1 ^^^ p.2)
    (fun p hp => mem_image_of_mem _ hp)]
  refine sum_congr rfl fun χ _ => ?_
  rw [smul_sum]
  exact sum_congr rfl fun p hp => by rw [(mem_filter.mp hp).2]

lemma span_length_le (u : ℕ) (us : List ℕ) : (span us).length ≤ (span (u :: us)).length := by
  simp only [span]
  split_ifs <;> simp

lemma mem_span_cons {u χ : ℕ} {us : List ℕ} (h : χ ∈ span (u :: us)) : χ ∈ span us ∨ ∃ x ∈ span us, χ = x ^^^ u := by
  simp only [span] at h
  split_ifs at h
  · exact Or.inl h
  · rcases List.mem_append.mp h with h | h
    · exact Or.inl h
    · obtain ⟨x, hx, rfl⟩ := List.mem_map.mp h
      exact Or.inr ⟨x, hx, rfl⟩

/-- A span that stopped below `cap` is closed under xor. -/
lemma span_closed : ∀ {U : List ℕ}, (span U).length ≤ cap → ∀ x ∈ span U, ∀ y ∈ span U, x ^^^ y ∈ span U
  | [], _, x, hx, y, hy => by simp [span] at hx hy; simp [hx, hy, span]
  | u :: us, h, x, hx, y, hy => by
    have ih := span_closed (U := us) ((span_length_le u us).trans h)
    simp only [span] at h hx hy ⊢
    split_ifs at h hx hy ⊢ with hc
    · exact ih x hx y hy
    · simp only [List.mem_append, List.mem_map] at hx hy ⊢
      rcases hx with hx | ⟨x, hx, rfl⟩ <;> rcases hy with hy | ⟨y, hy, rfl⟩
      · exact Or.inl (ih x hx y hy)
      · exact Or.inr ⟨x ^^^ y, ih x hx y hy, by simp [Nat.xor_assoc]⟩
      · exact Or.inr ⟨x ^^^ y, ih x hx y hy, by rw [Nat.xor_assoc, Nat.xor_assoc, Nat.xor_comm y u]⟩
      · refine Or.inl ?_
        have : x ^^^ u ^^^ (y ^^^ u) = x ^^^ y := by
          rw [Nat.xor_assoc, Nat.xor_comm y u, ← Nat.xor_assoc u, Nat.xor_self, Nat.zero_xor]
        rw [this]; exact ih x hx y hy

/-- A function of the signs of `U`'s characters has support in their span. -/
lemma has_depends [Module ℚ M] (U : List ℕ) (hU : (span U).length ≤ cap) :
    ∀ h : (ℕ → ℤ) → M, (∀ z z', (∀ u ∈ U, z u = z' u) → h z = h z') →
      Has (span U).toFinset fun σ => h fun u => sgn σ u := by
  induction U with
  | nil =>
    intro h hh
    exact (has_const (h fun _ => 0)).congr fun σ _ => hh _ _ (by simp)
  | cons u us ih =>
    intro h hh
    have hus := (span_length_le u us).trans hU
    have dep : ∀ (v : ℤ) z z', (∀ w ∈ us, z w = z' w) → h (Function.update z u v) = h (Function.update z' u v) :=
      fun v z z' e => hh _ _ fun w hw => by
        by_cases hwu : w = u
        · subst hwu; simp
        · simp [Function.update_of_ne hwu, e w ((List.mem_cons.mp hw).resolve_left hwu)]
    have Hp := ih hus (fun z => h (Function.update z u 1)) (dep 1)
    have Hm := ih hus (fun z => h (Function.update z u (-1))) (dep (-1))
    have H := ((Hp.add Hm).smul (1 / 2 : ℚ)).add (((Hp.add Hm.neg).shift u).smul (1 / 2 : ℚ))
    refine (H.mono ?_).congr fun σ hσ => ?_
    · intro χ hχ
      simp only [mem_union, union_self, mem_image, List.mem_toFinset] at hχ ⊢
      have hu : u ∈ span us → ∀ x ∈ span us, x ^^^ u ∈ span us := fun hu x hx => span_closed hus x hx u hu
      simp only [span]
      split_ifs with hc
      · rcases hχ with hχ | ⟨x, hx, rfl⟩
        · exact hχ
        · rcases Bool.or_eq_true _ _ ▸ hc with hc | hc
          · exact hu (List.contains_iff_mem.mp hc) x hx
          · simp at hc; omega
      · rcases hχ with hχ | ⟨x, hx, rfl⟩
        · exact List.mem_append_left _ hχ
        · exact List.mem_append_right _ (List.mem_map.mpr ⟨x, hx, rfl⟩)
    · have hz : (fun w => sgn σ w) = Function.update (fun w => sgn σ w) u (sgn σ u) := by simp
      show _ = h fun w => sgn σ w
      rcases sgn_signs hσ u with e | e <;> (conv_rhs => rw [hz, e]) <;> rw [e] <;> module

/-- A function of the flip that a flip multiplies by `ε` has support among the characters it multiplies by `ε`. -/
lemma Has.parity [Module ℚ M] {T : Finset ℕ} {f : (ℕ → ℤ) → M} {τ : ℕ → ℤ} {ε : ℤ} (hτ : Signs τ)
    (hε : ε = 1 ∨ ε = -1) (hf : Has T f) (e : ∀ σ, Signs σ → f (fun i => σ i * τ i) = ε • f σ) :
    Has (T.filter fun χ => sgn τ χ = ε) f := by
  obtain ⟨c, hc⟩ := hf
  refine ⟨c, fun σ hσ => ?_⟩
  have two : f σ = (1 / 2 : ℚ) • (f σ + ε • f fun i => σ i * τ i) := by
    rw [e σ hσ, smul_smul]
    rcases hε with rfl | rfl <;> module
  rw [two, hc σ hσ, hc _ (signs_mul hσ hτ), smul_sum, ← sum_add_distrib, smul_sum, sum_filter]
  refine sum_congr rfl fun χ _ => ?_
  rw [sgn_mul_flip, smul_smul, mul_comm ε, mul_assoc]
  rcases sgn_signs hτ χ with h | h <;> rcases hε with rfl | rfl <;> simp [h] <;> module

/-- A flip negating every character of `T` negates every function with support `T`. -/
lemma Has.negated {T : Finset ℕ} {f : (ℕ → ℤ) → M} {τ : ℕ → ℤ} (hτ : Signs τ) (hf : Has T f)
    (hT : ∀ χ ∈ T, sgn τ χ = -1) : ∀ σ, Signs σ → f (fun i => σ i * τ i) = -f σ := by
  obtain ⟨c, hc⟩ := hf
  intro σ hσ
  rw [hc _ (signs_mul hσ hτ), hc σ hσ, ← sum_neg_distrib]
  exact sum_congr rfl fun χ hχ => by rw [sgn_mul_flip, hT χ hχ]; simp

end Has

/-! ### Polynomials -/

section Poly

variable {R : Type*} [CommRing R]

def evalMono (v : ℕ → R) (m : List ℕ) : R := (m.map v).prod

lemma evalMono_insert (v : ℕ → R) (x : ℕ) (m : List ℕ) : evalMono v (insertSorted x m) = v x * evalMono v m := by
  induction m with
  | nil => simp [insertSorted, evalMono]
  | cons y ys ih =>
    unfold insertSorted
    split_ifs
    · simp [evalMono]
    · simp only [evalMono, List.map_cons, List.prod_cons] at ih ⊢
      rw [ih]; ring

lemma evalMono_mul (v : ℕ → R) (m m' : List ℕ) : evalMono v (monoMul m m') = evalMono v m * evalMono v m' := by
  induction m with
  | nil => simp [monoMul, evalMono]
  | cons x xs ih =>
    simp only [monoMul, List.foldr_cons] at ih ⊢
    rw [evalMono_insert, ih]
    simp [evalMono, mul_assoc]

variable [Algebra ℚ R]

def evalPoly (v : ℕ → R) (p : Poly) : R := (p.map fun t => t.2 • evalMono v t.1).sum

lemma evalPoly_addTerm (v : ℕ → R) (p : Poly) (t : List ℕ × ℚ) :
    evalPoly v (addTerm p t) = evalPoly v p + t.2 • evalMono v t.1 := by
  induction p with
  | nil => simp [addTerm, evalPoly]
  | cons s p ih =>
    obtain ⟨m, c⟩ := s
    obtain ⟨m', c'⟩ := t
    unfold addTerm
    split_ifs with h
    · simp only [beq_iff_eq] at h
      subst h
      simp [evalPoly, add_smul]; abel
    · simp only [evalPoly, List.map_cons, List.sum_cons] at ih ⊢
      rw [ih]; abel

lemma evalPoly_normalize (v : ℕ → R) (p : Poly) : evalPoly v (normalize p) = evalPoly v p := by
  have fold : ∀ (acc : Poly), evalPoly v (p.foldl addTerm acc) = evalPoly v acc + evalPoly v p := by
    induction p with
    | nil => simp [evalPoly]
    | cons t p ih => intro acc; simp only [List.foldl_cons, ih, evalPoly_addTerm]; simp [evalPoly]; abel
  have filt : ∀ q : Poly, evalPoly v (q.filter (·.2 != 0)) = evalPoly v q := by
    intro q
    induction q with
    | nil => rfl
    | cons t q ih =>
      by_cases h : t.2 = 0
      · simp [h, evalPoly] at ih ⊢; exact ih
      · simp [h, evalPoly] at ih ⊢; rw [ih]
  rw [normalize, filt, fold]
  simp [evalPoly]

lemma evalPoly_append (v : ℕ → R) (p q : Poly) : evalPoly v (p ++ q) = evalPoly v p + evalPoly v q := by
  simp [evalPoly]

lemma evalPoly_scaled (v : ℕ → R) (m : List ℕ) (c : ℚ) (p' : Poly) :
    evalPoly v (p'.map fun t => (monoMul m t.1, c * t.2)) = (c • evalMono v m) * evalPoly v p' := by
  induction p' with
  | nil => simp [evalPoly]
  | cons t p' ih =>
    simp only [evalPoly, List.map_cons, List.sum_cons] at ih ⊢
    rw [ih, mul_add, evalMono_mul, smul_mul_smul_comm]

lemma evalPoly_mul (v : ℕ → R) (p p' : Poly) : evalPoly v (polyMul p p') = evalPoly v p * evalPoly v p' := by
  rw [polyMul, evalPoly_normalize]
  induction p with
  | nil => simp [evalPoly]
  | cons t p ih =>
    rw [List.flatMap_cons, evalPoly_append, ih, evalPoly_scaled]
    simp [evalPoly, add_mul]

end Poly

/-! ### Programs -/

section Program

variable {R : Type*} [CommRing R] [Algebra ℚ R]

/-- What a program leaves open, per instruction index: a generator's init value (at the identity flip), a constant,
    a bilinear op, a map. -/
structure Interp (R : Type*) [CommRing R] where
  gen : ℕ → R
  const : ℕ → R
  bil : ℕ → R →+ R →+ R
  map : ℕ → List R → R

/-- Instruction `k`'s map is odd (even) in its argument list where it is declared so. -/
def Interp.Parity (I : Interp R) (k : ℕ) : Instr → Prop
  | .odd _ _ => ∀ xs, I.map k (xs.map Neg.neg) = -I.map k xs
  | .even _ _ => ∀ xs, I.map k (xs.map Neg.neg) = I.map k xs
  | _ => True

/-- An instruction's value after values `vs`, at flip `σ`. -/
def value (I : Interp R) (σ : ℕ → ℤ) (vs : List R) : Instr → R
  | .gen p => σ p • I.gen vs.length
  | .const => I.const vs.length
  | .num q => q • 1
  | .lin terms => (terms.map fun t => t.1 • vs.getD t.2 0).sum
  | .mul i j => vs.getD i 0 * vs.getD j 0
  | .bil i j => I.bil vs.length (vs.getD i 0) (vs.getD j 0)
  | .odd _ args | .even _ args | .map args => I.map vs.length (args.map (vs.getD · 0))
  | .wrap i => vs.getD i 0

/-- The program's values at flip `σ`, from values `vs`. -/
def values (I : Interp R) (σ : ℕ → ℤ) (prog : List Instr) (vs : List R := []) : List R :=
  prog.foldl (fun vs ins => vs ++ [value I σ vs ins]) vs

/-- The checker's state describes values `vals`: each a polynomial in earlier ones, with its support. -/
structure Inv (st : State) (vals : (ℕ → ℤ) → List R) : Prop where
  length : ∀ σ, (vals σ).length = st.length
  has : ∀ i, Has (supportAt st i).toFinset fun σ => (vals σ).getD i 0
  eval : ∀ i < st.length, ∀ σ, (vals σ).getD i 0 = evalPoly (fun j => (vals σ).getD j 0) (st.getD i ([], [])).1
  ids : ∀ i < st.length, ∀ t ∈ (st.getD i ([], [])).1, ∀ j ∈ t.1, j < st.length

lemma inv_nil : Inv ([] : State) fun _ => ([] : List R) where
  length _ := rfl
  has _ := has_zero.congr fun _ _ => by simp
  eval _ h := absurd h (by simp)
  ids _ h := absurd h (by simp)

lemma sumset_toFinset (A B : List ℕ) : (sumset A B).toFinset = sumsetF A.toFinset B.toFinset := by
  ext χ
  simp only [sumset, sumsetF, List.mem_toFinset, List.mem_eraseDups, List.mem_flatMap, List.mem_map, mem_image,
    mem_product, Prod.exists]
  constructor
  · rintro ⟨x, hx, y, hy, rfl⟩; exact ⟨x, y, ⟨hx, hy⟩, rfl⟩
  · rintro ⟨x, y, ⟨hx, hy⟩, rfl⟩; exact ⟨x, hx, y, hy, rfl⟩

lemma has_mono {st : State} {vals : (ℕ → ℤ) → List R} (hinv : Inv st vals) (m : List ℕ) :
    Has (monoSupport st m).toFinset fun σ => evalMono (fun j => (vals σ).getD j 0) m := by
  induction m with
  | nil => exact (has_const 1).congr fun _ _ => by simp [evalMono]
  | cons j ms ih =>
    refine (has_bil (AddMonoidHom.mul : R →+ R →+ R) (hinv.has j) ih).congr (fun _ _ => by simp [evalMono])
      |>.mono ?_
    simp [monoSupport, sumset_toFinset, supportAt]

lemma has_poly {st : State} {vals : (ℕ → ℤ) → List R} (hinv : Inv st vals) (p : Poly) :
    Has (polySupport st p).toFinset fun σ => evalPoly (fun j => (vals σ).getD j 0) p := by
  refine (has_sum p (fun t => (monoSupport st t.1).toFinset)
    (fun t σ => t.2 • evalMono (fun j => (vals σ).getD j 0) t.1)
    fun t _ => (has_mono hinv t.1).smul t.2).mono ?_ |>.congr fun _ _ => by simp [evalPoly]
  intro χ
  induction p with
  | nil => simp
  | cons t p ih => simp only [List.foldr_cons, mem_union]; rintro (h | h) <;> simp_all [polySupport]

omit [CommRing R] [Algebra ℚ R] in
lemma mapM_ok {α β : Type} {f : α → Except String β} :
    ∀ {l : List α} {bs : List β}, l.mapM f = .ok bs → List.Forall₂ (fun a b => f a = .ok b) l bs
  | [], bs, h => by
    simp only [List.mapM_nil, pure, Except.pure, Except.ok.injEq] at h
    exact h ▸ .nil
  | a :: l, bs, h => by
    simp only [List.mapM_cons, bind, Except.bind, pure, Except.pure] at h
    split at h
    · cases h
    · rename_i b hb
      split at h
      · cases h
      · rename_i bs' hbs
        cases h
        exact .cons hb (mapM_ok hbs)

omit [CommRing R] [Algebra ℚ R] in
lemma bounded_ok {α : Type} {what : String} {xs ys : List α} (h : bounded what xs = .ok ys) : ys = xs := by
  unfold bounded at h
  split_ifs at h
  · cases h; rfl

omit [CommRing R] [Algebra ℚ R] in
lemma bounded_len {α : Type} {what : String} {xs ys : List α} (h : bounded what xs = .ok ys) : xs.length ≤ cap := by
  unfold bounded at h
  split_ifs at h with hc
  · exact hc

omit [CommRing R] [Algebra ℚ R] in
lemma step_ok {st st' : State} {ins : Instr} (h : step st ins = .ok st') : exec st ins = .ok st' := by
  unfold step at h
  split_ifs at h
  exact h

omit [CommRing R] [Algebra ℚ R] in
lemma arg_ok {st : State} {i : ℕ} {p : Poly} (h : arg st i = .ok p) : i < st.length ∧ p = (st.getD i ([], [])).1 := by
  unfold arg at h
  split_ifs at h with hi
  cases h
  exact ⟨hi, by simp [List.getD_eq_getElem?_getD, hi]⟩

omit [CommRing R] [Algebra ℚ R] in
lemma atom_ok {st st' : State} {T : List ℕ} (h : atom st T = .ok st') :
    st' = st ++ [([([st.length], 1)], T)] := by
  simp only [atom, bind, Except.bind, pure, Except.pure] at h
  split at h
  · cases h
  · rename_i T' hT; cases h; rw [bounded_ok hT]

omit [CommRing R] [Algebra ℚ R] in
lemma poly_ok {st st' : State} {p : Poly} (h : poly st p = .ok st') : st' = st ++ [(p, polySupport st p)] := by
  simp only [poly, bind, Except.bind, pure, Except.pure] at h
  split at h
  · cases h
  · rename_i p' hp
    split at h
    · cases h
    · rename_i T hT; cases h; rw [bounded_ok hp, bounded_ok hT, bounded_ok hp]

omit [CommRing R] [Algebra ℚ R] in
lemma mem_addTerm {p : Poly} {t s : List ℕ × ℚ} (h : s ∈ addTerm p t) : (∃ s' ∈ p, s'.1 = s.1) ∨ s.1 = t.1 := by
  induction p with
  | nil => simp [addTerm] at h; exact Or.inr (by rw [h])
  | cons u p ih =>
    obtain ⟨m, c⟩ := u
    unfold addTerm at h
    split_ifs at h
    · rcases List.mem_cons.mp h with h | h
      · exact Or.inl ⟨(m, c), by simp, by rw [h]⟩
      · exact Or.inl ⟨s, List.mem_cons_of_mem _ h, rfl⟩
    · rcases List.mem_cons.mp h with h | h
      · exact Or.inl ⟨(m, c), by simp, by rw [h]⟩
      · rcases ih h with ⟨s', hs', e⟩ | e
        · exact Or.inl ⟨s', List.mem_cons_of_mem _ hs', e⟩
        · exact Or.inr e

omit [CommRing R] [Algebra ℚ R] in
lemma mem_foldl_addTerm {s : List ℕ × ℚ} (p : Poly) :
    ∀ acc : Poly, s ∈ p.foldl addTerm acc → (∃ s' ∈ acc, s'.1 = s.1) ∨ ∃ s' ∈ p, s'.1 = s.1 := by
  induction p with
  | nil => intro acc h; exact Or.inl ⟨s, h, rfl⟩
  | cons t p ih =>
    intro acc h
    rcases ih (addTerm acc t) h with ⟨s', hs', e⟩ | ⟨s', hs', e⟩
    · rcases mem_addTerm hs' with ⟨s'', hs'', e'⟩ | e'
      · exact Or.inl ⟨s'', hs'', e'.trans e⟩
      · exact Or.inr ⟨t, by simp, e'.symm.trans e⟩
    · exact Or.inr ⟨s', List.mem_cons_of_mem _ hs', e⟩

omit [CommRing R] [Algebra ℚ R] in
lemma mem_normalize {p : Poly} {s : List ℕ × ℚ} (h : s ∈ normalize p) : ∃ s' ∈ p, s'.1 = s.1 := by
  rcases mem_foldl_addTerm p [] (List.mem_filter.mp h).1 with ⟨_, h', _⟩ | h'
  · simp at h'
  · exact h'

omit [CommRing R] [Algebra ℚ R] in
lemma mem_monoMul {m m' : List ℕ} {j : ℕ} (h : j ∈ monoMul m m') : j ∈ m ∨ j ∈ m' := by
  have ins : ∀ (x : ℕ) (l : List ℕ), j ∈ insertSorted x l → j = x ∨ j ∈ l := by
    intro x l
    induction l with
    | nil => simp [insertSorted]
    | cons y ys ih =>
      unfold insertSorted
      split_ifs <;> simp only [List.mem_cons] <;> intro h
      · tauto
      · rcases h with h | h
        · tauto
        · rcases ih h with h | h <;> tauto
  induction m with
  | nil => exact Or.inr h
  | cons x xs ih =>
    simp only [monoMul, List.foldr_cons] at h ih
    rcases ins _ _ h with h | h
    · exact Or.inl (by simp [h])
    · rcases ih h with h | h
      · exact Or.inl (List.mem_cons_of_mem _ h)
      · exact Or.inr h

lemma evalPoly_congr {v v' : ℕ → R} {p : Poly} (h : ∀ t ∈ p, ∀ j ∈ t.1, v j = v' j) : evalPoly v p = evalPoly v' p := by
  unfold evalPoly evalMono
  congr 1
  refine List.map_congr_left fun t ht => ?_
  rw [List.map_congr_left (h t ht)]

omit [Algebra ℚ R] in
lemma getD_snoc_lt {l : List R} {x : R} {i : ℕ} (h : i < l.length) : (l ++ [x]).getD i 0 = l.getD i 0 := by
  simp [List.getD_eq_getElem?_getD, List.getElem?_append_left h]

omit [Algebra ℚ R] in
lemma getD_snoc_self {l : List R} {x : R} : (l ++ [x]).getD l.length 0 = x := by
  simp [List.getD_eq_getElem?_getD]

omit [CommRing R] [Algebra ℚ R] in
lemma supportAt_snoc {st : State} {e : Poly × List ℕ} (i : ℕ) :
    supportAt (st ++ [e]) i = if i < st.length then supportAt st i else if i = st.length then e.2 else [] := by
  unfold supportAt
  split_ifs with h h'
  · simp [List.getD_eq_getElem?_getD, List.getElem?_append_left h]
  · subst h'; simp [List.getD_eq_getElem?_getD]
  · simp [List.getD_eq_getElem?_getD, List.getElem?_eq_none (show (st ++ [e]).length ≤ i by simp; omega)]

/-- Appending a value `x`, given by polynomial `p` (or an atom) with support `T`. -/
lemma Inv.snoc {st : State} {vals : (ℕ → ℤ) → List R} (hinv : Inv st vals) (p : Poly) (T : List ℕ)
    (x : (ℕ → ℤ) → R) (hids : ∀ t ∈ p, ∀ j ∈ t.1, j ≤ st.length) (hhas : Has T.toFinset x)
    (heval : ∀ σ, x σ = evalPoly (fun j => (vals σ ++ [x σ]).getD j 0) p) :
    Inv (st ++ [(p, T)]) fun σ => vals σ ++ [x σ] where
  length σ := by simp [hinv.length σ]
  has i := by
    rw [supportAt_snoc]
    split_ifs with h h'
    · exact (hinv.has i).congr fun σ _ => (getD_snoc_lt (by rw [hinv.length]; exact h)).symm
    · subst h'; exact hhas.congr fun σ _ => by rw [← hinv.length σ, getD_snoc_self]
    · refine has_zero.congr fun σ _ => ?_
      rw [List.getD_eq_getElem?_getD, List.getElem?_eq_none (by simp [hinv.length σ]; omega)]; rfl
  eval i hi σ := by
    rcases (show i < st.length ∨ i = st.length by simp at hi; omega) with h | h
    · have hl : i < (vals σ).length := by rw [hinv.length]; exact h
      have hst : (st ++ [(p, T)]).getD i ([], []) = st.getD i ([], []) := by
        rw [List.getD_eq_getElem?_getD, List.getElem?_append_left h, ← List.getD_eq_getElem?_getD]
      rw [getD_snoc_lt hl, hinv.eval i h σ, hst]
      refine evalPoly_congr fun t ht j hj => (getD_snoc_lt ?_).symm
      rw [hinv.length]; exact hinv.ids i h t ht j hj
    · subst h
      rw [← hinv.length σ, getD_snoc_self, hinv.length σ]
      simpa [List.getD_eq_getElem?_getD] using heval σ
  ids i hi t ht j hj := by
    rcases (show i < st.length ∨ i = st.length by simp at hi; omega) with h | h
    · rw [List.getD_eq_getElem?_getD, List.getElem?_append_left h, ← List.getD_eq_getElem?_getD] at ht
      have := hinv.ids i h t ht j hj; simp; omega
    · subst h; simp [List.getD_eq_getElem?_getD] at ht; have := hids t ht j hj; simp; omega

lemma Inv.atom {st : State} {vals : (ℕ → ℤ) → List R} (hinv : Inv st vals) (T : List ℕ) (x : (ℕ → ℤ) → R)
    (hhas : Has T.toFinset x) : Inv (st ++ [([([st.length], 1)], T)]) fun σ => vals σ ++ [x σ] :=
  hinv.snoc _ T x (by simp) hhas fun σ => by
    simp [evalPoly, evalMono, ← hinv.length σ]

lemma Inv.poly {st : State} {vals : (ℕ → ℤ) → List R} (hinv : Inv st vals) (p : Poly) (x : (ℕ → ℤ) → R)
    (hids : ∀ t ∈ p, ∀ j ∈ t.1, j < st.length) (heval : ∀ σ, x σ = evalPoly (fun j => (vals σ).getD j 0) p) :
    Inv (st ++ [(p, polySupport st p)]) fun σ => vals σ ++ [x σ] :=
  hinv.snoc p _ x (fun t ht j hj => (hids t ht j hj).le) ((has_poly hinv p).congr fun σ _ => (heval σ).symm)
    fun σ => (heval σ).trans (evalPoly_congr fun t ht j hj =>
      (getD_snoc_lt (by rw [hinv.length]; exact hids t ht j hj)).symm)

lemma Inv.has_arg {st : State} {vals : (ℕ → ℤ) → List R} (hinv : Inv st vals) {i : ℕ} {p : Poly}
    (h : arg st i = .ok p) : Has (polySupport st p).toFinset fun σ => (vals σ).getD i 0 := by
  obtain ⟨hi, rfl⟩ := arg_ok h
  exact (has_poly hinv _).congr fun σ _ => (hinv.eval i hi σ).symm

lemma Inv.ids_arg {st : State} {vals : (ℕ → ℤ) → List R} (hinv : Inv st vals) {i : ℕ} {p : Poly}
    (h : arg st i = .ok p) : ∀ t ∈ p, ∀ j ∈ t.1, j < st.length := by
  obtain ⟨hi, rfl⟩ := arg_ok h
  exact hinv.ids i hi

omit [CommRing R] [Algebra ℚ R] in
lemma forall₂_arg {st : State} {args : List ℕ} {polys : List Poly}
    (h : List.Forall₂ (fun a b => arg st a = .ok b) args polys) :
    (∀ i ∈ args, i < st.length) ∧ polys = args.map fun i => (st.getD i ([], [])).1 := by
  induction h with
  | nil => simp
  | cons hb _ ih =>
    obtain ⟨hi, rfl⟩ := arg_ok hb
    exact ⟨fun j hj => (List.mem_cons.mp hj).elim (· ▸ hi) (ih.1 j), by rw [ih.2]; rfl⟩

omit [CommRing R] [Algebra ℚ R] in
lemma mapM_arg {st : State} {args : List ℕ} {polys : List Poly} (h : args.mapM (arg st) = .ok polys) :
    (∀ i ∈ args, i < st.length) ∧ polys = args.map fun i => (st.getD i ([], [])).1 :=
  forall₂_arg (mapM_ok h)

omit [CommRing R] [Algebra ℚ R] in
lemma arg_getD {st : State} {i : ℕ} (hi : i < st.length) : arg st i = .ok (st.getD i ([], [])).1 := by
  simp [arg, hi, List.getD_eq_getElem?_getD]; rfl
omit [CommRing R] [Algebra ℚ R] in
lemma inputs_ok {st : State} {args U : List ℕ} (h : inputs st args = .ok U) :
    ∃ polys, args.mapM (arg st) = .ok polys ∧ U = span (polys.flatMap (polySupport st)).eraseDups ∧
      U.length ≤ cap := by
  simp only [inputs, bind, Except.bind] at h
  split at h
  · cases h
  · rename_i polys hp
    split at h
    · cases h
    · rename_i V hV
      exact ⟨polys, hp, by rw [bounded_ok h, bounded_ok hV], by rw [bounded_ok h]; exact bounded_len h⟩

omit [CommRing R] [Algebra ℚ R] in
lemma negated_ok {st : State} {s : ℕ} {args U : List ℕ} (h : negated st s args = .ok U) :
    ∃ polys, args.mapM (arg st) = .ok polys ∧ (∀ χ ∈ polys.flatMap (polySupport st), par (χ &&& s) = true) ∧
      U = span (polys.flatMap (polySupport st)).eraseDups ∧ U.length ≤ cap := by
  simp only [negated, bind, Except.bind] at h
  split at h
  · cases h
  · rename_i polys hp
    split at h
    · cases h
    · rename_i hnone
      obtain ⟨polys', hp', hU, hlen⟩ := inputs_ok h
      rw [hp] at hp'
      cases hp'
      exact ⟨polys, hp, fun χ hχ => by simpa using List.find?_eq_none.mp hnone χ hχ, hU, hlen⟩

/-- A map of earlier values has support in the span of their characters. -/
lemma Inv.has_map {st : State} {vals : (ℕ → ℤ) → List R} (hinv : Inv st vals) {args : List ℕ} {polys : List Poly}
    (hp : args.mapM (arg st) = .ok polys) (hU : (span (polys.flatMap (polySupport st)).eraseDups).length ≤ cap)
    (ψ : List R → R) :
    Has (span (polys.flatMap (polySupport st)).eraseDups).toFinset
      fun σ => ψ (args.map fun j => (vals σ).getD j 0) := by
  obtain ⟨hargs, rfl⟩ := mapM_arg hp
  have hU' := hU
  let A := ((args.map fun i => (st.getD i ([], [])).1).flatMap (polySupport st)).toFinset
  have hA : ∀ j ∈ args, ∃ c : ℕ → R, ∀ σ, Signs σ → (vals σ).getD j 0 = ∑ χ ∈ A, sgn σ χ • c χ := by
    intro j hj
    refine (hinv.has_arg (arg_getD (hargs j hj))).mono fun χ hχ => ?_
    simp only [A, List.mem_toFinset, List.mem_flatMap, List.mem_map] at hχ ⊢
    exact ⟨_, ⟨j, hj, rfl⟩, hχ⟩
  choose! c hc using hA
  refine (has_depends _ hU' (fun z => ψ (args.map fun j => ∑ χ ∈ A, z χ • c j χ)) fun z z' e => ?_).congr fun σ hσ => ?_
  · congr 1
    exact List.map_congr_left fun j _ => sum_congr rfl fun χ hχ => by
      rw [e χ (by simpa [A] using hχ)]
  · exact congrArg ψ (List.map_congr_left fun j hj => (hc j hj σ hσ).symm)

omit [CommRing R] [Algebra ℚ R] in
lemma forall₂_mem_right {α β : Type} {P : α → β → Prop} {l : List α} {l' : List β} (h : List.Forall₂ P l l') :
    ∀ b ∈ l', ∃ a ∈ l, P a b := by
  induction h with
  | nil => simp
  | cons hab _ ih =>
    intro b hb
    rcases List.mem_cons.mp hb with rfl | hb
    · exact ⟨_, by simp, hab⟩
    · obtain ⟨a, ha, h⟩ := ih b hb; exact ⟨a, List.mem_cons_of_mem _ ha, h⟩

lemma evalPoly_scale (v : ℕ → R) (q : ℚ) (p : Poly) :
    evalPoly v (p.map fun mc => (mc.1, q * mc.2)) = q • evalPoly v p := by
  induction p with
  | nil => simp [evalPoly]
  | cons t p ih =>
    simp only [evalPoly, List.map_cons, List.sum_cons] at ih ⊢
    rw [ih, smul_add, smul_smul]

lemma evalPoly_flatten (v : ℕ → R) (ps : List Poly) : evalPoly v ps.flatten = (ps.map (evalPoly v)).sum := by
  induction ps with
  | nil => simp [evalPoly]
  | cons p ps ih => simp [evalPoly_append, ih]

/-- An odd (even) map whose inputs a flip negates is multiplied by `-1` (`1`) by it. -/
lemma Inv.map_negated {st : State} {vals : (ℕ → ℤ) → List R} (hinv : Inv st vals) {s : ℕ} {args : List ℕ}
    {polys : List Poly} (hp : args.mapM (arg st) = .ok polys)
    (hneg : ∀ χ ∈ polys.flatMap (polySupport st), par (χ &&& s) = true) (σ : ℕ → ℤ) (hσ : Signs σ) :
    (args.map fun j => (vals fun i => σ i * flipOf s i).getD j 0) =
      (args.map fun j => (vals σ).getD j 0).map Neg.neg := by
  obtain ⟨hargs, rfl⟩ := mapM_arg hp
  rw [List.map_map]
  refine List.map_congr_left fun j hj => ?_
  refine (hinv.has_arg (arg_getD (hargs j hj))).negated (signs_flipOf s) (fun χ hχ => ?_) σ hσ
  exact (sgn_flipOf s χ).mpr (hneg χ (List.mem_flatMap.mpr ⟨_, List.mem_map.mpr ⟨j, hj, rfl⟩,
    List.mem_toFinset.mp hχ⟩))

lemma step_sound (I : Interp R) {st st' : State} {vals : (ℕ → ℤ) → List R} (hinv : Inv st vals) {ins : Instr}
    (hpar : I.Parity st.length ins) (h : exec st ins = .ok st') :
    Inv st' fun σ => vals σ ++ [value I σ (vals σ) ins] := by
  have len := hinv.length
  cases ins with
  | gen p =>
    rw [atom_ok h]
    refine hinv.atom _ _ ((((has_const (I.gen st.length)).shift (1 <<< p)).congr fun σ _ => ?_).mono (by simp))
    simp [value, len, sgn_gen]
  | const =>
    rw [atom_ok h]
    exact hinv.atom _ _ ((has_const (I.const st.length)).congr fun σ _ => by simp [value, len])
  | num q =>
    rw [poly_ok h]
    refine hinv.poly _ _ (fun t ht j hj => ?_) fun σ => by
      rw [evalPoly_normalize]; simp [value, evalPoly, evalMono]
    obtain ⟨t', ht', e⟩ := mem_normalize ht
    simp only [List.mem_singleton] at ht'
    rw [← e, ht'] at hj; simp at hj
  | lin terms =>
    simp only [exec, bind, Except.bind] at h
    split at h
    · cases h
    · rename_i parts hparts
      rw [poly_ok h]
      have each : List.Forall₂ (fun t part => ∃ pi, arg st t.2 = .ok pi ∧
          part = pi.map fun mc => (mc.1, t.1 * mc.2)) terms parts := by
        refine (mapM_ok hparts).imp fun t part hpart => ?_
        obtain ⟨q, i⟩ := t
        simp only [pure, Except.pure] at hpart
        split at hpart
        · cases hpart
        · rename_i pi hpi; cases hpart; exact ⟨pi, hpi, rfl⟩
      refine hinv.poly _ _ (fun t ht j hj => ?_) fun σ => ?_
      · obtain ⟨t', ht', e⟩ := mem_normalize ht
        obtain ⟨part, hpart, ht'⟩ := List.mem_flatten.mp ht'
        obtain ⟨tm, _, pi, hpi, rfl⟩ := forall₂_mem_right each part hpart
        obtain ⟨t'', ht'', rfl⟩ := List.mem_map.mp ht'
        exact hinv.ids_arg hpi t'' ht'' j (e ▸ hj)
      · rw [evalPoly_normalize, evalPoly_flatten]
        simp only [value]
        clear h hparts hpar
        induction each with
        | nil => simp
        | cons hab _ ih =>
          obtain ⟨pi, hpi, rfl⟩ := hab
          obtain ⟨hi, rfl⟩ := arg_ok hpi
          simp only [List.map_cons, List.sum_cons, ih, evalPoly_scale, hinv.eval _ hi σ]
  | mul i j =>
    simp only [exec, bind, Except.bind] at h
    split at h
    · cases h
    · rename_i pi hpi
      split at h
      · cases h
      · rename_i pj hpj
        rw [poly_ok h]
        refine hinv.poly _ _ (fun t ht k hk => ?_) fun σ => ?_
        · obtain ⟨t', ht', e⟩ := mem_normalize ht
          obtain ⟨a, ha, ht'⟩ := List.mem_flatMap.mp ht'
          obtain ⟨b, hb, rfl⟩ := List.mem_map.mp ht'
          rcases mem_monoMul (e ▸ hk) with hk | hk
          · exact hinv.ids_arg hpi a ha k hk
          · exact hinv.ids_arg hpj b hb k hk
        · obtain ⟨hi, rfl⟩ := arg_ok hpi
          obtain ⟨hj, rfl⟩ := arg_ok hpj
          simp only [value, evalPoly_mul, ← hinv.eval _ hi σ, ← hinv.eval _ hj σ]
  | bil i j =>
    simp only [exec, bind, Except.bind] at h
    split at h
    · cases h
    · rename_i pi hpi
      split at h
      · cases h
      · rename_i pj hpj
        rw [atom_ok h]
        refine hinv.atom _ _ (((has_bil (I.bil st.length) (hinv.has_arg hpi) (hinv.has_arg hpj)).congr
          fun σ _ => by simp [value, len]).mono (by rw [sumset_toFinset]))
  | odd s args =>
    simp only [exec, bind, Except.bind] at h
    split at h
    · cases h
    · rename_i U hU
      rw [atom_ok h]
      obtain ⟨polys, hp, hneg, rfl, hlen⟩ := negated_ok hU
      refine hinv.atom _ _ ((((hinv.has_map hp hlen (I.map st.length)).parity (signs_flipOf s) (Or.inr rfl)
        fun σ hσ => ?_).congr fun σ _ => by simp [value, len]).mono fun χ hχ => ?_)
      · rw [hinv.map_negated hp hneg σ hσ, hpar]; simp
      · simp only [mem_filter, List.mem_toFinset] at hχ
        simp [hχ.1, (sgn_flipOf s χ).mp hχ.2]
  | even s args =>
    simp only [exec, bind, Except.bind] at h
    split at h
    · cases h
    · rename_i U hU
      rw [atom_ok h]
      obtain ⟨polys, hp, hneg, rfl, hlen⟩ := negated_ok hU
      refine hinv.atom _ _ ((((hinv.has_map hp hlen (I.map st.length)).parity (signs_flipOf s) (Or.inl rfl)
        fun σ hσ => ?_).congr fun σ _ => by simp [value, len]).mono fun χ hχ => ?_)
      · rw [hinv.map_negated hp hneg σ hσ, hpar]; simp
      · simp only [mem_filter, List.mem_toFinset] at hχ
        have : par (χ &&& s) = false := by
          rcases Bool.eq_false_or_eq_true (par (χ &&& s)) with h' | h'
          · rw [← sgn_flipOf] at h'; rw [h'] at hχ; exact absurd hχ.2 (by decide)
          · exact h'
        simp [hχ.1, this]
  | map args =>
    simp only [exec, bind, Except.bind] at h
    split at h
    · cases h
    · rename_i U hU
      rw [atom_ok h]
      obtain ⟨polys, hp, rfl, hlen⟩ := inputs_ok hU
      exact hinv.atom _ _ ((hinv.has_map hp hlen (I.map st.length)).congr fun σ _ => by simp [value, len])
  | wrap i =>
    simp only [exec, bind, Except.bind] at h
    split at h
    · cases h
    · rename_i pi hpi
      rw [atom_ok h]
      exact hinv.atom _ _ ((hinv.has_arg hpi).congr fun σ _ => by simp [value])

lemma run_sound (I : Interp R) : ∀ (prog : List Instr) {st st' : State} {vals : (ℕ → ℤ) → List R}, Inv st vals →
    (∀ k (hk : k < prog.length), I.Parity (st.length + k) prog[k]) → prog.foldlM step st = .ok st' →
    Inv st' fun σ => values I σ prog (vals σ)
  | [], st, st', vals, hinv, _, h => by
    simp only [List.foldlM_nil, pure, Except.pure, Except.ok.injEq] at h
    exact h ▸ hinv
  | ins :: prog, st, st', vals, hinv, hpar, h => by
    simp only [List.foldlM_cons, bind, Except.bind] at h
    split at h
    · cases h
    · rename_i st1 h1
      have h0 := hpar 0 (by simp)
      rw [List.getElem_cons_zero, Nat.add_zero] at h0
      have hinv1 := step_sound I hinv h0 (step_ok h1)
      have hl : st1.length = st.length + 1 := by
        have := hinv1.length fun _ => 1
        have := hinv.length fun _ => 1
        simp_all
      exact run_sound I prog hinv1 (fun k hk => by
        have := hpar (k + 1) (by simp; omega)
        rwa [hl, Nat.add_assoc, Nat.add_comm 1 k]) h

/-! ### Generators below `N` -/

/-- Every character `st` records reads only generators below `N`. -/
def Below (N : ℕ) (st : State) : Prop := ∀ i, ∀ χ ∈ supportAt st i, χ < 2 ^ N

omit [CommRing R] [Algebra ℚ R] in
lemma below_sumset {N : ℕ} {A B : List ℕ} (hA : ∀ χ ∈ A, χ < 2 ^ N) (hB : ∀ χ ∈ B, χ < 2 ^ N) :
    ∀ χ ∈ sumset A B, χ < 2 ^ N := by
  intro χ h
  simp only [sumset, List.mem_eraseDups, List.mem_flatMap, List.mem_map] at h
  obtain ⟨x, hx, y, hy, rfl⟩ := h
  exact Nat.xor_lt_two_pow (hA x hx) (hB y hy)

omit [CommRing R] [Algebra ℚ R] in
lemma below_span {N : ℕ} : ∀ {U : List ℕ}, (∀ χ ∈ U, χ < 2 ^ N) → ∀ χ ∈ span U, χ < 2 ^ N
  | [], _, χ, h => by simp [span] at h; subst h; exact Nat.two_pow_pos N
  | u :: us, hU, χ, h => by
    have ih := below_span (U := us) fun x hx => hU x (by simp [hx])
    simp only [span] at h
    split_ifs at h
    · exact ih χ h
    · simp only [List.mem_append, List.mem_map] at h
      rcases h with h | ⟨x, hx, rfl⟩
      · exact ih χ h
      · exact Nat.xor_lt_two_pow (ih x hx) (hU u (by simp))

omit [CommRing R] [Algebra ℚ R] in
lemma below_polySupport {N : ℕ} {st : State} (hst : Below N st) (p : Poly) : ∀ χ ∈ polySupport st p, χ < 2 ^ N := by
  have mono : ∀ m : List ℕ, ∀ χ ∈ monoSupport st m, χ < 2 ^ N := by
    intro m
    induction m with
    | nil => simp [monoSupport]
    | cons j ms ih => exact below_sumset (hst j) ih
  intro χ h
  simp only [polySupport, List.mem_eraseDups, List.mem_flatMap] at h
  obtain ⟨t, _, h⟩ := h
  exact mono t.1 χ h

omit [CommRing R] [Algebra ℚ R] in
lemma Below.snoc {N : ℕ} {st : State} (hst : Below N st) (e : Poly × List ℕ) (he : ∀ χ ∈ e.2, χ < 2 ^ N) :
    Below N (st ++ [e]) := by
  intro i χ h
  rw [supportAt_snoc] at h
  split_ifs at h
  · exact hst i χ h
  · exact he χ h
  · simp at h

omit [CommRing R] [Algebra ℚ R] in
lemma below_inputs {N : ℕ} {st : State} (hst : Below N st) (polys : List Poly) :
    ∀ χ ∈ span (polys.flatMap (polySupport st)).eraseDups, χ < 2 ^ N :=
  below_span fun χ h => by
    simp only [List.mem_eraseDups, List.mem_flatMap] at h
    obtain ⟨p, _, h⟩ := h
    exact below_polySupport hst p χ h

omit [CommRing R] [Algebra ℚ R] in
lemma step_below {N : ℕ} {st st' : State} {ins : Instr} (hst : Below N st) (hgen : ∀ p, ins = .gen p → p < N)
    (h : exec st ins = .ok st') : Below N st' := by
  have poly' : ∀ {p : Poly}, poly st p = .ok st' → Below N st' := fun hp => by
    rw [poly_ok hp]; exact hst.snoc _ (below_polySupport hst _)
  cases ins with
  | gen p =>
    rw [atom_ok h]
    refine hst.snoc _ fun χ hχ => ?_
    simp only [List.mem_singleton] at hχ
    rw [hχ, Nat.shiftLeft_eq, one_mul]
    exact Nat.pow_lt_pow_right (by norm_num) (hgen p rfl)
  | const => rw [atom_ok h]; exact hst.snoc _ fun χ hχ => by simp at hχ; rw [hχ]; exact Nat.two_pow_pos N
  | num q => exact poly' h
  | lin terms =>
    simp only [exec, bind, Except.bind] at h
    split at h
    · cases h
    · exact poly' h
  | mul i j =>
    simp only [exec, bind, Except.bind] at h
    split at h
    · cases h
    · split at h
      · cases h
      · exact poly' h
  | bil i j =>
    simp only [exec, bind, Except.bind] at h
    split at h
    · cases h
    · split at h
      · cases h
      · rw [atom_ok h]; exact hst.snoc _ (below_sumset (below_polySupport hst _) (below_polySupport hst _))
  | odd s args | even s args =>
    simp only [exec, bind, Except.bind] at h
    split at h
    · cases h
    · rename_i U hU
      rw [atom_ok h]
      obtain ⟨polys, _, _, rfl, _⟩ := negated_ok hU
      exact hst.snoc _ fun χ hχ => below_inputs hst polys χ (List.mem_filter.mp hχ).1
  | map args =>
    simp only [exec, bind, Except.bind] at h
    split at h
    · cases h
    · rename_i U hU
      rw [atom_ok h]
      obtain ⟨polys, _, rfl, _⟩ := inputs_ok hU
      exact hst.snoc _ (below_inputs hst polys)
  | wrap i =>
    simp only [exec, bind, Except.bind] at h
    split at h
    · cases h
    · rw [atom_ok h]; exact hst.snoc _ (below_polySupport hst _)

omit [CommRing R] [Algebra ℚ R] in
lemma run_below {N : ℕ} : ∀ (prog : List Instr) {st st' : State}, Below N st → (∀ p, Instr.gen p ∈ prog → p < N) →
    prog.foldlM step st = .ok st' → Below N st'
  | [], st, st', hst, _, h => by
    simp only [List.foldlM_nil, pure, Except.pure, Except.ok.injEq] at h
    exact h ▸ hst
  | ins :: prog, st, st', hst, hgen, h => by
    simp only [List.foldlM_cons, bind, Except.bind] at h
    split at h
    · cases h
    · rename_i st1 h1
      exact run_below prog (step_below hst (fun p e => hgen p (by simp [e])) (step_ok h1))
        (fun p hp => hgen p (List.mem_cons_of_mem _ hp)) h

/-! ### The certificate -/

/-- A certified sum's expansion: the characters `x ^^^ y` of its two sides' supports, none trivial. -/
lemma check_expand {prog : List Instr} {a b : ℕ} (h : check prog a b = .ok true) :
    ∃ st pa pb, run prog = .ok st ∧ arg st a = .ok pa ∧ arg st b = .ok pb ∧
      0 ∉ sumsetF (polySupport st pa).toFinset (polySupport st pb).toFinset := by
  simp only [check, bind, Except.bind] at h
  split at h
  · cases h
  · rename_i st hst
    by_cases hc : st.length ≤ max a b
    · simp [hc] at h
    simp only [hc, ite_false] at h
    split at h
    · cases h
    · rename_i pa hpa
      split at h
      · cases h
      · rename_i pb hpb
        simp only [pure, Except.pure, Except.ok.injEq, Bool.not_eq_eq_eq_not, Bool.not_true, List.any_eq_false,
          List.contains_iff_mem] at h
        refine ⟨st, pa, pb, hst, hpa, hpb, fun h0 => ?_⟩
        simp only [sumsetF, mem_image, mem_product, List.mem_toFinset, Prod.exists] at h0
        obtain ⟨x, y, ⟨hx, hy⟩, e⟩ := h0
        have : x = y := by
          have := congrArg (· ^^^ y) e
          simpa [Nat.xor_assoc] using this
        exact h x hx (this ▸ hy)

variable {P : Type*} [AddCommGroup P]

/-- C2's soundness: a sum ⟨a, b⟩ the checker certifies, under any bilinear pairing, is at every flip a
    combination, with flip-independent coefficients, of nontrivial characters only. -/
theorem check_sound {prog : List Instr} {a b : ℕ} (h : check prog a b = .ok true) (I : Interp R)
    (hI : ∀ k (hk : k < prog.length), I.Parity k prog[k]) (pair : R →+ R →+ P) :
    ∃ (T : Finset ℕ) (c : ℕ → P), 0 ∉ T ∧ ∀ σ, Signs σ →
      pair ((values I σ prog).getD a 0) ((values I σ prog).getD b 0) = ∑ χ ∈ T, sgn σ χ • c χ := by
  obtain ⟨st, pa, pb, hst, hpa, hpb, h0⟩ := check_expand h
  have hinv := run_sound I prog inv_nil (by simpa using hI) hst
  obtain ⟨c, hc⟩ := has_bil pair (hinv.has_arg hpa) (hinv.has_arg hpb)
  exact ⟨_, c, h0, hc⟩

lemma sum_sgn_flipSet {χ N : ℕ} (h0 : χ ≠ 0) (hχ : χ < 2 ^ N) :
    ∑ A ∈ (range N).powerset, sgn (flipSet A) χ = 0 := by
  obtain ⟨i, hi⟩ := Nat.exists_testBit_of_ne_zero h0
  have hiN : i < N := by
    by_contra h
    simp [Nat.testBit_eq_false_of_lt (lt_of_lt_of_le hχ (Nat.pow_le_pow_right (by norm_num) (not_lt.mp h)))] at hi
  have hib : i ∈ bits χ := mem_bits.mpr hi
  have flip : ∀ A : Finset ℕ, sgn (flipSet (symmDiff A {i})) χ = -sgn (flipSet A) χ := by
    intro A
    rw [sgn, sgn, ← mul_prod_erase _ _ hib, ← mul_prod_erase _ _ hib, ← neg_mul]
    congr 1
    · by_cases h : i ∈ A <;> simp [flipSet, h, mem_symmDiff]
    · exact prod_congr rfl fun j hj => by
        have : j ≠ i := ne_of_mem_erase hj
        by_cases h : j ∈ A <;> simp [flipSet, h, mem_symmDiff, this]
  refine sum_involution (fun A _ => symmDiff A {i}) (fun A _ => by rw [flip]; ring) (fun A _ _ e => ?_)
    (fun A hA => ?_) (fun A _ => by simp [symmDiff_symmDiff_cancel_right])
  · have := congrArg (i ∈ ·) e
    by_cases h : i ∈ A <;> simp [mem_symmDiff, h] at this
  · rw [mem_powerset] at hA ⊢
    intro j hj
    rcases mem_symmDiff.mp hj with ⟨hj, _⟩ | ⟨hj, _⟩
    · exact hA hj
    · rw [mem_singleton.mp hj]; exact mem_range.mpr hiN

/-- The average of a certified sum over the flips of every generator below `N` (all the program's) is zero. -/
theorem check_average {prog : List Instr} {a b : ℕ} (h : check prog a b = .ok true) (I : Interp R)
    (hI : ∀ k (hk : k < prog.length), I.Parity k prog[k]) (pair : R →+ R →+ P) {N : ℕ}
    (hN : ∀ p, Instr.gen p ∈ prog → p < N) :
    ∑ A ∈ (range N).powerset,
      pair ((values I (flipSet A) prog).getD a 0) ((values I (flipSet A) prog).getD b 0) = 0 := by
  obtain ⟨st, pa, pb, hst, hpa, hpb, h0⟩ := check_expand h
  have hinv := run_sound I prog inv_nil (by simpa using hI) hst
  have hbelow := run_below prog (st := []) (fun i χ hχ => by simp [supportAt] at hχ) hN hst
  obtain ⟨c, hc⟩ := has_bil pair (hinv.has_arg hpa) (hinv.has_arg hpb)
  rw [sum_congr rfl fun A _ => hc _ (signs_flipSet A), sum_comm]
  refine sum_eq_zero fun χ hχ => ?_
  rw [← sum_smul, sum_sgn_flipSet (fun e => h0 (e ▸ hχ)), zero_smul]
  simp only [sumsetF, mem_image, mem_product, List.mem_toFinset, Prod.exists] at hχ
  obtain ⟨x, y, ⟨hx, hy⟩, rfl⟩ := hχ
  exact Nat.xor_lt_two_pow (below_polySupport hbelow pa x hx) (below_polySupport hbelow pb y hy)

/-- `I` with generator instruction `k = .gen p`'s init multiplied by `τ p`: the init moved by a flip. -/
def Interp.flip (I : Interp R) (prog : List Instr) (τ : ℕ → ℤ) : Interp R :=
  { I with gen := fun k => match prog[k]? with
      | some (.gen p) => τ p • I.gen k
      | _ => I.gen k }

lemma values_length (I : Interp R) (σ : ℕ → ℤ) (prog : List Instr) (vs : List R) :
    (values I σ prog vs).length = vs.length + prog.length := by
  induction prog generalizing vs with
  | nil => simp [values]
  | cons ins prog ih =>
    simp only [values, List.foldl_cons] at ih ⊢
    rw [ih]
    simp
    omega

/-- Flipping the init is flipping the signs: the program is equivariant. -/
lemma values_flip (I : Interp R) (prog : List Instr) (σ τ : ℕ → ℤ) :
    values (I.flip prog τ) σ prog = values I (fun i => σ i * τ i) prog := by
  suffices h : ∀ n, values (I.flip prog τ) σ (prog.take n) = values I (fun i => σ i * τ i) (prog.take n) by
    simpa using h prog.length
  intro n
  induction n with
  | zero => simp [values]
  | succ n ih =>
    rw [List.take_add_one]
    cases hn : prog[n]? with
    | none => simpa using ih
    | some ins =>
      have hlen : n < prog.length := (List.getElem?_eq_some_iff.mp hn).1
      have hl := values_length I (fun i => σ i * τ i) (prog.take n) []
      simp only [List.length_nil, List.length_take, zero_add, min_eq_left hlen.le] at hl
      simp only [values, Option.toList_some, List.foldl_append, List.foldl_cons, List.foldl_nil] at ih hl ⊢
      rw [ih]
      generalize List.foldl _ [] (List.take n prog) = vs at hl ⊢
      congr 2
      cases ins <;> simp [value, Interp.flip, hl, hn, mul_smul]

end Program

section Expectation

open MeasureTheory

variable {R : Type*} [CommRing R] [Algebra ℚ R] {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- A certified sum has expectation zero under any init law the flips of the generators below `N` preserve. -/
theorem check_expectation {prog : List Instr} {a b : ℕ} (h : check prog a b = .ok true) (pair : R →+ R →+ E)
    {N : ℕ} (hN : ∀ p, Instr.gen p ∈ prog → p < N) {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω)
    (I : Ω → Interp R) (hI : ∀ ω k (hk : k < prog.length), (I ω).Parity k prog[k])
    (φ : Finset ℕ → Ω ≃ᵐ Ω) (hφ : ∀ A, MeasurePreserving (φ A) μ μ)
    (hflip : ∀ A ⊆ range N, ∀ ω, I (φ A ω) = (I ω).flip prog (flipSet A))
    (hint : Integrable (fun ω => pair ((values (I ω) 1 prog).getD a 0) ((values (I ω) 1 prog).getD b 0)) μ) :
    ∫ ω, pair ((values (I ω) 1 prog).getD a 0) ((values (I ω) 1 prog).getD b 0) ∂μ = 0 := by
  set S : (ℕ → ℤ) → Ω → E := fun σ ω => pair ((values (I ω) σ prog).getD a 0) ((values (I ω) σ prog).getD b 0)
  have comp : ∀ A ⊆ range N, ∀ ω, S 1 (φ A ω) = S (flipSet A) ω := fun A hA ω => by
    simp [S, hflip A hA, values_flip]
  have key : ∀ A ∈ (range N).powerset, ∫ ω, S (flipSet A) ω ∂μ = ∫ ω, S 1 ω ∂μ := fun A hA => by
    rw [← (hφ A).integral_comp' (S 1)]
    exact integral_congr_ae (Filter.Eventually.of_forall fun ω => (comp A (mem_powerset.mp hA) ω).symm)
  have hintA : ∀ A ∈ (range N).powerset, Integrable (S (flipSet A)) μ := fun A hA => by
    have := ((hφ A).integrable_comp_emb (φ A).measurableEmbedding).mpr hint
    exact this.congr (Filter.Eventually.of_forall fun ω => comp A (mem_powerset.mp hA) ω)
  have hsum : ∑ A ∈ (range N).powerset, ∫ ω, S (flipSet A) ω ∂μ = 0 := by
    rw [← integral_finsetSum _ hintA]
    have : (fun ω => ∑ A ∈ (range N).powerset, S (flipSet A) ω) = 0 :=
      funext fun ω => check_average h (I ω) (hI ω) pair hN
    rw [this]
    exact integral_zero Ω E
  rw [sum_congr rfl key, sum_const, card_powerset, card_range, ← Nat.cast_smul_eq_nsmul ℝ] at hsum
  exact (smul_eq_zero.mp hsum).resolve_left (by positivity)

end Expectation

end TensorEngine.Core.Support
