/- Soundness of the lineage check (`Core/Lineage.lean`). Strict (`strict_sound`): every summand flipping alone under
   an admissible mask whose flip preserves the law makes the second moment of the sum the sum of the summands'
   (`Orthogonal.blocks_orthogonal`). Diluted (`diluted_sound`): with pools held fixed for parity, the sum's second
   moment is at most `2nV + 4n²C/m` where every summand's second moment is at most `V` and recomputing the pools after
   any passing flip moves each summand by a half change of mean square at most `C/m` (the stated premise, which carries
   all aliasing through pools; instance: `tanhPool_diluted`). Graph (`expand_val`, `graph_strict_sound`,
   `graph_diluted_sound`): substitution keeps a cell's value at every source assignment, so the check of the expanded
   row speaks of the graph's own summands, an entry read through `key` leaves by several cells included
   (`shared_refused`, `fanned_ok`). Gaussian instance: `gaussian_halves` (one standard Gaussian source read at two
   disjoint halves, through `Ops.contract`). Trusted: that the graph and the sources are the model's, and the pool
   values and counts. -/
import Mathlib.Probability.Independence.Integration
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import TensorEngine.Core.Lineage
import TensorEngine.Proofs.Core.Orthogonal
import TensorEngine.Proofs.Core.SliceParity
import TensorEngine.Proofs.GaussMoments
import TensorEngine.Proofs.Programs.Gauss

noncomputable section

namespace TensorEngine.Core.Lineage

open MeasureTheory ProbabilityTheory TensorEngine.Programs
open TensorEngine.Core.Interval (Parity)
open TensorEngine.Core.Term (PR pr_add pr_mul pr_odd_fn)
open Finset

variable {K : Type} [DecidableEq K] {n : ℕ}

structure Env where
  fixed : ℕ → ℝ
  oddFn : ℕ → ℝ → ℝ
  anyFn : ℕ → ℝ → ℝ
  oddLaw : ∀ k x, oddFn k (-x) = -oddFn k x

def Term.val (e : Env) (z : ℕ → ℝ) (w : K → ℝ) : Term K → ℝ
  | .key a => w a
  | .fixed k => e.fixed k
  | .pool k _ => z k
  | .add x y => x.val e z w + y.val e z w
  | .mul x y => x.val e z w * y.val e z w
  | .oddFn k x => e.oddFn k (x.val e z w)
  | .anyFn k x => e.anyFn k (x.val e z w)

def flip (s : List K) (w : K → ℝ) (a : K) : ℝ :=
  if a ∈ s then -w a else w a

lemma invol (s : List K) : Function.Involutive (flip s) := by
  intro w
  funext a
  by_cases h : a ∈ s <;> simp [flip, h]

lemma commute (s t : List K) : Function.Commute (flip s) (flip t) := by
  intro w
  funext a
  by_cases hs : a ∈ s <;> by_cases ht : a ∈ t <;> simp [flip, hs, ht]

private lemma rel_any (f : ℝ → ℝ) {p : Parity} {a b : ℝ}
    (h : PR (-1) p a b) : PR (-1) p.apply (f a) (f b) := by
  cases p <;> simp_all [PR, Parity.apply]

lemma par_sound (t : Term K) (e : Env) (s : List K) (w : K → ℝ)
    (m : ℕ) (z z' : ℕ → ℝ) (hz : 0 < m → z' = z) :
    PR (-1) (t.par m s) (t.val e z w) (t.val e z' (flip s w)) := by
  induction t with
  | key a =>
    by_cases h : a ∈ s <;> simp [Term.par, Term.val, flip, h, PR]
  | fixed k => rfl
  | pool k c =>
    by_cases h : 0 < m ∧ m ≤ c
    · simp [Term.par, Term.val, h, hz h.1, PR]
    · simp [Term.par, h, PR]
  | add x y hx hy => exact pr_add hx hy
  | mul x y hx hy => exact pr_mul (Or.inr rfl) hx hy
  | oddFn k x hx => exact pr_odd_fn (e.oddLaw k) (Or.inr rfl) hx
  | anyFn k x hx => exact rel_any (e.anyFn k) hx

def Row.Law (r : Row K n) (data : Bool) (μ : Measure (K → ℝ)) : Prop :=
  ∀ s : List K, (∀ a ∈ s, allowed data (r.src a) = true) →
    MeasurePreserving (flip s) μ μ

theorem gaussian_law [Fintype K] (r : Row K n) (data : Bool) :
    r.Law data (stdG K) := by
  intro s _
  refine measurePreserving_pi (ι := K)
    (f := fun (a : K) (x : ℝ) => if a ∈ s then -x else x)
    (fun _ => gaussianReal 0 1) (fun _ => gaussianReal 0 1) fun a => ?_
  by_cases h : a ∈ s
  · simp only [h, ↓reduceIte]
    exact ⟨measurable_neg, by rw [gaussianReal_map_neg, neg_zero]⟩
  · simp only [h, ↓reduceIte]
    exact MeasurePreserving.id _

variable {r : Row K n} {data : Bool} {m : ℕ} {μ : Measure (K → ℝ)}

lemma masks : r.check data m = true ↔
    (0 < n ∧ (m = 0 ∨ n ≤ m)) ∧
    ∀ i, ∃ s ∈ r.candidates i, r.pass data m i s = true := by
  simp only [Row.check, Bool.and_eq_true, decide_eq_true_eq,
    List.all_eq_true, List.mem_finRange, true_implies, List.any_eq_true]

lemma at_mask (hl : r.Law data μ) {i : Fin n} {s : List K}
    (hs : r.pass data m i s = true) :
    MeasurePreserving (flip s) μ μ ∧
      ∀ j, (r.term j).par m s = if i = j then .odd else .even := by
  simp only [Row.pass, Bool.and_eq_true, List.all_eq_true, List.mem_finRange,
    true_implies, decide_eq_true_eq] at hs
  exact ⟨hl s hs.1, hs.2⟩

def Row.out (r : Row K n) (e : Env) (z : (K → ℝ) → ℕ → ℝ)
    (j : Fin n) (w : K → ℝ) : ℝ := (r.term j).val e (z w) w

theorem strict_sound (hc : r.check data 0 = true) (hl : r.Law data μ)
    (e : Env) (z : (K → ℝ) → ℕ → ℝ)
    (hp_L : ∀ j, MemLp (r.out e z j) 2 μ) :
    ∫ w, (∑ j, r.out e z j w)^2 ∂μ =
      ∑ j, ∫ w, (r.out e z j w)^2 ∂μ := by
  refine Orthogonal.blocks_orthogonal (fun j _ => hp_L j) ?_
  intro i _
  obtain ⟨s, _, hs⟩ := (masks.mp hc).2 i
  obtain ⟨hmp, hp⟩ := at_mask hl hs
  have h (j : Fin n) (w : K → ℝ) :=
    par_sound (r.term j) e s w 0 (z w) (z (flip s w)) (by simp)
  refine ⟨flip s, hmp, invol s, ?_, ?_⟩
  · intro w
    simpa only [hp i, eq_self_iff_true, ↓reduceIte, PR, neg_one_mul, Row.out] using h i w
  · intro j hj w
    have hji : ¬i = j := Ne.symm hj
    simpa only [hp j, hji, ↓reduceIte, PR, Row.out] using h j w

section Projection

variable {Ω : Type} [MeasurableSpace Ω] {ν : Measure Ω}
variable {σ τ : Ω → Ω} {x y : Ω → ℝ}

def anti (σ : Ω → Ω) (x : Ω → ℝ) (w : Ω) : ℝ :=
  (1/2 : ℝ) * (x w - x (σ w))

lemma anti_L (h : MeasurePreserving σ ν ν) (hx : MemLp x 2 ν) :
    MemLp (anti σ x) 2 ν :=
  (hx.sub (hx.comp_measurePreserving h)).const_mul (1/2 : ℝ)

omit [MeasurableSpace Ω] in
lemma anti_odd (h : Function.Involutive σ) (x : Ω → ℝ) (w : Ω) :
    anti σ x (σ w) = -anti σ x w := by
  unfold anti
  rw [h w]
  ring

omit [MeasurableSpace Ω] in
lemma anti_comm (h : Function.Commute σ τ) (x : Ω → ℝ) :
    anti σ (anti τ x) = anti τ (anti σ x) := by
  funext w
  unfold anti
  rw [h w]
  ring

lemma project (h : MeasurePreserving σ ν ν) (hi : Function.Involutive σ)
    (hx : MemLp x 2 ν) (hy : MemLp y 2 ν) (ho : ∀ w, y (σ w) = -y w) :
    ∫ w, x w * y w ∂ν = ∫ w, anti σ x w * y w ∂ν := by
  let f : Ω ≃ᵐ Ω := ⟨hi.toPerm σ, h.measurable, h.measurable⟩
  have eq : ∫ w, x (σ w) * y (σ w) ∂ν = ∫ w, x w * y w ∂ν :=
    (h.integral_comp' (f := f) (fun w => x w * y w) :)
  simp only [ho, mul_neg, integral_neg] at eq
  have pt (w : Ω) :
      anti σ x w * y w = (1/2 : ℝ) * (x w * y w - x (σ w) * y w) := by
    unfold anti
    ring
  simp_rw [pt]
  have hs := integral_sub (μ := ν) (f := fun w => x w * y w) (g := fun w => x (σ w) * y w)
    (hx.integrable_mul hy) ((hx.comp_measurePreserving h).integrable_mul hy)
  rw [integral_const_mul, hs]
  linarith

lemma twice (hx : MemLp x 2 ν) (hy : MemLp y 2 ν) :
    2 * (∫ w, x w * y w ∂ν) ≤ (∫ w, x w ^ 2 ∂ν) + ∫ w, y w ^ 2 ∂ν := by
  rw [← integral_const_mul, ← integral_add hx.integrable_sq hy.integrable_sq]
  refine integral_mono ((hx.integrable_mul hy).const_mul _)
    (hx.integrable_sq.add hy.integrable_sq) ?_
  intro w
  change 2 * (x w * y w) ≤ x w ^ 2 + y w ^ 2
  nlinarith [sq_nonneg (x w - y w)]

lemma anti_le (h : MeasurePreserving σ ν ν) (hi : Function.Involutive σ)
    (hx : MemLp x 2 ν) :
    ∫ w, anti σ x w ^ 2 ∂ν ≤ ∫ w, x w ^ 2 ∂ν := by
  have ht := twice hx (anti_L h hx)
  rw [project h hi hx (anti_L h hx) (anti_odd hi x)] at ht
  simp only [← sq] at ht
  linarith

lemma offdiag (hs : MeasurePreserving σ ν ν) (ht : MeasurePreserving τ ν ν)
    (si : Function.Involutive σ) (ti : Function.Involutive τ) (st : Function.Commute σ τ)
    (hx : MemLp x 2 ν) (hy : MemLp y 2 ν) {ρ : ℝ}
    (hxt : ∫ w, anti τ x w ^ 2 ∂ν ≤ ρ) (hys : ∫ w, anti σ y w ^ 2 ∂ν ≤ ρ) :
    ∫ w, anti σ x w * anti τ y w ∂ν ≤ ρ := by
  have ha := anti_L hs hx
  have hb := anti_L ht hy
  have ho (w : Ω) : anti τ (anti σ x) (σ w) = -anti τ (anti σ x) w := by
    rw [← anti_comm st]
    exact anti_odd si _ _
  rw [project ht ti ha hb (anti_odd ti y)]
  have swap (w : Ω) : anti τ (anti σ x) w * anti τ y w =
      anti τ y w * anti τ (anti σ x) w := mul_comm _ _
  simp_rw [swap]
  rw [project hs si hb (anti_L ht ha) ho]
  have h1 := anti_le ht ti (anti_L hs hy)
  have h2 := anti_le hs si (anti_L ht hx)
  rw [← anti_comm st] at h1
  rw [anti_comm st] at h2
  linarith [twice (anti_L hs hb) (anti_L ht ha)]

theorem aggregate (A R : Fin n → Ω → ℝ) (hA : ∀ i, MemLp (A i) 2 ν)
    (hR : ∀ i, MemLp (R i) 2 ν) {V ρ : ℝ} (hn : 0 ≤ ρ)
    (hd : ∀ i, ∫ w, A i w ^ 2 ∂ν ≤ V)
    (ho : ∀ i j, i ≠ j → ∫ w, A i w * A j w ∂ν ≤ ρ)
    (hr : ∀ i, ∫ w, R i w ^ 2 ∂ν ≤ ρ) :
    ∫ w, (∑ i, (A i w + R i w)) ^ 2 ∂ν ≤
      2 * (n : ℝ) * V + 4 * (n : ℝ)^2 * ρ := by
  have hpair (i j : Fin n) :
      ∫ w, A i w * A j w ∂ν ≤ (if i = j then V else 0) + ρ := by
    by_cases hij : i = j
    · subst j
      simp only [↓reduceIte]
      have h2 : ∫ w, A i w * A i w ∂ν = ∫ w, A i w ^ 2 ∂ν := by simp only [sq]
      linarith [hd i]
    · simpa [hij] using ho i j hij
  have ha : ∫ w, (∑ i, A i w)^2 ∂ν ≤ (n : ℝ) * V + (n : ℝ)^2 * ρ := by
    have he (w : Ω) : (∑ i, A i w)^2 = ∑ i, ∑ j, A i w * A j w := by
      rw [sq, sum_mul_sum]
    simp_rw [he]
    rw [integral_finsetSum (f := fun i w => ∑ j, A i w * A j w) univ fun i _ =>
      integrable_finsetSum (f := fun j w => A i w * A j w) univ fun j _ => (hA i).integrable_mul (hA j)]
    calc
      _ ≤ ∑ i : Fin n, ∑ j : Fin n, ((if i = j then V else 0) + ρ) := by
        refine sum_le_sum fun i _ => ?_
        rw [integral_finsetSum (f := fun j w => A i w * A j w) univ fun j _ => (hA i).integrable_mul (hA j)]
        exact sum_le_sum fun j _ => hpair i j
      _ = _ := by
        simp [sum_add_distrib, sum_ite_eq]
        ring
  have hr' : ∫ w, (∑ i, R i w)^2 ∂ν ≤ (n : ℝ)^2 * ρ := by
    refine (Orthogonal.block_second_moment (s := univ) (T := R) (fun i _ => hR i)).trans ?_
    have hsum : (∑ i, ∫ w, R i w^2 ∂ν) ≤ ∑ _ : Fin n, ρ :=
      sum_le_sum fun i _ => hr i
    simpa [sq, mul_assoc] using mul_le_mul_of_nonneg_left hsum (Nat.cast_nonneg (α := ℝ) n)
  have a : MemLp (fun w => ∑ i, A i w) 2 ν :=
    memLp_finsetSum (f := A) _ fun i _ => hA i
  have b : MemLp (fun w => ∑ i, R i w) 2 ν :=
    memLp_finsetSum (f := R) _ fun i _ => hR i
  simp_rw [sum_add_distrib]
  have lhs : Integrable (fun w => ((∑ i, A i w) + ∑ i, R i w)^2) ν :=
    (a.add b).integrable_sq
  calc
    _ ≤ ∫ w, (2 : ℝ) * ((∑ i, A i w)^2 + (∑ i, R i w)^2) ∂ν := by
      refine integral_mono lhs ((a.integrable_sq.add b.integrable_sq).const_mul _) ?_
      intro w
      change ((∑ i, A i w) + ∑ i, R i w)^2 ≤ 2 * ((∑ i, A i w)^2 + (∑ i, R i w)^2)
      nlinarith [sq_nonneg ((∑ i, A i w) - ∑ i, R i w)]
    _ ≤ _ := by
      rw [integral_const_mul, integral_add a.integrable_sq b.integrable_sq]
      linarith

end Projection

def Row.change (r : Row K n) (e : Env) (z : (K → ℝ) → ℕ → ℝ)
    (s : List K) (j : Fin n) (w : K → ℝ) : ℝ :=
  (1/2 : ℝ) * ((r.term j).val e (z (flip s w)) w - r.out e z j w)

theorem diluted_sound (hc : r.check data m = true) (hm : 0 < m) (hl : r.Law data μ)
    (e : Env) (z : (K → ℝ) → ℕ → ℝ) {V C : ℝ} (hC : 0 ≤ C)
    (hp_L : ∀ j, MemLp (r.out e z j) 2 μ)
    (hp_V : ∀ j, ∫ w, r.out e z j w ^ 2 ∂μ ≤ V)
    (hp_cut : ∀ i s, s ∈ r.candidates i → r.pass data m i s = true →
      ∀ j, ∫ w, r.change e z s j w ^ 2 ∂μ ≤ C / m) :
    n ≤ m ∧ (∫ w, (∑ j, r.out e z j w)^2 ∂μ) ≤
      2 * (n : ℝ) * V + 4 * (n : ℝ)^2 * (C / m) := by
  obtain ⟨hg, hw⟩ := masks.mp hc
  refine ⟨hg.2.resolve_left (Nat.ne_of_gt hm), ?_⟩
  let s := fun i => Classical.choose (hw i)
  have hs (i) : s i ∈ r.candidates i ∧ r.pass data m i (s i) = true :=
    Classical.choose_spec (hw i)
  let X := r.out e z
  let A := fun i => anti (flip (s i)) (X i)
  let R := fun i w => X i w - A i w
  have mp (i) := (at_mask hl (hs i).2).1
  have hA (i) : MemLp (A i) 2 μ := anti_L (mp i) (hp_L i)
  have hR (i) : MemLp (R i) 2 μ := (hp_L i).sub (hA i)
  have cut (i j) := hp_cut i (s i) (hs i).1 (hs i).2 j
  have hp (i j : Fin n) (w : K → ℝ) :
      PR (-1) (if i = j then .odd else .even)
        ((r.term j).val e (z (flip (s i) w)) w)
        ((r.term j).val e (z (flip (s i) w)) (flip (s i) w)) := by
    have h := par_sound (r.term j) e (s i) w m (z (flip (s i) w))
      (z (flip (s i) w)) (fun _ => rfl)
    rw [(at_mask hl (hs i).2).2 j] at h
    exact h
  have cross (i j) (hij : i ≠ j) :
      ∫ w, anti (flip (s i)) (X j) w ^ 2 ∂μ ≤ C / m := by
    have he (w : K → ℝ) : anti (flip (s i)) (X j) w = -r.change e z (s i) j w := by
      have hh := hp i j w
      simp only [hij, ↓reduceIte, PR] at hh
      unfold anti Row.change X Row.out
      rw [hh]
      ring
    simp_rw [he, neg_sq]
    exact cut i j
  have rem (i) : ∫ w, R i w ^ 2 ∂μ ≤ C / m := by
    have he (w : K → ℝ) : R i w = -r.change e z (s i) i w := by
      have hh := hp i i w
      simp only [PR, neg_one_mul] at hh
      unfold R A anti Row.change X Row.out
      rw [hh]
      ring
    simp_rw [he, neg_sq]
    exact cut i i
  have off (i j) (hij : i ≠ j) : ∫ w, A i w * A j w ∂μ ≤ C / m :=
    offdiag (mp i) (mp j) (invol _) (invol _) (commute _ _)
      (hp_L i) (hp_L j) (cross j i hij.symm) (cross i j hij)
  have diag (i) : ∫ w, A i w ^ 2 ∂μ ≤ V :=
    (anti_le (mp i) (invol _) (hp_L i)).trans (hp_V i)
  have h := aggregate A R hA hR (div_nonneg hC (Nat.cast_nonneg m)) diag off rem
  have he (i w) : A i w + R i w = r.out e z i w := by
    change A i w + (X i w - A i w) = X i w
    ring
  simp_rw [he] at h
  exact h

theorem contract_sound {q k : ℕ} (hc : r.check data 0 = true)
    (hl : r.Law data μ) (e : Env) (z : (K → ℝ) → ℕ → ℝ)
    (a : (K → ℝ) → Fin q → Fin n → ℝ) (b : (K → ℝ) → Fin k → Fin n → ℝ)
    (u : Fin q) (v : Fin k) (factor : ℝ)
    (hd_bind : ∀ i w, r.out e z i w = a w u i * b w v i)
    (hp_L : ∀ i, MemLp (fun w => a w u i * b w v i) 2 μ) :
    ∫ w, (Ops.contract factor (a w) (b w) u v)^2 ∂μ =
      (∑ i, ∫ w, (a w u i * b w v i)^2 ∂μ) * factor^2 := by
  have hm (i) : MemLp (r.out e z i) 2 μ := by
    rw [funext (hd_bind i)]
    exact hp_L i
  have h := strict_sound hc hl e z hm
  simp_rw [hd_bind] at h
  simp only [Ops.contract_apply, mul_pow, integral_mul_const]
  simp only [mul_pow] at h
  rw [h]

theorem own_ok (a : Fin n → K) (b : Fin n → Term K)
    (hn : 0 < n) (hm : m = 0 ∨ n ≤ m)
    (ha : Function.Injective a)
    (ht : ∀ j, r.term j = .mul (.key (a j)) (b j))
    (hs : ∀ i, allowed data (r.src (a i)) = true)
    (hb : ∀ i j, (b j).par m [a i] = .even) :
    r.check data m = true := by
  refine masks.mpr ⟨⟨hn, hm⟩, fun i => ⟨[a i], ?_, ?_⟩⟩
  · simp [Row.candidates, ht, Term.keys]
  · simp only [Row.pass, Bool.and_eq_true, List.all_eq_true, List.mem_finRange,
      true_implies, decide_eq_true_eq]
    refine ⟨by simpa using hs i, ?_⟩
    intro j
    by_cases h : i = j
    · subst j
      simp [ht, Term.par, hb, Parity.mul]
    · have hne : a j ≠ a i := fun he => h (ha he).symm
      simp [ht, Term.par, hb, Parity.mul, h, hne]

theorem square_refused (i : Fin n) (a : K)
    (ht : r.term i = .mul (.key a) (.key a)) (d : Bool) (fan : ℕ) :
    r.check d fan ≠ true := by
  intro ok
  obtain ⟨s, _, h⟩ := (masks.mp ok).2 i
  simp only [Row.pass, Bool.and_eq_true, List.all_eq_true,
    List.mem_finRange, true_implies, decide_eq_true_eq] at h
  have hh := h.2 i
  by_cases hx : a ∈ s <;> simp [ht, Term.par, hx, Parity.mul] at hh

def singlePool (n : ℕ) : Row (Fin n) n where
  src := fun _ => .draw
  term := fun i => .mul (.key i) (.pool 0 n)

theorem singlePool_ok (hn : 0 < n) : (singlePool n).check false n = true := by
  refine own_ok (r := singlePool n) (data := false) (m := n)
    (fun i => i) (fun _ => .pool 0 n) hn (Or.inr le_rfl)
    ?_ (fun _ => rfl) (fun _ => rfl) ?_
  · intro i j h
    exact h
  · intro i j
    simp [Term.par, hn]

def halves (n : ℕ) (src : Source) : Row (Bool × Fin n) n where
  src := fun _ => src
  term := fun i => .mul (.key (false, i)) (.key (true, i))

theorem halves_ok (hn : 0 < n) (src : Source) (d : Bool)
    (hs : allowed d src = true) : (halves n src).check d 0 = true := by
  refine own_ok (r := halves n src) (data := d) (m := 0)
    (fun i => (false, i)) (fun i => .key (true, i)) hn (Or.inl rfl)
    ?_ (fun _ => rfl) (fun _ => hs) ?_
  · intro i j h
    exact congrArg Prod.snd h
  · intro i j
    simp [Term.par]

omit [DecidableEq K] in
private lemma coord_sq [Fintype K] (i : K) :
    ∫ w, w i ^ 2 ∂stdG K = 1 := by
  have h := integral_map (μ := stdG K) (φ := fun w : K → ℝ => w i)
    (f := fun x : ℝ => x ^ 2) (measurable_pi_apply i).aemeasurable
    (measurable_id.pow_const 2).aestronglyMeasurable
  rw [map_coord] at h
  exact h.symm.trans TensorEngine.integral_sq_std

omit [DecidableEq K] in
private lemma pair_sq [Fintype K] {a b : K} (h : a ≠ b) :
    MemLp (fun w : K → ℝ => w a * w b) 2 (stdG K) ∧
    ∫ w, (w a * w b)^2 ∂stdG K = 1 := by
  have hi : iIndepFun (fun i (w : K → ℝ) => w i) (stdG K) :=
    iIndepFun_pi (X := fun _ (x : ℝ) => x) (fun _ => aemeasurable_id)
  have h2 : IndepFun (fun w : K → ℝ => w a ^ 2) (fun w => w b ^ 2) (stdG K) :=
    (hi.indepFun h).comp (φ := fun x : ℝ => x^2) (ψ := fun x : ℝ => x^2)
      (measurable_id.pow_const 2) (measurable_id.pow_const 2)
  have ha := (memLp_coord a).integrable_sq
  have hb := (memLp_coord b).integrable_sq
  constructor
  · refine (memLp_two_iff_integrable_sq
      ((measurable_pi_apply a).mul (measurable_pi_apply b)).aestronglyMeasurable).mpr ?_
    simp only [mul_pow]
    exact h2.integrable_mul ha hb
  · simp only [mul_pow]
    rw [h2.integral_fun_mul_eq_mul_integral ha.aestronglyMeasurable hb.aestronglyMeasurable,
      coord_sq, coord_sq, one_mul]

def plain : Env where
  fixed := fun _ => 1
  oddFn := fun _ x => x
  anyFn := fun _ x => x
  oddLaw := fun _ _ => rfl

theorem gaussian_halves (hn : 0 < n) (factor : ℝ) :
    ∫ w, (Ops.contract factor (fun _ : Fin 1 => fun i => w (false, i))
      (fun _ : Fin 1 => fun i => w (true, i)) 0 0)^2 ∂stdG (Bool × Fin n) =
        (n : ℝ) * factor^2 := by
  have H (i : Fin n) := pair_sq (a := (false, i)) (b := (true, i)) (by simp)
  have h := contract_sound (halves_ok hn .draw false rfl) (gaussian_law _ _)
    plain (fun _ _ => 0)
    (fun w (_ : Fin 1) i => w (false, i)) (fun w (_ : Fin 1) i => w (true, i))
    0 0 factor (fun _ _ => rfl) (fun i => (H i).1)
  have hg (i : Fin n) := (H i).2
  simpa only [hg, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one] using h

/-- A diluted read under the Gaussian law: summand `j` is `tanh w_j` times the pool `(1/n) Σ_k tanh w_k`, which every
    summand reads. -/
def tanhPool (n : ℕ) : Row (Fin n) n where
  src := fun _ => .draw
  term := fun j => .mul (.oddFn 0 (.key j)) (.pool 0 n)

def tanhEnv : Env where
  fixed := fun _ => 0
  oddFn := fun _ x => Real.tanh x
  anyFn := fun _ x => x
  oddLaw := fun _ x => Real.tanh_neg x

def poolOf (w : Fin n → ℝ) : ℝ := (∑ k, Real.tanh (w k)) / n

theorem tanhPool_ok (hn : 0 < n) : (tanhPool n).check false n = true := by
  refine masks.mpr ⟨⟨hn, Or.inr le_rfl⟩, fun i => ⟨[i], ?_, ?_⟩⟩
  · simp [Row.candidates, tanhPool, Term.keys]
  · simp only [Row.pass, Bool.and_eq_true, List.all_eq_true, List.mem_finRange, true_implies, decide_eq_true_eq]
    refine ⟨by simp [tanhPool, allowed], fun j => ?_⟩
    by_cases h : i = j
    · subst j
      simp [tanhPool, Term.par, hn, Parity.mul]
    · have hne : j ≠ i := Ne.symm h
      simp [tanhPool, Term.par, hn, Parity.mul, h, hne]

private lemma flip_pool (i : Fin n) (w : Fin n → ℝ) :
    poolOf (flip [i] w) - poolOf w = -2 * Real.tanh (w i) / n := by
  have hs : ∑ k, Real.tanh (flip [i] w k) - ∑ k, Real.tanh (w k) = -2 * Real.tanh (w i) := by
    rw [← sum_sub_distrib, sum_eq_single i]
    · simp [flip, Real.tanh_neg]
      ring
    · intro k _ hk
      simp [flip, hk]
    · simp
  unfold poolOf
  rw [← sub_div, hs]

/-- `diluted_sound` at a Gaussian instance whose pool every summand reads: the sum's second moment is at most `6n`,
    where the coherent bound is `n²`. -/
theorem tanhPool_diluted (hn : 0 < n) :
    ∫ w, (∑ j, Real.tanh (w j) * poolOf w)^2 ∂stdG (Fin n) ≤ 6 * n := by
  have hpos : (0 : ℝ) < n := Nat.cast_pos.mpr hn
  have hone : (1 : ℝ) ≤ n := Nat.one_le_cast.mpr hn
  have ht (x : ℝ) : |Real.tanh x| ≤ 1 := (Real.abs_tanh_lt_one x).le
  have hz (w : Fin n → ℝ) : |poolOf w| ≤ 1 := by
    unfold poolOf
    rw [abs_div, abs_of_pos hpos, div_le_one hpos]
    calc |∑ k, Real.tanh (w k)| ≤ ∑ k, |Real.tanh (w k)| := abs_sum_le_sum_abs _ _
      _ ≤ ∑ _k : Fin n, (1 : ℝ) := sum_le_sum fun k _ => ht (w k)
      _ = n := by simp
  have hX (j : Fin n) (w : Fin n → ℝ) : |Real.tanh (w j) * poolOf w| ≤ 1 := by
    rw [abs_mul]
    simpa using mul_le_mul (ht (w j)) (hz w) (abs_nonneg _) zero_le_one
  have hc (j : Fin n) : Continuous fun w : Fin n → ℝ => Real.tanh (w j) * poolOf w := by
    unfold poolOf
    exact (continuous_tanh'.comp (continuous_apply j)).mul
      ((continuous_finsetSum _ fun k _ => continuous_tanh'.comp (continuous_apply k)).div_const _)
  have hsq (f : (Fin n → ℝ) → ℝ) (b : ℝ) (hf : Integrable (fun _ : Fin n → ℝ => b) (stdG (Fin n)))
      (h : ∀ w, f w ^ 2 ≤ b) : ∫ w, f w ^ 2 ∂stdG (Fin n) ≤ b := by
    calc ∫ w, f w ^ 2 ∂stdG (Fin n) ≤ ∫ _w, b ∂stdG (Fin n) :=
          integral_mono_of_nonneg (ae_of_all _ fun _ => sq_nonneg _) hf (ae_of_all _ h)
      _ = b := by simp
  have h := diluted_sound (r := tanhPool n) (data := false) (tanhPool_ok hn) hn (gaussian_law _ _) tanhEnv
    (fun w _ => poolOf w) (V := 1) (C := 1) zero_le_one
    (fun j => MemLp.of_bound (hc j).aestronglyMeasurable 1
      (ae_of_all _ fun w => (Real.norm_eq_abs _).trans_le (hX j w)))
    (fun j => hsq _ 1 (integrable_const _) fun w => by
      have := hX j w
      change (Real.tanh (w j) * poolOf w) ^ 2 ≤ 1
      nlinarith [abs_nonneg (Real.tanh (w j) * poolOf w), sq_abs (Real.tanh (w j) * poolOf w)])
    (fun i s hs _ j => by
      simp only [Row.candidates, tanhPool, Term.keys, List.map_cons, List.map_nil, List.append_nil,
        List.mem_cons, List.not_mem_nil, or_false] at hs
      subst hs
      refine hsq _ _ (integrable_const _) fun w => ?_
      have hch : (tanhPool n).change tanhEnv (fun w _ => poolOf w) [i] j w =
          -(Real.tanh (w j) * Real.tanh (w i)) / n := by
        have hd := flip_pool i w
        change (1 / 2 : ℝ) * (Real.tanh (w j) * poolOf (flip [i] w) - Real.tanh (w j) * poolOf w) = _
        rw [← mul_sub, hd]
        ring
      rw [hch, div_pow, neg_sq, mul_pow, div_le_div_iff₀ (by positivity) hpos]
      have h1 : Real.tanh (w j) ^ 2 * Real.tanh (w i) ^ 2 ≤ 1 := by
        simpa using mul_le_mul (Real.tanh_sq_lt_one (w j)).le (Real.tanh_sq_lt_one (w i)).le (sq_nonneg _)
          zero_le_one
      nlinarith)
  have he : (2 : ℝ) * n * 1 + 4 * (n : ℝ) ^ 2 * (1 / n) = 6 * n := by
    field_simp
    ring
  rw [← he]
  exact h.2

section Graph

variable {g : Graph K}

omit [DecidableEq K] in
lemma val_bind {L : Type} (e : Env) (z : ℕ → ℝ) (w : L → ℝ) (f : K → Term L) (t : Term K) :
    (t.bind f).val e z w = t.val e z (fun a => (f a).val e z w) := by
  induction t with
  | key a => rfl
  | fixed k => rfl
  | pool k c => rfl
  | add x y hx hy => simp only [Term.bind, Term.val, hx, hy]
  | mul x y hx hy => simp only [Term.bind, Term.val, hx, hy]
  | oddFn k x hx => simp only [Term.bind, Term.val, hx]
  | anyFn k x hx => simp only [Term.bind, Term.val, hx]

/-- The graph's value: cell `i` evaluated with its reads of earlier cells at their values. -/
def Graph.eval (g : Graph K) (e : Env) (z : ℕ → ℝ) (w : K → ℝ) (i : ℕ) : ℝ :=
  (g.getD i (.fixed 0)).val e z (Sum.elim w fun j => if _h : j < i then g.eval e z w j else e.fixed 0)
termination_by i

omit [DecidableEq K] in
/-- A cell's expansion has the cell's value at every source assignment. -/
theorem expand_val (e : Env) (z : ℕ → ℝ) (w : K → ℝ) (i : ℕ) :
    (g.expand i).val e z w = g.eval e z w i := by
  induction i using Nat.strong_induction_on with
  | _ i ih =>
    rw [Graph.expand, Graph.eval, val_bind]
    congr 1
    funext a
    rcases a with a | j
    · rfl
    · by_cases h : j < i
      · simp only [h, ↓reduceDIte, Sum.elim_inr]
        exact ih j h
      · simp only [h, ↓reduceDIte, Sum.elim_inr]
        rfl

lemma graph_check {src : K → Source} {cells : Fin n → ℕ} {data : Bool}
    (hc : g.check src cells data m = true) : (g.row src cells).check data m = true := by
  simp only [Graph.check, Bool.and_eq_true] at hc
  exact hc.2

omit [DecidableEq K] in
lemma row_out (src : K → Source) (cells : Fin n → ℕ) (e : Env) (z : (K → ℝ) → ℕ → ℝ) (j : Fin n)
    (w : K → ℝ) : (g.row src cells).out e z j w = g.eval e (z w) w (cells j) :=
  expand_val e (z w) w (cells j)

/-- Strict: a checked graph's summands have additive second moments. -/
theorem graph_strict_sound {src : K → Source} {cells : Fin n → ℕ}
    (hc : g.check src cells data 0 = true) (hl : (g.row src cells).Law data μ)
    (e : Env) (z : (K → ℝ) → ℕ → ℝ) (hp_L : ∀ j, MemLp (fun w => g.eval e (z w) w (cells j)) 2 μ) :
    ∫ w, (∑ j, g.eval e (z w) w (cells j))^2 ∂μ = ∑ j, ∫ w, (g.eval e (z w) w (cells j))^2 ∂μ := by
  have h := strict_sound (graph_check hc) hl e z fun j => by
    simpa only [funext (row_out (g := g) src cells e z j)] using hp_L j
  simpa only [row_out] using h

/-- Diluted: a checked graph's summands under the local sensitivity premise. -/
theorem graph_diluted_sound {src : K → Source} {cells : Fin n → ℕ}
    (hc : g.check src cells data m = true) (hm : 0 < m) (hl : (g.row src cells).Law data μ)
    (e : Env) (z : (K → ℝ) → ℕ → ℝ) {V C : ℝ} (hC : 0 ≤ C)
    (hp_L : ∀ j, MemLp (fun w => g.eval e (z w) w (cells j)) 2 μ)
    (hp_V : ∀ j, ∫ w, g.eval e (z w) w (cells j) ^ 2 ∂μ ≤ V)
    (hp_cut : ∀ i s, s ∈ (g.row src cells).candidates i → (g.row src cells).pass data m i s = true →
      ∀ j, ∫ w, (g.row src cells).change e z s j w ^ 2 ∂μ ≤ C / m) :
    n ≤ m ∧ (∫ w, (∑ j, g.eval e (z w) w (cells j))^2 ∂μ) ≤
      2 * (n : ℝ) * V + 4 * (n : ℝ)^2 * (C / m) := by
  have h := diluted_sound (graph_check hc) hm hl e z hC
    (fun j => by simpa only [funext (row_out (g := g) src cells e z j)] using hp_L j)
    (fun j => by simpa only [row_out] using hp_V j) hp_cut
  simpa only [row_out] using h

/-- Two summands that are one term cannot each flip alone: the check refuses. -/
theorem twin_refused {i j : Fin n} (hij : i ≠ j) (ht : r.term i = r.term j) (d : Bool) (fan : ℕ) :
    r.check d fan ≠ true := by
  intro ok
  obtain ⟨s, _, h⟩ := (masks.mp ok).2 i
  simp only [Row.pass, Bool.and_eq_true, List.all_eq_true, List.mem_finRange, true_implies,
    decide_eq_true_eq] at h
  have h1 := h.2 i
  have h2 := h.2 j
  rw [← ht] at h2
  simp only [↓reduceIte, hij] at h1 h2
  rw [h1] at h2
  exact absurd h2 (by decide)

/-- One entry read by two summands through a shared cell: cell 0 reads `a`, cells 1 and 2 apply the same odd map to
    cell 0. -/
def shared (a : K) : Graph K := [.key (.inl a), .oddFn 0 (.key (.inr 0)), .oddFn 0 (.key (.inr 0))]

omit [DecidableEq K] in
lemma shared_expand (a : K) (c : ℕ) (hc : c = 1 ∨ c = 2) : (shared a).expand c = .oddFn 0 (.key a) := by
  have h0 : (shared a).expand 0 = .key a := by
    rw [Graph.expand]
    rfl
  rcases hc with rfl | rfl <;> rw [Graph.expand] <;>
    simp only [shared, List.getD_cons_succ, List.getD_cons_zero, Term.bind, Nat.zero_lt_one, Nat.ofNat_pos,
      ↓reduceDIte] <;>
    exact congrArg (Term.oddFn 0) h0

/-- The alias survives expansion: both summands are the odd map of entry `a`, so the check refuses at every mode,
    as it must (the sum is twice one summand: its second moment is 4 times a summand's, not 2). A copy that read a
    fresh entry per summand would pass. -/
theorem shared_refused (a : K) (src : K → Source) (d : Bool) (fan : ℕ) :
    Graph.check (shared a) src ![1, 2] d fan ≠ true := by
  intro h
  refine twin_refused (r := Graph.row (shared a) src ![1, 2]) (i := 0) (j := 1) (by decide) ?_ d fan
    (graph_check h)
  change (shared a).expand 1 = (shared a).expand 2
  rw [shared_expand a 1 (.inl rfl), shared_expand a 2 (.inr rfl)]

/-- Entry 0 read by both summands through a shared cell, beside entries 1 and 2 read once. -/
def fanned : Graph (Fin 3) :=
  [.key (.inl 0), .mul (.key (.inr 0)) (.key (.inl 1)), .mul (.key (.inr 0)) (.key (.inl 2))]

/-- The check accepts the shared read: the masks are entries 1 and 2. -/
theorem fanned_ok : Graph.check fanned (fun _ => .draw) ![1, 2] false 0 = true := by
  have h0 : fanned.expand 0 = .key 0 := by
    rw [Graph.expand]
    rfl
  have h1 : fanned.expand 1 = .mul (.key 0) (.key 1) := by
    rw [Graph.expand]
    simp only [fanned, List.getD_cons_succ, List.getD_cons_zero, Term.bind, Nat.zero_lt_one, ↓reduceDIte]
    exact congrArg (Term.mul · (Term.key 1)) h0
  have h2 : fanned.expand 2 = .mul (.key 0) (.key 2) := by
    rw [Graph.expand]
    simp only [fanned, List.getD_cons_succ, List.getD_cons_zero, Term.bind, Nat.ofNat_pos, ↓reduceDIte]
    exact congrArg (Term.mul · (Term.key 2)) h0
  have hr : fanned.row (fun _ => .draw) ![1, 2] =
      { src := fun _ => .draw, term := ![.mul (.key 0) (.key 1), .mul (.key 0) (.key 2)] } := by
    unfold Graph.row
    congr 1
    funext i
    fin_cases i
    · exact h1
    · exact h2
  simp only [Graph.check, hr, Bool.and_eq_true]
  exact ⟨by decide, by decide⟩

end Graph

end TensorEngine.Core.Lineage
end
