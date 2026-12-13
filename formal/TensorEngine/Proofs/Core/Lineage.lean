/- Init lineage in an RMS space (e.g. L² of draw and uniform entry). Rows can grow:
   embed them as step functions; neither normalized sources nor projections need converge.
   Independence is needed only via zero pairings, and not at all for smaller remainders. -/
import Mathlib.Analysis.SpecialFunctions.Pow.Asymptotics
import TensorEngine.Core.Lineage
import TensorEngine.Proofs.RuleCheck.Exp

namespace TensorEngine.Core.Lineage

open Filter Asymptotics TensorEngine.Rules
open scoped Topology
noncomputable section

variable {V : Type} [NormedAddCommGroup V] [NormedSpace ℝ V]

/-- Sources after dividing out their declared powers. A key indexes a source pulled
    back through a coordinate map. The observable is expectation (uniform target)
    or E[x b]/E[x²] for normalized stream x (bounded by attainment). -/
structure Assignment (V : Type) [NormedAddCommGroup V] [NormedSpace ℝ V] (k : Key) where
  unscaled : Key → ℝ → V
  src : Key → ℝ → V
  bounded : ∀ i, src i =O[atTop] fun _ => (1 : ℝ)
  unit : V
  norm_unit : ‖unit‖ = 1
  uniform : ∀ t, src (0,0) t = unit
  obs : ℝ → V →ₗ[ℝ] ℝ
  bound : ∃ C : ℝ, ∀ᶠ t in atTop, ∀ x, ‖obs t x‖ ≤ C * ‖x‖
  target : ∀ᶠ t in atTop, obs t (src k t) = 1
  bend : Rat → Rat → V → V
  cont : ∀ l r, Continuous (bend l r)
  homogeneous : ∀ l r (c : ℝ), 0 < c → ∀ x, bend l r (c • x) = c • bend l r x
  const : ∀ l r (c : Rat), bend l r ((c : ℝ) • unit) = (branch l r c : ℝ) • unit

variable {k : Key} (a : Assignment V k)

/-- The zero pairings used by read (fixed rows also use FixedLaw). Different
    coordinate maps of the same source need not be independent. -/
def Valid : Term → Prop
  | .opaque _ => True
  | .source i _ o _ => o = true → ∀ᶠ t in atTop, a.obs t (a.src i t) = 0
  | .mul _ _ x | .bend _ _ x => Valid x
  | .add x y => Valid x ∧ Valid y

/-- Evaluation divided by t^p. Multiplication by t^m shifts the divisor to
    t^(p-m); addition and homogeneous scalar maps commute with the divisor. -/
def eval (w : Ray) : Term → Rat → ℝ → V
  | .opaque i, p, t => (t ^ (p : ℝ))⁻¹ • a.unscaled i t
  | .source i s _ _, p, t => t ^ ((rate w s : ℝ) - p) • a.src i t
  | .mul c m x, p, t => (c : ℝ) • eval w x (p - shift w m) t
  | .add x y, p, t => eval w x p t + eval w y p t
  | .bend l r x, p, t => a.bend l r (eval w x p t)

/-- Original (not rescaled) input to the statistic or write at size t on w. -/
def value (w : Ray) : Term → ℝ → V
  | .opaque i, t => a.unscaled i t
  | .source i s _ _, t => t ^ (rate w s : ℝ) • a.src i t
  | .mul c m x, t => (c : ℝ) • t ^ (shift w m : ℝ) • value w x t
  | .add x y, t => value w x t + value w y t
  | .bend l r x, t => a.bend l r (value w x t)

private theorem shift_add (w : Ray) (m n : Exp) :
    shift w (Exp.add m n) = shift w m + shift w n := by
  unfold shift Scale.dotOn
  induction Exp.axes w with
  | nil => simp
  | cons a xs ih =>
    simp only [List.map_cons, List.sum_cons, ih]
    rw [Exp.get_add, add_mul]
    abel

variable (w : Ray) (t : ℝ)

private def total : List Part → V
  | [] => 0
  | ((x,m),c) :: xs => (c : ℝ) • t ^ (shift w m : ℝ) • value a w x t + total xs

private theorem rebuild_value (xs : List Part) :
    value a w (rebuild xs) t = total a w t xs := by
  induction xs with
  | nil => simp [rebuild, value, total]
  | cons x xs ih =>
    obtain ⟨⟨y,m⟩,c⟩ := x
    cases xs with
    | nil => simp [rebuild, value, total]
    | cons z zs =>
      rw [rebuild, value, value, ih]
      simp only [total]

private theorem insert_total (x : Term) (m : Exp) (c : Rat) (xs : List Part) :
    total a w t (insert (x,m) c xs) =
      (c : ℝ) • t ^ (shift w m : ℝ) • value a w x t + total a w t xs := by
  induction xs with
  | nil => by_cases h : c = 0 <;> simp [insert, h, total]
  | cons y ys ih =>
    obtain ⟨j,d⟩ := y
    rw [insert]
    split
    · subst j
      rw [total, ← add_assoc, ← add_smul, ← Rat.cast_add]
      split
      · rename_i h
        rw [h, Rat.cast_zero, zero_smul, zero_add]
      · rw [total]
    · obtain ⟨z,n⟩ := j
      rw [total, ih, total, add_left_comm]

private theorem combine_total (xs ys : List Part) :
    total a w t (combine xs ys) = total a w t xs + total a w t ys := by
  induction xs with
  | nil => simp [combine, total]
  | cons x xs ih =>
    obtain ⟨⟨z,n⟩,c⟩ := x
    simp only [combine, List.foldr_cons, insert_total, total, add_assoc] at ih ⊢
    rw [ih]

private theorem mul_total (ht : 0 < t) (c : Rat) (m : Exp) (xs : List Part) :
    total a w t (xs.map fun ((y,n),d) => ((y, Exp.add m n), c*d)) =
      (c : ℝ) • t ^ (shift w m : ℝ) • total a w t xs := by
  induction xs with
  | nil => simp [total]
  | cons x xs ih =>
    obtain ⟨⟨z,n⟩,d⟩ := x
    simp only [List.map_cons, total, ih, shift_add, Rat.cast_add, Real.rpow_add ht,
      smul_add, Rat.cast_mul, mul_smul]
    rw [smul_comm (d : ℝ) (t ^ (shift w m : ℝ))]

theorem normal_value (ht : 0 < t) (x : Term) :
    value a w (normal x) t = value a w x t := by
  rw [normal, rebuild_value]
  induction x with
  | «opaque» i => simp [collect, total, shift, Scale.dotOn, Exp.get]
  | source i s o h => simp [collect, total, shift, Scale.dotOn, Exp.get]
  | mul c m x ih => rw [collect, mul_total a w t ht, ih, value]
  | add x y ix iy => rw [collect, combine_total, ix, iy, value]
  | bend l r x ih =>
    simp [collect, total, shift, Scale.dotOn, Exp.get, value, rebuild_value, ih]

/-- The nonzero witness for the copy and write paths uses the original
    value, not just a nonempty syntax tree or an upper scale. -/
theorem energy_sound (ht : 0 < t) (x : Term) (live : List Nat)
    (hl : ∀ i : Key, i.1 ∈ live → a.src i t ≠ 0)
    (h : energy x live = true) : value a w x t ≠ 0 := by
  rw [← normal_value a w t ht]
  unfold energy at h
  split at h
  · rename_i c m i s o b he
    simp only [Bool.and_eq_true, bne_iff_ne, List.contains_iff_mem] at h
    rw [he, value, value]
    exact smul_ne_zero (by exact_mod_cast h.1)
      (smul_ne_zero (Real.rpow_pos_of_pos ht _).ne'
        (smul_ne_zero (Real.rpow_pos_of_pos ht _).ne' (hl i h.2)))
  contradiction

/-- Total coefficient of an atom in a collected form. -/
def coeff (xs : List Part) (k : Term × Exp) : Rat := ((xs.filter fun p => decide (p.1 = k)).map (·.2)).sum

private theorem coeff_cons (p : Part) (xs : List Part) (k : Term × Exp) :
    coeff (p :: xs) k = (if p.1 = k then p.2 else 0) + coeff xs k := by
  by_cases h : p.1 = k <;> simp [coeff, List.filter_cons, h]

private theorem coeff_insert (k j : Term × Exp) (c : Rat) (xs : List Part) :
    coeff (insert k c xs) j = (if k = j then c else 0) + coeff xs j := by
  induction xs with
  | nil => by_cases h : c = 0 <;> by_cases hj : k = j <;> simp [insert, coeff, h, hj]
  | cons y ys ih =>
    obtain ⟨i,d⟩ := y
    by_cases hk : k = i
    · subst hk
      by_cases hz : c + d = 0
      · have : d = -c := by linarith
        subst this
        by_cases hj : k = j <;> simp [insert, coeff_cons, hj]
      · by_cases hj : k = j <;> simp [insert, coeff_cons, hj, hz] <;> ring
    · rw [insert, if_neg hk, coeff_cons, ih]
      simp only [coeff_cons]
      ring

private theorem coeff_combine (xs ys : List Part) (k : Term × Exp) :
    coeff (combine xs ys) k = coeff xs k + coeff ys k := by
  induction xs with
  | nil => simp [combine, coeff]
  | cons x xs ih =>
    simp only [combine, List.foldr_cons, coeff_insert, coeff_cons] at ih ⊢
    rw [ih]
    ring

private theorem row_nonneg (k : Term × Exp) (c : Rat) (ys : List Part)
    (h : ∀ q ∈ ys, q.1 = k → 0 ≤ c * q.2) : 0 ≤ c * coeff ys k := by
  induction ys with
  | nil => simp [coeff]
  | cons q qs ih =>
    rw [coeff_cons, mul_add]
    have := ih fun r hr => h r (List.mem_cons_of_mem _ hr)
    split
    · exact add_nonneg (h q List.mem_cons_self ‹_›) this
    · simpa using this

private theorem product_nonneg (k : Term × Exp) (xs ys : List Part)
    (h : ∀ p ∈ xs, ∀ q ∈ ys, p.1 = k → q.1 = k → 0 ≤ p.2 * q.2) : 0 ≤ coeff xs k * coeff ys k := by
  induction xs with
  | nil => simp [coeff]
  | cons p ps ih =>
    rw [coeff_cons, add_mul]
    have := ih fun r hr => h r (List.mem_cons_of_mem _ hr)
    split
    · exact add_nonneg (row_nonneg k _ ys fun q hq => h p List.mem_cons_self q hq ‹_›) this
    · simpa using this

/-- If `opposed` accepts, a non-uniform atom present in either summand survives collecting the sum:
    same-sign coefficients cannot cancel. -/
theorem opposed_sound (a b : Term) (h : opposed a b = false) (k : Term × Exp)
    (hu : k.1.uniform = false) (hk : coeff (collect a) k ≠ 0 ∨ coeff (collect b) k ≠ 0) :
    coeff (collect (.add a b)) k ≠ 0 := by
  rw [collect, coeff_combine]
  have hp := product_nonneg k (collect a) (collect b) fun p hp q hq hpk hqk => by
    obtain ⟨⟨x,m⟩,c⟩ := p
    obtain ⟨⟨y,n⟩,d⟩ := q
    simp only at hpk hqk hu
    subst hpk
    obtain ⟨hy, hn⟩ := Prod.mk.inj hqk
    rw [hy, hn] at hq
    by_contra hneg
    have hlt : c * d < 0 := not_le.mp hneg
    have : opposed a b = true := by
      simp only [opposed, Bool.or_eq_true, List.any_eq_true, Bool.and_eq_true, Bool.not_eq_true',
        beq_iff_eq, decide_eq_true_eq]
      exact Or.inr ⟨((x,m),c), hp, hu, ((x,m),d), hq, ⟨rfl, rfl⟩, hlt⟩
    simp [h] at this
  intro h0
  rcases hk with hk | hk <;> apply hk <;> nlinarith [sq_nonneg (coeff (collect a) k), sq_nonneg (coeff (collect b) k)]

private theorem normalized (w : Ray) (x : Term) (p : Rat) {t : ℝ} (ht : 0 < t) :
    eval a w x p t = (t ^ (p : ℝ))⁻¹ • value a w x t := by
  induction x generalizing p with
  | «opaque» => rfl
  | source i s o white =>
    rw [eval, value, Real.rpow_sub ht, div_eq_inv_mul, mul_smul]
  | mul c m x ih =>
    rw [eval, value, ih, Rat.cast_sub, Real.rpow_sub ht, inv_div,
        div_eq_inv_mul, mul_smul, smul_comm (c : ℝ)]
  | add x y ix iy => rw [eval, value, ix, iy, smul_add]
  | bend l r x ih =>
    rw [eval, value, ih, a.homogeneous _ _ _ (inv_pos.mpr (Real.rpow_pos_of_pos ht _))]

structure Leads (x : ℝ → V) (b : Bool) (c : Rat) : Prop where
  bounded : x =O[atTop] fun _ => (1 : ℝ)
  weak : Tendsto (fun t => a.obs t (x t)) atTop (𝓝 (c : ℝ))
  strong : b = true → Tendsto x atTop (𝓝 ((c : ℝ) • a.unit))

private theorem limit {x : ℝ → V} {b : Bool} {c : Rat}
    (h : Tendsto x atTop (𝓝 ((c : ℝ) • a.unit)))
    (hc : ∀ᶠ t in atTop, a.obs t ((c : ℝ) • a.unit) = c) : Leads a x b c := by
  refine ⟨h.isBigO_one ℝ, ?_, fun _ => h⟩
  obtain ⟨C,hC⟩ := a.bound
  apply tendsto_iff_norm_sub_tendsto_zero.mpr
  have hd := (tendsto_iff_norm_sub_tendsto_zero.mp h).const_mul C
  rw [mul_zero] at hd
  refine squeeze_zero' (Eventually.of_forall fun _ => norm_nonneg _) ?_ hd
  filter_upwards [hC,hc] with t ht he
  simpa only [map_sub, he] using ht (x t - (c : ℝ) • a.unit)

private theorem uniform_limit (hk : k = (0,0)) {x : ℝ → V} {b : Bool} {c : Rat}
    (h : Tendsto x atTop (𝓝 ((c : ℝ) • a.unit))) : Leads a x b c := by
  apply limit a h
  filter_upwards [a.target] with t ht
  subst k
  rw [a.uniform] at ht
  rw [map_smul, ht, smul_eq_mul, mul_one]

private theorem read_sound (w : Ray) (t : Term) (hv : Valid a t) (p : Rat) (b : Bool)
    (hb : b = true → k = (0,0)) (c : Rat) (h : read w k t p b = some c) :
    Leads a (eval a w t p) b c := by
  induction t generalizing p b c with
  | «opaque» => simp [read] at h
  | source i s o white =>
    simp only [read] at h
    split at h
    · rename_i hlt
      obtain rfl := Option.some.inj h
      apply limit
      · have hl : (rate w s : ℝ) < p := by exact_mod_cast hlt
        have hp := tendsto_rpow_neg_atTop (sub_pos.mpr hl)
        rw [neg_sub] at hp
        simpa [eval] using hp.zero_smul_isBoundedUnder_le ((isBigO_one_iff ℝ).mp (a.bounded i))
      · simp
    split at h
    · contradiction
    rename_i he
    have eq : eval a w (.source i s o white) p = a.src i := by
      funext t
      simp [eval, not_ne_iff.mp he]
    rw [eq]
    split at h
    · rename_i hi
      subst i
      obtain rfl := Option.some.inj h
      refine ⟨a.bounded _, ?_, fun hstrong => ?_⟩
      · rw [Rat.cast_one]
        exact tendsto_const_nhds.congr' (a.target.mono fun _ h => h.symm)
      · have hk := hb hstrong
        subst k
        simp [funext a.uniform]
    split at h
    · rename_i ho
      simp at ho
      obtain rfl := Option.some.inj h
      refine ⟨a.bounded _, ?_, by simp [ho.1]⟩
      rw [Rat.cast_zero]
      exact tendsto_const_nhds.congr' ((hv ho.2).mono fun _ h => h.symm)
    contradiction
  | mul d m x ih =>
    simp only [read, Option.map_eq_some_iff] at h
    obtain ⟨v,hv',rfl⟩ := h
    have hx := ih hv _ _ hb _ hv'
    refine ⟨hx.bounded.const_smul_left (d : ℝ), ?_, fun hs => ?_⟩
    · simpa [eval] using hx.weak.const_mul (d : ℝ)
    · simpa [eval, smul_smul] using (hx.strong hs).const_smul (d : ℝ)
  | add x y ix iy =>
    simp only [read, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.pure_def, Option.some.injEq] at h
    obtain ⟨u,hu,v,hv',rfl⟩ := h
    have hx := ix hv.1 _ _ hb _ hu
    have hy := iy hv.2 _ _ hb _ hv'
    refine ⟨hx.bounded.add hy.bounded, ?_, fun hs => ?_⟩
    · simpa [eval] using hx.weak.add hy.weak
    · simpa [eval, add_smul] using (hx.strong hs).add (hy.strong hs)
  | bend l r x ih =>
    simp only [read] at h
    split at h
    · rename_i hk
      obtain ⟨v,hv',rfl⟩ := Option.map_eq_some_iff.mp h
      have hx := ih hv _ _ (fun _ => hk) _ hv'
      apply uniform_limit a hk
      simpa [eval, Function.comp_def, a.const] using (a.cont l r).continuousAt.tendsto.comp (hx.strong rfl)
    contradiction

/-- A row's centring projection. Jensen: squared grand mean is at most
    the removed mean square. No distribution or independence assumption here. -/
structure Rows (V : Type) [NormedAddCommGroup V] [NormedSpace ℝ V] where
  center : ℝ → V →ₗ[ℝ] V
  contract : ∀ t x, ‖center t x‖ ≤ ‖x‖
  count : ℝ → ℝ

/-- All statements are invariant under the common normalization t^p.
    Uncorrelated coordinates say exactly that centring retains 1-1/n
    of expected mean square; writes require zero stream pairing. -/
def Premise (r : Rows V) (x : ℝ → V) : Failure → Prop
  | .share => ∃ δ : ℝ, 0 < δ ∧ ∀ᶠ t in atTop, δ * ‖x t‖ ≤ ‖r.center t (x t)‖
  | .mean => ∀ᶠ t in atTop, ‖r.center t (x t)‖ ^ 2 = (1 - 1 / r.count t) * ‖x t‖ ^ 2
  | .write => ∀ᶠ t in atTop, a.obs t (x t) = 0

private theorem rescale {w : Ray} {x : Term} {r : Rows V} {f : Failure} (p : Rat)
    (h : Premise a r (value a w x) f) : Premise a r (eval a w x p) f := by
  cases f with
  | share =>
    obtain ⟨δ, hδ, he⟩ := h
    refine ⟨δ, hδ, ?_⟩
    filter_upwards [he, eventually_gt_atTop 0] with t ht ht0
    rw [normalized a w x p ht0, map_smul, norm_smul, norm_smul, mul_left_comm]
    exact mul_le_mul_of_nonneg_left ht (norm_nonneg _)
  | mean =>
    filter_upwards [h, eventually_gt_atTop 0] with t ht ht0
    rw [normalized a w x p ht0, map_smul, norm_smul, norm_smul, mul_pow, mul_pow, ht, mul_left_comm]
  | write =>
    filter_upwards [h, eventually_gt_atTop 0] with t ht ht0
    rw [normalized a w x p ht0, map_smul, ht, smul_zero]

/-- For a fixed row, the source certificate is on the *unshifted* row:
    E var(z)=(1−1/n) E z² and E z=0. The uniform direction is allowed too.
    The norm translation identity is Pythagoras in RMS. -/
structure FixedLaw (r : Rows V) (x : Term) : Prop where
  many : ∀ᶠ t in atTop, 2 ≤ r.count t
  kills : ∀ t, r.center t a.unit = 0
  translate : ∀ t y c, ‖(c : ℝ) • a.unit + y‖ ^ 2 = c ^ 2 + 2*c*a.obs t y + ‖y‖ ^ 2
  white : ∀ i, basis x = some i → i ≠ (0,0) → ∀ᶠ t in atTop,
    a.obs t (a.src i t) = 0 ∧ ‖r.center t (a.src i t)‖ ^ 2 = (1 - 1/r.count t) * ‖a.src i t‖ ^ 2

def RowLaw (r : Rows V) (x : Term) (size : Exp) (fixed : Nat) (v : Witness) : Prop :=
  (v.failure = .share → ∀ t, r.center t a.unit = 0) ∧
  (v.failure = .mean →
    (∀ t y, (a.obs t y) ^ 2 ≤ ‖y‖ ^ 2 - ‖r.center t y‖ ^ 2) ∧
    (0 < shift v.ray size → Tendsto r.count atTop atTop) ∧
    (2 ≤ fixed → FixedLaw a r x))

private theorem span_value (x : Term) (i : Key) (hi : basis x = some i) :
    ∃ b d : ℝ, value a w x t = b • a.unit + d • a.src i t := by
  induction x generalizing i with
  | source j s o h =>
    simp only [basis] at hi
    split at hi
    · obtain rfl := Option.some.inj hi
      exact ⟨0, t ^ (rate w s : ℝ), by simp [value]⟩
    contradiction
  | bend | «opaque» => simp [basis] at hi
  | mul c m x ih =>
    obtain ⟨b,d,h⟩ := ih _ hi
    rw [value, h, smul_add, smul_add, smul_smul, smul_smul, smul_smul, smul_smul]
    exact ⟨_,_,rfl⟩
  | add x y ix iy =>
    simp only [basis, Option.bind_eq_bind, Option.bind_eq_some_iff] at hi
    obtain ⟨j,hj,l,hl,hi⟩ := hi
    obtain ⟨b,d,h⟩ := ix j hj
    obtain ⟨c,e,g⟩ := iy l hl
    rw [value, h, g]
    split at hi
    · rename_i h
      obtain rfl := Option.some.inj hi
      refine ⟨b+d+c,e,?_⟩
      rw [h, a.uniform, add_smul, add_smul, add_assoc _ (c • a.unit)]
    split at hi
    · rename_i h
      obtain rfl := Option.some.inj hi
      rcases h with h | h
      · refine ⟨b+(c+e),d,?_⟩
        rw [h, a.uniform, add_smul, add_smul, add_right_comm, add_assoc]
      · refine ⟨b+c,d+e,?_⟩
        rw [h, add_smul, add_smul, add_add_add_comm]
    contradiction

private theorem fixed_identity {x : Term} {r : Rows V} (hk : k = (0,0))
    (law : FixedLaw a r x) (hi : (basis x).isSome = true) :
    ∀ᶠ t in atTop, let y := value a w x t
      ‖r.center t y‖ ^ 2 = (1 - 1/r.count t) * (‖y‖ ^ 2 - a.obs t y ^ 2) := by
  subst k
  obtain ⟨i,hi⟩ := Option.isSome_iff_exists.mp hi
  by_cases hu : i = (0,0)
  · filter_upwards [a.target] with t ht
    obtain ⟨b,d,h⟩ := span_value a w t x i hi
    rw [a.uniform] at ht
    simp [h, hu, a.uniform, ← add_smul, law.kills, norm_smul, a.norm_unit, ht]
  filter_upwards [a.target, law.white i hi hu] with t ht he
  obtain ⟨b,d,h⟩ := span_value a w t x i hi
  rw [a.uniform] at ht
  dsimp only
  rw [h, law.translate t (d • a.src i t) b]
  simp only [map_add, map_smul, law.kills, ht, he.1, smul_eq_mul,
    norm_smul, mul_pow, he.2, smul_zero, zero_add]
  ring

private theorem share_fails {r : Rows V} {x : ℝ → V} {c : Rat} (hc : c ≠ 0)
    (hx : Tendsto x atTop (𝓝 ((c : ℝ) • a.unit)))
    (hr : ∀ t, r.center t a.unit = 0) : ¬ Premise a r x .share := by
  rintro ⟨δ,hδ,he⟩
  have h : δ * ‖(c : ℝ) • a.unit‖ ≤ 0 := by
    refine le_of_tendsto_of_tendsto (hx.norm.const_mul δ)
      (tendsto_iff_norm_sub_tendsto_zero.mp hx) ?_
    filter_upwards [he] with t ht
    apply ht.trans
    simpa [hr] using r.contract t (x t - (c : ℝ) • a.unit)
  rw [norm_smul, a.norm_unit, mul_one] at h
  exact (not_lt_of_ge h) (mul_pos hδ (norm_pos_iff.mpr (by exact_mod_cast hc)))

private theorem fixed_share {r : Rows V} {x : ℝ → V}
    (hn : ∀ᶠ t in atTop, 2 ≤ r.count t) (h : Premise a r x .mean) :
    Premise a r x .share := by
  refine ⟨1/2, by norm_num, ?_⟩
  filter_upwards [hn,h] with t ht he
  apply le_of_sq_le_sq _ (norm_nonneg _)
  rw [he, mul_pow]
  apply mul_le_mul_of_nonneg_right _ (sq_nonneg _)
  have hdiv : 1 / r.count t ≤ 1 / 2 :=
    div_le_div_of_nonneg_left zero_le_one (by norm_num) ht
  linarith

private theorem mean_fails {b : Bool} {r : Rows V} {x : ℝ → V} {c : Rat} (hc : c ≠ 0)
    (hx : Leads a x b c) (hg : Tendsto r.count atTop atTop)
    (hj : ∀ t x, (a.obs t x) ^ 2 ≤ ‖x‖ ^ 2 - ‖r.center t x‖ ^ 2) :
    ¬ Premise a r x .mean := by
  intro he
  obtain ⟨C,hC⟩ := isBigO_iff.mp hx.bounded
  have hp : 0 < (c : ℝ) ^ 2 := sq_pos_of_ne_zero (by exact_mod_cast hc)
  have hz := (tendsto_const_nhds (x := C ^ 2)).div_atTop hg
  have h : (c : ℝ) ^ 2 ≤ 0 := by
    refine le_of_tendsto_of_tendsto (hx.weak.pow 2) hz ?_
    filter_upwards [he,hC,hg.eventually (eventually_gt_atTop 0)] with t ht hb hn
    simp only [norm_one, mul_one] at hb
    apply (hj t (x t)).trans
    rw [ht, sub_mul, one_mul, sub_sub_cancel, one_div, inv_mul_eq_div]
    exact div_le_div_of_nonneg_right (pow_le_pow_left₀ (norm_nonneg _) hb 2) hn.le
  exact hp.not_ge h

/-- Uniformly nonzero pairing in the witness units; for the mean, a
    nonvanishing fraction of the RMS energy removed by centring. -/
def Gap (r : Rows V) (x : ℝ → V) (f : Failure) : Prop :=
  ∃ κ : ℝ, 0 < κ ∧ ∀ᶠ t in atTop, κ ≤ |a.obs t (x t)| ∧
    (f = .mean → κ * ‖x t‖ ^ 2 ≤ ‖x t‖ ^ 2 - ‖r.center t (x t)‖ ^ 2)

private theorem gap {r : Rows V} {x : ℝ → V} {f : Failure} {c : Rat} {b : Bool}
    (hc : c ≠ 0) (hx : Leads a x b c)
    (hj : f = .mean → ∀ t y, (a.obs t y) ^ 2 ≤ ‖y‖ ^ 2 - ‖r.center t y‖ ^ 2) :
    Gap a r x f := by
  obtain ⟨C,hC⟩ := isBigO_iff.mp hx.bounded
  have hp : 0 < |(c : ℝ)| := abs_pos.mpr (by exact_mod_cast hc)
  let d := |(c : ℝ)| / 2
  have hd : 0 < d := half_pos hp
  have hm : 0 < C ^ 2 + 1 := by positivity
  refine ⟨min d (d ^ 2 / (C ^ 2 + 1)), lt_min hd (by positivity), ?_⟩
  filter_upwards [hC,hx.weak.abs.eventually (Ioi_mem_nhds (half_lt_self hp))] with t hb ht
  simp only [norm_one, mul_one] at hb
  have ht' : d ≤ |a.obs t (x t)| := le_of_lt ht
  refine ⟨le_trans (min_le_left _ _) ht', fun hf => le_trans ?_ (hj hf t (x t))⟩
  calc
    _ ≤ d ^ 2 / (C ^ 2 + 1) * (C ^ 2 + 1) :=
      mul_le_mul (min_le_right _ _) ((pow_le_pow_left₀ (norm_nonneg _) hb 2).trans
        (le_add_of_nonneg_right zero_le_one)) (sq_nonneg _) (by positivity)
    _ = d ^ 2 := div_mul_cancel₀ _ hm.ne'
    _ ≤ _ := by simpa using pow_le_pow_left₀ hd.le ht' 2

/-- On the actual value: the pairing is bounded below at the witness order
    (which may be negative), and the lost energy fraction is scale-free. -/
def Visible (r : Rows V) (x : ℝ → V) (p : Rat) (f : Failure) : Prop :=
  ∃ κ : ℝ, 0 < κ ∧ ∀ᶠ z in atTop, κ * z ^ (p : ℝ) ≤ |a.obs z (x z)| ∧
    (f = .mean → κ * ‖x z‖ ^ 2 ≤ ‖x z‖ ^ 2 - ‖r.center z (x z)‖ ^ 2)

private theorem visible {r : Rows V} {x : Term} {p : Rat} {f : Failure}
    (h : Gap a r (eval a w x p) f) : Visible a r (value a w x) p f := by
  obtain ⟨κ,hκ,hg⟩ := h
  refine ⟨κ,hκ,?_⟩
  filter_upwards [hg, eventually_gt_atTop 0] with z hz ht
  have hp := Real.rpow_pos_of_pos ht (p : ℝ)
  rw [normalized a _ _ _ ht] at hz
  obtain ⟨ho,he⟩ := hz
  constructor
  · rw [map_smul, smul_eq_mul, abs_mul, abs_of_pos (inv_pos.mpr hp), inv_mul_eq_div] at ho
    exact (le_div_iff₀ hp).mp ho
  · intro hm
    specialize he hm
    rw [map_smul, norm_smul, norm_smul, mul_pow, mul_pow, mul_left_comm, ← mul_sub] at he
    exact le_of_mul_le_mul_left he (sq_pos_of_ne_zero (norm_ne_zero_iff.mpr (inv_ne_zero hp.ne')))

/-- Every returned failure, on the original (uncollected) value. Orthogonality
    and row facts need hold only for surviving atoms. -/
theorem refute_sound {t : Term} {size : Exp} {fixed : Nat} {write : Bool} {v : Witness}
    (h : v ∈ refute t size fixed write) (a : Assignment V v.failure.target)
    (hv : Valid a (normal t)) (r : Rows V) (hr : RowLaw a r (normal t) size fixed v) :
    (∀ q ∈ v.ray, 0 ≤ q.2) ∧ ¬ Premise a r (value a v.ray t) v.failure ∧
    Visible a r (value a v.ray t) v.order v.failure := by
  obtain ⟨f,_,hf⟩ := List.mem_filterMap.mp h
  have ok := List.find?_some hf
  simp only [accepts, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq,
    Option.any_eq_true, bne_iff_ne] at ok
  obtain ⟨⟨hw,hg⟩, c, hc, hn⟩ := ok
  have hl := read_sound a v.ray (normal t) hv v.order (v.failure.strong (normal t) fixed)
    (by cases v.failure <;> simp [Failure.strong, Failure.target]) c hc
  have eq : eval a v.ray (normal t) v.order =ᶠ[atTop] eval a v.ray t v.order := by
    filter_upwards [eventually_gt_atTop 0] with z hz
    rw [normalized a _ _ _ hz, normalized a _ t _ hz, normal_value a _ _ hz]
  have hl' : Leads a (eval a v.ray t v.order) (v.failure.strong (normal t) fixed) c :=
    ⟨hl.bounded.congr' eq EventuallyEq.rfl, hl.weak.congr' (eq.mono fun _ he => congrArg _ he),
     fun hb => (hl.strong hb).congr' eq⟩
  refine ⟨hw, mt (rescale a v.order) ?_, ?_⟩
  · rcases v with ⟨g,w,p⟩
    cases g with
    | share => exact share_fails a hn (hl'.strong rfl) (hr.1 rfl)
    | mean =>
      obtain ⟨hj,ht,hfix⟩ := hr.2 rfl
      simp only [Bool.or_eq_true, bne_iff_ne, decide_eq_true_eq] at hg
      rcases hg with (bad | grow) | many
      · exact (bad rfl).elim
      · exact mean_fails a hn hl' (ht grow) hj
      intro he
      have law := hfix many
      by_cases base : (basis (normal t)).isSome = true
      case neg =>
        have hs := hl'.strong (by simp [Failure.strong, many, Option.not_isSome_iff_eq_none.mp base])
        exact share_fails a hn hs law.kills (fixed_share a law.many he)
      obtain ⟨κ,hκ,hgap⟩ := gap a (r := r) (f := .mean) hn hl' (fun _ => hj)
      obtain ⟨z,hz,hid,hp,hcnt,hobs⟩ := ((eventually_gt_atTop (0 : ℝ)).and
        ((fixed_identity a w rfl law base).and (he.and (law.many.and hgap)))).exists
      rw [normalized a _ _ _ hz, map_smul, norm_smul, norm_smul, mul_pow, mul_pow,
        ← mul_left_comm] at hp
      dsimp only at hid
      rw [normal_value a w z hz] at hid
      have hd := mul_left_cancel₀ (pow_ne_zero 2 (norm_ne_zero_iff.mpr (inv_ne_zero (Real.rpow_pos_of_pos hz (p : ℝ)).ne'))) hp
      have hpos : 0 < 1 - 1 / r.count z := by
        exact sub_pos.mpr ((div_lt_one (by linarith : 0 < r.count z)).mpr (by linarith))
      have hzero := mul_left_cancel₀ hpos.ne' (hid.symm.trans hd)
      have hm := sub_eq_self.mp hzero
      have hc0 := sq_eq_zero_iff.mp hm
      rw [normalized a _ _ _ hz, map_smul, hc0, smul_zero, abs_zero] at hobs
      exact hκ.not_ge hobs.1
    | write =>
      intro he
      simp only [Premise] at he
      have hz : (c : ℝ) = 0 := tendsto_nhds_unique hl'.weak (tendsto_const_nhds.congr' (he.mono fun _ h => h.symm))
      exact hn (by exact_mod_cast hz)
  · exact visible a _ (gap a hn hl' (fun he => (hr.2 he).1))

end
end TensorEngine.Core.Lineage
