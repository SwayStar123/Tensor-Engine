/- Init lineage in an RMS space (e.g. L² of draw and uniform entry). Rows can grow:
   embed them as step functions; neither normalized sources nor projections need converge.
   Independence is needed only via zero pairings, and not at all for smaller remainders. -/
import Mathlib.Analysis.SpecialFunctions.Pow.Asymptotics
import TensorEngine.Core.Lineage

namespace TensorEngine.Core.Lineage

open Filter Asymptotics TensorEngine.Rules
open scoped Topology
noncomputable section

variable {V : Type} [NormedAddCommGroup V] [NormedSpace ℝ V]

/-- Sources after dividing out their declared powers. A key indexes a source pulled
    back through a coordinate map. The observable is expectation (uniform target)
    or E[x b]/E[x²] for normalized stream x (bounded by attainment). -/
structure Assignment (V : Type) [NormedAddCommGroup V] [NormedSpace ℝ V] (k : Key) where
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

/-- The only statistical metadata the term consumes. In particular, different
    coordinate maps of the same source need not be independent. -/
def Valid : Term → Prop
  | .source i _ o => o = true → ∀ᶠ t in atTop, a.obs t (a.src i t) = 0
  | .mul _ _ x | .bend _ _ x => Valid x
  | .add x y => Valid x ∧ Valid y

/-- Evaluation divided by t^p. Multiplication by t^m shifts the divisor to
    t^(p-m); addition and homogeneous scalar maps commute with the divisor. -/
def eval (w : Ray) : Term → Rat → ℝ → V
  | .source i s _, p, t => t ^ ((rate w s : ℝ) - p) • a.src i t
  | .mul c m x, p, t => (c : ℝ) • eval w x (p - shift w m) t
  | .add x y, p, t => eval w x p t + eval w y p t
  | .bend l r x, p, t => a.bend l r (eval w x p t)

/-- Original (not rescaled) input to the statistic or write at size t on w. -/
def value (w : Ray) : Term → ℝ → V
  | .source i s _, t => t ^ (rate w s : ℝ) • a.src i t
  | .mul c m x, t => (c : ℝ) • t ^ (shift w m : ℝ) • value w x t
  | .add x y, t => value w x t + value w y t
  | .bend l r x, t => a.bend l r (value w x t)

private theorem normalized (w : Ray) (x : Term) (p : Rat) {t : ℝ} (ht : 0 < t) :
    eval a w x p t = (t ^ (p : ℝ))⁻¹ • value a w x t := by
  induction x generalizing p with
  | source i s o =>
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
  | source i s o =>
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
    have eq : eval a w (.source i s o) p = a.src i := by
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

def RowLaw (r : Rows V) (size : Exp) (v : Witness) : Prop :=
  (v.failure = .share → ∀ t, r.center t a.unit = 0) ∧
  (v.failure = .mean →
    (∀ t x, (a.obs t x) ^ 2 ≤ ‖x‖ ^ 2 - ‖r.center t x‖ ^ 2) ∧
    (0 < shift v.ray size → Tendsto r.count atTop atTop))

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

private theorem mean_fails {r : Rows V} {x : ℝ → V} {c : Rat} (hc : c ≠ 0)
    (hx : Leads a x false c) (hg : Tendsto r.count atTop atTop)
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

private theorem accepted {t : Term} {size : Exp} {v : Witness} {fs : List Failure}
    (h : fs.findSome? (fun f => (candidates t size f).find? (accepts t size)) = some v) :
    accepts t size v = true := by
  induction fs with
  | nil => simp at h
  | cons f fs ih =>
    cases he : (candidates t size f).find? (accepts t size) with
    | none => exact ih (by simpa [List.findSome?, he] using h)
    | some u =>
      have huv : u = v := by simpa [List.findSome?, he] using h
      exact huv ▸ List.find?_some he

/-- The actual ray search, for every assignment satisfying the source bounds and
    declared zero pairings (in particular independent centred unit-scale draws).
    No hypothesis on the search, signs of offsets, or absence of cancellations. -/
theorem refute_sound {t : Term} {size : Exp} {write : Bool} {v : Witness}
    (h : refute t size write = some v) (a : Assignment V v.failure.target)
    (hv : Valid a t) (r : Rows V) (hr : RowLaw a r size v) :
    (∀ q ∈ v.ray, 0 ≤ q.2) ∧ ¬ Premise a r (value a v.ray t) v.failure := by
  have ok := accepted (t := t) (size := size) (fs := if write then [.write] else [.share, .mean]) h
  simp only [accepts, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq,
    Option.any_eq_true, bne_iff_ne] at ok
  obtain ⟨⟨hw,hg⟩, c, hc, hn⟩ := ok
  refine ⟨hw, mt (rescale a v.order) ?_⟩
  have hl := read_sound a v.ray t hv v.order v.failure.strong
    (by cases v.failure <;> simp [Failure.strong, Failure.target]) c hc
  rcases v with ⟨f,w,p⟩
  cases f with
  | share => exact share_fails a hn (hl.strong rfl) (hr.1 rfl)
  | mean =>
    obtain ⟨hj,ht⟩ := hr.2 rfl
    exact mean_fails a hn hl (ht (by simpa using hg)) hj
  | write =>
    intro he
    simp only [Premise] at he
    have hz : (c : ℝ) = 0 := tendsto_nhds_unique hl.weak (tendsto_const_nhds.congr' (he.mono fun _ h => h.symm))
    exact hn (by exact_mod_cast hz)

end
end TensorEngine.Core.Lineage
