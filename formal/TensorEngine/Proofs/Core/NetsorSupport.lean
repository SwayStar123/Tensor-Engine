/- A support calculus at frozen moments. It proves the two facts the init tape needs:
   positive second moment for a matrix input and no atom at zero for a relu gate. -/
import TensorEngine.Proofs.Core.NetsorDenote

open MeasureTheory
noncomputable section

namespace TensorEngine.Core.Netsor
open TensorEngine.Programs TensorEngine.Programs.GenX.NonSmooth

theorem ScalarMap.fn_pos (k : ScalarMap) (x : ℝ) : 0 < k.fn x := by
  obtain ⟨ε, h⟩ := k
  have hε : (0 : ℝ) < ε := by exact_mod_cast h
  exact one_div_pos.mpr (Real.sqrt_pos.mpr (add_pos_of_nonneg_of_pos (le_max_right x 0) hε))

namespace Support

variable {a : ℕ} {rank : Fin a → ℕ} {f g : (Fin a → ℝ) → ℝ} {x y : Support}

/-- A continuous row ignoring higher coordinates; no nonzero claim. -/
def Below (rank : Fin a → ℕ) (i : ℕ) (f : (Fin a → ℝ) → ℝ) : Prop :=
  Continuous f ∧ ∀ j, i < rank j → ∀ ξ t, f (Function.update ξ j t) = f ξ

/-- Triangularity at a leading coordinate. No independence between the operands of a sum is needed. -/
def Line (rank : Fin a → ℕ) (i : ℕ) (f : (Fin a → ℝ) → ℝ) : Prop :=
  Continuous f ∧ (∀ j, i < rank j → ∀ ξ t, f (Function.update ξ j t) = f ξ) ∧
    ∃ j, rank j = i ∧ ∀ ξ, ∃ α β : ℝ, α ≠ 0 ∧ ∀ t, f (Function.update ξ j t) = α * t + β

def Holds (s : Support) (rank : Fin a → ℕ) (f : (Fin a → ℝ) → ℝ) : Prop :=
  s ≠ .unknown → PB f ∧ match s with
    | .fixed => ∃ c, f = fun _ => c
    | .unit => ∃ c, c ≠ 0 ∧ f = fun _ => c
    | .affine i => Line rank i f
    | .bounded i => Below rank i f
    | .diffuse => ∀ᵐ ξ ∂stdPi a, f ξ ≠ 0
    | .live => Filter.Frequently (fun ξ => f ξ ≠ 0) (MeasureTheory.ae (stdPi a))
    | .unknown => True

theorem unknown_holds : Holds .unknown rank f := fun h => absurd rfl h

theorem fixed_holds (c : ℝ) : Holds .fixed rank (fun _ : Fin a → ℝ => c) :=
  fun _ => ⟨PB.const _, c, rfl⟩

theorem unit_holds {c : ℝ} (hc : c ≠ 0) : Holds .unit rank (fun _ : Fin a → ℝ => c) :=
  fun _ => ⟨PB.const _, c, hc, rfl⟩

theorem coord_holds (rank : Fin a → ℕ) (j : Fin a) :
    Holds (.affine (rank j)) rank (fun ξ => ξ j) := by
  refine fun _ => ⟨PB.coord j, continuous_apply j, fun k hk ξ t => ?_, j, rfl,
    fun ξ => ⟨1, 0, one_ne_zero, fun t => by simp⟩⟩
  exact Function.update_of_ne (show j ≠ k from fun h => hk.ne (congrArg rank h)) _ _

theorem Holds.const (h : Holds x rank f) (hs : x.scalar = true) : ∃ c, f = fun _ => c := by
  cases x <;> simp [scalar] at hs
  · exact (h (by decide)).2
  · obtain ⟨c, -, he⟩ := (h (by decide)).2
    exact ⟨c, he⟩

theorem Holds.nz (h : Holds x rank f) (hs : x.ae = true) : ∀ᵐ ξ ∂stdPi a, f ξ ≠ 0 := by
  cases x <;> simp [Support.ae] at hs
  · obtain ⟨c, hc, rfl⟩ := (h (by decide)).2
    exact ae_of_all _ fun _ => hc
  · obtain ⟨hf, -, -, j, -, hj⟩ := h (by simp)
    rw [ae_iff]
    simpa using stdPi_zero_null_of_affine j hf.1 hj
  · exact (h (by decide)).2

theorem Holds.freq (h : Holds x rank f) (hs : x.positive = true) : Filter.Frequently (fun ξ => f ξ ≠ 0) (MeasureTheory.ae (stdPi a)) := by
  rcases Bool.or_eq_true_iff.mp hs with hx | hx
  · exact (h.nz hx).frequently
  · obtain rfl : x = .live := by simpa using hx
    exact (h (by decide)).2

theorem Holds.integral_pos (h : Holds x rank f) (hs : x.positive = true) {c : ℝ} (hc : c ≠ 0) :
    0 < ∫ ξ, (c * f ξ) * (c * f ξ) ∂stdPi a := by
  have hb := (PB.const c).mul (h (by intro he; simp [he, positive, Support.ae] at hs)).1
  rw [integral_pos_iff_support_of_nonneg (fun _ => mul_self_nonneg _) (hb.integrable_mul hb)]
  have hn := h.freq hs
  rw [Filter.Frequently, ae_iff] at hn
  simpa [Function.support, hc, pos_iff_ne_zero] using hn

theorem Holds.add_lower {i : ℕ} (h : Holds (.affine i) rank f) (hg : PB g) (hc : Continuous g)
    (hl : ∀ j, i ≤ rank j → ∀ ξ t, g (Function.update ξ j t) = g ξ) :
    Holds (.affine i) rank (fun ξ => f ξ + g ξ) := by
  obtain ⟨hb, hf, ho, j, hj, hline⟩ := h (by simp)
  refine fun _ => ⟨hb.add hg, hf.add hc, fun k hk ξ t => ?_, j, hj, fun ξ => ?_⟩
  · simp only [ho k hk, hl k hk.le]
  · obtain ⟨α, β, ha, he⟩ := hline ξ
    exact ⟨α, β + g ξ, ha, fun t => by simp only [he, hl j hj.ge, add_assoc]⟩

theorem Holds.add_const {i : ℕ} (h : Holds (.affine i) rank f) (k : Holds y rank g) (hs : y.scalar = true) :
    Holds (.affine i) rank (fun ξ => f ξ + g ξ) := by
  obtain ⟨c, rfl⟩ := k.const hs
  exact h.add_lower (PB.const _) continuous_const fun _ _ _ _ => rfl

theorem Holds.bound {i : ℕ} (h : Holds (.affine i) rank f) : Holds (.bounded i) rank f := by
  obtain ⟨hb, hc, ho, -⟩ := h (by simp)
  exact fun _ => ⟨hb, hc, ho⟩

theorem Holds.constant_bound {i : ℕ} (h : Holds x rank f) (hs : x.scalar = true) : Holds (.bounded i) rank f := by
  obtain ⟨c, rfl⟩ := h.const hs
  exact fun _ => ⟨PB.const _, continuous_const, fun _ _ _ _ => rfl⟩

theorem Holds.add_bounded {i j k : ℕ} (h : Holds (.bounded i) rank f) (h' : Holds (.bounded j) rank g)
    (hi : i ≤ k) (hj : j ≤ k) : Holds (.bounded k) rank (fun ξ => f ξ + g ξ) := by
  obtain ⟨hb, hc, ho⟩ := h (by simp)
  obtain ⟨hb', hc', ho'⟩ := h' (by simp)
  exact fun _ => ⟨hb.add hb', hc.add hc', fun t ht ξ x => by
    simp only [ho t (hi.trans_lt ht), ho' t (hj.trans_lt ht)]⟩

/-- A strictly higher slope survives even when lower coordinates cancel. -/
theorem Holds.above {i j : ℕ} (h : Holds (.affine i) rank f) (k : Holds (.bounded j) rank g) (hlt : j < i) :
    Holds (.affine i) rank (fun ξ => f ξ + g ξ) := by
  obtain ⟨hb, hc, ho⟩ := k (by simp)
  exact h.add_lower hb hc fun l hl => ho l (hlt.trans_le hl)

theorem Holds.add (h : Holds x rank f) (k : Holds y rank g) : Holds (x.add y) rank (fun ξ => f ξ + g ξ) := by
  unfold Support.add
  split
  · rename_i h1
    obtain ⟨c, rfl⟩ := h.const (Bool.and_eq_true_iff.mp h1).1
    obtain ⟨d, rfl⟩ := k.const (Bool.and_eq_true_iff.mp h1).2
    exact fixed_holds (c + d)
  · split
    · split_ifs with h1 h2
      · simpa only [add_comm] using k.above h.bound h1
      · exact h.above k.bound h2
      · exact h.bound.add_bounded k.bound le_rfl (not_lt.mp h1)
    · split
      · exact h.above k ‹_›
      · exact h.bound.add_bounded k (by omega) le_rfl
    · split
      · simpa only [add_comm] using k.above h ‹_›
      · exact h.add_bounded k.bound le_rfl (by omega)
    · exact h.add_bounded k (le_max_left _ _) (le_max_right _ _)
    · split
      · exact h.add_const k ‹_›
      · exact unknown_holds
    · split
      · simpa only [add_comm] using k.add_const h ‹_›
      · exact unknown_holds
    · split
      · exact h.add_bounded (k.constant_bound ‹_›) le_rfl le_rfl
      · exact unknown_holds
    · split
      · exact (h.constant_bound ‹_›).add_bounded k le_rfl le_rfl
      · exact unknown_holds
    · exact unknown_holds

theorem Holds.scale (h : Holds x rank f) {c : ℝ} (hc : c ≠ 0) : Holds x rank (fun ξ => c * f ξ) := by
  intro hx
  obtain ⟨hb, hp⟩ := h hx
  refine ⟨(PB.const c).mul hb, ?_⟩
  cases x with
  | unknown => contradiction
  | fixed =>
    obtain ⟨d, rfl⟩ := hp
    exact ⟨c * d, rfl⟩
  | unit =>
    obtain ⟨d, hd, rfl⟩ := hp
    exact ⟨c * d, mul_ne_zero hc hd, rfl⟩
  | affine i =>
    obtain ⟨hf, ho, j, heq, hj⟩ := hp
    refine ⟨continuous_const.mul hf, fun k hk ξ t => by simp only [ho k hk], j, heq, fun ξ => ?_⟩
    obtain ⟨α, β, ha, he⟩ := hj ξ
    exact ⟨c * α, c * β, mul_ne_zero hc ha, fun t => by simp only [he, mul_add, mul_assoc]⟩
  | bounded i =>
    obtain ⟨hc', ho⟩ := hp
    exact ⟨continuous_const.mul hc', fun k hk ξ t => by simp only [ho k hk]⟩
  | diffuse => exact Filter.Eventually.mono hp fun _ => mul_ne_zero hc
  | live => exact Filter.Frequently.mono hp fun _ => mul_ne_zero hc

theorem Holds.pb (h : Holds x rank f) (hs : x.positive = true) : PB f :=
  (h (by intro he; simp [he, positive, Support.ae] at hs)).1

theorem Holds.times (h : Holds x rank f) (k : Holds y rank g) (hx : x.ae = true) (hy : y.positive = true) :
    Holds .live rank (fun ξ => f ξ * g ξ) := by
  refine fun _ => ⟨(h.pb (by simp [positive, hx])).mul (k.pb hy), ?_⟩
  exact ((k.freq hy).and_eventually (h.nz hx)).mono fun _ hp => mul_ne_zero hp.2 hp.1

theorem Holds.mul (h : Holds x rank f) (k : Holds y rank g) : Holds (x.mul y) rank (fun ξ => f ξ * g ξ) := by
  unfold Support.mul
  split_ifs with h1 h2 h3 h4 h5
  · obtain rfl : x = .unit := by simpa using h1
    obtain ⟨c, hc, rfl⟩ := (h (by decide)).2
    exact k.scale hc
  · obtain rfl : y = .unit := by simpa using h2
    obtain ⟨c, hc, rfl⟩ := (k (by decide)).2
    simpa only [mul_comm c] using h.scale hc
  · obtain ⟨c, rfl⟩ := h.const (Bool.and_eq_true_iff.mp h3).1
    obtain ⟨d, rfl⟩ := k.const (Bool.and_eq_true_iff.mp h3).2
    exact fixed_holds (c * d)
  · obtain ⟨hx, hy⟩ := Bool.and_eq_true_iff.mp h4
    refine fun _ => ⟨(h.pb (by simp [positive, hx])).mul (k.pb (by simp [positive, hy])), ?_⟩
    filter_upwards [h.nz hx, k.nz hy] with ξ hf hg
    exact mul_ne_zero hf hg
  · simp only [Bool.and_eq_true, Bool.or_eq_true] at h5
    rcases h5 with ⟨hx, hy⟩ | ⟨hy, hx⟩
    · exact h.times k hx hy
    · simpa only [mul_comm] using k.times h hy hx
  · exact unknown_holds

theorem Holds.act {i : ℕ} (h : Holds (.affine i) rank f) (k : Kernel) : Holds .live rank (fun ξ => k.fn (f ξ)) := by
  obtain ⟨hb, hf, -, j, -, hj⟩ := h (by simp)
  refine fun _ => ⟨hb.comp_fn k.fn_continuous k.fn_abs, ?_⟩
  obtain ⟨α, β, ha, he⟩ := hj 0
  have heq : f (Function.update 0 j ((1 - β) / α)) = 1 := by
    rw [he, mul_div_cancel₀ _ ha]
    ring
  have := isOpenPosMeasure_stdPi a
  have hopen : IsOpen {ξ | k.fn (f ξ) ≠ 0} := isOpen_ne_fun (k.fn_continuous.comp hf) continuous_const
  have hpos := hopen.measure_pos (stdPi a) ⟨Function.update 0 j ((1 - β) / α), by simpa [heq] using k.fn_one_ne⟩
  exact frequently_ae_iff.mpr hpos.ne'

end Support

theorem Prog.support_with_seed {p : Prog} {μ : Model} {a : ℕ} {g v : ℕ → Support} {seedLaw : Support}
    {rank : Fin a → ℕ} (hκ : ∀ q < p.params.length, μ.κ q ≠ 0)
    (U : (Fin a → ℝ) → ℕ → ℝ) (M : ℕ → ℝ) (r : ℕ)
    (hs : Support.Holds seedLaw rank (fun ξ => (p.lower μ.dOut .seed).eval μ (U ξ) M r))
    (hg : ∀ j, Support.Holds (g j) rank (fun ξ => U ξ (p.gStage μ.dOut j)))
    (hv : ∀ i, Support.Holds (v i) rank (fun ξ => U ξ i)) :
    ∀ e : Expr, Support.Holds (e.support g v p.params.length seedLaw) rank
      (fun ξ => (p.lower μ.dOut e).eval μ (U ξ) M r) := by
  intro e
  induction e with
  | lit q =>
    simp only [Expr.support, Expr.supportStep, Expr.fold, Prog.lower, Term.eval]
    split
    · exact Support.fixed_holds _
    · exact Support.unit_holds (by exact_mod_cast ‹q ≠ 0›)
  | c q =>
    simp only [Expr.support, Expr.supportStep, Expr.fold, Prog.lower, Term.eval]
    by_cases h : q < p.params.length
    · rw [ite_eq_left h]
      exact Support.unit_holds (hκ q h)
    · rw [ite_eq_right h]
      exact Support.fixed_holds _
  | seed => exact hs
  | g j => exact hg j
  | v i => exact hv i
  | mom j => exact Support.fixed_holds _
  | map k e ih =>
    simp only [Expr.support, Expr.supportStep, Expr.fold, Prog.lower, Term.eval]
    split
    · obtain ⟨c, h⟩ := ih.const ‹_›
      simp only [fun ξ => congrFun h ξ]
      exact Support.unit_holds (k.fn_pos c).ne'
    · exact Support.unknown_holds
  | act k e ih =>
    change (e.support g v p.params.length seedLaw).act.Holds rank _
    cases he : e.support g v p.params.length seedLaw <;> rw [he] at ih
    case affine i => exact ih.act k
    case fixed | unit =>
      obtain ⟨c, h⟩ := ih.const rfl
      simp only [Prog.lower, Term.eval, fun ξ => congrFun h ξ]
      exact Support.fixed_holds _
    all_goals exact Support.unknown_holds
  | add x y ix iy =>
    exact ix.add iy
  | mul x y ix iy =>
    exact ix.mul iy
  | vjp _ _ _ _ _ => exact Support.unknown_holds

-- A higher coordinate survives a tied pair, including exact cancellation.
#guard
  let y := Support.affine 0
  let x := Support.affine 1
  let neg := Support.unit.mul y
  let sum := (y.add neg).add x
  !(y.add neg).positive && (y.add y).add x == x && sum == x && y.add (neg.add x) == sum

end TensorEngine.Core.Netsor
