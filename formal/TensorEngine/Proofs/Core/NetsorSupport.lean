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

variable {a : ℕ} {f g : (Fin a → ℝ) → ℝ} {x y : Support}

/-- A continuous row taking every real value along one coordinate with nonzero slope. -/
def Line (f : (Fin a → ℝ) → ℝ) : Prop :=
  Continuous f ∧ ∃ j, ∀ ξ, ∃ α β : ℝ, α ≠ 0 ∧ ∀ t, f (Function.update ξ j t) = α * t + β

def Holds (s : Support) (f : (Fin a → ℝ) → ℝ) : Prop :=
  s ≠ .unknown → PB f ∧ match s with
    | .fixed => ∃ c, f = fun _ => c
    | .unit => ∃ c, c ≠ 0 ∧ f = fun _ => c
    | .affine => Line f
    | .diffuse => ∀ᵐ ξ ∂stdPi a, f ξ ≠ 0
    | .live => Filter.Frequently (fun ξ => f ξ ≠ 0) (MeasureTheory.ae (stdPi a))
    | .unknown => True

theorem unknown_holds : Holds .unknown f := fun h => absurd rfl h

theorem fixed_holds (c : ℝ) : Holds .fixed (fun _ : Fin a → ℝ => c) :=
  fun _ => ⟨PB.const _, c, rfl⟩

theorem unit_holds {c : ℝ} (hc : c ≠ 0) : Holds .unit (fun _ : Fin a → ℝ => c) :=
  fun _ => ⟨PB.const _, c, hc, rfl⟩

theorem affine_holds {w : Fin a → ℝ} (hw : ∃ j, w j ≠ 0) :
    Holds .affine (fun ξ => ∑ j, w j * ξ j) := by
  obtain ⟨j, hj⟩ := hw
  refine fun _ => ⟨PB.finset_sum _ (fun i _ => (PB.const _).mul (PB.coord i)),
    continuous_finsetSum _ (fun i _ => continuous_const.mul (continuous_apply i)), j,
    fun ξ => ⟨w j, ∑ i ∈ Finset.univ.erase j, w i * ξ i, hj, fun t => ?_⟩⟩
  dsimp only
  rw [← Finset.add_sum_erase _ _ (Finset.mem_univ j), Function.update_self]
  exact congrArg _ (Finset.sum_congr rfl fun i hi => by rw [Function.update_of_ne (Finset.mem_erase.mp hi).1])

theorem Holds.const (h : Holds x f) (hs : x.scalar = true) : ∃ c, f = fun _ => c := by
  cases x <;> simp [scalar] at hs
  · exact (h (by decide)).2
  · obtain ⟨c, -, he⟩ := (h (by decide)).2
    exact ⟨c, he⟩

theorem Holds.nz (h : Holds x f) (hs : x.ae = true) : ∀ᵐ ξ ∂stdPi a, f ξ ≠ 0 := by
  cases x <;> simp [Support.ae] at hs
  · obtain ⟨c, hc, rfl⟩ := (h (by decide)).2
    exact ae_of_all _ fun _ => hc
  · obtain ⟨hf, -, j, hj⟩ := h (by decide)
    rw [ae_iff]
    simpa using stdPi_zero_null_of_affine j hf.1 hj
  · exact (h (by decide)).2

theorem Holds.freq (h : Holds x f) (hs : x.positive = true) : Filter.Frequently (fun ξ => f ξ ≠ 0) (MeasureTheory.ae (stdPi a)) := by
  rcases Bool.or_eq_true_iff.mp hs with hx | hx
  · exact (h.nz hx).frequently
  · obtain rfl : x = .live := by simpa using hx
    exact (h (by decide)).2

theorem Holds.integral_pos (h : Holds x f) (hs : x.positive = true) {c : ℝ} (hc : c ≠ 0) :
    0 < ∫ ξ, (c * f ξ) * (c * f ξ) ∂stdPi a := by
  have hb := (PB.const c).mul (h (by intro he; simp [he, positive, Support.ae] at hs)).1
  rw [integral_pos_iff_support_of_nonneg (fun _ => mul_self_nonneg _) (hb.integrable_mul hb)]
  have hn := h.freq hs
  rw [Filter.Frequently, ae_iff] at hn
  simpa [Function.support, hc, pos_iff_ne_zero] using hn

theorem Line.shift (hf : Line f) (c : ℝ) : Line (fun ξ => f ξ + c) := by
  obtain ⟨h, j, hj⟩ := hf
  refine ⟨h.add continuous_const, j, fun ξ => ?_⟩
  obtain ⟨α, β, ha, he⟩ := hj ξ
  exact ⟨α, β + c, ha, fun t => by simp only [he, add_assoc]⟩

theorem Holds.add_const (h : Holds .affine f) (c : ℝ) : Holds .affine (fun ξ => f ξ + c) := by
  obtain ⟨hf, hl⟩ := h (by decide)
  exact fun _ => ⟨hf.add (PB.const c), Line.shift hl _⟩

theorem Holds.add (h : Holds x f) (k : Holds y g) : Holds (x.add y) (fun ξ => f ξ + g ξ) := by
  unfold Support.add
  split_ifs with h1 h2
  · obtain ⟨c, rfl⟩ := h.const (Bool.and_eq_true_iff.mp h1).1
    obtain ⟨d, rfl⟩ := k.const (Bool.and_eq_true_iff.mp h1).2
    exact fixed_holds (c + d)
  · simp only [Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq] at h2
    rcases h2 with ⟨hx, rfl⟩ | ⟨hy, rfl⟩
    · obtain ⟨c, rfl⟩ := h.const hx
      simpa only [add_comm c] using k.add_const c
    · obtain ⟨c, rfl⟩ := k.const hy
      exact h.add_const c
  · exact unknown_holds

theorem Holds.scale (h : Holds x f) {c : ℝ} (hc : c ≠ 0) : Holds x (fun ξ => c * f ξ) := by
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
  | affine =>
    obtain ⟨hf, j, hj⟩ := hp
    refine ⟨continuous_const.mul hf, j, fun ξ => ?_⟩
    obtain ⟨α, β, ha, he⟩ := hj ξ
    exact ⟨c * α, c * β, mul_ne_zero hc ha, fun t => by simp only [he, mul_add, mul_assoc]⟩
  | diffuse => exact Filter.Eventually.mono hp fun _ => mul_ne_zero hc
  | live => exact Filter.Frequently.mono hp fun _ => mul_ne_zero hc

theorem Holds.pb (h : Holds x f) (hs : x.positive = true) : PB f :=
  (h (by intro he; simp [he, positive, Support.ae] at hs)).1

theorem Holds.times (h : Holds x f) (k : Holds y g) (hx : x.ae = true) (hy : y.positive = true) :
    Holds .live (fun ξ => f ξ * g ξ) := by
  refine fun _ => ⟨(h.pb (by simp [positive, hx])).mul (k.pb hy), ?_⟩
  exact ((k.freq hy).and_eventually (h.nz hx)).mono fun _ hp => mul_ne_zero hp.2 hp.1

theorem Holds.mul (h : Holds x f) (k : Holds y g) : Holds (x.mul y) (fun ξ => f ξ * g ξ) := by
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

theorem Holds.act (h : Holds .affine f) (k : Kernel) : Holds .live (fun ξ => k.fn (f ξ)) := by
  obtain ⟨hb, hf, j, hj⟩ := h (by decide)
  refine fun _ => ⟨hb.comp_fn k.fn_continuous k.fn_abs, ?_⟩
  obtain ⟨α, β, ha, he⟩ := hj 0
  have heq : f (Function.update 0 j ((1 - β) / α)) = 1 := by rw [he, mul_div_cancel₀ _ ha]; ring
  have := isOpenPosMeasure_stdPi a
  have hopen : IsOpen {ξ | k.fn (f ξ) ≠ 0} := isOpen_ne_fun (k.fn_continuous.comp hf) continuous_const
  have hpos := hopen.measure_pos (stdPi a) ⟨Function.update 0 j ((1 - β) / α), by simpa [heq] using k.fn_one_ne⟩
  exact frequently_ae_iff.mpr hpos.ne'

end Support

theorem Prog.support_with_seed {p : Prog} {μ : Model} {a : ℕ} {gaussian : Expr → Bool} {seedLaw : Support} (hκ : ∀ q < p.params.length, μ.κ q ≠ 0)
    (U : (Fin a → ℝ) → ℕ → ℝ) (M : ℕ → ℝ) (r : ℕ)
    (hs : Support.Holds seedLaw (fun ξ => (p.lower μ.dOut .seed).eval μ (U ξ) M r))
    (hline : ∀ x, gaussian x = true → x.ZFree p.zeroVec →
      Support.Holds .affine (fun ξ => (p.lower μ.dOut x).eval μ (U ξ) M r)) :
    ∀ e : Expr, e.ZFree p.zeroVec →
      Support.Holds (e.support gaussian p.params.length seedLaw) (fun ξ => (p.lower μ.dOut e).eval μ (U ξ) M r) := by
  unfold Expr.support
  intro e
  induction e with
  | lit q =>
    intro _
    simp only [Expr.summary, resolve, Prog.lower, Term.eval]
    split
    · exact Support.fixed_holds _
    · exact Support.unit_holds (by exact_mod_cast ‹q ≠ 0›)
  | c q =>
    intro _
    simp only [Expr.summary, resolve, Prog.lower, Term.eval]
    by_cases h : q < p.params.length
    · rw [ite_eq_left h]
      exact Support.unit_holds (hκ q h)
    · rw [ite_eq_right h]
      exact Support.fixed_holds _
  | seed => exact fun _ => hs
  | mom j => exact fun _ => Support.fixed_holds _
  | map k e ih =>
    intro hz
    rw [Expr.summary, resolve]
    simp only [Prog.lower, Term.eval]
    split
    · rename_i hs
      obtain ⟨c, h⟩ := (ih hz).const hs
      simp only [fun ξ => congrFun h ξ]
      exact Support.unit_holds (k.fn_pos c).ne'
    · exact Support.unknown_holds
  | act k e ih =>
    intro hz
    rw [Expr.summary, resolve]
    simp only [beq_iff_eq]
    split
    · rename_i he
      have h := ih hz
      rw [he] at h
      exact h.act k
    · exact Support.unknown_holds
  | add x y ix iy =>
    intro hz
    rw [Expr.summary]
    split
    · rw [resolve]
      split
      · exact hline _ ‹_› hz
      · exact Support.unknown_holds
    · exact (ix hz.1).add (iy hz.2)
  | mul x y ix iy =>
    intro hz
    rw [Expr.summary]
    split
    · rename_i hg
      rw [resolve, ite_eq_left hg]
      exact hline _ hg hz
    · exact (ix hz.2.1).mul (iy hz.2.2)
  | g j | v j =>
    intro hz
    simp only [Expr.summary, resolve]
    split
    · exact hline _ ‹_› hz
    · exact Support.unknown_holds
  | vjp _ _ _ _ _ => exact fun _ => Support.unknown_holds

theorem Prog.support_sound {p : Prog} {μ : Model} {a b : ℕ} (hκ : ∀ q < p.params.length, μ.κ q ≠ 0)
    (U : (Fin a → ℝ) → ℕ → ℝ) (M : ℕ → ℝ) (r : ℕ)
    (hline : ∀ x, p.atInit.gaussAt b x = true → x.ZFree p.zeroVec →
      Support.Holds .affine (fun ξ => (p.lower μ.dOut x).eval μ (U ξ) M r)) :
    ∀ e : Expr, e.ZFree p.zeroVec →
      Support.Holds (p.atInit.support b e) (fun ξ => (p.lower μ.dOut e).eval μ (U ξ) M r) :=
  Prog.support_with_seed hκ U M r Support.unknown_holds hline

end TensorEngine.Core.Netsor
