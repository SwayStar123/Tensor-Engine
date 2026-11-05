/- Gaussian witness inputs on the width ray: a scaled row of the `input` source's block (`gaussRow`), within an exact
   certificate with entry fourth moment 3 at its scale's exponent (also `gmix = 1`: a point-mass mixture); and a step
   input (`gaussStep`) whose change, when it changes, is an independent row of scale N^(-1/2), exact at any order; and
   a step node's certificate on known inputs (`StepNode.certify_of`). -/
import TensorEngine.AbsInt.StepWitnessHidden

namespace TensorEngine.AbsInt

open Rules Exp MeasureTheory ProbabilityTheory

/-- Row `k` of the `input` source's block scaled by `s N`: entries `s N ω (2⌈N⌉ + k, j)`, iid N(0, s N²). -/
noncomputable def gaussRow (k : ℕ) (s : ℝ → ℝ) (N : ℝ) (ω : WΩ) (j : ℕ) : ℝ := s N * ω (2 * ⌈N⌉₊ + k, j)

/-- `gaussRow`'s average `p`-th absolute moment over `d > 0` entries: `|s N|^p E|Z|^p`. -/
theorem gaussRow_moment (k p : ℕ) (s : ℝ → ℝ) {d : ℕ} (hd : 0 < d) (N : ℝ) :
    Integrable (fun ω => (∑ j ∈ Finset.range d, |gaussRow k s N ω j| ^ p) / d) gaussianEntries ∧
      ∫ ω, (∑ j ∈ Finset.range d, |gaussRow k s N ω j| ^ p) / d ∂gaussianEntries =
        |s N| ^ p * ∫ z, |z| ^ p ∂gaussianReal 0 1 :=
  avg_integral hd fun j => by
    have hi : Integrable (fun z => |s N * z| ^ p) (gaussianReal 0 1) :=
      ((Limits.integrable_abs_pow_gaussian p 1).const_mul (|s N| ^ p)).congr
        (ae_of_all _ fun z => by simp only [abs_mul, mul_pow])
    obtain ⟨h1, h2⟩ := coord_comp (2 * ⌈N⌉₊ + k, j) (by fun_prop) hi
    refine ⟨h1, h2.trans ?_⟩
    simp only [abs_mul, mul_pow, integral_const_mul]

theorem measurable_gaussRow (k : ℕ) (s : ℝ → ℝ) (N : ℝ) {n : ℕ} :
    Measurable fun ω (j : Fin n) => gaussRow k s N ω j :=
  measurable_pi_iff.mpr fun _ => (measurable_pi_apply _).const_mul _

/-- The scale of width¹: `N² = N^(2 val width¹)`. -/
theorem width_sq (N : ℝ) : N ^ 2 = N ^ (2 * val wA (fun _ => 1) (Mlp2.width 1)) := by
  rw [val_wwidth, ← Real.rpow_natCast]
  norm_num

/-- The scale of width^q: `(N^q)² = N^(2 val width^q)`. -/
theorem width_pow_sq (q : ℚ) {N : ℝ} (hN : 1 ≤ N) :
    (N ^ (q : ℝ)) ^ 2 = N ^ (2 * val wA (fun _ => 1) (Mlp2.width q)) := by
  rw [val_wwidth, ← Real.rpow_natCast, ← Real.rpow_mul (by linarith)]
  ring_nf

/-- `gaussRow`'s certificate at exponent `e`: exact, entry fourth moment 3, a function of the `input` draw. -/
def gaussRowCert (e : Exp) : Cert := ⟨e, 1, some 1, 1, [], { m4 := some 3 }, some ["input"]⟩

/-- `gaussRow` of any nonempty size, its scale `s² = N^(2 val e)`, lies within `gaussRowCert e`. -/
theorem gaussRow_conc (asm : String → Prop) (k : ℕ) {s : ℝ → ℝ} {e : Exp}
    (hs : ∀ N : ℝ, 1 ≤ N → s N ^ 2 = N ^ (2 * val wA (fun _ => 1) e)) {d : ℝ → ℕ}
    (hd : ∀ N : ℝ, 1 ≤ N → 0 < d N) :
    ConcF wA (fun _ => 1) asm witnessSrc gaussianEntries d (gaussRow k s) (gaussRowCert e) := by
  have h2 := fun N hN => gaussRow_moment k 2 s (hd N hN) N
  have h4 := fun N hN => gaussRow_moment k 4 s (hd N hN) N
  simp only [sq_abs, abs_pow_four] at h2 h4
  have hE : ∀ N : ℝ, 1 ≤ N → ems gaussianEntries d (gaussRow k s) N = N ^ (2 * val wA (fun _ => 1) e) :=
    fun N hN => by
      rw [ems]
      simp only [ms]
      rw [(h2 N hN).2, integral_sq_gaussianReal_zero, hs N hN]
      simp
  refine ⟨fun _ => ⟨fun N hN _ => (h2 N hN).1, ⟨fun l hl => by cases hl; exact one_pos, fun N hN _ =>
    ⟨by simp [gaussRowCert, hE N hN], fun l hl => by cases hl; simp [gaussRowCert, hE N hN]⟩⟩⟩,
    fun _ => ⟨⟨fun M hM N hN _ => ?_, fun _ h => by simp [gaussRowCert] at h, fun _ h => by simp [gaussRowCert] at h⟩, fun N _ => ?_,
      fun N _ => measurable_gaussRow k s N⟩⟩
  · cases hM
    refine ⟨(h4 N hN).1, le_of_eq ?_⟩
    have hN0 : 0 ≤ N := by linarith
    simp only [ms4]
    rw [(h4 N hN).2, Limits.integral_pow_four_gaussianReal, show s N ^ 4 = (s N ^ 2) ^ 2 by ring, hs N hN,
      ← Real.rpow_natCast, ← Real.rpow_mul hN0]
    simp only [gaussRowCert]
    ring_nf
    simp
  · let _ : MeasurableSpace WΩ := ⨆ l ∈ ["input"], witnessSrc l N
    exact measurable_pi_iff.mpr fun j => ((measurable_coordSigma (B := witnessBlocks "input" N)
      (q := (2 * ⌈N⌉₊ + k, j)) (by simp [witnessBlocks])).mono
      (le_iSup₂ (f := fun l (_ : l ∈ ["input"]) => witnessSrc l N) "input" (by simp)) le_rfl).const_mul _

/-- `gaussRowCert e` with the Gaussian law as a mixture (`gmix = 1`: a point mass at the variance). -/
def gaussRowMixCert (e : Exp) : Cert := { gaussRowCert e with law := { m4 := some 3, gmix := some 1 } }

/-- `gaussRow` of any nonempty size, its scale `s² = N^(2 val e)`, lies within `gaussRowMixCert e`. -/
theorem gaussRow_conc_mix (asm : String → Prop) (k : ℕ) {s : ℝ → ℝ} {e : Exp}
    (hs : ∀ N : ℝ, 1 ≤ N → s N ^ 2 = N ^ (2 * val wA (fun _ => 1) e)) {d : ℝ → ℕ}
    (hd : ∀ N : ℝ, 1 ≤ N → 0 < d N) :
    ConcF wA (fun _ => 1) asm witnessSrc gaussianEntries d (gaussRow k s) (gaussRowMixCert e) := by
  obtain ⟨hc, hf⟩ := gaussRow_conc asm k hs hd
  refine ⟨hc, fun hst => ?_⟩
  obtain ⟨⟨h4, -, -⟩, hdep, hmeas⟩ := hf hst
  refine ⟨⟨h4, fun T hT N hN _ => ?_, fun _ h => by simp [gaussRowMixCert] at h⟩, hdep, hmeas⟩
  obtain rfl : T = 1 := (Option.some.inj hT).symm
  refine ⟨fun _ => Measure.dirac (s N ^ 2).toNNReal, fun i _ => ⟨?_, by simp, ?_⟩⟩
  · have h1 : HasLaw (fun ω : WΩ => ω (2 * ⌈N⌉₊ + k, i)) (gaussMix (Measure.dirac 1)) gaussianEntries := by
      rw [gaussMix, Measure.dirac_bind measurable_gaussianReal_var]
      exact coord_hasLaw _
    have h := hasLaw_gaussMix_const_mul h1 (s N)
    rw [Measure.map_dirac, mul_one] at h
    exact h
  · unfold MixRatio
    rw [lintegral_dirac, lintegral_dirac, Real.coe_toNNReal _ (sq_nonneg _), hs N hN, one_mul,
      ← ENNReal.ofReal_mul (by positivity)]
    exact ENNReal.ofReal_le_ofReal (le_of_eq (by simp [gaussRowMixCert, gaussRowCert]; ring))

theorem gaussian_abs_sq : ∫ z, |z| ^ 2 ∂gaussianReal 0 1 = 1 := by
  simp [sq_abs, integral_sq_gaussianReal_zero]

/-- The witness step input `k` of `d N` entries: `gaussRow k 1` at init, at step t plus, when it changes (`b`), the
    independent `gaussRow (k + 1)` of scale `N^(-1/2)`. -/
noncomputable def gaussStep (k : ℕ) (d : ℝ → ℕ) (b : Bool) : Tensor WΩ :=
  ⟨d, gaussRow k fun _ => 1, fun N ω j =>
    gaussRow k (fun _ => 1) N ω j + if b then gaussRow (k + 1) (fun N => N ^ (-1/2 : ℝ)) N ω j else 0⟩

theorem measurable_gaussStep_vt (k : ℕ) (d : ℝ → ℕ) (b : Bool) (N : ℝ) (j : ℕ) :
    Measurable fun ω => (gaussStep k d b).vt N ω j := by
  have h : ∀ k' (s : ℝ → ℝ), Measurable fun ω => gaussRow k' s N ω j := fun k' s =>
    measurable_pi_iff.mp (measurable_gaussRow k' s N (n := j + 1)) ⟨j, j.lt_succ_self⟩
  cases b
  · simpa [gaussStep] using h k fun _ => 1
  · simp only [gaussStep, ↓reduceIte]
    exact (h k _).add (h (k + 1) _)

/-- The channels of `gaussStep`'s change: shared, width^(-1/2). -/
abbrev gaussCh : Option Exp × Option Exp × Option Exp × Option Exp := (some (Mlp2.width (-1/2)), none, none, none)

/-- Its certificate at order `p`, `E|Z|^p = g`: init `gaussRowCert one`; the change in `gaussCh` when it changes
    (none otherwise), exact at `g`. -/
def gaussStepCert (p : ℕ) (g : ℝ) (b : Bool) : StepCert :=
  (gaussRowCert one, ⟨if b then gaussCh else (none, none, none, none), p, g, some g, 1, []⟩)

theorem gaussStep_conc (asm : String → Prop) (k : ℕ) {d : ℝ → ℕ} (hd : ∀ N : ℝ, 1 ≤ N → 0 < d N) {p : ℕ}
    {g : ℝ} (hp : 0 < p) (hg : ∫ z, |z| ^ p ∂gaussianReal 0 1 = g) (hg0 : 0 < g) (b : Bool) :
    StepConc wA (fun _ => 1) asm witnessSrc gaussianEntries (gaussStep k d b) (.ok (gaussStepCert p g b)) := by
  have hdm : ∀ N, dmom p (gaussStep k d b) N = fun ω => if b then
      (∑ j ∈ Finset.range (d N), |gaussRow (k + 1) (fun N => N ^ (-1/2 : ℝ)) N ω j| ^ p) / d N else 0 :=
    fun N => funext fun ω => by cases b <;> simp [dmom, gaussStep, zero_pow hp.ne']
  refine ⟨gaussRow_conc asm k (fun N _ => by simp) hd, fun _ => ⟨fun N hN _ => ?_,
    ⟨fun l hl => by cases hl; exact hg0, fun N hN _ => ?_⟩⟩⟩ <;> dsimp only [gaussStepCert] <;> rw [hdm N] <;>
    cases b
  · exact integrable_const _
  · exact (gaussRow_moment (k + 1) p _ (hd N hN) N).1
  · simp [chanSum]
  · have hNp : 0 < N := by linarith
    have hs : |N ^ (-1/2 : ℝ)| ^ p = N ^ ((p : ℝ) * val wA (fun _ => 1) (Mlp2.width (-1/2))) := by
      rw [abs_of_pos (Real.rpow_pos_of_pos hNp _), ← Real.rpow_natCast, ← Real.rpow_mul hNp.le, val_wwidth]
      push_cast
      ring_nf
    simp only [↓reduceIte, (gaussRow_moment (k + 1) p _ (hd N hN) N).2, hg, hs]
    simp [chanSum, mul_comm]

/-- A step node's certificate on known inputs with fresh own draws, change constants `k` and the rule's value
    `(f, ch)`: channels `ch`, upper `k.1`, lower `k.2.1` when two-sided. -/
theorem StepNode.certify_of {Ω : Type*} {d : UpdateDecl} {n : StepNode Ω} {cs : List StepCert}
    {k : ℝ × Option ℝ × ℝ} {f : Exp} {ch : Option Exp × Option Exp × Option Exp × Option Exp}
    (hf : n.fresh (cs.map (·.1)) = true) (hk : n.κΔ d cs = some k) (hr : n.rule.rule (cs.map StepCert.val) = some (f, ch)) :
    ∃ c, n.certify d cs = some c ∧ c.2.chans = ch ∧ c.2.hi = k.1 ∧
      c.2.lo = if n.twoSided d cs then k.2.1 else none := by
  simp only [StepNode.certify, hf, ↓reduceIte, hk, Option.bind_some, hr, Option.map_some]
  exact ⟨_, rfl, rfl, rfl, rfl⟩

end TensorEngine.AbsInt
