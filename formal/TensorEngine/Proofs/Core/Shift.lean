import TensorEngine.Core.Shift
import TensorEngine.Proofs.Core.Series
import TensorEngine.Proofs.Core.Nest

open MeasureTheory ProbabilityTheory Set

noncomputable section

namespace TensorEngine.Core.Interval.Nest

open Series

/-- At translation δ, an accepted slot agrees with its series plus the recorded linear term. -/
def Tracks (t δ x : ℝ) (A : Option Moving) :=
  ∀ a, A = some a → Fits t a.p (x - a.slope * δ)

variable {t δ x y m v : ℝ} {a b : Option Moving} {z : Series}

lemma stationary {u : Moving} {p : Series} (ha : Tracks t δ x a) (hu : a = some u)
    (h : u.stationary = some p) : Fits t p x := by
  unfold Moving.stationary at h
  split at h
  · rename_i he
    obtain rfl := Option.some.inj h
    simpa [he] using ha u hu
  · contradiction

lemma Tracks.neg (ha : Tracks t δ x a) : Tracks t δ (-x) (a.map Moving.neg) := by
  intro u hu
  obtain ⟨c, hc, rfl⟩ := Option.map_eq_some_iff.mp hu
  simpa [Moving.neg, neg_sub, sub_eq_add_neg, add_comm] using (ha c hc).neg

lemma Tracks.product (ht : Series.unit.Mem t) (ha : Tracks t δ x a) (hb : Tracks t δ y b) :
    Tracks t δ (x * y) (Moving.product a b) := by
  intro u hu
  obtain ⟨c, hc, h⟩ := Option.bind_eq_some_iff.mp hu
  obtain ⟨A, hA, h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨d, hd, h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨B, hB, h⟩ := Option.bind_eq_some_iff.mp h
  obtain rfl := Option.some.inj h
  simpa using ((stationary ha hc hA).mul (stationary hb hd hB)).trim ht degree

lemma tracked {I : Ival} (h : I.Mem x) : Tracks t δ x (Moving.fixed [I]) := by
  intro u hu
  obtain rfl := Option.some.inj hu
  simpa using single (x := t) h

lemma moving_slots {ρ : ℕ → ℝ} {Y : Option Moving} {B : ℕ → Option Moving}
    {box : List Ival} {M : Ival} {X : Series} (ht : Series.unit.Mem t)
    (hy : Tracks t δ y Y) (hb : ∀ i, Tracks t δ (ρ i) (B i)) :
    Ops.Sound (Tracks t δ) (valOps ρ y) { movingOps X M box with var := Y, param := B } where
  rat q := tracked (Ival.mem_rat q)
  pi := tracked Ival.mem_pi
  param := hb
  var := hy
  add {x y A B} ha hb a h := by
    obtain ⟨u, hu, h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨w, hw, rfl⟩ := Option.map_eq_some_iff.mp h
    simp only [Moving.add, valOps, Int.cast_add]
    convert (ha u hu).add (hb w hw) using 1
    ring
  sub {x y A B} ha hb a h := by
    obtain ⟨u, hu, h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨w, hw, rfl⟩ := Option.map_eq_some_iff.mp h
    simp only [Moving.add, Moving.neg, valOps, Int.cast_add, Int.cast_neg]
    convert (ha u hu).add (hb w hw).neg using 1
    ring
  neg := Tracks.neg
  mul := Tracks.product ht
  sq ha := by simpa only [valOps, movingOps, pow_two] using Tracks.product ht ha ha
  exp ha a h := by
    obtain ⟨u, hu, h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨p, hp, h⟩ := Option.bind_eq_some_iff.mp h
    obtain rfl := Option.some.inj h
    simpa [valOps] using (stationary ha hu hp).exponential ht
  inv _ h := by contradiction
  sqrt _ h := by contradiction
  log1p _ h := by contradiction
  tanh _ _ h := by contradiction
  erf _ _ h := by contradiction
  sin _ h := by contradiction
  softplus _ h := by contradiction
  atan _ h := by contradiction
  abs _ h := by contradiction
  sign _ h := by contradiction

lemma moving_sound {θ : ℕ → ℝ} {box : List Ival} {M : Ival}
    (ht : Series.unit.Mem t) (hθ : InBox box θ) (hm : M.Mem m) (hz : Fits t z x) :
    Ops.Sound (Tracks t δ) (valOps (push [m + δ] θ) (x - δ)) (movingOps z M box) := by
  refine moving_slots (X := z) (M := M) (box := box) ht ?_ ?_
  · intro a h
    obtain rfl := Option.some.inj h
    simpa [valOps, sub_eq_add_neg] using hz
  · intro i
    cases i with
    | zero =>
      intro a h
      obtain rfl := Option.some.inj h
      simpa [valOps, push] using single (x := t) hm
    | succ i => exact tracked (hθ i)

lemma fixed_tracked {p : Series} (h : Fits t p x) : Tracks t 0 x (Moving.fixed p) := by
  intro u hu
  obtain rfl := Option.some.inj hu
  simpa using h

lemma moving_mem {θ : ℕ → ℝ} {box : List Ival} {M : Ival} {g : Inner}
    (ht : Series.unit.Mem t) (hθ : InBox box θ) (hm : M.Mem m) (hz : Fits t z x)
    {A : Moving} {K : Series} (h : output (movingOps z M box) g.p g.k = some (some A))
    (hK : A.stationary = some K) (δ : ℝ) :
    Fits t K (g.fn θ (m + δ) (x - δ)) := by
  obtain ⟨St, hSt, h⟩ := Option.map_eq_some_iff.mp h
  obtain ⟨st, hs, hr⟩ := Ops.slot_rel (moving_sound (δ := δ) ht hθ hm hz) hSt
  simpa only [Inner.fn, denote, hs, Option.elim_some] using stationary (hr g.k) h hK

lemma line_mem {M V : Ival} {p : Series} (hm : M.Mem m) (hv : V.Mem v)
    (h : Fits v p x) : Holds (v - m) x (Series.line M V p) := by
  induction p generalizing x with
  | nil =>
    obtain rfl : x = 0 := h
    exact ⟨_, _, Ival.mem_zero, Ival.mem_zero, by ring⟩
  | cons c p ih =>
    obtain ⟨u, w, hu, hw, rfl⟩ := h
    obtain ⟨y, d, hy, hd, rfl⟩ := ih hw
    exact ⟨_, _, Ival.memAt_add hu (Ival.mem_mul hm hy), Ival.memAt_add hy (Ival.mem_mul hv hd), by ring⟩

lemma line_stretch {r : ℚ} {M V : Ival} {p : Series} (hm : M.Mem m) (hv : V.Mem v)
    (h : Fits ((r : ℝ) * v) p x) : Holds (v - m) x (Line.stretch r M V p) := by
  obtain ⟨c, d, hc, hd, e⟩ := line_mem (Ival.mem_mul (Ival.mem_rat r) hm) (Ival.mem_mul (Ival.mem_rat r) hv) h
  exact ⟨c, d * r, hc, Ival.mem_mul hd (Ival.mem_rat r), by
    rw [e]
    ring⟩


local notation "φ" => gaussianPDFReal 0 1

variable {G : ℕ}

lemma tilt_mem {δ : ℝ} (hd : δ ∈ Icc (0 : ℝ) 1) :
    Fits δ Series.tilt (Real.exp (-(δ ^ 2 / 2))) := by
  refine Series.Fits.exponential ?_ (Series.mem_unit hd)
  exact ⟨_, _, Ival.mem_zero, ⟨_, _, Ival.mem_zero, Series.single (Ival.memAt_neg IJ.mem_half), rfl⟩, by ring⟩

def weighted (f : ℝ → ℝ) (δ z : ℝ) := f (z - δ) * φ z * Real.exp (δ * z)

lemma shift_eq (f : ℝ → ℝ) (δ z : ℝ) :
    f (z - δ) * φ (z - δ) = Real.exp (-(δ ^ 2 / 2)) * weighted f δ z := by
  have e : φ (z - δ) = φ z * Real.exp (-(δ ^ 2 / 2)) * Real.exp (δ * z) := by
    simp only [gaussianPDFReal, NNReal.coe_one, mul_one, sub_zero, mul_assoc, ← Real.exp_add]
    ring_nf
  rw [e, weighted]
  ring

lemma weighted_int {f : ℝ → ℝ} (hi : Integrable fun z => f z * φ z) (δ a b : ℝ) :
    IntervalIntegrable (weighted f δ) volume a b := by
  have he : weighted f δ = fun z => (Real.exp (-(δ ^ 2 / 2)))⁻¹ * (f (z - δ) * φ (z - δ)) := by
    funext z
    rw [shift_eq, inv_mul_cancel_left₀ (Real.exp_pos _).ne']
  have h := (hi.intervalIntegrable (a := a - δ) (b := b - δ)).comp_sub_right δ
  rw [sub_add_cancel, sub_add_cancel] at h
  rw [he]
  exact h.const_mul _


variable {q : Request} {θ : ℕ → ℝ} {g : Inner} {box : List Ival}

/-! ### Shared inner expansions by translating the standard Gaussian -/

lemma point_mem (hG : G < P) (n : ℤ) : (grid G n n).Mem (point G n) :=
  mem_grid hG.le ⟨le_rfl, le_rfl⟩

lemma ratio_cell {r : ℚ} (hr : 0 ≤ (r : ℝ)) {n : ℤ} {u : ℝ} (hu : u ∈ Icc 0 (point G n)) :
    (r : ℝ) * u ∈ Icc 0 (point G (r * n).ceil) := by
  refine ⟨mul_nonneg hr hu.1, ?_⟩
  have hc : ((r * n : ℚ) : ℝ) ≤ (((r * n).ceil : ℤ) : ℝ) := by exact_mod_cast Rat.le_ceil (x := r * n)
  have hu' : u ≤ (n : ℝ) / 2 ^ G := hu.2
  calc (r : ℝ) * u ≤ r * ((n : ℝ) / 2 ^ G) := mul_le_mul_of_nonneg_left hu' hr
    _ = ((r * n : ℚ) : ℝ) / 2 ^ G := by
      push_cast
      ring
    _ ≤ (((r * n).ceil : ℤ) : ℝ) / 2 ^ G := div_le_div_of_nonneg_right hc (by positivity)

lemma density_mem {Z : Series} {t z : ℝ} (ht : Series.unit.Mem t) (hz : Fits t Z z) :
    Fits t (Series.density Z) (φ z) := by
  have hc : pdfC.Mem (Real.sqrt (2 * Real.pi))⁻¹ := inBox_pdf 0
  have he : φ z = (Real.sqrt (2 * Real.pi))⁻¹ * Real.exp (-(1 / 2) * (z * z)) := by
    simp only [gaussianPDFReal, NNReal.coe_one, mul_one, sub_zero]
    ring_nf
  rw [he]
  exact (((hz.mul hz).scaled (Ival.memAt_neg IJ.mem_half)).exponential ht).scaled hc

lemma segment_sound {M : Ival} {a b : ℤ} {S : Series} {δ : ℝ}
    (hθ : InBox box θ) (hm : M.Mem m) (hG : G < P) (hab : a < b)
    (hr : ∀ z ∈ Icc (point G a) (point G b), |δ * z| ≤ 6)
    (h : segment g box M G a b = some S) :
    Fits δ S (∫ z in point G a..point G b, weighted (g.fn θ (m + δ)) δ z) := by
  obtain ⟨U, hU, h1⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨A, hA, h2⟩ := Option.bind_eq_some_iff.mp h1
  subst U
  obtain ⟨K, hK, h3⟩ := Option.bind_eq_some_iff.mp h2
  obtain rfl := Option.some.inj h3
  let w := point G (b - a)
  let z := fun t => point G a + w * t
  let f := g.fn θ (m + δ)
  let F := fun t => f (z t - δ) * φ (z t)
  let Z := [grid G a a, grid G (b - a) (b - a)]
  have hw : 0 ≤ w := sub_nonneg.mpr (point_mono hab.le) |>.trans_eq (point_sub G a b).symm
  have hz : Measurable z := by
    unfold z
    fun_prop
  have hf : Measurable f := measurable_denote _ _ _
  have hF : Measurable F := (hf.comp (hz.sub measurable_const)).mul ((measurable_gaussianPDFReal 0 1).comp hz)
  have hz' : ∀ t ∈ Icc (0 : ℝ) 1, Fits t Z (z t) :=
    fun t _ => ⟨_, _, point_mem hG a, Series.single (point_mem hG (b - a)), by
      unfold z w
      ring⟩
  have hr' : ∀ t ∈ Icc (0 : ℝ) 1, |δ * z t| ≤ 6 := by
    intro t ht
    apply hr
    refine ⟨le_add_of_nonneg_right (mul_nonneg hw ht.1), ?_⟩
    change point G a + w * t ≤ _
    have hw' : w = point G b - point G a := point_sub G a b
    linarith [mul_le_of_le_one_right hw ht.2]
  have hK' : ∀ t ∈ Icc (0 : ℝ) 1,
      Fits t (Series.cut Series.degree (Series.mul K (Series.density Z))) (F t) := by
    intro t ht
    have hu := Series.mem_unit ht
    exact ((moving_mem (g := g) hu hθ hm (hz' t ht) hU hK δ).mul
      (density_mem hu (hz' t ht))).trim hu _
  have H := (Series.moments_mem hF hz hK' hz' hr').scaled (point_mem hG (b - a))
  have eq := intervalIntegral.smul_integral_comp_add_mul (weighted f δ) (a := (0 : ℝ)) (b := 1) w (point G a)
  have e : point G a + w = point G b := by
    rw [show w = _ from point_sub G a b]
    ring
  simp only [smul_eq_mul, mul_zero, add_zero, mul_one, e] at eq
  rw [← eq]
  exact H

lemma cutoff_bound {f : ℝ → ℝ} {a b : ℝ} {c : ℚ} {l r : ℤ}
    (hi : Integrable fun z => f z * φ z) (hb : ∀ z, |f z| ≤ Real.exp c)
    (hl : 0 ≤ a ∧ Real.exp c * Real.exp (0 * a - a ^ 2 / 2) ≤ (l : ℝ) / 2 ^ P)
    (hr : 0 ≤ b ∧ Real.exp c * Real.exp (0 * b - b ^ 2 / 2) ≤ (r : ℝ) / 2 ^ P)
    {x y : ℝ} (hx : x ≤ -a) (hy : b ≤ y) :
    Ival.Mem ⟨-(l + r), l + r⟩ ((∫ z in Iic x, f z * φ z) + ∫ z in Ioi y, f z * φ z) := by
  have hf : ∀ z, |f z| ≤ Real.exp c * Real.exp (0*|z|) := fun z => by simpa using hb z
  have hmono (t u : ℝ) (ht : 0 ≤ t) (hu : t ≤ u) :
      Real.exp c * Real.exp (0 * u - u ^ 2 / 2) ≤ Real.exp c * Real.exp (0 * t - t ^ 2 / 2) :=
    mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr (by nlinarith)) (Real.exp_pos _).le
  have hL := (tail_left hi le_rfl (a := x) (by linarith [hl.1]) hf).trans
    ((hmono _ _ hl.1 (by linarith)).trans hl.2)
  have hR := (tail_right hi le_rfl (hr.1.trans hy) hf).trans ((hmono _ _ hr.1 hy).trans hr.2)
  simpa only [Ival.Mem, Ival.MemAt, Int.cast_add, Int.cast_neg, neg_div, add_div] using
    abs_le.mp ((abs_add_le _ _).trans (add_le_add hL hR))

lemma expansion_nonneg {bs : List (ℚ × ℚ)} {start width : ℤ} {ps : List ℤ} {S : Series}
    (h : expansion g bs G start width ps = .ok S) : 0 ≤ g.ratio := by
  obtain ⟨c, hu, h1⟩ := bind_ok h
  cases ps with
  | nil => contradiction
  | cons a ps =>
    simp only at h1
    split at h1
    · contradiction
    rename_i hw
    exact (not_not.mp hw).1

lemma expansion_sound {bs : List (ℚ × ℚ)} (hb : Ranges bs θ) (hθ : InBox (ratBox bs) θ)
    (hG : G < P) {start width : ℤ} {ps : List ℤ} {S : Series}
    (h : expansion g bs G start width ps = .ok S)
    {δ : ℝ} (hd : δ ∈ Icc 0 (point G (g.ratio * width).ceil)) :
    Fits δ S (g.mean θ (g.ratio * point G start + δ)) := by
  obtain ⟨c, hu, h1⟩ := bind_ok h
  have hc := require_ok hu
  cases ps with
  | nil => contradiction
  | cons a ps =>
    let b := ps.getLastD a
    simp only at h1
    split at h1
    · contradiction
    rename_i hw
    have hcnd := not_not.mp hw
    set w : ℤ := (g.ratio * width).ceil with hwdef
    obtain ⟨l, hl, h4⟩ := bind_ok h1
    obtain ⟨r, hr, h5⟩ := bind_ok h4
    obtain ⟨s, hs, h6⟩ := bind_ok h5
    obtain rfl := Except.ok.inj h6
    let m := (g.ratio : ℝ) * point G start
    let f := g.fn θ (m + δ)
    have hm : ((Ival.ofRat g.ratio g.ratio).mul (grid G start start)).Mem m :=
      Ival.mem_mul (Ival.mem_rat g.ratio) (point_mem hG start)
    have hbound : ∀ z, |f z| ≤ Real.exp c := uniform_bound hb hc _
    have hi : Integrable f (gaussianReal 0 1) :=
      (integrable_const (Real.exp c)).mono' (measurable_denote _ _ _).aestronglyMeasurable
        (ae_of_all _ fun z => by simpa [f, Inner.fn] using hbound z)
    have hF := integrable_mul_pdf hi
    have hw1 : point G w ≤ 1 := by
      rw [point, div_le_one (by positivity)]
      have h := hcnd.2.2.1
      rw [Ival.pow2_eq] at h
      exact_mod_cast h
    have hrange : ∀ z ∈ Icc (point G a) (point G b), |δ * z| ≤ 6 := by
      intro z hz
      have hmag : |z| ≤ point G (max (-a) b) := by
        rw [abs_le]
        have e : point G (-a) = -point G a := by simp [point, neg_div]
        exact ⟨by linarith [point_mono (G := G) (le_max_left (-a) b), hz.1],
          hz.2.trans (point_mono (le_max_right _ _))⟩
      rw [abs_mul, abs_of_nonneg hd.1]
      refine (mul_le_mul hd.2 hmag (abs_nonneg _) (hd.1.trans hd.2)).trans ?_
      rw [mul_comm, point, point, div_mul_div_comm, ← pow_add, div_le_iff₀ (by positivity)]
      have he := hcnd.2.2.2
      rw [Ival.pow2_eq] at he
      exact_mod_cast he
    have hs' := (walk_sound (R := fun A y => Fits δ A y) (f := weighted f δ) (G := G)
      hs (y := 0) rfl (fun h₁ h₂ => h₁.add h₂)
      (fun hl hab hu h => ⟨segment_sound hθ hm hG hab
        (fun z hz => hrange z ⟨(point_mono hl).trans hz.1, hz.2.trans (point_mono hu)⟩) (require_ok h),
        weighted_int hF δ _ _⟩)).1
    rw [zero_add] at hs'
    obtain ⟨hl1, hl2⟩ := gaussianTail_sound (require_ok hl)
    obtain ⟨hr1, hr2⟩ := gaussianTail_sound (require_ok hr)
    let x := point G a - δ
    let y := point G b - δ
    have ht := cutoff_bound (x := x) (y := y) hF hbound (l := l) (r := r)
      (a := point G (-a)) (b := point G (b - w)) ⟨hl1, hl2⟩ ⟨hr1, hr2⟩ (by
        have he : point G (-a) = -point G a := by simp [point, neg_div]
        unfold x
        linarith [hd.1]) (by
        rw [point_sub]
        exact sub_le_sub_left hd.2 _)
    have hmul := (tilt_mem ⟨hd.1, hd.2.trans hw1⟩).mul hs'
    have hres := (Series.single ht).add hmul
    rw [← intervalIntegral.integral_const_mul] at hres
    simp_rw [← shift_eq] at hres
    rw [intervalIntegral.integral_comp_sub_right (fun z => f z * φ z)] at hres
    change Fits δ _ (∫ z, f z ∂(gaussianReal 0 1))
    rw [integral_eq_mul_pdf, ← intervalIntegral.integral_Iic_add_Ioi (b := y) hF.integrableOn hF.integrableOn]
    rw [← intervalIntegral.integral_Iic_sub_Iic (a := x) (b := y) hF.integrableOn hF.integrableOn] at hres
    convert hres using 1
    ring

/-- Each inner's expansion, stretched, gives the inner mean at the ratio times the outer point. -/
lemma stretched_fits {t w : ℝ} {W : Ival} (hW : W.Mem w) (ht : Series.unit.Mem t) {Y : Inner → ℝ}
    {ins : List Inner} {Ps : List Series}
    (h : List.Forall₂ (fun g S => Fits (t * ((g.ratio : ℝ) * w)) S (Y g)) ins Ps) :
    List.Forall₂ (fun g S => Fits t S (Y g)) ins (stretched ins W Ps) := by
  induction h with
  | nil => exact .nil
  | cons hs _ ih =>
    exact .cons ((Series.single (Ival.mem_mul (Ival.mem_rat _) hW)).compose hs ht) ih

lemma lines_stretch {M V : Ival} {d δ : ℝ} (hm : M.Mem d) (hv : V.Mem δ) {Y : Inner → ℝ}
    {ins : List Inner} {Ps : List Series}
    (h : List.Forall₂ (fun g S => Fits ((g.ratio : ℝ) * δ) S (Y g)) ins Ps) :
    List.Forall₂ (fun g L => Holds (δ - d) (Y g) L) ins
      ((ins.zip Ps).map fun gS => Line.stretch gS.1.ratio M V gS.2) := by
  induction h with
  | nil => exact .nil
  | cons hs _ ih => exact .cons (line_stretch hm hv hs) ih

lemma polynomial_sound (hb : Ranges q.box θ) (hθ : InBox (ratBox q.box) θ)
    (hG : G < P) {a b : ℤ} {Z : List ℤ} {Ps : List Series}
    (hp : q.ins.mapM (fun g => expansion g q.box G a (b - a) Z) = .ok Ps)
    (hab : a < b) {C : Ival} (h : polynomial q G a b Ps = some C) :
    C.Mem (∫ v in point G a..point G b, integrand q θ v) ∧
    IntervalIntegrable (integrand q θ) volume (point G a) (point G b) := by
  obtain ⟨U, hU, h1⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨A, hA, h2⟩ := Option.bind_eq_some_iff.mp h1
  subst U
  obtain ⟨K, hK, h3⟩ := Option.bind_eq_some_iff.mp h2
  obtain rfl := Option.some.inj h3
  obtain ⟨St, hSt, hslot⟩ := Option.map_eq_some_iff.mp hU
  let w := point G (b - a)
  let W := grid G (b - a) (b - a)
  let z := fun t => point G a + w * t
  let X := [grid G a a, W]
  let box := ratBox q.box
  let B := stretched q.ins W Ps ++ box.map (fun x => [x])
  have hw : w = point G b - point G a := point_sub G a b
  have hw0 : 0 < w := by
    unfold w point
    have := sub_pos.mpr hab
    positivity
  have hf : ∀ t ∈ Icc (0 : ℝ) 1, Fits t K (integrand q θ (z t)) := by
    intro t ht
    have hu := Series.mem_unit ht
    have hx : Fits t X (z t) :=
      ⟨_, _, point_mem hG a, Series.single (point_mem hG (b - a)), by unfold z w; ring⟩
    have hd : t * w ∈ Icc 0 (point G (b - a)) :=
      ⟨mul_nonneg ht.1 hw0.le, mul_le_of_le_one_left hw0.le ht.2⟩
    have he := map_checked (g := fun g : Inner => g)
      (R := fun g S => Fits (t * ((g.ratio : ℝ) * w)) S (g.mean θ (g.ratio * z t))) hp (fun g _ h => by
        have hr : (0 : ℝ) ≤ g.ratio := by exact_mod_cast expansion_nonneg h
        have hh := expansion_sound hb hθ hG h (ratio_cell (G := G) hr hd)
        rw [show (g.ratio : ℝ) * z t = g.ratio * point G a + g.ratio * (t * w) by
          unfold z
          ring, show t * (g.ratio * w) = g.ratio * (t * w) by ring]
        exact hh)
    have hps : List.Forall₂ (fun y S => Fits t S y) (q.ins.map fun g => g.mean θ (g.ratio * z t))
        (stretched q.ins W Ps) :=
      List.forall₂_map_left_iff.mpr (stretched_fits (point_mem hG (b - a)) hu (by simpa only [List.map_id'] using he))
    have hbox (i : ℕ) : Fits t (nth [Ival.zero] (box.map (fun x => [x])) i) (θ i) := by
      have e : nth [Ival.zero] (box.map (fun x => [x])) i = [nth Ival.zero box i] := by
        generalize box = xs
        induction xs generalizing i <;> cases i <;> simp [nth, *]
      rw [e]
      exact Series.single (hθ i)
    have hs := moving_slots (X := X) (M := .zero) (box := box)
      (B := fun i => Moving.fixed (nth [.zero] B i))
      (ρ := push (q.ins.map fun g => g.mean θ (g.ratio * z t)) θ) hu (fixed_tracked hx)
      (fun i => fixed_tracked (push_rel hps hbox i))
    obtain ⟨st, hr, hrel⟩ := Ops.slot_rel hs hSt
    simpa only [integrand, denote, hr, Option.elim_some] using stationary (hrel q.k) hslot hK
  have hm := measurable_integrand q θ
  constructor
  · have H := Ival.mem_mul (point_mem hG (b - a))
      (Series.integral_mem (hm.comp (show Measurable z by unfold z; fun_prop)) hf)
    have eq := intervalIntegral.smul_integral_comp_add_mul (integrand q θ) (a := (0 : ℝ)) (b := 1) w (point G a)
    simp only [smul_eq_mul, mul_zero, add_zero, mul_one, show point G a + w = point G b by linarith] at eq
    rw [← eq]
    exact H
  · apply intervalIntegrable_of_mem hm (point_mono hab.le) (J := Series.eval Series.unit K)
    intro v hv
    let t := (v - point G a) / w
    have ht : t ∈ Icc (0 : ℝ) 1 :=
      ⟨div_nonneg (sub_nonneg.mpr hv.1) hw0.le, (div_le_one hw0).mpr (by linarith [hv.2])⟩
    have hh := (hf t ht).eval_mem (Series.mem_unit ht)
    rwa [show z t = v by unfold z t; rw [mul_div_cancel₀ _ hw0.ne']; ring] at hh

lemma shiftCell_sound (hb : Ranges q.box θ) (hθ : InBox (ratBox q.box) θ)
    (hG : G < P) {start stop a b : ℤ} {Z : List ℤ} {Ps : List Series}
    (hp : q.ins.mapM (fun g => expansion g q.box G start (stop - start) Z) = .ok Ps)
    (hl : start ≤ a) (hab : a < b) (hu : b ≤ stop) {C : Ival}
    (h : shiftCell q G start Ps a b = .ok C) :
    C.Mem (∫ z in point G a..point G b, integrand q θ z) ∧
    IntervalIntegrable (integrand q θ) volume (point G a) (point G b) := by
  refine window_sound hθ hG hab ?_ (require_ok h)
  intro v hv
  let m := (point G a + point G b) / 2
  let δ := v - point G start
  let d := m - point G start
  have hd : δ ∈ Icc 0 (point G (stop - start)) := by
    have hv' : v ∈ Icc (point G a) (point G b) := by
      simpa only [grid, Ival.Mem, Ival.MemAt, grid_div hG.le, point, mem_Icc] using hv
    rw [point_sub]
    exact ⟨sub_nonneg.mpr ((point_mono hl).trans hv'.1),
      sub_le_sub_right (hv'.2.trans (point_mono hu)) _⟩
  have hm : (mid G a b).Mem m := ⟨(mid_div hG a b).le, (mid_div hG a b).ge⟩
  have he := map_checked (g := fun g : Inner => g)
    (R := fun g S => Fits ((g.ratio : ℝ) * δ) S (g.mean θ (g.ratio * v))) hp (fun g _ h => by
      have hr : (0 : ℝ) ≤ g.ratio := by exact_mod_cast expansion_nonneg h
      have hh := expansion_sound hb hθ hG h (ratio_cell (G := G) hr hd)
      rw [show (g.ratio : ℝ) * v = g.ratio * point G start + g.ratio * δ by
        simp only [δ]
        ring]
      exact hh)
  have heq : v - m = δ - d := by
    unfold δ d
    ring
  change List.Forall₂ (Holds (v - m)) _ _
  rw [heq]
  exact List.forall₂_map_left_iff.mpr (lines_stretch (Ival.memAt_sub hm (point_mem hG start))
    (Ival.memAt_sub hv (point_mem hG start)) (by simpa only [List.map_id'] using he))

/-- The translated rule certifies the same nested integral, including both levels of integrability. -/
theorem translated_sound {a : ℤ} {ps : List Block} {I : Ival} (h : translated q G a ps = .ok I)
    (hθ : Ranges q.box θ) (h0 : ∀ i, q.box.length ≤ i → θ i = 0) :
    (∀ g ∈ q.ins, ∀ v, Integrable (g.fn θ v) (gaussianReal 0 1)) ∧
    Integrable (integrand q θ) ∧ I.Mem (∫ v, integrand q θ v) := by
  apply integrateWith_sound h hθ
  intro hG _ start p f hf
  obtain ⟨Ps, hp, he⟩ := bind_ok hf
  obtain rfl := Except.ok.inj he
  intro a b C hl hab hu hc
  dsimp only at hc
  split at hc
  · rename_i eq
    obtain ⟨rfl, rfl⟩ := eq
    split at hc
    · rename_i I hI
      obtain rfl := Except.ok.inj hc
      exact polynomial_sound hθ (inBox_ratBox hθ h0) hG hp hab hI
    · exact shiftCell_sound hθ (inBox_ratBox hθ h0) hG hp hl hab hu hc
  · exact shiftCell_sound hθ (inBox_ratBox hθ h0) hG hp hl hab hu hc

end TensorEngine.Core.Interval.Nest
