import TensorEngine.Core.Chart
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Tactic.Positivity

/-! Interval-polynomial semantics: the coefficients can vary independently at each input. -/
namespace TensorEngine.Core.Chart
noncomputable section

def scale (t : ℝ) (h : Rat) := t ^ (h : ℝ)

def Radius.At (r : Radius) (t : ℝ) := (r.threshold : ℝ) ≤ scale t r.gap

def Term.Has (a : Term) (t v : ℝ) :=
  ∃ z : ℝ, |z - a.c| ≤ a.b ∧ v = z * scale t a.h

def Encloses (t : ℝ) : Poly → ℝ → Prop
  | [], v => v = 0
  | a :: p, v => ∃ y z, a.Has t y ∧ Encloses t p z ∧ v = y + z

def Patch.Has (x : Patch) (t v : ℝ) := x.r.At t → Encloses t x.p v

variable {t u v : ℝ} {a d : Term} {p q : Poly} {x y : Patch}

@[simp] lemma scale_zero (t : ℝ) : scale t 0 = 1 := by simp [scale]
@[simp] lemma scale_one (t : ℝ) : scale t 1 = t := by simp [scale]

lemma scale_pos (ht : 1 ≤ t) (h : Rat) : 0 < scale t h :=
  Real.rpow_pos_of_pos (by linarith) _

lemma scale_mono (ht : 1 ≤ t) {i j : Rat} (h : i ≤ j) : scale t i ≤ scale t j :=
  Real.rpow_le_rpow_of_exponent_le ht (by exact_mod_cast h)

lemma scale_add (ht : 1 ≤ t) (i j : Rat) : scale t (i+j) = scale t i * scale t j := by
  simp [scale, Real.rpow_add (show 0 < t by linarith)]

lemma Radius.parts {r s : Radius} (h : (r.meet s).At t) (ht : 1 ≤ t) : r.At t ∧ s.At t := by
  unfold At meet at *
  dsimp at *
  rw [Rat.cast_max, max_le_iff] at h
  exact ⟨h.1.trans (scale_mono ht (min_le_left ..)), h.2.trans (scale_mono ht (min_le_right ..))⟩

@[simp] lemma cast_mag (q : Rat) : (q.abs : ℝ) = |(q : ℝ)| := by
  rcases le_total 0 q with h|h
  · rw [Rat.abs_of_nonneg h, abs_of_nonneg (by exact_mod_cast h : (0:ℝ) ≤ q)]
  · rw [Rat.abs_of_nonpos h, abs_of_nonpos (by exact_mod_cast h : (q:ℝ) ≤ 0), Rat.cast_neg]

lemma Term.Has.bound (ha : a.Has t u) (ht : 1 ≤ t) : |u| ≤ (a.mag : ℝ) * scale t a.h := by
  obtain ⟨z, h, rfl⟩ := ha
  rw [abs_mul, abs_of_pos (scale_pos ht _)]
  apply mul_le_mul_of_nonneg_right _ (scale_pos ht _).le
  simp only [mag, Rat.cast_add, cast_mag]
  linarith [abs_sub_abs_le_abs_sub z (a.c : ℝ)]

lemma Term.Has.mul (ha : a.Has t u) (hd : d.Has t v) (ht : 1 ≤ t) :
    (a.mul d).Has t (u*v) := by
  obtain ⟨z, hz, rfl⟩ := ha
  obtain ⟨w, hw, rfl⟩ := hd
  refine ⟨z*w, ?_, ?_⟩
  · simp only [Term.mul, Rat.cast_add, Rat.cast_mul, cast_mag]
    rw [show z*w - a.c*d.c = (a.c : ℝ)*(w-d.c) + d.c*(z-a.c) + (z-a.c)*(w-d.c) by ring]
    refine (abs_add_le ..).trans (add_le_add ((abs_add_le ..).trans ?_) ?_)
    · simp only [abs_mul]
      exact add_le_add (mul_le_mul_of_nonneg_left hw (abs_nonneg _))
        (mul_le_mul_of_nonneg_left hz (abs_nonneg _))
    · rw [abs_mul]
      exact mul_le_mul hz hw (abs_nonneg _) ((abs_nonneg _).trans hz)
  · simp only [Term.mul, scale_add ht]
    ring

lemma enclose_put (ha : a.Has t u) (hp : Encloses t p v) : Encloses t (put a p) (u+v) := by
  unfold put
  split
  next h =>
    obtain ⟨z, hz, rfl⟩ := ha
    simp [h.1, h.2] at hz
    simpa [hz] using hp
  exact ⟨u, v, ha, hp, rfl⟩

lemma enclose_insert (ha : a.Has t u) (hp : Encloses t p v) : Encloses t (insert a p) (u+v) := by
  induction p generalizing v with
  | nil => exact enclose_put ha hp
  | cons d p ih =>
    rw [insert]
    split
    · exact enclose_put ha hp
    obtain ⟨w, z, hw, hz, rfl⟩ := hp
    split
    next eq =>
      rw [← add_assoc]
      apply enclose_put _ hz
      obtain ⟨m, hm, rfl⟩ := ha
      obtain ⟨n, hn, rfl⟩ := hw
      refine ⟨m+n, ?_, by simp [eq, add_mul]⟩
      simp only [Rat.cast_add]
      rw [show m+n-((a.c:ℝ)+d.c) = (m-a.c)+(n-d.c) by ring]
      exact (abs_add_le ..).trans (add_le_add hm hn)
    exact ⟨w, u+z, hw, ih hz, add_left_comm ..⟩

lemma Encloses.add (hp : Encloses t p u) (hq : Encloses t q v) : Encloses t (plus p q) (u+v) := by
  induction p generalizing u with
  | nil => simpa [plus, show u = 0 from hp] using hq
  | cons a p ih =>
    obtain ⟨w, z, hw, hz, rfl⟩ := hp
    rw [plus, add_assoc]
    exact enclose_insert hw (ih hz)

lemma Encloses.smul (ha : a.Has t u) (hq : Encloses t q v) (ht : 1 ≤ t) :
    Encloses t (q.map a.mul) (u*v) := by
  induction q generalizing v with
  | nil => simp [Encloses, show v = 0 from hq]
  | cons d q ih =>
    obtain ⟨w, z, hw, hz, rfl⟩ := hq
    exact ⟨_, _, ha.mul hw ht, ih hz, mul_add ..⟩

lemma Encloses.mul (hp : Encloses t p u) (hq : Encloses t q v) (ht : 1 ≤ t) :
    Encloses t (times p q) (u*v) := by
  induction p generalizing u with
  | nil => simp [times, Encloses, show u = 0 from hp]
  | cons a p ih =>
    obtain ⟨w, z, hw, hz, rfl⟩ := hp
    rw [times, add_mul]
    exact (Encloses.smul hw hq ht).add (ih hz)

lemma Encloses.bound (hp : Encloses t p u) (ht : 1 ≤ t) (d : Rat) :
    |u| ≤ (norm p : ℝ) * scale t (top d p) := by
  induction p generalizing u with
  | nil => simp [norm, show u = 0 from hp]
  | cons a p ih =>
    obtain ⟨w, z, hw, hz, rfl⟩ := hp
    rw [norm, Rat.cast_add, add_mul, top]
    have lift {v c : ℝ} {i j : Rat} (h : |v| ≤ c * scale t i) (hij : i ≤ j) :
        |v| ≤ c * scale t j :=
      h.trans (mul_le_mul_of_nonneg_left (scale_mono ht hij)
        (nonneg_of_mul_nonneg_left ((abs_nonneg _).trans h) (scale_pos ht _)))
    exact (abs_add_le ..).trans (add_le_add (lift (hw.bound ht) (le_max_left ..))
      (lift (ih hz) (le_max_right ..)))

lemma ball {c b h : Rat} (hz : |u - c| ≤ (b : ℝ)) :
    Encloses t (put ⟨h, c, b⟩ []) (u * scale t h) := by
  simpa only [add_zero] using enclose_put (a := ⟨h, c, b⟩) (t := t) (u := u * scale t h)
    ⟨u, hz, rfl⟩ (p := []) (v := 0) rfl

lemma point_has (c : Rat) : (point c).Has t c := by
  intro _
  simpa [point] using ball (t := t) (h := 0) (c := c) (b := 0) (u := c) (by simp)

lemma noise_has {h b : Rat} (ht : 1 ≤ t) (hu : |u| ≤ b * scale t h) :
    Encloses t (noise h b).p u := by
  have hs := scale_pos ht h
  have hh : |u / scale t h - (↑(0 : Rat) : ℝ)| ≤ (b : ℝ) := by
    rw [Rat.cast_zero, sub_zero, abs_div, abs_of_pos hs, div_le_iff₀ hs]
    exact hu
  simpa [noise, hs.ne'] using ball (t := t) (h := h) hh

lemma Patch.Has.add (hx : x.Has t u) (hy : y.Has t v) (ht : 1 ≤ t) :
    (x.add y).Has t (u+v) := fun h =>
  (hx (Radius.parts h ht).1).add (hy (Radius.parts h ht).2)

lemma Patch.Has.mul (hx : x.Has t u) (hy : y.Has t v) (ht : 1 ≤ t) :
    (x.mul y).Has t (u*v) := fun h =>
  (hx (Radius.parts h ht).1).mul (hy (Radius.parts h ht).2) ht

lemma Patch.Has.neg (hx : x.Has t u) (ht : 1 ≤ t) : x.neg.Has t (-u) := by
  simpa [Patch.neg] using (point_has (-1)).mul hx ht

lemma Patch.Has.pow (hx : x.Has t u) (ht : 1 ≤ t) (n : Nat) : (x.pow n).Has t (u^n) := by
  induction n using Nat.strong_induction_on with
  | h n ih =>
    rw [Patch.pow]
    split
    next e => simpa [e] using (point_has (t := t) 1)
    have half := ih (n / 2) (by omega)
    dsimp only
    split
    · have h := half.mul half ht
      rwa [← pow_add, show n/2 + n/2 = n by omega] at h
    · have h := (half.mul half ht).mul hx ht
      rwa [← pow_add, ← pow_succ, show n/2 + n/2 + 1 = n by omega] at h

structure Peak.Bounds (k : Peak) (t u : ℝ) : Prop where
  pos : 0 < (k.lo : ℝ)
  low : (k.lo : ℝ) * scale t k.h ≤ |u|
  high : |u| ≤ (k.hi : ℝ) * scale t k.h
  sign : if k.positive then 0 < u else u < 0

lemma Patch.Has.peak {k : Peak} (hx : x.Has t u) (ht : 1 ≤ t) (hk : x.peak = some k)
    (hr : k.r.At t) : x.r.At t ∧ k.Bounds t u := by
  unfold Patch.peak at hk
  split at hk
  next _ a p eq =>
    dsimp only at hk
    split at hk
    next good =>
      obtain rfl := Option.some.inj hk
      obtain ⟨rx, rd⟩ := Radius.parts hr ht
      refine ⟨rx,?_⟩
      specialize hx rx
      rw [eq] at hx
      obtain ⟨w, z, hw, hz, rfl⟩ := hx
      obtain ⟨m, hm, rfl⟩ := hw
      let l := (a.c.abs-a.b)/2
      have hl : 0 < (l : ℝ) := by exact_mod_cast good.2
      have hs := scale_pos ht a.h
      have he : |z| ≤ l * scale t a.h := by
        apply (hz.bound ht (a.h-1)).trans
        unfold Radius.At at rd
        dsimp only at rd
        rw [Rat.cast_div, div_le_iff₀ hl] at rd
        apply (mul_le_mul_of_nonneg_right rd (scale_pos ht _).le).trans
        rw [mul_comm _ (l : ℝ), mul_assoc, ← scale_add ht, sub_add_cancel]
      have el : (l : ℝ) = (|(a.c : ℝ)| - a.b)/2 := by simp [l]
      have ez := abs_le.mp he
      have em := abs_le.mp hm
      by_cases hc : 0 < a.c
      · have hc' : 0 < (a.c : ℝ) := by exact_mod_cast hc
        rw [abs_of_pos hc'] at el
        have h : (l : ℝ) * scale t a.h ≤ m * scale t a.h + z := by
          nlinarith only [ez.1, mul_le_mul_of_nonneg_right (show 2*(l:ℝ) ≤ m by linarith) hs.le]
        have hp := lt_of_lt_of_le (mul_pos hl hs) h
        refine ⟨hl, by rwa [abs_of_pos hp], ?_, by simpa [hc] using hp⟩
        simp only [abs_of_pos hp, Term.mag, Rat.cast_add, cast_mag, abs_of_pos hc']
        rw [add_mul]
        exact add_le_add (mul_le_mul_of_nonneg_right (by linarith) hs.le) ez.2
      · have hc' : (a.c : ℝ) ≤ 0 := by exact_mod_cast le_of_not_gt hc
        rw [abs_of_nonpos hc'] at el
        have h : (l : ℝ) * scale t a.h ≤ -(m * scale t a.h + z) := by
          nlinarith only [ez.2, mul_le_mul_of_nonneg_right (show m ≤ -2*(l:ℝ) by linarith) hs.le]
        have hn := neg_pos.mp (lt_of_lt_of_le (mul_pos hl hs) h)
        refine ⟨hl, by rwa [abs_of_neg hn], ?_, by simpa [hc] using hn⟩
        simp only [abs_of_neg hn, Term.mag, Rat.cast_add, cast_mag, abs_of_nonpos hc']
        rw [add_mul, neg_add, ← neg_mul]
        exact add_le_add (mul_le_mul_of_nonneg_right (by linarith) hs.le) (neg_le.mp ez.1)
    contradiction
  contradiction

def rect (absolute : Bool) (x : ℝ) := if absolute then |x| else max x 0

lemma Patch.Has.rectify (hx : x.Has t u) (ht : 1 ≤ t) (b : Bool) :
    (x.rectify b).Has t (rect b u) := by
  unfold Patch.rectify
  split
  next k hk =>
    split
    next h =>
      intro r
      obtain ⟨hr, hs⟩ := hx.peak ht hk r
      have hu : 0 < u := by simpa [h] using hs.sign
      simpa [rect, abs_of_pos hu, max_eq_left hu.le] using hx hr
    next h =>
      split
      next hb =>
        intro r
        have hs := (hx.peak ht hk (Radius.parts r ht).2).2.sign
        rw [ite_eq_right h] at hs
        simpa [rect, hb, abs_of_neg hs] using hx.neg ht (Radius.parts r ht).1
      next hb =>
        intro r
        have hs := (hx.peak ht hk r).2.sign
        rw [ite_eq_right h] at hs
        simp [Encloses, rect, hb, max_eq_right hs.le]
  · intro r
    apply noise_has ht
    apply le_trans _ ((hx r).bound ht 0)
    unfold rect
    split
    · simp
    rw [abs_of_nonneg (le_max_right ..)]
    exact max_le (le_abs_self _) (abs_nonneg _)

lemma Patch.Has.upper (hx : x.Has t u) (ht : 1 ≤ t) (r : x.r.At t) :
    |u| ≤ (norm x.p : ℝ) * scale t x.order := by
  specialize hx r
  unfold Patch.order
  split
  next e =>
    simp [e, Encloses] at hx
    simp [e, norm, hx]
  next a p e =>
    exact hx.bound ht a.h

lemma Patch.Has.bound (hx : x.Has t u) (ht : 1 ≤ t) (hv : |v| ≤ |u|) : x.bound.Has t v :=
  fun h => noise_has ht (hv.trans (hx.upper ht h))

lemma window_has {h l b : Rat} {r : Radius} (ht : 1 ≤ t)
    (low : (l : ℝ) * scale t h ≤ u) (high : u ≤ (b : ℝ) * scale t h) :
    Encloses t (window h l b r).p u := by
  have hs := scale_pos ht h
  refine ⟨_, 0, ⟨u / scale t h,?_, rfl⟩, rfl, by rw [div_mul_cancel₀ _ hs.ne', add_zero]⟩
  have hl := (le_div_iff₀ hs).mpr low
  have hh := (div_le_iff₀ hs).mpr high
  push_cast
  rw [abs_le]
  constructor <;> linarith

lemma Patch.Has.inv (hx : x.Has t u) (ht : 1 ≤ t) (he : x.inv = some y) :
    y.Has t u⁻¹ := by
  simp only [Patch.inv, bind, Option.bind_eq_some_iff, pure, Option.some.injEq] at he
  obtain ⟨k, hk, rfl⟩ := he
  let z := window (-k.h) k.hi⁻¹ k.lo⁻¹ k.r
  have h : z.Has t |u|⁻¹ := by
    intro hr
    have hb := (hx.peak ht hk hr).2
    have hp := mul_pos hb.pos (scale_pos ht k.h)
    apply window_has ht
    · simpa [scale, Real.rpow_neg (by linarith : 0 ≤ t), mul_inv, one_div, mul_comm] using
        one_div_le_one_div_of_le (hp.trans_le hb.low) hb.high
    · simpa [scale, Real.rpow_neg (by linarith : 0 ≤ t), mul_inv, one_div, mul_comm] using
        one_div_le_one_div_of_le hp hb.low
  split
  next hp =>
    intro hr
    have hs := (hx.peak ht hk hr).2.sign
    rw [ite_eq_left hp] at hs
    simpa [abs_of_pos hs] using h hr
  next hn =>
    intro hr
    have hs := (hx.peak ht hk (Radius.parts hr ht).2).2.sign
    rw [ite_eq_right hn] at hs
    simpa [abs_of_neg hs] using h.neg ht hr

lemma rpow_upper {a b c : ℝ} {n : ℕ} (ha : 0 ≤ a) (hab : a ≤ b) (hc : 0 ≤ c)
    (hn : c ≤ n) : a^c ≤ max 1 b ^ n := by
  exact (Real.rpow_le_rpow ha (le_max_of_le_right hab) hc).trans
    ((Real.rpow_le_rpow_of_exponent_le (le_max_left ..) hn).trans_eq (Real.rpow_natCast _ _))

lemma Patch.Has.power {b : Rat} (hx : x.Has t u) (ht : 1 ≤ t) (hu : 0 ≤ u) (hb : 0 < b)
    (he : x.power b = some y) : y.Has t (u^(b : ℝ)) := by
  have hb' : (0 : ℝ) < b := by exact_mod_cast hb
  unfold Patch.power at he
  split at he
  next heq =>
    simp at he heq
    subst y
    intro hr
    specialize hx hr
    simp [heq, Encloses] at hx
    simp [heq, Encloses, hx, Real.zero_rpow hb'.ne']
  simp only [bind, Option.bind_eq_some_iff, Option.guard_eq_some', pure, Option.some.injEq] at he
  obtain ⟨k, hk, _, hn, rfl⟩ := he
  intro hr
  have h := (hx.peak ht hk hr).2
  have hl := h.low
  have hh := h.high
  rw [abs_of_nonneg hu] at hl hh
  have hs := scale_pos ht k.h
  have hn' : (b:ℝ) ≤ (b.ceil.toNat : ℝ) := by exact_mod_cast hn
  have eq : scale t (k.h*b) = scale t k.h ^ (b:ℝ) := by
    simp [scale, Real.rpow_mul (by linarith : 0 ≤ t)]
  apply window_has ht
  · rw [eq]
    push_cast
    apply le_trans _ (Real.rpow_le_rpow (mul_pos h.pos hs).le hl hb'.le)
    rw [Real.mul_rpow h.pos.le hs.le]
    apply mul_le_mul_of_nonneg_right _ (Real.rpow_nonneg hs.le _)
    apply inv_le_of_inv_le₀ (Real.rpow_pos_of_pos h.pos _)
    rw [← Real.inv_rpow h.pos.le]
    exact rpow_upper (inv_pos.mpr h.pos).le le_rfl hb'.le hn'
  · rw [eq]
    push_cast
    have hp := nonneg_of_mul_nonneg_left (hu.trans hh) hs
    apply (Real.rpow_le_rpow hu hh hb'.le).trans
    rw [Real.mul_rpow hp hs.le]
    exact mul_le_mul_of_nonneg_right (rpow_upper hp le_rfl hb'.le hn') (Real.rpow_nonneg hs.le _)

end
end TensorEngine.Core.Chart
