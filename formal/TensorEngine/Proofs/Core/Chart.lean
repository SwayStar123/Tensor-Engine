import TensorEngine.Proofs.Core.ChartJet

/-! The RMS exponent of a normalized input, deterministic part only. Consumer: for normalized inputs with uniformly
bounded moments of order max(2, 2 growth) and fixed mass away from zero on the
returned union of signs, the RMS has exponent value (mean square: twice value).
At zero scale neither mass nor non-cancellation is decided here. -/
namespace TensorEngine.Core.Chart
noncomputable section

def Result.support (k : Result) (neg : Bool) := if neg then k.neg else k.pos

def side (neg : Bool) (z : ℝ) := if neg then -z else z

/-- The compact bound, both ends and the required signs all concern the same real function. -/
structure Witness (f : Fn) (s : Rat) (k : Result) : Prop where
  scale_ne : s ≠ 0
  degree : 0 ≤ k.degree
  growth : k.degree ≤ k.growth
  tight : 0 < s → k.growth = k.degree
  massSet : k.pos ∨ k.neg
  globalBound : ∃ K : ℝ, 0 < K ∧ ∀ x : ℝ, |f x| ≤ K * scale (max 1 |x|) k.growth
  lowerTail : 0 < s → ∃ R c : ℝ, 1 ≤ R ∧ 0 < c ∧
    ∀ b, k.support b → ∀ z : ℝ, R ≤ z → c * scale z k.degree ≤ |f (side b z)|
  germ : s < 0 → ∃ r c K : ℝ, 0 < r ∧ r ≤ 1 ∧ 0 < c ∧ 0 < K ∧
    ∀ b (z : ℝ), 0 ≤ z → z ≤ r →
      |f (side b z)| ≤ K * scale z k.degree ∧
      (k.support b → 0 < z → c * scale z k.degree ≤ |f (side b z)|)

lemma Radius.eventual {r : Radius} (h : 0 < r.gap) :
    ∃ R : ℝ, ∀ t : ℝ, 1 ≤ t → R ≤ t → r.At t := by
  refine ⟨max 1 (r.threshold : ℝ) ^ (r.gap : ℝ)⁻¹, fun t ht he => ?_⟩
  have hp : (0 : ℝ) < r.gap := by exact_mod_cast h
  exact (le_max_right ..).trans ((Real.rpow_inv_le_iff_of_pos (by positivity)
    (zero_le_one.trans ht) hp).mp he)

variable {x : Summary} {f : Fn} {h : Rat} {n b : Bool} {p : Patch}

def BoundsAt (f : Fn) (n b : Bool) (h : Rat) (live : Bool) (R c K : ℝ) :=
  ∀ t : ℝ, R ≤ t → |f (arg n b t)| ≤ K * scale t h ∧
    (live → c * scale t h ≤ |f (arg n b t)|)

lemma Good.lower (hx : Good x f) (hp : x.get n b = some p) (h : Rat) :
    ∃ R c : ℝ, 0 < c ∧ ∀ t : ℝ, 1 ≤ t → R ≤ t → p.attains h →
      c * scale t h ≤ |f (arg n b t)| := by
  by_cases ha : p.attains h
  · simp only [Patch.attains, Option.any_eq_true, decide_eq_true_eq] at ha
    obtain ⟨k, hk, rfl, hg⟩ := ha
    obtain ⟨R, hr⟩ := Radius.eventual hg
    have H (t : ℝ) (ht : 1 ≤ t) (hR : R ≤ t) :=
      ((hx.chart hp ht).peak ht hk (hr t ht hR)).2
    exact ⟨R, k.lo, (H _ (le_max_left 1 R) (le_max_right ..)).pos, fun t ht hR _ => (H t ht hR).low⟩
  exact ⟨1, 1, one_pos, fun _ _ _ a => (ha a).elim⟩

lemma Good.oneSide (hx : Good x f) (hp : x.get n b = some p) (hu : p.below h) :
    ∃ R c K : ℝ, 1 ≤ R ∧ 0 < c ∧ 0 < K ∧ BoundsAt f n b h (p.attains h) R c K := by
  simp only [Patch.below, Bool.and_eq_true, Bool.or_eq_true, decide_eq_true_eq,
    List.isEmpty_iff] at hu
  obtain ⟨A, ha⟩ := Radius.eventual hu.1
  obtain ⟨B, c, hc, hb⟩ := hx.lower hp h
  refine ⟨max 1 (max A B), c, max 1 (norm p.p : ℝ), le_max_left .., hc,
    lt_of_lt_of_le one_pos (le_max_left ..),?_⟩
  intro t ht
  obtain ⟨h1, hab⟩ := max_le_iff.mp ht
  obtain ⟨hA, hB⟩ := max_le_iff.mp hab
  refine ⟨?_, hb t h1 hB⟩
  have hg := hx.chart hp h1
  have hr := ha t h1 hA
  rcases hu.2 with he|he
  · specialize hg hr
    simp [he, Encloses] at hg
    rw [hg, abs_zero]
    exact mul_nonneg (le_trans zero_le_one (le_max_left ..)) (scale_pos h1 _).le
  · exact (hg.upper h1 hr).trans (mul_le_mul (le_max_right ..) (scale_mono h1 he)
      (scale_pos h1 _).le (le_trans zero_le_one (le_max_left ..)))

lemma BoundsAt.weaken {l : Bool} {R c K R' c' K' : ℝ} (hb : BoundsAt f n b h l R c K)
    (hr : 1 ≤ R) (hR : R ≤ R') (hc : c' ≤ c) (hk : K ≤ K') : BoundsAt f n b h l R' c' K' := by
  intro t ht
  have hs := (scale_pos (hr.trans (hR.trans ht)) h).le
  have H := hb t (hR.trans ht)
  exact ⟨H.1.trans (mul_le_mul_of_nonneg_right hk hs),
    fun hl => (mul_le_mul_of_nonneg_right hc hs).trans (H.2 hl)⟩

def Estimates (f : Fn) (n : Bool) (h : Rat) (l : Bool → Bool) :=
  ∃ R c K : ℝ, 1 ≤ R ∧ 0 < c ∧ 0 < K ∧ ∀ b, BoundsAt f n b h (l b) R c K

lemma Good.pair {q : Patch} (hx : Good x f) (hp : x.get n false = some p)
    (hq : x.get n true = some q) (hu : p.below h) (hv : q.below h) :
    Estimates f n h (fun b => if b then q.attains h else p.attains h) := by
  obtain ⟨R, c, K, hr, hc, hk, hp'⟩ := hx.oneSide hp hu
  obtain ⟨S, d, L, hs, hd, _, hq'⟩ := hx.oneSide hq hv
  refine ⟨max R S, min c d, max K L, le_max_of_le_left hr, lt_min hc hd,
    lt_of_lt_of_le hk (le_max_left ..),?_⟩
  rintro (_|_)
  · exact hp'.weaken hr (le_max_left ..) (min_le_left ..) (le_max_left ..)
  · exact hq'.weaken hs (le_max_right ..) (min_le_right ..) (le_max_right ..)

lemma Estimates.globalBound {l} (hf : Estimates f false h l) (hg : 0 ≤ h) (hb : CompactBound f) :
    ∃ K : ℝ, 0 < K ∧ ∀ x : ℝ, |f x| ≤ K * scale (max 1 |x|) h := by
  obtain ⟨R, c, K, hr, _, hk, H⟩ := hf
  obtain ⟨M, hm⟩ := hb R
  have hp : 0 < max K M := lt_of_lt_of_le hk (le_max_left ..)
  refine ⟨max K M, hp, fun z => ?_⟩
  rcases le_total |z| R with h'|h'
  · have hh := scale_mono (le_max_left 1 |z|) hg
    rw [scale_zero] at hh
    exact (hm z h').trans ((le_max_right ..).trans (le_mul_of_one_le_right hp.le hh))
  · have ht := hr.trans h'
    rw [max_eq_right ht]
    apply le_trans _ (mul_le_mul_of_nonneg_right (le_max_left ..) (scale_pos ht h).le)
    rcases le_total 0 z with h0|h0
    · simpa [arg, abs_of_nonneg h0] using (H false _ h').1
    · simpa [arg, abs_of_nonpos h0] using (H true _ h').1

lemma Estimates.germ {k : Result} (he : Estimates f true (-k.degree) k.support)
    (hd : 0 ≤ k.degree) (hc : k.degree = 0 ∨ Continuous f) :
    ∃ r c K : ℝ, 0 < r ∧ r ≤ 1 ∧ 0 < c ∧ 0 < K ∧
    ∀ b (z : ℝ), 0 ≤ z → z ≤ r →
      |f (side b z)| ≤ K * scale z k.degree ∧
      (k.support b → 0 < z → c * scale z k.degree ≤ |f (side b z)|) := by
  obtain ⟨R, c, K, hr, hc', hk, H⟩ := he
  have hp : 0 < R := zero_lt_one.trans_le hr
  let M := max K |f 0|
  have hm : K ≤ M := le_max_left ..
  refine ⟨R⁻¹, c, M, inv_pos.mpr hp, inv_le_one_of_one_le₀ hr, hc', hk.trans_le hm, fun b z hz hR => ?_⟩
  have hh (u : ℝ) (hu : 0 < u) (hU : u ≤ R⁻¹) :
      |f (side b u)| ≤ K * scale u k.degree ∧
      (k.support b → c * scale u k.degree ≤ |f (side b u)|) := by
    have h' := (inv_anti₀ hu hU)
    rw [inv_inv] at h'
    simpa [side, arg, scale, Real.inv_rpow hu.le, Real.rpow_neg hu.le] using H b _ h'
  refine ⟨?_, fun a h => (hh z h hR).2 a⟩
  rcases hc with h0|hc
  · rcases hz.eq_or_lt with rfl|hz
    · simp [side, h0, M]
    · exact (hh z hz hR).1.trans (mul_le_mul_of_nonneg_right hm (Real.rpow_nonneg hz.le _))
  apply le_trans _ (mul_le_mul_of_nonneg_right hm (Real.rpow_nonneg hz _))
  have hl : Continuous (fun u => |f (side b u)|) := by
    apply Continuous.abs
    apply hc.comp
    cases b
    · exact continuous_id
    · exact continuous_neg
  have hv : Continuous (fun u => K * scale u k.degree) :=
    continuous_const.mul (Real.continuous_rpow_const (by exact_mod_cast hd))
  have hs := isClosed_le hl hv
  have sub : Set.Ioc 0 R⁻¹ ⊆ {u | |f (side b u)| ≤ K * scale u k.degree} :=
    fun u hu => (hh u hu.1 hu.2).1
  have hsub := closure_minimal sub hs
  rw [closure_Ioc (inv_pos.mpr hp).ne] at hsub
  exact hsub ⟨hz, hR⟩

lemma Good.check {a b p q : Patch} {s h d g : Rat} {k : Result} (hx : Good x f)
    (ha : x.tail.pos = some a) (hb : x.tail.neg = some b)
    (hp : (if s < 0 then x.germ else x.tail).pos = some p)
    (hq : (if s < 0 then x.germ else x.tail).neg = some q)
    (he : check x s a b p q h d g = some k) : Witness f s k := by
  unfold Chart.check at he
  generalize e : (if s < 0 then -d else d) = chosen at he
  split at he
  next ok =>
    cases he
    obtain ⟨⟨hs, hd, hg, ht, hc⟩, hh, ua, ub, up, uq, live⟩ := ok
    rw [← e] at hh
    have H := hx.pair (n := false) ha hb ua ub
    refine ⟨hs, hd, hg, ht, live, H.globalBound (hd.trans hg) hx.bounded,?_,?_⟩
    · intro hpos
      rw [ite_eq_right (not_lt.mpr hpos.le)] at hp hq hh
      subst h
      obtain ⟨R, c, K, hr, hl, _, hB⟩ := hx.pair (n := false) hp hq up uq
      exact ⟨R, c, hr, hl, fun b hb z hz => (hB b z hz).2 hb⟩
    · intro hneg
      rw [ite_eq_left hneg] at hp hq hh
      subst h
      apply Estimates.germ (k := ⟨d, g, p.attains (-d), q.attains (-d)⟩) _ hd ((hc hneg).imp_right hx.cont)
      exact hx.pair (n := true) hp hq up uq
  contradiction

theorem decideAt_sound {s : Rat} {k : Result} (hx : Good x f) (he : decideAt x s = some k) :
    Witness f s k := by
  simp only [decideAt, bind, Option.bind_eq_some_iff] at he
  obtain ⟨a, ha, b, hb, p, hp, q, hq, he⟩ := he
  exact hx.check ha hb hp hq he

theorem compute_sound {p : List Code} {s : Rat} {r : Reply} (he : compute p s = some r) :
    ∃ f, eval reals p = some f ∧ Good r.charts f ∧ Witness f s r.witness ∧
      r.value = s * r.witness.degree ∧ exponent r.charts s = some r.value := by
  simp only [compute, bind, Option.bind_eq_some_iff, pure, Option.some.injEq] at he
  obtain ⟨x, hx, k, hk, rfl⟩ := he
  obtain ⟨f, hf, h⟩ := eval_sound p x hx
  exact ⟨f, hf, h, decideAt_sound h hk, rfl, by simp [exponent, hk]⟩

def Certified (p : List Code) (sign : Option Bool) (s h : Rat) : Prop :=
  ∃ f k, eval reals p = some f ∧ Witness f s k ∧ k.degree = h ∧
    ∀ b, sign = some b → k.support b

def Both (v d : List Code) (sign : Option Bool) (s : Rat) (a : Degrees) : Prop :=
  Certified v sign s a.value ∧ Certified d sign s a.slope

lemma certified_of_compute {p s r sign} (h : compute p s = some r)
    (hs : supported sign r.witness) : Certified p sign s r.witness.degree := by
  obtain ⟨f, hf, _, w, _⟩ := compute_sound h
  refine ⟨f, r.witness, hf, w, rfl, ?_⟩
  rintro b rfl
  exact hs

lemma degrees_sound {v d sign s a} (h : degrees v d sign s = some a) : Both v d sign s a := by
  unfold degrees at h
  obtain ⟨r, hr, h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨u, hu, h⟩ := Option.bind_eq_some_iff.mp h
  by_cases ok : supported sign r.witness && supported sign u.witness
  · simp [ok, guard] at h
    subst a
    exact ⟨certified_of_compute hr (Bool.and_eq_true_iff.mp ok).1,
           certified_of_compute hu (Bool.and_eq_true_iff.mp ok).2⟩
  · simp [ok, guard] at h

/-- Only the non-unit regimes consume these witnesses. Free profiles form the maximum
    of the two lines; all profiles require a separate unit moment certificate. -/
def Profile.Valid (v d : List Code) (sign : Option Bool) (r : Profile) : Prop :=
    match r with
    | .unit => degrees v d sign (-1) = none ∧ degrees v d sign 1 = none
    | .bounded a => Both v d sign (-1) a
    | .growing b => Both v d sign 1 b
    | .free a b => Both v d sign (-1) a ∧ Both v d sign 1 b ∧ a.value ≤ b.value ∧ a.slope ≤ b.slope

lemma profile_valid (v d : List Code) (sign : Option Bool) :
    Profile.Valid v d sign (profile v d sign) := by
  unfold Profile.Valid profile
  cases h₁ : degrees v d sign (-1) <;> cases h₂ : degrees v d sign 1
  · exact ⟨rfl, rfl⟩
  · exact degrees_sound h₂
  · exact degrees_sound h₁
  · rename_i a b
    dsimp only
    by_cases h : a.value ≤ b.value ∧ a.slope ≤ b.slope
    · rw [ite_eq_left h]
      exact ⟨degrees_sound h₁, degrees_sound h₂, h⟩
    · rw [ite_eq_right h]
      exact degrees_sound h₁

/-- The closed half-line a signed point law lives on; a floor of zero includes zero. -/
def OnSide (sign : Option Bool) (z : ℝ) : Prop := match sign with
  | none => True
  | some neg => if neg then z ≤ 0 else 0 ≤ z

/-- What `onSide sign` substitutes for the input. -/
def sideInput : Option Bool → Fn
  | none => id
  | some neg => fun z => if neg then -|z| else |z|

lemma sideInput_eq {sign z} (h : OnSide sign z) : sideInput sign z = z := by
  rcases sign with _|_|_
  · rfl
  · exact abs_of_nonneg h
  · change -|z| = z
    rw [abs_of_nonpos h, neg_neg]

/-- The three prefix slots end in the side input; every later slot is the program read there. -/
lemma table_onSide (neg : Bool) (p : List Code) :
    ∃ s : Array (Option Fn), s.size = 3 ∧ s[2]?.join = some (sideInput (some neg)) ∧
      table reals (onSide (some neg) p) = s ++ table (realsWith (sideInput (some neg))) p := by
  have h3 : (table reals (onSide (some neg) [])).size = 3 := by simp [onSide]
  have h2 : (table reals (onSide (some neg) []))[2]?.join = some (sideInput (some neg)) := by
    cases neg <;> simp [onSide, table, step, reals, realUnary, sideInput, rect, Function.comp_def]
  refine ⟨table reals (onSide (some neg) []), h3, h2, ?_⟩
  induction p using List.reverseRecOn with
  | nil => simp [table]
  | append_singleton cs c ih =>
    have push {β} (b : Algebra β) (l : List Code) (c : Code) :
        table b (l ++ [c]) = (table b l).push (step b (table b l) c) := by
      simp [table, List.foldl_append]
    have e : onSide (some neg) (cs ++ [c]) = onSide (some neg) cs ++ [c.lift] := by
      simp [onSide]
    rw [e, push, push, ih, Array.push_append]
    have get (i : Nat) (t : Array (Option Fn)) :
        (table reals (onSide (some neg) []) ++ t)[i+3]? = t[i]? := by
      rw [Array.getElem?_append_right (by omega), h3, Nat.add_sub_cancel]
    congr 2
    cases c <;> simp only [Code.lift, step, get]
    · rw [Array.getElem?_append_left (by omega), h2]
      simp [reals, realsWith, realUnary]
    all_goals rfl

lemma eval_onSide (sign : Option Bool) {p : List Code} (hp : p ≠ []) :
    eval reals (onSide sign p) = eval (realsWith (sideInput sign)) p := by
  cases sign with
  | none => rfl
  | some neg =>
    obtain ⟨s,_,_,e⟩ := table_onSide neg p
    change (table reals _).back?.join = (table (realsWith _) p).back?.join
    have h : 0 < (table (realsWith (sideInput (some neg))) p).size := by
      simpa using List.length_pos_iff.mpr hp
    rw [e, Array.back?_append, Array.back?_eq_getElem?, Array.getElem?_eq_getElem (by omega),
      Option.some_or]

lemma runs_onSide (sign : Option Bool) {F : Nat → Fn} {p : List Code}
    (h : Runs reals F (onSide sign p).toArray) :
    ∃ G, Runs (realsWith (sideInput sign)) G p.toArray := by
  cases sign with
  | none => exact ⟨F, h⟩
  | some neg =>
    obtain ⟨s,hs,_,e⟩ := table_onSide neg p
    refine ⟨fun i => F (i+3), fun i hi => ?_⟩
    have H := h (i+3) (by simp [onSide] at hi ⊢; omega)
    rwa [List.toList_toArray, e, Array.getElem?_append_right (by omega), hs,
      Nat.add_sub_cancel] at H

/-- The program as written is defined on the closed half-line (`atReal`); `X`, `Y` are the
    one-program half-line readings that `Profile.Valid` charts. On that half-line the tape `d` is
    the forward selection of the total extension `x` (`tangent`), and its two-sided derivative,
    also at zero, off countably many transverse ties. Softplus needs no continuity: `localSlope`
    refuses it on a live path, and a dead one is constant. -/
theorem profile_sound {v d sign r} (h : checkedProfile v sign = some (r,d)) :
    (∃ x y X Y, eval extend v = some x ∧ eval extend d = some y ∧
      eval reals (onSide sign v) = some X ∧ eval reals (onSide sign d) = some Y ∧
      (∀ z, OnSide sign z → eval (atReal z) v = some (x z) ∧ eval (atReal z) d = some (y z) ∧
        X z = x z ∧ Y z = y z) ∧
      ∃ R l, Runs extend R d.toArray ∧ Runs activity l v.toArray ∧ {z | ¬Regular false v R z}.Countable ∧
        ∀ z, OnSide sign z → y z = tangent v l R z (v.length - 1) ∧
          (Regular false v R z → HasDerivAt x (y z) z)) ∧
    Profile.Valid (onSide sign v) (onSide sign d) sign r := by
  simp only [checkedProfile, bind, pure, Option.bind_eq_some_iff, Option.some.injEq, Prod.mk.injEq] at h
  obtain ⟨_,h₁,w,he,_,h₂,_,h₃,rfl,rfl⟩ := h
  unfold guard at h₁ h₂ h₃
  split at h₁
  next ok =>
    split at h₂
    next valid =>
      simp only [Bool.and_eq_true, Bool.not_eq_true', List.isEmpty_eq_false_iff] at ok
      refine ⟨?_, profile_valid _ _ _⟩
      obtain ⟨F,hF⟩ := runs_real (Bool.and_eq_true_iff.mp valid).2
      obtain ⟨G,hG⟩ := runs_onSide sign hF
      have hv := List.length_pos_iff.mpr ok.1
      have hGv := derivative_before he hG
      obtain ⟨R,hR⟩ := runs_extend hG
      have written (z : ℝ) (hz : OnSide sign z) := (runs_unread (runs_defined hG z) hR (sideInput_eq hz)).2
      have zero : OnSide sign 0 := by rcases sign with _|_|_ <;> simp [OnSide]
      have hRv := derivative_before he (runs_total (written 0 zero) rfl)
      have ev := hRv.last (by simpa)
      have Xv := hGv.last (by simpa)
      have hw := derivative_ne_nil he
      have hl := List.length_pos_iff.mpr hw
      have Yd := hG.last (by simpa)
      have ed := hR.last (by simpa)
      simp only [List.size_toArray] at ev Xv Yd ed
      have hact := runs_of_all ok.2
      refine ⟨_, _, _, _, ev, ed, (eval_onSide sign ok.1).trans Xv, (eval_onSide sign hw).trans Yd,
        fun z hz => ?_, ?_⟩
      · have hRz := written z hz
        have pv := (runs_atReal (derivative_before he hRz) rfl).last (by simpa)
        have pd := (runs_atReal hRz rfl).last (by simpa)
        simp only [List.size_toArray] at pv pd
        have sv := (runs_unread (derivative_before he (runs_defined hG z)) (derivative_before he hR)
          (sideInput_eq hz)).1 (v.length - 1) (by simp; omega)
        have sd := (runs_unread (runs_defined hG z) hR (sideInput_eq hz)).1 (w.length - 1) (by simp; omega)
        exact ⟨pv, pd, sv.symm, sd.symm⟩
      cases hrev : reverseSlope v false with
      | some p =>
        obtain rfl : p = w := by simpa [derivative, hrev] using he
        refine ⟨R, _, hR, hact, regular_countable v R, fun z hz => ?_⟩
        exact reverseSlope_sound hv hact hrev (written z hz) (hasDerivAt_id z)
      | none =>
        have hj : Jet.slope v = some w := by simpa [derivative, hrev] using he
        split at h₃
        next whole =>
          simp only [hrev, Option.isSome_none, Bool.false_or] at whole
          obtain ⟨F,hF⟩ := runs_real whole
          have FR : Runs extend F w.toArray := runs_total (runs_defined (g := id) hF 0) rfl
          have ex := (derivative_before he FR).last (by simpa)
          have ey := FR.last (by simpa)
          simp only [List.size_toArray] at ex ey
          rw [Option.some.inj (ev.symm.trans ex), Option.some.inj (ed.symm.trans ey)]
          exact ⟨F, _, FR, hact, regular_countable v F, fun z _ =>
            ⟨(Jet.slope_sound hact hj hF z).1, fun _ => (Jet.slope_sound hact hj hF z).2⟩⟩
        contradiction
    contradiction
  contradiction

private theorem project_eval {α : Type} {a : Algebra α} {small : α → Bool} {p : List Code}
    {x : α} (hp : project a small p = some x) :
    (table a p).all Option.isSome ∧ eval a p = some x := by
  let next := fun (st : Array (Option α)) (c : Code) => do
    let y ← step a st c
    guard (small y)
    return st.push (some y)
  have aux (cs : List Code) (st) (h : cs.foldlM next #[] = some st) :
      table a cs = st ∧ st.all Option.isSome := by
    induction cs using List.reverseRecOn generalizing st with
    | nil =>
      simp at h
      subst st
      simp [table]
    | append_singleton cs c ih =>
      rw [List.foldlM_append] at h
      obtain ⟨u,hu,h⟩ := Option.bind_eq_some_iff.mp h
      obtain ⟨eq,ok⟩ := ih u hu
      simp only [List.foldlM_cons, List.foldlM_nil, next, bind, pure,
        Option.bind_eq_some_iff, Option.some.injEq] at h
      obtain ⟨_,⟨y,hy,_,_,rfl⟩,rfl⟩ := h
      have push : table a (cs ++ [c]) = (table a cs).push (step a (table a cs) c) := by
        simp [table, List.foldl_append]
      rw [push, eq, hy]
      simp at ok ⊢
      grind
  obtain ⟨st,hst,he⟩ := Option.bind_eq_some_iff.mp hp
  obtain ⟨rfl,ok⟩ := aux p st hst
  exact ⟨ok,he⟩

private structure Representation {α : Type} (a : Algebra α) (R : α → Fn → Prop) : Prop where
  input : R a.input id
  const : ∀ q, R (a.const q) (fun _ => q)
  unary : ∀ {op x f y g}, R x f → a.unary op x = some y → realUnary op f = some g → R y g
  binary : ∀ {op x f y g z h}, R x f → R y g → a.binary op x y = some z →
    realBinary op f g = some h → R z h

private theorem represents {α : Type} [Inhabited α] {a : Algebra α} {R : α → Fn → Prop}
    (law : Representation a R) {p : List Code} {f : Nat → Fn} {small : α → Bool}
    (hr : Runs reals f p.toArray) {x : α} (h : project a small p = some x) (hn : 0 < p.length) :
    R x (f (p.length - 1)) := by
  obtain ⟨ha,he⟩ := project_eval h
  let v : Nat → α := fun i => (table a p)[i]?.join.getD default
  have hv : Runs a v p.toArray := runs_of_all ha
  have valid (i : Nat) (hi : i < p.length) : R (v i) (f i) := by
    induction i using Nat.strong_induction_on with
    | h i ih =>
      have hc : p.toArray[i]? = some p[i] := by simp
      have ha' := hv.read hc
      have hr' := hr.read hc
      generalize p[i] = c at ha' hr'
      cases c <;> simp only [Reads, reals] at ha' hr'
      · rw [← ha', ← hr']
        exact law.input
      · rw [← ha', ← hr']
        exact law.const _
      · exact law.unary (ih _ ha'.1 (ha'.1.trans hi)) ha'.2 hr'.2
      · exact law.binary (ih _ ha'.1 (ha'.1.trans hi)) (ih _ ha'.2.1 (ha'.2.1.trans hi))
          ha'.2.2 hr'.2.2
  have hx := hv.last (by simpa)
  simp only [List.size_toArray, he, Option.some.injEq] at hx
  rw [hx]
  exact valid _ (by omega)

def Line.Means (x : Line) (f : Fn) := ∀ z, f z = x.slope * z + (x.bias : ℝ)

private lemma inv_eq {f h : Fn} (he : inverse f = some h) : h = (fun z => (f z)⁻¹) := by
  unfold inverse at he
  split at he
  · exact (Option.some.inj he).symm
  contradiction

private lemma Line.inv_means {x y : Line} {f h : Fn} (hx : x.Means f) (hy : x.inv = some y)
    (he : inverse f = some h) : y.Means h := by
  unfold Line.inv at hy
  split at hy
  next ok =>
    cases hy
    rw [inv_eq he]
    intro z
    simp [hx z, ok.1]
  contradiction

private lemma Line.mul_means {x y w : Line} {f g : Fn} (hx : x.Means f) (hy : y.Means g)
    (he : x.mul y = some w) : w.Means (fun z => f z * g z) := by
  unfold Line.mul at he
  split at he
  next ok =>
    cases he
    intro z
    rcases ok with e|e <;> simp [hx z, hy z, e] <;> ring
  contradiction

private lemma lines_sound : Representation lines Line.Means := by
  constructor
  · intro z
    simp [lines]
  · intro q z
    simp [lines]
  · intro op x f y g hx he hg
    cases op <;> simp only [lines, reduceCtorEq] at he <;> try contradiction
    case inv => exact Line.inv_means hx he hg
    case natPow =>
      split at he
      next h =>
        subst_vars
        cases he
        cases hg
        simpa [Line.Means] using hx
      contradiction
    cases he
    cases hg
    intro z
    simp [Line.neg, hx z, add_comm]
  · intro op x f y g w h hx hy he hh
    cases op <;> simp only [lines, realBinary, reduceCtorEq] at he hh <;> try contradiction
    case div =>
      obtain ⟨u,hu,rfl⟩ := Option.map_eq_some_iff.mp hh
      obtain ⟨l,hl,e⟩ := Option.bind_eq_some_iff.mp he
      exact Line.mul_means hx (Line.inv_means hy hl hu) e
    case mul =>
      cases hh
      exact Line.mul_means hx hy he
    all_goals
      cases he
      cases hh
      intro z
      simp [Line.add, Line.neg, hx z, hy z]
      ring

def Dilation (d : Rat) (f : Fn) := ∀ c : ℝ, 0 < c → ∀ x, f (c*x) = c ^ (d:ℝ) * f x

private lemma weights_sound : Representation weights Dilation := by
  constructor
  · intro c hc x
    simp [weights]
  · intro q c hc x
    simp [weights]
  · intro op d f e g hd he hg c hc x
    cases op <;> simp only [weights] at he
    case neg =>
      cases he
      cases hg
      simp [hd c hc x]
    case selfMul =>
      cases he
      cases hg
      simp only [hd c hc x, Rat.cast_add, Real.rpow_add hc]
      ring
    case rect b =>
      cases he
      cases hg
      have hp := (Real.rpow_pos_of_pos hc (d:ℝ)).le
      cases b
      · simp [rect, hd c hc x, mul_max_of_nonneg _ _ hp]
      · simp [rect, hd c hc x, abs_mul, abs_of_nonneg hp]
    case inv =>
      cases he
      rw [inv_eq hg]
      simp [hd c hc x, Real.rpow_neg hc.le, mul_comm]
    case natPow =>
      cases he
      cases hg
      simp [hd c hc x, mul_pow, Real.rpow_mul hc.le]
    case power =>
      cases he
      rw [(power_eq hg).1]
      simp only [hd c hc x, Rat.cast_mul, Real.rpow_mul hc.le,
        Real.mul_rpow (Real.rpow_pos_of_pos hc _).le ((power_eq hg).2.1 x)]
    all_goals
      split at he
      · subst d
        cases he
        cases hg
        simp [hd c hc x]
      contradiction
  · intro op d f e g k h hd he hk hh c hc x
    cases op <;> simp only [weights, realBinary] at hk hh
    case div =>
      obtain ⟨u,hu,rfl⟩ := Option.map_eq_some_iff.mp hh
      cases hk
      rw [inv_eq hu]
      simp only [hd c hc x, he c hc x, Rat.cast_sub, Real.rpow_sub hc, mul_inv_rev, div_eq_mul_inv]
      ring
    case share => contradiction
    case maskMul => contradiction
    case extreme b =>
      split at hk
      next h =>
        subst e
        cases hk
        cases hh
        have hp := (Real.rpow_pos_of_pos hc (d:ℝ)).le
        cases b <;> simp [extreme, hd c hc x, he c hc x, mul_max_of_nonneg _ _ hp, mul_min_of_nonneg _ _ hp]
      contradiction
    case mul =>
      cases hk
      cases hh
      simp only [hd c hc x, he c hc x, Rat.cast_add, Real.rpow_add hc]
      ring
    all_goals
      split at hk
      · subst e
        cases hk
        cases hh
        simp only [hd c hc x, he c hc x]
        ring
      contradiction

theorem action_sound {p : List Code} {m : Option Line} {d : Option Rat} (h : action p = some (m,d)) :
    ∃ f, eval reals p = some f ∧
      (∀ l, m = some l → l.Means f) ∧ (∀ k, d = some k → Dilation k f) := by
  let _ : Inhabited Line := ⟨⟨0,0⟩⟩
  simp only [action, bind, pure, Option.bind_eq_some_iff, Option.some.injEq, Prod.mk.injEq] at h
  obtain ⟨_,hg,rfl,rfl⟩ := h
  unfold guard at hg
  split at hg
  next ok =>
    simp only [Bool.and_eq_true, Bool.not_eq_true', List.isEmpty_eq_false_iff] at ok
    have hn := List.length_pos_iff.mpr ok.1
    obtain ⟨v,hv⟩ := runs_real ok.2
    refine ⟨v (p.length - 1), by simpa using hv.last (by simpa), ?_⟩
    generalize hx : project lines _ p = r
    have line : ∀ l, r = some l → l.Means (v (p.length - 1)) := by
      rintro l rfl
      exact represents lines_sound hv hx hn
    refine ⟨line, fun k hk => ?_⟩
    split at hk
    next ok =>
      cases hk
      simp only [Option.any_eq_true, beq_iff_eq] at ok
      obtain ⟨l,hl,hb⟩ := ok
      intro c _ x
      rw [line l hl (c*x), line l hl x, hb, Rat.cast_zero, Rat.cast_one, Real.rpow_one]
      ring
    exact represents weights_sound hv hk hn
  contradiction

/-- A structural chain starts with a live data premise. A conditional Gaussian
    certificate additionally requires an eligible draw on that chain. -/
inductive Carried (cs : List Carrier) : Nat → Bool → Prop
  | source {i} (h : cs[i]? = some .source) : Carried cs i false
  | draw {i j g} (h : cs[i]? = some (.draw true false false false false true [j])) (earlier : j < i)
      (row : Carried cs j g) : Carried cs i true
  | linear {i j g} (h : cs[i]? = some (.transport true [(j, true)])) (earlier : j < i)
      (row : Carried cs j g) : Carried cs i g

lemma Carried.append {cs : List Carrier} {i : Nat} {g : Bool} (h : Carried cs i g) (c : Carrier) :
    Carried (cs ++ [c]) i g := by
  induction h with
  | source h =>
    exact .source (by rwa [List.getElem?_append_left (List.getElem?_eq_some_iff.mp h).1])
  | draw h before _ ih =>
    exact .draw (by rwa [List.getElem?_append_left (List.getElem?_eq_some_iff.mp h).1]) before ih
  | linear h before _ ih =>
    exact .linear (by rwa [List.getElem?_append_left (List.getElem?_eq_some_iff.mp h).1]) before ih

lemma Carried.lt {cs : List Carrier} {i : Nat} {g : Bool} (h : Carried cs i g) : i < cs.length := by
  cases h with
  | source h | draw h | linear h => exact (List.getElem?_eq_some_iff.mp h).1

def Carrier.rename (ρ : Nat → Nat) : Carrier → Carrier
  | .source => .source
  | .draw r z m t b l is => .draw r z m t b l (is.map ρ)
  | .transport nz inputs => .transport nz (inputs.map fun (j, b) => (ρ j, b))

lemma Carrier.step {cs : List Carrier} {st : Array (Option Bool)} {ρ : Nat → Nat}
    (ih : ∀ i g, st[i]?.join = some g → Carried cs (ρ i) g)
    {c : Carrier} {g : Bool} (ok : c.check st = some g) : Carried (cs ++ [c.rename ρ]) cs.length g := by
  cases c with
  | source =>
    cases ok
    exact .source (by simp [rename])
  | draw r z m t b l inputs =>
    rcases inputs with _|⟨j,_|⟨_,_⟩⟩ <;> simp only [Carrier.check, reduceCtorEq] at ok
    split at ok
    next valid =>
      simp only [Bool.and_eq_true, Bool.not_eq_true'] at valid
      obtain ⟨⟨⟨⟨⟨rfl,rfl⟩,rfl⟩,rfl⟩,rfl⟩,rfl⟩ := valid
      obtain ⟨q,hq,rfl⟩ := Option.map_eq_some_iff.mp ok
      have prev := ih j q hq
      exact .draw (j := ρ j) (by simp [rename]) prev.lt (prev.append _)
    contradiction
  | transport nz inputs =>
    cases nz
    · simp [Carrier.check] at ok
    rcases inputs with _|⟨⟨j,b⟩,rest⟩
    · simp [Carrier.check] at ok
    cases rest <;> cases b <;> simp [Carrier.check] at ok
    have prev := ih j g ok
    exact .linear (j := ρ j) (by simp [rename]) prev.lt (prev.append _)

/-- Every returned level has a chain in the combined graph. The compact
    frontier may refer to any previously proved sites, even the same one twice. -/
theorem carrier_sound (past : List Carrier) (prior : Array (Option Bool)) (ρ : Nat → Nat)
    (cert : ∀ i g, prior[i]?.join = some g → Carried past (ρ i) g) (cs : List Carrier) :
    let index := fun i => if i < prior.size then ρ i else past.length + (i - prior.size)
    (carriers prior cs).size = prior.size + cs.length ∧
    ∀ i g, (carriers prior cs)[i]?.join = some g →
      Carried (past ++ cs.map (Carrier.rename index)) (index i) g := by
  intro index
  induction cs using List.reverseRecOn with
  | nil =>
    simp only [carriers, List.foldl_nil, List.length_nil, Nat.add_zero, List.map_nil,
      List.append_nil, true_and]
    intro i g hi
    have he : i < prior.size := by
      by_contra! h
      rw [Array.getElem?_eq_none h] at hi
      contradiction
    simpa [index, he] using cert i g hi
  | append_singleton cs c ih =>
    have step : carriers prior (cs ++ [c]) =
        (carriers prior cs).push (c.check (carriers prior cs)) := by
      simp [carriers, List.foldl_append]
    rw [step, List.map_append, ← List.append_assoc]
    refine ⟨by simp [ih.1, Nat.add_assoc], fun i g hi => ?_⟩
    rw [Array.getElem?_push, ih.1] at hi
    split at hi
    next he =>
      subst i
      have idx : index (prior.size + cs.length) = (past ++ cs.map (Carrier.rename index)).length := by
        simp [index]
      rw [idx]
      exact Carrier.step ih.2 hi
    exact (ih.2 i g hi).append _

/-- A marking closed under every graph edge, not just each distinct predecessor.
    Every consumer of a marked value has exactly one input port. -/
def Fenced (sites : List Site) (st : Array Bool) :=
  st.size = sites.length ∧ ∀ (i : Nat) (s : Site), sites[i]? = some s →
    (s.flat → st[i]? = some true) ∧
    ∀ j ∈ s.parents, j < i ∧ (st[j]? = some true → s.parents.length = 1 ∧ st[i]? = some true)

lemma fence_fold {sites : List Site} {st : Array Bool}
    (h : sites.foldlM extendSites #[] = some st) : Fenced sites st := by
  induction sites using List.reverseRecOn generalizing st with
  | nil =>
    simp at h
    subst st
    simp [Fenced]
  | append_singleton sites s ih =>
    rw [List.foldlM_append] at h
    obtain ⟨v,hv,he⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨size,prev⟩ := ih hv
    have hs : extendSites v s = some st := by simpa using he
    simp only [extendSites, bind, Option.bind_eq_some_iff, Option.guard_eq_some', pure,
      Option.some.injEq, List.all_eq_true, decide_eq_true_eq] at hs
    obtain ⟨_,before,_,ok,rfl⟩ := hs
    refine ⟨by simp [size], ?_⟩
    intro i d hi
    have keep (j : Nat) (hj : j < v.size) (b : Bool) : (v.push b)[j]? = v[j]? := by
      simp [Array.getElem?_push, hj.ne]
    by_cases hlt : i < sites.length
    · rw [List.getElem?_append_left hlt] at hi
      obtain ⟨root,step⟩ := prev i d hi
      rw [keep i (by omega)]
      refine ⟨root, fun j hj => ?_⟩
      have hji := step j hj
      rw [keep j (by omega)]
      exact hji
    have hlen := (List.getElem?_eq_some_iff.mp hi).1
    simp only [List.length_append, List.length_singleton] at hlen
    have eq : i = sites.length := by omega
    subst i
    simp at hi
    subst d
    rw [← size, Array.getElem?_push_size]
    refine ⟨fun hflat => by simp [hflat], fun j hj => ?_⟩
    rw [keep j (before j hj)]
    refine ⟨before j hj, fun hj' => ?_⟩
    have inherited : s.parents.any (fun i => v[i]?.getD false) :=
      List.any_eq_true.mpr ⟨j,hj,by simp [hj']⟩
    simp [inherited] at ok ⊢
    exact ok

theorem joins_sound {sites : List Site} (h : joins sites) : ∃ st, Fenced sites st := by
  obtain ⟨st,hs⟩ := Option.isSome_iff_exists.mp h
  exact ⟨st, fence_fold hs⟩

end
end TensorEngine.Core.Chart
