import TensorEngine.Proofs.Core.ChartDiff

/-! A factored jet differentiates the whole scalar, even at a removable kink, and agrees
with the forward selection everywhere. -/
namespace TensorEngine.Core.Chart
noncomputable section

variable {l : Nat → Bool}

lemma still {v : List Code} {f : Nat → Fn} (hl : Runs activity l v.toArray)
    (hf : Runs reals f v.toArray) (k : Nat) :
    k < v.length → l k = false → ∀ a b, f k a = f k b := by
  induction k using Nat.strong_induction_on with
  | _ k ih =>
    intro hk ha
    have e : v.toArray[k]? = some v[k] := by simp [hk]
    exact inactive (hl.read e) (hf.read e) ha (fun i hi hli => ih i hi (by omega) hli)

namespace Jet
open Topology

variable {f : Nat → Fn} {a b t : Jet} {x y w tx ty : Fn} {i k : Nat}

def lift (b : Bool) (g : Fn) : Fn := if b then fun z => z * g z else g

@[simp] lemma lift_true (g : Fn) (z : ℝ) : lift true g z = z * g z := rfl
@[simp] lemma lift_false (g : Fn) (z : ℝ) : lift false g z = g z := rfl

structure Euler (g e : Fn) : Prop where
  cont : Continuous g
  zero : e 0 = 0
  deriv : ∀ z, z ≠ 0 → HasDerivAt g (e z / z) z

open Filter in
lemma Euler.slope {g e : Fn} (h : Euler g e) (z : ℝ) :
    HasDerivAt (fun t => t * g t) (g z + e z) z := by
  by_cases hz : z = 0
  · subst z
    rw [h.zero, add_zero, hasDerivAt_iff_tendsto_slope]
    have hc : Tendsto g (𝓝[≠] (0 : ℝ)) (𝓝 (g 0)) :=
      h.cont.continuousAt.tendsto.mono_left nhdsWithin_le_nhds
    apply hc.congr'
    filter_upwards [self_mem_nhdsWithin] with t ht
    have ht' : t ≠ 0 := ht
    simp [slope_def_field, ht']
  exact ((hasDerivAt_id' z).mul (h.deriv z hz)).congr_deriv (by field_simp)

lemma Euler.flat {g e : Fn} (h : Euler g e) (hc : ∀ z, g z = g 0) (z : ℝ) : e z = 0 := by
  by_cases hz : z = 0
  · subst hz
    exact h.zero
  have h0 : HasDerivAt g 0 z :=
    (hasDerivAt_const z (g 0)).congr_of_eventuallyEq (Filter.Eventually.of_forall hc)
  rcases div_eq_zero_iff.mp ((h.deriv z hz).unique h0) with h'|h'
  · exact h'
  exact (hz h').elim

lemma Euler.abs (c : ℝ) : Euler (fun z => |z*c|) (fun z => |z*c|) := by
  refine ⟨by fun_prop, by simp, fun z hz => ?_⟩
  simp only [abs_mul]
  rcases lt_or_gt_of_ne hz with h|h
  · rw [abs_of_neg h]
    refine ((hasDerivAt_id' z).neg.mul_const |c|).congr_deriv (by field_simp) |>.congr_of_eventuallyEq ?_
    filter_upwards [eventually_lt_nhds h] with t ht using by simp [abs_of_neg ht]
  rw [abs_of_pos h]
  refine ((hasDerivAt_id' z).mul_const |c|).congr_deriv (by field_simp) |>.congr_of_eventuallyEq ?_
  filter_upwards [eventually_gt_nhds h] with t ht using by rw [abs_of_pos ht]

/-- The forward velocity of z^b g(z): g + e when lifted, e/z (extended by e(0) = 0) otherwise. -/
def Moves : Bool → Fn → Fn → Fn → Prop
  | true, g, e, t => ∀ z, t z = g z + e z
  | false, _, e, t => ∀ z, z * t z = e z

lemma Euler.still {g e : Fn} {b : Bool} (h : Euler g e) (hc : ∀ x y, lift b g x = lift b g y) :
    Moves b g e 0 := by
  cases b
  · simp only [lift_false] at hc
    intro z
    simp [h.flat (fun z => hc z 0) z]
  · simp only [lift_true] at hc
    intro z
    have h0 : HasDerivAt (fun t => t * g t) 0 z :=
      (hasDerivAt_const z (z * g z)).congr_of_eventuallyEq (Filter.Eventually.of_forall fun t => hc t z)
    simp [(h.slope z).unique h0]

def Means (a : Jet) (f : Nat → Fn) (v t : Fn) :=
  ∃ g e, a.g.real f = some g ∧ a.e.real f = some e ∧ v = lift a.lifted g ∧
    (a.fixed → ∀ z, g z = g 0) ∧ Euler g e ∧ Moves a.lifted g e t

lemma Means.congr (h : a.Means f x tx) (he : ∀ z, tx z = ty z) : a.Means f x ty := by
  rwa [← funext he]

lemma Means.still (h : a.Means f x tx) (hc : ∀ p q, x p = x q) : a.Means f x 0 := by
  obtain ⟨g,e,hg,he,rfl,hf,h,_⟩ := h
  exact ⟨g,e,hg,he,rfl,hf,h,h.still hc⟩

lemma const_means (q : Rat) : (constant q).Means f (fun _ => q) 0 :=
  ⟨_,_,rfl,rfl,rfl,fun _ _ => rfl,⟨continuous_const,by simp,
    fun z _ => by simpa using hasDerivAt_const z (q : ℝ)⟩, fun z => by simp⟩

lemma binary_sound {op : Binary} (ha : a.Means f x tx) (hb : b.Means f y ty)
    (hv : realBinary op x y = some w) (hj : binary op a b = some t) :
    t.Means f w (fun z => binarySlope op (x z) (y z) (w z) (tx z) (ty z)) := by
  obtain ⟨g,e,hg,he,rfl,hc,h,hta⟩ := ha
  obtain ⟨u,d,hu,hd,rfl,hb,j,htb⟩ := hb
  have fixed : (a.fixed && b.fixed) = true → ∀ z, g z = g 0 ∧ u z = u 0 := fun hh z => by
    obtain ⟨ha,hb'⟩ := Bool.and_eq_true_iff.mp hh
    exact ⟨hc ha z, hb hb' z⟩
  cases op <;> simp only [binary, reduceCtorEq] at hj <;> try split at hj
  all_goals try contradiction
  all_goals cases hj
  case add hl =>
    cases hv
    simp only [Means, Factor.real, hg, hu, he, hd, Option.bind_some, realBinary, Option.some.injEq]
    refine ⟨_, _, rfl, rfl, ?_, fun hh z => by simp only [fixed hh z],
      ⟨h.cont.add j.cont, by simp [h.zero, j.zero],
        fun z hz => ((h.deriv z hz).add (j.deriv z hz)).congr_deriv (by ring)⟩, ?_⟩
    · funext z
      rw [hl]
      cases b.lifted <;> simp [mul_add]
    rw [hl] at hta ⊢
    cases hB : b.lifted <;> simp only [hB, Moves, binarySlope] at hta htb ⊢ <;>
      intro z <;> linear_combination hta z + htb z
  case sub hl =>
    cases hv
    simp only [Means, Factor.real, hg, hu, he, hd, Option.bind_some, realBinary, Option.some.injEq]
    refine ⟨_, _, rfl, rfl, ?_, fun hh z => by simp only [fixed hh z],
      ⟨h.cont.sub j.cont, by simp [h.zero, j.zero],
        fun z hz => ((h.deriv z hz).sub (j.deriv z hz)).congr_deriv (by ring)⟩, ?_⟩
    · funext z
      rw [hl]
      cases b.lifted <;> simp [mul_sub]
    rw [hl] at hta ⊢
    cases hB : b.lifted <;> simp only [hB, Moves, binarySlope] at hta htb ⊢ <;>
      intro z <;> linear_combination hta z - htb z
  case mul hne =>
    cases hv
    simp only [Means, Factor.real, hg, hu, he, hd, Option.bind_some, realBinary, Option.some.injEq]
    refine ⟨_, _, rfl, rfl, ?_, fun hh z => by simp only [fixed hh z],
      ⟨h.cont.mul j.cont, by simp [h.zero, j.zero],
        fun z hz => ((h.deriv z hz).mul (j.deriv z hz)).congr_deriv (by ring)⟩, ?_⟩ <;>
      cases hA : a.lifted <;> cases hB : b.lifted <;> simp only [hA, hB] at hne hta htb ⊢ <;>
      try contradiction
    all_goals try (funext z; simp [mul_assoc, mul_left_comm])
    all_goals simp only [Moves, lift_true, lift_false, binarySlope, Bool.or_false, Bool.false_or,
      Bool.or_self] at hta htb ⊢
    all_goals intro z
    all_goals linear_combination u z * hta z + g z * htb z
  case div hn =>
    simp only [Bool.not_eq_true] at hn
    rw [show Jet.lift b.lifted u = u by funext z; simp [hn]] at hv ⊢
    rw [hn] at htb
    simp only [realBinary, inverse] at hv
    split at hv
    next hne =>
      cases hv
      refine ⟨fun z => g z * (u z)⁻¹, fun z => (e z - g z * (u z)⁻¹ * d z) * (u z)⁻¹,
              ?_, ?_, ?_, ?_, ⟨h.cont.mul (j.cont.inv₀ hne), by simp [h.zero,j.zero], ?_⟩, ?_⟩
      · simp [Factor.real, hg, hu, realBinary, inverse, hne]
      · simp [Factor.real, hg, hu, he, hd, realBinary, inverse, hne]
      · funext z
        cases a.lifted <;> simp [mul_assoc]
      · intro hh z
        simp only [fixed hh z]
      · intro z hz
        exact ((h.deriv z hz).mul ((j.deriv z hz).inv (hne z))).congr_deriv
          (by
            simp only [Pi.inv_apply]
            field_simp [hne z]
            ring)
      simp only [Moves] at htb
      cases hA : a.lifted <;> simp only [hA, Moves, lift_true, lift_false, binarySlope] at hta ⊢ <;>
        intro z <;> linear_combination (u z)⁻¹ * hta z - g z * (u z)⁻¹ * (u z)⁻¹ * htb z
    contradiction

lemma sign_mul_self (r : ℝ) : Real.sign r * r = |r| := by
  rcases lt_trichotomy r 0 with h|h|h
  · simp [Real.sign_of_neg h, abs_of_neg h]
  · simp [h]
  · simp [Real.sign_of_pos h, abs_of_pos h]

lemma unary_sound {op : Unary} (ha : a.Means f (f i) tx) (hv : realUnary op (f i) = some (f k))
    (hj : unary op a k = some t) :
    op ≠ .selfMul ∧ ∃ m, (pullFactor true op i k).bind (·.real f) = some m ∧
      t.Means f (f k) (fun z => m z * tx z) := by
  cases op <;> try contradiction
  all_goals refine ⟨by simp, ?_⟩
  case rect b =>
    cases b
    · contradiction
    simp only [unary] at hj
    split at hj
    next h =>
      cases hj
      obtain ⟨hl,hc⟩ := Bool.and_eq_true_iff.mp h
      obtain ⟨g,e,_,_,hx,hg,he,ht⟩ := ha
      rw [hl] at hx ht
      have hf : f k = fun z => |z * g 0| := by
        rw [← Option.some.inj hv]
        funext z
        simp [rect, hx, hg hc z]
      refine ⟨Real.sign ∘ f i, by simp [pullFactor, Factor.real, realUnary], f k,f k,rfl,rfl,rfl,by simp,?_,
        fun z => ?_⟩
      · rw [hf]
        exact Euler.abs _
      simp only [Function.comp_apply, hx, lift_true, ht z, he.flat (hg hc) z, hg hc z, add_zero, hf]
      rw [← sign_mul_self]
      ring
    contradiction
  case inv =>
    have hk : f k = fun z => (f i z)⁻¹ := by
      simp only [realUnary, inverse] at hv
      split at hv
      · exact (Option.some.inj hv).symm
      contradiction
    have hinv : inverse (f i) = some (f k) := hv
    have H := binary_sound (op:=.div) (w:=f k) (const_means 1) ha
      (by simp only [realBinary, hinv, Option.map_some, Rat.cast_one, one_mul]) hj
    refine ⟨fun z => -(f k z ^ 2), by simp [pullFactor, localSlope, Factor.real, realUnary],
      H.congr fun z => ?_⟩
    simp only [binarySlope, hk, Pi.zero_apply]
    ring
  case natPow n =>
    match n with
    | 1 =>
      cases hj
      refine ⟨fun _ => 1, by simp [pullFactor, localSlope, Factor.real, realUnary, realBinary], ?_⟩
      simp only [← Option.some.inj hv, pow_one, one_mul]
      simpa using ha
    | 0 | _+2 => contradiction
  case neg =>
    cases hj
    obtain ⟨g,e,hg,he,hx,hc,h,ht⟩ := ha
    refine ⟨fun _ => -1, by simp [pullFactor, localSlope, Factor.real], fun z => -g z, fun z => -e z,
      by simp [Factor.real,hg,realUnary], by simp [Factor.real,he,realUnary], ?_,
      fun h z => congrArg Neg.neg (hc h z), ⟨h.cont.neg, by simp [h.zero],
      fun z hz => (h.deriv z hz).neg.congr_deriv (by rw [neg_div])⟩, ?_⟩
    · rw [← Option.some.inj hv, hx]
      funext z
      cases a.lifted <;> simp
    cases hl : a.lifted <;> simp only [hl, Moves] at ht ⊢ <;> intro z <;> linear_combination -ht z

/-- Slot velocities of the program, as functions of the input. -/
def velocities (v : List Code) (l : Nat → Bool) (f : Nat → Fn) (i : Nat) : Fn :=
  fun z => tangent v l f z i

def Valid (s : State) (f : Nat → Fn) (T : Nat → Fn) :=
  ∀ i a, s.jets[i]? = some a → Means a f (f i) (T i)

lemma read_sound {c : Code} {s : State} {v : List Code} (hs : Valid s f (velocities v l f))
    (hf : Runs reals f v.toArray) (hl : Runs activity l v.toArray)
    (hk : v[s.jets.size]? = some c) (h : read s c = some a) :
    a.Means f (f s.jets.size) (velocities v l f s.jets.size) := by
  obtain ⟨hlt, -⟩ := List.getElem?_eq_some_iff.mp hk
  have hc := hf.read (i := s.jets.size) (c := c) (by simpa using hk)
  have hca := hl.read (i := s.jets.size) (c := c) (by simpa using hk)
  have H : ∃ t, a.Means f (f s.jets.size) t ∧
      (l s.jets.size → ∀ z, tangent v l f z s.jets.size = t z) := by
    cases c <;> simp only [read,Option.some.injEq,Option.bind_eq_some_iff] at h <;>
      simp only [Reads,reals] at hc
    · subst a
      refine ⟨fun _ => 1, ⟨fun _ => 1, fun _ => 0, by simp [constant,Factor.real],
        by simp [constant,Factor.real], ?_, fun _ _ => rfl, ⟨continuous_const, rfl, fun z _ => ?_⟩,
        fun z => by simp⟩, fun hl z => ?_⟩
      · funext z
        simp [← hc]
      · simpa using hasDerivAt_const z (1:ℝ)
      rw [tangent]
      simp [hl, hk, Code.pullback]
    · subst a
      rw [← hc]
      refine ⟨0, const_means _, fun hl z => ?_⟩
      rw [tangent]
      simp [hl, hk, Code.pullback]
    · rename_i op i
      obtain ⟨b,hb,hj⟩ := h
      obtain ⟨hsm,m,hm,H⟩ := unary_sound (hs _ _ hb) hc.2 hj
      refine ⟨_, H, fun hl z => ?_⟩
      rw [tangent]
      have hp : (Code.unary op i).pullback = .unary op i := by
        cases op <;> first | rfl | exact (hsm rfl).elim
      simp only [hl, hk, Option.map_some, hp, ite_true, hm, Option.getD_some, dite_eq_left hc.1]
      rfl
    · obtain ⟨b,hb,d,hd,hj⟩ := h
      refine ⟨_, binary_sound (hs _ _ hb) (hs _ _ hd) hc.2.2 hj, fun hl z => ?_⟩
      rw [tangent]
      simp only [hl, hk, Option.map_some, Code.pullback, ite_true, dite_eq_left hc.1,
        dite_eq_left hc.2.1]
      rfl
  obtain ⟨t,ht,he⟩ := H
  cases hlk : l s.jets.size
  · have h0 : velocities v l f s.jets.size = 0 := by
      funext z
      simp only [velocities]
      rw [tangent]
      simp [hlk]
    rw [h0]
    exact ht.still (inactive hca hc hlk (fun i hi hli => still hl hf i (by omega) hli))
  exact ht.congr fun z => (he hlk z).symm

lemma push_sound {s : State} {T : Nat → Fn} (h : Runs reals f (push s a).program) :
    Runs reals f s.program ∧
      (Valid s f T → a.Means f (f s.jets.size) (T s.jets.size) → Valid (push s a) f T) := by
  obtain ⟨hp,he⟩ := a.e.sound (p := (a.g.emit s.program).1) h
  obtain ⟨hs,hg⟩ := a.g.sound hp
  refine ⟨hs, fun hv ha i b hb => ?_⟩
  simp only [push, Array.getElem?_push] at hb
  split at hb
  next hi =>
    subst i
    cases hb
    simpa only [Means, Factor.real, hg, he] using ha
  exact hv _ _ hb

lemma fold_sound {s u : State} {cs v : List Code}
    (hp : ∀ j c, cs[j]? = some c → v[s.jets.size+j]? = some c)
    (h : cs.foldlM advance s = some u) (hu : Runs reals f u.program) :
    Runs reals f s.program ∧ u.jets.size = s.jets.size + cs.length ∧
    (Runs reals f v.toArray → Runs activity l v.toArray →
      Valid s f (velocities v l f) → Valid u f (velocities v l f)) := by
  induction cs generalizing s with
  | nil =>
    simp at h
    subst u
    exact ⟨hu, by simp, fun _ _ h => h⟩
  | cons c cs ih =>
    simp only [List.foldlM_cons, advance, bind, Option.bind_eq_some_iff, Option.map_eq_some_iff] at h
    obtain ⟨_,⟨a,ha,rfl⟩,ht⟩ := h
    obtain ⟨ht',he,H⟩ := ih (s := push s a) (fun j d hj => by
      simpa [push, Nat.add_assoc, Nat.add_comm 1] using hp (j+1) d hj) ht
    obtain ⟨hs,hm⟩ := push_sound ht'
    refine ⟨hs, by simpa [push, Nat.add_assoc, Nat.add_comm 1] using he, fun hr hl hv => ?_⟩
    exact H hr hl (hm hv (read_sound hv hr hl (by simpa using hp 0 c rfl) ha))

theorem slope_sound {v d : List Code} (hn : 0 < v.length)
    (hl : (table activity v).all Option.isSome) (h : slope v = some d)
    (hd : (table calculus d).all Option.isSome) :
    ∃ f l y, Runs reals f v.toArray ∧ Runs activity l v.toArray ∧
      eval reals v = some (f (v.length-1)) ∧ eval reals d = some y ∧
      ∀ z, y z = tangent v l f z (v.length-1) ∧ HasDerivAt (f (v.length-1)) (y z) z := by
  simp only [slope, bind, Option.bind_eq_some_iff, pure, Option.some.injEq] at h
  obtain ⟨s,hs,a,ha,_,hlift,rfl⟩ := h
  have lift : a.lifted := by
    unfold guard at hlift
    split at hlift
    · assumption
    contradiction
  obtain ⟨f,hf⟩ := runs_real hd
  rw [Array.toArray_toList] at hf
  obtain ⟨hp,hm⟩ := (Factor.two .add a.g a.e).sound hf
  obtain ⟨hr,he,H⟩ := fold_sound (v:=v) (l:=_) (fun j c hj => by simpa using hj) hs hp
  simp only [Array.size_empty,Nat.zero_add] at he
  rw [Array.back?_eq_getElem?,he] at ha
  have hact := runs_of_all hl
  obtain ⟨g,e,hg,hd,hv,_,h,ht⟩ := H hr hact (by simp [Valid]) _ _ ha
  simp only [Factor.real,hg,hd,Option.bind_some,realBinary,Option.some.injEq] at hm
  have hy := hf.last (by simp [Factor.emit])
  simp only [Factor.emit, Array.size_push,Nat.add_sub_cancel] at hy hm
  rw [← hm] at hy
  rw [lift] at hv ht
  refine ⟨f, _, _, hr, hact, by simpa using hr.last (by simpa), hy, fun z => ⟨(ht z).symm, ?_⟩⟩
  rw [hv]
  simpa [Jet.lift] using h.slope z

end Jet

/-- All-input forward/reverse agreement, and ordinary differentiation off transverse ties. -/
def Selected (v d : List Code) : Prop :=
  ∃ f l y, Runs reals f v.toArray ∧ Runs activity l v.toArray ∧
    eval reals v = some (f (v.length-1)) ∧ eval reals d = some y ∧
    {z | ¬Regular false v f z}.Countable ∧
    ∀ z, y z = tangent v l f z (v.length-1) ∧
      (Regular false v f z → HasDerivAt (f (v.length-1)) (y z) z)

theorem derivative_sound {v d : List Code} (hn : 0 < v.length)
    (hl : (table activity v).all Option.isSome) (he : derivative v = some d)
    (hd : (table calculus d).all Option.isSome) :
    Selected v d := by
  cases h : reverseSlope v false with
  | none =>
    simp [derivative, h] at he
    obtain ⟨f,l,y,hf,hl',hx,hy,H⟩ := Jet.slope_sound hn hl he hd
    exact ⟨f,l,y,hf,hl',hx,hy,regular_countable v f, fun z => ⟨(H z).1, fun _ => (H z).2⟩⟩
  | some p =>
    simp [derivative, h] at he
    subst p
    obtain ⟨f,l,y,hf,hl',hx,hy,H⟩ := reverseSlope_sound hn hl h hd
    exact ⟨f,l,y,hf,hl',hx,hy,regular_countable v f, H⟩

end
end TensorEngine.Core.Chart
