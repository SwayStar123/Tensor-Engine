import TensorEngine.Proofs.Core.ChartDiff

/-! A factored jet differentiates the whole scalar, even at a removable kink. -/
namespace TensorEngine.Core.Chart
noncomputable section
namespace Jet
open Topology

variable {f : Nat → Fn} {a b t : Jet} {x y w : Fn} {k : Nat}

def lift (b : Bool) (g : Fn) : Fn := if b then fun z => z * g z else g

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

def Means (a : Jet) (f : Nat → Fn) (v : Fn) :=
  ∃ g e, a.g.real f = some g ∧ a.e.real f = some e ∧ v = lift a.lifted g ∧
    (a.fixed → ∀ z, g z = g 0) ∧ Euler g e

lemma const_means (q : Rat) : (constant q).Means f (fun _ => q) := by
  exact ⟨_,_,rfl,rfl,rfl,fun _ _ => rfl,continuous_const,by simp,
    fun z _ => by simpa using hasDerivAt_const z (q : ℝ)⟩

lemma binary_sound {op : Binary} (ha : a.Means f x) (hb : b.Means f y)
    (hv : realBinary op x y = some w) (hj : binary op a b = some t) : t.Means f w := by
  obtain ⟨g,e,hg,he,rfl,hc,h⟩ := ha
  obtain ⟨u,d,hu,hd,rfl,hb,j⟩ := hb
  cases op <;> simp only [binary] at hj <;> split at hj <;> try contradiction
  all_goals cases hj
  case div.isFalse hn =>
    simp only [Bool.not_eq_true] at hn
    rw [show Jet.lift b.lifted u = u by simp [Jet.lift, hn]] at hv
    simp only [realBinary, inverse] at hv
    split at hv
    next hne =>
      cases hv
      refine ⟨fun z => g z * (u z)⁻¹, fun z => (e z - g z * (u z)⁻¹ * d z) * (u z)⁻¹,
              ?_, ?_, ?_, ?_, h.cont.mul (j.cont.inv₀ hne), by simp [h.zero,j.zero], ?_⟩
      · simp [Factor.real, hg, hu, realBinary, inverse, hne]
      · simp [Factor.real, hg, hu, he, hd, realBinary, inverse, hne]
      · cases a.lifted <;> simp [lift, mul_assoc]
      · intro hh z
        obtain ⟨ha,hb'⟩ := Bool.and_eq_true_iff.mp hh
        simp only [hc ha z, hb hb' z]
      intro z hz
      exact ((h.deriv z hz).mul ((j.deriv z hz).inv (hne z))).congr_deriv
        (by
          simp only [Pi.inv_apply]
          field_simp [hne z]
          ring)
    contradiction
  all_goals
    cases hv
    simp only [Means, Factor.real, hg, hu, he, hd, Option.bind_some, realBinary,
      Option.some.injEq, Bool.and_eq_true]
    refine ⟨_, _, rfl, rfl, ?_, ?_, ?_, by simp [h.zero, j.zero], fun z hz => ?_⟩
  all_goals try
    rintro ⟨ha,hb'⟩ z
    rw [hc ha z,hb hb' z]
  all_goals try solve
    | exact h.cont.add j.cont
    | exact h.cont.sub j.cont
    | exact h.cont.mul j.cont
  · rename_i heq
    rw [heq]
    cases b.lifted <;> simp [lift, mul_add]
  · exact ((h.deriv z hz).add (j.deriv z hz)).congr_deriv (by ring)
  · rename_i heq
    rw [heq]
    cases b.lifted <;> simp [lift, mul_sub]
  · exact ((h.deriv z hz).sub (j.deriv z hz)).congr_deriv (by ring)
  · rename_i hne
    cases ha : a.lifted <;> cases hb : b.lifted <;> simp [ha, hb, lift, mul_assoc, mul_left_comm] at hne ⊢
  · exact ((h.deriv z hz).mul (j.deriv z hz)).congr_deriv (by ring)

lemma unary_sound {op : Unary} (ha : a.Means f x) (hv : realUnary op x = some (f k))
    (hj : unary op a k = some t) : t.Means f (f k) := by
  cases op <;> try contradiction
  case rect b =>
    cases b
    · contradiction
    simp only [unary] at hj
    split at hj
    next h =>
      cases hj
      obtain ⟨hl,hc⟩ := Bool.and_eq_true_iff.mp h
      obtain ⟨g,e,_,_,rfl,hg,_⟩ := ha
      have he : f k = fun z => |z * g 0| := by
        rw [← Option.some.inj hv]
        funext z
        simp [rect, lift, hl, hg hc z]
      refine ⟨f k,f k,rfl,rfl,rfl,by simp,?_⟩
      rw [he]
      exact Euler.abs _
    contradiction
  case inv =>
    refine binary_sound (op:=.div) (const_means 1) ha ?_ hj
    simp only [realUnary] at hv
    simp only [realBinary, Rat.cast_one, hv, Option.map_some, one_mul]
  case natPow n =>
    match n with
    | 1 =>
      cases hj
      simpa [← Option.some.inj hv] using ha
    | 0 | _+2 => contradiction
  case neg =>
    cases hj
    obtain ⟨g,e,hg,he,rfl,hc,h⟩ := ha
    rw [← Option.some.inj hv]
    exact ⟨fun z => -g z, fun z => -e z, by simp [Factor.real,hg,realUnary],
      by simp [Factor.real,he,realUnary], by cases a.lifted <;> simp [lift],
      fun h z => congrArg Neg.neg (hc h z), h.cont.neg, by simp [h.zero],
      fun z hz => (h.deriv z hz).neg.congr_deriv (by rw [neg_div])⟩

def Valid (s : State) (f : Nat → Fn) :=
  ∀ i a, s.jets[i]? = some a → Means a f (f i)

lemma read_sound {c : Code} {s : State} (hs : Valid s f)
    (hc : Reads reals f s.jets.size c) (h : read s c = some a) : Means a f (f s.jets.size) := by
  cases c <;> simp only [read,Option.some.injEq,Option.bind_eq_some_iff] at h <;>
    simp only [Reads,reals] at hc
  · subst a
    refine ⟨fun _ => 1, fun _ => 0, by simp [constant,Factor.real], by simp [constant,Factor.real],
      ?_, fun _ _ => rfl, continuous_const, rfl, fun z _ => ?_⟩
    · simp [← hc,lift]
      rfl
    simpa using hasDerivAt_const z (1:ℝ)
  · subst a
    rw [← hc]
    exact const_means _
  · obtain ⟨b,hb,hj⟩ := h
    exact unary_sound (hs _ _ hb) hc.2 hj
  · obtain ⟨b,hb,d,hd,hj⟩ := h
    exact binary_sound (hs _ _ hb) (hs _ _ hd) hc.2.2 hj

lemma push_sound {s : State} (h : Runs reals f (push s a).program) :
    Runs reals f s.program ∧ (Valid s f → a.Means f (f s.jets.size) → Valid (push s a) f) := by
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
    (Runs reals f v.toArray → Valid s f → Valid u f) := by
  induction cs generalizing s with
  | nil =>
    simp at h
    subst u
    exact ⟨hu, by simp, fun _ h => h⟩
  | cons c cs ih =>
    simp only [List.foldlM_cons, advance, bind, Option.bind_eq_some_iff, Option.map_eq_some_iff] at h
    obtain ⟨_,⟨a,ha,rfl⟩,ht⟩ := h
    obtain ⟨ht',he,H⟩ := ih (s := push s a) (fun j d hj => by
      simpa [push, Nat.add_assoc, Nat.add_comm 1] using hp (j+1) d hj) ht
    obtain ⟨hs,hm⟩ := push_sound ht'
    refine ⟨hs, by simpa [push, Nat.add_assoc, Nat.add_comm 1] using he, fun hr hv => ?_⟩
    have hc := hr.read (i := s.jets.size) (c := c) (by simpa using hp 0 c rfl)
    exact H hr (hm hv (read_sound hv hc ha))

theorem slope_sound {v d : List Code} (hn : 0 < v.length) (h : slope v = some d)
    (hd : (table calculus d).all Option.isSome) :
    ∃ x y, eval reals v = some x ∧ eval reals d = some y ∧ ∀ z, HasDerivAt x (y z) z := by
  simp only [slope, bind, Option.bind_eq_some_iff, pure, Option.some.injEq] at h
  obtain ⟨s,hs,a,ha,_,hl,rfl⟩ := h
  have lift : a.lifted := by
    unfold guard at hl
    split at hl
    · assumption
    contradiction
  obtain ⟨f,hf⟩ := runs_real hd
  rw [Array.toArray_toList] at hf
  obtain ⟨hp,hm⟩ := (Factor.two .add a.g a.e).sound hf
  obtain ⟨hr,he,H⟩ := fold_sound (v:=v) (fun j c hj => by simpa using hj) hs hp
  simp only [Array.size_empty,Nat.zero_add] at he
  rw [Array.back?_eq_getElem?,he] at ha
  obtain ⟨g,e,hg,hd,hv,_,h⟩ := H hr (by simp [Valid]) _ _ ha
  simp only [Factor.real,hg,hd,Option.bind_some,realBinary,Option.some.injEq] at hm
  have hy := hf.last (by simp [Factor.emit])
  simp only [Factor.emit, Array.size_push,Nat.add_sub_cancel] at hy hm
  rw [← hm] at hy
  refine ⟨f (v.length - 1),_,by simpa using hr.last (by simpa),hy,?_⟩
  rw [hv]
  simpa [Jet.lift,lift] using h.slope

end Jet

theorem derivative_sound {v d : List Code} (hn : 0 < v.length)
    (hl : (table activity v).all Option.isSome) (he : derivative v = some d)
    (hd : (table calculus d).all Option.isSome) :
    ∃ x y, eval reals v = some x ∧ eval reals d = some y ∧ ∀ z, HasDerivAt x (y z) z := by
  cases h : reverseSlope v false with
  | none =>
    simp [derivative, h] at he
    exact Jet.slope_sound hn he hd
  | some p =>
    simp [derivative, h] at he
    subst p
    obtain ⟨_,x,y,_,hx,hy,hz⟩ := reverseSlope_sound hn hl h hd
    exact ⟨x,y,hx,hy,fun z => hz z (by simp)⟩

end
end TensorEngine.Core.Chart
