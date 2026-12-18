/- Exact coefficients read by affine lineage and by the entrywise cone's cancellation
   order. Compare against *untruncated* formal series (Cauchy product, product/chain
   rules, zero pullback through a stop), given the registered activation Taylor data. -/
import TensorEngine.Core.ScalarSeries
import TensorEngine.Proofs.Core.ScalarMap

namespace TensorEngine.Core.ScalarMap.Series

variable {n : Nat} {x y u v : S}

def Agree (n : Nat) (x y : S) := ∀ i, i < n → x i = y i

theorem Agree.cut (h : Agree n x y) : Agree n (truncate n x) y := by
  intro i hi
  simp [truncate, read, coeffs, hi, h i hi]

theorem Agree.plus (a : Agree n x y) (b : Agree n u v) : Agree n (add x u) (add y v) :=
  fun i hi => by simp [add, a i hi, b i hi]

theorem Agree.times (a : Agree n x y) (b : Agree n u v) : Agree n (mul x u) (mul y v) := by
  intro i hi
  dsimp [mul]
  congr 1
  apply List.map_congr_left
  intro j hj
  simp only [List.mem_range] at hj
  rw [a j (by omega), b (i-j) (by omega)]

theorem Agree.poly (h : Agree n x y) (qs : List ℚ) :
    Agree n (horner (truncate n) x qs) (horner id y qs) := by
  induction qs with
  | nil => exact fun _ _ => rfl
  | cons q qs ih =>
    exact Agree.cut (Agree.plus (fun _ _ => rfl) (h.times ih))

def Related (n : Nat) (a b : Option Jet) : Prop :=
  ∀ x d, a = some (x,d) → ∃ y e, b = some (y,e) ∧ Agree n x y ∧ Agree n d e

theorem seriesInvariant (hn : 0 < n) (xs ys : Array Jet)
    (inputs : ∀ i : Nat, Related n xs[i]? ys[i]?) (qs : List ℚ) (base power : ℚ)
    (unit : Bool) (hp : unit = true → power = 1) :
    Invariant (algebra (truncate n) xs qs (factor base unit))
      (algebra id ys qs (some (base * power))) (Related n) := by
  constructor
  · exact inputs
  · intro q
    simp [algebra, Related, Agree]
  · intro i
    cases hx : xs[i]? with
    | none => simp [algebra, Related, hx]
    | some a =>
      obtain ⟨y,e,hy,h,d⟩ := inputs i a.1 a.2 hx
      by_cases hz : a.1 0 = 0
      · have hz' := (h 0 hn).symm.trans hz
        simp [algebra, Related, hx, hy, hz, hz', guard]
        exact ⟨h.poly _, ((h.poly _).times d).cut⟩
      · simp [algebra, Related, hx, hz, guard]
  · by_cases hb : base = 0
    · simp [algebra, Related, factor, hb, Agree]
    · cases unit <;> simp_all [algebra, Related, factor, Agree]
  · intro a b hab
    cases a with
    | none => simp [algebra, Related]
    | some x =>
      obtain ⟨y,e,hb,h,_⟩ := hab x.1 x.2 rfl
      simp [algebra, Related, hb, Agree] at *
      assumption
  · intro a b c d hab hcd
    cases a <;> cases c <;> try simp [algebra, Related]
    rename_i x u
    obtain ⟨y,e,hb,hx,hd⟩ := hab x.1 x.2 rfl
    obtain ⟨v,f,hd',hu,hf⟩ := hcd u.1 u.2 rfl
    simp [hb, hd']
    exact ⟨(hx.plus hu).cut, (hd.plus hf).cut⟩
  · intro a b c d hab hcd
    cases a <;> cases c <;> try simp [algebra, Related]
    rename_i x u
    obtain ⟨y,e,hb,hx,hd⟩ := hab x.1 x.2 rfl
    obtain ⟨v,f,hd',hu,hf⟩ := hcd u.1 u.2 rfl
    simp [hb, hd']
    exact ⟨(hx.times hu).cut, ((hd.times hu).plus (hx.times hf)).cut⟩
  · simp [algebra, Related]

/-- Every returned coefficient equals the corresponding coefficient in the full
    formal evaluation for *any* continuation of the input prefixes. An order
    returned to the solver is the first nonzero pullback coefficient. -/
theorem compute_sound (ops : List Op) (xs ys : Array Jet)
    (inputs : ∀ i : Nat, Related n xs[i]? ys[i]?) (qs : List ℚ) (base power : ℚ)
    (unit : Bool) (hp : unit = true → power = 1) (r : Reply)
    (ok : compute n ops xs qs base unit = some r) :
    ∃ x d, (runDAG (algebra id ys qs (some (base * power))) ops).back? = some (some (x,d)) ∧
      r.value = coeffs n x ∧ r.pullback = coeffs n d ∧
      ∀ k, r.order = some k → k < n ∧ d k ≠ 0 ∧ ∀ j, j < k → d j = 0 := by
  unfold compute at ok
  cases h : (runDAG (algebra (truncate n) xs qs (factor base unit)) ops).back? with
  | none => simp [h, guard] at ok
  | some a =>
    cases a with
    | none => simp [h, guard] at ok
    | some j =>
      simp [h, guard] at ok
      split_ifs at ok with valid <;> simp at ok
      subst r
      have hn := valid.1
      obtain ⟨v,hv,rel⟩ := (seriesInvariant hn xs ys inputs qs base power unit hp).last ops h
      obtain ⟨x,d,rfl,hx,hd⟩ := rel j.1 j.2 rfl
      refine ⟨x,d,hv,?_,?_,?_⟩
      · exact List.map_congr_left (fun i hi => hx i (List.mem_range.mp hi))
      · exact List.map_congr_left (fun i hi => hd i (List.mem_range.mp hi))
      · intro k hk
        simp at hk
        obtain ⟨nz,lt,zero⟩ := hk
        exact ⟨lt, by rwa [← hd k lt], fun i hi => (hd i (hi.trans lt)).symm.trans (zero i hi)⟩

end TensorEngine.Core.ScalarMap.Series
