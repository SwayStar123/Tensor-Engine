/- A decided stream whose second write depends on the first sign through the carry.
   One scalar coordinate, x₀ = 2, bₗ = xₗ εₗ / 2 and xₗ₊₁ = xₗ + bₗ. -/
import TensorEngine.Proofs.Core.DepthFlips

noncomputable section

namespace TensorEngine.Core.DepthTie.Witness

open Dependence MeasureTheory

def product : Kernel where
  t := ⟨⟨#[{sort := .feature, base := 1, scale := 0, extent := .unknown}],
    #[.input 0 [0], .leaf [0], .co [0] "mul" [0, 1]], 2, []⟩, #[.none, .param, .none]⟩
  xs := [[("d", 0)]]
  y := [("d", 0)]
  param := true
  pz := false
  ext := fun _ => 1
  coord := fun _ _ => 0
  inside := fun _ _ _ => Nat.zero_lt_one
  buffer := 0
  noise := 0
  other := 0
  locality := fun _ _ _ _ _ _ _ => rfl
  scale := 1 / 2

def head : Node :=
  { ins := [], out := "x", param := none, draw := false, zero := false, psum := false, stream := some "x" }

def mul : Node :=
  { head with
    ins := ["x"], out := "b", param := some "w", draw := true, stream := none,
    odd := [some 0, none], carry := product.info.carry, joint := product.info.joint }

def add : Node := { head with ins := ["x", "b"], out := "y" }

def ns := [head, mul, add]
def c : Carry := ⟨"x", "y", ["w"], ["b", "y"], "depth:1"⟩

private theorem external : ¬LocalPath ns [c] c "x" := by
  intro h
  generalize he : ("x" : String) = x at h
  cases h with
  | own _ hs _ _ | read _ hs _ _ => exact hs c List.mem_cons_self he

def block : Block ns [c] 2 add c where
  pre := [1]
  post := []
  k := 0
  node := rfl
  stream := rfl
  link := rfl
  order := rfl
  ready := by
    intro t ht
    simp [add, head] at ht
    rcases ht with rfl | rfl
    · exact .external external
    · refine .op (a := []) (b := []) (i := 1) (n := mul) rfl ?_ (by simp) ?_
      · intro m hm he
        simp [ns] at hm
        rcases hm with rfl | rfl | rfl <;> first | rfl | contradiction
      · intro u hu
        obtain rfl : u = "x" := List.mem_singleton.mp hu
        exact .external external

def op : Nat → Nat → Op
  | 1, _ => product.apply
  | _, _ => fun _ xs => xs.getD 0 0 + xs.getD 1 0

private theorem bound : Bound ns op := by
  intro i n hn active l
  match i with
  | 0 | 2 =>
    simp [ns] at hn
    subst n
    simp [head, add] at active
  | 1 =>
    have : n = mul := (Option.some.inj hn).symm
    subst n
    exact ⟨product, rfl, rfl, rfl⟩
  | _ + 3 => simp [ns] at hn

abbrev Signs (L : Nat) := Fin L → Bool

def law (L : Nat) : Measure (Signs L) :=
  (Measure.count (Set.univ : Set (Signs L)))⁻¹ • Measure.count

def sample {L : Nat} (ω : Signs L) : Sample :=
  { θ := fun p m _ => if p = "w" then
      if h : m < L then (if ω ⟨m, h⟩ then 1 else -1) else 0 else 0
    f := op, initial := fun _ _ => 2 }

private theorem fresh (L : Nat) : Fresh ns c (law L) sample L := by
  intro l
  let flip : Signs L → Signs L := fun ω => Function.update ω l (!ω l)
  have inv : Function.Involutive flip := fun ω => by
    ext i
    by_cases h : i = l <;> simp [flip, Function.update, h]
  let e : Signs L ≃ᵐ Signs L := ⟨inv.toPerm, measurable_of_countable _, measurable_of_countable _⟩
  refine ⟨fun _ => flip, fun _ _ _ => rfl, fun p hp _ => ?_⟩
  obtain rfl : p = "w" := List.mem_singleton.mp hp
  refine ⟨⟨e.measurable, ?_⟩, inv, fun ω => ?_⟩
  · have eq : Measure.map e Measure.count = Measure.count := by
      exact Measure.ext fun s _ => by
        rw [e.map_apply, ← e.image_symm, Measure.count_injective_image e.symm.injective]
    rw [show flip = e from rfl, law, Measure.map_smul _ e.measurable.aemeasurable, eq]
  · suffices (sample (flip ω)).θ = twist (sample ω).θ l ["w"] by
      exact congrArg (fun θ => Sample.mk θ op (fun _ _ => 2)) this
    funext q m a
    by_cases hq : q = "w"
    · by_cases hm : m = l.val
      · cases hw : ω l <;> simp [twist, sample, flip, hm, hq, hw]
      · simp [twist, sample, flip, Function.update, hq, hm, Fin.ext_iff]
    · simp [twist, sample, hq]

set_option maxRecDepth 4096 in
private theorem accepted : (decide ns [c])[2]? = some true := by decide

/-- All depths, with opposite nonzero first writes and distinct second writes for equal second signs. -/
theorem graph_flips :
    (decide ns [c])[2]? = some true ∧
    Bound ns op ∧ (∀ L, IsProbabilityMeasure (law L) ∧ Fresh ns c (law L) sample L ∧
      ∀ l : Fin L, Flips (law L) (fun m ω => branch block [0] (sample ω) m) l) ∧
    ∃ ω ω' : Signs 2, ω 1 = ω' 1 ∧ branch block [0] (sample ω) 0 = 1 ∧
      branch block [0] (sample ω') 0 = -1 ∧ branch block [0] (sample ω) 1 = 3 / 2 ∧
      branch block [0] (sample ω') 1 = 1 / 2 := by
  refine ⟨accepted, bound, fun L => ⟨⟨?_⟩, fresh L, decide_flips block accepted (fun _ => bound) (fresh L) [0]⟩,
    fun _ => true, fun i => i == 1, rfl, ?_, ?_, ?_, ?_⟩
  · rw [law, Measure.smul_apply, smul_eq_mul]
    exact ENNReal.inv_mul_cancel (Measure.measure_univ_ne_zero.mpr (NeZero.ne _)) (measure_ne_top _ _)
  · change (1 / 2 : ℝ) * (2 * 1) + 0 = 1
    norm_num
  · change (1 / 2 : ℝ) * (2 * -1) + 0 = -1
    norm_num
  · change (1 / 2 : ℝ) * ((2 + 1 / 2 * (2 * 1)) * 1) + 0 = 3 / 2
    norm_num
  · change (1 / 2 : ℝ) * ((2 + 1 / 2 * (2 * -1)) * 1) + 0 = 1 / 2
    norm_num

end TensorEngine.Core.DepthTie.Witness
