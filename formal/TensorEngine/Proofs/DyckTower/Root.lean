import TensorEngine.Proofs.DyckTower.Interior

open MeasureTheory ProbabilityTheory Finset Filter
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim.Tower

open Programs Programs.Measurable
open Real VardimReal VardimReal.Forward VardimRate
open GenX

variable {m : ℕ}

def standardize (b : Bool) (x : Row m) : Row m :=
  if b then (projStd (ones m)).mulVec x else x

lemma standardLaw (m : ℕ) (b : Bool) : MeasurePreserving (standardize (m := m) b) (stdPi m) (noise b m) := by
  cases b
  · exact MeasurePreserving.id _
  have hs : (ones m).transpose = ones m := by
    ext
    rfl
  have hp : ones m * ones m = ones m := by
    ext i j
    have h : (m:ℝ) ≠ 0 := Nat.cast_ne_zero.mpr i.pos.ne'
    simp [ones, Matrix.mul_apply]
    field_simp
  have he : standardize (m := m) true =
      WithLp.ofLp ∘ (Matrix.toEuclideanCLM (𝕜 := ℝ) (projStd (ones m))) ∘ WithLp.toLp 2 := by
    funext x
    simp [standardize]
  rw [he]
  refine ⟨by fun_prop, ?_⟩
  rw [← Measure.map_map (WithLp.measurable_ofLp _ _) (by fun_prop),
    ← Measure.map_map (by fun_prop) (WithLp.measurable_toLp _ _), stdPi, map_pi_eq_stdGaussian,
    map_stdGaussian_projStd hs hp]
  rfl

lemma unitIp (hm : 0 < m) : ip (1 : Row m) 1 = 1 := by
  simp [ip, hm.ne']

private lemma restore (hm : 2 ≤ m) (x : Row m) (i : Fin m) :
    √(1 - (m:ℝ)⁻¹) * standardize true x i = perp 1 x i := by
  have h : (m:ℝ)⁻¹ < 1 := inv_lt_one_of_one_lt₀ (by exact_mod_cast (show 1 < m from hm))
  rw [standardize, ite_eq_left rfl, projStd, ← Matrix.mulVec_mulVec, Matrix.mulVec_diagonal, projScale,
    Matrix.sub_mulVec, Matrix.one_mulVec, perp, unitIp i.pos]
  change √(1 - (m:ℝ)⁻¹) * ((√(1 - (m:ℝ)⁻¹))⁻¹ * _) = _
  rw [mul_inv_cancel_left₀ (sqrt_pos.mpr (sub_pos.mpr h)).ne']
  simp [Matrix.mulVec, dotProduct, ones, ip, ← mul_sum, div_eq_inv_mul]

/-- Seed array for a clean suffix, starting with the output at i. -/
def suffix {C : Type} [Fintype C] {K : ℕ} (f : ℕ → C) (o : C) (n : PosProfile C)
    (E : Fin (Width n) → Row K) :
    (l : List ℕ) → (b : Bool) → ℕ → (pathDraw (n.1 o) (l.map (fun j => n.1 (f j))) b).Ω
  | [], _, i => takeCol n E o i
  | j :: l, b, i => (standardize b (takeCol n E (f j) i), suffix f o n E l false j)

namespace Witness

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M k r : ℕ} {U : Usage C M}
variable (W : Witness U k r) (n : PosProfile C) (Z : W.Array n)

abbrev last := W.path.getLastD 0
abbrev out := U.skeleton.outputClass W.last
def collect : (W.trial n).Ω :=
  (pack n Z W.tree.derive W.source, suffix U.skeleton.inputClass W.out n Z W.path true k)

def dHat :=
  let z := W.block.run n W.source (pack n Z W.tree.derive W.source)
  ratioN (n.1 W.source) (n.1 (U.skeleton.outputClass k)) * ip z.1 z.2

def qHat :=
  let z := W.block.run n W.source (pack n Z W.tree.derive W.source)
  ip z.2 z.2

/-- Lemma 0 at the root on the actual resampling array. -/
lemma rootRows {o : C} (ho : U.skeleton.outputClass k = o) :
    takeCol n (W.rows n Z) o k =
      fun i => W.dHat n Z + √(W.qHat n Z) * perp 1 (takeCol n Z o k) i := by
  have hri : U.skeleton.inputClass r = o := by
    obtain ⟨hm,htr⟩ := (cls_eq_opp_iff ..).mp W.tree.root.2
    cases h₁ : U.skeleton.tr r <;> cases h₂ : U.skeleton.tr k <;> simp_all [inputClass_eq,outputClass_eq]
  have hk : k ∈ W.route := by simp [route,Refocusing.chain]
  have hr : r ∈ W.route := by
    obtain ⟨s,h⟩ := W.routeHead
    simp [h]
  have hu : W.feed n Z r = pad (Width n) (1 : Row (n.1 o)) :=
    W.feedEq n Z hr hri _ fun _ => by simp [input,hr]
  have hy := W.interior n Z W.tree.derive (W.opening n Z W.tree.root hk hr)
    (List.infix_refl _) W.source rfl
  have hc : colOf (W.rows n Z) k =
      (ip (colOf Z r) (W.feed n Z k) / rms (W.feed n Z r)) • W.feed n Z r +
      rms (W.feed n Z k) • perp (W.feed n Z r) (colOf Z k) :=
    Tower.returnColumn W.simple Z (W.before hk) W.tree.root.1 W.tree.root.2
  let y := (W.block.run n W.source (pack n Z W.tree.derive W.source)).2
  have he := unpad (n.2 o) (le_outerWidth n.1 o) (n.2 W.source) (le_outerWidth n.1 W.source)
    1 y (colOf Z r) (colOf Z k) (a := 1) zero_le_one
  simp only [one_smul] at he
  rw [takeCol, hc, hy, hu, he]
  unfold dHat qHat
  simp only [block, packFirst, ho, Forest.close, unitIp (n.2 o), one_mul]
  funext i
  simp [y,block,takeCol]

lemma actualMean :
    (∑ i, takeCol n (W.rows n Z) (U.skeleton.outputClass k) k i) /
      (n.1 (U.skeleton.outputClass k) : ℝ) = W.dHat n Z := by
  let o := U.skeleton.outputClass k
  have h := perp_zero (1 : Row (n.1 o)) (takeCol n Z o k)
  simp only [ip, Pi.one_apply, mul_one, div_eq_zero_iff, Nat.cast_eq_zero, (n.2 o).ne', or_false] at h
  rw [W.rootRows n Z rfl, sum_add_distrib, ← mul_sum, h, mul_zero, add_zero, sum_const,
    card_univ, Fintype.card_fin,nsmul_eq_mul, mul_div_cancel_left₀ _ (Nat.cast_ne_zero.mpr (n.2 _).ne')]

lemma standardized {o : C} (ho : U.skeleton.outputClass k = o) (hm : 2 ≤ n.1 o) :
    takeCol n (W.rows n Z) o k = fun i => W.dHat n Z +
      (√(W.qHat n Z) * √(1 - (n.1 (U.skeleton.outputClass k):ℝ)⁻¹)) * standardize true (takeCol n Z o k) i := by
  rw [W.rootRows n Z ho,ho]
  funext i
  rw [mul_assoc, restore hm]

end Witness

end TensorEngine.BorelFeedback.VarDim.Tower
