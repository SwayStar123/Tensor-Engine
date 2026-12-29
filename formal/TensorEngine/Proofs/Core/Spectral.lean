/- A family accepted by the backward scale check has a fixed spectral gap on
   every growing fan-in ray. The graph supplies the draw law and dimensions. -/
import Mathlib.Analysis.SpecialFunctions.Pow.Asymptotics
import TensorEngine.Core.Spectral
import TensorEngine.Proofs.GaussianBand
import TensorEngine.Proofs.RuleCheck.Exp

open Filter Topology
open TensorEngine.Rules

namespace TensorEngine.Core.Cert.Spectral

noncomputable section

/-- Base constant and scaling power, allowing integer rounding. -/
def GrowsAs (d : ℕ → ℕ) (base : ℕ) (power : ℝ) : Prop :=
  Tendsto (fun n => (d n : ℝ) / (n : ℝ) ^ power) atTop (𝓝 (base : ℝ))

private theorem Fans.gap {f : Fans} (h : f.tall = true)
    (A : Finset String) (r : String → ℝ) (hr : ∀ x, 0 ≤ r x) (hg : 0 < Exp.val A r f.inp) :
    0 < f.cols ∧ Exp.val A r f.out ≤ Exp.val A r f.inp ∧
      (f.rows < f.cols ∨ Exp.val A r f.out < Exp.val A r f.inp) := by
  simp only [tall, Bool.and_eq_true, Bool.or_eq_true, decide_eq_true_eq, Exp.le_true_iff,
    List.all_eq_true] at h
  obtain ⟨⟨⟨-, hc⟩, hle⟩, hs⟩ := h
  refine ⟨hc, Exp.val_mono A r hr hle, hs.imp_right fun hstrict => ?_⟩
  have hex : ∃ x ∈ A, 0 < (f.inp.get x : ℝ) * r x := by
    by_contra! h
    exact (not_le_of_gt hg) (Finset.sum_nonpos h)
  obtain ⟨x, hx, hp⟩ := hex
  have hpos : 0 < f.inp.get x := by
    exact_mod_cast pos_of_mul_pos_left hp (hr x)
  have hmem : x ∈ f.inp.axes := by
    by_contra hn
    rw [Exp.get_eq_zero_of_not_mem _ _ hn] at hpos
    exact lt_irrefl _ hpos
  have hlt := (hstrict x hmem).resolve_left (not_le_of_gt hpos)
  refine Finset.sum_lt_sum (fun y _ => mul_le_mul_of_nonneg_right ?_ (hr y)) ⟨x, hx, ?_⟩
  · exact_mod_cast hle y
  · have hpos' : 0 < (f.inp.get x : ℝ) := by exact_mod_cast hpos
    exact mul_lt_mul_of_pos_right (by exact_mod_cast hlt) (pos_of_mul_pos_right hp hpos'.le)

private lemma ratio_limit {a b : ℕ → ℕ} {m d : ℕ} {u v : ℝ} (hd : 0 < d)
    (ha : GrowsAs a m u) (hb : GrowsAs b d v) (hle : u ≤ v) (hs : m < d ∨ u < v) :
    ∃ ρ : ℝ, ρ < 1 ∧ ∀ᶠ n in atTop, (a n : ℝ) ≤ ρ * b n := by
  have hd' : 0 < (d : ℝ) := by exact_mod_cast hd
  have hratio := Tendsto.div ha hb hd'.ne'
  obtain ⟨L, hL, hlim⟩ : ∃ L : ℝ, (m : ℝ) / d * L < 1 ∧
      Tendsto (fun n : ℕ => (n : ℝ) ^ (u - v)) atTop (𝓝 L) := by
    rcases hle.eq_or_lt with he | hl
    · have hmd := hs.resolve_right (not_lt_of_ge he.ge)
      refine ⟨1, ?_, by simp [he]⟩
      rw [mul_one, div_lt_one hd']
      exact_mod_cast hmd
    · refine ⟨0, by simp, ?_⟩
      rw [show u - v = -(v - u) by ring]
      exact (tendsto_rpow_neg_atTop (sub_pos.mpr hl)).comp tendsto_natCast_atTop_atTop
  obtain ⟨ρ, hlo, hhi⟩ := exists_between hL
  refine ⟨ρ, hhi, ?_⟩
  filter_upwards [(hratio.mul hlim).eventually (gt_mem_nhds hlo), eventually_gt_atTop 0,
    (show Tendsto (fun n => (b n : ℝ) / (n : ℝ) ^ v) atTop (𝓝 (d : ℝ)) from hb).eventually
      (lt_mem_nhds hd')] with n hn hn0 hbn
  have hn' : 0 < (n : ℝ) := by exact_mod_cast hn0
  have hb' : 0 < (b n : ℝ) := (div_pos_iff_of_pos_right (Real.rpow_pos_of_pos hn' v)).mp hbn
  rw [← div_le_iff₀ hb']
  refine le_trans (le_of_eq ?_) hn.le
  simp only [Real.rpow_sub hn', Pi.div_apply]
  field_simp

/-- The CLT reading k² fan-out ms(g), up to constants, simultaneously for
    every signal and gain. Multiply by fan-in to avoid any convention at zero. -/
def Scale (a b : ℕ → ℕ) : Prop :=
  ∃ c : ℝ, 0 < c ∧ Tendsto (fun n => Limits.weightLaw (a n) (b n)
    {W | ∃ (g : Fin (a n) → ℝ) (k : ℝ),
      ¬ (c * b n * (k ^ 2 * ∑ i, g i ^ 2) ≤ ∑ j, Ops.linearT k W g j ^ 2 ∧
        ∑ j, Ops.linearT k W g j ^ 2 ≤ 25 * b n * (k ^ 2 * ∑ i, g i ^ 2))}) atTop (𝓝 0)

/-- Gaussian band on every nonnegative growth ray of the accepted fans on
    which the input grows. No query-count or independence hypothesis. -/
theorem Fans.sound {f : Fans} (h : f.tall = true)
    (A : Finset String) (r : String → ℝ) (hr : ∀ x, 0 ≤ r x) (hg : 0 < Exp.val A r f.inp)
    {a b : ℕ → ℕ} (ha : GrowsAs a f.rows (Exp.val A r f.out)) (hb : GrowsAs b f.cols (Exp.val A r f.inp)) :
    Scale a b := by
  obtain ⟨hc, hle, hs⟩ := gap h A r hr hg
  obtain ⟨ρ, hρ, hratio⟩ := ratio_limit hc ha hb hle hs
  have htop : Tendsto (fun n => (b n : ℝ)) atTop atTop := by
    have hc' : 0 < (f.cols : ℝ) := by exact_mod_cast hc
    refine (Tendsto.pos_mul_atTop hc' hb ((tendsto_rpow_atTop hg).comp tendsto_natCast_atTop_atTop)).congr' ?_
    filter_upwards [eventually_gt_atTop 0] with n hn
    exact div_mul_cancel₀ _ (by positivity)
  have hz : Tendsto (fun n => ENNReal.ofReal (3 * Real.exp (-(b n : ℝ)))) atTop (𝓝 0) := by
    simpa using ENNReal.tendsto_ofReal ((Real.tendsto_exp_neg_atTop_nhds_zero.comp htop).const_mul 3)
  refine ⟨(Real.exp (-(6 / (1 - ρ))) / 2) ^ 2, by positivity, ?_⟩
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hz
    (Eventually.of_forall fun _ => zero_le) ?_
  exact hratio.mono fun _ hr' => TransposeBounds.tall_band hρ hr'

/-- The selected ray's exponent in the same model as the rule's powers. -/
def Fans.power (f : Fans) (weights : Exp) :=
  Exp.val (f.inp.axes ++ f.out.axes).toFinset (fun x => (weights.get x : ℝ))

theorem Fans.grows_sound {f : Fans} {w : Exp} (h : f.grows w = true) :
    (∀ x, (0 : ℝ) ≤ w.get x) ∧ 0 ≤ f.power w f.out ∧ 0 < f.power w f.inp := by
  simp only [grows, Bool.and_eq_true, Exp.le_true_iff, Exp.get_one, List.any_eq_true,
    decide_eq_true_eq] at h
  obtain ⟨⟨⟨hw, ho⟩, hi⟩, x, hx, hp, hq⟩ := h
  have hr : ∀ y, (0 : ℝ) ≤ w.get y := fun y => by exact_mod_cast hw y
  refine ⟨hr, ?_, ?_⟩
  · have := Exp.val_mono (f.inp.axes ++ f.out.axes).toFinset _ hr
      (show ∀ x, Exp.one.get x ≤ f.out.get x from ho)
    rwa [Exp.val_one] at this
  unfold power Exp.val
  dsimp only
  apply Finset.sum_pos'
  · intro y _
    exact mul_nonneg (by exact_mod_cast hi y) (by exact_mod_cast hw y)
  · exact ⟨x, by simp [hx], mul_pos (by exact_mod_cast hp) (by exact_mod_cast hq)⟩

/-- A growing 1:4 family, not just a finite-size band. -/
theorem scale_witness : Scale (fun n => 16 * n) (fun n => 64 * n) := by
  let w : Exp := [("width", 1)]
  let f : Fans := ⟨16, 64, w, w⟩
  have hg : f.grows w = true := by decide
  obtain ⟨hr, -, hpos⟩ := Fans.grows_sound hg
  have hl (k : ℕ) : GrowsAs (fun n => k * n) k (f.power w w) := by
    have he : f.power w w = 1 := by simp [Fans.power, Exp.val, f, w, Exp.axes, Exp.get_cons]
    rw [he]
    refine tendsto_const_nhds.congr' ?_
    filter_upwards [eventually_gt_atTop 0] with n hn
    simp [mul_div_cancel_right₀, hn.ne']
  exact Fans.sound (show f.tall = true by decide) _ _ hr hpos (hl 16) (hl 64)

/-- Freeze the scope of the substitution: one claim, no other unconditional
    premise lost, and both remaining premises carried by the band reading. -/
theorem reading_table :
    Generated.rests.filter (·.2 == bwdPremise) = [(Claims.LINEAR_BACKWARD_RANDOM.name, bwdPremise)] ∧
    Generated.rests.filter (·.1 == Claims.LINEAR_BACKWARD_RANDOM.name) =
      [(Claims.LINEAR_BACKWARD_RANDOM.name, bwdPremise)] ∧
    Generated.rests.filter (·.1 == bandClaim) =
      [(bandClaim, limitPremise), (bandClaim, "product scale coefficient")] ∧
    Claims.LINEAR_BACKWARD_RANDOM.terms = [[("sigma", 1), ("fan_out", 1/2), ("g", 1), ("factor", 1)]] := by
  exact ⟨by decide, by decide, by decide, rfl⟩

/-- An original claim absent from the returned list was the random transpose
    on a Gaussian backward edge. Its replacement proves the same vector scale
    on this solve's ray, which must grow the edge's fan-in. -/
theorem reading_sound {c : Cert} {j : ℕ} {pass : Pass} {claims : List String} {cl : String}
    (hc : cl ∈ claims) (hn : cl ∉ reading c j pass claims) :
    cl = Claims.LINEAR_BACKWARD_RANDOM.name ∧ bandClaim ∈ reading c j pass claims ∧ pass = .backward ∧
    ∃ g f, c.ops[j]? = some g ∧ g.param.isSome ∧ g.draw ∧ ¬g.mapped ∧
      Protocol.str g.fields "law" = "gaussian" ∧ Protocol.str g.fields "kernel" = "_" ∧
      Protocol.str g.fields "groups" = "0" ∧ Protocol.str g.fields "ball" = "0" ∧
      Protocol.str g.fields "pview" = "0" ∧ Protocol.str g.fields "weightRead" = "0" ∧
      fans g = some f ∧ f.matchesRay c g ∧
      0 ≤ f.power c.weights f.out ∧ 0 < f.power c.weights f.inp ∧
      ∀ a b, GrowsAs a f.rows (f.power c.weights f.out) → GrowsAs b f.cols (f.power c.weights f.inp) → Scale a b := by
  unfold reading at hn ⊢
  cases h : c.ops[j]? with
  | none => exact absurd hc (by simpa [h] using hn)
  | some g =>
    by_cases hel : eligible c g pass = true
    · simp only [h, hel, ite_true] at hn ⊢
      have hp : Generated.rests.contains (cl, bwdPremise) = true := by
        by_contra ht
        exact hn (List.mem_map.mpr ⟨cl, hc, ite_eq_right ht⟩)
      have hm : (cl, bwdPremise) ∈ Generated.rests.filter (·.2 == bwdPremise) :=
        List.mem_filter.mpr ⟨List.contains_iff_mem.mp hp, by simp⟩
      rw [reading_table.1, List.mem_singleton] at hm
      simp only [eligible, Bool.and_eq_true, beq_iff_eq, Bool.not_eq_true', Option.any_eq_true, and_assoc] at hel
      obtain ⟨hpass, -, hparam, hd, hv, hl, hk, hgrp, hball, hview, hread, f, hf, ht, hg, hmch⟩ := hel
      obtain ⟨hr, ho, hpw⟩ := Fans.grows_sound hg
      exact ⟨(Prod.mk.inj hm).1, List.mem_map.mpr ⟨cl, hc, ite_eq_left hp⟩, hpass,
        g, f, rfl, hparam, hd, by simp [hv], hl, hk, hgrp, hball, hview, hread, hf, hmch, ho, hpw,
        fun _ _ ha hb => Fans.sound ht _ _ hr hpw ha hb⟩
    · exact absurd hc (by simpa [h, hel] using hn)

end

end TensorEngine.Core.Cert.Spectral
