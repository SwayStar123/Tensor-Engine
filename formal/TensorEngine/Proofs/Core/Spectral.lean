/- A family accepted by the backward scale check has a fixed spectral gap on
   every growing fan-in ray. The graph supplies the draw law and dimensions. -/
import Mathlib.Analysis.SpecialFunctions.Pow.Asymptotics
import TensorEngine.Core.Spectral
import TensorEngine.Proofs.GaussianBand
import TensorEngine.Proofs.RuleCheck.Exp
import TensorEngine.Rules.Claims.LinearBackwardRandom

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
  obtain ⟨⟨⟨⟨-, hc⟩, hle⟩, -⟩, hs⟩ := h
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
      exact ⟨1, by rw [mul_one, div_lt_one hd']; exact_mod_cast hmd, by simp [he]⟩
    · refine ⟨0, by simp, ?_⟩
      rw [show u - v = -(v - u) by ring]
      exact (tendsto_rpow_neg_atTop (sub_pos.mpr hl)).comp tendsto_natCast_atTop_atTop
  obtain ⟨ρ, hlo, hhi⟩ := exists_between hL
  refine ⟨ρ, hhi, ?_⟩
  filter_upwards [(hratio.mul hlim).eventually (gt_mem_nhds hlo), eventually_gt_atTop 0,
    (show Tendsto (fun n => (b n : ℝ) / (n : ℝ) ^ v) atTop (𝓝 (d : ℝ)) from hb).eventually
      (lt_mem_nhds hd')] with n hn hn0 hbn
  have hn' : 0 < (n : ℝ) := by exact_mod_cast hn0
  have hb' : 0 < (b n : ℝ) := pos_of_div_pos_right hbn (by positivity)
  rw [← div_le_iff₀ hb']
  refine le_trans (le_of_eq ?_) hn.le
  rw [Real.rpow_sub hn']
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

/-- Freeze the scope of the substitution: one claim, no other unconditional
    premise lost, and both remaining premises carried by the band reading. -/
theorem reading_table :
    Generated.rests.filter (·.2 == bwdPremise) = [(Claims.LINEAR_BACKWARD_RANDOM.name, bwdPremise)] ∧
    Generated.rests.filter (·.1 == Claims.LINEAR_BACKWARD_RANDOM.name) =
      [(Claims.LINEAR_BACKWARD_RANDOM.name, bwdPremise)] ∧
    Generated.rests.filter (·.1 == bandClaim) =
      [(bandClaim, limitPremise), (bandClaim, "product scale coefficient")] := by
  decide

/-- An original claim absent from the returned list was the random transpose
    on a Gaussian backward edge. Its replacement proves the same vector scale
    along every growing ray of that edge's bound family. -/
theorem reading_sound {c : Cert} {j : ℕ} {pass : Pass} {claims : List String} {cl : String}
    (hc : cl ∈ claims) (hn : cl ∉ reading c j pass claims) :
    cl = Claims.LINEAR_BACKWARD_RANDOM.name ∧ bandClaim ∈ reading c j pass claims ∧ pass = .backward ∧
    ∃ g f, c.ops[j]? = some g ∧ g.param.isSome ∧ g.draw ∧ ¬g.mapped ∧
      Protocol.str g.fields "law" = "gaussian" ∧ Protocol.str g.fields "kernel" = "_" ∧
      Protocol.str g.fields "groups" = "0" ∧ Protocol.str g.fields "ball" = "0" ∧
      Protocol.str g.fields "pview" = "0" ∧ Protocol.str g.fields "weightRead" = "0" ∧
      fans g = some f ∧ f.matchesRay c g ∧
      ∀ (A : Finset String) (r : String → ℝ), (∀ x, 0 ≤ r x) → 0 < Exp.val A r f.inp →
        ∀ a b, GrowsAs a f.rows (Exp.val A r f.out) → GrowsAs b f.cols (Exp.val A r f.inp) → Scale a b := by
  unfold reading at hn ⊢
  cases h : c.ops[j]? with
  | none => exact absurd hc (by simpa [h] using hn)
  | some g =>
    by_cases hel : eligible c g pass = true
    · simp only [h, hel, if_true] at hn ⊢
      have hp : Generated.rests.contains (cl, bwdPremise) = true := by
        by_contra ht
        exact hn (List.mem_map.mpr ⟨cl, hc, if_neg ht⟩)
      have hm : (cl, bwdPremise) ∈ Generated.rests.filter (·.2 == bwdPremise) :=
        List.mem_filter.mpr ⟨List.contains_iff_mem.mp hp, by simp⟩
      rw [reading_table.1, List.mem_singleton] at hm
      simp only [eligible, Bool.and_eq_true, beq_iff_eq, Bool.not_eq_true', Option.any_eq_true] at hel
      obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨hpass, -⟩, hparam⟩, hd⟩, hv⟩, hl⟩, hk⟩, hgrp⟩, hball⟩, hview⟩, hread⟩, f, hf, ht, hmch⟩ := hel
      exact ⟨(Prod.mk.inj hm).1, List.mem_map.mpr ⟨cl, hc, if_pos hp⟩, hpass,
        g, f, rfl, hparam, hd, by simp [hv], hl, hk, hgrp, hball, hview, hread, hf, hmch,
        fun A r hr hg _ _ ha hb => Fans.sound ht A r hr hg ha hb⟩
    · exact absurd hc (by simpa [h, hel] using hn)

end

end TensorEngine.Core.Cert.Spectral
