/- A family accepted by the backward scale check has a fixed spectral gap on
   every growing fan-in ray. The graph supplies the draw law and dimensions. -/
import Mathlib.Analysis.SpecialFunctions.Pow.Asymptotics
import TensorEngine.Core.Attained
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

/-- The leading-size premise applies to each extent, *before* taking the product.
    Equal declarations need not have identical rounding errors. -/
inductive Realizes (A : Finset String) (r : String → ℝ) : List Extent → (ℕ → ℕ) → Prop
  | nil : Realizes A r [] (fun _ => 1)
  | cons {e : Extent} {es : List Extent} {d ds : ℕ → ℕ} :
      GrowsAs d e.1 (Exp.val A r e.2) → Realizes A r es ds →
      Realizes A r (e :: es) (fun n => d n * ds n)

theorem Realizes.product {A r es d} (h : Realizes A r es d) :
    GrowsAs d (base es) (Exp.val A r (powers es)) := by
  induction h with
  | nil => simp [GrowsAs, base, powers]
  | @cons e es d ds hd _ ih =>
    change GrowsAs _ (e.1 * base es) (Exp.val A r (e.2.add (powers es)))
    rw [Exp.val_add]
    unfold GrowsAs at hd ih ⊢
    rw [Nat.cast_mul]
    refine (hd.mul ih).congr' ?_
    filter_upwards [eventually_gt_atTop 0] with n hn
    simp only [Nat.cast_mul, Real.rpow_add (show 0 < (n : ℝ) by exact_mod_cast hn),
      div_mul_div_comm]

/-- Every factor is nonshrinking on every axis. On growing rays, the band
    follows from the individual size laws, not an aggregated shape hypothesis. -/
def Family.Sound (d : Family) : Prop :=
  (∀ e ∈ d.rows ++ d.cols, ∀ x, 0 ≤ e.2.get x) ∧
  (∃ x, 0 < d.fans.inp.get x) ∧
  ∀ (A : Finset String) (r : String → ℝ), (∀ x, 0 ≤ r x) → 0 < Exp.val A r d.fans.inp →
    ∀ a b, Realizes A r d.rows a → Realizes A r d.cols b → Scale a b

private lemma nonshrinking_iff (d : Family) :
    d.nonshrinking = true ↔ ∀ e ∈ d.rows ++ d.cols, ∀ x, 0 ≤ e.2.get x := by
  simp only [Family.nonshrinking, List.all_eq_true, Exp.le_true_iff, Exp.get_one]

theorem Family.sound {d : Family} (h : d.tall = true) : d.Sound := by
  simp only [tall, Bool.and_eq_true, nonshrinking_iff, List.any_eq_true, decide_eq_true_eq] at h
  obtain ⟨⟨hs, ht⟩, x, -, hx⟩ := h
  exact ⟨hs, ⟨x, hx⟩, fun A r hr hg _ _ ha hb => Fans.sound ht A r hr hg ha.product hb.product⟩

/-- The budget removes a premise for the whole use, not one solve. Every
    nonzero nonnegative ray on these axes must therefore grow the input. -/
def Family.Covered (d : Family) (axes : List String) : Prop :=
  d.Sound ∧ axes ≠ [] ∧
  ∀ r : String → ℝ, (∀ x, 0 ≤ r x) → (∃ x ∈ axes, 0 < r x) →
    0 < Exp.val axes.toFinset r d.fans.inp ∧
    ∀ a b, Realizes axes.toFinset r d.rows a → Realizes axes.toFinset r d.cols b → Scale a b

theorem Family.covers_sound {d : Family} {axes : List String}
    (ht : d.tall = true) (hc : d.covers axes = true) : d.Covered axes := by
  simp only [covers, Bool.and_eq_true, Bool.not_eq_true', List.isEmpty_eq_false_iff,
    List.all_eq_true, decide_eq_true_eq] at hc
  refine ⟨sound ht, hc.1, fun r hr hx => ?_⟩
  have hg : 0 < Exp.val axes.toFinset r d.fans.inp := by
    obtain ⟨x, hx, hp⟩ := hx
    apply Finset.sum_pos'
    · intro y hy
      have hy' : (0 : ℝ) < d.fans.inp.get y := by exact_mod_cast hc.2 y (List.mem_toFinset.mp hy)
      exact mul_nonneg hy'.le (hr y)
    · exact ⟨x, List.mem_toFinset.mpr hx, mul_pos (by exact_mod_cast hc.2 x hx) hp⟩
  exact ⟨hg, (sound ht).2.2 _ _ hr hg⟩

/-- Both usable budget replies rule out clamping of shrinking factors.
    The tall reply needs no further ray-growth hypothesis. -/
theorem classify_sound {rows cols : String} {axes : List String}
    (h : classify rows cols axes = "tall" ∨ classify rows cols axes = "other") :
    ∃ a b, side rows = some a ∧ side cols = some b ∧
      (∀ e ∈ a ++ b, ∀ x, 0 ≤ e.2.get x) ∧
      (classify rows cols axes = "tall" → Family.Covered ⟨a, b⟩ axes) := by
  cases ha : side rows with
  | none => simp [classify, ha] at h
  | some a =>
    cases hb : side cols with
    | none => simp [classify, ha, hb] at h
    | some b =>
      let d : Family := ⟨a, b⟩
      have hs : d.nonshrinking = true := by
        by_contra hn
        have hk : Family.nonshrinking ⟨a, b⟩ = false := by simpa using hn
        simp [classify, ha, hb, hk] at h
      refine ⟨a, b, rfl, rfl, (nonshrinking_iff d).mp hs, fun ht => ?_⟩
      simp only [classify, ha, hb, show Family.nonshrinking ⟨a, b⟩ = true from hs,
        Bool.not_true, Bool.false_eq_true, ite_false] at ht
      split at ht
      · contradiction
      next hgap =>
        split at ht
        · next hcov => exact Family.covers_sound (by simpa using hgap) hcov
        · contradiction

/-- The same growing input covers width alone but not an independent copies axis. -/
theorem coverage_witness :
    let d : Family := ⟨[(128, Exp.one)], [(64, [("width", 1)])]⟩
    d.Covered ["width"] ∧ d.covers ["width", "copies"] = false := by
  have hw : powers [(64, [("width", 1)])] = [("width", 1)] := by
    simp [powers, Exp.add, Exp.combine, Exp.axes, Exp.build, Exp.one, Exp.sortAxes, Exp.get_cons, Exp.get_nil]
    rfl
  have ho : powers [(128, Exp.one)] = Exp.one := rfl
  refine ⟨Family.covers_sound ?_ ?_, ?_⟩
  all_goals
    simp only [Family.tall, Family.covers, Family.fans, ho, hw]
    decide

/-- The clamping check also applies when no spectral substitution is possible. -/
theorem checkedReading_sound {c : Cert} {j : ℕ} {claims read : List String}
    (h : checkedReading c j .backward claims = .ok read)
    (hc : Claims.LINEAR_BACKWARD_RANDOM.name ∈ claims) :
    read = reading c j .backward claims ∧ ∃ g d, c.ops[j]? = some g ∧ family g = some d ∧
      ∀ e ∈ d.rows ++ d.cols, ∀ x, 0 ≤ e.2.get x := by
  have ha : claims.any randomProduct = true :=
    List.any_eq_true.mpr ⟨_, hc, by decide⟩
  simp only [checkedReading, ha, beq_self_eq_true, Bool.and_self, ite_true] at h
  cases hg : c.ops[j]? with
  | none =>
    simp [hg] at h
    contradiction
  | some g =>
    cases hd : family g with
    | none =>
      simp [hg, hd] at h
      contradiction
    | some d =>
      by_cases hs : d.nonshrinking = true
      · simp [hg, hd, hs] at h
        exact ⟨(Except.ok.inj h).symm, g, d, rfl, hd, (nonshrinking_iff d).mp hs⟩
      · simp [hg, hd, hs] at h
        contradiction

/-- Both row replay and update attainment charge the trained law at the
    solve's scale, regardless of the row environment. -/
theorem training_guard {c : Cert} {j : ℕ} {env : Env} {claims read : List String}
    (hs : Protocol.str c.assume "gs" "training" ≠ "init")
    (hc : Claims.LINEAR_BACKWARD_RANDOM.name ∈ claims)
    (h : unstated c j (gradientRests c j .backward "backward" env claims read) = none) :
    (Claims.LINEAR_BACKWARD_RANDOM.name, trainedPremise) ∈ gradientRests c j .backward "backward" env claims read ∧
    c.premised (((c.ops[j]?).map (·.out)).getD "") trainedPremise = true := by
  have hm : (Claims.LINEAR_BACKWARD_RANDOM.name, trainedPremise) ∈
      gradientRests c j .backward "backward" env claims read := by
    refine List.mem_append_right _ ?_
    simp only [trainedRests, bne_iff_ne.mpr hs, beq_self_eq_true,
      Bool.and_self, ite_true]
    exact List.mem_map.mpr ⟨_, List.mem_filter.mpr ⟨hc, by decide⟩, rfl⟩
  have hne : Claims.LINEAR_BACKWARD_RANDOM.name ≠ statedReading trainedPremise := by decide
  simp only [unstated, Option.map_eq_none_iff, List.find?_eq_none] at h
  exact ⟨hm, by simpa [hne] using h _ hm⟩

/-- The generated random backward term actually binds fan_out to the
    orientation selected by the wire's transpose flag. -/
theorem backward_fan (env : Env) :
    (∃ rest, Gen.linearBackward = .cat (.ite (.absent (.var .sigma)) .none
      (.claim Claims.LINEAR_BACKWARD_RANDOM (.cons "sigma" (.var .sigma) (.cons "fan_out" Gen.linearFanOut
        (.cons "g" (.var .grad) (.cons "factor" (.var .factor) .nil)))) false)) rest) ∧
    (eval env Gen.linearFanOut).run' {} =
      .ok [if env.op.transpose then env.op.paramFanIn else env.op.paramFanOut] := by
  refine ⟨⟨_, rfl⟩, ?_⟩
  cases ht : env.op.transpose
  all_goals
    simp only [Gen.linearFanOut, eval, holds, Env.flag, ht]
    rfl

/-- Freeze the scope of the substitution, including kind and op-scoped rests. -/
theorem reading_table :
    Generated.rests.filter (·.2 == bwdPremise) = [(Claims.LINEAR_BACKWARD_RANDOM.name, bwdPremise)] ∧
    Generated.rests.filter (·.1 == Claims.LINEAR_BACKWARD_RANDOM.name) =
      [(Claims.LINEAR_BACKWARD_RANDOM.name, bwdPremise)] ∧
    Generated.restsByKind.filter (·.2.1 == Claims.LINEAR_BACKWARD_RANDOM.name) = [] ∧
    (Generated.restsAt ++ Generated.readingsAt).filter (·.1 == Claims.LINEAR_BACKWARD_RANDOM.name) = [] ∧
    Generated.rests.filter (·.1 == bandClaim) =
      [(bandClaim, limitPremise), (bandClaim, "matrix fan leading sizes"), (bandClaim, "product scale coefficient")] ∧
    Claims.LINEAR_BACKWARD_RANDOM.terms = [[("sigma", 1), ("fan_out", 1/2), ("g", 1), ("factor", 1)]] :=
  ⟨by decide, by decide, by decide, by decide, by decide, rfl⟩

/-- An original claim absent from the returned list was the random transpose
    on a Gaussian backward edge. Its replacement proves the same vector scale
    on this solve's ray, which must grow the edge's fan-in. -/
theorem reading_sound {c : Cert} {j : ℕ} {pass : Pass} {claims : List String} {cl : String}
    (hc : cl ∈ claims) (hn : cl ∉ reading c j pass claims) :
    cl = Claims.LINEAR_BACKWARD_RANDOM.name ∧ bandClaim ∈ reading c j pass claims ∧ pass = .backward ∧
    ∃ g d, c.ops[j]? = some g ∧ g.param.isSome ∧ g.draw ∧ ¬g.mapped ∧
      Protocol.str g.fields "law" = "gaussian" ∧ Protocol.str g.fields "kernel" = "_" ∧
      Protocol.str g.fields "groups" = "0" ∧ Protocol.str g.fields "ball" = "0" ∧
      Protocol.str g.fields "pview" = "0" ∧ Protocol.str g.fields "weightRead" = "0" ∧
      family g = some d ∧ d.Sound ∧ d.fans.matchesRay c g ∧
      0 ≤ d.fans.power c.weights d.fans.out ∧ 0 < d.fans.power c.weights d.fans.inp ∧
      ∀ a b, Realizes (d.fans.inp.axes ++ d.fans.out.axes).toFinset (fun x => (c.weights.get x : ℝ)) d.rows a →
        Realizes (d.fans.inp.axes ++ d.fans.out.axes).toFinset (fun x => (c.weights.get x : ℝ)) d.cols b → Scale a b := by
  unfold reading at hn ⊢
  cases h : c.ops[j]? with
  | none => exact absurd hc (by simpa [h] using hn)
  | some g =>
    by_cases hel : eligible c g pass = true
    · simp only [h, hel, ite_true] at hn ⊢
      have hp : randomProduct cl = true := by
        by_contra ht
        exact hn (List.mem_map.mpr ⟨cl, hc, ite_eq_right ht⟩)
      have hm : (cl, bwdPremise) ∈ Generated.rests.filter (·.2 == bwdPremise) :=
        List.mem_filter.mpr ⟨List.contains_iff_mem.mp (show Generated.rests.contains (cl, bwdPremise) = true from hp), by simp⟩
      rw [reading_table.1, List.mem_singleton] at hm
      simp only [eligible, Bool.and_eq_true, beq_iff_eq, Bool.not_eq_true', Option.any_eq_true, and_assoc] at hel
      obtain ⟨hpass, -, hparam, hd, hv, hl, hk, hgrp, hball, hview, hread, d, hf, ht, hg, hmch⟩ := hel
      obtain ⟨hr, ho, hpw⟩ := Fans.grows_sound hg
      exact ⟨(Prod.mk.inj hm).1, List.mem_map.mpr ⟨cl, hc, ite_eq_left hp⟩, hpass,
        g, d, rfl, hparam, hd, by simp [hv], hl, hk, hgrp, hball, hview, hread, hf, Family.sound ht, hmch, ho, hpw,
        (Family.sound ht).2.2 _ _ hr hpw⟩
    · exact absurd hc (by simpa [h, hel] using hn)

end

end TensorEngine.Core.Cert.Spectral
