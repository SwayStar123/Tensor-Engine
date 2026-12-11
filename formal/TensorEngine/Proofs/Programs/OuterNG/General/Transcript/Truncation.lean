import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.EntryClip
import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.History
import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.EndpointComparison
import TensorEngine.Proofs.Programs.OuterNG.General.Reduce
import Mathlib.MeasureTheory.Function.LpSeminorm.LpNorm

open MeasureTheory ProbabilityTheory Filter
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.OuterNG.Transcript

open OuterAS OuterRate

variable {M V d n K : ℕ}

lemma entry_lp (E : EntryLaws M) {r : ℝ} (hr : 1 ≤ r) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ n (e : Idx M n),
      eLpNorm (id : ℝ → ℝ) (ENNReal.ofReal r) (E.law n e) ≤ ENNReal.ofReal C := by
  obtain ⟨m,hm⟩ := E.moments
  obtain ⟨k,hk⟩ := exists_nat_ge r
  have hk₀ : 0 < (k : ℝ) := (zero_lt_one.trans_le hr).trans_le hk
  let C := (max (m k) 0)^(1/(k:ℝ))
  refine ⟨C, by dsimp [C]; positivity, fun n e => ?_⟩
  have h := (hm n e).mom k
  have hf : AEStronglyMeasurable (id : ℝ → ℝ) (E.law n e) := aestronglyMeasurable_id
  refine (eLpNorm_le_eLpNorm_of_exponent_le (ENNReal.ofReal_le_ofReal hk)).trans ?_
  rw [eLpNorm_eq_lintegral_rpow_enorm_toReal (ENNReal.ofReal_pos.2 hk₀).ne' ENNReal.ofReal_ne_top hf,
    ENNReal.toReal_ofReal hk₀.le]
  have he (x : ℝ) : ‖(id : ℝ → ℝ) x‖ₑ^(k:ℝ) = ENNReal.ofReal (|x|^k) := by
    rw [Real.enorm_eq_ofReal_abs, ENNReal.ofReal_rpow_of_nonneg (abs_nonneg _) hk₀.le,
      Real.rpow_natCast]
    rfl
  simp_rw [he]
  rw [← ofReal_integral_eq_lintegral_ofReal h.1 (ae_of_all _ fun _ => by positivity),
    ENNReal.ofReal_rpow_of_nonneg (integral_nonneg (fun _ => by positivity)) (by positivity)]
  exact ENNReal.ofReal_le_ofReal (Real.rpow_le_rpow (integral_nonneg (fun _ => by positivity))
    (h.2.trans (le_max_left _ _)) (by positivity))

lemma entry_memLp (E : EntryLaws M) {r : ℝ} (hr : 1 ≤ r) (e : Idx M n) :
    MemLp (id : ℝ → ℝ) (ENNReal.ofReal r) (E.law n e) := by
  obtain ⟨C,_,hC⟩ := entry_lp E hr
  exact (hC n e).trans_lt ENNReal.ofReal_lt_top

private lemma clip_memLp {q : ℝ≥0∞} {ν : Measure ℝ} (h : MemLp (id : ℝ → ℝ) q ν) (cap : ℝ) :
    MemLp (clip cap) q ν :=
  h.of_le (measurable_clip cap).aestronglyMeasurable (ae_of_all _ fun x => by
    simpa only [Real.norm_eq_abs,id_eq] using abs_clip_le cap x)

private lemma tail_bound (E : EntryLaws M) {ρ r : ℝ} (hρ : 0 < ρ) (hr : 1 ≤ r) (A : ℝ) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ᶠ n : ℕ in atTop, ∀ e : Idx M n,
      eLpNorm (id - clip ((n : ℝ)^ρ/4)) (ENNReal.ofReal r) (E.law n e) ≤
        ENNReal.ofReal (C*(n : ℝ)^(-A)) := by
  obtain ⟨k,hk⟩ := exists_nat_ge (A/ρ)
  have hka : A ≤ ρ*(k:ℝ) := by simpa only [mul_comm] using (div_le_iff₀ hρ).1 hk
  have hdegree : 1 ≤ r*((k+1 : ℕ):ℝ) := by
    have hk1 : (1:ℝ) ≤ ((k+1 : ℕ):ℝ) := by exact_mod_cast Nat.succ_pos k
    nlinarith [mul_nonneg (sub_nonneg.2 hr) (sub_nonneg.2 hk1)]
  obtain ⟨C,hC,hCP⟩ := entry_lp E hdegree
  refine ⟨4^k * C^(k+1),by positivity,?_⟩
  filter_upwards [eventually_ge_atTop (1:ℕ)] with n hn e
  have hn₁ : (1:ℝ) ≤ n := by exact_mod_cast hn
  have hn₀ : (0:ℝ) < n := zero_lt_one.trans_le hn₁
  let cap := (n : ℝ)^ρ/4
  let ν := E.law n e
  have hcap : 0 < cap := by dsimp [cap]; positivity
  have hd : AEStronglyMeasurable (id - clip cap) ν :=
    (measurable_id.sub (measurable_clip cap)).aestronglyMeasurable
  have hp (x : ℝ) : ‖((id : ℝ → ℝ) - clip cap) x‖ ≤ (cap^k)⁻¹ * |x|^(k+1) := by
    simp only [Pi.sub_apply,id_eq,Real.norm_eq_abs,clip]
    by_cases hx : |x| ≤ cap
    · rw [if_pos hx,sub_self,abs_zero]
      positivity
    · rw [if_neg hx,sub_zero,←div_eq_inv_mul,le_div_iff₀ (pow_pos hcap _),pow_succ,mul_comm (|x|)]
      exact mul_le_mul_of_nonneg_right (pow_le_pow_left₀ hcap.le (le_of_not_ge hx) _) (abs_nonneg _)
  have hR : eLpNorm (fun x : ℝ => |x|^(k+1)) (ENNReal.ofReal r) ν ≤ ENNReal.ofReal (C^(k+1)) := by
    have hx := eLpNorm_norm_rpow (p := ENNReal.ofReal r) (μ := ν) (id : ℝ → ℝ) aestronglyMeasurable_id
      (show 0 < ((k+1:ℕ):ℝ) by positivity)
    simp only [id_eq,Real.norm_eq_abs,Real.rpow_natCast] at hx
    rw [hx,←ENNReal.ofReal_mul (zero_lt_one.trans_le hr).le,
      ←Real.rpow_natCast, ← ENNReal.ofReal_rpow_of_nonneg hC (by positivity)]
    exact ENNReal.rpow_le_rpow (hCP n e) (by positivity)
  have hT := eLpNorm_mono_real (p := ENNReal.ofReal r) hd hp
  change eLpNorm ((id : ℝ → ℝ) - clip cap) (ENNReal.ofReal r) ν ≤
    eLpNorm ((cap^k)⁻¹ • fun x : ℝ => |x|^(k+1)) (ENNReal.ofReal r) ν at hT
  rw [eLpNorm_const_smul,Real.enorm_of_nonneg (by positivity)] at hT
  have hcap' : (cap^k)⁻¹ = 4^k * (n : ℝ)^(-(ρ*k)) := by
    dsimp [cap]
    rw [div_pow,inv_div,div_eq_mul_inv,←Real.rpow_natCast ((n:ℝ)^ρ) k,←Real.rpow_mul hn₀.le,Real.rpow_neg hn₀.le]
  refine hT.trans ((mul_le_mul' le_rfl hR).trans ?_)
  rw [hcap',← ENNReal.ofReal_mul (by positivity)]
  apply ENNReal.ofReal_le_ofReal
  calc
    _ = (4^k*C^(k+1)) * (n : ℝ)^(-(ρ*k)) := by ring
    _ ≤ _ := mul_le_mul_of_nonneg_left
      (Real.rpow_le_rpow_of_exponent_le hn₁ (by linarith)) (by positivity)

private lemma clip_deviation_estimate {ν : Measure ℝ} (h : Univ.Std ν) (cap : ℝ) :
    let B := lpNorm (id - clip cap) 2 ν
    |clipMean ν cap| ≤ B ∧ |clipDeviation ν cap - 1| ≤ 2*B := by
  haveI := h.prob
  have hId : MemLp (id : ℝ → ℝ) 2 ν := (memLp_two_iff_integrable_sq aestronglyMeasurable_id).2 h.int
  have hc := clip_lp_two h cap
  have hD := hId.sub hc
  let B := lpNorm (id - clip cap) 2 ν
  let m := clipMean ν cap
  let g := clip cap - fun _ : ℝ => m
  have hg : MemLp g 2 ν := hc.sub (memLp_const m)
  have hmean : |m| ≤ B := by
    have hi : (∫ x, ((id : ℝ → ℝ) - clip cap) x ∂ν) = -m := by
      change (∫ x, id x - clip cap x ∂ν) = -m
      rw [integral_sub (hId.integrable (by norm_num : (1:ℝ≥0∞) ≤ 2))
        (hc.integrable (by norm_num : (1:ℝ≥0∞) ≤ 2))]
      change (∫ x, x ∂ν) - m = _
      rw [h.mean, zero_sub]
    have h1 : |m| ≤ lpNorm (id - clip cap) 1 ν := by
      rw [lpNorm_one_eq_integral_norm hD.aestronglyMeasurable, ← abs_neg m, ← hi]
      exact abs_integral_le_integral_abs
    refine h1.trans ?_
    change (eLpNorm _ 1 ν).toReal ≤ (eLpNorm _ 2 ν).toReal
    exact ENNReal.toReal_mono hD.eLpNorm_ne_top (eLpNorm_le_eLpNorm_of_exponent_le (by norm_num))
  have hnorm (f : ℝ → ℝ) (hf : MemLp f 2 ν) :
      lpNorm f 2 ν = Real.sqrt (∫ x, f x^2 ∂ν) := by
    rw [lpNorm_eq_integral_norm_rpow_toReal (by norm_num) (by norm_num) hf.aestronglyMeasurable,
      ENNReal.toReal_ofNat,Real.sqrt_eq_rpow]
    simp [Real.norm_eq_abs, sq_abs]
  have hgi : lpNorm g 2 ν = clipDeviation ν cap := hnorm g hg
  have hIi : lpNorm (id : ℝ → ℝ) 2 ν = 1 := by rw [hnorm _ hId]; simpa [h.var]
  have hdiff : g - id = -((id : ℝ → ℝ) - clip cap) - fun _ : ℝ => m := by
    funext x
    simp only [g,Pi.sub_apply,Pi.neg_apply]
    abel
  have hn : lpNorm (g - id) 2 ν ≤ 2*B := by
    rw [hdiff]
    refine (lpNorm_sub_le hD.neg (by norm_num)).trans ?_
    rw [lpNorm_neg, lpNorm_const' (by norm_num) (by norm_num), probReal_univ,Real.one_rpow,mul_one,
      Real.norm_eq_abs]
    change B + |m| ≤ 2*B
    linarith
  have hle₁ := lpNorm_le_lpNorm_add_lpNorm_sub' (f := g) hId (by norm_num)
  have hle₂ := lpNorm_le_lpNorm_add_lpNorm_sub (f := id) hg (by norm_num)
  rw [hgi,hIi] at hle₁ hle₂
  refine ⟨hmean,abs_le.2 ⟨?_,?_⟩⟩ <;> linarith

private lemma normalizer_active (E : EntryLaws M) {ρ : ℝ} (hρ : 0 < ρ) :
    ∀ᶠ n : ℕ in atTop, ∀ e : Idx M n, 1/2 ≤ clipDeviation (E.law n e) ((n : ℝ)^ρ/4) := by
  obtain ⟨C,hC,hbound⟩ := tail_bound E hρ (show (1:ℝ) ≤ 2 by norm_num) 1
  obtain ⟨N,hN⟩ := exists_nat_gt (4*C)
  filter_upwards [hbound,eventually_gt_atTop N,eventually_ge_atTop (1:ℕ)] with n hn hnN hn1 e
  have hn₀ : 0 < (n : ℝ) := by exact_mod_cast (Nat.zero_lt_of_lt hnN)
  have hlarge : 4*C < (n : ℝ) := hN.trans (by exact_mod_cast hnN)
  let cap := (n : ℝ)^ρ/4
  let ν := E.law n e
  have hV := (clip_deviation_estimate (E.std n e) cap).2
  have hM := hn e
  rw [show (-1 : ℝ) = -(1:ℝ) from rfl,Real.rpow_neg hn₀.le,Real.rpow_one] at hM
  have hm' : lpNorm (id - clip cap) 2 ν ≤ C / (n : ℝ) := by
    rw [←toReal_eLpNorm]
    have h := ENNReal.toReal_mono ENNReal.ofReal_ne_top hM
    rwa [ENNReal.ofReal_ofNat,ENNReal.toReal_ofReal (by positivity),← div_eq_mul_inv] at h
  have hq : C / (n : ℝ) ≤ 1/4 := (div_le_iff₀ hn₀).2 (by linarith)
  have hs := (abs_le.1 hV).1
  linarith

lemma truncEntry_eventually_bounded (E : EntryLaws M) {ρ : ℝ} (hρ : 0 < ρ) :
    ∀ᶠ n : ℕ in atTop, ∀ e, ∀ᵐ x ∂(truncated E ρ).law n e, |x| ≤ (n : ℝ)^ρ := by
  filter_upwards [normalizer_active E hρ,eventually_ge_atTop (1 : ℕ)] with n hs hn e
  let ν := E.law n e
  let cap := (n : ℝ)^ρ/4
  let σ := clipDeviation ν cap
  let m := clipMean ν cap
  have hσ : 0 < σ := by have h := hs e; change 1/2 ≤ σ at h; linarith
  have hcap : 0 ≤ cap := by dsimp [cap]; positivity
  have hμ : IsProbabilityMeasure ν := (E.std n e).prob
  have hm : |m| ≤ cap := by
    have hI := (clip_lp_two (E.std n e) cap).integrable (by norm_num : (1 : ℝ≥0∞) ≤ 2)
    calc
      _ ≤ ∫ x, |clip cap x| ∂ν := abs_integral_le_integral_abs
      _ ≤ ∫ _ : ℝ, cap ∂ν := integral_mono hI.abs (integrable_const _) (abs_clip_le_cap hcap)
      _ = _ := by simp
  change ∀ᵐ x ∂ν.map (standardClip ν cap), |x| ≤ _
  have hset : MeasurableSet {x : ℝ | |x| ≤ (n:ℝ)^ρ} :=
    measurableSet_le measurable_id.abs measurable_const
  refine (ae_map_iff (measurable_standardClip ν cap).aemeasurable hset).2 (ae_of_all _ fun x => ?_)
  rw [standardClip,if_pos (hs e),abs_div,abs_of_pos hσ]
  apply (div_le_iff₀ hσ).2
  have hg := (abs_sub (clip cap x) m).trans (add_le_add (abs_clip_le_cap hcap x) hm)
  have hσ' : 1/2 ≤ σ := hs e
  change |clip cap x - m| ≤ (n : ℝ)^ρ * σ
  have heq : (n : ℝ)^ρ = 4*cap := by dsimp [cap]; ring
  rw [heq]
  nlinarith [mul_le_mul_of_nonneg_left hσ' hcap]

lemma truncEntry_error (E : EntryLaws M) {ρ : ℝ} (hρ : 0 < ρ) {r : ℝ} (hr : 1 ≤ r) (A : ℝ) :
    ∃ C : ℝ, ∀ᶠ n : ℕ in atTop, ∀ e, eLpNorm (fun x => x - truncEntry E ρ e x) (ENNReal.ofReal r) (E.law n e)
      ≤ ENNReal.ofReal (C * (n : ℝ)^(-A)) := by
  obtain ⟨C₁,hC₁,hTail⟩ := tail_bound E hρ hr A
  obtain ⟨C₂,hC₂,hTail₂⟩ := tail_bound E hρ (show (1:ℝ) ≤ 2 by norm_num) A
  obtain ⟨C₃,hC₃,hX⟩ := entry_lp E hr
  refine ⟨C₁+4*C₂*C₃+2*C₂,?_⟩
  filter_upwards [hTail,hTail₂,normalizer_active E hρ,eventually_ge_atTop (1:ℕ)]
    with n h₁ h₂ hσn hn e
  let ν := E.law n e
  let cap := (n : ℝ)^ρ/4
  let σ := clipDeviation ν cap
  let m := clipMean ν cap
  let B := lpNorm (id - clip cap) 2 ν
  let q := ENNReal.ofReal r
  have hq : 1 ≤ q := ENNReal.one_le_ofReal.2 hr
  have hσ : 1/2 ≤ σ := hσn e
  have hσ0 : 0 < σ := by linarith
  have ⟨hm,hdev⟩ := clip_deviation_estimate (E.std n e) cap
  change |m| ≤ B at hm
  change |σ-1| ≤ 2*B at hdev
  have hB : 0 ≤ B := lpNorm_nonneg
  have hB' : B ≤ C₂*(n : ℝ)^(-A) := by
    have hn0 : 0 ≤ (n : ℝ) := Nat.cast_nonneg _
    have hh := h₂ e
    rw [ENNReal.ofReal_ofNat] at hh
    have ht := ENNReal.toReal_mono ENNReal.ofReal_ne_top hh
    rwa [ENNReal.toReal_ofReal (by positivity)] at ht
  let f := fun x => x - standardClip ν cap x
  let g := fun x => |x-clip cap x| + 4*B* |x| + 2*B
  have hpt (x : ℝ) : ‖f x‖ ≤ g x := by
    rw [Real.norm_eq_abs]
    change |x - standardClip ν cap x| ≤ _
    rw [standardClip,if_pos (hσn e)]
    change |x - (clip cap x - m)/σ| ≤ _
    have he : x - (clip cap x - m)/σ = (x-clip cap x) + (((σ-1)*clip cap x + m) / σ) := by
      field_simp
      ring
    rw [he]
    change _ ≤ (|x-clip cap x| + 4*B*|x|) + 2*B
    rw [add_assoc]
    refine (abs_add_le _ _).trans (add_le_add le_rfl ?_)
    rw [abs_div,abs_of_pos hσ0,div_le_iff₀ hσ0]
    refine (abs_add_le _ _).trans ?_
    rw [abs_mul]
    have hh : |σ-1| * |clip cap x| ≤ 2*B* |x| :=
      mul_le_mul hdev (abs_clip_le _ _) (abs_nonneg _) (by positivity)
    have hmul : 2*B* |x|+B ≤ (4*B* |x|+2*B)*σ := by
      nlinarith [mul_le_mul_of_nonneg_left hσ (show 0 ≤ 4*B* |x|+2*B by positivity)]
    exact (add_le_add hh hm).trans hmul
  have hfm : AEStronglyMeasurable f ν :=
    (measurable_id.sub (measurable_standardClip ν cap)).aestronglyMeasurable
  have hnorm := eLpNorm_mono_real hfm hpt (p := q)
  change eLpNorm f q ν ≤ eLpNorm ((fun x => ‖((id : ℝ → ℝ)-clip cap) x‖) +
    (4*B) • (fun x => ‖(id : ℝ → ℝ) x‖) + (fun _ => 2*B)) q ν at hnorm
  have hq₀ : q ≠ 0 := (zero_lt_one.trans_le hq).ne'
  have hqt : q ≠ ∞ := ENNReal.ofReal_ne_top
  have hcheck := (eLpNorm_add_le (p := q) (μ := ν)
    (f := (fun x => ‖((id : ℝ → ℝ)-clip cap) x‖) + (4*B) • (fun x => ‖(id : ℝ → ℝ) x‖))
    (g := fun _ => 2*B) hq).trans
      (add_le_add (eLpNorm_add_le hq) le_rfl)
  rw [eLpNorm_const_smul, eLpNorm_norm _ (measurable_id.sub (measurable_clip cap)).aestronglyMeasurable,
    eLpNorm_norm _ aestronglyMeasurable_id, Real.enorm_of_nonneg (by positivity),
    eLpNorm_const' _ hq₀ hqt,Real.enorm_of_nonneg (by positivity),measure_univ,ENNReal.one_rpow,mul_one] at hcheck
  change eLpNorm f q ν ≤ _
  refine hnorm.trans (hcheck.trans ?_)
  have hp1 := h₁ e
  have hp2 := hX n e
  have hpow : 0 ≤ (n:ℝ)^(-A) := Real.rpow_nonneg (Nat.cast_nonneg _) _
  refine (add_le_add (add_le_add hp1 (mul_le_mul'
    (ENNReal.ofReal_le_ofReal (mul_le_mul_of_nonneg_left hB' (by norm_num : (0:ℝ)≤4))) hp2))
    (ENNReal.ofReal_le_ofReal (mul_le_mul_of_nonneg_left hB' (by norm_num : (0:ℝ)≤2)))).trans_eq ?_
  rw [← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_add (by positivity) (by positivity),
    ← ENNReal.ofReal_add (by positivity) (by positivity)]
  congr 1
  ring

def truncateDraw (E : EntryLaws M) (ρ : ℝ) (x : PrimitiveDraw M V n) : PrimitiveDraw M V n :=
  (x.1, fun e => truncEntry E ρ e (x.2 e))

lemma truncateDraw_law (E : EntryLaws M) (ρ : ℝ) (V n : ℕ) :
    MeasurePreserving (truncateDraw E ρ) (drawLaw E V n) (drawLaw (truncated E ρ) V n) := by
  have hT (e : Idx M n) : Measurable (truncEntry E ρ e) := measurable_standardClip _ _
  let T := fun W : Entries M n => fun e => truncEntry E ρ e (W e)
  have hTm : Measurable T := measurable_pi_iff.2 fun e => (hT e).comp (measurable_pi_apply e)
  refine ⟨measurable_id.prodMap hTm, ?_⟩
  unfold drawLaw
  change (((Measure.pi fun _ : Fin n => stdPi V).prod (Univ.prodLaw (E.law n))).map (Prod.map id T)) = _
  rw [← Measure.map_prod_map _ _ measurable_id hTm, Measure.map_id]
  congr 1
  unfold Univ.prodLaw T
  rw [Measure.pi_map_pi (fun e => (hT e).aemeasurable)]
  rfl

lemma truncation_cost (P : PrimitiveProgram M V d) (hs : SmoothPrefix P.encoded K) (c : Fin d → ℝ)
    (E : EntryLaws M) {ρ : ℝ} (hρ : 0 < ρ) {p : ℝ} (hp : 1 ≤ p) (A : ℝ) :
    ∃ C : ℝ, ∀ᶠ n : ℕ in atTop,
      eLpNorm (fun x => traceDistance (matMulOutputs P K c x) (matMulOutputs P K c (truncateDraw E ρ x)))
          (ENNReal.ofReal p) (drawLaw E V n)
        ≤ ENNReal.ofReal (C * (n : ℝ)^(-A)) := by
  let μ := fun n => drawLaw E V n
  let T := fun n (x : PrimitiveDraw M V n) => truncateDraw E ρ x
  have hT (n : ℕ) : MeasurePreserving (T n) (μ n) (drawLaw (truncated E ρ) V n) :=
    truncateDraw_law E ρ V n
  have hDiff : OTilde μ (-A-1) fun n x => maxOpNormDiff x (T n x) := by
    intro p hp ε hε
    obtain ⟨C,hC⟩ := truncEntry_error E hρ hp (A+3)
    refine ⟨(M:ℝ)*max C 0, ?_⟩
    filter_upwards [hC,eventually_ge_atTop (1:ℕ)] with n hn hn₁
    let D (e : Idx M n) (x : PrimitiveDraw M V n) := |x.2 e-(T n x).2 e|
    have hm := (measurable_maxOpNormDiff M V n).comp (measurable_id.prodMk (hT n).measurable)
    have h₀ : (0 : ℝ) < n := by exact_mod_cast (Nat.zero_lt_of_lt hn₁)
    have h₁ : (1 : ℝ) ≤ n := by exact_mod_cast hn₁
    have hD (e : Idx M n) : eLpNorm (D e) (ENNReal.ofReal p) (μ n) ≤
        ENNReal.ofReal (max C 0 * (n : ℝ)^(-(A+3))) := by
      let coord : PrimitiveDraw M V n → ℝ := fun x => x.2 e
      have hc : MeasurePreserving coord (μ n) (E.law n e) :=
        (measurePreserving_eval (fun j => E.law n j) e).comp measurePreserving_snd
      let F : ℝ → ℝ := fun x => x - truncEntry E ρ e x
      have hFm : Measurable F := measurable_id.sub (measurable_standardClip _ _)
      change eLpNorm (fun x => |F (coord x)|) _ _ ≤ _
      have hh := eLpNorm_comp_measurePreserving hFm.aestronglyMeasurable hc (p := ENNReal.ofReal p)
      have he := eLpNorm_norm (F ∘ coord) (hFm.comp hc.measurable).aestronglyMeasurable (p := ENNReal.ofReal p)
        (μ := μ n)
      simp only [Real.norm_eq_abs,Function.comp_apply] at he
      exact he.trans_le (hh.trans_le ((hn e).trans (ENNReal.ofReal_le_ofReal (by gcongr; exact le_max_left _ _))))
    have hpt (x : PrimitiveDraw M V n) : ‖maxOpNormDiff x (T n x)‖ ≤ ∑ e, D e x := by
      rw [Real.norm_of_nonneg (maxOpNormDiff_nonneg _ _)]
      exact maxOpNormDiff_le_entry_sum hn₁ x (T n x)
    have hsum := eLpNorm_mono_real (μ := μ n) (p := ENNReal.ofReal p) hm.aestronglyMeasurable hpt
    change eLpNorm _ _ _ ≤ eLpNorm (fun x => ∑ e, D e x) _ _ at hsum
    have heq : (fun x => ∑ e, D e x) = ∑ e, D e := funext fun x => (Finset.sum_apply x _ _).symm
    rw [heq] at hsum
    refine hsum.trans ((eLpNorm_sum_le (ENNReal.one_le_ofReal.2 hp)).trans
      ((Finset.sum_le_sum fun e _ => hD e).trans ?_))
    rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul, Fintype.card_prod, Fintype.card_prod, Fintype.card_fin, Fintype.card_fin,
      ← ENNReal.ofReal_natCast, ← ENNReal.ofReal_mul (Nat.cast_nonneg _)]
    refine ENNReal.ofReal_le_ofReal ?_
    push_cast
    calc
      _ = ((M:ℝ)*max C 0) * ((n : ℝ)^(2:ℝ) * (n : ℝ)^(-(A+3))) := by
        rw [Real.rpow_two]
        ring
      _ ≤ _ := by
        rw [← Real.rpow_add h₀]
        exact mul_le_mul_of_nonneg_left
          (Real.rpow_le_rpow_of_exponent_le h₁ (by linarith)) (by positivity)
  obtain ⟨C,hC⟩ := endpoint_rate P hs c E (truncated E ρ) μ
    (fun n => MeasurePreserving.id (μ n)) hT (fun _ _ => rfl) hDiff p hp 1 zero_lt_one
  exact ⟨C, hC.mono fun n hn => by simpa only [μ,T,id_eq,show -A - 1 + 1 = -A by ring] using hn⟩

end TensorEngine.Programs.OuterNG.Transcript
