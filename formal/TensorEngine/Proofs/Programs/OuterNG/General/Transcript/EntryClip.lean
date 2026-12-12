import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.History
import TensorEngine.Proofs.Programs.OuterNG.General.Reduce
import Mathlib.MeasureTheory.Function.LpSeminorm.LpNorm

/-! Clipping and restandardization of individual entry distributions. -/

open MeasureTheory ProbabilityTheory Filter
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.OuterNG.Transcript

open OuterAS OuterRate

variable {M V d n K : ℕ}

def clip (cap x : ℝ) : ℝ := if |x| ≤ cap then x else 0

def clipMean (ν : Measure ℝ) (cap : ℝ) : ℝ := ∫ x, clip cap x ∂ν

def clipDeviation (ν : Measure ℝ) (cap : ℝ) : ℝ :=
  Real.sqrt (∫ x, (clip cap x - clipMean ν cap)^2 ∂ν)

def standardClip (ν : Measure ℝ) (cap x : ℝ) : ℝ :=
  if 1 / 2 ≤ clipDeviation ν cap then (clip cap x - clipMean ν cap) / clipDeviation ν cap else x

def truncEntry (E : EntryLaws M) (ρ : ℝ) (e : Idx M n) : ℝ → ℝ :=
  standardClip (E.law n e) ((n : ℝ)^ρ / 4)

lemma measurable_clip (cap : ℝ) : Measurable (clip cap) :=
  measurable_id.indicator (measurableSet_le measurable_id.abs measurable_const)

lemma abs_clip_le (cap x : ℝ) : |clip cap x| ≤ |x| := by
  by_cases h : |x| ≤ cap <;> simp [clip,h]

lemma abs_clip_le_cap {cap : ℝ} (hcap : 0 ≤ cap) (x : ℝ) : |clip cap x| ≤ cap := by
  by_cases h : |x| ≤ cap <;> simp [clip,h,hcap]

lemma clip_lp_two {ν : Measure ℝ} (h : Univ.Std ν) (cap : ℝ) : MemLp (clip cap) 2 ν :=
  ((memLp_two_iff_integrable_sq aestronglyMeasurable_id).2 h.int).of_le
    (measurable_clip cap).aestronglyMeasurable
    (ae_of_all _ fun x => by simpa only [Real.norm_eq_abs,id_eq] using abs_clip_le cap x)

lemma measurable_standardClip (ν : Measure ℝ) (cap : ℝ) : Measurable (standardClip ν cap) := by
  change Measurable (fun x => standardClip ν cap x)
  by_cases h : 1 / 2 ≤ clipDeviation ν cap
  · simp only [standardClip,h,if_true]
    exact ((measurable_clip cap).sub_const _).div_const _
  · simp only [standardClip,if_neg h]
    exact measurable_id

lemma abs_clipMean_le_two {ν : Measure ℝ} (h : Univ.Std ν) (cap : ℝ) :
    |clipMean ν cap| ≤ 2 := by
  haveI := h.prob
  have hi := (clip_lp_two h cap).integrable (by norm_num : (1 : ℝ≥0∞) ≤ 2)
  have hh : ∀ x : ℝ, |clip cap x| ≤ 1 + x^2 := by
    intro x
    refine (abs_clip_le _ _).trans ?_
    rw [← sq_abs]
    nlinarith [sq_nonneg (|x| - 1/2)]
  calc
    |clipMean ν cap| ≤ ∫ x, |clip cap x| ∂ν := abs_integral_le_integral_abs
    _ ≤ ∫ x : ℝ, 1 + x^2 ∂ν := integral_mono hi.abs ((integrable_const _).add h.int) hh
    _ = 2 := by rw [integral_add (integrable_const _) h.int, integral_const, probReal_univ, one_smul, h.var]; norm_num

private lemma abs_standardClip_bound {ν : Measure ℝ} (h : Univ.Std ν) (cap x : ℝ) :
    |standardClip ν cap x| ≤ 6 * max |x| 1 := by
  have hMax1 : 1 ≤ max |x| 1 := le_max_right _ _
  have hMaxx : |x| ≤ max |x| 1 := le_max_left _ _
  by_cases hs : 1/2 ≤ clipDeviation ν cap
  · have hs0 : 0 < clipDeviation ν cap := by linarith
    rw [standardClip,if_pos hs,abs_div,abs_of_pos hs0, div_le_iff₀ hs0]
    have hbound := (abs_sub (clip cap x) (clipMean ν cap)).trans
      (add_le_add (abs_clip_le _ _) (abs_clipMean_le_two h cap))
    nlinarith [mul_le_mul_of_nonneg_left hs (show 0 ≤ 6 * max |x| 1 by positivity)]
  · rw [standardClip,if_neg hs]
    linarith


lemma std_truncEntry (E : EntryLaws M) (ρ : ℝ) (e : Idx M n) :
    Univ.Std ((E.law n e).map (truncEntry E ρ e)) := by
  let ν := E.law n e
  let cap := (n : ℝ)^ρ / 4
  have hstd := E.std n e
  change Univ.Std (ν.map (standardClip ν cap))
  have hμ : IsProbabilityMeasure ν := hstd.prob
  by_cases hs : 1 / 2 ≤ clipDeviation ν cap
  · let σ := clipDeviation ν cap
    let m := clipMean ν cap
    let g := fun x => clip cap x - m
    have hg : MemLp g 2 ν := (clip_lp_two hstd cap).sub (memLp_const m)
    have hσ : 0 < σ := by dsimp [σ]; linarith
    have hσ2 : σ^2 = ∫ x, g x^2 ∂ν := Real.sq_sqrt (integral_nonneg fun x => sq_nonneg _)
    let T := fun x => g x / σ
    have ht : standardClip ν cap = T := by
      funext x
      simp only [standardClip, if_pos hs, T,g,m,σ]
    have hT : Measurable T := ((measurable_clip cap).sub_const m).div_const σ
    have hTlp : MemLp T 2 ν := by
      have hh := hg.const_smul σ⁻¹
      simpa only [T,Pi.smul_def,smul_eq_mul,div_eq_mul_inv,mul_comm] using hh
    have hzero : ∫ x, g x ∂ν = 0 := by
      unfold g
      rw [integral_sub ((clip_lp_two hstd cap).integrable (by norm_num : (1:ℝ≥0∞) ≤ 2))
        (integrable_const _), integral_const,probReal_univ,one_smul]
      exact sub_self _
    rw [ht]
    refine ⟨(Measure.isProbabilityMeasure_map_iff hT.aemeasurable).2 hμ, ?_, ?_, ?_⟩
    · exact (integrable_map_measure ((measurable_id.pow_const _).aestronglyMeasurable) hT.aemeasurable).2 hTlp.integrable_sq
    · change (∫ x, id x ∂ν.map T) = 0
      rw [integral_map hT.aemeasurable aestronglyMeasurable_id]
      change (∫ x, g x / σ ∂ν) = _
      rw [integral_div,hzero,zero_div]
    · have hf : Measurable fun x : ℝ => x^2 := measurable_id.pow_const 2
      rw [integral_map hT.aemeasurable hf.aestronglyMeasurable]
      simp_rw [T,div_pow,integral_div,← hσ2,div_self (pow_ne_zero _ hσ.ne')]
  · have ht : standardClip ν cap = id := by funext x; simp only [standardClip,if_neg hs,id_eq]
    rw [ht,Measure.map_id]
    exact hstd

lemma moments_truncEntry (E : EntryLaws M) (ρ : ℝ) :
    ∃ m : ℕ → ℝ, ∀ n e, Univ.InClass m ((E.law n e).map (truncEntry E ρ e)) := by
  obtain ⟨m, hm⟩ := E.moments
  refine ⟨fun k => (6 : ℝ)^k * (m k+1),fun n e => ?_⟩
  let ν := E.law n e
  let cap := (n : ℝ)^ρ / 4
  let T := standardClip ν cap
  have hT : Measurable T := measurable_standardClip ν cap
  have h := std_truncEntry E ρ e
  refine ⟨h.prob,h.mean,h.var.le,fun k => ?_⟩
  have hbound (x : ℝ) : |T x|^k ≤ (6 : ℝ)^k * (|x|^k+1) := by
    refine (pow_le_pow_left₀ (abs_nonneg _) (abs_standardClip_bound (E.std n e) cap x) k).trans ?_
    rw [mul_pow]
    refine mul_le_mul_of_nonneg_left ?_ (by positivity)
    rcases le_total |x| 1 with h | h
    · rw [max_eq_right h,one_pow]
      linarith [pow_nonneg (abs_nonneg x) k]
    · rw [max_eq_left h]
      linarith
  have hI : Integrable (fun x => (6 : ℝ)^k * (|x|^k+1)) ν :=
    (((hm n e).mom k).1.add (integrable_const _)).const_mul _
  have hf : Measurable fun x : ℝ => |x|^k := measurable_id.abs.pow_const k
  have hIT : Integrable (fun x => |T x|^k) ν := hI.mono' (hf.comp hT).aestronglyMeasurable
    (ae_of_all _ fun x => by rw [Real.norm_of_nonneg (pow_nonneg (abs_nonneg _) _)]; exact hbound x)
  change Integrable (fun x => |x|^k) (ν.map T) ∧ (∫ x, |x|^k ∂ν.map T) ≤ _
  refine ⟨(integrable_map_measure hf.aestronglyMeasurable hT.aemeasurable).2 hIT, ?_⟩
  rw [integral_map hT.aemeasurable hf.aestronglyMeasurable]
  refine (integral_mono hIT hI hbound).trans ?_
  rw [integral_const_mul,integral_add ((hm n e).mom k).1 (integrable_const _),
    integral_const,probReal_univ,one_smul]
  gcongr
  exact ((hm n e).mom k).2

def truncated (E : EntryLaws M) (ρ : ℝ) : EntryLaws M where
  law n e := (E.law n e).map (truncEntry E ρ e)
  std _ e := std_truncEntry E ρ e
  moments := moments_truncEntry E ρ

end TensorEngine.Programs.OuterNG.Transcript
