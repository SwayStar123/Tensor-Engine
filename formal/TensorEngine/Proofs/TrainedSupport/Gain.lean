/- A trained gain need not retain its sign. Opposite leading gradient histories
   give opposite limiting displacements even if individual updates can cross zero. -/
import TensorEngine.Proofs.TrainedSupport.Rays

open Filter Topology Finset

noncomputable section

namespace TensorEngine.Programs.AdamNet.Net

open AdamMlp

/-- Along a ray at infinity only, the leading Adam direction is epsilon-free.
    One nonzero first entry keeps *every* prefix away from the zero history. -/
private lemma adS_at_infty {c : Cfg} (hb : 0 < c.β₂) (hb' : c.β₂ < 1)
    {s : ℕ} {u : Fin (s+1) → ℝ} (hu : u 0 ≠ 0) {g : ℝ → Fin (s+1) → ℝ}
    (hg : ∀ i, Tendsto (fun r => g r i / r^2) atTop (𝓝 (u i))) :
    Tendsto (fun r => adS c (g r)) atTop (𝓝 (adS { c with ε := 0 } u)) := by
  let d := wd c (s+1)
  let a := wa c (s+1)
  have hp : 0 < ∑ i, d i * u i ^ 2 := sum_pos'
    (fun i _ => mul_nonneg (wd_pos hb hb' i).le (sq_nonneg _))
    ⟨0, mem_univ _, mul_pos (wd_pos hb hb' _) (sq_pos_of_ne_zero hu)⟩
  have he : Tendsto (fun r : ℝ => c.ε / r^2) atTop (𝓝 0) :=
    tendsto_const_nhds.div_atTop (tendsto_pow_atTop two_ne_zero)
  have hn := tendsto_finsetSum univ fun i _ => (hg i).const_mul (a i)
  have hd := (tendsto_finsetSum univ fun i _ => ((hg i).pow 2).const_mul (d i)).sqrt.add he
  have h := (hn.div hd (by simpa using (Real.sqrt_pos.mpr hp).ne')).const_mul
    (1 / (1 - c.β₁ ^ (s+1)))
  rw [adS_eq_ratio]
  refine h.congr' ?_
  filter_upwards [eventually_gt_atTop (0 : ℝ)] with r hr
  rw [← AttentionAdam.adS_scale c (sq_pos_of_pos hr) (g r), adS_eq_ratio]
  rfl

variable {Tag Mat Vec : Type} [Fintype Tag] [Fintype Vec] [Fintype Mat]
  {net : Net Tag Mat Vec} {T t : ℕ} {v : Vec}

def gradR (net : Net Tag Mat Vec) (T : ℕ) (v : Vec) (t : ℕ) (ξ : net.Noise T) :=
  net.vOuterR (net.raw T ξ) (net.regR T ξ) v t

private lemma gain_limit (hp : net.Poly) {c : ℝ} (hv : net.vinit v = some c)
    {p : ℝ → net.Noise T} {u : ℕ → ℝ} (hu : u 0 ≠ 0)
    (hg : ∀ s < t, Tendsto (fun r => net.gradR T v s (p r) / r^2) atTop (𝓝 (u s))) :
    Tendsto (fun r => net.productRow T t (.vpar v) (p r)) atTop
      (𝓝 (c - net.vlr v * accUpd (net.acfg 0) t u)) := by
  have h (r : ℝ) : net.productRow T t (.vpar v) (p r) = c - net.vlr v *
      ∑ s : Fin t, adS (net.acfg (net.veps v)) (fun i : Fin (s+1) => net.gradR T v i (p r)) := by
    change net.vparR (net.raw T (p r)) (net.regR T (p r)) v t = _
    rw [vparR_eq, initR, hv]
    rfl
  simp_rw [h]
  refine tendsto_const_nhds.sub (Tendsto.const_mul _ (tendsto_finsetSum univ fun s _ => ?_))
  exact adS_at_infty (c := net.acfg (net.veps v)) hp.β₂pos hp.β₂lt (s := s)
    (u := fun i => u i) hu (g := fun r i => net.gradR T v i (p r))
    (fun i => hg i (lt_of_le_of_lt (Nat.lt_succ_iff.mp i.isLt) s.isLt))

/-- The two limiting gains sum to twice their initialization. No restriction on learning rates. -/
theorem gain_pair (hp : net.Poly) {c : ℝ} (hv : net.vinit v = some c)
    {p q : ℝ → net.Noise T} {u : ℕ → ℝ} (hu : u 0 ≠ 0)
    (hg : ∀ s < t, Tendsto (fun r => net.gradR T v s (p r) / r^2) atTop (𝓝 (u s)))
    (hg' : ∀ s < t, Tendsto (fun r => net.gradR T v s (q r) / r^2) atTop (𝓝 (-u s))) :
    ∃ b d, b + d = 2 * c ∧
      Tendsto (fun r => net.productRow T t (.vpar v) (p r)) atTop (𝓝 b) ∧
      Tendsto (fun r => net.productRow T t (.vpar v) (q r)) atTop (𝓝 d) := by
  refine ⟨_, _, ?_, gain_limit hp hv hu hg,
    gain_limit hp hv (u := fun s => -u s) (neg_ne_zero.mpr hu) hg'⟩
  simp only [accUpd, adS_neg, sum_neg_distrib]
  ring

/-- RMS gains are uniformly bounded. Thus bounded or sublinear cotangents
    cannot produce a linear contribution along an innovation ray. -/
lemma Slope.gain (hp : net.Poly) {c : ℝ} (hv : net.vinit v = some c)
    {p : ℝ → net.Noise T} {f : ℝ → ℝ} (hf : Slope f 0) (t : ℕ) :
    Slope (fun r => net.productRow T t (.vpar v) (p r) * f r) 0 := by
  obtain ⟨B, hb⟩ := vec_move hp T t v
  have h : Tendsto (fun r => (B + |c|) * ‖f r / r‖) atTop (𝓝 0) := by
    simpa using (Tendsto.norm hf).const_mul (B + |c|)
  refine squeeze_zero_norm' (Eventually.of_forall fun r => ?_) h
  rw [mul_div_assoc, norm_mul, Real.norm_eq_abs]
  refine mul_le_mul_of_nonneg_right ?_ (norm_nonneg _)
  have := hb (p r)
  rw [initR, hv] at this
  exact sub_le_iff_le_add.mp ((abs_sub_abs_le_abs_sub _ _).trans this)

end TensorEngine.Programs.AdamNet.Net
