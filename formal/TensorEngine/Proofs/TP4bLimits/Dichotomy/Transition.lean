import TensorEngine.Proofs.TP4bLimits.Dichotomy.ProbeSim

open MeasureTheory ProbabilityTheory Filter Topology
open scoped BigOperators ENNReal

noncomputable section
namespace TensorEngine.TP4bLimits

open Programs.OuterAS
open Programs (CvP)
open Programs.Outer (LawConv CoordPL Vanish momA)
open Limits (PLn PseudoLipschitz)

section Probability

variable {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}

/-- A deterministic convergent sequence converges in probability. -/
private theorem cvp_det {e : ℕ → ℝ} {c : ℝ} (h : Tendsto e atTop (𝓝 c)) :
    CvP μ (fun n _ => e n) c := by
  intro ε hε
  refine tendsto_const_nhds.congr' ?_
  filter_upwards [h.eventually (Metric.ball_mem_nhds c hε)] with n hn
  have he : {_ω : Ω n | ε ≤ |e n - c|} = ∅ := by
    ext ω
    simpa [Real.dist_eq] using hn
  simp [he]

/-- Domination by a variable vanishing in probability. -/
private theorem cvp_zero_of_le {Y Z : ∀ n, Ω n → ℝ} (hZ : CvP μ Z 0)
    (h : ∀ n ω, |Y n ω| ≤ Z n ω) : CvP μ Y 0 :=
  Programs.cvp_zero_of_le_on (G := fun _ => Set.univ) hZ (by simp)
    (Eventually.of_forall fun n ω _ => h n ω)

/-- Cancel a factor whose limit in probability is nonzero. -/
private theorem cvp_of_mul {A X : ∀ n, Ω n → ℝ} {a x : ℝ} (hx : x ≠ 0)
    (hAX : CvP μ (fun n ω => A n ω * X n ω) (a * x)) (hX : CvP μ X x) : CvP μ A a := by
  have hz : CvP μ (fun n ω => |A n ω * X n ω / X n ω - a|) 0 := by
    refine (((hAX.div hX hx).sub (Programs.CvP.const a)).comp (fun t => |t|)
      continuous_abs.continuousAt).congr_lim ?_
    rw [mul_div_cancel_right₀ _ hx, sub_self, abs_zero]
  have hzero : CvP μ (fun n ω => A n ω - a) 0 := by
    refine Programs.cvp_zero_of_le_on (G := fun n => {ω | X n ω ≠ 0}) hz ?_
      (Eventually.of_forall fun n ω hω => ?_)
    · refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds (hX |x| (abs_pos.2 hx))
        (fun _ => zero_le) (fun n => measure_mono fun ω hω => ?_)
      have h0 : X n ω = 0 := not_not.1 hω
      change |x| ≤ |X n ω - x|
      rw [h0, zero_sub, abs_neg]
    · rw [mul_div_cancel_right₀ _ hω]
  exact ((hzero.add (Programs.CvP.const a)).congr fun n ω => sub_add_cancel _ _).congr_lim (zero_add a)

/-- Rows proportional to tested rows through a vanishing relative coefficient have vanishing moments. -/
private theorem cvp_ratio_moment {w e : ∀ n, Ω n → Fin n → ℝ} {X V : ∀ n, Ω n → ℝ} {γ x m : ℝ}
    {q : ℕ} (hq : q ≠ 0) (hx : x ≠ 0)
    (he : ∀ n ω i, e n ω i * X n ω = w n ω i * (V n ω - γ * X n ω))
    (hw : CvP μ (fun n ω => (∑ i, |w n ω i| ^ q) / n) m) (hX : CvP μ X x) (hV : CvP μ V (γ * x)) :
    CvP μ (fun n ω => (∑ i, |e n ω i| ^ q) / n) 0 := by
  have hc : CvP μ (fun n ω => |V n ω - γ * X n ω| ^ q) 0 := by
    refine ((hV.sub ((Programs.CvP.const γ).mul hX)).comp (fun t => |t| ^ q)
      (continuous_abs.pow q).continuousAt).congr_lim ?_
    rw [sub_self, abs_zero, zero_pow hq]
  have hXq : CvP μ (fun n ω => |X n ω| ^ q) (|x| ^ q) :=
    hX.comp (fun t => |t| ^ q) (continuous_abs.pow q).continuousAt
  refine cvp_of_mul (pow_ne_zero q (abs_ne_zero.2 hx)) ?_ hXq
  refine ((hw.mul hc).congr fun n ω => ?_).congr_lim (by rw [mul_zero, zero_mul])
  rw [div_mul_eq_mul_div, div_mul_eq_mul_div, Finset.sum_mul, Finset.sum_mul]
  refine congrArg (fun t : ℝ => t / n) (Finset.sum_congr rfl fun i _ => ?_)
  rw [← mul_pow, ← mul_pow, ← abs_mul, ← abs_mul, he]

end Probability

section Cross

variable {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}
  {kb k jb j : ℕ} {b : ∀ n, Ω n → Fin n → Fin kb → ℝ} {R : ∀ n, Ω n → Fin n → Fin k → ℝ}
  {Φ : (Fin jb → ℝ) → Fin kb → ℝ} {W : (Fin j → ℝ) → Fin k → ℝ}
  {Q : (Fin kb → ℝ) × (Fin k → ℝ) → ℝ} {L : ℝ} {p : ℕ}

/-- Kernel row averages at the rows of a second family converge in mean square with tight moments. -/
private theorem ms_cross (hb : LawConv μ b Φ) (hW : CoordPL W) (hR : LawConv μ R W) (hQ : PLn Q L p) :
    let dev := fun n ω i => (∑ l, Q (b n ω i, R n ω l)) / n - ∫ ξ, Q (b n ω i, W ξ) ∂Programs.stdPi j
    CvP μ (fun n ω => (∑ i, dev n ω i ^ 2) / n) 0 ∧
      ∀ q : ℕ, ∃ C : ℝ, Vanish μ fun n => {ω | C ≤ (∑ i, |dev n ω i| ^ q) / n} := by
  intro dev
  have hF := hQ.integral (μ := Programs.stdPi j) hW.continuous.aestronglyMeasurable
    (hW.integrable_pow (p + 1))
  set LF := |L| * ∫ ξ, (1 + 2 * ‖W ξ‖) ^ p ∂Programs.stdPi j
  set F := fun u : Fin kb → ℝ => ∫ ξ, Q (u, W ξ) ∂Programs.stdPi j
  set A := ∫ ξ, (1 + ‖W ξ‖) ^ (p + 1) ∂Programs.stdPi j
  have hA : 0 ≤ A := integral_nonneg fun _ => by positivity
  set K1 := (|Q 0| + |L|) * (A + 1) + (|F 0| + |LF|)
  have hK1 : 0 ≤ K1 := by positivity
  have hpt (n : ℕ) (ω : Ω n) (hm : momA (p + 1) (R n ω) < A + 1) (i : Fin n) :
      |dev n ω i| ≤ K1 * (1 + ‖b n ω i‖) ^ (p + 1) := by
    have h1 : |(∑ l, Q (b n ω i, R n ω l)) / n| ≤
        (|Q 0| + |L|) * (1 + ‖b n ω i‖) ^ (p + 1) * momA (p + 1) (R n ω) := by
      rw [abs_div, Nat.abs_cast, momA, mul_div_assoc', Finset.mul_sum]
      refine div_le_div_of_nonneg_right ((Finset.abs_sum_le_sum_abs _ _).trans
        (Finset.sum_le_sum fun l _ => ?_)) (Nat.cast_nonneg n)
      refine (hQ.growth _).trans ?_
      rw [mul_assoc, ← mul_pow]
      gcongr
      exact Programs.Outer.one_add_norm_prod_le _ _
    have h2 : |F (b n ω i)| ≤ (|F 0| + |LF|) * (1 + ‖b n ω i‖) ^ (p + 1) := hF.growth _
    calc |dev n ω i| ≤ _ := abs_sub _ _
      _ ≤ (|Q 0| + |L|) * (1 + ‖b n ω i‖) ^ (p + 1) * (A + 1) +
          (|F 0| + |LF|) * (1 + ‖b n ω i‖) ^ (p + 1) :=
        add_le_add (h1.trans (mul_le_mul_of_nonneg_left hm.le (by positivity))) h2
      _ = _ := by ring
  constructor
  · intro ε hε
    set B := ∫ ξ, (1 + ‖Φ ξ‖) ^ (2 * p + 2 + 1) ∂Programs.stdPi jb
    have hB : 0 ≤ B := integral_nonneg fun _ => by positivity
    set ε0 := min 1 (ε / 2)
    have hε0 : 0 < ε0 := lt_min one_pos (by positivity)
    set ρ := 2 * K1 ^ 2 * (B + 1) / ε
    have hρ : 0 ≤ ρ := by positivity
    have htail : K1 ^ 2 * (B + 1) / (1 + ρ) < ε / 2 := by
      rw [div_lt_div_iff₀ (by linarith) (by norm_num)]
      have : ε * ρ = 2 * K1 ^ 2 * (B + 1) := by
        simp only [ρ]
        field_simp
      nlinarith
    refine ((Programs.Outer.unif_lln hW hR hQ ρ ε0 hε0).union
      ((Programs.Outer.CvP.vanish_gt (hR.momA p)).union
        (Programs.Outer.CvP.vanish_gt (hb.momA (2 * p + 2))))).mono fun n ω hω => ?_
    by_contra hnot
    simp only [Set.mem_union, Set.mem_setOf_eq, not_or, not_exists, not_and, not_le] at hnot
    obtain ⟨hI, hm1, hm2⟩ := hnot
    have hα (i : Fin n) : dev n ω i ^ 2 ≤
        ε0 + K1 ^ 2 * ((1 + ‖b n ω i‖) ^ (2 * p + 2 + 1) / (1 + ρ)) := by
      have hw : 0 ≤ K1 ^ 2 * ((1 + ‖b n ω i‖) ^ (2 * p + 2 + 1) / (1 + ρ)) := by positivity
      by_cases hin : ‖b n ω i‖ ≤ ρ
      · have h := hI (b n ω i) hin
        have h1 : ε0 ≤ 1 := min_le_left _ _
        have h0 : dev n ω i ^ 2 ≤ ε0 := by
          rw [← sq_abs]
          nlinarith [abs_nonneg (dev n ω i)]
        linarith
      · have hsq : dev n ω i ^ 2 ≤ K1 ^ 2 * (1 + ‖b n ω i‖) ^ (2 * p + 2) := by
          rw [← sq_abs, show 2 * p + 2 = (p + 1) * 2 by ring, pow_mul, ← mul_pow]
          exact pow_le_pow_left₀ (abs_nonneg _) (hpt n ω hm1 i) 2
        have hw' := Programs.Outer.tail_weight hρ (not_le.1 hin) (2 * p + 1)
        have : K1 ^ 2 * (1 + ‖b n ω i‖) ^ (2 * p + 2) ≤
            K1 ^ 2 * ((1 + ‖b n ω i‖) ^ (2 * p + 2 + 1) / (1 + ρ)) :=
          mul_le_mul_of_nonneg_left hw' (by positivity)
        linarith
    have hms : (∑ i, dev n ω i ^ 2) / n < ε := by
      refine (div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ => hα i)
        (Nat.cast_nonneg n)).trans_lt ?_
      rw [Finset.sum_add_distrib, add_div]
      have hc := Programs.Outer.avg_const_le (n := n) hε0.le
      have he : (∑ i, K1 ^ 2 * ((1 + ‖b n ω i‖) ^ (2 * p + 2 + 1) / (1 + ρ))) / n =
          K1 ^ 2 * momA (2 * p + 2 + 1) (b n ω) / (1 + ρ) := by
        rw [← Finset.mul_sum, ← Finset.sum_div, momA]
        ring
      rw [he]
      have : K1 ^ 2 * momA (2 * p + 2 + 1) (b n ω) / (1 + ρ) ≤ K1 ^ 2 * (B + 1) / (1 + ρ) := by
        gcongr
      have : ε0 ≤ ε / 2 := min_le_right _ _
      linarith
    have hge : ε ≤ |(∑ i, dev n ω i ^ 2) / n - 0| := hω
    rw [sub_zero, abs_of_nonneg (by positivity)] at hge
    exact absurd hge (not_le.2 hms)
  · intro q
    set B := ∫ ξ, (1 + ‖Φ ξ‖) ^ ((p + 1) * q + 1) ∂Programs.stdPi jb
    refine ⟨K1 ^ q * (B + 1) + 1, ((Programs.Outer.CvP.vanish_gt (hR.momA p)).union
      (Programs.Outer.CvP.vanish_gt (hb.momA ((p + 1) * q)))).mono fun n ω hω => ?_⟩
    by_contra hnot
    simp only [Set.mem_union, Set.mem_setOf_eq, not_or, not_le] at hnot
    obtain ⟨hm1, hm2⟩ := hnot
    have hle : (∑ i, |dev n ω i| ^ q) / n ≤ K1 ^ q * momA ((p + 1) * q + 1) (b n ω) := by
      rw [momA, mul_div_assoc', Finset.mul_sum]
      refine div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ => ?_) (Nat.cast_nonneg n)
      have h1 : (1 : ℝ) ≤ 1 + ‖b n ω i‖ := by linarith [norm_nonneg (b n ω i)]
      calc |dev n ω i| ^ q ≤ (K1 * (1 + ‖b n ω i‖) ^ (p + 1)) ^ q :=
            pow_le_pow_left₀ (abs_nonneg _) (hpt n ω hm1 i) q
        _ = K1 ^ q * (1 + ‖b n ω i‖) ^ ((p + 1) * q) := by rw [mul_pow, ← pow_mul]
        _ ≤ _ := mul_le_mul_of_nonneg_left (pow_le_pow_right₀ h1 (Nat.le_succ _)) (by positivity)
    have hlt : K1 ^ q * momA ((p + 1) * q + 1) (b n ω) ≤ K1 ^ q * (B + 1) :=
      mul_le_mul_of_nonneg_left hm2.le (by positivity)
    have hC : K1 ^ q * (B + 1) + 1 ≤ (∑ i, |dev n ω i| ^ q) / n := hω
    linarith

end Cross

variable {H d B : ℕ}

namespace Experiment

variable (E : Experiment H d B) (p : AbcdParam (H+1))

open private fieldCov from TensorEngine.Proofs.TP4bLimits.NT.Limit

open private initial_pair_ae probe_pre_marginal from TensorEngine.Proofs.TP4bLimits.Dichotomy.Regimes

/-- The readout coordinate is the scaled upstream derivative of the last hidden layer. -/
private theorem back_coord (a : Fin B) (l : Fin (H+1)) {n : ℕ} (hn : 0 < n) (z : Draw H d n) (i : Fin n) :
    (if l = Fin.last H then z.1 i (Fin.last d)
      else (n : ℝ)^p.outInit * upstream E.φ E.data (initial p z) (H-l.val) a i) =
      (n : ℝ)^p.outInit * upstream E.φ E.data (initial p z) (H-l.val) a i := by
  split_ifs with h
  · subst h
    have hp : (0 : ℝ) < n := Nat.cast_pos.mpr hn
    rw [Fin.val_last, Nat.sub_self]
    change _ = (n : ℝ)^p.outInit * ((n : ℝ)^(-p.outInit) * z.1 i (Fin.last d))
    rw [← mul_assoc, ← Real.rpow_add hp, add_neg_cancel, Real.rpow_zero, one_mul]
  · rfl

/-- The upstream normal behind a hidden layer carries the slope energies of the later layers. -/
private theorem reverse_marginal (a : Fin B) (k : Fin H) :
    ∃ r : Fin (H+1), r.val = H-(k.val+1) ∧
      (NT.normal (fieldCov (T := 0) E.φ E.data 1 (.inr r))).map (fun y => y (0,a)) =
        (gaussianReal 0 1).map
          (fun u => Real.sqrt (∏ j ∈ Finset.Icc (k.val+2) H, E.slopeEnergy a j) * u) := by
  classical
  by_cases hk : k.val+1 = H
  · refine ⟨⟨0, Nat.succ_pos H⟩, by simp [hk], ?_⟩
    let X : Matrix (NT.Site 0 B) (Fin 1) ℝ := fun _ _ => 1
    have he : fieldCov (T := 0) E.φ E.data 1 (.inr (⟨0, Nat.succ_pos H⟩ : Fin (H+1))) =
        X * X.transpose := by
      ext i j
      simp only [Matrix.mul_apply, Matrix.transpose_apply]
      simp [fieldCov, NT.decayCov, X]
    rw [he, probe_normal_coord (Blocks.posSemidef_mul_transpose X)]
    simp only [Matrix.mul_apply, Matrix.transpose_apply]
    simp [X, Finset.Icc_eq_empty_of_lt (show H < k.val+2 by omega)]
  · have hlt : k.val+2 ≤ H := by
      have := k.isLt
      omega
    let t := H-(k.val+2)
    let K := NT.second (NT.backLaw H 0 E.φ E.data 1 t)
    have ht : t+1 < H+1 := by
      dsimp only [t]
      omega
    refine ⟨⟨t+1, ht⟩, by dsimp only [t]; omega, ?_⟩
    have he : fieldCov (T := 0) E.φ E.data 1 (.inr (⟨t+1, ht⟩ : Fin (H+1))) = K := by
      ext i j
      simp [fieldCov, K, NT.decayCov]
    have hv : K (0,a) (0,a) = ∏ j ∈ Finset.Icc (k.val+2) H, E.slopeEnergy a j := by
      simpa only [K, NT.second, pow_two] using E.backLaw_probe_second a (k.val+2) hlt
    rw [he, probe_normal_coord (E.initial_back_psd a t (Nat.sub_le _ _))]
    exact congrArg (fun s => (gaussianReal 0 1).map (fun y => Real.sqrt s * y)) hv

/-- A hidden preactivation and its scaled upstream derivative are independent centered normals. -/
private theorem init_pair_law (hi : p.InitStable) (a : Fin B) (k : Fin H) (f : Rows 2 → ℝ)
    (hf : Blocks.PLx f) :
    ∀ᵐ z ∂widthLaw H d, Tendsto (fun n : ℕ =>
      (∑ i, f ![preact E.φ E.data (initial p (z n)) (k.val+1) a i,
        (n : ℝ)^p.outInit * upstream E.φ E.data (initial p (z n)) (H-(k.val+1)) a i]) / n) atTop
      (𝓝 (∫ w, f ![E.initDeviation a (k.val+1) * w 0,
        Real.sqrt (∏ m ∈ Finset.Icc (k.val+2) H, E.slopeEnergy a m) * w 1] ∂Programs.stdPi 2)) := by
  classical
  obtain ⟨r, hr, hν⟩ := E.reverse_marginal a k
  let b : NT.Site 0 B := (0,a)
  let σ := E.initDeviation a (k.val+1)
  let τ := Real.sqrt (∏ m ∈ Finset.Icc (k.val+2) H, E.slopeEnergy a m)
  let μ := NT.preLaw 0 E.φ E.data 1 (k.val+1)
  let ν := NT.normal (fieldCov (T := 0) E.φ E.data 1 (.inr r))
  let N := gaussianReal 0 1
  haveI : IsFiniteMeasure μ := Measure.isFiniteMeasure_map _ _
  haveI : IsFiniteMeasure ν := Measure.isFiniteMeasure_map _ _
  have hμ : μ.map (fun v => v b) = N.map (fun y => σ * y) := probe_pre_marginal E (k.val+1) b
  let g (x : ℝ × ℝ) := f ![x.1, x.2]
  obtain ⟨_, _, hpl⟩ := hf
  have hg : Measurable g := hpl.continuous.measurable.comp (measurable_pi_iff.2 fun j => by
    fin_cases j
    · exact measurable_fst
    · exact measurable_snd)
  let ev (xy : NT.SiteValues 0 B × NT.SiteValues 0 B) : ℝ × ℝ := (xy.1 b, xy.2 b)
  let sc (x : ℝ × ℝ) : ℝ × ℝ := (σ * x.1, τ * x.2)
  have hev : Measurable ev := ((measurable_pi_apply b).comp measurable_fst).prodMk
    ((measurable_pi_apply b).comp measurable_snd)
  have hsc : Measurable sc := (measurable_fst.const_mul σ).prodMk (measurable_snd.const_mul τ)
  have hlaw : (μ.prod ν).map ev = (N.prod N).map sc := by
    have h₁ := Measure.map_prod_map μ ν (measurable_pi_apply b) (measurable_pi_apply b)
    have h₂ := Measure.map_prod_map N N (measurable_const_mul σ) (measurable_const_mul τ)
    exact h₁.symm.trans ((congrArg₂ Measure.prod hμ hν).trans h₂)
  have hlim : (∫ xy, f ![xy.1 b, xy.2 b] ∂μ.prod ν) = ∫ w, f ![σ * w 0, τ * w 1] ∂Programs.stdPi 2 := by
    calc
      _ = ∫ x, g x ∂(μ.prod ν).map ev := (integral_map hev.aemeasurable hg.aestronglyMeasurable).symm
      _ = ∫ x, g (sc x) ∂N.prod N := by
        rw [hlaw]
        exact integral_map hsc.aemeasurable hg.aestronglyMeasurable
      _ = _ := ((measurePreserving_finTwoArrow N).integral_comp' (fun x => g (sc x))).symm
  have hp := initial_pair_ae E p hi a k.succ r f ⟨_, _, hpl⟩
  rw [← hlim]
  filter_upwards [hp] with z hz
  simpa only [Fin.val_succ, hr] using hz

open private probe_replay_forward probe_replay_reverse probeQueryMatrix ProbeRest probeJoin
  probe_join_law probe_operands_measurable probeSquareRow probeDirection probeReverseResponse
  from TensorEngine.Proofs.TP4bLimits.Dichotomy.ProbeSim

section Replay

variable {n : ℕ} (a : Fin B) (k : Fin H)

/-- Initial weights away from the reused matrix ignore its entries. -/
private theorem join_off (r : ProbeRest d n k) (A C : Fin n × Fin n → ℝ) (j : Fin H) (hj : j ≠ k)
    (i s : Fin n) :
    initial p (probeJoin k r A) (.middle j i s) = initial p (probeJoin k r C) (.middle j i s) := by
  simp [initial, Edge.noise, probeJoin, Programs.Univ.join, hj]

/-- The reused initial matrix is the scaled inserted block. -/
private theorem join_cut (r : ProbeRest d n k) (A : Fin n × Fin n → ℝ) (i j : Fin n) :
    initial p (probeJoin k r A) (.middle k i j) =
      (n : ℝ)^(-(p.a k.succ.castSucc + p.b k.succ.castSucc)) * A (i,j) := by
  simp [initial, Edge.noise, Edge.layer, probeJoin, Programs.Univ.join]

/-- The forward pass below the reused matrix ignores its entries. -/
private theorem join_prefix (r : ProbeRest d n k) (A C : Fin n × Fin n → ℝ) :
    preact E.φ E.data (initial p (probeJoin k r A)) k.val a =
      preact E.φ E.data (initial p (probeJoin k r C)) k.val a :=
  E.preact_congr_prefix k.val a (fun _ _ => rfl)
    (fun j hj => join_off p k r A C j (fun h => (Nat.ne_of_lt hj) (congrArg Fin.val h)))

/-- The new preactivation is the first query scaled by the incoming norm. -/
private theorem join_forward (r : ProbeRest d n k) (A : Fin n × Fin n → ℝ) (i : Fin n) :
    preact E.φ E.data (initial p (probeJoin k r A)) (k.val+1) a i =
      (n : ℝ)^(-(p.a k.succ.castSucc + p.b k.succ.castSucc)) *
        Real.sqrt (∑ j, E.feature true k.castSucc (initial p (probeJoin k r 0)) j a ^ 2) *
        Soundness.rowLin (probeDirection E p a k r) A i := by
  let x (j : Fin n) := E.feature true k.castSucc (initial p (probeJoin k r 0)) j a
  let c := (n : ℝ)^(-(p.a k.succ.castSucc + p.b k.succ.castSucc))
  simp only [preact, dif_pos k.isLt, Ops.linear_apply, mul_one, join_cut, E.join_prefix p a k r A 0]
  change (∑ j, (c * A (i,j)) * x j) = c * Real.sqrt (∑ j, x j ^ 2) * ∑ j, A (i,j) * Soundness.unitDir x j
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun j _ => ?_
  have hx : x j = Real.sqrt (∑ j, x j ^ 2) * Soundness.unitDir x j := Soundness.eq_sqrt_mul_unitDir x j
  linear_combination (c * A (i,j)) * hx

/-- Matching the first query replays the forward pass and the later upstream rows. -/
private theorem join_replay (r : ProbeRest d n k) {A C : Fin n × Fin n → ℝ}
    (h : Soundness.rowLin (probeDirection E p a k r) A = Soundness.rowLin (probeDirection E p a k r) C) :
    (∀ t, preact E.φ E.data (initial p (probeJoin k r A)) t a =
      preact E.φ E.data (initial p (probeJoin k r C)) t a) ∧
    upstream E.φ E.data (initial p (probeJoin k r A)) (H-(k.val+1)) a =
      upstream E.φ E.data (initial p (probeJoin k r C)) (H-(k.val+1)) a := by
  have hf : preact E.φ E.data (initial p (probeJoin k r A)) (k.val+1) a =
      preact E.φ E.data (initial p (probeJoin k r C)) (k.val+1) a := by
    funext i
    rw [E.join_forward, E.join_forward, h]
  have hpre := probe_replay_forward E a k (fun _ _ => rfl) (join_off p k r A C) hf
  refine ⟨hpre, probe_replay_reverse E a k (fun _ => rfl) (join_off p k r A C) hpre (H-(k.val+1))
    (fun h => ?_)⟩
  have := k.isLt
  omega

/-- The earlier upstream row is the second query scaled by the initialization. -/
private theorem join_reverse (r : ProbeRest d n k) (A : Fin n × Fin n → ℝ) (i : Fin n) :
    upstream E.φ E.data (initial p (probeJoin k r A)) (H-k.val) a i =
      (n : ℝ)^(-(p.a k.succ.castSucc + p.b k.succ.castSucc)) * Soundness.colLin
        (sensitivity E.φ E.data (initial p (probeJoin k r A)) (k.val+1) a) A i := by
  have hk := k.isLt
  have hrev : H-k.val = (H-(k.val+1))+1 := by omega
  have hidx : (⟨H-1-(H-(k.val+1)), by omega⟩ : Fin H) = k := Fin.ext (by
    dsimp only
    omega)
  simp only [hrev, upstream, dif_pos (show H-(k.val+1) < H by omega), Ops.linearT_apply,
    mul_one, hidx, join_cut, show H-(H-(k.val+1)) = k.val+1 by omega,
    Soundness.colLin, LinearMap.coe_mk, AddHom.coe_mk]
  change (∑ j, _) = _ * ∑ j, _
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun j _ => ?_
  change (_ * _) * (_ * _) = _ * (_ * (_ * _))
  ring

/-- The cut matrix answers the first query with the prescribed response. -/
private theorem cut_first (u g : Rows n) (hu : ∑ j, u j ^ 2 = 1) :
    Soundness.rowLin u (probeQueryMatrix u g 0 0) = g := by
  funext i
  change (∑ j, (g i * u j + (0 / ∑ l, (0 : Rows n) l ^ 2) * Soundness.perp u 0 j) * u j) = g i
  calc
    _ = g i * ∑ j, u j ^ 2 := by
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun j _ => by ring
    _ = g i := by rw [hu, mul_one]

/-- The draw whose reused matrix answers only the first query. -/
private def cutDraw (s : ProbeRest d n k × Rows n) : Draw H d n :=
  probeJoin k s.1 (probeQueryMatrix (probeDirection E p a k s.1) s.2 0 0)

/-- Removing and reinserting the reused matrix recovers the draw. -/
private theorem join_split (z : Draw H d n) :
    probeJoin k (z.1, fun j => z.2 j.val) (fun ij => z.2 (k,ij)) = z := by
  refine Prod.ext rfl ?_
  funext ⟨j,i,b⟩
  by_cases h : j = k <;> simp [probeJoin, Programs.Univ.join, h]

end Replay

end Experiment

end TensorEngine.TP4bLimits
