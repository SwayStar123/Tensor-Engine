/- Non-vacuity on the three-matrix SwiGLU of ProductWitness. Even after
   warmup and decay, simultaneous initial tails still give a strict lower
   bound at the two unit probes. This is not a CE/residual support proof. -/
import TensorEngine.Proofs.AdamNet.GaugeLimit
import TensorEngine.Proofs.AdamNet.ProductWitness

open MeasureTheory Filter Finset

noncomputable section

namespace TensorEngine.Programs.AdamNet

open GenX

private lemma offset_bound (c : AdamMlp.Cfg) (s : Clock) (η : ℝ)
    (h₂ : 0 < c.β₂) (h₂' : c.β₂ < 1) (hε : 0 < c.ε) (t : ℕ) :
    ∃ B, ∀ g, |s.offset η c g t| ≤ B := by
  induction t with
  | zero => exact ⟨0, fun g => by simp [Clock.offset]⟩
  | succ t ih =>
    obtain ⟨A,hA⟩ := ih
    obtain ⟨B,_,hB⟩ := AdamMlp.adS_bound h₂ h₂' hε (t+1)
    refine ⟨|s.keep η t| * A + |s.rate t| * B, fun g => ?_⟩
    rw [Clock.offset]
    refine (abs_add_le _ _).trans ?_
    rw [abs_mul, abs_mul]
    exact add_le_add (mul_le_mul_of_nonneg_left (hA g) (abs_nonneg _))
      (mul_le_mul_of_nonneg_left (hB _) (abs_nonneg _))

namespace Net

variable {Tag Mat Vec : Type} [Fintype Tag] [Fintype Vec] [Fintype Mat]
  {net : Net Tag Mat Vec} (s : Schedule Mat Vec) (hp : net.Poly)

include hp

private lemma unit_lower (T t : ℕ) (k : Mat) :
    ∃ B : ℝ, ∀ {n : ℕ} (W : Idx (net.nMat T) n → ℝ) (i : Fin n),
      let X := net.W0 T W k
      let Y := (net.executedW s T W t).W k
      let D := (s.mat k).retain (net.mlr k) t
      let a := 1 / Real.sqrt n
      D * Ops.linear a X 1 i - B ≤ Ops.linear a Y 1 i ∧
      D * Ops.linearT a X 1 i - B ≤ Ops.linearT a Y 1 i := by
  obtain ⟨C,hC⟩ := offset_bound (net.acfg (net.meps k)) (s.mat k) (net.mlr k)
    hp.β₂pos hp.β₂lt (hp.meps k) t
  refine ⟨|net.mlr k| * C, ?_⟩
  intro n W i X Y D a
  let Q := fun j l => (s.mat k).offset (net.mlr k) (net.acfg (net.meps k)) (fun r =>
    net.mOuterW (net.executedW s T W r).W (net.executedW s T W r).w k j l) t
  have he (j l) : Y j l = D * X j l - net.mlr k / Real.sqrt n * Q j l :=
    net.runW_mat _ _ _ t k j l
  have bound (z : Fin n → ℝ) (hz : ∀ j, |z j| ≤ C) :
      net.mlr k * ((∑ j, z j) / n) ≤ |net.mlr k| * C := by
    refine (le_abs_self _).trans ?_
    rw [abs_mul, abs_div, abs_of_nonneg (Nat.cast_nonneg n : (0 : ℝ) ≤ n)]
    refine mul_le_mul_of_nonneg_left ?_ (abs_nonneg _)
    rw [div_le_iff₀ (Nat.cast_pos.mpr (Fin.pos i) : (0 : ℝ) < n)]
    exact (abs_sum_le_sum_abs _ _).trans ((sum_le_sum fun j _ => hz j).trans (by simp [mul_comm]))
  simp only [a, Ops.linear_apply, Ops.linearT_apply, act_of_entry _ he, actT_of_entry _ he]
  simp only [Pi.one_apply, mul_one, one_mul, ← Finset.mul_sum, mul_assoc]
  exact ⟨sub_le_sub_left (bound (Q i) (fun _ => hC _)) _,
    sub_le_sub_left (bound (fun j => Q j i) (fun _ => hC _)) _⟩

/-- Neither probe's draw is erased. No small-lr condition on the
    adaptive updates, or independence of the *trained* factors. -/
theorem unit_productW (hwf : net.WF) {T t : ℕ} (ht : t ≤ T) {a d : Tag} {k l : Mat}
    (ha : net.ins a = .fwd k (.cst 1)) (hd : net.ins d = .bwd l (.cst 1)) (hkl : k ≠ l)
    (hk : (s.mat k).retain (net.mlr k) t ≠ 0) (hl : (s.mat l).retain (net.mlr l) t ≠ 0)
    {φ : ℝ → ℝ} (hφ : Lip φ) (hlive : ∀ x, 2 ≤ x → 1 ≤ φ x) :
    ∃ c > 0, RowStats (M := net.nMat T) (fun _ W i => Ops.mulElem
      (net.trainedW s T W t (.row d) i) (φ (net.trainedW s T W t (.row a) i)) ^ 2) c := by
  let V := fun (n : ℕ) (W : Idx (net.nMat T) n → ℝ) (i : Fin n) =>
    Ops.mulElem (net.trainedW s T W t (.row d) i) (φ (net.trainedW s T W t (.row a) i)) ^ 2
  obtain ⟨c,hc⟩ : ∃ c, RowStats V c :=
    ⟨_, (mul_backward_limitW s hp hwf ht (dy := .row d) (gate := .lip φ (.row a))
      trivial ⟨hφ,trivial⟩).2.1⟩
  obtain ⟨B,hB⟩ := unit_lower s hp T t k
  obtain ⟨C,hC⟩ := unit_lower s hp T t l
  let p := (s.mat k).retain (net.mlr k) t
  let q := (s.mat l).retain (net.mlr l) t
  let S := {x : Fin 2 → ℝ | B + 2 < p * x 0 ∧ C + 1 < q * x 1}
  have ho : IsOpen S := (isOpen_lt continuous_const (continuous_const.mul (continuous_apply _))).inter
    (isOpen_lt continuous_const (continuous_const.mul (continuous_apply _)))
  have := isOpenPosMeasure_stdPi 2
  have hpos : 0 < (stdPi 2).real S := ENNReal.toReal_pos
    (ho.measure_ne_zero _ ⟨![(B+3)/p,(C+2)/q], by
      change B + 2 < p * ((B+3)/p) ∧ C + 1 < q * ((C+2)/q)
      rw [mul_div_cancel₀ _ (show p ≠ 0 from hk), mul_div_cancel₀ _ (show q ≠ 0 from hl)]
      constructor <;> linarith⟩) (measure_ne_top _ _)
  obtain ⟨n,hn,h⟩ := ((eventually_gt_atTop 0).and (hc.entry _ (half_pos hpos))).exists
  let i := (⟨0,hn⟩ : Fin n)
  have lower : (stdPi 2).real S ≤ ∫ W, V n W i ∂matsLaw (net.nMat T) n := by
    let P := net.initialPair T k l i
    have hm : Measurable P := by
      refine measurable_pi_iff.2 fun j => ?_
      fin_cases j <;> simp [P, initialPair, Ops.linear_apply, Ops.linearT_apply, W0, blk] <;> fun_prop
    have hm' := ho.measurableSet.preimage hm
    have hmap : (matsLaw (net.nMat T) n).map P = stdPi 2 := pair_law hkl i
    rw [← hmap, measureReal_def, Measure.map_apply hm ho.measurableSet, ← measureReal_def,
      ← integral_indicator_one hm']
    refine integral_mono ((integrable_const _).indicator hm') (hc.integrable n i) fun W => ?_
    by_cases hw : W ∈ P ⁻¹' S
    · rw [Set.indicator_of_mem hw, Pi.one_apply]
      have hxy : B+2 < p * Ops.linear (1 / Real.sqrt n) (net.W0 T W k) 1 i ∧
          C+1 < q * Ops.linearT (1 / Real.sqrt n) (net.W0 T W l) 1 i := hw
      unfold V trainedW
      rw [reW_row_bwd _ _ hwf hd, reW_row_fwd _ _ hwf ha]
      exact one_le_pow₀ (one_le_mul_of_one_le_of_one_le
        (le_trans (by linarith only [hxy.2] : 1 ≤ q * _ - C) (hC W i).2)
        (hlive _ (le_trans (by linarith only [hxy.1] : 2 ≤ p * _ - B) (hB W i).1)))
    · rw [Set.indicator_of_notMem hw]
      exact sq_nonneg _
  exact ⟨c, by linarith [(abs_lt.mp (h i)).2], hc⟩

end Net

namespace SwiGLU

/-- Width powers of the 28 hidden groups. -/
def storage : Gauge (Fin 3) Empty where
  mat _ := ⟨⟨-1/2,0,-1,-1,1⟩,1,one_pos⟩
  vec := Empty.elim
  divisor := Empty.elim

lemma fits : storage.Fits := by
  refine ⟨fun _ => ?_, fun v => v.elim⟩
  simpa [storage] using (rendered_fits 0).1

/-- Actual loss derivative in the stored gauge, at any state. -/
theorem stored_gradient {n : ℕ} (S : State (Fin 3) Empty n)
    (U : Fin 3 → Fin n → Fin n → ℝ) :
    HasDerivAt (fun z : ℝ => loss fun k i j =>
      (storage.mat k).read n (1/2) * (S.W k i j + z * U k i j))
      (∑ k, ∑ i, ∑ j, net.rawMatGrad storage S k i j * U k i j) 0 := by
  have hw : storage.w S = Empty.elim := funext fun v => v.elim
  have h := net.raw_gradient storage S (fun W _ => loss W)
    (by
      intro A B
      simpa only [hw, Fintype.sum_empty, zero_div, add_zero] using gradient (storage.W S) A) U 0
  simpa only [Fintype.sum_empty, add_zero] using h

/-- A two-step linear warmup to the base lr, with nonzero decay throughout. -/
def warm : Schedule (Fin 3) Empty where
  mat _ := ⟨fun t => if t = 0 then 1/2 else 1, fun _ => 1/10⟩
  vec := Empty.elim

private lemma retains (t : ℕ) (k : Fin 3) : (warm.mat k).retain (net.mlr k) t ≠ 0 := by
  induction t with
  | zero => exact one_ne_zero
  | succ t ih =>
    rw [Clock.retain]
    apply mul_ne_zero _ ih
    by_cases h : t = 0 <;> norm_num [warm, Clock.keep, net, h]

/-- A genuine trained product pullback in stored units: the n-scaled
    cotangent times the unscaled gate has positive limiting energy. -/
theorem scheduled (T : ℕ) :
    ∃ c > 0, RowStats (M := net.nMat T)
      (fun n W i =>
        let X := net.rawRow storage warm (net.W0 T W) (net.g0 T W) T
        (n * Ops.mulElem (X (.row 3) (1/n) i) (X (.row 1) 1 i)) ^ 2) c := by
  obtain ⟨c,hc,h⟩ := Net.unit_productW warm poly wf (le_refl T) (a := 1) (d := 3)
    (k := 1) (l := 2) rfl rfl (by decide) (retains _ _) (retains _ _)
    (φ := id) ⟨1, zero_le_one, fun x y => by simp⟩ (fun x hx => by dsimp; linarith)
  refine ⟨c,hc,?_⟩
  convert h using 1
  funext n W i
  simp only [Net.gauge_row _ _ _ _ _ (Fin.pos i) fits, Net.trainedW, Net.executedW,
    Ops.mulElem, id_eq, one_mul]
  have hn : (0 : ℝ) < n := Nat.cast_pos.mpr (Fin.pos i)
  field_simp

end SwiGLU

end TensorEngine.Programs.AdamNet
