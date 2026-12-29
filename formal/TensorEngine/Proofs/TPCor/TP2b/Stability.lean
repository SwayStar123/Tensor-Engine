import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Analysis.Calculus.Deriv.Prod
import TensorEngine.Proofs.TPCor.TP2b.PairedMoment

open MeasureTheory Filter Topology

noncomputable section

namespace TensorEngine.TPCor.TP2b

open Programs Programs.NoRank.Initial

variable {d s e v M K b : ℕ} (N : Network d s e v M K) (x : Fin b → Input s d)
local notation "I" => Parameters d e v M

/-- Uniform continuity of the output Jacobian on each fixed-radius parameter ball as width grows. -/
def StableGradients (u : ∀ n, I n → ℝ) : Prop :=
  ∀ (R ε : ℝ), 0 < ε → ∀ᶠ n in atTop, ∀ w : I n → ℝ, sqDist w (u n) ≤ R →
    ∀ a, sqDist (direction N w (x a)) (direction N (u n) (x a)) < ε

theorem gradient_ball_limit (hN : N.Regular) {Ω : Type*} [MeasurableSpace Ω] (ν : Measure Ω)
    (u : ∀ n, Ω → I n → ℝ) (hu : ∀ n, MeasurePreserving (u n) ν (stdG (I n))) :
    ∀ᵐ ω ∂ν, StableGradients N x (fun n => u n ω) := by
  classical
  choose E hE using fun a : Fin b => mixed_ntk_encoding N hN (x a) (x a)
  have hs := ae_all_iff.2 fun a : Fin b => paired_moment_stable (E a) ν u hu
  filter_upwards [hs] with ω hω
  intro R ε hε
  by_cases hR : 0 ≤ R
  · have ev := Filter.eventually_all.2 fun a : Fin b => hω a R (ε / 4) (by positivity)
    filter_upwards [ev] with n hn
    intro w hw a
    have hself : sqDist (u n ω) (u n ω) ≤ R := by simpa [sqDist] using hR
    have h₁ := abs_lt.mp (hn a w w hw hw)
    have h₂ := abs_lt.mp (hn a w (u n ω) hw hself)
    simp only [hE] at h₁ h₂
    have he : sqDist (direction N w (x a)) (direction N (u n ω) (x a)) =
        mixedNTK N w w (x a) (x a) - 2 * mixedNTK N w (u n ω) (x a) (x a) +
          mixedNTK N (u n ω) (u n ω) (x a) (x a) := by
      unfold sqDist mixedNTK
      simp only [Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl fun _ _ => by ring
    rw [he]
    linarith [h₁.2, h₂.1]
  · exact Filter.Eventually.of_forall fun n w hw => False.elim
      (hR (le_trans (Finset.sum_nonneg fun _ _ => sq_nonneg _) hw))

/-- Concatenating scalar registers and row coordinates preserves differentiability. -/
private theorem differentiable_append {ι : Type*} [Fintype ι] {p q : ℕ}
    {f : (ι → ℝ) → Fin p → ℝ} {g : (ι → ℝ) → Fin q → ℝ}
    (hf : ∀ i, Differentiable ℝ fun w => f w i) (hg : ∀ j, Differentiable ℝ fun w => g w j) :
    ∀ i, Differentiable ℝ fun w => Fin.append (f w) (g w) i := by
  intro i
  refine Fin.addCases (fun j => ?_) (fun j => ?_) i
  · simpa only [Fin.append_left] using hf j
  · simpa only [Fin.append_right] using hg j

/-- A regular gate differentiates through its two coordinate families. -/
private theorem regular_gate_comp {ι : Type*} [Fintype ι] {p q : ℕ}
    {gate : (Fin p → ℝ) → (Fin q → ℝ) → ℝ} (hgate : RegularGate gate)
    {f : (ι → ℝ) → Fin p → ℝ} {g : (ι → ℝ) → Fin q → ℝ}
    (hf : ∀ i, Differentiable ℝ fun w => f w i) (hg : ∀ j, Differentiable ℝ fun w => g w j) :
    Differentiable ℝ fun w => gate (f w) (g w) := by
  have ha : Differentiable ℝ (fun w => Fin.append (f w) (g w)) :=
    differentiable_pi.2 (differentiable_append hf hg)
  simpa only [Function.comp_def, NoRank.stacked, Fin.append_left, Fin.append_right] using hgate.1.comp ha

/-- The finite execution differentiates through every row, Moment, and readout. -/
theorem output_differentiable {n : ℕ} (hN : N.Regular) (y : Input s d) :
    Differentiable ℝ (fun w : I n → ℝ => output N w y) := by
  let q := fun w : I n → ℝ => bodyDraw N w y
  let c : Fin 0 → ℝ := Fin.elim0
  have hseed (i : Fin n) (j : Fin (s + v)) : Differentiable ℝ fun w => (q w).1 i j := by
    refine Fin.addCases (fun a => ?_) (fun a => ?_) j
    · simp only [q, bodyDraw, Fin.append_left, Training.hid, Ops.linear_apply]
      exact (Differentiable.fun_sum fun l _ => (differentiable_apply _).mul_const (y a l)).mul_const _
    · simp only [q, bodyDraw, Fin.append_right]
      exact differentiable_apply _
  have hmoment {k : ℕ} (hk : k ≤ K) (G : (I n → ℝ) → Fin n → Fin k → ℝ)
      (hG : ∀ i j, Differentiable ℝ fun w => G w i j) (m : ℕ) :
      Differentiable ℝ (fun w => IV.momV (fixed N.body.ψ c) (q w).1 (G w) m) := by
    induction m using Nat.strong_induction_on with
    | _ m ih =>
      conv in IV.momV _ _ _ _ => rw [IV.momV_eq]
      by_cases hm : m ≤ k
      · simp only [dif_pos hm, div_eq_mul_inv]
        refine (Differentiable.fun_sum fun j _ => ?_).mul_const _
        exact regular_gate_comp (hN.momentGate m (hm.trans hk))
          (differentiable_append (fun _ => differentiable_const _) (fun a => ih a a.isLt))
          (differentiable_append (hseed j) (fun a => hG j (Fin.castLE hm a)))
      · simp only [dif_neg hm]
        exact differentiable_const _
  have hrows : ∀ k ≤ K, ∀ i j, Differentiable ℝ fun w => N.body.rows k c (q w) i j := by
    intro k
    induction k with
    | zero => exact fun _ _ j => Fin.elim0 j
    | succ k ih =>
      intro hk i j
      have hk' : k ≤ K := (Nat.le_succ k).trans hk
      refine Fin.lastCases ?_ (fun j => ?_) j
      · cases hm : N.body.mat k with
        | none =>
          simp only [N.body.rows_none hm]
          exact differentiable_const _
        | some m =>
          let G := fun w => N.body.rows k c (q w)
          let F := fun w => IV.inpV N.body.σ (fixed N.body.input c) (fixed N.body.ψ c) (q w).1 (G w)
          have hF (j : Fin n) : Differentiable ℝ fun w => F w j := by
            simp only [F, IV.inpV, fixed]
            exact Differentiable.const_mul (regular_gate_comp (hN.inputGate k (Nat.lt_of_succ_le hk))
              (differentiable_append (f := fun _ => c) (fun _ => differentiable_const _)
                (fun a => hmoment hk' G (ih hk') a))
              (differentiable_append (hseed j) (ih hk' j))) _
          have hmat (w : I n → ℝ) : blk (zeroExtend (q w).2) (N.body.matIndex k) =
              fun i j => w (.inr (.inl (m, i, j))) := by
            funext i j
            simp only [blk, Program.matIndex, hm, zeroExtend, Fin.snoc_castSucc, q, bodyDraw]
          simp only [Program.rows, IV.gvarsV, Fin.snoc_last, hmat]
          by_cases ht : N.body.tr k = true
          · simp only [if_pos ht, Ops.linearT_apply]
            exact (Differentiable.fun_sum fun j _ => (hF j).mul (differentiable_apply _)).mul_const _
          · simp only [if_neg ht, Ops.linear_apply]
            exact (Differentiable.fun_sum fun j _ => (differentiable_apply _).mul (hF j)).mul_const _
      · simpa only [Program.rows, IV.gvarsV, Fin.snoc_castSucc] using ih hk' i j
  simp only [output, CLT.readout, div_eq_mul_inv]
  refine (Differentiable.fun_sum fun i _ => (differentiable_apply _).mul ?_).mul_const _
  unfold feature
  exact regular_gate_comp hN.outputGate
    (differentiable_append (fun _ => differentiable_const _)
      (fun b => hmoment le_rfl _ (hrows K le_rfl) b))
    (differentiable_append (hseed _) (hrows K le_rfl _))

/-- The straight segment traversed by a single unit SGD step. -/
private def sgdSegment {n : ℕ} (w : I n → ℝ) (y : Input s d) (χ r : ℝ) : I n → ℝ :=
  fun j => w j - (r * χ) * direction N w y j

/-- The segment derivative uses the corrected SGD sign (TP2b eqn:FOTaylor [T:213] expands at w0 − δw where
    w0 + δw is meant; its +⟨∇f, δw⟩ and [T:219] are then right). -/
private theorem sgd_segment_output {n : ℕ} (hN : N.Regular) (w : I n → ℝ) (a y : Input s d) (χ : ℝ) :
    ∃ r ∈ Set.Ioo (0 : ℝ) 1, output N (sgdSegment N w y χ 1) a - output N w a =
      -χ * mixedNTK N (sgdSegment N w y χ r) w a y := by
  classical
  let δ : I n → ℝ := fun j => -χ * direction N w y j
  let f := fun r => output N (sgdSegment N w y χ r) a
  let f' := fun r => -χ * mixedNTK N (sgdSegment N w y χ r) w a y
  have hpath (r : ℝ) : HasDerivAt (sgdSegment N w y χ) δ r := by
    refine hasDerivAt_pi.2 fun j => ?_
    have h := (hasDerivAt_const r (w j)).fun_sub
      (((hasDerivAt_id' r).mul_const χ).mul_const (direction N w y j))
    simpa only [sgdSegment, δ, one_mul, zero_sub, neg_mul] using h
  have hsum : ∑ j, δ j • (Pi.single j (1 : ℝ) : I n → ℝ) = δ := by
    funext i
    rw [Finset.sum_apply, Finset.sum_eq_single i]
    · simp only [Pi.smul_apply, Pi.single_eq_same, smul_eq_mul, mul_one]
    · intro j _ hji
      simp [Pi.smul_apply, Pi.single_apply, hji, Ne.symm hji]
    · intro hi
      exact (hi (Finset.mem_univ _)).elim
  have hd (r : ℝ) : HasDerivAt f (f' r) r := by
    let D : (I n → ℝ) →L[ℝ] ℝ := fderiv ℝ (fun z : I n → ℝ => output N z a) (sgdSegment N w y χ r)
    have he : D δ = f' r := by
      calc
        D δ = D (∑ j, δ j • Pi.single j (1 : ℝ)) := congrArg (fun z => D z) hsum.symm
        _ = ∑ j, δ j * D (Pi.single j 1) := by
          rw [map_sum]
          simp only [map_smul, smul_eq_mul]
        _ = f' r := by
          change (∑ j, δ j * D (Pi.single j 1)) =
            -χ * (∑ j, direction N (sgdSegment N w y χ r) a j * direction N w y j)
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun j _ => ?_
          cases hj : trainable N j <;> simp [δ, direction, hj, D, NTK.gradient] <;> ring
    have ho : HasFDerivAt (fun z : I n → ℝ => output N z a) D (sgdSegment N w y χ r) :=
      ((output_differentiable N (n := n) hN a) _).hasFDerivAt
    rw [← he]
    exact ho.comp_hasDerivAt r (hpath r)
  have hf : Continuous f := continuous_iff_continuousAt.2 fun r => (hd r).continuousAt
  obtain ⟨r, hr, he⟩ := exists_hasDerivAt_eq_slope f f' (by norm_num : (0 : ℝ) < 1)
    hf.continuousOn (fun r _ => hd r)
  have h0 : sgdSegment N w y χ 0 = w := by
    funext j
    simp [sgdSegment]
  exact ⟨r, hr, by simpa only [f, f', h0, sub_zero, div_one] using he.symm⟩

/-- Squared displacement is controlled by the two legs through an intermediate point. -/
private theorem sqDist_triangle_bound {ι : Type*} [Fintype ι] (f g h : ι → ℝ) :
    sqDist f h ≤ 2 * sqDist f g + 2 * sqDist g h := by
  unfold sqDist
  simp only [Finset.mul_sum, ← Finset.sum_add_distrib]
  exact Finset.sum_le_sum fun i _ => by nlinarith only [sq_nonneg (f i - 2 * g i + h i)]

/-- Cauchy–Schwarz bounds a pairing between a small error and a bounded vector. -/
private theorem abs_pair_le {ι : Type*} [Fintype ι] (f g : ι → ℝ) {B δ : ℝ}
    (hB : 0 < B) (hδ : 0 ≤ δ) (hf : sqDist f 0 ≤ δ ^ 2 / B) (hg : sqDist g 0 ≤ B) :
    |∑ i, f i * g i| ≤ δ := by
  have hf0 : 0 ≤ sqDist f 0 := Finset.sum_nonneg fun _ _ => sq_nonneg _
  have hg0 : 0 ≤ sqDist g 0 := Finset.sum_nonneg fun _ _ => sq_nonneg _
  apply abs_le_of_sq_le_sq _ hδ
  calc
    (∑ i, f i * g i) ^ 2 ≤ sqDist f 0 * sqDist g 0 := by
      simpa only [sqDist, Pi.zero_apply, sub_zero] using
        Finset.sum_mul_sq_le_sq_mul_sq Finset.univ f g
    _ ≤ (δ ^ 2 / B) * B := mul_le_mul hf hg hg0 (hf0.trans hf)
    _ = δ ^ 2 := by field_simp [hB.ne']

/-- Unit-step SGD follows the frozen kernel on each realization with a convergent initialization. -/
theorem sgd_path_limit (hN : N.Regular) (u : ∀ n, I n → ℝ)
    (G₀ : Fin b → ℝ) (Θ : Matrix (Fin b) (Fin b) ℝ)
    (h₀ : ∀ a, Tendsto (fun n => output N (u n) (x a)) atTop (𝓝 (G₀ a)))
    (hΘ : ∀ a a', Tendsto (fun n => initNTK N (u n) (x a) (x a')) atTop (𝓝 (Θ a a')))
    (hs : StableGradients N x u) (sample : ℕ → Fin b) (slope : ℕ → ℝ → ℝ) (hc : ∀ t, Continuous (slope t)) :
    ∀ t a, Tendsto (fun n => output N (iterate N (u n) (x ∘ sample) slope t) (x a))
      atTop (𝓝 (kernelIterate Θ sample slope G₀ t a)) := by
  classical
  let C : ℝ := 1 + ∑ a : Fin b, |Θ a a|
  let B : ℝ := 2 * C + 2
  have hB : 0 < B := by
    dsimp [B, C]
    positivity
  have hCB : C ≤ B := by
    dsimp [B, C]
    have : 0 ≤ ∑ a : Fin b, |Θ a a| := Finset.sum_nonneg fun _ _ => abs_nonneg _
    linarith
  have hdiag : ∀ᶠ n in atTop, ∀ a, sqDist (direction N (u n) (x a)) 0 ≤ C := by
    apply Filter.eventually_all.2
    intro a
    have hle : |Θ a a| ≤ ∑ j : Fin b, |Θ j j| :=
      Finset.single_le_sum (fun j _ => abs_nonneg (Θ j j)) (Finset.mem_univ a)
    have hCa : Θ a a < C := by
      dsimp [C]
      linarith only [hle, le_abs_self (Θ a a)]
    filter_upwards [(tendsto_order.mp (hΘ a a)).2 C hCa] with n hn
    simpa only [sqDist, Pi.zero_apply, sub_zero, sq, initNTK] using hn.le
  have hball (R : ℝ) : ∀ᶠ n in atTop, ∀ w : I n → ℝ, sqDist w (u n) ≤ R →
      ∀ a, sqDist (direction N w (x a)) 0 ≤ B := by
    filter_upwards [hdiag, hs R 1 one_pos] with n hd hclose
    intro w hw a
    have h := sqDist_triangle_bound (direction N w (x a)) (direction N (u n) (x a)) 0
    dsimp only [B]
    linarith only [h, hd a, hclose w hw a]
  suffices h : ∀ t, (∃ R : ℝ, ∀ᶠ n in atTop,
      sqDist (iterate N (u n) (x ∘ sample) slope t) (u n) ≤ R) ∧
      ∀ a, Tendsto (fun n => output N (iterate N (u n) (x ∘ sample) slope t) (x a))
        atTop (𝓝 (kernelIterate Θ sample slope G₀ t a)) by
    exact fun t => (h t).2
  intro t
  induction t with
  | zero => exact ⟨⟨0, Eventually.of_forall fun n => by simp [iterate, sqDist]⟩, h₀⟩
  | succ t ih =>
    obtain ⟨⟨R, hR⟩, hwout⟩ := ih
    let w : ∀ n, I n → ℝ := fun n => iterate N (u n) (x ∘ sample) slope t
    let y := x (sample t)
    let χ := fun n => slope t (output N (w n) y)
    let χ₀ := slope t (kernelIterate Θ sample slope G₀ t (sample t))
    have hχ : Tendsto χ atTop (𝓝 χ₀) := ((hc t).tendsto _).comp (hwout (sample t))
    let D := |χ₀| + 1
    have hD : 0 ≤ D := by
      dsimp [D]
      positivity
    have hχbd : ∀ᶠ n in atTop, |χ n| ≤ D := by
      have hlt : |χ₀| < D := by
        dsimp [D]
        linarith
      filter_upwards [(tendsto_order.mp hχ.abs).2 D hlt] with n hn
      exact hn.le
    let S := max R (2 * (D ^ 2 * B) + 2 * R)
    let p := fun n r => sgdSegment N (w n) y (χ n) r
    have hseg : ∀ᶠ n in atTop, ∀ r ∈ Set.Icc (0 : ℝ) 1, sqDist (p n r) (u n) ≤ S := by
      filter_upwards [hR, hball R, hχbd] with n hn hb hχn
      intro r hr
      have hscale : |r * χ n| ≤ D := by
        rw [abs_mul, abs_of_nonneg hr.1]
        calc
          r * |χ n| ≤ 1 * |χ n| := mul_le_mul_of_nonneg_right hr.2 (abs_nonneg _)
          _ ≤ D := by simpa only [one_mul] using hχn
      have hscaleSq : (r * χ n) ^ 2 ≤ D ^ 2 := by
        simpa only [sq_abs] using (sq_le_sq₀ (abs_nonneg _) hD).2 hscale
      have hmove : sqDist (p n r) (w n) ≤ D ^ 2 * B := by
        calc
          sqDist (p n r) (w n) = (r * χ n) ^ 2 * sqDist (direction N (w n) y) 0 := by
            unfold sqDist
            rw [Finset.mul_sum]
            apply Finset.sum_congr rfl
            intro j _
            simp only [p, sgdSegment, Pi.zero_apply, sub_zero]
            ring
          _ ≤ D ^ 2 * B := mul_le_mul hscaleSq (hb (w n) hn (sample t))
            (Finset.sum_nonneg fun _ _ => sq_nonneg _) (sq_nonneg _)
      calc
        sqDist (p n r) (u n) ≤ 2 * sqDist (p n r) (w n) + 2 * sqDist (w n) (u n) :=
          sqDist_triangle_bound _ _ _
        _ ≤ 2 * (D ^ 2 * B) + 2 * R := by linarith only [hmove, hn]
        _ ≤ S := le_max_right _ _
    have hpOne (n : ℕ) : p n 1 = iterate N (u n) (x ∘ sample) slope (t + 1) := by
      funext j
      change w n j - (1 * χ n) * direction N (w n) y j =
        w n j - χ n * direction N (w n) y j
      rw [one_mul]
    refine ⟨⟨S, ?_⟩, ?_⟩
    · filter_upwards [hseg] with n hn
      rw [← hpOne n]
      exact hn 1 ⟨zero_le_one, le_rfl⟩
    intro a
    choose r hr hstep using fun n => sgd_segment_output N hN (w n) (x a) y (χ n)
    let kernel := fun n => mixedNTK N (p n (r n)) (w n) (x a) y
    let init := fun n => initNTK N (u n) (x a) y
    have herr : Tendsto (fun n => kernel n - init n) atTop (𝓝 0) := by
      refine Metric.tendsto_nhds.2 fun ε hε => ?_
      let δ := ε / 3
      have hδ : 0 < δ := by
        dsimp [δ]
        positivity
      have htol : 0 < δ ^ 2 / B := by positivity
      filter_upwards [hR, hseg, hball R, hdiag, hs S (δ ^ 2 / B) htol] with n hn hsn hbn hd hclose
      let f := direction N (p n (r n)) (x a)
      let g := direction N (w n) y
      let f₀ := direction N (u n) (x a)
      let g₀ := direction N (u n) y
      have hf : sqDist (fun j => f j - f₀ j) 0 ≤ δ ^ 2 / B := by
        have hp := hsn (r n) ⟨(hr n).1.le, (hr n).2.le⟩
        simpa only [sqDist, Pi.zero_apply, sub_zero] using (hclose _ hp a).le
      have hg : sqDist (fun j => g j - g₀ j) 0 ≤ δ ^ 2 / B := by
        have hw : sqDist (w n) (u n) ≤ S := hn.trans (le_max_left _ _)
        simpa only [sqDist, Pi.zero_apply, sub_zero] using (hclose _ hw (sample t)).le
      have hleft := abs_pair_le (fun j => f j - f₀ j) g hB hδ.le hf (hbn _ hn (sample t))
      have hright := abs_pair_le (fun j => g j - g₀ j) f₀ hB hδ.le hg ((hd a).trans hCB)
      have hsplit : kernel n - init n =
          (∑ j, (f j - f₀ j) * g j) + (∑ j, (g j - g₀ j) * f₀ j) := by
        change (∑ j, f j * g j) - (∑ j, f₀ j * g₀ j) = _
        rw [← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
        exact Finset.sum_congr rfl fun j _ => by ring
      rw [Real.dist_eq, sub_zero, hsplit]
      apply (abs_add_le _ _).trans_lt
      dsimp [δ] at hleft hright
      linarith only [hleft, hright, hε]
    have hkernel : Tendsto kernel atTop (𝓝 (Θ a (sample t))) := by
      have h := herr.add (hΘ a (sample t))
      rw [zero_add] at h
      exact h.congr fun n => sub_add_cancel _ _
    change Tendsto _ atTop (𝓝 (kernelIterate Θ sample slope G₀ t a - Θ a (sample t) * χ₀))
    refine ((hwout a).sub (hkernel.mul hχ)).congr' (Eventually.of_forall fun n => ?_)
    change output N (w n) (x a) - kernel n * χ n =
      output N (iterate N (u n) (x ∘ sample) slope (t + 1)) (x a)
    rw [← hpOne n]
    calc
      _ = output N (w n) (x a) + (-χ n * kernel n) := by ring
      _ = output N (p n 1) (x a) := by
        change output N (w n) (x a) +
          (-χ n * mixedNTK N (p n (r n)) (w n) (x a) y) = _
        rw [← hstep n]
        ring

end TensorEngine.TPCor.TP2b
