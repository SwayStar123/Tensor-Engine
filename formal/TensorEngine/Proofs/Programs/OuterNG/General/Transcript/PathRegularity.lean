import Mathlib.Analysis.Calculus.ContDiff.Bounds
import Mathlib.Analysis.Calculus.IteratedDeriv.Defs
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.MeasureTheory.Function.LpSeminorm.Prod
import Mathlib.MeasureTheory.SpecificCodomains.Pi
import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.Fibre
import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.Interpolator
import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.Mesh
import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.Truncation

open MeasureTheory ProbabilityTheory Filter Set
open scoped ENNReal RealInnerProductSpace ContDiff

noncomputable section

namespace TensorEngine.Programs.OuterNG.Transcript

open OuterAS OuterRate

variable {M V d n K : ℕ}

private def stoppedProgramPath (P : PrimitiveProgram M V d) (K : ℕ) (c : Fin d → ℝ) (θ : ℝ)
    (z : MixDraw M V n) : EuclideanSpace ℝ (Fin n × Fin K) :=
  euclideanRows (matMulOutputs P K c (mixDraw θ z))

private def stoppedProgramVelocity (P : PrimitiveProgram M V d) (K : ℕ) (c : Fin d → ℝ) (θ : ℝ)
    (z : MixDraw M V n) : EuclideanSpace ℝ (Fin n × Fin K) :=
  deriv (fun t => stoppedProgramPath P K c t z) θ

private def PolyC2 {X Y : Type*} [NormedAddCommGroup X] [NormedSpace ℝ X]
    [NormedAddCommGroup Y] [NormedSpace ℝ Y] (f : X → Y) : Prop :=
  ContDiff ℝ 2 f ∧ ∃ C : ℝ, 1 ≤ C ∧ ∃ D : ℕ, ∀ x j, j ≤ 2 →
    ‖iteratedFDeriv ℝ j f x‖ ≤ C * (1 + ‖x‖)^D

private lemma PolyC2.const {X Y : Type*} [NormedAddCommGroup X] [NormedSpace ℝ X]
    [NormedAddCommGroup Y] [NormedSpace ℝ Y] (y : Y) : PolyC2 (fun _ : X => y) := by
  refine ⟨contDiff_const, 1 + ‖y‖, le_add_of_nonneg_right (norm_nonneg y), 0, fun x j hj => ?_⟩
  cases j with
  | zero =>
    rw [norm_iteratedFDeriv_zero, pow_zero, mul_one]
    linarith [norm_nonneg y]
  | succ j =>
    simp only [iteratedFDeriv_succ_const, Pi.zero_apply, norm_zero]
    positivity

private lemma PolyC2.clm {X Y : Type*} [NormedAddCommGroup X] [NormedSpace ℝ X]
    [NormedAddCommGroup Y] [NormedSpace ℝ Y] (L : X →L[ℝ] Y) : PolyC2 L := by
  refine ⟨L.contDiff, 1 + ‖L‖, le_add_of_nonneg_right (norm_nonneg L), 1, fun x j hj => ?_⟩
  interval_cases j
  · rw [norm_iteratedFDeriv_zero, pow_one]
    exact (L.le_opNorm x).trans (by nlinarith [norm_nonneg L, norm_nonneg x])
  · rw [norm_iteratedFDeriv_one, L.fderiv, pow_one]
    nlinarith [norm_nonneg L, norm_nonneg x]
  · have h : iteratedFDeriv ℝ 2 L x = 0 := by
      ext m
      rw [iteratedFDeriv_two_apply]
      have hL : fderiv ℝ (L : X → Y) = fun _ => L := funext fun y => L.fderiv
      simp [hL]
    rw [h, norm_zero]
    positivity

private lemma PolyC2.comp {X Y Z : Type*} [NormedAddCommGroup X] [NormedSpace ℝ X]
    [NormedAddCommGroup Y] [NormedSpace ℝ Y] [NormedAddCommGroup Z] [NormedSpace ℝ Z]
    {f : X → Y} {g : Y → Z} (hg : PolyC2 g) (hf : PolyC2 f) : PolyC2 (g ∘ f) := by
  obtain ⟨hf, C, hC, m, hf'⟩ := hf
  obtain ⟨hg, D, hD, k, hg'⟩ := hg
  refine ⟨hg.comp hf, 2 * (D * (2*C)^k) * C^2, ?_, m*k+m*2, fun x j hj => ?_⟩
  · exact one_le_mul_of_one_le_of_one_le
      (one_le_mul_of_one_le_of_one_le (by norm_num)
        (one_le_mul_of_one_le_of_one_le hD (one_le_pow₀ (by linarith))))
      (one_le_pow₀ hC)
  let A := 1 + ‖x‖
  let B := C * A^m
  have hA : 1 ≤ A := le_add_of_nonneg_right (norm_nonneg x)
  have hB : 1 ≤ B := one_le_mul_of_one_le_of_one_le hC (one_le_pow₀ hA)
  have hfx : ‖f x‖ ≤ B := by simpa only [norm_iteratedFDeriv_zero] using hf' x 0 (by omega)
  have hde (i : ℕ) (hi : i ≤ j) : ‖iteratedFDeriv ℝ i g (f x)‖ ≤ D * (2*B)^k :=
    (hg' _ _ (hi.trans hj)).trans (mul_le_mul_of_nonneg_left
      (pow_le_pow_left₀ (by positivity) (by linarith) k) (zero_le_one.trans hD))
  have hBde (i : ℕ) (hi : 1 ≤ i) (hi' : i ≤ j) : ‖iteratedFDeriv ℝ i f x‖ ≤ B^i :=
    (hf' x i (hi'.trans hj)).trans (by
      simpa only [pow_one] using pow_le_pow_right₀ hB hi)
  have hj' : (j : ℕ∞ω) ≤ 2 := by exact_mod_cast hj
  refine (norm_iteratedFDeriv_comp_le hg hf hj' x hde hBde).trans ?_
  have hfac : (j.factorial : ℝ) ≤ 2 := by interval_cases j <;> norm_num
  calc
    _ ≤ 2 * (D * (2*B)^k) * B^2 := by gcongr
    _ = _ := by
      change 2 * (D * (2*(C*A^m))^k) * (C*A^m)^2 = 2 * (D * (2*C)^k) * C^2 * A^(m*k+m*2)
      simp only [mul_pow, pow_add, pow_mul]
      ring

private lemma PolyC2.add {X Y : Type*} [NormedAddCommGroup X] [NormedSpace ℝ X]
    [NormedAddCommGroup Y] [NormedSpace ℝ Y] {f g : X → Y}
    (hf : PolyC2 f) (hg : PolyC2 g) : PolyC2 (f + g) := by
  obtain ⟨hf, C, hC, m, hf'⟩ := hf
  obtain ⟨hg, D, hD, k, hg'⟩ := hg
  refine ⟨hf.add hg, C+D, by linarith, max m k, fun x j hj => ?_⟩
  have hj' : (j : ℕ∞ω) ≤ 2 := by exact_mod_cast hj
  rw [iteratedFDeriv_add (hf.of_le hj') (hg.of_le hj')]
  refine (norm_add_le _ _).trans ((add_le_add (hf' x j hj) (hg' x j hj)).trans ?_)
  rw [add_mul]
  have hx : 1 ≤ 1 + ‖x‖ := le_add_of_nonneg_right (norm_nonneg x)
  exact add_le_add
    (mul_le_mul_of_nonneg_left (pow_le_pow_right₀ hx (le_max_left m k)) (zero_le_one.trans hC))
    (mul_le_mul_of_nonneg_left (pow_le_pow_right₀ hx (le_max_right m k)) (zero_le_one.trans hD))

private lemma PolyC2.mul {X : Type*} [NormedAddCommGroup X] [NormedSpace ℝ X]
    {f g : X → ℝ} (hf : PolyC2 f) (hg : PolyC2 g) : PolyC2 (fun x => f x * g x) := by
  obtain ⟨hf, C, hC, m, hf'⟩ := hf
  obtain ⟨hg, D, hD, k, hg'⟩ := hg
  refine ⟨hf.mul hg, 4*C*D,
    one_le_mul_of_one_le_of_one_le (one_le_mul_of_one_le_of_one_le (by norm_num) hC) hD, m+k, fun x j hj => ?_⟩
  have hj' : (j : ℕ∞ω) ≤ 2 := by exact_mod_cast hj
  refine (norm_iteratedFDeriv_mul_le hf hg x hj').trans ?_
  calc
    _ ≤ ∑ i ∈ Finset.range (j+1), (j.choose i : ℝ)*(C*(1+‖x‖)^m)*(D*(1+‖x‖)^k) := by
      refine Finset.sum_le_sum fun i hi => ?_
      have hi' : i ≤ j := by simpa only [Finset.mem_range, Nat.lt_succ_iff] using hi
      gcongr
      exacts [hf' x i (hi'.trans hj), hg' x (j-i) ((Nat.sub_le _ _).trans hj)]
    _ = (∑ i ∈ Finset.range (j+1), (j.choose i : ℝ)) * (C*(1+‖x‖)^m) * (D*(1+‖x‖)^k) := by
      simp only [Finset.sum_mul]
    _ ≤ _ := by
      have h : (∑ i ∈ Finset.range (j+1), (j.choose i : ℝ)) ≤ 4 := by
        interval_cases j <;> norm_num [Finset.sum_range_succ]
      rw [pow_add]
      calc
        _ ≤ 4 * (C*(1+‖x‖)^m) * (D*(1+‖x‖)^k) := by gcongr
        _ = _ := by ring

private lemma PolyC2.sum {X Y I : Type*} [NormedAddCommGroup X] [NormedSpace ℝ X]
    [NormedAddCommGroup Y] [NormedSpace ℝ Y] [Fintype I] {f : I → X → Y}
    (h : ∀ i, PolyC2 (f i)) : PolyC2 (fun x => ∑ i, f i x) := by
  classical
  have aux (s : Finset I) : PolyC2 (fun x => ∑ i ∈ s, f i x) := by
    induction s using Finset.induction_on with
    | empty => simpa only [Finset.sum_empty] using (PolyC2.const (X := X) (0 : Y))
    | insert i s hi ih =>
      simp only [Finset.sum_insert hi]
      exact (h i).add ih
  exact aux Finset.univ

private lemma PolyC2.pi {X Y I : Type*} [NormedAddCommGroup X] [NormedSpace ℝ X]
    [NormedAddCommGroup Y] [NormedSpace ℝ Y] [Fintype I] {f : I → X → Y}
    (h : ∀ i, PolyC2 (f i)) : PolyC2 (fun x i => f i x) := by
  classical
  have hC := fun i => (h i).2
  choose C hC D h'D using hC
  let A := 1 + ∑ i, C i
  let R := ∑ i, D i
  have hA₀ : 0 ≤ ∑ i, C i := Finset.sum_nonneg fun i _ => zero_le_one.trans (hC i)
  have hA : 1 ≤ A := by dsimp [A]; linarith
  have hf : ContDiff ℝ 2 (fun x i => f i x) := contDiff_pi.2 fun i => (h i).1
  refine ⟨hf, A, hA, R, fun x j hj => ?_⟩
  have hj' : (j : ℕ∞ω) ≤ 2 := by exact_mod_cast hj
  refine ContinuousMultilinearMap.opNorm_le_bound (by positivity) fun v =>
    (pi_norm_le_iff_of_nonneg (by positivity)).2 fun i => ?_
  have hproj := (ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : I => Y) i).iteratedFDeriv_comp_left
    (hf.contDiffAt (x := x)) hj'
  change iteratedFDeriv ℝ j (f i) x = _ at hproj
  have hh := congrArg (fun T => T v) hproj
  change iteratedFDeriv ℝ j (f i) x v = (iteratedFDeriv ℝ j (fun x i => f i x) x) v i at hh
  rw [← hh]
  refine ContinuousMultilinearMap.le_of_opNorm_le ?_ v
  refine (h'D i x j hj).trans ?_
  exact mul_le_mul
    ((Finset.single_le_sum (f := C) (fun i _ => zero_le_one.trans (hC i)) (Finset.mem_univ i)).trans
      (le_add_of_nonneg_left zero_le_one))
    (pow_le_pow_right₀ (le_add_of_nonneg_right (norm_nonneg x)) (Finset.single_le_sum (fun _ _ => Nat.zero_le _) (Finset.mem_univ i)))
    (by positivity) (zero_le_one.trans hA)

private lemma PolyC2.of_kernel {k : ℕ} {f : (Fin k → ℝ) → ℝ}
    (h : Univ.PolySmooth f) : PolyC2 f := by
  obtain ⟨C, D, hC, hB⟩ := h.envelope 2
  refine ⟨h.1.of_le (by simp), 1 + C, by linarith, D, fun x j hj => (hB j hj x).trans ?_⟩
  exact mul_le_mul_of_nonneg_right (by linarith) (by positivity)

private lemma PolyC2.prod {X Y Z : Type*} [NormedAddCommGroup X] [NormedSpace ℝ X]
    [NormedAddCommGroup Y] [NormedSpace ℝ Y] [NormedAddCommGroup Z] [NormedSpace ℝ Z]
    {f : X → Y} {g : X → Z} (hf : PolyC2 f) (hg : PolyC2 g) :
    PolyC2 (fun x => (f x, g x)) := by
  obtain ⟨hf, C, hC, m, hf'⟩ := hf
  obtain ⟨hg, D, hD, k, hg'⟩ := hg
  refine ⟨hf.prodMk hg, C+D, by linarith, max m k, fun x j hj => ?_⟩
  have hj' : (j : ℕ∞ω) ≤ 2 := by exact_mod_cast hj
  rw [iteratedFDeriv_prodMk hf.contDiffAt hg.contDiffAt hj']
  refine ContinuousMultilinearMap.opNorm_le_bound (by positivity) fun v =>
    norm_prod_le_iff.2 ⟨?_, ?_⟩
  · apply ContinuousMultilinearMap.le_of_opNorm_le _ v
    refine (hf' x j hj).trans ?_
    exact mul_le_mul (by linarith) (pow_le_pow_right₀ (le_add_of_nonneg_right (norm_nonneg x)) (le_max_left m k))
      (by positivity) (by linarith)
  · apply ContinuousMultilinearMap.le_of_opNorm_le _ v
    refine (hg' x j hj).trans ?_
    exact mul_le_mul (by linarith) (pow_le_pow_right₀ (le_add_of_nonneg_right (norm_nonneg x)) (le_max_right m k))
      (by positivity) (by linarith)

private lemma PolyC2.proj {X I Y : Type*} [NormedAddCommGroup X] [NormedSpace ℝ X]
    [NormedAddCommGroup Y] [NormedSpace ℝ Y] [Fintype I] {f : X → I → Y}
    (hf : PolyC2 f) (i : I) : PolyC2 (fun x => f x i) :=
  (PolyC2.clm (ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : I => Y) i)).comp hf

private lemma polyC2_stepValue (s : PrimitiveStep M V) :
    PolyC2 (fun p : PrimitiveDraw M V n × (Fin n → ℝ) => stepValue s p.1 p.2) := by
  let T := PrimitiveDraw M V n × (Fin n → ℝ)
  have hx : PolyC2 (Prod.fst : T → PrimitiveDraw M V n) :=
    PolyC2.clm (ContinuousLinearMap.fst ℝ (PrimitiveDraw M V n) (Fin n → ℝ))
  have hr : PolyC2 (Prod.snd : T → Fin n → ℝ) :=
    PolyC2.clm (ContinuousLinearMap.snd ℝ (PrimitiveDraw M V n) (Fin n → ℝ))
  have h₀ : PolyC2 (fun p : T => p.1.1) :=
    (PolyC2.clm (ContinuousLinearMap.fst ℝ (Inputs V n) (Entries M n))).comp hx
  have hW : PolyC2 (fun p : T => p.1.2) :=
    (PolyC2.clm (ContinuousLinearMap.snd ℝ (Inputs V n) (Entries M n))).comp hx
  refine PolyC2.pi fun i => ?_
  cases s with
  | register => exact PolyC2.const 0
  | input j => exact (h₀.proj i).proj j
  | matMul w t a =>
    have hv (j : Fin n) : PolyC2 (fun p : T => a * p.2 j) := (PolyC2.const a).mul (hr.proj j)
    cases t
    · simp only [stepValue, Bool.false_eq_true, ↓reduceIte, Ops.linear, Ops.dot, Ops.sumFin_eq_sum]
      exact (PolyC2.sum fun j => (hW.proj (w, i, j)).mul (hv j)).mul (PolyC2.const _)
    · simp only [stepValue, ↓reduceIte, Ops.linearT, Ops.dot, Ops.sumFin_eq_sum]
      exact (PolyC2.sum fun j => (hv j).mul (hW.proj (w, j, i))).mul (PolyC2.const _)

private lemma polyC2_program_rows (P : PrimitiveProgram M V d) (hs : SmoothPrefix P.encoded K)
    (c : Fin d → ℝ) (k : ℕ) (hk : k ≤ K) :
    PolyC2 (fun x : PrimitiveDraw M V n => P.rows k c x) := by
  induction k with
  | zero =>
    exact PolyC2.pi fun _ => PolyC2.pi fun j => Fin.elim0 j
  | succ k ih =>
    have hR := ih (Nat.le_of_succ_le hk)
    let r := P.order k
    have hr : PolyC2 (fun x : PrimitiveDraw M V n => (P.line k).reg c (P.rows k c x)) := by
      refine PolyC2.pi fun i => ?_
      let pack (β : Fin r → Fin n) (x : PrimitiveDraw M V n)
          (j : Fin (Fintype.card (KernelIndex d k r))) : ℝ :=
        match (Fintype.equivFin (KernelIndex d k r)).symm j with
        | .inl a => c a
        | .inr (none,l) => P.rows k c x i l
        | .inr (some t,l) => P.rows k c x (β t) l
      have hpack (β : Fin r → Fin n) : PolyC2 (pack β) := by
        refine PolyC2.pi fun j => ?_
        split
        · exact PolyC2.const _
        · rename_i l _
          exact (hR.proj i).proj l
        · rename_i t l _
          exact (hR.proj (β t)).proj l
      have heq (β : Fin r → Fin n) (x : PrimitiveDraw M V n) :
          flatKernel P.encoded.toScalarKernels k (pack β x) =
            stepKernel (P.line k).step ((P.line k).kernel c) (P.rows k c x i)
              (fun l => P.rows k c x (β l)) := by
        let u := unflatten (d := d) (k := k) (r := r) (pack β x)
        have hu : u = (c, P.rows k c x i, fun l => P.rows k c x (β l)) := by
          refine Prod.ext ?_ (Prod.ext ?_ ?_)
          · funext j
            change pack β x (Fintype.equivFin (KernelIndex d k r) (.inl j)) = c j
            simp only [pack, Equiv.symm_apply_apply]
          · funext j
            change pack β x (Fintype.equivFin (KernelIndex d k r) (.inr (none, j))) = _
            simp only [pack, Equiv.symm_apply_apply]
          · funext t j
            change pack β x (Fintype.equivFin (KernelIndex d k r) (.inr (some t, j))) = _
            simp only [pack, Equiv.symm_apply_apply]
        change P.lineKernel u.1 k u.2.1 u.2.2 = _
        rw [hu]
        rfl
      change PolyC2 (fun x : PrimitiveDraw M V n =>
        (∑ β : Fin r → Fin n, stepKernel (P.line k).step ((P.line k).kernel c)
          (P.rows k c x i) (fun l => P.rows k c x (β l))) / (n : ℝ)^r)
      simp_rw [← heq, div_eq_mul_inv]
      exact (PolyC2.sum fun β => (PolyC2.of_kernel (hs k hk)).comp (hpack β)).mul (PolyC2.const _)
    have hG : PolyC2 (fun x : PrimitiveDraw M V n => stepValue (P.line k).step x ((P.line k).reg c (P.rows k c x))) :=
      (polyC2_stepValue (n := n) (P.line k).step).comp ((PolyC2.clm (ContinuousLinearMap.id ℝ _)).prod hr)
    refine PolyC2.pi fun i => PolyC2.pi fun j => ?_
    simp_rw [rows_succ, Line.next]
    refine Fin.addCases (fun j => ?_) (fun j => ?_) j
    · refine Fin.lastCases ?_ (fun a => ?_) j
      · simpa only [Fin.append_left, Fin.snoc_last] using hG.proj i
      · simpa only [Fin.append_left, Fin.snoc_castSucc] using (hR.proj i).proj (Fin.castAdd k a)
    · refine Fin.lastCases ?_ (fun a => ?_) j
      · simpa only [Fin.append_right, Fin.snoc_last] using hr.proj i
      · simpa only [Fin.append_right, Fin.snoc_castSucc] using (hR.proj i).proj (Fin.natAdd k a)

private lemma polyC2_outputs (P : PrimitiveProgram M V d) (hs : SmoothPrefix P.encoded K)
    (c : Fin d → ℝ) :
    PolyC2 (fun z : PrimitiveDraw M V n => euclideanRows (matMulOutputs P K c z)) := by
  have hr := polyC2_program_rows (n := n) P hs c K le_rfl
  have he : PolyC2 (fun w : PrimitiveDraw M V n =>
      fun ij : Fin n × Fin K => matMulOutputs P K c w ij.1 ij.2) := by
    refine PolyC2.pi fun ij => ?_
    unfold matMulOutputs
    split
    · exact (hr.proj ij.1).proj (Fin.castAdd K ij.2)
    · exact PolyC2.const 0
  let L := (WithLp.linearEquiv 2 ℝ ((Fin n × Fin K) → ℝ)).symm.toContinuousLinearEquiv.toContinuousLinearMap
  exact (PolyC2.clm L).comp he

private lemma polyC2_stoppedProgramPath (P : PrimitiveProgram M V d) (hs : SmoothPrefix P.encoded K)
    (c : Fin d → ℝ) :
    PolyC2 (fun w : ℝ × MixDraw M V n => stoppedProgramPath P K c w.1 w.2) := by
  let T := ℝ × MixDraw M V n
  have ht : PolyC2 (Prod.fst : T → ℝ) := PolyC2.clm (ContinuousLinearMap.fst ℝ ℝ (MixDraw M V n))
  have hz : PolyC2 (Prod.snd : T → MixDraw M V n) :=
    PolyC2.clm (ContinuousLinearMap.snd ℝ ℝ (MixDraw M V n))
  have hdraw : PolyC2 (fun w : T => w.2.1) :=
    (PolyC2.clm (ContinuousLinearMap.fst ℝ (PrimitiveDraw M V n) (Entries M n))).comp hz
  have hx : PolyC2 (fun w : T => w.2.1.1) :=
    (PolyC2.clm (ContinuousLinearMap.fst ℝ (Inputs V n) (Entries M n))).comp hdraw
  have hT : PolyC2 (fun w : T => w.2.1.2) :=
    (PolyC2.clm (ContinuousLinearMap.snd ℝ (Inputs V n) (Entries M n))).comp hdraw
  have hG : PolyC2 (fun w : T => w.2.2) :=
    (PolyC2.clm (ContinuousLinearMap.snd ℝ (PrimitiveDraw M V n) (Entries M n))).comp hz
  have hsin : PolyC2 Real.sin := by
    refine ⟨Real.contDiff_sin, 1, le_rfl, 0, fun t j _ => ?_⟩
    simpa only [norm_iteratedFDeriv_eq_norm_iteratedDeriv, Real.norm_eq_abs, pow_zero, mul_one] using
      Real.abs_iteratedDeriv_sin_le_one j t
  have hcos : PolyC2 Real.cos := by
    refine ⟨Real.contDiff_cos, 1, le_rfl, 0, fun t j _ => ?_⟩
    simpa only [norm_iteratedFDeriv_eq_norm_iteratedDeriv, Real.norm_eq_abs, pow_zero, mul_one] using
      Real.abs_iteratedDeriv_cos_le_one j t
  have hm : PolyC2 (fun w : T => mixDraw w.1 w.2) :=
    hx.prod (PolyC2.pi fun e => ((hsin.comp ht).mul (hT.proj e)).add ((hcos.comp ht).mul (hG.proj e)))
  exact (polyC2_outputs (n := n) P hs c).comp hm

/-- Differentiate the angular draw by the ambient entry derivatives. -/
lemma stoppedProgramVelocity_coordinate_sum (P : PrimitiveProgram M V d) (hs : SmoothPrefix P.encoded K)
    (c : Fin d → ℝ) (θ : ℝ) (z : MixDraw M V n) :
    deriv (fun t => euclideanRows (matMulOutputs P K c (mixDraw t z))) θ =
      ∑ e, (Real.cos θ * z.1.2 e - Real.sin θ * z.2 e) •
        transcriptTangent P K c (mixDraw θ z) e := by
  classical
  let X := fun y : PrimitiveDraw M V n => euclideanRows (matMulOutputs P K c y)
  let Y := mixDraw θ z
  let D := fderiv ℝ X Y
  let u := Real.cos θ • z.1.2 - Real.sin θ • z.2
  have hX : HasFDerivAt X D Y :=
    (((polyC2_outputs (n := n) P hs c).1.differentiable (by decide)) Y).hasFDerivAt
  have hY : HasDerivAt (fun t => mixDraw t z) (0,u) θ := by
    have hmat : HasDerivAt (fun t => Real.sin t • z.1.2 + Real.cos t • z.2) u θ := by
      have hh := ((Real.hasDerivAt_sin θ).smul_const z.1.2).add
        ((Real.hasDerivAt_cos θ).smul_const z.2)
      change HasDerivAt ((fun t => Real.sin t • z.1.2) + (fun t => Real.cos t • z.2)) u θ
      simpa only [u, sub_eq_add_neg, neg_smul] using hh
    exact (hasDerivAt_const θ z.1.1).prodMk hmat
  have ht (e : Idx M n) :
      transcriptTangent P K c Y e = D (0,Pi.single e 1) := by
    have hdir : HasDerivAt (fun v : ℝ => (Y.1, Y.2 + v • (Pi.single e 1 : Entries M n)))
        (0, Pi.single e 1) 0 := by
      have hv := ((hasDerivAt_id (0:ℝ)).smul_const (Pi.single e 1 : Entries M n)).const_add Y.2
      simpa only [id_eq, one_smul] using (hasDerivAt_const (0:ℝ) Y.1).prodMk hv
    have hbase : (Y.1, Y.2 + (0:ℝ) • (Pi.single e 1 : Entries M n)) = Y := by simp
    exact (hX.comp_hasDerivAt_of_eq 0 hdir hbase.symm).deriv
  have hu : (0,u) = ∑ e, u e • ((0:Inputs V n), Pi.single e (1:ℝ)) := by
    apply Prod.ext
    · change (0:Inputs V n) = ContinuousLinearMap.fst ℝ (Inputs V n) (Entries M n) _
      rw [map_sum]
      simp
    · change u = ContinuousLinearMap.snd ℝ (Inputs V n) (Entries M n) _
      rw [map_sum]
      funext j
      simp [Finset.sum_apply, Pi.smul_apply, Pi.single_apply]
  change deriv (X ∘ fun t => mixDraw t z) θ = ∑ e, u e • transcriptTangent P K c Y e
  rw [(hX.comp_hasDerivAt θ hY).deriv, hu, map_sum]
  exact Finset.sum_congr rfl fun e _ => by rw [map_smul, ht]

private lemma mixLaw_memLp_norm (E : EntryLaws M) {r : ℝ} (hr : 1 ≤ r) :
    MemLp (fun z : MixDraw M V n => ‖z‖) (ENNReal.ofReal r) (mixLaw E V n) := by
  let μ := Measure.pi (fun _ : Fin n => stdPi V)
  let ν := Univ.prodLaw (E.law n)
  have hx : MemLp (id : Inputs V n → Inputs V n) (ENNReal.ofReal r) μ := by
    apply MemLp.of_eval
    intro i
    have : IsGaussian (stdPi V) := by rw [← stdG_fin]; infer_instance
    exact (IsGaussian.memLp_id _ _ ENNReal.ofReal_ne_top).comp_measurePreserving
      (measurePreserving_eval _ i)
  have hy : MemLp (id : Entries M n → Entries M n) (ENNReal.ofReal r) ν := by
    apply MemLp.of_eval
    intro e
    exact (entry_memLp E hr e).comp_measurePreserving (measurePreserving_eval _ e)
  have hT : MemLp (id : PrimitiveDraw M V n → PrimitiveDraw M V n)
      (ENNReal.ofReal r) (drawLaw E V n) :=
    MemLp.of_fst_snd ⟨hx.comp_fst ν, hy.comp_snd μ⟩
  have hG : MemLp (id : Entries M n → Entries M n) (ENNReal.ofReal r) (matsLaw M n) := by
    change MemLp _ _ (stdG (Idx M n))
    exact IsGaussian.memLp_id _ _ ENNReal.ofReal_ne_top
  have h : MemLp (id : MixDraw M V n → MixDraw M V n) (ENNReal.ofReal r) (mixLaw E V n) :=
    MemLp.of_fst_snd ⟨hT.comp_fst _, hG.comp_snd _⟩
  exact h.norm

private lemma path_increment_bounds {X : ℝ → EuclideanSpace ℝ (Fin n × Fin K)} (hX : ContDiff ℝ 2 X)
    {B τ : ℝ} (hB : 0 ≤ B) (hB₁ : ∀ t ∈ Icc 0 τ, ‖deriv X t‖ ≤ B)
    (hB₂ : ∀ t ∈ Icc 0 τ, ‖deriv (deriv X) t‖ ≤ B)
    {s t : ℝ} (hs : s ∈ Icc 0 τ) (ht : t ∈ Icc 0 τ) :
    ‖X s - X t‖ ≤ |s - t| * B ∧ ‖X s - X t - (s - t) • deriv X t‖ ≤ (s - t)^2 * B := by
  have hd : ContDiff ℝ 1 (deriv X) := hX.deriv'
  have hD (u : ℝ) (hu : u ∈ Icc 0 τ) : ‖deriv X u - deriv X t‖ ≤ B * |u-t| := by
    simpa only [Real.norm_eq_abs] using Convex.norm_image_sub_le_of_norm_deriv_le
      (fun x _ => hd.differentiable (by decide) x) hB₂ (convex_Icc _ _) ht hu
  refine ⟨?_, ?_⟩
  · simpa only [Real.norm_eq_abs, mul_comm B] using Convex.norm_image_sub_le_of_norm_deriv_le
      (fun x _ => hX.differentiable (by decide) x) hB₁ (convex_Icc _ _) ht hs
  let f := fun u : ℝ => X u - X t - (u-t) • deriv X t
  have hf (u : ℝ) : HasDerivAt f (deriv X u - deriv X t) u := by
    change HasDerivAt ((fun x => X x - X t) - (fun y : ℝ => (y - t) • deriv X t)) _ u
    simpa only [id_eq, one_smul] using (((hX.differentiable (by decide) u).hasDerivAt).sub_const (X t)).sub
      (((hasDerivAt_id u).sub_const t).smul_const (deriv X t))
  have hnorm (u : ℝ) (hu : u ∈ uIcc t s) : ‖deriv f u‖ ≤ B * |s-t| := by
    have huu := uIcc_subset_Icc ht hs hu
    rw [(hf u).deriv]
    apply (hD u huu).trans
    apply mul_le_mul_of_nonneg_left _ hB
    rcases le_total t s with hh | hh
    · rw [uIcc_of_le hh] at hu
      rw [abs_of_nonneg (sub_nonneg.2 hu.1), abs_of_nonneg (sub_nonneg.2 hh)]
      linarith [hu.2]
    · rw [uIcc_of_ge hh] at hu
      rw [abs_of_nonpos (sub_nonpos.2 hu.2), abs_of_nonpos (sub_nonpos.2 hh)]
      linarith [hu.1]
  have h := Convex.norm_image_sub_le_of_norm_deriv_le (fun u _ => (hf u).differentiableAt)
    hnorm (convex_Icc _ _) left_mem_uIcc right_mem_uIcc
  have hft : f t = 0 := by simp [f]
  rw [hft, sub_zero, Real.norm_eq_abs, mul_assoc, ← pow_two, sq_abs, mul_comm] at h
  exact h

lemma stoppedProgramPath_regular (P : PrimitiveProgram M V d) (hs : SmoothPrefix P.encoded K) (c : Fin d → ℝ)
    (E : EntryLaws M) (n : ℕ) (τ : ℝ) :
    let X := fun t (z : MixDraw M V n) => euclideanRows (matMulOutputs P K c (mixDraw t z))
    MeshRegular (mixLaw E V n) X (fun t z => deriv (fun s => X s z) t) τ := by
  change MeshRegular (mixLaw E V n) (stoppedProgramPath P K c) (stoppedProgramVelocity P K c) τ
  let X := fun w : ℝ × MixDraw M V n => stoppedProgramPath P K c w.1 w.2
  obtain ⟨hX, C, hC, D, hbound⟩ := polyC2_stoppedProgramPath (n := n) P hs c
  let B := fun z : MixDraw M V n => (2*C) * (1 + |τ| + ‖z‖)^D
  let L := ContinuousLinearMap.inl ℝ ℝ (MixDraw M V n)
  have hL : ‖L‖ ≤ 1 := ContinuousLinearMap.norm_inl_le_one ℝ ℝ (MixDraw M V n)
  let f (z : MixDraw M V n) := fun t : ℝ => X (t, z)
  have hf (z : MixDraw M V n) : ContDiff ℝ 2 (f z) := hX.comp (contDiff_id.prodMk contDiff_const)
  have hv (t : ℝ) (z : MixDraw M V n) : stoppedProgramVelocity P K c t z =
      (fderiv ℝ X (t,z)) (1,0) := by
    have h := (hasDerivAt_id t).prodMk (hasDerivAt_const t z)
    exact ((hX.differentiable (by decide) _).hasFDerivAt.comp_hasDerivAt _ h).deriv
  have hmeas (t : ℝ) : Measurable (stoppedProgramVelocity P K c t (n := n)) := by
    rw [funext (hv t)]
    exact ((((hX.continuous_fderiv (by decide)).comp (continuous_const.prodMk continuous_id)).clm_apply
      continuous_const)).measurable
  have hj (z : MixDraw M V n) (t : ℝ) (ht : t ∈ Icc 0 τ) (j : ℕ) (hj : j ≤ 2) :
      ‖iteratedDeriv j (f z) t‖ ≤ B z := by
    have h' : (j : ℕ∞ω) ≤ 2 := by exact_mod_cast hj
    have he : f z = (fun w => X (w + (0, z))) ∘ L := by
      funext u
      simp [f, L, Function.comp_def]
    have hg : ContDiff ℝ 2 (fun w => X (w + (0,z))) :=
      hX.comp (contDiff_id.add contDiff_const)
    rw [← norm_iteratedFDeriv_eq_norm_iteratedDeriv, he, L.iteratedFDeriv_comp_right hg t h',
      iteratedFDeriv_comp_add_right]
    change ‖(iteratedFDeriv ℝ j X (L t + (0,z))).compContinuousLinearMap (fun _ => L)‖ ≤ _
    refine (ContinuousMultilinearMap.norm_compContinuousLinearMap_le _ _).trans ?_
    have hl : (∏ _i : Fin j, ‖L‖) ≤ 1 :=
      Finset.prod_le_one₀ (fun _ _ => norm_nonneg _) (fun _ _ => hL)
    refine (mul_le_of_le_one_right (norm_nonneg _) hl).trans ?_
    have hnorm : ‖(t,z)‖ ≤ |τ| + ‖z‖ := by
      refine norm_prod_le_iff.2 ⟨?_, le_add_of_nonneg_left (abs_nonneg _)⟩
      rw [Real.norm_eq_abs, abs_of_nonneg ht.1]
      linarith [ht.2, le_abs_self τ, norm_nonneg z]
    have hbd : ‖iteratedFDeriv ℝ j X (L t + (0,z))‖ ≤ C * (1 + ‖(t,z)‖)^D := by
      simpa [L] using hbound (t,z) j hj
    refine hbd.trans ?_
    unfold B
    have hC₀ : 0 ≤ C := zero_le_one.trans hC
    calc
      _ ≤ C * (1+|τ|+‖z‖)^D := mul_le_mul_of_nonneg_left
        (pow_le_pow_left₀ (by positivity) (by linarith) D) hC₀
      _ ≤ _ := mul_le_mul_of_nonneg_right (by linarith) (by positivity)
  have hBm (r : ℝ) (hr : 1 ≤ r) : MemLp B (ENNReal.ofReal r) (mixLaw E V n) := by
    rcases Nat.eq_zero_or_pos D with rfl | hD
    · simpa only [B, pow_zero, mul_one] using memLp_const (2*C)
    let a := fun z : MixDraw M V n => 1 + |τ| + ‖z‖
    have hD' : 0 < (D : ℝ) := by exact_mod_cast hD
    have hr' : 0 < r := zero_lt_one.trans_le hr
    have hrd : 1 ≤ r * (D : ℝ) := one_le_mul_of_one_le_of_one_le hr (by exact_mod_cast hD)
    have ha : MemLp a (ENNReal.ofReal (r * D)) (mixLaw E V n) :=
      (memLp_const (1 + |τ|)).add (mixLaw_memLp_norm E hrd)
    have hh := ha.norm_rpow_div (ENNReal.ofReal (D : ℝ))
    rw [ENNReal.toReal_ofReal hD'.le, ← ENNReal.ofReal_div_of_pos hD', mul_div_cancel_right₀ _ hD'.ne'] at hh
    have he : B = (2*C) • (fun z => ‖a z‖ ^ (D : ℝ)) := by
      funext z
      rw [Pi.smul_apply, smul_eq_mul, Real.rpow_natCast, Real.norm_of_nonneg (by dsimp [a]; positivity)]
    rw [he]
    exact hh.const_smul _
  refine ⟨fun t => (hX.continuous.comp (continuous_const.prodMk continuous_id)).measurable, hmeas,
    B, B, fun r hr => ⟨hBm r hr, hBm r hr⟩, ?_⟩
  intro z s t hs' ht'
  exact path_increment_bounds (hf z) (by dsimp [B]; positivity)
    (fun u hu => by simpa only [iteratedDeriv_one] using hj z u hu 1 (by decide))
    (fun u hu => by
      simpa only [show (2 : ℕ) = 1+1 from rfl, iteratedDeriv_succ, iteratedDeriv_one, iteratedDeriv_zero]
        using (hj z u hu 2 (by decide))) hs' ht'

end TensorEngine.Programs.OuterNG.Transcript
