import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.LeverageGram
import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.Geometry
import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.Interpolator
import TensorEngine.Proofs.Programs.OuterNG.Wasserstein

open MeasureTheory ProbabilityTheory Filter
open scoped ProbabilityTheory
open scoped Matrix ENNReal

noncomputable section

namespace TensorEngine.Programs.OuterNG.Transcript

open TensorEngine.Gaussian.AdaptiveQueries

open OuterAS OuterRate

variable {M V d n K : ℕ}

def goodLeverage (P : PrimitiveProgram M V d) (c : Fin d → ℝ) (L : ℝ) :
    Set (Inputs V n × Rows n K) :=
  {z | ∀ e, leverage P c z.1 z.2 e ≤ L}

set_option maxHeartbeats 800000 in
lemma measurableSet_goodLeverage (P : PrimitiveProgram M V d) (c : Fin d → ℝ) (n K : ℕ) (L : ℝ) :
    MeasurableSet (goodLeverage (n := n) (K := K) P c L) := by
  have hp (i j : Idx M n) : Measurable fun z : Inputs V n × Rows n K =>
      observedProjection P c z.1 z.2 i j :=
    (measurable_pi_apply j).comp ((measurable_pi_apply i).comp (measurable_observedProjection P K n c))
  have h (e : Idx M n) : Measurable fun z : Inputs V n × Rows n K => leverage P c z.1 z.2 e := by
    let v : Inputs V n × Rows n K → Entries M n :=
      fun z => (observedProjection P c z.1 z.2).mulVec (Pi.single e 1)
    have hv : Measurable v := measurable_mv hp measurable_const
    change Measurable (fun z => dotProduct (v z) (v z))
    exact measurable_dot hv hv
  have hset : goodLeverage (n := n) (K := K) P c L =
      ⋂ e : Idx M n, {z : Inputs V n × Rows n K | leverage P c z.1 z.2 e ≤ L} := by
    ext z
    simp only [goodLeverage, Set.mem_iInter, Set.mem_setOf_eq]
  rw [hset]
  exact MeasurableSet.iInter fun e => measurableSet_le (h e) measurable_const

/-- G2 at constant scalars, on the scaled per-orientation input Gram readouts. -/
lemma input_gram_rate (P : PrimitiveProgram M V d) (hs : SmoothPrefix P.encoded K) (c : Fin d → ℝ)
    (E : EntryLaws M) (w : Fin M) (t : Bool) (k l : Fin K)
    (hk : ∃ s, P.step k = .matMul w t s) (hl : ∃ s, P.step l = .matMul w t s) :
    OTilde (fun n => drawLaw E V n) (-(1 / 2 : ℝ)) fun n x =>
      let A := blockInputs P c x.1 (matMulOutputs P K c x) w t
      (A.transpose * A) k l / n -
        ∫ ξ, P.encoded.ketIn c ξ k * P.encoded.ketIn c ξ l ∂stdPi K := by
  obtain ⟨ak,hak⟩ := hk
  obtain ⟨al,hal⟩ := hl
  let f : (Fin (K+K) → ℝ) → ℝ := fun R =>
    (ak * R (Fin.natAdd K k)) * (al * R (Fin.natAdd K l))
  have hf : Univ.PolySmooth f :=
    ((Univ.polySmooth_const ak).mul (Univ.polySmooth_coord (Fin.natAdd K k))).mul
      ((Univ.polySmooth_const al).mul (Univ.polySmooth_coord (Fin.natAdd K l)))
  let ν := Measure.infinitePi fun n => drawLaw E V n
  have hX (n : ℕ) := measurePreserving_eval_infinitePi (fun n => drawLaw E V n) n
  have hzero : LpRootRate ν (fun n (z : ∀ n, PrimitiveDraw M V n) => ‖c-c‖) :=
    lpRootRate_iff.2 (by simpa only [sub_self,norm_zero] using OTilde.zero)
  have h := lpRootRate_iff.1 (readout_lp_rate P E hs hf hX (fun _ => aemeasurable_const) hzero)
  intro p hp ε hε
  obtain ⟨C,hC⟩ := h p hp ε hε
  refine ⟨C,hC.mono fun n hn => ?_⟩
  let F := fun x : PrimitiveDraw M V n => P.avg f c x - P.encoded.ketAvg f c
  have hFm : Measurable F :=
    ((Finset.measurable_sum _ fun i _ => hf.1.continuous.measurable.comp
      ((measurable_pi_apply i).comp (measurable_rows P K c n))).div_const _).sub_const _
  have hh := eLpNorm_comp_measurePreserving hFm.aestronglyMeasurable (hX n) (p := ENNReal.ofReal p)
  change eLpNorm (F ∘ fun z : ∀ n, PrimitiveDraw M V n => z n) (ENNReal.ofReal p) ν ≤ _ at hn
  rw [hh] at hn
  convert hn using 2
  funext x
  let A := blockInputs P c x.1 (matMulOutputs P K c x) w t
  have hcol (j : Fin K) (a : ℝ) (ha : P.step j = .matMul w t a) (i : Fin n) :
      A i j = a * P.rows K c x i (Fin.natAdd K j) := by
    change blockInputs P c x.1 (matMulOutputs P K c x) w t i j = _
    rw [blockInputs,ha]
    simp only [eq_self,and_self,if_true,inputColumn,ha,Pi.smul_apply,smul_eq_mul]
    rw [wFreeRows_matMulOutputs P K c x j.isLt.le,rows_reg_slot]
  have hgram : ((A.transpose*A) k l) / n = P.avg f c x := by
    rw [Matrix.mul_apply]
    change (∑ i : Fin n, A i k * A i l)/n = _
    simp_rw [hcol k ak hak,hcol l al hal]
    rfl
  have hscale (j : Fin K) (a : ℝ) (ha : P.step j = .matMul w t a) : P.encoded.scale j = a := by
    simp [PrimitiveProgram.encoded,ha]
  change (A.transpose*A) k l / n - _ = F x
  rw [hgram]
  simp only [F,ScalarProgram.ketAvg,ScalarProgram.ketIn,f,hscale k ak hak,hscale l al hal]

lemma spanProjection_diagonal_of_gram {m : ℕ} (A : Matrix (Fin n) (Fin m) ℝ) {lam : ℝ} (hlam : 0 < lam)
    (hgram : ∀ u : Fin m → ℝ, lam * dotProduct u u ≤ dotProduct (A.mulVec u) (A.mulVec u)) (i : Fin n) :
    columnProjection A i i ≤ dotProduct (A i) (A i) / lam := by
  let P := columnProjection A
  let G := A.transpose * A
  let e : Fin n → ℝ := Pi.single i 1
  have form (u : Fin m → ℝ) : dotProduct u (G.mulVec u) = dotProduct (A.mulVec u) (A.mulVec u) := by
    rw [show G = A.transpose*A from rfl, ← Matrix.mulVec_mulVec, Matrix.dotProduct_transpose_mulVec]
  have hG : Function.Injective G.mulVecLin := by
    intro u v huv
    have hd : G.mulVec (u-v) = 0 := by
      rw [Matrix.mulVec_sub, show G.mulVec u = G.mulVec v from huv,sub_self]
    have he := hgram (u-v)
    rw [← form,hd,dotProduct_zero] at he
    have hz : dotProduct (u-v) (u-v) ≤ 0 := nonpos_of_mul_nonpos_right he hlam
    exact sub_eq_zero.1 (dotProduct_self_eq_zero.1
      (le_antisymm hz (Finset.sum_nonneg fun _ _ => mul_self_nonneg _)))
  obtain ⟨u,hu⟩ := LinearMap.surjective_of_injective hG (A.transpose.mulVec e)
  change G.mulVec u = A.transpose.mulVec e at hu
  have hOrth : A.transpose.mulVec (e-A.mulVec u) = 0 := by
    rw [Matrix.mulVec_sub,Matrix.mulVec_mulVec,← show G = A.transpose*A from rfl,hu,sub_self]
  have hP0 : P.mulVec (e-A.mulVec u) = 0 := (columnProjection_spec A).2.2 _ |>.2 fun j => by
    exact congrFun hOrth j
  have hPA : P*A = A := by
    ext j k
    change (P.mulVec (fun l => A l k)) j = A j k
    exact congrFun ((columnProjection_spec A).fixes k) j
  rw [Matrix.mulVec_sub,Matrix.mulVec_mulVec,hPA] at hP0
  have heq : P i i = dotProduct (A i) u := by
    have h := congrFun (sub_eq_zero.1 hP0) i
    rwa [show e = Pi.single i 1 from rfl,Matrix.mulVec_single_one,Matrix.col_apply] at h
  have hform : dotProduct (A.mulVec u) (A.mulVec u) = dotProduct (A i) u := by
    rw [←form,hu,show e = Pi.single i 1 from rfl,Matrix.mulVec_single_one]
    exact dotProduct_comm _ _
  let t := dotProduct (A i) u
  have ht : 0 ≤ t := by
    change 0 ≤ dotProduct (A i) u
    rw [← hform]
    exact Finset.sum_nonneg fun _ _ => mul_self_nonneg _
  have hle : lam * dotProduct u u ≤ t := (hgram u).trans_eq hform
  have hCS : t^2 ≤ dotProduct (A i) (A i) * dotProduct u u := by
    simpa only [t,dotProduct,pow_two] using (Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (A i) u)
  have hnn : 0 ≤ dotProduct (A i) (A i) := Finset.sum_nonneg fun _ _ => mul_self_nonneg _
  change P i i ≤ _
  rw [heq]
  change t ≤ dotProduct (A i) (A i) / lam
  by_cases hzero : t=0
  · rw [hzero]
    positivity
  have hmul : (lam*t)*t ≤ dotProduct (A i) (A i) * t := by
    calc
      _ = lam*t^2 := by ring
      _ ≤ lam*(dotProduct (A i) (A i)*dotProduct u u) := mul_le_mul_of_nonneg_left hCS hlam.le
      _ = dotProduct (A i) (A i) * (lam*dotProduct u u) := by ring
      _ ≤ _ := mul_le_mul_of_nonneg_left hle hnn
  exact (le_div_iff₀ hlam).2 (by simpa only [mul_comm t lam] using
    (le_of_mul_le_mul_right hmul (lt_of_le_of_ne ht (Ne.symm hzero))))

/-- A polynomially higher threshold turns an all-moment rate into arbitrary-power tails. -/
private lemma otilde_bad_event {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    (μ : ∀ n, Measure (Ω n)) {a b τ : ℝ} (hab : a < b) (hτ : 0 < τ)
    {F : ∀ n, Ω n → ℝ} (hF : OTilde μ a F) (A : ℝ) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ᶠ n : ℕ in atTop,
      μ n {x | τ*(n : ℝ)^b < |F n x|} ≤ ENNReal.ofReal (C*(n : ℝ)^(-A)) := by
  let η := (b-a)/2
  have hη : 0 < η := by dsimp [η]; linarith
  obtain ⟨k,hk⟩ := exists_nat_gt (max 1 (A/η))
  have hk₀ : 0 < (k : ℝ) := zero_lt_one.trans ((le_max_left _ _).trans_lt hk)
  have hk₁ : (1 : ℝ) ≤ k := (le_max_left _ _).trans hk.le
  have hkA : A ≤ (k:ℝ)*η := (div_le_iff₀ hη).1 ((le_max_right _ _).trans hk.le)
  obtain ⟨C,hC⟩ := hF k hk₁ η hη
  refine ⟨(max C 0/τ)^k,by positivity,?_⟩
  filter_upwards [hC,eventually_ge_atTop (1:ℕ)] with n hn hn₁
  have hn₁' : (1 : ℝ) ≤ n := by exact_mod_cast hn₁
  have hn₀ : (0 : ℝ) < n := zero_lt_one.trans_le hn₁'
  let t := τ*(n : ℝ)^b
  let z := max C 0*(n : ℝ)^(a+η)
  have ht : 0 < t := mul_pos hτ (Real.rpow_pos_of_pos hn₀ _)
  have hz : 0 ≤ z := by dsimp [z]; positivity
  have he : eLpNorm (F n) (k : ℝ≥0∞) (μ n) ≤ ENNReal.ofReal z := by
    rw [← ENNReal.ofReal_natCast]
    exact hn.trans (ENNReal.ofReal_le_ofReal (mul_le_mul_of_nonneg_right (le_max_left _ _) (by positivity)))
  have hset : {x | t ≤ |F n x|} = {x | ENNReal.ofReal t ≤ ‖F n x‖ₑ} := by
    ext x
    simp only [Set.mem_setOf_eq,Real.enorm_eq_ofReal_abs,ENNReal.ofReal_le_ofReal_iff (abs_nonneg _)]
  have hk0 : (k:ℝ≥0∞) ≠ 0 := by
    exact_mod_cast (show k ≠ 0 from Nat.ne_of_gt (by exact_mod_cast hk₀))
  have hm := mul_meas_ge_le_pow_eLpNorm' (μ := μ n) (p := (k:ℝ≥0∞)) hk0
    (ENNReal.natCast_ne_top k) (f := F n) (ENNReal.ofReal t)
  rw [ENNReal.toReal_natCast, ← hset, ENNReal.rpow_natCast, ENNReal.rpow_natCast,
    ← ENNReal.ofReal_pow ht.le] at hm
  calc
    _ ≤ μ n {x | t ≤ |F n x|} := measure_mono fun x h =>
      show t ≤ |F n x| from (show t < |F n x| from h).le
    _ ≤ eLpNorm (F n) k (μ n) ^ k / ENNReal.ofReal (t^k) := by
      rw [ENNReal.le_div_iff_mul_le (Or.inl (by simpa using pow_pos ht k)) (Or.inl ENNReal.ofReal_ne_top),
        mul_comm]
      exact hm
    _ ≤ ENNReal.ofReal (z^k) / ENNReal.ofReal (t^k) := by
      rw [ENNReal.ofReal_pow hz]
      gcongr
    _ = ENNReal.ofReal ((max C 0/τ)^k * (n : ℝ)^(-(k:ℝ)*η)) := by
      rw [← ENNReal.ofReal_div_of_pos (pow_pos ht k),←div_pow]
      have heq : z/t = max C 0/τ * (n : ℝ)^(-η) := by
        dsimp [z,t]
        rw [mul_div_mul_comm,←Real.rpow_sub hn₀]
        congr 2
        dsimp [η]
        ring
      have hexp : -η * (k : ℝ) = -(k : ℝ) * η := by ring
      rw [heq, mul_pow, ← Real.rpow_natCast ((n : ℝ)^(-η)) k, ← Real.rpow_mul hn₀.le, hexp]
    _ ≤ _ := by
      apply ENNReal.ofReal_le_ofReal
      exact mul_le_mul_of_nonneg_left
        (Real.rpow_le_rpow_of_exponent_le hn₁' (by linarith)) (by positivity)

set_option maxHeartbeats 1600000 in
/-- Joint bad-event probabilities, uniformly over the angle; not conditional tail bounds given T. -/
lemma uniform_leverage (P : PrimitiveProgram M V d) (hs : SmoothPrefix P.encoded K)
    (c : Fin d → ℝ) (hnd : NonDegenerateKets P K c) (E : EntryLaws M) {γ : ℝ} (hγ : 0 < γ) :
    ∃ C₀ : ℝ, 0 < C₀ ∧ ∀ A : ℝ, ∃ C : ℝ, ∀ᶠ n : ℕ in atTop, ∀ θ : ℝ,
      mixLaw E V n {z | ((mixDraw θ z).1, matMulOutputs P K c (mixDraw θ z)) ∉
        goodLeverage P c (C₀ * (n : ℝ)^(-1 + 2 * γ))} ≤ ENNReal.ofReal (C * (n : ℝ)^(-A)) := by
  classical
  let S := fun (n : ℕ) (x : PrimitiveDraw M V n) => matMulOutputs P K c x
  let B := fun (n : ℕ) (x : PrimitiveDraw M V n) w t => blockInputs P c x.1 (S n x) w t
  let e := fun w t => activeEquiv P K w t
  let J := Σ w : Fin M, Σ t : Bool, activeIndex P K w t × activeIndex P K w t
  have hJ : Fintype J := inferInstance
  let G := fun w t => momentGram (fun j ξ => P.encoded.ketIn c ξ ((e w t).symm j).val)
  choose lmin hLam hlow using (fun w t => restrictedGram_lower P c hnd w t)
  let τ := fun w t => lmin w t / (2*((K:ℝ)+1))
  have hτ (w : Fin M) (t : Bool) : 0 < τ w t :=
    div_pos (hLam w t) (by positivity)
  let Cₛ : ℝ := 1+∑ k : Fin K, |P.encoded.scale k|
  have hs0 : 0 ≤ Cₛ := by dsimp [Cₛ]; positivity
  let Cᵦ := fun w t => (K:ℝ)*Cₛ^2 / (lmin w t/2)
  have hb0 (w : Fin M) (t : Bool) : 0 ≤ Cᵦ w t :=
    div_nonneg (by positivity) (le_of_lt (half_pos (hLam w t)))
  let C₀ := 1 + ∑ w : Fin M, ∑ t : Bool, Cᵦ w t
  have hC0 : 0 < C₀ := zero_lt_one.trans_le (le_add_of_nonneg_right
    (Finset.sum_nonneg fun w _ => Finset.sum_nonneg fun t _ => hb0 w t))
  let err := fun j : J => fun (n : ℕ) (x : PrimitiveDraw M V n) =>
    ((B n x j.1 j.2.1).transpose * B n x j.1 j.2.1) j.2.2.1.val j.2.2.2.val / n -
      ∫ ξ, P.encoded.ketIn c ξ j.2.2.1.val * P.encoded.ketIn c ξ j.2.2.2.val ∂stdPi K
  have hgood (n : ℕ) (hn : 0 < n) (x : PrimitiveDraw M V n)
      (hsize : frameSize P K c x ≤ (n : ℝ)^γ)
      (hgram : ∀ j : J, |err j n x| ≤ τ j.1 j.2.1) :
      (x.1,S n x) ∈ goodLeverage P c (C₀ * (n:ℝ)^(-1+2*γ)) := by
    have hβ (w : Fin M) (t : Bool) (i : Fin n) :
        columnProjection (B n x w t) i i ≤ Cᵦ w t * (n:ℝ)^(-1+2*γ) := by
      let m := Fintype.card (activeIndex P K w t)
      let A : Matrix (Fin n) (Fin m) ℝ :=
        Matrix.of (fun i j => B n x w t i ((e w t).symm j).val)
      let H := (1/(n:ℝ)) • (A.transpose*A)
      have hmkNat : m ≤ K := by
        simpa only [m, Fintype.card_fin] using
          (Fintype.card_le_of_injective (f := fun z : activeIndex P K w t => z.val) Subtype.val_injective)
      have hmk : (m : ℝ) ≤ K := by exact_mod_cast hmkNat
      have hClose (i j : Fin m) : |H i j - G w t i j| ≤ τ w t := by
        have h := hgram ⟨w,t,(e w t).symm i,(e w t).symm j⟩
        change |H i j-G w t i j| ≤ _
        simpa only [err, H, A, G, momentGram, Matrix.smul_apply, smul_eq_mul, Matrix.mul_apply,
          Matrix.transpose_apply, Matrix.of_apply, one_div, div_eq_mul_inv, mul_comm, mul_one, one_mul] using h
      have hPos (u : Fin m → ℝ) :
          (n:ℝ)*(lmin w t/2) * dotProduct u u ≤ dotProduct (A.mulVec u) (A.mulVec u) := by
        have hQ := quad_error H (G w t) (le_of_lt (hτ w t)) hClose u
        have hbase := hlow w t u
        have hd : 0 ≤ dotProduct u u := Finset.sum_nonneg fun _ _ => mul_self_nonneg _
        have hτm : τ w t * (m:ℝ) ≤ lmin w t/2 := by
          have hKp : 0 < (K : ℝ) + 1 := by positivity
          calc
            τ w t * (m : ℝ) ≤ τ w t * ((K : ℝ) + 1) :=
              mul_le_mul_of_nonneg_left (by linarith) (hτ w t).le
            _ = lmin w t / 2 := by
              dsimp [τ]
              field_simp [hKp.ne'] <;> ring
        have hmul : lmin w t/2 * dotProduct u u ≤ dotProduct u (H.mulVec u) := by
          have herr := (le_abs_self _).trans hQ
          have herr' := (neg_le_abs (dotProduct u (H.mulVec u)-dotProduct u ((G w t).mulVec u))).trans hQ
          nlinarith [mul_le_mul_of_nonneg_right hτm hd]
        have hform : dotProduct u (H.mulVec u) = (1/(n:ℝ))*dotProduct (A.mulVec u) (A.mulVec u) := by
          rw [show H = _ from rfl,Matrix.smul_mulVec,dotProduct_smul,smul_eq_mul,←Matrix.mulVec_mulVec,
            Matrix.dotProduct_transpose_mulVec]
        rw [hform,one_div] at hmul
        have hn' : (0:ℝ) < n := by exact_mod_cast hn
        rw [mul_comm ((n:ℝ)⁻¹), ←div_eq_mul_inv] at hmul
        have hh := (le_div_iff₀ hn').1 hmul
        nlinarith
      have hn' : (0 : ℝ) < n := by exact_mod_cast hn
      have hden := mul_pos hn' (half_pos (hLam w t))
      have hdiag := spanProjection_diagonal_of_gram A hden hPos i
      have he : columnProjection A = columnProjection (B n x w t) :=
        spanProjection_restrict (B n x w t) (fun k => ∃ s, P.step k = .matMul w t s) (fun k i hk => by
          unfold B blockInputs
          cases h : P.step k with
          | register => rfl
          | input v => rfl
          | matMul v q s =>
            have hno : ¬(v=w ∧ q=t) := by rintro ⟨rfl,rfl⟩; exact hk ⟨s,h⟩
            simp [h,hno])
      rw [← he]
      refine hdiag.trans ?_
      have hrow (j : Fin m) : |A i j| ≤ Cₛ * (n:ℝ)^γ := by
        let k := (e w t).symm j
        obtain ⟨sk,hsk⟩ := k.property
        have hd : A i j = sk * P.rows K c x i (Fin.natAdd K k.val) := by
          change blockInputs P c x.1 (S n x) w t i k.val = _
          simp only [blockInputs,hsk,eq_self,and_self,if_true,inputColumn,Pi.smul_apply,smul_eq_mul]
          rw [show S n x = matMulOutputs P K c x from rfl,
              wFreeRows_matMulOutputs P K c x k.val.isLt.le, rows_reg_slot]
        rw [hd,abs_mul]
        have hk : |sk| ≤ Cₛ := by
          have hh : P.encoded.scale k.val = sk := by simp [PrimitiveProgram.encoded,hsk]
          dsimp [Cₛ]
          calc
            |sk| ≤ ∑ l : Fin K, |P.encoded.scale l| := by
              rw [← hh]
              exact Finset.single_le_sum (f := fun l : Fin K => |P.encoded.scale l|)
                (fun l _ => abs_nonneg _) (Finset.mem_univ k.val)
            _ ≤ _ := by linarith
        have hx : |P.rows K c x i (Fin.natAdd K k.val)| ≤ (n:ℝ)^γ := by
          rw [← Real.norm_eq_abs]
          exact ((norm_le_pi_norm (P.rows K c x i) _).trans (norm_le_pi_norm (P.rows K c x) _)).trans
            ((by unfold frameSize Lambda; linarith [sumOpNorm_nonneg x,norm_nonneg x.1] :
              ‖P.rows K c x‖ ≤ frameSize P K c x).trans hsize)
        exact mul_le_mul hk hx (abs_nonneg _) hs0
      have hsum : dotProduct (A i) (A i) ≤ (K:ℝ)*(Cₛ*(n:ℝ)^γ)^2 := by
        unfold dotProduct
        calc
          _ ≤ ∑ _ : Fin m, (Cₛ*(n:ℝ)^γ)^2 :=
            Finset.sum_le_sum fun j _ => by
              rw [← pow_two, ← sq_abs]
              exact pow_le_pow_left₀ (abs_nonneg _) (hrow j) _
          _ ≤ _ := by
            rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
            exact mul_le_mul_of_nonneg_right hmk (sq_nonneg _)
      refine (div_le_div_of_nonneg_right hsum hden.le).trans_eq ?_
      have hnPow : ((n : ℝ)^γ)^2 / (n : ℝ) = (n : ℝ)^(-1 + 2 * γ) := by
        rw [← Real.rpow_natCast ((n : ℝ)^γ) 2, ← Real.rpow_mul hn'.le]
        rw [← Real.rpow_sub_one hn'.ne']
        congr 1
        push_cast
        ring
      rw [← hnPow]
      dsimp [Cᵦ]
      rw [mul_pow]
      field_simp [hn'.ne', (hLam w t).ne']
      <;> ring
    intro i
    have hlev := leverage_le_diagonals P c x K i
    refine (hlev.trans (add_le_add (hβ i.1 true i.2.1) (hβ i.1 false i.2.2))).trans ?_
    rw [← add_mul]
    refine mul_le_mul_of_nonneg_right ?_ (by positivity)
    change Cᵦ i.1 true + Cᵦ i.1 false ≤ 1 + ∑ w : Fin M, ∑ t : Bool, Cᵦ w t
    have hsum : (∑ t : Bool, Cᵦ i.1 t) ≤ ∑ w : Fin M, ∑ t : Bool, Cᵦ w t :=
      Finset.single_le_sum (fun w _ => Finset.sum_nonneg fun t _ => hb0 w t) (Finset.mem_univ _)
    have hpair : Cᵦ i.1 true + Cᵦ i.1 false = ∑ t : Bool, Cᵦ i.1 t := by
      rw [Fintype.sum_bool]
    exact (hpair.le.trans hsum).trans (le_add_of_nonneg_left zero_le_one)
  refine ⟨C₀,hC0,fun A => ?_⟩
  let P₀ (C : ℝ) (n : ℕ) (θ : ℝ) :=
    mixLaw E V n {z | ((mixDraw θ z).1, matMulOutputs P K c (mixDraw θ z)) ∉
        goodLeverage P c (C₀*(n:ℝ)^(-1+2*γ))} ≤ ENNReal.ofReal (C*(n:ℝ)^(-A))
  refine eventually_uniform_of_diagonal P₀ ?_ ?_
  · intro θ
    let E' := interpolated E θ
    let ν := fun n => drawLaw E' V n
    have hF : OTilde ν 0 fun _ x => frameSize P K c x := by
      simpa only [pow_one] using frame_size_rate P hs c E' 1
    obtain ⟨C₁,hC₁,h1⟩ := otilde_bad_event ν hγ zero_lt_one hF A
    have hE (j : J) : OTilde ν (-(1 / 2 : ℝ)) (err j) :=
      input_gram_rate P hs c E' j.1 j.2.1 j.2.2.1.val j.2.2.2.val j.2.2.1.property j.2.2.2.property
    have hbad (j : J) : ∃ C : ℝ, 0 ≤ C ∧ ∀ᶠ n in atTop,
        ν n {x | τ j.1 j.2.1 < |err j n x|} ≤ ENNReal.ofReal (C*(n:ℝ)^(-A)) := by
      simpa only [Real.rpow_zero,mul_one] using otilde_bad_event ν (by norm_num : -(1/2:ℝ) < 0)
        (hτ j.1 j.2.1) (hE j) A
    choose C₂ hC₂ h2 using hbad
    refine ⟨C₁+∑ j, C₂ j,?_⟩
    filter_upwards [h1,eventually_all.2 h2,eventually_gt_atTop (0 : ℕ)] with n hb₁ hb₂ hn
    have hm : MeasurePreserving (mixDraw (θ n)) (mixLaw E V n) (ν n) := mixDraw_law E θ V n
    let bad := {x : PrimitiveDraw M V n | (x.1,S n x) ∉ goodLeverage P c (C₀*(n:ℝ)^(-1+2*γ))}
    have hbm : MeasurableSet bad :=
      ((measurable_fst.prodMk (measurable_matMulOutputs P K c n))
        ((measurableSet_goodLeverage P c n K _).compl))
    change mixLaw E V n ((mixDraw (θ n)) ⁻¹' bad) ≤ _
    rw [← Measure.map_apply hm.measurable hbm,hm.map_eq]
    let Z := {x : PrimitiveDraw M V n | (n:ℝ)^γ < frameSize P K c x}
    let Z' := fun j : J => {x : PrimitiveDraw M V n | τ j.1 j.2.1 < |err j n x|}
    have hsub : bad ⊆ Z ∪ ⋃ j, Z' j := by
      intro x hx
      by_contra hbad
      rw [Set.mem_union,not_or] at hbad
      apply hx
      exact hgood n hn x (le_of_not_gt hbad.1) (fun j => le_of_not_gt (fun h => hbad.2 (Set.mem_iUnion.2 ⟨j,h⟩)))
    refine (measure_mono hsub).trans ((measure_union_le Z _).trans ?_)
    have hz' : ∀ x : PrimitiveDraw M V n, |frameSize P K c x| = frameSize P K c x := by
      intro x
      apply abs_of_nonneg
      unfold frameSize
      linarith [one_le_Lambda P K c x, norm_nonneg x.1]
    have hb₁' : ν n Z ≤ ENNReal.ofReal (C₁ * (n : ℝ)^(-A)) := by
      simpa only [Z, one_mul, hz'] using hb₁
    have hu : ν n (⋃ j, Z' j) ≤ ∑ j : J, ENNReal.ofReal (C₂ j * (n : ℝ)^(-A)) := by
      refine (measure_iUnion_le Z').trans ?_
      rw [tsum_fintype]
      exact Finset.sum_le_sum fun j _ => hb₂ j
    refine (add_le_add hb₁' hu).trans_eq ?_
    rw [← ENNReal.ofReal_sum_of_nonneg (fun j _ =>
      mul_nonneg (hC₂ j) (Real.rpow_nonneg (Nat.cast_nonneg n) _)), ← Finset.sum_mul,
      ← ENNReal.ofReal_add (mul_nonneg hC₁ (by positivity))
        (mul_nonneg (Finset.sum_nonneg fun j _ => hC₂ j) (by positivity)), add_mul]
  · intro C D n θ hCD h
    exact h.trans (ENNReal.ofReal_le_ofReal (mul_le_mul_of_nonneg_right hCD (by positivity)))

end TensorEngine.Programs.OuterNG.Transcript
