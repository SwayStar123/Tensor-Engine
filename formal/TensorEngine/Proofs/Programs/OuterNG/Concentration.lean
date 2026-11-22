import Mathlib.Analysis.Convex.Integral
import Mathlib.Analysis.Convex.Mul
import Mathlib.Analysis.SpecialFunctions.JapaneseBracket
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Bounds
import TensorEngine.Proofs.Programs.OuterNG.Partials
import TensorEngine.Proofs.Programs.OuterRate.Primitive
import TensorEngine.Proofs.Programs.Univ.Backprop.Bound
import TensorEngine.Proofs.Programs.Univ.Lindeberg.Entry

open MeasureTheory ProbabilityTheory Filter Topology
open scoped ENNReal ContDiff

noncomputable section

namespace TensorEngine.Programs.OuterNG

open OuterAS Univ

/-- The squared L²ᵏ norm grows by at most 2k−1 times the squared norm of a martingale increment. -/
theorem even_moment_increment {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
    (k : ℕ) (hk : 0 < k) (S D : Ω → ℝ) (hS : Measurable S) (hD : Measurable D)
    (hs : Integrable (fun w => |S w| ^ (2 * k)) μ) (hd : Integrable (fun w => |D w| ^ (2 * k)) μ)
    (hc : ∫ w, S w ^ (2 * k - 1) * D w ∂μ = 0) :
    (∫ w, |S w + D w| ^ (2 * k) ∂μ) ^ (1 / (k : ℝ)) ≤
      (∫ w, |S w| ^ (2 * k) ∂μ) ^ (1 / (k : ℝ)) +
        (2 * (k : ℝ) - 1) * (∫ w, |D w| ^ (2 * k) ∂μ) ^ (1 / (k : ℝ)) := by
  sorry

/-- A product martingale turns single-entry replacement costs into centered moments. -/
theorem centered_moment_of_replacements {M n : ℕ} (ν : Idx M n → Measure ℝ)
    [∀ e, IsProbabilityMeasure (ν e)] (F : (Idx M n → ℝ) → ℝ) (hF : Measurable F)
    (k : ℕ) (hk : 0 < k) (hi : Integrable (fun W => |F W| ^ (2 * k)) (prodLaw ν))
    (B : ℝ) (hB : 0 ≤ B)
    (h : ∀ e, ∫ z, |F z.1 - F (Function.update z.1 e z.2)| ^ (2 * k)
      ∂((prodLaw ν).prod (ν e)) ≤ B) :
    ∫ W, |F W - ∫ U, F U ∂prodLaw ν| ^ (2 * k) ∂prodLaw ν ≤
      ((2 * (k : ℝ) - 1) * Fintype.card (Idx M n)) ^ k * B := by
  sorry

/-- Resample via the zero entry so the other entries retain their product law. -/
theorem replacement_moment {M d : ℕ} {m : ℕ → ℝ}
    (F : (n : ℕ) → (Fin d → ℝ) → (Idx M n → ℝ) → ℝ)
    (hF : ParamTame m (fun n (_ : Unit) c W => F n c W))
    (hD : ParamTame m (fun n (e : Idx M n) c W => (n : ℝ) * dir e (F n c) W))
    (l : List (Fin d)) (k : ℕ) :
    ∃ (C : ℝ) (D : ℕ), ∀ n, 0 < n → ∀ (ν : Idx M n → Measure ℝ),
      (∀ e, InClass m (ν e)) → ∀ e c,
      let G := fun W => scalarPartial l (fun u => F n u W) c
      ∫ z, |G z.1 - G (Function.update z.1 e z.2)| ^ (2 * k) ∂((prodLaw ν).prod (ν e))
        ≤ C * (1 + ‖c‖) ^ D / (n : ℝ) ^ (3 * k) := by
  sorry

variable {M V d K : ℕ} (P : PrimitiveProgram M V d) (E : EntryLaws M)
    {f : (Fin (K + K) → ℝ) → ℝ}

/-- Center the executed scalar at its own expectation with the scalar parameters held fixed. -/
def readoutMean (f : (Fin (K + K) → ℝ) → ℝ) (n : ℕ) (c : Fin d → ℝ) : ℝ :=
  ∫ x, P.avg f c x ∂drawLaw E V n

/-- Finite-width expectation commutes with scalar differentiation and has uniform polynomial slope. -/
theorem mean_scalar_stability (hs : SmoothPrefix P.encoded K) (hf : PolySmooth f) :
    (∀ n, ContDiff ℝ ∞ (readoutMean P E f n)) ∧
    (∀ n (l : List (Fin d)) c, scalarPartial l (readoutMean P E f n) c =
      ∫ x, scalarPartial l (fun u => P.avg f u x) c ∂drawLaw E V n) ∧
    ∃ (B : ℝ) (D : ℕ), ∀ n c c',
      |readoutMean P E f n c - readoutMean P E f n c'| ≤ B * (1 + ‖c‖ + ‖c'‖) ^ D * ‖c - c'‖ := by
  sorry

/-- Mixed scalar derivatives of the centered readout have Gaussian-order even moments. -/
theorem centered_scalar_jets (hs : SmoothPrefix P.encoded K) (hf : PolySmooth f)
    (l : List (Fin d)) (k : ℕ) (hk : 0 < k) :
    ∃ (C : ℝ) (D : ℕ), ∀ n c,
      Integrable (fun x => |scalarPartial l (fun u => P.avg f u x - readoutMean P E f n u) c| ^ (2 * k))
        (drawLaw E V n) ∧
      ∫ x, |scalarPartial l (fun u => P.avg f u x - readoutMean P E f n u) c| ^ (2 * k)
        ∂drawLaw E V n ≤ C * (1 + ‖c‖) ^ D / ((n : ℝ) + 1) ^ k := by
  sorry

/-- Iterated one-dimensional FTC bounds a cube supremum by integrals of its mixed partials. -/
theorem unit_cube_jet_bound {d : ℕ} (F : (Fin d → ℝ) → ℝ) (hF : ContDiff ℝ ∞ F)
    (b x : Fin d → ℝ) (hx : x ∈ Set.Icc b (b + 1)) :
    |F x| ≤ ∑ r ∈ Finset.range (d + 1), ∑ t : Fin r → Fin d,
      ∫ u in Set.Icc b (b + 1), |scalarPartial (List.ofFn t) F u| := by
  sorry

/-- Differentiation in scalar slots preserves smoothness jointly with the other slots. -/
private theorem scalarPartial_prod_smooth {d : ℕ} {X : Type*} [NormedAddCommGroup X] [NormedSpace ℝ X]
    {F : (Fin d → ℝ) × X → ℝ} (hF : ContDiff ℝ ∞ F) (l : List (Fin d)) :
    ContDiff ℝ ∞ (fun z : (Fin d → ℝ) × X => scalarPartial l (fun u => F (u, z.2)) z.1) := by
  induction l generalizing F with
  | nil => exact hF
  | cons a l ih =>
      let v : (Fin d → ℝ) × X := (Pi.single a 1, 0)
      let D (z : (Fin d → ℝ) × X) := fderiv ℝ F z v
      have hD : ContDiff ℝ ∞ D :=
        (ContinuousLinearMap.apply ℝ ℝ v).contDiff.comp (hF.fderiv_right le_rfl)
      have he (x : X) : pdv (fun u => F (u, x)) a = fun u => D (u, x) := by
        funext u
        have hd := (hF.differentiable (by simp) (u, x)).hasFDerivAt.comp u
          ((hasFDerivAt_id (𝕜 := ℝ) u).prodMk (hasFDerivAt_const x u))
        rw [pdv, hd.fderiv] <;> rfl
      simpa only [scalarPartial, he] using ih hD

/-- A small symmetric atom lets a product moment bound control an individual draw. -/
private def atomWeight (x : ℝ) : ℝ := Real.exp (-|x|) / 4

/-- The remaining mass at zero keeps the same moment class for all atom locations. -/
private def atomLaw (x : ℝ) : Measure ℝ :=
  ENNReal.ofReal (atomWeight x) • Measure.dirac x + ENNReal.ofReal (atomWeight x) • Measure.dirac (-x) +
    ENNReal.ofReal (1 - 2 * atomWeight x) • Measure.dirac 0

/-- Every real location is admitted by one class with factorial moment bounds. -/
private theorem atomLaw_inClass (x : ℝ) : InClass (fun j => (j.factorial : ℝ) + 1) (atomLaw x) := by
  let a := atomWeight x
  have ha : 0 < a := div_pos (Real.exp_pos _) (by norm_num)
  have ha' : 0 ≤ 1 - 2 * a := by
    have he : Real.exp (-|x|) ≤ 1 := by
      rw [← Real.exp_zero]
      exact Real.exp_le_exp.mpr (neg_nonpos.mpr (abs_nonneg _))
    dsimp [a, atomWeight]
    linarith
  have hAtom (f : ℝ → ℝ) (w y : ℝ) : Integrable f (ENNReal.ofReal w • Measure.dirac y) :=
    (integrable_dirac enorm_lt_top).smul_measure ENNReal.ofReal_ne_top
  have hi (f : ℝ → ℝ) : Integrable f (atomLaw x) :=
    ((hAtom f a x).add_measure (hAtom f a (-x))).add_measure (hAtom f (1 - 2 * a) 0)
  have hInt (f : ℝ → ℝ) : (∫ y, f y ∂atomLaw x) = a * f x + a * f (-x) + (1 - 2 * a) * f 0 := by
    have hi₊ := hAtom f a x
    have hi₋ := hAtom f a (-x)
    have hi₀ := hAtom f (1 - 2 * a) 0
    change (∫ y, f y ∂(ENNReal.ofReal a • Measure.dirac x + ENNReal.ofReal a • Measure.dirac (-x) +
      ENNReal.ofReal (1 - 2 * a) • Measure.dirac 0)) = _
    simp only [integral_add_measure (hi₊.add_measure hi₋) hi₀, integral_add_measure hi₊ hi₋,
      integral_smul_measure, integral_dirac, ENNReal.toReal_ofReal ha.le, ENNReal.toReal_ofReal ha',
      smul_eq_mul]
  have hpow (j : ℕ) : 2 * a * |x| ^ j ≤ (j.factorial : ℝ) / 2 := by
    have hp := (div_le_iff₀ (Nat.cast_pos.2 (Nat.factorial_pos j))).1
      (Real.pow_div_factorial_le_exp (abs_nonneg x) j)
    have he : 2 * a * Real.exp |x| = 1 / 2 := by
      dsimp [a, atomWeight]
      rw [Real.exp_neg]
      field_simp [Real.exp_ne_zero]
      <;> ring
    calc
      _ ≤ (2 * a) * (Real.exp |x| * (j.factorial : ℝ)) := mul_le_mul_of_nonneg_left hp (by positivity)
      _ = _ := by rw [← mul_assoc, he, div_eq_mul_inv]; ring
  refine ⟨⟨?_⟩, ?_, ?_, fun j => ⟨hi _, ?_⟩⟩
  · change (ENNReal.ofReal a • Measure.dirac x + ENNReal.ofReal a • Measure.dirac (-x) +
      ENNReal.ofReal (1 - 2 * a) • Measure.dirac 0) Set.univ = 1
    simp only [Measure.add_apply, MeasurableSet.univ, Measure.smul_apply, Measure.dirac_apply_of_mem,
      Set.mem_univ, smul_eq_mul, mul_one]
    rw [← ENNReal.ofReal_add ha.le ha.le, ← ENNReal.ofReal_add (by positivity) ha']
    simp [show a + a + (1 - 2 * a) = 1 by ring]
  · rw [hInt]
    ring
  · rw [hInt]
    have hh := hpow 2
    norm_num [sq_abs] at hh
    nlinarith only [hh]
  · rw [hInt, abs_neg]
    have hzero : |(0 : ℝ)| ^ j ≤ 1 := by
      simpa using (pow_le_pow_left₀ (show (0 : ℝ) ≤ 0 by rfl) (zero_le_one' ℝ) j)
    have hj : (0 : ℝ) ≤ (j.factorial : ℝ) := Nat.cast_nonneg _
    nlinarith only [hpow j, mul_le_mul_of_nonneg_left hzero ha', hj]

/-- The forced atom has positive mass in every finite product, including the empty product. -/
private theorem atom_product_mass {N n : ℕ} (W : Idx N n → ℝ) :
    ENNReal.ofReal (∏ e, atomWeight (W e)) ≤ prodLaw (fun e => atomLaw (W e)) {W} := by
  letI (e : Idx N n) : IsProbabilityMeasure (atomLaw (W e)) := (atomLaw_inClass (W e)).prob
  rw [prodLaw, Measure.pi_singleton, ENNReal.ofReal_prod_of_nonneg (fun e _ => by unfold atomWeight; positivity)]
  refine Finset.prod_le_prod' fun e _ => ?_
  unfold atomLaw
  simp only [Measure.add_apply, measurableSet_singleton, Measure.smul_apply, smul_eq_mul,
    Measure.dirac_apply_of_mem (Set.mem_singleton _), mul_one]
  exact le_self_add.trans le_self_add

/-- One envelope controls the centered field at all scalar parameters, including draw-dependent ones. -/
theorem uniform_fluctuations (hs : SmoothPrefix P.encoded K) (hf : PolySmooth f)
    (k : ℕ) (hk : 0 < k) :
    ∃ (D : ℕ) (C : ℝ) (Z : (n : ℕ) → PrimitiveDraw M V n → ℝ),
      (∀ n, Measurable (Z n)) ∧
      (∀ n, Integrable (fun x => |Z n x| ^ (2 * k)) (drawLaw E V n) ∧
        ∫ x, |Z n x| ^ (2 * k) ∂drawLaw E V n ≤ C / ((n : ℝ) + 1) ^ k) ∧
      ∀ n c x, |P.avg f c x - readoutMean P E f n c| ≤ |Z n x| * (1 + ‖c‖) ^ D := by
  classical
  let N := (M + 1) + V
  let q := 2 * k
  have hq : 0 < q := by dsimp [q]; omega
  have hqs : q - 1 + 1 = q := Nat.sub_add_cancel hq
  let J := Σ r : Fin (d + 1), Fin r.val → Fin d
  let indices (j : J) := List.ofFn j.2
  let μ := drawLaw E V
  let mean := readoutMean P E f
  let G (n : ℕ) (c : Fin d → ℝ) (x : PrimitiveDraw M V n) := P.avg f c x - mean n c
  let G' (n : ℕ) (z : (Fin d → ℝ) × (Idx N n → ℝ)) := P.encoded.avg f z.1 n z.2 - mean n z.1
  let jet (n : ℕ) (j : J) (x : PrimitiveDraw M V n) (u : Fin d → ℝ) :=
    scalarPartial (indices j) (fun c => G n c x) u
  obtain ⟨hmean, _, B, b, hB⟩ := mean_scalar_stability P E hs hf
  have hv := (readout_partials P.encoded hs hf (fun r => (r.factorial : ℝ) + 1)).1
  obtain ⟨A, a, hA⟩ := hv.moments [] 0 1
  choose lift hlaw hmatch using fun n => gaussian_completion M V n
  let W (n : ℕ) (x : PrimitiveDraw M V n) := lift n (x, 0)
  have hW (n : ℕ) : Measurable (W n) := (hlaw n).measurable.comp (measurable_id.prodMk measurable_const)
  have hcomp (n : ℕ) (x : PrimitiveDraw M V n) :
      (fun c => P.encoded.avg f c n (W n x)) = fun c => P.avg f c x :=
    funext fun c => avg_of_completion P (hmatch n x 0) f c
  have hG' (n : ℕ) : ContDiff ℝ ∞ (G' n) := (hv.smooth n ()).sub ((hmean n).comp contDiff_fst)
  have hjetEq (n : ℕ) (j : J) (x : PrimitiveDraw M V n) (u : Fin d → ℝ) :
      jet n j x u = scalarPartial (indices j) (fun c => G' n (c, W n x)) u := by
    have he : (fun c => G n c x) = (fun c => G' n (c, W n x)) :=
      funext fun c => congrArg (fun y => y - mean n c) (congrFun (hcomp n x) c).symm
    simp only [jet, he]
  have hjetMeas (n : ℕ) (j : J) : Measurable (fun z : PrimitiveDraw M V n × (Fin d → ℝ) =>
      jet n j z.1 z.2) := by
    simp_rw [hjetEq]
    exact (scalarPartial_prod_smooth (hG' n) (indices j)).continuous.measurable.comp
      (measurable_snd.prodMk ((hW n).comp measurable_fst))
  have hjetCont (n : ℕ) (j : J) (x : PrimitiveDraw M V n) : Continuous (jet n j x) := by
    rw [funext (hjetEq n j x)]
    exact (scalarPartial_prod_smooth (hG' n) (indices j)).continuous.comp
      (continuous_id.prodMk continuous_const)
  choose B₀ a₀ h₀ using fun j : J => centered_scalar_jets P E hs hf (indices j) k hk
  let s₀ : ℕ := Finset.univ.sup a₀
  let s := s₀ + (d + 1)
  let D := max (max a (b + 1)) s
  let base (u : Fin d → ℝ) := 1 + ‖u‖
  have hbase (u : Fin d → ℝ) : 1 ≤ base u := by dsimp [base]; positivity
  let T (u : Fin d → ℝ) := (base u ^ (d + 1))⁻¹
  have hT : Integrable T volume := by
    have hi : Integrable (fun u : Fin d → ℝ => (1 + ‖u‖) ^ (-((d + 1 : ℕ) : ℝ))) volume := by
      apply integrable_one_add_norm
      rw [Module.finrank_fin_fun]
      exact_mod_cast Nat.lt_succ_self d
    convert hi using 1
    funext u
    dsimp only [T, base]
    rw [Real.rpow_neg (by positivity), Real.rpow_natCast]
  let H (n : ℕ) (j : J) (x : PrimitiveDraw M V n) (u : Fin d → ℝ) :=
    ENNReal.ofReal (|jet n j x u| ^ q / base u ^ s)
  have hH (n : ℕ) (j : J) : Measurable (fun z : PrimitiveDraw M V n × (Fin d → ℝ) => H n j z.1 z.2) := by
    exact ENNReal.measurable_ofReal.comp (((hjetMeas n j).abs.pow_const _).div (by dsimp [base]; fun_prop))
  have hHm (n : ℕ) (j : J) : Measurable (fun x => ∫⁻ u, H n j x u) :=
    Measurable.lintegral_prod_right' (hH n j)
  let L : ℝ := (Fintype.card J : ℝ) ^ (q - 1)
  let S : ℝ := L * (2 : ℝ) ^ s
  let U (n : ℕ) (x : PrimitiveDraw M V n) := ENNReal.ofReal S * ∑ j, ∫⁻ u, H n j x u
  have hU (n : ℕ) : Measurable (U n) := by
    exact measurable_const.mul (Finset.measurable_fun_sum Finset.univ fun j _ => hHm n j)
  let C := S * ∑ j : J, |B₀ j| * (∫ u, T u)
  have hC : 0 ≤ C := mul_nonneg (by dsimp [S, L]; positivity)
    (Finset.sum_nonneg fun j _ => mul_nonneg (abs_nonneg _) (integral_nonneg fun u => by dsimp [T]; positivity))
  have hmoment (n : ℕ) : (∫⁻ x, U n x ∂μ n) ≤ ENNReal.ofReal (C / ((n : ℝ) + 1) ^ k) := by
    let den := ((n : ℝ) + 1) ^ k
    have hden : 0 < den := by dsimp [den]; positivity
    have hj (j : J) : (∫⁻ x, (∫⁻ u, H n j x u) ∂μ n) ≤
        ENNReal.ofReal ((|B₀ j| * (∫ u, T u)) / den) := by
      rw [lintegral_lintegral_swap (hH n j).aemeasurable]
      calc
        _ ≤ ∫⁻ u, ENNReal.ofReal ((|B₀ j| / den) * T u) := by
          apply lintegral_mono
          intro u
          obtain ⟨hi, hle⟩ := h₀ j n u
          change Integrable (fun x => |jet n j x u| ^ q) (μ n) at hi
          change (∫ x, |jet n j x u| ^ q ∂μ n) ≤ B₀ j * base u ^ a₀ j / den at hle
          simp only [H]
          rw [← ofReal_integral_eq_lintegral_ofReal (hi.div_const _) (ae_of_all _ fun _ => by positivity), integral_div]
          apply ENNReal.ofReal_le_ofReal
          have ha : a₀ j ≤ s₀ := Finset.le_sup (f := a₀) (Finset.mem_univ j)
          have hle' : B₀ j * base u ^ a₀ j ≤ |B₀ j| * base u ^ s₀ := by
            exact (mul_le_mul_of_nonneg_right (le_abs_self _) (by positivity)).trans
              (mul_le_mul_of_nonneg_left (pow_le_pow_right₀ (hbase u) ha) (abs_nonneg _))
          refine (div_le_div_of_nonneg_right
            (hle.trans (div_le_div_of_nonneg_right hle' hden.le)) (by positivity)).trans_eq ?_
          dsimp only [s, T]
          rw [pow_add]
          have hu : 0 < base u := zero_lt_one.trans_le (hbase u)
          field_simp [hu.ne', hden.ne']
          <;> ring
        _ = _ := by
          rw [← ofReal_integral_eq_lintegral_ofReal (hT.const_mul _) (ae_of_all _ fun _ => by positivity),
            integral_const_mul]
          congr 1
          ring
    change (∫⁻ x, (ENNReal.ofReal S * ∑ j, (∫⁻ u, H n j x u)) ∂μ n) ≤ ENNReal.ofReal (C / den)
    rw [lintegral_const_mul _ (Finset.measurable_fun_sum Finset.univ fun j _ => hHm n j),
      lintegral_finsetSum _ (fun j _ => hHm n j)]
    refine mul_le_mul_left' (Finset.sum_le_sum fun j _ => hj j) _ |>.trans_eq ?_
    change _ = ENNReal.ofReal ((S * ∑ j : J, |B₀ j| * ∫ u, T u) / den)
    rw [← ENNReal.ofReal_sum_of_nonneg (fun j _ => by positivity), ← ENNReal.ofReal_mul (by dsimp [S, L]; positivity),
      ← Finset.sum_div, ← mul_div_assoc]

  -- Every cube starts at the parameter being evaluated, so its weight is comparable to the global weight.
  have hqD : s ≤ D * q := (le_max_right _ _).trans (Nat.le_mul_of_pos_right _ hq)
  have hlocal (n : ℕ) (x : PrimitiveDraw M V n) (c : Fin d → ℝ) :
      ENNReal.ofReal (|G n c x| ^ q / base c ^ (D * q)) ≤ U n x := by
    let box := Set.Icc c (c + 1)
    let λbox := volume.restrict box
    have hbox : MeasurableSet box := measurableSet_Icc
    letI : IsProbabilityMeasure λbox := ⟨by
      rw [Measure.restrict_apply_univ, Real.volume_Icc_pi]
      simp [Pi.add_apply, Pi.one_apply]⟩
    let m (j : J) := ∫ u, |jet n j x u| ∂λbox
    let m' (j : J) := ∫ u, |jet n j x u| ^ q ∂λbox
    have hm (j : J) : 0 ≤ m j := integral_nonneg fun u => abs_nonneg _
    have hm' (j : J) : 0 ≤ m' j := integral_nonneg fun u => by positivity
    have hG : ContDiff ℝ ∞ (fun u => G n u x) := by
      have he : (fun u => G n u x) = (fun u => G' n (u, W n x)) :=
        funext fun u => congrArg (fun y => y - mean n u) (congrFun (hcomp n x) u).symm
      rw [he]
      exact (hG' n).comp (contDiff_id.prodMk contDiff_const)
    have hsum : |G n c x| ≤ ∑ j : J, m j := by
      rw [Fintype.sum_sigma]
      have hc : c ∈ box := ⟨le_rfl, fun i => by simp [Pi.add_apply, Pi.one_apply]⟩
      simpa only [m, λbox, box, indices, jet, Fin.sum_univ_eq_sum_range] using
        (unit_cube_jet_bound (fun u => G n u x) hG c c hc)
    have hjI (j : J) : Integrable (fun u => |jet n j x u| ^ q) λbox :=
      ((hjetCont n j x).abs.pow q).continuousOn.integrableOn_compact isCompact_Icc
    have hJensen (j : J) : m j ^ q ≤ m' j := by
      exact (convexOn_pow q).map_integral_le (continuous_pow q).continuousOn isClosed_Ici
        (ae_of_all _ fun u => abs_nonneg _)
        ((hjetCont n j x).abs.continuousOn.integrableOn_compact isCompact_Icc) (hjI j)
    have hpow : |G n c x| ^ q ≤ L * ∑ j : J, m' j := by
      calc
        _ ≤ (∑ j : J, m j) ^ q := pow_le_pow_left₀ (abs_nonneg _) hsum _
        _ ≤ L * ∑ j : J, m j ^ q := by
          simpa only [L, Finset.card_univ, hqs] using
            (pow_sum_le_card_mul_sum_pow (s := Finset.univ) (fun j _ => hm j) (q - 1))
        _ ≤ _ := mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun j _ => hJensen j) (by dsimp [L]; positivity)
    have hcompare (u : Fin d → ℝ) (hu : u ∈ box) :
        base u ^ s ≤ (2 : ℝ) ^ s * base c ^ (D * q) := by
      have hdist : ‖u - c‖ ≤ 1 := (pi_norm_le_iff_of_nonneg zero_le_one).2 fun i => by
        rw [Pi.sub_apply, Real.norm_eq_abs, abs_le]
        have ha : c i ≤ u i := hu.1 i
        have hb : u i ≤ c i + 1 := hu.2 i
        constructor <;> linarith
      have hnorm : ‖u‖ ≤ 1 + ‖c‖ := by
        simpa only [sub_add_cancel] using (norm_add_le (u - c) c).trans (add_le_add_right hdist _)
      have hbase' : base u ≤ 2 * base c := by dsimp [base]; linarith [norm_nonneg c]
      calc
        _ ≤ (2 * base c) ^ s := pow_le_pow_left₀ (by positivity) hbase' _
        _ ≤ _ := by rw [mul_pow]; exact mul_le_mul_of_nonneg_left (pow_le_pow_right₀ (hbase c) hqD) (by positivity)
    let den := base c ^ (D * q)
    have hden : 0 < den := pow_pos (zero_lt_one.trans_le (hbase c)) _
    have hj (j : J) : ENNReal.ofReal (m' j / den) ≤ ENNReal.ofReal ((2 : ℝ) ^ s) * ∫⁻ u, H n j x u := by
      dsimp only [m']
      rw [← integral_div, ofReal_integral_eq_lintegral_ofReal ((hjI j).div_const _) (ae_of_all _ fun _ => by positivity)]
      change (∫⁻ u in box, ENNReal.ofReal (|jet n j x u| ^ q / den)) ≤ _
      calc
        _ ≤ ∫⁻ u in box, ENNReal.ofReal ((2 : ℝ) ^ s) * H n j x u := by
          apply setLIntegral_mono' hbox
          intro u hu
          rw [H, ← ENNReal.ofReal_mul (by positivity)]
          apply ENNReal.ofReal_le_ofReal
          rw [← mul_div_assoc]
          apply (div_le_div_iff₀ hden (pow_pos (zero_lt_one.trans_le (hbase u)) _)).2
          calc
            _ ≤ |jet n j x u| ^ q * ((2 : ℝ) ^ s * den) :=
              mul_le_mul_of_nonneg_left (hcompare u hu) (by positivity)
            _ = _ := by ring
        _ ≤ _ := by
          rw [lintegral_const_mul' _ _ ENNReal.ofReal_ne_top]
          exact mul_le_mul_left' (lintegral_mono' Measure.restrict_le_self le_rfl) _
    change ENNReal.ofReal (|G n c x| ^ q / den) ≤ _
    calc
      _ ≤ ENNReal.ofReal (L * ∑ j : J, m' j / den) := by
        apply ENNReal.ofReal_le_ofReal
        rw [← Finset.sum_div, mul_div_assoc]
        exact div_le_div_of_nonneg_right hpow hden.le
      _ = ENNReal.ofReal L * ∑ j : J, ENNReal.ofReal (m' j / den) := by
        rw [ENNReal.ofReal_mul (by dsimp [L]; positivity), ENNReal.ofReal_sum_of_nonneg (fun j _ => div_nonneg (hm' j) hden.le)]
      _ ≤ ENNReal.ofReal L * ∑ j : J, ENNReal.ofReal ((2 : ℝ) ^ s) * ∫⁻ u, H n j x u :=
        mul_le_mul_left' (Finset.sum_le_sum fun j _ => hj j) _
      _ = U n x := by
        rw [U, S, ← Finset.mul_sum, ← mul_assoc, ENNReal.ofReal_mul (by dsimp [L]; positivity)]

  -- On the null set of infinite weighted integrals use a finite bound on the executed value itself.
  let mass (n : ℕ) (x : PrimitiveDraw M V n) := ∏ e, atomWeight (W n x e)
  have hmass (n : ℕ) (x : PrimitiveDraw M V n) : 0 < mass n x :=
    Finset.prod_pos fun e _ => div_pos (Real.exp_pos _) (by norm_num)
  let fallback (n : ℕ) (x : PrimitiveDraw M V n) := |A| / mass n x + (|mean n 0| + |B|)
  have hfallback (n : ℕ) (x : PrimitiveDraw M V n) (c : Fin d → ℝ) :
      |G n c x| ≤ fallback n x * base c ^ D := by
    let ν (e : Idx N n) := atomLaw (W n x e)
    have hν (e : Idx N n) : InClass (fun r => (r.factorial : ℝ) + 1) (ν e) := atomLaw_inClass _
    haveI := isProbabilityMeasure_prodLaw hν
    have hv := hA n () c ν hν [] (by simp)
    have hI : Integrable (fun U => |P.encoded.avg f c n U|) (prodLaw ν) := by
      simpa only [spd, scalarPartial, pow_one] using hv.1
    have hE : (∫ U, |P.encoded.avg f c n U| ∂prodLaw ν) ≤ |A| * base c ^ a := by
      have h := hv.2.trans (mul_le_mul_of_nonneg_right (le_abs_self A) (by positivity : 0 ≤ base c ^ a))
      simpa only [spd, scalarPartial, pow_one] using h
    have havg : |P.avg f c x| ≤ |A| / mass n x * base c ^ a := by
      rw [← congrFun (hcomp n x) c]
      let v := |P.encoded.avg f c n (W n x)|
      by_cases hv : v = 0
      · change v ≤ _
        rw [hv]
        positivity
      have hv' : 0 < v := lt_of_le_of_ne (abs_nonneg _) hv.symm
      have hsingle : ({W n x} : Set (Idx N n → ℝ)) ⊆ {Y | v ≤ |P.encoded.avg f c n Y|} := by
        intro Y hY
        have he : Y = W n x := Set.mem_singleton_iff.1 hY
        subst Y
        exact le_rfl
      have hM := (atom_product_mass (W n x)).trans ((measure_mono (μ := prodLaw ν) hsingle).trans
        (meas_ge_le_ofReal_integral hI (fun _ => abs_nonneg _) hv'))
      have hh := (ENNReal.ofReal_le_ofReal_iff
        (div_nonneg (integral_nonneg fun _ => abs_nonneg _) hv'.le)).1 hM
      have hle := ((le_div_iff₀ hv').1 hh).trans hE
      rw [div_mul_eq_mul_div]
      exact (le_div_iff₀ (hmass n x)).2 (by simpa only [mul_comm v] using hle)
    have hM : |mean n c| ≤ (|mean n 0| + |B|) * base c ^ (b + 1) := by
      have h := hB n c 0
      simp only [norm_zero, add_zero, sub_zero] at h
      calc
        _ ≤ |mean n c - mean n 0| + |mean n 0| := by simpa only [sub_add_cancel] using abs_add_le (mean n c - mean n 0) (mean n 0)
        _ ≤ |B| * base c ^ b * ‖c‖ + |mean n 0| :=
          add_le_add_right (h.trans (mul_le_mul_of_nonneg_right
            (mul_le_mul_of_nonneg_right (le_abs_self B) (by positivity)) (norm_nonneg _))) _
        _ ≤ |B| * base c ^ (b + 1) + |mean n 0| * base c ^ (b + 1) := by
          refine add_le_add ?_ (le_mul_of_one_le_right (abs_nonneg _) (one_le_pow₀ (hbase _) ))
          rw [pow_succ, ← mul_assoc]
          exact mul_le_mul_of_nonneg_left (by dsimp [base]; linarith) (by positivity)
        _ = _ := by ring
    calc
      _ ≤ |P.avg f c x| + |mean n c| := abs_sub _ _
      _ ≤ |A| / mass n x * base c ^ D + (|mean n 0| + |B|) * base c ^ D := by
        refine add_le_add (havg.trans ?_) (hM.trans ?_)
        · exact mul_le_mul_of_nonneg_left (pow_le_pow_right₀ (hbase _) (le_trans (le_max_left _ _) (le_max_left _ _))) (by positivity)
        · exact mul_le_mul_of_nonneg_left (pow_le_pow_right₀ (hbase _) (le_trans (le_max_right _ _) (le_max_left _ _))) (by positivity)
      _ = _ := by dsimp [fallback]; ring
  let Z (n : ℕ) (x : PrimitiveDraw M V n) :=
    if U n x = ∞ then fallback n x else (U n x).toReal ^ (1 / (q : ℝ))
  have hZ (n : ℕ) : Measurable (Z n) := by
    have hm : Measurable (mass n) := Finset.measurable_fun_prod Finset.univ fun e _ =>
      (Real.continuous_exp.comp (continuous_neg.comp continuous_abs)).measurable.comp
        ((measurable_pi_apply e).comp (hW n)) |>.div_const 4
    have hroot : Measurable (fun x => (U n x).toReal ^ (1 / (q : ℝ))) :=
      (Real.continuous_rpow_const (by positivity : 0 ≤ 1 / (q : ℝ))).measurable.comp (hU n).ennreal_toReal
    exact (measurableSet_eq_fun (hU n) measurable_const).ite
      ((measurable_const.div hm).add measurable_const) hroot
  have zpow (n : ℕ) (x : PrimitiveDraw M V n) (hx : U n x ≠ ∞) :
      |Z n x| ^ q = (U n x).toReal := by
    rw [Z, if_neg hx, abs_of_nonneg (Real.rpow_nonneg ENNReal.toReal_nonneg _), ← Real.rpow_natCast,
      ← Real.rpow_mul ENNReal.toReal_nonneg]
    have hq' : (q : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hq.ne'
    rw [one_div_mul_cancel hq', Real.rpow_one]
  refine ⟨D, C, Z, hZ, fun n => ?_, fun n c x => ?_⟩
  · have hfin := (lt_of_le_of_lt (hmoment n) ENNReal.ofReal_lt_top).ne
    have hz : (∫⁻ x, ENNReal.ofReal (|Z n x| ^ q) ∂μ n) = ∫⁻ x, U n x ∂μ n := by
      apply lintegral_congr_ae
      filter_upwards [ae_lt_top (hU n) hfin] with x hx
      rw [zpow n x hx.ne, ENNReal.ofReal_toReal hx.ne]
    have hI : Integrable (fun x => |Z n x| ^ q) (μ n) := by
      refine ⟨((hZ n).abs.pow_const q).aestronglyMeasurable, ?_⟩
      rw [hasFiniteIntegral_iff_enorm, lintegral_enorm_of_nonneg (fun _ => by positivity), hz]
      exact lt_top_iff_ne_top.2 hfin
    refine ⟨hI, (ENNReal.ofReal_le_ofReal_iff (by positivity)).1 ?_⟩
    rw [ofReal_integral_eq_lintegral_ofReal hI (ae_of_all _ fun _ => by positivity), hz]
    exact hmoment n
  · by_cases hx : U n x = ∞
    · have hnn : 0 ≤ fallback n x := by dsimp [fallback]; positivity
      simpa only [Z, if_pos hx, abs_of_nonneg hnn] using hfallback n x c
    · have hh := hlocal n x c
      rw [← ENNReal.ofReal_toReal hx] at hh
      have hr := (ENNReal.ofReal_le_ofReal_iff ENNReal.toReal_nonneg).1 hh
      have hpow : |G n c x| ^ q ≤ (|Z n x| * base c ^ D) ^ q := by
        rw [mul_pow, ← pow_mul, zpow n x hx]
        exact (div_le_iff₀ (pow_pos (zero_lt_one.trans_le (hbase c)) _)).1 hr
      exact (pow_le_pow_iff_left₀ (abs_nonneg _) (by positivity) hq.ne').1 hpow

/-- The sine truncation has bounded derivatives even as its range grows. -/
private def sineTrunc (t x : ℝ) : ℝ := Real.sin (t * x) / t

/-- The truncation leaves the linear term of the sine expansion unchanged. -/
private theorem sineTrunc_error {t : ℝ} (ht : 0 < t) (x : ℝ) :
    |x - sineTrunc t x| ≤ t ^ 2 / 6 * |x| ^ 3 := by
  have he : x - sineTrunc t x = (t * x - Real.sin (t * x)) / t := by
    unfold sineTrunc
    field_simp [ht.ne']
  rw [he, abs_div, abs_of_pos ht]
  calc
    _ ≤ (|t * x| ^ 3 / 6) / t := div_le_div_of_nonneg_right (Real.abs_sub_sin_le _) ht.le
    _ = _ := by
      rw [abs_mul, abs_of_pos ht, mul_pow]
      field_simp [ht.ne']
      <;> ring

/-- The first three derivative bounds are common to all truncation scales in (0, 1]. -/
private theorem sineTrunc_derivs {t : ℝ} (ht : 0 < t) (ht₁ : t ≤ 1) (x : ℝ) :
    |deriv (sineTrunc t) x| ≤ 1 ∧ |iteratedDeriv 2 (sineTrunc t) x| ≤ 1 ∧
      |iteratedDeriv 3 (sineTrunc t) x| ≤ 1 := by
  have hsin (y : ℝ) : HasDerivAt (fun z => Real.sin (t * z)) (Real.cos (t * y) * t) y :=
    by simpa only [id, mul_one, Function.comp_def] using
      (Real.hasDerivAt_sin (t * y)).comp y ((hasDerivAt_id y).const_mul t)
  have hcos (y : ℝ) : HasDerivAt (fun z => Real.cos (t * z)) (-Real.sin (t * y) * t) y :=
    by simpa only [id, mul_one, Function.comp_def] using
      (Real.hasDerivAt_cos (t * y)).comp y ((hasDerivAt_id y).const_mul t)
  have h₁ : deriv (sineTrunc t) = fun y => Real.cos (t * y) := by
    funext y
    change deriv (fun z => Real.sin (t * z) / t) y = _
    rw [((hsin y).div_const t).deriv, mul_div_cancel_right₀ _ ht.ne']
  have h₂ : iteratedDeriv 2 (sineTrunc t) = fun y => -Real.sin (t * y) * t := by
    rw [iteratedDeriv_succ, iteratedDeriv_one, h₁]
    funext y
    exact (hcos y).deriv
  have h₃ : iteratedDeriv 3 (sineTrunc t) = fun y => -(Real.cos (t * y) * t) * t := by
    rw [iteratedDeriv_succ, h₂]
    funext y
    exact ((hsin y).neg.mul_const t).deriv
  rw [h₁, h₂, h₃]
  refine ⟨Real.abs_cos_le_one _, ?_, ?_⟩
  · rw [abs_mul, abs_neg, abs_of_pos ht]
    nlinarith [mul_le_mul_of_nonneg_right (Real.abs_sin_le_one (t * x)) ht.le]
  · rw [abs_mul, abs_neg, abs_mul, abs_of_pos ht]
    calc |Real.cos (t * x)| * t * t ≤ 1 * t * t :=
           mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right (Real.abs_cos_le_one _) ht.le) ht.le
         _ ≤ 1 := by nlinarith [mul_le_mul_of_nonneg_right ht₁ ht.le]

/-- A bounded continuous multiplier preserves a moment estimate up to its sup norm. -/
private theorem bounded_mul_moment {N n q : ℕ} {μ : Measure (Idx N n → ℝ)}
    {a g : (Idx N n → ℝ) → ℝ} {A B : ℝ} (ha : Continuous a) (hg : Continuous g)
    (hab : ∀ W, |a W| ≤ A) (hm : MomLe μ g q B) :
    MomLe μ (fun W => a W * g W) q (A ^ q * B) := by
  have hA : 0 ≤ A := (abs_nonneg _).trans (hab 0)
  refine MomLe.of_le (ha.mul hg) (hm.1.const_mul (A ^ q)) (fun W => ?_) ?_
  · rw [abs_mul, mul_pow]
    exact mul_le_mul_of_nonneg_right (pow_le_pow_left₀ (abs_nonneg _) (hab W) _) (by positivity)
  · rw [integral_const_mul]
    exact mul_le_mul_of_nonneg_left hm.2 (pow_nonneg hA _)

/-- The Gaussian entry family uses the primitive Gaussian law after decoding. -/
private def gaussianEntries (M : ℕ) : EntryLaws M where
  law _ _ := gaussianReal 0 1
  std _ _ := std_gaussian
  moments := ⟨_, fun _ _ => inClass_of_std std_gaussian subG_gaussian.integrable_abs_pow⟩

/-- Decoding independent Gaussian blocks retains the prescribed vector and matrix law. -/
private theorem readDraw_gaussian (M V n : ℕ) :
    MeasurePreserving (readDraw (M := M) (V := V) (n := n))
      (matsLaw ((M + 1) + V) n) (primitiveLaw M V n) := by
  have he : encodedEntry (gaussianEntries M) V n = fun _ => gaussianReal 0 1 := by
    funext e
    unfold encodedEntry
    split_ifs <;> rfl
  have h := readDraw_preserving (gaussianEntries M) V n
  rw [he] at h
  exact h

/-- A fixed scalar tuple gives a measurable readout on the primitive draw. -/
private theorem primitive_avg_measurable (hf : Continuous f) (c : Fin d → ℝ) (n : ℕ) :
    Measurable (fun x : PrimitiveDraw M V n => P.avg f c x) := by
  have hrow := (OuterRate.measurable_primitive_rows P K n).comp
    (measurable_id.prodMk (measurable_const (a := c)))
  exact (Finset.measurable_fun_sum Finset.univ fun i _ =>
    hf.measurable.comp ((measurable_pi_apply i).comp hrow)).div_const (n : ℝ)

/-- The smooth scalar bias changes by O(1/√n) in the Lindeberg swap [TP4b:lemma:dc_bound]. -/
theorem mean_gaussian_comparison (hs : SmoothPrefix P.encoded K) (hf : PolySmooth f) (c₀ : Fin d → ℝ) :
    ∃ C : ℝ, ∀ n, 0 < n →
      |readoutMean P E f n c₀ - ∫ x, P.avg f c₀ x ∂primitiveLaw M V n| ≤ C / Real.sqrt n := by
  obtain ⟨m₀, hm₀⟩ := E.moments
  obtain ⟨m, hm, hγ⟩ := exists_inClass_gaussian m₀
  obtain ⟨hv, hd⟩ := readout_partials P.encoded hs hf m
  let N := (M + 1) + V
  let G (n : ℕ) : (Idx N n → ℝ) → ℝ := P.encoded.avg f c₀ n
  let t (n : ℕ) : ℝ := ((n : ℝ) + 1)⁻¹
  let F (n : ℕ) (W : Idx N n → ℝ) := sineTrunc (t n) (G n W)
  have ht (n : ℕ) : 0 < t n := by dsimp [t]; positivity
  have ht₁ (n : ℕ) : t n ≤ 1 := inv_le_one_of_one_le₀ (by dsimp [t]; positivity)
  have hG (n : ℕ) : ContDiff ℝ ∞ (G n) :=
    (hv.smooth n ()).comp (contDiff_const.prodMk contDiff_id)
  have htr (n : ℕ) : ContDiff ℝ ∞ (sineTrunc (t n)) := by
    unfold sineTrunc
    exact (Real.contDiff_sin.comp (contDiff_const.mul contDiff_id)).div_const _
  have hF (n : ℕ) : ContDiff ℝ ∞ (F n) := (htr n).comp (hG n)
  have hFb (n : ℕ) : ∃ B, ∀ W, |F n W| ≤ B := by
    refine ⟨1 / t n, fun W => ?_⟩
    rw [F, sineTrunc, abs_div, abs_of_pos (ht n)]
    exact div_le_div_of_nonneg_right (Real.abs_sin_le_one _) (ht n).le
  have hE (n : ℕ) (e : Idx N n) : InClass m (encodedEntry E V n e) ∧
      ∫ x, x ^ 2 ∂encodedEntry E V n e = 1 := by
    unfold encodedEntry
    split_ifs with he
    · exact ⟨hm _ (hm₀ _ _), (E.std _ _).var⟩
    · exact ⟨hγ, std_gaussian.var⟩
  have hmoment (q : ℕ) : ∃ B, ∀ n (ν : Idx N n → Measure ℝ), (∀ e, InClass m (ν e)) →
      ∀ (e : Idx N n) (es : List (Idx N n)), es.length ≤ 2 →
        MomLe (prodLaw ν) (fun W => (n : ℝ) * spd (e :: es) (G n) W) q B := by
    obtain ⟨B, D, hB⟩ := hd.moments [] 2 q
    refine ⟨B * (1 + ‖c₀‖) ^ D, fun n ν hν e es hes => ?_⟩
    have hd₁ := hB n e c₀ ν hν es hes
    change MomLe (prodLaw ν) (spd es (fun W => (n : ℝ) * dir e (G n) W)) q _ at hd₁
    rwa [spd_const_mul _ ((hG n).dir e) es] at hd₁
  obtain ⟨B₂, h₂⟩ := hmoment 2
  obtain ⟨B₄, h₄⟩ := hmoment 4
  obtain ⟨B₆, h₆⟩ := hmoment 6
  let C := 3 ^ (2 : ℕ) * (1 + (3 ^ (2 : ℕ) * (1 + (B₆ + 9 * ((B₄ + B₄) / 2))) + B₂))
  have hcubic (n : ℕ) (hn : 1 ≤ n) (ν : Idx N n → Measure ℝ) (hν : ∀ e, InClass m (ν e))
      (e : Idx N n) : MomLe (prodLaw ν) (spd [e, e, e] (F n)) 2 (C / (n : ℝ) ^ 2) := by
    haveI := isProbabilityMeasure_prodLaw hν
    have hn₁ : (1 : ℝ) ≤ n := Nat.one_le_cast.2 hn
    have hn₀ : (0 : ℝ) < n := zero_lt_one.trans_le hn₁
    let a (W : Idx N n → ℝ) := (n : ℝ) * dir e (G n) W
    let b (W : Idx N n → ℝ) := (n : ℝ) * dir e (dir e (G n)) W
    let c (W : Idx N n → ℝ) := (n : ℝ) * dir e (dir e (dir e (G n))) W
    have ha : Continuous a := continuous_const.mul ((hG n).dir e).continuous
    have hb : Continuous b := continuous_const.mul (((hG n).dir e).dir e).continuous
    have hc : Continuous c := continuous_const.mul ((((hG n).dir e).dir e).dir e).continuous
    have ma : MomLe (prodLaw ν) (fun W => a W ^ 3) 2 B₆ := by
      simpa only [MomLe, abs_pow, ← pow_mul] using h₆ n ν hν e [] (by simp)
    have mab : MomLe (prodLaw ν) (fun W => a W * b W) 2 ((B₄ + B₄) / 2) :=
      MomLe.mul ha hb (h₄ n ν hν e [] (by simp)) (h₄ n ν hν e [e] (by simp))
    have mc : MomLe (prodLaw ν) c 2 B₂ := h₂ n ν hν e [e, e] (by simp)
    let h := sineTrunc (t n)
    let u W := iteratedDeriv 3 h (G n W) / (n : ℝ) ^ 2
    let v W := 3 * iteratedDeriv 2 h (G n W) / (n : ℝ)
    let w W := deriv h (G n W)
    have hdif (j : ℕ) : Continuous (iteratedDeriv j h) := (htr n).continuous_iteratedDeriv j (by simp)
    have hu : Continuous u := ((hdif 3).comp (hG n).continuous).div_const _
    have hv' : Continuous v := (continuous_const.mul ((hdif 2).comp (hG n).continuous)).div_const _
    have hw : Continuous w := by simpa only [w, iteratedDeriv_one] using (hdif 1).comp (hG n).continuous
    have mu := bounded_mul_moment hu (ha.pow 3) (A := 1) (fun W => by
      rw [u, abs_div, abs_of_nonneg (by positivity : 0 ≤ (n : ℝ) ^ 2)]
      refine (div_le_div_of_nonneg_right (sineTrunc_derivs (ht n) (ht₁ n) _).2.2 (by positivity)).trans ?_
      exact (div_le_iff₀ (pow_pos hn₀ 2)).2 (by simpa using one_le_pow₀ hn₁)) ma
    have mv := bounded_mul_moment hv' (ha.mul hb) (A := 3) (fun W => by
      rw [v, abs_div, abs_mul, abs_of_nonneg hn₀.le, show |(3 : ℝ)| = 3 by norm_num]
      apply (div_le_iff₀ hn₀).2
      exact mul_le_mul_of_nonneg_left ((sineTrunc_derivs (ht n) (ht₁ n) _).2.1.trans hn₁) (by norm_num)) mab
    have mw := bounded_mul_moment hw hc (A := 1) (fun W => (sineTrunc_derivs (ht n) (ht₁ n) _).1) mc
    have hsum : MomLe (prodLaw ν) (fun W => (n : ℝ) * spd [e, e, e] (F n) W) 2 C := by
      have heq : (fun W => (n : ℝ) * spd [e, e, e] (F n) W) =
          fun W => (u W * a W ^ 3 + v W * (a W * b W)) + w W * c W := by
        funext W
        rw [congrFun (spd_cubic (htr n) (hG n) e) W]
        dsimp only [u, v, w, a, b, c, h]
        field_simp [hn₀.ne']
        <;> ring
      rw [heq]
      simpa only [C, one_pow, one_mul, show (3 : ℝ) ^ (2 : ℕ) = 9 by norm_num] using
        MomLe.add ((hu.mul (ha.pow 3)).add (hv'.mul (ha.mul hb))) (hw.mul hc)
          (MomLe.add (hu.mul (ha.pow 3)) (hv'.mul (ha.mul hb)) mu mv) mw
    have hscale : (fun W => (n : ℝ)⁻¹ * ((n : ℝ) * spd [e, e, e] (F n) W)) =
        spd [e, e, e] (F n) := by
      funext W
      rw [← mul_assoc, inv_mul_cancel₀ hn₀.ne', one_mul]
    have hz := MomLe.const_mul (C := (n : ℝ)⁻¹) (c := (n : ℝ)⁻¹)
      (by rw [abs_of_pos (inv_pos.2 hn₀)])
      (continuous_const.mul (((hF n).spd [e, e, e]).continuous)) hsum
    simpa only [hscale, inv_pow, inv_mul_eq_div] using hz
  obtain ⟨A, hA⟩ := lindeberg_of_cubic F hF hFb m hE hγ C hcubic
  obtain ⟨B, D, hB⟩ := hv.moments [] 0 3
  let H := |B| * (1 + ‖c₀‖) ^ D
  have herr (n : ℕ) (hn : 0 < n) (ν : Idx N n → Measure ℝ) (hν : ∀ e, InClass m (ν e)) :
      |(∫ W, G n W ∂prodLaw ν) - ∫ W, F n W ∂prodLaw ν| ≤ H / Real.sqrt n := by
    haveI := isProbabilityMeasure_prodLaw hν
    have hI : MomLe (prodLaw ν) (G n) 3 (B * (1 + ‖c₀‖) ^ D) := hB n () c₀ ν hν [] (by simp)
    have hFi : Integrable (F n) (prodLaw ν) := Integrable.of_bound (hF n).continuous.aestronglyMeasurable (1 / t n)
      (ae_of_all _ fun W => by
        rw [Real.norm_eq_abs, F, sineTrunc, abs_div, abs_of_pos (ht n)]
        exact div_le_div_of_nonneg_right (Real.abs_sin_le_one _) (ht n).le)
    have hGi : Integrable (G n) (prodLaw ν) := by
      refine ((integrable_const (1 : ℝ)).add hI.1).mono' (hG n).continuous.aestronglyMeasurable ?_
      exact ae_of_all _ fun W => by
        rw [Real.norm_eq_abs]
        by_cases hx : |G n W| ≤ 1
        · linarith [pow_nonneg (abs_nonneg (G n W)) 3]
        · linarith [le_self_pow₀ (le_of_not_ge hx) (by norm_num : (3 : ℕ) ≠ 0)]
    have hrt : Real.sqrt n ≤ (n : ℝ) + 1 := by
      have hn₀ : (0 : ℝ) ≤ n := Nat.cast_nonneg _
      have h := Real.sqrt_le_sqrt (show (n : ℝ) ≤ ((n : ℝ) + 1) ^ 2 by nlinarith [sq_nonneg (n : ℝ)])
      simpa only [Real.sqrt_sq (by positivity : 0 ≤ (n : ℝ) + 1)] using h
    have htBound : t n ^ 2 / 6 ≤ 1 / Real.sqrt n := by
      calc
        _ ≤ t n := by nlinarith [ht n, mul_le_mul_of_nonneg_left (ht₁ n) (ht n).le]
        _ = 1 / ((n : ℝ) + 1) := (one_div _).symm
        _ ≤ _ := one_div_le_one_div_of_le (Real.sqrt_pos.2 (Nat.cast_pos.2 hn)) hrt
    rw [← integral_sub hGi hFi]
    calc
      _ ≤ ∫ W, |G n W - F n W| ∂prodLaw ν := abs_integral_le_integral_abs
      _ ≤ ∫ W, (t n ^ 2 / 6) * |G n W| ^ 3 ∂prodLaw ν :=
        integral_mono (hGi.sub hFi).abs (hI.1.const_mul _) fun W => sineTrunc_error (ht n) (G n W)
      _ ≤ H / Real.sqrt n := by
        rw [integral_const_mul]
        calc
          _ ≤ (1 / Real.sqrt n) * H := mul_le_mul htBound
            (hI.2.trans (mul_le_mul_of_nonneg_right (le_abs_self B) (by positivity)))
            (integral_nonneg fun _ => by positivity) (by positivity)
          _ = _ := one_div_mul_eq_div
  refine ⟨H + A + H, fun n hn => ?_⟩
  have hleft : (∫ W, G n W ∂prodLaw (encodedEntry E V n)) = readoutMean P E f n c₀ := by
    have hd := readDraw_preserving E V n
    simp only [G, avg_readDraw, readoutMean, ← hd.map_eq]
    exact (integral_map hd.measurable.aemeasurable
      (primitive_avg_measurable P hf.1.continuous c₀ n).aestronglyMeasurable).symm
  have hright : (∫ W, G n W ∂matsLaw N n) = ∫ x, P.avg f c₀ x ∂primitiveLaw M V n := by
    have hd := readDraw_gaussian M V n
    simp only [G, avg_readDraw, ← hd.map_eq]
    exact (integral_map hd.measurable.aemeasurable
      (primitive_avg_measurable P hf.1.continuous c₀ n).aestronglyMeasurable).symm
  rw [← hleft, ← hright]
  have h₁ := herr n hn (encodedEntry E V n) (fun e => (hE n e).1)
  have h₂ := hA n hn
  have h₃ : |(∫ W, F n W ∂matsLaw N n) - ∫ W, G n W ∂matsLaw N n| ≤ H / Real.sqrt n := by
    rw [abs_sub_comm]
    exact herr n hn (fun _ => gaussianReal 0 1) (fun _ => hγ)
  refine (abs_sub_le _ (∫ W, F n W ∂prodLaw (encodedEntry E V n)) _).trans ?_
  refine (add_le_add h₁ ((abs_sub_le _ (∫ W, F n W ∂matsLaw N n) _).trans (add_le_add h₂ h₃))).trans_eq ?_
  ring

/-- Freeze the scalar tuple before applying the zero-input Gaussian rate. -/
private theorem frozen_gaussian_rate (hs : SmoothPrefix P.encoded K) (hf : PolySmooth f)
    (c₀ : Fin d → ℝ) : OuterRate.RootRate (primitiveLaw M V)
      (fun n x => P.avg f c₀ x - P.encoded.ketAvg f c₀) := by
  let N := (M + 1) + V
  let Q : ScalarProgram N d := { P.encoded with
    kernel := fun _ => P.encoded.kernel c₀
    regular := fun j => by
      obtain ⟨L, p, hL⟩ := kernPL_at P.encoded c₀ j
      let proj : (Fin d → ℝ) × Slots j (P.encoded.order j) →+ Slots j (P.encoded.order j) :=
        { toFun := Prod.snd, map_zero' := rfl, map_add' := fun _ _ => rfl }
      exact ⟨|L|, p, Limits.PLn.comp_hom hL proj norm_snd_le⟩ }
  let pack (n : ℕ) (W : Idx N n → ℝ) : OuterRate.Input N d n := (W, 0)
  let μ (n : ℕ) := (matsLaw N n).map (pack n)
  have hpack (n : ℕ) : Measurable (pack n) := measurable_id.prodMk measurable_const
  letI (n : ℕ) : IsProbabilityMeasure (μ n) :=
    (Measure.isProbabilityMeasure_map_iff (hpack n).aemeasurable).2 inferInstance
  have hμ : OuterRate.GaussianInputs μ := fun n => by
    rw [μ, Measure.map_map measurable_fst (hpack n)]
    exact Measure.map_id
  have hzero : OuterRate.RootRate μ (fun _ x => ‖x.2‖) := by
    apply (OuterRate.rootRate_map_iff pack hpack (fun _ => rfl) (fun _ => measurable_snd.norm)).2
    simpa only [pack, norm_zero] using OuterRate.rootRate_zero (matsLaw N)
  obtain ⟨L, p, hL⟩ := polySmooth_pseudoLipschitz hf
  let test (y : (Fin d → ℝ) × (Fin (K + K) → ℝ)) := f y.2
  let proj : (Fin d → ℝ) × (Fin (K + K) → ℝ) →+ (Fin (K + K) → ℝ) :=
    { toFun := Prod.snd, map_zero' := rfl, map_add' := fun _ _ => rfl }
  have ht : Limits.PLn test |L| p := Limits.PLn.comp_hom hL proj norm_snd_le
  have hr := OuterRate.encoded_scalar_rate Q hμ hzero K ht
  change OuterRate.RootRate μ (fun n x => P.encoded.avg f c₀ n x.1 - P.encoded.ketAvg f c₀) at hr
  have hG (n : ℕ) : Measurable (P.encoded.avg f c₀ n) :=
    (((readout_partials P.encoded hs hf (fun _ => 0)).1.smooth n ()).comp
      (contDiff_const.prodMk contDiff_id)).continuous.measurable
  have hmat := (OuterRate.rootRate_map_iff pack hpack (fun _ => rfl)
    (fun n => ((hG n).comp measurable_fst).sub_const (P.encoded.ketAvg f c₀))).1 hr
  apply (OuterRate.rootRate_map_iff (fun n => readDraw (M := M) (V := V) (n := n))
    (fun n => (readDraw_gaussian M V n).measurable) (fun n => (readDraw_gaussian M V n).map_eq)
    (fun n => (primitive_avg_measurable P hf.1.continuous c₀ n).sub_const (P.encoded.ketAvg f c₀))).2
  simpa only [pack, avg_readDraw] using hmat

/-- The Gaussian scalar comparison gives the deterministic centering error at a frozen input [TP4b:1219-1239]. -/
theorem mean_ket_bias (hs : SmoothPrefix P.encoded K) (hf : PolySmooth f) (c₀ : Fin d → ℝ) :
    ∀ ε : ℝ, 0 < ε → Tendsto (fun n : ℕ => (n : ℝ) ^ ((1 / 2 : ℝ) - ε) *
      (readoutMean P E f n c₀ - P.encoded.ketAvg f c₀)) atTop (𝓝 0) := by
  let μ := primitiveLaw M V
  let g (n : ℕ) := readoutMean P (gaussianEntries M) f n c₀
  let z := P.encoded.ketAvg f c₀
  have hg (n : ℕ) : g n = ∫ x, P.avg f c₀ x ∂μ n := rfl
  have hcenter : OuterRate.RootRate μ (fun n x => P.avg f c₀ x - g n) := by
    apply OuterRate.rootRate_of_even_moments
    intro k hk
    obtain ⟨B, D, hB⟩ := centered_scalar_jets P (gaussianEntries M) hs hf [] k hk
    let C := |B| * (1 + ‖c₀‖) ^ D
    refine ⟨C, fun n hn => ?_⟩
    obtain ⟨hI, hle⟩ := hB n c₀
    change Integrable (fun x => |P.avg f c₀ x - g n| ^ (2 * k)) (μ n) at hI
    change (∫ x, |P.avg f c₀ x - g n| ^ (2 * k) ∂μ n) ≤ _ at hle
    refine ⟨hI, hle.trans ?_⟩
    refine (div_le_div_of_nonneg_right ?_ (by positivity)).trans
      (div_le_div_of_nonneg_left (by dsimp [C]; positivity) (by positivity) ?_)
    · exact mul_le_mul_of_nonneg_right (le_abs_self B) (by positivity)
    · exact pow_le_pow_left₀ (Nat.cast_nonneg _) (by linarith : (n : ℝ) ≤ (n : ℝ) + 1) _
  have hket := frozen_gaussian_rate P hs hf c₀
  intro ε hε
  let a := (1 / 2 : ℝ) - ε
  have hGaussian : Tendsto (fun n : ℕ => (n : ℝ) ^ a * (g n - z)) atTop (𝓝 0) := by
    suffices hh : Tendsto (fun m : ℕ => ((m + 1 : ℕ) : ℝ) ^ a * (g (m + 1) - z)) atTop (𝓝 0) by
      exact (tendsto_add_atTop_iff_nat 1).1 hh
    apply Metric.tendsto_nhds.2
    intro δ hδ
    let t (n : ℕ) := (δ / 2) * (n : ℝ) ^ (-a)
    let A (n : ℕ) : Set (PrimitiveDraw M V n) := {x | t n ≤ |P.avg f c₀ x - g n|}
    let B (n : ℕ) : Set (PrimitiveDraw M V n) := {x | t n ≤ |P.avg f c₀ x - z|}
    have he : -a = -(1 / 2 : ℝ) + ε := by dsimp [a]; ring
    have hA : Rate.SummableRate (fun m => μ (m + 1) (A (m + 1))) := by
      simpa only [A, t, he] using hcenter ε hε (δ / 2) (by positivity)
    have hB : Rate.SummableRate (fun m => μ (m + 1) (B (m + 1))) := by
      simpa only [B, t, he] using hket ε hε (δ / 2) (by positivity)
    have ha := (ENNReal.summable_toReal hA).tendsto_atTop_zero.eventually_lt_const (show (0 : ℝ) < 1 / 2 by norm_num)
    have hb := (ENNReal.summable_toReal hB).tendsto_atTop_zero.eventually_lt_const (show (0 : ℝ) < 1 / 2 by norm_num)
    filter_upwards [ha, hb] with m ham hbm
    let n := m + 1
    have hn : (0 : ℝ) < n := Nat.cast_pos.2 (Nat.succ_pos m)
    have hgood : ∃ x, x ∉ A n ∧ x ∉ B n := by
      by_contra! hbad
      have hu : (Set.univ : Set (PrimitiveDraw M V n)) ⊆ A n ∪ B n := fun x _ => by
        by_cases hx : x ∈ A n
        · exact Or.inl hx
        · exact Or.inr (hbad x hx)
      have hh := (measure_mono (μ := μ n) hu).trans (measure_union_le (μ := μ n) (A n) (B n))
      rw [measure_univ] at hh
      have hAt := (measure_lt_top (μ n) (A n)).ne
      have hBt := (measure_lt_top (μ n) (B n)).ne
      have hh' := ENNReal.toReal_mono (ENNReal.add_ne_top.2 ⟨hAt, hBt⟩) hh
      rw [ENNReal.toReal_one, ENNReal.toReal_add hAt hBt] at hh'
      linarith only [hh', ham, hbm]
    obtain ⟨x, hx, hy⟩ := hgood
    have hx' : |P.avg f c₀ x - g n| < t n := lt_of_not_ge hx
    have hy' : |P.avg f c₀ x - z| < t n := lt_of_not_ge hy
    have hgap : |g n - z| < δ * (n : ℝ) ^ (-a) := by
      have hx'' : |g n - P.avg f c₀ x| < t n := by rwa [abs_sub_comm]
      have hh := (abs_sub_le (g n) (P.avg f c₀ x) z).trans_lt
        (add_lt_add hx'' hy')
      simpa only [t, ← add_mul, add_halves] using hh
    change dist ((n : ℝ) ^ a * (g n - z)) 0 < δ
    rw [Real.dist_eq, sub_zero, abs_mul, abs_of_nonneg (Real.rpow_nonneg hn.le _)]
    calc
      _ < (n : ℝ) ^ a * (δ * (n : ℝ) ^ (-a)) := mul_lt_mul_of_pos_left hgap (Real.rpow_pos_of_pos hn _)
      _ = δ := by rw [mul_left_comm, ← Real.rpow_add hn, add_neg_cancel, Real.rpow_zero, mul_one]
  obtain ⟨C, hC⟩ := mean_gaussian_comparison P E hs hf c₀
  have hswap : Tendsto (fun n : ℕ => (n : ℝ) ^ a * (readoutMean P E f n c₀ - g n)) atTop (𝓝 0) := by
    have hdecay : Tendsto (fun n : ℕ => |C| * (n : ℝ) ^ (-ε)) atTop (𝓝 0) := by
      have h := (tendsto_rpow_neg_atTop hε).comp (tendsto_natCast_atTop_atTop (R := ℝ))
      simpa only [mul_zero] using h.const_mul |C|
    refine squeeze_zero_norm' ?_ hdecay
    filter_upwards [eventually_ge_atTop (1 : ℕ)] with n hn
    have hn₀ : (0 : ℝ) < n := Nat.cast_pos.2 hn
    rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (Real.rpow_nonneg hn₀.le _)]
    calc
      _ ≤ (n : ℝ) ^ a * (|C| / Real.sqrt n) := by
        apply mul_le_mul_of_nonneg_left _ (Real.rpow_nonneg hn₀.le _)
        rw [hg]
        exact (hC n hn).trans (div_le_div_of_nonneg_right (le_abs_self _) (Real.sqrt_nonneg _))
      _ = _ := by
        rw [Real.sqrt_eq_rpow, div_eq_mul_inv, mul_left_comm, ← Real.rpow_neg hn₀.le, ← Real.rpow_add hn₀]
        have he : a + -(1 / 2 : ℝ) = -ε := by dsimp [a]; ring
        rw [he]
  have ht := hswap.add hGaussian
  rw [add_zero] at ht
  apply ht.congr
  intro n
  dsimp only [a, z]
  ring

end TensorEngine.Programs.OuterNG
