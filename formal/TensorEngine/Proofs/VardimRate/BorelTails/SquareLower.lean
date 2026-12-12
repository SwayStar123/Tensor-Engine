import TensorEngine.Proofs.VardimRate.BetaStar.SquareReadout
import TensorEngine.Proofs.VardimRate.BorelTails.SingleRow

open Filter ProbabilityTheory MeasureTheory TensorEngine.VardimRate
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.VardimReal.BorelTails

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C]

/-- An eventual lower bound in the witness's one active square width, with prescribed ratio centre. -/
abbrev LocalLower (P : Observable C) (r : C → ℝ) (H : ℝ → ℝ) (a ε : ℝ) : Prop :=
  ScaleLocalLower (fun n : C → ℕ => n P.cls) H a (fun n => tail P n (center P r) ε)

/-- Worst-case scale for a class allowing or disallowing transposes. -/
def orientedExponent (forward : Bool) (D : ℕ) (q b : ℝ) : ℝ :=
  if forward then forwardExponent D q b else exponent D q b

/-- Integer-labelled Borel class with a MatMul budget, not a bound on auxiliary LinCombs. -/
def DepthClass (forward : Bool) (D q b : ℕ) (P : Observable C) : Prop :=
  1 ≤ P.D ∧ P.D ≤ D ∧ Polynomial P q b ∧ (forward = true → P.spec.Forward P.D)

lemma square_center (P : Observable C) (c : C) (hs : ∀ i, P.spec.source i = c)
    (ht : ∀ i, P.spec.target i = c) (ρ : C → ℝ) (hρ : ∀ i, 0 < ρ i) :
    center P ρ = center P (fun _ => 1) := by
  unfold center Spec.realLimit Spec.realRow
  rw [BetaStar.square_stage_ratios c P.spec hs ht ρ (hρ c).ne']

/-- The β=1 branch uses a high-probability proper set, even for the degree-zero label. -/
lemma bounded_lower (c : C) (D p b : ℕ) (hD : 1 ≤ D) (forward : Bool)
    (ρ : C → ℝ) (hρ : ∀ i, 0 < ρ i) (a : ℝ) (ha : 0 < a) :
    ∃ P : Observable C, P.cls = c ∧ DepthClass forward D (p+1) b P ∧
      (∀ r : C → ℝ, (∀ i, 0 < r i) → center P r = center P (fun _ => 1)) ∧
      ∃ ε > (0 : ℝ), LocalLower P ρ (fun x => x ^ (1:ℝ)) a ε := by
  let μ := gaussianReal 0 1
  let I := fun n : ℕ => Set.Iio (n : ℝ)
  have ht := tendsto_measure_iUnion_atTop (μ := μ) (s := I)
    (fun _ _ h => Set.Iio_subset_Iio (Nat.cast_le.2 h))
  have hu : ⋃ n, I n = Set.univ := Set.eq_univ_of_forall fun x =>
    Set.mem_iUnion.2 (exists_nat_gt x)
  rw [hu, measure_univ] at ht
  obtain ⟨N,hN⟩ := (ht.eventually_const_lt
    (ENNReal.ofReal_lt_one.2 (Real.exp_lt_one_iff.2 (neg_neg_of_pos ha)))).exists
  have hp : μ (I N) < 1 := by
    have hpos : μ (I N)ᶜ ≠ 0 := by
      intro hz
      exact (isOpen_Ioi.measure_ne_zero volume ⟨(N:ℝ)+1, by simp⟩)
        (gaussianReal_absolutelyContinuous' 0 one_ne_zero (measure_mono_null
          (show Set.Ioi (N:ℝ) ⊆ (I N)ᶜ from fun x hx => not_lt_of_ge (le_of_lt (show (N:ℝ) < x from hx))) hz))
    exact lt_of_le_of_ne prob_le_one fun he => hpos (by rw [prob_compl_eq_one_sub measurableSet_Iio, he, tsub_self])
  let f := (I N).indicator fun _ => (1:ℝ)
  let P := oneRow c f
  have hf : Measurable f := measurable_const.indicator measurableSet_Iio
  have hc := square_center P c (fun _ => rfl) (fun _ => rfl)
  have hctr : center P ρ = μ.real (I N) :=
    (hc ρ hρ).trans ((oneRow_center c f hf).trans (integral_indicator_one measurableSet_Iio))
  obtain ⟨hP,hfwd⟩ := oneRow_polynomial c (q := ((p+1:ℕ):ℝ)) (b := b)
    (by simp) (Nat.cast_nonneg _)
  have he : 0 < 1 - μ.real (I N) := sub_pos.2 (by
    simpa [Measure.real] using ENNReal.toReal_strict_mono ENNReal.one_ne_top hp)
  refine ⟨P, rfl, ⟨le_rfl, hD, ⟨hP.1, hP.2.1, hf.comp (measurable_pi_apply 0), 1, one_pos, ?_⟩,
    fun _ => hfwd⟩, hc, _, he, 1, one_pos, 1, fun n hn => ?_⟩
  · intro u
    rw [one_mul]
    refine le_trans (b := (1:ℝ)) ?_ (Real.one_le_rpow (by linarith [norm_nonneg u]) (Nat.cast_nonneg _))
    change |f (u 0)| ≤ 1
    by_cases h : u 0 ∈ I N <;> simp [f,h]
  · change 0 < n c at hn
    let B := Set.pi (Set.univ : Set (Fin (n c))) (fun _ => I N)
    have hB : MeasurableSet B := .univ_pi fun _ => measurableSet_Iio
    have hprob : ENNReal.ofReal (Real.exp (-(a * n c))) ≤ Programs.stdPi (n c) B := by
      rw [show -(a * (n c:ℝ)) = n c * (-a) by ring, Real.exp_nat_mul,
        ENNReal.ofReal_pow (Real.exp_pos _).le, Programs.stdPi, Measure.pi_pi,
        Finset.prod_const, Finset.card_univ, Fintype.card_fin]
      exact pow_le_pow_left' hN.le _
    dsimp only
    rw [Real.rpow_one, one_mul, tail, hctr]
    refine hprob.trans ?_
    rw [← (onesSpec_row_law c n hn).measure_preimage hB.nullMeasurableSet]
    apply measure_mono
    intro W hW
    have hone (i : Fin (n c)) : f (history (onesSpec c) c (execute (onesSpec c) n W 1) i 0) = 1 :=
      Set.indicator_of_mem (hW i (Set.mem_univ _)) _
    change 1 - μ.real (I N) ≤ |(∑ i : Fin (n c),
      f (history (onesSpec c) c (execute (onesSpec c) n W 1) i 0)) / (n c:ℝ) - μ.real (I N)|
    simp only [hone, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one,
      div_self (Nat.cast_ne_zero.2 hn.ne' : (n c:ℝ) ≠ 0)]
    exact le_abs_self _

open BetaStar (square)

/-- Remove the dormant last slot and allow arbitrary widths away from the single active class. -/
lemma square_lower (c : C) (d : ℕ) (key : ℕ → ℕ) (tr : ℕ → Bool)
    (reads : ℕ → Finset ℕ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) (f test : ℝ → ℝ)
    (hd : 1 ≤ d) (p q b : ℕ) (ρ : C → ℝ) (hρ : ∀ i, 0 < ρ i) (β a ε : ℝ)
    (hf : Continuous f) (hg : ∃ K > (0:ℝ), ∀ x, |f x| ≤ K * (1 + |x|)^b)
    (hv : (square c d key tr reads φ (d-1) f false test).Valid p q)
    (hl : BetaStar.LocalLower (square c d key tr reads φ (d-1) f false test) β a ε) :
    ∃ P : Observable C, P.cls = c ∧ P.D = d ∧ P.spec.tr = tr ∧ Polynomial P (p+1:ℕ) b ∧
      (∀ r : C → ℝ, (∀ i, 0 < r i) → center P r = center P (fun _ => 1)) ∧
      LocalLower P ρ (fun x => x^β) a ε := by
  let Q := square c d key tr reads φ (d-1) f false test
  let S := Q.spec
  let j : Fin d := ⟨d-1, by omega⟩
  let P : Observable C := ⟨S, d, c, fun u => f (u j)⟩
  have hc := square_center P c (fun _ => rfl) (fun _ => rfl)
  obtain ⟨L,hL⟩ := hv.regularity
  have hs : PLProgram S (d+1) (freezeConst L p (d+1) (fun _ => 0)) p :=
    hL.freeze_pl (fun _ => 0)
  have hq : Q.center (fun _ => 1) = center P (fun _ => 1) := by
    refine Eq.trans ?_ (BetaStar.square_realLimit_prefix S _ hs (fun _ => one_pos) c
      (Nat.le_succ d) f hf j)
    unfold BetaStar.Program.center Spec.classRowLimit
    change S.realLimit _ c _ = _
    congr 1
    funext u
    simp only [Q,square,Bool.false_eq_true,ite_false,BetaStar.readAt,
      dite_eq_left (show d-1 < d+1 by omega)]
    exact congrArg f (Fin.append_right _ u (Fin.castLE (Nat.le_succ d) j))
  refine ⟨P, rfl, rfl, rfl, ⟨⟨fun _ _ _ _ _ => rfl, fun k hk =>
    (hs.pl k (Nat.lt_succ_of_lt hk)).continuous.measurable⟩, ?_, hf.measurable.comp
      (measurable_pi_apply j), ?_⟩, hc, ?_⟩
  · intro k hk
    let F := fun u : Fin k → ℝ => S.σ k * S.φ k 0 u
    refine ⟨|F 0| + |freezeConst L p (d+1) (fun _ => 0)| + 1, by positivity, fun u => ?_⟩
    rw [Real.rpow_natCast]
    exact ((hs.pl k (Nat.lt_succ_of_lt hk)).growth u).trans
      (mul_le_mul_of_nonneg_right (le_add_of_nonneg_right zero_le_one) (by positivity))
  · obtain ⟨K,hK,hg⟩ := hg
    refine ⟨K,hK,fun u => ?_⟩
    rw [Real.rpow_natCast]
    exact (hg (u j)).trans (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity)
      (add_le_add_right (by simpa only [Real.norm_eq_abs] using norm_le_pi_norm u j) _) _) hK.le)
  · obtain ⟨K,hK,N,hN⟩ := hl
    refine ⟨K,hK,max N 1,fun n hn => ?_⟩
    change max N 1 ≤ n c at hn
    have hn' : 0 < n c := by omega
    let m := fun _ : C => n c
    have he (W : WIdx S n → ℝ) (k) : execute S n W k = execute S m W k := by
      induction k with
      | zero => rfl
      | succ k ih =>
        simp only [execute, ih]
        rfl
    have hmean (W : WIdx S n → ℝ) : Q.average m W = average P n W := by
      rw [show Q.average m W = _ from BetaStar.square_average_readout c d key tr reads φ
        (d-1) j.isLt f false test m hn' W]
      have ho : S.outputClass j = c := by
        unfold Spec.outputClass
        split <;> rfl
      change (∑ i : Fin (n c), f (execute S m W d j i))/(n c:ℝ) =
        (∑ i : Fin (n c), f (history S c (execute S n W d) i j))/(n c:ℝ)
      simp only [history, ho, ite_true, he]
    have hr : minimumRatios m = fun _ => 1 := by
      have hmin : minDim m = n c := le_antisymm (Finset.inf'_le m (Finset.mem_univ c))
        ((Finset.le_inf'_iff _ _).2 fun _ _ => le_rfl)
      funext i
      rw [minimumRatios, hmin]
      exact div_self (Nat.cast_ne_zero.2 hn'.ne')
    have htail : Q.tail ε m = tail P n (center P ρ) ε := by
      unfold BetaStar.Program.tail BetaStar.Program.deviation tail
      rw [hr,hq,hc ρ hρ]
      refine congrArg (law S n) (Set.ext fun W => ?_)
      change ε ≤ |Q.average m W - _| ↔ ε ≤ |average P n W - _|
      exact iff_of_eq (congrArg (fun t => ε ≤ |t - center P (fun _ => 1)|) (hmean W))
    dsimp only
    rw [← htail]
    exact hN m (fun _ => hn') (by
        change N ≤ n c
        omega)

end TensorEngine.VardimReal.BorelTails
