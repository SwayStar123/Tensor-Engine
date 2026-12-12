-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.FeedbackRegression
import TensorEngine.Proofs.BorelFeedback.InputApproximation

open Finset MeasureTheory
open scoped RealInnerProductSpace

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs
open TensorEngine.Programs.Measurable

variable {M L K k n : ℕ} {P : Program M L}

/-- Empirical regressors in the retained same/opposite coordinate basis. -/
def Program.empiricalRegVector (P : Program M L) (E : Fin n → Row k) (i : Fin n) :
    EuclideanSpace ℝ (RegIdx P.mat P.tr 1 P.freeze (P.pop k).law) :=
  WithLp.toLp 2 (Sum.elim (fun j => GenX.colOf (P.resampled E) j.val i)
    (fun a => GenX.xin P.X (P.resampled E) a.val i))

/-- The empirical conditional mean is the retained coefficient vector paired with the
    actual row regressors, without a row-weighted input hypothesis. -/
lemma condMean_eq_empirical_inner (E : Fin n → Row k) (i : Fin n) :
    condMean P.mat P.tr P.X (P.same k) (P.opposite k) E i =
      ⟪regCoefN P.mat P.tr 1 P.freeze (P.pop k).law P.X 1 E, P.empiricalRegVector E i⟫ := by
  simp only [Program.empiricalRegVector,regCoefN,regCoef,condMean,Program.resampled,Program.same,Program.opposite,
    Pi.add_apply,Finset.sum_apply,Pi.smul_apply,smul_eq_mul,PiLp.inner_apply,Fintype.sum_sum_type,
    Sum.elim_inl,Sum.elim_inr,RCLike.inner_apply,conj_trivial,one_mul]
  have hswap (S : Finset ℕ) (f g : ℕ → ℝ) :
      (∑ j ∈ S, f j * g j) = ∑ j : S, g j.val * f j.val := by
    exact (Finset.sum_congr rfl fun j _ => mul_comm (f j) (g j)).trans
      (Finset.sum_coe_sort S (fun j => g j * f j)).symm
  exact congrArg₂ (· + ·) (hswap _ _ _) (hswap _ _ _)

private lemma frozen_same_regressor (h : Standing P K) (hk : k < K) {j : ℕ}
    (hj : j ∈ P.same k) (w : Row k) :
    eg (P.frozenEmbed k (pick (P.pos k) w)) j = eg w j := by
  obtain ⟨hj,_,hp⟩ := (mem_retained_population h hk).1 hj
  let a : Fin k := ⟨j,hj⟩
  have ha : a ∈ P.pos k := Finset.mem_filter.2 ⟨Finset.mem_univ _,hp⟩
  simp only [eg,dite_eq_left hj,Program.frozenEmbed,Program.embed,show (⟨j,hj⟩ : Fin k) ∈ P.pos k from ha,if_true]
  exact picked_pick_of_mem _ _ a ha

/-- In the regressor discrepancy the same-class output coordinates cancel exactly. -/
lemma norm_sq_empiricalRegVector_sub (h : Standing P K) (hk : k < K)
    (E : Fin n → Row k) (i : Fin n) :
    ‖P.empiricalRegVector E i -
      regVec P.mat P.tr 1 P.freeze (P.pop k).law (P.frozenEmbed k (pick (P.pos k) (P.resampled E i)))‖^2 =
      ∑ a ∈ P.opposite k,
        |GenX.xin P.X (P.resampled E) a i -
          P.frozenReducedInput k a (pick (P.pos k) (P.resampled E i))|^2 := by
  let u := pick (P.pos k) (P.resampled E i)
  rw [EuclideanSpace.real_norm_sq_eq, Fintype.sum_sum_type, ← Finset.sum_coe_sort (P.opposite k)]
  have hzero : (∑ j : ↑(P.same k),
      ((P.empiricalRegVector E i -
        regVec P.mat P.tr 1 P.freeze (P.pop k).law (P.frozenEmbed k u)) (Sum.inl j))^2) = 0 := by
    apply Finset.sum_eq_zero
    intro j _
    change (eg (P.resampled E i) j.val - eg (P.frozenEmbed k u) j.val)^2 = 0
    rw [frozen_same_regressor h hk j.property]
    simp
  let e := P.empiricalRegVector E i -
    regVec P.mat P.tr 1 P.freeze (P.pop k).law (P.frozenEmbed k u)
  change (∑ j : ↑(P.same k), (e (Sum.inl j))^2) +
    (∑ j : ↑(P.opposite k), (e (Sum.inr j))^2) = _
  rw [show (∑ j : ↑(P.same k), (e (Sum.inl j))^2) = 0 from hzero, zero_add]
  apply Finset.sum_congr rfl
  intro a _
  change (GenX.xin P.X (P.resampled E) a.val i -
      inp 1 P.freeze k a.val (P.frozenEmbed k u))^2 =
    |GenX.xin P.X (P.resampled E) a.val i - P.frozenReducedInput k a.val u|^2
  rw [sq_abs]
  rw [show P.frozenReducedInput k a.val u = inp 1 P.freeze k a.val (P.frozenEmbed k u) from
    inputAt_population P (mem_retained_iff.1 a.property).1.le _]

/-- Comparing the two retained inner products reduces mean error to coefficient error
    and the already controlled frozen-input discrepancy. -/
lemma condMean_sq_error_le (h : Standing P K) (hk : k < K)
    (E : Fin n → Row k) (i : Fin n) :
    let ν := (P.pop k).law
    let a := regCoefN P.mat P.tr 1 P.freeze ν P.X 1 E
    let a₀ := coefF P.mat P.tr 1 P.freeze ν (popGram 1 P.freeze ν) (crossGram 1 P.freeze ν)
    let u := pick (P.pos k) (P.resampled E i)
    let v₀ := regVec P.mat P.tr 1 P.freeze ν (P.frozenEmbed k u)
    |condMean P.mat P.tr P.X (P.same k) (P.opposite k) E i -
        meanStar P.mat P.tr 1 P.freeze 1 ν (P.frozenEmbed k u)|^2 ≤
      2*‖a-a₀‖^2*‖v₀‖^2 + 2*‖a‖^2 * ∑ j ∈ P.opposite k,
        |GenX.xin P.X (P.resampled E) j i-P.frozenReducedInput k j u|^2 := by
  intro ν a a₀ u v₀
  let v := P.empiricalRegVector E i
  have hM : condMean P.mat P.tr P.X (P.same k) (P.opposite k) E i = ⟪a,v⟫ :=
    condMean_eq_empirical_inner E i
  have hM₀ : meanStar P.mat P.tr 1 P.freeze 1 ν (P.frozenEmbed k u) = ⟪a₀,v₀⟫ := by
    rw [show a₀ = _ from feedback_coefF_population h hk]
    exact meanStar_eq_inner _
  have hdiff : ⟪a,v⟫ - ⟪a₀,v₀⟫ = ⟪a-a₀,v₀⟫ + ⟪a,v-v₀⟫ := by
    simp only [inner_sub_left,inner_sub_right]
    ring
  have hA := abs_real_inner_le_norm (a-a₀) v₀
  have hB := abs_real_inner_le_norm a (v-v₀)
  have hQ := pow_le_pow_left₀ (abs_nonneg _) ((abs_add_le _ _).trans (add_le_add hA hB)) 2
  have hD : (‖a-a₀‖*‖v₀‖+‖a‖*‖v-v₀‖)^2 ≤
      2*‖a-a₀‖^2*‖v₀‖^2 + 2*‖a‖^2*‖v-v₀‖^2 := by
    nlinarith [sq_nonneg (‖a-a₀‖*‖v₀‖-‖a‖*‖v-v₀‖)]
  rw [hM,hM₀,hdiff,← norm_sq_empiricalRegVector_sub h hk E i]
  exact hQ.trans hD

private lemma frozen_regressor_eg (h : Standing P K) (hk : k < K)
    {j : ℕ} (hj : j ∈ P.same k) (u : Row (Fintype.card ↑(P.pos k))) :
    eg (P.frozenEmbed k u) j = picked (P.pos k) u j := by
  obtain ⟨hjk,_,hpos⟩ := (mem_retained_population h hk).1 hj
  have hi : (⟨j,hjk⟩ : Fin k) ∈ P.pos k := by simp [Program.pos,hpos]
  simp only [eg,dite_eq_left hjk,Program.frozenEmbed,Program.embed,hi,if_true]

private lemma frozenRegVec_sq_admitted (h : Standing P K) (hk : k < K) :
    let f (u : Row (Fintype.card ↑(P.pos k))) :=
      ‖regVec P.mat P.tr 1 P.freeze (P.pop k).law (P.frozenEmbed k u)‖^2
    Measurable f ∧ PolyBounded f := by
  intro f
  have hChoice (a : ℕ) : Measurable (fun u => picked (P.pos k) u a) := by
    unfold picked
    split_ifs
    · exact measurable_pi_apply _
    · exact measurable_const
    · exact measurable_const
  have hBound (a : ℕ) : PolyBounded (fun u => picked (P.pos k) u a) :=
    ⟨1,1,fun u => by
      simpa only [one_mul,pow_one,Real.norm_eq_abs] using
        (norm_picked_le_reduced (P.pos k) u a).trans (le_add_of_nonneg_left (show 0 ≤ (1:ℝ) by norm_num))⟩
  have he : f = fun u => (∑ j ∈ P.same k, (picked (P.pos k) u j)^2) +
      ∑ a ∈ P.opposite k, (P.frozenReducedInput k a u)^2 := by
    funext u
    unfold f
    rw [EuclideanSpace.real_norm_sq_eq,Fintype.sum_sum_type,← Finset.sum_coe_sort (P.same k),
      ← Finset.sum_coe_sort (P.opposite k)]
    simp only [regVec, PiLp.toLp_apply,Sum.elim_inl,Sum.elim_inr]
    congr 1
    · exact Finset.sum_congr rfl fun j _ => by rw [frozen_regressor_eg h hk j.property]
    · exact Finset.sum_congr rfl fun j _ => by
        rw [Program.frozenReducedInput,inputAt_population P (mem_retained_iff.1 j.property).1.le]
  rw [he]
  refine ⟨(Finset.measurable_sum _ fun a _ => (hChoice a).pow_const _).add
      (Finset.measurable_sum _ fun a ha =>
        ((frozenReducedInput_admitted h hk a (mem_retained_iff.1 ha).1.le).1).pow_const _),?_⟩
  refine (PolyBounded.sum _ fun a _ => by simpa only [sq] using (hBound a).mul (hBound a)).add ?_
  apply PolyBounded.sum _
  intro a ha
  have hF := (frozenReducedInput_admitted h hk a (mem_retained_iff.1 ha).1.le).2
  simpa only [sq] using hF.mul hF

private lemma avg_affine_sum {ι : Type*} {n : ℕ} (S : Finset ι)
    (f : Fin n → ℝ) (g : ι → Fin n → ℝ) (C D : ℝ) :
    avg (fun i => C*f i+D*∑ a ∈ S, g a i) =
      C*avg f + D*∑ a ∈ S, avg (g a) := by
  simp only [avg,winAvg_self,Finset.sum_add_distrib,← Finset.mul_sum]
  have he : (∑ i : Fin n, ∑ a ∈ S, g a i) = ∑ a ∈ S, ∑ i : Fin n, g a i := Finset.sum_comm
  rw [he]
  ring

/-- The empirical mean squared disturbance of the conditional centers has superpolynomial tails
    on the valid prefix event. -/
lemma conditional_mean_error_rate {q : StagePolicy L} (h : q.Valid P K) (hk : k < K)
    (hs : q.Invariant P k) (hseed : SeedRates P q k) :
    ∀ ε > 0, resRate (k := k) fun n => (P.resampled ⁻¹' q.event P) ∩ {E |
      ε ≤ avg (fun i => |condMean P.mat P.tr P.X (P.same k) (P.opposite k) E i -
        meanStar P.mat P.tr 1 P.freeze 1 (P.pop k).law
          (P.frozenEmbed k (pick (P.pos k) (P.resampled E i)))|^2)} := by
  classical
  intro ε hε
  have hP : Standing P K := by
    cases q with
    | restricted => exact h.1
    | hybrid dead c => exact h.standing
  let ν := (P.pop k).law
  let a₀ := coefF P.mat P.tr 1 P.freeze ν (popGram 1 P.freeze ν) (crossGram 1 P.freeze ν)
  let f (u : Row (Fintype.card ↑(P.pos k))) := ‖regVec P.mat P.tr 1 P.freeze ν (P.frozenEmbed k u)‖^2
  let Mf := (∫ u, f u ∂(P.reducedLaw k))+1
  let B := ‖a₀‖+1
  have hMf : 0 ≤ Mf := by
    have hs : 0 ≤ ∫ u, f u ∂(P.reducedLaw k) := integral_nonneg fun _ => by dsimp [f]; positivity
    dsimp [Mf]
    linarith
  let r := min 1 (Real.sqrt (ε/(8*(Mf+1))))
  have hr : 0 < r := lt_min one_pos (Real.sqrt_pos.2 (by positivity))
  have hr₁ : r ≤ 1 := min_le_left _ _
  have hrM : 2*r^2*Mf ≤ ε/4 := by
    have ht : r^2 ≤ ε/(8*(Mf+1)) := (pow_le_pow_left₀ hr.le (min_le_right _ _) 2).trans_eq
      (Real.sq_sqrt (by positivity))
    have hMd : 0 < 8*(Mf+1) := by positivity
    have hh := (le_div_iff₀ hMd).1 ht
    nlinarith [sq_nonneg r]
  let U := P.opposite k
  let s := ε/(8*(B^2+1)*(U.card+1))
  have hS : 0 < s := by dsimp [s]; positivity
  have hSB : 2*B^2*((U.card:ℝ)*s) ≤ ε/4 := by
    have hP : (U.card:ℝ)*B^2 ≤ (U.card+1)*(B^2+1) :=
      mul_le_mul (le_add_of_nonneg_right zero_le_one)
        (le_add_of_nonneg_right zero_le_one) (sq_nonneg _) (by positivity)
    have h' := mul_le_mul_of_nonneg_left ((div_le_one (by positivity :
      (0:ℝ) < (U.card+1)*(B^2+1))).2 hP) (by positivity : 0 ≤ ε/4)
    convert h' using 1 <;> (try dsimp [s]) <;> field_simp <;> ring
  obtain ⟨R,hR,hRrate,hReg⟩ := feedback_regression_cutoff hP hk hseed r hr
  let Q (n : ℕ) : Set (Fin n → Row k) := P.resampled ⁻¹' q.event P
  let u (n : ℕ) (E : Fin n → Row k) (i : Fin n) := pick (P.pos k) (P.resampled E i)
  let Bf (n : ℕ) := Q n ∩ {E | 1 ≤ |avg (fun i => f (u n E i)) - ∫ u, f u ∂(P.reducedLaw k)|}
  let Ba (a : ℕ) (n : ℕ) := Q n ∩ {E | s ≤ avg (fun i =>
    |GenX.xin P.X (P.resampled E) a i-P.frozenReducedInput k a (u n E i)|^2)}
  have hBf : resRate Bf := hs.2.1 f (frozenRegVec_sq_admitted hP hk).1
    (frozenRegVec_sq_admitted hP hk).2 1 one_pos
  have hBa (a : ℕ) (ha : a ∈ U) : resRate (Ba a) :=
    input_error_rate h hk hs a (mem_retained_iff.1 ha).1.le 2 (by norm_num) s hS
  have hUnion : resRate (fun n => ⋃ a ∈ U, Ba a n) :=
    Rate.FastRate.mono (fun _ _ => measure_biUnion_finset_le _ _) (Rate.FastRate.finset_sum U hBa)
  apply Rate.FastRate.mono _ ((hRrate.add hBf).add hUnion)
  intro n _
  refine (measure_mono (t := ((Set.diff (Q n) (R n)) ∪ Bf n) ∪ (⋃ a ∈ U, Ba a n)) ?_).trans
    ((measure_union_le _ _).trans (add_le_add (measure_union_le _ _) le_rfl))
  intro E hE
  by_contra H
  have hRE : E ∈ R n := not_not.1 fun hn => H (Or.inl (Or.inl ⟨hE.1,hn⟩))
  have hF : avg (fun i => f (u n E i)) ≤ Mf := by
    have h : |avg (fun i => f (u n E i)) - ∫ u, f u ∂(P.reducedLaw k)| < 1 :=
      lt_of_not_ge fun hh => H (Or.inl (Or.inr ⟨hE.1,hh⟩))
    dsimp [Mf]
    linarith [le_abs_self (avg (fun i => f (u n E i)) - ∫ u, f u ∂(P.reducedLaw k))]
  let d (a : ℕ) (i : Fin n) := |GenX.xin P.X (P.resampled E) a i-P.frozenReducedInput k a (u n E i)|^2
  have hD : ∑ a ∈ U, avg (d a) ≤ (U.card:ℝ)*s := by
    calc
      _ ≤ ∑ a ∈ U, s := Finset.sum_le_sum fun a ha => le_of_lt (lt_of_not_ge fun hh =>
        H (Or.inr (Set.mem_iUnion₂.2 ⟨a,ha,hE.1,hh⟩)))
      _ = _ := by rw [Finset.sum_const,nsmul_eq_mul]
  let a := regCoefN P.mat P.tr 1 P.freeze ν P.X 1 E
  have hRegE : ‖a-a₀‖ < r := by simpa only [dist_eq_norm] using (hReg n E hRE).1
  have hA : ‖a‖ ≤ B := by
    have h := norm_add_le (a-a₀) a₀
    rw [sub_add_cancel] at h
    dsimp only [B]
    linarith
  have hUpper :
      avg (fun i => |condMean P.mat P.tr P.X (P.same k) (P.opposite k) E i -
        meanStar P.mat P.tr 1 P.freeze 1 ν (P.frozenEmbed k (u n E i))|^2) ≤ ε/2 := by
    calc
      _ ≤ avg (fun i => (2*r^2)*f (u n E i)+(2*B^2)*∑ j ∈ U, d j i) := by
        apply winAvg_mono
        intro i _
        have h := condMean_sq_error_le hP hk E i
        refine h.trans (add_le_add ?_ ?_)
        · gcongr
        · gcongr
      _ = (2*r^2)*avg (fun i => f (u n E i)) + (2*B^2)*∑ j ∈ U, avg (d j) :=
        avg_affine_sum U _ _ _ _
      _ ≤ ε/2 := by
        nlinarith [mul_le_mul_of_nonneg_left hF (by positivity : 0 ≤ 2*r^2),
          mul_le_mul_of_nonneg_left hD (by positivity : 0 ≤ 2*B^2)]
  exact (not_le_of_gt (show ε/2 < ε by linarith)) (hE.2.trans hUpper)

end TensorEngine.BorelFeedback
