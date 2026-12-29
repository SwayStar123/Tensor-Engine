/- Zero a label or differentiate once in it. At each step the remaining budget decreases,
   and on a Taylor face all surviving terms pay for an entire syntactic path. -/
import Mathlib.Analysis.Calculus.Deriv.Shift
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Data.Set.Finite.List
import TensorEngine.Proofs.DyckTracking.AllRoots
import TensorEngine.Proofs.DyckTracking.PathBorel

open Finset
noncomputable section

namespace TensorEngine.DyckTracking.PathJet

open BorelFeedback BorelFeedback.VarDim

variable {K L M : ℕ} {C ι : Type} {U : Usage C M 0} {B : Table L} {d : Row K}
  {R : Row K →L[ℝ] Row K} {g : ℕ → Row K → ℝ} {Q : ι → Row K → ℝ}
  {α : List (Fin L)} {p : Knobs L} {w : Fin L → ℝ} {A T D₀ : ℝ}

/-- Weight of a word of labels with multiplicity. -/
def price (w : Fin L → ℝ) (α : List (Fin L)) := ∏ j, w j ^ α.count j

private lemma price_nonneg (hw : ∀ i, 0 ≤ w i) (α : List (Fin L)) : 0 ≤ price w α :=
  prod_nonneg fun i _ => pow_nonneg (hw i) _

private lemma price_snoc (w : Fin L → ℝ) (α : List (Fin L)) (j : Fin L) :
    price w (α ++ [j]) = price w α * w j := by
  simp only [price, List.count_append, pow_add, prod_mul_distrib]
  congr 1
  rw [prod_eq_single j]
  · simp
  · intro l _ hl
    simp [Ne.symm hl]
  · simp

private def rem (K : ℕ) (p : Knobs L) (α : List (Fin L)) : ℕ :=
  ∑ i, if p.2 i = 0 then 0 else K - α.count i

private def slide (p : Knobs L) (j : Fin L) (t : ℝ) :=
  p + t • ((-p.2 j) • axis j)

private lemma slide_le (p : Knobs L) (j : Fin L) {t : ℝ} (ht : t ∈ Set.Icc (0:ℝ) 1) (i : Fin L) :
    |(slide p j t).2 i| ≤ |p.2 i| := by
  by_cases hij : i = j
  · subst i
    have e : (slide p j t).2 j = (1-t) * p.2 j := by
      simp [slide,axis]
      ring
    rw [e, abs_mul, abs_of_nonneg (sub_nonneg.mpr ht.2)]
    exact mul_le_of_le_one_left (abs_nonneg _) (by linarith [ht.1])
  · simp [slide,axis,hij]

private lemma slide_rem (h : p.2 j ≠ 0) (hj : α.count j < K) (t : ℝ) :
    rem K (slide p j 1) α < rem K p α ∧ rem K (slide p j t) (α ++ [j]) < rem K p α := by
  have he : (slide p j 1).2 j = 0 := by simp [slide,axis]
  constructor
  · refine sum_lt_sum (fun i _ => ?_) ⟨j,mem_univ _,?_⟩
    · by_cases hi : i = j
      · subst i
        simp [he]
      · simp [slide,axis,hi]
    · simp [he,h,hj]
  · refine sum_lt_sum (fun i _ => ?_) ⟨j,mem_univ _,?_⟩
    · by_cases hi : i = j
      · subst i
        split <;> simp
        omega
      · simp [slide,axis,hi,Ne.symm hi]
    · simp only [List.count_append,List.count_singleton_self,h,ite_false]
      split <;> omega

private lemma slide_deriv {f : Knobs L → ℝ} (hf : HasJets f) (p : Knobs L) (j : Fin L)
    (α : List (Fin L)) (t : ℝ) :
    HasDerivAt (fun s => response α f (slide p j s))
      (-p.2 j * response (α ++ [j]) f (slide p j t)) t := by
  have he : HasDerivAt (fun r : ℝ => response α f (slide p j t + r • ((-p.2 j) • axis j)))
      (-p.2 j * response (α ++ [j]) f (slide p j t)) (t-t) := by
    rw [sub_self]
    simp only [response,List.map_append,List.map_singleton]
    exact (hf (source :: α.map axis) (axis j) (slide p j t)).smul (-p.2 j)
  refine (he.comp_sub_const t t).congr_of_eventuallyEq (Filter.Eventually.of_forall fun s => ?_)
  exact congrArg (response α f) (by
    simp only [slide, add_assoc, ← add_smul, add_sub_cancel])

private def Box (D₀ : ℝ) (w : Fin L → ℝ) (p : Knobs L) : Prop :=
  |p.1| ≤ D₀ ∧ ∀ i, |p.2 i| ≤ D₀ * w i

private lemma box_norm (hw : ∀ i, w i ≤ 1) (hD : 0 ≤ D₀) (h : Box D₀ w p) : ‖p‖ ≤ D₀ := by
  rw [Prod.norm_def]
  exact max_le h.1 ((pi_norm_le_iff_of_nonneg hD).mpr fun i =>
    (h.2 i).trans (mul_le_of_le_one_right hD (hw _)))

private lemma bounded (hw : ∀ i, 0 ≤ w i) (hw1 : ∀ i, w i ≤ 1) (hD : 0 ≤ D₀) (hT : 0 ≤ T)
    (hpath : ∀ ls, Path U B d K ls → price w ls ≤ T)
    {f : Knobs L → ℝ} (hf : HasJets f)
    (hs : ∀ α p, Face K p α → response α f p ≠ 0 →
      ∃ ls, Path U B d K ls ∧ ∀ i, ls.count i ≤ α.count i)
    (hA : 0 ≤ A) (ha : ∀ α : List (Fin L), α.length ≤ L*K + 1 → ∀ p, ‖p‖ ≤ D₀ → |response α f p| ≤ A)
    (n : ℕ) (hn : rem K p α ≤ n) (hl : α.length + n ≤ L*K + 1) (hb : Box D₀ w p) :
    |response α f p| * price w α ≤ (1 + D₀) ^ n * (A*T) := by
  induction n using Nat.strong_induction_on generalizing α p with
  | _ n ih =>
    by_cases h : Face K p α
    · refine le_trans ?_ (le_mul_of_one_le_left (mul_nonneg hA hT)
        (one_le_pow₀ (le_add_of_nonneg_right hD)))
      by_cases hz : response α f p = 0
      · rw [hz,abs_zero,zero_mul]
        exact mul_nonneg hA hT
      obtain ⟨ls,hp,hc⟩ := hs α p h hz
      exact mul_le_mul (ha α (by omega) p (box_norm hw1 hD hb))
        ((prod_le_prod₀ (fun i _ => pow_nonneg (hw i) _) (fun i _ =>
          pow_le_pow_of_le_one (hw i) (hw1 i) (hc i))).trans (hpath ls hp))
        (price_nonneg hw _) hA
    unfold Face at h
    push Not at h
    obtain ⟨j,hj,hk⟩ := h
    have hrem (t) := slide_rem (p := p) hj hk t
    have hpos : 0 < n := by
      have := (hrem 0).1
      omega
    let W := (1 + D₀) ^ (n-1) * (A*T)
    have hbox (t) (ht : t ∈ Set.Icc (0:ℝ) 1) : Box D₀ w (slide p j t) :=
      ⟨by simpa [slide,axis] using hb.1,fun i => (slide_le p j ht i).trans (hb.2 i)⟩
    have hq : |response α f (slide p j 1)| * price w α ≤ W :=
      ih (n-1) (by omega) (Nat.le_sub_one_of_lt ((hrem 0).1.trans_le hn)) (by omega) (hbox 1 ⟨zero_le_one,le_rfl⟩)
    have hdiff : ‖response α f (slide p j 1) * price w α - response α f (slide p j 0) * price w α‖ ≤
        D₀ * W := by
      refine norm_image_sub_le_of_norm_deriv_le_segment_01' (f := fun t => response α f (slide p j t) * price w α)
        (f' := fun t => -p.2 j * response (α ++ [j]) f (slide p j t) * price w α)
        (fun t _ => ((slide_deriv hf p j α t).mul_const _).hasDerivWithinAt) ?_
      intro t ht
      have hh : |response (α ++ [j]) f (slide p j t)| * price w (α ++ [j]) ≤ W :=
        ih (n-1) (by omega) (Nat.le_sub_one_of_lt ((hrem t).2.trans_le hn))
          (by
            simp only [List.length_append,List.length_singleton]
            omega) (hbox t ⟨ht.1, ht.2.le⟩)
      rw [Real.norm_eq_abs, abs_mul, abs_mul, abs_neg, abs_of_nonneg (price_nonneg hw _)]
      refine le_trans ?_ (mul_le_mul_of_nonneg_left hh hD)
      rw [price_snoc]
      have h' := mul_le_mul_of_nonneg_right
        (mul_le_mul_of_nonneg_right (hb.2 j) (abs_nonneg (response (α ++ [j]) f (slide p j t)))) (price_nonneg hw α)
      exact h'.trans_eq (by ring)
    rw [show slide p j 0 = p by simp [slide], Real.norm_eq_abs, ← sub_mul, abs_mul,
      abs_of_nonneg (price_nonneg hw _)] at hdiff
    have hh := mul_le_mul_of_nonneg_right (abs_sub_abs_le_abs_sub (response α f p)
      (response α f (slide p j 1))) (price_nonneg hw α)
    rw [abs_sub_comm] at hh
    have hpow : (1+D₀)^n * (A*T) = W + D₀*W := by
      unfold W
      conv_lhs => rw [show n = n-1+1 by omega, pow_succ]
      ring
    rw [hpow]
    linarith

/-- The weighted product estimate also holds for a first variation of any link:
charge the differentiated label once, even when its parameter is zero. -/
theorem labelled_jet_bound (hq : Rapid Q) (hc : Compatible U B d R g) (hr : Reads U g)
    (hg : Regular R g) (hp : polynomial R g) (hD : 0 ≤ D₀) :
    ∃ C₀ : ℝ, 0 ≤ C₀ ∧ ∀ i w, (∀ l, 0 ≤ w l) → (∀ l, w l ≤ 1) →
      ∀ p : Knobs L, |p.1| ≤ D₀ → (∀ l, |p.2 l| ≤ D₀ * w l) →
      ∀ T : ℝ, 0 ≤ T → (∀ ls, Path U B d K ls → price w ls ≤ T) →
      ∀ α : List (Fin L), α.length ≤ 1 → |response α (mean U B d R g (Q i)) p| * price w α ≤ C₀ * T := by
  let S := (List.finite_length_le (Fin L) (L*K + 1)).toFinset
  choose A ha hb using response_bound hq hc hr hp hg D₀
  let H := ∑ α ∈ S, A α
  have hH : 0 ≤ H := sum_nonneg fun _ _ => ha _
  refine ⟨(1+D₀)^(L*K) * H, by positivity, fun i w hw hw1 p h1 h2 T hT ht α hα => ?_⟩
  have hs (α : List (Fin L)) (x) (hf : Face K x α) (h : response α (mean U B d R g (Q i)) x ≠ 0) :
      ∃ ls, Path U B d K ls ∧ ∀ j, ls.count j ≤ α.count j := by
    have hq' : Rapid (fun _ : Unit => Q i) := by
      refine ⟨fun _ => hq.smooth _, fun v n => ?_⟩
      obtain ⟨a,ha,hh⟩ := hq.bound v n
      exact ⟨a,ha,fun _ => hh i⟩
    have h' : ∃ ls, Path U B d K ls ∧ ∀ j, x.2 j = 0 → ls.count j ≤ α.count j := by
      by_contra hn
      exact h (borel_vanish hc hr hg hp hq' hn)
    obtain ⟨ls,hp',hc'⟩ := h'
    exact ⟨ls,hp',fun j => (hf j).elim (hc' j) fun hj =>
      (List.count_le_length (a := j) (l := ls)).trans (hp'.length_lt.le.trans hj)⟩
  have ha' (α : List (Fin L)) (hα : α.length ≤ L*K + 1) (x) (hx : ‖x‖ ≤ D₀) :
      |response α (mean U B d R g (Q i)) x| ≤ H := by
    have hmem : α ∈ S := by simpa [S] using hα
    exact (hb α i x hx).trans (single_le_sum (f := A) (fun _ _ => ha _) hmem)
  have he : rem K p α ≤ L*K := by
    calc _ ≤ ∑ _j : Fin L, K := sum_le_sum fun _ _ => by split <;> omega
      _ = _ := by simp
  rw [mul_assoc]
  exact bounded hw hw1 hD hT ht (hasJets_mean hq hc hr hp hg i) hs hH ha' (L*K) he
    (by omega) ⟨h1,h2⟩

/-- Product estimate for a whole family of source densities, with one constant on the box.
If no path exists one may take T = 0. No inverse of a hat covariance enters the hypothesis. -/
theorem labelled_bound (hq : Rapid Q) (hc : Compatible U B d R g) (hr : Reads U g)
    (hg : Regular R g) (hp : polynomial R g) (hD : 0 ≤ D₀) :
    ∃ C₀ : ℝ, 0 ≤ C₀ ∧ ∀ i w, (∀ l, 0 ≤ w l) → (∀ l, w l ≤ 1) →
      ∀ p : Knobs L, |p.1| ≤ D₀ → (∀ l, |p.2 l| ≤ D₀ * w l) →
      ∀ T : ℝ, 0 ≤ T → (∀ ls, Path U B d K ls → price w ls ≤ T) →
      |response [] (mean U B d R g (Q i)) p| ≤ C₀ * T := by
  obtain ⟨A, hA, hb⟩ := labelled_jet_bound hq hc hr hg hp hD
  refine ⟨A, hA, fun i w hw hw1 p h1 h2 T hT ht => ?_⟩
  simpa [price] using hb i w hw hw1 p h1 h2 T hT ht [] (by simp)

/-- For fixed Gaussian weight and box radius, the bound is uniform over the indicated parameter boxes. -/
theorem usage_labelled_bound [Fintype C] [DecidableEq C] [Nonempty C] (h : FreeReusable U (K+1))
    (hc : Compatible U B d R (xg U K)) (A : Row K ≃L[ℝ] Row K) (c : ℝ) (hD : 0 ≤ D₀) :
    ∃ C₀ : ℝ, 0 ≤ C₀ ∧ ∀ w, (∀ l, 0 ≤ w l) → (∀ l, w l ≤ 1) →
      ∀ p : Knobs L, |p.1| ≤ D₀ → (∀ l, |p.2 l| ≤ D₀ * w l) →
      ∀ T : ℝ, 0 ≤ T → (∀ ls, Path U B d K ls → price w ls ≤ T) →
      |response [] (inputMean U B d R A c) p| ≤ C₀ * T := by
  have hq := rapid_gaussian A c
  have hg := regular_xg h R
  have hr := reads_xg h
  have he : inputMean U B d R A c = mean U B d R (xg U K) (gaussian A c) :=
    funext fun p => (mean_eq hc hr hg.meas (hq.smooth ()).continuous.measurable p).symm
  rw [he]
  obtain ⟨C₀,hC,hh⟩ := labelled_bound hq hc hr hg (polynomial_xg h R) hD
  exact ⟨C₀,hC,hh ()⟩

open VardimReal.Forward AllRoots

variable {n : PosProfile C}

private lemma price_path_class (hw : ∀ i, 0 ≤ w i) {k : ℕ} {ls} (hp : Path U B d k ls)
    (ht : ∀ (l : Fin L) (j : Fin K), ∀ r ∈ U.partners j, B l j r ≠ 0 →
      U.skeleton.outputClass j = U.skeleton.inputClass k → w l ≤ U.refocusSum n j r) :
    ∃ t : Fin K, d t ≠ 0 ∧ price w ls ≤ incoming U n k t := by
  induction hp with
  | @start k j hj hd =>
    refine ⟨j,hd,le_trans ?_ (single_le_sum (f := U.pathWeight n j)
      (fun _ _ => weight_nonneg _ _) hj)⟩
    rw [U.pathWeight_rec]
    simp only [price,List.count_nil,pow_zero,prod_const_one,ite_true]
    exact le_add_of_nonneg_right (sum_nonneg fun r _ =>
      mul_nonneg (refocus_nonneg _ _ _ _) (incoming_nonneg _ _))
  | @link k r j l ls hj hr hb _ ih =>
    have hjk := (U.causal _ _ hj).2
    have hrk := (opp_classes (U.mem_partners.mp hr)).1.trans hjk
    obtain ⟨t,hd,hT⟩ := ih (fun l i s hs hbi hi => ht l i s hs hbi (hi.trans hrk))
    refine ⟨t,hd,le_trans ?_ (single_le_sum (f := U.pathWeight n t)
      (fun _ _ => weight_nonneg _ _) hj)⟩
    have he : price w (l::ls) = price w ls * w l := by
      rw [← price_snoc]
      exact prod_congr rfl fun i _ => by rw [List.count_cons,List.count_append,List.count_singleton]
    rw [he,mul_comm,U.pathWeight_rec]
    refine le_add_of_nonneg_of_le (by split <;> simp) ?_
    exact (mul_le_mul (ht l j r hr hb hjk) hT (price_nonneg hw _) (refocus_nonneg _ _ _ _)).trans
      (single_le_sum (f := fun s => U.refocusSum n j s * incoming U n s t)
        (fun _ _ => mul_nonneg (refocus_nonneg _ _ _ _) (incoming_nonneg _ _)) hr)

lemma price_path (hw : ∀ i, 0 ≤ w i)
    (ht : ∀ (l : Fin L) (j : Fin K), ∀ r ∈ U.partners j, B l j r ≠ 0 → w l ≤ U.refocusSum n j r)
    {k : ℕ} {ls} (hp : Path U B d k ls) :
    ∃ t : Fin K, d t ≠ 0 ∧ price w ls ≤ incoming U n k t :=
  price_path_class hw hp fun l j r hr hb _ => ht l j r hr hb

private lemma price_clip (hw : ∀ i, 0 ≤ w i) (hw1 : ∀ i, w i ≤ 1) {ρ : ℝ} (hρ : 0 ≤ ρ)
    (ls : List (Fin L)) :
    price w ls ≤ price (fun i => max 0 (w i - ρ)) ls + ls.length * ρ := by
  let u := fun i => max 0 (w i - ρ)
  have hu (i) : 0 ≤ u i := le_max_left _ _
  have hu1 (i) : u i ≤ 1 := max_le zero_le_one ((sub_le_self _ hρ).trans (hw1 i))
  induction ls using List.reverseRecOn with
  | nil => simp [price]
  | append_singleton ls j ih =>
    rw [price_snoc, price_snoc, List.length_append, List.length_singleton, Nat.cast_add, Nat.cast_one]
    have h1 : price u ls ≤ 1 := by
      rw [← prod_const_one (s := (univ : Finset (Fin L)))]
      exact prod_le_prod₀ (fun i _ => pow_nonneg (hu i) _) (fun i _ => pow_le_one₀ (hu i) (hu1 i))
    have hj : w j ≤ u j + ρ := sub_le_iff_le_add.mp (le_max_right _ _)
    refine (mul_le_mul_of_nonneg_right ih (hw j)).trans ?_
    rw [add_mul]
    have ht := mul_le_mul_of_nonneg_left hj (price_nonneg hu ls)
    have hq := mul_le_mul_of_nonneg_right h1 hρ
    have hl := mul_le_mul_of_nonneg_left (hw1 j) (show 0 ≤ (ls.length : ℝ) * ρ by positivity)
    change price u ls * w j + _ ≤ price u ls * u j + _
    linarith

/-- All links on a path charge the same class. The additive class floor costs
at most once per link, even if some label occurs several times. -/
theorem price_path_floor {fl : C → ℝ} (hfl : ∀ c, 0 ≤ fl c)
    (hw : ∀ i, 0 ≤ w i) (hw1 : ∀ i, w i ≤ 1)
    (ht : ∀ (l : Fin L) (j : Fin K), ∀ r ∈ U.partners j, B l j r ≠ 0 →
      w l ≤ U.refocusSum n j r + fl (U.skeleton.outputClass j))
    {k : ℕ} {ls} (hp : Path U B d k ls) :
    ∃ t : Fin K, d t ≠ 0 ∧ price w ls ≤ incoming U n k t + k * fl (U.skeleton.inputClass k) := by
  let ρ := fl (U.skeleton.inputClass k)
  let u := fun i => max 0 (w i - ρ)
  have hu (l) (j : Fin K) (r) (hr : r ∈ U.partners j) (hb : B l j r ≠ 0)
      (hj : U.skeleton.outputClass j = U.skeleton.inputClass k) : u l ≤ U.refocusSum n j r := by
    refine max_le (refocus_nonneg _ _ _ _) (sub_le_iff_le_add.mpr ?_)
    simpa only [hj] using ht l j r hr hb
  obtain ⟨t, hd, he⟩ := price_path_class (fun i => le_max_left _ _ : ∀ i, 0 ≤ u i) hp hu
  exact ⟨t, hd, (price_clip hw hw1 (hfl _) ls).trans (add_le_add he
    (mul_le_mul_of_nonneg_right (Nat.cast_le.mpr hp.length_lt.le) (hfl _)))⟩

/-- For the supplied compatible tables and fixed Gaussian weight, the edge ratio times
the absolute source derivative is controlled by the all-root tree sum. The constant depends
on `D₀`: require both `‖p‖ ≤ D₀` (including the source) and the active-pair tree bounds.
This does not identify a moving-centre coefficient. -/
theorem usage_refocus [Fintype C] [DecidableEq C] [Nonempty C] (h : FreeReusable U (K+1))
    (hc : Compatible U B d R (xg U K)) (A : Row K ≃L[ℝ] Row K) (c : ℝ)
    (hd : ∀ t : Fin K, d t ≠ 0 → t.val ∈ U.partners K) (hD : 0 < D₀) :
    ∃ C₀ : ℝ, 0 ≤ C₀ ∧ ∀ (n : PosProfile C) (p : Knobs L), ‖p‖ ≤ D₀ →
      (∀ (l : Fin L) (j : Fin K), ∀ r ∈ U.partners j, B l j r ≠ 0 → |p.2 l| ≤ D₀ * U.refocusSum n j r) →
      U.edgeRatio K n * |response [] (inputMean U B d R A c) p| ≤
        C₀ * ∑ r ∈ U.partners K, U.refocusSum n K r := by
  obtain ⟨C₀,hC,hb⟩ := usage_labelled_bound h hc A c hD.le
  refine ⟨C₀,hC,fun n p hp ht => ?_⟩
  let w (l : Fin L) := |p.2 l| / D₀
  have hw (l) : 0 ≤ w l := div_nonneg (abs_nonneg _) hD.le
  have hw1 (l) : w l ≤ 1 :=
    (div_le_one hD).mpr ((norm_le_pi_norm p.2 l).trans ((norm_snd_le _).trans hp))
  have hl (l : Fin L) (j : Fin K) (r) (hr : r ∈ U.partners j) (hn : B l j r ≠ 0) :
      w l ≤ U.refocusSum n j r :=
    (div_le_iff₀ hD).mpr ((ht l j r hr hn).trans_eq (mul_comm _ _))
  let T := ∑ r ∈ U.partners K, incoming U n K r
  have hT : 0 ≤ T := sum_nonneg fun _ _ => incoming_nonneg _ _
  have hle (ls) (hs : Path U B d K ls) : price w ls ≤ T := by
    obtain ⟨t,hdt,he⟩ := price_path hw hl hs
    exact he.trans (single_le_sum (f := incoming U n K) (fun _ _ => incoming_nonneg _ _) (hd t hdt))
  refine (mul_le_mul_of_nonneg_left (hb w hw hw1 p ((norm_fst_le p).trans hp)
    (fun l => le_of_eq (mul_div_cancel₀ _ hD.ne').symm) T hT hle)
      (U.edgeRatio_pos K n).le).trans_eq ?_
  rw [mul_left_comm]
  unfold T
  rw [mul_sum]
  exact congrArg _ (sum_congr rfl fun r hr => refocusing_path_sum U (U.mem_partners.mp hr) n)

end TensorEngine.DyckTracking.PathJet
