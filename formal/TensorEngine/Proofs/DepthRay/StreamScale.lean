/- The residual stream keeps its embedding scale at init on every depth ray (S0a, task 45).

   A stream whose block k adds c (B_k/√n) y_k(stream), B_k a fresh Gaussian block of `Programs.matsLaw`, y_k causal
   (sees only earlier blocks and the side blocks) and of mean square ≤ Y, satisfies pathwise
   ms(x_l) ≥ ms(u) + N_l with N_l a sum of increments 2c⟨x_k, B_k y_k/√n⟩_n orthogonal to the past. Kolmogorov's
   inequality (`kolmogorov_orth`, first passage, no conditional expectations) and E N_L² ≤ 4c²LY(ms u + c²LY)/n give
   `stream_min_ms`, uniform in L on the engine's ray c = c₀ L^-α, α ≥ ½. It verifies the forward α ≥ ½ stream reading
   and the stated `norm eps dominance` for the single-matrix pre-norm network (`netX_min_ms`, `netX_min_ms_ray`). -/
import Mathlib.Probability.Independence.Integration
import Mathlib.Probability.Moments.Variance
import TensorEngine.OpsReal.Elementwise
import TensorEngine.Proofs.PreNormLimit.OneStepScaled
import TensorEngine.Proofs.Programs.Gauss
import TensorEngine.Proofs.Programs.Stability.OpNorm

set_option linter.unusedSectionVars false

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.DepthRay

section Orth

variable {I : Type*} [Fintype I] [DecidableEq I]

/-- H depends only on the coordinates in S. -/
def Det (S : Set I) (H : (I → ℝ) → ℝ) : Prop :=
  ∀ w w' : I → ℝ, (∀ p ∈ S, w p = w' p) → H w = H w'

lemma Det.mono {S S' : Set I} (h : S ⊆ S') {H : (I → ℝ) → ℝ} (hH : Det S H) : Det S' H :=
  fun w w' hw => hH w w' fun p hp => hw p (h hp)

/-- Measurable functions of disjoint coordinate sets are independent. -/
lemma indep_of_det {β γ : Type*} [MeasurableSpace β] [MeasurableSpace γ] {S T : Set I} (hST : Disjoint S T)
    {F : (I → ℝ) → β} {G : (I → ℝ) → γ} (hF : Measurable F) (hG : Measurable G)
    (hFd : ∀ w w' : I → ℝ, (∀ p ∈ S, w p = w' p) → F w = F w')
    (hGd : ∀ w w' : I → ℝ, (∀ p ∈ T, w p = w' p) → G w = G w') :
    IndepFun F G (Programs.stdG I) := by
  classical
  have hind : iIndepFun (fun i (x : I → ℝ) => x i) (Programs.stdG I) :=
    iIndepFun_pi (X := fun _ (y : ℝ) => y) (fun _ => aemeasurable_id)
  set S' : Finset I := Finset.univ.filter (· ∈ S) with hS'
  set T' : Finset I := Finset.univ.filter (· ∈ T) with hT'
  have hdisj : Disjoint S' T' := by
    rw [Finset.disjoint_left]
    intro p hp hp'
    simp only [hS', hT', Finset.mem_filter, Finset.mem_univ, true_and] at hp hp'
    exact Set.disjoint_left.1 hST hp hp'
  have h := hind.indepFun_finset S' T' hdisj fun i => measurable_pi_apply i
  have hext : ∀ R : Finset I, Measurable fun v : R → ℝ => (fun q => if hq : q ∈ R then v ⟨q, hq⟩ else 0 : I → ℝ) :=
    fun R => measurable_pi_iff.2 fun q => by
      by_cases hq : q ∈ R <;> simp only [hq, dite_true, dite_false] <;> fun_prop
  have eF : F = (fun v : S' → ℝ => F fun q => if hq : q ∈ S' then v ⟨q, hq⟩ else 0) ∘ fun a (i : S') => a i := by
    funext w
    refine hFd _ _ fun q hq => ?_
    have : q ∈ S' := by simp [hS', hq]
    simp [this]
  have eG : G = (fun v : T' → ℝ => G fun q => if hq : q ∈ T' then v ⟨q, hq⟩ else 0) ∘ fun a (i : T') => a i := by
    funext w
    refine hGd _ _ fun q hq => ?_
    have : q ∈ T' := by simp [hT', hq]
    simp [this]
  rw [eF, eG]
  exact h.comp (hF.comp (hext S')) (hG.comp (hext T'))

/-- A coordinate outside S is independent of every measurable function of the coordinates in S. -/
lemma indep_coord {S : Set I} {p : I} (hp : p ∉ S) {H : (I → ℝ) → ℝ} (hd : Det S H) (hm : Measurable H) :
    IndepFun (fun w : I → ℝ => w p) H (Programs.stdG I) :=
  indep_of_det (S := {p}) (Set.disjoint_singleton_left.2 hp) (measurable_pi_apply p) hm
    (fun _ _ h => h p rfl) hd

lemma integral_coord (p : I) : ∫ w : I → ℝ, w p ∂Programs.stdG I = 0 := by
  have h := integral_map (μ := Programs.stdG I) (φ := fun w : I → ℝ => w p) (f := fun x : ℝ => x)
    (measurable_pi_apply p).aemeasurable aestronglyMeasurable_id
  rw [Programs.map_coord p, integral_id_gaussianReal] at h
  exact h.symm

lemma integral_coord_sq (p : I) : ∫ w : I → ℝ, w p ^ 2 ∂Programs.stdG I = 1 := by
  have h := integral_map (μ := Programs.stdG I) (φ := fun w : I → ℝ => w p) (f := fun x : ℝ => x ^ 2)
    (measurable_pi_apply p).aemeasurable (by fun_prop)
  have hv := variance_of_integral_eq_zero (μ := gaussianReal 0 1) (X := id) aemeasurable_id
    integral_id_gaussianReal
  rw [variance_id_gaussianReal, Programs.map_coord p] at *
  simpa using h.symm.trans hv.symm

/-- E[w_p H] = 0 for a coordinate p outside S and an S-determined H. -/
lemma integral_coord_mul {S : Set I} {p : I} (hp : p ∉ S) {H : (I → ℝ) → ℝ} (hd : Det S H)
    (hm : Measurable H) : ∫ w, w p * H w ∂Programs.stdG I = 0 := by
  have := (indep_coord hp hd hm).integral_mul_eq_mul_integral (measurable_pi_apply p).aestronglyMeasurable
    hm.aestronglyMeasurable
  simpa [integral_coord] using this

lemma memLp_coord_mul {S : Set I} {p : I} (hp : p ∉ S) {H : (I → ℝ) → ℝ} (hd : Det S H)
    (hm : Measurable H) (hH : MemLp H 2 (Programs.stdG I)) :
    MemLp (fun w => w p * H w) 2 (Programs.stdG I) := by
  refine (memLp_two_iff_integrable_sq (((measurable_pi_apply p).mul hm).aestronglyMeasurable)).2 ?_
  have hi := (indep_coord hp hd hm).comp (φ := fun x : ℝ => x ^ 2) (ψ := fun x : ℝ => x ^ 2) (by fun_prop)
    (by fun_prop)
  have := hi.integrable_mul (Programs.memLp_coord p).integrable_sq hH.integrable_sq
  refine this.congr (Filter.Eventually.of_forall fun w => ?_)
  simp [mul_pow]

lemma integral_coord_sq_mul {S : Set I} {p : I} (hp : p ∉ S) {H : (I → ℝ) → ℝ} (hd : Det S H)
    (hm : Measurable H) : ∫ w, (w p * H w) ^ 2 ∂Programs.stdG I = ∫ w, H w ^ 2 ∂Programs.stdG I := by
  have hi := (indep_coord hp hd hm).comp (φ := fun x : ℝ => x ^ 2) (ψ := fun x : ℝ => x ^ 2) (by fun_prop)
    (by fun_prop)
  have := hi.integral_mul_eq_mul_integral (by fun_prop : Measurable fun w : I → ℝ => w p ^ 2).aestronglyMeasurable
    (by fun_prop : Measurable fun w => H w ^ 2).aestronglyMeasurable
  simpa [mul_pow, integral_coord_sq] using this

section Block

variable {ι : Type*} [Fintype ι] {S : Set I} {q : ι → I} {h : ι → (I → ℝ) → ℝ}

lemma block_memLp (hS : ∀ a, q a ∉ S) (hd : ∀ a, Det S (h a)) (hm : ∀ a, Measurable (h a))
    (hl : ∀ a, MemLp (h a) 2 (Programs.stdG I)) :
    MemLp (fun w => ∑ a, w (q a) * h a w) 2 (Programs.stdG I) :=
  memLp_finsetSum (f := fun a w => w (q a) * h a w) _ fun a _ => memLp_coord_mul (hS a) (hd a) (hm a) (hl a)

/-- A Gaussian block combination Σ_a w_(q a) h_a is orthogonal to every function of the coordinates in S. -/
lemma block_orth (hS : ∀ a, q a ∉ S) (hd : ∀ a, Det S (h a)) (hm : ∀ a, Measurable (h a))
    (hl : ∀ a, MemLp (h a) 2 (Programs.stdG I)) {G : (I → ℝ) → ℝ} (hGd : Det S G) (hGm : Measurable G)
    (hG : MemLp G 2 (Programs.stdG I)) :
    ∫ w, (∑ a, w (q a) * h a w) * G w ∂Programs.stdG I = 0 := by
  have e : ∀ w, (∑ a, w (q a) * h a w) * G w = ∑ a, w (q a) * (h a w * G w) := fun w => by
    rw [Finset.sum_mul]
    exact Finset.sum_congr rfl fun a _ => by ring
  simp_rw [e]
  rw [integral_finsetSum]
  · refine Finset.sum_eq_zero fun a _ => integral_coord_mul (hS a) (H := fun w => h a w * G w) ?_ ?_
    · exact fun w w' hw => by simp only [hd a w w' hw, hGd w w' hw]
    · exact (hm a).mul hGm
  · intro a _
    have := (memLp_coord_mul (hS a) (hd a) (hm a) (hl a)).integrable_mul hG
    refine this.congr (Filter.Eventually.of_forall fun w => ?_)
    simp [mul_assoc]

/-- E (Σ_a w_(q a) h_a)² = Σ_a E h_a² for distinct coordinates q a outside S. -/
lemma block_sq (hq : Function.Injective q) (hS : ∀ a, q a ∉ S) (hd : ∀ a, Det S (h a))
    (hm : ∀ a, Measurable (h a)) (hl : ∀ a, MemLp (h a) 2 (Programs.stdG I)) :
    ∫ w, (∑ a, w (q a) * h a w) ^ 2 ∂Programs.stdG I = ∑ a, ∫ w, h a w ^ 2 ∂Programs.stdG I := by
  have hu := fun a => memLp_coord_mul (hS a) (hd a) (hm a) (hl a)
  have e : ∀ w, (∑ a, w (q a) * h a w) ^ 2 = ∑ a, ∑ b, (w (q a) * h a w) * (w (q b) * h b w) := fun w => by
    rw [sq, Finset.sum_mul_sum]
  simp_rw [e]
  have hi : ∀ a b, Integrable (fun w => (w (q a) * h a w) * (w (q b) * h b w)) (Programs.stdG I) :=
    fun a b => (hu a).integrable_mul (hu b)
  rw [integral_finsetSum _ fun a _ => integrable_finsetSum _ fun b _ => hi a b]
  refine Finset.sum_congr rfl fun a _ => ?_
  rw [integral_finsetSum _ fun b _ => hi a b]
  rw [Finset.sum_eq_single a]
  · simpa [sq] using integral_coord_sq_mul (hS a) (hd a) (hm a)
  · intro b _ hba
    have hnot : q a ∉ S ∪ {q b} := by
      simp only [Set.mem_union, Set.mem_singleton_iff, not_or]
      exact ⟨hS a, fun h => hba (hq h).symm⟩
    have hdet : Det (S ∪ {q b}) (fun w => h a w * (w (q b) * h b w)) := fun w w' hw => by
      have h1 := hd a w w' fun p hp => hw p (Or.inl hp)
      have h2 := hd b w w' fun p hp => hw p (Or.inl hp)
      have h3 : w (q b) = w' (q b) := hw _ (Or.inr rfl)
      simp only [h1, h2, h3]
    have := integral_coord_mul hnot hdet ((hm a).mul ((measurable_pi_apply (q b)).mul (hm b)))
    simpa [mul_assoc] using this
  · simp

end Block

section Kolmogorov

variable {J : Type*} [Fintype J] (S : ℕ → Set I)

/-- Kolmogorov's inequality for a vector process (coordinates j ∈ J) whose increments are orthogonal to the past:
    P(∃ l ≤ L, Σ_j N_l,j² ≥ t) ≤ E Σ_j N_L,j² / t. -/
theorem kolmogorov_orth_vec (N : ℕ → J → (I → ℝ) → ℝ) (L : ℕ) (hmono : ∀ j l, j ≤ l → l ≤ L → S j ⊆ S l)
    (hNm : ∀ l ≤ L, ∀ a, Measurable (N l a)) (hNd : ∀ l ≤ L, ∀ a, Det (S l) (N l a))
    (hN2 : ∀ l ≤ L, ∀ a, MemLp (N l a) 2 (Programs.stdG I))
    (horth : ∀ l ≤ L, ∀ a G, Det (S l) G → Measurable G → MemLp G 2 (Programs.stdG I) →
      ∫ w, (N L a w - N l a w) * G w ∂Programs.stdG I = 0)
    {t : ℝ} (ht : 0 < t) :
    Programs.stdG I {w | ∃ l ≤ L, t ≤ ∑ a, N l a w ^ 2}
      ≤ ENNReal.ofReal ((∫ w, ∑ a, N L a w ^ 2 ∂Programs.stdG I) / t) := by
  classical
  set μ := Programs.stdG I
  set Q : ℕ → (I → ℝ) → ℝ := fun l w => ∑ a, N l a w ^ 2 with hQ
  have hQm : ∀ l ≤ L, Measurable (Q l) := fun l hl =>
    Finset.measurable_sum _ fun a _ => (hNm l hl a).pow_const 2
  have hQi : ∀ l ≤ L, Integrable (Q l) μ := fun l hl =>
    integrable_finsetSum _ fun a _ => (hN2 l hl a).integrable_sq
  set A : ℕ → Set (I → ℝ) := fun l => {w | t ≤ Q l w ∧ ∀ j < l, Q j w < t} with hA
  have hAm : ∀ l ≤ L, MeasurableSet (A l) := fun l hl => by
    have : A l = {w | t ≤ Q l w} ∩ ⋂ j ∈ Finset.range l, {w | Q j w < t} := by
      ext w
      simp [hA]
    rw [this]
    refine (measurableSet_le measurable_const (hQm l hl)).inter
      (Finset.measurableSet_biInter _ fun j hj => measurableSet_lt (hQm j ?_) measurable_const)
    exact (Finset.mem_range.1 hj).le.trans hl
  have hAd : ∀ l ≤ L, ∀ w w', (∀ p ∈ S l, w p = w' p) → (w ∈ A l ↔ w' ∈ A l) := fun l hl w w' hw => by
    have hj : ∀ j ≤ l, Q j w = Q j w' := fun j hj => by
      simp only [hQ]
      exact Finset.sum_congr rfl fun a _ => by
        rw [hNd j (hj.trans hl) a w w' fun p hp => hw p (hmono j l hj hl hp)]
    simp only [hA, Set.mem_ofPred_eq, hj l le_rfl]
    exact and_congr_right fun _ => forall_congr' fun j => forall_congr' fun hjl => by rw [hj j hjl.le]
  have hdisj : ∀ l l', l < l' → Disjoint (A l) (A l') := fun l l' hll' =>
    Set.disjoint_left.2 fun w hw hw' => absurd (hw'.2 l hll') (not_lt.2 hw.1)
  -- first passage at l: the cross term ⟨N_l, N_L − N_l⟩ on A l integrates to 0
  have key : ∀ l ≤ L, t * μ.real (A l) ≤ ∫ w in A l, Q L w ∂μ := fun l hl => by
    have hI3 : ∀ a, Integrable (fun w => N l a w * (N L a w - N l a w)) μ := fun a =>
      (hN2 l hl a).integrable_mul ((hN2 L le_rfl a).sub (hN2 l hl a))
    have hG0 : ∀ a, ∫ w in A l, N l a w * (N L a w - N l a w) ∂μ = 0 := fun a => by
      have hGd : Det (S l) ((A l).indicator (N l a)) := fun w w' hw => by
        by_cases h : w ∈ A l
        · rw [Set.indicator_of_mem h, Set.indicator_of_mem ((hAd l hl w w' hw).1 h), hNd l hl a w w' hw]
        · rw [Set.indicator_of_notMem h, Set.indicator_of_notMem (fun h' => h ((hAd l hl w w' hw).2 h'))]
      have := horth l hl a _ hGd ((hNm l hl a).indicator (hAm l hl)) ((hN2 l hl a).indicator (hAm l hl))
      rw [← integral_indicator (hAm l hl), ← this]
      refine integral_congr_ae (Filter.Eventually.of_forall fun w => ?_)
      by_cases h : w ∈ A l <;> simp [h, mul_comm]
    have hsplit : ∫ w in A l, (Q l w + 2 * ∑ a, N l a w * (N L a w - N l a w)) ∂μ = ∫ w in A l, Q l w ∂μ := by
      rw [integral_add (hQi l hl).integrableOn
        ((integrable_finsetSum _ fun a _ => hI3 a).integrableOn.const_mul 2), integral_const_mul,
        integral_finsetSum _ fun a _ => (hI3 a).integrableOn]
      simp [hG0]
    calc t * μ.real (A l) = ∫ w in A l, t ∂μ := by rw [setIntegral_const, smul_eq_mul, mul_comm]
      _ ≤ ∫ w in A l, Q l w ∂μ :=
          setIntegral_mono_on (integrableOn_const (by simp [μ])) (hQi l hl).integrableOn (hAm l hl)
            fun w hw => hw.1
      _ = ∫ w in A l, (Q l w + 2 * ∑ a, N l a w * (N L a w - N l a w)) ∂μ := hsplit.symm
      _ ≤ ∫ w in A l, Q L w ∂μ := by
          refine setIntegral_mono_on ((hQi l hl).integrableOn.add
            ((integrable_finsetSum _ fun a _ => hI3 a).integrableOn.const_mul 2)) (hQi L le_rfl).integrableOn
            (hAm l hl) fun w _ => ?_
          simp only [hQ, Finset.mul_sum, ← Finset.sum_add_distrib]
          exact Finset.sum_le_sum fun a _ => by nlinarith [sq_nonneg (N L a w - N l a w)]
  have hcover : {w | ∃ l ≤ L, t ≤ Q l w} ⊆ ⋃ l ∈ Finset.range (L + 1), A l := fun w ⟨l, hl, hw⟩ => by
    have hex : ∃ m, t ≤ Q m w := ⟨l, hw⟩
    have hm := Nat.find_spec hex
    refine Set.mem_biUnion (x := Nat.find hex) (Finset.mem_range.2 ?_) ⟨hm, fun j hj => ?_⟩
    · exact Nat.lt_succ_of_le ((Nat.find_min' hex hw).trans hl)
    · exact not_le.1 (Nat.find_min hex hj)
  have hpd : (↑(Finset.range (L + 1)) : Set ℕ).PairwiseDisjoint A := fun l _ l' _ hll' => by
    rcases lt_or_gt_of_ne hll' with h | h
    · exact hdisj l l' h
    · exact (hdisj l' l h).symm
  have hAm' : ∀ l ∈ Finset.range (L + 1), MeasurableSet (A l) := fun l hl =>
    hAm l (Nat.lt_succ_iff.1 (Finset.mem_range.1 hl))
  have hQ0 : ∀ w, 0 ≤ Q L w := fun w => Finset.sum_nonneg fun a _ => sq_nonneg _
  have hsum : ∑ l ∈ Finset.range (L + 1), (∫ w in A l, Q L w ∂μ) ≤ ∫ w, Q L w ∂μ := by
    rw [← integral_biUnion_finset (Finset.range (L + 1)) hAm' hpd fun l _ => (hQi L le_rfl).integrableOn]
    exact setIntegral_le_integral (hQi L le_rfl) (Filter.Eventually.of_forall hQ0)
  have hreal : t * μ.real (⋃ l ∈ Finset.range (L + 1), A l) ≤ ∫ w, Q L w ∂μ := by
    rw [measureReal_biUnion_finset hpd hAm', Finset.mul_sum]
    exact (Finset.sum_le_sum fun l hl => key l (Nat.lt_succ_iff.1 (Finset.mem_range.1 hl))).trans hsum
  calc μ {w | ∃ l ≤ L, t ≤ Q l w} ≤ μ (⋃ l ∈ Finset.range (L + 1), A l) := measure_mono hcover
    _ = ENNReal.ofReal (μ.real (⋃ l ∈ Finset.range (L + 1), A l)) := (ofReal_measureReal (measure_ne_top _ _)).symm
    _ ≤ _ := ENNReal.ofReal_le_ofReal (by rw [le_div_iff₀ ht]; linarith)

/-- Kolmogorov's inequality for increments orthogonal to the past (the one-coordinate case of
    `kolmogorov_orth_vec`): P(∃ l ≤ L, |N_l| ≥ t) ≤ E N_L² / t². -/
theorem kolmogorov_orth (N : ℕ → (I → ℝ) → ℝ) (L : ℕ) (hmono : ∀ j l, j ≤ l → l ≤ L → S j ⊆ S l)
    (hNm : ∀ l ≤ L, Measurable (N l)) (hNd : ∀ l ≤ L, Det (S l) (N l))
    (hN2 : ∀ l ≤ L, MemLp (N l) 2 (Programs.stdG I))
    (horth : ∀ l ≤ L, ∀ G, Det (S l) G → Measurable G → MemLp G 2 (Programs.stdG I) →
      ∫ w, (N L w - N l w) * G w ∂Programs.stdG I = 0)
    {t : ℝ} (ht : 0 < t) :
    Programs.stdG I {w | ∃ l ≤ L, t ≤ |N l w|}
      ≤ ENNReal.ofReal ((∫ w, N L w ^ 2 ∂Programs.stdG I) / t ^ 2) := by
  have hK := kolmogorov_orth_vec (J := Unit) S (fun l _ => N l) L hmono (fun l hl _ => hNm l hl)
    (fun l hl _ => hNd l hl) (fun l hl _ => hN2 l hl) (fun l hl _ G hGd hGm hG => horth l hl G hGd hGm hG)
    (pow_pos ht 2)
  simp only [Finset.univ_unique, Finset.sum_singleton] at hK
  refine (measure_mono fun w (hw : ∃ l ≤ L, t ≤ |N l w|) => ?_).trans hK
  obtain ⟨l, hl, hw⟩ := hw
  exact ⟨l, hl, (pow_le_pow_left₀ ht.le hw 2).trans_eq (sq_abs _)⟩

end Kolmogorov

end Orth

section Stream

/-- Block k of the family as a matrix (0 outside). -/
def wOf {M n : ℕ} (Ws : Programs.Idx M n → ℝ) (k : ℕ) : Fin n → Fin n → ℝ :=
  if h : k < M then Programs.blk Ws ⟨k, h⟩ else fun _ _ => 0

/-- A stream whose block k adds c · (B_k/√n) y_k(stream). -/
def gstream {L n : ℕ} (c : ℝ) (u : Fin n → ℝ) (y : ℕ → (Programs.Idx (2 * L) n → ℝ) → (Fin n → ℝ) → Fin n → ℝ)
    (Ws : Programs.Idx (2 * L) n → ℝ) : ℕ → Fin n → ℝ
  | 0 => u
  | k + 1 => fun i => Ops.residualAdd (gstream c u y Ws k i)
      (Ops.linear (1 / Real.sqrt n) (wOf Ws k) (y k Ws (gstream c u y Ws k)) i) c

section Pathwise

variable {L n : ℕ} (c : ℝ) (u : Fin n → ℝ) (y : ℕ → (Programs.Idx (2 * L) n → ℝ) → (Fin n → ℝ) → Fin n → ℝ)
  (Ws : Programs.Idx (2 * L) n → ℝ)

/-- The branch B_k y_k/√n of block k. -/
def bvec (k : ℕ) : Fin n → ℝ := Ops.linear (1 / Real.sqrt n) (wOf Ws k) (y k Ws (gstream c u y Ws k))

/-- The cross term (1/n) Σ_i x_k,i (B_k y_k/√n)_i. -/
def xcross (k : ℕ) : ℝ := (∑ i, gstream c u y Ws k i * bvec c u y Ws k i) / n

/-- N_l = Σ_{k<l} 2c X_k. -/
def nsum (l : ℕ) : ℝ := ∑ k ∈ Finset.range l, 2 * c * xcross c u y Ws k

lemma gstream_succ (k : ℕ) (i : Fin n) :
    gstream c u y Ws (k + 1) i = gstream c u y Ws k i + c * bvec c u y Ws k i := rfl

lemma ms_succ (k : ℕ) : Programs.Stab.ms (gstream c u y Ws (k + 1)) =
    Programs.Stab.ms (gstream c u y Ws k) + 2 * c * xcross c u y Ws k
      + c ^ 2 * Programs.Stab.ms (bvec c u y Ws k) := by
  have h : ∀ i, (gstream c u y Ws k i + c * bvec c u y Ws k i) ^ 2 = gstream c u y Ws k i ^ 2
      + 2 * c * (gstream c u y Ws k i * bvec c u y Ws k i) + c ^ 2 * bvec c u y Ws k i ^ 2 := fun i => by ring
  simp only [Programs.Stab.ms, xcross, gstream_succ, h, Finset.sum_add_distrib, ← Finset.mul_sum]
  ring

/-- Pathwise: ms(x_l) ≥ ms(u) + N_l. -/
lemma ms_ge (l : ℕ) : Programs.Stab.ms u + nsum c u y Ws l ≤ Programs.Stab.ms (gstream c u y Ws l) := by
  induction l with
  | zero => simp [nsum, gstream, Programs.Stab.ms]
  | succ l ih =>
    have h0 : 0 ≤ Programs.Stab.ms (bvec c u y Ws l) := by
      unfold Programs.Stab.ms
      positivity
    rw [ms_succ, nsum, Finset.sum_range_succ, ← nsum]
    nlinarith [sq_nonneg c, mul_nonneg (sq_nonneg c) h0]

lemma bvec_apply (k : ℕ) (i : Fin n) : bvec c u y Ws k i =
    (∑ j, wOf Ws k i j * y k Ws (gstream c u y Ws k) j) * (1 / Real.sqrt n) := by
  simp [bvec]

/-- The coefficient of the entry (p.1, p.2) of block k in the cross term: x_k,i y_k,j / (n √n). -/
def xh (k : ℕ) (p : Fin n × Fin n) : ℝ :=
  gstream c u y Ws k p.1 * (y k Ws (gstream c u y Ws k) p.2 * (1 / Real.sqrt n)) / n

lemma sum_xh_sq (hn : 0 < n) (k : ℕ) : ∑ p, xh c u y Ws k p ^ 2 =
    Programs.Stab.ms (gstream c u y Ws k) * Programs.Stab.ms (y k Ws (gstream c u y Ws k)) / n := by
  have h : Real.sqrt n ^ 2 = n := Real.sq_sqrt (Nat.cast_nonneg n)
  have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  have hs : Real.sqrt n ≠ 0 := by positivity
  have hterm : ∀ a b : ℝ, (a * (b * (1 / Real.sqrt n)) / n) ^ 2 = (a ^ 2 / n) * (b ^ 2 / n) / n := fun a b => by
    field_simp
    rw [h]
  simp only [xh, hterm, Fintype.sum_prod_type, Programs.Stab.ms]
  simp only [Finset.sum_div, Finset.sum_mul_sum]

end Pathwise

section Probabilistic

open Programs (Idx matsLaw)

/-- The coordinates a block k may depend on: earlier blocks and the side blocks L, ..., 2L − 1. -/
def past (L n k : ℕ) : Set (Idx (2 * L) n) := {p | (p.1 : ℕ) < k ∨ L ≤ (p.1 : ℕ)}

/-- y is measurable, causal (y_k sees only `past k`) and bounded in mean square by Y. -/
structure Causal {L n : ℕ} (Y : ℝ) (y : ℕ → (Idx (2 * L) n → ℝ) → (Fin n → ℝ) → Fin n → ℝ) : Prop where
  meas : ∀ k, Measurable (fun p : (Idx (2 * L) n → ℝ) × (Fin n → ℝ) => y k p.1 p.2)
  causal : ∀ k Ws Ws' x, (∀ p : Idx (2 * L) n, ((p.1 : ℕ) < k ∨ L ≤ (p.1 : ℕ)) → Ws p = Ws' p) →
    y k Ws x = y k Ws' x
  bdd : ∀ k Ws x, Programs.Stab.ms (y k Ws x) ≤ Y

variable {L n : ℕ} {c Y : ℝ} {u : Fin n → ℝ} {y : ℕ → (Idx (2 * L) n → ℝ) → (Fin n → ℝ) → Fin n → ℝ}

lemma wOf_meas {k : ℕ} (i j : Fin n) : Measurable (fun Ws : Idx (2 * L) n → ℝ => wOf Ws k i j) := by
  unfold wOf
  split_ifs
  · exact measurable_pi_apply _
  · exact measurable_const

lemma wOf_apply {k : ℕ} (hk : k < L) (Ws : Idx (2 * L) n → ℝ) (i j : Fin n) :
    wOf Ws k i j = Ws (⟨k, by omega⟩, i, j) := by
  simp [wOf, show k < 2 * L by omega, Programs.blk]

lemma yk_meas (hy : Causal Y y) {k : ℕ} (hg : Measurable fun Ws : Idx (2 * L) n → ℝ => gstream c u y Ws k)
    (j : Fin n) : Measurable fun Ws => y k Ws (gstream c u y Ws k) j :=
  (measurable_pi_apply j).comp ((hy.meas k).comp (measurable_id.prodMk hg))

lemma bvec_meas (hy : Causal Y y) {k : ℕ} (hg : Measurable fun Ws : Idx (2 * L) n → ℝ => gstream c u y Ws k)
    (i : Fin n) : Measurable fun Ws => bvec c u y Ws k i := by
  simp only [bvec_apply]
  exact (Finset.measurable_sum _ fun j _ => (wOf_meas i j).mul (yk_meas hy hg j)).mul measurable_const

lemma gs_meas (hy : Causal Y y) (k : ℕ) : Measurable fun Ws : Idx (2 * L) n → ℝ => gstream c u y Ws k := by
  induction k with
  | zero => exact measurable_const
  | succ k ih =>
    refine measurable_pi_iff.2 fun i => ?_
    simp only [gstream_succ]
    exact ((measurable_pi_apply i).comp ih).add (measurable_const.mul (bvec_meas hy ih i))

lemma bvec_det (hy : Causal Y y) {k : ℕ} (hk : k < L) {Ws Ws' : Idx (2 * L) n → ℝ}
    (hW : ∀ p ∈ past L n (k + 1), Ws p = Ws' p) (hg : gstream c u y Ws k = gstream c u y Ws' k) :
    bvec c u y Ws k = bvec c u y Ws' k := by
  funext i
  have hyy : y k Ws (gstream c u y Ws k) = y k Ws' (gstream c u y Ws' k) := by
    rw [hg]
    exact hy.causal k Ws Ws' _ fun p hp => hW p (by rcases hp with hp | hp <;> simp only [past, Set.mem_ofPred_eq] <;> omega)
  simp only [bvec_apply, hyy, wOf_apply hk]
  congr 2
  funext j
  rw [hW (⟨k, by omega⟩, i, j) (by simp [past])]

/-- x_k depends only on the coordinates in `past k` (k ≤ L). -/
lemma gs_det (hy : Causal Y y) : ∀ k ≤ L, ∀ Ws Ws' : Idx (2 * L) n → ℝ,
    (∀ p ∈ past L n k, Ws p = Ws' p) → gstream c u y Ws k = gstream c u y Ws' k := by
  intro k
  induction k with
  | zero => intro _ _ _ _; rfl
  | succ k ih =>
    intro hk Ws Ws' hW
    have hg : gstream c u y Ws k = gstream c u y Ws' k :=
      ih (by omega) Ws Ws' fun p hp => hW p (by rcases hp with hp | hp <;> simp only [past, Set.mem_ofPred_eq] <;> omega)
    funext i
    rw [gstream_succ, gstream_succ, congrFun hg i, congrFun (bvec_det hy (by omega) hW hg) i]

lemma yk_det (hy : Causal Y y) {k : ℕ} (hk : k ≤ L) (j : Fin n) :
    Det (past L n k) (fun Ws => y k Ws (gstream c u y Ws k) j) := fun Ws Ws' hW => by
  show y k Ws (gstream c u y Ws k) j = y k Ws' (gstream c u y Ws' k) j
  rw [gs_det hy k hk Ws Ws' hW, hy.causal k Ws Ws' _ hW]

lemma abs_le_of_ms (hn : 0 < n) {v : Fin n → ℝ} (hv : Programs.Stab.ms v ≤ Y) (j : Fin n) :
    |v j| ≤ Real.sqrt (n * Y) := by
  refine Real.abs_le_sqrt ?_
  have h1 : v j ^ 2 ≤ ∑ i, v i ^ 2 := Finset.single_le_sum (f := fun i => v i ^ 2) (fun i _ => sq_nonneg _)
    (Finset.mem_univ j)
  have h2 : ∑ i, v i ^ 2 ≤ n * Y := by
    unfold Programs.Stab.ms at hv
    rw [div_le_iff₀ (by exact_mod_cast hn)] at hv
    linarith
  exact h1.trans h2

lemma yk_memLp (hy : Causal Y y) (hn : 0 < n) (k : ℕ) (j : Fin n) :
    MemLp (fun Ws => y k Ws (gstream c u y Ws k) j) 2 (Programs.stdG (Idx (2 * L) n)) :=
  MemLp.of_bound (yk_meas hy (gs_meas hy k) j).aestronglyMeasurable (Real.sqrt (n * Y))
    (ae_of_all _ fun Ws => by simpa [Real.norm_eq_abs] using abs_le_of_ms hn (hy.bdd k Ws _) j)

/-- Coordinate (i, j) of block k < L. -/
abbrev bq (L n k : ℕ) (hk : k < L) (i j : Fin n) : Idx (2 * L) n := (⟨k, by omega⟩, i, j)

lemma bq_notMem {k : ℕ} (hk : k < L) (i j : Fin n) : bq L n k hk i j ∉ past L n k := by
  simp only [past, bq, Set.mem_ofPred_eq]
  omega

lemma bq_mem {k : ℕ} (hk : k < L) (i j : Fin n) : bq L n k hk i j ∈ past L n (k + 1) := by
  simp only [past, bq, Set.mem_ofPred_eq]
  omega

lemma past_mono {j l : ℕ} (h : j ≤ l) : past L n j ⊆ past L n l := fun p hp => by
  simp only [past, Set.mem_ofPred_eq] at hp ⊢
  omega

/-- The branch of block k < L as a Gaussian combination of the entries of its block. -/
lemma bvec_eq_block {k : ℕ} (hk : k < L) (Ws : Idx (2 * L) n → ℝ) (i : Fin n) :
    bvec c u y Ws k i = ∑ j, Ws (bq L n k hk i j) * (y k Ws (gstream c u y Ws k) j * (1 / Real.sqrt n)) := by
  rw [bvec_apply, Finset.sum_mul]
  exact Finset.sum_congr rfl fun j _ => by rw [wOf_apply hk]; ring

lemma xcross_eq_block {k : ℕ} (hk : k < L) (Ws : Idx (2 * L) n → ℝ) :
    xcross c u y Ws k = ∑ p : Fin n × Fin n, Ws (bq L n k hk p.1 p.2) * xh c u y Ws k p := by
  simp only [xcross, bvec_eq_block hk, Fintype.sum_prod_type, Finset.mul_sum, Finset.sum_div, xh]
  exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring

section Data

variable (hy : Causal Y y) (hn : 0 < n)
include hy hn

lemma row_det {k : ℕ} (hk : k ≤ L) (j : Fin n) :
    Det (past L n k) (fun Ws => y k Ws (gstream c u y Ws k) j * (1 / Real.sqrt n)) :=
  fun w w' hw => by simp only [yk_det hy hk j w w' hw]

lemma row_meas (k : ℕ) (j : Fin n) :
    Measurable (fun Ws : Idx (2 * L) n → ℝ => y k Ws (gstream c u y Ws k) j * (1 / Real.sqrt n)) :=
  (yk_meas hy (gs_meas hy k) j).mul measurable_const

lemma row_memLp (k : ℕ) (j : Fin n) :
    MemLp (fun Ws : Idx (2 * L) n → ℝ => y k Ws (gstream c u y Ws k) j * (1 / Real.sqrt n)) 2
      (Programs.stdG (Idx (2 * L) n)) :=
  (yk_memLp hy hn k j).mul_const _

lemma bvec_memLp {k : ℕ} (hk : k < L) (i : Fin n) :
    MemLp (fun Ws => bvec c u y Ws k i) 2 (Programs.stdG (Idx (2 * L) n)) := by
  have := block_memLp (S := past L n k) (q := fun j => bq L n k hk i j)
    (h := fun j Ws => y k Ws (gstream c u y Ws k) j * (1 / Real.sqrt n)) (fun j => bq_notMem hk i j)
    (fun j => row_det hy hn hk.le j) (fun j => row_meas hy hn k j) (fun j => row_memLp hy hn k j)
  simpa only [← bvec_eq_block hk] using this

lemma gs_memLp : ∀ k ≤ L, ∀ i, MemLp (fun Ws : Idx (2 * L) n → ℝ => gstream c u y Ws k i) 2
    (Programs.stdG (Idx (2 * L) n)) := by
  intro k
  induction k with
  | zero => exact fun _ i => memLp_const (u i)
  | succ k ih =>
    intro hk i
    simp only [gstream_succ]
    exact (ih (by omega) i).add ((bvec_memLp hy hn (by omega) i).const_mul c)

lemma row_memLp_top (k : ℕ) (j : Fin n) :
    MemLp (fun Ws : Idx (2 * L) n → ℝ => y k Ws (gstream c u y Ws k) j * (1 / Real.sqrt n)) ⊤
      (Programs.stdG (Idx (2 * L) n)) :=
  memLp_top_of_bound (row_meas hy hn k j).aestronglyMeasurable (Real.sqrt (n * Y) * |1 / Real.sqrt n|)
    (ae_of_all _ fun Ws => by
      rw [Real.norm_eq_abs, abs_mul]
      exact mul_le_mul_of_nonneg_right (abs_le_of_ms hn (hy.bdd k Ws _) j) (abs_nonneg _))

lemma ms_yk_integrable (k : ℕ) :
    Integrable (fun Ws : Idx (2 * L) n → ℝ => Programs.Stab.ms (y k Ws (gstream c u y Ws k)))
      (Programs.stdG (Idx (2 * L) n)) := by
  unfold Programs.Stab.ms
  exact (integrable_finsetSum _ fun j _ => (yk_memLp hy hn k j).integrable_sq).div_const _

lemma ms_yk_le (k : ℕ) : ∫ Ws, Programs.Stab.ms (y k Ws (gstream c u y Ws k)) ∂Programs.stdG (Idx (2 * L) n) ≤ Y := by
  calc _ ≤ ∫ _, Y ∂Programs.stdG (Idx (2 * L) n) :=
        integral_mono (ms_yk_integrable hy hn k) (integrable_const _) fun Ws => hy.bdd k Ws _
    _ = Y := by simp

lemma integral_bvec_sq {k : ℕ} (hk : k < L) (i : Fin n) :
    ∫ Ws, bvec c u y Ws k i ^ 2 ∂Programs.stdG (Idx (2 * L) n)
      = ∫ Ws, Programs.Stab.ms (y k Ws (gstream c u y Ws k)) ∂Programs.stdG (Idx (2 * L) n) := by
  have hinj : Function.Injective fun j => bq L n k hk i j := fun a b h => by simpa using h
  have := block_sq (S := past L n k) (q := fun j => bq L n k hk i j)
    (h := fun j Ws => y k Ws (gstream c u y Ws k) j * (1 / Real.sqrt n)) hinj (fun j => bq_notMem hk i j)
    (fun j => row_det hy hn hk.le j) (fun j => row_meas hy hn k j) (fun j => row_memLp hy hn k j)
  simp only [← bvec_eq_block hk] at this
  rw [this, ← integral_finsetSum _ fun j _ => (row_memLp hy hn k j).integrable_sq]
  refine integral_congr_ae (ae_of_all _ fun Ws => ?_)
  simp only [Programs.Stab.ms, Finset.sum_div, mul_pow, div_pow, one_pow]
  have h : Real.sqrt n ^ 2 = n := Real.sq_sqrt (Nat.cast_nonneg n)
  simp [h, div_eq_mul_inv, mul_comm]

lemma ms_bvec_integral_le {k : ℕ} (hk : k < L) :
    ∫ Ws, Programs.Stab.ms (bvec c u y Ws k) ∂Programs.stdG (Idx (2 * L) n) ≤ Y := by
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  unfold Programs.Stab.ms
  rw [integral_div, integral_finsetSum _ fun i _ => (bvec_memLp hy hn hk i).integrable_sq]
  simp_rw [integral_bvec_sq hy hn hk]
  rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, div_le_iff₀ hn', nsmul_eq_mul]
  linarith [mul_le_mul_of_nonneg_left (ms_yk_le (c := c) (u := u) hy hn k) hn'.le]

lemma xh_det {k : ℕ} (hk : k ≤ L) (p : Fin n × Fin n) : Det (past L n k) (fun Ws => xh c u y Ws k p) :=
  fun w w' hw => by
    have h1 := gs_det (c := c) (u := u) hy k hk w w' hw
    have h2 : y k w (gstream c u y w k) p.2 = y k w' (gstream c u y w' k) p.2 :=
      yk_det (c := c) (u := u) hy hk p.2 w w' hw
    simp only [xh, h1]
    rw [h1] at h2
    rw [h2]

lemma xh_meas (k : ℕ) (p : Fin n × Fin n) : Measurable fun Ws : Idx (2 * L) n → ℝ => xh c u y Ws k p := by
  unfold xh
  exact (((measurable_pi_apply p.1).comp (gs_meas hy k)).mul (row_meas hy hn k p.2)).div_const _

lemma xh_memLp (k : ℕ) (hk : k ≤ L) (p : Fin n × Fin n) :
    MemLp (fun Ws : Idx (2 * L) n → ℝ => xh c u y Ws k p) 2 (Programs.stdG (Idx (2 * L) n)) := by
  have h2 : MemLp ((fun Ws : Idx (2 * L) n → ℝ => y k Ws (gstream c u y Ws k) p.2 * (1 / Real.sqrt n)) *
        fun Ws => gstream c u y Ws k p.1) 2 (Programs.stdG (Idx (2 * L) n)) :=
    MemLp.mul (p := ⊤) (q := 2) (r := 2) (row_memLp_top hy hn k p.2) (gs_memLp hy hn k hk p.1)
  have := h2.mul_const (1 / (n : ℝ))
  refine MemLp.ae_eq (ae_of_all _ fun Ws => ?_) this
  simp [xh, mul_comm, div_eq_mul_inv]

lemma xcross_meas {k : ℕ} (hk : k < L) : Measurable fun Ws : Idx (2 * L) n → ℝ => xcross c u y Ws k := by
  simp only [xcross_eq_block hk]
  exact Finset.measurable_sum _ fun p _ => (measurable_pi_apply _).mul (xh_meas hy hn k p)

lemma xcross_memLp {k : ℕ} (hk : k < L) :
    MemLp (fun Ws : Idx (2 * L) n → ℝ => xcross c u y Ws k) 2 (Programs.stdG (Idx (2 * L) n)) := by
  have := block_memLp (S := past L n k) (q := fun p : Fin n × Fin n => bq L n k hk p.1 p.2)
    (h := fun p Ws => xh c u y Ws k p) (fun p => bq_notMem hk _ _) (fun p => xh_det hy hn hk.le p)
    (fun p => xh_meas hy hn k p) (fun p => xh_memLp hy hn k hk.le p)
  simpa only [← xcross_eq_block hk] using this

lemma xcross_det {k : ℕ} (hk : k < L) : Det (past L n (k + 1)) (fun Ws => xcross c u y Ws k) :=
  fun w w' hw => by
    have hg := gs_det (c := c) (u := u) hy k hk.le w w' fun p hp => hw p (past_mono (Nat.le_succ k) hp)
    have hb := bvec_det hy hk hw hg
    simp only [xcross, hg, hb]

/-- E[X_k G] = 0 for every L²-function G of the past of block k. -/
lemma xcross_orth {k : ℕ} (hk : k < L) {G : (Idx (2 * L) n → ℝ) → ℝ} (hGd : Det (past L n k) G)
    (hGm : Measurable G) (hG : MemLp G 2 (Programs.stdG (Idx (2 * L) n))) :
    ∫ Ws, xcross c u y Ws k * G Ws ∂Programs.stdG (Idx (2 * L) n) = 0 := by
  have := block_orth (S := past L n k) (q := fun p : Fin n × Fin n => bq L n k hk p.1 p.2)
    (h := fun p Ws => xh c u y Ws k p) (fun p => bq_notMem hk _ _) (fun p => xh_det hy hn hk.le p)
    (fun p => xh_meas hy hn k p) (fun p => xh_memLp hy hn k hk.le p) hGd hGm hG
  simpa only [← xcross_eq_block hk] using this

lemma integral_xcross_sq_le {k : ℕ} (hk : k < L) :
    ∫ Ws, xcross c u y Ws k ^ 2 ∂Programs.stdG (Idx (2 * L) n)
      ≤ Y / n * ∫ Ws, Programs.Stab.ms (gstream c u y Ws k) ∂Programs.stdG (Idx (2 * L) n) := by
  have hinj : Function.Injective fun p : Fin n × Fin n => bq L n k hk p.1 p.2 := fun a b h => by
    simp only [bq, Prod.mk.injEq, true_and] at h
    exact Prod.ext h.1 h.2
  have := block_sq (S := past L n k) (q := fun p : Fin n × Fin n => bq L n k hk p.1 p.2)
    (h := fun p Ws => xh c u y Ws k p) hinj (fun p => bq_notMem hk _ _) (fun p => xh_det hy hn hk.le p)
    (fun p => xh_meas hy hn k p) (fun p => xh_memLp hy hn k hk.le p)
  simp only [← xcross_eq_block hk] at this
  rw [this, ← integral_finsetSum _ fun p _ => (xh_memLp hy hn k hk.le p).integrable_sq]
  have hms : Integrable (fun Ws : Idx (2 * L) n → ℝ => Programs.Stab.ms (gstream c u y Ws k))
      (Programs.stdG (Idx (2 * L) n)) := by
    unfold Programs.Stab.ms
    exact (integrable_finsetSum _ fun i _ => (gs_memLp hy hn k hk.le i).integrable_sq).div_const _
  rw [← integral_const_mul]
  refine integral_mono ?_ (hms.const_mul _) fun Ws => ?_
  · exact integrable_finsetSum _ fun p _ => (xh_memLp hy hn k hk.le p).integrable_sq
  · simp only [sum_xh_sq c u y Ws hn]
    have h0 : 0 ≤ Programs.Stab.ms (gstream c u y Ws k) := by
      unfold Programs.Stab.ms
      positivity
    have := hy.bdd k Ws (gstream c u y Ws k)
    have hn' : (0 : ℝ) < n := by exact_mod_cast hn
    calc _ ≤ Y * Programs.Stab.ms (gstream c u y Ws k) / n := by
          refine div_le_div_of_nonneg_right ?_ hn'.le
          nlinarith
      _ = _ := by ring

lemma ms_gs_integrable {k : ℕ} (hk : k ≤ L) :
    Integrable (fun Ws : Idx (2 * L) n → ℝ => Programs.Stab.ms (gstream c u y Ws k))
      (Programs.stdG (Idx (2 * L) n)) := by
  unfold Programs.Stab.ms
  exact (integrable_finsetSum _ fun i _ => (gs_memLp hy hn k hk i).integrable_sq).div_const _

lemma integral_xcross {k : ℕ} (hk : k < L) :
    ∫ Ws, xcross c u y Ws k ∂Programs.stdG (Idx (2 * L) n) = 0 := by
  simpa using xcross_orth hy hn hk (G := fun _ => 1) (fun _ _ _ => rfl) measurable_const (memLp_const 1)

/-- E ms(x_k) ≤ ms(u) + k c² Y. -/
lemma ms_gs_integral_le : ∀ k ≤ L,
    ∫ Ws, Programs.Stab.ms (gstream c u y Ws k) ∂Programs.stdG (Idx (2 * L) n)
      ≤ Programs.Stab.ms u + k * (c ^ 2 * Y) := by
  intro k
  induction k with
  | zero => intro _; simp [gstream]
  | succ k ih =>
    intro hk
    have hk' : k < L := by omega
    have hb : Integrable (fun Ws : Idx (2 * L) n → ℝ => Programs.Stab.ms (bvec c u y Ws k))
        (Programs.stdG (Idx (2 * L) n)) := by
      unfold Programs.Stab.ms
      exact (integrable_finsetSum _ fun i _ => (bvec_memLp hy hn hk' i).integrable_sq).div_const _
    have hx := (xcross_memLp hy hn hk' (c := c) (u := u)).integrable one_le_two
    simp only [ms_succ]
    have h1 : Integrable (fun Ws : Idx (2 * L) n → ℝ => Programs.Stab.ms (gstream c u y Ws k)
        + 2 * c * xcross c u y Ws k) (Programs.stdG (Idx (2 * L) n)) :=
      (ms_gs_integrable hy hn hk'.le).add (hx.const_mul (2 * c))
    rw [integral_add h1 (hb.const_mul _), integral_add (ms_gs_integrable hy hn hk'.le) (hx.const_mul (2 * c)),
      integral_const_mul, integral_const_mul, integral_xcross hy hn hk']
    have := ms_bvec_integral_le hy hn hk' (c := c) (u := u)
    have := ih hk'.le
    push_cast
    nlinarith [sq_nonneg c]

lemma nsum_meas {l : ℕ} (hl : l ≤ L) : Measurable fun Ws : Idx (2 * L) n → ℝ => nsum c u y Ws l :=
  Finset.measurable_sum _ fun _ hk =>
    measurable_const.mul (xcross_meas hy hn (lt_of_lt_of_le (Finset.mem_range.1 hk) hl))

lemma nsum_memLp {l : ℕ} (hl : l ≤ L) :
    MemLp (fun Ws : Idx (2 * L) n → ℝ => nsum c u y Ws l) 2 (Programs.stdG (Idx (2 * L) n)) :=
  memLp_finsetSum (f := fun k (Ws : Idx (2 * L) n → ℝ) => 2 * c * xcross c u y Ws k) _ fun _ hk =>
    (xcross_memLp hy hn (lt_of_lt_of_le (Finset.mem_range.1 hk) hl)).const_mul _

lemma nsum_det {l : ℕ} (hl : l ≤ L) : Det (past L n l) (fun Ws => nsum c u y Ws l) := fun w w' hw => by
  refine Finset.sum_congr rfl fun k hk => ?_
  have hk' := Finset.mem_range.1 hk
  have : xcross c u y w k = xcross c u y w' k :=
    xcross_det hy hn (k := k) (by omega) w w' fun p hp => hw p (past_mono (by omega) hp)
  rw [this]

/-- The increments of N are orthogonal to every L²-function of the past of block l. -/
lemma nsum_orth {l : ℕ} (hl : l ≤ L) {G : (Idx (2 * L) n → ℝ) → ℝ} (hGd : Det (past L n l) G)
    (hGm : Measurable G) (hG : MemLp G 2 (Programs.stdG (Idx (2 * L) n))) :
    ∫ Ws, (nsum c u y Ws L - nsum c u y Ws l) * G Ws ∂Programs.stdG (Idx (2 * L) n) = 0 := by
  have e : ∀ Ws : Idx (2 * L) n → ℝ, nsum c u y Ws L - nsum c u y Ws l
      = ∑ k ∈ Finset.Ico l L, 2 * c * xcross c u y Ws k := fun Ws =>
    (Finset.sum_Ico_eq_sub (fun k => 2 * c * xcross c u y Ws k) hl).symm
  simp_rw [e, Finset.sum_mul]
  rw [integral_finsetSum]
  · refine Finset.sum_eq_zero fun k hk => ?_
    have hk' := Finset.mem_Ico.1 hk
    have := xcross_orth hy hn (c := c) (u := u) hk'.2 (hGd.mono (past_mono hk'.1)) hGm hG
    calc ∫ Ws, 2 * c * xcross c u y Ws k * G Ws ∂Programs.stdG (Idx (2 * L) n)
        = ∫ Ws, (2 * c) * (xcross c u y Ws k * G Ws) ∂Programs.stdG (Idx (2 * L) n) :=
          integral_congr_ae (ae_of_all _ fun Ws => by ring)
      _ = 0 := by rw [integral_const_mul, this, mul_zero]
  · intro k hk
    have hk' := Finset.mem_Ico.1 hk
    have := ((xcross_memLp hy hn hk'.2 (c := c) (u := u)).const_mul (2 * c)).integrable_mul hG
    exact this

/-- E N_l² ≤ l · 4c² (Y/n)(ms u + L c² Y) for l ≤ L. -/
lemma integral_nsum_sq_le (hY : 0 ≤ Y) : ∀ l ≤ L, ∫ Ws, nsum c u y Ws l ^ 2 ∂Programs.stdG (Idx (2 * L) n)
    ≤ l * (4 * c ^ 2 * (Y / n) * (Programs.Stab.ms u + L * (c ^ 2 * Y))) := by
  intro l
  induction l with
  | zero => intro _; simp [nsum]
  | succ l ih =>
    intro hl
    have hl' : l < L := by omega
    have hN := nsum_memLp hy hn hl'.le (c := c) (u := u)
    have hX := xcross_memLp hy hn hl' (c := c) (u := u)
    have e : ∀ Ws : Idx (2 * L) n → ℝ, nsum c u y Ws (l + 1) ^ 2 = nsum c u y Ws l ^ 2
        + (4 * c) * (xcross c u y Ws l * nsum c u y Ws l) + (4 * c ^ 2) * xcross c u y Ws l ^ 2 := fun Ws => by
      rw [nsum, Finset.sum_range_succ, ← nsum]
      ring
    simp_rw [e]
    have i1 : Integrable (fun Ws : Idx (2 * L) n → ℝ => nsum c u y Ws l ^ 2) (Programs.stdG (Idx (2 * L) n)) :=
      hN.integrable_sq
    have i2 : Integrable (fun Ws : Idx (2 * L) n → ℝ => xcross c u y Ws l * nsum c u y Ws l)
        (Programs.stdG (Idx (2 * L) n)) := hX.integrable_mul hN
    have i3 : Integrable (fun Ws : Idx (2 * L) n → ℝ => xcross c u y Ws l ^ 2) (Programs.stdG (Idx (2 * L) n)) :=
      hX.integrable_sq
    have i4 : Integrable (fun Ws : Idx (2 * L) n → ℝ => nsum c u y Ws l ^ 2
        + (4 * c) * (xcross c u y Ws l * nsum c u y Ws l)) (Programs.stdG (Idx (2 * L) n)) :=
      i1.add (i2.const_mul _)
    rw [integral_add i4 (i3.const_mul _), integral_add i1 (i2.const_mul _),
      integral_const_mul, integral_const_mul,
      xcross_orth hy hn hl' (nsum_det hy hn hl'.le) (nsum_meas hy hn hl'.le) hN]
    have h1 := integral_xcross_sq_le hy hn hl' (c := c) (u := u)
    have h2 := ms_gs_integral_le hy hn l hl'.le (c := c) (u := u)
    have hl'' : (l : ℝ) ≤ L := by exact_mod_cast hl'.le
    have hYn : 0 ≤ Y / n := div_nonneg hY (Nat.cast_nonneg n)
    have hcy : 0 ≤ c ^ 2 * Y := by positivity
    have h3 : ∫ Ws, xcross c u y Ws l ^ 2 ∂Programs.stdG (Idx (2 * L) n)
        ≤ Y / n * (Programs.Stab.ms u + L * (c ^ 2 * Y)) :=
      h1.trans (mul_le_mul_of_nonneg_left (h2.trans (by nlinarith)) hYn)
    have h4 := mul_le_mul_of_nonneg_left h3 (by positivity : 0 ≤ 4 * c ^ 2)
    push_cast
    nlinarith [ih hl'.le]

end Data

end Probabilistic

/-- **The stream keeps its embedding scale at init** (engine: `norm eps dominance` of the forward α ≥ ½ reading):
    P(∃ l ≤ L, ms(x_l) < ms(u) − t) ≤ 4c²LY(ms u + c²LY)/(n t²) for causal blocks of mean square ≤ Y. -/
theorem stream_min_ms {L n : ℕ} (hn : 0 < n) {c Y t : ℝ} (ht : 0 < t) (hY : 0 ≤ Y) (u : Fin n → ℝ)
    (y : ℕ → (Programs.Idx (2 * L) n → ℝ) → (Fin n → ℝ) → Fin n → ℝ)
    (hym : ∀ k, Measurable (fun p : (Programs.Idx (2 * L) n → ℝ) × (Fin n → ℝ) => y k p.1 p.2))
    (hyc : ∀ k Ws Ws' x, (∀ p : Programs.Idx (2 * L) n, ((p.1 : ℕ) < k ∨ L ≤ (p.1 : ℕ)) → Ws p = Ws' p) →
      y k Ws x = y k Ws' x)
    (hyb : ∀ k Ws x, Programs.Stab.ms (y k Ws x) ≤ Y) :
    Programs.matsLaw (2 * L) n {Ws | ∃ l ≤ L, Programs.Stab.ms (gstream c u y Ws l) < Programs.Stab.ms u - t}
      ≤ ENNReal.ofReal (4 * c ^ 2 * L * Y * (Programs.Stab.ms u + c ^ 2 * L * Y) / (n * t ^ 2)) := by
  have hy : Causal Y y := ⟨hym, hyc, hyb⟩
  have hK := kolmogorov_orth (past L n) (fun l Ws => nsum c u y Ws l) L (fun j l hjl _ => past_mono hjl)
    (fun l hl => nsum_meas hy hn hl) (fun l hl => nsum_det hy hn hl) (fun l hl => nsum_memLp hy hn hl)
    (fun l hl G hGd hGm hG => nsum_orth hy hn hl hGd hGm hG) ht
  refine (measure_mono ?_).trans (hK.trans (ENNReal.ofReal_le_ofReal ?_))
  · rintro Ws ⟨l, hl, hlt⟩
    refine ⟨l, hl, ?_⟩
    have := ms_ge c u y Ws l
    have h2 := neg_le_abs (nsum c u y Ws l)
    linarith
  · have hI := integral_nsum_sq_le hy hn hY L le_rfl (c := c) (u := u)
    have hn' : (0 : ℝ) < n := by exact_mod_cast hn
    calc _ ≤ (L * (4 * c ^ 2 * (Y / n) * (Programs.Stab.ms u + L * (c ^ 2 * Y)))) / t ^ 2 :=
          div_le_div_of_nonneg_right hI (sq_nonneg t)
      _ = _ := by
          field_simp

/-- The single-matrix network is a gstream (the side family unused). -/
theorem netX_eq_gstream (act : ℝ → ℝ) (ε γ c : ℝ) {L n : ℕ} (u : Fin n → ℝ) (Ws : Programs.Idx (2 * L) n → ℝ)
    (l : ℕ) : Programs.PreNorm.netX act ε γ c (wOf Ws) u l
      = gstream c u (fun _ _ x j => act (Programs.PreNorm.nz ε γ x j)) Ws l := by
  induction l with
  | zero => rfl
  | succ l ih =>
    funext i
    simp only [Programs.PreNorm.netX, Programs.PreNorm.blockMap, gstream, ih]

lemma nz_meas {n : ℕ} (ε γ : ℝ) (j : Fin n) : Measurable fun x : Fin n → ℝ => Programs.PreNorm.nz ε γ x j := by
  simp only [Programs.PreNorm.nz_apply, Programs.PreNorm.rr, Programs.Stab.ms]
  fun_prop

/-- The single-matrix pre-norm network: the stream keeps its embedding scale at init, with Y = A²γ². -/
theorem netX_min_ms {L n : ℕ} (hn : 0 < n) {act : ℝ → ℝ} {A ε γ c t : ℝ} (hε : 0 ≤ ε) (ht : 0 < t)
    (hA : 0 ≤ A) (h0 : act 0 = 0) (hlip : ∀ x y, |act x - act y| ≤ A * |x - y|) (hm : Measurable act)
    (u : Fin n → ℝ) :
    Programs.matsLaw (2 * L) n {Ws | ∃ l ≤ L, Programs.Stab.ms (Programs.PreNorm.netX act ε γ c (wOf Ws) u l)
        < Programs.Stab.ms u - t}
      ≤ ENNReal.ofReal (4 * c ^ 2 * L * (A ^ 2 * γ ^ 2) * (Programs.Stab.ms u + c ^ 2 * L * (A ^ 2 * γ ^ 2))
          / (n * t ^ 2)) := by
  have hb : Programs.ResNet.Bounds act (fun _ => 0) (fun _ => 0) A 0 0 :=
    ⟨hA, le_rfl, le_rfl, h0, hlip, fun _ => by simp, fun _ => by simp⟩
  simp only [netX_eq_gstream]
  refine stream_min_ms hn ht (by positivity) u _ (fun k => ?_) (fun _ _ _ _ _ => rfl) (fun k Ws x => ?_)
  · refine measurable_pi_iff.2 fun j => hm.comp ?_
    exact (nz_meas ε γ j).comp measurable_snd
  · have h1 := Programs.PreNorm.nrm_branch_le0 (γ := γ) (dact := fun _ => 0) (dl := fun _ => 0)
      (Bd := 0) (Bl := 0) hε hb x
    rw [← Programs.ResNet.nrm_sq]
    calc _ ≤ (A * |γ|) ^ 2 := by gcongr; exact Programs.ResNet.nrm_nonneg _
      _ = A ^ 2 * γ ^ 2 := by rw [mul_pow, sq_abs]

/-- On the engine's ray c = c₀ L^-α, α ≥ ½: the bound is uniform in L and tends to 0 as n → ∞. -/
theorem netX_min_ms_ray {L n : ℕ} (hn : 0 < n) {act : ℝ → ℝ} {A ε γ c₀ α t : ℝ} (hε : 0 ≤ ε) (ht : 0 < t)
    (hA : 0 ≤ A) (h0 : act 0 = 0) (hlip : ∀ x y, |act x - act y| ≤ A * |x - y|) (hm : Measurable act)
    (hα : 1 / 2 ≤ α) (hL : 1 ≤ L) (u : Fin n → ℝ) :
    Programs.matsLaw (2 * L) n {Ws | ∃ l ≤ L, Programs.Stab.ms
        (Programs.PreNorm.netX act ε γ (c₀ * (L : ℝ) ^ (-α)) (wOf Ws) u l) < Programs.Stab.ms u - t}
      ≤ ENNReal.ofReal (4 * c₀ ^ 2 * (A ^ 2 * γ ^ 2) * (Programs.Stab.ms u + c₀ ^ 2 * (A ^ 2 * γ ^ 2))
          / (n * t ^ 2)) := by
  refine (netX_min_ms hn hε ht hA h0 hlip hm u).trans (ENNReal.ofReal_le_ofReal ?_)
  have hL' : (1 : ℝ) ≤ L := by exact_mod_cast hL
  have hc : (c₀ * (L : ℝ) ^ (-α)) ^ 2 * L ≤ c₀ ^ 2 := by
    have h1 : ((L : ℝ) ^ (-α)) ^ 2 * L = (L : ℝ) ^ (1 - 2 * α) := by
      rw [← Real.rpow_natCast, ← Real.rpow_mul (by linarith), ← Real.rpow_add_one (by linarith)]
      ring_nf
    have h2 : (L : ℝ) ^ (1 - 2 * α) ≤ 1 := Real.rpow_le_one_of_one_le_of_nonpos hL' (by linarith)
    calc (c₀ * (L : ℝ) ^ (-α)) ^ 2 * L = c₀ ^ 2 * (((L : ℝ) ^ (-α)) ^ 2 * L) := by ring
      _ ≤ c₀ ^ 2 * 1 := by rw [h1]; gcongr
      _ = c₀ ^ 2 := mul_one _
  have hY : 0 ≤ A ^ 2 * γ ^ 2 := by positivity
  have hms : 0 ≤ Programs.Stab.ms u := by
    unfold Programs.Stab.ms
    positivity
  rw [div_le_div_iff_of_pos_right (by positivity)]
  have hq : 0 ≤ (c₀ * (L : ℝ) ^ (-α)) ^ 2 * L := by positivity
  have e : ∀ Y' : ℝ, 4 * (c₀ * (L : ℝ) ^ (-α)) ^ 2 * L * Y' * (Programs.Stab.ms u + (c₀ * (L : ℝ) ^ (-α)) ^ 2 * L * Y')
      = 4 * ((c₀ * (L : ℝ) ^ (-α)) ^ 2 * L) * Y' * (Programs.Stab.ms u + ((c₀ * (L : ℝ) ^ (-α)) ^ 2 * L) * Y') :=
    fun Y' => by ring
  rw [e]
  generalize (c₀ * (L : ℝ) ^ (-α)) ^ 2 * L = P at hc hq
  generalize A ^ 2 * γ ^ 2 = Y' at hY
  have hd : 0 ≤ c₀ ^ 2 - P := by linarith
  nlinarith [mul_nonneg (mul_nonneg hY hms) hd, mul_nonneg (mul_nonneg (sq_nonneg Y') hd) (by positivity : 0 ≤ c₀ ^ 2 + P)]

section TwoMatrix

open Programs (Idx matsLaw)

variable {L n : ℕ}

/-- The two-matrix block's branch relu(W_a/√n · rmsnorm ε x), with W_a the side block L + k. -/
def yRaw (ε : ℝ) (k : ℕ) (Ws : Idx (2 * L) n → ℝ) (x : Fin n → ℝ) : Fin n → ℝ :=
  fun i => Ops.relu (Ops.linear (1 / Real.sqrt n) (wOf Ws (L + k)) (Ops.rmsnorm ε x) i)

/-- The side block L + k has operator norm at most 8 √n. -/
def goodSide (L n k : ℕ) (Ws : Idx (2 * L) n → ℝ) : Prop :=
  ∃ h : L + k < 2 * L, Programs.Stab.OpNormLe (fun i j => Programs.blk Ws ⟨L + k, h⟩ i j / Real.sqrt n) 8

open Classical in
/-- The branch truncated to the side event: y·1{‖W_a/√n‖ ≤ 8}. -/
def yTrunc (ε : ℝ) (k : ℕ) (Ws : Idx (2 * L) n → ℝ) (x : Fin n → ℝ) : Fin n → ℝ :=
  if goodSide L n k Ws then yRaw ε k Ws x else 0

lemma goodSide_meas (k : ℕ) : MeasurableSet {Ws : Idx (2 * L) n → ℝ | goodSide L n k Ws} := by
  by_cases h : L + k < 2 * L
  · have : {Ws : Idx (2 * L) n → ℝ | goodSide L n k Ws} = ⋂ v : Fin n → ℝ,
        {Ws | ∑ i, (∑ j, Programs.blk Ws ⟨L + k, h⟩ i j / Real.sqrt n * v j) ^ 2 ≤ 8 ^ 2 * ∑ j, v j ^ 2} := by
      ext Ws
      simp [goodSide, Programs.Stab.OpNormLe, h]
    rw [this]
    refine (isClosed_iInter fun v => isClosed_le ?_ continuous_const).measurableSet
    simp only [Programs.blk]
    fun_prop
  · have : {Ws : Idx (2 * L) n → ℝ | goodSide L n k Ws} = ∅ := by
      ext Ws
      simp [goodSide, h]
    rw [this]
    exact MeasurableSet.empty

lemma goodSide_causal (k : ℕ) {Ws Ws' : Idx (2 * L) n → ℝ} (h : ∀ p : Idx (2 * L) n, L ≤ (p.1 : ℕ) → Ws p = Ws' p) :
    goodSide L n k Ws ↔ goodSide L n k Ws' := by
  unfold goodSide
  refine exists_congr fun hk => ?_
  have : Programs.blk Ws ⟨L + k, hk⟩ = Programs.blk Ws' ⟨L + k, hk⟩ := by
    funext i j
    exact h _ (by simp)
  rw [this]

lemma wOf_side_causal (k : ℕ) {Ws Ws' : Idx (2 * L) n → ℝ} (h : ∀ p : Idx (2 * L) n, L ≤ (p.1 : ℕ) → Ws p = Ws' p) :
    wOf Ws (L + k) = wOf Ws' (L + k) := by
  funext i j
  by_cases hk : L + k < 2 * L
  · simp only [wOf, hk, dite_true, Programs.blk]
    exact h _ (by simp)
  · simp [wOf, hk]

lemma sum_rmsnorm_sq_le (hn : 0 < n) {ε : ℝ} (hε : 0 ≤ ε) (x : Fin n → ℝ) : ∑ j, Ops.rmsnorm ε x j ^ 2 ≤ n := by
  simp only [Ops.rmsnorm_apply, Ops.meanSquare_eq]
  set s := (∑ j, x j ^ 2) / n + ε with hs
  by_cases h0 : s = 0
  · simp [h0]
  · have hpos : 0 < s := lt_of_le_of_ne (by rw [hs]; positivity) (Ne.symm h0)
    have hn0 : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
    have e : ∀ j, (x j / Real.sqrt s) ^ 2 = x j ^ 2 / s := fun j => by rw [div_pow, Real.sq_sqrt hpos.le]
    simp only [e, ← Finset.sum_div]
    rw [div_le_iff₀ hpos, hs, mul_add, mul_div_cancel₀ _ hn0]
    have : 0 ≤ (n : ℝ) * ε := by positivity
    linarith

lemma ms_yRaw_le (hn : 0 < n) {ε : ℝ} (hε : 0 ≤ ε) {k : ℕ} {Ws : Idx (2 * L) n → ℝ} (hg : goodSide L n k Ws)
    (x : Fin n → ℝ) : Programs.Stab.ms (yRaw ε k Ws x) ≤ 64 := by
  obtain ⟨hk, hop⟩ := hg
  have hz := hop (Ops.rmsnorm ε x)
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have e : ∀ i, Ops.linear (1 / Real.sqrt n) (wOf Ws (L + k)) (Ops.rmsnorm ε x) i
      = ∑ j, Programs.blk Ws ⟨L + k, hk⟩ i j / Real.sqrt n * Ops.rmsnorm ε x j := fun i => by
    simp only [Ops.linear_apply, wOf, hk, dite_true, Finset.sum_mul]
    exact Finset.sum_congr rfl fun j _ => by ring
  have h1 : ∑ i, Ops.relu (Ops.linear (1 / Real.sqrt n) (wOf Ws (L + k)) (Ops.rmsnorm ε x) i) ^ 2
      ≤ ∑ i, (∑ j, Programs.blk Ws ⟨L + k, hk⟩ i j / Real.sqrt n * Ops.rmsnorm ε x j) ^ 2 := by
    refine Finset.sum_le_sum fun i _ => ?_
    rw [← e i, Ops.relu_real]
    rcases le_total (Ops.linear (1 / Real.sqrt n) (wOf Ws (L + k)) (Ops.rmsnorm ε x) i) 0 with h | h
    · rw [max_eq_right h]
      nlinarith [sq_nonneg (Ops.linear (1 / Real.sqrt n) (wOf Ws (L + k)) (Ops.rmsnorm ε x) i)]
    · rw [max_eq_left h]
  unfold Programs.Stab.ms yRaw
  rw [div_le_iff₀ hn']
  have := sum_rmsnorm_sq_le hn hε x
  nlinarith

lemma yTrunc_causal (hn : 0 < n) {ε : ℝ} (hε : 0 ≤ ε) : Causal 64 (yTrunc (L := L) (n := n) ε) where
  meas k := by
    refine Measurable.ite (measurable_fst (goodSide_meas k)) ?_ measurable_const
    have hw : ∀ i j, Measurable fun p : (Idx (2 * L) n → ℝ) × (Fin n → ℝ) => wOf p.1 (L + k) i j :=
      fun i j => (wOf_meas i j).comp measurable_fst
    refine measurable_pi_iff.2 fun i => ?_
    simp only [yRaw, Ops.relu_real, Ops.linear_apply, Ops.rmsnorm_apply, Ops.meanSquare_eq]
    fun_prop
  causal k Ws Ws' x h := by
    have h' : ∀ p : Idx (2 * L) n, L ≤ (p.1 : ℕ) → Ws p = Ws' p := fun p hp => h p (Or.inr hp)
    have := goodSide_causal k h'
    by_cases hg : goodSide L n k Ws
    · simp only [yTrunc, hg, this.1 hg, ite_true]
      unfold yRaw
      rw [wOf_side_causal k h']
    · have hg' : ¬ goodSide L n k Ws' := fun h2 => hg (this.2 h2)
      simp [yTrunc, hg, hg']
  bdd k Ws x := by
    by_cases hg : goodSide L n k Ws
    · simpa [yTrunc, hg] using ms_yRaw_le hn hε hg x
    · simp [yTrunc, hg, Programs.Stab.ms]

lemma gs_trunc_eq {ε c : ℝ} {u : Fin n → ℝ} {Ws : Idx (2 * L) n → ℝ} (hg : ∀ k < L, goodSide L n k Ws) :
    ∀ l ≤ L, gstream c u (yTrunc ε) Ws l = gstream c u (yRaw ε) Ws l := by
  intro l
  induction l with
  | zero => intro _; rfl
  | succ l ih =>
    intro hl
    have ih' := ih (by omega)
    have hy : ∀ z, yTrunc ε l Ws z = yRaw ε l Ws z := fun z => by simp [yTrunc, hg l (by omega)]
    funext i
    simp only [gstream, ih', hy]

/-- The two-matrix block (relu branch through the side matrix W_a): the stream keeps its embedding scale, up to the
    probability L (81e^-8)^n that some W_a has operator norm above 8 √n (there Y = 64). -/
theorem two_matrix_min_ms (hn : 0 < n) {ε c t : ℝ} (hε : 0 ≤ ε) (ht : 0 < t) (u : Fin n → ℝ) :
    matsLaw (2 * L) n {Ws | ∃ l ≤ L, Programs.Stab.ms (gstream c u (yRaw ε) Ws l) < Programs.Stab.ms u - t}
      ≤ ENNReal.ofReal (4 * c ^ 2 * L * 64 * (Programs.Stab.ms u + c ^ 2 * L * 64) / (n * t ^ 2))
        + L * ENNReal.ofReal ((81 * Real.exp (-8)) ^ n) := by
  have hy := yTrunc_causal (L := L) hn hε
  have h1 := stream_min_ms hn (c := c) ht (by norm_num : (0 : ℝ) ≤ 64) u (yTrunc ε) hy.meas hy.causal hy.bdd
  calc _ ≤ matsLaw (2 * L) n ({Ws | ∃ l ≤ L, Programs.Stab.ms (gstream c u (yTrunc ε) Ws l)
          < Programs.Stab.ms u - t} ∪ ⋃ k ∈ Finset.range L, {Ws | ¬ goodSide L n k Ws}) := by
        refine measure_mono fun Ws ⟨l, hl, hlt⟩ => ?_
        by_cases hg : ∀ k < L, goodSide L n k Ws
        · exact Or.inl ⟨l, hl, by rwa [gs_trunc_eq hg l hl]⟩
        · push Not at hg
          obtain ⟨k, hk, hk'⟩ := hg
          exact Or.inr (Set.mem_biUnion (Finset.mem_range.2 hk) hk')
    _ ≤ _ + _ := measure_union_le _ _
    _ ≤ _ := by
        refine add_le_add h1 ((measure_biUnion_finset_le _ _).trans ?_)
        calc ∑ k ∈ Finset.range L, matsLaw (2 * L) n {Ws | ¬ goodSide L n k Ws}
            ≤ ∑ k ∈ Finset.range L, ENNReal.ofReal ((81 * Real.exp (-8)) ^ n) := by
              refine Finset.sum_le_sum fun k hk => ?_
              have hk' : L + k < 2 * L := by have := Finset.mem_range.1 hk; omega
              have := Programs.Stab.opNorm_bad_le (2 * L) ⟨L + k, hk'⟩ n
              convert this using 2
              ext Ws
              simp [goodSide, hk']
          _ = L * ENNReal.ofReal ((81 * Real.exp (-8)) ^ n) := by simp

end TwoMatrix

end Stream

end TensorEngine.DepthRay
