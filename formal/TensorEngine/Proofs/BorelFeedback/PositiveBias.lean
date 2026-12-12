-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.PositiveMomentCutoff
import TensorEngine.Proofs.BorelFeedback.HybridTailEstimate

open Finset MeasureTheory ProbabilityTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs
open TensorEngine.Programs.Measurable

variable {M L K k : ℕ} {P : Program M L} {q : StagePolicy L}

private lemma bias_union {A B : ∀ n, Set (Fin n → Row k)} (hA : resRate A) (hB : resRate B) :
    resRate (fun n => A n ∪ B n) :=
  Rate.FastRate.mono (fun n _ => measure_union_le _ _) (hA.add hB)

private lemma bias_subset {A B : ∀ n, Set (Fin n → Row k)} (h : ∀ n, 1 ≤ n → A n ⊆ B n)
    (hB : resRate B) : resRate A :=
  Rate.FastRate.mono (fun n hn => measure_mono (h n hn)) hB

private lemma condK_positiveAffine (hp : 0 < P.pivot k)
    (g : Row (Fintype.card ↑(P.pos (k+1))) → ℝ) {n : ℕ} (E : Fin n → Row k) (i : Fin n) :
    condK P.mat P.tr P.X (P.same k) (P.opposite k) (reducedTest P g) E i =
      smooth (P.positiveAffineTest k hp g) (pick (P.pos k) (P.resampled E i))
        (condMean P.mat P.tr P.X (P.same k) (P.opposite k) E i)
        (condScale P.mat P.tr P.X (P.opposite k) E i) := by
  unfold condK smooth
  apply integral_congr_ae
  refine ae_of_all _ fun z => ?_
  let y := condMean P.mat P.tr P.X (P.same k) (P.opposite k) E i +
    condScale P.mat P.tr P.X (P.opposite k) E i*z
  have he := positiveSplit_pick (P := P) hp
    (Fin.snoc (α := fun _ => ℝ) (P.resampled E i) y)
  simp only [Fin.init_snoc,Fin.snoc_last] at he
  have hh := congrArg (positiveSplit P k hp).symm he
  simp only [MeasurableEquiv.symm_apply_apply] at hh
  exact congrArg g hh

/-- Conditional smoothing, mean and scale accuracy, and the previous reduced LLN control bias. -/
lemma positive_conditional_bias (h : q.Valid P K) (hk : k < K) (hp : 0 < P.pivot k)
    (hs : q.Invariant P k) (hseed : SeedRates P q k) (T : PositivePrefix P q k)
    (hT : ∀ n, T.event n ⊆ P.resampled ⁻¹' q.event P)
    {g : Row (Fintype.card ↑(P.pos (k+1))) → ℝ} (hm : Measurable g) (hg : PolyBounded g) :
    ∀ ε > 0, resRate (k := k) fun n => T.event n ∩ {E |
      ε ≤ |avg (fun i => condK P.mat P.tr P.X (P.same k) (P.opposite k) (reducedTest P g) E i)
        - ∫ u, g u ∂(P.reducedLaw (k+1))|} := by
  classical
  intro ε hε
  have hP : Standing P K := by
    cases q with
    | restricted => exact h.1
    | hybrid dead c => exact h.standing
  let g₀ := P.frozenReducedSmooth K k g
  obtain ⟨hGm,hGg,hGmean⟩ := frozenReducedSmooth_admitted hP hk hm hg
  let f := P.positiveAffineTest k hp g
  obtain ⟨hfm,A,hA,p,hfg⟩ := positiveAffineTest_admitted hp hm hg
  let σ₀ := Real.sqrt (P.pivot k)
  have hσ₀ : 0 < σ₀ := Real.sqrt_pos.2 hp
  let lo := σ₀/2
  let hi := 2*σ₀
  have hlo : 0 < lo := half_pos hσ₀
  let D := smoothConstant A p lo hi
  let B := 4*D
  have hD : 0 ≤ D := by
    have hHi : 0 ≤ hi := by dsimp [hi]; positivity
    have hInt : 0 ≤ ∫ z : ℝ, (1+|z|^p)*(|z|+|z^2-1|) ∂gaussianReal 0 1 :=
      integral_nonneg fun z => by positivity
    unfold D smoothConstant
    positivity
  have hB : 0 ≤ B := by dsimp [B]; positivity
  let f₀ (u : Row (Fintype.card ↑(P.pos k))) := |P.frozenReducedMean k u|^(2*p)
  obtain ⟨hmm,hmp⟩ := frozenReducedMean_admitted hP hk
  have hf₀m : Measurable f₀ := hmm.abs.pow_const _
  have hf₀p : PolyBounded f₀ := by
    obtain ⟨C,hC,j,hb⟩ := hmp.exists_nonneg
    refine ⟨C^(2*p),j*(2*p),fun u => ?_⟩
    have hh := pow_le_pow_left₀ (abs_nonneg _) (hb u) (2*p)
    simpa [f₀,abs_of_nonneg (pow_nonneg (abs_nonneg (P.frozenReducedMean k u)) (2*p)),
      mul_pow,← pow_mul] using hh
  let Mf := (∫ u, f₀ u ∂(P.reducedLaw k))+1
  have hMf : 0 ≤ Mf := add_nonneg (integral_nonneg fun _ => by dsimp [f₀]; positivity) zero_le_one
  obtain ⟨M₁,U,hU,hUr,hUm⟩ := positive_magnitude_cutoff h hk hp hs hseed T hT (2*p)
  let M₀ := 2^(2*p)*(max M₁ 0+Mf)
  have hM₀ : 0 ≤ M₀ := mul_nonneg (by positivity) (add_nonneg (le_max_right _ _) hMf)
  let η := ε/(8*(B+1)*(M₀+1))
  have hη : 0 < η := by dsimp [η]; positivity
  let τ := ε*η/(16*(B+1))
  have hτ : 0 < τ := by dsimp [τ]; positivity
  have hBudget : B*η*M₀ ≤ ε/8 := by
    have he : B*η*M₀ = ε/8*(B*M₀/((B+1)*(M₀+1))) := by dsimp [η]; field_simp <;> ring
    rw [he]
    refine (mul_le_mul_of_nonneg_left ((div_le_one (by positivity)).2 ?_) (by positivity)).trans_eq (mul_one _)
    nlinarith
  have hErr : B*(4*τ/η) ≤ ε/4 := by
    have he : B*(4*τ/η) = ε/4*(B/(B+1)) := by dsimp [τ]; field_simp <;> ring
    rw [he]
    exact (mul_le_mul_of_nonneg_left ((div_le_one (by positivity)).2 (by linarith)) (by positivity)).trans_eq (mul_one _)
  let ρ := min lo (Real.sqrt τ)
  have hρ : 0 < ρ := lt_min hlo (Real.sqrt_pos.2 hτ)
  obtain ⟨V,hV,hVr,hVs⟩ := positive_scale_accuracy h hk hp hseed T hT ρ hρ
  let Q (n : ℕ) : Set (Fin n → Row k) := P.resampled ⁻¹' q.event P
  let u (n : ℕ) (E : Fin n → Row k) (i : Fin n) := pick (P.pos k) (P.resampled E i)
  let m (n : ℕ) (E : Fin n → Row k) (i : Fin n) := condMean P.mat P.tr P.X (P.same k) (P.opposite k) E i
  let m₀ (n : ℕ) (E : Fin n → Row k) (i : Fin n) := P.frozenReducedMean k (u n E i)
  let σ (n : ℕ) (E : Fin n → Row k) (i : Fin n) := condScale P.mat P.tr P.X (P.opposite k) E i
  let Bf (n : ℕ) := Q n ∩ {E | 1 ≤ |avg (fun i => f₀ (u n E i))-∫ u, f₀ u ∂(P.reducedLaw k)|}
  let Bm (n : ℕ) := Q n ∩ {E | τ ≤ avg (fun i => |m n E i-m₀ n E i|^2)}
  let Bg (n : ℕ) := Q n ∩ {E | ε/2 ≤ |avg (fun i => g₀ (u n E i))-∫ u, g₀ u ∂(P.reducedLaw k)|}
  have hBf : resRate Bf := hs.2.1 f₀ hf₀m hf₀p 1 one_pos
  have hBm : resRate Bm := conditional_mean_error_rate h hk hs hseed τ hτ
  have hBg : resRate Bg := hs.2.1 g₀ hGm hGg (ε/2) (half_pos hε)
  apply bias_subset _ (bias_union (bias_union (bias_union (bias_union hUr hVr) hBf) hBm) hBg)
  intro n hn E hE
  by_contra H
  have hQ : E ∈ Q n := hT n hE.1
  have hUE : E ∈ U n := not_not.1 fun hh => H (Or.inl (Or.inl (Or.inl (Or.inl ⟨hE.1,hh⟩))))
  have hVE : E ∈ V n := not_not.1 fun hh => H (Or.inl (Or.inl (Or.inl (Or.inr ⟨hE.1,hh⟩))))
  have hFE : avg (fun i => f₀ (u n E i)) ≤ Mf := by
    have hh : |avg (fun i => f₀ (u n E i)) - ∫ u, f₀ u ∂(P.reducedLaw k)| < 1 :=
      lt_of_not_ge fun hh => H (Or.inl (Or.inl (Or.inr ⟨hQ,hh⟩)))
    dsimp [Mf]
    linarith [le_abs_self (avg (fun i => f₀ (u n E i)) - ∫ u, f₀ u ∂(P.reducedLaw k))]
  have hME : avg (fun i => |m n E i-m₀ n E i|^2) ≤ τ :=
    le_of_lt (lt_of_not_ge fun hh => H (Or.inl (Or.inr ⟨hQ,hh⟩)))
  have hGE : |avg (fun i => g₀ (u n E i))-∫ u, g u ∂(P.reducedLaw (k+1))| < ε/2 := by
    rw [← hGmean]
    exact lt_of_not_ge fun hh => H (Or.inr ⟨hQ,hh⟩)
  let W (i : Fin n) := 1+‖u n E i‖+|m n E i| + |m₀ n E i|
  let d (i : Fin n) := |m n E i-m₀ n E i| + |σ n E i-σ₀|
  have hW (i : Fin n) : 1 ≤ W i := by dsimp [W]; linarith [norm_nonneg (u n E i), abs_nonneg (m n E i),abs_nonneg (m₀ n E i)]
  have hAmp : avg (fun i => (W i)^(2*p)) ≤ M₀ := by
    have hrow (i : Fin n) : (W i)^(2*p) ≤
        2^(2*p)*((positiveConditionalMagnitude P E i)^(2*p)+f₀ (u n E i)) := by
      have h₁ : W i ≤ positiveConditionalMagnitude P E i+|m₀ n E i| := by
        dsimp [W,positiveConditionalMagnitude,conditionalMagnitude,u,m]
        linarith [abs_nonneg (condScale P.mat P.tr P.X (P.opposite k) E i)]
      refine (pow_le_pow_left₀ (zero_le_one.trans (hW i)) h₁ _).trans ?_
      have hMag : 0 ≤ positiveConditionalMagnitude P E i := conditionalMagnitude_nonneg _ _ _
      refine (add_pow_le hMag (abs_nonneg (m₀ n E i)) (2*p)).trans ?_
      exact mul_le_mul_of_nonneg_right (pow_le_pow_right₀ (by norm_num) (Nat.sub_le _ _))
        (add_nonneg (pow_nonneg hMag (2*p)) (pow_nonneg (abs_nonneg _) (2*p)))
    have hm := hUm n E hUE
    calc
      _ ≤ avg (fun i => 2^(2*p)*((positiveConditionalMagnitude P E i)^(2*p)+f₀ (u n E i))) :=
        winAvg_mono _ (fun i _ => hrow i)
      _ = 2^(2*p)*(avg (fun i => (positiveConditionalMagnitude P E i)^(2*p))+avg (fun i => f₀ (u n E i))) := by
        simp only [avg, winAvg_self, mul_add, Finset.sum_add_distrib, ← Finset.mul_sum]
        ring
      _ ≤ M₀ := mul_le_mul_of_nonneg_left (add_le_add (hm.trans (le_max_left _ _)) hFE) (by positivity)
  have hd : avg (fun i => d i^2) ≤ 4*τ := by
    have hdi (i : Fin n) : d i^2 ≤ 2*|m n E i-m₀ n E i|^2+2*τ := by
      have hσ := (hVs n E hVE i).trans (min_le_right _ _)
      have hsq := (pow_le_pow_left₀ (abs_nonneg _) hσ 2).trans_eq (Real.sq_sqrt hτ.le)
      dsimp [d]
      nlinarith [sq_nonneg (|m n E i-m₀ n E i| - |σ n E i-σ₀|)]
    refine (winAvg_mono _ (fun i _ => hdi i)).trans ?_
    have he : avg (fun i => 2*|m n E i-m₀ n E i|^2+2*τ) =
        2*avg (fun i => |m n E i-m₀ n E i|^2)+avg (fun _ : Fin n => 2*τ) := by
      simp only [avg, winAvg_self, mul_add, Finset.sum_add_distrib, ← Finset.mul_sum]
      ring
    change avg (fun i => 2*|m n E i-m₀ n E i|^2+2*τ) ≤ 4*τ
    rw [he]
    have hc : avg (fun _ : Fin n => 2*τ) = 2*τ := winAvg_const (by omega : 0 < n) le_rfl _
    rw [hc]
    linarith
  have hPoint (i : Fin n) :
      |condK P.mat P.tr P.X (P.same k) (P.opposite k) (reducedTest P g) E i-g₀ (u n E i)| ≤
        B*(η*(W i)^(2*p)+d i^2/η) := by
    have hσ := (hVs n E hVE i).trans (min_le_left _ _)
    have hsi : σ n E i ∈ Set.Icc lo hi := by
      change |σ n E i - σ₀| ≤ σ₀/2 at hσ
      change σ₀/2 ≤ σ n E i ∧ σ n E i ≤ 2*σ₀
      constructor <;> linarith [(abs_le.1 hσ).1,(abs_le.1 hσ).2,hσ₀.le]
    have hsi₀ : σ₀ ∈ Set.Icc lo hi := by dsimp [lo,hi]; constructor <;> linarith
    have hh := borel_feedback_smoothing hfm p hfg hlo _ hsi _ hsi₀
      (u n E i) (m n E i) (m₀ n E i)
    rw [condK_positiveAffine hp g,show g₀ (u n E i) = _ from
      frozenReducedSmooth_eq_affine hP hk hp g _]
    refine hh.trans ?_
    have hW₀ : 0 ≤ W i := zero_le_one.trans (hW i)
    have h₁ : 1+‖u n E i‖ ≤ W i := by dsimp [W]; linarith [abs_nonneg (m n E i),abs_nonneg (m₀ n E i)]
    have h₂ : |m₀ n E i| ≤ W i := by dsimp [W]; linarith [norm_nonneg (u n E i),abs_nonneg (m n E i)]
    have h₃ : |m n E i-m₀ n E i| ≤ W i := (abs_sub _ _).trans (by dsimp [W]; linarith [norm_nonneg (u n E i)])
    have hsum : (1+‖u n E i‖)^p+|m₀ n E i|^p+|m n E i-m₀ n E i|^p+1 ≤ 4*(W i)^p := by
      linarith [pow_le_pow_left₀ (by positivity) h₁ p, pow_le_pow_left₀ (abs_nonneg _) h₂ p,
        pow_le_pow_left₀ (abs_nonneg _) h₃ p, one_le_pow₀ (hW i) (n := p)]
    have hdi : 0 ≤ d i := by dsimp [d]; positivity
    calc
      _ ≤ D*d i*(4*(W i)^p) := mul_le_mul_of_nonneg_left hsum (mul_nonneg hD hdi)
      _ = B*((W i)^p*d i) := by dsimp [B]; ring
      _ ≤ _ := by
        have hh := mul_le_young (pow_nonneg hW₀ p) hdi hη
        rw [← pow_mul,show p*2=2*p by omega] at hh
        exact mul_le_mul_of_nonneg_left hh hB
  have hMean :
      |avg (fun i => condK P.mat P.tr P.X (P.same k) (P.opposite k) (reducedTest P g) E i) -
        avg (fun i => g₀ (u n E i))| ≤ ε/2 := by
    have he : |avg (fun i => condK P.mat P.tr P.X (P.same k) (P.opposite k) (reducedTest P g) E i) -
        avg (fun i => g₀ (u n E i))| ≤ avg (fun i => B*(η*(W i)^(2*p)+d i^2/η)) := by
      unfold avg
      rw [← winAvg_sub]
      exact (abs_winAvg_le _ _).trans (winAvg_mono _ fun i _ => hPoint i)
    have heq : avg (fun i => B*(η*(W i)^(2*p)+d i^2/η)) =
        B*η*avg (fun i => (W i)^(2*p)) + (B/η)*avg (fun i => d i^2) := by
      simp only [avg, winAvg_self, div_eq_mul_inv, mul_add, Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.sum_mul]
      ring
    rw [heq] at he
    have h₂ := mul_le_mul_of_nonneg_left hAmp (mul_nonneg hB hη.le)
    have h₃ := mul_le_mul_of_nonneg_left hd (div_nonneg hB hη.le)
    have h₄ : (B/η)*avg (fun i => d i^2) ≤ B*(4*τ/η) := h₃.trans_eq (by ring)
    refine he.trans ((add_le_add (h₂.trans hBudget) (h₄.trans hErr)).trans ?_)
    linarith
  have hd := (abs_sub_le _ _ _).trans_lt (add_lt_add_of_le_of_lt hMean hGE)
  have hLarge : ε ≤ |avg (fun i => condK P.mat P.tr P.X (P.same k) (P.opposite k)
      (reducedTest P g) E i) - ∫ u, g u ∂(P.reducedLaw (k+1))| := hE.2
  linarith

end TensorEngine.BorelFeedback
