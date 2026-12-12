-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.SeedTransfer
import TensorEngine.Proofs.BorelFeedback.FrozenPopulation
import TensorEngine.Proofs.BorelFeedback.ExactReduction

open MeasureTheory

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs
open TensorEngine.Programs.Measurable

variable {M L K k : ℕ} {P : Program M L} {q : StagePolicy L}

private lemma h2b_abs {d e l : ℕ} {μ : Measure (Row d)} {θ : Row l}
    {A : Row d →L[ℝ] Row e} {F : (Row d × Row e) × Row l → ℝ} (h : H2b μ A θ F) :
    H2b μ A θ (fun x => |F x|) := by
  obtain ⟨r,C,p,N,D,h⟩ := h
  refine ⟨r,C,p,N,D,⟨h.measurable.abs,h.envelope,h.nullMeas,h.null,?_,?_⟩⟩
  · intro u v t ht
    simpa only [abs_abs] using h.growth u v t ht
  · intro ρ hρ hρr u hu v t hv ht
    exact (abs_abs_sub_abs_le_abs_sub _ _).trans (h.osc ρ hρ hρr u hu v t hv ht)

private lemma policy_test_abs {F : Row k × Row L → ℝ} (h : q.Test P F) :
    q.Test P (fun x => |F x|) := by
  cases q
  · exact h2b_abs h
  · exact h2b_abs h

private lemma policy_test_pow (hν : PolyMoments (P.reducedLaw k))
    {F : Row k × Row L → ℝ} (h : q.Test P F) (m : ℕ) : q.Test P (fun x => (F x)^m) := by
  induction m with
  | zero => simpa only [pow_zero] using policy_test_const (P := P) (q := q) (k := k) 1
  | succ m ih => simpa only [pow_succ] using policy_test_mul hν ih h

private lemma h2b_live_test {d e l : ℕ} {μ : Measure (Row d)} {θ : Row l}
    {A : Row d →L[ℝ] Row e} {F : Row d → ℝ} (hm : Measurable F) (hg : PolyBounded F) :
    H2b μ A θ (fun x => F x.1.1) := by
  obtain ⟨C,hC,p,h⟩ := hg.exists_nonneg
  refine ⟨1,C,p,∅,(fun _ _ => 0),⟨hm.comp (measurable_fst.comp measurable_fst),
    zeroEnvelope _ zero_lt_one,MeasurableSet.empty,measure_empty,?_,?_⟩⟩
  · intro u v t ht
    exact (h u).trans (mul_le_mul_of_nonneg_left
      (pow_le_pow_left₀ (by positivity) (le_add_of_nonneg_right (norm_nonneg v)) p) hC)
  · intro r hr hr₀ u hu v t hv ht
    simp

private lemma policy_live_test {F : Row (Fintype.card ↑(P.pos k)) → ℝ} (hm : Measurable F) (hg : PolyBounded F) :
    q.Test P (fun x => F (pick (P.pos k) x.1)) := by
  cases q with
  | restricted =>
    simp only [StagePolicy.Test,Program.osc,pick_merge_pos]
    exact
      (h2b_live_test (A := P.surrogate Set.univ k) (θ := (P.pop k).θ) hm hg :
        H2b (P.reducedLaw k) (P.surrogate Set.univ k) (P.pop k).θ _)
  | hybrid dead c =>
    simp only [StagePolicy.Test,Program.deadOsc,pick_embed_pos]
    exact
      (h2b_live_test (A := P.surrogate dead k) (θ := (P.pop k).θ) hm hg :
        H2b (P.reducedLaw k) (P.surrogate dead k) (P.pop k).θ _)

/-- The frozen value of an earlier input on a reduced row. -/
def Program.frozenReducedInput (P : Program M L) (k a : ℕ) (u : Row (Fintype.card ↑(P.pos k))) :=
  P.inputAt a (P.frozenEmbed k u) (P.pop k).θ

lemma frozenReducedInput_admitted (h : Standing P K) (hk : k < K) (a : ℕ) (ha : a ≤ k) :
    Measurable (P.frozenReducedInput k a) ∧ PolyBounded (P.frozenReducedInput k a) := by
  have he : P.frozenReducedInput k a = inp 1 P.freeze k a ∘ P.frozenEmbed k := by
    funext u
    exact inputAt_population P ha (P.frozenEmbed k u)
  rw [he,← inp_clipFrozen_eq hk a]
  have hF := polyBounded_inp (k := k) (σ := 1) (polyBounded_clipFrozen h) a
  refine ⟨(Programs.Measurable.measurable_inp (σ := 1) (measurable_clipFrozen h) k a).comp (measurable_frozen_embed P k), ?_⟩
  obtain ⟨B,hB,hBnd⟩ := frozen_embed_bound P k
  obtain ⟨C,hC,p,h⟩ := hF.exists_nonneg
  refine ⟨C*B^p,p,fun u => (h _).trans ?_⟩
  calc
    _ ≤ C*(B*(1+‖u‖))^p := mul_le_mul_of_nonneg_left
      (pow_le_pow_left₀ (by positivity) (by nlinarith [hBnd u]) p) hC
    _ = _ := by rw [mul_pow,mul_assoc]

/-- Every finite moment of the discrepancy between an empirical retained input and its
    frozen old reduced-row value vanishes at rate on the prefix event. -/
lemma input_error_rate (h : q.Valid P K) (hk : k < K) (hs : q.Invariant P k)
    (a : ℕ) (ha : a ≤ k) (m : ℕ) (hm₀ : 0 < m) :
    ∀ ε > 0, resRate (k := k) fun n => (P.resampled ⁻¹' q.event P) ∩ {E |
      ε ≤ avg (fun i => |GenX.xin P.X (P.resampled E) a i -
        P.frozenReducedInput k a (pick (P.pos k) (P.resampled E i))|^m)} := by
  have hP : Standing P K := by
    cases q with
    | restricted => exact h.1
    | hybrid dead c => exact h.standing
  let g := P.frozenReducedInput k a
  let F (x : Row k × Row L) := |P.inputAt a x.1 x.2-g (pick (P.pos k) x.1)|^m
  obtain ⟨hgm,hg⟩ := frozenReducedInput_admitted hP hk a ha
  have hFm : Measurable F := ((measurable_inputAt_before hP hk a).sub
    ((hgm.comp (measurable_pick _)).comp measurable_fst)).abs.pow_const _
  have hA := lifted_input_admitted h hk a ha
  have hG : q.Test P (fun x => g (pick (P.pos k) x.1)) := policy_live_test hgm hg
  have hν := (reduced_probability_moments hP k hk.le).2
  have hNeg : q.Test P (fun x : Row k × Row L => -g (pick (P.pos k) x.1)) := by
    simpa only [neg_one_mul] using policy_test_mul hν
      (policy_test_const (P := P) (q := q) (k := k) (-1)) hG
  have hSub : q.Test P (fun x : Row k × Row L => P.inputAt a x.1 x.2-g (pick (P.pos k) x.1)) := by
    simpa only [sub_eq_add_neg] using policy_test_add hA hNeg
  have hFt : q.Test P F := policy_test_pow hν (policy_test_abs hSub) m
  have hCenter : P.center F = 0 := by
    unfold Program.center
    refine (integral_congr_ae (g := fun _ => 0) ?_).trans (by simp)
    filter_upwards [population_row_frozen_ae hP k hk.le] with u hu
    change P.frozenEmbed k (pick (P.pos k) u) = u at hu
    simp [F,g,Program.frozenReducedInput,hu,zero_pow hm₀.ne']
  have hRate : ∀ ε > 0, resRate (k := k) fun n => (P.resampled ⁻¹' q.event P) ∩
      {E | ε ≤ |P.stat F (P.resampled E)-P.center F|} := by
    cases q with
    | restricted => exact restricted_terminal_rate_before h hk.le hs hFm hFt
    | hybrid dead c =>
      intro ε hε
      simpa only [StagePolicy.event,Set.preimage_univ,Set.univ_inter] using
        hybrid_terminal_rate_before h hk.le hs hFm hFt ε hε
  intro ε hε
  have he (n : ℕ) (E : Fin n → Row k) :
      P.stat F (P.resampled E) =
        avg (fun i => |GenX.xin P.X (P.resampled E) a i-g (pick (P.pos k) (P.resampled E i))|^m) := by
    simp only [Program.stat,F,xin_eq_inputAt]
  have hn (n : ℕ) (E : Fin n → Row k) : 0 ≤ P.stat F (P.resampled E) := by
    rw [he]
    exact winAvg_nonneg _ fun _ => by positivity
  have hAbs (n : ℕ) (E : Fin n → Row k) :
      |P.stat F (P.resampled E)-P.center F| = avg (fun i =>
        |GenX.xin P.X (P.resampled E) a i-g (pick (P.pos k) (P.resampled E i))|^m) := by
    rw [hCenter,sub_zero,abs_of_nonneg (hn n E),he]
  simpa only [hAbs,g] using hRate ε hε

end TensorEngine.BorelFeedback
