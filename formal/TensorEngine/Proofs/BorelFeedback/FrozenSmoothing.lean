-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.ExactReduction
import TensorEngine.Proofs.BorelFeedback.ReducedRowGeometry
import TensorEngine.Proofs.BorelFeedback.ReducedPositive
import TensorEngine.Proofs.BorelFeedback.Gaussian
import TensorEngine.Proofs.Programs.Measurable.PolyClass

open MeasureTheory

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs
open TensorEngine.Programs.Measurable

variable {M L K k : ℕ} {P : Program M L}

/-- Frozen Gaussian smoothing of a reduced successor test, on the old reduced row. -/
def Program.frozenReducedSmooth (P : Program M L) (K k : ℕ)
    (g : Row (Fintype.card ↑(P.pos (k+1))) → ℝ) (u : Row (Fintype.card ↑(P.pos k))) : ℝ :=
  smoothStar P.mat P.tr 1 (clipFrozen P K) 1 (P.pop k).law
    (g ∘ pick (P.pos (k+1))) (P.frozenEmbed k u)

/-- Frozen smoothing is an admissible old reduced test and integrates to the successor mean. -/
lemma frozenReducedSmooth_admitted (h : Standing P K) (hk : k < K)
    {g : Row (Fintype.card ↑(P.pos (k+1))) → ℝ} (hm : Measurable g) (hg : PolyBounded g) :
    Measurable (P.frozenReducedSmooth K k g) ∧
      PolyBounded (P.frozenReducedSmooth K k g) ∧
      (∫ u, P.frozenReducedSmooth K k g u ∂(P.reducedLaw k)) =
        ∫ w, g w ∂(P.reducedLaw (k+1)) := by
  let F := g ∘ pick (P.pos (k+1))
  let f := smoothStar P.mat P.tr 1 (clipFrozen P K) 1 (P.pop k).law F
  have hφ := measurable_clipFrozen h
  have hFm : Measurable F := hm.comp (measurable_pick _)
  have hFg : PolyBounded F := hg.comp _ (norm_pick_le_reduced _)
  have hfm : Measurable f := measurable_smoothStar hφ hFm
  have hfg : PolyBounded f := polyBounded_smoothStar (polyBounded_clipFrozen h) hFg
  refine ⟨hfm.comp (measurable_frozen_embed P k), ?_, ?_⟩
  · obtain ⟨D,hD,hW⟩ := frozen_embed_bound P k
    obtain ⟨C,hC,p,hf⟩ := hfg.exists_nonneg
    refine ⟨C*D^p,p,fun u => ?_⟩
    have hb : 1+‖P.frozenEmbed k u‖ ≤ D*(1+‖u‖) := by nlinarith [hW u]
    calc
      _ ≤ C*(1+‖P.frozenEmbed k u‖)^p := hf _
      _ ≤ C*(D*(1+‖u‖))^p := mul_le_mul_of_nonneg_left
        (pow_le_pow_left₀ (by positivity) hb p) hC
      _ = _ := by rw [mul_pow]; ring
  · have hPop (j : ℕ) (hj : j ≤ K) :
        (P.pop j).law = limLaw P.mat P.tr 1 (clipFrozen P K) 1 j :=
      (pop_eq_frozen h j hj).trans (limLaw_clipFrozen P K j hj).symm
    have hi : Integrable F (P.pop (k+1)).law :=
      (probability_moments_pop h (k+1) hk).2.integrable hFm.aestronglyMeasurable hFg
    rw [hPop (k+1) hk] at hi
    have he := integral_limLaw_succ (mat := P.mat) (tr := P.tr) (σ := 1) (θ := 1) hφ hFm hi
    rw [← hPop (k+1) hk,← hPop k hk.le] at he
    change (∫ u, f (P.frozenEmbed k u) ∂(P.reducedLaw k)) = _
    rw [← integral_map (measurable_frozen_embed P k).aemeasurable hfm.aestronglyMeasurable,
      reduced_frozen_pushforward h k hk.le, ← he, Program.reducedLaw,
      integral_map (measurable_pick _).aemeasurable hm.aestronglyMeasurable]
    rfl

/-- The frozen conditional center expressed on the positive prefix. -/
def Program.frozenReducedMean (P : Program M L) (k : ℕ) (u : Row (Fintype.card ↑(P.pos k))) :=
  meanStar P.mat P.tr 1 P.freeze 1 (P.pop k).law (P.frozenEmbed k u)

lemma frozenReducedMean_admitted (h : Standing P K) (hk : k < K) :
    Measurable (P.frozenReducedMean k) ∧ PolyBounded (P.frozenReducedMean k) := by
  let m := meanStar P.mat P.tr 1 (clipFrozen P K) 1 (P.pop k).law
  have heq : P.frozenReducedMean k = m ∘ P.frozenEmbed k := by
    funext u
    have hStep := stepRow_congr_prefix (P.pop k).law P.mat P.tr
      (f := clipFrozen P K) (g := P.freeze) (fun a ha => if_pos (ha.trans_lt hk))
    have hh := congrFun (congrFun hStep (P.frozenEmbed k u,0)) (Fin.last k)
    simpa [stepRow,m,Program.frozenReducedMean] using hh.symm
  rw [heq]
  have hM : Measurable m := measurable_meanStar (measurable_clipFrozen h) _
  have hG : PolyBounded m := polyBounded_meanStar (polyBounded_clipFrozen h) _
  refine ⟨hM.comp (measurable_frozen_embed P k), ?_⟩
  obtain ⟨D,hD,hW⟩ := frozen_embed_bound P k
  obtain ⟨C,hC,p,hp⟩ := hG.exists_nonneg
  refine ⟨C*D^p,p,fun u => (hp _).trans ?_⟩
  have hL : 1 + ‖P.frozenEmbed k u‖ ≤ D*(1+‖u‖) := by nlinarith [hW u]
  calc
    _ ≤ C*(D*(1+‖u‖))^p := mul_le_mul_of_nonneg_left
      (pow_le_pow_left₀ (by positivity) hL p) hC
    _ = _ := by rw [mul_pow]; ring

/-- A successor reduced test regarded as a test of an old reduced row and one real coordinate. -/
def Program.positiveAffineTest (P : Program M L) (k : ℕ) (hp : 0 < P.pivot k)
    (g : Row (Fintype.card ↑(P.pos (k+1))) → ℝ) (u : Row (Fintype.card ↑(P.pos k)) × ℝ) :=
  g ((positiveSplit P k hp).symm u)

lemma positiveAffineTest_admitted (hp : 0 < P.pivot k)
    {g : Row (Fintype.card ↑(P.pos (k+1))) → ℝ} (hm : Measurable g) (hg : PolyBounded g) :
    Measurable (P.positiveAffineTest k hp g) ∧
      ∃ A : ℝ, 0 ≤ A ∧ ∃ p : ℕ, ∀ u y, |P.positiveAffineTest k hp g (u,y)| ≤ A*(1+‖u‖+|y|)^p := by
  refine ⟨hm.comp (positiveSplit P k hp).symm.measurable,?_⟩
  obtain ⟨A,hA,p,hg⟩ := hg.exists_nonneg
  exact ⟨A,hA,p,fun u y => (hg _).trans (mul_le_mul_of_nonneg_left
    (pow_le_pow_left₀ (by positivity) (by linarith [norm_positiveSplit_symm_le (P := P) hp u y]) _) hA)⟩

/-- The frozen smoothed reduced test is the ordinary scalar affine Gaussian average. -/
lemma frozenReducedSmooth_eq_affine (h : Standing P K) (hk : k < K) (hp : 0 < P.pivot k)
    (g : Row (Fintype.card ↑(P.pos (k+1))) → ℝ) (u : Row (Fintype.card ↑(P.pos k))) :
    P.frozenReducedSmooth K k g u =
      smooth (P.positiveAffineTest k hp g) u (P.frozenReducedMean k u) (Real.sqrt (P.pivot k)) := by
  unfold Program.frozenReducedSmooth smooth
  rw [smoothStar_apply, stepRow_congr_prefix _ _ _ (f := clipFrozen P K) (g := P.freeze)
    (fun a ha => if_pos (ha.trans_lt hk))]
  apply integral_congr_ae
  refine ae_of_all _ fun z => ?_
  let y := P.frozenReducedMean k u + Real.sqrt (P.pivot k)*z
  have he := positiveSplit_pick (P := P) hp
    (Fin.snoc (α := fun _ => ℝ) (P.frozenEmbed k u) y)
  simp only [Fin.init_snoc,Fin.snoc_last,Program.frozenEmbed,pick_embed_pos] at he
  have hh := congrArg (positiveSplit P k hp).symm he
  simp only [MeasurableEquiv.symm_apply_apply] at hh
  exact congrArg g hh

end TensorEngine.BorelFeedback
