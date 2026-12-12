import TensorEngine.Proofs.BorelFeedback.PopulationRetained

open Finset MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs
open TensorEngine.Programs.Measurable (limLaw stepRow meanStar resStar cStar PolyMoments)

open VarDim (squareInstance square_jointBorel square_growth unitScales)

variable {M L K : ℕ} {P : Program M L}

/-- The population marginal at any earlier prefix. -/
lemma population_law_restrRow (h : Standing P K) {j k : ℕ} (hjk : j ≤ k) (hk : k ≤ K) :
    ((P.pop k).law).map (GenX.restrRow hjk) = (P.pop j).law :=
  VarDim.population_window_restrRow (p := unitScales) (square_jointBorel P h) hjk hk

lemma population_resStar_sq_integrable (h : Standing P K) {j : ℕ} (hj : j < K) :
    Integrable (fun u => resStar P.mat P.tr 1 P.freeze (P.pop j).law u ^ 2) (P.pop j).law :=
  VarDim.population_resStar_integrable_of_memLp (P := squareInstance P) (p := unitScales)
    (memLp_population_inp h j hj)

lemma measurable_frozen_embed (P : Program M L) (k : ℕ) :
    Measurable (P.frozenEmbed k) :=
  VarDim.measurable_frozenEmbed (P := squareInstance P) (p := unitScales) (k := k)

/-- The frozen population row is recovered from its positive coordinates almost everywhere. -/
lemma population_row_frozen_ae (h : Standing P K) (k : ℕ) (hk : k ≤ K) :
    P.frozenEmbed k ∘ pick (P.pos k) =ᵐ[(P.pop k).law] id :=
  by
    have hu := VarDim.scaled_population_frozen_ae (square_jointBorel P h) (square_growth P h) hk
    rw [VarDim.square_population] at hu
    filter_upwards [hu] with u hu
    simp only [Function.comp_apply, VarDim.Program.frozenEmbed, VarDim.Program.embed, VarDim.square_coef,
      VarDim.square_mat, VarDim.square_tr, VarDim.square_keep] at hu
    rw [VarDim.square_pos, VarDim.square_deadAt] at hu
    exact hu

/-- At each population zero pivot the fixed-coefficient regression reconstructs its row. -/
lemma reduced_frozen_pushforward (h : Standing P K) (k : ℕ) (hk : k ≤ K) :
    (P.reducedLaw k).map (P.frozenEmbed k) = (P.pop k).law :=
  by
    rw [Program.reducedLaw, Measure.map_map (measurable_frozen_embed P k) (measurable_pick _),
      Measure.map_congr (population_row_frozen_ae h k hk), Measure.map_id]

end TensorEngine.BorelFeedback
